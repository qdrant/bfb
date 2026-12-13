//! YAML-config-driven search benchmarking (`bfb search --file config.yaml`).

use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex};

use indicatif::ProgressBar;
use qdrant_client::Qdrant;
use qdrant_client::qdrant::shard_key::Key;
use qdrant_client::qdrant::{
    AcornSearchParamsBuilder, Fusion, IdfParamsBuilder, PrefetchQueryBuilder,
    QuantizationSearchParamsBuilder, Query, QueryBatchPointsBuilder, QueryPointGroups, QueryPoints,
    QueryPointsBuilder, Rrf, SearchParams, SearchParamsBuilder, TextQueryBuilder, VectorInput,
};

use super::{
    SearchStats, compare_batch_search_results, ndcg_by_query, recall_against_ground_truth,
};
use crate::args::Args;
use crate::client::retry_with_clients;
use crate::config::search::{FusionKind, GroupByConfig, SearchConfig, SearchRequestConfig};
use crate::generators::ConfigSearchGenerator;
use crate::generators::queries::{
    FusionSpec, GeneratedPrefetch, GeneratedText, PrefetchQuery, Rerank,
};
use crate::processor::{Processor, Timing};

/// What a request ranks by, unless it fuses its prefetches.
pub(crate) enum MainQuery {
    /// A dense or sparse vector, and the named vector it searches.
    Vector(VectorInput, Option<String>),
    /// BM25 over a payload field's text index.
    Text(GeneratedText),
}

/// YAML-config-driven search (`bfb search --file config.yaml`).
pub struct ConfigSearchProcessor {
    args: Args,
    stopped: Arc<AtomicBool>,
    clients: Vec<Qdrant>,
    pub start_timestamp_millis: f64,
    start_time: std::time::Instant,
    stats: Mutex<SearchStats>,
    generator: ConfigSearchGenerator,
    /// Each request template's grouping, by template index.
    group_by: Vec<Option<GroupByConfig>>,
}

impl ConfigSearchProcessor {
    pub fn new(
        args: Args,
        config: &SearchConfig,
        stopped: Arc<AtomicBool>,
        clients: Vec<Qdrant>,
    ) -> anyhow::Result<Self> {
        if config.has_prefetch() {
            if args.prefetch.is_some() {
                anyhow::bail!(
                    "--prefetch cannot be combined with a search config that sets `prefetch`"
                );
            }
            // The exact reference would rescore the same prefetched candidates.
            if args.search_quality {
                anyhow::bail!("--search-quality is not supported with a config `prefetch`");
            }
            if let Some(limit) = config.min_prefetch_limit()
                && limit < args.search_limit as u64
            {
                anyhow::bail!(
                    "`prefetch.limit` ({limit}) is below --search-limit ({}); the rescore could \
                     not return a full page",
                    args.search_limit
                );
            }
        }
        let has_text = config
            .requests
            .iter()
            .any(|r| matches!(r, SearchRequestConfig::Text { .. }));
        if has_text {
            // The comparison runs each query again with `exact: true`, and BM25 over a
            // text index is exact already: it would compare the ranking with itself.
            if args.search_quality {
                anyhow::bail!(
                    "--search-quality has no exact reference for a `kind: text` request: \
                     BM25 over a text index is exact already"
                );
            }
            if args.prefetch.is_some() {
                anyhow::bail!(
                    "--prefetch rescores a vector search; a `kind: text` request has no vector"
                );
            }
        }
        if config.requests.iter().any(|r| r.group_by().is_some()) {
            // `QueryGroups` takes one query per call; there is no batch form to send.
            if args.search_batch_size != 1 {
                anyhow::bail!(
                    "`group_by` sends one QueryGroups call per query; use --search-batch-size 1"
                );
            }
            if args.search_quality {
                anyhow::bail!(
                    "--search-quality is not supported with `group_by`: groups have no \
                     recall against an exact search"
                );
            }
            if args.prefetch.is_some() {
                anyhow::bail!("--prefetch cannot be combined with `group_by`");
            }
        }
        // ACORN is a filtered-search path: without filters Qdrant never takes it, so a run
        // with the flag on would report the ordinary path under ACORN's name.
        if args.acorn && config.requests.iter().all(|r| r.filters().is_empty()) {
            anyhow::bail!(
                "--acorn needs a config whose requests carry `filters`; ACORN is only used \
                 for filtered search"
            );
        }
        // An exact search never touches the graph, so ACORN could not apply.
        if args.acorn && args.search_exact && !args.search_quality {
            anyhow::bail!(
                "--acorn does nothing with --search-exact: an exact search skips the graph"
            );
        }
        if args.acorn_max_selectivity.is_some() && !args.acorn {
            anyhow::bail!("--acorn-max-selectivity needs --acorn");
        }
        if let Some(max) = args.acorn_max_selectivity
            && !(0.0..=1.0).contains(&max)
        {
            anyhow::bail!("--acorn-max-selectivity must be between 0.0 and 1.0, got {max}");
        }
        Ok(ConfigSearchProcessor {
            args: args.clone(),
            stopped,
            clients,
            start_timestamp_millis: std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_millis() as f64,
            start_time: std::time::Instant::now(),
            stats: Mutex::new(SearchStats::default()),
            generator: ConfigSearchGenerator::new(config)?,
            group_by: config
                .requests
                .iter()
                .map(|r| r.group_by().cloned())
                .collect(),
        })
    }

    /// The run's search parameters, shared by the request and its prefetch stage.
    fn search_params(&self) -> SearchParamsBuilder {
        let mut quantization_params_builder = QuantizationSearchParamsBuilder::default()
            .rescore(self.args.quantization_rescore.unwrap_or_default());

        if let Some(oversampling) = self.args.quantization_oversampling {
            quantization_params_builder = quantization_params_builder.oversampling(oversampling);
        }

        let mut search_params = SearchParamsBuilder::default()
            .exact(self.args.search_exact && !self.args.search_quality)
            .quantization(quantization_params_builder)
            .indexed_only(self.args.indexed_only.unwrap_or_default());

        if let Some(hnsw_ef) = self.args.search_hnsw_ef {
            search_params = search_params.hnsw_ef(hnsw_ef as u64);
        }

        if self.args.acorn {
            let mut acorn = AcornSearchParamsBuilder::new(true);
            if let Some(max) = self.args.acorn_max_selectivity {
                acorn = acorn.max_selectivity(max);
            }
            search_params = search_params.acorn(acorn.build());
        }

        search_params
    }

    #[allow(clippy::too_many_arguments)]
    fn create_request_builder(
        &self,
        query_filter: Option<qdrant_client::qdrant::Filter>,
        idf_corpus: Option<qdrant_client::qdrant::Filter>,
        main: Option<MainQuery>,
        prefetch: Vec<GeneratedPrefetch>,
        fusion: Option<FusionSpec>,
        rerank: Option<Rerank>,
        mut search_params: SearchParamsBuilder,
    ) -> QueryPointsBuilder {
        // Sparse IDF statistics are computed over this sub-corpus instead of the
        // whole collection.
        if let Some(corpus) = idf_corpus {
            search_params = search_params.idf(IdfParamsBuilder::default().corpus(corpus));
        }

        // A formula's prefetch searches with the run's params too.
        let stage_params = search_params.clone();
        let mut request_builder = QueryPointsBuilder::new(self.args.collection_name.clone())
            .with_payload(self.args.search_with_payload)
            .with_vectors(self.args.search_with_vectors)
            .limit(self.args.search_limit as u64);

        if let Some(filter) = query_filter {
            request_builder = request_builder.filter(filter);
        }

        if !prefetch.is_empty() {
            // Each stage searches its own vector with the run's search params; the outer
            // query then rescores one stage's candidates, or fuses several stages' rankings.
            let stages: Vec<_> = prefetch
                .into_iter()
                .map(|stage| {
                    let query = match stage.query {
                        PrefetchQuery::Dense(vector) => {
                            Query::new_nearest(VectorInput::new_dense(vector))
                        }
                        PrefetchQuery::Sparse(values, indices) => {
                            Query::new_nearest(VectorInput::new_sparse(indices.data, values))
                        }
                        PrefetchQuery::Text(text) => text_query(text),
                    };
                    PrefetchQueryBuilder::default()
                        .query(query)
                        .using(stage.using)
                        .params(search_params.clone())
                        .limit(stage.limit)
                        .build()
                })
                .collect();
            request_builder = request_builder.prefetch(stages).params(search_params);
        } else if let Some(prefetch_limit) = self.args.prefetch {
            let mut prefetch_params = SearchParamsBuilder::default()
                .quantization(QuantizationSearchParamsBuilder::default().rescore(false));

            if let Some(hnsw_ef) = self.args.search_hnsw_ef {
                prefetch_params = prefetch_params.hnsw_ef(hnsw_ef as u64);
            }

            let Some(MainQuery::Vector(input, _)) = main.as_ref() else {
                panic!("--prefetch needs the request's own vector");
            };
            let stage = PrefetchQueryBuilder::default()
                .query(Query::new_nearest(input.clone()))
                .params(prefetch_params)
                .limit(prefetch_limit as u64)
                .build();

            request_builder = request_builder.prefetch(vec![stage]);
            request_builder = request_builder.params(search_params);
        } else {
            request_builder = request_builder.params(search_params);
        }

        request_builder = match fusion {
            Some(spec) => request_builder.query(match spec.kind {
                FusionKind::Dbsf => Query::new_fusion(Fusion::Dbsf),
                FusionKind::Rrf => match (spec.rrf_k, spec.weights) {
                    (None, None) => Query::new_fusion(Fusion::Rrf),
                    (k, weights) => Query::new_rrf(Rrf {
                        k,
                        weights: weights.unwrap_or_default(),
                    }),
                },
            }),
            None => match main.expect("a query without fusion needs a vector or a text query") {
                MainQuery::Text(text) => {
                    // `using` names the payload field whose text index ranks the points.
                    request_builder
                        .using(text.using.clone())
                        .query(text_query(text))
                }
                MainQuery::Vector(vector, name) => {
                    let name = name.filter(|n| !n.is_empty());
                    match rerank {
                        // The formula rescores the vector's nearest `candidates`, found
                        // by the one prefetch, which is where the vector's name goes.
                        Some(Rerank::Formula {
                            formula,
                            candidates,
                        }) => {
                            let mut stage = PrefetchQueryBuilder::default()
                                .query(Query::new_nearest(vector))
                                .params(stage_params)
                                .limit(candidates);
                            if let Some(name) = name {
                                stage = stage.using(name);
                            }
                            request_builder
                                .prefetch(vec![stage.build()])
                                .query(Query::new_formula(*formula))
                        }
                        rerank => {
                            if let Some(name) = name {
                                request_builder = request_builder.using(name);
                            }
                            request_builder.query(match rerank {
                                Some(Rerank::Mmr(mmr)) => Query::new_nearest_with_mmr(vector, mmr),
                                _ => Query::new_nearest(vector),
                            })
                        }
                    }
                }
            },
        };

        if let Some(read_consistency) = self.args.read_consistency {
            request_builder = request_builder.read_consistency(read_consistency);
        }

        if let Some(shard_key) = &self.args.shard_key {
            request_builder =
                request_builder.shard_key_selector(vec![Key::Keyword(shard_key.clone())]);
        }

        request_builder
    }

    pub async fn search(
        &self,
        req_id: usize,
        args: &Args,
        progress_bar: &ProgressBar,
    ) -> Result<(), anyhow::Error> {
        if self.stopped.load(std::sync::atomic::Ordering::Relaxed) {
            return Ok(());
        }

        let start = std::time::Instant::now();
        let mut rng = rand::rng();

        let template_idx = self.generator.random_template_idx(&mut rng);

        let search_params = self.search_params();

        // Materialize the whole batch up front so each query keeps its own
        // filter and (for dataset query sources) its ground-truth ids.
        let generated: Vec<_> = (0..self.args.search_batch_size)
            .map(|_| {
                self.generator
                    .make_query_for(template_idx, req_id, &mut rng)
            })
            .collect();

        // Ground-truth ids present ⇒ measure recall against the dataset instead
        // of the exact-search self-comparison.
        let expected_ids: Vec<Option<Vec<u64>>> =
            generated.iter().map(|g| g.expected_ids.clone()).collect();
        let relevance: Vec<_> = generated.iter().map(|g| g.relevance.clone()).collect();
        let has_ground_truth = expected_ids.iter().any(Option::is_some);

        let query_points: Vec<_> = generated
            .into_iter()
            .map(|generated| {
                let query_filter = generated.filter.clone();
                let idf_corpus = generated.idf_corpus.clone();
                let main = if let Some(text) = generated.text {
                    Some(MainQuery::Text(text))
                } else if let Some((values, indices, name)) = generated.sparse {
                    Some(MainQuery::Vector(
                        VectorInput::new_sparse(indices.data, values),
                        Some(name),
                    ))
                } else {
                    // A fusion query has no vector of its own; anything else must have one.
                    generated
                        .dense
                        .map(|(query, name)| MainQuery::Vector(query.into_vector_input(), name))
                };
                assert!(
                    main.is_some() || generated.fusion.is_some(),
                    "a request without fusion must produce a dense or sparse vector, or a text query"
                );

                self.create_request_builder(
                    query_filter,
                    idf_corpus,
                    main,
                    generated.prefetch,
                    generated.fusion,
                    generated.rerank,
                    search_params.clone(),
                )
                .build()
            })
            .collect();

        if let Some(group_by) = &self.group_by[template_idx] {
            let query = query_points
                .into_iter()
                .next()
                .expect("--search-batch-size is 1 with `group_by`");
            return self
                .search_groups(query, group_by, start, args, progress_bar)
                .await;
        }

        // Exact-search quality comparison only makes sense without dataset
        // ground truth; otherwise we score directly against the known answers.
        let (query_points_for_quality, batch_query_points) =
            if self.args.search_quality && !has_ground_truth {
                (Some(query_points.clone()), query_points)
            } else {
                (None, query_points)
            };

        let mut batch_request_builder =
            QueryBatchPointsBuilder::new(self.args.collection_name.clone(), batch_query_points);
        if let Some(timeout) = self.args.timeout {
            batch_request_builder = batch_request_builder.timeout(timeout as u64);
        }

        let request = batch_request_builder.build();
        let res_batch = retry_with_clients(&self.clients, args, |client| {
            client.query_batch(request.clone())
        })
        .await?;

        let elapsed = start.elapsed().as_secs_f32();
        let delay_millis = self.start_time.elapsed().as_millis() as u32;

        let full_timing = Timing {
            delay_millis,
            value: elapsed,
        };

        if res_batch.time > self.args.timing_threshold {
            progress_bar.println(format!("Slow search: {:?}", res_batch.time));
        }

        let server_timing = Timing {
            delay_millis,
            value: res_batch.time as f32,
        };

        let qps_timing = Timing {
            delay_millis,
            value: progress_bar.per_sec() as f32,
        };

        let rps_timing = Timing {
            delay_millis,
            value: (progress_bar.per_sec() / self.args.search_batch_size as f64) as f32,
        };

        {
            let mut stats_guard = self.stats.lock().unwrap();
            stats_guard.server_timings.push(server_timing);
            stats_guard.qps.push(qps_timing);
            stats_guard.rps.push(rps_timing);
            stats_guard.full_timings.push(full_timing);
            let ndcgs = ndcg_by_query(&res_batch.result, &relevance, self.args.search_limit);
            stats_guard.record_ndcg(template_idx, ndcgs);
        }

        if let Some(delay_millis) = self.args.delay {
            tokio::time::sleep(std::time::Duration::from_millis(delay_millis as u64)).await;
        }

        // Reference-dataset accuracy: compare each query's returned ids to the
        // dataset's ground-truth neighbors (recall@k), matching
        // vector-db-benchmark's `|found ∩ expected[:k]| / k`.
        if has_ground_truth {
            let recalls: Vec<f32> = res_batch
                .result
                .iter()
                .zip(&expected_ids)
                .filter_map(|(result, expected)| {
                    expected.as_ref().map(|expected| {
                        recall_against_ground_truth(
                            &result.result,
                            expected,
                            self.args.search_limit,
                        )
                    })
                })
                .collect();
            let mut stats_guard = self.stats.lock().unwrap();
            stats_guard.precisions.extend(recalls);
            return Ok(());
        }

        let Some(mut exact_query_points) = query_points_for_quality else {
            return Ok(());
        };

        // Flip only `exact`, so each query keeps its own params (notably its IDF
        // corpus) and the reference results stay comparable.
        let fallback = search_params.clone().exact(true).build();
        for point in &mut exact_query_points {
            point.params = Some(match point.params.take() {
                Some(params) => SearchParams {
                    exact: Some(true),
                    ..params
                },
                None => fallback.clone(),
            });
        }
        let mut exact_request_builder =
            QueryBatchPointsBuilder::new(self.args.collection_name.clone(), exact_query_points);
        if let Some(timeout) = self.args.timeout {
            exact_request_builder = exact_request_builder.timeout(timeout as u64);
        }
        let exact_request = exact_request_builder.build();

        let exact_res = retry_with_clients(&self.clients, args, |client| {
            client.query_batch(exact_request.clone())
        })
        .await?;

        let precisions = compare_batch_search_results(&res_batch.result, &exact_res.result);

        {
            let mut stats_guard = self.stats.lock().unwrap();
            stats_guard.precisions.extend(precisions);
        }

        Ok(())
    }
}

impl ConfigSearchProcessor {
    /// One `QueryGroups` call for `query`, timed as a batch of one. Groups
    /// have no recall to measure: only timings are recorded.
    async fn search_groups(
        &self,
        query: QueryPoints,
        group_by: &GroupByConfig,
        start: std::time::Instant,
        args: &Args,
        progress_bar: &ProgressBar,
    ) -> Result<(), anyhow::Error> {
        let request = groups_request(
            query,
            group_by,
            self.args.search_limit as u64,
            self.args.timeout,
        );
        let res = retry_with_clients(&self.clients, args, |client| {
            client.query_groups(request.clone())
        })
        .await?;

        let delay_millis = self.start_time.elapsed().as_millis() as u32;
        if res.time > self.args.timing_threshold {
            progress_bar.println(format!("Slow search: {:?}", res.time));
        }
        let per_sec = progress_bar.per_sec() as f32;
        {
            let mut stats_guard = self.stats.lock().unwrap();
            stats_guard.server_timings.push(Timing {
                delay_millis,
                value: res.time as f32,
            });
            stats_guard.qps.push(Timing {
                delay_millis,
                value: per_sec,
            });
            stats_guard.rps.push(Timing {
                delay_millis,
                value: per_sec,
            });
            stats_guard.full_timings.push(Timing {
                delay_millis,
                value: start.elapsed().as_secs_f32(),
            });
        }
        if let Some(delay_millis) = self.args.delay {
            tokio::time::sleep(std::time::Duration::from_millis(delay_millis as u64)).await;
        }
        Ok(())
    }
}

/// `query` as a `QueryPointGroups`: the same query, filter and parameters,
/// `limit` groups of `group_by.group_size` points.
fn groups_request(
    query: QueryPoints,
    group_by: &GroupByConfig,
    limit: u64,
    timeout: Option<usize>,
) -> QueryPointGroups {
    QueryPointGroups {
        collection_name: query.collection_name,
        prefetch: query.prefetch,
        query: query.query,
        using: query.using,
        filter: query.filter,
        params: query.params,
        score_threshold: query.score_threshold,
        with_payload: query.with_payload,
        with_vectors: query.with_vectors,
        lookup_from: query.lookup_from,
        limit: Some(limit),
        group_size: Some(group_by.group_size),
        group_by: group_by.key.clone(),
        read_consistency: query.read_consistency,
        with_lookup: None,
        timeout: timeout.map(|t| t as u64),
        shard_key_selector: query.shard_key_selector,
    }
}

impl Processor for ConfigSearchProcessor {
    async fn make_request(
        &self,
        req_id: usize,
        args: &Args,
        progress_bar: &ProgressBar,
    ) -> Result<(), anyhow::Error> {
        self.search(req_id, args, progress_bar).await
    }

    fn start_timestamp_millis(&self) -> f64 {
        self.start_timestamp_millis
    }

    fn server_timings(&self) -> Vec<Timing> {
        self.stats.lock().unwrap().server_timings.clone()
    }

    fn qps(&self) -> Vec<Timing> {
        self.stats.lock().unwrap().qps.clone()
    }

    fn rps(&self) -> Vec<Timing> {
        self.stats.lock().unwrap().rps.clone()
    }

    fn full_timings(&self) -> Vec<Timing> {
        self.stats.lock().unwrap().full_timings.clone()
    }

    fn precisions(&self) -> Vec<f32> {
        self.stats.lock().unwrap().precisions.clone()
    }

    fn ndcgs(&self) -> Vec<f32> {
        self.stats.lock().unwrap().ndcgs()
    }

    fn get_batch_size(&self) -> usize {
        self.args.search_batch_size
    }
}

/// A BM25 query over a text index, with its own `k` and `b` when set.
fn text_query(text: GeneratedText) -> Query {
    let mut query = TextQueryBuilder::new(text.query);
    if let Some(k) = text.k {
        query = query.k(k);
    }
    if let Some(b) = text.b {
        query = query.b(b);
    }
    Query::new_text(query)
}

#[cfg(test)]
mod tests {
    use clap::Parser;
    use qdrant_client::qdrant::query::Variant as QueryVariant;
    use qdrant_client::qdrant::text_query;
    use qdrant_client::qdrant::vector_input::Variant as InputVariant;

    use super::*;
    use crate::config::search::parse;

    const YAML: &str = "collection:\n  name: x\nrequests:\n  - kind: dense\n    using: colbert\n    size: 8\n    multivector: { count: 4 }\n    prefetch: { using: dense, size: 6, limit: 50 }\n";

    const FILTERED_YAML: &str = "collection:\n  name: x\nrequests:\n  - kind: dense\n    size: 8\n    filters:\n      - name: color\n        type: keyword\n        source: { cardinality: 5 }\n";

    fn filtered_processor(extra: &[&str]) -> anyhow::Result<ConfigSearchProcessor> {
        let mut argv = vec!["bfb"];
        argv.extend_from_slice(extra);
        ConfigSearchProcessor::new(
            Args::parse_from(argv),
            &parse(FILTERED_YAML, "test").unwrap(),
            Arc::new(AtomicBool::new(false)),
            vec![],
        )
    }

    fn processor(extra: &[&str]) -> anyhow::Result<ConfigSearchProcessor> {
        let mut argv = vec!["bfb", "--search-hnsw-ef", "64"];
        argv.extend_from_slice(extra);
        let config = parse(YAML, "test").unwrap();
        ConfigSearchProcessor::new(
            Args::parse_from(argv),
            &config,
            Arc::new(AtomicBool::new(false)),
            vec![],
        )
    }

    const FUSION_YAML: &str = "collection:\n  name: x\nrequests:\n  - kind: dense\n    size: 8\n    fusion: rrf\n    rrf_k: 60\n    weights: [2.0, 1.0]\n    prefetch:\n      - using: dense\n        size: 8\n        limit: 200\n      - using: bm25\n        kind: sparse\n        limit: 200\n        source: { vocab_size: 1000, length: 10 }\n";

    const TEXT_YAML: &str = "collection:\n  name: x\nrequests:\n  - kind: text\n    using: body\n    k: 1.5\n    b: 0.25\n    filters:\n      - name: color\n        type: keyword\n        source: { cardinality: 5 }\n";

    fn text_processor(extra: &[&str]) -> anyhow::Result<ConfigSearchProcessor> {
        let mut argv = vec!["bfb"];
        argv.extend_from_slice(extra);
        ConfigSearchProcessor::new(
            Args::parse_from(argv),
            &parse(TEXT_YAML, "test").unwrap(),
            Arc::new(AtomicBool::new(false)),
            vec![],
        )
    }

    /// A text request ranks by BM25 over the payload field named in `using`, with
    /// its own k and b, and sends no vector.
    #[test]
    fn builds_a_text_request() {
        let p = text_processor(&[]).unwrap();
        let q = p.generator.make_query(0, &mut rand::rng());
        let request = p
            .create_request_builder(
                q.filter,
                None,
                q.text.map(MainQuery::Text),
                q.prefetch,
                q.fusion,
                q.rerank,
                SearchParamsBuilder::default(),
            )
            .build();
        assert_eq!(request.using.as_deref(), Some("body"));
        assert!(request.filter.is_some());
        let Some(QueryVariant::Text(text)) = request.query.and_then(|q| q.variant) else {
            panic!("expected a text query");
        };
        let Some(text_query::Scoring::Bm25(bm25)) = text.scoring else {
            panic!("expected BM25 params");
        };
        assert_eq!((bm25.k, bm25.b), (Some(1.5), Some(0.25)));
        assert_eq!(text.query.split(' ').count(), 2);
    }

    #[test]
    fn text_requests_refuse_flags_that_need_a_vector() {
        let err = text_processor(&["--search-quality"]).err().unwrap();
        assert!(err.to_string().contains("exact already"), "{err}");
        let err = text_processor(&["--prefetch", "100"]).err().unwrap();
        assert!(err.to_string().contains("no vector"), "{err}");
        // Filters are allowed, so is ACORN on them.
        assert!(text_processor(&["--acorn"]).is_ok());
    }

    /// A fused request sends its stages and how to combine them, and no vector of its own.
    #[test]
    fn builds_a_hybrid_fusion_request() {
        let config = parse(FUSION_YAML, "test").unwrap();
        let p = ConfigSearchProcessor::new(
            Args::parse_from(vec!["bfb", "--search-hnsw-ef", "64"]),
            &config,
            Arc::new(AtomicBool::new(false)),
            vec![],
        )
        .unwrap();
        let q = p.generator.make_query(0, &mut rand::rng());
        assert!(
            q.dense.is_none(),
            "a fusion query carries no vector of its own"
        );

        let request = p
            .create_request_builder(
                None,
                None,
                None,
                q.prefetch,
                q.fusion,
                None,
                SearchParamsBuilder::default().hnsw_ef(64),
            )
            .build();

        assert!(request.using.is_none());
        let Some(QueryVariant::Rrf(rrf)) = request.query.and_then(|q| q.variant) else {
            panic!("expected a parameterized rrf query");
        };
        assert_eq!((rrf.k, rrf.weights), (Some(60), vec![2.0, 1.0]));

        assert_eq!(request.prefetch.len(), 2);
        assert_eq!(request.prefetch[0].using.as_deref(), Some("dense"));
        assert_eq!(request.prefetch[1].using.as_deref(), Some("bm25"));
        // Both stages run under the run's own search params.
        for stage in &request.prefetch {
            assert_eq!(stage.limit, Some(200));
            assert_eq!(stage.params.as_ref().and_then(|p| p.hnsw_ef), Some(64));
        }
        let Some(QueryVariant::Nearest(sparse)) =
            request.prefetch[1].query.clone().and_then(|q| q.variant)
        else {
            panic!("expected a nearest query on the sparse stage");
        };
        assert!(matches!(sparse.variant, Some(InputVariant::Sparse(s)) if !s.values.is_empty()));
    }

    fn rerank_request(yaml: &str) -> qdrant_client::qdrant::QueryPoints {
        let p = ConfigSearchProcessor::new(
            Args::parse_from(vec![
                "bfb",
                "--search-hnsw-ef",
                "64",
                "--search-limit",
                "10",
            ]),
            &parse(yaml, "test").unwrap(),
            Arc::new(AtomicBool::new(false)),
            vec![],
        )
        .unwrap();
        let q = p.generator.make_query(0, &mut rand::rng());
        assert!(
            q.expected_ids.is_none(),
            "a re-ranked query has no nearest-neighbour truth"
        );
        let main = q
            .dense
            .map(|(query, name)| MainQuery::Vector(query.into_vector_input(), name));
        p.create_request_builder(
            None,
            None,
            main,
            q.prefetch,
            q.fusion,
            q.rerank,
            SearchParamsBuilder::default().hnsw_ef(64),
        )
        .build()
    }

    /// `mmr` sends the request's own vector as a nearest-with-MMR query.
    #[test]
    fn builds_an_mmr_request() {
        let request = rerank_request(
            "collection:\n  name: x\nrequests:\n  - kind: dense\n    using: dense\n    size: 8\n    mmr: { diversity: 0.5, candidates_limit: 100 }\n",
        );
        assert_eq!(request.using.as_deref(), Some("dense"));
        assert!(request.prefetch.is_empty());
        let Some(QueryVariant::NearestWithMmr(n)) = request.query.and_then(|q| q.variant) else {
            panic!("expected a nearest-with-mmr query");
        };
        let mmr = n.mmr.unwrap();
        assert_eq!(
            (mmr.diversity, mmr.candidates_limit),
            (Some(0.5), Some(100))
        );
        assert!(
            matches!(n.nearest.and_then(|v| v.variant), Some(InputVariant::Dense(d)) if d.data.len() == 8)
        );
    }

    /// `formula` finds the vector's nearest `candidates` in one prefetch, which
    /// carries the vector's name, and rescores them by the expression.
    #[test]
    fn builds_a_formula_request() {
        let request = rerank_request(
            "collection:\n  name: x\nrequests:\n  - kind: dense\n    using: dense\n    size: 8\n    formula:\n      expression: { sum: [ \"$score\", { mult: [ 0.1, price ] } ] }\n      defaults: { price: 0 }\n      candidates: 100\n",
        );
        assert!(request.using.is_none());
        assert_eq!(request.prefetch.len(), 1);
        let stage = &request.prefetch[0];
        assert_eq!(stage.using.as_deref(), Some("dense"));
        assert_eq!(stage.limit, Some(100));
        assert_eq!(stage.params.as_ref().and_then(|p| p.hnsw_ef), Some(64));
        assert!(matches!(
            stage.query.clone().and_then(|q| q.variant),
            Some(QueryVariant::Nearest(_))
        ));
        let Some(QueryVariant::Formula(f)) = request.query.and_then(|q| q.variant) else {
            panic!("expected a formula query");
        };
        assert!(f.defaults.contains_key("price"));
        assert_eq!(request.limit, Some(10));
    }

    /// A text stage sends BM25 over its payload field, next to a dense stage, for fusion.
    #[test]
    fn builds_a_dense_and_text_fusion_request() {
        let yaml = "collection:\n  name: x\nrequests:\n  - kind: dense\n    size: 8\n    fusion: rrf\n    prefetch:\n      - using: dense\n        size: 8\n        limit: 100\n      - using: body\n        kind: text\n        limit: 100\n        b: 0.25\n";
        let p = ConfigSearchProcessor::new(
            Args::parse_from(vec!["bfb"]),
            &parse(yaml, "test").unwrap(),
            Arc::new(AtomicBool::new(false)),
            vec![],
        )
        .unwrap();
        let q = p.generator.make_query(0, &mut rand::rng());
        let request = p
            .create_request_builder(
                None,
                None,
                None,
                q.prefetch,
                q.fusion,
                q.rerank,
                SearchParamsBuilder::default(),
            )
            .build();
        assert!(request.using.is_none());
        assert_eq!(request.prefetch[1].using.as_deref(), Some("body"));
        assert_eq!(request.prefetch[1].limit, Some(100));
        let Some(QueryVariant::Text(text)) =
            request.prefetch[1].query.clone().and_then(|q| q.variant)
        else {
            panic!("expected a text query on the second stage");
        };
        let Some(text_query::Scoring::Bm25(bm25)) = text.scoring else {
            panic!("expected BM25 params");
        };
        assert_eq!((bm25.k, bm25.b), (None, Some(0.25)));
        assert_eq!(text.query.split(' ').count(), 2);
    }

    /// Plain `fusion: rrf` with no parameters uses the server's own defaults.
    #[test]
    fn plain_fusion_sends_no_parameters() {
        let yaml = FUSION_YAML.replace("    rrf_k: 60\n    weights: [2.0, 1.0]\n", "");
        let config = parse(&yaml, "test").unwrap();
        let p = ConfigSearchProcessor::new(
            Args::parse_from(vec!["bfb"]),
            &config,
            Arc::new(AtomicBool::new(false)),
            vec![],
        )
        .unwrap();
        let q = p.generator.make_query(0, &mut rand::rng());
        let request = p
            .create_request_builder(
                None,
                None,
                None,
                q.prefetch,
                q.fusion,
                q.rerank,
                SearchParamsBuilder::default(),
            )
            .build();
        assert!(matches!(
            request.query.and_then(|q| q.variant),
            Some(QueryVariant::Fusion(f)) if f == Fusion::Rrf as i32
        ));
    }

    #[test]
    fn acorn_flags_reach_the_search_params() {
        let plain = filtered_processor(&[]).unwrap().search_params().build();
        assert!(plain.acorn.is_none());

        let on = filtered_processor(&["--acorn"])
            .unwrap()
            .search_params()
            .build();
        let acorn = on.acorn.expect("acorn params");
        assert_eq!(acorn.enable, Some(true));
        assert_eq!(acorn.max_selectivity, None);

        let tuned = filtered_processor(&["--acorn", "--acorn-max-selectivity", "0.25"])
            .unwrap()
            .search_params()
            .build();
        assert_eq!(tuned.acorn.unwrap().max_selectivity, Some(0.25));
    }

    fn refusal(result: anyhow::Result<ConfigSearchProcessor>, what: &str) -> String {
        match result {
            Err(err) => err.to_string(),
            Ok(_) => panic!("accepted {what}"),
        }
    }

    const GROUPS_YAML: &str = "collection:\n  name: x\nrequests:\n  - kind: dense\n    size: 8\n    group_by: { key: color, group_size: 3 }\n    filters:\n      - name: tag\n        type: keyword\n        source: { cardinality: 5 }\n";

    fn groups_processor(extra: &[&str]) -> anyhow::Result<ConfigSearchProcessor> {
        let mut argv = vec!["bfb", "--search-limit", "4"];
        argv.extend_from_slice(extra);
        ConfigSearchProcessor::new(
            Args::parse_from(argv),
            &parse(GROUPS_YAML, "test").unwrap(),
            Arc::new(AtomicBool::new(false)),
            vec![],
        )
    }

    /// `group_by` sends the request's query, filter and parameters as a
    /// `QueryPointGroups`: `--search-limit` groups of `group_size` points.
    #[test]
    fn builds_a_groups_request() {
        let p = groups_processor(&["--search-batch-size", "1"]).unwrap();
        let group_by = p.group_by[0].clone().expect("the template groups");
        let q = p.generator.make_query(0, &mut rand::rng());
        let main = q
            .dense
            .map(|(query, name)| MainQuery::Vector(query.into_vector_input(), name));
        let query = p
            .create_request_builder(
                q.filter,
                None,
                main,
                q.prefetch,
                q.fusion,
                q.rerank,
                SearchParamsBuilder::default().hnsw_ef(64),
            )
            .build();
        let groups = groups_request(query.clone(), &group_by, 4, Some(30));
        assert_eq!(groups.group_by, "color");
        assert_eq!((groups.limit, groups.group_size), (Some(4), Some(3)));
        assert_eq!(groups.timeout, Some(30));
        assert_eq!(groups.query, query.query);
        assert!(groups.filter.is_some(), "the request's filter carries over");
        assert_eq!(groups.params, query.params);
    }

    /// `QueryGroups` has no batch form, and groups no exact-search recall.
    #[test]
    fn rejects_group_by_with_a_batch_or_search_quality() {
        let err = refusal(
            groups_processor(&["--search-batch-size", "4"]),
            "a grouped batch",
        );
        assert!(err.contains("--search-batch-size 1"), "{err}");
        let err = refusal(
            groups_processor(&["--search-batch-size", "1", "--search-quality"]),
            "grouped search quality",
        );
        assert!(err.contains("--search-quality"), "{err}");
    }

    /// Qdrant only takes the ACORN path under a filter, so an unfiltered run with the flag
    /// on would report the ordinary path under ACORN's name.
    #[test]
    fn rejects_acorn_without_filters() {
        let err = refusal(processor(&["--acorn"]), "acorn without filters");
        assert!(
            err.contains("needs a config whose requests carry `filters`"),
            "{err}"
        );
    }

    #[test]
    fn rejects_acorn_with_exact_search() {
        let err = refusal(
            filtered_processor(&["--acorn", "--search-exact"]),
            "acorn with an exact search",
        );
        assert!(err.contains("skips the graph"), "{err}");
    }

    #[test]
    fn rejects_acorn_selectivity_misuse() {
        let no_flag = refusal(
            filtered_processor(&["--acorn-max-selectivity", "0.3"]),
            "a selectivity without --acorn",
        );
        assert!(no_flag.contains("needs --acorn"), "{no_flag}");

        let out_of_range = refusal(
            filtered_processor(&["--acorn", "--acorn-max-selectivity", "1.5"]),
            "a selectivity above 1.0",
        );
        assert!(
            out_of_range.contains("between 0.0 and 1.0"),
            "{out_of_range}"
        );
    }

    #[test]
    fn builds_prefetch_then_multivector_rescore() {
        let p = processor(&[]).unwrap();
        let q = p.generator.make_query(0, &mut rand::rng());
        let (query, using) = q.dense.unwrap();
        let request = p
            .create_request_builder(
                None,
                None,
                Some(MainQuery::Vector(query.into_vector_input(), using)),
                q.prefetch,
                q.fusion,
                // As search() builds it from --search-hnsw-ef.
                None,
                SearchParamsBuilder::default().hnsw_ef(64),
            )
            .build();

        assert_eq!(request.using.as_deref(), Some("colbert"));
        let Some(QueryVariant::Nearest(input)) = request.query.and_then(|q| q.variant) else {
            panic!("expected a nearest query");
        };
        assert!(matches!(input.variant, Some(InputVariant::MultiDense(m)) if m.vectors.len() == 4));

        assert_eq!(request.prefetch.len(), 1);
        let prefetch = &request.prefetch[0];
        assert_eq!(prefetch.using.as_deref(), Some("dense"));
        assert_eq!(prefetch.limit, Some(50));
        assert_eq!(prefetch.params.as_ref().and_then(|p| p.hnsw_ef), Some(64));
        let Some(QueryVariant::Nearest(input)) = prefetch.query.clone().and_then(|q| q.variant)
        else {
            panic!("expected a nearest prefetch query");
        };
        assert!(matches!(input.variant, Some(InputVariant::Dense(d)) if d.data.len() == 6));
    }

    #[test]
    fn prefetch_stage_gets_the_run_search_params() {
        let p = processor(&[]).unwrap();
        let q = p.generator.make_query(0, &mut rand::rng());
        let (query, using) = q.dense.unwrap();
        let request = p
            .create_request_builder(
                None,
                None,
                Some(MainQuery::Vector(query.into_vector_input(), using)),
                q.prefetch,
                q.fusion,
                None,
                SearchParamsBuilder::default().exact(true).hnsw_ef(64),
            )
            .build();
        assert_eq!(
            request.prefetch[0].params.as_ref().and_then(|p| p.exact),
            Some(true)
        );
    }

    #[test]
    fn rejects_search_quality_and_short_prefetch_limit() {
        let err = processor(&["--search-quality"]).err().unwrap().to_string();
        assert!(err.contains("--search-quality is not supported"), "{err}");
        let err = processor(&["--search-limit", "100"])
            .err()
            .unwrap()
            .to_string();
        assert!(err.contains("below --search-limit"), "{err}");
    }

    #[test]
    fn rejects_cli_prefetch_with_config_prefetch() {
        let err = processor(&["--prefetch", "10"]).err().unwrap().to_string();
        assert!(err.contains("--prefetch cannot be combined"), "{err}");
    }
}
