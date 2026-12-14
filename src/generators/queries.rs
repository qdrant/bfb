//! Search query generation for the YAML-config path ([`ConfigSearchGenerator`]).

use std::collections::HashSet;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};

use anyhow::Context;
use qdrant_client::qdrant::{
    Condition, Filter, GeoPoint, GeoRadius, Range, RepeatedStrings, SparseIndices, VectorInput,
    r#match::MatchValue,
};
use rand::Rng;
use rand::RngExt;
use rand::distr::Distribution;
use rand::seq::IndexedRandom;

use super::random::{
    DEFAULT_VOCAB_SIZE, create_zipf, random_dense_vector, random_keyword, random_sparse_vector,
    random_text,
};
use crate::config::search::{
    FilterPayloadConfig, FusionKind, PrefetchKind, SearchConfig, SearchRequestConfig,
    TextQuerySource,
};
use crate::config::{
    DatatypeKind, DistributionKind, FileStrategy, PayloadSourceKind, PayloadType, SparseKind,
    VectorSource,
};
use crate::dataset::{DatasetReader, default_datasets_dir, ensure_local_file};
use crate::fbin_reader::FBinReader;

const GEO_CENTER_LAT: f64 = 52.52437;
const GEO_CENTER_LON: f64 = 13.41053;
const GEO_SPREAD_DEG: f64 = 1.0;
const GEO_RADIUS_METERS_MIN: f64 = 1000.0;
const GEO_RADIUS_METERS_MAX: f64 = 50000.0;

/// A dense query: one vector, or several sub-vectors for a multivector.
#[derive(Debug, Clone, PartialEq)]
pub enum DenseQuery {
    Single(Vec<f32>),
    Multi(Vec<Vec<f32>>),
}

impl DenseQuery {
    pub fn into_vector_input(self) -> VectorInput {
        match self {
            DenseQuery::Single(vector) => VectorInput::new_dense(vector),
            DenseQuery::Multi(vectors) => VectorInput::new_multi(vectors),
        }
    }
}

/// The first stage of a two-stage query.
#[derive(Debug, Clone)]
pub struct GeneratedPrefetch {
    pub query: PrefetchQuery,
    pub using: String,
    pub limit: u64,
}

/// What one prefetch stage searches with.
#[derive(Debug, Clone)]
pub enum PrefetchQuery {
    Dense(Vec<f32>),
    Sparse(Vec<f32>, SparseIndices),
    Text(GeneratedText),
}

/// How a query's prefetches are combined, when it fuses them instead of rescoring.
#[derive(Debug, Clone)]
pub struct FusionSpec {
    pub kind: FusionKind,
    pub rrf_k: Option<u32>,
    pub weights: Option<Vec<f32>>,
}

/// How a dense query re-ranks its own nearest neighbours.
#[derive(Debug, Clone)]
pub enum Rerank {
    /// Maximal marginal relevance over them.
    Mmr(qdrant_client::qdrant::Mmr),
    /// A formula over the nearest `candidates`, sent as their one prefetch.
    Formula {
        formula: Box<qdrant_client::qdrant::Formula>,
        candidates: u64,
    },
}

/// A BM25 query over a payload field's text index.
#[derive(Debug, Clone, PartialEq)]
pub struct GeneratedText {
    pub query: String,
    /// The payload field, sent as the request's `using`.
    pub using: String,
    pub k: Option<f32>,
    pub b: Option<f32>,
}

/// One query vector plus optional filter, ready to be turned into a gRPC request.
#[derive(Debug, Clone)]
pub struct GeneratedQuery {
    pub dense: Option<(DenseQuery, Option<String>)>,
    pub sparse: Option<(Vec<f32>, SparseIndices, String)>,
    /// A text (BM25) query; the request then sends no vector.
    pub text: Option<GeneratedText>,
    pub filter: Option<Filter>,
    /// Sparse-vector IDF corpus: restricts which points the IDF statistics are
    /// computed over. `None` ⇒ collection-wide (global) statistics.
    pub idf_corpus: Option<Filter>,
    /// Ground-truth nearest-neighbor point ids for this query, present only
    /// when the request draws queries from a reference dataset. Used to measure
    /// search accuracy (recall) against the dataset's known answers.
    pub expected_ids: Option<Vec<u64>>,
    /// Present for a two-stage query: its candidates are what the main query rescores.
    pub prefetch: Vec<GeneratedPrefetch>,
    /// Set when the prefetches are fused rather than rescored; the query then
    /// carries no vector of its own.
    pub fusion: Option<FusionSpec>,
    /// The dataset row's relevant ids, for nDCG; set for dense, fused and dataset-text queries.
    pub relevance: Option<Relevance>,
    /// Set when a dense query re-ranks its nearest neighbours (MMR or a formula).
    pub rerank: Option<Rerank>,
}

/// Point ids judged relevant to one query of a dataset's query set.
#[derive(Debug, Clone, PartialEq)]
pub struct Relevance {
    /// The row's index in the query set, so a query the cursor revisits counts once.
    pub query_idx: usize,
    pub ids: Vec<u64>,
}

/// A reference dataset's query set, held in memory, with a cursor that hands out
/// consecutive query indices so every query in the set is exercised.
///
/// The whole set is read once when the dataset is opened rather than a row at a
/// time during the benchmark. Resolving a row on demand meant reopening the
/// file and parsing the JSON twice per search — for a 2048-d query that is
/// ~45 KB of text each way, enough client-side work to outweigh the search being
/// timed. Parsed form is far smaller than the file: a 10k x 2048-d set is ~82 MB.
struct QueryDataset {
    vectors: QueryVectors,
    /// The same queries as single vectors, indexed alongside `vectors`, for a
    /// two-stage query whose first stage searches a different vector.
    prefetch_vectors: Option<Vec<Vec<f32>>>,
    /// No prefetch vectors shipped: a dense stage searches with the query's own vector.
    prefetch_is_query: bool,
    /// Each query in words, for a text stage reading the same row.
    texts: Option<Vec<String>>,
    /// Ground-truth nearest-neighbor ids per query, used to score recall.
    ground_truth: Vec<Vec<u64>>,
    /// Relevant ids per query, parallel to `ground_truth`; `None` for a row without them.
    relevant_ids: Vec<Option<Vec<u64>>>,
    /// Filter each query was answered under, parallel to `vectors`. Its ground
    /// truth only holds for a search that applies it, so this is not optional
    /// decoration — dropping it scores the search against the answers to a
    /// different question.
    filters: Vec<Option<Filter>>,
    num_queries: usize,
    cursor: AtomicUsize,
}

/// Query vectors in whichever form the request that opened the dataset needs.
enum QueryVectors {
    Dense(Vec<Vec<f32>>),
    /// ColBERT-style queries: several sub-vectors each.
    MultiDense(Vec<Vec<Vec<f32>>>),
    /// Kept pre-split as (values, indices) so no per-request unzip is needed.
    Sparse(Vec<(Vec<f32>, Vec<u32>)>),
}

/// A sparse query drawn from a dataset query set: the `(values, indices)`
/// vector, the ground truth it is scored against, and the filter that ground
/// truth assumes.
type SparseDatasetQuery = ((Vec<f32>, SparseIndices), Option<Vec<u64>>, Option<Filter>);

/// One row of a dense query set, with everything a request built from it needs.
struct DatasetQuery {
    vector: DenseQuery,
    expected_ids: Option<Vec<u64>>,
    /// The filter the ground truth assumes.
    filter: Option<Filter>,
    /// The vector a dense prefetch stage searches with.
    prefetch: Option<Vec<f32>>,
    /// The query in words, for a text stage.
    text: Option<String>,
    relevance: Option<Relevance>,
}

/// Which kind of query a request will draw from a dataset.
#[derive(Clone, Copy)]
enum QueryKind {
    Dense,
    Sparse,
}

impl QueryDataset {
    /// Next query index to use, wrapping around the query set.
    fn next_index(&self) -> usize {
        self.cursor.fetch_add(1, Ordering::Relaxed) % self.num_queries
    }
}

impl DatasetQuery {
    /// A query no dataset supplied: no ground truth, filter, prefetch vector or text.
    fn generated(vector: DenseQuery) -> Self {
        DatasetQuery {
            vector,
            expected_ids: None,
            filter: None,
            prefetch: None,
            text: None,
            relevance: None,
        }
    }
}

/// Every query's text, failing on the first row without one, since a text stage
/// with no words would still run and fuse one list.
fn query_texts(texts: Vec<Option<String>>, dataset: &str) -> anyhow::Result<Vec<String>> {
    texts
        .into_iter()
        .enumerate()
        .map(|(idx, text)| {
            text.with_context(|| {
                format!(
                    "dataset {dataset:?}: query {idx} has no `text`; a dataset text source \
                     needs one on every row"
                )
            })
        })
        .collect()
}

struct RequestState {
    dense_reader: Option<FBinReader>,
    /// Reference dataset used as the query source (dense or sparse).
    query_dataset: Option<QueryDataset>,
    sparse_zipf: Option<rand_distr::Zipf<f64>>,
    /// Text requests with a file source: every query, read once at startup.
    text_queries: Option<Vec<String>>,
    /// Relevant ids parallel to `text_queries`, for a dataset text source.
    text_relevant_ids: Vec<Option<Vec<u64>>>,
    /// Next text of a dataset text request; shared by every worker, like a query set's.
    text_cursor: AtomicUsize,
    /// Text requests with a zipf-distributed random source.
    text_zipf: Option<rand_distr::Zipf<f64>>,
    /// Parallel to the request's prefetches; `Some` only for zipf-distributed text stages.
    prefetch_text_zipf: Vec<Option<rand_distr::Zipf<f64>>>,
    filters: FilterGenerator,
    /// Sparse requests only: conditions defining the IDF corpus.
    idf_corpus: FilterGenerator,
}

/// Builds a random payload filter from a list of [`FilterPayloadConfig`].
///
/// Shared by `bfb search --file` and `bfb scroll --file`: the filter half of a
/// request is the same in both, only the query half differs.
pub struct FilterGenerator {
    filters: Vec<FilterPayloadConfig>,
    /// Parallel to `filters`; `Some` only for zipf-distributed text fields.
    text_zipf: Vec<Option<rand_distr::Zipf<f64>>>,
    /// Parallel to `filters`; `Some` only for clustered geo fields.
    geo_clusters: Vec<Option<Vec<(f64, f64)>>>,
}

impl FilterGenerator {
    pub fn new(filters: &[FilterPayloadConfig], rng: &mut impl Rng) -> Self {
        FilterGenerator {
            filters: filters.to_vec(),
            text_zipf: filters.iter().map(Self::maybe_text_zipf).collect(),
            geo_clusters: filters
                .iter()
                .map(|f| Self::maybe_geo_clusters(f, rng))
                .collect(),
        }
    }

    fn maybe_text_zipf(filter: &FilterPayloadConfig) -> Option<rand_distr::Zipf<f64>> {
        (filter.kind == PayloadType::Text && filter.source.distribution == DistributionKind::Zipf)
            .then(|| create_zipf(filter.source.vocab_size.unwrap_or(DEFAULT_VOCAB_SIZE)))
    }

    fn maybe_geo_clusters(
        filter: &FilterPayloadConfig,
        rng: &mut impl Rng,
    ) -> Option<Vec<(f64, f64)>> {
        (filter.kind == PayloadType::Geo && filter.source.kind == PayloadSourceKind::RandomClusters)
            .then(|| {
                let count = filter.source.clusters.unwrap_or(10);
                (0..count)
                    .map(|_| {
                        (
                            GEO_CENTER_LAT + rng.random_range(-GEO_SPREAD_DEG..GEO_SPREAD_DEG),
                            GEO_CENTER_LON + rng.random_range(-GEO_SPREAD_DEG..GEO_SPREAD_DEG),
                        )
                    })
                    .collect()
            })
    }

    /// Materialize one random filter. `None` when no filters are configured.
    pub fn build(&self, rng: &mut impl Rng) -> Option<Filter> {
        if self.filters.is_empty() {
            return None;
        }

        let mut filter = Filter {
            should: vec![],
            must: vec![],
            must_not: vec![],
            min_should: None,
        };

        for (i, fp) in self.filters.iter().enumerate() {
            let src = &fp.source;
            match fp.kind {
                PayloadType::Keyword => {
                    let card = src.cardinality.unwrap_or(100);
                    let mult = src.length_multiplier.unwrap_or(1);
                    let condition = if let Some(len) = fp.match_prefix {
                        // Truncate a generated value: shorter prefixes match more
                        // keywords, which is the selectivity knob here.
                        let keyword = random_keyword(rng, card, mult);
                        let prefix: String = keyword.chars().take(len).collect();
                        MatchValue::Prefix(prefix)
                    } else if let Some(match_any) = fp.match_any {
                        MatchValue::Keywords(RepeatedStrings {
                            strings: (0..match_any)
                                .map(|_| random_keyword(rng, card, mult))
                                .collect(),
                        })
                    } else {
                        MatchValue::Keyword(random_keyword(rng, card, mult))
                    };
                    filter.must.push(Condition::matches(&fp.name, condition));
                }
                PayloadType::Integer => {
                    let min = src.min.unwrap_or(0.0) as i64;
                    let max = src.max.unwrap_or(100.0) as i64;
                    let max = max.max(min + 1);
                    let rand_int = rng.random_range(min..max);
                    filter.must.push(Condition::range(
                        &fp.name,
                        Range {
                            gt: None,
                            gte: Some(rand_int as f64),
                            lt: None,
                            lte: None,
                        },
                    ));
                }
                PayloadType::Float => {
                    filter.must.push(Condition::range(
                        &fp.name,
                        Range {
                            gt: None,
                            gte: Some(0.0),
                            lt: None,
                            lte: None,
                        },
                    ));
                }
                PayloadType::Bool => {
                    filter.must.push(Condition::matches(
                        &fp.name,
                        rng.random_bool(src.true_ratio.unwrap_or(0.5)),
                    ));
                }
                PayloadType::Uuid => {
                    filter.must.push(Condition::matches(
                        &fp.name,
                        uuid::Uuid::new_v4().to_string(),
                    ));
                }
                PayloadType::Geo => {
                    let (lat, lon) = match self.geo_clusters.get(i).and_then(|c| c.as_ref()) {
                        Some(centers) => {
                            let &(clat, clon) = centers.choose(rng).unwrap();
                            (
                                clat + rng.random_range(-GEO_SPREAD_DEG..GEO_SPREAD_DEG),
                                clon + rng.random_range(-GEO_SPREAD_DEG..GEO_SPREAD_DEG),
                            )
                        }
                        None => (
                            GEO_CENTER_LAT + rng.random_range(-GEO_SPREAD_DEG..GEO_SPREAD_DEG),
                            GEO_CENTER_LON + rng.random_range(-GEO_SPREAD_DEG..GEO_SPREAD_DEG),
                        ),
                    };
                    let radius = rng.random_range(GEO_RADIUS_METERS_MIN..GEO_RADIUS_METERS_MAX);
                    filter.must.push(Condition::geo_radius(
                        &fp.name,
                        GeoRadius {
                            center: Some(GeoPoint { lat, lon }),
                            radius: radius as f32,
                        },
                    ));
                }
                PayloadType::Text => {
                    let min_len = src.min_length.unwrap_or(2);
                    let max_len = src.max_length.unwrap_or(min_len).max(min_len);
                    let len = if max_len > min_len {
                        rng.random_range(min_len..=max_len)
                    } else {
                        min_len
                    };
                    let text = match self.text_zipf.get(i).and_then(|z| z.as_ref()) {
                        Some(zipf) => random_text(rng, len, zipf),
                        None => (0..len)
                            .map(|_| {
                                format!(
                                    "word_{}",
                                    rng.random_range(
                                        0..src.vocab_size.unwrap_or(DEFAULT_VOCAB_SIZE)
                                    )
                                )
                            })
                            .collect::<Vec<_>>()
                            .join(" "),
                    };
                    filter.must.push(Condition::matches_text(&fp.name, text));
                }
                PayloadType::Datetime => {}
            }
        }

        if filter.must.is_empty() {
            None
        } else {
            Some(filter)
        }
    }
}

/// Generates search queries from a parsed YAML [`SearchConfig`].
pub struct ConfigSearchGenerator {
    config: SearchConfig,
    per_request: Vec<RequestState>,
}

/// Random BM25 query words, drawn as `word_<id>` like generated text payloads.
fn random_text_query(
    rng: &mut impl Rng,
    source: &TextQuerySource,
    zipf: Option<&rand_distr::Zipf<f64>>,
) -> String {
    let TextQuerySource::Random {
        vocab_size,
        min_length,
        max_length,
        ..
    } = source
    else {
        unreachable!("validation allows only random text here");
    };
    let len = if max_length > min_length {
        rng.random_range(*min_length..=*max_length)
    } else {
        *min_length
    };
    match zipf {
        Some(zipf) => random_text(rng, len, zipf),
        None => (0..len)
            .map(|_| format!("word_{}", rng.random_range(0..*vocab_size)))
            .collect::<Vec<_>>()
            .join(" "),
    }
}

impl ConfigSearchGenerator {
    pub fn new(config: &SearchConfig) -> anyhow::Result<Self> {
        Self::new_with_datasets_dir(config, &default_datasets_dir())
    }

    pub fn new_with_datasets_dir(
        config: &SearchConfig,
        datasets_dir: &Path,
    ) -> anyhow::Result<Self> {
        let mut rng = rand::rng();
        let mut per_request = Vec::with_capacity(config.requests.len());

        for req in &config.requests {
            let (text_queries, text_relevant_ids, text_zipf) = match req {
                SearchRequestConfig::Text {
                    source: TextQuerySource::File { path, .. },
                    ..
                } => (
                    Some(Self::read_text_queries(datasets_dir, path)?),
                    Vec::new(),
                    None,
                ),
                SearchRequestConfig::Text {
                    source:
                        TextQuerySource::Dataset {
                            dataset: Some(dataset),
                        },
                    ..
                } => {
                    let rows = DatasetReader::open(datasets_dir, dataset)?
                        .read_dense_query_set()
                        .with_context(|| {
                            format!("failed to read query set of {:?}", dataset.name)
                        })?;
                    let (texts, relevant_ids) = rows
                        .into_iter()
                        .map(|row| (row.text, row.relevant_ids))
                        .unzip();
                    (Some(query_texts(texts, &dataset.name)?), relevant_ids, None)
                }
                SearchRequestConfig::Text {
                    source:
                        TextQuerySource::Random {
                            vocab_size,
                            distribution: DistributionKind::Zipf,
                            ..
                        },
                    ..
                } => (None, Vec::new(), Some(create_zipf(*vocab_size))),
                _ => (None, Vec::new(), None),
            };
            let (dense_reader, query_dataset, sparse_zipf, filters, idf_corpus) = match req {
                SearchRequestConfig::Text { filters, .. } => {
                    (None, None, None, filters, [].as_slice())
                }
                SearchRequestConfig::Dense {
                    source,
                    filters,
                    prefetch,
                    ..
                } => {
                    let (dense_reader, query_dataset) = match source {
                        VectorSource::File { path, .. } => {
                            let local = ensure_local_file(datasets_dir, path)?;
                            (Some(FBinReader::new(&local)?), None)
                        }
                        VectorSource::Dataset { dataset } => (
                            None,
                            Some(Self::open_query_dataset(
                                dataset,
                                datasets_dir,
                                QueryKind::Dense,
                                !prefetch.is_empty(),
                                prefetch.iter().any(|p| {
                                    matches!(p.text, Some(TextQuerySource::Dataset { .. }))
                                }),
                            )?),
                        ),
                        VectorSource::Random => (None, None),
                    };
                    (dense_reader, query_dataset, None, filters, [].as_slice())
                }
                SearchRequestConfig::Sparse {
                    source,
                    filters,
                    idf_corpus,
                    ..
                } => {
                    if source.kind == SparseKind::Dataset {
                        let dataset = source
                            .dataset
                            .as_ref()
                            .context("sparse dataset query source is missing dataset fields")?;
                        (
                            None,
                            Some(Self::open_query_dataset(
                                dataset,
                                datasets_dir,
                                QueryKind::Sparse,
                                false,
                                false,
                            )?),
                            None,
                            filters,
                            idf_corpus.as_slice(),
                        )
                    } else {
                        (
                            None,
                            None,
                            (source.distribution == DistributionKind::Zipf)
                                .then(|| create_zipf(source.vocab_size)),
                            filters,
                            idf_corpus.as_slice(),
                        )
                    }
                }
            };

            let prefetch_text_zipf = req
                .prefetches()
                .iter()
                .map(|p| match &p.text {
                    Some(TextQuerySource::Random {
                        vocab_size,
                        distribution: DistributionKind::Zipf,
                        ..
                    }) if p.kind == PrefetchKind::Text => Some(create_zipf(*vocab_size)),
                    _ => None,
                })
                .collect();
            per_request.push(RequestState {
                dense_reader,
                query_dataset,
                sparse_zipf,
                text_queries,
                text_relevant_ids,
                text_cursor: AtomicUsize::new(0),
                text_zipf,
                prefetch_text_zipf,
                filters: FilterGenerator::new(filters, &mut rng),
                idf_corpus: FilterGenerator::new(idf_corpus, &mut rng),
            });
        }

        Ok(ConfigSearchGenerator {
            config: config.clone(),
            per_request,
        })
    }

    /// A text request's query file, one query per line, read once so file I/O
    /// stays out of the timed path. Blank lines are skipped; an empty file fails
    /// here rather than part-way through a benchmark.
    fn read_text_queries(datasets_dir: &Path, path: &str) -> anyhow::Result<Vec<String>> {
        let local = ensure_local_file(datasets_dir, path)?;
        let text = std::fs::read_to_string(&local)
            .with_context(|| format!("failed to read text queries from {}", local.display()))?;
        let queries: Vec<String> = text
            .lines()
            .map(str::trim)
            .filter(|line| !line.is_empty())
            .map(str::to_string)
            .collect();
        if queries.is_empty() {
            anyhow::bail!("text query file {} holds no queries", local.display());
        }
        Ok(queries)
    }

    /// Open a reference dataset as a query source and read its entire query set
    /// into memory, requiring it to ship one (ann-benchmarks `test`/`neighbors`,
    /// or `tests.jsonl` / `queries.csr`+`results.gt`).
    ///
    /// Reading it all here is what keeps file I/O and JSON parsing out of the
    /// timed request path, so a query set that is missing, truncated, or of the
    /// wrong kind fails at startup rather than part-way through a benchmark.
    /// Turn one query row's raw `conditions` into a filter, naming the row on
    /// failure so a bad line in a 10k-query set is findable.
    fn parse_conditions(
        conditions: &Option<serde_json::Value>,
        dataset: &str,
        idx: usize,
    ) -> anyhow::Result<Option<Filter>> {
        crate::dataset::parse_query_conditions(conditions.as_ref())
            .with_context(|| format!("dataset {dataset:?}, query {idx}"))
    }

    fn open_query_dataset(
        dataset: &crate::dataset::DatasetConfig,
        datasets_dir: &Path,
        kind: QueryKind,
        needs_prefetch: bool,
        needs_text: bool,
    ) -> anyhow::Result<QueryDataset> {
        let reader = DatasetReader::open(datasets_dir, dataset)?;
        let num_queries = reader.num_queries();
        if num_queries == 0 {
            anyhow::bail!(
                "dataset {:?} has no query set; cannot use it as a search query source",
                dataset.name
            );
        }

        // Conditions are parsed once here, so a malformed query set fails at
        // startup and the timed path only ever clones a ready-made filter.
        let mut filters: Vec<Option<Filter>> = Vec::with_capacity(num_queries);
        let mut row_texts: Vec<Option<String>> = Vec::new();
        let mut relevant_ids: Vec<Option<Vec<u64>>> = Vec::new();
        let (vectors, ground_truth) = match kind {
            // A multivector dataset's query set is ragged, so a dense request
            // reading from one sends the query's sub-vectors, not a lone vector.
            QueryKind::Dense if reader.is_multivector() => {
                let rows = reader.read_multi_dense_query_set().with_context(|| {
                    format!(
                        "failed to read multivector query set of dataset {:?}",
                        dataset.name
                    )
                })?;
                let mut vectors = Vec::with_capacity(rows.len());
                let mut ground_truth = Vec::with_capacity(rows.len());
                for (idx, row) in rows.into_iter().enumerate() {
                    vectors.push(row.vector);
                    ground_truth.push(row.ground_truth);
                    filters.push(Self::parse_conditions(&row.conditions, &dataset.name, idx)?);
                    row_texts.push(row.text);
                    relevant_ids.push(row.relevant_ids);
                }
                (QueryVectors::MultiDense(vectors), ground_truth)
            }
            QueryKind::Dense => {
                let rows = reader.read_dense_query_set().with_context(|| {
                    format!(
                        "failed to read dense query set of dataset {:?}",
                        dataset.name
                    )
                })?;
                let mut vectors = Vec::with_capacity(rows.len());
                let mut ground_truth = Vec::with_capacity(rows.len());
                for (idx, row) in rows.into_iter().enumerate() {
                    vectors.push(row.vector);
                    ground_truth.push(row.ground_truth);
                    filters.push(Self::parse_conditions(&row.conditions, &dataset.name, idx)?);
                    row_texts.push(row.text);
                    relevant_ids.push(row.relevant_ids);
                }
                (QueryVectors::Dense(vectors), ground_truth)
            }
            QueryKind::Sparse => {
                let rows = reader.read_sparse_query_set().with_context(|| {
                    format!(
                        "failed to read sparse query set of dataset {:?}",
                        dataset.name
                    )
                })?;
                let mut vectors = Vec::with_capacity(rows.len());
                let mut ground_truth = Vec::with_capacity(rows.len());
                for (idx, row) in rows.into_iter().enumerate() {
                    // Pre-split into (values, indices) so no per-request unzip is needed.
                    let (indices, values): (Vec<u32>, Vec<f32>) = row.vector.into_iter().unzip();
                    vectors.push((values, indices));
                    ground_truth.push(row.ground_truth);
                    filters.push(Self::parse_conditions(&row.conditions, &dataset.name, idx)?);
                }
                (QueryVectors::Sparse(vectors), ground_truth)
            }
        };

        let filtered = filters.iter().filter(|f| f.is_some()).count();
        if filtered > 0 {
            println!(
                "Dataset {:?}: {filtered} of {num_queries} queries carry filter \
                 conditions; applying them (their ground truth assumes it).",
                dataset.name
            );
        }

        // The prefetch searches a different vector of the same point, so its
        // query must be the same query: drawn from the set by the same index,
        // never generated beside it.
        // A single-vector query set with no prefetch vectors: the row's own vector
        // serves the dense stage, so it is the same query by construction.
        let prefetch_is_query = needs_prefetch
            && !reader.has_prefetch_queries()
            && matches!(vectors, QueryVectors::Dense(_));
        let prefetch_vectors = if needs_prefetch && !prefetch_is_query {
            if !reader.has_prefetch_queries() {
                anyhow::bail!(
                    "dataset {:?} ships no queries/prefetch.npy, but the request has a \
                     prefetch; the prefetch stage needs the same queries in single-vector form",
                    dataset.name
                );
            }
            let mut rows = Vec::with_capacity(num_queries);
            for idx in 0..num_queries {
                rows.push(reader.query_prefetch_vector(idx).with_context(|| {
                    format!(
                        "failed to read prefetch query {idx} of dataset {:?}",
                        dataset.name
                    )
                })?);
            }
            Some(rows)
        } else {
            None
        };

        let texts = if needs_text {
            Some(query_texts(row_texts, &dataset.name)?)
        } else {
            None
        };

        Ok(QueryDataset {
            vectors,
            prefetch_vectors,
            prefetch_is_query,
            texts,
            ground_truth,
            relevant_ids,
            filters,
            num_queries,
            cursor: AtomicUsize::new(0),
        })
    }

    /// Pick a random request template and materialize one query from it.
    #[allow(dead_code)]
    pub fn make_query(&self, req_id: usize, rng: &mut impl Rng) -> GeneratedQuery {
        let template_idx = self.random_template_idx(rng);
        self.make_query_for(template_idx, req_id, rng)
    }

    pub fn random_template_idx(&self, rng: &mut impl Rng) -> usize {
        rng.random_range(0..self.config.requests.len())
    }

    /// Materialize a query from a specific request template.
    pub fn make_query_for(
        &self,
        template_idx: usize,
        req_id: usize,
        rng: &mut impl Rng,
    ) -> GeneratedQuery {
        let template = &self.config.requests[template_idx];
        let state = &self.per_request[template_idx];

        match template {
            SearchRequestConfig::Dense {
                using,
                size,
                datatype,
                source,
                filters: _,
                multivector,
                prefetch,
                fusion,
                rrf_k,
                weights,
                mmr,
                formula,
                group_by: _,
            } => {
                let DatasetQuery {
                    vector,
                    expected_ids,
                    filter: dataset_filter,
                    prefetch: dataset_prefetch,
                    text: mut dataset_text,
                    relevance,
                } = if let Some(query_dataset) = &state.query_dataset {
                    Self::read_dataset_query(query_dataset)
                } else if let Some(multivector) = multivector {
                    // Validation allows multivector only with random queries.
                    let is_uint = *datatype == DatatypeKind::Uint8;
                    let vectors = (0..multivector.count)
                        .map(|_| random_dense_vector(rng, *size as usize, is_uint))
                        .collect();
                    DatasetQuery::generated(DenseQuery::Multi(vectors))
                } else {
                    let vector = Self::gen_dense_vector(
                        rng,
                        *size as usize,
                        *datatype,
                        source,
                        state.dense_reader.as_ref(),
                        req_id,
                    );
                    DatasetQuery::generated(DenseQuery::Single(vector))
                };
                // A dataset supplies the prefetch's own query, for the first dense stage;
                // every other stage generates one.
                let mut dataset_prefetch = dataset_prefetch;
                let prefetch = prefetch
                    .iter()
                    .zip(&state.prefetch_text_zipf)
                    .map(|(p, zipf)| GeneratedPrefetch {
                        query: match p.kind {
                            PrefetchKind::Dense => {
                                PrefetchQuery::Dense(dataset_prefetch.take().unwrap_or_else(|| {
                                    random_dense_vector(
                                        rng,
                                        p.size as usize,
                                        p.datatype == DatatypeKind::Uint8,
                                    )
                                }))
                            }
                            PrefetchKind::Sparse => {
                                let source = p.source.as_ref().expect("validated sparse source");
                                let (values, indices) = Self::gen_sparse_vector(rng, source, None);
                                PrefetchQuery::Sparse(values, indices)
                            }
                            PrefetchKind::Text => PrefetchQuery::Text(GeneratedText {
                                query: match &p.text {
                                    Some(TextQuerySource::Dataset { .. }) => dataset_text
                                        .take()
                                        .expect("a dataset text stage opens the query set's texts"),
                                    _ => random_text_query(
                                        rng,
                                        &p.text.clone().unwrap_or_default(),
                                        zipf.as_ref(),
                                    ),
                                },
                                using: p.using.clone(),
                                k: p.k,
                                b: p.b,
                            }),
                        },
                        using: p.using.clone(),
                        limit: p.limit,
                    })
                    .collect();
                GeneratedQuery {
                    // A fusion query ranks its prefetches and sends no vector itself.
                    dense: fusion.is_none().then(|| (vector, using.clone())),
                    sparse: None,
                    text: None,
                    filter: dataset_filter.or_else(|| state.filters.build(rng)),
                    idf_corpus: None,
                    // Ground truth describes the dense search alone, not a fused
                    // or re-ranked one.
                    expected_ids: if fusion.is_some() || mmr.is_some() || formula.is_some() {
                        None
                    } else {
                        expected_ids
                    },
                    prefetch,
                    fusion: fusion.map(|kind| FusionSpec {
                        kind,
                        rrf_k: *rrf_k,
                        weights: weights.clone(),
                    }),
                    relevance,
                    rerank: match (mmr, formula) {
                        (Some(m), _) => Some(Rerank::Mmr(m.to_mmr())),
                        (_, Some(f)) => Some(Rerank::Formula {
                            formula: Box::new(f.to_formula()),
                            candidates: f.candidates,
                        }),
                        _ => None,
                    },
                }
            }
            SearchRequestConfig::Sparse {
                using,
                source,
                filters: _,
                idf_corpus: _,
            } => {
                let ((values, indices), expected_ids, dataset_filter) =
                    if let Some(query_dataset) = &state.query_dataset {
                        Self::read_sparse_query(query_dataset)
                    } else {
                        (
                            Self::gen_sparse_vector(rng, source, state.sparse_zipf.as_ref()),
                            None,
                            None,
                        )
                    };
                GeneratedQuery {
                    dense: None,
                    fusion: None,
                    sparse: Some((values, indices, using.clone())),
                    text: None,
                    filter: dataset_filter.or_else(|| state.filters.build(rng)),
                    idf_corpus: state.idf_corpus.build(rng),
                    expected_ids,
                    prefetch: Vec::new(),
                    relevance: None,
                    rerank: None,
                }
            }
            SearchRequestConfig::Text {
                using,
                source,
                filters: _,
                k,
                b,
            } => {
                let mut relevance = None;
                let query = match source {
                    TextQuerySource::File { strategy, .. } => {
                        let queries = state
                            .text_queries
                            .as_ref()
                            .expect("a file source is read at startup");
                        let idx = match strategy {
                            FileStrategy::FromStart => req_id % queries.len(),
                            FileStrategy::RandomSample => rng.random_range(0..queries.len()),
                        };
                        queries[idx].clone()
                    }
                    TextQuerySource::Random { .. } => {
                        random_text_query(rng, source, state.text_zipf.as_ref())
                    }
                    TextQuerySource::Dataset { .. } => {
                        let queries = state
                            .text_queries
                            .as_ref()
                            .expect("a dataset source is read at startup");
                        let idx = state.text_cursor.fetch_add(1, Ordering::Relaxed) % queries.len();
                        relevance = state.text_relevant_ids[idx].clone().map(|ids| Relevance {
                            query_idx: idx,
                            ids,
                        });
                        queries[idx].clone()
                    }
                };
                GeneratedQuery {
                    dense: None,
                    sparse: None,
                    text: Some(GeneratedText {
                        query,
                        using: using.clone(),
                        k: *k,
                        b: *b,
                    }),
                    filter: state.filters.build(rng),
                    idf_corpus: None,
                    expected_ids: None,
                    prefetch: Vec::new(),
                    fusion: None,
                    relevance,
                    rerank: None,
                }
            }
        }
    }

    /// Take the next query from a dataset: its vector (one or several
    /// sub-vectors), its ground truth, its filter, and the single-vector form
    /// the prefetch stage searches with.
    ///
    /// One index serves all of them — pairing a query's sub-vectors with
    /// another query's prefetch vector would score the search against the
    /// answers to a different question.
    ///
    /// The kind mismatch cannot happen: the request template that opened the
    /// dataset is the same one reading from it here.
    fn read_dataset_query(query_dataset: &QueryDataset) -> DatasetQuery {
        let idx = query_dataset.next_index();
        let vector = match &query_dataset.vectors {
            QueryVectors::MultiDense(vectors) => DenseQuery::Multi(vectors[idx].clone()),
            QueryVectors::Dense(vectors) => DenseQuery::Single(vectors[idx].clone()),
            QueryVectors::Sparse(_) => {
                panic!("dense request drew from a query set opened as sparse")
            }
        };
        let prefetch = match (&query_dataset.prefetch_vectors, &vector) {
            (Some(vectors), _) => Some(vectors[idx].clone()),
            (None, DenseQuery::Single(v)) if query_dataset.prefetch_is_query => Some(v.clone()),
            _ => None,
        };
        DatasetQuery {
            vector,
            expected_ids: Some(query_dataset.ground_truth[idx].clone()),
            filter: query_dataset.filters[idx].clone(),
            prefetch,
            text: query_dataset.texts.as_ref().map(|texts| texts[idx].clone()),
            relevance: query_dataset
                .relevant_ids
                .get(idx)
                .cloned()
                .flatten()
                .map(|ids| Relevance {
                    query_idx: idx,
                    ids,
                }),
        }
    }

    /// Take the next sparse query vector and its ground-truth ids from a dataset.
    fn read_sparse_query(query_dataset: &QueryDataset) -> SparseDatasetQuery {
        let idx = query_dataset.next_index();
        let QueryVectors::Sparse(vectors) = &query_dataset.vectors else {
            panic!("sparse request drew from a query set opened as dense");
        };
        let (values, indices) = &vectors[idx];
        (
            (
                values.clone(),
                SparseIndices {
                    data: indices.clone(),
                },
            ),
            Some(query_dataset.ground_truth[idx].clone()),
            query_dataset.filters[idx].clone(),
        )
    }

    fn gen_dense_vector(
        rng: &mut impl Rng,
        size: usize,
        datatype: DatatypeKind,
        source: &VectorSource,
        reader: Option<&FBinReader>,
        req_id: usize,
    ) -> Vec<f32> {
        match (source, reader) {
            (VectorSource::File { strategy, .. }, Some(reader)) => {
                let n = reader.num_vectors.max(1) as usize;
                let file_idx = match strategy {
                    FileStrategy::FromStart => req_id % n,
                    FileStrategy::RandomSample => rng.random_range(0..n),
                };
                reader.read_vector(file_idx).to_vec()
            }
            _ => {
                let is_uint = datatype == DatatypeKind::Uint8;
                random_dense_vector(rng, size, is_uint)
            }
        }
    }

    fn gen_sparse_vector(
        rng: &mut impl Rng,
        source: &crate::config::SparseSource,
        zipf: Option<&rand_distr::Zipf<f64>>,
    ) -> (Vec<f32>, SparseIndices) {
        match zipf {
            Some(zipf) => {
                let target = source.length;
                let mut seen = HashSet::new();
                let mut pairs = Vec::with_capacity(target);
                let mut attempts = 0;
                while pairs.len() < target && attempts < target * 8 {
                    attempts += 1;
                    let dim = (zipf.sample(rng) as u32).max(1);
                    if seen.insert(dim) {
                        pairs.push((dim, rng.random_range(0.0..10.0) as f32));
                    }
                }
                let (indices, values): (Vec<_>, Vec<_>) = pairs.into_iter().unzip();
                (values, SparseIndices { data: indices })
            }
            None => {
                let pairs = random_sparse_vector(rng, source.vocab_size, source.length);
                let (indices, values): (Vec<_>, Vec<_>) = pairs.into_iter().unzip();
                (values, SparseIndices { data: indices })
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use qdrant_client::qdrant::condition::ConditionOneOf;

    use super::*;

    fn build_gen(yaml: &str) -> ConfigSearchGenerator {
        let config: SearchConfig = serde_yaml::from_str(yaml).unwrap();
        config.validate().unwrap();
        ConfigSearchGenerator::new(&config).unwrap()
    }

    #[test]
    fn generates_random_text_queries() {
        let generator = build_gen(
            "collection:\n  name: x\nrequests:\n  - kind: text\n    using: body\n    k: 2.0\n    source: { type: random, vocab_size: 50, min_length: 3, max_length: 5, distribution: zipf }\n",
        );
        let mut rng = rand::rng();
        for _ in 0..20 {
            let q = generator.make_query(0, &mut rng);
            assert!(q.dense.is_none() && q.sparse.is_none() && q.fusion.is_none());
            let text = q.text.expect("a text request makes a text query");
            assert_eq!(
                (text.using.as_str(), text.k, text.b),
                ("body", Some(2.0), None)
            );
            let words: Vec<&str> = text.query.split(' ').collect();
            assert!((3..=5).contains(&words.len()), "{}", text.query);
            assert!(words.iter().all(|w| w.starts_with("word_")));
        }
    }

    #[test]
    fn reads_text_queries_from_a_file_in_order() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("queries.txt");
        std::fs::write(
            &path,
            "what is bm25\n\n  how do stemmers work  \nlast one\n",
        )
        .unwrap();
        let yaml = format!(
            "collection:\n  name: x\nrequests:\n  - kind: text\n    using: body\n    source: {{ type: file, path: {}, strategy: from-start }}\n",
            path.display()
        );
        let generator = build_gen(&yaml);
        let mut rng = rand::rng();
        let got: Vec<String> = (0..4)
            .map(|req_id| generator.make_query(req_id, &mut rng).text.unwrap().query)
            .collect();
        // Blank lines skipped, each line trimmed, and the set wraps around.
        assert_eq!(
            got,
            [
                "what is bm25",
                "how do stemmers work",
                "last one",
                "what is bm25"
            ]
        );

        std::fs::write(&path, "\n  \n").unwrap();
        let config: SearchConfig = serde_yaml::from_str(&yaml).unwrap();
        let err = ConfigSearchGenerator::new(&config)
            .err()
            .expect("an empty file fails");
        assert!(err.to_string().contains("holds no queries"), "{err}");
    }

    #[test]
    fn generates_multivector_query_with_prefetch() {
        let generator = build_gen(
            "collection:\n  name: x\nrequests:\n  - kind: dense\n    using: colbert\n    size: 8\n    multivector: { count: 4 }\n    prefetch: { using: dense, size: 6, limit: 50 }\n",
        );
        let q = generator.make_query(0, &mut rand::rng());
        let (query, using) = q.dense.unwrap();
        assert_eq!(using.as_deref(), Some("colbert"));
        match query {
            DenseQuery::Multi(vectors) => {
                assert_eq!(vectors.len(), 4);
                assert!(vectors.iter().all(|v| v.len() == 8));
            }
            other => panic!("expected a multivector query, got {other:?}"),
        }
        let [prefetch] = &q.prefetch[..] else {
            panic!("expected one prefetch stage")
        };
        assert_eq!((prefetch.using.as_str(), prefetch.limit), ("dense", 50));
        assert!(matches!(&prefetch.query, PrefetchQuery::Dense(v) if v.len() == 6));
    }

    #[test]
    fn generates_text_prefetch_stage() {
        let generator = build_gen(
            "collection:\n  name: x\nrequests:\n  - kind: dense\n    size: 8\n    fusion: rrf\n    prefetch:\n      - using: dense\n        size: 8\n        limit: 10\n      - using: body\n        kind: text\n        limit: 10\n        k: 1.2\n        text: { type: random, vocab_size: 50, min_length: 2, max_length: 4, distribution: zipf }\n",
        );
        let mut rng = rand::rng();
        for _ in 0..20 {
            let q = generator.make_query(0, &mut rng);
            let PrefetchQuery::Text(text) = &q.prefetch[1].query else {
                panic!("expected a text stage");
            };
            assert_eq!(
                (text.using.as_str(), text.k, text.b),
                ("body", Some(1.2), None)
            );
            let words: Vec<_> = text.query.split(' ').collect();
            assert!((2..=4).contains(&words.len()), "{}", text.query);
            // Zipf ids run 1..=vocab_size, the same words the text payload is generated from.
            for word in words {
                let id: usize = word.strip_prefix("word_").unwrap().parse().unwrap();
                assert!((1..=50).contains(&id), "{word}");
            }
        }
    }

    #[test]
    fn generates_dense_and_sparse_queries() {
        let generator = build_gen(
            "collection:\n  name: x\nrequests:\n  - kind: dense\n    size: 8\n  - kind: sparse\n    using: bm25\n    source: { vocab_size: 32, length: 6 }\n",
        );
        let mut rng = rand::rng();

        for _ in 0..20 {
            let q = generator.make_query(0, &mut rng);
            assert!(q.dense.is_some() ^ q.sparse.is_some());
        }
    }

    #[test]
    fn dataset_query_source_yields_ground_truth() {
        use hdf5_pure_rust::WritableFile;

        let datasets_dir = tempfile::tempdir().unwrap();
        let h5_path = datasets_dir.path().join("glove/glove.hdf5");
        std::fs::create_dir_all(h5_path.parent().unwrap()).unwrap();
        {
            let mut wf = WritableFile::create(&h5_path).unwrap();
            let train: Vec<f32> = (0..12).map(|x| x as f32).collect();
            wf.new_dataset_builder("train")
                .shape(&[3, 4])
                .write(&train)
                .unwrap();
            let test: Vec<f32> = (0..8).map(|x| x as f32).collect();
            wf.new_dataset_builder("test")
                .shape(&[2, 4])
                .write(&test)
                .unwrap();
            let neighbors: Vec<i32> = vec![0, 2, 1, 2];
            wf.new_dataset_builder("neighbors")
                .shape(&[2, 2])
                .write(&neighbors)
                .unwrap();
            wf.close().unwrap();
        }

        let yaml = "collection:\n  name: x\nrequests:\n  - kind: dense\n    source:\n      type: dataset\n      name: glove\n      format: h5\n      path: glove/glove.hdf5\n";
        let config: SearchConfig = serde_yaml::from_str(yaml).unwrap();
        config.validate().unwrap();
        let generator =
            ConfigSearchGenerator::new_with_datasets_dir(&config, datasets_dir.path()).unwrap();

        let mut rng = rand::rng();
        // Cursor wraps over the two queries; every query carries ground truth.
        let q0 = generator.make_query_for(0, 0, &mut rng);
        let q1 = generator.make_query_for(0, 0, &mut rng);
        let q2 = generator.make_query_for(0, 0, &mut rng);
        assert_eq!(
            q0.dense.as_ref().unwrap().0,
            DenseQuery::Single(vec![0.0, 1.0, 2.0, 3.0])
        );
        assert_eq!(q0.expected_ids, Some(vec![0, 2]));
        assert_eq!(q1.expected_ids, Some(vec![1, 2]));
        // Wrapped back to the first query.
        assert_eq!(
            q2.dense.as_ref().unwrap().0,
            DenseQuery::Single(vec![0.0, 1.0, 2.0, 3.0])
        );
        assert_eq!(q2.expected_ids, Some(vec![0, 2]));
    }

    /// A ColBERT query set drives the rescore, and the prefetch searches with
    /// the same query's single-vector form — not a generated one.
    #[test]
    fn multivector_dataset_drives_both_stages() {
        use crate::dataset::fixtures::write_multivector_dataset;

        let datasets_dir = tempfile::tempdir().unwrap();
        let dir = datasets_dir.path().join("colbert");
        write_multivector_dataset(
            &dir,
            &[0, 2, 2, 5],
            &[0, 2, 3],
            &[0, 2, 1, 2],
            2,
            3,
            Some(6),
        );

        let yaml = "collection:\n  name: x\nrequests:\n  - kind: dense\n    using: colbert\n    source:\n      type: dataset\n      name: colbert\n      format: multivector\n      path: colbert\n    prefetch: { using: dense, size: 6, limit: 50 }\n";
        let config: SearchConfig = serde_yaml::from_str(yaml).unwrap();
        config.validate().unwrap();
        let generator =
            ConfigSearchGenerator::new_with_datasets_dir(&config, datasets_dir.path()).unwrap();

        let mut rng = rand::rng();
        let q0 = generator.make_query_for(0, 0, &mut rng);
        let q1 = generator.make_query_for(0, 0, &mut rng);

        match &q0.dense.as_ref().unwrap().0 {
            DenseQuery::Multi(vectors) => {
                assert_eq!(vectors.len(), 2);
                assert!(vectors.iter().all(|v| v.len() == 3));
            }
            other => panic!("expected a multivector query, got {other:?}"),
        }
        assert_eq!(q0.expected_ids, Some(vec![0, 2]));
        assert_eq!(q1.expected_ids, Some(vec![1, 2]));

        // The prefetch vector is the dataset's, and it moves with the query.
        let (p0, p1) = (&q0.prefetch[0], &q1.prefetch[0]);
        assert_eq!((p0.using.as_str(), p0.limit), ("dense", 50));
        let (PrefetchQuery::Dense(v0), PrefetchQuery::Dense(v1)) = (&p0.query, &p1.query) else {
            panic!("expected dense prefetch queries")
        };
        assert_eq!(v0.len(), 6);
        assert_ne!(v0, v1);
    }

    /// Without prefetch queries the two stages would search unrelated vectors,
    /// so the run must not start.
    #[test]
    fn rejects_a_prefetch_the_query_set_cannot_supply() {
        use crate::dataset::fixtures::write_multivector_dataset;

        let datasets_dir = tempfile::tempdir().unwrap();
        let dir = datasets_dir.path().join("colbert");
        write_multivector_dataset(&dir, &[0, 2, 2, 5], &[0, 2, 3], &[0, 2, 1, 2], 2, 3, None);

        let yaml = "collection:\n  name: x\nrequests:\n  - kind: dense\n    using: colbert\n    source:\n      type: dataset\n      name: colbert\n      format: multivector\n      path: colbert\n    prefetch: { using: dense, size: 6, limit: 50 }\n";
        let config: SearchConfig = serde_yaml::from_str(yaml).unwrap();
        config.validate().unwrap();
        let err = match ConfigSearchGenerator::new_with_datasets_dir(&config, datasets_dir.path()) {
            Err(err) => err.to_string(),
            Ok(_) => panic!("started a run whose prefetch has no query vectors"),
        };
        assert!(err.contains("queries/prefetch.npy"), "{err}");
    }

    #[test]
    fn generates_keyword_filter() {
        let generator = build_gen(
            "collection:\n  name: x\nrequests:\n  - kind: dense\n    size: 4\n    filters:\n      - name: color\n        type: keyword\n        source: { cardinality: 5 }\n",
        );
        let mut rng = rand::rng();
        let q = generator.make_query(0, &mut rng);
        assert!(q.filter.is_some());
        assert!(!q.filter.as_ref().unwrap().must.is_empty());
    }

    /// The generated condition matches a truncated keyword, so the prefix length
    /// is the selectivity knob.
    #[test]
    fn match_prefix_truncates_the_generated_keyword() {
        let generator = build_gen(
            "collection:\n  name: x\nrequests:\n  - kind: dense\n    size: 4\n    filters:\n      - name: color\n        type: keyword\n        source: { cardinality: 500 }\n        match_prefix: 9\n",
        );
        let mut rng = rand::rng();

        for _ in 0..20 {
            let q = generator.make_query(0, &mut rng);
            let condition = &q.filter.as_ref().unwrap().must[0];
            let Some(ConditionOneOf::Field(field)) = &condition.condition_one_of else {
                panic!("expected a field condition");
            };
            match &field.r#match.as_ref().unwrap().match_value {
                // "keyword_<n>" truncated to its first 9 characters.
                Some(MatchValue::Prefix(prefix)) => {
                    assert_eq!(prefix.chars().count(), 9, "{prefix}");
                    assert!(prefix.starts_with("keyword_"), "{prefix}");
                }
                other => panic!("expected a prefix match, got {other:?}"),
            }
        }
    }

    #[test]
    fn idf_corpus_is_generated_for_sparse_requests_only() {
        let generator = build_gen(
            "collection:\n  name: x\nrequests:\n  - kind: sparse\n    using: bm25\n    source: { vocab_size: 32, length: 4 }\n    idf_corpus:\n      - name: tenant\n        type: keyword\n        source: { cardinality: 5 }\n  - kind: dense\n    size: 4\n",
        );
        let mut rng = rand::rng();

        let sparse = generator.make_query_for(0, 0, &mut rng);
        assert!(sparse.sparse.is_some());
        assert_eq!(sparse.idf_corpus.as_ref().unwrap().must.len(), 1);
        // The corpus is separate from the query filter, which stays unset here.
        assert!(sparse.filter.is_none());

        let dense = generator.make_query_for(1, 0, &mut rng);
        assert!(dense.idf_corpus.is_none());
    }

    /// No `idf_corpus:` ⇒ no IDF params, i.e. collection-wide statistics.
    #[test]
    fn sparse_requests_have_no_idf_corpus_by_default() {
        let generator = build_gen(
            "collection:\n  name: x\nrequests:\n  - kind: sparse\n    using: bm25\n    source: { vocab_size: 32, length: 4 }\n",
        );
        let mut rng = rand::rng();
        assert!(generator.make_query(0, &mut rng).idf_corpus.is_none());
    }

    const TEXT_ROWS: &str = "{\"query\": [1.0, 0.0, 0.0, 0.0], \"closest_ids\": [0], \"text\": \"alpha beta\"}\n\
                             {\"query\": [0.0, 1.0, 0.0, 0.0], \"closest_ids\": [1], \"text\": \"gamma\"}\n";

    const TEXT_SET: &str = "{ type: dataset, name: fiqa, format: tar, path: fiqa }";

    /// A `tar` query set of two rows, each with a vector and a text.
    fn text_dataset(rows: &str) -> tempfile::TempDir {
        let datasets_dir = tempfile::tempdir().unwrap();
        let dir = datasets_dir.path().join("fiqa");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("vectors.npy"),
            crate::dataset::fixtures::make_ramp_npy(0, 2, 4),
        )
        .unwrap();
        std::fs::write(dir.join("tests.jsonl"), rows).unwrap();
        datasets_dir
    }

    fn build_on(yaml: &str, datasets_dir: &Path) -> anyhow::Result<ConfigSearchGenerator> {
        let config: SearchConfig = serde_yaml::from_str(yaml).unwrap();
        config.validate().unwrap();
        ConfigSearchGenerator::new_with_datasets_dir(&config, datasets_dir)
    }

    fn fused_on_text_set() -> String {
        format!(
            "collection:\n  name: x\nrequests:\n  - kind: dense\n    source: {TEXT_SET}\n    fusion: rrf\n    prefetch:\n      - using: dense\n        size: 4\n        limit: 10\n      - using: body\n        kind: text\n        limit: 10\n        text: {{ type: dataset }}\n"
        )
    }

    fn text_request_on(source: &str) -> String {
        format!(
            "collection:\n  name: x\nrequests:\n  - kind: text\n    using: body\n    source: {source}\n"
        )
    }

    #[test]
    fn fused_dataset_query_pairs_vector_and_text() {
        let datasets_dir = text_dataset(TEXT_ROWS);
        let generator = build_on(&fused_on_text_set(), datasets_dir.path()).unwrap();
        let rows = [
            (vec![1.0, 0.0, 0.0, 0.0], "alpha beta"),
            (vec![0.0, 1.0, 0.0, 0.0], "gamma"),
        ];
        let mut rng = rand::rng();
        for i in 0..4 {
            let q = generator.make_query_for(0, i, &mut rng);
            let (vector, text) = &rows[i % 2];
            assert!(matches!(&q.prefetch[0].query, PrefetchQuery::Dense(v) if v == vector));
            let PrefetchQuery::Text(t) = &q.prefetch[1].query else {
                panic!("stage 1 is a text stage");
            };
            assert_eq!(t.query, *text);
            assert!(q.dense.is_none());
            assert_eq!(
                q.expected_ids, None,
                "ground truth describes the dense search alone"
            );
        }
    }

    #[test]
    fn rescore_on_tar_set_keeps_recall() {
        let datasets_dir = text_dataset(TEXT_ROWS);
        let yaml = format!(
            "collection:\n  name: x\nrequests:\n  - kind: dense\n    using: other\n    source: {TEXT_SET}\n    prefetch:\n      using: dense\n      size: 4\n      limit: 10\n"
        );
        let generator = build_on(&yaml, datasets_dir.path()).unwrap();
        let q = generator.make_query_for(0, 0, &mut rand::rng());
        assert!(
            matches!(&q.prefetch[0].query, PrefetchQuery::Dense(v) if v == &vec![1.0, 0.0, 0.0, 0.0])
        );
        assert_eq!(q.expected_ids, Some(vec![0]));
    }

    #[test]
    fn dataset_text_request_walks_texts() {
        let datasets_dir = text_dataset(TEXT_ROWS);
        let generator = build_on(&text_request_on(TEXT_SET), datasets_dir.path()).unwrap();
        let mut rng = rand::rng();
        for (req_id, expected) in ["alpha beta", "gamma", "alpha beta"].iter().enumerate() {
            let q = generator.make_query_for(0, req_id, &mut rng);
            assert_eq!(q.text.unwrap().query, *expected);
            assert_eq!(q.expected_ids, None);
        }
    }

    const QREL_ROWS: &str = "{\"query\": [1.0, 0.0, 0.0, 0.0], \"closest_ids\": [0], \"text\": \"alpha beta\", \"relevant_ids\": [1]}\n\
                             {\"query\": [0.0, 1.0, 0.0, 0.0], \"closest_ids\": [1], \"text\": \"gamma\", \"relevant_ids\": [0, 1]}\n";

    /// Fused, dense and text queries all carry their row's index and qrels.
    #[test]
    fn dataset_queries_carry_their_relevant_ids() {
        let datasets_dir = text_dataset(QREL_ROWS);
        let dense = format!(
            "collection:\n  name: x\nrequests:\n  - kind: dense\n    using: dense\n    source: {TEXT_SET}\n"
        );
        let mut rng = rand::rng();
        for yaml in [fused_on_text_set(), dense, text_request_on(TEXT_SET)] {
            let generator = build_on(&yaml, datasets_dir.path()).unwrap();
            for (req_id, (idx, ids)) in [(0, vec![1]), (1, vec![0, 1]), (0, vec![1])]
                .into_iter()
                .enumerate()
            {
                let q = generator.make_query_for(0, req_id, &mut rng);
                assert_eq!(
                    q.relevance,
                    Some(Relevance {
                        query_idx: idx,
                        ids
                    }),
                    "{yaml}"
                );
            }
        }
    }

    #[test]
    fn dataset_without_relevant_ids_gives_no_relevance() {
        let datasets_dir = text_dataset(TEXT_ROWS);
        let generator = build_on(&fused_on_text_set(), datasets_dir.path()).unwrap();
        assert_eq!(
            generator.make_query_for(0, 0, &mut rand::rng()).relevance,
            None
        );
    }

    #[test]
    fn dataset_text_without_text_fails() {
        let rows = TEXT_ROWS.replace(", \"text\": \"gamma\"", "");
        let datasets_dir = text_dataset(&rows);
        for yaml in [fused_on_text_set(), text_request_on(TEXT_SET)] {
            let err = format!("{:#}", build_on(&yaml, datasets_dir.path()).err().unwrap());
            assert!(err.contains("query 1 has no `text`"), "{err}");
        }
    }

    #[test]
    fn dataset_text_on_h5_fails() {
        use hdf5_pure_rust::WritableFile;

        let datasets_dir = tempfile::tempdir().unwrap();
        let h5_path = datasets_dir.path().join("glove/glove.hdf5");
        std::fs::create_dir_all(h5_path.parent().unwrap()).unwrap();
        {
            let mut wf = WritableFile::create(&h5_path).unwrap();
            let train: Vec<f32> = (0..8).map(|x| x as f32).collect();
            wf.new_dataset_builder("train")
                .shape(&[2, 4])
                .write(&train)
                .unwrap();
            wf.new_dataset_builder("test")
                .shape(&[2, 4])
                .write(&train)
                .unwrap();
            let neighbors: Vec<i32> = vec![0, 1];
            wf.new_dataset_builder("neighbors")
                .shape(&[2, 1])
                .write(&neighbors)
                .unwrap();
            wf.close().unwrap();
        }
        let yaml =
            text_request_on("{ type: dataset, name: glove, format: h5, path: glove/glove.hdf5 }");
        let err = format!("{:#}", build_on(&yaml, datasets_dir.path()).err().unwrap());
        assert!(err.contains("query 0 has no `text`"), "{err}");
    }

    #[test]
    fn dataset_text_on_multivector_set_fails() {
        use crate::dataset::fixtures::write_multivector_dataset;

        let datasets_dir = tempfile::tempdir().unwrap();
        let dir = datasets_dir.path().join("colbert");
        write_multivector_dataset(
            &dir,
            &[0, 2, 2, 5],
            &[0, 2, 3],
            &[0, 2, 1, 2],
            2,
            3,
            Some(6),
        );
        let yaml = "collection:\n  name: x\nrequests:\n  - kind: dense\n    source: { type: dataset, name: colbert, format: multivector, path: colbert }\n    fusion: rrf\n    prefetch:\n      - using: dense\n        size: 6\n        limit: 10\n      - using: body\n        kind: text\n        limit: 10\n        text: { type: dataset }\n";
        let err = format!("{:#}", build_on(yaml, datasets_dir.path()).err().unwrap());
        assert!(err.contains("query 0 has no `text`"), "{err}");
    }

    #[test]
    fn dataset_text_request_advances_within_a_batch() {
        // A batch generates every query with the same `req_id`.
        let datasets_dir = text_dataset(TEXT_ROWS);
        let generator = build_on(&text_request_on(TEXT_SET), datasets_dir.path()).unwrap();
        let mut rng = rand::rng();
        let texts: Vec<String> = (0..3)
            .map(|_| generator.make_query_for(0, 0, &mut rng).text.unwrap().query)
            .collect();
        assert_eq!(texts, ["alpha beta", "gamma", "alpha beta"]);
    }
}
