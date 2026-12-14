//! YAML search-request configuration for `bfb search --file` / `--example`.
//!
//! The config file describes only the *shape* of search requests (which vectors
//! to query, optional payload filters). The *how* of searching (number of
//! queries, batch size, threads, parallelism, uri, …) stays on the CLI.

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};

use crate::config::rerank::{FormulaConfig, MmrConfig};
use crate::config::{
    DatatypeKind, DistributionKind, FileStrategy, PayloadSource, PayloadType, SparseKind,
    SparseSource, VectorSource, default_collection_name, string_or_struct,
    validate_file_source_path,
};
use crate::dataset::DatasetConfig;

/// Top-level document: `{ collection: { name }, requests: [ … ] }`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SearchConfig {
    pub collection: SearchCollectionConfig,
    pub requests: Vec<SearchRequestConfig>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SearchCollectionConfig {
    #[serde(default = "default_collection_name")]
    pub name: String,
}

/// One search-request template. At benchmark time one template is picked at
/// random per batch; every query in the batch reuses it (with fresh random
/// vectors / filter values).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "kebab-case", deny_unknown_fields)]
pub enum SearchRequestConfig {
    Dense {
        /// Named dense vector to query. Omit for the unnamed default vector.
        #[serde(default)]
        using: Option<String>,
        /// Vector dimension. Required for generated (`random`) queries; ignored
        /// when queries come from a dataset (the dataset defines the dimension).
        #[serde(default)]
        size: u64,
        #[serde(default)]
        datatype: DatatypeKind,
        #[serde(default, deserialize_with = "string_or_struct")]
        source: VectorSource,
        #[serde(default)]
        filters: Vec<FilterPayloadConfig>,
        /// Query with several sub-vectors of `size` each (a multivector). Random source only.
        #[serde(default)]
        multivector: Option<QueryMultivectorConfig>,
        /// Candidate stages. One prefetch feeds a rescore by this request's own vector;
        /// several feed a `fusion` query. Accepts a single entry or a list.
        #[serde(default, deserialize_with = "one_or_many")]
        prefetch: Vec<PrefetchConfig>,
        /// Combine several prefetches instead of rescoring them: `rrf` or `dbsf`.
        /// The request then sends no vector of its own.
        #[serde(default)]
        fusion: Option<FusionKind>,
        /// Reciprocal rank fusion's `k`. Needs `fusion: rrf`.
        #[serde(default)]
        rrf_k: Option<u32>,
        /// Per-prefetch weights, in the order the prefetches are listed. Needs `fusion: rrf`.
        #[serde(default)]
        weights: Option<Vec<f32>>,
        /// Search this request's vector with maximal marginal relevance.
        #[serde(default)]
        mmr: Option<MmrConfig>,
        /// Rescore this request's nearest `candidates` by a formula.
        #[serde(default)]
        formula: Option<FormulaConfig>,
        /// Group the results by a payload key (`QueryGroups`): `--search-limit`
        /// groups of up to `group_size` points each.
        #[serde(default)]
        group_by: Option<GroupByConfig>,
    },
    Sparse {
        using: String,
        #[serde(default, deserialize_with = "string_or_struct")]
        source: SparseSource,
        #[serde(default)]
        filters: Vec<FilterPayloadConfig>,
        /// IDF corpus (Qdrant 1.19+): restricts the population sparse-vector IDF
        /// statistics are computed over to the points matching these conditions.
        /// Empty ⇒ collection-wide (global) statistics. Only meaningful for
        /// sparse vectors created with the IDF modifier.
        #[serde(default)]
        idf_corpus: Vec<FilterPayloadConfig>,
    },
    /// BM25 over a payload field's text index (Qdrant 1.19.3+ `Query.text`). The
    /// field's index needs `scoring: bm25`. A point scores when it holds any of the
    /// query's terms; required or excluded terms belong in `filters`.
    Text {
        /// Payload field whose text index ranks the points.
        using: String,
        #[serde(default)]
        source: TextQuerySource,
        #[serde(default)]
        filters: Vec<FilterPayloadConfig>,
        /// BM25 term-frequency saturation (`k1`). Server default: 1.2.
        #[serde(default)]
        k: Option<f32>,
        /// BM25 document-length normalization, from 0 (none) to 1 (full). Server
        /// default: 0.75.
        #[serde(default)]
        b: Option<f32>,
    },
}

/// `group_by: { key, group_size }`: Qdrant's `QueryGroups` over this request.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct GroupByConfig {
    /// Payload key whose values name the groups (a string or integer field).
    pub key: String,
    /// Points per group. Server default: 10.
    #[serde(default = "default_group_size")]
    pub group_size: u64,
}

fn default_group_size() -> u64 {
    10
}

/// Where a `kind: text` request's query strings come from.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "kebab-case", deny_unknown_fields)]
pub enum TextQuerySource {
    /// Words drawn as `word_<id>`, the vocabulary text payloads are generated from.
    Random {
        #[serde(default = "default_text_vocab_size")]
        vocab_size: usize,
        /// Words per query.
        #[serde(default = "default_text_query_length")]
        min_length: usize,
        #[serde(default = "default_text_query_length")]
        max_length: usize,
        #[serde(default)]
        distribution: DistributionKind,
    },
    /// A UTF-8 file with one query per line; blank lines are skipped. A local path
    /// or an http(s):// URL.
    File {
        path: String,
        #[serde(default)]
        strategy: FileStrategy,
    },
    /// Query texts from a dataset's query set (`tests.jsonl` `text`). A text stage
    /// takes no fields: it reads the row its request's dense vector came from.
    Dataset {
        #[serde(default, flatten)]
        dataset: Option<Box<DatasetConfig>>,
    },
}

impl Default for TextQuerySource {
    fn default() -> Self {
        TextQuerySource::Random {
            vocab_size: default_text_vocab_size(),
            min_length: default_text_query_length(),
            max_length: default_text_query_length(),
            distribution: DistributionKind::default(),
        }
    }
}

fn default_text_vocab_size() -> usize {
    crate::generators::random::DEFAULT_VOCAB_SIZE
}

fn default_text_query_length() -> usize {
    2
}

/// Shape of a multivector query.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct QueryMultivectorConfig {
    /// Sub-vectors per query.
    pub count: usize,
}

/// One candidate stage of a staged query: a random dense, sparse or text (BM25) query.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PrefetchConfig {
    /// Named vector this stage searches, or for `kind: text` the payload field.
    pub using: String,
    /// Dense only: its dimension.
    #[serde(default)]
    pub size: u64,
    #[serde(default)]
    pub datatype: DatatypeKind,
    /// Candidates this stage hands on.
    pub limit: u64,
    /// What the stage queries. Dense unless said otherwise.
    #[serde(default)]
    pub kind: PrefetchKind,
    /// Sparse only: how its query vectors are generated.
    #[serde(default)]
    pub source: Option<SparseSource>,
    /// Text only: how its query strings are generated. Random only; defaults to two words.
    #[serde(default)]
    pub text: Option<TextQuerySource>,
    /// Text only: BM25 term-frequency saturation (`k1`). Server default: 1.2.
    #[serde(default)]
    pub k: Option<f32>,
    /// Text only: BM25 document-length normalization, from 0 to 1. Server default: 0.75.
    #[serde(default)]
    pub b: Option<f32>,
}

/// What a prefetch stage searches: a vector, or BM25 over a text index.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum PrefetchKind {
    #[default]
    Dense,
    Sparse,
    Text,
}

/// How several prefetches are combined into one ranking.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum FusionKind {
    /// Reciprocal Rank Fusion.
    Rrf,
    /// Distribution-Based Score Fusion.
    Dbsf,
}

/// A prefetch written as a single mapping, or several as a list.
fn one_or_many<'de, D>(deserializer: D) -> std::result::Result<Vec<PrefetchConfig>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum OneOrMany {
        One(Box<PrefetchConfig>),
        Many(Vec<PrefetchConfig>),
    }
    Ok(match OneOrMany::deserialize(deserializer)? {
        OneOrMany::One(one) => vec![*one],
        OneOrMany::Many(many) => many,
    })
}

/// Payload field used to build a filter condition for a search request.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FilterPayloadConfig {
    pub name: String,
    #[serde(rename = "type")]
    pub kind: PayloadType,
    #[serde(default, deserialize_with = "string_or_struct")]
    pub source: PayloadSource,
    /// Keyword filters: match any of N random values instead of one.
    pub match_any: Option<usize>,
    /// Keyword filters: match a prefix of this many characters instead of a
    /// whole value. Requires the field's keyword index to be created with
    /// `prefix: true`. Takes precedence over `match_any`.
    pub match_prefix: Option<usize>,
}

impl FilterPayloadConfig {
    /// Validate one filter condition. `context` names where it came from, e.g.
    /// `"requests[0]"` or `"requests[0].idf_corpus"`.
    pub fn validate(&self, context: &str) -> Result<()> {
        if self.match_prefix.is_some() && self.kind != PayloadType::Keyword {
            bail!("{context}: `match_prefix` only applies to `type: keyword` filters");
        }
        if self.match_prefix == Some(0) {
            bail!("{context}: `match_prefix` must be > 0");
        }
        Ok(())
    }
}

/// Parse and validate a YAML search config.
pub fn parse(text: &str, origin: &str) -> Result<SearchConfig> {
    let config: SearchConfig = serde_yaml::from_str(text)
        .with_context(|| format!("failed to parse search config {origin}"))?;
    config.validate()?;
    Ok(config)
}

impl SearchConfig {
    /// Whether any request runs its query in stages: prefetch then rescore, or fusion.
    pub fn has_prefetch(&self) -> bool {
        self.requests.iter().any(|r| !r.prefetches().is_empty())
    }

    /// The smallest prefetch `limit` across requests, if any request prefetches.
    pub fn min_prefetch_limit(&self) -> Option<u64> {
        self.requests
            .iter()
            .flat_map(|r| r.prefetches().iter().map(|p| p.limit))
            .min()
    }

    pub fn validate(&self) -> Result<()> {
        if self.requests.is_empty() {
            bail!("search config must define at least one request");
        }

        for (i, req) in self.requests.iter().enumerate() {
            req.validate(i)?;
        }

        Ok(())
    }
}

impl SearchRequestConfig {
    /// Payload conditions applied to the query itself.
    /// The request's prefetch stages; empty when it queries in one step.
    pub fn prefetches(&self) -> &[PrefetchConfig] {
        match self {
            SearchRequestConfig::Dense { prefetch, .. } => prefetch,
            SearchRequestConfig::Sparse { .. } | SearchRequestConfig::Text { .. } => &[],
        }
    }

    /// The request's grouping, when it groups its results.
    pub fn group_by(&self) -> Option<&GroupByConfig> {
        match self {
            SearchRequestConfig::Dense { group_by, .. } => group_by.as_ref(),
            SearchRequestConfig::Sparse { .. } | SearchRequestConfig::Text { .. } => None,
        }
    }

    pub fn filters(&self) -> &[FilterPayloadConfig] {
        match self {
            SearchRequestConfig::Dense { filters, .. }
            | SearchRequestConfig::Sparse { filters, .. }
            | SearchRequestConfig::Text { filters, .. } => filters,
        }
    }

    fn validate(&self, index: usize) -> Result<()> {
        for filter in self.filters() {
            filter.validate(&format!("requests[{index}]"))?;
        }
        if let SearchRequestConfig::Sparse { idf_corpus, .. } = self {
            for filter in idf_corpus {
                filter.validate(&format!("requests[{index}].idf_corpus"))?;
            }
        }

        if let SearchRequestConfig::Dense {
            source,
            multivector,
            prefetch,
            fusion,
            rrf_k,
            weights,
            mmr,
            formula,
            group_by,
            ..
        } = self
        {
            if let Some(group_by) = group_by {
                if group_by.key.is_empty() {
                    bail!("requests[{index}]: `group_by.key` must not be empty");
                }
                if group_by.group_size == 0 {
                    bail!("requests[{index}]: `group_by.group_size` must be > 0");
                }
            }
            // Both re-rank the request's own nearest neighbours, so neither
            // combines with stages of its own or with the other.
            if let Some(mmr) = mmr {
                mmr.validate(&format!("requests[{index}]"))?;
            }
            if let Some(formula) = formula {
                formula.validate(&format!("requests[{index}]"))?;
            }
            if (mmr.is_some() || formula.is_some()) && (!prefetch.is_empty() || fusion.is_some()) {
                bail!(
                    "requests[{index}]: `mmr` and `formula` re-rank this request's own \
                     nearest neighbours, so they take no `prefetch` or `fusion`"
                );
            }
            if mmr.is_some() && formula.is_some() {
                bail!("requests[{index}]: `mmr` and `formula` are two rankings; pick one");
            }
            if let Some(multivector) = multivector {
                if multivector.count == 0 {
                    bail!("requests[{index}]: `multivector.count` must be > 0");
                }
                if !matches!(source, VectorSource::Random) {
                    bail!("requests[{index}]: `multivector` needs `source: random`");
                }
            }
            for (slot, stage) in prefetch.iter().enumerate() {
                let at = format!("requests[{index}].prefetch[{slot}]");
                if stage.using.is_empty() {
                    bail!("{at}: `using` must not be empty");
                }
                if stage.limit == 0 {
                    bail!("{at}: `limit` must be > 0");
                }
                if stage.kind != PrefetchKind::Text
                    && (stage.text.is_some() || stage.k.is_some() || stage.b.is_some())
                {
                    bail!("{at}: `text`, `k` and `b` describe a text query; add `kind: text`");
                }
                match stage.kind {
                    PrefetchKind::Dense => {
                        // A misplaced `source` is the likelier mistake, so say that first.
                        if stage.source.is_some() {
                            bail!("{at}: `source` describes a sparse query; add `kind: sparse`");
                        }
                        if stage.size == 0 {
                            bail!("{at}: dense `size` must be > 0");
                        }
                    }
                    PrefetchKind::Sparse => {
                        let sparse = stage
                            .source
                            .as_ref()
                            .with_context(|| format!("{at}: a sparse stage needs `source`"))?;
                        if sparse.kind != SparseKind::Random {
                            bail!(
                                "{at}: sparse prefetch queries must be generated: `type: random`"
                            );
                        }
                        if sparse.length == 0 || sparse.length > sparse.vocab_size {
                            bail!("{at}: sparse `length` must be > 0 and <= `vocab_size`");
                        }
                    }
                    PrefetchKind::Text => {
                        if stage.source.is_some() {
                            bail!("{at}: a text stage takes `text`, not a sparse `source`");
                        }
                        match &stage.text {
                            // Random words miss a real corpus, so a dataset request says which it wants.
                            None if matches!(source, VectorSource::Dataset { .. }) => bail!(
                                "{at}: a text stage on a dataset request needs `text`: \
                                 `{{ type: dataset }}` or `{{ type: random }}`"
                            ),
                            None => {}
                            Some(source @ TextQuerySource::Random { .. }) => {
                                validate_random_text(&at, source)?
                            }
                            Some(TextQuerySource::Dataset { dataset: Some(_) }) => {
                                bail!(
                                    "{at}: a text stage reads the request's dataset; drop its \
                                     dataset fields"
                                )
                            }
                            Some(TextQuerySource::Dataset { dataset: None }) => {
                                if !matches!(source, VectorSource::Dataset { .. }) {
                                    bail!(
                                        "{at}: `text: {{ type: dataset }}` needs the request's \
                                         `source` to be a dataset"
                                    )
                                }
                            }
                            Some(TextQuerySource::File { .. }) => {
                                bail!(
                                    "{at}: text prefetch queries must be `type: random` or \
                                     `type: dataset`"
                                )
                            }
                        }
                        validate_bm25(&at, stage.k, stage.b)?;
                    }
                }
            }
            // The row's one text goes to one stage; a second would have none left.
            let dataset_text_stages = prefetch
                .iter()
                .filter(|p| matches!(p.text, Some(TextQuerySource::Dataset { .. })))
                .count();
            if dataset_text_stages > 1 {
                bail!(
                    "requests[{index}]: one text stage per request can read the dataset; \
                     got {dataset_text_stages}"
                );
            }
            // The row's one prefetch vector goes to one stage; a second would search noise.
            if matches!(source, VectorSource::Dataset { .. }) {
                let dense_stages = prefetch
                    .iter()
                    .filter(|p| p.kind == PrefetchKind::Dense)
                    .count();
                if dense_stages > 1 {
                    bail!(
                        "requests[{index}]: one dense stage per request can read the dataset; \
                         got {dense_stages}"
                    );
                }
            }
            if !prefetch.is_empty() && matches!(source, VectorSource::File { .. }) {
                bail!(
                    "requests[{index}]: `prefetch` needs `source: random` or a dataset \
                     source whose query set carries prefetch vectors"
                );
            }
            match fusion {
                None => {
                    if prefetch.len() > 1 {
                        bail!(
                            "requests[{index}]: {} prefetches need `fusion` to combine them; \
                             a rescore takes one",
                            prefetch.len()
                        );
                    }
                    if rrf_k.is_some() || weights.is_some() {
                        bail!("requests[{index}]: `rrf_k` and `weights` need `fusion: rrf`");
                    }
                }
                Some(kind) => {
                    if prefetch.len() < 2 {
                        bail!(
                            "requests[{index}]: `fusion` combines prefetches, so it needs at \
                             least 2; got {}",
                            prefetch.len()
                        );
                    }
                    if multivector.is_some() {
                        bail!(
                            "requests[{index}]: a `fusion` query sends no vector of its own, \
                             so `multivector` cannot apply"
                        );
                    }
                    if *kind == FusionKind::Dbsf && (rrf_k.is_some() || weights.is_some()) {
                        bail!("requests[{index}]: `rrf_k` and `weights` need `fusion: rrf`");
                    }
                    if let Some(weights) = weights
                        && weights.len() != prefetch.len()
                    {
                        bail!(
                            "requests[{index}]: {} `weights` for {} prefetches; one each",
                            weights.len(),
                            prefetch.len()
                        );
                    }
                }
            }
        }

        match self {
            SearchRequestConfig::Dense { size, source, .. } => {
                match source {
                    VectorSource::File { path, .. } => validate_file_source_path(path)
                        .with_context(|| format!("requests[{index}]"))?,
                    // A dataset query source supplies its own query vectors, so
                    // `size` is not required to match anything here.
                    VectorSource::Dataset { dataset } => dataset.validate_inline()?,
                    _ => {
                        if *size == 0 {
                            bail!("requests[{index}]: dense `size` must be > 0");
                        }
                    }
                }
            }
            SearchRequestConfig::Text {
                using,
                source,
                k,
                b,
                ..
            } => {
                if using.is_empty() {
                    bail!(
                        "requests[{index}]: text `using` names the payload field and must not be empty"
                    );
                }
                let at = format!("requests[{index}]");
                validate_bm25(&at, *k, *b)?;
                match source {
                    TextQuerySource::Random { .. } => validate_random_text(&at, source)?,
                    TextQuerySource::File { path, .. } => {
                        validate_file_source_path(path).with_context(|| at.clone())?
                    }
                    TextQuerySource::Dataset { dataset: None } => bail!(
                        "{at}: `type: dataset` names no dataset; add `name`, `format` and `path`"
                    ),
                    TextQuerySource::Dataset {
                        dataset: Some(dataset),
                    } => dataset.validate_inline()?,
                }
            }
            SearchRequestConfig::Sparse { using, source, .. } => {
                if using.is_empty() {
                    bail!("requests[{index}]: sparse `using` must not be empty");
                }
                if source.kind == SparseKind::Dataset {
                    let dataset = source
                        .dataset
                        .as_ref()
                        .context("sparse dataset query source is missing dataset fields")?;
                    dataset.validate_inline()?;
                } else {
                    if source.length == 0 {
                        bail!("requests[{index}]: sparse `length` must be > 0");
                    }
                    if source.length > source.vocab_size {
                        bail!(
                            "requests[{index}]: sparse length ({}) must be <= vocab_size ({})",
                            source.length,
                            source.vocab_size
                        );
                    }
                }
            }
        }
        Ok(())
    }
}

/// BM25 `k` and `b`, shared by text requests and text prefetch stages.
fn validate_bm25(at: &str, k: Option<f32>, b: Option<f32>) -> Result<()> {
    if let Some(k) = k
        && !(k.is_finite() && k >= 0.0)
    {
        bail!("{at}: text `k` must be >= 0, got {k}");
    }
    if let Some(b) = b
        && !(0.0..=1.0).contains(&b)
    {
        bail!("{at}: text `b` must be within [0, 1], got {b}");
    }
    Ok(())
}

fn validate_random_text(at: &str, source: &TextQuerySource) -> Result<()> {
    if let TextQuerySource::Random {
        vocab_size,
        min_length,
        max_length,
        ..
    } = source
    {
        if *vocab_size == 0 {
            bail!("{at}: text `vocab_size` must be > 0");
        }
        if *min_length == 0 || max_length < min_length {
            bail!("{at}: text `min_length` must be > 0 and <= `max_length`");
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::DistributionKind;

    #[test]
    fn group_by_needs_a_key_and_a_size() {
        let yaml = |group_by: &str| {
            format!(
                "collection:\n  name: x\nrequests:\n  - kind: dense\n    size: 8\n    group_by: {group_by}\n"
            )
        };
        let cfg = parse(&yaml("{ key: color }"), "test").unwrap();
        assert_eq!(
            cfg.requests[0].group_by(),
            Some(&GroupByConfig {
                key: "color".into(),
                group_size: 10
            })
        );
        for (bad, what) in [
            ("{ key: \"\" }", "group_by.key"),
            ("{ key: c, group_size: 0 }", "group_by.group_size"),
        ] {
            let err = parse(&yaml(bad), "test").unwrap_err().to_string();
            assert!(err.contains(what), "{bad}: {err}");
        }
    }

    #[test]
    fn parses_text_request() {
        let yaml = r#"
collection:
  name: docs
requests:
  - kind: text
    using: body
    k: 1.5
    b: 0.5
    source: { type: random, vocab_size: 100, min_length: 2, max_length: 4, distribution: zipf }
    filters:
      - name: color
        type: keyword
        source: { cardinality: 5 }
  - kind: text
    using: title
"#;
        let cfg = parse(yaml, "test").unwrap();
        let SearchRequestConfig::Text {
            using,
            k,
            b,
            source,
            filters,
        } = &cfg.requests[0]
        else {
            panic!("expected a text request");
        };
        assert_eq!((using.as_str(), *k, *b), ("body", Some(1.5), Some(0.5)));
        assert!(matches!(
            source,
            TextQuerySource::Random {
                vocab_size: 100,
                min_length: 2,
                max_length: 4,
                ..
            }
        ));
        assert_eq!(filters.len(), 1);
        // Defaults: generated two-word queries, server-side k and b.
        let SearchRequestConfig::Text { source, k, b, .. } = &cfg.requests[1] else {
            panic!("expected a text request");
        };
        assert!(matches!(
            source,
            TextQuerySource::Random {
                min_length: 2,
                max_length: 2,
                ..
            }
        ));
        assert_eq!((*k, *b), (None, None));
    }

    #[test]
    fn rejects_bad_text_request() {
        let bad = |body: &str| {
            let yaml = format!("collection:\n  name: x\nrequests:\n  - kind: text\n{body}");
            format!("{:#}", parse(&yaml, "test").unwrap_err())
        };
        assert!(bad("    using: ''\n").contains("must not be empty"));
        assert!(bad("    using: body\n    k: -1.0\n").contains("`k` must be >= 0"));
        assert!(bad("    using: body\n    b: 1.5\n").contains("within [0, 1]"));
        assert!(
            bad("    using: body\n    source: { type: random, min_length: 3, max_length: 2 }\n")
                .contains("min_length")
        );
        assert!(
            bad("    using: body\n    source: { type: file, path: /no/such/queries.txt }\n")
                .contains("not found")
        );
        // `using` is the field the index is on, so it cannot be left to a default.
        assert!(bad("    k: 1.0\n").contains("using"));
    }

    const RESCORE_YAML: &str = r#"
collection:
  name: bench
requests:
  - kind: dense
    using: colbert
    size: 128
    multivector: { count: 16 }
    prefetch: { using: dense, size: 128, limit: 500 }
"#;

    const FUSION_YAML: &str = "collection:\n  name: x\nrequests:\n  - kind: dense\n    size: 128\n    fusion: rrf\n    prefetch:\n      - using: dense\n        size: 128\n        limit: 200\n      - using: bm25\n        kind: sparse\n        limit: 200\n        source: { vocab_size: 1000, length: 10 }\n";

    #[test]
    fn parses_hybrid_fusion_request() {
        let cfg: SearchConfig = serde_yaml::from_str(FUSION_YAML).unwrap();
        cfg.validate().unwrap();
        assert!(cfg.has_prefetch());
        assert_eq!(cfg.min_prefetch_limit(), Some(200));
        match &cfg.requests[0] {
            SearchRequestConfig::Dense {
                prefetch, fusion, ..
            } => {
                assert_eq!(*fusion, Some(FusionKind::Rrf));
                assert_eq!(prefetch.len(), 2);
                assert_eq!(prefetch[0].kind, PrefetchKind::Dense);
                assert_eq!(prefetch[1].kind, PrefetchKind::Sparse);
                assert_eq!(prefetch[1].source.as_ref().unwrap().length, 10);
            }
            other => panic!("unexpected request {other:?}"),
        }
    }

    const TEXT_FUSION_YAML: &str = "collection:\n  name: x\nrequests:\n  - kind: dense\n    size: 128\n    fusion: dbsf\n    prefetch:\n      - using: dense\n        size: 128\n        limit: 100\n      - using: body\n        kind: text\n        limit: 100\n        k: 1.5\n        b: 0.5\n        text: { type: random, vocab_size: 1000, min_length: 1, max_length: 3, distribution: zipf }\n";

    #[test]
    fn parses_text_prefetch_stage() {
        let cfg = parse(TEXT_FUSION_YAML, "test").unwrap();
        let SearchRequestConfig::Dense {
            prefetch, fusion, ..
        } = &cfg.requests[0]
        else {
            panic!("expected a dense request");
        };
        assert_eq!(*fusion, Some(FusionKind::Dbsf));
        let stage = &prefetch[1];
        assert_eq!(
            (stage.kind, stage.using.as_str()),
            (PrefetchKind::Text, "body")
        );
        assert_eq!((stage.k, stage.b), (Some(1.5), Some(0.5)));
        assert!(matches!(
            stage.text,
            Some(TextQuerySource::Random {
                vocab_size: 1000,
                min_length: 1,
                max_length: 3,
                ..
            })
        ));
    }

    #[test]
    fn rejects_bad_text_prefetch_stage() {
        let bad = |from: &str, to: &str| {
            let yaml = TEXT_FUSION_YAML.replace(from, to);
            format!("{:#}", parse(&yaml, "test").unwrap_err())
        };
        let random = "text: { type: random, vocab_size: 1000, min_length: 1, max_length: 3, distribution: zipf }";
        assert!(
            bad(random, "text: { type: file, path: q.txt }")
                .contains("must be `type: random` or `type: dataset`"),
            "a file source has no per-stage reader"
        );
        assert!(
            bad(
                random,
                "text: { type: random, min_length: 3, max_length: 2 }"
            )
            .contains("min_length")
        );
        assert!(bad("k: 1.5", "k: -1.0").contains("`k` must be >= 0"));
        assert!(bad("b: 0.5", "b: 2.0").contains("within [0, 1]"));
        assert!(bad("kind: text", "kind: dense").contains("add `kind: text`"));
        assert!(
            bad(random, "source: { vocab_size: 10, length: 2 }").contains("not a sparse `source`")
        );
        // Without `text` the stage draws two random words, like a text request.
        let no_text = TEXT_FUSION_YAML.replace(&format!("        {random}\n"), "");
        parse(&no_text, "test").unwrap();
    }

    const DATASET_TEXT_FUSION_YAML: &str = "collection:\n  name: x\nrequests:\n  - kind: dense\n    source: { type: dataset, name: fiqa, format: tar, path: fiqa }\n    fusion: rrf\n    prefetch:\n      - using: dense\n        size: 4\n        limit: 10\n      - using: body\n        kind: text\n        limit: 10\n        text: { type: dataset }\n";

    const DATASET_TEXT_REQUEST_YAML: &str = "collection:\n  name: x\nrequests:\n  - kind: text\n    using: body\n    source: { type: dataset, name: fiqa, format: tar, path: fiqa }\n";

    #[test]
    fn parses_dataset_text_stage() {
        let cfg = parse(DATASET_TEXT_FUSION_YAML, "test").unwrap();
        let SearchRequestConfig::Dense { prefetch, .. } = &cfg.requests[0] else {
            panic!("expected a dense request");
        };
        assert!(matches!(
            prefetch[1].text,
            Some(TextQuerySource::Dataset { dataset: None })
        ));
    }

    #[test]
    fn parses_dataset_text_request() {
        let cfg = parse(DATASET_TEXT_REQUEST_YAML, "test").unwrap();
        let SearchRequestConfig::Text {
            source: TextQuerySource::Dataset { dataset },
            ..
        } = &cfg.requests[0]
        else {
            panic!("expected a dataset text request");
        };
        assert_eq!(dataset.as_ref().unwrap().name, "fiqa");
    }

    #[test]
    fn rejects_bad_dataset_text() {
        let bad = |yaml: String| format!("{:#}", parse(&yaml, "test").unwrap_err());
        let dataset_source = "source: { type: dataset, name: fiqa, format: tar, path: fiqa }";
        assert!(
            bad(DATASET_TEXT_FUSION_YAML.replace(dataset_source, "size: 4"))
                .contains("needs the request's `source` to be a dataset")
        );
        assert!(
            bad(DATASET_TEXT_FUSION_YAML.replace(
                "text: { type: dataset }",
                "text: { type: dataset, name: x, format: tar, path: x }"
            ))
            .contains("reads the request's dataset")
        );
        assert!(
            bad(DATASET_TEXT_REQUEST_YAML.replace(dataset_source, "source: { type: dataset }"))
                .contains("names no dataset")
        );
        let second_stage = "        text: { type: dataset }\n";
        assert!(
            bad(DATASET_TEXT_FUSION_YAML.replace(
                second_stage,
                &format!("{second_stage}      - using: title\n        kind: text\n        limit: 10\n{second_stage}")
            ))
            .contains("one text stage per request can read the dataset")
        );
        let dense_stage = "      - using: dense\n        size: 4\n        limit: 10\n";
        assert!(
            bad(DATASET_TEXT_FUSION_YAML
                .replace(dense_stage, &format!("{dense_stage}{dense_stage}")))
            .contains("one dense stage per request can read the dataset")
        );
        assert!(
            bad(DATASET_TEXT_FUSION_YAML.replace(second_stage, ""))
                .contains("a text stage on a dataset request needs `text`")
        );
    }

    #[test]
    fn parses_rrf_parameters() {
        let yaml = FUSION_YAML.replace(
            "fusion: rrf",
            "fusion: rrf\n    rrf_k: 60\n    weights: [2.0, 1.0]",
        );
        let cfg: SearchConfig = serde_yaml::from_str(&yaml).unwrap();
        cfg.validate().unwrap();
        match &cfg.requests[0] {
            SearchRequestConfig::Dense { rrf_k, weights, .. } => {
                assert_eq!(*rrf_k, Some(60));
                assert_eq!(weights.as_deref(), Some(&[2.0f32, 1.0][..]));
            }
            other => panic!("unexpected request {other:?}"),
        }
    }

    #[test]
    fn rejects_rerank_with_stages_or_both() {
        let base = "collection:\n  name: x\nrequests:\n  - kind: dense\n    size: 8\n";
        for (extra, says) in [
            ("    mmr: { diversity: 2 }\n", "[0, 1]"),
            (
                "    formula: { expression: 1, candidates: 0 }\n",
                "candidates",
            ),
            (
                "    mmr: {}\n    formula: { expression: 1, candidates: 5 }\n",
                "pick one",
            ),
            (
                "    mmr: {}\n    prefetch: { using: dense, size: 8, limit: 10 }\n",
                "no `prefetch` or `fusion`",
            ),
        ] {
            let err = parse(&format!("{base}{extra}"), "test").unwrap_err();
            assert!(format!("{err:#}").contains(says), "{extra}: {err:#}");
        }
        parse(&format!("{base}    mmr: {{ diversity: 0.2 }}\n"), "test").unwrap();
    }

    #[test]
    fn rejects_bad_fusion() {
        for (from, to, message) in [
            // Several stages with nothing to combine them.
            ("    fusion: rrf\n", "", "need `fusion` to combine them"),
            // Fusion ranks stages against each other, so one is not a fusion.
            (
                "      - using: bm25\n        kind: sparse\n        limit: 200\n        source: { vocab_size: 1000, length: 10 }\n",
                "",
                "needs at least 2",
            ),
            // One weight per stage, or the ranking silently means something else.
            (
                "fusion: rrf",
                "fusion: rrf\n    weights: [1.0]",
                "1 `weights` for 2 prefetches",
            ),
            (
                "fusion: rrf",
                "fusion: dbsf\n    rrf_k: 60",
                "need `fusion: rrf`",
            ),
            (
                "        kind: sparse\n",
                "",
                "`source` describes a sparse query; add `kind: sparse`",
            ),
            (
                "        source: { vocab_size: 1000, length: 10 }\n",
                "",
                "a sparse stage needs `source`",
            ),
            (
                "    size: 128\n    fusion: rrf",
                "    size: 128\n    multivector: { count: 4 }\n    fusion: rrf",
                "sends no vector of its own",
            ),
        ] {
            let yaml = FUSION_YAML.replace(from, to);
            assert_ne!(yaml, FUSION_YAML, "replacement {from:?} did not apply");
            let err = match serde_yaml::from_str::<SearchConfig>(&yaml) {
                Ok(cfg) => match cfg.validate() {
                    Err(err) => err.to_string(),
                    Ok(()) => panic!("accepted {message:?}"),
                },
                Err(err) => err.to_string(),
            };
            assert!(err.contains(message), "expected {message:?}, got {err}");
        }
    }

    #[test]
    fn parses_multivector_prefetch_request() {
        let cfg: SearchConfig = serde_yaml::from_str(RESCORE_YAML).unwrap();
        cfg.validate().unwrap();
        assert!(cfg.has_prefetch());
        match &cfg.requests[0] {
            SearchRequestConfig::Dense {
                multivector: Some(m),
                prefetch,
                ..
            } => {
                assert_eq!(m.count, 16);
                let [p] = &prefetch[..] else {
                    panic!("expected one prefetch, got {}", prefetch.len())
                };
                assert_eq!((p.using.as_str(), p.size, p.limit), ("dense", 128, 500));
            }
            other => panic!("unexpected request {other:?}"),
        }
    }

    #[test]
    fn rejects_bad_multivector_and_prefetch() {
        for (from, to, message) in [
            ("count: 16", "count: 0", "`multivector.count` must be > 0"),
            ("limit: 500", "limit: 0", "`limit` must be > 0"),
            (
                "{ using: dense,",
                "{ using: \"\",",
                "`using` must not be empty",
            ),
            (
                "size: 128, limit",
                "size: 0, limit",
                "dense `size` must be > 0",
            ),
            (
                "multivector: { count: 16 }",
                "multivector: { count: 16 }\n    source: { type: file, path: q.fbin }",
                "`multivector` needs `source: random`",
            ),
        ] {
            let yaml = RESCORE_YAML.replace(from, to);
            let cfg: SearchConfig = serde_yaml::from_str(&yaml).unwrap();
            let err = cfg.validate().unwrap_err().to_string();
            assert!(err.contains(message), "{from} -> {to}: {err}");
        }
    }

    #[test]
    fn parses_minimal_search_config() {
        let yaml = r#"
collection:
  name: test
requests:
  - kind: dense
    size: 128
"#;
        let cfg: SearchConfig = serde_yaml::from_str(yaml).unwrap();
        cfg.validate().unwrap();
        assert_eq!(cfg.collection.name, "test");
        assert_eq!(cfg.requests.len(), 1);
    }

    #[test]
    fn parses_dense_sparse_and_filters() {
        let yaml = r#"
collection:
  name: bench
requests:
  - kind: dense
    using: image
    size: 512
    source: random
  - kind: sparse
    using: bm25
    source: { type: random, vocab_size: 1000, length: 100, distribution: zipf }
  - kind: dense
    using: image
    size: 512
    filters:
      - name: color
        type: keyword
        source: { cardinality: 100 }
"#;
        let cfg: SearchConfig = serde_yaml::from_str(yaml).unwrap();
        cfg.validate().unwrap();
        assert!(matches!(cfg.requests[0], SearchRequestConfig::Dense { .. }));
        match &cfg.requests[1] {
            SearchRequestConfig::Sparse { source, .. } => {
                assert_eq!(source.distribution, DistributionKind::Zipf);
            }
            _ => panic!("expected sparse request"),
        }
        match &cfg.requests[2] {
            SearchRequestConfig::Dense { filters, .. } => assert_eq!(filters.len(), 1),
            _ => panic!("expected dense request with filters"),
        }
    }

    #[test]
    fn parses_dataset_query_sources() {
        let yaml = r#"
collection:
  name: bench
requests:
  - kind: dense
    source:
      type: dataset
      name: glove-25-angular
      format: h5
      path: glove-25-angular/glove-25-angular.hdf5
      link: http://ann-benchmarks.com/glove-25-angular.hdf5
  - kind: sparse
    using: bm25
    source:
      type: dataset
      dataset:
        name: my-sparse
        format: sparse
        path: my-sparse/my-sparse
        link: https://example.com/my-sparse.tgz
"#;
        let cfg: SearchConfig = serde_yaml::from_str(yaml).unwrap();
        cfg.validate().unwrap();
        assert!(matches!(
            cfg.requests[0],
            SearchRequestConfig::Dense {
                source: VectorSource::Dataset { .. },
                ..
            }
        ));
    }

    #[test]
    fn rejects_dense_dataset_without_format() {
        let yaml = r#"
collection:
  name: bench
requests:
  - kind: dense
    source:
      type: dataset
      name: glove-25-angular
"#;
        let cfg: SearchConfig = serde_yaml::from_str(yaml).unwrap();
        assert!(cfg.validate().is_err());
    }

    fn search_config_with_vector_path(path: &str) -> SearchConfig {
        let yaml = format!(
            r#"
collection:
  name: bench
requests:
  - kind: dense
    size: 128
    source:
      type: file
      path: {path}
"#
        );
        serde_yaml::from_str(&yaml).unwrap()
    }

    #[test]
    fn accepts_http_query_vector_path() {
        search_config_with_vector_path("https://example.com/queries.fbin")
            .validate()
            .unwrap();
    }

    #[test]
    fn rejects_s3_query_vector_path() {
        let err = search_config_with_vector_path("s3://bucket/queries.fbin")
            .validate()
            .unwrap_err()
            .to_string();
        assert!(err.contains("requests[0]"), "{err}");
    }

    #[test]
    fn parses_match_prefix_and_idf_corpus() {
        let yaml = r#"
collection:
  name: bench
requests:
  - kind: sparse
    using: bm25
    filters:
      - name: color
        type: keyword
        source: { cardinality: 100 }
        match_prefix: 9
    idf_corpus:
      - name: tenant
        type: keyword
        source: { cardinality: 10 }
"#;
        let cfg: SearchConfig = serde_yaml::from_str(yaml).unwrap();
        cfg.validate().unwrap();
        match &cfg.requests[0] {
            SearchRequestConfig::Sparse {
                filters,
                idf_corpus,
                ..
            } => {
                assert_eq!(filters[0].match_prefix, Some(9));
                assert_eq!(idf_corpus.len(), 1);
                assert_eq!(idf_corpus[0].name, "tenant");
            }
            _ => panic!("expected sparse request"),
        }
    }

    #[test]
    fn rejects_match_prefix_on_non_keyword_field() {
        let yaml = r#"
collection:
  name: bench
requests:
  - kind: dense
    size: 4
    filters:
      - name: age
        type: integer
        match_prefix: 3
"#;
        let cfg: SearchConfig = serde_yaml::from_str(yaml).unwrap();
        let err = cfg.validate().unwrap_err().to_string();
        assert!(err.contains("match_prefix"), "{err}");
    }

    #[test]
    fn rejects_zero_length_match_prefix() {
        let yaml = r#"
collection:
  name: bench
requests:
  - kind: dense
    size: 4
    filters:
      - name: color
        type: keyword
        match_prefix: 0
"#;
        let cfg: SearchConfig = serde_yaml::from_str(yaml).unwrap();
        assert!(cfg.validate().is_err());
    }

    #[test]
    fn rejects_idf_corpus_on_dense_requests() {
        let yaml = r#"
collection:
  name: bench
requests:
  - kind: dense
    size: 4
    idf_corpus: []
"#;
        assert!(serde_yaml::from_str::<SearchConfig>(yaml).is_err());
    }

    /// Same contract as the upload example: the shipped search config must stay
    /// loadable.
    #[test]
    fn parses_search_config_example() {
        let cfg = crate::config::examples::lookup("search-config")
            .map(|e| super::parse(e.yaml, e.name).unwrap())
            .unwrap();
        assert!(
            cfg.requests.iter().any(|r| matches!(
                r,
                SearchRequestConfig::Sparse { idf_corpus, .. } if !idf_corpus.is_empty()
            )),
            "example lost its idf_corpus request"
        );
        assert!(
            cfg.requests
                .iter()
                .flat_map(SearchRequestConfig::filters)
                .any(|f| f.match_prefix.is_some()),
            "example lost its match_prefix filter"
        );
    }

    #[test]
    fn rejects_empty_requests() {
        let yaml = "collection:\n  name: x\nrequests: []\n";
        let cfg: SearchConfig = serde_yaml::from_str(yaml).unwrap();
        assert!(cfg.validate().is_err());
    }

    #[test]
    fn rejects_unknown_field() {
        let yaml = r#"
collection:
  name: x
requests:
  - kind: dense
    size: 128
    bogus: 1
"#;
        assert!(serde_yaml::from_str::<SearchConfig>(yaml).is_err());
    }
}
