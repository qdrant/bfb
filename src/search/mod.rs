//! Search benchmarking: the flag-driven [`SearchProcessor`] and the
//! YAML-config-driven [`ConfigSearchProcessor`], plus shared precision/recall
//! scoring.

mod from_args;
mod from_config;

pub use from_args::SearchProcessor;
pub use from_config::ConfigSearchProcessor;

use std::collections::{HashMap, HashSet};

use qdrant_client::qdrant::point_id::PointIdOptions;
use qdrant_client::qdrant::{BatchResult, ScoredPoint};

use crate::generators::queries::Relevance;
use crate::processor::Timing;

#[derive(Debug, Default)]
struct SearchStats {
    server_timings: Vec<Timing>,
    qps: Vec<Timing>,
    rps: Vec<Timing>,
    full_timings: Vec<Timing>,
    precisions: Vec<f32>,
    /// nDCG per (request template, query-set row): a row the cursor revisits counts once.
    ndcg: HashMap<(usize, usize), f32>,
}

impl SearchStats {
    fn record_ndcg(&mut self, template_idx: usize, scores: Vec<(usize, f32)>) {
        for (query_idx, score) in scores {
            self.ndcg.insert((template_idx, query_idx), score);
        }
    }

    fn ndcgs(&self) -> Vec<f32> {
        self.ndcg.values().copied().collect()
    }
}

fn compare_search_results(exact_search: &[ScoredPoint], normal_search: &[ScoredPoint]) -> f32 {
    if normal_search.is_empty() {
        return 0.0;
    }

    let exact_ids: HashSet<_> = exact_search
        .iter()
        .map(|i| PointId::from(i.id.as_ref().unwrap().point_id_options.clone().unwrap()))
        .collect();

    let normal_ids: HashSet<_> = normal_search
        .iter()
        .map(|i| PointId::from(i.id.as_ref().unwrap().point_id_options.clone().unwrap()))
        .collect();

    let true_positive: usize = normal_ids.iter().filter(|i| exact_ids.contains(i)).count();
    let false_positive: usize = normal_ids.iter().filter(|i| !exact_ids.contains(i)).count();

    true_positive as f32 / (true_positive as f32 + false_positive as f32)
}

/// Recall of a single search against reference-dataset ground truth:
/// `|returned_ids ∩ expected[:top]| / top`, where `top` is bounded by both the
/// search limit and the number of ground-truth neighbors available. Ground
/// truth ids are dataset corpus indices, which match integer point ids when the
/// dataset was uploaded with the default integer id scheme.
fn recall_against_ground_truth(
    returned: &[ScoredPoint],
    expected: &[u64],
    search_limit: usize,
) -> f32 {
    let top = search_limit.min(expected.len());
    if top == 0 {
        return 1.0;
    }

    let expected_top: HashSet<u64> = expected.iter().take(top).copied().collect();

    let found = returned
        .iter()
        .filter_map(|p| match p.id.as_ref()?.point_id_options.as_ref()? {
            PointIdOptions::Num(num) => Some(*num),
            PointIdOptions::Uuid(_) => None,
        })
        .filter(|id| expected_top.contains(id))
        .count();

    found as f32 / top as f32
}

/// nDCG@k of one search with binary relevance: the discounted gain of the
/// relevant ids among the top `k` returned, over that of an ideal ranking.
/// `None` when the query has no relevant ids or `k` is 0.
fn ndcg_at_k(returned: &[ScoredPoint], relevant: &[u64], k: usize) -> Option<f32> {
    let relevant: HashSet<u64> = relevant.iter().copied().collect();
    if relevant.is_empty() || k == 0 {
        return None;
    }
    let gain = |rank: usize| 1.0 / ((rank + 2) as f32).log2();
    let dcg: f32 = returned
        .iter()
        .take(k)
        .enumerate()
        .filter(|(_, p)| {
            matches!(
                p.id.as_ref().and_then(|id| id.point_id_options.as_ref()),
                Some(PointIdOptions::Num(num)) if relevant.contains(num)
            )
        })
        .map(|(rank, _)| gain(rank))
        .sum();
    let ideal: f32 = (0..k.min(relevant.len())).map(gain).sum();
    Some(dcg / ideal)
}

/// nDCG@k of each response whose query carries relevant ids, keyed by its query-set row.
fn ndcg_by_query(
    results: &[BatchResult],
    relevance: &[Option<Relevance>],
    k: usize,
) -> Vec<(usize, f32)> {
    results
        .iter()
        .zip(relevance)
        .filter_map(|(result, relevance)| {
            let relevance = relevance.as_ref()?;
            Some((
                relevance.query_idx,
                ndcg_at_k(&result.result, &relevance.ids, k)?,
            ))
        })
        .collect()
}

fn compare_batch_search_results(
    exact_search: &[BatchResult],
    normal_search: &[BatchResult],
) -> Vec<f32> {
    assert_eq!(exact_search.len(), normal_search.len());
    exact_search
        .iter()
        .zip(normal_search)
        .map(|(exact, normal)| compare_search_results(&exact.result, &normal.result))
        .collect()
}

// Copy of `qdrant_client::qdrant::PointId` that implements `Eq` and `Hash`.
#[derive(Clone, PartialEq, Eq, Hash)]
enum PointId {
    Num(u64),
    Uuid(String),
}

impl From<PointIdOptions> for PointId {
    fn from(value: PointIdOptions) -> Self {
        match value {
            PointIdOptions::Num(i) => PointId::Num(i),
            PointIdOptions::Uuid(i) => PointId::Uuid(i),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use qdrant_client::qdrant::PointId as GrpcPointId;

    fn scored(ids: &[u64]) -> Vec<ScoredPoint> {
        ids.iter()
            .map(|&id| ScoredPoint {
                id: Some(GrpcPointId::from(id)),
                ..Default::default()
            })
            .collect()
    }

    #[test]
    fn recall_perfect_and_partial() {
        // All top-3 found.
        let returned = scored(&[1, 2, 3]);
        assert_eq!(
            recall_against_ground_truth(&returned, &[1, 2, 3, 4], 3),
            1.0
        );

        // 2 of top-3 found.
        let returned = scored(&[1, 9, 3]);
        assert!((recall_against_ground_truth(&returned, &[1, 2, 3], 3) - 2.0 / 3.0).abs() < 1e-6);

        // Ground truth shorter than the limit ⇒ denominator is bounded by it.
        let returned = scored(&[5, 6]);
        assert_eq!(recall_against_ground_truth(&returned, &[5, 6], 10), 1.0);
    }

    #[test]
    fn recall_ignores_extra_returned_ids() {
        // Returning more than `top` correct ids never exceeds 1.0.
        let returned = scored(&[1, 2, 3, 4, 5]);
        assert_eq!(recall_against_ground_truth(&returned, &[1, 2], 2), 1.0);
    }

    fn close(a: f32, b: f32) -> bool {
        (a - b).abs() < 1e-6
    }

    #[test]
    fn ndcg_scores_rank_against_an_ideal_ranking() {
        // Every relevant id first: a perfect ranking.
        assert_eq!(ndcg_at_k(&scored(&[1, 2, 9]), &[2, 1], 10), Some(1.0));
        // No relevant id returned.
        assert_eq!(ndcg_at_k(&scored(&[7, 8, 9]), &[1], 10), Some(0.0));
        // The only relevant id at rank 2: 1/log2(3).
        assert!(close(
            ndcg_at_k(&scored(&[9, 1]), &[1], 10).unwrap(),
            1.0 / 3f32.log2()
        ));
        // Two relevant, one found at rank 1: 1 / (1 + 1/log2(3)).
        assert!(close(
            ndcg_at_k(&scored(&[1, 9]), &[1, 2], 10).unwrap(),
            1.0 / (1.0 + 1.0 / 3f32.log2())
        ));
    }

    #[test]
    fn ndcg_counts_only_the_top_k() {
        // The relevant id sits past k.
        assert_eq!(ndcg_at_k(&scored(&[7, 8, 1]), &[1], 2), Some(0.0));
        // More relevant ids than k: the ideal ranking fills k, so k hits score 1.
        assert_eq!(ndcg_at_k(&scored(&[1, 2]), &[1, 2, 3], 2), Some(1.0));
    }

    #[test]
    fn ndcg_by_query_skips_queries_without_relevance() {
        let results = vec![
            BatchResult {
                result: scored(&[1]),
            },
            BatchResult {
                result: scored(&[2]),
            },
        ];
        let relevance = vec![
            None,
            Some(Relevance {
                query_idx: 7,
                ids: vec![2],
            }),
        ];
        assert_eq!(ndcg_by_query(&results, &relevance, 10), vec![(7, 1.0)]);
    }

    #[test]
    fn a_revisited_query_counts_once() {
        let mut stats = SearchStats::default();
        stats.record_ndcg(0, vec![(3, 1.0), (4, 0.0)]);
        stats.record_ndcg(0, vec![(3, 1.0)]);
        // The same row index under another request template is another query.
        stats.record_ndcg(1, vec![(3, 0.5)]);
        let mut scores = stats.ndcgs();
        scores.sort_by(f32::total_cmp);
        assert_eq!(scores, vec![0.0, 0.5, 1.0]);
    }

    #[test]
    fn ndcg_without_relevant_ids_is_undefined() {
        assert_eq!(ndcg_at_k(&scored(&[1]), &[], 10), None);
        assert_eq!(ndcg_at_k(&scored(&[1]), &[1], 0), None);
    }
}
