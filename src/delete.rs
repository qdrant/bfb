//! `--delete N`: delete points by id, as the upload sent them.
//!
//! The ids are `--offset .. --offset + N`, the range an upload with the same
//! `--offset` wrote, sent in batches of `--batch-size` with `--parallel`
//! requests in flight. The phase runs after the upload and before the index
//! wait, so `--skip-create --skip-upload --delete N` deletes from an existing
//! collection and the wait that follows measures how long the server takes
//! to be green again (Qdrant's vacuum optimizer, `deleted_threshold` and
//! `vacuum_min_vector_number`).

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use anyhow::Result;
use futures::stream::StreamExt;
use qdrant_client::Qdrant;
use qdrant_client::qdrant::shard_key::Key;
use qdrant_client::qdrant::{DeletePointsBuilder, PointId, PointsIdsList};
use tokio::join;

use crate::args::Args;
use crate::client::{get_config, retry_with_clients};
use crate::results::DeletePhase;
use crate::stats::throttler;

/// The ids of batch `batch` out of `count` points starting at `offset`.
fn batch_ids(offset: usize, count: usize, batch_size: usize, batch: usize) -> Vec<u64> {
    let start = batch * batch_size;
    let end = (start + batch_size).min(count);
    (start..end).map(|i| (offset + i) as u64).collect()
}

/// Deletes one batch and returns how many ids it named.
async fn delete_batch(clients: &[Qdrant], args: &Args, ids: Vec<u64>) -> Result<usize> {
    let n = ids.len();
    let ids: Vec<PointId> = ids.into_iter().map(PointId::from).collect();
    let mut request = DeletePointsBuilder::new(args.collection_name.clone())
        .points(PointsIdsList { ids })
        .wait(args.wait_on_upsert);
    if let Some(ordering) = args.write_ordering {
        request = request.ordering(ordering);
    }
    if let Some(shard_key) = &args.shard_key {
        request = request.shard_key_selector(vec![Key::Keyword(shard_key.to_string())]);
    }
    let request = request.build();
    retry_with_clients(clients, args, |client| {
        client.delete_points(request.clone())
    })
    .await?;
    Ok(n)
}

pub async fn delete_points(
    args: &Args,
    count: usize,
    stopped: Arc<AtomicBool>,
) -> Result<DeletePhase> {
    let mut clients = Vec::new();
    for config in get_config(args) {
        clients.push(Qdrant::new(config)?);
    }
    let batch_size = args.batch_size.max(1);
    let num_batches = count.div_ceil(batch_size);

    let started = Instant::now();
    let sent = (0..num_batches)
        .take_while(|_| !stopped.load(Ordering::Relaxed))
        .map(|b| delete_batch(&clients, args, batch_ids(args.offset, count, batch_size, b)));
    let mut throttler = throttler(args.throttle);
    let mut stream = futures::stream::iter(sent).buffer_unordered(args.parallel);
    let mut deleted = 0usize;
    while let (Some(()), Some(result)) = { join!(throttler.next(), stream.next()) } {
        deleted += result?;
    }
    let phase = DeletePhase::new(started.elapsed().as_secs_f64(), deleted);
    println!(
        "Deleted {} points in {:.3} s ({:.0} points/s)",
        phase.num_points, phase.duration_secs, phase.points_per_sec
    );
    Ok(phase)
}

#[cfg(test)]
mod tests {
    use super::batch_ids;

    #[test]
    fn batches_cover_the_range_once() {
        let all: Vec<u64> = (0..4).flat_map(|b| batch_ids(1000, 250, 70, b)).collect();
        assert_eq!(all, (1000..1250).collect::<Vec<u64>>());
        assert_eq!(
            batch_ids(1000, 250, 70, 3),
            (1210..1250).collect::<Vec<u64>>()
        );
        assert!(batch_ids(0, 250, 70, 4).is_empty());
    }
}
