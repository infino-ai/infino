// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! Commit latency for a wide table, with and without a metadata disk cache.
//!
//! The latest part's summaries section grows with the part's columns, so a
//! commit that writes it back to the metadata cache pays an fsync for bytes
//! the next commit needs. This diagnostic times `commit()` alone over a
//! 1,000-column table, the shape that makes that write visible.
//!
//! Invoked as `cargo bench -- commit-latency`; `INFINO_BENCH_COMMIT_CACHE=0`
//! runs the same commits with no metadata cache.

use std::{env, fs, sync::Arc, time::Instant};

use arrow_array::{ArrayRef, Int64Array, RecordBatch};
use arrow_schema::{DataType, Field, Schema};
use infino::supertable::{
    LocalFsStorageProvider, Supertable, SupertableOptions, manifest::disk_cache::MetadataDiskCache,
    storage::StorageProvider,
};
use tempfile::TempDir;

/// Columns in the table.
const COLUMNS: usize = 1_000;
/// Rows per commit.
const ROWS_PER_COMMIT: usize = 64;
/// Commits per run.
const COMMITS: usize = 24;
/// Metadata cache budget (1 GiB).
const METADATA_CACHE_BYTES: u64 = 1 << 30;

fn schema() -> Arc<Schema> {
    Arc::new(Schema::new(
        (0..COLUMNS)
            .map(|i| Field::new(format!("c{i}"), DataType::Int64, false))
            .collect::<Vec<_>>(),
    ))
}

fn batch(schema: &Arc<Schema>, commit: usize) -> RecordBatch {
    let columns: Vec<ArrayRef> = (0..COLUMNS)
        .map(|column| {
            let values: Vec<i64> = (0..ROWS_PER_COMMIT)
                .map(|row| {
                    (commit * ROWS_PER_COMMIT * COLUMNS + column * ROWS_PER_COMMIT + row) as i64
                })
                .collect();
            Arc::new(Int64Array::from(values)) as ArrayRef
        })
        .collect();
    RecordBatch::try_new(Arc::clone(schema), columns).expect("batch")
}

fn run_arm(with_cache: bool) {
    let dir = TempDir::new().expect("tempdir");
    let store_root = dir.path().join("store");
    fs::create_dir_all(&store_root).expect("store dir");
    let storage: Arc<dyn StorageProvider> =
        Arc::new(LocalFsStorageProvider::new(&store_root).expect("provider"));
    let schema = schema();
    let mut opts = SupertableOptions::new(Arc::clone(&schema), vec![], vec![])
        .expect("options")
        .with_storage(storage);
    if with_cache {
        let cache = MetadataDiskCache::new(
            dir.path().join("metadata-cache"),
            METADATA_CACHE_BYTES,
            None,
        )
        .expect("metadata cache");
        opts = opts.with_metadata_disk_cache(cache);
    }
    let table = Supertable::create(opts).expect("create");
    let mut writer = table.writer().expect("writer");
    for commit in 0..COMMITS {
        let batch = batch(&schema, commit);
        writer.append(&batch).expect("append");
        let started = Instant::now();
        writer.commit().expect("commit");
        eprintln!(
            "[commit-latency] cache={with_cache} commit={}/{COMMITS} took {} ms",
            commit + 1,
            started.elapsed().as_millis()
        );
    }
}

pub fn run() {
    let with_cache = env::var("INFINO_BENCH_COMMIT_CACHE").as_deref() != Ok("0");
    run_arm(with_cache);
}
