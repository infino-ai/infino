// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! Commit latency for a wide table, with and without a metadata disk cache.
//!
//! The latest part's summaries section grows with the part's columns, so a
//! commit that writes it back to the metadata cache pays an fsync for bytes
//! the next commit needs. This diagnostic times `commit()` alone over a
//! 1,000-column table, the shape that makes that write visible.
//!
//! Invoked as `cargo bench -- commit-latency`. It runs the same commits
//! twice, with a metadata cache and with none, so one run reads both arms.

use std::{fs, sync::Arc, time::Instant};

use infino::supertable::{
    LocalFsStorageProvider, Supertable, SupertableOptions, manifest::disk_cache::MetadataDiskCache,
    storage::StorageProvider,
};
use tempfile::TempDir;

use crate::diag_common::{int64_batch, int64_schema};

/// Columns in the table.
const COLUMNS: usize = 1_000;
/// Rows per commit.
const ROWS_PER_COMMIT: usize = 64;
/// Commits per run.
const COMMITS: usize = 24;
/// Metadata cache budget (1 GiB).
const METADATA_CACHE_BYTES: u64 = 1 << 30;

fn run_arm(with_cache: bool) {
    let dir = TempDir::new().expect("tempdir");
    let store_root = dir.path().join("store");
    fs::create_dir_all(&store_root).expect("store dir");
    let storage: Arc<dyn StorageProvider> =
        Arc::new(LocalFsStorageProvider::new(&store_root).expect("provider"));
    let schema = int64_schema(COLUMNS);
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
        let batch = int64_batch(&schema, ROWS_PER_COMMIT, commit);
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
    for with_cache in [true, false] {
        run_arm(with_cache);
    }
}
