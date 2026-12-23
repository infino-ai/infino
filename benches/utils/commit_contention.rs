// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! Commit time on one wide table as it grows, with one writer and with several
//! writers committing to it at once.
//!
//! Each writer has its own handle, opened over the same storage and sharing
//! nothing in memory with the others, so they meet only at the manifest pointer
//! as writers in separate processes would. Every arm makes the same number of
//! commits in all, so the table reaches the same number of superfiles whatever
//! the writer count, and commit times can be compared at the same table size.
//!
//! A commit that loses so many races to the others that it gives up
//! (`WriteContention`) keeps its rows on the writer and is made again, as a
//! loader would; its time counts every try, and the tries that gave up are
//! counted.
//!
//! Prints one line per commit and, per block of commits, the superfiles the
//! table had, the commits' median and slowest times, and the tries that gave
//! up.
//!
//! Invoked as `cargo bench -- commit-contention`. Knobs (env vars):
//!   INFINO_BENCH_CC_COLUMNS   columns in the table (default 300)
//!   INFINO_BENCH_CC_ROWS      rows per commit (default 1,000)
//!   INFINO_BENCH_CC_COMMITS   commits per arm, over all its writers (default 800)
//!   INFINO_BENCH_CC_WRITERS   writer counts to run, one arm each (default "1,8")
//!   INFINO_BENCH_CC_BLOCK     commits per summary line (default 100)
//!   INFINO_BENCH_STORE        when set, the table lives on that object store
//!                             (see `tiers`) instead of a temporary directory

use std::{
    env, fs,
    sync::{Arc, Mutex},
    thread,
    time::Instant,
};

use arrow_array::{ArrayRef, Int64Array, RecordBatch};
use arrow_schema::{DataType, Field, Schema};
use infino::supertable::{
    BuildError, LocalFsStorageProvider, Supertable, SupertableOptions, mutations::CommitError,
    storage::StorageProvider,
};
use tempfile::TempDir;

use crate::{
    diag_common::env_usize,
    tiers::{self, cleanup_prefix},
};

/// Columns in the table when `INFINO_BENCH_CC_COLUMNS` is unset.
const DEFAULT_COLUMNS: usize = 300;
/// Rows per commit when `INFINO_BENCH_CC_ROWS` is unset.
const DEFAULT_ROWS: usize = 1_000;
/// Commits per arm, over all its writers, when `INFINO_BENCH_CC_COMMITS` is unset.
const DEFAULT_COMMITS: usize = 800;
/// Commits per summary line when `INFINO_BENCH_CC_BLOCK` is unset.
const DEFAULT_BLOCK: usize = 100;
/// Writer counts to run when `INFINO_BENCH_CC_WRITERS` is unset.
const DEFAULT_WRITERS: &str = "1,8";
/// Spreads the generated values so no two cells repeat; any odd number does.
const VALUE_STRIDE: usize = 31;
/// Milliseconds in a second.
const MS_PER_SEC: f64 = 1000.0;

fn writer_counts() -> Vec<usize> {
    env::var("INFINO_BENCH_CC_WRITERS")
        .unwrap_or_else(|_| DEFAULT_WRITERS.into())
        .split(',')
        .filter_map(|n| n.trim().parse().ok())
        .filter(|&n| n > 0)
        .collect()
}

fn schema(columns: usize) -> Arc<Schema> {
    Arc::new(Schema::new(
        (0..columns)
            .map(|i| Field::new(format!("c{i}"), DataType::Int64, false))
            .collect::<Vec<_>>(),
    ))
}

fn batch(schema: &Arc<Schema>, rows: usize, seed: usize) -> RecordBatch {
    let columns: Vec<ArrayRef> = (0..schema.fields().len())
        .map(|column| {
            let values: Vec<i64> = (0..rows)
                .map(|row| ((seed * rows + row) * VALUE_STRIDE + column) as i64)
                .collect();
            Arc::new(Int64Array::from(values)) as ArrayRef
        })
        .collect();
    RecordBatch::try_new(Arc::clone(schema), columns).expect("batch")
}

/// One timed commit: when it ended (ms since the arm began), how long it took,
/// and the superfiles its handle saw right after it.
struct Commit {
    ended_ms: u128,
    took_ms: u128,
    superfiles: usize,
    writer: usize,
    /// Tries of this commit that gave up on contention before one went in.
    gave_up: usize,
}

fn median(sorted: &[u128]) -> u128 {
    sorted.get(sorted.len() / 2).copied().unwrap_or(0)
}

fn run_arm(writers: usize, columns: usize, rows: usize, commits: usize, block: usize) {
    let (storage, cleanup, _dir): (Arc<dyn StorageProvider>, _, _) =
        if env::var_os("INFINO_BENCH_STORE").is_some() {
            let fixture = tiers::block_on(tiers::supertable_storage_fixture());
            (Arc::clone(&fixture.storage), Some(fixture), None)
        } else {
            let dir = TempDir::new().expect("tempdir");
            let root = dir.path().join("store");
            fs::create_dir_all(&root).expect("store dir");
            let storage: Arc<dyn StorageProvider> =
                Arc::new(LocalFsStorageProvider::new(&root).expect("provider"));
            (storage, None, Some(dir))
        };
    let schema = schema(columns);
    let options = || {
        SupertableOptions::new(Arc::clone(&schema), vec![], vec![])
            .expect("options")
            .with_storage(Arc::clone(&storage))
    };
    let first = Supertable::create(options()).expect("create");
    let mut handles = vec![first];
    handles
        .extend((1..writers).map(|_| Supertable::open(options()).expect("open a writer handle")));

    let per_writer = commits / writers;
    let began = Instant::now();
    let timed = Arc::new(Mutex::new(Vec::with_capacity(per_writer * writers)));
    thread::scope(|scope| {
        for (writer, table) in handles.iter().enumerate() {
            let (schema, timed) = (Arc::clone(&schema), Arc::clone(&timed));
            scope.spawn(move || {
                let mut w = table.writer().expect("writer");
                for i in 0..per_writer {
                    w.append(&batch(&schema, rows, writer * per_writer + i))
                        .expect("append");
                    let started = Instant::now();
                    let mut gave_up = 0;
                    loop {
                        match w.commit() {
                            Ok(_) => break,
                            Err(CommitError::AppendFlush(BuildError::WriteContention)) => {
                                gave_up += 1
                            }
                            Err(e) => panic!("commit: {e:?}"),
                        }
                    }
                    let took_ms = started.elapsed().as_millis();
                    let superfiles = table.stats().n_superfiles;
                    timed.lock().expect("timed").push(Commit {
                        ended_ms: began.elapsed().as_millis(),
                        took_ms,
                        superfiles,
                        writer,
                        gave_up,
                    });
                }
            });
        }
    });
    let wall_ms = began.elapsed().as_millis();

    let mut timed = Arc::try_unwrap(timed)
        .ok()
        .expect("timed")
        .into_inner()
        .expect("timed");
    timed.sort_by_key(|c| c.ended_ms);
    for (n, c) in timed.iter().enumerate() {
        eprintln!(
            "[commit-contention] writers={writers} commit={} writer={} superfiles={} took {} ms, gave up {}",
            n + 1,
            c.writer,
            c.superfiles,
            c.took_ms,
            c.gave_up
        );
    }
    println!(
        "[commit-contention] writers={writers} columns={columns} rows/commit={rows} commits={} wall {} ms, {:.1} commits/s",
        timed.len(),
        wall_ms,
        timed.len() as f64 * MS_PER_SEC / wall_ms.max(1) as f64
    );
    println!("  commits      superfiles at end  median ms  slowest ms  tries gave up");
    for (b, chunk) in timed.chunks(block.max(1)).enumerate() {
        let mut took: Vec<u128> = chunk.iter().map(|c| c.took_ms).collect();
        took.sort_unstable();
        println!(
            "  {:>4}-{:<4}  {:>17}  {:>9}  {:>10}  {:>13}",
            b * block + 1,
            b * block + chunk.len(),
            chunk.iter().map(|c| c.superfiles).max().unwrap_or(0),
            median(&took),
            took.last().copied().unwrap_or(0),
            chunk.iter().map(|c| c.gave_up).sum::<usize>()
        );
    }
    drop(handles);
    if let Some(fixture) = cleanup {
        if let Some(prefix) = fixture.cleanup.as_ref() {
            cleanup_prefix(prefix);
        }
    }
}

pub fn run() {
    let columns = env_usize("INFINO_BENCH_CC_COLUMNS", DEFAULT_COLUMNS);
    let rows = env_usize("INFINO_BENCH_CC_ROWS", DEFAULT_ROWS);
    let commits = env_usize("INFINO_BENCH_CC_COMMITS", DEFAULT_COMMITS);
    let block = env_usize("INFINO_BENCH_CC_BLOCK", DEFAULT_BLOCK);
    for writers in writer_counts() {
        run_arm(writers, columns, rows, commits, block);
    }
}
