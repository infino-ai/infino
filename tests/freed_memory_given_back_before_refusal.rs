// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! Memory the process freed, but the allocator still holds, counts against the process memory
//! limit. A statement that finds the process over its limit for that alone gives it back to the
//! OS, and runs.
//!
//! Its own test binary, and one test, because the limit and the allocator belong to the whole
//! process. No statement is stopped here, so nothing else gives the memory back.

#![cfg(target_os = "linux")]
#![deny(clippy::unwrap_used)]

use std::{
    fs,
    hint::black_box,
    sync::{Arc, mpsc},
    thread,
};

use infino::{
    Connection, IndexSpec,
    arrow_array::{Int64Array, RecordBatch},
    arrow_schema::{DataType, Field, Schema},
    connect,
    memory::set_process_memory_limit,
    runtime_metrics::rss::purge_allocator,
};
use tempfile::TempDir;

const MIB: u64 = 1024 * 1024;
/// `/proc/self/status` reports `RssAnon` in kB.
const KIB: u64 = 1024;
/// Freed in pieces small enough that the allocator keeps them for reuse.
const FREED_BYTES: u64 = 512 * MIB;
const PIECE_BYTES: usize = 64 * 1024;
/// A statement that reads almost nothing.
const SMALL_QUERY: &str = "SELECT n FROM numbers WHERE n = 7";

#[test]
fn a_statement_gives_freed_memory_back_to_the_os_before_it_is_refused() {
    let dir = TempDir::new().expect("tempdir");
    let db = load(&dir);
    db.query_sql(SMALL_QUERY).expect("no limit");
    // One statement under a limit first, so what the first such statement starts, and gives back
    // as it starts, is behind the reading below.
    set_process_memory_limit(Some(u64::MAX / 2));
    db.query_sql(SMALL_QUERY).expect("far under the limit");
    purge_allocator();
    let resting = rss_anon_bytes();

    // Freed on a thread that then waits, so no later allocation of its own gives it back.
    let (freed_tx, freed_rx) = mpsc::channel();
    let (done_tx, done_rx) = mpsc::channel::<()>();
    let holder = thread::spawn(move || {
        let pieces: Vec<Vec<u8>> = (0..FREED_BYTES as usize / PIECE_BYTES)
            .map(|_| black_box(vec![1u8; PIECE_BYTES]))
            .collect();
        drop(black_box(pieces));
        freed_tx.send(()).expect("freed");
        done_rx.recv().ok();
    });
    freed_rx.recv().expect("freed");
    let held = rss_anon_bytes();
    assert!(
        held > resting + FREED_BYTES / 2,
        "the allocator gave the memory back itself: {held} B, {resting} B at rest"
    );

    // Over the limit for the freed memory alone, which leaves the process well under it.
    set_process_memory_limit(Some(held - FREED_BYTES / 4));
    db.query_sql(SMALL_QUERY)
        .expect("served once the freed memory went back");
    assert!(rss_anon_bytes() < held - FREED_BYTES / 2, "given back");

    set_process_memory_limit(None);
    done_tx.send(()).expect("done");
    holder.join().expect("holder");
}

fn rss_anon_bytes() -> u64 {
    let status = fs::read_to_string("/proc/self/status").expect("read /proc/self/status");
    let kb: u64 = status
        .lines()
        .find_map(|line| line.strip_prefix("RssAnon:"))
        .and_then(|rest| rest.split_whitespace().next())
        .and_then(|kb| kb.parse().ok())
        .expect("RssAnon in /proc/self/status");
    kb * KIB
}

fn load(dir: &TempDir) -> Connection {
    let db = connect(dir.path().to_str().expect("utf8 tempdir path")).expect("connect");
    let schema = Arc::new(Schema::new(vec![Field::new("n", DataType::Int64, false)]));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![Arc::new(Int64Array::from_iter_values(0..1024))],
    )
    .expect("numbers batch");
    db.create_table("numbers", schema, IndexSpec::new())
        .expect("create numbers")
        .append(&batch, None)
        .expect("append numbers");
    db
}
