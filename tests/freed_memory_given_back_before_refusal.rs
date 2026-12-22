// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! Memory the process freed, but the allocator still holds, counts against the process memory
//! limit. A statement that finds the process over its limit for that alone gives it back to the
//! OS, and runs.
//!
//! Its own test binary, and one test, because the limit and the allocator belong to the whole
//! process. The allocator here never returns freed memory by itself, and no statement is stopped,
//! so only the statement's hand-back can give it back.

#![cfg(all(target_os = "linux", feature = "mimalloc"))]
#![deny(clippy::unwrap_used)]

use std::{fs, hint::black_box, sync::Arc, thread};

use infino::{
    Connection, IndexSpec,
    arrow_array::{Int64Array, RecordBatch},
    arrow_schema::{DataType, Field, Schema},
    connect,
    memory::set_process_memory_limit,
    runtime_metrics::rss::purge_allocator,
};
use libmimalloc_sys::mi_option_set;
use tempfile::TempDir;

const MIB: u64 = 1024 * 1024;
/// `/proc/self/status` reports `RssAnon` in kB.
const KIB: u64 = 1024;
/// Freed in pieces small enough that the allocator keeps them for reuse.
const FREED_BYTES: u64 = 512 * MIB;
const PIECE_BYTES: usize = 64 * 1024;
/// mimalloc's `mi_option_purge_delay`: how long freed memory waits before the allocator returns it
/// to the OS by itself. Its index in mimalloc's option list.
const PURGE_DELAY_OPTION: i32 = 15;
/// Longer than the test: the allocator never returns freed memory by itself, only when collected.
/// Not -1, which would stop a forced collect from returning it too.
const NEVER_MS: i64 = 3_600_000;
/// A statement that reads almost nothing.
const SMALL_QUERY: &str = "SELECT n FROM numbers WHERE n = 7";

#[test]
fn a_statement_gives_freed_memory_back_to_the_os_before_it_is_refused() {
    // SAFETY: a plain write, made before the engine starts any thread that could read it.
    unsafe { mi_option_set(PURGE_DELAY_OPTION, NEVER_MS) };
    let dir = TempDir::new().expect("tempdir");
    let db = load(&dir);
    db.query_sql(SMALL_QUERY).expect("no limit");
    // Twice: one can be skipped while another runs, which leaves memory to expire at the old delay.
    purge_allocator();
    purge_allocator();
    let resting = rss_anon_bytes();

    // Freed on a thread that ends, so the memory is the allocator's, not the thread's.
    thread::spawn(|| {
        let pieces: Vec<Vec<u8>> = (0..FREED_BYTES as usize / PIECE_BYTES)
            .map(|_| black_box(vec![1u8; PIECE_BYTES]))
            .collect();
        drop(black_box(pieces));
    })
    .join()
    .expect("freed");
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
