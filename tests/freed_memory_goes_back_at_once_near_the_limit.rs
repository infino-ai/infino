// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! While a statement runs with the process past three quarters of its memory limit, what is freed
//! goes back to the OS at once instead of after the allocator's delay. Further from the limit, and
//! once no statement runs, it waits out the delay as usual.
//!
//! Its own test binary, and one test, because the limit and the allocator's options belong to the
//! whole process.

#![cfg(all(target_os = "linux", feature = "mimalloc"))]
#![deny(clippy::unwrap_used)]

use std::{
    fs,
    sync::Arc,
    thread,
    time::{Duration, Instant},
};

use infino::{
    Connection, IndexSpec, InfinoError, QueryCancel,
    arrow_array::{Int64Array, RecordBatch},
    arrow_schema::{DataType, Field, Schema},
    connect,
    memory::set_process_memory_limit,
    runtime_metrics::rss::purge_allocator,
};
use libmimalloc_sys::mi_option_get;
use tempfile::TempDir;

/// `/proc/self/status` reports `RssAnon` in kB.
const KIB: u64 = 1024;
const PERCENT: u64 = 100;
/// mimalloc's `mi_option_purge_delay`: how long freed memory waits before the allocator returns it
/// to the OS, 0 for at once. Its index in mimalloc's option list.
const PURGE_DELAY_OPTION: i32 = 15;
/// Rows in the table the statement joins with itself.
const ROWS: i64 = 1 << 20;
/// Compares every pair of rows, about 5 * 10^11, holding little: it runs until cancelled.
const SLOW_QUERY: &str = "SELECT count(*) FROM numbers a JOIN numbers b ON a.n < b.n";
/// Near the limit: the statement's peak, measured far from the limit, is this share of the limit
/// in percent. Past three quarters, so freed memory goes back at once, and a quarter of headroom
/// over the peak, so the statement is not refused. A fixed share over the memory at rest left too
/// little room in a coverage build, whose counters grow the statement past it.
const NEAR_LIMIT_PEAK_PERCENT: u64 = 80;
/// Far from the limit, over the process's memory at rest, in percent: nowhere near it.
const FAR_LIMIT_PERCENT: u64 = 10_000;
/// Longest the sampler may take to switch, either way: many samples.
const SWITCHES_WITHIN: Duration = Duration::from_secs(10);
/// How long the statement runs far from the limit: many samples.
const RUNS_FAR_FOR: Duration = Duration::from_millis(300);
const POLL: Duration = Duration::from_millis(1);

#[test]
fn freed_memory_goes_back_at_once_only_while_a_statement_runs_near_the_limit() {
    let dir = TempDir::new().expect("tempdir");
    let db = load(&dir);
    let usual = purge_delay();
    assert_ne!(usual, 0, "freed memory waits out a delay by default");

    // Far from the limit, the statement's freed memory waits as usual.
    set_process_memory_limit(Some(resting_bytes() / PERCENT * FAR_LIMIT_PERCENT));
    let (delays, peak) = run_until(&db, |started| started.elapsed() >= RUNS_FAR_FOR);
    assert!(
        delays.iter().all(|&delay| delay == usual),
        "far from the limit the delay stays {usual}: {delays:?}"
    );

    // Near it, the statement's freed memory goes back at once.
    set_process_memory_limit(Some(peak / NEAR_LIMIT_PEAK_PERCENT * PERCENT));
    let (delays, _) = run_until(&db, |started| {
        purge_delay() == 0 || started.elapsed() >= SWITCHES_WITHIN
    });
    assert!(
        delays.contains(&0),
        "near the limit freed memory goes back at once: {delays:?}"
    );

    // Once the statement ends, freed memory waits again.
    let ended = Instant::now();
    while purge_delay() != usual {
        assert!(
            ended.elapsed() < SWITCHES_WITHIN,
            "with no statement running the delay is back to {usual}: {}",
            purge_delay()
        );
        thread::sleep(POLL);
    }

    set_process_memory_limit(None);
}

/// Runs [`SLOW_QUERY`] until `done`, polled with the time it started, and returns the purge delays
/// read meanwhile, one per poll, and the most anonymous resident memory the process held then.
fn run_until(db: &Connection, done: impl Fn(Instant) -> bool + Send + 'static) -> (Vec<i64>, u64) {
    let cancel = QueryCancel::new();
    let watcher = thread::spawn({
        let cancel = cancel.clone();
        move || {
            let started = Instant::now();
            let mut delays = Vec::new();
            let mut peak = rss_anon_bytes();
            while !done(started) {
                thread::sleep(POLL);
                delays.push(purge_delay());
                peak = peak.max(rss_anon_bytes());
            }
            cancel.cancel();
            (delays, peak)
        }
    });
    let err = db
        .query_sql_cancellable(SLOW_QUERY, &cancel)
        .expect_err("runs until cancelled");
    assert!(matches!(err, InfinoError::Cancelled(_)), "got {err:?}");
    watcher.join().expect("watcher")
}

fn purge_delay() -> i64 {
    // SAFETY: reads one option word and takes no pointers; a change made meanwhile reads as the
    // old value or the new one.
    unsafe { mi_option_get(PURGE_DELAY_OPTION) }
}

/// The process's memory once everything freed is back with the OS.
fn resting_bytes() -> u64 {
    purge_allocator();
    rss_anon_bytes()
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
        vec![Arc::new(Int64Array::from_iter_values(0..ROWS))],
    )
    .expect("numbers batch");
    db.create_table("numbers", schema, IndexSpec::new())
        .expect("create numbers")
        .append(&batch, None)
        .expect("append numbers");
    db
}
