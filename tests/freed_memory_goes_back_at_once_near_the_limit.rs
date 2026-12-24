// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! While a statement runs with the process past three quarters of its memory limit, what is freed
//! goes back to the OS at once instead of after the allocator's delay. Further from the limit, and
//! once no statement runs, it waits out the delay as usual.
//!
//! Its own test binary, and one test, because the limit and the allocator's options belong to the
//! whole process.

#![cfg(feature = "mimalloc")]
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
/// The share of the limit, in percent, past which the sampler sends freed memory back at once: it
/// reads where the process sits while the statement runs, not the statement's peak.
const SWITCH_PERCENT: u64 = 75;
/// Far from the limit, over the process's memory at rest, in percent: nowhere near it.
const FAR_LIMIT_PERCENT: u64 = 10_000;
/// Longest the sampler may take to switch, either way: many samples.
const SWITCHES_WITHIN: Duration = Duration::from_secs(10);
/// Shortest the statement runs far from the limit: many samples.
const RUNS_FAR_FOR: Duration = Duration::from_millis(300);
/// The statement runs far from the limit until its memory has made no new high for this long, so
/// a slow build (coverage) reaches its peak before the near limit is set from it.
const PEAK_HOLDS_FOR: Duration = Duration::from_millis(200);
/// Longest the statement runs far from the limit, whether or not its memory has stopped rising.
const RUNS_FAR_AT_MOST: Duration = Duration::from_secs(10);
const POLL: Duration = Duration::from_millis(1);

#[test]
fn freed_memory_goes_back_at_once_only_while_a_statement_runs_near_the_limit() {
    let dir = TempDir::new().expect("tempdir");
    let db = load(&dir);
    let usual = purge_delay();
    assert_ne!(usual, 0, "freed memory waits out a delay by default");

    // Far from the limit, the statement's freed memory waits as usual.
    set_process_memory_limit(Some(resting_bytes() / PERCENT * FAR_LIMIT_PERCENT));
    let (delays, readings) = run_until(&db, |started, readings| peak_held(started, readings));
    assert!(
        delays.iter().all(|&delay| delay == usual),
        "far from the limit the delay stays {usual}: {delays:?}"
    );

    // Near it, the statement's freed memory goes back at once. The limit sits above the
    // statement's peak, so it is not refused, and low enough that where the statement settles is
    // past the switch, so the sampler switches; both measured far from the limit, in this build.
    let peak = readings
        .iter()
        .map(|reading| reading.rss)
        .max()
        .unwrap_or(0);
    let settled = settled_bytes(&readings);
    let switches_under = settled / SWITCH_PERCENT * PERCENT;
    assert!(
        switches_under > peak,
        "no limit both holds the statement's peak of {peak} B and puts where it settles, \
         {settled} B, past {SWITCH_PERCENT}% of the limit: that needs a limit under \
         {switches_under} B"
    );
    set_process_memory_limit(Some(peak + (switches_under - peak) / 2));
    let (delays, _) = run_until(&db, |started, _| {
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

/// One poll of the watcher: how long after the statement started, and the process's anonymous
/// resident memory then.
struct Reading {
    at: Duration,
    rss: u64,
}

/// Whether the statement has run far from the limit long enough: past [`RUNS_FAR_FOR`] with no
/// new high in its memory for [`PEAK_HOLDS_FOR`], or past [`RUNS_FAR_AT_MOST`] regardless.
fn peak_held(started: Instant, readings: &[Reading]) -> bool {
    let elapsed = started.elapsed();
    if elapsed >= RUNS_FAR_AT_MOST {
        return true;
    }
    let peak = readings.iter().map(|reading| reading.rss).max();
    let peaked_at = readings
        .iter()
        .find(|reading| Some(reading.rss) == peak)
        .map(|reading| reading.at);
    elapsed >= RUNS_FAR_FOR && peaked_at.is_some_and(|at| elapsed - at >= PEAK_HOLDS_FOR)
}

/// Where the statement settles: the least memory the process held over the second half of the
/// run.
fn settled_bytes(readings: &[Reading]) -> u64 {
    let half = readings
        .last()
        .map_or(Duration::ZERO, |reading| reading.at / 2);
    readings
        .iter()
        .filter(|reading| reading.at >= half)
        .map(|reading| reading.rss)
        .min()
        .unwrap_or(0)
}

/// Runs [`SLOW_QUERY`] until `done`, polled with the time it started and the readings so far, and
/// returns the purge delays read meanwhile, one per poll, with the process's memory at each poll.
fn run_until(
    db: &Connection,
    done: impl Fn(Instant, &[Reading]) -> bool + Send + 'static,
) -> (Vec<i64>, Vec<Reading>) {
    let cancel = QueryCancel::new();
    let watcher = thread::spawn({
        let cancel = cancel.clone();
        move || {
            let started = Instant::now();
            let mut delays = Vec::new();
            let mut readings = Vec::new();
            while !done(started, &readings) {
                thread::sleep(POLL);
                delays.push(purge_delay());
                readings.push(Reading {
                    at: started.elapsed(),
                    rss: rss_anon_bytes(),
                });
            }
            cancel.cancel();
            (delays, readings)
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
