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
/// The share of the limit, in percent, past which the sampler sends freed memory back at once. It
/// reads where the process sits at each sample while a statement runs, not the statement's peak.
const SWITCH_PERCENT: u64 = 75;
/// Near the limit, the process's memory is this share of the limit, in percent, set again from
/// each poll's reading: past [`SWITCH_PERCENT`] by more than the statement's memory moves between
/// two samples, and under the limit by more than it grows once it has peaked. A limit set once,
/// from memory at rest, does not hold: memory freed earlier can go back to the OS after rest is
/// read and take the process back under the switch.
const NEAR_PERCENT: u64 = SWITCH_PERCENT + 10;
/// Far from the limit, over the process's memory at rest, in percent: nowhere near it.
const FAR_LIMIT_PERCENT: u64 = 10_000;
/// Longest the sampler may take to switch, either way: many samples.
const SWITCHES_WITHIN: Duration = Duration::from_secs(10);
/// Shortest the statement runs far from the limit: many samples.
const RUNS_FAR_FOR: Duration = Duration::from_millis(300);
/// The statement runs far from the limit until its memory has made no new high for this long, so
/// a slow build (coverage) reaches its peak before it is checked against the near limit.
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

    set_process_memory_limit(Some(resting_bytes() / PERCENT * FAR_LIMIT_PERCENT));
    let (far, near) = run_far_then_near(&db);

    // Far from the limit, the statement's freed memory waits as usual.
    assert!(
        far.iter().all(|reading| reading.delay == usual),
        "far from the limit the delay stays {usual}: {:?}",
        delays(&far)
    );

    // Near it, the statement's freed memory goes back at once.
    assert!(
        near.iter().any(|reading| reading.delay == 0),
        "near the limit freed memory goes back at once: {:?}",
        delays(&near)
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

/// One poll of the watcher: how long after the statement started, the process's anonymous
/// resident memory then, and the purge delay.
struct Reading {
    at: Duration,
    rss: u64,
    delay: i64,
}

fn delays(readings: &[Reading]) -> Vec<i64> {
    readings.iter().map(|reading| reading.delay).collect()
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

/// Runs [`SLOW_QUERY`] under the limit already set until its memory has peaked, then near the
/// limit until the sampler switches or [`SWITCHES_WITHIN`] passes, and returns the readings of
/// each part, one per poll. Near the limit, every poll sets the limit from the memory it just
/// read, so the process stays past the switch however much is freed, until the sampler reads it.
fn run_far_then_near(db: &Connection) -> (Vec<Reading>, Vec<Reading>) {
    let cancel = QueryCancel::new();
    let watcher = thread::spawn({
        let cancel = cancel.clone();
        move || {
            let started = Instant::now();
            let mut far = Vec::new();
            while !peak_held(started, &far) {
                thread::sleep(POLL);
                far.push(Reading {
                    at: started.elapsed(),
                    rss: rss_anon_bytes(),
                    delay: purge_delay(),
                });
            }
            let near_from = Instant::now();
            let mut near: Vec<Reading> = Vec::new();
            while near.last().is_none_or(|reading| reading.delay != 0)
                && near_from.elapsed() < SWITCHES_WITHIN
            {
                let rss = rss_anon_bytes();
                set_process_memory_limit(Some(rss / NEAR_PERCENT * PERCENT));
                thread::sleep(POLL);
                near.push(Reading {
                    at: started.elapsed(),
                    rss,
                    delay: purge_delay(),
                });
            }
            cancel.cancel();
            (far, near)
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
