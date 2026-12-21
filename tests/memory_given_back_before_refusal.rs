// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! A stopped SQL statement does not block the ones after it. The memory it freed stays with the
//! allocator and still counts against the process memory limit, so the next statement has to give
//! it back, and let unused cached columns go, before it is refused.
//!
//! Its own test binary, and one test, because the limit, the allocator and the column cache belong
//! to the whole process.

#![cfg(target_os = "linux")]
#![deny(clippy::unwrap_used)]

use std::{
    fs,
    hint::black_box,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    thread,
    time::{Duration, Instant},
};

use infino::{
    Connection, IndexSpec, InfinoError, QueryCancel,
    arrow_array::{ArrayRef, Int64Array, LargeStringArray, RecordBatch},
    arrow_schema::{DataType, Field, Schema},
    connect,
    memory::set_process_memory_limit,
    runtime_metrics::rss::purge_allocator,
    set_decoded_column_cache_bytes,
};
use tempfile::TempDir;

const MIB: u64 = 1024 * 1024;
/// `/proc/self/status` reports `RssAnon` in kB.
const KIB: u64 = 1024;
/// Rows of text, and bytes of text in each: the heavy statement joins the table with itself.
const DOC_ROWS: usize = 4096;
const BODY_BYTES: usize = 2048;
/// Builds about 32 GiB of new strings in small batches, so it passes any limit set here.
const HEAVY_QUERY: &str = "SELECT b.name || a.body AS v FROM docs a CROSS JOIN docs b ORDER BY v";
/// A statement that reads almost nothing.
const SMALL_QUERY: &str = "SELECT name FROM docs WHERE name = 'doc 7'";
/// Builds about 100 MiB of new strings, and sorts them on every core and merges the sorted parts,
/// which takes more memory the more cores there are: most of the heavy statement's headroom.
const MEDIUM_QUERY: &str = "SELECT b.name || a.body AS v FROM docs a \
     CROSS JOIN (SELECT name FROM docs LIMIT 12) b ORDER BY v";
/// How far above the resting memory the limit sits for the heavy statement at least, and how much
/// more than the medium statement grows by it leaves room for.
const HEAVY_HEADROOM: u64 = 512 * MIB;
const MEDIUM_SHARE_DIVISOR: u64 = 2;
/// The same for the cancelled statement, and how much of it the statement takes before it is
/// cancelled: past half the limit, and far enough under it that no sample refuses it first.
const CANCEL_HEADROOM: u64 = 3072 * MIB;
const CANCEL_AFTER: u64 = 1792 * MIB;
/// Numeric columns, and rows in each: one decodes to 16 MiB.
const COLUMNS: usize = 16;
const NUMBER_ROWS: i64 = 2 * 1024 * 1024;
/// Room for every column, so only memory pressure can let one go.
const CACHE_BYTES: u64 = 1024 * MIB;
/// Less than the columns hold together (256 MiB), more than one scan needs.
const CACHE_HEADROOM: u64 = 160 * MIB;
/// Live bytes the test holds to keep the process over its limit, and for how long: less than a
/// statement waits for room.
const HELD_BYTES: usize = 256 * MIB as usize;
const HELD_FOR: Duration = Duration::from_millis(300);
/// How long an idle process may take to give a cancelled statement's memory back.
const IDLE_DEADLINE: Duration = Duration::from_secs(8);
const POLL: Duration = Duration::from_millis(5);
/// How often [`peak_while`] reads the process: often enough to catch a sort's peak.
const PEAK_POLL: Duration = Duration::from_millis(2);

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

/// The most the process held while `run` ran.
fn peak_while(run: impl FnOnce()) -> u64 {
    let done = Arc::new(AtomicBool::new(false));
    let peak = Arc::new(AtomicU64::new(0));
    let watcher = thread::spawn({
        let (done, peak) = (Arc::clone(&done), Arc::clone(&peak));
        move || {
            while !done.load(Ordering::Relaxed) {
                peak.fetch_max(rss_anon_bytes(), Ordering::Relaxed);
                thread::sleep(PEAK_POLL);
            }
        }
    });
    run();
    done.store(true, Ordering::Relaxed);
    watcher.join().expect("watcher");
    peak.load(Ordering::Relaxed)
}

/// The process's memory once everything freed is back with the OS.
fn resting_bytes() -> u64 {
    purge_allocator();
    rss_anon_bytes()
}

fn load(dir: &TempDir) -> Connection {
    let db = connect(dir.path().to_str().expect("utf8 tempdir path")).expect("connect");
    let docs = Arc::new(Schema::new(vec![
        Field::new("name", DataType::LargeUtf8, false),
        Field::new("body", DataType::LargeUtf8, false),
    ]));
    let names = (0..DOC_ROWS).map(|i| format!("doc {i}"));
    let bodies = (0..DOC_ROWS).map(|i| format!("{i:0>BODY_BYTES$}"));
    let batch = RecordBatch::try_new(
        Arc::clone(&docs),
        vec![
            Arc::new(LargeStringArray::from_iter_values(names)),
            Arc::new(LargeStringArray::from_iter_values(bodies)),
        ],
    )
    .expect("docs batch");
    db.create_table("docs", docs, IndexSpec::new())
        .expect("create docs")
        .append(&batch, None)
        .expect("append docs");

    let numbers = Arc::new(Schema::new(
        (0..COLUMNS)
            .map(|c| Field::new(format!("c{c}"), DataType::Int64, false))
            .collect::<Vec<_>>(),
    ));
    let columns = (0..COLUMNS as i64)
        .map(|c| {
            Arc::new(Int64Array::from_iter_values(
                (0..NUMBER_ROWS).map(|r| r ^ c),
            )) as ArrayRef
        })
        .collect();
    let batch = RecordBatch::try_new(Arc::clone(&numbers), columns).expect("numbers batch");
    db.create_table("numbers", numbers, IndexSpec::new())
        .expect("create numbers")
        .append(&batch, None)
        .expect("append numbers");
    db
}

fn run(db: &Connection, sql: &str) -> Result<(), InfinoError> {
    db.query_sql(sql).map(drop)
}

fn is_process_limit_refusal(err: &InfinoError) -> bool {
    matches!(err, InfinoError::OverBudget(msg) if msg.contains("process memory limit"))
}

#[test]
fn a_statement_gives_unused_memory_back_before_it_is_refused() {
    assert!(set_decoded_column_cache_bytes(CACHE_BYTES));
    let dir = TempDir::new().expect("tempdir");
    let db = load(&dir);
    set_process_memory_limit(None);
    run(&db, SMALL_QUERY).expect("no limit");

    // The statement right after a refused one is served, with no wait for the allocator.
    let resting = resting_bytes();
    let medium = peak_while(|| run(&db, MEDIUM_QUERY).expect("no limit")) - resting;
    let headroom = HEAVY_HEADROOM.max(medium + medium / MEDIUM_SHARE_DIVISOR);
    set_process_memory_limit(Some(resting_bytes() + headroom));
    run(&db, MEDIUM_QUERY).expect("fits the limit in a process with nothing to give back");
    let err = run(&db, HEAVY_QUERY).expect_err("the joined text passes the limit");
    assert!(is_process_limit_refusal(&err), "got {err:?}");
    run(&db, SMALL_QUERY).expect("served right after a refusal");

    // Even one that needs most of the room itself, which the stopped one's memory would fill.
    let err = run(&db, HEAVY_QUERY).expect_err("the joined text passes the limit");
    assert!(is_process_limit_refusal(&err), "got {err:?}");
    run(&db, MEDIUM_QUERY).expect("given the room a refused statement held");

    // A cancelled statement's memory goes back with no statement after it.
    let rest = resting_bytes();
    let limit = rest + CANCEL_HEADROOM;
    set_process_memory_limit(Some(limit));
    let cancel = QueryCancel::new();
    let canceller = thread::spawn({
        let cancel = cancel.clone();
        move || {
            while rss_anon_bytes() < rest + CANCEL_AFTER {
                thread::sleep(POLL);
            }
            cancel.cancel();
        }
    });
    let err = db
        .query_sql_cancellable(HEAVY_QUERY, &cancel)
        .expect_err("cancelled");
    assert!(matches!(err, InfinoError::Cancelled(_)), "got {err:?}");
    canceller.join().expect("canceller");
    let cancelled = Instant::now();
    while rss_anon_bytes() > limit / 2 {
        assert!(
            cancelled.elapsed() < IDLE_DEADLINE,
            "an idle process kept {} B of a cancelled statement",
            rss_anon_bytes()
        );
        thread::sleep(POLL);
    }

    // A statement that finds the process over its limit waits for memory that is about to go.
    set_process_memory_limit(Some(resting_bytes() + HELD_BYTES as u64 / 2));
    let held = black_box(vec![1u8; HELD_BYTES]);
    let holder = thread::spawn(move || {
        thread::sleep(HELD_FOR);
        drop(held);
    });
    run(&db, SMALL_QUERY).expect("served once the memory went");
    holder.join().expect("holder");

    // Kept columns go when they are what holds the process over: together they pass the limit.
    let limit = resting_bytes() + CACHE_HEADROOM;
    set_process_memory_limit(Some(limit));
    for c in 0..COLUMNS {
        run(
            &db,
            &format!("SELECT sum(c{c}) FROM numbers WHERE c{c} > 5"),
        )
        .unwrap_or_else(|e| panic!("scan of c{c}: {e}"));
    }
    run(&db, SMALL_QUERY).expect("served with the column cache full");
}
