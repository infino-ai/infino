// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! What happens around a statement that takes the process to its memory limit: how far past the
//! limit it gets, what becomes of the statements beside it, and whether what tables keep between
//! queries makes way. Also that a cancel stops a statement when there is no limit.
//!
//! Its own test binary, and its tests take turns ([`alone`]), because the limit and the allocator
//! belong to the whole process.

#![cfg(target_os = "linux")]
#![deny(clippy::unwrap_used)]

use std::{
    fs,
    sync::{
        Arc, Mutex, MutexGuard, PoisonError,
        atomic::{AtomicBool, AtomicUsize, Ordering},
        mpsc,
    },
    thread,
    time::{Duration, Instant},
};

use infino::{
    Bm25SearchOptions, Connection, IndexSpec, InfinoError, OptimizeOptions, QueryCancel,
    Supertable,
    arrow_array::{LargeStringArray, RecordBatch},
    arrow_schema::{DataType, Field, Schema},
    connect,
    memory::set_process_memory_limit,
    runtime_metrics::rss::{hold_purges, purge_allocator},
};
use tempfile::TempDir;

const MIB: u64 = 1024 * 1024;
const KIB: u64 = 1024;
/// Rows of text, and bytes of text in each.
const DOC_ROWS: usize = 4096;
const BODY_BYTES: usize = 2048;
/// Builds about 32 GiB of new strings in small batches and sorts them, so it passes any limit here.
const HEAVY_QUERY: &str = "SELECT b.name || a.body AS v FROM docs a CROSS JOIN docs b ORDER BY v";
/// The same with no sort, so no operator reserves the rows: they pile up as the result.
const LARGE_RESULT_QUERY: &str = "SELECT b.name || a.body AS v FROM docs a CROSS JOIN docs b";
/// Compares every pair of names: runs for a while and holds next to nothing.
const LIGHT_QUERY: &str = "SELECT count(*) FROM docs a JOIN docs b ON a.name < b.name";
/// A statement that reads almost nothing.
const SMALL_QUERY: &str = "SELECT name FROM docs WHERE name = 'doc 7'";

/// Held by each test for as long as it runs.
static TURN: Mutex<()> = Mutex::new(());

fn alone() -> MutexGuard<'static, ()> {
    TURN.lock().unwrap_or_else(PoisonError::into_inner)
}

/// A field of `/proc/self/status`, which reports memory in kB, in bytes.
fn status_bytes(field: &str) -> u64 {
    let status = fs::read_to_string("/proc/self/status").expect("read /proc/self/status");
    let kb: u64 = status
        .lines()
        .find_map(|line| line.strip_prefix(field))
        .and_then(|rest| rest.split_whitespace().next())
        .and_then(|kb| kb.parse().ok())
        .expect("the field in /proc/self/status");
    kb * KIB
}

fn rss_anon_bytes() -> u64 {
    status_bytes("RssAnon:")
}

/// The most anonymous memory the process has held since [`RESET_PEAK`]. The kernel keeps it, so it
/// has the spikes that reading every so often misses.
fn peak_anon_bytes() -> u64 {
    status_bytes("VmHWM:") - status_bytes("RssFile:") - status_bytes("RssShmem:")
}

/// The process's memory once everything freed is back with the OS.
fn resting_bytes() -> u64 {
    purge_allocator();
    rss_anon_bytes()
}

/// A table `name(name, body)` with `body` full-text indexed; every body holds the word `common`.
fn load(db: &Connection, name: &str) {
    load_indexed(db, name, IndexSpec::new().fts("body"));
}

fn load_indexed(db: &Connection, name: &str, index: IndexSpec) {
    let schema = Arc::new(Schema::new(vec![
        Field::new("name", DataType::LargeUtf8, false),
        Field::new("body", DataType::LargeUtf8, false),
    ]));
    let names = (0..DOC_ROWS).map(|i| format!("doc {i}"));
    let bodies = (0..DOC_ROWS).map(|i| format!("common {i:0>BODY_BYTES$}"));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(LargeStringArray::from_iter_values(names)),
            Arc::new(LargeStringArray::from_iter_values(bodies)),
        ],
    )
    .expect("batch");
    db.create_table(name, schema, index)
        .expect("create")
        .append(&batch, None)
        .expect("append");
}

fn connection(dir: &TempDir) -> Connection {
    connect(dir.path().to_str().expect("utf8 tempdir path")).expect("connect")
}

fn is_process_limit_refusal(err: &InfinoError) -> bool {
    matches!(err, InfinoError::OverBudget(msg) if msg.contains("process memory limit"))
}

/// Tables searched, and searches on each: every one returns all the table's text, about 8 MiB,
/// which the table keeps decoded.
const SEARCHED_TABLES: usize = 4;
const SEARCHES: usize = 6;

fn searchable_tables(db: &Connection) -> Vec<Supertable> {
    (0..SEARCHED_TABLES)
        .map(|t| {
            let name = format!("t{t}");
            load(db, &name);
            db.open_table(&name).expect("open")
        })
        .collect()
}

/// Fill what each of `tables` keeps between searches.
fn search_all(tables: &[Supertable]) {
    for table in tables {
        for search in 0..SEARCHES {
            let rows = table
                .bm25_search(
                    "body",
                    "common",
                    DOC_ROWS - search,
                    Bm25SearchOptions::new(),
                    Some(&["body"]),
                )
                .expect("search");
            assert!(!rows.is_empty());
        }
    }
}

/// When the cancel fires, soon enough for a release build, and how long the call may take to return after it.
const CANCEL_AFTER: Duration = Duration::from_millis(50);
const CANCEL_BOUND: Duration = Duration::from_secs(2);
/// Elements each row is repeated by: about 1 GiB of text, which takes seconds to build and sort.
const FAN_OUT: usize = 128;

#[test]
fn a_cancel_stops_a_statement_when_there_is_no_memory_limit() {
    let _turn = alone();
    let dir = TempDir::new().expect("tempdir");
    let db = connection(&dir);
    load(&db, "docs");
    set_process_memory_limit(None);
    let orgs: Vec<String> = (0..FAN_OUT).map(|i| format!("'org{i}'")).collect();
    let unyielding = format!(
        "SELECT org, body FROM (SELECT unnest(ARRAY[{}]) AS org, body FROM docs) ORDER BY org",
        orgs.join(", ")
    );
    db.query_sql(SMALL_QUERY).expect("opens the table");

    let cancel = QueryCancel::new();
    let canceller = thread::spawn({
        let cancel = cancel.clone();
        move || {
            thread::sleep(CANCEL_AFTER);
            cancel.cancel();
            Instant::now()
        }
    });
    let result = db.query_sql_cancellable(&unyielding, &cancel);
    let returned = Instant::now();
    let cancelled = canceller.join().expect("canceller");
    assert!(
        matches!(result, Err(InfinoError::Cancelled(_))),
        "the cancel had no effect: {:?}",
        result.map(|batches| batches.len())
    );
    assert!(returned - cancelled < CANCEL_BOUND);
}

/// How far above the resting memory the limit sits for a statement that grows past it.
const HEAVY_HEADROOM: u64 = 512 * MIB;
/// How far past it the process may get: half of what the default limit leaves free.
const OVERSHOOT_BOUND: u64 = 256 * MIB;
/// Written to `/proc/self/clear_refs`, starts the kernel's count of the peak again.
const RESET_PEAK: &str = "5";
/// When its memory has peaked, after it is refused.
const DRAINED_AFTER: Duration = Duration::from_millis(200);
const OVERSHOOT_RUNS: usize = 5;

#[test]
fn a_growing_statement_is_stopped_soon_after_the_limit() {
    let _turn = alone();
    let dir = TempDir::new().expect("tempdir");
    let db = connection(&dir);
    load(&db, "docs");
    set_process_memory_limit(None);
    db.query_sql(SMALL_QUERY).expect("opens the table");

    let tables = searchable_tables(&db);
    let mut past = Vec::new();
    for run in 0..2 * OVERSHOOT_RUNS {
        // In the later runs the tables keep more than the excess, so it is given back first while
        // the statement goes on growing.
        if run >= OVERSHOOT_RUNS {
            search_all(&tables);
        }
        let limit = resting_bytes() + HEAVY_HEADROOM;
        set_process_memory_limit(Some(limit));
        fs::write("/proc/self/clear_refs", RESET_PEAK).expect("reset the peak");
        let err = db.query_sql(HEAVY_QUERY).expect_err("passes the limit");
        assert!(is_process_limit_refusal(&err), "got {err:?}");
        // Work it had already started goes on until it next waits.
        thread::sleep(DRAINED_AFTER);
        past.push(peak_anon_bytes().saturating_sub(limit) / MIB);
    }
    assert!(
        past.iter().all(|&mib| mib * MIB <= OVERSHOOT_BOUND),
        "MiB past the limit: {past:?}"
    );
}

/// How long a purge is made to take: far longer than a statement needs to pass [`OVERSHOOT_BOUND`].
const SLOW_PURGE: Duration = Duration::from_millis(1500);

#[test]
fn the_limit_is_watched_while_memory_is_given_back() {
    let _turn = alone();
    let dir = TempDir::new().expect("tempdir");
    let db = connection(&dir);
    load(&db, "docs");
    set_process_memory_limit(None);
    db.query_sql(SMALL_QUERY).expect("opens the table");
    set_process_memory_limit(Some(resting_bytes() + HEAVY_HEADROOM));

    let (holds, held) = mpsc::channel();
    let purge = thread::spawn(move || {
        let _purging = hold_purges();
        holds.send(()).expect("the test waits for it");
        thread::sleep(SLOW_PURGE);
    });
    held.recv().expect("held");
    // What this one leaves is given back while nothing runs, which the purge above keeps waiting.
    db.query_sql(HEAVY_QUERY).expect_err("passes the limit");
    thread::sleep(DRAINED_AFTER);
    let limit = rss_anon_bytes() + HEAVY_HEADROOM;
    set_process_memory_limit(Some(limit));
    fs::write("/proc/self/clear_refs", RESET_PEAK).expect("reset the peak");
    let err = db.query_sql(HEAVY_QUERY).expect_err("passes the limit");
    assert!(is_process_limit_refusal(&err), "got {err:?}");
    purge.join().expect("purge");
    let past = peak_anon_bytes().saturating_sub(limit);
    assert!(past <= OVERSHOOT_BOUND, "{} MiB past", past / MIB);
}

/// Light statements running beside the heavy one, and how often it runs.
const LIGHT_CLIENTS: usize = 4;
const HEAVY_RUNS: usize = 5;
/// The limit's distance from the resting memory for them: about that of a 2 GiB container.
const SHARED_HEADROOM: u64 = 1536 * MIB;

#[test]
fn a_statement_that_fills_memory_is_the_one_refused() {
    refuses_only(HEAVY_QUERY);
}

/// Text with no index is scanned as views, which a sort takes in larger steps.
#[test]
fn a_statement_that_fills_memory_with_unindexed_text_is_the_one_refused() {
    refuses_only_over(HEAVY_QUERY, IndexSpec::new());
}

#[test]
fn a_statement_whose_result_fills_memory_is_the_one_refused() {
    refuses_only(LARGE_RESULT_QUERY);
}

/// Runs `heavy`, which passes the limit, beside light statements, and checks none of those is
/// refused, and that sparing them lets the process get no further past the limit than a statement
/// alone does ([`OVERSHOOT_BOUND`]).
fn refuses_only(heavy: &str) {
    refuses_only_over(heavy, IndexSpec::new().fts("body"));
}

/// [`refuses_only`] over a table indexed by `index`.
fn refuses_only_over(heavy: &str, index: IndexSpec) {
    let _turn = alone();
    let dir = TempDir::new().expect("tempdir");
    let db = connection(&dir);
    load_indexed(&db, "docs", index);
    set_process_memory_limit(None);
    db.query_sql(LIGHT_QUERY).expect("no limit");
    let limit = resting_bytes() + SHARED_HEADROOM;
    set_process_memory_limit(Some(limit));
    fs::write("/proc/self/clear_refs", RESET_PEAK).expect("reset the peak");

    let done = Arc::new(AtomicBool::new(false));
    let refused = Arc::new(AtomicUsize::new(0));
    let served = Arc::new(AtomicUsize::new(0));
    let clients: Vec<_> = (0..LIGHT_CLIENTS)
        .map(|_| {
            let (db, done) = (db.clone(), Arc::clone(&done));
            let (refused, served) = (Arc::clone(&refused), Arc::clone(&served));
            thread::spawn(move || {
                while !done.load(Ordering::Relaxed) {
                    match db.query_sql(LIGHT_QUERY) {
                        Ok(_) => served.fetch_add(1, Ordering::Relaxed),
                        Err(err) => {
                            assert!(is_process_limit_refusal(&err), "got {err:?}");
                            refused.fetch_add(1, Ordering::Relaxed)
                        }
                    };
                }
            })
        })
        .collect();
    for _ in 0..HEAVY_RUNS {
        let err = db.query_sql(heavy).expect_err("passes the limit");
        assert!(is_process_limit_refusal(&err), "got {err:?}");
    }
    thread::sleep(DRAINED_AFTER);
    let past = peak_anon_bytes().saturating_sub(limit);
    done.store(true, Ordering::Relaxed);
    for client in clients {
        client.join().expect("client");
    }
    let (refused, served) = (
        refused.load(Ordering::Relaxed),
        served.load(Ordering::Relaxed),
    );
    assert!(served > 0, "{refused} refused");
    assert_eq!(refused, 0, "{served} served");
    assert!(past <= OVERSHOOT_BOUND, "{} MiB past", past / MIB);
}

/// Less than the tables keep together.
const KEPT_HEADROOM: u64 = 64 * MIB;

#[test]
fn what_tables_keep_between_searches_makes_way_for_a_statement() {
    let _turn = alone();
    let dir = TempDir::new().expect("tempdir");
    let db = connection(&dir);
    load(&db, "docs");
    set_process_memory_limit(None);
    db.query_sql(SMALL_QUERY).expect("opens the table");
    let tables = searchable_tables(&db);
    let before = resting_bytes();
    search_all(&tables);
    let kept = resting_bytes() - before;
    assert!(kept > KEPT_HEADROOM, "the tables keep {kept} B");

    set_process_memory_limit(Some(before + KEPT_HEADROOM));
    db.query_sql(SMALL_QUERY)
        .expect("what the tables keep makes way");
}

/// Small superfiles merged into one, and the rows of each: enough rows that the merge chooses
/// its own document order.
const MERGED_FILES: usize = 64;
const ROWS_PER_FILE: usize = 128;
/// Twice what the merge needs, and a third of what it took while its term tables were sized by
/// the hash space rather than by the terms.
const SMALL_MERGE_BOUND: u64 = 128 * MIB;

#[test]
fn merging_small_superfiles_holds_little_memory() {
    let _turn = alone();
    set_process_memory_limit(None);
    let dir = TempDir::new().expect("tempdir");
    let db = connection(&dir);
    let schema = Arc::new(Schema::new(vec![Field::new(
        "body",
        DataType::LargeUtf8,
        false,
    )]));
    let table = db
        .create_table("small", Arc::clone(&schema), IndexSpec::new().fts("body"))
        .expect("create");
    for file in 0..MERGED_FILES {
        let bodies = (0..ROWS_PER_FILE).map(|row| format!("word{file} word{row} common"));
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![Arc::new(LargeStringArray::from_iter_values(bodies))],
        )
        .expect("batch");
        table.append(&batch, None).expect("append");
    }

    let superfiles = || {
        let reader = table.local_handle().reader().expect("reader");
        reader.n_superfiles()
    };
    assert_eq!(superfiles(), MERGED_FILES, "one superfile per append");

    let before = resting_bytes();
    fs::write("/proc/self/clear_refs", RESET_PEAK).expect("reset the peak");
    table
        .optimize(&OptimizeOptions::default())
        .expect("optimize");
    let grew = peak_anon_bytes().saturating_sub(before);
    assert_eq!(superfiles(), 1, "the merge ran");
    assert!(grew <= SMALL_MERGE_BOUND, "{} MiB", grew / MIB);
}
