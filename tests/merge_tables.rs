// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! `merge_tables`: tables loaded on their own, merged into one.

use std::sync::Arc;

use arrow::util::pretty::pretty_format_batches;
use arrow_array::{ArrayRef, Int64Array, LargeStringArray, RecordBatch, RecordBatchIterator};
use arrow_schema::{DataType, Field, Schema, SchemaRef};
use datafusion::prelude::{col, lit};
use infino::{
    BoolMode, CompactionSettings, Connection, IndexSpec, InfinoError, OptimizeOptions, Supertable,
    connect,
};

/// Rows each transient table hydrates.
const ROWS_PER_LOAD: i64 = 1_000;
/// Transient tables loaded apart and merged into one.
const LOADS: i64 = 3;
/// Rows per hydrated superfile: small, so each load commits several.
const HYDRATE_TARGET_ROWS: usize = 256;
/// Rows per batch handed to hydrate.
const HYDRATE_BATCH_ROWS: i64 = 100;

fn schema() -> SchemaRef {
    Arc::new(Schema::new(vec![Field::new(
        "title",
        DataType::LargeUtf8,
        false,
    )]))
}

fn batch(word: &str, rows: usize) -> RecordBatch {
    let titles: Vec<String> = (0..rows).map(|i| format!("{word} row {i}")).collect();
    let column: ArrayRef = Arc::new(LargeStringArray::from(titles));
    RecordBatch::try_new(schema(), vec![column]).expect("batch")
}

fn sql_schema() -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new("n", DataType::Int64, false),
        Field::new("s", DataType::LargeUtf8, false),
    ]))
}

/// Hydrates `n` in `lo..hi`, with `s = "r<n>"`, into a new SQL-only table.
fn hydrated(db: &Connection, name: &str, lo: i64, hi: i64) -> Supertable {
    let table = db
        .create_table(name, sql_schema(), IndexSpec::new())
        .expect("create");
    let batches: Vec<_> = (lo..hi)
        .step_by(HYDRATE_BATCH_ROWS as usize)
        .map(|start| {
            let end = (start + HYDRATE_BATCH_ROWS).min(hi);
            let n = Int64Array::from((start..end).collect::<Vec<_>>());
            let s =
                LargeStringArray::from((start..end).map(|i| format!("r{i}")).collect::<Vec<_>>());
            Ok(RecordBatch::try_new(sql_schema(), vec![Arc::new(n), Arc::new(s)]).expect("batch"))
        })
        .collect();
    let loaded = table
        .hydrate(
            RecordBatchIterator::new(batches, sql_schema()),
            HYDRATE_TARGET_ROWS,
        )
        .expect("hydrate");
    assert_eq!(loaded as i64, hi - lo);
    table
}

/// One row of `query_sql` output, rendered with Arrow's display.
fn sql_row(db: &Connection, sql: &str) -> String {
    let batches = db.query_sql(sql).expect("query");
    pretty_format_batches(&batches).expect("format").to_string()
}

#[test]
fn hydrated_transient_tables_merge_into_one_complete_table() {
    let dir = tempfile::tempdir().expect("tempdir");
    let db = connect(dir.path().to_str().expect("utf-8")).expect("connect");
    let target = db
        .create_table("t", sql_schema(), IndexSpec::new())
        .expect("target");
    let loads: Vec<_> = (0..LOADS)
        .map(|i| {
            let lo = i * ROWS_PER_LOAD;
            hydrated(&db, &format!("load{i}"), lo, lo + ROWS_PER_LOAD)
        })
        .collect();
    let refs: Vec<_> = loads.iter().collect();

    let report = target.merge_tables(&refs).expect("merge");
    assert_eq!(report.rows, (LOADS * ROWS_PER_LOAD) as u64);
    let again = target.merge_tables(&refs).expect("merge again");
    assert_eq!((again.merged, again.copied), (0, 0), "a rerun adds nothing");
    drop(loads);
    for i in 0..LOADS {
        db.drop_table(&format!("load{i}"), true).expect("drop load");
    }

    hydrated(&db, "whole", 0, LOADS * ROWS_PER_LOAD);
    let query = |table: &str| {
        sql_row(
            &db,
            &format!(
                "SELECT count(*) AS rows, count(DISTINCT _id) AS ids, sum(n) AS total, \
                 min(n) AS lo, max(n) AS hi, count(DISTINCT s) AS names FROM {table}"
            ),
        )
    };
    assert_eq!(query("t"), query("whole"));
    let filtered = |table: &str| {
        sql_row(
            &db,
            &format!("SELECT n, s FROM {table} WHERE n BETWEEN 990 AND 1010 ORDER BY n"),
        )
    };
    assert_eq!(filtered("t"), filtered("whole"));
}

#[test]
fn tables_loaded_apart_merge_into_one_and_outlive_their_sources() {
    let dir = tempfile::tempdir().expect("tempdir");
    let db = connect(dir.path().to_str().expect("utf-8")).expect("connect");
    let spec = || IndexSpec::new().fts("title");
    let target = db.create_table("t", schema(), spec()).expect("target");
    target
        .append(&batch("before", 5), None)
        .expect("rows already there");
    let sources: Vec<_> = ["a", "b", "c"]
        .iter()
        .map(|name| {
            let source = db.create_table(name, schema(), spec()).expect("source");
            for _ in 0..3 {
                source.append(&batch(name, 10), None).expect("append");
            }
            source
        })
        .collect();
    let refs: Vec<_> = sources.iter().collect();

    let report = target.merge_tables(&refs).expect("merge");
    assert_eq!(report.rows, 90);
    assert_eq!(report.merged, 9);
    assert_eq!(
        report.spliced, 3,
        "every source's index layers were stacked"
    );
    let again = target.merge_tables(&refs).expect("merge again");
    assert_eq!((again.merged, again.copied), (0, 0), "a rerun adds nothing");

    drop(sources);
    for name in ["a", "b", "c"] {
        db.drop_table(name, true).expect("drop source");
    }
    let target = db.open_table("t").expect("reopen");
    let count = |word: &str| target.count("title", word, BoolMode::Or).expect("count");
    assert_eq!(count("row"), 95);
    assert_eq!(
        count("b"),
        30,
        "a source's rows are searchable in the target"
    );
    assert_eq!(count("before"), 5);
}

/// Two processes merging the same sources into one table, as when the job moves to another
/// worker mid-merge, add every row once.
#[test]
fn two_merges_into_one_table_at_once_add_each_row_once() {
    let dir = tempfile::tempdir().expect("tempdir");
    let root = dir.path().to_str().expect("utf-8").to_owned();
    let db = connect(&root).expect("connect");
    let spec = || IndexSpec::new().fts("title");
    db.create_table("t", schema(), spec()).expect("target");
    for name in ["a", "b", "c", "d"] {
        let s = db.create_table(name, schema(), spec()).expect("source");
        for _ in 0..4 {
            s.append(&batch(name, 25), None).expect("append");
        }
    }
    let run = || {
        let root = root.clone();
        std::thread::spawn(move || {
            let db = connect(&root).expect("connect");
            let t = db.open_table("t").expect("t");
            let sources: Vec<_> = ["a", "b", "c", "d"]
                .iter()
                .map(|n| db.open_table(n).expect("source"))
                .collect();
            let refs: Vec<_> = sources.iter().collect();
            t.merge_tables(&refs).map(|r| r.merged)
        })
    };
    let (x, y) = (run(), run());
    let (x, y) = (x.join().expect("join"), y.join().expect("join"));
    x.expect("first merge");
    y.expect("second merge");
    let t = connect(&root).expect("connect").open_table("t").expect("t");
    let n = t.count("title", "row", BoolMode::Or).expect("count");
    assert_eq!(n, 400);
}

/// A merge freezes its sources: they take no more rows and no compaction, so a rerun never
/// meets merged rows under new superfile ids and copies them again.
#[test]
fn a_merged_source_is_frozen_so_a_rerun_adds_nothing() {
    let dir = tempfile::tempdir().expect("tempdir");
    let db = connect(dir.path().to_str().expect("utf-8")).expect("connect");
    let spec = || IndexSpec::new().fts("title");
    let t = db.create_table("t", schema(), spec()).expect("target");
    let a = db.create_table("a", schema(), spec()).expect("source");
    for _ in 0..4 {
        a.append(&batch("a", 10), None).expect("append");
    }
    t.merge_tables(&[&a]).expect("first merge");
    assert!(matches!(
        a.append(&batch("a", 10), None),
        Err(InfinoError::Unsupported(_))
    ));
    let settings = CompactionSettings {
        min_superfiles_for_merge: 2,
        ..CompactionSettings::default()
    };
    a.optimize(&OptimizeOptions::compact(settings))
        .expect("an optimize of a frozen table does nothing");
    let again = t.merge_tables(&[&a]).expect("rerun");
    assert_eq!((again.merged, again.copied), (0, 0));
    let count = |table: &Supertable| table.count("title", "row", BoolMode::Or).expect("count");
    assert_eq!((count(&t), count(&a)), (40, 40));
}

/// A source that can't be merged is refused before it is frozen, so it keeps taking writes.
#[test]
fn a_refused_source_is_not_frozen() {
    let dir = tempfile::tempdir().expect("tempdir");
    let db = connect(dir.path().to_str().expect("utf-8")).expect("connect");
    let t = db
        .create_table("t", schema(), IndexSpec::new().fts("title"))
        .expect("target");
    let a = db
        .create_table("a", schema(), IndexSpec::new())
        .expect("source without the target's index");
    a.append(&batch("a", 10), None).expect("append");
    assert!(
        t.merge_tables(&[&a]).is_err(),
        "the index declarations differ"
    );
    a.append(&batch("a", 10), None)
        .expect("the refused source still takes rows");
}

/// Compacting the target between two runs gives the merged rows new superfile ids; the rerun
/// still adds nothing.
#[test]
fn a_rerun_after_the_target_compacts_adds_nothing() {
    let dir = tempfile::tempdir().expect("tempdir");
    let db = connect(dir.path().to_str().expect("utf-8")).expect("connect");
    let spec = || IndexSpec::new().fts("title");
    let t = db.create_table("t", schema(), spec()).expect("target");
    let a = db.create_table("a", schema(), spec()).expect("source");
    for _ in 0..4 {
        a.append(&batch("a", 10), None).expect("append");
    }
    t.merge_tables(&[&a]).expect("first merge");
    let settings = CompactionSettings {
        min_superfiles_for_merge: 2,
        ..CompactionSettings::default()
    };
    t.optimize(&OptimizeOptions::compact(settings))
        .expect("compact the target");
    let again = t.merge_tables(&[&a]).expect("rerun");
    assert_eq!(again.merged, 0);
    assert_eq!(t.count("title", "row", BoolMode::Or).expect("count"), 40);
}

/// A table can't be merged into itself, and trying leaves it writable.
#[test]
fn merging_a_table_into_itself_is_refused() {
    let dir = tempfile::tempdir().expect("tempdir");
    let db = connect(dir.path().to_str().expect("utf-8")).expect("connect");
    let t = db
        .create_table("t", schema(), IndexSpec::new().fts("title"))
        .expect("table");
    t.append(&batch("t", 10), None).expect("append");
    assert!(t.merge_tables(&[&t]).is_err());
    t.append(&batch("t", 10), None)
        .expect("the table still takes rows");
}

/// A merged source refuses deletes and updates: a tombstone on it would remove rows the target
/// keeps.
#[test]
fn a_merged_source_refuses_deletes() {
    let dir = tempfile::tempdir().expect("tempdir");
    let db = connect(dir.path().to_str().expect("utf-8")).expect("connect");
    let spec = || IndexSpec::new().fts("title");
    let t = db.create_table("t", schema(), spec()).expect("target");
    let a = db.create_table("a", schema(), spec()).expect("source");
    a.append(&batch("a", 10), None).expect("append");
    t.merge_tables(&[&a]).expect("merge");
    assert!(matches!(
        a.delete(col("title").eq(lit("a row 1"))),
        Err(InfinoError::Unsupported(_))
    ));
    assert_eq!(a.count("title", "row", BoolMode::Or).expect("count"), 10);
}

/// A source with deleted rows is refused, and stays writable.
#[test]
fn a_source_with_deleted_rows_is_refused_and_not_frozen() {
    let dir = tempfile::tempdir().expect("tempdir");
    let db = connect(dir.path().to_str().expect("utf-8")).expect("connect");
    let spec = || IndexSpec::new().fts("title");
    let t = db.create_table("t", schema(), spec()).expect("target");
    let a = db.create_table("a", schema(), spec()).expect("source");
    a.append(&batch("a", 10), None).expect("append");
    a.delete(col("title").eq(lit("a row 1"))).expect("delete");
    assert!(t.merge_tables(&[&a]).is_err());
    a.append(&batch("a", 10), None)
        .expect("the refused source still takes rows");
}

/// A handle opened before the merge has not seen the freeze, so its delete gets past the
/// up-front check; the stamp that would publish it is refused, and every row stays.
#[test]
fn a_delete_from_a_handle_that_missed_the_freeze_is_refused() {
    let dir = tempfile::tempdir().expect("tempdir");
    let root = dir.path().to_str().expect("utf-8").to_owned();
    let db = connect(&root).expect("connect");
    let spec = || IndexSpec::new().fts("title");
    let t = db.create_table("t", schema(), spec()).expect("target");
    let a = db.create_table("a", schema(), spec()).expect("source");
    a.append(&batch("a", 10), None).expect("append");
    let stale = connect(&root)
        .expect("second connection")
        .open_table("a")
        .expect("source, opened before the merge");
    t.merge_tables(&[&a]).expect("merge");
    assert!(matches!(
        stale.delete(col("title").eq(lit("a row 1"))),
        Err(InfinoError::Unsupported(_))
    ));
    let fresh = connect(&root).expect("connect").open_table("a").expect("a");
    assert_eq!(
        fresh.count("title", "row", BoolMode::Or).expect("count"),
        10
    );
    assert_eq!(t.count("title", "row", BoolMode::Or).expect("count"), 10);
}
