// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! On a connection with a disk cache that can hold the table, a statement downloads a whole file
//! only once its scan fetches bytes of the file that are not local: a statement answered from
//! the files' footers, indexes and local bytes downloads none.

use std::{sync::Arc, time::Duration};

use arrow_array::{Int64Array, LargeStringArray, RecordBatch};
use arrow_schema::{DataType, Field, Schema};
use datafusion::prelude::{col, lit};
use tempfile::TempDir;

use super::{SUPERFILE_PATH_FRAGMENT, SlowStores, store_marks};
use crate::{ConnectOptions, Connection, IndexSpec, connect, connect_with};

/// The table the tests query.
const TABLE: &str = "events";
/// Files appended, none merged.
const FILES: i64 = 8;
/// Rows per file: more distinct `ts` and `v` values than a file's exact value tables hold, as on
/// a real table, so no filter on them is answered by value counts.
const ROWS: i64 = 12_000;
/// Multiplier spreading `v` over a wide range, every value distinct.
const SPREAD: i64 = 2_654_435_761;
/// Modulus bounding `v`.
const V_MOD: i64 = 1_000_000_007;
/// Rows apart in each file that `s` is null: every fifth row.
const NULL_EVERY: i64 = 5;
/// The row of each deleted-from file that is deleted, its `s` not null.
const DELETED_ROW: i64 = 4_321;
/// Files apart that a row is deleted from: every fourth file, the first included.
const DELETE_EVERY: i64 = 4;
/// Distinct values of `s`.
const S_VALUES: i64 = 3;
/// Rows the range count leaves out at each end of the table.
const RANGE_MARGIN: i64 = 100;
/// Rows the top-k statement asks for.
const TOP_K: i64 = 10;
/// Longest a statement's downloads take to land.
const SETTLE: Duration = Duration::from_secs(30);

fn schema() -> Arc<Schema> {
    Arc::new(Schema::new(vec![
        Field::new("ts", DataType::Int64, false),
        Field::new("v", DataType::Int64, false),
        Field::new("s", DataType::LargeUtf8, true),
    ]))
}

fn batch(file: i64) -> RecordBatch {
    let rows: Vec<i64> = (file * ROWS..(file + 1) * ROWS).collect();
    let v = rows.iter().map(|r| r * SPREAD % V_MOD).collect::<Vec<_>>();
    let s = rows
        .iter()
        .map(|r| match r % NULL_EVERY {
            0 => None,
            1 => Some("a"),
            2 => Some("b"),
            _ => Some("c"),
        })
        .collect::<Vec<_>>();
    RecordBatch::try_new(
        schema(),
        vec![
            Arc::new(Int64Array::from(rows)),
            Arc::new(Int64Array::from(v)),
            Arc::new(LargeStringArray::from(s)),
        ],
    )
    .expect("batch")
}

/// A table of [`FILES`] files with a range index on `ts`; with `deletes`, one row deleted from
/// every [`DELETE_EVERY`]th file. Returns the directory and the rows deleted.
fn write_table(deletes: bool) -> (TempDir, i64) {
    let dir = tempfile::tempdir().expect("tempdir");
    let conn = connect(dir.path().to_str().expect("utf8")).expect("connect");
    let table = conn
        .create_table(TABLE, schema(), IndexSpec::new().range("ts"))
        .expect("create");
    for file in 0..FILES {
        table.append(&batch(file), None).expect("append");
    }
    let mut deleted = 0;
    if deletes {
        let doomed: Vec<_> = (0..FILES)
            .step_by(DELETE_EVERY as usize)
            .map(|file| lit((file * ROWS + DELETED_ROW) * SPREAD % V_MOD))
            .collect();
        deleted = doomed.len() as i64;
        table
            .delete(col("v").in_list(doomed, false))
            .expect("delete");
    }
    (dir, deleted)
}

/// A connection to `dir` as a worker connects, with a disk cache that holds the table, over
/// storage that logs every read.
fn cached_conn(dir: &TempDir) -> (Connection, TempDir, Arc<SlowStores>) {
    let cache = tempfile::tempdir().expect("cache dir");
    let stores = Arc::new(SlowStores::default());
    let wrapping = Arc::clone(&stores);
    let options = ConnectOptions::new()
        .with_cache_dir(cache.path())
        .with_storage_wrapper(move |inner| wrapping.wrap(inner));
    let conn = connect_with(dir.path().to_str().expect("utf8"), options).expect("connect");
    (conn, cache, stores)
}

/// `sql`'s first column, and the GETs of the downloads it started, once they landed.
fn column_and_downloads(conn: &Connection, sql: &str) -> (Vec<i64>, u64) {
    let meter = conn.usage_meter();
    let before = meter.snapshot();
    let batches = conn.query_sql(sql).expect(sql);
    conn.open_table(TABLE)
        .expect("open")
        .local_handle()
        .wait_until_warm(SETTLE)
        .expect("downloads settle");
    let column = batches
        .iter()
        .flat_map(|batch| {
            batch
                .column(0)
                .as_any()
                .downcast_ref::<Int64Array>()
                .expect("an Int64 column")
                .values()
                .to_vec()
        })
        .collect();
    (column, meter.snapshot().since(&before).bg_get_count)
}

/// `sql`'s one value, and the GETs of the downloads it started, once they landed.
fn value_and_downloads(conn: &Connection, sql: &str) -> (i64, u64) {
    let (column, downloads) = column_and_downloads(conn, sql);
    (column[0], downloads)
}

#[test]
fn a_statement_that_fetches_nothing_downloads_no_file() {
    // Over a fresh cache that holds the table:
    //  - a count over a `ts` range, answered from the range index;
    //  - a distinct count of `s`;
    //  - on a table with deletes, a count of `s`.
    // Each is right and starts no download of any file.
    // This test pins that opening a file for its footer or index, or reading its local bytes,
    // starts no download.
    let total = FILES * ROWS;
    let (dir, _) = write_table(false);
    let cases = [
        (
            format!(
                "SELECT COUNT(*) FROM {TABLE} WHERE ts BETWEEN {RANGE_MARGIN} AND {}",
                total - RANGE_MARGIN
            ),
            total - 2 * RANGE_MARGIN + 1,
        ),
        (format!("SELECT COUNT(DISTINCT s) FROM {TABLE}"), S_VALUES),
    ];
    for (sql, expected) in cases {
        let (conn, _cache, _) = cached_conn(&dir);
        assert_eq!(value_and_downloads(&conn, &sql), (expected, 0), "{sql}");
    }
    let (dir, deleted) = write_table(true);
    let (conn, _cache, _) = cached_conn(&dir);
    let sql = format!("SELECT COUNT(s) FROM {TABLE}");
    let not_null = total - total / NULL_EVERY - deleted;
    assert_eq!(value_and_downloads(&conn, &sql), (not_null, 0), "{sql}");
}

#[test]
fn a_scan_downloads_the_files_it_fetches() {
    // Over a fresh cache that holds the table: a distinct count of `s` fetches nothing and
    // downloads no file. Then a filter no index answers fetches `v` from every file, so it
    // downloads every file. Asked again, it reads none from storage.
    // This test pins that a file whose earlier reads were local still downloads on its first
    // fetch, so the cache warms as before.
    let (dir, _) = write_table(false);
    let (conn, _cache, stores) = cached_conn(&dir);
    let distinct = format!("SELECT COUNT(DISTINCT s) FROM {TABLE}");
    assert_eq!(value_and_downloads(&conn, &distinct), (S_VALUES, 0));
    let sql = format!("SELECT COUNT(*) FROM {TABLE} WHERE v > {}", V_MOD / 2);
    let (first, downloads) = value_and_downloads(&conn, &sql);
    assert!(
        downloads >= FILES as u64,
        "every file fetched is downloaded: {downloads} GETs"
    );
    let marks = store_marks(&stores);
    let (again, _) = value_and_downloads(&conn, &sql);
    let reads: usize = marks
        .iter()
        .map(|(store, mark)| store.reads_of_since(SUPERFILE_PATH_FRAGMENT, *mark).len())
        .sum();
    assert_eq!(again, first);
    assert_eq!(reads, 0, "the repeat reads its files from the cache");
}

#[test]
fn a_top_k_downloads_the_files_it_takes_rows_from() {
    // Over a fresh cache that holds the table: the first rows by `ts`, which the range index
    // finds, are taken from their file outside the scan. That file is downloaded.
    // This test pins that rows read outside the scan's read-ahead still warm the cache.
    let (dir, _) = write_table(false);
    let (conn, _cache, _) = cached_conn(&dir);
    let sql = format!("SELECT ts FROM {TABLE} ORDER BY ts ASC LIMIT {TOP_K}");
    let (rows, downloads) = column_and_downloads(&conn, &sql);
    assert_eq!(rows, (0..TOP_K).collect::<Vec<_>>(), "{sql}");
    assert!(downloads > 0, "the file the rows came from is downloaded");
}
