// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors
//! A statement joining two tables whose columns each fit the decoded-column
//! cache, but not together, reads one of them through the cache and the
//! other through the Parquet scan: kept together, each scan would push out
//! the columns the other kept, and every run would decode them all again.
//! Read alone, each table reads through the cache. Its own binary, because
//! the host configuration (and with it the process's decoded-column cache)
//! is read once per process.
#![deny(clippy::unwrap_used)]

use std::sync::Arc;

use infino::{
    Connection, IndexSpec,
    arrow_array::{Array, Int64Array, RecordBatch, StringArray},
    arrow_schema::{DataType, Field, Schema},
    connect,
};
use tempfile::TempDir;

/// Rows in each table.
const ROWS: i64 = 200_000;

/// Bytes of decoded columns the process keeps: more than one table's two
/// `Int64` columns take decoded (16 bytes a row), less than both tables'.
const KEPT_BYTES: u64 = 4 * 1024 * 1024;

/// The rows of `a` the join keeps: those whose `v` is a multiple of this.
const A_EVERY: i64 = 7;

/// The rows of `b` the join keeps: those whose `v` is a multiple of this.
const B_EVERY: i64 = 5;

/// How a plan names the scan of kept decoded columns.
const CACHED_SCAN: &str = "CachedScanExec:";

/// The rows each table reads alone: those whose `v` is a multiple of this.
const ALONE_EVERY: i64 = 3;

/// How a plan names the Parquet scan.
const PARQUET_SCAN: &str = "DataSourceExec:";

/// The join, over both tables' `k` and `v`.
fn join() -> String {
    format!(
        "SELECT count(*) AS n FROM a JOIN b ON a.k = b.k \
         WHERE a.v % {A_EVERY} = 0 AND b.v % {B_EVERY} = 0"
    )
}

/// The plan `EXPLAIN` gives for `sql`, its lines joined.
fn plan(conn: &Connection, sql: &str) -> String {
    conn.query_sql(&format!("EXPLAIN {sql}"))
        .unwrap_or_else(|e| panic!("EXPLAIN {sql}: {e}"))
        .iter()
        .flat_map(|b| {
            let plans = b
                .column(1)
                .as_any()
                .downcast_ref::<StringArray>()
                .expect("plan column")
                .clone();
            (0..plans.len())
                .filter(|i| plans.is_valid(*i))
                .map(|i| plans.value(i).to_owned())
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// A table `name` of `Int64` columns `k` (the row's number) and `v` (`k`
/// reversed), in one append.
fn table(conn: &Connection, name: &str) {
    let schema = Arc::new(Schema::new(vec![
        Field::new("k", DataType::Int64, false),
        Field::new("v", DataType::Int64, false),
    ]));
    conn.create_table(name, Arc::clone(&schema), IndexSpec::new())
        .unwrap_or_else(|e| panic!("create {name}: {e}"))
        .append(
            &RecordBatch::try_new(
                schema,
                vec![
                    Arc::new(Int64Array::from_iter_values(0..ROWS)),
                    Arc::new(Int64Array::from_iter_values((0..ROWS).rev())),
                ],
            )
            .expect("batch"),
            None,
        )
        .unwrap_or_else(|e| panic!("append {name}: {e}"));
}

/// The join's one count.
fn count(conn: &Connection) -> i64 {
    let batches = conn.query_sql(&join()).expect("join");
    batches
        .iter()
        .find(|b| b.num_rows() > 0)
        .and_then(|b| b.column(0).as_any().downcast_ref::<Int64Array>())
        .expect("a count")
        .value(0)
}

/// Rows both tables keep: `v` is the same in both for a `k`, so those whose
/// `v` is a multiple of both.
fn expected() -> i64 {
    (0..ROWS)
        .filter(|v| v % A_EVERY == 0 && v % B_EVERY == 0)
        .count() as i64
}

#[test]
fn a_join_whose_columns_fit_the_cache_only_apart_keeps_one_side() {
    let config = TempDir::new().expect("tempdir");
    std::fs::create_dir_all(config.path().join("infino")).expect("config dir");
    std::fs::write(
        config.path().join("infino/config.yaml"),
        format!("memory:\n  decoded_column_cache_bytes: {KEPT_BYTES}\n"),
    )
    .expect("config file");
    // SAFETY: this is the only test in the binary and nothing else has
    // started yet, so no other thread reads the environment.
    unsafe { std::env::set_var("XDG_CONFIG_HOME", config.path()) };
    assert_eq!(
        infino::config::global().memory.decoded_column_cache_bytes,
        Some(KEPT_BYTES)
    );

    let root = TempDir::new().expect("tempdir");
    let conn = connect(format!("file://{}", root.path().display())).expect("connect");
    table(&conn, "a");
    table(&conn, "b");

    // Read alone, after a first read, each table reads through the cache.
    for name in ["a", "b"] {
        let sql = format!("SELECT k, v FROM {name} WHERE v % {ALONE_EVERY} = 0");
        conn.query_sql(&sql).expect("first read");
        let alone = plan(&conn, &sql);
        assert_eq!(alone.matches(CACHED_SCAN).count(), 1, "{name}: {alone}");
    }

    // Together they don't fit: one side reads through the Parquet scan, on
    // every run, and the answer is the same on each.
    for run in ["first", "second", "third"] {
        assert_eq!(count(&conn), expected(), "{run} run");
        let joined = plan(&conn, &join());
        assert_eq!(joined.matches(CACHED_SCAN).count(), 1, "{run}: {joined}");
        assert_eq!(joined.matches(PARQUET_SCAN).count(), 1, "{run}: {joined}");
    }
}
