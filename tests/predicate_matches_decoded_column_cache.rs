// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors
//! A `WHERE` repeated over kept decoded columns takes the rows it matched
//! from the earlier statement and answers the same: on the run that checks
//! it and keeps its matches, on the runs that use them, after a delete, and
//! beside a `WHERE` that differs only in a literal, which keeps its own. A
//! `WHERE` that fails on a deleted row, which no statement reads, still
//! answers. Its own binary, because the host configuration (and with it the
//! process's decoded-column cache) is read once per process.
#![deny(clippy::unwrap_used)]

use std::sync::Arc;

use datafusion::prelude::{col, lit};
use infino::{
    Connection, IndexSpec,
    arrow_array::{Array, Int64Array, RecordBatch, StringArray},
    arrow_schema::{DataType, Field, Schema},
    connect,
};
use tempfile::TempDir;

/// Bytes of decoded columns the process keeps: far more than the table
/// holds.
const KEPT_BYTES: u64 = 64 * 1024 * 1024;

/// Superfiles, one append each: more row groups than a statement has
/// partitions, so the scan checks the `WHERE` itself.
const FILES: i64 = 64;

/// Rows in each superfile.
const ROWS: i64 = 500;

/// Every row whose `id` is a multiple of this holds `google` in its `url`,
/// in the superfiles [`GOOGLE_FILES_EVERY`] picks.
const GOOGLE_EVERY: i64 = 7;

/// The superfiles whose number is a multiple of this hold `google` rows; the
/// others hold none, so the rows the `WHERE` matched there are none at all.
const GOOGLE_FILES_EVERY: i64 = 3;

/// Every row whose `id` is a multiple of this holds `yahoo` in its `url`.
const YAHOO_EVERY: i64 = 11;

/// `n` cycles through this many values, `0` among them.
const N_VALUES: i64 = 5;

/// Rows deleted: those whose `id` leaves [`DELETED_REMAINDER`] divided by
/// this.
const DELETED_EVERY: i64 = 13;

/// See [`DELETED_EVERY`].
const DELETED_REMAINDER: i64 = 4;

/// The numerator of the `WHERE` that divides by `n`.
const NUMERATOR: i64 = 100;

/// How an analyzed plan counts the row groups whose matches were kept.
const MATCHED_BEFORE: &str = "row_groups_matched_before=";

/// Row `id`'s `url` and `n`.
fn row(id: i64) -> (String, i64) {
    let file = id / ROWS;
    let google = file % GOOGLE_FILES_EVERY == 0 && id % GOOGLE_EVERY == 0;
    let url = match (google, id % YAHOO_EVERY == 0) {
        (true, _) => format!("https://www.google.com/{id}"),
        (false, true) => format!("https://yahoo.com/{id}"),
        (false, false) => format!("https://example.org/{id}"),
    };
    (url, id % N_VALUES)
}

/// Whether row `id` is deleted, once the delete ran.
fn deleted(id: i64) -> bool {
    id % DELETED_EVERY == DELETED_REMAINDER
}

/// The ids of the live rows whose `url` holds `word` and whose `n` isn't 0.
fn expected(word: &str, after_delete: bool) -> Vec<i64> {
    (0..FILES * ROWS)
        .filter(|&id| !(after_delete && deleted(id)))
        .filter(|&id| {
            let (url, n) = row(id);
            url.contains(word) && n != 0
        })
        .collect()
}

/// The statement: the ids of the rows whose `url` holds `word` and whose `n`
/// isn't 0, in order.
fn select(word: &str) -> String {
    format!("SELECT id FROM t WHERE url LIKE '%{word}%' AND n <> 0 ORDER BY id")
}

/// The `id` column across `batches`, in order.
fn ids(batches: &[RecordBatch]) -> Vec<i64> {
    batches
        .iter()
        .flat_map(|b| {
            let ids = b
                .column_by_name("id")
                .and_then(|c| c.as_any().downcast_ref::<Int64Array>())
                .expect("id")
                .clone();
            (0..ids.len()).map(move |i| ids.value(i))
        })
        .collect()
}

/// The plan `EXPLAIN ANALYZE` gives for `sql`, its lines joined.
fn analyzed(conn: &Connection, sql: &str) -> String {
    conn.query_sql(&format!("EXPLAIN ANALYZE {sql}"))
        .unwrap_or_else(|e| panic!("EXPLAIN ANALYZE {sql}: {e}"))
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

/// The row groups an analyzed plan's scan counts as matched before.
fn matched_before(plan: &str) -> usize {
    let at = plan
        .find(MATCHED_BEFORE)
        .unwrap_or_else(|| panic!("the scan counts {MATCHED_BEFORE}: {plan}"))
        + MATCHED_BEFORE.len();
    let count = &plan[at..];
    let end = count
        .find(|c: char| !c.is_ascii_digit())
        .unwrap_or(count.len());
    count[..end].parse().expect("a row group count")
}

/// `sql`'s ids, checked against `want` under `label`.
fn check(conn: &Connection, sql: &str, want: &[i64], label: &str) {
    let got = ids(&conn
        .query_sql(sql)
        .unwrap_or_else(|e| panic!("{label}: {e}")));
    assert_eq!(got, want, "{label}");
}

#[test]
fn a_repeated_where_answers_from_the_rows_it_matched_before() {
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
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("url", DataType::Utf8, false),
        Field::new("n", DataType::Int64, false),
    ]));
    let t = conn
        .create_table("t", Arc::clone(&schema), IndexSpec::new())
        .expect("create t");
    for file in 0..FILES {
        let ids: Vec<i64> = (file * ROWS..(file + 1) * ROWS).collect();
        let (urls, ns): (Vec<String>, Vec<i64>) = ids.iter().map(|&id| row(id)).unzip();
        t.append(
            &RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(Int64Array::from(ids)),
                    Arc::new(StringArray::from(urls)),
                    Arc::new(Int64Array::from(ns)),
                ],
            )
            .expect("batch"),
            None,
        )
        .expect("append");
    }

    // The first read goes through the Parquet scan, the second decodes and
    // keeps the columns and checks the `WHERE` on every row, keeping what it
    // matched; the runs after it take the matches.
    let google = select("google");
    for run in ["Parquet scan", "keeping the matches", "from the matches"] {
        check(&conn, &google, &expected("google", false), run);
    }
    let plan = analyzed(&conn, &google);
    assert_eq!(matched_before(&plan), FILES as usize, "{plan}");

    // Deleted rows leave the answer, and the matches still serve.
    t.delete((col("id") % lit(DELETED_EVERY)).eq(lit(DELETED_REMAINDER)))
        .expect("delete");
    check(
        &conn,
        &google,
        &expected("google", true),
        "after the delete",
    );
    let plan = analyzed(&conn, &google);
    assert_eq!(matched_before(&plan), FILES as usize, "{plan}");

    // Another literal keeps its own matches: none of its row groups were
    // matched before its first run.
    let yahoo = select("yahoo");
    let plan = analyzed(&conn, &yahoo);
    assert_eq!(matched_before(&plan), 0, "{plan}");
    check(&conn, &yahoo, &expected("yahoo", true), "another literal");
    check(
        &conn,
        &google,
        &expected("google", true),
        "the first literal again",
    );

    // `NUMERATOR / n` fails where `n` is 0. Delete every such row: no
    // statement reads them, so the `WHERE` answers, though checked on every
    // row, deleted ones included, it would fail.
    t.delete(col("n").eq(lit(0i64))).expect("delete the zeros");
    let divides = format!("SELECT id FROM t WHERE {NUMERATOR} / n > 30 ORDER BY id");
    let want: Vec<i64> = (0..FILES * ROWS)
        .filter(|&id| !deleted(id))
        .filter(|&id| {
            let (_, n) = row(id);
            n != 0 && NUMERATOR / n > 30
        })
        .collect();
    for run in ["Parquet scan", "checking the rows", "again"] {
        check(&conn, &divides, &want, run);
    }
}
