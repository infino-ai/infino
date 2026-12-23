// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors
//! A scan whose columns don't fit the decoded-column cache still keeps the
//! rows its `WHERE` matched: the statement after the first decodes each row
//! group as the Parquet scan would and keeps only the matches, and the ones
//! after it skip the row groups no row of which matched and read just the
//! matching rows of the others from their pages, decoding no row group whole.
//! The answer is the same on every run and after a delete. A statement with
//! no `WHERE` whose matches can be kept reads through the Parquet scan. Its
//! own binary, because the host configuration (and with it the process's
//! decoded-column cache) is read once per process.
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

/// Bytes of decoded columns the process keeps: far less than the table's
/// columns take, so no scan of them keeps its columns.
const KEPT_BYTES: u64 = 256 * 1024;

/// Superfiles, one append each: more row groups than a statement has
/// partitions, so the scan checks the `WHERE` itself.
const FILES: i64 = 64;

/// Rows in each superfile.
const ROWS: i64 = 500;

/// In the superfiles whose number is a multiple of this, the rows whose
/// `id` is a multiple of [`GOOGLE_EVERY`] hold `google` in their `url`; the
/// other superfiles hold none.
const GOOGLE_FILES_EVERY: i64 = 4;

/// See [`GOOGLE_FILES_EVERY`].
const GOOGLE_EVERY: i64 = 9;

/// Rows deleted: those whose `id` leaves [`DELETED_REMAINDER`] divided by
/// this.
const DELETED_EVERY: i64 = 5;

/// See [`DELETED_EVERY`].
const DELETED_REMAINDER: i64 = 0;

/// The statement.
const SELECT: &str = "SELECT id FROM t WHERE url LIKE '%google%' ORDER BY id";

/// A statement whose `WHERE` matches differently on every run, so it keeps
/// no matches.
const VOLATILE: &str = "SELECT count(*) AS n FROM t WHERE random() < 2.0 AND url <> ''";

/// How an analyzed plan names the counts the scan of kept columns prints.
const MATCHED_BEFORE: &str = "row_groups_matched_before=";
const DECODED: &str = "row_groups_decoded=";
const READ_IN_PART: &str = "row_groups_read_in_part=";

/// Row `id`'s `url`.
fn url(id: i64) -> String {
    let file = id / ROWS;
    let google = file % GOOGLE_FILES_EVERY == 0 && id % GOOGLE_EVERY == 0;
    match google {
        true => format!("https://www.google.com/search?q={id}&padding=xxxxxxxxxxxxxxxx"),
        false => format!("https://example.org/page/{id}?padding=xxxxxxxxxxxxxxxxxxxxxxxx"),
    }
}

/// The ids the statement returns, deleted rows left out once deleted.
fn expected(after_delete: bool) -> Vec<i64> {
    (0..FILES * ROWS)
        .filter(|&id| !(after_delete && id % DELETED_EVERY == DELETED_REMAINDER))
        .filter(|&id| url(id).contains("google"))
        .collect()
}

/// The `id` column across `batches`, in order.
fn ids(batches: &[RecordBatch]) -> Vec<i64> {
    batches
        .iter()
        .flat_map(|b| {
            let ids = b
                .column(0)
                .as_any()
                .downcast_ref::<Int64Array>()
                .expect("id")
                .clone();
            (0..ids.len()).map(move |i| ids.value(i))
        })
        .collect()
}

/// The plan `explain` gives for `sql`, its lines joined.
fn plan(conn: &Connection, explain: &str, sql: &str) -> String {
    conn.query_sql(&format!("{explain} {sql}"))
        .unwrap_or_else(|e| panic!("{explain} {sql}: {e}"))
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

/// The count an analyzed plan's scan prints after `metric`.
fn count(plan: &str, metric: &str) -> usize {
    let at = plan
        .find(metric)
        .unwrap_or_else(|| panic!("the scan counts {metric}: {plan}"))
        + metric.len();
    let rest = &plan[at..];
    let end = rest
        .find(|c: char| !c.is_ascii_digit())
        .unwrap_or(rest.len());
    rest[..end].parse().expect("a count")
}

#[test]
fn a_scan_too_large_to_keep_keeps_what_its_where_matched() {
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
    ]));
    let t = conn
        .create_table("t", Arc::clone(&schema), IndexSpec::new())
        .expect("create t");
    for file in 0..FILES {
        let ids: Vec<i64> = (file * ROWS..(file + 1) * ROWS).collect();
        let urls: Vec<String> = ids.iter().map(|&id| url(id)).collect();
        t.append(
            &RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(Int64Array::from(ids)),
                    Arc::new(StringArray::from(urls)),
                ],
            )
            .expect("batch"),
            None,
        )
        .expect("append");
    }

    for run in ["Parquet scan", "keeping the matches", "from the matches"] {
        let got = ids(&conn
            .query_sql(SELECT)
            .unwrap_or_else(|e| panic!("{run}: {e}")));
        assert_eq!(got, expected(false), "{run}");
    }
    // Every row group's matches are kept; the row groups with none are not
    // read, and the others are read in part, none decoded whole.
    let analyzed = plan(&conn, "EXPLAIN ANALYZE", SELECT);
    assert_eq!(
        count(&analyzed, MATCHED_BEFORE),
        FILES as usize,
        "{analyzed}"
    );
    assert_eq!(count(&analyzed, DECODED), 0, "{analyzed}");
    let holding = (0..FILES).filter(|f| f % GOOGLE_FILES_EVERY == 0).count();
    assert_eq!(count(&analyzed, READ_IN_PART), holding, "{analyzed}");

    t.delete((col("id") % lit(DELETED_EVERY)).eq(lit(DELETED_REMAINDER)))
        .expect("delete");
    for run in ["after the delete", "again"] {
        let got = ids(&conn
            .query_sql(SELECT)
            .unwrap_or_else(|e| panic!("{run}: {e}")));
        assert_eq!(got, expected(true), "{run}");
    }

    // A `WHERE` whose matches can't be kept reads through the Parquet scan.
    conn.query_sql(VOLATILE).expect("first read");
    let volatile = plan(&conn, "EXPLAIN", VOLATILE);
    assert!(!volatile.contains("CachedScanExec"), "{volatile}");
    assert!(volatile.contains("DataSourceExec"), "{volatile}");
}
