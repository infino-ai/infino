// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors
//! A scan whose columns don't fit the decoded-column cache still keeps the
//! rows its `WHERE` matched: the statement after the first decodes each row
//! group as the Parquet scan would and keeps only the matches, and the ones
//! after it skip the row groups no row of which matched and read just the
//! matching rows of the others from their pages, decoding no row group whole.
//! The answer is the same on every run and after a delete, and for a
//! statement whose `WHERE` keeps no matches, which such a scan reads whole on
//! every run. Its own binary, because the host configuration (and with it the process's
//! decoded-column cache) is read once per process.
#![deny(clippy::unwrap_used)]

use std::sync::Arc;

use datafusion::prelude::{col, lit};
use infino::{
    IndexSpec,
    arrow_array::{Array, Int64Array, RecordBatch, StringArray},
    arrow_schema::{DataType, Field, Schema},
    connect,
    test_helpers::plans::{
        count_of, decoded_columns_config, explain_text, int64_column, plan_count,
    },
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

/// Ids whose page is searched for once each, over columns read before.
const LOOKUPS: [i64; 3] = [7, 12_346, 31_999];

/// The statement.
const SELECT: &str = "SELECT id FROM t WHERE url LIKE '%google%' ORDER BY id";

/// A count of the rows the statement returns, which reads no column but
/// the one its `WHERE` does.
const COUNT: &str = "SELECT count(*) AS n FROM t WHERE url LIKE '%google%'";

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

#[test]
fn a_scan_too_large_to_keep_keeps_what_its_where_matched() {
    let config = decoded_columns_config(KEPT_BYTES);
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

    // The first statement over the columns plans the Parquet scan, and a
    // plan that doesn't run takes nothing as read: the next plans it too.
    for _ in 0..2 {
        let first = explain_text(&conn, "EXPLAIN", SELECT);
        assert!(
            first.contains("DataSourceExec") && !first.contains("CachedScanExec"),
            "{first}"
        );
    }
    for run in ["Parquet scan", "keeping the matches", "from the matches"] {
        let got = int64_column(
            &conn
                .query_sql(SELECT)
                .unwrap_or_else(|e| panic!("{run}: {e}")),
            "id",
        );
        assert_eq!(got, expected(false), "{run}");
    }
    // Every row group's matches are kept; the row groups with none are not
    // read, and the others are read in part, none decoded whole.
    let analyzed = explain_text(&conn, "EXPLAIN ANALYZE", SELECT);
    assert_eq!(
        plan_count(&analyzed, MATCHED_BEFORE),
        FILES as usize,
        "{analyzed}"
    );
    assert_eq!(plan_count(&analyzed, DECODED), 0, "{analyzed}");
    let holding = (0..FILES).filter(|f| f % GOOGLE_FILES_EVERY == 0).count();
    assert_eq!(plan_count(&analyzed, READ_IN_PART), holding, "{analyzed}");

    // A count under the `WHERE`: the scan answers the `WHERE` whole, with no
    // filter above it, and once the matches are kept reads no `url` at all,
    // decoding and reading in part no row group.
    let want = expected(false).len() as i64;
    for run in ["Parquet scan", "keeping the matches", "from the matches"] {
        assert_eq!(count_of(&conn, COUNT), want, "{run}");
    }
    let analyzed = explain_text(&conn, "EXPLAIN ANALYZE", COUNT);
    assert!(!analyzed.contains("FilterExec"), "{analyzed}");
    assert_eq!(plan_count(&analyzed, DECODED), 0, "{analyzed}");
    assert_eq!(plan_count(&analyzed, READ_IN_PART), 0, "{analyzed}");

    t.delete((col("id") % lit(DELETED_EVERY)).eq(lit(DELETED_REMAINDER)))
        .expect("delete");
    for run in ["after the delete", "again"] {
        let got = int64_column(
            &conn
                .query_sql(SELECT)
                .unwrap_or_else(|e| panic!("{run}: {e}")),
            "id",
        );
        assert_eq!(got, expected(true), "{run}");
    }

    // A `WHERE` whose matches can't be kept answers the same on every run.
    let live = (0..FILES * ROWS)
        .filter(|&id| id % DELETED_EVERY != DELETED_REMAINDER)
        .count() as i64;
    for run in ["Parquet scan", "read whole", "again"] {
        let got = conn
            .query_sql(VOLATILE)
            .unwrap_or_else(|e| panic!("{run}: {e}"));
        let n = got
            .iter()
            .find(|b| b.num_rows() > 0)
            .and_then(|b| b.column(0).as_any().downcast_ref::<Int64Array>())
            .expect("a count")
            .value(0);
        assert_eq!(n, live, "{run}");
    }

    // A search for a new value each time, over columns read before and too
    // large to keep: a `WHERE` no scan checked before stays on the Parquet
    // scan, which prunes by its bloom filters and pages, where the scan of
    // kept matches would read every row group whole to learn matches no
    // later statement asks for.
    for id in LOOKUPS {
        let sql = format!("SELECT id FROM t WHERE url LIKE '%/page/{id}?%'");
        let analyzed = explain_text(&conn, "EXPLAIN ANALYZE", &sql);
        assert!(
            analyzed.contains("DataSourceExec") && !analyzed.contains("CachedScanExec"),
            "{sql}: {analyzed}"
        );
    }
}
