// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! JSON accessors over text columns that hold a JSON document.
//!
//! The fixture is shaped like a log table: a body, and a `resource` column
//! whose JSON keys vary by row and themselves contain dots. The same document
//! is stored under each string type a table can declare, and once more in a
//! full-text indexed column, so every accessor is checked against all of
//! them. The indexed copy pins that a predicate on a JSON key is evaluated
//! against each row's document and never answered from the column's index.

use std::sync::Arc;

use arrow::util::display::{ArrayFormatter, FormatOptions};
use infino::{
    Connection, IndexSpec,
    arrow_array::{
        Array, ArrayRef, Int64Array, LargeStringArray, RecordBatch, StringArray, StringViewArray,
    },
    arrow_schema::{DataType, Field, Schema},
    connect,
};
use tempfile::TempDir;

/// The table name every test in this file creates.
const TABLE: &str = "logs";

/// The JSON documents, one per row. The last row is not JSON at all, and the
/// third lacks the image key the others carry.
const RESOURCES: [Option<&str>; 5] = [
    Some(
        r#"{"app":"open-webui","container.image.name":"ghcr.io/open-webui/open-webui","k8s.container.restart_count":"0","limits":{"cpu":2,"burst":true}}"#,
    ),
    Some(
        r#"{"app":"beeper","container.image.name":"ghcr.io/beeper/bridge-manager","k8s.container.restart_count":"3","limits":{"cpu":4,"burst":false},"network":"[{\"name\":\"cbr0\",\"ips\":[\"10.244.0.177\"]}]"}"#,
    ),
    Some(r#"{"app":"beeper","limits":{"cpu":1}}"#),
    None,
    Some("not json"),
];

/// Rows whose image name ends in `open-webui`.
const OPEN_WEBUI_ROWS: i64 = 1;

/// Rows that carry an image name at all.
const ROWS_WITH_IMAGE: i64 = 2;

/// Rows whose `app` is `beeper`.
const BEEPER_ROWS: i64 = 2;

/// Sum of `limits.cpu` across the rows that carry it.
const TOTAL_CPU: i64 = 7;

/// The string columns holding the same documents: one per string type, and
/// one that is full-text indexed.
const JSON_COLUMNS: [&str; 4] = [
    "resource_large",
    "resource_utf8",
    "resource_view",
    "resource_indexed",
];

/// Functions of the extension that a session does not offer.
const UNREGISTERED: [&str; 2] = ["json_get", "json_as_text"];

/// Create the table and append the fixture rows.
fn seeded_table(dir: &TempDir) -> Connection {
    let db = connect(dir.path().to_str().expect("utf-8 path")).expect("connect");
    let schema = Arc::new(Schema::new(vec![
        Field::new("body", DataType::LargeUtf8, false),
        Field::new("resource_large", DataType::LargeUtf8, true),
        Field::new("resource_utf8", DataType::Utf8, true),
        Field::new("resource_view", DataType::Utf8View, true),
        Field::new("resource_indexed", DataType::LargeUtf8, true),
    ]));
    let bodies: Vec<String> = (0..RESOURCES.len()).map(|i| format!("line {i}")).collect();
    let columns: Vec<ArrayRef> = vec![
        Arc::new(LargeStringArray::from_iter_values(bodies)),
        Arc::new(LargeStringArray::from_iter(RESOURCES)),
        Arc::new(StringArray::from_iter(RESOURCES)),
        Arc::new(StringViewArray::from_iter(RESOURCES)),
        Arc::new(LargeStringArray::from_iter(RESOURCES)),
    ];
    let batch = RecordBatch::try_new(schema.clone(), columns).expect("batch");
    let logs = db
        .create_table(
            TABLE,
            schema,
            IndexSpec::new().fts("body").fts("resource_indexed"),
        )
        .expect("create_table");
    logs.append(&batch, None).expect("append");
    db
}

/// The single integer in a one-row, one-column result.
fn only_i64(db: &Connection, sql: &str) -> i64 {
    let batches = db.query_sql(sql).unwrap_or_else(|e| panic!("{sql}: {e}"));
    batches
        .iter()
        .filter(|b| b.num_rows() > 0)
        .map(|b| {
            b.column(0)
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap_or_else(|| panic!("{sql}: column is {}", b.column(0).data_type()))
                .value(0)
        })
        .next()
        .unwrap_or_else(|| panic!("{sql}: no rows"))
}

/// Every value of the first column, rendered as text, in row order.
fn first_column(db: &Connection, sql: &str) -> Vec<String> {
    let batches = db.query_sql(sql).unwrap_or_else(|e| panic!("{sql}: {e}"));
    let options = FormatOptions::default().with_null("NULL");
    batches
        .iter()
        .flat_map(|b| {
            let column = b.column(0);
            let formatter = ArrayFormatter::try_new(column, &options).expect("formatter");
            (0..column.len())
                .map(|i| formatter.value(i).to_string())
                .collect::<Vec<_>>()
        })
        .collect()
}

#[test]
fn a_key_filters_rows_on_every_string_type() {
    let dir = TempDir::new().expect("tempdir");
    let db = seeded_table(&dir);
    for column in JSON_COLUMNS {
        let rows = only_i64(
            &db,
            &format!(
                "SELECT count(*) FROM {TABLE} \
                 WHERE json_get_str({column}, 'container.image.name') LIKE '%open-webui'"
            ),
        );
        assert_eq!(rows, OPEN_WEBUI_ROWS, "{column}");
    }
}

#[test]
fn a_key_groups_rows_on_every_string_type() {
    let dir = TempDir::new().expect("tempdir");
    let db = seeded_table(&dir);
    for column in JSON_COLUMNS {
        let groups = first_column(
            &db,
            &format!(
                "SELECT concat(app, '=', n) FROM (\
                   SELECT json_get_str({column}, 'app') AS app, count(*) AS n FROM {TABLE} \
                   WHERE json_get_str({column}, 'app') IS NOT NULL \
                   GROUP BY json_get_str({column}, 'app')\
                 ) ORDER BY app"
            ),
        );
        assert_eq!(
            groups,
            vec![format!("beeper={BEEPER_ROWS}"), "open-webui=1".to_string()],
            "{column}"
        );
    }
}

#[test]
fn a_missing_key_a_null_and_a_non_json_value_read_as_null() {
    let dir = TempDir::new().expect("tempdir");
    let db = seeded_table(&dir);
    for column in JSON_COLUMNS {
        let rows = only_i64(
            &db,
            &format!(
                "SELECT count(*) FROM {TABLE} \
                 WHERE json_get_str({column}, 'container.image.name') IS NOT NULL"
            ),
        );
        assert_eq!(rows, ROWS_WITH_IMAGE, "{column}");
    }
}

#[test]
fn a_nested_path_reads_a_typed_value() {
    let dir = TempDir::new().expect("tempdir");
    let db = seeded_table(&dir);
    for column in JSON_COLUMNS {
        let total = only_i64(
            &db,
            &format!("SELECT sum(json_get_int({column}, 'limits', 'cpu')) FROM {TABLE}"),
        );
        assert_eq!(total, TOTAL_CPU, "{column}");
    }
}

#[test]
fn a_key_equality_counts_rows_and_a_nested_object_reads_as_json() {
    let dir = TempDir::new().expect("tempdir");
    let db = seeded_table(&dir);
    for column in JSON_COLUMNS {
        let rows = only_i64(
            &db,
            &format!("SELECT count(*) FROM {TABLE} WHERE json_get_str({column}, 'app') = 'beeper'"),
        );
        assert_eq!(rows, BEEPER_ROWS, "{column}");
        let total = only_i64(
            &db,
            &format!(
                "SELECT sum(json_get_int(json_get_json({column}, 'limits'), 'cpu')) FROM {TABLE}"
            ),
        );
        assert_eq!(total, TOTAL_CPU, "{column}");
    }
}

#[test]
fn only_the_listed_functions_and_no_operators_are_offered() {
    let dir = TempDir::new().expect("tempdir");
    let db = seeded_table(&dir);
    for function in UNREGISTERED {
        let refused = db.query_sql(&format!(
            "SELECT {function}(resource_large, 'app') FROM {TABLE}"
        ));
        assert!(refused.is_err(), "{function} is not part of the surface");
    }
    let refused = db.query_sql(&format!(
        "SELECT count(*) FROM {TABLE} WHERE (resource_large->>'app') = 'beeper'"
    ));
    assert!(refused.is_err(), "the ->> operator is not offered");
}

#[test]
fn json_held_as_a_string_inside_json_reads_through_a_second_call() {
    let dir = TempDir::new().expect("tempdir");
    let db = seeded_table(&dir);
    for column in JSON_COLUMNS {
        let names = first_column(
            &db,
            &format!(
                "SELECT json_get_str(json_get_str({column}, 'network'), 0, 'name') FROM {TABLE} \
                 WHERE json_contains({column}, 'network')"
            ),
        );
        assert_eq!(names, vec!["cbr0".to_string()], "{column}");
    }
}

/// Documents with negative numbers, as values and as a numeric string.
const SIGNED: [Option<&str>; 4] = [
    Some(r#"{"delta":-3,"ratio":-0.5}"#),
    Some(r#"{"delta":5,"ratio":1.5}"#),
    Some(r#"{"delta":-2,"ratio":-2.25}"#),
    Some(r#"{"delta":"-4"}"#),
];

/// A table named `signed` holding [`SIGNED`] under every string type.
fn signed_table(dir: &TempDir) -> Connection {
    let db = connect(dir.path().to_str().expect("utf-8 path")).expect("connect");
    let schema = Arc::new(Schema::new(vec![
        Field::new("resource_large", DataType::LargeUtf8, true),
        Field::new("resource_utf8", DataType::Utf8, true),
        Field::new("resource_view", DataType::Utf8View, true),
        Field::new("resource_indexed", DataType::LargeUtf8, true),
    ]));
    let columns: Vec<ArrayRef> = vec![
        Arc::new(LargeStringArray::from_iter(SIGNED)),
        Arc::new(StringArray::from_iter(SIGNED)),
        Arc::new(StringViewArray::from_iter(SIGNED)),
        Arc::new(LargeStringArray::from_iter(SIGNED)),
    ];
    let batch = RecordBatch::try_new(schema.clone(), columns).expect("batch");
    let signed = db
        .create_table("signed", schema, IndexSpec::new().fts("resource_indexed"))
        .expect("create_table");
    signed.append(&batch, None).expect("append");
    db
}

#[test]
fn a_negative_number_filters_and_aggregates_on_every_string_type() {
    let dir = TempDir::new().expect("tempdir");
    let db = signed_table(&dir);
    for column in JSON_COLUMNS {
        let below_zero = only_i64(
            &db,
            &format!("SELECT count(*) FROM signed WHERE json_get_int({column}, 'delta') < 0"),
        );
        assert_eq!(below_zero, 3, "{column}");
        let total = only_i64(
            &db,
            &format!("SELECT sum(json_get_int({column}, 'delta')) FROM signed"),
        );
        assert_eq!(total, -4, "{column}");
        let lowest = only_i64(
            &db,
            &format!(
                "SELECT CAST(min(json_get_float({column}, 'ratio')) * 100 AS BIGINT) FROM signed"
            ),
        );
        assert_eq!(lowest, -225, "{column}");
    }
}
