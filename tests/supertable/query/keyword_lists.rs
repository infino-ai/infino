// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! A `keyword` index over a list of strings: each of a row's values is one
//! term of its row, so a membership test is answered from the postings and
//! skips the superfiles that hold none of its values.

use std::sync::Arc;

use arrow_array::{
    Array, ArrayRef, LargeStringArray, RecordBatch,
    builder::{ListBuilder, StringBuilder},
};
use arrow_schema::{DataType, Field, Schema};
use infino::{
    Connection, FtsField, IndexSpec, connect,
    runtime_metrics::op_stats::{OpStats, with_op_stats},
};
use tempfile::TempDir;

/// Rows per append; each append is one superfile.
const APPENDS: usize = 4;

fn tags_type() -> DataType {
    DataType::List(Arc::new(Field::new("item", DataType::Utf8, true)))
}

/// A table of `k` and its `tags`, one superfile per append. Append `i`
/// holds `shared` on every row and `only{i}` on its first row; the first
/// append's first row also holds an empty string. One row of each append
/// has a null list, one an empty list, one a null value.
fn tagged() -> (TempDir, Connection) {
    let dir = TempDir::new().expect("tempdir");
    let db = connect(dir.path().to_str().expect("utf-8")).expect("connect");
    let schema = Arc::new(Schema::new(vec![
        Field::new("k", DataType::LargeUtf8, false),
        Field::new("tags", tags_type(), true),
    ]));
    let table = db
        .create_table(
            "t",
            schema.clone(),
            IndexSpec::new().fts(FtsField::new("tags").analyzer("keyword")),
        )
        .expect("create");
    for i in 0..APPENDS {
        let mut tags = ListBuilder::new(StringBuilder::new());
        // A row with its own tag, the shared one and a value with a space.
        tags.values().append_value(format!("only{i}"));
        tags.values().append_value("shared");
        tags.values().append_value("two words");
        if i == 0 {
            tags.values().append_value("");
        }
        tags.append(true);
        // A row with the shared tag and a null value.
        tags.values().append_value("shared");
        tags.values().append_null();
        tags.append(true);
        // An empty list and a null list.
        tags.append(true);
        tags.append(false);
        let tags = tags.finish();
        let keys: Vec<String> = (0..tags.len()).map(|r| format!("a{i}r{r}")).collect();
        let keys = LargeStringArray::from(keys.iter().map(String::as_str).collect::<Vec<_>>());
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(keys) as ArrayRef, Arc::new(tags) as ArrayRef],
        )
        .expect("batch");
        table.append(&batch, None).expect("append");
    }
    (dir, db)
}

fn keys(db: &Connection, sql: &str) -> Vec<String> {
    let batches = db.query_sql(sql).unwrap_or_else(|e| panic!("{sql}: {e}"));
    let mut out = Vec::new();
    for batch in &batches {
        let column = arrow::compute::cast(batch.column(0), &DataType::LargeUtf8).expect("cast");
        let column = column
            .as_any()
            .downcast_ref::<LargeStringArray>()
            .expect("strings");
        out.extend((0..column.len()).map(|r| column.value(r).to_owned()));
    }
    out.sort();
    out
}

/// The rows whose list holds `value`, found by unnesting every list: what
/// the index must answer.
fn unnested(db: &Connection, value: &str) -> Vec<String> {
    keys(
        db,
        &format!("SELECT DISTINCT k FROM (SELECT k, unnest(tags) AS v FROM t) WHERE v = '{value}'"),
    )
}

#[test]
fn a_membership_test_answers_from_the_postings_as_unnesting_does() {
    let (_dir, db) = tagged();
    for value in ["shared", "only2", "two words", "absent", ""] {
        let expected = unnested(&db, value);
        let sql = format!("SELECT k FROM t WHERE array_has(tags, '{value}')");
        assert_eq!(keys(&db, &sql), expected, "{sql}");
    }
    assert_eq!(
        keys(&db, "SELECT k FROM t WHERE array_has(tags, '')"),
        vec!["a0r0"]
    );
    assert_eq!(
        keys(&db, "SELECT k FROM t WHERE array_has(tags, 'only1')"),
        vec!["a1r0"]
    );
    assert_eq!(unnested(&db, "shared").len(), 2 * APPENDS);

    let any = "SELECT k FROM t WHERE array_has_any(tags, make_array('only0', 'only3', 'absent'))";
    assert_eq!(keys(&db, any), vec!["a0r0", "a3r0"]);

    // Beside another condition, and under OR with one on another column.
    assert_eq!(
        keys(
            &db,
            "SELECT k FROM t WHERE array_has(tags, 'shared') AND k LIKE 'a2%'"
        ),
        vec!["a2r0", "a2r1"]
    );
    assert_eq!(
        keys(
            &db,
            "SELECT k FROM t WHERE array_has(tags, 'only1') OR k = 'a3r3'"
        ),
        vec!["a1r0", "a3r3"]
    );
    // A negation is checked row by row and still answers as SQL does.
    assert_eq!(
        keys(&db, "SELECT k FROM t WHERE NOT array_has(tags, 'shared')"),
        keys(
            &db,
            "SELECT k FROM t WHERE tags IS NOT NULL AND k NOT IN \
             (SELECT k FROM (SELECT k, unnest(tags) AS v FROM t) WHERE v = 'shared')"
        )
    );
}

#[test]
fn a_membership_test_needs_no_row_check() {
    let (_dir, db) = tagged();
    let batches = db
        .query_sql("EXPLAIN SELECT k FROM t WHERE array_has(tags, 'only1')")
        .expect("explain");
    let plan = arrow::util::pretty::pretty_format_batches(&batches)
        .expect("format")
        .to_string();
    assert!(
        !plan.contains("FilterExec"),
        "the postings answer the test exactly:\n{plan}"
    );
}

#[test]
fn a_membership_test_opens_only_the_superfiles_holding_a_value() {
    let (_dir, db) = tagged();
    let counted = |sql: &str| -> (Vec<String>, OpStats) { with_op_stats(|| keys(&db, sql)) };

    let (rows, stats) = counted("SELECT k FROM t WHERE array_has(tags, 'only2')");
    assert_eq!(rows, vec!["a2r0"]);
    assert_eq!(stats.superfiles_considered, APPENDS as u64, "{stats:?}");
    assert_eq!(stats.presence_pruning_survived, 1, "{stats:?}");

    let (rows, stats) = counted("SELECT k FROM t WHERE array_has(tags, 'absent')");
    assert!(rows.is_empty());
    assert_eq!(stats.presence_pruning_survived, 0, "{stats:?}");

    let (_, stats) =
        counted("SELECT k FROM t WHERE array_has_any(tags, make_array('only0', 'only3'))");
    assert_eq!(stats.presence_pruning_survived, 2, "{stats:?}");
}

#[test]
fn a_list_index_takes_only_the_keyword_analyzer_stored_without_positions() {
    let dir = TempDir::new().expect("tempdir");
    let db = connect(dir.path().to_str().expect("utf-8")).expect("connect");
    let schema = Arc::new(Schema::new(vec![Field::new("tags", tags_type(), true)]));
    for (name, field) in [
        ("standard", FtsField::new("tags")),
        (
            "positions",
            FtsField::new("tags").analyzer("keyword").positions(true),
        ),
        (
            "unstored",
            FtsField::new("tags").analyzer("keyword").stored(false),
        ),
    ] {
        assert!(
            db.create_table(name, schema.clone(), IndexSpec::new().fts(field))
                .is_err(),
            "{name}: refused"
        );
    }
}
