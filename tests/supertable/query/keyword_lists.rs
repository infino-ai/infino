// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! A `keyword` index over a list of strings: each of a row's values is one
//! term of its row, so a membership test is answered from the postings and
//! skips the superfiles that hold none of its values.

use std::sync::Arc;

use arrow_array::{
    Array, ArrayRef, LargeStringArray, RecordBatch,
    builder::{LargeListBuilder, ListBuilder, StringBuilder, StringViewBuilder},
};
use arrow_schema::{DataType, Field, Schema};
use infino::{
    CompactionSettings, Connection, FieldPatch, FtsField, IndexSpec, InfinoError, OptimizeOptions,
    SchemaPatch, connect,
    runtime_metrics::op_stats::{OpStats, with_op_stats},
};
use tempfile::TempDir;

/// Rows per append; each append is one superfile.
const APPENDS: usize = 4;
/// One byte past the longest value a `keyword` index takes.
const OVER_KEYWORD_LIMIT: usize = 32_767;
/// Rows of the sliced batch ahead of the slice.
const SLICE_OFFSET: usize = 2;
/// Rows the slice keeps.
const SLICE_LEN: usize = 2;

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

/// A table `t` of `k` (`r0`, `r1`, ...) and `tags`, one append of `tags`,
/// whose type the column takes.
fn one_append(tags: ArrayRef) -> (TempDir, Connection) {
    let dir = TempDir::new().expect("tempdir");
    let db = connect(dir.path().to_str().expect("utf-8")).expect("connect");
    let schema = Arc::new(Schema::new(vec![
        Field::new("k", DataType::LargeUtf8, false),
        Field::new("tags", tags.data_type().clone(), true),
    ]));
    let table = db
        .create_table(
            "t",
            schema.clone(),
            IndexSpec::new().fts(FtsField::new("tags").analyzer("keyword")),
        )
        .expect("create");
    let keys: Vec<String> = (0..tags.len()).map(|r| format!("r{r}")).collect();
    let keys = LargeStringArray::from(keys.iter().map(String::as_str).collect::<Vec<_>>());
    let batch =
        RecordBatch::try_new(schema, vec![Arc::new(keys) as ArrayRef, tags]).expect("batch");
    table.append(&batch, None).expect("append");
    (dir, db)
}

/// Optimize that merges the tiny superfiles a test writes.
fn merging() -> OptimizeOptions {
    OptimizeOptions::compact(CompactionSettings {
        target_superfile_size_mb: 1,
        min_fill_percent: 1,
        min_superfiles_for_merge: 2,
        ..CompactionSettings::default()
    })
}

fn superfiles(db: &Connection) -> usize {
    db.open_table("t")
        .expect("open")
        .local_handle()
        .reader()
        .expect("reader")
        .n_superfiles()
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

/// `array_has_any` matches a null value against a null item of a row's
/// list, which the index does not hold: such a test is checked row by row.
#[test]
fn a_null_value_matches_the_null_items_the_index_does_not_hold() {
    let (_dir, db) = tagged();
    let mut expected: Vec<String> = (0..APPENDS).map(|i| format!("a{i}r1")).collect();
    expected.push("a0r0".to_owned());
    expected.sort();
    assert_eq!(
        keys(
            &db,
            "SELECT k FROM t WHERE array_has_any(tags, make_array('only0', NULL))"
        ),
        expected
    );
}

/// A list column's terms count values, not rows: a count or a grouping
/// on it reads the rows.
#[test]
fn a_count_or_grouping_on_a_list_column_reads_the_rows() {
    let (_dir, db) = tagged();
    assert_eq!(
        keys(&db, "SELECT COUNT(*) FROM t"),
        vec![(4 * APPENDS).to_string()]
    );
    assert_eq!(
        keys(
            &db,
            "SELECT COUNT(*) FROM t WHERE array_has(tags, 'shared')"
        ),
        vec![(2 * APPENDS).to_string()]
    );
    assert_eq!(
        keys(&db, "SELECT COUNT(tags) FROM t"),
        vec![(3 * APPENDS).to_string()]
    );
    // Each append's first list is its own; its list of `shared` and a
    // null, its empty list and its null list each repeat once an append.
    let mut groups = vec!["1".to_owned(); APPENDS];
    groups.extend(vec![APPENDS.to_string(); 3]);
    assert_eq!(
        keys(&db, "SELECT COUNT(*) AS n FROM t GROUP BY tags"),
        groups
    );
}

/// A value a list holds twice is one row.
#[test]
fn a_value_held_twice_is_one_row() {
    let mut tags = ListBuilder::new(StringBuilder::new());
    tags.values().append_value("dup");
    tags.values().append_value("dup");
    tags.append(true);
    tags.values().append_value("dup");
    tags.values().append_value("other");
    tags.append(true);
    tags.values().append_value("other");
    tags.append(true);
    let (_dir, db) = one_append(Arc::new(tags.finish()));
    assert_eq!(
        keys(&db, "SELECT k FROM t WHERE array_has(tags, 'dup')"),
        vec!["r0", "r1"]
    );
    assert_eq!(
        keys(
            &db,
            "SELECT COUNT(*) FROM t WHERE array_has_any(tags, make_array('dup', 'other'))"
        ),
        vec!["3"]
    );
}

/// A large list and a list of string views are indexed as a list is.
#[test]
fn a_large_list_and_a_list_of_views_answer_as_a_list_does() {
    let mut large = LargeListBuilder::new(StringBuilder::new());
    let mut views = ListBuilder::new(StringViewBuilder::new());
    for row in [
        vec!["a", "b"],
        vec!["b"],
        vec!["a view value past twelve bytes"],
    ] {
        for value in &row {
            large.values().append_value(value);
            views.values().append_value(value);
        }
        large.append(true);
        views.append(true);
    }
    for tags in [
        Arc::new(large.finish()) as ArrayRef,
        Arc::new(views.finish()) as ArrayRef,
    ] {
        let data_type = tags.data_type().clone();
        let (_dir, db) = one_append(tags);
        for (value, expected) in [
            ("a", vec!["r0"]),
            ("b", vec!["r0", "r1"]),
            ("a view value past twelve bytes", vec!["r2"]),
            ("absent", vec![]),
        ] {
            let sql = format!("SELECT k FROM t WHERE array_has(tags, '{value}')");
            assert_eq!(keys(&db, &sql), expected, "{data_type}: {sql}");
            assert_eq!(unnested(&db, value), expected, "{data_type}: {value}");
        }
    }
}

/// A batch sliced at a non-zero offset is indexed by its own rows, and a
/// value no row holds (ahead of the slice, or under a null list) is
/// neither indexed nor measured against the keyword limit.
#[test]
fn a_sliced_batch_indexes_and_measures_only_its_rows() {
    let long = "x".repeat(OVER_KEYWORD_LIMIT);
    let mut tags = ListBuilder::new(StringBuilder::new());
    for _ in 0..SLICE_OFFSET {
        tags.values().append_value(&long);
        tags.values().append_value("before");
        tags.append(true);
    }
    tags.values().append_value("in");
    tags.append(true);
    // A null list whose slots hold a value no row holds.
    tags.values().append_value(&long);
    tags.append(false);
    let tags = tags.finish().slice(SLICE_OFFSET, SLICE_LEN);
    let (_dir, db) = one_append(Arc::new(tags));
    assert_eq!(
        keys(&db, "SELECT k FROM t WHERE array_has(tags, 'in')"),
        vec!["r0"]
    );
    assert!(keys(&db, "SELECT k FROM t WHERE array_has(tags, 'before')").is_empty());
    assert_eq!(keys(&db, "SELECT k FROM t WHERE tags IS NULL"), vec!["r1"]);
}

/// The merged superfile answers as the ones it merged.
#[test]
fn a_membership_test_answers_the_same_after_a_merge() {
    let (_dir, db) = tagged();
    let tests = [
        "SELECT k FROM t WHERE array_has(tags, 'shared')",
        "SELECT k FROM t WHERE array_has(tags, 'only2')",
        "SELECT k FROM t WHERE array_has(tags, '')",
        "SELECT k FROM t WHERE array_has_any(tags, make_array('only0', 'only3'))",
        "SELECT k FROM t WHERE NOT array_has(tags, 'shared')",
    ];
    let before: Vec<Vec<String>> = tests.iter().map(|sql| keys(&db, sql)).collect();
    db.open_table("t")
        .expect("open")
        .optimize(&merging())
        .expect("optimize");
    assert!(superfiles(&db) < APPENDS, "the superfiles merged");
    for (sql, expected) in tests.iter().zip(&before) {
        assert_eq!(&keys(&db, sql), expected, "{sql}");
    }
    assert_eq!(unnested(&db, "only2"), vec!["a2r0"]);
}

/// A list retyped to a string loses its index: its superfiles hold each
/// value as its own term, where the column now reads each list as one
/// string. An equality then answers from the strings, before a merge and
/// after it.
#[test]
fn a_list_retyped_to_a_string_answers_from_the_strings() {
    let (_dir, db) = tagged();
    let schema = db
        .apply_schema(
            "t",
            &SchemaPatch::new(vec![
                FieldPatch::named("tags").with_type(DataType::LargeUtf8),
            ]),
            None,
        )
        .expect("retype");
    let tags = schema
        .fields()
        .iter()
        .find(|field| field.name == "tags")
        .expect("tags");
    assert!(tags.index.is_none(), "the index is dropped");

    let held = keys(&db, "SELECT tags FROM t WHERE k = 'a0r1'");
    let [held] = held.as_slice() else {
        panic!("one row: {held:?}");
    };
    let equal = format!(
        "SELECT k FROM t WHERE tags = '{}'",
        held.replace('\'', "''")
    );
    let same: Vec<String> = (0..APPENDS).map(|i| format!("a{i}r1")).collect();
    assert_eq!(keys(&db, &equal), same);
    assert!(keys(&db, "SELECT k FROM t WHERE tags = 'shared'").is_empty());

    db.open_table("t")
        .expect("open")
        .optimize(&merging())
        .expect("optimize");
    assert!(superfiles(&db) < APPENDS, "the superfiles merged");
    assert_eq!(keys(&db, &equal), same);
    assert!(keys(&db, "SELECT k FROM t WHERE tags = 'shared'").is_empty());
}

/// `exact_match` equals one string; a list column is refused by name.
#[test]
fn exact_match_refuses_a_list_column() {
    let (_dir, db) = tagged();
    let err = db
        .open_table("t")
        .expect("open")
        .exact_match("tags", "only1", None)
        .expect_err("a list column is refused");
    assert!(
        matches!(&err, InfinoError::Query(message) if message.contains("list column 'tags'")),
        "{err}"
    );
}
