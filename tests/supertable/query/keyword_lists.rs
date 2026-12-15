// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! A `keyword` index over a list of strings: each of a row's values is one
//! term of its row, so a membership test is answered from the postings and
//! skips the superfiles that hold none of its values.

use std::sync::Arc;

use arrow::{compute::cast, util::pretty::pretty_format_batches};
use arrow_array::{
    Array, ArrayRef, LargeStringArray, RecordBatch,
    builder::{LargeListBuilder, ListBuilder, StringBuilder, StringViewBuilder},
};
use arrow_schema::{DataType, Field, Schema};
use datafusion::prelude::{col, lit};
use infino::{
    Analyzer, ColumnIndex, CompactionSettings, Connection, FieldPatch, FtsField, IndexSpec,
    InfinoError, OptimizeOptions, SchemaError, SchemaPatch, Stemmer, Stopwords, connect,
    runtime_metrics::op_stats::{OpStats, with_op_stats},
};
use tempfile::TempDir;

/// Appends `tagged` makes; each is one superfile.
const APPENDS: usize = 4;
/// Rows each append of `tagged` writes.
const ROWS_PER_APPEND: usize = 4;
/// Rows of each append of `tagged` whose list holds `shared`.
const SHARED_PER_APPEND: usize = 2;
/// Rows of each append of `tagged` whose list is not null.
const LISTS_PER_APPEND: usize = 3;
/// One byte past the longest value a `keyword` index takes.
const OVER_KEYWORD_LIMIT: usize = 32_767;
/// Rows of the sliced batch ahead of the slice.
const SLICE_OFFSET: usize = 2;
/// Rows the slice keeps.
const SLICE_LEN: usize = 2;
/// Appends `skewed` makes, and rows in each.
const SKEWED_APPENDS: usize = 4;
const SKEWED_ROWS: usize = 256;
/// One row in this many of `skewed` holds `common`: more than one in 16,
/// past the share whose postings are read.
const COMMON_EVERY: usize = 4;
/// Rows each of `skewed`'s rare values is held by: one each.
const RARE_ROWS: [usize; 2] = [5, 700];
/// Rows of filler `a_list_with_an_element_item_answers_from_the_postings`
/// adds, so its values are rare enough for the postings to be read.
const FILLER_ROWS: usize = 40;

fn tags_type() -> DataType {
    DataType::List(Arc::new(Field::new("item", DataType::Utf8, true)))
}

/// A batch of `k` and `tags`, in the table's own schema.
fn tags_batch(keys: &[&str], tags: ArrayRef) -> RecordBatch {
    let schema = Arc::new(Schema::new(vec![
        Field::new("k", DataType::LargeUtf8, false),
        Field::new("tags", tags_type(), true),
    ]));
    RecordBatch::try_new(
        schema,
        vec![
            Arc::new(LargeStringArray::from(keys.to_vec())) as ArrayRef,
            tags,
        ],
    )
    .expect("batch")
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
        let column = cast(batch.column(0), &DataType::LargeUtf8).expect("cast");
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

/// A table `t` of `k` (`r{n}`) and `tags`, [`SKEWED_APPENDS`] appends of
/// [`SKEWED_ROWS`] rows. Row `n` holds `v{n}`, `common` when `n` is a
/// multiple of [`COMMON_EVERY`], and `rare0` / `rare1` on the rows of
/// [`RARE_ROWS`].
fn skewed() -> (TempDir, Connection) {
    let dir = TempDir::new().expect("tempdir");
    let db = connect(dir.path().to_str().expect("utf-8")).expect("connect");
    let table = db
        .create_table(
            "t",
            Arc::new(Schema::new(vec![
                Field::new("k", DataType::LargeUtf8, false),
                Field::new("tags", tags_type(), true),
            ])),
            IndexSpec::new().fts(FtsField::new("tags").analyzer("keyword")),
        )
        .expect("create");
    for append in 0..SKEWED_APPENDS {
        let rows = append * SKEWED_ROWS..(append + 1) * SKEWED_ROWS;
        let mut tags = ListBuilder::new(StringBuilder::new());
        for n in rows.clone() {
            tags.values().append_value(format!("v{n}"));
            if n % COMMON_EVERY == 0 {
                tags.values().append_value("common");
            }
            if let Some(at) = RARE_ROWS.iter().position(|&rare| rare == n) {
                tags.values().append_value(format!("rare{at}"));
            }
            tags.append(true);
        }
        let keys: Vec<String> = rows.map(|n| format!("r{n}")).collect();
        let keys: Vec<&str> = keys.iter().map(String::as_str).collect();
        let batch = tags_batch(&keys, Arc::new(tags.finish()));
        table.append(&batch, None).expect("append");
    }
    (dir, db)
}

/// Whether `sql`'s plan checks each row with a filter.
fn filters_rows(db: &Connection, sql: &str) -> bool {
    let batches = db
        .query_sql(&format!("EXPLAIN {sql}"))
        .unwrap_or_else(|e| panic!("{sql}: {e}"));
    let plan = pretty_format_batches(&batches).expect("format").to_string();
    plan.contains("FilterExec")
}

/// A value held by more than one row in 16 is tested row by row, as a
/// `keyword` equality on such a value is: turning its postings into rows
/// costs more than the filter, and a filter stops at a `LIMIT`. Its rows
/// are the same either way.
#[test]
fn a_membership_test_on_a_common_value_keeps_its_row_filter() {
    let (_dir, db) = skewed();
    for sql in [
        "SELECT k FROM t WHERE array_has(tags, 'common')",
        "SELECT k FROM t WHERE array_has_any(tags, make_array('common', 'rare0'))",
    ] {
        assert!(filters_rows(&db, sql), "{sql}");
    }
    let common = unnested(&db, "common");
    assert_eq!(common.len(), SKEWED_APPENDS * SKEWED_ROWS / COMMON_EVERY);
    assert_eq!(
        keys(&db, "SELECT k FROM t WHERE array_has(tags, 'common')"),
        common
    );
    let mut either = common.clone();
    either.extend(unnested(&db, "rare0"));
    either.sort();
    assert_eq!(
        keys(
            &db,
            "SELECT k FROM t WHERE array_has_any(tags, make_array('common', 'rare0'))"
        ),
        either
    );
    let (limited, stats) = with_op_stats(|| {
        keys(
            &db,
            "SELECT k FROM t WHERE array_has(tags, 'common') LIMIT 10",
        )
    });
    assert_eq!(limited.len(), 10);
    assert!(limited.iter().all(|k| common.contains(k)), "{limited:?}");
    // The filter stops once it has its rows: it reads fewer than the whole
    // table, which the same test without a limit reads.
    let all = (SKEWED_APPENDS * SKEWED_ROWS) as u64;
    assert!(stats.rows_materialized < all, "{stats:?}");
    let (_, unlimited) =
        with_op_stats(|| keys(&db, "SELECT k FROM t WHERE array_has(tags, 'common')"));
    assert_eq!(unlimited.rows_materialized, all, "{unlimited:?}");
}

/// A value held by few rows, or a few such values, is still answered from
/// the postings, with no row check.
#[test]
fn a_membership_test_on_rare_values_answers_from_the_postings() {
    let (_dir, db) = skewed();
    for sql in [
        "SELECT k FROM t WHERE array_has(tags, 'rare0')",
        "SELECT k FROM t WHERE array_has_any(tags, make_array('rare0', 'rare1'))",
    ] {
        assert!(!filters_rows(&db, sql), "{sql}");
    }
    let (rows, stats) =
        with_op_stats(|| keys(&db, "SELECT k FROM t WHERE array_has(tags, 'rare1')"));
    assert_eq!(rows, unnested(&db, "rare1"));
    assert_eq!(rows, vec![format!("r{}", RARE_ROWS[1])]);
    assert_eq!(stats.presence_pruning_survived, 1, "{stats:?}");
    assert_eq!(stats.rows_materialized, 1, "only its row: {stats:?}");
    let mut both = unnested(&db, "rare0");
    both.extend(unnested(&db, "rare1"));
    both.sort();
    assert_eq!(
        keys(
            &db,
            "SELECT k FROM t WHERE array_has_any(tags, make_array('rare0', 'rare1'))"
        ),
        both
    );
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
    assert_eq!(unnested(&db, "shared").len(), SHARED_PER_APPEND * APPENDS);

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
    // A negation is checked row by row: only the empty lists lack the
    // value; a null list answers neither way.
    let empty: Vec<String> = (0..APPENDS).map(|i| format!("a{i}r2")).collect();
    assert_eq!(
        keys(&db, "SELECT k FROM t WHERE NOT array_has(tags, 'shared')"),
        empty
    );
}

#[test]
fn a_membership_test_needs_no_row_check() {
    let (_dir, db) = tagged();
    let batches = db
        .query_sql("EXPLAIN SELECT k FROM t WHERE array_has(tags, 'only1')")
        .expect("explain");
    let plan = pretty_format_batches(&batches).expect("format").to_string();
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
        (
            "stopwords",
            FtsField::new("tags")
                .analyzer("keyword")
                .stopwords(Stopwords::English),
        ),
        (
            "stemmer",
            FtsField::new("tags")
                .analyzer("keyword")
                .stemmer(Stemmer::English),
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
    for needles in ["make_array('only0', NULL)", "['only0', NULL]"] {
        let sql = format!("SELECT k FROM t WHERE array_has_any(tags, {needles})");
        assert_eq!(keys(&db, &sql), expected, "{sql}");
    }
}

/// A list column's terms count values, not rows: a count or a grouping
/// on it reads the rows.
#[test]
fn a_count_or_grouping_on_a_list_column_reads_the_rows() {
    let (_dir, db) = tagged();
    assert_eq!(
        keys(&db, "SELECT COUNT(*) FROM t"),
        vec![(ROWS_PER_APPEND * APPENDS).to_string()]
    );
    assert_eq!(
        keys(
            &db,
            "SELECT COUNT(*) FROM t WHERE array_has(tags, 'shared')"
        ),
        vec![(SHARED_PER_APPEND * APPENDS).to_string()]
    );
    assert_eq!(
        keys(&db, "SELECT COUNT(tags) FROM t"),
        vec![(LISTS_PER_APPEND * APPENDS).to_string()]
    );
    // Each append's first list is its own; its list of `shared` and a
    // null, its empty list and its null list each repeat once an append.
    let mut groups = vec!["1".to_owned(); APPENDS];
    groups.extend(vec![APPENDS.to_string(); ROWS_PER_APPEND - 1]);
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

/// `text_match` reads one string, and a list's index holds each value as
/// one term: a list column is refused in every query shape, by the test to
/// use instead.
#[test]
fn text_match_refuses_a_list_column_in_every_shape() {
    let (_dir, db) = tagged();
    for sql in [
        "SELECT k FROM t WHERE text_match(tags, 'only1')",
        "SELECT k FROM t WHERE text_match(tags, 'only1') OR k = 'a3r3'",
        "SELECT k, text_match(tags, 'only1') FROM t",
        "SELECT k FROM t WHERE text_match(tags, '\"two words\"')",
    ] {
        let err = db.query_sql(sql).expect_err(sql);
        assert!(
            matches!(&err, InfinoError::Query(message) if message.contains("array_has(column")),
            "{sql}: {err}"
        );
    }
}

/// A value too long for the `keyword` index is refused when a row holds
/// it, as it is in a string column, and nothing of its batch is written.
#[test]
fn a_value_too_long_for_the_index_is_refused() {
    let (_dir, db) = tagged();
    let long = "x".repeat(OVER_KEYWORD_LIMIT);
    let mut tags = ListBuilder::new(StringBuilder::new());
    tags.values().append_value("short");
    tags.values().append_value(&long);
    tags.append(true);
    let batch = tags_batch(&["long"], Arc::new(tags.finish()));
    let err = db
        .open_table("t")
        .expect("open")
        .append(&batch, None)
        .expect_err("a value past the keyword limit is refused");
    assert!(
        matches!(
            &err,
            InfinoError::Schema(SchemaError::KeywordTooLong { column, len, .. })
                if column == "tags" && *len == OVER_KEYWORD_LIMIT
        ),
        "{err}"
    );
    assert!(
        unnested(&db, "short").is_empty(),
        "the batch is not written"
    );
}

/// A string column retyped to a list keeps its `keyword` index: a
/// superfile written as a string reads each value as a one-element list,
/// so its whole-value term is exactly the value the row holds, and a null
/// string reads as a list of one null item. Membership tests answer from
/// the postings over the string superfiles beside a list one, before a
/// merge and after it, where the string inputs carry their postings across.
#[test]
fn a_string_retyped_to_a_list_answers_from_its_index() {
    let dir = TempDir::new().expect("tempdir");
    let db = connect(dir.path().to_str().expect("utf-8")).expect("connect");
    let strings = Arc::new(Schema::new(vec![
        Field::new("k", DataType::LargeUtf8, false),
        Field::new("tags", DataType::LargeUtf8, true),
    ]));
    let table = db
        .create_table(
            "t",
            strings.clone(),
            IndexSpec::new().fts(FtsField::new("tags").analyzer("keyword")),
        )
        .expect("create");
    for i in 0..APPENDS {
        let only = format!("only{i}");
        let values = vec![
            Some(only.as_str()),
            Some("shared"),
            Some("two words"),
            None,
            Some(""),
        ];
        let keys: Vec<String> = (0..values.len()).map(|r| format!("a{i}r{r}")).collect();
        let batch = RecordBatch::try_new(
            strings.clone(),
            vec![
                Arc::new(LargeStringArray::from(
                    keys.iter().map(String::as_str).collect::<Vec<_>>(),
                )) as ArrayRef,
                Arc::new(LargeStringArray::from(values)) as ArrayRef,
            ],
        )
        .expect("batch");
        table.append(&batch, None).expect("append");
    }

    let schema = db
        .apply_schema(
            "t",
            &SchemaPatch::new(vec![FieldPatch::named("tags").with_type(tags_type())]),
            None,
        )
        .expect("retype");
    let tags = schema
        .fields()
        .iter()
        .find(|field| field.name == "tags")
        .expect("tags");
    assert!(tags.index.is_some(), "the keyword index follows the column");

    let mut listed = ListBuilder::new(StringBuilder::new());
    listed.values().append_value("only0");
    listed.values().append_value("new");
    listed.append(true);
    listed.append(false);
    let batch = tags_batch(&["l0", "l1"], Arc::new(listed.finish()));
    db.open_table("t")
        .expect("open")
        .append(&batch, None)
        .expect("append a list");

    let shared: Vec<String> = (0..APPENDS).map(|i| format!("a{i}r1")).collect();
    let tests: Vec<(String, Vec<String>)> = vec![
        ("array_has(tags, 'only1')".into(), vec!["a1r0".into()]),
        (
            "array_has(tags, 'only0')".into(),
            vec!["a0r0".into(), "l0".into()],
        ),
        ("array_has(tags, 'new')".into(), vec!["l0".into()]),
        ("array_has(tags, 'shared')".into(), shared),
        ("array_has(tags, 'two')".into(), vec![]),
        (
            "array_has_any(tags, make_array('only2', 'new'))".into(),
            vec!["a2r0".into(), "l0".into()],
        ),
        ("tags IS NULL".into(), vec!["l1".into()]),
        (
            "array_has(tags, '')".into(),
            (0..APPENDS).map(|i| format!("a{i}r4")).collect(),
        ),
    ];
    let check = |when: &str| {
        for (filter, expected) in &tests {
            let sql = format!("SELECT k FROM t WHERE {filter}");
            assert_eq!(&keys(&db, &sql), expected, "{when}: {sql}");
        }
        for value in ["only0", "shared", "two words", "new"] {
            let sql = format!("SELECT k FROM t WHERE array_has(tags, '{value}')");
            assert_eq!(keys(&db, &sql), unnested(&db, value), "{when}: {sql}");
        }
        // A null string reads as a list of one null item: not a null list.
        let mut lacking: Vec<String> = (0..APPENDS)
            .flat_map(|i| [0, 2, 3, 4].map(|r| format!("a{i}r{r}")))
            .collect();
        lacking.push("l0".into());
        lacking.sort();
        assert_eq!(
            keys(&db, "SELECT k FROM t WHERE NOT array_has(tags, 'shared')"),
            lacking,
            "{when}"
        );
    };
    check("before a merge");
    // The string superfiles answer from their postings: only the one
    // holding the value survives pruning.
    let (rows, stats) =
        with_op_stats(|| keys(&db, "SELECT k FROM t WHERE array_has(tags, 'only1')"));
    assert_eq!(rows, vec!["a1r0"]);
    assert_eq!(stats.superfiles_considered, APPENDS as u64 + 1, "{stats:?}");
    assert_eq!(stats.presence_pruning_survived, 1, "{stats:?}");
    db.open_table("t")
        .expect("open")
        .optimize(&merging())
        .expect("optimize");
    assert!(superfiles(&db) < APPENDS, "the superfiles merged");
    check("after a merge");
}

/// A deleted row's values leave the answers, and an updated row answers by
/// its new values, before a merge and after it, which drops the deleted
/// row's postings.
#[test]
fn a_deleted_or_updated_row_answers_by_what_it_now_holds() {
    let (_dir, db) = tagged();
    let table = db.open_table("t").expect("open");
    table.delete(col("k").eq(lit("a2r0"))).expect("delete");
    let mut moved = ListBuilder::new(StringBuilder::new());
    moved.values().append_value("moved");
    moved.append(true);
    table
        .update(
            col("k").eq(lit("a1r0")),
            &tags_batch(&["a1r0"], Arc::new(moved.finish())),
        )
        .expect("update");
    let check = |when: &str| {
        for (value, expected) in [
            ("only2", vec![]),
            ("only1", vec![]),
            ("moved", vec!["a1r0"]),
        ] {
            let sql = format!("SELECT k FROM t WHERE array_has(tags, '{value}')");
            assert_eq!(keys(&db, &sql), expected, "{when}: {sql}");
        }
        for value in ["shared", "two words", "only0"] {
            let sql = format!("SELECT k FROM t WHERE array_has(tags, '{value}')");
            assert_eq!(keys(&db, &sql), unnested(&db, value), "{when}: {sql}");
        }
    };
    check("before a merge");
    table.optimize(&merging()).expect("optimize");
    assert!(superfiles(&db) < APPENDS, "the superfiles merged");
    check("after a merge");
}

/// A merge whose inputs predate an index added since analyzes their rows
/// afresh, and the list column answers as it did.
#[test]
fn a_membership_test_answers_the_same_after_a_reanalyzing_merge() {
    let (_dir, db) = tagged();
    let tests = [
        "SELECT k FROM t WHERE array_has(tags, 'shared')",
        "SELECT k FROM t WHERE array_has(tags, 'only2')",
        "SELECT k FROM t WHERE array_has_any(tags, make_array('only0', 'only3'))",
    ];
    let before: Vec<Vec<String>> = tests.iter().map(|sql| keys(&db, sql)).collect();
    db.apply_schema(
        "t",
        &SchemaPatch::new(vec![
            FieldPatch::named("note")
                .with_type(DataType::LargeUtf8)
                .with_nullable(true)
                .with_index(ColumnIndex::fts(Analyzer::Keyword)),
        ]),
        None,
    )
    .expect("add an indexed column");
    db.open_table("t")
        .expect("open")
        .optimize(&merging())
        .expect("optimize");
    assert!(superfiles(&db) < APPENDS, "the superfiles merged");
    for (sql, expected) in tests.iter().zip(&before) {
        assert_eq!(&keys(&db, sql), expected, "{sql}");
    }
}

/// A null value matches no row, and a value matches only its own bytes:
/// the `keyword` index does not fold case.
#[test]
fn a_null_or_differently_cased_value_matches_nothing() {
    let (_dir, db) = tagged();
    assert!(keys(&db, "SELECT k FROM t WHERE array_has(tags, NULL)").is_empty());
    assert!(keys(&db, "SELECT k FROM t WHERE array_has(tags, 'SHARED')").is_empty());
    assert_eq!(unnested(&db, "shared").len(), SHARED_PER_APPEND * APPENDS);
}

/// A list whose item is named `element`, as a Parquet source names it, is
/// answered from its postings as one named `item` is: type coercion casts
/// it to rename the item, and the cast keeps every value.
#[test]
fn a_list_with_an_element_item_answers_from_the_postings() {
    let field = Arc::new(Field::new("element", DataType::Utf8, true));
    let mut tags = ListBuilder::new(StringBuilder::new()).with_field(field);
    for row in [vec!["a", "b"], vec!["b"], vec!["c"]] {
        for value in row {
            tags.values().append_value(value);
        }
        tags.append(true);
    }
    // Rows of their own values, so `a`, `b` and `c` are rare enough for
    // their postings to be read.
    for filler in 0..FILLER_ROWS {
        tags.values().append_value(format!("filler{filler}"));
        tags.append(true);
    }
    let (_dir, db) = one_append(Arc::new(tags.finish()));
    assert_eq!(
        keys(&db, "SELECT k FROM t WHERE array_has(tags, 'b')"),
        vec!["r0", "r1"]
    );
    let (rows, stats) =
        with_op_stats(|| keys(&db, "SELECT k FROM t WHERE array_has(tags, 'absent')"));
    assert!(rows.is_empty());
    assert_eq!(stats.presence_pruning_survived, 0, "pruned: {stats:?}");
    let batches = db
        .query_sql("EXPLAIN SELECT k FROM t WHERE array_has_any(tags, make_array('a', 'c'))")
        .expect("explain");
    let plan = pretty_format_batches(&batches).expect("format").to_string();
    assert!(
        !plan.contains("FilterExec"),
        "the postings answer the test exactly:\n{plan}"
    );
}
