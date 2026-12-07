// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! The schema grows from the data and changes through one declarative
//! write, and every read follows: appends that add a column, batches that
//! omit one, the schema patch's add/rename/drop, updates under the same
//! rules, two writers racing on the schema, and compaction over the
//! generations the growth leaves behind.

use std::sync::Arc;

use arrow_array::{
    Array, ArrayRef, FixedSizeListArray, Float32Array, Float64Array, Int64Array, LargeStringArray,
    RecordBatch, StringArray,
};
use arrow_schema::{DataType, Field, Schema};
use datafusion::prelude::{col, lit};
use infino::{
    Analyzer, BoolMode, ColumnIndex, CompactionSettings, Connection, FieldId, FieldPatch, FtsField,
    IndexSpec, InfinoError, Metric, OptimizeOptions, SchemaError, SchemaPatch, TableSchema,
    VectorFilter, connect, serde_json,
    test_helpers::{
        build_title_batch, copy_dir_recursive, distinct_unit_vectors, old_format_fts_fixture,
        open_old_format_fts_fixture,
    },
};
use tempfile::TempDir;

const TABLE: &str = "docs";
/// Small enough that two one-row superfiles are below it and merge.
const COMPACT_TARGET_MB: u64 = 1;
const COMPACT_MIN_FILL_PERCENT: u8 = 1;
/// Rows beside each generation's marker row in the compaction test.
const FILLER_ROWS: usize = 200;

fn title_schema() -> Arc<Schema> {
    Arc::new(Schema::new(vec![Field::new(
        "title",
        DataType::LargeUtf8,
        false,
    )]))
}

fn title_score_schema() -> Arc<Schema> {
    Arc::new(Schema::new(vec![
        Field::new("title", DataType::LargeUtf8, false),
        Field::new("score", DataType::Int64, true),
    ]))
}

fn batch(columns: Vec<(&str, ArrayRef)>) -> RecordBatch {
    let fields: Vec<Field> = columns
        .iter()
        .map(|(name, array)| Field::new(*name, array.data_type().clone(), true))
        .collect();
    RecordBatch::try_new(
        Arc::new(Schema::new(fields)),
        columns.into_iter().map(|(_, a)| a).collect(),
    )
    .expect("batch")
}

fn titles(values: &[&str]) -> ArrayRef {
    Arc::new(LargeStringArray::from(values.to_vec()))
}

fn ints(values: Vec<Option<i64>>) -> ArrayRef {
    Arc::new(Int64Array::from(values))
}

fn add(name: &str, data_type: DataType) -> FieldPatch {
    FieldPatch::named(name).with_type(data_type)
}

fn patch(fields: Vec<FieldPatch>) -> SchemaPatch {
    SchemaPatch::new(fields)
}

/// `sql`'s rows as strings, one per row, cells joined by `|`, sorted.
fn rows(db: &Connection, sql: &str) -> Vec<String> {
    let batches = db.query_sql(sql).expect("query");
    let mut out = Vec::new();
    for b in &batches {
        for row in 0..b.num_rows() {
            let cells: Vec<String> = (0..b.num_columns())
                .map(|c| {
                    let array = b.column(c);
                    if array.is_null(row) {
                        return "null".to_string();
                    }
                    if let Some(a) = array.as_any().downcast_ref::<LargeStringArray>() {
                        return a.value(row).to_string();
                    }
                    if let Some(a) = array.as_any().downcast_ref::<StringArray>() {
                        return a.value(row).to_string();
                    }
                    if let Some(a) = array.as_any().downcast_ref::<Int64Array>() {
                        return a.value(row).to_string();
                    }
                    if let Some(a) = array.as_any().downcast_ref::<Float64Array>() {
                        return a.value(row).to_string();
                    }
                    panic!("unexpected column type {:?}", array.data_type());
                })
                .collect();
            out.push(cells.join("|"));
        }
    }
    out.sort();
    out
}

fn names(schema: &TableSchema) -> Vec<(&str, FieldId)> {
    schema
        .fields()
        .iter()
        .map(|f| (f.name.as_str(), f.id))
        .collect()
}

#[test]
fn an_unseen_column_joins_the_schema_and_earlier_rows_read_null() {
    let db = connect("memory://").expect("connect");
    let docs = db
        .create_table(TABLE, title_schema(), IndexSpec::new().fts("title"))
        .expect("create");
    let before = db.schema(TABLE).expect("schema");
    assert_eq!(names(&before), vec![("title", FieldId(1))]);

    docs.append(&batch(vec![("title", titles(&["a"]))]), None)
        .expect("first append");
    docs.append(
        &batch(vec![
            ("title", titles(&["b"])),
            ("score", ints(vec![Some(7)])),
        ]),
        None,
    )
    .expect("append with a new column");

    let after = db.schema(TABLE).expect("schema");
    assert_eq!(
        names(&after),
        vec![("title", FieldId(1)), ("score", FieldId(2))]
    );
    let score = &after.fields()[1];
    assert_eq!(score.data_type, DataType::Int64);
    assert!(score.nullable, "a column added from data admits nulls");
    assert_eq!(after.schema_id(), before.schema_id() + 1);
    assert_eq!(
        rows(&db, "SELECT title, score FROM docs"),
        vec!["a|null", "b|7"]
    );
    // The Arrow view a client appends against grew too.
    assert_eq!(docs.schema().fields().len(), 2);
}

#[test]
fn an_absent_nullable_column_is_null_filled_and_a_missing_required_one_refused() {
    let db = connect("memory://").expect("connect");
    let docs = db
        .create_table(TABLE, title_score_schema(), IndexSpec::new().fts("title"))
        .expect("create");
    docs.append(&batch(vec![("title", titles(&["a"]))]), None)
        .expect("score may be omitted");
    assert_eq!(rows(&db, "SELECT title, score FROM docs"), vec!["a|null"]);

    let err = docs
        .append(&batch(vec![("score", ints(vec![Some(1)]))]), None)
        .expect_err("title is required");
    assert!(
        matches!(&err, InfinoError::Schema(SchemaError::MissingColumn { column }) if column == "title"),
        "{err}"
    );
    let err = docs
        .append(
            &batch(vec![(
                "title",
                Arc::new(LargeStringArray::from(vec![None::<&str>])) as ArrayRef,
            )]),
            None,
        )
        .expect_err("a null in a required column");
    assert!(
        matches!(
            &err,
            InfinoError::Schema(SchemaError::NullInNonNullable { .. })
        ),
        "{err}"
    );
    assert_eq!(db.schema(TABLE).expect("schema").schema_id(), 1);
}

/// How the narrow batches of [`narrow_batches_on_a_wide_vector_table`]
/// reach the table.
#[derive(Clone, Copy)]
enum Commits {
    /// One `append` per batch, each committed on its own.
    EachAppend,
    /// Every batch buffered by one writer, then committed together.
    OnceForAll,
}

/// Each narrow batch committed on its own: every commit fills the absent
/// columns with one shared null array per type and gathers each shard's
/// rows only from the columns that hold values.
#[test]
fn narrow_batches_on_a_wide_vector_table_read_back_exactly() {
    narrow_batches_on_a_wide_vector_table(Commits::EachAppend);
}

/// The narrow batches buffered by one writer and committed once: the
/// commit joins the buffered batches, keeping the columns none of them
/// carries as one shared null array, and the rows read back as when each
/// batch is committed alone.
#[test]
fn narrow_batches_buffered_into_one_commit_read_back_exactly() {
    narrow_batches_on_a_wide_vector_table(Commits::OnceForAll);
}

/// A wide vector table written by batches that each carry a few of its
/// columns, committed as `commits` says: every carried value reads back
/// where it was written, every other cell reads null, and the vector and
/// text indexes answer over the rows.
fn narrow_batches_on_a_wide_vector_table(commits: Commits) {
    /// Nullable columns beside the text and the vector.
    const WIDE_COLUMNS: usize = 300;
    /// Rows per append; enough for the vector index to train cells.
    const ROWS: usize = 64;
    /// The vector's width: the narrowest a vector index takes.
    const DIM: usize = 16;
    /// The columns each append carries, by index into the wide ones.
    const CARRIED: [[usize; 2]; 2] = [[3, 150], [150, 299]];
    /// Neighbours asked of the vector search.
    const K: usize = 5;

    let dir = TempDir::new().expect("tempdir");
    let db = connect(dir.path().to_str().expect("utf8 path")).expect("connect");
    let item = Arc::new(Field::new("item", DataType::Float32, true));
    let mut fields = vec![
        Field::new("title", DataType::LargeUtf8, false),
        Field::new(
            "emb",
            DataType::FixedSizeList(Arc::clone(&item), DIM as i32),
            false,
        ),
    ];
    fields
        .extend((0..WIDE_COLUMNS).map(|i| Field::new(format!("c{i}"), DataType::LargeUtf8, true)));
    let docs = db
        .create_table(
            TABLE,
            Arc::new(Schema::new(fields)),
            IndexSpec::new()
                .fts("title")
                .vector("emb", DIM, Metric::L2Sq),
        )
        .expect("create");

    let mut writer = match commits {
        Commits::EachAppend => None,
        Commits::OnceForAll => Some(docs.local_handle().writer().expect("writer")),
    };
    for (append, carried) in CARRIED.iter().enumerate() {
        let values = Float32Array::from(
            (0..ROWS * DIM)
                .map(|i| ((append * ROWS * DIM + i) % 97) as f32)
                .collect::<Vec<_>>(),
        );
        let emb =
            FixedSizeListArray::try_new(Arc::clone(&item), DIM as i32, Arc::new(values), None)
                .expect("vectors");
        let mut columns: Vec<(String, ArrayRef)> = vec![
            (
                "title".into(),
                Arc::new(LargeStringArray::from_iter_values(
                    (0..ROWS).map(|r| format!("word{append} row{r}")),
                )),
            ),
            ("emb".into(), Arc::new(emb)),
        ];
        for &c in carried {
            // Every other row holds a value, the rest are null.
            let cells = LargeStringArray::from_iter(
                (0..ROWS).map(|r| (r % 2 == 0).then(|| format!("a{append} c{c} r{r}"))),
            );
            columns.push((format!("c{c}"), Arc::new(cells)));
        }
        let narrow = batch(
            columns
                .iter()
                .map(|(n, a)| (n.as_str(), Arc::clone(a)))
                .collect(),
        );
        match writer.as_mut() {
            None => {
                docs.append(&narrow, None).expect("append a narrow batch");
            }
            Some(writer) => {
                writer.append(&narrow).expect("buffer a narrow batch");
            }
        }
    }
    if let Some(mut writer) = writer {
        assert_eq!(
            writer.buffered_batches(),
            CARRIED.len(),
            "every batch waits for the one commit"
        );
        writer.commit().expect("commit the buffered batches");
    }

    let count = |sql: &str| -> String { rows(&db, sql).concat() };
    let total = (ROWS * CARRIED.len()).to_string();
    assert_eq!(count("SELECT count(*) FROM docs"), total);
    for (append, carried) in CARRIED.iter().enumerate() {
        for &c in carried {
            // `rows` sorts what it reads, so the expectation is sorted too.
            let mut expected: Vec<String> = (0..ROWS)
                .step_by(2)
                .map(|r| format!("a{append} c{c} r{r}"))
                .collect();
            expected.sort();
            let read = rows(
                &db,
                &format!("SELECT c{c} FROM docs WHERE c{c} LIKE 'a{append} %'"),
            );
            assert_eq!(read, expected, "c{c} of append {append}");
        }
    }
    // A column no append carried is null in every row; one carried by the
    // first append only is null in the second's rows and its own odd ones.
    assert_eq!(count("SELECT count(c0) FROM docs"), "0");
    assert_eq!(count("SELECT count(*) FROM docs WHERE c0 IS NULL"), total);
    assert_eq!(count("SELECT count(c3) FROM docs"), (ROWS / 2).to_string());
    assert_eq!(count("SELECT count(c150) FROM docs"), ROWS.to_string());

    let hits = docs
        .vector_search("emb", &[0.0f32; DIM], K, None, None)
        .expect("vector search");
    assert_eq!(hits.iter().map(|b| b.num_rows()).sum::<usize>(), K);
    let text_hits = docs
        .bm25_search("title", "word1", K, Default::default(), None)
        .expect("text search");
    assert_eq!(text_hits.iter().map(|b| b.num_rows()).sum::<usize>(), K);
}

#[test]
fn a_type_that_disagrees_with_the_frozen_one_is_refused() {
    let db = connect("memory://").expect("connect");
    let docs = db
        .create_table(TABLE, title_score_schema(), IndexSpec::new().fts("title"))
        .expect("create");
    let err = docs
        .append(
            &batch(vec![
                ("title", titles(&["a"])),
                ("score", Arc::new(StringArray::from(vec!["7"])) as ArrayRef),
            ]),
            None,
        )
        .expect_err("score is frozen at Int64");
    assert!(
        matches!(&err, InfinoError::Schema(SchemaError::TypeMismatch { column, .. }) if column == "score"),
        "{err}"
    );
}

#[test]
fn a_buffer_of_two_appends_adds_both_columns_in_one_commit() {
    let db = connect("memory://").expect("connect");
    let docs = db
        .create_table(TABLE, title_schema(), IndexSpec::new())
        .expect("create");
    let mut writer = docs.local_handle().writer().expect("writer");
    writer
        .append(&batch(vec![
            ("title", titles(&["a"])),
            ("x", ints(vec![Some(1)])),
        ]))
        .expect("append x");
    writer
        .append(&batch(vec![
            ("title", titles(&["b"])),
            ("y", ints(vec![Some(2)])),
        ]))
        .expect("append y");
    assert_eq!(
        db.schema(TABLE).expect("schema").schema_id(),
        1,
        "nothing is committed yet"
    );
    writer.commit().expect("commit");
    let schema = db.schema(TABLE).expect("schema");
    assert_eq!(
        names(&schema),
        vec![("title", FieldId(1)), ("x", FieldId(2)), ("y", FieldId(3))]
    );
    assert_eq!(schema.schema_id(), 2, "one commit, one schema change");
    assert_eq!(
        rows(&db, "SELECT title, x, y FROM docs"),
        vec!["a|1|null", "b|null|2"]
    );
}

#[test]
fn a_retype_commits_the_rows_the_writer_is_holding_before_it_lands() {
    let db = connect("memory://").expect("connect");
    let docs = db
        .create_table(TABLE, title_score_schema(), IndexSpec::new().fts("title"))
        .expect("create");
    let mut writer = docs.local_handle().writer().expect("writer");
    writer
        .append(&batch(vec![
            ("title", titles(&["a"])),
            ("score", ints(vec![Some(7)])),
        ]))
        .expect("append under the Int64 score");
    // These rows are acknowledged but un-flushed. Retyping `score` out
    // from under them would leave them unable to commit under any schema,
    // and dropping the writer would discard them.
    let doc = writer
        .apply_schema(
            &patch(vec![add("score", DataType::LargeUtf8).with_id(FieldId(2))]),
            None,
        )
        .expect("retype score");
    assert_eq!(doc.fields()[1].data_type, DataType::LargeUtf8);
    writer.commit().expect("commit");
    drop(writer);

    assert_eq!(
        rows(&db, "SELECT title FROM docs"),
        vec!["a"],
        "the acknowledged row is durable"
    );
}

#[test]
fn a_rename_follows_the_rows_the_writer_is_holding_instead_of_minting_a_second_column() {
    let db = connect("memory://").expect("connect");
    let docs = db
        .create_table(TABLE, title_score_schema(), IndexSpec::new().fts("title"))
        .expect("create");
    let mut writer = docs.local_handle().writer().expect("writer");
    writer
        .append(&batch(vec![
            ("title", titles(&["a"])),
            ("score", ints(vec![Some(7)])),
        ]))
        .expect("append under the old name");
    let doc = writer
        .apply_schema(
            &patch(vec![add("points", DataType::Int64).with_id(FieldId(2))]),
            None,
        )
        .expect("rename score to points");
    assert_eq!(
        names(&doc),
        vec![("title", FieldId(1)), ("points", FieldId(2))]
    );
    writer.commit().expect("commit");
    drop(writer);

    // One logical column, not two: the buffered rows landed under the old
    // name before the rename, so they read back under the new one rather
    // than bringing `score` back as a column of its own.
    let after = db.schema(TABLE).expect("schema");
    assert_eq!(
        names(&after),
        vec![("title", FieldId(1)), ("points", FieldId(2))]
    );
    assert_eq!(rows(&db, "SELECT title, points FROM docs"), vec!["a|7"]);
    assert!(
        db.query_sql("SELECT score FROM docs").is_err(),
        "the old name is gone"
    );
}

#[test]
fn a_column_cannot_stop_admitting_nulls_over_rows_a_peer_committed() {
    let dir = TempDir::new().expect("tempdir");
    let path = dir.path().to_str().expect("utf8");
    let stale = connect(path).expect("connect");
    stale
        .create_table(TABLE, title_score_schema(), IndexSpec::new().fts("title"))
        .expect("create");
    // The document this handle holds, read while the table is still empty.
    let doc = stale.schema(TABLE).expect("schema");

    let peer = connect(path).expect("connect");
    peer.open_table(TABLE)
        .expect("open")
        .append(
            &batch(vec![("title", titles(&["a"])), ("score", ints(vec![None]))]),
            None,
        )
        .expect("the peer commits a null score");

    // An append over known columns leaves `schema_id` where it was, so the
    // expectation the write carries is still satisfied — only the rows
    // moved, and they are what forbids the change.
    let err = stale
        .apply_schema(
            TABLE,
            &patch(vec![
                add("score", DataType::Int64)
                    .with_id(FieldId(2))
                    .with_nullable(false),
            ]),
            Some(doc.schema_id()),
        )
        .expect_err("score cannot stop admitting nulls over a committed null");
    assert!(
        matches!(&err, InfinoError::Schema(SchemaError::NotEmpty { column }) if column == "score"),
        "{err}"
    );

    let fresh = connect(path).expect("connect");
    let after = fresh.schema(TABLE).expect("schema");
    assert!(
        after.fields()[1].nullable,
        "the document still admits nulls"
    );
    assert_eq!(after.schema_id(), doc.schema_id(), "nothing was published");
}

#[test]
fn the_schema_write_adds_renames_and_drops_and_reads_follow() {
    let db = connect("memory://").expect("connect");
    let docs = db
        .create_table(TABLE, title_score_schema(), IndexSpec::new().fts("title"))
        .expect("create");
    docs.append(
        &batch(vec![
            ("title", titles(&["a"])),
            ("score", ints(vec![Some(1)])),
        ]),
        None,
    )
    .expect("append");

    let doc = db
        .apply_schema(TABLE, &patch(vec![add("tag", DataType::LargeUtf8)]), None)
        .expect("add tag");
    assert_eq!(
        names(&doc),
        vec![
            ("title", FieldId(1)),
            ("score", FieldId(2)),
            ("tag", FieldId(3))
        ]
    );
    docs.append(
        &batch(vec![
            ("title", titles(&["b"])),
            ("score", ints(vec![Some(2)])),
            ("tag", titles(&["t"])),
        ]),
        None,
    )
    .expect("append with tag");

    let renamed = db
        .apply_schema(
            TABLE,
            &patch(vec![add("points", DataType::Int64).with_id(FieldId(2))]),
            None,
        )
        .expect("rename score");
    assert_eq!(renamed.name_of(FieldId(2)), Some("points"));
    assert_eq!(
        rows(&db, "SELECT title, points, tag FROM docs"),
        vec!["a|1|null", "b|2|t"]
    );
    assert!(
        db.query_sql("SELECT score FROM docs").is_err(),
        "the old name is gone"
    );

    let dropped = db
        .apply_schema(
            TABLE,
            &patch(vec![add("tag", DataType::LargeUtf8).dropped()]),
            None,
        )
        .expect("drop tag");
    assert_eq!(dropped.tombstoned(), &[FieldId(3)]);
    assert!(db.query_sql("SELECT tag FROM docs").is_err());
    assert_eq!(
        rows(&db, "SELECT title, points FROM docs"),
        vec!["a|1", "b|2"]
    );

    // The name comes back under a new id: the dropped values stay gone.
    let again = db
        .apply_schema(TABLE, &patch(vec![add("tag", DataType::LargeUtf8)]), None)
        .expect("add tag again");
    assert_eq!(again.id_of("tag"), Some(FieldId(4)));
    assert_eq!(rows(&db, "SELECT tag FROM docs"), vec!["null", "null"]);
    assert_eq!(docs.schema().fields().len(), 3);
}

/// Swaps the names of columns `a` and `b`, each keeping its field id.
fn swap_a_and_b(db: &Connection) {
    let before = db
        .apply_schema(TABLE, &patch(vec![]), None)
        .expect("read the schema");
    let a_id = before.id_of("a").expect("a");
    let b_id = before.id_of("b").expect("b");
    for (name, id) in [("tmp", a_id), ("a", b_id), ("b", a_id)] {
        db.apply_schema(
            TABLE,
            &patch(vec![FieldPatch::named(name).with_id(id)]),
            None,
        )
        .expect("rename");
    }
}

/// Two full-text columns that swap names: a superfile written before the
/// swap keys each dictionary by the old name, so every index-backed
/// `WHERE` must find a column's terms by its id, not its current name.
#[test]
fn a_where_on_full_text_columns_follows_a_name_swap() {
    let db = connect("memory://").expect("connect");
    let docs = db
        .create_table(
            TABLE,
            Arc::new(Schema::new(vec![
                Field::new("title", DataType::LargeUtf8, false),
                Field::new("a", DataType::LargeUtf8, false),
                Field::new("b", DataType::LargeUtf8, false),
            ])),
            IndexSpec::new().fts("title").fts("a").fts("b"),
        )
        .expect("create");
    docs.append(
        &batch(vec![
            ("title", titles(&["rust one", "rust two", "rust three"])),
            ("a", titles(&["p", "q", "p"])),
            ("b", titles(&["v", "w", "w"])),
        ]),
        None,
    )
    .expect("append");

    swap_a_and_b(&db);
    assert_eq!(
        rows(&db, "SELECT title, a, b FROM docs"),
        vec!["rust one|v|p", "rust three|w|p", "rust two|w|q"]
    );

    let cases: &[(&str, &[&str])] = &[
        ("SELECT title FROM docs WHERE a = 'v'", &["rust one"]),
        ("SELECT title FROM docs WHERE b = 'q'", &["rust two"]),
        (
            "SELECT title FROM docs WHERE a IN ('v', 'x')",
            &["rust one"],
        ),
        ("SELECT title FROM docs WHERE a LIKE 'v'", &["rust one"]),
        ("SELECT title FROM docs WHERE b LIKE 'q%'", &["rust two"]),
        (
            "SELECT title FROM docs WHERE a ILIKE '%w%'",
            &["rust three", "rust two"],
        ),
        (
            "SELECT title FROM bm25_search('docs', 'title', 'rust', 10) WHERE a = 'v'",
            &["rust one"],
        ),
        (
            "SELECT title FROM bm25_search('docs', 'title', 'rust', 10) WHERE b LIKE 'q%'",
            &["rust two"],
        ),
    ];
    for (sql, want) in cases {
        assert_eq!(rows(&db, sql), *want, "{sql}");
    }
}

/// The filter must follow field IDs across the old and current file names.
#[test]
fn a_vector_filter_follows_a_name_swap() {
    vector_filter_after_name_swap(false);
}

/// The same filter must select the right stable IDs for the hidden index.
#[test]
fn a_vector_filter_follows_a_name_swap_with_a_hidden_index() {
    vector_filter_after_name_swap(true);
}

fn vector_filter_after_name_swap(drain: bool) {
    /// The narrowest vector dimension supported by the index.
    const DIM: usize = 16;
    /// Enough rows to build a hidden index rather than an empty fixture.
    const ROWS: usize = 64;
    /// More than the two matching rows, so ranking cannot hide a match.
    const K: usize = 10;
    /// Fixed seed for non-degenerate vector training data.
    const SEED: u64 = 42;
    let dir = TempDir::new().expect("tempdir");
    let uri = if drain {
        dir.path().to_str().expect("utf8 path")
    } else {
        "memory://"
    };
    let db = connect(uri).expect("connect");
    let item = Arc::new(Field::new("item", DataType::Float32, true));
    let docs = db
        .create_table(
            TABLE,
            Arc::new(Schema::new(vec![
                Field::new("title", DataType::LargeUtf8, false),
                Field::new("a", DataType::LargeUtf8, false),
                Field::new("b", DataType::LargeUtf8, false),
                Field::new(
                    "emb",
                    DataType::FixedSizeList(Arc::clone(&item), DIM as i32),
                    false,
                ),
            ])),
            IndexSpec::new()
                .fts("title")
                .fts("a")
                .fts("b")
                .vector("emb", DIM, Metric::L2Sq),
        )
        .expect("create");
    let vectors = FixedSizeListArray::try_new(
        Arc::clone(&item),
        DIM as i32,
        Arc::new(Float32Array::from(distinct_unit_vectors(ROWS, DIM, SEED))),
        None,
    )
    .expect("vectors");
    let names: Vec<String> = (0..ROWS).map(|i| format!("row{i}")).collect();
    let a: Vec<&str> = (0..ROWS)
        .map(|i| if i == 1 { "match shared" } else { "wrong" })
        .collect();
    let b: Vec<&str> = (0..ROWS)
        .map(|i| if i == 0 { "match shared" } else { "other" })
        .collect();
    docs.append(
        &batch(vec![
            ("title", Arc::new(LargeStringArray::from(names))),
            ("a", titles(&a)),
            ("b", titles(&b)),
            ("emb", Arc::new(vectors)),
        ]),
        None,
    )
    .expect("append old names");
    if drain {
        docs.local_handle()
            .drain_vectors_to_cells_sync()
            .expect("drain");
        assert_eq!(
            docs.local_handle()
                .vector_index_table()
                .expect("hidden index")
                .reader()
                .expect("reader")
                .n_docs_total(),
            ROWS as u64
        );
    }
    swap_a_and_b(&db);
    let new_vector = FixedSizeListArray::try_new(
        item,
        DIM as i32,
        Arc::new(Float32Array::from(vec![1.0; DIM])),
        None,
    )
    .expect("new vector");
    docs.append(
        &batch(vec![
            ("title", titles(&["new"])),
            ("a", titles(&["match shared"])),
            ("b", titles(&["wrong"])),
            ("emb", Arc::new(new_vector)),
        ]),
        None,
    )
    .expect("append current names");
    for (column, expected) in [("a", vec!["new", "row0"]), ("b", vec!["row1"])] {
        for mode in [BoolMode::Or, BoolMode::And] {
            let filter = VectorFilter {
                column,
                query: "match shared",
                mode,
            };
            let got = docs
                .vector_search("emb", &[1.0; DIM], K, Some(filter), Some(&["title"]))
                .expect("search");
            let mut names = Vec::new();
            for batch in &got {
                let title = batch
                    .column_by_name("title")
                    .expect("title")
                    .as_any()
                    .downcast_ref::<LargeStringArray>()
                    .expect("string titles");
                names.extend(title.iter().map(|value| value.expect("title value")));
            }
            names.sort_unstable();
            assert_eq!(
                names, expected,
                "column {column}, mode {mode:?}, hidden {drain}"
            );
        }
    }
}

/// The rows an exact `ILIKE` is checked on — the few a bound leaves, and
/// the doubtful ones a dotted capital I leaves — are read from their
/// stored text, which a superfile written before a name swap holds under
/// the old names: the check must read each column by its id.
#[test]
fn an_exact_where_checks_rows_by_id_after_a_name_swap() {
    let db = connect("memory://").expect("connect");
    let docs = db
        .create_table(
            TABLE,
            Arc::new(Schema::new(vec![
                Field::new("title", DataType::LargeUtf8, false),
                Field::new("a", DataType::LargeUtf8, false),
                Field::new("b", DataType::LargeUtf8, false),
            ])),
            IndexSpec::new().fts("title").fts("a").fts("b"),
        )
        .expect("create");
    docs.append(
        &batch(vec![
            (
                "title",
                titles(&["one", "two", "three", "four", "five", "six"]),
            ),
            ("a", titles(&["qx", "p", "p", "p", "p", "p"])),
            ("b", titles(&["v", "w", "w", "w", "w", "w"])),
        ]),
        None,
    )
    .expect("append");
    docs.append(
        &batch(vec![
            ("title", titles(&["seven"])),
            ("a", titles(&["x\u{130}"])),
            ("b", titles(&["xi"])),
        ]),
        None,
    )
    .expect("append");
    swap_a_and_b(&db);

    let cases: &[(&str, &[&str])] = &[
        (
            "SELECT title FROM docs WHERE b LIKE 'q%' AND a ILIKE '%x%'",
            &[],
        ),
        (
            "SELECT title FROM docs WHERE b LIKE 'q%' AND b ILIKE '%x%'",
            &["one"],
        ),
        ("SELECT title FROM docs WHERE b ILIKE '%xi%'", &[]),
        ("SELECT title FROM docs WHERE a ILIKE '%xi%'", &["seven"]),
    ];
    for (sql, want) in cases {
        assert_eq!(rows(&db, sql), *want, "{sql}");
    }
}

#[test]
fn the_read_document_applies_as_a_no_op_and_the_expected_id_guards_the_write() {
    let db = connect("memory://").expect("connect");
    db.create_table(TABLE, title_score_schema(), IndexSpec::new().fts("title"))
        .expect("create");
    let doc = db.schema(TABLE).expect("schema");
    let same = db
        .apply_schema(TABLE, &SchemaPatch::from(&doc), None)
        .expect("no-op");
    assert_eq!(same, doc);
    let one = SchemaPatch::new(vec![SchemaPatch::from(&doc).fields.remove(1)]);
    assert_eq!(db.apply_schema(TABLE, &one, None).expect("subset"), doc);

    let err = db
        .apply_schema(
            TABLE,
            &patch(vec![add("tag", DataType::LargeUtf8)]),
            Some(doc.schema_id() + 5),
        )
        .expect_err("stale expectation");
    assert!(matches!(err, InfinoError::Conflict(_)), "{err}");
    assert_eq!(db.schema(TABLE).expect("schema"), doc, "nothing changed");

    let next = db
        .apply_schema(
            TABLE,
            &patch(vec![add("tag", DataType::LargeUtf8)]),
            Some(doc.schema_id()),
        )
        .expect("matching expectation");
    assert_eq!(next.schema_id(), doc.schema_id() + 1);

    let capped = db
        .apply_schema(TABLE, &SchemaPatch::new(vec![]).with_max_fields(3), None)
        .expect("set the cap");
    assert_eq!(capped.max_fields(), 3);
    let err = db
        .apply_schema(TABLE, &patch(vec![add("more", DataType::Int64)]), None)
        .expect_err("over the cap");
    assert!(
        matches!(
            &err,
            InfinoError::Schema(SchemaError::FieldCapExceeded { .. })
        ),
        "{err}"
    );
}

#[test]
fn the_schema_write_creates_an_absent_table_and_create_table_refuses_a_present_one() {
    let db = connect("memory://").expect("connect");
    let doc = db
        .apply_schema(
            TABLE,
            &SchemaPatch::new(vec![
                add("title", DataType::LargeUtf8).with_nullable(false),
                add("score", DataType::Int64),
            ])
            .with_max_fields(50),
            None,
        )
        .expect("create through the schema write");
    assert_eq!(
        names(&doc),
        vec![("title", FieldId(1)), ("score", FieldId(2))]
    );
    assert!(!doc.fields()[0].nullable);
    assert_eq!(doc.max_fields(), 50);
    assert_eq!(db.list_tables().expect("tables"), vec![TABLE.to_string()]);

    let err = db
        .create_table(TABLE, title_schema(), IndexSpec::new())
        .expect_err("fail-if-exists");
    assert!(matches!(err, InfinoError::AlreadyExists(_)), "{err}");

    let err = db
        .apply_schema("absent", &patch(vec![add("x", DataType::Int64)]), Some(1))
        .expect_err("an expectation against a table that is not there");
    assert!(matches!(err, InfinoError::Conflict(_)), "{err}");
    let err = db
        .apply_schema("absent", &patch(vec![FieldPatch::named("x")]), None)
        .expect_err("a new table's columns need types");
    assert!(
        matches!(&err, InfinoError::Schema(SchemaError::TypeRequired { .. })),
        "{err}"
    );
}

#[test]
fn updates_obey_the_append_rules() {
    let dir = TempDir::new().expect("tempdir");
    let db = connect(dir.path().to_str().expect("utf8")).expect("connect");
    let docs = db
        .create_table(TABLE, title_score_schema(), IndexSpec::new().fts("title"))
        .expect("create");
    docs.append(
        &batch(vec![
            ("title", titles(&["a", "b"])),
            ("score", ints(vec![Some(1), Some(2)])),
        ]),
        None,
    )
    .expect("append");

    // An omitted nullable column is null for the replaced row: replacement
    // rows are whole rows.
    let stats = docs
        .update(
            col("title").eq(lit("a")),
            &batch(vec![("title", titles(&["a"]))]),
            None,
        )
        .expect("update without score");
    assert_eq!(stats.matched(), 1);
    assert_eq!(
        rows(&db, "SELECT title, score FROM docs"),
        vec!["a|null", "b|2"]
    );

    // A column the table has not seen is added by the update.
    docs.update(
        col("title").eq(lit("b")),
        &batch(vec![
            ("title", titles(&["b"])),
            ("score", ints(vec![Some(3)])),
            ("note", titles(&["n"])),
        ]),
        None,
    )
    .expect("update with a new column");
    assert_eq!(
        db.schema(TABLE).expect("schema").id_of("note"),
        Some(FieldId(3))
    );
    assert_eq!(
        rows(&db, "SELECT title, score, note FROM docs"),
        vec!["a|null|null", "b|3|n"]
    );

    let err = docs
        .update(
            col("title").eq(lit("b")),
            &batch(vec![
                ("title", titles(&["b"])),
                ("score", Arc::new(StringArray::from(vec!["x"])) as ArrayRef),
            ]),
            None,
        )
        .expect_err("a frozen type");
    assert!(matches!(err, InfinoError::Schema(_)), "{err}");
}

#[test]
fn two_writers_adding_different_columns_both_land() {
    let dir = TempDir::new().expect("tempdir");
    let path = dir.path().to_str().expect("utf8");
    let first = connect(path).expect("connect");
    first
        .create_table(TABLE, title_schema(), IndexSpec::new().fts("title"))
        .expect("create");
    let second = connect(path).expect("connect");
    let a = first.open_table(TABLE).expect("open");
    let b = second.open_table(TABLE).expect("open");
    // Both handles hold the table at schema 1.
    assert_eq!(b.schema().fields().len(), 1);

    a.append(
        &batch(vec![("title", titles(&["a"])), ("x", ints(vec![Some(1)]))]),
        None,
    )
    .expect("first writer adds x");
    // The second handle still believes the schema is at 1: its commit
    // loses the pointer race, reloads the winner's schema, and rebuilds.
    b.append(
        &batch(vec![("title", titles(&["b"])), ("y", ints(vec![Some(2)]))]),
        None,
    )
    .expect("second writer adds y");

    let fresh = connect(path).expect("connect");
    let doc = fresh.schema(TABLE).expect("schema");
    assert_eq!(
        names(&doc),
        vec![("title", FieldId(1)), ("x", FieldId(2)), ("y", FieldId(3))]
    );
    assert_eq!(doc.schema_id(), 3);
    assert_eq!(
        rows(&fresh, "SELECT title, x, y FROM docs"),
        vec!["a|1|null", "b|null|2"]
    );

    // The same unseen name in two types: the loser is refused by the
    // winner's schema, after its own append had validated.
    a.append(
        &batch(vec![("title", titles(&["c"])), ("z", ints(vec![Some(3)]))]),
        None,
    )
    .expect("first writer adds z as Int64");
    let err = b
        .append(
            &batch(vec![("title", titles(&["d"])), ("z", titles(&["three"]))]),
            None,
        )
        .expect_err("z is frozen at Int64 by the winner");
    assert!(
        matches!(&err, InfinoError::Schema(SchemaError::TypeMismatch { column, .. }) if column == "z"),
        "{err}"
    );
    let fresh = connect(path).expect("connect");
    assert_eq!(
        rows(&fresh, "SELECT title FROM docs"),
        vec!["a", "b", "c"],
        "the refused batch left nothing behind"
    );
}

#[test]
fn compaction_merges_the_generations_growth_leaves_behind() {
    let dir = TempDir::new().expect("tempdir");
    let db = connect(dir.path().to_str().expect("utf8")).expect("connect");
    let docs = db
        .create_table(TABLE, title_schema(), IndexSpec::new().fts("title"))
        .expect("create");
    // Filler rows beside each generation's marker row: enough bytes for
    // the fill rule to merge the three generations.
    let with_fillers = |marker: &str| -> ArrayRef {
        let mut values = vec![marker.to_string()];
        values.extend((0..FILLER_ROWS).map(|i| format!("filler {i}")));
        Arc::new(LargeStringArray::from(values))
    };
    let marker_then_nulls = |v: i64| -> ArrayRef {
        let mut values = vec![Some(v)];
        values.extend(std::iter::repeat_n(None, FILLER_ROWS));
        Arc::new(Int64Array::from(values))
    };
    docs.append(&batch(vec![("title", with_fillers("a"))]), None)
        .expect("generation one");
    docs.append(
        &batch(vec![
            ("title", with_fillers("b")),
            ("score", marker_then_nulls(2)),
        ]),
        None,
    )
    .expect("generation two");
    db.apply_schema(
        TABLE,
        &patch(vec![add("points", DataType::Int64).with_id(FieldId(2))]),
        None,
    )
    .expect("rename");
    docs.append(
        &batch(vec![
            ("title", with_fillers("c")),
            ("points", marker_then_nulls(3)),
            ("note", with_fillers("n")),
        ]),
        None,
    )
    .expect("generation three");
    let before = rows(
        &db,
        "SELECT title, points, note FROM docs WHERE title NOT LIKE 'filler%'",
    );
    assert_eq!(before, vec!["a|null|null", "b|2|null", "c|3|n"]);

    docs.optimize(
        &OptimizeOptions::compact(CompactionSettings {
            target_superfile_size_mb: COMPACT_TARGET_MB,
            min_fill_percent: COMPACT_MIN_FILL_PERCENT,
            ..CompactionSettings::default()
        }),
        None,
    )
    .expect("compact");
    assert_eq!(
        docs.local_handle().reader().expect("reader").n_superfiles(),
        1
    );
    assert_eq!(
        rows(
            &db,
            "SELECT title, points, note FROM docs WHERE title NOT LIKE 'filler%'"
        ),
        before
    );
    let hits = docs
        .bm25_search("title", "b", 10, Default::default(), None)
        .expect("search");
    assert_eq!(hits.iter().map(|b| b.num_rows()).sum::<usize>(), 1);
}

/// Columns the wide, sparse table ends with.
const WIDE_COLUMNS: usize = 300;
/// Commits that write the wide table; each adds a slice of its columns.
const WIDE_GENERATIONS: usize = 6;
/// Rows each commit writes.
const WIDE_ROWS_PER_GENERATION: usize = 400;
/// Columns each row of the wide table fills.
const WIDE_FILLED_PER_ROW: usize = 3;
/// Every this-many-th wide column holds integers; the rest hold strings.
const WIDE_INT_EVERY: usize = 5;

/// The `i`-th column of the wide table.
fn wide_field(i: usize) -> Field {
    match i.is_multiple_of(WIDE_INT_EVERY) {
        true => Field::new(format!("p{i:03}"), DataType::Int64, true),
        false => Field::new(format!("p{i:03}"), DataType::LargeUtf8, true),
    }
}

/// Generation `g`'s rows over the columns it knows: each row fills
/// [`WIDE_FILLED_PER_ROW`] of them, spread so most columns of a commit
/// hold a value somewhere and most of a row's columns are null.
fn wide_generation(g: usize) -> RecordBatch {
    let width = WIDE_COLUMNS * (g + 1) / WIDE_GENERATIONS;
    let filled = |row: usize, column: usize| {
        (0..WIDE_FILLED_PER_ROW).any(|k| (row * 7 + k * 31 + g) % width == column)
    };
    let fields: Vec<Field> = (0..width).map(wide_field).collect();
    let columns: Vec<ArrayRef> = (0..width)
        .map(|c| -> ArrayRef {
            let rows = 0..WIDE_ROWS_PER_GENERATION;
            match c.is_multiple_of(WIDE_INT_EVERY) {
                true => {
                    Arc::new(Int64Array::from_iter(rows.map(|r| {
                        filled(r, c).then_some((g * 1_000_000 + r * 1_000 + c) as i64)
                    })))
                }
                false => Arc::new(LargeStringArray::from_iter(
                    rows.map(|r| filled(r, c).then(|| format!("g{g} r{r} c{c}"))),
                )),
            }
        })
        .collect();
    RecordBatch::try_new(Arc::new(Schema::new(fields)), columns).expect("wide batch")
}

/// A wide, sparse table — hundreds of nullable columns, each row filling a
/// few, the schema growing commit by commit so the early files predate the
/// late columns — reads back every value unchanged once compaction has
/// merged its generations into one superfile.
#[test]
fn compaction_of_a_wide_sparse_table_keeps_every_value() {
    let dir = TempDir::new().expect("tempdir");
    let db = connect(dir.path().to_str().expect("utf8")).expect("connect");
    let first = Arc::new(Schema::new(
        (0..WIDE_COLUMNS / WIDE_GENERATIONS)
            .map(wide_field)
            .collect::<Vec<_>>(),
    ));
    let wide = db
        .create_table(TABLE, first, IndexSpec::new())
        .expect("create");
    for g in 0..WIDE_GENERATIONS {
        wide.append(&wide_generation(g), None).expect("append");
    }
    let projection: Vec<String> = (0..WIDE_COLUMNS)
        .map(|i| wide_field(i).name().clone())
        .collect();
    let sql = format!("SELECT {} FROM docs", projection.join(", "));
    let before = rows(&db, &sql);
    assert_eq!(before.len(), WIDE_GENERATIONS * WIDE_ROWS_PER_GENERATION);
    assert!(
        wide.local_handle().reader().expect("reader").n_superfiles() >= WIDE_GENERATIONS,
        "every generation wrote its own superfiles"
    );

    wide.optimize(
        &OptimizeOptions::compact(CompactionSettings {
            target_superfile_size_mb: COMPACT_TARGET_MB,
            min_fill_percent: COMPACT_MIN_FILL_PERCENT,
            ..CompactionSettings::default()
        }),
        None,
    )
    .expect("compact");
    assert_eq!(
        wide.local_handle().reader().expect("reader").n_superfiles(),
        1
    );
    assert_eq!(rows(&db, &sql), before);
}

/// The whole life of a schema-optional table, in the order a caller meets
/// it: a table with no columns at all, grown by the documents it is given,
/// then changed deliberately through schema writes, with every refusal
/// along the way checked for the reason it gives rather than merely for
/// failing.
#[test]
fn a_table_with_no_schema_grows_from_its_documents_and_changes_by_hand() {
    let db = connect("memory://").expect("connect");

    // ---- 1. A table with no columns -------------------------------------
    // The schema write creates an absent table, so a caller with nothing to
    // declare declares nothing.
    let empty = db
        .apply_schema(TABLE, &SchemaPatch::new(vec![]), None)
        .expect("a table may start with no columns");
    assert!(names(&empty).is_empty(), "no columns yet");
    assert_eq!(empty.schema_id(), 1);
    assert_eq!(db.list_tables().expect("tables"), vec![TABLE.to_string()]);

    let docs = db.open_table(TABLE).expect("open");

    // ---- 2. The documents define the columns -----------------------------
    docs.append_rows(
        &[
            serde_json::json!({"title": "first", "views": 10, "ratio": 1.5, "live": true}),
            serde_json::json!({"title": "second", "views": 20}),
        ],
        None,
    )
    .expect("the first documents define the table");

    let grown = db.schema(TABLE).expect("schema");
    let by_name = |doc: &TableSchema, name: &str| {
        doc.fields()
            .iter()
            .find(|f| f.name == name)
            .map(|f| f.data_type.clone())
    };
    assert_eq!(by_name(&grown, "title"), Some(DataType::LargeUtf8));
    assert_eq!(by_name(&grown, "views"), Some(DataType::Int64));
    assert_eq!(by_name(&grown, "ratio"), Some(DataType::Float64));
    assert_eq!(by_name(&grown, "live"), Some(DataType::Boolean));
    // Ids are minted as the mapper walks the document, and a JSON object's
    // keys arrive sorted, so one document's new columns are numbered
    // alphabetically rather than in the order they were written. Ids are
    // opaque identity, so the order is not a promise to a caller; it is
    // pinned here because a change to it would change which id a rename or
    // a drop addresses.
    assert_eq!(
        names(&grown),
        vec![
            ("live", FieldId(1)),
            ("ratio", FieldId(2)),
            ("title", FieldId(3)),
            ("views", FieldId(4)),
        ]
    );
    let id_of = |doc: &TableSchema, name: &str| {
        doc.fields()
            .iter()
            .find(|f| f.name == name)
            .map(|f| f.id)
            .expect("a live column")
    };
    // A row that omitted a column reads null there, not a default.
    assert_eq!(
        rows(&db, "SELECT title, views, ratio FROM docs ORDER BY title"),
        vec!["first|10|1.5", "second|20|null"]
    );

    // ---- 3. The columns are frozen once seen -----------------------------
    let err = docs
        .append_rows(
            &[serde_json::json!({"title": "third", "views": "many"})],
            None,
        )
        .expect_err("a string does not belong in an integer column");
    assert!(
        matches!(
            &err,
            InfinoError::Schema(SchemaError::TypeMismatch { column, .. }) if column == "views"
        ),
        "{err:?}"
    );
    // The refusal is whole-batch: nothing of that append landed.
    assert_eq!(rows(&db, "SELECT title FROM docs").len(), 2);

    // A float where the column is an integer is refused on the same rule.
    let err = docs
        .append_rows(&[serde_json::json!({"title": "third", "views": 1.5})], None)
        .expect_err("nor does a float");
    assert!(
        matches!(&err, InfinoError::Schema(SchemaError::TypeMismatch { .. })),
        "{err:?}"
    );

    // ---- 4. Adding a field by hand, with a full-text index ---------------
    // An index may be declared when the column is added.
    let with_body = db
        .apply_schema(
            TABLE,
            &SchemaPatch::new(vec![
                FieldPatch::named("body")
                    .with_type(DataType::LargeUtf8)
                    .with_index(ColumnIndex::fts(Analyzer::Standard)),
            ]),
            Some(grown.schema_id()),
        )
        .expect("a new column may carry an index");
    assert_eq!(by_name(&with_body, "body"), Some(DataType::LargeUtf8));
    assert_eq!(with_body.schema_id(), grown.schema_id() + 1);

    docs.append_rows(
        &[serde_json::json!({"title": "third", "body": "the quick fox"})],
        None,
    )
    .expect("append into the indexed column");
    let hits = docs
        .bm25_search("body", "fox", 10, Default::default(), None)
        .expect("the new column is searchable");
    assert_eq!(hits.iter().map(|b| b.num_rows()).sum::<usize>(), 1);

    // ---- 5. An index cannot be added to a column that already exists -----
    // The index is part of a column's identity: it is fixed when the column
    // is created, so `title` cannot be made full-text after the fact.
    let err = db
        .apply_schema(
            TABLE,
            &SchemaPatch::new(vec![
                FieldPatch::named("title")
                    .with_id(id_of(&with_body, "title"))
                    .with_index(ColumnIndex::fts(Analyzer::Standard)),
            ]),
            None,
        )
        .expect_err("an index is identity, not a setting");
    assert!(
        matches!(
            &err,
            InfinoError::Schema(SchemaError::IdentityChange { attribute })
                if attribute.contains("title")
        ),
        "{err:?}"
    );

    // ---- 6. Rename by id, and drop -------------------------------------
    let renamed = db
        .apply_schema(
            TABLE,
            &SchemaPatch::new(vec![
                FieldPatch::named("impressions").with_id(id_of(&with_body, "views")),
            ]),
            None,
        )
        .expect("rename by id");
    assert_eq!(by_name(&renamed, "impressions"), Some(DataType::Int64));
    assert_eq!(by_name(&renamed, "views"), None, "the old label is gone");
    // The rows written under the old label are still there.
    assert_eq!(
        rows(&db, "SELECT impressions FROM docs ORDER BY impressions"),
        vec!["10", "20", "null"]
    );

    let dropped = db
        .apply_schema(
            TABLE,
            &SchemaPatch::new(vec![FieldPatch::named("live").dropped()]),
            None,
        )
        .expect("drop a column");
    assert_eq!(by_name(&dropped, "live"), None);
    assert_eq!(
        dropped.tombstoned(),
        &[id_of(&grown, "live")],
        "the id is retired"
    );

    // A dropped id is never reused: the next column minted takes a new one.
    let after_drop = db
        .apply_schema(
            TABLE,
            &SchemaPatch::new(vec![
                FieldPatch::named("tag").with_type(DataType::LargeUtf8),
            ]),
            None,
        )
        .expect("add after a drop");
    let tag_id = after_drop
        .fields()
        .iter()
        .find(|f| f.name == "tag")
        .map(|f| f.id)
        .expect("tag");
    assert!(
        tag_id > FieldId(5) && !after_drop.tombstoned().contains(&tag_id),
        "a retired id is not handed out again: {tag_id:?}"
    );

    // ---- 7. The expected-id guard ---------------------------------------
    let stale = after_drop.schema_id() - 1;
    let err = db
        .apply_schema(
            TABLE,
            &SchemaPatch::new(vec![FieldPatch::named("late").with_type(DataType::Int64)]),
            Some(stale),
        )
        .expect_err("the schema has moved since that id");
    assert!(
        matches!(
            &err,
            InfinoError::Conflict(_) | InfinoError::Schema(SchemaError::SchemaConflict { .. })
        ),
        "{err:?}"
    );

    // ---- 8. The document read back applies as a no-op ---------------------
    let doc = db.schema(TABLE).expect("schema");
    let again = db
        .apply_schema(
            TABLE,
            &SchemaPatch::from_json(&doc.to_json()).expect("the document is a patch"),
            None,
        )
        .expect("a document read back changes nothing");
    assert_eq!(
        again.schema_id(),
        doc.schema_id(),
        "a patch that changes nothing commits nothing"
    );

    // ---- 9. Everything still reads ---------------------------------------
    assert_eq!(
        rows(
            &db,
            "SELECT title, impressions, body FROM docs ORDER BY title"
        ),
        vec![
            "first|10|null",
            "second|20|null",
            "third|null|the quick fox"
        ]
    );
}

/// A projection that names only columns the hit's file predates resolves to
/// no stored column in that file, so the read returns no columns at all. It
/// must still report how many rows it covered, because that count is what
/// the caller null-fills from: a batch carrying neither columns nor a stated
/// row count cannot say. Mixed projections never hit this; an all-missing
/// one failed the whole search.
#[test]
fn a_search_projecting_only_a_newer_column_reads_it_as_null() {
    let db = connect("memory://").expect("connect");
    let docs = db
        .create_table(
            TABLE,
            Arc::new(Schema::new(vec![Field::new(
                "body",
                DataType::LargeUtf8,
                true,
            )])),
            IndexSpec::new().fts("body"),
        )
        .expect("create");

    // This file predates `title` entirely.
    docs.append_rows(&[serde_json::json!({"body": "the quick fox"})], None)
        .expect("append");

    db.apply_schema(
        TABLE,
        &SchemaPatch::new(vec![
            FieldPatch::named("title").with_type(DataType::LargeUtf8),
        ]),
        None,
    )
    .expect("add a column the written file cannot hold");

    let hits = docs
        .bm25_search("body", "fox", 10, Default::default(), Some(&["title"]))
        .expect("a projection of only the newer column still reads");
    assert_eq!(
        hits.iter().map(|b| b.num_rows()).sum::<usize>(),
        1,
        "the hit is returned"
    );
    for b in &hits {
        let column = b.column_by_name("title").expect("the projected column");
        for row in 0..b.num_rows() {
            assert!(column.is_null(row), "a column the file predates reads null");
        }
    }
}

/// How many columns the writer adds while the reader runs. Enough that the
/// reader lands mid-flight many times over, few enough to stay quick.
const RACE_GENERATIONS: usize = 24;

/// A reader running *while* the schema moves only ever sees a coherent
/// snapshot: the columns the manifest names and the data behind them land
/// under one pointer, so a reader selecting exactly what the schema reports
/// never finds a column with no data or data under a column the schema has
/// not got.
///
/// The other tests here drive the race by hand — two handles appending in
/// turn — which pins the resolution but never the window. This one has a
/// second thread reading continuously while the first commits, so the reader
/// genuinely observes whatever intermediate states exist.
#[test]
fn a_reader_running_while_the_schema_grows_sees_only_coherent_snapshots() {
    use std::{
        sync::atomic::{AtomicBool, Ordering},
        thread,
    };

    let dir = TempDir::new().expect("tempdir");
    let path = dir.path().to_str().expect("utf8 path");
    let db = connect(path).expect("connect");
    db.create_table(TABLE, title_schema(), IndexSpec::new().fts("title"))
        .expect("create");

    let writing = Arc::new(AtomicBool::new(true));
    let writer_done = Arc::clone(&writing);
    let writer_path = path.to_owned();
    let writer = thread::spawn(move || {
        let db = connect(&writer_path).expect("connect");
        let table = db.open_table(TABLE).expect("open");
        for generation in 0..RACE_GENERATIONS {
            // Each append adds a column the table has never had, so every
            // commit publishes a new schema and the rows that introduced it
            // together.
            let column = format!("c{generation}");
            table
                .append(
                    &batch(vec![
                        ("title", titles(&["row"])),
                        (column.as_str(), ints(vec![Some(generation as i64)])),
                    ]),
                    None,
                )
                .expect("the writer's append");
        }
        writer_done.store(false, Ordering::SeqCst);
    });

    let mut reads = 0usize;
    let mut widest = 0usize;
    let mut rows_seen = 0usize;
    while writing.load(Ordering::SeqCst) {
        // A fresh connection each pass, so the reader sees the pointer move
        // rather than a handle's cached manifest.
        let reader = connect(path).expect("connect");
        let document = reader.schema(TABLE).expect("schema");
        let columns: Vec<&str> = document.fields().iter().map(|f| f.name.as_str()).collect();
        assert!(
            columns.first() == Some(&"title"),
            "the declared column is always there: {columns:?}"
        );

        // Selecting exactly what the schema reports must work. A torn
        // snapshot shows up here: a column the manifest names whose data
        // never landed cannot be read, and a file holding a column the
        // schema has not got would not be projectable by name.
        let sql = format!("SELECT {} FROM {TABLE}", columns.join(", "));
        let out = rows(&reader, &sql);

        // Every row carries one value per column the schema names, so the
        // manifest and the files agree about the table's width.
        for row in &out {
            assert_eq!(
                row.split('|').count(),
                columns.len(),
                "row {row:?} against columns {columns:?}"
            );
        }

        // Neither the width nor the row count ever goes backwards: a reader
        // moves from one committed generation to a later one, never to a
        // partial one.
        assert!(
            columns.len() >= widest,
            "the schema narrowed from {widest} to {}",
            columns.len()
        );
        assert!(
            out.len() >= rows_seen,
            "the table lost rows: {} after {rows_seen}",
            out.len()
        );
        widest = columns.len();
        rows_seen = out.len();
        reads += 1;
    }
    writer.join().expect("the writer thread");

    assert!(reads > 0, "the reader never got a pass in");
    // The reader must have actually observed the schema moving, or it proved
    // nothing about the race.
    assert!(
        widest > 1,
        "the reader only ever saw the table at its declared width"
    );

    // Everything the writer committed is there at the end.
    let fresh = connect(path).expect("connect");
    let document = fresh.schema(TABLE).expect("schema");
    assert_eq!(
        document.fields().len(),
        RACE_GENERATIONS + 1,
        "title plus one column per generation"
    );
    assert_eq!(
        rows(&fresh, &format!("SELECT title FROM {TABLE}")).len(),
        RACE_GENERATIONS,
        "one row per generation"
    );
}

/// A quoted `text_match` on a text column added later, with and without
/// positions.
/// - The file written before the column holds no postings for it; its rows
///   are checked against their (null) text.
/// - Later files read the phrase from positions, or, without them, check the
///   rows holding its words.
///
/// So every answer is the phrase's rows, as `token_match` gives them.
#[test]
fn a_quoted_text_match_on_a_text_column_added_later_matches_the_phrase() {
    for positions in [true, false] {
        let db = connect("memory://").expect("connect");
        let docs = db
            .create_table(TABLE, title_schema(), IndexSpec::new().fts("title"))
            .expect("create");
        docs.append(
            &batch(vec![("title", titles(&["pope leo one", "leo pope two"]))]),
            None,
        )
        .expect("append before the column");
        let mut index = ColumnIndex::fts(Analyzer::Standard);
        if let ColumnIndex::Fts { positions: p, .. } = &mut index {
            *p = positions;
        }
        db.apply_schema(
            TABLE,
            &SchemaPatch::new(vec![
                FieldPatch::named("body")
                    .with_type(DataType::LargeUtf8)
                    .with_index(index),
            ]),
            None,
        )
        .expect("add an indexed text column");
        docs.append_rows(
            &[
                serde_json::json!({"title": "three", "body": "Pope Leo XIV"}),
                serde_json::json!({"title": "four", "body": "leo the pope"}),
                serde_json::json!({"title": "five", "body": "rome"}),
            ],
            None,
        )
        .expect("append with the column");

        for (query, mode, want) in [
            ("\"pope leo\"", "and", &["three"][..]),
            ("\"leo pope\"", "or", &[][..]),
            ("\"pope leo\" rome", "or", &["five", "three"][..]),
            ("\"pope leo\" xiv", "and", &["three"][..]),
        ] {
            let predicate = format!(
                "SELECT title FROM {TABLE} WHERE text_match(body, '{query}', '{mode}') ORDER BY title"
            );
            assert_eq!(
                rows(&db, &predicate),
                want,
                "positions {positions}: {predicate}"
            );
            if positions {
                let function = format!(
                    "SELECT title FROM {TABLE} WHERE _id IN \
                     (SELECT _id FROM token_match('{TABLE}', 'body', '{query}', '{mode}')) \
                     ORDER BY title"
                );
                assert_eq!(rows(&db, &function), want, "{function}");
            }
        }
    }
}

/// A quoted `text_match` on a text column dropped and added again with
/// positions.
/// - Files written before the drop keep the old index, without positions, under
///   the same name.
/// - Their rows hold no value for the new column, so none of them match.
/// - Files written after hold positions, and only the phrase's rows match.
///
/// So none of the old rows comes back.
#[test]
fn a_quoted_text_match_on_a_column_added_again_with_positions_matches_the_phrase() {
    let db = connect("memory://").expect("connect");
    let docs = db
        .create_table(TABLE, title_schema(), IndexSpec::new().fts("title"))
        .expect("create");
    docs.append(
        &batch(vec![("title", titles(&["pope leo one", "leo pope two"]))]),
        None,
    )
    .expect("append before the drop");
    db.apply_schema(
        TABLE,
        &SchemaPatch::new(vec![FieldPatch::named("title").dropped()]),
        None,
    )
    .expect("drop title");
    let mut index = ColumnIndex::fts(Analyzer::Standard);
    if let ColumnIndex::Fts { positions, .. } = &mut index {
        *positions = true;
    }
    db.apply_schema(
        TABLE,
        &SchemaPatch::new(vec![
            FieldPatch::named("title")
                .with_type(DataType::LargeUtf8)
                .with_index(index),
        ]),
        None,
    )
    .expect("add title again, with positions");
    docs.append_rows(
        &[
            serde_json::json!({"title": "Pope Leo three"}),
            serde_json::json!({"title": "leo the pope four"}),
        ],
        None,
    )
    .expect("append after");
    for (query, mode, want) in [
        ("\"pope leo\"", "and", &["Pope Leo three"][..]),
        ("\"leo pope\"", "or", &[][..]),
        (
            "\"pope leo\" four",
            "or",
            &["Pope Leo three", "leo the pope four"][..],
        ),
    ] {
        let sql = format!(
            "SELECT title FROM {TABLE} WHERE text_match(title, '{query}', '{mode}') ORDER BY title"
        );
        assert_eq!(rows(&db, &sql), want, "{sql}");
    }
}

/// A text column added after the table was created is not among the FTS
/// columns the table was created with, yet `text_match` on it is answered
/// from its postings, and a superfile written before the column existed
/// holds none of it, so none of its rows match. Every answer is
/// `token_match`'s.
#[test]
fn a_text_match_on_a_text_column_added_later_answers_as_token_match_does() {
    let db = connect("memory://").expect("connect");
    let docs = db
        .create_table(TABLE, title_schema(), IndexSpec::new().fts("title"))
        .expect("create");
    docs.append(
        &batch(vec![("title", titles(&["rust one", "go two"]))]),
        None,
    )
    .expect("append before the column");
    let mut positional = ColumnIndex::fts(Analyzer::Standard);
    if let ColumnIndex::Fts { positions, .. } = &mut positional {
        *positions = true;
    }
    db.apply_schema(
        TABLE,
        &SchemaPatch::new(vec![
            FieldPatch::named("body")
                .with_type(DataType::LargeUtf8)
                .with_index(positional),
        ]),
        None,
    )
    .expect("add an indexed text column");
    docs.append_rows(
        &[
            serde_json::json!({"title": "three", "body": "rust and Go"}),
            serde_json::json!({"title": "four", "body": "nothing here"}),
        ],
        None,
    )
    .expect("append with the column");

    for (query, mode, want) in [
        ("rust", "or", &["three"][..]),
        ("go rust", "and", &["three"][..]),
        ("nothing missing", "or", &["four"][..]),
        ("zzq", "or", &[][..]),
    ] {
        let predicate =
            format!("SELECT title FROM {TABLE} WHERE text_match(body, '{query}', '{mode}')");
        assert_eq!(rows(&db, &predicate), want, "{predicate}");
        let function = format!(
            "SELECT title FROM {TABLE} WHERE _id IN \
             (SELECT _id FROM token_match('{TABLE}', 'body', '{query}', '{mode}'))"
        );
        assert_eq!(rows(&db, &function), want, "{function}");
    }
    // Beside a leaf on the column the table was created with: both files.
    assert_eq!(
        rows(
            &db,
            &format!(
                "SELECT title FROM {TABLE} WHERE text_match(title, 'rust') OR text_match(body, 'rust')"
            )
        ),
        vec!["rust one", "three"]
    );
    assert_eq!(
        rows(
            &db,
            &format!(
                "SELECT COUNT(*) FROM {TABLE} WHERE text_match(title, 'go') OR text_match(body, 'go')"
            )
        ),
        vec!["2"]
    );
    // Exact: nothing in the plan evaluates it.
    let plan = rows(
        &db,
        &format!(
            "EXPLAIN SELECT title FROM {TABLE} WHERE text_match(title, 'rust') OR text_match(body, 'rust')"
        ),
    );
    let physical: Vec<&String> = plan
        .iter()
        .filter(|r| r.starts_with("physical_plan"))
        .collect();
    assert!(!physical.is_empty(), "{plan:?}");
    assert!(
        physical.iter().all(|r| !r.contains("text_match")),
        "{plan:?}"
    );
}

/// Drop the text `column`, returning the index it had, to add it again with.
fn drop_column(db: &Connection, column: &str) -> ColumnIndex {
    let index = db
        .schema(TABLE)
        .expect("schema")
        .fields()
        .iter()
        .find(|field| field.name == column)
        .and_then(|field| field.index.clone())
        .expect("indexed column");
    db.apply_schema(
        TABLE,
        &SchemaPatch::new(vec![FieldPatch::named(column).dropped()]),
        None,
    )
    .expect("drop");
    index
}

/// Add the text `column` again, under `index`.
fn add_text_column(db: &Connection, column: &str, index: ColumnIndex) {
    db.apply_schema(
        TABLE,
        &SchemaPatch::new(vec![
            FieldPatch::named(column)
                .with_type(DataType::LargeUtf8)
                .with_index(index),
        ]),
        None,
    )
    .expect("add again");
}

/// A search on a column dropped and added again finds only rows written
/// after, in every shape SQL asks it, in memory and on disk.
/// - A file written before the drop keeps the dropped column's positional
///   index under the same name; one written while it was dropped has no
///   `title` at all. Both index `body`.
/// - Neither file's rows hold a value for the new column.
///
/// So only the row written after matches `title`, and no shape fails.
#[test]
fn a_search_on_a_column_added_again_finds_only_rows_written_after() {
    let dir = TempDir::new().expect("tempdir");
    for uri in ["memory://", dir.path().to_str().expect("utf8 path")] {
        let db = connect(uri).expect("connect");
        // Not `score`, which the search table functions also return.
        let schema = Arc::new(Schema::new(vec![
            Field::new("title", DataType::LargeUtf8, false),
            Field::new("body", DataType::LargeUtf8, false),
            Field::new("n", DataType::Int64, true),
        ]));
        let docs = db
            .create_table(
                TABLE,
                schema,
                IndexSpec::new()
                    .fts(FtsField::new("title").positions(true))
                    .fts("body"),
            )
            .expect("create");
        let append = |row: serde_json::Value| {
            docs.append_rows(&[row], None).expect("append");
        };
        append(serde_json::json!({"title": "pope one", "body": "x", "n": 1}));
        let index = drop_column(&db, "title");
        append(serde_json::json!({"body": "x", "n": 2}));
        add_text_column(&db, "title", index);
        append(serde_json::json!({"title": "pope two", "body": "y", "n": 3}));
        let token_match = |query: &str| {
            format!("_id IN (SELECT _id FROM token_match('{TABLE}', 'title', '{query}'))")
        };
        for filter in [
            "text_match(title, 'pope')".to_owned(),
            "text_match(title, '\"pope two\"')".to_owned(),
            "title ILIKE '%pope%'".to_owned(),
            "title LIKE '%pope%'".to_owned(),
            "title LIKE 'pope%'".to_owned(),
            "title = 'pope two'".to_owned(),
            "title IN ('pope one', 'pope two')".to_owned(),
            token_match("pope"),
            token_match("\"pope two\""),
        ] {
            let sql = format!("SELECT title FROM {TABLE} WHERE {filter}");
            assert_eq!(rows(&db, &sql), ["pope two"], "{uri}: {sql}");
        }
        let sql = format!(
            "SELECT title FROM bm25_search('{TABLE}', 'title', 'pope', 10) \
             WHERE title LIKE 'pope%'"
        );
        assert_eq!(rows(&db, &sql), ["pope two"], "{uri}: {sql}");
        let sql = format!("SELECT title FROM {TABLE} WHERE text_match(title, 'pope') LIMIT 5");
        assert_eq!(rows(&db, &sql), ["pope two"], "{uri}: {sql}");
        // `body` keeps every file, so `title`'s bound meets each of them.
        let sql =
            format!("SELECT n FROM {TABLE} WHERE title = 'pope two' OR body = 'x' ORDER BY n");
        assert_eq!(rows(&db, &sql), ["1", "2", "3"], "{uri}: {sql}");
        // A negated search answers as on a table that never dropped `title`,
        // whose first two rows hold a null title.
        let control = db
            .create_table(
                "control",
                Arc::new(Schema::new(vec![
                    Field::new("title", DataType::LargeUtf8, true),
                    Field::new("body", DataType::LargeUtf8, false),
                    Field::new("n", DataType::Int64, true),
                ])),
                IndexSpec::new()
                    .fts(FtsField::new("title").positions(true))
                    .fts("body"),
            )
            .expect("create control");
        control
            .append_rows(
                &[
                    serde_json::json!({"body": "x", "n": 1}),
                    serde_json::json!({"body": "x", "n": 2}),
                    serde_json::json!({"title": "pope two", "body": "y", "n": 3}),
                ],
                None,
            )
            .expect("append control");
        for filter in [
            "NOT text_match(title, 'pope')",
            "title NOT LIKE '%pope%'",
            "NOT (title ILIKE '%pope%' AND body = 'x')",
        ] {
            let sql = |table: &str| format!("SELECT n FROM {table} WHERE {filter} ORDER BY n");
            assert_eq!(
                rows(&db, &sql(TABLE)),
                rows(&db, &sql("control")),
                "{uri}: {filter}"
            );
        }
    }
}

/// A vector search filtered by text on a column dropped and added again
/// finds only rows written after.
/// - A file written before the drop keeps the dropped column's index under
///   the same name; one written while it was dropped has no `title`.
/// - The search asks, through `VectorFilter` and through SQL's
///   `vector_search ... WHERE`, for every row whose `title` holds `pope`.
///
/// So only the rows written after come back.
#[test]
fn a_vector_filter_on_a_column_added_again_finds_only_rows_written_after() {
    /// The narrowest vector dimension supported by the index.
    const DIM: usize = 16;
    /// Rows in each append.
    const ROWS: usize = 4;
    let db = connect("memory://").expect("connect");
    let item = Arc::new(Field::new("item", DataType::Float32, true));
    let docs = db
        .create_table(
            TABLE,
            Arc::new(Schema::new(vec![
                Field::new("title", DataType::LargeUtf8, false),
                Field::new(
                    "emb",
                    DataType::FixedSizeList(Arc::clone(&item), DIM as i32),
                    false,
                ),
            ])),
            IndexSpec::new()
                .fts("title")
                .vector("emb", DIM, Metric::L2Sq),
        )
        .expect("create");
    let append = |label: &str, seed: u64, with_title: bool| {
        let vectors = FixedSizeListArray::try_new(
            Arc::clone(&item),
            DIM as i32,
            Arc::new(Float32Array::from(distinct_unit_vectors(ROWS, DIM, seed))),
            None,
        )
        .expect("vectors");
        let names: Vec<String> = (0..ROWS).map(|r| format!("pope {label} {r}")).collect();
        let names: Vec<&str> = names.iter().map(String::as_str).collect();
        let mut columns: Vec<(&str, ArrayRef)> = vec![("emb", Arc::new(vectors))];
        if with_title {
            columns.push(("title", titles(&names)));
        }
        docs.append(&batch(columns), None).expect("append");
    };
    append("before", 1, true);
    let index = drop_column(&db, "title");
    append("dropped", 2, false);
    add_text_column(&db, "title", index);
    append("after", 3, true);
    let filter = VectorFilter {
        column: "title",
        query: "pope",
        mode: BoolMode::Or,
    };
    let hits = docs
        .vector_search("emb", &[1.0; DIM], 3 * ROWS, Some(filter), Some(&["title"]))
        .expect("search");
    let mut found: Vec<String> = Vec::new();
    for batch in &hits {
        let title = batch
            .column_by_name("title")
            .expect("title")
            .as_any()
            .downcast_ref::<LargeStringArray>()
            .expect("titles");
        found.extend((0..title.len()).map(|i| title.value(i).to_owned()));
    }
    found.sort();
    let expected: Vec<String> = (0..ROWS).map(|r| format!("pope after {r}")).collect();
    assert_eq!(found, expected);
    let query = vec!["1"; DIM].join(",");
    let sql = format!(
        "SELECT title FROM vector_search('{TABLE}', 'emb', '{query}', {}) \
         WHERE title LIKE 'pope%' ORDER BY title",
        3 * ROWS
    );
    assert_eq!(rows(&db, &sql), expected, "{sql}");
}

/// A file written before field ids still answers `text_match` by the
/// column's name.
/// - The fixture's three files, written by an engine that recorded no field
///   ids, index `title` with no id; every row holds `shared`.
/// - One row from the current engine adds a file whose index carries the id.
///
/// So every row is counted: the old files fall back to the name.
#[test]
fn a_text_match_on_a_file_written_before_field_ids_finds_its_rows_by_name() {
    let dir = TempDir::new().expect("tempdir");
    copy_dir_recursive(&old_format_fts_fixture(), dir.path());
    let (_storage, st) = open_old_format_fts_fixture(dir.path(), |o| o);
    let reader = st.reader().expect("reader");
    let fixture_rows = reader
        .token_match("title", "shared", BoolMode::Or)
        .expect("token_match")
        .len();
    drop(reader);
    let mut writer = st.writer().expect("writer");
    writer
        .append(&build_title_batch(&["shared fresh row"]))
        .expect("append");
    writer.commit().expect("commit");
    drop(writer);
    let batches = st
        .reader()
        .expect("reader")
        .query_sql("SELECT title FROM supertable WHERE text_match(title, 'shared')")
        .expect("sql");
    let found: usize = batches.iter().map(RecordBatch::num_rows).sum();
    assert!(fixture_rows > 0, "the fixture holds `shared`");
    assert_eq!(found, fixture_rows + 1);
}
