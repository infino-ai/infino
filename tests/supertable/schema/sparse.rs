// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! A superfile stores the columns its rows fill. On a wide, sparse table —
//! thousands of nullable columns, each row setting a few — a write stores
//! and describes only the columns it sets, a column it leaves out reads
//! as null, pruning treats a file without a column as null throughout, a
//! merge stores the union of what its inputs hold, and what the table
//! records per superfile follows the columns written, not the width.

use std::{collections::HashSet, fs, path::Path, sync::Arc};

use arrow::{array::AsArray, compute::cast};
use arrow_array::{
    Array, ArrayRef, FixedSizeListArray, Float32Array, Int64Array, LargeStringArray, RecordBatch,
    RecordBatchIterator,
};
use arrow_schema::{DataType, Field, Schema};
use datafusion::prelude::{col, lit};
use infino::{
    Analyzer, Bm25SearchOptions, BoolMode, ColumnIndex, CompactionSettings, Connection, FieldPatch,
    FtsField, IndexSpec, Metric, OptimizeOptions, SchemaPatch, Supertable, connect,
};
use tempfile::TempDir;

use crate::upgrade_fixture::{
    TABLE as UPGRADE_TABLE, duplicate_vector_region_key, edit_superfiles, lower_recorded_revisions,
    upgrade_only,
};

const TABLE: &str = "wide";
/// Columns of the wide table.
const WIDTH: usize = 2_000;
/// Columns one write fills.
const FILLED: usize = 50;
/// Rows of one write.
const ROWS: usize = 100;
/// Hits a BM25 search asks for: more than the rows of any test table.
const BM25_K: usize = 1_000;
/// Small enough that the test's superfiles merge.
const COMPACT_TARGET_MB: u64 = 1;
const COMPACT_MIN_FILL_PERCENT: u8 = 1;
/// Writes in the manifest-growth comparison.
const GROWTH_WRITES: usize = 4;
/// Bytes one write's records may differ by between two tables of the same rows: the clock and
/// the random writer id in each `_id` move its id page by a few, tens at most over four writes.
const ID_DRIFT_PER_WRITE: u64 = 64;
/// Writes the upgrade fixture makes before it is edited stale.
const UPGRADE_WRITES: usize = 3;
/// Dimension of the vector table's embedding column.
const DIM: usize = 16;
/// The vector table's embedding column.
const EMBEDDING: &str = "emb";
/// Neighbours a vector search asks for.
const VECTOR_K: usize = 5;
/// The vector table's nullable columns: fewer than the plain table's, so
/// the vector index build stays quick.
const VECTOR_TABLE_WIDTH: usize = 400;

/// Where the table keeps its manifest parts, one per commit.
const MANIFEST_PARTS_DIR: &str = "manifest-parts";
/// Where the table keeps the per-superfile summaries a part points at.
const MANIFEST_SUMMARIES_DIR: &str = "manifest-summaries";

fn column(i: usize) -> String {
    format!("c{i:04}")
}

fn wide_schema(width: usize) -> Arc<Schema> {
    Arc::new(Schema::new(
        (0..width)
            .map(|i| Field::new(column(i), DataType::LargeUtf8, true))
            .collect::<Vec<_>>(),
    ))
}

/// `ROWS` rows over every column of `schema`, setting `value` in the
/// columns `filled` names (every row) and null in every other.
fn rows_setting(schema: &Arc<Schema>, filled: &[usize], value: &str) -> RecordBatch {
    let set: HashSet<String> = filled.iter().map(|&i| column(i)).collect();
    let columns: Vec<ArrayRef> = schema
        .fields()
        .iter()
        .map(|f| -> ArrayRef {
            match set.contains(f.name()) {
                true => Arc::new(LargeStringArray::from(vec![Some(value); ROWS])),
                false => Arc::new(LargeStringArray::from(vec![None::<&str>; ROWS])),
            }
        })
        .collect();
    RecordBatch::try_new(Arc::clone(schema), columns).expect("batch")
}

fn table(dir: &TempDir, width: usize) -> (Connection, Supertable) {
    let db = connect(dir.path().to_str().expect("utf8")).expect("connect");
    let t = db
        .create_table(TABLE, wide_schema(width), IndexSpec::new())
        .expect("create");
    (db, t)
}

/// The names of the columns each live superfile records it holds, the id
/// column aside, in manifest order.
fn stored_columns(t: &Supertable) -> Vec<HashSet<String>> {
    let reader = t.local_handle().reader().expect("reader");
    reader
        .manifest()
        .get_all_superfiles()
        .iter()
        .map(|entry| {
            entry
                .physical_schema
                .as_ref()
                .expect("a new file records its columns")
                .columns()
                .iter()
                .map(|c| c.name.clone())
                .filter(|name| name.starts_with('c'))
                .collect()
        })
        .collect()
}

/// [`stored_columns`] as sorted name lists, in sorted order: the files' shapes, whatever
/// order the manifest lists them in.
fn stored_shapes(t: &Supertable) -> Vec<Vec<String>> {
    let mut shapes: Vec<Vec<String>> = stored_columns(t)
        .into_iter()
        .map(|stored| {
            let mut names: Vec<String> = stored.into_iter().collect();
            names.sort();
            names
        })
        .collect();
    shapes.sort();
    shapes
}

/// Sorted owned copies of `names`, as one entry of [`stored_shapes`].
fn shape(names: &[&String]) -> Vec<String> {
    let mut shape: Vec<String> = names.iter().map(|name| name.to_string()).collect();
    shape.sort();
    shape
}

/// Stats each live superfile records, by column count.
fn stat_columns(t: &Supertable) -> Vec<usize> {
    let reader = t.local_handle().reader().expect("reader");
    reader
        .manifest()
        .get_all_superfiles()
        .iter()
        .map(|entry| entry.scalar_stats.columns().len())
        .collect()
}

fn count(db: &Connection, sql: &str) -> i64 {
    let batches = db.query_sql(sql).expect("query");
    let total = batches[0]
        .column(0)
        .as_any()
        .downcast_ref::<Int64Array>()
        .expect("count");
    total.value(0)
}

/// Bytes of the files under `dir` whose path passes `keep`, recursively.
fn bytes_under(dir: &Path, keep: &dyn Fn(&str) -> bool) -> u64 {
    fs::read_dir(dir)
        .expect("read dir")
        .flatten()
        .map(|e| {
            let path = e.path();
            if path.is_dir() {
                bytes_under(&path, keep)
            } else if keep(&path.to_string_lossy()) {
                e.metadata().map(|m| m.len()).unwrap_or(0)
            } else {
                0
            }
        })
        .sum()
}

/// Bytes of what the table records per superfile — its manifest parts and
/// their summaries — and of the superfiles themselves.
fn per_superfile_bytes(dir: &Path) -> (u64, u64) {
    let records = bytes_under(dir, &|p| {
        p.contains(MANIFEST_PARTS_DIR) || p.contains(MANIFEST_SUMMARIES_DIR)
    });
    let superfiles = bytes_under(dir, &|p| p.ends_with(".sf.parquet"));
    (records, superfiles)
}

#[test]
fn a_write_stores_only_the_columns_its_rows_fill() {
    let dir = TempDir::new().expect("tempdir");
    let (db, t) = table(&dir, WIDTH);
    let filled: Vec<usize> = (0..FILLED).map(|i| i * (WIDTH / FILLED)).collect();
    t.append(&rows_setting(&t.schema(), &filled, "x"), None)
        .expect("append");

    let want: HashSet<String> = filled.iter().map(|&i| column(i)).collect();
    for stored in stored_columns(&t) {
        assert_eq!(stored, want, "a file stores the columns its rows set");
    }
    for stats in stat_columns(&t) {
        // The filled columns and the id column.
        assert_eq!(stats, FILLED + 1, "stats only for what the file stores");
    }
    // A column no row set reads null in every row; one that was set reads
    // its value.
    let unfilled = column(1);
    assert_eq!(
        count(
            &db,
            &format!("SELECT count(*) FROM {TABLE} WHERE {unfilled} IS NULL")
        ),
        ROWS as i64
    );
    assert_eq!(
        count(&db, &format!("SELECT count({unfilled}) FROM {TABLE}")),
        0
    );
    assert_eq!(
        count(
            &db,
            &format!("SELECT count(*) FROM {TABLE} WHERE {} = 'x'", column(0))
        ),
        ROWS as i64
    );
}

/// Two writes setting disjoint columns: `=` and `IS NOT NULL` on a column
/// find only the rows of the write that set it, `IS NULL` finds the rest,
/// before and after a merge, and the merged file stores the union.
#[test]
fn files_of_disjoint_columns_answer_and_merge_into_their_union() {
    let dir = TempDir::new().expect("tempdir");
    let (db, t) = table(&dir, WIDTH);
    let schema = t.schema();
    let (a, b) = (column(10), column(20));
    t.append(&rows_setting(&schema, &[10], "a"), None)
        .expect("append a");
    t.append(&rows_setting(&schema, &[20], "b"), None)
        .expect("append b");

    let answers = |db: &Connection| {
        [
            count(db, &format!("SELECT count(*) FROM {TABLE} WHERE {a} = 'a'")),
            count(
                db,
                &format!("SELECT count(*) FROM {TABLE} WHERE {a} IS NULL"),
            ),
            count(
                db,
                &format!("SELECT count(*) FROM {TABLE} WHERE {a} IS NOT NULL"),
            ),
            count(db, &format!("SELECT count(*) FROM {TABLE} WHERE {b} = 'a'")),
            count(
                db,
                &format!("SELECT count(*) FROM {TABLE} WHERE {b} IS NULL"),
            ),
            count(
                db,
                &format!("SELECT count(*) FROM {TABLE} WHERE {a} IS NULL AND {b} IS NULL"),
            ),
        ]
    };
    let rows = ROWS as i64;
    let expected = [rows, rows, rows, 0, rows, 0];
    assert_eq!(answers(&db), expected);

    t.optimize(&OptimizeOptions::compact(CompactionSettings {
        target_superfile_size_mb: COMPACT_TARGET_MB,
        min_fill_percent: COMPACT_MIN_FILL_PERCENT,
        min_superfiles_for_merge: 2,
        ..CompactionSettings::default()
    }))
    .expect("compact");
    let stored = stored_columns(&t);
    assert_eq!(stored.len(), 1, "the two files merged");
    assert_eq!(stored[0], HashSet::from([a.clone(), b.clone()]));
    assert_eq!(answers(&db), expected);
}

/// Columns of the indexed table: every one has a full-text index, as an
/// OpenSearch mapping gives each keyword field one.
const INDEXED_WIDTH: usize = 200;
/// The indexed table's one column under the standard analyzer; the rest take
/// the keyword analyzer.
const TEXT_COLUMN: usize = 30;

fn indexed_spec() -> IndexSpec {
    let mut spec = IndexSpec::new();
    for i in 0..INDEXED_WIDTH {
        let field = FtsField::new(column(i));
        spec = spec.fts(match i {
            TEXT_COLUMN => field,
            _ => field.analyzer("keyword"),
        });
    }
    spec
}

fn indexed_table(dir: &TempDir) -> (Connection, Supertable) {
    let db = connect(dir.path().to_str().expect("utf8")).expect("connect");
    let t = db
        .create_table(TABLE, wide_schema(INDEXED_WIDTH), indexed_spec())
        .expect("create");
    (db, t)
}

/// The indexed sparse table with an IVF-mergeable vector column, so a merge
/// re-encodes through `merge_rows_to` rather than the FTS carry path.
fn indexed_vector_table(dir: &TempDir) -> (Connection, Supertable) {
    let db = connect(dir.path().to_str().expect("utf8")).expect("connect");
    let item = Arc::new(Field::new("item", DataType::Float32, true));
    let mut fields = vec![Field::new(
        EMBEDDING,
        DataType::FixedSizeList(item, DIM as i32),
        false,
    )];
    fields.extend((0..INDEXED_WIDTH).map(|i| Field::new(column(i), DataType::LargeUtf8, true)));
    let spec = indexed_spec().vector(EMBEDDING, DIM, Metric::Cosine);
    let t = db
        .create_table(TABLE, Arc::new(Schema::new(fields)), spec)
        .expect("create");
    (db, t)
}

/// A full-text column a write leaves null in every row is left out of the
/// file's body like any other, its rows empty documents of the file's index:
/// equality, `IN`, a search and the null checks answer as before and after a
/// merge, and the merged file stores the union of what its inputs set.
#[test]
fn a_write_leaves_out_the_indexed_columns_its_rows_do_not_fill() {
    let dir = TempDir::new().expect("tempdir");
    let (db, t) = indexed_table(&dir);
    let schema = t.schema();
    let (a, b, text) = (column(10), column(20), column(TEXT_COLUMN));
    t.append(&rows_setting(&schema, &[10, TEXT_COLUMN], "a"), None)
        .expect("append a");
    t.append(&rows_setting(&schema, &[20], "b"), None)
        .expect("append b");
    assert_eq!(
        stored_columns(&t),
        vec![
            HashSet::from([a.clone(), text.clone()]),
            HashSet::from([b.clone()])
        ],
        "each file stores the indexed columns its rows set"
    );

    let rows = ROWS as i64;
    let answers = |db: &Connection| {
        [
            count(db, &format!("SELECT count(*) FROM {TABLE} WHERE {a} = 'a'")),
            count(
                db,
                &format!("SELECT count(*) FROM {TABLE} WHERE {a} IN ('a', 'b')"),
            ),
            count(db, &format!("SELECT count(*) FROM {TABLE} WHERE {b} = 'b'")),
            count(db, &format!("SELECT count(*) FROM {TABLE} WHERE {b} = 'a'")),
            count(
                db,
                &format!("SELECT count(*) FROM {TABLE} WHERE {a} IS NULL"),
            ),
            count(db, &format!("SELECT count({b}) FROM {TABLE}")),
            count(
                db,
                &format!("SELECT count(*) FROM bm25_search('{TABLE}', '{text}', 'a', 1000)"),
            ),
            count(
                db,
                &format!(
                    "SELECT count(*) FROM {TABLE} WHERE {} IS NOT NULL",
                    column(5)
                ),
            ),
        ]
    };
    let expected = [rows, rows, rows, 0, rows, rows, rows, 0];
    assert_eq!(answers(&db), expected);

    t.optimize(&OptimizeOptions::compact(CompactionSettings {
        target_superfile_size_mb: COMPACT_TARGET_MB,
        min_fill_percent: COMPACT_MIN_FILL_PERCENT,
        min_superfiles_for_merge: 2,
        ..CompactionSettings::default()
    }))
    .expect("compact");
    let stored = stored_columns(&t);
    assert_eq!(stored.len(), 1, "the two files merged");
    assert_eq!(
        stored[0],
        HashSet::from([a.clone(), b.clone(), text.clone()])
    );
    assert_eq!(answers(&db), expected);
}

/// The `_id`s of every row in `batches`, as text, sorted.
fn ids_of(batches: &[RecordBatch]) -> Vec<String> {
    let mut ids = ids_in_order(batches);
    ids.sort();
    ids
}

/// The `_id`s `sql` selects, sorted.
fn ids(db: &Connection, sql: &str) -> Vec<String> {
    ids_of(&db.query_sql(sql).expect("query"))
}

/// Each row `bm25_search` returns for `query` over `column`, as its `_id`
/// and score, sorted by `_id`: the scores as well as the rows.
fn scored(t: &Supertable, column: &str, query: &str) -> Vec<(String, f32)> {
    let batches = t
        .bm25_search(
            column,
            query,
            BM25_K,
            Bm25SearchOptions::new(),
            Some(&["_id", "score"][..]),
        )
        .expect("bm25_search");
    let ids = ids_in_order(&batches);
    let scores = batches.iter().flat_map(|batch| {
        let score = cast(
            batch.column_by_name("score").expect("a score column"),
            &DataType::Float32,
        )
        .expect("score as f32");
        score
            .as_any()
            .downcast_ref::<Float32Array>()
            .expect("f32 scores")
            .values()
            .to_vec()
    });
    let mut rows: Vec<(String, f32)> = ids.into_iter().zip(scores).collect();
    rows.sort_by(|a, b| a.0.cmp(&b.0));
    rows
}

/// The `_id`s of every row in `batches`, as text, in the order returned.
fn ids_in_order(batches: &[RecordBatch]) -> Vec<String> {
    batches
        .iter()
        .flat_map(|batch| {
            let id = batch.column_by_name("_id").expect("an _id column");
            let text = cast(id, &DataType::Utf8).expect("_id as text");
            text.as_string::<i32>()
                .iter()
                .map(|id| id.expect("an _id").to_string())
                .collect::<Vec<_>>()
        })
        .collect()
}

/// Compacts `t`'s files into one.
fn compact(t: &Supertable) {
    t.optimize(&OptimizeOptions::compact(CompactionSettings {
        target_superfile_size_mb: COMPACT_TARGET_MB,
        min_fill_percent: COMPACT_MIN_FILL_PERCENT,
        min_superfiles_for_merge: 2,
        ..CompactionSettings::default()
    }))
    .expect("compact");
    assert_eq!(stored_columns(t).len(), 1, "the files merged");
}

/// Every search on a full-text column a file leaves out answers by the rows
/// that hold it, and returns the same rows after that file merges with one
/// that stores the column: a merge carries each row's postings to the row
/// it becomes, never to another's.
#[test]
fn a_merge_of_a_storing_and_an_omitting_file_keeps_each_rows_matches() {
    let dir = TempDir::new().expect("tempdir");
    let (db, t) = indexed_table(&dir);
    let schema = t.schema();
    let (a, b, text) = (column(10), column(20), column(TEXT_COLUMN));
    t.append(&rows_setting(&schema, &[10, TEXT_COLUMN], "a"), None)
        .expect("append a");
    t.append(&rows_setting(&schema, &[20], "b"), None)
        .expect("append b");
    assert_eq!(
        stored_shapes(&t),
        vec![shape(&[&a, &text]), shape(&[&b])],
        "each file stores only the indexed columns its rows set"
    );

    let answers = |db: &Connection, t: &Supertable| -> Vec<Vec<String>> {
        let only_id = Some(&["_id"][..]);
        vec![
            ids(db, &format!("SELECT _id FROM {TABLE} WHERE {a} = 'a'")),
            ids(db, &format!("SELECT _id FROM {TABLE} WHERE {b} = 'b'")),
            ids(db, &format!("SELECT _id FROM {TABLE} WHERE {b} IS NULL")),
            ids(
                db,
                &format!("SELECT _id FROM {TABLE} WHERE NOT ({b} = 'b')"),
            ),
            ids(
                db,
                &format!("SELECT _id FROM {TABLE} WHERE text_match({text}, 'a')"),
            ),
            ids(
                db,
                &format!("SELECT _id FROM bm25_search('{TABLE}', '{text}', 'a', 1000)"),
            ),
            ids_of(
                &t.token_match(&b, "b", BoolMode::Or, only_id)
                    .expect("token_match"),
            ),
            ids_of(&t.exact_match(&a, "a", only_id).expect("exact_match")),
            ids_of(&t.exact_match(&b, "a", only_id).expect("exact_match")),
            ids_of(
                &t.bm25_search(&b, "b", 1000, Bm25SearchOptions::new(), only_id)
                    .expect("bm25_search"),
            ),
        ]
    };
    let before = answers(&db, &t);
    let scores_before = [scored(&t, &text, "a"), scored(&t, &b, "b")];
    assert_eq!(
        scores_before.iter().map(Vec::len).collect::<Vec<_>>(),
        vec![ROWS, ROWS]
    );
    let (in_a, in_b) = (&before[0], &before[1]);
    assert_eq!((in_a.len(), in_b.len()), (ROWS, ROWS));
    assert!(
        in_a.iter().all(|id| !in_b.contains(id)),
        "the writes' rows differ"
    );
    assert_eq!(
        before,
        vec![
            in_a.clone(),
            in_b.clone(),
            in_a.clone(),
            Vec::new(),
            in_a.clone(),
            in_a.clone(),
            in_b.clone(),
            in_a.clone(),
            Vec::new(),
            in_b.clone(),
        ]
    );

    compact(&t);
    assert_eq!(stored_shapes(&t), vec![shape(&[&a, &b, &text])]);
    assert_eq!(answers(&db, &t), before);
    assert_eq!(
        [scored(&t, &text, "a"), scored(&t, &b, "b")],
        scores_before,
        "each row scores as it did before the merge"
    );
}

/// An update that sets a full-text column the updated rows' file leaves
/// out writes the column into the replacement rows: a search finds them
/// by the new value before and after they merge with the rest.
#[test]
fn an_update_that_sets_an_omitted_indexed_column_is_found_by_it() {
    let dir = TempDir::new().expect("tempdir");
    let (db, t) = indexed_table(&dir);
    let schema = t.schema();
    let (a, b) = (column(10), column(20));
    t.append(&rows_setting(&schema, &[10], "a"), None)
        .expect("append a");
    t.append(&rows_setting(&schema, &[20], "b"), None)
        .expect("append b");
    let stats = t
        .update(
            col(a.as_str()).eq(lit("a")),
            &rows_setting(&schema, &[10, 20], "u"),
        )
        .expect("update");
    assert_eq!(stats.matched(), ROWS);
    assert_eq!(
        stored_shapes(&t),
        vec![shape(&[&a]), shape(&[&a, &b]), shape(&[&b])],
        "the replacement rows store both columns they set, the others theirs"
    );

    let answers = |db: &Connection| {
        [
            count(db, &format!("SELECT count(*) FROM {TABLE} WHERE {b} = 'u'")),
            count(db, &format!("SELECT count(*) FROM {TABLE} WHERE {b} = 'b'")),
            count(db, &format!("SELECT count(*) FROM {TABLE} WHERE {a} = 'a'")),
            count(
                db,
                &format!("SELECT count(*) FROM {TABLE} WHERE {b} IS NULL"),
            ),
        ]
    };
    let rows = ROWS as i64;
    assert_eq!(answers(&db), [rows, rows, 0, 0]);
    compact(&t);
    assert_eq!(stored_shapes(&t), vec![shape(&[&a, &b])]);
    assert_eq!(answers(&db), [rows, rows, 0, 0]);
}

/// A merge that re-analyzes indexes the columns its inputs leave null in
/// every row as empty documents too. The table gains an indexed column
/// after its files are written, so compacting them must re-analyze: the
/// merged file still stores only the columns the rows set, and a search and
/// the null checks see every row.
#[test]
fn a_reanalyzing_merge_records_the_indexed_columns_its_rows_do_not_fill() {
    let dir = TempDir::new().expect("tempdir");
    let (db, t) = indexed_vector_table(&dir);
    let schema = t.schema();
    let (a, b, text) = (column(10), column(20), column(TEXT_COLUMN));
    t.append(&vector_rows_setting(&schema, &[10, TEXT_COLUMN], "a"), None)
        .expect("append a");
    t.append(&vector_rows_setting(&schema, &[20], "b"), None)
        .expect("append b");

    let late = column(INDEXED_WIDTH);
    db.apply_schema(
        TABLE,
        &SchemaPatch::new(vec![
            FieldPatch::named(&late)
                .with_type(DataType::LargeUtf8)
                .with_index(ColumnIndex::fts(Analyzer::Keyword)),
        ]),
        None,
    )
    .expect("add an indexed column");
    let t = db.open_table(TABLE).expect("open the widened table");

    t.optimize(&OptimizeOptions::compact(CompactionSettings {
        target_superfile_size_mb: COMPACT_TARGET_MB,
        min_fill_percent: COMPACT_MIN_FILL_PERCENT,
        min_superfiles_for_merge: 2,
        ..CompactionSettings::default()
    }))
    .expect("compact");

    let stored = stored_columns(&t);
    assert_eq!(stored.len(), 1, "the two files merged");
    assert_eq!(
        stored[0],
        HashSet::from([a.clone(), b.clone(), text.clone()])
    );

    let reader = t.local_handle().reader().expect("reader");
    let entries = reader.manifest().get_all_superfiles();
    assert_eq!(entries.len(), 1, "the two files merged");
    let file = reader
        .open_superfile(&entries[0])
        .expect("open merged superfile");
    assert!(file.vec().is_some(), "the merge kept the vector index");
    let fts = file.fts().expect("merged full-text index");
    for column in [column(5), late.clone()] {
        assert_eq!(
            fts.column_doc_lengths(&column).expect("stored doc lengths"),
            vec![0; 2 * ROWS],
            "{column} counts every row as an empty document"
        );
    }

    let rows = ROWS as i64;
    assert_eq!(
        [
            count(
                &db,
                &format!("SELECT count(*) FROM {TABLE} WHERE {a} IS NULL")
            ),
            count(
                &db,
                &format!("SELECT count(*) FROM {TABLE} WHERE {b} IS NULL")
            ),
            count(
                &db,
                &format!("SELECT count(*) FROM {TABLE} WHERE {late} IS NULL")
            ),
            count(
                &db,
                &format!("SELECT count(*) FROM bm25_search('{TABLE}', '{text}', 'a', 1000)")
            ),
            count(
                &db,
                &format!("SELECT count(*) FROM bm25_search('{TABLE}', '{late}', 'x', 1000)")
            ),
        ],
        [rows, rows, 2 * rows, rows, 0]
    );
}

/// An upgrade that re-analyzes a file leaving an indexed column null in every row
/// repairs it: the column stays in the index as one empty document per row,
/// the body keeps the columns the rows fill, and the table reads and
/// searches after the repair.
#[test]
fn an_upgrade_repairs_a_file_that_leaves_an_indexed_column_null() {
    let dir = TempDir::new().expect("tempdir");
    let db = connect(dir.path().to_str().expect("utf8")).expect("connect");
    let t = db
        .create_table(UPGRADE_TABLE, wide_schema(INDEXED_WIDTH), indexed_spec())
        .expect("create");
    let schema = t.schema();
    let (filled, text, empty) = (column(10), column(TEXT_COLUMN), column(20));
    for _ in 0..UPGRADE_WRITES {
        t.append(&rows_setting(&schema, &[10, TEXT_COLUMN], "a"), None)
            .expect("append");
    }
    let files = stored_columns(&t);
    assert!(files.len() >= UPGRADE_WRITES, "the fixture wrote {files:?}");
    for stored in &files {
        assert_eq!(stored, &HashSet::from([filled.clone(), text.clone()]));
    }

    edit_superfiles(dir.path(), lower_recorded_revisions);
    let t = db.open_table(UPGRADE_TABLE).expect("reopen");
    let stale = t
        .optimize_status(&upgrade_only(true))
        .expect("assess the stale table");
    assert_eq!(stale.needing_upgrade, files.len(), "{stale:?}");
    assert!(stale.unrepairable_columns.is_empty(), "{stale:?}");
    t.optimize(&upgrade_only(true))
        .expect("repair a file whose indexed column is null throughout");
    assert!(
        t.optimize_status(&upgrade_only(true))
            .expect("assess the repaired table")
            .is_current()
    );

    let rows = UPGRADE_WRITES as i64 * ROWS as i64;
    assert_eq!(
        count(
            &db,
            &format!("SELECT count(*) FROM {UPGRADE_TABLE} WHERE {empty} IS NULL")
        ),
        rows
    );
    assert_eq!(
        count(
            &db,
            &format!("SELECT count(*) FROM bm25_search('{UPGRADE_TABLE}', '{text}', 'a', 1000)")
        ),
        rows
    );
    for stored in stored_columns(&t) {
        assert_eq!(stored, HashSet::from([filled.clone(), text.clone()]));
    }
}

/// What a write costs per superfile follows the columns it sets, not how
/// wide the table is: the same rows written to a table forty times wider
/// make superfiles, manifest parts and summaries of the same size, but for
/// the few bytes the clock and writer id in each `_id` move.
#[test]
fn what_a_write_records_follows_its_columns_not_the_width() {
    let filled: Vec<usize> = (0..FILLED).collect();
    let growth = |width: usize| -> (u64, u64) {
        let dir = TempDir::new().expect("tempdir");
        let (_db, t) = table(&dir, width);
        let schema = t.schema();
        t.append(&rows_setting(&schema, &filled, "x"), None)
            .expect("first append");
        let (records, superfiles) = per_superfile_bytes(dir.path());
        for _ in 0..GROWTH_WRITES {
            t.append(&rows_setting(&schema, &filled, "x"), None)
                .expect("append");
        }
        let (records_after, superfiles_after) = per_superfile_bytes(dir.path());
        (records_after - records, superfiles_after - superfiles)
    };
    let narrow = growth(FILLED);
    let wide = growth(WIDTH);
    assert!(
        narrow.0 > 0 && narrow.1 > 0,
        "the writes recorded something"
    );
    // Far below what a record sized by the table's width adds: a bit for each of its columns
    // is 250 bytes a write.
    let leeway = ID_DRIFT_PER_WRITE * GROWTH_WRITES as u64;
    for (what, wide, narrow) in [
        ("manifest records", wide.0, narrow.0),
        ("superfile bytes", wide.1, narrow.1),
    ] {
        assert!(
            wide.abs_diff(narrow) < leeway,
            "{what} over {GROWTH_WRITES} writes: wide {wide}, narrow {narrow}"
        );
    }
}

/// Row `row`'s embedding in [`vector_rows_setting`].
fn embedding_of(row: usize) -> Vec<f32> {
    (row * DIM..(row + 1) * DIM)
        .map(|i| ((i * 7919) % 101) as f32 / 101.0 + 0.01)
        .collect()
}

/// `ROWS` rows over `schema`: the embedding set in every row, `value` in the
/// columns `filled` names and null in every other.
fn vector_rows_setting(schema: &Arc<Schema>, filled: &[usize], value: &str) -> RecordBatch {
    let set: HashSet<String> = filled.iter().map(|&i| column(i)).collect();
    let columns: Vec<ArrayRef> = schema
        .fields()
        .iter()
        .map(|f| -> ArrayRef {
            if f.name() == EMBEDDING {
                let values: Vec<f32> = (0..ROWS).flat_map(embedding_of).collect();
                let item = Arc::new(Field::new("item", DataType::Float32, true));
                return Arc::new(
                    FixedSizeListArray::try_new(
                        item,
                        DIM as i32,
                        Arc::new(Float32Array::from(values)),
                        None,
                    )
                    .expect("embeddings"),
                );
            }
            match set.contains(f.name()) {
                true => Arc::new(LargeStringArray::from(vec![Some(value); ROWS])),
                false => Arc::new(LargeStringArray::from(vec![None::<&str>; ROWS])),
            }
        })
        .collect();
    RecordBatch::try_new(Arc::clone(schema), columns).expect("batch")
}

/// A table with a vector index commits through the cell-packed build; a
/// write to it stores the columns its rows fill there too, reads an unset
/// column as null, and still finds its rows by vector.
#[test]
fn a_vector_table_write_stores_only_the_columns_its_rows_fill() {
    let dir = TempDir::new().expect("tempdir");
    let db = connect(dir.path().to_str().expect("utf8")).expect("connect");
    let item = Arc::new(Field::new("item", DataType::Float32, true));
    let mut fields = vec![Field::new(
        EMBEDDING,
        DataType::FixedSizeList(item, DIM as i32),
        false,
    )];
    fields
        .extend((0..VECTOR_TABLE_WIDTH).map(|i| Field::new(column(i), DataType::LargeUtf8, true)));
    let t = db
        .create_table(
            TABLE,
            Arc::new(Schema::new(fields)),
            IndexSpec::new().vector(EMBEDDING, DIM, Metric::Cosine),
        )
        .expect("create");
    let filled: Vec<usize> = (0..FILLED)
        .map(|i| i * (VECTOR_TABLE_WIDTH / FILLED))
        .collect();
    t.append(&vector_rows_setting(&t.schema(), &filled, "x"), None)
        .expect("append");

    let want: HashSet<String> = filled.iter().map(|&i| column(i)).collect();
    let stored = stored_columns(&t);
    assert!(!stored.is_empty(), "the write made superfiles");
    for columns in stored {
        assert_eq!(columns, want, "a file stores the columns its rows set");
    }
    for stats in stat_columns(&t) {
        assert!(
            stats <= FILLED + 1,
            "stats only for what the file stores, not {stats}"
        );
    }
    let unfilled = column(1);
    assert_eq!(
        count(
            &db,
            &format!("SELECT count(*) FROM {TABLE} WHERE {unfilled} IS NULL")
        ),
        ROWS as i64
    );
    assert_eq!(
        count(
            &db,
            &format!("SELECT count(*) FROM {TABLE} WHERE {} = 'x'", column(0))
        ),
        ROWS as i64
    );

    // A vector search projecting a column the write set and one it left
    // out reads the first and nulls for the second.
    let (set, unset) = (column(filled[0]), column(1));
    for (sql, want) in [
        (
            format!("SELECT count(*) FROM {TABLE} WHERE {set} IS NOT NULL"),
            ROWS as i64,
        ),
        (
            format!("SELECT count(*) FROM {TABLE} WHERE {unset} IS NOT NULL"),
            0,
        ),
        (
            format!("SELECT count(*) FROM {TABLE} WHERE {unset} = 'x'"),
            0,
        ),
    ] {
        assert_eq!(count(&db, &sql), want, "{sql}");
    }
    let hits = t
        .vector_search(
            EMBEDDING,
            &embedding_of(0),
            VECTOR_K,
            None,
            Some(&[set.as_str(), unset.as_str()]),
        )
        .expect("vector search");
    let found: usize = hits.iter().map(RecordBatch::num_rows).sum();
    assert_eq!(found, VECTOR_K, "the search finds its neighbours");
    for batch in &hits {
        let read = batch
            .column(0)
            .as_any()
            .downcast_ref::<LargeStringArray>()
            .expect("a string column");
        assert!(read.iter().all(|v| v == Some("x")), "the set column reads");
        assert_eq!(
            batch.column(1).null_count(),
            batch.num_rows(),
            "the unset column reads null"
        );
    }
}

/// An update writes its replacement rows as an append writes rows: the
/// replacement superfile stores the columns they fill.
#[test]
fn an_update_stores_only_the_columns_its_rows_fill() {
    let dir = TempDir::new().expect("tempdir");
    let (db, t) = table(&dir, WIDTH);
    let schema = t.schema();
    t.append(&rows_setting(&schema, &[0, 1, 2], "x"), None)
        .expect("append");
    let stats = t
        .update(
            col(column(0)).eq(lit("x")),
            &rows_setting(&schema, &[7], "y"),
        )
        .expect("update");
    assert_eq!(stats.matched(), ROWS);

    let replaced = HashSet::from([column(7)]);
    assert!(
        stored_columns(&t).contains(&replaced),
        "the replacement stores only the column its rows set"
    );
    assert_eq!(
        count(
            &db,
            &format!("SELECT count(*) FROM {TABLE} WHERE {} = 'y'", column(7))
        ),
        ROWS as i64
    );
    assert_eq!(
        count(
            &db,
            &format!("SELECT count(*) FROM {TABLE} WHERE {} IS NULL", column(0))
        ),
        ROWS as i64
    );
}

/// A bulk load stores the columns its rows fill, as an append does.
#[test]
fn a_bulk_load_stores_only_the_columns_its_rows_fill() {
    let dir = TempDir::new().expect("tempdir");
    let (db, t) = table(&dir, WIDTH);
    let schema = t.schema();
    let filled: Vec<usize> = (0..FILLED).map(|i| i * (WIDTH / FILLED)).collect();
    let rows = rows_setting(&schema, &filled, "x");
    let reader = RecordBatchIterator::new(vec![Ok(rows)], Arc::clone(&schema));
    assert_eq!(t.hydrate(reader, ROWS).expect("bulk load"), ROWS);

    let want: HashSet<String> = filled.iter().map(|&i| column(i)).collect();
    for stored in stored_columns(&t) {
        assert_eq!(stored, want, "a file stores the columns its rows set");
    }
    for stats in stat_columns(&t) {
        assert_eq!(stats, FILLED + 1, "stats only for what the file stores");
    }
    assert_eq!(
        count(
            &db,
            &format!("SELECT count(*) FROM {TABLE} WHERE {} IS NULL", column(1))
        ),
        ROWS as i64
    );
}

/// The text of every row `sql` returns, each row's columns joined by `|`,
/// NULL as `null`, in the order the statement returns them.
fn rows_text(db: &Connection, sql: &str) -> Vec<String> {
    let batches = db.query_sql(sql).expect("query");
    let mut out = Vec::new();
    for batch in &batches {
        let columns: Vec<ArrayRef> = batch
            .columns()
            .iter()
            .map(|c| cast(c, &DataType::Utf8).expect("as text"))
            .collect();
        for row in 0..batch.num_rows() {
            let cells: Vec<String> = columns
                .iter()
                .map(|c| match c.is_null(row) {
                    true => "null".to_string(),
                    false => c.as_string::<i32>().value(row).to_string(),
                })
                .collect();
            out.push(cells.join("|"));
        }
    }
    out
}

/// Grouping, ordering and the aggregates answered from statistics or term
/// counts see a column a file leaves out as null in every row of it, and
/// skip the rows a delete took, before and after the files merge.
#[test]
fn aggregates_over_a_left_out_column_skip_deleted_rows() {
    let dir = TempDir::new().expect("tempdir");
    let (db, t) = indexed_table(&dir);
    let schema = t.schema();
    let (a, b) = (column(10), column(20));
    t.append(&rows_setting(&schema, &[10], "a"), None)
        .expect("append a");
    t.append(&rows_setting(&schema, &[10, 20], "b"), None)
        .expect("append b");
    t.append(&rows_setting(&schema, &[20], "c"), None)
        .expect("append c");
    let deleted = t.delete(col(a.as_str()).eq(lit("b"))).expect("delete");
    assert_eq!(deleted.matched(), ROWS);
    assert_eq!(
        stored_shapes(&t),
        vec![shape(&[&a]), shape(&[&a, &b]), shape(&[&b])],
        "each file stores only the indexed columns its rows set"
    );

    let rows = ROWS.to_string();
    let answers = |db: &Connection| {
        [
            rows_text(
                db,
                &format!("SELECT {a}, count(*) FROM {TABLE} GROUP BY {a} ORDER BY {a} NULLS LAST"),
            ),
            rows_text(
                db,
                &format!("SELECT {b}, count(*) FROM {TABLE} GROUP BY {b} ORDER BY {b} NULLS LAST"),
            ),
            rows_text(
                db,
                &format!(
                    "SELECT count({a}), count({b}), count(DISTINCT {b}), min({b}), max({a}) \
                     FROM {TABLE}"
                ),
            ),
            rows_text(
                db,
                &format!("SELECT {b} FROM {TABLE} ORDER BY {b} NULLS LAST LIMIT 1"),
            ),
            rows_text(
                db,
                &format!("SELECT {a} FROM {TABLE} ORDER BY {a} DESC NULLS LAST LIMIT 1"),
            ),
        ]
    };
    let expected = [
        vec![format!("a|{rows}"), format!("null|{rows}")],
        vec![format!("c|{rows}"), format!("null|{rows}")],
        vec![format!("{rows}|{rows}|1|c|a")],
        vec!["c".to_string()],
        vec!["a".to_string()],
    ];
    assert_eq!(answers(&db), expected);
    compact(&t);
    assert_eq!(stored_shapes(&t), vec![shape(&[&a, &b])]);
    assert_eq!(answers(&db), expected);
}

/// An upgrade without re-analysis of files that leave indexed columns out copies
/// their bodies and postings as they are: the files keep the columns they
/// stored, every row of a left-out column stays an empty document, and the
/// table answers as before.
#[test]
fn a_layout_upgrade_keeps_the_columns_a_file_leaves_out() {
    let dir = TempDir::new().expect("tempdir");
    let db = connect(dir.path().to_str().expect("utf8")).expect("connect");
    let item = Arc::new(Field::new("item", DataType::Float32, true));
    let mut fields = vec![Field::new(
        EMBEDDING,
        DataType::FixedSizeList(item, DIM as i32),
        false,
    )];
    fields.extend((0..INDEXED_WIDTH).map(|i| Field::new(column(i), DataType::LargeUtf8, true)));
    let t = db
        .create_table(
            UPGRADE_TABLE,
            Arc::new(Schema::new(fields)),
            indexed_spec().vector(EMBEDDING, DIM, Metric::Cosine),
        )
        .expect("create");
    let schema = t.schema();
    let (filled, text, empty) = (column(10), column(TEXT_COLUMN), column(20));
    for _ in 0..UPGRADE_WRITES {
        t.append(&vector_rows_setting(&schema, &[10, TEXT_COLUMN], "a"), None)
            .expect("append");
    }
    let files = stored_columns(&t);
    assert!(files.len() >= UPGRADE_WRITES, "the fixture wrote {files:?}");
    for stored in &files {
        assert_eq!(
            stored,
            &HashSet::from([filled.clone(), text.clone()]),
            "each file leaves the indexed columns its rows do not set out"
        );
    }

    edit_superfiles(dir.path(), duplicate_vector_region_key);
    let t = db.open_table(UPGRADE_TABLE).expect("reopen");
    let stale = t
        .optimize_status(&upgrade_only(false))
        .expect("assess the stale table");
    assert_eq!(stale.needing_upgrade, files.len(), "{stale:?}");
    t.optimize(&upgrade_only(false))
        .expect("rewrite the stale layout");
    assert!(
        t.optimize_status(&upgrade_only(false))
            .expect("assess the rewritten table")
            .is_current()
    );
    assert_eq!(
        stored_columns(&t),
        files,
        "the bodies are carried as stored"
    );

    let rows = UPGRADE_WRITES as i64 * ROWS as i64;
    assert_eq!(
        [
            count(
                &db,
                &format!("SELECT count(*) FROM {UPGRADE_TABLE} WHERE {empty} IS NULL")
            ),
            count(
                &db,
                &format!("SELECT count(*) FROM {UPGRADE_TABLE} WHERE {filled} = 'a'")
            ),
            count(
                &db,
                &format!(
                    "SELECT count(*) FROM bm25_search('{UPGRADE_TABLE}', '{text}', 'a', 1000)"
                )
            ),
        ],
        [rows, rows, rows]
    );
}
