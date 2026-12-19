// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! Open-format compatibility oracle: a superfile, read via vanilla
//! DataFusion, must return exact expected counts and column values
//! for the planted corpus.
//!
//! Every superfile is a valid Parquet file, and vanilla Parquet
//! engines (DataFusion, DuckDB, pyarrow) read it as a regular
//! table without any infino-aware adapter. We pick **DataFusion**
//! as the verification engine because:
//!
//!   1. It's pure Rust — fits the test env without a Python or C
//!      toolchain.
//!   2. It uses the same `parquet-rs` metadata reader our
//!      `SuperfileReader` is built on, so any divergence in the
//!      footer KV / row-group bookkeeping that breaks third-party
//!      readers will manifest here.
//!   3. The shared metadata path means: if DataFusion can read it,
//!      DuckDB and pyarrow (which use independent Parquet
//!      implementations) almost certainly can too — those round-
//!      trips aren't part of this in-tree harness because the
//!      marginal signal (parquet-rs writer producing a file only
//!      parquet-rs can read) is small relative to the Python /
//!      C++ toolchain cost they would impose on CI.
//!
//! The check the test enforces is functional, not aesthetic:
//! `SELECT COUNT(*)`, `SELECT ... WHERE` predicates, and direct
//! column-value extraction must all produce the planted ground
//! truth. If we ever break the Parquet body (e.g. by an off-by-one
//! in the splice's truncation), this test catches it.

use std::{
    collections::BTreeSet,
    fs::{self, File},
    iter,
    path::{Path, PathBuf},
    sync::Arc,
};

use arrow_array::{
    Array, ArrayRef, Decimal128Array, Int64Array, LargeStringArray, RecordBatch, StringArray,
    StructArray,
    builder::{ListBuilder, StringBuilder},
};
use arrow_schema::{DataType, Field, FieldRef, Fields, Schema, SchemaRef};
use bytes::Bytes;
use datafusion::prelude::*;
use infino::{
    CompactionSettings, FieldPatch, IndexSpec, OptimizeOptions, SchemaPatch, connect,
    superfile::{
        builder::{BuilderOptions, FtsConfig, SuperfileBuilder},
        vector::distance::normalize,
    },
    test_helpers::{decimal128_ids, default_vector_config},
};
use parquet::{
    basic::Encoding,
    file::reader::{FileReader, SerializedFileReader},
};
use tempfile::{NamedTempFile, TempDir};

/// Decimal128 precision / scale for the `doc_id` column.
const ID_DECIMAL_PRECISION: u8 = 38;
const ID_DECIMAL_SCALE: i8 = 0;
/// Random-rotation seed for the planted superfile's vector index.
const PARQUET_COMPAT_ROT_SEED: u64 = 7;
/// Planted-corpus document count.
const PARQUET_COMPAT_N_DOCS: u32 = 6;
/// Embedding dimension (matches `default_vector_config`).
const PARQUET_COMPAT_EMB_DIM: usize = 16;
/// Secondary one-hot axis weight planted in each doc vector.
const PARQUET_COMPAT_SECONDARY_WEIGHT: f32 = 0.1;
/// Planted category distribution counts.
const COUNT_RUST: i64 = 3;
const COUNT_PYTHON: i64 = 2;
const COUNT_GO: i64 = 1;
/// Inclusive `doc_id` BETWEEN bounds for the predicate-pushdown test.
const FILTER_LO: i128 = 102;
const FILTER_HI: i128 = 104;

/// Build a planted superfile with FTS + vector indexes alongside
/// scalar columns. Returns the bytes ready to write to a temp file.
///
/// Planted distribution:
///   - 6 docs with `doc_id` 100..=105
///   - `category` column has 3 "rust" + 2 "python" + 1 "go"
///   - `score` column has known values for direct extraction
fn build_planted_superfile() -> Bytes {
    let schema = Arc::new(Schema::new(vec![
        Field::new(
            "doc_id",
            DataType::Decimal128(ID_DECIMAL_PRECISION, ID_DECIMAL_SCALE),
            false,
        ),
        Field::new("category", DataType::LargeUtf8, false),
        Field::new("title", DataType::LargeUtf8, false),
    ]));
    let opts = BuilderOptions::new(
        schema.clone(),
        "doc_id",
        vec![FtsConfig::new("title")],
        vec![default_vector_config("emb", PARQUET_COMPAT_ROT_SEED)],
    );
    let mut b = SuperfileBuilder::new(opts).expect("new SuperfileBuilder");

    let ids = decimal128_ids(vec![100u64, 101, 102, 103, 104, 105]);
    let categories = LargeStringArray::from(vec!["rust", "rust", "python", "rust", "python", "go"]);
    let titles = LargeStringArray::from(vec![
        "rust async runtime",
        "rust embedded systems",
        "python data pipeline",
        "rust web framework",
        "python ml numpy",
        "go concurrency model",
    ]);
    let batch = RecordBatch::try_new(
        schema,
        vec![Arc::new(ids), Arc::new(categories), Arc::new(titles)],
    )
    .expect("build RecordBatch");

    // Build deterministic unit-norm vectors so cosine doesn't NaN.
    let mut flat =
        Vec::<f32>::with_capacity(PARQUET_COMPAT_N_DOCS as usize * PARQUET_COMPAT_EMB_DIM);
    for i in 0..PARQUET_COMPAT_N_DOCS {
        let mut v = vec![0.0f32; PARQUET_COMPAT_EMB_DIM];
        v[(i as usize) % PARQUET_COMPAT_EMB_DIM] = 1.0;
        v[((i as usize) + 1) % PARQUET_COMPAT_EMB_DIM] = PARQUET_COMPAT_SECONDARY_WEIGHT;
        normalize(&mut v);
        flat.extend_from_slice(&v);
    }
    b.add_batch(&batch, &[flat.as_slice()]).expect("add_batch");
    Bytes::from(b.finish().expect("finish builder"))
}

/// Spill the superfile bytes to a temp file and return the wrapper.
/// DataFusion's `register_parquet` takes a path, not bytes.
fn spill_to_tempfile(bytes: &Bytes) -> NamedTempFile {
    let f = NamedTempFile::with_suffix(".parquet").expect("tempfile");
    fs::write(f.path(), bytes).expect("write tempfile");
    f
}

/// Register the superfile as a DataFusion table and return the context.
async fn datafusion_ctx_for(superfile: &NamedTempFile) -> SessionContext {
    let ctx = SessionContext::new();
    ctx.register_parquet(
        "docs",
        superfile.path().to_str().expect("utf8 path"),
        ParquetReadOptions::default(),
    )
    .await
    .expect("DataFusion must register the superfile as a Parquet table");
    ctx
}

#[tokio::test]
async fn datafusion_reads_superfile_as_plain_parquet_count_matches() {
    let bytes = build_planted_superfile();
    let f = spill_to_tempfile(&bytes);
    let ctx = datafusion_ctx_for(&f).await;

    let df = ctx
        .sql("SELECT COUNT(*) AS n FROM docs")
        .await
        .expect("count query parses + plans");
    let batches = df.collect().await.expect("count query executes");
    let n = batches[0]
        .column(0)
        .as_any()
        .downcast_ref::<arrow_array::Int64Array>()
        .expect("count is Int64")
        .value(0);
    assert_eq!(
        n, PARQUET_COMPAT_N_DOCS as i64,
        "DataFusion sees 6 rows in the superfile"
    );
}

#[tokio::test]
async fn datafusion_filter_predicate_returns_planted_rust_count() {
    let bytes = build_planted_superfile();
    let f = spill_to_tempfile(&bytes);
    let ctx = datafusion_ctx_for(&f).await;

    let df = ctx
        .sql("SELECT COUNT(*) AS n FROM docs WHERE category = 'rust'")
        .await
        .expect("await async result");
    let batches = df.collect().await.expect("collect record batches");
    let n = batches[0]
        .column(0)
        .as_any()
        .downcast_ref::<arrow_array::Int64Array>()
        .expect("downcast")
        .value(0);
    assert_eq!(n, 3, "3 rust-categorized docs in the planted corpus");
}

#[tokio::test]
async fn datafusion_groupby_yields_correct_per_category_counts() {
    let bytes = build_planted_superfile();
    let f = spill_to_tempfile(&bytes);
    let ctx = datafusion_ctx_for(&f).await;

    let df = ctx
        .sql(
            "SELECT category, COUNT(*) AS n FROM docs \
             GROUP BY category ORDER BY category",
        )
        .await
        .expect("await async result");
    let batches = df.collect().await.expect("collect record batches");

    // DataFusion may materialize the GROUP BY key as Utf8 even
    // though the source column is LargeUtf8 (it picks the cheapest
    // type for the hash-aggregate path). Handle both.
    let cat_col = batches[0].column(0);
    let counts = batches[0]
        .column(1)
        .as_any()
        .downcast_ref::<arrow_array::Int64Array>()
        .expect("count is Int64");

    let extract_cat = |i: usize| -> String {
        if let Some(a) = cat_col
            .as_any()
            .downcast_ref::<arrow_array::LargeStringArray>()
        {
            a.value(i).to_string()
        } else if let Some(a) = cat_col.as_any().downcast_ref::<arrow_array::StringArray>() {
            a.value(i).to_string()
        } else if let Some(a) = cat_col
            .as_any()
            .downcast_ref::<arrow_array::StringViewArray>()
        {
            a.value(i).to_string()
        } else {
            panic!(
                "DataFusion returned unexpected type for the category column: {:?}",
                cat_col.data_type()
            )
        }
    };
    let mut got: Vec<(String, i64)> = (0..cat_col.len())
        .map(|i| (extract_cat(i), counts.value(i)))
        .collect();
    got.sort();

    assert_eq!(
        got,
        vec![
            ("go".to_string(), COUNT_GO),
            ("python".to_string(), COUNT_PYTHON),
            ("rust".to_string(), COUNT_RUST),
        ],
        "GROUP BY counts must match planted distribution"
    );
}

#[tokio::test]
async fn datafusion_extracts_planted_doc_ids_in_order() {
    let bytes = build_planted_superfile();
    let f = spill_to_tempfile(&bytes);
    let ctx = datafusion_ctx_for(&f).await;

    let df = ctx
        .sql("SELECT doc_id FROM docs ORDER BY doc_id")
        .await
        .expect("await async result");
    let batches = df.collect().await.expect("collect record batches");
    let ids = batches[0]
        .column(0)
        .as_any()
        .downcast_ref::<Decimal128Array>()
        .expect("doc_id is Decimal128");
    let collected: Vec<i128> = (0..ids.len()).map(|i| ids.value(i)).collect();
    assert_eq!(
        collected,
        vec![100, 101, 102, 103, 104, 105],
        "exact planted doc_id sequence must round-trip"
    );
}

#[tokio::test]
async fn datafusion_sees_all_three_columns_in_schema() {
    let bytes = build_planted_superfile();
    let f = spill_to_tempfile(&bytes);
    let ctx = datafusion_ctx_for(&f).await;

    let df = ctx
        .sql("SELECT * FROM docs LIMIT 1")
        .await
        .expect("await async result");
    let schema = df.schema();
    let names: Vec<&str> = schema.fields().iter().map(|f| f.name().as_str()).collect();
    assert_eq!(
        names,
        vec!["doc_id", "category", "title"],
        "DataFusion sees the user's full schema; the inf.* KV \
         metadata is invisible (correct for opaque KV keys)"
    );
}

#[tokio::test]
async fn datafusion_predicate_pushdown_does_not_break_on_inf_kv_metadata() {
    // Stress test: a query that exercises Parquet's predicate
    // pushdown machinery (which reads stats from the row-group
    // metadata). If our footer-rewrite corrupts those stats, this
    // is where it'd manifest.
    let bytes = build_planted_superfile();
    let f = spill_to_tempfile(&bytes);
    let ctx = datafusion_ctx_for(&f).await;

    let df = ctx
        .sql(&format!(
            "SELECT category, doc_id FROM docs \
             WHERE doc_id BETWEEN {FILTER_LO} AND {FILTER_HI} \
             ORDER BY doc_id",
        ))
        .await
        .expect("await async result");
    let batches = df.collect().await.expect("collect record batches");
    let ids = batches[0]
        .column(1)
        .as_any()
        .downcast_ref::<Decimal128Array>()
        .expect("downcast");
    let collected: Vec<i128> = (0..ids.len()).map(|i| ids.value(i)).collect();
    assert_eq!(collected, (FILTER_LO..=FILTER_HI).collect::<Vec<i128>>());
}

/// Rows per append of the table fixture: enough for a merge to weigh a dictionary per column.
const TABLE_ROWS: usize = 2_000;
/// Distinct values of the `kind` column, which a dictionary encodes smaller than plain.
const KIND_VALUES: usize = 4;

/// The table's columns: one of few values, one of unique values, one renamed after the first
/// files, one never set, a struct and a list.
fn compat_table_schema() -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new("kind", DataType::LargeUtf8, true),
        Field::new("token", DataType::LargeUtf8, true),
        Field::new("points", DataType::Int64, true),
        Field::new("unused", DataType::LargeUtf8, true),
        Field::new("pair", DataType::Struct(pair_fields()), true),
        Field::new("tags", DataType::List(tag_item()), true),
    ]))
}

fn pair_fields() -> Fields {
    Fields::from(vec![
        Field::new("n", DataType::Int64, true),
        Field::new("s", DataType::Utf8, true),
    ])
}

fn tag_item() -> FieldRef {
    Arc::new(Field::new("item", DataType::Utf8, true))
}

/// Rows `first..first + TABLE_ROWS` of `columns`, in the order given: a batch carrying some of the
/// table's columns, in an order of its own. Row `r` holds `r` in `points`, so every value is
/// distinct across appends.
fn compat_batch(columns: &[&str], first: usize) -> RecordBatch {
    let rows = first..first + TABLE_ROWS;
    let (fields, arrays): (Vec<Field>, Vec<ArrayRef>) = columns
        .iter()
        .map(|&name| -> (Field, ArrayRef) {
            match name {
                "kind" => (
                    Field::new(name, DataType::LargeUtf8, true),
                    Arc::new(LargeStringArray::from_iter_values(
                        rows.clone().map(|r| format!("kind-{}", r % KIND_VALUES)),
                    )),
                ),
                "token" => (
                    Field::new(name, DataType::LargeUtf8, true),
                    Arc::new(LargeStringArray::from_iter_values(rows.clone().map(|r| {
                        format!(
                            "token-{r:08}-{:016x}",
                            r.wrapping_mul(0x9E37_79B9_7F4A_7C15)
                        )
                    }))),
                ),
                "points" | "score" => (
                    Field::new(name, DataType::Int64, true),
                    Arc::new(Int64Array::from_iter_values(rows.clone().map(|r| r as i64))),
                ),
                "pair" => (
                    Field::new(name, DataType::Struct(pair_fields()), true),
                    Arc::new(StructArray::new(
                        pair_fields(),
                        vec![
                            Arc::new(Int64Array::from_iter_values(rows.clone().map(|r| r as i64))),
                            Arc::new(StringArray::from_iter_values(
                                rows.clone().map(|r| format!("s{}", r % 9)),
                            )),
                        ],
                        None,
                    )),
                ),
                "tags" => {
                    let mut tags = ListBuilder::new(StringBuilder::new()).with_field(tag_item());
                    for r in rows.clone() {
                        if r.is_multiple_of(2) {
                            tags.values().append_value(format!("t{}", r % 11));
                        }
                        tags.append(r.is_multiple_of(2));
                    }
                    (
                        Field::new(name, DataType::List(tag_item()), true),
                        Arc::new(tags.finish()),
                    )
                }
                other => panic!("no fixture column {other}"),
            }
        })
        .unzip();
    RecordBatch::try_new(Arc::new(Schema::new(fields)), arrays).expect("fixture batch")
}

/// Every superfile under `dir`.
fn superfiles_under(dir: &Path) -> BTreeSet<PathBuf> {
    let mut found = BTreeSet::new();
    let mut pending = vec![dir.to_path_buf()];
    while let Some(at) = pending.pop() {
        for entry in fs::read_dir(&at).expect("read dir").flatten() {
            let path = entry.path();
            if path.is_dir() {
                pending.push(path);
            } else if path.to_string_lossy().ends_with(".sf.parquet") {
                found.insert(path);
            }
        }
    }
    found
}

/// The superfile `act` writes under `dir`: the one file there afterwards that was not before.
fn new_superfile(dir: &Path, act: impl FnOnce()) -> PathBuf {
    let before = superfiles_under(dir);
    act();
    let added: Vec<PathBuf> = superfiles_under(dir).difference(&before).cloned().collect();
    assert_eq!(added.len(), 1, "one new superfile: {added:?}");
    added.into_iter().next().expect("one")
}

/// What a plain Parquet reader sees in `path`: its column names, and per name of `columns` the
/// non-null count (`count(*)` first), read through DataFusion.
async fn read_counts(path: &Path, columns: &[&str]) -> (Vec<String>, Vec<i64>) {
    let ctx = SessionContext::new();
    ctx.register_parquet(
        "f",
        path.to_str().expect("utf8 path"),
        ParquetReadOptions::default(),
    )
    .await
    .expect("a plain Parquet reader registers the file");
    let names: Vec<String> = ctx
        .table("f")
        .await
        .expect("table")
        .schema()
        .fields()
        .iter()
        .map(|f| f.name().clone())
        .collect();
    let select: Vec<String> = iter::once("count(*)".to_string())
        .chain(columns.iter().map(|c| format!("count(\"{c}\")")))
        .collect();
    let batches = ctx
        .sql(&format!("SELECT {} FROM f", select.join(", ")))
        .await
        .expect("plan")
        .collect()
        .await
        .expect("read every row");
    let counts = batches[0]
        .columns()
        .iter()
        .map(|c| {
            c.as_any()
                .downcast_ref::<Int64Array>()
                .expect("count")
                .value(0)
        })
        .collect();
    (names, counts)
}

/// Per column chunk of `path`, its column and whether it has a dictionary page, after checking
/// that every chunk whose encodings name a dictionary has one and no other does: the chunk
/// metadata a reader outside the engine trusts to find the dictionary.
fn dictionary_chunks(path: &Path) -> Vec<(String, bool)> {
    let file = File::open(path).expect("open");
    let reader = SerializedFileReader::new(file).expect("a plain Parquet footer");
    let mut chunks = Vec::new();
    for rg in reader.metadata().row_groups() {
        for c in rg.columns() {
            let has_page = c.dictionary_page_offset().is_some();
            let names_one = c
                .encodings()
                .any(|e| matches!(e, Encoding::RLE_DICTIONARY | Encoding::PLAIN_DICTIONARY));
            assert_eq!(
                has_page,
                names_one,
                "{} in {}",
                c.column_path(),
                path.display()
            );
            chunks.push((c.column_path().string(), has_page));
        }
    }
    chunks
}

/// Files the table writes, a commit's and a merge's, read as plain Parquet: appends that carry
/// some of the table's columns in orders of their own, a column renamed between them, one never
/// set, a struct and a list. Each file holds exactly the values appended, under the names it was
/// written with, and its chunks' dictionary metadata is consistent; the merged file mixes
/// dictionary and plain chunks, takes the renamed column's new name and leaves out the column no
/// row ever set.
#[test]
fn files_of_reordered_sparse_appends_and_their_merge_read_as_plain_parquet() {
    let dir = TempDir::new().expect("tempdir");
    let db = connect(dir.path().to_str().expect("utf-8 path")).expect("connect");
    let table = db
        .create_table("compat", compat_table_schema(), IndexSpec::new())
        .expect("create_table");
    let appends: [&[&str]; 3] = [
        &["kind", "token", "points", "pair", "tags"],
        &["tags", "points", "kind"],
        &["pair", "token"],
    ];
    let mut commits: Vec<(PathBuf, &[&str])> = Vec::new();
    for (k, columns) in appends.into_iter().enumerate() {
        let path = new_superfile(dir.path(), || {
            table
                .append(&compat_batch(columns, k * TABLE_ROWS), None)
                .expect("append")
        });
        commits.push((path, columns));
    }
    let doc = db
        .apply_schema("compat", &SchemaPatch::new(Vec::new()), None)
        .expect("schema");
    let points = doc.id_of("points").expect("points");
    db.apply_schema(
        "compat",
        &SchemaPatch::new(vec![FieldPatch::named("score").with_id(points)]),
        None,
    )
    .expect("rename points to score");
    let renamed: &[&str] = &["score", "kind", "token"];
    let path = new_superfile(dir.path(), || {
        table
            .append(&compat_batch(renamed, 3 * TABLE_ROWS), None)
            .expect("append after the rename")
    });
    commits.push((path, renamed));
    let merged = new_superfile(dir.path(), || {
        table
            .optimize(&OptimizeOptions::compact(CompactionSettings {
                target_superfile_size_mb: 1,
                min_fill_percent: 1,
                min_superfiles_for_merge: 2,
                ..CompactionSettings::default()
            }))
            .expect("optimize merges the four files")
    });

    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("runtime");
    for (path, columns) in &commits {
        let (names, counts) = runtime.block_on(read_counts(path, columns));
        for column in *columns {
            assert!(names.iter().any(|n| n == column), "{column} in {names:?}");
        }
        let set: Vec<i64> = columns
            .iter()
            .map(|&c| match c {
                "tags" => (TABLE_ROWS / 2) as i64,
                _ => TABLE_ROWS as i64,
            })
            .collect();
        assert_eq!(counts[0], TABLE_ROWS as i64, "{columns:?}");
        assert_eq!(&counts[1..], &set[..], "{columns:?}");
        dictionary_chunks(path);
    }

    let all = ["kind", "token", "score", "pair", "tags"];
    let (names, counts) = runtime.block_on(read_counts(&merged, &all));
    let rows = TABLE_ROWS as i64;
    assert_eq!(
        counts,
        vec![4 * rows, 3 * rows, 3 * rows, 3 * rows, 2 * rows, rows]
    );
    assert!(!names.iter().any(|n| n == "points"), "renamed: {names:?}");
    assert!(!names.iter().any(|n| n == "unused"), "never set: {names:?}");
    let chunks = dictionary_chunks(&merged);
    let has_dictionary = |column: &str| {
        chunks
            .iter()
            .filter(|(path, _)| path == column)
            .map(|(_, dictionary)| *dictionary)
            .collect::<Vec<_>>()
    };
    assert!(
        has_dictionary("kind").iter().all(|d| *d),
        "few values: dictionary"
    );
    assert!(
        has_dictionary("token").iter().all(|d| !*d),
        "unique values: plain"
    );
}
