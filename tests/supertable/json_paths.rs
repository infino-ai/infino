// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! Typed JSON paths end to end, through the public API: a table that stores
//! its JSON column's paths typed writes the typed paths region into every
//! superfile, at commit and at compaction. It answers every JSON function
//! as the same rows in a table without the option do, before and after a
//! delete, compaction and a reopen. The option lives in the table's schema
//! document, and a column it cannot apply to is refused at creation.

use std::{
    fs,
    path::{Path, PathBuf},
    sync::Arc,
};

use arrow::util::pretty::pretty_format_batches;
use arrow_array::{Int64Array, LargeStringArray, RecordBatch};
use arrow_schema::{DataType, Field, Schema};
use datafusion::prelude::{col, lit};
use infino::{
    CompactionSettings, Connection, FtsField, IndexSpec, JsonPaths, OptimizeOptions, connect,
    superfile::format::{footer::read_kv_metadata, kv},
};
use tempfile::TempDir;

/// Rows in each committed superfile.
const ROWS_PER_FILE: i64 = 1_000;
/// Superfiles each table is written as, one commit each.
const FILES: i64 = 3;
/// Typed paths per superfile in the typed table: fewer than the documents
/// hold, so some paths overflow.
const CAP: usize = 4;

/// The shapes both tables answer, `{t}` standing for the table.
const QUERIES: &[&str] = &[
    "SELECT seq, json_get_int(doc, 'n') AS n FROM {t} WHERE json_get_int(doc, 'n') < -400 ORDER BY seq",
    "SELECT count(*) AS c FROM {t} WHERE json_get_int(doc, 'n') BETWEEN -50 AND 50",
    "SELECT sum(json_get_int(doc, 'n')) AS s, min(json_get_float(doc, 'f')) AS lo, max(json_get_float(doc, 'f')) AS hi FROM {t}",
    "SELECT json_get_str(doc, 'kind') AS k, count(*) AS c FROM {t} GROUP BY k ORDER BY k",
    "SELECT count(*) AS c FROM {t} WHERE json_get_bool(doc, 'flag')",
    "SELECT seq FROM {t} WHERE json_get_str(doc, 'user', 'name') = 'u7' ORDER BY seq",
    "SELECT avg(json_get_float(doc, 'user', 'score')) AS a FROM {t}",
    "SELECT count(*) AS c FROM {t} WHERE json_get_int(doc, 'mixed') > 10",
    "SELECT count(*) AS c FROM {t} WHERE json_contains(doc, 'rare')",
    "SELECT seq FROM {t} WHERE json_get_int(doc, 'items', 0) = 3 ORDER BY seq",
];

fn schema() -> Arc<Schema> {
    Arc::new(Schema::new(vec![
        Field::new("seq", DataType::Int64, false),
        Field::new("doc", DataType::LargeUtf8, true),
    ]))
}

/// The document of row `seq`: integers both signs, floats, strings,
/// booleans, a nested object, an array, a path that is an integer in most
/// rows and a string in some, a rare path, and now and then a repeated key.
fn doc(seq: i64) -> Option<String> {
    if seq % 97 == 0 {
        return None;
    }
    let n = (seq * 7919) % 1000 - 500;
    let mixed = if seq % 5 == 0 {
        format!(r#""{}""#, seq % 30)
    } else {
        (seq % 30).to_string()
    };
    let mut doc = format!(
        r#"{{"n":{n},"f":{f},"kind":"k{kind}","flag":{flag},"user":{{"name":"u{user}","score":{score}}},"items":[{a},{b}],"mixed":{mixed}"#,
        f = n as f64 / 4.0,
        kind = seq % 6,
        flag = seq % 3 == 0,
        user = seq % 11,
        score = (seq % 13) as f64 * 1.5,
        a = seq % 4,
        b = seq % 9,
    );
    if seq % 211 == 0 {
        doc.push_str(r#","rare":1"#);
    }
    if seq % 173 == 0 {
        doc.push_str(r#","n":12345"#);
    }
    doc.push('}');
    Some(doc)
}

fn rows(first: i64) -> RecordBatch {
    let seqs: Vec<i64> = (first..first + ROWS_PER_FILE).collect();
    RecordBatch::try_new(
        schema(),
        vec![
            Arc::new(Int64Array::from(seqs.clone())),
            Arc::new(LargeStringArray::from(
                seqs.iter().map(|&s| doc(s)).collect::<Vec<_>>(),
            )),
        ],
    )
    .expect("batch")
}

/// The plain and typed tables, each written as [`FILES`] superfiles of the
/// same rows.
fn create(db: &Connection) {
    let fts = || FtsField::new("doc").analyzer("json_path");
    let plain = db
        .create_table("plain", schema(), IndexSpec::new().fts(fts()))
        .expect("create plain");
    let typed = db
        .create_table(
            "typed",
            schema(),
            IndexSpec::new()
                .fts(fts())
                .json_paths(JsonPaths::new("doc").cap(CAP)),
        )
        .expect("create typed");
    for file in 0..FILES {
        let batch = rows(file * ROWS_PER_FILE);
        plain.append(&batch, None).expect("append plain");
        typed.append(&batch, None).expect("append typed");
    }
}

fn answer(db: &Connection, query: &str, table: &str) -> String {
    let batches = db
        .query_sql(&query.replace("{t}", table))
        .unwrap_or_else(|e| panic!("{query} on {table}: {e}"));
    pretty_format_batches(&batches).expect("format").to_string()
}

fn assert_same_answers(db: &Connection, when: &str) {
    for query in QUERIES {
        assert_eq!(
            answer(db, query, "typed"),
            answer(db, query, "plain"),
            "{when}: {query}"
        );
    }
}

/// Every superfile of `table` under `root`.
fn superfiles(root: &Path, table: &str) -> Vec<PathBuf> {
    let dir = fs::read_dir(root)
        .expect("read root")
        .map(|e| e.expect("dir entry").path())
        .find(|p| {
            p.is_dir()
                && p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.starts_with(&format!("{table}-")))
        })
        .expect("table directory");
    let mut stack = vec![dir.join("data")];
    let mut files = Vec::new();
    while let Some(dir) = stack.pop() {
        for entry in fs::read_dir(&dir).expect("read dir") {
            let path = entry.expect("dir entry").path();
            if path.is_dir() {
                stack.push(path);
            } else if path.extension().is_some_and(|e| e == "parquet") {
                files.push(path);
            }
        }
    }
    files.sort();
    files
}

/// How many of `table`'s superfiles carry the typed paths region, of how
/// many.
fn with_region(root: &Path, table: &str) -> (usize, usize) {
    let files = superfiles(root, table);
    let carrying = files
        .iter()
        .filter(|path| {
            let kv_map = read_kv_metadata(&fs::read(path).expect("read superfile")).expect("kv");
            kv::PATHS_KEYS.iter().all(|k| kv_map.contains_key(*k))
        })
        .count();
    (carrying, files.len())
}

#[test]
fn a_typed_paths_table_answers_as_a_plain_one_through_deletes_compaction_and_reopen() {
    let dir = TempDir::new().expect("tempdir");
    let path = dir.path().to_str().expect("utf-8 path");
    let db = connect(path).expect("connect");
    create(&db);
    assert_same_answers(&db, "after load");
    assert_eq!(
        with_region(dir.path(), "typed"),
        (FILES as usize, FILES as usize)
    );
    assert_eq!(with_region(dir.path(), "plain").0, 0);

    for table in ["plain", "typed"] {
        db.open_table(table)
            .expect("open")
            .delete(col("seq").lt(lit(300_i64)))
            .expect("delete");
    }
    assert_same_answers(&db, "after a delete");

    let before = superfiles(dir.path(), "typed");
    for table in ["plain", "typed"] {
        db.open_table(table)
            .expect("open")
            .optimize(&OptimizeOptions::compact(CompactionSettings {
                target_superfile_size_mb: 1,
                min_fill_percent: 1,
                ..CompactionSettings::default()
            }))
            .expect("optimize");
    }
    assert_same_answers(&db, "after compaction");
    // Compaction wrote new superfiles, and each carries the region too.
    let after = superfiles(dir.path(), "typed");
    assert!(
        after.iter().any(|f| !before.contains(f)),
        "compaction wrote a superfile"
    );
    let (carrying, files) = with_region(dir.path(), "typed");
    assert_eq!(carrying, files);

    drop(db);
    let reopened = connect(path).expect("reconnect");
    assert_same_answers(&reopened, "after a reopen");
    let typed = reopened.schema("typed").expect("schema");
    let doc = typed
        .fields()
        .iter()
        .find(|f| f.name == "doc")
        .expect("doc");
    assert_eq!(doc.json_paths, Some(CAP as u32));
    let plain = reopened.schema("plain").expect("schema");
    assert!(plain.fields().iter().all(|f| f.json_paths.is_none()));
}

#[test]
fn typed_paths_on_a_column_they_cannot_apply_to_are_refused() {
    let dir = TempDir::new().expect("tempdir");
    let db = connect(dir.path().to_str().expect("utf-8 path")).expect("connect");
    let schema = Arc::new(Schema::new(vec![
        Field::new("doc", DataType::LargeUtf8, true),
        Field::new("n", DataType::Int64, false),
    ]));
    for spec in [
        IndexSpec::new().json_paths("n"),
        IndexSpec::new().json_paths("missing"),
        IndexSpec::new().json_paths("doc").json_paths("doc"),
        IndexSpec::new().json_paths(JsonPaths::new("doc").cap(0)),
        IndexSpec::new().json_paths(JsonPaths::new("doc").cap(1 << 20)),
        IndexSpec::new()
            .fts(FtsField::new("doc").stored(false))
            .json_paths("doc"),
    ] {
        assert!(
            db.create_table("t", Arc::clone(&schema), spec).is_err(),
            "the table must not be created"
        );
    }
    db.create_table("t", schema, IndexSpec::new().json_paths("doc"))
        .expect("a text column takes typed paths");
}
