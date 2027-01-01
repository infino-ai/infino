// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! A table holding superfiles written on parquet 58 beside superfiles the
//! current engine writes answers queries across both as DataFusion does
//! over the same rows in memory, and still does once `optimize` merges
//! them. The old files come from the committed `parquet58_float_table`
//! fixture (see its README); its float columns hold NaN, both zeros, nulls
//! and ordinary values, so every float bound parquet 58 wrote is read.

use std::{
    fs,
    path::{Path, PathBuf},
    sync::Arc,
};

use arrow::util::pretty::pretty_format_batches;
use arrow_array::{Float32Array, Float64Array, Int64Array, RecordBatch};
use arrow_schema::{DataType, Field, Schema};
use datafusion::{datasource::MemTable, prelude::SessionContext};
use infino::{CompactionSettings, OptimizeOptions, connect, test_helpers::copy_dir_recursive};
use tempfile::TempDir;

/// The fixture's table.
const TABLE: &str = "prices";
/// Superfiles the fixture holds, and the current engine appends.
const FILES: i64 = 3;
/// Rows in each of them.
const ROWS_PER_FILE: i64 = 300;
/// What parquet 58 wrote as each superfile's `created_by`.
const OLD_WRITER: &str = "parquet-rs version 58.";
/// What the current engine's parquet writes.
const NEW_WRITER: &str = "parquet-rs version 60.";

/// Each statement checked, over table `{t}`.
const STATEMENTS: [&str; 22] = [
    "SELECT count(*) AS c FROM {t}",
    "SELECT count(*) AS c FROM {t} WHERE price > 10.0",
    "SELECT count(*) AS c FROM {t} WHERE price <= -20.0",
    "SELECT seq FROM {t} WHERE price BETWEEN -1.0 AND 1.0 ORDER BY seq",
    "SELECT seq FROM {t} WHERE price = 0.0 ORDER BY seq",
    "SELECT count(*) AS c FROM {t} WHERE price < 0.0",
    "SELECT count(*) AS c FROM {t} WHERE isnan(price)",
    "SELECT count(*) AS c FROM {t} WHERE price = CAST('NaN' AS DOUBLE)",
    "SELECT count(*) AS c FROM {t} WHERE price > 1000.0",
    "SELECT count(*) AS c FROM {t} WHERE price IS NULL",
    "SELECT count(*) AS c FROM {t} WHERE score > 5.0",
    "SELECT count(*) AS c FROM {t} WHERE score < -5.0",
    "SELECT seq FROM {t} WHERE score = 0.0 ORDER BY seq",
    "SELECT count(*) AS c FROM {t} WHERE isnan(score)",
    "SELECT count(*) AS c FROM {t} WHERE score IS NULL",
    "SELECT min(price) AS lo, max(price) AS hi FROM {t}",
    "SELECT min(score) AS lo, max(score) AS hi FROM {t}",
    "SELECT min(price) AS lo, max(price) AS hi FROM {t} WHERE NOT isnan(price)",
    "SELECT sum(price) AS s FROM {t} WHERE NOT isnan(price)",
    "SELECT seq, price FROM {t} WHERE NOT isnan(price) ORDER BY price DESC, seq LIMIT 7",
    "SELECT seq, score FROM {t} ORDER BY score, seq LIMIT 7",
    "SELECT seq FROM {t} WHERE price > 5.0 AND score < 0.0 ORDER BY seq",
];

fn price(seq: i64) -> Option<f64> {
    match seq % 11 {
        0 => Some(f64::NAN),
        1 => Some(-0.0),
        2 => Some(0.0),
        3 => None,
        _ => Some(((seq * 37) % 97 - 48) as f64 * 0.5),
    }
}

fn score(seq: i64) -> Option<f32> {
    match seq % 13 {
        0 => Some(f32::NAN),
        1 => Some(-0.0),
        2 => None,
        _ => Some(((seq * 53) % 89 - 44) as f32 * 0.25),
    }
}

fn schema() -> Arc<Schema> {
    Arc::new(Schema::new(vec![
        Field::new("seq", DataType::Int64, false),
        Field::new("price", DataType::Float64, true),
        Field::new("score", DataType::Float32, true),
    ]))
}

/// The rows of superfile `file`: the fixture holds files `0..FILES`, and
/// the test appends files `FILES..2 * FILES`.
fn rows(file: i64) -> RecordBatch {
    let seqs: Vec<i64> = (file * ROWS_PER_FILE..(file + 1) * ROWS_PER_FILE).collect();
    RecordBatch::try_new(
        schema(),
        vec![
            Arc::new(Int64Array::from(seqs.clone())),
            Arc::new(Float64Array::from(
                seqs.iter().map(|&s| price(s)).collect::<Vec<_>>(),
            )),
            Arc::new(Float32Array::from(
                seqs.iter().map(|&s| score(s)).collect::<Vec<_>>(),
            )),
        ],
    )
    .expect("batch")
}

fn formatted(batches: &[RecordBatch]) -> String {
    pretty_format_batches(batches).expect("format").to_string()
}

/// What DataFusion answers for `sql` over `files`' rows in memory.
fn expected(sql: &str, files: i64) -> String {
    let ctx = SessionContext::new();
    let table =
        MemTable::try_new(schema(), vec![(0..files).map(rows).collect()]).expect("memory table");
    ctx.register_table("t", Arc::new(table)).expect("register");
    let runtime = tokio::runtime::Runtime::new().expect("runtime");
    let batches = runtime.block_on(async {
        ctx.sql(sql)
            .await
            .expect("plan")
            .collect()
            .await
            .expect("collect")
    });
    formatted(&batches)
}

/// Every superfile under `root`.
fn superfiles(root: &Path) -> Vec<PathBuf> {
    let mut stack = vec![root.to_path_buf()];
    let mut files = Vec::new();
    while let Some(dir) = stack.pop() {
        for entry in fs::read_dir(&dir).expect("read dir") {
            let path = entry.expect("entry").path();
            if path.is_dir() {
                stack.push(path);
            } else if path.to_string_lossy().ends_with(".sf.parquet") {
                files.push(path);
            }
        }
    }
    files
}

/// How many of the superfiles under `root` each writer wrote: old, new.
fn writers(root: &Path) -> (usize, usize) {
    let wrote = |file: &PathBuf, writer: &str| {
        let bytes = fs::read(file).expect("read superfile");
        bytes.windows(writer.len()).any(|w| w == writer.as_bytes())
    };
    let files = superfiles(root);
    (
        files.iter().filter(|f| wrote(f, OLD_WRITER)).count(),
        files.iter().filter(|f| wrote(f, NEW_WRITER)).count(),
    )
}

fn assert_answers_as_datafusion(db: &infino::Connection, files: i64, when: &str) {
    for statement in STATEMENTS {
        let got = db
            .query_sql(&statement.replace("{t}", TABLE))
            .unwrap_or_else(|e| panic!("{when}: {statement}: {e}"));
        assert_eq!(
            formatted(&got),
            expected(&statement.replace("{t}", "t"), files),
            "{when}: {statement}"
        );
    }
}

#[test]
fn queries_read_parquet_58_and_new_superfiles_alike() {
    let fixture =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/parquet58_float_table");
    let dir = TempDir::new().expect("tempdir");
    copy_dir_recursive(&fixture, dir.path());
    assert_eq!(
        writers(dir.path()),
        (FILES as usize, 0),
        "the fixture holds parquet 58 superfiles only"
    );
    let db = connect(dir.path().to_str().expect("utf-8 path")).expect("connect");
    assert_answers_as_datafusion(&db, FILES, "parquet 58 superfiles alone");

    let table = db.open_table(TABLE).expect("open");
    for file in FILES..2 * FILES {
        table.append(&rows(file), None).expect("append");
    }
    let (old, new) = writers(dir.path());
    assert_eq!(old, FILES as usize, "the old superfiles stay");
    assert!(new >= 1, "the appends wrote superfiles on the new parquet");
    assert_answers_as_datafusion(&db, 2 * FILES, "parquet 58 and new superfiles together");

    table
        .optimize(&OptimizeOptions::compact(CompactionSettings {
            min_fill_percent: 100,
            min_superfiles_for_merge: 2,
            ..CompactionSettings::default()
        }))
        .expect("optimize");
    assert!(
        writers(dir.path()).1 > new,
        "optimize wrote a merged superfile on the new parquet"
    );
    assert_answers_as_datafusion(&db, 2 * FILES, "after optimize merges them");
}
