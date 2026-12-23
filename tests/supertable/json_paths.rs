// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! Typed JSON paths end to end, through the public API: a table that stores
//! its JSON column's paths typed writes the typed paths region into every
//! superfile, at commit and at compaction. It answers every JSON function
//! as the same rows in a table without the option do, before and after a
//! delete, compaction and a reopen. The option lives in the table's schema
//! document, and a column it cannot apply to is refused at creation.

use std::{
    collections::BTreeMap,
    fs,
    iter::repeat_n,
    path::{Path, PathBuf},
    sync::Arc,
};

use arrow::{
    compute::{cast, concat_batches, sort_to_indices, take},
    util::pretty::pretty_format_batches,
};
use arrow_array::{Int64Array, LargeStringArray, RecordBatch, cast::AsArray, types::Int64Type};
use arrow_schema::{DataType, Field, Schema};
use bytes::Bytes;
use datafusion::prelude::{col, lit};
use futures::executor::block_on;
use infino::{
    Bm25SearchOptions, BoolMode, CompactionSettings, ConnectOptions, Connection, FtsField,
    IndexSpec, JsonPaths, OptimizeOptions, connect, connect_with,
    runtime_metrics::op_stats::with_op_stats,
    superfile::{
        SuperfileReader,
        format::{footer::read_kv_metadata, kv},
    },
};
use rand::{RngExt, SeedableRng, rngs::StdRng};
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

/// The `json_path` index on `doc`.
fn json_path_index() -> FtsField {
    FtsField::new("doc").analyzer("json_path")
}

/// The plain and typed tables, each written as [`FILES`] superfiles of the
/// same rows.
fn create(db: &Connection) {
    let fts = json_path_index;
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

/// Keys the differential documents use: a dot and a bracket inside a key
/// are one key.
const DIFF_KEYS: [&str; 6] = ["a", "b", "c", "x.y", "k[0]", "o"];

/// A key few differential documents hold: one in [`RARE_IN`].
const RARE: &str = "r";
const RARE_IN: u32 = 40;

/// A value whose type leans by `family`, so each superfile types a key its
/// own way: integers in one, strings in another, floats in a third, booleans
/// in a fourth. Every family also writes every other type now and then.
fn diff_value(rng: &mut StdRng, family: u64, depth: u32) -> String {
    let lean = rng.random_range(0..10) < 7;
    let pick = if lean {
        family % 4
    } else {
        rng.random_range(0..9)
    };
    match pick {
        0 => rng.random_range(-60_i64..60).to_string(),
        1 => format!(r#""s{}""#, rng.random_range(0..12)),
        2 => format!("{:.3}", rng.random_range(-60.0..60.0)),
        3 => ["true", "false"][rng.random_range(0..2)].to_string(),
        4 => ["null", "[1,2]", r#""-7""#, r#""2.5""#, r#""true""#][rng.random_range(0..5)]
            .to_string(),
        5 => [
            "9223372036854775807",
            "-9223372036854775808",
            "1e3",
            "-0",
            "2.0",
        ][rng.random_range(0..5)]
        .to_string(),
        6 if depth > 0 => format!(
            r#"{{"x":{},"y":{}}}"#,
            diff_value(rng, family, depth - 1),
            diff_value(rng, family, depth - 1)
        ),
        _ => rng.random_range(0_i64..20).to_string(),
    }
}

/// A document of the differential table: an object over [`DIFF_KEYS`], in
/// one of [`RARE_IN`] with the rare key [`RARE`] too, now and then with a key
/// repeated, text that stops parsing, or no document.
fn diff_doc(rng: &mut StdRng, family: u64) -> Option<String> {
    match rng.random_range(0..60) {
        0 => return None,
        1 => return Some(r#"{"a": 3, "b": tr"#.to_string()),
        2 => return Some(r#"{"a": 1, "a": "s2", "o": {"x": 4}, "o": {"x": 5}}"#.to_string()),
        _ => {}
    }
    let mut members = Vec::new();
    for key in DIFF_KEYS {
        if rng.random_range(0..10) < 8 {
            members.push(format!(r#""{key}":{}"#, diff_value(rng, family, 1)));
        }
    }
    if rng.random_range(0..RARE_IN) == 0 {
        members.push(format!(r#""{RARE}":{}"#, diff_value(rng, family, 0)));
    }
    Some(format!("{{{}}}", members.join(",")))
}

/// Rows in each superfile of the differential tables.
const DIFF_ROWS: i64 = 1_500;
/// Superfiles each differential table is written as, one family each.
const DIFF_FILES: u64 = 4;

fn diff_rows(file: u64) -> RecordBatch {
    let mut rng = StdRng::seed_from_u64(0x6469_6666 ^ file);
    let first = file as i64 * DIFF_ROWS;
    let seqs: Vec<i64> = (first..first + DIFF_ROWS).collect();
    RecordBatch::try_new(
        schema(),
        vec![
            Arc::new(Int64Array::from(seqs.clone())),
            Arc::new(LargeStringArray::from(
                seqs.iter()
                    .map(|_| diff_doc(&mut rng, file))
                    .collect::<Vec<_>>(),
            )),
        ],
    )
    .expect("batch")
}

/// The differential tables: `plain` stores no typed paths, `few` types three
/// paths per superfile and overflows the rest, `all` types every path, and
/// `one` types one and lists fewer paths than its superfiles hold. The
/// `indexed` ones also index the column with `json_path`, which looks up the
/// rows holding a path: `indexed` types no path, `indexed_few` types three.
const DIFF_TABLES: [&str; 6] = ["plain", "few", "all", "one", "indexed", "indexed_few"];

fn create_diff(db: &Connection) {
    for (table, spec) in [
        ("plain", IndexSpec::new()),
        (
            "few",
            IndexSpec::new().json_paths(JsonPaths::new("doc").cap(3)),
        ),
        ("all", IndexSpec::new().json_paths("doc")),
        (
            "one",
            IndexSpec::new().json_paths(JsonPaths::new("doc").cap(1)),
        ),
        ("indexed", IndexSpec::new().fts(json_path_index())),
        (
            "indexed_few",
            IndexSpec::new()
                .fts(json_path_index())
                .json_paths(JsonPaths::new("doc").cap(3)),
        ),
    ] {
        let t = db.create_table(table, schema(), spec).expect("create");
        for file in 0..DIFF_FILES {
            t.append(&diff_rows(file), None).expect("append");
        }
    }
}

/// The key arguments of each path the differential queries read: every
/// top-level key, both nested keys, the rare key, and a path no document
/// holds.
const DIFF_PATHS: [&str; 10] = [
    "'a'", "'b'", "'c'", "'x.y'", "'k[0]'", "'o', 'x'", "'o', 'y'", "'o'", "'r'", "'zz'",
];

/// Every query of the differential test: each JSON function on each path as
/// a projection, a filter, an aggregate and a group key.
fn diff_queries() -> Vec<String> {
    let mut out = Vec::new();
    for path in DIFF_PATHS {
        for f in ["json_get_int", "json_get_float"] {
            let v = format!("{f}(doc, {path})");
            out.extend([
                format!("SELECT seq, {v} AS v FROM {{t}} ORDER BY seq"),
                format!("SELECT count(*) AS c, sum(seq) AS s FROM {{t}} WHERE {v} > 0"),
                format!("SELECT count(*) AS c FROM {{t}} WHERE {v} BETWEEN -10 AND 10"),
                format!("SELECT count(*) AS c FROM {{t}} WHERE {v} = 7"),
                // A sum or average in `f64` loses small values beside the
                // extremes, by an amount that depends on the order it adds
                // them: those two read values small enough to add exactly.
                format!(
                    "SELECT count({v}) AS n, min({v}) AS lo, max({v}) AS hi, \
                     sum({v}) FILTER (WHERE {v} BETWEEN -1000000 AND 1000000) AS s, \
                     avg({v}) FILTER (WHERE {v} BETWEEN -1000000 AND 1000000) AS m FROM {{t}}"
                ),
                format!(
                    "SELECT {v} AS k, count(*) AS c FROM {{t}} GROUP BY k ORDER BY k NULLS FIRST"
                ),
                format!("SELECT count({v}) AS n, min({v}) AS lo, max({v}) AS hi FROM {{t}}"),
            ]);
        }
        let b = format!("json_get_bool(doc, {path})");
        out.extend([
            format!("SELECT seq, {b} AS v FROM {{t}} ORDER BY seq"),
            format!("SELECT count(*) AS c, sum(seq) AS s FROM {{t}} WHERE {b}"),
            format!("SELECT count(*) AS c FROM {{t}} WHERE NOT {b}"),
            format!("SELECT {b} AS k, count(*) AS c FROM {{t}} GROUP BY k ORDER BY k NULLS FIRST"),
            format!("SELECT count({b}) AS n, min({b}) AS lo, max({b}) AS hi FROM {{t}}"),
        ]);
        let s = format!("json_get_str(doc, {path})");
        out.extend([
            format!("SELECT seq, {s} AS v FROM {{t}} ORDER BY seq"),
            format!("SELECT count(*) AS c, sum(seq) AS s FROM {{t}} WHERE {s} = 's3'"),
            format!("SELECT count(*) AS c FROM {{t}} WHERE {s} > 's5'"),
            format!("SELECT count({s}) AS n, min({s}) AS lo, max({s}) AS hi FROM {{t}}"),
            format!("SELECT {s} AS k, count(*) AS c FROM {{t}} GROUP BY k ORDER BY k NULLS FIRST"),
        ]);
    }
    out
}

/// `query`'s rows on `table`, each cell as text.
fn cells(db: &Connection, query: &str, table: &str) -> Vec<Vec<String>> {
    let batches = db
        .query_sql(&query.replace("{t}", table))
        .unwrap_or_else(|e| panic!("{query} on {table}: {e}"));
    let mut rows = Vec::new();
    for batch in &batches {
        for row in 0..batch.num_rows() {
            rows.push(
                batch
                    .columns()
                    .iter()
                    .map(|c| arrow::util::display::array_value_to_string(c, row).expect("display"))
                    .collect(),
            );
        }
    }
    rows
}

/// Two cells agree when equal as text, or, as floats, within rounding: a
/// float sum or average adds its values in an order the scan's partitions
/// decide.
fn same_cell(a: &str, b: &str) -> bool {
    if a == b {
        return true;
    }
    match (a.parse::<f64>(), b.parse::<f64>()) {
        (Ok(x), Ok(y)) => (x - y).abs() <= 1e-9 * x.abs().max(y.abs()).max(1.0),
        _ => false,
    }
}

fn assert_diff_answers(db: &Connection, when: &str) {
    let queries = diff_queries();
    for query in &queries {
        let want = cells(db, query, "plain");
        for table in &DIFF_TABLES[1..] {
            let got = cells(db, query, table);
            let same = got.len() == want.len()
                && got.iter().zip(&want).all(|(g, w)| {
                    g.len() == w.len() && g.iter().zip(w).all(|(a, b)| same_cell(a, b))
                });
            assert!(
                same,
                "{when}: {query} on {table}\n got: {:?}\nwant: {:?}",
                &got[..got.len().min(8)],
                &want[..want.len().min(8)]
            );
        }
    }
}

/// Whether each of `table`'s superfiles lists fewer of its JSON column's
/// paths than it holds: the column's `listing partial` flag in the typed
/// paths region's directory.
fn listings_partial(root: &Path, table: &str) -> Vec<bool> {
    superfiles(root, table)
        .iter()
        .map(|path| {
            let bytes = fs::read(path).expect("read superfile");
            let kv_map = read_kv_metadata(&bytes).expect("kv");
            let offset: usize = kv_map[kv::PATHS_OFFSET].parse().expect("an offset");
            let dir = &bytes[offset..];
            let u32_at =
                |at: usize| u32::from_le_bytes(dir[at..at + 4].try_into().expect("4 bytes"));
            assert_eq!(u32_at(8), 3, "the region's version");
            assert_eq!(u32_at(16), 1, "one JSON column");
            // A column's flags follow its id, typed count, path count, rows
            // and irregular rows, after the 64-byte header.
            u32_at(64 + 32) & 1 == 1
        })
        .collect()
}

/// Every JSON function on every path, as projection, filter, aggregate and
/// group key, answers on tables that type some or all paths exactly as on a
/// table that types none: over superfiles that type the same path as
/// different types, that list only some of their paths, with rows that
/// repeat a key or stop parsing, through a delete, compaction and a reopen.
#[test]
fn every_json_function_answers_as_parsing_does_on_typed_tables() {
    let dir = TempDir::new().expect("tempdir");
    let path = dir.path().to_str().expect("utf-8 path");
    let db = connect(path).expect("connect");
    create_diff(&db);
    assert!(listings_partial(dir.path(), "one").iter().all(|p| *p));
    assert!(listings_partial(dir.path(), "all").iter().all(|p| !*p));
    assert_diff_answers(&db, "after load");
    for table in DIFF_TABLES {
        let t = db.open_table(table).expect("open");
        t.delete(
            (col("seq") % lit(7_i64))
                .eq(lit(0_i64))
                .or(col("seq").between(lit(1_400_i64), lit(1_650_i64))),
        )
        .expect("delete");
    }
    assert_diff_answers(&db, "after a delete");
    for table in DIFF_TABLES {
        db.open_table(table)
            .expect("open")
            .optimize(&OptimizeOptions::compact(CompactionSettings {
                target_superfile_size_mb: 1,
                min_fill_percent: 1,
                ..CompactionSettings::default()
            }))
            .expect("optimize");
    }
    assert_diff_answers(&db, "after compaction");
    drop(db);
    let reopened = connect(path).expect("reconnect");
    assert_diff_answers(&reopened, "after a reopen");
}

/// A filter's JSON function call on a column that stores its paths typed is
/// computed in the scan, where each superfile reads the path's column, and
/// not by a projection above it. Only the typed table's plan is asserted:
/// where the call lands for a table that types nothing is DataFusion's
/// choice, and differs between builds.
#[test]
fn a_filter_on_a_typed_column_computes_its_call_in_the_scan() {
    let dir = TempDir::new().expect("tempdir");
    let db = connect(dir.path().to_str().expect("utf-8 path")).expect("connect");
    create_diff(&db);
    let explain = "EXPLAIN SELECT count(*) FROM {t} WHERE json_get_int(doc, 'a') > 3";
    let plan = answer(&db, explain, "all");
    let scan = plan
        .lines()
        .find(|l| l.contains("DataSourceExec"))
        .expect("the plan has a scan");
    assert!(
        scan.contains("projection=[json_get_int(doc@"),
        "the scan computes the call: {scan}"
    );
    assert!(
        !plan
            .lines()
            .any(|l| l.contains("ProjectionExec") && l.contains("json_get_int")),
        "no projection above the scan computes the call:\n{plan}"
    );
}

/// Rows in each superfile of the rare-path tables.
const PADDED_ROWS: i64 = 2_000;
/// Superfiles each rare-path table is written as.
const PADDED_FILES: i64 = 3;

/// Superfile `file` of the rare-path tables: documents carrying a kilobyte
/// of text that does not compress, so a scan of them is worth narrowing to
/// a few rows, one in [`RARE_IN`] holding [`RARE`] as well.
fn padded_rows(file: i64) -> RecordBatch {
    let mut rng = StdRng::seed_from_u64(0x7061_6464 ^ file as u64);
    let first = file * PADDED_ROWS;
    let docs = (0..PADDED_ROWS)
        .map(|_| {
            let pad: String = (0..1_024)
                .map(|_| char::from(b'a' + rng.random_range(0..26_u8)))
                .collect();
            let rare = match rng.random_range(0..RARE_IN) {
                0 => format!(r#","{RARE}":{}"#, rng.random_range(-50_i64..50)),
                _ => String::new(),
            };
            Some(format!(
                r#"{{"pad":"{pad}","n":{}{rare}}}"#,
                rng.random_range(0..9)
            ))
        })
        .collect::<Vec<_>>();
    RecordBatch::try_new(
        schema(),
        vec![
            Arc::new(Int64Array::from_iter_values(first..first + PADDED_ROWS)),
            Arc::new(LargeStringArray::from(docs)),
        ],
    )
    .expect("batch")
}

/// The rows the scan of `query` on `table` read: its `output_rows` in the
/// analyzed plan, which DataFusion prints as `24` or `1.00 K`.
fn scan_rows(db: &Connection, query: &str, table: &str) -> f64 {
    let plan = answer(db, &format!("EXPLAIN ANALYZE {query}"), table);
    let scan = &plan[plan.find("DataSourceExec").expect("the plan has a scan")..];
    let count = &scan[scan.find("output_rows=").expect("the scan counts its rows") + 12..];
    let count = &count[..count.find([',', ']']).expect("the count ends")];
    let (number, scale) = match count.split_once(' ') {
        Some((number, "K")) => (number, 1e3),
        _ => (count, 1.0),
    };
    number.parse::<f64>().expect("a row count") * scale
}

/// A comparison or an aggregate of a value at a path few rows hold reads only
/// the rows holding it when the column is indexed with `json_path`, whether
/// the superfiles type the path or parse it; without the index, it reads
/// every row. Each answers the same either way.
#[test]
fn a_value_at_a_rare_path_reads_only_the_rows_holding_it() {
    let dir = TempDir::new().expect("tempdir");
    let db = connect(dir.path().to_str().expect("utf-8 path")).expect("connect");
    for (table, spec) in [
        ("plain", IndexSpec::new()),
        ("indexed", IndexSpec::new().fts(json_path_index())),
        (
            "typed",
            IndexSpec::new()
                .fts(json_path_index())
                .json_paths(JsonPaths::new("doc")),
        ),
    ] {
        let t = db.create_table(table, schema(), spec).expect("create");
        for file in 0..PADDED_FILES {
            t.append(&padded_rows(file), None).expect("append");
        }
    }
    let holding = cells(
        &db,
        "SELECT count(*) FROM {t} WHERE json_contains(doc, 'r')",
        "plain",
    )[0][0]
        .parse::<f64>()
        .expect("a count");
    let rows = (PADDED_ROWS * PADDED_FILES) as f64;
    assert!(
        holding > 0.0 && holding * 10.0 < rows,
        "{holding} rows hold the rare path"
    );
    for query in [
        "SELECT count(*) AS c FROM {t} WHERE json_get_int(doc, 'r') > 0",
        "SELECT count(*) AS c FROM {t} WHERE json_get_float(doc, 'r') BETWEEN -10 AND 10",
        "SELECT avg(json_get_int(doc, 'r')) AS a, max(json_get_int(doc, 'r')) AS m FROM {t}",
        "SELECT count(json_get_str(doc, 'r')) AS c FROM {t}",
    ] {
        let want = cells(&db, query, "plain");
        assert_eq!(
            scan_rows(&db, query, "plain"),
            rows,
            "{query} without the index"
        );
        for table in ["indexed", "typed"] {
            assert_eq!(cells(&db, query, table), want, "{query} on {table}");
            let read = scan_rows(&db, query, table);
            assert!(read <= holding, "{query} on {table} read {read} rows");
        }
    }
    // The filter reads the value the aggregate does: the call runs once a row.
    // The planner may compute it in the scan's projection; the scan's
    // `predicate=` only prunes, so it is not counted.
    let plan = answer(
        &db,
        "EXPLAIN SELECT avg(json_get_int(doc, 'r')) AS a FROM {t}",
        "indexed",
    );
    let computed = plan
        .lines()
        .filter(|line| line.contains("Exec"))
        .map(|line| {
            let line = match line.find("DataSourceExec") {
                Some(_) => scan_projection(line),
                None => line,
            };
            line.matches("json_get_int(").count()
        })
        .sum::<usize>();
    assert_eq!(computed, 1, "{plan}");
    // An aggregate a NULL value counts in, or one per group, reads every row.
    for query in [
        "SELECT count(*) AS c, max(json_get_int(doc, 'r')) AS m FROM {t}",
        "SELECT json_get_int(doc, 'n') AS n, max(json_get_int(doc, 'r')) AS m \
         FROM {t} GROUP BY n",
    ] {
        assert_eq!(scan_rows(&db, query, "indexed"), rows, "{query}");
    }
}

/// A value at a path a superfile lists but does not type, past its cap, is
/// read from the superfile's overflow column, not from the documents: the
/// scan's page reads, the overflow column's included, are a small part of
/// those of a scan that parses, with no `json_path` index to narrow it, and
/// it answers the same.
#[test]
fn a_value_at_an_overflowed_path_reads_no_documents() {
    let dir = TempDir::new().expect("tempdir");
    let db = connect(dir.path().to_str().expect("utf-8 path")).expect("connect");
    for (table, spec) in [
        ("plain", IndexSpec::new()),
        (
            "overflowed",
            IndexSpec::new().json_paths(JsonPaths::new("doc").cap(1)),
        ),
    ] {
        let t = db.create_table(table, schema(), spec).expect("create");
        for file in 0..PADDED_FILES {
            t.append(&padded_rows(file), None).expect("append");
        }
    }
    for query in [
        "SELECT count(*) AS c FROM {t} WHERE json_get_int(doc, 'r') > 0",
        "SELECT avg(json_get_int(doc, 'r')) AS a, max(json_get_int(doc, 'r')) AS m FROM {t}",
        "SELECT json_get_int(doc, 'n') AS n, count(json_get_str(doc, 'r')) AS c \
         FROM {t} GROUP BY n ORDER BY n",
        "SELECT seq, json_get_float(doc, 'r') AS r FROM {t} \
         WHERE json_get_float(doc, 'r') BETWEEN -10 AND 10 ORDER BY seq",
    ] {
        assert_eq!(
            cells(&db, query, "overflowed"),
            cells(&db, query, "plain"),
            "{query}"
        );
        let page_bytes = |table| with_op_stats(|| cells(&db, query, table)).1.sql_page_bytes;
        let (parsed, read) = (page_bytes("plain"), page_bytes("overflowed"));
        assert!(
            read > 0 && read * 20 < parsed,
            "{query}: read {read} bytes, parsing reads {parsed}"
        );
    }
}

/// Superfile `file` of the statistics tables: an integer, a float and a
/// boolean in each document, now and then missing or of another type.
fn stats_rows(file: i64) -> RecordBatch {
    let first = file * ROWS_PER_FILE;
    let docs = (first..first + ROWS_PER_FILE)
        .map(|seq| {
            let i = (seq * 7919) % 1000 - 500 + file * 100;
            match seq % 50 {
                0 => None,
                1 => Some(r#"{"i":"text","b":3}"#.to_string()),
                2 => Some("{}".to_string()),
                _ => Some(format!(
                    r#"{{"i":{i},"f":{f},"b":{b}}}"#,
                    f = i as f64 + 0.5,
                    b = seq % 3 == 0
                )),
            }
        })
        .collect::<Vec<_>>();
    RecordBatch::try_new(
        schema(),
        vec![
            Arc::new(Int64Array::from_iter_values(first..first + ROWS_PER_FILE)),
            Arc::new(LargeStringArray::from(docs)),
        ],
    )
    .expect("batch")
}

/// `MIN`, `MAX` and `COUNT` of a JSON value on a path every superfile types
/// are answered from the typed columns' statistics, reading no row; a
/// superfile with deleted rows is scanned for its share, and the answers
/// are those of a table that types no path throughout.
#[test]
fn min_max_and_count_on_a_typed_path_read_no_rows() {
    let dir = TempDir::new().expect("tempdir");
    let db = connect(dir.path().to_str().expect("utf-8 path")).expect("connect");
    for (table, spec) in [
        ("plain", IndexSpec::new()),
        ("typed", IndexSpec::new().json_paths("doc")),
    ] {
        let t = db.create_table(table, schema(), spec).expect("create");
        for file in 0..FILES {
            t.append(&stats_rows(file), None).expect("append");
        }
    }
    let queries = [
        "SELECT min(json_get_int(doc, 'i')) AS lo, max(json_get_int(doc, 'i')) AS hi, \
         count(json_get_int(doc, 'i')) AS c FROM {t}",
        "SELECT min(json_get_float(doc, 'f')) AS lo, count(json_get_float(doc, 'f')) AS c FROM {t}",
        "SELECT max(json_get_float(doc, 'i')) AS hi FROM {t}",
        "SELECT count(json_get_bool(doc, 'b')) AS c, min(json_get_bool(doc, 'b')) AS lo FROM {t}",
    ];
    let reads = |query: &str| {
        answer(&db, &format!("EXPLAIN {query}"), "typed")
            .lines()
            .find(|line| line.contains("DataSourceExec"))
            .map(str::to_owned)
    };
    for query in queries {
        assert_eq!(
            answer(&db, query, "typed"),
            answer(&db, query, "plain"),
            "{query}"
        );
        assert_eq!(reads(query), None, "{query} reads rows");
    }
    // `MIN` beside an aggregate the statistics do not answer, under a filter,
    // or of a cast, which orders the values its own way, and `MAX` of a float,
    // whose bounds leave out a NaN, are scanned as before.
    for query in [
        "SELECT max(json_get_float(doc, 'f')) AS hi FROM {t}",
        "SELECT min(CAST(json_get_int(doc, 'i') AS VARCHAR)) AS lo, \
         max(CAST(json_get_int(doc, 'i') AS VARCHAR)) AS hi FROM {t}",
        "SELECT min(json_get_int(doc, 'i')) AS lo, sum(json_get_int(doc, 'i')) AS s FROM {t}",
        "SELECT min(json_get_int(doc, 'i')) AS lo FROM {t} WHERE seq > 10",
    ] {
        assert_eq!(
            answer(&db, query, "typed"),
            answer(&db, query, "plain"),
            "{query}"
        );
        assert!(reads(query).is_some(), "{query} is scanned");
    }
    // A NaN is left out of a float column's bounds, and `MAX` returns it.
    for (table, spec) in [
        ("nan_plain", IndexSpec::new()),
        ("nan_typed", IndexSpec::new().json_paths("doc")),
    ] {
        let batch = RecordBatch::try_new(
            schema(),
            vec![
                Arc::new(Int64Array::from_iter_values(0..3)),
                Arc::new(LargeStringArray::from(vec![
                    Some(r#"{"f":1.5}"#),
                    Some(r#"{"f":"NaN"}"#),
                    Some(r#"{"f":2.5}"#),
                ])),
            ],
        )
        .expect("batch");
        let t = db.create_table(table, schema(), spec).expect("create");
        t.append(&batch, None).expect("append");
    }
    let query =
        "SELECT max(json_get_float(doc, 'f')) AS hi, min(json_get_float(doc, 'f')) AS lo FROM {t}";
    assert_eq!(
        answer(&db, query, "nan_typed"),
        answer(&db, query, "nan_plain")
    );
    for table in ["plain", "typed"] {
        db.open_table(table)
            .expect("open")
            .delete(col("seq").eq(lit(ROWS_PER_FILE + 5)))
            .expect("delete");
    }
    for query in queries {
        assert_eq!(
            answer(&db, query, "typed"),
            answer(&db, query, "plain"),
            "{query}"
        );
        let plan = answer(&db, &format!("EXPLAIN {query}"), "typed");
        assert!(
            plan.contains(&format!("scans 1 superfiles; {} answered", FILES - 1)),
            "{query}: {plan}"
        );
    }
}

/// The `projection=[...]` of a scan's line in an `EXPLAIN`, or nothing when
/// the scan projects plain columns only.
fn scan_projection(line: &str) -> &str {
    line.find("projection=[")
        .map(|start| {
            let rest = &line[start..];
            &rest[..rest.find(']').map_or(rest.len(), |end| end + 1)]
        })
        .unwrap_or("")
}

// A field of a JSON column searched by name (`doc.answer.comment`) answers
// as a text column holding the field's text would: the same rows, the same
// BM25 scores and the same order, through every search function, and
// through deletes and a merge.

/// Words the generated fields draw from; the first few are common, the
/// last rare.
const FIELD_WORDS: [&str; 8] = [
    "alpha", "beta", "gamma", "delta", "omega", "sigma", "kappa", "rare",
];
/// Rows per file of the field tables.
const FIELD_ROWS_PER_FILE: i64 = 400;
/// Files of the field tables.
const FIELD_FILES: i64 = 3;
/// A `k` past every match: the whole ranking is compared.
const ALL: usize = 100_000;
/// Decimal places scores are compared at.
const SCORE_PLACES: i32 = 4;

/// Some words from [`FIELD_WORDS`], common ones more often.
fn some_words(rng: &mut StdRng, at_most: usize) -> Vec<&'static str> {
    let n = rng.random_range(0..=at_most);
    (0..n)
        .map(|_| {
            let skewed = rng.random_range(0..FIELD_WORDS.len() * FIELD_WORDS.len());
            FIELD_WORDS[skewed.isqrt()]
        })
        .collect()
}

/// A row: its JSON document, and the text a column of `answer.comment` and
/// one of `title` would hold.
struct FieldRow {
    doc: Option<String>,
    comment: Option<String>,
    title: Option<String>,
}

fn field_row(rng: &mut StdRng) -> FieldRow {
    if rng.random_range(0..40) == 0 {
        return FieldRow {
            doc: None,
            comment: None,
            title: None,
        };
    }
    let words = some_words(rng, 6);
    // The comment in each shape a field takes: a string (sometimes with
    // escapes, sometimes one fixed value an exact match finds whole), a list
    // of strings, a number, null, or nothing.
    let (json, comment) = match rng.random_range(0..12) {
        0 => (None, None),
        1 => (Some("null".to_string()), None),
        2 => (Some("42".to_string()), Some("42".to_string())),
        3 => {
            let (a, b) = words.split_at(words.len() / 2);
            let (a, b) = (a.join(" "), b.join(" "));
            (
                Some(format!(r#"["{a}",null,"{b}"]"#)),
                Some(format!("{a}\n{b}")),
            )
        }
        4 => {
            let text = words.join(" ");
            (
                Some(format!(r#""say \"{text}\" caf\u00e9""#)),
                Some(format!("say \"{text}\" café")),
            )
        }
        5 => (
            Some(r#""alpha beta""#.to_string()),
            Some("alpha beta".to_string()),
        ),
        // A list of numbers written with no space: one word of the
        // document (`7,42,3`), one word per item of the field.
        6 => {
            let n = rng.random_range(0..5);
            (Some(format!("[7,42,{n}]")), Some(format!("7\n42\n{n}")))
        }
        // A word only an escape reaches: the document reads `nzeta`.
        7 => (
            Some(r#""x\nzeta""#.to_string()),
            Some("x\nzeta".to_string()),
        ),
        _ => {
            let text = words.join(" ");
            (Some(format!(r#""{text}""#)), Some(text))
        }
    };
    let title = some_words(rng, 3).join(" ");
    // Words elsewhere in the document, so the document's words are not the
    // field's.
    let other = some_words(rng, 8).join(" ");
    let mut doc = format!(r#"{{"title":"{title}","other":"{other}","answer":{{"#);
    if let Some(json) = &json {
        doc.push_str(&format!(r#""comment":{json},"#));
    }
    doc.push_str(r#""n":1}}"#);
    FieldRow {
        doc: Some(doc),
        comment,
        title: Some(title),
    }
}

fn field_schemas() -> (Arc<Schema>, Arc<Schema>) {
    let json = Arc::new(Schema::new(vec![
        Field::new("seq", DataType::Int64, false),
        Field::new("doc", DataType::LargeUtf8, true),
    ]));
    let promoted = Arc::new(Schema::new(vec![
        Field::new("seq", DataType::Int64, false),
        Field::new("comment", DataType::LargeUtf8, true),
        Field::new("title", DataType::LargeUtf8, true),
    ]));
    (json, promoted)
}

/// `fielded` holds the documents in a JSON column; `promoted` holds the two
/// fields' texts as text columns.
fn create_field_tables(db: &Connection) -> usize {
    let (json, promoted) = field_schemas();
    let fielded = db
        .create_table(
            "fielded",
            Arc::clone(&json),
            IndexSpec::new()
                .fts(json_path_index())
                .json_paths(JsonPaths::new("doc").cap(CAP)),
        )
        .expect("create fielded");
    let columns = db
        .create_table(
            "promoted",
            Arc::clone(&promoted),
            // With positions, as the JSON column's path words have them, so
            // a phrase is answered on both.
            IndexSpec::new()
                .fts(FtsField::new("comment").positions(true))
                .fts(FtsField::new("title").positions(true)),
        )
        .expect("create promoted");
    let mut rng = StdRng::seed_from_u64(7);
    let mut documents = 0;
    for file in 0..FIELD_FILES {
        let seqs: Vec<i64> =
            (file * FIELD_ROWS_PER_FILE..(file + 1) * FIELD_ROWS_PER_FILE).collect();
        let rows: Vec<FieldRow> = seqs.iter().map(|_| field_row(&mut rng)).collect();
        documents += rows.iter().filter(|row| row.doc.is_some()).count();
        let text = |pick: fn(&FieldRow) -> Option<String>| {
            Arc::new(LargeStringArray::from(
                rows.iter().map(pick).collect::<Vec<_>>(),
            ))
        };
        let seq = Arc::new(Int64Array::from(seqs.clone()));
        fielded
            .append(
                &RecordBatch::try_new(
                    Arc::clone(&json),
                    vec![seq.clone(), text(|r| r.doc.clone())],
                )
                .expect("json batch"),
                None,
            )
            .expect("append fielded");
        columns
            .append(
                &RecordBatch::try_new(
                    Arc::clone(&promoted),
                    vec![seq, text(|r| r.comment.clone()), text(|r| r.title.clone())],
                )
                .expect("promoted batch"),
                None,
            )
            .expect("append promoted");
    }
    documents
}

/// A search statement over `{t}`, with `{comment}` and `{title}` naming the
/// table's comment and title.
const FIELD_SEARCHES: &[&str] = &[
    "SELECT seq, round(score, {p}) AS s FROM bm25_search('{t}', '{comment}', 'alpha', {all}) ORDER BY s DESC, seq",
    "SELECT seq, round(score, {p}) AS s FROM bm25_search('{t}', '{comment}', 'rare kappa', {all}) ORDER BY s DESC, seq",
    "SELECT seq, round(score, {p}) AS s FROM bm25_search('{t}', '{comment}', 'alpha beta', {all}, 'and') ORDER BY s DESC, seq",
    "SELECT seq, round(score, {p}) AS s FROM bm25_search('{t}', '{comment}', '+gamma delta', {all}) ORDER BY s DESC, seq",
    "SELECT seq, round(score, {p}) AS s FROM bm25_search('{t}', '{comment}', '\"alpha beta\"', {all}) ORDER BY s DESC, seq",
    "SELECT seq, round(score, {p}) AS s FROM bm25_search('{t}', '{comment}', 'alpha -beta', {all}) ORDER BY s DESC, seq",
    "SELECT seq, round(score, {p}) AS s FROM bm25_search('{t}', '{comment}', 'say caf\u{e9} 42', {all}) ORDER BY s DESC, seq",
    "SELECT round(score, {p}) AS s FROM bm25_search('{t}', '{comment}', 'alpha omega', 10)",
    "SELECT seq, round(score, {p}) AS s FROM bm25_search('{t}', '{comment}', 'alpha omega', 10) WHERE seq % 3 = 0 ORDER BY s DESC, seq",
    "SELECT seq, round(score, {p}) AS s FROM bm25_search_prefix('{t}', '{comment}', 'ka', {all}) ORDER BY s DESC, seq",
    r#"SELECT seq, round(score, {p}) AS s FROM bm25_search_fields('{t}', '[{"query": "alpha sigma", "fields": ["{comment}", "{title}"]}]', {all}) ORDER BY s DESC, seq"#,
    "SELECT seq FROM token_match('{t}', '{comment}', 'alpha beta') ORDER BY seq",
    "SELECT seq FROM token_match('{t}', '{comment}', '+alpha -beta') ORDER BY seq",
    "SELECT count(*) AS c FROM token_match('{t}', '{comment}', 'rare')",
    "SELECT seq FROM token_match('{t}', '{comment}', 'omega') WHERE seq < 500 ORDER BY seq",
    "SELECT seq FROM exact_match('{t}', '{comment}', 'alpha beta') ORDER BY seq",
    "SELECT seq FROM exact_match('{t}', '{comment}', '42') ORDER BY seq",
    "SELECT seq, round(score, {p}) AS s FROM bm25_search('{t}', '{comment}', '42', {all}) ORDER BY s DESC, seq",
    "SELECT seq, round(score, {p}) AS s FROM bm25_search('{t}', '{comment}', '3 alpha', {all}) ORDER BY s DESC, seq",
    "SELECT seq FROM token_match('{t}', '{comment}', '7') ORDER BY seq",
    "SELECT seq FROM token_match('{t}', '{comment}', 'zeta') ORDER BY seq",
    "SELECT seq, round(score, {p}) AS s FROM bm25_search_prefix('{t}', '{comment}', 'ze', {all}) ORDER BY s DESC, seq",
    "SELECT seq, round(score, {p}) AS s FROM bm25_search_prefix('{t}', '{comment}', '4', {all}) ORDER BY s DESC, seq",
    "SELECT round(score, {p}) AS s FROM bm25_search('{t}', '{comment}', 'alpha', 10)",
    "SELECT seq, round(score, {p}) AS s FROM bm25_search('{t}', '{comment}', 'gamma', 10) WHERE seq % 3 = 0 ORDER BY s DESC, seq",
];

fn field_answer(db: &Connection, search: &str, table: &str) -> String {
    let (comment, title) = match table {
        "fielded" => ("doc.answer.comment", "doc.title"),
        _ => ("comment", "title"),
    };
    let sql = search
        .replace("{t}", table)
        .replace("{comment}", comment)
        .replace("{title}", title)
        .replace("{p}", &SCORE_PLACES.to_string())
        .replace("{all}", &ALL.to_string());
    let batches = db.query_sql(&sql).unwrap_or_else(|e| panic!("{sql}: {e}"));
    pretty_format_batches(&batches).expect("format").to_string()
}

fn assert_fields_answer_as_columns(db: &Connection, when: &str) {
    for search in FIELD_SEARCHES {
        let fielded = field_answer(db, search, "fielded");
        assert_eq!(
            fielded,
            field_answer(db, search, "promoted"),
            "{when}: {search}"
        );
        assert!(
            fielded.lines().count() > 4,
            "{when}: {search} matched no row, so it compares nothing"
        );
    }
}

#[test]
fn a_json_field_searches_as_a_column_of_its_text() {
    let dir = TempDir::new().expect("tempdir");
    let db = connect(dir.path().to_str().expect("utf-8 path")).expect("connect");
    create_field_tables(&db);
    assert_fields_answer_as_columns(&db, "as loaded");

    for table in ["fielded", "promoted"] {
        db.open_table(table)
            .expect("open")
            .delete(col("seq").lt(lit(150_i64)))
            .expect("delete");
    }
    assert_fields_answer_as_columns(&db, "after a delete");

    for table in ["fielded", "promoted"] {
        db.open_table(table)
            .expect("open")
            .optimize(&OptimizeOptions::compact(CompactionSettings {
                target_superfile_size_mb: 1,
                min_fill_percent: 1,
                ..CompactionSettings::default()
            }))
            .expect("optimize");
    }
    assert_fields_answer_as_columns(&db, "after a merge");
}

/// `json_field_text` reads each field as the promoted column holds it: a
/// string unescaped, a number as written, a list of strings one to a line,
/// and null where the field is null or missing, row for row.
#[test]
fn json_field_text_reads_a_field_as_its_promoted_column() {
    let dir = TempDir::new().expect("tempdir");
    let db = connect(dir.path().to_str().expect("utf-8 path")).expect("connect");
    create_field_tables(&db);
    let rows = |sql: &str| {
        let batches = db.query_sql(sql).unwrap_or_else(|e| panic!("{sql}: {e}"));
        pretty_format_batches(&batches).expect("format").to_string()
    };
    for (read, column) in [
        ("json_field_text(doc, 'answer', 'comment')", "comment"),
        ("json_field_text(doc, 'title')", "title"),
    ] {
        let fielded = rows(&format!(
            "SELECT seq, {read} AS v FROM fielded ORDER BY seq"
        ));
        assert_eq!(
            fielded,
            rows(&format!(
                "SELECT seq, {column} AS v FROM promoted ORDER BY seq"
            )),
            "{read}"
        );
    }
    assert_eq!(
        rows("SELECT count(json_field_text(doc, 'answer')) AS c FROM fielded"),
        rows("SELECT 0 AS c"),
        "an object is no field's text"
    );
}

#[test]
fn a_json_field_search_refuses_what_it_cannot_answer() {
    let dir = TempDir::new().expect("tempdir");
    let db = connect(dir.path().to_str().expect("utf-8 path")).expect("connect");
    create_field_tables(&db);
    let refused = |sql: &str, says: &str| {
        let error = db.query_sql(sql).expect_err(sql).to_string();
        assert!(error.contains(says), "{sql}: {error}");
    };
    refused(
        "SELECT seq FROM bm25_search('fielded', 'doc.answer.comment', 'alph~1', 5)",
        "fuzzy",
    );
    refused(
        "SELECT seq FROM bm25_search('fielded', 'doc.answer.comment', '\"alpha beta\"~2', 5)",
        "slop",
    );
    refused(
        "SELECT seq FROM bm25_search('fielded', 'doc.answer.comment', '-alpha', 5)",
        "negat",
    );
    refused(
        "SELECT seq FROM bm25_search('fielded', 'doc.answer[]', 'alpha', 5)",
        "array step",
    );
    // A field no row holds matches nothing.
    let none = db
        .query_sql("SELECT seq FROM bm25_search('fielded', 'doc.nowhere', 'alpha', 5)")
        .expect("search a field no row holds");
    assert_eq!(none.iter().map(RecordBatch::num_rows).sum::<usize>(), 0);
}

/// Rows the memory-budget table holds.
const BUDGET_ROWS: i64 = 60_000;
/// The connection budget its bounded searches run under: far less than its
/// matching rows would take kept whole.
const BUDGET_BYTES: u64 = 768 * 1024;
/// A budget for the SQL prefix search: SQL's own share of a query's budget
/// and room for the rows a ranked search keeps, far below the rows its
/// words match.
const SQL_BUDGET_BYTES: u64 = 16 * 1024 * 1024;
/// A budget below what an unranked match of every row keeps.
const TIGHT_BUDGET_BYTES: u64 = 64 * 1024;
/// Most times a row's field `c` holds `common`.
const COMMON_REPEATS: i64 = 13;
/// Most times a row's field `c` holds `filler`.
const FILLER_REPEATS: i64 = 11;
/// Distinct `w…` words across the rows' field `c`, for a prefix to expand
/// to.
const PREFIX_WORDS: i64 = 97;

/// Documents whose field `c` holds `common` a few times among a few other
/// words, so the rows rank at many distinct scores, and whose field `s`
/// holds `ok` in every row, so every row ties.
fn common_rows(first: i64, n: i64) -> RecordBatch {
    let seqs: Vec<i64> = (first..first + n).collect();
    let docs: Vec<Option<String>> = seqs
        .iter()
        .map(|&seq| {
            let mut words = vec!["common".to_owned(); (seq % COMMON_REPEATS + 1) as usize];
            words.extend(repeat_n(
                "filler".to_owned(),
                (seq % FILLER_REPEATS) as usize,
            ));
            words.push(format!("w{}", seq % PREFIX_WORDS));
            Some(format!(
                r#"{{"c":"{}","s":"ok","n":{seq}}}"#,
                words.join(" ")
            ))
        })
        .collect();
    RecordBatch::try_new(
        schema(),
        vec![
            Arc::new(Int64Array::from(seqs)),
            Arc::new(LargeStringArray::from(docs)),
        ],
    )
    .expect("batch")
}

/// What a field search keeps of a superfile's matching rows is charged to
/// the connection's memory budget, and a ranked search keeps about `k` of
/// them whatever it matches: a search of one word, of several words, of a
/// phrase or of a prefix, and one whose every row ties, each fits a budget
/// far below its matching rows and answers as it does unbounded. Unranked,
/// a match keeps every matching row, and does not fit a tighter one.
#[test]
fn a_json_field_search_keeps_its_rows_within_the_memory_budget() {
    let dir = TempDir::new().expect("tempdir");
    let root = dir.path().to_str().expect("utf-8 path");
    {
        let db = connect(root).expect("connect");
        let table = db
            .create_table(
                "t",
                schema(),
                IndexSpec::new()
                    .fts(json_path_index())
                    .json_paths(JsonPaths::new("doc").cap(CAP)),
            )
            .expect("create");
        table
            .append(&common_rows(0, BUDGET_ROWS), None)
            .expect("append");
    }
    let unbounded = connect(root).expect("connect");
    let bounded = connect_with(
        root,
        ConnectOptions::new().with_connection_memory_budget_bytes(BUDGET_BYTES),
    )
    .expect("connect with a budget");
    let column = |batches: Vec<RecordBatch>| -> Vec<i64> {
        batches
            .iter()
            .flat_map(|b| b.column(0).as_primitive::<Int64Type>().values().to_vec())
            .collect()
    };
    let ranked = |db: &Connection, field: &str, query: &str| -> Result<Vec<i64>, String> {
        db.open_table("t")
            .expect("open")
            .bm25_search(field, query, 10, Bm25SearchOptions::new(), Some(&["seq"]))
            .map(column)
            .map_err(|e| e.to_string())
    };
    for (field, query) in [
        ("doc.c", "common"),
        ("doc.c", "common filler"),
        ("doc.c", "\"common filler\" w3"),
        ("doc.s", "ok"),
    ] {
        let best = ranked(&bounded, field, query).unwrap_or_else(|e| panic!("{query}: {e}"));
        assert_eq!(best.len(), 10, "{query}");
        assert_eq!(
            best,
            ranked(&unbounded, field, query).expect("unbounded"),
            "{query}"
        );
    }
    // SQL reserves its own share of the budget before it runs, so the
    // prefix search, which only SQL offers, runs under a budget that holds
    // that share and far less than the rows its words match.
    let sql_bounded = connect_with(
        root,
        ConnectOptions::new().with_connection_memory_budget_bytes(SQL_BUDGET_BYTES),
    )
    .expect("connect with a budget for SQL");
    let prefix =
        "SELECT seq FROM bm25_search_prefix('t', 'doc.c', 'w', 10) ORDER BY score DESC, seq";
    let best = sql_bounded
        .query_sql(prefix)
        .map(column)
        .unwrap_or_else(|e| panic!("prefix: {e}"));
    assert_eq!(best.len(), 10, "prefix");
    assert_eq!(
        best,
        column(unbounded.query_sql(prefix).expect("unbounded"))
    );
    let tight = connect_with(
        root,
        ConnectOptions::new().with_connection_memory_budget_bytes(TIGHT_BUDGET_BYTES),
    )
    .expect("connect with a tight budget");
    let every = |db: &Connection| {
        db.open_table("t")
            .expect("open")
            .token_match("doc.s", "ok", BoolMode::Or, Some(&["seq"]))
            .map(column)
            .map_err(|e| e.to_string())
    };
    let error = every(&tight).expect_err("an unranked match keeps every row");
    assert!(error.contains("JSON field"), "{error}");
    assert_eq!(
        every(&unbounded).expect("unbounded").len(),
        BUDGET_ROWS as usize
    );
}

/// A search returns a field named in its projection as the promoted
/// column holds it, row for row, whichever column it searched.
#[test]
fn a_search_projects_a_json_field_as_its_promoted_column() {
    let dir = TempDir::new().expect("tempdir");
    let db = connect(dir.path().to_str().expect("utf-8 path")).expect("connect");
    create_field_tables(&db);
    let rows = |table: &str, search: &str, projection: &[&str]| {
        let mut batches = db
            .open_table(table)
            .expect("open")
            .token_match(search, "alpha", BoolMode::Or, Some(projection))
            .unwrap_or_else(|e| panic!("{table} {projection:?}: {e}"));
        batches.retain(|batch| batch.num_rows() > 0);
        let rows = concat_batches(&batches[0].schema(), &batches).expect("concat");
        let order = sort_to_indices(rows.column(0), None, None).expect("order by seq");
        let sorted: Vec<_> = rows
            .columns()
            .iter()
            .map(|column| take(column, &order, None).expect("take"))
            .collect();
        let values: Vec<Vec<Option<String>>> = sorted[1..]
            .iter()
            .map(|column| {
                let text = cast(column, &DataType::LargeUtf8).expect("as text");
                text.as_string::<i64>()
                    .iter()
                    .map(|v| v.map(str::to_owned))
                    .collect()
            })
            .collect();
        (rows.num_rows(), values)
    };
    let (fielded_rows, fielded) = rows(
        "fielded",
        "doc.answer.comment",
        &["seq", "doc.answer.comment", "doc.title"],
    );
    let (promoted_rows, promoted) = rows("promoted", "comment", &["seq", "comment", "title"]);
    assert!(
        fielded_rows > 0,
        "the search matched no row, so it compares nothing"
    );
    assert_eq!(fielded_rows, promoted_rows);
    assert_eq!(fielded, promoted);

    let error = db
        .open_table("fielded")
        .expect("open")
        .token_match(
            "doc.answer.comment",
            "alpha",
            BoolMode::Or,
            Some(&["doc.answer[]"]),
        )
        .expect_err("an array step names no field")
        .to_string();
    assert!(error.contains("array step"), "{error}");
}

/// What the path dictionaries of a table's superfiles record of one path,
/// summed.
#[derive(Debug, Default, PartialEq, Eq)]
struct PathSums {
    rows: u64,
    integers: u64,
    strings: u64,
    int_bounds: Option<(i64, i64)>,
}

#[test]
fn a_superfile_lists_what_its_path_dictionary_records_of_each_path() {
    let dir = TempDir::new().expect("tempdir");
    let db = connect(dir.path().to_str().expect("utf-8 path")).expect("connect");
    let documents = create_field_tables(&db) as u64;
    let mut summed: BTreeMap<String, PathSums> = BTreeMap::new();
    for file in superfiles(dir.path(), "fielded") {
        let reader = SuperfileReader::open(Bytes::from(fs::read(&file).expect("read superfile")))
            .expect("open superfile");
        assert_eq!(
            block_on(reader.json_path_summaries("seq")).expect("a column with no dictionary"),
            None
        );
        let summaries = block_on(reader.json_path_summaries("doc"))
            .expect("summaries")
            .expect("every superfile of the table keeps a dictionary for doc");
        for path in summaries {
            assert!(path.text_rows <= path.rows, "{path:?}");
            let sum = summed.entry(path.path.clone()).or_default();
            sum.rows += path.rows;
            sum.integers += path.integers;
            sum.strings += path.strings;
            sum.int_bounds = match (sum.int_bounds, path.int_bounds) {
                (Some((lo, hi)), Some((l, h))) => Some((lo.min(l), hi.max(h))),
                (a, b) => a.or(b),
            };
        }
    }
    let n = summed
        .get(".answer.n")
        .expect("the number every document holds");
    assert_eq!(
        *n,
        PathSums {
            rows: documents,
            integers: documents,
            strings: 0,
            int_bounds: Some((1, 1)),
        }
    );
    let title = summed
        .get(".title")
        .expect("the title every document holds");
    assert_eq!((title.rows, title.strings), (documents, documents));
    assert!(summed.contains_key(".answer.comment"));
}

/// A key that spells a position reads an array's element where the path
/// reaches an array, and an object's member where it reaches an object. A
/// typed path holds object members only, so a call naming such a key reads
/// the documents, and answers as a plain table does.
#[test]
fn a_key_that_spells_a_position_reads_arrays_and_objects_alike() {
    let dir = TempDir::new().expect("tempdir");
    let db = connect(dir.path().to_str().expect("utf-8 path")).expect("connect");
    let plain = db
        .create_table("plain", schema(), IndexSpec::new().fts(json_path_index()))
        .expect("create plain");
    let typed = db
        .create_table(
            "typed",
            schema(),
            IndexSpec::new()
                .fts(json_path_index())
                .json_paths(JsonPaths::new("doc").cap(CAP)),
        )
        .expect("create typed");
    let seqs: Vec<i64> = (0..100).collect();
    let docs: Vec<Option<String>> = seqs
        .iter()
        .map(|&seq| {
            Some(if seq % 10 == 0 {
                r#"{"m":[7,8]}"#.to_owned()
            } else {
                r#"{"m":{"1":5}}"#.to_owned()
            })
        })
        .collect();
    let batch = RecordBatch::try_new(
        schema(),
        vec![
            Arc::new(Int64Array::from(seqs)),
            Arc::new(LargeStringArray::from(docs)),
        ],
    )
    .expect("batch");
    plain.append(&batch, None).expect("append plain");
    typed.append(&batch, None).expect("append typed");
    for query in [
        "SELECT count(*) AS c FROM {t} WHERE json_get_int(doc, 'm', '1') = 8",
        "SELECT count(*) AS c FROM {t} WHERE json_get_int(doc, 'm', '1') = 5",
        "SELECT sum(json_get_int(doc, 'm', '1')) AS s FROM {t}",
        "SELECT count(*) AS c FROM {t} WHERE json_get_int(doc, 'm', '-1') = 8",
    ] {
        assert_eq!(
            answer(&db, query, "typed"),
            answer(&db, query, "plain"),
            "{query}"
        );
    }
    assert_eq!(
        answer(
            &db,
            "SELECT count(*) AS c FROM {t} WHERE json_get_int(doc, 'm', '1') = 8",
            "plain"
        ),
        answer(&db, "SELECT 10 AS c", "plain"),
        "the arrays' second elements"
    );
}
