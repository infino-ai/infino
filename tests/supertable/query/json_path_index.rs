// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! The `json_path` analyzer: a text column of JSON documents indexed by
//! path, and the JSON functions answered from that index.
//!
//! The fixture holds the same documents five times: a `json_path` column
//! (a full-text column is `LargeUtf8`), and one column with no index per
//! string type. Every pushed-down predicate is run on the indexed column
//! and on the unindexed ones, and must return the same rows: the index only
//! chooses which rows the function reads. A last copy under `standard` pins
//! that a column-wide search on a `json_path` column finds the same rows,
//! with the same BM25 scores, as a `standard` index does.
//!
//! The documents are built to break a careless index: keys holding dots,
//! brackets, the separator and nothing at all; strings past the indexed
//! head; arrays of strings and of objects; nulls, numbers, booleans; text
//! that is not JSON, JSON that is not an object, JSON that stops part way,
//! and documents past the node and depth bounds whose unindexed part holds
//! the value a query asks for.

#![deny(clippy::unwrap_used)]

use std::{
    collections::{BTreeSet, HashMap},
    sync::{Arc, Mutex},
};

use arrow::util::display::array_value_to_string;
use bytes::Bytes;
use infino::{
    Analyzer, Bm25SearchOptions, BoolMode, Connection, FtsField, IndexSpec,
    arrow_array::{
        Array, ArrayRef, Float32Array, Int64Array, LargeStringArray, RecordBatch, StringArray,
        StringViewArray,
    },
    arrow_schema::{DataType, Field, Schema},
    connect,
    superfile::{SuperfileReader, builder::FtsConfig},
    supertable::{
        Supertable, SupertableOptions,
        manifest::SuperfileUri,
        reader_cache::{InMemoryReaderCache, ReaderCacheError, SuperfileReaderCache},
    },
    test_helpers::{build_title_batch, schema_id_title},
};
use tempfile::TempDir;

/// The table every equivalence test creates.
const TABLE: &str = "docs";

/// Rows per appended batch; each append is its own superfile.
const ROWS_PER_BATCH: usize = 60;

/// Appended batches.
const BATCHES: usize = 4;

/// The `json_path` column.
const JSON: &str = "doc";

/// The `json_path` column indexed with token positions.
const JSON_POSITIONED: &str = "doc_pos";

/// The same documents with no index, in the other string types.
const RAW_OTHER_TYPES: [&str; 2] = ["raw_utf8", "raw_view"];

/// The same documents with no index: what every predicate is checked
/// against.
const RAW: &str = "raw";

/// The same documents under `standard`.
const STANDARD: &str = "std";

/// The same documents under `standard`, with token positions.
const STANDARD_POSITIONED: &str = "std_pos";

/// Each `json_path` column, and the `standard` column indexed alike.
const SEARCH_PAIRS: [(&str, &str); 2] = [(JSON, STANDARD), (JSON_POSITIONED, STANDARD_POSITIONED)];

/// Keys past the node bound that pad the over-bound documents.
const OVER_BOUND_KEYS: usize = 10_001;

/// Nesting past the depth bound.
const OVER_BOUND_DEPTH: usize = 70;

/// Bytes of the shared start of the long strings, past the indexed head.
const LONG_SHARED_BYTES: usize = 300;

/// Rows a column-wide BM25 search asks for: more than any query matches,
/// so no tie at the cut can differ between the two columns.
const BM25_K: usize = 1_000;

/// Superfiles of the skip fixture.
const SKIP_SUPERFILES: usize = 4;

/// Threads of the skip fixture's writer pool.
const SKIP_POOL_THREADS: usize = 1;

/// A control character that is also the index's path separator.
const SEP: char = '\u{1f}';

/// A string's first character that word segmentation joins to the quote
/// written before it: a combining vowel sign, a letter of its own when the
/// string is read alone.
const JOINING_FIRST: &str = "\u{93f}";

/// Kinds of document the fixture cycles through: row `i` is of kind
/// `i % DOCUMENT_KINDS`.
const DOCUMENT_KINDS: usize = 20;

/// The shared start of the long strings.
fn long_shared() -> String {
    "L".repeat(LONG_SHARED_BYTES)
}

/// The document of row `i`, or `None` for a SQL NULL.
fn document(i: usize) -> Option<String> {
    let tiers = ["gold", "silver", "bronze", "Gold", "gold plus"];
    let names = ["alice smith", "bob jones", "smith alice", "carol", "Alice"];
    let emails = [
        "ops@x.com",
        "ops@y.org",
        "dev@x.com",
        "Ops@x.com",
        "ops",
        "",
    ];
    let tier = tiers[i % tiers.len()];
    let name = names[i % names.len()];
    let email = emails[i % emails.len()];
    Some(match i % DOCUMENT_KINDS {
        0 => format!(
            r#"{{"tier":"{tier}","user":{{"email":"{email}","name":"{name}"}},"tags":["red","blue"],"n":{i},"flag":true,"nul":null}}"#
        ),
        1 => format!(r#"{{"a.b":"{tier}","a":{{"b":"other"}},"":"empty key","x\u001fy":"v"}}"#),
        2 => format!(r#"{{"tags":[{{"name":"{name}"}},{{"name":"zed"}}],"tier":["{tier}"]}}"#),
        3 => format!(
            r#"{{"long":"{}{i}","user":{{"email":"{email}"}}}}"#,
            long_shared()
        ),
        4 => "not json".to_owned(),
        5 => r#"["tier","gold"]"#.to_owned(),
        6 => format!(r#"{{"tier":"{tier}","user":"#),
        7 => return None,
        8 => format!(r#""{tier}""#),
        9 => {
            // Past the node bound, with the asked-for keys after it.
            let pad: Vec<String> = (0..OVER_BOUND_KEYS)
                .map(|k| format!(r#""p{k}":0"#))
                .collect();
            format!(
                r#"{{{},"tier":"platinum","user":{{"email":"ops@capped.io","name":"alice capped"}}}}"#,
                pad.join(",")
            )
        }
        10 => {
            let open = r#"{"d":"#.repeat(OVER_BOUND_DEPTH);
            let close = "}".repeat(OVER_BOUND_DEPTH);
            format!(r#"{{"tier":"gold","deep":{open}"bottom"{close}}}"#)
        }
        11 => format!(r#"{{"user":{{"email":"100%_off@{email}","name":"ünïcode wörd {name}"}}}}"#),
        12 => format!(
            r#"{{"tier":"{tier}","tier":"dup","twice":1,"twice":{{"inner":true}},"deep":{{"k":1,"k":{{"z":0}}}}}}"#
        ),
        13 => format!(
            r#"{{"tags":[],"user":{{}},"n":"{i}","esc":"caf\u00e9 {tier}","note":"due\nalice\tsmith","mark":"{JOINING_FIRST}ab {tier}"}}"#
        ),
        14 => String::new(),
        15 => format!(r#"{{"日本":{{"ключ":"Ünïcode {name}"}},"tier":"{tier}"}}"#),
        // Arrays: of objects, nested, of mixed types, and an element whose
        // own array holds a key the first element lacks.
        16 => format!(
            r#"{{"items":[{{"sku":"a{}","qty":1,"tags":["x","{tier}"]}},{{"sku":"b","qty":2}}],"m":[[1,"in"],["s",{{"k":"v"}}]],"mixed":["str",1,true,null,{{"o":"x"}},["n"]],"tags":["red","blue","green"]}}"#,
            i % 3
        ),
        // Empty arrays, a first element without the key a later one holds,
        // a key named as a position would be, and an escaped string first.
        17 => format!(
            r#"{{"items":[{{"qty":5}},{{"sku":"a{}"}}],"m":[[]],"mixed":[],"tags":["caf\u00e9","{tier}"],"o":{{"0":{{"sku":"key"}}}},"[0]":"bracket"}}"#,
            i % 3
        ),
        // A root array, a long string first, and a key named twice in an
        // element.
        18 => format!(
            r#"[{{"sku":"r{}","sku":"dup"}},["x",{{"sku":"deep"}}],"{}{i}"]"#,
            i % 2,
            long_shared()
        ),
        _ => format!(r#"{{"tier":"{tier}","tags":["blue","{tier}"],"user":{{"name":"{name}"}}}}"#),
    })
}

/// The predicates checked, with `{c}` for the column.
fn predicates() -> Vec<String> {
    let long = long_shared();
    let long_one = format!("{long}3");
    let head_plus = &long[..LONG_SHARED_BYTES - 10];
    [
        "json_contains({c}, 'tier')".to_owned(),
        "json_contains({c}, 'user', 'email')".to_owned(),
        "json_contains({c}, 'user')".to_owned(),
        "json_contains({c}, 'tags', 0)".to_owned(),
        "json_contains({c}, 'tags', 1)".to_owned(),
        "json_contains({c}, 'tags', 5)".to_owned(),
        "json_contains({c}, 'tags', 0, 'name')".to_owned(),
        "json_contains({c}, 'a.b')".to_owned(),
        "json_contains({c}, 'a', 'b')".to_owned(),
        "json_contains({c}, '')".to_owned(),
        "json_contains({c}, 'nul')".to_owned(),
        "json_contains({c}, 'missing')".to_owned(),
        "json_contains({c}, 'deep', 'd', 'd')".to_owned(),
        "json_contains({c}, 0)".to_owned(),
        // A key named twice: the function reads the first, so nothing below
        // the second is found.
        "json_contains({c}, 'twice')".to_owned(),
        "json_contains({c}, 'twice', 'inner')".to_owned(),
        "json_contains({c}, 'deep', 'k', 'z')".to_owned(),
        "json_contains({c}, 'flag')".to_owned(),
        // Element positions: the first is looked up exactly, a later one as
        // any element.
        "json_contains({c}, 'items', 0, 'sku')".to_owned(),
        "json_contains({c}, 'items', 1, 'sku')".to_owned(),
        "json_contains({c}, 'items', 0)".to_owned(),
        "json_contains({c}, 'items', 2)".to_owned(),
        "json_contains({c}, 'items', 0, 'tags', 0)".to_owned(),
        "json_contains({c}, 'items', 0, 'tags', 1)".to_owned(),
        "json_contains({c}, 'm', 0, 0)".to_owned(),
        "json_contains({c}, 'm', 1, 1, 'k')".to_owned(),
        "json_contains({c}, 'mixed', 0)".to_owned(),
        "json_contains({c}, 'mixed', 4, 'o')".to_owned(),
        "json_contains({c}, 'tags', 2)".to_owned(),
        "json_contains({c}, 'o', 0, 'sku')".to_owned(),
        "json_contains({c}, 'o', '0', 'sku')".to_owned(),
        // A key spelling a position is the position where it reaches an
        // array, and a negative position counts from the end.
        "json_contains({c}, 'tags', '1')".to_owned(),
        "json_contains({c}, 'items', '0', 'sku')".to_owned(),
        "json_get_str({c}, 'tags', '1') = 'blue'".to_owned(),
        "json_get_str({c}, 'items', '1', 'sku') = 'b'".to_owned(),
        "json_get_str({c}, 'tags', -1) = 'green'".to_owned(),
        "json_contains({c}, 'items', -1, 'sku')".to_owned(),
        "json_contains({c}, 0, 'sku')".to_owned(),
        "json_contains({c}, 1, 1, 'sku')".to_owned(),
        "json_contains({c}, 2)".to_owned(),
        "json_contains({c}, 'items', -1)".to_owned(),
        "NOT json_contains({c}, 'items', 0, 'sku')".to_owned(),
        "json_contains({c}, 'items') AND NOT json_contains({c}, 'items', 0, 'sku')".to_owned(),
        "json_contains({c}, 'tags', 0) OR json_contains({c}, 'items', 0, 'qty')".to_owned(),
        "json_contains({c}, 'user', 'name') AND NOT json_contains({c}, 'tags')".to_owned(),
        "json_contains({c}, 'tier') OR json_contains({c}, 'twice', 'inner')".to_owned(),
        // A `NOT` of a string comparison keeps no row without a string at
        // the path, where the comparison is NULL.
        "json_contains({c}, 'user') AND NOT json_get_str({c}, 'tier') = 'gold'".to_owned(),
        "json_contains({c}, 'user') AND json_get_str({c}, 'user', 'email') NOT LIKE 'ops@%'"
            .to_owned(),
        "json_contains({c}, 'user') AND json_get_str({c}, 'tier') NOT IN ('gold', 'silver')"
            .to_owned(),
        "json_get_str({c}, 'user', 'email') LIKE 'ops@%' AND json_get_str({c}, 'tier') = 'gold'"
            .to_owned(),
        "json_get_str({c}, 'user', 'name') IN ('carol', 'alice capped') OR json_contains({c}, 'twice')"
            .to_owned(),
        "json_get_str({c}, 'tier') = 'gold'".to_owned(),
        "json_get_str({c}, arrow_cast('tier', 'LargeUtf8')) = arrow_cast('gold', 'Utf8View')"
            .to_owned(),
        "json_contains({c}, arrow_cast('user', 'Utf8View'))".to_owned(),
        "json_get_str({c}, 'tier') = arrow_cast('silver', 'LargeUtf8')".to_owned(),
        "'gold' = json_get_str({c}, 'tier')".to_owned(),
        "json_get_str({c}, 'tier') = 'Gold'".to_owned(),
        "json_get_str({c}, 'tier') = 'platinum'".to_owned(),
        "json_get_str({c}, 'tier') = 'dup'".to_owned(),
        "json_get_str({c}, 'tier') IN ('gold', 'silver', 'nope')".to_owned(),
        "json_get_str({c}, 'tier', 0) = 'gold'".to_owned(),
        "json_get_str({c}, 'tags', 0) = 'red'".to_owned(),
        "json_get_str({c}, 'tags', 1) = 'blue'".to_owned(),
        "json_get_str({c}, 'tags', 0) = 'café'".to_owned(),
        "json_get_str({c}, 'tags', 0, 'name') = 'zed'".to_owned(),
        "json_get_str({c}, 'tags', 0, 'name') IN ('carol', 'Alice', 'zed')".to_owned(),
        "json_get_str({c}, 'items', 0, 'sku') = 'a1'".to_owned(),
        "json_get_str({c}, 'items', 0, 'sku') IN ('a0', 'a2', 'b')".to_owned(),
        "json_get_str({c}, 'items', 0, 'sku') LIKE 'a%'".to_owned(),
        "json_get_str({c}, 'items', 0, 'sku') IS NOT NULL".to_owned(),
        "json_get_str({c}, 'items', 0, 'sku') NOT LIKE 'a%'".to_owned(),
        "json_get_str({c}, 'items', 1, 'sku') = 'b'".to_owned(),
        "json_get_str({c}, 'items', 0, 'tags', 0) = 'x'".to_owned(),
        "json_get_str({c}, 'mixed', 0) = 'str'".to_owned(),
        "json_get_str({c}, 'mixed', 1) = '1'".to_owned(),
        "json_get_str({c}, 'm', 0, 1) = 'in'".to_owned(),
        "json_get_str({c}, 'm', 1, 0) = 's'".to_owned(),
        "json_get_str({c}, 0, 'sku') = 'r1'".to_owned(),
        "json_get_str({c}, 0, 'sku') = 'dup'".to_owned(),
        "json_get_str({c}, 1, 1, 'sku') = 'deep'".to_owned(),
        format!("json_get_str({{c}}, 2) = '{long}18'"),
        format!("json_get_str({{c}}, 2) LIKE '{long}%'"),
        "json_get_str({c}, '[0]') = 'bracket'".to_owned(),
        "json_get_str({c}, 'a.b') = 'gold'".to_owned(),
        "json_get_str({c}, '') = 'empty key'".to_owned(),
        format!("json_get_str({{c}}, 'x{SEP}y') = 'v'"),
        "json_get_str({c}, 'n') = '13'".to_owned(),
        // `IS NOT NULL`: a string at the path.
        "json_get_str({c}, 'tier') IS NOT NULL".to_owned(),
        "json_get_str({c}, 'n') IS NOT NULL".to_owned(),
        "json_get_str({c}, 'nul') IS NOT NULL".to_owned(),
        "json_get_str({c}, 'user') IS NOT NULL".to_owned(),
        "json_get_str({c}, 'twice', 'inner') IS NOT NULL".to_owned(),
        "json_contains({c}, 'user') AND json_get_str({c}, 'tier') IS NULL".to_owned(),
        "json_get_str({c}, 'n') = '0'".to_owned(),
        "json_get_str({c}, 'esc') = 'café gold'".to_owned(),
        "json_get_str({c}, '日本', 'ключ') = 'Ünïcode carol'".to_owned(),
        format!("json_get_str({{c}}, 'long') = '{long_one}'"),
        "json_get_str({c}, 'user', 'email') LIKE 'ops@%'".to_owned(),
        "json_get_str({c}, 'user', 'email') LIKE 'ops%'".to_owned(),
        "json_get_str({c}, 'user', 'email') LIKE '%'".to_owned(),
        "json_get_str({c}, 'user', 'email') LIKE ''".to_owned(),
        "json_get_str({c}, 'user', 'email') LIKE 'ops@x.com'".to_owned(),
        r"json_get_str({c}, 'user', 'email') LIKE '100\%\_off@%'".to_owned(),
        "json_get_str({c}, 'user', 'name') LIKE 'ünï%'".to_owned(),
        format!("json_get_str({{c}}, 'long') LIKE '{head_plus}%'"),
        format!("json_get_str({{c}}, 'long') LIKE '{long}%'"),
        format!("json_get_str({{c}}, 'long') LIKE '{long}1%'"),
        "json_get_str({c}, 'user', 'email') LIKE '%x.com'".to_owned(),
        "json_get_str({c}, 'user', 'email') ILIKE 'OPS@%'".to_owned(),
        "json_get_str({c}, 'user', 'email') NOT LIKE 'ops@%'".to_owned(),
        "text_match(json_get_str({c}, 'user', 'name'), 'alice')".to_owned(),
        "text_match(json_get_str({c}, 'user', 'name'), 'alice smith', 'and')".to_owned(),
        "text_match(json_get_str({c}, 'user', 'name'), 'alice smith', 'or')".to_owned(),
        r#"text_match(json_get_str({c}, 'user', 'name'), '"alice smith"')"#.to_owned(),
        r#"text_match(json_get_str({c}, 'user', 'name'), '"alice smith" carol')"#.to_owned(),
        "text_match(json_get_str({c}, 'user', 'name'), 'wörd')".to_owned(),
        "text_match(json_get_str({c}, 'tags', 0, 'name'), 'bob')".to_owned(),
        // Strings written with escapes: their words are not all bare words.
        "text_match(json_get_str({c}, 'esc'), 'café')".to_owned(),
        "text_match(json_get_str({c}, 'note'), 'alice smith', 'and')".to_owned(),
        format!("text_match(json_get_str({{c}}, 'mark'), '{JOINING_FIRST}')"),
        "json_contains({c}, 'tier') AND json_get_str({c}, 'user', 'email') LIKE 'ops@%'".to_owned(),
        "json_get_str({c}, 'tier') = 'gold' OR json_contains({c}, 'a.b')".to_owned(),
        "NOT json_contains({c}, 'tier')".to_owned(),
        "json_contains({c}, 'tier') AND n % 2 = 0".to_owned(),
    ]
    .into_iter()
    .collect()
}

/// Create the table and append the fixture in [`BATCHES`] appends.
fn seeded() -> (TempDir, Connection) {
    let dir = TempDir::new().expect("tempdir");
    let db = connect(dir.path().to_str().expect("utf-8 path")).expect("connect");
    let schema = Arc::new(Schema::new(vec![
        Field::new("n", DataType::Int64, false),
        Field::new(JSON, DataType::LargeUtf8, true),
        Field::new(RAW, DataType::LargeUtf8, true),
        Field::new(RAW_OTHER_TYPES[0], DataType::Utf8, true),
        Field::new(RAW_OTHER_TYPES[1], DataType::Utf8View, true),
        Field::new(STANDARD, DataType::LargeUtf8, true),
        Field::new(JSON_POSITIONED, DataType::LargeUtf8, true),
        Field::new(STANDARD_POSITIONED, DataType::LargeUtf8, true),
    ]));
    let spec = IndexSpec::new()
        .fts(STANDARD)
        .fts(FtsField::new(JSON).analyzer("json_path"))
        .fts(FtsField::new(STANDARD_POSITIONED).positions(true))
        .fts(
            FtsField::new(JSON_POSITIONED)
                .analyzer("json_path")
                .positions(true),
        );
    let table = db
        .create_table(TABLE, schema.clone(), spec)
        .expect("create_table");
    for batch in 0..BATCHES {
        let rows: Vec<usize> = (batch * ROWS_PER_BATCH..(batch + 1) * ROWS_PER_BATCH).collect();
        let docs: Vec<Option<String>> = rows.iter().map(|&i| document(i)).collect();
        let columns: Vec<ArrayRef> = vec![
            Arc::new(Int64Array::from_iter_values(rows.iter().map(|&i| i as i64))),
            Arc::new(LargeStringArray::from_iter(docs.iter().cloned())),
            Arc::new(LargeStringArray::from_iter(docs.iter().cloned())),
            Arc::new(StringArray::from_iter(docs.iter().cloned())),
            Arc::new(StringViewArray::from_iter(docs.iter().cloned())),
            Arc::new(LargeStringArray::from_iter(docs.iter().cloned())),
            Arc::new(LargeStringArray::from_iter(docs.iter().cloned())),
            Arc::new(LargeStringArray::from_iter(docs.iter().cloned())),
        ];
        let batch = RecordBatch::try_new(schema.clone(), columns).expect("batch");
        table.append(&batch, None).expect("append");
    }
    (dir, db)
}

/// The `n` of every row `predicate` keeps on `column`, ascending.
fn rows(db: &Connection, predicate: &str, column: &str) -> Vec<i64> {
    let sql = format!(
        "SELECT n FROM {TABLE} WHERE {} ORDER BY n",
        predicate.replace("{c}", column)
    );
    let batches = db.query_sql(&sql).unwrap_or_else(|e| panic!("{sql}: {e}"));
    batches
        .iter()
        .flat_map(|b| {
            let n = b
                .column(0)
                .as_any()
                .downcast_ref::<Int64Array>()
                .expect("n is Int64");
            (0..n.len()).map(|i| n.value(i)).collect::<Vec<_>>()
        })
        .collect()
}

#[test]
fn every_pushed_down_predicate_returns_the_unindexed_rows() {
    let (_dir, db) = seeded();
    let mut nonempty = 0;
    for predicate in predicates() {
        let want = rows(&db, &predicate, RAW);
        nonempty += usize::from(!want.is_empty());
        for column in [JSON, JSON_POSITIONED] {
            assert_eq!(
                rows(&db, &predicate, column),
                want,
                "{predicate} on {column}"
            );
        }
        for column in RAW_OTHER_TYPES {
            assert_eq!(
                rows(&db, &predicate, column),
                want,
                "{predicate} on {column}"
            );
        }
    }
    // The fixture is only a test if most predicates match something.
    assert!(nonempty > predicates().len() * 3 / 4, "{nonempty}");
}

/// How many rows `predicate` keeps on `column`.
fn count(db: &Connection, predicate: &str, column: &str) -> i64 {
    let sql = format!(
        "SELECT count(*) FROM {TABLE} WHERE {}",
        predicate.replace("{c}", column)
    );
    let batches = db.query_sql(&sql).unwrap_or_else(|e| panic!("{sql}: {e}"));
    let counts = batches[0]
        .column(0)
        .as_any()
        .downcast_ref::<Int64Array>()
        .expect("count is Int64");
    counts.value(0)
}

/// The physical plan of `sql`, as `EXPLAIN` prints it.
fn physical_plan(db: &Connection, sql: &str) -> String {
    let batches = db
        .query_sql(&format!("EXPLAIN {sql}"))
        .unwrap_or_else(|e| panic!("{sql}: {e}"));
    let mut plan = String::new();
    for batch in &batches {
        for row in 0..batch.num_rows() {
            let kind = array_value_to_string(batch.column(0), row).expect("plan type");
            if kind == "physical_plan" {
                plan.push_str(&array_value_to_string(batch.column(1), row).expect("plan"));
            }
        }
    }
    plan
}

#[test]
fn a_count_of_a_pushed_down_predicate_is_the_unindexed_count() {
    let (_dir, db) = seeded();
    for predicate in predicates() {
        let want = count(&db, &predicate, RAW);
        for column in [JSON, JSON_POSITIONED] {
            assert_eq!(
                count(&db, &predicate, column),
                want,
                "{predicate} on {column}"
            );
        }
    }
}

#[test]
fn a_key_path_needs_no_function_above_the_scan() {
    let (_dir, db) = seeded();
    // A path of keys is answered by the index: the function is not run above
    // the scan.
    for predicate in [
        "json_contains({c}, 'user', 'email')",
        "NOT json_contains({c}, 'tier') AND json_contains({c}, 'user')",
        "json_get_str({c}, 'tier') = 'gold'",
        "json_get_str({c}, 'tier') IN ('gold', 'silver')",
        "json_get_str({c}, 'user', 'email') LIKE 'ops@%'",
        "json_get_str({c}, 'user', 'email') LIKE 'ops@x.com'",
        "json_get_str({c}, 'tier') IS NOT NULL",
        // The first element of an array is indexed by its position.
        "json_contains({c}, 'tags', 0)",
        "json_contains({c}, 'items', 0, 'sku')",
        "json_contains({c}, 'm', 0, 0)",
        "json_contains({c}, 'items') AND NOT json_contains({c}, 'items', 0, 'sku')",
        "json_get_str({c}, 'tags', 0, 'name') = 'zed'",
        "json_get_str({c}, 'items', 0, 'sku') IN ('a0', 'b')",
        "json_get_str({c}, 'items', 0, 'sku') LIKE 'a%'",
        "json_get_str({c}, 'items', 0, 'sku') IS NOT NULL",
    ] {
        let sql = format!(
            "SELECT count(*) FROM {TABLE} WHERE {}",
            predicate.replace("{c}", JSON)
        );
        let plan = physical_plan(&db, &sql);
        assert!(
            !plan.contains("json_contains") && !plan.contains("json_get_str"),
            "{predicate}:\n{plan}"
        );
    }
    // A later array position is read as any element, a superset, and a
    // `NOT` of a string comparison keeps no row without the string: the
    // function still runs above the scan.
    for predicate in [
        "json_contains({c}, 'tags', 1)",
        "json_contains({c}, 'items', 0, 'tags', 1)",
        "json_get_str({c}, 'tags', 1, 'name') = 'zed'",
        "json_contains({c}, 'user') AND NOT json_get_str({c}, 'tier') = 'gold'",
    ] {
        let sql = format!(
            "SELECT count(*) FROM {TABLE} WHERE {}",
            predicate.replace("{c}", JSON)
        );
        let plan = physical_plan(&db, &sql);
        assert!(plan.contains("json_"), "{predicate}:\n{plan}");
    }
}

#[test]
fn documents_past_a_bound_are_still_answered() {
    let (_dir, db) = seeded();
    let platinum = rows(&db, "json_get_str({c}, 'tier') = 'platinum'", JSON);
    let over_node_bound: Vec<i64> = (0..BATCHES * ROWS_PER_BATCH)
        .filter(|i| i % DOCUMENT_KINDS == 9)
        .map(|i| i as i64)
        .collect();
    assert_eq!(platinum, over_node_bound);
    let deep = rows(&db, "json_contains({c}, 'deep', 'd', 'd')", JSON);
    assert!(!deep.is_empty());
    assert_eq!(deep, rows(&db, "json_contains({c}, 'deep', 'd', 'd')", RAW));
}

#[test]
fn column_wide_search_finds_the_standard_rows_with_the_standard_scores() {
    let (_dir, db) = seeded();
    let table = db.open_table(TABLE).expect("open");
    for (json, standard, query) in SEARCH_PAIRS
        .into_iter()
        .flat_map(|(json, standard)| {
            ["gold", "alice", "alice smith", "tier", "ops", "caf"]
                .map(move |query| (json, standard, query))
        })
        .chain([(JSON_POSITIONED, STANDARD_POSITIONED, "\"alice smith\"")])
    {
        for mode in [BoolMode::Or, BoolMode::And] {
            let matched = |column: &str| -> BTreeSet<String> {
                ids(&table
                    .token_match(column, query, mode, Some(&["_id"]))
                    .unwrap_or_else(|e| panic!("{query} on {column}: {e}")))
            };
            let want = matched(standard);
            assert!(!want.is_empty(), "{query}");
            assert_eq!(
                matched(json),
                want,
                "token_match {query} {mode:?} on {json}"
            );
        }
        let scored = |column: &str| -> Vec<(String, u32)> {
            let batches = table
                .bm25_search(
                    column,
                    query,
                    BM25_K,
                    Bm25SearchOptions::default(),
                    Some(&["_id", "score"]),
                )
                .unwrap_or_else(|e| panic!("{query} on {column}: {e}"));
            let mut hits: Vec<(String, u32)> = ids_in_order(&batches)
                .into_iter()
                .zip(scores(&batches))
                .map(|(id, score)| (id, score.to_bits()))
                .collect();
            hits.sort();
            hits
        };
        let want = scored(standard);
        assert!(!want.is_empty(), "{query}");
        assert_eq!(scored(json), want, "bm25 {query} on {json}");
    }
}

/// The `_id`s of `batches`, in order.
fn ids_in_order(batches: &[RecordBatch]) -> Vec<String> {
    batches
        .iter()
        .flat_map(|b| {
            let column = b.column_by_name("_id").expect("_id");
            (0..column.len())
                .map(|i| array_value_to_string(column, i).expect("render _id"))
                .collect::<Vec<_>>()
        })
        .collect()
}

/// The `_id`s of `batches`, as a set.
fn ids(batches: &[RecordBatch]) -> BTreeSet<String> {
    ids_in_order(batches).into_iter().collect()
}

/// The `score`s of `batches`, in order.
fn scores(batches: &[RecordBatch]) -> Vec<f32> {
    batches
        .iter()
        .flat_map(|b| {
            let score = b
                .column_by_name("score")
                .expect("score")
                .as_any()
                .downcast_ref::<Float32Array>()
                .expect("score is Float32");
            (0..score.len()).map(|i| score.value(i)).collect::<Vec<_>>()
        })
        .collect()
}

/// A reader cache that counts the readers each superfile opens.
#[derive(Default)]
struct CountingStore {
    inner: InMemoryReaderCache,
    reader_calls: Mutex<HashMap<SuperfileUri, usize>>,
}

impl CountingStore {
    fn snapshot(&self) -> HashMap<SuperfileUri, usize> {
        self.reader_calls.lock().expect("reader_calls").clone()
    }

    /// The superfiles opened since `before`.
    fn opened_since(&self, before: &HashMap<SuperfileUri, usize>) -> BTreeSet<SuperfileUri> {
        self.snapshot()
            .into_iter()
            .filter(|(uri, n)| *n > before.get(uri).copied().unwrap_or(0))
            .map(|(uri, _)| uri)
            .collect()
    }
}

impl SuperfileReaderCache for CountingStore {
    fn reader(&self, uri: &SuperfileUri) -> Result<Arc<SuperfileReader>, ReaderCacheError> {
        *self
            .reader_calls
            .lock()
            .expect("reader_calls")
            .entry(*uri)
            .or_insert(0) += 1;
        self.inner.reader(uri)
    }

    fn insert(&self, uri: SuperfileUri, bytes: Bytes) -> Result<(), ReaderCacheError> {
        self.inner.insert(uri, bytes)
    }

    fn resident_bytes(&self) -> usize {
        self.inner.resident_bytes()
    }
}

#[test]
fn term_blooms_skip_superfiles_without_the_path_or_value() {
    let store = Arc::new(CountingStore::default());
    let pool = Arc::new(
        rayon::ThreadPoolBuilder::new()
            .num_threads(SKIP_POOL_THREADS)
            .build()
            .expect("pool"),
    );
    let options = SupertableOptions::new(
        schema_id_title(),
        vec![FtsConfig::new("title").analyzer(Analyzer::JsonPath)],
        vec![],
    )
    .expect("options")
    .with_writer_pool(pool)
    .with_store(store.clone());
    let st = Supertable::create(options).expect("create");
    let mut writer = st.writer().expect("writer");
    // The rare key, value and word sit in the first superfile only; every
    // superfile holds the common ones.
    writer
        .append(&build_title_batch(&[
            r#"{"common":"x","rare":{"key":"needle value"}}"#,
            r#"{"common":"y"}"#,
        ]))
        .expect("append");
    writer.commit().expect("commit");
    for i in 1..SKIP_SUPERFILES {
        let a = format!(r#"{{"common":"x{i}","other":"needle"}}"#);
        let b = format!(r#"{{"common":"y{i}","rare":"key"}}"#);
        writer
            .append(&build_title_batch(&[a.as_str(), b.as_str()]))
            .expect("append");
        writer.commit().expect("commit");
    }
    drop(writer);
    let reader = st.reader().expect("reader");
    let manifest = reader.manifest();
    assert_eq!(manifest.superfiles.len(), SKIP_SUPERFILES);
    let planted = manifest.superfiles[0].uri;

    let count = |sql: &str| -> i64 {
        let batches = reader
            .query_sql(sql)
            .unwrap_or_else(|e| panic!("{sql}: {e}"));
        batches
            .iter()
            .find(|b| b.num_rows() > 0)
            .and_then(|b| {
                b.column(0)
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .map(|a| a.value(0))
            })
            .unwrap_or_else(|| panic!("{sql}: no count"))
    };
    let mut opened_any = false;
    for (predicate, want) in [
        ("json_contains(title, 'rare', 'key')", 1),
        ("json_get_str(title, 'rare', 'key') = 'needle value'", 1),
        (
            "text_match(json_get_str(title, 'rare', 'key'), 'needle')",
            1,
        ),
    ] {
        let before = store.snapshot();
        let got = count(&format!(
            "SELECT count(*) FROM supertable WHERE {predicate}"
        ));
        assert_eq!(got, want, "{predicate}");
        // The planted superfile stays resident after the first lookup, so
        // a later one may open nothing; none may open another superfile.
        let opened = store.opened_since(&before);
        assert!(
            opened.is_subset(&BTreeSet::from([planted])),
            "{predicate}: only the superfile holding the term is opened: {opened:?}"
        );
        opened_any |= !opened.is_empty();
    }
    assert!(opened_any, "the planted superfile is read");
    // A value prefix has no bloom to ask: it is bounded by each superfile's
    // dictionary instead, and still answers exactly.
    let prefix =
        "SELECT count(*) FROM supertable WHERE json_get_str(title, 'rare', 'key') LIKE 'need%'";
    assert_eq!(count(prefix), 1);
}
