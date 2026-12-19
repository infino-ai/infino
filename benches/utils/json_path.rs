// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! What indexing a JSON column by path costs and buys: the same open-ended
//! JSON documents in a column with no index, under `standard`, and under
//! `json_path`.
//!
//! - **build**: each table appended and optimized to settled; the wall time
//!   and the bytes it holds on disk. The `standard` table's index is the
//!   bare words a `json_path` index also holds, so the difference between
//!   the two is what the path terms cost.
//! - **queries**: each JSON predicate the `json_path` index answers, as a
//!   count on the unindexed table (the JSON function reads every row) and on
//!   the `json_path` table (the index picks the rows the function reads).
//!   Warm is the median of repeated runs on one connection after an untimed
//!   one; cold is the median of first runs, each on a fresh connection (no
//!   reader cache; the files are local, so the operating system may still
//!   hold their pages). Both tables must return the same count.
//!
//! The documents are synthetic and open-ended: [`SECTIONS`] objects of
//! [`FIELDS`] leaves each, a document holding 10 to 200 leaves (uniformly)
//! whose section and field are drawn with a skew, so a few paths are in
//! most documents and most paths are rare, with string, integer and boolean
//! leaves and an array of objects.
//!
//! Invoked as `cargo bench -- json-path`. `INFINO_BENCH_JSON_DOCS` sets the
//! document count, `INFINO_DIAG_QUERY_ITERS` the warm runs and
//! `INFINO_DIAG_COLD_ITERS` the cold ones.

use std::{
    collections::BTreeMap,
    fmt::Write as _,
    fs,
    hint::black_box,
    path::Path,
    sync::Arc,
    time::{Duration, Instant},
};

use arrow_array::{Int64Array, LargeStringArray, RecordBatch};
use arrow_schema::{DataType, Field, Schema};
use infino::{Connection, FtsField, IndexSpec, OptimizeOptions, connect};
use tempfile::TempDir;

use crate::{
    diag_common::{env_usize, percentile},
    markdown::{fmt_count, fmt_time},
    report::{Better, Block, Cell, Report, Section, metric, text},
};

/// Documents indexed; override with `INFINO_BENCH_JSON_DOCS`.
const DEFAULT_DOCS: usize = 1_000_000;
/// Warm runs per query, after one untimed run; override with
/// `INFINO_DIAG_QUERY_ITERS`.
const DEFAULT_QUERY_ITERS: usize = 11;
/// Cold runs per query, each on a fresh connection; override with
/// `INFINO_DIAG_COLD_ITERS`.
const DEFAULT_COLD_ITERS: usize = 5;
/// The table each build creates.
const TABLE: &str = "docs";
/// The JSON column.
const COLUMN: &str = "doc";
/// Documents per append during the build.
const APPEND_DOCS: usize = 50_000;
/// Median.
const P50: usize = 50;
const NS_PER_SEC: f64 = 1e9;
/// Bytes per MiB, for the stored-size column.
const BYTES_PER_MIB: f64 = 1024.0 * 1024.0;
/// Seed of the document generator, so every build indexes the same text.
const SEED: u64 = 0x2545_F491_4F6C_DD1D;
/// Top-level objects a document draws from.
const SECTIONS: u64 = 200;
/// Leaves each top-level object draws from: [`SECTIONS`] × `FIELDS`
/// distinct leaf paths in all.
const FIELDS: u64 = 50;
/// Fewest leaves in a document.
const MIN_LEAVES: u64 = 10;
/// Most leaves in a document.
const MAX_LEAVES: u64 = 200;
/// Exclusive bound of an integer leaf.
const INT_BOUND: u64 = 1_000;
/// Exclusive bound of the number in an e-mail leaf.
const USER_BOUND: u64 = 100_000;
/// Every how many fields an integer leaf, a boolean leaf and an e-mail leaf
/// fall; the rest hold two words.
const FIELD_KINDS: u64 = 5;
/// Most elements in the `items` array.
const MAX_ITEMS: u64 = 4;
/// Draws a skewed index takes the minimum of: higher skews further towards
/// the first sections and fields, so they are common and the last rare.
const SKEW_DRAWS: usize = 2;

/// The words a two-word leaf draws from.
const WORDS: [&str; 32] = [
    "alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel", "india", "juliet",
    "kilo", "lima", "mike", "november", "oscar", "papa", "quebec", "romeo", "sierra", "tango",
    "uniform", "victor", "whiskey", "xray", "yankee", "zulu", "renewal", "invoice", "pending",
    "active", "churned", "trial",
];

/// The timed predicates, by label; `{c}` is the column.
const PREDICATES: [(&str, &str); 9] = [
    (
        "json_contains, common path",
        "json_contains({c}, 's0', 'f1')",
    ),
    (
        "json_contains, rare path",
        "json_contains({c}, 's150', 'f31')",
    ),
    (
        "json_contains, array element",
        "json_contains({c}, 'items', 0, 'sku')",
    ),
    (
        "json_get_str =, common path",
        "json_get_str({c}, 's0', 'f1') = 'renewal invoice'",
    ),
    (
        "json_get_str =, rare path",
        "json_get_str({c}, 's150', 'f31') = 'renewal invoice'",
    ),
    (
        "json_get_str IN (3)",
        "json_get_str({c}, 's1', 'f2') IN ('alpha bravo', 'trial active', 'zulu kilo')",
    ),
    (
        "json_get_str LIKE prefix",
        "json_get_str({c}, 's0', 'f3') LIKE 'user_123%'",
    ),
    (
        "text_match on a path, one word",
        "text_match(json_get_str({c}, 's2', 'f1'), 'renewal')",
    ),
    (
        "text_match on a path, two words",
        "text_match(json_get_str({c}, 's2', 'f1'), 'renewal churned', 'and')",
    ),
];

/// How the JSON column is indexed in one table.
#[derive(Clone, Copy)]
enum Index {
    None,
    Standard,
    JsonPath,
}

impl Index {
    fn label(self) -> &'static str {
        match self {
            Index::None => "none",
            Index::Standard => "standard",
            Index::JsonPath => "json_path",
        }
    }

    fn spec(self) -> IndexSpec {
        match self {
            Index::None => IndexSpec::new(),
            Index::Standard => IndexSpec::new().fts(COLUMN),
            Index::JsonPath => IndexSpec::new().fts(FtsField::new(COLUMN).analyzer("json_path")),
        }
    }
}

/// A small xorshift generator: deterministic, no dependency.
struct Docs(u64);

impl Docs {
    fn next_u64(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    /// A number below `bound`.
    fn below(&mut self, bound: u64) -> u64 {
        self.next_u64() % bound
    }

    /// A number below `bound`, skewed towards 0.
    fn skewed(&mut self, bound: u64) -> u64 {
        (0..SKEW_DRAWS)
            .map(|_| self.below(bound))
            .min()
            .unwrap_or(0)
    }

    fn word(&mut self) -> &'static str {
        WORDS[self.below(WORDS.len() as u64) as usize]
    }

    /// The leaf of field `field`, as JSON.
    fn leaf(&mut self, field: u64, out: &mut String) {
        match field % FIELD_KINDS {
            0 => {
                let _ = write!(out, "{}", self.below(INT_BOUND));
            }
            4 => out.push_str(if self.below(2) == 0 { "true" } else { "false" }),
            3 => {
                let _ = write!(out, "\"user_{}@example.com\"", self.below(USER_BOUND));
            }
            _ => {
                let _ = write!(out, "\"{} {}\"", self.word(), self.word());
            }
        }
    }

    /// One document.
    fn doc(&mut self) -> String {
        let leaves = MIN_LEAVES + self.below(MAX_LEAVES - MIN_LEAVES + 1);
        let mut sections: BTreeMap<u64, BTreeMap<u64, ()>> = BTreeMap::new();
        for _ in 0..leaves {
            let section = self.skewed(SECTIONS);
            let field = self.skewed(FIELDS);
            sections.entry(section).or_default().insert(field, ());
        }
        let mut out = String::from("{");
        for (i, (section, fields)) in sections.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            let _ = write!(out, "\"s{section}\":{{");
            for (j, field) in fields.keys().enumerate() {
                if j > 0 {
                    out.push(',');
                }
                let _ = write!(out, "\"f{field}\":");
                self.leaf(*field, &mut out);
            }
            out.push('}');
        }
        let items = self.below(MAX_ITEMS + 1);
        if items > 0 {
            out.push_str(",\"items\":[");
            for i in 0..items {
                if i > 0 {
                    out.push(',');
                }
                let _ = write!(
                    out,
                    "{{\"sku\":\"sku-{}\",\"qty\":{}}}",
                    self.below(USER_BOUND),
                    self.below(INT_BOUND)
                );
            }
            out.push(']');
        }
        out.push('}');
        out
    }
}

/// Bytes of every file under `dir`.
fn dir_bytes(dir: &Path) -> u64 {
    let Ok(entries) = fs::read_dir(dir) else {
        return 0;
    };
    entries
        .flatten()
        .map(|entry| match entry.file_type() {
            Ok(kind) if kind.is_dir() => dir_bytes(&entry.path()),
            Ok(_) => entry.metadata().map_or(0, |m| m.len()),
            Err(_) => 0,
        })
        .sum()
}

/// A built table; its directory lives as long as it does.
struct Built {
    dir: TempDir,
    elapsed: Duration,
    bytes: u64,
}

impl Built {
    fn connect(&self) -> Connection {
        connect(self.dir.path().to_str().expect("utf8 path")).expect("connect")
    }
}

/// Build a table of `n_docs` documents with the JSON column under `index`:
/// the wall time to settled and the bytes it holds.
fn build(index: Index, n_docs: usize) -> Built {
    let dir = TempDir::new().expect("table dir");
    let conn = connect(dir.path().to_str().expect("utf8 path")).expect("connect");
    let schema = Arc::new(Schema::new(vec![Field::new(
        COLUMN,
        DataType::LargeUtf8,
        false,
    )]));
    let mut docs = Docs(SEED);
    let mut generated = Duration::ZERO;
    let started = Instant::now();
    let table = conn
        .create_table(TABLE, Arc::clone(&schema), index.spec())
        .expect("create table");
    let mut left = n_docs;
    while left > 0 {
        let n = left.min(APPEND_DOCS);
        left -= n;
        let generating = Instant::now();
        let column = LargeStringArray::from_iter_values((0..n).map(|_| docs.doc()));
        generated += generating.elapsed();
        let batch =
            RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(column)]).expect("batch");
        table.append(&batch, None).expect("append");
    }
    table
        .optimize(&OptimizeOptions::default())
        .expect("optimize");
    let elapsed = started.elapsed() - generated;
    let bytes = dir_bytes(dir.path());
    Built {
        dir,
        elapsed,
        bytes,
    }
}

/// The count `predicate` selects on `conn`'s table.
fn count(conn: &Connection, predicate: &str) -> i64 {
    let sql = format!(
        "SELECT count(*) FROM {TABLE} WHERE {}",
        predicate.replace("{c}", COLUMN)
    );
    let batches = conn
        .query_sql(&sql)
        .unwrap_or_else(|e| panic!("{sql}: {e}"));
    batches[0]
        .column(0)
        .as_any()
        .downcast_ref::<Int64Array>()
        .expect("a count")
        .value(0)
}

/// One predicate's latencies (ns) on one table, and the count it returned.
struct Timed {
    warm: f64,
    cold: f64,
    rows: i64,
}

/// Time `predicate` on `built`: warm on one connection, cold on fresh ones.
fn time_predicate(built: &Built, predicate: &str, warm_iters: usize, cold_iters: usize) -> Timed {
    let mut cold = Vec::with_capacity(cold_iters);
    let mut rows = 0;
    for _ in 0..cold_iters {
        let conn = built.connect();
        let started = Instant::now();
        rows = black_box(count(&conn, predicate));
        cold.push(started.elapsed());
    }
    let conn = built.connect();
    count(&conn, predicate);
    let mut warm = Vec::with_capacity(warm_iters);
    for _ in 0..warm_iters {
        let started = Instant::now();
        black_box(count(&conn, predicate));
        warm.push(started.elapsed());
    }
    Timed {
        warm: percentile(&mut warm, P50).as_secs_f64() * NS_PER_SEC,
        cold: percentile(&mut cold, P50).as_secs_f64() * NS_PER_SEC,
        rows,
    }
}

/// Run the diagnostic.
pub fn run() {
    let n_docs = env_usize("INFINO_BENCH_JSON_DOCS", DEFAULT_DOCS).max(1);
    let warm_iters = env_usize("INFINO_DIAG_QUERY_ITERS", DEFAULT_QUERY_ITERS).max(1);
    let cold_iters = env_usize("INFINO_DIAG_COLD_ITERS", DEFAULT_COLD_ITERS).max(1);
    let mut sample = Docs(SEED);
    let sampled: Vec<String> = (0..APPEND_DOCS.min(n_docs)).map(|_| sample.doc()).collect();
    let avg_bytes = sampled.iter().map(String::len).sum::<usize>() / sampled.len();
    eprintln!(
        "[json-path] {} documents, about {avg_bytes} bytes each",
        fmt_count(n_docs)
    );

    let mut build_rows: Vec<Vec<Cell>> = Vec::new();
    let mut built = Vec::new();
    for index in [Index::None, Index::Standard, Index::JsonPath] {
        let table = build(index, n_docs);
        let build_ns = table.elapsed.as_secs_f64() * NS_PER_SEC;
        let stored_mib = table.bytes as f64 / BYTES_PER_MIB;
        let docs_per_s = n_docs as f64 / table.elapsed.as_secs_f64();
        eprintln!(
            "[json-path] {}: build {} ({docs_per_s:.0} docs/s), stored {stored_mib:.1} MiB",
            index.label(),
            fmt_time(build_ns)
        );
        build_rows.push(vec![
            text(index.label()),
            metric(build_ns, fmt_time(build_ns), Better::Lower),
            metric(docs_per_s, format!("{docs_per_s:.0}"), Better::Higher),
            metric(stored_mib, format!("{stored_mib:.1} MiB"), Better::Lower),
        ]);
        built.push((index, table));
    }
    // The standard table is the base: the json_path table answers the
    // predicates; the unindexed one is what they cost without an index.
    let [(_, plain), _, (_, indexed)] = &built[..] else {
        unreachable!("three tables were built");
    };

    let mut query_rows: Vec<Vec<Cell>> = Vec::new();
    for (label, predicate) in PREDICATES {
        let scan = time_predicate(plain, predicate, warm_iters, cold_iters);
        let index = time_predicate(indexed, predicate, warm_iters, cold_iters);
        assert_eq!(
            scan.rows, index.rows,
            "{label}: the index changed the answer"
        );
        eprintln!(
            "[json-path] {label}: {} rows, scan warm {} cold {}, index warm {} cold {}",
            fmt_count(scan.rows as usize),
            fmt_time(scan.warm),
            fmt_time(scan.cold),
            fmt_time(index.warm),
            fmt_time(index.cold)
        );
        query_rows.push(vec![
            text(label),
            text(fmt_count(scan.rows as usize)),
            metric(scan.warm, fmt_time(scan.warm), Better::Lower),
            metric(index.warm, fmt_time(index.warm), Better::Lower),
            metric(scan.cold, fmt_time(scan.cold), Better::Lower),
            metric(index.cold, fmt_time(index.cold), Better::Lower),
        ]);
    }

    let mut report = Report::load("json-path");
    report.emit(&Section {
        anchor: "bench/diagnostic/json-path".into(),
        title: "A JSON column indexed by path".into(),
        note: format!(
            "{} synthetic open-ended JSON documents (about {avg_bytes} bytes, 10 to 200 \
             leaves each, over {} leaf paths of which a few are common and most rare), \
             appended in {}-document batches and optimized. Stored is the table's bytes \
             on disk; the standard index is the bare words a json_path index also holds. \
             Queries are counts: scan is the JSON function over the unindexed table, index \
             the same predicate on the json_path table. Warm: median of {warm_iters} runs \
             after one untimed run. Cold: median of {cold_iters} first runs, each on a \
             fresh connection (local files).",
            fmt_count(n_docs),
            fmt_count((SECTIONS * FIELDS) as usize),
            fmt_count(APPEND_DOCS)
        ),
        blocks: vec![
            Block {
                subtitle: "Build and size".into(),
                headers: vec![
                    "Index".into(),
                    "Build".into(),
                    "Docs/s".into(),
                    "Stored".into(),
                ],
                rows: build_rows,
            },
            Block {
                subtitle: "Predicates".into(),
                headers: vec![
                    "Predicate".into(),
                    "Rows".into(),
                    "Scan warm".into(),
                    "Index warm".into(),
                    "Scan cold".into(),
                    "Index cold".into(),
                ],
                rows: query_rows,
            },
        ],
    });
    report.save();
}
