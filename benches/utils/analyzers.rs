// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! What each full-text analyzer costs on log text: `standard`, `pattern`
//! and `split_by_non_alpha` over the same lines.
//!
//! Three measurements per analyzer:
//!   - **tokenize**: the analyzer's inline scan over every line, the path
//!     the index build takes, with a callback that only counts tokens.
//!     Median of repeated passes; reported as input bandwidth and tokens
//!     per second.
//!   - **build**: one table with the lines in one full-text column under
//!     that analyzer, with positions (the phrase query needs them),
//!     appended and optimized to settled; the wall time and the bytes the
//!     table holds on disk.
//!   - **query**: warm latency of a BM25 term and phrase, a `text_match`
//!     count and two `ILIKE '%word%'` counts on that table, median of
//!     repeated runs, with the rows each returns (which differ by
//!     analyzer: that is the point of choosing one).
//!
//! The lines are synthetic but log-shaped: access logs, JSON bodies, stack
//! frames, `key=value` pairs and hex ids, joined by `_`, `.`, `/`, `:` and
//! `=`, with a little non-ASCII.
//!
//! `INFINO_BENCH_ANALYZER_PARQUET=<dir>` reads the documents from that
//! directory's parquet shards instead (its `text` column, as the corpus
//! loader reads one), for prose such as a web crawl, and times a query set
//! made for prose.
//!
//! Invoked as `cargo bench -- analyzers`. `INFINO_BENCH_ANALYZER_LINES`
//! sets the line (document) count, `INFINO_DIAG_ITERS` the tokenize passes.

use std::{
    env, fs,
    hint::black_box,
    path::Path,
    sync::Arc,
    time::{Duration, Instant},
};

use arrow_array::{Int64Array, LargeStringArray, RecordBatch};
use arrow_schema::{DataType, Field, Schema};
use infino::{
    Bm25SearchOptions, Connection, FtsField, IndexSpec, OptimizeOptions, connect,
    superfile::fts::tokenize::{PatternTokenizer, SplitByNonAlphaTokenizer, StandardTokenizer},
};
use tempfile::TempDir;

use crate::{
    corpus::{CorpusSource, parquet_shards_for, parquet_text_docs},
    diag_common::{env_usize, percentile},
    markdown::{fmt_bandwidth, fmt_count, fmt_throughput, fmt_time},
    report::{Better, Block, Cell, Report, Section, metric, text},
};

/// Lines tokenized and indexed; override with `INFINO_BENCH_ANALYZER_LINES`.
const DEFAULT_LINES: usize = 1_000_000;
/// Timed tokenize passes per analyzer; override with `INFINO_DIAG_ITERS`.
const DEFAULT_ITERS: usize = 7;
/// The table each build creates.
const TABLE: &str = "logs";
/// Lines per append during the build.
const APPEND_LINES: usize = 100_000;
/// Median.
const P50: usize = 50;
const NS_PER_SEC: f64 = 1e9;
/// Bytes per MiB, for the stored-size column.
const BYTES_PER_MIB: f64 = 1024.0 * 1024.0;
/// The three analyzers, by the name a column declares.
const ANALYZERS: [&str; 3] = ["standard", "pattern", "split_by_non_alpha"];
/// Hits a top-k query asks for.
const TOP_K: usize = 10;
/// Warm runs per query, after one untimed run; override with
/// `INFINO_DIAG_QUERY_ITERS`.
const DEFAULT_QUERY_ITERS: usize = 21;

/// What each timed query is.
enum Query {
    /// `bm25_search` top-[`TOP_K`] for this query string.
    Bm25(&'static str),
    /// A SQL statement returning one count; `{t}` is the table.
    Count(&'static str),
}

/// The timed queries on log lines, by label.
const LOG_QUERIES: [(&str, Query); 5] = [
    ("bm25 `email`", Query::Bm25("email")),
    (
        "bm25 \"failed to place order\"",
        Query::Bm25("\"failed to place order\""),
    ),
    (
        "count text_match `email`",
        Query::Count("SELECT count(*) FROM {t} WHERE text_match(body, 'email')"),
    ),
    (
        "count ILIKE '%email%'",
        Query::Count("SELECT count(*) FROM {t} WHERE body ILIKE '%email%'"),
    ),
    (
        "count ILIKE '%conn%'",
        Query::Count("SELECT count(*) FROM {t} WHERE body ILIKE '%conn%'"),
    ),
];

/// The timed queries on a parquet corpus of prose, by label.
const PROSE_QUERIES: [(&str, Query); 5] = [
    ("bm25 `email`", Query::Bm25("email")),
    ("bm25 \"united states\"", Query::Bm25("\"united states\"")),
    (
        "count text_match `email`",
        Query::Count("SELECT count(*) FROM {t} WHERE text_match(body, 'email')"),
    ),
    (
        "count ILIKE '%email%'",
        Query::Count("SELECT count(*) FROM {t} WHERE body ILIKE '%email%'"),
    ),
    (
        "count ILIKE '%conn%'",
        Query::Count("SELECT count(*) FROM {t} WHERE body ILIKE '%conn%'"),
    ),
];

/// Seed of the line generator, so every run indexes the same text.
const SEED: u64 = 0x9E37_79B9_7F4A_7C15;

/// Exclusive upper bound of a `{n}` slot's number.
const NUMBER_SLOT_BOUND: u64 = 10_000;

/// Bytes a line reserves beyond its template for the filled slots.
const LINE_SLOT_SLACK: usize = 64;

/// Log-line templates; `{n}` is a number below [`NUMBER_SLOT_BOUND`], `{h}` a 32-digit hex id, `{w}`
/// a word from [`WORDS`].
const TEMPLATES: [&str; 10] = [
    r#"10.28.{n}.65 - - [21/Sep/2025:00:00:{n} +0000] "POST /send_order_confirmation HTTP/1.1" 500 - 0.0{n}"#,
    r#"{"code":{n},"details":"failed to charge card: could not charge the card: rpc error: code = Unknown desc = {w}"}"#,
    "\temail_server.rb:{n}:in `block in send_email'",
    "Failed to place order for user_{n}: {w}_{w} returned DEADLINE_EXCEEDED",
    "trace_id={h} span_id={n} service.name=checkout_service level=ERROR msg=\"{w} {w} timeout\"",
    "GET /api/v1/{w}/{n}?id={n}&session_id={h} HTTP/1.1 200 {n}ms",
    "2025-09-23 00:00:01,592 WARNING [opentelemetry.exporter.otlp] [exporter.py:{n}] Transient error StatusCode.UNAVAILABLE",
    "Charge request received for {w}@example.com amount={n}.{n} currency=EUR",
    "k8s.pod.name={w}-{h} k8s.namespace=prod container_id={h} restarts={n}",
    "Café {w} naïve_user={w} résumé_id={n} ✓",
];

/// Words the templates draw from.
const WORDS: [&str; 12] = [
    "payment",
    "connection",
    "refused",
    "cart_service",
    "recommendation",
    "Shipping",
    "currency_converter",
    "ad_service",
    "frontend-proxy",
    "QuoteService",
    "email",
    "redis",
];

/// A small xorshift generator: deterministic, no dependency.
struct Lines(u64);

impl Lines {
    fn next_u64(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn line(&mut self) -> String {
        let template = TEMPLATES[(self.next_u64() % TEMPLATES.len() as u64) as usize];
        let mut out = String::with_capacity(template.len() + LINE_SLOT_SLACK);
        let mut rest = template;
        while let Some(at) = rest.find('{') {
            out.push_str(&rest[..at]);
            let (slot, tail) = rest[at..].split_at(3);
            match slot {
                "{n}" => out.push_str(&(self.next_u64() % NUMBER_SLOT_BOUND).to_string()),
                "{h}" => out.push_str(&format!("{:016x}{:016x}", self.next_u64(), self.next_u64())),
                "{w}" => out.push_str(WORDS[(self.next_u64() % WORDS.len() as u64) as usize]),
                _ => out.push_str(slot),
            }
            rest = tail;
        }
        out.push_str(rest);
        out
    }
}

/// Tokens in `lines` under `analyzer`, through its inline scan.
fn count_tokens(analyzer: &str, lines: &[String]) -> usize {
    let mut tokens = 0usize;
    let mut count = |_: &str| tokens += 1;
    for line in lines {
        match analyzer {
            "standard" => StandardTokenizer.tokenize_each_inline(line, &mut count),
            "pattern" => PatternTokenizer.tokenize_each_inline(line, &mut count),
            _ => SplitByNonAlphaTokenizer.tokenize_each_inline(line, &mut count),
        }
    }
    black_box(tokens)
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

/// A built table, kept for the query timings; its directory lives as long
/// as it does.
struct Built {
    _dir: TempDir,
    conn: Connection,
    elapsed: Duration,
    bytes: u64,
}

/// Build a table of `lines` with `body` under `analyzer`: the wall time to
/// settled and the bytes it holds.
fn build(analyzer: &str, lines: &[String]) -> Built {
    let dir = TempDir::new().expect("table dir");
    let conn = connect(dir.path().to_str().expect("utf8 path")).expect("connect");
    let schema = Arc::new(Schema::new(vec![Field::new(
        "body",
        DataType::LargeUtf8,
        false,
    )]));
    let started = Instant::now();
    let table = conn
        .create_table(
            TABLE,
            Arc::clone(&schema),
            IndexSpec::new().fts(FtsField::new("body").analyzer(analyzer).positions(true)),
        )
        .expect("create table");
    for chunk in lines.chunks(APPEND_LINES) {
        let column = LargeStringArray::from_iter_values(chunk.iter().map(String::as_str));
        let batch =
            RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(column)]).expect("batch");
        table.append(&batch, None).expect("append");
    }
    table
        .optimize(&OptimizeOptions::default())
        .expect("optimize");
    let elapsed = started.elapsed();
    let bytes = dir_bytes(dir.path());
    Built {
        _dir: dir,
        conn,
        elapsed,
        bytes,
    }
}

/// Run `query` once on `conn`'s table: the rows it returned.
fn run_query(conn: &Connection, query: &Query) -> usize {
    match query {
        Query::Bm25(q) => {
            let table = conn.open_table(TABLE).expect("open");
            table
                .bm25_search("body", q, TOP_K, Bm25SearchOptions::new(), None)
                .expect("bm25_search")
                .iter()
                .map(RecordBatch::num_rows)
                .sum()
        }
        Query::Count(sql) => {
            let batches = conn
                .query_sql(&sql.replace("{t}", TABLE))
                .expect("count query");
            let count = batches[0]
                .column(0)
                .as_any()
                .downcast_ref::<Int64Array>()
                .expect("a count")
                .value(0);
            usize::try_from(count).expect("a count is not negative")
        }
    }
}

/// Median warm latency (ns) of each of `queries` on `conn`'s table, after
/// one untimed run, with the rows each returned.
fn time_queries(conn: &Connection, queries: &[(&str, Query)], iters: usize) -> Vec<(f64, usize)> {
    queries
        .iter()
        .map(|(_, query)| {
            let rows = run_query(conn, query);
            let mut times = Vec::with_capacity(iters);
            for _ in 0..iters {
                let started = Instant::now();
                black_box(run_query(conn, query));
                times.push(started.elapsed());
            }
            (percentile(&mut times, P50).as_secs_f64() * NS_PER_SEC, rows)
        })
        .collect()
}

/// Run the diagnostic.
pub fn run() {
    let n_lines = env_usize("INFINO_BENCH_ANALYZER_LINES", DEFAULT_LINES).max(1);
    let iters = env_usize("INFINO_DIAG_ITERS", DEFAULT_ITERS).max(1);
    let query_iters = env_usize("INFINO_DIAG_QUERY_ITERS", DEFAULT_QUERY_ITERS).max(1);
    let parquet = env::var("INFINO_BENCH_ANALYZER_PARQUET").ok();
    let (lines, queries, corpus): (Vec<String>, &[(&str, Query)], String) = match &parquet {
        Some(dir) => {
            let shards = parquet_shards_for(&CorpusSource::LocalParquet { dir: dir.into() });
            let docs = parquet_text_docs(&shards, n_lines);
            (docs, &PROSE_QUERIES, format!("documents from `{dir}`"))
        }
        None => {
            let mut generator = Lines(SEED);
            let lines = (0..n_lines).map(|_| generator.line()).collect();
            (lines, &LOG_QUERIES, "synthetic log lines".to_owned())
        }
    };
    let n_lines = lines.len();
    let input_bytes: usize = lines.iter().map(String::len).sum();
    eprintln!(
        "[analyzers] {} {corpus}, {} bytes",
        fmt_count(n_lines),
        fmt_count(input_bytes)
    );

    let mut rows: Vec<Vec<Cell>> = Vec::new();
    let mut query_rows: Vec<Vec<Cell>> = Vec::new();
    for analyzer in ANALYZERS {
        let mut times = Vec::with_capacity(iters);
        let mut tokens = 0;
        for _ in 0..iters {
            let started = Instant::now();
            tokens = count_tokens(analyzer, &lines);
            times.push(started.elapsed());
        }
        let p50 = percentile(&mut times, P50).as_secs_f64();
        let bandwidth = input_bytes as f64 / p50;
        let token_rate = tokens as f64 / p50;
        let built = build(analyzer, &lines);
        let build_ns = built.elapsed.as_secs_f64() * NS_PER_SEC;
        let stored_mib = built.bytes as f64 / BYTES_PER_MIB;
        eprintln!(
            "[analyzers] {analyzer}: {} tokens, tokenize {} ({}), build {}, stored {stored_mib:.1} MiB",
            fmt_count(tokens),
            fmt_bandwidth(bandwidth),
            fmt_throughput(token_rate),
            fmt_time(build_ns)
        );
        rows.push(vec![
            text(analyzer),
            text(fmt_count(tokens)),
            metric(bandwidth, fmt_bandwidth(bandwidth), Better::Higher),
            metric(token_rate, fmt_throughput(token_rate), Better::Higher),
            metric(build_ns, fmt_time(build_ns), Better::Lower),
            metric(stored_mib, format!("{stored_mib:.1} MiB"), Better::Lower),
        ]);
        for ((label, _), (p50, hits)) in
            queries
                .iter()
                .zip(time_queries(&built.conn, queries, query_iters))
        {
            eprintln!(
                "[analyzers] {analyzer}: {label}: {} rows, p50 {}",
                fmt_count(hits),
                fmt_time(p50)
            );
            query_rows.push(vec![
                text(analyzer),
                text(*label),
                text(fmt_count(hits)),
                metric(p50, fmt_time(p50), Better::Lower),
            ]);
        }
    }

    let mut report = Report::load("analyzers");
    report.emit(&Section {
        anchor: "bench/diagnostic/analyzers".into(),
        title: "Full-text analyzers on log text".into(),
        note: format!(
            "{} {corpus} ({} bytes). Tokenize: the analyzer's inline scan, the index \
             build's path, median of {iters} passes. Build: one full-text column under the \
             analyzer, appended in {} -line batches and optimized; stored is the table's bytes \
             on disk. Queries: warm, on that table, median of {query_iters} runs after one \
             untimed run; rows differ by analyzer because the terms do.",
            fmt_count(n_lines),
            fmt_count(input_bytes),
            fmt_count(APPEND_LINES)
        ),
        blocks: vec![
            Block {
                subtitle: "Tokenize, build and size".into(),
                headers: vec![
                    "Analyzer".into(),
                    "Tokens".into(),
                    "Tokenize".into(),
                    "Tokens/s".into(),
                    "Build".into(),
                    "Stored".into(),
                ],
                rows,
            },
            Block {
                subtitle: "Warm queries".into(),
                headers: vec![
                    "Analyzer".into(),
                    "Query".into(),
                    "Rows".into(),
                    "p50".into(),
                ],
                rows: query_rows,
            },
        ],
    });
    report.save();
}
