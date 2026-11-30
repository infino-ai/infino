// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! What each base analyzer costs on the same text: tokenizer throughput,
//! and the build time and stored size of a one-column superfile.
//!
//! The text is host names, URIs and paths, the values a `pattern` column is
//! declared for, generated from a fixed seed so every run sees the same
//! bytes. Tokenizing runs single-threaded through each tokenizer's inline
//! scan, the path the FTS build takes, and reports the best of several
//! passes. The build is the production `SuperfileBuilder` path at the
//! default (positionless) config.
//!
//! Invoked as `cargo bench -- analyzers`.

use std::{
    hint::black_box,
    sync::Arc,
    time::{Duration, Instant},
};

use arrow_array::{Decimal128Array, LargeStringArray, RecordBatch};
use arrow_schema::{DataType, Field, Schema};
use infino::{
    Analyzer,
    superfile::{
        builder::{BuilderOptions, FtsConfig, SuperfileBuilder},
        fts::tokenize::{PatternTokenizer, StandardTokenizer},
    },
};

use crate::{
    diag_common::env_usize,
    markdown::{fmt_count, fmt_time},
};

/// Values generated; override with `INFINO_BENCH_ANALYZER_VALUES`.
const DEFAULT_VALUES: usize = 1_000_000;
/// Timed tokenizing passes per analyzer; the best is reported.
const TOKENIZE_PASSES: usize = 5;
/// Seed of the value generator, so every run sees the same text.
const SEED: u64 = 0x5EED_1546;
/// Rows per `add_batch`, as the FTS bench harness uses.
const WRITE_CHUNK: usize = 65_536;
/// Decimal128 shape of the id column.
const ID_PRECISION: u8 = 38;
const ID_SCALE: i8 = 0;
const ID_COLUMN: &str = "doc_id";
const TEXT_COLUMN: &str = "host";
const NS_PER_SEC: f64 = 1e9;
const BYTES_PER_MB: f64 = 1e6;
const TOKENS_PER_MILLION: f64 = 1e6;

/// Labels the values are drawn from.
const LABELS: [&str; 16] = [
    "www", "api", "Mail", "cdn", "Example", "static", "auth", "login", "eu-west", "us_east",
    "Shop", "img", "v2", "internal", "dev", "metrics",
];
/// Top-level domains.
const TLDS: [&str; 6] = ["com", "org", "net", "io", "co.uk", "de"];
/// Path segments of a URI.
const SEGMENTS: [&str; 10] = [
    "index.html",
    "Users",
    "api",
    "v1",
    "search",
    "q=Rust&page=2",
    "static",
    "app.js",
    "README",
    "a%20b",
];
/// The port a generated URI names.
const URI_PORT: u16 = 8443;
/// How many shapes the generator rotates through: a host, a URI, a path.
const SHAPES: u64 = 3;
/// The most labels in a host name and segments in a path.
const MAX_PARTS: u64 = 4;

/// splitmix64: a small, fixed generator, so the text does not depend on a
/// crate's random-number algorithm.
struct SplitMix(u64);

impl SplitMix {
    const GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;
    const MIX1: u64 = 0xBF58_476D_1CE4_E5B9;
    const MIX2: u64 = 0x94D0_49BB_1331_11EB;
    const SHIFT1: u32 = 30;
    const SHIFT2: u32 = 27;
    const SHIFT3: u32 = 31;

    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(Self::GAMMA);
        let mut z = self.0;
        z = (z ^ (z >> Self::SHIFT1)).wrapping_mul(Self::MIX1);
        z = (z ^ (z >> Self::SHIFT2)).wrapping_mul(Self::MIX2);
        z ^ (z >> Self::SHIFT3)
    }

    fn pick<'a>(&mut self, from: &[&'a str]) -> &'a str {
        from[(self.next() % from.len() as u64) as usize]
    }

    fn parts(&mut self) -> u64 {
        1 + self.next() % MAX_PARTS
    }
}

/// `n` host names, URIs and paths, in rotation.
fn generate(n: usize) -> Vec<String> {
    let mut rng = SplitMix(SEED);
    (0..n)
        .map(|i| {
            let mut host = String::new();
            for _ in 0..rng.parts() {
                host.push_str(rng.pick(&LABELS));
                host.push('.');
            }
            host.push_str(rng.pick(&TLDS));
            let mut path = String::new();
            for _ in 0..rng.parts() {
                path.push('/');
                path.push_str(rng.pick(&SEGMENTS));
            }
            match i as u64 % SHAPES {
                0 => host,
                1 => format!("https://{host}:{URI_PORT}{path}"),
                _ => path,
            }
        })
        .collect()
}

/// The best of [`TOKENIZE_PASSES`] single-threaded passes of `scan` over
/// `values`, and the tokens one pass emits.
fn time_tokenize(values: &[String], scan: impl Fn(&str, &mut usize)) -> (Duration, usize) {
    let mut best = Duration::MAX;
    let mut tokens = 0;
    for _ in 0..TOKENIZE_PASSES {
        let mut count = 0;
        let start = Instant::now();
        for value in values {
            scan(value, &mut count);
        }
        best = best.min(start.elapsed());
        tokens = black_box(count);
    }
    (best, tokens)
}

/// Build one positionless superfile over `values` with `analyzer`, and
/// return its stored size and build time.
fn build(values: &[String], analyzer: Analyzer) -> (usize, Duration) {
    let schema = Arc::new(Schema::new(vec![
        Field::new(
            ID_COLUMN,
            DataType::Decimal128(ID_PRECISION, ID_SCALE),
            false,
        ),
        Field::new(TEXT_COLUMN, DataType::LargeUtf8, false),
    ]));
    let opts = BuilderOptions::new(
        Arc::clone(&schema),
        ID_COLUMN,
        vec![FtsConfig::new(TEXT_COLUMN).analyzer(analyzer)],
        vec![],
    );
    let start = Instant::now();
    let mut builder = SuperfileBuilder::new(opts).expect("SuperfileBuilder::new");
    for (chunk_index, chunk) in values.chunks(WRITE_CHUNK).enumerate() {
        let first = chunk_index * WRITE_CHUNK;
        let ids = (first..first + chunk.len())
            .map(|id| Some(id as i128))
            .collect::<Decimal128Array>()
            .with_precision_and_scale(ID_PRECISION, ID_SCALE)
            .expect("decimal128 precision/scale");
        let texts = LargeStringArray::from(chunk.iter().map(String::as_str).collect::<Vec<_>>());
        let batch = RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(ids), Arc::new(texts)])
            .expect("RecordBatch");
        builder.add_batch(&batch, &[]).expect("add_batch");
    }
    let bytes = builder.finish().expect("SuperfileBuilder::finish");
    (bytes.len(), start.elapsed())
}

pub fn run() {
    let n = env_usize("INFINO_BENCH_ANALYZER_VALUES", DEFAULT_VALUES);
    let values = generate(n);
    let text_bytes: usize = values.iter().map(String::len).sum();
    eprintln!(
        "[analyzers] {} host names, URIs and paths, {:.1} MB",
        fmt_count(n),
        text_bytes as f64 / BYTES_PER_MB
    );

    let standard = time_tokenize(&values, |v, count| {
        StandardTokenizer.tokenize_each_inline(v, |_| *count += 1)
    });
    let pattern = time_tokenize(&values, |v, count| {
        PatternTokenizer.tokenize_each_inline(v, |_| *count += 1)
    });

    println!();
    println!(
        "**Analyzer cost: {} host names, URIs and paths ({:.1} MB)**",
        fmt_count(n),
        text_bytes as f64 / BYTES_PER_MB
    );
    println!();
    println!(
        "| Analyzer | Tokenize (best of {TOKENIZE_PASSES}, 1 thread) | MB/s | M tokens/s | Tokens | Build (positionless) | Stored size |"
    );
    println!("| --- | --: | --: | --: | --: | --: | --: |");
    for (label, analyzer, (elapsed, tokens)) in [
        ("standard", Analyzer::Standard, standard),
        ("pattern", Analyzer::Pattern, pattern),
    ] {
        let (stored, build_time) = build(&values, analyzer);
        let secs = elapsed.as_nanos() as f64 / NS_PER_SEC;
        println!(
            "| `{label}` | {} | {:.0} | {:.1} | {} | {} | {:.1} MB |",
            fmt_time(elapsed.as_nanos() as f64),
            text_bytes as f64 / BYTES_PER_MB / secs,
            tokens as f64 / TOKENS_PER_MILLION / secs,
            fmt_count(tokens),
            fmt_time(build_time.as_nanos() as f64),
            stored as f64 / BYTES_PER_MB,
        );
    }
}
