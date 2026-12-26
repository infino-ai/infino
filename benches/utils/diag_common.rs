// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! Shared harness for the query-path diagnostics (`sql-diag`,
//! `fts-diag`).
//!
//! Both diagnostics measure per-query paths over the *same* kind of
//! table, so they build and configure it the same way — one scale knob
//! (`INFINO_BENCH_SUPERTABLE_DOCS`), one iters knob (`INFINO_DIAG_ITERS`),
//! one corpus, one supertable build, one set of stat/format helpers.
//! Each diagnostic then plugs in only its own measurements. Without this
//! the diagnostics drift into separate config surfaces (different doc-count
//! knobs, different corpora, different stores), which is exactly what this
//! module exists to prevent.

use std::{
    sync::Arc,
    time::{Duration, Instant},
};

use arrow_array::{ArrayRef, Int64Array, LargeStringArray, RecordBatch};
use arrow_schema::{DataType, Field, Schema};
use infino::{
    OptimizeOptions,
    superfile::builder::FtsConfig,
    supertable::{OptimizeError, Supertable, SupertableOptions},
};
use rayon::ThreadPoolBuilder;

use crate::corpus::{self, MmapTextCorpus};

/// Rows per commit — matches the headline benches' `WRITE_CHUNK` so the
/// diagnostic's superfile count mirrors production shapes.
pub const WRITE_CHUNK: usize = 65_536;

// ─── Shared env-knob parsers ────────────────────────────────────────────────
// One definition for every diagnostic's numeric/boolean knobs (concurrent,
// recall_while_ingest, …), so their parse semantics can't drift apart.

/// Parse a `usize` from env `key` (whitespace-trimmed); falls back to
/// `default` when unset or unparseable.
pub(crate) fn env_usize(key: &str, default: usize) -> usize {
    std::env::var(key)
        .ok()
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or(default)
}

/// Parse a `u64` from env `key` (whitespace-trimmed); falls back to `default`
/// when unset or unparseable.
pub(crate) fn env_u64(key: &str, default: u64) -> u64 {
    std::env::var(key)
        .ok()
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or(default)
}

/// Boolean env knob defaulting to `true`: unset (or a truthy value) → true;
/// `0` / `false` / `no` (case-insensitive) → false.
pub(crate) fn env_bool_default_true(key: &str) -> bool {
    match std::env::var(key) {
        Ok(v) => !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "false" | "no"),
        Err(_) => true,
    }
}

/// Round-robin category labels (matches `superfile::sql::CATEGORIES`).
pub const CATEGORIES: &[&str] = &["rust", "python", "go", "sql"];

/// Default timed iters per path; override with `INFINO_DIAG_ITERS`.
const DEFAULT_ITERS: usize = 15;

/// Unified diagnostic config: one scale knob, one iters knob, shared by
/// every query-path diagnostic.
pub struct DiagConfig {
    pub n_docs: usize,
    pub iters: usize,
    /// Build the table as a **single superfile** (one writer, one commit)
    /// instead of the default many-superfile layout (a commit produces
    /// one superfile per writer thread = cpu/2). Lets a diagnostic
    /// separate intrinsic single-superfile kernel cost from
    /// cross-superfile fan-out. Set `INFINO_DIAG_SINGLE_SUPERFILE=1`.
    pub single_superfile: bool,
    /// Override the reader pool thread count (`INFINO_DIAG_READER_THREADS`).
    /// `None` = engine default (num_cpu). Setting it to 1 disables the
    /// intra-superfile sub-range fan-out (which triggers when
    /// pool_threads > superfile count), isolating that machinery's cost.
    pub reader_threads: Option<usize>,
}

/// Read the diagnostic config from the single shared set of knobs.
pub fn config() -> DiagConfig {
    let iters = std::env::var("INFINO_DIAG_ITERS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(DEFAULT_ITERS);
    DiagConfig {
        n_docs: corpus::supertable_docs(),
        iters,
        reader_threads: std::env::var("INFINO_DIAG_READER_THREADS")
            .ok()
            .and_then(|s| s.parse().ok()),
        single_superfile: std::env::var("INFINO_DIAG_SINGLE_SUPERFILE").is_ok(),
    }
}

/// Scalar schema for the diagnostic table: `title` (FTS) + `category` +
/// `rating`. No vector index — vectors never touch the scored/scalar
/// paths these diagnostics measure, so omitting them keeps the build
/// cheap while leaving the measured paths identical.
pub fn diag_schema() -> Arc<Schema> {
    Arc::new(Schema::new(vec![
        Field::new("title", DataType::LargeUtf8, false),
        Field::new("category", DataType::LargeUtf8, false),
        Field::new("rating", DataType::Int64, false),
    ]))
}

/// Supertable options for the diagnostic table (scalar + FTS on `title`).
pub fn diag_options() -> SupertableOptions {
    SupertableOptions::new(
        diag_schema(),
        vec![FtsConfig::new("title").positions(true)],
        vec![],
    )
    .expect("diag supertable options")
}

/// Build one `WRITE_CHUNK`-row batch from `(id, text)` corpus rows.
pub fn chunk_batch(rows: &[(u64, &str)]) -> RecordBatch {
    let titles = LargeStringArray::from(rows.iter().map(|&(_, t)| t).collect::<Vec<_>>());
    let categories = LargeStringArray::from(
        rows.iter()
            .map(|&(id, _)| CATEGORIES[(id as usize) % CATEGORIES.len()])
            .collect::<Vec<_>>(),
    );
    let ratings = Int64Array::from(
        rows.iter()
            .map(|&(id, _)| (id % 100) as i64)
            .collect::<Vec<_>>(),
    );
    RecordBatch::try_new(
        diag_schema(),
        vec![Arc::new(titles), Arc::new(categories), Arc::new(ratings)],
    )
    .expect("chunk batch")
}

/// Build the diagnostic `Supertable` from a Zipfian `termNNNNN` corpus
/// (in-memory store, warm by construction). Returns the table plus the
/// chunk batches — the SQL diagnostic reuses them for its DataFusion
/// baselines; callers that only need the table can ignore them (the
/// batches own their data, so the corpus is dropped here).
///
/// Layout depends on [`DiagConfig::single_superfile`]: the default
/// commits per `WRITE_CHUNK` chunk (one superfile per writer thread each
/// commit ⇒ many superfiles), then runs default `optimize`; the
/// single-superfile mode uses a one-thread writer and one commit so the
/// whole table is one superfile (no cross-superfile fan-out).
pub fn build_supertable(cfg: &DiagConfig) -> (Supertable, Vec<RecordBatch>) {
    let corpus = MmapTextCorpus::generate(cfg.n_docs, 1);
    let batches: Vec<RecordBatch> = corpus.rows().chunks(WRITE_CHUNK).map(chunk_batch).collect();

    // Optional reader-pool override (isolates the sub-range fan-out cost).
    let with_reader = |o: SupertableOptions| -> SupertableOptions {
        match cfg.reader_threads {
            Some(n) => o.with_reader_pool(Arc::new(
                ThreadPoolBuilder::new()
                    .num_threads(n)
                    .build()
                    .expect("reader pool"),
            )),
            None => o,
        }
    };

    if cfg.single_superfile {
        // One writer thread + one commit ⇒ exactly one superfile.
        let pool = Arc::new(
            ThreadPoolBuilder::new()
                .num_threads(1)
                .build()
                .expect("single-thread writer pool"),
        );
        let table = Supertable::create(with_reader(diag_options().with_writer_pool(pool)))
            .expect("create diag supertable");
        {
            let mut writer = table.writer().expect("writer");
            for batch in &batches {
                writer.append(batch).expect("append");
            }
            writer.commit().expect("commit");
        }
        return (table, batches);
    }

    let table = Supertable::create(with_reader(diag_options())).expect("create diag supertable");
    {
        let mut writer = table.writer().expect("writer");
        for batch in &batches {
            writer.append(batch).expect("append");
            writer.commit().expect("commit");
        }
    }
    // Optimize with defaults — the maintenance step a real deployment runs.
    // (At small totals this leaves the per-commit superfiles as-is, since
    // optimize only merges once the total exceeds the target size.)
    // Best-effort: this table is in-memory (no storage provider), so once
    // the total crosses the merge target the compaction step returns
    // `NoStorage` — the same class GC already tolerates in `optimize`. The
    // diag's timed kernel/resolve split runs over the per-commit
    // superfiles either way; tolerate it so the diag scales past the merge
    // threshold instead of aborting.
    match table.optimize(&OptimizeOptions::default()) {
        Ok(_) | Err(OptimizeError::NoStorage) => {}
        Err(other) => panic!("optimize diag supertable: {other}"),
    }
    (table, batches)
}

/// A wide table's schema: `columns` non-null `Int64` columns, `c0`, `c1`, ….
pub fn int64_schema(columns: usize) -> Arc<Schema> {
    Arc::new(Schema::new(
        (0..columns)
            .map(|i| Field::new(format!("c{i}"), DataType::Int64, false))
            .collect::<Vec<_>>(),
    ))
}

/// `rows` rows for an [`int64_schema`] table. `seed` picks the values: no two
/// cells of one batch, or of batches with different seeds, hold the same one.
pub fn int64_batch(schema: &Arc<Schema>, rows: usize, seed: usize) -> RecordBatch {
    let columns = schema.fields().len();
    let arrays: Vec<ArrayRef> = (0..columns)
        .map(|column| {
            let values: Vec<i64> = (0..rows)
                .map(|row| (seed * rows * columns + column * rows + row) as i64)
                .collect();
            Arc::new(Int64Array::from(values)) as ArrayRef
        })
        .collect();
    RecordBatch::try_new(Arc::clone(schema), arrays).expect("int64 batch")
}

/// The `p`-th percentile of `samples` (sorts in place). `Duration::ZERO`
/// for an empty slice.
pub fn percentile(samples: &mut [Duration], p: usize) -> Duration {
    if samples.is_empty() {
        return Duration::ZERO;
    }
    samples.sort_unstable();
    let rank = ((p as f64 / 100.0) * samples.len() as f64).ceil() as usize;
    samples[rank.saturating_sub(1).min(samples.len() - 1)]
}

/// Right-aligned µs/ms formatting, shared across diagnostic tables.
pub fn fmt(d: Duration) -> String {
    let us = d.as_secs_f64() * 1e6;
    if us < 1000.0 {
        format!("{us:>9.1} µs")
    } else {
        format!("{:>9.2} ms", us / 1000.0)
    }
}

/// Time `f` once (warm-up) then `iters` times; return (p50, mean, rows).
pub fn time_path(iters: usize, mut f: impl FnMut() -> usize) -> (Duration, Duration, usize) {
    let rows = f();
    let mut samples = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t = Instant::now();
        let out = f();
        samples.push(t.elapsed());
        std::hint::black_box(out);
    }
    let sum: u128 = samples.iter().map(|d| d.as_nanos()).sum();
    let mean = Duration::from_nanos((sum / samples.len().max(1) as u128) as u64);
    (percentile(&mut samples, 50), mean, rows)
}
