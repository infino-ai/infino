// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! Concurrent ingest + query contention harness.
//!
//! Measures sustained reader latency and throughput under two conditions:
//! - **baseline**: N readers per table firing queries in a tight loop, no writers.
//! - **contention**: same readers + `WRITERS` writers per table appending continuously.
//!
//! All `TENANTS` tables are built up front and stay open, with default pool
//! construction, so the process thread inventory grows with the tenant count
//! exactly as in a multi-tenant server. Both phases load **all tables at
//! once**; latencies aggregate across tables per modality, and peak OS
//! thread count is sampled per phase — the headline metric for pool /
//! runtime consolidation.
//!
//! Duration-based, not iteration-based: each condition runs a fixed
//! wall-clock window (default 15 s, 3 s warmup discarded) so readers and
//! writers genuinely overlap. Runs on a `multi_thread` tokio runtime so
//! `bridge_sync_to_async` takes the `block_in_place` path, as in production.
//!
//! Knobs (env vars):
//!   INFINO_BENCH_CONCURRENT_DOCS      corpus size per table (default 200_000)
//!   INFINO_BENCH_CONCURRENT_READERS   reader tasks per modality per table (default 8)
//!   INFINO_BENCH_CONCURRENT_WRITERS   appending writers per table (default 1)
//!   INFINO_BENCH_CONCURRENT_TENANTS   tables open + loaded simultaneously (default 1)
//!   INFINO_BENCH_CONCURRENT_DURATION  measurement window in seconds (default 15)
//!   INFINO_BENCH_CONCURRENT_WARMUP    warmup seconds to discard (default 3)
//!   INFINO_BENCH_CONCURRENT_BASELINE  set to 0 to skip the no-writer phase
//!   INFINO_BENCH_CONCURRENT_MUTATORS  deleting threads per table beside the writers (default 0)
//!   INFINO_BENCH_CONCURRENT_MUTATE_EVERY_MS  pause between one mutator's deletes (default 2000)
//!   INFINO_BENCH_CONCURRENT_ADD_COLUMN_EVERY  writer 0 adds a new column every Nth append (default 0: never)
//!   INFINO_BENCH_CONCURRENT_HANDLES  handles per table the writers spread over, each standing
//!                                    in for a process; the first is the readers' own (default 1,
//!                                    at most the writer count)
//!   INFINO_BENCH_STORE               when set, tables live on that object store (rustfs, s3,
//!                                    azure, gcs, local; see `tiers`) instead of a temporary
//!                                    directory, and their prefix is deleted afterwards
//!
//! Invoked as `cargo bench -- concurrent`.

use std::{
    env,
    hint::black_box,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

use arrow_array::{FixedSizeListArray, Float32Array, LargeStringArray, RecordBatch};
use arrow_schema::{DataType, Field, Schema};
use datafusion::prelude::{Expr, col, lit};
use futures::future::join_all;
use infino::{
    Bm25SearchOptions, VectorSearchOptions,
    storage::{LocalFsStorageProvider, StorageProvider},
    superfile::{
        builder::{FtsConfig, VectorConfig},
        vector::{distance::Metric, rerank_codec::RerankCodec},
    },
    supertable::{Supertable, SupertableOptions},
};
use tempfile::TempDir;

use crate::{
    markdown::fmt_time,
    report::{Better, Block, Cell, Report, Section, metric, text},
    tiers::{self, StorageFixture, cleanup_prefix},
};

const DEFAULT_DOCS: usize = 200_000;
const DEFAULT_READERS: usize = 8;
const DEFAULT_WRITERS: usize = 1;
const DEFAULT_TENANTS: usize = 1;
const DEFAULT_DURATION_SECS: u64 = 15;
const DEFAULT_WARMUP_SECS: u64 = 3;
const DEFAULT_MUTATORS: usize = 0;
/// Pause between one mutator's deletes.
const DEFAULT_MUTATE_EVERY_MS: u64 = 2_000;
/// Corpus rows one delete retires.
const DELETE_BATCH: usize = 100;
const DEFAULT_ADD_COLUMN_EVERY: usize = 0;
const DEFAULT_HANDLES: usize = 1;
/// The appends a writer numbers from: clear of the corpus rows the
/// mutators delete.
const WRITER_ROWS_FROM: usize = 1_000_000;
/// How often a mutator waiting out its pause checks for the phase's end.
const MUTATOR_STOP_POLL: Duration = Duration::from_millis(50);
const QUERY_FIELD: &str = "title";
const QUERY_TERM: &str = "alpha";
const VEC_COLUMN: &str = "emb";
/// dim=128 is large enough for the shortlist+rerank CPU to show pool-routing
/// impact under contention, but small enough for fast fixture builds.
const VEC_DIM: usize = 128;
const VEC_ROT_SEED: u64 = 7;
const TOP_K: usize = 10;
const WRITER_BATCH: usize = 1_024;
const CORPUS_CHUNKS: usize = 8;
const FALLBACK_SIM_WORKERS: usize = 4;
/// Thread-count poll cadence — pools live for whole phases, so 200 ms
/// catches the peak.
const THREAD_SAMPLE_INTERVAL: Duration = Duration::from_millis(200);

fn env_usize(key: &str, default: usize) -> usize {
    env::var(key)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

fn env_u64(key: &str, default: u64) -> u64 {
    env::var(key)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

fn n_docs() -> usize {
    env_usize("INFINO_BENCH_CONCURRENT_DOCS", DEFAULT_DOCS)
}

fn n_readers() -> usize {
    env_usize("INFINO_BENCH_CONCURRENT_READERS", DEFAULT_READERS)
}

fn n_writers() -> usize {
    env_usize("INFINO_BENCH_CONCURRENT_WRITERS", DEFAULT_WRITERS)
}

fn n_tenants() -> usize {
    env_usize("INFINO_BENCH_CONCURRENT_TENANTS", DEFAULT_TENANTS)
}

fn duration_secs() -> u64 {
    env_u64("INFINO_BENCH_CONCURRENT_DURATION", DEFAULT_DURATION_SECS)
}

fn warmup_secs() -> u64 {
    env_u64("INFINO_BENCH_CONCURRENT_WARMUP", DEFAULT_WARMUP_SECS)
}

fn n_mutators() -> usize {
    env_usize("INFINO_BENCH_CONCURRENT_MUTATORS", DEFAULT_MUTATORS)
}

fn mutate_every() -> Duration {
    Duration::from_millis(env_u64(
        "INFINO_BENCH_CONCURRENT_MUTATE_EVERY_MS",
        DEFAULT_MUTATE_EVERY_MS,
    ))
}

fn add_column_every() -> usize {
    env_usize(
        "INFINO_BENCH_CONCURRENT_ADD_COLUMN_EVERY",
        DEFAULT_ADD_COLUMN_EVERY,
    )
}

/// Handles the writers spread over, never more than there are writers:
/// writer `i` writes through handle `i % n_handles()`, so a handle past the
/// writer count would sit unused while the report counted it.
fn n_handles() -> usize {
    env_usize("INFINO_BENCH_CONCURRENT_HANDLES", DEFAULT_HANDLES).clamp(1, n_writers().max(1))
}

fn run_baseline() -> bool {
    env::var("INFINO_BENCH_CONCURRENT_BASELINE")
        .map(|v| v != "0")
        .unwrap_or(true)
}

// ─── OS thread count ──────────────────────────────────────────────────────────

/// Current OS thread count of this process (procfs on Linux, `ps -M`
/// on macOS).
fn current_thread_count() -> Option<usize> {
    #[cfg(target_os = "linux")]
    {
        let s = std::fs::read_to_string("/proc/self/status").ok()?;
        return s
            .lines()
            .find_map(|l| l.strip_prefix("Threads:"))
            .and_then(|rest| rest.trim().parse().ok());
    }
    #[cfg(target_os = "macos")]
    {
        let out = std::process::Command::new("ps")
            .args(["-M", "-p", &std::process::id().to_string()])
            .output()
            .ok()?;
        let rows = String::from_utf8_lossy(&out.stdout).lines().count();
        return (rows > 1).then(|| rows - 1);
    }
    #[allow(unreachable_code)]
    None
}

/// Background sampler recording peak OS thread count over a phase.
struct ThreadSampler {
    stop: Arc<AtomicBool>,
    handle: JoinHandle<usize>,
}

impl ThreadSampler {
    fn start() -> Self {
        let stop = Arc::new(AtomicBool::new(false));
        let stop_t = Arc::clone(&stop);
        let handle = thread::Builder::new()
            .name("thread-sampler".into())
            .spawn(move || {
                let mut peak = current_thread_count().unwrap_or(0);
                while !stop_t.load(Ordering::Relaxed) {
                    if let Some(n) = current_thread_count() {
                        peak = peak.max(n);
                    }
                    thread::sleep(THREAD_SAMPLE_INTERVAL);
                }
                peak
            })
            .expect("spawn thread-sampler");
        Self { stop, handle }
    }

    fn stop(self) -> usize {
        self.stop.store(true, Ordering::Relaxed);
        self.handle.join().expect("thread-sampler join")
    }
}

// ─── Runtime ──────────────────────────────────────────────────────────────────

// Simulates the SaaS/axum process-level runtime.
fn build_sim_runtime() -> tokio::runtime::Runtime {
    let workers = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(FALLBACK_SIM_WORKERS);
    tokio::runtime::Builder::new_multi_thread()
        .worker_threads(workers)
        .enable_all()
        .build()
        .expect("sim runtime")
}

// ─── Fixture ──────────────────────────────────────────────────────────────────

struct Fixture {
    st: Supertable,
    /// The table's storage, for the extra writer handles.
    storage: Arc<dyn StorageProvider>,
    _store: FixtureStore,
}

/// Where a fixture's table lives.
enum FixtureStore {
    /// A temporary directory, removed when the fixture goes.
    Local { _dir: TempDir },
    /// The object store `INFINO_BENCH_STORE` names, its prefix deleted when
    /// the fixture goes.
    Selected(StorageFixture),
}

impl Drop for FixtureStore {
    fn drop(&mut self) {
        if let Self::Selected(fixture) = self
            && let Some(cleanup) = &fixture.cleanup
        {
            cleanup_prefix(cleanup);
        }
    }
}

/// Storage for one table: the object store `INFINO_BENCH_STORE` names when
/// set, a temporary directory otherwise.
fn fixture_store() -> (Arc<dyn StorageProvider>, FixtureStore) {
    if env::var_os("INFINO_BENCH_STORE").is_some() {
        let fixture = tiers::block_on(tiers::supertable_storage_fixture());
        (
            Arc::clone(&fixture.storage),
            FixtureStore::Selected(fixture),
        )
    } else {
        let dir = TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("localfs"));
        (storage, FixtureStore::Local { _dir: dir })
    }
}

impl Fixture {
    /// `n_handles()` handles on this table for its writers. The first is
    /// the fixture's own, which the readers and mutators also use: the
    /// process that queries the table writes to it too. The rest are opened
    /// over the same storage and share nothing in memory with it or each
    /// other, meeting only at the manifest pointer, as other processes
    /// would.
    fn writer_handles(&self) -> Vec<Supertable> {
        let mut handles = vec![self.st.clone()];
        handles.extend((1..n_handles()).map(|_| {
            Supertable::open(build_supertable_options(Arc::clone(&self.storage)))
                .expect("open a writer handle")
        }));
        handles
    }
}

fn concurrent_schema() -> Arc<Schema> {
    Arc::new(Schema::new(vec![
        Field::new("title", DataType::LargeUtf8, false),
        Field::new(
            VEC_COLUMN,
            DataType::FixedSizeList(
                Arc::new(Field::new("item", DataType::Float32, true)),
                VEC_DIM as i32,
            ),
            false,
        ),
    ]))
}

/// [`build_batch`] with one more column, `column`, nullable text, set on
/// every row: an append that adds the column to the table.
fn build_batch_with_column(start: usize, n: usize, column: &str) -> RecordBatch {
    let base = build_batch(start, n);
    let mut fields: Vec<Field> = base
        .schema()
        .fields()
        .iter()
        .map(|f| f.as_ref().clone())
        .collect();
    fields.push(Field::new(column, DataType::LargeUtf8, true));
    let mut columns = base.columns().to_vec();
    columns.push(Arc::new(LargeStringArray::from(vec![column; n])));
    RecordBatch::try_new(Arc::new(Schema::new(fields)), columns)
        .expect("batch with an added column")
}

fn build_batch(start: usize, n: usize) -> RecordBatch {
    let titles_owned: Vec<String> = (start..start + n)
        .map(|i| format!("alpha row{i:08}"))
        .collect();
    let titles: Vec<&str> = titles_owned.iter().map(|s| s.as_str()).collect();
    let title_arr = LargeStringArray::from(titles);

    // Deterministic non-zero vectors: coord j = (row_idx + j) as f32 % 1.0
    let floats: Vec<f32> = (start..start + n)
        .flat_map(|i| (0..VEC_DIM).map(move |j| ((i + j) % 97) as f32 + 0.1))
        .collect();
    let values = Arc::new(Float32Array::from(floats)) as Arc<dyn arrow_array::Array>;
    let item_field = Arc::new(Field::new("item", DataType::Float32, true));
    let emb_arr = FixedSizeListArray::try_new(item_field, VEC_DIM as i32, values, None)
        .expect("FixedSizeListArray from f32 values");

    RecordBatch::try_new(
        concurrent_schema(),
        vec![Arc::new(title_arr), Arc::new(emb_arr)],
    )
    .expect("RecordBatch shape matches concurrent_schema")
}

// Default pool construction — per-table pool/runtime growth is part of
// what this harness measures.
fn build_supertable_options(storage: Arc<dyn StorageProvider>) -> SupertableOptions {
    SupertableOptions::new(
        concurrent_schema(),
        vec![FtsConfig::new("title")],
        vec![VectorConfig {
            column: VEC_COLUMN.into(),
            dim: VEC_DIM,
            rot_seed: VEC_ROT_SEED,
            metric: Metric::Cosine,
            rerank_codec: RerankCodec::Fp32,
            provided_centroids: None,
        }],
    )
    .expect("SupertableOptions with FTS + vector")
    .with_storage(storage)
}

fn build_fixture(n_docs: usize) -> Fixture {
    let (storage, store) = fixture_store();
    let st = Supertable::create(build_supertable_options(Arc::clone(&storage)))
        .expect("create supertable");

    let chunk_size = n_docs.div_ceil(CORPUS_CHUNKS);
    let mut w = st.writer().expect("writer");
    for chunk in 0..CORPUS_CHUNKS {
        let start = chunk * chunk_size;
        let end = ((chunk + 1) * chunk_size).min(n_docs);
        if start >= end {
            break;
        }
        let batch = build_batch(start, end - start);
        w.append(&batch).expect("append");
        w.commit().expect("commit");
    }
    drop(w);

    Fixture {
        st,
        storage,
        _store: store,
    }
}

// ─── Measurement ──────────────────────────────────────────────────────────────

fn percentile(sorted: &[Duration], pct: f64) -> Duration {
    if sorted.is_empty() {
        return Duration::ZERO;
    }
    let idx = ((pct / 100.0) * (sorted.len() - 1) as f64).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

struct PhaseStat {
    p50: Duration,
    p95: Duration,
    p99: Duration,
    n: usize,
    qps: f64,
}

fn stat_from(mut latencies: Vec<Duration>, measure_secs: f64) -> PhaseStat {
    latencies.sort_unstable();
    let n = latencies.len();
    let qps = n as f64 / measure_secs;
    PhaseStat {
        p50: percentile(&latencies, 50.0),
        p95: percentile(&latencies, 95.0),
        p99: percentile(&latencies, 99.0),
        n,
        qps,
    }
}

// Each reader task fires queries in a tight loop for the entire phase window.
// Latencies recorded only after the warmup period — warmup opens lazy readers
// and populates caches without inflating measured numbers.
async fn reader_loop(
    st: Supertable,
    stop: Arc<AtomicBool>,
    phase_start: Instant,
    warmup: Duration,
) -> Vec<Duration> {
    let mut latencies = Vec::new();
    while !stop.load(Ordering::Relaxed) {
        let t0 = Instant::now();
        let _ = black_box(
            st.reader()
                .expect("reader")
                .bm25_search(
                    QUERY_FIELD,
                    QUERY_TERM,
                    TOP_K,
                    Bm25SearchOptions::new(),
                    None,
                )
                .expect("bm25_search"),
        );
        if phase_start.elapsed() > warmup {
            latencies.push(t0.elapsed());
        }
    }
    latencies
}

/// What one writer did over a phase.
#[derive(Default)]
struct WriterTally {
    commits: usize,
    /// Appends refused or failed: a writer slot taken, or a commit race
    /// lost past the retry budget.
    failed: usize,
}

// Writer loop: continuous append+commit for the entire phase window.
// Counts the appends that committed and the ones that failed; a failed one
// yields and retries. Writer 0 of a table adds a new column every
// `add_column_every()` appends when that is set.
fn writer_loop(st: Supertable, stop: Arc<AtomicBool>, writer: usize) -> WriterTally {
    let mut tally = WriterTally::default();
    let every = if writer == 0 { add_column_every() } else { 0 };
    let mut batch_start = WRITER_ROWS_FROM;
    let mut appends = 0usize;
    let mut added = 0usize;
    while !stop.load(Ordering::Relaxed) {
        appends += 1;
        let batch = if every > 0 && appends.is_multiple_of(every) {
            added += 1;
            build_batch_with_column(batch_start, WRITER_BATCH, &format!("extra_{added}"))
        } else {
            build_batch(batch_start, WRITER_BATCH)
        };
        if st.append(&batch).is_ok() {
            batch_start += WRITER_BATCH;
            tally.commits += 1;
        } else {
            tally.failed += 1;
            thread::yield_now();
        }
    }
    tally
}

// Mutator loop: deletes the next `DELETE_BATCH` corpus rows of its own
// stripe every `mutate_every()`, timing each delete, so the phase shows what
// a delete costs beside the writers' appends and what the writers lose to it.
// Stops early once its stripe runs past the corpus.
fn mutator_loop(
    st: Supertable,
    stop: Arc<AtomicBool>,
    stripe: (usize, usize),
    n_docs: usize,
    phase_start: Instant,
    warmup: Duration,
) -> Vec<Duration> {
    let (mutator, mutators) = stripe;
    let mut latencies = Vec::new();
    let mut round = 0usize;
    while !stop.load(Ordering::Relaxed) {
        let start = (round * mutators + mutator) * DELETE_BATCH;
        if start + DELETE_BATCH > n_docs {
            break;
        }
        let titles: Vec<Expr> = (start..start + DELETE_BATCH)
            .map(|i| lit(format!("alpha row{i:08}")))
            .collect();
        let t0 = Instant::now();
        st.delete(col(QUERY_FIELD).in_list(titles, false))
            .expect("delete");
        if phase_start.elapsed() > warmup {
            latencies.push(t0.elapsed());
        }
        round += 1;
        let resume = Instant::now() + mutate_every();
        while Instant::now() < resume && !stop.load(Ordering::Relaxed) {
            thread::sleep(MUTATOR_STOP_POLL);
        }
    }
    latencies
}

// Vector reader loop: rides the supertable fan-out, so its shortlist+rerank
// CPU lands on each table's reader_pool.
async fn vector_reader_loop(
    st: Supertable,
    stop: Arc<AtomicBool>,
    phase_start: Instant,
    warmup: Duration,
) -> Vec<Duration> {
    // Fixed unit-ish query vector — direction matters for cosine, magnitude doesn't.
    let query: Vec<f32> = (0..VEC_DIM).map(|j| (j % 13) as f32 + 0.5).collect();
    let mut latencies = Vec::new();
    while !stop.load(Ordering::Relaxed) {
        let t0 = Instant::now();
        let _ = black_box(
            st.vector_search(
                VEC_COLUMN,
                &query,
                TOP_K,
                VectorSearchOptions::new(),
                None,
                None,
            )
            .expect("vector_search"),
        );
        if phase_start.elapsed() > warmup {
            latencies.push(t0.elapsed());
        }
    }
    latencies
}

struct PhaseResult {
    fts: PhaseStat,
    vec: PhaseStat,
    /// Total commits across all tables' writers.
    commits: usize,
    /// Appends that failed across all tables' writers.
    failed_appends: usize,
    /// Every mutator's delete latencies, after warmup.
    deletes: Vec<Duration>,
    /// Peak OS thread count observed during the phase (0 if unavailable).
    peak_threads: usize,
    /// Per-table query counts (fts, vec) — fairness check across tenants.
    per_table_n: Vec<(usize, usize)>,
}

// Drives n_readers fts + n_readers vec tasks per table on all tables at
// once, plus `n_writers()` writers and `n_mutators()` mutators per table when
// `with_writer`. Writers and mutators run on blocking threads, the way async
// code should call `append` and `delete`.
fn run_phase(
    tables: &[Supertable],
    writer_handles: &[Vec<Supertable>],
    n_docs: usize,
    n_readers: usize,
    with_writer: bool,
    total: Duration,
    warmup: Duration,
) -> PhaseResult {
    let rt = build_sim_runtime();
    let stop = Arc::new(AtomicBool::new(false));
    let phase_start = Instant::now();
    let threads = ThreadSampler::start();

    let writers: Vec<_> = if with_writer {
        writer_handles
            .iter()
            .flat_map(|handles| {
                (0..n_writers()).map(move |writer| (&handles[writer % handles.len()], writer))
            })
            .map(|(st, writer)| {
                let st_w = st.clone();
                let stop_w = Arc::clone(&stop);
                rt.spawn_blocking(move || writer_loop(st_w, stop_w, writer))
            })
            .collect()
    } else {
        Vec::new()
    };
    let mutators: Vec<_> = if with_writer {
        let count = n_mutators();
        tables
            .iter()
            .flat_map(|st| (0..count).map(move |m| (st, m)))
            .map(|(st, m)| {
                let st_m = st.clone();
                let stop_m = Arc::clone(&stop);
                rt.spawn_blocking(move || {
                    mutator_loop(st_m, stop_m, (m, count), n_docs, phase_start, warmup)
                })
            })
            .collect()
    } else {
        Vec::new()
    };

    // Grouped per table so per-table counts survive aggregation.
    let fts_readers: Vec<Vec<_>> = tables
        .iter()
        .map(|st| {
            (0..n_readers)
                .map(|_| {
                    let st_r = st.clone();
                    let stop_r = Arc::clone(&stop);
                    rt.spawn(async move { reader_loop(st_r, stop_r, phase_start, warmup).await })
                })
                .collect()
        })
        .collect();

    let vec_readers: Vec<Vec<_>> = tables
        .iter()
        .map(|st| {
            (0..n_readers)
                .map(|_| {
                    let st_r = st.clone();
                    let stop_r = Arc::clone(&stop);
                    rt.spawn(
                        async move { vector_reader_loop(st_r, stop_r, phase_start, warmup).await },
                    )
                })
                .collect()
        })
        .collect();

    // Sleep on the calling thread; the rt drives tasks concurrently.
    std::thread::sleep(total);
    stop.store(true, Ordering::Relaxed);

    let (fts_by_table, vec_by_table): (Vec<Vec<Duration>>, Vec<Vec<Duration>>) =
        rt.block_on(async {
            let mut fts = Vec::with_capacity(fts_readers.len());
            for group in fts_readers {
                let lats: Vec<Duration> = join_all(group)
                    .await
                    .into_iter()
                    .flat_map(|r| r.expect("fts reader task"))
                    .collect();
                fts.push(lats);
            }
            let mut vec_l = Vec::with_capacity(vec_readers.len());
            for group in vec_readers {
                let lats: Vec<Duration> = join_all(group)
                    .await
                    .into_iter()
                    .flat_map(|r| r.expect("vec reader task"))
                    .collect();
                vec_l.push(lats);
            }
            (fts, vec_l)
        });

    let tallies: Vec<WriterTally> = rt.block_on(async {
        join_all(writers)
            .await
            .into_iter()
            .map(|r| r.expect("writer task"))
            .collect()
    });
    let commits = tallies.iter().map(|t| t.commits).sum();
    let failed_appends = tallies.iter().map(|t| t.failed).sum();
    let deletes: Vec<Duration> = rt.block_on(async {
        join_all(mutators)
            .await
            .into_iter()
            .flat_map(|r| r.expect("mutator task"))
            .collect()
    });

    let peak_threads = threads.stop();

    let per_table_n: Vec<(usize, usize)> = fts_by_table
        .iter()
        .zip(&vec_by_table)
        .map(|(f, v)| (f.len(), v.len()))
        .collect();
    let fts_all: Vec<Duration> = fts_by_table.into_iter().flatten().collect();
    let vec_all: Vec<Duration> = vec_by_table.into_iter().flatten().collect();

    let measure_secs = (total - warmup).as_secs_f64();
    PhaseResult {
        fts: stat_from(fts_all, measure_secs),
        vec: stat_from(vec_all, measure_secs),
        commits,
        failed_appends,
        deletes,
        peak_threads,
        per_table_n,
    }
}

// ─── Entry point ──────────────────────────────────────────────────────────────

pub fn run() {
    let docs = n_docs();
    let readers = n_readers();
    let tenants = n_tenants();
    let dur = Duration::from_secs(duration_secs());
    let warmup = Duration::from_secs(warmup_secs());

    let measure_secs = (dur - warmup).as_secs_f64();

    eprintln!(
        "[concurrent] {tenants} table(s), {docs} docs/{CORPUS_CHUNKS} superfiles each, \
         {readers} fts + {readers} vec readers per table, {:.0}s window ({:.0}s warmup discarded)",
        dur.as_secs_f64(),
        warmup.as_secs_f64(),
    );

    // All tables built up front and kept alive, as in a multi-tenant server.
    let fixtures: Vec<Fixture> = (0..tenants)
        .map(|t| {
            eprintln!("[concurrent] building table {t}...");
            build_fixture(docs)
        })
        .collect();
    let tables: Vec<Supertable> = fixtures.iter().map(|f| f.st.clone()).collect();
    let writer_handles: Vec<Vec<Supertable>> =
        fixtures.iter().map(Fixture::writer_handles).collect();

    let idle_threads = current_thread_count().unwrap_or(0);
    eprintln!("[concurrent] {idle_threads} OS threads after build, before load");

    let mut report = Report::load("concurrent");
    let mut rows: Vec<Vec<Cell>> = Vec::new();

    let with_baseline = run_baseline();

    let base = if with_baseline {
        eprintln!("[concurrent] baseline: readers on all {tenants} table(s), no writers...");
        Some(run_phase(
            &tables,
            &writer_handles,
            docs,
            readers,
            false,
            dur,
            warmup,
        ))
    } else {
        eprintln!("[concurrent] skipping baseline (INFINO_BENCH_CONCURRENT_BASELINE=0)");
        None
    };

    eprintln!(
        "[concurrent] contention: readers + {} writer(s) + {} mutator(s) per table on all {tenants} table(s)...",
        n_writers(),
        n_mutators()
    );
    let contend = run_phase(&tables, &writer_handles, docs, readers, true, dur, warmup);
    let commits = contend.commits;
    let delete_stat = stat_from(contend.deletes.clone(), measure_secs);
    eprintln!(
        "[concurrent] writers: {} handle(s)/table, column add every {} | {:.1} commits/s | {} failed appends",
        n_handles(),
        add_column_every(),
        commits as f64 / measure_secs,
        contend.failed_appends,
    );
    if n_mutators() > 0 {
        eprintln!(
            "[concurrent] mutators: {} deletes | p50 {} | p99 {} | writers {:.1} commits/s",
            delete_stat.n,
            fmt_time(delete_stat.p50.as_nanos() as f64),
            fmt_time(delete_stat.p99.as_nanos() as f64),
            commits as f64 / measure_secs,
        );
    }

    for (t, (f_n, v_n)) in contend.per_table_n.iter().enumerate() {
        eprintln!(
            "[concurrent] contention table {t}: {:.0} fts q/s, {:.0} vec q/s",
            *f_n as f64 / measure_secs,
            *v_n as f64 / measure_secs,
        );
    }

    let label = if tenants == 1 {
        "single table".to_string()
    } else {
        format!("{tenants} tables agg")
    };

    // Emit one row per modality (FTS, vector) per condition (baseline, contention).
    #[allow(clippy::type_complexity)]
    let modalities: &[(&str, fn(&PhaseResult) -> &PhaseStat)] =
        &[("fts", |r| &r.fts), ("vec", |r| &r.vec)];

    for (modality, stat_fn) in modalities {
        let contend_stat = stat_fn(&contend);

        if let Some(ref b) = base {
            let base_stat = stat_fn(b);
            let base_p50 = base_stat.p50.as_nanos() as f64;
            let base_p95 = base_stat.p95.as_nanos() as f64;
            let base_p99 = base_stat.p99.as_nanos() as f64;
            rows.push(vec![
                text(format!("{label} / {modality}")),
                text("baseline".to_string()),
                metric(base_p50, fmt_time(base_p50), Better::Lower),
                metric(base_p95, fmt_time(base_p95), Better::Lower),
                metric(base_p99, fmt_time(base_p99), Better::Lower),
                metric(
                    base_stat.qps,
                    format!("{:.0} q/s", base_stat.qps),
                    Better::Higher,
                ),
                text(format!("{}", base_stat.n)),
            ]);
        }

        let p99_delta_pct = base.as_ref().map(|b| {
            let base_stat = stat_fn(b);
            if base_stat.p99 > Duration::ZERO {
                100.0 * (contend_stat.p99.as_secs_f64() - base_stat.p99.as_secs_f64())
                    / base_stat.p99.as_secs_f64()
            } else {
                0.0
            }
        });
        let qps_delta_pct = base.as_ref().map(|b| {
            let base_stat = stat_fn(b);
            if base_stat.qps > 0.0 {
                100.0 * (contend_stat.qps - base_stat.qps) / base_stat.qps
            } else {
                0.0
            }
        });

        let cp50 = contend_stat.p50.as_nanos() as f64;
        let cp95 = contend_stat.p95.as_nanos() as f64;
        let cp99 = contend_stat.p99.as_nanos() as f64;
        let n_note = match p99_delta_pct {
            Some(d) => format!("{} / {} commits (p99 {:+.1}%)", contend_stat.n, commits, d),
            None => format!("{} / {} commits", contend_stat.n, commits),
        };
        let qps_label = match qps_delta_pct {
            Some(d) => format!("{:.0} q/s ({:+.1}%)", contend_stat.qps, d),
            None => format!("{:.0} q/s", contend_stat.qps),
        };
        rows.push(vec![
            text(format!("{label} / {modality}")),
            text(format!("{readers}r+{}w+{}m", n_writers(), n_mutators())),
            metric(cp50, fmt_time(cp50), Better::Lower),
            metric(cp95, fmt_time(cp95), Better::Lower),
            metric(cp99, fmt_time(cp99), Better::Lower),
            metric(contend_stat.qps, qps_label, Better::Higher),
            text(n_note),
        ]);

        eprintln!(
            "[concurrent] {label} / {modality}: baseline {:.0} q/s | contention {:.0} q/s | p99 {} | writers {:.1} commits/s",
            base.as_ref().map(|b| stat_fn(b).qps).unwrap_or(0.0),
            contend_stat.qps,
            match p99_delta_pct {
                Some(d) => format!("{:+.1}%", d),
                None => "—".into(),
            },
            commits as f64 / measure_secs,
        );
    }

    // OS thread inventory — the consolidation headline.
    let mut thread_rows: Vec<Vec<Cell>> = vec![vec![
        text("idle after build".to_string()),
        metric(
            idle_threads as f64,
            format!("{idle_threads}"),
            Better::Lower,
        ),
    ]];
    if let Some(ref b) = base {
        thread_rows.push(vec![
            text("baseline peak".to_string()),
            metric(
                b.peak_threads as f64,
                format!("{}", b.peak_threads),
                Better::Lower,
            ),
        ]);
    }
    thread_rows.push(vec![
        text("contention peak".to_string()),
        metric(
            contend.peak_threads as f64,
            format!("{}", contend.peak_threads),
            Better::Lower,
        ),
    ]);
    eprintln!(
        "[concurrent] OS threads: idle {idle_threads} | baseline peak {} | contention peak {}",
        base.as_ref().map(|b| b.peak_threads).unwrap_or(0),
        contend.peak_threads,
    );

    report.emit(&Section {
        anchor: "bench/concurrent/contention".into(),
        title: format!(
            "Concurrent ingest+query — {tenants} table(s), {docs} docs each, {readers} fts+vec readers/table, {:.0}s window",
            dur.as_secs_f64()
        ),
        note: format!(
            "Duration-based ({:.0}s total, {:.0}s warmup discarded). All tables open and \
             loaded simultaneously with default pool construction; latencies aggregate across tables. \
             Each table gets {readers} FTS (bm25_search) + {readers} vector (vector_search dim={VEC_DIM}) \
             reader tasks in tight loops; each writer commits {WRITER_BATCH}-row batches continuously. \
             Runs on multi_thread tokio runtime (bridge_sync_to_async → block_in_place). \
             QPS delta and p99 delta measure contention overhead vs baseline; the OS-thread table \
             tracks per-table pool/runtime growth. \
             INFINO_BENCH_CONCURRENT_DOCS/READERS/TENANTS/DURATION/WARMUP to adjust. Δ vs previous run.",
            dur.as_secs_f64(),
            warmup.as_secs_f64(),
        ),
        blocks: vec![
            Block {
                subtitle: String::new(),
                headers: vec![
                    "Table".into(),
                    "Condition".into(),
                    "p50".into(),
                    "p95".into(),
                    "p99".into(),
                    "q/s".into(),
                    "n / commits".into(),
                ],
                rows,
            },
            Block {
                subtitle: "Writers and mutators".into(),
                headers: vec![
                    "Handles".into(),
                    "Column add every".into(),
                    "Failed appends".into(),
                    "Mutators".into(),
                    "p50".into(),
                    "p99".into(),
                    "deletes".into(),
                    "writer commits/s".into(),
                ],
                rows: vec![vec![
                    text(format!("{}", n_handles())),
                    text(format!("{}", add_column_every())),
                    metric(
                        contend.failed_appends as f64,
                        format!("{}", contend.failed_appends),
                        Better::Lower,
                    ),
                    text(format!("{}", n_mutators())),
                    metric(
                        delete_stat.p50.as_nanos() as f64,
                        fmt_time(delete_stat.p50.as_nanos() as f64),
                        Better::Lower,
                    ),
                    metric(
                        delete_stat.p99.as_nanos() as f64,
                        fmt_time(delete_stat.p99.as_nanos() as f64),
                        Better::Lower,
                    ),
                    text(format!("{}", delete_stat.n)),
                    metric(
                        commits as f64 / measure_secs,
                        format!("{:.1}", commits as f64 / measure_secs),
                        Better::Higher,
                    ),
                ]],
            },
            Block {
                subtitle: "OS threads".into(),
                headers: vec!["Phase".into(), "peak".into()],
                rows: thread_rows,
            },
        ],
    });
    report.save();
}
