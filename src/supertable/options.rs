// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! `SupertableOptions` — the immutable per-handle configuration.
//!
//! ## What the options are, and are not
//!
//! The options carry what a caller must supply to open a table (its id
//! column and partition strategy — the identity the manifest list's hash
//! verifies), the runtime knobs (pools, caches, consistency, thresholds),
//! and the *creation seed*: the schema and index configs the table is
//! created with. Once a table exists, the manifest list is the authority
//! for its schema and index config: `ManifestSnapshot::table_schema` and
//! the accessors beside it are what every read and write path consults.
//! The seed is read to create the table, and to open a list written before
//! the list carried a schema.
//!
//! ## Shape
//!
//! `SupertableOptions` is the supertable layer's analogue of
//! `superfile::builder::BuilderOptions`, with one structural
//! difference: **the supertable's schema includes vector columns as
//! `FixedSizeList<Float32, dim>` fields**. Callers append a single
//! `RecordBatch` carrying both scalar columns and vector columns;
//! [`utils::vector_split::split_vectors`] pulls the vector columns out at
//! commit time and forwards `(scalar_only_batch, &[&[f32]])` to the
//! underlying `SuperfileBuilder` (whose schema must NOT include
//! vector columns — vectors live only in the embedded vector blob,
//! never in Parquet).
//!
//! ## Validation
//!
//! `SupertableOptions::new` validates everything statically derivable
//! from the schema + config:
//!
//! - `id_column` exists in schema and is `UInt64`.
//! - Each FTS column exists in schema and is `LargeUtf8`.
//! - Each vector column exists in schema as
//!   `FixedSizeList<Float32, dim>` with `list_size == dim`.
//! - `dim` is in [16, 4096] (mirrors the superfile vector range).
//! - No `\x1F` or `inf.` reserved-name characters.
//! - Logical names unique across `fts_columns` and `vector_columns`.
//! - FTS columns require a tokenizer (and vice versa: a tokenizer
//!   without FTS columns is rejected as inconsistent input — caller
//!   bug).
//!
//! Per-row validation (vectors are non-null, schema matches) lives
//! in [`utils::vector_split`](super::utils::vector_split) since it's a runtime
//! check against each input batch.
//!
//! [`utils::vector_split::split_vectors`]: super::utils::vector_split::split_vectors

use std::{
    collections::{HashMap, HashSet},
    fmt,
    path::PathBuf,
    str::FromStr,
    sync::{Arc, Mutex, OnceLock, PoisonError},
    time::Duration,
};

use arrow_schema::{DataType, Schema};
use parquet::basic::Compression;
use rayon::{ThreadPool, ThreadPoolBuilder};
use tokio::sync::{Mutex as TokioMutex, OnceCell};

use super::{
    error::BuildError,
    query::column_cache::{DecodedColumnCache, process_decoded_column_cache},
    reader_cache::{
        ColdFetchMode, DiskCacheConfig, DiskCacheStore, InMemoryReaderCache, LruPolicy,
        SuperfileReaderCache,
    },
};
use crate::{
    config::{
        Config, CrcVerification, DrainConsolidate, SqlLayoutSettings, StorageBackend,
        StorageColdFetchMode, ThreadCount, scratch_root,
    },
    memory::{ConnectionMemoryBudget, SqlSpill},
    runtime_metrics::rss::total_memory_bytes,
    storage::{
        AzureStorageProvider, GcsStorageProvider, LocalFsStorageProvider, S3StorageProvider,
        StorageProvider,
    },
    superfile::{
        OpenOptions,
        builder::{BuilderOptions, FLAGS_COLUMN, FtsConfig, VectorConfig},
        fts::list_terms::{is_string_list, list_index_refusal},
        vector::layout::VectorLayout,
    },
    supertable::{
        companion::CompanionSpec,
        manifest::{
            SuperfileUri, UserCentroidCache,
            disk_cache::MetadataDiskCache,
            list::PartitionStrategy,
            term_index::{BuildPolicy, HEAD_DEPTH, HEAD_DEPTH_MAX},
        },
        schema::{FieldId, TableSchema},
        slow_vector_state::{CentroidSection, ResidentVectorIndex},
        wal::pipeline::DEFAULT_MAX_SEALED_RETRIES,
    },
};
#[cfg(test)]
use crate::{
    runtime_bridge::bridge_sync_to_async_send,
    superfile::{
        SuperfileReader,
        fts::{analysis::Analyzer, json_path::POSITIONS_REVISION},
    },
    supertable::manifest::SuperfileEntry,
};

/// Sorted reverse index for one gapped user superfile (#556): `ids` ascending
/// and deduped (ties broken by local so a repeated id keeps its SMALLEST local
/// — first-wins in Parquet row order, matching the pre-cache full scan), with
/// `locals[i]` the local Parquet row for `ids[i]`. Parallel arrays rather than
/// a hashmap so resident cost is ~20 B/row (≈half a hash) and the build is a
/// sort (bandwidth-bound). Any budget reservation rides along and releases on
/// drop when the entry is evicted.
pub(crate) struct GappedPlacementIndex {
    ids: Vec<i128>,
    locals: Vec<u32>,
}

impl GappedPlacementIndex {
    pub(crate) fn new(ids: Vec<i128>, locals: Vec<u32>) -> Self {
        Self { ids, locals }
    }

    /// The local row for `id` via binary search, or `None` if this superfile
    /// doesn't hold it.
    pub(crate) fn local_for(&self, id: i128) -> Option<u32> {
        self.ids.binary_search(&id).ok().map(|i| self.locals[i])
    }
}

/// Per-uri single-flight cell: coalesces concurrent cold builds for one
/// superfile (the second caller awaits the first's build). Errors are not
/// cached — a failed build leaves the cell empty for the next caller to retry.
pub(crate) type GappedPlacementCell = Arc<OnceCell<Arc<GappedPlacementIndex>>>;

/// Read-time reverse-lookup cache backing scalar projection over gapped user
/// superfiles (#556). One immutable sorted index per (immutable) superfile uri.
/// Pruned MONOTONICALLY to the live read set: only a manifest generation at
/// least as new as the last prune may evict, so an older concurrent snapshot
/// (MVCC) never drops maps a newer one just built — which would thrash rebuilds
/// under load. The interim of a write-time on-disk index.
#[derive(Default)]
pub(crate) struct GappedIdPlacementCache {
    pub(crate) entries: HashMap<SuperfileUri, GappedPlacementCell>,
    pub(crate) pruned_through: u64,
}

/// Vector column dim must be in this inclusive range. Mirrors
/// `superfile::error::BuildError::VectorDimOutOfRange`.
/// The fewest rows a `sql_layout` row group may hold: fewer, and a row
/// group's footer metadata outweighs its data.
const SQL_LAYOUT_MIN_ROW_GROUP_ROWS: usize = 1_024;

/// The most rows a `sql_layout` row group may hold: a writer holds a row
/// group's rows, and sizes each bloom filter, by it.
const SQL_LAYOUT_MAX_ROW_GROUP_ROWS: usize = 1 << 22;

const VECTOR_DIM_MIN: usize = 16;
const VECTOR_DIM_MAX: usize = 4096;

/// Reserved separator inside FTS dictionary keys (`<col>\x1F<term>`); user
/// column names must not contain it. Mirrors superfile's
/// `check_user_column_name`.
const RESERVED_SEPARATOR: char = '\x1F';

/// Reserved KV-metadata prefix; user column names must not start
/// with it. Mirrors superfile's `check_user_column_name`.
const RESERVED_PREFIX: &str = "inf.";

/// Logical cores the default writer pool leaves free on a host with more
/// than this many, so queries that arrive during an ingest still have CPU
/// to run on.
const WRITER_POOL_CORES_LEFT_FOR_QUERIES: usize = 2;

/// The codecs a `sql_layout` names, as its errors list them.
const SQL_LAYOUT_CODECS: &str =
    "uncompressed, snappy, gzip(level), brotli(level), lz4, lz4_raw, zstd(level)";

/// Default writer-pool size: every logical core on a host of up to
/// [`WRITER_POOL_CORES_LEFT_FOR_QUERIES`] cores, otherwise all but that
/// many. Ingest is the long-running CPU job on a host, so it takes the
/// machine and leaves a fixed slice, not a fraction, for concurrent
/// queries; ETL-shaped overrides via [`SupertableOptions::with_writer_pool`].
fn default_writer_thread_count() -> usize {
    writer_threads_for(num_cpus::get().max(1))
}

/// The default writer-pool size on a host of `cores` logical cores.
fn writer_threads_for(cores: usize) -> usize {
    if cores <= WRITER_POOL_CORES_LEFT_FOR_QUERIES {
        cores
    } else {
        cores - WRITER_POOL_CORES_LEFT_FOR_QUERIES
    }
}

/// Default reader-pool size: every logical core. Reader fan-out
/// across non-pruned superfiles saturates this pool.
fn default_reader_thread_count() -> usize {
    num_cpus::get().max(1)
}

/// Process-wide reader pool, shared by every supertable that doesn't
/// inject its own (via [`SupertableOptions::with_reader_pool`] or a
/// `Fixed` count in [`Config`]) — M open tables cost N reader threads,
/// not M×N.
static SHARED_READER_POOL: OnceLock<Arc<ThreadPool>> = OnceLock::new();

/// Process-wide writer pool; same sharing contract at
/// [`default_writer_thread_count`] threads.
static SHARED_WRITER_POOL: OnceLock<Arc<ThreadPool>> = OnceLock::new();

fn shared_reader_pool() -> Arc<ThreadPool> {
    Arc::clone(SHARED_READER_POOL.get_or_init(|| {
        Arc::new(
            ThreadPoolBuilder::new()
                .num_threads(default_reader_thread_count())
                .thread_name(|i| format!("supertable-reader-{i}"))
                .build()
                .expect("invariant: rayon pool build only fails on thread-spawn failure"),
        )
    }))
}

fn shared_writer_pool() -> Arc<ThreadPool> {
    Arc::clone(SHARED_WRITER_POOL.get_or_init(|| {
        Arc::new(
            ThreadPoolBuilder::new()
                .num_threads(default_writer_thread_count())
                .thread_name(|i| format!("supertable-writer-{i}"))
                .build()
                .expect("invariant: rayon pool build only fails on thread-spawn failure"),
        )
    }))
}

/// Pools for a `Fixed` thread count in [`Config`], one per (role, size),
/// shared by every table configured with that size: a hundred tables under
/// `writer_threads: 8` share one eight-thread pool rather than spawning
/// eight hundred threads.
static FIXED_POOLS: OnceLock<Mutex<HashMap<(&'static str, usize), Arc<ThreadPool>>>> =
    OnceLock::new();

fn fixed_pool(role: &'static str, threads: usize) -> Result<Arc<ThreadPool>, BuildError> {
    let threads = threads.max(1);
    let mut pools = FIXED_POOLS
        .get_or_init(Default::default)
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    if let Some(pool) = pools.get(&(role, threads)) {
        return Ok(Arc::clone(pool));
    }
    let pool = Arc::new(
        ThreadPoolBuilder::new()
            .num_threads(threads)
            .thread_name(move |i| format!("supertable-{role}-{i}"))
            .build()
            .map_err(|e| BuildError::ThreadPoolCreation(e.to_string()))?,
    );
    pools.insert((role, threads), Arc::clone(&pool));
    Ok(pool)
}

/// Default name of the supertable-injected primary-key column.
/// Tracks `Config::supertable::id_column`'s default; kept as a
/// free function so the validation in
/// [`SupertableOptions::new`] doesn't need a `Config` snapshot.
pub(crate) fn default_id_column() -> String {
    "_id".to_string()
}

/// Default bounded-staleness window for read consistency — how long
/// a hot query may reuse a manifest pointer before re-checking.
const DEFAULT_READ_STALENESS_SECS: u64 = 1;
/// Default soft cap on superfiles per manifest part; exceeding it
/// triggers a part split on commit.
const DEFAULT_TARGET_SUPERFILES_PER_PART: u64 = 10_000;
/// Default soft cap on a manifest part's compressed size (10 MiB).
const DEFAULT_PART_SIZE_THRESHOLD_BYTES: u64 = 10 * (1 << 20);
/// Default: always eager-load every manifest part at open. Open pays the
/// full (parallel) part fetch up front so search never issues a serial
/// manifest GET wave before its data fetches; snapshot refreshes inherit
/// loaded parts and fetch only the missing ones as part of the query that
/// triggered them. Lazy load stays available as an explicit opt-in
/// (`with_eager_load_threshold(0)`).
const DEFAULT_EAGER_LOAD_THRESHOLD_PARTS: u32 = u32::MAX;
/// Default for [`SupertableOptions::bound_ordered_open_window`]. Two hundred
/// and fifty-six covers any compacted table up to a billion rows or so
/// outright, so the ceiling order changes nothing there; pruning by the
/// running floor begins where tables have more superfiles than that. A
/// query a term index's merge cannot prune opens every superfile, and a
/// window this wide opens a thousand in four rounds of requests rather than
/// seventeen; what each open fetches is a few hundred kilobytes at most once
/// a superfile's arrays are cached, and a few megabytes on first touch.
const DEFAULT_BOUND_ORDERED_OPEN_WINDOW: usize = 256;
/// Superfiles a query works on at once where the host's memory cannot be
/// read (see [`default_superfiles_in_flight`]). A query over this many
/// superfiles or fewer runs as it would with no limit. Past it, a
/// superfile's setup (a few small, round-trip-bound reads and the buffers
/// they fill) waits for a slot, so a table of thousands of superfiles
/// neither sends thousands of requests together, which an object store
/// slows until they time out, nor holds thousands of opens' buffers at once.
pub(crate) const DEFAULT_SUPERFILES_IN_FLIGHT: usize = 256;
/// Most superfiles a query works on at once by default, however much memory
/// the host has. On a 1T-row table of 26,579 hourly superfiles, a filtered
/// match over one year (1,565 superfiles) took 40 s at this limit and 60 s
/// at 256; 2048 and 4096 were no faster.
const MAX_SUPERFILES_IN_FLIGHT: usize = 1024;
/// Fewest superfiles a query works on at once by default, however little
/// memory the host has: below this a table of thousands of superfiles pays
/// a round trip per handful of them.
const MIN_SUPERFILES_IN_FLIGHT: usize = 16;
/// Memory one superfile in flight is budgeted, for sizing the default:
/// its open (footer, page index, FTS reader) plus what its kernel and its
/// hit rows' column reads hold. Measured on a 100B-row pageviews table of
/// 3,220 superfiles: about 25 MB for an unranked match with three columns,
/// about 80 MB for a two-term ranked OR.
const BYTES_PER_SUPERFILE_IN_FLIGHT: u64 = 64 * 1024 * 1024;
/// Share of the host's memory (the cgroup's ceiling where there is one) one
/// query's superfiles in flight may take by default: one in this many.
const IN_FLIGHT_MEMORY_SHARE: u64 = 4;

/// The default for [`SupertableOptions::block_scoring_min_rows`]. Scoring by
/// block reads a file's length array in two rounds after its postings, where
/// the whole array (one byte a row) otherwise comes in the postings' own
/// round: below a megabyte that whole read costs less than the round trips it
/// would save, and a file that falls back from block scoring pays a round more
/// than reading it beside the postings.
pub(crate) const DEFAULT_BLOCK_SCORING_MIN_ROWS: u64 = 1 << 20;

/// The default for [`SupertableOptions::superfiles_in_flight`]: as many
/// superfiles as a quarter of the host's memory holds at
/// [`BYTES_PER_SUPERFILE_IN_FLIGHT`] each, between
/// [`MIN_SUPERFILES_IN_FLIGHT`] and [`MAX_SUPERFILES_IN_FLIGHT`];
/// [`DEFAULT_SUPERFILES_IN_FLIGHT`] where memory cannot be read. Measured
/// once per process.
pub(crate) fn default_superfiles_in_flight() -> usize {
    static IN_FLIGHT: OnceLock<usize> = OnceLock::new();
    *IN_FLIGHT.get_or_init(|| {
        total_memory_bytes().map_or(DEFAULT_SUPERFILES_IN_FLIGHT, superfiles_in_flight_for)
    })
}

/// [`default_superfiles_in_flight`] for a host of `total_bytes`.
fn superfiles_in_flight_for(total_bytes: u64) -> usize {
    let fits = total_bytes / IN_FLIGHT_MEMORY_SHARE / BYTES_PER_SUPERFILE_IN_FLIGHT;
    usize::try_from(fits)
        .unwrap_or(usize::MAX)
        .clamp(MIN_SUPERFILES_IN_FLIGHT, MAX_SUPERFILES_IN_FLIGHT)
}
/// Subdirectory under the disk-cache root that holds the
/// content-addressed manifest-part byte cache. Kept separate from the
/// superfile cache files so the two budgets and eviction sets don't
/// interfere.
const MANIFEST_CACHE_SUBDIR: &str = "manifest-parts";
/// Default optimistic-commit retry budget under contention.
const DEFAULT_MAX_COMMIT_RETRIES: u32 = 10;
/// Default for [`SupertableOptions::idempotency_token_ttl`]: seven days.
const DEFAULT_IDEMPOTENCY_TOKEN_TTL: Duration = Duration::from_secs(7 * 24 * 60 * 60);
/// Default writer auto-flush threshold (1 GiB, in MiB units).
const DEFAULT_COMMIT_THRESHOLD_SIZE_MB: u64 = 1024;
/// Default target buffered bytes per commit shard (in MiB units).
const DEFAULT_SUPERFILE_BUFFER_SPLIT_MB: u64 = 64;
/// Default object size (100 MiB) above which uploads route through
/// multipart.
const DEFAULT_PUT_MULTIPART_THRESHOLD_BYTES: u64 = 100 * (1 << 20);
/// Read-path freshness policy — how an open handle picks up superfiles
/// committed (by this or another process) after it opened.
///
/// Modeled on the same knob every object-store-native engine exposes
/// (turbopuffer's per-query consistency level is the best-known
/// example): the *engine* re-checks the manifest pointer for the
/// caller; the application never refreshes by hand.
/// A same-process writer's commit is always visible immediately
/// (read-your-writes) regardless of this setting — the policy only
/// governs picking up *other* processes' commits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Consistency {
    /// Re-check the manifest pointer on every query (turbopuffer's
    /// default). One cheap pointer read per query; strongest freshness.
    Strong,
    /// Re-check the pointer at most once per interval, serving the
    /// pinned snapshot in between. Trades a bounded staleness window
    /// for not paying the pointer read on every (sub-millisecond) hot
    /// query — the speed-per-dollar default.
    BoundedStaleness(Duration),
    /// Snapshot fixed at open. Only same-process commits advance it;
    /// other processes' new data requires a fresh `open`. For pure
    /// read replicas / time-bounded scans that never want surprise
    /// pointer reads.
    ///
    /// This governs the *read* path. Calling `gc` (directly or through
    /// `optimize`) still re-reads the pointer and advances the handle,
    /// because a sweep decides what to delete from the committed
    /// manifest and would otherwise delete superfiles another process
    /// committed after this handle opened. Readers already pinned keep
    /// their snapshot; the next one taken sees the advance.
    ///
    /// Do not hold a `Snapshot` handle open longer than the GC safety
    /// gap (default 24 hours). GC removes old manifests once they age
    /// past that threshold; a handle whose pinned manifest has been
    /// collected will fail on the next query.
    Snapshot,
}

impl Default for Consistency {
    fn default() -> Self {
        // Bounded staleness with a 1s window: the conditional pointer
        // read (~10ms on S3) is negligible against a cold query but
        // dominates a hot one, so amortize it rather than pay it per
        // hot query. Strong/Snapshot are opt-in via
        // `with_read_consistency`.
        Consistency::BoundedStaleness(Duration::from_secs(DEFAULT_READ_STALENESS_SECS))
    }
}

/// What a connection keeps between queries, beside the tables it has open.
///
/// A table opened without a disk cache keeps, between queries, the readers of
/// the files it read and what reads loaded into them, the postings and term
/// index entries it fetched, and the statistics and values it decoded, so a
/// query asked again reads less than it did the first time. Each is bounded
/// and charged to the connection's memory budget.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum KeepBetweenQueries {
    /// Keep everything a query read that may serve a later one, within
    /// bounds: the default.
    #[default]
    All,
    /// Keep only what describes the table and its files: the manifest, each
    /// file's footer and page index, the term index's root and level heads,
    /// each full-text dictionary's block index, and the directories of a
    /// file's id and range indexes. Nothing a query read from a file's data,
    /// or worked out from it, outlives the query: postings, term dictionaries'
    /// blocks, doc-id maps, norms, decoded rows, statistics worked out from
    /// deleted rows, term index tiers and per-term lookups, and the scores
    /// worked out from them. The manifest's own statistics are metadata and
    /// stay. A query asked again then reads
    /// the same data as it did the first time, and a query's cost does not
    /// depend on the queries before it. Within one query, what it reads is
    /// still read once and shared.
    Metadata,
}

/// All knobs needed to construct a supertable.
///
/// Holds both the immutable per-supertable configuration (schema,
/// FTS / vector columns, tokenizer) and the runtime resources the
/// writer / reader paths use (thread pools, superfile store,
/// commit-flush threshold). Held by `SupertableInner` as
/// `Arc<SupertableOptions>` so readers, the writer, and rayon
/// shard workers all see the same instances without copying.
pub struct SupertableOptions {
    /// User-declared Arrow schema. Contains every
    /// `fts_columns[i].column` (LargeUtf8) and every
    /// `vector_columns[i].column` (FixedSizeList<Float32, dim>).
    /// Must NOT contain a field named [`Self::id_column`] — the
    /// supertable injects that column at append time.
    pub schema: Arc<Schema>,
    /// Stable identity of every user column (see [`crate::supertable::schema`]).
    /// Derived from `schema` at construction; the ids ride on the stored
    /// Parquet schema, never on `schema` itself.
    pub(crate) table_schema: Arc<TableSchema>,
    /// Name of the system-managed primary-key column the
    /// supertable injects on every `append()`. Defaults to
    /// `"_id"`; override via [`Self::with_id_column`] or by
    /// applying a [`Config`] whose `supertable.id_column`
    /// differs. The column type is fixed at `UInt64`.
    pub id_column: String,
    /// FTS columns. May be empty.
    pub fts_columns: Vec<FtsConfig>,
    /// Vector columns. Each must appear in `schema` as
    /// `FixedSizeList<Float32, dim>` with matching `list_size`.
    /// May be empty.
    pub vector_columns: Vec<VectorConfig>,
    /// Pool used by reader fan-out (skip + per-superfile fan-out +
    /// top-k merge). Default: every logical core.
    pub reader_pool: Arc<ThreadPool>,
    /// Pool used by writer commit-time rayon-shard. Default: every
    /// logical core on a host of up to two, otherwise all but two (see
    /// `default_writer_thread_count`).
    pub writer_pool: Arc<ThreadPool>,
    /// Where superfile bytes live. Shared across reader threads
    /// and the writer. Default: `InMemoryReaderCache`.
    pub store: Arc<dyn SuperfileReaderCache>,
    /// Object-storage backend. When `Some`, writer commits
    /// persist superfiles + manifest to storage via
    /// [`commit_manifest`](crate::supertable::manifest::commit::commit_manifest);
    /// when `None`, the supertable is in-memory-only.
    ///
    /// Reads go through `store` (the in-memory
    /// `SuperfileReaderCache`) unless a `disk_cache` is attached,
    /// in which case the reader path routes through the cache.
    pub storage: Option<Arc<dyn StorageProvider>>,
    /// Disk cache for storage-backed superfile reads.
    /// When attached together with `storage`, the supertable's
    /// reader path routes superfile-bytes lookups through this
    /// cache instead of relying solely on the in-memory `store`
    /// — the load-bearing change that lets a cross-process
    /// `Supertable::open` answer queries on a 100GB index
    /// without pulling every superfile into RAM.
    ///
    /// Construction stays user-managed (`Arc<DiskCacheStore>`)
    /// so callers retain full control over cache root, budget,
    /// eviction policy, and (currently) the `pinned_fn` shape.
    /// Auto-wiring the `pinned_fn` to the supertable's current
    /// manifest is deferred — eviction during use is safe
    /// today (an `Arc<SuperfileReader>` keeps the `Arc<Mmap>`
    /// alive after the on-disk file is unlinked, so in-flight
    /// queries finish correctly), so pinning is purely a
    /// reclaim-and-refetch perf optimization that lands on
    /// measured need.
    ///
    /// Independent of `storage`: attaching a cache without
    /// storage is a configuration error caught at
    /// [`Supertable::create`] / [`Supertable::open`] time.
    pub disk_cache: Option<Arc<DiskCacheStore>>,
    /// On-disk cache for compressed manifest-part bytes. When set,
    /// [`ManifestPartLoader`](crate::supertable::manifest::ManifestPartLoader)
    /// reads a part's bytes from local disk on a hit instead of
    /// round-tripping to object storage. Parts are content-addressed,
    /// so cached files are never stale and the cache survives process
    /// restarts. It keeps to a byte limit of its own, and what it holds
    /// is charged to the budget of `disk_cache` (which caches superfile
    /// content) when it is opened beside one. `None` disables it.
    pub metadata_disk_cache: Option<Arc<MetadataDiskCache>>,
    /// Where the table's SQL spills, shared with the connection that opened
    /// it. `None` leaves DataFusion's default, the OS temp directory.
    pub(crate) sql_spill: Option<Arc<SqlSpill>>,
    /// Superfiles a ranked query opens concurrently when it orders them by
    /// score ceiling. Below this many candidates every superfile opens at
    /// once, exactly as the unordered fan-out does, so ordering costs no
    /// parallelism; above it, the first results raise the shared floor and
    /// a later superfile whose ceiling is below it is never opened. This is
    /// I/O concurrency, deliberately independent of the reader pool's CPU
    /// width: a one-thread pool must not serialize fifteen superfile opens.
    /// A search opens no more than [`Self::superfiles_in_flight`] at once,
    /// whatever this is set to.
    pub bound_ordered_open_window: usize,
    /// Whether the term index keeps the documents a ranked query chooses
    /// its superfiles by, read ahead of any superfile open so a multi-term
    /// query opens the superfiles that hold its top k rather than every one
    /// its terms appear in. These were once per-term *tiers*, capped at this
    /// many entries; the index now keeps level heads, one per term and
    /// layer, and only zero is read: `Some(0)` keeps no heads, and the
    /// ranked path opens by score ceiling alone. Any other value, or
    /// `None`, keeps them.
    pub term_tier_entries_per_term: Option<u64>,
    /// Documents each superfile keeps per term in its head (see
    /// `term_tier_entries_per_term`), clamped to `1..=4096`. `None` is the
    /// engine's depth, chosen so that a superfile's tail — the first
    /// document its head leaves out — sits well below its best, which is
    /// what lets a query rule the superfile out without opening it. To
    /// keep no heads, set `term_tier_entries_per_term` to zero.
    pub term_head_depth: Option<usize>,
    /// Whether a ranked query merges its terms' tiers only when that is
    /// measured to pay on this table: a running cost per tier entry
    /// against the opens the merge could save, and per class of query the
    /// wall of the search with the merge against without it, the cheaper
    /// taken and the other tried one query in sixteen. The level heads
    /// price each round after their first the same way. Off, the merge
    /// runs for every query the tiers can serve and the heads read every
    /// round their bounds call for, up to their entry budget (what a test
    /// of either wants).
    pub tier_merge_gate: bool,
    /// Whether the table keeps a term index (see `manifest::term_index`):
    /// per `(column, term)`, the superfiles that hold it, its score ceiling
    /// in each and where its postings sit, with the tiers above. On, the
    /// default, every commit publishes its superfiles' terms into it and
    /// `optimize` rebuilds it over the whole table. Off, nothing is
    /// published or rebuilt, the table carries no index objects beside its
    /// superfiles, and a query probes every superfile: a table on storage
    /// keeps no per-superfile term filter (the index replaced it), so with
    /// the index off nothing prunes a superfile before it is opened. Worth
    /// turning off only where the index cannot pay for itself: a table of
    /// one superfile, where there is nothing to route between, saves its
    /// bytes.
    pub term_index: bool,
    /// Superfiles one scan or search of this table works on at once: a SQL
    /// scan's opens and index predicates, a search's per-superfile opens and
    /// kernels (a ranged search that splits a superfile counts each part),
    /// the opens that read a query's hits, and the delete-sidecar reads of
    /// every query and of compaction. Past this many the next superfile waits for one to
    /// finish. It keeps a table of thousands of superfiles from starting all
    /// their requests together; the data reads a SQL scan makes after that
    /// setup are not limited by it, and each scan in a join, like each
    /// concurrent query, has a cap of its own. A ranked search opens no more
    /// than this at once, whatever [`Self::bound_ordered_open_window`] says.
    /// Sized from the host's memory by default (see
    /// [`default_superfiles_in_flight`]), so the work in flight fits the host.
    pub superfiles_in_flight: usize,
    /// Best-effort memory budget for the disk cache's mmap
    /// working set, in bytes. When set together with
    /// `disk_cache`, the supertable triggers
    /// [`DiskCacheStore::sweep_for_budget`] after each
    /// commit (and on demand via the bench's memory-pressure
    /// loop): if the cache's mmap-resident size exceeds the
    /// budget, the oldest entries get `madvise(MADV_DONTNEED)`
    /// until the working set is back under the cap. Pages
    /// re-fault from the backing file on next access — the
    /// on-disk cache and the entry-set are unchanged.
    ///
    /// "Best-effort": not a hard cgroup limit. RSS stays
    /// within ±10% of budget under sustained query load on
    /// the laptop bench; strict enforcement requires a
    /// custom allocator on top.
    ///
    /// `None`-equivalent shape: don't call
    /// [`Self::with_memory_budget`]. The cache then runs the
    /// idle-threshold madvise sweep on its existing schedule
    /// but does NOT proactively bound the RSS.
    pub memory_budget_bytes: Option<u64>,
    /// Per-connection heap budget, shared (cloned `Arc`) by every supertable
    /// the owning connection opens. The query and ingest paths reserve against
    /// it before allocating; `measured()` by default, so it tracks usage but
    /// never refuses until a limit is set. Distinct from `memory_budget_bytes`:
    /// that bounds the mmap resident set, this bounds anonymous heap. See
    /// [`crate::memory`].
    pub(crate) connection_memory_budget: Arc<ConnectionMemoryBudget>,
    /// The SQL scan's decoded columns, kept across statements: the process's
    /// cache (`memory.decoded_column_cache_bytes`, or the size the embedder
    /// gave [`crate::set_decoded_column_cache_bytes`] first), shared by every
    /// table, or `None` when it keeps none.
    pub(crate) decoded_columns: Option<Arc<DecodedColumnCache>>,
    /// Single-slot cache for the slow-CAS centroid-section spill, shared by
    /// every manifest snapshot of this table handle and keyed by the
    /// section's content-addressed URI (a new drain generation replaces
    /// it). Serves the stripped-summary admit rescore from a local
    /// temp-file spill instead of per-cell object-store reads.
    pub(crate) centroid_section_cache: Arc<TokioMutex<Option<Arc<CentroidSection>>>>,
    /// Single-slot cache for the slow-CAS graph sections (the persisted
    /// `hnsw` data + centroid HNSW graphs), shared by every manifest
    /// snapshot of this handle and keyed by the section's content-addressed
    /// URI. Serves the resident graph walk without rebuilding at query time;
    /// a new drain generation publishes a new URI and replaces it.
    pub(crate) resident_index_cache: Arc<TokioMutex<Option<Arc<ResidentVectorIndex>>>>,
    /// Single-flight gate for [`resident_index_cache`] hydration. The graph
    /// bundle is multi-GiB, so a first-touch miss holds THIS gate (never the
    /// cache mutex) across the download: exactly one query fetches while
    /// concurrent misses park here and then find the cache already published.
    /// Warm queries never touch it — they resolve on the cache mutex's fast
    /// path — so the download never serializes steady-state serving.
    pub(crate) graph_hydration_lock: Arc<TokioMutex<()>>,
    /// Single-slot cache for the in-memory centroid-router HNSW (an HNSW over
    /// the resident fp32 fine centroids, used by `ivf_router = centroid_graph`
    /// to select clusters). The cached graph is stamped with the `(generation,
    /// column)` it was built for — the hidden manifest generation and the
    /// vector column its nodes index — and a query reuses it only while both
    /// match its own pinned manifest generation and queried column, otherwise
    /// it rebuilds and restamps. A drain/compaction advances the generation and
    /// renumbers the fine clusters, so the stamp alone invalidates a stale
    /// graph — no explicit clear, and a late-storing stale build is rejected by
    /// the next comparison. The column is part of the stamp because the slot is
    /// shared across a table's vector columns; a graph built for column A must
    /// never serve a query on column B (its nodes carry A's flat cluster ids).
    /// Populated eagerly by the drain/optimize path (when the router is
    /// enabled) and lazily by the query path as a fallback. `ArcSwapOption` so
    /// the steady-state hot path loads lock-free.
    pub(crate) centroid_router_cache:
        Arc<arc_swap::ArcSwapOption<crate::supertable::query::vector::StampedCentroidRouter>>,
    /// Single-flight gate for [`Self::centroid_router_cache`] builds. The HNSW
    /// build over every fine centroid is expensive at scale, so a miss holds
    /// this lock across the build while concurrent misses park and then find
    /// the published entry — exactly one build per `(generation, column)`.
    /// Steady-state queries never touch it: they resolve on the cache's
    /// lock-free fast path.
    pub(crate) centroid_router_build_lock: Arc<TokioMutex<()>>,
    /// Read-time reverse (`stable_id -> local`) lookup backing scalar
    /// projection over gapped user superfiles, so a hit resolves in O(k) after
    /// a one-time per-superfile build instead of the per-query O(corpus) `_id`
    /// scan. Contiguous entries resolve by arithmetic and are never cached (no
    /// RAM). The interim of a write-time on-disk index (#556).
    pub(crate) gapped_id_placement_cache: Arc<TokioMutex<GappedIdPlacementCache>>,
    /// User superfiles whose stable-id sidecar failed its checks, so cold
    /// `_id` reads go straight to the column without fetching or warning
    /// again. Superfiles are immutable, so a damaged sidecar stays damaged;
    /// this outlives any one reader, which the cache can evict or stream.
    pub(crate) damaged_id_sidecars: Arc<Mutex<HashSet<SuperfileUri>>>,
    /// Fewest rows a superfile must hold for a ranked search to score it by
    /// block ([`DEFAULT_BLOCK_SCORING_MIN_ROWS`]); a smaller file's length
    /// array is read whole beside its postings. Lowered by tests so a small
    /// fixture takes the block path.
    pub(crate) block_scoring_min_rows: u64,
    /// Rows per Parquet row group in the superfiles this table writes, in
    /// place of the builder's default, so a test reaches several row groups
    /// with a few thousand rows.
    #[cfg(test)]
    pub(crate) row_group_size: Option<usize>,
    /// How the Parquet body is written when the table has no full-text or
    /// vector index (`supertable.sql_layout`).
    pub(crate) sql_layout: SqlLayout,
    /// Split every cell of a bulk repack streamed (`stream_split_cell`),
    /// as one whose whole split the memory budget refuses is, so a test
    /// reaches that path with a few rows.
    #[cfg(test)]
    pub(crate) streams_cell_splits: Arc<std::sync::atomic::AtomicBool>,
    /// Most spill files a streamed split may hold open, in place of the
    /// default, so a test reaches the refusal with a two-child split. `0`
    /// keeps the default.
    #[cfg(test)]
    pub(crate) streamed_split_max_open_files: Arc<std::sync::atomic::AtomicUsize>,
    /// While set, the superfiles this table writes hold no flag index, as an
    /// engine without one writes them, so a test can check what reads,
    /// merges, repairs and loads make of such files. Shared by every copy
    /// of the options, so a test can switch it mid-way.
    #[cfg(test)]
    pub(crate) writes_without_flag_index: Arc<std::sync::atomic::AtomicBool>,
    /// While set, the superfiles this table writes index its `json_path`
    /// columns as the analysis before positioned paths did, and record its
    /// revision, so a test can check what reads and repairs make of such
    /// files. Shared by every copy of the options, as the flag above.
    #[cfg(test)]
    pub(crate) writes_json_path_without_positions: Arc<std::sync::atomic::AtomicBool>,
    /// Single-slot cache for the user table's fp32 fine centroids, hydrated
    /// once per manifest generation from the FULL manifest parts on the
    /// first stripped-summary rescore (consumers open with routing parts,
    /// which carry no fp32). Keyed by `manifest_id`.
    pub(crate) user_centroid_cache: Arc<TokioMutex<Option<Arc<UserCentroidCache>>>>,
    /// When `true` (default), each commit pre-populates the
    /// attached `disk_cache` with the superfile bytes it just
    /// wrote (so the producer's own next query skips the
    /// cold-fetch round-trip). Set `false` for a write-only
    /// producer that drops the cache right after ingest: the
    /// pre-population is then pure wasted work (and, when the
    /// superfile set exceeds the cache budget, floods the log
    /// with "budget exceeded" warnings). No effect without
    /// `disk_cache` attached.
    pub prepopulate_cache_on_commit: bool,
    /// Partition strategy. Stamped into the manifest list
    /// on the first commit; immutable thereafter (changes
    /// require external compaction).
    ///
    /// When `None` at [`Supertable::create`] time, resolved
    /// to `Hash { column: id_column, n_buckets: 1 }` — a
    /// single-bucket strategy that's observationally
    /// equivalent to "no partitioning" (every superfile lands
    /// in the one bucket → one `ManifestPart` per commit).
    /// Callers wanting real partitioning set this via
    /// [`Self::with_partition_strategy`].
    ///
    /// At [`Supertable::open`] time, this field is read from
    /// the persisted manifest list — config changes after
    /// creation have no effect.
    pub partition_strategy: Option<PartitionStrategy>,
    pub(crate) vector_layout: VectorLayout,
    /// Soft cap on superfiles per `ManifestPart`.
    /// When a partition's existing part reaches this count,
    /// the next commit's superfiles for that partition go into
    /// a fresh part instead of rewriting the existing one.
    /// Default `10_000`.
    pub target_superfiles_per_part: u64,
    /// Soft cap on a `ManifestPart`'s compressed Avro+zstd
    /// size in bytes. Triggers part-split alongside
    /// `target_superfiles_per_partition`. Default `10 * (1 << 20)`
    /// (10 MiB).
    pub part_size_threshold_bytes: u64,
    /// Number of user superfiles the hidden-index drain materializes per batch
    /// before publishing that batch's cell superfiles and freeing its working
    /// set. Bounds drain RAM to O(batch) instead of O(corpus) — the lever for
    /// draining at 10M/1B on a fixed-memory box. Each batch appends one
    /// superfile per touched cell; compaction collapses them later.
    ///
    /// A batch also closes at the rows a share of the process's free memory
    /// holds, so a few superfiles with many rows each are not loaded
    /// together. `-1` = no superfile count (batches bound by memory alone;
    /// one batch when no memory limit can be read). `0` = skip the drain
    /// entirely. Defaults to `vector.drain_batch_superfiles`
    /// from config (64 when unset); [`Self::with_drain_batch_superfiles`]
    /// overrides per table. A drain resumed from a checkpoint keeps the
    /// batches that checkpoint recorded; this setting shapes the next fresh
    /// drain.
    pub drain_batch_superfiles: i64,
    /// Most user rows one hidden-index drain takes on; `0` sets no fixed
    /// limit. A drain also takes no more rows than its scratch disk can
    /// spill. Defaults to `vector.drain_max_rows` from config;
    /// [`Self::with_drain_max_rows`] overrides per table. Like the batch
    /// size, it shapes the next fresh drain, not one resumed from its
    /// checkpoint.
    pub drain_max_rows: u64,
    /// Recall the drain calibration targets when it stamps this table's
    /// probe laws — the recall/latency lever. Width crosses at this
    /// value and the depth stages at a padded form of it, so lowering
    /// it narrows width, fine depth and the rerank budget together.
    /// [`SupertableOptions::apply_config`] copies `vector.target_recall`
    /// into this field; [`Self::with_target_recall`] overrides per table.
    pub target_recall: f64,
    /// Per-cell consolidation op for the hidden-index drain. Default
    /// [`DrainConsolidate::Kmeans`]. [`SupertableOptions::apply_config`] copies
    /// `vector.drain_consolidate`; [`Self::with_drain_consolidate`] overrides
    /// per table (identity tests use splice).
    pub drain_consolidate: DrainConsolidate,
    /// Eager-load threshold for manifest parts at
    /// [`Supertable::open`] time. When the manifest list
    /// references this many parts or fewer, open parallel-
    /// fetches all parts up front + populates the
    /// `ManifestSnapshot.parts` cache. Above the threshold, parts are
    /// left in empty `OnceCell`s — the first
    /// `ManifestSnapshot::part(id).await` lazy-loads on demand.
    ///
    /// Default `u32::MAX` — open always eager-loads every part (in
    /// parallel), so queries on a fresh handle pay zero serial manifest
    /// GETs; cold open takes proportionally longer on huge tables instead.
    /// Set to `0` to force lazy-load even for tiny manifests
    /// (useful for tests that want to verify the lazy path).
    ///
    /// **Eager mode** populates `ManifestSnapshot.superfile_list.superfiles`
    /// with the flat union of all loaded parts' superfiles.
    ///
    /// **Lazy mode** leaves that flat view holding only what this handle's
    /// own commits listed: reads load the parts they touch, and a path that
    /// needs every superfile reads every part without keeping it, or loads
    /// them all. Compaction, the adjacency refresh and reindex, which plan
    /// from the flat view, are refused under any value but the default.
    pub eager_load_threshold_parts: u32,
    /// Lost commit races in a row, with no other writer publishing in
    /// between, before `writer.commit()` surfaces
    /// [`CommitError::WriteContentionExhausted`](crate::supertable::CommitError::WriteContentionExhausted).
    /// Each retry refreshes the in-memory state from storage and
    /// rebuilds the commit on top, after a jittered exponential backoff
    /// (10 ms, doubling to about 640 ms). In an append's commit, a race lost
    /// to a writer that published since the last lost race is not counted,
    /// since the table made progress. Up to this many races lost to a
    /// manifest list already at the id (a writer still publishing, or one
    /// that crashed) are not counted between two publishes either. A commit
    /// that keeps losing to publishing writers still stops after 256 attempts
    /// in all, about 2.7 minutes of backoff. Default `10`.
    pub max_commit_retries: u32,
    /// How long the table remembers an idempotency token after the commit
    /// that recorded it. Past it the token's entry is dropped when the next
    /// list is written, and asking about the token answers
    /// [`TokenStatus::Expired`](crate::supertable::idempotency::TokenStatus::Expired);
    /// a retry carrying it would commit again. Zero keeps tokens forever.
    ///
    /// A commit that records a token writes this value into the manifest
    /// list, and every handle expires tokens by the value the list holds, so
    /// the latest recording commit's setting governs the whole table. A
    /// handle that never passes a token does not change it.
    /// Default seven days; set via [`Self::with_idempotency_token_ttl`].
    pub idempotency_token_ttl: Duration,
    /// How many sealed-sidecar retries a mutation may spend without forward
    /// progress before it gives up with `SealedSidecarRetryExhausted`.
    /// Progress refunds the budget, so a healthy table never reaches this;
    /// tests lower it to reach the exhausted path in bounded time. Raise via
    /// [`Self::with_max_sealed_retries`].
    pub max_sealed_retries: u32,
    /// Auto-flush threshold for the writer's in-memory buffer,
    /// in MiB of accumulated raw payload (Arrow scalar columns +
    /// f32 vector slices). When the buffer crosses this
    /// threshold during `append`, the writer triggers an
    /// internal `commit()`. `0` disables auto-flush — only
    /// caller-driven `commit()` produces superfiles.
    /// Default: 1024 (1 GiB).
    pub commit_threshold_size_mb: u64,
    /// Target buffered bytes per commit shard, in MiB. A commit splits its buffer into
    /// `ceil(buffered / target)` shards, capped by the writer pool; each shard builds in
    /// parallel and becomes one superfile.
    ///
    /// A 1 GiB flush therefore lands as ~16 × 64 MiB superfiles whether the host has 16 cores
    /// or 192: data volume sets the table's file geometry, the pool only caps build
    /// parallelism. Small superfiles are pure overhead downstream (each one is a footer
    /// parse and an object-store GET on cold open, a disk-cache entry, a compaction input),
    /// which is what the target guards against.
    ///
    /// `0` removes the target: one shard per pool thread, tying file count to the machine.
    /// Default: 64.
    pub superfile_buffer_split_mb: u64,
    /// Superfile size (in bytes) at or above which the writer
    /// routes the storage write through
    /// [`StorageProvider::put_multipart`] instead of
    /// [`StorageProvider::put_atomic`]. The single-PUT path
    /// pins the whole superfile in `Bytes` at issue time and
    /// re-uploads everything on retry; the multipart path
    /// splits the upload into 8-MiB chunks driven in
    /// parallel, lowering both peak RSS during the put and
    /// the cost of a transient backend failure mid-upload.
    ///
    /// Default: `100 * (1 << 20)` (100 MiB) — matches the
    /// standard S3 SDK multipart threshold. Set to
    /// `u64::MAX` to disable multipart routing entirely;
    /// set to a tiny value (e.g. `1`) to force every
    /// superfile through the multipart path (useful for tests).
    pub put_multipart_threshold_bytes: u64,
    /// When this table verifies a superfile's stored checksums: the
    /// trailing whole-blob CRC and the per-subsection ones. Under the
    /// default [`CrcVerification::Auto`] that is once, as bytes land in
    /// the disk cache, and not on the opens that read them back. The
    /// supertable threads the answer through `SuperfileReader::open_with`'s
    /// `OpenOptions { verify_crc }` on every open it performs, so one
    /// setting covers them all.
    pub crc_verification: CrcVerification,
    /// Read-path freshness policy. The query path checks the manifest
    /// pointer for the caller per this setting (see [`Consistency`]);
    /// the application never refreshes by hand. Default:
    /// [`Consistency::BoundedStaleness`] with a 1s window.
    pub read_consistency: Consistency,
    /// Read-only-consumer memory mode for per-superfile vector summaries:
    /// when `true`, manifest hydration derives the 1-bit admit slab +
    /// norms from each summary's fp32 fine centroids and then drops the
    /// fp32 vectors from memory. The exact admit rescore reads centroid
    /// regions from the superfiles through the attached disk cache
    /// instead (mmap-served warm, range-GET on first touch).
    ///
    /// **Read-only handles only.** Writer paths re-encode resident
    /// summaries back to storage (slow-state blob republish on hidden
    /// commits / drain checkpoints, latest-part rewrites) — a handle
    /// that commits with this set would persist empty centroids; the
    /// encode path asserts against that. Grid (routing) centroids and
    /// summary `counts` stay resident regardless. Default `false`.
    pub summary_centroids_from_superfiles: bool,
    /// Whether the open reads the per-column statistics (summaries sections and rollups): `false`
    /// for a handle opened for a statement that uses none, like `COUNT(*)`. Default `true`.
    pub(crate) load_statistics: bool,
    /// What the table keeps between queries (see [`KeepBetweenQueries`]):
    /// the connection's setting.
    pub(crate) keep_between_queries: KeepBetweenQueries,
    /// Per-table override for the **user** grid's cell count (trained at
    /// the first commit and stamped into the manifest; changing it later
    /// affects new tables only). `None` → `vector.user_cell_count` from
    /// the YAML config.
    pub user_cell_count: Option<usize>,
    /// Per-table override for the **hidden** vector-index grid's cell
    /// count. `None` → `vector.hidden_cell_count` from the YAML config.
    pub hidden_cell_count: Option<usize>,
    /// Hidden companion tables to create beside the table, each under this
    /// one's storage at its own prefix, recorded on its manifest and
    /// reopened from there. Read at create only; on open the manifest says
    /// which companions exist. Requires storage. Default empty.
    pub(crate) companions: Vec<CompanionSpec>,
}

impl SupertableOptions {
    /// Construct + validate. Returns `BuildError::*` on any
    /// inconsistency between schema, fts_columns, and
    /// vector_columns. The id column name defaults to `"_id"`;
    /// override via [`Self::with_id_column`] or by applying a
    /// [`Config`] whose `supertable.id_column` differs.
    ///
    /// The schema must NOT contain a field named the same as
    /// the configured id column — the supertable injects that
    /// column at append time.
    pub fn new(
        schema: Arc<Schema>,
        fts_columns: Vec<FtsConfig>,
        vector_columns: Vec<VectorConfig>,
    ) -> Result<Self, BuildError> {
        let id_column = default_id_column();

        // 1. User schema must NOT contain the id column —
        //    that's the supertable's responsibility to inject
        //    at append time. Surfacing a typed error here lets
        //    callers catch the conflict at construction
        //    instead of getting a confusing duplicate-column
        //    error from Arrow at first append.
        if schema.fields().iter().any(|f| f.name() == &id_column) {
            return Err(BuildError::IdColumnReserved(id_column.clone()));
        }
        // The flag index's column is the engine's own.
        if let Some(f) = schema.fields().iter().find(|f| f.name() == FLAGS_COLUMN) {
            return Err(BuildError::ReservedPrefixInColumnName(f.name().clone()));
        }

        // 2. Each FTS column must exist in schema and be LargeUtf8, or a
        //    list of strings under the `keyword` analyzer without positions.
        for fc in &fts_columns {
            check_user_column_name(&fc.column)?;
            let idx = schema
                .index_of(&fc.column)
                .map_err(|_| BuildError::FtsColumnMissing {
                    column: fc.column.clone(),
                })?;
            let f = schema.field(idx);
            if is_string_list(f.data_type()) {
                if let Some(reason) = list_index_refusal(fc.analyzer, fc.positions) {
                    return Err(BuildError::FtsListColumn {
                        column: fc.column.clone(),
                        reason,
                    });
                }
            } else if f.data_type() != &DataType::LargeUtf8 {
                return Err(BuildError::FtsColumnMustBeLargeUtf8 {
                    column: fc.column.clone(),
                    actual: format!("{:?}", f.data_type()),
                });
            }
            // BM25 parameters, validated here rather than at scoring
            // time: the build bakes the block-max bounds with them, so a
            // nonsense pair would otherwise be discovered as strange
            // scores long after the bytes were written.
            let (k1, b) = (fc.bm25.k1, fc.bm25.b);
            if !k1.is_finite() || k1 <= 0.0 || !b.is_finite() || !(0.0..=1.0).contains(&b) {
                return Err(BuildError::FtsBm25ParamsOutOfRange {
                    column: fc.column.clone(),
                    k1,
                    b,
                });
            }
        }

        // 3. Each vector column must exist in schema as
        //    FixedSizeList<Float32, dim> with list_size == dim.
        for vc in &vector_columns {
            check_user_column_name(&vc.column)?;
            if vc.dim < VECTOR_DIM_MIN || vc.dim > VECTOR_DIM_MAX {
                return Err(BuildError::VectorDimOutOfRange {
                    column: vc.column.clone(),
                    dim: vc.dim,
                });
            }
            let idx = schema
                .index_of(&vc.column)
                .map_err(|_| BuildError::VectorColumnMissing {
                    column: vc.column.clone(),
                })?;
            let f = schema.field(idx);
            match f.data_type() {
                DataType::FixedSizeList(item_field, list_size) => {
                    if item_field.data_type() != &DataType::Float32 {
                        return Err(BuildError::VectorColumnNotFixedSizeList {
                            column: vc.column.clone(),
                            dim: vc.dim,
                            actual: format!("{:?}", f.data_type()),
                        });
                    }
                    let list_size = usize::try_from(*list_size).unwrap_or(usize::MAX);
                    if list_size != vc.dim {
                        return Err(BuildError::VectorColumnDimMismatch {
                            column: vc.column.clone(),
                            expected: vc.dim,
                            actual: list_size,
                        });
                    }
                }
                other => {
                    return Err(BuildError::VectorColumnNotFixedSizeList {
                        column: vc.column.clone(),
                        dim: vc.dim,
                        actual: format!("{:?}", other),
                    });
                }
            }
        }

        // 4. Logical names unique across fts_columns + vector_columns.
        //    (Each was checked for presence in `schema` above; here
        //    we ensure no duplicates between the two role lists.)
        let mut seen_logical: HashSet<&str> = HashSet::new();
        for fc in &fts_columns {
            if !seen_logical.insert(fc.column.as_str()) {
                return Err(BuildError::DuplicateLogicalName(fc.column.clone()));
            }
        }
        for vc in &vector_columns {
            if !seen_logical.insert(vc.column.as_str()) {
                return Err(BuildError::DuplicateLogicalName(vc.column.clone()));
            }
        }

        // 5. Shared thread pools + a fresh store.
        let reader_pool = shared_reader_pool();
        let writer_pool = shared_writer_pool();
        let store: Arc<dyn SuperfileReaderCache> = Arc::new(InMemoryReaderCache::new());

        let table_schema = Arc::new(TableSchema::from_options(
            &schema,
            &fts_columns,
            &vector_columns,
        ));
        Ok(Self {
            schema,
            table_schema,
            id_column,
            fts_columns,
            vector_columns,
            reader_pool,
            writer_pool,
            store,
            storage: None,
            disk_cache: None,
            metadata_disk_cache: None,
            sql_spill: None,
            bound_ordered_open_window: DEFAULT_BOUND_ORDERED_OPEN_WINDOW,
            term_tier_entries_per_term: None,
            term_head_depth: None,
            tier_merge_gate: true,
            term_index: true,
            superfiles_in_flight: default_superfiles_in_flight(),
            memory_budget_bytes: None,
            // Placeholder: standalone options (tests, direct callers) get an unshared measure-only budget.
            // The catalog's `build_options` overwrites this with the connection's shared budget, and
            // `apply_config` replaces it from `config.yaml`.
            connection_memory_budget: ConnectionMemoryBudget::measured(),
            decoded_columns: process_decoded_column_cache(),
            centroid_section_cache: Arc::new(TokioMutex::new(None)),
            resident_index_cache: Arc::new(TokioMutex::new(None)),
            graph_hydration_lock: Arc::new(TokioMutex::new(())),
            centroid_router_cache: Arc::new(arc_swap::ArcSwapOption::empty()),
            centroid_router_build_lock: Arc::new(TokioMutex::new(())),
            gapped_id_placement_cache: Arc::new(TokioMutex::new(GappedIdPlacementCache::default())),
            damaged_id_sidecars: Arc::new(Mutex::new(HashSet::new())),
            block_scoring_min_rows: DEFAULT_BLOCK_SCORING_MIN_ROWS,
            #[cfg(test)]
            row_group_size: None,
            sql_layout: SqlLayout::default(),
            #[cfg(test)]
            streams_cell_splits: Arc::default(),
            #[cfg(test)]
            streamed_split_max_open_files: Arc::default(),
            #[cfg(test)]
            writes_without_flag_index: Arc::default(),
            #[cfg(test)]
            writes_json_path_without_positions: Arc::default(),
            user_centroid_cache: Arc::new(TokioMutex::new(None)),
            prepopulate_cache_on_commit: true,
            partition_strategy: None,
            vector_layout: VectorLayout::Ivf,
            target_superfiles_per_part: DEFAULT_TARGET_SUPERFILES_PER_PART,
            part_size_threshold_bytes: DEFAULT_PART_SIZE_THRESHOLD_BYTES,
            drain_batch_superfiles: crate::config::global().vector.drain_batch_superfiles,
            drain_max_rows: crate::config::global().vector.drain_max_rows,
            target_recall: crate::config::global().vector.target_recall,
            drain_consolidate: DrainConsolidate::Kmeans,
            eager_load_threshold_parts: DEFAULT_EAGER_LOAD_THRESHOLD_PARTS,
            max_commit_retries: DEFAULT_MAX_COMMIT_RETRIES,
            idempotency_token_ttl: DEFAULT_IDEMPOTENCY_TOKEN_TTL,
            max_sealed_retries: DEFAULT_MAX_SEALED_RETRIES,
            commit_threshold_size_mb: DEFAULT_COMMIT_THRESHOLD_SIZE_MB,
            superfile_buffer_split_mb: DEFAULT_SUPERFILE_BUFFER_SPLIT_MB,
            put_multipart_threshold_bytes: DEFAULT_PUT_MULTIPART_THRESHOLD_BYTES,
            crc_verification: CrcVerification::default(),
            read_consistency: Consistency::default(),
            summary_centroids_from_superfiles: false,
            load_statistics: true,
            keep_between_queries: KeepBetweenQueries::All,
            user_cell_count: None,
            hidden_cell_count: None,
            companions: Vec::new(),
        })
    }

    /// Resolve the effective partition strategy for this
    /// supertable. Called at [`Supertable::create`] time
    /// when nothing's been persisted yet. The default —
    /// `IngestionTime { granularity_secs: 86_400 }`, one-day buckets
    /// keyed off the injected `_id`'s timestamp — groups each day's
    /// commits; callers wanting different partitioning set
    /// [`Self::partition_strategy`] via
    /// [`Self::with_partition_strategy`].
    pub fn effective_partition_strategy(&self) -> PartitionStrategy {
        self.partition_strategy
            .clone()
            .unwrap_or(PartitionStrategy::IngestionTime {
                granularity_secs: 86_400,
            })
    }

    /// Override the name of the supertable-injected id
    /// column. Useful when `_id` collides with a business
    /// field name; the column type and generation semantics
    /// stay fixed regardless of the name.
    ///
    /// Rejects names that already appear in the user schema
    /// (same check as construction) by returning
    /// [`BuildError::IdColumnReserved`].
    pub fn with_id_column(mut self, name: impl Into<String>) -> Result<Self, BuildError> {
        let name = name.into();
        if self.schema.fields().iter().any(|f| f.name() == &name) {
            return Err(BuildError::IdColumnReserved(name));
        }
        self.id_column = name;
        Ok(self)
    }

    /// Override the reader thread pool. Useful for tests
    /// (deterministic single-thread pool) or for callers wiring
    /// up a shared pool across subsystems.
    pub fn with_reader_pool(mut self, pool: Arc<ThreadPool>) -> Self {
        self.reader_pool = pool;
        self
    }

    /// Override the writer thread pool.
    pub fn with_writer_pool(mut self, pool: Arc<ThreadPool>) -> Self {
        self.writer_pool = pool;
        self
    }

    /// Create the table with `companions` beside it. See
    /// [`Self::companions`].
    pub(crate) fn with_companions(mut self, companions: Vec<CompanionSpec>) -> Self {
        self.companions = companions;
        self
    }

    /// Set the read-path freshness policy. See [`Consistency`].
    /// Default: [`Consistency::BoundedStaleness`] with a 1s window.
    pub fn with_read_consistency(mut self, consistency: Consistency) -> Self {
        self.read_consistency = consistency;
        self
    }

    /// Keep between queries only what [`KeepBetweenQueries`] says. Under
    /// [`KeepBetweenQueries::Metadata`] the SQL scan keeps no decoded columns
    /// (the process's cache serves other tables, so it is bypassed here, not
    /// cleared), and the rest of what a query keeps is dropped once it ends
    /// ([`Supertable::forget_query_data`](crate::supertable::Supertable)).
    pub(crate) fn with_keep_between_queries(mut self, keep: KeepBetweenQueries) -> Self {
        self.keep_between_queries = keep;
        if keep == KeepBetweenQueries::Metadata {
            self.decoded_columns = None;
        }
        self
    }

    /// These options with their SQL scan reading no decoded-column cache when
    /// `keep` is false, as [`Self::without_decoded_columns`] gives.
    pub(crate) fn with_decoded_columns(self, keep: bool) -> Self {
        match keep {
            true => self,
            false => self.without_decoded_columns(),
        }
    }

    test_visible! {
        /// Test-only: the SQL scan reads no decoded-column cache, so every
        /// statement reads through the Parquet scan however often its columns
        /// were read before. For tests that pin what that scan reads.
        fn without_decoded_columns(mut self) -> Self {
            self.decoded_columns = None;
            self
        }
    }

    /// Open without the per-column statistics ([`Self::load_statistics`]).
    pub(crate) fn without_statistics(mut self) -> Self {
        self.load_statistics = false;
        self
    }

    /// Override the superfile store. Default is
    /// [`InMemoryReaderCache`]; tests + production deployments
    /// with persistence swap this for an mmap- or object-store-
    /// backed implementation.
    pub fn with_store(mut self, store: Arc<dyn SuperfileReaderCache>) -> Self {
        self.store = store;
        self
    }

    /// Attach an object-store backend. Engages the
    /// write-through path: each successful commit persists
    /// superfile bytes + the new manifest (parts + list +
    /// pointer) to storage via the `commit_manifest`
    /// primitive.
    ///
    /// `None`-equivalent shape: don't call this method —
    /// the supertable then runs in-memory only.
    ///
    /// Reads still go through `store` unless a `disk_cache`
    /// is also attached.
    pub fn with_storage(mut self, storage: Arc<dyn StorageProvider>) -> Self {
        self.storage = Some(storage);
        self
    }

    /// Attach a disk cache for storage-backed reads.
    /// Must be paired with [`Self::with_storage`]; attaching a
    /// cache without storage is caught at create / open time.
    ///
    /// When attached:
    ///   - The writer's commit path **skips** the in-memory
    ///     `store.put` — superfile bytes go to object storage
    ///     only, and the cache hydrates lazily on first query.
    ///     This removes the OOM trap at 100GB scale (the
    ///     in-memory `SuperfileReaderCache` doesn't evict, so a
    ///     long-running writer would otherwise accumulate every
    ///     superfile's bytes in RAM forever).
    ///   - Reader paths route superfile-byte lookups through the
    ///     cache (in-memory tier checked first for hot writes
    ///     made in this process, then disk cache, then
    ///     cold-fetch from object storage).
    ///
    /// Cache construction stays user-managed. Build the
    /// [`DiskCacheStore`] yourself with whatever `pinned_fn` /
    /// budget / eviction policy fits the deployment; pass the
    /// resulting `Arc<DiskCacheStore>` here.
    pub fn with_disk_cache(mut self, cache: Arc<DiskCacheStore>) -> Self {
        cache.set_lazy_entry_cap(self.superfiles_in_flight);
        self.disk_cache = Some(cache);
        self
    }

    /// Set how many superfiles a ceiling-ordered ranked query opens at once
    /// (see [`Self::bound_ordered_open_window`]).
    pub fn with_bound_ordered_open_window(mut self, window: usize) -> Self {
        self.bound_ordered_open_window = window.max(1);
        self
    }

    /// Whether the term index keeps level heads (see
    /// [`Self::term_tier_entries_per_term`]): `0` keeps none, any other
    /// value keeps them.
    pub fn with_term_tier_entries_per_term(mut self, entries: u64) -> Self {
        self.term_tier_entries_per_term = Some(entries);
        self
    }

    /// Whether the tier merge is skipped where it cannot pay for itself
    /// (see [`Self::tier_merge_gate`]).
    pub fn with_tier_merge_gate(mut self, gate: bool) -> Self {
        self.tier_merge_gate = gate;
        self
    }

    /// Documents each superfile keeps per term in its head (see
    /// [`Self::term_head_depth`]).
    pub fn with_term_head_depth(mut self, depth: usize) -> Self {
        self.term_head_depth = Some(depth);
        self
    }

    /// Whether the table keeps a term index (see [`Self::term_index`]).
    pub fn with_term_index(mut self, keep: bool) -> Self {
        self.term_index = keep;
        self
    }

    /// Whether commits publish into a term index and maintenance indexes
    /// what they left out: the option is on and storage is attached, since the index lives
    /// beside the superfiles on storage. A table with no text column has no
    /// terms to index; its callers check that themselves.
    pub(crate) fn keeps_term_index(&self) -> bool {
        self.term_index && self.storage.is_some()
    }

    /// Where this table's builds keep their temporary files, which are of
    /// no use once the process exits: this process's own folder beside the
    /// disk cache when one is attached, on the disk sized for the table,
    /// else `storage.scratch_root`.
    pub(crate) fn scratch_dir(&self) -> PathBuf {
        self.disk_cache
            .as_ref()
            .map_or_else(scratch_root, |cache| cache.run_scratch_dir())
    }

    /// Where this table keeps work a later process resumes (a drain's
    /// spill): beside the disk cache when one is attached, else
    /// `storage.scratch_root`.
    pub(crate) fn resumable_scratch_dir(&self) -> PathBuf {
        self.disk_cache
            .as_ref()
            .map_or_else(scratch_root, |cache| cache.scratch_root())
    }

    /// What the term-index build takes from these options.
    pub(crate) fn term_index_build_policy(&self) -> BuildPolicy {
        // Every superfile keeps its head to the same depth, at least one
        // document and at most what the index holds. Level heads replace
        // tiers: a table keeps none, and keeps no heads either when the
        // caller sets a term's tier entries to zero, so the ranked path
        // opens by its ceilings alone.
        BuildPolicy {
            tier_entries_per_term: 0,
            level_heads: self.term_tier_entries_per_term != Some(0),
            head_depth_per_superfile: self
                .term_head_depth
                .unwrap_or(HEAD_DEPTH)
                .clamp(1, HEAD_DEPTH_MAX),
            pool: Some(Arc::clone(&self.writer_pool)),
            spill_to_disk: true,
            scratch_root: self.disk_cache.as_ref().map(|c| c.run_scratch_dir()),
            ..BuildPolicy::default()
        }
    }

    /// Set how many superfiles a query works on at once (see
    /// [`Self::superfiles_in_flight`]).
    pub fn with_superfiles_in_flight(mut self, superfiles: usize) -> Self {
        self.superfiles_in_flight = superfiles.max(1);
        if let Some(cache) = &self.disk_cache {
            cache.set_lazy_entry_cap(self.superfiles_in_flight);
        }
        self
    }

    /// The ranked fan-out's open window: [`Self::bound_ordered_open_window`],
    /// never past [`Self::superfiles_in_flight`].
    pub(crate) fn ordered_open_window(&self) -> usize {
        self.bound_ordered_open_window
            .min(self.superfiles_in_flight)
            .max(1)
    }

    /// Attach an on-disk cache for compressed manifest-part bytes.
    /// On a cache hit the part loader reads bytes from local disk
    /// instead of round-tripping to object storage. Construction stays
    /// user-managed — build the [`MetadataDiskCache`] with the cache
    /// root and byte budget that fit the deployment and pass the
    /// resulting `Arc` here.
    pub fn with_metadata_disk_cache(mut self, cache: Arc<MetadataDiskCache>) -> Self {
        self.metadata_disk_cache = Some(cache);
        self
    }

    /// Spill the table's SQL through `spill`, the SQL spill of the
    /// connection that opens it.
    pub(crate) fn with_sql_spill(mut self, spill: Arc<SqlSpill>) -> Self {
        self.sql_spill = Some(spill);
        self
    }

    /// Attach a best-effort memory budget for the disk
    /// cache's mmap working set. See
    /// [`Self::memory_budget_bytes`] for semantics. No-op
    /// without [`Self::with_disk_cache`] attached — the
    /// budget only steers the cache's sweep behavior.
    pub fn with_memory_budget(mut self, budget_bytes: u64) -> Self {
        self.memory_budget_bytes = Some(budget_bytes);
        self
    }

    /// Enable/disable post-commit disk-cache pre-population. See
    /// [`Self::prepopulate_cache_on_commit`]. Pass `false` for a
    /// write-only producer (ingest then drop) to skip the wasted
    /// warm-fill and its "budget exceeded" log spam.
    pub fn with_cache_prepopulation(mut self, enabled: bool) -> Self {
        self.prepopulate_cache_on_commit = enabled;
        self
    }

    /// Set the partition strategy. Stamped into the manifest
    /// list at first commit; immutable thereafter (changes
    /// require external compaction). Without this call,
    /// [`Self::effective_partition_strategy`] returns the
    /// single-bucket Hash default.
    pub fn with_partition_strategy(mut self, strategy: PartitionStrategy) -> Self {
        self.partition_strategy = Some(strategy);
        self
    }

    /// Override the soft cap on superfiles per manifest part.
    /// Default `10_000`.
    pub fn with_target_superfiles_per_part(mut self, n: u64) -> Self {
        self.target_superfiles_per_part = n;
        self
    }

    /// Override the hidden-index drain batch size (user superfiles per batch).
    /// `-1` = no superfile count (batches bound by memory alone), `0` = skip
    /// the drain. See
    /// [`Self::drain_batch_superfiles`].
    pub fn with_drain_batch_superfiles(mut self, n: i64) -> Self {
        self.drain_batch_superfiles = n;
        self
    }

    /// Override the most user rows one hidden-index drain takes on (`0` sets
    /// no fixed limit). See [`Self::drain_max_rows`].
    pub fn with_drain_max_rows(mut self, rows: u64) -> Self {
        self.drain_max_rows = rows;
        self
    }

    /// Override the calibration's recall target for this table. Takes
    /// effect on the NEXT drain or recalibration: the laws already
    /// stamped in the manifest keep serving until then.
    pub fn with_target_recall(mut self, target: f64) -> Self {
        self.target_recall = target;
        self
    }

    /// Override the hidden-index drain consolidation op. See
    /// [`Self::drain_consolidate`].
    pub fn with_drain_consolidate(mut self, mode: DrainConsolidate) -> Self {
        self.drain_consolidate = mode;
        self
    }

    /// Override the soft cap on a manifest part's compressed
    /// size in bytes. Default `10 MiB`.
    pub fn with_part_size_threshold_bytes(mut self, n: u64) -> Self {
        self.part_size_threshold_bytes = n;
        self
    }

    /// Override the eager-load threshold for manifest parts
    /// at [`Supertable::open`] time. See
    /// [`Self::eager_load_threshold_parts`] for semantics.
    /// Default `u32::MAX`. Set to `0` to force lazy-load even on
    /// tiny manifests (test-friendly). Any finite value refuses compaction,
    /// the adjacency refresh and reindex on the handle, whatever the table's
    /// size.
    pub fn with_eager_load_threshold(mut self, n: u32) -> Self {
        self.eager_load_threshold_parts = n;
        self
    }

    /// Whether a handle with these options may hold only some of its
    /// manifest's parts: under any finite threshold, an open or a refresh of
    /// a manifest with more parts than it loads none of them up front.
    pub(crate) fn loads_parts_on_demand(&self) -> bool {
        self.eager_load_threshold_parts != u32::MAX
    }

    /// Override the max OCC retry attempts before
    /// `writer.commit()` surfaces
    /// `CommitError::WriteContentionExhausted`. See
    /// [`Self::max_commit_retries`] for semantics. Default
    /// `10`.
    pub fn with_max_commit_retries(mut self, n: u32) -> Self {
        self.max_commit_retries = n;
        self
    }

    /// Override how long idempotency tokens are remembered once this handle
    /// records one; the table keeps the latest recording commit's value. See
    /// [`Self::idempotency_token_ttl`]. Default seven days; zero keeps them
    /// forever.
    pub fn with_idempotency_token_ttl(mut self, ttl: Duration) -> Self {
        self.idempotency_token_ttl = ttl;
        self
    }

    /// Override the sealed-sidecar retry budget. See
    /// [`Self::max_sealed_retries`] for semantics. Clamped to at least 1 where
    /// it is read, so a zero cannot disable the retry entirely.
    pub fn with_max_sealed_retries(mut self, n: u32) -> Self {
        self.max_sealed_retries = n;
        self
    }

    /// Override the auto-flush threshold (MiB).
    pub fn with_commit_threshold_size_mb(mut self, mb: u64) -> Self {
        self.commit_threshold_size_mb = mb;
        self
    }

    /// Override the target buffered bytes per commit shard (MiB); see
    /// [`Self::superfile_buffer_split_mb`].
    pub fn with_superfile_buffer_split_mb(mut self, mb: u64) -> Self {
        self.superfile_buffer_split_mb = mb;
        self
    }

    /// Override the superfile-size threshold (bytes) at which
    /// the writer routes through `put_multipart` instead of
    /// `put_atomic`. See [`Self::put_multipart_threshold_bytes`].
    /// Default `100 MiB`.
    pub fn with_put_multipart_threshold_bytes(mut self, n: u64) -> Self {
        self.put_multipart_threshold_bytes = n;
        self
    }

    /// Override whether this table's `SuperfileReader::open` calls
    /// verify checksums. See [`Self::with_crc_verification`] for the
    /// three-valued setting this is a shim over.
    ///
    /// Kept for callers written against the boolean. `true` maps to
    /// [`CrcVerification::Always`] rather than to the default, because a
    /// caller passing `true` asked for verification at open and must keep
    /// it now that the default verifies at a different boundary.
    pub fn with_verify_crc_on_open(mut self, v: bool) -> Self {
        self.crc_verification = match v {
            true => CrcVerification::Always,
            false => CrcVerification::Never,
        };
        self
    }

    /// When this table verifies a superfile's stored checksums.
    pub fn with_crc_verification(mut self, policy: CrcVerification) -> Self {
        self.crc_verification = policy;
        self
    }

    /// Read-only-consumer memory mode: derive the 1-bit admit slab at
    /// hydration and drop summary fp32 fine centroids from memory; the
    /// exact admit rescore reads superfile centroid regions through the
    /// disk cache instead. See
    /// [`Self::summary_centroids_from_superfiles`].
    pub fn with_summary_centroids_from_superfiles(mut self, v: bool) -> Self {
        self.summary_centroids_from_superfiles = v;
        self
    }

    /// Per-table cell counts for the user and hidden vector grids,
    /// overriding the YAML config's `vector.user_cell_count` /
    /// `vector.hidden_cell_count`. Grids are trained at the first commit
    /// and stamped into the manifest, so this only affects table create.
    pub fn with_vector_cell_counts(mut self, user: usize, hidden: usize) -> Self {
        self.user_cell_count = Some(user);
        self.hidden_cell_count = Some(hidden);
        self
    }

    /// Build the `SuperfileReader::open_with` options this table's
    /// checksum policy calls for at an open. Used by every
    /// supertable-internal callsite that opens a superfile so the
    /// policy applies uniformly.
    ///
    /// An open is one of the two boundaries the policy distinguishes;
    /// the disk cache asks about the other one, where bytes land,
    /// through `CrcVerification::verifies_on_landing`.
    pub(crate) fn superfile_open_options(&self) -> OpenOptions {
        OpenOptions {
            verify_crc: self.crc_verification.verifies_on_open(),
        }
    }

    test_visible! {
        /// The bytes this table's kept lazy readers, and the postings,
        /// positions and dictionaries they kept, hold against the
        /// connection's budget: a table with storage and no disk cache keeps
        /// the readers its queries open, weighed by what the queries loaded
        /// into them, and the ranges they fetched. For tests that tell a
        /// query's other charges apart.
        #[cfg(any(test, feature = "test-helpers"))]
        fn kept_reader_bytes(&self) -> usize {
            self.store.kept_lazy_bytes()
        }
    }

    test_visible! {
        /// The connection memory budget these options carry. Exposed for
        /// integration tests that assert budget accounting (peak / denials)
        /// after a query, confirming the budget was wired to the query path.
        fn connection_budget(&self) -> &Arc<ConnectionMemoryBudget> {
            &self.connection_memory_budget
        }
    }

    /// Apply system [`Config`] to this `SupertableOptions`.
    /// Rebuilds the reader / writer thread pools, copies
    /// supertable knobs, and attaches configured persistent
    /// storage + disk cache.
    ///
    /// `auto` thread counts resolve to `num_cpus` (reader) and, for the
    /// writer, `num_cpus` on a host of up to two cores and `num_cpus - 2`
    /// otherwise (see [`default_writer_thread_count`]). Explicit integers
    /// are used as-is (clamped to ≥ 1).
    ///
    /// The schema, FTS / vector configuration, tokenizer, and
    /// in-memory superfile store are preserved. If
    /// `cfg.storage.backend` is not `none`, this method attaches
    /// the requested storage provider; if
    /// `cfg.storage.disk_cache_root` is set, it also attaches a
    /// `DiskCacheStore` configured from the same storage section.
    ///
    /// Rejects an id-column name from config that conflicts with
    /// a user-schema field — same check as
    /// [`Self::with_id_column`].
    pub fn apply_config(mut self, cfg: &Config) -> Result<Self, BuildError> {
        self = self.apply_table_config(cfg)?;
        // The `config.yaml` source for the connection budget; the connect path
        // uses `ConnectOptions` instead. 0, the shipped default, is measure-only.
        // Note this replaces the budget outright: don't call `apply_config` on
        // options that already carry a shared connection budget, or the sharing
        // is silently dropped.
        self.connection_memory_budget =
            ConnectionMemoryBudget::from_budget_bytes(cfg.memory.connection_budget_bytes);
        self.apply_storage_config(cfg)?;
        Ok(self)
    }

    /// The table knobs of `cfg`, and nothing else: the `supertable` section
    /// (thread pools, commit threshold, superfile split, CRC policy, id
    /// column) and the `vector` drain settings. Leaves the connection budget
    /// and the storage wiring as they are, so a caller that owns both — the
    /// catalog, whose connection chose the backend and shares one budget
    /// across its tables — can take the config's table settings without a
    /// `memory://` table acquiring the config's storage, or a storage-backed
    /// one a cache built over a different root. [`Self::apply_config`] is
    /// this plus the budget and the storage.
    ///
    /// Rejects an id-column name from config that conflicts with a
    /// user-schema field — same check as [`Self::with_id_column`].
    pub fn apply_table_config(mut self, cfg: &Config) -> Result<Self, BuildError> {
        // `Auto` keeps the shared pool; `Fixed` takes the pool shared by every
        // table configured with that size (the config analogue of
        // `with_reader_pool` / `with_writer_pool`).
        self.reader_pool = match cfg.supertable.reader_threads {
            ThreadCount::Auto => shared_reader_pool(),
            ThreadCount::Fixed(n) => fixed_pool("reader", n)?,
        };
        self.writer_pool = match cfg.supertable.writer_threads {
            ThreadCount::Auto => shared_writer_pool(),
            ThreadCount::Fixed(n) => fixed_pool("writer", n)?,
        };
        self.commit_threshold_size_mb = cfg.supertable.commit_threshold_size_mb;
        self.sql_layout = SqlLayout::from_settings(&cfg.supertable.sql_layout)?;
        self.superfile_buffer_split_mb = cfg.supertable.superfile_buffer_split_mb;
        self.crc_verification = cfg.supertable.crc_policy();
        self.drain_batch_superfiles = cfg.vector.drain_batch_superfiles;
        self.drain_max_rows = cfg.vector.drain_max_rows;
        self.target_recall = cfg.vector.target_recall;
        self.drain_consolidate = cfg.vector.drain_consolidate;
        if cfg.supertable.id_column != self.id_column {
            if self
                .schema
                .fields()
                .iter()
                .any(|f| f.name() == &cfg.supertable.id_column)
            {
                return Err(BuildError::IdColumnReserved(
                    cfg.supertable.id_column.clone(),
                ));
            }
            self.id_column = cfg.supertable.id_column.clone();
        }
        Ok(self)
    }

    fn apply_storage_config(&mut self, cfg: &Config) -> Result<(), BuildError> {
        let storage: Option<Arc<dyn StorageProvider>> = match cfg.storage.backend {
            StorageBackend::None => None,
            StorageBackend::LocalFs => {
                let root = cfg.storage.local_root.as_ref().ok_or_else(|| {
                    BuildError::Store("storage.backend=local_fs requires storage.local_root".into())
                })?;
                Some(Arc::new(LocalFsStorageProvider::new(root)?) as Arc<dyn StorageProvider>)
            }
            StorageBackend::S3 => {
                let bucket = cfg.storage.bucket.as_ref().ok_or_else(|| {
                    BuildError::Store("storage.backend=s3 requires storage.bucket".into())
                })?;
                Some(Arc::new(S3StorageProvider::new_with_prefix(
                    bucket,
                    &cfg.storage.prefix,
                    &cfg.storage.storage_options,
                )?) as Arc<dyn StorageProvider>)
            }
            StorageBackend::Azure => {
                let container = cfg.storage.bucket.as_ref().ok_or_else(|| {
                    BuildError::Store("storage.backend=azure requires storage.bucket".into())
                })?;
                Some(Arc::new(AzureStorageProvider::new_with_prefix(
                    container,
                    &cfg.storage.prefix,
                    &cfg.storage.storage_options,
                )?) as Arc<dyn StorageProvider>)
            }
            StorageBackend::Gcs => {
                let bucket = cfg.storage.bucket.as_ref().ok_or_else(|| {
                    BuildError::Store("storage.backend=gcs requires storage.bucket".into())
                })?;
                Some(Arc::new(GcsStorageProvider::new_with_prefix(
                    bucket,
                    &cfg.storage.prefix,
                    &cfg.storage.storage_options,
                )?) as Arc<dyn StorageProvider>)
            }
        };

        let Some(storage) = storage else {
            return Ok(());
        };

        if let Some(cache_root) = cfg.storage.disk_cache_root.as_ref() {
            let cold_fetch_mode = match cfg.storage.cold_fetch_mode {
                StorageColdFetchMode::HybridWithPrefetch => ColdFetchMode::HybridWithPrefetch,
                StorageColdFetchMode::RangeOnly => ColdFetchMode::RangeOnly,
                StorageColdFetchMode::LazyForegroundWithBackgroundFill => {
                    ColdFetchMode::LazyForegroundWithBackgroundFill
                }
            };
            let disk_cfg = DiskCacheConfig {
                cache_root: cache_root.clone(),
                disk_budget_bytes: cfg.storage.disk_budget_bytes,
                cold_fetch_mode,
                cold_fetch_streams: cfg.storage.cold_fetch_streams.max(1),
                cold_fetch_chunk_bytes: cfg.storage.cold_fetch_chunk_bytes.max(1),
                prefetch_concurrency: cfg.storage.prefetch_concurrency.max(1),
                mmap_cold_threshold_secs: cfg.storage.mmap_cold_threshold_secs,
                mmap_sweep_interval_secs: cfg.storage.mmap_sweep_interval_secs,
                promotion_defer_timeout: Duration::from_secs(
                    cfg.storage.promotion_defer_timeout_secs,
                ),
                eviction: Box::new(LruPolicy::new()),
                crc_verification: cfg.supertable.crc_policy(),
                fill_memory_budget: Some(Arc::clone(&self.connection_memory_budget)),
            };
            let cache = DiskCacheStore::new_unpinned(Arc::clone(&storage), disk_cfg)
                .map_err(|e| BuildError::Store(format!("disk cache construction: {e}")))?;
            // Manifest-part bytes get their own content-addressed cache
            // under a sibling subdirectory, with a limit of its own, charged
            // to the disk cache's budget.
            let manifest_cache_root = cache_root.join(MANIFEST_CACHE_SUBDIR);
            let manifest_cache = MetadataDiskCache::new(
                manifest_cache_root,
                cfg.storage.manifest_disk_budget_bytes,
                Some(Arc::clone(&cache)),
            )
            .map_err(|e| BuildError::Store(format!("manifest disk cache construction: {e}")))?;
            self.disk_cache = Some(cache);
            self.metadata_disk_cache = Some(manifest_cache);
        }

        self.storage = Some(storage);
        Ok(())
    }

    /// Set the vector index layout passed through to the superfile builder.
    pub(crate) fn with_vector_layout(mut self, layout: VectorLayout) -> Self {
        self.vector_layout = layout;
        self
    }

    /// Store typed JSON paths for `columns` (each a name and the most paths
    /// a superfile types) in the schema the table is created with, which
    /// the table's first manifest records as its schema document.
    pub(crate) fn with_json_paths(mut self, columns: &[(String, usize)]) -> Self {
        if !columns.is_empty() {
            self.table_schema = Arc::new((*self.table_schema).clone().with_json_paths(columns));
        }
        self
    }

    /// Range-index `columns` in the schema the table is created with, which
    /// the table's first manifest records as its schema document.
    pub(crate) fn with_range_indexes(mut self, columns: &[String]) -> Self {
        if !columns.is_empty() {
            self.table_schema = Arc::new((*self.table_schema).clone().with_range_indexes(columns));
        }
        self
    }
}

/// Builder options for a superfile of a table whose schema is `schema`
/// and whose identity and layout knobs are `options`': the Parquet body
/// holds the scalar schema, the indexes are the schema's, and the file
/// records the schema generation it was written under.
pub(crate) fn builder_options_for(
    schema: &TableSchema,
    options: &SupertableOptions,
) -> BuilderOptions {
    let vector_configs = schema.vector_configs();
    let mut fts_configs = schema.fts_configs();
    let (fts_configs_empty, vector_configs_empty) =
        (fts_configs.is_empty(), vector_configs.is_empty());
    // Vector columns live in the vector blob and index-only FTS columns in
    // no body at all, so the builder's schema does not carry their ids.
    let mut outside_schema: Vec<(String, FieldId)> = vector_configs
        .iter()
        .map(|vc| vc.column.as_str())
        .chain(
            fts_configs
                .iter()
                .filter(|fc| !fc.stored)
                .map(|fc| fc.column.as_str()),
        )
        .filter_map(|column| Some((column.to_owned(), schema.id_of(column)?)))
        .collect();
    // A table with a boolean column keeps the flag index beside its
    // full-text columns: the rows where each flag is true, under its id.
    let scalar_schema = schema.scalar_schema(&options.id_column);
    #[cfg(test)]
    let written_without = options
        .writes_without_flag_index
        .load(std::sync::atomic::Ordering::Relaxed);
    #[cfg(not(test))]
    let written_without = false;
    #[cfg(test)]
    if options
        .writes_json_path_without_positions
        .load(std::sync::atomic::Ordering::Relaxed)
    {
        for fc in &mut fts_configs {
            if fc.analyzer == Analyzer::JsonPath {
                fc.carried_analysis_revision = Some(POSITIONS_REVISION - 1);
            }
        }
    }
    if keeps_flag_index(&scalar_schema) && !written_without {
        fts_configs.push(FtsConfig::flags());
        outside_schema.push((FLAGS_COLUMN.to_owned(), FieldId::FLAGS));
    }
    let builder = BuilderOptions::new(
        scalar_schema,
        options.id_column.clone(),
        fts_configs,
        vector_configs,
    )
    .with_vector_layout(options.vector_layout)
    .with_schema_id(schema.schema_id())
    .with_field_ids_outside_schema(outside_schema)
    .with_range_columns(schema.range_columns())
    .with_json_paths(schema.json_paths_columns());
    // A table with a disk cache keeps its build's temporary files beside it.
    let builder = match &options.disk_cache {
        Some(_) => builder.with_scratch(options.scratch_dir()),
        None => builder,
    };
    // A table with an index keeps the default layout, which its index
    // sections are laid out against.
    let builder = match fts_configs_empty && vector_configs_empty {
        true => options.sql_layout.apply(builder),
        false => builder,
    };
    #[cfg(test)]
    let builder = BuilderOptions {
        row_group_size: options.row_group_size.unwrap_or(builder.row_group_size),
        ..builder
    };
    builder
}

/// How a table with no full-text or vector index writes its Parquet body
/// ([`SqlLayoutSettings`]), its codecs parsed. Each unset field keeps the
/// builder's default.
#[derive(Debug, Clone, Default)]
pub(crate) struct SqlLayout {
    pub(crate) row_group_rows: Option<usize>,
    pub(crate) numeric: Option<Compression>,
    pub(crate) string: Option<Compression>,
    pub(crate) bloom_filters: bool,
}

impl SqlLayout {
    /// The layout `settings` names; an error for a codec Parquet doesn't
    /// name, or a row group outside its bounds.
    pub(crate) fn from_settings(settings: &SqlLayoutSettings) -> Result<Self, BuildError> {
        // LZO parses as a Parquet codec but has no writer: every write of
        // the table would fail.
        let codec = |name: &Option<String>| -> Result<Option<Compression>, BuildError> {
            name.as_deref()
                .map(|name| match Compression::from_str(name) {
                    Ok(Compression::LZO) | Err(_) => Err(BuildError::SqlLayout(format!(
                        "codec {name:?} is not one of {SQL_LAYOUT_CODECS}"
                    ))),
                    Ok(codec) => Ok(codec),
                })
                .transpose()
        };
        if let Some(rows) = settings.row_group_rows
            && !(SQL_LAYOUT_MIN_ROW_GROUP_ROWS..=SQL_LAYOUT_MAX_ROW_GROUP_ROWS).contains(&rows)
        {
            return Err(BuildError::SqlLayout(format!(
                "row_group_rows must be between {SQL_LAYOUT_MIN_ROW_GROUP_ROWS} and \
                 {SQL_LAYOUT_MAX_ROW_GROUP_ROWS}; found {rows}"
            )));
        }
        Ok(Self {
            row_group_rows: settings.row_group_rows,
            numeric: codec(&settings.numeric_compression)?,
            string: codec(&settings.string_compression)?,
            bloom_filters: settings.bloom_filters.unwrap_or(false),
        })
    }

    /// `builder` with this layout: its row-group size, its bloom filters, and
    /// each column of its schema in the codec of its kind (string and binary
    /// columns, or the rest).
    fn apply(&self, mut builder: BuilderOptions) -> BuilderOptions {
        if let Some(rows) = self.row_group_rows {
            builder.row_group_size = rows;
        }
        builder.bloom_filters = self.bloom_filters;
        builder.column_compression = builder
            .schema
            .fields()
            .iter()
            .filter_map(|field| {
                let codec = match is_string_or_binary(field.data_type()) {
                    true => self.string,
                    false => self.numeric,
                }?;
                Some((field.name().clone(), codec))
            })
            .collect();
        builder
    }
}

/// Whether `data_type` holds strings or bytes.
pub(crate) fn is_string_or_binary(data_type: &DataType) -> bool {
    matches!(
        data_type,
        DataType::Utf8
            | DataType::LargeUtf8
            | DataType::Utf8View
            | DataType::Binary
            | DataType::LargeBinary
            | DataType::BinaryView
            | DataType::FixedSizeBinary(_)
    )
}

impl SupertableOptions {
    /// The name resolver for parts and lists written before field ids.
    pub(crate) fn legacy_names(&self) -> crate::supertable::schema::LegacyNames {
        crate::supertable::schema::LegacyNames::new(
            Arc::clone(&self.table_schema),
            self.id_column.clone(),
        )
    }
}

impl fmt::Debug for SupertableOptions {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SupertableOptions")
            .field("schema_fields", &self.schema.fields().len())
            .field("id_column", &self.id_column)
            .field("n_fts_columns", &self.fts_columns.len())
            .field("n_vector_columns", &self.vector_columns.len())
            .finish()
    }
}

/// Whether a table whose superfiles hold `scalar_schema` keeps the flag
/// index ([`FLAGS_COLUMN`]): it has a boolean column. The one test the
/// build and the term index's sink share.
pub(crate) fn keeps_flag_index(scalar_schema: &Schema) -> bool {
    scalar_schema
        .fields()
        .iter()
        .any(|f| f.data_type() == &DataType::Boolean)
}

/// Reject user-supplied column names that would collide with
/// infino's internal byte-protocol or KV-key conventions.
/// Same rules as `superfile::builder::check_user_column_name`
/// — mirrored here so the typed error surfaces at the
/// supertable-options layer before any `SuperfileBuilder` is
/// constructed downstream.
fn check_user_column_name(name: &str) -> Result<(), BuildError> {
    if name.contains(RESERVED_SEPARATOR) {
        return Err(BuildError::ReservedSeparatorInColumnName(name.to_string()));
    }
    if name.starts_with(RESERVED_PREFIX) {
        return Err(BuildError::ReservedPrefixInColumnName(name.to_string()));
    }
    Ok(())
}

/// A committed superfile's reader, for tests that inspect a file a table
/// wrote: from the in-memory store when the file lives there (a table with
/// no storage), else opened over the whole object read from storage.
#[cfg(test)]
impl SupertableOptions {
    pub(crate) fn committed_superfile_reader(
        &self,
        entry: &SuperfileEntry,
    ) -> Arc<SuperfileReader> {
        if let Ok(reader) = self.store.reader(&entry.uri) {
            return reader;
        }
        let storage = Arc::clone(
            self.storage
                .as_ref()
                .expect("a file not in memory is in storage"),
        );
        let key = entry.storage_path();
        let (bytes, _) = bridge_sync_to_async_send(async move { storage.get(&key).await })
            .expect("read the superfile from storage");
        Arc::new(
            SuperfileReader::open_with(bytes, self.superfile_open_options())
                .expect("open the superfile"),
        )
    }
}

#[cfg(test)]
mod tests {
    use std::{env, fs, sync::Arc};

    use arrow_schema::{DataType, Field};
    use figment::{
        Figment,
        providers::{Format, Yaml},
    };
    use parquet::basic::ZstdLevel;
    use tempfile::TempDir;
    use uuid::Uuid;

    use super::*;
    use crate::error::InfinoError;

    /// The row groups of the layout the layout test sets.
    const LAYOUT_ROW_GROUP_ROWS: usize = 4_096;

    /// The default superfiles in flight follow the host's memory: a quarter
    /// of it at 64 MB each, never below the floor or past the ceiling.
    #[test]
    fn superfiles_in_flight_are_sized_from_the_hosts_memory() {
        const GIB: u64 = 1 << 30;
        assert_eq!(superfiles_in_flight_for(30 * GIB), 120);
        assert_eq!(superfiles_in_flight_for(16 * GIB), 64);
        assert_eq!(
            superfiles_in_flight_for(GIB),
            MIN_SUPERFILES_IN_FLIGHT,
            "a small host keeps the floor"
        );
        assert_eq!(
            superfiles_in_flight_for(700 * GIB),
            MAX_SUPERFILES_IN_FLIGHT,
            "a large host stops at the ceiling"
        );
        let auto = default_superfiles_in_flight();
        assert!((MIN_SUPERFILES_IN_FLIGHT..=MAX_SUPERFILES_IN_FLIGHT).contains(&auto));
    }
    use crate::{
        superfile::vector::{distance::Metric, rerank_codec::RerankCodec},
        supertable::schema::{DECIMAL128_PRECISION, DECIMAL128_SCALE},
    };

    fn fixed_list_f32(dim: usize) -> DataType {
        DataType::FixedSizeList(
            Arc::new(Field::new("item", DataType::Float32, true)),
            dim as i32,
        )
    }

    /// Minimal user schema with one scalar + one vector column.
    /// The user schema must NOT contain the id column — the
    /// supertable injects it at append time.
    fn schema_with_vector(dim: usize) -> Arc<Schema> {
        Arc::new(Schema::new(vec![
            Field::new("title", DataType::LargeUtf8, false),
            Field::new("emb", fixed_list_f32(dim), false),
        ]))
    }

    fn vc(name: &str, dim: usize) -> VectorConfig {
        VectorConfig {
            column: name.into(),
            dim,
            rot_seed: 0,
            metric: Metric::Cosine,
            rerank_codec: RerankCodec::Fp32,
            provided_centroids: None,
        }
    }

    fn fc(name: &str) -> FtsConfig {
        FtsConfig::new(name)
    }

    #[test]
    fn valid_options_with_fts_and_vector_succeeds() {
        let s = schema_with_vector(16);
        let opts = SupertableOptions::new(s, vec![fc("title")], vec![vc("emb", 16)])
            .expect("valid options should succeed");
        assert_eq!(opts.id_column, "_id");
        assert_eq!(opts.fts_columns.len(), 1);
        assert_eq!(opts.vector_columns.len(), 1);
    }

    #[test]
    fn schema_that_contains_id_column_is_rejected() {
        // The user schema must NOT contain a field named the
        // same as the configured id column. The supertable
        // injects that column at append time; a collision
        // would produce a duplicate-column error at first
        // append, so we surface a typed error at construction
        // instead.
        let s = Arc::new(Schema::new(vec![
            Field::new("_id", DataType::UInt64, false),
            Field::new("emb", fixed_list_f32(16), false),
        ]));
        let err =
            SupertableOptions::new(s, vec![], vec![vc("emb", 16)]).expect_err("expected error");
        assert!(matches!(err, BuildError::IdColumnReserved(c) if c == "_id"));
    }

    #[test]
    fn fts_column_missing_from_schema_rejected() {
        let s = schema_with_vector(16);
        let err =
            SupertableOptions::new(s, vec![fc("absent")], vec![]).expect_err("expected error");
        assert!(matches!(err, BuildError::FtsColumnMissing { column } if column == "absent"));
    }

    #[test]
    fn fts_column_wrong_type_rejected() {
        // `body` is Utf8 not LargeUtf8 — must reject.
        let s = Arc::new(Schema::new(vec![Field::new("body", DataType::Utf8, false)]));
        let err = SupertableOptions::new(s, vec![fc("body")], vec![]).expect_err("expected error");
        assert!(
            matches!(err, BuildError::FtsColumnMustBeLargeUtf8 { column, .. } if column == "body")
        );
    }

    /// A declared pair outside its valid ranges is refused before
    /// anything is written. The build bakes the block-max bounds with
    /// these values, so accepting a nonsense pair would surface much
    /// later as strange scores rather than as a rejected table.
    #[test]
    fn fts_bm25_params_out_of_range_rejected() {
        let s = Arc::new(Schema::new(vec![Field::new(
            "body",
            DataType::LargeUtf8,
            false,
        )]));
        for (k1, b) in [
            (0.0_f32, 0.75_f32),
            (-1.0, 0.75),
            (f32::NAN, 0.75),
            (f32::INFINITY, 0.75),
            (1.2, -0.01),
            (1.2, 1.01),
            (1.2, f32::NAN),
        ] {
            let err = SupertableOptions::new(Arc::clone(&s), vec![fc("body").bm25(k1, b)], vec![])
                .expect_err("out-of-range pair must be refused");
            assert!(
                matches!(
                    err,
                    BuildError::FtsBm25ParamsOutOfRange { ref column, .. } if column == "body"
                ),
                "k1={k1} b={b} gave {err:?}"
            );
            // The message names both bounds, so a caller sees what is
            // acceptable rather than only what was rejected.
            let msg = err.to_string();
            assert!(msg.contains("k1") && msg.contains("b"), "{msg}");
        }
    }

    /// The boundary values are accepted: `b` is inclusive at both ends
    /// and a large `k1` is legal.
    #[test]
    fn fts_bm25_params_boundaries_accepted() {
        let s = Arc::new(Schema::new(vec![Field::new(
            "body",
            DataType::LargeUtf8,
            false,
        )]));
        for (k1, b) in [(1.2_f32, 0.0_f32), (1.2, 1.0), (0.001, 0.5), (100.0, 0.5)] {
            SupertableOptions::new(Arc::clone(&s), vec![fc("body").bm25(k1, b)], vec![])
                .unwrap_or_else(|e| panic!("k1={k1} b={b} should be accepted: {e}"));
        }
    }

    #[test]
    fn vector_column_missing_from_schema_rejected() {
        let s = Arc::new(Schema::new(vec![Field::new(
            "category",
            DataType::Utf8,
            false,
        )]));
        let err =
            SupertableOptions::new(s, vec![], vec![vc("emb", 16)]).expect_err("expected error");
        assert!(matches!(err, BuildError::VectorColumnMissing { column } if column == "emb"));
    }

    #[test]
    fn vector_column_not_fixed_size_list_rejected() {
        // emb is Float32 scalar instead of FixedSizeList.
        let s = Arc::new(Schema::new(vec![Field::new(
            "emb",
            DataType::Float32,
            false,
        )]));
        let err =
            SupertableOptions::new(s, vec![], vec![vc("emb", 16)]).expect_err("expected error");
        assert!(matches!(
            err,
            BuildError::VectorColumnNotFixedSizeList { column, .. } if column == "emb"
        ));
    }

    #[test]
    fn vector_column_wrong_inner_type_rejected() {
        // FixedSizeList<Float64> instead of Float32.
        let s = Arc::new(Schema::new(vec![Field::new(
            "emb",
            DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float64, true)), 16),
            false,
        )]));
        let err =
            SupertableOptions::new(s, vec![], vec![vc("emb", 16)]).expect_err("expected error");
        assert!(matches!(
            err,
            BuildError::VectorColumnNotFixedSizeList { column, .. } if column == "emb"
        ));
    }

    #[test]
    fn vector_column_dim_mismatch_rejected() {
        // Schema declares list_size=8 but config asks for dim=16.
        let s = Arc::new(Schema::new(vec![Field::new(
            "emb",
            fixed_list_f32(8),
            false,
        )]));
        let err =
            SupertableOptions::new(s, vec![], vec![vc("emb", 16)]).expect_err("expected error");
        assert!(matches!(
            err,
            BuildError::VectorColumnDimMismatch { expected: 16, actual: 8, column } if column == "emb"
        ));
    }

    #[test]
    fn vector_dim_below_min_rejected() {
        let s = Arc::new(Schema::new(vec![Field::new(
            "emb",
            fixed_list_f32(8),
            false,
        )]));
        let err =
            SupertableOptions::new(s, vec![], vec![vc("emb", 8)]).expect_err("expected error");
        assert!(matches!(
            err,
            BuildError::VectorDimOutOfRange { column, dim: 8 } if column == "emb"
        ));
    }

    #[test]
    fn vector_dim_above_max_rejected() {
        let s = Arc::new(Schema::new(vec![Field::new(
            "emb",
            fixed_list_f32(8192),
            false,
        )]));
        let err =
            SupertableOptions::new(s, vec![], vec![vc("emb", 8192)]).expect_err("expected error");
        assert!(matches!(
            err,
            BuildError::VectorDimOutOfRange { column, dim: 8192 } if column == "emb"
        ));
    }

    #[test]
    fn duplicate_logical_name_across_fts_and_vector_rejected() {
        let s = Arc::new(Schema::new(vec![
            Field::new("title", DataType::LargeUtf8, false),
            Field::new("emb", fixed_list_f32(16), false),
        ]));
        // Duplicate `emb` between two vector_columns entries —
        // hits the cross-list dedup check.
        let err = SupertableOptions::new(s.clone(), vec![], vec![vc("emb", 16), vc("emb", 16)])
            .expect_err("expected error");
        assert!(matches!(err, BuildError::DuplicateLogicalName(n) if n == "emb"));
    }

    #[test]
    fn reserved_separator_in_fts_column_name_rejected() {
        let s = Arc::new(Schema::new(vec![Field::new(
            "ti\u{1F}tle",
            DataType::LargeUtf8,
            false,
        )]));
        let err =
            SupertableOptions::new(s, vec![fc("ti\u{1F}tle")], vec![]).expect_err("expected error");
        assert!(matches!(err, BuildError::ReservedSeparatorInColumnName(_)));
    }

    #[test]
    fn reserved_prefix_in_vector_column_name_rejected() {
        let s = Arc::new(Schema::new(vec![Field::new(
            "inf.emb",
            fixed_list_f32(16),
            false,
        )]));
        let err =
            SupertableOptions::new(s, vec![], vec![vc("inf.emb", 16)]).expect_err("expected error");
        assert!(matches!(err, BuildError::ReservedPrefixInColumnName(_)));
    }

    #[test]
    fn empty_fts_and_vector_succeeds_without_tokenizer() {
        let s = Arc::new(Schema::new(vec![Field::new(
            "category",
            DataType::Utf8,
            false,
        )]));
        // No FTS, no vectors, no tokenizer — the supertable becomes
        // a thin wrapper over scalar Parquet data. Must succeed.
        SupertableOptions::new(s, vec![], vec![]).expect("empty fts + vector should succeed");
    }

    #[test]
    fn scalar_schema_drops_vector_columns_and_prepends_id() {
        let s = schema_with_vector(16);
        let opts = SupertableOptions::new(s, vec![fc("title")], vec![vc("emb", 16)])
            .expect("valid options");
        let scalar = opts.table_schema.scalar_schema(&opts.id_column);
        let names: Vec<_> = scalar.fields().iter().map(|f| f.name().as_str()).collect();
        assert_eq!(names, vec!["_id", "title"]);
        // _id field is `Decimal128(38, 0)`.
        let id_field = scalar.field(0);
        assert_eq!(
            id_field.data_type(),
            &DataType::Decimal128(DECIMAL128_PRECISION, DECIMAL128_SCALE)
        );
    }

    #[test]
    fn scalar_schema_no_vector_columns_still_prepends_id() {
        let s = Arc::new(Schema::new(vec![Field::new(
            "title",
            DataType::LargeUtf8,
            false,
        )]));
        let opts = SupertableOptions::new(s, vec![fc("title")], vec![]).expect("valid options");
        let scalar = opts.table_schema.scalar_schema(&opts.id_column);
        let names: Vec<_> = scalar.fields().iter().map(|f| f.name().as_str()).collect();
        assert_eq!(names, vec!["_id", "title"]);
    }

    #[test]
    fn effective_schema_prepends_id_keeps_vector_columns() {
        let s = schema_with_vector(16);
        let opts = SupertableOptions::new(s, vec![fc("title")], vec![vc("emb", 16)])
            .expect("valid options");
        let eff = opts.table_schema.effective_schema(&opts.id_column);
        let names: Vec<_> = eff.fields().iter().map(|f| f.name().as_str()).collect();
        assert_eq!(names, vec!["_id", "title", "emb"]);
    }

    #[test]
    fn user_schema_returns_input_schema_unchanged() {
        let s = schema_with_vector(16);
        let opts = SupertableOptions::new(Arc::clone(&s), vec![fc("title")], vec![vc("emb", 16)])
            .expect("valid options");
        let us = opts.table_schema.user_schema();
        assert_eq!(us.fields().len(), s.fields().len());
        for (a, b) in us.fields().iter().zip(s.fields().iter()) {
            assert_eq!(a.name(), b.name());
        }
    }

    #[test]
    fn with_id_column_overrides_default() {
        let s = schema_with_vector(16);
        let opts = SupertableOptions::new(s, vec![fc("title")], vec![vc("emb", 16)])
            .expect("valid options")
            .with_id_column("row_id")
            .expect("override accepted");
        assert_eq!(opts.id_column, "row_id");
        // effective_schema now uses the new name.
        let eff = opts.table_schema.effective_schema(&opts.id_column);
        assert_eq!(eff.field(0).name(), "row_id");
    }

    #[test]
    fn with_id_column_rejects_name_that_collides_with_user_schema() {
        let s = schema_with_vector(16);
        let opts = SupertableOptions::new(s, vec![fc("title")], vec![vc("emb", 16)])
            .expect("valid options");
        let err = opts.with_id_column("title").expect_err("collision");
        assert!(matches!(err, BuildError::IdColumnReserved(c) if c == "title"));
    }

    #[test]
    fn apply_config_sets_writer_pool_size_to_fixed_value() {
        use figment::{
            Figment,
            providers::{Format, Yaml},
        };

        let yaml = r#"
supertable:
  reader_threads: 3
  writer_threads: 5
  commit_threshold_size_mb: 7
"#;
        let cfg =
            Config::from_figment(Figment::new().merge(Yaml::string(yaml))).expect("parse config");

        let s = schema_with_vector(16);
        let opts = SupertableOptions::new(s, vec![fc("title")], vec![vc("emb", 16)])
            .expect("valid options")
            .apply_config(&cfg)
            .expect("apply_config");

        assert_eq!(opts.commit_threshold_size_mb, 7);
        assert_eq!(opts.reader_pool.current_num_threads(), 3);
        assert_eq!(opts.writer_pool.current_num_threads(), 5);
    }

    #[test]
    fn apply_config_sets_connection_memory_budget_from_config() {
        use figment::{
            Figment,
            providers::{Format, Yaml},
        };

        // A positive config value -> bounded budget, gated at 90%.
        let yaml = "memory:\n  connection_budget_bytes: 1000\n";
        let cfg =
            Config::from_figment(Figment::new().merge(Yaml::string(yaml))).expect("parse config");
        let opts = plain_opts().apply_config(&cfg).expect("apply_config");
        assert_eq!(opts.connection_memory_budget.limit(), Some(900));
    }

    #[test]
    fn apply_config_default_leaves_connection_memory_budget_measured() {
        // The shipped default (0) is measure-only.
        let cfg = Config::defaults().expect("embedded default");
        let opts = plain_opts().apply_config(&cfg).expect("apply_config");
        assert_eq!(opts.connection_memory_budget.limit(), None);
    }

    #[test]
    fn apply_config_auto_resolves_to_num_cpus_defaults() {
        // `auto` is the embedded default; verify resolution clamps
        // ≥ 1 and uses num_cpus-derived defaults.
        let cfg = Config::defaults().expect("embedded default");

        let s = schema_with_vector(16);
        let opts = SupertableOptions::new(s, vec![fc("title")], vec![vc("emb", 16)])
            .expect("valid options")
            .apply_config(&cfg)
            .expect("apply_config");

        let reader_default = num_cpus::get().max(1);
        let writer_default = default_writer_thread_count();
        assert_eq!(opts.reader_pool.current_num_threads(), reader_default);
        assert_eq!(opts.writer_pool.current_num_threads(), writer_default);
        assert_eq!(opts.commit_threshold_size_mb, 1024);
        assert_eq!(opts.id_column, "_id");
    }

    /// The default writer pool takes every core on a small host and leaves
    /// a fixed two on a bigger one: pinned at fixed points, so a change to
    /// the constant or the comparison fails here on any host.
    #[test]
    fn default_writer_threads_leave_two_cores_above_two() {
        for (cores, threads) in [(1, 1), (2, 2), (3, 1), (4, 2), (8, 6), (96, 94)] {
            assert_eq!(writer_threads_for(cores), threads, "{cores} cores");
        }
        assert_eq!(
            default_writer_thread_count(),
            writer_threads_for(num_cpus::get().max(1))
        );
    }

    #[test]
    fn debug_format_doesnt_explode() {
        let s = schema_with_vector(16);
        let opts = SupertableOptions::new(s, vec![fc("title")], vec![vc("emb", 16)])
            .expect("valid options");
        let s = format!("{:?}", opts);
        assert!(s.contains("SupertableOptions"));
        assert!(s.contains("_id"));
    }

    /// Helper: a minimal valid options instance (no FTS / vector) for
    /// exercising the builder methods that don't touch the schema.
    /// Field ids are a property of what the table stores, not of what the
    /// caller declared: the stored schemas carry them in field metadata, in
    /// declared order from 1, and the user-facing schema is returned exactly
    /// as it was given.
    #[test]
    fn stored_schemas_carry_field_ids_and_the_user_schema_does_not() {
        use crate::supertable::schema::{FieldId, field_id_of};
        let opts = plain_opts();
        for f in opts.table_schema.user_schema().fields() {
            assert_eq!(
                field_id_of(f),
                None,
                "user schema is unstamped: {}",
                f.name()
            );
        }
        let scalar = opts.table_schema.scalar_schema(&opts.id_column);
        assert_eq!(field_id_of(scalar.field(0)), Some(FieldId::ID_COLUMN));
        for (i, f) in scalar.fields().iter().skip(1).enumerate() {
            assert_eq!(
                field_id_of(f),
                Some(FieldId(i as u32 + 1)),
                "column {}",
                f.name()
            );
        }
        let effective = opts.table_schema.effective_schema(&opts.id_column);
        assert_eq!(field_id_of(effective.field(0)), Some(FieldId::ID_COLUMN));
        assert_eq!(field_id_of(effective.field(1)), Some(FieldId(1)));
        assert_eq!(builder_options_for(&opts.table_schema, &opts).schema_id, 1);
    }

    fn plain_opts() -> SupertableOptions {
        let s = Arc::new(Schema::new(vec![Field::new(
            "category",
            DataType::Utf8,
            false,
        )]));
        SupertableOptions::new(s, vec![], vec![]).expect("valid options")
    }

    #[test]
    fn consistency_default_is_bounded_staleness_one_sec() {
        assert_eq!(
            Consistency::default(),
            Consistency::BoundedStaleness(Duration::from_secs(DEFAULT_READ_STALENESS_SECS))
        );
    }

    #[test]
    fn new_sets_documented_defaults() {
        let opts = plain_opts();
        assert!(opts.prepopulate_cache_on_commit);
        assert_eq!(opts.crc_verification, CrcVerification::Auto);
        assert!(opts.storage.is_none());
        assert!(opts.disk_cache.is_none());
        assert!(opts.memory_budget_bytes.is_none());
        assert!(opts.partition_strategy.is_none());
        assert_eq!(
            opts.target_superfiles_per_part,
            DEFAULT_TARGET_SUPERFILES_PER_PART
        );
        assert_eq!(
            opts.part_size_threshold_bytes,
            DEFAULT_PART_SIZE_THRESHOLD_BYTES
        );
        assert_eq!(
            opts.eager_load_threshold_parts,
            DEFAULT_EAGER_LOAD_THRESHOLD_PARTS
        );
        assert_eq!(opts.max_commit_retries, DEFAULT_MAX_COMMIT_RETRIES);
        assert_eq!(
            opts.commit_threshold_size_mb,
            DEFAULT_COMMIT_THRESHOLD_SIZE_MB
        );
        assert_eq!(
            opts.put_multipart_threshold_bytes,
            DEFAULT_PUT_MULTIPART_THRESHOLD_BYTES
        );
        assert_eq!(opts.read_consistency, Consistency::default());
    }

    #[test]
    fn effective_partition_strategy_defaults_to_ingestion_time() {
        let opts = plain_opts();
        match opts.effective_partition_strategy() {
            PartitionStrategy::IngestionTime { granularity_secs } => {
                assert_eq!(granularity_secs, 86_400);
            }
            other => panic!("expected IngestionTime with 1-day granularity, got {other:?}"),
        }
    }

    #[test]
    fn effective_partition_strategy_returns_configured_strategy() {
        let strat = PartitionStrategy::Hash {
            column: "category".into(),
            n_buckets: 64,
        };
        let opts = plain_opts().with_partition_strategy(strat.clone());
        assert_eq!(opts.effective_partition_strategy(), strat);
    }

    /// Bytes of the decoded-column cache the keep tests hand a table.
    const DECODED_COLUMN_TEST_BYTES: usize = 1 << 20;

    #[test]
    fn keeping_only_metadata_bypasses_the_decoded_columns() {
        // Options with a decoded-column cache:
        //  - keeping everything, the cache stays;
        //  - keeping only metadata, the table keeps none, whatever the process holds.
        // This test pins the bypass: the process's cache serves other tables, so a table keeping
        // only metadata must not use it.
        let with_cache = || {
            let mut opts = plain_opts();
            opts.decoded_columns =
                Some(Arc::new(DecodedColumnCache::new(DECODED_COLUMN_TEST_BYTES)));
            opts
        };
        let all = with_cache().with_keep_between_queries(KeepBetweenQueries::All);
        assert!(all.decoded_columns.is_some());
        assert_eq!(all.keep_between_queries, KeepBetweenQueries::All);
        let metadata = with_cache().with_keep_between_queries(KeepBetweenQueries::Metadata);
        assert!(metadata.decoded_columns.is_none());
        assert_eq!(metadata.keep_between_queries, KeepBetweenQueries::Metadata);
    }

    #[test]
    fn scalar_threshold_builders_set_their_fields() {
        let opts = plain_opts()
            .with_target_superfiles_per_part(42)
            .with_part_size_threshold_bytes(4096)
            .with_eager_load_threshold(0)
            .with_max_commit_retries(99)
            .with_commit_threshold_size_mb(7)
            .with_put_multipart_threshold_bytes(1)
            .with_memory_budget(1 << 30)
            .with_cache_prepopulation(false)
            .with_verify_crc_on_open(false);
        assert_eq!(opts.target_superfiles_per_part, 42);
        assert_eq!(opts.part_size_threshold_bytes, 4096);
        assert_eq!(opts.eager_load_threshold_parts, 0);
        assert_eq!(opts.max_commit_retries, 99);
        assert_eq!(opts.commit_threshold_size_mb, 7);
        assert_eq!(opts.put_multipart_threshold_bytes, 1);
        assert_eq!(opts.memory_budget_bytes, Some(1 << 30));
        assert!(!opts.prepopulate_cache_on_commit);
        assert_eq!(opts.crc_verification, CrcVerification::Never);
    }

    #[test]
    fn with_read_consistency_overrides_default() {
        let opts = plain_opts().with_read_consistency(Consistency::Strong);
        assert_eq!(opts.read_consistency, Consistency::Strong);
        let opts = opts.with_read_consistency(Consistency::Snapshot);
        assert_eq!(opts.read_consistency, Consistency::Snapshot);
    }

    #[test]
    fn with_reader_and_writer_pool_override_pools() {
        let reader = Arc::new(
            ThreadPoolBuilder::new()
                .num_threads(2)
                .build()
                .expect("reader pool"),
        );
        let writer = Arc::new(
            ThreadPoolBuilder::new()
                .num_threads(3)
                .build()
                .expect("writer pool"),
        );
        let opts = plain_opts()
            .with_reader_pool(Arc::clone(&reader))
            .with_writer_pool(Arc::clone(&writer));
        assert_eq!(opts.reader_pool.current_num_threads(), 2);
        assert_eq!(opts.writer_pool.current_num_threads(), 3);
        assert!(Arc::ptr_eq(&opts.reader_pool, &reader));
        assert!(Arc::ptr_eq(&opts.writer_pool, &writer));
    }

    #[test]
    fn with_store_replaces_default_store() {
        let store: Arc<dyn SuperfileReaderCache> = Arc::new(InMemoryReaderCache::new());
        let opts = plain_opts().with_store(Arc::clone(&store));
        // The Arc held by opts is the one we passed in.
        let opts_store: Arc<dyn SuperfileReaderCache> = Arc::clone(&opts.store);
        assert!(Arc::ptr_eq(&opts_store, &store));
    }

    #[test]
    fn with_storage_attaches_provider() {
        let dir = env::temp_dir().join(format!("infino-opts-test-{}", Uuid::new_v4()));
        fs::create_dir_all(&dir).expect("mkdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(&dir).expect("provider"));
        let opts = plain_opts().with_storage(storage);
        assert!(opts.storage.is_some());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn superfile_open_options_track_the_crc_policy() {
        // The default is `Auto`, which verifies where bytes arrive rather
        // than at an open, so the open options it produces verify nothing.
        let opts = plain_opts();
        assert_eq!(opts.crc_verification, CrcVerification::Auto);
        assert!(!opts.superfile_open_options().verify_crc);

        // The boolean builder still means what it meant: `true` asks for
        // verification and gets the strict policy, not the default.
        let strict = plain_opts().with_verify_crc_on_open(true);
        assert_eq!(strict.crc_verification, CrcVerification::Always);
        assert!(strict.superfile_open_options().verify_crc);

        let off = plain_opts().with_verify_crc_on_open(false);
        assert_eq!(off.crc_verification, CrcVerification::Never);
        assert!(!off.superfile_open_options().verify_crc);
    }

    #[test]
    fn builder_options_use_scalar_schema_and_id_column() {
        let s = schema_with_vector(16);
        let opts = SupertableOptions::new(s, vec![fc("title")], vec![vc("emb", 16)])
            .expect("valid options");
        let bo = builder_options_for(&opts.table_schema, &opts);
        // builder_options carries the scalar-only schema (vectors
        // dropped, id prepended) and the same id column + role configs.
        let names: Vec<_> = bo
            .schema
            .fields()
            .iter()
            .map(|f| f.name().as_str())
            .collect();
        assert_eq!(names, vec!["_id", "title"]);
        assert_eq!(bo.id_column, "_id");
        assert_eq!(bo.fts_columns.len(), 1);
        assert_eq!(bo.vector_columns.len(), 1);
    }

    /// `supertable.sql_layout` sets a table with no index's row groups and
    /// each column's codec by its kind; a table with an index keeps the
    /// defaults; a codec Parquet doesn't name, or a row group outside its
    /// bounds, is
    /// refused.
    #[test]
    fn a_sql_layout_lays_out_tables_with_no_index_only() {
        let settings = SqlLayoutSettings {
            row_group_rows: Some(LAYOUT_ROW_GROUP_ROWS),
            numeric_compression: Some("lz4_raw".to_owned()),
            string_compression: Some("zstd(1)".to_owned()),
            bloom_filters: Some(true),
        };
        let layout = SqlLayout::from_settings(&settings).expect("layout");
        let schema = Arc::new(Schema::new(vec![
            Field::new("title", DataType::LargeUtf8, true),
            Field::new("n", DataType::Int64, true),
        ]));

        let mut plain =
            SupertableOptions::new(Arc::clone(&schema), vec![], vec![]).expect("options");
        plain.sql_layout = layout.clone();
        let bo = builder_options_for(&plain.table_schema, &plain);
        assert_eq!(bo.row_group_size, LAYOUT_ROW_GROUP_ROWS);
        assert!(bo.bloom_filters);
        let codecs: HashMap<String, Compression> = bo.column_compression.into_iter().collect();
        assert_eq!(codecs.get("n"), Some(&Compression::LZ4_RAW));
        assert_eq!(
            codecs.get("title"),
            Some(&Compression::ZSTD(ZstdLevel::try_new(1).expect("level")))
        );

        let mut indexed =
            SupertableOptions::new(schema, vec![fc("title")], vec![]).expect("options");
        indexed.sql_layout = layout;
        let bo = builder_options_for(&indexed.table_schema, &indexed);
        assert_ne!(bo.row_group_size, LAYOUT_ROW_GROUP_ROWS);
        assert!(bo.column_compression.is_empty());
        assert!(!bo.bloom_filters);

        for bad in [
            SqlLayoutSettings {
                numeric_compression: Some("gzip-ish".to_owned()),
                ..SqlLayoutSettings::default()
            },
            SqlLayoutSettings {
                string_compression: Some("lzo".to_owned()),
                ..SqlLayoutSettings::default()
            },
            SqlLayoutSettings {
                row_group_rows: Some(0),
                ..SqlLayoutSettings::default()
            },
            SqlLayoutSettings {
                row_group_rows: Some(SQL_LAYOUT_MAX_ROW_GROUP_ROWS + 1),
                ..SqlLayoutSettings::default()
            },
        ] {
            let error = SqlLayout::from_settings(&bad).expect_err("a bad layout");
            assert!(!error.to_string().contains("Parquet"), "{error}");
        }
    }

    /// A layout the configuration names that no table could be written in
    /// fails the table's options, as a configuration error.
    #[test]
    fn apply_config_refuses_a_codec_no_table_is_written_in() {
        let yaml = r#"
supertable:
  sql_layout:
    numeric_compression: lzo
"#;
        let cfg =
            Config::from_figment(Figment::new().merge(Yaml::string(yaml))).expect("parse config");
        let error = plain_opts().apply_config(&cfg).expect_err("lzo");
        assert!(matches!(error, BuildError::SqlLayout(_)), "{error}");
        assert!(matches!(InfinoError::from(error), InfinoError::Config(_)));
    }

    #[test]
    fn apply_config_overrides_id_column_when_no_collision() {
        use figment::{
            Figment,
            providers::{Format, Yaml},
        };

        let yaml = r#"
supertable:
  id_column: row_pk
"#;
        let cfg =
            Config::from_figment(Figment::new().merge(Yaml::string(yaml))).expect("parse config");
        let opts = plain_opts().apply_config(&cfg).expect("apply_config");
        assert_eq!(opts.id_column, "row_pk");
    }

    #[test]
    fn apply_config_rejects_id_column_that_collides_with_schema() {
        use figment::{
            Figment,
            providers::{Format, Yaml},
        };

        // Config id column collides with the user-schema field
        // `category`.
        let yaml = r#"
supertable:
  id_column: category
"#;
        let cfg =
            Config::from_figment(Figment::new().merge(Yaml::string(yaml))).expect("parse config");
        let err = plain_opts().apply_config(&cfg).expect_err("collision");
        assert!(matches!(err, BuildError::IdColumnReserved(c) if c == "category"));
    }

    #[test]
    fn apply_config_with_none_backend_leaves_storage_unattached() {
        // Default config has storage.backend = none → no storage /
        // disk cache attached, exercising the early-return arm of
        // apply_storage_config.
        let cfg = Config::defaults().expect("defaults");
        let opts = plain_opts().apply_config(&cfg).expect("apply_config");
        assert!(opts.storage.is_none());
        assert!(opts.disk_cache.is_none());
    }

    #[test]
    fn with_disk_cache_attaches_cache() {
        use crate::supertable::reader_cache::{DiskCacheConfig, DiskCacheStore, LruPolicy};

        let dir = env::temp_dir().join(format!("infino-opts-dc-{}", Uuid::new_v4()));
        fs::create_dir_all(&dir).expect("mkdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(&dir).expect("provider"));
        let cache = DiskCacheStore::new_unpinned(
            Arc::clone(&storage),
            DiskCacheConfig {
                cache_root: dir.join("cache"),
                mmap_cold_threshold_secs: 0,
                eviction: Box::new(LruPolicy::new()),
                ..Default::default()
            },
        )
        .expect("disk cache");

        let opts = plain_opts().with_storage(storage).with_disk_cache(cache);
        assert!(opts.disk_cache.is_some());
        assert!(opts.storage.is_some());
        let _ = fs::remove_dir_all(&dir);
    }

    /// A build for a table with a disk cache is given the cache's scratch
    /// folder, which exists; a table without one names no folder.
    #[test]
    fn builder_options_name_the_scratch_folder_of_a_table_with_a_disk_cache() {
        let dir = TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path().join("store")).expect("provider"));
        let cache = DiskCacheStore::new_unpinned(
            Arc::clone(&storage),
            DiskCacheConfig {
                cache_root: dir.path().join("cache"),
                ..Default::default()
            },
        )
        .expect("disk cache");

        let without = plain_opts().with_storage(storage);
        assert_eq!(
            builder_options_for(&without.table_schema, &without).scratch,
            None
        );

        let with = without.with_disk_cache(cache);
        let scratch = builder_options_for(&with.table_schema, &with)
            .scratch
            .expect("a scratch folder");
        assert_eq!(scratch, with.scratch_dir());
        assert!(scratch.starts_with(dir.path().join("cache")));
        assert!(scratch.is_dir(), "the folder exists before a build uses it");
    }

    #[test]
    fn apply_config_attaches_local_fs_storage() {
        use figment::{
            Figment,
            providers::{Format, Yaml},
        };

        // `storage.backend = local_fs` with a local_root exercises
        // the LocalFs arm of apply_storage_config; no disk_cache_root
        // means the cache stays unattached.
        let dir = env::temp_dir().join(format!("infino-opts-localfs-{}", Uuid::new_v4()));
        fs::create_dir_all(&dir).expect("mkdir");
        let yaml = format!(
            "storage:\n  backend: local_fs\n  local_root: {}\n",
            dir.display()
        );
        let cfg =
            Config::from_figment(Figment::new().merge(Yaml::string(&yaml))).expect("parse config");
        let opts = plain_opts().apply_config(&cfg).expect("apply_config");
        assert!(opts.storage.is_some(), "local_fs backend attaches storage");
        assert!(
            opts.disk_cache.is_none(),
            "no disk_cache_root ⇒ no cache attached"
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn apply_config_local_fs_with_disk_cache_root_attaches_both() {
        use figment::{
            Figment,
            providers::{Format, Yaml},
        };

        // local_fs backend + a disk_cache_root drives the disk-cache
        // construction branch of apply_storage_config (cold-fetch
        // mode mapping, DiskCacheConfig build, new_unpinned).
        let dir = env::temp_dir().join(format!("infino-opts-dcroot-{}", Uuid::new_v4()));
        let cache_root = dir.join("cache");
        fs::create_dir_all(&dir).expect("mkdir");
        let yaml = format!(
            "storage:\n  backend: local_fs\n  local_root: {}\n  disk_cache_root: {}\n",
            dir.display(),
            cache_root.display()
        );
        let cfg =
            Config::from_figment(Figment::new().merge(Yaml::string(&yaml))).expect("parse config");
        let opts = plain_opts().apply_config(&cfg).expect("apply_config");
        assert!(opts.storage.is_some());
        let cache = opts
            .disk_cache
            .as_ref()
            .expect("disk_cache_root ⇒ cache attached");
        assert!(
            cache
                .fill_memory_budget()
                .is_some_and(|budget| Arc::ptr_eq(budget, &opts.connection_memory_budget)),
            "the cache's downloads charge the budget the config set"
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn apply_config_disk_cache_root_with_range_only_is_rejected() {
        use figment::{
            Figment,
            providers::{Format, Yaml},
        };

        let dir = env::temp_dir().join(format!("infino-opts-ro-cfg-{}", Uuid::new_v4()));
        let cache_root = dir.join("cache");
        fs::create_dir_all(&dir).expect("mkdir");
        let yaml = format!(
            "storage:\n  backend: local_fs\n  local_root: {}\n  disk_cache_root: {}\n  cold_fetch_mode: range_only\n",
            dir.display(),
            cache_root.display()
        );
        let cfg =
            Config::from_figment(Figment::new().merge(Yaml::string(&yaml))).expect("parse config");
        let err = plain_opts()
            .apply_config(&cfg)
            .expect_err("range_only + disk_cache_root must be rejected");
        assert!(
            matches!(err, BuildError::Store(_)),
            "expected BuildError::Store, got: {err:?}"
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn apply_config_local_fs_without_root_is_rejected() {
        use figment::{
            Figment,
            providers::{Format, Yaml},
        };

        // local_fs backend but no local_root → the typed Store error
        // arm of apply_storage_config.
        let yaml = "storage:\n  backend: local_fs\n";
        let cfg =
            Config::from_figment(Figment::new().merge(Yaml::string(yaml))).expect("parse config");
        let err = plain_opts()
            .apply_config(&cfg)
            .expect_err("missing local_root");
        assert!(matches!(err, BuildError::Store(_)), "{err:?}");
    }

    #[test]
    fn apply_config_attaches_s3_storage_from_bucket() {
        use figment::{
            Figment,
            providers::{Format, Yaml},
        };

        // `storage.backend = s3` with a bucket drives the S3 arm of
        // apply_storage_config. `S3StorageProvider::new` only builds a
        // client object from the AWS credential chain — it makes no
        // network call — so the arm is exercised offline.
        let yaml = "storage:\n  backend: s3\n  bucket: example-bucket\n  prefix: tbl/example\n";
        let cfg =
            Config::from_figment(Figment::new().merge(Yaml::string(yaml))).expect("parse config");
        let opts = plain_opts().apply_config(&cfg).expect("apply_config");
        assert!(opts.storage.is_some(), "s3 backend attaches storage");
        assert!(
            opts.disk_cache.is_none(),
            "no disk_cache_root ⇒ no cache attached"
        );
    }

    #[test]
    fn apply_config_s3_without_bucket_is_rejected() {
        use figment::{
            Figment,
            providers::{Format, Yaml},
        };

        // s3 backend but no bucket → the typed Store error arm of
        // apply_storage_config.
        let yaml = "storage:\n  backend: s3\n";
        let cfg =
            Config::from_figment(Figment::new().merge(Yaml::string(yaml))).expect("parse config");
        let err = plain_opts().apply_config(&cfg).expect_err("missing bucket");
        assert!(matches!(err, BuildError::Store(_)), "{err:?}");
    }

    #[test]
    fn apply_config_azure_without_bucket_is_rejected() {
        use figment::{
            Figment,
            providers::{Format, Yaml},
        };

        // azure backend but no container → the typed Store error arm
        // of apply_storage_config.
        let yaml = "storage:\n  backend: azure\n";
        let cfg =
            Config::from_figment(Figment::new().merge(Yaml::string(yaml))).expect("parse config");
        let err = plain_opts()
            .apply_config(&cfg)
            .expect_err("missing container");
        assert!(matches!(err, BuildError::Store(_)), "{err:?}");
    }
}
