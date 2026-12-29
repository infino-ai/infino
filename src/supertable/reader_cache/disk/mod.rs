// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! [`DiskCacheStore`] — Tier 1 cache wrapping a [`StorageProvider`] with parallel cold-fetch and LRU
//! eviction. Split across sibling files: `read` (open a superfile), `fetch` (cold-fetch it in), `budget`
//! (reserve and evict), `block_writers` (the queue of block-file writes and index flushes, and the
//! writers that run them), `fill_wait` (when a background fill may download: its defer window, and
//! parking it until a query lets go of its file), `store_files` (the on-disk directory), and
//! `sources` (mmap).

use std::{
    collections::HashSet,
    fmt, fs,
    path::{Path, PathBuf},
    process,
    sync::{
        Arc, OnceLock, Weak,
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
    },
    thread,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use dashmap::DashMap;
use memmap2::Mmap;
use thiserror::Error;
use tokio::sync::{Notify, OnceCell, Semaphore};

use crate::{
    storage::{StorageError, StorageProvider},
    superfile::reader::SuperfileReader,
    supertable::{
        manifest::SuperfileUri,
        options::default_superfiles_in_flight,
        reader_cache::{
            block_source::BlockCachedSource,
            config::{ColdFetchMode, DiskCacheConfig},
            disk::{block_writers::BlockWriters, fill_wait::FillWaiters, scratch::scratch_root},
        },
    },
};

/// Fallback vector-subsection open-range length when the manifest
/// carries only a `(offset, len)` hint without explicit open ranges.
/// Enough bytes to parse the vector outer header; the reader then
/// discovers the rest.
const VECTOR_OPEN_HEADER_FALLBACK_BYTES: u64 = 32;

/// Fallback FTS open-range length under the same conditions as
/// [`VECTOR_OPEN_HEADER_FALLBACK_BYTES`]. Enough to parse the FTS
/// blob header.
const FTS_OPEN_HEADER_FALLBACK_BYTES: u64 = 48;

/// Poll cadence while waiting for another task to mmap-promote a
/// superfile. Short so the waiter picks up the promotion promptly
/// without busy-spinning.
const MMAP_PROMOTION_POLL_INTERVAL: Duration = Duration::from_millis(10);

/// Most bytes of fetched runs a store holds in memory before they are written to block files. Past
/// this, reads still get their bytes but don't cache them, so a slow disk costs refetches later,
/// not memory or query time.
pub(super) const WRITE_BEHIND_CAP_BYTES: u64 = 256 * 1024 * 1024;

/// Share of [`WRITE_BEHIND_CAP_BYTES`], in percent, that downloads ahead of reads may use. The
/// rest is left for reads' own downloads.
pub(super) const AHEAD_WRITE_BEHIND_PERCENT: u64 = 50;

/// Filename suffix for per-superfile sparse block-cache files.
const BLOCKS_FILE_SUFFIX: &str = ".blocks";

/// Filename suffix (appended after `.blocks`) for the persisted filled-block
/// index sidecar.
const BLOCKS_IDX_SUFFIX: &str = ".idx";

const BLOCKS_IDX_TMP_INFIX: &str = ".idx.tmp.";

/// How old an in-flight tempfile must be before the open-time scan reclaims it. A live cold
/// fetch's tempfile is seconds old, so one this stale can only be a crashed fetch's leftover;
/// deleting a live one would fail the owner's rename and cost it a retried fetch.
const TMP_RECLAIM_AGE: Duration = Duration::from_secs(15 * 60);

/// How long a failed background download waits before a read may start it again. Without it, a
/// file whose download keeps failing (its GETs fail, its bytes fail the check, the budget cannot
/// hold it) is downloaded again, whole, by every read.
const FAILED_FILL_RETRY_AFTER: Duration = Duration::from_secs(60);

/// Numbers each download's tempfile across every store in this process, see
/// [`DiskCacheStore::tmp_path`].
static NEXT_TMP: AtomicU64 = AtomicU64::new(0);

/// Process-global count of in-flight foreground queries. Used with
/// [`foreground_notify`] so a fill's `select!` wakes promptly when a query
/// begins and can re-check its per-URI pause condition; it is **not** a
/// process-wide pause signal (unrelated URI fills keep running).
static FOREGROUND_QUERIES: AtomicU64 = AtomicU64::new(0);
/// Wakes downloading background fills so they re-check per-URI quiescence when a
/// foreground query arrives. Fills not yet downloading wait in `fill_wait` instead.
static FOREGROUND_NOTIFY: OnceLock<Notify> = OnceLock::new();

fn foreground_notify() -> &'static Notify {
    FOREGROUND_NOTIFY.get_or_init(Notify::new)
}

/// RAII guard marking a foreground query in flight for its lifetime.
///
/// Entering the guard notifies downloading fills so a same-URI fill can pause
/// for lazy query reads. Unrelated URI fills are not paused by this guard —
/// only by that URI's own reader hold ([`DiskCacheStore::file_in_use`]).
pub struct ForegroundQueryGuard(());

impl ForegroundQueryGuard {
    pub fn enter() -> Self {
        FOREGROUND_QUERIES.fetch_add(1, Ordering::AcqRel);
        foreground_notify().notify_waiters();
        ForegroundQueryGuard(())
    }
}

impl Drop for ForegroundQueryGuard {
    fn drop(&mut self) {
        FOREGROUND_QUERIES.fetch_sub(1, Ordering::AcqRel);
        // Downloads re-check on the notify; a fill that already paused is woken by
        // its store's ticker once the reader is free (see `fill_wait`).
        foreground_notify().notify_waiters();
    }
}

/// `time` in microseconds since the unix epoch, 0 for a time before it.
pub(crate) fn unix_us(time: SystemTime) -> u64 {
    time.duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_micros() as u64)
}

/// File mtime in microseconds since the unix epoch, 0 if the filesystem has none.
fn file_mtime_us(meta: &fs::Metadata) -> u64 {
    meta.modified().map_or(0, unix_us)
}

/// When the file at `path` was created (its birth time) in microseconds since the unix epoch,
/// `None` with no file or on a filesystem that keeps no birth time. It is the local copy's birth,
/// not when the cache took it in: a rename keeps it, and a hard-linked copy keeps the build's.
fn created_at_us(path: &Path) -> Option<u64> {
    fs::metadata(path).ok()?.created().ok().map(unix_us)
}

/// Errors surfaced by [`DiskCacheStore::open_for_query`] and its sibling reader entry points.
#[derive(Debug, Error)]
pub enum DiskCacheError {
    #[error("storage error during cold fetch")]
    Storage(#[from] StorageError),
    #[error("local filesystem error: {0}")]
    Io(#[from] std::io::Error),
    #[error("superfile reader failed to open mmap'd bytes: {0}")]
    SuperfileOpen(String),
    /// The cached / freshly-fetched superfile bytes failed to
    /// parse. The source [`crate::superfile::ReadError`] chain is
    /// preserved so callers that want variant-level detail can
    /// match on it instead of a stringified message.
    #[error("superfile reader failed to open bytes: {0}")]
    SuperfileOpenRead(#[from] crate::superfile::ReadError),
    /// Eviction could not free enough space: every cached entry is pinned, or the incoming
    /// superfile alone exceeds the budget. Raised by whole-file reads (a `Load`, the hybrid
    /// fetch); [`DiskCacheStore::open_for_query`] degrades to an uncached range-only reader on it.
    /// A lazy open never raises it: past the budget it stays a lazy entry.
    #[error("disk cache budget exceeded with no eligible victims")]
    BudgetExceeded,
    /// The table's temp files beside the cache would take more than their share of the disk
    /// budget. Nothing is evicted for a charge that fails this way.
    #[error(
        "no room for {needed} more bytes of temp files: they hold {charged} of the {cap} bytes \
         the disk budget allows them"
    )]
    ScratchFull { needed: u64, charged: u64, cap: u64 },
    /// The memory budget is too small for a background download's first chunk, so the download
    /// stops before its first GET. If the chunk fits but queries hold the memory, it waits instead.
    #[error("memory budget share is too small for a background download's first chunk")]
    FillOverMemoryBudget,
    /// An invalid or conflicting configuration was supplied.
    #[error("config: {0}")]
    Config(String),
}

/// Live cache entry: the cached [`SuperfileReader`] plus the [`Residency`] that says where its
/// bytes currently live. Dropping the last `Arc<SuperfileReader>` (evicted, no in-flight query)
/// releases whatever backs it, whether that is a heap buffer, an mmap, or the block source.
///
/// In-flight queries pin the reader independently, so the cache can evict the entry and unlink the
/// file while a query still reads the mmapped bytes. POSIX keeps the mapping valid until the last
/// reference drops.
pub(crate) struct CachedEntry {
    reader: Arc<SuperfileReader>,
    residency: Residency,
    /// Bytes charged to the budget. Fixed at insertion for [`EntryAccounting::Eager`]; for
    /// [`EntryAccounting::SourceOwned`] it tracks the block source's live filled-bytes counter.
    size_bytes: Arc<AtomicU64>,
    /// Who releases `size_bytes` when the entry drops.
    accounting: EntryAccounting,
    last_access_us: AtomicU64,
    /// The footer and page index the reader keeps decoded, counted against the process budget
    /// (see [`heap`]) until the entry goes.
    heap: OnceLock<HeapReservation>,
}

/// Which tier of the cache's walk served an open. Returned beside the reader so a scan can say
/// how much of it was local, as counts, rather than tracing every file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OpenTier {
    /// The whole file was already mmapped or buffered in this process. No I/O.
    Memory,
    /// The whole file was on local disk from a prior run or a finished fill; mmapped, no GETs.
    Disk,
    /// A lazy reader was already open for the file; the read rides its block cache.
    Lazy,
    /// Nothing was local: opened against the object store.
    Source,
    /// Another caller's walk for the same file was in flight, and this open waited on it.
    Coalesced,
    /// The file could not be admitted to the cache (the hybrid fetch's whole-file download), so
    /// it is read uncached, range by range.
    Streamed,
}

/// What a read needs locally. It decides two things: whether a cached entry is a hit (a whole
/// file serves every intent, a lazy [`Residency::Paged`] entry serves `Stream` and `Warm` but not
/// `Load`), and how a miss is fetched.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReadIntent {
    /// Read ranges on demand through the block cache and never download the whole file. A whole
    /// file already on local disk is still used, since it costs no GETs. Vector search.
    Stream,
    /// Serve now from ranges, and download the whole file in the background toward a local mmap
    /// when the budget can hold it; otherwise the entry stays lazy, as a `Stream` read's does.
    /// FTS and SQL queries, and other non-vector reads.
    Warm,
    /// Download the whole file and mmap it before serving; a lazy entry is never enough. Every
    /// compaction input, user table or hidden index, since the merge reads all of it.
    Load,
}

/// Where a cached entry's bytes live. `Mapped` and `Buffered` hold the whole file; `Paged` holds
/// only the ranges read so far.
enum Residency {
    /// Whole superfile in an anonymous heap buffer, and the only copy. A background task writes it
    /// to disk and promotes it to [`Residency::Mapped`].
    Buffered,
    /// Superfile mmapped from the local cache file. `vector_source` is `Some` when the vector blob
    /// was left out of the file (vector search reads only a few clusters of it) and is served from
    /// the block cache instead. Parquet and FTS always come from the mmap.
    Mapped {
        mmap: Arc<Mmap>,
        vector_source: Option<Arc<BlockCachedSource>>,
    },
    /// Byte ranges fetched on demand from object storage and cached locally in blocks, until the
    /// file's [`BackgroundFill`] has downloaded the whole file.
    Paged {
        block_source: Arc<BlockCachedSource>,
    },
}

/// The background download of a whole file, one per file, kept in [`DiskCacheStore::fills`] and
/// not on the file's cache entry.
///
/// The cache drops lazy entries no query holds once it has more than the table's
/// `superfiles_in_flight`, and the next read opens the file again with a new entry. Tied to the
/// entry, the download would be thrown away and started over on every reopen. Kept by file:
///
/// ```text
///   Warm read          ─► registered, one per file ─► slot ─► reserves ─► downloads ─► lands
///   reopen             ─► finds it registered, starts nothing
///   cap drops entry    ─► the entry goes, the download goes on (kept while it downloads)
///   evict, erase, Load ─► cancelled: it stops at its next check and never lands
/// ```
///
/// It lands in the file's lazy entry, or, with no entry, on disk for the next read. A failed
/// download stays registered for [`FAILED_FILL_RETRY_AFTER`], so a file that cannot download is
/// not downloaded again by every read.
#[derive(Default)]
struct BackgroundFill {
    /// The file left the cache, or a Load downloads it itself. The download stops at its next
    /// check and never lands.
    cancelled: AtomicBool,
    /// The download holds a slot. Until it ends, the idle cap keeps the file's entry, so the
    /// entry's Warm reservation still covers the download.
    downloading: AtomicBool,
    /// What the download reserved for itself: the part of the file its entry did not reserve.
    reserved: AtomicU64,
    /// When the download failed, in [`DiskCacheStore::now_us`] time. A retry is a new download,
    /// so this is set at most once.
    failed_at_us: OnceLock<u64>,
    /// Raised when a pause starts waiting for the download's chunks in flight, so a test can act
    /// while it waits.
    #[cfg(test)]
    drain_entered: Notify,
}

impl BackgroundFill {
    fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Acquire)
    }

    /// Whether the download may land over `current`, what the file has cached (`None` for
    /// nothing): it was not cancelled, and no whole copy is cached already. The one rule for
    /// landing a download, checked again under the entry's lock when it lands.
    fn may_replace(&self, current: Option<&CachedEntry>) -> bool {
        !self.is_cancelled() && current.is_none_or(|entry| !entry.has_whole_file())
    }

    /// Whether a read at `now_us` may start the file's download again: this one failed at least
    /// [`FAILED_FILL_RETRY_AFTER`] ago. A running download is never replaced.
    fn may_retry(&self, now_us: u64) -> bool {
        self.failed_at_us.get().is_some_and(|&failed_at_us| {
            now_us.saturating_sub(failed_at_us) >= FAILED_FILL_RETRY_AFTER.as_micros() as u64
        })
    }
}

impl CachedEntry {
    /// Whether a query holds this entry's reader.
    fn held_by_query(&self) -> bool {
        Arc::strong_count(&self.reader) > 1
    }

    /// What this entry reserved for the whole file: its size when a Warm open reserved it
    /// (`Eager`), 0 when its block source reserves only the blocks it fills.
    fn whole_file_charge(&self) -> u64 {
        match self.accounting {
            EntryAccounting::Eager => self.size_bytes.load(Ordering::Acquire),
            EntryAccounting::SourceOwned => 0,
        }
    }

    /// The mmap when this entry is [`Residency::Mapped`], for the idle-page sweep's `madvise`.
    fn mmap(&self) -> Option<&Arc<Mmap>> {
        match &self.residency {
            Residency::Mapped { mmap, .. } => Some(mmap),
            _ => None,
        }
    }

    /// Whether the whole file is mmapped locally, so the hot path never reads object storage.
    fn is_mapped(&self) -> bool {
        matches!(self.residency, Residency::Mapped { .. })
    }

    /// Whether the whole file is local, [`Residency::Mapped`] or [`Residency::Buffered`], so reads
    /// need no GETs.
    fn has_whole_file(&self) -> bool {
        matches!(
            self.residency,
            Residency::Mapped { .. } | Residency::Buffered
        )
    }

    /// The live block source: a [`Residency::Paged`] entry's source, or the retained vector hole of
    /// a [`Residency::Mapped`] entry.
    fn block_source(&self) -> Option<&Arc<BlockCachedSource>> {
        match &self.residency {
            Residency::Paged { block_source, .. } => Some(block_source),
            Residency::Mapped { vector_source, .. } => vector_source.as_ref(),
            Residency::Buffered => None,
        }
    }

    /// Every byte this entry keeps charged: its own `size_bytes`, plus the blocks a retained vector
    /// source charges for itself.
    fn charged_bytes(&self) -> u64 {
        let own = self.size_bytes.load(Ordering::Acquire);
        match &self.residency {
            Residency::Mapped {
                vector_source: Some(source),
                ..
            } if source.owns_accounting() => {
                own + source.filled_bytes_handle().load(Ordering::Acquire)
            }
            _ => own,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EntryAccounting {
    /// Store-reserved entry; removal releases `size_bytes`.
    Eager,
    /// Block-source-reserved entry; source drop releases bytes.
    SourceOwned,
}

/// One in-flight walk for a URI: concurrent readers share the `OnceCell` and its result.
type Coordinator = Arc<OnceCell<Result<Arc<CachedEntry>, DiskCacheError>>>;

/// Snapshot of the disk cache's load. Surfaced via
/// [`DiskCacheStore::stats`] for the supertable's
/// observability hook and for tests that need to assert on
/// cache state.
#[derive(Debug, Clone, Default)]
pub struct CacheStats {
    pub n_entries: u64,
    pub current_bytes: u64,
    pub budget_bytes: u64,
    pub n_cold_fetches: u64,
    /// Reads served by adopting a cache file that was on disk but not yet indexed.
    pub n_disk_reuses: u64,
    pub n_evictions: u64,
    /// Cumulative count of entries `madvise(MADV_DONTNEED)`'d
    /// by the idle-threshold sweep thread. Includes individual
    /// `sweep_once()` invocations.
    pub n_madvise_calls: u64,
    /// Total count of entries dropped because GC deleted from objectstore.
    pub n_gc_drops: u64,
    /// Background downloads that failed because their file was gone from storage. A dropped
    /// table or a removed prefix does this, and logs no warning, so this count is where a file
    /// missing while its table still lists it shows up.
    pub n_fills_gone_from_storage: u64,
    /// Bytes of `current_bytes` charged for the table's temp files beside the cache.
    pub scratch_bytes: u64,
    /// Bytes charged for the table's metadata caches beside the cache.
    pub metadata_bytes: u64,
}

/// A cache file on disk that no entry holds: one found at open, a download no entry took, a copy
/// the metadata budget let go, or a block file. Its bytes already count against the budget.
#[derive(Debug, Clone, Copy)]
struct UnindexedFile {
    size_bytes: u64,
    /// File mtime in microseconds since the unix epoch; eviction drops the oldest first. mtime and
    /// not atime: relatime/noatime mounts make atime undependable, and for a file no read has
    /// opened the two match anyway, so oldest-mtime is oldest-copy, the likeliest dead one. Reads
    /// move a `.blocks` file's mtime to within a minute of the last read, so a restart ranks it
    /// the same, even after a crash. A copy the metadata budget let go records its last use here;
    /// its file's mtime stays its download's.
    mtime_us: u64,
    /// For a copy the metadata budget let go, its entry's last use on this store's clock: it was
    /// in use, so eviction ranks it with the opened entries rather than first. `None` for every
    /// other file.
    released_us: Option<u64>,
}

/// Pulls superfile bytes through a [`StorageProvider`] and caches them locally as mmap-backed
/// `SuperfileReader`s. Construction is sync; the reads ([`Self::open_for_query`] and its siblings)
/// are async, since a miss fetches through the provider's async interface.
pub struct DiskCacheStore {
    storage: Arc<dyn StorageProvider>,
    config: DiskCacheConfig,
    /// This store's folder of temporary files, see
    /// [`Self::run_scratch_dir`].
    run_scratch: RunScratch,
    started_at: Instant,
    cached: DashMap<SuperfileUri, Arc<CachedEntry>>,
    /// One in-flight walk per URI (tiers 2 to 4). The first caller to miss creates the cell and
    /// runs the walk; later callers await it. Removed once the walk settles.
    coordinators: DashMap<SuperfileUri, Coordinator>,
    /// Files on disk that no read has opened yet. Filled by `scan_cache_root`, drained by reuse or eviction.
    unindexed: DashMap<SuperfileUri, UnindexedFile>,
    block_files: DashMap<SuperfileUri, UnindexedFile>,
    current_bytes: AtomicU64,
    /// Bytes of fetched runs handed to the block-file writers and not written yet. Past
    /// [`WRITE_BEHIND_CAP_BYTES`] a read's run is not cached, so a slow disk limits memory, not
    /// queries.
    write_behind_bytes: AtomicU64,
    /// Room reserved by downloads ahead of reads that are still downloading; see
    /// [`Self::try_reserve_ahead`].
    ahead_bytes: AtomicU64,
    /// Block-file writes and index flushes not started yet, and the writers that run them.
    block_writers: BlockWriters,
    /// Disk budget in bytes, from `config.disk_budget_bytes`.
    budget_bytes: AtomicU64,
    /// Lazy entries no query holds kept past a cold open; see
    /// [`Self::release_unheld_lazy_entries_over_cap`]. The table's
    /// `superfiles_in_flight`, set through [`Self::set_lazy_entry_cap`].
    lazy_entry_cap: AtomicUsize,
    /// One-shot latch so an explicit budget smaller than the table
    /// footprint warns once, not on every reconcile.
    budget_warned: AtomicBool,
    /// Bytes charged to the budget for the table's metadata caches beside the cache (see
    /// [`Self::charge_metadata`]). Counted in `current_bytes`.
    metadata_bytes: AtomicU64,
    /// Bytes charged to the budget for the table's temp files beside the cache (see
    /// [`ScratchCharge`]), parked ones included. Counted in `current_bytes`.
    scratch_bytes: AtomicU64,
    /// Charged bytes of temp files left on disk with nothing running that owns them, by the
    /// folder holding them; see [`ScratchCharge::park`].
    parked_scratch: DashMap<PathBuf, u64>,
    n_cold_fetches: AtomicU64,
    n_disk_reuses: AtomicU64,
    n_evictions: AtomicU64,
    n_gc_drops: AtomicU64,
    /// See [`CacheStats::n_fills_gone_from_storage`].
    n_fills_gone_from_storage: AtomicU64,
    n_madvise_calls: AtomicU64,
    /// Number of callers explicitly waiting for lazy background
    /// promotion. A waiter means promotion is now latency-critical,
    /// so the background task may start even if a lazy reader Arc is
    /// still held by the waiter.
    n_promotion_waiters: AtomicU64,
    /// Callback for "which URIs are currently pinned" — feeds
    /// the eviction policy.
    ///
    /// Interior mutability lets the supertable install a
    /// `Weak<SupertableInner>`-based closure after the cache
    /// is constructed and stashed in `SupertableOptions`.
    /// The closure can be swapped at any
    /// time via [`Self::set_pinned_fn`]; eviction loops
    /// clone the current `Arc<dyn Fn>` out from under the
    /// mutex and invoke it lock-free, so the mutex is held
    /// only for the Arc bump.
    pinned_fn: std::sync::Mutex<Arc<dyn Fn() -> HashSet<SuperfileUri> + Send + Sync>>,
    /// The tables whose files this store caches. Eviction asks them which files they still name.
    live_tables: LiveTables,
    /// Global cap on concurrent background full-superfile fills.
    prefetch_semaphore: Arc<Semaphore>,
    /// Background fills waiting for memory to start, at most one per download slot; the rest
    /// queue here in order without polling.
    fill_memory_waiters: Arc<Semaphore>,
    /// Background fills waiting for a query to let go of their file.
    fill_waiters: FillWaiters,
    /// Each file's background download, running or failed (see [`BackgroundFill`]). A cancelled
    /// one is removed at once, and may still be winding down.
    ///
    /// Lock order: `cached` before `fills`, never the reverse. Removing an entry cancels its
    /// download under the entry's lock.
    fills: DashMap<SuperfileUri, Arc<BackgroundFill>>,
    /// Download tasks still running, cancelled ones included; what `wait_until_fills_settled`
    /// waits for.
    fills_running: AtomicUsize,
    /// Times a download waiting to start has checked for memory.
    #[cfg(test)]
    fill_memory_checks: AtomicUsize,
    /// A test's own budget for decoded metadata, in place of the process's.
    #[cfg(test)]
    heap_budget: OnceLock<&'static HeapBudget>,
}

impl fmt::Debug for DiskCacheStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DiskCacheStore")
            .field("cache_root", &self.config.cache_root)
            .field("budget_bytes", &self.disk_budget_bytes())
            .field("current_bytes", &self.current_bytes.load(Ordering::Acquire))
            .field("n_entries", &self.cached.len())
            .field(
                "n_cold_fetches",
                &self.n_cold_fetches.load(Ordering::Acquire),
            )
            .finish()
    }
}

pub(super) mod block_writers;
mod budget;
mod fetch;
mod fill_wait;
mod heap;
mod live;
mod read;
mod scratch;
mod sources;
mod store_files;

pub(crate) use budget::{Reservation, ScratchCharge, ScratchRoom};
pub(crate) use fetch::{
    open_batch_inline, open_batch_overlay, skip_background_fill, vector_blob_range,
};
#[cfg(feature = "test-helpers")]
pub use heap::free_elsewhere;
pub(crate) use heap::{CachedSessions, HeapBudget, HeapReservation, RunCharge};
pub(crate) use live::{CachedAheadOfCommit, LiveSuperfiles};
use live::{LiveSets, LiveTables};
pub(crate) use scratch::RunScratch;
pub(crate) use sources::{
    ArcMmapOwner, advise_not_resident, give_back_temp_file_charge, mmap_charged_temp_file_bytes,
    mmap_readonly_bytes, mmap_temp_file_bytes, release_temp_file, restore_temp_file_charge,
    temp_file_behind,
};

impl DiskCacheStore {
    /// Where the table keeps work a later process resumes (a drain's
    /// spill): beside the cache, on the disk sized for the table. Made on
    /// each call, so it is there after the cache folder was cleared under an
    /// open table.
    pub(crate) fn scratch_root(&self) -> PathBuf {
        let dir = scratch_root(&self.config.cache_root);
        let _ = fs::create_dir_all(&dir);
        dir
    }

    /// Where this store's builds keep the temporary files that are of no
    /// use once the process exits: its own folder under
    /// [`Self::scratch_root`], which the next store to open removes if this
    /// process dies with it.
    pub(crate) fn run_scratch_dir(&self) -> PathBuf {
        self.run_scratch.dir()
    }

    /// Whether this cache's checksum policy verifies a superfile a merge
    /// maps where it lies: the answer [`store_files::adoption_verifies`]
    /// gives a `Load` the cache adopts.
    pub(crate) fn verifies_on_load(&self) -> bool {
        store_files::adoption_verifies(&self.config, ReadIntent::Load)
    }

    /// Construct a new disk cache rooted at `config.cache_root`
    /// (created if absent) backed by `storage`. `pinned_fn`
    /// returns the currently-pinned URI set on each eviction
    /// invocation — pass a `HashSet::new`-returning closure
    /// for the "nothing pinned" case (tests / standalone).
    pub fn new(
        storage: Arc<dyn StorageProvider>,
        config: DiskCacheConfig,
        pinned_fn: Arc<dyn Fn() -> HashSet<SuperfileUri> + Send + Sync>,
    ) -> Result<Arc<Self>, DiskCacheError> {
        if config.cold_fetch_mode == ColdFetchMode::RangeOnly {
            return Err(DiskCacheError::Config(
                "range_only does not currently use a disk cache; \
                 omit cache_dir or choose a different cold_fetch_mode"
                    .into(),
            ));
        }
        fs::create_dir_all(&config.cache_root)?;
        let run_scratch = RunScratch::open(&scratch_root(&config.cache_root))?;
        let threshold_secs = config.mmap_cold_threshold_secs;
        let interval_secs = config.mmap_sweep_interval_secs.max(1);
        let configured_budget = config.disk_budget_bytes;
        let prefetch_semaphore = Arc::new(Semaphore::new(config.prefetch_concurrency.max(1)));
        let fill_memory_waiters = Arc::new(Semaphore::new(config.prefetch_concurrency.max(1)));
        let store = Arc::new(Self {
            storage,
            config,
            run_scratch,
            started_at: Instant::now(),
            cached: DashMap::new(),
            coordinators: DashMap::new(),
            unindexed: DashMap::new(),
            block_files: DashMap::new(),
            current_bytes: AtomicU64::new(0),
            write_behind_bytes: AtomicU64::new(0),
            ahead_bytes: AtomicU64::new(0),
            block_writers: BlockWriters::default(),
            budget_bytes: AtomicU64::new(configured_budget),
            lazy_entry_cap: AtomicUsize::new(default_superfiles_in_flight()),
            budget_warned: AtomicBool::new(false),
            metadata_bytes: AtomicU64::new(0),
            scratch_bytes: AtomicU64::new(0),
            parked_scratch: DashMap::new(),
            n_cold_fetches: AtomicU64::new(0),
            n_disk_reuses: AtomicU64::new(0),
            n_evictions: AtomicU64::new(0),
            n_gc_drops: AtomicU64::new(0),
            n_fills_gone_from_storage: AtomicU64::new(0),
            n_madvise_calls: AtomicU64::new(0),
            n_promotion_waiters: AtomicU64::new(0),
            pinned_fn: std::sync::Mutex::new(pinned_fn),
            live_tables: LiveTables::default(),
            prefetch_semaphore,
            fill_memory_waiters,
            fill_waiters: FillWaiters::default(),
            fills: DashMap::new(),
            fills_running: AtomicUsize::new(0),
            #[cfg(test)]
            fill_memory_checks: AtomicUsize::new(0),
            #[cfg(test)]
            heap_budget: OnceLock::new(),
        });

        // Record what is already on disk so the budget is correct from the start. Files are opened
        // lazily, by the reads that need them.
        store.scan_cache_root();

        // Idle-threshold sweep thread. Library-not-service
        // shape: holds a Weak<Self> and exits naturally when the last Arc
        // drops (no explicit shutdown signal needed; `Drop
        // for DiskCacheStore` is the visible exit).
        //
        // `std::thread::spawn` rather than `tokio::spawn` —
        // the sweep is a sync `madvise` syscall over a short
        // list of mmaps, doesn't need an async runtime, and
        // works even for embedders that haven't installed a
        // Tokio runtime on the calling thread.
        if threshold_secs > 0 {
            let weak = Arc::downgrade(&store);
            let _ = thread::Builder::new()
                .name("infino-disk-cache-sweep".into())
                .spawn(move || {
                    loop {
                        thread::sleep(Duration::from_secs(interval_secs));
                        match weak.upgrade() {
                            None => break,
                            Some(strong) => {
                                strong.sweep_once();
                            }
                        }
                    }
                });
            // Drop the JoinHandle — the thread runs to natural
            // exit when the Weak upgrade fails. Tests + drop
            // both finalize cleanly because the OS reclaims
            // the thread on process exit; explicit join isn't
            // required for correctness.
        }

        store.register_heap();
        Ok(store)
    }

    /// Construct with a "nothing pinned" callback. Useful for
    /// tests and standalone-cache use.
    pub fn new_unpinned(
        storage: Arc<dyn StorageProvider>,
        config: DiskCacheConfig,
    ) -> Result<Arc<Self>, DiskCacheError> {
        Self::new(storage, config, Arc::new(HashSet::new))
    }

    /// Storage used for cold fetch when the caller does not override it.
    pub(crate) fn resolve_storage(
        &self,
        storage: Option<&Arc<dyn StorageProvider>>,
    ) -> Arc<dyn StorageProvider> {
        storage
            .map(Arc::clone)
            .unwrap_or_else(|| Arc::clone(&self.storage))
    }

    /// Snapshot of the cache's load. Cheap; reads atomics +
    /// a `DashMap::len` (which itself is `O(shards)`).
    pub fn stats(&self) -> CacheStats {
        CacheStats {
            n_entries: self.cached.len() as u64,
            current_bytes: self.current_bytes.load(Ordering::Acquire),
            budget_bytes: self.disk_budget_bytes(),
            n_cold_fetches: self.n_cold_fetches.load(Ordering::Acquire),
            n_disk_reuses: self.n_disk_reuses.load(Ordering::Acquire),
            n_evictions: self.n_evictions.load(Ordering::Acquire),
            n_madvise_calls: self.n_madvise_calls.load(Ordering::Acquire),
            n_gc_drops: self.n_gc_drops.load(Ordering::Acquire),
            n_fills_gone_from_storage: self.n_fills_gone_from_storage.load(Ordering::Acquire),
            scratch_bytes: self.scratch_bytes.load(Ordering::Acquire),
            metadata_bytes: self.metadata_bytes.load(Ordering::Acquire),
        }
    }

    /// The disk budget in bytes.
    pub fn disk_budget_bytes(&self) -> u64 {
        self.budget_bytes.load(Ordering::Acquire)
    }

    /// Warn, once per cache, when the table's on-storage footprint
    /// (`footprint_bytes`) is larger than the budget: steady-state reads
    /// then evict and re-fetch instead of staying on disk.
    pub fn warn_if_budget_below(&self, footprint_bytes: u64) {
        let budget = self.disk_budget_bytes();
        if footprint_bytes > budget && !self.budget_warned.swap(true, Ordering::AcqRel) {
            tracing::warn!(
                "disk cache budget ({budget} B) is below the table's on-storage footprint \
                 ({footprint_bytes} B, hidden vector index included): steady-state queries \
                 will evict and re-fetch. Raise ConnectOptions::with_cache_budget_bytes (or \
                 storage.disk_budget_bytes) if the disk has the room."
            );
        }
    }

    /// Replace the pinned-URI callback. Used by
    /// [`Supertable::create`](crate::supertable::Supertable::create)
    /// / [`Supertable::open`](crate::supertable::Supertable::open)
    /// to install a `Weak<SupertableInner>`-based closure
    /// after the cache has been moved into the supertable.
    /// The new closure takes effect on the next
    /// eviction sweep; in-flight evictions complete with the
    /// previous closure (we clone the `Arc` before invoking).
    ///
    /// Multi-supertable scenarios (one cache shared across
    /// supertables — uncommon, plan-allowed): only the most
    /// recent `set_pinned_fn` call wins. The closure can
    /// itself walk multiple `Weak<...>` references if a
    /// caller needs to pin URIs from several supertables.
    pub fn set_pinned_fn(&self, pinned_fn: Arc<dyn Fn() -> HashSet<SuperfileUri> + Send + Sync>) {
        let mut g = self.pinned_fn.lock().expect("pinned_fn mutex poisoned");
        *g = pinned_fn;
    }

    /// Let eviction ask `table` which superfiles it still names, so the ones no table on this
    /// store names go first.
    pub(crate) fn register_live_superfiles(&self, table: Weak<dyn LiveSuperfiles>) {
        self.live_tables.register(table);
    }

    /// Whether an eviction starting now would take the files no table names first.
    #[cfg(test)]
    pub(crate) fn takes_replaced_files_first(&self) -> bool {
        self.live_tables.live().is_some()
    }

    /// Call before caching the files of a commit that has not landed, and hold the result until
    /// it has: no table names those files yet, and eviction must not take them for replaced.
    pub(crate) fn cache_ahead_of_commit(&self) -> CachedAheadOfCommit {
        self.live_tables.cache_ahead_of_commit()
    }

    /// Call before opening a table, and hold the result until it is open: until the table
    /// registers, no table names its cached files, and its vector index and companions open first.
    pub(crate) fn opening_table(&self) -> CachedAheadOfCommit {
        self.live_tables.cache_ahead_of_commit()
    }

    pub(crate) fn now_us(&self) -> u64 {
        self.started_at.elapsed().as_micros() as u64
    }

    /// A time on this store's clock ([`Self::now_us`]) as wall-clock time, so it sorts with file
    /// mtimes. Counted back from now: a suspend between that time and now makes it later by the
    /// suspend, since the store clock stops while suspended.
    fn store_time(&self, store_us: u64) -> SystemTime {
        let since = Duration::from_micros(self.now_us().saturating_sub(store_us));
        SystemTime::now().checked_sub(since).unwrap_or(UNIX_EPOCH)
    }

    /// When the oldest copy of `uri` still on disk was created, for an eviction that deletes them
    /// all. A promotion that deletes the `.blocks` file leaves only the whole copy's birth.
    /// `None` when no copy is on disk under its cache name, as before a download lands.
    fn cached_at_us(&self, uri: &SuperfileUri) -> Option<u64> {
        [
            self.cache_path(uri),
            self.hole_path(uri),
            self.blocks_path(uri),
        ]
        .iter()
        .filter_map(|path| created_at_us(path))
        .min()
    }

    /// Build a per-URI cache file path under `cache_root`.
    pub(crate) fn cache_path(&self, uri: &SuperfileUri) -> PathBuf {
        self.config.cache_root.join(uri.cache_filename())
    }

    /// Where a promoted copy of `uri` lives when its vector blob was left out; see
    /// [`SuperfileUri::cache_hole_filename`].
    pub(crate) fn hole_path(&self, uri: &SuperfileUri) -> PathBuf {
        self.config.cache_root.join(uri.cache_hole_filename())
    }

    /// Build a per-URI sparse block-cache path under `cache_root`.
    pub(crate) fn blocks_path(&self, uri: &SuperfileUri) -> PathBuf {
        self.config
            .cache_root
            .join(format!("{}{BLOCKS_FILE_SUFFIX}", uri.cache_filename()))
    }

    /// Path of the persisted filled-block index
    pub(crate) fn blocks_idx_path(&self, uri: &SuperfileUri) -> PathBuf {
        self.config.cache_root.join(format!(
            "{}{BLOCKS_FILE_SUFFIX}{BLOCKS_IDX_SUFFIX}",
            uri.cache_filename()
        ))
    }

    /// A fresh tempfile for one download of `uri`, renamed to `cache_path` once complete. Every
    /// call names a new file, since several downloads of one superfile can run at once. That
    /// holds across stores too: two stores over one `cache_root`, in this process or another,
    /// never share a name, since the number is process-wide and the name carries the process id.
    pub(crate) fn tmp_path(&self, uri: &SuperfileUri) -> PathBuf {
        let seq = NEXT_TMP.fetch_add(1, Ordering::Relaxed);
        self.config
            .cache_root
            .join(uri.cache_tmp_filename(process::id(), seq))
    }

    // Test and bench helpers. Compiled only for tests and the `test-helpers` feature, never into
    // the shipped library.

    /// Whether `uri` has any cache entry at all, including a lazy [`Residency::Paged`] one. Use
    /// [`Self::is_mmap_promoted`] to test for a finished whole-file mmap.
    #[cfg(test)]
    pub(crate) fn is_cached(&self, uri: &SuperfileUri) -> bool {
        self.cached.contains_key(uri)
    }

    /// Whether `uri` is cached as a [`Residency::Mapped`] entry. False while it is still lazy or
    /// its background fill is in flight.
    #[cfg(any(test, feature = "test-helpers"))]
    pub fn is_mmap_promoted(&self, uri: &SuperfileUri) -> bool {
        self.cached.get(uri).map(|e| e.is_mapped()).unwrap_or(false)
    }

    /// The URIs the installed `pinned_fn` protects from eviction right now. The closure is called
    /// outside the mutex.
    #[cfg(any(test, feature = "test-helpers"))]
    pub fn current_pinned_uris(&self) -> HashSet<SuperfileUri> {
        let f = {
            let g = self.pinned_fn.lock().expect("pinned_fn mutex poisoned");
            Arc::clone(&g)
        };
        f()
    }
}

#[cfg(test)]
pub(crate) mod test_support {
    use std::{
        ops::Range,
        os::unix::fs::MetadataExt,
        sync::{
            Arc, Mutex, OnceLock,
            atomic::{AtomicBool, AtomicU64, Ordering},
        },
        time::{Duration, Instant},
    };

    use arrow_array::{ArrayRef, LargeStringArray, RecordBatch};
    use arrow_schema::{DataType, Field, Schema};
    use async_trait::async_trait;
    use bytes::Bytes;
    use object_store::MultipartUpload;
    use roaring::RoaringBitmap;
    use tempfile::TempDir;
    use tokio::{
        sync::{Notify, OwnedSemaphorePermit},
        time::{sleep, timeout},
    };

    use crate::{
        storage::{LocalFsStorageProvider, ObjectMeta, StorageError, StorageProvider},
        superfile::{
            BytesLazyByteSource, LazyByteSource, SuperfileReader,
            builder::{BuilderOptions, FtsConfig, SuperfileBuilder},
        },
        supertable::{
            manifest::SuperfileUri,
            reader_cache::{
                ReadIntent,
                block_source::{
                    BlockCachedSource, CACHE_BLOCK_BYTES, SourceLayout, serialize_index,
                },
                config::{ColdFetchMode, DiskCacheConfig},
                disk::*,
            },
        },
        test_helpers::{decimal128_id_field, decimal128_ids, default_vector_config},
    };

    /// Storage that records every ranged GET, so a test can check which bytes left object storage.
    /// [`Self::pause_next_read`] parks the next ranged GET until [`Self::resume`], so a test can act
    /// in the middle of a download; [`Self::pause_read_after`] lets some go by first.
    #[derive(Debug)]
    pub(crate) struct RecordingStorage {
        inner: Arc<dyn StorageProvider>,
        /// Each ranged GET's object key and range, in order.
        ranges: Mutex<Vec<(String, Range<u64>)>>,
        /// Each whole GET's object key, in order.
        gets: Mutex<Vec<String>>,
        /// Ranged GETs to let through before parking one; `None` parks none.
        pause_after: Mutex<Option<usize>>,
        paused: AtomicBool,
        resume: Notify,
    }

    impl RecordingStorage {
        pub(crate) fn over(inner: Arc<dyn StorageProvider>) -> Arc<Self> {
            Arc::new(Self {
                inner,
                ranges: Mutex::new(Vec::new()),
                gets: Mutex::new(Vec::new()),
                pause_after: Mutex::new(None),
                paused: AtomicBool::new(false),
                resume: Notify::new(),
            })
        }

        pub(crate) fn n_ranges(&self) -> usize {
            self.ranges.lock().expect("ranges").len()
        }

        pub(crate) fn ranges_since(&self, from: usize) -> Vec<Range<u64>> {
            self.ranges.lock().expect("ranges")[from..]
                .iter()
                .map(|(_, range)| range.clone())
                .collect()
        }

        /// The ranges read from the `from`th ranged GET on, for keys ending in `key`.
        pub(crate) fn ranges_of_since(&self, key: &str, from: usize) -> Vec<Range<u64>> {
            self.ranges.lock().expect("ranges")[from..]
                .iter()
                .filter(|(uri, _)| uri.ends_with(key))
                .map(|(_, range)| range.clone())
                .collect()
        }

        /// The keys of whole GETs so far.
        pub(crate) fn gets(&self) -> Vec<String> {
            self.gets.lock().expect("gets").clone()
        }

        /// Each ranged GET of a key holding `fragment`, with its key, in order.
        pub(crate) fn ranges_containing(&self, fragment: &str) -> Vec<(String, Range<u64>)> {
            self.ranges
                .lock()
                .expect("ranges")
                .iter()
                .filter(|(uri, _)| uri.contains(fragment))
                .cloned()
                .collect()
        }

        pub(crate) fn pause_next_read(&self) {
            self.pause_read_after(0);
        }

        /// Park the ranged GET that follows the next `reads`.
        pub(crate) fn pause_read_after(&self, reads: usize) {
            *self.pause_after.lock().expect("pause_after") = Some(reads);
        }

        /// Whether this ranged GET is the one to park, counting it off.
        fn take_pause(&self) -> bool {
            let mut pause_after = self.pause_after.lock().expect("pause_after");
            match *pause_after {
                Some(0) => {
                    *pause_after = None;
                    true
                }
                Some(reads) => {
                    *pause_after = Some(reads - 1);
                    false
                }
                None => false,
            }
        }

        pub(crate) fn is_paused(&self) -> bool {
            self.paused.load(Ordering::SeqCst)
        }

        pub(crate) fn resume(&self) {
            self.resume.notify_one();
        }
    }

    #[async_trait]
    impl StorageProvider for RecordingStorage {
        async fn head(&self, uri: &str) -> Result<ObjectMeta, StorageError> {
            self.inner.head(uri).await
        }
        async fn get(&self, uri: &str) -> Result<(Bytes, ObjectMeta), StorageError> {
            self.gets.lock().expect("gets").push(uri.to_string());
            self.inner.get(uri).await
        }
        async fn get_range(&self, uri: &str, range: Range<u64>) -> Result<Bytes, StorageError> {
            self.ranges
                .lock()
                .expect("ranges")
                .push((uri.to_string(), range.clone()));
            if self.take_pause() {
                self.paused.store(true, Ordering::SeqCst);
                self.resume.notified().await;
            }
            self.inner.get_range(uri, range).await
        }
        async fn put_atomic(
            &self,
            uri: &str,
            bytes: Bytes,
        ) -> Result<Option<String>, StorageError> {
            self.inner.put_atomic(uri, bytes).await
        }

        async fn put_overwrite(&self, uri: &str, bytes: Bytes) -> Result<(), StorageError> {
            self.inner.put_overwrite(uri, bytes).await
        }
        async fn put_if_match(
            &self,
            uri: &str,
            bytes: Bytes,
            expected_etag: Option<&str>,
        ) -> Result<Option<String>, StorageError> {
            self.inner.put_if_match(uri, bytes, expected_etag).await
        }
        async fn put_multipart(&self, uri: &str) -> Result<Box<dyn MultipartUpload>, StorageError> {
            self.inner.put_multipart(uri).await
        }
        async fn delete(&self, uri: &str) -> Result<(), StorageError> {
            self.inner.delete(uri).await
        }
    }

    /// A block source over empty storage, for tests that only need a [`Residency::Paged`] entry to
    /// exist. Does not own budget accounting, so dropping it never touches `current_bytes`.
    pub(crate) fn dummy_block_source(
        store: &Arc<DiskCacheStore>,
        uri: SuperfileUri,
    ) -> Arc<BlockCachedSource> {
        let inner: Arc<dyn LazyByteSource> = Arc::new(BytesLazyByteSource::new(Bytes::new()));
        BlockCachedSource::new_pre_reserved(
            inner,
            Arc::downgrade(store),
            uri,
            store.blocks_path(&uri),
            SourceLayout::default(),
        )
    }

    /// Cache `reader` for `uri` with `residency`, `size_bytes` of the disk budget released as
    /// `accounting` says, last used at `last_access_us`.
    pub(super) fn cache_entry(
        store: &DiskCacheStore,
        uri: SuperfileUri,
        reader: Arc<SuperfileReader>,
        residency: Residency,
        size_bytes: Arc<AtomicU64>,
        accounting: EntryAccounting,
        last_access_us: u64,
    ) {
        store.cached.insert(
            uri,
            Arc::new(CachedEntry {
                heap: OnceLock::new(),
                reader,
                residency,
                size_bytes,
                accounting,
                last_access_us: AtomicU64::new(last_access_us),
            }),
        );
    }

    /// Cache `reader` for `uri` as a file held whole in memory, as a hybrid fill's first copy is
    /// before it is written to disk and mapped.
    pub(crate) fn cache_buffered(
        store: &DiskCacheStore,
        uri: SuperfileUri,
        reader: Arc<SuperfileReader>,
    ) {
        let size_bytes = Arc::new(AtomicU64::new(0));
        let accounting = EntryAccounting::Eager;
        cache_entry(
            store,
            uri,
            reader,
            Residency::Buffered,
            size_bytes,
            accounting,
            store.now_us(),
        );
    }

    /// Block sizes older builds wrote at the head of their block indexes, which carry no magic
    /// and no inode.
    pub(crate) const OLDER_BUILD_BLOCK_BYTES: [u64; 2] = [CACHE_BLOCK_BYTES, 512 * 1024];

    /// Entries `store` holds lazily read, not mapped whole.
    pub(crate) fn lazy_entries(store: &DiskCacheStore) -> usize {
        store
            .cached
            .iter()
            .filter(|entry| entry.value().mmap().is_none())
            .count()
    }

    /// Entries `store` would let go of now: the ones a pass over budget drops (see
    /// `DiskCacheStore::reclaimable_lazy_entry`).
    pub(crate) fn reclaimable_lazy_entries(store: &DiskCacheStore) -> usize {
        store
            .cached
            .iter()
            .filter(|entry| store.reclaimable_lazy_entry(entry.key(), entry.value()))
            .count()
    }

    /// Take every download slot `store` has, so its downloads wait until the permit drops.
    pub(crate) async fn hold_every_fill_slot(store: &Arc<DiskCacheStore>) -> OwnedSemaphorePermit {
        let slots = store.prefetch_semaphore.available_permits() as u32;
        Arc::clone(&store.prefetch_semaphore)
            .acquire_many_owned(slots)
            .await
            .expect("fill permits")
    }

    /// Take `store`'s only download slot, so a download waits for it until the permit drops.
    pub(crate) async fn hold_fill_slot(store: &Arc<DiskCacheStore>) -> OwnedSemaphorePermit {
        let permit = Arc::clone(&store.prefetch_semaphore)
            .acquire_owned()
            .await
            .expect("fill permit");
        assert_eq!(
            store.prefetch_semaphore.available_permits(),
            0,
            "the store has one download slot"
        );
        permit
    }

    /// How long [`wait_until`] waits before it fails.
    pub(crate) const WAIT_UNTIL_DEADLINE: Duration = Duration::from_secs(10);

    /// How often [`wait_until`] checks its condition.
    pub(crate) const WAIT_UNTIL_POLL: Duration = Duration::from_millis(1);

    /// Waits until `cond` holds, failing with `what` after [`WAIT_UNTIL_DEADLINE`].
    pub(crate) async fn wait_until(mut cond: impl FnMut() -> bool, what: &str) {
        timeout(WAIT_UNTIL_DEADLINE, async {
            while !cond() {
                sleep(WAIT_UNTIL_POLL).await;
            }
        })
        .await
        .unwrap_or_else(|_| panic!("timed out waiting until {what}"));
    }

    /// A block index as an older build wrote it: its block size, then the bitmap of `blocks`.
    pub(crate) fn unstamped_index(block: u64, blocks: &[u32]) -> Vec<u8> {
        let mut idx = block.to_le_bytes().to_vec();
        RoaringBitmap::from_iter(blocks.iter().copied())
            .serialize_into(&mut idx)
            .expect("serialize");
        idx
    }

    pub(crate) fn seed_valid_block_file(
        store: &Arc<DiskCacheStore>,
        uri: &SuperfileUri,
        size: u64,
        blocks: &[u32],
    ) -> u64 {
        let f = fs::OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .open(store.blocks_path(uri))
            .expect("blocks");
        f.set_len(size).expect("set_len");
        let mut bitmap = RoaringBitmap::new();
        for &b in blocks {
            bitmap.insert(b);
        }
        let ino = f.metadata().expect("metadata").ino();
        fs::write(store.blocks_idx_path(uri), serialize_index(&bitmap, ino)).expect("idx");
        blocks
            .iter()
            .map(|&b| {
                let start = u64::from(b) * CACHE_BLOCK_BYTES;
                (size - start).min(CACHE_BLOCK_BYTES)
            })
            .sum()
    }

    /// Local-filesystem background promotion should finish well within this.
    pub(crate) const PROMOTE_TIMEOUT: Duration = Duration::from_secs(10);
    /// Long enough to cover several background quiet-interval checks.
    pub(crate) const FOREGROUND_GUARD_HOLD: Duration = Duration::from_millis(50);
    /// Long enough for a promotion to be observed if one were coming, short
    /// enough to keep a "stays deferred" assertion quick.
    pub(crate) const DEFER_OBSERVATION: Duration = Duration::from_millis(500);

    /// Poll [`DiskCacheStore::is_mmap_promoted`] until it turns true or
    /// `within` elapses.
    ///
    /// Deliberately not [`DiskCacheStore::wait_until_mmap_promoted`]: that
    /// registers a promotion waiter, which is itself an override of the
    /// fill's deferral, so a test using it cannot tell whether promotion
    /// happened on its own.
    pub(crate) async fn poll_until_mmap_promoted(
        store: &Arc<DiskCacheStore>,
        uri: &SuperfileUri,
        within: Duration,
    ) -> bool {
        let deadline = Instant::now() + within;
        while Instant::now() < deadline {
            if store.is_mmap_promoted(uri) {
                return true;
            }
            sleep(POLL_INTERVAL).await;
        }
        store.is_mmap_promoted(uri)
    }

    /// Gap between `is_mmap_promoted` polls.
    const POLL_INTERVAL: Duration = Duration::from_millis(5);
    /// Large enough that one-byte sequential range reads cannot finish before
    /// the preemption test enters its foreground guard.
    pub(crate) const PREEMPT_TEST_BYTES: usize = 1 << 20;
    /// Tiny budget, smaller than any real superfile.
    pub(crate) const TEST_TINY_BUDGET_BYTES: u64 = 4;
    /// A table footprint far over [`TEST_TINY_BUDGET_BYTES`].
    pub(crate) const TEST_LARGE_FOOTPRINT_BYTES: u64 = 1 << 20;
    /// Attempts per interleaving-sensitive test; enough to surface a torn drop-vs-fill without
    /// making the suite slow.
    pub(crate) const RACE_ITERATIONS: usize = 200;
    /// Cache files to seed a directory with when the point of the test is "more files than the read
    /// touches". Small: these tests assert on counters, not on wall time.
    pub(crate) const SEEDED_CACHE_FILES: usize = 8;

    /// Build the raw bytes of a minimal superfile (one scalar batch,
    /// no indexes).
    pub(crate) fn tiny_superfile_bytes() -> Bytes {
        let schema = Arc::new(Schema::new(vec![
            decimal128_id_field("doc_id"),
            Field::new("title", DataType::LargeUtf8, false),
        ]));
        let opts = BuilderOptions::new(schema.clone(), "doc_id", vec![], vec![]);
        let mut b = SuperfileBuilder::new(opts).expect("builder");
        let ids = decimal128_ids(vec![1u64]);
        let titles = LargeStringArray::from(vec!["alpha"]);
        let batch =
            RecordBatch::try_new(schema, vec![Arc::new(ids), Arc::new(titles)]).expect("batch");
        b.add_batch(&batch, &[]).expect("add_batch");
        Bytes::from(b.finish().expect("finish"))
    }

    /// Rows in [`multi_block_superfile_bytes`]: enough that the file spans several cache blocks.
    const MULTI_BLOCK_ROWS: u64 = 40_000;
    /// Characters per title in [`multi_block_superfile_bytes`].
    const MULTI_BLOCK_TITLE_CHARS: usize = 64;

    /// A scalar superfile several cache blocks long, with titles that barely compress, so a test
    /// can read a block no open or query has touched.
    pub(crate) fn multi_block_superfile_bytes() -> Bytes {
        const ALPHABET: &[u8; 64] =
            b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
        let schema = Arc::new(Schema::new(vec![
            decimal128_id_field("doc_id"),
            Field::new("title", DataType::LargeUtf8, false),
        ]));
        let opts = BuilderOptions::new(schema.clone(), "doc_id", vec![], vec![]);
        let mut b = SuperfileBuilder::new(opts).expect("builder");
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        let titles: Vec<String> = (0..MULTI_BLOCK_ROWS)
            .map(|_| {
                (0..MULTI_BLOCK_TITLE_CHARS)
                    .map(|_| {
                        state ^= state << 13;
                        state ^= state >> 7;
                        state ^= state << 17;
                        ALPHABET[(state % 64) as usize] as char
                    })
                    .collect()
            })
            .collect();
        let ids = decimal128_ids((1..=MULTI_BLOCK_ROWS).collect::<Vec<u64>>());
        let batch = RecordBatch::try_new(
            schema,
            vec![Arc::new(ids), Arc::new(LargeStringArray::from(titles))],
        )
        .expect("batch");
        b.add_batch(&batch, &[]).expect("add_batch");
        Bytes::from(b.finish().expect("finish"))
    }

    /// Rows in [`multi_block_vector_superfile_bytes`]: enough that the vector section sits outside
    /// the tail a lazy open reads first.
    const MULTI_BLOCK_VECTOR_ROWS: u64 = 4_000;

    /// A vector superfile several cache blocks long. A lazy open without size hints reads the tail,
    /// then the vector section's header near the front of the file through its block source.
    pub(crate) fn multi_block_vector_superfile_bytes() -> Bytes {
        let schema = Arc::new(Schema::new(vec![decimal128_id_field("doc_id")]));
        let opts = BuilderOptions::new(
            schema.clone(),
            "doc_id",
            vec![],
            vec![default_vector_config("emb", 7)],
        );
        let mut b = SuperfileBuilder::new(opts).expect("builder");
        let ids = decimal128_ids((1..=MULTI_BLOCK_VECTOR_ROWS).collect::<Vec<u64>>());
        let batch = RecordBatch::try_new(schema, vec![Arc::new(ids)]).expect("batch");
        let embeddings: Vec<f32> = (0..MULTI_BLOCK_VECTOR_ROWS * 16)
            .map(|i| (i.wrapping_mul(2_654_435_761) % 1000) as f32 / 1000.0)
            .collect();
        b.add_batch(&batch, &[embeddings.as_slice()])
            .expect("add_batch");
        Bytes::from(b.finish().expect("finish"))
    }

    /// Like [`tiny_superfile_bytes`] but with a 16-dim vector column, so the reader carries a real
    /// vector blob. Needed to drive the cold-fetch promote down its vector-hole path, where the
    /// blob stays on the block cache instead of the mmap.
    pub(crate) fn tiny_vector_superfile_bytes() -> Bytes {
        tiny_vector_superfile(false)
    }

    /// Like [`tiny_vector_superfile_bytes`] with a full-text index on a title column too, so a copy
    /// missing its vector blob still holds a section with CRCs of its own.
    pub(crate) fn tiny_text_vector_superfile_bytes() -> Bytes {
        tiny_vector_superfile(true)
    }

    /// Two rows with a 16-dim vector column, and a full-text-indexed title column if `with_title`.
    fn tiny_vector_superfile(with_title: bool) -> Bytes {
        let mut fields = vec![decimal128_id_field("doc_id")];
        let mut columns: Vec<ArrayRef> = vec![Arc::new(decimal128_ids(vec![10u64, 11]))];
        let mut fts = Vec::new();
        if with_title {
            fields.push(Field::new("title", DataType::LargeUtf8, false));
            columns.push(Arc::new(LargeStringArray::from(vec![
                "alpha beta",
                "beta gamma",
            ])));
            fts.push(FtsConfig::new("title"));
        }
        let schema = Arc::new(Schema::new(fields));
        let opts = BuilderOptions::new(
            schema.clone(),
            "doc_id",
            fts,
            vec![default_vector_config("emb", 7)],
        );
        let mut b = SuperfileBuilder::new(opts).expect("builder");
        let batch = RecordBatch::try_new(schema, columns).expect("batch");
        // Two rows on distinct axes so IVF clustering has something to place.
        let mut embeddings = vec![0.0f32; 2 * 16];
        embeddings[0] = 1.0;
        embeddings[16 + 1] = 1.0;
        b.add_batch(&batch, &[embeddings.as_slice()])
            .expect("add_batch");
        Bytes::from(b.finish().expect("finish"))
    }

    pub(crate) fn test_store() -> (TempDir, Arc<DiskCacheStore>) {
        test_store_with(|cfg| {
            cfg.mmap_cold_threshold_secs = 0;
        })
    }

    /// Build a store, applying `mutate` to the default config first.
    /// The storage root is the tempdir; cache files live under
    /// `<tempdir>/cache`. The sweep thread is left disabled by
    /// default (callers that want it enable it through `mutate`).
    pub(crate) fn test_store_with(
        mutate: impl FnOnce(&mut DiskCacheConfig),
    ) -> (TempDir, Arc<DiskCacheStore>) {
        let dir = TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("localfs"));
        let mut cfg = DiskCacheConfig {
            cache_root: dir.path().join("cache"),
            mmap_cold_threshold_secs: 0,
            ..Default::default()
        };
        mutate(&mut cfg);
        let store = DiskCacheStore::new_unpinned(storage, cfg).expect("store");
        (dir, store)
    }

    /// Open a second store over `store`'s cache_root, the way a restart or a sibling process
    /// arrives at a directory it did not write. `mutate` adjusts the config first.
    pub(crate) fn reopen_store(
        store: &Arc<DiskCacheStore>,
        mutate: impl FnOnce(&mut DiskCacheConfig),
    ) -> Arc<DiskCacheStore> {
        let mut cfg = DiskCacheConfig {
            cache_root: store.config.cache_root.clone(),
            mmap_cold_threshold_secs: 0,
            ..Default::default()
        };
        mutate(&mut cfg);
        DiskCacheStore::new_unpinned(Arc::clone(&store.storage), cfg).expect("reopened store")
    }

    /// Put `bytes` at the storage location `store.reader(&uri)` will
    /// cold-fetch from, so the cold path has something to read.
    pub(crate) async fn put_superfile(
        store: &Arc<DiskCacheStore>,
        uri: &SuperfileUri,
        bytes: Bytes,
    ) {
        store
            .storage
            .put_atomic(&uri.storage_path(), bytes)
            .await
            .expect("put superfile");
    }

    /// Long enough for two cache uses to get different timestamps.
    pub(crate) const CACHE_USE_STEP: Duration = Duration::from_millis(5);

    /// Put a small superfile at `uri` and read it whole through `store`, as a query's read does,
    /// letting go of it. The next cache use gets a later timestamp.
    pub(crate) async fn read_and_release(store: &Arc<DiskCacheStore>, uri: &SuperfileUri) {
        put_superfile(store, uri, tiny_superfile_bytes()).await;
        store.reader_synchronous(uri).await.expect("read");
        sleep(CACHE_USE_STEP).await;
    }

    /// Opens `uri` lazily for streaming and returns its block source.
    pub(crate) async fn open_lazily(
        store: &Arc<DiskCacheStore>,
        uri: &SuperfileUri,
    ) -> Arc<BlockCachedSource> {
        store
            .open_for_query(uri, &uri.storage_path(), None, None, ReadIntent::Stream)
            .await
            .expect("stream lazy open");
        store
            .cached
            .get(uri)
            .and_then(|entry| entry.block_source().map(Arc::clone))
            .expect("a lazy entry")
    }

    /// Opens `uri` lazily for streaming and reads its first byte, so one block is filled.
    pub(crate) async fn open_and_fill_a_block(store: &Arc<DiskCacheStore>, uri: &SuperfileUri) {
        let source = open_lazily(store, uri).await;
        source.range(0, 1).await.expect("block read");
        store.block_jobs_settled().await;
    }

    /// Config for a store that opens files lazily and never promotes them by a timer.
    pub(crate) fn lazy_streaming(cfg: &mut DiskCacheConfig) {
        cfg.cold_fetch_mode = ColdFetchMode::LazyForegroundWithBackgroundFill;
        cfg.promotion_defer_timeout = Duration::MAX;
    }

    // ----- construction / config -----

    /// Write `bytes` straight to the cache path for `uri`, the way a prior process (or a concurrent
    /// writer) leaves a finished file behind.
    pub(crate) fn seed_cache_file(
        store: &Arc<DiskCacheStore>,
        uri: &SuperfileUri,
        bytes: &Bytes,
    ) -> u64 {
        let path = store.cache_path(uri);
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).expect("cache root");
        }
        fs::write(&path, bytes.as_ref()).expect("seed cache file");
        bytes.len() as u64
    }
}

#[cfg(test)]
mod tests {
    use std::{io::Error as IoError, sync::Arc};

    use crate::supertable::{
        manifest::SuperfileUri,
        reader_cache::disk::{test_support::*, *},
    };

    #[tokio::test]
    async fn new_creates_cache_root() {
        let (dir, store) = test_store();
        assert!(dir.path().join("cache").is_dir(), "cache_root created");
        // Debug impl exercises the custom formatter.
        let dbg = format!("{store:?}");
        assert!(dbg.contains("DiskCacheStore"));
        assert!(dbg.contains("n_cold_fetches"));
    }

    #[tokio::test]
    async fn new_with_sweep_thread_enabled_spawns_and_drops_cleanly() {
        // threshold > 0 takes the std::thread::spawn branch; interval
        // is clamped to >= 1. The Weak<Self> lets the thread exit when
        // we drop the last Arc.
        let (_dir, store) = test_store_with(|cfg| {
            cfg.mmap_cold_threshold_secs = 1;
            cfg.mmap_sweep_interval_secs = 0; // exercises `.max(1)` clamp
        });
        drop(store); // thread observes the failed Weak upgrade and exits
    }

    #[tokio::test]
    async fn new_unpinned_installs_empty_pinned_set() {
        let (_dir, store) = test_store();
        assert!(store.current_pinned_uris().is_empty());
    }

    // ----- stats / accessors -----

    #[tokio::test]
    async fn stats_reflect_config_and_counters() {
        let (_dir, store) = test_store_with(|cfg| {
            cfg.disk_budget_bytes = 12345;
        });
        let s = store.stats();
        assert_eq!(s.budget_bytes, 12345);
        assert_eq!(s.n_entries, 0);
        assert_eq!(s.current_bytes, 0);
        assert_eq!(s.n_cold_fetches, 0);
        assert_eq!(s.n_evictions, 0);
        assert_eq!(s.n_madvise_calls, 0);
        // CacheStats is Clone + Debug + Default.
        let _ = format!("{:?}", s.clone());
        assert_eq!(CacheStats::default().n_entries, 0);
    }

    #[tokio::test]
    async fn set_and_read_pinned_fn() {
        let (_dir, store) = test_store();
        let uri = SuperfileUri::new_v4();
        store.set_pinned_fn(Arc::new(move || {
            let mut s = HashSet::new();
            s.insert(uri);
            s
        }));
        let pinned = store.current_pinned_uris();
        assert!(pinned.contains(&uri));
        assert_eq!(pinned.len(), 1);
    }

    #[tokio::test]
    async fn disk_cache_error_displays_all_variants() {
        let variants = [
            DiskCacheError::SuperfileOpen("x".into()),
            DiskCacheError::BudgetExceeded,
            DiskCacheError::ScratchFull {
                needed: 1,
                charged: 0,
                cap: 0,
            },
            DiskCacheError::Io(IoError::other("boom")),
        ];
        for v in variants {
            assert!(!format!("{v}").is_empty());
            assert!(!format!("{v:?}").is_empty());
        }
    }
}
