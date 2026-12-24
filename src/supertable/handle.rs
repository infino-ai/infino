// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! `Supertable` + `SupertableReader` — the in-memory handle.
//!
//! `Supertable::create(opts).expect("create")` returns a clone-shared handle holding
//! an empty initial manifest behind `ArcSwap<ManifestSnapshot>`.
//! `Supertable::reader()` does `ArcSwap::load_full` once and pins
//! the resulting `Arc<ManifestSnapshot>` for the reader's lifetime, so a
//! reader captured before a commit keeps seeing pre-commit state
//! even after the writer has swapped in a new manifest.
//!
//! `SupertableInner.writer_slot` is the writer slot — held by one
//! exclusive writer, or by any number of append writers beside at most
//! one update or delete, and released via `Drop`.

#[cfg(test)]
use std::ops::Range;
#[cfg(test)]
use std::sync::atomic::AtomicUsize;
#[cfg(test)]
use std::sync::mpsc::{Receiver, Sender, channel};
use std::{
    collections::{BTreeMap, HashMap, HashSet},
    fmt,
    future::Future,
    sync::{
        Arc, Mutex, MutexGuard, OnceLock, PoisonError, TryLockError, Weak,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    time::{Duration, Instant},
};

use arc_swap::{ArcSwap, ArcSwapOption};
use arrow_schema::SchemaRef;
use chrono::Utc;
use datafusion::{execution::context::SessionContext, logical_expr::LogicalPlan};
use futures::future::join_all;
use rustc_hash::FxHashSet;
#[cfg(test)]
use tokio::sync::Notify;
use tokio::{runtime::Runtime, sync::Mutex as AsyncMutex};
use tracing::{Instrument, debug, debug_span, warn};

use super::{
    companion::{VECTOR_INDEX_SUFFIX, companion_purpose_of, hidden_table_prefix},
    error::{BuildError, CommitError, OpenError},
    hidden_deleted::{self, HiddenDeletedError},
    manifest::{
        ManifestSnapshot,
        list::{CellRoutingParams, PartitionStrategy, decode as decode_list},
        part::ContentHash,
    },
    options::{KeepBetweenQueries, SupertableOptions},
    schema::LegacyNames,
};
#[cfg(test)]
use crate::supertable::reader_cache::DiskCacheStore;
use crate::{
    config::{self, CompactionSteps},
    runtime_bridge::{bridge_on_runtime, bridge_sync_to_async, shared_io_runtime},
    runtime_metrics::{
        op_stats::{self, OpStatsCollector},
        scope_background,
    },
    storage::{PrefixedStorageProvider, StorageError, StorageProvider},
    superfile::{
        builder::{BuilderOptions, FtsConfig, VectorConfig},
        vector::{kmeans::kmeans, rerank_codec::RerankCodec},
    },
    supertable::{
        ManifestLoadError, SuperfileUri, SupertableStats,
        gc::{fence::ReclaimFence, superseded::Superseded},
        manifest::commit::{PointerProbe, probe_pointer, read_pointer},
        optimize::compact::RetiredScratch,
        options::Consistency,
        query::{
            deleted_stats::DeletedStatsCache,
            fts::GlobalIdfCache,
            scalar_cache::DecodedScalarCache,
            sql::{MayMatchAnswers, SessionTemplate, SqlSchemas, build_sql_schemas},
            value_count_carry::ValueCountCarry,
        },
        reader_cache::{
            ReadIntent,
            disk::{CachedSessions, DiskCacheError, LiveSuperfiles, skip_background_fill},
        },
        stats::process_rss_bytes,
        tombstones::{SidecarCache, TombstoneSeqView, cache::DEFAULT_SEAL_TTL},
        utils::idgen::IdGenerator,
        wal::{
            WalStore, gc,
            lease::DEFAULT_LEASE_DURATION,
            recovery::{RecoveryError, RecoveryReport, scan_and_recover, settle_scope_fenced_off},
            unfinished::UnfinishedWals,
        },
        writer::{AppendQueue, CommitContention, WriterSlot, builder_options_of},
    },
    utils::trace::{CloseOut, OpOrigin, TableRole, detached, record},
};
#[cfg(any(test, feature = "test-helpers"))]
use crate::{
    superfile::SuperfileReader,
    supertable::{
        manifest::SuperfileEntry, query::superfile_reader::superfile_reader,
        reader_cache::ReaderCacheError,
    },
};

/// What a table's superfiles hold, deleted rows included: the most a
/// statement reads from it.
#[derive(Debug, Default, Clone, Copy)]
pub(crate) struct TableSize {
    pub(crate) rows: u64,
    /// Bytes on storage, without the full-text and vector indexes a scan skips.
    pub(crate) scan_bytes: u64,
}

/// Top-level handle. Cheap to clone (one `Arc::clone`); all clones
/// share the same `SupertableInner`. Hand a clone to each thread
/// that wants to read or to acquire the writer.
#[derive(Clone)]
pub struct Supertable {
    inner: Arc<SupertableInner>,
}

/// Run by a user table's open after its vector index and companions open and before it
/// registers, for the test that registered it under the table's disk cache.
#[cfg(test)]
pub(crate) type OpenTestProbe = Box<dyn FnOnce() + Send>;

#[cfg(test)]
static OPEN_TEST_PROBES: Mutex<Vec<(usize, OpenTestProbe)>> = Mutex::new(Vec::new());

/// Run `probe` in the next open of a user table on `cache`, before the table registers.
#[cfg(test)]
pub(crate) fn probe_open_before_registering(cache: &Arc<DiskCacheStore>, probe: OpenTestProbe) {
    OPEN_TEST_PROBES
        .lock()
        .expect("open test probe lock")
        .push((Arc::as_ptr(cache) as usize, probe));
}

#[cfg(test)]
fn run_open_probe_for_test(options: &SupertableOptions) {
    let Some(cache) = options.disk_cache.as_ref() else {
        return;
    };
    let key = Arc::as_ptr(cache) as usize;
    let probe = {
        let mut probes = OPEN_TEST_PROBES.lock().expect("open test probe lock");
        probes
            .iter()
            .position(|(probed, _)| *probed == key)
            .map(|at| probes.remove(at).1)
    };
    if let Some(probe) = probe {
        probe();
    }
}

#[cfg(test)]
impl Supertable {
    /// The manifest this handle serves from now, for tests that measure what
    /// a handle holds.
    pub(crate) fn manifest_snapshot(&self) -> Arc<ManifestSnapshot> {
        self.inner.manifest.load_full()
    }
}

impl Supertable {
    /// What this table keeps between queries (see [`KeepBetweenQueries`]).
    pub(crate) fn keep_between_queries(&self) -> KeepBetweenQueries {
        self.inner.options.keep_between_queries
    }

    /// End a query on a table that keeps only metadata between queries
    /// ([`KeepBetweenQueries::Metadata`]): drop everything the query read from
    /// the table's data, or worked out from it, that would otherwise serve the
    /// next. A no-op on a table that keeps everything. Called once a
    /// top-level query (a statement, a search, a count) has returned, for
    /// every table the connection holds; within a query nothing is dropped,
    /// so what it reads is read once and shared.
    ///
    /// Every cache a query fills and how it fares here is listed in
    /// `CROSS_QUERY_CACHES` (`supertable/keep.rs`), which a test holds to the
    /// fields of the structs that keep caches.
    /// What stays: the manifest and its parts and statistics, the term
    /// index's root, head levels and slice block indexes, and each kept
    /// reader's footer, page index, dictionary index and directories. A query
    /// running beside the one that ended may lose what it shared with it and
    /// read it again; its answer does not change.
    pub(crate) fn forget_query_data(&self) {
        if self.keep_between_queries() == KeepBetweenQueries::Metadata {
            self.drop_query_data();
        }
    }

    /// [`Self::forget_query_data`] whatever this table keeps: for a table a
    /// query on a connection keeping only metadata read through another
    /// connection, as a graph attached from another catalog is.
    pub(crate) fn drop_query_data(&self) {
        let inner = &self.inner;
        inner.options.store.forget_query_data();
        inner.global_idf_cache.clear();
        inner.decoded_scalar_cache.clear();
        inner.deleted_stats.clear();
        *inner
            .sql_session_cache
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = None;
        *inner
            .sql_logical_plan_cache
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = None;
        // A query building a placement holds the lock; what it builds is
        // dropped after the query that follows.
        if let Ok(mut placements) = inner.options.gapped_id_placement_cache.try_lock() {
            placements.entries.clear();
        }
        // The resident graph bundle: a vector index's graph and rows, or an
        // edge table's adjacency. A query hydrating it holds the lock; what it
        // hydrates is dropped after the query that follows.
        if let Ok(mut resident) = inner.options.resident_index_cache.try_lock() {
            *resident = None;
        }
        inner.tier_policy.reset();
        inner.open_cost_ns.store(0, Ordering::Relaxed);
        inner.tier_entry_cost_ns.store(0, Ordering::Relaxed);
        if let Some(loader) = inner.manifest.load().part_loader() {
            loader.forget_query_data();
        }
        // A vector search reads the hidden vector index through this table.
        // A companion is read only through its own handle, which drops what
        // each of its queries read itself.
        if let Some(index) = &inner.vector_index_table {
            index.drop_query_data();
        }
    }
}

#[cfg(test)]
impl Supertable {
    /// What each cache [`Self::forget_query_data`] drops holds now, in this
    /// table and its hidden vector index together, by `owner::field` as
    /// `CROSS_QUERY_CACHES` names it: bytes, entries, or a nonzero mark for one that holds
    /// anything. The kept readers' own caches count together under
    /// `InMemoryReaderCache::kept_lazy`.
    pub(crate) fn query_data_held(&self) -> Vec<(&'static str, usize)> {
        let mut held = self.own_query_data_held();
        if let Some(index) = &self.inner.vector_index_table {
            for ((_, total), (_, more)) in held.iter_mut().zip(index.query_data_held()) {
                *total += more;
            }
        }
        held
    }

    /// [`Self::query_data_held`] of this table alone, without its hidden
    /// vector index.
    fn own_query_data_held(&self) -> Vec<(&'static str, usize)> {
        let inner = &self.inner;
        let (tiers, whole, walks, runs) = inner
            .manifest
            .load()
            .part_loader()
            .map_or((0, 0, 0, 0), |loader| loader.query_data_held());
        let held = |cache: bool| usize::from(cache);
        vec![
            (
                "SupertableInner::open_cost_ns",
                inner.open_cost_ns.load(Ordering::Relaxed) as usize,
            ),
            (
                "SupertableInner::tier_entry_cost_ns",
                inner.tier_entry_cost_ns.load(Ordering::Relaxed) as usize,
            ),
            (
                "SupertableInner::tier_policy",
                held(inner.tier_policy.measured_any()),
            ),
            (
                "SupertableInner::sql_session_cache",
                held(
                    inner
                        .sql_session_cache
                        .lock()
                        .unwrap_or_else(PoisonError::into_inner)
                        .is_some(),
                ),
            ),
            (
                "SupertableInner::sql_logical_plan_cache",
                held(
                    inner
                        .sql_logical_plan_cache
                        .lock()
                        .unwrap_or_else(PoisonError::into_inner)
                        .is_some(),
                ),
            ),
            (
                "SupertableInner::decoded_scalar_cache",
                inner.decoded_scalar_cache.bytes(),
            ),
            (
                "SupertableInner::deleted_stats",
                inner.deleted_stats.bytes(),
            ),
            (
                "SupertableInner::global_idf_cache",
                inner.global_idf_cache.len(),
            ),
            (
                "SupertableOptions::gapped_id_placement_cache",
                inner
                    .options
                    .gapped_id_placement_cache
                    .try_lock()
                    .map_or(1, |placements| placements.entries.len()),
            ),
            (
                "SupertableOptions::resident_index_cache",
                inner
                    .options
                    .resident_index_cache
                    .try_lock()
                    .map_or(1, |resident| usize::from(resident.is_some())),
            ),
            (
                "InMemoryReaderCache::kept_lazy",
                inner.options.store.query_data_bytes(),
            ),
            (
                "InMemoryReaderCache::kept_ranges",
                inner.options.store.kept_ranges_bytes(),
            ),
            ("TermIndex::runs", runs),
            ("TierChunks::resident", tiers),
            ("TierChunks::slices", whole),
            ("TierChunks::prefix_walks", walks),
        ]
    }

    /// How many readers the table keeps, and what they hold together
    /// ([`SuperfileReader::held_bytes`](crate::superfile::SuperfileReader)):
    /// the metadata a table keeping only metadata keeps.
    pub(crate) fn kept_reader_bytes(&self) -> (usize, usize) {
        self.inner.options.store.kept_readers()
    }

    /// The metadata each kept reader keeps after reads loaded it, as the
    /// file's storage path, what it is and where in the file it lies.
    pub(crate) fn kept_metadata_ranges(&self) -> Vec<(String, &'static str, Range<u64>)> {
        let manifest = self.inner.manifest.load();
        manifest
            .get_all_superfiles()
            .iter()
            .filter_map(|entry| {
                Some((
                    entry.storage_path(),
                    self.inner.options.store.lazy(&entry.uri)?,
                ))
            })
            .flat_map(|(path, reader)| {
                reader
                    .kept_metadata_ranges()
                    .into_iter()
                    .map(move |(what, range)| (path.clone(), what, range))
            })
            .collect()
    }

    /// Each kept reader's address, by its file's storage path.
    pub(crate) fn kept_readers_by_path(&self) -> Vec<(String, usize)> {
        let manifest = self.inner.manifest.load();
        manifest
            .get_all_superfiles()
            .iter()
            .filter_map(|entry| {
                let reader = self.inner.options.store.lazy(&entry.uri)?;
                Some((entry.storage_path(), Arc::as_ptr(&reader) as usize))
            })
            .collect()
    }

    /// The readers the table keeps, by address, sorted.
    pub(crate) fn kept_reader_addresses(&self) -> Vec<usize> {
        self.inner.options.store.kept_reader_addresses()
    }
}

/// Internal shared state. Every `Supertable` clone holds one Arc
/// pointing at the same `SupertableInner`. The writer module
/// reaches in to move `manifest` forward on commit (via
/// [`SupertableInner::advance_manifest`]) and to acquire `writer_slot`.
pub(super) struct SupertableInner {
    /// Which of the two tables this handle drives — the user's own rows,
    /// or the derived vector index. Both run the same code, so without
    /// this the two are indistinguishable in a trace. Recorded as the
    /// `role` field on the spans this handle roots. Immutable for the
    /// handle's lifetime. Only read by the span sites, which are behind
    /// `detailed-tracing`.
    #[cfg_attr(not(feature = "detailed-tracing"), allow(dead_code))]
    pub(super) role: TableRole,
    /// Schema, FTS columns, vector columns, tokenizer, thread
    /// pools, superfile store, commit threshold. Immutable for
    /// the supertable's lifetime; shared via Arc so readers,
    /// the writer, and rayon shard workers all see the same
    /// instances without copying.
    pub(super) options: Arc<SupertableOptions>,
    /// The current point-in-time view of which superfiles exist.
    /// Each commit publishes a new ManifestSnapshot via ArcSwap::store;
    /// readers do ArcSwap::load_full at construction to pin a
    /// snapshot for the duration of their queries.
    pub(super) manifest: ArcSwap<ManifestSnapshot>,
    /// Held while one caller reads the statistics into a handle opened without them, so callers
    /// arriving together fetch them once (`load_statistics`).
    pub(super) statistics_loading: AsyncMutex<()>,
    /// Held by one exclusive writer, or by appends beside at most one
    /// update or delete.
    pub(super) writer_slot: WriterSlot,
    /// Orders the publishes of shared append writers.
    pub(super) append_queue: AppendQueue,
    /// Single-compaction slot. Acquired by compare-exchange and
    /// released on drop. Prevents concurrent `compact()` calls
    /// within the same process from racing on seals and manifest
    /// writes. Cross-process coordination happens at the sidecar-seal
    /// level.
    pub(super) compaction_outstanding: AtomicBool,
    /// Probe-law recalibrations the memory budget refused (each warned): the
    /// stamped laws stayed. Counted so a test or a caller can tell a refused
    /// pass from one that found nothing to change.
    pub(super) recalibrations_refused: AtomicU64,
    /// A probe-law recalibration was refused since the laws were last
    /// measured, so the next optimize runs one even when nothing else asks
    /// for it (a refused pass after a split would otherwise leave the laws on
    /// the coarser grid until the table grew). Held in memory only: a
    /// restart forgets it, and then the usual triggers decide.
    pub(super) recalibration_owed: AtomicBool,
    /// What opening one superfile for a ranked query costs on this table,
    /// in nanoseconds of query wall time: a running average over the
    /// ceiling-ordered fan-outs, each contributing its wall divided by
    /// the superfiles it opened. Zero until a fan-out has run. The tier
    /// merge reads on while a round's exclusions are worth more than the
    /// round itself at this price.
    pub(super) open_cost_ns: AtomicU64,
    /// What one tier entry costs a merge on this table, in nanoseconds of
    /// query wall: a running average over merges of their rounds' wall
    /// divided by the entries decoded. Zero until a merge has run.
    pub(super) tier_entry_cost_ns: AtomicU64,
    /// Whether a ranked query merges its tiers, learned per class of query
    /// from the cost of both ways on this table.
    pub(super) tier_policy: crate::supertable::query::tier::TierPolicy,
    /// Generator for the supertable-injected `_id` column.
    /// Each `append()` locks the mutex once, reserves
    /// `batch.num_rows()` ids as spans, and unlocks before
    /// expanding them. The mutex is required: shared append
    /// writers reserve concurrently, and `IdGenerator` is `!Sync`
    /// (its state is an interior-mutable `Cell`). One generator
    /// per supertable, constructed fresh on `create()` /
    /// `open()` with a 40-bit random worker_id.
    pub(super) id_generator: Mutex<IdGenerator>,
    /// Cached `SessionContext` for `query_sql`, keyed on the
    /// manifest `Arc` it was built against. Building one is
    /// ~1.5 ms (default optimizer rules + 3 TVF re-registrations
    /// + provider register), so reusing it across queries on the
    /// same snapshot is a large speedup for warm BM25 / vector
    /// SQL where the kernel itself runs in microseconds.
    ///
    /// Invalidation is automatic: every commit publishes a new
    /// `Arc<ManifestSnapshot>` via `advance_manifest`, so on the next
    /// `query_sql` the `Arc::ptr_eq` check fails and the cache
    /// is rebuilt against the fresh snapshot.
    pub(super) sql_session_cache: Mutex<Option<(Arc<ManifestSnapshot>, SessionContext)>>,
    /// The session every SQL context of this table's readers starts from,
    /// built once and copied per context: the same [`SessionTemplate`] a
    /// catalog connection plans its statements in.
    pub(super) sql_session_template: SessionTemplate,
    /// Deterministic scalar SQL logical plans keyed by statement text and
    /// manifest identity. Physical plans are intentionally rebuilt so fresh
    /// tombstone overlays and query-stable functions retain their semantics.
    pub(super) sql_logical_plan_cache:
        Mutex<Option<(Arc<ManifestSnapshot>, HashMap<String, LogicalPlan>)>>,
    /// Bounded decoded-row cache shared by all readers of this immutable
    /// supertable handle.
    pub(super) decoded_scalar_cache: DecodedScalarCache,
    /// Table-wide value counts carried from snapshot to snapshot, so the
    /// first statement after a commit merges only the superfiles it changed.
    pub(super) value_count_carry: Arc<ValueCountCarry>,
    /// Statistics of superfiles' deleted rows, kept across statements so a
    /// statement reads only the rows deleted since one before.
    pub(super) deleted_stats: Arc<DeletedStatsCache>,
    /// Per-generation cache of global BM25 idf per (column, term),
    /// shared by every reader minted from this handle so repeat
    /// queries skip the dictionary gather
    /// fan — see [`GlobalIdfCache`].
    pub(super) global_idf_cache: GlobalIdfCache,
    /// Per-process reader-side cache of per-superfile tombstone
    /// bitmaps. `Some` when storage is attached (the cache
    /// fetches sidecars from `superfiles/<id>.tombstones`);
    /// `None` for in-memory-only supertables where no sidecars
    /// can exist. Query paths read through this cache before
    /// returning per-superfile hits; writers invalidate cached
    /// entries after each successful sidecar CAS-PUT.
    pub(super) tombstone_cache: Option<Arc<SidecarCache>>,
    /// Fresh `supertable_handle_id` minted at handle
    /// construction. Used as the `lease.owner` identifier on
    /// every WAL this process drives. Not the OS PID — we need
    /// uniqueness across restarts on the same PID AND across
    /// multiple handles within one process (a process that
    /// opens five supertables holds five distinct ids). Minted
    /// via `IdGenerator::next_id()` once at create / open.
    pub(super) handle_id: crate::supertable::wal::state_doc::SupertableHandleId,
    /// Hidden sibling supertable storing vectors only, partitioned by
    /// global centroids so unfiltered search can route by nearest cell.
    pub(super) vector_index_table: Option<Arc<Supertable>>,
    /// Hidden companion tables beside this one, by purpose: those the
    /// manifest recorded at open, and any re-attached since. Empty on a
    /// table without companions and on every hidden table. See
    /// [`CompanionSlot`].
    pub(super) companions: Mutex<BTreeMap<String, CompanionSlot>>,
    /// Set once at open when the hidden vector index is **configured and
    /// materialized** (its storage pointer exists) but fails to load/open — i.e.
    /// present-but-broken, distinct from never-configured or not-yet-drained
    /// (both leave `vector_index_table = None` with this unset). Vector search
    /// errors on a broken index rather than silently brute-scanning the user
    /// table; a genuinely absent index still falls back. Unset for the hidden
    /// table's own inner (no nested index).
    pub(super) hidden_index_open_error: std::sync::OnceLock<String>,
    /// Last time the read path checked the storage manifest pointer
    /// for freshness, under [`Consistency::BoundedStaleness`]. `None`
    /// until the first check (so the first query always refreshes).
    /// Unused for [`Consistency::Strong`] (always checks) and
    /// [`Consistency::Snapshot`] (never checks).
    pub(super) last_pointer_check: Mutex<Option<Instant>>,
    /// When [`Supertable::read_pointer_ahead`] last started a read. That read
    /// holds the lock until it ends, however it ends, so one runs at a time.
    pub(super) pointer_read_ahead: Arc<AsyncMutex<Option<Instant>>>,
    /// Etag of the manifest pointer from this handle's last storage
    /// probe. Powers the conditional (`If-None-Match`) freshness
    /// probe in [`Supertable::refresh`]: an unchanged pointer answers
    /// as a bodyless 304 instead of a full read. `None` until the
    /// first probe, and stale right after this process's own commits
    /// (which rewrite the pointer without capturing its new etag) —
    /// the next probe then takes the full-read path and re-seeds it.
    pub(super) last_pointer_etag: Mutex<Option<String>>,
    /// Keys this handle's commits dropped since its last deferred sweep was scheduled. Every
    /// pointer-swapping commit adds to it (`note_superseded`); scheduling a sweep takes it all.
    pub(super) superseded: Mutex<Superseded>,
    /// Keeps this handle's sweeps from deleting an object one of its publishes names: a sweep
    /// holds it for one batch at a time, from reading the latest manifest to that batch's last
    /// delete, a publish from its check to its pointer swap.
    pub(super) reclaim_fence: Arc<ReclaimFence>,
    /// The superfiles of the manifest with this id, kept for the disk cache's eviction so it is
    /// built once per manifest and not per eviction (`live_superfiles`).
    live_superfiles: Mutex<Option<(u64, Arc<FxHashSet<SuperfileUri>>)>>,
    /// Set once this handle's pointer is seen deleted — its table was dropped
    /// and purged elsewhere. Latched: the handle can only be discarded, and
    /// `Connection::open_table` checks this before serving it from cache.
    pub(super) pointer_vanished: OnceLock<()>,
    /// Whether this handle's commits lost a race recently; see [`CommitContention`].
    pub(super) commit_contention: CommitContention,
    /// Set the first time a vector search through this handle leaves out
    /// hits whose `_id` no user superfile owns. A table that holds such
    /// rows reaches them on many searches, so the warning is said once per
    /// handle rather than once per search.
    pub(super) unowned_hits_warned: OnceLock<()>,
    /// Mutation WALs this handle left short of `Complete` after their rows
    /// were retired, which it finishes itself rather than waiting for the
    /// next open's recovery sweep. See [`crate::supertable::wal::unfinished`].
    pub(super) unfinished_wals: UnfinishedWals,
    /// The answers [`Supertable::may_match`] gave over the latest snapshot,
    /// returned again for the same predicate without planning.
    pub(super) may_match_answers: MayMatchAnswers,
    /// Cached SQL schemas, keyed by the `schema_id` they were built from:
    /// a pure function of the table's schema, rebuilt when it changes and
    /// otherwise shared (unlike `sql_session_cache`, which follows the
    /// snapshot). See [`SqlSchemas`].
    pub(super) sql_schemas: ArcSwapOption<(u32, Arc<SqlSchemas>)>,
    /// Decoded hidden deleted-`_id` set, cached per hidden manifest version.
    /// The set is a deliberate duplicate of the user-table tombstones, carried
    /// INLINE in the hidden manifest so hidden vector search drops deleted rows
    /// from resident bytes instead of GETting the user table's tombstones on
    /// every query. Caching only adds the `SidecarCache`-style discipline on
    /// top: decode the inline bytes once per manifest version, not once per
    /// query. Keyed by `manifest_id`, which bumps on every deleted-id stamp.
    pub(super) hidden_deleted_cache: Mutex<Option<(u64, Arc<Vec<i128>>)>>,
    /// Term-index slice and tier objects this handle has found on storage,
    /// by content hash: maintenance checks that the objects its root names
    /// are there, and asks storage only about the ones not found before.
    pub(super) term_index_objects_seen: Mutex<HashSet<ContentHash>>,
    /// Compaction commits' leftovers being dropped off their path, joined
    /// before a pass returns and, failing that, when the table goes. See
    /// [`RetiredScratch`].
    pub(super) retired_scratch: RetiredScratch,
    /// One-shot pauses in this table's commits; see [`PausePoint`].
    #[cfg(test)]
    pub(super) test_pauses: Mutex<HashMap<PausePoint, PublishPause>>,
    /// Appends rebuilt because the schema moved under their build.
    #[cfg(test)]
    pub(super) schema_rebuilds: AtomicUsize,
    /// Appends rebuilt because another writer gave the table its vector
    /// grid while they trained one.
    #[cfg(test)]
    pub(super) grid_rebuilds: AtomicUsize,
}

/// Where in a commit a test may pause it, so another commit, or a look at
/// the handle, lands in that window.
#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum PausePoint {
    /// Compaction won its pointer swap; the manifest is not yet stored in
    /// memory.
    CompactionBeforeStore,
    /// Compaction stored its manifest in memory; nothing after it has run.
    CompactionAfterStore,
    /// A shared append built its superfiles and is about to publish them.
    AppendBeforePublish,
    /// A ranked full-text query has planned which superfiles it reads and
    /// whether any has deleted rows; no superfile is read yet.
    FtsAfterPlan,
    /// A `WHERE` a search ranks within has resolved its scope, which is not
    /// yet returned.
    ScopeResolved,
}

/// A one-shot pause at one [`PausePoint`].
#[cfg(test)]
pub(super) struct PublishPause {
    /// Told when the commit reaches the pause.
    reached: Sender<()>,
    /// Waited on before the commit goes on.
    resume: Arc<Notify>,
}

/// What a table handle knows of one hidden companion table.
#[derive(Clone)]
pub(super) enum CompanionSlot {
    /// Open, at `prefix` under the table's storage.
    Open {
        prefix: String,
        table: Arc<Supertable>,
    },
    /// Recorded at `prefix` but not open: its open failed, at the table's
    /// open or on the last ask. The next ask opens it again, so a
    /// transient failure heals without reopening the table.
    Unopened { prefix: String },
    /// Looked for and not there: the manifest records no companion of the
    /// purpose and none is stored under the table. Companions are made only
    /// when a table is created, so this holds for the handle's life.
    Absent,
}

impl SupertableInner {
    /// Arm a one-shot pause at `point` of this table's next commit to reach
    /// it. The receiver hears when the commit gets there; notifying the
    /// returned handle lets it go on.
    #[cfg(test)]
    pub(super) fn arm_pause(&self, point: PausePoint) -> (Receiver<()>, Arc<Notify>) {
        let (reached, heard) = channel();
        let resume = Arc::new(Notify::new());
        self.test_pauses
            .lock()
            .expect("test_pauses mutex poisoned")
            .insert(
                point,
                PublishPause {
                    reached,
                    resume: Arc::clone(&resume),
                },
            );
        (heard, resume)
    }

    /// Wait at the pause [`Self::arm_pause`] armed at `point`, if any.
    #[cfg(test)]
    pub(super) async fn pause_at(&self, point: PausePoint) {
        let pause = self
            .test_pauses
            .lock()
            .expect("test_pauses mutex poisoned")
            .remove(&point);
        if let Some(pause) = pause {
            // The test may have stopped listening; the pause still holds.
            let _ = pause.reached.send(());
            pause.resume.notified().await;
        }
    }

    /// Serve `next` from this handle unless it already serves a newer
    /// manifest. Returns whether `next` took.
    ///
    /// Every commit stores the manifest it published once its pointer swap
    /// lands, and two commits in one process — an append and a compaction,
    /// say — can store in the other order from the one they swapped in. An
    /// unconditional store would then put the older manifest back, and the
    /// handle would stop serving rows that were committed and acknowledged
    /// until something refreshed it. A published manifest's id is unique and
    /// grows with every swap, so the larger id is the newer manifest.
    pub(super) fn advance_manifest(&self, next: Arc<ManifestSnapshot>) -> bool {
        let mut took = false;
        self.manifest.rcu(|current| {
            took = next.get_manifest_id() > current.get_manifest_id();
            if took {
                Arc::clone(&next)
            } else {
                Arc::clone(current)
            }
        });
        took
    }

    /// Replace this handle's manifest with `derive` of it, on a table with no
    /// storage. With no pointer to swap, the in-memory manifest is the
    /// table, so a change is derived from the manifest it replaces and
    /// swapped in only if that manifest is still the one served; otherwise
    /// it is derived again from the one that replaced it. A stamp that
    /// changes no superfile keeps the manifest's id, which is why this path
    /// cannot use [`Self::advance_manifest`].
    pub(super) fn update_manifest<E>(
        &self,
        mut derive: impl FnMut(&ManifestSnapshot) -> Result<ManifestSnapshot, E>,
    ) -> Result<(), E> {
        loop {
            let current = self.manifest.load_full();
            let next = Arc::new(derive(&current)?);
            let previous = self.manifest.compare_and_swap(&current, next);
            if Arc::ptr_eq(&previous, &current) {
                return Ok(());
            }
        }
    }

    /// Builder options for a superfile this table is about to commit: the
    /// static configuration plus the table-wide FTS length statistics as
    /// of the current manifest, so the new file bakes — and is scored at
    /// — the corpus average rather than its own.
    pub(super) fn builder_options(&self) -> BuilderOptions {
        builder_options_of(&self.manifest.load())
    }

    /// Runtime driving the sync API's async kernels when the caller
    /// isn't already on a tokio runtime. Process-wide — see
    /// [`shared_query_runtime`].
    pub(super) fn query_runtime(&self) -> Arc<Runtime> {
        shared_io_runtime()
    }

    /// Latch the purged observation when a commit's pointer fence finds the
    /// pointer gone, so this handle reads as dead to
    /// [`Supertable::pointer_vanished`] no matter which path noticed first.
    ///
    /// The read path's freshness probe is otherwise the only writer of that
    /// latch, which leaves a handle that has only ever *written* permanently
    /// stuck: the commit refuses correctly, but nothing marks the handle, so
    /// the catalog keeps serving it from cache and every later commit fences
    /// against a location a re-create has already replaced. Non-vanish errors
    /// are left alone — contention and storage faults are recoverable, and
    /// this latch never clears.
    pub(super) fn note_commit_error(&self, err: &CommitError) {
        if matches!(err, CommitError::PointerVanished) {
            let _ = self.pointer_vanished.set(());
        }
    }

    /// The table's cached SQL schemas, built once from the immutable options.
    /// Cheap `Arc` clone on every call after the first.
    pub(super) fn sql_schemas(&self) -> Arc<SqlSchemas> {
        self.sql_schemas_of(&self.manifest.load())
    }

    /// The SQL schemas of `manifest`, a snapshot of this table, cached by its schema id.
    pub(super) fn sql_schemas_of(&self, manifest: &ManifestSnapshot) -> Arc<SqlSchemas> {
        let schema_id = manifest.table_schema().schema_id();
        if let Some(cached) = self.sql_schemas.load().as_ref()
            && cached.0 == schema_id
        {
            return Arc::clone(&cached.1);
        }
        let built = Arc::new(build_sql_schemas(manifest));
        self.sql_schemas
            .store(Some(Arc::new((schema_id, Arc::clone(&built)))));
        built
    }

    /// Push the current manifest's tombstone-seq view into the
    /// sidecar cache. Called wherever a newer manifest is swapped
    /// into `self.manifest` (refresh, commit, mutation stamp) so the
    /// cache's freshness authority tracks the snapshot readers pin.
    /// No-op when the cache's view is already at (or past) the
    /// current manifest — the common every-query case, kept clone-free.
    pub(crate) fn reconcile_tombstone_seqs(&self) {
        let Some(cache) = self.tombstone_cache.as_ref() else {
            return;
        };
        let manifest = self.manifest.load();
        if manifest.manifest_id <= cache.view_manifest_id() {
            return;
        }
        cache.reconcile(tombstone_seq_view(&manifest));
    }

    /// Re-read the manifest pointer from storage and advance this supertable's in-memory state to
    /// whatever it now names.
    ///
    /// The pointer is probed with the last etag this handle saw, so an unchanged pointer answers
    /// without a body. When it has advanced, the new manifest list is loaded, the parts that did
    /// not change are inherited from the current `ManifestSnapshot` by content hash, only the
    /// newly-referenced parts are fetched, and the resulting `ManifestSnapshot` is swapped in.
    /// A `SupertableReader` built before the swap keeps the snapshot it pinned and never sees it.
    ///
    /// Three outcomes:
    ///
    /// - i) `Ok(true)` when a newer manifest was loaded and swapped in.
    /// - ii) `Ok(false)` when there was nothing newer to load, either because the pointer had not
    ///   moved or because this process's own commit already put that version in memory.
    /// - iii) `Err(PointerVanished)` when the pointer is gone, which also latches
    ///   `pointer_vanished` on this handle.
    ///
    /// Lives on the inner because the deferred storage reclaim holds only an `Arc<SupertableInner>`
    /// and still has to resolve the committed manifest when it fires.
    /// [`Supertable::refresh`] is the handle-level spelling of the same call.
    #[cfg_attr(
        feature = "detailed-tracing",
        tracing::instrument(
            name = "manifest.refresh",
            skip_all,
            fields(
                role = self.role.as_str(),
                outcome = tracing::field::Empty,
                manifest_id = tracing::field::Empty
            )
        )
    )]
    pub(super) async fn refresh(&self) -> Result<bool, ManifestLoadError> {
        let storage = self
            .options
            .storage
            .as_ref()
            // With no storage attached there is no pointer to refresh against. The read path stops
            // before this (`pointer_refresh_due` is false without storage), so only a direct caller
            // ever sees the error.
            .ok_or(ManifestLoadError::NoLoaderAttached)?
            .clone();

        // Probing with the last-seen etag keeps the steady-state cost of a freshness check at one
        // roundtrip: an unchanged pointer answers as a bodyless 304, with nothing to transfer or
        // parse.
        let prev_etag = self
            .last_pointer_etag
            .lock()
            .expect("last_pointer_etag mutex poisoned")
            .clone();
        let probe = probe_pointer(storage.as_ref(), prev_etag.as_deref()).await?;
        let (pointer, meta) = match probe {
            // An absent pointer means the table was dropped, with or without purge, never that it has not been
            // committed yet: this handle exists, and every path that builds one over storage
            // already has a pointer by then, since `open` fails with `PointerNotFound` without one
            // and `create` publishes an empty manifest first.
            PointerProbe::Absent => {
                record("outcome", "pointer_vanished");
                let _ = self.pointer_vanished.set(());
                return Err(ManifestLoadError::PointerVanished);
            }
            // The steady state: one conditional roundtrip, no body, no parse.
            PointerProbe::NotModified => {
                record("outcome", "not_modified");
                return Ok(false);
            }
            PointerProbe::Read(pointer, meta) => (pointer, meta),
        };

        // The etag is recorded only once this pointer version has actually been accounted for,
        // meaning after a successful load or when the in-memory state already covers it. Recording
        // it before the load would leave the etag ahead of the snapshot whenever the load fails,
        // say because a manifest is not yet visible to this process, and the next conditional probe
        // would then answer `NotModified` and never retry. That pins the handle to the pre-commit
        // manifest and serves its rows as empty, for good.
        //
        // Swapped in only over the snapshot it was loaded from: if a statistics read swapped in
        // another meanwhile (`load_statistics`), the load runs again from that one, keeping them.
        loop {
            let current = self.manifest.load_full();
            let manifest = match ManifestSnapshot::load_with_pointer(
                Some(Arc::clone(&current)),
                Arc::clone(&storage),
                None,
                pointer.clone(),
            )
            .await
            {
                Ok(manifest) => manifest,
                // The pointer moved but the in-memory state already covers that version, which is
                // what this process's own commit leaves behind. Nothing newer to load, so record
                // the etag and let the next probe be a cheap 304.
                Err(ManifestLoadError::AlreadyLoaded) => {
                    record("outcome", "already_loaded");
                    *self
                        .last_pointer_etag
                        .lock()
                        .expect("last_pointer_etag mutex poisoned") = meta.etag.clone();
                    return Ok(false);
                }
                // Leaving the etag unchanged on a failed load is what makes the next probe read the
                // pointer again and retry, instead of short-circuiting to a 304.
                Err(err) => return Err(err),
            };
            if Arc::ptr_eq(
                &self.manifest.compare_and_swap(&current, manifest),
                &current,
            ) {
                break;
            }
        }

        self.reconcile_tombstone_seqs();

        *self
            .last_pointer_etag
            .lock()
            .expect("last_pointer_etag mutex poisoned") = meta.etag.clone();

        let manifest_id = self.manifest.load().manifest_id;
        record("outcome", "advanced");
        record("manifest_id", manifest_id);
        debug!(manifest_id, "refreshed manifest");

        Ok(true)
    }
}

impl Supertable {
    // Interim options-based constructor — not on the curated public surface
    // (the catalog `create_table` supersedes it). `pub` under `test-helpers`
    // so tests/benches reach it directly; `pub(crate)` otherwise, where the
    // catalog `Connection` calls it internally.
    test_visible! {
    /// Create-or-open from validated options.
    ///
    /// Behaviour:
    ///
    /// - **No storage attached** → fresh in-memory handle, no
    ///   I/O. Empty manifest; recovery is a no-op.
    /// - **Storage attached, no pointer file** → fresh
    ///   storage-backed handle. Empty manifest; recovery sweep
    ///   runs in case prior peer processes left stray WALs.
    /// - **Storage attached, pointer file present** →
    ///   transparently delegates to [`Supertable::open`]. Loads
    ///   the existing manifest list + parts and runs the
    ///   recovery sweep. This closes the "create silently
    ///   shadows existing committed state" footgun.
    ///
    /// Sync API. Internally bridges to async I/O for the
    /// pointer probe + the open delegation via the same
    /// `Handle::try_current() + block_in_place` pattern the
    /// rest of the supertable's sync paths use. Works from
    /// sync `#[test]` contexts and from multi-thread
    /// `#[tokio::test]` contexts. In-memory creates avoid the
    /// open-time sweep bridge entirely because no WAL/GC I/O can
    /// exist without attached storage.
    fn create(options: SupertableOptions) -> Result<Self, OpenError> {
        bridge_sync_to_async(Self::create_async(options))
    }
    }

    // Interim options-based open — internal counterpart of `create`; the
    // catalog `Connection` calls it internally, tests/benches reach it via
    // `test-helpers`.
    test_visible! {
    /// Open a persisted supertable.
    ///
    /// Reads the pointer file at
    /// `<root>/_supertable/current` via the storage provider
    /// attached on `options`, parses the manifest list, and
    /// eager-fetches every manifest part in parallel (the default;
    /// `options.eager_load_threshold_parts` below the part count opts
    /// into lazy loading). Open therefore scales with manifest size,
    /// and queries on the returned handle pay no serial manifest GETs.
    /// The returned `Supertable` is ready to serve queries from the
    /// snapshot at the pointer's `manifest_id`.
    ///
    /// A genuinely absent pointer is a [`ManifestLoadError::PointerNotFound`]
    /// error, not an empty table: `create` persists the initial pointer, so
    /// a registered table always has one, and a missing pointer is the
    /// open-or-create trigger (or a lost pointer) — surfaced, never masked
    /// as a silently-empty table.
    ///
    /// Errors:
    /// - [`OpenError::ManifestLoadError`] for manifest load failures,
    ///   including a missing pointer (`PointerNotFound`), parse, corruption,
    ///   or fetch.
    /// - [`OpenError::Build`] if `options.storage` is `None`
    ///   (open requires a storage backend).
    /// - [`OpenError::Storage`], [`OpenError::ManifestListParse`],
    ///   [`OpenError::ContentHashMismatch`],
    ///   [`OpenError::ManifestPartLoad`] for fetch / parse
    ///   failures.
    ///
    /// Sync public API. Internally bridges to the async storage I/O
    /// via the same `Handle::try_current() + block_in_place` pattern
    /// as the rest of the supertable's sync surface.
    fn open(options: SupertableOptions) -> Result<Self, OpenError> {
        bridge_on_runtime(Self::open_async(options), &shared_io_runtime())
    }
    }

    /// Async open kernel. Sync [`Supertable::open`] bridges here.
    pub(crate) async fn open_async(options: SupertableOptions) -> Result<Self, OpenError> {
        Self::open_with_role(options, TableRole::User).await
    }

    /// [`Self::open_async`] for a table playing `role`: the user's table,
    /// or a companion opened beside one.
    async fn open_with_role(
        options: SupertableOptions,
        role: TableRole,
    ) -> Result<Self, OpenError> {
        // Until the table registers, no table names its cached files, and its vector index and
        // companions open first: eviction goes by last read until it is open.
        let _opening = options
            .disk_cache
            .as_ref()
            .map(|cache| cache.opening_table());
        let storage = options
            .storage
            .as_ref()
            .ok_or_else(|| {
                OpenError::Build(BuildError::Store(
                    "Supertable::open requires options.storage; \
                     attach via .with_storage(...) before calling open"
                        .into(),
                ))
            })?
            .clone();
        let options_arc = Arc::new(options);
        // The pointer read here is the handle's first freshness check: the
        // snapshot is as fresh as the moment it was asked for, so the first
        // query need not read the pointer again (see `pointer_refresh_due`).
        // Stamped before the request, the check can only look older than it
        // is, which keeps the staleness bound.
        let pointer_checked_at = Instant::now();
        let (pointer, pointer_meta) = read_pointer(storage.as_ref())
            .await?
            .ok_or(ManifestLoadError::PointerNotFound)?;
        let manifest =
            ManifestSnapshot::load_with_pointer(None, storage, Some(options_arc.clone()), pointer)
                .await?;
        // Resolve the hidden vector index into one of three states:
        //  * Present  — configured, materialized, opened → `Some(handle)`.
        //  * Absent   — not configured, or configured but no pointer yet
        //               (pre-first-drain) → `None`, no error. Queries fall back
        //               to the user table (its rows are the source of truth).
        //  * Broken   — configured and materialized (pointer exists) but the
        //               manifest/table won't load/open → `None` + an error.
        //               Vector queries surface the error instead of silently
        //               brute-scanning the user table.
        let (vector_index_table, hidden_index_broken) = if let Some(hidden_opts) =
            build_vector_index_options(options_arc.as_ref(), Some(manifest.as_ref()), None)
        {
            let hidden_storage = hidden_opts.storage.clone().ok_or_else(|| {
                OpenError::Build(BuildError::Store(
                    "VectorIndexSuperTable requires options.storage".into(),
                ))
            })?;
            match read_pointer(&*hidden_storage).await {
                Ok(Some(_)) => {
                    let hidden_arc = Arc::new(hidden_opts);
                    match ManifestSnapshot::load(None, hidden_storage, Some(hidden_arc.clone()))
                        .await
                    {
                        Ok(hidden_manifest) => {
                            match open_table_async(
                                hidden_arc,
                                hidden_manifest,
                                None,
                                BTreeMap::new(),
                                TableRole::VectorIndex,
                            )
                            .await
                            {
                                Ok(t) => (Some(Arc::new(t)), None),
                                Err(e) => {
                                    warn!(
                                        "supertable: hidden vector-index table failed to open: {e}"
                                    );
                                    (None, Some(e.to_string()))
                                }
                            }
                        }
                        Err(e) => {
                            warn!("supertable: hidden vector-index manifest failed to load: {e}");
                            (None, Some(e.to_string()))
                        }
                    }
                }
                // A consumer-memory-mode handle must not bootstrap-create the
                // sibling: its user summaries hydrate stripped, so the grid
                // can't be trained here and the create would durably stamp a
                // default (non-VectorCell) partition strategy. Absent is
                // correct — queries fall back to the user fan until a writer
                // handle materializes the index.
                Ok(None) if options_arc.summary_centroids_from_superfiles => (None, None),
                Ok(None) => {
                    match create_table_async(
                        hidden_opts,
                        None,
                        None,
                        BTreeMap::new(),
                        BTreeMap::new(),
                        TableRole::VectorIndex,
                    )
                    .await
                    {
                        Ok(table) => (Some(Arc::new(table)), None),
                        Err(e) => {
                            // Surface a genuine bootstrap failure as Broken (carry the
                            // error) rather than Absent, matching the sibling arms —
                            // otherwise a storage fault silently degrades to full scan.
                            warn!("supertable: hidden vector-index bootstrap-create failed: {e}");
                            (None, Some(e.to_string()))
                        }
                    }
                }
                Err(e) => {
                    warn!("supertable: hidden vector-index pointer unreadable: {e}");
                    (None, Some(e.to_string()))
                }
            }
        } else {
            (None, None)
        };
        // Companions open beside the table but never fail its open: a
        // companion no query of this table reads must not make the table
        // unreachable. One that fails is logged and left for the caller that
        // asks for it ([`Self::companion`]) to see the error.
        //
        // The term index's root is read meanwhile, and then its slices' block
        // indexes, within a budget of a few rounds of reads (see
        // `TermIndex::preload_block_indexes`): every text query routed by it
        // reads the root first, and a lookup the block index of each slice it
        // reads, so a query right after the open would otherwise wait for each
        // in turn. The open waits for them, a few round trips after the root,
        // so none is still reading once it returns: read in the background,
        // they would land in the first query, beside its own reads.
        // A root or index that fails to load is left to the query, which reads
        // it again and reports the error.
        let term_index_manifest = Arc::clone(&manifest);
        let load_term_index = async move {
            match term_index_manifest.term_index().await {
                Ok(Some(index)) => index.preload_block_indexes().await,
                Ok(None) => {}
                Err(error) => {
                    debug!(%error, "term index root unread at open; the first query reads it");
                }
            }
        };
        let open_handle = async {
            let companions = open_recorded_companions(options_arc.as_ref(), &manifest).await;
            #[cfg(test)]
            if role == TableRole::User {
                run_open_probe_for_test(options_arc.as_ref());
            }
            open_table_async(
                Arc::clone(&options_arc),
                Arc::clone(&manifest),
                vector_index_table,
                companions,
                role,
            )
            .await
        };
        let (handle, ()) = tokio::join!(open_handle, load_term_index);
        let handle = handle?;
        *handle.last_pointer_check() = Some(pointer_checked_at);
        *handle
            .inner
            .last_pointer_etag
            .lock()
            .expect("last_pointer_etag mutex poisoned") = pointer_meta.etag;
        if let Some(err) = hidden_index_broken {
            let _ = handle.inner.hidden_index_open_error.set(err);
        }
        // The manifests are loaded now, so the attached disk cache's budget
        // can be checked against the real footprint (user + hidden index).
        handle.warn_if_cache_budget_below_footprint();
        debug!(
            manifest_id = handle.inner.manifest.load().manifest_id,
            "opened supertable"
        );
        Ok(handle)
    }

    /// Async create kernel. Sync [`Supertable::create`] bridges here.
    pub(crate) async fn create_async(options: SupertableOptions) -> Result<Self, OpenError> {
        Self::create_with_role(options, TableRole::User).await
    }

    /// [`Self::create_async`] for a table playing `role`: the user's table,
    /// or a companion created beside one.
    async fn create_with_role(
        options: SupertableOptions,
        role: TableRole,
    ) -> Result<Self, OpenError> {
        if let Some(storage) = options.storage.as_ref() {
            let probe = Arc::clone(storage);
            match read_pointer(&*probe).await {
                Ok(Some(_pointer)) => return Self::open_with_role(options, role).await,
                Ok(None) => {}
                Err(e) => {
                    return Err(OpenError::Storage(StorageError::Permanent {
                        uri: "_supertable/current".into(),
                        source: Box::new(std::io::Error::other(format!("{e}"))),
                    }));
                }
            }
        }
        let vector_index_storage_prefix = if options.vector_columns.is_empty() {
            None
        } else {
            Some(generate_vector_index_storage_prefix())
        };
        let vector_index_table = if let Some(ref prefix) = vector_index_storage_prefix {
            if let Some(hidden_opts) =
                build_vector_index_options(&options, None, Some(prefix.as_str()))
            {
                Some(Arc::new(
                    create_table_async(
                        hidden_opts,
                        None,
                        Some(prefix.clone()),
                        BTreeMap::new(),
                        BTreeMap::new(),
                        TableRole::VectorIndex,
                    )
                    .await?,
                ))
            } else {
                None
            }
        } else {
            None
        };
        // Companions are hidden tables made the same way: each created
        // first under its own prefix, then recorded on the user manifest the
        // create below persists, so a manifest never names a companion that
        // does not exist.
        let mut companion_prefixes = BTreeMap::new();
        let mut companions = BTreeMap::new();
        for spec in &options.companions {
            let prefix = hidden_table_prefix(&spec.purpose);
            let opts = hidden_table_options(
                &options,
                &prefix,
                Arc::clone(&spec.schema),
                spec.fts_columns.clone(),
                spec.vector_columns.clone(),
            )?;
            let table = Box::pin(Self::create_with_role(opts, TableRole::Companion)).await?;
            companion_prefixes.insert(spec.purpose.clone(), prefix.clone());
            companions.insert(
                spec.purpose.clone(),
                CompanionSlot::Open {
                    prefix,
                    table: Arc::new(table),
                },
            );
        }
        create_table_async(
            options,
            vector_index_table,
            vector_index_storage_prefix,
            companion_prefixes,
            companions,
            role,
        )
        .await
    }

    /// Re-read the manifest pointer from storage and advance this supertable to whatever it names.
    /// See [`SupertableInner::refresh`] for the mechanism and the three outcomes.
    ///
    /// Not a public verb, despite the name. Freshness is engine-driven through
    /// [`Supertable::ensure_fresh`] on the read path and governed by
    /// [`crate::supertable::options::Consistency`]; this is the call underneath that drives the
    /// pointer re-check.
    pub(crate) async fn refresh(&self) -> Result<bool, ManifestLoadError> {
        self.inner.refresh().await
    }

    /// What the current manifest's superfiles hold. `None` when it is not
    /// known from memory: a lazily loaded manifest lists only some of them,
    /// and an older entry does not record its size.
    pub(crate) fn committed_size(&self) -> Option<TableSize> {
        let manifest = self.inner.manifest.load();
        let mut size = TableSize::default();
        for superfile in manifest.complete_flat_superfiles()? {
            let offsets = superfile.subsection_offsets.as_ref()?;
            let indexes = [offsets.vec, offsets.fts]
                .into_iter()
                .flatten()
                .map(|(_, len)| len)
                .sum::<u64>();
            size.rows += superfile.n_docs;
            size.scan_bytes += offsets.total_size.saturating_sub(indexes);
        }
        Some(size)
    }

    /// Current manifest's id, without pinning a reader. Useful for
    /// observability + tests that want to assert "a commit
    /// happened" without holding a snapshot.
    #[cfg(any(test, feature = "test-helpers"))]
    pub fn manifest_id(&self) -> u64 {
        self.inner.manifest.load().manifest_id
    }

    test_visible! {
    /// Pinned reader. Captures the current manifest at construction
    /// and holds it for its lifetime. New commits don't affect a
    /// live reader; closing + reopening picks up later commits.
    ///
    /// Applies the read-consistency policy ([`Supertable::ensure_fresh`])
    /// before pinning, so the reader observes the freshest manifest
    /// the configured
    /// [`Consistency`](crate::supertable::options::Consistency) allows.
    /// No-op for an in-memory supertable and under `Snapshot`.
    ///
    /// Fails with [`ManifestLoadError::PointerVanished`] once the freshness
    /// check above finds this handle's table dropped and purged. Pinning past
    /// that point serves rows of a table that no longer exists: the snapshot
    /// still names the deleted superfiles, and a warm disk cache answers from
    /// bytes the purge removed, so the reads succeed silently for as long as
    /// the handle is held. Callers that resolve by name recover on their next
    /// lookup; one holding this handle has nothing to re-resolve, so refusing
    /// is the only correct answer.
    fn reader(&self) -> Result<SupertableReader, ManifestLoadError> {
        self.ensure_fresh()?;
        if self.pointer_vanished() {
            return Err(ManifestLoadError::PointerVanished);
        }
        Ok(self.pinned_reader())
    }
    }

    test_visible! {
    /// Pin the current in-memory manifest without a storage freshness check.
    /// Hidden vector queries use this for slow-state residency while their
    /// fast delete/watermark refresh runs concurrently with data I/O.
    ///
    /// Consults the caller's [`with_op_stats`] scope — valid only on the
    /// thread that opened the scope, which the public search entry points
    /// (reader mint on the caller's thread) satisfy. Mid-query mints run
    /// on runtime threads where the scope's thread-local is invisible, so
    /// they go through [`Self::pinned_reader_with`] and inherit the outer
    /// reader's collector instead.
    fn pinned_reader(&self) -> SupertableReader {
        self.pinned_reader_with(op_stats::current())
    }
    }

    /// [`Self::pinned_reader`] with an explicitly supplied per-query
    /// collector — the mint for readers created *mid-query* (the hidden
    /// vector-index legs), which must inherit the driving reader's
    /// collector rather than consult a thread-local that runtime threads
    /// never see.
    pub(crate) fn pinned_reader_with(
        &self,
        op_stats: Option<Arc<OpStatsCollector>>,
    ) -> SupertableReader {
        let manifest = self.inner.manifest.load_full();
        SupertableReader {
            tombstone_cache: pinned_cache(self.inner.tombstone_cache.as_ref(), &manifest),
            manifest,
            inner: Arc::clone(&self.inner),
            op_stats,
        }
    }

    /// Which table this handle drives, for the `role` span field.
    #[cfg_attr(not(feature = "detailed-tracing"), allow(dead_code))]
    pub(crate) fn role(&self) -> TableRole {
        self.inner.role
    }

    /// Begin the [`CloseOut`] a search's root span records when it is done:
    /// the caller's op-stats collector and the storage's request ledger.
    /// Taken before the reader is minted, so the manifest check that minting
    /// may do is in the store numbers.
    pub(crate) fn close_out(&self) -> CloseOut {
        CloseOut::begin(op_stats::current, || {
            self.inner.options.storage.as_ref().map(|s| s.usage_meter())
        })
    }

    test_visible! {
    fn vector_index_table(&self) -> Option<&Arc<Supertable>> {
        self.inner.vector_index_table.as_ref()
    }
    }

    /// The hidden companion of `purpose` beside this table: `Ok(None)` when
    /// the table has none, `Err` when it has one that does not open.
    ///
    /// A companion the manifest recorded was opened with the table; one
    /// whose open failed then is opened again here, so the error is current.
    /// A purpose the manifest does not record is looked for under the
    /// table and re-attached when exactly one is stored there (see
    /// [`find_unrecorded_companion`]): the record is lost when an engine
    /// older than companions commits the table, and the directory name says
    /// what the record said. Either way the record is restored on the
    /// in-memory manifest, so this handle's next commit writes it back.
    pub(crate) fn companion(&self, purpose: &str) -> Result<Option<Supertable>, OpenError> {
        bridge_on_runtime(self.companion_async(purpose), &shared_io_runtime())
    }

    async fn companion_async(&self, purpose: &str) -> Result<Option<Supertable>, OpenError> {
        let slot = self
            .inner
            .companions
            .lock()
            .expect("companions mutex poisoned")
            .get(purpose)
            .cloned();
        let (prefix, table) = match slot {
            Some(CompanionSlot::Open { prefix, table }) => (prefix, table),
            Some(CompanionSlot::Absent) => return Ok(None),
            Some(CompanionSlot::Unopened { prefix }) => {
                let table = open_companion(&self.inner.options, &prefix)
                    .await
                    .map_err(|e| companion_open_error(purpose, e))?;
                (prefix, Arc::new(table))
            }
            None => {
                let manifest = self.inner.manifest.load_full();
                match find_unrecorded_companion(&self.inner.options, &manifest, purpose)
                    .await
                    .map_err(|e| companion_open_error(purpose, e))?
                {
                    Some((prefix, table)) => {
                        warn!(
                            purpose = %purpose,
                            prefix = %prefix,
                            "supertable: re-attached a companion the manifest had lost"
                        );
                        (prefix, Arc::new(table))
                    }
                    None => {
                        self.inner
                            .companions
                            .lock()
                            .expect("companions mutex poisoned")
                            .insert(purpose.to_owned(), CompanionSlot::Absent);
                        return Ok(None);
                    }
                }
            }
        };
        // A concurrent ask may have opened it first; serve that one so every
        // caller shares one handle.
        let table = {
            let mut slots = self
                .inner
                .companions
                .lock()
                .expect("companions mutex poisoned");
            match slots.get(purpose) {
                Some(CompanionSlot::Open { table, .. }) => Arc::clone(table),
                _ => {
                    slots.insert(
                        purpose.to_owned(),
                        CompanionSlot::Open {
                            prefix: prefix.clone(),
                            table: Arc::clone(&table),
                        },
                    );
                    table
                }
            }
        };
        self.restore_companion_record(purpose, &prefix);
        Ok(Some(Supertable::clone(&table)))
    }

    /// Record the companion of `purpose` at `prefix` on the in-memory
    /// manifest when the manifest the handle holds has lost it — re-attached
    /// after an older engine's commit, or dropped again by one since — so
    /// this handle's next commit writes it back. Changes nothing when the
    /// manifest already records the purpose.
    fn restore_companion_record(&self, purpose: &str, prefix: &str) {
        if self
            .inner
            .manifest
            .load()
            .companion_prefix(purpose)
            .is_some()
        {
            return;
        }
        self.inner.manifest.rcu(|current| {
            if current.companion_prefix(purpose).is_some() {
                Arc::clone(current)
            } else {
                Arc::new(current.with_companion(purpose, prefix))
            }
        });
    }

    test_visible! {
    /// Hidden vector-index storage prefix recorded on the user manifest.
    /// Exposed only to tests/benches that explicitly administer derived state.
    fn vector_index_storage_prefix(&self) -> Option<String> {
        self.inner
            .manifest
            .load()
            .vector_index_storage_prefix()
            .map(str::to_owned)
    }
    }

    /// Decide whether this handle's consistency policy requires a pointer read
    /// now, and claim it. Callers share the timestamp, so concurrent query
    /// paths cannot stampede storage.
    fn pointer_refresh_due(&self) -> bool {
        let Some(bound) = self.staleness_bound() else {
            return false;
        };
        // Decide and stamp under one lock, then release it before the read.
        let mut last = self.last_pointer_check();
        let due = past_bound(*last, bound);
        if due {
            *last = Some(Instant::now());
        }
        due
    }

    /// Whether a reader minted now would read the pointer first, without
    /// claiming that check: the next [`Self::ensure_fresh`] still makes it.
    pub(crate) fn pointer_refresh_pending(&self) -> bool {
        self.staleness_bound()
            .is_some_and(|bound| past_bound(*self.last_pointer_check(), bound))
    }

    /// How long this handle may serve its snapshot before it checks the
    /// pointer again: `None` when it never checks (no storage, or
    /// `Snapshot`), zero under `Strong` (it checks before every read), and
    /// the window under `BoundedStaleness`.
    fn staleness_bound(&self) -> Option<Duration> {
        self.inner.options.storage.as_ref()?;
        match self.inner.options.read_consistency {
            Consistency::Snapshot => None,
            Consistency::Strong => Some(Duration::ZERO),
            Consistency::BoundedStaleness(window) => Some(window),
        }
    }

    fn last_pointer_check(&self) -> MutexGuard<'_, Option<Instant>> {
        self.inner
            .last_pointer_check
            .lock()
            .expect("last_pointer_check mutex poisoned")
    }

    /// Async form used when freshness is one branch of a query I/O wave.
    /// Best-effort: a failed pointer read leaves the current snapshot in place.
    pub(crate) async fn ensure_fresh_async(&self) {
        if self.pointer_refresh_due() {
            let _ = self.refresh().await;
        }
    }

    /// Once half the staleness window has passed since the pointer was read,
    /// start the next read in the background, so that a table in steady use
    /// has it done before the window runs out and no query waits for it.
    ///
    /// The window keeps its meaning: a read that succeeds counts from when it
    /// started, and one that is still under way or failed counts for nothing,
    /// so a query past the window reads the pointer itself. Reads start at
    /// least half a window apart, so a failing one is not retried by every
    /// query.
    ///
    /// A table with a hidden vector index is not read ahead: a vector search
    /// pairs a snapshot of each, and refreshing one of them behind it would
    /// pair rows with an index that lacks or has dropped them.
    fn read_pointer_ahead(&self) {
        if self.vector_index_table().is_some() {
            return;
        }
        let Some(window) = self.staleness_bound() else {
            return;
        };
        let lead = window / 2;
        if self
            .last_pointer_check()
            .is_none_or(|last| last.elapsed() < lead)
        {
            return;
        }
        let Ok(mut last_started) = Arc::clone(&self.inner.pointer_read_ahead).try_lock_owned()
        else {
            return;
        };
        if last_started.is_some_and(|at| at.elapsed() < lead) {
            return;
        }
        let started = Instant::now();
        *last_started = Some(started);
        let table = self.clone();
        let read = async move {
            let _one_at_a_time = last_started;
            if let Err(e) = table.refresh().await {
                debug!(error = %e, "manifest pointer read ahead failed");
                return;
            }
            let mut last = table.last_pointer_check();
            *last = (*last).max(Some(started));
        };
        let span = detached(debug_span!(
            "manifest.read_ahead",
            origin = OpOrigin::Maintenance.as_str(),
        ));
        self.query_runtime()
            .spawn(scope_background(read).instrument(span));
    }

    /// Engine-driven read-path freshness. Applies
    /// `options.read_consistency` ([`crate::supertable::options::Consistency`]):
    /// re-checks the storage manifest pointer and advances the
    /// in-memory snapshot when a newer `manifest_id` is published, so
    /// the next [`Supertable::reader`] sees committed data without the
    /// application ever calling refresh by hand.
    ///
    /// Called at the head of every public query method. No-op for an
    /// in-memory supertable (no storage pointer) and for
    /// [`Consistency::Snapshot`](crate::supertable::options::Consistency::Snapshot).
    ///
    /// Failure handling is governed by the consistency level. Under
    /// [`Consistency::Strong`](crate::supertable::options::Consistency::Strong)
    /// a failed pointer re-check is surfaced as an error: Strong promises a
    /// fresh manifest on every query, so if that check can't complete the
    /// caller must be told rather than silently served a pinned older
    /// snapshot — which, for a handle pinned before a commit it hasn't yet
    /// observed, would return that commit's rows as an empty result. Under
    /// [`Consistency::BoundedStaleness`](crate::supertable::options::Consistency::BoundedStaleness)
    /// and `Snapshot`, staleness is acceptable by contract, so a failed probe
    /// leaves the current snapshot in place and only logs.
    pub(crate) fn ensure_fresh(&self) -> Result<(), ManifestLoadError> {
        if !self.pointer_refresh_due() {
            self.read_pointer_ahead();
            return Ok(());
        }
        if let Err(e) = bridge_on_runtime(self.refresh(), &self.query_runtime()) {
            if self.inner.options.read_consistency == Consistency::Strong {
                return Err(e);
            }
            debug!(error = %e, "manifest refresh failed; serving current snapshot");
        }
        Ok(())
    }

    /// Force the in-memory snapshot to the latest committed manifest,
    /// regardless of `read_consistency`, surfacing a failed pointer probe as
    /// an error (like [`Consistency::Strong`]) rather than serving the current
    /// snapshot.
    ///
    /// This is the freshness a *mutation* resolves its target set against.
    /// [`ensure_fresh`](Self::ensure_fresh) honors `read_consistency`, so under
    /// [`Consistency::BoundedStaleness`] it may leave the snapshot behind a
    /// peer's commit. Resolving an update/delete predicate against such a
    /// snapshot would miss a row committed after it and silently drop that
    /// row's tombstone — a lost delete, or an update that leaves the old
    /// version live beside the new one. The target set must instead agree with
    /// the manifest the commit will CAS onto, so mutations always resolve
    /// against the latest, independent of the read policy. Bounded staleness is
    /// a read-latency contract for queries; it must never cause a write to lose
    /// data.
    pub(crate) fn ensure_fresh_strong(&self) -> Result<(), ManifestLoadError> {
        if self.inner.options.storage.is_none() {
            return Ok(());
        }
        bridge_on_runtime(self.refresh(), &self.query_runtime())?;
        Ok(())
    }

    /// A reader pinned to the latest committed manifest (force-refreshed via
    /// [`ensure_fresh_strong`](Self::ensure_fresh_strong)), for resolving a
    /// mutation's target set. Unlike [`reader`](Self::reader) this ignores
    /// `read_consistency` — see `ensure_fresh_strong` for why mutations must
    /// resolve against the latest manifest.
    pub(crate) fn reader_strong(&self) -> Result<SupertableReader, ManifestLoadError> {
        self.ensure_fresh_strong()?;
        if self.pointer_vanished() {
            return Err(ManifestLoadError::PointerVanished);
        }
        Ok(self.pinned_reader())
    }

    /// Whether this handle's table was dropped and purged elsewhere, seen as
    /// its pointer disappearing during a freshness check. [`Self::ensure_fresh`]
    /// swallows errors by design, so this latch is how that fact escapes.
    pub(crate) fn pointer_vanished(&self) -> bool {
        self.inner.pointer_vanished.get().is_some()
    }

    test_visible! {
    /// Per-supertable configuration (schema, FTS / vector columns,
    /// tokenizer). Immutable for the supertable's lifetime.
    fn options(&self) -> &Arc<SupertableOptions> {
        &self.inner.options
    }
    }

    /// The user-facing Arrow schema — the columns the caller supplied.
    /// The auto-injected `_id` is not part of this schema.
    ///
    /// ```
    /// # use std::sync::Arc;
    /// # use infino::arrow_schema::{DataType, Field, Schema};
    /// # use infino::{connect, IndexSpec};
    /// # let db = connect("memory://")?;
    /// # let schema = Arc::new(Schema::new(vec![Field::new("body", DataType::LargeUtf8, false)]));
    /// # let posts = db.create_table("posts", schema, IndexSpec::new().fts("body"))?;
    /// assert_eq!(posts.schema().field(0).name(), "body");
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn schema(&self) -> SchemaRef {
        self.inner.manifest.load().user_schema()
    }

    /// Sync→async bridge for the public query surface. Mirrors the
    /// runtime handling in [`Supertable::query_sql`]: when a caller is
    /// already on a `multi_thread` runtime, reuse it via
    /// `block_in_place`; otherwise drive the future on the lazily-built
    /// `query_runtime`. Lets `vector_search` / `bm25_search` /
    /// `bm25_search_prefix` present a sync public API over the async
    /// `SupertableReader` kernels without spinning a throwaway runtime
    /// per call.
    pub(crate) fn block_on_query<F: Future>(&self, fut: F) -> F::Output {
        bridge_on_runtime(fut, &self.query_runtime())
    }

    /// Drive `fut`, built from this table's async reads (a superfile reader,
    /// its path summaries, its index readers), to its end from synchronous
    /// code, on the runtime those reads are bound to: the one whose disk cache
    /// and object-store reads wake them. Driven on any other runtime, the
    /// caller's own included, the future awaits them across runtimes, which
    /// can lose a wakeup and leave the caller waiting for good.
    ///
    /// On a thread of a multi-thread runtime it runs within
    /// `block_in_place`, so that runtime's other tasks move to its other
    /// workers; it panics on a current-thread runtime.
    pub fn block_on<F: Future>(&self, fut: F) -> F::Output {
        self.block_on_query(fut)
    }

    /// Whether this handle's current manifest carries the per-column statistics.
    pub(crate) fn statistics_loaded(&self) -> bool {
        self.inner.manifest.load().statistics_loaded()
    }

    /// Read the per-column statistics into this handle in place, once for callers arriving
    /// together, then finish what its open left to them. A no-op once they are loaded.
    ///
    /// The read-consistency policy applies first ([`Self::ensure_fresh`]), so the statistics are
    /// read for the snapshot the caller's reader then pins, not for one a refresh replaces.
    pub(crate) fn load_statistics(&self) -> Result<(), ManifestLoadError> {
        if self.statistics_loaded() {
            return Ok(());
        }
        self.ensure_fresh()?;
        if self.pointer_vanished() {
            return Err(ManifestLoadError::PointerVanished);
        }
        self.block_on_query(self.read_statistics_and_recover())
    }

    /// Read the statistics into the snapshot this handle holds now, once for callers arriving
    /// together, then finish the updates its open left to them.
    async fn read_statistics_and_recover(&self) -> Result<(), ManifestLoadError> {
        {
            let _loading = self.inner.statistics_loading.lock().await;
            // A refresh may swap in another snapshot meanwhile: the statistics are read into
            // whatever is current, and the swap retried.
            loop {
                let current = self.inner.manifest.load_full();
                if current.statistics_loaded() {
                    return Ok(());
                }
                let loaded = current.with_statistics().await?;
                if Arc::ptr_eq(
                    &self.inner.manifest.compare_and_swap(&current, loaded),
                    &current,
                ) {
                    break;
                }
            }
        }
        self.recover_unfinished().await;
        Ok(())
    }

    /// Finish the updates and deletes of the writers a takeover of fence
    /// scope `scope` just replaced, best-effort. Their plans are fenced off
    /// from here on, so they are settled without waiting for their leases to
    /// expire: an update whose new rows were already published has its old
    /// rows retired, and a plan that published nothing is dropped. Without
    /// this a writer killed between an update's two steps leaves the old rows
    /// beside the new ones until a later open of the table, since an open
    /// right after the crash finds the dead writer's lease still live. Only
    /// those plans are touched (see `recovery::settle_scope_fenced_off`).
    /// Reads the statistics first when this handle opened without them, as
    /// finishing an update needs them; that read runs the sweep an open
    /// deferred, which settles them too.
    pub(crate) fn finish_replaced_writers_mutations(&self, scope: &str) {
        if self.inner.options.storage.is_none() {
            return;
        }
        if !self.statistics_loaded() {
            if let Err(e) = self.load_statistics() {
                warn!(error = %e, "reading statistics to finish replaced writers' updates failed (best-effort)");
            }
            return;
        }
        let settled = self.block_on_query(settle_scope_fenced_off(
            self,
            scope,
            self.inner.handle_id,
            DEFAULT_LEASE_DURATION,
        ));
        if let Err(e) = settled {
            warn!(error = %e, "settling replaced writers' updates failed (best-effort)");
        }
    }

    /// Finish the updates a crashed writer left, best-effort: a failure leaves them to the next
    /// sweep.
    async fn recover_unfinished(&self) {
        if let Err(e) = self.run_recovery_sweep_once().await {
            warn!(error = %e, "recovery sweep failed (best-effort)");
        }
    }

    /// Index the superfiles the table-level term index does not list and
    /// fold its layers in runs its scratch disk holds, or of at most
    /// `unmeasured_fold_max_bytes` when the disk cannot be read (see
    /// `writer::stamp_term_index`). [`Supertable::optimize`] calls this
    /// after compaction.
    #[cfg_attr(feature = "detailed-tracing", tracing::instrument(skip_all))]
    pub(crate) fn refresh_term_index_sync(
        &self,
        unmeasured_fold_max_bytes: u64,
    ) -> Result<(), BuildError> {
        self.block_on_query(super::writer::stamp_term_index(
            &self.inner,
            unmeasured_fold_max_bytes,
        ))
    }

    /// Whether `spec` names four columns of this table of the right types
    /// (see `graph_index::check_spec`). [`Supertable::optimize`] runs this
    /// before it changes anything, so a wrong spec fails it with nothing
    /// committed.
    #[cfg(feature = "graph-index")]
    pub(crate) fn check_adjacency_spec(
        &self,
        spec: &config::AdjacencySpec,
    ) -> Result<(), BuildError> {
        super::graph_index::check_spec(&self.inner.manifest.load(), spec)
    }

    /// Build and publish the adjacency index over this edge table's rows
    /// (see `graph_index::stamp_adjacency`). Not part of the public API —
    /// [`Supertable::optimize`] calls this after compaction when its options
    /// name the edge columns.
    #[cfg(feature = "graph-index")]
    pub(crate) fn refresh_adjacency_sync(
        &self,
        spec: &config::AdjacencySpec,
    ) -> Result<(), BuildError> {
        self.block_on_query(super::graph_index::stamp_adjacency(self, spec))
    }

    /// Probe-law recalibrations of this table the memory budget refused.
    #[cfg(test)]
    pub(crate) fn recalibrations_refused(&self) -> u64 {
        self.inner.recalibrations_refused.load(Ordering::Relaxed)
    }

    /// Route undrained user superfiles into the hidden per-cell index. Not part
    /// of the public API — [`Supertable::optimize`] calls this before compact;
    /// tests and benches may invoke it directly via
    /// [`Supertable::drain_vectors_to_cells_sync`].
    #[cfg_attr(feature = "detailed-tracing", tracing::instrument(skip_all))]
    pub(crate) fn drain_hidden_vector_cells_sync(&self) -> Result<(), BuildError> {
        let Some(hidden) = self.inner.vector_index_table.as_ref() else {
            return Ok(());
        };
        bridge_on_runtime(
            super::writer::drain_waiting_user_superfiles(
                Arc::clone(&self.inner),
                Arc::clone(&hidden.inner),
            ),
            &self.query_runtime(),
        )?;
        // The drain writes the hidden per-cell index — roughly a second
        // copy of the vector payload — so the footprint grows.
        self.warn_if_cache_budget_below_footprint();
        Ok(())
    }

    /// Eagerly (re)build the centroid-router graph once a mutation has settled
    /// the hidden centroids, publishing it stamped with the resulting hidden
    /// manifest generation so a steady-state `ivf_router = centroid_graph`
    /// query loads a matching-generation graph instead of building on the hot
    /// path. Gated on the router being enabled, so a table that never uses it
    /// pays nothing. Best-effort: the stamp + lazy query rebuild remain the
    /// correctness guarantee, so a build failure here is logged, not
    /// propagated. Call at the OUTERMOST settle point of a mutation cycle — a
    /// standalone drain after the drain, `optimize` after its compaction — so
    /// the graph is built once, at the final generation, and an
    /// intermediate-generation graph is not built only to be superseded.
    #[cfg_attr(feature = "detailed-tracing", tracing::instrument(skip_all))]
    pub(crate) fn refresh_centroid_router_cache(&self) {
        let vcfg = &config::global().vector;
        let Some(column) = crate::supertable::query::vector::select_eager_router_column(
            vcfg.search_mode,
            vcfg.ivf_router,
            &self.inner.manifest.load().vector_configs(),
        ) else {
            return;
        };
        let Some(hidden) = self.inner.vector_index_table.as_ref() else {
            return;
        };
        // Under `auto`, only pin the resident graph when the table actually
        // resolves to `centroid_graph`. The settle-side calibration ran (the
        // column gate above fires for `auto` too, so the fanout is stamped), but
        // an `auto` table that routes `stamped` never consults the resident
        // graph — building and holding it would be pure wasted memory. Explicit
        // `centroid_graph` always pins. Skipping is never a correctness risk:
        // the query path rebuilds the router lazily if it ever needs it.
        if config::global().vector.ivf_router == config::IvfRouter::Auto {
            let manifest = hidden.inner.manifest.load_full();
            if !crate::supertable::query::vector::auto_prefers_centroid_graph(
                &manifest,
                &column,
                &config::global().vector,
            ) {
                return;
            }
        }
        let reader = match hidden.reader() {
            Ok(reader) => reader,
            Err(error) => {
                warn!(%error, "eager centroid-router build: hidden reader unavailable");
                return;
            }
        };
        if let Err(error) = bridge_on_runtime(
            reader.build_and_cache_centroid_router(&column),
            &self.query_runtime(),
        ) {
            warn!(%error, "eager centroid-router build failed; query path will rebuild lazily");
        }
    }

    /// Total on-storage bytes of the committed superfiles across the user
    /// table and the hidden vector-index table.
    ///
    /// Loads every lazy manifest part first (user + hidden index) so cold
    /// handles do not under-report. Prefer this for billing / Grafana scrapes;
    /// the resident-only footprint helper used for cache-budget reconcile can
    /// still under-count unloaded parts by design.
    #[cfg(any(test, feature = "test-helpers", feature = "metering"))]
    pub fn storage_bytes(&self) -> Result<u64, OpenError> {
        let user = self.loaded_storage_footprint_bytes()?;
        let hidden = match self.inner.vector_index_table.as_ref() {
            Some(h) => h.loaded_storage_footprint_bytes()?,
            None => 0,
        };
        Ok(user.saturating_add(hidden))
    }

    /// Sum `subsection_offsets.total_size` after loading all manifest parts.
    #[cfg(any(test, feature = "test-helpers", feature = "metering"))]
    fn loaded_storage_footprint_bytes(&self) -> Result<u64, OpenError> {
        let manifest = self.inner.manifest.load_full();
        let entries = self
            .block_on_query(manifest.get_all_superfiles_loaded())
            .map_err(OpenError::ManifestLoadError)?;
        Ok(entries
            .iter()
            .filter_map(|entry| entry.subsection_offsets.as_ref())
            .fold(0u64, |acc, offsets| acc.saturating_add(offsets.total_size)))
    }

    /// Total on-storage bytes of the committed superfiles across the user
    /// table and the hidden vector-index table, from the currently loaded
    /// manifest views (lazy, not-yet-loaded manifest parts contribute 0 —
    /// the reconcile below is raise-only, so an undercount is safe).
    pub(crate) fn on_storage_footprint_bytes(&self) -> u64 {
        let table_bytes = |inner: &SupertableInner| -> u64 {
            inner
                .manifest
                .load_full()
                .superfiles
                .iter()
                .filter_map(|e| e.subsection_offsets.as_ref())
                .map(|o| o.total_size)
                .sum()
        };
        let user = table_bytes(&self.inner);
        let hidden = self
            .inner
            .vector_index_table
            .as_ref()
            .map(|h| table_bytes(&h.inner))
            .unwrap_or(0);
        user.saturating_add(hidden)
    }

    /// Warn when the attached disk cache's budget is smaller than the
    /// table's current on-storage footprint (user + hidden index). Called
    /// after open, once the manifests are loaded, and again after the drain
    /// grows the hidden index. The budget itself is never changed.
    #[cfg_attr(feature = "detailed-tracing", tracing::instrument(skip_all))]
    pub(crate) fn warn_if_cache_budget_below_footprint(&self) {
        let Some(cache) = self.inner.options.disk_cache.as_ref() else {
            return;
        };
        cache.warn_if_budget_below(self.on_storage_footprint_bytes());
    }

    #[cfg(any(test, feature = "test-helpers"))]
    test_visible! {
    /// No-staging drain: build the hidden per-cell index by routing + splicing
    /// the **user** superfiles' local clusters into cells (multi-cluster
    /// fragments — inner pruning preserved). Called on the user-facing table
    /// (it owns the hidden `vector_index_table`); benches invoke it between the
    /// pre-drain and post-drain search phases.
    fn drain_vectors_to_cells_sync(&self) -> Result<(), BuildError> {
        self.drain_hidden_vector_cells_sync()?;
        // Standalone drain is the outermost settle point here (no compaction
        // follows), so pre-warm the centroid router at the post-drain
        // generation. `optimize` instead warms after its compaction, so the
        // graph is never built at an intermediate generation.
        self.refresh_centroid_router_cache();
        Ok(())
    }
    }

    #[cfg(any(test, feature = "test-helpers"))]
    test_visible! {
    /// Split the busiest populated hidden cell (modality trigger off, so any
    /// cell with ≥ 2 live rows splits). Crash-test entry: the split fns are
    /// `pub(in crate::supertable)` and the production trigger needs a cell
    /// past the 500k `cell_split_doc_cap` — this reaches the batched split
    /// commit from an integration test without that volume. Returns whether
    /// a split committed.
    fn split_busiest_hidden_cell_sync(&self) -> Result<bool, BuildError> {
        let Some(hidden) = self.inner.vector_index_table.as_ref() else {
            return Ok(false);
        };
        let manifest = hidden.inner.manifest.load_full();
        if !matches!(
            manifest.get_partition_strategy(),
            PartitionStrategy::VectorCell { .. }
        ) {
            return Ok(false);
        }
        // Physical postings, not grid counts: stamped counts can lag or
        // fold in bootstrap-era routing, and a splittable cell needs real
        // rows behind it.
        let (scan_counts, _parents) = bridge_on_runtime(
            super::writer::scan_cell_parents(&hidden.inner, &manifest, None),
            &self.query_runtime(),
        )?;
        let busiest = scan_counts
            .iter()
            .filter(|&(_, &n)| n > 0)
            .max_by_key(|&(_, &n)| n)
            .map(|(&cell, _)| cell);
        let Some(cell) = busiest else {
            return Ok(false);
        };
        let outcome = bridge_on_runtime(
            super::writer::split_overflow_cell(Arc::clone(&hidden.inner), cell, 0.0),
            &self.query_runtime(),
        )?;
        Ok(outcome.is_some())
    }
    }

    #[cfg(any(test, feature = "test-helpers"))]
    test_visible! {
    /// Bulk-repack every populated hidden cell (modality trigger off, so
    /// any cell with ≥ 2 live rows splits). Crash-test entry to the
    /// write-once repack path ([`split_repack_bulk`] is
    /// `pub(in crate::supertable)` and the production trigger needs most of
    /// the grid split-eligible). Returns how many cells committed a split.
    fn repack_all_hidden_cells_sync(&self) -> Result<usize, BuildError> {
        let Some(hidden) = self.inner.vector_index_table.as_ref() else {
            return Ok(0);
        };
        let manifest = hidden.inner.manifest.load_full();
        if !matches!(
            manifest.get_partition_strategy(),
            PartitionStrategy::VectorCell { .. }
        ) {
            return Ok(0);
        }
        // Candidates from the same physical scan that builds the parent
        // index — grid counts can name cells with no live postings.
        let (scan_counts, parents_by_cell) = bridge_on_runtime(
            super::writer::scan_cell_parents(&hidden.inner, &manifest, None),
            &self.query_runtime(),
        )?;
        let mut candidates: Vec<(u32, u64)> = scan_counts
            .iter()
            .filter(|&(_, &n)| n > 0)
            .map(|(&cell, &n)| (cell, n))
            .collect();
        candidates.sort_unstable_by_key(|&(cell, _)| cell);
        if candidates.is_empty() {
            return Ok(0);
        }
        let outcome = bridge_on_runtime(
            super::writer::split_repack_bulk(
                &hidden.inner,
                &manifest,
                candidates,
                0.0,
                &parents_by_cell,
            ),
            &self.query_runtime(),
        )?;
        Ok(outcome
            .per_cell
            .iter()
            .filter(|(_, result)| result.is_some())
            .count())
    }
    }

    /// Block until the disk cache has settled every background fill the
    /// caller's own queries kicked off, or `timeout` elapses.
    ///
    /// Scoped to in-flight work only: superfiles never opened, and opens
    /// that don't spawn fills (vector), are not waited on — so a query on
    /// a small working set settles fast regardless of table size.
    /// Registering this waiter lets pending fills proceed even if another
    /// handle still holds a lazy reader.
    #[cfg(any(test, feature = "test-helpers"))]
    pub fn wait_until_warm(&self, timeout: Duration) -> Result<(), DiskCacheError> {
        let Some(cache) = self.inner.options.disk_cache.as_ref() else {
            return Ok(());
        };
        if skip_background_fill() {
            return Ok(());
        }
        let cache = Arc::clone(cache);
        self.block_on_query(async move { cache.wait_until_fills_settled(timeout).await })
    }

    /// Drop this table's cached SQL sessions and plans, as the memory pass does when held files
    /// fill the budget, so the files they prepared are no longer held. A background download waits
    /// while its file is held, so a caller that waits for downloads to finish
    /// ([`Self::wait_until_warm`]) after its SQL statements calls this first.
    #[cfg(any(test, feature = "test-helpers"))]
    pub fn drop_cached_sessions_for_test(&self) {
        self.inner.drop_cached_sessions();
    }

    /// This handle's lease-owner id. Stamped on every WAL the
    /// handle's recovery sweep / commit pipeline acquires.
    /// Minted once at handle construction via `IdGenerator`;
    /// distinct from every other handle in the process
    /// (different `worker_id`) and from every prior process
    /// (different `ms` timestamp). Test-only accessor — production
    /// code reads `inner.handle_id` directly.
    #[cfg(test)]
    pub(crate) fn handle_id(&self) -> crate::supertable::wal::state_doc::SupertableHandleId {
        self.inner.handle_id
    }

    /// Construct a [`Supertable`] handle wrapping an existing
    /// `SupertableInner` arc. Internal-only: used by the writer
    /// to hand a `Supertable` to the WAL pipeline functions
    /// without re-running the full create-or-open flow. Skips
    /// the open-time recovery sweep on purpose — the inner has
    /// already been initialized.
    pub(super) fn from_inner(inner: Arc<SupertableInner>) -> Self {
        Self { inner }
    }

    /// Operator hatch: run one WAL recovery sweep against this
    /// supertable's storage prefix. Useful for long-lived
    /// handles that want bounded recovery latency without
    /// restarting the process, and for integration tests that
    /// pre-seed half-finished WALs and verify the sweep
    /// completes them.
    ///
    /// Returns `Ok(report)` with the per-outcome counts on
    /// success; `Err(NoStorageAttached)` for in-memory-only
    /// supertables (no WALs can exist there).
    /// Not public API: WAL recovery is engine-driven. It runs on [`Supertable::open`] (for a handle
    /// opened without statistics, only when the open's GC finds a log to take or cannot list the
    /// logs) and on [`Self::load_statistics`]. This manual hook is a
    /// crate internal used only by in-crate unit tests that pre-seed
    /// half-finished WALs and assert the sweep completes them.
    pub(crate) async fn run_recovery_sweep_once(&self) -> Result<RecoveryReport, RecoveryError> {
        scan_and_recover(self, self.inner.handle_id, DEFAULT_LEASE_DURATION).await
    }

    /// Run one GC sweep over this supertable's `wal/mutations/` prefix.
    /// Reaps `Complete` WALs older than the wal-grace window + orphan
    /// `.arrow` sidecars older than the sidecar-grace window. Runs at
    /// `Supertable::open`/`create` and again on every `optimize()` call.
    /// Not public API: exposed only as a manual hook for in-crate tests
    /// that need custom grace windows via `wal::gc::run_sweep` directly.
    #[cfg_attr(
        feature = "detailed-tracing",
        tracing::instrument(name = "wal_gc", skip_all, fields(role = self.role().as_str()))
    )]
    pub(crate) async fn run_gc_sweep_once(&self) -> Result<gc::GcReport, gc::GcError> {
        gc::run_sweep(
            self,
            Utc::now(),
            gc::DEFAULT_WAL_GRACE,
            gc::DEFAULT_SIDECAR_GRACE,
        )
        .await
    }

    /// Sync-bridged version of [`run_gc_sweep_once`], for callers (like
    /// [`Supertable::optimize`]) that aren't already inside an async
    /// context.
    #[cfg_attr(feature = "detailed-tracing", tracing::instrument(skip_all))]
    pub(crate) fn run_gc_sweep_once_blocking(&self) -> Result<gc::GcReport, gc::GcError> {
        bridge_on_runtime(self.run_gc_sweep_once(), &self.inner.query_runtime())
    }

    /// Observability snapshot of the supertable's load.
    /// Cheap to call: one RSS syscall + an `ArcSwap::load` + a couple of
    /// length reads on the in-memory manifest. See
    /// [`crate::supertable::SupertableStats`] for the field-level contract.
    #[cfg(any(test, feature = "test-helpers"))]
    pub fn stats(&self) -> SupertableStats {
        let manifest = self.inner.manifest.load();
        let n_manifest_parts = manifest.get_num_parts();
        let cache = self.inner.options.disk_cache.as_ref();
        let mmap_resident_bytes = cache.map(|c| c.current_mmap_size_bytes());
        // One `cache.stats()` call covers four fields. Cache
        // counters are atomic loads, so the snapshot is
        // self-consistent for each counter but not coherent
        // across counters under heavy concurrent activity —
        // adequate for observability.
        let cache_snapshot = cache.map(|c| c.stats());
        SupertableStats {
            manifest_id: manifest.get_manifest_id(),
            n_superfiles: manifest.get_all_superfiles().len(),
            n_manifest_parts,
            n_manifest_parts_loaded: manifest.get_num_parts_loaded(),
            process_rss_bytes: process_rss_bytes(),
            mmap_resident_bytes,
            memory_budget_bytes: self.inner.options.memory_budget_bytes,
            n_cold_fetches: cache_snapshot.as_ref().map(|s| s.n_cold_fetches),
            n_cache_evictions: cache_snapshot.as_ref().map(|s| s.n_evictions),
            n_cache_madvise_calls: cache_snapshot.as_ref().map(|s| s.n_madvise_calls),
            n_cache_entries: cache_snapshot.as_ref().map(|s| s.n_entries),
        }
    }

    #[cfg(any(test, feature = "test-helpers"))]
    test_visible! {
    /// Force-open every user + hidden vector superfile reader on the
    /// pinned snapshot — the cold-open phase before a timed search.
    /// Hidden IVF superfiles use their prefixed storage provider.
    fn open_all_superfiles(&self) {
        let reader = self.reader().expect("reader");
        let manifest = reader.manifest();
        let store = manifest.options.store.clone();
        let disk_cache = manifest.options.disk_cache.clone();
        let user_storage = manifest
            .options
            .storage
            .clone()
            .expect("open_all_superfiles: user table needs storage");
        let mut targets: Vec<(
            crate::supertable::manifest::SuperfileUri,
            String,
            Option<crate::supertable::manifest::SubsectionOffsets>,
            std::sync::Arc<dyn crate::storage::StorageProvider>,
        )> = manifest
            .superfiles
            .iter()
            .map(|e| {
                (
                    e.uri,
                    e.storage_path(),
                    e.subsection_offsets.clone(),
                    std::sync::Arc::clone(&user_storage),
                )
            })
            .collect();
        if let Some(hidden) = self.inner.vector_index_table.as_ref() {
            let hidden_manifest = hidden.inner.manifest.load_full();
            let hidden_storage = hidden_manifest
                .options
                .storage
                .clone()
                .expect("open_all_superfiles: hidden vector index needs storage");
            for entry in hidden_manifest.superfiles.iter() {
                targets.push((
                    entry.uri,
                    entry.storage_path(),
                    entry.subsection_offsets.clone(),
                    std::sync::Arc::clone(&hidden_storage),
                ));
            }
        }
        self.block_on_query(async move {
            let handles: Vec<_> = targets
                .into_iter()
                .map(|(uri, storage_key, offsets, storage)| {
                    let store = store.clone();
                    let disk_cache = disk_cache.clone();
                    tokio::spawn(async move {
                        crate::supertable::query::superfile_reader::superfile_reader(
                            &store,
                            disk_cache.as_ref(),
                            Some(&storage),
                            &uri,
                            &storage_key,
                            offsets.as_ref(),
                            ReadIntent::Warm,
                        )
                        .await
                    }.in_current_span())
                })
                .collect();
            for h in handles {
                h.await
                    .expect("open_all_superfiles: join superfile open task")
                    .expect("open_all_superfiles: open superfile readers");
            }
            Ok::<(), crate::supertable::reader_cache::disk::DiskCacheError>(())
        })
        .expect("open_all_superfiles");
    }
    }

    #[cfg(any(test, feature = "test-helpers"))]
    test_visible! {
    /// Diagnostic: for every packed hidden cell, the stable `_id`s stored in
    /// it (merged across shard superfiles, sorted by cell id). `None` when
    /// there is no hidden table or a hidden blob has no packed cells. Used by
    /// tests/benches to audit drain assignment against the global cell grid.
    fn hidden_cell_stable_id_sets(&self) -> Option<Vec<(u32, Vec<i128>)>> {
        let hidden = self.inner.vector_index_table.as_ref()?;
        let hidden_manifest = hidden.inner.manifest.load_full();
        let store = hidden_manifest.options.store.clone();
        let disk_cache = hidden_manifest.options.disk_cache.clone();
        let storage = hidden_manifest.options.storage.clone()?;
        let targets: Vec<_> = hidden_manifest
            .superfiles
            .iter()
            .map(|e| (e.uri, e.storage_path(), e.subsection_offsets.clone()))
            .collect();
        let merged = self
            .block_on_query(async move {
                let mut by_cell: HashMap<u32, Vec<i128>> = HashMap::new();
                for (uri, storage_key, offsets) in targets {
                    let reader = crate::supertable::query::superfile_reader::superfile_reader(
                        &store,
                        disk_cache.as_ref(),
                        Some(&storage),
                        &uri,
                        &storage_key,
                        offsets.as_ref(),
                        ReadIntent::Warm,
                    )
                    .await
                    .map_err(|e| e.to_string())?;
                    let Some(vec_reader) = reader.vec() else {
                        continue;
                    };
                    let Some(cells) = vec_reader
                        .packed_cell_stable_ids_async()
                        .await
                        .map_err(|e| e.to_string())?
                    else {
                        continue;
                    };
                    for (cell_id, ids) in cells {
                        by_cell.entry(cell_id).or_default().extend(ids);
                    }
                }
                Ok::<_, String>(by_cell)
            })
            .ok()?;
        let mut out: Vec<(u32, Vec<i128>)> = merged.into_iter().collect();
        out.sort_unstable_by_key(|(cell, _)| *cell);
        Some(out)
    }
    }

    #[cfg(any(test, feature = "test-helpers"))]
    test_visible! {
    /// Diagnostic: `(total_hidden_superfiles, max_superfiles_in_one_cell)` for
    /// the hidden vector-index table, or `None` when there is no hidden table.
    /// Used by benches to observe how compacted the hidden cell index is.
    fn hidden_vector_superfile_stats(&self) -> Option<(usize, usize)> {
        let hidden = self.inner.vector_index_table.as_ref()?;
        let reader = hidden.reader().expect("reader");
        let manifest = reader.manifest();
        // Parts are table-level size buckets; per-cell identity lives on each
        // superfile entry's partition key.
        let mut by_cell: HashMap<Vec<u8>, usize> = HashMap::new();
        let flat_superfiles = manifest.get_all_superfiles();
        for entry in flat_superfiles {
            *by_cell.entry(entry.partition_key.clone()).or_default() += 1;
        }
        let total = flat_superfiles.len();
        if total == 0 {
            return Some((0, 0));
        }
        let max_per_cell = by_cell.values().copied().max().unwrap_or(0);
        Some((total, max_per_cell))
    }
    }

    /// Internal accessor used by the writer module. Not part of
    /// the public API.
    pub(super) fn inner(&self) -> &Arc<SupertableInner> {
        &self.inner
    }

    /// SQL Runtime accessor, exposed within the crate for the
    /// `query::sql` module's `block_on`. Lazy: first call
    /// allocates a single-worker tokio Runtime cached on
    /// `SupertableInner`; subsequent calls clone the `Arc`.
    pub(crate) fn query_runtime(&self) -> Arc<Runtime> {
        self.inner.query_runtime()
    }

    /// Crate-internal accessor for the cached `SessionContext`
    /// keyed on the manifest `Arc`. Used by `query_sql` to
    /// reuse the registered provider + TVFs across queries on
    /// the same snapshot.
    pub(crate) fn sql_session_cache(
        &self,
    ) -> &Mutex<Option<(Arc<ManifestSnapshot>, SessionContext)>> {
        &self.inner.sql_session_cache
    }

    /// Diagnostic-only: returns the cached `SessionContext`
    /// (building it on miss), bypassing the run-and-collect
    /// path. Lets benchmarks decompose `query_sql` cost into
    /// `ctx.sql()` (parse + analyze + logical/physical plan)
    /// vs `DataFrame::collect()` (execute) to find where the
    /// remaining dispatch time goes after the cache hit.
    #[doc(hidden)]
    #[cfg(any(test, feature = "test-helpers"))]
    pub fn __debug_cached_session(&self) -> SessionContext {
        // Reuses the same fast path as `query_sql` — see the
        // doc-comment on `sql_session_cache` for invalidation.
        self.reader()
            .expect("reader")
            .query_sql("SELECT 1 WHERE 1=0")
            .ok();
        let guard = self
            .sql_session_cache()
            .lock()
            .expect("sql_session_cache mutex poisoned");
        guard
            .as_ref()
            .map(|(_, ctx)| ctx.clone())
            .expect("session cache must be populated after warm-up call")
    }
}

/// Install the eviction-pinning policy on the attached
/// `DiskCacheStore`. Called from [`Supertable::create`] and
/// [`Supertable::open`] right after the `Arc<SupertableInner>`
/// is built; before the supertable is exposed to any
/// concurrent user.
///
/// Policy: **pin nothing.** The cache is a bounded LRU and must
/// be free to evict any superfile to stay under its budget — an
/// index larger than the cache budget has to be able to
/// stream/evict through it. (Previously this pinned the entire
/// live manifest, which made the index *required* to fit inside
/// the budget: once the cache filled, every entry was pinned,
/// eviction found "no eligible victims", and the next admit
/// hard-failed with `BudgetExceeded`.)
///
/// Pinning the live index was never needed for in-flight
/// correctness: a query holds an `Arc<SuperfileReader>` over an
/// mmap, and the cache can evict + unlink the backing file while
/// that mapping stays valid (POSIX keeps the inode alive until
/// the last reference drops). So eviction during a read is
/// already safe without pinning.
///
/// Left as a function (rather than inlined) so a future
/// genuinely-in-flight pin set (URIs a query is actively
/// holding) can be wired here if a workload ever needs it —
/// but that is a *bounded* set, never the whole manifest.
/// Cell count for the **user** table's grid, trained at the first commit —
/// used to cell-pack user superfiles and route the pre-drain query. The
/// per-table option wins when set; otherwise `vector.user_cell_count`
/// from the YAML config (no env override).
pub(crate) fn user_vector_cell_count(options: &SupertableOptions) -> usize {
    options
        .user_cell_count
        .unwrap_or_else(|| config::global().vector.user_cell_count)
        .max(1)
}

/// Cell count for the **hidden** vector index: `global_vector_index.grid` is
/// trained at this count and the drain reads it verbatim; post-drain routing
/// runs at this granularity. The per-table option wins when set; otherwise
/// `vector.hidden_cell_count` from the YAML config (no env override).
pub(crate) fn hidden_vector_cell_count(options: &SupertableOptions) -> usize {
    options
        .hidden_cell_count
        .unwrap_or_else(|| config::global().vector.hidden_cell_count)
        .max(1)
}

/// Reserved VectorCell partition id for the hidden index's "incoming" append
/// region. Each hidden commit writes one IVF superfile under this sentinel
/// partition holding that whole batch (all cells mixed, unsorted). Queries
/// always scan the incoming superfiles in addition to the nprobe-routed cell
/// superfiles; background OPANN maintenance later routes incoming into the
/// per-cell IVF superfiles and deletes it. `u32::MAX` is out of the
/// valid cell range `0..n_cent`, so it never collides with a real cell.
pub(crate) const INCOMING_VECTOR_CELL: u32 = u32::MAX;

/// Lloyd iterations when folding per-superfile cluster centroids into the
/// global cell grid at open/create time.
pub(crate) const GLOBAL_VECTOR_KMEANS_ITERS: usize = 8;

/// Fixed PRNG seed for global centroid training.
pub(crate) const GLOBAL_VECTOR_KMEANS_SEED: u64 = 0x51ED_2A11;

/// Aggressive compaction profile for the hidden vector-index table: keep
/// ~one compact packed shard object per partition key instead of many
/// small delta files.
pub(crate) fn hidden_vector_index_compaction_settings(
    max_concurrent_jobs: Option<usize>,
    steps: CompactionSteps,
) -> crate::config::CompactionSettings {
    let cfg = crate::config::global();
    let vector = &cfg.vector;
    crate::config::CompactionSettings {
        target_superfile_size_mb: vector.compaction_target_mb,
        // The hidden index keeps no byte floor of its own: it derives
        // `min_fill_percent` from the user table's `compaction` settings so the
        // floor lives in one place. The fragment-count trigger below dominates
        // it here (a cell merges on any two shards regardless of the floor).
        min_fill_percent: cfg.compaction.min_fill_percent,
        min_superfiles_for_merge: vector.compaction_min_superfiles_for_merge,
        max_merge_input_mb: vector.compaction_max_memory_mb,
        // The width the user table's pass runs at, so an operator who asked for
        // one merge at a time gets one here too: this pass runs on the same
        // machine, out of the same pools, and a setting that only made half the
        // work serial would not be the setting they asked for. Unset derives it,
        // as the user table does.
        //
        // Running them at all is safe for the same reason as the user table's: a
        // pass's jobs never share an input. The hidden table partitions by vector
        // cell, so its jobs are per-cell and disjoint by construction, and the
        // over-cap cell split is a separate phase that completes before merge
        // selection begins — no merge can race a split that would remove a
        // superfile it planned to use.
        max_concurrent_jobs,
        steps,
        ..Default::default()
    }
}

/// Open-time bootstrap only: derive initial global centroids from an
/// existing user-table IVF summary. Hidden commits use
/// [`super::opann`] MVCC maintenance — never call this per commit.
pub(crate) fn train_global_centroids(
    manifest: &super::manifest::ManifestSnapshot,
    n_cells: usize,
) -> Option<super::manifest::ClusterCentroids> {
    let vc = manifest.vector_configs().into_iter().next()?;
    let vc_id = manifest.field_id(&vc.column)?;
    let mut all_centroids = Vec::new();
    let mut dim = 0usize;
    for entry in manifest.superfiles.iter() {
        let Some(vs) = entry.vector_summary.get(&vc_id) else {
            continue;
        };
        for cell in &vs.cells {
            let clusters = &cell.clusters;
            // Stripped summaries (read-only consumer memory mode) carry no
            // fp32 to train from; grid bootstrap is a writer-side concern.
            if clusters.is_empty() || !clusters.vectors_resident() {
                continue;
            }
            dim = clusters.dim as usize;
            for c in 0..clusters.n_cent as usize {
                if clusters.counts[c] == 0 {
                    continue;
                }
                all_centroids.extend_from_slice(clusters.centroid(c));
            }
        }
    }
    if all_centroids.is_empty() || dim == 0 {
        return None;
    }
    let n_src = all_centroids.len() / dim;
    let n = n_cells.min(n_src).max(1);
    let centroids = kmeans(
        &all_centroids,
        dim,
        n,
        GLOBAL_VECTOR_KMEANS_ITERS,
        GLOBAL_VECTOR_KMEANS_SEED,
    );
    Some(super::manifest::ClusterCentroids::from_fp32(
        n as u32,
        dim as u32,
        &centroids,
        vec![1u32; n],
    ))
}

pub(crate) fn legacy_vector_index_storage_prefix() -> &'static str {
    super::manifest::DEFAULT_VECTOR_INDEX_PREFIX
}

/// Whether a pointer last read at `last` (never, if `None`) is older than
/// `bound`.
fn past_bound(last: Option<Instant>, bound: Duration) -> bool {
    last.is_none_or(|at| at.elapsed() >= bound)
}

fn generate_vector_index_storage_prefix() -> String {
    hidden_table_prefix(VECTOR_INDEX_SUFFIX)
}

fn resolve_vector_index_storage_prefix(
    user_opts: &SupertableOptions,
    user_manifest: Option<&super::manifest::ManifestSnapshot>,
    create_prefix: Option<&str>,
) -> Option<String> {
    if user_opts.vector_columns.is_empty() {
        return None;
    }
    if let Some(prefix) = create_prefix {
        return Some(prefix.to_string());
    }
    if let Some(manifest) = user_manifest
        && let Some(prefix) = manifest.vector_index_storage_prefix()
    {
        return Some(prefix.to_string());
    }
    Some(legacy_vector_index_storage_prefix().to_string())
}

fn build_vector_index_options(
    user_opts: &SupertableOptions,
    user_manifest: Option<&super::manifest::ManifestSnapshot>,
    create_prefix: Option<&str>,
) -> Option<SupertableOptions> {
    let storage_prefix =
        resolve_vector_index_storage_prefix(user_opts, user_manifest, create_prefix)?;
    let mut fields: Vec<arrow_schema::FieldRef> = Vec::new();
    for vc in &user_opts.vector_columns {
        let item_field = Arc::new(arrow_schema::Field::new(
            "item",
            arrow_schema::DataType::Float32,
            true,
        ));
        fields.push(Arc::new(arrow_schema::Field::new(
            &vc.column,
            arrow_schema::DataType::FixedSizeList(item_field, vc.dim as i32),
            false,
        )));
    }
    let hidden_schema = Arc::new(arrow_schema::Schema::new(fields));
    // Hidden maintenance reads IVF-mergeable rows without fp32
    // reconstruction. Preserve any IVF-mergeable user codec (the residual
    // family and the single-plane Sq16); other user codecs retain the existing
    // local-residual hidden representation.
    let hidden_vector_columns: Vec<VectorConfig> = user_opts
        .vector_columns
        .iter()
        .map(|vc| VectorConfig {
            rerank_codec: if vc.rerank_codec.is_ivf_mergeable() {
                vc.rerank_codec
            } else {
                RerankCodec::Sq8Residual
            },
            ..vc.clone()
        })
        .collect();
    let mut hidden_opts = hidden_table_options(
        user_opts,
        storage_prefix.as_str(),
        hidden_schema,
        vec![],
        hidden_vector_columns,
    )
    .ok()?
    .with_vector_layout(crate::superfile::vector::layout::VectorLayout::Ivf);
    // Hidden-manifest summaries hydrate stripped unconditionally (the fp32
    // wire home is the slow-CAS centroid section), so the consumer memory
    // mode has nothing left to gate there. Keep it off on the derived
    // options: the flag marks a handle read-only, and hidden maintenance
    // (drain, split, compaction) must stay writable regardless of how the
    // user handle was opened.
    hidden_opts.summary_centroids_from_superfiles = false;
    if let Some(cache) = user_opts.metadata_disk_cache.as_ref() {
        match cache.for_hidden_index() {
            Ok(cache) => hidden_opts.metadata_disk_cache = Some(cache),
            Err(error) => warn!("hidden index metadata cache unavailable: {error}"),
        }
    }
    // Per-table cell-count overrides ride along too: the hidden handle's
    // paths resolve counts through its own options.
    hidden_opts.user_cell_count = user_opts.user_cell_count;
    hidden_opts.hidden_cell_count = user_opts.hidden_cell_count;
    if let Some(manifest) = user_manifest
        && let Some(clusters) =
            train_global_centroids(manifest, hidden_vector_cell_count(user_opts))
    {
        hidden_opts = hidden_opts.with_partition_strategy(
            crate::supertable::manifest::list::PartitionStrategy::VectorCell {
                column: user_opts.vector_columns[0].column.clone(),
                clusters,
                routing: CellRoutingParams::default(),
            },
        );
    }
    Some(hidden_opts)
}

/// The storage of a hidden table at `prefix` under the user table's.
fn hidden_storage(
    user_opts: &SupertableOptions,
    prefix: &str,
) -> Result<Arc<dyn StorageProvider>, BuildError> {
    let storage = user_opts.storage.as_ref().ok_or_else(|| {
        BuildError::Store(format!("hidden table {prefix} requires options.storage"))
    })?;
    Ok(Arc::new(PrefixedStorageProvider::new(
        Arc::clone(storage),
        prefix,
    )))
}

/// Options for a hidden table at `prefix` under the user table's storage,
/// running on the user table's pools, read consistency, memory budget, disk
/// cache and cap on superfiles in flight. Shared by the vector index and the
/// companions, so every hidden table is made the same way.
fn hidden_table_options(
    user_opts: &SupertableOptions,
    prefix: &str,
    schema: SchemaRef,
    fts_columns: Vec<FtsConfig>,
    vector_columns: Vec<VectorConfig>,
) -> Result<SupertableOptions, BuildError> {
    let sub_storage = hidden_storage(user_opts, prefix)?;
    let mut opts = SupertableOptions::new(schema, fts_columns, vector_columns)?
        .with_storage(sub_storage)
        .with_reader_pool(Arc::clone(&user_opts.reader_pool))
        .with_writer_pool(Arc::clone(&user_opts.writer_pool))
        .with_read_consistency(user_opts.read_consistency)
        .with_keep_between_queries(user_opts.keep_between_queries)
        .with_superfiles_in_flight(user_opts.superfiles_in_flight);
    opts.connection_memory_budget = Arc::clone(&user_opts.connection_memory_budget);
    if let Some(cache) = user_opts.disk_cache.as_ref() {
        opts = opts.with_disk_cache(Arc::clone(cache));
    }
    Ok(opts)
}

/// Open the companion stored at `prefix` beside a table opened with
/// `user_opts`.
///
/// A companion's schema and indexes are its own, so the options it opens
/// with are built from the schema document on its own manifest list, read
/// first; that is also how a companion whose schema was patched since it
/// was created opens as patched. A prefix with no manifest pointer is an
/// error: every companion is created, pointer and all, before the manifest
/// that records it.
async fn open_companion(
    user_opts: &SupertableOptions,
    prefix: &str,
) -> Result<Supertable, OpenError> {
    let storage = hidden_storage(user_opts, prefix)?;
    let Some((pointer, _)) = read_pointer(storage.as_ref()).await? else {
        return Err(ManifestLoadError::PointerNotFound.into());
    };
    let (list_bytes, _) = storage.get(&pointer.manifest_uri).await?;
    let list = decode_list(&list_bytes, &LegacyNames::none())
        .map_err(|e| OpenError::ManifestListParse(e.to_string()))?;
    let schema = list.schema.ok_or_else(|| {
        OpenError::ManifestListParse(format!(
            "the companion list at {prefix} carries no schema document"
        ))
    })?;
    let opts = hidden_table_options(
        user_opts,
        prefix,
        schema.user_schema(),
        schema.fts_configs(),
        schema.vector_configs(),
    )?;
    // Boxed: opening a table opens its companions, so the future recurses.
    Box::pin(Supertable::open_with_role(opts, TableRole::Companion)).await
}

/// Open every companion `manifest` records, concurrently. One that fails is
/// logged and kept as [`CompanionSlot::Unopened`] rather than failing the
/// table's open; the caller that asks for it gets the error.
async fn open_recorded_companions(
    user_opts: &SupertableOptions,
    manifest: &ManifestSnapshot,
) -> BTreeMap<String, CompanionSlot> {
    let opens = manifest
        .companions()
        .into_iter()
        .map(|(purpose, prefix)| async move {
            let slot = match open_companion(user_opts, &prefix).await {
                Ok(table) => CompanionSlot::Open {
                    prefix,
                    table: Arc::new(table),
                },
                Err(e) => {
                    warn!(
                        purpose = %purpose,
                        prefix = %prefix,
                        "supertable: companion table failed to open: {e}"
                    );
                    CompanionSlot::Unopened { prefix }
                }
            };
            (purpose, slot)
        });
    join_all(opens).await.into_iter().collect()
}

/// Look under the table for a companion of `purpose` that its manifest does
/// not record, and open it when there is exactly one.
///
/// The record is lost when an engine older than companions commits the
/// table: it rewrites the manifest list without the field it does not know.
/// The companion itself is untouched, and its directory name,
/// `_infino_<uuid>_<purpose>`, says what the record said. So: list the
/// directories directly under the table (one delimiter listing); keep each
/// whose name reads as a companion of `purpose` ([`companion_purpose_of`];
/// the vector index's name never does) and that no record on the manifest
/// names; and of those, keep each holding a manifest pointer, which a
/// directory a purge emptied does not. One left is the lost companion. None
/// left means the table has no companion of `purpose`. More than one cannot
/// be told apart — a create that lost a race to another leaves its own
/// companion behind — so none is attached:
/// [`OpenError::CompanionAmbiguous`].
async fn find_unrecorded_companion(
    user_opts: &SupertableOptions,
    manifest: &ManifestSnapshot,
    purpose: &str,
) -> Result<Option<(String, Supertable)>, OpenError> {
    let Some(storage) = user_opts.storage.as_ref() else {
        return Ok(None);
    };
    let recorded: HashSet<String> = manifest
        .companions()
        .into_values()
        .chain(manifest.vector_index_storage_prefix().map(str::to_owned))
        .collect();
    let mut candidates = Vec::new();
    for name in storage.list_child_prefixes("").await? {
        if companion_purpose_of(&name) != Some(purpose) || recorded.contains(&name) {
            continue;
        }
        if read_pointer(hidden_storage(user_opts, &name)?.as_ref())
            .await?
            .is_some()
        {
            candidates.push(name);
        }
    }
    if candidates.len() > 1 {
        warn!(
            purpose = %purpose,
            candidates = ?candidates,
            "supertable: several unrecorded companions of one purpose; attaching none"
        );
        return Err(OpenError::CompanionAmbiguous {
            purpose: purpose.to_owned(),
            candidates,
        });
    }
    let Some(prefix) = candidates.pop() else {
        return Ok(None);
    };
    let table = open_companion(user_opts, &prefix).await?;
    Ok(Some((prefix, table)))
}

/// `err`, as the error of the companion of `purpose`.
fn companion_open_error(purpose: &str, err: OpenError) -> OpenError {
    OpenError::Companion {
        purpose: purpose.to_owned(),
        source: Box::new(err),
    }
}

/// Build one supertable handle. Leaf — never creates a hidden sibling.
#[cfg_attr(
    feature = "detailed-tracing",
    tracing::instrument(
        skip_all,
        fields(role = role.as_str(), origin = OpOrigin::Open.as_str())
    )
)]
async fn build_handle(
    options: Arc<SupertableOptions>,
    manifest: Arc<ManifestSnapshot>,
    vector_index_table: Option<Arc<Supertable>>,
    companions: BTreeMap<String, CompanionSlot>,
    role: TableRole,
) -> Result<Supertable, OpenError> {
    // The readers the table keeps between queries are charged to its
    // connection's budget, which can take them back.
    options
        .store
        .attach_memory_budget(&options.connection_memory_budget);
    let tombstone_cache = build_tombstone_cache(&options, &manifest);
    let id_generator = crate::supertable::utils::idgen::IdGenerator::new();
    let handle_id = crate::supertable::wal::state_doc::SupertableHandleId(id_generator.next_id());
    let inner = Arc::new(SupertableInner {
        options,
        role,
        manifest: ArcSwap::new(manifest),
        writer_slot: WriterSlot::default(),
        append_queue: AppendQueue::default(),
        compaction_outstanding: AtomicBool::new(false),
        recalibrations_refused: AtomicU64::new(0),
        recalibration_owed: AtomicBool::new(false),
        open_cost_ns: AtomicU64::new(0),
        tier_entry_cost_ns: AtomicU64::new(0),
        tier_policy: crate::supertable::query::tier::TierPolicy::new(),
        id_generator: Mutex::new(id_generator),
        sql_session_cache: Mutex::new(None),
        sql_session_template: SessionTemplate::default(),
        sql_logical_plan_cache: Mutex::new(None),
        decoded_scalar_cache: DecodedScalarCache::default(),
        value_count_carry: Arc::default(),
        deleted_stats: Arc::default(),
        global_idf_cache: GlobalIdfCache::default(),
        tombstone_cache,
        handle_id,
        vector_index_table,
        companions: Mutex::new(companions),
        hidden_index_open_error: std::sync::OnceLock::new(),
        last_pointer_check: Mutex::new(None),
        pointer_read_ahead: Arc::default(),
        last_pointer_etag: Mutex::new(None),
        superseded: Mutex::default(),
        reclaim_fence: Arc::default(),
        live_superfiles: Mutex::default(),
        pointer_vanished: OnceLock::new(),
        commit_contention: CommitContention::default(),
        unowned_hits_warned: OnceLock::new(),
        unfinished_wals: UnfinishedWals::default(),
        may_match_answers: MayMatchAnswers::default(),
        hidden_deleted_cache: Mutex::new(None),
        sql_schemas: ArcSwapOption::empty(),
        term_index_objects_seen: Mutex::default(),
        retired_scratch: RetiredScratch::default(),
        statistics_loading: AsyncMutex::new(()),
        #[cfg(test)]
        test_pauses: Mutex::default(),
        #[cfg(test)]
        schema_rebuilds: AtomicUsize::default(),
        #[cfg(test)]
        grid_rebuilds: AtomicUsize::default(),
    });
    install_disk_cache_pinning(&inner);
    let st = Supertable { inner };
    if st.inner.options.storage.is_some() {
        // Recovery needs the statistics: finishing an update without them writes it into a part
        // of its own. An open without them reads them first only when GC, which reads every log,
        // finds one recovery would take, or cannot list the logs at all.
        if st.inner.options.load_statistics {
            st.recover_unfinished().await;
        }
        let left_for_recovery = match st.run_gc_sweep_once().await {
            Ok(report) => report.n_left_for_recovery > 0,
            Err(e) => {
                warn!(error = %e, "open-time gc sweep failed (best-effort)");
                true
            }
        };
        if left_for_recovery && !st.statistics_loaded() {
            st.read_statistics_and_recover().await?;
        }
    }
    Ok(st)
}

/// Create one supertable handle (empty manifest). Leaf — never creates a sibling.
async fn create_table_async(
    options: SupertableOptions,
    vector_index_table: Option<Arc<Supertable>>,
    vector_index_storage_prefix: Option<String>,
    companion_prefixes: BTreeMap<String, String>,
    companions: BTreeMap<String, CompanionSlot>,
    role: TableRole,
) -> Result<Supertable, OpenError> {
    let options = Arc::new(options);
    // A durable create *persists* the initial empty manifest — its list plus
    // the pointer at `manifest_id 0` — so the freshly created table is
    // openable right away: before any append, after a reopen, and from
    // another process (`open` requires a pointer). This doesn't shift the id
    // sequence: the first append still commits `manifest_id 1`. An in-memory
    // table keeps the lighter in-process-only empty snapshot.
    let (manifest, vector_index_table, companions) = if let Some(storage) = options.storage.clone()
    {
        let materialized = Arc::new(
            ManifestSnapshot::materialized_empty_with_vector_index_prefix(
                options.clone(),
                vector_index_storage_prefix,
                companion_prefixes,
            ),
        );
        // `expected_prev_etag = None` is the initial-commit shape: no prior
        // pointer to fence on.
        match materialized.write(storage.as_ref(), None, &[]).await {
            Ok(()) => (materialized, vector_index_table, companions),
            // Lost the initial-pointer race to a concurrent creator on the
            // same storage: adopt their committed manifest rather than
            // failing — `create` is create-or-open, and a pointer that
            // appeared between the caller's probe and this write is the same
            // as "pointer already present". Drop the loser's pre-built
            // hidden handles (they used freshly generated prefixes the durable
            // manifest does not track) and reopen against the winner's
            // stamped prefixes.
            Err(CommitError::WriteContentionExhausted) => {
                let adopted = ManifestSnapshot::load(None, storage, Some(options.clone())).await?;
                let reconciled =
                    reconcile_vector_index_table_to_manifest(options.as_ref(), &adopted).await?;
                let companions = open_recorded_companions(options.as_ref(), &adopted).await;
                (adopted, reconciled, companions)
            }
            Err(e) => return Err(e.into()),
        }
    } else {
        (
            Arc::new(ManifestSnapshot::empty_with_vector_index_prefix(
                options.clone(),
                vector_index_storage_prefix,
            )),
            vector_index_table,
            companions,
        )
    };
    build_handle(options, manifest, vector_index_table, companions, role).await
}

/// After a lost create-race, open (or bootstrap) the hidden vector-index
/// table at the prefix stamped in `adopted` — never keep the loser's
/// process-local UUID prefix.
async fn reconcile_vector_index_table_to_manifest(
    user_opts: &SupertableOptions,
    adopted: &ManifestSnapshot,
) -> Result<Option<Arc<Supertable>>, OpenError> {
    let Some(hidden_opts) = build_vector_index_options(user_opts, Some(adopted), None) else {
        return Ok(None);
    };
    let hidden_storage = hidden_opts.storage.clone().ok_or_else(|| {
        OpenError::Build(BuildError::Store(
            "VectorIndexSuperTable requires options.storage".into(),
        ))
    })?;
    match read_pointer(&*hidden_storage).await {
        Ok(Some(_)) => {
            let hidden_arc = Arc::new(hidden_opts);
            let hidden_manifest =
                ManifestSnapshot::load(None, hidden_storage, Some(hidden_arc.clone())).await?;
            Ok(Some(Arc::new(
                open_table_async(
                    hidden_arc,
                    hidden_manifest,
                    None,
                    BTreeMap::new(),
                    TableRole::VectorIndex,
                )
                .await?,
            )))
        }
        Ok(None) => {
            // Leaf create at the winner's already-prefixed storage — do not
            // recurse through `create_table_async` (that path reconciles
            // again and would form an infinitely sized future).
            let hidden_arc = Arc::new(hidden_opts);
            let manifest = if let Some(storage) = hidden_arc.storage.clone() {
                let materialized = Arc::new(
                    ManifestSnapshot::materialized_empty_with_vector_index_prefix(
                        Arc::clone(&hidden_arc),
                        None,
                        BTreeMap::new(),
                    ),
                );
                match materialized.write(storage.as_ref(), None, &[]).await {
                    Ok(()) => materialized,
                    Err(CommitError::WriteContentionExhausted) => {
                        ManifestSnapshot::load(None, storage, Some(Arc::clone(&hidden_arc))).await?
                    }
                    Err(e) => return Err(e.into()),
                }
            } else {
                Arc::new(ManifestSnapshot::empty_with_vector_index_prefix(
                    Arc::clone(&hidden_arc),
                    None,
                ))
            };
            Ok(Some(Arc::new(
                build_handle(
                    hidden_arc,
                    manifest,
                    None,
                    BTreeMap::new(),
                    TableRole::VectorIndex,
                )
                .await?,
            )))
        }
        Err(e) => Err(OpenError::Storage(StorageError::Permanent {
            uri: "_supertable/current".into(),
            source: Box::new(std::io::Error::other(format!("{e}"))),
        })),
    }
}

/// Open one supertable handle from a loaded manifest. Leaf — never creates a sibling.
async fn open_table_async(
    options: Arc<SupertableOptions>,
    manifest: Arc<ManifestSnapshot>,
    vector_index_table: Option<Arc<Supertable>>,
    companions: BTreeMap<String, CompanionSlot>,
    role: TableRole,
) -> Result<Supertable, OpenError> {
    build_handle(options, manifest, vector_index_table, companions, role).await
}

fn install_disk_cache_pinning(inner: &Arc<SupertableInner>) {
    let cache = match inner.options.disk_cache.as_ref() {
        Some(c) => c,
        None => return,
    };
    let pinned_fn: Arc<dyn Fn() -> HashSet<SuperfileUri> + Send + Sync> = Arc::new(HashSet::new);
    cache.set_pinned_fn(pinned_fn);
    // Short of memory with held files filling the budget, the cache drops this table's cached
    // sessions so the files they prepared can leave.
    let sessions: Weak<dyn CachedSessions> = Arc::downgrade(inner) as Weak<dyn CachedSessions>;
    cache.heap_budget().register_sessions(sessions);
    // Under disk pressure the cache evicts the files this table no longer names first.
    let live: Weak<dyn LiveSuperfiles> = Arc::downgrade(inner) as Weak<dyn LiveSuperfiles>;
    cache.register_live_superfiles(live);
}

impl LiveSuperfiles for SupertableInner {
    fn live_superfiles(&self) -> Option<Arc<FxHashSet<SuperfileUri>>> {
        let mut kept = self
            .live_superfiles
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        // Loaded under the lock, so a caller that loaded an older manifest cannot put its set
        // back over a newer one.
        let manifest = self.manifest.load();
        if let Some((manifest_id, live)) = kept.as_ref()
            && *manifest_id == manifest.manifest_id
        {
            return Some(Arc::clone(live));
        }
        // Only a complete list: with a part unloaded, a file it names would look replaced. A lazily
        // opened table names its files once every part is loaded.
        let Some(superfiles) = manifest.resident_superfiles() else {
            *kept = None;
            return None;
        };
        let live: Arc<FxHashSet<SuperfileUri>> =
            Arc::new(superfiles.iter().map(|entry| entry.uri).collect());
        *kept = Some((manifest.manifest_id, Arc::clone(&live)));
        Some(live)
    }
}

impl CachedSessions for SupertableInner {
    fn drop_cached_sessions(&self) {
        // Taken out under each lock and dropped after it, as a commit's replacement is.
        let session = take_unless_busy(&self.sql_session_cache);
        let plans = take_unless_busy(&self.sql_logical_plan_cache);
        drop((session, plans));
    }
}

/// What `cache` holds, taken out, unless its lock is in use (a statement building this table's
/// session): then it stays, as the pass never waits on a table.
fn take_unless_busy<T>(cache: &Mutex<Option<T>>) -> Option<T> {
    match cache.try_lock() {
        Ok(mut held) => held.take(),
        Err(TryLockError::Poisoned(poisoned)) => poisoned.into_inner().take(),
        Err(TryLockError::WouldBlock) => None,
    }
}

/// Build the tombstone-sidecar cache when storage is attached.
/// Returns `None` for in-memory-only supertables — no sidecars
/// can exist there, so the query paths skip the filter hook
/// entirely. The cache is born with the seq view of `manifest`
/// (the snapshot the handle opens with), so it is authoritative
/// from the first query.
fn build_tombstone_cache(
    options: &Arc<SupertableOptions>,
    manifest: &ManifestSnapshot,
) -> Option<Arc<SidecarCache>> {
    let storage = options.storage.as_ref()?.clone();
    let wal_store = WalStore::new(storage);
    Some(Arc::new(SidecarCache::new(
        wal_store,
        DEFAULT_SEAL_TTL,
        tombstone_seq_view(manifest),
        options.superfiles_in_flight,
    )))
}

/// `cache` for a reader of `manifest`: its deletes are read as of that
/// manifest (see [`SidecarCache::pinned_to`]).
pub(crate) fn pinned_cache(
    cache: Option<&Arc<SidecarCache>>,
    manifest: &Arc<ManifestSnapshot>,
) -> Option<Arc<SidecarCache>> {
    cache.map(|c| Arc::new(c.pinned_to(Arc::clone(manifest))))
}

/// The tombstone-seq view of `manifest`, in the shape the sidecar
/// cache validates against. An in-process-only manifest (no
/// persisted list) has no sidecars, so its view is empty.
fn tombstone_seq_view(manifest: &ManifestSnapshot) -> Arc<TombstoneSeqView> {
    Arc::new(TombstoneSeqView {
        manifest_id: manifest.manifest_id,
        seqs: manifest.get_tombstone_seqs().cloned().unwrap_or_default(),
    })
}

impl fmt::Debug for Supertable {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let m = self.inner.manifest.load();
        f.debug_struct("Supertable")
            .field("manifest_id", &m.manifest_id)
            .field("n_superfiles", &m.superfiles.len())
            .field("id_column", &self.inner.options.id_column)
            .finish()
    }
}

/// Snapshot-pinned reader. Captures `Arc<ManifestSnapshot>` at construction
/// and holds it through query lifetime — new commits to the parent
/// `Supertable` don't affect this reader's view. The public read
/// methods (`bm25_search`, `bm25_search_prefix`, `vector_search`,
/// `hybrid_search`, `query_sql`) live on this handle; each drives its async kernel to
/// completion via the sync→async bridge ([`SupertableReader::block_on`]),
/// mirroring the way [`SupertableWriter`](crate::supertable::SupertableWriter)
/// drives `commit`.
#[derive(Clone)]
pub struct SupertableReader {
    manifest: Arc<ManifestSnapshot>,
    /// Per-process tombstone-bitmap cache shared with the parent
    /// `Supertable`. Query paths read through this before
    /// returning per-superfile hits so tombstoned rows never
    /// reach callers. `None` for in-memory-only supertables.
    pub(crate) tombstone_cache: Option<Arc<SidecarCache>>,
    /// Shared inner state, held only so the reader's sync read
    /// methods can drive their async kernels on the supertable's
    /// `query_runtime` — the same `Arc<SupertableInner>` the writer
    /// holds. One `Arc::clone` per `reader()`; keeping it alive also
    /// keeps the runtime alive for the reader's lifetime, so a reader
    /// captured before its parent `Supertable` drops can still query.
    inner: Arc<SupertableInner>,
    /// Per-query work collector, picked up from the caller's active
    /// [`with_op_stats`](crate::runtime_metrics::op_stats::with_op_stats)
    /// scope at mint time. `None` (the default) makes every counter
    /// flush a no-op branch. Query kernels clone the `Arc` into their
    /// fan-out bodies; the thread-local is never consulted past mint.
    pub(crate) op_stats: Option<Arc<OpStatsCollector>>,
}

/// A non-owning handle to a pinned reader snapshot, held by the SQL
/// search TVFs that live inside a cached `SessionContext`.
///
/// Caching the `SessionContext` on `SupertableInner` while its TVFs
/// held a strong `Arc<SupertableReader>` formed a reference cycle
/// (`SupertableInner` → cached `SessionContext` → TVF →
/// `Arc<SupertableReader>` → `SupertableInner`), which leaked the
/// entire consumer on every reopen. `WeakReader` breaks it: it holds a
/// `Weak<SupertableInner>` plus the pinned `Arc<ManifestSnapshot>` (a manifest
/// never points back at the inner, so it adds no cycle) and rebuilds
/// the strong reader on demand. The upgrade always succeeds while a
/// query is executing, because the live consumer keeps the inner alive.
#[derive(Clone)]
pub(crate) struct WeakReader {
    inner: Weak<SupertableInner>,
    manifest: Arc<ManifestSnapshot>,
    tombstone_cache: Option<Arc<SidecarCache>>,
    /// Per-query work collector carried through the weak round-trip. Safe
    /// because TVF exec plans are built per query; state that outlives a
    /// query (the cached SQL `SessionContext`) is constructed under
    /// [`op_stats::suppressed`] and from a detached reader, so no
    /// long-lived `WeakReader` ever holds a scope's collector.
    op_stats: Option<Arc<OpStatsCollector>>,
}

impl fmt::Debug for WeakReader {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("WeakReader").finish_non_exhaustive()
    }
}

impl WeakReader {
    /// Capture a reader's snapshot without keeping its inner alive.
    pub(crate) fn from_reader(reader: &SupertableReader) -> Self {
        Self {
            inner: Arc::downgrade(reader.inner_arc()),
            manifest: Arc::clone(reader.manifest()),
            tombstone_cache: reader.tombstone_cache.clone(),
            op_stats: reader.op_stats.clone(),
        }
    }

    /// Reconstruct the strong pinned reader, or `None` if the owning
    /// consumer has already been dropped.
    pub(crate) fn upgrade(&self) -> Option<Arc<SupertableReader>> {
        let inner = self.inner.upgrade()?;
        Some(Arc::new(SupertableReader::from_inner_pinned(
            inner,
            Arc::clone(&self.manifest),
            self.tombstone_cache.clone(),
            self.op_stats.clone(),
        )))
    }

    /// This handle over `manifest`, another snapshot of the same table.
    pub(crate) fn over(&self, manifest: Arc<ManifestSnapshot>) -> Self {
        Self {
            tombstone_cache: pinned_cache(self.tombstone_cache.as_ref(), &manifest),
            manifest,
            ..self.clone()
        }
    }
}

impl SupertableReader {
    /// How a query opens the superfiles it reads. Toward a whole local copy
    /// when the disk cache can hold the table, so a superfile read once is
    /// served from disk from then on; by ranges alone when it cannot. A cache
    /// smaller than its table would otherwise fill as many whole files as fit
    /// and evict the rest, spending the budget on the fraction of the table
    /// it holds and the bandwidth on bytes no query asked for, while the
    /// blocks every query does touch — a superfile's length and id arrays —
    /// are evicted between queries and read again.
    pub(crate) fn open_intent(&self) -> ReadIntent {
        let manifest = self.manifest();
        let Some(cache) = manifest.options.disk_cache.as_ref() else {
            return ReadIntent::Warm;
        };
        let table_bytes: u64 = manifest
            .superfiles
            .iter()
            .map(|entry| {
                entry
                    .subsection_offsets
                    .as_ref()
                    .map_or(0, |offsets| offsets.total_size)
            })
            .sum();
        if table_bytes <= cache.disk_budget_bytes() {
            ReadIntent::Warm
        } else {
            ReadIntent::Stream
        }
    }

    /// The running cost of one superfile open on this table (see
    /// `SupertableInner::open_cost_ns`); zero until a fan-out has run.
    pub(crate) fn open_cost_ns(&self) -> u64 {
        self.inner
            .open_cost_ns
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Fold one ceiling-ordered fan-out's cost per open into the running
    /// average: a quarter of the way from the old value to the sample, so
    /// a cold outlier neither sets nor erases it.
    pub(crate) fn note_open_cost(&self, sample_ns: u64) {
        Self::fold(&self.inner.open_cost_ns, sample_ns);
    }

    /// The table's learned merge policy (see `SupertableInner::tier_policy`).
    pub(crate) fn tier_policy(&self) -> &crate::supertable::query::tier::TierPolicy {
        &self.inner.tier_policy
    }

    /// The running cost of one tier entry to a merge on this table (see
    /// `SupertableInner::tier_entry_cost_ns`); zero until a merge has run.
    pub(crate) fn tier_entry_cost_ns(&self) -> u64 {
        self.inner
            .tier_entry_cost_ns
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Fold one merge's cost per entry into the running average, as
    /// [`Self::note_open_cost`] folds an open's.
    pub(crate) fn note_tier_entry_cost(&self, sample_ns: u64) {
        Self::fold(&self.inner.tier_entry_cost_ns, sample_ns);
    }

    fn fold(cell: &AtomicU64, sample_ns: u64) {
        crate::supertable::query::tier::fold_mean(cell, sample_ns, 2);
    }

    /// ManifestSnapshot id pinned at construction. Useful for asserting
    /// reader-vs-writer visibility ordering in tests.
    pub fn manifest_id(&self) -> u64 {
        self.manifest.manifest_id
    }

    /// Which table this reader queries, for the `role` span field.
    #[cfg_attr(not(feature = "detailed-tracing"), allow(dead_code))]
    pub(crate) fn role(&self) -> TableRole {
        self.inner.role
    }

    /// `true` the first time a search through this table's handle leaves
    /// out hits no user superfile owns, `false` after (see
    /// `SupertableInner::unowned_hits_warned`).
    pub(crate) fn first_unowned_hits(&self) -> bool {
        self.inner.unowned_hits_warned.set(()).is_ok()
    }

    /// Sync→async bridge for this reader's public query surface.
    /// Reuses an ambient `multi_thread` runtime via `block_in_place`
    /// when present, otherwise drives on the supertable's lazily-built
    /// `query_runtime`. Same bridge the writer's `commit` uses.
    pub(crate) fn block_on<F: Future>(&self, fut: F) -> F::Output {
        bridge_on_runtime(fut, &self.inner.query_runtime())
    }

    /// Number of superfiles visible to this reader.
    pub fn n_superfiles(&self) -> usize {
        self.manifest.superfiles.len()
    }

    #[cfg(any(test, feature = "test-helpers"))]
    test_visible! {
    /// Load every lazy manifest part and return `(superfiles, index bytes)`.
    /// Benchmarks use this to size a cache when reopening a retained table.
    fn load_superfile_storage_stats(&self) -> Result<(usize, u64), ManifestLoadError> {
        let entries = self.block_on(self.manifest.get_all_superfiles_loaded())?;
        let total_index_bytes = entries
            .iter()
            .filter_map(|entry| entry.subsection_offsets.as_ref())
            .map(|offsets| offsets.total_size)
            .sum();
        Ok((entries.len(), total_index_bytes))
    }
    }

    #[cfg(any(test, feature = "test-helpers"))]
    test_visible! {
    /// Open the reader for one superfile of the pinned snapshot, through
    /// the same tiered open the query fan-out uses (in-memory store, then
    /// disk cache, then storage). Benchmarks use it to read per-superfile
    /// metadata the search surface does not return, such as the stored
    /// document lengths and the average length a file scores at.
    fn open_superfile(&self, entry: &SuperfileEntry) -> Result<Arc<SuperfileReader>, ReaderCacheError> {
        let options = &self.manifest.options;
        self.block_on(superfile_reader(
            &options.store,
            options.disk_cache.as_ref(),
            options.storage.as_ref(),
            &entry.uri,
            &entry.storage_path(),
            entry.subsection_offsets.as_ref(),
            ReadIntent::Stream,
        ))
    }
    }

    /// Total documents across all superfiles visible to this reader.
    pub fn n_docs_total(&self) -> u64 {
        self.manifest.n_docs_total()
    }

    /// Pinned manifest. Exposed for query-side machinery
    /// (skip helpers, fan-out, etc.) to read the superfile list
    /// + summaries directly.
    pub fn manifest(&self) -> &Arc<ManifestSnapshot> {
        &self.manifest
    }

    pub(crate) fn decoded_scalar_cache(&self) -> &DecodedScalarCache {
        &self.inner.decoded_scalar_cache
    }

    /// The table state this reader shares with every other reader and
    /// writer of its handle, for a task that outlives the reader's borrow
    /// and wants the decoded-scalar cache or the options from it.
    pub(super) fn shared_inner(&self) -> Arc<SupertableInner> {
        Arc::clone(&self.inner)
    }

    /// Per-generation global BM25 idf cache shared across every reader
    /// minted from this supertable — see [`GlobalIdfCache`].
    pub(crate) fn global_idf_cache(&self) -> &GlobalIdfCache {
        &self.inner.global_idf_cache
    }

    /// The shared `Arc<SupertableInner>` backing this reader. Used to
    /// build a [`WeakReader`] that retains the snapshot without an
    /// owning cycle through a cached `SessionContext`. Module-private:
    /// `SupertableInner` is module-private; callers are
    /// [`WeakReader::from_reader`] in this file and the query module's
    /// resident-index cache lookup.
    pub(super) fn inner_arc(&self) -> &Arc<SupertableInner> {
        &self.inner
    }

    /// Rebuild a pinned reader from its parts. Pairs with
    /// [`WeakReader::upgrade`]: the SQL search TVFs cache a weak inner
    /// plus the pinned manifest, then reconstruct the strong reader at
    /// `call()` time (the consumer is always alive while a query runs).
    /// Module-private (takes the module-private `SupertableInner`); the
    /// only caller is [`WeakReader::upgrade`] in this file.
    pub(in crate::supertable) fn from_inner_pinned(
        inner: Arc<SupertableInner>,
        manifest: Arc<ManifestSnapshot>,
        tombstone_cache: Option<Arc<SidecarCache>>,
        op_stats: Option<Arc<OpStatsCollector>>,
    ) -> Self {
        Self {
            manifest,
            tombstone_cache,
            inner,
            op_stats,
        }
    }

    /// Per-supertable configuration for this reader's snapshot.
    pub(crate) fn options(&self) -> &Arc<SupertableOptions> {
        &self.inner.options
    }

    /// Whether a search on this reader splits its root span into phase spans
    /// (superfile selection, term lookup, the fan-out, the vector legs).
    ///
    /// Only on a table of more than one superfile. Each exported span costs
    /// the query a few microseconds, and on a single superfile the phases
    /// are one file each, so the root's totals already say where the time
    /// went; with more files the phase spans replace a span per file and
    /// cost less than before.
    pub(crate) fn phase_spans(&self) -> bool {
        cfg!(feature = "detailed-tracing") && self.manifest.superfiles.len() > 1
    }

    /// Cached per-table SQL schemas (scan view + scalar schema).
    pub(crate) fn sql_schemas(&self) -> Arc<SqlSchemas> {
        self.inner.sql_schemas()
    }

    /// The SQL schemas of this reader's pinned snapshot, which a later schema change leaves as
    /// they were.
    pub(crate) fn snapshot_sql_schemas(&self) -> Arc<SqlSchemas> {
        self.inner.sql_schemas_of(&self.manifest)
    }

    /// The table's value counts carried across snapshots, shared by every
    /// provider built over this table.
    pub(crate) fn value_count_carry(&self) -> Arc<ValueCountCarry> {
        Arc::clone(&self.inner.value_count_carry)
    }

    /// The statistics of superfiles' deleted rows kept for the table,
    /// shared by every provider built over it.
    pub(crate) fn deleted_stats(&self) -> Arc<DeletedStatsCache> {
        Arc::clone(&self.inner.deleted_stats)
    }

    /// Cached `SessionContext` keyed on the manifest `Arc`, reused by
    /// [`SupertableReader::query_sql`] across queries on this snapshot.
    pub(crate) fn sql_session_cache(
        &self,
    ) -> &Mutex<Option<(Arc<ManifestSnapshot>, SessionContext)>> {
        &self.inner.sql_session_cache
    }

    /// The session this reader's SQL contexts are copied from, shared by
    /// every reader of the table.
    pub(crate) fn sql_session_template(&self) -> &SessionTemplate {
        &self.inner.sql_session_template
    }

    /// Cached deterministic scalar SQL plans for this reader's manifest.
    pub(crate) fn sql_logical_plan_cache(
        &self,
    ) -> &Mutex<Option<(Arc<ManifestSnapshot>, HashMap<String, LogicalPlan>)>> {
        &self.inner.sql_logical_plan_cache
    }

    pub(crate) fn vector_index_table(&self) -> Option<&Arc<Supertable>> {
        self.inner.vector_index_table.as_ref()
    }

    /// `Some(reason)` when a **configured and materialized** hidden vector index
    /// failed to load/open at table-open (present-but-broken). `None` when the
    /// index is present (usable) or genuinely absent. Vector search uses this to
    /// fail loud on a broken index instead of falling back to a user-table scan.
    pub(crate) fn hidden_index_open_error(&self) -> Option<&str> {
        self.inner.hidden_index_open_error.get().map(String::as_str)
    }

    /// Decoded hidden deleted-`_id` set for this reader's pinned manifest,
    /// cached per manifest version so the inline bytes are decoded once per
    /// version rather than once per query (the `SidecarCache` discipline).
    ///
    /// The set itself is a deliberate duplicate of the user-table tombstones,
    /// carried inline in the hidden manifest: hidden vector search drops
    /// deleted rows from these resident bytes instead of GETting the user
    /// table's per-superfile tombstones on every query.
    pub(crate) fn hidden_deleted_ids(&self) -> Result<Arc<Vec<i128>>, HiddenDeletedError> {
        let version = self.manifest.get_manifest_id();
        {
            let guard = self
                .inner
                .hidden_deleted_cache
                .lock()
                .expect("hidden deleted-set cache mutex poisoned");
            if let Some((cached_version, ids)) = guard.as_ref()
                && *cached_version == version
            {
                return Ok(Arc::clone(ids));
            }
        }
        let ids = hidden_deleted::deleted_user_ids(&self.manifest)?;
        *self
            .inner
            .hidden_deleted_cache
            .lock()
            .expect("hidden deleted-set cache mutex poisoned") = Some((version, Arc::clone(&ids)));
        Ok(ids)
    }
}

impl fmt::Debug for SupertableReader {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SupertableReader")
            .field("manifest_id", &self.manifest.manifest_id)
            .field("n_superfiles", &self.manifest.superfiles.len())
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use std::{
        collections::{HashMap, HashSet},
        ops::Range,
        path::Path,
        sync::{
            Arc,
            atomic::{AtomicBool, Ordering},
            mpsc,
        },
        thread,
        time::Duration,
    };

    use arrow::util::display::array_value_to_string;
    use arrow_array::{
        Array, ArrayRef, FixedSizeListArray, Float32Array, LargeStringArray, RecordBatch,
        cast::AsArray,
    };
    use arrow_schema::{DataType, Field, Schema};
    use async_trait::async_trait;
    use bytes::Bytes;
    use object_store::MultipartUpload;
    use tempfile::TempDir;
    use uuid::Uuid;

    use super::*;
    use crate::{
        config::{CrcVerification, OptimizeOptions},
        memory::ConnectionMemoryBudget,
        runtime_metrics::io::{UriClass, UsageMeter},
        storage::{LocalFsStorageProvider, ObjectMeta, StorageError, StorageProvider},
        superfile::{
            builder::{FtsConfig, VectorConfig},
            fts::reader::Bm25SearchOptions,
            vector::{distance::Metric, layout::VectorLayout, rerank_codec::RerankCodec},
        },
        supertable::{
            gc::superseded::reclaim,
            manifest::{
                ScalarStats, ScalarStatsAgg, SuperfileEntry, SuperfileUri,
                commit::{POINTER_PATH, get_current_manifest_etag},
                disk_cache::MetadataDiskCache,
                list::PartitionStrategy,
            },
            opann::MODALITY_MIN_CELL_DOCS,
            options::Consistency,
            query::dispatch::open_reader,
            reader_cache::{
                ColdFetchMode, DiskCacheConfig, DiskCacheStore,
                disk::test_support::read_and_release,
            },
            schema::{FieldId, LegacyNames},
            slow_vector_state::{self, PendingDrainState},
            writer::{
                CommitListMetadata, DRAIN_CHECKPOINT_SCHEMA, REPACK_CHECKPOINT_SCHEMA,
                persist_commit_async, scan_cell_parents, split_overflow_cell,
                stamp_slow_vector_state,
            },
        },
        test_helpers::{
            build_title_batch, copy_dir_recursive, default_disk_cache, default_supertable_options,
            default_tokenizer,
            fault_storage::{FaultOp, FaultStorage},
            slow_storage::SlowStorage,
        },
    };

    // ---- moving the served manifest forward ----------------------------

    /// Threads racing [`SupertableInner::update_manifest`].
    const UPDATE_RACE_THREADS: u64 = 8;
    /// Updates each racing thread makes.
    const UPDATE_RACE_ROUNDS: u64 = 200;

    /// An older or equal manifest never replaces the one a handle serves; a
    /// newer one does.
    #[test]
    fn advance_manifest_keeps_the_newer() {
        let st = Supertable::create(default_supertable_options()).expect("create");
        let older = st.inner.manifest.load_full();
        st.append(&build_title_batch(&["one row"])).expect("append");
        let served = st.inner.manifest.load_full();
        assert!(served.get_manifest_id() > older.get_manifest_id());

        assert!(!st.inner.advance_manifest(Arc::clone(&older)), "older took");
        assert!(Arc::ptr_eq(&st.inner.manifest.load_full(), &served));

        let same_id = Arc::new(served.with_drained_ranges(served.get_drained_ranges()));
        assert_eq!(same_id.get_manifest_id(), served.get_manifest_id());
        assert!(!st.inner.advance_manifest(same_id), "an equal id took");
        assert!(Arc::ptr_eq(&st.inner.manifest.load_full(), &served));

        let newer = Arc::new(served.with_appended(Vec::new()));
        assert!(
            st.inner.advance_manifest(Arc::clone(&newer)),
            "newer refused"
        );
        assert!(Arc::ptr_eq(&st.inner.manifest.load_full(), &newer));
    }

    /// Racing updates of a storage-less table each land: none is derived from
    /// a manifest another replaced and then stored over it.
    #[test]
    fn update_manifest_loses_no_racing_update() {
        let st = Supertable::create(default_supertable_options()).expect("create");
        let start = st.inner.manifest.load().get_manifest_id();
        let racers: Vec<_> = (0..UPDATE_RACE_THREADS)
            .map(|_| {
                let st = st.clone();
                thread::spawn(move || {
                    for _ in 0..UPDATE_RACE_ROUNDS {
                        st.inner
                            .update_manifest(|old| {
                                Ok::<_, BuildError>(old.with_appended(Vec::new()))
                            })
                            .expect("update");
                    }
                })
            })
            .collect();
        for racer in racers {
            racer.join().expect("join");
        }
        assert_eq!(
            st.inner.manifest.load().get_manifest_id(),
            start + UPDATE_RACE_THREADS * UPDATE_RACE_ROUNDS,
            "an update was lost"
        );
    }

    /// Files in a table of small files ([`table_of_small_files`]).
    const HELD_FILES: usize = 3;
    /// How long that test lets downloads run while the cached session holds their files.
    const HELD_WAIT: Duration = Duration::from_millis(300);
    /// How long it gives them once the cached session is gone.
    const RELEASED_WAIT: Duration = Duration::from_secs(30);
    /// A defer window longer than the test, as the benches set it, so a held file stays held.
    const LONG_DEFER: Duration = Duration::from_secs(3600);
    /// Bytes of text in each file of [`table_of_files_past_the_tail`]: more than a planning open
    /// reads from a file's tail, so a planning open leaves most of the file unread.
    const PAST_THE_TAIL_TEXT_BYTES: usize = 96 * 1024;
    /// Letters in each word of that text.
    const FILLER_WORD_LETTERS: usize = 8;
    /// Multiplier of the generator that draws that text, so it does not compress.
    const FILLER_LCG_MULT: u64 = 6_364_136_223_846_793_005;
    /// Increment of that generator.
    const FILLER_LCG_INC: u64 = 1_442_695_040_888_963_407;
    /// Shift taking the generator's top bits, its most random, for each letter.
    const FILLER_LCG_SHIFT: u32 = 59;
    /// Letters from `a` that text draws on.
    const FILLER_ALPHABET: u8 = 26;

    fn rerank_payloads_by_stable_id(table: &Supertable) -> HashMap<i128, Vec<u8>> {
        let table_reader = table.reader().expect("reader");
        let manifest = table_reader.manifest();
        let entries = bridge_sync_to_async(manifest.get_all_superfiles_loaded())
            .expect("load superfile entries");
        let mut payloads = HashMap::new();
        for entry in entries {
            let reader = bridge_sync_to_async(open_reader(
                &manifest.options.store,
                manifest.options.disk_cache.as_ref(),
                manifest.options.storage.as_ref(),
                &entry,
                ReadIntent::Warm,
            ))
            .expect("open superfile");
            let vector = reader.vec().expect("vector reader");
            let rows = bridge_sync_to_async(vector.materialized_index_rows_async("emb"))
                .expect("materialized residual rows")
                .expect("index column present");
            for row in rows {
                let mut bytes = row.encoded.codes;
                bytes.extend_from_slice(&row.encoded.residuals);
                if let Some(previous) = payloads.insert(row.stable_id, bytes.clone()) {
                    assert_eq!(previous, bytes, "replica payload changed");
                }
            }
        }
        payloads
    }

    fn schema() -> Arc<Schema> {
        Arc::new(Schema::new(vec![Field::new(
            "title",
            DataType::LargeUtf8,
            false,
        )]))
    }

    fn opts() -> SupertableOptions {
        let _tk = default_tokenizer();
        SupertableOptions::new(schema(), vec![FtsConfig::new("title")], vec![])
            .expect("valid options")
    }

    fn entry(n_docs: u64) -> Arc<SuperfileEntry> {
        let id = Uuid::new_v4();
        Arc::new(SuperfileEntry {
            constant_columns: None,
            physical_schema: None,
            stem: None,
            birth_version: 0,
            superfile_id: id,
            uri: SuperfileUri(id),
            n_docs,
            id_min: 0,
            id_max: n_docs.saturating_sub(1) as i128,
            scalar_stats: ScalarStats::default(),
            fts_summary: HashMap::new(),
            vector_summary: HashMap::new(),
            partition_key: Vec::new(),
            partition_hint: None,
            vector_layout: crate::superfile::vector::layout::VectorLayout::Ivf,
            subsection_offsets: None,
        })
    }

    /// Test-only helper: publish a successor manifest by appending
    /// superfiles and ArcSwap'ing the result into place. Equivalent
    /// to what the writer will do at commit time, exposed here so
    /// the manifest-swap behavior can be exercised in tests
    /// without depending on writer machinery.
    fn publish_appended(st: &Supertable, entries: Vec<Arc<SuperfileEntry>>) {
        let old = st.inner.manifest.load();
        let new = old.with_appended(entries);
        st.inner.manifest.store(Arc::new(new));
    }

    /// The hidden vector index runs at the width the pass was asked for.
    ///
    /// An operator who sets `max_concurrent_jobs` is sizing one machine, and
    /// the hidden pass runs on it out of the same pools. Deriving its own width
    /// there would leave `Some(1)` meaning "serial, except for half the work".
    #[test]
    fn the_hidden_index_follows_the_width_it_was_given() {
        assert_eq!(
            hidden_vector_index_compaction_settings(Some(1), CompactionSteps::default())
                .max_concurrent_jobs,
            Some(1),
            "a serial pass must be serial on both tables"
        );
        assert_eq!(
            hidden_vector_index_compaction_settings(Some(4), CompactionSteps::default())
                .max_concurrent_jobs,
            Some(4)
        );
        assert_eq!(
            hidden_vector_index_compaction_settings(None, CompactionSteps::default())
                .max_concurrent_jobs,
            None,
            "unset still derives, as the user table does"
        );
    }

    #[test]
    fn create_returns_handle_with_empty_initial_manifest() {
        let st = Supertable::create(opts()).expect("create");
        assert_eq!(st.manifest_id(), 0);
        let r = st.reader().expect("reader");
        assert_eq!(r.manifest_id(), 0);
        assert_eq!(r.n_superfiles(), 0);
        assert_eq!(r.n_docs_total(), 0);
    }

    #[test]
    fn supertable_clone_shares_inner_state() {
        let st1 = Supertable::create(opts()).expect("create");
        let st2 = st1.clone();
        // Same Arc<SupertableInner> behind both clones — verify
        // by mutating through one and observing through the other.
        publish_appended(&st1, vec![entry(50)]);
        assert_eq!(st2.manifest_id(), 1);
    }

    #[test]
    fn options_accessor_returns_arc_to_validated_options() {
        let st = Supertable::create(opts()).expect("create");
        let opts_arc = st.options();
        assert_eq!(opts_arc.id_column, "_id");
        assert_eq!(opts_arc.fts_columns.len(), 1);
    }

    #[test]
    fn reader_pins_manifest_across_subsequent_commits() {
        // The load-bearing reader-isolation invariant: a reader
        // captured before a commit must keep seeing the pre-commit
        // manifest, even after the writer has ArcSwap::store'd a
        // new one.
        let st = Supertable::create(opts()).expect("create");

        // Pin reader at manifest_id = 0.
        let pinned = st.reader().expect("reader");
        assert_eq!(pinned.manifest_id(), 0);
        assert_eq!(pinned.n_superfiles(), 0);

        // Publish 2 superfiles → manifest_id = 1.
        publish_appended(&st, vec![entry(10), entry(20)]);
        assert_eq!(st.manifest_id(), 1);

        // Pinned reader still sees the OLD manifest.
        assert_eq!(pinned.manifest_id(), 0);
        assert_eq!(pinned.n_superfiles(), 0);

        // Fresh reader sees the NEW manifest.
        let fresh = st.reader().expect("reader");
        assert_eq!(fresh.manifest_id(), 1);
        assert_eq!(fresh.n_superfiles(), 2);
        assert_eq!(fresh.n_docs_total(), 30);
    }

    #[test]
    fn manifest_immutability_property() {
        // Property: every successor manifest is structurally
        // independent of its predecessors. After several commits,
        // each prior reader's pinned manifest reports its
        // construction-time state, not the latest.
        let st = Supertable::create(opts()).expect("create");

        let r0 = st.reader().expect("reader");
        publish_appended(&st, vec![entry(1)]);
        let r1 = st.reader().expect("reader");
        publish_appended(&st, vec![entry(2)]);
        let r2 = st.reader().expect("reader");
        publish_appended(&st, vec![entry(3)]);
        let r3 = st.reader().expect("reader");

        // Each reader's manifest_id matches the one published at
        // its capture time.
        assert_eq!(r0.manifest_id(), 0);
        assert_eq!(r1.manifest_id(), 1);
        assert_eq!(r2.manifest_id(), 2);
        assert_eq!(r3.manifest_id(), 3);

        // Superfile counts are monotonic across capture times.
        assert_eq!(r0.n_superfiles(), 0);
        assert_eq!(r1.n_superfiles(), 1);
        assert_eq!(r2.n_superfiles(), 2);
        assert_eq!(r3.n_superfiles(), 3);

        // Doc counts add up correctly per pinned snapshot.
        assert_eq!(r0.n_docs_total(), 0);
        assert_eq!(r1.n_docs_total(), 1);
        assert_eq!(r2.n_docs_total(), 1 + 2);
        assert_eq!(r3.n_docs_total(), 1 + 2 + 3);
    }

    #[test]
    fn reader_manifest_arc_outlives_supertable_drop() {
        // The reader's pinned Arc<ManifestSnapshot> must keep the manifest
        // alive even after the parent Supertable is dropped. This
        // is the "snapshot pinned past the supertable's lifetime"
        // guarantee — the underlying superfiles stay reachable.
        let r = {
            let st = Supertable::create(opts()).expect("create");
            publish_appended(&st, vec![entry(5)]);
            st.reader().expect("reader")
            // st dropped here; reader survives.
        };
        assert_eq!(r.manifest_id(), 1);
        assert_eq!(r.n_superfiles(), 1);
        assert_eq!(r.n_docs_total(), 5);
    }

    #[test]
    fn many_concurrent_readers_share_one_manifest() {
        // Two readers issued at the same point should pin the SAME
        // Arc<ManifestSnapshot>. The Arc-share is what makes "thousands of
        // concurrent readers" cheap: one allocation, N+1 ref count.
        let st = Supertable::create(opts()).expect("create");
        publish_appended(&st, vec![entry(7)]);
        let r1 = st.reader().expect("reader");
        let r2 = st.reader().expect("reader");
        assert!(Arc::ptr_eq(r1.manifest(), r2.manifest()));
    }

    #[test]
    fn debug_format_doesnt_explode() {
        let st = Supertable::create(opts()).expect("create");
        let s = format!("{:?}", st);
        assert!(s.contains("Supertable"));

        let r = st.reader().expect("reader");
        let s = format!("{:?}", r);
        assert!(s.contains("SupertableReader"));
    }

    #[test]
    fn schema_returns_user_schema_without_injected_id() {
        let st = Supertable::create(opts()).expect("create");
        let sch = st.schema();
        // The user-facing schema is exactly the column the test fixture
        // declared — the auto-injected `_id` is not part of it.
        assert_eq!(sch.fields().len(), 1);
        assert_eq!(sch.field(0).name(), "title");
    }

    #[test]
    fn manifest_accessor_matches_reader_manifest_id() {
        let st = Supertable::create(opts()).expect("create");
        assert_eq!(st.manifest_id(), 0);
        publish_appended(&st, vec![entry(3)]);
        // The handle-level `manifest_id` advances with the swap, and a
        // fresh reader pins the same value.
        assert_eq!(st.manifest_id(), 1);
        assert_eq!(st.reader().expect("reader").manifest_id(), 1);
    }

    #[test]
    fn handle_id_is_stable_for_a_handle_and_distinct_across_handles() {
        let st1 = Supertable::create(opts()).expect("create");
        let st2 = Supertable::create(opts()).expect("create");
        // Stable within one handle (and its clones).
        assert_eq!(st1.handle_id(), st1.clone().handle_id());
        // Distinct across independently-created handles.
        assert_ne!(st1.handle_id(), st2.handle_id());
    }

    #[test]
    fn query_runtime_is_process_shared() {
        let st1 = Supertable::create(opts()).expect("create");
        let st2 = Supertable::create(opts()).expect("create");
        // Every handle sees the one process-level query runtime — repeated
        // calls and independent handles never build extra tokio workers.
        assert!(Arc::ptr_eq(&st1.query_runtime(), &st1.query_runtime()));
        assert!(Arc::ptr_eq(&st1.query_runtime(), &st2.query_runtime()));
    }

    /// A caller on a runtime of its own still has its future driven on the
    /// table's: that runtime is the one the table's reads wake.
    #[test]
    fn block_on_drives_on_the_table_runtime_whatever_the_caller_runs_on() {
        let st = Supertable::create(opts()).expect("create");
        let table_runtime = format!("{:?}", st.query_runtime().handle().id());
        let seen = st.block_on(async { format!("{:?}", tokio::runtime::Handle::current().id()) });
        assert_eq!(seen, table_runtime, "no runtime of the caller's");

        let caller = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(1)
            .build()
            .expect("caller runtime");
        let caller_runtime = format!("{:?}", caller.handle().id());
        let on_worker = caller.block_on({
            let st = st.clone();
            async move {
                tokio::spawn(async move {
                    st.block_on(async { format!("{:?}", tokio::runtime::Handle::current().id()) })
                })
                .await
                .expect("task")
            }
        });
        assert_eq!(on_worker, table_runtime, "a worker of the caller's runtime");
        let on_blocking = caller.block_on({
            let st = st.clone();
            async move {
                tokio::task::spawn_blocking(move || {
                    st.block_on(async { format!("{:?}", tokio::runtime::Handle::current().id()) })
                })
                .await
                .expect("blocking task")
            }
        });
        assert_eq!(
            on_blocking, table_runtime,
            "a blocking thread of the caller's runtime"
        );
        assert_ne!(table_runtime, caller_runtime);
    }

    #[test]
    fn block_on_query_drives_a_future_to_completion() {
        let st = Supertable::create(opts()).expect("create");
        let out = st.block_on_query(async { 7_u32 + 35 });
        assert_eq!(out, 42);
    }

    #[test]
    fn stats_reports_in_memory_snapshot() {
        let st = Supertable::create(opts()).expect("create");
        publish_appended(&st, vec![entry(10), entry(20)]);
        let s = st.stats();
        assert_eq!(s.manifest_id, 1);
        assert_eq!(s.n_superfiles, 2);
        // In-memory supertable has no manifest list / disk cache.
        assert_eq!(s.n_manifest_parts, 0);
        assert_eq!(s.mmap_resident_bytes, None);
        assert_eq!(s.n_cold_fetches, None);
    }

    #[test]
    fn wait_until_warm_is_noop_without_disk_cache() {
        let st = Supertable::create(opts()).expect("create");
        // No disk cache attached → returns Ok immediately.
        st.wait_until_warm(Duration::from_millis(1))
            .expect("warm no-op");
    }

    /// A cached SQL session holds the files its statements read, so the downloads their scans
    /// started wait while it lives. Dropping the cached sessions lets them finish.
    #[test]
    fn dropping_cached_sessions_lets_held_files_download() {
        let storage_dir = TempDir::new().expect("storage tempdir");
        let cache_dir = TempDir::new().expect("cache tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(storage_dir.path()).expect("provider"));
        drop(table_of_files_past_the_tail(&storage));
        let cache = DiskCacheStore::new_unpinned(
            Arc::clone(&storage),
            DiskCacheConfig {
                cache_root: cache_dir.path().to_path_buf(),
                cold_fetch_mode: ColdFetchMode::LazyForegroundWithBackgroundFill,
                promotion_defer_timeout: LONG_DEFER,
                ..Default::default()
            },
        )
        .expect("cache");
        let st = Supertable::open(
            default_supertable_options()
                .with_storage(storage)
                .with_disk_cache(cache),
        )
        .expect("open");
        st.reader()
            .expect("reader")
            .query_sql("SELECT title FROM supertable WHERE title LIKE '%alpha%'")
            .expect("query");

        assert!(
            st.wait_until_warm(HELD_WAIT).is_err(),
            "the cached session holds the files, so their downloads wait"
        );
        assert_eq!(
            st.stats().mmap_resident_bytes,
            Some(0),
            "no download has landed while the files are held"
        );
        st.drop_cached_sessions_for_test();
        st.wait_until_warm(RELEASED_WAIT)
            .expect("with the session gone, the downloads finish");
        assert!(
            st.stats()
                .mmap_resident_bytes
                .is_some_and(|bytes| bytes > 0),
            "and land: the files are now whole on local disk, not cancelled"
        );
    }

    /// A storage-backed table of [`HELD_FILES`] one-commit files, each holding a row of
    /// [`PAST_THE_TAIL_TEXT_BYTES`] of text: a planning open does not read the whole file, so a
    /// scan of its rows does, and starts its download.
    fn table_of_files_past_the_tail(storage: &Arc<dyn StorageProvider>) -> Supertable {
        let table =
            Supertable::create(default_supertable_options().with_storage(Arc::clone(storage)))
                .expect("create");
        for file in 0..HELD_FILES {
            let mut writer = table.writer().expect("writer");
            let title = format!("alpha {file} {}", filler_text(file as u64));
            writer
                .append(&build_title_batch(&[&title, "beta"]))
                .expect("append");
            writer.commit().expect("commit");
        }
        table
    }

    /// [`PAST_THE_TAIL_TEXT_BYTES`] of pseudo-random lowercase words drawn from `seed`.
    fn filler_text(seed: u64) -> String {
        let mut state = seed;
        let mut text = String::with_capacity(PAST_THE_TAIL_TEXT_BYTES);
        while text.len() < PAST_THE_TAIL_TEXT_BYTES {
            for _ in 0..FILLER_WORD_LETTERS {
                state = state
                    .wrapping_mul(FILLER_LCG_MULT)
                    .wrapping_add(FILLER_LCG_INC);
                text.push(char::from(
                    b'a' + (state >> FILLER_LCG_SHIFT) as u8 % FILLER_ALPHABET,
                ));
            }
            text.push(' ');
        }
        text
    }

    /// A storage-backed table of [`HELD_FILES`] one-commit files, opened with `options`.
    fn table_of_small_files(
        storage: &Arc<dyn StorageProvider>,
        options: impl Fn(SupertableOptions) -> SupertableOptions,
    ) -> Supertable {
        let table = Supertable::create(options(
            default_supertable_options().with_storage(Arc::clone(storage)),
        ))
        .expect("create");
        for file in 0..HELD_FILES {
            let mut writer = table.writer().expect("writer");
            writer
                .append(&build_title_batch(&[&format!("alpha {file}"), "beta"]))
                .expect("append");
            writer.commit().expect("commit");
        }
        table
    }

    fn manifest_uris(table: &Supertable) -> FxHashSet<SuperfileUri> {
        table
            .reader()
            .expect("reader")
            .manifest()
            .get_all_superfiles()
            .iter()
            .map(|entry| entry.uri)
            .collect()
    }

    /// The committed fixture, a table whose manifest parts an older engine wrote at part
    /// major 3, opened by this one. Its counts, extremes and filters answer as its rows do: read
    /// as it is; after an append, which writes a part at the current major beside the old ones,
    /// its new file recording any column it holds one value in and the old files recording
    /// none; after an optimize; and on a fresh handle.
    #[test]
    fn a_table_of_older_manifest_parts_answers_as_its_rows_through_new_commits() {
        let fixture = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/pre_checked_term_index_table");
        let dir = TempDir::new().expect("tempdir");
        copy_dir_recursive(&fixture, dir.path());
        let schema = Arc::new(Schema::new(vec![Field::new(
            "body",
            DataType::LargeUtf8,
            true,
        )]));
        let options = || {
            let storage: Arc<dyn StorageProvider> =
                Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
            let mut fts = FtsConfig::new("body");
            fts.positions = true;
            SupertableOptions::new(Arc::clone(&schema), vec![fts], vec![])
                .expect("options")
                .with_storage(storage)
        };
        let repeated = "the same words in every row";
        let one = |st: &Supertable, sql: &str| -> String {
            let batches = st.reader().expect("reader").query_sql(sql).expect(sql);
            array_value_to_string(batches[0].column(0), 0).expect("text")
        };
        let check = |st: &Supertable, step: &str| {
            let bodies: Vec<Option<String>> = st
                .reader()
                .expect("reader")
                .query_sql("SELECT body FROM supertable")
                .expect("scan")
                .iter()
                .flat_map(|batch| {
                    let bodies = batch.column(0).as_string::<i64>();
                    (0..bodies.len())
                        .map(|i| bodies.is_valid(i).then(|| bodies.value(i).to_owned()))
                        .collect::<Vec<_>>()
                })
                .collect();
            let present: Vec<&String> = bodies.iter().flatten().collect();
            let truth = [
                bodies.len().to_string(),
                present.len().to_string(),
                present
                    .iter()
                    .min()
                    .map(|v| v.to_string())
                    .unwrap_or_default(),
                present
                    .iter()
                    .max()
                    .map(|v| v.to_string())
                    .unwrap_or_default(),
                present
                    .iter()
                    .filter(|v| **v == repeated)
                    .count()
                    .to_string(),
            ];
            let answered = [
                one(st, "SELECT count(*) FROM supertable"),
                one(st, "SELECT count(body) FROM supertable"),
                one(st, "SELECT min(body) FROM supertable"),
                one(st, "SELECT max(body) FROM supertable"),
                one(
                    st,
                    &format!("SELECT count(*) FROM supertable WHERE body = '{repeated}'"),
                ),
            ];
            assert_eq!(answered, truth, "{step}");
        };
        let st = Supertable::open(options()).expect("open the fixture");
        let old: HashSet<Uuid> = st
            .inner()
            .manifest
            .load_full()
            .get_all_superfiles()
            .iter()
            .map(|e| e.superfile_id)
            .collect();
        assert!(!old.is_empty());
        check(&st, "read as the older engine left it");

        let mut w = st.writer().expect("writer");
        let col: ArrayRef = Arc::new(LargeStringArray::from(vec![repeated; 20]));
        w.append(&RecordBatch::try_new(Arc::clone(&schema), vec![col]).expect("batch"))
            .expect("append");
        w.commit().expect("commit");
        drop(w);
        check(&st, "after this engine's first commit");
        let manifest = st.inner().manifest.load_full();
        for entry in manifest.get_all_superfiles() {
            if old.contains(&entry.superfile_id) {
                assert!(
                    entry.constant_columns.is_none(),
                    "an older file records nothing"
                );
            }
            for (column, stats) in entry.scalar_stats.columns() {
                let stats = stats.stats();
                let constant = stats
                    .constant_value(entry.n_docs)
                    .and_then(|value| ScalarStatsAgg::constant(&value, entry.n_docs));
                if old.contains(&entry.superfile_id)
                    || column == FieldId::ID_COLUMN
                    || stats.min.data_type().is_floating()
                    || constant.as_ref() != Some(&stats)
                {
                    continue;
                }
                assert!(
                    entry
                        .constant_columns
                        .as_ref()
                        .is_some_and(|c| c.contains(column)),
                    "the new file records column {column:?}"
                );
            }
        }

        st.optimize(&OptimizeOptions::default()).expect("optimize");
        check(&st, "after an optimize");
        drop(st);
        check(
            &Supertable::open(options()).expect("reopen"),
            "on a fresh handle",
        );
    }

    /// What the disk cache is told is live is the current manifest's files: a compaction's inputs
    /// leave it and its output joins. It is built once per manifest.
    #[test]
    fn live_superfiles_are_the_current_manifests() {
        let storage_dir = TempDir::new().expect("storage tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(storage_dir.path()).expect("provider"));
        let table = table_of_small_files(&storage, |options| options);
        let before = manifest_uris(&table);
        assert_eq!(before.len(), HELD_FILES);

        let live = table.inner.live_superfiles().expect("complete list");
        assert_eq!(*live, before);
        assert!(
            Arc::ptr_eq(
                &live,
                &table.inner.live_superfiles().expect("complete list")
            ),
            "kept for the same manifest"
        );

        table
            .compact(&compaction_test_settings())
            .expect("compaction");
        let after = manifest_uris(&table);
        assert!(after.is_disjoint(&before), "every input was replaced");
        assert_eq!(
            *table.inner.live_superfiles().expect("complete list"),
            after
        );
    }

    /// A table opened without its parts cannot name its files, so it names none as live rather
    /// than the few it has loaded, until it has loaded them all.
    #[test]
    fn a_table_with_unloaded_parts_names_no_live_superfiles() {
        let storage_dir = TempDir::new().expect("storage tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(storage_dir.path()).expect("provider"));
        let spill_every_commit =
            |options: SupertableOptions| options.with_part_size_threshold_bytes(1);
        drop(table_of_small_files(&storage, spill_every_commit));

        let lazy = Supertable::open(spill_every_commit(
            default_supertable_options()
                .with_storage(Arc::clone(&storage))
                .with_eager_load_threshold(0),
        ))
        .expect("open");
        assert!(lazy.inner.live_superfiles().is_none());
        lazy.block_on_query(async {
            lazy.inner
                .manifest
                .load_full()
                .get_all_superfiles_loaded()
                .await
                .expect("load every part")
        });
        assert_eq!(
            lazy.inner
                .live_superfiles()
                .expect("every part loaded")
                .len(),
            HELD_FILES
        );

        let eager = Supertable::open(spill_every_commit(
            default_supertable_options().with_storage(storage),
        ))
        .expect("open");
        assert_eq!(
            eager.inner.live_superfiles().expect("complete list").len(),
            HELD_FILES
        );
    }

    /// A table registers with its disk cache, so under pressure the cache evicts a file the
    /// table does not name before an older one it does.
    #[test]
    fn the_disk_cache_evicts_what_the_table_no_longer_names_first() {
        let cache_dir = TempDir::new().expect("cache tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(cache_dir.path()).expect("provider"));
        let cache = default_disk_cache(Arc::clone(&storage), &cache_dir.path().join("cache"));
        let table = Supertable::create(opts().with_disk_cache(Arc::clone(&cache))).expect("create");
        let named = entry(1);
        let replaced = SuperfileUri::new_v4();
        table.block_on_query(async {
            for uri in [named.uri, replaced] {
                read_and_release(&cache, &uri).await;
            }
        });
        publish_appended(&table, vec![named.clone()]);

        table
            .block_on_query(cache.evict_at_least(1))
            .expect("evict");

        assert!(cache.is_mmap_promoted(&named.uri), "the named file stays");
        assert!(!cache.is_mmap_promoted(&replaced), "the other went");
    }

    #[test]
    fn debug_cached_session_populates_the_session_cache() {
        let st = Supertable::create(opts()).expect("create");
        // Building the diagnostic session forces a SessionContext to be
        // built and cached on the inner.
        let _ctx = st.__debug_cached_session();
        let guard = st
            .sql_session_cache()
            .lock()
            .expect("sql_session_cache mutex");
        assert!(guard.is_some(), "session cache populated after warm-up");
    }

    #[test]
    fn weak_reader_round_trips_and_debug() {
        let st = Supertable::create(opts()).expect("create");
        publish_appended(&st, vec![entry(4)]);
        let reader = st.reader().expect("reader");
        let weak = WeakReader::from_reader(&reader);
        // Debug is non-exhaustive but must not explode.
        assert!(format!("{weak:?}").contains("WeakReader"));
        // While the parent + reader are alive, upgrade succeeds and
        // observes the same pinned snapshot.
        let upgraded = weak.upgrade().expect("upgrade while inner alive");
        assert_eq!(upgraded.manifest_id(), reader.manifest_id());
        assert_eq!(upgraded.n_superfiles(), 1);
    }

    #[test]
    fn weak_reader_upgrade_fails_after_inner_dropped() {
        let weak = {
            let st = Supertable::create(opts()).expect("create");
            let reader = st.reader().expect("reader");
            let weak = WeakReader::from_reader(&reader);
            drop(reader);
            drop(st);
            weak
        };
        // The owning inner is gone, so upgrade yields None.
        assert!(weak.upgrade().is_none());
    }

    #[test]
    fn reader_options_match_handle_options() {
        let st = Supertable::create(opts()).expect("create");
        let r = st.reader().expect("reader");
        // The reader's options accessor reaches the same validated
        // options the handle exposes.
        assert_eq!(r.options().id_column, st.options().id_column);
        assert_eq!(r.options().fts_columns.len(), 1);
    }

    #[test]
    fn vector_search_works_after_commit_and_drain() {
        use std::sync::Arc;

        use arrow_array::{Array, FixedSizeListArray, Float32Array, LargeStringArray};
        use arrow_schema::{DataType, Field, Schema};

        use crate::superfile::{
            builder::{FtsConfig, VectorConfig},
            reader::VectorSearchOptions,
            vector::{distance::Metric, rerank_codec::RerankCodec},
        };

        let dim = 16usize;
        let item_field = Arc::new(Field::new("item", DataType::Float32, true));
        let schema = Arc::new(Schema::new(vec![
            Field::new("title", DataType::LargeUtf8, false),
            Field::new(
                "emb",
                DataType::FixedSizeList(item_field.clone(), dim as i32),
                false,
            ),
        ]));
        let pool = Arc::new(
            rayon::ThreadPoolBuilder::new()
                .num_threads(1)
                .build()
                .expect("pool"),
        );
        let dir = TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let make_options = || {
            SupertableOptions::new(
                schema.clone(),
                vec![FtsConfig::new("title")],
                vec![VectorConfig {
                    column: "emb".into(),
                    dim,
                    rot_seed: 7,
                    metric: Metric::Cosine,
                    rerank_codec: RerankCodec::Sq8FixedResidual,
                    provided_centroids: None,
                }],
            )
            .expect("valid options")
            .with_storage(Arc::clone(&storage))
            .with_writer_pool(Arc::clone(&pool))
        };
        let st = Supertable::create(make_options()).expect("create");
        assert!(
            st.reader().expect("reader").vector_index_table().is_some(),
            "vector columns + storage must create hidden index sibling"
        );

        let titles = LargeStringArray::from(vec!["a", "b", "c"]);
        let flat = Float32Array::from(vec![1.0f32; 3 * dim]);
        let fsl = FixedSizeListArray::new(item_field, dim as i32, Arc::new(flat), None);
        let batch = arrow_array::RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(titles) as Arc<dyn Array>,
                Arc::new(fsl) as Arc<dyn Array>,
            ],
        )
        .expect("batch");

        let mut w = st.writer().expect("writer");
        w.append(&batch).expect("append");
        w.commit().expect("commit");

        assert!(st.reader().expect("reader").n_superfiles() > 0);
        let user_payloads = rerank_payloads_by_stable_id(&st);
        let hidden = st
            .reader()
            .expect("reader")
            .vector_index_table()
            .expect("hidden index")
            .clone();
        assert_eq!(
            hidden.options().vector_columns[0].rerank_codec,
            RerankCodec::Sq8FixedResidual,
            "hidden table must inherit the fixed residual codec"
        );
        // Phase B: the commit does NOT dual-write into the hidden table. It only
        // bootstraps the global cell grid into the hidden manifest; the cell
        // superfiles are drained from the user superfiles on demand.
        assert_eq!(
            hidden.reader().expect("reader").n_superfiles(),
            0,
            "commit must not dual-write into the hidden table"
        );
        assert!(
            st.reader()
                .expect("reader")
                .manifest()
                .get_global_vector_index()
                .is_some_and(|g| g.grid.n_cent > 0 && g.grid.dim > 0),
            "commit must bootstrap the global cell grid into the user manifest"
        );
        // The finer user-side grid is trained exactly when the two counts
        // differ; with the default single grid (`user_cell_count` ==
        // `hidden_cell_count`) it stays `None` and the user side falls back
        // to `grid` via `into_user_grid`.
        let user_grid_trained = st
            .reader()
            .expect("reader")
            .manifest()
            .get_global_vector_index()
            .is_some_and(|g| {
                g.user_grid
                    .as_ref()
                    .is_some_and(|u| u.n_cent > 0 && u.dim > 0)
            });
        assert_eq!(
            user_grid_trained,
            user_vector_cell_count(st.options()) != hidden_vector_cell_count(st.options()),
            "user-side grid must be trained exactly when the cell counts differ"
        );
        assert_eq!(
            st.reader().expect("reader").manifest().superfiles[0].vector_layout,
            VectorLayout::MultiCellIvf,
            "grid commit must emit packed user MultiCellIvf superfiles"
        );

        let mut q = vec![0.0f32; dim];
        q[0] = 1.0;
        // Pre-drain: with empty cells the query falls back to the user superfiles.
        let hits = st
            .reader()
            .expect("reader")
            .vector_hits("emb", &q, 3, VectorSearchOptions::new(), None)
            .expect("vector search");
        assert!(
            !hits.is_empty(),
            "pre-drain search must fall back to the user superfiles"
        );

        // Reopen before drain: the user flat view is lazy/empty and its
        // superfile entries live in manifest parts. Drain must hydrate those
        // authoritative parts rather than treating the table as empty.
        drop(w);
        drop(hidden);
        drop(st);
        let st = Supertable::open(make_options()).expect("reopen before drain");
        let hidden = st
            .reader()
            .expect("reader")
            .vector_index_table()
            .expect("hidden index after reopen")
            .clone();

        // Drain the parts-backed user superfiles into hidden cells; the query
        // is now served by the hidden cell index.
        st.drain_vectors_to_cells_sync().expect("drain to cells");
        let hidden_payloads = rerank_payloads_by_stable_id(&hidden);
        assert_eq!(
            hidden_payloads, user_payloads,
            "fixed residual payloads must survive default k-means drain"
        );
        assert!(
            hidden.reader().expect("reader").n_superfiles() > 0,
            "drain must populate the hidden cell index"
        );
        let hits2 = st
            .reader()
            .expect("reader")
            .vector_hits("emb", &q, 3, VectorSearchOptions::new(), None)
            .expect("post-drain vector search");
        assert!(
            !hits2.is_empty(),
            "post-drain search must hit the hidden cells"
        );

        let user_uris: HashSet<_> = st
            .reader()
            .expect("reader")
            .manifest()
            .superfiles
            .iter()
            .map(|entry| entry.uri)
            .collect();
        let in_process_drained = hidden
            .reader()
            .expect("reader")
            .manifest()
            .get_drained_ranges();
        assert!(
            st.reader()
                .expect("reader")
                .manifest()
                .superfiles
                .iter()
                .all(|entry| in_process_drained.contains(entry.birth_version)),
            "drain must cover every in-process user birth version"
        );

        // A fresh consumer must recover the same drained watermark. Otherwise
        // the tiered query misclassifies fully-drained user files as deltas and
        // reads both user and hidden vector data.
        drop(hidden);
        drop(st);
        let reopened = Supertable::open(make_options()).expect("reopen after drain");
        let reopened_hidden = reopened
            .reader()
            .expect("reader")
            .vector_index_table()
            .expect("hidden index after drained reopen")
            .clone();
        let reopened_drained = reopened_hidden
            .reader()
            .expect("reader")
            .manifest()
            .get_drained_ranges();
        assert!(
            reopened
                .reader()
                .expect("reader")
                .manifest()
                .superfiles
                .iter()
                .all(|entry| reopened_drained.contains(entry.birth_version)),
            "cold reopen must retain every drained user birth version"
        );
        let cold_hits = reopened
            .reader()
            .expect("reader")
            .vector_hits("emb", &q, 3, VectorSearchOptions::new(), None)
            .expect("cold post-drain vector search");
        assert!(
            cold_hits
                .iter()
                .all(|hit| !user_uris.contains(&hit.superfile)),
            "cold post-drain search must not read user superfiles"
        );

        reopened.append(&batch).expect("append fixed delta");
        reopened
            .drain_vectors_to_cells_sync()
            .expect("drain fixed delta");
        let hidden = reopened
            .reader()
            .expect("reader")
            .vector_index_table()
            .expect("hidden after second drain")
            .clone();
        let before_compaction = rerank_payloads_by_stable_id(&hidden);
        reopened
            .optimize(&OptimizeOptions::default())
            .expect("compact fixed hidden index");
        let after_compaction = rerank_payloads_by_stable_id(&hidden);
        assert_eq!(
            after_compaction, before_compaction,
            "fixed residual payloads must survive compaction"
        );
    }

    /// The per-table cell-count overrides win over the YAML config; the
    /// `.max(1)` floor still applies. No assertion on the config-backed
    /// default value itself — the test environment's YAML may override it.
    #[test]
    fn vector_cell_count_options_override_config() {
        let schema = Arc::new(Schema::new(vec![Field::new(
            "text",
            DataType::LargeUtf8,
            false,
        )]));
        let base = SupertableOptions::new(schema, vec![], vec![]).expect("options");
        let overridden = base.with_vector_cell_counts(7, 9);
        assert_eq!(user_vector_cell_count(&overridden), 7);
        assert_eq!(hidden_vector_cell_count(&overridden), 9);
        let floored = overridden.with_vector_cell_counts(0, 0);
        assert_eq!(user_vector_cell_count(&floored), 1);
        assert_eq!(hidden_vector_cell_count(&floored), 1);
    }

    /// Read-only consumer memory mode (`summary_centroids_from_superfiles`):
    /// after a drain, a consumer reopened with the mode on must (a) hold
    /// the hidden summaries without resident fp32 centroids and (b) return
    /// exactly the hits of a mode-off consumer — the deferred admit rescore
    /// reads centroid regions from the superfiles through the reader cache.
    #[test]
    fn stripped_summary_consumer_matches_resident_hits() {
        use std::sync::Arc;

        use arrow_array::{Array, FixedSizeListArray, Float32Array, LargeStringArray};
        use arrow_schema::{DataType, Field, Schema};

        use crate::{
            superfile::{
                builder::{FtsConfig, VectorConfig},
                reader::VectorSearchOptions,
                vector::{distance::Metric, rerank_codec::RerankCodec},
            },
            supertable::query::SuperfileHit,
        };

        // Rows across the planted one-hot directions (three per direction
        // at dim=16), so each cosine cluster has a few members.
        const N_DOCS: usize = 48;
        // Top-k compared across the two consumer modes.
        const TOP_K: usize = 5;
        let dim = 16usize;
        let item_field = Arc::new(Field::new("item", DataType::Float32, true));
        let schema = Arc::new(Schema::new(vec![
            Field::new("title", DataType::LargeUtf8, false),
            Field::new(
                "emb",
                DataType::FixedSizeList(item_field.clone(), dim as i32),
                false,
            ),
        ]));
        let pool = Arc::new(
            rayon::ThreadPoolBuilder::new()
                .num_threads(1)
                .build()
                .expect("pool"),
        );
        let dir = TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let make_options = |from_superfiles: bool| {
            SupertableOptions::new(
                schema.clone(),
                vec![FtsConfig::new("title")],
                vec![VectorConfig {
                    column: "emb".into(),
                    dim,
                    rot_seed: 7,
                    metric: Metric::Cosine,
                    rerank_codec: RerankCodec::Sq8FixedResidual,
                    provided_centroids: None,
                }],
            )
            .expect("valid options")
            .with_storage(Arc::clone(&storage))
            .with_writer_pool(Arc::clone(&pool))
            .with_summary_centroids_from_superfiles(from_superfiles)
        };

        // One-hot planted directions (i % dim) — separable cosine clusters.
        let st = Supertable::create(make_options(false)).expect("create");
        let titles =
            LargeStringArray::from((0..N_DOCS).map(|i| format!("doc {i}")).collect::<Vec<_>>());
        let mut flat = Vec::with_capacity(N_DOCS * dim);
        for i in 0..N_DOCS {
            for d in 0..dim {
                flat.push(if d == i % dim { 1.0f32 } else { 0.0 });
            }
        }
        let fsl = FixedSizeListArray::new(
            item_field.clone(),
            dim as i32,
            Arc::new(Float32Array::from(flat)),
            None,
        );
        let batch = arrow_array::RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(titles) as Arc<dyn Array>,
                Arc::new(fsl) as Arc<dyn Array>,
            ],
        )
        .expect("batch");
        let mut w = st.writer().expect("writer");
        w.append(&batch).expect("append");
        w.commit().expect("commit");
        drop(w);

        let mut q = vec![0.0f32; dim];
        q[0] = 1.0;
        q[1] = 0.05;
        let ids = |hits: &[SuperfileHit]| {
            hits.iter()
                .map(|h| (h.superfile, h.local_doc_id, h.stable_id))
                .collect::<Vec<_>>()
        };

        // Pre-drain: the user wave serves the query, and a mode-on consumer
        // hydrates the user manifest from routing parts (no fp32 download) —
        // the deferred rescore reads user superfile centroid regions.
        let pre_baseline = Supertable::open(make_options(false)).expect("pre-drain mode-off");
        let pre_base_hits = pre_baseline
            .reader()
            .expect("reader")
            .vector_hits("emb", &q, TOP_K, VectorSearchOptions::new(), None)
            .expect("pre-drain baseline hits");
        assert!(!pre_base_hits.is_empty(), "pre-drain baseline returns hits");
        drop(pre_baseline);
        let pre_stripped = Supertable::open(make_options(true)).expect("pre-drain mode-on");
        let pre_stripped_reader = pre_stripped.reader().expect("reader");
        let user_manifest = pre_stripped_reader.manifest();
        let user_part_entries = user_manifest.get_all_list_entries();
        assert!(
            !user_part_entries.is_empty(),
            "pre-drain user manifest must carry parts (routing hydration under test)"
        );
        assert!(
            user_part_entries
                .iter()
                .all(|entry| entry.routing.is_some()),
            "commits must stamp a routing sibling on every user part"
        );
        // Routing-part decode must have dropped the user fp32 — otherwise
        // the parity check below never exercises the full-part rescore.
        let saw_stripped_user_cell = user_manifest.superfiles.iter().any(|entry| {
            entry.vector_summary.values().any(|vs| {
                vs.cells
                    .iter()
                    .any(|cell| cell.clusters.n_cent > 0 && !cell.clusters.vectors_resident())
            })
        });
        assert!(
            saw_stripped_user_cell,
            "mode-on consumer must hydrate stripped user summaries from routing parts"
        );
        let pre_stripped_hits = pre_stripped
            .reader()
            .expect("reader")
            .vector_hits("emb", &q, TOP_K, VectorSearchOptions::new(), None)
            .expect("pre-drain stripped hits");
        assert_eq!(
            ids(&pre_stripped_hits),
            ids(&pre_base_hits),
            "pre-drain: routing-part hydration must reproduce resident hits"
        );
        drop(pre_stripped);

        st.drain_vectors_to_cells_sync().expect("drain to cells");
        drop(st);

        let baseline = Supertable::open(make_options(false)).expect("reopen mode-off");
        let base_hits = baseline
            .reader()
            .expect("reader")
            .vector_hits("emb", &q, TOP_K, VectorSearchOptions::new(), None)
            .expect("baseline hits");
        assert!(!base_hits.is_empty(), "baseline must return hits");
        drop(baseline);

        let stripped = Supertable::open(make_options(true)).expect("reopen mode-on");
        let hidden = stripped
            .reader()
            .expect("reader")
            .vector_index_table()
            .expect("hidden index")
            .clone();
        let hidden_reader = hidden.reader().expect("reader");
        let hidden_manifest = hidden_reader.manifest();
        assert!(
            hidden_manifest.slow_vector_state_blob().is_some(),
            "drain must publish the slow-state ref (routing-shaped blob)"
        );
        assert!(
            hidden_manifest.slow_vector_state_centroids_blob().is_some(),
            "drain must publish the centroid-section ref — exact rescores read it"
        );
        let mut saw_stripped_summary = false;
        for entry in hidden_manifest.superfiles.iter() {
            for vs in entry.vector_summary.values() {
                for cell in &vs.cells {
                    if cell.clusters.n_cent > 0 {
                        assert!(
                            !cell.clusters.vectors_resident(),
                            "hidden summary fp32 must be dropped in mode-on consumers"
                        );
                        saw_stripped_summary = true;
                    }
                }
            }
        }
        assert!(
            saw_stripped_summary,
            "drained hidden manifest must carry cell summaries"
        );

        let stripped_hits = stripped
            .reader()
            .expect("reader")
            .vector_hits("emb", &q, TOP_K, VectorSearchOptions::new(), None)
            .expect("stripped-mode hits");
        assert_eq!(
            ids(&stripped_hits),
            ids(&base_hits),
            "deferred rescore must reproduce the resident-mode hit set"
        );
        for (a, b) in stripped_hits.iter().zip(&base_hits) {
            assert!(
                (a.score - b.score).abs() <= 1e-5 * (1.0 + b.score.abs()),
                "scores must agree: {} vs {}",
                a.score,
                b.score
            );
        }
    }

    /// Plan contract: splice-mode drain is a separate identity path. Routing
    /// keeps each local cluster verbatim (no re-kmeans); fixed residual
    /// payloads must match the user-side bytes by stable `_id`.
    #[test]
    fn splice_drain_preserves_fixed_residual_payloads() {
        use std::sync::Arc;

        use arrow_array::{Array, FixedSizeListArray, Float32Array, LargeStringArray};
        use arrow_schema::{DataType, Field, Schema};

        use crate::{
            config::DrainConsolidate,
            superfile::{
                builder::{FtsConfig, VectorConfig},
                vector::{distance::Metric, rerank_codec::RerankCodec},
            },
        };

        let dim = 16usize;
        let item_field = Arc::new(Field::new("item", DataType::Float32, true));
        let schema = Arc::new(Schema::new(vec![
            Field::new("title", DataType::LargeUtf8, false),
            Field::new(
                "emb",
                DataType::FixedSizeList(item_field.clone(), dim as i32),
                false,
            ),
        ]));
        let pool = Arc::new(
            rayon::ThreadPoolBuilder::new()
                .num_threads(1)
                .build()
                .expect("pool"),
        );
        let dir = TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let options = SupertableOptions::new(
            schema.clone(),
            vec![FtsConfig::new("title")],
            vec![VectorConfig {
                column: "emb".into(),
                dim,
                rot_seed: 7,
                metric: Metric::Cosine,
                rerank_codec: RerankCodec::Sq8FixedResidual,
                provided_centroids: None,
            }],
        )
        .expect("valid options")
        .with_storage(storage)
        .with_writer_pool(pool)
        .with_drain_consolidate(DrainConsolidate::Splice)
        .with_drain_batch_superfiles(-1);

        let st = Supertable::create(options).expect("create");
        let titles = LargeStringArray::from(vec!["a", "b", "c", "d"]);
        // Distinct axis-aligned vectors so local clusters are non-trivial.
        let mut flat_vals = vec![0.0f32; 4 * dim];
        for (row, axis) in [0usize, 1, 2, 3].into_iter().enumerate() {
            flat_vals[row * dim + axis] = 1.0;
        }
        let flat = Float32Array::from(flat_vals);
        let fsl = FixedSizeListArray::new(item_field, dim as i32, Arc::new(flat), None);
        let batch = arrow_array::RecordBatch::try_new(
            schema,
            vec![
                Arc::new(titles) as Arc<dyn Array>,
                Arc::new(fsl) as Arc<dyn Array>,
            ],
        )
        .expect("batch");
        let mut w = st.writer().expect("writer");
        w.append(&batch).expect("append");
        w.commit().expect("commit");
        drop(w);

        let user_payloads = rerank_payloads_by_stable_id(&st);
        assert!(!user_payloads.is_empty(), "user rows must have payloads");
        st.drain_vectors_to_cells_sync().expect("splice drain");
        let hidden = st
            .reader()
            .expect("reader")
            .vector_index_table()
            .expect("hidden index")
            .clone();
        assert!(
            hidden.reader().expect("reader").n_superfiles() > 0,
            "splice drain must populate hidden cells"
        );
        let hidden_payloads = rerank_payloads_by_stable_id(&hidden);
        assert_eq!(
            hidden_payloads, user_payloads,
            "fixed residual payloads must survive splice drain byte-for-byte"
        );
    }

    /// A Kmeans-consolidate drain re-clusters the user rows through
    /// `materialized_ivf_rows_in_doc_order`; every doc's stable id must survive
    /// into the hidden index. Payloads may be re-quantized under the new
    /// centroids, so compare the id set rather than bytes.
    #[test]
    fn kmeans_drain_preserves_all_stable_ids() {
        use std::sync::Arc;

        use arrow_array::{Array, FixedSizeListArray, Float32Array, LargeStringArray};
        use arrow_schema::{DataType, Field, Schema};

        use crate::{
            config::DrainConsolidate,
            superfile::{
                builder::{FtsConfig, VectorConfig},
                vector::{distance::Metric, rerank_codec::RerankCodec},
            },
        };

        let dim = 16usize;
        let item_field = Arc::new(Field::new("item", DataType::Float32, true));
        let schema = Arc::new(Schema::new(vec![
            Field::new("title", DataType::LargeUtf8, false),
            Field::new(
                "emb",
                DataType::FixedSizeList(item_field.clone(), dim as i32),
                false,
            ),
        ]));
        let pool = Arc::new(
            rayon::ThreadPoolBuilder::new()
                .num_threads(1)
                .build()
                .expect("pool"),
        );
        let dir = TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let options = SupertableOptions::new(
            schema.clone(),
            vec![FtsConfig::new("title")],
            vec![VectorConfig {
                column: "emb".into(),
                dim,
                rot_seed: 7,
                metric: Metric::Cosine,
                rerank_codec: RerankCodec::Sq8Residual,
                provided_centroids: None,
            }],
        )
        .expect("valid options")
        .with_storage(storage)
        .with_writer_pool(pool)
        .with_drain_consolidate(DrainConsolidate::Kmeans)
        .with_drain_batch_superfiles(-1);

        let st = Supertable::create(options).expect("create");
        let titles = LargeStringArray::from(vec!["a", "b", "c", "d"]);
        let mut flat_vals = vec![0.0f32; 4 * dim];
        for (row, axis) in [0usize, 1, 2, 3].into_iter().enumerate() {
            flat_vals[row * dim + axis] = 1.0;
        }
        let flat = Float32Array::from(flat_vals);
        let fsl = FixedSizeListArray::new(item_field, dim as i32, Arc::new(flat), None);
        let batch = arrow_array::RecordBatch::try_new(
            schema,
            vec![
                Arc::new(titles) as Arc<dyn Array>,
                Arc::new(fsl) as Arc<dyn Array>,
            ],
        )
        .expect("batch");
        let mut w = st.writer().expect("writer");
        w.append(&batch).expect("append");
        w.commit().expect("commit");
        drop(w);

        let user_payloads = rerank_payloads_by_stable_id(&st);
        assert_eq!(user_payloads.len(), 4, "four user rows before drain");
        st.drain_vectors_to_cells_sync().expect("kmeans drain");

        let hidden = st
            .reader()
            .expect("reader")
            .vector_index_table()
            .expect("hidden index")
            .clone();
        assert!(
            hidden.reader().expect("reader").n_superfiles() > 0,
            "kmeans drain must populate hidden cells"
        );
        let hidden_payloads = rerank_payloads_by_stable_id(&hidden);
        let mut user_ids: Vec<i128> = user_payloads.keys().copied().collect();
        let mut hidden_ids: Vec<i128> = hidden_payloads.keys().copied().collect();
        user_ids.sort_unstable();
        hidden_ids.sort_unstable();
        assert_eq!(
            hidden_ids, user_ids,
            "kmeans drain preserves every doc's stable id"
        );
    }

    /// The default k-means drain over an Sq8Residual index materializes user
    /// rows in doc order (the `materialized_ivf_rows_in_doc_order` path, which
    /// only runs for a residual codec) and populates the hidden cell index.
    #[test]
    fn kmeans_drain_over_residual_index_materializes_and_populates_cells() {
        use std::sync::Arc;

        use arrow_array::{Array, FixedSizeListArray, Float32Array, LargeStringArray};
        use arrow_schema::{DataType, Field, Schema};

        use crate::superfile::{
            builder::{FtsConfig, VectorConfig},
            vector::{distance::Metric, rerank_codec::RerankCodec},
        };

        let dim = 16usize;
        let item_field = Arc::new(Field::new("item", DataType::Float32, true));
        let schema = Arc::new(Schema::new(vec![
            Field::new("title", DataType::LargeUtf8, false),
            Field::new(
                "emb",
                DataType::FixedSizeList(item_field.clone(), dim as i32),
                false,
            ),
        ]));
        let pool = Arc::new(
            rayon::ThreadPoolBuilder::new()
                .num_threads(1)
                .build()
                .expect("pool"),
        );
        let dir = TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        // Sq8Residual (not Fixed) + default consolidate (k-means) is the combo
        // that routes the drain through materialized_ivf_rows_in_doc_order.
        let options = SupertableOptions::new(
            schema.clone(),
            vec![FtsConfig::new("title")],
            vec![VectorConfig {
                column: "emb".into(),
                dim,
                rot_seed: 7,
                metric: Metric::Cosine,
                rerank_codec: RerankCodec::Sq8Residual,
                provided_centroids: None,
            }],
        )
        .expect("valid options")
        .with_storage(Arc::clone(&storage))
        .with_writer_pool(pool);

        let st = Supertable::create(options).expect("create");
        let titles = LargeStringArray::from(vec!["a", "b", "c", "d"]);
        let mut flat = vec![0.0f32; 4 * dim];
        for row in 0..4 {
            flat[row * dim + row] = 1.0;
        }
        let fsl = FixedSizeListArray::new(
            item_field,
            dim as i32,
            Arc::new(Float32Array::from(flat)),
            None,
        );
        let batch = arrow_array::RecordBatch::try_new(
            schema,
            vec![
                Arc::new(titles) as Arc<dyn Array>,
                Arc::new(fsl) as Arc<dyn Array>,
            ],
        )
        .expect("batch");
        let mut w = st.writer().expect("writer");
        w.append(&batch).expect("append");
        w.commit().expect("commit");
        drop(w);

        st.drain_vectors_to_cells_sync()
            .expect("k-means residual drain");

        // The residual-materialized rows landed in the hidden cell index.
        let (total, max_per_cell) = st
            .hidden_vector_superfile_stats()
            .expect("hidden stats after drain");
        assert!(total > 0, "k-means drain must populate hidden cells");
        assert!(
            max_per_cell > 0 && max_per_cell <= total,
            "max-per-cell {max_per_cell} in 1..={total}",
        );
    }

    /// A top-k vector query blended between two axis clusters must return all
    /// `k` results once the drain has split those axes into separate hidden
    /// cells. Under default routing (no caller nprobe) the coarse cell cutoff
    /// widened only by score-slack — probing the single nearest cell and
    /// returning `k/2`; it must instead probe enough cells to fill `k`.
    #[test]
    fn blended_vector_search_fills_topk_across_hidden_cells() {
        use std::sync::Arc;

        use arrow_array::{Array, FixedSizeListArray, Float32Array, LargeStringArray};
        use arrow_schema::{DataType, Field, Schema};

        use crate::superfile::{
            builder::{FtsConfig, VectorConfig},
            reader::VectorSearchOptions,
            vector::{distance::Metric, rerank_codec::RerankCodec},
        };

        const DIM: usize = 16;
        const AXES: usize = 5;
        const ROWS: usize = 60; // AXES clusters, ROWS / AXES = 12 rows each

        let item_field = Arc::new(Field::new("item", DataType::Float32, true));
        let schema = Arc::new(Schema::new(vec![
            Field::new("title", DataType::LargeUtf8, false),
            Field::new(
                "emb",
                DataType::FixedSizeList(item_field.clone(), DIM as i32),
                false,
            ),
        ]));
        let pool = Arc::new(
            rayon::ThreadPoolBuilder::new()
                .num_threads(1)
                .build()
                .expect("pool"),
        );
        let dir = TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let options = SupertableOptions::new(
            schema.clone(),
            vec![FtsConfig::new("title")],
            vec![VectorConfig {
                column: "emb".into(),
                dim: DIM,
                rot_seed: 7,
                metric: Metric::Cosine,
                rerank_codec: RerankCodec::Sq8FixedResidual,
                provided_centroids: None,
            }],
        )
        .expect("valid options")
        .with_storage(Arc::clone(&storage))
        .with_writer_pool(pool);

        // Row i is a one-hot vector on axis `i % AXES`, so the drain lands each
        // axis in its own hidden cell.
        let titles = LargeStringArray::from((0..ROWS).map(|i| format!("r{i}")).collect::<Vec<_>>());
        let mut flat = vec![0.0f32; ROWS * DIM];
        for i in 0..ROWS {
            flat[i * DIM + (i % AXES)] = 1.0;
        }
        let fsl = FixedSizeListArray::new(
            item_field,
            DIM as i32,
            Arc::new(Float32Array::from(flat)),
            None,
        );
        let batch = arrow_array::RecordBatch::try_new(
            schema,
            vec![
                Arc::new(titles) as Arc<dyn Array>,
                Arc::new(fsl) as Arc<dyn Array>,
            ],
        )
        .expect("batch");

        let st = Supertable::create(options).expect("create");
        let mut w = st.writer().expect("writer");
        w.append(&batch).expect("append");
        w.commit().expect("commit");
        drop(w);
        st.drain_vectors_to_cells_sync().expect("drain to cells");

        // Query blended between axis 0 (weight 1.0) and axis 1 (weight 0.5): the
        // top `k` spans both axes' rows, which the drain split across two cells.
        let k = 2 * (ROWS / AXES); // 24
        let mut q = vec![0.0f32; DIM];
        q[0] = 1.0;
        q[1] = 0.5;
        let hits = st
            .reader()
            .expect("reader")
            .vector_hits("emb", &q, k, VectorSearchOptions::new(), None)
            .expect("vector search");
        assert_eq!(
            hits.len(),
            k,
            "blended top-k must span both hidden cells, got {}",
            hits.len()
        );
    }

    /// After a splice drain into the hidden vector index, the reader's derived-
    /// state accessors report a live hidden index: a storage prefix is stamped,
    /// the hidden-superfile stats are non-empty, the user superfiles carry real
    /// index bytes, and the disk cache warms without timing out.
    #[test]
    fn drained_reader_reports_hidden_index_and_warms() {
        use std::{sync::Arc, time::Duration};

        use arrow_array::{Array, FixedSizeListArray, Float32Array, LargeStringArray};
        use arrow_schema::{DataType, Field, Schema};

        use crate::{
            config::DrainConsolidate,
            superfile::{
                builder::{FtsConfig, VectorConfig},
                vector::{distance::Metric, rerank_codec::RerankCodec},
            },
            test_helpers::default_disk_cache,
        };

        let dim = 16usize;
        let item_field = Arc::new(Field::new("item", DataType::Float32, true));
        let schema = Arc::new(Schema::new(vec![
            Field::new("title", DataType::LargeUtf8, false),
            Field::new(
                "emb",
                DataType::FixedSizeList(item_field.clone(), dim as i32),
                false,
            ),
        ]));
        let pool = Arc::new(
            rayon::ThreadPoolBuilder::new()
                .num_threads(1)
                .build()
                .expect("pool"),
        );
        let storage_dir = TempDir::new().expect("storage tempdir");
        let cache_dir = TempDir::new().expect("cache tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(storage_dir.path()).expect("provider"));
        let disk_cache = default_disk_cache(Arc::clone(&storage), cache_dir.path());

        let options = SupertableOptions::new(
            schema.clone(),
            vec![FtsConfig::new("title")],
            vec![VectorConfig {
                column: "emb".into(),
                dim,
                rot_seed: 7,
                metric: Metric::Cosine,
                rerank_codec: RerankCodec::Sq8FixedResidual,
                provided_centroids: None,
            }],
        )
        .expect("valid options")
        .with_storage(Arc::clone(&storage))
        .with_writer_pool(pool)
        .with_disk_cache(Arc::clone(&disk_cache))
        .with_drain_consolidate(DrainConsolidate::Splice)
        .with_drain_batch_superfiles(-1);

        let st = Supertable::create(options).expect("create");
        let titles = LargeStringArray::from(vec!["a", "b", "c", "d"]);
        let mut flat_vals = vec![0.0f32; 4 * dim];
        for (row, axis) in [0usize, 1, 2, 3].into_iter().enumerate() {
            flat_vals[row * dim + axis] = 1.0;
        }
        let flat = Float32Array::from(flat_vals);
        let fsl = FixedSizeListArray::new(item_field, dim as i32, Arc::new(flat), None);
        let batch = arrow_array::RecordBatch::try_new(
            schema,
            vec![
                Arc::new(titles) as Arc<dyn Array>,
                Arc::new(fsl) as Arc<dyn Array>,
            ],
        )
        .expect("batch");
        let mut w = st.writer().expect("writer");
        w.append(&batch).expect("append");
        w.commit().expect("commit");
        drop(w);

        st.drain_vectors_to_cells_sync().expect("splice drain");

        // A hidden index now exists → a storage prefix is stamped on the
        // user manifest.
        let prefix = st
            .vector_index_storage_prefix()
            .expect("hidden vector index prefix present after drain");
        assert!(!prefix.is_empty(), "storage prefix must be non-empty");

        // The hidden table carries at least one cell superfile, and the
        // busiest cell holds at least one.
        let (total, max_per_cell) = st
            .hidden_vector_superfile_stats()
            .expect("hidden vector stats present after drain");
        assert!(
            total > 0,
            "drain must populate hidden superfiles, got {total}"
        );
        assert!(
            max_per_cell > 0 && max_per_cell <= total,
            "max-per-cell {max_per_cell} must be in 1..={total}"
        );

        // The user superfiles load and report real per-superfile index bytes.
        let (n_superfiles, index_bytes) = st
            .reader()
            .expect("reader")
            .load_superfile_storage_stats()
            .expect("load superfile storage stats");
        assert!(n_superfiles > 0, "user table has committed superfiles");
        assert!(
            index_bytes > 0,
            "committed vector superfiles carry index bytes"
        );

        // The disk cache warms within the timeout.
        st.wait_until_warm(Duration::from_secs(5))
            .expect("disk cache warms without timing out");
    }

    /// Opening a table whose on-storage footprint (user superfiles plus the
    /// hidden vector index) is over its cache's budget leaves the budget as
    /// set.
    #[test]
    fn open_leaves_a_cache_budget_below_the_footprint_as_set() {
        use arrow_array::{Array, FixedSizeListArray, Float32Array};

        use crate::{
            superfile::{
                builder::VectorConfig,
                vector::{distance::Metric, rerank_codec::RerankCodec},
            },
            supertable::reader_cache::{DiskCacheConfig, DiskCacheStore},
        };

        /// Smaller than any committed superfile.
        const TINY_BUDGET_BYTES: u64 = 4;

        let dim = 16usize;
        let n_rows = 64usize;
        let item_field = Arc::new(Field::new("item", DataType::Float32, true));
        let vec_schema = Arc::new(Schema::new(vec![Field::new(
            "emb",
            DataType::FixedSizeList(item_field.clone(), dim as i32),
            false,
        )]));
        let storage_dir = TempDir::new().expect("storage tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(storage_dir.path()).expect("provider"));
        let make_options = || {
            SupertableOptions::new(
                vec_schema.clone(),
                vec![],
                vec![VectorConfig {
                    column: "emb".into(),
                    dim,
                    rot_seed: 7,
                    metric: Metric::Cosine,
                    rerank_codec: RerankCodec::Sq8Residual,
                    provided_centroids: None,
                }],
            )
            .expect("valid options")
            .with_storage(Arc::clone(&storage))
        };

        // Producer: commit vectors and drain them into the hidden index so
        // the on-storage footprint spans both tables.
        {
            let producer = Supertable::create(make_options()).expect("create");
            let mut flat = Vec::<f32>::with_capacity(n_rows * dim);
            for i in 0..n_rows {
                for d in 0..dim {
                    flat.push(if d == i % dim { 1.0 } else { 0.0 });
                }
            }
            let fsl = FixedSizeListArray::new(
                item_field,
                dim as i32,
                Arc::new(Float32Array::from(flat)),
                None,
            );
            let batch = arrow_array::RecordBatch::try_new(
                vec_schema.clone(),
                vec![Arc::new(fsl) as Arc<dyn Array>],
            )
            .expect("batch");
            let mut w = producer.writer().expect("writer");
            w.append(&batch).expect("append");
            w.commit().expect("commit");
            producer.drain_vectors_to_cells_sync().expect("drain");
        }

        let cache_dir = TempDir::new().expect("cache tempdir");
        let cache = DiskCacheStore::new_unpinned(
            Arc::clone(&storage),
            DiskCacheConfig {
                cache_root: cache_dir.path().to_path_buf(),
                disk_budget_bytes: TINY_BUDGET_BYTES,
                mmap_cold_threshold_secs: 0,
                mmap_sweep_interval_secs: 0,
                ..Default::default()
            },
        )
        .expect("cache");
        let st = Supertable::open(make_options().with_disk_cache(Arc::clone(&cache)))
            .expect("open with a cache");
        assert!(
            st.on_storage_footprint_bytes() > TINY_BUDGET_BYTES,
            "the committed and drained table is larger than the budget"
        );
        assert_eq!(
            cache.disk_budget_bytes(),
            TINY_BUDGET_BYTES,
            "a budget below the footprint is warned about, never changed"
        );
        drop(st);
    }

    /// A query opens toward a whole local copy only when the cache can hold
    /// the table; a cache smaller than its table reads by ranges and keeps
    /// the blocks it touched, rather than filling the files that fit.
    #[test]
    fn a_cache_smaller_than_the_table_opens_by_ranges() {
        use crate::supertable::reader_cache::{DiskCacheConfig, DiskCacheStore};

        let storage_dir = TempDir::new().expect("storage tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(storage_dir.path()).expect("provider"));
        {
            let st = Supertable::create(opts().with_storage(Arc::clone(&storage))).expect("create");
            let mut w = st.writer().expect("writer");
            w.append(&title_batch(&["alpha beta", "gamma delta"]))
                .expect("append");
            w.commit().expect("commit");
        }
        let cache_for = |budget: u64| {
            let dir = TempDir::new().expect("cache tempdir");
            let cache = DiskCacheStore::new_unpinned(
                Arc::clone(&storage),
                DiskCacheConfig {
                    cache_root: dir.path().to_path_buf(),
                    disk_budget_bytes: budget,
                    mmap_cold_threshold_secs: 0,
                    mmap_sweep_interval_secs: 0,
                    ..Default::default()
                },
            )
            .expect("cache");
            (dir, cache)
        };

        let (_small_dir, small) = cache_for(1);
        let st = Supertable::open(
            opts()
                .with_storage(Arc::clone(&storage))
                .with_disk_cache(small),
        )
        .expect("open");
        let table_bytes = st.on_storage_footprint_bytes();
        assert!(table_bytes > 1, "a committed table has a footprint");
        assert!(
            matches!(
                st.reader().expect("reader").open_intent(),
                ReadIntent::Stream
            ),
            "a one-byte cache cannot hold the table"
        );

        let (_large_dir, large) = cache_for(table_bytes * 4);
        let st = Supertable::open(
            opts()
                .with_storage(Arc::clone(&storage))
                .with_disk_cache(large),
        )
        .expect("open");
        assert!(
            matches!(st.reader().expect("reader").open_intent(), ReadIntent::Warm),
            "a cache four times the table holds it"
        );

        let st = Supertable::open(opts().with_storage(storage)).expect("open");
        assert!(
            matches!(st.reader().expect("reader").open_intent(), ReadIntent::Warm),
            "without a cache there is nothing to hold"
        );
    }

    /// Cold reopen with lazy manifest parts must not under-report the
    /// billing footprint. `on_storage_footprint_bytes` reads only the
    /// resident flat view (safe for raise-only cache reconcile);
    /// `storage_bytes` forces every part to load first so meters see the
    /// full user + hidden index footprint.
    #[test]
    fn storage_bytes_loads_lazy_parts_on_cold_reopen() {
        use arrow_array::{Array, FixedSizeListArray, Float32Array};

        use crate::superfile::{
            builder::VectorConfig,
            vector::{distance::Metric, rerank_codec::RerankCodec},
        };

        let dim = 16usize;
        let n_rows = 32usize;
        let item_field = Arc::new(Field::new("item", DataType::Float32, true));
        let vec_schema = Arc::new(Schema::new(vec![Field::new(
            "emb",
            DataType::FixedSizeList(item_field.clone(), dim as i32),
            false,
        )]));
        let storage_dir = TempDir::new().expect("storage tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(storage_dir.path()).expect("provider"));
        // Threshold 0 ⇒ open never eager-loads parts; threshold 1 byte ⇒
        // every commit spills into a real manifest part (not an inline flat
        // view). Together they reproduce the cold undercount that billing
        // must not see.
        let make_options = || {
            SupertableOptions::new(
                vec_schema.clone(),
                vec![],
                vec![VectorConfig {
                    column: "emb".into(),
                    dim,
                    rot_seed: 7,
                    metric: Metric::Cosine,
                    rerank_codec: RerankCodec::Sq8Residual,
                    provided_centroids: None,
                }],
            )
            .expect("valid options")
            .with_storage(Arc::clone(&storage))
            .with_eager_load_threshold(0)
            .with_part_size_threshold_bytes(1)
        };

        let warm_bytes = {
            let producer = Supertable::create(make_options()).expect("create");
            let mut flat = Vec::<f32>::with_capacity(n_rows * dim);
            for i in 0..n_rows {
                for d in 0..dim {
                    flat.push(if d == i % dim { 1.0 } else { 0.0 });
                }
            }
            let fsl = FixedSizeListArray::new(
                item_field,
                dim as i32,
                Arc::new(Float32Array::from(flat)),
                None,
            );
            let batch = arrow_array::RecordBatch::try_new(
                vec_schema.clone(),
                vec![Arc::new(fsl) as Arc<dyn Array>],
            )
            .expect("batch");
            let mut w = producer.writer().expect("writer");
            w.append(&batch).expect("append");
            w.commit().expect("commit");
            producer.drain_vectors_to_cells_sync().expect("drain");
            assert!(
                producer
                    .reader()
                    .expect("reader")
                    .vector_index_table()
                    .is_some(),
                "drain must leave a hidden vector-index table"
            );
            producer.storage_bytes().expect("warm storage_bytes")
        };
        assert!(warm_bytes > 0, "committed + drained table has a footprint");

        let cold = Supertable::open(make_options()).expect("cold reopen");
        let resident = cold.on_storage_footprint_bytes();
        let loaded = cold.storage_bytes().expect("cold storage_bytes");
        assert!(
            resident < loaded,
            "resident flat view undercounts lazy parts ({resident} vs loaded {loaded})"
        );
        assert_eq!(
            loaded, warm_bytes,
            "cold storage_bytes must match the warm footprint (user + hidden)"
        );
    }

    /// The hidden IVF superfiles must be made *resident* in the
    /// disk cache by a vector query, and a warm re-query must serve from
    /// that resident mmap without re-fetching from storage.
    ///
    /// Regression guard: the hidden-index read path used to `get_range`
    /// straight from object storage, bypassing the cache entirely — so the
    /// hidden superfiles were never resident and every (incl. warm) vector
    /// query paid an object-store round-trip. The fix routes the read
    /// through `reader_synchronous_with_storage`, cold-fetching through the
    /// hidden table's *prefixed* storage (the shared cache is keyed to the
    /// user storage and can't resolve the hidden prefix on its own).
    #[test]
    fn hidden_ivf_superfiles_become_resident_in_cache() {
        use std::{collections::HashSet, sync::Arc};

        use arrow_array::{Array, FixedSizeListArray, Float32Array, LargeStringArray};
        use arrow_schema::{DataType, Field, Schema};

        use crate::{
            superfile::{
                builder::{FtsConfig, VectorConfig},
                reader::VectorSearchOptions,
                vector::{distance::Metric, rerank_codec::RerankCodec},
            },
            supertable::reader_cache::{ColdFetchMode, DiskCacheConfig, DiskCacheStore, LruPolicy},
        };

        let dim = 16usize;
        // A few hundred vectors across several cells. Hidden IVF
        // superfiles are never inlined into the manifest open_blob, so the
        // query reads each probed cell's vec blob from storage through the
        // disk cache regardless of size.
        let n_rows = 512usize;
        let item_field = Arc::new(Field::new("item", DataType::Float32, true));
        let schema = Arc::new(Schema::new(vec![
            Field::new("title", DataType::LargeUtf8, false),
            Field::new(
                "emb",
                DataType::FixedSizeList(item_field.clone(), dim as i32),
                false,
            ),
        ]));
        let pool = Arc::new(
            rayon::ThreadPoolBuilder::new()
                .num_threads(1)
                .build()
                .expect("pool"),
        );

        let storage_dir = TempDir::new().expect("storage tempdir");
        let cache_dir = TempDir::new().expect("cache tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(storage_dir.path()).expect("provider"));

        let make_options = || {
            SupertableOptions::new(
                schema.clone(),
                vec![FtsConfig::new("title")],
                vec![VectorConfig {
                    column: "emb".into(),
                    dim,
                    rot_seed: 7,
                    metric: Metric::Cosine,
                    rerank_codec: RerankCodec::Sq8Residual,
                    provided_centroids: None,
                }],
            )
            .expect("valid options")
            .with_storage(Arc::clone(&storage))
        };

        // ---- Producer: create + commit, then drop. The producer's own
        // post-commit cache pre-population is irrelevant here — we test a
        // *fresh* consumer process (cold cache), as on a real deployment.
        {
            let producer =
                Supertable::create(make_options().with_writer_pool(pool)).expect("create");

            // Diverse vectors so the hidden IVF index has real content.
            let titles =
                LargeStringArray::from((0..n_rows).map(|i| format!("doc {i}")).collect::<Vec<_>>());
            let mut flat = Vec::<f32>::with_capacity(n_rows * dim);
            for i in 0..n_rows {
                for d in 0..dim {
                    flat.push(if d == i % dim { 1.0 } else { 0.0 });
                }
            }
            let fsl = FixedSizeListArray::new(
                item_field,
                dim as i32,
                Arc::new(Float32Array::from(flat)),
                None,
            );
            let batch = arrow_array::RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(titles) as Arc<dyn Array>,
                    Arc::new(fsl) as Arc<dyn Array>,
                ],
            )
            .expect("batch");
            let mut w = producer.writer().expect("writer");
            w.append(&batch).expect("append");
            w.commit().expect("commit");
            // Phase B: drain the user superfiles into the hidden cells (no
            // dual-write), so the consumer below has real cell superfiles to
            // make resident.
            producer
                .drain_vectors_to_cells_sync()
                .expect("drain user superfiles into hidden cells");
        }

        // ---- Consumer: open fresh with a brand-new empty disk cache,
        // keyed (as in production) to the *user* storage. The hidden index
        // lives behind a prefixed provider over the same storage and shares
        // this cache instance.
        let cfg = DiskCacheConfig {
            cache_root: cache_dir.path().to_path_buf(),
            disk_budget_bytes: 1 << 30,
            cold_fetch_mode: ColdFetchMode::HybridWithPrefetch,
            cold_fetch_streams: 4,
            cold_fetch_chunk_bytes: 1 << 20,
            mmap_cold_threshold_secs: 0,
            mmap_sweep_interval_secs: 0,
            eviction: Box::new(LruPolicy::new()),
            crc_verification: CrcVerification::Always,
            ..Default::default()
        };
        let pinned_fn: Arc<dyn Fn() -> HashSet<SuperfileUri> + Send + Sync> =
            Arc::new(HashSet::new);
        let cache = DiskCacheStore::new(Arc::clone(&storage), cfg, pinned_fn).expect("cache");

        let st =
            Supertable::open(make_options().with_disk_cache(Arc::clone(&cache))).expect("open");

        // Collect the hidden IVF superfile URIs.
        let reader = st.reader().expect("reader");
        let hidden = reader.vector_index_table().expect("hidden index");
        let hidden_uris: Vec<SuperfileUri> = hidden
            .reader()
            .expect("reader")
            .manifest()
            .superfiles
            .iter()
            .map(|e| e.uri)
            .collect();
        assert!(
            !hidden_uris.is_empty(),
            "hidden IVF index must have superfiles after commit"
        );

        // Cold: none of the hidden superfiles are resident yet.
        for uri in &hidden_uris {
            assert!(
                !cache.is_cached(uri),
                "hidden superfile {uri:?} unexpectedly resident before any query"
            );
        }

        // First vector query routes through the hidden IVF index.
        let mut q = vec![0.0f32; dim];
        q[0] = 1.0;
        let hits = st
            .reader()
            .expect("reader")
            .vector_hits("emb", &q, 5, VectorSearchOptions::new(), None)
            .expect("vector search");
        assert!(!hits.is_empty(), "search should find committed vectors");

        // Every probed hidden IVF superfile must now be resident
        // (mmap-backed), proving the read went through the disk cache via
        // the hidden prefixed storage — not a bare object-store get_range.
        let resident: Vec<&SuperfileUri> =
            hidden_uris.iter().filter(|u| cache.is_cached(u)).collect();
        assert!(
            !resident.is_empty(),
            "vector query must make at least one hidden IVF superfile \
             resident in the cache; none of {hidden_uris:?} are cached"
        );
        for uri in &resident {
            assert!(
                cache.is_cached(uri),
                "resident hidden IVF superfile {uri:?} must be in disk cache"
            );
        }

        // Warm re-query: the resident superfiles serve locally — no new
        // cold-fetch. This is the warm-latency regression guard.
        let cold_before = cache.stats().n_cold_fetches;
        let hits2 = st
            .reader()
            .expect("reader")
            .vector_hits("emb", &q, 5, VectorSearchOptions::new(), None)
            .expect("warm vector search");
        assert!(!hits2.is_empty());
        let cold_after = cache.stats().n_cold_fetches;
        assert_eq!(
            cold_before, cold_after,
            "warm vector query must hit the resident cache; cold-fetches grew \
             from {cold_before} to {cold_after}"
        );
    }

    /// Build a vector-only supertable, append `commits` batches of
    /// `rows_per_commit` unit vectors (draining into hidden cells after each
    /// commit when `drain_each`), then reopen a fresh consumer whose disk
    /// cache is in lazy-foreground mode — the exact reader state a query
    /// fan-out leaves behind, which compaction must still read eagerly.
    /// Returns the temp dirs (kept alive by the caller) and the consumer.
    fn vector_consumer_with_lazy_cache(
        dim: usize,
        rows_per_commit: usize,
        commits: usize,
        drain_each: bool,
    ) -> (TempDir, TempDir, Supertable) {
        use arrow_array::{Array, FixedSizeListArray, Float32Array};

        use crate::{
            superfile::{
                builder::VectorConfig,
                vector::{distance::Metric, rerank_codec::RerankCodec},
            },
            supertable::reader_cache::{ColdFetchMode, DiskCacheConfig, DiskCacheStore, LruPolicy},
        };

        let item_field = Arc::new(Field::new("item", DataType::Float32, true));
        let schema = Arc::new(Schema::new(vec![Field::new(
            "emb",
            DataType::FixedSizeList(item_field.clone(), dim as i32),
            false,
        )]));
        let pool = Arc::new(
            rayon::ThreadPoolBuilder::new()
                .num_threads(1)
                .build()
                .expect("pool"),
        );
        let storage_dir = TempDir::new().expect("storage tempdir");
        let cache_dir = TempDir::new().expect("cache tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(storage_dir.path()).expect("provider"));

        let make_options = || {
            SupertableOptions::new(
                schema.clone(),
                vec![],
                vec![VectorConfig {
                    column: "emb".into(),
                    dim,
                    rot_seed: 7,
                    metric: Metric::Cosine,
                    rerank_codec: RerankCodec::Sq8Residual,
                    provided_centroids: None,
                }],
            )
            .expect("valid options")
            .with_storage(Arc::clone(&storage))
            .with_writer_pool(Arc::clone(&pool))
        };

        {
            let producer = Supertable::create(make_options()).expect("create");
            for _ in 0..commits {
                let flat = vec![1.0f32; rows_per_commit * dim];
                let fsl = FixedSizeListArray::new(
                    item_field.clone(),
                    dim as i32,
                    Arc::new(Float32Array::from(flat)),
                    None,
                );
                let batch = arrow_array::RecordBatch::try_new(
                    schema.clone(),
                    vec![Arc::new(fsl) as Arc<dyn Array>],
                )
                .expect("batch");
                let mut w = producer.writer().expect("writer");
                w.append(&batch).expect("append");
                w.commit().expect("commit");
                if drain_each {
                    producer.drain_vectors_to_cells_sync().expect("drain");
                }
            }
        }

        let cfg = DiskCacheConfig {
            cache_root: cache_dir.path().to_path_buf(),
            disk_budget_bytes: 1 << 30,
            cold_fetch_mode: ColdFetchMode::LazyForegroundWithBackgroundFill,
            cold_fetch_streams: 4,
            cold_fetch_chunk_bytes: 1 << 20,
            mmap_cold_threshold_secs: 0,
            mmap_sweep_interval_secs: 0,
            eviction: Box::new(LruPolicy::new()),
            crc_verification: CrcVerification::Always,
            ..Default::default()
        };
        let pinned_fn: Arc<dyn Fn() -> std::collections::HashSet<SuperfileUri> + Send + Sync> =
            Arc::new(std::collections::HashSet::new);
        let cache = DiskCacheStore::new(Arc::clone(&storage), cfg, pinned_fn).expect("cache");
        let consumer =
            Supertable::open(make_options().with_disk_cache(Arc::clone(&cache))).expect("open");
        (storage_dir, cache_dir, consumer)
    }

    fn compaction_test_settings() -> crate::config::CompactionSettings {
        crate::config::CompactionSettings {
            target_superfile_size_mb: 1,
            min_fill_percent: 1,
            min_superfiles_for_merge: 2,
            max_merge_input_mb: 64,
            max_concurrent_jobs: Some(1),
            ..Default::default()
        }
    }

    /// Regression guard for optimize/compaction on the hidden vector index:
    /// after lazy hidden-index reads, hidden compaction must still open every
    /// input as an eager reader and merge without `RecordBatch` read failures.
    #[test]
    fn hidden_compaction_succeeds_after_lazy_hidden_reads() {
        use crate::superfile::reader::VectorSearchOptions;

        const DIM: usize = 16;
        let (_storage_dir, _cache_dir, consumer) =
            vector_consumer_with_lazy_cache(DIM, 5_000, 3, true);

        let hidden = consumer
            .reader()
            .expect("reader")
            .vector_index_table()
            .expect("hidden index")
            .clone();
        let mut per_cell: HashMap<Vec<u8>, usize> = HashMap::new();
        for entry in &hidden.reader().expect("reader").manifest().superfiles {
            *per_cell.entry(entry.partition_key.clone()).or_insert(0) += 1;
        }
        assert!(
            per_cell.values().copied().max().unwrap_or(0) >= 2,
            "expected >=2 hidden superfiles in at least one cell"
        );

        // Populate hidden readers through the lazy query path before compaction.
        let query = vec![1.0f32; DIM];
        let hits = consumer
            .reader()
            .expect("reader")
            .vector_hits("emb", &query, 10, VectorSearchOptions::new(), None)
            .expect("vector search");
        assert!(!hits.is_empty(), "hidden index should return vector hits");

        hidden
            .compact(&compaction_test_settings())
            .expect("hidden compaction should succeed after lazy reads");
    }

    /// Regression guard for user-table compaction after pre-drain lazy reads.
    /// The pre-drain vector query path opens user superfiles lazily through the
    /// disk cache; subsequent compaction must still read full record batches.
    #[test]
    fn user_compaction_succeeds_after_pre_drain_lazy_reads() {
        use crate::superfile::reader::VectorSearchOptions;

        const DIM: usize = 1024;
        let (_storage_dir, _cache_dir, consumer) =
            vector_consumer_with_lazy_cache(DIM, 512, 4, false);

        // Pre-drain query path: user superfiles are read lazily.
        let query = vec![1.0f32; DIM];
        let hits = consumer
            .reader()
            .expect("reader")
            .vector_hits("emb", &query, 10, VectorSearchOptions::new(), None)
            .expect("vector search");
        assert!(!hits.is_empty(), "pre-drain user search should return hits");

        consumer
            .compact(&compaction_test_settings())
            .expect("user compaction should succeed after lazy pre-drain reads");
    }

    /// SQL-shaped tables (multi-column FTS + Sq8 vector) must survive
    /// `optimize()` after lazy disk-cache reads — the same path the SQL
    /// supertable bench takes (pre-compact warm/cold → optimize).
    #[test]
    fn sql_shaped_optimize_after_lazy_reads() {
        use arrow_array::{
            Array, FixedSizeListArray, Float32Array, Int64Array, LargeStringArray, RecordBatch,
        };

        use crate::{
            superfile::{
                builder::VectorConfig,
                vector::{distance::Metric, rerank_codec::RerankCodec},
            },
            supertable::reader_cache::{ColdFetchMode, DiskCacheConfig, DiskCacheStore, LruPolicy},
        };

        const DIM: usize = 16;
        const ROWS: usize = 64;
        const COMMITS: usize = 4;

        let item_field = Arc::new(Field::new("item", DataType::Float32, true));
        let schema = Arc::new(Schema::new(vec![
            Field::new("title", DataType::LargeUtf8, false),
            Field::new("bucket", DataType::LargeUtf8, false),
            Field::new("key", DataType::LargeUtf8, false),
            Field::new("category", DataType::LargeUtf8, false),
            Field::new("rating", DataType::Int64, false),
            Field::new(
                "emb",
                DataType::FixedSizeList(item_field.clone(), DIM as i32),
                false,
            ),
        ]));
        let pool = Arc::new(
            rayon::ThreadPoolBuilder::new()
                .num_threads(1)
                .build()
                .expect("pool"),
        );
        let storage_dir = TempDir::new().expect("storage tempdir");
        let cache_dir = TempDir::new().expect("cache tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(storage_dir.path()).expect("provider"));

        let make_options = || {
            SupertableOptions::new(
                schema.clone(),
                vec![
                    FtsConfig::new("title"),
                    FtsConfig::new("bucket"),
                    FtsConfig::new("key"),
                    FtsConfig::new("category"),
                ],
                vec![VectorConfig {
                    column: "emb".into(),
                    dim: DIM,
                    rot_seed: 7,
                    metric: Metric::Cosine,
                    rerank_codec: RerankCodec::Sq8Residual,
                    provided_centroids: None,
                }],
            )
            .expect("valid options")
            .with_storage(Arc::clone(&storage))
            .with_writer_pool(Arc::clone(&pool))
        };

        {
            let producer = Supertable::create(make_options()).expect("create");
            for c in 0..COMMITS {
                let titles: Vec<String> = (0..ROWS).map(|i| format!("doc {c} {i}")).collect();
                let buckets: Vec<String> = (0..ROWS).map(|i| format!("b{}", i % 10)).collect();
                let keys: Vec<String> = (0..ROWS).map(|i| format!("k{c}_{i}")).collect();
                let cats: Vec<String> = (0..ROWS)
                    .map(|i| if i % 2 == 0 { "cat" } else { "dog" }.to_string())
                    .collect();
                let ratings: Vec<i64> = (0..ROWS).map(|i| i as i64).collect();
                let flat = vec![1.0f32; ROWS * DIM];
                let fsl = FixedSizeListArray::new(
                    item_field.clone(),
                    DIM as i32,
                    Arc::new(Float32Array::from(flat)),
                    None,
                );
                let batch = RecordBatch::try_new(
                    schema.clone(),
                    vec![
                        Arc::new(LargeStringArray::from(
                            titles.iter().map(String::as_str).collect::<Vec<_>>(),
                        )) as Arc<dyn Array>,
                        Arc::new(LargeStringArray::from(
                            buckets.iter().map(String::as_str).collect::<Vec<_>>(),
                        )) as Arc<dyn Array>,
                        Arc::new(LargeStringArray::from(
                            keys.iter().map(String::as_str).collect::<Vec<_>>(),
                        )) as Arc<dyn Array>,
                        Arc::new(LargeStringArray::from(
                            cats.iter().map(String::as_str).collect::<Vec<_>>(),
                        )) as Arc<dyn Array>,
                        Arc::new(Int64Array::from(ratings)) as Arc<dyn Array>,
                        Arc::new(fsl) as Arc<dyn Array>,
                    ],
                )
                .expect("batch");
                let mut w = producer.writer().expect("writer");
                w.append(&batch).expect("append");
                w.commit().expect("commit");
            }
        }

        let cfg = DiskCacheConfig {
            cache_root: cache_dir.path().to_path_buf(),
            disk_budget_bytes: 1 << 30,
            cold_fetch_mode: ColdFetchMode::LazyForegroundWithBackgroundFill,
            cold_fetch_streams: 4,
            cold_fetch_chunk_bytes: 1 << 20,
            mmap_cold_threshold_secs: 0,
            mmap_sweep_interval_secs: 0,
            eviction: Box::new(LruPolicy::new()),
            crc_verification: CrcVerification::Always,
            ..Default::default()
        };
        let pinned_fn: Arc<dyn Fn() -> HashSet<SuperfileUri> + Send + Sync> =
            Arc::new(HashSet::new);
        let cache = DiskCacheStore::new(Arc::clone(&storage), cfg, pinned_fn).expect("cache");
        let consumer =
            Supertable::open(make_options().with_disk_cache(Arc::clone(&cache))).expect("open");

        // Exercise the lazy FTS path before optimize (mirrors the SQL bench's
        // pre-compact warm/cold queries against a disk-cache consumer).
        use crate::superfile::fts::reader::BoolMode;
        let hits = consumer
            .bm25_search(
                "title",
                "doc",
                5,
                Bm25SearchOptions::new().with_mode(BoolMode::Or),
                None,
            )
            .expect("bm25 pre-optimize");
        assert!(!hits.is_empty(), "pre-optimize FTS should return hits");

        consumer
            .optimize(&OptimizeOptions::compact(compaction_test_settings()))
            .expect("sql-shaped optimize after lazy reads");

        let hits_after = consumer
            .bm25_search(
                "title",
                "doc",
                5,
                Bm25SearchOptions::new().with_mode(BoolMode::Or),
                None,
            )
            .expect("bm25 post-optimize");
        assert!(
            !hits_after.is_empty(),
            "FTS must remain searchable after Sq8+FTS optimize"
        );
    }

    /// Each drain APPENDS packed shard object(s) to the hidden manifest (no
    /// removals — the user superfiles stay as the durable source). Draining
    /// across successive commits accumulates multiple files under the same
    /// partition key, which compaction later collapses.
    #[test]
    fn drain_appends_multiple_files_per_cell() {
        use std::{collections::HashMap, sync::Arc};

        use arrow_array::{Array, FixedSizeListArray, Float32Array, LargeStringArray};
        use arrow_schema::{DataType, Field, Schema};

        use crate::superfile::{
            builder::{FtsConfig, VectorConfig},
            vector::{distance::Metric, rerank_codec::RerankCodec},
        };

        let dim = 16usize;
        let item_field = Arc::new(Field::new("item", DataType::Float32, true));
        let schema = Arc::new(Schema::new(vec![
            Field::new("title", DataType::LargeUtf8, false),
            Field::new(
                "emb",
                DataType::FixedSizeList(item_field.clone(), dim as i32),
                false,
            ),
        ]));
        let pool = Arc::new(
            rayon::ThreadPoolBuilder::new()
                .num_threads(1)
                .build()
                .expect("pool"),
        );
        let dir = TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let options = SupertableOptions::new(
            schema.clone(),
            vec![FtsConfig::new("title")],
            vec![VectorConfig {
                column: "emb".into(),
                dim,
                rot_seed: 7,
                metric: Metric::Cosine,
                rerank_codec: RerankCodec::Sq8Residual,
                provided_centroids: None,
            }],
        )
        .expect("valid options")
        .with_storage(storage)
        .with_writer_pool(pool);
        let st = Supertable::create(options).expect("create");

        for commit in 0..2 {
            let titles = LargeStringArray::from(vec![format!("doc-{commit}")]);
            let flat = Float32Array::from(vec![1.0f32; dim]);
            let fsl = FixedSizeListArray::new(item_field.clone(), dim as i32, Arc::new(flat), None);
            let batch = arrow_array::RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(titles) as Arc<dyn Array>,
                    Arc::new(fsl) as Arc<dyn Array>,
                ],
            )
            .expect("batch");

            let mut w = st.writer().expect("writer");
            w.append(&batch).expect("append");
            w.commit().expect("commit");
            // Phase B: drain after each commit; each drain appends packed shard files.
            st.drain_vectors_to_cells_sync().expect("drain to cells");
        }

        let hidden = st
            .reader()
            .expect("reader")
            .vector_index_table()
            .expect("hidden vector index")
            .clone();
        let hidden_reader = hidden.reader().expect("reader");
        let hidden_manifest = hidden_reader.manifest();
        let mut by_cell = HashMap::<Vec<u8>, usize>::new();
        for entry in hidden_manifest.superfiles.iter() {
            *by_cell.entry(entry.partition_key.clone()).or_default() += 1;
        }
        let max_visible = by_cell.values().copied().max().unwrap_or(0);
        assert!(
            max_visible >= 2,
            "each drain should append a packed shard file, got {max_visible}"
        );
    }

    /// After a drain, `open_all_superfiles` force-opens every user + hidden
    /// reader without error, and `hidden_cell_stable_id_sets` audits the drained
    /// cells — the sum of per-cell stable ids equals the ingested doc count.
    #[test]
    fn open_all_superfiles_and_hidden_stable_id_audit() {
        use std::sync::Arc;

        use arrow_array::{Array, FixedSizeListArray, Float32Array, LargeStringArray};
        use arrow_schema::{DataType, Field, Schema};

        use crate::superfile::{
            builder::{FtsConfig, VectorConfig},
            vector::{distance::Metric, rerank_codec::RerankCodec},
        };

        let dim = 16usize;
        let item_field = Arc::new(Field::new("item", DataType::Float32, true));
        let schema = Arc::new(Schema::new(vec![
            Field::new("title", DataType::LargeUtf8, false),
            Field::new(
                "emb",
                DataType::FixedSizeList(item_field.clone(), dim as i32),
                false,
            ),
        ]));
        let pool = Arc::new(
            rayon::ThreadPoolBuilder::new()
                .num_threads(1)
                .build()
                .expect("pool"),
        );
        let dir = TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let options = SupertableOptions::new(
            schema.clone(),
            vec![FtsConfig::new("title")],
            vec![VectorConfig {
                column: "emb".into(),
                dim,
                rot_seed: 7,
                metric: Metric::Cosine,
                rerank_codec: RerankCodec::Sq8Residual,
                provided_centroids: None,
            }],
        )
        .expect("valid options")
        .with_storage(storage)
        .with_writer_pool(pool);
        let st = Supertable::create(options).expect("create");

        const N: usize = 6;
        let titles = LargeStringArray::from((0..N).map(|i| format!("doc-{i}")).collect::<Vec<_>>());
        let flat = Float32Array::from(vec![1.0f32; N * dim]);
        let fsl = FixedSizeListArray::new(item_field.clone(), dim as i32, Arc::new(flat), None);
        let batch = arrow_array::RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(titles) as Arc<dyn Array>,
                Arc::new(fsl) as Arc<dyn Array>,
            ],
        )
        .expect("batch");
        let mut w = st.writer().expect("writer");
        w.append(&batch).expect("append");
        w.commit().expect("commit");
        drop(w);
        st.drain_vectors_to_cells_sync().expect("drain");

        // Cold-open every reader (user + hidden); must not error.
        st.open_all_superfiles();

        // Audit: the drained cells' inline stable ids cover every doc.
        let sets = st
            .hidden_cell_stable_id_sets()
            .expect("post-drain hidden cells expose stable-id sets");
        let total: usize = sets.iter().map(|(_, ids)| ids.len()).sum();
        assert_eq!(
            total, N,
            "every drained doc carries a stable id in some cell"
        );
    }

    /// Splitting a cell whose packed shard also holds *other* cells must leave
    /// those neighbours in place: the parent superfile is not removed, only its
    /// split cell is marked superseded. Ingest two vector directions (→ two
    /// cells in one shard), split the busiest, and confirm the parent survives
    /// with the split cell superseded while the neighbour keeps its docs.
    #[test]
    fn split_overflow_cell_supersedes_parent_keeps_neighbour() {
        use std::sync::Arc;

        use arrow_array::{Array, FixedSizeListArray, Float32Array, LargeStringArray};
        use arrow_schema::{DataType, Field, Schema};

        use crate::{
            superfile::{
                builder::{FtsConfig, VectorConfig},
                vector::{distance::Metric, rerank_codec::RerankCodec},
            },
            supertable::{manifest::list::PartitionStrategy, writer::split_overflow_cell},
        };

        let dim = 16usize;
        let item_field = Arc::new(Field::new("item", DataType::Float32, true));
        let schema = Arc::new(Schema::new(vec![
            Field::new("title", DataType::LargeUtf8, false),
            Field::new(
                "emb",
                DataType::FixedSizeList(item_field.clone(), dim as i32),
                false,
            ),
        ]));
        let pool = Arc::new(
            rayon::ThreadPoolBuilder::new()
                .num_threads(1)
                .build()
                .expect("pool"),
        );
        let dir = TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let options = SupertableOptions::new(
            schema.clone(),
            vec![FtsConfig::new("title")],
            vec![VectorConfig {
                column: "emb".into(),
                dim,
                rot_seed: 7,
                metric: Metric::Cosine,
                rerank_codec: RerankCodec::Sq8Residual,
                provided_centroids: None,
            }],
        )
        .expect("valid options")
        .with_storage(storage)
        .with_writer_pool(pool);
        let st = Supertable::create(options).expect("create");

        // 8 rows at e_0 and 8 at e_1 → two distinct cells packed in one shard.
        const N: usize = 16;
        let titles = LargeStringArray::from((0..N).map(|i| format!("doc-{i}")).collect::<Vec<_>>());
        let mut flat = vec![0.0f32; N * dim];
        for r in 0..N {
            flat[r * dim + usize::from(r >= N / 2)] = 1.0; // first half e_0, second half e_1
        }
        let fsl = FixedSizeListArray::new(
            item_field.clone(),
            dim as i32,
            Arc::new(Float32Array::from(flat)),
            None,
        );
        let batch = arrow_array::RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(titles) as Arc<dyn Array>,
                Arc::new(fsl) as Arc<dyn Array>,
            ],
        )
        .expect("batch");
        let mut w = st.writer().expect("writer");
        w.append(&batch).expect("append");
        w.commit().expect("commit");
        st.drain_vectors_to_cells_sync().expect("drain to cells");

        let hidden = st
            .reader()
            .expect("reader")
            .vector_index_table()
            .expect("hidden index")
            .clone();
        // Two populated cells (the two directions). Split the busiest; the
        // other populated cell is the neighbour whose count must survive.
        let (busiest, neighbour, neighbour_count, n_cent_before) = match hidden
            .reader()
            .expect("reader")
            .manifest()
            .get_partition_strategy()
        {
            PartitionStrategy::VectorCell { clusters, .. } => {
                let mut populated: Vec<u32> = (0..clusters.n_cent)
                    .filter(|&c| clusters.counts[c as usize] > 0)
                    .collect();
                assert!(
                    populated.len() >= 2,
                    "two directions must drain into two cells, got {:?}",
                    clusters.counts
                );
                populated.sort_by_key(|&c| std::cmp::Reverse(clusters.counts[c as usize]));
                let busiest = populated[0];
                let neighbour = populated[1];
                (
                    busiest,
                    neighbour,
                    clusters.counts[neighbour as usize],
                    clusters.n_cent,
                )
            }
            other => panic!("hidden must be VectorCell after drain, got {other:?}"),
        };

        let superfiles_before: usize = hidden.reader().expect("reader").manifest().superfiles.len();

        hidden
            .block_on_query(split_overflow_cell(hidden.inner().clone(), busiest, 0.0))
            .expect("split");

        // The split grows the grid by one sub-cell; the neighbour cell keeps its
        // docs because its parent superfile is left in place (not republished).
        let reader = hidden.reader().expect("reader");
        let manifest = reader.manifest();
        match manifest.get_partition_strategy() {
            PartitionStrategy::VectorCell { clusters, .. } => {
                assert_eq!(
                    clusters.n_cent,
                    n_cent_before + 1,
                    "split adds one sub-cell"
                );
                assert_eq!(
                    clusters.counts[neighbour as usize], neighbour_count,
                    "the neighbour cell keeps its docs"
                );
            }
            other => panic!("still VectorCell, got {other:?}"),
        }

        // The parent that held the busiest cell is NOT removed (it still holds
        // the neighbour cell live); its busiest-cell blocks are marked
        // superseded so reads, counts, and merges skip them. The two child
        // superfiles are appended on top, so the superfile count only grows.
        let superseded = manifest
            .get_superseded_cells()
            .expect("persisted list carries a superseded map");
        let parent_superseded = manifest.superfiles.iter().any(|e| {
            superseded
                .get(&e.superfile_id)
                .is_some_and(|cells| cells.contains(&busiest))
        });
        assert!(
            parent_superseded,
            "the parent superfile survives with the split cell marked superseded"
        );
        assert!(
            manifest.superfiles.len() > superfiles_before,
            "child superfiles are appended, none removed"
        );
    }

    /// One BATCHED commit splits BOTH populated cells
    /// (`split_overflow_cell_batch`): the hidden manifest advances exactly
    /// one id (one OCC publish for the whole batch), the grid grows by every
    /// split's appended children, each parent's split cell is superseded,
    /// and per-cell doc counts are conserved into that split's children.
    #[test]
    fn split_overflow_cell_batch_commits_once_and_conserves_docs() {
        use std::sync::Arc;

        use arrow_array::{Array, FixedSizeListArray, Float32Array, LargeStringArray};
        use arrow_schema::{DataType, Field, Schema};

        use crate::{
            superfile::{
                builder::{FtsConfig, VectorConfig},
                vector::{distance::Metric, rerank_codec::RerankCodec},
            },
            supertable::{
                manifest::list::PartitionStrategy,
                writer::{scan_cell_parents, split_overflow_cell_batch},
            },
        };

        let dim = 16usize;
        let item_field = Arc::new(Field::new("item", DataType::Float32, true));
        let schema = Arc::new(Schema::new(vec![
            Field::new("title", DataType::LargeUtf8, false),
            Field::new(
                "emb",
                DataType::FixedSizeList(item_field.clone(), dim as i32),
                false,
            ),
        ]));
        let pool = Arc::new(
            rayon::ThreadPoolBuilder::new()
                .num_threads(1)
                .build()
                .expect("pool"),
        );
        let dir = TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let options = SupertableOptions::new(
            schema.clone(),
            vec![FtsConfig::new("title")],
            vec![VectorConfig {
                column: "emb".into(),
                dim,
                rot_seed: 7,
                metric: Metric::Cosine,
                rerank_codec: RerankCodec::Sq8Residual,
                provided_centroids: None,
            }],
        )
        .expect("valid options")
        .with_storage(storage)
        .with_writer_pool(pool);
        let st = Supertable::create(options).expect("create");

        // 8 rows at e_0 and 8 at e_1 → two distinct populated cells.
        const N: usize = 16;
        let titles = LargeStringArray::from((0..N).map(|i| format!("doc-{i}")).collect::<Vec<_>>());
        let mut flat = vec![0.0f32; N * dim];
        for r in 0..N {
            flat[r * dim + usize::from(r >= N / 2)] = 1.0;
        }
        let fsl = FixedSizeListArray::new(
            item_field.clone(),
            dim as i32,
            Arc::new(Float32Array::from(flat)),
            None,
        );
        let batch = arrow_array::RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(titles) as Arc<dyn Array>,
                Arc::new(fsl) as Arc<dyn Array>,
            ],
        )
        .expect("batch");
        let mut w = st.writer().expect("writer");
        w.append(&batch).expect("append");
        w.commit().expect("commit");
        st.drain_vectors_to_cells_sync().expect("drain to cells");

        let hidden = st
            .reader()
            .expect("reader")
            .vector_index_table()
            .expect("hidden index")
            .clone();
        let manifest_before = Arc::clone(hidden.reader().expect("reader").manifest());
        let n_cent_before = match manifest_before.get_partition_strategy() {
            PartitionStrategy::VectorCell { clusters, .. } => clusters.n_cent,
            other => panic!("hidden must be VectorCell after drain, got {other:?}"),
        };
        let manifest_id_before = manifest_before.manifest_id;
        let superfiles_before = manifest_before.superfiles.len();

        let inner = hidden.inner().clone();
        // Physical per-cell postings — the baseline the split pass selects
        // and extracts from (the GRID's stamped counts also fold in the
        // bootstrap commit's routing, so they can exceed the postings).
        let (scan_counts, parents_by_cell) = hidden
            .block_on_query(scan_cell_parents(&inner, &manifest_before, None))
            .expect("cell index scan");
        let mut populated: Vec<u32> = scan_counts
            .iter()
            .filter(|&(_, &n)| n > 0)
            .map(|(&cell, _)| cell)
            .collect();
        populated.sort_unstable();
        assert!(
            populated.len() >= 2,
            "two directions must drain into two cells, got {scan_counts:?}"
        );
        let outcome = hidden
            .block_on_query(split_overflow_cell_batch(
                &inner,
                &manifest_before,
                &populated,
                0.0,
                &parents_by_cell,
            ))
            .expect("batched split");

        // Every batch cell split (no defensive no-ops on planted data), and
        // each split's children conserve the parent's indexed doc count.
        assert_eq!(outcome.per_cell.len(), populated.len());
        let mut appended_total = 0u32;
        for (cell, result) in &outcome.per_cell {
            let children = result
                .as_ref()
                .unwrap_or_else(|| panic!("cell {cell} must split, not no-op"));
            assert!(children.len() >= 2, "a split has at least two children");
            assert_eq!(children[0].0, *cell, "child 0 reuses the parent id");
            appended_total += children.len() as u32 - 1;
            let child_sum: u64 = children.iter().map(|(_, n)| *n).sum();
            assert_eq!(
                child_sum,
                scan_counts.get(cell).copied().unwrap_or(0),
                "children of cell {cell} conserve its physical postings"
            );
        }

        let reader = hidden.reader().expect("reader");
        let manifest = reader.manifest();
        // Membership publishes ONCE; the batch's upload pin is its own
        // etag-CAS stamp, so the id advances by two.
        assert_eq!(
            manifest.manifest_id,
            manifest_id_before + 2,
            "one upload-pin stamp + ONE membership commit"
        );
        match manifest.get_partition_strategy() {
            PartitionStrategy::VectorCell { clusters, .. } => {
                assert_eq!(
                    clusters.n_cent,
                    n_cent_before + appended_total,
                    "grid grows by every split's appended children"
                );
                // The batch's count stamp landed AFTER the grid fold: every
                // child id is in range and carries its routed count.
                for (cell, result) in &outcome.per_cell {
                    for (child, docs) in result.as_ref().expect("split") {
                        assert!(*child < clusters.n_cent, "child id in folded grid");
                        assert_eq!(
                            u64::from(clusters.counts[*child as usize]),
                            *docs,
                            "cell {cell} child {child} count stamped"
                        );
                    }
                }
            }
            other => panic!("still VectorCell, got {other:?}"),
        }
        let superseded = manifest
            .get_superseded_cells()
            .expect("persisted list carries a superseded map");
        for cell in &populated {
            let parent_superseded = manifest.superfiles.iter().any(|e| {
                superseded
                    .get(&e.superfile_id)
                    .is_some_and(|cells| cells.contains(cell))
            });
            assert!(
                parent_superseded,
                "cell {cell}'s parent survives with the cell marked superseded"
            );
        }
        assert!(
            manifest.superfiles.len() > superfiles_before,
            "child superfiles are appended, none removed"
        );
    }

    /// The bulk repack (`split_repack_bulk`) splits BOTH populated cells and
    /// lands every child in ONE packed shard superfile (1-thread writer pool
    /// ⇒ shard_count 1): one commit, write-once output, docs conserved,
    /// parents superseded, and the slow-CAS upload pin cleared by the
    /// publish.
    #[test]
    fn split_repack_bulk_lands_children_in_packed_shards() {
        use std::sync::Arc;

        use arrow_array::{Array, FixedSizeListArray, Float32Array, LargeStringArray};
        use arrow_schema::{DataType, Field, Schema};

        use crate::{
            superfile::{
                builder::{FtsConfig, VectorConfig},
                vector::{distance::Metric, rerank_codec::RerankCodec},
            },
            supertable::{
                manifest::list::PartitionStrategy,
                slow_vector_state,
                writer::{scan_cell_parents, split_repack_bulk},
            },
        };

        let dim = 16usize;
        let item_field = Arc::new(Field::new("item", DataType::Float32, true));
        let schema = Arc::new(Schema::new(vec![
            Field::new("title", DataType::LargeUtf8, false),
            Field::new(
                "emb",
                DataType::FixedSizeList(item_field.clone(), dim as i32),
                false,
            ),
        ]));
        let pool = Arc::new(
            rayon::ThreadPoolBuilder::new()
                .num_threads(1)
                .build()
                .expect("pool"),
        );
        let dir = TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let options = SupertableOptions::new(
            schema.clone(),
            vec![FtsConfig::new("title")],
            vec![VectorConfig {
                column: "emb".into(),
                dim,
                rot_seed: 7,
                metric: Metric::Cosine,
                rerank_codec: RerankCodec::Sq8Residual,
                provided_centroids: None,
            }],
        )
        .expect("valid options")
        .with_storage(Arc::clone(&storage))
        .with_writer_pool(pool);
        let st = Supertable::create(options).expect("create");

        const N: usize = 16;
        let titles = LargeStringArray::from((0..N).map(|i| format!("doc-{i}")).collect::<Vec<_>>());
        let mut flat = vec![0.0f32; N * dim];
        for r in 0..N {
            flat[r * dim + usize::from(r >= N / 2)] = 1.0;
        }
        let fsl = FixedSizeListArray::new(
            item_field.clone(),
            dim as i32,
            Arc::new(Float32Array::from(flat)),
            None,
        );
        let batch = arrow_array::RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(titles) as Arc<dyn Array>,
                Arc::new(fsl) as Arc<dyn Array>,
            ],
        )
        .expect("batch");
        let mut w = st.writer().expect("writer");
        w.append(&batch).expect("append");
        w.commit().expect("commit");
        st.drain_vectors_to_cells_sync().expect("drain to cells");

        let hidden = st
            .reader()
            .expect("reader")
            .vector_index_table()
            .expect("hidden index")
            .clone();
        let manifest_before = Arc::clone(hidden.reader().expect("reader").manifest());
        let n_cent_before = match manifest_before.get_partition_strategy() {
            PartitionStrategy::VectorCell { clusters, .. } => clusters.n_cent,
            other => panic!("hidden must be VectorCell after drain, got {other:?}"),
        };
        let manifest_id_before = manifest_before.manifest_id;
        let superfiles_before = manifest_before.superfiles.len();

        let inner = hidden.inner().clone();
        let (scan_counts, parents_by_cell) = hidden
            .block_on_query(scan_cell_parents(&inner, &manifest_before, None))
            .expect("cell index scan");
        let mut candidates: Vec<(u32, u64)> = scan_counts
            .iter()
            .filter(|&(_, &n)| n > 0)
            .map(|(&cell, &n)| (cell, n))
            .collect();
        candidates.sort_unstable();
        assert!(
            candidates.len() >= 2,
            "two directions must drain into two cells, got {scan_counts:?}"
        );

        let outcome = hidden
            .block_on_query(split_repack_bulk(
                &inner,
                &manifest_before,
                candidates.clone(),
                0.0,
                &parents_by_cell,
            ))
            .expect("bulk repack");

        let mut appended_total = 0u32;
        for (cell, result) in &outcome.per_cell {
            let children = result
                .as_ref()
                .unwrap_or_else(|| panic!("cell {cell} must split, not no-op"));
            assert!(children.len() >= 2, "a split has at least two children");
            assert_eq!(children[0].0, *cell, "child 0 reuses the parent id");
            appended_total += children.len() as u32 - 1;
            let child_sum: u64 = children.iter().map(|(_, n)| *n).sum();
            let expected = candidates
                .iter()
                .find(|(c, _)| c == cell)
                .map(|(_, n)| *n)
                .unwrap_or(0);
            assert_eq!(
                child_sum, expected,
                "children of cell {cell} conserve its physical postings"
            );
        }

        let reader = hidden.reader().expect("reader");
        let manifest = reader.manifest();
        // Membership publishes ONCE; the single shard's slow-CAS upload pin
        // is its own etag-CAS list+pointer stamp (the drain's per-shard
        // checkpoint behavior), so the id advances by shards + 1.
        assert_eq!(
            manifest.manifest_id,
            manifest_id_before + 2,
            "one pin stamp (single shard) + ONE membership commit"
        );
        assert_eq!(
            manifest.superfiles.len(),
            superfiles_before + 1,
            "every child lands in ONE packed shard superfile (shard_count 1) — write-once output"
        );
        match manifest.get_partition_strategy() {
            PartitionStrategy::VectorCell { clusters, .. } => {
                assert_eq!(
                    clusters.n_cent,
                    n_cent_before + appended_total,
                    "grid grows by every split's appended children"
                );
            }
            other => panic!("still VectorCell, got {other:?}"),
        }
        let superseded = manifest
            .get_superseded_cells()
            .expect("persisted list carries a superseded map");
        for (cell, _) in &candidates {
            let parent_superseded = manifest.superfiles.iter().any(|e| {
                superseded
                    .get(&e.superfile_id)
                    .is_some_and(|cells| cells.contains(cell))
            });
            assert!(
                parent_superseded,
                "cell {cell}'s parent survives with the cell marked superseded"
            );
        }
        // The publish's own slow-state restamp carries no pending state:
        // the upload pin is cleared atomically with the commit. The blob
        // URI is relative to the HIDDEN table's prefixed provider, so load
        // through it — not the user-root provider.
        let (uri, hash) = manifest
            .slow_vector_state_blob()
            .expect("hidden manifest carries a slow-state ref");
        let hidden_storage = inner
            .options
            .storage
            .clone()
            .expect("hidden table has storage");
        let state = hidden
            .block_on_query(slow_vector_state::load_full_state(
                hidden_storage.as_ref(),
                None,
                uri,
                &hash,
                &LegacyNames::none(),
            ))
            .expect("slow state loads");
        assert!(
            state.pending_drain.is_none(),
            "the repack's upload pin is cleared by the publish"
        );
    }

    /// A cell split streamed (`stream_split_cell`: its rows read a piece at a
    /// time, its children planned from a sample and filled from spills), as
    /// one whose whole split the memory budget refuses is, lands like the
    /// whole-cell repack: both populated cells split, every row in exactly
    /// one child, no child past its share of the cell, one packed shard, one
    /// commit, parents superseded and the upload pin cleared.
    #[test]
    fn a_streamed_split_lands_children_as_the_whole_cell_split_does() {
        use std::sync::Arc;

        use arrow_array::{Array, FixedSizeListArray, Float32Array, LargeStringArray};
        use arrow_schema::{DataType, Field, Schema};

        use crate::{
            superfile::{
                builder::{FtsConfig, VectorConfig},
                vector::{distance::Metric, rerank_codec::RerankCodec},
            },
            supertable::{
                manifest::list::PartitionStrategy,
                opann::cell_split_doc_cap,
                slow_vector_state,
                writer::{scan_cell_parents, split_repack_bulk},
            },
        };

        let dim = 16usize;
        let item_field = Arc::new(Field::new("item", DataType::Float32, true));
        let schema = Arc::new(Schema::new(vec![
            Field::new("title", DataType::LargeUtf8, false),
            Field::new(
                "emb",
                DataType::FixedSizeList(item_field.clone(), dim as i32),
                false,
            ),
        ]));
        let pool = Arc::new(
            rayon::ThreadPoolBuilder::new()
                .num_threads(1)
                .build()
                .expect("pool"),
        );
        let dir = TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let options = SupertableOptions::new(
            schema.clone(),
            vec![FtsConfig::new("title")],
            vec![VectorConfig {
                column: "emb".into(),
                dim,
                rot_seed: 7,
                metric: Metric::Cosine,
                rerank_codec: RerankCodec::Sq8Residual,
                provided_centroids: None,
            }],
        )
        .expect("valid options")
        .with_storage(Arc::clone(&storage))
        .with_writer_pool(pool);
        let st = Supertable::create(options).expect("create");

        const N: usize = 16;
        let titles = LargeStringArray::from((0..N).map(|i| format!("doc-{i}")).collect::<Vec<_>>());
        let mut flat = vec![0.0f32; N * dim];
        for r in 0..N {
            flat[r * dim + usize::from(r >= N / 2)] = 1.0;
        }
        let fsl = FixedSizeListArray::new(
            item_field.clone(),
            dim as i32,
            Arc::new(Float32Array::from(flat)),
            None,
        );
        let batch = arrow_array::RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(titles) as Arc<dyn Array>,
                Arc::new(fsl) as Arc<dyn Array>,
            ],
        )
        .expect("batch");
        let mut w = st.writer().expect("writer");
        w.append(&batch).expect("append");
        w.commit().expect("commit");
        st.drain_vectors_to_cells_sync().expect("drain to cells");

        let hidden = st
            .reader()
            .expect("reader")
            .vector_index_table()
            .expect("hidden index")
            .clone();
        let manifest_before = Arc::clone(hidden.reader().expect("reader").manifest());
        let n_cent_before = match manifest_before.get_partition_strategy() {
            PartitionStrategy::VectorCell { clusters, .. } => clusters.n_cent,
            other => panic!("hidden must be VectorCell after drain, got {other:?}"),
        };
        let manifest_id_before = manifest_before.manifest_id;
        let superfiles_before = manifest_before.superfiles.len();

        let inner = hidden.inner().clone();
        let (scan_counts, parents_by_cell) = hidden
            .block_on_query(scan_cell_parents(&inner, &manifest_before, None))
            .expect("cell index scan");
        let mut candidates: Vec<(u32, u64)> = scan_counts
            .iter()
            .filter(|&(_, &n)| n > 0)
            .map(|(&cell, &n)| (cell, n))
            .collect();
        candidates.sort_unstable();
        assert!(
            candidates.len() >= 2,
            "two directions must drain into two cells, got {scan_counts:?}"
        );

        inner
            .options
            .streams_cell_splits
            .store(true, std::sync::atomic::Ordering::Relaxed);
        let outcome = hidden
            .block_on_query(split_repack_bulk(
                &inner,
                &manifest_before,
                candidates.clone(),
                0.0,
                &parents_by_cell,
            ))
            .expect("bulk repack");

        let mut appended_total = 0u32;
        for (cell, result) in &outcome.per_cell {
            let children = result
                .as_ref()
                .unwrap_or_else(|| panic!("cell {cell} must split, not no-op"));
            assert!(children.len() >= 2, "a split has at least two children");
            assert_eq!(children[0].0, *cell, "child 0 reuses the parent id");
            appended_total += children.len() as u32 - 1;
            let child_sum: u64 = children.iter().map(|(_, n)| *n).sum();
            let expected = candidates
                .iter()
                .find(|(c, _)| c == cell)
                .map(|(_, n)| *n)
                .unwrap_or(0);
            assert_eq!(
                child_sum, expected,
                "children of cell {cell} conserve its physical postings"
            );
            // The streamed split caps each child as the whole split does: the
            // live rows over the cap-derived child count it starts from, not
            // over the (possibly raised) final count.
            let start_k = expected.div_ceil(cell_split_doc_cap().max(1)).max(2);
            let room = expected.div_ceil(start_k);
            assert!(
                children.iter().all(|(_, n)| *n <= room),
                "no child of cell {cell} holds past the split's room {room}: {children:?}"
            );
        }

        let reader = hidden.reader().expect("reader");
        let manifest = reader.manifest();
        // Membership publishes ONCE; the single shard's slow-CAS upload pin
        // is its own etag-CAS list+pointer stamp (the drain's per-shard
        // checkpoint behavior), so the id advances by shards + 1.
        assert_eq!(
            manifest.manifest_id,
            manifest_id_before + 2,
            "one pin stamp (single shard) + ONE membership commit"
        );
        assert_eq!(
            manifest.superfiles.len(),
            superfiles_before + 1,
            "every child lands in ONE packed shard superfile (shard_count 1) — write-once output"
        );
        match manifest.get_partition_strategy() {
            PartitionStrategy::VectorCell { clusters, .. } => {
                assert_eq!(
                    clusters.n_cent,
                    n_cent_before + appended_total,
                    "grid grows by every split's appended children"
                );
            }
            other => panic!("still VectorCell, got {other:?}"),
        }
        let superseded = manifest
            .get_superseded_cells()
            .expect("persisted list carries a superseded map");
        for (cell, _) in &candidates {
            let parent_superseded = manifest.superfiles.iter().any(|e| {
                superseded
                    .get(&e.superfile_id)
                    .is_some_and(|cells| cells.contains(cell))
            });
            assert!(
                parent_superseded,
                "cell {cell}'s parent survives with the cell marked superseded"
            );
        }
        // The publish's own slow-state restamp carries no pending state:
        // the upload pin is cleared atomically with the commit. The blob
        // URI is relative to the HIDDEN table's prefixed provider, so load
        // through it — not the user-root provider.
        let (uri, hash) = manifest
            .slow_vector_state_blob()
            .expect("hidden manifest carries a slow-state ref");
        let hidden_storage = inner
            .options
            .storage
            .clone()
            .expect("hidden table has storage");
        let state = hidden
            .block_on_query(slow_vector_state::load_full_state(
                hidden_storage.as_ref(),
                None,
                uri,
                &hash,
                &LegacyNames::none(),
            ))
            .expect("slow state loads");
        assert!(
            state.pending_drain.is_none(),
            "the repack's upload pin is cleared by the publish"
        );
    }

    /// Storage wrapper for split failure-path tests: delegates to LocalFS
    /// but fails superfile-data PUTs once armed, so a split's upload phase
    /// errors after its pin stamp has landed.
    #[derive(Debug)]
    struct FailingDataPutStorage {
        inner: crate::storage::LocalFsStorageProvider,
        fail_data_puts: std::sync::atomic::AtomicBool,
    }

    impl FailingDataPutStorage {
        fn arm(&self) {
            self.fail_data_puts
                .store(true, std::sync::atomic::Ordering::SeqCst);
        }
    }

    #[async_trait::async_trait]
    impl StorageProvider for FailingDataPutStorage {
        async fn head(
            &self,
            uri: &str,
        ) -> Result<crate::storage::ObjectMeta, crate::storage::StorageError> {
            self.inner.head(uri).await
        }
        async fn get(
            &self,
            uri: &str,
        ) -> Result<(bytes::Bytes, crate::storage::ObjectMeta), crate::storage::StorageError>
        {
            self.inner.get(uri).await
        }
        async fn get_range(
            &self,
            uri: &str,
            range: std::ops::Range<u64>,
        ) -> Result<bytes::Bytes, crate::storage::StorageError> {
            self.inner.get_range(uri, range).await
        }
        async fn put_atomic(
            &self,
            uri: &str,
            bytes: bytes::Bytes,
        ) -> Result<Option<String>, crate::storage::StorageError> {
            if self
                .fail_data_puts
                .load(std::sync::atomic::Ordering::SeqCst)
                && uri.contains("data/")
            {
                return Err(crate::storage::StorageError::NotFound {
                    uri: format!("injected data PUT failure: {uri}"),
                });
            }
            self.inner.put_atomic(uri, bytes).await
        }
        async fn put_overwrite(
            &self,
            uri: &str,
            bytes: bytes::Bytes,
        ) -> Result<(), crate::storage::StorageError> {
            if self
                .fail_data_puts
                .load(std::sync::atomic::Ordering::SeqCst)
                && uri.contains("data/")
            {
                return Err(crate::storage::StorageError::NotFound {
                    uri: format!("injected data PUT failure: {uri}"),
                });
            }
            self.inner.put_overwrite(uri, bytes).await
        }
        async fn put_if_match(
            &self,
            uri: &str,
            bytes: bytes::Bytes,
            expected_etag: Option<&str>,
        ) -> Result<Option<String>, crate::storage::StorageError> {
            self.inner.put_if_match(uri, bytes, expected_etag).await
        }
        async fn put_multipart(
            &self,
            uri: &str,
        ) -> Result<Box<dyn object_store::MultipartUpload>, crate::storage::StorageError> {
            self.inner.put_multipart(uri).await
        }
        async fn delete(&self, uri: &str) -> Result<(), crate::storage::StorageError> {
            self.inner.delete(uri).await
        }
    }

    /// A publish that fails AFTER the pre-upload pin stamp must release the
    /// pin on the way out — otherwise an idle table keeps the aborted
    /// output in gc's live set forever.
    #[test]
    fn failed_split_publish_releases_upload_pin() {
        use std::sync::Arc;

        use arrow_array::{Array, FixedSizeListArray, Float32Array, LargeStringArray};
        use arrow_schema::{DataType, Field, Schema};

        use crate::{
            superfile::{
                builder::{FtsConfig, VectorConfig},
                vector::{distance::Metric, rerank_codec::RerankCodec},
            },
            supertable::{slow_vector_state, writer::split_overflow_cell},
        };

        let dim = 16usize;
        let item_field = Arc::new(Field::new("item", DataType::Float32, true));
        let schema = Arc::new(Schema::new(vec![
            Field::new("title", DataType::LargeUtf8, false),
            Field::new(
                "emb",
                DataType::FixedSizeList(item_field.clone(), dim as i32),
                false,
            ),
        ]));
        let pool = Arc::new(
            rayon::ThreadPoolBuilder::new()
                .num_threads(1)
                .build()
                .expect("pool"),
        );
        let dir = TempDir::new().expect("tempdir");
        let failing = Arc::new(FailingDataPutStorage {
            inner: LocalFsStorageProvider::new(dir.path()).expect("provider"),
            fail_data_puts: std::sync::atomic::AtomicBool::new(false),
        });
        let storage: Arc<dyn StorageProvider> = Arc::clone(&failing) as Arc<dyn StorageProvider>;
        let options = SupertableOptions::new(
            schema.clone(),
            vec![FtsConfig::new("title")],
            vec![VectorConfig {
                column: "emb".into(),
                dim,
                rot_seed: 7,
                metric: Metric::Cosine,
                rerank_codec: RerankCodec::Sq8Residual,
                provided_centroids: None,
            }],
        )
        .expect("valid options")
        .with_storage(storage)
        .with_writer_pool(pool);
        let st = Supertable::create(options).expect("create");

        const N: usize = 16;
        let titles = LargeStringArray::from((0..N).map(|i| format!("doc-{i}")).collect::<Vec<_>>());
        let mut flat = vec![0.0f32; N * dim];
        for r in 0..N {
            flat[r * dim + usize::from(r >= N / 2)] = 1.0;
        }
        let fsl = FixedSizeListArray::new(
            item_field.clone(),
            dim as i32,
            Arc::new(Float32Array::from(flat)),
            None,
        );
        let batch = arrow_array::RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(titles) as Arc<dyn Array>,
                Arc::new(fsl) as Arc<dyn Array>,
            ],
        )
        .expect("batch");
        let mut w = st.writer().expect("writer");
        w.append(&batch).expect("append");
        w.commit().expect("commit");
        st.drain_vectors_to_cells_sync().expect("drain to cells");

        let hidden = st
            .reader()
            .expect("reader")
            .vector_index_table()
            .expect("hidden index")
            .clone();
        let superfiles_before = hidden.reader().expect("reader").manifest().superfiles.len();

        // Child uploads fail from here on; the pin stamp and its unpin go
        // to non-data prefixes and still succeed.
        failing.arm();
        let busiest = 0u32; // any populated cell works; 0 always exists
        let result =
            hidden.block_on_query(split_overflow_cell(hidden.inner().clone(), busiest, 0.0));
        // Cell 0 may be unpopulated (defensive no-op) on some grids; make
        // the test deterministic by trying every cell until one attempts a
        // publish and fails.
        let mut publish_failed = result.is_err();
        if !publish_failed {
            let n_cent = match hidden
                .reader()
                .expect("reader")
                .manifest()
                .get_partition_strategy()
            {
                crate::supertable::manifest::list::PartitionStrategy::VectorCell {
                    clusters,
                    ..
                } => clusters.n_cent,
                _ => 0,
            };
            for cell in 1..n_cent {
                if hidden
                    .block_on_query(split_overflow_cell(hidden.inner().clone(), cell, 0.0))
                    .is_err()
                {
                    publish_failed = true;
                    break;
                }
            }
        }
        assert!(publish_failed, "injected data-PUT failure must surface");

        let reader = hidden.reader().expect("reader");
        let manifest = reader.manifest();
        assert_eq!(
            manifest.superfiles.len(),
            superfiles_before,
            "no membership published by the failed split"
        );
        // The pin was released on the failure path: pending state is clear.
        let (uri, hash) = manifest
            .slow_vector_state_blob()
            .expect("hidden manifest carries a slow-state ref");
        let hidden_storage = hidden
            .inner()
            .options
            .storage
            .clone()
            .expect("hidden table has storage");
        let state = hidden
            .block_on_query(slow_vector_state::load_full_state(
                hidden_storage.as_ref(),
                None,
                uri,
                &hash,
                &LegacyNames::none(),
            ))
            .expect("slow state loads");
        assert!(
            state.pending_drain.is_none(),
            "the failed publish released its upload pin"
        );
    }

    /// Vector width of the small vector tables below.
    const SMALL_VECTOR_DIM: usize = 16;
    /// Fixed rotation seed, so the small vector tables build the same way each run.
    const SMALL_VECTOR_ROT_SEED: u64 = 7;

    fn small_vector_item_field() -> Arc<Field> {
        Arc::new(Field::new("item", DataType::Float32, true))
    }

    fn small_vector_schema() -> Arc<Schema> {
        Arc::new(Schema::new(vec![
            Field::new("title", DataType::LargeUtf8, false),
            Field::new(
                "emb",
                DataType::FixedSizeList(small_vector_item_field(), SMALL_VECTOR_DIM as i32),
                false,
            ),
        ]))
    }

    /// Options for a small table with a `title` FTS column and an `emb`
    /// vector column, stored in `storage`.
    fn small_vector_options(storage: Arc<dyn StorageProvider>) -> SupertableOptions {
        let pool = Arc::new(
            rayon::ThreadPoolBuilder::new()
                .num_threads(1)
                .build()
                .expect("pool"),
        );
        SupertableOptions::new(
            small_vector_schema(),
            vec![FtsConfig::new("title")],
            vec![VectorConfig {
                column: "emb".into(),
                dim: SMALL_VECTOR_DIM,
                rot_seed: SMALL_VECTOR_ROT_SEED,
                metric: Metric::Cosine,
                rerank_codec: RerankCodec::Sq8Residual,
                provided_centroids: None,
            }],
        )
        .expect("valid options")
        .with_storage(storage)
        .with_writer_pool(pool)
    }

    /// Append and commit `rows` rows that all carry the same vector.
    fn append_small_vector_rows(st: &Supertable, rows: usize) {
        let titles =
            LargeStringArray::from((0..rows).map(|i| format!("doc-{i}")).collect::<Vec<_>>());
        let flat = Float32Array::from(vec![1.0f32; rows * SMALL_VECTOR_DIM]);
        let fsl = FixedSizeListArray::new(
            small_vector_item_field(),
            SMALL_VECTOR_DIM as i32,
            Arc::new(flat),
            None,
        );
        let batch = RecordBatch::try_new(
            small_vector_schema(),
            vec![
                Arc::new(titles) as Arc<dyn Array>,
                Arc::new(fsl) as Arc<dyn Array>,
            ],
        )
        .expect("batch");
        let mut w = st.writer().expect("writer");
        w.append(&batch).expect("append");
        w.commit().expect("commit");
    }

    /// A stale repack upload pin in the slow-CAS pending state must not
    /// brick the drain: the checkpoint loader recognizes the foreign schema
    /// and ignores it (pre-fix this failed with a checkpoint decode error).
    #[test]
    fn drain_tolerates_foreign_repack_pin() {
        const ROWS: usize = 4;
        let dir = TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let st = Supertable::create(small_vector_options(storage)).expect("create");
        append_small_vector_rows(&st, ROWS);

        // Plant a foreign (repack-schema) pin, as an aborted repack would
        // leave behind.
        let hidden = st.vector_index_table().expect("hidden index").clone();
        let metadata = serde_json::to_vec(&serde_json::json!({
            "schema": REPACK_CHECKPOINT_SCHEMA
        }))
        .expect("pin metadata");
        hidden
            .block_on_query(stamp_slow_vector_state(
                hidden.inner(),
                false,
                Some(PendingDrainState {
                    metadata,
                    entries: Vec::new(),
                }),
            ))
            .expect("plant foreign pin");

        // The drain must ignore the pin and proceed (its own checkpoint
        // stamp then supersedes it, releasing any pinned orphans).
        st.drain_vectors_to_cells_sync()
            .expect("drain proceeds past a foreign repack pin");
    }

    /// The reverse direction of the pin/checkpoint coexistence: a split
    /// whose pin stamp finds a stale DRAIN checkpoint in the pending slot
    /// replaces it (with a warning) and proceeds — inside optimize the
    /// drain phase precedes the split pass, so a surviving drain pin is
    /// unconsumable by construction.
    #[test]
    fn split_pin_replaces_stale_drain_checkpoint() {
        const ROWS: usize = 6;
        let dir = TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let st = Supertable::create(small_vector_options(storage)).expect("create");
        append_small_vector_rows(&st, ROWS);
        st.drain_vectors_to_cells_sync().expect("drain to cells");

        let hidden = st
            .reader()
            .expect("reader")
            .vector_index_table()
            .expect("hidden index")
            .clone();
        // Plant a stale DRAIN-schema checkpoint, as a crashed drain would
        // leave behind if the next drain had nothing to resume.
        let metadata = serde_json::to_vec(&serde_json::json!({
            "schema": DRAIN_CHECKPOINT_SCHEMA
        }))
        .expect("pin metadata");
        hidden
            .block_on_query(stamp_slow_vector_state(
                hidden.inner(),
                false,
                Some(PendingDrainState {
                    metadata,
                    entries: Vec::new(),
                }),
            ))
            .expect("plant stale drain checkpoint");

        let split_cell = match hidden
            .reader()
            .expect("reader")
            .manifest()
            .get_partition_strategy()
        {
            PartitionStrategy::VectorCell { clusters, .. } => (0..clusters.n_cent)
                .max_by_key(|&c| clusters.counts.get(c as usize).copied().unwrap_or(0))
                .expect("cell"),
            other => panic!("not VectorCell: {other:?}"),
        };
        let outcome = hidden
            .block_on_query(split_overflow_cell(hidden.inner().clone(), split_cell, 0.0))
            .expect("split proceeds over the stale drain checkpoint");
        assert!(outcome.is_some(), "split must commit");
    }

    /// A long drain loads the hidden table's manifest once, at its start, and
    /// stamps its checkpoint hours later. Any commit in between moves the
    /// pointer past that view. The stamp must reload and publish, not fail
    /// with write contention on its first try.
    #[test]
    fn slow_state_stamp_reloads_a_view_behind_the_pointer() {
        const ROWS: usize = 4;
        let dir = TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let st = Supertable::create(small_vector_options(Arc::clone(&storage))).expect("create");
        append_small_vector_rows(&st, ROWS);

        // This handle's view of the hidden table is taken now and kept, as a
        // drain keeps its view across its whole build.
        let hidden = st.vector_index_table().expect("hidden index").clone();
        let pin = |step: u32| PendingDrainState {
            metadata: serde_json::to_vec(&serde_json::json!({ "step": step }))
                .expect("pin metadata"),
            entries: Vec::new(),
        };

        // Another process opens the table and stamps the same hidden table,
        // moving its pointer.
        let other = Supertable::open(small_vector_options(Arc::clone(&storage))).expect("open");
        let other_hidden = other.vector_index_table().expect("hidden index").clone();
        other_hidden
            .block_on_query(stamp_slow_vector_state(
                other_hidden.inner(),
                false,
                Some(pin(1)),
            ))
            .expect("the other stamp publishes");
        let moved_to = other_hidden.inner().manifest.load_full().get_manifest_id();
        assert!(
            hidden.inner().manifest.load_full().get_manifest_id() < moved_to,
            "precondition: this handle's view is behind the pointer"
        );

        hidden
            .block_on_query(stamp_slow_vector_state(hidden.inner(), false, Some(pin(2))))
            .expect("a view behind the pointer reloads and publishes");
        assert!(
            hidden.inner().manifest.load_full().get_manifest_id() > moved_to,
            "the stamp published on top of the other stamp"
        );
        let manifest = hidden.inner().manifest.load_full();
        let (uri, hash) = manifest
            .slow_vector_state_blob()
            .expect("hidden manifest carries a slow-state ref");
        let hidden_storage = hidden
            .inner()
            .options
            .storage
            .clone()
            .expect("hidden table has storage");
        let state = hidden
            .block_on_query(slow_vector_state::load_full_state(
                hidden_storage.as_ref(),
                None,
                uri,
                &hash,
                &LegacyNames::none(),
            ))
            .expect("slow state loads");
        assert_eq!(
            state.pending_drain.expect("pin is kept").metadata,
            pin(2).metadata,
            "this stamp's pin is the one published"
        );
    }

    /// Directly exercises the over-cap cell split (`split_overflow_cell`). The
    /// normal `optimize` path only reaches it once a cell passes the 500k
    /// `cell_split_doc_cap`; calling the inner routine on a drained cell covers
    /// the extract → split → rebuild → atomic-swap chain without that volume. The
    /// split must add a sub-cell to the grid and lose no doc.
    #[test]
    fn split_overflow_cell_grows_grid_and_preserves_docs() {
        use std::sync::Arc;

        use arrow_array::{Array, FixedSizeListArray, Float32Array, LargeStringArray};
        use arrow_schema::{DataType, Field, Schema};

        use crate::{
            superfile::{
                builder::{FtsConfig, VectorConfig},
                reader::VectorSearchOptions,
                vector::{distance::Metric, rerank_codec::RerankCodec},
            },
            supertable::{manifest::list::PartitionStrategy, writer::split_overflow_cell},
        };

        let dim = 16usize;
        let item_field = Arc::new(Field::new("item", DataType::Float32, true));
        let schema = Arc::new(Schema::new(vec![
            Field::new("title", DataType::LargeUtf8, false),
            Field::new(
                "emb",
                DataType::FixedSizeList(item_field.clone(), dim as i32),
                false,
            ),
        ]));
        let pool = Arc::new(
            rayon::ThreadPoolBuilder::new()
                .num_threads(1)
                .build()
                .expect("pool"),
        );
        let dir = TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let options = SupertableOptions::new(
            schema.clone(),
            vec![FtsConfig::new("title")],
            vec![VectorConfig {
                column: "emb".into(),
                dim,
                rot_seed: 7,
                metric: Metric::Cosine,
                rerank_codec: RerankCodec::Sq8Residual,
                provided_centroids: None,
            }],
        )
        .expect("valid options")
        .with_storage(storage)
        .with_writer_pool(pool);
        let st = Supertable::create(options).expect("create");

        // Identical embeddings route every doc into one global cell; drain them
        // into the hidden per-cell index so a single real cell holds all N.
        const N: usize = 6;
        let titles = LargeStringArray::from((0..N).map(|i| format!("doc-{i}")).collect::<Vec<_>>());
        let flat = Float32Array::from(vec![1.0f32; N * dim]);
        let fsl = FixedSizeListArray::new(item_field.clone(), dim as i32, Arc::new(flat), None);
        let batch = arrow_array::RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(titles) as Arc<dyn Array>,
                Arc::new(fsl) as Arc<dyn Array>,
            ],
        )
        .expect("batch");
        let mut w = st.writer().expect("writer");
        w.append(&batch).expect("append");
        w.commit().expect("commit");
        st.drain_vectors_to_cells_sync().expect("drain to cells");

        let hidden = st
            .reader()
            .expect("reader")
            .vector_index_table()
            .expect("hidden index")
            .clone();

        // The most-populated cell in the hidden grid holds all N docs.
        let (split_cell, n_cent_before, docs_in_cell) = match hidden
            .reader()
            .expect("reader")
            .manifest()
            .get_partition_strategy()
        {
            PartitionStrategy::VectorCell { clusters, .. } => {
                let cell = (0..clusters.n_cent)
                    .max_by_key(|&c| clusters.counts.get(c as usize).copied().unwrap_or(0))
                    .expect("at least one cell");
                (cell, clusters.n_cent, clusters.counts[cell as usize])
            }
            other => panic!("hidden index must be VectorCell after drain, got {other:?}"),
        };
        assert!(docs_in_cell >= 2, "the split cell needs at least two docs");

        // Sanity: the drained docs are retrievable before the split.
        let q = vec![1.0f32; dim];
        let hits_before = st
            .reader()
            .expect("reader")
            .vector_hits("emb", &q, N, VectorSearchOptions::new(), None)
            .expect("pre-split search");
        assert!(!hits_before.is_empty(), "docs retrievable before split");

        // Split the over-cap cell directly (bypasses the 500k cap gate).
        let split_outcome = hidden
            .block_on_query(split_overflow_cell(hidden.inner().clone(), split_cell, 0.0))
            .expect("split");
        assert!(
            split_outcome.is_some(),
            "live rows present, split must commit"
        );

        // The grid gained a sub-cell, and the two sub-cells together account for
        // exactly the live docs (`split_cell` keeps its id; the new cell is
        // appended at the old `n_cent`). Routing-independent — it reads the
        // counts the split re-derives from the actual live rows, which also
        // corrects the pre-split grid count (that count can lag the true total).
        match hidden
            .reader()
            .expect("reader")
            .manifest()
            .get_partition_strategy()
        {
            PartitionStrategy::VectorCell { clusters, .. } => {
                assert_eq!(
                    clusters.n_cent,
                    n_cent_before + 1,
                    "split inserts one sub-centroid into the grid"
                );
                let kept = clusters.counts[split_cell as usize];
                let moved = clusters.counts[n_cent_before as usize];
                assert_eq!(
                    kept + moved,
                    N as u32,
                    "the two sub-cells must account for every live doc"
                );
            }
            other => panic!("still VectorCell after split, got {other:?}"),
        }
    }

    /// A committed cell split ALONE — without the pass-final in-process
    /// `refresh_slow_vector_state` that production maintenance tacks onto the
    /// end of the hidden pass — must leave every doc retrievable, both
    /// in-process and after a reopen from storage. The split's own commit
    /// (`try_commit_attempt` step 2b) publishes the slow-state blob + centroid
    /// section for the post-split membership; if that publication disagrees
    /// with what the refresh composes, a crash between the split commit and
    /// the refresh leaves the table durably under-serving (0 hits from every
    /// cell, including cells the split never touched) with no recovery path —
    /// reopen re-hydrates the broken state and a post-reopen `optimize`
    /// republishes it unchanged. Two populated cells are required to expose
    /// the mismatch.
    #[test]
    fn split_commit_without_refresh_keeps_docs_retrievable() {
        use std::sync::Arc;

        use arrow_array::{Array, FixedSizeListArray, Float32Array, LargeStringArray};
        use arrow_schema::{DataType, Field, Schema};

        use crate::{
            superfile::{
                builder::{FtsConfig, VectorConfig},
                reader::VectorSearchOptions,
                vector::{distance::Metric, rerank_codec::RerankCodec},
            },
            supertable::{manifest::list::PartitionStrategy, writer::split_overflow_cell},
        };

        /// Docs planted per orthogonal direction (two directions → the two
        /// populated cells the repro needs).
        const ROWS_PER_DIRECTION: usize = 8;
        /// Total planted docs.
        const N_TOTAL: usize = 2 * ROWS_PER_DIRECTION;
        /// Probe width covering every cell before and after the split.
        const SPLIT_NPROBE: usize = 64;

        let dim = 16usize;
        let item_field = Arc::new(Field::new("item", DataType::Float32, true));
        let schema = Arc::new(Schema::new(vec![
            Field::new("title", DataType::LargeUtf8, false),
            Field::new(
                "emb",
                DataType::FixedSizeList(item_field.clone(), dim as i32),
                false,
            ),
        ]));
        let dir = TempDir::new().expect("tempdir");
        let make_options = || {
            let pool = Arc::new(
                rayon::ThreadPoolBuilder::new()
                    .num_threads(1)
                    .build()
                    .expect("pool"),
            );
            let storage: Arc<dyn StorageProvider> =
                Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
            SupertableOptions::new(
                schema.clone(),
                vec![FtsConfig::new("title")],
                vec![VectorConfig {
                    column: "emb".into(),
                    dim,
                    rot_seed: 7,
                    metric: Metric::Cosine,
                    rerank_codec: RerankCodec::Sq8Residual,
                    provided_centroids: None,
                }],
            )
            .expect("valid options")
            .with_storage(storage)
            .with_writer_pool(pool)
        };
        let st = Supertable::create(make_options()).expect("create");

        // Two orthogonal directions, ROWS_PER_DIRECTION docs each, in ONE
        // commit so the grid trains on both and the drain populates two cells.
        let titles =
            LargeStringArray::from((0..N_TOTAL).map(|i| format!("doc-{i}")).collect::<Vec<_>>());
        let mut vectors = vec![0.0f32; N_TOTAL * dim];
        for i in 0..N_TOTAL {
            vectors[i * dim + i / ROWS_PER_DIRECTION] = 1.0;
        }
        let flat = Float32Array::from(vectors);
        let fsl = FixedSizeListArray::new(item_field.clone(), dim as i32, Arc::new(flat), None);
        let batch = arrow_array::RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(titles) as Arc<dyn Array>,
                Arc::new(fsl) as Arc<dyn Array>,
            ],
        )
        .expect("batch");
        let mut w = st.writer().expect("writer");
        w.append(&batch).expect("append");
        w.commit().expect("commit");
        st.drain_vectors_to_cells_sync().expect("drain to cells");

        let hidden = st
            .reader()
            .expect("reader")
            .vector_index_table()
            .expect("hidden index")
            .clone();

        // Exhaustive-width retrieval per planted direction: with k = N_TOTAL
        // and every cell probed, each query must surface every live doc, so
        // the count reads as true retrievability rather than ranking.
        let live_hit_count = |table: &Supertable, direction: usize| {
            let mut q = vec![0.0f32; dim];
            q[direction] = 1.0;
            table
                .reader()
                .expect("reader")
                .vector_hits(
                    "emb",
                    &q,
                    N_TOTAL,
                    VectorSearchOptions::new().with_nprobe(SPLIT_NPROBE),
                    None,
                )
                .expect("vector search")
                .len()
        };
        for direction in 0..2 {
            assert_eq!(
                live_hit_count(&st, direction),
                N_TOTAL,
                "all docs resolve before the split (direction {direction})"
            );
        }

        let split_cell = match hidden
            .reader()
            .expect("reader")
            .manifest()
            .get_partition_strategy()
        {
            PartitionStrategy::VectorCell { clusters, .. } => (0..clusters.n_cent)
                .max_by_key(|&c| clusters.counts.get(c as usize).copied().unwrap_or(0))
                .expect("a populated cell"),
            other => panic!("hidden must be VectorCell after drain, got {other:?}"),
        };

        hidden
            .block_on_query(split_overflow_cell(hidden.inner().clone(), split_cell, 0.0))
            .expect("split")
            .expect("live rows present, split commits");

        // Deliberately NO refresh_slow_vector_state here: the split commit's
        // own slow-state publication is the durable state a crash right after
        // the commit leaves behind, and it must serve on its own.
        for direction in 0..2 {
            assert_eq!(
                live_hit_count(&st, direction),
                N_TOTAL,
                "all docs resolve after the split commit alone (direction {direction})"
            );
        }

        // The same durable state must serve a fresh process: reopen from
        // storage and retrieve every doc again.
        drop(hidden);
        drop(st);
        let reopened = Supertable::open(make_options()).expect("reopen");
        for direction in 0..2 {
            assert_eq!(
                live_hit_count(&reopened, direction),
                N_TOTAL,
                "all docs resolve after reopen from post-split state (direction {direction})"
            );
        }
    }

    /// Regression for the stale-probe-law path: (1) a clean drain stamps
    /// BOTH laws — probe width and fine depth — into the manifest routing
    /// (fine depth is what a flat `fine_nprobe_floor` regressed at 10M:
    /// post-drain 0.982 at floor 4 vs 0.996 at 8); (2) after a geometry
    /// change (cell split), `recalibrate_probe_laws` re-measures from
    /// stored bytes and restamps: width REPLACEs (fresh full-table
    /// measurement is authoritative, must be able to narrow), fine depth
    /// and rerank MAX-MERGE (never shallowed below a certified stamp),
    /// and a point the fresh sample cannot support keeps its previous
    /// value under both rules.
    #[test]
    fn drain_stamps_both_laws_and_recalibration_restamps_after_split() {
        use std::sync::Arc;

        use arrow_array::{Array, FixedSizeListArray, Float32Array, LargeStringArray};
        use arrow_schema::{DataType, Field, Schema};

        use crate::{
            superfile::{
                builder::{FtsConfig, VectorConfig},
                vector::{distance::Metric, rerank_codec::RerankCodec},
            },
            supertable::{
                manifest::list::PartitionStrategy,
                writer::{
                    CommitListMetadata, persist_commit_async, recalibrate_probe_laws,
                    split_overflow_cell,
                },
            },
        };

        let dim = 16usize;
        let item_field = Arc::new(Field::new("item", DataType::Float32, true));
        let schema = Arc::new(Schema::new(vec![
            Field::new("title", DataType::LargeUtf8, false),
            Field::new(
                "emb",
                DataType::FixedSizeList(item_field.clone(), dim as i32),
                false,
            ),
        ]));
        let pool = Arc::new(
            rayon::ThreadPoolBuilder::new()
                .num_threads(1)
                .build()
                .expect("pool"),
        );
        let dir = TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let options = SupertableOptions::new(
            schema.clone(),
            vec![FtsConfig::new("title")],
            vec![VectorConfig {
                column: "emb".into(),
                dim,
                rot_seed: 7,
                metric: Metric::Cosine,
                rerank_codec: RerankCodec::Sq8Residual,
                provided_centroids: None,
            }],
        )
        .expect("valid options")
        .with_storage(Arc::clone(&storage))
        .with_writer_pool(pool);
        let st = Supertable::create(options).expect("create");

        // Identical embeddings route every doc into one global cell, so the
        // drain calibrates over one populated cell and the later split has a
        // cell to cut.
        const N: usize = 6;
        let titles = LargeStringArray::from((0..N).map(|i| format!("doc-{i}")).collect::<Vec<_>>());
        let flat = Float32Array::from(vec![1.0f32; N * dim]);
        let fsl = FixedSizeListArray::new(item_field.clone(), dim as i32, Arc::new(flat), None);
        let batch = arrow_array::RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(titles) as Arc<dyn Array>,
                Arc::new(fsl) as Arc<dyn Array>,
            ],
        )
        .expect("batch");
        let mut w = st.writer().expect("writer");
        w.append(&batch).expect("append");
        w.commit().expect("commit");
        st.drain_vectors_to_cells_sync().expect("drain to cells");

        let hidden = st
            .reader()
            .expect("reader")
            .vector_index_table()
            .expect("hidden index")
            .clone();

        // (1) The clean drain stamped both laws. Six identical rows support
        // the k=1 and k=10 points (5 non-self candidates each), so both laws
        // must be nonzero there; the fine depth comes from the post-pack
        // shard observation.
        let read_strategy = |hidden: &Supertable| match hidden
            .reader()
            .expect("reader")
            .manifest()
            .get_partition_strategy()
        {
            PartitionStrategy::VectorCell {
                clusters,
                column,
                routing,
            } => (clusters, column, routing),
            other => panic!("hidden index must be VectorCell, got {other:?}"),
        };
        let (_, _, routing) = read_strategy(&hidden);
        assert!(
            routing.width_for_k[0] > 0,
            "drain must stamp the width law, got {:?}",
            routing.width_for_k
        );
        assert!(
            routing.fine_for_k[0] > 0,
            "drain must stamp the fine-depth law, got {:?}",
            routing.fine_for_k
        );
        assert!(
            routing.rerank_for_k[0] > 0,
            "drain must stamp the rerank law, got {:?}",
            routing.rerank_for_k
        );

        // Split the populated cell: the stamped law now describes a grid
        // that no longer exists (the split swap ports routing verbatim).
        let (clusters, _, _) = read_strategy(&hidden);
        let split_cell = (0..clusters.n_cent)
            .max_by_key(|&c| clusters.counts.get(c as usize).copied().unwrap_or(0))
            .expect("at least one cell");
        hidden
            .block_on_query(split_overflow_cell(hidden.inner().clone(), split_cell, 0.0))
            .expect("split")
            .expect("live rows present, split must commit");

        // Plant a stale law as an old-geometry stamp would carry: an
        // over-wide width, a deeper-than-measurable fine point at k=1, and
        // no rerank. Six rows cannot support k=100/1000, so the fresh
        // measurement is 0 there and those planted points must survive the
        // restamp; the deep fine point must survive too (fine max-merges —
        // a fresh sample must never shallow a certified depth), while the
        // over-wide width must be REPLACED by the fresh measurement.
        const STALE_WIDTH: u32 = 33;
        const STALE_FINE: u32 = 9;
        let (clusters, column, mut planted) = read_strategy(&hidden);
        planted.width_for_k = [STALE_WIDTH; 4];
        planted.fine_for_k = [STALE_FINE, 0, 0, 0];
        planted.rerank_for_k = [0; 4];
        let list_metadata = CommitListMetadata {
            partition_strategy: Some(PartitionStrategy::VectorCell {
                column,
                clusters,
                routing: planted,
            }),
            drained_ranges: None,
            global_vector_index: None,
            superseded_cells_additions: None,
            tombstone_stamps: None,
            split_checks_additions: None,
            graph_ref: None,
            schema: None,
            expected_schema_id: None,
            built_schema: None,
            bootstrap_grid: false,
            idempotency_token: None,
            mark_mutation_tokens: false,
            rival_publish: None,
            stamped_rows: Vec::new(),
        };
        let no_removals = Vec::new();
        // The hidden table's own scoped provider — its pointer file, not the
        // user table's, is the CAS target.
        let hidden_storage = hidden
            .inner()
            .options
            .storage
            .clone()
            .expect("hidden table has storage");
        let planted_manifest = hidden
            .block_on_query(persist_commit_async(
                hidden.inner(),
                hidden_storage,
                Vec::new(),
                &no_removals,
                Vec::new(),
                Vec::new(),
                list_metadata,
                Vec::new(),
            ))
            .expect("plant stale law");
        hidden.inner().manifest.store(planted_manifest);

        // (2) Recalibration re-measures both laws over the post-split grid
        // from stored bytes and stamps the difference.
        let stamped = hidden
            .block_on_query(recalibrate_probe_laws(hidden.inner()))
            .expect("recalibrate");
        assert!(stamped, "a stale law over a changed grid must restamp");
        let (clusters, _, routing) = read_strategy(&hidden);
        assert!(
            routing.width_for_k[0] >= 1 && routing.width_for_k[0] <= clusters.n_cent,
            "k=1 width re-measured within the live grid, got {:?}",
            routing.width_for_k
        );
        assert!(
            routing.width_for_k[0] < STALE_WIDTH,
            "measured points replace the stale value, got {:?}",
            routing.width_for_k
        );
        // The distinguishing max-merge check: the fresh sample DOES measure
        // fine depth at k=1 (a 1-2 on this tiny grid), so a REPLACE rule
        // would stamp that shallow value — only max-merge keeps the deeper
        // certified 9. (Fresh stamping from zero is evidenced by the rerank
        // law below; end-to-end fine restamping by the recall-guard test in
        // `query::vector::tests`.)
        assert_eq!(
            routing.fine_for_k[0], STALE_FINE,
            "fine depth max-merges: recalibration must never shallow a \
             stamp a previous measurement certified, got {:?}",
            routing.fine_for_k
        );
        assert!(
            routing.rerank_for_k[0] > 0,
            "recalibration must stamp the rerank law, got {:?}",
            routing.rerank_for_k
        );
        assert_eq!(
            routing.width_for_k[3], STALE_WIDTH,
            "a point the sample cannot support keeps its previous value"
        );
    }

    /// Recalibration over a heavily tombstoned table, twice. (1) The query
    /// sampler lays its strides over PHYSICAL (tombstone-inclusive) counts
    /// but loads live-only rows — regression for the biased-sample review
    /// finding: the old clamp collapsed every tail pick onto the last live
    /// row, so a 10-live-of-50 cell filled the sample with one
    /// neighborhood. With most rows deleted the pass must still measure
    /// and stamp usable laws from the spread live sample. (2) Immediately
    /// recalibrating again re-measures identical laws against an unchanged
    /// grid and must return `false` — no empty stamp commit.
    #[test]
    fn recalibration_samples_live_rows_and_is_idempotent() {
        use std::sync::Arc;

        use arrow_array::{Array, FixedSizeListArray, Float32Array, LargeStringArray};
        use arrow_schema::{DataType, Field, Schema};
        use datafusion::prelude::{col, lit};

        use crate::{
            superfile::{
                builder::{FtsConfig, VectorConfig},
                vector::{distance::Metric, rerank_codec::RerankCodec},
            },
            supertable::{
                manifest::list::PartitionStrategy,
                writer::{CommitListMetadata, persist_commit_async, recalibrate_probe_laws},
            },
        };

        let dim = 16usize;
        let item_field = Arc::new(Field::new("item", DataType::Float32, true));
        let schema = Arc::new(Schema::new(vec![
            Field::new("title", DataType::LargeUtf8, false),
            Field::new(
                "emb",
                DataType::FixedSizeList(item_field.clone(), dim as i32),
                false,
            ),
        ]));
        let pool = Arc::new(
            rayon::ThreadPoolBuilder::new()
                .num_threads(1)
                .build()
                .expect("pool"),
        );
        let dir = TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let options = SupertableOptions::new(
            schema.clone(),
            vec![FtsConfig::new("title")],
            vec![VectorConfig {
                column: "emb".into(),
                dim,
                rot_seed: 7,
                metric: Metric::Cosine,
                rerank_codec: RerankCodec::Sq8Residual,
                provided_centroids: None,
            }],
        )
        .expect("valid options")
        .with_storage(Arc::clone(&storage))
        .with_writer_pool(pool);
        let st = Supertable::create(options).expect("create");

        // 48 identical embeddings (one populated cell); most rows carry the
        // doomed title so the delete leaves the cell heavily tombstoned:
        // 8 live of 48 physical.
        const N: usize = 48;
        const N_LIVE: usize = 8;
        let titles = LargeStringArray::from(
            (0..N)
                .map(|i| {
                    if i < N_LIVE {
                        format!("keep-{i}")
                    } else {
                        "dropme".to_string()
                    }
                })
                .collect::<Vec<_>>(),
        );
        let flat = Float32Array::from(vec![1.0f32; N * dim]);
        let fsl = FixedSizeListArray::new(item_field.clone(), dim as i32, Arc::new(flat), None);
        let batch = arrow_array::RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(titles) as Arc<dyn Array>,
                Arc::new(fsl) as Arc<dyn Array>,
            ],
        )
        .expect("batch");
        let mut w = st.writer().expect("writer");
        w.append(&batch).expect("append");
        w.commit().expect("commit");
        drop(w);
        st.drain_vectors_to_cells_sync().expect("drain to cells");

        let stats = st.delete(col("title").eq(lit("dropme"))).expect("delete");
        assert_eq!(
            stats.n_tombstoned() as usize,
            N - N_LIVE,
            "delete must tombstone the doomed rows"
        );

        let hidden = st
            .reader()
            .expect("reader")
            .vector_index_table()
            .expect("hidden index")
            .clone();
        // Plant an over-wide stale width so the first pass has a measurable
        // change to stamp regardless of what the drain calibrated.
        const STALE_WIDTH: u32 = 33;
        let strategy = hidden
            .reader()
            .expect("hidden reader")
            .manifest()
            .get_partition_strategy();
        let PartitionStrategy::VectorCell {
            clusters,
            column,
            routing: mut planted,
        } = strategy
        else {
            panic!("hidden index must be VectorCell");
        };
        planted.width_for_k = [STALE_WIDTH; 4];
        let list_metadata = CommitListMetadata {
            partition_strategy: Some(PartitionStrategy::VectorCell {
                column,
                clusters,
                routing: planted,
            }),
            drained_ranges: None,
            global_vector_index: None,
            superseded_cells_additions: None,
            tombstone_stamps: None,
            split_checks_additions: None,
            graph_ref: None,
            schema: None,
            expected_schema_id: None,
            built_schema: None,
            bootstrap_grid: false,
            idempotency_token: None,
            mark_mutation_tokens: false,
            rival_publish: None,
            stamped_rows: Vec::new(),
        };
        let no_removals = Vec::new();
        let hidden_storage = hidden
            .inner()
            .options
            .storage
            .clone()
            .expect("hidden table has storage");
        let planted_manifest = hidden
            .block_on_query(persist_commit_async(
                hidden.inner(),
                hidden_storage,
                Vec::new(),
                &no_removals,
                Vec::new(),
                Vec::new(),
                list_metadata,
                Vec::new(),
            ))
            .expect("plant stale law");
        hidden.inner().manifest.store(planted_manifest);

        // (1) Heavily tombstoned recalibration measures from the live rows.
        let stamped = hidden
            .block_on_query(recalibrate_probe_laws(hidden.inner()))
            .expect("recalibrate over tombstones");
        assert!(stamped, "the planted stale width must restamp");
        let strategy = hidden
            .reader()
            .expect("hidden reader")
            .manifest()
            .get_partition_strategy();
        let PartitionStrategy::VectorCell { routing, .. } = strategy else {
            panic!("hidden index must stay VectorCell");
        };
        assert!(
            routing.width_for_k[0] >= 1 && routing.width_for_k[0] < STALE_WIDTH,
            "live-sample measurement replaces the stale width, got {:?}",
            routing.width_for_k
        );

        // (2) Nothing changed since — the repeat pass must decline to stamp.
        let restamped = hidden
            .block_on_query(recalibrate_probe_laws(hidden.inner()))
            .expect("repeat recalibrate");
        assert!(
            !restamped,
            "an unchanged grid re-measures identical laws — no empty stamp commit"
        );

        // (3) A never-calibrated grid is left alone: zero the width law and
        // recalibration must decline — the drain gate is the calibration
        // entry point; this pass only refreshes an existing law.
        let strategy = hidden
            .reader()
            .expect("hidden reader")
            .manifest()
            .get_partition_strategy();
        let PartitionStrategy::VectorCell {
            clusters,
            column,
            routing: mut zeroed,
        } = strategy
        else {
            panic!("hidden index must stay VectorCell");
        };
        zeroed.width_for_k = [0; 4];
        let zero_metadata = CommitListMetadata {
            partition_strategy: Some(PartitionStrategy::VectorCell {
                column,
                clusters,
                routing: zeroed,
            }),
            drained_ranges: None,
            global_vector_index: None,
            superseded_cells_additions: None,
            tombstone_stamps: None,
            split_checks_additions: None,
            graph_ref: None,
            schema: None,
            expected_schema_id: None,
            built_schema: None,
            bootstrap_grid: false,
            idempotency_token: None,
            mark_mutation_tokens: false,
            rival_publish: None,
            stamped_rows: Vec::new(),
        };
        let zero_manifest = hidden
            .block_on_query(persist_commit_async(
                hidden.inner(),
                hidden
                    .inner()
                    .options
                    .storage
                    .clone()
                    .expect("hidden table has storage"),
                Vec::new(),
                &no_removals,
                Vec::new(),
                Vec::new(),
                zero_metadata,
                Vec::new(),
            ))
            .expect("plant zero law");
        hidden.inner().manifest.store(zero_manifest);
        let stamped = hidden
            .block_on_query(recalibrate_probe_laws(hidden.inner()))
            .expect("recalibrate on an uncalibrated grid is a clean no-op");
        assert!(
            !stamped,
            "an all-zero width law must not trigger calibration"
        );
    }

    /// The width law planted by [`plant_stale_width_law`]: wider than any
    /// small test table needs, so a recalibration that runs replaces it.
    const STALE_WIDTH: u32 = 33;

    /// The width law `hidden` stamps.
    fn width_law(hidden: &Supertable) -> [u32; 4] {
        match hidden
            .reader()
            .expect("hidden reader")
            .manifest()
            .get_partition_strategy()
        {
            PartitionStrategy::VectorCell { routing, .. } => routing.width_for_k,
            other => panic!("hidden index must be VectorCell, got {other:?}"),
        }
    }

    /// Stamp [`STALE_WIDTH`] as `hidden`'s width law, so a recalibration
    /// that runs has a change to stamp.
    fn plant_stale_width_law(hidden: &Supertable) {
        let PartitionStrategy::VectorCell {
            clusters,
            column,
            routing: mut planted,
        } = hidden
            .reader()
            .expect("hidden reader")
            .manifest()
            .get_partition_strategy()
        else {
            panic!("hidden index must be VectorCell");
        };
        planted.width_for_k = [STALE_WIDTH; 4];
        // As if the laws were just measured over every row, so growth does
        // not ask for a recalibration.
        planted.last_recal_rows = hidden
            .reader()
            .expect("hidden reader")
            .manifest()
            .n_docs_total();
        let list_metadata = CommitListMetadata {
            partition_strategy: Some(PartitionStrategy::VectorCell {
                column,
                clusters,
                routing: planted,
            }),
            ..CommitListMetadata::empty()
        };
        let planted_manifest = hidden
            .block_on_query(persist_commit_async(
                hidden.inner(),
                hidden
                    .inner()
                    .options
                    .storage
                    .clone()
                    .expect("hidden table has storage"),
                Vec::new(),
                &[],
                Vec::new(),
                Vec::new(),
                list_metadata,
                Vec::new(),
            ))
            .expect("plant stale law");
        hidden.inner().manifest.store(planted_manifest);
        assert_eq!(width_law(hidden), [STALE_WIDTH; 4]);
    }

    /// A recalibration whose decoded rows the connection budget cannot hold
    /// does not run: it stamps nothing and the stamped law stays as it was.
    /// Once the budget has room, the same pass stamps.
    #[test]
    fn recalibration_the_budget_refuses_keeps_the_stamped_law() {
        use crate::supertable::writer::recalibrate_probe_laws;

        /// Rows of the one cell.
        const N: usize = 48;
        let dir = TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let budget = ConnectionMemoryBudget::with_limit(HIDDEN_TEST_BUDGET);
        let (_st, hidden) = drained_axis_table(storage, Arc::clone(&budget), &[vec![0; N]]);
        plant_stale_width_law(&hidden);
        assert!(
            Arc::ptr_eq(&budget, &hidden.inner().options.connection_memory_budget),
            "the hidden index draws on its table's budget"
        );

        let held = budget
            .try_reserve(budget.remaining().expect("a bounded budget") - HIDDEN_TEST_LEFT_FREE)
            .expect("hold all but a few bytes");
        let stamped = hidden
            .block_on_query(recalibrate_probe_laws(hidden.inner()))
            .expect("a refused recalibration is not an error");
        assert!(!stamped, "a refused pass stamps nothing");
        assert_eq!(
            width_law(&hidden),
            [STALE_WIDTH; 4],
            "the stamped law stays"
        );
        assert_eq!(hidden.recalibrations_refused(), 1, "the refusal is counted");

        drop(held);
        let stamped = hidden
            .block_on_query(recalibrate_probe_laws(hidden.inner()))
            .expect("recalibrate with room");
        assert!(stamped, "with room, the pass stamps");
        assert_eq!(
            hidden.recalibrations_refused(),
            1,
            "a pass that runs is not"
        );
        assert!(
            width_law(&hidden)[0] < STALE_WIDTH,
            "the measured width replaces the stale one, got {:?}",
            width_law(&hidden)
        );
    }

    /// A recalibration the budget refused is owed: the next optimize runs one
    /// even when nothing else asks for it, and stamps; while none is owed and
    /// nothing changed, an optimize leaves the laws alone.
    #[test]
    fn a_refused_recalibration_reruns_on_the_next_optimize() {
        use crate::supertable::writer::recalibrate_probe_laws;

        /// Rows of the one cell.
        const N: usize = 48;
        let dir = TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let budget = ConnectionMemoryBudget::with_limit(HIDDEN_TEST_BUDGET);
        let (st, hidden) = drained_axis_table(storage, Arc::clone(&budget), &[vec![0; N]]);
        plant_stale_width_law(&hidden);

        st.optimize(&OptimizeOptions::default()).expect("optimize");
        assert_eq!(
            width_law(&hidden),
            [STALE_WIDTH; 4],
            "with nothing changed and nothing owed, the laws stay"
        );

        let held = budget
            .try_reserve(budget.remaining().expect("a bounded budget") - HIDDEN_TEST_LEFT_FREE)
            .expect("hold all but a few bytes");
        let stamped = hidden
            .block_on_query(recalibrate_probe_laws(hidden.inner()))
            .expect("a refused recalibration is not an error");
        drop(held);
        assert!(!stamped, "refused");
        assert_eq!(width_law(&hidden), [STALE_WIDTH; 4]);

        st.optimize(&OptimizeOptions::default()).expect("optimize");
        assert!(
            width_law(&hidden)[0] < STALE_WIDTH,
            "the owed recalibration ran and stamped, got {:?}",
            width_law(&hidden)
        );
        assert_eq!(hidden.recalibrations_refused(), 1);
    }

    /// Dimension of the hidden-index split and recalibration tests' vectors.
    const HIDDEN_TEST_DIM: usize = 16;
    /// Bytes a budget-refusal test leaves free: less than one decoded row.
    const HIDDEN_TEST_LEFT_FREE: usize = 64;
    /// Limit of the budget the hidden-index tests draw on.
    const HIDDEN_TEST_BUDGET: u64 = 1 << 30;

    /// A table over `storage` with an `emb` column of [`HIDDEN_TEST_DIM`] and
    /// a one-thread writer pool, drawing on `budget`, whose `commits` (each
    /// the axis every one of its rows points along) are appended and drained
    /// one commit at a time; with its hidden vector-index table.
    fn drained_axis_table(
        storage: Arc<dyn StorageProvider>,
        budget: Arc<ConnectionMemoryBudget>,
        commits: &[Vec<usize>],
    ) -> (Supertable, Arc<Supertable>) {
        let dim = HIDDEN_TEST_DIM;
        let item_field = Arc::new(Field::new("item", DataType::Float32, true));
        let schema = Arc::new(Schema::new(vec![
            Field::new("title", DataType::LargeUtf8, false),
            Field::new(
                "emb",
                DataType::FixedSizeList(item_field.clone(), dim as i32),
                false,
            ),
        ]));
        let pool = Arc::new(
            rayon::ThreadPoolBuilder::new()
                .num_threads(1)
                .build()
                .expect("pool"),
        );
        let mut options = SupertableOptions::new(
            schema.clone(),
            vec![FtsConfig::new("title")],
            vec![VectorConfig {
                column: "emb".into(),
                dim,
                rot_seed: 7,
                metric: Metric::Cosine,
                rerank_codec: RerankCodec::Sq8Residual,
                provided_centroids: None,
            }],
        )
        .expect("valid options")
        .with_storage(storage)
        .with_writer_pool(pool);
        options.connection_memory_budget = budget;
        let st = Supertable::create(options).expect("create");
        let mut next = 0usize;
        for axes in commits {
            let titles = LargeStringArray::from(
                (next..next + axes.len())
                    .map(|i| format!("doc-{i}"))
                    .collect::<Vec<_>>(),
            );
            next += axes.len();
            let mut flat = vec![0.0f32; axes.len() * dim];
            for (row, &axis) in axes.iter().enumerate() {
                flat[row * dim + axis] = 1.0;
            }
            let fsl = FixedSizeListArray::new(
                item_field.clone(),
                dim as i32,
                Arc::new(Float32Array::from(flat)),
                None,
            );
            let batch = RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(titles) as Arc<dyn Array>,
                    Arc::new(fsl) as Arc<dyn Array>,
                ],
            )
            .expect("batch");
            let mut w = st.writer().expect("writer");
            w.append(&batch).expect("append");
            w.commit().expect("commit");
            drop(w);
            st.drain_vectors_to_cells_sync().expect("drain to cells");
        }
        let hidden = st
            .reader()
            .expect("reader")
            .vector_index_table()
            .expect("hidden index")
            .clone();
        (st, hidden)
    }

    /// The populated cells of `hidden`, with their rows, and the superfiles
    /// holding each.
    fn hidden_cells(
        hidden: &Supertable,
    ) -> (Vec<(u32, u64)>, HashMap<u32, Vec<Arc<SuperfileEntry>>>) {
        let manifest = Arc::clone(hidden.reader().expect("reader").manifest());
        let (counts, parents) = hidden
            .block_on_query(scan_cell_parents(hidden.inner(), &manifest, None))
            .expect("cell index scan");
        let mut cells: Vec<(u32, u64)> = counts.into_iter().filter(|&(_, n)| n > 0).collect();
        cells.sort_unstable();
        (cells, parents)
    }

    /// A cell whose rows sit in two parents, read over storage that maps no
    /// file (as object storage does), is split streamed: each parent read a
    /// few rows at a time through ranged reads, its sample replacing rows as
    /// a large cell's does, every row landing in one child within the
    /// split's room, and every parent superseded.
    #[test]
    fn a_streamed_split_reads_two_parents_in_pieces_from_object_storage() {
        use crate::supertable::{opann::cell_split_doc_cap, writer::split_repack_bulk};

        /// Rows per axis in each of the two commits.
        const PER_AXIS: usize = 12;
        let dir = TempDir::new().expect("tempdir");
        let local: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let storage: Arc<dyn StorageProvider> = FaultStorage::wrap(local);
        assert!(storage.local_path("").is_none(), "no file is mapped");
        let commit: Vec<usize> = (0..2 * PER_AXIS)
            .map(|row| usize::from(row >= PER_AXIS))
            .collect();
        let (_st, hidden) = drained_axis_table(
            storage,
            ConnectionMemoryBudget::with_limit(HIDDEN_TEST_BUDGET),
            &[commit.clone(), commit],
        );
        let (cells, parents_by_cell) = hidden_cells(&hidden);
        assert!(cells.len() >= 2, "two axes drain into two cells: {cells:?}");
        for (cell, rows) in &cells {
            assert!(
                parents_by_cell[cell].len() >= 2,
                "cell {cell} sits in two drained superfiles"
            );
            assert_eq!(*rows, 2 * PER_AXIS as u64);
        }
        let manifest_before = Arc::clone(hidden.reader().expect("reader").manifest());
        hidden
            .inner()
            .options
            .streams_cell_splits
            .store(true, Ordering::Relaxed);
        let outcome = hidden
            .block_on_query(split_repack_bulk(
                hidden.inner(),
                &manifest_before,
                cells.clone(),
                0.0,
                &parents_by_cell,
            ))
            .expect("bulk repack");
        assert!(outcome.deferred.is_empty(), "nothing is deferred");
        for (cell, result) in &outcome.per_cell {
            let children = result
                .as_ref()
                .unwrap_or_else(|| panic!("cell {cell} must split"));
            let rows = cells.iter().find(|(c, _)| c == cell).map_or(0, |(_, n)| *n);
            assert_eq!(
                children.iter().map(|(_, n)| *n).sum::<u64>(),
                rows,
                "cell {cell}'s children hold every row once"
            );
            let room = rows.div_ceil(rows.div_ceil(cell_split_doc_cap().max(1)).max(2));
            assert!(
                children.iter().all(|(_, n)| *n <= room),
                "cell {cell}: a child past the room {room}: {children:?}"
            );
        }
        let manifest = Arc::clone(hidden.reader().expect("reader").manifest());
        let superseded = manifest
            .get_superseded_cells()
            .expect("the split superseded its parents");
        for (cell, _) in &cells {
            for parent in &parents_by_cell[cell] {
                assert!(
                    superseded
                        .get(&parent.superfile_id)
                        .is_some_and(|cells| cells.contains(cell)),
                    "parent {} of cell {cell} is superseded",
                    parent.superfile_id
                );
            }
        }
    }

    /// A streamed split for which not even two children can have their spill
    /// files open is not run, and reads nothing: the cell is left whole and
    /// deferred, not an error.
    #[test]
    fn a_streamed_split_with_too_many_children_for_its_files_is_deferred() {
        use crate::supertable::writer::split_repack_bulk;

        /// Rows of each of the two cells.
        const PER_AXIS: usize = 12;
        let dir = TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let commit: Vec<usize> = (0..2 * PER_AXIS)
            .map(|row| usize::from(row >= PER_AXIS))
            .collect();
        let (_st, hidden) = drained_axis_table(
            storage,
            ConnectionMemoryBudget::with_limit(HIDDEN_TEST_BUDGET),
            &[commit],
        );
        let (cells, parents_by_cell) = hidden_cells(&hidden);
        let manifest_before = Arc::clone(hidden.reader().expect("reader").manifest());
        hidden
            .inner()
            .options
            .streams_cell_splits
            .store(true, Ordering::Relaxed);
        // Room for one child's two files: any split has at least two.
        hidden
            .inner()
            .options
            .streamed_split_max_open_files
            .store(2, Ordering::Relaxed);
        let outcome = hidden
            .block_on_query(split_repack_bulk(
                hidden.inner(),
                &manifest_before,
                cells.clone(),
                0.0,
                &parents_by_cell,
            ))
            .expect("a split left whole is not an error");
        let mut deferred = outcome.deferred.clone();
        deferred.sort_unstable();
        assert_eq!(
            deferred,
            cells.iter().map(|&(cell, _)| cell).collect::<Vec<_>>(),
            "every cell is deferred"
        );
        assert_eq!(
            hidden.reader().expect("reader").manifest().manifest_id,
            manifest_before.manifest_id,
            "nothing is committed"
        );
    }

    /// A cell whose split the budget refuses even streamed is left whole and
    /// deferred (no verdict), not split unreserved.
    #[test]
    fn a_cell_the_budget_refuses_even_streamed_is_deferred() {
        use crate::supertable::writer::split_repack_bulk;

        /// Rows of the one cell.
        const ROWS: usize = 40;
        let dir = TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let budget = ConnectionMemoryBudget::with_limit(HIDDEN_TEST_BUDGET);
        let (_st, hidden) = drained_axis_table(storage, Arc::clone(&budget), &[vec![0; ROWS]]);
        let (cells, parents_by_cell) = hidden_cells(&hidden);
        let manifest_before = Arc::clone(hidden.reader().expect("reader").manifest());
        let held = budget
            .try_reserve(budget.remaining().expect("a bounded budget") - HIDDEN_TEST_LEFT_FREE)
            .expect("hold all but a few bytes");
        let outcome = hidden
            .block_on_query(split_repack_bulk(
                hidden.inner(),
                &manifest_before,
                cells.clone(),
                0.0,
                &parents_by_cell,
            ))
            .expect("a refused split is not an error");
        drop(held);
        let mut deferred = outcome.deferred.clone();
        deferred.sort_unstable();
        assert_eq!(
            deferred,
            cells.iter().map(|&(cell, _)| cell).collect::<Vec<_>>(),
            "every cell is deferred"
        );
        assert!(
            outcome.per_cell.iter().all(|(_, result)| result.is_none()),
            "nothing is split"
        );
        assert_eq!(
            hidden.reader().expect("reader").manifest().manifest_id,
            manifest_before.manifest_id,
            "nothing is committed"
        );
    }

    /// With the modality trigger on (the default), a cell under the cap is
    /// checked for splitting and, kept whole, gets a verdict so the next
    /// optimize skips it. A cell the budget refuses is left undecided: no
    /// verdict, so the next optimize checks it again; with room it is
    /// checked (its rows are one vector, so it is kept whole) and gets one.
    #[test]
    fn a_cell_the_budget_refuses_gets_no_split_verdict() {
        use crate::supertable::{opann::cell_split_modality_d, writer::split_overflow_cells};

        assert!(
            cell_split_modality_d() > 0.0,
            "the default config splits by modality"
        );
        let rows = usize::try_from(MODALITY_MIN_CELL_DOCS).expect("small") * 2;
        let dir = TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let budget = ConnectionMemoryBudget::with_limit(HIDDEN_TEST_BUDGET);
        let (_st, hidden) = drained_axis_table(storage, Arc::clone(&budget), &[vec![0; rows]]);
        let (cells, _) = hidden_cells(&hidden);
        assert_eq!(cells.len(), 1, "one vector drains into one cell: {cells:?}");
        let cell = cells[0].0;
        let verdict = || {
            hidden
                .reader()
                .expect("reader")
                .manifest()
                .get_split_checks()
                .is_some_and(|checks| checks.contains_key(&cell))
        };
        assert!(!verdict(), "no verdict before a check");

        let held = budget
            .try_reserve(budget.remaining().expect("a bounded budget") - HIDDEN_TEST_LEFT_FREE)
            .expect("hold all but a few bytes");
        hidden
            .block_on_query(split_overflow_cells(Arc::clone(hidden.inner())))
            .expect("a refused split pass is not an error");
        assert!(!verdict(), "a cell the budget refused gets no verdict");
        drop(held);

        hidden
            .block_on_query(split_overflow_cells(Arc::clone(hidden.inner())))
            .expect("split pass with room");
        assert!(
            verdict(),
            "checked with room, the cell kept whole gets a verdict"
        );
        assert_eq!(hidden_cells(&hidden).0, cells, "one vector is not split");
    }

    /// Recalibration with room for one cell's rows at a time, but not for as
    /// many cells as its pool is wide, decodes fewer cells at a time and
    /// stamps, rather than refusing a table no cell of which is large.
    #[test]
    fn recalibration_narrows_its_chunk_to_the_budget() {
        use crate::supertable::writer::{
            maint_pool, materialized_row_bytes, recalibrate_probe_laws,
        };

        /// Axes the rows point along: one cell each.
        const AXES: usize = 4;
        /// Rows per axis.
        const PER_AXIS: usize = 24;
        assert!(
            maint_pool().expect("pool").current_num_threads() > 1,
            "the pool decodes several cells at once"
        );
        let dir = TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let budget = ConnectionMemoryBudget::with_limit(HIDDEN_TEST_BUDGET);
        let commit: Vec<usize> = (0..AXES * PER_AXIS).map(|row| row % AXES).collect();
        let (_st, hidden) = drained_axis_table(storage, Arc::clone(&budget), &[commit]);
        let (cells, parents_by_cell) = hidden_cells(&hidden);
        assert!(
            cells.len() >= 2,
            "the axes drain into several cells: {cells:?}"
        );
        let shared = cells
            .iter()
            .filter(|(cell, _)| parents_by_cell[cell].len() == 1)
            .count();
        assert!(shared >= 2, "several cells share one superfile");
        plant_stale_width_law(&hidden);

        let row_bytes = materialized_row_bytes(HIDDEN_TEST_DIM, RerankCodec::Sq8Residual);
        let largest = cells.iter().map(|&(_, n)| n).max().expect("cells");
        let one_cell = usize::try_from(largest * row_bytes).expect("small");
        let room = budget.remaining().expect("a bounded budget");
        let held = budget
            .try_reserve(room - one_cell)
            .expect("leave room for one cell");
        let stamped = hidden
            .block_on_query(recalibrate_probe_laws(hidden.inner()))
            .expect("recalibrate");
        drop(held);
        assert!(stamped, "room for one cell at a time is enough to stamp");
    }

    /// The derived vector-index table runs the same code as the user table,
    /// so its spans are only distinguishable by the `role` tag threaded
    /// through handle construction. Assert the two handles disagree — a
    /// regression here silently merges both tables into one trace.
    #[test]
    fn hidden_vector_index_handle_carries_the_vector_index_role() {
        let dim = 16usize;
        let item_field = Arc::new(Field::new("item", DataType::Float32, true));
        let schema = Arc::new(Schema::new(vec![Field::new(
            "emb",
            DataType::FixedSizeList(item_field, dim as i32),
            false,
        )]));
        let dir = TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let options = SupertableOptions::new(
            schema,
            vec![],
            vec![VectorConfig {
                column: "emb".into(),
                dim,
                rot_seed: 7,
                metric: Metric::Cosine,
                rerank_codec: RerankCodec::Sq8FixedResidual,
                provided_centroids: None,
            }],
        )
        .expect("valid options")
        .with_storage(storage);

        let st = Supertable::create(options).expect("create");
        assert_eq!(st.role(), TableRole::User);

        let hidden = st
            .reader()
            .expect("reader")
            .vector_index_table()
            .expect("a vector column means a hidden index handle")
            .clone();
        assert_eq!(hidden.role(), TableRole::VectorIndex);
    }

    /// The cleared-law repair, end to end through the PUBLIC `optimize()`:
    /// a table whose stamped width outgrew the rerank calibration pool
    /// serves the constant `rerank_mult` forever if nothing reshapes it
    /// (the reshape-only trigger never fires — the measured vdbb state).
    /// Optimize must now detect the lag, recalibrate with a
    /// geometry-sized pool, and stamp a served rerank law.
    #[test]
    fn optimize_repairs_a_rerank_law_cleared_beyond_its_pool() {
        use std::sync::Arc;

        use arrow_array::{Array, FixedSizeListArray, Float32Array, LargeStringArray};
        use arrow_schema::{DataType, Field, Schema};

        use crate::{
            config::OptimizeOptions,
            superfile::{
                builder::{FtsConfig, VectorConfig},
                vector::{distance::Metric, rerank_codec::RerankCodec},
            },
            supertable::{
                manifest::list::PartitionStrategy,
                opann,
                writer::{CommitListMetadata, persist_commit_async},
            },
        };

        let dim = 16usize;
        let item_field = Arc::new(Field::new("item", DataType::Float32, true));
        let schema = Arc::new(Schema::new(vec![
            Field::new("title", DataType::LargeUtf8, false),
            Field::new(
                "emb",
                DataType::FixedSizeList(item_field.clone(), dim as i32),
                false,
            ),
        ]));
        let pool = Arc::new(
            rayon::ThreadPoolBuilder::new()
                .num_threads(1)
                .build()
                .expect("pool"),
        );
        let dir = TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let options = SupertableOptions::new(
            schema.clone(),
            vec![FtsConfig::new("title")],
            vec![VectorConfig {
                column: "emb".into(),
                dim,
                rot_seed: 7,
                metric: Metric::Cosine,
                rerank_codec: RerankCodec::Sq8Residual,
                provided_centroids: None,
            }],
        )
        .expect("valid options")
        .with_storage(Arc::clone(&storage))
        .with_writer_pool(pool);
        let st = Supertable::create(options).expect("create");

        const N: usize = 6;
        let titles = LargeStringArray::from((0..N).map(|i| format!("doc-{i}")).collect::<Vec<_>>());
        let flat = Float32Array::from(vec![1.0f32; N * dim]);
        let fsl = FixedSizeListArray::new(item_field.clone(), dim as i32, Arc::new(flat), None);
        let batch = arrow_array::RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(titles) as Arc<dyn Array>,
                Arc::new(fsl) as Arc<dyn Array>,
            ],
        )
        .expect("batch");
        let mut w = st.writer().expect("writer");
        w.append(&batch).expect("append");
        w.commit().expect("commit");
        drop(w);
        st.drain_vectors_to_cells_sync().expect("drain to cells");

        let hidden = st
            .reader()
            .expect("reader")
            .vector_index_table()
            .expect("hidden index")
            .clone();
        let read_routing = |hidden: &Supertable| match hidden
            .reader()
            .expect("hidden reader")
            .manifest()
            .get_partition_strategy()
        {
            PartitionStrategy::VectorCell { routing, .. } => routing,
            other => panic!("hidden index must be VectorCell, got {other:?}"),
        };

        // Plant the cleared-law shape at THIS fixture's scale: a width
        // past the recorded pool with rerank zeroed, and a recorded pool
        // below what the grid affords — the same repairable signature as
        // the measured 1M state (widths 79-104 over a 64 pool on a
        // 256-cell grid), shrunk so the fixture stays small. No reshape
        // follows, so only the lag trigger can repair it.
        const STALE_WIDE: u32 = 5;
        /// Recorded pool planted BELOW the grid's achievable pool.
        const PLANTED_POOL: u32 = 2;
        let strategy = hidden
            .reader()
            .expect("hidden reader")
            .manifest()
            .get_partition_strategy();
        let PartitionStrategy::VectorCell {
            clusters,
            column,
            routing: mut planted,
        } = strategy
        else {
            panic!("hidden index must be VectorCell");
        };
        planted.width_for_k = [STALE_WIDE, 0, 0, 0];
        planted.rerank_for_k = [0; 4];
        planted.rerank_pool_cells = [PLANTED_POOL; 4];
        let list_metadata = CommitListMetadata {
            partition_strategy: Some(PartitionStrategy::VectorCell {
                column,
                clusters,
                routing: planted,
            }),
            drained_ranges: None,
            global_vector_index: None,
            superseded_cells_additions: None,
            tombstone_stamps: None,
            split_checks_additions: None,
            graph_ref: None,
            schema: None,
            expected_schema_id: None,
            built_schema: None,
            bootstrap_grid: false,
            idempotency_token: None,
            mark_mutation_tokens: false,
            rival_publish: None,
            stamped_rows: Vec::new(),
        };
        let no_removals = Vec::new();
        let hidden_storage = hidden
            .inner()
            .options
            .storage
            .clone()
            .expect("hidden table has storage");
        let planted_manifest = hidden
            .block_on_query(persist_commit_async(
                hidden.inner(),
                hidden_storage,
                Vec::new(),
                &no_removals,
                Vec::new(),
                Vec::new(),
                list_metadata,
                Vec::new(),
            ))
            .expect("plant cleared law");
        hidden.inner().manifest.store(planted_manifest);
        let achievable = |hidden: &Supertable| {
            let strategy = hidden
                .reader()
                .expect("hidden reader")
                .manifest()
                .get_partition_strategy();
            let PartitionStrategy::VectorCell { clusters, .. } = strategy else {
                panic!("hidden index must be VectorCell");
            };
            opann::rerank_pool_hint(&read_routing(hidden).width_for_k, clusters.n_cent as usize)
                as u32
        };
        assert!(
            read_routing(&hidden).rerank_law_lags_pool(achievable(&hidden)),
            "the planted state must read as lagging"
        );

        st.optimize(&OptimizeOptions::default()).expect("optimize");

        let repaired = read_routing(&hidden);
        assert!(
            !repaired.rerank_law_lags_pool(achievable(&hidden)),
            "optimize must repair the cleared law, got {repaired:?}"
        );
        assert!(
            repaired.rerank_for_k[0] > 0,
            "the repaired law serves a measured budget at a supported k, got {:?}",
            repaired.rerank_for_k
        );
        assert!(
            repaired.width_for_k[0] < STALE_WIDE,
            "recalibration replaced the stale width, got {:?}",
            repaired.width_for_k
        );
    }

    /// The recalibration policy gates the O(N) probe-law sweep without touching
    /// the storage work: with a lagging law planted (the exact state
    /// `optimize_repairs_a_rerank_law_cleared_beyond_its_pool` proves `Auto`
    /// repairs), `Skip` must leave the law lagging, and a following `Force` must
    /// repair it — so the gate defers recalibration on demand and can still be
    /// forced back on.
    #[test]
    fn optimize_recalibrate_policy_skip_defers_and_force_runs() {
        use std::sync::Arc;

        use arrow_array::{Array, FixedSizeListArray, Float32Array, LargeStringArray};
        use arrow_schema::{DataType, Field, Schema};

        use crate::{
            config::{OptimizeOptions, RecalibratePolicy},
            superfile::{
                builder::{FtsConfig, VectorConfig},
                vector::{distance::Metric, rerank_codec::RerankCodec},
            },
            supertable::{
                manifest::list::PartitionStrategy,
                opann,
                writer::{CommitListMetadata, persist_commit_async},
            },
        };

        let dim = 16usize;
        let item_field = Arc::new(Field::new("item", DataType::Float32, true));
        let schema = Arc::new(Schema::new(vec![
            Field::new("title", DataType::LargeUtf8, false),
            Field::new(
                "emb",
                DataType::FixedSizeList(item_field.clone(), dim as i32),
                false,
            ),
        ]));
        let pool = Arc::new(
            rayon::ThreadPoolBuilder::new()
                .num_threads(1)
                .build()
                .expect("pool"),
        );
        let dir = TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let options = SupertableOptions::new(
            schema.clone(),
            vec![FtsConfig::new("title")],
            vec![VectorConfig {
                column: "emb".into(),
                dim,
                rot_seed: 7,
                metric: Metric::Cosine,
                rerank_codec: RerankCodec::Sq8Residual,
                provided_centroids: None,
            }],
        )
        .expect("valid options")
        .with_storage(Arc::clone(&storage))
        .with_writer_pool(pool);
        let st = Supertable::create(options).expect("create");

        const N: usize = 6;
        let titles = LargeStringArray::from((0..N).map(|i| format!("doc-{i}")).collect::<Vec<_>>());
        let flat = Float32Array::from(vec![1.0f32; N * dim]);
        let fsl = FixedSizeListArray::new(item_field.clone(), dim as i32, Arc::new(flat), None);
        let batch = arrow_array::RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(titles) as Arc<dyn Array>,
                Arc::new(fsl) as Arc<dyn Array>,
            ],
        )
        .expect("batch");
        let mut w = st.writer().expect("writer");
        w.append(&batch).expect("append");
        w.commit().expect("commit");
        drop(w);
        st.drain_vectors_to_cells_sync().expect("drain to cells");

        let hidden = st
            .reader()
            .expect("reader")
            .vector_index_table()
            .expect("hidden index")
            .clone();
        let read_routing = |hidden: &Supertable| match hidden
            .reader()
            .expect("hidden reader")
            .manifest()
            .get_partition_strategy()
        {
            PartitionStrategy::VectorCell { routing, .. } => routing,
            other => panic!("hidden index must be VectorCell, got {other:?}"),
        };

        // Plant the same lagging-law shape the repair test uses.
        const STALE_WIDE: u32 = 5;
        const PLANTED_POOL: u32 = 2;
        let PartitionStrategy::VectorCell {
            clusters,
            column,
            routing: mut planted,
        } = hidden
            .reader()
            .expect("hidden reader")
            .manifest()
            .get_partition_strategy()
        else {
            panic!("hidden index must be VectorCell");
        };
        planted.width_for_k = [STALE_WIDE, 0, 0, 0];
        planted.rerank_for_k = [0; 4];
        planted.rerank_pool_cells = [PLANTED_POOL; 4];
        let list_metadata = CommitListMetadata {
            partition_strategy: Some(PartitionStrategy::VectorCell {
                column,
                clusters,
                routing: planted,
            }),
            drained_ranges: None,
            global_vector_index: None,
            superseded_cells_additions: None,
            tombstone_stamps: None,
            split_checks_additions: None,
            graph_ref: None,
            schema: None,
            expected_schema_id: None,
            built_schema: None,
            bootstrap_grid: false,
            idempotency_token: None,
            mark_mutation_tokens: false,
            rival_publish: None,
            stamped_rows: Vec::new(),
        };
        let hidden_storage = hidden
            .inner()
            .options
            .storage
            .clone()
            .expect("hidden table has storage");
        let planted_manifest = hidden
            .block_on_query(persist_commit_async(
                hidden.inner(),
                hidden_storage,
                Vec::new(),
                &Vec::new(),
                Vec::new(),
                Vec::new(),
                list_metadata,
                Vec::new(),
            ))
            .expect("plant cleared law");
        hidden.inner().manifest.store(planted_manifest);
        let achievable = |hidden: &Supertable| {
            let PartitionStrategy::VectorCell { clusters, .. } = hidden
                .reader()
                .expect("hidden reader")
                .manifest()
                .get_partition_strategy()
            else {
                panic!("hidden index must be VectorCell");
            };
            opann::rerank_pool_hint(&read_routing(hidden).width_for_k, clusters.n_cent as usize)
                as u32
        };
        assert!(
            read_routing(&hidden).rerank_law_lags_pool(achievable(&hidden)),
            "the planted state must read as lagging"
        );

        let with_policy = |recalibrate| {
            OptimizeOptions::compact(config::CompactionSettings {
                steps: CompactionSteps {
                    recalibrate,
                    ..CompactionSteps::default()
                },
                ..config::CompactionSettings::default()
            })
        };

        // Skip: the law-repairing recalibration must NOT run — the lag stands.
        st.optimize(&with_policy(RecalibratePolicy::Skip))
            .expect("optimize (skip)");
        assert!(
            read_routing(&hidden).rerank_law_lags_pool(achievable(&hidden)),
            "Skip must leave the lagging law untouched, got {:?}",
            read_routing(&hidden)
        );

        // Force: recalibration runs and repairs the law.
        st.optimize(&with_policy(RecalibratePolicy::Force))
            .expect("optimize (force)");
        let repaired = read_routing(&hidden);
        assert!(
            !repaired.rerank_law_lags_pool(achievable(&hidden)),
            "Force must repair the cleared law, got {repaired:?}"
        );
        assert!(
            repaired.width_for_k[0] < STALE_WIDE,
            "Force recalibration replaced the stale width, got {:?}",
            repaired.width_for_k
        );
    }

    /// End-to-end reclaim loop: a cell split appends its children and marks the
    /// parent cell superseded (no removal); a later merge drops those superseded
    /// blocks and reclaims the parent. Every doc must resolve exactly once at
    /// each stage — no loss (children carry them) and no resurrection (the merge
    /// must not carry the superseded parent copy alongside the children).
    #[test]
    fn split_then_merge_reclaims_superseded_without_resurrection() {
        use std::sync::Arc;

        use arrow_array::{Array, FixedSizeListArray, Float32Array, LargeStringArray};
        use arrow_schema::{DataType, Field, Schema};

        use crate::{
            superfile::{
                builder::{FtsConfig, VectorConfig},
                reader::VectorSearchOptions,
                vector::{distance::Metric, rerank_codec::RerankCodec},
            },
            supertable::{
                manifest::list::PartitionStrategy,
                writer::{refresh_slow_vector_state, split_overflow_cell},
            },
        };

        let dim = 16usize;
        let item_field = Arc::new(Field::new("item", DataType::Float32, true));
        let schema = Arc::new(Schema::new(vec![
            Field::new("title", DataType::LargeUtf8, false),
            Field::new(
                "emb",
                DataType::FixedSizeList(item_field.clone(), dim as i32),
                false,
            ),
        ]));
        let pool = Arc::new(
            rayon::ThreadPoolBuilder::new()
                .num_threads(1)
                .build()
                .expect("pool"),
        );
        let dir = TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let options = SupertableOptions::new(
            schema.clone(),
            vec![FtsConfig::new("title")],
            vec![VectorConfig {
                column: "emb".into(),
                dim,
                rot_seed: 7,
                metric: Metric::Cosine,
                rerank_codec: RerankCodec::Sq8Residual,
                provided_centroids: None,
            }],
        )
        .expect("valid options")
        .with_storage(storage)
        .with_writer_pool(pool);
        let st = Supertable::create(options).expect("create");

        // Identical embeddings route every doc into one global cell.
        const N: usize = 6;
        let titles = LargeStringArray::from((0..N).map(|i| format!("doc-{i}")).collect::<Vec<_>>());
        let flat = Float32Array::from(vec![1.0f32; N * dim]);
        let fsl = FixedSizeListArray::new(item_field.clone(), dim as i32, Arc::new(flat), None);
        let batch = arrow_array::RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(titles) as Arc<dyn Array>,
                Arc::new(fsl) as Arc<dyn Array>,
            ],
        )
        .expect("batch");
        let mut w = st.writer().expect("writer");
        w.append(&batch).expect("append");
        w.commit().expect("commit");
        st.drain_vectors_to_cells_sync().expect("drain to cells");

        let hidden = st
            .reader()
            .expect("reader")
            .vector_index_table()
            .expect("hidden index")
            .clone();

        // Query top-2N: only N docs exist, so exactly N hits is both "no loss"
        // and "no duplicate". Reused after split and after merge.
        let q = vec![1.0f32; dim];
        // Exhaustive probe (every cell) so the count measures true
        // retrievability — conservation — not nprobe routing. A split or merge
        // that silently drops rows or leaves them unroutable shows up as != N.
        const EXHAUSTIVE_NPROBE: usize = 1 << 12;
        let live_hit_count = || {
            st.reader()
                .expect("reader")
                .vector_hits(
                    "emb",
                    &q,
                    2 * N,
                    VectorSearchOptions::new().with_nprobe(EXHAUSTIVE_NPROBE),
                    None,
                )
                .expect("vector search")
                .len()
        };
        assert_eq!(live_hit_count(), N, "all docs resolve before the split");

        let split_cell = match hidden
            .reader()
            .expect("reader")
            .manifest()
            .get_partition_strategy()
        {
            PartitionStrategy::VectorCell { clusters, .. } => (0..clusters.n_cent)
                .max_by_key(|&c| clusters.counts.get(c as usize).copied().unwrap_or(0))
                .expect("a populated cell"),
            other => panic!("hidden must be VectorCell after drain, got {other:?}"),
        };

        hidden
            .block_on_query(split_overflow_cell(hidden.inner().clone(), split_cell, 0.0))
            .expect("split")
            .expect("live rows present, split commits");

        // Publish the post-split slow state so the query path sees the new grid
        // + child superfiles — production does this at the end of `compact`.
        let hinner = hidden.inner().clone();
        hidden
            .block_on_query(refresh_slow_vector_state(&hinner, true))
            .expect("refresh slow state after split");

        // After the split the parent still holds the (now superseded) cell, yet
        // the children carry the live rows — so the doc count is unchanged.
        assert_eq!(live_hit_count(), N, "all docs resolve after the split");
        {
            let reader = hidden.reader().expect("reader");
            let manifest = reader.manifest();
            assert!(
                manifest
                    .get_superseded_cells()
                    .is_some_and(|m| m.values().any(|cells| cells.contains(&split_cell))),
                "the split cell is marked superseded on its parent"
            );
        }

        // Merge the hidden index: the superseded parent blocks are dropped and
        // the parent superfile is reclaimed.
        hidden
            .compact(&hidden_vector_index_compaction_settings(
                None,
                CompactionSteps::default(),
            ))
            .expect("hidden merge");

        let reader = hidden.reader().expect("reader");
        let manifest = reader.manifest();
        // Conservation: exactly N live physical docs remain — no loss (children
        // carried them) and no resurrection (the superseded parent copy was not
        // carried into the merged output; that would read as 2N).
        let live_docs: u64 = manifest.get_all_superfiles().iter().map(|e| e.n_docs).sum();
        assert_eq!(
            live_docs, N as u64,
            "post-merge physical docs equal N — no loss, no resurrection"
        );
        assert!(
            manifest.get_superseded_cells().is_none_or(|m| m.is_empty()),
            "the reclaimed parent's superseded marker is dropped by the merge"
        );
        // Exhaustive retrieval must still return exactly N after the merge —
        // catches a merge that silently drops rows or leaves them unroutable
        // (half-recall), which a `> 0` check would miss.
        assert_eq!(
            live_hit_count(),
            N,
            "all docs retrievable after the merge — no loss, no half-recall"
        );
    }

    /// A table whose one hidden cell holds many separated modes, so
    /// `optimize` wants to split it. Returns the table and its hidden index.
    fn single_multimodal_cell_table() -> (TempDir, Supertable, Arc<Supertable>) {
        // The 500k `cell_split_doc_cap` is out of unit-test reach and config is
        // process-global, so the fixture leans on the default modality trigger
        // instead: a cell holding >= MODALITY_MIN_CELL_DOCS rows in MORE than
        // the whole-mode grouping factor (4 modes, `opann::cell_split_plan`)
        // of well-separated modes splits under `optimize`.
        const DIM: usize = 16;
        /// One-hot modes e_0..e_7 — more than the 4-modes-per-cell grouping
        /// stop, so the modality plan must split the cell.
        const MODES: usize = 8;
        const DOCS_PER_MODE: usize = 64;
        const N: usize = MODES * DOCS_PER_MODE;
        assert!(
            N as u64 >= MODALITY_MIN_CELL_DOCS,
            "fixture must reach the modality trigger's minimum cell size"
        );

        let item_field = Arc::new(Field::new("item", DataType::Float32, true));
        let schema = Arc::new(Schema::new(vec![
            Field::new("title", DataType::LargeUtf8, false),
            Field::new(
                "emb",
                DataType::FixedSizeList(item_field.clone(), DIM as i32),
                false,
            ),
        ]));
        let pool = Arc::new(
            rayon::ThreadPoolBuilder::new()
                .num_threads(1)
                .build()
                .expect("pool"),
        );
        let dir = TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let options = SupertableOptions::new(
            schema.clone(),
            vec![FtsConfig::new("title")],
            vec![VectorConfig {
                column: "emb".into(),
                dim: DIM,
                rot_seed: 7,
                metric: Metric::Cosine,
                rerank_codec: RerankCodec::Sq8Residual,
                provided_centroids: None,
            }],
        )
        .expect("valid options")
        .with_storage(storage)
        .with_writer_pool(pool)
        // A single hidden cell: every mode drains into cell 0, making it the
        // one over-populated multimodal cell the split phase must act on.
        .with_vector_cell_counts(1, 1);
        // The handle under test comes from CREATE and is never reopened.
        let st = Supertable::create(options).expect("create");

        let titles = LargeStringArray::from((0..N).map(|i| format!("doc-{i}")).collect::<Vec<_>>());
        let mut flat = vec![0.0f32; N * DIM];
        for r in 0..N {
            let mode = r / DOCS_PER_MODE;
            flat[r * DIM + mode] = 1.0;
            // Tiny deterministic jitter on a component no mode occupies keeps
            // within-mode variance non-zero (no 0/0 Ashman-D corner) while the
            // modes stay maximally separated.
            flat[r * DIM + MODES + mode] = ((r % 5) as f32 - 2.0) * 1e-3;
        }
        let fsl = FixedSizeListArray::new(
            item_field,
            DIM as i32,
            Arc::new(Float32Array::from(flat)),
            None,
        );
        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(titles) as Arc<dyn Array>,
                Arc::new(fsl) as Arc<dyn Array>,
            ],
        )
        .expect("batch");
        let mut w = st.writer().expect("writer");
        w.append(&batch).expect("append");
        w.commit().expect("commit");
        st.drain_vectors_to_cells_sync().expect("drain to cells");

        let hidden = st
            .reader()
            .expect("reader")
            .vector_index_table()
            .expect("hidden index")
            .clone();
        match hidden
            .reader()
            .expect("reader")
            .manifest()
            .get_partition_strategy()
        {
            PartitionStrategy::VectorCell { clusters, .. } => {
                assert_eq!(clusters.n_cent, 1, "single-cell grid before optimize");
                // Grid counts are maintenance bookkeeping (they tally the
                // incoming region as well as the drained cells), so only the
                // populated/empty distinction is asserted here.
                assert!(clusters.counts[0] > 0, "the one cell is populated");
            }
            other => panic!("hidden must be VectorCell after drain, got {other:?}"),
        }

        (dir, st, hidden)
    }

    fn hidden_cell_count(hidden: &Supertable) -> u32 {
        match hidden
            .reader()
            .expect("reader")
            .manifest()
            .get_partition_strategy()
        {
            PartitionStrategy::VectorCell { clusters, .. } => clusters.n_cent,
            other => panic!("hidden stays VectorCell, got {other:?}"),
        }
    }

    /// Regression: `optimize` must run the hidden cell-split phase on a handle
    /// built at table CREATE time, in the same process, with no reopen. The
    /// split gate in `compact_one_table` once keyed on the handle's options —
    /// but a create-era hidden handle has no user manifest to train a grid
    /// from, so its options never carry a VectorCell strategy (only the first
    /// drain locks it into the manifest), and the options-keyed gate silently
    /// skipped every split until the table was reopened elsewhere. This pins
    /// the manifest-keyed gate through the public `optimize()` entry.
    #[test]
    fn optimize_runs_split_phase_on_create_era_handle() {
        let (_dir, st, hidden) = single_multimodal_cell_table();
        st.optimize(&OptimizeOptions::default()).expect("optimize");

        // No reopen: the same create-era handles observe the split. The grid
        // must have grown past one cell (doc preservation across a split is
        // pinned by the dedicated `split_overflow_cell_*` tests).
        let cells = hidden_cell_count(&hidden);
        assert!(
            cells > 1,
            "optimize on a create-era handle must run the split phase; \
             grid stayed at {cells} cell(s)"
        );
    }

    #[test]
    fn optimize_skips_split_when_the_step_is_off() {
        let (_dir, st, hidden) = single_multimodal_cell_table();
        let cfg = config::CompactionSettings {
            steps: CompactionSteps {
                split: false,
                ..CompactionSteps::default()
            },
            ..config::CompactionSettings::default()
        };
        st.optimize(&OptimizeOptions::compact(cfg))
            .expect("optimize");
        assert_eq!(hidden_cell_count(&hidden), 1, "the cell must not split");
    }

    #[test]
    fn optimize_memoizes_a_whole_cell_and_skips_re_checking_it() {
        // A single unimodal blob big enough to reach the modality trigger but
        // NOT multimodal: `optimize` downloads and checks it once, leaves it
        // whole, and records the verdict. A second `optimize` finds the cell's
        // contents unchanged and must not re-record it.
        const DIM: usize = 16;
        const N: usize = (MODALITY_MIN_CELL_DOCS as usize) + 32;

        let item_field = Arc::new(Field::new("item", DataType::Float32, true));
        let schema = Arc::new(Schema::new(vec![
            Field::new("title", DataType::LargeUtf8, false),
            Field::new(
                "emb",
                DataType::FixedSizeList(item_field.clone(), DIM as i32),
                false,
            ),
        ]));
        let pool = Arc::new(
            rayon::ThreadPoolBuilder::new()
                .num_threads(1)
                .build()
                .expect("pool"),
        );
        let dir = TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let options = SupertableOptions::new(
            schema.clone(),
            vec![FtsConfig::new("title")],
            vec![VectorConfig {
                column: "emb".into(),
                dim: DIM,
                rot_seed: 7,
                metric: Metric::Cosine,
                rerank_codec: RerankCodec::Sq8Residual,
                provided_centroids: None,
            }],
        )
        .expect("valid options")
        .with_storage(storage)
        .with_writer_pool(pool)
        .with_vector_cell_counts(1, 1);
        let st = Supertable::create(options).expect("create");

        let titles = LargeStringArray::from((0..N).map(|i| format!("doc-{i}")).collect::<Vec<_>>());
        // One tight blob around e_0 with tiny per-row jitter — unimodal, so the
        // shape check leaves the cell whole.
        let mut flat = vec![0.0f32; N * DIM];
        for r in 0..N {
            flat[r * DIM] = 1.0;
            flat[r * DIM + 1] = ((r % 7) as f32 - 3.0) * 1e-3;
        }
        let fsl = FixedSizeListArray::new(
            item_field,
            DIM as i32,
            Arc::new(Float32Array::from(flat)),
            None,
        );
        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(titles) as Arc<dyn Array>,
                Arc::new(fsl) as Arc<dyn Array>,
            ],
        )
        .expect("batch");
        let mut w = st.writer().expect("writer");
        w.append(&batch).expect("append");
        w.commit().expect("commit");
        st.drain_vectors_to_cells_sync().expect("drain to cells");

        let hidden = st
            .reader()
            .expect("reader")
            .vector_index_table()
            .expect("hidden index")
            .clone();

        st.optimize(&OptimizeOptions::default()).expect("optimize");

        // The whole cell stayed whole, and its verdict was recorded.
        let after_first = hidden.reader().expect("reader");
        let manifest = after_first.manifest();
        match manifest.get_partition_strategy() {
            PartitionStrategy::VectorCell { clusters, .. } => {
                assert_eq!(clusters.n_cent, 1, "unimodal cell must not split");
            }
            other => panic!("hidden stays VectorCell, got {other:?}"),
        }
        let checks = manifest
            .get_split_checks()
            .expect("hidden manifest has a list")
            .clone();
        assert!(
            checks.contains_key(&0),
            "the checked whole cell records a verdict, got {checks:?}"
        );
        assert_eq!(
            checks[&0].version,
            crate::supertable::writer::CELL_SPLIT_CHECK_VERSION,
            "verdict is stamped with the current check version"
        );

        // A second optimize sees the same contents: the verdict is unchanged
        // (the memo hit re-checks nothing).
        st.optimize(&OptimizeOptions::default()).expect("optimize");
        let after_second = hidden.reader().expect("reader");
        assert_eq!(
            after_second
                .manifest()
                .get_split_checks()
                .expect("list")
                .get(&0),
            checks.get(&0),
            "an unchanged cell keeps its recorded verdict"
        );
    }

    /// The centroid-router graph is cached stamped with the hidden manifest
    /// generation it was built against, and a query reuses it only while that
    /// stamp matches its own pinned generation. Both a drain and a compaction
    /// advance the hidden manifest generation and renumber the fine clusters,
    /// so an entry stamped at an older generation is rejected and rebuilt. This
    /// pins: (1) `manifest_id` advances on BOTH a drain and a compaction, so it
    /// is a sound generation key; (2) the eager drain/optimize build stamps the
    /// current generation; (3) after a later compaction the cached stamp no
    /// longer matches, which is what forces the query-path rebuild; (4) an
    /// eager rebuild restamps to the new generation so the next query loads it.
    #[test]
    fn centroid_router_cache_rebuilds_across_drain_and_compaction() {
        const DIM: usize = 16;
        const MODES: usize = 8;
        const DOCS_PER_MODE: usize = 64;
        const N: usize = MODES * DOCS_PER_MODE;

        let item_field = Arc::new(Field::new("item", DataType::Float32, true));
        let schema = Arc::new(Schema::new(vec![
            Field::new("title", DataType::LargeUtf8, false),
            Field::new(
                "emb",
                DataType::FixedSizeList(item_field.clone(), DIM as i32),
                false,
            ),
        ]));
        let dir = TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let options = SupertableOptions::new(
            schema.clone(),
            vec![FtsConfig::new("title")],
            vec![VectorConfig {
                column: "emb".into(),
                dim: DIM,
                rot_seed: 7,
                metric: Metric::Cosine,
                rerank_codec: RerankCodec::Sq8Residual,
                provided_centroids: None,
            }],
        )
        .expect("valid options")
        .with_storage(storage)
        // One hidden cell drained into, then split by the modality plan under
        // optimize — the cluster renumbering the stamp must invalidate across.
        .with_vector_cell_counts(1, 1);
        let st = Supertable::create(options).expect("create");

        let titles = LargeStringArray::from((0..N).map(|i| format!("doc-{i}")).collect::<Vec<_>>());
        let mut flat = vec![0.0f32; N * DIM];
        for r in 0..N {
            let mode = r / DOCS_PER_MODE;
            flat[r * DIM + mode] = 1.0;
            flat[r * DIM + MODES + mode] = ((r % 5) as f32 - 2.0) * 1e-3;
        }
        let fsl = FixedSizeListArray::new(
            item_field,
            DIM as i32,
            Arc::new(Float32Array::from(flat)),
            None,
        );
        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(titles) as Arc<dyn Array>,
                Arc::new(fsl) as Arc<dyn Array>,
            ],
        )
        .expect("batch");
        let mut w = st.writer().expect("writer");
        w.append(&batch).expect("append");
        w.commit().expect("commit");

        let hidden = st
            .inner
            .vector_index_table
            .as_ref()
            .expect("hidden index")
            .clone();
        // The stamped cache slot, shared across every manifest generation.
        let cache = Arc::clone(&hidden.inner.options.centroid_router_cache);
        let hidden_gen = || hidden.reader().expect("reader").manifest().manifest_id;
        // Drive the eager drain-build path directly (the process-global router
        // config can't be flipped to `centroid_graph` per-test, so the gated
        // `refresh_centroid_router_cache` is exercised via its inner builder).
        let eager_build = || {
            let reader = hidden.reader().expect("reader");
            bridge_sync_to_async(reader.build_and_cache_centroid_router("emb"))
                .expect("eager centroid-router build");
        };

        let gen_before_drain = hidden_gen();
        st.drain_vectors_to_cells_sync().expect("drain to cells");
        let gen_after_drain = hidden_gen();
        assert!(
            gen_after_drain > gen_before_drain,
            "a drain must advance the hidden manifest generation ({gen_before_drain} -> \
             {gen_after_drain})"
        );

        // Eager build at the post-drain generation.
        eager_build();
        let after_drain = cache
            .load_full()
            .expect("router cached after the eager drain-build");
        assert_eq!(
            after_drain.generation, gen_after_drain,
            "the eager build stamps the current (post-drain) generation"
        );

        // A compaction (the split `optimize` runs) advances the generation and
        // renumbers the fine clusters.
        st.optimize(&OptimizeOptions::default()).expect("optimize");
        let gen_after_compaction = hidden_gen();
        assert!(
            gen_after_compaction > gen_after_drain,
            "a compaction must advance the hidden manifest generation ({gen_after_drain} -> \
             {gen_after_compaction})"
        );

        // The default router config is `auto`, but this table is below the
        // scale floor so `auto` resolves to `stamped`: `optimize`'s gated eager
        // build is a no-op here and the pre-compaction entry is still cached —
        // now stamped at a generation the current manifest no longer matches.
        // A query pinned to the new generation therefore rebuilds instead of
        // routing off the stale graph.
        let stale = cache
            .load_full()
            .expect("pre-compaction entry still present");
        assert_eq!(stale.generation, gen_after_drain);
        assert_ne!(
            stale.generation, gen_after_compaction,
            "the stamp mismatch is what forces the query-path rebuild after a compaction"
        );

        // Eager rebuild at the new generation restamps to match, so the next
        // query loads it rather than rebuilding.
        eager_build();
        let rebuilt = cache.load_full().expect("router cached after the rebuild");
        assert_eq!(
            rebuilt.generation, gen_after_compaction,
            "the rebuild stamps the current generation so the next query loads it"
        );
    }

    /// With writer_pool=N>1 and multiple touched cells, drain publishes at most
    /// N packed shard objects and stamps partition_hint = shard_id (cell % N).
    #[test]
    fn drain_packs_cells_into_at_most_writer_pool_shards() {
        use std::{collections::HashSet, sync::Arc};

        use arrow_array::{Array, FixedSizeListArray, Float32Array, LargeStringArray};
        use arrow_schema::{DataType, Field, Schema};

        use crate::superfile::{
            builder::{FtsConfig, VectorConfig},
            vector::{distance::Metric, layout::VectorLayout, rerank_codec::RerankCodec},
        };

        let dim = 16usize;
        let item_field = Arc::new(Field::new("item", DataType::Float32, true));
        let schema = Arc::new(Schema::new(vec![
            Field::new("title", DataType::LargeUtf8, false),
            Field::new(
                "emb",
                DataType::FixedSizeList(item_field.clone(), dim as i32),
                false,
            ),
        ]));
        const POOL: usize = 2;
        let pool = Arc::new(
            rayon::ThreadPoolBuilder::new()
                .num_threads(POOL)
                .build()
                .expect("pool"),
        );
        let dir = TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let options = SupertableOptions::new(
            schema.clone(),
            vec![FtsConfig::new("title")],
            vec![VectorConfig {
                column: "emb".into(),
                dim,
                rot_seed: 7,
                metric: Metric::Cosine,
                rerank_codec: RerankCodec::Sq8Residual,
                provided_centroids: None,
            }],
        )
        .expect("valid options")
        .with_storage(storage)
        .with_writer_pool(pool);
        let st = Supertable::create(options).expect("create");

        // Train the initial grid from distinct directions in ONE commit. Using
        // one row per commit would train the immutable grid from the first
        // single row, leaving every centroid identical and failing to exercise
        // multi-cell shard packing.
        let titles =
            LargeStringArray::from((0..8usize).map(|i| format!("doc{i}")).collect::<Vec<_>>());
        let mut vectors = vec![0.0f32; 8 * dim];
        for i in 0..8usize {
            vectors[i * dim + (i % dim)] = 1.0;
        }
        let flat = Float32Array::from(vectors);
        let fsl = FixedSizeListArray::new(item_field.clone(), dim as i32, Arc::new(flat), None);
        let batch = arrow_array::RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(titles) as Arc<dyn Array>,
                Arc::new(fsl) as Arc<dyn Array>,
            ],
        )
        .expect("batch");
        let mut w = st.writer().expect("writer");
        w.append(&batch).expect("append");
        w.commit().expect("commit");
        st.drain_vectors_to_cells_sync().expect("drain");

        let hidden = st
            .reader()
            .expect("reader")
            .vector_index_table()
            .expect("hidden")
            .clone();
        assert_eq!(
            hidden.options().writer_pool.current_num_threads(),
            POOL,
            "hidden drain must inherit the user table's configured writer pool"
        );
        let hidden_reader = hidden.reader().expect("reader");
        let manifest = hidden_reader.manifest();
        let n_objects = manifest.superfiles.len();
        assert_eq!(
            n_objects, POOL,
            "five populated cells span both cell % {POOL} worker shards"
        );
        let mut hints = HashSet::new();
        for entry in manifest.superfiles.iter() {
            assert_eq!(entry.vector_layout, VectorLayout::MultiCellIvf);
            let hint = entry.partition_hint.expect("shard partition_hint");
            assert!(
                (hint as usize) < POOL,
                "partition_hint={hint} must be a shard id in 0..{POOL}"
            );
            hints.insert(hint);
            // Each packed object should open with a non-empty cell directory.
            assert!(
                !entry
                    .vector_summary
                    .get(&manifest.field_id("emb").expect("emb id"))
                    .map(|v| v.cells.iter().all(|cell| cell.clusters.is_empty()))
                    .unwrap_or(true),
                "packed shard missing cluster summary"
            );
        }
        assert_eq!(
            hints.len(),
            n_objects,
            "each shard object has a distinct hint"
        );
    }

    /// Bounded-batch drain: `drain_batch_superfiles` is a memory bound and must
    /// never change the published layout. One drain over N user superfiles
    /// publishes ≤ writer_pool packed shard objects (here pool=1 ⇒ one shard),
    /// whether the budget forces N batches (`1`) or a single merge (`-1`).
    #[test]
    fn bounded_drain_batches_by_superfile_count() {
        use std::{collections::HashMap, sync::Arc};

        use arrow_array::{Array, FixedSizeListArray, Float32Array, LargeStringArray};
        use arrow_schema::{DataType, Field, Schema};

        use crate::superfile::{
            builder::{FtsConfig, VectorConfig},
            vector::{distance::Metric, rerank_codec::RerankCodec},
        };

        let dim = 16usize;
        let item_field = Arc::new(Field::new("item", DataType::Float32, true));
        let schema = Arc::new(Schema::new(vec![
            Field::new("title", DataType::LargeUtf8, false),
            Field::new(
                "emb",
                DataType::FixedSizeList(item_field.clone(), dim as i32),
                false,
            ),
        ]));

        let make = |batch_sf: i64| {
            let pool = Arc::new(
                rayon::ThreadPoolBuilder::new()
                    .num_threads(1)
                    .build()
                    .expect("pool"),
            );
            let dir = TempDir::new().expect("tempdir");
            let storage: Arc<dyn StorageProvider> =
                Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
            let options = SupertableOptions::new(
                schema.clone(),
                vec![FtsConfig::new("title")],
                vec![VectorConfig {
                    column: "emb".into(),
                    dim,
                    rot_seed: 7,
                    metric: Metric::Cosine,
                    rerank_codec: RerankCodec::Sq8Residual,
                    provided_centroids: None,
                }],
            )
            .expect("valid options")
            .with_storage(storage)
            .with_writer_pool(pool)
            .with_drain_batch_superfiles(batch_sf);
            let st = Supertable::create(options).expect("create");
            // Three commits → three user superfiles (identical vectors → one cell).
            for commit in 0..3 {
                let titles = LargeStringArray::from(vec![format!("doc-{commit}")]);
                let flat = Float32Array::from(vec![1.0f32; dim]);
                let fsl =
                    FixedSizeListArray::new(item_field.clone(), dim as i32, Arc::new(flat), None);
                let batch = arrow_array::RecordBatch::try_new(
                    schema.clone(),
                    vec![
                        Arc::new(titles) as Arc<dyn Array>,
                        Arc::new(fsl) as Arc<dyn Array>,
                    ],
                )
                .expect("batch");
                let mut w = st.writer().expect("writer");
                w.append(&batch).expect("append");
                w.commit().expect("commit");
            }
            // ONE drain call — the batching happens inside it.
            st.drain_vectors_to_cells_sync().expect("drain");
            // Hand the TempDir back: it owns the storage root, and dropping it
            // here would delete the table out from under the returned handle.
            (st, dir)
        };

        let max_files_per_cell = |st: &Supertable| -> usize {
            let hidden = st
                .reader()
                .expect("reader")
                .vector_index_table()
                .expect("hidden index")
                .clone();
            let reader = hidden.reader().expect("reader");
            let manifest = reader.manifest();
            let mut by_cell = HashMap::<Vec<u8>, usize>::new();
            for entry in manifest.superfiles.iter() {
                *by_cell.entry(entry.partition_key.clone()).or_default() += 1;
            }
            by_cell.values().copied().max().unwrap_or(0)
        };

        // batch=1: 3 user superfiles -> 3 memory batches, but still one packed
        // shard object (writer_pool=1 ⇒ N=1; identical vectors ⇒ one cell).
        let (st1, _dir) = make(1);
        assert_eq!(
            max_files_per_cell(&st1),
            1,
            "batch=1 over 3 user superfiles must still publish one packed shard"
        );

        // batch=-1 (unbounded): all 3 in one merge -> identical layout.
        let (st_unb, _dir) = make(-1);
        assert_eq!(
            max_files_per_cell(&st_unb),
            1,
            "unbounded drain must merge all user superfiles into one packed shard"
        );

        // batch=0: drain skipped → hidden index stays empty.
        let (st0, _dir) = make(0);
        assert_eq!(
            st0.reader()
                .expect("reader")
                .vector_index_table()
                .expect("hidden index")
                .reader()
                .expect("reader")
                .n_superfiles(),
            0,
            "batch=0 must skip the drain"
        );
    }

    /// The drain batch budget is a memory bound (how many user superfiles are
    /// materialized at once) and must not change the published layout.
    #[test]
    fn drain_batch_budget_never_changes_cell_layout() {
        use std::{collections::HashMap, sync::Arc};

        use arrow_array::{Array, FixedSizeListArray, Float32Array, LargeStringArray};
        use arrow_schema::{DataType, Field, Schema};

        use crate::superfile::{
            builder::{FtsConfig, VectorConfig},
            vector::{distance::Metric, rerank_codec::RerankCodec},
        };

        let dim = 16usize;
        let item_field = Arc::new(Field::new("item", DataType::Float32, true));
        let schema = Arc::new(Schema::new(vec![
            Field::new("title", DataType::LargeUtf8, false),
            Field::new(
                "emb",
                DataType::FixedSizeList(item_field.clone(), dim as i32),
                false,
            ),
        ]));
        let pool = Arc::new(
            rayon::ThreadPoolBuilder::new()
                .num_threads(1)
                .build()
                .expect("pool"),
        );
        let dir = TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let mut options = SupertableOptions::new(
            schema.clone(),
            vec![FtsConfig::new("title")],
            vec![VectorConfig {
                column: "emb".into(),
                dim,
                rot_seed: 7,
                metric: Metric::Cosine,
                rerank_codec: RerankCodec::Sq8Residual,
                provided_centroids: None,
            }],
        )
        .expect("valid options")
        .with_storage(storage)
        .with_writer_pool(pool);
        options.drain_batch_superfiles = 1;
        let st = Supertable::create(options).expect("create");

        const N_COMMITS: usize = 3;
        for commit in 0..N_COMMITS {
            let titles = LargeStringArray::from(vec![format!("doc-{commit}")]);
            let flat = Float32Array::from(vec![1.0f32; dim]);
            let fsl = FixedSizeListArray::new(item_field.clone(), dim as i32, Arc::new(flat), None);
            let batch = arrow_array::RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(titles) as Arc<dyn Array>,
                    Arc::new(fsl) as Arc<dyn Array>,
                ],
            )
            .expect("batch");
            let mut w = st.writer().expect("writer");
            w.append(&batch).expect("append");
            w.commit().expect("commit");
        }

        st.drain_vectors_to_cells_sync().expect("drain");

        let hidden = st
            .reader()
            .expect("reader")
            .vector_index_table()
            .expect("hidden index")
            .clone();
        let reader = hidden.reader().expect("reader");
        let manifest = reader.manifest();
        let mut per_cell = HashMap::<Vec<u8>, usize>::new();
        let mut total_rows = 0u64;
        for e in manifest.superfiles.iter() {
            *per_cell.entry(e.partition_key.clone()).or_default() += 1;
            total_rows += e.n_docs;
        }
        let max_per_cell = per_cell.values().copied().max().unwrap_or(0);
        assert_eq!(
            max_per_cell, 1,
            "one drain run must publish one packed shard object (got {max_per_cell})"
        );
        assert_eq!(
            total_rows, N_COMMITS as u64,
            "every drained row lands exactly once"
        );
        let fine_clusters: u32 = manifest
            .superfiles
            .iter()
            .flat_map(|entry| {
                entry
                    .vector_summary
                    .get(&manifest.field_id("emb").expect("emb id"))
                    .into_iter()
                    .flat_map(|summary| summary.cells.iter())
            })
            .map(|cell| cell.clusters.n_cent)
            .sum();
        assert_eq!(
            fine_clusters, 1,
            "three one-row source batches must form one complete-cell fine IVF, not three batch fragments"
        );
        assert!(
            !manifest.get_drained_ranges().is_empty(),
            "single publish must advance drained watermark"
        );

        st.drain_vectors_to_cells_sync().expect("re-drain no-op");
        let hidden = st
            .reader()
            .expect("reader")
            .vector_index_table()
            .expect("hidden index")
            .clone();
        let n_after = hidden.reader().expect("reader").manifest().superfiles.len();
        assert_eq!(
            n_after,
            per_cell.len(),
            "no-op re-drain must not append shard files"
        );
    }

    /// Residency under churn — the manifest-split invariant, end to end.
    /// Drain publishes the slow-CAS entry blob and stamps its ref; a USER
    /// DELETE (which records hidden deleted-ids and bumps the HIDDEN
    /// pointer — the linked-manifest churn path) must preserve the ref and
    /// the resident entries (same `Arc`s). Only the next drain (membership
    /// change) replaces the blob and swaps the entries.
    #[test]
    fn hidden_slow_state_survives_user_delete_churn() {
        use std::sync::Arc;

        use arrow_array::{Array, FixedSizeListArray, Float32Array, LargeStringArray};
        use arrow_schema::{DataType, Field, Schema};
        use datafusion::prelude::{col, lit};

        use crate::superfile::{
            builder::{FtsConfig, VectorConfig},
            vector::{distance::Metric, rerank_codec::RerankCodec},
        };

        let dim = 16usize;
        let item_field = Arc::new(Field::new("item", DataType::Float32, true));
        let schema = Arc::new(Schema::new(vec![
            Field::new("title", DataType::LargeUtf8, false),
            Field::new(
                "emb",
                DataType::FixedSizeList(item_field.clone(), dim as i32),
                false,
            ),
        ]));
        let pool = Arc::new(
            rayon::ThreadPoolBuilder::new()
                .num_threads(1)
                .build()
                .expect("pool"),
        );
        let dir = TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let options = SupertableOptions::new(
            schema.clone(),
            vec![FtsConfig::new("title")],
            vec![VectorConfig {
                column: "emb".into(),
                dim,
                rot_seed: 7,
                metric: Metric::Cosine,
                rerank_codec: RerankCodec::Sq8Residual,
                provided_centroids: None,
            }],
        )
        .expect("valid options")
        .with_storage(storage)
        .with_writer_pool(pool);
        let st = Supertable::create(options).expect("create");

        let append_one = |title: &str| {
            let titles = LargeStringArray::from(vec![title.to_owned()]);
            let flat = Float32Array::from(vec![1.0f32; dim]);
            let fsl = FixedSizeListArray::new(item_field.clone(), dim as i32, Arc::new(flat), None);
            let batch = arrow_array::RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(titles) as Arc<dyn Array>,
                    Arc::new(fsl) as Arc<dyn Array>,
                ],
            )
            .expect("batch");
            let mut w = st.writer().expect("writer");
            w.append(&batch).expect("append");
            w.commit().expect("commit");
        };
        append_one("alpha");
        append_one("beta");
        st.drain_vectors_to_cells_sync().expect("drain");

        let hidden = st
            .reader()
            .expect("reader")
            .vector_index_table()
            .expect("hidden vector index")
            .clone();
        let manifest_a = Arc::clone(hidden.reader().expect("reader").manifest());
        let (uri_a, _) = manifest_a
            .slow_vector_state_blob()
            .expect("drain must publish + stamp the slow-CAS ref");
        let uri_a = uri_a.to_owned();
        assert!(!manifest_a.superfiles.is_empty());

        // Churn: a USER delete records hidden deleted-ids — list-only churn
        // on the HIDDEN manifest (linked manifests). Ref + entries survive.
        let stats = st.delete(col("title").eq(lit("alpha"))).expect("delete");
        assert_eq!(stats.n_tombstoned(), 1, "delete must tombstone one row");
        let manifest_b = Arc::clone(hidden.reader().expect("reader").manifest());
        assert!(
            manifest_b.get_manifest_id() > manifest_a.get_manifest_id(),
            "user delete must bump the hidden manifest (deleted-ids stamp)"
        );
        assert!(
            manifest_b.deleted_user_ids_inline().is_some(),
            "delete must stamp hidden deleted ids inline"
        );
        let (uri_b, _) = manifest_b
            .slow_vector_state_blob()
            .expect("delete churn must PRESERVE the slow-CAS ref");
        assert_eq!(uri_b, uri_a, "ref unchanged by list-only churn");
        assert_eq!(manifest_b.superfiles.len(), manifest_a.superfiles.len());
        for (b, a) in manifest_b
            .superfiles
            .iter()
            .zip(manifest_a.superfiles.iter())
        {
            assert!(
                Arc::ptr_eq(b, a),
                "residency: the entries must be the SAME Arcs across delete churn"
            );
        }

        // Membership change: another commit + drain republishes the blob —
        // the ONLY invalidation the slow state accepts.
        append_one("gamma");
        st.drain_vectors_to_cells_sync().expect("second drain");
        let manifest_c = Arc::clone(hidden.reader().expect("reader").manifest());
        let (uri_c, _) = manifest_c
            .slow_vector_state_blob()
            .expect("drain must restamp the ref");
        assert_ne!(uri_c, uri_a, "new membership ⇒ new content-addressed blob");
    }

    /// The hidden deleted-`_id` set is decoded from the resident inline
    /// manifest bytes ONCE per manifest version and cached on the handle:
    /// repeated reads on the same version return the same `Arc` (no
    /// re-decode), and a user delete that bumps the hidden manifest
    /// re-decodes the updated set. This is the only discipline the
    /// GET-free inline set needs.
    #[test]
    fn hidden_deleted_ids_decoded_once_per_manifest_version() {
        use std::sync::Arc;

        use arrow_array::{Array, FixedSizeListArray, Float32Array, LargeStringArray};
        use arrow_schema::{DataType, Field, Schema};
        use datafusion::prelude::{col, lit};

        use crate::superfile::{
            builder::{FtsConfig, VectorConfig},
            vector::{distance::Metric, rerank_codec::RerankCodec},
        };

        let dim = 16usize;
        let item_field = Arc::new(Field::new("item", DataType::Float32, true));
        let schema = Arc::new(Schema::new(vec![
            Field::new("title", DataType::LargeUtf8, false),
            Field::new(
                "emb",
                DataType::FixedSizeList(item_field.clone(), dim as i32),
                false,
            ),
        ]));
        let pool = Arc::new(
            rayon::ThreadPoolBuilder::new()
                .num_threads(1)
                .build()
                .expect("pool"),
        );
        let dir = TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let options = SupertableOptions::new(
            schema.clone(),
            vec![FtsConfig::new("title")],
            vec![VectorConfig {
                column: "emb".into(),
                dim,
                rot_seed: 7,
                metric: Metric::Cosine,
                rerank_codec: RerankCodec::Sq8Residual,
                provided_centroids: None,
            }],
        )
        .expect("valid options")
        .with_storage(storage)
        .with_writer_pool(pool);
        let st = Supertable::create(options).expect("create");

        let append_one = |title: &str| {
            let titles = LargeStringArray::from(vec![title.to_owned()]);
            let flat = Float32Array::from(vec![1.0f32; dim]);
            let fsl = FixedSizeListArray::new(item_field.clone(), dim as i32, Arc::new(flat), None);
            let batch = arrow_array::RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(titles) as Arc<dyn Array>,
                    Arc::new(fsl) as Arc<dyn Array>,
                ],
            )
            .expect("batch");
            let mut w = st.writer().expect("writer");
            w.append(&batch).expect("append");
            w.commit().expect("commit");
        };
        append_one("alpha");
        append_one("beta");
        st.drain_vectors_to_cells_sync().expect("drain");

        let hidden = st
            .reader()
            .expect("reader")
            .vector_index_table()
            .expect("hidden vector index")
            .clone();

        // No deletes yet: the resident set is empty, and two reads on the
        // same manifest version return the SAME cached `Arc` (decoded once).
        let empty_a = hidden
            .reader()
            .expect("reader")
            .hidden_deleted_ids()
            .expect("decode");
        let empty_b = hidden
            .reader()
            .expect("reader")
            .hidden_deleted_ids()
            .expect("cached");
        assert!(empty_a.is_empty(), "no deletes ⇒ empty resident set");
        assert!(
            Arc::ptr_eq(&empty_a, &empty_b),
            "same manifest version must reuse the decoded set (no per-query decode)"
        );

        // A user delete bumps the hidden manifest and stamps the id inline.
        let stats = st.delete(col("title").eq(lit("alpha"))).expect("delete");
        assert_eq!(stats.n_tombstoned(), 1, "delete tombstones one row");

        // New manifest version ⇒ re-decode the updated set; then cached again.
        let ids_a = hidden
            .reader()
            .expect("reader")
            .hidden_deleted_ids()
            .expect("decode after delete");
        let ids_b = hidden
            .reader()
            .expect("reader")
            .hidden_deleted_ids()
            .expect("cached after delete");
        assert_eq!(ids_a.len(), 1, "one deleted id resident after delete");
        assert!(
            Arc::ptr_eq(&ids_a, &ids_b),
            "post-delete version must also reuse its decoded set"
        );
        assert!(
            !Arc::ptr_eq(&empty_a, &ids_a),
            "a manifest bump must re-decode the updated set, not serve the stale one"
        );
    }

    /// Every drain-built hidden cell superfile must carry a usable
    /// `vector_summary` (summary centroid + non-empty per-cluster centroids,
    /// correct dim). An entry without one would silently degrade cluster
    /// selection — the fan-out hard-errors on it now, so the build path must
    /// never produce such an entry.
    #[test]
    fn drain_built_entries_carry_vector_summaries() {
        use std::sync::Arc;

        use arrow_array::{Array, FixedSizeListArray, Float32Array, LargeStringArray};
        use arrow_schema::{DataType, Field, Schema};

        use crate::superfile::{
            builder::{FtsConfig, VectorConfig},
            vector::{distance::Metric, rerank_codec::RerankCodec},
        };

        let dim = 16usize;
        let item_field = Arc::new(Field::new("item", DataType::Float32, true));
        let schema = Arc::new(Schema::new(vec![
            Field::new("title", DataType::LargeUtf8, false),
            Field::new(
                "emb",
                DataType::FixedSizeList(item_field.clone(), dim as i32),
                false,
            ),
        ]));
        let pool = Arc::new(
            rayon::ThreadPoolBuilder::new()
                .num_threads(1)
                .build()
                .expect("pool"),
        );
        let dir = TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let options = SupertableOptions::new(
            schema.clone(),
            vec![FtsConfig::new("title")],
            vec![VectorConfig {
                column: "emb".into(),
                dim,
                rot_seed: 7,
                metric: Metric::Cosine,
                rerank_codec: RerankCodec::Sq8Residual,
                provided_centroids: None,
            }],
        )
        .expect("valid options")
        .with_storage(storage)
        .with_writer_pool(pool);
        let st = Supertable::create(options).expect("create");

        // Distinct directions so the drain builds more than one cell.
        for i in 0..8usize {
            let titles = LargeStringArray::from(vec![format!("doc{i}")]);
            let mut v = vec![0.0f32; dim];
            v[i % dim] = 1.0;
            let flat = Float32Array::from(v);
            let fsl = FixedSizeListArray::new(item_field.clone(), dim as i32, Arc::new(flat), None);
            let batch = arrow_array::RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(titles) as Arc<dyn Array>,
                    Arc::new(fsl) as Arc<dyn Array>,
                ],
            )
            .expect("batch");
            let mut w = st.writer().expect("writer");
            w.append(&batch).expect("append");
            w.commit().expect("commit");
        }
        st.drain_vectors_to_cells_sync().expect("drain");

        let hidden = st
            .reader()
            .expect("reader")
            .vector_index_table()
            .expect("hidden vector index")
            .clone();
        let manifest = Arc::clone(hidden.reader().expect("reader").manifest());
        assert!(!manifest.superfiles.is_empty(), "drain built cell files");
        for entry in manifest.superfiles.iter() {
            let emb = manifest.field_id("emb").expect("emb id");
            let vs = entry.vector_summary.get(&emb).unwrap_or_else(|| {
                panic!(
                    "drain-built hidden superfile {} has NO vector_summary",
                    entry.superfile_id
                )
            });
            assert_eq!(vs.centroid.len(), dim, "summary centroid dim");
            assert!(
                vs.cells.iter().any(|cell| !cell.clusters.is_empty()),
                "drain-built hidden superfile {} has EMPTY cluster centroids",
                entry.superfile_id
            );
            assert!(
                vs.cells
                    .iter()
                    .all(|cell| cell.clusters.dim as usize == dim),
                "cluster centroid dim"
            );
        }
    }

    /// Raw pointer object ceiling for the thin-pointer assertions: three
    /// short text lines (id, list URI, hash) — generously bounded.
    const MAX_POINTER_OBJECT_BYTES: usize = 512;

    /// Storage contract of the fast/slow split, end to end:
    /// (1) once the drainer stamps the slow-CAS ref, the pointer object is
    ///     TINY — no payload rides the hot-CAS write;
    /// (2) `optimize` (whose membership `update`s clear the ref) ends
    ///     re-stamped with a durable, non-empty blob — the state a
    ///     post-maintenance footprint reads;
    /// (3) a fresh process open hydrates the flat view FROM the blob —
    ///     proven by deleting every hidden manifest part first, so nothing
    ///     else can serve the entries.
    #[test]
    fn slow_state_thin_pointer_and_blob_serves_fresh_open() {
        use std::sync::Arc;

        use arrow_array::{Array, FixedSizeListArray, Float32Array, LargeStringArray};
        use arrow_schema::{DataType, Field, Schema};

        use crate::{
            config::OptimizeOptions,
            superfile::{
                builder::{FtsConfig, VectorConfig},
                reader::VectorSearchOptions,
                vector::{distance::Metric, rerank_codec::RerankCodec},
            },
            supertable::manifest::commit::{MANIFEST_PARTS_DIR, POINTER_PATH},
        };

        let dim = 16usize;
        let item_field = Arc::new(Field::new("item", DataType::Float32, true));
        let schema = Arc::new(Schema::new(vec![
            Field::new("title", DataType::LargeUtf8, false),
            Field::new(
                "emb",
                DataType::FixedSizeList(item_field.clone(), dim as i32),
                false,
            ),
        ]));
        let pool = Arc::new(
            rayon::ThreadPoolBuilder::new()
                .num_threads(1)
                .build()
                .expect("pool"),
        );
        let dir = TempDir::new().expect("tempdir");
        let make_options = || {
            let storage: Arc<dyn StorageProvider> =
                Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
            SupertableOptions::new(
                schema.clone(),
                vec![FtsConfig::new("title")],
                vec![VectorConfig {
                    column: "emb".into(),
                    dim,
                    rot_seed: 7,
                    metric: Metric::Cosine,
                    rerank_codec: RerankCodec::Sq8Residual,
                    provided_centroids: None,
                }],
            )
            .expect("valid options")
            .with_storage(storage)
            .with_writer_pool(Arc::clone(&pool))
        };
        let st = Supertable::create(make_options()).expect("create");

        let append_one = |title: &str| {
            let titles = LargeStringArray::from(vec![title.to_owned()]);
            let flat = Float32Array::from(vec![1.0f32; dim]);
            let fsl = FixedSizeListArray::new(item_field.clone(), dim as i32, Arc::new(flat), None);
            let batch = arrow_array::RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(titles) as Arc<dyn Array>,
                    Arc::new(fsl) as Arc<dyn Array>,
                ],
            )
            .expect("batch");
            let mut w = st.writer().expect("writer");
            w.append(&batch).expect("append");
            w.commit().expect("commit");
        };
        append_one("alpha");
        append_one("beta");
        st.drain_vectors_to_cells_sync().expect("drain");

        let hidden = st
            .reader()
            .expect("reader")
            .vector_index_table()
            .expect("hidden vector index")
            .clone();
        let hidden_storage = hidden
            .reader()
            .expect("reader")
            .manifest()
            .options
            .storage
            .clone()
            .expect("hidden storage");

        // (1) Ref stamped ⇒ pointer tiny (raw object bytes bounded — no
        // payload of any kind rides the hot-CAS write), blob durable and
        // non-empty.
        let (uri_a, _) = hidden
            .reader()
            .expect("reader")
            .manifest()
            .slow_vector_state_blob()
            .map(|(u, h)| (u.to_owned(), h))
            .expect("drain must stamp the slow-CAS ref");
        let (ptr_bytes, _) = hidden
            .block_on_query(hidden_storage.get(POINTER_PATH))
            .expect("read pointer object");
        assert!(
            ptr_bytes.len() <= MAX_POINTER_OBJECT_BYTES,
            "pointer object must stay tiny (id + list uri + hash); got {} bytes",
            ptr_bytes.len()
        );
        let (blob, _) = hidden
            .block_on_query(hidden_storage.get(&uri_a))
            .expect("slow blob durable");
        assert!(!blob.is_empty(), "slow blob carries the entry payload");

        // (2) optimize (drain no-op + compaction membership updates clear the
        // ref) must END re-stamped, thin-pointered, with a durable blob.
        st.optimize(&OptimizeOptions::default()).expect("optimize");
        let manifest_after = Arc::clone(hidden.reader().expect("reader").manifest());
        let (uri_b, _) = manifest_after
            .slow_vector_state_blob()
            .map(|(u, h)| (u.to_owned(), h))
            .expect("optimize must end with the ref re-stamped");
        let (blob_b, _) = hidden
            .block_on_query(hidden_storage.get(&uri_b))
            .expect("slow blob durable after optimize");
        assert!(!blob_b.is_empty());
        let (ptr_bytes_b, _) = hidden
            .block_on_query(hidden_storage.get(POINTER_PATH))
            .expect("read pointer object");
        assert!(
            ptr_bytes_b.len() <= MAX_POINTER_OBJECT_BYTES,
            "post-optimize pointer must stay tiny; got {} bytes",
            ptr_bytes_b.len()
        );
        let n_entries = manifest_after.superfiles.len();
        assert!(n_entries > 0, "hidden flat view populated");

        // (3) Hidden membership never writes manifest parts. Fresh open must
        // hydrate exclusively from the slow blob.
        let parts = hidden
            .block_on_query(hidden_storage.list_with_prefix(MANIFEST_PARTS_DIR))
            .expect("list hidden parts");
        assert!(
            parts.is_empty(),
            "hidden table must not write manifest parts"
        );
        drop(hidden);
        drop(st);

        let st2 = Supertable::open(make_options()).expect("reopen");
        let hidden2 = st2
            .reader()
            .expect("reader")
            .vector_index_table()
            .expect("hidden vector index on reopen")
            .clone();
        assert_eq!(
            hidden2
                .reader()
                .expect("reader")
                .manifest()
                .superfiles
                .len(),
            n_entries,
            "fresh open hydrated the flat view from the blob (parts deleted)"
        );
        let mut q = vec![0.0f32; dim];
        q[0] = 1.0;
        let hits = st2
            .reader()
            .expect("reader")
            .vector_hits("emb", &q, 2, VectorSearchOptions::new(), None)
            .expect("vector search on blob-hydrated manifest");
        assert!(!hits.is_empty(), "search serves from the hydrated view");
    }

    /// Commits in the metadata-cache retirement test.
    const RETIRING_COMMITS: usize = 4;
    /// Budget of the metadata cache in the retirement test: room for every
    /// version, so nothing goes by last use.
    const RETIRING_TEST_CACHE_BUDGET_BYTES: u64 = 1 << 30;

    /// A reader that opens each new version keeps only the parts the newest
    /// list names in its metadata cache: one a commit replaced goes when the
    /// next version's parts are put, not when the cache fills.
    #[test]
    fn a_reader_keeps_only_the_parts_the_newest_list_names() {
        let storage_dir = TempDir::new().expect("storage tempdir");
        let cache_dir = TempDir::new().expect("cache tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(storage_dir.path()).expect("provider"));
        let cache = MetadataDiskCache::new(
            cache_dir.path().to_path_buf(),
            RETIRING_TEST_CACHE_BUDGET_BYTES,
            None,
        )
        .expect("metadata cache");
        let producer =
            Supertable::create(default_supertable_options().with_storage(Arc::clone(&storage)))
                .expect("create");
        let mut ever_listed = HashSet::new();
        let mut newest = HashSet::new();
        for commit in 0..RETIRING_COMMITS {
            let mut writer = producer.writer().expect("writer");
            writer
                .append(&build_title_batch(&[&format!("alpha {commit}")]))
                .expect("append");
            writer.commit().expect("commit");
            let reader = Supertable::open(
                default_supertable_options()
                    .with_storage(Arc::clone(&storage))
                    .with_metadata_disk_cache(Arc::clone(&cache)),
            )
            .expect("open");
            newest = reader
                .reader()
                .expect("reader")
                .manifest()
                .get_all_list_entries()
                .iter()
                .map(|entry| entry.content_hash)
                .collect();
            ever_listed.extend(newest.iter().copied());
        }

        let replaced: Vec<_> = ever_listed.difference(&newest).collect();
        assert!(!replaced.is_empty(), "commits replaced parts");
        for hash in replaced {
            assert!(!cache.contains(hash), "a replaced part left the cache");
        }
        for hash in &newest {
            assert!(cache.contains(hash), "a listed part stays");
        }
    }

    /// Budget of the metadata cache in the vector-state cache tests.
    const VECTOR_STATE_TEST_CACHE_BUDGET_BYTES: u64 = 1 << 30;

    /// Vector dimension in the vector-state cache tests.
    const VECTOR_STATE_TEST_DIM: usize = 16;

    /// Options for a vector table stored under `dir`, with its metadata cache under `cache_dir`.
    fn vector_state_cache_options(dir: &Path, cache_dir: &Path) -> SupertableOptions {
        let item_field = Arc::new(Field::new("item", DataType::Float32, true));
        let schema = Arc::new(Schema::new(vec![
            Field::new("title", DataType::LargeUtf8, false),
            Field::new(
                "emb",
                DataType::FixedSizeList(item_field, VECTOR_STATE_TEST_DIM as i32),
                false,
            ),
        ]));
        let pool = Arc::new(
            rayon::ThreadPoolBuilder::new()
                .num_threads(1)
                .build()
                .expect("pool"),
        );
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir).expect("provider"));
        let cache = MetadataDiskCache::new(
            cache_dir.join("manifest-parts"),
            VECTOR_STATE_TEST_CACHE_BUDGET_BYTES,
            None,
        )
        .expect("metadata cache");
        SupertableOptions::new(
            schema,
            vec![FtsConfig::new("title")],
            vec![VectorConfig {
                column: "emb".into(),
                dim: VECTOR_STATE_TEST_DIM,
                rot_seed: 7,
                metric: Metric::Cosine,
                rerank_codec: RerankCodec::Sq8Residual,
                provided_centroids: None,
            }],
        )
        .expect("valid options")
        .with_storage(storage)
        .with_writer_pool(pool)
        .with_metadata_disk_cache(cache)
    }

    /// Commit one row titled `title` to a table made by [`vector_state_cache_options`].
    fn commit_vector_state_row(st: &Supertable, title: &str) {
        let item_field = Arc::new(Field::new("item", DataType::Float32, true));
        let titles = LargeStringArray::from(vec![title.to_owned()]);
        let flat = Float32Array::from(vec![1.0f32; VECTOR_STATE_TEST_DIM]);
        let fsl = FixedSizeListArray::new(
            item_field,
            VECTOR_STATE_TEST_DIM as i32,
            Arc::new(flat),
            None,
        );
        let batch = RecordBatch::try_new(
            st.options().schema.clone(),
            vec![
                Arc::new(titles) as Arc<dyn Array>,
                Arc::new(fsl) as Arc<dyn Array>,
            ],
        )
        .expect("batch");
        let mut w = st.writer().expect("writer");
        w.append(&batch).expect("append");
        w.commit().expect("commit");
    }

    /// The hidden vector index of `st`.
    fn hidden_vector_index(st: &Supertable) -> Arc<Supertable> {
        st.reader()
            .expect("reader")
            .vector_index_table()
            .expect("hidden vector index")
            .clone()
    }

    /// The metadata cache of a hidden vector index.
    fn hidden_index_cache(hidden: &Supertable) -> Arc<MetadataDiskCache> {
        Arc::clone(
            hidden
                .reader()
                .expect("reader")
                .manifest()
                .options
                .metadata_disk_cache
                .as_ref()
                .expect("hidden index metadata cache"),
        )
    }

    #[test]
    fn a_reopened_table_reads_its_vector_state_from_disk() {
        let dir = TempDir::new().expect("tempdir");
        let cache_dir = TempDir::new().expect("cache tempdir");
        let st = Supertable::create(vector_state_cache_options(dir.path(), cache_dir.path()))
            .expect("create");
        for title in ["alpha", "beta"] {
            commit_vector_state_row(&st, title);
        }
        st.drain_vectors_to_cells_sync().expect("drain");
        drop(st);

        let st2 = Supertable::open(vector_state_cache_options(dir.path(), cache_dir.path()))
            .expect("reopen");
        let stats = hidden_index_cache(&hidden_vector_index(&st2)).stats();
        assert!(stats.n_hits > 0, "{stats:?}");
        assert_eq!(stats.n_misses, 0, "{stats:?}");
    }

    #[test]
    fn a_reclaimed_vector_state_leaves_the_cache() {
        let dir = TempDir::new().expect("tempdir");
        let cache_dir = TempDir::new().expect("cache tempdir");
        let st = Supertable::create(vector_state_cache_options(dir.path(), cache_dir.path()))
            .expect("create");
        commit_vector_state_row(&st, "alpha");
        st.drain_vectors_to_cells_sync().expect("first drain");
        let hidden = hidden_vector_index(&st);
        let generation = |hidden: &Supertable| {
            let manifest = hidden.inner().manifest.load_full();
            let (_, blob) = manifest.slow_vector_state_blob().expect("state blob");
            let section = manifest
                .slow_vector_state_centroids_blob()
                .expect("centroid section")
                .content_hash;
            [blob, section]
        };
        let first = generation(&hidden);
        let cache = hidden_index_cache(&hidden);
        assert!(first.iter().all(|hash| cache.contains(hash)));

        commit_vector_state_row(&st, "beta");
        st.drain_vectors_to_cells_sync().expect("second drain");
        let second = generation(&hidden);
        let superseded = hidden.inner().take_superseded();
        hidden
            .block_on_query(reclaim(hidden.inner(), superseded))
            .expect("reclaim");

        assert!(
            first.iter().all(|hash| !cache.contains(hash)),
            "the replaced generation leaves the cache"
        );
        assert!(
            second.iter().all(|hash| cache.contains(hash)),
            "the current generation stays"
        );
    }

    /// Incremental drain: each drain consumes only user commits not already in
    /// the hidden manifest's `drained_ranges`, and a drain with no new commits
    /// is a no-op (no re-drive, no duplicate cells). The distinguishing signal
    /// is the *third* drain: with incrementality it adds nothing; without it,
    /// it would re-drain everything and append another per-cell file.
    #[test]
    fn incremental_drain_skips_already_drained_commits() {
        use std::{collections::HashMap, sync::Arc};

        use arrow_array::{Array, FixedSizeListArray, Float32Array, LargeStringArray};
        use arrow_schema::{DataType, Field, Schema};

        use crate::superfile::{
            builder::{FtsConfig, VectorConfig},
            vector::{distance::Metric, rerank_codec::RerankCodec},
        };

        let dim = 16usize;
        let item_field = Arc::new(Field::new("item", DataType::Float32, true));
        let schema = Arc::new(Schema::new(vec![
            Field::new("title", DataType::LargeUtf8, false),
            Field::new(
                "emb",
                DataType::FixedSizeList(item_field.clone(), dim as i32),
                false,
            ),
        ]));
        let pool = Arc::new(
            rayon::ThreadPoolBuilder::new()
                .num_threads(1)
                .build()
                .expect("pool"),
        );
        let dir = TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let options = SupertableOptions::new(
            schema.clone(),
            vec![FtsConfig::new("title")],
            vec![VectorConfig {
                column: "emb".into(),
                dim,
                rot_seed: 7,
                metric: Metric::Cosine,
                rerank_codec: RerankCodec::Sq8Residual,
                provided_centroids: None,
            }],
        )
        .expect("valid options")
        .with_storage(storage)
        .with_writer_pool(pool);
        let st = Supertable::create(options).expect("create");

        let commit = |tag: &str| {
            let titles = LargeStringArray::from(vec![format!("doc-{tag}")]);
            let flat = Float32Array::from(vec![1.0f32; dim]);
            let fsl = FixedSizeListArray::new(item_field.clone(), dim as i32, Arc::new(flat), None);
            let batch = arrow_array::RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(titles) as Arc<dyn Array>,
                    Arc::new(fsl) as Arc<dyn Array>,
                ],
            )
            .expect("batch");
            let mut w = st.writer().expect("writer");
            w.append(&batch).expect("append");
            w.commit().expect("commit");
        };
        let cell_files = || -> usize {
            let hidden = st
                .reader()
                .expect("reader")
                .vector_index_table()
                .expect("hidden index")
                .clone();
            let reader = hidden.reader().expect("reader");
            let manifest = reader.manifest();
            let mut by_cell = HashMap::<Vec<u8>, usize>::new();
            for e in manifest.superfiles.iter() {
                *by_cell.entry(e.partition_key.clone()).or_default() += 1;
            }
            by_cell.values().copied().max().unwrap_or(0)
        };

        // Commit A, drain → one cell file; the commit's version is now drained.
        commit("a");
        st.drain_vectors_to_cells_sync().expect("drain 1");
        assert_eq!(cell_files(), 1, "first drain populates the cell");
        let hidden = st
            .reader()
            .expect("reader")
            .vector_index_table()
            .expect("hidden index")
            .clone();
        assert!(
            !hidden
                .reader()
                .expect("reader")
                .manifest()
                .get_drained_ranges()
                .is_empty(),
            "drain must record progress in drained_ranges"
        );

        // Commit B, drain → only B is new, so exactly one more cell file.
        commit("b");
        st.drain_vectors_to_cells_sync().expect("drain 2");
        assert_eq!(cell_files(), 2, "second drain consumes only the new commit");

        // No new commit: the third drain is a NO-OP (incrementality).
        st.drain_vectors_to_cells_sync().expect("drain 3 (no-op)");
        assert_eq!(
            cell_files(),
            2,
            "drain with nothing new must not re-drive already-drained commits"
        );
        // Watermark stays a single genesis-anchored interval (contiguous commits).
        let hidden = st
            .reader()
            .expect("reader")
            .vector_index_table()
            .expect("hidden index")
            .clone();
        assert_eq!(
            hidden
                .reader()
                .expect("reader")
                .manifest()
                .get_drained_ranges()
                .intervals()
                .len(),
            1,
            "contiguous commits must leave drained_ranges as one interval"
        );
    }

    #[test]
    fn hidden_ivf_compaction_collapses_per_cell() {
        use std::{collections::HashMap, sync::Arc};

        use arrow_array::{Array, FixedSizeListArray, Float32Array, LargeStringArray};
        use arrow_schema::{DataType, Field, Schema};

        use crate::{
            config::CompactionSettings,
            superfile::{
                builder::{FtsConfig, VectorConfig},
                vector::{distance::Metric, layout::VectorLayout, rerank_codec::RerankCodec},
            },
        };

        let dim = 128usize;
        let item_field = Arc::new(Field::new("item", DataType::Float32, true));
        let schema = Arc::new(Schema::new(vec![
            Field::new("title", DataType::LargeUtf8, false),
            Field::new(
                "emb",
                DataType::FixedSizeList(item_field.clone(), dim as i32),
                false,
            ),
        ]));
        let pool = Arc::new(
            rayon::ThreadPoolBuilder::new()
                .num_threads(1)
                .build()
                .expect("pool"),
        );
        let dir = TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let options = SupertableOptions::new(
            schema.clone(),
            vec![FtsConfig::new("title")],
            vec![VectorConfig {
                column: "emb".into(),
                dim,
                rot_seed: 7,
                metric: Metric::Cosine,
                rerank_codec: RerankCodec::Sq8Residual,
                provided_centroids: None,
            }],
        )
        .expect("valid options")
        .with_storage(storage)
        .with_writer_pool(pool);
        let st = Supertable::create(options).expect("create");

        let rows_per_commit = 8usize;
        for commit in 0..3 {
            let titles = LargeStringArray::from(
                (0..rows_per_commit)
                    .map(|row| format!("doc-{commit}-{row}"))
                    .collect::<Vec<_>>(),
            );
            let flat = Float32Array::from(vec![1.0f32; rows_per_commit * dim]);
            let fsl = FixedSizeListArray::new(item_field.clone(), dim as i32, Arc::new(flat), None);
            let batch = arrow_array::RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(titles) as Arc<dyn Array>,
                    Arc::new(fsl) as Arc<dyn Array>,
                ],
            )
            .expect("batch");

            let mut w = st.writer().expect("writer");
            w.append(&batch).expect("append");
            w.commit().expect("commit");
            // Phase B: drain after each commit; each drain appends a file per
            // cell, accumulating the per-cell superfiles compaction collapses.
            st.drain_vectors_to_cells_sync().expect("drain to cells");
        }

        let hidden = st
            .reader()
            .expect("reader")
            .vector_index_table()
            .expect("hidden vector index")
            .clone();
        let count_by_shard = |manifest: &crate::supertable::manifest::ManifestSnapshot| -> usize {
            let mut by_shard = HashMap::<Vec<u8>, usize>::new();
            for entry in manifest.superfiles.iter() {
                if entry.vector_layout != VectorLayout::MultiCellIvf
                    && entry.vector_layout != VectorLayout::Ivf
                {
                    continue;
                }
                *by_shard.entry(entry.partition_key.clone()).or_default() += 1;
            }
            by_shard.values().copied().max().unwrap_or(0)
        };
        let before = count_by_shard(hidden.reader().expect("reader").manifest());
        assert!(
            before >= 2,
            "need multiple drained packed shards before compaction, got {before}"
        );

        // Merge off on the user table's pass must reach the hidden index too.
        let no_merge = CompactionSettings {
            steps: CompactionSteps {
                merge_superfiles: false,
                ..CompactionSteps::default()
            },
            ..CompactionSettings::default()
        };
        st.compact(&no_merge).expect("compact with merge off");
        assert_eq!(
            count_by_shard(hidden.reader().expect("reader").manifest()),
            before,
            "merge step off must leave the hidden shards alone"
        );

        let cfg = CompactionSettings {
            target_superfile_size_mb: 1,
            min_fill_percent: 1,
            ..CompactionSettings::default()
        };
        hidden.compact(&cfg).expect("hidden compact");

        let after_reader = hidden.reader().expect("reader");
        let after_manifest = after_reader.manifest();
        let after = count_by_shard(after_manifest);
        assert!(
            after < before,
            "compaction should collapse packed shards: before={before} after={after}"
        );
        for entry in &after_manifest.superfiles {
            assert!(
                entry.vector_layout == VectorLayout::MultiCellIvf
                    || entry.vector_layout == VectorLayout::Ivf,
                "unexpected layout {:?}",
                entry.vector_layout
            );
            assert!(
                entry
                    .subsection_offsets
                    .as_ref()
                    .and_then(|o| o.vec)
                    .is_some(),
                "compacted hidden entry {:?} missing vec subsection",
                entry.uri
            );
        }
        let hits = st
            .reader()
            .expect("reader")
            .vector_hits(
                "emb",
                &vec![1.0f32; dim],
                3,
                crate::superfile::reader::VectorSearchOptions::new(),
                None,
            )
            .expect("vector search after hidden compaction");
        assert!(
            !hits.is_empty(),
            "vector search should still work after hidden compaction"
        );
    }

    #[test]
    fn ensure_fresh_under_strong_consistency_refreshes_against_storage() {
        let dir = TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let options = opts()
            .with_storage(storage)
            .with_read_consistency(Consistency::Strong);
        let st = Supertable::create(options).expect("create storage-backed handle");
        let r = st.reader().expect("reader");
        assert_eq!(r.n_superfiles(), 0);
        // A direct refresh likewise reports no newer manifest.
        let advanced = bridge_sync_to_async(st.refresh()).expect("refresh against empty store");
        assert!(!advanced, "no commit yet ⇒ refresh finds nothing newer");
    }

    /// A [`StorageProvider`] that fails the manifest-pointer probe on demand and
    /// delegates everything else. Models a transient object-store read error
    /// landing on exactly the per-query freshness check, so a test can pin down
    /// how the read path reacts to it.
    #[derive(Debug)]
    struct FailPointerProbe {
        inner: Arc<dyn StorageProvider>,
        fail: AtomicBool,
    }

    impl FailPointerProbe {
        fn new(inner: Arc<dyn StorageProvider>) -> Arc<Self> {
            Arc::new(Self {
                inner,
                fail: AtomicBool::new(false),
            })
        }

        fn set_failing(&self, failing: bool) {
            self.fail.store(failing, Ordering::SeqCst);
        }

        fn should_fail(&self, uri: &str) -> bool {
            self.fail.load(Ordering::SeqCst) && uri.ends_with(POINTER_PATH)
        }

        fn injected(uri: &str) -> StorageError {
            StorageError::TransientExhausted {
                uri: uri.to_string(),
                source: "injected pointer-probe fault".into(),
            }
        }
    }

    #[async_trait]
    impl StorageProvider for FailPointerProbe {
        async fn head(&self, uri: &str) -> Result<ObjectMeta, StorageError> {
            self.inner.head(uri).await
        }

        async fn get(&self, uri: &str) -> Result<(Bytes, ObjectMeta), StorageError> {
            if self.should_fail(uri) {
                return Err(Self::injected(uri));
            }
            self.inner.get(uri).await
        }

        async fn get_if_none_match(
            &self,
            uri: &str,
            etag: &str,
        ) -> Result<Option<(Bytes, ObjectMeta)>, StorageError> {
            if self.should_fail(uri) {
                return Err(Self::injected(uri));
            }
            self.inner.get_if_none_match(uri, etag).await
        }

        async fn get_range(&self, uri: &str, range: Range<u64>) -> Result<Bytes, StorageError> {
            self.inner.get_range(uri, range).await
        }

        async fn tail(&self, uri: &str, len: u64) -> Result<(Bytes, u64), StorageError> {
            self.inner.tail(uri, len).await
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

        async fn list_with_prefix_metadata(
            &self,
            prefix: &str,
        ) -> Result<Vec<(String, ObjectMeta)>, StorageError> {
            self.inner.list_with_prefix_metadata(prefix).await
        }
    }

    fn title_batch(titles: &[&str]) -> RecordBatch {
        use arrow_array::LargeStringArray;
        RecordBatch::try_new(
            schema(),
            vec![Arc::new(LargeStringArray::from(titles.to_vec()))],
        )
        .expect("title batch")
    }

    fn bm25_title_hits(table: &Supertable, query: &str) -> usize {
        use crate::superfile::fts::reader::BoolMode;
        table
            .bm25_search(
                "title",
                query,
                10,
                Bm25SearchOptions::new().with_mode(BoolMode::Or),
                None,
            )
            .expect("bm25 search")
            .iter()
            .map(|b| b.num_rows())
            .sum()
    }

    /// Regression: under `Strong`, a read whose per-query pointer re-check fails
    /// must error rather than silently serve a snapshot pinned before a commit
    /// it hasn't observed — which would return that commit's rows as an empty
    /// result. Mirrors one handle pinned at an older manifest while another
    /// writer commits, then hitting a transient object-store error on its next
    /// refresh probe.
    #[test]
    fn strong_read_fails_closed_when_the_pointer_probe_fails() {
        let dir = TempDir::new().expect("tempdir");
        let inner: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));

        // A separate writer commits v1.
        let producer = Supertable::create(opts().with_storage(Arc::clone(&inner))).expect("create");
        let mut w = producer.writer().expect("writer");
        w.append(&title_batch(&["initial"])).expect("append v1");
        w.commit().expect("commit v1");
        drop(w);

        // The consumer reads the same table through the fault wrapper, Strong.
        let fault = FailPointerProbe::new(Arc::clone(&inner));
        let consumer = Supertable::open(
            opts()
                .with_storage(Arc::clone(&fault) as Arc<dyn StorageProvider>)
                .with_read_consistency(Consistency::Strong),
        )
        .expect("open");
        // A first read pins v1 and captures its pointer etag.
        assert_eq!(bm25_title_hits(&consumer, "initial"), 1, "sees v1");

        // The producer commits v2 with a row the consumer hasn't observed.
        let mut w = producer.writer().expect("writer");
        w.append(&title_batch(&["added"])).expect("append v2");
        w.commit().expect("commit v2");
        drop(w);

        // The consumer's next Strong read has its pointer probe fail. It must
        // NOT serve the pinned v1 snapshot (which misses "added"); it must
        // surface the failure so the caller can retry rather than receive
        // stale data.
        fault.set_failing(true);
        let err = consumer
            .reader()
            .expect_err("a Strong read must fail closed when its refresh cannot complete");
        assert!(
            matches!(err, ManifestLoadError::Storage(_)),
            "expected a storage error from the failed probe, got {err:?}"
        );

        // Once the probe recovers, the same read refreshes to v2 and sees it —
        // the failure was transient, not a poisoned handle.
        fault.set_failing(false);
        assert_eq!(
            bm25_title_hits(&consumer, "added"),
            1,
            "recovers to v2 after the probe heals"
        );
    }

    /// A [`StorageProvider`] that fails to read the manifest *list* on demand
    /// while letting the pointer probe through — models the pointer advancing
    /// before its manifest is readable by this process, so the failure lands
    /// inside `load_with_pointer`, after the pointer re-check succeeded.
    #[derive(Debug)]
    struct FailManifestGet {
        inner: Arc<dyn StorageProvider>,
        fail: AtomicBool,
    }

    impl FailManifestGet {
        fn new(inner: Arc<dyn StorageProvider>) -> Arc<Self> {
            Arc::new(Self {
                inner,
                fail: AtomicBool::new(false),
            })
        }
        fn set_failing(&self, failing: bool) {
            self.fail.store(failing, Ordering::SeqCst);
        }
        // The manifest list is `manifest/manifest-NNNNNN.json`; the pointer
        // (`_supertable/current`) and parts (`manifest_parts/part-…`) don't
        // contain `manifest-`, so only the list read is faulted.
        fn should_fail(&self, uri: &str) -> bool {
            self.fail.load(Ordering::SeqCst) && uri.contains("manifest-")
        }
        fn injected(uri: &str) -> StorageError {
            StorageError::TransientExhausted {
                uri: uri.to_string(),
                source: "injected manifest-list fault".into(),
            }
        }
    }

    #[async_trait]
    impl StorageProvider for FailManifestGet {
        async fn head(&self, uri: &str) -> Result<ObjectMeta, StorageError> {
            self.inner.head(uri).await
        }
        async fn get(&self, uri: &str) -> Result<(Bytes, ObjectMeta), StorageError> {
            if self.should_fail(uri) {
                return Err(Self::injected(uri));
            }
            self.inner.get(uri).await
        }
        async fn get_if_none_match(
            &self,
            uri: &str,
            etag: &str,
        ) -> Result<Option<(Bytes, ObjectMeta)>, StorageError> {
            self.inner.get_if_none_match(uri, etag).await
        }
        async fn get_range(&self, uri: &str, range: Range<u64>) -> Result<Bytes, StorageError> {
            self.inner.get_range(uri, range).await
        }
        async fn tail(&self, uri: &str, len: u64) -> Result<(Bytes, u64), StorageError> {
            self.inner.tail(uri, len).await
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
        async fn list_with_prefix_metadata(
            &self,
            prefix: &str,
        ) -> Result<Vec<(String, ObjectMeta)>, StorageError> {
            self.inner.list_with_prefix_metadata(prefix).await
        }
    }

    /// Regression: a refresh whose pointer probe *succeeds* but whose manifest
    /// load *fails* must not advance the last-seen pointer etag. If it did, the
    /// next conditional probe would answer `NotModified` and never retry the
    /// load — pinning the handle to the pre-commit manifest and serving its rows
    /// as empty even after the load could succeed.
    #[test]
    fn strong_read_recovers_after_a_manifest_load_failure() {
        let dir = TempDir::new().expect("tempdir");
        let inner: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));

        // A writer commits v1.
        let producer = Supertable::create(opts().with_storage(Arc::clone(&inner))).expect("create");
        let mut w = producer.writer().expect("writer");
        w.append(&title_batch(&["initial"])).expect("append v1");
        w.commit().expect("commit v1");
        drop(w);

        // The consumer reads through the manifest-fault wrapper, Strong.
        let fault = FailManifestGet::new(Arc::clone(&inner));
        let consumer = Supertable::open(
            opts()
                .with_storage(Arc::clone(&fault) as Arc<dyn StorageProvider>)
                .with_read_consistency(Consistency::Strong),
        )
        .expect("open");
        // First read pins v1 and captures its pointer etag.
        assert_eq!(bm25_title_hits(&consumer, "initial"), 1, "sees v1");

        // The producer commits v2.
        let mut w = producer.writer().expect("writer");
        w.append(&title_batch(&["added"])).expect("append v2");
        w.commit().expect("commit v2");
        drop(w);

        // The consumer's next Strong read reaches the new pointer but its
        // manifest load fails — it must surface the error, not silently pin.
        fault.set_failing(true);
        let err = consumer
            .reader()
            .expect_err("a Strong read must fail closed when the manifest load fails");
        assert!(
            matches!(err, ManifestLoadError::Storage(_)),
            "expected a storage error from the failed load, got {err:?}"
        );

        // Once the load heals, the same read must refresh to v2 — i.e. the failed
        // load did NOT poison the pointer etag into a permanent `NotModified`.
        fault.set_failing(false);
        assert_eq!(
            bm25_title_hits(&consumer, "added"),
            1,
            "recovers to v2 after a transient manifest-load failure"
        );
    }

    /// The mirror under `BoundedStaleness`: a failed probe is tolerated by
    /// contract, so the read still succeeds, serving the last good snapshot.
    /// Confirms the fail-closed change is scoped to `Strong` and did not turn
    /// best-effort freshness into a hard failure.
    #[test]
    fn bounded_staleness_read_tolerates_a_failing_pointer_probe() {
        let dir = TempDir::new().expect("tempdir");
        let inner: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let producer = Supertable::create(opts().with_storage(Arc::clone(&inner))).expect("create");
        let mut w = producer.writer().expect("writer");
        w.append(&title_batch(&["initial"])).expect("append");
        w.commit().expect("commit");
        drop(w);

        // Window 0 ⇒ every query re-checks the pointer, just like Strong — the
        // only difference under test is how a failed check is handled.
        let fault = FailPointerProbe::new(Arc::clone(&inner));
        let consumer = Supertable::open(
            opts()
                .with_storage(Arc::clone(&fault) as Arc<dyn StorageProvider>)
                .with_read_consistency(Consistency::BoundedStaleness(Duration::from_secs(0))),
        )
        .expect("open");
        assert_eq!(bm25_title_hits(&consumer, "initial"), 1);

        // With the probe failing, the bounded-staleness read still succeeds:
        // staleness is acceptable, so it serves the pinned snapshot.
        fault.set_failing(true);
        assert_eq!(
            bm25_title_hits(&consumer, "initial"),
            1,
            "bounded staleness serves the last good snapshot when the probe fails"
        );
    }

    /// The pointer read an open makes is the handle's first freshness check:
    /// a query right after the open, inside the staleness window, reads the
    /// pointer no second time. With a window of zero the first query still
    /// reads it, so the open's read only starts the window.
    #[test]
    fn the_first_query_after_an_open_counts_the_opens_pointer_read() {
        let dir = TempDir::new().expect("tempdir");
        let inner: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let producer = Supertable::create(opts().with_storage(Arc::clone(&inner))).expect("create");
        let mut w = producer.writer().expect("writer");
        w.append(&title_batch(&["initial"])).expect("append");
        w.commit().expect("commit");
        drop(w);

        for (window, pointer_reads) in [(Duration::from_secs(3600), 0), (Duration::ZERO, 1)] {
            let faults = FaultStorage::wrap(Arc::clone(&inner));
            let consumer = Supertable::open(
                opts()
                    .with_storage(Arc::clone(&faults) as Arc<dyn StorageProvider>)
                    .with_read_consistency(Consistency::BoundedStaleness(window)),
            )
            .expect("open");
            // A failed probe is tolerated under bounded staleness, so the
            // query succeeds either way and the count says whether it probed.
            faults.fail(FaultOp::Get, POINTER_PATH, usize::MAX);
            assert_eq!(bm25_title_hits(&consumer, "initial"), 1);
            assert_eq!(
                faults.fired(),
                pointer_reads,
                "pointer reads by the first query after an open, window {window:?}"
            );
        }
    }

    /// A staleness window no test step outlasts; the tests age a handle's last pointer read
    /// instead of waiting.
    const READ_AHEAD_WINDOW: Duration = Duration::from_secs(600);
    /// Longest a test waits for a background read to start or to land.
    const READ_AHEAD_DEADLINE: Duration = Duration::from_secs(30);

    /// A one-row table, a handle on it that reads through `FaultStorage` under `consistency`, and
    /// a second row, "later", another handle committed since.
    fn behind_a_peers_commit(consistency: Consistency) -> (TempDir, Arc<FaultStorage>, Supertable) {
        let dir = TempDir::new().expect("tempdir");
        // Its own meter: the default one counts every table in the process.
        let meter = Arc::new(UsageMeter::default());
        let inner: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new_with_meter(dir.path(), meter).expect("provider"));
        let producer = Supertable::create(opts().with_storage(Arc::clone(&inner))).expect("create");
        let commit = |title: &str| {
            let mut w = producer.writer().expect("writer");
            w.append(&title_batch(&[title])).expect("append");
            w.commit().expect("commit");
        };
        commit("initial");
        let faults = FaultStorage::wrap(inner);
        let consumer = Supertable::open(
            opts()
                .with_storage(Arc::clone(&faults) as Arc<dyn StorageProvider>)
                .with_read_consistency(consistency),
        )
        .expect("open");
        commit("later");
        (dir, faults, consumer)
    }

    /// Make `table`'s last pointer read, and its last read ahead, look `age` old.
    fn age_pointer_read(table: &Supertable, age: Duration) {
        let then = Instant::now()
            .checked_sub(age)
            .expect("the clock goes back that far");
        *table.last_pointer_check() = Some(then);
        let mut ahead = table.inner.pointer_read_ahead.blocking_lock();
        *ahead = ahead.map(|_| then);
    }

    /// Wait for the read ahead under way on `table`, if any, to end.
    fn read_ahead_ended(table: &Supertable) {
        drop(table.inner.pointer_read_ahead.blocking_lock());
    }

    /// Past half the window, a query answers from its snapshot while the pointer is read behind
    /// it, and one held read is the only one however many queries run. Once it lands, queries see
    /// the peer's commit, and the window counts from the read's start. The read is metered as
    /// background I/O.
    #[test]
    fn a_query_past_half_the_window_reads_the_pointer_ahead() {
        let (_dir, faults, consumer) =
            behind_a_peers_commit(Consistency::BoundedStaleness(READ_AHEAD_WINDOW));
        let (started_tx, started_rx) = channel::<()>();
        let (release_tx, release_rx) = channel::<()>();
        faults.before(FaultOp::Get, POINTER_PATH, move || {
            let _ = started_tx.send(());
            let _ = release_rx.recv_timeout(READ_AHEAD_DEADLINE);
        });

        age_pointer_read(&consumer, READ_AHEAD_WINDOW / 4);
        assert_eq!(bm25_title_hits(&consumer, "later"), 0);
        assert!(
            started_rx.try_recv().is_err(),
            "nothing is read before half the window"
        );

        age_pointer_read(&consumer, READ_AHEAD_WINDOW * 3 / 4);
        let aged = *consumer.last_pointer_check();
        let before = faults.usage_meter().snapshot();
        assert_eq!(
            bm25_title_hits(&consumer, "later"),
            0,
            "the query did not wait"
        );
        started_rx
            .recv_timeout(READ_AHEAD_DEADLINE)
            .expect("the query started a pointer read");
        let held = Instant::now();
        // A second read would fail on this rule, which `fired` counts.
        faults.fail(FaultOp::Get, POINTER_PATH, usize::MAX);
        assert_eq!(bm25_title_hits(&consumer, "later"), 0);
        assert_eq!(
            *consumer.last_pointer_check(),
            aged,
            "a read under way counts for nothing"
        );
        faults.clear();
        release_tx.send(()).expect("release the held read");
        read_ahead_ended(&consumer);

        assert_eq!(faults.fired(), 0, "one read ahead at a time");
        let read = faults.usage_meter().snapshot().since(&before);
        assert!(read.bg_get_count > 0, "{read:?}");
        assert_eq!(read.class_io(UriClass::UserManifest).get_count, 0);
        assert_eq!(bm25_title_hits(&consumer, "later"), 1);
        let last = *consumer.last_pointer_check();
        assert!(last > aged && last < Some(held), "counts from its start");
    }

    /// A read ahead that fails leaves the window running from the last read that succeeded, is
    /// not repeated within half a window, and a query past the window reads the pointer itself.
    #[test]
    fn a_failed_read_ahead_leaves_the_window_to_the_next_query() {
        let (_dir, faults, consumer) =
            behind_a_peers_commit(Consistency::BoundedStaleness(READ_AHEAD_WINDOW));
        age_pointer_read(&consumer, READ_AHEAD_WINDOW * 3 / 4);
        let aged = *consumer.last_pointer_check();
        faults.fail(FaultOp::Get, POINTER_PATH, usize::MAX);
        for _ in 0..3 {
            assert_eq!(bm25_title_hits(&consumer, "later"), 0);
            read_ahead_ended(&consumer);
        }
        assert_eq!(
            faults.fired(),
            1,
            "a failed read is not repeated by every query"
        );
        assert_eq!(*consumer.last_pointer_check(), aged);

        faults.clear();
        age_pointer_read(&consumer, READ_AHEAD_WINDOW * 2);
        assert_eq!(
            bm25_title_hits(&consumer, "later"),
            1,
            "past the window a query waits"
        );
    }

    /// `Snapshot` never reads the pointer, and `Strong` reads it itself before each query.
    #[test]
    fn only_a_staleness_window_reads_the_pointer_ahead() {
        for (consistency, hits) in [(Consistency::Snapshot, 0), (Consistency::Strong, 1)] {
            let (_dir, _faults, consumer) = behind_a_peers_commit(consistency);
            age_pointer_read(&consumer, READ_AHEAD_WINDOW);
            assert_eq!(bm25_title_hits(&consumer, "later"), hits, "{consistency:?}");
            assert_eq!(*consumer.inner.pointer_read_ahead.blocking_lock(), None);
        }
    }

    /// A table with a vector index is left to read its pointer when it is due, as its hidden
    /// index is, so a search never pairs snapshots that moved apart behind it.
    #[test]
    fn a_table_with_a_vector_index_is_not_read_ahead() {
        let dir = TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let st = Supertable::create(
            small_vector_options(storage)
                .with_read_consistency(Consistency::BoundedStaleness(READ_AHEAD_WINDOW)),
        )
        .expect("create");
        let hidden = st.vector_index_table().expect("hidden index");
        for table in [&st, hidden.as_ref()] {
            age_pointer_read(table, READ_AHEAD_WINDOW * 3 / 4);
        }
        st.reader().expect("reader");
        st.block_on_query(hidden.ensure_fresh_async());
        for table in [&st, hidden.as_ref()] {
            assert_eq!(*table.inner.pointer_read_ahead.blocking_lock(), None);
        }
    }

    /// Rows of distinct words in [`an_open_waits_for_the_block_indexes_it_reads_ahead`]:
    /// enough to make a term index slice too large to be read whole, so its block index is read
    /// ahead.
    const RANGED_SLICE_ROWS: usize = 40_000;
    /// How long that test lets an open take before calling it stuck.
    const OPEN_STUCK_AFTER: Duration = Duration::from_secs(30);
    /// How long that test watches an open whose block index reads are held, to see it wait.
    const OPEN_WAITS_FOR: Duration = Duration::from_millis(300);

    /// An open reads its term index's root and then, within one round, its slices' block
    /// indexes, and returns once they are in: a table opened while those reads are held waits
    /// for them, and opens once they go on.
    #[test]
    fn an_open_waits_for_the_block_indexes_it_reads_ahead() {
        let dir = TempDir::new().expect("tempdir");
        let local: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let producer = Supertable::create(opts().with_storage(Arc::clone(&local))).expect("create");
        let words: Vec<String> = (0..RANGED_SLICE_ROWS)
            .map(|i| format!("w{i:06}x"))
            .collect();
        let titles: Vec<&str> = words.iter().map(String::as_str).collect();
        let mut w = producer.writer().expect("writer");
        w.append(&title_batch(&titles)).expect("append");
        w.commit().expect("commit");
        drop(w);
        drop(producer);

        let slow = SlowStorage::wrap(Arc::clone(&local), Duration::ZERO);
        slow.hold_reads_of("term-index/slice-");
        let storage = Arc::clone(&slow) as Arc<dyn StorageProvider>;
        let (opened, open) = mpsc::channel();
        thread::spawn(move || {
            drop(opened.send(Supertable::open(opts().with_storage(storage)).map(drop)));
        });
        let held = open.recv_timeout(OPEN_WAITS_FOR);
        let read_ahead_started = slow.reads_of("term-index/slice-") > 0;
        slow.release_reads();
        assert!(held.is_err(), "the open waits for its block index reads");
        assert!(read_ahead_started, "the open reads a block index ahead");
        open.recv_timeout(OPEN_STUCK_AFTER)
            .expect("the open returns once its reads go on")
            .expect("open");
    }

    /// An open keeps the etag of the pointer it read, so the handle's first
    /// probe is a conditional read the store can answer without a body.
    #[test]
    fn an_open_keeps_the_etag_of_the_pointer_it_read() {
        let dir = TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let producer =
            Supertable::create(opts().with_storage(Arc::clone(&storage))).expect("create");
        let mut w = producer.writer().expect("writer");
        w.append(&title_batch(&["initial"])).expect("append");
        w.commit().expect("commit");
        drop(w);

        let consumer = Supertable::open(opts().with_storage(Arc::clone(&storage))).expect("open");
        let pointer = shared_io_runtime()
            .block_on(storage.head(POINTER_PATH))
            .expect("head pointer");
        assert!(pointer.etag.is_some(), "the store gives etags");
        assert_eq!(
            *consumer
                .inner
                .last_pointer_etag
                .lock()
                .expect("last_pointer_etag mutex poisoned"),
            pointer.etag
        );
    }

    /// An open reads the term index's root, so the first text query after it
    /// routes without reading the root itself.
    #[test]
    fn an_open_reads_the_term_index_root_for_the_first_query() {
        let dir = TempDir::new().expect("tempdir");
        let inner: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let producer = Supertable::create(opts().with_storage(Arc::clone(&inner))).expect("create");
        let mut w = producer.writer().expect("writer");
        w.append(&title_batch(&["routed"])).expect("append");
        w.commit().expect("commit");
        drop(w);

        let faults = FaultStorage::wrap(Arc::clone(&inner));
        let consumer = Supertable::open(
            opts()
                .with_storage(Arc::clone(&faults) as Arc<dyn StorageProvider>)
                .with_read_consistency(Consistency::Snapshot),
        )
        .expect("open");
        assert!(
            consumer.inner.manifest.load().term_index_ref().is_some(),
            "the committed table has a term index"
        );
        faults.fail(FaultOp::Get, "term-index/root-", usize::MAX);
        faults.fail(FaultOp::GetRange, "term-index/root-", usize::MAX);
        assert_eq!(bm25_title_hits(&consumer, "routed"), 1);
        assert_eq!(faults.fired(), 0, "the first query read the root itself");
    }

    /// Regression: a mutation must resolve its target set against the latest
    /// committed manifest even under `BoundedStaleness`, where a plain read
    /// would serve a snapshot behind a peer's commit. Resolving the predicate
    /// against such a snapshot would miss the peer-committed row and silently
    /// drop its tombstone — a lost delete, or (for update) the old version left
    /// live beside its replacement.
    #[test]
    fn a_mutation_resolves_its_target_against_a_peers_commit_under_bounded_staleness() {
        use datafusion::prelude::{col, lit};

        let dir = TempDir::new().expect("tempdir");
        let inner: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));

        // Producer creates the table and commits one row.
        let producer = Supertable::create(opts().with_storage(Arc::clone(&inner))).expect("create");
        let mut w = producer.writer().expect("writer");
        w.append(&title_batch(&["keep"])).expect("append keep");
        w.commit().expect("commit keep");
        drop(w);

        // Consumer opens under BoundedStaleness with a window long enough that a
        // plain read never re-probes for the rest of the test.
        let consumer = Supertable::open(
            opts()
                .with_storage(Arc::clone(&inner))
                .with_read_consistency(Consistency::BoundedStaleness(Duration::from_secs(3600))),
        )
        .expect("open");
        // One read pins the snapshot and stamps the pointer-check timestamp, so
        // the window is now open — a later plain read would serve this snapshot.
        assert_eq!(
            bm25_title_hits(&consumer, "keep"),
            1,
            "sees the initial row"
        );

        // Producer commits a second row the consumer has NOT yet observed.
        let mut w = producer.writer().expect("writer");
        w.append(&title_batch(&["target"])).expect("append target");
        w.commit().expect("commit target");
        drop(w);

        // The consumer deletes "target" while still inside its staleness window.
        // A plain reader would resolve against the pre-commit snapshot and match
        // zero rows; the mutation path force-refreshes, so it sees the peer's
        // commit and tombstones the row.
        let stats = consumer
            .delete(col("title").eq(lit("target")))
            .expect("delete");
        assert_eq!(
            stats.n_tombstoned(),
            1,
            "the delete must resolve against the peer's commit and tombstone the row"
        );

        // The row is gone for a fresh reader, and the untouched row survives.
        let verifier = Supertable::open(
            opts()
                .with_storage(Arc::clone(&inner))
                .with_read_consistency(Consistency::Strong),
        )
        .expect("open verifier");
        assert_eq!(
            bm25_title_hits(&verifier, "target"),
            0,
            "target was deleted"
        );
        assert_eq!(bm25_title_hits(&verifier, "keep"), 1, "keep survives");
    }

    /// The update-path companion to the delete regression above. An update
    /// resolves a 1:1 target set the same way, so under bounded staleness a stale
    /// resolve would fail to see a row a peer committed after the handle's last
    /// read — matching zero rows and failing the cardinality check — rather than
    /// replacing it. With the target resolved against the latest manifest, the
    /// update matches and swaps the row.
    #[test]
    fn an_update_resolves_its_target_against_a_peers_commit_under_bounded_staleness() {
        use datafusion::prelude::{col, lit};

        let dir = TempDir::new().expect("tempdir");
        let inner: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));

        // Producer creates the table and commits a baseline row.
        let producer = Supertable::create(opts().with_storage(Arc::clone(&inner))).expect("create");
        let mut w = producer.writer().expect("writer");
        w.append(&title_batch(&["keep"])).expect("append keep");
        w.commit().expect("commit keep");
        drop(w);

        // Consumer opens under BoundedStaleness with a window long enough that a
        // plain read never re-probes for the rest of the test.
        let consumer = Supertable::open(
            opts()
                .with_storage(Arc::clone(&inner))
                .with_read_consistency(Consistency::BoundedStaleness(Duration::from_secs(3600))),
        )
        .expect("open");
        // One read pins the snapshot and opens the window.
        assert_eq!(
            bm25_title_hits(&consumer, "keep"),
            1,
            "sees the initial row"
        );

        // Producer commits the update target the consumer has NOT yet observed.
        let mut w = producer.writer().expect("writer");
        w.append(&title_batch(&["stale-target"]))
            .expect("append target");
        w.commit().expect("commit target");
        drop(w);

        // The consumer updates "stale-target" → "fresh-value" while still inside
        // its staleness window. A plain reader would resolve against the
        // pre-commit snapshot, match zero rows, and fail the 1:1 cardinality
        // check; the mutation path force-refreshes and matches the row.
        let stats = consumer
            .update(
                col("title").eq(lit("stale-target")),
                &title_batch(&["fresh-value"]),
            )
            .expect("update");
        assert_eq!(
            stats.matched(),
            1,
            "the update must resolve against the peer's commit and match the target row"
        );

        // A fresh reader sees the replacement, the old version gone, and the
        // untouched row intact — no pre-update version left live beside it.
        let verifier = Supertable::open(
            opts()
                .with_storage(Arc::clone(&inner))
                .with_read_consistency(Consistency::Strong),
        )
        .expect("open verifier");
        assert_eq!(
            bm25_title_hits(&verifier, "fresh-value"),
            1,
            "replacement is present"
        );
        assert_eq!(
            bm25_title_hits(&verifier, "stale-target"),
            0,
            "old version was tombstoned"
        );
        assert_eq!(bm25_title_hits(&verifier, "keep"), 1, "keep survives");
    }

    /// The typed shape of a deleted pointer on the read path, pinned at the
    /// layer that produces it. Both the error and the latch matter: callers
    /// above match the variant, and the catalog keys handle eviction on the
    /// latch, so a refactor that reclassified either would break recovery
    /// while every end-to-end assertion still passed.
    #[test]
    fn refresh_reports_pointer_vanished_once_the_pointer_is_deleted() {
        let dir = TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let options = opts()
            .with_storage(Arc::clone(&storage))
            .with_read_consistency(Consistency::Strong);
        let st = Supertable::create(options).expect("create storage-backed handle");
        assert!(!st.pointer_vanished(), "a live table has its pointer");

        // Exactly what a purge leaves behind for a handle that stays open.
        bridge_sync_to_async(storage.delete(POINTER_PATH)).expect("delete pointer");

        let err = bridge_sync_to_async(st.refresh()).expect_err("refresh must refuse");
        assert!(
            matches!(err, ManifestLoadError::PointerVanished),
            "expected PointerVanished, got {err:?}"
        );
        assert!(
            st.pointer_vanished(),
            "the observation must latch, so the catalog can evict this handle"
        );
        // And it stays refused rather than being a one-shot side effect of the
        // probe that discovered it.
        for attempt in 0..2 {
            let err = st.reader().expect_err("reader must refuse");
            assert!(
                matches!(err, ManifestLoadError::PointerVanished),
                "attempt {attempt}: expected PointerVanished, got {err:?}"
            );
        }
    }

    /// The same condition on the commit path. `Ok(None)` here would read as
    /// "initial commit" and republish a pointer from this handle's stale
    /// manifest, so the variant — not just the failure — is the contract.
    #[test]
    fn get_current_manifest_etag_refuses_a_deleted_pointer() {
        let dir = TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let options = opts().with_storage(Arc::clone(&storage));
        let st = Supertable::create(options).expect("create storage-backed handle");

        // Capture the snapshot while the table is still whole: this is the
        // stale state a commit would otherwise republish from.
        let manifest = Arc::clone(st.reader().expect("reader").manifest());
        let etag = bridge_sync_to_async(get_current_manifest_etag(&storage, Arc::clone(&manifest)))
            .expect("a live pointer yields its etag");
        assert!(etag.is_some(), "localfs reports etags");

        bridge_sync_to_async(storage.delete(POINTER_PATH)).expect("delete pointer");

        let err = bridge_sync_to_async(get_current_manifest_etag(&storage, manifest))
            .expect_err("an absent pointer must not read as an initial commit");
        assert!(
            matches!(err, CommitError::PointerVanished),
            "expected PointerVanished, got {err:?}"
        );
    }
}
