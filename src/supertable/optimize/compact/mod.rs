// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! Picks which superfiles to merge.
//!
//! no I/O. `supertable::compact` gathers the
//! stats, calls [`select`], then merges each [`CompactionJob`].
//! Compaction is single-level — a target-sized superfile is never
//! re-compacted.

use std::{
    cmp::Reverse,
    collections::{BTreeSet, HashMap, HashSet, VecDeque},
    io::{BufWriter, Write},
    mem,
    ops::Range,
    panic::{self, AssertUnwindSafe},
    pin::pin,
    sync::{
        Arc, Mutex, OnceLock,
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

use arrow_schema::Schema;
use bytes::Bytes;
use chrono::{DateTime, Utc};
use futures::{
    future::{self, BoxFuture, Fuse, FusedFuture, FutureExt},
    stream::{self, StreamExt},
};
use parquet::file::metadata::{ParquetMetaData, ParquetMetaDataReader};
use rand::random_range;
use rayon::ThreadPool;
use roaring::RoaringBitmap;
use tempfile::NamedTempFile;
use tokio::{
    sync::{Semaphore, oneshot},
    task::{Id as TaskId, JoinError, JoinSet},
    time,
};
#[cfg(feature = "detailed-tracing")]
use tracing::info_span;
use tracing::{Instrument, Span, debug, info, warn};
use uuid::Uuid;

#[cfg(test)]
use crate::supertable::handle::PausePoint;
use crate::{
    config::{CompactionSettings, RecalibratePolicy, global},
    memory::{ConnectionMemoryBudget, MergeChargeGroup},
    runtime_bridge::{
        bridge_on_runtime, run_on_own_pool, run_on_pool, run_on_pool_unless_blocking,
    },
    runtime_metrics::rss::{available_memory_bytes, memory_budget, purge_allocator},
    storage::{StorageError, StorageProvider},
    superfile::{
        builder::{
            BuilderOptions, MergeInput, SuperfileBuilder, decoded_row_bytes, value_bytes_per_row,
        },
        format::footer::read_parquet_footer_lazy,
        fts::builder::TermHeadSink,
        reader::DEFAULT_TAIL_SPECULATIVE_BYTES,
        stats::SuperfileStats as BuiltSuperfileStats,
        vector::{cell_posting::transcode_clamped_components, layout::VectorLayout},
    },
    supertable::{
        BuildError, CommitError, ManifestSnapshot, SuperfileEntry, Supertable,
        error::CompactionError,
        handle::{SupertableInner, hidden_vector_index_compaction_settings},
        lazy_source::StorageRangeSource,
        manifest::{
            FtsSummaryAgg, RebuiltParts, SuperfileUri,
            list::PartitionStrategy,
            listed_once,
            term_index::{Contribution as TermContribution, ReservedLayer, ReservedSegment},
        },
        opann::rerank_pool_hint,
        query::{dispatch::open_whole_superfile, vector},
        reader_cache::{
            DiskCacheStore, SuperfileReaderCache,
            disk::{ScratchCharge, ScratchRoom, mmap_temp_file_bytes},
        },
        schema::{FieldId, LegacyNames, PhysicalSchema, TableSchema, map::FileSchemaMap},
        wal::{
            Etag, OpKind, SealRecord, TombstoneOutcome, TombstonesSidecar, WalId, WalState,
            WalStateDoc, WalStore, WalStoreError,
            tombstones_admin::{self, TombstonesAdminError},
        },
        writer::{
            CommitFence, CommitListMetadata, NewEntryBirthVersions, PreparedSuperfile, ShardOutput,
            backoff_delay, finalize_compaction_commit, maint_pool, orphaned_id_floor,
            pending_drain_sources, persist_list_metadata_async, prepare_superfile_named,
            recalibrate_probe_laws, refresh_slow_vector_state, split_overflow_cells,
            term_head_sink_for, try_commit_attempt, write_superfile_list,
        },
    },
    utils::{
        disk::disk_space,
        nulls::null_row_bytes,
        trace::{RegionUsage, TableRole, detail_span, record},
    },
};

/// Number of seal/reseal/unseal requests to run in parallel at a time. A
/// pass over a thousand-odd small superfiles seals and, when its commit
/// lands past the steal window, re-stamps every one of them on the commit's
/// critical path: at 64 the re-stamp of 1,411 inputs took 1.7 s, at 256
/// under half a second. A seal write is one small conditional PUT.
const MAX_CONCURRENT_SEAL_WRITES: usize = 256;

/// Failed merges and dropped batches in a row, with no batch committing in
/// between, after which a pass stops starting merges. One failure is usually
/// that job's own; several in a row point at the table or the store.
const MAX_FAILURES_IN_A_ROW: usize = 3;

/// The fewest inputs a job is cut to when it does not fit the connection
/// budget's room: a merge of fewer would not shrink the table.
const MIN_MERGE_INPUTS: usize = 2;

/// Temp-file bytes a merge is charged on its table's disk budget before it
/// writes, per byte of its estimated output. The build keeps every region
/// of the output (the encoded body, the index blobs, the id sidecar) in
/// files of its own until the last one is done, then copies them into the
/// output file, so at the peak the scratch folder holds the output twice.
/// Once the output is written the charge shrinks to the output's size.
const MERGE_TEMP_FILES_PER_OUTPUT_BYTE: u64 = 2;

/// How long a merge about to start waits for room for its temp files in
/// the table's disk budget before it is skipped for the pass. A merge that
/// has committed gives its room back as the cache takes its output over,
/// which is a moment after the commit that lets the next merge start.
#[cfg(not(test))]
const MERGE_TEMP_ROOM_WAIT: Duration = Duration::from_secs(30);
/// [`MERGE_TEMP_ROOM_WAIT`] under test, short so a test of a merge with no
/// room does not sit out the full wait.
#[cfg(test)]
const MERGE_TEMP_ROOM_WAIT: Duration = Duration::from_millis(200);

/// Footers of a job's inputs read at once when sizing it, so a job of 64
/// inputs the disk cache does not hold is sized in about 4 round trips.
const FOOTER_READS_AT_ONCE: usize = 16;

/// How often a merge waiting for temp-file room looks again.
const MERGE_TEMP_ROOM_POLL: Duration = Duration::from_millis(20);

/// How long a compaction commit keeps retrying lost races after
/// `max_commit_retries` is used up. Its merged superfiles are already
/// uploaded, so on a table with frequent commits it is worth waiting rather
/// than throwing the merge away after a few quick losses.
const COMMIT_RETRY_BUDGET: Duration = Duration::from_secs(60);

/// Shortest and longest pause, in milliseconds, before a compaction commit
/// retries. A lost race means another commit has just landed, which is the
/// best time to try again, so the pause is short. The jitter keeps two
/// compactors from retrying in lockstep.
const RETRY_PAUSE_MIN_MS: u64 = 10;
const RETRY_PAUSE_MAX_MS: u64 = 50;

/// Held for as long as one process is reshaping superfiles, and released
/// on drop. Compaction and reindex share it: both rewrite superfiles and
/// commit manifest swaps, so running them together would put two planners
/// on the same files.
pub(crate) struct CompactionSlot<'a>(&'a AtomicBool);

impl Drop for CompactionSlot<'_> {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

impl Supertable {
    /// Take the reshape slot, or report that something else holds it.
    ///
    /// Process-local by design: across processes it is the per-superfile
    /// tombstone-sidecar seal that serializes writers, and that guard does
    /// not care which kind of job took it.
    pub(crate) fn try_hold_compaction_slot(&self) -> Option<CompactionSlot<'_>> {
        let outstanding = &self.inner().compaction_outstanding;
        match outstanding.compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed) {
            Ok(_) => Some(CompactionSlot(outstanding)),
            Err(_) => None,
        }
    }
}

/// What finished compaction commits are done with, being dropped on a
/// thread of its own: a batch's spilled term contributions and its
/// term-index layer are scratch files of many gigabytes, still in the page
/// cache, and unlinking them evicts it. Dropped by the commit, they held it
/// for seconds past its publish; handed to the reaper, the pass's next
/// commit need not wait.
///
/// One reaper thread per table, started on first use and fed over a
/// channel: a thread made per commit queued its own creation behind the
/// process's memory-map traffic, which under load cost a commit longer than
/// the drop it was there to move off the path.
///
/// [`settle`](Self::settle) waits for everything retired so far before the
/// merge step of a pass returns, so a process that exits once optimize
/// returns has unlinked every one of those files. Drops a pass did not wait
/// for, because it was dropped part way, are waited for by the next pass or
/// when the table goes.
#[derive(Default)]
pub(crate) struct RetiredScratch(Mutex<Option<Reaper>>);

/// The thread dropping what [`RetiredScratch`] is handed, in order.
struct Reaper {
    sender: mpsc::Sender<Reap>,
    thread: JoinHandle<()>,
}

/// One message to the [`Reaper`].
enum Reap {
    /// Drop this.
    Drop(Box<dyn Send>),
    /// Everything sent before this has been dropped.
    Settled(oneshot::Sender<()>),
}

impl Reaper {
    fn start() -> std::io::Result<Self> {
        let (sender, received) = mpsc::channel();
        let thread = thread::Builder::new()
            .name("compact-reaper".into())
            .spawn(move || {
                for reap in received {
                    match reap {
                        Reap::Drop(done_with) => {
                            // A panicking drop must not take the reaper, and
                            // the drops queued behind it, down with it.
                            if panic::catch_unwind(AssertUnwindSafe(|| drop(done_with))).is_err() {
                                warn!("compact: a retired scratch drop panicked");
                            }
                        }
                        Reap::Settled(ack) => {
                            let _ = ack.send(());
                        }
                    }
                }
            })?;
        Ok(Self { sender, thread })
    }
}

impl RetiredScratch {
    /// Hand `done_with` to the reaper, starting it if this is the first.
    fn retire<T: Send + 'static>(&self, done_with: T) {
        let mut reap = Reap::Drop(Box::new(done_with));
        let mut reaper = self.0.lock().expect("retired scratch");
        // A reaper that went away hands back what it was sent, and a new
        // one takes it.
        for _ in 0..2 {
            if reaper.is_none() {
                match Reaper::start() {
                    Ok(started) => *reaper = Some(started),
                    Err(error) => {
                        warn!(%error, "compact: could not start the scratch reaper");
                        break;
                    }
                }
            }
            let Some(running) = reaper.as_ref() else {
                break;
            };
            match running.sender.send(reap) {
                Ok(()) => return,
                Err(mpsc::SendError(unsent)) => {
                    reap = unsent;
                    *reaper = None;
                }
            }
        }
        // No reaper to be had: drop it here, as a commit used to.
        drop(reaper);
        drop(reap);
    }

    /// Wait for every drop retired so far, without blocking a runtime
    /// worker.
    async fn settle(&self) {
        let (ack, acked) = oneshot::channel();
        {
            let reaper = self.0.lock().expect("retired scratch");
            let Some(running) = reaper.as_ref() else {
                return;
            };
            if running.sender.send(Reap::Settled(ack)).is_err() {
                return;
            }
        }
        if acked.await.is_err() {
            warn!("compact: the scratch reaper stopped before settling");
        }
    }
}

impl Drop for RetiredScratch {
    /// Stop the reaper once it has dropped everything it was sent, and wait
    /// for it — unless this runs on the reaper itself: a drop it runs can
    /// release the table's last handle, and with it this very reaper, which
    /// then finishes the queue and exits on its own.
    fn drop(&mut self) {
        let reaper = self
            .0
            .get_mut()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .take();
        let Some(Reaper { sender, thread }) = reaper else {
            return;
        };
        drop(sender);
        if thread.thread().id() != thread::current().id() && thread.join().is_err() {
            warn!("compact: the scratch reaper panicked");
        }
    }
}

/// Open a merged superfile into the in-memory reader cache, as a writer
/// commit does for its own; a failure only costs its first query a fetch.
fn warm_reader_cache(
    store: &dyn SuperfileReaderCache,
    (superfile_id, uri, bytes): (Uuid, SuperfileUri, Bytes),
) {
    if let Err(e) = store.insert(uri, bytes) {
        warn!(
            %superfile_id,
            error = %e,
            "compact: failed to warm reader cache for merged superfile"
        );
    }
}

/// Threads in each merge's own pool, by plan index: the maintenance width
/// shared out among the merges that can run at once.
///
/// A pass whose jobs all run at once shares the width by documents: a
/// merge's time goes with its documents, the pass takes as long as its
/// largest merge, and an even share leaves the largest merge short while
/// the smallest finishes early and idles its threads. The shares are
/// rounded so they add up to the width exactly, largest remainders first,
/// and every merge gets at least one thread — a tiny merge's thread comes
/// out of the largest shares. A pass with more jobs than can run at once,
/// or whose jobs report no documents, gives each the even share, rounded
/// down, so the merges in flight never hold more threads together than
/// the pool has; only more merges in flight than threads oversubscribes
/// it, by that shortfall, since a merge cannot run on none.
fn merge_pool_widths(
    maintenance_threads: usize,
    concurrency: usize,
    jobs: &[CompactionJob],
) -> Vec<usize> {
    let threads = maintenance_threads.max(1);
    let concurrency = concurrency.max(1);
    let total_docs: u128 = jobs.iter().map(|j| u128::from(j.live_docs)).sum();
    if jobs.len() > concurrency || jobs.len() <= 1 || total_docs == 0 {
        let even = (threads / concurrency.min(jobs.len()).max(1)).max(1);
        return vec![even; jobs.len()];
    }
    if threads <= jobs.len() {
        return vec![1; jobs.len()];
    }
    // Each job's share in thread units, scaled so the largest remainders
    // can be ranked without floating point: `scaled / total_docs` threads.
    let scaled: Vec<u128> = jobs
        .iter()
        .map(|j| u128::from(j.live_docs) * threads as u128)
        .collect();
    let mut widths: Vec<usize> = scaled
        .iter()
        .map(|&s| ((s / total_docs) as usize).max(1))
        .collect();
    let mut by_remainder: Vec<usize> = (0..jobs.len()).collect();
    by_remainder.sort_by_key(|&i| Reverse(scaled[i] % total_docs));
    let mut sum: usize = widths.iter().sum();
    for &i in &by_remainder {
        if sum >= threads {
            break;
        }
        widths[i] += 1;
        sum += 1;
    }
    // Shares that rounded up to one thread can leave the sum over the
    // width; the largest shares give those threads back.
    while sum > threads {
        let largest = (0..widths.len())
            .max_by_key(|&i| (widths[i], Reverse(i)))
            .expect("at least two jobs here");
        widths[largest] -= 1;
        sum -= 1;
    }
    widths
}

/// What running a job actually did.
///
/// A job whose inputs have already been replaced by another writer is not
/// a failure — there is simply nothing left to do — but it is also not a
/// rewrite, and a caller counting its progress must not count it as one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum JobOutcome {
    /// The replacement was committed.
    Committed,
    /// The inputs were gone by the time this job reached the manifest, so
    /// another writer had already handled them.
    InputsAlreadyReplaced,
}

/// How a job turns its input superfiles into the one it commits.
///
/// [`Supertable::run_compaction_job`] owns the risky half of a rewrite —
/// sealing each input's tombstone sidecar, committing under OCC with
/// retries, unsealing on the way out — and that is worth exactly one
/// implementation. What a job *builds* is not: compaction merges files
/// together, and a format migration rebuilds one in place. Injecting the
/// build keeps the second from having to be known here.
pub(crate) trait SuperfileMerge: Send + Sync {
    fn build(
        &self,
        inputs: MergeInputs<'_>,
        output: &mut dyn Write,
    ) -> Result<BuiltSuperfileStats, BuildError>;

    /// Whether the build carries every input row, tombstoned ones included.
    ///
    /// True means the inputs' bitmaps still describe the output, so the
    /// runner must carry them onto it; false means the rows renumbered.
    fn preserves_tombstones(&self) -> bool;
}

/// The opened inputs a [`SuperfileMerge`] builds from.
pub(crate) struct MergeInputs<'a> {
    /// Each input file with the tombstones that apply to it and the map
    /// from its columns to the table's.
    pub(crate) inputs: &'a [MergeInput],
    /// The manifest entries those inputs were opened from, in the same
    /// order. A build that carries rows unchanged takes its output stats
    /// from here rather than recomputing them from decoded rows.
    pub(crate) entries: &'a [Arc<SuperfileEntry>],
    /// A sink the build hands each term's facts to as it writes, with the
    /// head depth, for a merge that writes postings; a build that takes it
    /// leaves `None` behind, so the caller knows whether anything was
    /// gathered.
    pub(crate) term_heads: Option<&'a mut Option<(Box<dyn TermHeadSink>, usize)>>,
    /// Per input, the hidden-index cells its rows have been superseded in.
    pub(crate) superseded: &'a [BTreeSet<u32>],
    /// The output's options: the table's schema and index config as the
    /// snapshot derives them, carrying the table-wide document-length
    /// totals excluding the inputs, so the output bakes the average an
    /// unfragmented table would have.
    pub(crate) builder_options: BuilderOptions,
    /// Resolves a column name a file written before field ids stores to
    /// the id the table knows it by.
    pub(crate) legacy: &'a LegacyNames,
}

/// What compaction does: splice or carry, and re-tokenize only when an
/// input's index is not the output's.
///
/// Each arm is chosen by what the inputs hold, and the carrying arms move
/// the inputs' posting lists across rather than rebuilding them —
/// re-tokenizing a corpus to merge it costs far more and changes nothing
/// while the index config is the same. When it is not the same — a file
/// written before a column's index was added mid-table — the vector arms
/// re-tokenize too (see `SuperfileBuilder::merge_rows_to`), so a table that
/// gained an indexed column while it was being written still compacts.
pub(crate) struct CompactionMerge;

impl SuperfileMerge for CompactionMerge {
    fn build(
        &self,
        inputs: MergeInputs<'_>,
        output: &mut dyn Write,
    ) -> Result<BuiltSuperfileStats, BuildError> {
        let MergeInputs {
            inputs,
            superseded,
            builder_options,
            term_heads,
            ..
        } = inputs;
        // A cell-packed file none of whose rows has a vector carries no
        // vector reader; the packed inputs beside it decide the arm, and
        // inputs that are all such files merge as packed files too.
        let packed_without_vectors = |input: &&MergeInput| input.reader.is_packed_without_vectors();
        let first_vec = inputs
            .iter()
            .filter(|input| !packed_without_vectors(input))
            .find_map(|input| input.reader.vec());
        let all_packed_without_vectors =
            !inputs.is_empty() && inputs.iter().all(|input| packed_without_vectors(&input));
        let multi_cell = all_packed_without_vectors || first_vec.is_some_and(|v| v.is_multi_cell());
        let sq8_merge = first_vec.and_then(|v| {
            v.vector_columns_config()
                .next()
                .map(|c| c.rerank_codec.is_ivf_mergeable())
        });
        let stats = if multi_cell && (all_packed_without_vectors || sq8_merge == Some(true)) {
            SuperfileBuilder::build_from_multi_cell_sq8_ivf_readers_to(
                inputs,
                superseded,
                builder_options,
                output,
            )?
        } else if sq8_merge == Some(true) {
            SuperfileBuilder::build_from_sq8_ivf_readers_to(inputs, builder_options, output)?
        } else if first_vec.is_none()
            && !inputs.iter().any(|input| packed_without_vectors(&input))
            && inputs
                .iter()
                .all(|input| builder_options.fts_carry_compatible(&input.reader))
        {
            // FTS/scalar inputs (no vector index) whose indexes match the
            // output's: carry each input's already-built posting lists
            // across instead of re-tokenizing the whole corpus.
            SuperfileBuilder::build_from_readers_fts_merge_with_heads(
                inputs,
                builder_options,
                output,
                term_heads.and_then(|slot| slot.take()),
            )?
        } else {
            // A vector index is present but not IVF-mergeable (e.g. an fp32
            // rerank codec), or an input's full-text index does not match
            // the output's (the column's index was added, dropped or renamed
            // since the file was written); this path re-encodes both the
            // FTS and the vectors from the decoded rows.
            SuperfileBuilder::build_from_readers_to(inputs, builder_options, output)?
        };
        Ok(stats)
    }

    fn preserves_tombstones(&self) -> bool {
        false
    }
}

pub(crate) mod plan;

#[cfg(test)]
pub(crate) use plan::select;
pub(crate) use plan::{CompactionJob, SuperfileStats, max_merge_input_bytes};
use plan::{
    InputWidths, MIB, MergeMemory, select_size_tiered, select_within, split_stats_by_drain_state,
};

/// Cap on compaction input opens in flight, counted across the whole process
/// rather than per merge. Several merges run at once, and it is their combined
/// fan-out that saturates the object-store connection pool and pushes requests
/// into timeouts, so the budget they share is the one worth bounding.
const MAX_CONCURRENT_INPUT_OPENS: usize = 64;

/// The shared permit pool behind [`MAX_CONCURRENT_INPUT_OPENS`].
static INPUT_OPEN_PERMITS: OnceLock<Arc<Semaphore>> = OnceLock::new();

fn input_open_permits() -> &'static Arc<Semaphore> {
    INPUT_OPEN_PERMITS.get_or_init(|| Arc::new(Semaphore::new(MAX_CONCURRENT_INPUT_OPENS)))
}

impl Supertable {
    /// Compaction entry point.
    /// Gathers per-superfile stats from the current manifest snapshot,
    /// selects compaction jobs, then for each job seals every input
    /// superfile's tombstone sidecar so no concurrent deletes can land
    /// during the merge window.
    pub(crate) fn compact(&self, cfg: &CompactionSettings) -> Result<(), CompactionError> {
        bridge_on_runtime(self.compact_async(cfg), &self.inner().query_runtime())
    }

    #[cfg_attr(
        feature = "detailed-tracing",
        tracing::instrument(name = "compact", skip_all, fields(role = self.role().as_str()))
    )]
    pub(crate) async fn compact_async(
        &self,
        cfg: &CompactionSettings,
    ) -> Result<(), CompactionError> {
        let phase_timers = global().diagnostics.optimize_phase_timers;
        let calibrate_fanout = !matches!(cfg.steps.recalibrate, RecalibratePolicy::Skip);
        Self::compact_one_table(self, cfg).await?;
        if matches!(
            self.inner().manifest.load().get_partition_strategy(),
            PartitionStrategy::VectorCell { .. }
        ) {
            let __st = Instant::now();
            refresh_slow_vector_state(self.inner(), calibrate_fanout)
                .await
                .map_err(|error| CompactionError::Refresh(error.to_string()))?;
            if phase_timers {
                info!(secs = __st.elapsed().as_secs_f64(), "[optphase]   settle");
            }
        } else if let Some(hidden) = self.inner().vector_index_table.as_ref() {
            Self::compact_one_table(
                hidden,
                &hidden_vector_index_compaction_settings(cfg.max_concurrent_jobs, cfg.steps),
            )
            .await?;
            // The hidden pass settled vector membership (merges + finalize +
            // any cell splits); its `update`s cleared the slow-CAS ref, so
            // republish the entry blob and restamp. Hidden tables have no
            // manifest parts, so publication is required for reopen and a
            // failure must be visible to the caller.
            let __st = Instant::now();
            refresh_slow_vector_state(hidden.inner(), calibrate_fanout)
                .await
                .map_err(|error| CompactionError::Refresh(error.to_string()))?;
            if phase_timers {
                info!(secs = __st.elapsed().as_secs_f64(), "[optphase]   settle");
            }
        }
        Ok(())
    }

    #[cfg_attr(
        feature = "detailed-tracing",
        tracing::instrument(name = "compact_table", skip_all, fields(role = table.role().as_str()))
    )]
    pub(crate) async fn compact_one_table(
        table: &Supertable,
        cfg: &CompactionSettings,
    ) -> Result<(), CompactionError> {
        let inner = table.inner();

        let _slot = table
            .try_hold_compaction_slot()
            .ok_or(CompactionError::AlreadyCompacting)?;
        // #512 invariant tripwire, mirroring the drain's: merges and splits
        // transcode Sq8 rows between per-cluster quantizers, and a
        // destination grid that fails to cover its inputs saturates
        // components silently. Snapshot the process tally; shout on exit if
        // this pass added any.
        let transcode_clamp_baseline = transcode_clamped_components();

        // Phase 1 (split-then-merge): split every over-cap cell first, from the
        // live grid, before merge-job selection. An over-cap cell is thus never
        // merged just to be re-split (the merge output would be discarded), and
        // the split runs as its own snapshot-consistent phase, so it can't remove
        // a superfile a later merge job in this pass planned to use.
        //
        // Keyed on the manifest's LOCKED strategy, not the handle options: a
        // hidden handle built at table create time has no user manifest to
        // train a grid from, so its options never carry VectorCell — only the
        // first drain locks the strategy into the manifest. An options-keyed
        // gate silently skips every split until the table is reopened.
        // `split_overflow_cells` re-checks the manifest strategy itself, so
        // user tables (never VectorCell-locked) cannot reach the split. The
        // recalibration trigger below shares the same signal.
        let hidden_ivf = matches!(
            inner.manifest.load().partition_strategy(),
            Some(PartitionStrategy::VectorCell { .. })
        );
        // Skip split + recalibration when this table is served by the
        // centroid-graph router: that path walks fine centroids, not the
        // coarse grid, so growing or recalibrating the grid is dead-weight
        // optimize work — the grid is frozen at its create-time size.
        let graph_served = hidden_ivf && {
            let snap = inner.manifest.load();
            match snap.partition_strategy() {
                Some(PartitionStrategy::VectorCell { column, .. }) => {
                    vector::serves_via_graph(&snap, column)
                }
                _ => false,
            }
        };
        // Grid size before the split phase. A split grows `n_cent` (a merge
        // never does), so comparing it to the post-pass count tells the
        // recalibration trigger whether the grid actually changed.
        let pre_pass_n_cent: u32 = if hidden_ivf {
            match inner.manifest.load().partition_strategy() {
                Some(PartitionStrategy::VectorCell { clusters, .. }) => clusters.n_cent,
                _ => 0,
            }
        } else {
            0
        };
        // Optimize phase timers ([optphase]); gated, off by default.
        let phase_timers = global().diagnostics.optimize_phase_timers;
        // How many merges this pass keeps in flight. Resolved once: the jobs
        // are planned from one snapshot, so the width must not drift mid-pass.
        let concurrency = global().compaction_concurrency(cfg);
        let mut __pt = Instant::now();

        if hidden_ivf && !graph_served && cfg.steps.split {
            split_overflow_cells(Arc::clone(inner))
                .await
                .map_err(|e| CompactionError::Build(e.to_string()))?;
            if phase_timers {
                info!(secs = __pt.elapsed().as_secs_f64(), "[optphase]   split");
            }
        }

        if cfg.steps.merge_superfiles {
            let manifest = inner.manifest.load_full();

            // Prefetch sidecars using the cache to batch storage GETs.
            // This populates both bitmap and seal information for all
            // superfiles, including the seals on superfiles the manifest
            // lists no tombstones for: a compactor seals those by creating
            // their sidecar, which the manifest never learns of, and a plan
            // that cannot see such a seal names inputs another compactor
            // holds. The cache returns empty bitmaps for superfiles without
            // tombstones.
            let superfile_ids: Vec<Uuid> = manifest
                .get_all_superfiles()
                .iter()
                .map(|e| e.superfile_id)
                .collect();

            let sidecar_map: HashMap<Uuid, (Arc<RoaringBitmap>, Option<SealRecord>)> =
                if let Some(cache) = &inner.tombstone_cache {
                    let now = Instant::now();
                    cache.prefetch_seals(&superfile_ids, now).await;

                    // Build a map of superfile_id → (bitmap, seal) by checking the cache.
                    // Cache hits are O(1); any misses are already prefetched above.
                    let mut unread = 0usize;
                    let sidecars: HashMap<_, _> = superfile_ids
                        .iter()
                        .filter_map(|id| match cache.sidecar_for(*id, now) {
                            Ok((bitmap, seal)) => Some((*id, (bitmap, seal))),
                            Err(_) => {
                                unread += 1;
                                None
                            }
                        })
                        .collect();
                    if unread > 0 {
                        // Planned as unsealed with no tombstones. A seal that
                        // was there stops the merge at its own seal instead,
                        // and that job is dropped; the pass is not failed for
                        // a read the next pass will retry.
                        warn!(
                            unread,
                            "sidecars the planner could not read are planned as unsealed"
                        );
                    }
                    sidecars
                } else {
                    // Fallback for in-memory-only tables (no storage, no tombstone cache).
                    HashMap::new()
                };

            // Build SuperfileStats for every superfile in the snapshot, once per
            // id. Deduped here, not in `select`: the drain-watermark split below
            // could otherwise put two copies of one superfile in different jobs.
            let now = Utc::now();
            let stale_seal_timeout = Duration::from_millis(cfg.stale_seal_timeout_ms);
            let listed = manifest.get_all_superfiles();
            let schema = manifest.table_schema();
            let stats: Vec<SuperfileStats> = listed_once(listed, |entry| entry.superfile_id)
                .map(|entry| {
                    let (bitmap, seal) = sidecar_map
                        .get(&entry.superfile_id)
                        .cloned()
                        .unwrap_or_else(|| (Arc::new(RoaringBitmap::new()), None));
                    let tombstoned_docs = bitmap.len();
                    let sealed_by_other = seal.as_ref().is_some_and(|s| {
                        !tombstones_admin::is_seal_stale(s.sealed_at, now, stale_seal_timeout)
                    });
                    SuperfileStats {
                        superfile_id: entry.superfile_id,
                        partition_key: entry.partition_key.clone(),
                        size_bytes: stored_bytes(entry),
                        n_docs: entry.n_docs,
                        tombstoned_docs,
                        id_min: entry.id_min,
                        sealed_by_other,
                        birth_version: entry.birth_version,
                        stale_type: !unconverted_columns(
                            entry,
                            &schema,
                            &manifest.options.id_column,
                        )
                        .is_empty(),
                    }
                })
                .collect();

            if stats.len() < listed.len() {
                warn!(
                    role = table.role().as_str(),
                    repeats = listed.len() - stats.len(),
                    "manifest lists some superfiles more than once; compacting each once"
                );
            }

            // A user table with a hidden vector index selects jobs within the
            // drained group and within the undrained one, never across them,
            // and leaves the sources of a drain in progress out of both (see
            // [`split_stats_by_drain_state`] for why either would lose
            // vectors). Tables without a hidden sibling select over
            // everything. When the drain in progress cannot be read, only the
            // drained group is merged: an undrained merge might take its
            // sources.
            let stat_groups: Vec<Vec<SuperfileStats>> = match inner.vector_index_table.as_ref() {
                Some(hidden) => {
                    let drained = hidden.inner().manifest.load_full().get_drained_ranges();
                    match pending_drain_sources(hidden.inner()).await {
                        Ok(pending) => split_stats_by_drain_state(stats, &drained, &pending).into(),
                        Err(error) => {
                            warn!(
                                "compaction: the drain in progress could not be read ({error}); merging only drained superfiles this pass"
                            );
                            let [drained_stats, _] =
                                split_stats_by_drain_state(stats, &drained, &HashSet::new());
                            vec![drained_stats]
                        }
                    }
                }
                None => vec![stats],
            };
            // Each job is planned to fit what the host can give one merge,
            // the first included: it runs with nothing else in flight, and
            // so is admitted without a reading of its own. The purge first
            // returns memory this process has freed (see
            // [`purge_allocator`]), so the reading counts what is still in
            // use. Returning gigabytes takes a while, so it runs on the
            // pool rather than this runtime thread.
            let host = run_on_pool(None, "compaction memory reading", || {
                purge_allocator();
                memory_budget()
            })
            .await
            .unwrap_or_else(|_| memory_budget());
            let memory = table.merge_memory(host);
            let by_size_tier = table.merges_by_size_tier();
            for stats in &stat_groups {
                let jobs = match by_size_tier {
                    true => select_size_tiered(stats, cfg, &memory),
                    false => select_within(stats, cfg, &memory),
                };
                info!(
                    role = table.role().as_str(),
                    jobs = jobs.len(),
                    concurrency,
                    "compaction jobs planned"
                );
                if phase_timers {
                    __pt = Instant::now();
                }
                let merged = table
                    .run_compaction_jobs(jobs, stale_seal_timeout, concurrency)
                    .await;
                // The commits' scratch files are gone before the pass goes
                // on, failed or not.
                inner.retired_scratch.settle().await;
                merged?;
                if phase_timers {
                    info!(secs = __pt.elapsed().as_secs_f64(), "[optphase]   merge");
                }
            }
            clear_completed_conversions(inner).await?;
        }

        // The pass reshaped the hidden index (split children and/or merge
        // outputs committed): the probe laws were measured against the old
        // geometry, so re-measure and restamp both (width + fine depth)
        // while the compaction slot still serializes hidden reorgs.
        // Repair trigger, independent of reshapes: a width law whose
        // rerank points sit CLEARED (the stamped width outgrew the pool
        // that measured them) never self-heals on a table that doesn't
        // split or merge — the load -> optimize flow would otherwise
        // leave the default path on the constant budget forever.
        let rerank_lags = || match inner.manifest.load().partition_strategy() {
            Some(PartitionStrategy::VectorCell {
                routing, clusters, ..
            }) => {
                let achievable =
                    rerank_pool_hint(&routing.width_for_k, clusters.n_cent as usize) as u32;
                routing.rerank_law_lags_pool(achievable)
            }
            _ => false,
        };
        // The two changes that move the probe-width law: a split changed the
        // grid, or the corpus grew past the configured fraction since the last
        // recalibration. A plain append or a shard-only merge does not. (A
        // merge can leave the fine-depth law shallow until the next recal, but
        // only the stamped serving path reads it; the centroid-graph router
        // does not.)
        let grid_or_growth = || {
            let manifest = inner.manifest.load_full();
            match manifest.partition_strategy() {
                Some(PartitionStrategy::VectorCell {
                    routing, clusters, ..
                }) => {
                    let grid_restructured = clusters.n_cent != pre_pass_n_cent;
                    let corpus_grew = corpus_grew_enough(
                        manifest.n_docs_total(),
                        routing.last_recal_rows,
                        global().vector.recal_growth_fraction,
                    );
                    grid_restructured || corpus_grew
                }
                _ => false,
            }
        };
        // Recalibration is the O(N) query-serving calibration — gate it by the
        // caller's policy (default Auto). Skip runs none; Force always runs it;
        // Auto runs it only on a grid or growth change, a lagging rerank law,
        // or one an earlier pass's refusal left owed. The policy never gates
        // the split/merge steps above.
        let run_recalibrate = hidden_ivf
            && !graph_served
            && match cfg.steps.recalibrate {
                RecalibratePolicy::Skip => false,
                RecalibratePolicy::Force => true,
                RecalibratePolicy::Auto => {
                    inner.recalibration_owed.load(Ordering::Relaxed)
                        || grid_or_growth()
                        || rerank_lags()
                }
            };
        if run_recalibrate {
            if phase_timers {
                __pt = Instant::now();
            }
            recalibrate_probe_laws(inner)
                .await
                .map_err(|e| CompactionError::Build(e.to_string()))?;
            if phase_timers {
                info!(
                    secs = __pt.elapsed().as_secs_f64(),
                    "[optphase]   recalibrate"
                );
            }
        }

        let clamped_components = transcode_clamped_components() - transcode_clamp_baseline;
        if clamped_components > 0 {
            warn!(
                "[supertable compaction] BUG: {clamped_components} component(s) saturated \
                 their destination quantizer during this pass's merges/splits — a \
                 destination grid failed to cover its inputs; affected rows' recall \
                 degrades.",
            );
        }
        Ok(())
    }

    /// Merges the given superfiles into one, dropping the rows `tombstones`
    /// marks dead.
    ///
    /// `tombstones` maps each input to the bitmap its sidecar held when the
    /// caller sealed it. The caller has to supply them because only it knows
    /// its reads are current: it GETs each sidecar under the seal, so no bit
    /// can land behind that read. Reading them here instead, through the
    /// sidecar cache, would be a read against whatever seq view this handle
    /// last installed, and a handle that has not seen a delete's commit holds
    /// a view that predates it — the merge would then carry a deleted row into
    /// the output and the commit would remove the input that held its bit.
    ///
    /// An input absent from the map is treated as having no tombstones, which
    /// is correct for a superfile with no sidecar and a caller bug otherwise.
    #[cfg_attr(
        feature = "detailed-tracing",
        tracing::instrument(name = "merge_superfiles", skip_all, fields(inputs = superfiles.len()))
    )]
    /// Merge with the build compaction uses. Test-only: production reaches
    /// the same build through `run_compaction_job`, which names the
    /// strategy so a caller cannot get one it did not choose.
    #[cfg(test)]
    pub(crate) async fn merge_superfiles(
        &self,
        superfiles: &[Arc<SuperfileEntry>],
        tombstones: &HashMap<Uuid, Arc<RoaringBitmap>>,
    ) -> Result<PreparedSuperfile, BuildError> {
        self.merge_superfiles_with(
            superfiles,
            tombstones,
            Arc::new(CompactionMerge),
            None,
            None,
            None,
        )
        .await
    }

    /// As [`Self::merge_superfiles`], with the build injected.
    ///
    /// Everything around the build — opening inputs, applying tombstones,
    /// the table-wide length totals, streaming to a temp file and mapping
    /// it back — is the same work whatever produces the bytes, and is not
    /// worth a second copy. Only the build differs.
    ///
    /// `temp_files` is the charge the merge's temp files take on the table's
    /// disk budget and the bytes to grow it by before anything is written.
    /// It comes back holding the output's size, or fails the merge with
    /// [`BuildError::ScratchFull`] when the budget or the scratch disk has no
    /// room right now.
    ///
    /// `run` is how the merge runs and what it charges; with none it builds on
    /// the maintenance pool and charges the connection budget.
    pub(crate) async fn merge_superfiles_with(
        &self,
        superfiles: &[Arc<SuperfileEntry>],
        tombstones: &HashMap<Uuid, Arc<RoaringBitmap>>,
        merge: Arc<dyn SuperfileMerge>,
        merge_input_mb: Option<u64>,
        mut temp_files: Option<(&mut ScratchCharge, u64)>,
        run: Option<MergeRun>,
    ) -> Result<PreparedSuperfile, BuildError> {
        debug_assert!(
            tombstones.is_empty()
                || superfiles
                    .iter()
                    .all(|e| tombstones.contains_key(&e.superfile_id)),
            "every input needs its sealed tombstone bitmap, or its rows come back"
        );
        let manifest = { self.inner().manifest.load().clone() };
        let store = manifest.options.store.clone();
        let disk_cache = manifest.options.disk_cache.clone();
        let storage = manifest.options.storage.clone();

        // A merge maps its inputs and streams its rows through a window
        // bounded by bytes (see `MergeMemory`). What bounds it is the host:
        // the runner admits merges against free memory, and
        // `max_merge_input_mb` caps the input bytes one job may pack. Its
        // rows, column writers, postings and document order are charged to
        // `connection_memory_budget` as it holds them, never refused: the
        // merge runs as it would anyway, and ingest and queries see the memory
        // it takes. Its vector-index buffers are not charged yet.

        let semaphore = input_open_permits();
        let mut superfile_readers_tasks = JoinSet::new();
        for (idx, entry) in superfiles.iter().enumerate() {
            #[cfg(feature = "detailed-tracing")]
            let span = info_span!("compaction_input", superfile_id = %entry.superfile_id);
            #[cfg(not(feature = "detailed-tracing"))]
            let span = Span::none();
            let store = store.clone();
            let disk_cache = disk_cache.clone();
            let storage = storage.clone();
            let entry = entry.clone();
            let permit = semaphore
                .clone()
                .acquire_owned()
                .await
                .expect("should not be closed");
            let open_fut = async move {
                let _permit = permit;
                let r = open_whole_superfile(
                    &store,
                    disk_cache.as_ref(),
                    storage.as_ref(),
                    entry.as_ref(),
                )
                .await;
                (idx, entry.superfile_id, r)
            }
            .instrument(span);

            superfile_readers_tasks.spawn(open_fut);
        }
        let mut readers = superfile_readers_tasks.join_all().await;
        readers.sort_unstable_by_key(|(idx, ..)| *idx);

        // A build that carries the row set never consults a bitmap at all.
        let carries_rows = merge.preserves_tombstones();

        let superseded_map = manifest.get_superseded_cells();
        // Every input reads through its own map to the table's columns: a
        // file written before a column, in another type, or under another
        // name is adapted as it is merged, so the output always has the
        // table's current shape.
        let table = manifest.table_schema();
        let legacy = manifest.options.legacy_names();
        let mut inputs = Vec::with_capacity(readers.len());
        let mut superseded_per_reader = Vec::with_capacity(readers.len());
        for (_idx, superfile_id, reader) in readers {
            let bitmap = match carries_rows {
                true => None,
                false => tombstones.get(&superfile_id).map(Arc::clone),
            };

            let reader = reader.map_err(BuildError::from)?;
            let superseded = superseded_map
                .and_then(|m| m.get(&superfile_id))
                .cloned()
                .unwrap_or_default();
            superseded_per_reader.push(superseded);
            let adapter = FileSchemaMap::new(
                &table,
                &manifest.options.id_column,
                &PhysicalSchema::of_reader(&reader, &legacy),
            );
            inputs.push(MergeInput {
                reader,
                deleted: bitmap,
                adapter: Some(adapter),
            });
        }

        // Charged with the inputs already open: they are the cache's most
        // recently used files, so the room made for the merge's temp files
        // comes from files it does not read. The disk is checked after, once
        // that room is made.
        if let Some((charge, bytes)) = temp_files.as_mut() {
            charge_merge_temp_files(charge, *bytes).await?;
            check_scratch_disk_holds(disk_space(&manifest.options.scratch_dir()), *bytes)?;
        }

        // The merged file replaces its inputs, so it bakes the table-wide
        // average document length over everything else in the table plus
        // its own documents — the same statistic a fresh append bakes, and
        // what lets a compacted table score like an unfragmented one.
        //
        // The output stores the columns some input holds a value in: a
        // nullable column every input leaves out, or stores null in every
        // row, is left out of the merged file too, and reads back as null.
        let table_options = manifest.builder_options();
        let populated: HashSet<String> = inputs
            .iter()
            .flat_map(|input| input.populated_columns(&table_options.schema))
            .collect();
        let builder_options = table_options
            .storing_only(&populated)
            .with_fts_corpus_stats(manifest.fts_corpus_stats(superfiles))
            .with_merge_input_mb(merge_input_mb)
            .with_merge_budget(match &run {
                Some(run) => Arc::clone(&run.charges_to),
                None => Arc::clone(&self.inner().options.connection_memory_budget),
            });
        // The build is long, synchronous CPU work, so it runs on the
        // maintenance pool rather than the thread driving this future.
        // `run_on_pool` needs a `'static` closure, so everything it reads —
        // the merge included — is owned before it crosses over.
        let entries: Vec<Arc<SuperfileEntry>> = superfiles.to_vec();
        let merge = Arc::clone(&merge);
        // The merged superfile replaces its inputs; a merge that writes
        // postings gathers the term-index contribution as it goes.
        let head_sink = term_head_sink_for(&manifest)?;
        let mut term_heads: Option<(Box<dyn TermHeadSink>, usize)> = head_sink
            .as_ref()
            .map(|(sink, depth)| (Box::new(sink.clone()) as Box<dyn TermHeadSink>, *depth));
        let build = move || -> Result<(Bytes, _), BuildError> {
            let _span = detail_span!(
                "merge_build",
                output_bytes = tracing::field::Empty,
                cpu_ms = tracing::field::Empty,
                rss_anon_mb_before = tracing::field::Empty,
                rss_anon_mb_after = tracing::field::Empty,
                mem_available_mb_before = tracing::field::Empty,
                mem_available_mb_after = tracing::field::Empty,
            )
            .entered();
            let usage = RegionUsage::begin();
            // Every merge kind streams its output to a temp file and mmaps it
            // back, so the corpus-sized merge output is never held as an anon
            // Vec — the allocation that OOMs compaction on a memory-tight host.
            // Mapped pages are file-backed and reclaimable; downstream publish
            // takes `Bytes` unchanged (large superfiles already stream via
            // put_multipart). The file stays behind the bytes, so a publish
            // to a directory on this host links it into place instead of
            // writing the output a second time.
            let mut output = NamedTempFile::new_in(builder_options.scratch_dir())
                .map_err(|e| BuildError::Store(format!("merge temp create: {e}")))?;
            let stats = {
                let mut writer = BufWriter::new(output.as_file_mut());
                let stats = merge.build(
                    MergeInputs {
                        inputs: &inputs,
                        entries: &entries,
                        term_heads: Some(&mut term_heads),
                        superseded: &superseded_per_reader,
                        builder_options,
                        legacy: &legacy,
                    },
                    &mut writer,
                )?;
                writer
                    .flush()
                    .map_err(|e| BuildError::Store(format!("merge temp flush: {e}")))?;
                stats
            };
            let bytes = mmap_temp_file_bytes(output)
                .map_err(|e| BuildError::Store(format!("merge mmap: {e}")))?;
            record("output_bytes", bytes.len() as u64);
            usage.finish();
            Ok((bytes, stats))
        };
        // A merge sharing the maintenance pool with other merges can, while
        // it waits on its own nested parallel work, steal one of theirs and
        // run it to the end on top of itself, so concurrent merges stack on a
        // few threads. A pass running several gives each its own pool.
        let built = match run.and_then(|run| run.threads) {
            Some(threads) => run_on_own_pool(threads, "compaction merge", build).await,
            None => run_on_pool(Some(maint_pool()?), "compaction merge", build).await,
        };
        let (merged_bytes, superfile_stats) =
            built.map_err(|e| BuildError::Store(e.to_string()))??;
        // The build's own files are gone; only the output is left.
        if let Some((charge, _)) = temp_files.as_mut() {
            charge.shrink_to(merged_bytes.len() as u64);
        }

        let mut shard = ShardOutput::new_with_params(
            merged_bytes,
            superfile_stats.n_docs,
            superfile_stats.id_min,
            superfile_stats.id_max,
            superfile_stats.scalar_stats,
        );
        // A merge that drove the sink to its end hands the contribution
        // over; one that wrote no postings leaves the superfile's terms to
        // be read from its bytes.
        if let Some((sink, _)) = head_sink
            && let Some(contribution) = sink
                .into_contribution(shard.superfile_id(), superfile_stats.id_min)
                .map_err(|e| BuildError::Store(e.to_string()))?
        {
            shard = shard.with_term_contribution(contribution);
        }

        // A merge keeps a source stem only when every input carries the same
        // one. Inputs from different sources, or any unnamed input, produce
        // an unnamed superfile rather than a label that names one source
        // for rows from several.
        let stem = superfiles
            .first()
            .and_then(|first| first.stem.as_deref())
            .filter(|stem| superfiles.iter().all(|e| e.stem.as_deref() == Some(*stem)));
        let prepared_superfile = {
            let _span = detail_span!("prepare_merged_superfile").entered();
            // The snapshot the merged bytes were built from, not a fresh
            // load. A merge runs for minutes, so a schema change can land
            // while it does; deriving the entry's summaries from a newer
            // snapshot would key them to columns the output does not hold.
            // The merge replaces its inputs with one superfile.
            prepare_superfile_named(self.inner().as_ref(), &manifest, shard, stem)?
        };

        prepared_superfile.ok_or(BuildError::NoDocsToBuild)
    }

    /// Seal, merge, and stage one job for commit. Everything up to the
    /// manifest CAS: the caller decides whether to commit this job alone or
    /// batched with its siblings.
    ///
    /// On any failure here the job's own seals are cleared before returning,
    /// so a failed prepare leaves nothing behind for a sibling to trip over.
    #[cfg_attr(
        feature = "detailed-tracing",
        tracing::instrument(
            name = "prepare_compaction_job",
            skip_all,
            fields(
                role = self.role().as_str(),
                inputs = job.inputs.len(),
                partition_key = ?job.partition_key,
                estimated_output_bytes = job.estimated_output_bytes,
            )
        )
    )]
    #[cfg(test)]
    pub(crate) async fn prepare_compaction_job(
        &self,
        job: CompactionJob,
        stale_seal_timeout: Duration,
    ) -> Result<PreparedJob, CompactionError> {
        self.prepare_compaction_job_with(job, stale_seal_timeout, Arc::new(CompactionMerge), None)
            .await
    }

    /// As [`Self::prepare_compaction_job`], with the build injected — the
    /// seal, merge and stage cycle is identical, only the bytes differ.
    /// `run` is as in [`Self::merge_superfiles_with`].
    pub(crate) async fn prepare_compaction_job_with(
        &self,
        job: CompactionJob,
        stale_seal_timeout: Duration,
        merge: Arc<dyn SuperfileMerge>,
        run: Option<MergeRun>,
    ) -> Result<PreparedJob, CompactionError> {
        let inner = self.inner();
        let manifest = inner.manifest.load_full();
        let storage = manifest
            .options
            .storage
            .as_ref()
            .ok_or(CompactionError::NoStorage)?
            .clone();
        let wal_store = WalStore::new(storage.clone());

        // Resolve input Arc<SuperfileEntry> from the snapshot.
        let inputs = resolve_entries_to_remove(&manifest, &job.inputs)
            .map_err(CompactionError::SuperfileNotFound)?;

        let opts = Arc::clone(&inner.options);
        let max_retries = opts.max_commit_retries.max(1);

        // A merge the table's disk budget has no room for stops here, before
        // its inputs are sealed, so it leaves nothing to undo.
        let temp_bytes = merge_temp_file_bytes(&job);
        let mut scratch = opts.disk_cache.as_ref().map(|cache| cache.scratch_charge());
        if let Some(charge) = scratch.as_ref()
            && charge.could_hold(temp_bytes)
            && !temp_file_room_within(charge, temp_bytes, MERGE_TEMP_ROOM_WAIT).await
        {
            return Err(CompactionError::ScratchFull(format!(
                "the table's disk budget has room for {} of the {temp_bytes} bytes of temp \
                 files this merge needs",
                charge.room()
            )));
        }

        // Seal every input sidecar so no writer can land a tombstone
        // on a file that's about to disappear, and so another
        // compactor doesn't pick up the same inputs. If we die
        // before unsealing (crash, not a caught error), `seal`
        // itself lets a later compactor take over once the seal
        // goes stale.
        let compaction_id = Uuid::new_v4();
        let sealed_at = Utc::now();
        let sealed = seal_inputs(
            &wal_store,
            &job.inputs,
            compaction_id,
            sealed_at,
            stale_seal_timeout,
            max_retries,
        )
        .await?;

        // Under the seal no update can start landing in an input, but one
        // may already have landed there and not yet published its
        // replacement rows; merging now would drop the rows it replaces.
        let held = match input_held_by_unpublished_update(&wal_store, &inputs).await {
            Ok(held) => held,
            Err(e) => {
                unseal_all(&wal_store, sealed).await;
                return Err(e);
            }
        };
        if let Some((superfile_id, wal_id)) = held {
            unseal_all(&wal_store, sealed).await;
            return Err(CompactionError::UnpublishedUpdate {
                superfile_id,
                wal_id: wal_id.to_hex(),
            });
        }

        // The bitmaps `seal` GETs are the authoritative ones: read from
        // storage, under the seal, so nothing can land behind them.
        let sealed_tombstones: HashMap<Uuid, Arc<RoaringBitmap>> = sealed
            .iter()
            .map(|s| (s.superfile_id, Arc::new(s.bitmap.clone())))
            .collect();
        let merged_superfile = match self
            .merge_superfiles_with(
                &inputs,
                &sealed_tombstones,
                Arc::clone(&merge),
                job.merge_input_mb,
                scratch.as_mut().map(|charge| (charge, temp_bytes)),
                run,
            )
            .await
        {
            Ok(seg) => Some(seg),
            // Every input was fully dead — all cells tombstoned, or all
            // superseded by an in-place cell split. There is nothing live to
            // write, so commit the inputs' removal with no replacement entry:
            // a pure reclaim of the dead superfiles.
            Err(BuildError::NoDocsToBuild) => {
                scratch = None;
                None
            }
            Err(e) => {
                unseal_all(&wal_store, sealed).await;
                return Err(CompactionError::from(e));
            }
        };

        let (
            new_entries,
            pending_storage_writes,
            bytes_for_store,
            bytes_for_cache,
            merged_superfile_id,
            term_contributions,
        ) = match merged_superfile {
            Some(PreparedSuperfile {
                entry: merged_prepared,
                bytes_for_store,
                bytes_for_storage,
                bytes_for_cache,
                term_contribution,
            }) => {
                let merged_entry = Arc::new(SuperfileEntry {
                    // Carry the OLDEST input's birth_version so a merge of
                    // already-drained inputs stays <= the drain watermark
                    // (skipped, not re-drained). See the hidden-index
                    // `drained_ranges` design.
                    birth_version: inputs.iter().map(|e| e.birth_version).min().unwrap_or(0),
                    // Left empty: the manifest's `update()` stamps the
                    // partition key at commit time from `partition_hint`.
                    partition_key: Vec::new(),
                    partition_hint: inputs.first().and_then(|e| e.partition_hint),
                    vector_layout: inputs
                        .first()
                        .map(|e| e.vector_layout)
                        .unwrap_or(VectorLayout::Ivf),
                    ..(*merged_prepared).clone()
                });
                let id = merged_entry.superfile_id;
                let storage_write = match bytes_for_storage {
                    Some(w) => w,
                    None => {
                        unseal_all(&wal_store, sealed).await;
                        return Err(CompactionError::EmptyMergedSuperfile);
                    }
                };
                (
                    vec![merged_entry],
                    vec![storage_write],
                    bytes_for_store,
                    bytes_for_cache,
                    id,
                    term_contribution.into_iter().collect::<Vec<_>>(),
                )
            }
            // Pure reclaim: remove the dead inputs, add no replacement.
            None => (Vec::new(), Vec::new(), None, None, Uuid::nil(), Vec::new()),
        };

        // Before the manifest swap: an orphan sidecar is recoverable, a live
        // output with no tombstones is not. One-in-one-out builds only, so a
        // batch never carries more than one.
        let carried_sidecar = match carry_tombstones_to_output(
            merge.as_ref(),
            &wal_store,
            &inputs,
            &new_entries,
            &sealed,
        )
        .await
        {
            Ok(id) => id,
            Err(e) => {
                unseal_all(&wal_store, sealed).await;
                return Err(e);
            }
        };

        Ok(PreparedJob {
            input_ids: job.inputs,
            compaction_id,
            sealed_at,
            carried_sidecar,
            sealed,
            new_entries,
            pending_storage_writes,
            bytes_for_store,
            bytes_for_cache,
            merged_superfile_id,
            term_contributions,
            scratch,
        })
    }

    /// Commit a batch of prepared merges in ONE manifest CAS: every new entry
    /// added and every input removed together.
    ///
    /// The jobs a pass plans never share an input, so a batch's removals are
    /// disjoint and its additions independent — the manifest cannot tell a
    /// batch of N from N separate commits, except that it produces one
    /// generation instead of N.
    ///
    /// A single-job batch is exactly the historical per-job commit, which is
    /// what keeps a serial pass byte-for-byte what it was.
    ///
    /// `jobs` is what this commit was handed and `committed` what survived, so
    /// a job whose inputs another compactor took shows as a gap between them.
    #[cfg_attr(
        feature = "detailed-tracing",
        tracing::instrument(
            name = "commit_compaction_batch",
            skip_all,
            fields(
                role = self.role().as_str(),
                jobs = batch.len(),
                attempts = tracing::field::Empty,
                committed = tracing::field::Empty,
            )
        )
    )]
    pub(crate) async fn commit_compaction_batch(
        &self,
        mut batch: Vec<PreparedJob>,
    ) -> Result<(), CompactionError> {
        if batch.is_empty() {
            return Ok(());
        }
        let inner = self.inner();
        let manifest = inner.manifest.load_full();
        let storage = manifest
            .options
            .storage
            .as_ref()
            .ok_or(CompactionError::NoStorage)?
            .clone();
        let wal_store = WalStore::new(storage.clone());
        let opts = Arc::clone(&inner.options);
        let max_retries = opts.max_commit_retries.max(1);

        // Raised by a job that lost its inputs to another compactor after we
        // had already merged. The remaining jobs still commit; the error is
        // surfaced once the batch has settled.
        let mut deferred_error: Option<CompactionError> = None;

        // At most one job can have pre-written its output's sidecar: only a
        // one-in-one-out build carries tombstones, and those run one at a
        // time. `try_commit_attempt` registers a single one.
        let carried: Vec<Uuid> = batch.iter().filter_map(|p| p.carried_sidecar).collect();
        if carried.len() > 1 {
            return Err(CompactionError::Build(format!(
                "{} jobs in one batch carried a tombstone sidecar; a commit can register one",
                carried.len()
            )));
        }
        let carried_sidecar = carried.first().copied();
        // Raised when an attempt finds its manifest id taken by a list that
        // was never published, so later attempts derive their id past it.
        let mut next_id_floor: u64 = 0;
        // The batch's term-index delta, built on the first attempt and
        // appended again by any retry instead of rebuilt.
        let mut reserved_layer: Option<ReservedLayer> = None;
        // Parts rebuilt for the batch's removals, reused by any retry.
        let mut rebuilt_parts = RebuiltParts::default();
        let started = Instant::now();
        // Before the first attempt writes anything its manifest names; see `ReclaimFence`.
        let ticket = inner.reclaim_fence.ticket();

        // Ends through the arms below: a commit, an error, or a lost race
        // with neither attempts nor time left.
        for attempt in 0.. {
            let mut current = inner.manifest.load_full();
            if next_id_floor > 0 {
                current = Arc::new(current.with_next_manifest_id_floor(next_id_floor));
            }

            // Another compactor already merged some job's inputs — that job has
            // nothing left to commit, so drop it and keep the rest. On a retry
            // this is a lost race rather than a benign no-op, because we had
            // resolved those inputs once already.
            let mut resolved: Vec<(usize, Vec<Arc<SuperfileEntry>>)> = Vec::new();
            let mut vanished: Vec<usize> = Vec::new();
            for (i, prepared) in batch.iter().enumerate() {
                match resolve_entries_to_remove(&current, &prepared.input_ids) {
                    Ok(entries) => resolved.push((i, entries)),
                    Err(missing) => {
                        if attempt > 0 {
                            deferred_error
                                .get_or_insert(CompactionError::SuperfileNotFound(missing));
                        }
                        vanished.push(i);
                    }
                }
            }
            // Drop the vanished jobs back-to-front so the surviving indices
            // stay valid. Their seals go with them: on a retry the inputs are
            // gone, so there is no sidecar left to clear.
            for i in vanished.into_iter().rev() {
                batch.remove(i);
            }
            if batch.is_empty() {
                return match deferred_error {
                    Some(e) => Err(e),
                    None => Ok(()),
                };
            }

            let stale = match restamp_seals(&wal_store, &mut batch, Utc::now()).await {
                Ok(stale) => stale,
                // Storage failed, so nothing is known about who holds these
                // sidecars and the batch cannot be committed on the strength
                // of it. A transient error costs this batch only; the refresh
                // after it shows whether storage is really down.
                Err(e) => {
                    unseal_batch(&wal_store, batch).await;
                    let message = e.to_string();
                    return Err(match commit_failure(sidecar_commit_error(e)) {
                        CompactionError::BatchDropped(_) => CompactionError::BatchDropped(message),
                        _ => CompactionError::Seal(message),
                    });
                }
            };
            // Back-to-front so the surviving indices stay valid. `resolved[k]`
            // is `batch[k]`'s, since both were built walking the batch in
            // order; the index stored in `resolved` predates the vanished
            // removal and must not address either.
            debug_assert_eq!(resolved.len(), batch.len());
            let mut dropped: Vec<PreparedJob> = Vec::with_capacity(stale.len());
            for (i, _) in stale.into_iter().rev() {
                dropped.push(batch.remove(i));
                resolved.remove(i);
            }
            // A dropped job's seals must be cleared: only the input that lost
            // the CAS has left our hands, while the ones re-stamped before it
            // carry a FRESH window under a compaction that will never commit,
            // and the ones after it still carry prepare's. Left behind they
            // block every delete resolving there and fail the next pass
            // outright, since `seal` answers `AlreadySealed` without retrying.
            if !dropped.is_empty() {
                unseal_batch(&wal_store, dropped).await;
            }
            if batch.is_empty() {
                return match deferred_error {
                    Some(e) => Err(e),
                    None => Ok(()),
                };
            }

            let entries_to_remove: Vec<Arc<SuperfileEntry>> =
                resolved.into_iter().flat_map(|(_, e)| e).collect();
            let new_entries: Vec<Arc<SuperfileEntry>> = batch
                .iter()
                .flat_map(|p| p.new_entries.iter().cloned())
                .collect();
            // A term contribution owns a spilled file and is not cloneable, so
            // the batch's are borrowed out for the attempt and handed back if
            // it has to be retried. `owners` records which job each came from.
            let mut term_contributions: Vec<TermContribution> = Vec::new();
            let mut contribution_owners: Vec<usize> = Vec::new();
            for (i, prepared) in batch.iter_mut().enumerate() {
                for contribution in prepared.term_contributions.drain(..) {
                    term_contributions.push(contribution);
                    contribution_owners.push(i);
                }
            }
            // Successful PUTs are drained from this vec, so a retry re-writes
            // only what the previous attempt failed to land.
            let mut pending_storage_writes: Vec<(String, Bytes)> = batch
                .iter_mut()
                .flat_map(|p| p.pending_storage_writes.drain(..))
                .collect();
            let mut pending_storage_replaces: Vec<(String, Bytes)> = Vec::new();

            // The CAS on its own, separated from the cache warm and reclaim
            // that follow it: one span over the whole retry loop could not
            // tell a slow pointer write from several fast ones plus backoff.
            // The seals have to still be ours when the swap lands, not merely
            // when the uploads started: `try_commit_attempt` writes every
            // merged superfile before its pointer PUT, and a seal that expired
            // during that lets a delete land a tombstone on an input this
            // commit then removes.
            let mut fence = SealFence {
                wal_store: &wal_store,
                batch: &mut batch,
            };
            let attempted_id = current.get_next_manifest_id();
            // The batch's layer rides this attempt as a run of one.
            let mut reserved_run = [ReservedSegment {
                contributions: term_contributions.len(),
                layer: reserved_layer.take(),
            }];
            // Boxed: a commit attempt's future is hundreds of KB, and held
            // inline it makes every enclosing compaction future that size
            // too, which a debug build copies onto the stack at each poll
            // frame up the chain - past a 2 MiB blocking thread's stack.
            let attempt_outcome = Box::pin(try_commit_attempt(
                storage.clone(),
                Arc::clone(&opts),
                Arc::clone(&current),
                &new_entries,
                &entries_to_remove,
                NewEntryBirthVersions::Preserve,
                carried_sidecar,
                &mut pending_storage_writes,
                &mut pending_storage_replaces,
                &term_contributions,
                Some(&mut reserved_run),
                Some(&mut rebuilt_parts),
                Some(&mut fence),
                Some((&ticket, &current)),
                &inner.commit_contention,
                None,
            ))
            .instrument(detail_span!(
                "compaction_commit_attempt",
                attempt = attempt,
                attempted_id = attempted_id,
                superfiles_added = new_entries.len(),
                superfiles_removed = entries_to_remove.len(),
                lost = tracing::field::Empty,
            ))
            .await;
            let [reserved_segment] = reserved_run;
            reserved_layer = reserved_segment.layer;
            match attempt_outcome {
                Ok(new_manifest) => {
                    record("attempts", attempt + 1);
                    record("committed", batch.len());
                    // This attempt's own removals, resolved against its own base above, so a
                    // retry that found fewer inputs records only those.
                    inner.note_superseded(&current, &new_manifest, &entries_to_remove);
                    #[cfg(test)]
                    inner.pause_at(PausePoint::CompactionBeforeStore).await;
                    inner.advance_manifest(Arc::new(new_manifest));
                    #[cfg(test)]
                    inner.pause_at(PausePoint::CompactionAfterStore).await;
                    // Point the sidecar cache at the manifest just published;
                    // until then a carried sidecar has no seq and reads as absent.
                    inner.reconcile_tombstone_seqs();
                    // Warm each merged superfile into the in-memory reader
                    // cache, same as a normal writer commit does. Without
                    // this every query against it misses and re-fetches +
                    // re-opens from storage every single time.
                    //
                    // Opening a reader verifies the whole superfile's CRC, a
                    // pass over its bytes, so a batch of several outputs
                    // opens them side by side on the reader pool: one after
                    // another they held the commit for a quarter of a second
                    // per gigabyte of output. A lone output, the common
                    // case, opens here; handing it to a pool and back would
                    // only add the hops.
                    let mut warms: Vec<(Uuid, SuperfileUri, Bytes)> = batch
                        .iter()
                        .filter_map(|prepared| {
                            let (uri, bytes) = prepared.bytes_for_store.clone()?;
                            Some((prepared.merged_superfile_id, uri, bytes))
                        })
                        .collect();
                    if warms.len() > 1 {
                        // One pool task per output, awaited from here: a task
                        // fanning out inside the pool would wait by stealing,
                        // and could pick up a query's work while it waits.
                        let warmed = future::join_all(warms.into_iter().map(|warm| {
                            let store = Arc::clone(&opts.store);
                            run_on_pool_unless_blocking(
                                Some(&opts.reader_pool),
                                "compaction reader-cache warm",
                                move || warm_reader_cache(&*store, warm),
                            )
                        }))
                        .await;
                        for error in warmed.into_iter().filter_map(Result::err) {
                            warn!(%error, "compact: the reader-cache warm did not finish");
                        }
                    } else if let Some(warm) = warms.pop() {
                        warm_reader_cache(&*opts.store, warm);
                    }

                    // Drop the merged-away inputs so the in-memory cache
                    // doesn't grow forever across repeated compactions.
                    // The disk cache is already size-bounded (LRU), so its
                    // stale entries just age out on their own.
                    for entry in &entries_to_remove {
                        opts.store.remove(&entry.uri);
                    }

                    // Disk-cache warm + background storage reclaim ride the
                    // shared post-commit finalizer (the same path writer
                    // commits use), so the two paths can't drift.
                    // Each output goes with its temp-file charge, which the
                    // warm gives back as the cache takes the output over.
                    let pending_cache_inserts: Vec<_> = batch
                        .iter_mut()
                        .filter_map(|p| Some((p.bytes_for_cache.clone()?, p.scratch.take())))
                        .collect();
                    finalize_compaction_commit(
                        Arc::clone(inner),
                        &storage,
                        &new_entries,
                        &entries_to_remove,
                        pending_cache_inserts,
                    )
                    .await;

                    // The layer's objects were written by this process in the
                    // current layout, so the term-index refresh that follows
                    // a compaction need not ask storage whether they are there.
                    if let Some(layer) = reserved_layer.as_ref() {
                        inner
                            .term_index_objects_seen
                            .lock()
                            .expect("term-index objects seen")
                            .extend(layer.written_objects());
                    }
                    // What the commit is done with is dropped off its path;
                    // see [`RetiredScratch`].
                    inner.retired_scratch.retire((
                        mem::take(&mut batch),
                        mem::take(&mut term_contributions),
                        reserved_layer.take(),
                        mem::take(&mut rebuilt_parts),
                        mem::take(&mut pending_storage_writes),
                    ));

                    return match deferred_error {
                        Some(e) => Err(e),
                        None => Ok(()),
                    };
                }
                // A lost pointer CAS and a seal taken over are the same kind of
                // failure: nothing was published, and the next attempt
                // re-resolves against what is there now. Without this arm a
                // single stolen seal would take the catch-all below, unsealing
                // and discarding every finished, already-uploaded merge in the
                // batch and ending the pass.
                Err(
                    e @ (CommitError::WriteContentionExhausted
                    | CommitError::InputsChanged { .. }
                    | CommitError::SweptObject { .. }),
                ) if attempt + 1 < max_retries || started.elapsed() < COMMIT_RETRY_BUDGET => {
                    warn!(
                        jobs = batch.len(),
                        attempt,
                        max_retries,
                        error = %e,
                        "compaction commit lost a race, retrying"
                    );
                    // A sweep deleted an object the attempt named: the layer is built and
                    // written again rather than appended as stored.
                    if matches!(e, CommitError::SweptObject { .. }) {
                        reserved_layer = None;
                    }
                    // Put the undrained writes and the borrowed contributions
                    // back so the next attempt still knows what it owes.
                    redistribute_pending_writes(&mut batch, pending_storage_writes);
                    for (contribution, owner) in
                        term_contributions.into_iter().zip(contribution_owners)
                    {
                        batch[owner].term_contributions.push(contribution);
                    }
                    time::sleep(Duration::from_millis(random_range(
                        RETRY_PAUSE_MIN_MS..=RETRY_PAUSE_MAX_MS,
                    )))
                    .await;
                    if let Err(e) = self.refresh().await {
                        unseal_batch(&wal_store, batch).await;
                        return Err(CompactionError::Refresh(e.to_string()));
                    }
                    // Only a lost list or pointer write can mean a taken id;
                    // a seal taken over loses before anything is written.
                    if matches!(e, CommitError::WriteContentionExhausted) {
                        let refreshed_id = inner.manifest.load().get_manifest_id();
                        next_id_floor = next_id_floor
                            .max(orphaned_id_floor(&storage, refreshed_id, attempted_id).await);
                    }
                }
                Err(e) => {
                    inner.note_commit_error(&e);
                    unseal_batch(&wal_store, batch).await;
                    return Err(commit_failure(e));
                }
            }
        }

        unseal_batch(&wal_store, batch).await;
        Err(CompactionError::BatchDropped(
            "commit retries exhausted".to_string(),
        ))
    }

    /// Seal, merge and commit one job on its own, with no refresh after.
    /// Production runs jobs through [`Self::run_compaction_jobs`]; this is the
    /// single-job shorthand the compaction tests drive directly.
    #[cfg(test)]
    pub(crate) async fn run_compaction_job(
        &self,
        job: CompactionJob,
        stale_seal_timeout: Duration,
    ) -> Result<(), CompactionError> {
        self.run_compaction_job_with(job, stale_seal_timeout, Arc::new(CompactionMerge))
            .await
            .map(|_| ())
    }

    /// As [`Self::run_compaction_job`], with the build injected: admit
    /// ([`Self::admit_alone`]), prepare and commit one job on its own,
    /// reporting whether it landed.
    ///
    /// A job whose inputs another compactor replaced, or whose input changed
    /// under its seal, did not commit and is not an error to its caller: the
    /// work is simply redone later against what is there now.
    pub(crate) async fn run_compaction_job_with(
        &self,
        job: CompactionJob,
        stale_seal_timeout: Duration,
        merge: Arc<dyn SuperfileMerge>,
    ) -> Result<JobOutcome, CompactionError> {
        let (run, group) = self.admit_alone(&job).await?;
        // Preparing reports its own failures, an input that was never in the
        // manifest among them. Only the manifest swap can find the inputs
        // gone, which is the race this outcome is for rather than an error.
        let prepared = self
            .prepare_compaction_job_with(job, stale_seal_timeout, merge, Some(run))
            .await;
        // The merge has run: only its output is left, held to the commit.
        drop(group);
        match self.commit_compaction_batch(vec![prepared?]).await {
            Ok(()) => Ok(JobOutcome::Committed),
            Err(CompactionError::SuperfileNotFound(_)) => Ok(JobOutcome::InputsAlreadyReplaced),
            Err(e) => Err(e),
        }
    }

    /// Admit `job` as a pass admits a merge with none of its own running: sized from its
    /// footers under a bounded budget, and charged its expected peak in a [`MergeChargeGroup`]
    /// even past the room. It runs on the maintenance pool. The group lives until it has run.
    async fn admit_alone(
        &self,
        job: &CompactionJob,
    ) -> Result<(MergeRun, MergeChargeGroup), CompactionError> {
        let memory = self.merge_memory(None);
        let budget = &self.inner().options.connection_memory_budget;
        // A measure-only budget has room for any merge, so its footers are not read to size it.
        let shapes = match budget.merge_admission_room() {
            Some(_) => {
                let entries = job_entries(&self.inner().manifest.load(), job);
                let mut reads = FooterReads::default();
                let permits = input_open_permits();
                self.footer_input_shapes(job, &entries, &memory, permits, true, &mut reads)
                    .await
            }
            None => None,
        };
        let widths = shapes.as_deref().map(combined_widths).unwrap_or_default();
        let expected = memory.admission_charge(job, widths);
        if budget
            .merge_admission_room()
            .is_some_and(|room| (room as u64) < expected)
        {
            #[cfg(test)]
            budget.record_started_without_room();
            warn!(
                room = budget.merge_admission_room(),
                expected, "merge started past the connection budget's room"
            );
        }
        let group = MergeChargeGroup::new(budget, usize::try_from(expected).unwrap_or(usize::MAX));
        let run = MergeRun {
            threads: None,
            charges_to: Arc::clone(group.budget()),
        };
        Ok((run, group))
    }

    /// Run a pass's planned jobs, up to `concurrency` merges in flight, and
    /// commit each as it finishes.
    ///
    /// Merges are admitted one at a time against the host and committed when
    /// ready, taking along whatever else has finished. One commit runs at a
    /// time, beside the merges rather than in front of them: while it runs,
    /// merges keep starting and the ones that finish wait for the next batch.
    /// A finished merge holds its output in memory until it commits, so the
    /// ones waiting count against `concurrency` just like the ones running.
    /// A merge that fails, or a batch whose commit is dropped, does not cost
    /// the others their work: the rest still merge and commit. The first
    /// failed merge, lost input, or the dropped batch that stopped the pass
    /// surfaces after. Otherwise returns how many jobs were dropped, at
    /// commit or to an input another compactor sealed after planning.
    async fn run_compaction_jobs(
        &self,
        jobs: Vec<CompactionJob>,
        stale_seal_timeout: Duration,
        concurrency: usize,
    ) -> Result<usize, CompactionError> {
        self.run_compaction_jobs_with(jobs, stale_seal_timeout, concurrency, memory_budget)
            .await
    }

    /// Whether this table merges by size tier rather than packing to a target
    /// size: the hidden vector index does, so a cell's clusters keep being
    /// retrained as it grows.
    fn merges_by_size_tier(&self) -> bool {
        self.role() == TableRole::VectorIndex
    }

    /// Whether merges read their inputs from this host's disk: the table is
    /// stored there, or has a disk cache. Otherwise a merge holds each input in
    /// memory whole.
    fn maps_merge_inputs(&self) -> bool {
        let options = &self.inner().options;
        options.disk_cache.is_some()
            || options
                .storage
                .as_ref()
                .is_some_and(|storage| storage.local_path("").is_some())
    }

    /// What this table's merges hold (see [`MergeMemory`]), and, from the
    /// host reading `host` (`(available, total)` bytes), the most one may be
    /// planned to: what the host has free beyond the share the runner keeps
    /// ([`MERGE_MEMORY_RESERVE_PERCENT`]). `None` sets no limit.
    fn merge_memory(&self, host: Option<(u64, u64)>) -> MergeMemory {
        let manifest = self.inner().manifest.load();
        let scalar_schema = manifest.scalar_schema();
        MergeMemory {
            row_bytes: null_row_bytes(&scalar_schema),
            fields: scalar_schema.fields().len() as u64,
            indexed: !manifest.fts_configs().is_empty() || !manifest.vector_configs().is_empty(),
            fts: !manifest.fts_configs().is_empty(),
            gathered: !manifest.vector_configs().is_empty(),
            training_row_bytes: manifest
                .vector_configs()
                .iter()
                .map(|config| (config.dim * size_of::<f32>()) as u64)
                .max()
                .unwrap_or(0),
            reclaimable: self.merges_by_size_tier() && self.maps_merge_inputs(),
            limit: host.map(|(available, _)| {
                available.saturating_mul(100 - MERGE_MEMORY_RESERVE_PERCENT) / 100
            }),
        }
    }

    /// As [`Self::run_compaction_jobs`], with the host memory reading
    /// injected: `(available, total)` bytes, or `None` where memory cannot
    /// be read, which never throttles.
    async fn run_compaction_jobs_with(
        &self,
        jobs: Vec<CompactionJob>,
        stale_seal_timeout: Duration,
        concurrency: usize,
        host_memory: fn() -> Option<(u64, u64)>,
    ) -> Result<usize, CompactionError> {
        let concurrency = concurrency.max(1);
        // What each merge here is charged for until its allocation shows up
        // in the host reading.
        let memory = self.merge_memory(None);
        // The pool is shared among the merges that will actually run side
        // by side, which memory bounds before the configured concurrency
        // does: on a host whose cores outnumber the merges its memory
        // admits, widths cut from the configured concurrency would hand
        // each merge one thread and leave the rest of the cores idle for
        // the whole pass.
        let in_flight = admittable_merges(concurrency, &jobs, &memory, host_memory());
        let mut settings = MergeSettings {
            stale_seal_timeout,
            merge_threads: merge_pool_widths(maint_pool()?.current_num_threads(), in_flight, &jobs),
        };
        let mut charges = MergeCharges::new(memory);
        let mut sizing = BudgetSizing::default();
        let mut queued: VecDeque<(usize, CompactionJob)> = jobs.into_iter().enumerate().collect();
        let mut merging: JoinSet<(usize, Result<PreparedJob, CompactionError>)> = JoinSet::new();
        // Finished merges waiting for the next commit.
        let mut ready: Vec<(usize, PreparedJob)> = Vec::new();
        // The one commit in flight; terminated when none is.
        let mut committing = pin!(Fuse::terminated());
        let mut first_error: Option<CompactionError> = None;
        let mut fatal: Option<CompactionError> = None;
        // Merges and commits that failed since a batch last committed.
        let mut failures_in_a_row = 0usize;
        let mut stop_admitting = false;
        let mut dropped = DroppedJobs::default();
        // When the next admission may be considered. A deadline rather than a
        // fresh timer per iteration: a merge finishing is not a reason to make
        // the next admission wait another full settle, and under merges
        // shorter than the settle a restarting timer would never elapse at all
        // and the width would collapse to one.
        let mut next_admission = time::Instant::now() + MERGE_ADMIT_SETTLE;
        // Admission checks the host refused since the last merge started, so
        // the admit log shows how long memory held the next merge back.
        let mut held_back = 0u64;
        // The host or the disk budget refused the next merge the room it
        // needs while finished merges held their outputs; committing them is
        // what frees it.
        let mut needs_room = false;

        while !queued.is_empty()
            || !merging.is_empty()
            || !committing.is_terminated()
            || !ready.is_empty()
        {
            // A finished merge commits when a commit is the only way forward:
            // nothing is left merging, a queued merge waits on the slot or
            // the memory its output holds, or the pass has stopped admitting.
            // Otherwise it waits for the merges still running and rides with
            // them: one CAS and one layer, which the fold after the pass
            // moves into place instead of merging the several that a wave
            // committing as each merge finished would leave. Its output was
            // resident while it merged, so holding it costs nothing the wave
            // did not already pay.
            let commit_due = merging.is_empty()
                || stop_admitting
                || (!queued.is_empty()
                    && (merging.len() + ready.len() >= concurrency || needs_room));
            if committing.is_terminated() && !ready.is_empty() && commit_due {
                needs_room = false;
                // Plan order within the batch, which is as much of it as
                // committing merges when they finish can preserve.
                ready.sort_by_key(|(plan_index, _)| *plan_index);
                charges.batch_started(ready.iter().map(|(plan_index, _)| *plan_index));
                let batch: Vec<PreparedJob> = mem::take(&mut ready)
                    .into_iter()
                    .map(|(_, prepared)| prepared)
                    .collect();
                committing.set(self.commit_and_refresh(batch).fuse());
            }

            // Nothing running: start one without consulting the host. A table
            // whose single job does not fit still has to compact, and stalling
            // it would strand exactly the tables that most need compacting.
            if merging.is_empty() && committing.is_terminated() {
                if stop_admitting {
                    break;
                }
                // Nothing of this pass is resident, so this reading is what
                // the merges admitted from here are charged against.
                charges.rebase(host_memory());
                // Nor is any merge charging the budget, so a job too large
                // for its room still starts, cut to its fewest inputs.
                let widths = self
                    .fit_front_to_budget(&mut queued, &charges, &mut sizing, &mut settings, true)
                    .await
                    .unwrap_or_default();
                self.admit_next_merge(
                    &mut queued,
                    &mut merging,
                    &mut charges,
                    &settings,
                    &mut held_back,
                    widths,
                );
                next_admission = time::Instant::now() + MERGE_ADMIT_SETTLE;
                continue;
            }

            // Cheap half of the admission test, as a select guard; the half
            // that reads the host runs inside the branch, after the settle.
            // Failures in a row stop the pass admitting more: under a systemic
            // one, say storage is down and every seal exhausts its retries,
            // admitting the rest of the plan only burns each job's retries to
            // reach the same error. One failure on its own is usually that
            // job's, and the rest of the plan still runs.
            // Merges waiting for the commit hold their outputs in memory, so
            // they take a slot until it lands.
            let holding = merging.len() + ready.len();
            let may_admit =
                !stop_admitting && admits_another_merge(holding, concurrency, queued.len(), true);
            let is_committing = !committing.is_terminated();
            let has_merges = !merging.is_empty();
            let joined = tokio::select! {
                // A settled commit first, so the next batch goes out without
                // waiting and its outcome counts before anything is admitted.
                biased;
                (batch_jobs, commit, refreshed) = &mut committing, if is_committing => {
                    // Committed or dropped, the batch's outputs are no longer
                    // held, so its merges stop being charged.
                    charges.batch_done();
                    // Both failures leave by the same door: merges are still
                    // running, and returning here would drop their tasks with
                    // their seals placed and nothing to clear them until they
                    // went stale. The refresh also runs after a dropped batch,
                    // so storage that cannot be read ends the pass here. One
                    // that only refuses writes is stopped by
                    // `MAX_FAILURES_IN_A_ROW` instead.
                    if let Err(e) = refreshed {
                        fatal = Some(CompactionError::Refresh(e));
                        break;
                    }
                    match commit {
                        Ok(()) => failures_in_a_row = 0,
                        // Another writer replaced some inputs, which is a race
                        // rather than a sick table. The rest of the batch may
                        // have committed.
                        Err(e @ CompactionError::SuperfileNotFound(_)) => {
                            failures_in_a_row = 0;
                            first_error.get_or_insert(e);
                        }
                        Err(e @ CompactionError::BatchDropped(_)) => {
                            dropped.record(batch_jobs, e);
                            failures_in_a_row += 1;
                        }
                        Err(e) => {
                            fatal = Some(e);
                            break;
                        }
                    }
                    stop_admitting |= failures_in_a_row >= MAX_FAILURES_IN_A_ROW;
                    continue;
                }
                // A merge that has finished should join the next batch and
                // free its slot rather than wait behind an admission.
                joined = merging.join_next_with_id(), if has_merges => joined,
                // The settle runs with every admitted merge in flight, so the
                // reading that follows it sees their allocations rather than
                // an idle host. That is the whole feedback loop: admit, let it
                // land, look at what is left, decide again.
                _ = time::sleep_until(next_admission), if may_admit => {
                    // Something is always running here, a merge or a commit,
                    // so this merge always needs the host's room, judged with
                    // the merges admitted but not yet resident charged for.
                    let host_has_room = charges.room(host_memory());
                    // On a table with a disk cache the merge's temp files
                    // need room in its disk budget too, beside those of the
                    // merges in flight.
                    let disk_has_room = match (queued.front(), self.inner().options.disk_cache.as_ref()) {
                        (Some((_, job)), Some(cache)) => {
                            charges.temp_files_fit(job, cache.scratch_cap())
                        }
                        _ => true,
                    };
                    let fits = match host_has_room
                        && disk_has_room
                        && admits_another_merge(holding, concurrency, queued.len(), true)
                    {
                        true => self.fit_front_to_budget(&mut queued, &charges, &mut sizing, &mut settings, false).await,
                        false => None,
                    };
                    if let Some(widths) = fits {
                        self.admit_next_merge(&mut queued, &mut merging, &mut charges, &settings, &mut held_back, widths);
                    } else {
                        held_back += 1;
                        needs_room |= refusal_frees_by_committing(host_has_room, disk_has_room);
                    }
                    // Advanced whether or not the host had room: a deadline
                    // left in the past would re-fire immediately and spin on
                    // `/proc` until a merge finished.
                    next_admission = time::Instant::now() + MERGE_ADMIT_SETTLE;
                    continue;
                }
            };
            let Some(joined) = joined else {
                continue;
            };

            let joined = charges.settle(joined);
            if collect_merge(joined, &mut ready, &mut first_error, &mut dropped) {
                failures_in_a_row += 1;
            }
            // Whatever else has already finished rides along in the same CAS.
            // Polling once never waits, so committing early costs a sibling
            // nothing and merges that land together still batch.
            while let Some(next) = merging.try_join_next_with_id() {
                let next = charges.settle(next);
                if collect_merge(next, &mut ready, &mut first_error, &mut dropped) {
                    failures_in_a_row += 1;
                }
            }
            stop_admitting |= failures_in_a_row >= MAX_FAILURES_IN_A_ROW;
        }

        if dropped.jobs > 0 {
            warn!(dropped_jobs = dropped.jobs, "compaction pass dropped jobs");
        }
        // A pass that stopped admitting on dropped batches must not read as a
        // success.
        if stop_admitting && let Some(e) = dropped.last {
            first_error.get_or_insert(e);
        }
        if let Some(e) = fatal {
            // Finished merges waiting for a commit, and merges still running,
            // hold seals this pass will not commit. Clear them rather than
            // leave them to age out.
            self.unseal_remaining(ready, merging).await;
            return Err(e);
        }
        if let Some(e) = first_error {
            return Err(e);
        }
        Ok(dropped.jobs)
    }

    /// Commit one batch, then refresh, so the pass sees what landed.
    async fn commit_and_refresh(&self, batch: Vec<PreparedJob>) -> CommitOutcome {
        let jobs = batch.len();
        let commit = self.commit_compaction_batch(batch).await;
        let refreshed = self.refresh().await.map(|_| ()).map_err(|e| e.to_string());
        (jobs, commit, refreshed)
    }

    /// Start one merge, tagged with its position in the plan.
    ///
    /// Spawned rather than held in a future this loop polls: the loop handles
    /// one event at a time, and a merge parked in a future polled only by it
    /// would stall while the loop works on something else.
    /// Admit the job at the head of `queued`: charge it, log the admission
    /// and start its merge. The caller has decided there is room.
    fn admit_next_merge(
        &self,
        queued: &mut VecDeque<(usize, CompactionJob)>,
        merging: &mut JoinSet<(usize, Result<PreparedJob, CompactionError>)>,
        charges: &mut MergeCharges,
        settings: &MergeSettings,
        held_back: &mut u64,
        widths: InputWidths,
    ) {
        let (plan_index, job) = queued.pop_front().expect("the caller checked the queue");
        let expected = charges.memory.admission_charge(&job, widths);
        let group = MergeChargeGroup::new(
            &self.inner().options.connection_memory_budget,
            usize::try_from(expected).unwrap_or(usize::MAX),
        );
        let task = self.spawn_merge(
            merging,
            plan_index,
            &job,
            settings,
            Arc::clone(group.budget()),
        );
        charges.admit(task, plan_index, &job, Some(group));
        log_merge_admitted(merging.len(), queued.len(), *held_back, charges.total());
        *held_back = 0;
    }

    /// Fit the job at the head of `queued` to the room the connection budget
    /// has beside the merges in flight on it, of every table, less the floor
    /// kept for queries and ingest (see
    /// [`ConnectionMemoryBudget::merge_admission_room`]), cutting it to
    /// the most inputs that fit and queueing the rest next as a job of their
    /// own, and hand back what its inputs tell its estimate. A measure-only
    /// budget has room for any job. `None` when the queue is empty, or,
    /// unless `force`, which cuts it to [`MIN_MERGE_INPUTS`] anyway, when not
    /// even that many fit or its footers are not all read.
    async fn fit_front_to_budget(
        &self,
        queued: &mut VecDeque<(usize, CompactionJob)>,
        charges: &MergeCharges,
        sizing: &mut BudgetSizing,
        settings: &mut MergeSettings,
        force: bool,
    ) -> Option<InputWidths> {
        let (plan_index, job) = queued.front_mut()?;
        let budget = &self.inner().options.connection_memory_budget;
        let Some(room) = budget.merge_admission_room().map(|room| room as u64) else {
            return Some(InputWidths::default());
        };
        let mut front = match sizing.front.take() {
            Some(front) if front.plan_index == *plan_index => front,
            _ => FrontJob {
                plan_index: *plan_index,
                entries: job_entries(&self.inner().manifest.load(), job),
                shapes: None,
            },
        };
        if front.shapes.is_none() {
            // No footer sizes a row below the table's null row, so a job too
            // big even at that waits unread.
            let least = least_input_shapes(job, &front.entries, &charges.memory);
            if force || fit_job_to_room(job, &least, &charges.memory, room).is_some() {
                // Unless forced, merges are running, and the loop sizing this
                // job joins and commits them: it does not wait on storage.
                let (permits, reads) = (input_open_permits(), &mut sizing.reads);
                front.shapes = self
                    .footer_input_shapes(
                        job,
                        &front.entries,
                        &charges.memory,
                        permits,
                        force,
                        reads,
                    )
                    .await;
            }
        }
        let Some(shapes) = front.shapes.as_deref() else {
            sizing.front = Some(front);
            return None;
        };
        // Reading the footers may have waited on storage while merges of other
        // tables took room, so the job is cut to the room as it is now.
        let room = budget.merge_admission_room().map_or(room, |now| now as u64);
        let fewest = fewest_inputs(shapes);
        let kept = match fit_job_to_room(job, shapes, &charges.memory, room) {
            Some(kept) => kept,
            None if force => {
                #[cfg(test)]
                budget.record_started_without_room();
                let estimate = cut_charge(&charges.memory, job, shapes, fewest);
                warn!(
                    inputs = fewest,
                    room, estimate, "merge started past the connection budget's room"
                );
                fewest
            }
            None => {
                // Kept so the job is not read again while it waits.
                sizing.front = Some(front);
                return None;
            }
        };
        if kept < job.inputs.len() && shapes.len() == job.inputs.len() {
            info!(
                inputs = job.inputs.len(),
                kept, room, "merge cut to the connection budget's room"
            );
            let rest = job_part(job, shapes, kept..shapes.len());
            *job = job_part(job, shapes, 0..kept);
            // The inputs left out merge as a job of their own later in the
            // pass, so one pass still compacts them; one alone waits.
            if rest.inputs.len() >= MIN_MERGE_INPUTS {
                let follow_on = settings.follow_on(*plan_index);
                queued.insert(1, (follow_on, rest));
            }
        }
        Some(combined_widths(&shapes[..kept.min(shapes.len())]))
    }

    /// [`input_shapes`], with each input's decoded row read from its footer,
    /// as the merge sizes its batches by it ([`input_decoded_row`]); the
    /// manifest's guess at a row can be many times low, as on a dictionary
    /// column. `entries` are `job`'s inputs ([`job_entries`]). The footers
    /// are read through `reads`, each taking one of `permits`, the input
    /// opens the merges share. Unless `wait`, `None` while any read is under
    /// way: the job is sized at a later check, never from the lower guess.
    async fn footer_input_shapes(
        &self,
        job: &CompactionJob,
        entries: &[Arc<SuperfileEntry>],
        memory: &MergeMemory,
        permits: &Arc<Semaphore>,
        wait: bool,
        reads: &mut FooterReads,
    ) -> Option<Vec<InputShape>> {
        let manifest = self.inner().manifest.load_full();
        let rows = reads.rows(entries, &manifest, permits, wait).await?;
        Some(input_shapes(job, entries, memory, |i| rows[i]))
    }

    /// Start `job`'s merge on its own task, handing back the task's id.
    fn spawn_merge(
        &self,
        merging: &mut JoinSet<(usize, Result<PreparedJob, CompactionError>)>,
        plan_index: usize,
        job: &CompactionJob,
        settings: &MergeSettings,
        charges_to: Arc<ConnectionMemoryBudget>,
    ) -> TaskId {
        let table = self.clone();
        let pass = Span::current();
        let job = job.clone();
        let stale_seal_timeout = settings.stale_seal_timeout;
        let run = MergeRun {
            threads: Some(settings.merge_threads[plan_index]),
            charges_to,
        };
        let task = merging.spawn(async move {
            // Each merge is a trace of its own, linked back to the pass, so
            // a pass of many merges does not grow into one huge trace.
            let span = detail_span!("compaction_merge", plan_index = plan_index);
            span.follows_from(&pass);
            async move {
                let prepared = match table
                    .prepare_compaction_job_with(
                        job,
                        stale_seal_timeout,
                        Arc::new(CompactionMerge),
                        Some(run),
                    )
                    .await
                {
                    Ok(prepared) => prepared,
                    Err(e) => return (plan_index, Err(e)),
                };
                let uploaded = table.upload_prepared_output(prepared).await;
                (plan_index, uploaded)
            }
            .instrument(span)
            .await
        });
        task.id()
    }

    /// Put this job's merged bytes in storage, inside its own task.
    ///
    /// The commit used to do this, on the loop that admits merges and makes
    /// commits: a multi-gigabyte PUT there stops every other merge from
    /// starting and every finished one from committing, so their inputs stay
    /// sealed for the length of someone else's upload. The bytes still precede
    /// the pointer, which is what crash safety rests on, and a job that never
    /// commits leaves them for gc exactly as a dropped one already does.
    async fn upload_prepared_output(
        &self,
        mut prepared: PreparedJob,
    ) -> Result<PreparedJob, CompactionError> {
        if prepared.pending_storage_writes.is_empty() {
            return Ok(prepared);
        }
        let inner = self.inner();
        let Some(storage) = inner.manifest.load_full().options.storage.clone() else {
            return Err(CompactionError::NoStorage);
        };
        let opts = Arc::clone(&inner.options);
        let mut writes = mem::take(&mut prepared.pending_storage_writes);
        let mut replaces: Vec<(String, Bytes)> = Vec::new();
        let outcome = write_superfile_list(&storage, &opts, &mut writes, &mut replaces).await;
        // Whatever did not land goes back, so a commit retry re-PUTs exactly
        // the outstanding bytes as it did when the upload lived there.
        prepared.pending_storage_writes = writes;
        match outcome {
            Ok(()) => Ok(prepared),
            Err(e) => {
                let wal_store = WalStore::new(storage);
                unseal_batch(&wal_store, vec![prepared]).await;
                Err(commit_failure(e))
            }
        }
    }

    /// Clear the seals of finished merges that never committed, and drain
    /// the merges still running after a pass has given up, clearing theirs.
    /// Their staged outputs are orphans for gc, exactly as a job dropped from
    /// a batch leaves behind.
    async fn unseal_remaining(
        &self,
        ready: Vec<(usize, PreparedJob)>,
        mut merging: JoinSet<(usize, Result<PreparedJob, CompactionError>)>,
    ) {
        let Some(storage) = self.inner().manifest.load_full().options.storage.clone() else {
            return;
        };
        let wal_store = WalStore::new(storage);
        if !ready.is_empty() {
            unseal_batch(&wal_store, ready.into_iter().map(|(_, p)| p).collect()).await;
        }
        while let Some(joined) = merging.join_next().await {
            if let Ok((_, Ok(prepared))) = joined {
                unseal_batch(&wal_store, vec![prepared]).await;
            }
        }
    }
}

/// Share of the host's memory the runner keeps free: it stops admitting
/// merges once less than this is available.
///
/// The width comes from feedback rather than an estimate of what a merge
/// costs. A merge's footprint depends on term cardinality, posting density,
/// document length and which indexes a table carries — none of which is
/// visible in its input byte count, and all of which shows up in
/// `MemAvailable`. So the runner admits one merge, lets the allocation land,
/// looks at what the host has left, and admits another only if there is still
/// room. A corpus twice as expensive per byte gets fewer merges in flight,
/// with nothing to re-tune.
pub(crate) const MERGE_MEMORY_RESERVE_PERCENT: u64 = 40;

/// How long to let an admitted merge's allocation materialize before reading
/// memory again. Resident size lags admission, so deciding immediately would
/// widen against a reading that has not caught up yet. The admitted merges run
/// throughout this wait, which is what makes the next reading mean something.
/// Merges run for minutes; a short settle between admissions costs nothing
/// measurable.
const MERGE_ADMIT_SETTLE: Duration = Duration::from_millis(250);

/// What the merge of `job` is expected to hold once it is running, from
/// what the plan knows about it (see [`MergeMemory::footprint`]): its
/// inputs, its output, what it charges the connection budget as the
/// manifest sizes it, the columns it writes at once, and its inputs'
/// footers. The host reading, not this, is what finally
/// bounds the width: this only stands in for a merge's allocation between
/// its admission and the reading that shows it.
fn expected_merge_footprint(job: &CompactionJob, memory: &MergeMemory) -> u64 {
    memory.footprint(
        job.input_bytes,
        job.estimated_output_bytes,
        job.live_docs,
        job.input_rows.unwrap_or(job.live_docs),
        job.inputs.len(),
    )
}

/// How many of `jobs` the host's memory lets run at once, as the width the
/// pool is shared over: the merges the reserve leaves room for at the
/// largest job's expected footprint, within `concurrency` and the job count.
/// A host whose memory cannot be read is not throttled, so the configured
/// concurrency stands; the admission itself still runs against the host's
/// readings as merges land, this only sets how the threads are cut.
fn admittable_merges(
    concurrency: usize,
    jobs: &[CompactionJob],
    memory: &MergeMemory,
    host_memory: Option<(u64, u64)>,
) -> usize {
    let bound = concurrency.max(1).min(jobs.len().max(1));
    let Some((available, _)) = host_memory else {
        return bound;
    };
    let largest = jobs
        .iter()
        .map(|job| expected_merge_footprint(job, memory))
        .max()
        .unwrap_or(0)
        .max(1);
    let usable = available.saturating_mul(100 - MERGE_MEMORY_RESERVE_PERCENT) / 100;
    ((usable / largest) as usize).clamp(1, bound)
}

/// One input of a job as its budget estimate sees it.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct InputShape {
    /// Stored bytes.
    bytes: u64,
    /// Its share of the job's live rows.
    live_docs: u64,
    /// What a row decodes to and the full-text tokens it holds.
    widths: InputWidths,
}

/// What sizing jobs against the connection budget keeps across a pass.
#[derive(Debug, Default)]
struct BudgetSizing {
    /// The job last sized, so a job waiting for room is not looked up or
    /// read again at every admission check.
    front: Option<FrontJob>,
    /// The footers read to size the pass's jobs.
    reads: FooterReads,
}

/// The job at the head of the queue, as far as it has been sized.
#[derive(Debug)]
struct FrontJob {
    /// Its plan index.
    plan_index: usize,
    /// Its inputs' manifest entries ([`job_entries`]).
    entries: Vec<Arc<SuperfileEntry>>,
    /// Its inputs' shapes once their footers are read.
    shapes: Option<Vec<InputShape>>,
}

/// The footer reads a pass makes to size its jobs: each input's once, on
/// tasks of their own that go on between admission checks, so a check takes
/// up what has finished and never waits on storage. Dropping it stops the
/// reads under way.
#[derive(Debug, Default)]
struct FooterReads {
    /// The table schema the rows were sized against: an input's row counts
    /// the null bytes of the columns it lacks, so another schema sizes it
    /// again.
    schema: Option<Arc<Schema>>,
    /// Each input's decoded row, by superfile id; `None` where its footer
    /// could not be read, which leaves it the manifest's guess.
    rows: HashMap<Uuid, Option<u64>>,
    /// The reads under way.
    reading: JoinSet<(Uuid, Option<u64>)>,
    /// The input each read under way is of, by task.
    inputs: HashMap<TaskId, Uuid>,
}

impl FooterReads {
    /// `entries`' rows ([`input_decoded_row`]) once every one is read.
    /// Reads start for those not read, [`FOOTER_READS_AT_ONCE`] under way at
    /// most, each taking one of `permits`. Unless `wait`, `None` while any is
    /// under way, or while any could not be read: the manifest's guess can
    /// be many times low, so only a forced job is sized from it.
    async fn rows(
        &mut self,
        entries: &[Arc<SuperfileEntry>],
        manifest: &Arc<ManifestSnapshot>,
        permits: &Arc<Semaphore>,
        wait: bool,
    ) -> Option<Vec<Option<u64>>> {
        let schema = manifest.scalar_schema();
        if self.schema.as_ref() != Some(&schema) {
            *self = Self {
                schema: Some(Arc::clone(&schema)),
                ..Self::default()
            };
        }
        let unread: HashSet<Uuid> = entries
            .iter()
            .map(|entry| entry.superfile_id)
            .filter(|id| !self.rows.contains_key(id))
            .collect();
        // Counted down as reads finish, and each entry passed once to start
        // its read, so a wait over many inputs is not quadratic in them.
        let mut missing = unread.len();
        let mut to_start = entries
            .iter()
            .filter(|entry| unread.contains(&entry.superfile_id));
        loop {
            while let Some(read) = self.reading.try_join_next_with_id() {
                missing -= usize::from(self.record(read).is_some_and(|id| unread.contains(&id)));
            }
            while self.reading.len() < FOOTER_READS_AT_ONCE
                && let Some(entry) = to_start.next()
            {
                // One read an input: none for one read, or under way, since
                // `unread` was taken.
                let id = entry.superfile_id;
                if !self.rows.contains_key(&id) && !self.inputs.values().any(|r| *r == id) {
                    self.start(Arc::clone(entry), manifest, &schema, permits);
                }
            }
            if missing == 0 {
                let rows: Vec<Option<u64>> = entries
                    .iter()
                    .map(|entry| self.rows[&entry.superfile_id])
                    .collect();
                return (wait || rows.iter().all(Option::is_some)).then_some(rows);
            }
            if !wait {
                return None;
            }
            if let Some(read) = self.reading.join_next_with_id().await {
                missing -= usize::from(self.record(read).is_some_and(|id| unread.contains(&id)));
            }
        }
    }

    /// Read `entry`'s footer on a task of its own, sizing its row against
    /// the table schema `schema`.
    fn start(
        &mut self,
        entry: Arc<SuperfileEntry>,
        manifest: &Arc<ManifestSnapshot>,
        schema: &Arc<Schema>,
        permits: &Arc<Semaphore>,
    ) {
        let id = entry.superfile_id;
        let (manifest, schema, permits) = (
            Arc::clone(manifest),
            Arc::clone(schema),
            Arc::clone(permits),
        );
        let task = self.reading.spawn(async move {
            let options = &manifest.options;
            let (disk_cache, storage) = (options.disk_cache.as_ref(), options.storage.as_ref());
            let _permit = permits.acquire().await.expect("should not be closed");
            let row = input_decoded_row(
                disk_cache,
                storage,
                options.store.as_ref(),
                &options.reader_pool,
                &entry,
                &schema,
            );
            (id, row.await)
        });
        self.inputs.insert(task.id(), id);
    }

    /// Keep a finished read's row, handing back the input it is of. A read
    /// that panicked leaves its input the manifest's guess, as one that could
    /// not read its footer does.
    fn record(&mut self, read: Result<(TaskId, (Uuid, Option<u64>)), JoinError>) -> Option<Uuid> {
        let (task, row) = match read {
            Ok((task, (_, row))) => (task, row),
            Err(e) => (e.id(), None),
        };
        let id = self.inputs.remove(&task)?;
        self.rows.insert(id, row);
        Some(id)
    }
}

/// `entry`'s decoded row, from its footer: a reader already open on the whole
/// file if there is one (the disk cache's, or on a table with no storage the
/// store's, which holds every superfile's), else the footer alone, read (a GET
/// or two, or a local file's tail) and decoded once. A whole reader would also
/// set up the file's indexes, tens of MB on a wide file, uncharged. Parsing a
/// footer is compute, so it runs on `pool`: the reader pool, whose jobs are
/// short reads, not the one merges and repacks fill. `None` when none can be
/// read.
async fn input_decoded_row(
    disk_cache: Option<&Arc<DiskCacheStore>>,
    storage: Option<&Arc<dyn StorageProvider>>,
    store: &dyn SuperfileReaderCache,
    pool: &ThreadPool,
    entry: &Arc<SuperfileEntry>,
    schema: &Arc<Schema>,
) -> Option<u64> {
    let row = {
        let schema = Arc::clone(schema);
        move |metadata: &ParquetMetaData| {
            decoded_row_bytes(&value_bytes_per_row(metadata), &schema, None)
        }
    };
    let open = disk_cache
        .and_then(|cache| cache.resident_reader(&entry.uri))
        .or_else(|| match storage {
            None => store.reader(&entry.uri).ok(),
            Some(_) => None,
        });
    let resident = match open {
        Some(reader) => {
            let row = row.clone();
            run_on_pool(Some(pool), "compaction input footer", move || {
                row(&reader.parquet_metadata())
            })
            .await
            .ok()
        }
        None => None,
    };
    if resident.is_some() {
        return resident;
    }
    // An entry with no recorded size gives 0, which the source reads as unknown.
    let source = StorageRangeSource::with_known_size(
        Arc::clone(storage?),
        entry.storage_path(),
        stored_bytes(entry),
    );
    let footer = read_parquet_footer_lazy(&source, DEFAULT_TAIL_SPECULATIVE_BYTES)
        .await
        .ok()?;
    run_on_pool(Some(pool), "compaction input footer", move || {
        ParquetMetaDataReader::decode_metadata(&footer)
            .ok()
            .map(|metadata| row(&metadata))
    })
    .await
    .ok()
    .flatten()
}

/// Whether a refused admission is a reason to commit the finished merges
/// waiting: committing frees host memory and their temp files, which the
/// host and the disk budget answer for, but a finished merge charges the
/// connection budget nothing.
fn refusal_frees_by_committing(host_has_room: bool, disk_has_room: bool) -> bool {
    !(host_has_room && disk_has_room)
}

/// The manifest entries of `job`'s inputs, in its order; an input no longer
/// in the manifest is left out, and the merge reports it.
fn job_entries(manifest: &ManifestSnapshot, job: &CompactionJob) -> Vec<Arc<SuperfileEntry>> {
    find_entries(manifest, &job.inputs)
        .into_iter()
        .flatten()
        .collect()
}

/// Bytes `entry` holds as stored, 0 where its offsets are not recorded.
fn stored_bytes(entry: &SuperfileEntry) -> u64 {
    entry
        .subsection_offsets
        .as_ref()
        .map_or(0, |o| o.total_size)
}

/// `ids`' entries in `manifest`, in their order, `None` for an id it does not
/// list. One pass over the manifest, however many ids, so a table of many
/// files is not scanned once an id.
fn find_entries(manifest: &ManifestSnapshot, ids: &[Uuid]) -> Vec<Option<Arc<SuperfileEntry>>> {
    let mut found: HashMap<Uuid, Option<Arc<SuperfileEntry>>> =
        ids.iter().map(|id| (*id, None)).collect();
    for entry in manifest.get_all_superfiles() {
        if let Some(slot) = found.get_mut(&entry.superfile_id) {
            slot.get_or_insert_with(|| Arc::clone(entry));
        }
    }
    ids.iter().map(|id| found[id].clone()).collect()
}

/// `job`'s inputs, `entries` ([`job_entries`]), with each one's decoded row
/// the least any footer could tell: the table's null row.
fn least_input_shapes(
    job: &CompactionJob,
    entries: &[Arc<SuperfileEntry>],
    memory: &MergeMemory,
) -> Vec<InputShape> {
    input_shapes(job, entries, memory, |_| Some(memory.row_bytes))
}

/// `entries`, `job`'s inputs, as its estimate sees them: each its stored
/// bytes, its live rows, its decoded row (`decoded(i)`, else the table's
/// null row plus its stored bytes a row) and its full-text tokens. An
/// input's live rows are its own where the planner counted them, else its
/// share of the job's by its row count.
fn input_shapes(
    job: &CompactionJob,
    entries: &[Arc<SuperfileEntry>],
    memory: &MergeMemory,
    decoded: impl Fn(usize) -> Option<u64>,
) -> Vec<InputShape> {
    let rows: u64 = entries.iter().map(|e| e.n_docs).sum();
    // Aligned with `entries` only while every input is in the manifest.
    let own = job.input_live_docs.len() == entries.len() && entries.len() == job.inputs.len();
    entries
        .iter()
        .enumerate()
        .map(|(i, entry)| {
            let bytes = stored_bytes(entry);
            let live_docs = match own {
                true => job.input_live_docs[i],
                false => {
                    (u128::from(job.live_docs) * u128::from(entry.n_docs) / u128::from(rows.max(1)))
                        as u64
                }
            };
            let manifest_row = memory.manifest_row(bytes, entry.n_docs);
            InputShape {
                bytes,
                live_docs,
                widths: InputWidths {
                    decoded_row: Some(decoded(i).unwrap_or(manifest_row)),
                    fts_tokens: fts_tokens(entry),
                    fts_terms: fts_terms(entry),
                    input_rows: Some(entry.n_docs),
                },
            }
        })
        .collect()
}

/// The tokens `entry`'s full-text columns hold, from its summaries. `None`
/// where any column's is unknown.
fn fts_tokens(entry: &SuperfileEntry) -> Option<u64> {
    if entry.fts_summary.is_empty() {
        return None;
    }
    entry
        .fts_summary
        .values()
        .map(|summary| summary.length_stats.as_ref().map(|l| l.total_tokens))
        .sum()
}

/// The distinct terms `entry`'s full-text columns hold, from its
/// summaries ([`summaries_terms`]).
fn fts_terms(entry: &SuperfileEntry) -> Option<u64> {
    if entry.fts_summary.is_empty() {
        return None;
    }
    summaries_terms(entry.fts_summary.values())
}

/// The distinct terms full-text columns hold, from their `summaries`. A
/// column with no tokens holds none; `None` where a column with tokens
/// counts no terms, as a summary written without the count does.
fn summaries_terms<'a>(summaries: impl IntoIterator<Item = &'a FtsSummaryAgg>) -> Option<u64> {
    summaries
        .into_iter()
        .map(
            |summary| match (summary.n_terms_distinct, &summary.length_stats) {
                (0, Some(lengths)) if lengths.total_tokens == 0 => Some(0),
                (0, _) => None,
                (terms, _) => Some(terms),
            },
        )
        .sum()
}

/// What `shapes`, a merge's inputs, tell its estimate together: the widest
/// decoded row, as the merge sizes each input's batches by its own, and
/// their tokens, terms and rows, unknown where any input's is. An input's
/// tokens stand in for its terms where only those are unknown, so one such
/// input counts its own tokens, not every input's.
fn combined_widths(shapes: &[InputShape]) -> InputWidths {
    let decoded_row = shapes
        .iter()
        .map(|s| s.widths.decoded_row)
        .collect::<Option<Vec<u64>>>()
        .and_then(|rows| rows.into_iter().max());
    InputWidths {
        decoded_row,
        fts_tokens: shapes.iter().map(|s| s.widths.fts_tokens).sum(),
        fts_terms: shapes
            .iter()
            .map(|s| s.widths.fts_terms.or(s.widths.fts_tokens))
            .sum(),
        input_rows: shapes.iter().map(|s| s.widths.input_rows).sum(),
    }
}

/// `job` with only its inputs `range` of `shapes`: their stored bytes, their
/// live rows, and its output in proportion to those rows.
fn job_part(job: &CompactionJob, shapes: &[InputShape], range: Range<usize>) -> CompactionJob {
    let part = &shapes[range.clone()];
    let live_docs: u64 = part.iter().map(|s| s.live_docs).sum();
    CompactionJob {
        partition_key: job.partition_key.clone(),
        inputs: job.inputs[range].to_vec(),
        estimated_output_bytes: (u128::from(job.estimated_output_bytes) * u128::from(live_docs)
            / u128::from(job.live_docs.max(1))) as u64,
        input_bytes: part.iter().map(|s| s.bytes).sum(),
        live_docs,
        input_live_docs: part.iter().map(|s| s.live_docs).collect(),
        input_rows: part.iter().map(|s| s.widths.input_rows).sum(),
        merge_input_mb: job.merge_input_mb,
    }
}

/// How many of `job`'s first inputs, `shapes`, its merge fits `room` with:
/// all of them, or a count that fits down to [`MIN_MERGE_INPUTS`]. `None`
/// when not even those fit.
fn fit_job_to_room(
    job: &CompactionJob,
    shapes: &[InputShape],
    memory: &MergeMemory,
    room: u64,
) -> Option<usize> {
    if shapes.len() != job.inputs.len() {
        // An input left the manifest; the merge reports it, so start it.
        return Some(job.inputs.len());
    }
    let fits = |kept| cut_charge(memory, job, shapes, kept) <= room;
    let (mut most, mut past) = (fewest_inputs(shapes), shapes.len() + 1);
    if !fits(most) {
        return None;
    }
    // The charge grows with the inputs kept, so a bisection finds the most
    // that fit. Where a narrower input makes it dip, the count it finds still
    // fits, though a larger one might too.
    while past - most > 1 {
        let mid = most + (past - most) / 2;
        match fits(mid) {
            true => most = mid,
            false => past = mid,
        }
    }
    Some(most)
}

/// The fewest of `shapes`, a job's inputs, a merge is cut to.
fn fewest_inputs(shapes: &[InputShape]) -> usize {
    MIN_MERGE_INPUTS.min(shapes.len())
}

/// What `job` cut to its first `kept` inputs, `shapes`, is expected to
/// charge ([`MergeMemory::charge`]).
fn cut_charge(
    memory: &MergeMemory,
    job: &CompactionJob,
    shapes: &[InputShape],
    kept: usize,
) -> u64 {
    let part = &shapes[..kept];
    memory.charge(
        part.iter().map(|s| s.live_docs).sum(),
        kept,
        part.iter().map(|s| s.bytes).sum(),
        job.merge_input_mb,
        combined_widths(part),
    )
}

/// How a merge runs and what it charges.
pub(crate) struct MergeRun {
    /// Threads of the merge's own pool, or `None` to run on the maintenance pool, as a merge
    /// with none beside it does.
    threads: Option<usize>,
    /// The merge's own budget ([`MergeChargeGroup::budget`]), which charges
    /// the connection budget too.
    charges_to: Arc<ConnectionMemoryBudget>,
}

/// The per-pass settings every merge of a pass runs under.
#[derive(Clone)]
struct MergeSettings {
    stale_seal_timeout: Duration,
    /// Threads in each merge's own pool, by plan index.
    merge_threads: Vec<usize>,
}

impl MergeSettings {
    /// A plan index for a job split off `parent`'s, merging on as many
    /// threads. Indexes are never reused, as merges are charged by them.
    fn follow_on(&mut self, parent: usize) -> usize {
        self.merge_threads.push(self.merge_threads[parent]);
        self.merge_threads.len() - 1
    }
}

/// What one admitted merge is charged: its expected footprint while it
/// runs, its output alone once it has finished and waits for its commit.
struct Charge {
    held: u64,
    /// What the merge charges the connection budget, and is expected to
    /// ([`MergeMemory::admission_charge`]), while it runs.
    group: Option<MergeChargeGroup>,
    output: u64,
    /// Bytes of temp files the merge holds on the table's disk budget: what
    /// it writes while it runs, its output alone once it has finished.
    temp_files: u64,
}

/// What the merges of a pass are charged against the host while their
/// allocations have yet to show in its reading.
///
/// A merge is charged its expected footprint from admission; its output
/// alone once it has run, since its inputs are closed and only the staged
/// output waits for the commit; and nothing once its batch has committed or
/// it has failed. The charges are judged against the host reading taken
/// before any of the pass's merges was resident.
struct MergeCharges {
    /// What the table's merges hold, by which each is charged.
    memory: MergeMemory,
    /// By plan index, from admission until the batch commits or the merge
    /// fails.
    by_index: HashMap<usize, Charge>,
    /// Plan index by merge task, so a task that panics, which hands back no
    /// index, still releases its charge.
    by_task: HashMap<TaskId, usize>,
    /// Plan indices of the batch being committed, released when it returns.
    committing: Vec<usize>,
    /// The host's free memory before any of the pass's merges was resident.
    baseline: Option<u64>,
}

impl MergeCharges {
    fn new(memory: MergeMemory) -> Self {
        Self {
            memory,
            by_index: HashMap::new(),
            by_task: HashMap::new(),
            committing: Vec::new(),
            baseline: None,
        }
    }

    /// Take `reading` as the baseline; nothing of the pass is resident.
    fn rebase(&mut self, reading: Option<(u64, u64)>) {
        self.baseline = reading.map(|(available, _)| available);
    }

    /// Charge the merge of `job`, run by `task`, its expected footprint;
    /// `group` counts what it charges the connection budget.
    fn admit(
        &mut self,
        task: TaskId,
        plan_index: usize,
        job: &CompactionJob,
        group: Option<MergeChargeGroup>,
    ) {
        let charge = Charge {
            held: expected_merge_footprint(job, &self.memory),
            group,
            output: job.estimated_output_bytes,
            temp_files: merge_temp_file_bytes(job),
        };
        self.by_index.insert(plan_index, charge);
        self.by_task.insert(task, plan_index);
    }

    /// Settle a merge task's charge as it joins. A merge that ran holds
    /// its output from here; one that failed, or a task that panicked,
    /// holds nothing any more, so its charge goes with it. A panicked task
    /// hands back no plan index; its task id finds it. Hands the outcome on
    /// without the task id.
    fn settle(
        &mut self,
        joined: Result<(TaskId, (usize, Result<PreparedJob, CompactionError>)), JoinError>,
    ) -> Result<(usize, Result<PreparedJob, CompactionError>), JoinError> {
        match joined {
            Ok((task, (plan_index, outcome))) => {
                self.by_task.remove(&task);
                match &outcome {
                    Ok(_) => {
                        if let Some(charge) = self.by_index.get_mut(&plan_index) {
                            charge.held = charge.output;
                            charge.group = None;
                            charge.temp_files = charge.output;
                        }
                    }
                    Err(_) => {
                        self.by_index.remove(&plan_index);
                    }
                }
                Ok((plan_index, outcome))
            }
            Err(e) => {
                if let Some(plan_index) = self.by_task.remove(&e.id()) {
                    self.by_index.remove(&plan_index);
                }
                Err(e)
            }
        }
    }

    /// The batch of `plan_indices` is committing; their charges clear when
    /// it returns.
    fn batch_started(&mut self, plan_indices: impl Iterator<Item = usize>) {
        self.committing = plan_indices.collect();
    }

    /// The batch returned, committed or dropped: its outputs are no longer
    /// held.
    fn batch_done(&mut self) {
        for plan_index in self.committing.drain(..) {
            self.by_index.remove(&plan_index);
        }
    }

    /// Bytes charged across the merges in flight.
    fn total(&self) -> u64 {
        self.by_index.values().map(|c| c.held).sum()
    }

    /// Whether the host, reading `reading`, has room for one more merge
    /// beside what is charged.
    fn room(&self, reading: Option<(u64, u64)>) -> bool {
        room_with_charges(reading, self.baseline, self.total())
    }

    /// Whether `job`'s temp files fit `share`, the most the table's disk
    /// budget lets its temp files take, beside those of the merges in
    /// flight. A merge that does not fit waits for one of them to commit
    /// and give its room back, where starting it would only have it find no
    /// room and drop out of the pass.
    fn temp_files_fit(&self, job: &CompactionJob, share: u64) -> bool {
        let in_flight: u64 = self.by_index.values().map(|c| c.temp_files).sum();
        in_flight.saturating_add(merge_temp_file_bytes(job)) <= share
    }
}

/// Bytes of temp files `job`'s merge writes: its build files and its
/// output.
fn merge_temp_file_bytes(job: &CompactionJob) -> u64 {
    job.estimated_output_bytes
        .saturating_mul(MERGE_TEMP_FILES_PER_OUTPUT_BYTE)
}

/// Whether the host has room for one more merge, with the merges already
/// admitted charged for what they have yet to allocate.
///
/// `MemAvailable` lags admission by however long a merge takes to open
/// its inputs and stage its output, seconds to minutes against object
/// storage, so a reading taken between admissions says nothing about the
/// merges that were just started. The charged bytes are what those merges
/// are expected to take; `baseline` is the reading before any of them
/// ran. The modeled headroom is the baseline less the charges, which
/// assumes every charge will land; the reading is what has landed. The
/// smaller of the two is what the host can still be assumed to have: the
/// model governs while allocations are in flight, the reading once they
/// have shown up or if they grew past the charge.
fn room_with_charges(reading: Option<(u64, u64)>, baseline: Option<u64>, charged: u64) -> bool {
    let Some((available, total)) = reading else {
        return has_room_for_another_merge(None, None);
    };
    let modeled = baseline.unwrap_or(available).saturating_sub(charged);
    has_room_for_another_merge(Some(available.min(modeled)), Some(total))
}

/// Log a merge being admitted, with how many admission checks the host
/// refused before it and what the merges in flight are charged.
fn log_merge_admitted(in_flight: usize, queued: usize, held_back: u64, charged: u64) {
    debug!(
        in_flight,
        queued,
        held_back,
        charged_mb = charged / MIB,
        mem_available_mb = available_memory_bytes().map(|b| b / MIB),
        "compaction merge admitted"
    );
}

/// Whether a host reporting `available` of `total` bytes has room for one more
/// concurrent merge.
///
/// `true` where memory cannot be read at all: there is nothing to throttle
/// against, and a derived width has already resolved to 1 on such a host, so
/// the only way to be here is an explicit width the operator asked for. A
/// `total` of zero is a nonsense reading rather than an absent one, and is the
/// one case that denies.
fn has_room_for_another_merge(available: Option<u64>, total: Option<u64>) -> bool {
    let (Some(available), Some(total)) = (available, total) else {
        return true;
    };
    total > 0 && available.saturating_mul(100) / total >= MERGE_MEMORY_RESERVE_PERCENT
}

/// Whether the corpus grew enough since the last full recalibration to run
/// another one. No new rows never triggers it. `last_recal_rows == 0` (fresh
/// table or older manifest) counts as grown, so the first optimize
/// recalibrates once. `fraction == 0.0` triggers on any growth.
fn corpus_grew_enough(cur_rows: u64, last_recal_rows: u64, fraction: f64) -> bool {
    let since = cur_rows.saturating_sub(last_recal_rows);
    since > 0 && since as f64 >= fraction * last_recal_rows.max(1) as f64
}

/// How much of the staleness window a commit keeps in hand. A seal younger
/// than the window minus this cannot have been stolen yet, and has this much
/// left to cover the manifest writes and the pointer PUT, so re-stamping it
/// would be a round trip that only confirms what the clock already proves. It also absorbs modest clock skew
/// between this process and whichever one might steal a seal, since the two
/// judge staleness against their own clocks.
const SEAL_RESTAMP_MARGIN: Duration = Duration::from_secs(30);

/// Whether a seal placed at `sealed_at` could have been taken over by now.
///
/// Measured against the threshold a WRITER steals at, read from the one place
/// that answers that question: a compactor judging it by anything else leaves
/// a window where a delete may take a seal over that this skips re-stamping as
/// too young, which is a lost deletion. Not this pass's own
/// `stale_seal_timeout`, which decides when a compactor takes over another
/// compactor's seal.
fn seal_may_have_been_stolen(
    sealed_at: DateTime<Utc>,
    now: DateTime<Utc>,
    writer_steals_after: Duration,
) -> bool {
    let steal_after = writer_steals_after.saturating_sub(SEAL_RESTAMP_MARGIN);
    match (now - sealed_at).to_std() {
        Ok(age) => age >= steal_after,
        // A seal stamped in the future is a clock that moved; re-stamp rather
        // than trust the arithmetic.
        Err(_) => true,
    }
}

/// Whether another merge may start right now.
///
/// The first is unconditional, whatever the host says: a table whose single
/// job does not fit still has to compact, and stalling it would strand exactly
/// the tables that most need compacting. Past that the width knob caps how
/// many run at once, the host has to report headroom, and a pass never starts
/// work it did not plan. A width of zero still admits one, so a misconfigured
/// knob cannot stall compaction outright.
fn admits_another_merge(
    in_flight: usize,
    concurrency: usize,
    queued: usize,
    host_has_room: bool,
) -> bool {
    if queued == 0 {
        return false;
    }
    if in_flight == 0 {
        return true;
    }
    in_flight < concurrency.max(1) && host_has_room
}

/// A failed commit as the pass should see it. A race lost on every attempt
/// and a storage error the provider already retried are this batch's alone,
/// so they drop the batch. Anything else, such as refused credentials or a
/// dropped table, would fail every batch after it and ends the pass.
fn commit_failure(e: CommitError) -> CompactionError {
    if e.is_conflict()
        || matches!(
            e,
            CommitError::Storage(StorageError::TransientExhausted { .. })
        )
    {
        CompactionError::BatchDropped(e.to_string())
    } else {
        CompactionError::Commit(e.to_string())
    }
}

/// A failed sidecar re-stamp as a commit error. A storage error keeps its
/// kind, so [`commit_failure`] can tell one the provider already retried from
/// refused credentials.
fn sidecar_commit_error(e: TombstonesAdminError) -> CommitError {
    match e {
        TombstonesAdminError::WalStore(WalStoreError::Storage { source, .. }) => {
            CommitError::Storage(source)
        }
        other => CommitError::Encode(other.to_string()),
    }
}

/// Sort one finished merge into the batch being assembled, or record why it
/// produced nothing. A failed prepare has already cleared its own seals.
///
/// Returns whether the merge failed in a way that counts toward
/// [`MAX_FAILURES_IN_A_ROW`]. A job whose inputs another compactor took is a
/// race rather than a sick table, so it does not count: the rest of the plan
/// is independent of it and still runs, which is what keeps a contended table
/// compacting at all. A job dropped at upload is recorded like a dropped
/// batch, so it does not fail the pass on its own.
#[must_use]
fn collect_merge(
    joined: Result<(usize, Result<PreparedJob, CompactionError>), JoinError>,
    ready: &mut Vec<(usize, PreparedJob)>,
    first_error: &mut Option<CompactionError>,
    dropped: &mut DroppedJobs,
) -> bool {
    let failure = match joined {
        Ok((plan_index, Ok(prepared))) => {
            ready.push((plan_index, prepared));
            return false;
        }
        Ok((_, Err(e @ CompactionError::BatchDropped(_)))) => {
            dropped.record(1, e);
            return true;
        }
        // Another compactor holds an input this job planned around, which
        // the plan could not have seen: the seal landed after it. The job
        // is dropped, its inputs stay with their holder, and the pass goes
        // on with the rest, which is independent of it. Neither a failure
        // streak nor the pass's result: the table is not sick, and the
        // holder's pass is doing this job's work.
        Ok((_, Err(e @ CompactionError::SidecarConflict { .. }))) => {
            dropped.record_skipped(&e, "left its input to another compactor");
            return false;
        }
        // The table's disk budget or the scratch disk had no room for this
        // merge's temp files.
        // The job is dropped for this pass with nothing written and no seal
        // left behind, and a later pass plans it again. Neither a failure
        // streak nor the pass's result: the table is not sick, and the rest
        // of the plan may still fit.
        Ok((_, Err(e @ CompactionError::ScratchFull(_)))) => {
            dropped.record_skipped(&e, "had no room for its temp files");
            return false;
        }
        // An update has retired rows of an input and not yet published
        // their replacements. The job is dropped for this pass with its
        // seals cleared; by the next pass the update has published.
        Ok((_, Err(e @ CompactionError::UnpublishedUpdate { .. }))) => {
            dropped.record_skipped(&e, "left its input to an unpublished update");
            return false;
        }
        Ok((_, Err(e))) => e,
        Err(e) => CompactionError::Build(format!("merge task failed: {e}")),
    };
    let counts = !matches!(failure, CompactionError::SuperfileNotFound(_));
    first_error.get_or_insert(failure);
    counts
}

/// What one batch commit in a pass hands back: how many jobs it carried,
/// how the commit went, and the refresh after it.
type CommitOutcome = (usize, Result<(), CompactionError>, Result<(), String>);

/// Jobs a pass dropped without committing, and the last reason why.
#[derive(Default)]
struct DroppedJobs {
    jobs: usize,
    last: Option<CompactionError>,
}

impl DroppedJobs {
    fn record(&mut self, jobs: usize, e: CompactionError) {
        warn!(jobs, error = %e, "compaction jobs dropped, the pass goes on");
        self.jobs += jobs;
        self.last = Some(e);
    }

    /// A job skipped for this pass for `reason`, with nothing wrong with
    /// the table (its input is another compactor's, or its temp files have
    /// no room): counted with the dropped jobs, but not a reason for the
    /// pass to fail, so it never becomes `last`, which a pass that stopped
    /// admitting surfaces.
    fn record_skipped(&mut self, e: &CompactionError, reason: &str) {
        warn!(error = %e, "compaction job skipped for this pass: it {reason}");
        self.jobs += 1;
    }
}

/// One merge that has run and is waiting for its manifest commit.
pub(crate) struct PreparedJob {
    /// Inputs this job claimed, in plan order.
    input_ids: Vec<Uuid>,
    /// Owns the seals on those inputs; the commit re-stamps them under it.
    compaction_id: Uuid,
    /// When those seals were placed, which decides whether the commit has to
    /// re-stamp them at all.
    sealed_at: DateTime<Utc>,
    /// A one-in-one-out build writes its output's sidecar before the commit,
    /// which then has to name it. `None` for an ordinary merge, whose output
    /// has no tombstones to carry.
    carried_sidecar: Option<Uuid>,
    /// Seals placed on those inputs, cleared if the job never commits.
    sealed: Vec<SealedInput>,
    /// The merged superfile's entry. Empty on a pure reclaim, where every
    /// input was fully dead and the commit removes them with no replacement.
    new_entries: Vec<Arc<SuperfileEntry>>,
    /// Superfile bytes still owed to object storage, drained as they land.
    pending_storage_writes: Vec<(String, Bytes)>,
    bytes_for_store: Option<(SuperfileUri, Bytes)>,
    bytes_for_cache: Option<(SuperfileUri, Bytes)>,
    merged_superfile_id: Uuid,
    term_contributions: Vec<TermContribution>,
    /// What the output's temp file is charged on the table's disk budget.
    /// The commit hands it to the cache warm, which gives it back as the
    /// cache takes the output over. An output the cache does not take keeps
    /// it until the job is dropped: the last field, so it goes after the
    /// bytes that hold the temp file.
    scratch: Option<ScratchCharge>,
}

/// Grow `charge` by the `bytes` of temp files a merge is about to write,
/// evicting cache files to make room. Without room right now the merge
/// fails with [`BuildError::ScratchFull`]. When the budget could not hold
/// the merge's temp files even with no others charged, waiting cannot help:
/// the merge goes on uncharged with a warning, so a table whose budget is
/// smaller than a merge still compacts.
async fn charge_merge_temp_files(charge: &mut ScratchCharge, bytes: u64) -> Result<(), BuildError> {
    match charge.try_grow(bytes).await {
        ScratchRoom::Charged => Ok(()),
        ScratchRoom::NoRoom(error) => Err(BuildError::ScratchFull(format!(
            "the table's disk budget has no room for the {bytes} bytes of temp files this \
             merge needs: {error}"
        ))),
        ScratchRoom::NeverFits(error) => {
            warn!(
                needed_bytes = bytes,
                %error,
                "compact: the table's disk budget is too small for this merge's temp files; \
                 they are not counted against it and only the disk's free space limits them"
            );
            Ok(())
        }
    }
}

/// Wait up to `wait` for the table's disk budget to have room for `bytes`
/// more of temp files, looking every [`MERGE_TEMP_ROOM_POLL`]. Whether it
/// has.
async fn temp_file_room_within(charge: &ScratchCharge, bytes: u64, wait: Duration) -> bool {
    let deadline = time::Instant::now() + wait;
    while charge.room() < bytes {
        if time::Instant::now() >= deadline {
            return false;
        }
        time::sleep(MERGE_TEMP_ROOM_POLL).await;
    }
    true
}

/// Skip a merge about to write `bytes` of temp files when the scratch disk,
/// read as `(free, total)` bytes, has less than that free. The reserve a
/// drain leaves does not apply: a merge replaces many files with one, so on
/// a nearly full disk it is what frees room, and one that needs nothing
/// always runs. A disk that cannot be read holds any merge.
fn check_scratch_disk_holds(space: Option<(u64, u64)>, bytes: u64) -> Result<(), BuildError> {
    match space {
        Some((free, total)) if bytes > free => Err(BuildError::ScratchFull(format!(
            "the scratch disk has {free} of {total} bytes free and this merge's temp files \
             need {bytes}"
        ))),
        _ => Ok(()),
    }
}

/// Re-stamps a batch's seals once the uploads are behind it.
///
/// The early re-stamp before the uploads is a cheap way to drop a job whose sidecar has already
/// moved, so a multi-gigabyte upload is not spent on work that cannot commit. It is not what makes
/// the commit safe: the uploads take minutes at scale, and a seal can expire inside them. This
/// runs after them, leaving a freshly stamped seal to outlive the manifest parts and list and the
/// pointer PUT — small writes, where the uploads were minutes.
///
/// A lost CAS here fails the whole attempt rather than dropping one job: the outputs are already
/// uploaded and the manifest is already built against this batch, so there is nothing left to drop
/// a job from. The retry re-resolves, and its early re-stamp drops the job then.
struct SealFence<'a> {
    wal_store: &'a WalStore,
    batch: &'a mut Vec<PreparedJob>,
}

/// Fault injection for the fence: the next check fails as though a writer took a seal over during
/// the upload. The real interleaving needs a delete to land between the early re-stamp and the
/// pointer PUT, which is microseconds apart in a test and minutes apart only on a real upload.
#[cfg(test)]
pub(crate) static FENCE_FAILS_ONCE: AtomicBool = AtomicBool::new(false);

impl CommitFence for SealFence<'_> {
    fn check(&mut self) -> BoxFuture<'_, Result<(), CommitError>> {
        Box::pin(async move {
            #[cfg(test)]
            if FENCE_FAILS_ONCE.swap(false, Ordering::SeqCst) {
                let superfile_id = self
                    .batch
                    .first()
                    .and_then(|p| p.sealed.first())
                    .map(|s| s.superfile_id)
                    .unwrap_or_default();
                return Err(CommitError::InputsChanged { superfile_id });
            }
            let stale = restamp_seals(self.wal_store, self.batch, Utc::now())
                .await
                .map_err(sidecar_commit_error)?;
            let Some(&(_, superfile_id)) = stale.first() else {
                return Ok(());
            };
            Err(CommitError::InputsChanged { superfile_id })
        })
    }
}

/// Run `writes` up to [`MAX_CONCURRENT_SEAL_WRITES`] at a time. After the first
/// failure `stop` is set and writes not yet started are skipped (`None`). Ones
/// in flight still finish, since a cancelled write may have landed with a
/// result we'd never learn, so every write that landed is reported. A write
/// that retries can read `stop` to give up early.
async fn write_until_failure<K, T, E, F>(
    writes: Vec<(K, F)>,
    stop: &AtomicBool,
) -> Vec<(K, Option<Result<T, E>>)>
where
    F: Future<Output = Result<T, E>>,
{
    stream::iter(writes.into_iter().map(|(key, write)| async move {
        if stop.load(Ordering::Relaxed) {
            return (key, None);
        }
        let result = write.await;
        if result.is_err() {
            stop.store(true, Ordering::Relaxed);
        }
        (key, Some(result))
    }))
    .buffer_unordered(MAX_CONCURRENT_SEAL_WRITES)
    .collect()
    .await
}

/// Re-stamp every seal the batch still needs stamped, conditioned on the etag
/// `seal` returned, and report which jobs are no longer ours.
///
/// A seal expires after the staleness threshold, and a long merge outlives it:
/// a writer then treats the seal as abandoned and lands a tombstone, changing
/// the etag. Committing that input away would drop the bit, since the merged
/// superfile was built from the bitmap the merge read. So a job whose re-stamp
/// loses the CAS is named in the result and must leave the batch, to be merged
/// again next pass with the tombstone in view. A won re-stamp also moves
/// `sealed_at` forward, giving the seal a full window to outlive the manifest
/// writes and the pointer PUT that follow.
///
/// Seals too young to have been stolen are skipped: the round trip could only
/// confirm what the clock already proves, and this runs on the critical path
/// of every commit, serial single-job ones included.
///
/// Every due job's re-stamps run in one call, so a batch of small jobs still
/// has many writes in flight. A lost write stops only the rest of its own
/// job, which is dropped anyway; other jobs are still re-stamped in full. A
/// storage error stops every write not yet sent, since it fails the call.
///
/// `Err` means storage failed rather than a writer winning, which proves
/// nothing about who holds the sidecar. It wins over a lost write in the same
/// call: both are safe, and `Err` sends the whole batch back to be unsealed.
/// Any etags already re-stamped are written back through `batch` either way,
/// so that unseal still clears them.
///
/// Each dropped job comes back as its index and the input that lost. The
/// indices come back ascending and at most one per job, which is what lets
/// the caller remove them back-to-front. A dropped job keeps its old
/// `sealed_at`, so a retry that still holds it re-stamps it again.
#[cfg_attr(
    feature = "detailed-tracing",
    tracing::instrument(
        name = "restamp_seals",
        skip_all,
        fields(
            batch_size = batch.len(),
        )
    )
)]
async fn restamp_seals(
    wal_store: &WalStore,
    batch: &mut [PreparedJob],
    now: DateTime<Utc>,
) -> Result<Vec<(usize, Uuid)>, TombstonesAdminError> {
    let mut due = vec![false; batch.len()];
    // Set when a job loses a write, to skip the rest of that job only.
    let job_lost: Vec<AtomicBool> = batch.iter().map(|_| AtomicBool::new(false)).collect();
    // Keyed by (job, input) so each result finds its way back.
    let mut reseals = Vec::new();
    for (i, prepared) in batch.iter().enumerate() {
        if !seal_may_have_been_stolen(
            prepared.sealed_at,
            now,
            tombstones_admin::writer_steal_timeout(),
        ) {
            continue;
        }
        due[i] = true;
        let compaction_id = prepared.compaction_id;
        let job_lost = &job_lost[i];
        for (k, input) in prepared.sealed.iter().enumerate() {
            let wal_store = wal_store.clone();
            let superfile_id = input.superfile_id;
            let bitmap = input.bitmap.clone();
            let etag = input.etag.clone();
            // A lost write is an `Ok` outcome here, so it never stops other
            // jobs; only a storage error reaches the shared stop as `Err`.
            let reseal = async move {
                if job_lost.load(Ordering::Relaxed) {
                    return Ok(Reseal::Skipped);
                }
                match tombstones_admin::refresh_seal(
                    &wal_store,
                    superfile_id,
                    compaction_id,
                    bitmap,
                    now,
                    &etag,
                )
                .await
                {
                    Ok(etag) => Ok(Reseal::Stamped(etag)),
                    Err(TombstonesAdminError::CasLost { .. }) => {
                        job_lost.store(true, Ordering::Relaxed);
                        Ok(Reseal::Lost)
                    }
                    Err(e) => Err(e),
                }
            };
            reseals.push(((i, k), reseal));
        }
    }
    let results = write_until_failure(reseals, &AtomicBool::new(false)).await;

    let mut lost: Vec<Option<Uuid>> = vec![None; batch.len()];
    let mut failed = None;
    for ((i, k), result) in results {
        match result {
            // Not sent: either a storage error stopped everything (returned
            // below) or the job already lost a write. Its etag is unchanged.
            None | Some(Ok(Reseal::Skipped)) => {}
            Some(Ok(Reseal::Stamped(etag))) => batch[i].sealed[k].etag = etag,
            Some(Ok(Reseal::Lost)) => {
                lost[i].get_or_insert(batch[i].sealed[k].superfile_id);
            }
            Some(Err(e)) => {
                failed.get_or_insert(e);
            }
        }
    }
    if let Some(e) = failed {
        return Err(e);
    }

    let mut stale = Vec::new();
    for (i, prepared) in batch.iter_mut().enumerate() {
        if !due[i] {
            continue;
        }
        // The same condition the one-in-one-out carry raises as
        // `SidecarChangedUnderSeal`, and the same answer: this job does not
        // commit. A many-in-one merge cannot carry the bit to its output, so
        // the inputs are merged again next pass with the tombstone in view.
        if let Some(superfile_id) = lost[i] {
            warn!(
                error = %CompactionError::SidecarChangedUnderSeal { superfile_id },
                "compact: dropping the job"
            );
            stale.push((i, superfile_id));
            continue;
        }
        // The seals are young again, so a later commit attempt skips them
        // rather than re-stamping what it refreshed seconds ago. Only a
        // storage error skips across jobs, and that returned above, so every
        // job still here was re-stamped in full.
        prepared.sealed_at = now;
    }
    Ok(stale)
}

/// What one re-stamp did, short of a storage error.
enum Reseal {
    /// Won: the seal's new etag.
    Stamped(Etag),
    /// Lost the CAS: a writer changed the sidecar under the seal.
    Lost,
    /// Not sent: another input of the same job already lost.
    Skipped,
}

/// Hand the writes a failed attempt did not land back to the jobs that owe
/// them, so the next attempt re-PUTs exactly the outstanding bytes. Keyed by
/// storage path, which is unique per superfile.
fn redistribute_pending_writes(batch: &mut [PreparedJob], outstanding: Vec<(String, Bytes)>) {
    for (path, bytes) in outstanding {
        // A job dropped from the batch this attempt owns none of these; its
        // bytes are an orphan for gc, not something to retry.
        if let Some(owner) = batch
            .iter_mut()
            .find(|p| p.new_entries.iter().any(|e| e.storage_path() == path))
        {
            owner.pending_storage_writes.push((path, bytes));
        }
    }
}

/// Clear every seal a batch placed. Called when the batch will not commit.
async fn unseal_batch(wal_store: &WalStore, batch: Vec<PreparedJob>) {
    let sealed: Vec<SealedInput> = batch.into_iter().flat_map(|p| p.sealed).collect();
    unseal_all(wal_store, sealed).await;
}

/// Write the input's tombstone bitmap onto the superfile that replaces it.
///
/// Sound only because a carried row set leaves local doc ids where they
/// were, which the doc-count check below verifies rather than assumes.
/// Restricted to one input and one output: several would need each bitmap
/// shifted by the rows ahead of it, and every carrying job is a
/// one-in-one-out migration.
async fn carry_tombstones_to_output(
    merge: &dyn SuperfileMerge,
    wal_store: &WalStore,
    inputs: &[Arc<SuperfileEntry>],
    new_entries: &[Arc<SuperfileEntry>],
    sealed: &[SealedInput],
) -> Result<Option<Uuid>, CompactionError> {
    // No output means no rows survived, which needs no sidecar.
    if !merge.preserves_tombstones() || new_entries.is_empty() {
        return Ok(None);
    }
    let ([input], [output]) = (inputs, new_entries) else {
        return Err(CompactionError::Build(format!(
            "a tombstone-preserving build must be one-in-one-out, got {} input(s) \
             and {} output(s)",
            inputs.len(),
            new_entries.len()
        )));
    };

    // The bitmap this job holds was read when it sealed the input. The
    // mutation path takes a seal over once it is older than its own
    // timeout, clears it and writes its bit — so on a job that outlived
    // that, the sealed bitmap is missing rows the input now has. The etag
    // is what says so, and it is checked before the empty-bitmap exit
    // below: sealing an empty sidecar and taking over are what a job that
    // silently drops the first delete against its input looks like.
    let held = sealed.iter().find(|s| s.superfile_id == input.superfile_id);
    let current_etag = wal_store
        .get_tombstones(input.superfile_id)
        .await
        .map_err(|e| {
            CompactionError::Build(format!(
                "re-reading the sidecar of {}: {e}",
                input.superfile_id
            ))
        })?
        .map(|(_, etag)| etag);
    if current_etag.as_ref() != held.map(|s| &s.etag) {
        return Err(CompactionError::SidecarChangedUnderSeal {
            superfile_id: input.superfile_id,
        });
    }

    // An absent sidecar *is* the empty state, so writing one would leave an
    // object for GC to collect and every reader to fetch for nothing.
    let Some(bitmap) = held.map(|s| &s.bitmap).filter(|b| !b.is_empty()) else {
        return Ok(None);
    };

    if output.n_docs != input.n_docs {
        return Err(CompactionError::Build(format!(
            "a tombstone-preserving build changed the document count of {} \
             ({} in, {} out), so its local doc ids moved and its tombstones \
             no longer describe it",
            input.superfile_id, input.n_docs, output.n_docs
        )));
    }

    let sidecar = TombstonesSidecar {
        // The output is live and may be tombstoned into; the input's seal
        // would lock it against the mutation path from birth.
        seal: None,
        bitmap: bitmap.clone(),
    };
    wal_store
        .put_tombstones(output.superfile_id, None, &sidecar)
        .await
        .map_err(|e| {
            CompactionError::Build(format!(
                "carrying tombstones onto {}: {e}",
                output.superfile_id
            ))
        })?;
    Ok(Some(output.superfile_id))
}

/// One superfile this attempt sealed: enough to unseal it later with
/// no extra GET (`unseal` uses the etag + bitmap straight from `seal`).
struct SealedInput {
    superfile_id: Uuid,
    bitmap: RoaringBitmap,
    etag: Etag,
}

/// Best-effort: clear every seal this attempt placed. Each one is an
/// independent sidecar, so order doesn't matter; they run up to
/// [`MAX_CONCURRENT_SEAL_WRITES`] at a time.
async fn unseal_all(wal_store: &WalStore, sealed: Vec<SealedInput>) {
    let results = stream::iter(sealed.into_iter().map(|s| {
        let wal_store = wal_store.clone();
        async move {
            let result =
                tombstones_admin::unseal(&wal_store, s.superfile_id, s.bitmap, &s.etag).await;
            (s.superfile_id, result)
        }
    }))
    .buffer_unordered(MAX_CONCURRENT_SEAL_WRITES)
    .collect::<Vec<_>>()
    .await;
    for (superfile_id, result) in results {
        if let Err(e) = result {
            warn!(superfile_id = %superfile_id, error = %e, "compact: failed to unseal after aborting");
        }
    }
}

/// Look up `job_inputs` in `current`, in order. `Err` carries the first
/// missing id (removed by another compactor).
fn resolve_entries_to_remove(
    current: &ManifestSnapshot,
    job_inputs: &[Uuid],
) -> Result<Vec<Arc<SuperfileEntry>>, Uuid> {
    find_entries(current, job_inputs)
        .into_iter()
        .zip(job_inputs)
        .map(|(entry, id)| entry.ok_or(*id))
        .collect()
}

/// Open mutation WALs a job reads at a time when it checks its inputs for
/// unpublished updates. A WAL is deleted once its mutation completes, so
/// few are open at once; each is one small GET.
const MAX_CONCURRENT_WAL_READS: usize = 32;

/// The first of `inputs` holding rows an update has retired, or may be
/// retiring, without having published their replacements yet, with that
/// update's WAL id.
///
/// An update lands the bits that retire its old rows before the commit that
/// publishes their replacements, and readers keep seeing the old rows until
/// that commit. A merge applies every bit in its inputs' sidecars, so a
/// merge of such an input would drop rows whose replacements are not in the
/// table yet, and drop them for good if the update never publishes. This
/// reads the open WALs from storage, so it sees updates driven by any
/// process.
///
/// Run once the inputs are sealed: an update that starts landing after
/// that finds the seal and re-resolves its targets against the merged
/// output instead. A target already landed names its superfile; a target
/// still pending may be landing right now, so it holds every input whose
/// `_id` range could contain it.
async fn input_held_by_unpublished_update(
    wal_store: &WalStore,
    inputs: &[Arc<SuperfileEntry>],
) -> Result<Option<(Uuid, WalId)>, CompactionError> {
    let wal_ids = wal_store
        .list_wal_ids()
        .await
        .map_err(|e| CompactionError::WalRead(e.to_string()))?;
    let mut docs = stream::iter(wal_ids)
        .map(|wal_id| async move {
            match wal_store.read(wal_id).await {
                Ok((doc, _)) => Ok(Some(doc)),
                // Completed and deleted since the listing.
                Err(WalStoreError::NotFound { .. }) => Ok(None),
                Err(e) => Err(CompactionError::WalRead(e.to_string())),
            }
        })
        .buffer_unordered(MAX_CONCURRENT_WAL_READS);
    while let Some(doc) = docs.next().await {
        let Some(doc) = doc? else {
            continue;
        };
        if let Some(superfile_id) = input_an_update_holds(&doc, inputs) {
            return Ok(Some((superfile_id, doc.wal_id)));
        }
    }
    Ok(None)
}

/// The first of `inputs` holding rows `wal` retires before publishing their
/// replacements: `wal` must be an update short of its append (see
/// [`input_held_by_unpublished_update`]).
fn input_an_update_holds(wal: &WalStateDoc, inputs: &[Arc<SuperfileEntry>]) -> Option<Uuid> {
    if wal.op_kind != OpKind::Update || wal.state != WalState::Intent {
        return None;
    }
    wal.tombstone_progress
        .iter()
        .find_map(|target| match target.outcome {
            TombstoneOutcome::Tombstoned => target
                .tombstoned_in_superfile
                .filter(|landed| inputs.iter().any(|input| input.superfile_id == *landed)),
            TombstoneOutcome::Pending => inputs
                .iter()
                .find(|input| {
                    let (id, id_min, id_max) = (target.target_id.0, input.id_min, input.id_max);
                    (id_min..=id_max).contains(&id)
                })
                .map(|input| input.superfile_id),
            TombstoneOutcome::NotFound => None,
        })
}

/// Seal every input, up to [`MAX_CONCURRENT_SEAL_WRITES`] at a time. On any
/// failure the seals that did land are cleared before the first error is
/// returned, so a failed job leaves nothing sealed.
#[cfg_attr(
    feature = "detailed-tracing",
    tracing::instrument(
        name = "seal_inputs",
        skip_all,
        fields(
            inputs = input_ids.len(),
        )
    )
)]
async fn seal_inputs(
    wal_store: &WalStore,
    input_ids: &[Uuid],
    compaction_id: Uuid,
    sealed_at: DateTime<Utc>,
    stale_seal_timeout: Duration,
    max_retries: u32,
) -> Result<Vec<SealedInput>, CompactionError> {
    let stop = &AtomicBool::new(false);
    let seals: Vec<_> = input_ids
        .iter()
        .map(|&superfile_id| {
            let wal_store = wal_store.clone();
            let seal = async move {
                seal_with_bounded_retry(
                    &wal_store,
                    superfile_id,
                    compaction_id,
                    sealed_at,
                    stale_seal_timeout,
                    max_retries,
                    stop,
                )
                .await
            };
            (superfile_id, seal)
        })
        .collect();
    let results = write_until_failure(seals, stop).await;
    let mut sealed: Vec<SealedInput> = Vec::with_capacity(input_ids.len());
    let mut failed = None;
    for (superfile_id, result) in results {
        match result {
            // Never sent, so there is nothing to unseal.
            None => {}
            Some(Ok((sidecar, etag))) => sealed.push(SealedInput {
                superfile_id,
                bitmap: sidecar.bitmap,
                etag,
            }),
            Some(Err(e)) => {
                failed.get_or_insert(e);
            }
        }
    }
    if let Some(e) = failed {
        unseal_all(wal_store, sealed).await;
        return Err(e);
    }
    Ok(sealed)
}

/// Seal one input, retrying a CAS race with a writer up to `max_retries`
/// times with backoff. `CasLost` just means a writer landed a tombstone
/// bit between our read and write — not an abandoned compaction. Once
/// `stop` is set another seal in the job has failed, so a retry gives up.
async fn seal_with_bounded_retry(
    wal_store: &WalStore,
    superfile_id: Uuid,
    compaction_id: Uuid,
    sealed_at: DateTime<Utc>,
    stale_seal_timeout: Duration,
    max_retries: u32,
    stop: &AtomicBool,
) -> Result<(TombstonesSidecar, Etag), CompactionError> {
    for attempt in 0..max_retries {
        match tombstones_admin::seal(
            wal_store,
            superfile_id,
            compaction_id,
            sealed_at,
            stale_seal_timeout,
        )
        .await
        {
            Ok(sealed) => return Ok(sealed),
            Err(TombstonesAdminError::CasLost { .. })
                if attempt + 1 < max_retries && !stop.load(Ordering::Relaxed) =>
            {
                time::sleep(backoff_delay(attempt)).await;
                // Another seal may have failed while this one slept.
                if stop.load(Ordering::Relaxed) {
                    return Err(CompactionError::SealRetriesExhausted { superfile_id });
                }
            }
            Err(TombstonesAdminError::CasLost { .. }) => {
                return Err(CompactionError::SealRetriesExhausted { superfile_id });
            }
            Err(TombstonesAdminError::AlreadySealed {
                superfile_id,
                existing_compaction_id,
            }) => {
                return Err(CompactionError::SidecarConflict {
                    superfile_id,
                    existing_compaction_id,
                });
            }
            Err(TombstonesAdminError::WalStore(e)) => {
                return Err(CompactionError::Seal(e.to_string()));
            }
        }
    }
    Err(CompactionError::SealRetriesExhausted { superfile_id })
}

/// The columns a file holds in a type the table has since left: what
/// makes it an input to a conversion rewrite, whatever its size.
///
/// A file that records no physical schema was written before field ids
/// existed. It holds every column in the type the table had then, which
/// for a column under conversion is the old type — so it is one of that
/// conversion's inputs. Both the job selection and the clear below read
/// the absent schema this one way: taking it as "nothing stale" would
/// leave the file out of every rewrite while still counting against the
/// clear, and the conversion would never end.
fn unconverted_columns(
    entry: &SuperfileEntry,
    schema: &TableSchema,
    id_column: &str,
) -> Vec<FieldId> {
    match entry.physical_schema.as_ref() {
        Some(physical) => FileSchemaMap::new(schema, id_column, physical)
            .stale_columns()
            .collect(),
        None => schema.converting().collect(),
    }
}

/// Commit the end of every type conversion whose files are all rewritten:
/// a column with `converting_from` set whose old type no live file holds
/// any more is cleared, one list commit for all of them. A commit that
/// loses to a concurrent schema change is left for the next run.
async fn clear_completed_conversions(inner: &SupertableInner) -> Result<(), CompactionError> {
    let manifest = inner.manifest.load_full();
    let schema = manifest.table_schema();
    let converting: Vec<FieldId> = schema.converting().collect();
    if converting.is_empty() {
        return Ok(());
    }
    let mut outstanding: HashSet<FieldId> = HashSet::new();
    for entry in manifest.get_all_superfiles() {
        outstanding.extend(unconverted_columns(
            entry,
            &schema,
            &manifest.options.id_column,
        ));
    }
    let completed: Vec<FieldId> = converting
        .into_iter()
        .filter(|id| !outstanding.contains(id))
        .collect();
    let Some(next) = schema.with_conversions_cleared(&completed) else {
        return Ok(());
    };
    let metadata = CommitListMetadata::schema_change(Arc::new(next), schema.schema_id());
    match persist_list_metadata_async(inner, metadata).await {
        Ok(()) | Err(BuildError::SchemaMoved { .. }) => Ok(()),
        Err(e) => Err(CompactionError::Build(e.to_string())),
    }
}

#[cfg(test)]
mod tests {
    use std::{
        collections::{BTreeSet, HashSet},
        env,
        fs::{self, File},
        io::{self, Error as IoError},
        mem,
        ops::Range,
        str,
        sync::{Arc, Mutex, atomic::AtomicUsize},
        thread,
        time::{Duration, UNIX_EPOCH},
    };

    use arrow::util::pretty::pretty_format_batches;
    use arrow_array::{
        ArrayRef, BooleanArray, Decimal128Array, FixedSizeListArray, Float32Array, Int64Array,
        LargeStringArray, RecordBatch,
    };
    use arrow_schema::{DataType, Field, Schema};
    use async_trait::async_trait;
    use chrono::Duration as ChronoDuration;
    use datafusion::prelude::{col, lit};
    use futures::executor::block_on;
    use object_store::MultipartUpload;
    use rayon::ThreadPoolBuilder;
    use tempfile::TempDir;
    use tokio::task;

    use super::{
        plan::{
            GATHERED_MERGE_ROW_BYTES, INDEXED_MERGE_ROW_BYTES, INPUT_FOOTER_BYTES_PER_COLUMN,
            OFFSET_INDEXED_CHUNK_BYTES,
            tests::{default_cfg, seg},
        },
        *,
    };
    #[cfg(unix)]
    use crate::test_helpers::links::assert_cache_copies_are_links;
    use crate::{
        BoolMode, Stemmer, Stopwords, VectorSearchOptions,
        config::{
            CompactionSteps, DEFAULT_GC_SAFETY_GAP, DEFAULT_STALE_SEAL_TIMEOUT_MS, GcSettings,
            OptimizeOptions, OptimizeSteps, ReindexMode, scratch_root,
        },
        memory::{Charge as BudgetCharge, ConnectionMemoryBudget},
        storage::{ObjectMeta, StorageError},
        superfile::{
            builder::{
                DEFAULT_ROW_GROUP_ROWS, FtsConfig, MERGE_COLUMN_BYTES, MERGE_DECODED_WINDOW_BYTES,
                MERGE_GATHERED_READ_BYTES, PARALLEL_MERGE_MAX_ROWS, PASS_FIELDS, VectorConfig,
            },
            fts::{
                bm25::Bm25Params,
                reader::{Bm25SearchOptions, FtsStaleness},
            },
            reader::SuperfileReader,
            vector::{distance::Metric, layout::VectorLayout, rerank_codec::RerankCodec},
        },
        supertable::{
            Supertable, SupertableOptions,
            error::{CompactionError, OptimizeError},
            manifest::{
                commit::{
                    MANIFEST_PARTS_DIR, POINTER_PATH, get_current_manifest_etag, manifest_uri,
                },
                part::ContentHash,
                term_index::{self, STORAGE_PREFIX as TERM_INDEX_PREFIX, slice_uri, tier_uri},
            },
            reader_cache::{DiskCacheConfig, DiskCacheStore, LruPolicy},
            reindex::{StaleSuperfile, plan_jobs},
            schema::{
                ColumnIndex,
                change::{FieldPatch, SchemaPatch},
            },
            storage::{LocalFsStorageProvider, StorageProvider},
            wal::persistence::WAL_DIR,
            writer::{persist_commit_async, scratch_disk_fits, stamp_term_index},
        },
        test_helpers::{
            build_title_batch, copy_dir_recursive, default_supertable_options,
            default_vector_config, distinct_unit_vectors,
            fault_storage::{FaultKind, FaultOp, FaultStorage},
            schema_id_title,
            slow_storage::SlowStorage,
        },
    };

    const DEFAULT_STALE_SEAL_TIMEOUT: Duration =
        Duration::from_millis(DEFAULT_STALE_SEAL_TIMEOUT_MS);

    /// The memory of an indexed table's merges, its width aside.
    const INDEXED: MergeMemory = MergeMemory {
        row_bytes: 0,
        fields: 0,
        indexed: true,
        fts: false,
        gathered: false,
        training_row_bytes: 0,
        reclaimable: false,
        limit: None,
    };

    /// A decoded row of a narrow table, and its columns: an id and a title.
    const NARROW_ROW_BYTES: u64 = 24;
    const NARROW_FIELDS: u64 = 2;

    /// A decoded row of a table thousands of columns wide, and its columns.
    const WIDE_ROW_BYTES: u64 = 20_000;
    const WIDE_FIELDS: u64 = 2_900;

    /// How long compaction's background warm of its output may take to land
    /// in the disk cache before a test counts it as never warmed: the warm
    /// is spawned after the commit and waits on a process-wide pair of
    /// permits other tests' warms may hold. Polled every `WARM_POLL`.
    const WARM_LANDS_WITHIN: Duration = Duration::from_secs(30);
    const WARM_POLL: Duration = Duration::from_millis(10);

    /// Titles that cast cleanly to the integers the column is flipped to,
    /// so the rewritten file carries real values rather than nulls.
    const NUMERIC_TITLES: [&str; 2] = ["11", "22"];

    /// Flip the `title` column to integers: a lossy rewrite that sets
    /// `converting_from` and leaves compaction to convert the files.
    fn retype_title_to_int() -> SchemaPatch {
        SchemaPatch {
            fields: vec![FieldPatch {
                id: None,
                name: "title".into(),
                data_type: Some(DataType::Int64),
                nullable: None,
                index: None,
                dropped: false,
            }],
            max_fields: None,
            max_depth: None,
        }
    }

    /// A table whose files were written before field ids — no recorded
    /// physical schema — still finishes a type conversion.
    ///
    /// Such a file holds every column in the type the table had when it
    /// was written, which for a column under conversion is the old type.
    /// It is therefore one of the conversion's inputs and must be
    /// rewritten; reading it as "nothing to convert" instead leaves
    /// `converting_from` set for good, and the column can never be
    /// changed again.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_conversion_completes_over_files_that_record_no_physical_schema() {
        let dir = TempDir::new().expect("tempdir");
        let st = make_st(&dir);
        commit_titles(&st, &NUMERIC_TITLES);

        // Re-commit the one file as a file from before field ids: the same
        // bytes under a fresh entry that records no physical schema.
        let manifest = st.inner().manifest.load_full();
        let live = manifest
            .get_all_superfiles()
            .first()
            .expect("one superfile")
            .clone();
        let unrecorded = Arc::new(SuperfileEntry {
            physical_schema: None,
            superfile_id: Uuid::new_v4(),
            partition_key: Vec::new(),
            ..(*live).clone()
        });
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let swapped = persist_commit_async(
            st.inner(),
            storage,
            vec![unrecorded],
            &[live],
            Vec::new(),
            Vec::new(),
            CommitListMetadata::empty(),
            Vec::new(),
        )
        .await
        .expect("commit the file without its physical schema");
        st.inner().manifest.store(swapped);

        let flipped = st.apply_schema(&retype_title_to_int(), None).expect("flip");
        assert_eq!(
            flipped.fields()[0].converting_from,
            Some(DataType::LargeUtf8),
            "the flip is lossy, so the files owe a rewrite"
        );

        st.compact_async(&small_compact_cfg())
            .await
            .expect("compact converts");

        let after = st.inner().manifest.load_full().table_schema();
        assert!(
            after.fields()[0].converting_from.is_none(),
            "every file holding the old type was rewritten, so the \
             conversion is over"
        );
        let rows = st
            .reader()
            .expect("reader")
            .query_sql("SELECT title FROM supertable ORDER BY _id")
            .expect("sql");
        let mut got: Vec<i64> = Vec::new();
        for b in &rows {
            let arr = b
                .column(0)
                .as_any()
                .downcast_ref::<Int64Array>()
                .expect("title is Int64 after the flip");
            got.extend((0..b.num_rows()).map(|i| arr.value(i)));
        }
        assert_eq!(got, vec![11, 22]);
        st.apply_schema(&retype_title_to_int(), None)
            .expect("a settled column can be changed again");
    }

    /// A build that carries every row, so the runner must carry the
    /// input's tombstones onto its output.
    struct AlwaysCarriesRows;

    impl SuperfileMerge for AlwaysCarriesRows {
        fn build(
            &self,
            _inputs: MergeInputs<'_>,
            _output: &mut dyn Write,
        ) -> Result<BuiltSuperfileStats, BuildError> {
            unreachable!("the tombstone carry never builds")
        }

        fn preserves_tombstones(&self) -> bool {
            true
        }
    }

    /// Counts the bytes the production merge writes, so a test can tell an
    /// empty output from one the runner never built.
    struct CountsOutputBytes {
        written: Arc<AtomicUsize>,
    }

    /// A writer that forwards to the merge's output and counts what passes.
    struct CountingWriter<'a> {
        inner: &'a mut dyn Write,
        written: &'a AtomicUsize,
    }

    impl Write for CountingWriter<'_> {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            let n = self.inner.write(buf)?;
            self.written.fetch_add(n, Ordering::SeqCst);
            Ok(n)
        }

        fn flush(&mut self) -> io::Result<()> {
            self.inner.flush()
        }
    }

    impl SuperfileMerge for CountsOutputBytes {
        fn build(
            &self,
            inputs: MergeInputs<'_>,
            output: &mut dyn Write,
        ) -> Result<BuiltSuperfileStats, BuildError> {
            let mut counting = CountingWriter {
                inner: output,
                written: &self.written,
            };
            CompactionMerge.build(inputs, &mut counting)
        }

        fn preserves_tombstones(&self) -> bool {
            CompactionMerge.preserves_tombstones()
        }
    }

    /// Compacting inputs whose every row is deleted reclaims them: the job
    /// commits, the inputs leave the manifest, and nothing replaces them.
    ///
    /// The merge streams its output to a temp file and maps it back before
    /// it looks at the row count. With no live rows the builder writes
    /// nothing, so the runner maps a zero-length file; that must read as
    /// empty bytes and end in the no-docs reclaim, not fail the job.
    #[tokio::test(flavor = "multi_thread")]
    async fn compacting_fully_deleted_inputs_reclaims_them() {
        let dir = TempDir::new().expect("tempdir");
        let st = make_st(&dir);
        commit_titles(&st, &["alpha first", "alpha second"]);
        commit_titles(&st, &["bravo first", "bravo second"]);
        commit_titles(&st, &["charlie first", "charlie second"]);
        let ids = listed_ids(&st);
        assert_eq!(ids.len(), 3, "fixture");
        let (doomed, survivor) = (&ids[..2], ids[2]);

        let stats = st
            .delete(
                col("title")
                    .like(lit("alpha%"))
                    .or(col("title").like(lit("bravo%"))),
            )
            .expect("delete");
        assert_eq!(stats.n_tombstoned(), 4, "every row of both inputs");

        let written = Arc::new(AtomicUsize::new(0));
        let outcome = st
            .run_compaction_job_with(
                CompactionJob {
                    partition_key: Vec::new(),
                    inputs: doomed.to_vec(),
                    ..CompactionJob::default()
                },
                DEFAULT_STALE_SEAL_TIMEOUT,
                Arc::new(CountsOutputBytes {
                    written: Arc::clone(&written),
                }),
            )
            .await
            .expect("a fully deleted merge must reclaim, not fail");

        assert!(matches!(outcome, JobOutcome::Committed), "{outcome:?}");
        assert_eq!(
            written.load(Ordering::SeqCst),
            0,
            "the merge must have built an empty output for the runner to map"
        );
        assert_eq!(
            listed_ids(&st),
            vec![survivor],
            "the dead inputs leave with no replacement"
        );
        let reader = st.reader().expect("reader");
        assert_eq!(reader.n_docs_total(), 2, "only the survivor's rows remain");
    }

    /// A delete that lands while a job is building must not be dropped by
    /// that job's commit.
    ///
    /// The runner seals the input's sidecar and holds the bitmap it read
    /// at seal time. The delete path takes a seal over once it is older
    /// than its own fixed timeout — reachable here because a reindex
    /// targets the largest superfiles — clears it, and writes its bit.
    /// Publishing the seal-time bitmap onto the output then loses that
    /// row, and nothing downstream can tell: the output is live and its
    /// sidecar looks authoritative.
    ///
    /// The input's etag is what says the sidecar moved, so the carry must
    /// check it rather than trust the seal it took.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_delete_that_lands_mid_job_is_not_dropped_by_the_carry() {
        const SEALED_ROW: u32 = 0;
        const ROW_DELETED_MID_JOB: u32 = 1;

        let dir = TempDir::new().expect("tempdir");
        let st = make_st(&dir);
        commit_titles(&st, &["alpha first", "alpha second"]);

        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let wal_store = WalStore::new(storage);

        let manifest = st.inner().manifest.load_full();
        let input = manifest
            .get_all_superfiles()
            .first()
            .expect("one superfile")
            .clone();
        let output = Arc::new(SuperfileEntry {
            physical_schema: None,
            superfile_id: Uuid::from_u128(0xFEED),
            ..(*input).clone()
        });

        // What the runner sees when it seals.
        let at_seal: RoaringBitmap = [SEALED_ROW].into_iter().collect();
        let sealed_etag = wal_store
            .put_tombstones(
                input.superfile_id,
                None,
                &TombstonesSidecar {
                    seal: Some(SealRecord {
                        compaction_id: Uuid::from_u128(1),
                        sealed_at: Utc::now(),
                    }),
                    bitmap: at_seal.clone(),
                },
            )
            .await
            .expect("seal the input");
        let sealed = vec![SealedInput {
            superfile_id: input.superfile_id,
            bitmap: at_seal,
            etag: sealed_etag.clone(),
        }];

        // The delete path finds the seal stale, clears it, adds its bit.
        let taken_over: RoaringBitmap = [SEALED_ROW, ROW_DELETED_MID_JOB].into_iter().collect();
        wal_store
            .put_tombstones(
                input.superfile_id,
                Some(&sealed_etag),
                &TombstonesSidecar {
                    seal: None,
                    bitmap: taken_over,
                },
            )
            .await
            .expect("take the stale seal over");

        let carried = carry_tombstones_to_output(
            &AlwaysCarriesRows,
            &wal_store,
            &[Arc::clone(&input)],
            &[Arc::clone(&output)],
            &sealed,
        )
        .await;

        assert!(
            carried.is_err(),
            "the sidecar moved under the seal, so the carry must refuse rather \
             than publish the bitmap it read at seal time"
        );
        assert!(
            wal_store
                .get_tombstones(output.superfile_id)
                .await
                .expect("read output sidecar")
                .is_none(),
            "and it must not have written a sidecar onto the output"
        );
    }

    /// The same loss, on a superfile that had no tombstones when the job
    /// sealed it — the first delete against it.
    ///
    /// An empty sealed bitmap means "write no sidecar", which looks like a
    /// no-op and is why this case hides: the job publishes an output with
    /// no tombstones at all, so the delete leaves no trace anywhere. The
    /// etag check has to come before that exit, not after it.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_first_delete_mid_job_is_not_dropped_by_the_empty_carry() {
        const ROW_DELETED_MID_JOB: u32 = 1;

        let dir = TempDir::new().expect("tempdir");
        let st = make_st(&dir);
        commit_titles(&st, &["alpha first", "alpha second"]);

        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let wal_store = WalStore::new(storage);

        let manifest = st.inner().manifest.load_full();
        let input = manifest
            .get_all_superfiles()
            .first()
            .expect("one superfile")
            .clone();
        let output = Arc::new(SuperfileEntry {
            physical_schema: None,
            superfile_id: Uuid::from_u128(0xFEED),
            ..(*input).clone()
        });

        let sealed_etag = wal_store
            .put_tombstones(
                input.superfile_id,
                None,
                &TombstonesSidecar {
                    seal: Some(SealRecord {
                        compaction_id: Uuid::from_u128(1),
                        sealed_at: Utc::now(),
                    }),
                    bitmap: RoaringBitmap::new(),
                },
            )
            .await
            .expect("seal the input");
        let sealed = vec![SealedInput {
            superfile_id: input.superfile_id,
            bitmap: RoaringBitmap::new(),
            etag: sealed_etag.clone(),
        }];

        wal_store
            .put_tombstones(
                input.superfile_id,
                Some(&sealed_etag),
                &TombstonesSidecar {
                    seal: None,
                    bitmap: [ROW_DELETED_MID_JOB].into_iter().collect(),
                },
            )
            .await
            .expect("take the stale seal over");

        let carried = carry_tombstones_to_output(
            &AlwaysCarriesRows,
            &wal_store,
            &[Arc::clone(&input)],
            &[Arc::clone(&output)],
            &sealed,
        )
        .await;

        assert!(
            carried.is_err(),
            "an empty sealed bitmap is not permission to publish an output \
             with no tombstones when the input has since gained one"
        );
    }

    // ---- run_compaction_job error arms ------------------------------

    #[tokio::test(flavor = "multi_thread")]
    async fn run_compaction_job_unknown_input_surfaces_not_found() {
        let dir = TempDir::new().expect("tempdir");
        let st = make_st(&dir);
        commit_titles(&st, &["alpha first", "alpha second"]);
        // A job referencing a superfile id that isn't in the manifest
        // must surface SuperfileNotFound.
        let bogus = Uuid::from_u128(0xDEAD_BEEF);
        let job = CompactionJob {
            partition_key: Vec::new(),
            inputs: vec![bogus],
            ..CompactionJob::default()
        };
        let err = st
            .run_compaction_job(job, DEFAULT_STALE_SEAL_TIMEOUT)
            .await
            .expect_err("must error on unknown input");
        assert!(
            matches!(err, CompactionError::SuperfileNotFound(id) if id == bogus),
            "{err:?}"
        );
    }

    /// Resolves every present input in order; reports the missing one by id.
    #[tokio::test(flavor = "multi_thread")]
    async fn resolve_entries_to_remove_reports_the_missing_input() {
        let dir = TempDir::new().expect("tempdir");
        let st = make_st(&dir);
        commit_titles(&st, &["alpha first", "alpha second"]);
        commit_titles(&st, &["bravo first", "bravo second"]);

        let manifest = st.inner().manifest.load_full();
        let ids: Vec<Uuid> = manifest
            .get_all_superfiles()
            .iter()
            .map(|e| e.superfile_id)
            .collect();
        assert_eq!(ids.len(), 2);

        // All present.
        let resolved = resolve_entries_to_remove(&manifest, &ids).expect("both inputs are present");
        assert_eq!(
            resolved.iter().map(|e| e.superfile_id).collect::<Vec<_>>(),
            ids
        );

        // One missing.
        let vanished = Uuid::from_u128(0xDEAD_BEEF);
        let mut job_inputs = ids.clone();
        job_inputs.push(vanished);
        let err = resolve_entries_to_remove(&manifest, &job_inputs)
            .expect_err("a missing input must be reported");
        assert_eq!(err, vanished);
    }

    /// If one input is already sealed by a different, still-live
    /// compaction, we abort -- but must unseal whatever we already
    /// sealed ourselves this attempt, not leave it stranded.
    #[tokio::test(flavor = "multi_thread")]
    async fn compact_unseals_its_own_inputs_when_a_later_one_conflicts() {
        let dir = TempDir::new().expect("tempdir");
        let st = make_st(&dir);

        commit_titles(&st, &["alpha first", "alpha second"]);
        commit_titles(&st, &["bravo first", "bravo second"]);

        let entries = st.reader().expect("reader").manifest().superfiles.clone();
        assert_eq!(entries.len(), 2);
        let (entry_a, entry_b) = (&entries[0], &entries[1]);

        // entry_b is already held by a different, still-live compaction.
        let wal_store = wal_store_for(&st);
        let foreign_cid = Uuid::new_v4();
        tombstones_admin::seal(
            &wal_store,
            entry_b.superfile_id,
            foreign_cid,
            Utc::now(),
            DEFAULT_STALE_SEAL_TIMEOUT,
        )
        .await
        .expect("seal entry_b as foreign");

        let job = CompactionJob {
            partition_key: entry_a.partition_key.clone(),
            inputs: vec![entry_a.superfile_id, entry_b.superfile_id],
            estimated_output_bytes: 1,
            ..CompactionJob::default()
        };
        let err = st
            .run_compaction_job(job, DEFAULT_STALE_SEAL_TIMEOUT)
            .await
            .expect_err("must conflict on entry_b");
        assert!(matches!(err, CompactionError::SidecarConflict { .. }));

        // entry_a got sealed by us first, then unsealed on the abort.
        let (sidecar_a, _) = wal_store
            .get_tombstones(entry_a.superfile_id)
            .await
            .expect("get")
            .expect("present");
        assert!(sidecar_a.seal.is_none());

        // entry_b's foreign seal is untouched -- it's not ours to clear.
        let (sidecar_b, _) = wal_store
            .get_tombstones(entry_b.superfile_id)
            .await
            .expect("get")
            .expect("present");
        assert_eq!(
            sidecar_b.seal.expect("still sealed").compaction_id,
            foreign_cid
        );
    }

    /// A stale seal (left behind by a crashed compactor, no error
    /// ever caught to clean it up) must not exclude its superfile
    /// from selection forever. Once it's older than
    /// `DEFAULT_STALE_SEAL_TIMEOUT`, a fresh `compact_async` call
    /// must pick it up and actually merge it.
    #[tokio::test(flavor = "multi_thread")]
    async fn compact_recovers_a_superfile_stuck_under_a_stale_seal() {
        let dir = TempDir::new().expect("tempdir");
        let st = make_st(&dir);

        commit_titles(&st, &["alpha first", "alpha second"]);
        commit_titles(&st, &["bravo first", "bravo second"]);
        commit_titles(&st, &["charlie first", "charlie second"]);
        commit_titles(&st, &["delta first", "delta second"]);
        commit_titles(&st, &["echo first", "echo second"]);
        commit_titles(&st, &["foxtrot first", "foxtrot second"]);
        commit_titles(&st, &["golf first", "golf second"]);
        commit_titles(&st, &["hotel first", "hotel second"]);
        commit_titles(&st, &["india first", "india second"]);
        commit_titles(&st, &["juliet first", "juliet second"]);

        let entries = st.reader().expect("reader").manifest().superfiles.clone();
        let crashed_entry = &entries[0];

        // Simulate a compactor that sealed this file and then died
        // long enough ago that its seal is now stale.
        let wal_store = wal_store_for(&st);
        let old_time = Utc::now()
            - chrono::Duration::from_std(DEFAULT_STALE_SEAL_TIMEOUT).unwrap_or_default()
            - chrono::Duration::seconds(1);
        tombstones_admin::seal(
            &wal_store,
            crashed_entry.superfile_id,
            Uuid::new_v4(),
            old_time,
            DEFAULT_STALE_SEAL_TIMEOUT,
        )
        .await
        .expect("simulate a stale seal");

        st.compact_async(&small_compact_cfg())
            .await
            .expect("compact must succeed and recover the stale seal");

        // The stuck superfile must not still be sitting in the
        // manifest under its original id -- it has to have actually
        // been picked up and merged, not just left alone while its
        // 9 unsealed siblings merged around it.
        let still_stuck = st
            .reader()
            .expect("reader")
            .manifest()
            .superfiles
            .iter()
            .any(|s| s.superfile_id == crashed_entry.superfile_id);
        assert!(
            !still_stuck,
            "the stale-sealed superfile must have been merged, not left behind"
        );
    }

    /// A commit that lands while compaction sits between its pointer swap and
    /// its in-memory store stays visible once compaction stores: the handle
    /// never moves back to the older manifest compaction published.
    #[test]
    fn compaction_publish_never_hides_a_later_append() {
        let dir = TempDir::new().expect("tempdir");
        let st = make_st(&dir);
        commit_ten_small_files(&st);
        let docs_before = st.inner().manifest.load().n_docs_total();
        let (before_store, store) = st.inner().arm_pause(PausePoint::CompactionBeforeStore);
        let (after_store, go_on) = st.inner().arm_pause(PausePoint::CompactionAfterStore);
        let compacting = {
            let st = st.clone();
            thread::spawn(move || st.compact(&small_compact_cfg()))
        };
        before_store
            .recv()
            .expect("compaction won its pointer swap");
        commit_titles(&st, &["written while compaction publishes"]);
        let after_append = st.manifest_id();
        store.notify_one();
        after_store.recv().expect("compaction stored its manifest");

        // Looked at before anything after the store runs: a later commit
        // that loses its swap would refresh the handle and hide the step back.
        let served = st.inner().manifest.load_full();
        go_on.notify_one();
        compacting.join().expect("join").expect("compact");
        assert!(
            served.get_manifest_id() >= after_append,
            "the handle moved back from manifest {after_append} to {}",
            served.get_manifest_id()
        );
        assert_eq!(
            served.n_docs_total(),
            docs_before + 1,
            "the row committed during compaction's publish is missing"
        );
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn compact_sync_wrapper_runs_jobs() {
        // Exercise the sync `compact()` entry point (the
        // runtime-bridge wrapper around `compact_async`). Use
        // spawn_blocking so we're not inside a tokio runtime when
        // the bridge tries to block.
        let dir = TempDir::new().expect("tempdir");
        let st = make_st(&dir);
        for titles in [
            ["alpha first", "alpha second"],
            ["bravo first", "bravo second"],
            ["charlie first", "charlie second"],
            ["delta first", "delta second"],
            ["echo first", "echo second"],
            ["foxtrot first", "foxtrot second"],
            ["golf first", "golf second"],
            ["hotel first", "hotel second"],
            ["india first", "india second"],
            ["juliet first", "juliet second"],
        ] {
            commit_titles(&st, &titles);
        }
        let before = st.manifest_id();
        let cfg = small_compact_cfg();
        task::spawn_blocking(move || st.compact(&cfg).map(|_| st.manifest_id()))
            .await
            .expect("join")
            .map(|after| {
                assert!(after > before, "sync compact must have run a job");
            })
            .expect("compact");
    }

    #[test]
    fn hidden_profile_select_merges_small_same_cell_files() {
        let mut segs = Vec::new();
        for i in 0..4 {
            let mut s = seg(i, 1, 1000, 0);
            s.partition_key = 3u32.to_le_bytes().to_vec();
            segs.push(s);
        }
        // Exercises same-cell selection grouping independent of the
        // production target; a small target keeps the 1 MiB fixtures under
        // the ceiling while their combined size clears the fill floor.
        let cfg = CompactionSettings {
            target_superfile_size_mb: 8,
            min_fill_percent: 40,
            ..CompactionSettings::default()
        };
        let jobs = select(&segs, &cfg);
        assert!(
            !jobs.is_empty(),
            "expected a merge job for 4×1MiB files in one cell partition"
        );
        assert_eq!(jobs[0].partition_key, 3u32.to_le_bytes().to_vec());
        assert!(jobs[0].inputs.len() >= 2);
    }

    #[test]
    fn zero_fill_floor_merges_tiny_fragments_on_count() {
        // Hidden-index policy: a 0% fill floor drives consolidation on the
        // >= 2 fragment count alone. Two sub-target fragments in one cell must
        // merge even though their combined bytes are a tiny fraction of the
        // target — each unmerged fragment is a drain generation that costs a
        // query a fine-run. Under a byte floor the same fragments never merge.
        let mut segs = Vec::new();
        for i in 0..2 {
            let mut s = seg(i, 1, 1000, 0); // 1 MiB each
            s.partition_key = 7u32.to_le_bytes().to_vec();
            segs.push(s);
        }
        let count_driven = CompactionSettings {
            target_superfile_size_mb: 2048,
            min_fill_percent: 0,
            ..CompactionSettings::default()
        };
        let jobs = select(&segs, &count_driven);
        assert_eq!(
            jobs.len(),
            1,
            "0% floor must merge 2 tiny fragments on count"
        );
        assert_eq!(jobs[0].inputs.len(), 2);

        // 2 MiB is far below 40% of a 2 GiB target → the byte floor blocks it.
        let byte_floored = CompactionSettings {
            min_fill_percent: 40,
            ..count_driven.clone()
        };
        assert!(
            select(&segs, &byte_floored).is_empty(),
            "a byte floor must block consolidation of tiny fragments"
        );
    }

    #[test]
    fn user_table_merges_tiny_fragments_on_count_below_size_floor() {
        // Many tiny appends, each a sub-target superfile, whose combined live
        // bytes stay far under the 80% size floor. Without the fragment-count
        // trigger these never merge, so the superfile (and manifest-part) count
        // grows without bound. The count leg consolidates them on count alone.
        // A low `min_superfiles_for_merge` lets the test trip the trigger with a
        // handful of fragments instead of the default 50.
        let cfg = CompactionSettings {
            min_superfiles_for_merge: 3,
            ..CompactionSettings::default() // 1 GiB target, 80% floor (819 MiB)
        };
        // Two 1 MiB fragments: below the count trigger and far below the floor.
        let two = vec![seg(1, 1, 1000, 0), seg(2, 1, 1000, 0)];
        assert!(
            select(&two, &cfg).is_empty(),
            "2 < min_superfiles_for_merge (3) and 2 MiB << 819 MiB floor: no merge"
        );
        // A third fragment trips the count trigger even though 3 MiB << the floor.
        let three = vec![seg(1, 1, 1000, 0), seg(2, 1, 1000, 0), seg(3, 1, 1000, 0)];
        let jobs = select(&three, &cfg);
        assert_eq!(jobs.len(), 1, "count trigger merges once inputs reach 3");
        assert_eq!(jobs[0].inputs.len(), 3);
    }

    #[test]
    fn min_superfiles_for_merge_below_two_is_clamped() {
        // A degenerate config (< 2) must not fire single-input no-op merges: it
        // is raised to 2, so one fragment never merges but two do — even under a
        // floor that blocks the size leg entirely.
        let cfg = CompactionSettings {
            target_superfile_size_mb: 2048,
            min_fill_percent: 100, // size leg unreachable for tiny fragments
            min_superfiles_for_merge: 1,
            ..CompactionSettings::default()
        };
        assert!(
            select(&[seg(1, 1, 1000, 0)], &cfg).is_empty(),
            "one input never merges (clamped floor is 2)"
        );
        let jobs = select(&[seg(1, 1, 1000, 0), seg(2, 1, 1000, 0)], &cfg);
        assert_eq!(
            jobs.len(),
            1,
            "clamped count floor of 2 merges two fragments"
        );
        assert_eq!(jobs[0].inputs.len(), 2);
    }

    #[test]
    fn partitions_packed_independently() {
        let mut segs = Vec::new();
        for i in 0..5 {
            let mut s = seg(i, 200, 1000, 0);
            s.partition_key = vec![0xA];
            segs.push(s);
        }
        for i in 5..10 {
            let mut s = seg(i, 200, 1000, 0);
            s.partition_key = vec![0xB];
            segs.push(s);
        }
        let jobs = select(&segs, &default_cfg());
        assert_eq!(jobs.len(), 2);
        let a = jobs
            .iter()
            .find(|j| j.partition_key == vec![0xA])
            .expect("partition A job");
        assert!(a.inputs.iter().all(|id| id.as_u128() < 5));
    }

    // Tests for merge_superfiles function
    #[tokio::test(flavor = "multi_thread")]
    async fn merge_superfiles_merges_two_superfiles() {
        let dir = TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let st =
            Supertable::create(default_supertable_options().with_storage(Arc::clone(&storage)))
                .expect("create supertable");

        // Create first superfile with 2 rows
        {
            let mut w = st.writer().expect("writer");
            let batch = build_title_batch(&["first doc", "second doc"]);
            w.append(&batch).expect("append");
            w.commit().expect("commit");
        }

        // Create second superfile with 2 rows
        {
            let mut w = st.writer().expect("writer");
            let batch = build_title_batch(&["third doc", "fourth doc"]);
            w.append(&batch).expect("append");
            w.commit().expect("commit");
        }

        // Get the superfiles to merge
        let reader = st.reader().expect("reader");
        let superfiles: Vec<Arc<SuperfileEntry>> = reader
            .manifest()
            .get_all_superfiles()
            .iter()
            .take(2)
            .cloned()
            .collect();

        assert_eq!(superfiles.len(), 2, "should have 2 superfiles");

        // Merge the superfiles - should succeed
        let _merged_superfile = st
            .merge_superfiles(&superfiles, &no_tombstones())
            .await
            .expect("merge_superfiles should succeed");
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn merge_superfiles_preserves_scalar_stats() {
        let dir = TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let st =
            Supertable::create(default_supertable_options().with_storage(Arc::clone(&storage)))
                .expect("create supertable");

        // Create first superfile with apple/banana
        {
            let mut w = st.writer().expect("writer");
            let batch = build_title_batch(&["apple", "banana"]);
            w.append(&batch).expect("append");
            w.commit().expect("commit");
        }

        // Create second superfile with cherry/date
        {
            let mut w = st.writer().expect("writer");
            let batch = build_title_batch(&["cherry", "date"]);
            w.append(&batch).expect("append");
            w.commit().expect("commit");
        }

        let reader = st.reader().expect("reader");
        let superfiles: Vec<Arc<SuperfileEntry>> = reader
            .manifest()
            .get_all_superfiles()
            .iter()
            .take(2)
            .cloned()
            .collect();

        // Precompute expected stats from source superfiles
        let expected_n_docs: u64 = superfiles.iter().map(|sf| sf.n_docs).sum();
        let expected_id_min = superfiles
            .iter()
            .map(|sf| sf.id_min)
            .min()
            .unwrap_or(i128::MAX);
        let expected_id_max = superfiles
            .iter()
            .map(|sf| sf.id_max)
            .max()
            .unwrap_or(i128::MIN);

        // Merge should succeed and preserve scalar stats
        let merged_superfile = st
            .merge_superfiles(&superfiles, &no_tombstones())
            .await
            .expect("merge_superfiles should succeed");

        // Verify merged superfile stats match expected values
        assert_eq!(
            merged_superfile.entry.n_docs, expected_n_docs,
            "n_docs should be sum of input superfiles"
        );
        assert_eq!(
            merged_superfile.entry.id_min, expected_id_min,
            "id_min should be minimum across all superfiles"
        );
        assert_eq!(
            merged_superfile.entry.id_max, expected_id_max,
            "id_max should be maximum across all superfiles"
        );

        // Verify scalar stats for title column (lexicographic ordering: apple < banana < cherry < date)
        let title_stats = merged_superfile
            .entry
            .scalar_stats
            .get(
                st.reader()
                    .expect("reader")
                    .manifest()
                    .field_id("title")
                    .expect("title id"),
            )
            .expect("merged entry should have title column stats");

        // Extract min and max string values from the arrays
        let title_min_arr = title_stats
            .min
            .as_any()
            .downcast_ref::<LargeStringArray>()
            .expect("title column should be LargeStringArray");
        let title_max_arr = title_stats
            .max
            .as_any()
            .downcast_ref::<LargeStringArray>()
            .expect("title column should be LargeStringArray");

        // Verify exact min/max values (apple is min across all data, date is max)
        let min_value = title_min_arr.value(0);
        let max_value = title_max_arr.value(0);
        assert_eq!(min_value, "apple", "minimum title should be 'apple'");
        assert_eq!(max_value, "date", "maximum title should be 'date'");
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn merge_superfiles_combines_multiple_superfiles() {
        let dir = TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let st =
            Supertable::create(default_supertable_options().with_storage(Arc::clone(&storage)))
                .expect("create supertable");

        // Create three superfiles with 2 rows each. Each batch gets a
        // unique word that survives tokenization (no underscores/numbers).
        let batch_titles = [
            ["alpha first", "alpha second"],
            ["beta first", "beta second"],
            ["gamma first", "gamma second"],
        ];
        for titles in &batch_titles {
            let mut w = st.writer().expect("writer");
            let batch = build_title_batch(titles);
            w.append(&batch).expect("append");
            w.commit().expect("commit");
        }

        let reader = st.reader().expect("reader");
        let superfiles: Vec<Arc<SuperfileEntry>> = reader
            .manifest()
            .get_all_superfiles()
            .iter()
            .take(3)
            .cloned()
            .collect();

        assert_eq!(superfiles.len(), 3, "should have 3 superfiles");

        // Merging 3 superfiles should succeed
        let merged_superfile = st
            .merge_superfiles(&superfiles, &no_tombstones())
            .await
            .expect("merge_superfiles should succeed");

        // Verify merged superfile stats
        assert_eq!(
            merged_superfile.entry.n_docs, 6,
            "merged superfile should have 6 documents (3 files × 2 docs each)"
        );

        let source_id_min = superfiles
            .iter()
            .map(|sf| sf.id_min)
            .min()
            .unwrap_or(i128::MAX);
        let source_id_max = superfiles
            .iter()
            .map(|sf| sf.id_max)
            .max()
            .unwrap_or(i128::MIN);
        assert_eq!(merged_superfile.entry.id_min, source_id_min);
        assert_eq!(merged_superfile.entry.id_max, source_id_max);

        // Verify no data loss by querying the merged reader
        let merged_reader = merged_superfile
            .open_reader()
            .expect("merged superfile should have bytes")
            .expect("open reader on merged superfile");

        assert_eq!(merged_reader.n_docs(), 6, "reader should report 6 docs");

        // Each batch has 2 docs sharing a unique word — search for each batch's unique term
        for term in &["alpha", "beta", "gamma"] {
            let (hits, _) = merged_reader
                .token_match("title", &[*term], BoolMode::And)
                .await
                .unwrap_or_else(|_| panic!("token_match for '{term}'"));
            assert_eq!(hits.len(), 2, "term '{term}' should match exactly 2 docs");
        }
    }

    /// Stable ids of every row in `reader`, in row order.
    fn read_ids(reader: &SuperfileReader) -> Vec<i128> {
        let batch = reader.get_record_batch(None).expect("record batch");
        batch
            .column(
                batch
                    .schema()
                    .index_of(reader.id_column())
                    .expect("id column"),
            )
            .as_any()
            .downcast_ref::<Decimal128Array>()
            .expect("decimal ids")
            .values()
            .to_vec()
    }

    /// Inputs are opened concurrently, but the merged rows must still follow
    /// the input order. Otherwise a merged file with a contiguous id span
    /// maps local rows to the wrong `_id` via `id_min + local`. The first
    /// inputs are the largest so they tend to finish opening last.
    #[tokio::test(flavor = "multi_thread")]
    async fn merge_superfiles_keeps_input_row_order() {
        const N_INPUTS: usize = 8;
        const ROWS_PER_STEP: usize = 500;

        let dir = TempDir::new().expect("tempdir");
        let st = make_st(&dir);
        for i in 0..N_INPUTS {
            let titles: Vec<String> = (0..(N_INPUTS - i) * ROWS_PER_STEP)
                .map(|r| format!("doc {r}"))
                .collect();
            let titles: Vec<&str> = titles.iter().map(String::as_str).collect();
            commit_titles(&st, &titles);
        }

        let superfiles: Vec<Arc<SuperfileEntry>> = st
            .reader()
            .expect("reader")
            .manifest()
            .get_all_superfiles()
            .to_vec();
        assert_eq!(superfiles.len(), N_INPUTS);

        let merged = st
            .merge_superfiles(&superfiles, &no_tombstones())
            .await
            .expect("merge_superfiles should succeed");
        let merged_reader = merged
            .open_reader()
            .expect("merged superfile should have bytes")
            .expect("open reader on merged superfile");

        // Ids are not always contiguous within one commit, so read each
        // input's ids from its own rows.
        let storage = st
            .inner()
            .manifest
            .load_full()
            .options
            .storage
            .clone()
            .expect("storage-backed table");
        let mut expected = Vec::new();
        for entry in &superfiles {
            let (bytes, _) = storage.get(&entry.storage_path()).await.expect("get input");
            let reader = SuperfileReader::open(bytes).expect("open input");
            expected.extend(read_ids(&reader));
        }
        let ids = read_ids(&merged_reader);
        assert_eq!(ids, expected, "merged rows must follow input order");
    }

    /// Ranked BM25 search must survive the k-way compaction merge. Two docs
    /// with the same term frequency and the same document frequency but
    /// different lengths must get *different*, length-normalized scores against
    /// the merged-corpus average document length — the shorter one higher. That
    /// only holds if the merge carried each input's per-doc lengths and token
    /// totals across correctly; a merge that dropped them collapses the
    /// length-normalization table (equal scores, or a panic on an empty table).
    /// `token_match` (unranked) can't see this — it only checks presence — so
    /// this exercises the ranked path through the actual `merge_superfiles`
    /// dispatch + streamed temp-file output, complementing the builder oracle.
    /// A merged superfile replaces its inputs, so it bakes the table-wide
    /// average over everything that remains beside it plus itself — not
    /// its inputs' own average — and carries its own totals for the next
    /// fold. Here commit A (5 + 1 tokens), B (2 tokens), C (10 tokens) are
    /// four documents; merging A and B must declare (6 + 2 + 10) / 4.
    #[tokio::test(flavor = "multi_thread")]
    async fn merge_superfiles_bakes_the_table_wide_average() {
        use crate::superfile::fts::{bm25, reader::ColumnLengthStats};

        let dir = TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let st =
            Supertable::create(default_supertable_options().with_storage(Arc::clone(&storage)))
                .expect("create supertable");
        for titles in [
            &["cat bird elephant giraffe hippo", "dog"][..],
            &["cat dog"][..],
            &["one two three four five six seven eight nine ten"][..],
        ] {
            let mut w = st.writer().expect("writer");
            w.append(&build_title_batch(titles)).expect("append");
            w.commit().expect("commit");
        }

        let reader = st.reader().expect("reader");
        let mut superfiles: Vec<Arc<SuperfileEntry>> =
            reader.manifest().get_all_superfiles().to_vec();
        assert_eq!(superfiles.len(), 3, "three ingest superfiles");
        superfiles.sort_by_key(|sf| sf.id_min);
        let inputs = &superfiles[..2];

        let merged = st
            .merge_superfiles(inputs, &no_tombstones())
            .await
            .expect("merge_superfiles should succeed");
        let merged_reader = merged
            .open_reader()
            .expect("merged superfile should have bytes")
            .expect("open reader on merged superfile");
        let fts = merged_reader.fts().expect("fts index");
        assert_eq!(
            fts.column_length_stats("title").expect("lengths readable"),
            Some(ColumnLengthStats {
                total_tokens: 8,
                n_scored_docs: 3,
            }),
            "the merged file's own totals"
        );
        let declared = fts
            .fts_columns_config()
            .next()
            .expect("title column")
            .avgdl();
        assert_eq!(
            declared,
            bm25::stored_avgdl((6.0 + 2.0 + 10.0) / 4.0),
            "declared average spans the remaining superfile too, not just the inputs"
        );
        assert_ne!(
            declared,
            bm25::stored_avgdl(8.0 / 3.0),
            "not the inputs' own average"
        );
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn merge_superfiles_preserves_bm25_length_normalization() {
        let dir = TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let st =
            Supertable::create(default_supertable_options().with_storage(Arc::clone(&storage)))
                .expect("create supertable");

        // Superfile 1: a short "cat" doc. Superfile 2: a long "cat" doc. Across
        // the merged corpus tf(cat)=1 and df(cat)=2 for both, so the score gap
        // is purely BM25 length normalization against avgdl.
        {
            let mut w = st.writer().expect("writer");
            w.append(&build_title_batch(&["cat", "dog"]))
                .expect("append");
            w.commit().expect("commit");
        }
        {
            let mut w = st.writer().expect("writer");
            w.append(&build_title_batch(&[
                "cat bird elephant giraffe hippo",
                "dog",
            ]))
            .expect("append");
            w.commit().expect("commit");
        }

        let reader = st.reader().expect("reader");
        let mut superfiles: Vec<Arc<SuperfileEntry>> =
            reader.manifest().get_all_superfiles().to_vec();
        assert_eq!(superfiles.len(), 2, "two ingest superfiles");
        // Merge input order fixes the output doc-id layout; order by id_min so
        // the short-cat doc lands at merged doc 0 and the long-cat doc at 2.
        superfiles.sort_by_key(|sf| sf.id_min);

        let merged = st
            .merge_superfiles(&superfiles, &no_tombstones())
            .await
            .expect("merge_superfiles should succeed");
        let merged_reader = merged
            .open_reader()
            .expect("merged superfile should have bytes")
            .expect("open reader on merged superfile");
        assert_eq!(merged_reader.n_docs(), 4);

        let hits = merged_reader
            .bm25_search_pretokenized("title", &["cat"], 10, BoolMode::Or)
            .await
            .expect("ranked bm25 search on the merged superfile");
        assert_eq!(hits.len(), 2, "both 'cat' docs must match after the merge");
        for (doc, score) in &hits {
            assert!(
                score.is_finite() && *score > 0.0,
                "doc {doc} score must be finite and positive, got {score}"
            );
        }
        let score_of = |target: u32| -> f32 {
            hits.iter()
                .find(|(doc, _)| *doc == target)
                .unwrap_or_else(|| panic!("expected a hit for merged doc {target}"))
                .1
        };
        let short = score_of(0); // "cat" (length 1)
        let long = score_of(2); // "cat bird elephant giraffe hippo" (length 5)
        assert!(
            short > long,
            "BM25 length normalization must carry across the merge: \
             short-doc score {short} must exceed long-doc score {long}"
        );
    }

    /// Compaction dispatch: superfiles whose vector column is **not**
    /// IVF-mergeable (an `Fp32` rerank codec) must take the re-index branch
    /// (`build_from_readers_to`), which re-encodes both FTS and vectors — not
    /// the FTS-only k-way merge, which carries no vectors. This guards that
    /// routing: after merging such inputs the merged superfile must still have
    /// a queryable vector index (and its FTS index). If the dispatch had
    /// wrongly picked the FTS merge, `vec()` would be `None` here.
    #[tokio::test(flavor = "multi_thread")]
    async fn merge_superfiles_preserves_vectors_for_non_ivf_mergeable_inputs() {
        const DIM: usize = 16;
        let emb_field = Arc::new(Field::new("item", DataType::Float32, true));
        let schema = Arc::new(Schema::new(vec![
            Field::new("title", DataType::LargeUtf8, false),
            Field::new(
                "emb",
                DataType::FixedSizeList(Arc::clone(&emb_field), DIM as i32),
                false,
            ),
        ]));

        // `default_vector_config` uses RerankCodec::Fp32 — deliberately the
        // non-IVF-mergeable case, so compaction routes to the re-index branch.
        let opts = SupertableOptions::new(
            Arc::clone(&schema),
            vec![FtsConfig::new("title")],
            vec![default_vector_config("emb", 42)],
        )
        .expect("options with an fp32 vector column")
        // One writer thread ⇒ one superfile per commit (deterministic doc-id
        // layout), matching `default_supertable_options`.
        .with_writer_pool(Arc::new(
            ThreadPoolBuilder::new()
                .num_threads(1)
                .build()
                .expect("1-thread writer pool"),
        ));

        let dir = TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let st = Supertable::create(opts.with_storage(Arc::clone(&storage))).expect("create");

        // One-hot vectors so nearest-neighbour is unambiguous. `title` gives the
        // FTS side something to index. `axes` are the hot dimension per row.
        let make_batch = |titles: &[&str], axes: &[usize]| -> RecordBatch {
            let mut flat = vec![0.0f32; titles.len() * DIM];
            for (row, &ax) in axes.iter().enumerate() {
                flat[row * DIM + ax] = 1.0;
            }
            let emb = FixedSizeListArray::try_new(
                Arc::clone(&emb_field),
                DIM as i32,
                Arc::new(Float32Array::from(flat)),
                None,
            )
            .expect("fixed-size-list");
            RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(LargeStringArray::from(titles.to_vec())) as ArrayRef,
                    Arc::new(emb) as ArrayRef,
                ],
            )
            .expect("batch")
        };

        {
            let mut w = st.writer().expect("writer");
            w.append(&make_batch(
                &["alpha", "alpha", "alpha", "alpha"],
                &[0, 1, 2, 3],
            ))
            .expect("append");
            w.commit().expect("commit");
        }
        {
            let mut w = st.writer().expect("writer");
            w.append(&make_batch(
                &["beta", "beta", "beta", "beta"],
                &[4, 5, 6, 7],
            ))
            .expect("append");
            w.commit().expect("commit");
        }

        let reader = st.reader().expect("reader");
        let mut superfiles: Vec<Arc<SuperfileEntry>> =
            reader.manifest().get_all_superfiles().to_vec();
        assert_eq!(superfiles.len(), 2, "two ingest superfiles");
        // Deterministic output doc-id layout: first superfile's rows land at 0..4.
        superfiles.sort_by_key(|sf| sf.id_min);

        let merged = st
            .merge_superfiles(&superfiles, &no_tombstones())
            .await
            .expect("merge_superfiles should succeed");
        let merged_reader = merged
            .open_reader()
            .expect("merged superfile should have bytes")
            .expect("open reader on merged superfile");

        assert_eq!(merged_reader.n_docs(), 8);
        // The re-index branch must preserve BOTH indexes.
        assert!(
            merged_reader.vec().is_some(),
            "vector index must survive the merge (routing must not use the FTS-only path)"
        );
        assert!(
            merged_reader.fts().is_some(),
            "FTS index must survive the merge"
        );

        // Vectors are queryable end to end. Query the exact one-hot of merged
        // doc 0 (first superfile, row 0, axis 0); with a full-cluster nprobe and
        // exact fp32 rerank it must come back as the nearest.
        let mut query = vec![0.0f32; DIM];
        query[0] = 1.0;
        let hits = merged_reader
            .vector_hits_async("emb", &query, 8, VectorSearchOptions::new().with_nprobe(64))
            .await
            .expect("vector search on the merged superfile");
        assert!(!hits.is_empty(), "vector search must return hits");
        assert_eq!(hits[0].0, 0, "nearest to the axis-0 query is merged doc 0");

        // FTS side re-encoded too: every first-superfile doc carries "alpha".
        let fts_hits = merged_reader
            .token_match("title", &["alpha"], BoolMode::And)
            .await
            .expect("token_match on merged superfile")
            .0;
        assert_eq!(fts_hits.len(), 4, "all four 'alpha' docs must match");
    }

    /// Compaction over files that disagree on which columns are indexed:
    /// the table indexed `body` after its first file was written. The
    /// vector merge used to refuse such inputs with an FTS schema mismatch,
    /// so a table that gained an indexed column while it was being written
    /// could never be compacted; the merge now re-analyzes every file's
    /// text and the output carries the table's index.
    #[tokio::test(flavor = "multi_thread")]
    async fn merge_superfiles_reanalyzes_files_written_before_a_column_s_index() {
        const DIM: usize = 16;
        let emb_field = Arc::new(Field::new("item", DataType::Float32, true));
        let emb_type = DataType::FixedSizeList(Arc::clone(&emb_field), DIM as i32);
        let first_schema = Arc::new(Schema::new(vec![
            Field::new("title", DataType::LargeUtf8, false),
            Field::new("emb", emb_type.clone(), false),
        ]));
        // An IVF-mergeable codec, so compaction takes the vector splice.
        let opts = SupertableOptions::new(
            Arc::clone(&first_schema),
            vec![FtsConfig::new("title")],
            vec![default_vector_config("emb", 42).with_rerank_codec(RerankCodec::Sq8Residual)],
        )
        .expect("options with an sq8 vector column")
        .with_writer_pool(Arc::new(
            ThreadPoolBuilder::new()
                .num_threads(1)
                .build()
                .expect("1-thread writer pool"),
        ));
        let dir = TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let st = Supertable::create(opts.with_storage(Arc::clone(&storage))).expect("create");

        // One-hot vectors, one axis per row.
        let emb = |axes: &[usize]| -> ArrayRef {
            let mut flat = vec![0.0f32; axes.len() * DIM];
            for (row, &ax) in axes.iter().enumerate() {
                flat[row * DIM + ax] = 1.0;
            }
            Arc::new(
                FixedSizeListArray::try_new(
                    Arc::clone(&emb_field),
                    DIM as i32,
                    Arc::new(Float32Array::from(flat)),
                    None,
                )
                .expect("fixed-size-list"),
            )
        };
        {
            let batch = RecordBatch::try_new(
                Arc::clone(&first_schema),
                vec![
                    Arc::new(LargeStringArray::from(vec!["alpha one", "alpha two"])) as ArrayRef,
                    emb(&[0, 1]),
                ],
            )
            .expect("batch");
            let mut w = st.writer().expect("writer");
            w.append(&batch).expect("append");
            w.commit().expect("commit");
        }

        // The table gains an indexed column.
        st.apply_schema(
            &SchemaPatch::new(vec![
                FieldPatch::named("body")
                    .with_type(DataType::LargeUtf8)
                    .with_index(ColumnIndex::Fts {
                        analyzer: Default::default(),
                        stopwords: Stopwords::None,
                        stemmer: Stemmer::None,
                        positions: false,
                        stored: true,
                        bm25: Bm25Params::STANDARD,
                    }),
            ]),
            None,
        )
        .expect("add an indexed column");
        {
            let second_schema = Arc::new(Schema::new(vec![
                Field::new("title", DataType::LargeUtf8, false),
                Field::new("emb", emb_type.clone(), false),
                Field::new("body", DataType::LargeUtf8, true),
            ]));
            let batch = RecordBatch::try_new(
                second_schema,
                vec![
                    Arc::new(LargeStringArray::from(vec!["beta one", "beta two"])) as ArrayRef,
                    emb(&[2, 3]),
                    Arc::new(LargeStringArray::from(vec!["fresh text", "fresh words"])) as ArrayRef,
                ],
            )
            .expect("batch");
            let mut w = st.writer().expect("writer");
            w.append(&batch).expect("append");
            w.commit().expect("commit");
        }

        let reader = st.reader().expect("reader");
        let mut superfiles: Vec<Arc<SuperfileEntry>> =
            reader.manifest().get_all_superfiles().to_vec();
        assert_eq!(superfiles.len(), 2, "two ingest superfiles");
        superfiles.sort_by_key(|sf| sf.id_min);

        let merged = st
            .merge_superfiles(&superfiles, &no_tombstones())
            .await
            .expect("a merge over files that disagree on the indexed columns");
        let merged_reader = merged
            .open_reader()
            .expect("merged superfile should have bytes")
            .expect("open reader on merged superfile");
        assert_eq!(merged_reader.n_docs(), 4);
        let fts = merged_reader.fts().expect("fts index");
        assert_eq!(fts.fts_columns().collect::<Vec<_>>(), vec!["title", "body"]);
        let hits = merged_reader
            .token_match("body", &["fresh"], BoolMode::And)
            .await
            .expect("token_match body")
            .0;
        assert_eq!(hits.len(), 2, "the second file's body postings");
        let hits = merged_reader
            .token_match("title", &["alpha"], BoolMode::And)
            .await
            .expect("token_match title")
            .0;
        assert_eq!(hits.len(), 2, "the first file's title postings");
        assert!(
            merged_reader.vec().is_some(),
            "the vector index survives the merge"
        );
    }

    /// A merge charges the buffers it holds to the connection memory budget
    /// but is never refused by it, and gives them all back when it ends.
    ///
    /// Refusing would fail a pass on a machine with the memory to spare,
    /// which is why the host, not the budget, bounds a merge; counting it
    /// lets search and ingest see the memory it holds.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_merge_is_charged_to_the_connection_budget_but_never_refused() {
        let dir = TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));

        // Written under a normal budget: ingest draws from the same one, so a
        // tight limit here would starve the setup appends too.
        let st =
            Supertable::create(default_supertable_options().with_storage(Arc::clone(&storage)))
                .expect("create supertable");
        for titles in [["first doc", "second doc"], ["third doc", "fourth doc"]] {
            let mut w = st.writer().expect("writer");
            w.append(&build_title_batch(&titles)).expect("append");
            w.commit().expect("commit");
        }

        // Reopened with a budget that cannot admit a single byte.
        let budget = ConnectionMemoryBudget::with_limit(1);
        let mut opts = default_supertable_options().with_storage(Arc::clone(&storage));
        opts.connection_memory_budget = Arc::clone(&budget);
        let st = Supertable::create(opts).expect("reopen supertable");

        let reader = st.reader().expect("reader");
        let superfiles: Vec<Arc<SuperfileEntry>> = reader.manifest().get_all_superfiles().to_vec();
        let (before, peak_before) = (budget.used(), budget.peak());
        st.merge_superfiles(&superfiles, &no_tombstones())
            .await
            .expect("a merge is never refused by the budget");
        assert!(
            budget.peak() > peak_before,
            "the merge charged what it held"
        );
        assert_eq!(budget.used(), before, "and gave it all back");
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn merge_superfiles_single_superfile() {
        let dir = TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let st =
            Supertable::create(default_supertable_options().with_storage(Arc::clone(&storage)))
                .expect("create supertable");

        // Create a single superfile
        {
            let mut w = st.writer().expect("writer");
            let batch = build_title_batch(&["only doc", "second doc"]);
            w.append(&batch).expect("append");
            w.commit().expect("commit");
        }

        let reader = st.reader().expect("reader");
        let superfiles: Vec<Arc<SuperfileEntry>> = reader
            .manifest()
            .get_all_superfiles()
            .iter()
            .take(1)
            .cloned()
            .collect();

        assert_eq!(superfiles.len(), 1, "should have 1 superfile");

        // Merging a single superfile should succeed
        let merged_superfile = st
            .merge_superfiles(&superfiles, &no_tombstones())
            .await
            .expect("merge_superfiles should succeed");

        // Verify merged superfile stats
        assert_eq!(
            merged_superfile.entry.n_docs, 2,
            "merged superfile should have 2 documents"
        );

        let source_id_min = superfiles
            .iter()
            .map(|sf| sf.id_min)
            .min()
            .unwrap_or(i128::MAX);
        let source_id_max = superfiles
            .iter()
            .map(|sf| sf.id_max)
            .max()
            .unwrap_or(i128::MIN);
        assert_eq!(merged_superfile.entry.id_min, source_id_min);
        assert_eq!(merged_superfile.entry.id_max, source_id_max);

        // Verify no data loss by querying the merged reader
        let merged_reader = merged_superfile
            .open_reader()
            .expect("merged superfile should have bytes")
            .expect("open reader on merged superfile");

        assert_eq!(merged_reader.n_docs(), 2, "reader should report 2 docs");

        let only_hits = merged_reader
            .token_match("title", &["only"], BoolMode::And)
            .await
            .expect("token_match for 'only'")
            .0;
        assert_eq!(
            only_hits.len(),
            1,
            "should find exactly 1 doc matching 'only'"
        );

        let second_hits = merged_reader
            .token_match("title", &["second"], BoolMode::And)
            .await
            .expect("token_match for 'second'")
            .0;
        assert_eq!(
            second_hits.len(),
            1,
            "should find exactly 1 doc matching 'second'"
        );
    }

    /// An in-memory supertable (no storage, no tombstone cache) takes
    /// the empty-sidecar-map fallback arm in `compact_async`: it still
    /// builds per-superfile stats and runs `select`, and with a single
    /// committed superfile `select` finds nothing to do, so the call
    /// returns `Ok(())` without touching storage.
    #[tokio::test(flavor = "multi_thread")]
    async fn compact_in_memory_table_takes_empty_sidecar_fallback() {
        let st =
            Supertable::create(default_supertable_options()).expect("create in-memory supertable");
        {
            let mut w = st.writer().expect("writer");
            w.append(&build_title_batch(&["alpha first", "alpha second"]))
                .expect("append");
            w.commit().expect("commit");
        }
        let before = st.manifest_id();
        st.compact_async(&small_compact_cfg())
            .await
            .expect("in-memory compact is a no-op, not an error");
        assert_eq!(
            st.manifest_id(),
            before,
            "single superfile yields no compaction job"
        );
    }

    // ─── Helpers shared by the end-to-end compact() tests ─────────────────

    /// Inputs with no tombstone sidecars at all, which is every merge fixture
    /// that never deletes. Named rather than inlined so a merge test that
    /// DOES tombstone cannot pass an empty map by accident.
    fn no_tombstones() -> HashMap<Uuid, Arc<RoaringBitmap>> {
        HashMap::new()
    }

    fn local_storage(dir: &TempDir) -> Arc<dyn StorageProvider> {
        Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"))
    }

    fn make_st(dir: &TempDir) -> Supertable {
        Supertable::create(default_supertable_options().with_storage(local_storage(dir)))
            .expect("create supertable")
    }

    /// A table over a local directory with its own disk cache beside it,
    /// so commits and compactions warm the cache.
    fn table_with_disk_cache(
        dir: &TempDir,
    ) -> (Supertable, Arc<dyn StorageProvider>, Arc<DiskCacheStore>) {
        table_with_disk_cache_from(dir, default_supertable_options())
    }

    /// [`table_with_disk_cache`] for a table made with `options`.
    fn table_with_disk_cache_from(
        dir: &TempDir,
        options: SupertableOptions,
    ) -> (Supertable, Arc<dyn StorageProvider>, Arc<DiskCacheStore>) {
        let storage: Arc<dyn StorageProvider> = local_storage(dir);
        let cache = DiskCacheStore::new_unpinned(
            Arc::clone(&storage),
            DiskCacheConfig {
                cache_root: dir.path().join("disk-cache"),
                mmap_cold_threshold_secs: 0,
                eviction: Box::new(LruPolicy::new()),
                ..Default::default()
            },
        )
        .expect("disk cache");
        let st = Supertable::create(
            options
                .with_storage(Arc::clone(&storage))
                .with_disk_cache(Arc::clone(&cache)),
        )
        .expect("create supertable");
        (st, storage, cache)
    }

    /// Wait for compaction's warm of `uri` to land in `cache`.
    async fn wait_until_cached(cache: &DiskCacheStore, uri: &SuperfileUri) {
        let deadline = Instant::now() + WARM_LANDS_WITHIN;
        while !cache.is_cached(uri) {
            assert!(
                Instant::now() < deadline,
                "compaction's warm of {uri:?} never landed in the disk cache"
            );
            time::sleep(WARM_POLL).await;
        }
    }

    /// Open the table already written at `dir`.
    fn open_st(dir: &TempDir) -> Supertable {
        Supertable::open(default_supertable_options().with_storage(local_storage(dir)))
            .expect("open supertable")
    }

    /// Compact config designed to trigger on tiny test superfiles.
    /// target = 1 MiB, fill floor = 1 % → min_output_bytes ≈ 10 KiB.
    /// Individual files must be < 10 KiB to be candidates; their
    /// combined live_bytes must reach 10 KiB for a job to be emitted.
    fn small_compact_cfg() -> CompactionSettings {
        CompactionSettings {
            target_superfile_size_mb: 1,
            min_fill_percent: 1,
            ..CompactionSettings::default()
        }
    }

    /// Jobs of the given document counts, as the planner would hand them
    /// to the runner.
    fn jobs_of(docs: &[u64]) -> Vec<CompactionJob> {
        docs.iter()
            .map(|&live_docs| CompactionJob {
                live_docs,
                ..CompactionJob::default()
            })
            .collect()
    }

    #[test]
    fn admittable_merges_is_bounded_by_memory_then_by_concurrency_and_jobs() {
        // Twenty 1 GiB-output jobs on a host with 100 GiB free: the reserve
        // leaves 60 GiB, each indexed job is charged inputs + output + rows,
        // so about 29 would fit; concurrency 180 and the job count bound it
        // to 20, and the pool is cut over 20, not 180.
        let jobs: Vec<CompactionJob> = (0..20)
            .map(|_| CompactionJob {
                partition_key: Vec::new(),
                inputs: Vec::new(),
                estimated_output_bytes: 1 << 30,
                input_bytes: 1 << 30,
                live_docs: 1_000_000,
                input_live_docs: Vec::new(),
                input_rows: None,
                merge_input_mb: None,
            })
            .collect();
        let gib = 1u64 << 30;
        assert_eq!(
            admittable_merges(180, &jobs, &INDEXED, Some((100 * gib, 128 * gib))),
            20
        );
        // Less memory than the jobs want: memory sets the width.
        assert_eq!(
            admittable_merges(180, &jobs, &INDEXED, Some((10 * gib, 128 * gib))),
            2
        );
        // Unreadable memory never throttles the cut.
        assert_eq!(admittable_merges(180, &jobs, &INDEXED, None), 20);
        assert_eq!(admittable_merges(8, &jobs, &INDEXED, None), 8);
        // Nothing fits at all still runs one merge at a time.
        assert_eq!(
            admittable_merges(180, &jobs, &INDEXED, Some((gib, 128 * gib))),
            1
        );
    }

    #[test]
    fn a_merge_pool_shares_the_maintenance_width_among_the_merges_that_run() {
        // One job takes the whole pool, whatever the configured width.
        assert_eq!(merge_pool_widths(10, 10, &jobs_of(&[5])), vec![10]);
        assert_eq!(merge_pool_widths(10, 10, &jobs_of(&[5, 5])), vec![5, 5]);
        // Jobs that run at once share the width by documents, adding up
        // to the width exactly, largest remainders first.
        assert_eq!(
            merge_pool_widths(8, 8, &jobs_of(&[1_850, 1_650, 1_530])),
            vec![3, 3, 2]
        );
        assert_eq!(merge_pool_widths(8, 8, &jobs_of(&[7, 1])), vec![7, 1]);
        // A tiny job still gets a thread, out of the largest's share, and
        // the widths still add up to the pool.
        assert_eq!(merge_pool_widths(4, 4, &jobs_of(&[1_000, 1])), vec![3, 1]);
        assert_eq!(
            merge_pool_widths(5, 8, &jobs_of(&[1_000, 1, 1, 1])),
            vec![2, 1, 1, 1]
        );
        assert_eq!(
            merge_pool_widths(4, 8, &jobs_of(&[100, 1, 1])),
            vec![2, 1, 1]
        );
        // Jobs that report no documents take the even share.
        assert_eq!(merge_pool_widths(8, 8, &jobs_of(&[0, 0])), vec![4, 4]);
        // Whatever the shares, the widths of a pass that runs at once add
        // up to the pool when it has a thread for every merge.
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        for threads in 2..=64usize {
            for n_jobs in 2..=threads.min(12) {
                let docs: Vec<u64> = (0..n_jobs)
                    .map(|_| {
                        seed ^= seed << 13;
                        seed ^= seed >> 7;
                        seed ^= seed << 17;
                        seed % 10_000
                    })
                    .collect();
                let widths = merge_pool_widths(threads, 64, &jobs_of(&docs));
                assert!(widths.iter().all(|&w| w >= 1), "{threads} {docs:?}");
                assert_eq!(
                    widths.iter().sum::<usize>(),
                    threads,
                    "{threads} threads over {docs:?}: {widths:?}"
                );
            }
        }
        // More jobs than can run at once take the even share, rounded
        // down, so the merges in flight never exceed the pool together.
        assert_eq!(
            merge_pool_widths(88, 60, &jobs_of(&[1; 1_000])),
            vec![1; 1_000]
        );
        assert_eq!(
            merge_pool_widths(88, 32, &jobs_of(&[1; 1_000])),
            vec![2; 1_000]
        );
        // Never fewer than one, and more jobs than threads get one each.
        assert_eq!(
            merge_pool_widths(4, 16, &jobs_of(&[1; 1_000])),
            vec![1; 1_000]
        );
        assert_eq!(
            merge_pool_widths(4, 16, &jobs_of(&[9, 9, 9, 9, 9])),
            vec![1; 5]
        );
        assert_eq!(merge_pool_widths(4, 16, &jobs_of(&[])), Vec::<usize>::new());
    }

    fn commit_titles(st: &Supertable, titles: &[&str]) {
        let mut w = st.writer().expect("writer");
        w.append(&build_title_batch(titles)).expect("append");
        w.commit().expect("commit");
    }

    /// Ten small commits: enough for `small_compact_cfg` to plan a merge.
    fn commit_ten_small_files(st: &Supertable) {
        for i in 0..10 {
            commit_titles(st, &[&format!("doc {i} first"), &format!("doc {i} second")]);
        }
    }

    fn superfile_count(st: &Supertable) -> usize {
        st.inner().manifest.load().get_all_superfiles().len()
    }

    /// An optimize to a directory on this host with a disk cache attached
    /// writes each output once: the storage copy and the cache copy are
    /// links to the file the merge sealed.
    #[cfg(unix)]
    #[tokio::test(flavor = "multi_thread")]
    async fn compact_links_its_outputs_into_storage_and_the_cache() {
        // The sealed file lives under the configured scratch root; storage
        // and cache go beside it so the links are on one filesystem.
        let dir = TempDir::new_in(scratch_root()).expect("tempdir under the scratch root");
        let (st, storage, cache) = table_with_disk_cache(&dir);
        commit_ten_small_files(&st);
        let before = superfile_count(&st);
        st.compact_async(&small_compact_cfg())
            .await
            .expect("compact");
        assert!(superfile_count(&st) < before, "the pass merged");
        let manifest = st.inner().manifest.load();
        let entries = manifest.get_all_superfiles();
        for entry in entries {
            wait_until_cached(&cache, &entry.uri).await;
        }
        assert_cache_copies_are_links(storage.as_ref(), &cache, entries.iter().map(Arc::as_ref));
    }

    /// A merge on a table with a disk cache makes its temporary files in
    /// the cache's scratch folder and leaves none behind.
    #[cfg(unix)]
    #[tokio::test(flavor = "multi_thread")]
    async fn compact_keeps_its_temporary_files_with_its_table() {
        let dir = TempDir::new().expect("tempdir");
        // No term index, whose build spills to the same folder.
        let (st, _storage, _cache) =
            table_with_disk_cache_from(&dir, default_supertable_options().with_term_index(false));
        commit_ten_small_files(&st);
        let before = superfile_count(&st);
        let scratch = st.inner().options.scratch_dir();
        assert!(scratch.starts_with(dir.path()));
        // A file made in a directory moves the directory's modification time.
        File::open(&scratch)
            .and_then(|d| d.set_modified(UNIX_EPOCH))
            .expect("backdate the scratch folder");

        st.compact_async(&small_compact_cfg())
            .await
            .expect("compact");
        assert!(superfile_count(&st) < before, "the pass merged");

        let modified = fs::metadata(&scratch)
            .and_then(|m| m.modified())
            .expect("modification time");
        assert!(modified > UNIX_EPOCH, "the merge's files were made there");
        // The merged file goes once the cache warm lets its bytes go.
        let deadline = Instant::now() + WARM_LANDS_WITHIN;
        while fs::read_dir(&scratch).expect("read scratch").count() > 0 {
            assert!(Instant::now() < deadline, "a file is left behind");
            time::sleep(WARM_POLL).await;
        }
    }

    /// Size of the scratch disk in the disk check tests.
    const DISK_BYTES: u64 = 1_000;
    /// Free bytes of a scratch disk under the reserve a drain leaves.
    const NEARLY_FULL_FREE: u64 = 49;
    /// Free bytes of a scratch disk well above that reserve.
    const HALF_FREE: u64 = DISK_BYTES / 2;

    /// A merge runs when the scratch disk has its temp files' bytes free,
    /// on a disk under the reserve too, so one that needs nothing always
    /// runs. One that needs more is skipped for the pass, not failed.
    #[test]
    fn a_merge_runs_when_the_scratch_disk_has_room_for_its_temp_files() {
        assert!(
            !scratch_disk_fits(NEARLY_FULL_FREE, DISK_BYTES, 0),
            "under the reserve"
        );
        for (free, needed) in [
            (NEARLY_FULL_FREE, 0),
            (NEARLY_FULL_FREE, NEARLY_FULL_FREE),
            (HALF_FREE, 0),
            (HALF_FREE, HALF_FREE),
        ] {
            assert!(
                check_scratch_disk_holds(Some((free, DISK_BYTES)), needed).is_ok(),
                "{needed} bytes with {free} free"
            );
        }
        for free in [NEARLY_FULL_FREE, HALF_FREE] {
            let err = check_scratch_disk_holds(Some((free, DISK_BYTES)), free + 1)
                .expect_err("more than is free");
            assert!(matches!(err, BuildError::ScratchFull(_)), "{err}");
        }
        assert!(
            check_scratch_disk_holds(None, u64::MAX).is_ok(),
            "an unread disk"
        );
    }

    /// A merge's temp files are charged to its table's disk budget before
    /// it writes, and the charge follows the output: its size once the
    /// output is written, and nothing once the cache has taken the output
    /// over, which then counts it once.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_merge_charges_its_temp_files_until_the_cache_takes_its_output() {
        let dir = TempDir::new().expect("tempdir");
        let (st, _storage, cache) = table_with_disk_cache(&dir);
        commit_ten_small_files(&st);
        let inputs = st.inner().manifest.load().get_all_superfiles().to_vec();
        let input_bytes: u64 = inputs
            .iter()
            .filter_map(|entry| entry.subsection_offsets.as_ref())
            .map(|offsets| offsets.total_size)
            .sum();
        assert_eq!(cache.stats().scratch_bytes, 0);

        let prepared = st
            .prepare_compaction_job(
                CompactionJob {
                    inputs: inputs.iter().map(|entry| entry.superfile_id).collect(),
                    estimated_output_bytes: input_bytes,
                    ..CompactionJob::default()
                },
                DEFAULT_STALE_SEAL_TIMEOUT,
            )
            .await
            .expect("prepare");
        let (uri, output_bytes) = prepared
            .bytes_for_cache
            .as_ref()
            .map(|(uri, bytes)| (*uri, bytes.len() as u64))
            .expect("an output for the cache");
        assert_eq!(
            cache.stats().scratch_bytes,
            output_bytes,
            "a merged output waiting for its commit is charged at its size"
        );
        cache.assert_budget_consistent();

        // The rest of the budget is taken, so the output fits the cache
        // without an eviction only in the room its own charge gives back.
        let before = cache.stats();
        let rest = cache
            .reserve(before.budget_bytes - before.current_bytes)
            .await
            .expect("the rest of the budget");
        st.commit_compaction_batch(vec![prepared])
            .await
            .expect("commit");
        wait_until_cached(&cache, &uri).await;
        let after = cache.stats();
        assert_eq!(after.n_evictions, before.n_evictions, "counted once");
        assert_eq!(after.scratch_bytes, 0, "the charge was given back");
        drop(rest);
        assert_eq!(cache.stats().current_bytes, before.current_bytes);
        cache.assert_budget_consistent();
    }

    /// A merge with no room for its temp files in the table's disk budget
    /// is skipped for the pass: the pass succeeds, the inputs stay listed
    /// and unsealed, and a later pass with room merges them.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_merge_with_no_room_for_its_temp_files_waits_for_a_later_pass() {
        let dir = TempDir::new().expect("tempdir");
        let (st, storage, cache) = table_with_disk_cache(&dir);
        commit_ten_small_files(&st);
        let before = listed_ids(&st);

        // Other temp files hold the whole share of the budget.
        let mut others = cache.scratch_charge();
        others
            .grow(cache.scratch_room())
            .await
            .expect("the whole share");
        let evictions = cache.stats().n_evictions;
        st.compact_async(&small_compact_cfg())
            .await
            .expect("a pass with no room is not a failed pass");
        assert_eq!(listed_ids(&st), before, "nothing was merged");
        let wal_store = WalStore::new(storage);
        for id in &before {
            assert!(!is_sealed(&wal_store, *id).await, "{id} must be unsealed");
        }
        let stats = cache.stats();
        assert_eq!(stats.scratch_bytes, others.bytes(), "nothing was charged");
        assert_eq!(stats.n_evictions, evictions, "nothing was evicted");

        drop(others);
        st.compact_async(&small_compact_cfg())
            .await
            .expect("compact");
        assert!(superfile_count(&st) < before.len(), "the later pass merged");
    }

    /// A merge whose temp files need more than the scratch disk has free is
    /// skipped for the pass, like one with no room in the disk budget: the
    /// pass succeeds, its inputs stay listed and unsealed, and a merge that
    /// fits still runs.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_merge_the_scratch_disk_cannot_hold_is_skipped_for_the_pass() {
        let dir = TempDir::new().expect("tempdir");
        let (st, storage, _cache) = table_with_disk_cache(&dir);
        for term in ["alpha", "bravo", "charlie", "delta"] {
            commit_titles(&st, &[&format!("{term} first"), &format!("{term} second")]);
        }
        let live = listed_ids(&st);
        let (free, _) = disk_space(&st.inner().options.scratch_dir()).expect("disk space");

        let too_big = CompactionJob {
            inputs: vec![live[0], live[1]],
            estimated_output_bytes: free,
            ..CompactionJob::default()
        };
        let fits = CompactionJob {
            inputs: vec![live[2], live[3]],
            ..CompactionJob::default()
        };
        let dropped = st
            .run_compaction_jobs(vec![too_big, fits], DEFAULT_STALE_SEAL_TIMEOUT, 1)
            .await
            .expect("a merge the disk cannot hold is not a failed pass");
        assert_eq!(dropped, 1, "the merge that does not fit");

        let after = listed_ids(&st);
        assert!(
            after.contains(&live[0]) && after.contains(&live[1]),
            "not merged"
        );
        assert!(
            !after.contains(&live[2]) && !after.contains(&live[3]),
            "merged"
        );
        let wal_store = WalStore::new(storage);
        for id in &live[..2] {
            assert!(!is_sealed(&wal_store, *id).await, "{id} must be unsealed");
        }
    }

    /// A compaction that fails does not stop optimize's gc: the inputs an
    /// earlier pass replaced are still deleted, and the failure is still
    /// returned.
    #[tokio::test(flavor = "multi_thread")]
    async fn optimize_runs_gc_when_compaction_fails() {
        let dir = TempDir::new().expect("tempdir");
        let st = make_st(&dir);
        let storage = local_storage(&dir);
        commit_ten_small_files(&st);
        st.compact_async(&small_compact_cfg())
            .await
            .expect("compact");
        let data_objects = |storage: Arc<dyn StorageProvider>| async move {
            storage
                .list_with_prefix_metadata("data")
                .await
                .expect("list data/")
                .len()
        };
        assert!(
            data_objects(Arc::clone(&storage)).await > superfile_count(&st),
            "the merged inputs wait for gc"
        );

        // Another compaction holds the slot, so this one fails.
        st.inner()
            .compaction_outstanding
            .store(true, Ordering::Release);
        let opts = OptimizeOptions::compact(small_compact_cfg())
            .with_gc(GcSettings::default().with_safety_gap(Duration::ZERO));
        let (st, optimized) = task::spawn_blocking(move || {
            let optimized = st.optimize(&opts);
            (st, optimized)
        })
        .await
        .expect("join");
        assert!(
            matches!(optimized, Err(OptimizeError::AlreadyRunning)),
            "{optimized:?}"
        );
        assert_eq!(
            data_objects(storage).await,
            superfile_count(&st),
            "gc deleted the replaced inputs"
        );
        st.inner()
            .compaction_outstanding
            .store(false, Ordering::Release);
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn compact_skips_merging_when_the_step_is_off() {
        let dir = TempDir::new().expect("tempdir");
        let st = make_st(&dir);
        commit_ten_small_files(&st);
        let before = superfile_count(&st);

        let cfg = CompactionSettings {
            steps: CompactionSteps {
                merge_superfiles: false,
                ..CompactionSteps::default()
            },
            ..small_compact_cfg()
        };
        st.compact_async(&cfg).await.expect("compact");
        assert_eq!(superfile_count(&st), before, "nothing should merge");

        st.compact_async(&small_compact_cfg())
            .await
            .expect("compact");
        assert!(superfile_count(&st) < before, "default steps should merge");
    }

    /// An input another compactor holds is left to it. The seal is on a
    /// superfile that never had a tombstone, so the manifest lists no
    /// sidecar for it: the plan has to read the seal from storage to know.
    /// The pass merges what it can around the held input and succeeds, and
    /// once the seal is older than the stale threshold the next pass takes
    /// the input over.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_pass_leaves_an_input_another_compactor_holds() {
        let dir = TempDir::new().expect("tempdir");
        let st = make_st(&dir);
        commit_ten_small_files(&st);
        let held = *listed_ids(&st).last().expect("ten superfiles");
        let foreign_cid = Uuid::new_v4();
        tombstones_admin::seal(
            &wal_store_for(&st),
            held,
            foreign_cid,
            Utc::now(),
            DEFAULT_STALE_SEAL_TIMEOUT,
        )
        .await
        .expect("seal as a foreign compaction");

        st.compact_async(&small_compact_cfg())
            .await
            .expect("the pass succeeds around the held input");
        let after = listed_ids(&st);
        assert!(after.len() < 10, "the free inputs merged");
        assert!(
            after.contains(&held),
            "the held input was left to its holder"
        );

        // Past the threshold the seal is abandoned and the input is fair
        // game. Two files are left, too few bytes for the size trigger, so
        // the count trigger is what plans the merge.
        let cfg = CompactionSettings {
            stale_seal_timeout_ms: 0,
            min_superfiles_for_merge: 2,
            ..small_compact_cfg()
        };
        st.compact_async(&cfg).await.expect("the second pass");
        assert!(
            !listed_ids(&st).contains(&held),
            "a stale seal no longer holds the input"
        );
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn optimize_skips_compaction_when_the_step_is_off() {
        let dir = TempDir::new().expect("tempdir");
        let st = make_st(&dir);
        commit_ten_small_files(&st);
        let before = superfile_count(&st);

        let steps = OptimizeSteps {
            compact: false,
            ..OptimizeSteps::default()
        };
        let opts = OptimizeOptions::compact(small_compact_cfg()).with_steps(steps);
        let st = task::spawn_blocking(move || {
            st.optimize(&opts).expect("optimize");
            st
        })
        .await
        .expect("join");
        assert_eq!(superfile_count(&st), before, "nothing should merge");
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn compact_rejects_concurrent_call_while_slot_held() {
        let dir = TempDir::new().expect("tempdir");
        let st = make_st(&dir);

        // Manually set the slot as if a compaction is running.
        st.inner()
            .compaction_outstanding
            .store(true, Ordering::Release);

        let err = st
            .compact_async(&small_compact_cfg())
            .await
            .expect_err("must reject while slot held");

        assert!(
            matches!(err, CompactionError::AlreadyCompacting),
            "expected AlreadyCompacting, got {err:?}"
        );

        // Release so the supertable is clean for drop.
        st.inner()
            .compaction_outstanding
            .store(false, Ordering::Release);
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn compact_slot_released_after_completion() {
        let dir = TempDir::new().expect("tempdir");
        let st = make_st(&dir);

        commit_titles(&st, &["alpha first", "alpha second"]);

        st.compact_async(&small_compact_cfg())
            .await
            .expect("first compact");

        // Slot must be released so a second call succeeds.
        st.compact_async(&small_compact_cfg())
            .await
            .expect("second compact after slot release");
    }

    // OCC retry tests
    #[tokio::test(flavor = "multi_thread")]
    async fn compact_succeeds_when_concurrent_writer_commits_during_compaction() {
        let dir = TempDir::new().expect("tempdir");
        let st = make_st(&dir);

        // Enough superfiles to trigger a compaction job.
        for title in &[
            ["alpha first", "alpha second"],
            ["bravo first", "bravo second"],
            ["charlie first", "charlie second"],
            ["delta first", "delta second"],
            ["echo first", "echo second"],
            ["foxtrot first", "foxtrot second"],
            ["golf first", "golf second"],
            ["hotel first", "hotel second"],
            ["india first", "india second"],
            ["juliet first", "juliet second"],
        ] {
            commit_titles(&st, title);
        }

        let before_docs = st.reader().expect("reader").n_docs_total();
        let st2 = st.clone();

        // Race a writer commit against compaction. The compactor will
        // hit WriteContentionExhausted on its first pointer CAS attempt
        // (or succeed before the writer — either way both must succeed).
        let writer_handle = task::spawn_blocking(move || {
            commit_titles(&st2, &["kilo first", "kilo second"]);
        });

        st.compact_async(&small_compact_cfg())
            .await
            .expect("compact must succeed despite concurrent writer");

        writer_handle.await.expect("writer task");

        // All docs from both paths must be visible after refresh.
        st.refresh().await.expect("refresh");
        let after_docs = st.reader().expect("reader").n_docs_total();
        assert_eq!(
            after_docs,
            before_docs + 2,
            "writer's 2 docs must survive alongside compacted data"
        );
    }

    /// Ten small commits, one superfile each, that `small_compact_cfg` merges
    /// into one job.
    fn commit_mergeable_superfiles(st: &Supertable) {
        for titles in &[
            ["alpha first", "alpha second"],
            ["bravo first", "bravo second"],
            ["charlie first", "charlie second"],
            ["delta first", "delta second"],
            ["echo first", "echo second"],
            ["foxtrot first", "foxtrot second"],
            ["golf first", "golf second"],
            ["hotel first", "hotel second"],
            ["india first", "india second"],
            ["juliet first", "juliet second"],
        ] {
            commit_titles(st, titles);
        }
    }

    /// Assert the manifest lists each superfile once and each of `rows` once,
    /// and nothing else. Returns the listed superfile ids.
    async fn assert_listed_once(st: &Supertable, rows: &HashSet<i128>) -> Vec<Uuid> {
        let listed: Vec<Uuid> = st
            .inner()
            .manifest
            .load_full()
            .get_all_superfiles()
            .iter()
            .map(|e| e.superfile_id)
            .collect();
        assert_eq!(
            listed.iter().collect::<HashSet<_>>().len(),
            listed.len(),
            "no superfile is listed twice: {listed:?}"
        );
        let ids = listed_row_ids(st).await;
        let distinct: HashSet<i128> = ids.iter().copied().collect();
        assert_eq!(ids.len(), distinct.len(), "every row id appears once");
        assert_eq!(&distinct, rows, "no row was lost or added");
        listed
    }

    /// Publish a successor manifest listing the table's first superfile a
    /// second time, as an append committed twice left it: same id and uri, a
    /// later `birth_version`. Returns that superfile's id.
    async fn list_first_superfile_twice(st: &Supertable) -> Uuid {
        let inner = st.inner();
        let storage = inner.options.storage.clone().expect("storage-backed table");
        let current = inner.manifest.load_full();
        let first = Arc::clone(&current.get_all_superfiles()[0]);
        // `update` stamps the partition key, so the copy arrives unstamped.
        let again = Arc::new(SuperfileEntry {
            physical_schema: None,
            partition_key: Vec::new(),
            ..(*first).clone()
        });
        let (successor, parts) = current
            .update_admitting_duplicates(&[again])
            .await
            .expect("successor listing the superfile twice");
        let prev_etag = get_current_manifest_etag(&storage, Arc::clone(&current))
            .await
            .expect("pointer etag");
        let encoded: Vec<(String, Bytes)> = parts.iter().flat_map(|p| p.objects()).collect();
        successor
            .write(storage.as_ref(), prev_etag.as_deref(), &encoded)
            .await
            .expect("publish");
        st.refresh().await.expect("refresh");
        first.superfile_id
    }

    /// Row ids of every superfile the manifest lists, read from storage. A
    /// superfile listed twice contributes its ids twice.
    async fn listed_row_ids(st: &Supertable) -> Vec<i128> {
        let inner = st.inner();
        let storage = inner.options.storage.clone().expect("storage-backed table");
        let mut ids = Vec::new();
        for entry in inner.manifest.load_full().get_all_superfiles() {
            let (bytes, _) = storage
                .get(&entry.storage_path())
                .await
                .expect("superfile bytes");
            ids.extend(read_ids(
                &SuperfileReader::open(bytes).expect("open superfile"),
            ));
        }
        ids
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn compact_repairs_a_superfile_listed_twice() {
        // An append committed twice left one superfile listed at two birth
        // versions.
        //  - every read sees that superfile's rows twice.
        //  - compaction plans it once, so the merge reads its rows once.
        //  - the commit removes it by id, which drops both copies.
        // One pass leaves no superfile listed twice and every row id once.
        let dir = TempDir::new().expect("tempdir");
        let st = make_st(&dir);
        commit_mergeable_superfiles(&st);
        let twice = list_first_superfile_twice(&st).await;

        let before = listed_row_ids(&st).await;
        let distinct: HashSet<i128> = before.iter().copied().collect();
        assert!(
            distinct.len() < before.len(),
            "guard: the fixture lists some rows twice"
        );

        st.compact_async(&small_compact_cfg())
            .await
            .expect("compact a manifest listing a superfile twice");

        let listed = assert_listed_once(&st, &distinct).await;
        assert!(
            !listed.contains(&twice),
            "the merge replaced the superfile listed twice: {listed:?}"
        );
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn compact_whose_pointer_response_is_lost_lists_the_merge_once() {
        // The merge's pointer PUT lands, but its response is lost.
        //  - the storage client re-issues the PUT, which fails its etag check
        //    against the merge's own write.
        //  - the compaction sees a lost race. Its inputs are gone because the
        //    merge replaced them, so it stops instead of committing again, and
        //    reports an error although the merge is published.
        // Whatever it returns, the table lists the merged superfile once and
        // each row once, with retries left and on the last attempt.
        let retry_budgets = [1, default_supertable_options().max_commit_retries];
        for max_commit_retries in retry_budgets {
            let dir = TempDir::new().expect("tempdir");
            let local: Arc<dyn StorageProvider> =
                Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
            let faults = FaultStorage::wrap(local);
            let storage: Arc<dyn StorageProvider> = Arc::<FaultStorage>::clone(&faults);
            let st = Supertable::create(
                default_supertable_options()
                    .with_storage(storage)
                    .with_max_commit_retries(max_commit_retries),
            )
            .expect("create supertable");
            commit_mergeable_superfiles(&st);
            let rows: HashSet<i128> = listed_row_ids(&st).await.into_iter().collect();

            faults.fail_with(
                FaultKind::ResponseLost,
                FaultOp::PutIfMatch,
                POINTER_PATH,
                1,
            );
            // An error here is expected: the published merge looks like lost inputs.
            let _ = st.compact_async(&small_compact_cfg()).await;
            assert_eq!(faults.fired(), 1, "the pointer response was lost once");

            st.refresh().await.expect("refresh");
            let listed = assert_listed_once(&st, &rows).await;
            assert_eq!(listed.len(), 1, "one merged superfile: {listed:?}");
        }
    }

    /// Stands in for a manifest list whose writer died before its pointer
    /// PUT. Never parsed: no pointer names it.
    const UNPUBLISHED_LIST_BYTES: &[u8] = b"manifest list never published";

    /// A table over fault storage with mergeable superfiles, the plain
    /// storage under it, and a second handle on that plain storage, so a
    /// peer can commit mid-compaction without tripping the faults.
    fn make_fault_st_with_peer(
        dir: &TempDir,
    ) -> (
        Arc<FaultStorage>,
        Arc<dyn StorageProvider>,
        Supertable,
        Supertable,
    ) {
        let local: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let faults = FaultStorage::wrap(Arc::clone(&local));
        let storage: Arc<dyn StorageProvider> = Arc::<FaultStorage>::clone(&faults);
        let st = Supertable::create(default_supertable_options().with_storage(storage))
            .expect("create supertable");
        commit_mergeable_superfiles(&st);
        let peer = Supertable::open(default_supertable_options().with_storage(Arc::clone(&local)))
            .expect("open peer");
        (faults, local, st, peer)
    }

    /// Land `peer`'s commit just before the compaction's first pointer swap,
    /// so that swap loses to a real winner.
    fn peer_commits_before_the_pointer_swap(faults: &FaultStorage, peer: Supertable) {
        faults.before(FaultOp::PutIfMatch, POINTER_PATH, move || {
            thread::spawn(move || commit_titles(&peer, &["peer first", "peer second"]))
                .join()
                .expect("peer commit");
        });
    }

    async fn put_unpublished_list(storage: &Arc<dyn StorageProvider>, manifest_id: u64) {
        storage
            .put_atomic(
                &manifest_uri(manifest_id),
                Bytes::from_static(UNPUBLISHED_LIST_BYTES),
            )
            .await
            .expect("unpublished list");
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn compact_commits_past_an_unpublished_manifest_list() {
        // A list sits at the next manifest id while the pointer stays put.
        // Lists are create-only, so retrying that id can never publish: the
        // commit has to derive its next id past it.
        let dir = TempDir::new().expect("tempdir");
        let st = make_st(&dir);
        commit_mergeable_superfiles(&st);
        let rows: HashSet<i128> = listed_row_ids(&st).await.into_iter().collect();
        let storage = st
            .inner()
            .options
            .storage
            .clone()
            .expect("storage-backed table");
        let taken_id = st.manifest_id() + 1;
        put_unpublished_list(&storage, taken_id).await;

        st.compact_async(&small_compact_cfg())
            .await
            .expect("compact commits past the unpublished list");

        assert_eq!(st.manifest_id(), taken_id + 1, "the first free id");
        let listed = assert_listed_once(&st, &rows).await;
        assert_eq!(listed.len(), 1, "one merged superfile: {listed:?}");
        let (left, _) = storage
            .get(&manifest_uri(taken_id))
            .await
            .expect("the unpublished list is left for gc");
        assert_eq!(&left[..], UNPUBLISHED_LIST_BYTES);
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn compact_retry_after_a_real_winner_takes_the_next_id() {
        // A peer publishes during the compaction's commit. The retry starts
        // from the peer's manifest and takes the very next id: nothing is
        // skipped when the pointer moved.
        let dir = TempDir::new().expect("tempdir");
        let (faults, _local, st, peer) = make_fault_st_with_peer(&dir);
        let peer_handle = peer.clone();
        peer_commits_before_the_pointer_swap(&faults, peer);

        st.compact_async(&small_compact_cfg())
            .await
            .expect("compact commits after losing to the peer");

        assert_eq!(st.manifest_id(), peer_handle.manifest_id() + 1);
        let n_superfiles = st.reader().expect("reader").n_superfiles();
        assert_eq!(n_superfiles, 2, "the merge and the peer's superfile");
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn compact_carries_a_floor_past_a_real_winner() {
        // The first attempt finds the next id taken and moves its floor past
        // it. The second loses its pointer swap to a peer that published
        // above that floor. The floor left from the first attempt must not
        // hold the third back: it takes the id after the peer's.
        let dir = TempDir::new().expect("tempdir");
        let (faults, local, st, peer) = make_fault_st_with_peer(&dir);
        let taken_id = st.manifest_id() + 1;
        put_unpublished_list(&local, taken_id).await;
        let peer_handle = peer.clone();
        peer_commits_before_the_pointer_swap(&faults, peer);

        st.compact_async(&small_compact_cfg())
            .await
            .expect("compact commits past the taken id and the peer");

        let peer_id = peer_handle.manifest_id();
        assert!(peer_id > taken_id, "the peer also skipped the taken id");
        assert_eq!(st.manifest_id(), peer_id + 1);
        let n_superfiles = st.reader().expect("reader").n_superfiles();
        assert_eq!(n_superfiles, 2, "the merge and the peer's superfile");
    }

    /// Commit retries for the time-budget test, fewer than the losses it
    /// injects.
    const TIGHT_COMMIT_RETRIES: u32 = 2;
    /// Pointer swaps the time-budget test makes lose.
    const LOST_POINTER_SWAPS: usize = 4;

    #[tokio::test(flavor = "multi_thread")]
    async fn compact_keeps_retrying_past_max_commit_retries_within_the_time_budget() {
        // The merge is uploaded before its commit. A commit that has lost more
        // races than `max_commit_retries` keeps retrying while time is left,
        // rather than throwing the merge away.
        let dir = TempDir::new().expect("tempdir");
        let local: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let faults = FaultStorage::wrap(local);
        let storage: Arc<dyn StorageProvider> = Arc::<FaultStorage>::clone(&faults);
        let st = Supertable::create(
            default_supertable_options()
                .with_storage(storage)
                .with_max_commit_retries(TIGHT_COMMIT_RETRIES),
        )
        .expect("create supertable");
        commit_mergeable_superfiles(&st);
        let rows: HashSet<i128> = listed_row_ids(&st).await.into_iter().collect();
        faults.fail_with(
            FaultKind::Precondition,
            FaultOp::PutIfMatch,
            POINTER_PATH,
            LOST_POINTER_SWAPS,
        );

        st.compact_async(&small_compact_cfg())
            .await
            .expect("compact commits once the swaps stop losing");

        assert_eq!(faults.fired(), LOST_POINTER_SWAPS);
        let listed = assert_listed_once(&st, &rows).await;
        assert_eq!(listed.len(), 1, "one merged superfile: {listed:?}");
    }

    /// Superfiles per manifest part in the reused-parts retry test, so its
    /// inputs sit in parts other than the one the merge is appended to.
    const SMALL_PART_SUPERFILES: u64 = 2;
    /// Every manifest part object in `dir`'s storage.
    fn part_objects(dir: &TempDir) -> HashSet<String> {
        fs::read_dir(dir.path().join(MANIFEST_PARTS_DIR))
            .expect("parts dir")
            .map(|e| {
                let name = e.expect("dir entry").file_name();
                format!("{MANIFEST_PARTS_DIR}/{}", name.to_string_lossy())
            })
            .collect()
    }

    /// The part objects `st`'s current manifest names, in both wire forms.
    fn named_parts(st: &Supertable) -> HashSet<String> {
        st.inner()
            .manifest
            .load()
            .get_all_list_entries()
            .iter()
            .flat_map(|e| {
                [
                    Some(e.uri.clone()),
                    e.routing.as_ref().map(|r| r.uri.clone()),
                ]
            })
            .flatten()
            .collect()
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn compact_retry_reuses_the_parts_its_first_attempt_rebuilt() {
        // The inputs sit in two earlier parts, which the commit rebuilds. A
        // peer publishes first, so the commit retries, and the retry reuses
        // those two parts: the only part objects the first attempt leaves
        // unnamed are its version of the last part.
        let dir = TempDir::new().expect("tempdir");
        let local: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let faults = FaultStorage::wrap(Arc::clone(&local));
        let storage: Arc<dyn StorageProvider> = Arc::<FaultStorage>::clone(&faults);
        let options =
            || default_supertable_options().with_target_superfiles_per_part(SMALL_PART_SUPERFILES);
        let st = Supertable::create(options().with_storage(storage)).expect("create supertable");
        commit_mergeable_superfiles(&st);
        let peer = Supertable::open(options().with_storage(Arc::clone(&local))).expect("open peer");
        let rows: HashSet<i128> = listed_row_ids(&st).await.into_iter().collect();
        let superfiles = st.inner().manifest.load().get_all_superfiles().to_vec();
        // One superfile from each of the first two parts, which keep the other.
        let job = CompactionJob {
            partition_key: Vec::new(),
            inputs: vec![superfiles[0].superfile_id, superfiles[2].superfile_id],
            ..CompactionJob::default()
        };
        let before = part_objects(&dir);
        let peer_handle = peer.clone();
        // The peer publishes just before the compaction's first list PUT.
        faults.before(FaultOp::PutAtomic, "manifest/manifest-", move || {
            thread::spawn(move || commit_titles(&peer, &["peer first", "peer second"]))
                .join()
                .expect("peer commit");
        });

        st.run_compaction_job(job, DEFAULT_STALE_SEAL_TIMEOUT)
            .await
            .expect("compaction commits after losing to the peer");

        let listed = listed_row_ids(&st).await;
        let distinct: HashSet<i128> = listed.iter().copied().collect();
        assert_eq!(distinct.len(), listed.len(), "every row is listed once");
        assert!(distinct.is_superset(&rows), "no row was lost");
        assert_eq!(listed.len(), rows.len() + 2, "the peer's rows are kept");
        let reopened = Supertable::open(options().with_storage(local)).expect("reopen");
        assert_eq!(
            listed_row_ids(&reopened).await.len(),
            listed.len(),
            "the table reopens with every row"
        );

        // The lost attempt leaves only its version of the last part unnamed:
        // one object, or two when the part's routing form differs from its
        // full form. Rebuilding the input parts again would orphan theirs too.
        let manifest = st.inner().manifest.load();
        let last = manifest.get_all_list_entries().last().expect("a part");
        let objects_per_part = if last.routing.as_ref().is_some_and(|r| r.uri != last.uri) {
            2
        } else {
            1
        };
        let created: HashSet<String> = part_objects(&dir).difference(&before).cloned().collect();
        let named: HashSet<String> = named_parts(&st)
            .union(&named_parts(&peer_handle))
            .cloned()
            .collect();
        assert_eq!(
            created.difference(&named).count(),
            objects_per_part,
            "the retry reused the parts its first attempt rebuilt"
        );
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn compact_retry_notices_a_dropped_table() {
        // The table is dropped and purged while the compaction's pointer swap
        // is in flight. The retry's refresh finds no pointer: the commit stops
        // with a refresh error and the handle is marked as gone. Driven as a
        // single job, since a pass refreshes after every batch anyway and
        // would hide what the retry itself does.
        let dir = TempDir::new().expect("tempdir");
        let (faults, local, st, _peer) = make_fault_st_with_peer(&dir);
        let job = CompactionJob {
            partition_key: Vec::new(),
            inputs: st
                .inner()
                .manifest
                .load()
                .get_all_superfiles()
                .iter()
                .map(|e| e.superfile_id)
                .collect(),
            ..CompactionJob::default()
        };
        faults.fail_with(
            FaultKind::Precondition,
            FaultOp::PutIfMatch,
            POINTER_PATH,
            1,
        );
        faults.before(FaultOp::PutIfMatch, POINTER_PATH, move || {
            thread::spawn(move || block_on(local.delete(POINTER_PATH)))
                .join()
                .expect("delete thread")
                .expect("delete pointer");
        });

        let err = st
            .run_compaction_job(job, DEFAULT_STALE_SEAL_TIMEOUT)
            .await
            .expect_err("a dropped table cannot commit");

        assert!(matches!(err, CompactionError::Refresh(_)), "{err:?}");
        assert!(st.pointer_vanished(), "the handle is marked as gone");
    }

    /// Vector dimension of the multi-cell fixture.
    const MULTI_CELL_DIM: usize = 16;
    /// Rows per commit in the multi-cell fixture.
    const MULTI_CELL_ROWS: usize = 8;
    /// Commits per batch of the multi-cell fixture: enough inputs for a job.
    const MULTI_CELL_COMMITS: usize = 4;

    /// A user table shaped like the one that failed in production: a `title`
    /// column beside an Sq16 `emb` column. Every commit writes one multi-cell
    /// superfile, so its merges take the multi-cell path, which refuses a
    /// repeated row id (the check needs a scalar column besides the id).
    fn make_multi_cell_st(dir: &TempDir) -> Supertable {
        let emb_item = Arc::new(Field::new("item", DataType::Float32, true));
        let schema = Arc::new(Schema::new(vec![
            Field::new("title", DataType::LargeUtf8, false),
            Field::new(
                "emb",
                DataType::FixedSizeList(emb_item, MULTI_CELL_DIM as i32),
                false,
            ),
        ]));
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let opts = SupertableOptions::new(
            schema,
            vec![FtsConfig::new("title")],
            vec![VectorConfig {
                column: "emb".into(),
                dim: MULTI_CELL_DIM,
                rot_seed: 7,
                metric: Metric::Cosine,
                rerank_codec: RerankCodec::Sq16,
                provided_centroids: None,
            }],
        )
        .expect("options with a multi-cell vector column")
        .with_writer_pool(Arc::new(
            ThreadPoolBuilder::new()
                .num_threads(1)
                .build()
                .expect("1-thread writer pool"),
        ))
        .with_storage(storage);
        Supertable::create(opts).expect("create supertable")
    }

    /// `MULTI_CELL_COMMITS` commits of one-hot rows, numbered from `first`.
    fn commit_multi_cell_superfiles(st: &Supertable, first: usize) {
        let schema = st.options().schema.clone();
        let emb_item = Arc::new(Field::new("item", DataType::Float32, true));
        for commit in first..first + MULTI_CELL_COMMITS {
            let mut flat = vec![0.0f32; MULTI_CELL_ROWS * MULTI_CELL_DIM];
            let titles: Vec<String> = (0..MULTI_CELL_ROWS)
                .map(|row| {
                    flat[row * MULTI_CELL_DIM
                        + (commit * MULTI_CELL_ROWS + row) % MULTI_CELL_DIM] = 1.0;
                    format!("commit {commit} row {row}")
                })
                .collect();
            let emb = FixedSizeListArray::try_new(
                Arc::clone(&emb_item),
                MULTI_CELL_DIM as i32,
                Arc::new(Float32Array::from(flat)),
                None,
            )
            .expect("fixed-size list");
            let batch = RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(LargeStringArray::from(titles)) as ArrayRef,
                    Arc::new(emb) as ArrayRef,
                ],
            )
            .expect("batch");
            let mut w = st.writer().expect("writer");
            w.append(&batch).expect("append");
            w.commit().expect("commit");
        }
    }

    /// Guard: the table's superfiles take the multi-cell merge, the branch
    /// `merge_superfiles` picks for a multi-cell, IVF-mergeable first input.
    async fn assert_merges_are_multi_cell(st: &Supertable) {
        let storage = st.inner().options.storage.clone().expect("storage");
        let first = Arc::clone(&st.inner().manifest.load_full().get_all_superfiles()[0]);
        let (bytes, _) = storage.get(&first.storage_path()).await.expect("bytes");
        let reader = SuperfileReader::open(bytes).expect("open superfile");
        let vec = reader.vec().expect("vector index");
        assert!(vec.is_multi_cell(), "guard: a multi-cell superfile");
        assert!(
            vec.vector_columns_config()
                .next()
                .is_some_and(|c| c.rerank_codec.is_ivf_mergeable()),
            "guard: an IVF-mergeable codec"
        );
    }

    /// Merge any two small superfiles of the multi-cell fixture.
    fn multi_cell_compact_cfg() -> CompactionSettings {
        CompactionSettings {
            min_superfiles_for_merge: 2,
            ..small_compact_cfg()
        }
    }

    /// A merge of a multi-cell table writes its rows in its cells' order:
    /// after it, a vector search still finds exactly the rows whose vector
    /// is nearest, by their text, and a text search the rows holding the
    /// token, as before it.
    #[test]
    fn a_multi_cell_merge_keeps_its_vector_and_text_results() {
        let dir = TempDir::new().expect("tempdir");
        let st = make_multi_cell_st(&dir);
        commit_multi_cell_superfiles(&st, 0);
        commit_multi_cell_superfiles(&st, MULTI_CELL_COMMITS);
        st.block_on_query(assert_merges_are_multi_cell(&st));
        let commits = 2 * MULTI_CELL_COMMITS;
        // Row `row` of commit `commit` is one-hot at the dimension below.
        let hot = |commit: usize, row: usize| (commit * MULTI_CELL_ROWS + row) % MULTI_CELL_DIM;
        let per_dim = commits * MULTI_CELL_ROWS / MULTI_CELL_DIM;
        let results = |st: &Supertable| {
            let vector: Vec<BTreeSet<String>> = (0..MULTI_CELL_DIM)
                .map(|dim| {
                    let mut query = vec![0.0f32; MULTI_CELL_DIM];
                    query[dim] = 1.0;
                    let batches = st
                        .vector_search(
                            "emb",
                            &query,
                            per_dim,
                            VectorSearchOptions::new(),
                            None,
                            Some(&["title"]),
                        )
                        .expect("vector search");
                    titles_of(&batches).into_iter().collect()
                })
                .collect();
            let text: Vec<BTreeSet<String>> = (0..commits)
                .map(|n| {
                    let batches = st
                        .bm25_search(
                            "title",
                            &n.to_string(),
                            commits * MULTI_CELL_ROWS,
                            Bm25SearchOptions::new().with_mode(BoolMode::Or),
                            Some(&["title"]),
                        )
                        .expect("text search");
                    titles_of(&batches).into_iter().collect()
                })
                .collect();
            (vector, text)
        };
        let before = results(&st);
        for (dim, titles) in before.0.iter().enumerate() {
            let want: BTreeSet<String> = (0..commits)
                .flat_map(|c| (0..MULTI_CELL_ROWS).map(move |r| (c, r)))
                .filter(|&(c, r)| hot(c, r) == dim)
                .map(|(c, r)| format!("commit {c} row {r}"))
                .collect();
            assert_eq!(titles, &want, "guard: dimension {dim}'s rows");
        }
        let files = st.reader().expect("reader").n_superfiles();

        st.optimize(&OptimizeOptions::compact(multi_cell_compact_cfg()))
            .expect("optimize");

        assert!(
            st.reader().expect("reader").n_superfiles() < files,
            "guard: the table merged"
        );
        assert_eq!(results(&st), before);
    }

    #[test]
    fn optimize_repairs_a_multi_cell_superfile_listed_twice() {
        // The production case: an append committed twice left one multi-cell
        // superfile listed at two birth versions, both not yet drained.
        //  - the drain takes the superfile once, so the vector index holds its
        //    rows once. The table's own options drain one superfile per batch,
        //    so the drain's per-batch row dedupe can't catch the copy.
        //  - compaction plans the superfile once, so the multi-cell merge sees
        //    each row id once instead of failing on "duplicate stable_id".
        //  - the commit removes it by id, which drops both copies.
        // One optimize leaves each superfile and each row listed once, in the
        // table and in its vector index, and a search returns each row once.
        let dir = TempDir::new().expect("tempdir");
        let st = make_multi_cell_st(&dir);
        commit_multi_cell_superfiles(&st, 0);
        st.block_on_query(assert_merges_are_multi_cell(&st));
        let twice = st.block_on_query(list_first_superfile_twice(&st));

        let before = st.block_on_query(listed_row_ids(&st));
        let rows: HashSet<i128> = before.iter().copied().collect();
        assert!(
            rows.len() < before.len(),
            "guard: some rows are listed twice"
        );

        st.optimize(&OptimizeOptions::compact(multi_cell_compact_cfg()))
            .expect("optimize a table listing a multi-cell superfile twice");

        let listed = st.block_on_query(assert_listed_once(&st, &rows));
        assert!(
            !listed.contains(&twice),
            "the merge replaced the superfile listed twice: {listed:?}"
        );
        let hidden = st
            .reader()
            .expect("reader")
            .vector_index_table()
            .expect("vector index")
            .clone();
        let indexed = st.block_on_query(listed_row_ids(&hidden));
        let indexed_once: HashSet<i128> = indexed.iter().copied().collect();
        assert_eq!(
            indexed.len(),
            indexed_once.len(),
            "the vector index holds each row once"
        );
        assert_eq!(indexed_once, rows, "the vector index holds every row");

        let mut query = vec![0.0f32; MULTI_CELL_DIM];
        query[0] = 1.0;
        let batches = st
            .vector_search(
                "emb",
                &query,
                rows.len(),
                VectorSearchOptions::new(),
                None,
                None,
            )
            .expect("vector search");
        let mut hits = Vec::new();
        for batch in &batches {
            let ids = batch
                .column(batch.schema().index_of("_id").expect("_id"))
                .as_any()
                .downcast_ref::<Decimal128Array>()
                .expect("decimal ids");
            hits.extend(ids.values().iter().copied());
        }
        let distinct_hits: HashSet<i128> = hits.iter().copied().collect();
        assert_eq!(
            hits.len(),
            distinct_hits.len(),
            "each row is returned once: {hits:?}"
        );
    }

    #[test]
    fn compact_repairs_a_multi_cell_superfile_listed_twice_across_the_drain_watermark() {
        // The second copy of a superfile can land after a drain, so the two
        // copies sit on opposite sides of the drain watermark.
        //  - compaction splits candidates into drained and undrained groups.
        //  - planning each id once, before that split, keeps the earlier copy
        //    in the drained group and drops the later one.
        //  - without it, the drained job removes both copies by id and the
        //    undrained job then fails on an input that is gone.
        // One compaction leaves each superfile and each row listed once.
        let dir = TempDir::new().expect("tempdir");
        let st = make_multi_cell_st(&dir);
        commit_multi_cell_superfiles(&st, 0);
        st.drain_vectors_to_cells_sync().expect("drain");
        commit_multi_cell_superfiles(&st, MULTI_CELL_COMMITS);
        st.block_on_query(assert_merges_are_multi_cell(&st));
        let twice = st.block_on_query(list_first_superfile_twice(&st));

        let before = st.block_on_query(listed_row_ids(&st));
        let rows: HashSet<i128> = before.iter().copied().collect();
        assert!(
            rows.len() < before.len(),
            "guard: some rows are listed twice"
        );

        st.compact(&multi_cell_compact_cfg())
            .expect("compact copies on both sides of the drain watermark");

        let listed = st.block_on_query(assert_listed_once(&st, &rows));
        assert!(
            !listed.contains(&twice),
            "the merge replaced the superfile listed twice: {listed:?}"
        );
    }

    // ─── End-to-end compact() tests ────────────────────────────────────────

    #[tokio::test(flavor = "multi_thread")]
    async fn compact_reduces_superfile_count() {
        let dir = TempDir::new().expect("tempdir");
        let st = make_st(&dir);

        // Ten commits, each with a unique first word so the merged bloom is verifiable.
        // 10 × ~1217 bytes ≈ 12 170 bytes > min_output_bytes (~10 485) → job emitted.
        commit_titles(&st, &["alpha cherry", "alpha mango"]);
        commit_titles(&st, &["bravo cherry", "bravo mango"]);
        commit_titles(&st, &["charlie delta", "charlie echo"]);
        commit_titles(&st, &["foxtrot golf", "foxtrot hotel"]);
        commit_titles(&st, &["india first", "india second"]);
        commit_titles(&st, &["lima first", "lima second"]);
        commit_titles(&st, &["november first", "november second"]);
        commit_titles(&st, &["quebec first", "quebec second"]);
        commit_titles(&st, &["romeo first", "romeo second"]);
        commit_titles(&st, &["sierra first", "sierra second"]);

        let before = st.reader().expect("reader");
        let before_manifest_id = before.manifest_id();
        let before_n_superfiles = before.n_superfiles();
        let input_ids: HashSet<Uuid> = before
            .manifest()
            .superfiles
            .iter()
            .map(|s| s.superfile_id)
            .collect();
        let expected_birth_version = before
            .manifest()
            .superfiles
            .iter()
            .map(|s| s.birth_version)
            .min()
            .expect("at least one superfile before compaction");
        let expected_docs = before.n_docs_total();
        let expected_id_min = before
            .manifest()
            .superfiles
            .iter()
            .map(|s| s.id_min)
            .min()
            .expect("at least one superfile before compaction");
        let expected_id_max = before
            .manifest()
            .superfiles
            .iter()
            .map(|s| s.id_max)
            .max()
            .expect("at least one superfile before compaction");

        st.compact_async(&small_compact_cfg())
            .await
            .expect("compact");

        let after = st.reader().expect("reader");
        let sfs = &after.manifest().superfiles;

        assert!(
            after.manifest_id() == before_manifest_id + 1,
            "no compaction jobs ran; adjust small_compact_cfg() if superfiles exceed \
             min_output_bytes"
        );
        assert!(
            sfs.len() < before_n_superfiles,
            "superfile count should decrease after compaction"
        );
        assert!(
            !sfs.iter().any(|s| input_ids.contains(&s.superfile_id)),
            "original superfile IDs must not appear after compaction"
        );
        assert_eq!(
            sfs[0].birth_version, expected_birth_version,
            "compaction must preserve the oldest input birth version"
        );

        // Doc count preserved across the merge
        assert_eq!(after.n_docs_total(), expected_docs);

        // Merged entry ID range spans all original inputs
        let merged_min = sfs
            .iter()
            .map(|s| s.id_min)
            .min()
            .expect("at least one superfile after compaction");
        let merged_max = sfs
            .iter()
            .map(|s| s.id_max)
            .max()
            .expect("at least one superfile after compaction");
        assert!(merged_min == expected_id_min);
        assert!(merged_max == expected_id_max);

        // Partition key consistent across all remaining superfiles
        assert!(sfs.iter().all(|s| s.partition_key == sfs[0].partition_key));

        // FTS bloom covers the unique first word from each of the 10 input batches
        let fts = sfs[0]
            .fts_summary
            .get(&after.manifest().field_id("title").expect("title id"))
            .expect("fts summary present");
        for term in &[
            b"alpha" as &[u8],
            b"bravo",
            b"charlie",
            b"foxtrot",
            b"india",
            b"lima",
            b"november",
            b"quebec",
            b"romeo",
            b"sierra",
        ] {
            assert!(
                fts.may_contain(term),
                "bloom missing term '{}'",
                str::from_utf8(term).expect("term literal is valid utf-8")
            );
        }

        // Box::leak(dir);
        mem::forget(dir);
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn compact_no_op_when_single_superfile() {
        let dir = TempDir::new().expect("tempdir");
        let st = make_st(&dir);

        commit_titles(&st, &["only doc", "second doc"]);

        let before_manifest_id = st.manifest_id();
        let before_n = st.reader().expect("reader").n_superfiles();

        st.compact_async(&small_compact_cfg())
            .await
            .expect("compact");

        assert_eq!(
            st.manifest_id(),
            before_manifest_id,
            "manifest_id must not change: a single superfile cannot form a merge job"
        );
        assert_eq!(st.reader().expect("reader").n_superfiles(), before_n);
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn compact_no_op_when_below_fill_floor() {
        let dir = TempDir::new().expect("tempdir");
        let st = make_st(&dir);

        commit_titles(&st, &["alpha first", "alpha second"]);
        commit_titles(&st, &["beta first", "beta second"]);

        let before_manifest_id = st.manifest_id();

        // fill floor = 100% of 1 GiB → min_output_bytes = 1 GiB.
        // Both tiny superfiles are candidates (each < 1 GiB) but their
        // combined live_bytes is far below 1 GiB, so no job is emitted.
        let cfg = CompactionSettings {
            target_superfile_size_mb: 1024,
            min_fill_percent: 100,
            ..CompactionSettings::default()
        };
        st.compact_async(&cfg).await.expect("compact");

        assert_eq!(
            st.manifest_id(),
            before_manifest_id,
            "manifest must not change when combined size is below the fill floor"
        );
        assert_eq!(st.reader().expect("reader").n_superfiles(), 2);
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn reader_pinned_before_compact_sees_old_state() {
        let dir = TempDir::new().expect("tempdir");
        let st = make_st(&dir);

        commit_titles(&st, &["alpha first", "alpha second"]);
        commit_titles(&st, &["bravo first", "bravo second"]);
        commit_titles(&st, &["charlie first", "charlie second"]);
        commit_titles(&st, &["delta first", "delta second"]);
        commit_titles(&st, &["echo first", "echo second"]);
        commit_titles(&st, &["foxtrot first", "foxtrot second"]);
        commit_titles(&st, &["golf first", "golf second"]);
        commit_titles(&st, &["hotel first", "hotel second"]);
        commit_titles(&st, &["india first", "india second"]);
        commit_titles(&st, &["juliet first", "juliet second"]);

        // Pin a snapshot before compaction.
        let reader_before = st.reader().expect("reader");
        let before_n = reader_before.n_superfiles();
        let before_manifest_id = reader_before.manifest_id();

        st.compact_async(&small_compact_cfg())
            .await
            .expect("compact");

        let reader_after = st.reader().expect("reader");

        // The pinned snapshot must be frozen — it still sees the original superfiles.
        assert_eq!(reader_before.n_superfiles(), before_n);
        assert_eq!(reader_before.manifest_id(), before_manifest_id);

        // A freshly-opened reader must reflect the post-compact manifest.
        assert!(
            reader_after.manifest_id() > before_manifest_id,
            "compact must have run for snapshot isolation to be observable; \
             adjust small_compact_cfg() if needed"
        );
        assert!(reader_after.n_superfiles() < before_n);
    }

    /// After a compaction large enough that the merged blob stores its
    /// documents in an order of its own, a search must still name the
    /// row that actually carries the term.
    ///
    /// The existing compaction search test runs twenty documents, far
    /// below the size at which an order is chosen, so it cannot reach
    /// this path at all. Here every document carries a token unique to
    /// it, so a returned row can be checked against the text it should
    /// hold: an untranslated id would come back in range, with a real
    /// score, naming the wrong document.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_compacted_table_names_the_right_rows_when_the_blob_reorders() {
        // Comfortably past the threshold below which arrival order is kept.
        const BATCHES: usize = 60;
        const PER_BATCH: usize = 80;
        let dir = TempDir::new().expect("tempdir");
        let st = make_st(&dir);

        let mut expected: Vec<String> = Vec::with_capacity(BATCHES * PER_BATCH);
        for b in 0..BATCHES {
            let titles: Vec<String> = (0..PER_BATCH)
                .map(|i| {
                    let n = b * PER_BATCH + i;
                    format!("uq{n} shared t{} t{}", n % 37, n % 53)
                })
                .collect();
            expected.extend(titles.iter().cloned());
            let refs: Vec<&str> = titles.iter().map(String::as_str).collect();
            commit_titles(&st, &refs);
        }

        let before = st.manifest_id();
        st.compact_async(&small_compact_cfg())
            .await
            .expect("compact");
        assert!(
            st.manifest_id() > before,
            "compact must have run; adjust small_compact_cfg() if needed"
        );

        // Spread over the corpus so the check does not depend on where a
        // document happened to land.
        for &n in &[0usize, 1, 977, 2500, 4095, 4096, 4799] {
            let want = expected[n].clone();
            let token = format!("uq{n}");

            // Ranked: the row a score is attached to must be the row
            // holding the token.
            let batches = st
                .bm25_search(
                    "title",
                    &token,
                    5,
                    Bm25SearchOptions::new().with_mode(BoolMode::And),
                    Some(&["title"]),
                )
                .unwrap_or_else(|e| panic!("bm25_search for {token}: {e}"));
            assert_eq!(
                titles_of(&batches),
                vec![want.clone()],
                "bm25_search for {token} named the wrong row"
            );

            // Unranked: the same, through the walk that returns bare ids.
            let batches = st
                .token_match("title", &token, BoolMode::And, Some(&["title"]))
                .unwrap_or_else(|e| panic!("token_match for {token}: {e}"));
            assert_eq!(
                titles_of(&batches),
                vec![want],
                "token_match for {token} named the wrong row"
            );
        }

        // A term every document carries still matches all of them, so the
        // translation has not dropped or duplicated anything.
        let n_shared: usize = st
            .token_match("title", "shared", BoolMode::And, None)
            .expect("token_match shared")
            .iter()
            .map(|b| b.num_rows())
            .sum();
        assert_eq!(n_shared, BATCHES * PER_BATCH, "every document carries it");
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn multicell_hybrid_compaction_preserves_hybrid_search_after_deletion() {
        const BATCHES: usize = 60;
        const DOCS_PER_BATCH: usize = 80;
        const TOTAL: usize = BATCHES * DOCS_PER_BATCH;
        const VECTOR_DIM: usize = 16;
        const TOP_K: usize = 256;

        // Create a Isolated Storage Environment
        let dir = TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));

        // Define some Schema for the data to ingested
        let emb_field = Arc::new(Field::new("item", DataType::Float32, true));
        let schema = Arc::new(Schema::new(vec![
            Field::new("title", DataType::LargeUtf8, false),
            Field::new(
                "emb",
                DataType::FixedSizeList(Arc::clone(&emb_field), VECTOR_DIM as i32),
                false,
            ),
        ]));

        let pool = Arc::new(
            ThreadPoolBuilder::new()
                .num_threads(1)
                .build()
                .expect("pool"),
        );

        let opts = SupertableOptions::new(
            Arc::clone(&schema),
            vec![FtsConfig::new("title")],
            vec![VectorConfig {
                column: "emb".into(),
                dim: VECTOR_DIM,
                rot_seed: 42,
                metric: Metric::Cosine,
                rerank_codec: RerankCodec::Sq16,
                provided_centroids: None,
            }],
        )
        .expect("options")
        .with_writer_pool(pool)
        .with_storage(Arc::clone(&storage));

        let st = Supertable::create(opts).expect("create");

        let mut all_titles = Vec::with_capacity(TOTAL);
        let mut deleted_titles = Vec::new();

        for batch_idx in 0..BATCHES {
            let titles: Vec<String> = (0..DOCS_PER_BATCH)
                .map(|i| {
                    let n = batch_idx * DOCS_PER_BATCH + i;
                    format!("uq{n} shared t{} t{}", n % 37, n % 53)
                })
                .collect();

            let mut flat = vec![0.0_f32; DOCS_PER_BATCH * VECTOR_DIM];
            for i in 0..DOCS_PER_BATCH {
                let n = batch_idx * DOCS_PER_BATCH + i;

                // Deliberately repeat dimensions. Unique FTS terms, not vector
                // tie-breaking, identify the document we expect from each query.
                flat[i * VECTOR_DIM + n % VECTOR_DIM] = 1.0;

                if n.is_multiple_of(97) {
                    deleted_titles.push(titles[i].clone());
                }
            }

            all_titles.extend(titles.iter().cloned());

            let emb = FixedSizeListArray::try_new(
                Arc::clone(&emb_field),
                VECTOR_DIM as i32,
                Arc::new(Float32Array::from(flat)),
                None,
            )
            .expect("embeddings");

            let batch = RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(LargeStringArray::from(
                        titles.iter().map(String::as_str).collect::<Vec<_>>(),
                    )) as ArrayRef,
                    Arc::new(emb) as ArrayRef,
                ],
            )
            .expect("record batch");

            let mut writer = st.writer().expect("writer");
            writer.append(&batch).expect("append");
            writer.commit().expect("commit");
        }

        let before_delete = st.reader().expect("reader before delete");
        assert_eq!(
            before_delete.n_superfiles(),
            BATCHES,
            "fixture should have one superfile per commit"
        );
        assert!(
            before_delete
                .manifest()
                .get_all_superfiles()
                .iter()
                .all(|sf| sf.vector_layout == VectorLayout::MultiCellIvf),
            "fixture must use the normal multi-cell IVF layout"
        );

        // Delete rows before compaction, so the merge must apply tombstones to
        // both the FTS postings and the vector index.
        let predicate = col("title").in_list(
            deleted_titles
                .iter()
                .map(|title| lit(title.as_str()))
                .collect(),
            false,
        );

        let deleted = st.delete(predicate).expect("delete rows");
        assert_eq!(deleted.matched(), deleted_titles.len());

        let is_deleted = |n: usize| n.is_multiple_of(97);

        // Verify search against the un-compacted table first. These same
        // expectations must hold after the IVF merge chooses a new FTS doc order.
        let check_search = |phase: &str| {
            for &n in &[0usize, 1, 97, 977, 2500, 4095, 4096, 4799] {
                let expected = all_titles[n].clone();
                let query = format!("uq{n}");

                let bm25 = st
                    .bm25_search(
                        "title",
                        &query,
                        TOP_K,
                        Bm25SearchOptions::new().with_mode(BoolMode::And),
                        Some(&["title"]),
                    )
                    .unwrap_or_else(|e| panic!("{phase}: BM25 for {query}: {e}"));

                let bm25_titles = titles_of(&bm25);

                if is_deleted(n) {
                    assert!(
                        !bm25_titles.contains(&expected),
                        "{phase}: deleted document {expected:?} appeared in BM25"
                    );
                } else {
                    assert_eq!(
                        bm25_titles,
                        vec![expected.clone()],
                        "{phase}: BM25 for {query} named the wrong row"
                    );
                }

                let mut q_vec = vec![0.0_f32; VECTOR_DIM];
                q_vec[n % VECTOR_DIM] = 1.0;

                let hybrid = st
                    .hybrid_search(
                        "title",
                        &query,
                        BoolMode::And,
                        "emb",
                        &q_vec,
                        VectorSearchOptions::new().with_nprobe(64),
                        TOP_K,
                        Some(&["title"]),
                    )
                    .unwrap_or_else(|e| panic!("{phase}: hybrid search for {query}: {e}"));

                let hybrid_titles = titles_of(&hybrid);

                if is_deleted(n) {
                    assert!(
                        !hybrid_titles.contains(&expected),
                        "{phase}: deleted document {expected:?} appeared in hybrid search"
                    );
                } else {
                    assert!(
                        hybrid_titles.contains(&expected),
                        "{phase}: hybrid search failed to return {expected:?}; \
                     got {hybrid_titles:?}"
                    );
                }
            }
        };

        check_search("before compaction");

        let before_compact = st.manifest_id();
        st.compact_async(&small_compact_cfg())
            .await
            .expect("compact");

        let reader = st.reader().expect("reader after compaction");
        assert!(
            reader.manifest_id() > before_compact,
            "compaction must have run"
        );
        assert_eq!(
            reader.n_superfiles(),
            1,
            "the fixture should produce one merged superfile large enough to reorder"
        );

        let entry = &reader.manifest().get_all_superfiles()[0];
        assert_eq!(entry.vector_layout, VectorLayout::MultiCellIvf);

        let (bytes, _) = storage
            .get(&entry.storage_path())
            .await
            .expect("read merged superfile");
        let merged = SuperfileReader::open(bytes).expect("open merged superfile");

        assert_eq!(
            merged.n_docs(),
            (TOTAL - deleted_titles.len()) as u64,
            "compaction must remove tombstoned rows"
        );
        assert!(
            merged.vec().is_some_and(|v| v.is_multi_cell()),
            "the merged output must contain a multi-cell IVF vector index"
        );
        assert!(
            merged.fts().expect("merged FTS index").has_doc_map(),
            "the merged FTS index must use a doc map for the reordered corpus"
        );

        // Regression check: FTS results must still identify the correct Parquet
        // rows, hybrid search must retain those results, and deleted rows must
        // not reappear after the IVF merge.
        check_search("after compaction");
    }

    /// A `WHERE` on an indexed column pushes a row-keyed allow-set into
    /// the kernel, which walks the blob's own ids. On a reordered blob
    /// the two are different spaces, so the set has to be consulted with
    /// the row a blob id stands for and not with the id itself.
    ///
    /// The failure this guards is quiet rather than wrong: the predicate
    /// is re-applied after the search, so a mismatched set returns an
    /// empty result. In a hybrid query the full-text leg simply drops
    /// out and the ranking degrades with nothing to show for it.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_scoped_search_after_a_reordering_compaction_finds_the_row() {
        const BATCHES: usize = 60;
        const PER_BATCH: usize = 80;
        let dir = TempDir::new().expect("tempdir");
        let st = make_st(&dir);
        let mut expected: Vec<String> = Vec::new();
        for b in 0..BATCHES {
            let titles: Vec<String> = (0..PER_BATCH)
                .map(|i| {
                    let n = b * PER_BATCH + i;
                    format!("uq{n} shared t{} t{}", n % 37, n % 53)
                })
                .collect();
            expected.extend(titles.iter().cloned());
            let refs: Vec<&str> = titles.iter().map(String::as_str).collect();
            commit_titles(&st, &refs);
        }
        st.compact_async(&small_compact_cfg())
            .await
            .expect("compact");

        for n in [0usize, 7, 977, 2500, 4799] {
            let sql = format!(
                "SELECT title FROM bm25_search('title', 'shared', 10) WHERE title = '{}'",
                expected[n]
            );
            let got = st.reader().expect("reader").query_sql(&sql).expect("sql");
            assert_eq!(titles_of(&got), vec![expected[n].clone()], "doc {n}");
        }
    }

    /// A merge chooses its blob's document order from the text it indexes. A table whose only
    /// full-text column is the flag index has no text to cluster by: the merged file keeps its
    /// documents in row order, with no doc map, as a table without booleans does.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_merge_does_not_order_documents_by_their_flags() {
        const BATCHES: usize = 60;
        const PER_BATCH: usize = 80;
        /// Each flag is true in one row in this many: common enough to group rows by.
        const TRUE_EVERY: [usize; 3] = [3, 5, 7];
        let dir = TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let pool = Arc::new(
            ThreadPoolBuilder::new()
                .num_threads(1)
                .build()
                .expect("pool"),
        );
        let mut fields = vec![Field::new("title", DataType::LargeUtf8, false)];
        fields.extend(
            (0..TRUE_EVERY.len()).map(|f| Field::new(format!("f{f}"), DataType::Boolean, true)),
        );
        let schema = Arc::new(Schema::new(fields));
        let opts = SupertableOptions::new(Arc::clone(&schema), vec![], vec![])
            .expect("options")
            .with_writer_pool(pool)
            .with_storage(Arc::clone(&storage));
        let st = Supertable::create(opts).expect("create");
        for b in 0..BATCHES {
            let rows = b * PER_BATCH..(b + 1) * PER_BATCH;
            let mut columns: Vec<ArrayRef> = vec![Arc::new(LargeStringArray::from(
                rows.clone().map(|n| format!("r{n}")).collect::<Vec<_>>(),
            ))];
            columns.extend(TRUE_EVERY.iter().map(|&every| {
                Arc::new(BooleanArray::from(
                    rows.clone().map(|n| n % every == 0).collect::<Vec<_>>(),
                )) as ArrayRef
            }));
            let mut w = st.writer().expect("writer");
            w.append(&RecordBatch::try_new(Arc::clone(&schema), columns).expect("batch"))
                .expect("append");
            w.commit().expect("commit");
        }
        st.compact_async(&small_compact_cfg())
            .await
            .expect("compact");
        assert!(superfile_count(&st) < BATCHES, "the compaction merges");
        for entry in st.reader().expect("reader").manifest().get_all_superfiles() {
            let (bytes, _) = storage.get(&entry.storage_path()).await.expect("get");
            let reader = SuperfileReader::open(bytes).expect("open");
            let fts = reader.fts().expect("the flag index");
            assert!(!fts.has_doc_map(), "a merge keeps flag rows in row order");
        }
    }

    /// An `ILIKE '%word%'` answered from the dictionary reads postings in
    /// the blob's own document order, so on a compacted superfile that
    /// reorders its documents every id has to become its Parquet row, and
    /// a deleted row has to stay out, with nothing re-checking the text.
    /// The deletes include one through the exact filter itself.
    #[tokio::test(flavor = "multi_thread")]
    async fn an_exact_ilike_on_a_reordered_compacted_table_names_the_right_rows() {
        const BATCHES: usize = 60;
        const PER_BATCH: usize = 80;
        let dir = TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let pool = Arc::new(
            ThreadPoolBuilder::new()
                .num_threads(1)
                .build()
                .expect("pool"),
        );
        let opts = SupertableOptions::new(schema_id_title(), vec![FtsConfig::new("title")], vec![])
            .expect("options")
            .with_writer_pool(pool)
            .with_storage(Arc::clone(&storage));
        let st = Supertable::create(opts).expect("create");
        let mut titles: Vec<String> = Vec::with_capacity(BATCHES * PER_BATCH);
        for b in 0..BATCHES {
            let batch: Vec<String> = (0..PER_BATCH)
                .map(|i| {
                    let n = b * PER_BATCH + i;
                    format!("uq{n} Shared t{} t{}", n % 37, n % 53)
                })
                .collect();
            titles.extend(batch.iter().cloned());
            let refs: Vec<&str> = batch.iter().map(String::as_str).collect();
            commit_titles(&st, &refs);
        }
        st.compact_async(&small_compact_cfg())
            .await
            .expect("compact");
        let mut reordered = false;
        for entry in st.reader().expect("reader").manifest().get_all_superfiles() {
            let (bytes, _) = storage.get(&entry.storage_path()).await.expect("get");
            let reader = SuperfileReader::open(bytes).expect("open");
            reordered |= reader.fts().expect("fts").has_doc_map();
        }
        assert!(
            reordered,
            "the compaction must reorder for this test to mean anything"
        );

        let deleted = [3usize, 1000, 2222, 4000];
        for n in deleted {
            st.delete(col("title").eq(lit(titles[n].clone())))
                .expect("delete");
        }
        let through_ilike = BATCHES * PER_BATCH - 1;
        let stats = st
            .delete(col("title").ilike(lit(format!("%uq{through_ilike}%"))))
            .expect("delete through the exact filter");
        assert_eq!(stats.matched(), 1);

        for needle in ["uq12", "UQ4", "t36", "shared", "uq479", "uq3"] {
            let lower = needle.to_ascii_lowercase();
            let mut want: Vec<String> = titles
                .iter()
                .enumerate()
                .filter(|&(n, title)| {
                    !deleted.contains(&n)
                        && n != through_ilike
                        && title.to_ascii_lowercase().contains(&lower)
                })
                .map(|(_, title)| title.clone())
                .collect();
            want.sort();
            let sql = format!("SELECT title FROM supertable WHERE title ILIKE '%{needle}%'");
            let reader = st.reader().expect("reader");
            let plan = pretty_format_batches(
                &reader
                    .query_sql(&format!("EXPLAIN {sql}"))
                    .expect("explain"),
            )
            .expect("render the plan")
            .to_string();
            // The logical scan lists the filter as one it answers in full;
            // nothing in the physical plan evaluates it.
            let (logical, physical) = plan.split_once("physical_plan").expect("a physical plan");
            assert!(
                logical.contains("full_filters") && !physical.contains("ILIKE"),
                "{needle} must be answered exactly: {plan}"
            );
            let mut got = titles_of(&reader.query_sql(&sql).expect("sql"));
            got.sort();
            assert_eq!(got, want, "{needle}");
            // A count over the same selection, which spans the merged
            // file's row groups, agrees with it. It does not prove the
            // covered-aggregate guard: the deletes leave tombstones, which
            // refuse the statistics rewrite on their own; the counts over
            // the clean tables in `query::sql` do.
            let counted = reader
                .query_sql(&format!(
                    "SELECT COUNT(*) FROM supertable WHERE title ILIKE '%{needle}%'"
                ))
                .expect("count");
            let n = counted[0]
                .column(0)
                .as_any()
                .downcast_ref::<Int64Array>()
                .expect("count is Int64")
                .value(0);
            assert_eq!(n as usize, want.len(), "COUNT for {needle}");
        }
    }

    /// Compacting an already-reordered superfile again must keep every
    /// document with its own postings.
    ///
    /// This is ordinary operation, not an edge case: a reordered output
    /// is usually below the target size, so the next pass picks it up
    /// again. The merge reads an input's postings and stored lengths by
    /// the input's own doc ids while its tombstones and rows are keyed by
    /// row, and on a reordered input those are different numbers. Reading
    /// one as the other files a posting under a different document and
    /// writes the result to storage.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_second_compaction_of_a_reordered_superfile_keeps_the_rows() {
        let dir = TempDir::new().expect("tempdir");
        let st = make_st(&dir);
        let mut expected: Vec<String> = Vec::new();
        let mut commit = |st: &Supertable, from: usize, to: usize| {
            for b in from..to {
                let titles: Vec<String> = (0..80)
                    .map(|i| {
                        let n = b * 80 + i;
                        format!("uq{n} shared t{} t{}", n % 37, n % 53)
                    })
                    .collect();
                expected.extend(titles.iter().cloned());
                let refs: Vec<&str> = titles.iter().map(String::as_str).collect();
                commit_titles(st, &refs);
            }
        };
        commit(&st, 0, 60);
        st.compact_async(&small_compact_cfg())
            .await
            .expect("compact 1");

        // The reordered output is below target, so the next compaction
        // merges it again.
        let deleted = [3usize, 1000, 2222, 4000];
        for n in deleted {
            let title = format!("uq{n} shared t{} t{}", n % 37, n % 53);
            st.delete(col("title").eq(lit(title))).expect("delete");
        }
        commit(&st, 60, 75);
        st.compact_async(&small_compact_cfg())
            .await
            .expect("compact 2");

        for n in (0..expected.len()).step_by(97) {
            let want = match deleted.contains(&n) {
                true => vec![],
                false => vec![expected[n].clone()],
            };
            let got = st
                .token_match("title", &format!("uq{n}"), BoolMode::And, Some(&["title"]))
                .expect("token_match");
            assert_eq!(titles_of(&got), want, "doc {n}");
        }
        for n in deleted {
            let got = st
                .token_match("title", &format!("uq{n}"), BoolMode::And, Some(&["title"]))
                .expect("token_match");
            assert!(titles_of(&got).is_empty(), "deleted doc {n} still matches");
        }
    }

    /// The `title` column of every row in a result, in order.
    fn titles_of(batches: &[RecordBatch]) -> Vec<String> {
        let mut out = Vec::new();
        for b in batches {
            let col = b.column_by_name("title").expect("title projected");
            let arr = col
                .as_any()
                .downcast_ref::<LargeStringArray>()
                .expect("title is LargeUtf8");
            for i in 0..b.num_rows() {
                out.push(arr.value(i).to_string());
            }
        }
        out
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn fts_search_returns_correct_results_after_compact() {
        let dir = TempDir::new().expect("tempdir");
        let st = make_st(&dir);

        // Ten commits so combined size exceeds min_output_bytes.
        commit_titles(&st, &["alpha first", "alpha second"]);
        commit_titles(&st, &["bravo first", "bravo second"]);
        commit_titles(&st, &["charlie first", "charlie second"]);
        commit_titles(&st, &["delta first", "delta second"]);
        commit_titles(&st, &["echo first", "echo second"]);
        commit_titles(&st, &["foxtrot first", "foxtrot second"]);
        commit_titles(&st, &["golf first", "golf second"]);
        commit_titles(&st, &["hotel first", "hotel second"]);
        commit_titles(&st, &["india first", "india second"]);
        commit_titles(&st, &["juliet first", "juliet second"]);

        let before_manifest_id = st.manifest_id();
        st.compact_async(&small_compact_cfg())
            .await
            .expect("compact");

        assert!(
            st.manifest_id() == before_manifest_id + 1,
            "compact must have run; adjust small_compact_cfg() if needed"
        );

        // Each batch-unique term should match exactly 2 docs.
        for term in &["alpha", "bravo", "charlie"] {
            let n: usize = st
                .token_match("title", term, BoolMode::And, None)
                .unwrap_or_else(|e| panic!("token_match for '{term}': {e}"))
                .iter()
                .map(|b| b.num_rows())
                .sum();
            assert_eq!(n, 2, "term '{term}' should match 2 docs after compact");
        }

        // The shared token 'first' appears once per batch: 10 batches → 10 docs.
        let n_first: usize = st
            .token_match("title", "first", BoolMode::And, None)
            .expect("token_match for 'first'")
            .iter()
            .map(|b| b.num_rows())
            .sum();
        assert_eq!(n_first, 10, "'first' should match 10 docs");
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn fts_bloom_filter_covers_all_terms_after_compact() {
        let dir = TempDir::new().expect("tempdir");
        let st = make_st(&dir);

        // Ten commits (2 docs each) so combined size exceeds min_output_bytes.
        // Each commit has a unique first word; all must survive in the merged bloom.
        commit_titles(&st, &["alpha first", "alpha second"]);
        commit_titles(&st, &["bravo first", "bravo second"]);
        commit_titles(&st, &["charlie first", "charlie second"]);
        commit_titles(&st, &["delta first", "delta second"]);
        commit_titles(&st, &["echo first", "echo second"]);
        commit_titles(&st, &["foxtrot first", "foxtrot second"]);
        commit_titles(&st, &["golf first", "golf second"]);
        commit_titles(&st, &["hotel first", "hotel second"]);
        commit_titles(&st, &["india first", "india second"]);
        commit_titles(&st, &["juliet first", "juliet second"]);

        let before_manifest_id = st.manifest_id();
        st.compact_async(&small_compact_cfg())
            .await
            .expect("compact");

        assert!(
            st.manifest_id() == before_manifest_id + 1,
            "compact must have run; adjust small_compact_cfg() if needed"
        );

        let r = st.reader().expect("reader");
        let sfs = &r.manifest().superfiles;
        assert!(sfs.len() < 10, "superfile count should have decreased");

        let fts = sfs[0]
            .fts_summary
            .get(&r.manifest().field_id("title").expect("title id"))
            .expect("fts summary present");
        for term in &[
            b"alpha" as &[u8],
            b"bravo",
            b"charlie",
            b"delta",
            b"echo",
            b"foxtrot",
            b"golf",
            b"hotel",
            b"india",
            b"juliet",
        ] {
            assert!(
                fts.may_contain(term),
                "bloom missing term '{}'",
                str::from_utf8(term).expect("term literal is valid utf-8")
            );
        }
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn second_compact_is_no_op_after_full_merge() {
        let dir = TempDir::new().expect("tempdir");
        let st = make_st(&dir);

        commit_titles(&st, &["alpha first", "alpha second"]);
        commit_titles(&st, &["bravo first", "bravo second"]);
        commit_titles(&st, &["charlie first", "charlie second"]);
        commit_titles(&st, &["delta first", "delta second"]);
        commit_titles(&st, &["echo first", "echo second"]);
        commit_titles(&st, &["foxtrot first", "foxtrot second"]);
        commit_titles(&st, &["golf first", "golf second"]);
        commit_titles(&st, &["hotel first", "hotel second"]);
        commit_titles(&st, &["india first", "india second"]);
        commit_titles(&st, &["juliet first", "juliet second"]);

        // First compact: merges all 10 tiny superfiles into one.
        let before_first_compact = st.manifest_id();
        st.compact_async(&small_compact_cfg())
            .await
            .expect("first compact");
        assert!(
            st.manifest_id() == before_first_compact + 1,
            "first compact must have run; adjust small_compact_cfg() if needed"
        );
        assert_eq!(st.inner().manifest.load_full().superfiles.len(), 1);

        let after_first_manifest_id = st.manifest_id();
        let after_first_n = st.reader().expect("reader").n_superfiles();

        // Second compact on the same data: the merged superfile is the only
        // file in its partition, so pack_partition emits no job (needs ≥ 2 inputs).
        st.compact_async(&small_compact_cfg())
            .await
            .expect("second compact");

        assert_eq!(
            st.manifest_id(),
            after_first_manifest_id,
            "second compact should produce no jobs"
        );
        assert_eq!(st.reader().expect("reader").n_superfiles(), after_first_n);
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn compact_runs_multiple_compactions_on_separate_file_sets() {
        let dir = TempDir::new().expect("tempdir");
        let st = make_st(&dir);

        // Batch A: ten superfiles with group-A terms (2 docs each = 20 docs total).
        // 10 × ~1217 bytes ≈ 12 170 bytes > min_output_bytes → job emitted.
        commit_titles(&st, &["alpha first", "alpha second"]);
        commit_titles(&st, &["bravo first", "bravo second"]);
        commit_titles(&st, &["charlie first", "charlie second"]);
        commit_titles(&st, &["delta first", "delta second"]);
        commit_titles(&st, &["echo first", "echo second"]);
        commit_titles(&st, &["foxtrot first", "foxtrot second"]);
        commit_titles(&st, &["golf first", "golf second"]);
        commit_titles(&st, &["hotel first", "hotel second"]);
        commit_titles(&st, &["india first", "india second"]);
        commit_titles(&st, &["juliet first", "juliet second"]);

        // First compact: merges the ten batch-A superfiles into one.
        let before_first_compact = st.manifest_id();
        st.compact_async(&small_compact_cfg())
            .await
            .expect("first compact");

        let manifest_id_after_first_compact = st.manifest_id();
        assert_eq!(manifest_id_after_first_compact, before_first_compact + 1);
        assert_eq!(
            st.reader().expect("reader").n_docs_total(),
            20,
            "batch A should have 20 docs"
        );

        // Batch B: ten more superfiles with group-B terms (2 docs each = 20 docs).
        commit_titles(&st, &["kilo first", "kilo second"]);
        commit_titles(&st, &["lima first", "lima second"]);
        commit_titles(&st, &["mike first", "mike second"]);
        commit_titles(&st, &["november first", "november second"]);
        commit_titles(&st, &["oscar first", "oscar second"]);
        commit_titles(&st, &["papa first", "papa second"]);
        commit_titles(&st, &["quebec first", "quebec second"]);
        commit_titles(&st, &["romeo first", "romeo second"]);
        commit_titles(&st, &["sierra first", "sierra second"]);
        commit_titles(&st, &["tango first", "tango second"]);

        // Second compact: runs a job on the new batch-B superfiles.
        // The merged-A superfile is above min_output_bytes so it is not a
        // candidate; the ten batch-B files combine to exceed the floor.
        st.compact_async(&small_compact_cfg())
            .await
            .expect("second compact");

        // The manifest must have advanced past the ten batch-B commits.
        assert!(
            st.manifest_id() == manifest_id_after_first_compact + 10 + 1,
            "second compact must have run a job on the batch-B superfiles"
        );

        // All 40 docs must be visible after both compaction rounds.
        let r = st.reader().expect("reader");
        assert_eq!(r.n_docs_total(), 40, "all docs must be preserved");
        assert!(
            r.n_superfiles() < 8,
            "overall superfile count must have decreased from original 20"
        );

        // ManifestSnapshot consistency: per-entry doc counts sum to 40.
        let sfs = &r.manifest().superfiles;
        let total_from_manifest: u64 = sfs.iter().map(|s| s.n_docs).sum();
        assert_eq!(total_from_manifest, 40);

        // ID range is monotonically ordered within each remaining superfile.
        for sf in sfs.iter() {
            assert!(sf.id_min <= sf.id_max);
        }

        drop(r);

        // FTS: every batch-unique term must be searchable and return exactly 2 docs.
        for term in &[
            "alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel", "india",
            "juliet", "kilo", "lima", "mike", "november", "oscar", "papa", "quebec", "romeo",
            "sierra", "tango",
        ] {
            let n: usize = st
                .token_match("title", term, BoolMode::And, None)
                .unwrap_or_else(|e| panic!("token_match for '{term}': {e}"))
                .iter()
                .map(|b| b.num_rows())
                .sum();
            assert_eq!(n, 2, "term '{term}' should match exactly 2 docs");
        }
    }

    /// A table with storage keeps none of its superfiles in the in-memory
    /// reader cache, which never evicts: not the files its commits wrote,
    /// and not the file a compaction merges them into. The merged file is
    /// read from storage.
    #[tokio::test(flavor = "multi_thread")]
    async fn compact_on_a_storage_table_keeps_nothing_in_the_memory_cache() {
        let dir = TempDir::new().expect("tempdir");
        let st = make_st(&dir);

        // Combined size must clear small_compact_cfg()'s ~10KB floor,
        // or select() emits no job at all.
        commit_ten_small_files(&st);
        assert_eq!(superfile_count(&st), 10);
        assert_eq!(st.inner().options.store.resident_bytes(), 0);

        st.compact_async(&small_compact_cfg())
            .await
            .expect("compact");

        assert!(superfile_count(&st) < 10, "the compaction merged");
        assert_eq!(st.inner().options.store.resident_bytes(), 0);
        let n: usize = st
            .token_match("title", "first", BoolMode::And, None)
            .expect("token_match")
            .iter()
            .map(|b| b.num_rows())
            .sum();
        assert_eq!(n, 10, "one 'first' title per small commit");
    }

    /// Same as the in-memory case, but for a disk-cache-attached table:
    /// the merged superfile is resident in the disk cache once
    /// compaction's own warm lands, with no cold fetch needed.
    #[tokio::test(flavor = "multi_thread")]
    async fn compact_warms_merged_superfile_into_disk_cache() {
        let dir = TempDir::new().expect("tempdir");
        let (st, _storage, cache) = table_with_disk_cache(&dir);
        commit_ten_small_files(&st);

        st.compact_async(&small_compact_cfg())
            .await
            .expect("compact");

        // Queried at once, the test raced the warm.
        let merged_uri = st.reader().expect("reader").manifest().superfiles[0].uri;
        wait_until_cached(&cache, &merged_uri).await;

        let cold_fetches_after_compact = cache.stats().n_cold_fetches;

        // A query against the merged file must not trigger a cold
        // fetch -- it is resident from compaction's own warm-up.
        let n: usize = st
            .token_match("title", "first", BoolMode::And, None)
            .expect("token_match")
            .iter()
            .map(|b| b.num_rows())
            .sum();
        assert_eq!(n, 10, "one 'first' title per small commit");
        assert_eq!(
            cache.stats().n_cold_fetches,
            cold_fetches_after_compact,
            "querying the merged superfile should not cold-fetch -- it \
             should already be warm in the disk cache from compaction"
        );
    }

    /// Vocabulary for realistic term-frequency spread (no `rand` dep).
    const LATENCY_BENCH_WORDS: &[&str] = &[
        "system",
        "storage",
        "query",
        "index",
        "engine",
        "object",
        "table",
        "column",
        "vector",
        "search",
        "cluster",
        "replica",
        "cache",
        "buffer",
        "stream",
        "batch",
        "record",
        "field",
        "schema",
        "partition",
    ];

    fn env_usize(key: &str, default: usize) -> usize {
        env::var(key)
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(default)
    }

    /// Builds one superfile's worth of rows. `shard_tag` is this
    /// superfile's unique narrow term; `broad_term` shows up in 1/3
    /// rows.
    fn latency_bench_shard_batch(
        shard_tag: &str,
        broad_term: &str,
        row_offset: usize,
        n_rows: usize,
    ) -> arrow_array::RecordBatch {
        let titles: Vec<String> = (0..n_rows)
            .map(|local_i| {
                let i = row_offset + local_i;
                // Cheap multiplicative hash, spreads word choice without a rand dep.
                let words: Vec<&str> = (0..5)
                    .map(|k| {
                        let h = (i as u64)
                            .wrapping_mul(2_654_435_761)
                            .wrapping_add(k as u64 * 40_503);
                        LATENCY_BENCH_WORDS[(h % LATENCY_BENCH_WORDS.len() as u64) as usize]
                    })
                    .collect();
                let common = if i.is_multiple_of(3) {
                    format!(" {broad_term}")
                } else {
                    String::new()
                };
                format!("{shard_tag}{common} {} row{i}", words.join(" "))
            })
            .collect();
        let refs: Vec<&str> = titles.iter().map(String::as_str).collect();
        build_title_batch(&refs)
    }

    fn latency_bench_warm_median(
        st: &Supertable,
        query: &str,
        warmup_iters: usize,
        measured_iters: usize,
    ) -> u128 {
        for _ in 0..warmup_iters {
            st.bm25_search(
                "title",
                query,
                10,
                Bm25SearchOptions::new().with_mode(BoolMode::Or),
                None,
            )
            .expect("bm25_search warmup");
        }
        let mut samples = Vec::with_capacity(measured_iters);
        for _ in 0..measured_iters {
            let start = Instant::now();
            st.bm25_search(
                "title",
                query,
                10,
                Bm25SearchOptions::new().with_mode(BoolMode::Or),
                None,
            )
            .expect("bm25_search measured");
            samples.push(start.elapsed().as_micros());
        }
        samples.sort_unstable();
        samples[samples.len() / 2]
    }

    /// Exact match count (unlike `bm25_search`'s top-k), so it catches
    /// old pre-compact files leaking back into results.
    fn latency_bench_count_hits(st: &Supertable, query: &str) -> u64 {
        st.count("title", query, BoolMode::Or).expect("count")
    }

    /// Warm `bm25_search` latency after merging many small superfiles
    /// into one, on a real local-filesystem corpus (no cloud needed).
    /// Scale via env vars: `INFINO_COMPACT_BENCH_TOTAL_MB` (default 500),
    /// `INFINO_COMPACT_BENCH_N_SUPERFILES` (default 40),
    /// `INFINO_COMPACT_BENCH_TARGET_MB` (default = total).
    #[ignore = "perf diagnostic for issue #372/#378; run with --ignored --nocapture"]
    #[tokio::test(flavor = "multi_thread")]
    async fn compact_latency_at_scale() {
        const APPROX_BYTES_PER_DOC: u64 = 90;
        const BROAD_TERM: &str = "broadterm";
        const WARMUP_ITERS: usize = 20;
        const MEASURED_ITERS: usize = 50;

        let total_mb = env_usize("INFINO_COMPACT_BENCH_TOTAL_MB", 500);
        let n_superfiles = env_usize("INFINO_COMPACT_BENCH_N_SUPERFILES", 40);
        let compact_target_mb = env_usize("INFINO_COMPACT_BENCH_TARGET_MB", total_mb.max(1)) as u64;

        let total_docs = (total_mb as u64 * 1_000_000) / APPROX_BYTES_PER_DOC;
        let docs_per_superfile = (total_docs as usize / n_superfiles).max(1);

        let dir = TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("local fs provider"));
        let st =
            Supertable::create(default_supertable_options().with_storage(Arc::clone(&storage)))
                .expect("create supertable");

        let narrow_term = format!("shard{}", n_superfiles / 2);

        for i in 0..n_superfiles {
            let shard_tag = format!("shard{i}");
            let mut w = st.writer().expect("writer");
            w.append(&latency_bench_shard_batch(
                &shard_tag,
                BROAD_TERM,
                i * docs_per_superfile,
                docs_per_superfile,
            ))
            .expect("append");
            w.commit().expect("commit");
        }

        let n_before = st.reader().expect("reader").n_superfiles();
        let docs_before = st.reader().expect("reader").n_docs_total();
        let narrow_hits_before = latency_bench_count_hits(&st, &narrow_term);
        let broad_hits_before = latency_bench_count_hits(&st, BROAD_TERM);
        let narrow_before =
            latency_bench_warm_median(&st, &narrow_term, WARMUP_ITERS, MEASURED_ITERS);
        let broad_before = latency_bench_warm_median(&st, BROAD_TERM, WARMUP_ITERS, MEASURED_ITERS);

        st.compact_async(&CompactionSettings {
            target_superfile_size_mb: compact_target_mb,
            min_fill_percent: 1,
            ..CompactionSettings::default()
        })
        .await
        .expect("compact");

        let n_after = st.reader().expect("reader").n_superfiles();
        assert!(n_after < n_before, "compact should reduce superfile count");

        // No old-file double-counting: doc/hit counts must be identical.
        assert_eq!(st.reader().expect("reader").n_docs_total(), docs_before);
        assert_eq!(
            latency_bench_count_hits(&st, &narrow_term),
            narrow_hits_before
        );
        assert_eq!(latency_bench_count_hits(&st, BROAD_TERM), broad_hits_before);

        let narrow_after =
            latency_bench_warm_median(&st, &narrow_term, WARMUP_ITERS, MEASURED_ITERS);
        let broad_after = latency_bench_warm_median(&st, BROAD_TERM, WARMUP_ITERS, MEASURED_ITERS);

        eprintln!(
            "superfiles: {n_before} -> {n_after}, narrow: {narrow_before}us -> {narrow_after}us, \
             broad: {broad_before}us -> {broad_after}us"
        );

        // Narrow only ever touches one relevant superfile (bloom-skips
        // the rest either way), so it must stay flat regardless of
        // merge count.
        assert!(
            narrow_after <= narrow_before * 2,
            "narrow query regressed: {narrow_before}us -> {narrow_after}us"
        );

        mem::forget(dir);
    }

    /// compact() drops the manifest's superfile count right away, but
    /// the merged-away files stay on disk until a gc() sweep past the
    /// safety gap deletes them.
    #[tokio::test(flavor = "multi_thread")]
    async fn compact_reduces_manifest_count_but_gc_safety_gap_leaves_old_files_on_disk() {
        let dir = TempDir::new().expect("tempdir");
        let st = make_st(&dir);
        let storage = st
            .inner()
            .manifest
            .load_full()
            .options
            .storage
            .clone()
            .expect("storage-backed table");

        for titles in [
            ["alpha first", "alpha second"],
            ["bravo first", "bravo second"],
            ["charlie first", "charlie second"],
            ["delta first", "delta second"],
            ["echo first", "echo second"],
            ["foxtrot first", "foxtrot second"],
            ["golf first", "golf second"],
            ["hotel first", "hotel second"],
            ["india first", "india second"],
            ["juliet first", "juliet second"],
        ] {
            commit_titles(&st, &titles);
        }

        let before_n_superfiles = st.reader().expect("reader").n_superfiles();
        let before_data_objects = storage
            .list_with_prefix_metadata("data")
            .await
            .expect("list data/ before compact")
            .len();
        assert_eq!(before_data_objects, before_n_superfiles);

        st.compact_async(&small_compact_cfg())
            .await
            .expect("compact");

        let after_n_superfiles = st.reader().expect("reader").n_superfiles();
        assert!(
            after_n_superfiles < before_n_superfiles,
            "manifest superfile count must drop right after compact"
        );

        // Old inputs are orphaned, not deleted, until gc() runs.
        let after_data_objects = storage
            .list_with_prefix_metadata("data")
            .await
            .expect("list data/ after compact")
            .len();
        assert_eq!(after_data_objects, before_data_objects + 1);

        // Default 1-day safety gap: everything here is brand new, so
        // gc() deletes nothing yet.
        let default_gap_report = st
            .gc(DEFAULT_GC_SAFETY_GAP)
            .expect("gc with default safety gap");
        assert_eq!(default_gap_report.objects_deleted, 0);
        let after_default_gc_objects = storage
            .list_with_prefix_metadata("data")
            .await
            .expect("list data/ after default-gap gc")
            .len();
        assert_eq!(after_default_gc_objects, before_data_objects + 1);

        // A shrunk safety gap reclaims the orphaned inputs, and disk
        // count catches up with the manifest.
        let zero_gap_report = st.gc(Duration::ZERO).expect("gc with zero safety gap");
        assert!(
            zero_gap_report.objects_deleted > 0,
            "a gc() past the safety gap must reclaim the orphaned pre-merge inputs"
        );
        let after_zero_gap_objects = storage
            .list_with_prefix_metadata("data")
            .await
            .expect("list data/ after zero-gap gc")
            .len();
        assert_eq!(after_zero_gap_objects, after_n_superfiles);

        mem::forget(dir);
    }

    /// A superfile sealed by an abandoned compaction attempt (a merge
    /// that started but never finished) is never unsealed, so
    /// `pack_partition`'s `!sealed_by_other` filter excludes it from
    /// every future compaction pass, forever.
    #[tokio::test(flavor = "multi_thread")]
    async fn superfiles_sealed_by_an_abandoned_compaction_are_stranded_forever() {
        let dir = TempDir::new().expect("tempdir");
        let st = make_st(&dir);

        commit_titles(&st, &["alpha first", "alpha second"]);
        commit_titles(&st, &["bravo first", "bravo second"]);

        let stranded_ids: Vec<Uuid> = st
            .reader()
            .expect("reader")
            .manifest()
            .superfiles
            .iter()
            .map(|s| s.superfile_id)
            .collect();
        assert_eq!(stranded_ids.len(), 2);

        // Simulate a compaction that sealed its inputs then died
        // before committing the merge.
        let wal_store = wal_store_for(&st);
        let abandoned_compaction_id = Uuid::new_v4();
        let sealed_at = Utc::now();
        for id in &stranded_ids {
            tombstones_admin::seal(
                &wal_store,
                *id,
                abandoned_compaction_id,
                sealed_at,
                DEFAULT_STALE_SEAL_TIMEOUT,
            )
            .await
            .expect("seal");
        }

        // New data arrives and a generous compaction config runs.
        commit_titles(&st, &["charlie first", "charlie second"]);
        commit_titles(&st, &["delta first", "delta second"]);

        let cfg = CompactionSettings {
            target_superfile_size_mb: 1024,
            min_fill_percent: 1,
            ..CompactionSettings::default()
        };
        st.compact_async(&cfg)
            .await
            .expect("compact must not error");

        // The two stranded superfiles are still sitting untouched —
        // they can never be merged, so they leak permanently.
        let remaining_ids: HashSet<Uuid> = st
            .reader()
            .expect("reader")
            .manifest()
            .superfiles
            .iter()
            .map(|s| s.superfile_id)
            .collect();
        for id in &stranded_ids {
            assert!(remaining_ids.contains(id));
        }
    }

    // ---- merge admission -------------------------------------------------

    /// A width far above any plausible job count.
    const ABSURD_WIDTH: usize = 4096;

    /// The compactor must re-stamp before a writer may steal, at whatever
    /// threshold is in force.
    ///
    /// Both sides read `writer_steal_timeout`, so a seal the writer could take
    /// over is never one this skips as too young. Reading different numbers —
    /// a hard-coded default here against a configured one there — leaves the
    /// gap between them as a window where a delete lands a bit on a superfile
    /// about to be removed, and the deletion is lost. Checked across a range
    /// of thresholds, because the one in force is configurable and a predicate
    /// that only agrees with the default would say nothing about the rest.
    #[test]
    fn a_re_stamp_never_skips_a_seal_a_writer_could_steal() {
        /// Thresholds either side of the shipped default, including ones below
        /// the re-stamp margin.
        const THRESHOLDS_SECS: [u64; 5] = [10, 45, 90, 120, 600];

        let now = Utc::now();
        for secs in THRESHOLDS_SECS {
            let steals_after = Duration::from_secs(secs);
            let placed_at =
                |age: Duration| now - chrono::Duration::from_std(age).expect("representable");

            assert!(
                seal_may_have_been_stolen(placed_at(steals_after), now, steals_after),
                "a seal old enough for a writer to steal must be re-stamped ({secs}s)"
            );
            assert!(
                seal_may_have_been_stolen(
                    placed_at(steals_after.saturating_sub(SEAL_RESTAMP_MARGIN)),
                    now,
                    steals_after
                ),
                "the margin's worth of life left is already at risk ({secs}s)"
            );
            // Below the margin there is no safe window left to skip in, and
            // the floor at zero makes every seal a candidate — conservative,
            // and the only correct answer when a writer steals sooner than a
            // commit can be relied on to finish.
            let expected = steals_after <= SEAL_RESTAMP_MARGIN;
            assert_eq!(
                seal_may_have_been_stolen(placed_at(Duration::ZERO), now, steals_after),
                expected,
                "a seal just placed, against a {secs}s threshold"
            );
        }
    }

    /// One merge starts whatever the host says. Refusing it would stall
    /// exactly the tables that most need compacting, and there is nothing
    /// running yet for a memory reading to be about.
    #[test]
    fn a_merge_starts_even_when_the_host_is_tight() {
        assert!(admits_another_merge(0, ABSURD_WIDTH, 4, false));
        assert!(
            admits_another_merge(0, 0, 1, false),
            "a zero width still runs one merge at a time"
        );
    }

    /// Past the first, the host decides. This is the half that was dead while
    /// admission ran before any merge had started: every reading saw an idle
    /// machine, so a tight host admitted the full width anyway.
    #[test]
    fn a_tight_host_admits_no_further_merge() {
        assert!(admits_another_merge(1, 4, 3, true));
        assert!(!admits_another_merge(1, 4, 3, false));
    }

    /// The width knob is a hard cap: the runner may admit fewer when the host
    /// is tight, never more than asked for.
    #[test]
    fn merges_in_flight_never_exceed_the_width_knob() {
        assert!(!admits_another_merge(3, 3, 61, true));
        assert!(!admits_another_merge(1, 1, 5, true));
    }

    /// A pass never starts work it did not plan, which is why no separate
    /// ceiling on the width is needed.
    #[test]
    fn no_merge_starts_without_planned_work() {
        assert!(!admits_another_merge(0, ABSURD_WIDTH, 0, true));
        assert!(!admits_another_merge(2, ABSURD_WIDTH, 0, true));
    }

    /// The reserve the cases below encode, written out rather than read from
    /// [`MERGE_MEMORY_RESERVE_PERCENT`]: a test that takes its inputs from the
    /// value it is checking moves with a wrong edit instead of failing on it.
    const SHIPPED_RESERVE_PERCENT: u64 = 40;
    /// One point under the reserve — the widest share that must be denied.
    const UNDER_RESERVE_PERCENT: u64 = 39;
    /// A host with nothing else on it.
    const IDLE_HOST_PERCENT: u64 = 100;
    /// A host with nothing left.
    const EXHAUSTED_HOST_PERCENT: u64 = 0;

    /// Free share of a synthetic 100 GiB host, as the two readings the
    /// decision takes. Fixed inputs: the running machine's own memory is not
    /// an input here, so the test cannot flake when the host itself sits near
    /// the reserve, and nothing re-derives the predicate's arithmetic.
    fn host_at(free_percent: u64) -> (Option<u64>, Option<u64>) {
        const SYNTHETIC_HOST_BYTES: u64 = 100 * 1024 * 1024 * 1024;
        (
            Some(SYNTHETIC_HOST_BYTES / 100 * free_percent),
            Some(SYNTHETIC_HOST_BYTES),
        )
    }

    /// The admission decision follows the host's free share against the
    /// reserve, and admits at exactly the reserve rather than only above it.
    /// The 40/39 pair pins both the constant and the comparison: lower the
    /// reserve and the first assertion fails, tighten `>=` to `>` and the
    /// second does.
    ///
    /// Nothing here depends on what a merge costs per byte, which is a
    /// function of term cardinality, posting density and which indexes a table
    /// carries — none of it knowable from a job's byte count.
    #[test]
    fn room_for_another_merge_is_judged_against_the_host() {
        assert_eq!(
            MERGE_MEMORY_RESERVE_PERCENT, SHIPPED_RESERVE_PERCENT,
            "the shares below are written against a {SHIPPED_RESERVE_PERCENT}% reserve"
        );

        let (available, total) = host_at(SHIPPED_RESERVE_PERCENT);
        assert!(
            has_room_for_another_merge(available, total),
            "a host exactly at the reserve still admits"
        );
        let (available, total) = host_at(UNDER_RESERVE_PERCENT);
        assert!(
            !has_room_for_another_merge(available, total),
            "a host one point under the reserve does not"
        );
        let (available, total) = host_at(IDLE_HOST_PERCENT);
        assert!(has_room_for_another_merge(available, total), "an idle host");
        let (available, total) = host_at(EXHAUSTED_HOST_PERCENT);
        assert!(
            !has_room_for_another_merge(available, total),
            "an exhausted host"
        );
    }

    /// A gibibyte, for the charge tests' synthetic host.
    const GIB: u64 = 1024 * 1024 * 1024;
    /// Bytes of the synthetic host the charge tests run against.
    const CHARGED_HOST_BYTES: u64 = 100 * GIB;
    /// What each merge in the charge tests is charged, as the output it
    /// holds until its commit: three of them bring the modeled headroom
    /// under the 40% reserve.
    const CHARGED_MERGE_BYTES: u64 = 30 * GIB;

    /// Between a merge's admission and the reading that shows its
    /// allocation, the charge stands in for it; once the reading has moved,
    /// the smaller of the two governs.
    #[test]
    fn room_charges_what_has_not_landed() {
        let idle = Some((CHARGED_HOST_BYTES, CHARGED_HOST_BYTES));
        let baseline = Some(CHARGED_HOST_BYTES);
        assert!(room_with_charges(idle, baseline, 0), "nothing charged");
        assert!(
            room_with_charges(idle, baseline, 2 * CHARGED_MERGE_BYTES),
            "two charged leave the modeled headroom at the reserve"
        );
        assert!(
            !room_with_charges(idle, baseline, 3 * CHARGED_MERGE_BYTES),
            "three charged leave too little, however idle the reading"
        );
        let landed = Some((
            CHARGED_HOST_BYTES - 2 * CHARGED_MERGE_BYTES,
            CHARGED_HOST_BYTES,
        ));
        assert!(
            room_with_charges(landed, baseline, 2 * CHARGED_MERGE_BYTES),
            "charges that landed are not counted twice"
        );
        let grown = Some((CHARGED_HOST_BYTES / 10, CHARGED_HOST_BYTES));
        assert!(
            !room_with_charges(grown, baseline, CHARGED_MERGE_BYTES),
            "allocations past their charge are what the reading says"
        );
        assert!(
            !room_with_charges(idle, None, 3 * CHARGED_MERGE_BYTES),
            "with no baseline yet the reading stands in for it"
        );
        assert!(
            room_with_charges(None, baseline, u64::MAX),
            "an unreadable host never throttles"
        );
    }

    /// A merge is charged its inputs, its output, the rows it holds decoded,
    /// and the per-row bookkeeping an indexed merge keeps; a merge with no
    /// index carries rows through.
    #[test]
    fn a_merge_is_charged_its_inputs_output_and_indexed_rows() {
        let job = CompactionJob {
            partition_key: Vec::new(),
            inputs: Vec::new(),
            estimated_output_bytes: 5,
            input_bytes: 7,
            live_docs: 3,
            input_live_docs: Vec::new(),
            input_rows: None,
            merge_input_mb: None,
        };
        let mapped = job.input_bytes + job.estimated_output_bytes;
        // Its rows held twice, at the stored bytes each holds.
        let decoded = 2 * job.live_docs * (job.input_bytes / job.live_docs);
        assert_eq!(
            expected_merge_footprint(&job, &MergeMemory::default()),
            mapped + decoded
        );
        assert_eq!(
            expected_merge_footprint(&job, &INDEXED),
            mapped + decoded + job.live_docs * INDEXED_MERGE_ROW_BYTES
        );
    }

    /// A merge of a wide table is charged the rows it decodes, up to the
    /// window a merge holds of them at once: a narrow table's rows in full,
    /// a wide one's capped at the window however many rows it has.
    /// A merge is held back while its temp files would not fit the table's
    /// share of the disk budget beside those of the merges in flight. A
    /// merge that has finished holds its output alone, and one whose batch
    /// has committed holds nothing.
    #[tokio::test]
    async fn a_merge_waits_for_temp_file_room_beside_the_merges_in_flight() {
        const OUTPUT_BYTES: u64 = 100;
        // Room for one merge's temp files and one finished output, not two
        // merges at once.
        const SHARE: u64 = OUTPUT_BYTES * MERGE_TEMP_FILES_PER_OUTPUT_BYTE + OUTPUT_BYTES;
        let job = CompactionJob {
            estimated_output_bytes: OUTPUT_BYTES,
            ..CompactionJob::default()
        };
        let mut charges = MergeCharges::new(MergeMemory::default());
        assert!(charges.temp_files_fit(&job, SHARE));

        let mut merging = JoinSet::new();
        let merged = PreparedJob {
            input_ids: Vec::new(),
            compaction_id: Uuid::new_v4(),
            sealed_at: Utc::now(),
            carried_sidecar: None,
            sealed: Vec::new(),
            new_entries: Vec::new(),
            pending_storage_writes: Vec::new(),
            bytes_for_store: None,
            bytes_for_cache: None,
            merged_superfile_id: Uuid::new_v4(),
            term_contributions: Vec::new(),
            scratch: None,
        };
        let task = merging.spawn(async move { (0usize, Ok(merged)) });
        charges.admit(task.id(), 0, &job, None);
        assert!(!charges.temp_files_fit(&job, SHARE), "one is running");

        let joined = merging.join_next_with_id().await.expect("the merge");
        charges.settle(joined).expect("joined").1.expect("merged");
        assert!(charges.temp_files_fit(&job, SHARE), "it holds its output");

        charges.batch_started([0].into_iter());
        charges.batch_done();
        assert!(charges.temp_files_fit(&job, OUTPUT_BYTES * MERGE_TEMP_FILES_PER_OUTPUT_BYTE));
    }

    /// A vector table's merge is charged the rows its cells train on, up to
    /// the most rows whose cells train at once.
    #[test]
    fn a_merge_is_charged_the_rows_its_cells_train_on() {
        const VECTOR_BYTES: u64 = 3_072;
        const ROWS: u64 = 4_000_000;
        let memory = MergeMemory {
            training_row_bytes: VECTOR_BYTES,
            ..MergeMemory::default()
        };
        let held = |live_docs| memory.footprint(0, 0, live_docs, live_docs, 1);
        assert_eq!(held(0), 0);
        assert_eq!(held(ROWS), ROWS / 4 * VECTOR_BYTES);
        let most = PARALLEL_MERGE_MAX_ROWS as u64;
        assert_eq!(held(10 * most), held(most));
        assert_eq!(MergeMemory::default().footprint(0, 0, ROWS, ROWS, 1), 0);
    }

    #[test]
    fn a_merge_is_charged_its_decoded_rows_up_to_the_window() {
        let job = |live_docs| CompactionJob {
            estimated_output_bytes: 5,
            input_bytes: 7,
            live_docs,
            ..CompactionJob::default()
        };
        let narrow = MergeMemory {
            row_bytes: NARROW_ROW_BYTES,
            ..MergeMemory::default()
        };
        /// Rows of the small merge: fewer than a row group.
        const ROWS: u64 = 1_000;
        let mapped = job(ROWS).input_bytes + job(ROWS).estimated_output_bytes;
        // The encoder's row group and an input's batch: with one input,
        // every row twice.
        let held = 2 * ROWS;
        assert_eq!(
            expected_merge_footprint(&job(ROWS), &narrow),
            mapped + held * NARROW_ROW_BYTES
        );
        let wide = MergeMemory {
            row_bytes: WIDE_ROW_BYTES,
            ..MergeMemory::default()
        };
        assert_eq!(
            expected_merge_footprint(&job(ROWS), &wide),
            mapped + held * WIDE_ROW_BYTES
        );
        assert_eq!(
            expected_merge_footprint(&job(10_000_000), &wide),
            mapped + MERGE_DECODED_WINDOW_BYTES
        );
    }

    /// A merge is charged a writer and a decoder for each column it writes
    /// at once: every column of a narrow table, a pass's of a wide one
    /// however wide. A merge with no rows writes none.
    #[test]
    fn a_merge_is_charged_the_columns_it_writes_at_once() {
        let job = |live_docs| CompactionJob {
            estimated_output_bytes: 5,
            input_bytes: 7,
            live_docs,
            ..CompactionJob::default()
        };
        let narrow = MergeMemory {
            fields: NARROW_FIELDS,
            ..MergeMemory::default()
        };
        assert_eq!(
            expected_merge_footprint(&job(1_000), &narrow),
            12 + NARROW_FIELDS * MERGE_COLUMN_BYTES
        );
        let wide = MergeMemory {
            fields: WIDE_FIELDS,
            ..MergeMemory::default()
        };
        let wider = MergeMemory {
            fields: 10 * WIDE_FIELDS,
            ..MergeMemory::default()
        };
        assert_eq!(
            expected_merge_footprint(&job(1_000), &wide),
            12 + PASS_FIELDS as u64 * MERGE_COLUMN_BYTES
        );
        assert_eq!(
            expected_merge_footprint(&job(1_000), &wider),
            expected_merge_footprint(&job(1_000), &wide),
            "past a pass, the width does not change what a merge holds"
        );
        assert_eq!(expected_merge_footprint(&job(0), &wide), 12);
    }

    /// A merge is charged its inputs' footers, which it holds open from its
    /// start to its end: a column of each input's.
    #[test]
    fn a_merge_is_charged_its_inputs_footers() {
        let wide = MergeMemory {
            fields: WIDE_FIELDS,
            ..MergeMemory::default()
        };
        let job = |inputs: u128| CompactionJob {
            inputs: (0..inputs).map(Uuid::from_u128).collect(),
            ..CompactionJob::default()
        };
        assert_eq!(expected_merge_footprint(&job(0), &wide), 0);
        assert_eq!(
            expected_merge_footprint(&job(300), &wide),
            300 * WIDE_FIELDS * INPUT_FOOTER_BYTES_PER_COLUMN
        );
        assert_eq!(
            expected_merge_footprint(&job(300), &MergeMemory::default()),
            0,
            "a table of no columns holds no footers"
        );
    }

    /// A merge writing its rows in an order of its own is charged the input
    /// rows a pass reads before ordering them, up to what a pass reads at
    /// once, the order and each row's place, and a column chunk of offset
    /// index for each column of each input row group. A merge with no rows
    /// is charged none of it.
    #[test]
    fn a_gathered_merge_is_charged_its_order_reads_and_offset_index() {
        let job = |live_docs, inputs: u128| CompactionJob {
            inputs: (0..inputs).map(Uuid::from_u128).collect(),
            live_docs,
            ..CompactionJob::default()
        };
        let plain = MergeMemory {
            row_bytes: GATHERED_ROW_BYTES,
            fields: NARROW_FIELDS,
            ..MergeMemory::default()
        };
        let gathered = MergeMemory {
            gathered: true,
            ..plain
        };
        let extra = |live_docs, inputs| {
            expected_merge_footprint(&job(live_docs, inputs), &gathered)
                - expected_merge_footprint(&job(live_docs, inputs), &plain)
        };
        assert_eq!(extra(0, 3), 0, "a merge with no rows reads none");
        let live_docs = 3 * DEFAULT_ROW_GROUP_ROWS as u64 + 1;
        assert_eq!(
            extra(live_docs, 3),
            live_docs * GATHERED_MERGE_ROW_BYTES
                + MERGE_GATHERED_READ_BYTES
                + (4 + 3) * NARROW_FIELDS * OFFSET_INDEXED_CHUNK_BYTES
        );
        // A few rows read whole: a pass holds what they decode to.
        let few = 10;
        assert_eq!(
            extra(few, 1),
            few * GATHERED_MERGE_ROW_BYTES
                + few * GATHERED_ROW_BYTES
                + (1 + 1) * NARROW_FIELDS * OFFSET_INDEXED_CHUNK_BYTES
        );
    }

    /// A decoded row of the gathered fixture: long enough that a pass of
    /// several row groups of them passes what a pass reads at once.
    const GATHERED_ROW_BYTES: u64 = 2_000;

    /// A table's merges are charged its width: the scalar schema's decoded
    /// row and its columns, and whether it carries an index.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_tables_merges_are_charged_its_width() {
        let dir = TempDir::new().expect("tempdir");
        let st = make_st(&dir);
        let memory = st.merge_memory(None);
        let scalar_schema = st.inner().manifest.load().scalar_schema();
        assert_eq!(memory.row_bytes, null_row_bytes(&scalar_schema));
        assert!(memory.row_bytes > 0);
        assert_eq!(memory.fields, scalar_schema.fields().len() as u64);
        assert!(memory.indexed, "the default table indexes its title");
        assert!(!memory.gathered, "the default table has no vector index");
        assert_eq!(memory.limit, None, "an unread host sets no limit");
        let gib = 1u64 << 30;
        assert_eq!(
            st.merge_memory(Some((10 * gib, 16 * gib))).limit,
            Some(10 * gib * (100 - MERGE_MEMORY_RESERVE_PERCENT) / 100)
        );
    }

    /// A host whose memory cannot be read does not throttle: there is nothing
    /// to throttle against, and a derived width is already 1 there, so the
    /// only way to reach this path is a width an operator set explicitly.
    /// A zero total is a nonsense reading rather than an absent one, and is
    /// the one case that denies.
    #[test]
    fn an_unreadable_host_does_not_throttle() {
        const SOME_BYTES: u64 = 1024 * 1024 * 1024;
        assert!(has_room_for_another_merge(None, None));
        assert!(has_room_for_another_merge(None, Some(SOME_BYTES)));
        assert!(has_room_for_another_merge(Some(SOME_BYTES), None));
        assert!(!has_room_for_another_merge(Some(SOME_BYTES), Some(0)));
    }

    /// The growth trigger: no growth never fires, below the fraction waits, at
    /// or above it fires, and a watermark of 0 (fresh/upgraded table) fires
    /// once.
    #[test]
    fn corpus_growth_recalibration_trigger() {
        assert!(!corpus_grew_enough(1_000, 1_000, 0.5), "no growth");
        assert!(
            !corpus_grew_enough(900, 1_000, 0.5),
            "a shrink is not growth"
        );
        assert!(!corpus_grew_enough(1_400, 1_000, 0.5), "+40% < 50%");
        assert!(corpus_grew_enough(1_500, 1_000, 0.5), "+50% == threshold");
        assert!(corpus_grew_enough(2_500, 1_000, 0.5), "+150% > 50%");

        // A watermark of 0 (fresh table or older manifest) recalibrates once.
        assert!(corpus_grew_enough(1, 0, 0.5));
        assert!(
            !corpus_grew_enough(0, 0, 0.5),
            "an empty table has nothing to calibrate"
        );

        // fraction 0.0 fires on any growth, but not on none.
        assert!(corpus_grew_enough(1_001, 1_000, 0.0));
        assert!(!corpus_grew_enough(1_000, 1_000, 0.0));
    }

    // ---- concurrent jobs ------------------------------------------------

    /// Merges in flight when a test exercises the concurrent path. Four is
    /// enough to hold several at once without needing a large fixture.
    const TEST_CONCURRENT_JOBS: usize = 4;

    /// Write a table at `dir` whose superfiles the selector packs into several
    /// jobs.
    ///
    /// Two calls never write the same bytes. Every row's `_id` carries the
    /// millisecond it was minted, so each superfile's compressed size moves
    /// with how fast the appends ran, and a few hundred bytes per superfile is
    /// enough to move a job boundary under the 1 MiB target. A test comparing
    /// two passes runs them over copies of one table, not two separate writes.
    fn write_a_fragmented_table(dir: &TempDir) -> Supertable {
        let st = make_st(dir);

        // Each superfile must be big enough that a handful overflow the 1 MiB
        // target, so the selector emits more than one job and the concurrent
        // path is exercised rather than degenerating to a single merge.
        let commit_bulk = |titles: &[&str]| {
            let mut w = st.writer().expect("writer");
            for _ in 0..4096 {
                w.append(&build_title_batch(titles)).expect("append");
            }
            w.commit().expect("commit");
        };
        // Thirty-two superfiles: the packer fills several 1 MiB jobs from them,
        // which is what makes running them concurrently meaningful.
        for round in 0..2 {
            for term in [
                "alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel", "india",
                "juliet", "kilo", "lima", "mike", "november", "oscar", "papa",
            ] {
                commit_bulk(&[
                    &format!("{term} first {round}"),
                    &format!("{term} second {round}"),
                ]);
            }
        }
        st
    }

    /// Each superfile's id and byte size: what the packer plans jobs from.
    fn planner_inputs(st: &Supertable) -> Vec<(Uuid, u64)> {
        let reader = st.reader().expect("reader");
        let mut inputs: Vec<(Uuid, u64)> = reader
            .manifest()
            .get_all_superfiles()
            .iter()
            .map(|e| {
                let size = e.subsection_offsets.as_ref().map_or(0, |o| o.total_size);
                (e.superfile_id, size)
            })
            .collect();
        inputs.sort_unstable();
        inputs
    }

    /// Compact `st` at `concurrency` and report what the pass produced: total
    /// docs, the per-superfile doc counts, and how many manifest generations
    /// the pass burned.
    async fn compact_and_measure(st: &Supertable, concurrency: usize) -> (u64, Vec<u64>, u64) {
        let cfg = CompactionSettings {
            max_concurrent_jobs: Some(concurrency),
            ..small_compact_cfg()
        };
        let before = st.manifest_id();
        st.compact_async(&cfg).await.expect("compact");
        let generations = st.manifest_id() - before;

        let reader = st.reader().expect("reader");
        let total = reader.n_docs_total();
        let mut per_superfile: Vec<u64> = reader
            .manifest()
            .get_all_superfiles()
            .iter()
            .map(|e| e.n_docs)
            .collect();
        per_superfile.sort_unstable();
        (total, per_superfile, generations)
    }

    /// The gate on running jobs concurrently: a wider pass must land the same
    /// table. Same doc count, same superfile shape — the plan is identical, so
    /// only the order the merges run in changed.
    ///
    /// Both passes run over copies of one written table, so they plan from
    /// the same bytes; see [`write_a_fragmented_table`] for why two separate
    /// writes would not.
    ///
    /// Commit count is bounded rather than pinned. A merge commits as soon as
    /// it is ready and takes along whatever else has finished, so how many
    /// CASes a pass spends depends on how its merges interleave.
    #[tokio::test(flavor = "multi_thread")]
    async fn concurrent_jobs_land_the_same_table_as_a_serial_pass() {
        let serial_dir = TempDir::new().expect("tempdir");
        let serial = write_a_fragmented_table(&serial_dir);
        let concurrent_dir = TempDir::new().expect("tempdir");
        copy_dir_recursive(serial_dir.path(), concurrent_dir.path());
        let concurrent = open_st(&concurrent_dir);
        assert_eq!(
            planner_inputs(&serial),
            planner_inputs(&concurrent),
            "both passes must plan from the same superfiles"
        );

        let (serial_docs, serial_shape, serial_generations) = compact_and_measure(&serial, 1).await;
        let (concurrent_docs, concurrent_shape, concurrent_generations) =
            compact_and_measure(&concurrent, TEST_CONCURRENT_JOBS).await;

        assert!(
            serial_generations >= 2,
            "fixture must plan more than one job to be a real test of batching, \
             got {serial_generations} generations"
        );
        assert_eq!(
            serial_docs, concurrent_docs,
            "a concurrent pass must preserve every doc"
        );
        assert_eq!(
            serial_shape, concurrent_shape,
            "a concurrent pass must produce the same superfiles as a serial one"
        );
        // Commit count is not asserted beyond this bound. A merge commits as
        // soon as it is ready, taking along whatever else has finished, so how
        // many CASes a pass spends depends on how its merges interleave. What
        // must hold either way: every commit lands at least one job, so a pass
        // never spends more CASes than it planned jobs, and each job produces
        // one superfile.
        assert!(
            concurrent_generations <= concurrent_shape.len() as u64,
            "{concurrent_generations} commits for {} jobs",
            concurrent_shape.len()
        );
        assert!(
            concurrent_generations <= serial_generations,
            "committing early must not cost more CASes than a serial pass: \
             {concurrent_generations} vs {serial_generations}"
        );
    }

    /// One job failing must not cost the others their merges. The failure
    /// here is an input that vanished between planning and preparing, which
    /// `prepare_compaction_job` reports as `SuperfileNotFound`.
    ///
    /// The surviving job still commits, and the error still surfaces.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_failed_job_still_lets_the_others_commit() {
        let dir = TempDir::new().expect("tempdir");
        let st = make_st(&dir);
        for term in ["alpha", "bravo", "charlie", "delta"] {
            commit_titles(&st, &[&format!("{term} first"), &format!("{term} second")]);
        }
        let live: Vec<Uuid> = listed_ids(&st);
        assert_eq!(live.len(), 4, "fixture");

        // Two jobs in flight: the first names a superfile that is not in the
        // manifest, the second is real.
        let doomed = CompactionJob {
            partition_key: Vec::new(),
            inputs: vec![Uuid::new_v4(), live[0]],
            ..CompactionJob::default()
        };
        let good = CompactionJob {
            partition_key: Vec::new(),
            inputs: vec![live[1], live[2]],
            ..CompactionJob::default()
        };

        let err = st
            .run_compaction_jobs(vec![doomed, good], DEFAULT_STALE_SEAL_TIMEOUT, 2)
            .await
            .expect_err("the doomed job must surface its error");
        assert!(
            matches!(err, CompactionError::SuperfileNotFound(_)),
            "unexpected error: {err:?}"
        );

        // The healthy job committed anyway: its two inputs are gone, replaced
        // by one merged superfile, and the untouched fourth is still listed.
        let after: Vec<Uuid> = st
            .reader()
            .expect("reader")
            .manifest()
            .get_all_superfiles()
            .iter()
            .map(|e| e.superfile_id)
            .collect();
        assert!(
            !after.contains(&live[1]) && !after.contains(&live[2]),
            "the healthy job's inputs must have been merged away"
        );
        assert!(
            after.contains(&live[0]) && after.contains(&live[3]),
            "the failed job must not have touched anything"
        );
    }

    /// Superfile ids the table lists, in manifest order.
    fn listed_ids(st: &Supertable) -> Vec<Uuid> {
        st.reader()
            .expect("reader")
            .manifest()
            .get_all_superfiles()
            .iter()
            .map(|e| e.superfile_id)
            .collect()
    }

    /// Jobs in the dropped-batch tests. More than [`MAX_FAILURES_IN_A_ROW`],
    /// so a pass that stops at the cap leaves one job never started.
    const DROP_TEST_JOBS: usize = MAX_FAILURES_IN_A_ROW + 1;
    /// Arms a fault for every pointer swap the dropped-batch tests can make.
    const EVERY_POINTER_SWAP: usize = 1_000;
    /// Faults a pass stopped by the cap can fire: the cap's own, and one more
    /// from a merge admitted while the capping commit was still out. With one
    /// merge at a time the pass admits the next merge once a commit has been
    /// out for [`MERGE_ADMIT_SETTLE`], before it knows that commit failed, and
    /// that merge then finishes and commits like any merge running when the
    /// cap is reached. Whether it was admitted depends on how long the commit
    /// took, so a test can count on either number but not on one of them.
    const MAX_FAULTS_AT_THE_CAP: usize = MAX_FAILURES_IN_A_ROW + 1;
    /// Jobs in the tests that stop at the cap: one more than the merge the
    /// capping commit may let in, so the last job is never started however
    /// the timing falls.
    const CAP_TEST_JOBS: usize = MAX_FAULTS_AT_THE_CAP + 1;

    /// A table over fault storage holding `jobs` pairs of mergeable
    /// superfiles, with one two-input job per pair.
    fn fault_st_with_pair_jobs(
        dir: &TempDir,
        jobs: usize,
    ) -> (Arc<FaultStorage>, Supertable, Vec<CompactionJob>) {
        let local: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let faults = FaultStorage::wrap(local);
        let storage: Arc<dyn StorageProvider> = Arc::<FaultStorage>::clone(&faults);
        let st = Supertable::create(default_supertable_options().with_storage(storage))
            .expect("create supertable");
        let planned = pair_jobs(&st, jobs);
        (faults, st, planned)
    }

    /// Commit `jobs` pairs of mergeable superfiles to `st`, and plan one
    /// two-input job per pair.
    fn pair_jobs(st: &Supertable, jobs: usize) -> Vec<CompactionJob> {
        for i in 0..jobs * PAIR {
            commit_titles(st, &[&format!("doc{i} first"), &format!("doc{i} second")]);
        }
        let live = listed_ids(st);
        assert_eq!(live.len(), jobs * PAIR, "fixture");
        live.chunks(PAIR)
            .map(|pair| CompactionJob {
                partition_key: Vec::new(),
                inputs: pair.to_vec(),
                ..CompactionJob::default()
            })
            .collect()
    }

    /// A seal that lands after planning is a race the plan could not see.
    /// The job it hits is dropped and the rest of the pass commits; the
    /// pass reports the drop rather than failing on it.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_seal_placed_after_planning_drops_only_that_job() {
        let dir = TempDir::new().expect("tempdir");
        let st = make_st(&dir);
        let jobs = pair_jobs(&st, 2);
        let held = jobs[1].inputs[0];
        tombstones_admin::seal(
            &wal_store_for(&st),
            held,
            Uuid::new_v4(),
            Utc::now(),
            DEFAULT_STALE_SEAL_TIMEOUT,
        )
        .await
        .expect("seal as a foreign compaction");

        let dropped = st
            .run_compaction_jobs_with(jobs, DEFAULT_STALE_SEAL_TIMEOUT, 1, || None)
            .await
            .expect("the pass succeeds");
        assert_eq!(dropped, 1, "the job on the held input is reported dropped");
        let after = listed_ids(&st);
        assert_eq!(after.len(), 3, "one pair merged, the other pair untouched");
        assert!(after.contains(&held));
    }

    /// A storage error on one batch's commit costs that batch only. The
    /// failure is the provider's own retries running out on the pointer PUT,
    /// which is how a GCS 5xx reaches the commit. The rest of the pass still
    /// commits, and the pass reports the job it dropped.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_storage_error_on_one_commit_drops_only_that_batch() {
        let dir = TempDir::new().expect("tempdir");
        let (faults, st, jobs) = fault_st_with_pair_jobs(&dir, DROP_TEST_JOBS);
        let dropped_inputs = jobs[0].inputs.clone();
        faults.fail(FaultOp::PutIfMatch, POINTER_PATH, 1);

        // Serial, so each job is its own batch and the first commit fails.
        let dropped = st
            .run_compaction_jobs(jobs, DEFAULT_STALE_SEAL_TIMEOUT, 1)
            .await
            .expect("one dropped batch must not fail the pass");

        assert_eq!(faults.fired(), 1, "the pointer PUT failed once");
        assert_eq!(dropped, 1, "the pass reports the dropped job");
        let listed = listed_ids(&st);
        assert_eq!(
            listed.len(),
            PAIR + DROP_TEST_JOBS - 1,
            "every other job merged its pair into one superfile: {listed:?}"
        );
        let wal_store = plain_wal_store(&dir);
        for id in &dropped_inputs {
            assert!(
                listed.contains(id),
                "the dropped job's {id} is still listed"
            );
            assert!(
                !is_sealed(&wal_store, *id).await,
                "the dropped job's {id} must be unsealed"
            );
        }
    }

    /// Batches that keep failing stop the pass from starting more. The pass
    /// returns an error, the job it never started is left as it was, and no
    /// seal is left behind.
    #[tokio::test(flavor = "multi_thread")]
    async fn failures_in_a_row_stop_the_pass() {
        let dir = TempDir::new().expect("tempdir");
        let (faults, st, jobs) = fault_st_with_pair_jobs(&dir, CAP_TEST_JOBS);
        let all_inputs: Vec<Uuid> = jobs.iter().flat_map(|j| j.inputs.clone()).collect();
        faults.fail(FaultOp::PutIfMatch, POINTER_PATH, EVERY_POINTER_SWAP);

        let err = st
            .run_compaction_jobs(jobs, DEFAULT_STALE_SEAL_TIMEOUT, 1)
            .await
            .expect_err("a pass that stopped early must not read as a success");

        assert!(
            matches!(err, CompactionError::BatchDropped(_)),
            "unexpected error: {err:?}"
        );
        let fired = faults.fired();
        assert!(
            (MAX_FAILURES_IN_A_ROW..=MAX_FAULTS_AT_THE_CAP).contains(&fired),
            "the pass stops at the cap and starts no job after the one the capping commit \
             let in: {fired} faults"
        );
        let listed = listed_ids(&st);
        let wal_store = plain_wal_store(&dir);
        for id in &all_inputs {
            assert!(listed.contains(id), "{id} must still be listed");
            assert!(!is_sealed(&wal_store, *id).await, "{id} must be unsealed");
        }
    }

    /// A failure that is not one batch's own still ends the pass at once:
    /// refused credentials would fail every commit after it too.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_systemic_commit_error_still_ends_the_pass() {
        let dir = TempDir::new().expect("tempdir");
        let (faults, st, jobs) = fault_st_with_pair_jobs(&dir, DROP_TEST_JOBS);
        faults.fail_with(
            FaultKind::PermissionDenied,
            FaultOp::PutIfMatch,
            POINTER_PATH,
            EVERY_POINTER_SWAP,
        );

        let err = st
            .run_compaction_jobs(jobs, DEFAULT_STALE_SEAL_TIMEOUT, 1)
            .await
            .expect_err("refused credentials must end the pass");

        assert!(
            matches!(err, CompactionError::Commit(_)),
            "unexpected error: {err:?}"
        );
        assert_eq!(faults.fired(), 1, "no commit is tried after the first");
    }

    /// Superfile bytes a merge uploads before its commit.
    const SUPERFILE_UPLOAD: &str = ".sf.parquet";

    /// Asserts every input is still listed and unsealed.
    async fn assert_untouched(dir: &TempDir, st: &Supertable, inputs: &[Uuid]) {
        let listed = listed_ids(st);
        let wal_store = plain_wal_store(dir);
        for id in inputs {
            assert!(listed.contains(id), "{id} must still be listed");
            assert!(!is_sealed(&wal_store, *id).await, "{id} must be unsealed");
        }
    }

    /// A batch that commits resets the failures in a row, so failures either
    /// side of it do not add up to the cap.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_commit_between_failures_resets_the_count() {
        let dir = TempDir::new().expect("tempdir");
        // Two failures, a commit, then two more: one short of the cap each side.
        let jobs_count = 2 * (MAX_FAILURES_IN_A_ROW - 1) + 1;
        let (faults, st, jobs) = fault_st_with_pair_jobs(&dir, jobs_count);
        let committed_inputs = jobs[MAX_FAILURES_IN_A_ROW - 1].inputs.clone();
        faults.fail(FaultOp::PutIfMatch, POINTER_PATH, MAX_FAILURES_IN_A_ROW - 1);
        // Hooks fire one per pointer swap, so the last one re-arms the
        // failures on the swap after the commit.
        for _ in 0..MAX_FAILURES_IN_A_ROW {
            faults.before(FaultOp::PutIfMatch, POINTER_PATH, || {});
        }
        let rearm = Arc::clone(&faults);
        faults.before(FaultOp::PutIfMatch, POINTER_PATH, move || {
            rearm.fail(FaultOp::PutIfMatch, POINTER_PATH, MAX_FAILURES_IN_A_ROW - 1);
        });

        let dropped = st
            .run_compaction_jobs(jobs, DEFAULT_STALE_SEAL_TIMEOUT, 1)
            .await
            .expect("failures split by a commit must not stop the pass");

        assert_eq!(dropped, jobs_count - 1, "every other job was dropped");
        assert_eq!(faults.fired(), jobs_count - 1);
        let listed = listed_ids(&st);
        for id in &committed_inputs {
            assert!(!listed.contains(id), "the committed job merged {id} away");
        }
    }

    /// A storage error uploading one merge's output drops only that job, as a
    /// dropped commit does, and the rest of the pass still commits.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_storage_error_on_one_upload_drops_only_that_job() {
        let dir = TempDir::new().expect("tempdir");
        let (faults, st, jobs) = fault_st_with_pair_jobs(&dir, DROP_TEST_JOBS);
        let dropped_inputs = jobs[0].inputs.clone();
        faults.fail(FaultOp::PutAtomic, SUPERFILE_UPLOAD, 1);

        let dropped = st
            .run_compaction_jobs(jobs, DEFAULT_STALE_SEAL_TIMEOUT, 1)
            .await
            .expect("one failed upload must not fail the pass");

        assert_eq!(faults.fired(), 1, "the upload failed once");
        assert_eq!(dropped, 1, "the pass reports the dropped job");
        assert_eq!(listed_ids(&st).len(), PAIR + DROP_TEST_JOBS - 1);
        assert_untouched(&dir, &st, &dropped_inputs).await;
    }

    /// A storage error writing the term index inside a commit keeps its kind,
    /// so it drops only that batch like one on the pointer swap.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_storage_error_on_the_term_index_drops_only_that_batch() {
        let dir = TempDir::new().expect("tempdir");
        let (faults, st, jobs) = fault_st_with_pair_jobs(&dir, DROP_TEST_JOBS);
        let dropped_inputs = jobs[0].inputs.clone();
        faults.fail(FaultOp::PutAtomic, TERM_INDEX_PREFIX, 1);

        let dropped = st
            .run_compaction_jobs(jobs, DEFAULT_STALE_SEAL_TIMEOUT, 1)
            .await
            .expect("one failed term-index write must not fail the pass");

        assert_eq!(faults.fired(), 1, "the term-index write failed once");
        assert_eq!(dropped, 1, "the pass reports the dropped job");
        assert_eq!(listed_ids(&st).len(), PAIR + DROP_TEST_JOBS - 1);
        assert_untouched(&dir, &st, &dropped_inputs).await;
    }

    /// The slice and tier objects the table's term index names.
    async fn term_index_objects(st: &Supertable) -> HashSet<ContentHash> {
        let manifest = st.inner().manifest.load_full();
        let storage = manifest.options.storage.as_ref().expect("storage");
        let root = term_index::load_root(
            storage.as_ref(),
            manifest.term_index_ref().expect("a term index"),
        )
        .await
        .expect("root");
        root.layers
            .iter()
            .flat_map(|layer| &layer.slices)
            .flat_map(|slice| [Some(slice.content_hash), slice.tier])
            .flatten()
            .collect()
    }

    /// A compaction commit records the slice and tier objects of the
    /// term-index layer it wrote as seen, so the term-index refresh that
    /// follows checks none of them on storage.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_compaction_marks_its_layer_seen_so_the_refresh_asks_storage_nothing_of_it() {
        let dir = TempDir::new().expect("tempdir");
        let (faults, st, jobs) = fault_st_with_pair_jobs(&dir, 1);
        let before = term_index_objects(&st).await;

        st.run_compaction_jobs(jobs, DEFAULT_STALE_SEAL_TIMEOUT, 1)
            .await
            .expect("compact");

        let written: HashSet<ContentHash> = term_index_objects(&st)
            .await
            .difference(&before)
            .copied()
            .collect();
        assert!(!written.is_empty(), "the compaction wrote a layer");
        let seen = st
            .inner()
            .term_index_objects_seen
            .lock()
            .expect("seen")
            .clone();
        assert!(
            written.is_subset(&seen),
            "every object of the compaction's layer is recorded as seen"
        );
        let asked = Arc::new(AtomicUsize::new(0));
        for hash in &written {
            for uri in [slice_uri(hash), tier_uri(hash)] {
                let asked = Arc::clone(&asked);
                faults.before(FaultOp::Head, &uri, move || {
                    asked.fetch_add(1, Ordering::SeqCst);
                });
            }
        }
        stamp_term_index(st.inner(), u64::MAX)
            .await
            .expect("refresh the term index");
        assert_eq!(
            asked.load(Ordering::SeqCst),
            0,
            "the refresh asked storage about an object the compaction wrote"
        );
    }

    /// Jobs dropped at upload and batches dropped at commit count toward the
    /// same cap, and a pass stopped by them fails.
    #[tokio::test(flavor = "multi_thread")]
    async fn upload_and_commit_failures_share_the_cap() {
        let dir = TempDir::new().expect("tempdir");
        let (faults, st, jobs) = fault_st_with_pair_jobs(&dir, CAP_TEST_JOBS);
        let all_inputs: Vec<Uuid> = jobs.iter().flat_map(|j| j.inputs.clone()).collect();
        faults.fail(FaultOp::PutAtomic, SUPERFILE_UPLOAD, 1);
        faults.fail(FaultOp::PutIfMatch, POINTER_PATH, EVERY_POINTER_SWAP);

        let err = st
            .run_compaction_jobs(jobs, DEFAULT_STALE_SEAL_TIMEOUT, 1)
            .await
            .expect_err("a pass that stopped early must not read as a success");

        assert!(
            matches!(err, CompactionError::BatchDropped(_)),
            "unexpected error: {err:?}"
        );
        let fired = faults.fired();
        assert!(
            (MAX_FAILURES_IN_A_ROW..=MAX_FAULTS_AT_THE_CAP).contains(&fired),
            "one upload and two commits failed, at most one more commit from the merge the \
             capping commit let in, and the last job never started: {fired} faults"
        );
        assert_untouched(&dir, &st, &all_inputs).await;
    }

    /// With merges running side by side when the cap is reached, the pass
    /// lets them finish and leaves no seal behind.
    #[tokio::test(flavor = "multi_thread")]
    async fn the_cap_with_merges_in_flight_leaves_no_seal() {
        let dir = TempDir::new().expect("tempdir");
        let (faults, st, jobs) = fault_st_with_pair_jobs(&dir, DROP_TEST_JOBS);
        let all_inputs: Vec<Uuid> = jobs.iter().flat_map(|j| j.inputs.clone()).collect();
        faults.fail(FaultOp::PutAtomic, SUPERFILE_UPLOAD, EVERY_POINTER_SWAP);

        let err = st
            .run_compaction_jobs(jobs, DEFAULT_STALE_SEAL_TIMEOUT, DROP_TEST_JOBS)
            .await
            .expect_err("a pass that stopped early must not read as a success");

        assert!(
            matches!(err, CompactionError::BatchDropped(_)),
            "unexpected error: {err:?}"
        );
        assert_untouched(&dir, &st, &all_inputs).await;
    }

    /// Width of the held-commit test's pass.
    const HELD_COMMIT_WIDTH: usize = 1;
    /// Uploads while the first commit is held: its own, and one merge per slot
    /// beside it.
    const HELD_COMMIT_UPLOADS: usize = HELD_COMMIT_WIDTH + 1;
    /// Jobs in the held-commit test: one more than can upload while the commit
    /// is held, to show the width caps the merges waiting for it.
    const HELD_COMMIT_JOBS: usize = HELD_COMMIT_UPLOADS + 1;
    /// How long the held-commit test waits for the merges beside it to upload.
    const HELD_COMMIT_TIMEOUT: Duration = Duration::from_secs(30);
    /// How long the held-commit test then waits for a merge that must not
    /// start: several admission settles.
    const HELD_COMMIT_SETTLE: Duration = Duration::from_secs(1);
    /// How often the held-commit test checks the upload count.
    const HELD_COMMIT_POLL: Duration = Duration::from_millis(20);

    /// Storage whose pointer swaps wait at a gate once `hold` is set. From
    /// then on it counts superfile uploads, and the pointer swaps in flight.
    #[derive(Debug)]
    struct HeldPointerStorage {
        inner: LocalFsStorageProvider,
        hold: AtomicBool,
        gate: Semaphore,
        uploads: AtomicUsize,
        swaps_in_flight: AtomicUsize,
        max_swaps_in_flight: AtomicUsize,
        /// Pointer swaps attempted once `hold` is set, held or let through.
        swaps: AtomicUsize,
        /// Set to hold the next superfile upload at `upload_gate`; cleared
        /// by the upload it holds, so one merge stays in flight.
        hold_upload: AtomicBool,
        upload_gate: Semaphore,
    }

    impl HeldPointerStorage {
        fn new(dir: &TempDir) -> Arc<Self> {
            Arc::new(Self {
                inner: LocalFsStorageProvider::new(dir.path()).expect("provider"),
                hold: AtomicBool::new(false),
                gate: Semaphore::new(0),
                uploads: AtomicUsize::new(0),
                swaps_in_flight: AtomicUsize::new(0),
                max_swaps_in_flight: AtomicUsize::new(0),
                swaps: AtomicUsize::new(0),
                hold_upload: AtomicBool::new(false),
                upload_gate: Semaphore::new(0),
            })
        }

        fn release(&self) {
            self.gate.add_permits(Semaphore::MAX_PERMITS);
        }

        fn release_upload(&self) {
            self.upload_gate.add_permits(Semaphore::MAX_PERMITS);
        }
    }

    #[async_trait]
    impl StorageProvider for HeldPointerStorage {
        async fn head(&self, uri: &str) -> Result<ObjectMeta, StorageError> {
            self.inner.head(uri).await
        }
        async fn get(&self, uri: &str) -> Result<(Bytes, ObjectMeta), StorageError> {
            self.inner.get(uri).await
        }
        async fn get_range(&self, uri: &str, range: Range<u64>) -> Result<Bytes, StorageError> {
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
            if uri.contains(SUPERFILE_UPLOAD) && self.hold_upload.swap(false, Ordering::SeqCst) {
                drop(self.upload_gate.acquire().await.expect("gate never closes"));
            }
            self.inner.put_overwrite(uri, bytes).await?;
            if uri.contains(SUPERFILE_UPLOAD) && self.hold.load(Ordering::SeqCst) {
                self.uploads.fetch_add(1, Ordering::SeqCst);
            }
            Ok(())
        }
        async fn put_if_match(
            &self,
            uri: &str,
            bytes: Bytes,
            expected_etag: Option<&str>,
        ) -> Result<Option<String>, StorageError> {
            if uri.contains(POINTER_PATH) && self.hold.load(Ordering::SeqCst) {
                self.swaps.fetch_add(1, Ordering::SeqCst);
            }
            if !uri.contains(POINTER_PATH) || !self.hold.load(Ordering::SeqCst) {
                return self.inner.put_if_match(uri, bytes, expected_etag).await;
            }
            let in_flight = self.swaps_in_flight.fetch_add(1, Ordering::SeqCst) + 1;
            self.max_swaps_in_flight
                .fetch_max(in_flight, Ordering::SeqCst);
            drop(self.gate.acquire().await.expect("gate never closes"));
            let result = self.inner.put_if_match(uri, bytes, expected_etag).await;
            self.swaps_in_flight.fetch_sub(1, Ordering::SeqCst);
            result
        }
        async fn put_multipart(&self, uri: &str) -> Result<Box<dyn MultipartUpload>, StorageError> {
            self.inner.put_multipart(uri).await
        }
        async fn delete(&self, uri: &str) -> Result<(), StorageError> {
            self.inner.delete(uri).await
        }
    }

    /// A slow commit must not stop merges from starting, but the merges that
    /// finish beside it still count against the width. With the first job's
    /// pointer swap held in a serial pass, the next job merges and uploads
    /// beside it and the one after waits. Commits stay one at a time, and
    /// every job lands once the swap is let through.
    #[tokio::test(flavor = "multi_thread")]
    async fn merges_start_beside_a_held_commit_up_to_the_width() {
        let dir = TempDir::new().expect("tempdir");
        let storage = HeldPointerStorage::new(&dir);
        let provider: Arc<dyn StorageProvider> = Arc::<HeldPointerStorage>::clone(&storage);
        let st = Supertable::create(default_supertable_options().with_storage(provider))
            .expect("create supertable");
        let jobs = pair_jobs(&st, HELD_COMMIT_JOBS);
        storage.hold.store(true, Ordering::SeqCst);

        // Not spawned: the pass's future is not `Send`. The checker runs
        // beside it on this task and always lets the swap through, so a
        // pass that never starts the other merges fails rather than hangs.
        let check = async {
            let beside_uploaded = time::timeout(HELD_COMMIT_TIMEOUT, async {
                while storage.swaps_in_flight.load(Ordering::SeqCst) == 0
                    || storage.uploads.load(Ordering::SeqCst) < HELD_COMMIT_UPLOADS
                {
                    time::sleep(HELD_COMMIT_POLL).await;
                }
            })
            .await
            .is_ok();
            time::sleep(HELD_COMMIT_SETTLE).await;
            let uploads_held = storage.uploads.load(Ordering::SeqCst);
            let swaps_held = storage.swaps_in_flight.load(Ordering::SeqCst);
            storage.release();
            (beside_uploaded, uploads_held, swaps_held)
        };
        // The host always has room, so only the width decides.
        let (pass, (beside_uploaded, uploads_held, swaps_held)) = tokio::join!(
            st.run_compaction_jobs_with(
                jobs,
                DEFAULT_STALE_SEAL_TIMEOUT,
                HELD_COMMIT_WIDTH,
                || None
            ),
            check
        );
        assert!(
            beside_uploaded,
            "a merge must start and upload while the first commit is held"
        );
        assert_eq!(
            uploads_held, HELD_COMMIT_UPLOADS,
            "a merge waiting for the commit holds its slot"
        );
        assert_eq!(swaps_held, 1, "only the first commit is out");
        let dropped = pass.expect("the pass must commit every job");
        assert_eq!(dropped, 0, "no job was dropped");
        assert_eq!(
            storage.max_swaps_in_flight.load(Ordering::SeqCst),
            1,
            "commits must stay one at a time"
        );
        assert_eq!(
            listed_ids(&st).len(),
            HELD_COMMIT_JOBS,
            "every pair merged into one superfile"
        );
    }

    /// Jobs in the one-wave test, which is also the width it allows: every
    /// merge starts at once and nothing is queued for a slot.
    const ONE_WAVE_JOBS: usize = 3;

    /// Merges that finish while others still run commit with them rather
    /// than ahead of them when nothing is queued for their slots. With one
    /// job's upload held, the other merges finish and nothing swaps the
    /// pointer until it is let through; then every job lands.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_wave_with_nothing_queued_commits_once_its_last_merge_finishes() {
        let dir = TempDir::new().expect("tempdir");
        let storage = HeldPointerStorage::new(&dir);
        let provider: Arc<dyn StorageProvider> = Arc::<HeldPointerStorage>::clone(&storage);
        let st = Supertable::create(default_supertable_options().with_storage(provider))
            .expect("create supertable");
        let jobs = pair_jobs(&st, ONE_WAVE_JOBS);
        // Uploads are counted and the pointer swaps pass; one upload holds.
        storage.hold.store(true, Ordering::SeqCst);
        storage.release();
        storage.hold_upload.store(true, Ordering::SeqCst);

        let check = async {
            let others_uploaded = time::timeout(HELD_COMMIT_TIMEOUT, async {
                while storage.uploads.load(Ordering::SeqCst) < ONE_WAVE_JOBS - 1 {
                    time::sleep(HELD_COMMIT_POLL).await;
                }
            })
            .await
            .is_ok();
            time::sleep(HELD_COMMIT_SETTLE).await;
            let swaps_while_held = storage.swaps.load(Ordering::SeqCst);
            storage.release_upload();
            (others_uploaded, swaps_while_held)
        };
        let (pass, (others_uploaded, swaps_while_held)) = tokio::join!(
            st.run_compaction_jobs_with(jobs, DEFAULT_STALE_SEAL_TIMEOUT, ONE_WAVE_JOBS, || None),
            check
        );
        assert!(
            others_uploaded,
            "the merges beside the held one must finish"
        );
        assert_eq!(
            swaps_while_held, 0,
            "a finished merge waits for the wave when nothing is queued"
        );
        let dropped = pass.expect("the pass must commit every job");
        assert_eq!(dropped, 0, "no job was dropped");
        assert_eq!(
            listed_ids(&st).len(),
            ONE_WAVE_JOBS,
            "every pair merged into one superfile"
        );
    }

    /// Jobs in the charge test, which is also the width it allows: the
    /// charges, not the width, are what hold the last merge back.
    const CHARGED_JOBS: usize = 4;
    /// Merges the charges let start on the synthetic host while the first
    /// commit is held: the first unconditionally, then one per charge until
    /// the modeled headroom drops under the reserve.
    const CHARGED_UPLOADS: usize = 3;

    /// A host reading that never moves says every merge is still free to
    /// start; the charges say otherwise, and hold the last one back until a
    /// charge clears with its commit. The merges finish at once and wait on
    /// the held commit, so what holds the last one back is the output each
    /// finished merge is still charged, not its inputs.
    #[tokio::test(flavor = "multi_thread")]
    async fn charges_hold_admission_while_allocations_have_not_landed() {
        let dir = TempDir::new().expect("tempdir");
        let storage = HeldPointerStorage::new(&dir);
        let provider: Arc<dyn StorageProvider> = Arc::<HeldPointerStorage>::clone(&storage);
        let st = Supertable::create(default_supertable_options().with_storage(provider))
            .expect("create supertable");
        let mut jobs = pair_jobs(&st, CHARGED_JOBS);
        for job in &mut jobs {
            job.estimated_output_bytes = CHARGED_MERGE_BYTES;
        }
        storage.hold.store(true, Ordering::SeqCst);
        let check = async {
            let uploaded = time::timeout(HELD_COMMIT_TIMEOUT, async {
                while storage.uploads.load(Ordering::SeqCst) < CHARGED_UPLOADS {
                    time::sleep(HELD_COMMIT_POLL).await;
                }
            })
            .await
            .is_ok();
            time::sleep(HELD_COMMIT_SETTLE).await;
            let uploads_held = storage.uploads.load(Ordering::SeqCst);
            storage.release();
            (uploaded, uploads_held)
        };
        let (pass, (uploaded, uploads_held)) = tokio::join!(
            st.run_compaction_jobs_with(jobs, DEFAULT_STALE_SEAL_TIMEOUT, CHARGED_JOBS, || Some((
                CHARGED_HOST_BYTES,
                CHARGED_HOST_BYTES
            ))),
            check
        );
        assert!(
            uploaded,
            "the merges the charges allow must start beside the held commit"
        );
        assert_eq!(
            uploads_held, CHARGED_UPLOADS,
            "the merge past the charged headroom waits for a charge to clear"
        );
        let dropped = pass.expect("the pass commits every job");
        assert_eq!(dropped, 0, "no job was dropped");
        assert_eq!(listed_ids(&st).len(), CHARGED_JOBS, "every pair merged");
    }

    /// Only a lost race or a storage error the provider already retried
    /// drops a batch; anything else ends the pass.
    #[test]
    fn commit_failure_drops_only_batch_local_errors() {
        let batch_local = [
            CommitError::WriteContentionExhausted,
            CommitError::InputsChanged {
                superfile_id: Uuid::new_v4(),
            },
            CommitError::Storage(transient(POINTER_PATH)),
            CommitError::Storage(precondition(POINTER_PATH)),
        ];
        for e in batch_local {
            assert!(
                matches!(commit_failure(e), CompactionError::BatchDropped(_)),
                "a batch-local failure must drop the batch"
            );
        }
        let systemic = [
            CommitError::PointerVanished,
            CommitError::Storage(StorageError::PermissionDenied {
                uri: POINTER_PATH.to_string(),
            }),
        ];
        for e in systemic {
            assert!(
                matches!(commit_failure(e), CompactionError::Commit(_)),
                "a systemic failure must end the pass"
            );
        }
    }

    /// A job that left its input to another compactor is counted with the
    /// dropped jobs but is not a reason for the pass to fail: it does not
    /// become the dropped jobs' last error, which a pass that stopped
    /// admitting on dropped batches surfaces as its own.
    #[test]
    fn a_held_input_is_counted_but_does_not_fail_the_pass() {
        let mut ready = Vec::new();
        let mut first_error = None;
        let mut dropped = DroppedJobs::default();
        let conflict = CompactionError::SidecarConflict {
            superfile_id: Uuid::new_v4(),
            existing_compaction_id: Uuid::new_v4(),
        };
        let counts = collect_merge(
            Ok((0, Err(conflict))),
            &mut ready,
            &mut first_error,
            &mut dropped,
        );
        assert!(!counts, "a held input is not part of a failure streak");
        assert_eq!(dropped.jobs, 1, "the job is counted as dropped");
        assert!(
            dropped.last.is_none(),
            "it is not a reason to fail the pass"
        );
        assert!(first_error.is_none());
        assert!(ready.is_empty());
    }

    /// A job with no room for its temp files is counted with the dropped
    /// jobs, and like a held input it neither joins a failure streak nor
    /// fails the pass.
    #[test]
    fn a_job_with_no_room_for_its_temp_files_does_not_fail_the_pass() {
        let mut ready = Vec::new();
        let mut first_error = None;
        let mut dropped = DroppedJobs::default();
        let counts = collect_merge(
            Ok((0, Err(CompactionError::ScratchFull("no room".into())))),
            &mut ready,
            &mut first_error,
            &mut dropped,
        );
        assert!(!counts, "no room is not part of a failure streak");
        assert_eq!(dropped.jobs, 1, "the job is counted as dropped");
        assert!(
            dropped.last.is_none(),
            "it is not a reason to fail the pass"
        );
        assert!(first_error.is_none());
        assert!(ready.is_empty());
    }

    /// A sidecar re-stamp keeps its storage error's kind on the way to the
    /// commit, so a transient one at the fence drops only the batch.
    #[test]
    fn a_sidecar_storage_error_keeps_its_kind() {
        let sidecar_error = |source| {
            TombstonesAdminError::WalStore(WalStoreError::Storage {
                path: POINTER_PATH.to_string(),
                source,
            })
        };
        assert!(matches!(
            commit_failure(sidecar_commit_error(sidecar_error(transient(POINTER_PATH)))),
            CompactionError::BatchDropped(_)
        ));
        let denied = StorageError::PermissionDenied {
            uri: POINTER_PATH.to_string(),
        };
        assert!(matches!(
            commit_failure(sidecar_commit_error(sidecar_error(denied))),
            CompactionError::Commit(_)
        ));
    }

    /// A `WalStore` over this table's storage, for tests that read or poke
    /// tombstone sidecars directly.
    fn wal_store_for(st: &Supertable) -> WalStore {
        WalStore::new(
            st.inner()
                .manifest
                .load_full()
                .options
                .storage
                .clone()
                .expect("storage-backed table"),
        )
    }

    /// Age every seal these jobs hold past the staleness threshold, as a merge
    /// running longer than the window does.
    ///
    /// Both halves of the clock move together. `prepare` writes one instant
    /// into the sidecar and into the job it returns, so a merge old enough for
    /// a writer to steal from is one whose own record of when it sealed is
    /// equally old; aging only the sidecar would describe a state the code
    /// cannot reach. Aging rewrites the sidecar, which moves its etag, so the
    /// job's held etag moves with it: real elapsed time leaves the etag alone,
    /// and a job holding a stale one would look stolen and prove nothing.
    async fn age_seals_past_stale(wal_store: &WalStore, jobs: &mut [PreparedJob]) {
        /// Comfortably past the threshold, so no test rides the boundary.
        const PAST_STALE_MS: i64 = tombstones_admin::DEFAULT_STALE_SEAL_TIMEOUT_MS as i64 + 60_000;

        let aged = Utc::now() - chrono::Duration::milliseconds(PAST_STALE_MS);
        for prepared in jobs.iter_mut() {
            prepared.sealed_at = aged;
            for input in prepared.sealed.iter_mut() {
                let (mut sidecar, etag) = wal_store
                    .get_tombstones(input.superfile_id)
                    .await
                    .expect("get sidecar")
                    .expect("prepare sealed every input");
                sidecar.seal.as_mut().expect("sealed by prepare").sealed_at = aged;
                input.etag = wal_store
                    .put_tombstones(input.superfile_id, Some(&etag), &sidecar)
                    .await
                    .expect("age the seal");
            }
        }
    }

    /// A tombstone that lands while a merge's seal has gone stale survives the
    /// commit that removes its superfile.
    ///
    /// A seal expires after `DEFAULT_STALE_SEAL_TIMEOUT_MS`, and a writer that
    /// finds one expired treats its owner as dead, steals it and lands its bit
    /// anyway. A merge holds its inputs sealed from prepare until its commit, which on a large table runs longer than that. Committing such
    /// an input away would drop the bit, because the merged superfile was
    /// built from the bitmap the merge read — so the commit re-stamps each
    /// seal against the etag it holds, and a job that lost one leaves the
    /// batch. The delete stands and the merge is redone later.
    ///
    /// The other job is untouched and must still commit: one stolen seal costs
    /// its own job, not the pass.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_delete_that_steals_a_stale_seal_survives_the_commit() {
        let dir = TempDir::new().expect("tempdir");
        let st = make_st(&dir);
        let doomed = "delta first";
        for term in ["alpha", "bravo", "charlie", "delta"] {
            commit_titles(&st, &[&format!("{term} first"), &format!("{term} second")]);
        }
        let live: Vec<Uuid> = listed_ids(&st);
        assert_eq!(live.len(), 4, "fixture");

        // Stage two jobs: every input sealed, every merge done, nothing committed.
        let mut prepared_jobs = Vec::new();
        for pair in [[live[0], live[1]], [live[2], live[3]]] {
            prepared_jobs.push(
                st.prepare_compaction_job(
                    CompactionJob {
                        partition_key: Vec::new(),
                        inputs: pair.to_vec(),
                        ..CompactionJob::default()
                    },
                    DEFAULT_STALE_SEAL_TIMEOUT,
                )
                .await
                .expect("prepare"),
            );
        }

        // Age every seal past the stale threshold. The merges are still running —
        // only their seals now look abandoned to a writer, which is what a
        // merge longer than the timeout looks like from the delete path.
        //
        // Aging means rewriting the sidecar, which moves its etag, so the
        // held etags are re-synced below. Real elapsed time moves
        // `sealed_at` past the threshold without touching the object, and it
        // is that state — stale seal, etag still the compactor's — the test
        // has to reproduce. Skipping the re-sync would make every input look
        // stolen and prove nothing.
        let wal_store = wal_store_for(&st);
        age_seals_past_stale(&wal_store, &mut prepared_jobs).await;

        // The delete finds a stale seal, steals it, and lands its bit on an
        // input the commit is about to remove.
        let deleting = st.clone();
        let title = doomed.to_string();
        let stats = task::spawn_blocking(move || deleting.delete(col("title").eq(lit(title))))
            .await
            .expect("delete task")
            .expect("delete");
        assert_eq!(
            stats.n_tombstoned(),
            1,
            "the delete must steal the stale seal and land its bit"
        );

        // The batch commits, removing the inputs it merged before that landed.
        st.commit_compaction_batch(prepared_jobs)
            .await
            .expect("the batch commits");

        // The row must still be gone. A second delete resolves against live
        // rows, so a match here means the deleted row came back.
        let deleting = st.clone();
        let title = doomed.to_string();
        let again = task::spawn_blocking(move || deleting.delete(col("title").eq(lit(title))))
            .await
            .expect("delete task")
            .expect("delete");
        assert_eq!(
            again.matched(),
            0,
            "the deleted row must not survive the commit"
        );

        // The job holding the stolen seal left the batch, so its inputs are
        // still listed; the other job committed as normal.
        let after: Vec<Uuid> = st
            .reader()
            .expect("reader")
            .manifest()
            .get_all_superfiles()
            .iter()
            .map(|e| e.superfile_id)
            .collect();
        assert!(
            after.contains(&live[2]) && after.contains(&live[3]),
            "the job whose seal was stolen must not have committed"
        );
        assert!(
            !after.contains(&live[0]) && !after.contains(&live[1]),
            "the untouched job must still have merged"
        );
    }

    /// Prepare one job over the whole table, for the fence tests below.
    async fn one_job_over(st: &Supertable, live: &[Uuid]) -> Vec<PreparedJob> {
        vec![
            st.prepare_compaction_job(
                CompactionJob {
                    partition_key: Vec::new(),
                    inputs: live.to_vec(),
                    ..CompactionJob::default()
                },
                DEFAULT_STALE_SEAL_TIMEOUT,
            )
            .await
            .expect("prepare"),
        ]
    }

    /// A seal taken over at the fence costs its own job, not the batch.
    ///
    /// The fence runs after every merged superfile is uploaded, so a failure
    /// there is expensive: the catch-all arm would unseal and drop the whole
    /// batch — throwing away every finished, already-uploaded merge in it for
    /// one stolen seal. `InputsChanged` is a lost race with nothing published,
    /// so it takes the retry arm instead: the attempt re-resolves, its early
    /// re-stamp drops the job whose sidecar moved, and the rest commit.
    ///
    /// The failure is injected. Reaching it for real needs a delete to land
    /// between the early re-stamp and the pointer PUT, which is minutes apart
    /// on a multi-gigabyte upload and microseconds apart here.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_seal_taken_over_at_the_fence_costs_only_its_own_job() {
        let dir = TempDir::new().expect("tempdir");
        let st = make_st(&dir);
        for term in ["alpha", "bravo", "charlie", "delta"] {
            commit_titles(&st, &[&format!("{term} first"), &format!("{term} second")]);
        }
        let live = listed_ids(&st);
        assert_eq!(live.len(), 4, "fixture");
        let before_docs = st.reader().expect("reader").n_docs_total();

        let mut batch = Vec::new();
        for pair in [[live[0], live[1]], [live[2], live[3]]] {
            batch.push(
                st.prepare_compaction_job(
                    CompactionJob {
                        partition_key: Vec::new(),
                        inputs: pair.to_vec(),
                        ..CompactionJob::default()
                    },
                    DEFAULT_STALE_SEAL_TIMEOUT,
                )
                .await
                .expect("prepare"),
            );
        }

        // The first attempt's fence fails, as a seal taken over mid-upload
        // would. Nothing is published by that attempt.
        FENCE_FAILS_ONCE.store(true, Ordering::SeqCst);
        st.commit_compaction_batch(batch)
            .await
            .expect("a seal taken over at the fence must not fail the commit");
        assert!(
            !FENCE_FAILS_ONCE.load(Ordering::SeqCst),
            "the injected failure must have been consumed"
        );

        // The retry committed: both jobs' inputs are merged away, since the
        // injected failure named a seal nothing had actually taken over.
        let after = listed_ids(&st);
        assert!(
            after.len() < live.len(),
            "the retry must have committed, got {after:?}"
        );
        assert_eq!(
            st.reader().expect("reader").n_docs_total(),
            before_docs,
            "no rows may be lost by the retry"
        );
    }

    /// The fence passes a commit whose inputs nobody touched, re-stamping the
    /// seals so they outlive the pointer PUT that follows.
    #[tokio::test(flavor = "multi_thread")]
    async fn the_commit_fence_passes_an_untouched_sidecar() {
        let dir = TempDir::new().expect("tempdir");
        let st = make_st(&dir);
        for term in ["alpha", "bravo"] {
            commit_titles(&st, &[&format!("{term} first"), &format!("{term} second")]);
        }
        let live = listed_ids(&st);
        let mut batch = one_job_over(&st, &live).await;
        let wal_store = wal_store_for(&st);

        // Old enough that the fence re-stamps rather than skipping, which is
        // the state a long upload leaves the seals in.
        age_seals_past_stale(&wal_store, &mut batch).await;
        let mut fence = SealFence {
            wal_store: &wal_store,
            batch: &mut batch,
        };
        fence
            .check()
            .await
            .expect("a sidecar nobody touched must pass the fence");
    }

    /// The fence refuses a commit whose input sidecar moved under its seal.
    ///
    /// `try_commit_attempt` writes every merged superfile before its pointer
    /// PUT, so a re-stamp proved only before that work leaves a window as wide
    /// as the upload is slow: the seal expires mid-upload, a delete takes it
    /// over and marks its row, and the pointer PUT removes the input anyway.
    /// The fence is checked once the uploads are done, leaving a freshly
    /// stamped seal to outlive only the manifest writes and the pointer PUT.
    ///
    /// Driven directly rather than through a slowed upload: making the expiry
    /// fall strictly between the early re-stamp and the pointer PUT needs a
    /// fault-injection point inside `try_commit_attempt` that the harness does
    /// not have. What this pins is the fence's own decision, which is what the
    /// commit path calls at that moment.
    #[tokio::test(flavor = "multi_thread")]
    async fn the_commit_fence_refuses_a_sidecar_that_moved_under_its_seal() {
        let dir = TempDir::new().expect("tempdir");
        let st = make_st(&dir);
        let doomed = "bravo first";
        for term in ["alpha", "bravo"] {
            commit_titles(&st, &[&format!("{term} first"), &format!("{term} second")]);
        }
        let live = listed_ids(&st);
        let mut batch = one_job_over(&st, &live).await;
        let wal_store = wal_store_for(&st);

        // The seals age out, as they would inside a long upload, and a delete
        // arriving meanwhile takes one over and marks its row.
        age_seals_past_stale(&wal_store, &mut batch).await;
        let deleting = st.clone();
        let title = doomed.to_string();
        let stats = task::spawn_blocking(move || deleting.delete(col("title").eq(lit(title))))
            .await
            .expect("delete task")
            .expect("delete");
        assert_eq!(
            stats.n_tombstoned(),
            1,
            "the delete must take the expired seal over and land its bit"
        );

        // The job still holds the etag from before that bit landed. Committing
        // would remove the input carrying it, so the fence must refuse.
        let mut fence = SealFence {
            wal_store: &wal_store,
            batch: &mut batch,
        };
        let refused = fence.check().await;
        assert!(
            refused.is_err(),
            "a sidecar that moved under the seal must fail the attempt, got {refused:?}"
        );
    }

    /// A job dropped for a stolen seal must leave none of its other inputs
    /// sealed.
    ///
    /// Only the input that lost the CAS has left our hands. The ones
    /// re-stamped before it carry a FRESH window under a compaction that will
    /// never commit, and the ones after it still carry prepare's. Left
    /// behind, they block every delete resolving there and fail the next pass
    /// outright, because `seal` answers `AlreadySealed` without retrying.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_job_dropped_for_a_stolen_seal_leaves_nothing_sealed() {
        let dir = TempDir::new().expect("tempdir");
        let st = make_st(&dir);
        // Four inputs in one job, with the stolen seal on the LAST. The three
        // before it are re-stamped first, so their held etags have moved and
        // the unseal below can only clear them if the commit wrote those
        // etags back. A steal on the first input would exercise none of that.
        let doomed = "delta first";
        for term in ["alpha", "bravo", "charlie", "delta"] {
            commit_titles(&st, &[&format!("{term} first"), &format!("{term} second")]);
        }
        let live: Vec<Uuid> = listed_ids(&st);
        assert_eq!(live.len(), 4, "fixture");

        let prepared = st
            .prepare_compaction_job(
                CompactionJob {
                    partition_key: Vec::new(),
                    inputs: live.clone(),
                    ..CompactionJob::default()
                },
                DEFAULT_STALE_SEAL_TIMEOUT,
            )
            .await
            .expect("prepare");

        let wal_store = wal_store_for(&st);
        let mut prepared_jobs = vec![prepared];
        age_seals_past_stale(&wal_store, &mut prepared_jobs).await;

        // A delete steals one input's seal, which costs the job its commit.
        let deleting = st.clone();
        let title = doomed.to_string();
        task::spawn_blocking(move || deleting.delete(col("title").eq(lit(title))))
            .await
            .expect("delete task")
            .expect("delete");

        st.commit_compaction_batch(prepared_jobs)
            .await
            .expect("a batch with nothing left to commit is not an error");

        // Every input must now be unsealed: a seal left behind here is one no
        // compaction will ever clear.
        for id in &live {
            let sealed = wal_store
                .get_tombstones(*id)
                .await
                .expect("get sidecar")
                .and_then(|(sidecar, _)| sidecar.seal);
            assert!(
                sealed.is_none(),
                "superfile {id} is still sealed after its job was dropped"
            );
        }
    }

    /// Inputs in the stop-flag tests: twice the concurrency cap, so some are
    /// still unsent when the first write fails.
    const STOP_FLAG_INPUTS: usize = 2 * MAX_CONCURRENT_SEAL_WRITES;

    /// How far past `writer_steal_timeout` the re-stamp tests date their
    /// seals, so every one is old enough to be re-stamped whatever the config.
    const SEAL_AGE_PAST_STEAL: Duration = Duration::from_secs(60);

    /// Jobs in the cross-job re-stamp test. All their writes together fit
    /// under the cap, so all are in flight at once.
    const PAIR_JOBS: usize = 16;

    /// Inputs per job in the multi-job re-stamp tests: the smallest
    /// many-in-one merge.
    const PAIR: usize = 2;

    /// How long the cross-job re-stamp test waits. Re-stamping one job at a
    /// time never finishes there: the gate holds the first job's writes until
    /// the last job's write fails.
    const CROSS_JOB_TIMEOUT: Duration = Duration::from_secs(30);

    /// Storage for the stop-flag tests. Every sidecar write waits until the
    /// write for `failing` has failed, so that failure is always seen first,
    /// and every sidecar that is written is recorded.
    #[derive(Debug)]
    struct GatedSidecarStorage {
        inner: LocalFsStorageProvider,
        failing: String,
        error: fn(&str) -> StorageError,
        gate: Semaphore,
        written: Mutex<HashSet<String>>,
    }

    impl GatedSidecarStorage {
        fn new(dir: &TempDir, failing: Uuid, error: fn(&str) -> StorageError) -> Arc<Self> {
            Arc::new(Self {
                inner: LocalFsStorageProvider::new(dir.path()).expect("provider"),
                failing: WalStore::tombstones_path(failing),
                error,
                gate: Semaphore::new(0),
                written: Mutex::new(HashSet::new()),
            })
        }

        fn written(&self) -> usize {
            self.written.lock().expect("written lock").len()
        }

        /// Whether `id`'s sidecar was written through this store.
        fn wrote(&self, id: Uuid) -> bool {
            self.written
                .lock()
                .expect("written lock")
                .contains(&WalStore::tombstones_path(id))
        }
    }

    #[async_trait]
    impl StorageProvider for GatedSidecarStorage {
        async fn head(&self, uri: &str) -> Result<ObjectMeta, StorageError> {
            self.inner.head(uri).await
        }
        async fn get(&self, uri: &str) -> Result<(Bytes, ObjectMeta), StorageError> {
            self.inner.get(uri).await
        }
        async fn get_range(&self, uri: &str, range: Range<u64>) -> Result<Bytes, StorageError> {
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
            if uri == self.failing {
                self.gate.add_permits(Semaphore::MAX_PERMITS);
                return Err((self.error)(uri));
            }
            drop(self.gate.acquire().await.expect("gate never closes"));
            let etag = self.inner.put_if_match(uri, bytes, expected_etag).await?;
            self.written
                .lock()
                .expect("written lock")
                .insert(uri.to_string());
            Ok(etag)
        }
        async fn put_multipart(&self, uri: &str) -> Result<Box<dyn MultipartUpload>, StorageError> {
            self.inner.put_multipart(uri).await
        }
        async fn delete(&self, uri: &str) -> Result<(), StorageError> {
            self.inner.delete(uri).await
        }
    }

    fn transient(uri: &str) -> StorageError {
        StorageError::TransientExhausted {
            uri: uri.to_string(),
            source: Box::new(IoError::other("injected fault")),
        }
    }

    fn precondition(uri: &str) -> StorageError {
        StorageError::PreconditionFailed {
            uri: uri.to_string(),
        }
    }

    /// A sidecar store over `dir` with no faults, for setting up seals.
    fn plain_wal_store(dir: &TempDir) -> WalStore {
        WalStore::new(Arc::new(
            LocalFsStorageProvider::new(dir.path()).expect("provider"),
        ))
    }

    /// A job holding real seals on `ids`, dated old enough to be re-stamped.
    async fn aged_sealed_job(plain: &WalStore, ids: &[Uuid]) -> PreparedJob {
        let compaction_id = Uuid::new_v4();
        let age = ChronoDuration::from_std(
            tombstones_admin::writer_steal_timeout() + SEAL_AGE_PAST_STEAL,
        )
        .expect("seal age fits");
        let sealed_at = Utc::now() - age;
        let sealed = seal_inputs(
            plain,
            ids,
            compaction_id,
            sealed_at,
            DEFAULT_STALE_SEAL_TIMEOUT,
            1,
        )
        .await
        .expect("seal every input");
        PreparedJob {
            input_ids: ids.to_vec(),
            compaction_id,
            sealed_at,
            carried_sidecar: None,
            sealed,
            new_entries: Vec::new(),
            pending_storage_writes: Vec::new(),
            bytes_for_store: None,
            bytes_for_cache: None,
            merged_superfile_id: Uuid::new_v4(),
            term_contributions: Vec::new(),
            scratch: None,
        }
    }

    /// Whether `id`'s sidecar still carries a seal.
    async fn is_sealed(wal_store: &WalStore, id: Uuid) -> bool {
        wal_store
            .get_tombstones(id)
            .await
            .expect("get sidecar")
            .and_then(|(sidecar, _)| sidecar.seal)
            .is_some()
    }

    /// Once one seal fails, `seal_inputs` sends no new seals: only those
    /// already in flight finish, and every one that landed is cleared.
    #[tokio::test(flavor = "multi_thread")]
    async fn seal_inputs_stops_sending_after_a_failure() {
        let dir = TempDir::new().expect("tempdir");
        let ids: Vec<Uuid> = (0..STOP_FLAG_INPUTS).map(|_| Uuid::new_v4()).collect();
        let storage = GatedSidecarStorage::new(&dir, ids[0], transient);
        let wal_store = WalStore::new(Arc::clone(&storage) as Arc<dyn StorageProvider>);

        let result = seal_inputs(
            &wal_store,
            &ids,
            Uuid::new_v4(),
            Utc::now(),
            DEFAULT_STALE_SEAL_TIMEOUT,
            1,
        )
        .await;

        assert!(result.is_err(), "the injected failure must surface");
        assert!(
            storage.written() <= MAX_CONCURRENT_SEAL_WRITES,
            "only seals already in flight may be written, got {}",
            storage.written()
        );
        for id in &ids {
            assert!(
                !is_sealed(&wal_store, *id).await,
                "superfile {id} is still sealed after the job failed"
            );
        }
    }

    /// Once one re-stamp loses its write, `restamp_seals` sends no new ones.
    /// The job is dropped, and every input's held etag still matches its
    /// sidecar, so the unseal that follows clears all of them.
    #[tokio::test(flavor = "multi_thread")]
    async fn restamp_seals_stops_sending_after_a_lost_write() {
        let dir = TempDir::new().expect("tempdir");
        let ids: Vec<Uuid> = (0..STOP_FLAG_INPUTS).map(|_| Uuid::new_v4()).collect();
        let plain = plain_wal_store(&dir);
        let mut batch = vec![aged_sealed_job(&plain, &ids).await];
        let failing = batch[0].sealed[0].superfile_id;

        let storage = GatedSidecarStorage::new(&dir, failing, precondition);
        let wal_store = WalStore::new(Arc::clone(&storage) as Arc<dyn StorageProvider>);
        let stale = restamp_seals(&wal_store, &mut batch, Utc::now())
            .await
            .expect("a lost write drops the job rather than failing");

        assert_eq!(
            stale,
            vec![(0, failing)],
            "the job that lost a write is dropped"
        );
        assert!(
            storage.written() <= MAX_CONCURRENT_SEAL_WRITES,
            "only re-stamps already in flight may be written, got {}",
            storage.written()
        );
        for input in &batch[0].sealed {
            let (_, etag) = plain
                .get_tombstones(input.superfile_id)
                .await
                .expect("get sidecar")
                .expect("sealed above");
            assert_eq!(
                input.etag, etag,
                "superfile {} holds an etag its sidecar no longer has",
                input.superfile_id
            );
        }

        unseal_batch(&plain, batch).await;
        for id in &ids {
            assert!(
                !is_sealed(&plain, *id).await,
                "superfile {id} is still sealed after its job was dropped"
            );
        }
    }

    /// `restamp_seals` runs every job's re-stamps together, not one job after
    /// another, and a lost write drops only the job it belongs to.
    ///
    /// The lost write is in the last job, and every other write waits for it.
    /// Re-stamping job by job would wait on the first job forever.
    #[tokio::test(flavor = "multi_thread")]
    async fn restamp_seals_runs_every_jobs_writes_together() {
        let dir = TempDir::new().expect("tempdir");
        let plain = plain_wal_store(&dir);
        let mut batch = Vec::with_capacity(PAIR_JOBS);
        for _ in 0..PAIR_JOBS {
            let ids: Vec<Uuid> = (0..PAIR).map(|_| Uuid::new_v4()).collect();
            batch.push(aged_sealed_job(&plain, &ids).await);
        }
        let last = PAIR_JOBS - 1;
        let failing = batch[last].sealed[0].superfile_id;

        let storage = GatedSidecarStorage::new(&dir, failing, precondition);
        let wal_store = WalStore::new(Arc::clone(&storage) as Arc<dyn StorageProvider>);
        let now = Utc::now();
        let stale = time::timeout(
            CROSS_JOB_TIMEOUT,
            restamp_seals(&wal_store, &mut batch, now),
        )
        .await
        .expect("re-stamps across jobs must run together")
        .expect("a lost write drops the job rather than failing");

        assert_eq!(
            stale,
            vec![(last, failing)],
            "only the job that lost a write is dropped"
        );
        for (i, prepared) in batch[..last].iter().enumerate() {
            assert_eq!(
                prepared.sealed_at, now,
                "job {i} was fully re-stamped, so its seals are young again"
            );
        }
    }

    /// A lost write skips the rest of its own job only. A later job is still
    /// re-stamped in full, so it keeps its place in the batch with a fresh
    /// seal instead of riding into the upload on an old one.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_lost_write_does_not_skip_other_jobs() {
        let dir = TempDir::new().expect("tempdir");
        let plain = plain_wal_store(&dir);
        // The losing job fills every slot and has more to send, so the other
        // job's writes are only reached after the loss.
        let ids: Vec<Uuid> = (0..STOP_FLAG_INPUTS).map(|_| Uuid::new_v4()).collect();
        let pair: Vec<Uuid> = (0..PAIR).map(|_| Uuid::new_v4()).collect();
        let mut batch = vec![
            aged_sealed_job(&plain, &ids).await,
            aged_sealed_job(&plain, &pair).await,
        ];
        let failing = batch[0].sealed[0].superfile_id;
        let lost_job_sealed_at = batch[0].sealed_at;

        let storage = GatedSidecarStorage::new(&dir, failing, precondition);
        let wal_store = WalStore::new(Arc::clone(&storage) as Arc<dyn StorageProvider>);
        let now = Utc::now();
        let stale = restamp_seals(&wal_store, &mut batch, now)
            .await
            .expect("a lost write drops the job rather than failing");

        assert_eq!(
            stale,
            vec![(0, failing)],
            "only the job that lost a write is dropped"
        );
        // On the fence path the dropped job stays in the batch for the retry,
        // which must re-stamp it again rather than trust a fresh-looking seal.
        assert_eq!(
            batch[0].sealed_at, lost_job_sealed_at,
            "the job that lost a write must keep its old seal time"
        );
        let lost_job_writes = ids.iter().filter(|id| storage.wrote(**id)).count();
        assert!(
            lost_job_writes <= MAX_CONCURRENT_SEAL_WRITES,
            "the losing job's unsent re-stamps must be skipped, got {lost_job_writes}"
        );
        for id in &pair {
            assert!(
                storage.wrote(*id),
                "the other job's {id} must be re-stamped"
            );
        }
        assert_eq!(
            batch[1].sealed_at, now,
            "the other job was re-stamped in full, so its seals are young again"
        );
    }

    /// A storage error stops every write not yet sent, in every job, since it
    /// fails the whole call.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_storage_error_stops_every_job() {
        let dir = TempDir::new().expect("tempdir");
        let plain = plain_wal_store(&dir);
        // The failing job fills every slot, so the other job is never sent.
        let ids: Vec<Uuid> = (0..MAX_CONCURRENT_SEAL_WRITES)
            .map(|_| Uuid::new_v4())
            .collect();
        let pair: Vec<Uuid> = (0..PAIR).map(|_| Uuid::new_v4()).collect();
        let mut batch = vec![
            aged_sealed_job(&plain, &ids).await,
            aged_sealed_job(&plain, &pair).await,
        ];
        let failing = batch[0].sealed[0].superfile_id;

        let storage = GatedSidecarStorage::new(&dir, failing, transient);
        let wal_store = WalStore::new(Arc::clone(&storage) as Arc<dyn StorageProvider>);
        let result = restamp_seals(&wal_store, &mut batch, Utc::now()).await;

        assert!(result.is_err(), "a storage error fails the call");
        for id in &pair {
            assert!(
                !storage.wrote(*id),
                "the other job's {id} must not be sent after a storage error"
            );
        }
    }

    /// A compactor whose tombstone view predates a committed delete still
    /// drops the deleted row.
    ///
    /// The sidecar cache refreshes an entry only when its seq differs from the
    /// seq view installed from THIS handle's manifest, so a handle that has
    /// not seen a delete's commit holds a view that predates it. A merge
    /// reading tombstones through that cache would carry the deleted row into
    /// the output and then remove the input holding its bit. The seal is no
    /// help here: the bit landed before the seal, so nothing changes the
    /// sidecar afterwards. What makes it correct is that the merge uses the
    /// bitmaps `seal` read from storage rather than anything cached.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_stale_tombstone_view_does_not_resurrect_a_deleted_row() {
        let dir = TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let compactor =
            Supertable::create(default_supertable_options().with_storage(Arc::clone(&storage)))
                .expect("create");

        let doomed = "alpha first";
        commit_titles(&compactor, &[doomed, "alpha second"]);
        commit_titles(&compactor, &["bravo first", "bravo second"]);
        let live: Vec<Uuid> = compactor
            .reader()
            .expect("reader")
            .manifest()
            .get_all_superfiles()
            .iter()
            .map(|e| e.superfile_id)
            .collect();
        assert_eq!(live.len(), 2, "fixture");

        // A second handle deletes the row and commits it. The compactor handle
        // is never refreshed, so its manifest and seq view stay behind.
        let writer_handle =
            Supertable::open(default_supertable_options().with_storage(Arc::clone(&storage)))
                .expect("open second handle");
        let title = doomed.to_string();
        let stats = task::spawn_blocking(move || writer_handle.delete(col("title").eq(lit(title))))
            .await
            .expect("delete task")
            .expect("delete");
        assert_eq!(stats.n_tombstoned(), 1, "the delete landed its bit");

        // The compactor merges both superfiles off its stale view and commits.
        let prepared = compactor
            .prepare_compaction_job(
                CompactionJob {
                    partition_key: Vec::new(),
                    inputs: live.clone(),
                    ..CompactionJob::default()
                },
                DEFAULT_STALE_SEAL_TIMEOUT,
            )
            .await
            .expect("prepare");
        compactor
            .commit_compaction_batch(vec![prepared])
            .await
            .expect("commit");

        // Read through a handle that is definitely current.
        let checker =
            Supertable::open(default_supertable_options().with_storage(Arc::clone(&storage)))
                .expect("open checker");
        let title = doomed.to_string();
        let again = task::spawn_blocking(move || checker.delete(col("title").eq(lit(title))))
            .await
            .expect("delete task")
            .expect("delete");
        assert_eq!(
            again.matched(),
            0,
            "the deleted row must not come back through a stale-view merge"
        );
    }

    /// Storage for `a_delete_survives_a_pass_whose_merges_commit_one_by_one`.
    /// Once the delete has read a target's sidecar, its next write to its
    /// own log waits for the test, so each merge commits while the delete sits
    /// between two attempts, however slowly either of them runs.
    #[derive(Debug)]
    struct ParkedDeleteStorage {
        inner: LocalFsStorageProvider,
        /// The sidecars of the last merge's inputs, one of which holds the row
        /// to delete; none until the fixture is built.
        target_sidecars: Mutex<Vec<String>>,
        /// Set by a read of a target sidecar, taken by the log write it holds.
        read_target: AtomicBool,
        /// A permit per log write held.
        parked: Semaphore,
        /// A permit per held write the test lets go; closed once it lets them
        /// all go.
        resume: Semaphore,
    }

    impl ParkedDeleteStorage {
        fn new(dir: &TempDir) -> Arc<Self> {
            Arc::new(Self {
                inner: LocalFsStorageProvider::new(dir.path()).expect("provider"),
                target_sidecars: Mutex::new(Vec::new()),
                read_target: AtomicBool::new(false),
                parked: Semaphore::new(0),
                resume: Semaphore::new(0),
            })
        }

        fn hold_after_reads_of(&self, superfile_ids: &[Uuid]) {
            *self.target_sidecars.lock().expect("targets lock") = superfile_ids
                .iter()
                .map(|&id| WalStore::tombstones_path(id))
                .collect();
        }

        /// Lets the held write go, and every later one through.
        fn release(&self) {
            self.resume.close();
        }
    }

    #[async_trait]
    impl StorageProvider for ParkedDeleteStorage {
        async fn head(&self, uri: &str) -> Result<ObjectMeta, StorageError> {
            self.inner.head(uri).await
        }
        async fn get(&self, uri: &str) -> Result<(Bytes, ObjectMeta), StorageError> {
            if self
                .target_sidecars
                .lock()
                .expect("targets lock")
                .iter()
                .any(|target| target == uri)
            {
                self.read_target.store(true, Ordering::Release);
            }
            self.inner.get(uri).await
        }
        async fn get_range(&self, uri: &str, range: Range<u64>) -> Result<Bytes, StorageError> {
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
            if uri.starts_with(WAL_DIR) && self.read_target.swap(false, Ordering::AcqRel) {
                self.parked.add_permits(1);
                if let Ok(permit) = self.resume.acquire().await {
                    permit.forget();
                }
            }
            self.inner.put_if_match(uri, bytes, expected_etag).await
        }
        async fn put_multipart(&self, uri: &str) -> Result<Box<dyn MultipartUpload>, StorageError> {
            self.inner.put_multipart(uri).await
        }
        async fn delete(&self, uri: &str) -> Result<(), StorageError> {
            self.inner.delete(uri).await
        }
    }

    /// The refund is what keeps a delete alive across a pass of several merges.
    ///
    /// The delete's targets sit in the LAST merge's inputs, so nothing it does
    /// lands until that merge commits. Each earlier commit removes superfiles
    /// from the manifest, which is the compactor's progress, and that is what
    /// refunds the budget. Each merge commits while the delete is held between
    /// two attempts, so the delete makes one attempt per merge: three or four
    /// against a budget of two, which only the refund survives, on a slow
    /// runner as on a fast one.
    ///
    /// Every superfile in the table is sealed before the delete starts, so
    /// this also covers the case where a blocked delete has nowhere unsealed
    /// to go at all: it must resolve its row and land the bit on the merged
    /// output, not report success having tombstoned nothing.
    ///
    /// This gates that the refund exists. That it counts a removal rather than
    /// any commit at all is gated separately, by the pipeline's
    /// `an_append_does_not_refund_the_sealed_budget`.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_delete_survives_a_pass_whose_merges_commit_one_by_one() {
        /// Fewer attempts than the merges the delete waits through, so only the
        /// refund keeps it alive.
        const SEALED_RETRY_BUDGET: u32 = 2;

        let dir = TempDir::new().expect("tempdir");
        let storage = ParkedDeleteStorage::new(&dir);
        let st = Supertable::create(
            default_supertable_options()
                .with_storage(Arc::clone(&storage) as Arc<dyn StorageProvider>)
                .with_max_sealed_retries(SEALED_RETRY_BUDGET),
        )
        .expect("create supertable");

        let doomed = "hotel first";
        for term in [
            "alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel",
        ] {
            commit_titles(&st, &[&format!("{term} first"), &format!("{term} second")]);
        }
        let live: Vec<Uuid> = listed_ids(&st);
        assert_eq!(live.len(), 8, "fixture");
        let before_docs = st.reader().expect("reader").n_docs_total();

        // Four jobs prepared up front: every superfile in the table is sealed
        // and nothing has committed, so the delete has nowhere unsealed to go.
        let mut prepared_jobs = Vec::new();
        for pair in [
            [live[0], live[1]],
            [live[2], live[3]],
            [live[4], live[5]],
            [live[6], live[7]],
        ] {
            prepared_jobs.push(
                st.prepare_compaction_job(
                    CompactionJob {
                        partition_key: Vec::new(),
                        inputs: pair.to_vec(),
                        ..CompactionJob::default()
                    },
                    DEFAULT_STALE_SEAL_TIMEOUT,
                )
                .await
                .expect("prepare"),
            );
        }

        storage.hold_after_reads_of(&[live[6], live[7]]);
        let deleting = st.clone();
        let title = doomed.to_string();
        let mut delete = task::spawn_blocking(move || {
            deleting
                .delete(col("title").eq(lit(title)))
                .map(|s| (s.matched(), s.n_tombstoned()))
        });

        // Publish the merges one at a time, each while the delete is held
        // between attempts. Only the last frees the target. A delete that runs
        // out of attempts ends the wait.
        let mut finished = None;
        for prepared in prepared_jobs {
            tokio::select! {
                parked = storage.parked.acquire() => parked.expect("parked never closes").forget(),
                out = &mut delete => {
                    finished = Some(out);
                    break;
                }
            }
            let committed = st.commit_compaction_batch(vec![prepared]).await;
            if committed.is_err() {
                // Free the parked delete first: a panic with it still held
                // leaves its blocking task waiting, and the runtime never
                // shuts down.
                storage.release();
            }
            committed.expect("the batch commits");
            storage.resume.add_permits(1);
        }
        storage.release();

        let out = match finished {
            Some(out) => out,
            None => delete.await,
        };
        let (matched, tombstoned) = out
            .expect("delete task")
            .expect("earlier merges committing must refund the budget");
        assert_eq!(matched, 1, "the predicate must have resolved its row");
        // A delete that resolved its row and then failed to tombstone it
        // anywhere has silently lost the deletion, so the call returning
        // without an error is not enough.
        assert_eq!(
            tombstoned, 1,
            "the tombstone must land once the last merge publishes"
        );
        assert_eq!(before_docs, st.reader().expect("reader").n_docs_total());
    }

    /// A delete that waits on a merge another process runs lands on the merged
    /// superfile. The merge moves only the pointer in storage, so the delete's
    /// own handle, which waits through it, learns of it by reading the
    /// manifest again: from memory it would meet the replaced superfile's
    /// seal until its budget ran out, or until the seal went stale, and then
    /// land its bit where no reader looks. The test above cannot tell, since
    /// its delete and its merges share one handle.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_delete_waiting_on_another_process_s_merge_lands_on_its_output() {
        /// Fewer attempts than would outlast the seal, so a delete that never
        /// sees the merge fails here rather than after two minutes.
        const SEALED_RETRY_BUDGET: u32 = 4;

        let dir = TempDir::new().expect("tempdir");
        let compactor = make_st(&dir);
        let doomed = "alpha first";
        for term in ["alpha", "bravo"] {
            commit_titles(
                &compactor,
                &[&format!("{term} first"), &format!("{term} second")],
            );
        }
        let live = listed_ids(&compactor);
        let storage = ParkedDeleteStorage::new(&dir);
        let deleter = Supertable::open(
            default_supertable_options()
                .with_storage(Arc::clone(&storage) as Arc<dyn StorageProvider>)
                .with_max_sealed_retries(SEALED_RETRY_BUDGET),
        )
        .expect("open the deleter");
        let prepared = compactor
            .prepare_compaction_job(
                CompactionJob {
                    partition_key: Vec::new(),
                    inputs: live.clone(),
                    ..CompactionJob::default()
                },
                DEFAULT_STALE_SEAL_TIMEOUT,
            )
            .await
            .expect("prepare");

        storage.hold_after_reads_of(&live);
        let delete = task::spawn_blocking(move || {
            deleter
                .delete(col("title").eq(lit(doomed)))
                .map(|s| (s.matched(), s.n_tombstoned()))
        });
        storage
            .parked
            .acquire()
            .await
            .expect("parked never closes")
            .forget();
        let committed = compactor.commit_compaction_batch(vec![prepared]).await;
        storage.release();
        let deleted = delete.await.expect("delete task");
        committed.expect("the merge commits");
        assert_eq!(
            deleted.expect("the delete follows the merge"),
            (1, 1),
            "one row matched and one deleted"
        );

        let checker =
            Supertable::open(default_supertable_options().with_storage(local_storage(&dir)))
                .expect("open checker");
        let again = task::spawn_blocking(move || checker.delete(col("title").eq(lit(doomed))))
            .await
            .expect("delete task")
            .expect("delete");
        assert_eq!(again.matched(), 0, "the row is gone for every later open");
    }

    /// A batch that loses the manifest CAS retries as a batch: the merges are
    /// already done and their outputs already staged, so the second attempt
    /// re-resolves the inputs against the refreshed manifest and commits the
    /// same batch. Nothing is re-merged and nothing is lost.
    ///
    /// The race is a real concurrent writer rather than an injected fault,
    /// because that is the contention the retry loop is built for: a writer
    /// moves the pointer between the batch's manifest read and its CAS.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_batch_commits_alongside_a_racing_writer() {
        let dir = TempDir::new().expect("tempdir");
        let st = make_st(&dir);
        for term in ["alpha", "bravo", "charlie", "delta"] {
            commit_titles(&st, &[&format!("{term} first"), &format!("{term} second")]);
        }
        let before_docs = st.reader().expect("reader").n_docs_total();
        let live: Vec<Uuid> = listed_ids(&st);
        assert_eq!(live.len(), 4, "fixture");

        // Two jobs in one batch, racing a writer commit. The batch may lose its
        // pointer CAS to the writer and retry, or win outright; either way
        // both the merge and the append must land.
        let racing = st.clone();
        let writer = task::spawn_blocking(move || {
            commit_titles(&racing, &["echo first", "echo second"]);
        });
        let jobs = vec![
            CompactionJob {
                partition_key: Vec::new(),
                inputs: vec![live[0], live[1]],
                ..CompactionJob::default()
            },
            CompactionJob {
                partition_key: Vec::new(),
                inputs: vec![live[2], live[3]],
                ..CompactionJob::default()
            },
        ];
        st.run_compaction_jobs(jobs, DEFAULT_STALE_SEAL_TIMEOUT, 2)
            .await
            .expect("the batch must commit despite a racing writer");
        writer.await.expect("writer task");

        st.refresh().await.expect("refresh");
        let listed: Vec<Uuid> = st
            .reader()
            .expect("reader")
            .manifest()
            .get_all_superfiles()
            .iter()
            .map(|e| e.superfile_id)
            .collect();
        for input in &live {
            assert!(
                !listed.contains(input),
                "every merged input must be gone: {input}"
            );
        }
        assert_eq!(
            st.reader().expect("reader").n_docs_total(),
            before_docs + 2,
            "the merge kept its rows and the racing writer's two landed"
        );
    }

    /// The retry path hands a failed attempt's unwritten superfile bytes back
    /// to the jobs that own them, keyed by storage path, so the next attempt
    /// re-PUTs exactly what is still owed and no job re-PUTs a sibling's
    /// bytes. Bytes whose owner was dropped from the batch are orphans for gc
    /// and must not be handed to anyone.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_retry_hands_unwritten_bytes_back_to_the_job_that_owes_them() {
        let dir = TempDir::new().expect("tempdir");
        let st = make_st(&dir);
        for term in ["alpha", "bravo", "charlie", "delta"] {
            commit_titles(&st, &[&format!("{term} first"), &format!("{term} second")]);
        }
        let live: Vec<Uuid> = listed_ids(&st);

        let mut batch = Vec::new();
        for pair in [[live[0], live[1]], [live[2], live[3]]] {
            batch.push(
                st.prepare_compaction_job(
                    CompactionJob {
                        partition_key: Vec::new(),
                        inputs: pair.to_vec(),
                        ..CompactionJob::default()
                    },
                    DEFAULT_STALE_SEAL_TIMEOUT,
                )
                .await
                .expect("prepare"),
            );
        }

        // Drain what a commit attempt would have taken, then hand it back with
        // one extra entry nobody in the batch owns.
        let outstanding: Vec<(String, Bytes)> = batch
            .iter_mut()
            .flat_map(|p| p.pending_storage_writes.drain(..))
            .collect();
        assert_eq!(outstanding.len(), 2, "one staged superfile per job");
        let owners: Vec<String> = batch
            .iter()
            .map(|p| p.new_entries[0].storage_path())
            .collect();

        let mut handed_back = outstanding.clone();
        handed_back.push(("orphan-of-a-dropped-job".to_string(), Bytes::new()));
        redistribute_pending_writes(&mut batch, handed_back);

        for (i, prepared) in batch.iter().enumerate() {
            let paths: Vec<&str> = prepared
                .pending_storage_writes
                .iter()
                .map(|(path, _)| path.as_str())
                .collect();
            assert_eq!(
                paths,
                vec![owners[i].as_str()],
                "job {i} must get back exactly its own bytes"
            );
        }

        // Nothing is left holding the orphan.
        let total: usize = batch.iter().map(|p| p.pending_storage_writes.len()).sum();
        assert_eq!(total, outstanding.len(), "the orphan must be dropped");

        // Leave no seals behind for the tempdir teardown.
        st.commit_compaction_batch(batch).await.expect("commit");
    }

    /// A job whose inputs another compactor merged away between planning and
    /// commit is dropped from the batch, not treated as a failure: there is
    /// nothing left for it to remove, and its output is an orphan for gc.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_job_whose_inputs_vanished_before_commit_is_dropped_not_failed() {
        let dir = TempDir::new().expect("tempdir");
        let st = make_st(&dir);
        for term in ["alpha", "bravo", "charlie", "delta"] {
            commit_titles(&st, &[&format!("{term} first"), &format!("{term} second")]);
        }
        let live: Vec<Uuid> = listed_ids(&st);

        // Prepare a job over the first two, then merge them away underneath it.
        let staged = st
            .prepare_compaction_job(
                CompactionJob {
                    partition_key: Vec::new(),
                    inputs: vec![live[0], live[1]],
                    ..CompactionJob::default()
                },
                DEFAULT_STALE_SEAL_TIMEOUT,
            )
            .await
            .expect("prepare");
        // The racing compactor treats every seal as stale, which is how a
        // second compactor takes over after the first one dies. Here the first
        // one has not died, but from the second's point of view the situation
        // is identical, and it is the only way to reach a committed merge over
        // inputs another job has already staged.
        st.run_compaction_job(
            CompactionJob {
                partition_key: Vec::new(),
                inputs: vec![live[0], live[1]],
                ..CompactionJob::default()
            },
            Duration::ZERO,
        )
        .await
        .expect("the racing compactor commits");

        let docs_before = st.reader().expect("reader").n_docs_total();
        st.commit_compaction_batch(vec![staged])
            .await
            .expect("a vanished job is benign, not an error");
        assert_eq!(
            st.reader().expect("reader").n_docs_total(),
            docs_before,
            "the dropped job must not have changed the table"
        );
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn compact_runs_multiple_compactions_on_separate_file_sets_in_same_job() {
        let dir = TempDir::new().expect("tempdir");
        let st = make_st(&dir);

        // Each superfile must be large enough that 30 combined overflow the 1 MiB
        // target, forcing the selector to emit two jobs. Write 4096 batches per
        // commit so each superfile holds 4096 × 2 = 8192 docs.
        let commit_bulk = |titles: &[&str]| {
            let mut w = st.writer().expect("writer");
            for _ in 0..4096 {
                w.append(&build_title_batch(titles)).expect("append");
            }
            w.commit().expect("commit");
        };

        // Batch A: ten superfiles; 10 × 8192 = 81920 docs total.
        commit_bulk(&["alpha first", "alpha second"]);
        commit_bulk(&["bravo first", "bravo second"]);
        commit_bulk(&["charlie first", "charlie second"]);
        commit_bulk(&["delta first", "delta second"]);
        commit_bulk(&["echo first", "echo second"]);
        commit_bulk(&["foxtrot first", "foxtrot second"]);
        commit_bulk(&["golf first", "golf second"]);
        commit_bulk(&["hotel first", "hotel second"]);
        commit_bulk(&["india first", "india second"]);
        commit_bulk(&["juliet first", "juliet second"]);

        // Batch B: twenty superfiles (2 iterations × 10 terms); 20 × 8192 = 163840 docs total.
        for _ in 0..2 {
            commit_bulk(&["kilo first", "kilo second"]);
            commit_bulk(&["lima first", "lima second"]);
            commit_bulk(&["mike first", "mike second"]);
            commit_bulk(&["november first", "november second"]);
            commit_bulk(&["oscar first", "oscar second"]);
            commit_bulk(&["papa first", "papa second"]);
            commit_bulk(&["quebec first", "quebec second"]);
            commit_bulk(&["romeo first", "romeo second"]);
            commit_bulk(&["sierra first", "sierra second"]);
            commit_bulk(&["tango first", "tango second"]);
        }

        // 30 superfiles total; 81920 + 163840 = 245760 docs.
        let manifest_id_before_first_compact = st.manifest_id();
        st.compact_async(&small_compact_cfg())
            .await
            .expect("second compact");

        // The selector packs the 30 small superfiles into several target-sized
        // jobs rather than one oversized merge, and each job writes one output
        // superfile. Count the OUTPUTS, not manifest generations: a pass runs
        // several merges at once and commits whichever have finished in a
        // single CAS, so generations count commits, not jobs. The exact job
        // count tracks
        // per-superfile byte size, which is format-dependent, so assert the
        // invariant — more than one — not a pinned number.
        let commits = st.manifest_id() - manifest_id_before_first_compact;
        assert!(commits >= 1, "compaction must have committed something");

        // All 245760 docs must be visible after compaction.
        let r = st.reader().expect("reader");
        assert_eq!(r.n_docs_total(), 245760, "all docs must be preserved");
        // Fewer than the original 30, and more than one: the inputs
        // consolidated into a handful of target-sized superfiles rather than
        // collapsing into a single oversized one.
        let n_superfiles = r.n_superfiles();
        assert!(
            (2..30).contains(&n_superfiles),
            "30 inputs must consolidate into several (< 30) superfiles, \
             got {n_superfiles}"
        );

        // ManifestSnapshot consistency: per-entry doc counts sum to 245760.
        let sfs = &r.manifest().superfiles;
        let total_from_manifest: u64 = sfs.iter().map(|s| s.n_docs).sum();
        assert_eq!(total_from_manifest, 245760);

        // ID range is monotonically ordered within each remaining superfile.
        for sf in sfs.iter() {
            assert!(sf.id_min <= sf.id_max);
        }

        drop(r);

        // FTS: batch-A terms committed once → 1 × 8192 = 8192 hits each.
        for term in &[
            "alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel", "india",
            "juliet",
        ] {
            let n: usize = st
                .token_match("title", term, BoolMode::And, None)
                .unwrap_or_else(|e| panic!("token_match for '{term}': {e}"))
                .iter()
                .map(|b| b.num_rows())
                .sum();
            assert_eq!(n, 8192, "term '{term}' should match exactly 8192 docs");
        }

        // FTS: batch-B terms committed twice → 2 × 8192 = 16384 hits each.
        for term in &[
            "kilo", "lima", "mike", "november", "oscar", "papa", "quebec", "romeo", "sierra",
            "tango",
        ] {
            let n: usize = st
                .token_match("title", term, BoolMode::And, None)
                .unwrap_or_else(|e| panic!("token_match for '{term}': {e}"))
                .iter()
                .map(|b| b.num_rows())
                .sum();
            assert_eq!(n, 16384, "term '{term}' should match exactly 16384 docs");
        }
    }

    // ---- admission against the connection budget ----

    /// A bounded budget whose floor is its quarter on any host, leaving the merges a share far
    /// above what the admission tests' merges need.
    const BUDGET_BYTES: u64 = 16 << 30;
    /// A small bounded budget, below what the floor's query term asks for, so the floor takes
    /// all of it.
    const SMALL_BUDGET_BYTES: u64 = 512 << 20;
    /// Small inputs of the small-budget test, each its own file.
    const SMALL_BUDGET_INPUTS: usize = 10;
    /// What the merge in flight is expected to charge in the room tests.
    const EXPECTED_BYTES: u64 = 1 << 20;
    /// What it has charged so far: part of what is expected.
    const CHARGED_BYTES: u64 = EXPECTED_BYTES / 4;
    /// What something other than the merge holds charged beside it.
    const FOREIGN_BYTES: u64 = EXPECTED_BYTES / 4;

    /// `charges` with one merge running, expected to charge
    /// [`EXPECTED_BYTES`] of `budget`, and the budget it charges.
    fn one_running_merge(
        charges: &mut MergeCharges,
        budget: &Arc<ConnectionMemoryBudget>,
    ) -> Arc<ConnectionMemoryBudget> {
        let group = MergeChargeGroup::new(budget, EXPECTED_BYTES as usize);
        let merge = Arc::clone(group.budget());
        charges.by_index.insert(
            0,
            Charge {
                held: 0,
                group: Some(group),
                output: 0,
                temp_files: 0,
            },
        );
        merge
    }

    /// `budget`'s room for another merge ([`ConnectionMemoryBudget::merge_room`]).
    fn room(budget: &ConnectionMemoryBudget) -> Option<u64> {
        budget.merge_room().map(|room| room as u64)
    }

    /// `budget`'s room a merge may be admitted into
    /// ([`ConnectionMemoryBudget::merge_admission_room`]).
    fn admission_room(budget: &ConnectionMemoryBudget) -> Option<u64> {
        budget.merge_admission_room().map(|room| room as u64)
    }

    /// The budget's room is what it has free less what the merges in flight
    /// have yet to charge of their estimates; a merge charging more than its
    /// estimate counts at what it charged. A measure-only budget has room for
    /// anything.
    #[test]
    fn the_budget_room_leaves_out_what_running_merges_have_yet_to_charge() {
        assert_eq!(room(&ConnectionMemoryBudget::measured()), None);
        let budget = ConnectionMemoryBudget::with_limit(BUDGET_BYTES);
        let free = budget.remaining().expect("bounded") as u64;
        let mut charges = MergeCharges::new(MergeMemory::default());
        assert_eq!(room(&budget), Some(free));
        let merge = one_running_merge(&mut charges, &budget);
        assert_eq!(room(&budget), Some(free - EXPECTED_BYTES));
        let held = merge.charge(CHARGED_BYTES as usize);
        assert_eq!(
            room(&budget),
            Some(free - EXPECTED_BYTES),
            "what a merge has charged moves from its unspent share to the used"
        );
        let past = merge.charge(EXPECTED_BYTES as usize);
        assert_eq!(
            room(&budget),
            Some(free - CHARGED_BYTES - EXPECTED_BYTES),
            "a merge past its estimate counts at what it charged"
        );
        drop((held, past));
        assert_eq!(room(&budget), Some(free - EXPECTED_BYTES));
    }

    /// The room a merge is admitted into is the room for another merge less
    /// the floor kept for queries and ingest: what running merges have yet to
    /// charge, and what another table's merge has charged, come out of it.
    #[test]
    fn admission_room_is_the_merge_room_less_the_floor() {
        let budget = ConnectionMemoryBudget::with_limit(BUDGET_BYTES);
        let share = budget.merge_share().expect("bounded") as u64;
        // Of the enforced limit, not the configured bytes.
        let floor = budget.limit().expect("bounded") as u64 - share;
        let admission = || admission_room(&budget);
        assert_eq!(admission(), Some(share), "nothing running: the whole share");
        let mut charges = MergeCharges::new(MergeMemory::default());
        let _merge = one_running_merge(&mut charges, &budget);
        assert_eq!(
            admission(),
            Some(share - EXPECTED_BYTES),
            "expected, not yet charged"
        );
        let _foreign = budget.charge(FOREIGN_BYTES as usize);
        assert_eq!(
            admission(),
            Some(share - EXPECTED_BYTES - FOREIGN_BYTES),
            "another table's charge counts beside it"
        );
        assert_eq!(admission(), room(&budget).map(|room| room - floor));
    }

    /// A charge something else holds beside a running merge counts once, in
    /// `used`: it is none of the merge's own spending, so it leaves the
    /// merge's unspent share as it was.
    #[test]
    fn a_charge_beside_a_running_merge_is_not_counted_as_its_spending() {
        let budget = ConnectionMemoryBudget::with_limit(BUDGET_BYTES);
        let free = budget.remaining().expect("bounded") as u64;
        let mut charges = MergeCharges::new(MergeMemory::default());
        let merge = one_running_merge(&mut charges, &budget);
        let _own = merge.charge(CHARGED_BYTES as usize);
        let _foreign = budget.charge(FOREIGN_BYTES as usize);
        assert_eq!(room(&budget), Some(free - EXPECTED_BYTES - FOREIGN_BYTES));
    }

    /// Another table's merges on the same connection leave out what they have
    /// yet to charge too, so tables compacting at once stay within the room
    /// together; a merge that has run leaves out nothing, though its budget
    /// lives on.
    #[test]
    fn the_budget_room_leaves_out_what_other_tables_merges_have_yet_to_charge() {
        let budget = ConnectionMemoryBudget::with_limit(BUDGET_BYTES);
        let free = budget.remaining().expect("bounded") as u64;
        let mut ours = MergeCharges::new(MergeMemory::default());
        let mut theirs = MergeCharges::new(MergeMemory::default());
        one_running_merge(&mut ours, &budget);
        let their_merge = one_running_merge(&mut theirs, &budget);
        let held = their_merge.charge(CHARGED_BYTES as usize);
        assert_eq!(room(&budget), Some(free - 2 * EXPECTED_BYTES));
        drop((held, theirs));
        assert_eq!(room(&budget), Some(free - EXPECTED_BYTES));
    }

    /// Committing finished merges frees host memory and temp files, so a
    /// refusal of either commits them early; a finished merge charges the
    /// connection budget nothing, so a refusal of its room alone does not.
    #[test]
    fn only_a_refusal_a_commit_relieves_commits_early() {
        assert!(
            !refusal_frees_by_committing(true, true),
            "the connection budget refused"
        );
        assert!(refusal_frees_by_committing(false, true), "the host refused");
        assert!(refusal_frees_by_committing(true, false), "the disk refused");
    }

    /// Inputs of the cut fixture's job.
    const CUT_INPUTS: usize = 6;
    /// Rows of each of the cut fixture's inputs.
    const CUT_INPUT_ROWS: u64 = 1_000;
    /// Bytes a row of the cut fixture decodes to.
    const CUT_ROW_BYTES: u64 = 100;

    /// The cut fixture: a job of [`CUT_INPUTS`] alike inputs, and its shapes.
    fn cut_fixture() -> (CompactionJob, Vec<InputShape>) {
        let shape = InputShape {
            bytes: CUT_ROW_BYTES,
            live_docs: CUT_INPUT_ROWS,
            widths: InputWidths {
                decoded_row: Some(CUT_ROW_BYTES),
                fts_tokens: Some(CUT_INPUT_ROWS),
                fts_terms: Some(CUT_INPUT_ROWS),
                input_rows: Some(CUT_INPUT_ROWS),
            },
        };
        let job = CompactionJob {
            inputs: (0..CUT_INPUTS as u128).map(Uuid::from_u128).collect(),
            input_bytes: CUT_INPUTS as u64 * CUT_ROW_BYTES,
            live_docs: CUT_INPUTS as u64 * CUT_INPUT_ROWS,
            estimated_output_bytes: CUT_INPUTS as u64 * CUT_ROW_BYTES,
            ..CompactionJob::default()
        };
        (job, vec![shape; CUT_INPUTS])
    }

    /// Caches and queries' working memory reserve beside merge charges, so
    /// what they hold leaves merges their room: a connection they fill still
    /// admits a whole job that fits beside what merges charge.
    #[test]
    fn what_caches_reserve_leaves_a_merge_its_room() {
        let (job, shapes) = cut_fixture();
        let charges = MergeCharges::new(MergeMemory::default());
        let all = charges
            .memory
            .admission_charge(&job, combined_widths(&shapes));
        let budget = ConnectionMemoryBudget::with_limit(BUDGET_BYTES);
        let free = budget.remaining().expect("bounded") as u64;
        let _cache = budget
            .try_reserve((free - all / 2) as usize)
            .expect("the cache fits");
        assert!(
            (budget.remaining().expect("bounded") as u64) < all,
            "guard: the cache leaves less free than the job charges"
        );
        let room = room(&budget).expect("bounded");
        assert_eq!(room, free);
        assert_eq!(
            fit_job_to_room(&job, &shapes, &charges.memory, room),
            Some(CUT_INPUTS)
        );
    }

    /// A job is cut to the most of its first inputs whose merge fits the
    /// room, never below two; its rows and output shrink with them.
    #[test]
    fn a_job_is_cut_to_the_most_inputs_that_fit_the_room() {
        let (job, shapes) = cut_fixture();
        let memory = MergeMemory::default();
        let charge = |kept| cut_charge(&memory, &job, &shapes, kept);
        let all = charge(CUT_INPUTS);
        assert!(
            charge(CUT_INPUTS - 1) < all,
            "guard: fewer inputs charge less"
        );
        assert_eq!(
            fit_job_to_room(&job, &shapes, &memory, all),
            Some(CUT_INPUTS)
        );
        assert_eq!(
            fit_job_to_room(&job, &shapes, &memory, all - 1),
            Some(CUT_INPUTS - 1)
        );
        let fewest = charge(MIN_MERGE_INPUTS);
        assert_eq!(
            fit_job_to_room(&job, &shapes, &memory, fewest),
            Some(MIN_MERGE_INPUTS)
        );
        assert_eq!(fit_job_to_room(&job, &shapes, &memory, fewest - 1), None);
        for kept in MIN_MERGE_INPUTS..=CUT_INPUTS {
            assert_eq!(
                fit_job_to_room(&job, &shapes, &memory, charge(kept)),
                Some(kept),
                "room for {kept} inputs keeps {kept}"
            );
        }

        let cut = job_part(&job, &shapes, 0..2);
        assert_eq!(cut.inputs, job.inputs[..2]);
        assert_eq!(cut.input_bytes, 2 * CUT_ROW_BYTES);
        assert_eq!(cut.live_docs, 2 * CUT_INPUT_ROWS);
        assert_eq!(cut.estimated_output_bytes, 2 * CUT_ROW_BYTES);
    }

    /// A merge's inputs tell its estimate the widest decoded row, as each
    /// input's batches are sized by its own, and their tokens and rows
    /// together; each is unknown where an input's is.
    #[test]
    fn inputs_combine_to_their_widest_row_and_all_their_tokens() {
        let shape = |row, tokens, rows| InputShape {
            widths: InputWidths {
                decoded_row: row,
                fts_tokens: tokens,
                fts_terms: tokens,
                input_rows: rows,
            },
            ..InputShape::default()
        };
        let (tokens, rows) = ([1, 2, 3], [4, 5, 6]);
        let known = [
            shape(Some(CUT_ROW_BYTES), Some(tokens[0]), Some(rows[0])),
            shape(Some(3 * CUT_ROW_BYTES), Some(tokens[1]), Some(rows[1])),
            shape(Some(2 * CUT_ROW_BYTES), Some(tokens[2]), Some(rows[2])),
        ];
        assert_eq!(
            combined_widths(&known),
            InputWidths {
                decoded_row: Some(3 * CUT_ROW_BYTES),
                fts_tokens: Some(tokens.iter().sum()),
                fts_terms: Some(tokens.iter().sum()),
                input_rows: Some(rows.iter().sum()),
            }
        );
        let unknown = [
            shape(Some(CUT_ROW_BYTES), None, Some(1)),
            shape(None, Some(1), None),
        ];
        assert_eq!(combined_widths(&unknown), InputWidths::default());
    }

    /// Superfiles each admission-test and gate table is written as, one a
    /// commit.
    const GATE_COMMITS: usize = 4;
    /// Rows of each commit of the admission-cut table: a cut to two inputs
    /// is too small to be reordered, three are not.
    const CUT_COMMIT_ROWS: usize = 1_500;

    /// A table's superfiles merged in one job.
    fn whole_table_job(superfiles: &[Arc<SuperfileEntry>]) -> CompactionJob {
        CompactionJob {
            inputs: superfiles.iter().map(|e| e.superfile_id).collect(),
            input_bytes: superfiles.iter().map(|e| stored_bytes(e)).sum(),
            live_docs: superfiles.iter().map(|e| e.n_docs).sum(),
            input_live_docs: superfiles.iter().map(|e| e.n_docs).collect(),
            ..CompactionJob::default()
        }
    }

    /// A table of `make()`'s options written as `batches`, one commit each,
    /// reopened on `budget` so what it charges is the merge's alone.
    fn gate_table(
        dir: &TempDir,
        make: impl Fn() -> SupertableOptions,
        batches: &[RecordBatch],
        budget: &Arc<ConnectionMemoryBudget>,
    ) -> Supertable {
        let storage = local_storage(dir);
        let st = Supertable::create(make().with_storage(Arc::clone(&storage))).expect("create");
        for batch in batches {
            let mut w = st.writer().expect("writer");
            w.append(batch).expect("append");
            w.commit().expect("commit");
        }
        let mut opts = make().with_storage(storage);
        opts.connection_memory_budget = Arc::clone(budget);
        Supertable::create(opts).expect("reopen")
    }

    /// A job too large for the budget's room is cut to the inputs that fit
    /// when it starts, and the inputs left out merge as a job of their own
    /// in the same pass.
    #[tokio::test(flavor = "multi_thread")]
    async fn admission_cuts_a_job_to_the_budget_room() {
        let batches: Vec<RecordBatch> = (0..GATE_COMMITS)
            .map(|c| {
                let titles: Vec<String> = (0..CUT_COMMIT_ROWS)
                    .map(|r| gate_title(c * CUT_COMMIT_ROWS + r))
                    .collect();
                let titles: Vec<&str> = titles.iter().map(String::as_str).collect();
                build_title_batch(&titles)
            })
            .collect();
        let dir = TempDir::new().expect("tempdir");
        let sizing = ConnectionMemoryBudget::measured();
        let st = gate_table(&dir, default_supertable_options, &batches, &sizing);
        let superfiles = st
            .reader()
            .expect("reader")
            .manifest()
            .get_all_superfiles()
            .to_vec();
        let job = whole_table_job(&superfiles);
        let memory = st.merge_memory(None);
        let shapes = footer_shapes(&st, &job, &memory).await;
        let charge = |kept| cut_charge(&memory, &job, &shapes, kept);
        let (two, three) = (charge(2), charge(3));
        assert!(two < three, "guard: a third input charges more");

        // Another merge holds all of the merges' share but room between two inputs and three.
        let room = (two + three) / 2;
        let budget = ConnectionMemoryBudget::with_limit(BUDGET_BYTES);
        let share = budget.merge_share().expect("bounded") as u64;
        let _other = budget.charge((share - room) as usize);
        drop(st);
        let mut opts = default_supertable_options().with_storage(local_storage(&dir));
        opts.connection_memory_budget = Arc::clone(&budget);
        let st = Supertable::create(opts).expect("reopen bounded");
        let room_now = admission_room(&budget).expect("bounded");
        assert!(
            two <= room_now && room_now < three,
            "guard: room for two inputs only"
        );

        st.run_compaction_jobs_with(vec![job], DEFAULT_STALE_SEAL_TIMEOUT, 1, || None)
            .await
            .expect("pass");
        assert_eq!(budget.started_without_room(), 0, "the cut job fit");
        let after = st
            .reader()
            .expect("reader")
            .manifest()
            .get_all_superfiles()
            .len();
        assert_eq!(
            after,
            GATE_COMMITS / 2,
            "every input merged, two at a time, in the one pass"
        );
    }

    /// What a merge sees of the connection budget as its build starts.
    struct SeesBudget {
        budget: Arc<ConnectionMemoryBudget>,
        /// Merges running, and the merge room, as the build started.
        seen: Mutex<Option<(usize, Option<usize>)>>,
    }

    impl SuperfileMerge for SeesBudget {
        fn build(
            &self,
            inputs: MergeInputs<'_>,
            output: &mut dyn Write,
        ) -> Result<BuiltSuperfileStats, BuildError> {
            let seen = (self.budget.merges_running(), self.budget.merge_room());
            *self.seen.lock().expect("seen") = Some(seen);
            CompactionMerge.build(inputs, output)
        }

        fn preserves_tombstones(&self) -> bool {
            CompactionMerge.preserves_tombstones()
        }
    }

    /// A reindex step's merge, planned as reindex plans it, is admitted as a pass admits one: it
    /// runs counted, its expected peak held out of the merge room so no other merge is admitted
    /// into it, and it stops counting once it has run.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_merge_run_on_its_own_holds_its_expected_peak_out_of_the_room() {
        let batches: Vec<RecordBatch> = (0..GATE_COMMITS)
            .map(|c| build_title_batch(&[gate_title(c).as_str()]))
            .collect();
        let dir = TempDir::new().expect("tempdir");
        let budget = ConnectionMemoryBudget::with_limit(BUDGET_BYTES);
        let st = gate_table(&dir, default_supertable_options, &batches, &budget);
        let superfiles = st
            .reader()
            .expect("reader")
            .manifest()
            .get_all_superfiles()
            .to_vec();
        let entry = &superfiles[0];
        let stale = StaleSuperfile {
            superfile_id: entry.superfile_id,
            partition_key: entry.partition_key.clone(),
            live_bytes: stored_bytes(entry),
            rows: entry.n_docs,
            fts: FtsStaleness::default(),
            has_duplicated_region_keys: true,
            lacks_flag_index: false,
        };
        let (job, _) = plan_jobs(&[stale], ReindexMode::Rewrite).remove(0);
        let memory = st.merge_memory(None);
        let shapes = footer_shapes(&st, &job, &memory).await;
        let expected = memory.admission_charge(&job, combined_widths(&shapes)) as usize;
        let room = budget.merge_room().expect("bounded");
        assert!(
            0 < expected && expected < room,
            "the step is charged and fits"
        );

        let merge = Arc::new(SeesBudget {
            budget: Arc::clone(&budget),
            seen: Mutex::new(None),
        });
        let outcome = st
            .run_compaction_job_with(job, DEFAULT_STALE_SEAL_TIMEOUT, Arc::clone(&merge) as _)
            .await
            .expect("job");
        assert!(matches!(outcome, JobOutcome::Committed), "{outcome:?}");
        let (running, room_while) = merge.seen.lock().expect("seen").expect("the build ran");
        assert_eq!(running, 1, "the merge runs counted");
        assert!(
            room_while.expect("bounded") <= room - expected,
            "the merge holds its expected peak out of the room: {room_while:?} of {room} \
             expecting {expected}"
        );
        assert_eq!(budget.merges_running(), 0, "it stops counting once run");
        assert_eq!(budget.started_without_room(), 0, "it fit");
    }

    /// The table of the admission tests: `commits` small files, one per commit, and a job
    /// merging all of them.
    fn small_files(dir: &TempDir, commits: usize) -> CompactionJob {
        let batches: Vec<RecordBatch> = (0..commits)
            .map(|c| {
                let titles: Vec<String> = (0..CUT_COMMIT_ROWS)
                    .map(|r| gate_title(c * CUT_COMMIT_ROWS + r))
                    .collect();
                let titles: Vec<&str> = titles.iter().map(String::as_str).collect();
                build_title_batch(&titles)
            })
            .collect();
        let sizing = ConnectionMemoryBudget::measured();
        let st = gate_table(dir, default_supertable_options, &batches, &sizing);
        let superfiles = st
            .reader()
            .expect("reader")
            .manifest()
            .get_all_superfiles()
            .to_vec();
        whole_table_job(&superfiles)
    }

    /// `dir`'s table reopened on `budget`, after one compaction pass of `job`: its file count.
    async fn files_after_a_pass(
        dir: &TempDir,
        budget: &Arc<ConnectionMemoryBudget>,
        job: CompactionJob,
    ) -> usize {
        let mut opts = default_supertable_options().with_storage(local_storage(dir));
        opts.connection_memory_budget = Arc::clone(budget);
        let st = Supertable::create(opts).expect("reopen bounded");
        st.run_compaction_jobs_with(vec![job], DEFAULT_STALE_SEAL_TIMEOUT, 1, || None)
            .await
            .expect("pass");
        st.reader()
            .expect("reader")
            .manifest()
            .get_all_superfiles()
            .len()
    }

    /// With no room left for merges, as another table's merges hold the whole share, a job
    /// still starts when nothing of its own pass is merging, cut to its fewest inputs, and is
    /// counted as started without room.
    #[tokio::test(flavor = "multi_thread")]
    async fn with_no_room_left_a_job_still_starts_on_its_fewest_inputs() {
        let dir = TempDir::new().expect("tempdir");
        let job = small_files(&dir, GATE_COMMITS);
        let budget = ConnectionMemoryBudget::with_limit(BUDGET_BYTES);
        let _others = budget.charge(budget.merge_share().expect("bounded"));
        assert_eq!(admission_room(&budget), Some(0), "guard: no room left");

        let after = files_after_a_pass(&dir, &budget, job).await;
        let pairs = GATE_COMMITS / MIN_MERGE_INPUTS;
        assert_eq!(after, GATE_COMMITS - pairs, "the inputs merged in pairs");
        assert_eq!(budget.started_without_room(), pairs);
    }

    /// A budget the floor takes whole leaves merges no share, so the pass starts one merge at a
    /// time and its small files merge two at a time, one after another, each started without room.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_small_budget_merges_two_files_at_a_time() {
        let dir = TempDir::new().expect("tempdir");
        let job = small_files(&dir, SMALL_BUDGET_INPUTS);
        let budget = ConnectionMemoryBudget::with_limit(SMALL_BUDGET_BYTES);
        assert_eq!(
            budget.merge_share(),
            Some(0),
            "guard: the floor takes it all"
        );

        let after = files_after_a_pass(&dir, &budget, job).await;
        let pairs = SMALL_BUDGET_INPUTS / MIN_MERGE_INPUTS;
        assert_eq!(
            after,
            SMALL_BUDGET_INPUTS - pairs,
            "the inputs merged in pairs"
        );
        assert_eq!(budget.started_without_room(), pairs);
    }

    // ---- the estimate against what a merge charges ----

    /// The least the estimate of a merge may be of what it charged at its
    /// peak: below this, admission lets merges past the budget, so the
    /// estimate must cover the whole charge.
    const GATE_LOW: f64 = 1.0;
    /// The most, less the batches the decoder holds ahead only when the
    /// encoder lags ([`MergeMemory::admission_ahead`]): above this,
    /// admission holds back merges that would fit.
    const GATE_HIGH: f64 = 2.0;
    /// An over-estimate this small holds back no merge, so a tiny table,
    /// whose fixed costs outweigh its rows, passes past [`GATE_HIGH`]: the
    /// vector table's full-text title counts each input's terms apart.
    const GATE_HIGH_SLACK_BYTES: u64 = MIB;
    /// Words the gate tables' text draws from.
    const GATE_VOCABULARY: usize = 500;
    /// Words in a short title.
    const GATE_TITLE_WORDS: usize = 3;
    /// Odd multiplier scattering row numbers over the vocabulary.
    const GATE_MIX: usize = 2_654_435_761;
    /// Rows of each commit of the narrow and low-cardinality tables.
    const GATE_NARROW_ROWS: usize = 50_000;
    /// Columns of the wide table: more than two passes of them.
    const GATE_WIDE_COLUMNS: usize = 2 * PASS_FIELDS + 2;
    /// Rows of each commit of the wide table.
    const GATE_WIDE_ROWS: usize = 2_000;
    /// Distinct values of the low-cardinality table's text, so it is
    /// stored as a dictionary.
    const GATE_CATEGORIES: usize = 40;
    /// Bytes of each value of the dictionary table's text: far wider decoded
    /// than the dictionary index a row stores.
    const DICT_VALUE_BYTES: usize = 1_024;
    /// Distinct values of the dictionary table's text.
    const DICT_VALUES: usize = 4;
    /// One in this many of a mostly deleted input's rows is left.
    const MOSTLY_DELETED_KEEPS_ONE_IN: u64 = 20;
    /// Distinct hosts of the web-log table, few enough a row group stores
    /// them as a dictionary.
    const GATE_HOSTS: usize = 2_000;
    /// How often a test sizing a job checks again, as admission does.
    const CHECK_INTERVAL: Duration = Duration::from_millis(20);
    /// Checks a test lets sizing a job take before it calls it stuck.
    const MAX_SIZING_CHECKS: u32 = 500;
    /// Longer than any check takes that does not wait on storage, and far
    /// shorter than a read of the slow store.
    const CHECK_STUCK: Duration = Duration::from_millis(250);
    /// Unforced checks of a job with a footer that could not be read.
    const HELD_CHECKS: usize = 3;
    /// Far longer than a forced sizing takes whose reads fail at once.
    const FORCED_STUCK: Duration = Duration::from_secs(10);
    /// Each read of the slow store: far longer than a check.
    const SLOW_READ: Duration = Duration::from_secs(1);
    /// Statuses of the web-log table's rows.
    const GATE_STATUSES: [&str; 4] = ["ok", "not_found", "redirect", "server_error"];
    /// Rows of each commit of the full-text table: together more than a
    /// row group.
    const GATE_FTS_ROWS: usize = 20_000;
    /// Rows of each commit of the scale table: together past a million, so
    /// the per-row terms outweigh the fixed tables.
    const GATE_SCALE_ROWS: usize = 300_000;
    /// Words the long-text table's text draws from.
    const GATE_LONG_VOCABULARY: usize = 4_000;
    /// Distinct words in a long text: more than the order has slots.
    const GATE_LONG_WORDS: usize = 20;
    /// Rows of each commit of the long-text table: together more than a
    /// row group.
    const GATE_LONG_ROWS: usize = 17_000;
    /// Dimensions of the vector table's embeddings.
    const GATE_VECTOR_DIM: usize = 768;
    /// Rows of each commit of the vector table.
    const GATE_VECTOR_ROWS: usize = 100;
    /// Seed of the vector table's rotation and embeddings.
    const GATE_SEED: u64 = 42;
    /// The deleted gate table loses every this many rows: half of them.
    const GATE_DELETED_EVERY: u32 = 2;

    /// A short title of [`GATE_TITLE_WORDS`] words for row `row`.
    fn gate_title(row: usize) -> String {
        (0..GATE_TITLE_WORDS)
            .map(|w| {
                let word = (row * GATE_TITLE_WORDS + w).wrapping_mul(GATE_MIX) % GATE_VOCABULARY;
                format!("w{word}")
            })
            .collect::<Vec<_>>()
            .join(" ")
    }

    /// A long text of [`GATE_LONG_WORDS`] distinct words for row `row`: the
    /// words follow on from a start the row picks, so none repeats.
    fn gate_long_text(row: usize) -> String {
        let start = row.wrapping_mul(GATE_MIX) % GATE_LONG_VOCABULARY;
        (0..GATE_LONG_WORDS)
            .map(|w| format!("w{}", (start + w) % GATE_LONG_VOCABULARY))
            .collect::<Vec<_>>()
            .join(" ")
    }

    /// A text of [`GATE_LONG_WORDS`] words for row `row`, none of them in
    /// any other row.
    fn gate_unique_text(row: usize) -> String {
        (0..GATE_LONG_WORDS)
            .map(|w| format!("u{}", row * GATE_LONG_WORDS + w))
            .collect::<Vec<_>>()
            .join(" ")
    }

    /// One writer thread, so each commit writes one superfile.
    fn one_writer(opts: SupertableOptions) -> SupertableOptions {
        opts.with_writer_pool(Arc::new(
            ThreadPoolBuilder::new()
                .num_threads(1)
                .build()
                .expect("1-thread writer pool"),
        ))
    }

    /// Merge every superfile of a table of `make()`'s options written as
    /// `batches`, and check what the merge was estimated to charge the
    /// connection budget against what it charged at its peak.
    async fn assert_estimate_meets_the_charge(
        shape: &str,
        make: impl Fn() -> SupertableOptions,
        batches: Vec<RecordBatch>,
    ) {
        assert_estimate_meets_the_charge_deleting(shape, make, batches, None).await;
    }

    /// [`assert_estimate_meets_the_charge`] with every `deleted_every`th row
    /// of each superfile deleted before the merge, when given.
    async fn assert_estimate_meets_the_charge_deleting(
        shape: &str,
        make: impl Fn() -> SupertableOptions,
        batches: Vec<RecordBatch>,
        deleted_every: Option<u32>,
    ) {
        let dir = TempDir::new().expect("tempdir");
        let budget = ConnectionMemoryBudget::measured();
        let st = gate_table(&dir, make, &batches, &budget);
        let superfiles = st
            .reader()
            .expect("reader")
            .manifest()
            .get_all_superfiles()
            .to_vec();
        assert_eq!(
            superfiles.len(),
            batches.len(),
            "guard: a superfile a commit"
        );
        let tombstones: HashMap<Uuid, Arc<RoaringBitmap>> = deleted_every
            .map(|every| {
                superfiles
                    .iter()
                    .map(|e| {
                        let rows = (0..e.n_docs as u32).step_by(every as usize);
                        (e.superfile_id, Arc::new(rows.collect::<RoaringBitmap>()))
                    })
                    .collect()
            })
            .unwrap_or_default();
        let mut job = whole_table_job(&superfiles);
        for (live, entry) in job.input_live_docs.iter_mut().zip(&superfiles) {
            *live -= tombstones
                .get(&entry.superfile_id)
                .map_or(0, |rows| rows.len());
        }
        job.live_docs = job.input_live_docs.iter().sum();
        let memory = st.merge_memory(None);
        let shapes = footer_shapes(&st, &job, &memory).await;
        let estimate = memory.admission_charge(&job, combined_widths(&shapes));
        let ahead = memory.admission_ahead(&job, combined_widths(&shapes));
        let before = budget.peak();
        st.merge_superfiles(&superfiles, &tombstones)
            .await
            .expect("merge");
        let peak = budget.peak();
        assert!(peak > before, "guard: the merge charged the budget");
        let ratio = estimate as f64 / peak as f64;
        let unlagged = estimate.saturating_sub(ahead) as f64 / peak as f64;
        eprintln!(
            "estimate gate {shape}: estimate {estimate} peak {peak} ratio {ratio:.2} \
             less read-ahead {unlagged:.2}"
        );
        let slight = estimate.saturating_sub(peak as u64) <= GATE_HIGH_SLACK_BYTES;
        assert!(
            ratio >= GATE_LOW && (unlagged <= GATE_HIGH || slight),
            "{shape}: estimated {estimate} for a merge that charged {peak} at its peak"
        );
    }

    /// A table of a few narrow columns.
    #[tokio::test(flavor = "multi_thread")]
    async fn the_estimate_meets_the_charge_of_a_narrow_merge() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("title", DataType::LargeUtf8, false),
            Field::new("n", DataType::Int64, false),
        ]));
        let batches = (0..GATE_COMMITS)
            .map(|c| {
                let rows = c * GATE_NARROW_ROWS..(c + 1) * GATE_NARROW_ROWS;
                let titles: Vec<String> = rows.clone().map(gate_title).collect();
                let numbers: Vec<i64> = rows.map(|r| r as i64).collect();
                RecordBatch::try_new(
                    Arc::clone(&schema),
                    vec![
                        Arc::new(LargeStringArray::from(titles)),
                        Arc::new(Int64Array::from(numbers)),
                    ],
                )
                .expect("batch")
            })
            .collect();
        let make = || {
            one_writer(
                SupertableOptions::new(Arc::clone(&schema), vec![], vec![]).expect("options"),
            )
        };
        assert_estimate_meets_the_charge("narrow", make, batches).await;
    }

    /// A table more than two passes of columns wide. Its merge decodes every
    /// input's rows of a row group at once, and the estimate counts all of
    /// them, though the decoder runs that far ahead only under load.
    #[tokio::test(flavor = "multi_thread")]
    async fn the_estimate_meets_the_charge_of_a_wide_merge() {
        let schema = Arc::new(Schema::new(
            (0..GATE_WIDE_COLUMNS)
                .map(|f| Field::new(format!("c{f}"), DataType::Int64, true))
                .collect::<Vec<_>>(),
        ));
        let batches = (0..GATE_COMMITS)
            .map(|c| {
                let columns: Vec<ArrayRef> = (0..GATE_WIDE_COLUMNS)
                    .map(|f| {
                        let values: Vec<i64> = (0..GATE_WIDE_ROWS)
                            .map(|r| ((c * GATE_WIDE_ROWS + r) * GATE_WIDE_COLUMNS + f) as i64)
                            .collect();
                        Arc::new(Int64Array::from(values)) as ArrayRef
                    })
                    .collect();
                RecordBatch::try_new(Arc::clone(&schema), columns).expect("batch")
            })
            .collect();
        let make = || {
            one_writer(
                SupertableOptions::new(Arc::clone(&schema), vec![], vec![]).expect("options"),
            )
        };
        assert_estimate_meets_the_charge("wide", make, batches).await;
    }

    /// A table whose text is a few values, stored as a dictionary.
    #[tokio::test(flavor = "multi_thread")]
    async fn the_estimate_meets_the_charge_of_a_low_cardinality_merge() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("category", DataType::LargeUtf8, false),
            Field::new("n", DataType::Int64, false),
        ]));
        let batches = (0..GATE_COMMITS)
            .map(|c| {
                let rows = c * GATE_NARROW_ROWS..(c + 1) * GATE_NARROW_ROWS;
                let categories: Vec<String> = rows
                    .clone()
                    .map(|r| format!("category-{:02}", r % GATE_CATEGORIES))
                    .collect();
                let numbers: Vec<i64> = rows.map(|r| r as i64).collect();
                RecordBatch::try_new(
                    Arc::clone(&schema),
                    vec![
                        Arc::new(LargeStringArray::from(categories)),
                        Arc::new(Int64Array::from(numbers)),
                    ],
                )
                .expect("batch")
            })
            .collect();
        let make = || {
            one_writer(
                SupertableOptions::new(Arc::clone(&schema), vec![], vec![]).expect("options"),
            )
        };
        assert_estimate_meets_the_charge("lowcard", make, batches).await;
    }

    /// A merge of the dictionary table: few values, each far wider decoded
    /// than the index a row stores.
    #[tokio::test(flavor = "multi_thread")]
    async fn the_estimate_meets_the_charge_of_a_dictionary_merge() {
        assert_estimate_meets_the_charge("dictionary", dictionary_options, dictionary_batches())
            .await;
    }

    /// A merge of a web log: a host of long repeated names, a URL unique to
    /// each row, and a status of a few values.
    #[tokio::test(flavor = "multi_thread")]
    async fn the_estimate_meets_the_charge_of_a_web_log_merge() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("host", DataType::LargeUtf8, false),
            Field::new("url", DataType::LargeUtf8, false),
            Field::new("status", DataType::LargeUtf8, false),
        ]));
        let batches = (0..GATE_COMMITS)
            .map(|c| {
                let rows = c * GATE_NARROW_ROWS..(c + 1) * GATE_NARROW_ROWS;
                let hosts: Vec<String> = rows
                    .clone()
                    .map(|r| format!("www.site-{:04}.example.com", r * GATE_MIX % GATE_HOSTS))
                    .collect();
                let urls: Vec<String> = rows
                    .clone()
                    .zip(&hosts)
                    .map(|(r, host)| format!("https://{host}/articles/{r:08}"))
                    .collect();
                let statuses: Vec<&str> = rows
                    .map(|r| GATE_STATUSES[r % GATE_STATUSES.len()])
                    .collect();
                RecordBatch::try_new(
                    Arc::clone(&schema),
                    vec![
                        Arc::new(LargeStringArray::from(hosts)),
                        Arc::new(LargeStringArray::from(urls)),
                        Arc::new(LargeStringArray::from(statuses)),
                    ],
                )
                .expect("batch")
            })
            .collect();
        let make = || {
            one_writer(
                SupertableOptions::new(Arc::clone(&schema), vec![], vec![]).expect("options"),
            )
        };
        assert_estimate_meets_the_charge("weblog", make, batches).await;
    }

    /// The dictionary table's commits: few distinct values, each
    /// [`DICT_VALUE_BYTES`] wide.
    fn dictionary_batches() -> Vec<RecordBatch> {
        let schema = dictionary_schema();
        let values: Vec<String> = (0..DICT_VALUES)
            .map(|v| format!("{v}").repeat(DICT_VALUE_BYTES))
            .collect();
        (0..GATE_COMMITS)
            .map(|c| {
                let rows = c * CUT_COMMIT_ROWS..(c + 1) * CUT_COMMIT_ROWS;
                let column: Vec<&str> = rows.map(|r| values[r % DICT_VALUES].as_str()).collect();
                RecordBatch::try_new(
                    Arc::clone(&schema),
                    vec![Arc::new(LargeStringArray::from(column))],
                )
                .expect("batch")
            })
            .collect()
    }

    /// The dictionary table's one text column.
    fn dictionary_schema() -> Arc<Schema> {
        Arc::new(Schema::new(vec![Field::new(
            "category",
            DataType::LargeUtf8,
            false,
        )]))
    }

    /// Options of the dictionary table: no index.
    fn dictionary_options() -> SupertableOptions {
        one_writer(SupertableOptions::new(dictionary_schema(), vec![], vec![]).expect("options"))
    }

    /// The dictionary table at `dir`, reopened on `budget`, and a job
    /// merging all of it.
    fn dictionary_table(
        dir: &TempDir,
        budget: &Arc<ConnectionMemoryBudget>,
    ) -> (Supertable, CompactionJob) {
        let st = gate_table(dir, dictionary_options, &dictionary_batches(), budget);
        let superfiles = st
            .reader()
            .expect("reader")
            .manifest()
            .get_all_superfiles()
            .to_vec();
        let job = whole_table_job(&superfiles);
        (st, job)
    }

    /// The dictionary table at `dir`, written already, opened on a budget whose merges' share
    /// has `room` left, with the charge of other merges that leaves it.
    fn reopen_with_room(
        dir: &TempDir,
        room: u64,
    ) -> (Supertable, Arc<ConnectionMemoryBudget>, BudgetCharge) {
        let budget = ConnectionMemoryBudget::with_limit(BUDGET_BYTES);
        let share = budget.merge_share().expect("bounded") as u64;
        let others = budget.charge((share - room) as usize);
        let mut opts = dictionary_options().with_storage(local_storage(dir));
        opts.connection_memory_budget = Arc::clone(&budget);
        (
            Supertable::create(opts).expect("reopen bounded"),
            budget,
            others,
        )
    }

    /// `job`'s inputs as the manifest lists them now.
    fn entries_of(st: &Supertable, job: &CompactionJob) -> Vec<Arc<SuperfileEntry>> {
        job_entries(&st.inner().manifest.load(), job)
    }

    /// [`Supertable::footer_input_shapes`] of `job`'s inputs as the manifest
    /// lists them now.
    async fn job_footer_shapes(
        st: &Supertable,
        job: &CompactionJob,
        memory: &MergeMemory,
        permits: &Arc<Semaphore>,
        wait: bool,
        reads: &mut FooterReads,
    ) -> Option<Vec<InputShape>> {
        let entries = entries_of(st, job);
        st.footer_input_shapes(job, &entries, memory, permits, wait, reads)
            .await
    }

    /// `job`'s inputs sized from their footers, waiting for each open.
    async fn footer_shapes(
        st: &Supertable,
        job: &CompactionJob,
        memory: &MergeMemory,
    ) -> Vec<InputShape> {
        let (permits, mut reads) = (input_open_permits(), FooterReads::default());
        job_footer_shapes(st, job, memory, permits, true, &mut reads)
            .await
            .expect("a read that waits reads every footer")
    }

    /// A full-text column no row puts a token in holds no terms, so an
    /// input's terms are its other columns', not unknown, and the estimate
    /// counts them rather than every token.
    #[test]
    fn an_empty_full_text_column_counts_no_terms() {
        let dir = TempDir::new().expect("tempdir");
        let schema = Arc::new(Schema::new(vec![
            Field::new("title", DataType::LargeUtf8, false),
            Field::new("body", DataType::LargeUtf8, false),
        ]));
        let opts = SupertableOptions::new(
            Arc::clone(&schema),
            vec![FtsConfig::new("title"), FtsConfig::new("body")],
            vec![],
        )
        .expect("options with two full-text columns");
        let st = Supertable::create(opts.with_storage(local_storage(&dir))).expect("create");
        let titles: Vec<String> = (0..CUT_COMMIT_ROWS).map(gate_title).collect();
        let titles: Vec<&str> = titles.iter().map(String::as_str).collect();
        let bodies = vec![""; titles.len()];
        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(LargeStringArray::from(titles)) as ArrayRef,
                Arc::new(LargeStringArray::from(bodies)) as ArrayRef,
            ],
        )
        .expect("batch");
        let mut w = st.writer().expect("writer");
        w.append(&batch).expect("append");
        w.commit().expect("commit");

        let reader = st.reader().expect("reader");
        let manifest = reader.manifest();
        let entry = &manifest.get_all_superfiles()[0];
        let summary = |column| {
            let id = manifest.field_id(column).expect("an indexed column");
            entry.fts_summary.get(&id).expect("a summary").clone()
        };
        let (title, body) = (summary("title"), summary("body"));
        assert_eq!(
            body.n_terms_distinct, 0,
            "guard: the empty column counts no terms"
        );
        assert!(
            title.n_terms_distinct > 0,
            "guard: the other column counts its terms"
        );
        assert_eq!(fts_terms(entry), Some(title.n_terms_distinct));
    }

    /// Check after check, without waiting, size `job` through `reads` until
    /// it is sized, giving its shapes and the checks it took. No check may
    /// take [`CHECK_STUCK`], or the job more than [`MAX_SIZING_CHECKS`].
    async fn size_by_checks(
        st: &Supertable,
        job: &CompactionJob,
        memory: &MergeMemory,
        opens: &Arc<Semaphore>,
        reads: &mut FooterReads,
    ) -> (Vec<InputShape>, u32) {
        for checks in 1..=MAX_SIZING_CHECKS {
            let check = job_footer_shapes(st, job, memory, opens, false, reads);
            let check = time::timeout(CHECK_STUCK, check)
                .await
                .expect("a check does not wait on storage");
            if let Some(shapes) = check {
                return (shapes, checks);
            }
            time::sleep(CHECK_INTERVAL).await;
        }
        panic!("not sized within {MAX_SIZING_CHECKS} checks");
    }

    /// The shapes of the job sized last, once its footers are read.
    fn front_shapes(sizing: &BudgetSizing) -> Option<&[InputShape]> {
        sizing.front.as_ref()?.shapes.as_deref()
    }

    /// [`Supertable::fit_front_to_budget`], not forced, check after check
    /// until the front job is admitted or is sized and left waiting.
    async fn admit_by_checks(
        st: &Supertable,
        queued: &mut VecDeque<(usize, CompactionJob)>,
        charges: &MergeCharges,
        sizing: &mut BudgetSizing,
        settings: &mut MergeSettings,
    ) -> Option<InputWidths> {
        for _ in 0..MAX_SIZING_CHECKS {
            let admitted = st
                .fit_front_to_budget(queued, charges, sizing, settings, false)
                .await;
            if admitted.is_some() || front_shapes(sizing).is_some() {
                return admitted;
            }
            time::sleep(CHECK_INTERVAL).await;
        }
        panic!("not sized within {MAX_SIZING_CHECKS} checks");
    }

    /// Live rows of the dictionary table's inputs in the uneven-deletes
    /// test: most of some deleted, none of another.
    const UNEVEN_LIVE: [u64; GATE_COMMITS] = [50, CUT_COMMIT_ROWS as u64, 50, 50];

    /// A cut keeps its inputs' own live rows, not their share of the job's by
    /// their rows: inputs deleted unevenly would size the cut, and its
    /// output, as if deleted evenly.
    #[test]
    fn a_cut_of_unevenly_deleted_inputs_keeps_their_own_live_rows() {
        let dir = TempDir::new().expect("tempdir");
        let (st, mut job) = dictionary_table(&dir, &ConnectionMemoryBudget::measured());
        job.input_live_docs = UNEVEN_LIVE.to_vec();
        job.live_docs = UNEVEN_LIVE.iter().sum();
        let memory = st.merge_memory(None);
        let shapes = input_shapes(&job, &entries_of(&st, &job), &memory, |_| None);
        let kept = MIN_MERGE_INPUTS;
        let cut = job_part(&job, &shapes, 0..kept);
        let rest = job_part(&job, &shapes, kept..shapes.len());
        assert_eq!(cut.input_live_docs, UNEVEN_LIVE[..kept]);
        assert_eq!(cut.live_docs, UNEVEN_LIVE[..kept].iter().sum::<u64>());
        assert_eq!(rest.live_docs, UNEVEN_LIVE[kept..].iter().sum::<u64>());
    }

    /// While every input open is taken, a check sizing a job reads no
    /// footer and gives no shapes, so the job waits rather than being sized
    /// from the manifest's lower guess; once an open is free, a later check
    /// sizes it.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_job_sized_while_every_open_is_taken_waits_for_its_footers() {
        let dir = TempDir::new().expect("tempdir");
        let (st, job) = dictionary_table(&dir, &ConnectionMemoryBudget::measured());
        let memory = st.merge_memory(None);
        let mut reads = FooterReads::default();
        let opens = Arc::new(Semaphore::new(0));
        let waits = job_footer_shapes(&st, &job, &memory, &opens, false, &mut reads).await;
        assert!(waits.is_none(), "no shapes while every open is taken");
        time::sleep(CHECK_INTERVAL).await;
        assert!(reads.rows.is_empty(), "no footer read");
        opens.add_permits(1);
        let (read, _) = size_by_checks(&st, &job, &memory, &opens, &mut reads).await;
        assert!(
            widest_row(&read) >= DICT_VALUE_BYTES as u64,
            "sized from its footers"
        );
    }

    /// The dictionary table at `dir`, written already, reopened over storage
    /// whose every read takes `delay`, which it hands back to hold or count.
    fn reopen_slow(dir: &TempDir, delay: Duration) -> (Supertable, Arc<SlowStorage>) {
        let slow = SlowStorage::wrap(local_storage(dir), delay);
        let storage: Arc<dyn StorageProvider> = Arc::<SlowStorage>::clone(&slow);
        let st = Supertable::create(dictionary_options().with_storage(storage)).expect("reopen");
        (st, slow)
    }

    /// A check sizing a job while object storage holds its footer reads
    /// gives no shapes at once, so the loop it runs on goes on joining and
    /// committing merges; once reads go on a later check sizes it, and
    /// sizing it again reads no footer twice.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_job_sized_while_its_footers_are_held_waits_then_reads_each_once() {
        let dir = TempDir::new().expect("tempdir");
        let (_, job) = dictionary_table(&dir, &ConnectionMemoryBudget::measured());
        let (st, slow) = reopen_slow(&dir, Duration::ZERO);
        let memory = st.merge_memory(None);
        let opens = Arc::new(Semaphore::new(MAX_CONCURRENT_INPUT_OPENS));
        let mut reads = FooterReads::default();

        let before = slow.reads();
        slow.hold_reads();
        let held = job_footer_shapes(&st, &job, &memory, &opens, false, &mut reads);
        let held = time::timeout(CHECK_STUCK, held)
            .await
            .expect("a check does not wait on storage");
        assert!(held.is_none(), "no shapes while footer reads are held");
        slow.release_reads();

        let (sized, _) = size_by_checks(&st, &job, &memory, &opens, &mut reads).await;
        assert!(
            slow.reads() > before,
            "guard: footers are read from storage"
        );
        assert_eq!(
            reads.rows.len(),
            job.inputs.len(),
            "every input's footer is kept"
        );
        let made = slow.reads();
        let again = job_footer_shapes(&st, &job, &memory, &opens, false, &mut reads)
            .await
            .expect("sized again at once");
        assert!(reads.reading.is_empty(), "no footer is read twice");
        assert_eq!(slow.reads(), made, "no footer is read twice");
        assert_eq!(again, sized);
    }

    /// On storage slower than a check for every read, no check waits on
    /// it, and the reads go on between checks, so the job is still sized.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_job_on_storage_slower_than_a_check_is_sized_by_later_checks() {
        let dir = TempDir::new().expect("tempdir");
        let (_, job) = dictionary_table(&dir, &ConnectionMemoryBudget::measured());
        let (st, _slow) = reopen_slow(&dir, SLOW_READ);
        let memory = st.merge_memory(None);
        let opens = Arc::new(Semaphore::new(MAX_CONCURRENT_INPUT_OPENS));
        let mut reads = FooterReads::default();
        let (shapes, checks) = size_by_checks(&st, &job, &memory, &opens, &mut reads).await;
        assert!(checks > 1, "guard: the reads outlast a check");
        assert!(
            widest_row(&shapes) >= DICT_VALUE_BYTES as u64,
            "sized from its footers"
        );
    }

    /// A footer that cannot be read is tried once a pass, and holds its job
    /// back until it is forced, which sizes that input from the manifest.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_footer_that_cannot_be_read_is_tried_once_and_its_job_waits_until_forced() {
        let dir = TempDir::new().expect("tempdir");
        let (_, job) = dictionary_table(&dir, &ConnectionMemoryBudget::measured());
        let remote = FaultStorage::wrap(local_storage(&dir));
        let storage: Arc<dyn StorageProvider> = Arc::<FaultStorage>::clone(&remote);
        let st = Supertable::create(dictionary_options().with_storage(storage)).expect("reopen");
        let memory = st.merge_memory(None);
        let (opens, mut reads) = (input_open_permits(), FooterReads::default());

        for op in [FaultOp::Get, FaultOp::GetRange] {
            remote.fail(op, "", usize::MAX);
        }
        let forced = job_footer_shapes(&st, &job, &memory, opens, true, &mut reads);
        let forced = time::timeout(FORCED_STUCK, forced)
            .await
            .expect("each footer is tried once")
            .expect("a forced job is sized");
        let tried = remote.fired();
        assert!(tried > 0, "guard: the footers were tried");
        assert_eq!(
            forced,
            input_shapes(&job, &entries_of(&st, &job), &memory, |_| None)
        );
        for _ in 0..HELD_CHECKS {
            let check = job_footer_shapes(&st, &job, &memory, opens, false, &mut reads);
            let check = time::timeout(CHECK_STUCK, check)
                .await
                .expect("a check does not wait on storage");
            assert_eq!(check, None, "a job is not admitted on the manifest's guess");
        }
        let again = job_footer_shapes(&st, &job, &memory, opens, true, &mut reads);
        let again = time::timeout(FORCED_STUCK, again)
            .await
            .expect("each footer is tried once");
        assert_eq!(remote.fired(), tried, "no footer is tried twice");
        assert_eq!(again, Some(forced));
    }

    /// Deleting rows from an input leaves its other rows as wide as they
    /// were, so with no footer read its rows are guessed at the same width.
    #[test]
    fn deleted_rows_leave_an_inputs_guessed_row_as_wide() {
        let dir = TempDir::new().expect("tempdir");
        let (st, whole) = dictionary_table(&dir, &ConnectionMemoryBudget::measured());
        let memory = st.merge_memory(None);
        let entries = entries_of(&st, &whole);
        let mostly_deleted = CompactionJob {
            input_live_docs: (whole.input_live_docs.iter())
                .map(|n| n / MOSTLY_DELETED_KEEPS_ONE_IN)
                .collect(),
            live_docs: whole.live_docs / MOSTLY_DELETED_KEEPS_ONE_IN,
            ..whole.clone()
        };
        let row = |job| widest_row(&input_shapes(job, &entries, &memory, |_| None));
        assert_eq!(row(&mostly_deleted), row(&whole));
    }

    /// A table with no storage holds every superfile's reader in its store,
    /// so its inputs' footers are read from there: a check sizes its job from
    /// them, without waiting for a forced pass.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_table_without_storage_sizes_its_jobs_from_the_readers_it_holds() {
        let st = Supertable::create(dictionary_options()).expect("create");
        for batch in dictionary_batches() {
            let mut w = st.writer().expect("writer");
            w.append(&batch).expect("append");
            w.commit().expect("commit");
        }
        let superfiles = st
            .reader()
            .expect("reader")
            .manifest()
            .get_all_superfiles()
            .to_vec();
        let job = whole_table_job(&superfiles);
        let memory = st.merge_memory(None);
        let (opens, mut reads) = (input_open_permits(), FooterReads::default());

        let forced = job_footer_shapes(&st, &job, &memory, opens, true, &mut reads)
            .await
            .expect("a forced job is sized");
        assert!(
            widest_row(&forced) >= DICT_VALUE_BYTES as u64,
            "sized from the footers, not the stored bytes"
        );
        let check = job_footer_shapes(&st, &job, &memory, opens, false, &mut reads);
        let check = time::timeout(CHECK_STUCK, check)
            .await
            .expect("a check does not wait");
        assert_eq!(check, Some(forced), "a check sizes the job as well");
    }

    /// A footer read that panics.
    async fn panicking_read() -> (Uuid, Option<u64>) {
        panic!("a footer read panics")
    }

    /// A footer read that panics counts as one that could not be read: its
    /// input is left the manifest's guess, its job waits until forced, and
    /// the read is not tried again.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_footer_read_that_panics_counts_as_one_that_failed() {
        let dir = TempDir::new().expect("tempdir");
        let (st, job) = dictionary_table(&dir, &ConnectionMemoryBudget::measured());
        let manifest = st.inner().manifest.load_full();
        let entries = job_entries(&manifest, &job);
        let (opens, mut reads) = (input_open_permits(), FooterReads::default());
        reads.schema = Some(manifest.scalar_schema());
        let task = reads.reading.spawn(panicking_read());
        reads.inputs.insert(task.id(), entries[0].superfile_id);

        let forced = reads.rows(&entries, &manifest, opens, true).await;
        let forced = forced.expect("a forced job is sized");
        assert_eq!(forced[0], None, "the read that panicked sized nothing");
        assert!(
            forced[1..].iter().all(Option::is_some),
            "guard: the other footers were read"
        );
        let check = reads.rows(&entries, &manifest, opens, false).await;
        assert_eq!(check, None, "a job is not admitted on the manifest's guess");
        assert!(reads.reading.is_empty(), "the read is not tried again");
    }

    /// Inputs sized before a column is added are sized again after: a row
    /// counts the null bytes of the columns its file lacks.
    #[tokio::test(flavor = "multi_thread")]
    async fn inputs_are_sized_again_under_a_new_schema() {
        let dir = TempDir::new().expect("tempdir");
        let (st, job) = dictionary_table(&dir, &ConnectionMemoryBudget::measured());
        let (opens, mut reads) = (input_open_permits(), FooterReads::default());
        let memory = st.merge_memory(None);
        let before = job_footer_shapes(&st, &job, &memory, opens, true, &mut reads)
            .await
            .expect("sized");
        st.apply_schema(
            &SchemaPatch::new(vec![FieldPatch::named("extra").with_type(DataType::Int64)]),
            None,
        )
        .expect("add a column");
        let memory = st.merge_memory(None);
        let after = job_footer_shapes(&st, &job, &memory, opens, true, &mut reads)
            .await
            .expect("sized again");
        assert_ne!(after, before, "guard: the new column changes the rows");
        assert_eq!(after, footer_shapes(&st, &job, &memory).await);
    }

    /// An input whose terms are unknown counts its own tokens for them,
    /// while the others keep their terms: one such input does not turn the
    /// merge's terms into every input's tokens.
    #[test]
    fn an_input_of_unknown_terms_counts_its_own_tokens_for_them() {
        let shape = |fts_terms| InputShape {
            bytes: 0,
            live_docs: 0,
            widths: InputWidths {
                fts_terms,
                fts_tokens: Some(SHAPE_TOKENS),
                ..InputWidths::default()
            },
        };
        let combined = combined_widths(&[shape(Some(SHAPE_TERMS)), shape(None)]);
        assert_eq!(combined.fts_terms, Some(SHAPE_TERMS + SHAPE_TOKENS));
        assert_eq!(combined.fts_tokens, Some(2 * SHAPE_TOKENS));
    }

    /// Distinct terms of an input in the combined-widths test.
    const SHAPE_TERMS: u64 = 40;
    /// Tokens of an input in the combined-widths test.
    const SHAPE_TOKENS: u64 = 1_000;

    /// Settings for sizing `jobs` jobs on their own.
    fn sizing_settings(jobs: usize) -> MergeSettings {
        MergeSettings {
            stale_seal_timeout: Duration::ZERO,
            merge_threads: vec![1; jobs],
        }
    }

    /// The widest decoded row `shapes` tell.
    fn widest_row(shapes: &[InputShape]) -> u64 {
        combined_widths(shapes).decoded_row.expect("a decoded row")
    }

    /// A dictionary column stores a small index a row but decodes to its
    /// whole value, so its width is read from the footer: the manifest's
    /// stored bytes alone would size the merge's rows many times too small.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_dictionary_column_is_sized_from_its_footer_not_its_stored_bytes() {
        let dir = TempDir::new().expect("tempdir");
        let (st, job) = dictionary_table(&dir, &ConnectionMemoryBudget::measured());
        let memory = st.merge_memory(None);

        let stored = widest_row(&input_shapes(&job, &entries_of(&st, &job), &memory, |_| {
            None
        }));
        assert!(
            stored < DICT_VALUE_BYTES as u64,
            "guard: the stored bytes size a row at {stored}, under one value"
        );
        let footer = widest_row(&footer_shapes(&st, &job, &memory).await);
        assert!(
            footer >= DICT_VALUE_BYTES as u64,
            "a row decodes to a whole value, sized at {footer}"
        );
    }

    /// A job that reaches the head after one that waited for room is sized
    /// from its footers too, not from the manifest's smaller guess.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_job_after_one_that_waits_is_sized_from_its_footers() {
        let dir = TempDir::new().expect("tempdir");
        let (st, job) = dictionary_table(&dir, &ConnectionMemoryBudget::measured());
        let memory = st.merge_memory(None);
        let charge = |shapes: &[InputShape], kept| cut_charge(&memory, &job, shapes, kept);
        let guessed = input_shapes(&job, &entries_of(&st, &job), &memory, |_| None);
        let read = footer_shapes(&st, &job, &memory).await;
        let (guess_all, read_fewest) = (
            charge(&guessed, guessed.len()),
            charge(&read, MIN_MERGE_INPUTS),
        );
        assert!(
            guess_all < read_fewest,
            "guard: the manifest fits the whole job where its footers fit none"
        );
        drop(st);
        let (st, budget, _others) = reopen_with_room(&dir, (guess_all + read_fewest) / 2);
        let room = admission_room(&budget).expect("bounded");
        assert!(
            guess_all <= room && room < read_fewest,
            "guard: room between the two"
        );

        let charges = MergeCharges::new(st.merge_memory(None));
        let mut sizing = BudgetSizing::default();
        let mut queued = VecDeque::from([(0, job.clone()), (1, job)]);
        let mut settings = sizing_settings(queued.len());
        let first = admit_by_checks(&st, &mut queued, &charges, &mut sizing, &mut settings).await;
        assert!(first.is_none(), "guard: the first job waits");
        queued.pop_front();
        let second = admit_by_checks(&st, &mut queued, &charges, &mut sizing, &mut settings).await;
        assert!(second.is_none(), "the next job's footers do not fit either");
        let front = sizing.front.take().expect("the next job was looked up");
        let shapes = front.shapes.expect("the next job was read");
        assert_eq!(front.plan_index, 1);
        assert!(widest_row(&shapes) >= DICT_VALUE_BYTES as u64);
    }

    /// A job that would not fit even with every row at the table's null row
    /// waits without its footers being read, unless it is forced, which
    /// starts it on its fewest inputs.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_job_too_big_at_its_null_row_waits_unread_unless_forced() {
        let dir = TempDir::new().expect("tempdir");
        let (st, job) = dictionary_table(&dir, &ConnectionMemoryBudget::measured());
        let memory = st.merge_memory(None);
        let least = least_input_shapes(&job, &entries_of(&st, &job), &memory);
        let least_fewest = cut_charge(&memory, &job, &least, MIN_MERGE_INPUTS);
        drop(st);
        let (st, budget, _others) = reopen_with_room(&dir, least_fewest / 2);
        let room = admission_room(&budget).expect("bounded");
        assert!(room < least_fewest, "guard: no room even at the null row");

        let charges = MergeCharges::new(st.merge_memory(None));
        let mut sizing = BudgetSizing::default();
        let mut queued = VecDeque::from([(0, job.clone())]);
        let mut settings = sizing_settings(queued.len());
        let waits = st
            .fit_front_to_budget(&mut queued, &charges, &mut sizing, &mut settings, false)
            .await;
        assert!(waits.is_none(), "the job waits");
        assert!(front_shapes(&sizing).is_none(), "it was not sized");
        assert!(
            sizing.reads.rows.is_empty() && sizing.reads.reading.is_empty(),
            "its footers were not read"
        );

        let forced = st
            .fit_front_to_budget(&mut queued, &charges, &mut sizing, &mut settings, true)
            .await
            .expect("a forced job starts");
        assert!(forced.decoded_row.expect("a decoded row") >= DICT_VALUE_BYTES as u64);
        let (_, started) = queued.front().expect("still queued");
        assert_eq!(started.inputs.len(), MIN_MERGE_INPUTS, "cut to its fewest");
        assert!(
            job.inputs.len() >= 2 * MIN_MERGE_INPUTS,
            "guard: enough inputs left out to merge"
        );
        let (follow_on, rest) = queued.get(1).expect("the rest is queued next");
        assert_eq!(*follow_on, 1, "under a plan index of its own");
        let parts: Vec<Uuid> = started.inputs.iter().chain(&rest.inputs).copied().collect();
        assert_eq!(parts, job.inputs, "the two together merge every input once");
        assert_eq!(started.live_docs + rest.live_docs, job.live_docs);
    }

    /// A forced job is cut to the room left once its footers are read, not
    /// the room there was before: while storage held the reads, a merge of
    /// another table on the connection took all but its fewest inputs' room.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_job_is_cut_to_the_room_left_after_its_footers_are_read() {
        let dir = TempDir::new().expect("tempdir");
        let (st, job) = dictionary_table(&dir, &ConnectionMemoryBudget::measured());
        let memory = st.merge_memory(None);
        let opens = Arc::new(Semaphore::new(MAX_CONCURRENT_INPUT_OPENS));
        let (shapes, _) =
            size_by_checks(&st, &job, &memory, &opens, &mut FooterReads::default()).await;
        let all = cut_charge(&memory, &job, &shapes, job.inputs.len());
        let fewest = cut_charge(&memory, &job, &shapes, MIN_MERGE_INPUTS);
        assert!(
            fewest < all,
            "guard: the fewest inputs charge less than all"
        );
        drop(st);

        let slow = SlowStorage::wrap(local_storage(&dir), Duration::ZERO);
        let storage: Arc<dyn StorageProvider> = Arc::<SlowStorage>::clone(&slow);
        // Other merges hold the merges' share but room for every input.
        let budget = ConnectionMemoryBudget::with_limit(BUDGET_BYTES);
        let share = budget.merge_share().expect("bounded") as u64;
        let _others = budget.charge((share - all) as usize);
        let mut opts = dictionary_options().with_storage(storage);
        opts.connection_memory_budget = Arc::clone(&budget);
        let st = Supertable::create(opts).expect("reopen bounded");
        let before = admission_room(&budget).expect("bounded");
        assert!(before >= all, "guard: every input fits before the reads");

        let charges = MergeCharges::new(st.merge_memory(None));
        let mut sizing = BudgetSizing::default();
        let mut queued = VecDeque::from([(0, job.clone())]);
        let mut settings = sizing_settings(queued.len());
        let started = slow.reads();
        slow.hold_reads();
        let other_table = async {
            let reading = async {
                while slow.reads() == started {
                    time::sleep(CHECK_INTERVAL).await;
                }
            };
            time::timeout(FORCED_STUCK, reading)
                .await
                .expect("the forced job reads its footers");
            let theirs = MergeChargeGroup::new(&budget, (before - fewest) as usize);
            slow.release_reads();
            theirs
        };
        let (forced, _theirs) = tokio::join!(
            st.fit_front_to_budget(&mut queued, &charges, &mut sizing, &mut settings, true),
            other_table
        );
        forced.expect("a forced job starts");
        let left = admission_room(&budget).expect("bounded");
        assert!(left < all, "guard: the other merge took room");
        let (_, cut) = queued.front().expect("still queued");
        assert!(cut.inputs.len() < job.inputs.len(), "cut to the room left");
        assert!(cut_charge(&charges.memory, &job, &shapes, cut.inputs.len()) <= left);
    }

    /// Sizing a job whose inputs the disk cache does not hold reads their
    /// footers alone: no whole input is fetched or cached, and each is sized
    /// as its whole copy sizes it.
    #[tokio::test(flavor = "multi_thread")]
    async fn sizing_a_job_reads_only_the_footers_of_inputs_the_disk_cache_does_not_hold() {
        let dir = TempDir::new().expect("tempdir");
        let (st, job) = dictionary_table(&dir, &ConnectionMemoryBudget::measured());
        drop(st);
        let remote = FaultStorage::wrap(local_storage(&dir));
        let storage: Arc<dyn StorageProvider> = Arc::<FaultStorage>::clone(&remote);
        let cache = DiskCacheStore::new_unpinned(
            Arc::clone(&storage),
            DiskCacheConfig {
                cache_root: dir.path().join("cold-cache"),
                eviction: Box::new(LruPolicy::new()),
                ..Default::default()
            },
        )
        .expect("disk cache");
        let st = Supertable::create(
            dictionary_options()
                .with_storage(Arc::clone(&storage))
                .with_disk_cache(Arc::clone(&cache)),
        )
        .expect("reopen");
        let memory = st.merge_memory(None);

        remote.fail(FaultOp::Get, "", usize::MAX);
        let cold = footer_shapes(&st, &job, &memory).await;
        assert_eq!(remote.fired(), 0, "no whole input was fetched");
        let manifest = st.inner().manifest.load_full();
        let entries = job_entries(&manifest, &job);
        assert!(
            entries
                .iter()
                .all(|e| cache.resident_reader(&e.uri).is_none()),
            "no input was cached"
        );
        assert!(
            widest_row(&cold) >= DICT_VALUE_BYTES as u64,
            "a footer alone is read"
        );

        remote.clear();
        let store = &manifest.options.store;
        for entry in entries {
            open_whole_superfile(store, Some(&cache), Some(&storage), &entry)
                .await
                .expect("warm the input");
        }
        let warm = footer_shapes(&st, &job, &memory).await;
        assert_eq!(
            cold, warm,
            "a footer alone sizes an input as its whole copy does"
        );
    }

    /// A full-text table of short titles, more rows than a row group.
    #[tokio::test(flavor = "multi_thread")]
    async fn the_estimate_meets_the_charge_of_a_full_text_merge() {
        let batches = (0..GATE_COMMITS)
            .map(|c| {
                let titles: Vec<String> = (0..GATE_FTS_ROWS)
                    .map(|r| gate_title(c * GATE_FTS_ROWS + r))
                    .collect();
                let titles: Vec<&str> = titles.iter().map(String::as_str).collect();
                build_title_batch(&titles)
            })
            .collect();
        assert_estimate_meets_the_charge("fts", default_supertable_options, batches).await;
    }

    /// The long-text table at more than a million rows, where the per-row
    /// terms of the estimate outweigh its fixed tables. Too slow for every
    /// run, so run it by name.
    #[tokio::test(flavor = "multi_thread")]
    #[ignore = "a million-row merge; run by name"]
    async fn the_estimate_meets_the_charge_of_a_million_row_full_text_merge() {
        let batches = (0..GATE_COMMITS)
            .map(|c| {
                let texts: Vec<String> = (0..GATE_SCALE_ROWS)
                    .map(|r| gate_long_text(c * GATE_SCALE_ROWS + r))
                    .collect();
                let texts: Vec<&str> = texts.iter().map(String::as_str).collect();
                build_title_batch(&texts)
            })
            .collect();
        assert_estimate_meets_the_charge("fts-scale", default_supertable_options, batches).await;
    }

    /// A full-text table of long texts, more distinct words to a row than
    /// the order has slots, and more rows than a row group.
    #[tokio::test(flavor = "multi_thread")]
    async fn the_estimate_meets_the_charge_of_a_long_text_merge() {
        let batches = (0..GATE_COMMITS)
            .map(|c| {
                let texts: Vec<String> = (0..GATE_LONG_ROWS)
                    .map(|r| gate_long_text(c * GATE_LONG_ROWS + r))
                    .collect();
                let texts: Vec<&str> = texts.iter().map(String::as_str).collect();
                build_title_batch(&texts)
            })
            .collect();
        assert_estimate_meets_the_charge("fts-long", default_supertable_options, batches).await;
    }

    /// The full-text table of short titles with every other row deleted:
    /// the merge maps the deleted rows too.
    #[tokio::test(flavor = "multi_thread")]
    async fn the_estimate_meets_the_charge_of_a_full_text_merge_half_deleted() {
        let batches = (0..GATE_COMMITS)
            .map(|c| {
                let titles: Vec<String> = (0..GATE_FTS_ROWS)
                    .map(|r| gate_title(c * GATE_FTS_ROWS + r))
                    .collect();
                let titles: Vec<&str> = titles.iter().map(String::as_str).collect();
                build_title_batch(&titles)
            })
            .collect();
        assert_estimate_meets_the_charge_deleting(
            "fts-deleted",
            default_supertable_options,
            batches,
            Some(GATE_DELETED_EVERY),
        )
        .await;
    }

    /// A full-text table whose every word is its own: as many terms as
    /// postings, which the merge writes postings for one term at a time.
    #[tokio::test(flavor = "multi_thread")]
    async fn the_estimate_meets_the_charge_of_a_merge_of_unique_words() {
        let batches = (0..GATE_COMMITS)
            .map(|c| {
                let texts: Vec<String> = (0..GATE_LONG_ROWS)
                    .map(|r| gate_unique_text(c * GATE_LONG_ROWS + r))
                    .collect();
                let texts: Vec<&str> = texts.iter().map(String::as_str).collect();
                build_title_batch(&texts)
            })
            .collect();
        assert_estimate_meets_the_charge("fts-unique", default_supertable_options, batches).await;
    }

    /// A table of wide embeddings, few rows.
    #[tokio::test(flavor = "multi_thread")]
    async fn the_estimate_meets_the_charge_of_a_vector_merge() {
        let item = Arc::new(Field::new("item", DataType::Float32, true));
        let schema = Arc::new(Schema::new(vec![
            Field::new("title", DataType::LargeUtf8, false),
            Field::new(
                "emb",
                DataType::FixedSizeList(Arc::clone(&item), GATE_VECTOR_DIM as i32),
                false,
            ),
        ]));
        let batches = (0..GATE_COMMITS)
            .map(|c| {
                let titles: Vec<String> = (0..GATE_VECTOR_ROWS)
                    .map(|r| gate_title(c * GATE_VECTOR_ROWS + r))
                    .collect();
                let flat =
                    distinct_unit_vectors(GATE_VECTOR_ROWS, GATE_VECTOR_DIM, GATE_SEED + c as u64);
                let emb = FixedSizeListArray::try_new(
                    Arc::clone(&item),
                    GATE_VECTOR_DIM as i32,
                    Arc::new(Float32Array::from(flat)),
                    None,
                )
                .expect("embeddings");
                RecordBatch::try_new(
                    Arc::clone(&schema),
                    vec![Arc::new(LargeStringArray::from(titles)), Arc::new(emb)],
                )
                .expect("batch")
            })
            .collect();
        let make = || {
            let vector = VectorConfig {
                dim: GATE_VECTOR_DIM,
                ..default_vector_config("emb", GATE_SEED)
            };
            one_writer(
                SupertableOptions::new(
                    Arc::clone(&schema),
                    vec![FtsConfig::new("title")],
                    vec![vector],
                )
                .expect("options"),
            )
        };
        assert_estimate_meets_the_charge("vector", make, batches).await;
    }
}
