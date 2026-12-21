// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! Bringing every superfile to the format this engine writes.
//!
//! An upgrade job is a **one-input** compaction job: the same seal, merge
//! and manifest swap a merge already performs, with a single superfile
//! going in and its rewritten replacement coming out. Reusing that path is
//! what makes a migration atomic per superfile and safe across processes
//! for free — the tombstone-sidecar seal is what serializes writers, and
//! it does not care how many inputs a job has.
//!
//! Compaction's own planner cannot be reused, and should not be changed to
//! allow it: it excludes superfiles already at target size, and requires
//! two inputs because merging one is a no-op *for compaction*. Both rules
//! stay true there. For a migration the rewrite is the entire point, and
//! the files it must reach are exactly the large, already-compacted ones
//! compaction skips — so the selection rule is different, and lives here.

use std::{collections::HashSet, sync::Arc, time::Duration};

use futures::future::join_all;
use parquet::file::metadata::ParquetMetaData;
use tracing::warn;
use uuid::Uuid;

mod build;

#[cfg(any(test, feature = "test-helpers"))]
use crate::supertable::writer::{
    CommitListMetadata, build_subsection_offsets, persist_commit_async,
};
use crate::{
    config::{self, OptimizeOptions},
    runtime_bridge::bridge_on_runtime,
    superfile::{
        format::footer::{BlobRegion, has_duplicated_region_key, resolved_regions},
        fts::reader::{FtsStaleness, StaleColumn},
        reader::SuperfileReader,
    },
    supertable::{
        Supertable,
        error::{CompactionError, OptimizeError},
        manifest::SubsectionOffsets,
        optimize::compact::{CompactionJob, JobOutcome, SuperfileMerge, max_merge_input_bytes},
        query::dispatch::open_reader,
        reader_cache::ReadIntent,
        writer::pending_drain_sources,
        schema::FieldId,
    },
};

/// Rewrites between term-index refreshes.
///
/// Every rewrite adds a superfile, and with it a delta layer the index
/// lookups must also search. Refreshing every few rewrites folds those
/// deltas; refreshing after each would repeat the work for little gain.
const REWRITES_PER_TERM_INDEX_REFRESH: usize = 16;

/// Superfiles opened at once while deciding which are stale.
///
/// Each open reads a file's footer and index headers, not its body, so the
/// bound is on requests in flight rather than on memory: enough to hide
/// object-storage latency without a burst of opens per table.
const SUPERFILES_ASSESSED_AT_ONCE: usize = 8;

/// Why a handle that loads manifest parts on demand does not assess or
/// upgrade: both plan from every superfile the table lists, which it does not
/// hold.
pub(super) const UPGRADE_NEEDS_EVERY_PART: &str = "the format upgrade assesses every superfile \
     the table lists, and this handle loads manifest parts on demand; optimize from a connection \
     that loads the whole manifest (the default), or turn the upgrade step off \
     (`OptimizeSteps::upgrade_format`)";

/// One superfile that is behind, with what a job needs to rewrite it.
#[derive(Debug, Clone)]
pub(crate) struct StaleSuperfile {
    pub(crate) superfile_id: Uuid,
    /// Carried onto the job so the rewritten file lands in the partition
    /// its rows already belong to.
    pub(crate) partition_key: Vec<u8>,
    /// Live bytes, for the job's size estimate.
    pub(crate) live_bytes: u64,
    pub(crate) fts: FtsStaleness,
    /// The footer stores a blob region key more than once. The copy this
    /// engine reads is sound, and a rewrite lays the footer out afresh
    /// from it, so it repairs this whatever the FTS index's state.
    pub(crate) has_duplicated_region_keys: bool,
    /// The file has rows but no packed `_id` sidecar: none at all, or the
    /// raw `i128` layout, which readers never serve hits from.
    pub(crate) id_sidecar_unpacked: bool,
    /// The table keeps the flag index and this file holds none: written
    /// before the table had a boolean column, or by an engine without the
    /// index. Its flags are read from its rows until a rewrite derives
    /// the index from them.
    pub(crate) lacks_flag_index: bool,
}

/// Where a superfile's footer says its blobs sit, judged against the file
/// and its manifest entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum FooterState {
    /// Each region key stored once, inside the file, agreeing with the
    /// manifest.
    Sound,
    /// A region key stored more than once, while the copy this engine
    /// reads is inside the file and agrees with the manifest: a stale
    /// duplicate a rewrite removes.
    DuplicatedKeys,
    /// The regions this engine reads run past the file or disagree with
    /// the manifest. Nothing says which side is right, so a rewrite could
    /// carry the wrong bytes and erase the evidence; the file is reported
    /// and never rewritten.
    Inconsistent,
}

/// What one scan found: the superfiles an upgrade can repair, the ones it
/// must leave for a person, and how many the snapshot held.
pub(crate) struct Assessment {
    pub(crate) stale: Vec<StaleSuperfile>,
    pub(crate) inconsistent_footers: Vec<Uuid>,
    pub(crate) superfiles: usize,
}

impl StaleSuperfile {
    /// Assess one superfile against what this engine writes today.
    ///
    /// A superfile with no FTS index has no FTS axis to be behind on.
    pub(crate) fn assess(
        superfile_id: Uuid,
        partition_key: Vec<u8>,
        live_bytes: u64,
        n_docs: u64,
        reader: &SuperfileReader,
        has_duplicated_region_keys: bool,
        lacks_flag_index: bool,
    ) -> Self {
        let fts = reader.fts().map(|f| f.staleness()).unwrap_or_default();
        Self {
            superfile_id,
            partition_key,
            live_bytes,
            fts,
            has_duplicated_region_keys,
            // A supertable's `_id` is always Decimal128, so only a file with
            // no rows has no sidecar once a rewrite has run.
            id_sidecar_unpacked: n_docs > 0 && !reader.id_sidecar_is_packed(),
            lacks_flag_index,
        }
    }

    /// Whether a rewrite would change anything: the FTS container or the
    /// `_id` sidecar is behind, the footer stores a stale duplicate, or the
    /// flag index is missing.
    pub(crate) fn needs_rewrite(&self) -> bool {
        self.fts.needs_rewrite()
            || self.has_duplicated_region_keys
            || self.id_sidecar_unpacked
            || self.lacks_flag_index
    }

    /// Whether this file is behind on anything an upgrade repairs.
    pub(crate) fn is_current(&self) -> bool {
        self.fts.is_current()
            && !self.has_duplicated_region_keys
            && !self.id_sidecar_unpacked
            && !self.lacks_flag_index
    }

    /// Columns a rewrite cannot repair, because their text was never
    /// stored and so their terms cannot be regenerated.
    ///
    /// A migration reports these rather than carrying them silently: the
    /// file comes out with a current container and terms that are still
    /// the old chain's, and the only remaining repair is re-ingesting the
    /// column from its source, which is outside this engine.
    pub(crate) fn unrepairable_columns(&self) -> impl Iterator<Item = &StaleColumn> {
        self.fts.unrepairable_columns()
    }
}

/// Judge `reader`'s footer regions against the file and the manifest.
///
/// Judged on the copy of each key this engine reads, the last one, since
/// that is what queries are served from; a stale earlier copy only misleads
/// a reader that keeps the first.
fn footer_state(reader: &SuperfileReader, offsets: Option<&SubsectionOffsets>) -> FooterState {
    footer_state_in(
        &reader.parquet_metadata(),
        reader.byte_source().size(),
        offsets,
    )
}

/// [`footer_state`] of the footer `metadata` in a file of `file_len` bytes.
fn footer_state_in(
    metadata: &ParquetMetaData,
    file_len: u64,
    offsets: Option<&SubsectionOffsets>,
) -> FooterState {
    let Some(resolved) = resolved_regions(metadata) else {
        return FooterState::Inconsistent;
    };
    // An older manifest may record no region; only a recorded one can
    // disagree.
    let agrees = |manifest: Option<BlobRegion>, footer: Option<BlobRegion>| {
        manifest.is_none_or(|m| Some(m) == footer)
    };
    let in_file = resolved.fit_within(file_len);
    let matches_manifest =
        offsets.is_none_or(|o| agrees(o.fts, resolved.fts) && agrees(o.vec, resolved.vec));
    match (
        in_file && matches_manifest,
        has_duplicated_region_key(metadata),
    ) {
        (false, _) => FooterState::Inconsistent,
        (true, true) => FooterState::DuplicatedKeys,
        (true, false) => FooterState::Sound,
    }
}

/// What `optimize` would upgrade, without upgrading it.
///
/// Counted from the same scan the upgrade plans from, so each number is the
/// one that pass acts on, except that the pass leaves the superfiles of an
/// unfinished vector drain for a later one.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct OptimizeStatus {
    /// Superfiles in the table, current or not.
    pub superfiles: usize,
    /// Superfiles behind what this engine writes that the next optimize
    /// rewrites under the options given.
    pub needing_upgrade: usize,
    /// Live bytes in those superfiles, which the upgrade reads and writes
    /// again.
    pub bytes_to_upgrade: u64,
    /// Superfiles holding terms an older analyzer produced, left as they
    /// are because re-analysis is off.
    ///
    /// Counts only files with a stale column whose text is stored; an
    /// index-only column is named in [`Self::unrepairable_columns`].
    pub awaiting_reanalysis: usize,
    /// Columns no upgrade can bring to the current analyzer, because their
    /// text was never stored. Re-ingesting them from their source is the
    /// only repair.
    pub unrepairable_columns: Vec<String>,
    /// Superfiles whose footer places a blob where the file or its manifest
    /// entry contradicts. Nothing says which side is right, so optimize
    /// never rewrites them; they need a person.
    pub inconsistent_footers: Vec<Uuid>,
}

impl OptimizeStatus {
    /// Whether every superfile is in the current format, with its terms
    /// from the current analyzer wherever an upgrade can re-analyze them. A
    /// current table can still hold [`Self::unrepairable_columns`] and
    /// [`Self::inconsistent_footers`].
    pub fn is_current(&self) -> bool {
        self.needing_upgrade == 0 && self.awaiting_reanalysis == 0
    }
}

/// One rewrite job per stale superfile.
///
/// Deliberately not batched. A merge of several stale superfiles would
/// rewrite fewer files, but it also changes which rows share a file — so a
/// migration would reshape the table as a side effect, and a failure
/// halfway would leave a partly-reshaped one. One in, one out keeps a
/// migration a migration: every job is independently committable,
/// independently retryable, and leaves the table's layout exactly as it
/// found it.
///
/// Ordering is by id so a plan is stable across runs, which is what lets
/// an interrupted migration resume by simply re-planning: the superfiles
/// already rewritten are no longer stale and drop out.
///
/// Without `reanalyze` this selects on [`StaleSuperfile::needs_rewrite`]
/// rather than on staleness in general, and the difference is what makes
/// the upgrade terminate. A rewrite carries postings across, so it leaves a
/// file's analysis revision where it was; planning one for a file that is
/// only analysis-stale would emit the same job on every pass.
pub(crate) fn plan_jobs(stale: &[StaleSuperfile], reanalyze: bool) -> Vec<(CompactionJob, Repair)> {
    let mut stale: Vec<&StaleSuperfile> = stale
        .iter()
        .filter(|s| s.needs_rewrite() || (reanalyze && s.fts.needs_reanalysis()))
        .collect();
    stale.sort_by_key(|s| s.superfile_id);
    stale
        .into_iter()
        .map(|s| {
            // The cheapest repair that makes this file current: copying
            // postings cannot clear a stale revision.
            let repair = match reanalyze && s.fts.needs_reanalysis() {
                true => Repair::Terms,
                false => Repair::Layout,
            };
            let job = CompactionJob {
                partition_key: s.partition_key.clone(),
                inputs: vec![s.superfile_id],
                estimated_output_bytes: s.live_bytes,
                // A repair runs one job at a time through its own runner
                // and is never admitted against the host like a planned
                // merge, so the plan's footprint is not read here.
                input_bytes: 0,
                live_docs: 0,
                // A repair is not a planned compaction run, so there are no
                // per-run settings to honour.
                merge_input_mb: None,
            };
            (job, repair)
        })
        .collect()
}

/// The distinct columns no repair can fix, in first-seen order.
///
/// The upgrade's warning and the status both name these columns from here,
/// so the two agree.
fn unrepairable_column_names(stale: &[StaleSuperfile]) -> Vec<String> {
    let mut names: Vec<String> = Vec::new();
    for file in stale {
        for column in file.unrepairable_columns() {
            if !names.contains(&column.name) {
                names.push(column.name.clone());
            }
        }
    }
    names
}

/// What [`Supertable::run_repairs`] did.
#[derive(Debug, Default)]
pub(crate) struct RepairsRun {
    /// Superfiles rewritten and committed.
    pub(crate) rewritten: usize,
    /// Superfiles skipped because another run held them.
    pub(crate) held_by_another_run: usize,
    /// The first rewrite that failed for any other reason, by superfile.
    pub(crate) first_failure: Option<(Uuid, CompactionError)>,
}

/// The repair one superfile gets, resolved against what that file is
/// behind on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Repair {
    /// Copy the postings into the current layout.
    Layout,
    /// Re-analyze the stored text, which brings the layout current too.
    Terms,
}

impl Supertable {
    /// Every superfile in the current snapshot that is behind what this
    /// engine writes, assessed from each one's footer and index headers.
    ///
    /// The manifest records no format version, so staleness is read from
    /// the files themselves, which keeps the manifest free of a field
    /// needing its own backward-compatible decode path forever. An open reads
    /// the footer and index headers the manifest entry inlines, so it costs
    /// no request for most files and a few ranged reads for the rest; it
    /// never reads a body.
    ///
    /// Returns what it found against one snapshot, so a caller reports
    /// every count against the same point in time. Refused on a handle that
    /// loads manifest parts on demand, whose snapshot lists only some of the
    /// table: it would report too few stale superfiles and repair too few.
    pub(crate) async fn stale_superfiles(&self) -> Result<Assessment, CompactionError> {
        if self.inner().options.loads_parts_on_demand() {
            return Err(CompactionError::Unsupported(
                UPGRADE_NEEDS_EVERY_PART.to_string(),
            ));
        }
        let manifest = self.inner().manifest.load_full();
        let store = manifest.options.store.clone();
        let disk_cache = manifest.options.disk_cache.clone();
        let Some(storage) = manifest.options.storage.clone() else {
            return Err(CompactionError::NoStorage);
        };

        let entries = manifest.get_all_superfiles();
        let keeps_flags = manifest.keeps_flag_index();
        let mut stale = Vec::new();
        let mut inconsistent_footers = Vec::new();
        for batch in entries.chunks(SUPERFILES_ASSESSED_AT_ONCE) {
            let opens = batch.iter().map(|entry| {
                let entry = entry.clone();
                let (store, disk_cache, storage) =
                    (store.clone(), disk_cache.clone(), Arc::clone(&storage));
                async move {
                    let reader = open_reader(
                        &store,
                        disk_cache.as_ref(),
                        Some(&storage),
                        &entry,
                        ReadIntent::Stream,
                    )
                    .await;
                    (entry, reader)
                }
            });
            for (entry, reader) in join_all(opens).await {
                let reader = reader.map_err(CompactionError::from)?;
                let offsets = entry.subsection_offsets.as_ref();
                let has_duplicated_region_keys = match footer_state(&reader, offsets) {
                    FooterState::Sound => false,
                    FooterState::DuplicatedKeys => true,
                    // Kept out of the stale list, so no plan or count can
                    // reach it.
                    FooterState::Inconsistent => {
                        inconsistent_footers.push(entry.superfile_id);
                        continue;
                    }
                };
                let assessed = StaleSuperfile::assess(
                    entry.superfile_id,
                    entry.partition_key.clone(),
                    offsets.map_or(0, |o| o.total_size),
                    entry.n_docs,
                    &reader,
                    has_duplicated_region_keys,
                    keeps_flags && !entry.fts_summary.contains_key(&FieldId::FLAGS),
                );
                if !assessed.is_current() {
                    stale.push(assessed);
                }
            }
        }
        inconsistent_footers.sort_unstable();
        Ok(Assessment {
            stale,
            inconsistent_footers,
            superfiles: entries.len(),
        })
    }
}

impl Supertable {
    /// What the next [`Supertable::optimize`] under `opts` would upgrade,
    /// without upgrading anything.
    ///
    /// Reads the footer and index headers the manifest keeps for each
    /// superfile, fetching them only where it keeps none; writes nothing and
    /// takes no writer slot, so it is safe beside a running optimize. With
    /// the upgrade step off in `opts`, nothing is upgraded and the status
    /// says so.
    ///
    /// # Errors
    ///
    /// [`OptimizeError::NoStorage`] without a durable backend, or the
    /// failure to read a superfile.
    pub fn optimize_status(&self, opts: &OptimizeOptions) -> Result<OptimizeStatus, OptimizeError> {
        bridge_on_runtime(
            self.optimize_status_async(opts),
            &self.inner().query_runtime(),
        )
    }

    async fn optimize_status_async(
        &self,
        opts: &OptimizeOptions,
    ) -> Result<OptimizeStatus, OptimizeError> {
        if !opts.steps.upgrade_format {
            let manifest = self.inner().manifest.load_full();
            if manifest.options.storage.is_none() {
                return Err(OptimizeError::NoStorage);
            }
            return Ok(OptimizeStatus {
                superfiles: manifest.get_all_superfiles().len(),
                ..Default::default()
            });
        }
        let reanalyze = opts.reanalyze;
        let Assessment {
            stale,
            inconsistent_footers,
            superfiles,
        } = self.stale_superfiles().await?;
        let mut status = OptimizeStatus {
            superfiles,
            inconsistent_footers,
            unrepairable_columns: unrepairable_column_names(&stale),
            ..Default::default()
        };
        // The planner's own selection, so a count here is what the pass does.
        for (job, _) in plan_jobs(&stale, reanalyze) {
            status.needing_upgrade += 1;
            status.bytes_to_upgrade += job.estimated_output_bytes;
        }
        if !reanalyze {
            status.awaiting_reanalysis = stale.iter().filter(|s| s.fts.needs_reanalysis()).count();
        }
        Ok(status)
    }

    /// Rewrite every superfile behind what this engine writes, one at a
    /// time and whatever its size.
    ///
    /// Rows, their order and their `_id`s are identical across a rewrite,
    /// deleted rows included. A superfile at or above the current format is
    /// left alone, since a newer release may write one this one does not.
    /// Returns how many superfiles it rewrote.
    pub(crate) fn upgrade_format(&self, opts: &OptimizeOptions) -> Result<usize, OptimizeError> {
        bridge_on_runtime(
            self.upgrade_format_async(opts),
            &self.inner().query_runtime(),
        )
    }

    async fn upgrade_format_async(&self, opts: &OptimizeOptions) -> Result<usize, OptimizeError> {
        if self.inner().manifest.load_full().options.storage.is_none() {
            return Ok(0);
        }
        // Compaction's slot: both rewrite superfiles and swap the manifest,
        // and two planners over the same files would lose each other's
        // commits to the retry loop.
        let _slot = self
            .try_hold_compaction_slot()
            .ok_or(CompactionError::AlreadyCompacting)?;
        let Assessment {
            mut stale,
            inconsistent_footers,
            ..
        } = self.stale_superfiles().await?;
        if !inconsistent_footers.is_empty() {
            warn!(
                "[supertable optimize] {} superfile(s) have a footer that places a blob \
                 where the file or its manifest entry contradicts; left untouched: {:?}",
                inconsistent_footers.len(),
                inconsistent_footers,
            );
        }
        let unrepairable = unrepairable_column_names(&stale);
        if !unrepairable.is_empty() {
            warn!(
                "[supertable optimize] column(s) hold terms from an older analyzer and \
                 are index-only, so no upgrade can repair them: {}",
                unrepairable.join(", "),
            );
        }
        let held_by_drain = self.superfiles_held_by_drain().await;
        stale.retain(|s| !held_by_drain.contains(&s.superfile_id));
        let jobs = plan_jobs(&stale, opts.reanalyze);
        if jobs.is_empty() {
            return Ok(0);
        }
        let stale_seal_timeout = Duration::from_millis(opts.compaction.stale_seal_timeout_ms);
        let ran = self.run_repairs(jobs, stale_seal_timeout).await;
        if let Some((superfile_id, e)) = ran.first_failure {
            return Err(naming_superfile(superfile_id, OptimizeError::from(e)));
        }
        if ran.held_by_another_run > 0 {
            warn!(
                "[supertable optimize] {} superfile(s) to upgrade are sealed by another \
                 run; a later optimize takes them",
                ran.held_by_another_run,
            );
        }
        Ok(ran.rewritten)
    }

    /// The superfiles a drain in progress reads, which no rewrite may take:
    /// the drain looks each one up by id when it resumes, and a rewrite
    /// changes the id. When the drain cannot be read, every undrained
    /// superfile, since any of them may be one.
    async fn superfiles_held_by_drain(&self) -> HashSet<Uuid> {
        let Some(hidden) = self.inner().vector_index_table.as_ref() else {
            return HashSet::new();
        };
        match pending_drain_sources(hidden.inner()).await {
            Ok(pending) => pending,
            Err(e) => {
                warn!(
                    "[supertable optimize] the drain in progress could not be read ({e}); \
                     upgrading only drained superfiles this pass"
                );
                let drained = hidden.inner().manifest.load_full().get_drained_ranges();
                self.inner()
                    .manifest
                    .load_full()
                    .get_all_superfiles()
                    .iter()
                    .filter(|entry| !drained.contains(entry.birth_version))
                    .map(|entry| entry.superfile_id)
                    .collect()
            }
        }
    }

    /// Record every superfile's open hints afresh from its bytes in storage,
    /// so a test that edits committed superfiles in place leaves a manifest
    /// that describes them, as the engine that wrote them would have.
    #[cfg(any(test, feature = "test-helpers"))]
    pub fn restamp_open_hints(&self) -> Result<(), OptimizeError> {
        bridge_on_runtime(
            self.restamp_open_hints_async(),
            &self.inner().query_runtime(),
        )
    }

    #[cfg(any(test, feature = "test-helpers"))]
    async fn restamp_open_hints_async(&self) -> Result<(), OptimizeError> {
        let manifest = self.inner().manifest.load_full();
        let storage = manifest
            .options
            .storage
            .clone()
            .ok_or(OptimizeError::NoStorage)?;
        let entries = manifest
            .get_all_superfiles_loaded()
            .await
            .map_err(|e| OptimizeError::Refresh(e.to_string()))?;
        let mut restamped = Vec::with_capacity(entries.len());
        for entry in &entries {
            let (bytes, _) = storage
                .get(&entry.storage_path())
                .await
                .map_err(|e| OptimizeError::Refresh(e.to_string()))?;
            let mut entry = (**entry).clone();
            entry.subsection_offsets = build_subsection_offsets(&bytes);
            // A new entry arrives unpartitioned; the commit assigns its key.
            entry.partition_key = Vec::new();
            restamped.push(Arc::new(entry));
        }
        // A commit cannot list one superfile id on both sides, so the
        // entries leave in one commit and return in the next.
        for (add, remove) in [(Vec::new(), entries.as_slice()), (restamped, &[][..])] {
            persist_commit_async(
                self.inner(),
                Arc::clone(&storage),
                add,
                remove,
                Vec::new(),
                Vec::new(),
                CommitListMetadata::empty(),
                Vec::new(),
            )
            .await
            .map_err(|e| OptimizeError::Commit(e.to_string()))?;
            self.refresh()
                .await
                .map_err(|e| OptimizeError::Refresh(e.to_string()))?;
        }
        Ok(())
    }

    /// Run `jobs`, one superfile each, in order, and refresh the term index
    /// over what they rewrote.
    ///
    /// A superfile another run holds is counted and skipped, and one another
    /// writer already replaced is skipped silently: either way the work is
    /// still there, or gone, for the next run. Any other failure is logged
    /// with the superfile it was rewriting and the run goes on, so one file
    /// that cannot be rewritten holds back no other.
    pub(crate) async fn run_repairs(
        &self,
        jobs: Vec<(CompactionJob, Repair)>,
        stale_seal_timeout: Duration,
    ) -> RepairsRun {
        // `Layout` is compaction's build with deletions off; `Terms` is
        // this tool's own. Both carry the row set. Built once and shared,
        // because the plan picks between them per superfile.
        let layout: Arc<dyn SuperfileMerge> = Arc::new(build::RepairMerge(Repair::Layout));
        let terms: Arc<dyn SuperfileMerge> = Arc::new(build::RepairMerge(Repair::Terms));
        let mut ran = RepairsRun::default();
        for (done, (job, repair)) in jobs.into_iter().enumerate() {
            let merge = match repair {
                Repair::Layout => &layout,
                Repair::Terms => &terms,
            };
            let superfile_id = job.inputs[0];
            let outcome = match self
                .run_compaction_job_with(job, stale_seal_timeout, Arc::clone(merge))
                .await
            {
                Ok(outcome) => outcome,
                // Contention on one superfile's sidecar: another run holds
                // the seal, took ours, or is landing tombstones faster than
                // we can freeze them. The work is still there for a later
                // run, and one contended file must not end the run.
                Err(
                    CompactionError::SidecarConflict { .. }
                    | CompactionError::SidecarChangedUnderSeal { .. }
                    | CompactionError::SealRetriesExhausted { .. }
                    | CompactionError::UnpublishedUpdate { .. },
                ) => {
                    ran.held_by_another_run += 1;
                    continue;
                }
                // Another writer replaced this superfile between the plan
                // and the job. Its staleness went with it.
                Err(CompactionError::SuperfileNotFound(_)) => continue,
                Err(e) => {
                    warn!(%superfile_id, "[supertable optimize] upgrade of a superfile failed: {e}");
                    ran.first_failure.get_or_insert((superfile_id, e));
                    continue;
                }
            };
            // A job whose inputs another writer had already replaced did no
            // work; counting it would report more rewrites than the table
            // received, and this count is how a caller decides it is done.
            if outcome == JobOutcome::Committed {
                ran.rewritten += 1;
            }

            // See REWRITES_PER_TERM_INDEX_REFRESH.
            if (done + 1) % REWRITES_PER_TERM_INDEX_REFRESH == 0 {
                self.refresh_term_index_best_effort();
            }
        }
        if ran.rewritten > 0 {
            self.refresh_term_index_best_effort();
        }
        ran
    }

    /// Index the superfiles the term index does not list, logging rather
    /// than failing: queries stay correct on an index that is behind, so a
    /// failed pass must not abort a migration. Folds keep to the merge
    /// input the configured compaction keeps to.
    fn refresh_term_index_best_effort(&self) {
        let fold_max_bytes = max_merge_input_bytes(&config::global().compaction);
        if let Err(e) = self.refresh_term_index_sync(fold_max_bytes) {
            warn!("[supertable optimize] term-index refresh failed: {e}");
        }
    }
}

/// `e` with the superfile whose rewrite failed named in its message.
fn naming_superfile(superfile_id: Uuid, e: OptimizeError) -> OptimizeError {
    let name = |s: String| format!("superfile {superfile_id}: {s}");
    match e {
        OptimizeError::Build(s) => OptimizeError::Build(name(s)),
        OptimizeError::Seal(s) => OptimizeError::Seal(name(s)),
        OptimizeError::Commit(s) => OptimizeError::Commit(name(s)),
        OptimizeError::Unsupported(s) => OptimizeError::Unsupported(name(s)),
        other => other,
    }
}

#[cfg(test)]
mod tests {
    use std::{fs, slice};

    use bytes::Bytes;
    use datafusion::prelude::{col, lit};
    use tempfile::TempDir;

    use super::*;
    use crate::config::{GcSettings, OptimizeSteps};

    /// Upgrade with re-analysis on, the repair that leaves a table current.
    fn reanalyzing() -> OptimizeOptions {
        OptimizeOptions::default().with_reanalysis(true)
    }

    /// Status with re-analysis off, which counts what awaits it.
    fn status(table: &Supertable) -> OptimizeStatus {
        table
            .optimize_status(&OptimizeOptions::default())
            .expect("status")
    }
    use crate::{
        Bm25SearchOptions,
        storage::StorageProvider,
        superfile::{
            format::{footer::with_forged_footer_kv, kv},
            fts::reader::StaleColumn,
        },
        supertable::{
            Supertable,
            manifest::{SUPERFILE_DATA_DIR, SuperfileUri},
            schema::change::{FieldPatch, SchemaPatch},
            writer::{CommitListMetadata, build_subsection_offsets, persist_commit_async},
        },
        test_helpers::{copy_dir_recursive, old_format_fts_fixture, open_old_format_fts_fixture},
    };

    /// Count the hits a term has, across the whole fixture.
    fn hits(table: &Supertable, term: &str) -> usize {
        table
            .bm25_search("title", term, 100, Bm25SearchOptions::default(), None)
            .expect("search")
            .iter()
            .map(|b| b.num_rows())
            .sum()
    }

    /// A migration of a one-superfile table whose term index is absent
    /// leaves an index that lists that superfile, and marks it so.
    ///
    /// The rewrite publishes the table's first index, from this commit's
    /// postings alone, which is exactly what a full rebuild over the new
    /// membership produces. Marked incomplete, part selection and global idf
    /// would keep ignoring an index that is whole, and no later maintenance
    /// pass would notice, since its rebuild finds the root it would write.
    #[test]
    fn a_migrated_single_superfile_table_marks_its_term_index_complete() {
        let dir = TempDir::new().expect("tempdir");
        copy_dir_recursive(&old_format_fts_fixture(), dir.path());
        let (storage, table) = open_old_format_fts_fixture(dir.path(), |o| o);
        let manifest = table.reader().expect("reader").manifest().clone();
        assert!(
            manifest.term_index_ref().is_none(),
            "the fixture must predate the term index for this to prove anything"
        );

        // Leave one stale superfile: drop the others from the membership.
        let entries = table
            .block_on_query(manifest.get_all_superfiles_loaded())
            .expect("load entries");
        table
            .block_on_query(persist_commit_async(
                table.inner(),
                storage,
                Vec::new(),
                &entries[1..],
                Vec::new(),
                Vec::new(),
                CommitListMetadata::empty(),
                Vec::new(),
            ))
            .expect("drop all but one superfile");
        table.block_on_query(table.refresh()).expect("refresh");

        let rewritten = table
            .upgrade_format(&reanalyzing())
            .expect("upgrade the remaining superfile");
        assert_eq!(rewritten, 1);

        let manifest = table.reader().expect("reader").manifest().clone();
        assert!(
            manifest.term_index_ref().is_some(),
            "the rewrite publishes an index"
        );
        assert!(
            manifest.term_index_complete(),
            "the only live superfile is the one the index lists"
        );
    }

    /// A re-analysis that repairs a table with a delete already on it.
    ///
    /// Runs on the committed fixture rather than the generated corpus, so
    /// it exercises the upgrade path — the carried body, the re-analysis
    /// and the tombstone carry — wherever the corpus is absent. The
    /// corpus-backed tests cover the older formats this one cannot.
    #[test]
    fn a_reanalysis_repairs_a_stale_table_and_keeps_its_deletes() {
        const DELETED: &str = "alpha shared s0d00";
        const SURVIVOR: &str = "s1d01";

        let dir = TempDir::new().expect("tempdir");
        copy_dir_recursive(&old_format_fts_fixture(), dir.path());
        let (_storage, table) = open_old_format_fts_fixture(dir.path(), |o| o);

        let before = status(&table);
        assert!(
            before.awaiting_reanalysis > 0,
            "the fixture must be analysis-stale for this to prove anything: {before:?}"
        );

        table
            .delete(col("title").eq(lit(DELETED)))
            .expect("delete one row");
        assert_eq!(hits(&table, "s0d00"), 0, "the row is gone before the run");
        let survivors = hits(&table, "shared");

        let rewritten = table
            .upgrade_format(&reanalyzing())
            .expect("upgrade the fixture");
        assert!(
            rewritten > 0,
            "nothing was rewritten, so nothing was tested"
        );

        let after = status(&table);
        assert!(
            after.is_current(),
            "the upgrade must leave the table current: {after:?}"
        );

        assert_eq!(
            hits(&table, "s0d00"),
            0,
            "the deleted row came back, so its tombstone was not carried"
        );
        assert_eq!(
            hits(&table, "shared"),
            survivors,
            "the rewrite changed how many rows a corpus-wide term matches"
        );
        assert_eq!(hits(&table, SURVIVOR), 1, "a survivor is still findable");
    }

    /// An upgrade refuses to start while a compaction holds the table, and
    /// an optimize reports it as already running without sweeping files that
    /// compaction may be using.
    #[test]
    fn an_upgrade_beside_a_running_compaction_is_already_running() {
        let dir = TempDir::new().expect("tempdir");
        copy_dir_recursive(&old_format_fts_fixture(), dir.path());
        let (_storage, table) = open_old_format_fts_fixture(dir.path(), |o| o);
        let files = || {
            fs::read_dir(dir.path().join(SUPERFILE_DATA_DIR))
                .expect("data directory")
                .count()
        };
        // An unlisted file, which a sweep with no safety gap removes.
        let listed = files();
        let orphan = SuperfileUri(Uuid::from_u128(1)).storage_path();
        fs::write(dir.path().join(orphan), b"orphan").expect("plant an orphan");
        let held = table.try_hold_compaction_slot().expect("the slot is free");

        assert!(matches!(
            table.upgrade_format(&reanalyzing()),
            Err(OptimizeError::AlreadyRunning)
        ));
        let steps = OptimizeSteps {
            drain_hidden_cells: false,
            compact: false,
            ..OptimizeSteps::default()
        };
        let opts = OptimizeOptions::default()
            .with_steps(steps)
            .with_gc(GcSettings::default().with_safety_gap(Duration::ZERO));
        assert!(matches!(
            table.optimize(&opts),
            Err(OptimizeError::AlreadyRunning)
        ));
        assert_eq!(files(), listed + 1, "the refused optimize swept files");

        drop(held);
        table.optimize(&opts).expect("the slot is free again");
        assert_eq!(files(), listed, "an optimize that runs sweeps the orphan");
    }

    /// A superfile whose manifest entry contradicts its footer is reported
    /// and left as it is, however old its format.
    #[test]
    fn an_old_superfile_with_an_inconsistent_footer_is_never_rewritten() {
        let dir = TempDir::new().expect("tempdir");
        copy_dir_recursive(&old_format_fts_fixture(), dir.path());
        let (storage, table) = open_old_format_fts_fixture(dir.path(), |o| o);
        let needing = status(&table).needing_upgrade;
        let entries = || {
            table
                .inner()
                .manifest
                .load_full()
                .get_all_superfiles()
                .to_vec()
        };
        let mut entry = (*entries()[0]).clone();
        let contradicted = entry.superfile_id;
        // The file holds no vector index, so any region recorded for one is
        // wrong.
        let offsets = entry.subsection_offsets.as_mut().expect("offsets");
        assert_eq!(offsets.vec, None);
        offsets.vec = Some((0, 1));
        entry.partition_key = Vec::new();
        for (add, remove) in [
            (Vec::new(), &entries()[..1]),
            (vec![Arc::new(entry)], &[][..]),
        ] {
            table
                .block_on_query(persist_commit_async(
                    table.inner(),
                    Arc::clone(&storage),
                    add,
                    remove,
                    Vec::new(),
                    Vec::new(),
                    CommitListMetadata::empty(),
                    Vec::new(),
                ))
                .expect("replace the entry");
            table.block_on_query(table.refresh()).expect("refresh");
        }

        let before = status(&table);
        assert_eq!(before.inconsistent_footers, vec![contradicted]);
        assert_eq!(before.needing_upgrade, needing - 1, "{before:?}");
        assert_eq!(
            table
                .upgrade_format(&OptimizeOptions::default())
                .expect("upgrade"),
            needing - 1
        );
        assert!(entries().iter().any(|e| e.superfile_id == contradicted));
    }

    /// An optimize upgrades old superfiles whose only indexed text column the
    /// table has since dropped.
    #[test]
    fn an_optimize_upgrades_superfiles_that_index_a_dropped_column() {
        let dir = TempDir::new().expect("tempdir");
        copy_dir_recursive(&old_format_fts_fixture(), dir.path());
        let (_storage, table) = open_old_format_fts_fixture(dir.path(), |o| o);
        assert!(status(&table).needing_upgrade > 0, "the fixture is stale");
        table
            .apply_schema(
                &SchemaPatch::new(vec![FieldPatch::named("title").dropped()]),
                None,
            )
            .expect("drop title");

        table
            .optimize(&OptimizeOptions::default())
            .expect("optimize");

        assert_eq!(status(&table).needing_upgrade, 0);
    }

    /// The status counts exactly the superfiles the upgrade then rewrites,
    /// and reading it changes nothing.
    #[test]
    fn the_status_counts_what_the_upgrade_rewrites() {
        let dir = TempDir::new().expect("tempdir");
        copy_dir_recursive(&old_format_fts_fixture(), dir.path());
        let (_storage, table) = open_old_format_fts_fixture(dir.path(), |o| o);

        let planned = table.optimize_status(&reanalyzing()).expect("status");
        assert!(
            planned.needing_upgrade > 0,
            "the fixture is stale: {planned:?}"
        );
        assert_eq!(
            planned.awaiting_reanalysis, 0,
            "re-analysis is on: {planned:?}"
        );
        let bytes: u64 = table
            .inner()
            .manifest
            .load_full()
            .get_all_superfiles()
            .iter()
            .map(|e| e.subsection_offsets.as_ref().expect("offsets").total_size)
            .sum();
        assert_eq!(planned.needing_upgrade, planned.superfiles);
        assert_eq!(planned.bytes_to_upgrade, bytes, "every file's bytes");
        assert_eq!(
            table.optimize_status(&reanalyzing()).expect("status again"),
            planned,
            "reading the status changed the table"
        );

        let rewritten = table.upgrade_format(&reanalyzing()).expect("upgrade");
        assert_eq!(rewritten, planned.needing_upgrade);
        assert!(
            table
                .optimize_status(&reanalyzing())
                .expect("status")
                .is_current()
        );
    }

    /// A handle that loads manifest parts on demand does not hold every superfile to assess, so it
    /// would find nothing behind: its status and an optimize that upgrades are refused, before any
    /// step runs. The same stale table, fully loaded, has files to upgrade.
    #[test]
    fn a_handle_that_loads_parts_on_demand_refuses_to_assess_or_upgrade() {
        let dir = TempDir::new().expect("tempdir");
        copy_dir_recursive(&old_format_fts_fixture(), dir.path());
        let (_storage, lazy) =
            open_old_format_fts_fixture(dir.path(), |o| o.with_eager_load_threshold(0));
        let upgrade_only = OptimizeOptions::default().with_steps(OptimizeSteps {
            drain_hidden_cells: false,
            compact: false,
            ..OptimizeSteps::default()
        });
        let refused = |result: Result<(), OptimizeError>| match result {
            Err(OptimizeError::Unsupported(reason)) => reason.contains("on demand"),
            _ => false,
        };
        assert!(
            refused(lazy.optimize_status(&upgrade_only).map(drop)),
            "status"
        );
        assert!(refused(lazy.optimize(&upgrade_only)), "optimize");
        drop(lazy);

        let (_storage, eager) = open_old_format_fts_fixture(dir.path(), |o| o);
        assert!(
            eager
                .optimize_status(&upgrade_only)
                .expect("status")
                .needing_upgrade
                > 0,
            "the table is behind and nothing was rewritten"
        );
    }

    /// Without re-analysis, a table whose terms alone are behind has nothing
    /// to upgrade, rather than a rewrite that would repeat forever.
    #[test]
    fn without_reanalysis_terms_alone_earn_no_upgrade() {
        let dir = TempDir::new().expect("tempdir");
        copy_dir_recursive(&old_format_fts_fixture(), dir.path());
        let (_storage, table) = open_old_format_fts_fixture(dir.path(), |o| o);

        let before = status(&table);
        assert!(before.awaiting_reanalysis > 0, "{before:?}");
        let rewritten = table
            .upgrade_format(&OptimizeOptions::default())
            .expect("upgrade");
        assert_eq!(
            status(&table).awaiting_reanalysis,
            before.awaiting_reanalysis
        );
        assert_eq!(rewritten, before.needing_upgrade);
    }

    /// The committed fixture records no analysis revision, so every
    /// superfile in it reads as awaiting re-analysis.
    #[test]
    fn an_unrecorded_revision_is_stale() {
        let dir = TempDir::new().expect("tempdir");
        copy_dir_recursive(&old_format_fts_fixture(), dir.path());
        let (_storage, table) = open_old_format_fts_fixture(dir.path(), |o| o);

        let report = status(&table);
        assert_eq!(
            report.awaiting_reanalysis, report.superfiles,
            "recording no revision, every superfile is stale: {report:?}"
        );
    }

    fn entry(id: u128, fts: FtsStaleness) -> StaleSuperfile {
        StaleSuperfile {
            superfile_id: Uuid::from_u128(id),
            partition_key: vec![7],
            live_bytes: 1_024,
            fts,
            has_duplicated_region_keys: false,
            id_sidecar_unpacked: false,
            lacks_flag_index: false,
        }
    }

    fn behind_container() -> FtsStaleness {
        FtsStaleness {
            container: Some(4),
            analysis: Vec::new(),
        }
    }

    fn behind_analysis() -> FtsStaleness {
        FtsStaleness {
            container: None,
            analysis: vec![StaleColumn {
                name: "title".into(),
                recorded: 0,
                current: 1,
                stored: true,
            }],
        }
    }

    /// The bytes of the fixture's first superfile.
    fn first_fixture_superfile(table: &Supertable, storage: &Arc<dyn StorageProvider>) -> Bytes {
        let manifest = table.reader().expect("reader").manifest().clone();
        let entries = table
            .block_on_query(manifest.get_all_superfiles_loaded())
            .expect("load entries");
        let (bytes, _) = table
            .block_on_query(storage.get(&entries[0].storage_path()))
            .expect("read superfile");
        bytes
    }

    /// A footer is judged on the copy of each key this engine reads: sound
    /// when the manifest records the same regions, inconsistent the moment
    /// it records one elsewhere — whichever side is wrong.
    #[test]
    fn a_footer_the_manifest_contradicts_is_inconsistent() {
        let dir = TempDir::new().expect("tempdir");
        copy_dir_recursive(&old_format_fts_fixture(), dir.path());
        let (storage, table) = open_old_format_fts_fixture(dir.path(), |o| o);
        let bytes = first_fixture_superfile(&table, &storage);
        let offsets = build_subsection_offsets(&bytes).expect("subsection offsets");
        let reader = SuperfileReader::open(bytes).expect("open superfile");

        assert_eq!(footer_state(&reader, Some(&offsets)), FooterState::Sound);
        assert_eq!(footer_state(&reader, None), FooterState::Sound);

        let (at, len) = offsets.fts.expect("the fixture has an FTS region");
        let fts_elsewhere = SubsectionOffsets {
            fts: Some((at + 1, len)),
            ..offsets.clone()
        };
        let vec_elsewhere = SubsectionOffsets {
            vec: Some((at, len)),
            ..offsets
        };
        for elsewhere in [fts_elsewhere, vec_elsewhere] {
            assert_eq!(
                footer_state(&reader, Some(&elsewhere)),
                FooterState::Inconsistent,
                "{elsewhere:?}"
            );
        }
    }

    /// A footer whose region runs past the end of its file is inconsistent,
    /// even where the manifest has nothing to compare it with.
    #[test]
    fn a_region_past_the_end_of_the_file_is_inconsistent() {
        let dir = TempDir::new().expect("tempdir");
        copy_dir_recursive(&old_format_fts_fixture(), dir.path());
        let (storage, table) = open_old_format_fts_fixture(dir.path(), |o| o);
        let bytes = first_fixture_superfile(&table, &storage);
        let file_len = bytes.len() as u64;
        let offsets = build_subsection_offsets(&bytes).expect("subsection offsets");
        let (at, len) = offsets.fts.expect("the fixture has an FTS region");
        let reader = SuperfileReader::open(bytes).expect("open superfile");
        let metadata = reader.parquet_metadata();

        assert_eq!(
            footer_state_in(&metadata, file_len, None),
            FooterState::Sound
        );
        assert_eq!(
            footer_state_in(&metadata, at + len - 1, None),
            FooterState::Inconsistent
        );
    }

    /// A stale copy of a region key ahead of the real one, the shape a
    /// carried rewrite once left, is a duplicate a rewrite can repair: the
    /// copy this engine reads still matches the file and the manifest.
    #[test]
    fn a_stale_region_copy_ahead_of_the_real_one_is_a_duplicate() {
        let dir = TempDir::new().expect("tempdir");
        copy_dir_recursive(&old_format_fts_fixture(), dir.path());
        let (storage, table) = open_old_format_fts_fixture(dir.path(), |o| o);
        let bytes = first_fixture_superfile(&table, &storage);
        let offsets = build_subsection_offsets(&bytes).expect("subsection offsets");
        let (at, _) = offsets.fts.expect("the fixture has an FTS region");

        let stale = (at + 1).to_string();
        let forged = with_forged_footer_kv(&bytes, &[(kv::FTS_OFFSET, &stale)]);
        let reader = SuperfileReader::open(forged).expect("the last copy still opens");
        assert_eq!(
            footer_state(&reader, Some(&offsets)),
            FooterState::DuplicatedKeys
        );
    }

    /// A duplicated region key on a table that is otherwise current is
    /// found and repaired: the footer is the only reason the file is
    /// rewritten, and the rewrite stores each key once.
    #[test]
    fn an_upgrade_repairs_a_duplicated_region_key() {
        let dir = TempDir::new().expect("tempdir");
        copy_dir_recursive(&old_format_fts_fixture(), dir.path());
        let (_storage, table) = open_old_format_fts_fixture(dir.path(), |o| o);
        table
            .upgrade_format(&reanalyzing())
            .expect("bring the fixture current");
        let survivors = hits(&table, "shared");

        // Plant the stale copy on one file of the now-current table.
        let manifest = table.reader().expect("reader").manifest().clone();
        let entries = table
            .block_on_query(manifest.get_all_superfiles_loaded())
            .expect("load entries");
        let path = dir.path().join(entries[0].storage_path());
        let bytes = fs::read(&path).expect("read superfile");
        let offsets = build_subsection_offsets(&Bytes::from(bytes.clone())).expect("offsets");
        let (at, _) = offsets.fts.expect("an FTS region");
        let stale = (at + 1).to_string();
        fs::write(
            &path,
            with_forged_footer_kv(&bytes, &[(kv::FTS_OFFSET, &stale)]),
        )
        .expect("write forged superfile");
        drop(table);
        let (storage, table) = open_old_format_fts_fixture(dir.path(), |o| o);
        table.restamp_open_hints().expect("restamp the forged file");

        let before = status(&table);
        assert_eq!(before.needing_upgrade, 1, "{before:?}");
        assert_eq!(before.awaiting_reanalysis, 0, "{before:?}");
        assert!(before.inconsistent_footers.is_empty(), "{before:?}");

        let rewritten = table
            .upgrade_format(&reanalyzing())
            .expect("repair the footer");
        assert_eq!(rewritten, 1);
        for entry in table
            .block_on_query(
                table
                    .reader()
                    .expect("reader")
                    .manifest()
                    .get_all_superfiles_loaded(),
            )
            .expect("load entries")
        {
            let (bytes, _) = table
                .block_on_query(storage.get(&entry.storage_path()))
                .expect("read superfile");
            let reader = SuperfileReader::open(bytes).expect("open superfile");
            assert!(
                !has_duplicated_region_key(&reader.parquet_metadata()),
                "{}: footer still stores a region key twice",
                entry.storage_path()
            );
        }
        assert_eq!(hits(&table, "shared"), survivors, "the repair moved rows");
        assert!(status(&table).is_current());
    }

    /// A footer storing a stale duplicate, or an unpacked `_id` sidecar,
    /// earns a layout rewrite with or without re-analysis, even with a
    /// current FTS index.
    #[test]
    fn a_layout_only_problem_earns_a_rewrite_either_way() {
        let duplicated = StaleSuperfile {
            has_duplicated_region_keys: true,
            ..entry(1, FtsStaleness::default())
        };
        let unpacked = StaleSuperfile {
            id_sidecar_unpacked: true,
            ..entry(3, FtsStaleness::default())
        };
        for file in [&duplicated, &unpacked] {
            for reanalyze in [false, true] {
                let jobs = plan_jobs(slice::from_ref(file), reanalyze);
                assert_eq!(jobs.len(), 1, "{reanalyze}");
                assert_eq!(jobs[0].1, Repair::Layout, "{reanalyze}");
            }
            assert!(!file.is_current());
        }
        assert!(!duplicated.is_current());
        assert!(entry(2, FtsStaleness::default()).is_current());
    }

    /// A superfile behind on its container earns a job; one that is
    /// current earns none.
    #[test]
    fn plans_one_job_per_superfile_behind_on_its_container() {
        let jobs = plan_jobs(
            &[
                entry(1, behind_container()),
                entry(2, FtsStaleness::default()),
            ],
            false,
        );
        assert_eq!(jobs.len(), 1, "{jobs:?}");
        assert_eq!(jobs[0].0.inputs, vec![Uuid::from_u128(1)]);
    }

    /// A file that is *only* analysis-stale earns no rewrite, and this is
    /// what makes a migration terminate.
    ///
    /// A rewrite carries postings, so the file it produces records the
    /// same analysis revision the input did. Planning one here would emit
    /// the identical job on the next run and every run after it, with the
    /// table never converging and each pass paying a full rewrite of the
    /// corpus. Re-analysis is the operation that clears these.
    #[test]
    fn an_only_analysis_stale_superfile_earns_no_rewrite() {
        let jobs = plan_jobs(&[entry(3, behind_analysis())], false);
        assert!(
            jobs.is_empty(),
            "a rewrite cannot clear an analysis revision, so planning one \
             would never terminate: {jobs:?}"
        );
    }

    /// Behind on both axes: the rewrite is still worth doing for the
    /// container, and the analysis stays for re-analysis to clear.
    #[test]
    fn a_superfile_behind_on_both_axes_is_rewritten() {
        let both = FtsStaleness {
            container: Some(4),
            analysis: behind_analysis().analysis,
        };
        assert_eq!(plan_jobs(&[entry(5, both)], false).len(), 1);
    }

    /// With re-analysis on, each superfile gets the cheapest repair that
    /// makes it current: a file only behind on its container keeps its
    /// postings rather than being tokenized again.
    #[test]
    fn reanalysis_repairs_each_superfile_by_what_that_file_is_behind_on() {
        let both = FtsStaleness {
            container: Some(4),
            analysis: behind_analysis().analysis,
        };
        let plan = plan_jobs(
            &[
                entry(1, behind_container()),
                entry(2, behind_analysis()),
                entry(3, both),
            ],
            true,
        );
        let repairs: Vec<Repair> = plan.iter().map(|(_, r)| *r).collect();
        assert_eq!(
            repairs,
            vec![Repair::Layout, Repair::Terms, Repair::Terms],
            "only the container-stale file may take the cheap repair"
        );
    }

    /// With re-analysis on, the plan covers both axes; without it, only
    /// the layout.
    #[test]
    fn reanalysis_plans_every_stale_superfile() {
        let stale = [entry(1, behind_container()), entry(2, behind_analysis())];
        assert_eq!(plan_jobs(&stale, true).len(), 2);
        assert_eq!(plan_jobs(&stale, false).len(), 1);
    }

    /// Every job takes exactly one input, so a rewrite never merges rows
    /// that were not already together.
    #[test]
    fn every_job_is_one_in_one_out() {
        let jobs = plan_jobs(
            &[entry(9, behind_container()), entry(4, behind_analysis())],
            false,
        );
        assert!(jobs.iter().all(|(j, _)| j.inputs.len() == 1), "{jobs:?}");
        assert_eq!(jobs[0].0.partition_key, vec![7], "partition is carried");
    }

    /// A plan is stable across runs, which is what makes an interrupted
    /// migration resumable by re-planning rather than by a journal.
    #[test]
    fn a_plan_is_ordered_independently_of_input_order() {
        let forward = plan_jobs(
            &[entry(2, behind_container()), entry(1, behind_container())],
            false,
        );
        let reversed = plan_jobs(
            &[entry(1, behind_container()), entry(2, behind_container())],
            false,
        );
        assert_eq!(forward, reversed);
    }

    /// Nothing stale, nothing to do — the state a completed migration
    /// converges to, and the check a caller polls.
    #[test]
    fn a_current_table_plans_no_work() {
        assert!(plan_jobs(&[entry(1, FtsStaleness::default())], false).is_empty());
    }
}
