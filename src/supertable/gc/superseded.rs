// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! The deferred sweep a commit schedules: delete exactly what committed manifests dropped.
//!
//! A commit uploads its files first and swaps the manifest pointer last, so until the swap lands
//! those files are in storage and in no committed manifest. A sweep that lists storage and deletes
//! what the committed manifest does not name cannot tell them from garbage, and a commit slower
//! than its grace loses its own files. This sweep never lists. Each commit records the keys its
//! base manifest referenced and its successor dropped; the sweep deletes those, one grace later:
//!
//! ```text
//!   commit lands ── note(base, new, removed) ──► the handle's pending keys
//!                                                    │  a scheduled sweep takes them all
//!                                                    ▼
//!                        sleep the grace (readers pinned to `base` finish their fetches)
//!                                                    │
//!                        re-read the pointer ── fails? ──► put the keys back for the next sweep
//!                                                    ▼
//!                        skip keys the latest manifest names ──► DELETE the rest
//! ```
//!
//! What is left is checked against each manifest that lands outside the handle's fence. From a
//! re-read of the pointer, finding it unchanged since that check, to the last DELETE of each batch
//! the sweep holds the fence, so no commit on the handle publishes a manifest naming a key between
//! the check and the delete, and a commit waits for one batch of deletes rather than a check. A commit that found a key
//! stored before it went writes it again (see [`fence`](super::fence)).
//!
//! Another process is not held off by the fence, and can upload a content-named object again after
//! this handle dropped it, for a commit that has not landed yet. So each such object is recorded
//! with the time it was dropped, and a copy uploaded after that is kept (see
//! [`delete_dropped`](super::delete_dropped)).
//!
//! An upload whose commit has not landed is in no committed manifest, so no commit can have
//! recorded it, and this sweep cannot delete it. Objects no commit ever published (a failed or
//! crashed commit, keys lost with a process that died during the grace) are orphans for
//! [`Supertable::gc`](crate::Supertable::gc), whose listing sweep `optimize` runs with a one-day
//! grace.

use std::{
    collections::{HashMap, HashSet},
    mem,
    sync::{Arc, Weak},
    time::{Duration, SystemTime},
};

use tokio::time::sleep;
use tracing::{debug, warn};

use crate::{
    storage::{StorageError, StorageProvider},
    supertable::{
        ManifestSnapshot,
        error::GcError,
        gc::{
            Batch, BatchFence, RECLAIM_GATE_BATCH, Removed, delete_objects, list_refs,
            refresh_to_committed, term_index_slices,
        },
        handle::SupertableInner,
        manifest::{ManifestLoadError, SuperfileEntry, commit::manifest_uri, list::RoutingRef},
        wal::persistence::WalStore,
    },
};

/// Most keys a handle holds for its next deferred sweep. Some commit paths never schedule one
/// (tombstone and term-index stamps, deletes mirrored onto the vector index), so a handle that
/// only takes those commits would grow the list for the life of the process. Past the cap a
/// commit's keys are not recorded; they become orphans for the listing sweep `optimize` runs,
/// which is where they went before this sweep existed.
const MAX_PENDING_SUPERSEDED: usize = 100_000;

/// What committed manifests dropped, waiting for a deferred sweep.
#[derive(Debug, Default)]
pub(in crate::supertable) struct Superseded {
    /// Removed superfiles and their tombstone sidecars, and superseded manifest lists. Named by an
    /// id, so a name is never uploaded again once dropped.
    keys: Vec<String>,
    /// Superseded manifest parts and replaced list-level blobs (vector state and its sections,
    /// graph and router blobs, term stats, the term-index root), each with when it was dropped.
    /// Named by content, so another writer can upload the same name again.
    content_keys: Vec<(String, SystemTime)>,
    /// Replaced term-index roots whose dropped slices are not listed yet; see
    /// [`Self::list_dropped_slices`].
    term_index_roots: Vec<ReplacedRoot>,
    /// Term-index slices and tier objects a new root stopped naming, each with when it did.
    slices: Vec<(String, SystemTime)>,
}

/// A term-index root a commit replaced. A root names its slices, and rebuilding the index (which
/// `optimize` does after compaction) can leave every old slice unreferenced at once.
#[derive(Debug)]
struct ReplacedRoot {
    root: RoutingRef,
    replaced_at: SystemTime,
}

/// What a deferred sweep did, for its summary line and for tests.
#[derive(Debug, Default, PartialEq, Eq)]
pub(in crate::supertable) struct ReclaimReport {
    /// Objects the sweep deleted.
    pub(in crate::supertable) deleted: usize,
    /// Kept because the latest manifest references them again: content-addressed blobs can be
    /// published again under the same name.
    pub(in crate::supertable) still_referenced: usize,
    /// Kept because the stored copy was uploaded after this handle dropped the name: a commit
    /// that has not landed yet may name it. Left to the listing sweep if none does.
    pub(in crate::supertable) uploaded_again: usize,
    /// Checks or DELETEs that failed. Each object is kept and left to the listing sweep.
    pub(in crate::supertable) failed: usize,
}

impl Superseded {
    /// What the commit from `base` to `new` dropped. `removed` is the superfile entries the commit
    /// took out, which the commit already has in hand; everything else is a diff of the two lists,
    /// so the cost is proportional to the parts, never to the superfiles.
    pub(in crate::supertable) fn between(
        base: &ManifestSnapshot,
        new: &ManifestSnapshot,
        removed: &[Arc<SuperfileEntry>],
    ) -> Self {
        let dropped_at = SystemTime::now();
        let kept: HashSet<&str> = list_refs(new).collect();
        let mut keys = Vec::new();
        for entry in removed {
            keys.push(entry.storage_path());
            keys.push(WalStore::tombstones_path(entry.superfile_id));
        }
        if base.get_manifest_id() != new.get_manifest_id() {
            keys.push(manifest_uri(base.get_manifest_id()));
        }
        let content_keys = list_refs(base)
            .filter(|uri| !kept.contains(uri))
            .map(|uri| (uri.to_owned(), dropped_at))
            .collect();
        let term_index_roots = base
            .term_index_ref()
            .filter(|root| !kept.contains(root.uri.as_str()))
            .map(|root| ReplacedRoot {
                root: root.clone(),
                replaced_at: dropped_at,
            })
            .into_iter()
            .collect();
        Self {
            keys,
            content_keys,
            term_index_roots,
            slices: Vec::new(),
        }
    }

    pub(in crate::supertable) fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub(in crate::supertable) fn len(&self) -> usize {
        self.keys.len() + self.content_keys.len() + self.term_index_roots.len() + self.slices.len()
    }

    pub(in crate::supertable) fn extend(&mut self, other: Self) {
        self.keys.extend(other.keys);
        self.content_keys.extend(other.content_keys);
        self.term_index_roots.extend(other.term_index_roots);
        self.slices.extend(other.slices);
    }

    /// List the slices the replaced roots name and the latest root does not. Run before the grace,
    /// so each listed slice was already dropped when its grace starts. One the latest root still
    /// names is left to the sweep of the commit that drops it. If the latest root cannot be read,
    /// the slices are left to the listing sweep.
    async fn list_dropped_slices(
        &mut self,
        inner: &SupertableInner,
        storage: &dyn StorageProvider,
    ) {
        let roots = mem::take(&mut self.term_index_roots);
        if roots.is_empty() {
            return;
        }
        let live = match latest_slices(inner, storage).await {
            Ok(live) => live,
            Err(error) => {
                warn!(%error, "gc: could not read the latest term-index root; leaving replaced slices to the listing sweep");
                return;
            }
        };
        for ReplacedRoot { root, replaced_at } in roots {
            match term_index_slices(storage, &root).await {
                Ok(slices) => self.slices.extend(
                    slices
                        .into_iter()
                        .filter(|slice| !live.contains(slice))
                        .map(|slice| (slice, replaced_at)),
                ),
                Err(error) => {
                    warn!(%error, "gc: could not read a replaced term-index root; leaving its slices to the listing sweep")
                }
            }
        }
    }
}

/// Delete `superseded` against the table's committed state now. The caller has already waited the
/// grace. If the pointer cannot be re-read, nothing further is deleted and what is left goes back
/// on the handle for its next sweep: a keep-set that cannot be verified is the input that deletes
/// live data.
pub(in crate::supertable) async fn reclaim(
    inner: &SupertableInner,
    mut superseded: Superseded,
) -> Result<ReclaimReport, GcError> {
    let storage = inner.options.storage.clone().ok_or(GcError::NoStorage)?;
    // Nothing is left to list for a sweep [`reclaim_after`] ran.
    superseded
        .list_dropped_slices(inner, storage.as_ref())
        .await;
    let Superseded {
        mut keys,
        content_keys,
        term_index_roots: _,
        slices,
    } = superseded;
    let mut report = ReclaimReport::default();
    // A name dropped more than once goes by its last drop, and is checked and deleted once.
    let mut dropped_at = HashMap::new();
    keep_last_drop(&mut dropped_at, content_keys);
    keys.extend(dropped_at.keys().cloned());
    // The batch re-check below decides which of these the latest root names again.
    let mut slice_drops = HashMap::new();
    keep_last_drop(&mut slice_drops, slices);
    let mut slices: Vec<String> = slice_drops.keys().cloned().collect();
    dropped_at.extend(slice_drops);
    let mut fence = BatchFence::new(inner, None);
    let mut first = true;

    // One fence hold per batch: a publish waits for at most `RECLAIM_GATE_BATCH` deletes. What is
    // left is checked against each manifest that lands, outside the fence; under it a batch reads
    // only the pointer (see `BatchFence`), so one that landed between batches is not lost.
    while first || !keys.is_empty() || !slices.is_empty() {
        let fenced = async {
            loop {
                match fence.next(storage.as_ref()).await? {
                    Batch::Delete(sweeping) => break Ok(sweeping),
                    Batch::Check(latest) => {
                        keep_referenced(
                            storage.as_ref(),
                            &latest,
                            &mut keys,
                            &mut slices,
                            &mut report,
                        )
                        .await;
                    }
                    Batch::CheckThenDelete(latest, sweeping) => {
                        keep_referenced(
                            storage.as_ref(),
                            &latest,
                            &mut keys,
                            &mut slices,
                            &mut report,
                        )
                        .await;
                        break Ok(sweeping);
                    }
                }
            }
        }
        .await;
        let sweeping = match fenced {
            Ok(sweeping) => sweeping,
            Err(error) => {
                // A purge took the objects this sweep exists to delete, so there is nothing left
                // to do and nothing worth reporting. The keys are let go rather than held: no
                // later sweep can run against a dead handle.
                if table_was_purged(storage.as_ref(), &error).await {
                    debug!("gc: table dropped before its superseded objects were reclaimed");
                    return Ok(ReclaimReport::default());
                }
                let mut held = Superseded::default();
                for slice in mem::take(&mut slices) {
                    let at = dropped_at[&slice];
                    held.slices.push((slice, at));
                }
                for key in mem::take(&mut keys) {
                    match dropped_at.get(&key) {
                        Some(&at) => held.content_keys.push((key, at)),
                        None => held.keys.push(key),
                    }
                }
                inner.hold_superseded(held);
                return Err(error);
            }
        };
        first = false;

        let mut batch: Vec<String> = keys.drain(..keys.len().min(RECLAIM_GATE_BATCH)).collect();
        if batch.len() < RECLAIM_GATE_BATCH {
            let take = slices.len().min(RECLAIM_GATE_BATCH - batch.len());
            batch.extend(slices.drain(..take));
        }
        if batch.is_empty() {
            sweeping.release();
            break;
        }
        delete_objects(inner, &storage, sweeping, batch, &dropped_at, |key, result| match result {
            Ok(Removed::Deleted) => report.deleted += 1,
            Ok(Removed::UploadedAgain) => report.uploaded_again += 1,
            Err(error) => {
                report.failed += 1;
                warn!(object = %key, %error, "gc: failed to delete a superseded object; the next listing sweep reclaims it");
            }
        })
        .await;
    }

    let latest = inner.manifest.load_full();
    debug!(
        deleted = report.deleted,
        still_referenced = report.still_referenced,
        uploaded_again = report.uploaded_again,
        failed = report.failed,
        manifest_id = latest.get_manifest_id(),
        "gc: reclaimed superseded objects"
    );
    Ok(report)
}

/// Drop from `keys` what `latest` names, and from `slices` what its term-index root names.
async fn keep_referenced(
    storage: &dyn StorageProvider,
    latest: &ManifestSnapshot,
    keys: &mut Vec<String>,
    slices: &mut Vec<String>,
    report: &mut ReclaimReport,
) {
    let latest_list = manifest_uri(latest.get_manifest_id());
    let referenced: HashSet<&str> = list_refs(latest).chain([latest_list.as_str()]).collect();
    let before = keys.len();
    keys.retain(|key| !referenced.contains(key.as_str()));
    report.still_referenced += before - keys.len();
    // A publish that landed between batches may name a replaced slice again. The latest root is
    // the authority on which slices are live now. With no slices left there is nothing to filter,
    // and the root read would be a request per sweep for nothing.
    if !slices.is_empty()
        && let Some(root) = latest.term_index_ref()
    {
        match term_index_slices(storage, root).await {
            Ok(live) => {
                let live: HashSet<String> = live.into_iter().collect();
                slices.retain(|slice| !live.contains(slice));
            }
            Err(error) => {
                warn!(%error, "gc: could not read the latest term-index root; leaving replaced slices to the listing sweep");
                slices.clear();
            }
        }
    }
}

/// [`reclaim`] `superseded` once `grace` has passed, holding the table only weakly until then.
///
/// A strong hold would keep the whole table, its open readers, manifest, schemas and caches,
/// alive through the grace after the last handle to it is gone: a process that creates and drops
/// tables keeps every dropped table's memory for the grace, and one that does so faster than the
/// grace grows without bound. A table no one holds when the grace ends is not swept here: a drop
/// purged its objects already, and anything else is left to the next listing sweep, as a sweep
/// that fails leaves it.
pub(in crate::supertable) fn reclaim_after(
    inner: &Arc<SupertableInner>,
    superseded: Superseded,
    grace: Duration,
) -> impl Future<Output = ()> + Send + 'static {
    let table: Weak<SupertableInner> = Arc::downgrade(inner);
    let storage = inner.options.storage.clone();
    async move {
        let mut superseded = superseded;
        // Held only while the roots are read, not through the grace.
        if let (Some(inner), Some(storage)) = (table.upgrade(), storage) {
            superseded
                .list_dropped_slices(&inner, storage.as_ref())
                .await;
        }
        sleep(grace).await;
        let Some(inner) = table.upgrade() else {
            debug!("supertable: table let go before its deferred storage reclaim; skipped");
            return;
        };
        if let Err(e) = reclaim(&inner, superseded).await {
            warn!(error = %e, "supertable: deferred storage reclaim failed; the next listing sweep reclaims what it left");
        }
    }
}

/// Everything a table keeps beside its data: the pointer and the manifest objects.
const MANIFEST_PREFIX: &str = "_supertable/";

/// Whether this gc failure is the table having been dropped and purged.
///
/// An absent pointer on its own does not say that. A transient `NotFound`, a provider rebound to
/// another prefix, and a pointer deleted by hand all read identically, and in each the table's
/// objects are still there for a sweep to collect — so each should still be reported. What a
/// purge establishes is stronger: `Connection::drop_table` deletes every object under the table's
/// location, so the manifest prefix is empty afterwards. That emptiness is the corroboration, and
/// without it this reports a failure as before.
///
/// A listing that cannot be read is not evidence of anything, so it reports the table as present.
async fn table_was_purged(storage: &dyn StorageProvider, error: &GcError) -> bool {
    let GcError::Storage(StorageError::Permanent { source, .. }) = error else {
        return false;
    };
    if !matches!(
        source.downcast_ref::<ManifestLoadError>(),
        Some(ManifestLoadError::PointerVanished)
    ) {
        return false;
    }
    storage
        .list_with_prefix(MANIFEST_PREFIX)
        .await
        .is_ok_and(|objects| objects.is_empty())
}

/// Add `drops` to `dropped_at`, keeping the last drop of each name.
fn keep_last_drop(
    dropped_at: &mut HashMap<String, SystemTime>,
    drops: impl IntoIterator<Item = (String, SystemTime)>,
) {
    for (key, at) in drops {
        let last = dropped_at.entry(key).or_insert(at);
        *last = at.max(*last);
    }
}

/// The slices and tier objects the latest term-index root names, none when there is no term index.
/// The root this handle knows is enough while it can be read: a commit elsewhere that replaced it
/// sweeps what it dropped. The pointer is read again only when that root is gone.
async fn latest_slices(
    inner: &SupertableInner,
    storage: &dyn StorageProvider,
) -> Result<HashSet<String>, GcError> {
    if let Ok(slices) = known_slices(inner, storage).await {
        return Ok(slices);
    }
    refresh_to_committed(inner).await?;
    known_slices(inner, storage).await
}

/// The slices and tier objects the root of this handle's manifest names.
async fn known_slices(
    inner: &SupertableInner,
    storage: &dyn StorageProvider,
) -> Result<HashSet<String>, GcError> {
    match inner.manifest.load_full().term_index_ref() {
        Some(root) => Ok(term_index_slices(storage, root)
            .await?
            .into_iter()
            .collect()),
        None => Ok(HashSet::new()),
    }
}

impl SupertableInner {
    /// Record what the commit from `base` to `new` dropped, for the next deferred sweep on this
    /// handle. Called from the success arm of every loop that swaps the manifest pointer, with that
    /// attempt's own base, so a lost attempt records nothing.
    pub(in crate::supertable) fn note_superseded(
        &self,
        base: &ManifestSnapshot,
        new: &ManifestSnapshot,
        removed: &[Arc<SuperfileEntry>],
    ) {
        let superseded = Superseded::between(base, new, removed);
        if !superseded.is_empty() {
            self.hold_superseded(superseded);
        }
    }

    /// Add `superseded` to what the next deferred sweep on this handle takes, up to the cap.
    fn hold_superseded(&self, superseded: Superseded) {
        let mut pending = self.superseded.lock().expect("superseded mutex poisoned");
        if pending.len() + superseded.len() > MAX_PENDING_SUPERSEDED {
            debug!(
                pending = pending.len(),
                dropped = superseded.len(),
                "gc: no deferred sweep has run on this handle for a while; leaving these to the listing sweep"
            );
            return;
        }
        pending.extend(superseded);
    }

    /// Everything recorded since the last deferred sweep was scheduled.
    pub(in crate::supertable) fn take_superseded(&self) -> Superseded {
        mem::take(&mut *self.superseded.lock().expect("superseded mutex poisoned"))
    }
}

#[cfg(test)]
mod tests {
    use std::{
        collections::HashMap,
        fmt,
        fs::{File, FileTimes, create_dir_all, read, read_dir, write},
        future::{Future, pending},
        iter,
        ops::Range,
        path::Path,
        pin::{Pin, pin},
        sync::{
            Mutex,
            atomic::{AtomicBool, AtomicUsize, Ordering},
        },
        thread,
        time::{Duration, SystemTime},
    };

    use async_trait::async_trait;
    use bytes::Bytes;
    use object_store::MultipartUpload;
    use tempfile::{TempDir, tempdir};
    use tokio::{
        runtime::Builder,
        select,
        sync::{Notify, oneshot},
        time::timeout,
    };

    use super::*;
    use crate::{
        CompactionSettings, OptimizeOptions,
        storage::{LocalFsStorageProvider, ObjectMeta, StorageError, StorageProvider},
        superfile::fts::reader::BoolMode,
        supertable::{
            Supertable,
            error::{BuildError, CommitError},
            gc::{
                BATCH_CHECKS_OUTSIDE_THE_FENCE, GcReport, delete_dropped, fence::ReclaimFence,
                gc_storage_sweep_for_inner, term_index_slices,
            },
            manifest::{
                commit::{MANIFEST_PARTS_DIR, POINTER_PATH, PointerFile},
                list::RoutingRef,
                part::ContentHash,
                term_index::{STORAGE_PREFIX as TERM_INDEX_STORAGE_PREFIX, slice_uri, tier_uri},
            },
            writer::{
                CommitListMetadata, Swept, persist_commit_async, put_content_addressed,
                stamp_with_retries,
            },
        },
        test_helpers::{build_title_batch, default_supertable_options},
    };

    /// How far a test moves an object's write time into the past: clear of any grace a test uses.
    const BACKDATE: Duration = Duration::from_secs(60 * 60);

    /// The grace a test gives a sweep it runs on a paused clock.
    const SWEEP_GRACE: Duration = Duration::from_secs(60);

    /// Superfiles in the compaction fixture: enough small ones for the planner to merge them.
    const COMPACTION_INPUTS: usize = 10;

    /// How long a test lets a fenced sweep run before taking it as waiting for the fence.
    const FENCE_WAIT: Duration = Duration::from_millis(500);

    /// Orphan objects planted under `manifest-parts` so a listing sweep deletes more than one
    /// `RECLAIM_GATE_BATCH` and therefore runs a second batch.
    const FILLER_OBJECTS: usize = RECLAIM_GATE_BATCH + 64;

    /// Local storage wrapped so a test can see and steer what the sweep does: it counts LISTs,
    /// can hold the next pointer swap until released (a commit stalled between its upload and its
    /// pointer swap), can fail pointer reads, can run a hook once a sweep has finished a chosen
    /// number of deletes or before each pointer read it makes holding a fence, can hold every
    /// delete past a chosen number, and records what is read, all of it and what a sweep reads
    /// while it holds a fence.
    struct Hooked {
        inner: Arc<dyn StorageProvider>,
        lists: AtomicUsize,
        stall_next_swap: AtomicBool,
        swap_reached: Notify,
        swap_released: Notify,
        fail_pointer_reads: AtomicBool,
        /// Fail every HEAD but the pointer's.
        fail_object_heads: AtomicBool,
        deletes: AtomicUsize,
        delete_hook: Mutex<Option<(usize, Box<dyn FnOnce() + Send>)>>,
        lose_swap_hook: Mutex<Option<Box<dyn FnOnce() + Send>>>,
        after_lost_swap_hook: Mutex<Option<Box<dyn FnOnce() + Send>>>,
        /// Deletes begun since [`Self::stall_deletes_after`] armed the stall.
        delete_calls: AtomicUsize,
        /// How many deletes run before the rest are held for good; `usize::MAX` holds none.
        deletes_let_through: AtomicUsize,
        /// Woken once the last delete let through has returned.
        let_through_deleted: Notify,
        /// The fence whose sweeps [`Self::read_under_fence`] records reads under, once armed.
        watched_fence: Mutex<Option<Arc<ReclaimFence>>>,
        read_under_fence: Mutex<Vec<String>>,
        /// Every object read and prefix listed, by URI, in order.
        reads: Mutex<Vec<String>>,
        /// Run before each pointer read made while a sweep holds `.0`; see
        /// [`Self::run_before_fenced_pointer_reads`].
        fenced_read_hook: Mutex<Option<(Arc<ReclaimFence>, Arc<dyn Fn() + Send + Sync>)>>,
        /// Set while that hook runs, so the reads its own commits make neither run it again nor
        /// count as the sweep's.
        in_fenced_read_hook: AtomicBool,
    }

    // `StorageProvider: Debug`; the wrapper is its inner provider.
    impl fmt::Debug for Hooked {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            self.inner.fmt(f)
        }
    }

    impl Hooked {
        fn over(dir: &Path) -> Arc<Self> {
            Arc::new(Self {
                inner: Arc::new(LocalFsStorageProvider::new(dir).expect("provider")),
                lists: AtomicUsize::new(0),
                stall_next_swap: AtomicBool::new(false),
                swap_reached: Notify::new(),
                swap_released: Notify::new(),
                fail_pointer_reads: AtomicBool::new(false),
                fail_object_heads: AtomicBool::new(false),
                deletes: AtomicUsize::new(0),
                delete_hook: Mutex::new(None),
                lose_swap_hook: Mutex::new(None),
                after_lost_swap_hook: Mutex::new(None),
                delete_calls: AtomicUsize::new(0),
                deletes_let_through: AtomicUsize::new(usize::MAX),
                let_through_deleted: Notify::new(),
                watched_fence: Mutex::new(None),
                read_under_fence: Mutex::new(Vec::new()),
                reads: Mutex::new(Vec::new()),
                fenced_read_hook: Mutex::new(None),
                in_fenced_read_hook: AtomicBool::new(false),
            })
        }

        /// From now on, record every read and LIST other than the pointer's made while a sweep
        /// holds `fence`, but for those of a commit the fenced read hook runs, which the sweep
        /// waits on.
        fn record_reads_under(&self, fence: Arc<ReclaimFence>) {
            *self.watched_fence.lock().expect("watched fence") = Some(fence);
        }

        /// How many times `uri` was read so far.
        fn reads_of(&self, uri: &str) -> usize {
            let reads = self.reads.lock().expect("reads");
            reads.iter().filter(|read| *read == uri).count()
        }

        fn read(&self, uri: &str) {
            self.reads.lock().expect("reads").push(uri.to_owned());
            let swept = self
                .watched_fence
                .lock()
                .expect("watched fence")
                .as_ref()
                .is_some_and(|fence| fence.swept_now());
            if swept && uri != POINTER_PATH && !self.in_fenced_read_hook.load(Ordering::SeqCst) {
                self.read_under_fence
                    .lock()
                    .expect("reads under the fence")
                    .push(uri.to_owned());
            }
        }

        /// Refuse the next pointer swap as a lost race, and run `hook` on a plain thread before
        /// the pointer read that follows: after a commit wrote its layer and root, outside any
        /// publish, before its next attempt.
        fn run_after_a_lost_swap(&self, hook: Box<dyn FnOnce() + Send>) {
            *self.lose_swap_hook.lock().expect("lose swap hook slot") = Some(hook);
        }

        /// The hook a lost swap left for the pointer read after it.
        async fn after_lost_swap(&self, uri: &str) {
            let hook = match uri == POINTER_PATH {
                true => self
                    .after_lost_swap_hook
                    .lock()
                    .expect("after lost swap hook slot")
                    .take(),
                false => None,
            };
            if let Some(hook) = hook {
                run_on_thread(hook).await;
            }
        }

        /// Run `hook` on a plain thread before each plain pointer read made while a sweep holds
        /// `fence`, until the sweep's first delete: a commit it lands is one the read sees and
        /// the check before it did not.
        ///
        /// Tied to how a batch asks to delete (see `BatchFence::next`): under the fence it reads
        /// the pointer, and nothing else, with a plain GET; a refresh probes it conditionally.
        /// Should the batch read the pointer some other way, the tests' read counts show it.
        fn run_before_fenced_pointer_reads(
            &self,
            fence: Arc<ReclaimFence>,
            hook: Arc<dyn Fn() + Send + Sync>,
        ) {
            *self.fenced_read_hook.lock().expect("fenced read hook slot") = Some((fence, hook));
        }

        /// Run `hook` on a plain thread once `after` deletes have completed, before the delete
        /// that reaches the count returns. The count starts here, so only the sweep under test
        /// triggers it.
        fn run_after_deletes(&self, after: usize, hook: Box<dyn FnOnce() + Send>) {
            self.deletes.store(0, Ordering::Relaxed);
            *self.delete_hook.lock().expect("delete hook slot") = Some((after, hook));
        }

        /// From now on, let `through` deletes run and hold every later one until its future is
        /// dropped, waking [`Self::let_through_deleted`] once the last let through returns.
        fn stall_deletes_after(&self, through: usize) {
            self.delete_calls.store(0, Ordering::SeqCst);
            self.deletes_let_through.store(through, Ordering::SeqCst);
        }

        fn pointer_read(&self, uri: &str) -> Result<(), StorageError> {
            if uri == POINTER_PATH && self.fail_pointer_reads.load(Ordering::Relaxed) {
                return Err(StorageError::Permanent {
                    uri: uri.into(),
                    source: "pointer read refused by the test".into(),
                });
            }
            Ok(())
        }
    }

    #[async_trait]
    impl StorageProvider for Hooked {
        async fn head(&self, uri: &str) -> Result<ObjectMeta, StorageError> {
            self.pointer_read(uri)?;
            if uri != POINTER_PATH && self.fail_object_heads.load(Ordering::Relaxed) {
                return Err(StorageError::Permanent {
                    uri: uri.into(),
                    source: "HEAD refused by the test".into(),
                });
            }
            self.after_lost_swap(uri).await;
            self.inner.head(uri).await
        }

        async fn get(&self, uri: &str) -> Result<(Bytes, ObjectMeta), StorageError> {
            self.pointer_read(uri)?;
            self.after_lost_swap(uri).await;
            self.read(uri);
            let hook = match uri == POINTER_PATH {
                true => self
                    .fenced_read_hook
                    .lock()
                    .expect("fenced read hook slot")
                    .as_ref()
                    .filter(|(fence, _)| fence.swept_now())
                    .map(|(_, hook)| Arc::clone(hook)),
                false => None,
            };
            if let Some(hook) = hook
                && !self.in_fenced_read_hook.swap(true, Ordering::SeqCst)
            {
                run_on_thread(Box::new(move || hook())).await;
                self.in_fenced_read_hook.store(false, Ordering::SeqCst);
            }
            self.inner.get(uri).await
        }

        async fn get_if_none_match(
            &self,
            uri: &str,
            etag: &str,
        ) -> Result<Option<(Bytes, ObjectMeta)>, StorageError> {
            self.pointer_read(uri)?;
            self.after_lost_swap(uri).await;
            self.inner.get_if_none_match(uri, etag).await
        }

        async fn get_range(&self, uri: &str, range: Range<u64>) -> Result<Bytes, StorageError> {
            self.read(uri);
            self.inner.get_range(uri, range).await
        }

        async fn put_overwrite(&self, uri: &str, bytes: Bytes) -> Result<(), StorageError> {
            self.inner.put_overwrite(uri, bytes).await
        }

        async fn put_atomic(
            &self,
            uri: &str,
            bytes: Bytes,
        ) -> Result<Option<String>, StorageError> {
            self.inner.put_atomic(uri, bytes).await
        }

        async fn put_if_match(
            &self,
            uri: &str,
            bytes: Bytes,
            expected_etag: Option<&str>,
        ) -> Result<Option<String>, StorageError> {
            if uri == POINTER_PATH
                && let Some(hook) = self
                    .lose_swap_hook
                    .lock()
                    .expect("lose swap hook slot")
                    .take()
            {
                *self
                    .after_lost_swap_hook
                    .lock()
                    .expect("after lost swap hook slot") = Some(hook);
                return Err(StorageError::PreconditionFailed { uri: uri.into() });
            }
            if uri == POINTER_PATH && self.stall_next_swap.swap(false, Ordering::Relaxed) {
                self.swap_reached.notify_one();
                self.swap_released.notified().await;
            }
            self.inner.put_if_match(uri, bytes, expected_etag).await
        }

        async fn put_multipart(&self, uri: &str) -> Result<Box<dyn MultipartUpload>, StorageError> {
            self.inner.put_multipart(uri).await
        }

        async fn delete(&self, uri: &str) -> Result<(), StorageError> {
            self.fenced_read_hook
                .lock()
                .expect("fenced read hook slot")
                .take();
            let call = self.delete_calls.fetch_add(1, Ordering::SeqCst) + 1;
            let let_through = self.deletes_let_through.load(Ordering::SeqCst);
            if call > let_through {
                pending::<()>().await;
            }
            let result = self.inner.delete(uri).await;
            if call == let_through {
                self.let_through_deleted.notify_one();
            }
            let deleted = self.deletes.fetch_add(1, Ordering::Relaxed) + 1;
            let hook = {
                let mut slot = self.delete_hook.lock().expect("delete hook slot");
                match slot.as_ref() {
                    Some((after, _)) if *after == deleted => slot.take().map(|(_, hook)| hook),
                    _ => None,
                }
            };
            if let Some(hook) = hook {
                run_on_thread(hook).await;
            }
            result
        }

        async fn list_with_prefix_metadata(
            &self,
            prefix: &str,
        ) -> Result<Vec<(String, ObjectMeta)>, StorageError> {
            self.lists.fetch_add(1, Ordering::Relaxed);
            self.read(prefix);
            self.inner.list_with_prefix_metadata(prefix).await
        }
    }

    /// Run `hook` on a plain thread and wait for it, so it can block on a runtime of its own.
    async fn run_on_thread(hook: Box<dyn FnOnce() + Send>) {
        let (done, finished) = oneshot::channel();
        thread::spawn(move || {
            hook();
            let _ = done.send(());
        });
        finished.await.expect("hook thread");
    }

    fn block_on<F: Future>(future: F) -> F::Output {
        Builder::new_multi_thread()
            .enable_all()
            .build()
            .expect("runtime")
            .block_on(future)
    }

    fn table(storage: &Arc<Hooked>) -> Supertable {
        let storage: Arc<dyn StorageProvider> = Arc::clone(storage) as _;
        Supertable::create(default_supertable_options().with_storage(storage)).expect("create")
    }

    fn commit_title(st: &Supertable, title: &str) {
        let mut writer = st.writer().expect("writer");
        writer.append(&build_title_batch(&[title])).expect("append");
        writer.commit().expect("commit");
    }

    /// [`commit_title`] through a shared append writer, whose commit reserves its layer before
    /// the publish and keeps it across retries.
    fn append_title(st: &Supertable, title: &str) {
        let mut writer = st.append_writer().expect("append writer");
        writer.append(&build_title_batch(&[title])).expect("append");
        writer.commit().expect("commit");
    }

    fn superfile_keys(st: &Supertable) -> Vec<String> {
        st.inner()
            .manifest
            .load_full()
            .get_all_superfiles()
            .iter()
            .map(|entry| entry.storage_path())
            .collect()
    }

    fn exists(dir: &TempDir, key: &str) -> bool {
        dir.path().join(key).exists()
    }

    fn backdate(dir: &TempDir, key: &str) {
        let stamp = SystemTime::now() - BACKDATE;
        File::options()
            .write(true)
            .open(dir.path().join(key))
            .expect("open to backdate")
            .set_times(FileTimes::new().set_accessed(stamp).set_modified(stamp))
            .expect("backdate");
    }

    /// A commit stalled between its upload and its pointer swap. One commit is stuck between
    /// uploading its superfile and swapping the pointer, long enough that its upload is older than
    /// any grace, while the previous commit's deferred sweep runs. A listing sweep takes the upload
    /// for garbage; this sweep deletes only what committed manifests dropped, and waits for the
    /// swap besides (see `ReclaimFence`), so the upload survives and the stuck commit lands on a
    /// file that is still there.
    #[test]
    fn a_commit_stuck_before_its_pointer_swap_keeps_its_upload() {
        let dir = tempdir().expect("tempdir");
        let storage = Hooked::over(dir.path());
        let st = Arc::new(table(&storage));
        commit_title(&st, "alphatoken marker");
        commit_title(&st, "betatoken marker");
        let previous_commit = st.inner().take_superseded();
        assert!(
            !previous_commit.is_empty(),
            "each commit supersedes the list before it"
        );
        let committed = superfile_keys(&st);

        storage.stall_next_swap.store(true, Ordering::Relaxed);
        let stuck = Arc::clone(&st);
        let writer = thread::spawn(move || commit_title(&stuck, "gammatoken marker"));

        let report = block_on(async {
            storage.swap_reached.notified().await;
            let upload = read_dir(dir.path().join("data"))
                .expect("data dir")
                .map(|entry| {
                    format!(
                        "data/{}",
                        entry.expect("entry").file_name().to_string_lossy()
                    )
                })
                .find(|key| !committed.contains(key))
                .expect("the stuck commit uploaded its superfile");
            backdate(&dir, &upload);
            let mut sweep = pin!(reclaim(st.inner(), previous_commit));
            let swept_while_stuck = timeout(FENCE_WAIT, &mut sweep).await.is_ok();
            // Released before any assertion, so a failure cannot leave the commit stuck.
            let survived = exists(&dir, &upload);
            storage.swap_released.notify_one();
            let report = sweep.await.expect("reclaim");
            assert!(!swept_while_stuck, "the sweep waits for the pointer swap");
            assert!(
                survived && exists(&dir, &upload),
                "the stuck commit's upload was deleted: {report:?}"
            );
            report
        });
        writer.join().expect("stuck commit finished");

        for key in superfile_keys(&st) {
            assert!(
                exists(&dir, &key),
                "{key} referenced but missing: {report:?}"
            );
        }
        assert_eq!(superfile_keys(&st).len(), 3, "the stuck commit landed");
    }

    /// A deferred sweep holds its table only weakly through the grace: a table whose last handle
    /// goes meanwhile is freed at once rather than kept whole, readers, manifest and caches, until
    /// the grace ends, and is not swept.
    #[test]
    fn a_pending_sweep_does_not_keep_its_table_alive() {
        let dir = tempdir().expect("tempdir");
        let storage = Hooked::over(dir.path());
        let st = table(&storage);
        commit_title(&st, "alphatoken marker");
        commit_title(&st, "betatoken marker");
        let superseded = st.inner().take_superseded();
        assert!(
            !superseded.is_empty(),
            "each commit supersedes the list before it"
        );
        assert!(
            !superseded.content_keys.is_empty(),
            "a commit replaces blobs"
        );
        let content_keys = superseded.content_keys.iter().map(|(key, _)| key);
        let keys: Vec<String> = superseded
            .keys
            .iter()
            .chain(content_keys)
            .cloned()
            .collect();
        let held = Arc::downgrade(st.inner());

        let sweep = reclaim_after(st.inner(), superseded, Duration::ZERO);
        drop(st);
        assert!(
            held.upgrade().is_none(),
            "the pending sweep kept the table alive"
        );

        block_on(sweep);
        for key in keys {
            assert!(
                exists(&dir, &key),
                "{key} was swept for a table no one holds"
            );
        }
    }

    /// A compaction's inputs, their sidecars, and the manifest list and parts it replaced are
    /// deleted one sweep later, with no LIST; the merged output and the latest list stay.
    #[test]
    fn a_compaction_sweep_deletes_what_it_replaced_without_listing() {
        let dir = tempdir().expect("tempdir");
        let storage = Hooked::over(dir.path());
        let st = table(&storage);
        for i in 0..COMPACTION_INPUTS {
            commit_title(&st, &format!("token{i} marker"));
        }
        let inputs = superfile_keys(&st);
        let _appends = st.inner().take_superseded();
        st.optimize(&OptimizeOptions::compact(CompactionSettings {
            target_superfile_size_mb: 1,
            min_fill_percent: 1,
            ..CompactionSettings::default()
        }))
        .expect("optimize");
        let merged = superfile_keys(&st);
        let dropped: Vec<&String> = inputs.iter().filter(|key| !merged.contains(key)).collect();
        assert!(!dropped.is_empty(), "the compaction merged something");
        let superseded = st.inner().take_superseded();
        let lists_before = storage.lists.load(Ordering::Relaxed);

        let report = block_on(reclaim(st.inner(), superseded)).expect("reclaim");

        assert_eq!(
            storage.lists.load(Ordering::Relaxed),
            lists_before,
            "no LIST"
        );
        for key in dropped {
            assert!(!exists(&dir, key), "{key} survived: {report:?}");
        }
        for key in &merged {
            assert!(exists(&dir, key), "{key} was deleted: {report:?}");
        }
        let latest = manifest_uri(st.inner().manifest.load_full().get_manifest_id());
        assert!(exists(&dir, &latest), "the latest list was deleted");
        assert_eq!(report.failed, 0, "{report:?}");
    }

    /// A content-addressed blob can be published again under the same name, so one the latest
    /// manifest names is kept even though a commit recorded it as replaced.
    #[test]
    fn a_superseded_key_the_latest_manifest_names_is_kept() {
        let dir = tempdir().expect("tempdir");
        let storage = Hooked::over(dir.path());
        let st = table(&storage);
        commit_title(&st, "alphatoken marker");
        let latest_blob = st
            .inner()
            .manifest
            .load_full()
            .term_index_ref()
            .expect("the table has a term index")
            .uri
            .clone();

        let report = block_on(reclaim(
            st.inner(),
            Superseded {
                keys: vec![latest_blob.clone()],
                ..Superseded::default()
            },
        ))
        .expect("reclaim");

        assert_eq!(report.still_referenced, 1, "{report:?}");
        assert!(
            exists(&dir, &latest_blob),
            "the latest term-index root was deleted"
        );
    }

    /// A sweep that cannot re-read the pointer cannot verify anything, so it deletes nothing and
    /// puts the keys back for the next sweep instead of leaving them for the daily one.
    #[test]
    fn a_sweep_that_cannot_read_the_pointer_deletes_nothing_and_keeps_the_keys() {
        let dir = tempdir().expect("tempdir");
        let storage = Hooked::over(dir.path());
        let st = table(&storage);
        commit_title(&st, "alphatoken marker");
        commit_title(&st, "betatoken marker");
        let superseded = st.inner().take_superseded();
        let previous_list = superseded.keys.clone();
        let previous_content = superseded.content_keys.clone();
        assert!(!previous_content.is_empty(), "a commit replaces blobs");
        storage.fail_pointer_reads.store(true, Ordering::Relaxed);

        let result = block_on(reclaim(st.inner(), superseded));

        assert!(result.is_err(), "the sweep must abort: {result:?}");
        for key in previous_list
            .iter()
            .chain(previous_content.iter().map(|(key, _)| key))
        {
            assert!(
                exists(&dir, key),
                "{key} deleted without a verified pointer"
            );
        }
        let held = st.inner().take_superseded();
        assert_eq!(held.keys, previous_list, "the keys wait for the next sweep");
        assert_eq!(
            held.content_keys.into_iter().collect::<HashMap<_, _>>(),
            previous_content.into_iter().collect::<HashMap<_, _>>(),
            "with the times they were dropped at"
        );
    }

    /// The slices already listed for a sweep that cannot read the pointer are kept too, and wait for
    /// the next sweep with the times they were dropped at.
    #[test]
    fn a_sweep_that_cannot_read_the_pointer_keeps_the_listed_slices() {
        let dir = tempdir().expect("tempdir");
        let storage = Hooked::over(dir.path());
        let (st, _, mut superseded) = replaced_term_index(&storage);
        block_on(superseded.list_dropped_slices(st.inner(), storage.as_ref()));
        let listed: HashMap<_, _> = superseded.slices.iter().cloned().collect();
        assert!(!listed.is_empty(), "the optimize dropped slices");
        storage.fail_pointer_reads.store(true, Ordering::Relaxed);

        let result = block_on(reclaim(st.inner(), superseded));

        assert!(result.is_err(), "the sweep must abort: {result:?}");
        for slice in listed.keys() {
            assert!(
                exists(&dir, slice),
                "{slice} deleted without a verified pointer"
            );
        }
        let held = st.inner().take_superseded().slices;
        assert_eq!(held.into_iter().collect::<HashMap<_, _>>(), listed);
    }

    /// Another process drops and deletes a replaced root's objects, then uploads the same content
    /// again for a commit of its own. This handle's sweep of the same names runs before that commit
    /// swaps the pointer, so no manifest names them yet: it keeps them, as their copies are newer
    /// than its drop, and the commit lands on objects that are there.
    #[test]
    fn a_copy_another_handle_uploaded_again_is_kept() {
        let dir = tempdir().expect("tempdir");
        let storage = Hooked::over(dir.path());
        let (st, replaced, mut superseded) = replaced_term_index(&storage);
        let dropped_at = SystemTime::now() - BACKDATE;
        for (_, at) in &mut superseded.content_keys {
            *at = dropped_at;
        }
        for root in &mut superseded.term_index_roots {
            root.replaced_at = dropped_at;
        }
        let publisher = Supertable::open(
            default_supertable_options()
                .with_storage(Arc::clone(&storage) as Arc<dyn StorageProvider>),
        )
        .expect("open publisher");
        block_on(async {
            let mut objects = term_index_slices(storage.as_ref(), &replaced)
                .await
                .expect("replaced slices");
            objects.push(replaced.uri.clone());
            for uri in objects {
                let (bytes, _) = storage.get(&uri).await.expect("read");
                storage.delete(&uri).await.expect("delete");
                put_content_addressed(storage.as_ref(), |_| uri, bytes)
                    .await
                    .expect("upload again");
            }
        });

        let report = block_on(reclaim(st.inner(), superseded)).expect("reclaim");
        republish(&publisher, &replaced);

        assert!(report.uploaded_again > 0, "{report:?}");
        assert!(
            latest_term_index_is_whole(&publisher, &storage, &dir),
            "the sweep deleted a copy uploaded after its drop: {report:?}"
        );
    }

    /// A slice the next root still names was not dropped by the commit that replaced the root before
    /// it. A later commit that does drop it starts its grace, so the first commit's sweep, already
    /// due, leaves it alone, and the later one deletes it.
    #[test]
    fn a_slice_is_deleted_only_by_the_sweep_of_the_commit_that_dropped_it() {
        let dir = tempdir().expect("tempdir");
        let storage = Hooked::over(dir.path());
        let st = table(&storage);
        let slices_now = |st: &Supertable| -> HashSet<String> {
            let latest = st.inner().manifest.load_full();
            let root = latest.term_index_ref().expect("a term index").clone();
            block_on(term_index_slices(storage.as_ref(), &root))
                .expect("slices")
                .into_iter()
                .collect()
        };
        commit_title(&st, "alphatoken marker");
        st.inner().take_superseded();
        let first = slices_now(&st);
        commit_title(&st, "betatoken marker");
        let mut append = st.inner().take_superseded();
        let carried: Vec<String> = first.intersection(&slices_now(&st)).cloned().collect();
        assert!(!carried.is_empty(), "the append carries the first layer");
        // As the deferred sweep does, before its grace.
        block_on(append.list_dropped_slices(st.inner(), storage.as_ref()));
        for i in 0..COMPACTION_INPUTS {
            commit_title(&st, &format!("token{i} marker"));
        }
        st.optimize(&OptimizeOptions::compact(CompactionSettings {
            target_superfile_size_mb: 1,
            min_fill_percent: 1,
            ..CompactionSettings::default()
        }))
        .expect("optimize");
        let later = st.inner().take_superseded();
        let live = slices_now(&st);
        assert!(
            carried.iter().all(|slice| !live.contains(slice)),
            "a later commit dropped the first layer"
        );

        block_on(reclaim(st.inner(), append)).expect("the append's sweep");
        for slice in &carried {
            assert!(exists(&dir, slice), "{slice} deleted before its own grace");
        }

        block_on(reclaim(st.inner(), later)).expect("the later sweep");
        for slice in &carried {
            assert!(!exists(&dir, slice), "{slice} outlived its own sweep");
        }
    }

    /// The deferred sweep lists the slices before its grace. A slice that a commit drops during the
    /// grace is not on that list, so it is not deleted when the grace ends.
    #[test]
    fn a_slice_dropped_during_the_grace_outlives_it() {
        let dir = tempdir().expect("tempdir");
        let storage = Hooked::over(dir.path());
        let st = table(&storage);
        let root_now = |st: &Supertable| -> RoutingRef {
            let latest = st.inner().manifest.load_full();
            latest.term_index_ref().expect("a term index").clone()
        };
        let slices_of = |root: &RoutingRef| -> HashSet<String> {
            block_on(term_index_slices(storage.as_ref(), root))
                .expect("slices")
                .into_iter()
                .collect()
        };
        commit_title(&st, "alphatoken marker");
        st.inner().take_superseded();
        let first = root_now(&st);
        commit_title(&st, "betatoken marker");
        let append = st.inner().take_superseded();
        let carried: Vec<String> = slices_of(&first)
            .intersection(&slices_of(&root_now(&st)))
            .cloned()
            .collect();
        assert!(!carried.is_empty(), "the append carries the first layer");

        // The clock is paused, so the sweep's requests end before any of the grace passes.
        let clock = Builder::new_current_thread()
            .enable_all()
            .start_paused(true)
            .build()
            .expect("runtime");
        let mut sweep = Box::pin(reclaim_after(st.inner(), append, SWEEP_GRACE));
        let ended = clock.block_on(async { timeout(SWEEP_GRACE / 2, &mut sweep).await.is_ok() });
        assert!(!ended, "the sweep waits its grace");
        for i in 0..COMPACTION_INPUTS {
            commit_title(&st, &format!("token{i} marker"));
        }
        st.optimize(&OptimizeOptions::compact(CompactionSettings {
            target_superfile_size_mb: 1,
            min_fill_percent: 1,
            ..CompactionSettings::default()
        }))
        .expect("optimize");
        let live = slices_of(&root_now(&st));
        assert!(
            carried.iter().all(|slice| !live.contains(slice)),
            "a commit dropped the first layer during the grace"
        );
        clock.block_on(sweep);

        assert!(!exists(&dir, &first.uri), "the sweep ran");
        for slice in &carried {
            assert!(exists(&dir, slice), "{slice} deleted before its own grace");
        }
    }

    /// Another process can replace a root, and delete it, before this handle sweeps what its own
    /// commits replaced. The slices they dropped are still found and deleted.
    #[test]
    fn dropped_slices_are_deleted_though_the_next_root_is_gone() {
        let dir = tempdir().expect("tempdir");
        let storage = Hooked::over(dir.path());
        let (st, replaced, superseded) = replaced_term_index(&storage);
        let next = st.inner().manifest.load_full();
        let next = next.term_index_ref().expect("a term index");
        let slices_of = |root: &RoutingRef| -> HashSet<String> {
            block_on(term_index_slices(storage.as_ref(), root))
                .expect("slices")
                .into_iter()
                .collect()
        };
        let named = slices_of(&replaced);
        let other = Supertable::open(
            default_supertable_options()
                .with_storage(Arc::clone(&storage) as Arc<dyn StorageProvider>),
        )
        .expect("open");
        commit_title(&other, "gammatoken marker");
        let latest = other.inner().manifest.load_full();
        let live = slices_of(latest.term_index_ref().expect("a term index"));
        block_on(storage.inner.delete(&next.uri)).expect("the other process's sweep");

        block_on(reclaim(st.inner(), superseded)).expect("reclaim");

        let dropped: Vec<&String> = named.difference(&live).collect();
        assert!(!dropped.is_empty(), "the optimize dropped slices");
        for slice in dropped {
            assert!(!exists(&dir, slice), "{slice} was left behind");
        }
        for slice in &live {
            assert!(exists(&dir, slice), "{slice} is live");
        }
    }

    /// An object whose upload time cannot be read may be one uploaded again, so it is kept and left
    /// to the listing sweep.
    #[test]
    fn an_object_that_cannot_be_checked_is_kept() {
        let dir = tempdir().expect("tempdir");
        let storage = Hooked::over(dir.path());
        let (st, replaced, superseded) = replaced_term_index(&storage);
        storage.fail_object_heads.store(true, Ordering::Relaxed);

        let report = block_on(reclaim(st.inner(), superseded)).expect("reclaim");

        assert!(report.failed > 0, "{report:?}");
        assert!(exists(&dir, &replaced.uri), "{report:?}");
    }

    /// A delete that gets no answer is given up, so it cannot land minutes after the check that
    /// allowed it.
    #[tokio::test(start_paused = true)]
    async fn a_delete_without_an_answer_is_given_up() {
        let dir = tempdir().expect("tempdir");
        let storage = Hooked::over(dir.path());
        let key = "term-index/slice-old.bin";
        storage
            .put_atomic(key, Bytes::from_static(b"old"))
            .await
            .expect("put");
        backdate(&dir, key);
        storage.stall_deletes_after(0);

        let removed = delete_dropped(storage.as_ref(), key, SystemTime::now()).await;

        assert_eq!(storage.delete_calls.load(Ordering::SeqCst), 1);
        assert!(
            matches!(removed, Err(StorageError::TransientExhausted { .. })),
            "{removed:?}"
        );
    }

    /// A name dropped twice was named again in between, so its copy may be newer than the first
    /// drop and still be garbage: the last drop decides.
    #[test]
    fn a_name_dropped_twice_goes_by_its_last_drop() {
        let last = SystemTime::now();
        let first = last - BACKDATE;
        let mut dropped_at = HashMap::new();

        keep_last_drop(
            &mut dropped_at,
            [("a", first), ("a", last), ("b", last), ("b", first)]
                .map(|(key, at)| (key.to_owned(), at)),
        );

        assert_eq!(dropped_at["a"], last);
        assert_eq!(dropped_at["b"], last);
    }

    /// A commit that loses the pointer race and retries records what its winning attempt
    /// replaced, never what its losing attempt would have.
    #[test]
    fn a_retried_commit_records_only_its_winning_attempt() {
        let dir = tempdir().expect("tempdir");
        let storage = Hooked::over(dir.path());
        let st = table(&storage);
        commit_title(&st, "alphatoken marker");
        let stale_id = st.inner().manifest.load_full().get_manifest_id();
        let other = Supertable::open(
            default_supertable_options()
                .with_storage(Arc::clone(&storage) as Arc<dyn StorageProvider>),
        )
        .expect("open");
        commit_title(&other, "betatoken marker");
        let winning_base_id = other.inner().manifest.load_full().get_manifest_id();
        let _ = st.inner().take_superseded();

        // `st` still holds the manifest `other` already replaced: its first attempt loses.
        commit_title(&st, "gammatoken marker");
        let recorded = st.inner().take_superseded();

        assert!(
            recorded.keys.contains(&manifest_uri(winning_base_id)),
            "the winning attempt's base list is recorded: {recorded:?}"
        );
        assert!(
            !recorded.keys.contains(&manifest_uri(stale_id)),
            "the losing attempt's base list is recorded: {recorded:?}"
        );
    }

    /// A handle whose commits never schedule a sweep stops recording at the cap instead of
    /// growing without bound; what it skips is left to the listing sweep.
    #[test]
    fn recording_stops_at_the_cap() {
        let dir = tempdir().expect("tempdir");
        let storage = Hooked::over(dir.path());
        let st = table(&storage);
        commit_title(&st, "alphatoken marker");
        let _ = st.inner().take_superseded();
        *st.inner().superseded.lock().expect("pending") = Superseded {
            keys: vec![String::new(); MAX_PENDING_SUPERSEDED],
            ..Superseded::default()
        };

        commit_title(&st, "betatoken marker");

        assert_eq!(
            st.inner().take_superseded().len(),
            MAX_PENDING_SUPERSEDED,
            "a commit past the cap is not recorded"
        );
    }

    /// Commit a list-only stamp of `graph` as the resident vector-index blob, the way a drain
    /// batch stamps the graph it built.
    async fn stamp_graph(st: &Supertable, graph: &RoutingRef) {
        let inner = st.inner();
        let storage = inner.options.storage.clone().expect("storage-backed table");
        let committed = persist_commit_async(
            inner,
            storage,
            Vec::new(),
            &[],
            Vec::new(),
            Vec::new(),
            CommitListMetadata {
                graph_ref: Some(Some(graph.clone())),
                ..CommitListMetadata::empty()
            },
            Vec::new(),
        )
        .await
        .expect("stamp");
        inner.manifest.store(committed);
    }

    fn graph_ref(name: &str) -> RoutingRef {
        RoutingRef {
            uri: format!("graphs/{name}"),
            content_hash: ContentHash::of(name.as_bytes()),
        }
    }

    /// A commit's stamps already name its own new refs, so what it replaced must be measured from
    /// the committed manifest before them: the graph a drain batch replaces is recorded, the one it
    /// stamps is not.
    #[test]
    fn a_stamped_commit_records_the_blob_its_stamp_replaced() {
        let dir = tempdir().expect("tempdir");
        let storage = Hooked::over(dir.path());
        let st = table(&storage);
        commit_title(&st, "alphatoken marker");
        let (first, second) = (graph_ref("first"), graph_ref("second"));
        block_on(stamp_graph(&st, &first));
        let _ = st.inner().take_superseded();

        block_on(stamp_graph(&st, &second));
        let recorded = st.inner().take_superseded();

        assert!(
            recorded
                .content_keys
                .iter()
                .any(|(key, _)| *key == first.uri),
            "the replaced graph: {recorded:?}"
        );
        assert!(
            !recorded
                .content_keys
                .iter()
                .any(|(key, _)| *key == second.uri),
            "the stamped graph: {recorded:?}"
        );
    }

    /// Rebuilding the term index (which `optimize` does after compaction) leaves every old slice
    /// unreferenced at once. The sweep reads each replaced root, so after it the only term-index
    /// objects left are the latest root and the slices it names.
    #[test]
    fn an_optimize_that_rebuilds_the_term_index_leaves_only_the_live_slices() {
        let dir = tempdir().expect("tempdir");
        let storage = Hooked::over(dir.path());
        let st = table(&storage);
        for i in 0..COMPACTION_INPUTS {
            commit_title(&st, &format!("token{i} marker"));
        }
        st.optimize(&OptimizeOptions::compact(CompactionSettings {
            target_superfile_size_mb: 1,
            min_fill_percent: 1,
            ..CompactionSettings::default()
        }))
        .expect("optimize");
        let superseded = st.inner().take_superseded();
        assert!(
            !superseded.term_index_roots.is_empty(),
            "the optimize replaced the term-index root"
        );

        block_on(reclaim(st.inner(), superseded)).expect("reclaim");

        let latest = st.inner().manifest.load_full();
        let root = latest
            .term_index_ref()
            .expect("the table has a term index")
            .clone();
        let mut live: HashSet<String> = block_on(term_index_slices(storage.as_ref(), &root))
            .expect("slices")
            .into_iter()
            .collect();
        live.insert(root.uri);
        let left = block_on(storage.list_with_prefix(TERM_INDEX_STORAGE_PREFIX)).expect("list");
        for key in left {
            assert!(
                live.contains(&key),
                "{key} outlived the sweep but the latest root does not name it"
            );
        }
    }

    /// A table whose term-index root an optimize replaced, as `an_optimize_..._live_slices` builds
    /// it, with the root it replaced and what the optimize dropped, not yet swept. The replaced
    /// root names slices the new one does not, which is what the sweep deletes.
    fn replaced_term_index(storage: &Arc<Hooked>) -> (Arc<Supertable>, RoutingRef, Superseded) {
        let st = Arc::new(table(storage));
        for i in 0..COMPACTION_INPUTS {
            commit_title(&st, &format!("token{i} marker"));
        }
        st.inner().take_superseded();
        let replaced = st
            .inner()
            .manifest
            .load_full()
            .term_index_ref()
            .expect("the table has a term index")
            .clone();
        st.optimize(&OptimizeOptions::compact(CompactionSettings {
            target_superfile_size_mb: 1,
            min_fill_percent: 1,
            ..CompactionSettings::default()
        }))
        .expect("optimize");
        let superseded = st.inner().take_superseded();
        let latest = st.inner().manifest.load_full();
        let latest_root = latest.term_index_ref().expect("a rebuilt index").clone();
        assert_ne!(
            latest_root.uri, replaced.uri,
            "the optimize replaced the root"
        );
        let kept: HashSet<String> = block_on(term_index_slices(storage.as_ref(), &latest_root))
            .expect("latest slices")
            .into_iter()
            .collect();
        let dropped = block_on(term_index_slices(storage.as_ref(), &replaced))
            .expect("replaced slices")
            .into_iter()
            .filter(|slice| !kept.contains(slice))
            .count();
        assert!(
            dropped > 0,
            "the replaced root names slices the new one does not"
        );
        (st, replaced, superseded)
    }

    /// Publish a successor that names `root` again, through `inner`'s stamp path, after
    /// `before_publish` runs. It keeps across its retries what it put, as a rebuild that cut the
    /// same bytes keeps its layer: the root and every object it names are put by the first
    /// attempt, found stored, and put again only after an attempt a sweep gave up.
    async fn republish_root(
        inner: &SupertableInner,
        root: &RoutingRef,
        before_publish: impl Fn() -> BoxedWait,
    ) -> Result<(), BuildError> {
        let storage = inner.options.storage.clone().expect("storage");
        let objects: Vec<String> = iter::once(root.uri.clone())
            .chain(
                term_index_slices(storage.as_ref(), root)
                    .await
                    .expect("root objects"),
            )
            .collect();
        let mut kept = Vec::with_capacity(objects.len());
        for uri in objects {
            let (bytes, _) = storage.get(&uri).await.map_err(CommitError::from)?;
            kept.push((uri, bytes));
        }
        let kept = Arc::new(kept);
        let first = AtomicBool::new(true);
        stamp_with_retries(inner, &storage, "republished root", |old, swept| {
            let (storage, wait, kept) = (Arc::clone(&storage), before_publish(), Arc::clone(&kept));
            let put = first.swap(false, Ordering::SeqCst) || swept == Swept::Deleted;
            async move {
                if put {
                    for (uri, bytes) in kept.iter() {
                        let stored =
                            put_content_addressed(storage.as_ref(), |_| uri.clone(), bytes.clone())
                                .await
                                .map_err(CommitError::from)?;
                        assert_eq!(&stored.uri, uri);
                    }
                }
                wait.await;
                Ok(Some(old.with_term_index(root.clone(), false)))
            }
        })
        .await
    }

    /// What a republish waits on before it returns its manifest.
    type BoxedWait = Pin<Box<dyn Future<Output = ()> + Send>>;

    /// Whether the root the latest manifest names, and every slice and tier object it names, are
    /// stored: whether reads through the manifest can use its term index.
    fn latest_term_index_is_whole(st: &Supertable, storage: &Arc<Hooked>, dir: &TempDir) -> bool {
        let latest = st.inner().manifest.load_full();
        let Some(root) = latest.term_index_ref() else {
            return true;
        };
        exists(dir, &root.uri)
            && block_on(term_index_slices(storage.as_ref(), root))
                .expect("the root loads")
                .iter()
                .all(|object| exists(dir, object))
    }

    /// A rebuild that cuts a term-index root an optimize replaced publishes it again while the
    /// optimize's sweep runs, its swap held up. The sweep waits for the swap and then keeps the
    /// root and its slices, which the manifest it publishes names: without the fence, the sweep
    /// read the manifest before it and deleted them, and every read through the index failed.
    #[test]
    fn a_root_published_again_while_the_sweep_runs_keeps_its_slices() {
        let dir = tempdir().expect("tempdir");
        let storage = Hooked::over(dir.path());
        let (st, replaced, superseded) = replaced_term_index(&storage);

        storage.stall_next_swap.store(true, Ordering::Relaxed);
        let publisher = Arc::clone(&st);
        let root = replaced.clone();
        let republish = thread::spawn(move || {
            publisher.block_on_query(republish_root(publisher.inner(), &root, || {
                Box::pin(async {})
            }))
        });
        let (swept_while_stuck, report) = block_on(async {
            storage.swap_reached.notified().await;
            let mut sweep = pin!(reclaim(st.inner(), superseded));
            let swept_while_stuck = timeout(FENCE_WAIT, &mut sweep).await.is_ok();
            storage.swap_released.notify_one();
            (swept_while_stuck, sweep.await.expect("reclaim"))
        });
        republish
            .join()
            .expect("republish thread")
            .expect("republished");

        assert!(!swept_while_stuck, "the sweep waits for the pointer swap");
        let latest = st.inner().manifest.load_full();
        assert_eq!(latest.term_index_ref(), Some(&replaced));
        assert!(
            latest_term_index_is_whole(&st, &storage, &dir),
            "the published root names objects the sweep deleted: {report:?}"
        );
    }

    /// A commit that lands after the listing sweep's first batch is picked up by the next batch's
    /// re-check, so the replaced term-index root it publishes is kept with its slices. The filler
    /// objects make the sweep run two batches; without the re-check the second batch deletes the
    /// root and its slices, and every read through the new manifest fails.
    #[test]
    fn a_commit_landing_between_batches_keeps_the_objects_it_names() {
        commit_between_batches_keeps_what_it_names(FILLER_OBJECTS);
    }

    /// As above, with a batch of filler checked against the commit before the batch holding the
    /// root and slices: that batch is checked against it too, though the batch before it already
    /// was.
    #[test]
    fn every_batch_after_a_commit_is_checked_against_it() {
        commit_between_batches_keeps_what_it_names(FILLER_OBJECTS + RECLAIM_GATE_BATCH);
    }

    /// Sweep a table with `filler` orphans listed ahead of a replaced term-index root and its
    /// slices, and publish that root once the first batch is deleted.
    fn commit_between_batches_keeps_what_it_names(filler: usize) {
        let dir = tempdir().expect("tempdir");
        let storage = Hooked::over(dir.path());
        let (st, replaced, _superseded) = replaced_term_index(&storage);
        let replaced_slices =
            block_on(term_index_slices(storage.as_ref(), &replaced)).expect("replaced root slices");
        backdate(&dir, &replaced.uri);
        for object in &replaced_slices {
            backdate(&dir, object);
        }

        // The sweep lists `manifest-parts` before the term-index prefix, so these fill the first
        // batch and leave the root and its slices for the next one.
        let filler_dir = dir.path().join(MANIFEST_PARTS_DIR);
        create_dir_all(&filler_dir).expect("filler dir");
        for i in 0..filler {
            let key = format!("{MANIFEST_PARTS_DIR}/filler-{i:04}");
            write(dir.path().join(&key), b"orphan").expect("plant filler");
            backdate(&dir, &key);
        }

        let publisher = Arc::new(
            Supertable::open(
                default_supertable_options()
                    .with_storage(Arc::clone(&storage) as Arc<dyn StorageProvider>),
            )
            .expect("open publisher"),
        );
        let hook_publisher = Arc::clone(&publisher);
        let hook_root = replaced.clone();
        let (hook_storage, fence) = (Arc::clone(&storage), Arc::clone(&st.inner().reclaim_fence));
        storage.run_after_deletes(
            RECLAIM_GATE_BATCH,
            Box::new(move || {
                hook_publisher
                    .block_on_query(republish_root(hook_publisher.inner(), &hook_root, || {
                        Box::pin(async {})
                    }))
                    .expect("republish the replaced root");
                // From here on only the sweep reads.
                hook_storage.record_reads_under(fence);
            }),
        );

        let report =
            block_on(gc_storage_sweep_for_inner(st.inner(), Duration::ZERO)).expect("sweep");

        assert!(
            report.objects_deleted > RECLAIM_GATE_BATCH as u64,
            "the sweep ran more than one batch: {report:?}"
        );
        let latest = st.inner().manifest.load_full();
        assert_eq!(
            latest.term_index_ref(),
            Some(&replaced),
            "the commit landed mid-sweep"
        );
        assert!(
            latest_term_index_is_whole(&st, &storage, &dir),
            "the batch after the publish deleted an object its manifest names: {report:?}"
        );
        // Checking the batch against the commit read the new list and root, but outside the
        // fence, so the commits after it did not wait on that: under it, the sweep read only the
        // pointer.
        assert_eq!(
            *storage
                .read_under_fence
                .lock()
                .expect("reads under the fence"),
            Vec::<String>::new(),
            "the sweep read under the fence"
        );
    }

    /// A commit landing after a batch was checked and before its read of the pointer under the
    /// fence sends the batch back: the pointer names a manifest the check did not read. The batch
    /// is checked against it outside the fence, so it keeps the root and slices the commit names,
    /// and under the fence nothing but the pointer is read. Without comparing the pointer, the
    /// batch deleted them.
    #[test]
    fn a_commit_landing_between_a_batch_check_and_its_fenced_read_sends_the_batch_back() {
        let dir = tempdir().expect("tempdir");
        let storage = Hooked::over(dir.path());
        let (st, replaced, publisher) = raced_sweep_fixture(&dir, &storage);

        let fenced_reads = Arc::new(AtomicUsize::new(0));
        let (hook_reads, hook_root) = (Arc::clone(&fenced_reads), replaced.clone());
        storage.run_before_fenced_pointer_reads(
            Arc::clone(&st.inner().reclaim_fence),
            Arc::new(move || {
                if hook_reads.fetch_add(1, Ordering::SeqCst) == 0 {
                    republish(&publisher, &hook_root);
                }
            }),
        );
        storage.record_reads_under(Arc::clone(&st.inner().reclaim_fence));

        let report =
            block_on(gc_storage_sweep_for_inner(st.inner(), Duration::ZERO)).expect("sweep");

        assert_root_survived(&st, &storage, &dir, &replaced, &report);
        assert_eq!(
            fenced_reads.load(Ordering::SeqCst),
            2,
            "the batch read the pointer under the fence, was sent back, and read it again: \
             {report:?}"
        );
        assert_eq!(
            *storage
                .read_under_fence
                .lock()
                .expect("reads under the fence"),
            Vec::<String>::new(),
            "the batch was checked again outside the fence, not under it"
        );
    }

    /// A sweep dropped while its batch deletes, as a cancelled `gc` is, has already recorded the
    /// batch: a publish whose ticket predates it sees every object the batch deleted. Recorded
    /// only once the deletes returned, the batch went with the dropped sweep, and that publish
    /// could name an object it took. The drop also forgets the batch's term-index objects from
    /// those the handle found stored, which maintenance trusts over asking storage, and keeps the
    /// rest.
    #[test]
    fn a_sweep_dropped_mid_batch_has_recorded_what_it_deleted() {
        let dir = tempdir().expect("tempdir");
        let storage = Hooked::over(dir.path());
        let (st, _replaced, _publisher) = raced_sweep_fixture(&dir, &storage);
        let ticket = st.inner().reclaim_fence.ticket();
        let stored = || -> HashSet<String> {
            block_on(storage.list_with_prefix(""))
                .expect("list")
                .into_iter()
                .collect()
        };
        let before = stored();
        // Every slice and tier object stored is recorded as found stored, beside one no sweep
        // deletes.
        let found: HashMap<String, ContentHash> = before
            .iter()
            .filter(|uri| uri.starts_with(TERM_INDEX_STORAGE_PREFIX))
            .map(|uri| {
                let bytes = read(dir.path().join(uri)).expect("read a term-index object");
                (uri.clone(), ContentHash::of(&bytes))
            })
            .filter(|(uri, hash)| slice_uri(hash) == *uri || tier_uri(hash) == *uri)
            .collect();
        let kept = ContentHash::of(b"found stored, and no sweep deletes it");
        st.inner()
            .term_index_objects_seen
            .lock()
            .expect("seen")
            .extend(found.values().copied().chain([kept]));
        storage.stall_deletes_after(1);

        let dropped = block_on(async {
            select! {
                biased;
                () = storage.let_through_deleted.notified() => true,
                _ = gc_storage_sweep_for_inner(st.inner(), Duration::ZERO) => false,
            }
        });

        assert!(
            dropped,
            "the sweep was dropped while its batch was deleting"
        );
        let deleted: HashSet<String> = before.difference(&stored()).cloned().collect();
        assert!(
            !deleted.is_empty(),
            "a delete ran before the sweep was dropped"
        );
        let seen_by_ticket: HashSet<String> = ticket
            .deleted_since()
            .iter()
            .flat_map(|(_, keys)| keys.iter().cloned())
            .collect();
        assert!(
            deleted.is_subset(&seen_by_ticket),
            "deleted {deleted:?}, but a ticket open before the sweep sees {seen_by_ticket:?}"
        );
        let seen = st
            .inner()
            .term_index_objects_seen
            .lock()
            .expect("seen")
            .clone();
        let batch_objects: Vec<&ContentHash> = seen_by_ticket
            .iter()
            .filter_map(|uri| found.get(uri))
            .collect();
        assert!(
            !batch_objects.is_empty(),
            "the batch held slices or tier objects"
        );
        assert!(
            batch_objects.iter().all(|hash| !seen.contains(*hash)),
            "the dropped sweep forgot the batch's term-index objects found stored"
        );
        assert!(
            seen.contains(&kept),
            "an object no sweep deleted is still trusted"
        );
    }

    /// An object this handle's sweep deleted that another handle's commit names again is
    /// inherited by every commit built on that one: this handle's commit, retrying after a lost
    /// swap onto the other's, is given up once and then lands, as it would without the fence,
    /// rather than being given up on each retry until it fails.
    #[test]
    fn a_commit_on_a_manifest_naming_an_object_this_handle_swept_lands() {
        let dir = tempdir().expect("tempdir");
        let storage = Hooked::over(dir.path());
        let st = Arc::new(table(&storage));
        commit_title(&st, "alpha");
        let other = Supertable::open(
            default_supertable_options()
                .with_storage(Arc::clone(&storage) as Arc<dyn StorageProvider>),
        )
        .expect("open the other handle");
        let root = st
            .inner()
            .manifest
            .load_full()
            .term_index_ref()
            .expect("the commit published a term index")
            .clone();
        let slice = block_on(term_index_slices(storage.as_ref(), &root))
            .expect("slices")
            .into_iter()
            .next()
            .expect("a term-index slice");

        let (sweeper, fence, hook_slice) = (
            Arc::clone(&storage),
            Arc::clone(&st.inner().reclaim_fence),
            slice.clone(),
        );
        storage.run_after_a_lost_swap(Box::new(move || {
            block_on(async {
                let mut sweeping = fence.sweep().await;
                sweeping.deleting(Arc::new(HashSet::from([hook_slice.clone()])));
                sweeper.delete(&hook_slice).await.expect("sweep the slice");
            });
            commit_title(&other, "bravo");
        }));
        commit_title(&st, "charlie");

        let latest = st.inner().manifest.load_full();
        assert_eq!(
            latest.get_all_superfiles().len(),
            3,
            "this handle's commit landed on the other's"
        );
        let named = block_on(term_index_slices(
            storage.as_ref(),
            latest.term_index_ref().expect("a term index"),
        ))
        .expect("slices");
        assert!(
            named.contains(&slice) && !exists(&dir, &slice),
            "the commit named the swept slice it inherited"
        );
    }

    /// The check before a publish reads the base's term-index root only to decide on a swept
    /// object the new root names: whether it is one the base names too, which gives the attempt
    /// up once and then lands. A root kept from the base is read like a new one until then.
    #[test]
    fn a_publish_reads_the_base_root_only_for_a_swept_object_the_new_root_names() {
        let dir = tempdir().expect("tempdir");
        let storage = Hooked::over(dir.path());
        let st = table(&storage);
        commit_title(&st, "alpha");
        let base = st.inner().manifest.load_full();
        commit_title(&st, "bravo");
        let manifest = st.inner().manifest.load_full();
        let base_root = base.term_index_ref().expect("the base's root").clone();
        let root = manifest.term_index_ref().expect("the new root").clone();
        assert_ne!(base_root.uri, root.uri, "the commit wrote a new root");
        let base_slices: HashSet<String> =
            block_on(term_index_slices(storage.as_ref(), &base_root))
                .expect("the base's slices")
                .into_iter()
                .collect();
        let kept = block_on(term_index_slices(storage.as_ref(), &root))
            .expect("slices")
            .into_iter()
            .find(|slice| base_slices.contains(slice))
            .expect("the new root keeps a slice of the base's");
        let fence = Arc::new(ReclaimFence::default());
        let ticket = fence.ticket();
        let publish = |base: &ManifestSnapshot| {
            block_on(
                ticket.publish(storage.as_ref(), base, &manifest, &[], async {
                    Ok::<_, CommitError>(())
                }),
            )
        };

        let unnamed = format!("{TERM_INDEX_STORAGE_PREFIX}unnamed");
        block_on(fence.sweep()).deleting(Arc::new(HashSet::from([unnamed])));
        let (root_reads, base_root_reads) = (
            storage.reads_of(&root.uri),
            storage.reads_of(&base_root.uri),
        );
        publish(manifest.as_ref()).expect("the base's root kept whole");
        assert_eq!(
            storage.reads_of(&root.uri),
            root_reads + 1,
            "a root the base names is read like a new one"
        );
        publish(base.as_ref()).expect("a root naming no swept object");
        assert_eq!(
            storage.reads_of(&base_root.uri),
            base_root_reads,
            "the base's root is not read for a root that names no swept object"
        );

        block_on(fence.sweep()).deleting(Arc::new(HashSet::from([kept.clone()])));
        block_on(storage.delete(&kept)).expect("sweep the kept slice");
        assert!(
            matches!(publish(base.as_ref()), Err(CommitError::SweptObject { ref uri }) if *uri == kept),
            "a swept slice the base's root names gives the attempt up once"
        );
        publish(base.as_ref()).expect("then it lands as without the fence");
        assert_eq!(
            storage.reads_of(&base_root.uri),
            base_root_reads + 2,
            "the base's root is read once per attempt that names the swept slice"
        );
    }

    /// A pointer naming a lower id than the one the sweep checked is a table dropped and created
    /// again, its ids counted from the start: the handle refreshes only forward, so a check would
    /// keep running against the dropped table's manifest. The sweep stops instead; sending the
    /// batch back to be checked deleted the root and slices once the checks ran out.
    #[test]
    fn a_pointer_naming_a_lower_id_stops_the_sweep() {
        let dir = tempdir().expect("tempdir");
        let storage = Hooked::over(dir.path());
        let (st, replaced, _publisher) = raced_sweep_fixture(&dir, &storage);
        let pointer_path = dir.path().join(POINTER_PATH);
        let rewritten = AtomicBool::new(false);
        storage.run_before_fenced_pointer_reads(
            Arc::clone(&st.inner().reclaim_fence),
            Arc::new(move || {
                if !rewritten.swap(true, Ordering::SeqCst) {
                    let pointer =
                        PointerFile::from_bytes(&read(&pointer_path).expect("read the pointer"))
                            .expect("a pointer");
                    let lower = PointerFile {
                        manifest_id: pointer.manifest_id - 1,
                        ..pointer
                    };
                    write(&pointer_path, lower.to_bytes()).expect("rewrite the pointer");
                }
            }),
        );

        let swept = block_on(gc_storage_sweep_for_inner(st.inner(), Duration::ZERO));

        assert!(swept.is_err(), "the sweep stopped: {swept:?}");
        for object in iter::once(replaced.uri.clone()).chain(
            block_on(term_index_slices(storage.as_ref(), &replaced)).expect("replaced root slices"),
        ) {
            assert!(dir.path().join(&object).exists(), "{object} was deleted");
        }
    }

    /// A commit landing before every read of the pointer under the fence stops sending the batch
    /// back after a bounded number of checks outside it: the next is made under the fence, which
    /// keeps the root and slices the final commit names. Without that check, the batch deleted
    /// them; with no bound, it was sent back for as long as commits landed.
    #[test]
    fn a_batch_raced_on_every_check_is_checked_once_under_the_fence() {
        let dir = tempdir().expect("tempdir");
        let storage = Hooked::over(dir.path());
        let (st, replaced, publisher) = raced_sweep_fixture(&dir, &storage);

        let fenced_reads = Arc::new(AtomicUsize::new(0));
        let (hook_reads, hook_root) = (Arc::clone(&fenced_reads), replaced.clone());
        storage.run_before_fenced_pointer_reads(
            Arc::clone(&st.inner().reclaim_fence),
            Arc::new(move || {
                // The reads that send the batch back race commits naming nothing it holds; the
                // read after them races the commit naming the root, and later reads race none.
                let read = hook_reads.fetch_add(1, Ordering::SeqCst) + 1;
                if read <= BATCH_CHECKS_OUTSIDE_THE_FENCE {
                    commit_title(&publisher, &format!("racer{read} marker"));
                } else if read == BATCH_CHECKS_OUTSIDE_THE_FENCE + 1 {
                    republish(&publisher, &hook_root);
                }
            }),
        );

        let report =
            block_on(gc_storage_sweep_for_inner(st.inner(), Duration::ZERO)).expect("sweep");

        assert_root_survived(&st, &storage, &dir, &replaced, &report);
        assert_eq!(
            fenced_reads.load(Ordering::SeqCst),
            BATCH_CHECKS_OUTSIDE_THE_FENCE + 1,
            "the batch was sent back this many times, then checked under the fence"
        );
    }

    /// A table whose replaced term-index root and slices are past the sweep's gap and fall in its
    /// one batch, with a second handle on it to commit from while the sweep runs.
    fn raced_sweep_fixture(
        dir: &TempDir,
        storage: &Arc<Hooked>,
    ) -> (Arc<Supertable>, RoutingRef, Arc<Supertable>) {
        let (st, replaced, _superseded) = replaced_term_index(storage);
        backdate(dir, &replaced.uri);
        for object in
            block_on(term_index_slices(storage.as_ref(), &replaced)).expect("replaced root slices")
        {
            backdate(dir, &object);
        }
        let publisher = Arc::new(
            Supertable::open(
                default_supertable_options()
                    .with_storage(Arc::clone(storage) as Arc<dyn StorageProvider>),
            )
            .expect("open publisher"),
        );
        (st, replaced, publisher)
    }

    /// Publish `root` again from `publisher`.
    fn republish(publisher: &Supertable, root: &RoutingRef) {
        publisher
            .block_on_query(republish_root(publisher.inner(), root, || {
                Box::pin(async {})
            }))
            .expect("republish the replaced root");
    }

    /// The sweep ran one batch, and the root a commit published during it, with every slice and
    /// tier object it names, is still stored.
    fn assert_root_survived(
        st: &Supertable,
        storage: &Arc<Hooked>,
        dir: &TempDir,
        root: &RoutingRef,
        report: &GcReport,
    ) {
        assert!(
            report.objects_deleted > 0 && report.objects_deleted < RECLAIM_GATE_BATCH as u64,
            "the sweep ran one batch: {report:?}"
        );
        block_on(st.inner().refresh()).expect("refresh");
        assert_eq!(
            st.inner().manifest.load_full().term_index_ref(),
            Some(root),
            "the commit landed mid-sweep"
        );
        assert!(
            latest_term_index_is_whole(st, storage, dir),
            "the batch deleted an object the commit names: {report:?}"
        );
    }

    /// A rebuild finds a replaced root and its slices still stored, so writes none of them, and the
    /// optimize's sweep deletes them before the rebuild publishes. The first attempt finds them
    /// gone and is given up rather than name them. The retry, told a sweep gave the attempt up,
    /// writes the root and its slices again, so what it publishes is readable. Without the ticket,
    /// the manifest named a root that was gone; with it but a retry that kept what it had put, every
    /// attempt was given up the same way until the budget ran out.
    #[test]
    fn a_publish_that_found_objects_stored_before_a_sweep_deleted_them_does_not_name_them() {
        let dir = tempdir().expect("tempdir");
        let storage = Hooked::over(dir.path());
        let (st, replaced, superseded) = replaced_term_index(&storage);

        let put_done = Arc::new(Notify::new());
        let sweep_done = Arc::new(Notify::new());
        let first = Arc::new(AtomicBool::new(true));
        let republished = block_on(async {
            let republish = republish_root(st.inner(), &replaced, || {
                let (put_done, sweep_done) = (Arc::clone(&put_done), Arc::clone(&sweep_done));
                let first_attempt = first.swap(false, Ordering::SeqCst);
                Box::pin(async move {
                    if first_attempt {
                        put_done.notify_one();
                        sweep_done.notified().await;
                    }
                })
            });
            let sweep = async {
                put_done.notified().await;
                let report = reclaim(st.inner(), superseded).await.expect("reclaim");
                assert!(
                    report.deleted > 0,
                    "the sweep deleted the replaced root's objects"
                );
                assert!(!exists(&dir, &replaced.uri), "the replaced root is gone");
                sweep_done.notify_one();
            };
            let (republished, ()) = tokio::join!(republish, sweep);
            republished
        });

        republished.expect("the retry publishes the rewritten root and slices");
        let latest = st.inner().manifest.load_full();
        assert_eq!(latest.term_index_ref(), Some(&replaced));
        assert!(
            latest_term_index_is_whole(&st, &storage, &dir),
            "the latest manifest names a term-index object that is gone"
        );
    }

    /// A commit writes its term-index layer and root, loses its pointer swap, and a sweep deletes
    /// what it wrote before its next attempt publishes, as one dropping the same slices from an
    /// earlier root would. That attempt writes the layer again rather than name it as stored, so
    /// the commit lands and its term is found through the index. A retry that named the layer it
    /// kept was given up until the commit failed. Both writers: the exclusive one builds its
    /// layer per attempt, the shared one reserves it once and keeps it across attempts.
    #[test]
    fn a_commit_writes_its_layer_again_after_a_sweep_deleted_it() {
        layer_swept_before_publish_is_written_again(commit_title);
        layer_swept_before_publish_is_written_again(append_title);
    }

    fn layer_swept_before_publish_is_written_again(commit: fn(&Supertable, &str)) {
        let dir = tempdir().expect("tempdir");
        let storage = Hooked::over(dir.path());
        let st = Arc::new(table(&storage));
        commit(&st, "alpha");
        let before: HashSet<String> = block_on(storage.list_with_prefix(TERM_INDEX_STORAGE_PREFIX))
            .expect("list")
            .into_iter()
            .collect();

        let (sweeper, fence) = (Arc::clone(&storage), Arc::clone(&st.inner().reclaim_fence));
        let swept = Arc::new(AtomicBool::new(false));
        let hook_swept = Arc::clone(&swept);
        storage.run_after_a_lost_swap(Box::new(move || {
            hook_swept.store(true, Ordering::SeqCst);
            block_on(async {
                let mut sweeping = fence.sweep().await;
                let layer: HashSet<String> = sweeper
                    .list_with_prefix(TERM_INDEX_STORAGE_PREFIX)
                    .await
                    .expect("list")
                    .into_iter()
                    .filter(|key| !before.contains(key))
                    .collect();
                assert!(!layer.is_empty(), "the commit wrote its layer");
                sweeping.deleting(Arc::new(layer.clone()));
                for key in &layer {
                    sweeper.delete(key).await.expect("delete a layer object");
                }
            });
        }));
        commit(&st, "bravo");

        assert!(
            swept.load(Ordering::SeqCst),
            "the sweep ran before the publish"
        );
        assert!(
            latest_term_index_is_whole(&st, &storage, &dir),
            "the latest manifest names a term-index object that is gone"
        );
        let reader = st.reader().expect("reader");
        let rows = reader
            .token_match("title", "bravo", BoolMode::Or)
            .expect("token match");
        assert_eq!(rows.len(), 1, "the commit's row is found");
        assert!(
            st.block_on_query(reader.manifest().term_index())
                .expect("the index loads")
                .is_some(),
            "reads go through the index"
        );
    }
}
