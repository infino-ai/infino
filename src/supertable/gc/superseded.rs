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
//! From the pointer re-read to the last DELETE of each batch the sweep holds the handle's fence,
//! so no commit on the handle publishes a manifest naming a key between the keep-set and the
//! delete, and a commit waits for one batch rather than the whole sweep. A commit that found a key
//! stored before it went writes it again (see [`fence`](super::fence)).
//!
//! An upload whose commit has not landed is in no committed manifest, so no commit can have
//! recorded it, and this sweep cannot delete it. Objects no commit ever published (a failed or
//! crashed commit, keys lost with a process that died during the grace) are orphans for
//! [`Supertable::gc`](crate::Supertable::gc), whose listing sweep `optimize` runs with a one-day
//! grace.

use std::{
    collections::HashSet,
    mem,
    sync::{Arc, Weak},
    time::Duration,
};

use tokio::time::sleep;
use tracing::{debug, warn};

use crate::{
    storage::{StorageError, StorageProvider},
    supertable::{
        ManifestSnapshot,
        error::GcError,
        gc::{
            RECLAIM_GATE_BATCH, delete_objects, forget_seen_term_index_objects, list_refs,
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
    /// Removed superfiles and their tombstone sidecars, superseded manifest lists and parts, and
    /// replaced list-level blobs (vector state and its sections, graph and router blobs, term
    /// stats, the term-index root).
    keys: Vec<String>,
    /// Replaced term-index roots. A root names its slices, and rebuilding the index (which
    /// `optimize` does after compaction) leaves every old slice unreferenced at once; the sweep
    /// reads each replaced root to find them.
    term_index_roots: Vec<RoutingRef>,
}

/// What a deferred sweep did, for its summary line and for tests.
#[derive(Debug, Default, PartialEq, Eq)]
pub(in crate::supertable) struct ReclaimReport {
    /// Objects the sweep deleted.
    pub(in crate::supertable) deleted: usize,
    /// Kept because the latest manifest references them again: content-addressed blobs can be
    /// published again under the same name.
    pub(in crate::supertable) still_referenced: usize,
    /// DELETEs the store refused. Each object is kept and left to the listing sweep.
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
        let kept: HashSet<&str> = list_refs(new).collect();
        let mut keys = Vec::new();
        for entry in removed {
            keys.push(entry.storage_path());
            keys.push(WalStore::tombstones_path(entry.superfile_id));
        }
        if base.get_manifest_id() != new.get_manifest_id() {
            keys.push(manifest_uri(base.get_manifest_id()));
        }
        keys.extend(
            list_refs(base)
                .filter(|uri| !kept.contains(uri))
                .map(str::to_owned),
        );
        let term_index_roots = base
            .term_index_ref()
            .filter(|root| !kept.contains(root.uri.as_str()))
            .cloned()
            .into_iter()
            .collect();
        Self {
            keys,
            term_index_roots,
        }
    }

    pub(in crate::supertable) fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub(in crate::supertable) fn len(&self) -> usize {
        self.keys.len() + self.term_index_roots.len()
    }

    pub(in crate::supertable) fn extend(&mut self, other: Self) {
        self.keys.extend(other.keys);
        self.term_index_roots.extend(other.term_index_roots);
    }
}

/// Delete `superseded` against the table's committed state now. The caller has already waited the
/// grace. If the pointer cannot be re-read, nothing further is deleted and what is left goes back
/// on the handle for its next sweep: a keep-set that cannot be verified is the input that deletes
/// live data.
pub(in crate::supertable) async fn reclaim(
    inner: &SupertableInner,
    superseded: Superseded,
) -> Result<ReclaimReport, GcError> {
    let storage = inner.options.storage.clone().ok_or(GcError::NoStorage)?;
    let Superseded {
        keys,
        term_index_roots,
    } = superseded;
    let mut report = ReclaimReport::default();
    let mut keys = keys;
    // Enumerate the replaced roots' slices outside the fence: the batch re-check below decides
    // which of them the latest root still names, so the hold is only the deletes.
    let mut slices = orphaned_slices(storage.as_ref(), &term_index_roots).await;
    let mut term_index_roots = term_index_roots;
    let mut checked_manifest_id = None;
    let mut first = true;

    // One fence hold per batch: a publish waits for at most `RECLAIM_GATE_BATCH` deletes, and
    // every batch re-checks the pointer first, so one that landed between batches is not lost.
    while first || !keys.is_empty() || !slices.is_empty() {
        let sweeping = inner.reclaim_fence.sweep().await;
        if let Err(error) = refresh_to_committed(inner).await {
            // A purge took the objects this sweep exists to delete, so there is
            // nothing left to do and nothing worth reporting. The keys are let go
            // rather than held: no later sweep can run against a dead handle.
            if table_was_purged(storage.as_ref(), &error).await {
                debug!("gc: table dropped before its superseded objects were reclaimed");
                return Ok(ReclaimReport::default());
            }
            // Slices are re-derived from their roots on the next sweep; roots whose slices were
            // all dealt with are no longer needed.
            let term_index_roots = if slices.is_empty() {
                Vec::new()
            } else {
                mem::take(&mut term_index_roots)
            };
            inner.hold_superseded(Superseded {
                keys: mem::take(&mut keys),
                term_index_roots,
            });
            return Err(error);
        }
        let latest = inner.manifest.load_full();
        let manifest_id = latest.get_manifest_id();
        if checked_manifest_id != Some(manifest_id) {
            let latest_list = manifest_uri(manifest_id);
            let referenced: HashSet<&str> =
                list_refs(&latest).chain([latest_list.as_str()]).collect();
            let (kept, remaining): (Vec<String>, Vec<String>) = keys
                .drain(..)
                .partition(|key| referenced.contains(key.as_str()));
            report.still_referenced += kept.len();
            keys = remaining;
            // A publish that landed between batches may name a replaced slice again. The latest
            // root is the authority on which slices are live now. With no slices left there is
            // nothing to filter, and the root read would be a request per sweep for nothing.
            if !slices.is_empty()
                && let Some(root) = latest.term_index_ref()
            {
                match term_index_slices(storage.as_ref(), root).await {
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
            checked_manifest_id = Some(manifest_id);
        }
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
        let swept: HashSet<String> = batch.iter().cloned().collect();
        forget_seen_term_index_objects(inner, &swept);
        delete_objects(inner, &storage, batch, |key, result| match result {
            Ok(()) => report.deleted += 1,
            Err(error) => {
                report.failed += 1;
                warn!(object = %key, %error, "gc: failed to delete a superseded object; the next listing sweep reclaims it");
            }
        })
        .await;
        sweeping.deleted(swept);
    }

    let latest = inner.manifest.load_full();
    debug!(
        deleted = report.deleted,
        still_referenced = report.still_referenced,
        failed = report.failed,
        manifest_id = latest.get_manifest_id(),
        "gc: reclaimed superseded objects"
    );
    Ok(report)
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
    async move {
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

/// The slices the replaced term-index `roots` name. The caller subtracts the slices the latest root
/// names, since a rebuilt index can hold slices with the same content, and so the same name, as the
/// one it replaced. A root that cannot be read leaves its slices to the listing sweep.
async fn orphaned_slices(storage: &dyn StorageProvider, roots: &[RoutingRef]) -> Vec<String> {
    let mut orphaned = Vec::new();
    for root in roots {
        match term_index_slices(storage, root).await {
            Ok(slices) => orphaned.extend(slices),
            Err(error) => {
                warn!(%error, "gc: could not read a replaced term-index root; leaving its slices to the listing sweep")
            }
        }
    }
    orphaned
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
        fmt,
        fs::{File, FileTimes, create_dir_all, read_dir, write},
        future::Future,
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
        sync::{Notify, oneshot},
        time::timeout,
    };

    use super::*;
    use crate::{
        CompactionSettings, OptimizeOptions,
        storage::{LocalFsStorageProvider, ObjectMeta, StorageError, StorageProvider},
        supertable::{
            Supertable,
            error::{BuildError, CommitError},
            gc::{gc_storage_sweep_for_inner, term_index_slices},
            manifest::{
                commit::{MANIFEST_PARTS_DIR, POINTER_PATH},
                list::RoutingRef,
                part::ContentHash,
                term_index::STORAGE_PREFIX as TERM_INDEX_STORAGE_PREFIX,
            },
            writer::{
                CommitListMetadata, persist_commit_async, put_content_addressed, stamp_with_retries,
            },
        },
        test_helpers::{build_title_batch, default_supertable_options},
    };

    /// How far a test moves an object's write time into the past: clear of any grace a test uses.
    const BACKDATE: Duration = Duration::from_secs(60 * 60);

    /// Superfiles in the compaction fixture: enough small ones for the planner to merge them.
    const COMPACTION_INPUTS: usize = 10;

    /// How long a test lets a fenced sweep run before taking it as waiting for the fence.
    const FENCE_WAIT: Duration = Duration::from_millis(500);

    /// Orphan objects planted under `manifest-parts` so a listing sweep deletes more than one
    /// `RECLAIM_GATE_BATCH` and therefore runs a second batch.
    const FILLER_OBJECTS: usize = RECLAIM_GATE_BATCH + 64;

    /// Local storage wrapped so a test can see and steer what the sweep does: it counts LISTs,
    /// can hold the next pointer swap until released (a commit stalled between its upload and its
    /// pointer swap), can fail pointer reads, and can run a hook once a sweep has finished a
    /// chosen number of deletes.
    struct Hooked {
        inner: Arc<dyn StorageProvider>,
        lists: AtomicUsize,
        stall_next_swap: AtomicBool,
        swap_reached: Notify,
        swap_released: Notify,
        fail_pointer_reads: AtomicBool,
        deletes: AtomicUsize,
        delete_hook: Mutex<Option<(usize, Box<dyn FnOnce() + Send>)>>,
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
                deletes: AtomicUsize::new(0),
                delete_hook: Mutex::new(None),
            })
        }

        /// Run `hook` on a plain thread once `after` deletes have completed, before the delete
        /// that reaches the count returns. The count starts here, so only the sweep under test
        /// triggers it.
        fn run_after_deletes(&self, after: usize, hook: Box<dyn FnOnce() + Send>) {
            self.deletes.store(0, Ordering::Relaxed);
            *self.delete_hook.lock().expect("delete hook slot") = Some((after, hook));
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
            self.inner.head(uri).await
        }

        async fn get(&self, uri: &str) -> Result<(Bytes, ObjectMeta), StorageError> {
            self.pointer_read(uri)?;
            self.inner.get(uri).await
        }

        async fn get_if_none_match(
            &self,
            uri: &str,
            etag: &str,
        ) -> Result<Option<(Bytes, ObjectMeta)>, StorageError> {
            self.pointer_read(uri)?;
            self.inner.get_if_none_match(uri, etag).await
        }

        async fn get_range(&self, uri: &str, range: Range<u64>) -> Result<Bytes, StorageError> {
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
            let result = self.inner.delete(uri).await;
            let deleted = self.deletes.fetch_add(1, Ordering::Relaxed) + 1;
            let hook = {
                let mut slot = self.delete_hook.lock().expect("delete hook slot");
                match slot.as_ref() {
                    Some((after, _)) if *after == deleted => slot.take().map(|(_, hook)| hook),
                    _ => None,
                }
            };
            if let Some(hook) = hook {
                let (done, finished) = oneshot::channel();
                thread::spawn(move || {
                    hook();
                    let _ = done.send(());
                });
                finished.await.expect("delete hook thread");
            }
            result
        }

        async fn list_with_prefix_metadata(
            &self,
            prefix: &str,
        ) -> Result<Vec<(String, ObjectMeta)>, StorageError> {
            self.lists.fetch_add(1, Ordering::Relaxed);
            self.inner.list_with_prefix_metadata(prefix).await
        }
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
        let keys = superseded.keys.clone();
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
        storage.fail_pointer_reads.store(true, Ordering::Relaxed);

        let result = block_on(reclaim(st.inner(), superseded));

        assert!(result.is_err(), "the sweep must abort: {result:?}");
        for key in &previous_list {
            assert!(
                exists(&dir, key),
                "{key} deleted without a verified pointer"
            );
        }
        assert_eq!(
            st.inner().take_superseded().keys,
            previous_list,
            "the keys wait for the next sweep"
        );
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
            recorded.keys.contains(&first.uri),
            "the replaced graph: {recorded:?}"
        );
        assert!(
            !recorded.keys.contains(&second.uri),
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
    /// `before_publish` runs. The root's bytes are read once and put on every attempt, as a rebuild
    /// that cut the same bytes holds them across its retries.
    async fn republish_root(
        inner: &SupertableInner,
        root: &RoutingRef,
        before_publish: impl Fn() -> BoxedWait,
    ) -> Result<(), BuildError> {
        let storage = inner.options.storage.clone().expect("storage");
        let root_bytes = Arc::new(Mutex::new(None));
        stamp_with_retries(inner, &storage, "republished root", |old| {
            let (storage, wait, root_bytes) = (
                Arc::clone(&storage),
                before_publish(),
                Arc::clone(&root_bytes),
            );
            async move {
                let cached = root_bytes.lock().expect("root bytes").clone();
                let bytes = match cached {
                    Some(bytes) => bytes,
                    None => {
                        let (bytes, _) = storage.get(&root.uri).await.map_err(CommitError::from)?;
                        *root_bytes.lock().expect("root bytes") = Some(bytes.clone());
                        bytes
                    }
                };
                let stored = put_content_addressed(storage.as_ref(), |_| root.uri.clone(), bytes)
                    .await
                    .map_err(CommitError::from)?;
                assert_eq!(stored.content_hash, root.content_hash);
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
        for i in 0..FILLER_OBJECTS {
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
        storage.run_after_deletes(
            RECLAIM_GATE_BATCH,
            Box::new(move || {
                hook_publisher
                    .block_on_query(republish_root(hook_publisher.inner(), &hook_root, || {
                        Box::pin(async {})
                    }))
                    .expect("republish the replaced root");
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
    }

    /// A rebuild finds a replaced root and its slices still stored, so writes none of them, and the
    /// optimize's sweep deletes them before the rebuild publishes. The first attempt finds them
    /// gone and is given up rather than name them. The retry writes the root and its slices again,
    /// so what it publishes is readable. Without the ticket, the manifest named a root that was
    /// gone.
    #[test]
    fn a_publish_that_found_objects_stored_before_a_sweep_deleted_them_does_not_name_them() {
        let dir = tempdir().expect("tempdir");
        let storage = Hooked::over(dir.path());
        let (st, replaced, superseded) = replaced_term_index(&storage);
        let slice_objects = Arc::new(block_on(async {
            let mut objects = Vec::new();
            for uri in term_index_slices(storage.as_ref(), &replaced)
                .await
                .expect("replaced slices")
            {
                let (bytes, _) = storage.get(&uri).await.expect("replaced slice");
                objects.push((uri, bytes));
            }
            objects
        }));

        let put_done = Arc::new(Notify::new());
        let sweep_done = Arc::new(Notify::new());
        let first = Arc::new(AtomicBool::new(true));
        let republished = block_on(async {
            let republish = republish_root(st.inner(), &replaced, || {
                let (put_done, sweep_done) = (Arc::clone(&put_done), Arc::clone(&sweep_done));
                let first_attempt = first.swap(false, Ordering::SeqCst);
                let (storage, slice_objects) = (Arc::clone(&storage), Arc::clone(&slice_objects));
                Box::pin(async move {
                    if first_attempt {
                        put_done.notify_one();
                        sweep_done.notified().await;
                    } else {
                        for (uri, bytes) in slice_objects.iter() {
                            let stored = put_content_addressed(
                                storage.as_ref(),
                                |_| uri.clone(),
                                bytes.clone(),
                            )
                            .await
                            .expect("re-put a replaced slice");
                            assert_eq!(&stored.uri, uri);
                        }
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
}
