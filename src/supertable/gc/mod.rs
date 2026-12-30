// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

use std::{
    collections::{HashMap, HashSet},
    future::{self, Future},
    iter,
    sync::Arc,
    time::{Duration, SystemTime},
};

use futures::{StreamExt, future::try_join_all, stream};
use tokio::{task::spawn_blocking, time::timeout};
use tracing::{debug, error, info, warn};
use uuid::Uuid;

pub(in crate::supertable) mod fence;
pub(in crate::supertable) mod superseded;

use crate::{
    runtime_bridge::bridge_on_runtime,
    storage::{StorageError, StorageProvider},
    supertable::{
        ManifestSnapshot, Supertable,
        error::GcError,
        gc::fence::Sweeping,
        handle::SupertableInner,
        manifest::{
            SUPERFILE_DATA_DIR, SUPERFILE_KEY_SUFFIX, SuperfileEntry, SuperfileUri,
            commit::{
                MANIFEST_DIR, MANIFEST_PARTS_DIR, POINTER_PATH, PointerFile, manifest_uri,
                read_pointer,
            },
            list::RoutingRef,
            part::ContentHash,
            rollups::MANIFEST_ROLLUPS_DIR,
            summaries::MANIFEST_SUMMARIES_DIR,
            term_index::{self, STORAGE_PREFIX as TERM_INDEX_STORAGE_PREFIX},
        },
        query::fine_graph_store::GraphHead,
        slow_vector_state::{self, STORAGE_PREFIX as SLOW_VECTOR_STATE_STORAGE_PREFIX},
        wal::persistence::{SUPERFILES_DIR, WalStore},
    },
};

/// Minimum age of a storage object before [`gc_storage_sweep_for_inner`] may
/// delete it. Sized so snapshot-pinned readers can finish cold fetches against
/// superseded superfiles after a manifest swap.
#[cfg_attr(test, allow(dead_code))]
pub(crate) const DEFAULT_SUPERFILE_RECLAIM_GRACE: Duration = Duration::from_secs(5 * 60);

/// DELETEs one sweep, or one table purge, keeps in flight. A compaction can drop thousands of superfiles in one commit;
/// issued one at a time that is minutes of wall clock, and unbounded it would crowd the
/// object-store client the table's queries share. At thirty-two, the sweep after a compaction of
/// a thousand superfiles and their term-index objects took fifteen seconds of 150 ms DELETEs; at
/// 128, the sweep after one of 1,400 superfiles and 7,000 term-index objects took five seconds,
/// 66 rounds of 70 ms. A DELETE carries no body, so the width costs no memory, and the store
/// answers them at this rate without refusing.
pub(crate) const RECLAIM_CONCURRENCY: usize = 256;

/// Most objects one sweep deletes under a single hold of the reclaim fence. The hold is what a
/// publish on the same handle waits for, so it is bounded at one DELETE wave rather than the whole
/// sweep: between holds the sweep re-reads the pointer and drops whatever a publish that landed
/// meanwhile names. One wave is the shortest hold that keeps a compaction's reclaim at full
/// concurrency; a publish waits behind at most this many deletes.
const RECLAIM_GATE_BATCH: usize = RECLAIM_CONCURRENCY;

/// How much later than its drop a stored copy must be uploaded to count as uploaded again. The
/// drop is timed by this machine and the upload by the store, so this covers the difference
/// between their clocks. Kept small: a copy uploaded within it is not protected, while one taken
/// for new by mistake only waits for the listing sweep.
const UPLOADED_AGAIN_MARGIN: Duration = Duration::from_secs(5);

/// How long the check before a delete may take, and then the delete. The store client retries a
/// failed request for minutes: a delete that late could remove a copy uploaded since the check, and
/// commits on the handle wait for the reclaim fence meanwhile. An object not done in time is left to
/// the listing sweep.
const DROPPED_REQUEST_TIMEOUT: Duration = Duration::from_secs(10);

/// Times a batch of deletes is checked against new commits outside the fence before it is checked
/// once under it. A check outside costs commits nothing, so this only bounds how long a sweep
/// chases commits landing faster than a check takes: after four lost races in a row the next check
/// runs under the fence, which holds commits off for it.
const BATCH_CHECKS_OUTSIDE_THE_FENCE: usize = 4;

/// Most referenced-but-unlisted superfiles one sweep confirms with a HEAD. A table that has lost
/// more than this is already reported loudly, and a HEAD each for thousands would stall the sweep.
const MAX_MISSING_SUPERFILE_PROBES: usize = 64;

/// A superfile deleted younger than this gets its own `info` line. Routine reclaim removes
/// superseded files long after they were written, so a young one is the rare, risky case: a file
/// whose commit was still in flight, or never landed. Three of the deferred sweep's grace windows
/// keeps the line for a file taken the moment it cleared the grace, without logging every routine
/// delete.
const YOUNG_SUPERFILE_DELETE_AGE: Duration =
    Duration::from_secs(3 * DEFAULT_SUPERFILE_RECLAIM_GRACE.as_secs());

/// Outcome of a [`crate::Supertable::gc`] sweep: what was reclaimed and what was
/// intentionally kept.
#[derive(Debug, Default, Clone)]
pub struct GcReport {
    /// Orphaned objects deleted.
    pub objects_deleted: u64,
    /// Total bytes reclaimed by the deleted objects.
    pub bytes_freed: u64,
    /// Objects kept because they are still referenced by the live set.
    pub objects_skipped_live: u64,
    /// Objects kept because they are younger than the safety gap.
    pub objects_skipped_too_new: u64,
    /// Objects that could not be deleted (left for a later sweep).
    pub delete_errors: u64,
}

/// Every storage key this manifest version references besides its superfiles, which the caller
/// names after ([`name_superfiles`]). Anything absent from the finished set is an orphan as far as
/// the caller is concerned, so a key that belongs here and is missed, gets deleted.
fn build_live_set(manifest: &ManifestSnapshot) -> HashSet<String> {
    let mut live = HashSet::new();

    // The pointer, and the one manifest list it names. Superseded lists are left out on purpose:
    // being unreferenced here is exactly what makes them reclaimable.
    live.insert(POINTER_PATH.to_string());
    live.insert(manifest_uri(manifest.manifest_id));

    // The parts, their routing siblings and the list-level blobs, all read off the list.
    live.extend(list_refs(manifest).map(str::to_owned));
    live
}

/// Name every one of `superfiles` and its tombstone sidecar in `live`. A sidecar missed here is
/// deleted once past the gap, and its deleted rows read as live again.
fn name_superfiles(live: &mut HashSet<String>, superfiles: &[Arc<SuperfileEntry>]) {
    for sf in superfiles {
        live.insert(sf.storage_path());
        live.insert(WalStore::tombstones_path(sf.superfile_id));
    }
}

/// Every object a manifest's list references besides the list itself: the parts, their routing
/// siblings, summaries sections and rollups objects, and the list-level blobs (vector state and its sections, graph and router blobs, term
/// stats, the term-index root). Read off the list with no I/O. The listing sweep keeps these and
/// the deferred sweep diffs them, so a new kind of list reference is added here, once, for both.
fn list_refs(manifest: &ManifestSnapshot) -> impl Iterator<Item = &str> {
    let parts = manifest.get_all_list_entries().iter().flat_map(|entry| {
        iter::once(entry.uri.as_str())
            .chain(entry.routing.as_ref().map(|routing| routing.uri.as_str()))
            .chain(entry.summaries.as_ref().map(|section| section.uri.as_str()))
            .chain(
                entry
                    .rollups
                    .reference()
                    .map(|rollups| rollups.uri.as_str()),
            )
    });

    let blobs = [
        manifest.slow_vector_state_blob().map(|(uri, _)| uri),
        manifest
            .slow_vector_state_centroids_blob()
            .map(|r| r.uri.as_str()),
        manifest
            .resident_vector_index_blob()
            .map(|r| r.uri.as_str()),
        manifest
            .slow_vector_state_centroid_graph_blob()
            .map(|r| r.uri.as_str()),
        manifest
            .slow_vector_state_centroid_graph_last_blob()
            .map(|r| r.uri.as_str()),
        manifest.term_index_ref().map(|r| r.uri.as_str()),
    ]
    .into_iter()
    .flatten();

    parts.chain(blobs)
}

/// The centroid graph heads `manifest` names: the stamped graph's, and the last one written when
/// that differs. Each head names a base and steps (see [`centroid_graph_objects`]).
fn centroid_graph_heads(manifest: &ManifestSnapshot) -> Vec<&RoutingRef> {
    let stamped = manifest.slow_vector_state_centroid_graph_blob();
    let last = manifest
        .slow_vector_state_centroid_graph_last_blob()
        .filter(|last| Some(*last) != stamped);
    stamped.into_iter().chain(last).collect()
}

/// The base and steps a stored centroid graph names, when `reference` is the head of one. A
/// graph stored whole, or a head that is gone, names nothing.
async fn centroid_graph_objects(
    storage: &dyn StorageProvider,
    reference: &RoutingRef,
) -> Result<Vec<String>, GcError> {
    let magic = 0..GraphHead::MAGIC_BYTES as u64;
    let prefix = match storage.get_range(&reference.uri, magic).await {
        Ok(prefix) => prefix,
        Err(StorageError::NotFound { .. }) => return Ok(Vec::new()),
        Err(error) => return Err(GcError::Storage(error)),
    };
    if !GraphHead::is_head(&prefix) {
        return Ok(Vec::new());
    }
    let (bytes, _) = storage
        .get(&reference.uri)
        .await
        .map_err(GcError::Storage)?;
    let Some(head) = GraphHead::from_bytes(&bytes) else {
        return Ok(Vec::new());
    };
    Ok(iter::once(head.base.0)
        .chain(head.steps.iter().map(|(step, _)| *step))
        .map(|hash| slow_vector_state::storage_path(&hash))
        .collect())
}

/// The slices a term-index root names, which takes reading the root, one small object. A root
/// that cannot be read is a permanent failure on that URI: slices a sweep could not enumerate are
/// slices it must not decide about.
async fn term_index_slices(
    storage: &dyn StorageProvider,
    root: &RoutingRef,
) -> Result<Vec<String>, GcError> {
    let loaded = term_index::load_root(storage, root)
        .await
        .map_err(|error| {
            GcError::Storage(StorageError::Permanent {
                uri: root.uri.clone(),
                source: Box::new(error),
            })
        })?;

    // Every slice and, beside it, its tier object: all named by the root,
    // so nothing but the root is read.
    Ok(term_index::object_uris(&loaded).collect())
}

/// What became of an object a sweep went to delete.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Removed {
    /// It is gone, by this sweep or another.
    Deleted,
    /// Kept: the stored copy was uploaded after this handle dropped the name.
    UploadedAgain,
}

/// Delete `key`, a content-named object this handle dropped at `dropped_at`, unless the stored copy
/// was uploaded after that. Another process, which the fence does not hold off, may have uploaded
/// it for a commit that has not landed, so no manifest names it yet.
///
/// The DELETE is not issued again if it fails, and is given up after [`DROPPED_REQUEST_TIMEOUT`]:
/// the first may have landed, and a copy uploaded since would go with the second. One already sent
/// when it is given up can still land.
async fn delete_dropped(
    storage: &dyn StorageProvider,
    key: &str,
    dropped_at: SystemTime,
) -> Result<Removed, StorageError> {
    let stored = match in_time(key, storage.head(key)).await {
        Ok(stored) => stored,
        Err(StorageError::NotFound { .. }) => return Ok(Removed::Deleted),
        Err(error) => return Err(error),
    };
    if stored.last_modified > dropped_at + UPLOADED_AGAIN_MARGIN {
        return Ok(Removed::UploadedAgain);
    }
    in_time(key, storage.delete_once(key))
        .await
        .map(|()| Removed::Deleted)
}

/// `request` on `key`, given up after [`DROPPED_REQUEST_TIMEOUT`].
async fn in_time<T>(
    key: &str,
    request: impl Future<Output = Result<T, StorageError>>,
) -> Result<T, StorageError> {
    timeout(DROPPED_REQUEST_TIMEOUT, request)
        .await
        .unwrap_or_else(|elapsed| {
            Err(StorageError::TransientExhausted {
                uri: key.into(),
                source: Box::new(elapsed),
            })
        })
}

/// Delete `keys`, the batch `sweeping` holds the fence for, each one's cached local copy first, at
/// most [`RECLAIM_CONCURRENCY`] in flight. `on_result` sees every key's outcome as it arrives. Both
/// sweeps delete through here. The batch is recorded before any delete, for every publish whose
/// ticket is taken before the fence is let go, and the fence is let go only once the deletes are
/// over or the sweep is cancelled part way. A key in `dropped_at` goes through [`delete_dropped`].
async fn delete_objects(
    inner: &SupertableInner,
    storage: &Arc<dyn StorageProvider>,
    mut sweeping: Sweeping<'_>,
    keys: Vec<String>,
    dropped_at: &HashMap<String, SystemTime>,
    mut on_result: impl FnMut(String, Result<Removed, StorageError>),
) {
    let swept: Arc<HashSet<String>> = Arc::new(keys.iter().cloned().collect());
    sweeping.deleting(Arc::clone(&swept));
    let _batch = DeletingBatch {
        inner,
        keys: swept,
        _sweeping: sweeping,
    };
    erase_cached_copies(inner, &keys).await;
    stream::iter(keys)
        .map(|key| {
            let storage = Arc::clone(storage);
            let dropped_at = dropped_at.get(&key).copied();
            async move {
                let result = match dropped_at {
                    Some(at) => delete_dropped(storage.as_ref(), &key, at).await,
                    None => storage.delete(&key).await.map(|()| Removed::Deleted),
                };
                (key, result)
            }
        })
        .buffer_unordered(RECLAIM_CONCURRENCY)
        .for_each(|(key, result)| {
            on_result(key, result);
            future::ready(())
        })
        .await;
}

/// A batch of a sweep while its deletes run. Dropped, whether they finished or the sweep was
/// cancelled part way, it forgets what this handle found stored of them, then lets the fence go.
struct DeletingBatch<'i, 's> {
    inner: &'i SupertableInner,
    keys: Arc<HashSet<String>>,
    _sweeping: Sweeping<'s>,
}

impl Drop for DeletingBatch<'_, '_> {
    fn drop(&mut self) {
        // Maintenance trusts the record of term-index objects found stored over asking storage
        // again (see `check_objects`), and a root naming one the batch took must be found out and
        // rebuilt rather than folded over. Only the batch's are forgotten, the rest stay trusted.
        // After the deletes, so a record made while they ran goes with them; before the fence,
        // which drops after this.
        term_index::forget_seen_objects(&self.inner.term_index_objects_seen, self.keys.iter());
    }
}

/// Drop the cached copies of the objects about to be deleted. A sweep's keys mix every kind of
/// object a table stores; superfiles have a copy in the data cache and vector-state blobs one in the
/// metadata cache, and the other kinds are not cached locally.
async fn erase_cached_copies(inner: &SupertableInner, keys: &[String]) {
    erase_cached_superfiles(inner, keys).await;
    erase_cached_vector_states(inner, keys).await;
}

/// Drop the data-cache copy of each superfile in `keys`. Unlinking thousands of files is blocking
/// filesystem work, so it runs on the blocking pool, off the runtime queries share.
async fn erase_cached_superfiles(inner: &SupertableInner, keys: &[String]) {
    let Some(cache) = inner.options.disk_cache.clone() else {
        return;
    };
    let uris: Vec<SuperfileUri> = keys
        .iter()
        .filter_map(|key| SuperfileUri::from_storage_path(key))
        .collect();
    if uris.is_empty() {
        return;
    }
    if let Err(error) = spawn_blocking(move || {
        for uri in &uris {
            cache.erase_superfile_local_copy(uri);
        }
    })
    .await
    {
        warn!(%error, "gc: disk-cache erase for deleted superfiles did not finish");
    }
}

/// Drop the metadata-cache copy of each vector-state blob in `keys`, on the blocking pool like
/// [`erase_cached_superfiles`].
async fn erase_cached_vector_states(inner: &SupertableInner, keys: &[String]) {
    let Some(cache) = inner.options.metadata_disk_cache.clone() else {
        return;
    };
    let hashes: Vec<ContentHash> = keys
        .iter()
        .filter_map(|key| slow_vector_state::content_hash_of_path(key))
        .collect();
    if hashes.is_empty() {
        return;
    }
    if let Err(error) = spawn_blocking(move || {
        for hash in &hashes {
            cache.remove(hash);
        }
    })
    .await
    {
        warn!(%error, "gc: metadata-cache erase for deleted vector state did not finish");
    }
}

impl Supertable {
    /// Delete orphaned storage objects left by compaction or interrupted
    /// writes. Only objects older than `safety_gap` are removed. Requires
    /// durable storage.
    ///
    /// A commit uploads its files before it publishes them, so until it lands
    /// they look exactly like orphans. `safety_gap` must be longer than any
    /// commit can take, or a slow commit loses its own files; `optimize` uses
    /// a day. What commits replace is reclaimed separately, minutes after each
    /// commit, without this sweep.
    #[doc(alias = "vacuum")]
    pub fn gc(&self, safety_gap: Duration) -> Result<GcReport, GcError> {
        bridge_on_runtime(self.gc_async(safety_gap), &self.inner().query_runtime())
    }

    #[cfg_attr(
        feature = "detailed-tracing",
        tracing::instrument(name = "gc", skip_all, fields(role = self.role().as_str()))
    )]
    pub(crate) async fn gc_async(&self, safety_gap: Duration) -> Result<GcReport, GcError> {
        gc_storage_sweep_for_inner(self.inner(), safety_gap).await
    }
}

/// Everything one manifest version references, with the `manifest_id` it came from.
struct LiveSet {
    uris: HashSet<String>,
    manifest_id: u64,
}

/// Advance the handle to the committed manifest, so the keep-set built next describes the table
/// rather than one handle's memory of it. A superfile another handle committed after that snapshot
/// is missing from the cached view, and a sweep built on it deletes a file the manifest still
/// references, which nothing notices until a later read or compaction fails with `not found`.
///
/// Costs one conditional pointer GET while the pointer is unchanged, and inherits already-loaded
/// parts when it has moved.
///
/// Any failure aborts the sweep rather than falling back to the cached snapshot, because a keep-set
/// that cannot be verified is the input that deletes live data. That includes `PointerVanished`,
/// where the table was dropped and purged and reclaiming the remains belongs to the purge.
async fn refresh_to_committed(inner: &SupertableInner) -> Result<(), GcError> {
    inner.refresh().await.map(|_advanced| ()).map_err(|error| {
        GcError::Storage(StorageError::Permanent {
            uri: POINTER_PATH.to_string(),
            source: Box::new(error),
        })
    })
}

/// The keys an object names, kept with the reference `K` they were read from, so they are read
/// again only once the reference moves.
struct ByRef<K> {
    read: Option<(K, Arc<HashSet<String>>)>,
}

impl<K> Default for ByRef<K> {
    fn default() -> Self {
        Self { read: None }
    }
}

impl<K: PartialEq> ByRef<K> {
    /// What was read for `reference`, reading it with `read` unless it was read for it last.
    async fn get_or_read<F>(
        &mut self,
        reference: K,
        read: F,
    ) -> Result<Arc<HashSet<String>>, GcError>
    where
        F: Future<Output = Result<HashSet<String>, GcError>>,
    {
        if let Some((read_for, named)) = &self.read
            && *read_for == reference
        {
            return Ok(Arc::clone(named));
        }
        let named = Arc::new(read.await?);
        self.read = Some((reference, Arc::clone(&named)));
        Ok(named)
    }
}

/// What a manifest names through the objects its list points to: a pending drain's superfiles,
/// the base and steps of its centroid graphs, its term-index root's slices. Each is kept by the
/// references it was read from: the pending drain is multi-GiB work on a large table, and the
/// root a request.
#[derive(Default)]
struct PointedTo {
    pending_drain: ByRef<Option<String>>,
    graphs: ByRef<Vec<String>>,
    term_index: ByRef<Option<String>>,
}

impl PointedTo {
    /// The superfiles `manifest`'s pending drain checkpoint names.
    async fn pending_drain(
        &mut self,
        inner: &SupertableInner,
        storage: &Arc<dyn StorageProvider>,
        manifest: &ManifestSnapshot,
    ) -> Result<Arc<HashSet<String>>, GcError> {
        let blob = manifest.slow_vector_state_blob();
        let reference = blob.map(|(uri, _)| uri.to_owned());
        self.pending_drain
            .get_or_read(reference, async {
                let mut named = HashSet::new();
                if let Some((uri, hash)) = blob
                    && slow_vector_state::has_pending_drain(storage.as_ref(), uri)
                        .await
                        .unwrap_or(true)
                {
                    // An unreadable slow-state blob is a permanent storage-level failure
                    // on that URI (missing, corrupt, or hash-mismatched bytes) — surface
                    // it through the existing `Storage` variant rather than a dedicated
                    // public error variant.
                    let state = slow_vector_state::load_full_state(
                        storage.as_ref(),
                        inner.options.metadata_disk_cache.as_ref(),
                        uri,
                        &hash,
                        &manifest.options.legacy_names(),
                    )
                    .await
                    .map_err(|error| {
                        GcError::Storage(StorageError::Permanent {
                            uri: uri.to_string(),
                            source: Box::new(error),
                        })
                    })?;
                    if let Some(pending) = state.pending_drain {
                        named.extend(pending.entries.iter().map(|entry| entry.storage_path()));
                    }
                }
                Ok(named)
            })
            .await
    }

    /// The base and steps of `manifest`'s stamped and last centroid graphs.
    async fn graphs(
        &mut self,
        storage: &Arc<dyn StorageProvider>,
        manifest: &ManifestSnapshot,
    ) -> Result<Arc<HashSet<String>>, GcError> {
        let heads = centroid_graph_heads(manifest);
        let reference: Vec<String> = heads.iter().map(|head| head.uri.clone()).collect();
        self.graphs
            .get_or_read(reference, async {
                let mut named = HashSet::new();
                for head in heads {
                    named.extend(centroid_graph_objects(storage.as_ref(), head).await?);
                }
                Ok(named)
            })
            .await
    }

    /// The slices and tier objects `manifest`'s term-index root names (the root itself is a list
    /// ref).
    async fn term_index(
        &mut self,
        storage: &Arc<dyn StorageProvider>,
        manifest: &ManifestSnapshot,
    ) -> Result<Arc<HashSet<String>>, GcError> {
        let root = manifest.term_index_ref();
        self.term_index
            .get_or_read(root.map(|root| root.uri.clone()), async {
                Ok(match root {
                    Some(root) => term_index_slices(storage.as_ref(), root)
                        .await?
                        .into_iter()
                        .collect(),
                    None => HashSet::new(),
                })
            })
            .await
    }
}

/// Keep-set for the manifest this handle currently holds. Callers run [`refresh_to_committed`]
/// first; this reads no pointer of its own.
///
/// Not cheap on a table with a pending drain checkpoint: hydrating the pending drain re-fetches that
/// blob and re-hashes it, which is multi-GiB work on a large table. `pointed` keeps it, so it is
/// read once per checkpoint, never speculatively.
async fn live_set(
    inner: &SupertableInner,
    storage: &Arc<dyn StorageProvider>,
    pointed: &mut PointedTo,
) -> Result<LiveSet, GcError> {
    let manifest = inner.manifest.load_full();
    // A lazily loaded handle holds only the parts it has read, so the rest are read here and
    // dropped once named: the handle stays as small as it was, and the sweep holds names, not
    // entries.
    let mut uris = build_live_set(&manifest);
    manifest
        .visit_listed_superfiles(|superfiles| name_superfiles(&mut uris, superfiles))
        .await
        .map_err(|error| {
            GcError::Storage(StorageError::Permanent {
                uri: manifest_uri(manifest.manifest_id),
                source: Box::new(error),
            })
        })?;
    uris.extend(
        pointed
            .pending_drain(inner, storage, &manifest)
            .await?
            .iter()
            .cloned(),
    );
    uris.extend(pointed.graphs(storage, &manifest).await?.iter().cloned());
    uris.extend(
        pointed
            .term_index(storage, &manifest)
            .await?
            .iter()
            .cloned(),
    );
    Ok(LiveSet {
        uris,
        manifest_id: manifest.manifest_id,
    })
}

/// The table's pointer as stored now: one small read, and all a batch of deletes
/// reads under the fence. `None` once the table has no pointer.
async fn committed_pointer(storage: &dyn StorageProvider) -> Result<Option<PointerFile>, GcError> {
    read_pointer(storage)
        .await
        .map(|pointer| pointer.map(|(pointer, _)| pointer))
        .map_err(|error| {
            GcError::Storage(StorageError::Permanent {
                uri: POINTER_PATH.to_string(),
                source: Box::new(error),
            })
        })
}

/// Drop from `candidates` what `manifest` names, counting it as kept live.
async fn keep_named(
    inner: &SupertableInner,
    storage: &Arc<dyn StorageProvider>,
    manifest: &ManifestSnapshot,
    candidates: &mut Vec<(String, u64, SystemTime)>,
    pointed: &mut PointedTo,
    report: &mut GcReport,
) -> Result<(), GcError> {
    let keys: HashSet<&str> = candidates.iter().map(|(key, _, _)| key.as_str()).collect();
    let named = named_among(inner, storage, manifest, &keys, pointed).await?;
    drop(keys);
    if !named.is_empty() {
        debug!(
            kept = named.len(),
            manifest_id = manifest.manifest_id,
            "gc: a commit landed mid-sweep; keeping objects it references"
        );
        report.objects_skipped_live += named.len() as u64;
        candidates.retain(|(key, _, _)| !named.contains(key));
    }
    Ok(())
}

/// The fence for a sweep's batches of deletes, held once what is left to delete has been checked
/// against the manifest the pointer names.
///
/// Under the fence a batch reads only the pointer. If it names the manifest last checked, nothing
/// landed since and the batch deletes. If not, the fence is let go and the caller checks what is
/// left against the latest manifest outside it, since commits wait on the fence; past
/// [`BATCH_CHECKS_OUTSIDE_THE_FENCE`] such checks in a row, commits are landing faster than a check
/// takes, and the next runs under the fence, which holds them off.
///
/// A table dropped and created again at this path is caught only when its pointer names a lower id
/// than the one checked: the sweep then stops. One that has reached the same id is not told apart,
/// since the manifest the handle holds does not keep the hash of its list to compare with the
/// pointer's.
pub(super) struct BatchFence<'a> {
    inner: &'a SupertableInner,
    /// The id of the manifest what is left was last checked against.
    checked: Option<u64>,
    checks_outside: usize,
}

/// What a batch does next.
pub(super) enum Batch<'a> {
    /// Nothing landed since the last check: delete.
    Delete(Sweeping<'a>),
    /// Check what is left against this manifest, outside the fence, then ask again.
    Check(Arc<ManifestSnapshot>),
    /// Check what is left against this manifest under the fence, then delete.
    CheckThenDelete(Arc<ManifestSnapshot>, Sweeping<'a>),
}

impl<'a> BatchFence<'a> {
    /// `checked` is the id of the manifest the handle holds and what is left was checked against,
    /// if it was.
    pub(super) fn new(inner: &'a SupertableInner, checked: Option<u64>) -> Self {
        Self {
            inner,
            checked,
            checks_outside: 0,
        }
    }

    /// The id of the manifest what is left was last checked against.
    pub(super) fn checked(&self) -> Option<u64> {
        self.checked
    }

    pub(super) async fn next(
        &mut self,
        storage: &dyn StorageProvider,
    ) -> Result<Batch<'a>, GcError> {
        if let Some(checked) = self.checked {
            let sweeping = self.inner.reclaim_fence.sweep().await;
            if let Some(pointer) = committed_pointer(storage).await? {
                // A commit stores the pointer before the handle takes its manifest, and ids never
                // go back: a pointer below the checked id is a table dropped and created again at
                // this path, its ids counted from the start. The handle refreshes only forward, so
                // every check would run against the dropped table's manifest; nothing more is
                // deleted through it.
                if pointer.manifest_id < checked {
                    sweeping.release();
                    return Err(GcError::Storage(StorageError::Permanent {
                        uri: POINTER_PATH.to_string(),
                        source: format!(
                            "the pointer went back from manifest {checked} to {}: the table was \
                             replaced",
                            pointer.manifest_id
                        )
                        .into(),
                    }));
                }
                if pointer.manifest_id == checked {
                    self.checks_outside = 0;
                    return Ok(Batch::Delete(sweeping));
                }
            }
            if self.checks_outside >= BATCH_CHECKS_OUTSIDE_THE_FENCE {
                debug!(
                    checks = self.checks_outside,
                    "gc: commits kept landing during the check; checking under the fence"
                );
                self.checks_outside = 0;
                let latest = self.refresh().await?;
                return Ok(Batch::CheckThenDelete(latest, sweeping));
            }
            sweeping.release();
        }
        self.checks_outside += 1;
        Ok(Batch::Check(self.refresh().await?))
    }

    async fn refresh(&mut self) -> Result<Arc<ManifestSnapshot>, GcError> {
        refresh_to_committed(self.inner).await?;
        let latest = self.inner.manifest.load_full();
        self.checked = Some(latest.manifest_id);
        Ok(latest)
    }
}

/// Which of `keys` `manifest` names, found without building the keep-set. On a view holding every
/// superfile it is what [`live_set`] keeps of them; on a partial view it keeps every superfile
/// and sidecar key, where the keep-set reads every part to name them. A batch of deletes is
/// checked this way against each manifest that lands while the sweep runs, outside the fence:
/// walking the list and the superfiles costs no allocation per superfile, and an object the list
/// points to is read again only once its reference moved.
async fn named_among(
    inner: &SupertableInner,
    storage: &Arc<dyn StorageProvider>,
    manifest: &ManifestSnapshot,
    keys: &HashSet<&str>,
    pointed: &mut PointedTo,
) -> Result<HashSet<String>, GcError> {
    let list = manifest_uri(manifest.manifest_id);
    let mut named: HashSet<String> = list_refs(manifest)
        .chain([POINTER_PATH, list.as_str()])
        .filter(|uri| keys.contains(uri))
        .map(str::to_owned)
        .collect();

    // Superfiles by the uuid their key carries, tombstone sidecars by the superfile's id: the two
    // differ. A uuid match is confirmed against the entry's own key, which may carry a stem.
    let mut data: HashMap<Uuid, Vec<&str>> = HashMap::new();
    let mut tombstones: HashMap<Uuid, Vec<&str>> = HashMap::new();
    for &key in keys {
        if let Some(uri) = SuperfileUri::from_storage_path(key) {
            data.entry(uri.0).or_default().push(key);
        } else if let Some(id) = WalStore::tombstones_superfile(key) {
            tombstones.entry(id).or_default().push(key);
        }
    }
    if !data.is_empty() || !tombstones.is_empty() {
        for sf in manifest.get_all_superfiles() {
            if let Some(candidates) = data.get(&sf.uri.0) {
                let path = sf.storage_path();
                named.extend(
                    candidates
                        .iter()
                        .filter(|key| **key == path)
                        .map(|key| (*key).to_owned()),
                );
            }
            if let Some(candidates) = tombstones.get(&sf.superfile_id) {
                let path = WalStore::tombstones_path(sf.superfile_id);
                named.extend(
                    candidates
                        .iter()
                        .filter(|key| **key == path)
                        .map(|key| (*key).to_owned()),
                );
            }
        }
        // A view that holds only some superfiles cannot tell an orphan, or its sidecar, from one
        // it does not hold.
        if manifest.complete_flat_superfiles().is_none() {
            named.extend(data.values().flatten().map(|key| (*key).to_owned()));
            named.extend(tombstones.values().flatten().map(|key| (*key).to_owned()));
        }
        let pending = pointed.pending_drain(inner, storage, manifest).await?;
        named.extend(
            keys.iter()
                .filter(|key| pending.contains(**key))
                .map(|key| (*key).to_owned()),
        );
    }
    if keys
        .iter()
        .any(|key| key.starts_with(SLOW_VECTOR_STATE_STORAGE_PREFIX))
    {
        let graphs = pointed.graphs(storage, manifest).await?;
        named.extend(
            keys.iter()
                .filter(|key| graphs.contains(**key))
                .map(|key| (*key).to_owned()),
        );
    }
    if keys
        .iter()
        .any(|key| key.starts_with(TERM_INDEX_STORAGE_PREFIX))
    {
        let slices = pointed.term_index(storage, manifest).await?;
        named.extend(
            keys.iter()
                .filter(|key| slices.contains(**key))
                .map(|key| (*key).to_owned()),
        );
    }
    Ok(named)
}

/// Delete storage objects not referenced by the current manifest once they are
/// older than `safety_gap`. Supersedes inline post-commit deletes so readers
/// pinned to an older snapshot cannot lose bytes mid-fetch.
///
/// Listing and deleting are not atomic against a commit, so liveness is resolved twice — once
/// before listing and once more before deleting — and an object referenced by either version is
/// kept. Unioning the two keep-sets rather than replacing the first is the point: a commit that
/// lands mid-sweep would otherwise fall between them.
///
/// The same listing doubles as an integrity check: a superfile the committed manifest references
/// but storage does not hold is data already lost, and every read or compaction touching it fails
/// from then on. It runs on every sweep, as the keep-set names every superfile the manifest lists.
/// This sweep serves [`Supertable::gc`], which `optimize` calls once per table per maintenance
/// pass; the deferred sweep a commit schedules never lists (see [`superseded`]), so ingest never
/// pays for the check. On a healthy table it costs one pass over the keep-set and a counter:
///
/// ```text
///   list every prefix ── count the referenced superfiles `data/` returned
///        │                 (a counter, no allocation; equal to the referenced total when healthy)
///        ▼ came up short
///   re-list `data/`, HEAD each referenced key it lacks          (rare path, probes capped)
///        │
///        ▼
///   re-read the pointer ── manifest moved? keep only keys the newer one still references
///        │
///        ▼
///   log the survivors at `error`
/// ```
///
/// The HEAD runs before that pointer re-read on purpose. A key the HEAD found absent, and that a
/// manifest read afterwards still references, was missing while committed: that is loss. Probing
/// after the re-read would open a window in which a compaction drops the key, a concurrent sweep
/// reclaims it, and this sweep reports the legitimate reclaim as loss.
pub(super) async fn gc_storage_sweep_for_inner(
    inner: &SupertableInner,
    safety_gap: Duration,
) -> Result<GcReport, GcError> {
    let storage = inner.options.storage.clone().ok_or(GcError::NoStorage)?;

    refresh_to_committed(inner).await?;

    let mut pointed = PointedTo::default();
    let LiveSet {
        uris: live_uris,
        manifest_id: live_manifest_id,
    } = live_set(inner, &storage, &mut pointed).await?;

    let cutoff = SystemTime::now()
        .checked_sub(safety_gap)
        .unwrap_or(SystemTime::UNIX_EPOCH);

    let mut report = GcReport::default();

    let prefixes = [
        MANIFEST_DIR,
        MANIFEST_PARTS_DIR,
        MANIFEST_SUMMARIES_DIR,
        MANIFEST_ROLLUPS_DIR,
        SLOW_VECTOR_STATE_STORAGE_PREFIX,
        TERM_INDEX_STORAGE_PREFIX,
        // Tombstone sidecars under `superfiles/` (live set includes the
        // paths for current superfiles; orphans age out past the safety gap).
        SUPERFILES_DIR,
        SUPERFILE_DATA_DIR,
    ];

    let mut candidates: Vec<(String, u64, SystemTime)> = Vec::new();
    // Referenced superfiles the `data/` listing returned. Only a shortfall against the referenced
    // total sends the sweep down the integrity path below.
    let mut listed_referenced_superfiles = 0usize;
    // Every prefix is listed at once: one after another they were a serial
    // chain of paged LISTs, three quarters of a second after a large
    // compaction. The listings are still read in prefix order.
    let listings = try_join_all(
        prefixes
            .iter()
            .map(|prefix| storage.list_with_prefix_metadata(prefix)),
    )
    .await?;
    for (prefix, entries) in prefixes.into_iter().zip(listings) {
        // Decided once per prefix. Every referenced key `data/` returns is a superfile.
        let count_referenced = prefix == SUPERFILE_DATA_DIR;
        for (key, meta) in entries {
            if live_uris.contains(&key) {
                if count_referenced {
                    listed_referenced_superfiles += 1;
                }

                report.objects_skipped_live += 1;
                continue;
            }
            if meta.last_modified >= cutoff {
                report.objects_skipped_too_new += 1;
                continue;
            }
            candidates.push((key, meta.size, meta.last_modified));
        }
    }

    // Only superfile keys end in the suffix: the pointer, manifest lists and parts, sidecars and
    // index blobs never do. Were one to, the check would only re-list and HEAD it (finding it
    // present), never report it.
    let referenced_superfiles = live_uris
        .iter()
        .filter(|key| key.ends_with(SUPERFILE_KEY_SUFFIX))
        .count();

    let mut absent = if listed_referenced_superfiles < referenced_superfiles {
        absent_superfiles(&storage, &live_uris).await?
    } else {
        AbsentSuperfiles::default()
    };

    // Nothing is deleted until the listing is complete and the pointer has been re-read once more,
    // so candidates accumulate across every prefix first. That also keeps the re-read below at one
    // probe per sweep rather than one per prefix.
    //
    // The first keep-set is spent at this point and holds a `String` per referenced object, so
    // release it rather than carry it alongside the second.
    drop(live_uris);

    // Absent superfiles are loss only if the manifest still references them once the HEADs above
    // ran: re-read the pointer and, if the manifest moved, rebuild the keep-set once, outside the
    // fence, and keep what it references. A commit that landed while the listing ran is otherwise
    // caught by the first batch's check below. A re-check can only remove candidates, never add,
    // so a partial view keeps more than it should rather than deleting something it cannot see.
    let mut checked_manifest_id = live_manifest_id;
    if !absent.is_empty() {
        refresh_to_committed(inner).await?;
        if inner.manifest.load().manifest_id != live_manifest_id {
            let recheck = live_set(inner, &storage, &mut pointed).await?;
            checked_manifest_id = recheck.manifest_id;
            absent.retain_referenced(&recheck.uris);
            let before = candidates.len();
            candidates.retain(|(key, _, _)| !recheck.uris.contains(key));
            report.objects_skipped_live += (before - candidates.len()) as u64;
        }
    }
    absent.report(checked_manifest_id);

    // A commit may also land between two batches of deletes: what is left is checked against
    // each manifest that lands, outside the fence, before the batch it falls in is deleted. Under
    // the fence a batch reads only the pointer (see `BatchFence`). A batch holds the fence until
    // its slowest DELETE returns: a commit on the handle waits at most that one wave, and a sweep
    // takes one wave per `RECLAIM_GATE_BATCH` objects, each as long as its slowest delete. That is
    // slower than one stream over every object, which keeps `RECLAIM_CONCURRENCY` deletes in flight
    // throughout.
    let mut fence = BatchFence::new(inner, Some(checked_manifest_id));
    let mut young_superfiles_deleted = 0u64;
    let now = SystemTime::now();
    while !candidates.is_empty() {
        let sweeping = loop {
            match fence.next(storage.as_ref()).await? {
                Batch::Delete(sweeping) => break sweeping,
                Batch::Check(latest) => {
                    keep_named(
                        inner,
                        &storage,
                        &latest,
                        &mut candidates,
                        &mut pointed,
                        &mut report,
                    )
                    .await?;
                }
                Batch::CheckThenDelete(latest, sweeping) => {
                    keep_named(
                        inner,
                        &storage,
                        &latest,
                        &mut candidates,
                        &mut pointed,
                        &mut report,
                    )
                    .await?;
                    break sweeping;
                }
            }
        };
        let listed: HashMap<String, (u64, SystemTime)> = candidates
            .drain(..candidates.len().min(RECLAIM_GATE_BATCH))
            .map(|(key, size, last_modified)| (key, (size, last_modified)))
            .collect();
        // Empty only when the check took every candidate left, so the sweep is done.
        if listed.is_empty() {
            sweeping.release();
            break;
        }
        checked_manifest_id = fence.checked().unwrap_or(checked_manifest_id);
        let keys: Vec<String> = listed.keys().cloned().collect();
        let manifest_id = checked_manifest_id;
        delete_objects(
            inner,
            &storage,
            sweeping,
            keys,
            // Older than the safety gap when listed. A copy another process uploaded again since
            // the listing is not checked for, and is deleted.
            &HashMap::new(),
            |key, result| match result {
                Ok(_) => {
                    let (size, last_modified) = listed[&key];
                    report.objects_deleted += 1;
                    report.bytes_freed += size;
                    let age = now.duration_since(last_modified).unwrap_or_default();
                    if age < YOUNG_SUPERFILE_DELETE_AGE && key.ends_with(SUPERFILE_KEY_SUFFIX) {
                        young_superfiles_deleted += 1;
                        info!(
                            object = %key,
                            bytes = size,
                            age_secs = age.as_secs(),
                            manifest_id,
                            "gc: deleted a young superfile unreferenced by the committed manifest"
                        );
                    }
                }
                Err(e) => {
                    warn!(object = %key, error = %e, "gc: failed to delete orphan object");
                    report.delete_errors += 1;
                }
            },
        )
        .await;
    }

    // A routine sweep stays at `debug`. One that deleted a young superfile (only possible with a
    // gap shorter than a commit can take) or failed a delete is the one worth reading.
    if young_superfiles_deleted > 0 || report.delete_errors > 0 {
        info!(
            deleted = report.objects_deleted,
            young_superfiles_deleted,
            bytes_freed = report.bytes_freed,
            delete_errors = report.delete_errors,
            manifest_id = checked_manifest_id,
            "gc sweep complete"
        );
    } else {
        debug!(
            deleted = report.objects_deleted,
            bytes_freed = report.bytes_freed,
            manifest_id = checked_manifest_id,
            "gc sweep complete"
        );
    }
    Ok(report)
}

/// Referenced superfiles the sweep's listing did not return, split by whether a HEAD confirmed
/// them absent. Every key is still subject to the caller's manifest re-check before it is reported.
#[derive(Debug, Default)]
struct AbsentSuperfiles {
    /// A HEAD answered `NotFound`.
    confirmed: Vec<String>,
    /// Past [`MAX_MISSING_SUPERFILE_PROBES`], never probed. Reported as a count, not by name.
    unprobed: Vec<String>,
}

impl AbsentSuperfiles {
    fn is_empty(&self) -> bool {
        self.confirmed.is_empty() && self.unprobed.is_empty()
    }

    /// Keep only keys the newer manifest still references. One it dropped was reclaimed by a
    /// concurrent sweep after a compaction removed it: a legitimate delete, not loss. A newer
    /// manifest seen only in part drops keys it cannot see, which under-reports rather than
    /// reports loss on a guess.
    fn retain_referenced(&mut self, referenced: &HashSet<String>) {
        self.confirmed.retain(|key| referenced.contains(key));
        self.unprobed.retain(|key| referenced.contains(key));
    }

    /// One `error` per confirmed key, plus one for the unprobed remainder. Keep the message text
    /// stable: operators alert on it.
    fn report(&self, manifest_id: u64) {
        for key in &self.confirmed {
            error!(
                object = %key,
                manifest_id,
                "manifest references a superfile missing from storage"
            );
        }
        if !self.unprobed.is_empty() {
            error!(
                unprobed = self.unprobed.len(),
                manifest_id,
                "manifest references a superfile missing from storage: more than the sweep probes"
            );
        }
    }
}

/// Re-list `data/` and HEAD each referenced superfile it lacks, at most
/// [`MAX_MISSING_SUPERFILE_PROBES`] of them; the rest are kept as unprobed. Only called when the
/// sweep's own listing came up short, so the key set built here costs nothing on a healthy table.
///
/// A HEAD that finds the object means the listing raced a write and nothing is lost. One that fails
/// for another reason is no evidence either way; the next explicit sweep probes the key again.
async fn absent_superfiles(
    storage: &Arc<dyn StorageProvider>,
    referenced: &HashSet<String>,
) -> Result<AbsentSuperfiles, GcError> {
    let listed: HashSet<String> = storage
        .list_with_prefix(SUPERFILE_DATA_DIR)
        .await?
        .into_iter()
        .collect();

    let mut absent = AbsentSuperfiles::default();
    let mut probes = 0usize;

    for key in referenced
        .iter()
        .filter(|key| key.ends_with(SUPERFILE_KEY_SUFFIX) && !listed.contains(*key))
    {
        if probes == MAX_MISSING_SUPERFILE_PROBES {
            absent.unprobed.push(key.clone());
            continue;
        }

        probes += 1;

        match storage.head(key).await {
            Err(StorageError::NotFound { .. }) => absent.confirmed.push(key.clone()),
            Ok(_) => {}
            Err(e) => warn!(
                object = %key,
                error = %e,
                "gc: could not confirm a superfile the listing did not return"
            ),
        }
    }

    Ok(absent)
}

#[cfg(test)]
mod tests {
    use std::{collections::HashMap, sync::Arc};

    use bytes::Bytes;
    use tempfile::tempdir;
    use tracing::Level;
    use uuid::Uuid;

    use super::*;
    use crate::{
        storage::{LocalFsStorageProvider, PrefixedStorageProvider, StorageProvider},
        superfile::vector::hnsw::{Hnsw, HnswParams, Sq16Scorer},
        supertable::{
            SupertableOptions,
            error::CommitError,
            gc::fence::{PublishTicket, ReclaimFence},
            manifest::{
                ManifestSnapshot, ScalarStats, SuperfileEntry, SuperfileUri,
                list::{
                    FORMAT_VERSION, Manifest, ManifestPartEntry, PartitionStrategy, RoutingRef,
                },
                part::{ContentHash, PartId},
                rollups::{RollupsAt, RollupsRef, rollups_uri},
                summaries::{SummariesRef, summaries_uri},
            },
            query::{fine_graph_cache::GraphRole, fine_graph_store::GraphBase},
            schema::FieldId,
            slow_vector_state,
        },
        test_helpers::{build_title_batch, capture_logs, default_supertable_options},
    };

    /// The hidden vector index sweeps through a `PrefixedStorageProvider`, which
    /// strips its sub-prefix on list. Its keys therefore reach the cache
    /// drop-through in the same `data/seg-<uuid>.sf.parquet` shape as the user
    /// table's, so the sweep drops the right entry from the shared cache.
    #[tokio::test]
    async fn keys_listed_through_a_prefixed_provider_parse_as_superfile_uris() {
        let dir = tempdir().expect("tempdir");
        let root: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let prefixed: Arc<dyn StorageProvider> = Arc::new(PrefixedStorageProvider::new(
            Arc::clone(&root),
            "hidden-index-prefix/",
        ));
        let uri = SuperfileUri::new_v4();
        prefixed
            .put_atomic(&uri.storage_path(), bytes::Bytes::from_static(b"superfile"))
            .await
            .expect("put");

        let listed = prefixed
            .list_with_prefix_metadata(SUPERFILE_DATA_DIR)
            .await
            .expect("list");
        assert_eq!(listed.len(), 1, "the prefixed listing sees its own object");
        assert_eq!(
            SuperfileUri::from_storage_path(&listed[0].0),
            Some(uri),
            "prefix-stripped key parses back to the URI GC must drop"
        );
    }

    /// Bucket count for a minimal hash-partitioned manifest list fixture.
    const TEST_HASH_BUCKETS: u32 = 1;

    /// ManifestSnapshot id for a single-list live-set fixture.
    const TEST_MANIFEST_ID: u64 = 0;

    /// Vectors in, and dimensions of, the router graph [`write_router_head`] writes: one unit
    /// vector per axis.
    const TEST_GRAPH_DIM: u32 = 4;

    /// Store a router graph head naming `base_hash` as its base and `step_hash` as its one step.
    async fn write_router_head(
        storage: &dyn StorageProvider,
        base_hash: ContentHash,
        step_hash: ContentHash,
    ) -> RoutingRef {
        let dim = TEST_GRAPH_DIM as usize;
        let vectors: Vec<Vec<f32>> = (0..dim)
            .map(|i| {
                let mut v = vec![0.0; dim];
                v[i] = 1.0;
                v
            })
            .collect();
        let graph = Hnsw::build_serial(
            &Sq16Scorer::from_unit_vectors(&vectors, dim),
            HnswParams::default(),
        );
        let keys = (0..TEST_GRAPH_DIM)
            .map(|i| Some((Uuid::from_u128(1), None, i)))
            .collect();
        let base = GraphBase::new(keys, graph).expect("base");
        let mut head = GraphHead::of_base(
            GraphRole::Router,
            FieldId(1),
            TEST_GRAPH_DIM,
            base_hash,
            1,
            &base,
        );
        head.steps.push((step_hash, 1));
        slow_vector_state::write_resident_index_blob(storage, head.to_bytes())
            .await
            .expect("write head")
    }

    fn opts() -> Arc<SupertableOptions> {
        Arc::new(default_supertable_options())
    }

    fn sf_entry(uri: SuperfileUri) -> Arc<SuperfileEntry> {
        Arc::new(SuperfileEntry {
            constant_columns: None,
            physical_schema: None,
            stem: None,
            birth_version: 0,
            superfile_id: Uuid::new_v4(),
            uri,
            n_docs: 1,
            id_min: 0,
            id_max: 0,
            scalar_stats: ScalarStats::default(),
            fts_summary: HashMap::new(),
            vector_summary: HashMap::new(),
            partition_key: vec![],
            partition_hint: None,
            vector_layout: crate::superfile::vector::layout::VectorLayout::Ivf,
            subsection_offsets: None,
        })
    }

    /// [`build_live_set`] with every superfile `manifest` holds named, as
    /// the sweep names them.
    fn keep_set(manifest: &ManifestSnapshot) -> HashSet<String> {
        let mut live = build_live_set(manifest);
        name_superfiles(&mut live, manifest.get_all_superfiles());
        live
    }

    #[test]
    fn build_live_set_contains_pointer_and_manifest_uri() {
        let manifest = ManifestSnapshot::empty(opts());
        let live = keep_set(&manifest);
        assert!(live.contains(POINTER_PATH));
        assert!(live.contains(&manifest_uri(manifest.manifest_id)));
    }

    #[test]
    fn build_live_set_contains_superfile_uris() {
        let uri = SuperfileUri::new_v4();
        let manifest = ManifestSnapshot::empty(opts()).with_appended(vec![sf_entry(uri)]);
        let live = keep_set(&manifest);
        assert!(live.contains(&uri.storage_path()));
    }

    /// The keep-set names a source-named superfile by the key it actually
    /// lives at, not the unnamed key its uuid alone would give — the one
    /// mismatch that would make the sweep delete live data. And the cache
    /// drop-through parses that key back to the uri, so the local copy goes
    /// with the object.
    #[test]
    fn build_live_set_names_a_source_named_superfile_by_its_stem_key() {
        let uri = SuperfileUri::new_v4();
        let mut entry = (*sf_entry(uri)).clone();
        entry.stem = Some("customers".into());
        let named_key = entry.storage_path();
        assert_eq!(named_key, format!("data/customers-{}.sf.parquet", uri.0));

        let manifest = ManifestSnapshot::empty(opts()).with_appended(vec![Arc::new(entry)]);
        let live = keep_set(&manifest);
        assert!(live.contains(&named_key), "the named key is what is kept");
        assert!(
            !live.contains(&uri.storage_path()),
            "the unnamed key is not where the bytes are, so it must not be what is kept"
        );
        assert_eq!(
            SuperfileUri::from_storage_path(&named_key),
            Some(uri),
            "eviction parses the named key back to the cache's uri"
        );
    }

    /// A manifest whose one part is listed but not loaded, naming
    /// `summaries` as the part's section and its rollups where `rollups`
    /// says.
    fn lazy_part_manifest(
        storage: Arc<dyn StorageProvider>,
        summaries: Option<SummariesRef>,
        rollups: RollupsAt,
    ) -> ManifestSnapshot {
        let part_id = PartId::new_v4();
        ManifestSnapshot::new(
            TEST_MANIFEST_ID,
            opts(),
            Vec::new(),
            Some(storage),
            Some(Manifest {
                tombstone_seqs: Default::default(),
                superseded_cells: Default::default(),
                split_checks: Default::default(),
                idempotency: Default::default(),
                format_version: FORMAT_VERSION.into(),
                manifest_id: TEST_MANIFEST_ID,
                options_hash: ContentHash::of(b"options"),
                schema: None,
                id_column: "_id".into(),
                commit_token: Uuid::nil(),
                parent_manifest_id: None,
                partition_strategy: PartitionStrategy::Hash {
                    column: "_id".into(),
                    n_buckets: TEST_HASH_BUCKETS,
                },
                vector_index_storage_prefix: None,
                companions: Default::default(),
                global_vector_index: None,
                drained_ranges: Default::default(),
                deleted_user_ids_inline: None,
                slow_vector_state_uri: None,
                slow_vector_state_content_hash: None,
                slow_vector_state_centroids: None,
                slow_vector_state_graphs: None,
                slow_vector_state_centroid_graph: None,
                slow_vector_state_centroid_graph_last: None,
                term_index: None,
                term_index_complete: false,
                parts: vec![ManifestPartEntry {
                    rollups,
                    part_id,
                    uri: format!("manifest-parts/part-{part_id}.avro.zst"),
                    n_superfiles: 1,
                    size_bytes_compressed: 1,
                    size_bytes_uncompressed: 1,
                    content_hash: ContentHash::of(b"part"),
                    routing: None,
                    id_range: (0, 0),
                    scalar_stats_agg: Default::default(),
                    fts_summary_agg: Default::default(),
                    fts_length_totals: None,
                    summaries,
                }],
            }),
        )
    }

    /// A part's summaries section is live while the list names it: the
    /// sweep lists its prefix, so a section not in the keep-set is deleted.
    #[test]
    fn build_live_set_contains_a_part_s_summaries_section() {
        let dir = tempdir().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let section = SummariesRef {
            uri: "manifest-summaries/summ-abc.bin".into(),
            content_hash: ContentHash::of(b"section"),
            size_bytes: 7,
        };
        let manifest = lazy_part_manifest(storage, Some(section.clone()), RollupsAt::Inline);

        let live = keep_set(&manifest);
        assert!(live.contains(&section.uri));
    }

    /// A part's rollups object is live while the list names it, read or not:
    /// a handle that could not read it still names it, so the sweep, which
    /// lists the object's prefix, must keep it for the handles that can.
    #[test]
    fn build_live_set_contains_a_part_s_rollups_object() {
        for stored in [true, false] {
            let dir = tempdir().expect("tempdir");
            let storage: Arc<dyn StorageProvider> =
                Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
            let reference = RollupsRef {
                uri: rollups_uri(&ContentHash::of(b"rollups")),
                content_hash: ContentHash::of(b"rollups"),
                size_bytes: 7,
            };
            let rollups = if stored {
                RollupsAt::Stored(reference.clone())
            } else {
                RollupsAt::Unread(reference.clone())
            };
            let manifest = lazy_part_manifest(storage, None, rollups);

            let live = keep_set(&manifest);
            assert!(live.contains(&reference.uri), "stored {stored}");
        }
    }

    /// A section no list names is swept, and the one the list names stays.
    #[test]
    fn a_sweep_deletes_an_orphaned_summaries_section_and_keeps_the_live_one() {
        let dir = tempdir().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let st = table_with_superfiles(&storage, &["alphatoken marker"]);
        let live = st
            .inner()
            .manifest
            .load()
            .get_all_list_entries()
            .iter()
            .filter_map(|entry| entry.summaries.as_ref().map(|section| section.uri.clone()))
            .next()
            .expect("a user part names its section");
        let orphan = summaries_uri(&ContentHash::of(b"an orphaned section"));
        std::fs::write(dir.path().join(&orphan), b"an orphaned section").expect("write orphan");
        assert!(dir.path().join(&live).exists());

        let (report, _) = sweep_logging(&st);

        assert!(!dir.path().join(&orphan).exists(), "{report:?}");
        assert!(dir.path().join(&live).exists(), "{report:?}");
    }

    #[test]
    fn build_live_set_does_not_contain_older_manifest_uris() {
        let uri = SuperfileUri::new_v4();
        let manifest = ManifestSnapshot::empty(opts()).with_appended(vec![sf_entry(uri)]);
        assert_eq!(manifest.manifest_id, 1);
        let live = keep_set(&manifest);
        assert!(!live.contains(&manifest_uri(0)));
        assert!(!live.contains(&manifest_uri(2)));
    }

    /// The slow-CAS entry blob referenced from the list is live; anything
    /// else under its prefix (superseded drains, orphans from a crash
    /// between PUT and stamp) is sweepable, and a ref-less manifest keeps
    /// nothing there.
    #[test]
    fn build_live_set_contains_slow_vector_state_blob() {
        let dir = tempdir().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let hash = ContentHash::of(b"slow state");
        let uri = slow_vector_state::storage_path(&hash);
        let section_hash = ContentHash::of(b"slow state centroid section");
        let section_uri = slow_vector_state::storage_path(&section_hash);
        let orphan = slow_vector_state::storage_path(&ContentHash::of(b"orphan"));
        let manifest = ManifestSnapshot::new(
            TEST_MANIFEST_ID,
            opts(),
            Vec::new(),
            Some(storage),
            Some(Manifest {
                tombstone_seqs: Default::default(),
                superseded_cells: Default::default(),
                split_checks: Default::default(),
                idempotency: Default::default(),
                format_version: FORMAT_VERSION.into(),
                manifest_id: TEST_MANIFEST_ID,
                options_hash: ContentHash::of(b"options"),
                schema: None,
                id_column: "_id".into(),
                commit_token: Uuid::nil(),
                parent_manifest_id: None,
                partition_strategy: PartitionStrategy::Hash {
                    column: "_id".into(),
                    n_buckets: TEST_HASH_BUCKETS,
                },
                vector_index_storage_prefix: None,
                companions: Default::default(),
                global_vector_index: None,
                drained_ranges: Default::default(),
                deleted_user_ids_inline: None,
                slow_vector_state_uri: Some(uri.clone()),
                slow_vector_state_content_hash: Some(hash),
                slow_vector_state_centroids: Some(RoutingRef {
                    uri: section_uri.clone(),
                    content_hash: section_hash,
                }),
                slow_vector_state_graphs: None,
                slow_vector_state_centroid_graph: None,
                slow_vector_state_centroid_graph_last: None,
                term_index: None,
                term_index_complete: false,
                parts: Vec::new(),
            }),
        );
        let live = keep_set(&manifest);
        assert!(live.contains(&uri), "referenced blob must be live");
        assert!(
            live.contains(&section_uri),
            "referenced centroid section must be live"
        );
        assert!(
            !live.contains(&orphan),
            "unreferenced blob must be sweepable"
        );

        // A manifest without a ref keeps nothing under the prefix live.
        let bare = ManifestSnapshot::empty(opts());
        let live = keep_set(&bare);
        assert!(!live.contains(&uri));
    }

    /// Files named by a pending drain checkpoint stay live; a settled blob adds none.
    #[tokio::test(flavor = "multi_thread")]
    async fn live_set_keeps_pending_checkpoint_files_only() {
        let dir = tempdir().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let st =
            Supertable::create(default_supertable_options().with_storage(Arc::clone(&storage)))
                .expect("create");
        let pinned = sf_entry(SuperfileUri(Uuid::new_v4()));
        let pending = slow_vector_state::PendingDrainState {
            metadata: b"epoch".to_vec(),
            entries: vec![Arc::clone(&pinned)],
        };
        let checkpoint = slow_vector_state::write_state_for_stamp(
            storage.as_ref(),
            None,
            &[],
            Some(&pending),
            None,
            None,
        )
        .await
        .expect("checkpoint");
        let settled = slow_vector_state::write_state(storage.as_ref(), None, &[], None)
            .await
            .expect("settled");
        // One across both: a moved blob is read again, not served from the first read.
        let mut pointed = PointedTo::default();
        for (published, kept) in [(checkpoint, true), (settled, false)] {
            let manifest = st.inner().manifest.load_full().with_slow_vector_state(
                published.uri,
                published.content_hash,
                published.centroids,
                None,
                None,
            );
            st.inner().manifest.store(Arc::new(manifest));
            let live = live_set(st.inner(), &storage, &mut pointed)
                .await
                .expect("live set");
            assert_eq!(live.uris.contains(&pinned.storage_path()), kept);
        }
    }

    /// A head names its base and steps; a graph stored whole and a missing
    /// object name nothing.
    #[tokio::test]
    async fn a_centroid_graph_head_names_its_base_and_steps() {
        let dir = tempdir().expect("tempdir");
        let storage = LocalFsStorageProvider::new(dir.path()).expect("provider");
        let base_hash = ContentHash::of(b"base");
        let step_hash = ContentHash::of(b"step");
        let head_ref = write_router_head(&storage, base_hash, step_hash).await;
        assert_eq!(
            centroid_graph_objects(&storage, &head_ref)
                .await
                .expect("head"),
            vec![
                slow_vector_state::storage_path(&base_hash),
                slow_vector_state::storage_path(&step_hash)
            ]
        );

        let whole = slow_vector_state::write_resident_index_blob(&storage, b"INFCGR01...".to_vec())
            .await
            .expect("write section");
        assert!(
            centroid_graph_objects(&storage, &whole)
                .await
                .expect("section")
                .is_empty()
        );
        let missing = RoutingRef {
            uri: slow_vector_state::storage_path(&ContentHash::of(b"missing")),
            content_hash: ContentHash::of(b"missing"),
        };
        assert!(
            centroid_graph_objects(&storage, &missing)
                .await
                .expect("missing")
                .is_empty()
        );
    }

    /// A swept graph base that the base manifest's head names too gives the attempt up once per
    /// batch that deleted it: the caller puts it back, and a later batch that deletes it again is
    /// checked again. One nobody puts back lands on the next attempt, as without the fence. Over a
    /// base manifest naming no head, every attempt is given up. A base head that is gone, swept
    /// with its graph by a sweep that did not see the base, is taken to name the graph base: given
    /// up once, then it lands. Taking it to name nothing gave up every attempt.
    #[test]
    fn a_swept_object_the_base_names_gives_up_one_attempt_per_batch() {
        let dir = tempdir().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let st = table_with_superfiles(&storage, &["alpha"]);
        let graph_base_hash = ContentHash::of(b"graph base");
        let graph_base = slow_vector_state::storage_path(&graph_base_hash);
        let (base_head, new_head) = st.block_on_query(async {
            (
                write_router_head(storage.as_ref(), graph_base_hash, ContentHash::of(b"old")).await,
                write_router_head(storage.as_ref(), graph_base_hash, ContentHash::of(b"new")).await,
            )
        });
        let without_head = st.inner().manifest.load_full();
        let with_head = |head: &RoutingRef| {
            let state = ContentHash::of(b"state");
            let centroids = ContentHash::of(b"centroids");
            without_head.with_slow_vector_state(
                slow_vector_state::storage_path(&state),
                state,
                RoutingRef {
                    uri: slow_vector_state::storage_path(&centroids),
                    content_hash: centroids,
                },
                None,
                Some(head.clone()),
            )
        };
        let (base, manifest) = (with_head(&base_head), with_head(&new_head));
        let fence = Arc::new(ReclaimFence::default());
        let publish = |ticket: &PublishTicket, base: &ManifestSnapshot| {
            st.block_on_query(
                ticket.publish(storage.as_ref(), base, &manifest, &[], async {
                    Ok::<_, CommitError>(())
                }),
            )
        };
        let refused = |result: Result<(), CommitError>, why: &str| {
            assert!(
                matches!(&result, Err(CommitError::SweptObject { uri }) if *uri == graph_base),
                "{why}: {result:?}"
            );
        };
        // A batch of a sweep deletes the graph base, stored or not.
        let sweep = || {
            st.block_on_query(async {
                let mut sweeping = fence.sweep().await;
                sweeping.deleting(Arc::new(HashSet::from([graph_base.clone()])));
                if storage.head(&graph_base).await.is_ok() {
                    storage.delete(&graph_base).await.expect("delete");
                }
            })
        };
        let put_back = || {
            st.block_on_query(storage.put_overwrite(&graph_base, Bytes::from_static(b"base")))
                .expect("put the graph base back")
        };

        let ticket = fence.ticket();
        sweep();
        refused(
            publish(&ticket, &base),
            "the first batch gives the attempt up",
        );
        put_back();
        sweep();
        refused(
            publish(&ticket, &base),
            "a later batch deleted what was put back",
        );
        put_back();
        publish(&ticket, &base).expect("what was put back is stored");

        let ticket = fence.ticket();
        sweep();
        refused(
            publish(&ticket, &base),
            "the batch gives the attempt up once",
        );
        publish(&ticket, &base).expect("nobody puts it back: it lands as without the fence");

        let ticket = fence.ticket();
        sweep();
        refused(publish(&ticket, &without_head), "the base names no head");
        refused(publish(&ticket, &without_head), "still a lost race");

        st.block_on_query(storage.delete(&base_head.uri))
            .expect("sweep the base's head");
        let ticket = fence.ticket();
        sweep();
        refused(
            publish(&ticket, &base),
            "the base's head is gone: given up once",
        );
        publish(&ticket, &base).expect("then it lands as without the fence");
    }

    /// A referenced centroid-router section is live and survives a sweep. The
    /// section lives under the swept `slow-vector-state/` prefix, so if it were
    /// omitted from the live set GC would delete a referenced section and every
    /// subsequent query would silently rebuild the router in memory.
    #[test]
    fn build_live_set_contains_centroid_graph_section() {
        let dir = tempdir().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let hash = ContentHash::of(b"slow state");
        let uri = slow_vector_state::storage_path(&hash);
        let centroid_graph_hash = ContentHash::of(b"centroid router section");
        let centroid_graph_uri = slow_vector_state::storage_path(&centroid_graph_hash);
        let orphan = slow_vector_state::storage_path(&ContentHash::of(b"orphan"));
        let manifest = ManifestSnapshot::new(
            TEST_MANIFEST_ID,
            opts(),
            Vec::new(),
            Some(storage),
            Some(Manifest {
                tombstone_seqs: Default::default(),
                superseded_cells: Default::default(),
                split_checks: Default::default(),
                idempotency: Default::default(),
                format_version: FORMAT_VERSION.into(),
                manifest_id: TEST_MANIFEST_ID,
                options_hash: ContentHash::of(b"options"),
                schema: None,
                id_column: "_id".into(),
                commit_token: Uuid::nil(),
                parent_manifest_id: None,
                partition_strategy: PartitionStrategy::Hash {
                    column: "_id".into(),
                    n_buckets: TEST_HASH_BUCKETS,
                },
                vector_index_storage_prefix: None,
                companions: Default::default(),
                global_vector_index: None,
                drained_ranges: Default::default(),
                deleted_user_ids_inline: None,
                slow_vector_state_uri: Some(uri.clone()),
                slow_vector_state_content_hash: Some(hash),
                slow_vector_state_centroids: None,
                slow_vector_state_graphs: None,
                slow_vector_state_centroid_graph: Some(RoutingRef {
                    uri: centroid_graph_uri.clone(),
                    content_hash: centroid_graph_hash,
                }),
                slow_vector_state_centroid_graph_last: None,
                term_index: None,
                term_index_complete: false,
                parts: Vec::new(),
            }),
        );
        let live = keep_set(&manifest);
        assert!(
            live.contains(&centroid_graph_uri),
            "referenced centroid-router section must be live"
        );
        assert!(
            !live.contains(&orphan),
            "unreferenced blob must still be sweepable"
        );
    }

    /// Runs `hook` on a plain thread the first time the sweep lists `data/` after [`Self::arm`],
    /// before the listing reads anything, and hides `hidden` from every `data/` listing. That puts a
    /// concurrent commit, or a listing that missed an object, exactly where the sweep is most exposed
    /// without any timing assumption. The plain thread matters: a sync commit builds its own runtime.
    struct DataListHook {
        inner: Arc<dyn StorageProvider>,
        hook: std::sync::Mutex<Option<Box<dyn FnOnce() + Send>>>,
        hidden: Option<String>,
        armed: std::sync::atomic::AtomicBool,
        /// Requests the sweep issued while armed, so a test can pin its shape.
        heads: std::sync::atomic::AtomicUsize,
        data_lists: std::sync::atomic::AtomicUsize,
    }

    // `StorageProvider: Debug`, and a boxed closure is not; the wrapper is its inner provider.
    impl std::fmt::Debug for DataListHook {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            self.inner.fmt(f)
        }
    }

    impl DataListHook {
        /// A table handle over `inner` wrapped in the hook, armed once the open's own listings are
        /// done so only the sweep under test sees the hook.
        fn sweeper(
            inner: Arc<dyn StorageProvider>,
            hook: Option<Box<dyn FnOnce() + Send>>,
            hidden: Option<String>,
        ) -> (Arc<Self>, Supertable) {
            let hooked = Arc::new(Self {
                inner,
                hook: std::sync::Mutex::new(hook),
                hidden,
                armed: Default::default(),
                heads: Default::default(),
                data_lists: Default::default(),
            });
            let storage: Arc<dyn StorageProvider> = Arc::clone(&hooked) as _;
            let sweeper =
                Supertable::open(default_supertable_options().with_storage(storage)).expect("open");
            hooked
                .armed
                .store(true, std::sync::atomic::Ordering::Relaxed);
            (hooked, sweeper)
        }

        fn heads(&self) -> usize {
            self.heads.load(std::sync::atomic::Ordering::Relaxed)
        }

        fn data_lists(&self) -> usize {
            self.data_lists.load(std::sync::atomic::Ordering::Relaxed)
        }
    }

    #[async_trait::async_trait]
    impl StorageProvider for DataListHook {
        async fn head(&self, uri: &str) -> Result<crate::storage::ObjectMeta, StorageError> {
            if self.armed.load(std::sync::atomic::Ordering::Relaxed) {
                self.heads
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            self.inner.head(uri).await
        }

        async fn get(
            &self,
            uri: &str,
        ) -> Result<(bytes::Bytes, crate::storage::ObjectMeta), StorageError> {
            self.inner.get(uri).await
        }

        async fn get_if_none_match(
            &self,
            uri: &str,
            etag: &str,
        ) -> Result<Option<(bytes::Bytes, crate::storage::ObjectMeta)>, StorageError> {
            self.inner.get_if_none_match(uri, etag).await
        }

        async fn get_range(
            &self,
            uri: &str,
            range: std::ops::Range<u64>,
        ) -> Result<bytes::Bytes, StorageError> {
            self.inner.get_range(uri, range).await
        }

        async fn put_overwrite(&self, uri: &str, bytes: bytes::Bytes) -> Result<(), StorageError> {
            self.inner.put_overwrite(uri, bytes).await
        }

        async fn put_atomic(
            &self,
            uri: &str,
            bytes: bytes::Bytes,
        ) -> Result<Option<String>, StorageError> {
            self.inner.put_atomic(uri, bytes).await
        }

        async fn put_if_match(
            &self,
            uri: &str,
            bytes: bytes::Bytes,
            expected_etag: Option<&str>,
        ) -> Result<Option<String>, StorageError> {
            self.inner.put_if_match(uri, bytes, expected_etag).await
        }

        async fn put_multipart(
            &self,
            uri: &str,
        ) -> Result<Box<dyn object_store::MultipartUpload>, StorageError> {
            self.inner.put_multipart(uri).await
        }

        async fn delete(&self, uri: &str) -> Result<(), StorageError> {
            self.inner.delete(uri).await
        }

        async fn list_with_prefix_metadata(
            &self,
            prefix: &str,
        ) -> Result<Vec<(String, crate::storage::ObjectMeta)>, StorageError> {
            let armed = self.armed.load(std::sync::atomic::Ordering::Relaxed);
            if armed && prefix == SUPERFILE_DATA_DIR {
                self.data_lists
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let hook = self.hook.lock().expect("hook slot").take();
                if let Some(hook) = hook {
                    let (tx, rx) = tokio::sync::oneshot::channel();
                    std::thread::spawn(move || {
                        hook();
                        let _ = tx.send(());
                    });
                    rx.await.expect("hook thread");
                }
            }
            let mut entries = self.inner.list_with_prefix_metadata(prefix).await?;
            if armed && let Some(hidden) = &self.hidden {
                entries.retain(|(key, _)| key != hidden);
            }
            Ok(entries)
        }
    }

    /// A table over `storage`, committed one title at a time so each title is its own superfile.
    fn table_with_superfiles(storage: &Arc<dyn StorageProvider>, titles: &[&str]) -> Supertable {
        let st = Supertable::create(default_supertable_options().with_storage(Arc::clone(storage)))
            .expect("create");
        for title in titles {
            let mut writer = st.writer().expect("writer");
            writer.append(&build_title_batch(&[title])).expect("append");
            writer.commit().expect("commit");
        }
        st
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

    /// Sweep `st` with no grace, capturing every line it logs at `info` and above.
    ///
    /// A multi-thread runtime, so `block_on` drives the sweep on this thread and the thread-local
    /// subscriber sees its events.
    fn sweep_logging(st: &Supertable) -> (GcReport, String) {
        capture_logs(Level::INFO, || {
            tokio::runtime::Builder::new_multi_thread()
                .enable_all()
                .build()
                .expect("runtime")
                .block_on(gc_storage_sweep_for_inner(st.inner(), Duration::ZERO))
                .expect("sweep")
        })
    }

    /// What a batch's re-check keeps of a set of keys is what the whole keep-set keeps of them:
    /// every kind of object the table stores, referenced or not, superfiles and their tombstone
    /// sidecars, orphans of each kind, and keys in no stored shape at all.
    #[test]
    fn a_batch_recheck_keeps_what_the_keep_set_keeps() {
        let dir = tempdir().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let st = table_with_superfiles(&storage, &["alphatoken marker", "betatoken marker"]);
        let manifest = st.inner().manifest.load_full();
        let live_id = manifest.get_all_superfiles()[0].superfile_id;
        let orphan_id = Uuid::new_v4();

        let mut keys: HashSet<String> = st
            .block_on_query(storage.list_with_prefix_metadata(""))
            .expect("list")
            .into_iter()
            .map(|(key, _)| key)
            .collect();
        keys.extend([
            WalStore::tombstones_path(live_id),
            // The live superfile's id spelled another way: not its sidecar.
            format!(
                "{SUPERFILES_DIR}/{}.tombstones",
                live_id.simple().to_string().to_uppercase()
            ),
            WalStore::tombstones_path(orphan_id),
            SuperfileUri(orphan_id).storage_path(),
            // A live superfile's uuid under a stem the manifest does not name.
            format!(
                "{SUPERFILE_DATA_DIR}/stem-{}{SUPERFILE_KEY_SUFFIX}",
                manifest.get_all_superfiles()[0].uri.0
            ),
            format!("{SUPERFILES_DIR}/not-a-uuid.tombstones"),
            format!("{TERM_INDEX_STORAGE_PREFIX}/slices/orphan"),
            format!("{MANIFEST_PARTS_DIR}/orphan"),
            manifest_uri(manifest.manifest_id + 1),
        ]);

        let (live, complete) = st.block_on_query(async {
            let mut pointed = PointedTo::default();
            let set = live_set(st.inner(), &storage, &mut pointed)
                .await
                .expect("live set");
            let complete = st
                .inner()
                .manifest
                .load()
                .complete_flat_superfiles()
                .is_some();
            (set.uris, complete)
        });
        assert!(complete);
        let named = st.block_on_query(async {
            let mut pointed = PointedTo::default();
            let keys: HashSet<&str> = keys.iter().map(String::as_str).collect();
            named_among(st.inner(), &storage, &manifest, &keys, &mut pointed)
                .await
                .expect("named")
        });

        let expected: HashSet<String> = keys.intersection(&live).cloned().collect();
        assert_eq!(named, expected);
        assert!(named.contains(&WalStore::tombstones_path(live_id)));
        assert!(!named.contains(&WalStore::tombstones_path(orphan_id)));
        assert!(
            named
                .iter()
                .any(|key| key.starts_with(TERM_INDEX_STORAGE_PREFIX)),
            "the fixture has a term index: {named:?}"
        );
    }

    /// What [`named_among`] names of `keys` against the handle's manifest, what [`live_set`]
    /// keeps for it, and whether that view holds every superfile. Each reads with its own
    /// [`PointedTo`], so neither answers from the other's reads.
    fn named_and_kept(
        st: &Supertable,
        storage: &Arc<dyn StorageProvider>,
        keys: &HashSet<String>,
    ) -> (HashSet<String>, HashSet<String>, bool) {
        st.block_on_query(async {
            let manifest = st.inner().manifest.load_full();
            let kept = live_set(st.inner(), storage, &mut PointedTo::default())
                .await
                .expect("live set");
            let keys: HashSet<&str> = keys.iter().map(String::as_str).collect();
            let named = named_among(
                st.inner(),
                storage,
                &manifest,
                &keys,
                &mut PointedTo::default(),
            )
            .await
            .expect("named");
            let complete = manifest.complete_flat_superfiles().is_some();
            (named, kept.uris, complete)
        })
    }

    /// Every key under the table's storage root.
    fn stored_keys(st: &Supertable, storage: &Arc<dyn StorageProvider>) -> HashSet<String> {
        st.block_on_query(storage.list_with_prefix_metadata(""))
            .expect("list")
            .into_iter()
            .map(|(key, _)| key)
            .collect()
    }

    /// The batch recheck agrees with the keep-set on what only objects the list points to name:
    /// a pending drain's superfiles, a centroid graph head's base and steps, and a superfile
    /// stored under a stem.
    #[test]
    fn a_batch_recheck_keeps_what_the_keep_set_keeps_through_pointed_objects() {
        let dir = tempdir().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let st = table_with_superfiles(&storage, &["alphatoken marker"]);
        let pinned = sf_entry(SuperfileUri::new_v4());
        let mut stemmed = (*sf_entry(SuperfileUri::new_v4())).clone();
        stemmed.stem = Some("events".into());
        let base_hash = ContentHash::of(b"base");
        let step_hash = ContentHash::of(b"step");

        let (checkpoint, head_ref) = st.block_on_query(async {
            let pending = slow_vector_state::PendingDrainState {
                metadata: b"epoch".to_vec(),
                entries: vec![Arc::clone(&pinned)],
            };
            let checkpoint = slow_vector_state::write_state_for_stamp(
                storage.as_ref(),
                None,
                &[],
                Some(&pending),
                None,
                None,
            )
            .await
            .expect("checkpoint");
            let head_ref = write_router_head(storage.as_ref(), base_hash, step_hash).await;
            (checkpoint, head_ref)
        });
        let manifest = st
            .inner()
            .manifest
            .load_full()
            .with_slow_vector_state(
                checkpoint.uri,
                checkpoint.content_hash,
                checkpoint.centroids,
                None,
                Some(head_ref),
            )
            .with_appended(vec![Arc::new(stemmed.clone())]);
        st.inner().manifest.store(Arc::new(manifest));

        let base_key = slow_vector_state::storage_path(&base_hash);
        let step_key = slow_vector_state::storage_path(&step_hash);
        let orphan_state = slow_vector_state::storage_path(&ContentHash::of(b"orphan"));
        let mut keys = stored_keys(&st, &storage);
        keys.extend([
            pinned.storage_path(),
            base_key.clone(),
            step_key.clone(),
            orphan_state.clone(),
            stemmed.storage_path(),
            stemmed.uri.storage_path(),
            WalStore::tombstones_path(stemmed.superfile_id),
        ]);

        let (named, kept, complete) = named_and_kept(&st, &storage, &keys);
        assert!(
            complete,
            "a table with slow vector state lists every superfile"
        );
        let expected: HashSet<String> = keys.intersection(&kept).cloned().collect();
        assert_eq!(named, expected);
        for live in [
            pinned.storage_path(),
            base_key,
            step_key,
            stemmed.storage_path(),
            WalStore::tombstones_path(stemmed.superfile_id),
        ] {
            assert!(named.contains(&live), "{live} is named: {named:?}");
        }
        assert!(
            !named.contains(&stemmed.uri.storage_path()),
            "the unstemmed key is not where the stemmed superfile's bytes are"
        );
        assert!(!named.contains(&orphan_state));
    }

    /// On a view holding only some superfiles, the batch recheck keeps at least what the
    /// keep-set keeps, and every superfile and sidecar besides: it cannot tell an orphan from a
    /// superfile in a part it has not loaded.
    #[test]
    fn a_batch_recheck_on_a_partial_view_keeps_every_superfile_and_sidecar() {
        let dir = tempdir().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let part_per_commit =
            |options: SupertableOptions| options.with_part_size_threshold_bytes(1);
        let st = Supertable::create(part_per_commit(
            default_supertable_options().with_storage(Arc::clone(&storage)),
        ))
        .expect("create");
        for title in ["alphatoken marker", "betatoken marker", "gammatoken marker"] {
            let mut writer = st.writer().expect("writer");
            writer.append(&build_title_batch(&[title])).expect("append");
            writer.commit().expect("commit");
        }
        drop(st);
        let lazy = Supertable::open(part_per_commit(
            default_supertable_options()
                .with_storage(Arc::clone(&storage))
                .with_eager_load_threshold(0),
        ))
        .expect("open");

        let orphan_id = Uuid::new_v4();
        let orphan_part = format!("{MANIFEST_PARTS_DIR}/orphan");
        let mut keys = stored_keys(&lazy, &storage);
        keys.extend([
            SuperfileUri(orphan_id).storage_path(),
            WalStore::tombstones_path(orphan_id),
            orphan_part.clone(),
        ]);

        let (named, kept, complete) = named_and_kept(&lazy, &storage, &keys);
        assert!(!complete, "the lazy open holds only some superfiles");
        let missing: Vec<&String> = keys
            .intersection(&kept)
            .filter(|key| !named.contains(*key))
            .collect();
        assert!(missing.is_empty(), "the keep-set keeps these: {missing:?}");
        let superfile_objects: Vec<&String> = keys
            .iter()
            .filter(|key| {
                SuperfileUri::from_storage_path(key).is_some()
                    || WalStore::tombstones_superfile(key).is_some()
            })
            .collect();
        assert!(
            superfile_objects.len() > 3,
            "the fixture stores superfiles: {keys:?}"
        );
        for key in superfile_objects {
            assert!(named.contains(key), "{key} is kept on a partial view");
        }
        assert!(
            !named.contains(&orphan_part),
            "keys outside the superfiles are still checked"
        );
    }

    /// Lines reporting loss, under the stable message operators alert on.
    fn loss_lines(logs: &str) -> Vec<&str> {
        logs.lines()
            .filter(|line| line.contains("manifest references a superfile missing from storage"))
            .collect()
    }

    /// A referenced superfile deleted behind the table's back is named at `error`, and the one still
    /// there is neither named nor touched.
    #[test]
    fn a_sweep_reports_a_referenced_superfile_missing_from_storage() {
        let dir = tempdir().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let st = table_with_superfiles(&storage, &["alphatoken marker", "betatoken marker"]);
        let [lost, kept] = <[String; 2]>::try_from(superfile_keys(&st)).expect("two superfiles");
        std::fs::remove_file(dir.path().join(&lost)).expect("delete behind the table");

        let (report, logs) = sweep_logging(&st);

        let lines = loss_lines(&logs);
        assert_eq!(lines.len(), 1, "exactly the lost superfile: {logs}");
        assert!(
            lines[0].contains("ERROR") && lines[0].contains(&lost),
            "{logs}"
        );
        assert!(
            !logs.contains(&kept),
            "the present superfile is not named: {logs}"
        );
        assert!(dir.path().join(&kept).exists(), "{report:?}");
    }

    /// A handle that loads parts on demand still lists `data/` and checks it: an orphaned superfile
    /// past the gap is deleted, the listed ones stay, and a listed one deleted behind the table's
    /// back is reported as loss.
    #[test]
    fn a_lazy_sweep_reclaims_an_orphan_and_reports_a_lost_superfile() {
        let dir = tempdir().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let part_per_commit = || {
            default_supertable_options()
                .with_storage(Arc::clone(&storage))
                .with_part_size_threshold_bytes(1)
        };
        let st = Supertable::create(part_per_commit()).expect("create");
        for title in ["alphatoken marker", "betatoken marker", "gammatoken marker"] {
            let mut writer = st.writer().expect("writer");
            writer.append(&build_title_batch(&[title])).expect("append");
            writer.commit().expect("commit");
        }
        let [lost, listed @ ..] =
            <[String; 3]>::try_from(superfile_keys(&st)).expect("three superfiles");
        drop(st);
        let lazy =
            Supertable::open(part_per_commit().with_eager_load_threshold(0)).expect("open lazily");
        assert!(
            lazy.inner()
                .manifest
                .load()
                .complete_flat_superfiles()
                .is_none(),
            "the lazy open holds only some superfiles"
        );
        let orphan = SuperfileUri::new_v4().storage_path();
        let orphan_path = dir.path().join(&orphan);
        std::fs::create_dir_all(orphan_path.parent().expect("data dir")).expect("data dir");
        std::fs::write(&orphan_path, b"bytes no manifest lists").expect("orphan");
        std::fs::remove_file(dir.path().join(&lost)).expect("delete behind the table");

        let (report, logs) = sweep_logging(&lazy);

        assert!(!orphan_path.exists(), "the orphan is deleted: {report:?}");
        for key in &listed {
            assert!(dir.path().join(key).exists(), "{key} stays: {report:?}");
        }
        let lines = loss_lines(&logs);
        assert_eq!(lines.len(), 1, "exactly the lost superfile: {logs}");
        assert!(lines[0].contains(&lost), "{logs}");
    }

    /// The race the ordering exists for: between the sweep's keep-set and its listing, a compaction
    /// drops two superfiles and a concurrent sweep reclaims them. They are absent and were
    /// referenced, but the committed manifest no longer names them, so nothing is lost and nothing
    /// may be reported. The merged output is new to the sweep and must survive too.
    #[test]
    fn a_superfile_a_concurrent_compaction_dropped_is_not_reported() {
        let dir = tempdir().expect("tempdir");
        let local: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        // Enough small superfiles for the planner to merge them.
        let titles: Vec<String> = (0..10).map(|i| format!("token{i} marker")).collect();
        let titles: Vec<&str> = titles.iter().map(String::as_str).collect();
        let writer = Arc::new(table_with_superfiles(&local, &titles));
        let inputs = superfile_keys(&writer);

        let compactor = Arc::clone(&writer);
        let root = dir.path().to_path_buf();
        let hook: Box<dyn FnOnce() + Send> = Box::new(move || {
            compactor
                .optimize(&crate::OptimizeOptions::compact(
                    crate::CompactionSettings {
                        target_superfile_size_mb: 1,
                        min_fill_percent: 1,
                        ..crate::CompactionSettings::default()
                    },
                ))
                .expect("optimize");
            let live = superfile_keys(&compactor);
            let dropped: Vec<&String> = inputs.iter().filter(|key| !live.contains(key)).collect();
            assert!(!dropped.is_empty(), "the compaction merged something");
            for key in dropped {
                std::fs::remove_file(root.join(key)).expect("concurrent reclaim");
            }
        });
        let (_, sweeper) = DataListHook::sweeper(Arc::clone(&local), Some(hook), None);

        let (report, logs) = sweep_logging(&sweeper);

        assert!(
            loss_lines(&logs).is_empty(),
            "a legitimate reclaim was reported as loss: {logs}"
        );
        for key in superfile_keys(&writer) {
            assert!(
                dir.path().join(&key).exists(),
                "merged output kept: {report:?}"
            );
        }
    }

    /// A listing that missed an object storage does hold is a race, not loss: the HEAD finds it.
    #[test]
    fn a_superfile_the_listing_missed_but_storage_holds_is_not_reported() {
        let dir = tempdir().expect("tempdir");
        let local: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let writer = table_with_superfiles(&local, &["alphatoken marker"]);
        let [key] = <[String; 1]>::try_from(superfile_keys(&writer)).expect("one superfile");

        let (_, sweeper) = DataListHook::sweeper(local, None, Some(key.clone()));

        let (_, logs) = sweep_logging(&sweeper);

        assert!(loss_lines(&logs).is_empty(), "{logs}");
        assert!(
            dir.path().join(&key).exists(),
            "the hidden superfile was kept"
        );
    }

    /// A table missing more superfiles than one sweep probes: the first batch is confirmed by name,
    /// the rest carried as unprobed so the report can still count them.
    #[tokio::test]
    async fn probing_stops_at_the_cap_and_keeps_the_rest_unprobed() {
        let dir = tempdir().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let referenced: HashSet<String> = (0..=MAX_MISSING_SUPERFILE_PROBES)
            .map(|_| SuperfileUri::new_v4().storage_path())
            .chain([POINTER_PATH.to_string()])
            .collect();

        let absent = absent_superfiles(&storage, &referenced)
            .await
            .expect("probe");

        assert_eq!(absent.confirmed.len(), MAX_MISSING_SUPERFILE_PROBES);
        assert_eq!(
            absent.unprobed.len(),
            1,
            "only superfile keys, past the cap"
        );
    }

    /// Routine reclaim stays at `debug`; a superfile deleted soon after it was written, the case an
    /// in-flight commit loses, gets its own `info` line and lifts the summary to `info`.
    #[test]
    fn a_sweep_logs_only_young_superfile_deletes_at_info() {
        let dir = tempdir().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let st = table_with_superfiles(&storage, &[]);

        let young = SuperfileUri::new_v4().storage_path();
        let old = SuperfileUri::new_v4().storage_path();
        std::fs::create_dir_all(dir.path().join(SUPERFILE_DATA_DIR)).expect("data dir");
        for key in [&young, &old] {
            std::fs::write(dir.path().join(key), b"orphan").expect("plant orphan");
        }
        let stamp = SystemTime::now() - 2 * YOUNG_SUPERFILE_DELETE_AGE;
        std::fs::File::options()
            .write(true)
            .open(dir.path().join(&old))
            .expect("open old orphan")
            .set_times(
                std::fs::FileTimes::new()
                    .set_accessed(stamp)
                    .set_modified(stamp),
            )
            .expect("backdate old orphan");

        let (report, logs) = sweep_logging(&st);

        assert!(
            !dir.path().join(&young).exists() && !dir.path().join(&old).exists(),
            "both orphans reclaimed: {report:?}"
        );
        assert!(logs.contains(&young), "the young delete is logged: {logs}");
        assert!(
            !logs.contains(&old),
            "the old delete stays at debug: {logs}"
        );
        assert!(
            logs.contains("young_superfiles_deleted=1"),
            "summary at info: {logs}"
        );
    }

    /// A sweep that only reclaimed routine leftovers logs nothing at `info`.
    #[test]
    fn a_routine_sweep_stays_below_info() {
        let dir = tempdir().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        // Each commit supersedes the manifest list before it, which the sweep then reclaims.
        let st = table_with_superfiles(&storage, &["alphatoken marker", "betatoken marker"]);

        let (report, logs) = sweep_logging(&st);

        assert!(
            report.objects_deleted > 0,
            "something routine was reclaimed"
        );
        assert!(logs.is_empty(), "nothing at info or above: {logs}");
    }

    /// The check must add no request to a healthy sweep: no HEAD, and `data/` listed once, as before.
    #[test]
    fn a_healthy_sweep_issues_no_extra_requests() {
        let dir = tempdir().expect("tempdir");
        let local: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        table_with_superfiles(&local, &["alphatoken marker", "betatoken marker"]);
        let (hooked, sweeper) = DataListHook::sweeper(local, None, None);

        let (_, logs) = sweep_logging(&sweeper);

        assert!(loss_lines(&logs).is_empty(), "{logs}");
        assert_eq!(hooked.heads(), 0, "no HEAD on a healthy table");
        assert_eq!(hooked.data_lists(), 1, "data/ listed once");
    }

    /// A HEAD that fails for another reason proves nothing either way: it is logged at `warn`,
    /// never reported as loss, and the next explicit sweep probes the key again.
    #[test]
    fn a_superfile_whose_head_fails_is_not_reported() {
        use crate::test_helpers::fault_storage::{FaultOp, FaultStorage};

        let dir = tempdir().expect("tempdir");
        let local: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let faulty = FaultStorage::wrap(local);
        let storage: Arc<dyn StorageProvider> = Arc::clone(&faulty) as _;
        let st = table_with_superfiles(&storage, &["alphatoken marker"]);
        let [lost] = <[String; 1]>::try_from(superfile_keys(&st)).expect("one superfile");
        std::fs::remove_file(dir.path().join(&lost)).expect("delete behind the table");
        faulty.fail(FaultOp::Head, &lost, usize::MAX);

        let (_, logs) = sweep_logging(&st);

        assert!(
            loss_lines(&logs).is_empty(),
            "an unanswered HEAD was reported as loss: {logs}"
        );
        assert!(
            logs.contains("could not confirm"),
            "the failed probe is visible: {logs}"
        );
        assert!(faulty.fired() > 0, "the probe ran and failed");
    }
}
