// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! Keeps a handle's sweeps from deleting an object a publish on the same handle names.
//!
//! Most of a table's objects are named by their bytes: term-index roots, slices and tier objects,
//! manifest parts, summaries sections, rollups, vector-state blobs. A publish can name one that an
//! earlier manifest dropped (a rebuilt term index cuts the same slices again), and its upload,
//! finding the object already stored, skips it. A sweep deletes what the latest manifest does not
//! name. Two orders leave a published manifest naming an object that is gone:
//!
//! ```text
//!   sweep reads the latest manifest ── publish swaps the pointer, naming X ── sweep deletes X
//!   publish finds X stored, skips it ── sweep deletes X ── publish swaps the pointer, naming X
//! ```
//!
//! Every read through that manifest then fails on X, and so does every write that reads first.
//!
//! So a sweep holds the gate exclusively for one batch at a time, from reading the latest manifest
//! until that batch's last delete, and records what the batch deletes before it deletes any of it;
//! a publish holds the gate shared from its check to its pointer swap. A publish that lands between
//! batches is picked up by the next batch's re-read, so the first order cannot happen: the sweep
//! reads a manifest at least as new as any publish before it. For the second, a publish carries a
//! ticket taken before its first upload. Before swapping the pointer it asks storage for each
//! object it names that a sweep since the ticket deleted. One that is not there gives the attempt
//! up ([`CommitError::SweptObject`]), with nothing published, and the retry writes again what it
//! had kept from the attempt before instead of naming it as stored. One the manifest it replaces
//! names too is given up for once per batch that deleted it (see [`PublishTicket::publish`]).
//!
//! The fence holds within one handle. A sweep run by another handle or process on the same table
//! is not fenced; a read that finds a term-index object gone answers without the index until
//! maintenance rebuilds it (see `ManifestSnapshot::term_index`). A publish naming a term-index root
//! such a sweep deleted lands as it would without the fence, for the same reads to answer around.
//!
//! A sweep does keep a copy another process uploaded after the sweep's own handle dropped the name
//! (see [`delete_dropped`](super::delete_dropped)), and a commit uploads an old copy of a
//! term-index object again rather than name it as found (see
//! [`put_content_fresh`](crate::supertable::writer::put_content_fresh)). Between processes that
//! leaves an upload that lands between the sweep's check and its DELETE, a term-index rebuild that
//! takes longer than the reclaim grace from its upload to its pointer swap, and a publish that
//! names an old copy of any other object.

use std::{
    collections::{BTreeMap, HashSet, VecDeque, btree_map::Entry},
    future::Future,
    pin::Pin,
    sync::{
        Arc, Mutex, MutexGuard, PoisonError,
        atomic::{AtomicU64, Ordering},
    },
};

use bytes::Bytes;
use futures::{StreamExt, stream};
use tokio::sync::{RwLock, RwLockWriteGuard};
use tracing::{info, warn};

use crate::{
    storage::{StorageError, StorageProvider},
    supertable::{
        ManifestSnapshot,
        error::{BuildError, CommitError, GcError},
        gc::{centroid_graph_heads, centroid_graph_objects, list_refs},
        manifest::{
            list::RoutingRef,
            term_index::{
                self, LAYER_FETCH_CONCURRENCY, Root, STORAGE_PREFIX as TERM_INDEX_STORAGE_PREFIX,
                TermIndexError,
            },
        },
        slow_vector_state::STORAGE_PREFIX as SLOW_VECTOR_STATE_STORAGE_PREFIX,
    },
};

/// A handle's sweeps and publishes, kept apart; see the module docs.
#[derive(Default)]
pub(in crate::supertable) struct ReclaimFence {
    /// Exclusive for one batch of a sweep, from its read of the pointer to that batch's last
    /// delete; shared for a publish from its check to its pointer swap.
    gate: RwLock<()>,
    log: Mutex<SweepLog>,
}

#[derive(Default)]
struct SweepLog {
    /// Batches that recorded a delete and have ended, finished or cancelled. A ticket is a reading
    /// of it.
    sweeps: u64,
    /// What each batch deletes, by the number in `sweeps` it ends as, kept while the batch runs
    /// and while an open ticket predates it. So the oldest open ticket bounds it: a publish held
    /// open across a long fold keeps every batch swept meanwhile, up to `RECLAIM_GATE_BATCH` keys
    /// each, and its check looks each object it names up in them.
    deleted: VecDeque<(u64, Arc<HashSet<String>>)>,
    /// Open tickets, by the reading each was taken at.
    open: BTreeMap<u64, usize>,
}

impl SweepLog {
    /// Forget the sweeps no open ticket predates.
    fn prune(&mut self) {
        let oldest = self.open.keys().next().copied().unwrap_or(self.sweeps);
        while self
            .deleted
            .front()
            .is_some_and(|(sweep, _)| *sweep <= oldest)
        {
            self.deleted.pop_front();
        }
    }
}

impl ReclaimFence {
    fn log(&self) -> MutexGuard<'_, SweepLog> {
        self.log.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Hold the fence for one batch of a sweep's deletes. Take it once the batch was checked against
    /// the latest manifest, and re-read the pointer under it to confirm nothing landed since; the
    /// caller takes it again for each batch.
    pub(in crate::supertable) async fn sweep(&self) -> Sweeping<'_> {
        Sweeping {
            fence: self,
            recorded: false,
            _gate: self.gate.write().await,
        }
    }

    /// Whether a sweep holds the gate now.
    #[cfg(test)]
    pub(in crate::supertable) fn swept_now(&self) -> bool {
        self.gate.try_read().is_err()
    }

    /// A ticket for a publish. Take it before the publish writes or finds stored any object its
    /// manifest will name, and keep it while that manifest may still be published.
    pub(in crate::supertable) fn ticket(self: &Arc<Self>) -> PublishTicket {
        let mut log = self.log();
        let at = log.sweeps;
        *log.open.entry(at).or_default() += 1;
        PublishTicket {
            fence: Arc::clone(self),
            at,
            inherited_through: AtomicU64::new(0),
        }
    }
}

/// One batch of a sweep holding the fence: no publish on the handle swaps the pointer until it is
/// dropped.
pub(in crate::supertable) struct Sweeping<'a> {
    fence: &'a ReclaimFence,
    /// Whether the batch recorded a delete, so that dropping it ends a sweep.
    recorded: bool,
    _gate: RwLockWriteGuard<'a, ()>,
}

impl Sweeping<'_> {
    /// Record that this batch deletes `keys`, for every publish whose ticket is taken before the
    /// batch is dropped. Record them before the deletes: a batch dropped part way through them,
    /// its sweep cancelled, has still told those publishes, and a key whose delete failed costs a
    /// publish a request to storage and nothing more.
    pub(in crate::supertable) fn deleting(&mut self, keys: Arc<HashSet<String>>) {
        if keys.is_empty() {
            return;
        }
        let mut log = self.fence.log();
        // Numbered as the sweep this batch ends: a ticket taken while its deletes run reads the
        // count before it, and so sees them.
        let sweep = log.sweeps + 1;
        log.deleted.push_back((sweep, keys));
        self.recorded = true;
    }

    /// Let the fence go without recording a delete, for a sweep that found nothing it may delete.
    pub(in crate::supertable) fn release(self) {}
}

impl Drop for Sweeping<'_> {
    /// End the sweep while the gate is still held: a ticket taken from here on reads the new count,
    /// and its publish can find stored only what the batch left. A batch cancelled mid-delete, or
    /// one that gave up a slow DELETE, is the exception: a DELETE it had already sent can still land
    /// after the gate goes.
    fn drop(&mut self) {
        if self.recorded {
            let mut log = self.fence.log();
            log.sweeps += 1;
            log.prune();
        }
    }
}

/// A publish's place against the sweeps on its handle; see [`ReclaimFence::ticket`].
pub(crate) struct PublishTicket {
    fence: Arc<ReclaimFence>,
    at: u64,
    /// The newest batch an attempt was given up for, over an object the base names too; none
    /// while zero. One refusal per deleting batch: the caller's put-back is checked again.
    inherited_through: AtomicU64,
}

impl Drop for PublishTicket {
    fn drop(&mut self) {
        let mut log = self.fence.log();
        if let Entry::Occupied(mut open) = log.open.entry(self.at) {
            *open.get_mut() -= 1;
            if *open.get() == 0 {
                open.remove();
            }
        }
        log.prune();
    }
}

impl PublishTicket {
    /// The older of two tickets, which sees every sweep the newer one does: what a publish of
    /// several uploads checks against.
    pub(in crate::supertable) fn older(self, other: Self) -> Self {
        match other.at < self.at {
            true => other,
            false => self,
        }
    }

    /// Run `publish`, the writes that end in the pointer swap, unless `manifest` names an object
    /// a sweep deleted since this ticket was taken and storage does not hold now. `written` is
    /// every URI the write itself uploads: those are absent by design until it runs, so only the
    /// objects it does not write are checked. A missing object gives the attempt up
    /// ([`CommitError::SweptObject`]) with nothing published; the caller writes again what it kept
    /// from this attempt before it retries. One that `base`, the manifest the swap replaces, names
    /// too is given up for once per batch that deleted it: the retry puts back what the caller
    /// kept, and an object it cannot put back (one another handle published) then lands as it
    /// would without the fence, instead of giving up every attempt. So a retry can land naming an
    /// object a batch of this handle's sweep deleted, only when the base names it and the caller
    /// cannot put it back: that takes another handle's publish, since a sweep here deletes only
    /// what the live manifest does not name.
    ///
    /// Boxed: the returned future holds `publish` (a whole commit's writes) across the sweep
    /// check's own await, so inline it would be both futures' size in every caller's state, and a
    /// debug build copies that onto the stack at each poll frame up a commit or compaction chain,
    /// past a 2 MiB thread's stack. Boxed here once, it costs every caller a pointer.
    pub(in crate::supertable) fn publish<'a, T: Send + 'a>(
        &'a self,
        storage: &'a dyn StorageProvider,
        base: &'a ManifestSnapshot,
        manifest: &'a ManifestSnapshot,
        written: &'a [(String, Bytes)],
        publish: impl Future<Output = Result<T, CommitError>> + Send + 'a,
    ) -> Pin<Box<dyn Future<Output = Result<T, CommitError>> + Send + 'a>> {
        Box::pin(async move {
            let _gate = self.fence.gate.read().await;
            let deleted = self.deleted_since();
            let through = self.inherited_through.load(Ordering::Relaxed);
            if !deleted.is_empty()
                && let Some(gone) =
                    swept_object(storage, base, manifest, &deleted, through, written).await?
            {
                if gone.inherited
                    && let Some(newest) = deleted.iter().map(|(sweep, _)| *sweep).max()
                {
                    self.inherited_through.fetch_max(newest, Ordering::Relaxed);
                }
                info!(
                    object = %gone.uri,
                    "a sweep on this handle deleted an object this publish names; writing it again"
                );
                return Err(CommitError::SweptObject { uri: gone.uri });
            }
            publish.await
        })
    }

    /// What the batches that ended, or are deleting, since this ticket was taken delete, by the
    /// number each ends as.
    pub(super) fn deleted_since(&self) -> Vec<(u64, Arc<HashSet<String>>)> {
        self.fence
            .log()
            .deleted
            .iter()
            .filter(|(sweep, _)| *sweep > self.at)
            .map(|(sweep, keys)| (*sweep, Arc::clone(keys)))
            .collect()
    }
}

/// A swept object a publish names and storage does not hold, and whether its base names it too.
struct Gone {
    uri: String,
    inherited: bool,
}

/// The first object `manifest` names that a batch in `deleted` holds and storage does not. One the
/// base names too is passed over when every batch that deleted it is at most `through` (see
/// [`PublishTicket::publish`]). Graph heads, and the term-index root with its slices and tier
/// objects, are read only when a sweep deleted an object of their kind; one the base names too
/// is not read when no batch after `through` deleted an object of its kind. The root is read from
/// `written` when the publish writes it itself, else from storage. What the base names is read
/// only when a named object may be passed over, or one is gone.
async fn swept_object(
    storage: &dyn StorageProvider,
    base: &ManifestSnapshot,
    manifest: &ManifestSnapshot,
    deleted: &[(u64, Arc<HashSet<String>>)],
    through: u64,
    written: &[(String, Bytes)],
) -> Result<Option<Gone>, CommitError> {
    // One set over every batch: a ticket held through a long sweep sees thousands, and the check
    // asks about each object the manifest names.
    let all: HashSet<&str> = deleted
        .iter()
        .flat_map(|(_, keys)| keys.iter().map(String::as_str))
        .collect();
    // The batches after the newest one an attempt was already given up for, whose objects are
    // never passed over. Batches number from one, so with none given up for these are all.
    let newer = || {
        deleted
            .iter()
            .filter(move |(sweep, _)| *sweep > through)
            .map(|(_, keys)| keys)
    };
    let uploads: HashSet<&str> = written.iter().map(|(uri, _)| uri.as_str()).collect();
    // Deleted by a sweep, and not put back by this publish's own write.
    let swept = |uri: &str| all.contains(uri) && !uploads.contains(uri);
    let inheritable = |uri: &str| !newer().any(|keys| keys.contains(uri));
    let fresh_kind = |prefix: &str| {
        newer()
            .flat_map(|keys| keys.iter())
            .any(|key| key.starts_with(prefix))
    };

    let named = list_refs(manifest)
        .filter(|uri| swept(uri))
        .map(str::to_owned)
        .collect();
    let gone = first_gone(storage, named, inheritable, || async {
        Ok(list_refs(base).map(str::to_owned).collect())
    })
    .await?;
    if gone.is_some() {
        return Ok(gone);
    }

    // A graph head names its base and steps, which a sweep deletes like any other object once no
    // manifest names the head. Found stored, the head alone would pass the check above.
    if all
        .iter()
        .any(|key| key.starts_with(SLOW_VECTOR_STATE_STORAGE_PREFIX))
    {
        let base_heads = centroid_graph_heads(base);
        let pass_base_heads = !fresh_kind(SLOW_VECTOR_STATE_STORAGE_PREFIX);
        let heads: Vec<&RoutingRef> = centroid_graph_heads(manifest)
            .into_iter()
            .filter(|head| {
                !pass_base_heads || !base_heads.iter().any(|base_head| base_head.uri == head.uri)
            })
            .collect();
        let named = graph_objects(storage, &heads)
            .await?
            .into_iter()
            .filter(|uri| swept(uri))
            .collect();
        let gone = first_gone(storage, named, inheritable, || async {
            // A gone head names nothing to a sweep, so ask for each first: one that is gone
            // leaves the base naming every object (see `Named::All`).
            for head in &base_heads {
                storage.head(&head.uri).await?;
            }
            graph_objects(storage, &base_heads).await
        })
        .await?;
        if gone.is_some() {
            return Ok(gone);
        }
    }

    if !all
        .iter()
        .any(|key| key.starts_with(TERM_INDEX_STORAGE_PREFIX))
    {
        return Ok(None);
    }
    let base_root = base.term_index_ref();
    let pass_base_root = !fresh_kind(TERM_INDEX_STORAGE_PREFIX);
    // A root the base names too was published, with every object it names, before this attempt.
    let Some(reference) = manifest.term_index_ref().filter(|reference| {
        !pass_base_root || base_root.is_none_or(|base| base.uri != reference.uri)
    }) else {
        return Ok(None);
    };
    let root = match written_root(reference.uri.as_str(), written) {
        Some(bytes) => Root::decode(bytes),
        None => term_index::load_root(storage, reference).await,
    };
    let root = match root {
        Ok(root) => root,
        // A root this handle's sweeps deleted is a lost race, found above with the list's other
        // objects. One gone otherwise went to a sweep the fence does not hold (another handle or
        // process): the publish lands, as it would without the fence, and reads answer without
        // the index until maintenance rebuilds it (see the module docs).
        Err(error) if error.is_not_found() => {
            warn!(
                root = %reference.uri,
                "the term-index root this publish names is gone, deleted outside this handle's sweeps"
            );
            return Ok(None);
        }
        Err(error) => return Err(commit_error(error)),
    };
    let named = term_index::object_uris(&root)
        .filter(|uri| swept(uri))
        .collect();
    first_gone(storage, named, inheritable, || async {
        let Some(base_root) = base_root else {
            return Ok(HashSet::new());
        };
        let root = term_index::load_root(storage, base_root)
            .await
            .map_err(commit_error)?;
        Ok(term_index::object_uris(&root).collect())
    })
    .await
}

/// The first of `named` storage does not hold, passing over the `inheritable` ones the base
/// names too. What the base names is read only when one is inheritable or one is gone.
async fn first_gone<F, Fut>(
    storage: &dyn StorageProvider,
    mut named: Vec<String>,
    inheritable: impl Fn(&str) -> bool,
    base_names: F,
) -> Result<Option<Gone>, CommitError>
where
    F: FnOnce() -> Fut,
    Fut: Future<Output = Result<HashSet<String>, CommitError>>,
{
    if named.is_empty() {
        return Ok(None);
    }
    let mut base = BaseNames {
        read: Some(base_names),
        names: Named::These(HashSet::new()),
    };
    if named.iter().any(|uri| inheritable(uri)) {
        let base = base.get().await;
        named.retain(|uri| !(inheritable(uri) && base.contains(uri)));
    }
    let Some(uri) = first_absent(storage, named).await? else {
        return Ok(None);
    };
    Ok(Some(Gone {
        inherited: base.get().await.contains(&uri),
        uri,
    }))
}

/// What the base manifest names, read on first need and at most once.
struct BaseNames<F> {
    read: Option<F>,
    names: Named,
}

/// The objects a base manifest names.
enum Named {
    These(HashSet<String>),
    /// The record of them is gone: deleted, with what it named, by a sweep that did not see the
    /// base (another handle published it). A swept object a publish names is then taken as
    /// inherited from it, as the publish built on a copy read before the sweep.
    All,
}

impl Named {
    fn contains(&self, uri: &str) -> bool {
        match self {
            Named::These(names) => names.contains(uri),
            Named::All => true,
        }
    }
}

impl<F, Fut> BaseNames<F>
where
    F: FnOnce() -> Fut,
    Fut: Future<Output = Result<HashSet<String>, CommitError>>,
{
    /// A base that cannot be read for another reason names nothing: every swept object is then
    /// checked, and none gone is inherited.
    async fn get(&mut self) -> &Named {
        if let Some(read) = self.read.take() {
            self.names = match read().await {
                Ok(names) => Named::These(names),
                Err(CommitError::Storage(StorageError::NotFound { uri })) => {
                    warn!(
                        object = %uri,
                        "what the base manifest names is gone; taking each swept object this publish names as inherited"
                    );
                    Named::All
                }
                Err(error) => {
                    warn!(
                        %error,
                        "could not read what the base manifest names; checking every swept object this publish names"
                    );
                    Named::These(HashSet::new())
                }
            };
        }
        &self.names
    }
}

/// A term-index load error as a commit error, keeping a storage error's kind.
fn commit_error(error: TermIndexError) -> CommitError {
    match error {
        TermIndexError::Storage(error) => CommitError::Storage(error),
        error => CommitError::Build(BuildError::Store(error.to_string())),
    }
}

/// The base and steps of every graph in `heads`.
async fn graph_objects(
    storage: &dyn StorageProvider,
    heads: &[&RoutingRef],
) -> Result<HashSet<String>, CommitError> {
    let mut objects = HashSet::new();
    for head in heads {
        objects.extend(centroid_graph_objects(storage, head).await.map_err(
            |error| match error {
                GcError::Storage(error) => CommitError::Storage(error),
                error => CommitError::Build(BuildError::Store(error.to_string())),
            },
        )?);
    }
    Ok(objects)
}

/// The bytes of the root at `uri`, when the publish writes it itself.
fn written_root<'a>(uri: &str, written: &'a [(String, Bytes)]) -> Option<&'a Bytes> {
    written
        .iter()
        .find_map(|(key, bytes)| (key == uri).then_some(bytes))
}

/// The first of `uris` storage does not hold.
async fn first_absent(
    storage: &dyn StorageProvider,
    uris: Vec<String>,
) -> Result<Option<String>, CommitError> {
    // HEADs finish out of order, so hold their results until every earlier URI is known present;
    // the first absent object is then the one a sequential scan would have found.
    let mut heads = stream::iter(uris.into_iter().enumerate())
        .map(|(index, uri)| async move {
            let head = storage.head(&uri).await;
            (index, uri, head)
        })
        .buffer_unordered(LAYER_FETCH_CONCURRENCY);
    let mut next = 0;
    let mut ready = BTreeMap::new();
    while let Some((index, uri, head)) = heads.next().await {
        ready.insert(index, (uri, head));
        while let Some((uri, head)) = ready.remove(&next) {
            match head {
                Ok(_) => next += 1,
                Err(StorageError::NotFound { .. }) => return Ok(Some(uri)),
                Err(error) => return Err(CommitError::Storage(error)),
            }
        }
    }
    Ok(None)
}

#[cfg(test)]
mod tests {
    use std::{thread, time::Duration};

    use bytes::Bytes;
    use tempfile::tempdir;
    use tokio::{runtime::Builder, sync::oneshot, time::timeout};

    use super::*;
    use crate::{
        storage::LocalFsStorageProvider,
        supertable::{Supertable, gc::term_index_slices, manifest::commit::POINTER_PATH},
        test_helpers::{
            build_title_batch, default_supertable_options,
            fault_storage::{FaultKind, FaultOp, FaultStorage},
        },
    };

    /// Tickets a test takes, at most.
    const TICKETS: usize = 3;

    fn keys(names: &[&str]) -> HashSet<String> {
        names.iter().map(|name| (*name).to_owned()).collect()
    }

    fn swept(ticket: &PublishTicket) -> HashSet<String> {
        ticket
            .deleted_since()
            .iter()
            .flat_map(|(_, keys)| keys.iter().cloned())
            .collect()
    }

    /// A ticket taken while a batch is still deleting sees that batch: its publish may have found
    /// one of the batch's objects stored before the delete reached it. One taken once the batch is
    /// dropped does not.
    #[tokio::test]
    async fn a_ticket_taken_while_a_batch_deletes_sees_it() {
        let fence = Arc::new(ReclaimFence::default());
        let mut sweeping = fence.sweep().await;
        sweeping.deleting(Arc::new(keys(&["x"])));
        let during = fence.ticket();
        drop(sweeping);
        let after = fence.ticket();

        assert_eq!(swept(&during), keys(&["x"]));
        assert!(swept(&after).is_empty());
    }

    /// A ticket sees what the sweeps after it deleted and nothing from before it, and a sweep is
    /// forgotten once no open ticket predates it.
    #[tokio::test]
    async fn a_ticket_sees_the_sweeps_after_it_and_the_log_forgets_them_with_it() {
        let fence = Arc::new(ReclaimFence::default());
        fence.sweep().await.deleting(Arc::new(keys(&["before"])));
        let early = fence.ticket();
        fence.sweep().await.deleting(Arc::new(keys(&["a"])));
        let late = fence.ticket();
        fence.sweep().await.deleting(Arc::new(keys(&["b"])));

        assert_eq!(swept(&early), keys(&["a", "b"]));
        assert_eq!(swept(&late), keys(&["b"]));
        drop(early);
        assert_eq!(fence.log().deleted.len(), 1, "only `late` predates a sweep");
        drop(late);
        assert!(fence.log().deleted.is_empty());
        assert!(fence.log().open.is_empty());
    }

    /// A sweep with no ticket open records nothing, and a ticket taken after it sees nothing.
    /// A publish naming a term-index root that a sweep outside this handle deleted lands, as it
    /// would without the fence, though this handle's sweep since its ticket deleted a term-index
    /// object; reads answer around the gone root.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_root_deleted_outside_this_handle_does_not_stop_a_publish() {
        let dir = tempdir().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let st =
            Supertable::create(default_supertable_options().with_storage(Arc::clone(&storage)))
                .expect("create");
        // The manifest a publish of the commit's would replace: it names none of its objects.
        let base = st.inner().manifest.load_full();
        let mut writer = st.writer().expect("writer");
        writer
            .append(&build_title_batch(&["alpha"]))
            .expect("append");
        writer.commit().expect("commit");

        let manifest = st.inner().manifest.load_full();
        let root = manifest
            .term_index_ref()
            .expect("the commit published a term index")
            .clone();
        let slice_uri = term_index_slices(storage.as_ref(), &root)
            .await
            .expect("slices")
            .into_iter()
            .next()
            .expect("a term-index slice");
        assert!(slice_uri.starts_with(TERM_INDEX_STORAGE_PREFIX));
        // Another process's sweep deleted the root; this handle's sweep deleted a slice, which
        // is still stored.
        storage.delete(&root.uri).await.expect("delete root");
        let fence = Arc::new(ReclaimFence::default());
        let ticket = fence.ticket();
        fence
            .sweep()
            .await
            .deleting(Arc::new(keys(&[slice_uri.as_str()])));

        let published = ticket
            .publish(storage.as_ref(), &base, &manifest, &[], async {
                Ok::<_, CommitError>("published")
            })
            .await;
        assert_eq!(
            published.expect("a root gone outside this handle does not stop the publish"),
            "published"
        );
    }

    #[tokio::test]
    async fn a_sweep_no_ticket_predates_is_not_kept() {
        let fence = Arc::new(ReclaimFence::default());
        fence.sweep().await.deleting(Arc::new(keys(&["gone"])));
        assert!(fence.log().deleted.is_empty());
        let tickets: Vec<_> = (0..TICKETS).map(|_| fence.ticket()).collect();
        assert!(tickets.iter().all(|ticket| swept(ticket).is_empty()));
    }

    /// A part this publish's own write uploads may be absent when the check runs: the write puts
    /// it back. A part the write does not upload is still a lost race.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn publish_skips_the_objects_its_own_write_uploads() {
        let dir = tempdir().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let st =
            Supertable::create(default_supertable_options().with_storage(Arc::clone(&storage)))
                .expect("create");
        // The manifest a publish of the commit's would replace: it names none of its objects.
        let base = st.inner().manifest.load_full();
        let mut writer = st.writer().expect("writer");
        writer
            .append(&build_title_batch(&["alpha"]))
            .expect("append");
        writer.commit().expect("commit");

        let manifest = st.inner().manifest.load_full();
        let part_uri = manifest
            .get_all_list_entries()
            .first()
            .expect("a manifest part")
            .uri
            .clone();
        storage.head(&part_uri).await.expect("part is stored");
        storage.delete(&part_uri).await.expect("delete part");

        // A sweep deleted the part after this ticket was taken.
        let fence = Arc::new(ReclaimFence::default());
        let ticket = fence.ticket();
        fence
            .sweep()
            .await
            .deleting(Arc::new(keys(&[part_uri.as_str()])));

        let written = [(part_uri.clone(), Bytes::from_static(b"rewritten part"))];
        let published = ticket
            .publish(storage.as_ref(), &base, &manifest, &written, async {
                Ok::<_, CommitError>("published")
            })
            .await;
        assert_eq!(
            published.expect("the write puts the part back"),
            "published"
        );

        let refused = ticket
            .publish(storage.as_ref(), &base, &manifest, &[], async {
                Ok::<_, CommitError>("published")
            })
            .await;
        assert!(
            matches!(refused, Err(CommitError::SweptObject { .. })),
            "a missing object the write does not upload is still a lost race"
        );
    }

    /// A term-index slice this publish's own write uploads may be absent when the check runs: the
    /// write puts it back. A slice the write does not upload is still a lost race.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn publish_skips_the_term_index_objects_its_own_write_uploads() {
        let dir = tempdir().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let st =
            Supertable::create(default_supertable_options().with_storage(Arc::clone(&storage)))
                .expect("create");
        // The manifest a publish of the commit's would replace: it names none of its objects.
        let base = st.inner().manifest.load_full();
        let mut writer = st.writer().expect("writer");
        writer
            .append(&build_title_batch(&["alpha"]))
            .expect("append");
        writer.commit().expect("commit");

        let manifest = st.inner().manifest.load_full();
        let root = manifest
            .term_index_ref()
            .expect("the commit published a term index")
            .clone();
        let slice_uri = term_index_slices(storage.as_ref(), &root)
            .await
            .expect("slices")
            .into_iter()
            .next()
            .expect("a term-index slice");
        storage.head(&slice_uri).await.expect("slice is stored");
        storage.delete(&slice_uri).await.expect("delete slice");

        // A sweep deleted the slice after this ticket was taken.
        let fence = Arc::new(ReclaimFence::default());
        let ticket = fence.ticket();
        fence
            .sweep()
            .await
            .deleting(Arc::new(keys(&[slice_uri.as_str()])));

        let written = [(slice_uri.clone(), Bytes::from_static(b"rewritten slice"))];
        let published = ticket
            .publish(storage.as_ref(), &base, &manifest, &written, async {
                Ok::<_, CommitError>("published")
            })
            .await;
        assert_eq!(
            published.expect("the write puts the slice back"),
            "published"
        );

        let refused = ticket
            .publish(storage.as_ref(), &base, &manifest, &[], async {
                Ok::<_, CommitError>("published")
            })
            .await;
        assert!(
            matches!(refused, Err(CommitError::SweptObject { .. })),
            "a missing slice the write does not upload is still a lost race"
        );
    }

    /// A retry derives the same root key a sweep deleted after an earlier attempt lost. The
    /// publish writes that root itself, so the key it names is not a lost race, and the slices
    /// the root names are read from its bytes, not from storage where it is gone.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn publish_writing_a_swept_root_again_lands() {
        let dir = tempdir().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let st =
            Supertable::create(default_supertable_options().with_storage(Arc::clone(&storage)))
                .expect("create");
        // The manifest a publish of the commit's would replace: it names none of its objects.
        let base = st.inner().manifest.load_full();
        let mut writer = st.writer().expect("writer");
        writer
            .append(&build_title_batch(&["alpha"]))
            .expect("append");
        writer.commit().expect("commit");

        let manifest = st.inner().manifest.load_full();
        let root = manifest
            .term_index_ref()
            .expect("the commit published a term index")
            .clone();
        let (bytes, _) = storage.get(&root.uri).await.expect("root is stored");
        storage.delete(&root.uri).await.expect("delete root");

        let fence = Arc::new(ReclaimFence::default());
        let ticket = fence.ticket();
        fence
            .sweep()
            .await
            .deleting(Arc::new(keys(&[root.uri.as_str()])));

        let written = [(root.uri.clone(), bytes)];
        let published = ticket
            .publish(storage.as_ref(), &base, &manifest, &written, async {
                Ok::<_, CommitError>("published")
            })
            .await;
        assert_eq!(
            published.expect("the write puts the root back"),
            "published"
        );
    }

    /// Publishes on one handle share the fence: a publish whose writes are still running, such as
    /// a large root going up, holds up no other publish, only a sweep.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_publish_still_writing_holds_up_no_other_publish() {
        let dir = tempdir().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let st =
            Supertable::create(default_supertable_options().with_storage(Arc::clone(&storage)))
                .expect("create");
        let manifest = st.inner().manifest.load_full();
        let fence = Arc::new(ReclaimFence::default());
        let (slow_ticket, quick_ticket) = (fence.ticket(), fence.ticket());
        let (quick_done, slow_released) = oneshot::channel::<()>();
        let slow = slow_ticket.publish(storage.as_ref(), &manifest, &manifest, &[], async {
            slow_released.await.expect("the quick publish ends");
            Ok::<_, CommitError>("slow")
        });
        let quick = async {
            let published = quick_ticket
                .publish(storage.as_ref(), &manifest, &manifest, &[], async {
                    Ok::<_, CommitError>("quick")
                })
                .await;
            quick_done.send(()).expect("the slow publish waits");
            published
        };
        let (slow, quick) = timeout(Duration::from_secs(10), async { tokio::join!(slow, quick) })
            .await
            .expect("a publish waited on another publish's writes");
        assert_eq!(
            (slow.expect("slow"), quick.expect("quick")),
            ("slow", "quick")
        );
    }

    /// A commit whose pointer swap lost a race keeps its term-index layer for the next attempt.
    /// A sweep that deletes the layer and its root before that attempt publishes gives it up,
    /// though the root it derives again is its own upload: the slices that root names are checked
    /// from its bytes, not storage. The attempt after writes the layer again and lands.
    #[test]
    fn a_commit_writing_a_new_root_checks_its_slices_against_a_sweep_before_its_publish() {
        let dir = tempdir().expect("tempdir");
        let local: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let faults = FaultStorage::wrap(Arc::clone(&local));
        let storage: Arc<dyn StorageProvider> = faults.clone();
        let st =
            Supertable::create(default_supertable_options().with_storage(Arc::clone(&storage)))
                .expect("create");
        let commit = |title: &str| {
            let mut writer = st.append_writer().expect("append writer");
            writer.append(&build_title_batch(&[title])).expect("append");
            writer.commit()
        };
        commit("alpha").expect("first commit");
        let rt = Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("runtime");
        let before: HashSet<String> = rt
            .block_on(local.list_with_prefix(TERM_INDEX_STORAGE_PREFIX))
            .expect("list")
            .into_iter()
            .collect();

        // The second commit's first pointer swap loses its race. The pointer read after it, on
        // the way to the next attempt and outside any publish, is when a sweep deletes every
        // term-index object the commit wrote.
        let swept: Arc<Mutex<HashSet<String>>> = Arc::default();
        let sweep: Arc<Mutex<Option<Box<dyn FnOnce() + Send>>>> = {
            let (fence, local, swept) = (
                Arc::clone(&st.inner().reclaim_fence),
                Arc::clone(&local),
                Arc::clone(&swept),
            );
            Arc::new(Mutex::new(Some(Box::new(move || {
                thread::spawn(move || {
                    Builder::new_current_thread()
                        .enable_all()
                        .build()
                        .expect("sweep runtime")
                        .block_on(async {
                            let mut sweeping = fence.sweep().await;
                            let written: HashSet<String> = local
                                .list_with_prefix(TERM_INDEX_STORAGE_PREFIX)
                                .await
                                .expect("list")
                                .into_iter()
                                .filter(|key| !before.contains(key))
                                .collect();
                            sweeping.deleting(Arc::new(written.clone()));
                            for key in &written {
                                local.delete(key).await.expect("delete");
                            }
                            *swept.lock().expect("swept") = written;
                            drop(sweeping);
                        });
                })
                .join()
                .expect("sweep");
            }))))
        };
        let pointer_read = |sweep: &Arc<Mutex<Option<Box<dyn FnOnce() + Send>>>>| {
            let sweep = Arc::clone(sweep);
            move || {
                if let Some(run) = sweep.lock().expect("sweep").take() {
                    run();
                }
            }
        };
        let (on_get, on_head, chained) =
            (pointer_read(&sweep), pointer_read(&sweep), faults.clone());
        faults.before(FaultOp::PutIfMatch, POINTER_PATH, move || {
            chained.before(FaultOp::Get, POINTER_PATH, on_get);
            chained.before(FaultOp::Head, POINTER_PATH, on_head);
        });
        faults.fail_with(
            FaultKind::Precondition,
            FaultOp::PutIfMatch,
            POINTER_PATH,
            1,
        );
        commit("beta").expect("the second commit lands");

        let swept = swept.lock().expect("swept").clone();
        let root = st
            .inner()
            .manifest
            .load_full()
            .term_index_ref()
            .expect("a term index")
            .clone();
        let root = rt
            .block_on(term_index::load_root(storage.as_ref(), &root))
            .expect("the published root is stored");
        let named: Vec<String> = term_index::object_uris(&root).collect();
        assert!(
            named.iter().any(|uri| swept.contains(uri)),
            "the sweep deleted a slice the published root names: swept {swept:?}"
        );
        for uri in named {
            rt.block_on(storage.head(&uri))
                .unwrap_or_else(|e| panic!("the published root names {uri}, not stored: {e}"));
        }
    }
}
