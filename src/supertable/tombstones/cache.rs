// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! Per-process reader-side cache of per-superfile tombstone
//! bitmaps.
//!
//! ## Why a cache
//!
//! The reader's per-superfile filter has to know which doc-ids are
//! tombstoned before it can drop them from result sets. The
//! source of truth is `superfiles/<superfile_id>.tombstones` on
//! object storage. Hitting storage on every query would dominate
//! the hot path; the cache holds a [`RoaringBitmap`] per superfile
//! and validates it against the manifest's tombstone-seq map so
//! steady-state cost is ~30 ns per superfile per query (a DashMap
//! lookup + a seq compare).
//!
//! ## Freshness model
//!
//! The manifest's `tombstone_seqs` map is the single freshness
//! authority: the mutation pipeline stamps `superfile_id →
//! manifest_id` into the manifest right after its sidecar CAS-PUTs
//! land, so the map names exactly which sidecars exist and which
//! version of each a reader should hold. The cache keeps the view
//! current via [`SidecarCache::reconcile`], called wherever a new
//! manifest is swapped in. On lookup:
//!
//! - Superfile absent from the map → **no sidecar exists**; return
//!   the shared empty bitmap. No entry, no storage GET, ever.
//! - Cached entry's seq matches the map → return it. Hot path;
//!   no I/O and no TTL — an unchanged sidecar is fresh forever.
//! - Otherwise (no entry, or the map moved past it) → refresh from
//!   storage and record the map's seq on the new entry.
//!
//! Cross-process delete visibility is therefore bounded by manifest
//! freshness (the read-consistency window), not by a cache TTL.
//!
//! ## Pinned readers
//!
//! A reader pins its own [`ManifestSnapshot`] and reads through a handle
//! pinned to it ([`SidecarCache::pinned_to`]): each bitmap lookup takes the
//! superfile's seq from that manifest, not from the newest one, and the
//! cache keeps the bitmap as of each recent seq ([`VERSIONS_KEPT`]). So a
//! reader sees a superfile a later commit removed with the tombstones its
//! own manifest gives it, and a row an update retired after the reader's
//! snapshot stays live for it until the replacement is in its snapshot
//! too. A sidecar read from storage is the newest, so it is kept as the
//! bitmap of a seq only when nothing newer is known for the superfile, and
//! the writer reads each sidecar it stamps right after the commit that
//! stamped it ([`SidecarCache::capture`]). An update lands its bits before
//! the commit that publishes its replacement rows; until that commit every
//! read takes them out ([`SidecarStore::landing`]), and after it a read of
//! an older seq still does ([`SidecarStore::released`]).
//!
//! Both hold within one process. A process that did not land an update
//! reads its bits from storage like any other, and a process restarted
//! between an update's landing and its publish no longer knows the bits.
//! Such a read misses the old rows until the commit that publishes their
//! replacements: zero hits for them, not two. That window is the update's
//! own land-to-append time, or, when the writer crashed in it, until a
//! recovery sweep publishes the update (a handle runs one when it first
//! loads the table's statistics, and takes a WAL over once its writer's
//! lease has lapsed).
//!
//! A reader pinned to a seq the cache no longer keeps (more than
//! [`VERSIONS_KEPT`] stamps ago, or one whose post-commit read failed)
//! reads the newest sidecar from storage, as an unpinned read does. The
//! bits of the last [`VERSIONS_KEPT`] updates this process published in the
//! superfile are still taken out; past those, or for an update another
//! process drove, it can miss a row whose replacement its snapshot does not
//! hold.
//!
//! ## Seal freshness
//!
//! Sealing (compaction stamping a [`SealRecord`] onto a sidecar)
//! changes sidecar content without going through the tombstone
//! phase, so it does not bump the seq. The seal-consuming lookups
//! ([`SidecarCache::seal_for`], [`SidecarCache::sidecar_for`])
//! additionally bound entry age by [`DEFAULT_SEAL_TTL`] so a
//! cross-process seal is observed within that window.
//!
//! For the same reason the absent rule above does not apply to seal
//! lookups: a compactor seals a superfile that has never had a
//! tombstone by creating its sidecar, and the seq map never learns of
//! it. A seal lookup on an id the map does not name therefore reads
//! storage (once per [`DEFAULT_SEAL_TTL`]) instead of answering "no
//! sidecar", and [`SidecarCache::prefetch_seals`] batches those reads
//! for the compaction planner behind one listing of the sidecar prefix,
//! so a superfile with no sidecar at all costs no read. Bitmap lookups
//! keep the absent rule:
//! a tombstone can only land through the tombstone phase, which does
//! bump the seq.

use std::{
    collections::{BTreeMap, HashSet},
    ops::Deref,
    sync::Arc,
    time::{Duration, Instant},
};

use arc_swap::ArcSwap;
use dashmap::DashMap;
use futures::{StreamExt, stream};
use roaring::RoaringBitmap;
use tracing::debug;
use uuid::Uuid;

use crate::{
    runtime_bridge::bridge_sync_to_async,
    supertable::{
        ManifestSnapshot,
        wal::{SealRecord, WalStore},
    },
};

/// Freshness bound for seal-consuming lookups — 1 second. A
/// cached entry whose seq matches the manifest is fresh forever
/// for bitmap reads, but a seal can land without a seq bump, so
/// [`SidecarCache::seal_for`] / [`SidecarCache::sidecar_for`]
/// re-GET entries older than this. Coarse enough to amortize
/// across compaction's selection sweeps.
pub const DEFAULT_SEAL_TTL: Duration = Duration::from_secs(1);

/// Sidecar GETs in flight at once from a seal prefetch. The compaction
/// planner prefetches every superfile the manifest lists, so an unbounded
/// fan-out would put a whole table's worth of requests on the provider at
/// once and trade the ids it throttles for serial re-reads. A query's
/// bitmap prefetch has its own, configured bound (`prefetch_limit`).
const SIDECAR_FETCH_MAX_IN_FLIGHT: usize = 32;

/// Exact bitmaps kept per superfile, one per tombstone seq, newest last. A
/// reader pinned to a manifest looks its superfiles' bitmaps up at the seqs
/// that manifest names, so it needs the bitmap as of that seq even after a
/// later mutation has stamped a newer one: storage holds only the newest.
/// Readers live for a query, so a few versions cover every reader in flight.
const VERSIONS_KEPT: usize = 16;

/// Reader-side snapshot of the manifest's per-superfile tombstone
/// versions. Built from
/// [`ManifestSnapshot::get_tombstone_seqs`](crate::supertable::manifest::ManifestSnapshot::get_tombstone_seqs)
/// wherever a new manifest is swapped in, and pushed into the
/// cache via [`SidecarCache::reconcile`].
#[derive(Debug, Default)]
pub struct TombstoneSeqView {
    /// `manifest_id` of the manifest this view was taken from.
    /// [`SidecarCache::reconcile`] is forward-only on this field,
    /// so a racing stale refresh can never regress the view.
    pub manifest_id: u64,
    /// `superfile_id →` seq of that superfile's sidecar (the
    /// `manifest_id` of the commit whose tombstone phase last
    /// changed it). Absence means the superfile has no sidecar.
    pub seqs: BTreeMap<Uuid, u64>,
}

/// Typed failures from cache refresh. The cache's hot path is
/// infallible; this only surfaces when a seq-mismatch / first-miss
/// refresh has to hit storage and fails.
#[derive(Debug, thiserror::Error)]
pub enum SidecarCacheError {
    /// Underlying storage failed (network blip, throttling, codec
    /// error). The cache leaves the previous entry (if any)
    /// untouched so a subsequent retry has a clean shot.
    #[error("tombstone sidecar refresh failed for {superfile_id}: {message}")]
    RefreshFailed { superfile_id: Uuid, message: String },
}

/// Per-process tombstone-sidecar cache. Owned by `SupertableInner`
/// when storage is attached; absent otherwise (in-memory-only
/// supertables have no sidecars to cache).
///
/// Cheap to `Arc`-share across the query paths. The
/// [`DashMap`] sharding makes per-superfile lookups
/// concurrency-safe without a per-cache lock.
#[derive(Debug, Clone)]
pub struct SidecarCache {
    shared: Arc<SidecarStore>,
    /// The manifest a reader pinned, when this handle is a reader's
    /// ([`Self::pinned_to`]): its bitmap lookups resolve each superfile's
    /// seq in that manifest rather than in the newest one this process has
    /// seen. Unpinned (maintenance, compaction) lookups use the newest.
    pinned: Option<Arc<ManifestSnapshot>>,
}

/// What every handle of one table's [`SidecarCache`] shares.
#[derive(Debug)]
pub struct SidecarStore {
    inner: DashMap<Uuid, CachedSidecar>,
    seal_ttl: Duration,
    seq_view: ArcSwap<TombstoneSeqView>,
    /// Shared "no tombstones" bitmap handed out for superfiles
    /// absent from the seq map, so the by-far-common case
    /// allocates nothing.
    empty_bitmap: Arc<RoaringBitmap>,
    wal_store: WalStore,
    /// Sidecar reads a [`SidecarCache::prefetch`] keeps in flight.
    prefetch_limit: usize,
    /// Bits updates in this process have landed, per superfile. A sidecar
    /// read from storage is the newest, so it holds these bits before the
    /// commit that publishes an update's replacement rows, and still holds
    /// them for a reader pinned to a manifest older than that commit; the
    /// cache takes them out of every read of a seq older than that
    /// commit's, so no reader loses a row whose replacement it cannot see.
    /// A published update's bits stay after its release, at most
    /// [`VERSIONS_KEPT`] updates per superfile, like the bitmap versions.
    update_bits: DashMap<Uuid, Vec<HeldBits>>,
}

/// One cached entry. `etag` is the storage-layer etag returned
/// on the last successful GET; reserved for the eventual
/// conditional-GET optimization that turns seq-stale refreshes
/// into 304s instead of full body fetches.
///
/// `bitmap` is `Arc`-wrapped so the cache can hand out the
/// shared snapshot without cloning the bytes on every read.
/// `seal` is cached to enable compaction selection to check
/// sealed status without a storage roundtrip.
#[derive(Debug, Clone)]
struct CachedSidecar {
    #[allow(dead_code)]
    etag: Option<String>,
    bitmap: Arc<RoaringBitmap>,
    seal: Option<SealRecord>,
    /// The seq-view value this entry was fetched under, `None` when
    /// the view did not name the superfile (a seal lookup fetched it).
    /// The entry is bitmap-fresh exactly while this matches the
    /// current view's seq for the superfile.
    seq: Option<u64>,
    /// When the entry was fetched — bounds seal staleness (see
    /// [`DEFAULT_SEAL_TTL`]); bitmap reads ignore it.
    fetched_at: Instant,
    /// The bitmap as of each recent seq, oldest first, at most
    /// [`VERSIONS_KEPT`]: what a reader pinned to an older manifest reads.
    versions: Vec<(u64, Arc<RoaringBitmap>)>,
}

/// One update's landed bits in one superfile (see
/// [`SidecarStore::update_bits`]).
#[derive(Debug)]
struct HeldBits {
    /// The update's WAL id.
    op: i128,
    bits: RoaringBitmap,
    /// The superfile's tombstone seq in the commit that published the
    /// update, once that commit is in: a read of this seq or a later one
    /// keeps the bits, an older one takes them out. `None` until then.
    published_at: Option<u64>,
}

impl CachedSidecar {
    /// The bitmap as of `seq`, when this entry holds it.
    fn version(&self, seq: u64) -> Option<&Arc<RoaringBitmap>> {
        if self.seq == Some(seq) {
            return Some(&self.bitmap);
        }
        self.versions
            .iter()
            .find(|(s, _)| *s == seq)
            .map(|(_, b)| b)
    }

    /// The newest seq this entry knows a bitmap for.
    fn newest_seq(&self) -> Option<u64> {
        self.versions.last().map(|(s, _)| *s).max(self.seq)
    }
}

impl Deref for SidecarCache {
    type Target = SidecarStore;

    fn deref(&self) -> &SidecarStore {
        &self.shared
    }
}

impl SidecarStore {
    /// Update `op` is about to land `locals` in `superfile_id`'s sidecar:
    /// keep them out of every read until [`Self::released`]. Called
    /// before the write, so no read can see the bits before the cache
    /// knows to take them out.
    pub fn landing(&self, op: i128, superfile_id: Uuid, locals: &[u32]) {
        let bits: RoaringBitmap = locals.iter().copied().collect();
        let mut held = self.update_bits.entry(superfile_id).or_default();
        match held.iter_mut().find(|h| h.op == op) {
            Some(have) => have.bits |= bits,
            None => held.push(HeldBits {
                op,
                bits,
                published_at: None,
            }),
        }
    }

    /// The write [`Self::landing`] announced for `op` in `superfile_id`
    /// did not land (the sidecar was sealed): stop taking its bits out.
    pub fn not_landed(&self, op: i128, superfile_id: Uuid) {
        if let Some(mut held) = self.update_bits.get_mut(&superfile_id) {
            held.retain(|h| h.op != op);
        }
        self.update_bits
            .remove_if(&superfile_id, |_, held| held.is_empty());
    }

    /// This process is done driving update `op`. If the commit publishing
    /// its replacement rows and tombstone stamps is in ([`Self::published`]),
    /// its bits read as deletes at that commit's seq and later, and are
    /// still taken out of a read of an older seq: a reader pinned before
    /// the commit that first reads the superfile now reads it from storage,
    /// bits and all, and would otherwise lose the row. Otherwise this
    /// process stopped driving it (a step failed), whoever finishes it (a
    /// retry or a recovery sweep, here or in another process) publishes it
    /// later, and its bits stop being taken out: held, they would hide every
    /// later delete of those rows here for as long as the process lives,
    /// since only a publish in this process would clear them.
    pub fn released(&self, op: i128) {
        for mut held in self.update_bits.iter_mut() {
            held.retain(|h| h.op != op || h.published_at.is_some());
        }
        self.update_bits.retain(|_, held| !held.is_empty());
    }

    /// The commit publishing update `op` is in `manifest`: from here on a
    /// read of each superfile it stamped, at that stamp's seq or later,
    /// keeps the update's bits, while a reader pinned to an older manifest
    /// still has them taken out. Called before `manifest` becomes this
    /// process's current one, so no read at the new seq caches a bitmap
    /// missing the bits. A superfile the commit did not stamp has left the
    /// table with its rows, so its bits stop being held.
    pub fn published(&self, op: i128, manifest: &ManifestSnapshot) {
        let seqs = manifest.get_tombstone_seqs();
        for mut held in self.update_bits.iter_mut() {
            let seq = seqs.and_then(|seqs| seqs.get(held.key()).copied());
            match seq {
                Some(seq) => held
                    .iter_mut()
                    .filter(|h| h.op == op)
                    .for_each(|h| h.published_at = Some(seq)),
                None => held.retain(|h| h.op != op),
            }
            // Keep the newest published updates, like the bitmap versions:
            // a reader pinned further back reads newer tombstones once.
            let published = held.iter().filter(|h| h.published_at.is_some()).count();
            if published > VERSIONS_KEPT {
                let mut ats: Vec<u64> = held.iter().filter_map(|h| h.published_at).collect();
                ats.sort_unstable();
                let floor = ats[published - VERSIONS_KEPT];
                held.retain(|h| h.published_at.is_none_or(|at| at >= floor));
            }
        }
        self.update_bits.retain(|_, held| !held.is_empty());
    }

    /// `bitmap` read from storage for `superfile_id`, as of `seq`: less the
    /// bits of each update in this process whose publishing commit is not
    /// in a manifest naming `seq`, released or not. The flag says whether the result may be
    /// cached as the bitmap of `seq`: not while an update holding bits here
    /// is unpublished, since a refresh can make its commit current before
    /// [`Self::published`] runs, and the bitmap would then stand for that
    /// commit's seq without the bits.
    fn without_update_bits(
        &self,
        superfile_id: Uuid,
        seq: Option<u64>,
        bitmap: RoaringBitmap,
    ) -> (RoaringBitmap, bool) {
        let Some(held) = self.update_bits.get(&superfile_id) else {
            return (bitmap, true);
        };
        let mut cacheable = true;
        let bitmap = held.iter().fold(bitmap, |b, h| match h.published_at {
            Some(at) if seq.is_some_and(|seq| seq >= at) => b,
            Some(_) => b - &h.bits,
            None => {
                cacheable = false;
                b - &h.bits
            }
        });
        (bitmap, cacheable)
    }
}

/// Which freshness rule a lookup applies (see the module docs).
#[derive(Clone, Copy, PartialEq, Eq)]
enum Freshness {
    /// Seq match alone proves freshness — bitmap-only consumers.
    Bitmap,
    /// Seq match plus a [`DEFAULT_SEAL_TTL`] age bound — seal
    /// consumers, because seals land without a seq bump.
    Seal,
}

impl SidecarCache {
    /// Construct a cache backed by the supplied [`WalStore`],
    /// born with `initial_view` (the tombstone-seq view of the
    /// manifest the owning supertable handle was opened with). A
    /// [`Self::prefetch`] keeps at most `prefetch_limit` reads in
    /// flight; zero means one.
    pub fn new(
        wal_store: WalStore,
        seal_ttl: Duration,
        initial_view: Arc<TombstoneSeqView>,
        prefetch_limit: usize,
    ) -> Self {
        Self {
            shared: Arc::new(SidecarStore {
                inner: DashMap::new(),
                seal_ttl,
                seq_view: ArcSwap::new(initial_view),
                empty_bitmap: Arc::new(RoaringBitmap::new()),
                wal_store,
                prefetch_limit: prefetch_limit.max(1),
                update_bits: DashMap::new(),
            }),
            pinned: None,
        }
    }

    /// This cache for a reader of `manifest`: its bitmap lookups read each
    /// superfile's tombstones as of the seq `manifest` names for it, so a
    /// reader sees the rows its own snapshot holds live, whatever commits
    /// land while it runs. Without it, a lookup read the newest seq map: a
    /// superfile a compaction removed since read as having no tombstones,
    /// and a row an update retired after the snapshot read as gone before
    /// its replacement was in the snapshot.
    pub fn pinned_to(&self, manifest: Arc<ManifestSnapshot>) -> Self {
        Self {
            shared: Arc::clone(&self.shared),
            pinned: Some(manifest),
        }
    }

    /// The seq a bitmap lookup reads `superfile_id` at: the pinned
    /// manifest's, else the newest view's. `None` means no sidecar.
    fn bitmap_seq(&self, superfile_id: Uuid) -> Option<u64> {
        match &self.pinned {
            Some(manifest) => manifest
                .get_tombstone_seqs()
                .and_then(|seqs| seqs.get(&superfile_id).copied()),
            None => self.seq_view.load().seqs.get(&superfile_id).copied(),
        }
    }

    /// Read the sidecars a commit just stamped, each at the seq it stamped,
    /// so readers of that commit's manifest find that bitmap here even
    /// once a later commit stamps a newer one: storage holds only the
    /// newest, and a reader of an older seq that misses here reads it. A
    /// read that fails is left to the lookup that needs it.
    pub async fn capture(&self, stamped: &[(Uuid, u64)]) {
        let missing: Vec<(Uuid, Option<u64>)> = stamped
            .iter()
            .filter(|(id, seq)| self.inner.get(id).is_none_or(|e| e.version(*seq).is_none()))
            .map(|(id, seq)| (*id, Some(*seq)))
            .collect();
        self.fetch_batch(missing, Instant::now(), SIDECAR_FETCH_MAX_IN_FLIGHT)
            .await;
    }

    /// Cache what storage returned for `superfile_id`, read for `seq`.
    /// The read is the newest on storage, so it stands for `seq` only when
    /// nothing newer than `seq` is known for the superfile: a reader
    /// pinned to an older manifest reading it then gets the newer bitmap
    /// once, and the cache keeps what it had. Kept versions carry over.
    fn store(&self, superfile_id: Uuid, fetched: CachedSidecar) {
        let view_seq = self.seq_view.load().seqs.get(&superfile_id).copied();
        let mut fetched = fetched;
        match self.inner.entry(superfile_id) {
            dashmap::mapref::entry::Entry::Occupied(mut held) => {
                let newest = held.get().newest_seq().max(view_seq);
                if fetched.seq.is_some() && fetched.seq < newest {
                    return;
                }
                let mut versions = std::mem::take(&mut held.get_mut().versions);
                if let Some(old) = held.get().seq
                    && !versions.iter().any(|(s, _)| *s == old)
                {
                    versions.push((old, Arc::clone(&held.get().bitmap)));
                }
                if let Some(seq) = fetched.seq {
                    versions.retain(|(s, _)| *s != seq);
                    versions.push((seq, Arc::clone(&fetched.bitmap)));
                }
                versions.sort_unstable_by_key(|(s, _)| *s);
                let excess = versions.len().saturating_sub(VERSIONS_KEPT);
                versions.drain(..excess);
                fetched.versions = versions;
                held.insert(fetched);
            }
            dashmap::mapref::entry::Entry::Vacant(slot) => {
                if fetched.seq.is_some() && fetched.seq < view_seq {
                    return;
                }
                if let Some(seq) = fetched.seq {
                    fetched.versions = vec![(seq, Arc::clone(&fetched.bitmap))];
                }
                slot.insert(fetched);
            }
        }
    }

    /// Install a newer seq view. Forward-only on
    /// `view.manifest_id` — a concurrent older view (e.g. a stale
    /// refresh racing the writer's own stamp) is dropped, so the
    /// cache's freshness authority never moves backwards.
    pub fn reconcile(&self, view: Arc<TombstoneSeqView>) {
        loop {
            let current = self.seq_view.load();
            if view.manifest_id <= current.manifest_id {
                return;
            }
            let prev = self.seq_view.compare_and_swap(&*current, Arc::clone(&view));
            if Arc::ptr_eq(&prev, &current) {
                return;
            }
        }
    }

    /// `manifest_id` of the currently-installed seq view. Callers
    /// use this to skip building a view the cache would drop.
    pub fn view_manifest_id(&self) -> u64 {
        self.seq_view.load().manifest_id
    }

    /// Whether the manifest this cache follows records tombstones for
    /// `superfile_id` at all, from the sequence view alone: no sidecar is
    /// read. A superfile without them has every row live.
    pub fn may_have_tombstones(&self, superfile_id: Uuid) -> bool {
        self.bitmap_seq(superfile_id).is_some()
    }

    /// Concurrently refresh every id whose cached view is missing or
    /// seq-stale, so a subsequent per-superfile [`Self::bitmap_for`]
    /// sweep is all cache hits.
    ///
    /// This is the hot-path entry point for a wide fan-out: it
    /// replaces N *serial* blocking storage GETs (one per superfile,
    /// each a sync→async bridge) with one concurrent batch, whose wall
    /// cost is ≈ one round trip per `prefetch_limit` stale superfiles
    /// rather than one each. The batch keeps at most `prefetch_limit`
    /// reads in flight, so a fan-out over thousands of superfiles that
    /// all carry deletes does not start thousands of requests together.
    /// Ids absent from the seq map have no sidecar and ids whose entry
    /// matches the map are already fresh, so in the no-new-deletes
    /// steady state this issues zero GETs. A per-id refresh error is
    /// left for the later [`Self::bitmap_for`] call to surface; the
    /// batch never fails as a whole.
    pub async fn prefetch(&self, superfile_ids: &[Uuid], now: Instant) {
        let stale = self.stale_entries(superfile_ids, now, Freshness::Bitmap);
        self.fetch_batch(stale, now, self.prefetch_limit).await;
    }

    /// As [`Self::prefetch`], for a caller that will read seals, under the
    /// seal freshness rule: ids the seq map does not name are candidates
    /// too, since a seal creates the sidecar of a superfile that never had
    /// a tombstone without the map learning of it, and an entry older than
    /// [`DEFAULT_SEAL_TTL`] is stale.
    ///
    /// One listing of the sidecar prefix says which superfiles have a
    /// sidecar at all, so an id the map does not name is read only when
    /// the listing names it, and is otherwise recorded as having none
    /// without a GET: a table with no tombstones and no seals in place
    /// costs a listing per call rather than a GET per superfile. Ids the
    /// map names are read regardless of the listing, which is what the map
    /// promises, and if the listing fails every stale id is read. The
    /// reads run [`SIDECAR_FETCH_MAX_IN_FLIGHT`] at a time, a fixed bound
    /// rather than [`Self::prefetch`]'s configured one: the caller is a
    /// maintenance pass over a whole table, not a query.
    ///
    /// `superfile_ids` is every id the caller may consult. An entry that
    /// only a seal lookup created (the seq map does not name it) for an id
    /// not in that set belongs to a superfile the table no longer lists,
    /// and is dropped here: nothing else evicts, and without this the
    /// cache would grow with everything the table ever listed rather than
    /// with what it lists now.
    pub async fn prefetch_seals(&self, superfile_ids: &[Uuid], now: Instant) {
        let listed: HashSet<Uuid> = superfile_ids.iter().copied().collect();
        self.inner
            .retain(|id, entry| entry.seq.is_some() || listed.contains(id));
        let stale = self.stale_entries(superfile_ids, now, Freshness::Seal);
        if stale.is_empty() {
            return;
        }
        let on_storage: Option<HashSet<Uuid>> = match self.wal_store.list_tombstone_ids().await {
            Ok(ids) => Some(ids.into_iter().collect()),
            Err(e) => {
                debug!(error = %e, "sidecar listing failed; every stale sidecar is read");
                None
            }
        };
        let (to_read, absent): (Vec<_>, Vec<_>) = stale.into_iter().partition(|(id, expected)| {
            expected.is_some() || on_storage.as_ref().is_none_or(|ids| ids.contains(id))
        });
        for (id, expected) in absent {
            self.record_absent(id, expected, now);
        }
        self.fetch_batch(to_read, now, SIDECAR_FETCH_MAX_IN_FLIGHT)
            .await;
    }

    /// The ids among `superfile_ids` whose entry is missing or not fresh
    /// under `freshness`, each with the seq the map names for it. Under the
    /// bitmap rule an id the map does not name has no sidecar and is left
    /// out; under the seal rule it is a candidate like any other.
    fn stale_entries(
        &self,
        superfile_ids: &[Uuid],
        now: Instant,
        freshness: Freshness,
    ) -> Vec<(Uuid, Option<u64>)> {
        let view = self.seq_view.load();
        superfile_ids
            .iter()
            .filter_map(|id| {
                let expected = match freshness {
                    Freshness::Bitmap => self.bitmap_seq(*id),
                    Freshness::Seal => view.seqs.get(id).copied(),
                };
                if expected.is_none() && freshness == Freshness::Bitmap {
                    return None;
                }
                match self.inner.get(id) {
                    Some(entry) if self.is_fresh(entry.value(), expected, now, freshness) => None,
                    _ => Some((*id, expected)),
                }
            })
            .collect()
    }

    /// Whether `entry` still answers for a superfile the map names
    /// `expected` for: a seq match, and for a seal consumer an age under
    /// the seal TTL as well.
    fn is_fresh(
        &self,
        entry: &CachedSidecar,
        expected: Option<u64>,
        now: Instant,
        freshness: Freshness,
    ) -> bool {
        let seq_fresh = entry.seq == expected;
        match freshness {
            Freshness::Bitmap => seq_fresh || expected.is_some_and(|s| entry.version(s).is_some()),
            Freshness::Seal => seq_fresh && now.duration_since(entry.fetched_at) < self.seal_ttl,
        }
    }

    /// Record that `superfile_id` has no sidecar on storage.
    fn record_absent(&self, superfile_id: Uuid, expected: Option<u64>, now: Instant) {
        self.store(
            superfile_id,
            CachedSidecar {
                etag: None,
                bitmap: Arc::clone(&self.empty_bitmap),
                seal: None,
                seq: expected,
                fetched_at: now,
                versions: Vec::new(),
            },
        );
    }

    /// Fetch every `(id, expected seq)` concurrently, `max_in_flight` at a
    /// time, and cache what comes back. A per-id error leaves any prior
    /// entry untouched; the serial lookup that follows re-attempts and
    /// surfaces it if the id is actually consulted.
    async fn fetch_batch(
        &self,
        stale: Vec<(Uuid, Option<u64>)>,
        now: Instant,
        max_in_flight: usize,
    ) {
        if stale.is_empty() {
            return;
        }
        let results: Vec<_> = stream::iter(stale)
            .map(|(id, expected)| {
                let wal_store = self.wal_store.clone();
                async move { (id, expected, wal_store.get_tombstones(id).await) }
            })
            .buffer_unordered(max_in_flight)
            .collect()
            .await;
        for (id, expected, result) in results {
            let (bitmap, seal, etag) = match result {
                Ok(Some((sidecar, etag))) => {
                    let (bitmap, cacheable) =
                        self.without_update_bits(id, expected, sidecar.bitmap);
                    if !cacheable {
                        continue;
                    }
                    (Arc::new(bitmap), sidecar.seal, Some(etag))
                }
                Ok(None) => {
                    self.record_absent(id, expected, now);
                    continue;
                }
                Err(e) => {
                    debug!(
                        superfile_id = %id,
                        error = %e,
                        "sidecar prefetch failed; the lookup that consults it re-reads"
                    );
                    continue;
                }
            };
            self.store(
                id,
                CachedSidecar {
                    etag,
                    bitmap,
                    seal,
                    seq: expected,
                    fetched_at: now,
                    versions: Vec::new(),
                },
            );
        }
    }

    /// Fetch bitmap and seal for `superfile_id` from cache or storage.
    /// Hot path: O(1) seq-map lookup (+ DashMap lookup when a sidecar
    /// exists). Cold path: sync-bridges to the async storage GET.
    /// `now` is hoisted to the caller so a per-query `Instant::now()`
    /// is amortized across every per-superfile lookup in that query.
    fn fetch_sidecar(
        &self,
        superfile_id: Uuid,
        now: Instant,
        freshness: Freshness,
    ) -> Result<(Arc<RoaringBitmap>, Option<SealRecord>), SidecarCacheError> {
        let expected = match freshness {
            Freshness::Bitmap => self.bitmap_seq(superfile_id),
            Freshness::Seal => self.seq_view.load().seqs.get(&superfile_id).copied(),
        };
        if expected.is_none() && freshness == Freshness::Bitmap {
            // The seq map is authoritative for a bitmap's existence: a
            // tombstone lands through the tombstone phase, which names
            // the sidecar here, so absent means no bitmap and there is
            // nothing to fetch. A seal does not go through that phase,
            // so a seal lookup falls through to the cache and storage.
            // A pinned handle asks the manifest its reader holds, so a
            // superfile a later commit removed still reads its bitmap.
            return Ok((Arc::clone(&self.empty_bitmap), None));
        }
        if let Some(entry) = self.inner.get(&superfile_id)
            && self.is_fresh(entry.value(), expected, now, freshness)
        {
            let bitmap = match (freshness, expected) {
                (Freshness::Bitmap, Some(seq)) => entry.version(seq).unwrap_or(&entry.bitmap),
                _ => &entry.bitmap,
            };
            return Ok((Arc::clone(bitmap), entry.seal.clone()));
        }

        // Cold path: refresh from storage.
        self.refresh_and_return_sidecar(superfile_id, expected)
    }

    /// Return the current bitmap for `superfile_id`. Hot path:
    /// O(1) lookups + a seq compare. Cold path: sync-bridges to
    /// the async storage GET via the same `block_in_place +
    /// block_on` pattern the rest of the query layer uses; falls
    /// through to a fresh `current_thread` runtime when called
    /// from outside any tokio context (e.g., a rayon worker).
    ///
    /// `now` is hoisted to the caller so a per-query
    /// `Instant::now()` is amortized across every per-superfile
    /// lookup in that query.
    pub fn bitmap_for(
        &self,
        superfile_id: Uuid,
        now: Instant,
    ) -> Result<Arc<RoaringBitmap>, SidecarCacheError> {
        self.fetch_sidecar(superfile_id, now, Freshness::Bitmap)
            .map(|(bitmap, _)| bitmap)
    }

    /// Return the seal record for `superfile_id` if present. Compaction
    /// selection uses this to check sealed status without a storage roundtrip.
    pub fn seal_for(
        &self,
        superfile_id: Uuid,
        now: Instant,
    ) -> Result<Option<SealRecord>, SidecarCacheError> {
        self.fetch_sidecar(superfile_id, now, Freshness::Seal)
            .map(|(_, seal)| seal)
    }

    /// Return both the bitmap and seal for `superfile_id`. Compaction
    /// merge operations use this to fetch complete sidecar state in one
    /// cache lookup.
    pub fn sidecar_for(
        &self,
        superfile_id: Uuid,
        now: Instant,
    ) -> Result<(Arc<RoaringBitmap>, Option<SealRecord>), SidecarCacheError> {
        self.fetch_sidecar(superfile_id, now, Freshness::Seal)
    }

    /// Drop every cached entry. Useful for tests; also for any
    /// future code path that wants to force a wholesale refresh.
    #[cfg(test)]
    pub fn clear(&self) {
        self.inner.clear();
    }

    /// Number of cached entries. Exposed for tests and for the
    /// overhead bench to confirm the cache reaches the expected
    /// shape (e.g., one entry per tombstoned superfile post-warmup, plus
    /// one per listed superfile once a compaction planner has read seals).
    pub fn len(&self) -> usize {
        self.inner.len()
    }

    /// `true` when the cache is empty.
    pub fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }

    /// Refresh from storage and return both bitmap and seal.
    /// Used by [`Self::fetch_sidecar`] to avoid redundant refresh logic.
    fn refresh_and_return_sidecar(
        &self,
        superfile_id: Uuid,
        expected_seq: Option<u64>,
    ) -> Result<(Arc<RoaringBitmap>, Option<SealRecord>), SidecarCacheError> {
        let wal_store = self.wal_store.clone();
        let result =
            bridge_sync_to_async(async move { wal_store.get_tombstones(superfile_id).await });

        let (bitmap, seal, etag) = match result {
            Ok(Some((sidecar, etag))) => {
                let (bitmap, cacheable) =
                    self.without_update_bits(superfile_id, expected_seq, sidecar.bitmap);
                let bitmap = Arc::new(bitmap);
                if !cacheable {
                    return Ok((bitmap, sidecar.seal));
                }
                (bitmap, sidecar.seal, Some(etag))
            }
            Ok(None) => (Arc::clone(&self.empty_bitmap), None, None),
            Err(e) => {
                return Err(SidecarCacheError::RefreshFailed {
                    superfile_id,
                    message: format!("{e}"),
                });
            }
        };

        let entry = CachedSidecar {
            etag,
            bitmap: Arc::clone(&bitmap),
            seal: seal.clone(),
            seq: expected_seq,
            fetched_at: Instant::now(),
            versions: Vec::new(),
        };

        self.store(superfile_id, entry);

        Ok((bitmap, seal))
    }
}

#[cfg(test)]
mod tests {
    use std::iter::once;

    use chrono::Utc;
    use tempfile::TempDir;
    use tokio::{join, time::sleep};

    use super::*;
    use crate::{
        storage::{LocalFsStorageProvider, StorageProvider},
        supertable::wal::tombstones_codec::TombstonesSidecar,
        test_helpers::slow_storage::SlowStorage,
    };

    /// How long each sidecar read takes, so reads in flight overlap.
    const READ_LATENCY: Duration = Duration::from_millis(5);
    /// Sidecar reads a prefetch in these tests keeps in flight.
    const PREFETCH_LIMIT: usize = 64;
    /// How often a test checks the reads in flight while it waits on them.
    const IN_FLIGHT_POLL: Duration = Duration::from_millis(1);
    /// How long a test waits for reads to reach the prefetch limit.
    const IN_FLIGHT_DEADLINE: Duration = Duration::from_secs(30);

    /// A prefetch over more superfiles with deletes than it keeps in flight
    /// reads at most its limit of sidecars at once, and reaches that many, so
    /// the limit is what bounds it. Reads are held until the limit is reached,
    /// so a slow runner cannot finish one before the last starts.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn prefetch_keeps_at_most_its_limit_of_reads_in_flight() {
        let dir = TempDir::new().expect("tempdir");
        let local: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let storage = SlowStorage::wrap(local, READ_LATENCY);
        let cache = SidecarCache::new(
            WalStore::new(storage.clone()),
            DEFAULT_SEAL_TTL,
            Arc::new(TombstoneSeqView::default()),
            PREFETCH_LIMIT,
        );
        let ids: Vec<Uuid> = (0..2 * PREFETCH_LIMIT)
            .map(|i| Uuid::from_u128(i as u128))
            .collect();
        let mapped: Vec<(Uuid, u64)> = ids.iter().map(|&id| (id, 1)).collect();
        cache.reconcile(view(1, &mapped));

        let reach_the_limit = async {
            let deadline = Instant::now() + IN_FLIGHT_DEADLINE;
            while storage.in_flight() < PREFETCH_LIMIT {
                assert!(
                    Instant::now() < deadline,
                    "timed out waiting for the limit of reads in flight"
                );
                sleep(IN_FLIGHT_POLL).await;
            }
            storage.release_reads();
        };
        storage.hold_reads();
        join!(cache.prefetch(&ids, Instant::now()), reach_the_limit);
        assert_eq!(
            storage.max_in_flight(),
            PREFETCH_LIMIT,
            "at most the limit of sidecar reads at once, and the prefetch reaches it"
        );
        assert_eq!(cache.len(), ids.len(), "every mapped id was read");
    }

    fn fixture() -> (TempDir, WalStore, SidecarCache) {
        let dir = TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let ws = WalStore::new(Arc::clone(&storage));
        let cache = SidecarCache::new(
            ws.clone(),
            DEFAULT_SEAL_TTL,
            Arc::new(TombstoneSeqView::default()),
            PREFETCH_LIMIT,
        );
        (dir, ws, cache)
    }

    /// A view at `manifest_id` mapping each id to `seq`.
    fn view(manifest_id: u64, entries: &[(Uuid, u64)]) -> Arc<TombstoneSeqView> {
        Arc::new(TombstoneSeqView {
            manifest_id,
            seqs: entries.iter().copied().collect(),
        })
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn unmapped_superfile_is_empty_with_no_entry_and_no_get() {
        let (_dir, ws, cache) = fixture();
        let sf_id = Uuid::from_u128(0xAB);
        // Even a sidecar physically present on storage is invisible
        // while the seq map doesn't name it — the map is the
        // authority for existence, so no GET is issued at all.
        let mut bitmap = RoaringBitmap::new();
        bitmap.insert(11);
        ws.put_tombstones(sf_id, None, &TombstonesSidecar { seal: None, bitmap })
            .await
            .expect("put");

        let cached = cache.bitmap_for(sf_id, Instant::now()).expect("lookup");
        assert!(cached.is_empty());
        assert_eq!(cache.len(), 0, "no entry is materialized for unmapped ids");
    }

    /// A compactor seals a superfile that never had a tombstone by creating
    /// its sidecar, and the manifest's seq map never learns of it. The seal
    /// lookups must still see it, so a planner does not hand out inputs
    /// another compactor holds; the bitmap lookup keeps answering from the
    /// map, with no entry of its own.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_seal_on_an_unmapped_superfile_is_seen_by_seal_lookups() {
        let (_dir, ws, cache) = fixture();
        let sf_id = Uuid::from_u128(0xBEEF);
        let seal = SealRecord {
            compaction_id: Uuid::from_u128(0x5EA1),
            sealed_at: Utc::now(),
        };
        ws.put_tombstones(
            sf_id,
            None,
            &TombstonesSidecar {
                seal: Some(seal.clone()),
                bitmap: RoaringBitmap::new(),
            },
        )
        .await
        .expect("put");

        let now = Instant::now();
        let seen = cache.seal_for(sf_id, now).expect("seal lookup");
        assert_eq!(
            seen.map(|s| s.compaction_id),
            Some(seal.compaction_id),
            "the serial seal lookup reads storage for an unmapped id"
        );
        let (bitmap, seen) = cache.sidecar_for(sf_id, now).expect("sidecar lookup");
        assert!(bitmap.is_empty());
        assert_eq!(seen.map(|s| s.compaction_id), Some(seal.compaction_id));
        assert!(
            cache.bitmap_for(sf_id, now).expect("bitmap").is_empty(),
            "the bitmap lookup still answers from the seq map"
        );
    }

    /// The planner's batch: unmapped ids are fetched alongside mapped ones,
    /// so the per-superfile seal lookups that follow are cache hits.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn prefetch_seals_fetches_unmapped_ids() {
        let (_dir, ws, cache) = fixture();
        let unmapped = Uuid::from_u128(0x1);
        let mapped = Uuid::from_u128(0x2);
        let untouched = Uuid::from_u128(0x3);
        for id in [unmapped, mapped] {
            ws.put_tombstones(
                id,
                None,
                &TombstonesSidecar {
                    seal: Some(SealRecord {
                        compaction_id: id,
                        sealed_at: Utc::now(),
                    }),
                    bitmap: RoaringBitmap::new(),
                },
            )
            .await
            .expect("put");
        }
        cache.reconcile(view(1, &[(mapped, 1)]));

        let now = Instant::now();
        cache
            .prefetch_seals(&[unmapped, mapped, untouched], now)
            .await;
        assert_eq!(cache.len(), 3, "one entry per prefetched id, sealed or not");
        for id in [unmapped, mapped] {
            let seal = cache.seal_for(id, now).expect("seal");
            assert_eq!(seal.map(|s| s.compaction_id), Some(id));
        }
        assert!(cache.seal_for(untouched, now).expect("seal").is_none());

        // A later prefetch that no longer lists the unmapped ids drops the
        // entries only their seal lookups created; the mapped one stays.
        cache.prefetch_seals(&[mapped], now).await;
        assert_eq!(
            cache.len(),
            1,
            "seal-only entries of unlisted ids are dropped"
        );
        assert!(cache.seal_for(mapped, now).expect("seal").is_some());
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn lookup_reflects_persisted_sidecar() {
        let (_dir, ws, cache) = fixture();
        let sf_id = Uuid::from_u128(0xCAFE);
        let mut bitmap = RoaringBitmap::new();
        bitmap.insert(1);
        bitmap.insert(3);
        bitmap.insert(5);
        let sidecar = TombstonesSidecar { seal: None, bitmap };
        ws.put_tombstones(sf_id, None, &sidecar).await.expect("put");
        cache.reconcile(view(1, &[(sf_id, 1)]));

        let cached = cache.bitmap_for(sf_id, Instant::now()).expect("lookup");
        let collected: Vec<u32> = cached.iter().collect();
        assert_eq!(collected, vec![1u32, 3, 5]);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn matching_seq_serves_cached_view_without_refresh() {
        let (_dir, ws, cache) = fixture();
        let sf_id = Uuid::from_u128(0xDEAD);
        let mut bitmap = RoaringBitmap::new();
        bitmap.insert(1);
        ws.put_tombstones(sf_id, None, &TombstonesSidecar { seal: None, bitmap })
            .await
            .expect("put");
        cache.reconcile(view(1, &[(sf_id, 1)]));
        let now = Instant::now();
        let first = cache.bitmap_for(sf_id, now).expect("warm");
        assert_eq!(first.iter().collect::<Vec<_>>(), vec![1u32]);

        // Overwrite the sidecar on storage without bumping the seq:
        // the cache must keep serving the seq-fresh view.
        let (_, etag) = ws
            .get_tombstones(sf_id)
            .await
            .expect("read")
            .expect("present");
        let mut bumped = RoaringBitmap::new();
        bumped.insert(1);
        bumped.insert(2);
        ws.put_tombstones(
            sf_id,
            Some(&etag),
            &TombstonesSidecar {
                seal: None,
                bitmap: bumped,
            },
        )
        .await
        .expect("overwrite");

        let cached = cache.bitmap_for(sf_id, now).expect("cached read");
        assert_eq!(
            cached.iter().collect::<Vec<_>>(),
            vec![1u32],
            "cache must hold the seq-fresh view"
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn seq_bump_forces_next_lookup_to_refresh() {
        let (_dir, ws, cache) = fixture();
        let sf_id = Uuid::from_u128(0xBEEF);
        let mut bitmap = RoaringBitmap::new();
        bitmap.insert(7);
        ws.put_tombstones(sf_id, None, &TombstonesSidecar { seal: None, bitmap })
            .await
            .expect("put");
        cache.reconcile(view(1, &[(sf_id, 1)]));
        let now = Instant::now();
        let first = cache.bitmap_for(sf_id, now).expect("warm");
        assert_eq!(first.iter().collect::<Vec<_>>(), vec![7u32]);

        // A new delete lands: sidecar grows and the stamp bumps the
        // seq. Reconciling the newer view must force a refetch even
        // though zero wall-clock time has passed.
        let (_, etag) = ws
            .get_tombstones(sf_id)
            .await
            .expect("read")
            .expect("present");
        let mut grown = RoaringBitmap::new();
        grown.insert(7);
        grown.insert(9);
        ws.put_tombstones(
            sf_id,
            Some(&etag),
            &TombstonesSidecar {
                seal: None,
                bitmap: grown,
            },
        )
        .await
        .expect("grow");
        cache.reconcile(view(2, &[(sf_id, 2)]));

        let cached = cache.bitmap_for(sf_id, now).expect("re-read");
        assert_eq!(cached.iter().collect::<Vec<_>>(), vec![7u32, 9]);
    }

    #[test]
    fn reconcile_is_forward_only() {
        let (_dir, _ws, cache) = fixture();
        let sf_id = Uuid::from_u128(0x77);
        cache.reconcile(view(5, &[(sf_id, 5)]));
        assert_eq!(cache.view_manifest_id(), 5);

        // A stale view (racing refresh) must not regress the authority.
        cache.reconcile(view(3, &[]));
        assert_eq!(cache.view_manifest_id(), 5);

        cache.reconcile(view(6, &[(sf_id, 6)]));
        assert_eq!(cache.view_manifest_id(), 6);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn prefetch_populates_mapped_ids_in_one_batch() {
        let (_dir, ws, cache) = fixture();
        // One superfile with a sidecar (mapped); the rest unmapped.
        let present = Uuid::from_u128(0x01);
        let mut bitmap = RoaringBitmap::new();
        bitmap.insert(9);
        ws.put_tombstones(present, None, &TombstonesSidecar { seal: None, bitmap })
            .await
            .expect("put");
        cache.reconcile(view(1, &[(present, 1)]));
        let ids: Vec<Uuid> = once(present)
            .chain((2..32u128).map(Uuid::from_u128))
            .collect();

        let now = Instant::now();
        cache.prefetch(&ids, now).await;

        // Only the mapped id materializes an entry; the rest are
        // authoritatively empty with zero GETs.
        assert_eq!(cache.len(), 1);
        assert_eq!(
            cache
                .bitmap_for(present, now)
                .expect("present")
                .iter()
                .collect::<Vec<_>>(),
            vec![9u32]
        );
        assert!(cache.bitmap_for(ids[1], now).expect("absent").is_empty());
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn seal_for_returns_cached_seal() {
        let (_dir, ws, cache) = fixture();
        let sf_id = Uuid::from_u128(0xFFFF);
        let mut bitmap = RoaringBitmap::new();
        bitmap.insert(42);
        ws.put_tombstones(sf_id, None, &TombstonesSidecar { seal: None, bitmap })
            .await
            .expect("put");
        cache.reconcile(view(1, &[(sf_id, 1)]));

        let now = Instant::now();
        let seal = cache.seal_for(sf_id, now).expect("lookup");
        assert!(seal.is_none(), "initially unsealed");

        // Within the seal TTL, subsequent calls are GET-free.
        let seal_2 = cache.seal_for(sf_id, now).expect("cached");
        assert!(seal_2.is_none());
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn seal_lookup_past_ttl_observes_new_seal_without_seq_bump() {
        let dir = TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let ws = WalStore::new(Arc::clone(&storage));
        // Zero seal TTL: every seal_for consults storage, modeling
        // "the TTL window has closed".
        let cache = SidecarCache::new(
            ws.clone(),
            Duration::ZERO,
            Arc::new(TombstoneSeqView::default()),
            PREFETCH_LIMIT,
        );
        let sf_id = Uuid::from_u128(0x5EA1);
        let mut bitmap = RoaringBitmap::new();
        bitmap.insert(3);
        ws.put_tombstones(
            sf_id,
            None,
            &TombstonesSidecar {
                seal: None,
                bitmap: bitmap.clone(),
            },
        )
        .await
        .expect("put");
        cache.reconcile(view(1, &[(sf_id, 1)]));

        let now = Instant::now();
        assert!(cache.seal_for(sf_id, now).expect("unsealed").is_none());
        // Bitmap reads stay seq-fresh — no GET — even at zero TTL.
        assert_eq!(
            cache
                .bitmap_for(sf_id, now)
                .expect("bitmap")
                .iter()
                .collect::<Vec<_>>(),
            vec![3u32]
        );

        // A compactor seals the sidecar without a seq bump; the next
        // seal read (past the TTL) must observe it.
        let (sidecar, etag) = ws
            .get_tombstones(sf_id)
            .await
            .expect("read")
            .expect("present");
        let sealed = TombstonesSidecar {
            seal: Some(SealRecord {
                compaction_id: Uuid::from_u128(0xC0),
                sealed_at: Utc::now(),
            }),
            bitmap: sidecar.bitmap,
        };
        ws.put_tombstones(sf_id, Some(&etag), &sealed)
            .await
            .expect("seal");

        let seal = cache.seal_for(sf_id, now).expect("sealed");
        assert!(seal.is_some(), "seal observed once the TTL window closed");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn sidecar_for_returns_both_bitmap_and_seal() {
        let (_dir, ws, cache) = fixture();
        let sf_id = Uuid::from_u128(0xABCD);
        let mut bitmap = RoaringBitmap::new();
        bitmap.insert(1);
        bitmap.insert(2);
        ws.put_tombstones(sf_id, None, &TombstonesSidecar { seal: None, bitmap })
            .await
            .expect("put");
        cache.reconcile(view(1, &[(sf_id, 1)]));

        let now = Instant::now();
        let (cached_bitmap, seal) = cache.sidecar_for(sf_id, now).expect("lookup");
        let collected: Vec<u32> = cached_bitmap.iter().collect();
        assert_eq!(collected, vec![1u32, 2]);
        assert!(seal.is_none());
    }

    #[test]
    fn cache_is_empty_on_construction() {
        let (_dir, _ws, cache) = fixture();
        assert!(cache.is_empty());
        assert_eq!(cache.len(), 0);
    }

    /// `clear` drops every cached entry, returning the cache to its
    /// empty state after a lookup has populated it.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn clear_empties_the_cache() {
        let (_dir, ws, cache) = fixture();
        let sf_id = Uuid::from_u128(0x1234);
        let mut bitmap = RoaringBitmap::new();
        bitmap.insert(1);
        ws.put_tombstones(sf_id, None, &TombstonesSidecar { seal: None, bitmap })
            .await
            .expect("put");
        cache.reconcile(view(1, &[(sf_id, 1)]));
        let _ = cache.bitmap_for(sf_id, Instant::now()).expect("lookup");
        assert_eq!(cache.len(), 1);
        cache.clear();
        assert!(cache.is_empty(), "clear drops all entries");
        assert_eq!(cache.len(), 0);
    }
}
