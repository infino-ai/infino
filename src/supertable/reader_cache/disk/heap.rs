// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! The decoded file metadata the reader cache keeps between queries, held to one process budget.
//!
//! A cached file's reader keeps its decoded footer and page index after a query ends, and the disk
//! budget does not count that memory. So:
//! - each counted cache entry holds a [`HeapReservation`], which gives its bytes back when it drops;
//! - past the budget, and only while the rest of the process leaves the metadata less room than the
//!   budget, the files no query holds leave the cache, oldest first, until they fit what queries
//!   leave of the budget (never under a quarter of it). A file read lazily keeps its downloaded
//!   blocks on disk, and a file mapped from local disk keeps its copy there, still charged, for
//!   the next read to open with no read of storage. When held files fill the budget, tables'
//!   cached SQL sessions go too;
//! - doc-id maps a query can do without take at most half of it; when a new one would not fit, the
//!   files keeping the least recently used ones that no query holds leave the cache to make room;
//! - kept doc-id map pages have a total of their own, within what kept maps leave of the budget:
//!   a page is refused when memory is short or that total is full, never for file metadata;
//! - decoded statistics groups are not counted in it: a section keeps a group it decodes while
//!   the groups kept across the process stay within half of the budget and the process's memory
//!   is under the line short of memory starts at, and none past either. Past them, copies of the
//!   runs read out of them are kept instead, within a quarter of the budget.

#[cfg(test)]
use std::sync::atomic::AtomicBool;
use std::{
    any::Any,
    cmp::Reverse,
    pin::pin,
    ptr,
    sync::{
        Arc, Mutex, MutexGuard, OnceLock, PoisonError, TryLockError, Weak,
        atomic::{AtomicU64, Ordering},
        mpsc::{Receiver, SyncSender, sync_channel},
    },
    thread,
    time::{Duration, Instant},
};

use tokio::sync::Notify;
use tracing::debug;

use crate::{
    memory::{hand_back_freed, process_limit, recent_anon_rss_bytes, recent_anon_rss_reading},
    runtime_metrics::rss::total_memory_bytes,
    superfile::SuperfileReader,
    supertable::{
        manifest::SuperfileUri,
        reader_cache::disk::{CachedEntry, DiskCacheStore},
    },
};

/// Share of the process memory limit (else of the machine's memory) the cache may keep as decoded
/// metadata. The rest is for the queries themselves.
const HEAP_BUDGET_PERCENT: u64 = 25;

/// Decoded statistics groups kept take at most 1/[`GROUP_CAP_DIVISOR`] of the budget
/// ([`HeapBudget::keep_group`]). A group holds one type's statistics for every column of that type
/// in a part, so on a table of thousands of columns kept groups are most of what a query reads,
/// and with no cap of their own they would fill all the memory under the group line and leave a
/// query only the budget's share.
const GROUP_CAP_DIVISOR: u64 = 2;

/// Statistics runs kept past the group line take at most 1/[`RUN_CAP_DIVISOR`] of the budget
/// ([`HeapBudget::keep_run`]).
const RUN_CAP_DIVISOR: u64 = 4;

/// A run is kept only when it is at most 1/[`RUN_MAX_DIVISOR`] of the runs' cap, so a few large
/// runs cannot take it all.
const RUN_MAX_DIVISOR: u64 = 10;

/// When held files fill the budget, the unheld files kept are a quarter of it: the files small
/// statements just used stay, rather than leave and reopen at every statement end.
const UNHELD_FLOOR_DIVISOR: u64 = 4;

/// Share of the budget doc-id maps a query can do without may take. Half, so maps can't starve SQL
/// scans of their file metadata and SQL metadata can't starve ranked search of its maps.
const MAP_SHARE_PERCENT: u64 = 50;

/// Of the budget's part that file metadata always keeps (what the maps' share leaves), the fraction
/// one statement's planning may fill with the files it opens and holds. Half, so the files its scan
/// then opens as it reaches them, and the unheld ones a pass keeps, have the other half.
const PLANNING_SHARE_DIVISOR: u64 = 2;

/// During a statement, a pass walks again only once this share of the budget more is counted, so a
/// scan opening thousands of files walks the caches once per share, not once per file.
const MID_STATEMENT_STEP_DIVISOR: u64 = 16;

/// How long after a walk for idle maps that found too little to free a refused keep of at least the
/// same size skips the walk: a query over many large files asks once per file, and the maps queries
/// hold don't free up that fast. A smaller keep walks, since idle maps may cover it.
/// Longer under test, so a test's two asks in a row always fall inside it.
const FUTILE_MAP_WALK_BACKOFF: Duration =
    Duration::from_millis(if cfg!(test) { 1_000 } else { 100 });

/// The part of `budget` doc-id maps a query can do without may take.
fn map_share(budget: u64) -> u64 {
    (u128::from(budget) * u128::from(MAP_SHARE_PERCENT) / 100) as u64
}

/// Batches of released readers waiting to be freed: past this many, the caller frees its own, so
/// a burst of statements cannot pile up memory that is gone from the cache but not yet freed.
const FREE_QUEUE_BATCHES: usize = 2;

/// How long after it frees a batch the freeing thread calls `give_back` (see [`FreeQueue`]).
/// Batches freed in that time share the call.
const GIVE_BACK_AFTER: Duration = Duration::from_millis(100);

/// The least time between two calls of `give_back`: each takes pages that running queries would use
/// again, and on glibc holds up their allocations.
const GIVE_BACK_EVERY: Duration = Duration::from_secs(1);

/// The freeing thread's name, as a stack dump shows it.
const FREE_THREAD_NAME: &str = "infino-cache-free";

/// Batches of released readers, freed on one long-lived thread rather than the caller's: dropping
/// thousands of decoded footers and page indexes takes seconds, and no query should wait on
/// another's. The cache has already let them go and given back their count.
struct FreeQueue {
    /// The thread's end of the queue, started on first use; `None` if the thread could not start.
    sender: OnceLock<Option<SyncSender<Box<dyn Any + Send>>>>,
    /// Called after batches are freed. The process's own queue gives the memory back to the OS,
    /// only while the process is short of it ([`give_back_if_short`]).
    give_back: fn(),
}

impl FreeQueue {
    const fn new(give_back: fn()) -> Self {
        Self {
            sender: OnceLock::new(),
            give_back,
        }
    }

    /// Free `released` on the queue's thread. When the thread cannot start, or
    /// [`FREE_QUEUE_BATCHES`] batches are already waiting, they are freed here and the caller waits
    /// for it. Whatever is queued at exit is left to the process's end.
    fn free<T: Any + Send>(&self, released: Vec<T>) {
        if released.is_empty() {
            return;
        }
        let sender = self.sender.get_or_init(|| {
            let (sender, batches) = sync_channel(FREE_QUEUE_BATCHES);
            let give_back = self.give_back;
            thread::Builder::new()
                .name(FREE_THREAD_NAME.into())
                .spawn(move || free_batches(&batches, GIVE_BACK_AFTER, give_back))
                .ok()
                .map(|_| sender)
        });
        if let Some(sender) = sender {
            // Full or gone: the batch comes back and is freed below.
            let _ = sender.try_send(Box::new(released));
        }
    }
}

/// The process's freeing thread.
static FREE: FreeQueue = FreeQueue::new(|| {
    give_back_if_short(&PROCESS, || {
        hand_back_freed();
    })
});

/// Free each batch as it comes, and call `give_back` `after` that, once for all the batches freed
/// by then, and no sooner than [`GIVE_BACK_EVERY`] after the last call. Runs for as
/// long as the queue has a sender, which for the process's own is until it exits.
fn free_batches(batches: &Receiver<Box<dyn Any + Send>>, after: Duration, give_back: impl Fn()) {
    let mut next = Instant::now();
    while let Ok(batch) = batches.recv() {
        drop(batch);
        let due = next.max(Instant::now() + after);
        // Past `due` no batch is taken, even one already waiting, or a steady stream of them would
        // put the call off for good.
        while let Some(left) = due.checked_duration_since(Instant::now())
            && let Ok(batch) = batches.recv_timeout(left)
        {
            drop(batch);
        }
        give_back();
        next = Instant::now() + GIVE_BACK_EVERY;
    }
}

/// Call `give_back` if the process is short of memory.
fn give_back_if_short(budget: &HeapBudget, give_back: impl FnOnce()) {
    if budget.short_of_memory() {
        give_back();
    }
}

test_visible! {
    /// Free `released` on the process's freeing thread (see [`FreeQueue::free`]).
    fn free_elsewhere<T: Any + Send>(released: Vec<T>) {
        FREE.free(released);
    }
}

/// The process's budget. Each test builds its own, so tests never share a total.
static PROCESS: HeapBudget = HeapBudget::new();

/// [`HEAP_BUDGET_PERCENT`] of the process memory limit, else of the machine's memory. `None` when
/// neither is known: then nothing is dropped.
fn heap_budget_bytes() -> Option<u64> {
    memory_limit().map(|bytes| bytes / 100 * HEAP_BUDGET_PERCENT)
}

/// The process memory limit, else the machine's memory.
fn memory_limit() -> Option<u64> {
    static HOST: OnceLock<Option<u64>> = OnceLock::new();
    process_limit().or_else(|| *HOST.get_or_init(total_memory_bytes))
}

/// Whether `anon` resident bytes leave cached metadata less room than its `budget`: above `limit`
/// minus the budget. A reading that cannot be taken counts as no, as for the SQL memory limit.
fn leaves_too_little_room(anon: Option<u64>, limit: u64, budget: u64) -> bool {
    anon.is_some_and(|anon| anon > limit.saturating_sub(budget))
}

/// The bytes of unheld files to keep when running statements hold `held` bytes of `share`: what is
/// left of it, but never less than 1/[`UNHELD_FLOOR_DIVISOR`] of it.
fn unheld_target(share: u64, held: u64) -> u64 {
    (share / UNHELD_FLOOR_DIVISOR).max(share.saturating_sub(held))
}

/// Unheld files a pass may let go, longest idle first: (idle time, cache, file, bytes).
type Oldest = Vec<(Reverse<u64>, usize, SuperfileUri, u64)>;

/// Which unheld files a pass may let go.
#[derive(Clone, Copy)]
enum Releasable {
    /// Files read lazily: with memory to spare, a mapped copy keeps its reader.
    Lazy,
    /// Files read lazily and copies mapped from local disk: short of memory.
    LazyOrMapped,
}

impl Releasable {
    fn allows(self, cache: &DiskCacheStore, uri: &SuperfileUri, entry: &CachedEntry) -> bool {
        match self {
            Self::Lazy => cache.reclaimable_lazy_entry(uri, entry),
            Self::LazyOrMapped => cache.reclaimable_entry(uri, entry),
        }
    }

    fn release(self, cache: &DiskCacheStore, uri: &SuperfileUri) -> Option<Arc<SuperfileReader>> {
        match self {
            Self::Lazy => cache.release_lazy_entry(uri),
            Self::LazyOrMapped => cache.release_entry(uri),
        }
    }
}

/// The unheld files in `caches` that `releasable` allows and for which `bytes_of` counts
/// something, longest idle first. Each cache stamps accesses on its own clock, started when it
/// was, so files are ranked by how long each has been idle, not by their stamps.
fn oldest_unheld(
    caches: &[Arc<DiskCacheStore>],
    releasable: Releasable,
    bytes_of: impl Fn(&CachedEntry) -> u64,
) -> Oldest {
    let mut oldest = Vec::new();
    for (at, cache) in caches.iter().enumerate() {
        let now_us = cache.now_us();
        for entry in cache.cached.iter() {
            let bytes = bytes_of(entry.value());
            if bytes > 0 && releasable.allows(cache, entry.key(), entry.value()) {
                let last = entry.value().last_access_us.load(Ordering::Acquire);
                oldest.push((
                    Reverse(now_us.saturating_sub(last)),
                    at,
                    *entry.key(),
                    bytes,
                ));
            }
        }
    }
    oldest.sort_unstable();
    oldest
}

/// Let go of `oldest` in order while `more(freed)` holds: the readers let go, for the caller to
/// free, and the bytes they counted.
fn release_oldest(
    caches: &[Arc<DiskCacheStore>],
    oldest: Oldest,
    releasable: Releasable,
    mut more: impl FnMut(u64) -> bool,
) -> (Vec<Arc<SuperfileReader>>, u64) {
    let mut freed = 0;
    let mut released = Vec::new();
    for (_, at, uri, bytes) in oldest {
        if !more(freed) {
            break;
        }
        if let Some(reader) = releasable.release(&caches[at], &uri) {
            released.push(reader);
            freed += bytes;
        }
    }
    (released, freed)
}

/// What one walk over the caches found: the unheld files counted against a budget, oldest first,
/// and the bytes held and unheld.
struct Scan {
    oldest: Oldest,
    unheld: u64,
    held: u64,
}

/// What keeps files between statements and can let them go: a table's cached SQL session.
pub(crate) trait CachedSessions: Send + Sync {
    /// Drop the cached sessions, outside any lock, so the files they prepared can leave.
    fn drop_cached_sessions(&self);
}

/// Decoded bytes counted in a budget until this drops. Kept next to what it pays for, so the bytes
/// come back however that ends.
#[derive(Debug)]
#[must_use = "the bytes go back as soon as the reservation drops"]
pub(crate) struct HeapReservation {
    budget: &'static HeapBudget,
    bytes: AtomicU64,
    /// The maps or pages total this reservation also counts in: a doc-id map's or a page's.
    total: Option<&'static AtomicU64>,
}

impl HeapReservation {
    /// The bytes counted now.
    fn bytes(&self) -> u64 {
        self.bytes.load(Ordering::Acquire)
    }

    /// Whether these bytes count against `budget`.
    fn counts_against(&self, budget: &HeapBudget) -> bool {
        ptr::eq(self.budget, budget)
    }

    /// Count `more` bytes in this reservation, kept until it drops. A doc-id map's or a page's is
    /// never grown.
    pub(crate) fn add(&self, more: u64) {
        debug_assert!(
            self.total.is_none(),
            "a map's or page's reservation is sized once"
        );
        self.budget.charged.fetch_add(more, Ordering::AcqRel);
        self.bytes.fetch_add(more, Ordering::AcqRel);
    }
}

impl Drop for HeapReservation {
    fn drop(&mut self) {
        // Saturating: each reservation gives back once, but a miscount must not wrap.
        let _ = self
            .budget
            .charged
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |charged| {
                Some(charged.saturating_sub(self.bytes.load(Ordering::Acquire)))
            });
        if let Some(total) = self.total {
            let _ = total.fetch_update(Ordering::AcqRel, Ordering::Acquire, |total| {
                Some(total.saturating_sub(self.bytes.load(Ordering::Acquire)))
            });
        }
    }
}

/// Room a streamed prune's run holds statistics groups in ([`HeapBudget::read_room`]), given back
/// when it drops.
pub(crate) struct ReadRoom {
    budget: &'static HeapBudget,
    bytes: u64,
}

impl Drop for ReadRoom {
    fn drop(&mut self) {
        let mut held = self
            .budget
            .read_rooms
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        *held = held.saturating_sub(self.bytes);
        drop(held);
        self.budget.read_room_freed.notify_waiters();
    }
}

/// A total of reserved bytes, and the caches whose files may leave to keep it under budget.
#[derive(Debug)]
pub(crate) struct HeapBudget {
    /// Bytes all live reservations hold.
    charged: AtomicU64,
    /// The part of `charged` that is full-text doc-id maps. Counted apart because SQL metadata may
    /// sit above the budget while memory is to spare, so the shared total can't bound map keeps.
    maps: AtomicU64,
    /// The part of `charged` that is kept doc-id map pages, counted apart for the same reason.
    pages: AtomicU64,
    /// The caches whose files this budget may drop; dead ones are pruned when the list is touched.
    caches: Mutex<Vec<Weak<DiskCacheStore>>>,
    /// The tables whose cached sessions hold files between statements; pruned like `caches`.
    sessions: Mutex<Vec<Weak<dyn CachedSessions>>>,
    /// Held by the running pass: one at a time, so two statements ending together do not both drop
    /// files for the same excess.
    pass: Mutex<()>,
    /// The file-metadata count at which the next pass during a statement may walk; reset at each
    /// statement end.
    next_walk: AtomicU64,
    /// When a walk for idle maps last found too little to free, and how much it needed; see
    /// [`FUTILE_MAP_WALK_BACKOFF`].
    futile_map_walk: Mutex<Option<(Instant, u64)>>,
    /// The statistics group and run bytes kept since the last memory reading, which it does not
    /// show (see [`Self::keep_group`]).
    kept_since_reading: Mutex<KeptSinceReading>,
    /// The statistics groups' bytes kept ([`Self::keep_group`]).
    groups: AtomicU64,
    /// The statistics runs' bytes kept past the group line ([`Self::keep_run`]).
    runs: AtomicU64,
    /// Bytes of statistics groups the streamed prunes' runs hold now ([`ReadRoom`]).
    read_rooms: Mutex<u64>,
    /// Woken when a run's room is given back.
    read_room_freed: Notify,
    /// A test's own budget, in place of the process's.
    #[cfg(test)]
    fixed: Option<Option<u64>>,
    /// A test's own answer to whether the process is short of memory.
    #[cfg(test)]
    short: AtomicBool,
    /// A test's own answer to whether the process is past the group line.
    #[cfg(test)]
    past_line: AtomicBool,
    /// A test's own answer to whether the process is past the group line plus the runs' cap, so
    /// no run is kept either.
    #[cfg(test)]
    past_run_line: AtomicBool,
    /// A test's own memory limit, anonymous resident bytes and when they were read, in place of
    /// the process's, through the production line math ([`Self::set_memory_reading`]).
    #[cfg(test)]
    memory_reading: Mutex<Option<(u64, Instant, u64)>>,
    /// A test's decoded statistics group bytes alive now, kept or not, and their peak.
    #[cfg(test)]
    decoded: Mutex<(u64, u64)>,
}

/// A statistics run's bytes counted in its budget's runs total until this drops (see
/// [`HeapBudget::keep_run`]).
#[derive(Debug)]
pub(crate) struct RunCharge {
    budget: &'static HeapBudget,
    bytes: u64,
}

impl Drop for RunCharge {
    fn drop(&mut self) {
        // Saturating: each charge gives back once, but a miscount must not wrap.
        let _ = self
            .budget
            .runs
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |runs| {
                Some(runs.saturating_sub(self.bytes))
            });
    }
}

/// A kept statistics group's bytes counted in its budget's groups total until this drops (see
/// [`HeapBudget::keep_group`]).
#[derive(Debug)]
pub(crate) struct GroupCharge {
    budget: &'static HeapBudget,
    bytes: u64,
}

impl Drop for GroupCharge {
    fn drop(&mut self) {
        // Saturating: each charge gives back once, but a miscount must not wrap.
        let _ = self
            .budget
            .groups
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |groups| {
                Some(groups.saturating_sub(self.bytes))
            });
    }
}

/// Statistics group bytes kept since a memory reading (see [`HeapBudget::keep_group`]).
#[derive(Debug)]
struct KeptSinceReading {
    /// When the reading they are counted from was taken.
    reading: Option<Instant>,
    /// The bytes kept since.
    bytes: u64,
}

impl HeapBudget {
    const fn new() -> Self {
        Self {
            charged: AtomicU64::new(0),
            maps: AtomicU64::new(0),
            pages: AtomicU64::new(0),
            caches: Mutex::new(Vec::new()),
            sessions: Mutex::new(Vec::new()),
            pass: Mutex::new(()),
            next_walk: AtomicU64::new(0),
            futile_map_walk: Mutex::new(None),
            kept_since_reading: Mutex::new(KeptSinceReading {
                reading: None,
                bytes: 0,
            }),
            groups: AtomicU64::new(0),
            runs: AtomicU64::new(0),
            read_rooms: Mutex::new(0),
            read_room_freed: Notify::const_new(),
            #[cfg(test)]
            fixed: None,
            #[cfg(test)]
            short: AtomicBool::new(true),
            #[cfg(test)]
            past_line: AtomicBool::new(false),
            #[cfg(test)]
            past_run_line: AtomicBool::new(false),
            #[cfg(test)]
            memory_reading: Mutex::new(None),
            #[cfg(test)]
            decoded: Mutex::new((0, 0)),
        }
    }

    /// The process's budget.
    pub(crate) fn process() -> &'static Self {
        &PROCESS
    }

    /// A budget of its own for one test, `None` for no budget.
    #[cfg(test)]
    pub(crate) fn with_budget(budget: Option<u64>) -> &'static Self {
        Box::leak(Box::new(Self {
            fixed: Some(budget),
            ..Self::new()
        }))
    }

    fn budget(&self) -> Option<u64> {
        #[cfg(test)]
        if let Some(budget) = self.fixed {
            return budget;
        }
        heap_budget_bytes()
    }

    /// Make this test budget see the process as short of memory, or not.
    #[cfg(test)]
    pub(crate) fn set_short_of_memory(&self, short: bool) {
        self.short.store(short, Ordering::Release);
    }

    /// Make this test budget see the process as past the group line, or not: it is not until set.
    #[cfg(test)]
    pub(crate) fn set_past_group_line(&self, past: bool) {
        self.past_line.store(past, Ordering::Release);
    }

    /// Make this test budget see the process as past the group line and the runs' cap above it,
    /// so neither a group nor a run is kept, or not: it is not until set.
    #[cfg(test)]
    pub(crate) fn set_past_run_line(&self, past: bool) {
        self.past_line.store(past, Ordering::Release);
        self.past_run_line.store(past, Ordering::Release);
    }

    /// Make this test budget read its memory as a `limit` and `anon` resident bytes, through the
    /// production line math, as one reading that stays until the next call: what is kept after
    /// it counts on top, as between two of the process's readings.
    #[cfg(test)]
    pub(crate) fn set_memory_reading(&self, limit: u64, anon: u64) {
        *self
            .memory_reading
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = Some((limit, Instant::now(), anon));
    }

    /// Count `bytes` of a statistics group just decoded, until [`Self::uncount_decoded`].
    #[cfg(test)]
    pub(crate) fn count_decoded(&self, bytes: u64) {
        let mut decoded = self.decoded.lock().unwrap_or_else(PoisonError::into_inner);
        decoded.0 += bytes;
        decoded.1 = decoded.1.max(decoded.0);
    }

    /// Stop counting `bytes` of a decoded statistics group that dropped.
    #[cfg(test)]
    pub(crate) fn uncount_decoded(&self, bytes: u64) {
        let mut decoded = self.decoded.lock().unwrap_or_else(PoisonError::into_inner);
        decoded.0 = decoded.0.saturating_sub(bytes);
    }

    /// The most decoded statistics group bytes alive at once since the last reset.
    #[cfg(test)]
    pub(crate) fn peak_decoded_bytes(&self) -> u64 {
        self.decoded
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .1
    }

    /// Start the peak again from the bytes alive now.
    #[cfg(test)]
    pub(crate) fn reset_peak_decoded_bytes(&self) {
        let mut decoded = self.decoded.lock().unwrap_or_else(PoisonError::into_inner);
        decoded.1 = decoded.0;
    }

    /// Whether the process is past the group line: the groups kept fill their cap
    /// ([`Self::keep_group`]), or its anonymous resident memory, with the statistics groups kept
    /// since it was read, is above the line [`Self::short_of_memory`] draws, the limit less the
    /// budget. Never with no budget, limit or reading.
    pub(crate) fn past_group_line(&self) -> bool {
        self.group_cap()
            .is_some_and(|cap| self.groups.load(Ordering::Acquire) >= cap)
            || !self.under_group_line(0)
    }

    /// Count `bytes` of a statistics group just decoded as kept, until the returned charge drops:
    /// `None`, and the group is not kept, when
    ///  - the groups kept would pass their cap, 1/[`GROUP_CAP_DIVISOR`] of the budget;
    ///  - or the process is past the group line ([`Self::past_group_line`]). A kept group counts
    ///    on top of the memory reading until a new one is taken, which shows it: so between two
    ///    readings, keeps stop at the line rather than running on unseen.
    pub(crate) fn keep_group(&'static self, bytes: u64) -> Option<GroupCharge> {
        match self.group_cap() {
            Some(cap) => {
                self.groups
                    .fetch_update(Ordering::AcqRel, Ordering::Acquire, |groups| {
                        groups.checked_add(bytes).filter(|&total| total <= cap)
                    })
                    .ok()?;
            }
            None => {
                self.groups.fetch_add(bytes, Ordering::AcqRel);
            }
        }
        // Counted first, so two keeps cannot both pass the cap; given back if the line refuses.
        let charge = GroupCharge {
            budget: self,
            bytes,
        };
        self.under_group_line(bytes).then_some(charge)
    }

    /// What kept statistics groups may hold: 1/[`GROUP_CAP_DIVISOR`] of the budget. `None` with no
    /// budget, and for a test budget with no memory reading of its own, which keeps groups only
    /// as the test sets the group line.
    fn group_cap(&self) -> Option<u64> {
        #[cfg(test)]
        if self.fixed.is_some()
            && self
                .memory_reading
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .is_none()
        {
            return None;
        }
        Some(self.budget()? / GROUP_CAP_DIVISOR)
    }

    /// The statistics groups' bytes kept now.
    #[cfg(test)]
    pub(crate) fn group_bytes(&self) -> u64 {
        self.groups.load(Ordering::Acquire)
    }

    /// Count `bytes` of a statistics run copied out of a group not kept, past the group line,
    /// until the returned charge drops: `None`, and the run is not kept, unless
    ///  - it is at most 1/[`RUN_MAX_DIVISOR`] of the runs' cap, 1/[`RUN_CAP_DIVISOR`] of the
    ///    budget;
    ///  - the runs kept stay within the cap with it;
    ///  - the process, with what was kept since the memory reading, stays within the group line
    ///    plus the cap: if other memory grows, runs stop being kept.
    ///
    /// So kept runs never take the process past the line by more than the cap.
    pub(crate) fn keep_run(&'static self, bytes: u64) -> Option<RunCharge> {
        let cap = self.budget()? / RUN_CAP_DIVISOR;
        if bytes > cap / RUN_MAX_DIVISOR
            || self.runs.load(Ordering::Acquire).saturating_add(bytes) > cap
            || !self.under_line_by(bytes, cap, true)
        {
            return None;
        }
        self.runs
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |runs| {
                runs.checked_add(bytes).filter(|&total| total <= cap)
            })
            .ok()?;
        Some(RunCharge {
            budget: self,
            bytes,
        })
    }

    /// Whether [`Self::keep_run`] would keep `bytes` now. Counts nothing.
    pub(crate) fn may_keep_run(&self, bytes: u64) -> bool {
        let Some(cap) = self.budget().map(|budget| budget / RUN_CAP_DIVISOR) else {
            return false;
        };
        bytes <= cap / RUN_MAX_DIVISOR
            && self.runs.load(Ordering::Acquire).saturating_add(bytes) <= cap
            && self.under_line_by(bytes, cap, false)
    }

    /// The statistics runs' bytes kept now.
    pub(crate) fn run_bytes(&self) -> u64 {
        self.runs.load(Ordering::Acquire)
    }

    /// Whether the process stays at or under the group line with `bytes` more, counting what was
    /// kept since the memory reading; if so, they are counted as kept.
    fn under_group_line(&self, bytes: u64) -> bool {
        self.under_line_by(bytes, 0, true)
    }

    /// Whether the process stays at or under the group line plus `over` with `bytes` more,
    /// counting what was kept since the memory reading; if so and `count`, they are counted as
    /// kept. Always, with no budget, limit or reading.
    fn under_line_by(&self, bytes: u64, over: u64, count: bool) -> bool {
        // A test budget with no reading of its own: past either line only as the test set.
        #[cfg(test)]
        if self.fixed.is_some()
            && self
                .memory_reading
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .is_none()
        {
            let past = if over > 0 {
                &self.past_run_line
            } else {
                &self.past_line
            };
            return !past.load(Ordering::Acquire);
        }
        let Some(budget) = self.budget() else {
            return true;
        };
        let Some((limit, reading, anon)) = self.line_reading() else {
            return true;
        };
        let line = limit.saturating_sub(budget).saturating_add(over);
        let mut kept = self
            .kept_since_reading
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        // Only a later reading shows what was kept: one taken before the
        // stored one shows less.
        if kept.reading.is_none_or(|at| reading > at) {
            *kept = KeptSinceReading {
                reading: Some(reading),
                bytes: 0,
            };
        }
        if anon.saturating_add(kept.bytes).saturating_add(bytes) > line {
            return false;
        }
        if count {
            kept.bytes += bytes;
        }
        true
    }

    /// What the streamed prunes' runs may hold of statistics groups at once across the process:
    /// the memory above the group line, the budget, never none. `None` when no limit or reading
    /// is known.
    fn read_share(&self) -> Option<u64> {
        #[cfg(test)]
        if self.fixed.is_some()
            && self
                .memory_reading
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .is_none()
        {
            return None;
        }
        self.line_reading()?;
        Some(self.budget()?.max(1))
    }

    /// Wait for room to hold `bytes` of statistics groups for a streamed prune's run, until the
    /// returned room drops: runs across the process hold no more than [`Self::read_share`] at
    /// once, so many cores' runs cannot carry the process past the group line together. A run
    /// larger than the share takes all of it. No limit known, no wait. A caller must not wait for
    /// room while it holds some, or it waits on itself: nothing a run awaits takes room.
    pub(crate) async fn read_room(&'static self, bytes: u64) -> ReadRoom {
        loop {
            let freed = self.read_room_freed.notified();
            let mut freed = pin!(freed);
            freed.as_mut().enable();
            {
                let Some(share) = self.read_share() else {
                    return ReadRoom {
                        budget: self,
                        bytes: 0,
                    };
                };
                let bytes = bytes.min(share);
                let mut held = self
                    .read_rooms
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner);
                if *held == 0 || *held + bytes <= share {
                    *held += bytes;
                    return ReadRoom {
                        budget: self,
                        bytes,
                    };
                }
            }
            freed.await;
        }
    }

    /// The memory limit, and the process's anonymous resident bytes with when they were read.
    fn line_reading(&self) -> Option<(u64, Instant, u64)> {
        #[cfg(test)]
        if let Some(reading) = *self
            .memory_reading
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
        {
            return Some(reading);
        }
        let (reading, anon) = recent_anon_rss_reading()?;
        Some((memory_limit()?, reading, anon))
    }

    /// Whether the process is short of memory for cached metadata: anonymous resident memory
    /// ([`recent_anon_rss_bytes`]) above the limit minus the budget. With room to spare, what is
    /// decoded stays.
    pub(crate) fn short_of_memory(&self) -> bool {
        #[cfg(test)]
        if self.fixed.is_some() {
            return self.short.load(Ordering::Acquire);
        }
        memory_limit()
            .zip(self.budget())
            .is_some_and(|(limit, budget)| {
                leaves_too_little_room(recent_anon_rss_bytes(), limit, budget)
            })
    }

    /// The bytes reserved now.
    #[cfg(test)]
    pub(crate) fn charged(&self) -> u64 {
        self.charged.load(Ordering::Acquire)
    }

    /// Reserve `bytes` a reader keeps only to save a later read, such as a doc-id map page. `None`
    /// if the process is short of memory or kept pages would pass what kept maps leave of the
    /// budget; it never drops anything to make room. The bytes count with file metadata, not in
    /// the maps' share, so the over-budget pass frees them with their file.
    pub(crate) fn try_reserve_page(&'static self, bytes: u64) -> Option<HeapReservation> {
        if self.short_of_memory() {
            return None;
        }
        let room = self
            .budget()
            .map_or(u64::MAX, |budget| self.sql_share(budget));
        self.pages
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |pages| {
                pages.checked_add(bytes).filter(|&total| total <= room)
            })
            .ok()?;
        self.charged.fetch_add(bytes, Ordering::AcqRel);
        Some(HeapReservation {
            budget: self,
            bytes: AtomicU64::new(bytes),
            total: Some(&self.pages),
        })
    }

    /// Count `bytes` of decoded metadata until the reservation drops. Drops no file now: the next
    /// [`Self::release_over_budget`] does, once queries let go of their files.
    pub(crate) fn reserve(&'static self, bytes: u64) -> HeapReservation {
        self.charged.fetch_add(bytes, Ordering::AcqRel);
        HeapReservation {
            budget: self,
            bytes: AtomicU64::new(bytes),
            total: None,
        }
    }

    /// Reserve `bytes` for a doc-id map a query can do without: `None` while the process is short
    /// of memory, or when kept maps would pass their share of the budget. When they would, the
    /// files keeping the least recently used maps no query holds leave the cache first (see
    /// [`Self::drop_unheld_maps`]), so a file in use now keeps its map in place of an idle one.
    pub(crate) fn try_reserve_map(&'static self, bytes: u64) -> Option<HeapReservation> {
        if self.short_of_memory() {
            return None;
        }
        let share = self.budget().map_or(u64::MAX, map_share);
        let claim = || {
            self.maps
                .fetch_update(Ordering::AcqRel, Ordering::Acquire, |maps| {
                    maps.checked_add(bytes).filter(|&total| total <= share)
                })
                .is_ok()
        };
        if !claim() {
            // A map larger than the whole share never fits: let nothing go for it.
            if bytes > share {
                return None;
            }
            let over = self
                .maps
                .load(Ordering::Acquire)
                .saturating_add(bytes)
                .saturating_sub(share);
            self.drop_unheld_maps(over);
            if !claim() {
                return None;
            }
        }
        self.charged.fetch_add(bytes, Ordering::AcqRel);
        Some(HeapReservation {
            budget: self,
            bytes: AtomicU64::new(bytes),
            total: Some(&self.maps),
        })
    }

    /// Reserve `bytes` for a doc-id map kept whatever the budget says. It still counts in the maps
    /// total, so it leaves less room for maps a query can do without.
    pub(crate) fn reserve_map(&'static self, bytes: u64) -> HeapReservation {
        self.maps.fetch_add(bytes, Ordering::AcqRel);
        self.charged.fetch_add(bytes, Ordering::AcqRel);
        HeapReservation {
            budget: self,
            bytes: AtomicU64::new(bytes),
            total: Some(&self.maps),
        }
    }

    /// Drop the oldest unheld files counted here until file metadata's unheld bytes are back under
    /// their target ([`unheld_target`] of [`Self::sql_share`]), then each cache's unheld lazy files
    /// past its cap. Kept doc-id maps can't be dropped here, so the total may stay over. When held
    /// files alone fill that share, the tables' cached sessions are dropped first so theirs can
    /// leave too. Does nothing under the share, with no budget, while the process has room to
    /// spare, or while another pass runs: then the cache keeps what it holds, as before.
    pub(crate) fn release_over_budget(&self) {
        self.next_walk.store(0, Ordering::Release);
        self.walk(true);
    }

    /// [`Self::release_over_budget`] for a scan that just opened a file while its earlier files
    /// leave use as their streams end, or a download that just landed and counted its file. It
    /// walks only once [`MID_STATEMENT_STEP_DIVISOR`] of the budget more is counted since the last
    /// walk.
    pub(crate) fn release_over_budget_if_due(&self) {
        let Some(budget) = self.budget() else { return };
        if self.sql_bytes() < self.next_walk.load(Ordering::Acquire) {
            return;
        }
        if self.walk(false) {
            let next = self.sql_bytes() + budget / MID_STATEMENT_STEP_DIVISOR;
            self.next_walk.store(next, Ordering::Release);
        }
    }

    /// The bytes of file metadata one statement's planning may hold before its scan opens the rest
    /// of its files as it reaches them: 1/[`PLANNING_SHARE_DIVISOR`] of what the maps' share
    /// leaves. `None` with no budget.
    pub(crate) fn planning_share(&self) -> Option<u64> {
        self.budget()
            .map(|budget| (budget - map_share(budget)) / PLANNING_SHARE_DIVISOR)
    }

    /// One pass of [`Self::release_over_budget`]. Returns whether it walked the caches. With
    /// `drop_sessions` off, held files filling the share leave the tables' cached sessions alone: a
    /// pass during a statement repeats, and would drop them again each time.
    fn walk(&self, drop_sessions: bool) -> bool {
        let Some(budget) = self.budget() else {
            return false;
        };
        let charged = self.charged.load(Ordering::Acquire);
        if self.sql_bytes() <= self.sql_share(budget) || !self.short_of_memory() {
            return false;
        }
        // One pass at a time. A statement that ends while one runs leaves its files to the next
        // statement end, so with no later statement they stay until the idle sweep.
        let Some(_pass) = self.try_pass() else {
            return false;
        };
        let released = self.drop_unheld_over_target(budget, drop_sessions);
        free_elsewhere(released);
        debug!(
            target: "infino::cache",
            budget,
            before = charged,
            after = self.charged.load(Ordering::Acquire),
            "decoded metadata over budget: dropped the oldest unheld files"
        );
        true
    }

    /// Let go of the files keeping the least recently used doc-id maps that no query holds, until
    /// `need` bytes of maps are back. Nothing goes when those files together can't make `need`: the
    /// claim would be refused anyway, and the files would only be opened again. The walk that
    /// counts them takes no lock; letting go takes the pass lock, and is skipped while another pass
    /// runs. What goes is freed here, not on the freeing thread, so its maps' bytes are back when
    /// the caller asks again. When the files no query holds can't make `need`, the tables' cached
    /// SQL sessions are dropped, so the files they hold (maps and all) can go too, and the walk
    /// runs once more. After a walk that still found too little, refusals that need at least as
    /// much skip it for a while.
    fn drop_unheld_maps(&self, need: u64) {
        // Locked only to read or stamp the time, never across the walk, so other refusals don't
        // wait on it.
        let futile = || {
            self.futile_map_walk
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
        };
        if futile().is_some_and(|(at, short_of)| {
            need >= short_of && at.elapsed() < FUTILE_MAP_WALK_BACKOFF
        }) {
            return;
        }
        let caches = self.live_caches();
        let idle_maps = || {
            let oldest = oldest_unheld(&caches, Releasable::Lazy, |entry| {
                entry.reader.fts().map_or(0, |fts| fts.kept_map_bytes(self))
            });
            let unheld: u64 = oldest.iter().map(|&(_, _, _, bytes)| bytes).sum();
            (oldest, unheld)
        };
        let (mut oldest, mut unheld) = idle_maps();
        if unheld < need {
            // A table's cached session holds the files its statements prepared, maps and all,
            // until it next commits: drop the sessions, rebuilt on their next statement, and look
            // again.
            drop(oldest);
            self.drop_cached_sessions();
            (oldest, unheld) = idle_maps();
        }
        if unheld < need {
            *futile() = Some((Instant::now(), need));
            return;
        }
        let Some(_pass) = self.try_pass() else { return };
        let (released, freed) =
            release_oldest(&caches, oldest, Releasable::Lazy, |freed| freed < need);
        drop(released);
        debug!(
            target: "infino::cache",
            need,
            freed,
            "doc-id maps over their share: let go of the least recently used"
        );
    }

    /// The pass lock, unless another pass holds it.
    fn try_pass(&self) -> Option<MutexGuard<'_, ()>> {
        match self.pass.try_lock() {
            Ok(pass) => Some(pass),
            Err(TryLockError::Poisoned(pass)) => Some(pass.into_inner()),
            Err(TryLockError::WouldBlock) => None,
        }
    }

    /// The live caches whose files this budget may drop.
    fn live_caches(&self) -> Vec<Arc<DiskCacheStore>> {
        let mut list = self.caches.lock().unwrap_or_else(PoisonError::into_inner);
        list.retain(|cache| cache.strong_count() > 0);
        list.iter().filter_map(Weak::upgrade).collect()
    }

    /// One pass of [`Self::release_over_budget`]: the readers it let go, for the caller to free.
    fn drop_unheld_over_target(
        &self,
        budget: u64,
        drop_sessions: bool,
    ) -> Vec<Arc<SuperfileReader>> {
        let caches = self.live_caches();
        // File metadata's share: kept doc-id maps can't be dropped here, so they are not aimed at.
        let share = self.sql_share(budget);
        let mut scan = self.scan(&caches);
        // Held files fill the share: drop the tables' cached sessions, rebuilt on their next
        // statement, and look again.
        if drop_sessions && scan.held > share {
            drop(scan);
            self.drop_cached_sessions();
            scan = self.scan(&caches);
        }
        let target = unheld_target(share, scan.held);
        let (mut released, _) =
            release_oldest(&caches, scan.oldest, Releasable::LazyOrMapped, |freed| {
                scan.unheld - freed > target
            });
        // The lazy files past the cap would otherwise go at the next query's first open, which
        // would pay for freeing them.
        for cache in &caches {
            released.extend(cache.release_unheld_lazy_entries_over_cap());
        }
        released
    }

    /// The unheld files counted here, oldest first, with the bytes held and unheld.
    fn scan(&self, caches: &[Arc<DiskCacheStore>]) -> Scan {
        let oldest = oldest_unheld(caches, Releasable::LazyOrMapped, |entry| {
            let metadata = entry
                .heap
                .get()
                .filter(|heap| heap.counts_against(self))
                .map_or(0, HeapReservation::bytes);
            metadata
                + entry
                    .reader
                    .fts()
                    .map_or(0, |fts| fts.kept_page_bytes(self))
        });
        let unheld = oldest.iter().map(|&(_, _, _, bytes)| bytes).sum();
        // Held bytes: what is reserved, less whole doc-id maps and the unheld files found here.
        let held = self.sql_bytes().saturating_sub(unheld);
        Scan {
            oldest,
            unheld,
            held,
        }
    }

    /// Let every registered table drop its cached sessions.
    fn drop_cached_sessions(&self) {
        let sessions: Vec<Arc<dyn CachedSessions>> = {
            let mut list = self.sessions.lock().unwrap_or_else(PoisonError::into_inner);
            list.retain(|sessions| sessions.strong_count() > 0);
            list.iter().filter_map(Weak::upgrade).collect()
        };
        for table in sessions {
            table.drop_cached_sessions();
        }
    }

    /// Let this budget drop `sessions`' cached sessions when held files fill it.
    pub(crate) fn register_sessions(&self, sessions: Weak<dyn CachedSessions>) {
        let mut list = self.sessions.lock().unwrap_or_else(PoisonError::into_inner);
        list.retain(|sessions| sessions.strong_count() > 0);
        list.push(sessions);
    }

    /// Bytes reserved for everything but whole doc-id maps, which the pass can't drop: file
    /// metadata and kept map pages.
    fn sql_bytes(&self) -> u64 {
        let maps = self.maps.load(Ordering::Acquire);
        self.charged.load(Ordering::Acquire).saturating_sub(maps)
    }

    /// The part of `budget` file metadata keeps: what kept maps leave of it, and never less than
    /// what is left past the maps' share, however many maps are kept regardless.
    fn sql_share(&self, budget: u64) -> u64 {
        let maps = self.maps.load(Ordering::Acquire);
        budget - maps.min(map_share(budget))
    }

    /// Let this budget drop `cache`'s files.
    fn register(&self, cache: &Arc<DiskCacheStore>) {
        let mut list = self.caches.lock().unwrap_or_else(PoisonError::into_inner);
        list.retain(|cache| cache.strong_count() > 0);
        list.push(Arc::downgrade(cache));
    }
}

impl DiskCacheStore {
    /// Let the process budget drop this cache's files.
    pub(crate) fn register_heap(self: &Arc<Self>) {
        HeapBudget::process().register(self);
    }

    /// The budget this cache's files count against: the process's, or a test's own.
    pub(crate) fn heap_budget(&self) -> &'static HeapBudget {
        #[cfg(test)]
        if let Some(budget) = self.heap_budget.get() {
            return budget;
        }
        HeapBudget::process()
    }

    /// Count this cache's files against `budget` instead, before any is counted.
    #[cfg(test)]
    pub(crate) fn use_heap_budget(self: &Arc<Self>, budget: &'static HeapBudget) {
        self.heap_budget
            .set(budget)
            .expect("a cache's budget is set once");
        budget.register(self);
    }

    /// Count `bytes` more of what `reader` keeps decoded against the budget, until `uri`'s file
    /// leaves the cache. Counted only while the cache still holds that reader for `uri`, so an
    /// evicted file's reader never counts against its replacement.
    pub(crate) fn charge_heap(
        &self,
        uri: &SuperfileUri,
        reader: &Arc<SuperfileReader>,
        bytes: u64,
    ) {
        let Some(entry) = self.cached.get(uri).map(|entry| Arc::clone(entry.value())) else {
            return;
        };
        if !Arc::ptr_eq(&entry.reader, reader) {
            return;
        }
        entry
            .heap
            .get_or_init(|| self.heap_budget().reserve(0))
            .add(bytes);
    }

    /// Count `reader`'s footer as it stands now, with or without its page index, if it grew since
    /// its last count: a scan that loads the page index after counts what that adds.
    pub(crate) fn count_footer(&self, uri: &SuperfileUri, reader: &Arc<SuperfileReader>) {
        let indexed = reader.loaded_parquet_metadata_with_page_index().is_some();
        let grown = reader.footer_charge(reader.footer_heap_bytes(), indexed);
        if grown > 0 {
            self.charge_heap(uri, reader, grown);
        }
    }
}

#[cfg(test)]
mod tests {
    use std::{
        any::Any,
        cell::RefCell,
        fs, mem,
        sync::{
            Arc, Barrier, Mutex, Weak,
            atomic::{AtomicU64, AtomicUsize, Ordering},
            mpsc::{Receiver, Sender, channel, sync_channel},
        },
        thread,
        time::{Duration, Instant},
    };

    use bytes::Bytes;
    use tempfile::TempDir;
    use tokio::time::sleep;

    use crate::{
        superfile::{
            BytesLazyByteSource, LazyByteSource, SuperfileReader,
            builder::reordered_test_superfile, id_space::FtsDocId, reader::OpenOptions,
        },
        supertable::{
            manifest::SuperfileUri,
            reader_cache::disk::{
                DiskCacheStore, EntryAccounting, Residency,
                heap::{
                    CachedSessions, FREE_QUEUE_BATCHES, FREE_THREAD_NAME, FUTILE_MAP_WALK_BACKOFF,
                    FreeQueue, HeapBudget, HeapReservation, RunCharge, UNHELD_FLOOR_DIVISOR,
                    free_batches, give_back_if_short, leaves_too_little_room,
                },
                sources,
                test_support::*,
            },
        },
    };

    /// The memory limit of the read-room test.
    const READ_ROOM_LIMIT: u64 = 1 << 30;
    /// Runs of its size that fit in the read share together.
    const READ_ROOM_RUNS_AT_ONCE: u64 = 2;
    /// Runs it starts at once.
    const READ_ROOM_RUNS: usize = 8;
    /// How long each run reads, so they overlap.
    const READ_ROOM_READ: Duration = Duration::from_millis(20);
    /// Bytes each test entry counts against the budget.
    const ENTRY_BYTES: u64 = 100;
    /// Map keeps issued at once in the burst test.
    const BURST_KEEPS: u64 = 200;
    /// Map keeps the burst test's budget has room for.
    const BURST_ROOM: u64 = 80;

    /// How long a test waits for a pass that should return at once before it fails.
    const PASS_DEADLINE: Duration = Duration::from_secs(10);

    /// How long a test waits for the freeing thread before it fails.
    const FREE_DEADLINE: Duration = Duration::from_secs(10);

    /// How far apart a test starts two caches' clocks and stamps their files.
    const CLOCK_STEP: Duration = Duration::from_millis(10);

    /// A value whose drop reports the thread it ran on, once `go` lets it finish.
    struct Freed {
        go: Receiver<()>,
        ran_on: Sender<Option<String>>,
    }

    impl Drop for Freed {
        fn drop(&mut self) {
            let _ = self.go.recv_timeout(FREE_DEADLINE);
            let _ = self
                .ran_on
                .send(thread::current().name().map(str::to_string));
        }
    }

    /// Cache a lazy entry for a new file, last used at `last_access_us`, counting [`ENTRY_BYTES`].
    fn charged_entry(store: &Arc<DiskCacheStore>, last_access_us: u64) -> SuperfileUri {
        let uri = SuperfileUri::new_v4();
        let reader =
            Arc::new(SuperfileReader::open(tiny_superfile_bytes()).expect("tiny superfile opens"));
        let residency = Residency::Paged {
            block_source: dummy_block_source(store, uri),
        };
        let size_bytes = Arc::new(AtomicU64::new(0));
        let accounting = EntryAccounting::SourceOwned;
        let held = Arc::clone(&reader);
        cache_entry(
            store,
            uri,
            held,
            residency,
            size_bytes,
            accounting,
            last_access_us,
        );
        store.charge_heap(&uri, &reader, ENTRY_BYTES);
        uri
    }

    /// `superfile` opened lazily against `budget`, after a ranked search's translation of the doc
    /// ids `ids` returns for its document count. Every document keeps the whole map; one keeps its
    /// page.
    async fn reader_translating(
        superfile: &Bytes,
        budget: &'static HeapBudget,
        ids: impl FnOnce(u32) -> Vec<FtsDocId>,
    ) -> SuperfileReader {
        let source: Arc<dyn LazyByteSource> = Arc::new(BytesLazyByteSource::new(superfile.clone()));
        let reader = SuperfileReader::open_lazy_with(source, OpenOptions { verify_crc: false })
            .await
            .expect("open lazily")
            .with_fts_heap_budget(budget);
        let fts = reader.fts().expect("a text index");
        let hits = ids(fts.n_docs()).into_iter().map(|id| (id, 0.0)).collect();
        fts.hits_to_rows_async(hits).await.expect("translate");
        reader
    }

    /// A file whose text index keeps its whole doc-id map, after translating every document.
    async fn reader_keeping_a_map(
        superfile: &Bytes,
        budget: &'static HeapBudget,
    ) -> SuperfileReader {
        reader_translating(superfile, budget, |n_docs| {
            (0..n_docs).map(FtsDocId::new).collect()
        })
        .await
    }

    /// A file whose text index keeps only the doc-id map page of its first document.
    async fn reader_keeping_a_page(
        superfile: &Bytes,
        budget: &'static HeapBudget,
    ) -> SuperfileReader {
        reader_translating(superfile, budget, |_| vec![FtsDocId::new(0)]).await
    }

    /// Bytes of the doc-id map a reader of `superfile` keeps, measured on a budget of its own.
    async fn map_bytes_of(superfile: &Bytes) -> u64 {
        let budget = HeapBudget::with_budget(None);
        budget.set_short_of_memory(false);
        let reader = reader_keeping_a_map(superfile, budget).await;
        let kept = budget.charged();
        drop(reader);
        kept
    }

    /// Cache a lazy entry for a new file of `superfile`, last used at `last_access_us`, whose
    /// reader keeps its doc-id map against the cache's budget.
    async fn entry_keeping_a_map(
        store: &Arc<DiskCacheStore>,
        superfile: &Bytes,
        last_access_us: u64,
    ) -> SuperfileUri {
        let reader = reader_keeping_a_map(superfile, store.heap_budget()).await;
        cache_lazy_entry(store, reader, last_access_us)
    }

    /// Cache `reader` as a lazy entry for a new file, last used at `last_access_us`.
    fn cache_lazy_entry(
        store: &Arc<DiskCacheStore>,
        reader: SuperfileReader,
        last_access_us: u64,
    ) -> SuperfileUri {
        let uri = SuperfileUri::new_v4();
        let residency = Residency::Paged {
            block_source: dummy_block_source(store, uri),
        };
        cache_entry(
            store,
            uri,
            Arc::new(reader),
            residency,
            Arc::new(AtomicU64::new(0)),
            EntryAccounting::SourceOwned,
            last_access_us,
        );
        uri
    }

    /// A reordered superfile, its map's bytes, and a cache whose budget gives maps room for
    /// `maps` of them, in a process with memory to spare.
    async fn store_with_room_for(maps: u64) -> (TempDir, Arc<DiskCacheStore>, Bytes, u64) {
        let superfile = Bytes::from(reordered_test_superfile());
        let map = map_bytes_of(&superfile).await;
        assert!(map > 0, "the superfile's readers keep a map");
        // Maps take half the budget.
        let (dir, store) = store_with_budget(Some(2 * maps * map));
        store.heap_budget().set_short_of_memory(false);
        (dir, store, superfile, map)
    }

    /// Streamed prunes' runs hold no more statistics groups at once than the read share, however
    /// many start together, and a run larger than the share runs alone.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn prune_runs_hold_no_more_than_the_read_share_at_once() {
        let budget = HeapBudget::with_budget(Some(READ_ROOM_LIMIT / 4));
        budget.set_memory_reading(READ_ROOM_LIMIT, 0);
        let share = budget.read_share().expect("a limit");
        let run = share / READ_ROOM_RUNS_AT_ONCE;
        let held = Arc::new(AtomicU64::new(0));
        let peak = Arc::new(AtomicU64::new(0));
        let reads: Vec<_> = (0..READ_ROOM_RUNS)
            .map(|at| {
                let (held, peak) = (Arc::clone(&held), Arc::clone(&peak));
                // The last run is larger than the share.
                let bytes = if at + 1 == READ_ROOM_RUNS {
                    share * 2
                } else {
                    run
                };
                tokio::spawn(async move {
                    let room = budget.read_room(bytes).await;
                    let now = held.fetch_add(bytes, Ordering::AcqRel) + bytes;
                    peak.fetch_max(now, Ordering::AcqRel);
                    sleep(READ_ROOM_READ).await;
                    held.fetch_sub(bytes, Ordering::AcqRel);
                    drop(room);
                })
            })
            .collect();
        for read in reads {
            read.await.expect("run");
        }
        assert_eq!(
            peak.load(Ordering::Acquire),
            share * 2,
            "runs of the share's size fit together, and the large one alone"
        );
    }

    #[tokio::test]
    async fn a_map_that_does_not_fit_lets_go_of_the_least_recently_used() {
        // Setup: two files no query holds keep a map each, filling the maps' share; the first was
        // used earlier.
        //  - A third map would not fit: the file keeping the least recently used map leaves the
        //    cache, its map's bytes come back, and the third map is kept.
        //  - The file used more recently keeps its map.
        // This test pins that kept maps age out, so a file in use now keeps its map instead of
        // reading pages on every query behind maps nobody uses.
        let (_dir, store, superfile, map) = store_with_room_for(2).await;
        let budget = store.heap_budget();
        let idle = entry_keeping_a_map(&store, &superfile, 1).await;
        let recent = entry_keeping_a_map(&store, &superfile, 2).await;
        assert_eq!(budget.charged(), 2 * map, "both maps kept and charged");
        let kept = budget.try_reserve_map(map);
        assert!(kept.is_some(), "the idle file's map made room");
        assert!(
            !store.is_cached(&idle),
            "the least recently used map's file left"
        );
        assert!(store.is_cached(&recent), "the more recent one stayed");
        assert_eq!(budget.charged(), 2 * map, "the idle map's bytes came back");
        drop(kept);
    }

    #[tokio::test]
    async fn a_map_that_does_not_fit_leaves_a_mapped_copy_alone_with_memory_to_spare() {
        // Setup: a file mapped from local disk, no query holding it, keeps a map filling the
        // maps' share; memory to spare.
        //  - A second map does not fit and is refused.
        //  - The mapped file keeps its reader.
        // This test pins that only memory pressure lets a mapped copy go, so warm files are not
        // reopened to make room for maps.
        let (_dir, store, superfile, map) = store_with_room_for(1).await;
        let budget = store.heap_budget();
        let reader = reader_keeping_a_map(&superfile, budget).await;
        assert_eq!(budget.charged(), map, "its map kept and charged");
        let uri = SuperfileUri::new_v4();
        let path = store.cache_path(&uri);
        fs::write(&path, superfile.as_ref()).expect("its local copy");
        let (mmap, _) = sources::mmap_readonly_with_handle(&path).expect("map the copy");
        let residency = Residency::Mapped {
            mmap,
            vector_source: None,
        };
        let size = Arc::new(AtomicU64::new(0));
        cache_entry(
            &store,
            uri,
            Arc::new(reader),
            residency,
            size,
            EntryAccounting::Eager,
            1,
        );

        assert!(budget.try_reserve_map(map).is_none(), "no room is made");
        assert!(store.is_cached(&uri), "the mapped file stays");
    }

    #[tokio::test]
    async fn a_map_a_query_holds_is_never_let_go() {
        // Setup: two files keep a map each, filling the maps' share, and a query holds both.
        //  - A third map is refused, and both files stay cached with their maps.
        // This test pins that making room never drops a map a query is reading through.
        let (_dir, store, superfile, map) = store_with_room_for(2).await;
        let budget = store.heap_budget();
        let files = [
            entry_keeping_a_map(&store, &superfile, 1).await,
            entry_keeping_a_map(&store, &superfile, 2).await,
        ];
        let _held = files.map(|uri| cached_reader(&store, &uri));
        assert!(budget.try_reserve_map(map).is_none(), "no room");
        assert!(files.iter().all(|uri| store.is_cached(uri)), "both stay");
        assert_eq!(budget.charged(), 2 * map);
    }

    #[tokio::test]
    async fn nothing_goes_when_the_idle_maps_cannot_make_room() {
        // Setup: the maps' share holds three maps, kept by three files; a query holds two of them,
        // the third is idle.
        //  - A map the size of two would need the held maps' room too: it is refused, and the
        //    idle file stays cached, since letting it go would not make the room.
        // This test pins that making room evicts nothing unless the evictions can make it.
        let (_dir, store, superfile, map) = store_with_room_for(3).await;
        let budget = store.heap_budget();
        let held = [
            entry_keeping_a_map(&store, &superfile, 1).await,
            entry_keeping_a_map(&store, &superfile, 2).await,
        ];
        let _held = held.map(|uri| cached_reader(&store, &uri));
        let idle = entry_keeping_a_map(&store, &superfile, 3).await;
        assert!(budget.try_reserve_map(2 * map).is_none(), "no room to make");
        assert!(store.is_cached(&idle), "the idle file stays");
        assert_eq!(budget.charged(), 3 * map);
    }

    #[tokio::test]
    async fn a_walk_that_found_too_little_holds_off_the_next() {
        // Setup: the maps' share holds two maps; a query holds both.
        //  - A third map is refused, and the walk finds nothing to let go.
        //  - The query lets go of one, and right away the next refusal skips the walk: the idle
        //    file stays.
        //  - Past the backoff, the walk runs again and the idle file makes room.
        // This test pins that a query over many files doesn't walk the cache once per file.
        let (_dir, store, superfile, map) = store_with_room_for(2).await;
        let budget = store.heap_budget();
        let files = [
            entry_keeping_a_map(&store, &superfile, 1).await,
            entry_keeping_a_map(&store, &superfile, 2).await,
        ];
        let [held, idle] = files.map(|uri| cached_reader(&store, &uri));
        assert!(budget.try_reserve_map(map).is_none(), "nothing to let go");
        drop(idle);
        assert!(
            budget.try_reserve_map(map).is_none(),
            "the walk is held off"
        );
        assert!(store.is_cached(&files[1]), "the idle file stays");
        sleep(FUTILE_MAP_WALK_BACKOFF).await;
        assert!(budget.try_reserve_map(map).is_some(), "the walk makes room");
        assert!(!store.is_cached(&files[1]), "the idle file left");
        drop(held);
    }

    #[tokio::test]
    async fn a_map_held_only_by_a_cached_session_still_makes_room() {
        // Setup: the maps' share holds two maps; a table's cached session holds the first file,
        // idle since, and a query holds the second.
        //  - A third map finds no file free: the cached sessions are dropped, the first file is
        //    then free and leaves, its map's bytes come back, and the third map is kept.
        // This test pins that a statement's cached session can't pin maps past their share until
        // its table next commits.
        let (_dir, store, superfile, map) = store_with_room_for(2).await;
        let budget = store.heap_budget();
        let idle = entry_keeping_a_map(&store, &superfile, 1).await;
        let busy = entry_keeping_a_map(&store, &superfile, 2).await;
        let session = Arc::new(HeldSession(Mutex::new(vec![cached_reader(&store, &idle)])));
        budget.register_sessions(Arc::downgrade(&session) as Weak<dyn CachedSessions>);
        let _query = cached_reader(&store, &busy);
        let kept = budget.try_reserve_map(map);
        assert!(kept.is_some(), "the session's file made room");
        assert!(
            !store.is_cached(&idle),
            "it left once the session was dropped"
        );
        assert!(store.is_cached(&busy), "the query's file stayed");
        assert_eq!(budget.charged(), 2 * map, "the idle map's bytes came back");
        drop(kept);
    }

    #[tokio::test]
    async fn a_smaller_keep_walks_inside_a_bigger_ones_backoff() {
        // Setup: the maps' share holds two maps; the first file is idle, a query holds the second.
        //  - A keep the size of two maps finds one idle map, too little: nothing goes, and the
        //    backoff starts.
        //  - Inside it, a keep of one map walks anyway, and the idle file makes room.
        // This test pins that a futile walk for a big map doesn't hold off a small one that idle
        // maps cover.
        let (_dir, store, superfile, map) = store_with_room_for(2).await;
        let budget = store.heap_budget();
        let idle = entry_keeping_a_map(&store, &superfile, 1).await;
        let busy = entry_keeping_a_map(&store, &superfile, 2).await;
        let _query = cached_reader(&store, &busy);
        assert!(
            budget.try_reserve_map(2 * map).is_none(),
            "one idle map can't make two"
        );
        assert!(store.is_cached(&idle), "so nothing went");
        let kept = budget.try_reserve_map(map);
        assert!(kept.is_some(), "the smaller keep walked and made room");
        assert!(!store.is_cached(&idle), "the idle file left");
        drop(kept);
    }

    /// The reader the cache holds for `uri`.
    fn cached_reader(store: &DiskCacheStore, uri: &SuperfileUri) -> Arc<SuperfileReader> {
        store
            .cached
            .get(uri)
            .map(|entry| Arc::clone(&entry.reader))
            .expect("cached")
    }

    /// A cache with a budget of its own.
    fn store_with_budget(budget: Option<u64>) -> (TempDir, Arc<DiskCacheStore>) {
        let (dir, store) = test_store();
        store.use_heap_budget(HeapBudget::with_budget(budget));
        (dir, store)
    }

    #[test]
    fn file_metadata_keeps_its_share_when_maps_fill_theirs() {
        // A budget of four entries, short of memory: maps fill their half, then a keep that can't be
        // refused takes them past it; two file entries sit within the half left to them.
        //  - the pass drops neither file, though the total stays over budget.
        // This test pins that maps, which the pass can't drop, never cost file metadata its share.
        let (_dir, store) = store_with_budget(Some(4 * ENTRY_BYTES));
        let budget = store.heap_budget();
        budget.set_short_of_memory(false);
        let kept = budget
            .try_reserve_map(2 * ENTRY_BYTES)
            .expect("the maps' share");
        let regardless = budget.reserve_map(2 * ENTRY_BYTES);
        budget.set_short_of_memory(true);
        let files = [charged_entry(&store, 1), charged_entry(&store, 2)];
        budget.release_over_budget();
        assert!(
            files.iter().all(|uri| store.is_cached(uri)),
            "file metadata kept its share"
        );
        assert_eq!(budget.charged(), 6 * ENTRY_BYTES);
        drop((kept, regardless));
    }

    #[test]
    fn file_metadata_past_its_share_goes_oldest_first() {
        // A budget of four entries, short of memory, maps at their half, and three file entries
        // used at times 1, 2 and 3.
        //  - the pass drops the one used first and keeps the other two, within their half.
        // This test pins that the pass still frees file metadata down to its share, oldest first.
        let (_dir, store) = store_with_budget(Some(4 * ENTRY_BYTES));
        let budget = store.heap_budget();
        budget.set_short_of_memory(false);
        let kept = budget
            .try_reserve_map(2 * ENTRY_BYTES)
            .expect("the maps' share");
        budget.set_short_of_memory(true);
        let [oldest, newer, newest] =
            [1, 2, 3].map(|last_access_us| charged_entry(&store, last_access_us));
        budget.release_over_budget();
        assert!(!store.is_cached(&oldest), "the oldest file goes");
        assert!(store.is_cached(&newer) && store.is_cached(&newest));
        assert_eq!(budget.charged(), 4 * ENTRY_BYTES);
        drop(kept);
    }

    #[test]
    fn a_map_keep_is_allowed_up_to_its_share_with_file_metadata_full() {
        // A budget of four entries already charged with four file entries, memory to spare.
        //  - a map of half the budget is kept;
        //  - one more map, past the maps' half, is refused.
        // This test pins that maps have a share of their own, whatever file metadata holds.
        let (_dir, store) = store_with_budget(Some(4 * ENTRY_BYTES));
        let budget = store.heap_budget();
        let _files = [1, 2, 3, 4].map(|last_access_us| charged_entry(&store, last_access_us));
        budget.set_short_of_memory(false);
        let kept = budget
            .try_reserve_map(2 * ENTRY_BYTES)
            .expect("the maps' share");
        assert!(
            budget.try_reserve_map(ENTRY_BYTES).is_none(),
            "past the maps' share"
        );
        drop(kept);
    }

    #[test]
    fn a_burst_of_map_keeps_gets_exactly_the_room_there_is() {
        // A budget whose maps' share has room for 80 maps of 100 bytes, not short of memory, and 200
        // threads asking for a map at the same moment.
        //  - exactly 80 get one; the maps total and the overall total are 80 maps' worth;
        //  - dropping them gives both totals back.
        // This test pins that a fan-out of keeps can't pass the budget between its checks.
        let budget = HeapBudget::with_budget(Some(2 * BURST_ROOM * ENTRY_BYTES));
        budget.set_short_of_memory(false);
        let start = Arc::new(Barrier::new(BURST_KEEPS as usize));
        let keeps: Vec<_> = (0..BURST_KEEPS)
            .map(|_| {
                let start = Arc::clone(&start);
                thread::spawn(move || {
                    start.wait();
                    budget.try_reserve_map(ENTRY_BYTES)
                })
            })
            .collect();
        let kept: Vec<HeapReservation> = keeps
            .into_iter()
            .filter_map(|keep| keep.join().expect("keep thread"))
            .collect();
        assert_eq!(kept.len() as u64, BURST_ROOM);
        assert_eq!(
            budget.maps.load(Ordering::Acquire),
            BURST_ROOM * ENTRY_BYTES
        );
        assert_eq!(budget.charged(), BURST_ROOM * ENTRY_BYTES);
        drop(kept);
        assert_eq!(budget.maps.load(Ordering::Acquire), 0);
        assert_eq!(budget.charged(), 0);
    }

    #[test]
    fn short_of_memory_refuses_a_map_with_room_to_spare() {
        // A budget with no maps kept, first with memory to spare, then short of it.
        //  - with memory to spare a map is kept;
        //  - short of memory the next is refused, though the maps total is far under the budget;
        //  - a map kept regardless still counts, refused or not.
        // This test pins that the process's memory, not only the maps total, decides a keep.
        let budget = HeapBudget::with_budget(Some(BURST_ROOM * ENTRY_BYTES));
        budget.set_short_of_memory(false);
        let first = budget.try_reserve_map(ENTRY_BYTES).expect("room to spare");
        budget.set_short_of_memory(true);
        assert!(budget.try_reserve_map(ENTRY_BYTES).is_none());
        let regardless = budget.reserve_map(ENTRY_BYTES);
        assert_eq!(budget.maps.load(Ordering::Acquire), 2 * ENTRY_BYTES);
        drop((first, regardless));
        assert_eq!(budget.maps.load(Ordering::Acquire), 0);
    }

    #[test]
    fn a_reservation_counts_until_it_drops() {
        // A reservation of 100 bytes, then dropped.
        // This test pins that the total follows what is kept.
        let budget = HeapBudget::with_budget(Some(0));
        let kept = budget.reserve(ENTRY_BYTES);
        assert_eq!(budget.charged(), ENTRY_BYTES);
        drop(kept);
        assert_eq!(budget.charged(), 0);
    }

    #[tokio::test]
    async fn a_file_keeping_only_map_pages_goes_on_the_pass_like_other_cached_bytes() {
        // Setup: a budget of one doc-id map page, kept by an idle file; a newer file's metadata
        // pushes it over, then the process turns short of memory.
        //  - The pass counts the page as the idle file's bytes and lets that file go.
        //  - The page's reservation comes back.
        // This test pins that kept pages count as an idle file's bytes, not as bytes running
        // queries hold, so the pass can free them.
        let superfile = Bytes::from(reordered_test_superfile());
        let probe = HeapBudget::with_budget(None);
        probe.set_short_of_memory(false);
        let page = {
            let _reader = reader_keeping_a_page(&superfile, probe).await;
            probe.charged()
        };
        assert!(page > 0, "a sparse translation keeps its page");
        let (_dir, store) = store_with_budget(Some(page));
        let budget = store.heap_budget();
        budget.set_short_of_memory(false);
        let reader = reader_keeping_a_page(&superfile, budget).await;
        let idle = cache_lazy_entry(&store, reader, 1);
        charged_entry(&store, 2);
        assert_eq!(
            budget.charged(),
            page + ENTRY_BYTES,
            "over budget by the metadata"
        );
        budget.set_short_of_memory(true);
        budget.release_over_budget();
        assert!(!store.is_cached(&idle), "the file keeping the page goes");
        let deadline = Instant::now() + FREE_DEADLINE;
        while budget.charged() != 0 && Instant::now() < deadline {
            sleep(CLOCK_STEP).await;
        }
        assert_eq!(budget.charged(), 0, "the page's bytes come back");
    }

    #[test]
    fn the_pass_drops_the_oldest_files_no_query_holds_until_under_budget() {
        // Three counted files in a budget of two; the oldest is held by a query.
        //  - the pass drops the oldest unheld file, not the held one or the newest;
        //  - the dropped file's count comes back with it.
        // This test pins the drop order and that a held file never goes.
        let (_dir, store) = store_with_budget(Some(2 * ENTRY_BYTES));
        let budget = store.heap_budget();
        let held = charged_entry(&store, 1);
        let oldest_unheld = charged_entry(&store, 2);
        let newest = charged_entry(&store, 3);
        let query = store
            .cached
            .get(&held)
            .map(|e| Arc::clone(&e.value().reader));
        budget.release_over_budget();
        assert!(store.is_cached(&held), "a held file stays");
        assert!(
            !store.is_cached(&oldest_unheld),
            "the oldest unheld file goes"
        );
        assert!(store.is_cached(&newest));
        assert_eq!(budget.charged(), 2 * ENTRY_BYTES);
        drop(query);
    }

    #[test]
    fn a_held_file_goes_on_the_pass_after_its_last_holder_drops() {
        // One counted file over a budget of 0, held by a query.
        //  - the pass at that moment keeps it;
        //  - once the query drops its reader, the next pass drops it and its count.
        // This test pins that the end-of-statement pass frees what the statement held.
        let (_dir, store) = store_with_budget(Some(0));
        let budget = store.heap_budget();
        let uri = charged_entry(&store, 1);
        let query = store
            .cached
            .get(&uri)
            .map(|e| Arc::clone(&e.value().reader));
        budget.release_over_budget();
        assert!(store.is_cached(&uri), "held: kept");
        assert_eq!(budget.charged(), ENTRY_BYTES);
        drop(query);
        budget.release_over_budget();
        assert!(!store.is_cached(&uri), "unheld: dropped");
        assert_eq!(budget.charged(), 0);
    }

    #[test]
    fn with_room_to_spare_nothing_is_dropped() {
        // A file over a budget of 0, unheld, while the process is not short of memory.
        //  - the pass keeps it, as the cache did before the budget;
        //  - once the process is short of memory, the next pass drops it.
        // This test pins that a table over the budget behaves as before until memory is short.
        let (_dir, store) = store_with_budget(Some(0));
        let budget = store.heap_budget();
        let uri = charged_entry(&store, 1);
        budget.set_short_of_memory(false);
        budget.release_over_budget();
        assert!(store.is_cached(&uri), "room to spare: kept");
        budget.set_short_of_memory(true);
        budget.release_over_budget();
        assert!(!store.is_cached(&uri), "short of memory: dropped");
    }

    #[test]
    fn files_of_two_caches_go_by_idle_time_not_by_their_caches_clocks() {
        // Two caches over one budget of one file. The older cache's file was last used one step
        // ago; the newer cache, started later, stamps its file now with a smaller number.
        //  - the pass drops the older cache's file, idle longer, and keeps the one just used.
        // This test pins that caches started at different times are ranked on one scale.
        let budget = HeapBudget::with_budget(Some(ENTRY_BYTES));
        let (_older_dir, older) = test_store();
        older.use_heap_budget(budget);
        thread::sleep(2 * CLOCK_STEP);
        let idle = charged_entry(&older, older.now_us());
        let (_newer_dir, newer) = test_store();
        newer.use_heap_budget(budget);
        thread::sleep(CLOCK_STEP);
        let hot = charged_entry(&newer, newer.now_us());
        budget.release_over_budget();
        assert!(!older.is_cached(&idle), "the file idle longer goes");
        assert!(newer.is_cached(&hot), "the file just used stays");
        assert_eq!(budget.charged(), ENTRY_BYTES);
    }

    #[test]
    fn released_readers_are_freed_on_the_freeing_thread_not_the_callers() {
        // A released value whose drop blocks until the test lets it go.
        //  - handing it over returns at once, while its drop still waits;
        //  - the drop then runs on the freeing thread.
        // This test pins that no query waits for freeing what the cache let go. Its own queue, so
        // other tests' batches cannot fill it and make the caller free this one.
        static QUEUE: FreeQueue = FreeQueue::new(|| {});
        let (go, wait) = channel();
        let (ran_on, report) = channel();
        QUEUE.free(vec![Freed { go: wait, ran_on }]);
        assert!(
            report.try_recv().is_err(),
            "the caller did not run the drop"
        );
        go.send(()).expect("let it go");
        let name = report.recv_timeout(FREE_DEADLINE).expect("dropped");
        assert_eq!(name.as_deref(), Some(FREE_THREAD_NAME));
    }

    #[test]
    fn batches_freed_together_are_given_back_once() {
        // Two batches waiting, and no sender left, so the loop ends once it has freed both. The
        // wait is far longer than the test, so a paused thread cannot split them.
        const NEVER_DUE: Duration = Duration::from_secs(3600);
        // This test pins that a burst of releases is given back once, after all of it is freed.
        struct Counted(Arc<AtomicUsize>);
        impl Drop for Counted {
            fn drop(&mut self) {
                self.0.fetch_add(1, Ordering::AcqRel);
            }
        }
        let freed = Arc::new(AtomicUsize::new(0));
        let (sender, batches) = sync_channel::<Box<dyn Any + Send>>(FREE_QUEUE_BATCHES);
        for _ in 0..FREE_QUEUE_BATCHES {
            sender
                .send(Box::new(Counted(Arc::clone(&freed))))
                .expect("room in the queue");
        }
        drop(sender);
        let given_back = RefCell::new(Vec::new());
        free_batches(&batches, NEVER_DUE, || {
            given_back.borrow_mut().push(freed.load(Ordering::Acquire));
        });
        assert_eq!(*given_back.borrow(), [FREE_QUEUE_BATCHES], "once, for both");
    }

    #[test]
    fn giving_back_waits_for_more_batches_and_keeps_its_pace() {
        // One batch freed, and another once the first is given back.
        //  - the first is given back no sooner than 100 ms after it is freed;
        //  - the second no sooner than 1 s after that.
        // This test pins how often the allocator is purged. Only least times are checked, so a
        // paused thread cannot fail it.
        const LEAST_WAIT: Duration = Duration::from_millis(100);
        const LEAST_GAP: Duration = Duration::from_secs(1);
        static GIVEN_BACK: Mutex<Vec<Instant>> = Mutex::new(Vec::new());
        static QUEUE: FreeQueue =
            FreeQueue::new(|| GIVEN_BACK.lock().expect("times").push(Instant::now()));
        let free_one = |calls: usize| {
            let queued = Instant::now();
            QUEUE.free(vec![0u8]);
            let deadline = queued + FREE_DEADLINE;
            while GIVEN_BACK.lock().expect("times").len() < calls {
                assert!(Instant::now() < deadline, "freed, and never given back");
                thread::sleep(CLOCK_STEP);
            }
            queued
        };
        let queued = free_one(1);
        free_one(2);
        let times = GIVEN_BACK.lock().expect("times");
        assert!(times[0] - queued >= LEAST_WAIT);
        assert!(times[1] - times[0] >= LEAST_GAP);
    }

    #[test]
    fn memory_is_given_back_only_when_short_of_it() {
        // This test pins that with memory to spare, freed pages stay with the allocator for reuse.
        let budget = HeapBudget::with_budget(Some(0));
        for short in [false, true] {
            budget.set_short_of_memory(short);
            let mut given_back = false;
            give_back_if_short(budget, || given_back = true);
            assert_eq!(given_back, short);
        }
    }

    #[test]
    fn a_steady_stream_of_batches_does_not_put_giving_back_off() {
        // Each batch is queued before the one ahead of it is freed, for several times the delay.
        // This test pins that memory goes back during a run of releases, not only after it.
        static GIVEN_BACK: AtomicUsize = AtomicUsize::new(0);
        static QUEUE: FreeQueue = FreeQueue::new(|| {
            GIVEN_BACK.fetch_add(1, Ordering::AcqRel);
        });
        struct Slow;
        impl Drop for Slow {
            fn drop(&mut self) {
                thread::sleep(CLOCK_STEP);
            }
        }
        let deadline = Instant::now() + FREE_DEADLINE;
        while GIVEN_BACK.load(Ordering::Acquire) == 0 {
            assert!(
                Instant::now() < deadline,
                "put off while batches kept coming"
            );
            QUEUE.free(vec![Slow]);
        }
    }

    #[test]
    fn the_pass_also_lets_go_of_lazy_files_past_the_cap() {
        // Three unheld lazy files counted over a budget of two, and a lazy cap of one.
        // This test pins that the pass leaves no files past the cap for the next query's first
        // open to free.
        let (_dir, store) = store_with_budget(Some(2 * ENTRY_BYTES));
        store.set_lazy_entry_cap(1);
        let files: Vec<_> = (1..=3).map(|at| charged_entry(&store, at)).collect();
        store.heap_budget().release_over_budget();
        let kept = files.iter().filter(|uri| store.is_cached(uri)).count();
        assert_eq!(kept, 1, "only the cap's worth stays");
    }

    #[test]
    fn with_no_budget_nothing_is_dropped() {
        // Counted files and no budget (no memory limit, no readable machine memory).
        // This test pins that the cache then behaves as before.
        let (_dir, store) = store_with_budget(None);
        let uri = charged_entry(&store, 1);
        store.heap_budget().release_over_budget();
        assert!(store.is_cached(&uri));
    }

    #[test]
    fn a_files_count_goes_with_it_whichever_way_it_leaves() {
        // One file counted in two parts, then dropped by a path that knows nothing of the budget
        // (the lazy cap's release).
        // This test pins that a count grows with what the reader keeps and every way out refunds.
        let (_dir, store) = store_with_budget(None);
        let budget = store.heap_budget();
        let uri = charged_entry(&store, 1);
        store.charge_heap(&uri, &cached_reader(&store, &uri), ENTRY_BYTES);
        assert_eq!(budget.charged(), 2 * ENTRY_BYTES);
        store.release_lazy_entry(&uri);
        assert!(!store.is_cached(&uri));
        assert_eq!(budget.charged(), 0);
    }

    #[test]
    fn a_reader_the_cache_no_longer_holds_is_not_counted() {
        // A file counted once by its cached reader, then counted again through another reader of
        // the same file, as a statement that opened it before an eviction and a reopen would.
        // This test pins that only the reader the cache holds counts, so the file counts once.
        let (_dir, store) = store_with_budget(None);
        let uri = charged_entry(&store, 1);
        let evicted =
            Arc::new(SuperfileReader::open(tiny_superfile_bytes()).expect("tiny superfile opens"));
        store.charge_heap(&uri, &evicted, ENTRY_BYTES);
        assert_eq!(store.heap_budget().charged(), ENTRY_BYTES, "counted once");
    }

    #[tokio::test]
    async fn a_mapped_file_is_counted_and_its_copy_stays_on_disk_when_it_goes() {
        // A whole file mapped from local disk, over a budget of 0, the process short of memory.
        //  - counting it counts it;
        //  - the pass lets its reader go, and its copy stays on disk, charged as before;
        //  - the next read opens that copy, with no read of storage.
        // This test pins that a cache of whole files keeps their metadata to the budget: on a
        // table whose files all fit the disk, every file's footer would otherwise stay.
        let (_dir, store) = store_with_budget(Some(0));
        let uri = SuperfileUri::new_v4();
        put_superfile(&store, &uri, tiny_superfile_bytes()).await;
        let (key, storage) = (uri.storage_path(), Arc::clone(&store.storage));
        store
            .reader_synchronous_with_storage(&uri, &key, storage)
            .await
            .expect("load");
        assert!(
            store.cached.get(&uri).is_some_and(|e| e.mmap().is_some()),
            "mapped"
        );
        let fetches = store.stats().n_cold_fetches;
        store.charge_heap(&uri, &cached_reader(&store, &uri), ENTRY_BYTES);
        assert_eq!(store.heap_budget().charged(), ENTRY_BYTES, "counted");
        store.heap_budget().release_over_budget();
        assert!(!store.is_cached(&uri), "its reader went");
        assert_eq!(store.heap_budget().charged(), 0, "and its count with it");
        assert!(store.cache_path(&uri).exists(), "its copy stayed");
        store.assert_budget_consistent();
        let (key, storage) = (uri.storage_path(), Arc::clone(&store.storage));
        store
            .reader_synchronous_with_storage(&uri, &key, storage)
            .await
            .expect("reopen");
        assert!(
            store.cached.get(&uri).is_some_and(|e| e.mmap().is_some()),
            "mapped again"
        );
        assert_eq!(store.stats().n_cold_fetches, fetches, "from its copy");
        store.assert_budget_consistent();
    }

    /// Two whole files put and mapped from local disk, the second read after the first.
    async fn two_mapped_in_turn(store: &Arc<DiskCacheStore>) -> [SuperfileUri; 2] {
        let uris = [SuperfileUri::new_v4(), SuperfileUri::new_v4()];
        for uri in &uris {
            put_superfile(store, uri, tiny_superfile_bytes()).await;
            let (key, storage) = (uri.storage_path(), Arc::clone(&store.storage));
            store
                .reader_synchronous_with_storage(uri, &key, storage)
                .await
                .expect("load");
            sleep(CLOCK_STEP).await;
        }
        uris
    }

    /// Count `uri`'s metadata and let the pass, short of memory, let its reader go.
    fn release_for_metadata(store: &DiskCacheStore, uri: &SuperfileUri) {
        store.charge_heap(uri, &cached_reader(store, uri), ENTRY_BYTES);
        store.heap_budget().set_short_of_memory(true);
        store.heap_budget().release_over_budget();
        assert!(!store.is_cached(uri), "its reader went");
        assert!(store.cache_path(uri).exists(), "its copy stayed");
    }

    #[tokio::test]
    async fn a_released_copy_is_evicted_by_its_last_use_not_first() {
        // Two whole files mapped from local disk: one read earlier and still cached, one read later
        // and let go by the metadata budget, its copy left on disk.
        //  - disk pressure for one file evicts the file read earlier, not the released copy;
        //  - the disk budget still matches what is on disk.
        // This test pins that a copy let go for its metadata keeps the rank its use earned: it was
        // in use, and deleting it first would download it again.
        let (_dir, store) = store_with_budget(Some(0));
        let [earlier, later] = two_mapped_in_turn(&store).await;
        release_for_metadata(&store, &later);

        store.evict_at_least(1).await.expect("evict");
        assert!(!store.is_cached(&earlier), "the file read earlier goes");
        assert!(store.cache_path(&later).exists(), "the released copy stays");
        store.assert_budget_consistent();
    }

    #[tokio::test]
    async fn a_released_copy_used_before_an_opened_file_is_evicted_first() {
        // Two whole files mapped from local disk: one read earlier and let go by the metadata
        // budget, one read later and still cached.
        //  - disk pressure for one file deletes the released copy;
        //  - the file read later stays, and the disk budget still matches what is on disk.
        // This test pins that the policy takes a released copy by its last use, like an entry.
        let (_dir, store) = store_with_budget(Some(0));
        let [earlier, later] = two_mapped_in_turn(&store).await;
        release_for_metadata(&store, &earlier);

        store.evict_at_least(1).await.expect("evict");
        assert!(
            !store.cache_path(&earlier).exists(),
            "the released copy goes"
        );
        assert!(store.is_cached(&later), "the file read later stays");
        store.assert_budget_consistent();
    }

    #[tokio::test]
    async fn a_trim_over_the_disk_budget_takes_released_copies_too() {
        // A released copy on disk and a cached file, then the disk budget below what is on disk, as
        // an adoption with no reservation leaves it.
        //  - the trim deletes the released copy and leaves the cached file to reservations;
        //  - the disk budget still matches what is on disk.
        // This test pins that a table that only reads still gets back under its disk budget.
        let (_dir, store) = store_with_budget(Some(0));
        let [earlier, later] = two_mapped_in_turn(&store).await;
        release_for_metadata(&store, &earlier);
        let on_disk = store.stats().current_bytes;
        store.budget_bytes.store(on_disk - 1, Ordering::Release);

        store.trim_cold_to_budget();
        assert!(
            !store.cache_path(&earlier).exists(),
            "the released copy goes"
        );
        assert!(store.is_cached(&later), "the cached file stays");
        store.assert_budget_consistent();
    }

    #[tokio::test]
    async fn a_page_is_kept_beside_metadata_over_the_budget_while_memory_is_to_spare() {
        // A whole file mapped from local disk, its metadata counted past a budget of two entries,
        // the process with memory to spare.
        //  - a doc-id map page that fits the budget is still kept;
        //  - pages past the budget are refused.
        // This test pins that file metadata, which only memory pressure lets go, never starves the
        // page keeps: pages have a total of their own, as maps do.
        let (_dir, store) = store_with_budget(Some(2 * ENTRY_BYTES));
        let budget = store.heap_budget();
        budget.set_short_of_memory(false);
        let uri = SuperfileUri::new_v4();
        put_superfile(&store, &uri, tiny_superfile_bytes()).await;
        let (key, storage) = (uri.storage_path(), Arc::clone(&store.storage));
        store
            .reader_synchronous_with_storage(&uri, &key, storage)
            .await
            .expect("load");
        store.charge_heap(&uri, &cached_reader(&store, &uri), 3 * ENTRY_BYTES);

        let page = budget
            .try_reserve_page(ENTRY_BYTES)
            .expect("kept beside the metadata");
        assert!(
            budget.try_reserve_page(2 * ENTRY_BYTES).is_none(),
            "pages past the budget are refused"
        );
        drop(page);
        assert_eq!(
            budget.charged(),
            3 * ENTRY_BYTES,
            "the page's bytes came back"
        );
        assert_eq!(
            budget.pages.load(Ordering::Acquire),
            0,
            "and left the pages total"
        );

        // Kept maps take from the pages' room.
        let kept_map = budget
            .try_reserve_map(ENTRY_BYTES / 2)
            .expect("a map within its share");
        let room = 2 * ENTRY_BYTES - ENTRY_BYTES / 2;
        assert!(
            budget.try_reserve_page(room + 1).is_none(),
            "pages fit only what kept maps leave"
        );
        let page = budget.try_reserve_page(room).expect("what kept maps leave");
        drop((page, kept_map));
    }

    /// Budget, in entries, for the cases below: a small stand-in for a large table's budget.
    const CASE_BUDGET_ENTRIES: u64 = 8;

    /// The budget, in entries, of the test that walks during a statement: its step is two entries.
    const STEP_CASE_BUDGET_ENTRIES: u64 = 32;

    /// The budget, in bytes, of the planning-share test.
    const PLANNING_CASE_BUDGET: u64 = 100;

    /// A cache of its own counting against `budget_entries` entries' bytes, short of memory.
    fn store_of(budget_entries: u64) -> (TempDir, Arc<DiskCacheStore>) {
        store_with_budget(Some(budget_entries * ENTRY_BYTES))
    }

    /// `n` counted files in `store`, the first last used earliest.
    fn entries(store: &Arc<DiskCacheStore>, n: u64, first_stamp: u64) -> Vec<SuperfileUri> {
        (0..n)
            .map(|at| charged_entry(store, first_stamp + at))
            .collect()
    }

    /// Readers held for `uris`, as a running query holds them.
    fn hold(store: &DiskCacheStore, uris: &[SuperfileUri]) -> Vec<Arc<SuperfileReader>> {
        uris.iter().map(|uri| cached_reader(store, uri)).collect()
    }

    /// How many of `uris` are still cached.
    fn cached(store: &DiskCacheStore, uris: &[SuperfileUri]) -> usize {
        uris.iter().filter(|uri| store.is_cached(uri)).count()
    }

    #[test]
    fn an_unreadable_memory_reading_counts_as_room_to_spare() {
        // Readings of none, above and below the limit minus the budget.
        // This test pins that a reading that cannot be taken counts as room to spare, as the SQL
        // memory limit is off then too, and that the others count as short and not short.
        assert!(
            !leaves_too_little_room(None, 100, 25),
            "unreadable: room to spare"
        );
        assert!(
            leaves_too_little_room(Some(80), 100, 25),
            "above limit minus budget"
        );
        assert!(!leaves_too_little_room(Some(70), 100, 25), "below it");
    }

    #[test]
    fn with_nothing_held_the_pass_drops_the_oldest_down_to_the_budget() {
        // A big scan has ended: 30 unheld files over a budget of 8, none held.
        //  - what stays counted is the budget, the files used last.
        // This test pins that with nothing held the target is the whole budget.
        let (_dir, store) = store_of(CASE_BUDGET_ENTRIES);
        let uris = entries(&store, 30, 1);
        store.heap_budget().release_over_budget();
        assert_eq!(
            store.heap_budget().charged(),
            CASE_BUDGET_ENTRIES * ENTRY_BYTES
        );
        assert_eq!(cached(&store, &uris[22..]), 8, "the 8 used last stay");
    }

    #[test]
    fn with_held_files_over_the_budget_the_files_just_used_stay() {
        // A long scan holding 3x the budget while small statements end: 24 held and 6 unheld over a
        // budget of 8.
        //  - the unheld files kept are a quarter of the budget, the ones used last;
        //  - the held ones all stay.
        // This test pins the floor: neither every unheld file leaves, nor none does.
        let (_dir, store) = store_of(CASE_BUDGET_ENTRIES);
        let held_uris = entries(&store, 24, 1);
        let _scan = hold(&store, &held_uris);
        let unheld = entries(&store, 6, 100);
        store.heap_budget().release_over_budget();
        let floor = (CASE_BUDGET_ENTRIES / UNHELD_FLOOR_DIVISOR) as usize;
        assert_eq!(
            cached(&store, &unheld),
            floor,
            "a quarter of the budget stays"
        );
        assert!(
            unheld[6 - floor..].iter().all(|uri| store.is_cached(uri)),
            "the newest stay"
        );
        assert_eq!(cached(&store, &held_uris), 24, "held files stay");
    }

    /// A table's cached session holding readers, as a cached SQL context holds its files.
    struct HeldSession(Mutex<Vec<Arc<SuperfileReader>>>);

    impl CachedSessions for HeldSession {
        fn drop_cached_sessions(&self) {
            let readers = mem::take(&mut *self.0.lock().expect("session"));
            drop(readers);
        }
    }

    #[test]
    fn a_cached_session_holding_the_budget_is_dropped_and_its_files_go() {
        // A table's cached context holding 2x the budget on a table with no new commits: 16 files
        // held only by a registered session, over a budget of 8.
        //  - the pass drops the session;
        //  - then its files are unheld and go down to the budget, the ones used last staying.
        // This test pins that memory held between statements by a cached session can come back.
        let (_dir, store) = store_of(CASE_BUDGET_ENTRIES);
        let uris = entries(&store, 16, 1);
        let session: Arc<dyn CachedSessions> =
            Arc::new(HeldSession(Mutex::new(hold(&store, &uris))));
        store
            .heap_budget()
            .register_sessions(Arc::downgrade(&session));
        store.heap_budget().release_over_budget();
        assert_eq!(cached(&store, &uris), 8, "down to the budget");
        assert_eq!(cached(&store, &uris[8..]), 8, "the newest stay");
    }

    #[test]
    fn a_pass_during_a_statement_leaves_cached_sessions_alone() {
        // The same 16 files held only by a registered session, over a budget of 8, but the pass is
        // one a running scan asks for as it opens a file.
        //  - the session stays, and so do its files;
        //  - the next statement end drops the session, and the files go down to the budget.
        // This test pins that a scan opening files does not drop every table's cached session each
        // time it is due a pass.
        let (_dir, store) = store_of(CASE_BUDGET_ENTRIES);
        let uris = entries(&store, 16, 1);
        let session: Arc<dyn CachedSessions> =
            Arc::new(HeldSession(Mutex::new(hold(&store, &uris))));
        store
            .heap_budget()
            .register_sessions(Arc::downgrade(&session));
        store.heap_budget().release_over_budget_if_due();
        assert_eq!(cached(&store, &uris), 16, "held by the session still");
        store.heap_budget().release_over_budget();
        assert_eq!(cached(&store, &uris), 8, "the statement end drops it");
    }

    #[test]
    fn files_of_many_small_caches_go_oldest_first_down_to_the_budget() {
        // Many small tables each under budget: 4 caches of 3 files over a budget of 8, none held.
        //  - what stays counted is the budget, 8 of the 12 files.
        // This test pins that the pass works across every cache counted against one budget.
        let budget = HeapBudget::with_budget(Some(CASE_BUDGET_ENTRIES * ENTRY_BYTES));
        let mut stores = Vec::new();
        let mut uris = Vec::new();
        for _ in 0..4 {
            let (dir, store) = test_store();
            store.use_heap_budget(budget);
            uris.extend(entries(&store, 3, 1));
            stores.push((dir, store));
        }
        budget.release_over_budget();
        assert_eq!(budget.charged(), CASE_BUDGET_ENTRIES * ENTRY_BYTES);
        let left: usize = stores.iter().map(|(_, store)| cached(store, &uris)).sum();
        assert_eq!(left, 8);
    }

    #[test]
    fn a_pass_during_a_statement_walks_again_only_once_a_step_more_is_counted() {
        // A budget of 32 entries, so a step of two; 36 unheld entries, then one more at a time, as
        // a scan opens files while its earlier ones leave use.
        //  - the first pass during the statement walks and drops four;
        //  - one more counted is under a step: nothing is dropped;
        //  - a second one makes a step: the pass walks and drops down to the budget;
        //  - the statement end walks at once, and the next pass during a statement walks again.
        // This test pins that a scan opening thousands of files walks once per step, not per file.
        let (_dir, store) = store_of(STEP_CASE_BUDGET_ENTRIES);
        let budget = store.heap_budget();
        let budget_entries = STEP_CASE_BUDGET_ENTRIES as usize;
        let mut uris = entries(&store, STEP_CASE_BUDGET_ENTRIES + 4, 1);
        budget.release_over_budget_if_due();
        assert_eq!(cached(&store, &uris), budget_entries, "the first walk");
        uris.extend(entries(&store, 1, 100));
        budget.release_over_budget_if_due();
        assert_eq!(
            cached(&store, &uris),
            budget_entries + 1,
            "under a step: no walk"
        );
        uris.extend(entries(&store, 1, 101));
        budget.release_over_budget_if_due();
        assert_eq!(cached(&store, &uris), budget_entries, "a step more: walks");
        uris.extend(entries(&store, 1, 102));
        budget.release_over_budget();
        assert_eq!(
            cached(&store, &uris),
            budget_entries,
            "the statement end walks at once"
        );
        uris.extend(entries(&store, 1, 103));
        budget.release_over_budget_if_due();
        assert_eq!(
            cached(&store, &uris),
            budget_entries,
            "and the step starts over"
        );
    }

    #[test]
    fn the_planning_share_is_half_of_what_the_maps_share_leaves() {
        // A budget of 100 bytes: maps may take 50, so file metadata always keeps 50, and one
        // statement's planning may hold half of that. No budget, no share.
        // This test pins the share planning stops opening files at.
        let budget = HeapBudget::with_budget(Some(PLANNING_CASE_BUDGET));
        assert_eq!(budget.planning_share(), Some(PLANNING_CASE_BUDGET / 4));
        assert_eq!(HeapBudget::with_budget(None).planning_share(), None);
    }

    #[test]
    fn a_pass_already_running_makes_another_return_at_once() {
        // Five unheld files over a budget of one, while a pass is running and then after it ends.
        //  - while it runs, another statement end drops nothing;
        //  - after it, a pass drops files down to the budget.
        // This test pins that two statements ending together do not both drop files for the same
        // excess. Its deadline bounds the second pass returning, which only try-locks, so load
        // cannot slow it.
        let (_dir, store) = store_of(1);
        let uris = entries(&store, 5, 1);
        let budget = store.heap_budget();
        let running = budget.pass.lock().expect("pass");
        let (done, returned) = channel();
        thread::spawn(move || {
            budget.release_over_budget();
            let _ = done.send(());
        });
        assert!(
            returned.recv_timeout(PASS_DEADLINE).is_ok(),
            "another pass returns at once, not after the running one"
        );
        assert_eq!(cached(&store, &uris), 5, "the running pass decides");
        drop(running);
        budget.release_over_budget();
        assert_eq!(cached(&store, &uris), 1);
    }

    #[test]
    fn a_pass_counts_only_the_files_counted_against_its_own_budget() {
        // A cache whose files count against one budget, also registered with a second budget that
        // is over its own total.
        // This test pins that a budget never drops files another budget counts.
        let (_dir, store) = store_of(100);
        let uris = entries(&store, 3, 1);
        let other = HeapBudget::with_budget(Some(0));
        other.register(&store);
        let _over = other.reserve(ENTRY_BYTES);
        other.release_over_budget();
        assert_eq!(cached(&store, &uris), 3, "not this budget's files");
    }

    #[test]
    fn a_pass_frees_the_files_past_the_cap_with_its_own() {
        // Three unheld files under budget and a lazy cap of one.
        // This test pins that the cap's releases join the pass's one batch, so a busy freeing
        // thread sees one batch per pass, not one per cache.
        let (_dir, store) = store_of(100);
        let _uris = entries(&store, 3, 1);
        store.set_lazy_entry_cap(1);
        let released = store
            .heap_budget()
            .drop_unheld_over_target(100 * ENTRY_BYTES, true);
        assert_eq!(
            released.len(),
            2,
            "the two past the cap come back to the pass"
        );
    }

    /// Groups are kept within half of the budget even with memory to spare, the process counts
    /// as past the group line once they fill it, and a group let go gives its bytes back.
    #[test]
    fn groups_are_kept_within_their_cap() {
        let budget = HeapBudget::with_budget(Some(4_000));
        budget.set_short_of_memory(false);
        // A limit far above the budget: the line, 96,000, is never near.
        budget.set_memory_reading(100_000, 0);
        assert!(budget.keep_group(2_001).is_none(), "over the cap of 2,000");
        assert_eq!(budget.group_bytes(), 0, "a refused group is not counted");
        let first = budget.keep_group(1_500).expect("within the cap");
        assert!(!budget.past_group_line(), "room left in the cap");
        assert!(budget.keep_group(501).is_none(), "the cap would be passed");
        let second = budget.keep_group(500).expect("the cap's last bytes");
        assert_eq!(budget.group_bytes(), 2_000);
        assert!(budget.past_group_line(), "a full cap is past the line");
        drop(second);
        assert!(!budget.past_group_line(), "a group let go makes room");
        drop(first);
        assert_eq!(budget.group_bytes(), 0);
    }

    /// Runs past the group line are kept within a quarter of the budget, none
    /// over a tenth of that, and a run let go gives its bytes back.
    #[test]
    fn runs_are_kept_within_their_cap() {
        let budget = HeapBudget::with_budget(Some(4_000));
        budget.set_short_of_memory(false);
        assert!(budget.keep_run(101).is_none(), "over a tenth of the cap");
        let kept: Vec<RunCharge> = (0..10)
            .map(|_| budget.keep_run(100).expect("within the cap"))
            .collect();
        assert_eq!(budget.run_bytes(), 1_000);
        assert!(budget.keep_run(1).is_none(), "the cap is full");
        drop(kept);
        assert_eq!(budget.run_bytes(), 0);
        assert!(
            HeapBudget::with_budget(None).keep_run(1).is_none(),
            "no budget"
        );
    }

    /// A run is kept only while the process, with what was kept since the
    /// reading, stays within the group line plus the runs' cap: memory used
    /// elsewhere stops runs being kept.
    #[test]
    fn runs_stop_when_memory_reaches_the_line_plus_the_cap() {
        let budget = HeapBudget::with_budget(Some(4_000));
        budget.set_short_of_memory(false);
        // Line at 6,000, plus the cap of 1,000.
        budget.set_memory_reading(10_000, 6_950);
        assert!(budget.keep_run(100).is_none(), "near the limit");
        budget.set_memory_reading(10_000, 6_800);
        let first = budget.keep_run(100).expect("room for two");
        let second = budget.keep_run(100).expect("room for two");
        assert!(
            budget.keep_run(100).is_none(),
            "the two kept count on the reading"
        );
        drop((first, second));
    }
}
