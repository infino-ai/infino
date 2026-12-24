// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! The postings, positions and term dictionaries a table's lazy readers
//! fetched, kept between queries.
//!
//! A table with durable storage and no disk cache keeps its lazy readers
//! between queries, and a kept reader keeps its norms, block tables and
//! doc-id map pages. It keeps no postings: a reader fetches each term's
//! postings for one query and lets them go, so the same count asked again
//! fetches every term from every file again; a phrase also reads the file's
//! term dictionary again. These are the ranges kept
//! instead, by file and byte range: a superfile never changes, so a kept
//! range is never stale.
//!
//! The ranges are bounded by bytes apart from the readers, so filling that
//! bound never drops a reader. They are charged to the connection's memory
//! budget, which can take them all back, and never bring it past
//! [`KEPT_RANGES_SHARE_PERCENT`] of its limit, so readers and queries keep the
//! rest. Past the bound the least recently used ranges go first; a range the
//! budget refuses is not kept. Each range is weighed with what keeping it
//! costs beyond its bytes, so many small ranges cannot hold more than the
//! bound in all.
//!
//! The bound is per table, beside the table's kept readers'. The default
//! connection budget only measures, so a process with many tables open holds
//! up to the bound for each unless its connection sets a limit.

use std::{
    collections::BTreeMap,
    fmt, mem,
    ops::Range,
    sync::{Arc, Mutex, MutexGuard, PoisonError, Weak},
    time::Instant,
};

use bytes::Bytes;

use crate::{
    memory::{ConnectionMemoryBudget, KeptMemory, Reclaim, Reservation},
    supertable::manifest::SuperfileUri,
};

/// Most bytes one table's kept ranges hold together.
pub(crate) const KEPT_RANGES_MAX_BYTES: usize = 256 << 20;

/// Most of the connection's memory budget, in percent, that keeping a range may bring it to:
/// half, so kept ranges never take the room its readers and queries need.
const KEPT_RANGES_SHARE_PERCENT: usize = 50;

/// Longest range kept: one term's postings longer than this would push out
/// many shorter ones that more queries share.
pub(crate) const KEPT_RANGE_MAX_BYTES: usize = 16 << 20;

/// What keeping a range costs beyond its bytes: its key twice (the map and
/// the recency order), its entry, its reservation and the copy's own
/// allocation. A rare term's postings are tens of bytes, so without it the
/// bound would let millions of entries hold several times the bound in all.
const KEPT_RANGE_ENTRY_BYTES: usize = 256;

/// One table's kept ranges.
pub(crate) struct KeptRanges {
    /// Most bytes the ranges hold together.
    max_bytes: usize,
    /// Longest range kept.
    max_range_bytes: usize,
    state: Mutex<State>,
}

/// Where a kept range came from: the file and its bytes in it. Ordered by
/// file first, so one file's ranges are one run of the map.
#[derive(Clone, Copy, Hash, Eq, PartialEq, Ord, PartialOrd, Debug)]
struct RangeKey {
    file: SuperfileUri,
    start: usize,
    end: usize,
}

impl RangeKey {
    /// The weight a range of `len` bytes is kept at: its bytes and what its
    /// entry costs ([`KEPT_RANGE_ENTRY_BYTES`]).
    fn weight(len: usize) -> usize {
        len + KEPT_RANGE_ENTRY_BYTES
    }
}

#[derive(Default)]
struct State {
    ranges: BTreeMap<RangeKey, Kept>,
    /// The kept ranges by when each was last used, oldest first.
    recency: BTreeMap<u64, RangeKey>,
    /// Ticks once per use; orders `recency`.
    clock: u64,
    /// Sum of the kept ranges' weights ([`RangeKey::weight`]).
    bytes: usize,
    /// When a range was last kept or read.
    last_used: Option<Instant>,
    /// The budget the ranges are charged to, once the table attached one.
    budget: Option<Arc<ConnectionMemoryBudget>>,
}

struct Kept {
    bytes: Bytes,
    /// Its key in `recency`.
    used: u64,
    /// Its weight, held against the budget; `None` without one.
    charge: Option<Reservation>,
}

impl KeptRanges {
    /// Ranges holding at most `max_bytes` together, none longer than
    /// [`KEPT_RANGE_MAX_BYTES`].
    pub(crate) fn new(max_bytes: usize) -> Self {
        Self::with_range_limit(max_bytes, KEPT_RANGE_MAX_BYTES)
    }

    /// Ranges holding at most `max_bytes` together, none longer than
    /// `max_range_bytes`.
    fn with_range_limit(max_bytes: usize, max_range_bytes: usize) -> Self {
        Self {
            max_bytes,
            max_range_bytes,
            state: Mutex::new(State::default()),
        }
    }

    fn state(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Charge the ranges to `budget` from now on, moving what they hold off
    /// any budget charged before, and let it take them back when a
    /// reservation does not fit.
    pub(crate) fn attach(self: &Arc<Self>, budget: &Arc<ConnectionMemoryBudget>) {
        {
            let mut state = self.state();
            if state
                .budget
                .as_ref()
                .is_some_and(|current| Arc::ptr_eq(current, budget))
            {
                return;
            }
            state.budget = Some(Arc::clone(budget));
            let keys: Vec<RangeKey> = state.ranges.keys().copied().collect();
            for key in keys {
                let kept = state.ranges.get_mut(&key).expect("listed above");
                kept.charge = None;
                match budget.try_reserve_within_share(
                    RangeKey::weight(kept.bytes.len()),
                    KEPT_RANGES_SHARE_PERCENT,
                ) {
                    Some(charge) => kept.charge = Some(charge),
                    None => drop(state.drop_range(&key)),
                }
            }
        }
        let holder: Weak<Self> = Arc::downgrade(self);
        budget.register_reclaim(holder);
    }

    /// The bytes kept for each of `keys`, in order, each found marked used: one lock for them
    /// all, so a read of many ranges costs one acquisition, not one per range.
    fn get_all(&self, keys: impl IntoIterator<Item = RangeKey>) -> Vec<Option<Bytes>> {
        let mut state = self.state();
        keys.into_iter()
            .map(|key| {
                let bytes = state.ranges.get(&key)?.bytes.clone();
                state.touch(&key);
                Some(bytes)
            })
            .collect()
    }

    /// Whether a range of `len` bytes is one these ranges would keep: not empty, not too long,
    /// and within the budget on its own.
    fn would_keep(&self, len: usize) -> bool {
        len > 0 && len <= self.max_range_bytes && RangeKey::weight(len) <= self.max_bytes
    }

    /// Keep a copy of each of `fetched`'s bytes, fetched for its key, unless it is empty, too
    /// long, or the budget refuses it. A copy, so a kept range never holds on to the larger read
    /// it was cut from. The budget is asked first, so a refused range is never copied, and the
    /// copies are made and the evicted ranges freed outside the lock, so neither stalls another
    /// query's lookup. The lock is taken twice for the whole batch, not per range: a file's
    /// read of many terms' postings would otherwise queue on it against every other file's.
    fn insert_all<'a>(&self, fetched: impl IntoIterator<Item = (RangeKey, &'a [u8])>) {
        let wanted: Vec<(RangeKey, &[u8])> = fetched
            .into_iter()
            .filter(|(_, bytes)| self.would_keep(bytes.len()))
            .collect();
        if wanted.is_empty() {
            return;
        }
        let (wanted, budget) = {
            let mut state = self.state();
            let wanted: Vec<(RangeKey, &[u8])> = wanted
                .into_iter()
                .filter(|(key, _)| match state.ranges.contains_key(key) {
                    true => {
                        state.touch(key);
                        false
                    }
                    false => true,
                })
                .collect();
            (wanted, state.budget.clone())
        };
        let mut copies = Vec::with_capacity(wanted.len());
        for (key, bytes) in wanted {
            let weight = RangeKey::weight(bytes.len());
            let charge = match &budget {
                Some(budget) => {
                    match budget.try_reserve_within_share(weight, KEPT_RANGES_SHARE_PERCENT) {
                        Some(charge) => Some(charge),
                        None => continue,
                    }
                }
                None => None,
            };
            copies.push((key, weight, Bytes::copy_from_slice(bytes), charge));
        }
        if copies.is_empty() {
            return;
        }
        let (evicted, raced) = {
            let mut state = self.state();
            let mut raced = Vec::new();
            for (key, weight, copy, charge) in copies {
                if state.ranges.contains_key(&key) {
                    state.touch(&key);
                    raced.push((copy, charge));
                    continue;
                }
                let used = state.tick();
                state.recency.insert(used, key);
                state.ranges.insert(
                    key,
                    Kept {
                        bytes: copy,
                        used,
                        charge,
                    },
                );
                state.bytes += weight;
            }
            (state.drop_oldest_to(self.max_bytes), raced)
        };
        drop((evicted, raced));
    }

    /// Stop keeping every range of `file`: one run of the map. A query still
    /// reading the file may keep a range of it again afterwards; the bytes are
    /// still right, as the file never changes, and the bound still holds.
    pub(crate) fn forget(&self, file: &SuperfileUri) {
        let first = RangeKey {
            file: *file,
            start: 0,
            end: 0,
        };
        let last = RangeKey {
            file: *file,
            start: usize::MAX,
            end: usize::MAX,
        };
        let dropped: Vec<Kept> = {
            let mut state = self.state();
            let keys: Vec<RangeKey> = state
                .ranges
                .range(first..=last)
                .map(|(key, _)| *key)
                .collect();
            keys.iter()
                .filter_map(|key| state.drop_range(key))
                .collect()
        };
        // Freed outside the lock.
        drop(dropped);
    }

    /// The bytes the kept ranges hold together.
    #[cfg(any(test, feature = "test-helpers"))]
    pub(crate) fn bytes(&self) -> usize {
        self.state().bytes
    }
}

impl fmt::Debug for KeptRanges {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let state = self.state();
        f.debug_struct("KeptRanges")
            .field("max_bytes", &self.max_bytes)
            .field("ranges", &state.ranges.len())
            .field("bytes", &state.bytes)
            .finish()
    }
}

impl State {
    fn tick(&mut self) -> u64 {
        self.clock += 1;
        self.last_used = Some(Instant::now());
        self.clock
    }

    /// Mark `key`'s range the most recently used.
    fn touch(&mut self, key: &RangeKey) {
        let used = self.tick();
        if let Some(kept) = self.ranges.get_mut(key) {
            self.recency.remove(&kept.used);
            kept.used = used;
            self.recency.insert(used, *key);
        }
    }

    /// Stop keeping `key`'s range, handing it back to be freed (its charge with it), outside the
    /// lock where the caller can.
    fn drop_range(&mut self, key: &RangeKey) -> Option<Kept> {
        let kept = self.ranges.remove(key)?;
        self.recency.remove(&kept.used);
        self.bytes -= RangeKey::weight(kept.bytes.len());
        Some(kept)
    }

    /// Stop keeping the least recently used ranges until the rest hold at most `target` bytes,
    /// handing them back as [`Self::drop_range`] does.
    fn drop_oldest_to(&mut self, target: usize) -> Vec<Kept> {
        let mut dropped = Vec::new();
        while self.bytes > target {
            let Some(oldest) = self.recency.first_key_value().map(|(_, key)| *key) else {
                break;
            };
            dropped.extend(self.drop_range(&oldest));
        }
        dropped
    }
}

impl KeptMemory for KeptRanges {
    fn kept_bytes(&self) -> usize {
        self.state().bytes
    }

    fn last_used(&self) -> Option<Instant> {
        self.state().last_used
    }

    fn release_oldest(&self, bytes: usize) {
        let dropped = {
            let mut state = self.state();
            let target = state.bytes.saturating_sub(bytes);
            state.drop_oldest_to(target)
        };
        // Freed outside the lock.
        drop(dropped);
    }
}

impl Reclaim for KeptRanges {
    /// Give back every kept range. A later query fetches what it needs again
    /// and keeps that.
    fn reclaim(&self) {
        let dropped = {
            let mut state = self.state();
            state.recency.clear();
            state.bytes = 0;
            mem::take(&mut state.ranges)
        };
        drop(dropped);
    }
}

/// One reader's way into its table's kept ranges: the ranges and the file
/// the reader reads.
#[derive(Clone, Debug)]
pub(crate) struct KeptRangesHandle {
    ranges: Arc<KeptRanges>,
    file: SuperfileUri,
}

impl KeptRangesHandle {
    /// `file`'s ranges in `ranges`.
    pub(crate) fn new(ranges: Arc<KeptRanges>, file: SuperfileUri) -> Self {
        Self { ranges, file }
    }

    /// Whether a range of `len` bytes is one the ranges would keep, so reading it ahead of its
    /// reader would leave it read.
    pub(crate) fn would_keep(&self, len: usize) -> bool {
        self.ranges.would_keep(len)
    }

    fn key(&self, range: &Range<usize>) -> RangeKey {
        RangeKey {
            file: self.file,
            start: range.start,
            end: range.end,
        }
    }

    /// The bytes kept for each of `ranges` of this file, in order.
    pub(crate) fn get_all(&self, ranges: &[Range<usize>]) -> Vec<Option<Bytes>> {
        self.ranges
            .get_all(ranges.iter().map(|range| self.key(range)))
    }

    /// Keep each of `fetched`'s bytes, fetched for its range of this file.
    pub(crate) fn insert_all<'a>(
        &self,
        fetched: impl IntoIterator<Item = (&'a Range<usize>, &'a [u8])>,
    ) {
        self.ranges.insert_all(
            fetched
                .into_iter()
                .map(|(range, bytes)| (self.key(range), bytes)),
        );
    }

    /// The bytes kept for `range` of this file.
    #[cfg(test)]
    pub(crate) fn get(&self, range: &Range<usize>) -> Option<Bytes> {
        self.get_all(std::slice::from_ref(range)).pop().flatten()
    }

    /// Keep `bytes`, fetched for `range` of this file.
    #[cfg(test)]
    pub(crate) fn insert(&self, range: &Range<usize>, bytes: &[u8]) {
        self.insert_all([(range, bytes)]);
    }
}

#[cfg(test)]
mod tests {
    use uuid::Uuid;

    use super::*;
    use crate::superfile::fts::{builder::FtsBuilder, reader::FtsReader};

    /// Documents in the resident-source test's blob.
    const RESIDENT_TEST_DOCS: u32 = 64;

    /// Every test range's length.
    const RANGE_BYTES: usize = 100;
    /// What one test range weighs kept.
    const RANGE_WEIGHT: usize = RANGE_BYTES + KEPT_RANGE_ENTRY_BYTES;
    /// Room for three of the test ranges.
    const ROOM_FOR_THREE: usize = 3 * RANGE_WEIGHT;
    /// A budget whose half (the most kept ranges may bring it to) holds exactly two test ranges,
    /// after the headroom a budget keeps back.
    const BUDGET_FOR_TWO: u64 = 4 * RANGE_WEIGHT as u64 * 10 / 9 + 1;
    /// A bound for the per-entry cost test: room for many one-byte ranges were entries free.
    const SMALL_BOUND: usize = 4096;
    /// One-byte ranges the per-entry cost test offers that bound.
    const TINY_RANGES: usize = 100;

    fn file(n: u128) -> SuperfileUri {
        SuperfileUri(Uuid::from_u128(n))
    }

    fn range(at: usize) -> Range<usize> {
        at * RANGE_BYTES..(at + 1) * RANGE_BYTES
    }

    fn bytes_for(fill: u8) -> Vec<u8> {
        vec![fill; RANGE_BYTES]
    }

    #[test]
    fn a_kept_range_is_served_for_its_file_and_range_only() {
        let kept = Arc::new(KeptRanges::new(ROOM_FOR_THREE));
        let one = KeptRangesHandle::new(Arc::clone(&kept), file(1));
        let two = KeptRangesHandle::new(Arc::clone(&kept), file(2));
        one.insert(&range(0), &bytes_for(1));
        assert_eq!(one.get(&range(0)).as_deref(), Some(&bytes_for(1)[..]));
        assert!(two.get(&range(0)).is_none(), "another file's range");
        assert!(one.get(&range(1)).is_none(), "another range of the file");
        assert!(
            one.get(&(0..RANGE_BYTES - 1)).is_none(),
            "a range that only overlaps"
        );
    }

    #[test]
    fn the_least_recently_used_range_goes_first() {
        let kept = Arc::new(KeptRanges::new(ROOM_FOR_THREE));
        let handle = KeptRangesHandle::new(Arc::clone(&kept), file(1));
        for at in 0..3 {
            handle.insert(&range(at), &bytes_for(at as u8));
        }
        // Range 0 is used again, so range 1 is now the oldest.
        assert!(handle.get(&range(0)).is_some());
        handle.insert(&range(3), &bytes_for(3));
        assert_eq!(kept.bytes(), ROOM_FOR_THREE);
        assert!(handle.get(&range(1)).is_none(), "the oldest went");
        for at in [0, 2, 3] {
            assert!(handle.get(&range(at)).is_some(), "range {at} stays");
        }
    }

    #[test]
    fn released_memory_comes_from_the_least_recently_used_ranges() {
        let kept = Arc::new(KeptRanges::new(ROOM_FOR_THREE));
        let handle = KeptRangesHandle::new(Arc::clone(&kept), file(1));
        for at in 0..3 {
            handle.insert(&range(at), &bytes_for(at as u8));
        }
        // Range 0 is used again, so range 1 is now the oldest.
        assert!(handle.get(&range(0)).is_some());
        kept.release_oldest(RANGE_WEIGHT);
        assert_eq!(kept.kept_bytes(), 2 * RANGE_WEIGHT);
        assert!(handle.get(&range(1)).is_none(), "the oldest went");
        for at in [0, 2] {
            assert!(handle.get(&range(at)).is_some(), "range {at} stays");
        }
        kept.release_oldest(0);
        assert_eq!(
            kept.kept_bytes(),
            2 * RANGE_WEIGHT,
            "nothing asked: nothing goes"
        );
        kept.release_oldest(ROOM_FOR_THREE);
        assert_eq!(
            kept.kept_bytes(),
            0,
            "asked for more than is kept: all of it"
        );
    }

    #[test]
    fn a_range_longer_than_the_limit_is_not_kept() {
        let kept = Arc::new(KeptRanges::with_range_limit(
            ROOM_FOR_THREE,
            RANGE_BYTES - 1,
        ));
        let handle = KeptRangesHandle::new(Arc::clone(&kept), file(1));
        handle.insert(&range(0), &bytes_for(1));
        assert!(handle.get(&range(0)).is_none());
        assert_eq!(kept.bytes(), 0);
    }

    #[test]
    fn a_kept_range_is_a_copy_of_what_was_fetched() {
        let kept = Arc::new(KeptRanges::new(ROOM_FOR_THREE));
        let handle = KeptRangesHandle::new(Arc::clone(&kept), file(1));
        let fetched = Bytes::from(vec![7u8; 4 * RANGE_BYTES]);
        let cut = fetched.slice(range(1));
        handle.insert(&range(1), &cut);
        let served = handle.get(&range(1)).expect("kept");
        assert_eq!(served, cut);
        assert_ne!(
            served.as_ptr(),
            cut.as_ptr(),
            "the kept bytes do not share the larger read"
        );
    }

    #[test]
    fn forgetting_a_file_drops_its_ranges_only() {
        let kept = Arc::new(KeptRanges::new(ROOM_FOR_THREE));
        let one = KeptRangesHandle::new(Arc::clone(&kept), file(1));
        let two = KeptRangesHandle::new(Arc::clone(&kept), file(2));
        one.insert(&range(0), &bytes_for(1));
        two.insert(&range(0), &bytes_for(2));
        kept.forget(&file(1));
        assert!(one.get(&range(0)).is_none());
        assert!(two.get(&range(0)).is_some());
        assert_eq!(kept.bytes(), RANGE_WEIGHT);
    }

    #[test]
    fn kept_ranges_charge_the_budget_which_can_take_them_back() {
        let budget = ConnectionMemoryBudget::with_limit(BUDGET_FOR_TWO);
        let kept = Arc::new(KeptRanges::new(ROOM_FOR_THREE));
        let handle = KeptRangesHandle::new(Arc::clone(&kept), file(1));
        handle.insert(&range(0), &bytes_for(0));
        // Attaching moves what is already kept onto the budget.
        kept.attach(&budget);
        assert_eq!(budget.used(), RANGE_WEIGHT);
        for at in 1..3 {
            handle.insert(&range(at), &bytes_for(at as u8));
        }
        assert_eq!(
            kept.bytes(),
            2 * RANGE_WEIGHT,
            "half the budget holds two ranges; the third is refused"
        );
        assert!(handle.get(&range(1)).is_some() && handle.get(&range(2)).is_none());
        assert_eq!(budget.used(), kept.bytes(), "every kept byte is charged");
        // A reservation that does not fit makes the budget take the ranges back.
        let wanted = budget.limit().expect("bounded") - budget.used() + 1;
        let held = budget
            .try_reserve(wanted)
            .expect("the kept ranges make room");
        assert_eq!(kept.bytes(), 0);
        assert_eq!(
            budget.used(),
            wanted,
            "every kept range's charge given back"
        );
        drop(held);
    }

    #[test]
    fn ranges_kept_after_a_reclaim_stay_within_the_bound() {
        let kept = Arc::new(KeptRanges::new(ROOM_FOR_THREE));
        let handle = KeptRangesHandle::new(Arc::clone(&kept), file(1));
        for at in 0..3 {
            handle.insert(&range(at), &bytes_for(at as u8));
        }
        kept.reclaim();
        for at in 3..7 {
            handle.insert(&range(at), &bytes_for(at as u8));
        }
        assert_eq!(
            kept.bytes(),
            ROOM_FOR_THREE,
            "the bound holds after a reclaim"
        );
        assert!(handle.get(&range(3)).is_none() && handle.get(&range(6)).is_some());
    }

    #[test]
    fn each_kept_range_weighs_more_than_its_bytes() {
        let kept = Arc::new(KeptRanges::new(SMALL_BOUND));
        let handle = KeptRangesHandle::new(Arc::clone(&kept), file(1));
        for at in 0..TINY_RANGES {
            handle.insert(&(at..at + 1), &[1]);
        }
        let held = (0..TINY_RANGES)
            .filter(|&at| handle.get(&(at..at + 1)).is_some())
            .count();
        assert!(
            held < TINY_RANGES,
            "{held} one-byte ranges in a {SMALL_BOUND}-byte bound: entries cost nothing"
        );
    }

    #[test]
    fn a_range_at_the_limit_is_kept_and_one_past_the_bound_evicts_nothing() {
        let kept = Arc::new(KeptRanges::with_range_limit(ROOM_FOR_THREE, RANGE_BYTES));
        let handle = KeptRangesHandle::new(Arc::clone(&kept), file(1));
        handle.insert(&range(0), &bytes_for(0));
        assert!(
            handle.get(&range(0)).is_some(),
            "a range of exactly the limit"
        );
        let small = Arc::new(KeptRanges::with_range_limit(RANGE_WEIGHT, ROOM_FOR_THREE));
        let small_handle = KeptRangesHandle::new(Arc::clone(&small), file(1));
        small_handle.insert(&range(0), &bytes_for(0));
        let past_the_bound = vec![1u8; 2 * RANGE_BYTES];
        small_handle.insert(&(0..past_the_bound.len()), &past_the_bound);
        assert!(
            small_handle.get(&range(0)).is_some(),
            "a range heavier than the whole bound is refused, evicting nothing"
        );
        assert_eq!(small.bytes(), RANGE_WEIGHT);
    }

    /// What the handle says it would keep is what an insert keeps: a range up to the limit, not
    /// an empty one, one past the limit, or one heavier than the whole bound.
    #[test]
    fn a_handle_would_keep_what_an_insert_keeps() {
        let kept = Arc::new(KeptRanges::with_range_limit(ROOM_FOR_THREE, RANGE_BYTES));
        let handle = KeptRangesHandle::new(Arc::clone(&kept), file(1));
        assert!(
            handle.would_keep(RANGE_BYTES),
            "a range of exactly the limit"
        );
        assert!(!handle.would_keep(0), "an empty range");
        assert!(!handle.would_keep(RANGE_BYTES + 1), "one past the limit");
        let small = Arc::new(KeptRanges::with_range_limit(RANGE_WEIGHT, ROOM_FOR_THREE));
        let small_handle = KeptRangesHandle::new(Arc::clone(&small), file(1));
        assert!(
            !small_handle.would_keep(2 * RANGE_BYTES),
            "a range heavier than the whole bound"
        );
    }

    /// One batch keeps what the same ranges kept one at a time would: a range already kept is
    /// served unchanged, each new one is kept, and past the bound the least recently used go,
    /// the batch's own earliest included.
    #[test]
    fn a_batch_keeps_what_one_at_a_time_would() {
        let kept = Arc::new(KeptRanges::new(ROOM_FOR_THREE));
        let handle = KeptRangesHandle::new(Arc::clone(&kept), file(1));
        handle.insert(&range(0), &bytes_for(0));
        let fresh: Vec<(Range<usize>, Vec<u8>)> = [(0, 9), (1, 1), (2, 2), (3, 3)]
            .into_iter()
            .map(|(at, fill)| (range(at), bytes_for(fill)))
            .collect();
        handle.insert_all(fresh.iter().map(|(range, bytes)| (range, &bytes[..])));
        let held = handle.get_all(&[range(0), range(1), range(2), range(3)]);
        assert!(held[0].is_none(), "the oldest went");
        assert!(held[1].is_some() && held[2].is_some() && held[3].is_some());
        assert_eq!(kept.bytes(), ROOM_FOR_THREE);
        handle.insert_all([(&range(3), &bytes_for(7)[..])]);
        assert_eq!(
            handle.get(&range(3)).as_deref(),
            Some(&bytes_for(3)[..]),
            "a kept range is served as first kept"
        );
    }

    #[test]
    fn an_empty_range_is_not_kept() {
        let kept = Arc::new(KeptRanges::new(ROOM_FOR_THREE));
        let handle = KeptRangesHandle::new(Arc::clone(&kept), file(1));
        handle.insert(&(RANGE_BYTES..RANGE_BYTES), &[]);
        assert!(handle.get(&(RANGE_BYTES..RANGE_BYTES)).is_none());
        assert_eq!(kept.bytes(), 0);
    }

    /// A range the reader's source already holds is served from it and not kept again.
    #[tokio::test]
    async fn a_range_the_source_holds_is_not_kept_again() {
        let mut builder = FtsBuilder::new();
        builder
            .register_column("body".into(), false)
            .expect("register");
        for doc in 0..RESIDENT_TEST_DOCS {
            builder
                .add_doc(0, doc, &format!("word{doc} shared"))
                .expect("add doc");
        }
        let blob = Bytes::from(builder.finish().expect("finish"));
        let json = r#"[{"name":"body","tokenizer":"standard","k1":1.2,"b":0.75}]"#;
        let reader = FtsReader::open(blob, json).expect("open");
        let kept = Arc::new(KeptRanges::new(ROOM_FOR_THREE));
        reader.keep_ranges_in(KeptRangesHandle::new(Arc::clone(&kept), file(1)));
        let dictionary = reader.dict_bytes_async().await.expect("dictionary");
        assert!(!dictionary.is_empty());
        assert_eq!(
            kept.bytes(),
            0,
            "a dictionary in memory is not kept a second time"
        );
    }
}
