// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! What the process keeps between queries only to save work: decoded columns and rows, fetched
//! postings, opened files. Each cache bounds itself, but a process has some of them once per open
//! table, so together they can fill it. When the process passes its SQL memory limit they give
//! memory back before a statement is refused.

use std::{
    sync::{Arc, Mutex, PoisonError, Weak},
    time::Instant,
};

/// A cache that can give back part of what it keeps.
pub(crate) trait KeptMemory: Send + Sync {
    /// The bytes it keeps.
    fn kept_bytes(&self) -> usize;
    /// When something in it was last kept or read; `None` if never.
    fn last_used(&self) -> Option<Instant>;
    /// Let its least recently used entries go until `bytes` are, or none are left. What a running
    /// query reads stays in memory until that query is done with it.
    fn release_oldest(&self, bytes: usize);
}

type Caches = Mutex<Vec<Weak<dyn KeptMemory>>>;

/// The process's caches. Weak, so a closed table's go with it.
static KEPT: Caches = Mutex::new(Vec::new());

/// Let `cache` be asked for memory from now on.
pub(crate) fn register_kept<C: KeptMemory + 'static>(cache: &Arc<C>) {
    let cache: Weak<C> = Arc::downgrade(cache);
    let mut caches = KEPT.lock().unwrap_or_else(PoisonError::into_inner);
    caches.retain(|cache| cache.strong_count() > 0);
    caches.push(cache);
}

/// Whether the process's caches together keep at least `needed` bytes.
pub(crate) fn kept_covers(needed: u64) -> bool {
    covers(&live(&KEPT), needed)
}

/// Let go of `needed + spare` bytes of what the process keeps, from the cache unused for longest
/// first. Lets nothing go, and returns `false`, when all of it together is less than `needed`.
pub(crate) fn release_kept(needed: u64, spare: u64) -> bool {
    release_from(live(&KEPT), needed, spare)
}

fn live(caches: &Caches) -> Vec<Arc<dyn KeptMemory>> {
    let caches = caches.lock().unwrap_or_else(PoisonError::into_inner);
    caches.iter().filter_map(Weak::upgrade).collect()
}

fn covers(caches: &[Arc<dyn KeptMemory>], needed: u64) -> bool {
    let kept: usize = caches.iter().map(|cache| cache.kept_bytes()).sum();
    kept as u64 >= needed
}

fn release_from(mut caches: Vec<Arc<dyn KeptMemory>>, needed: u64, spare: u64) -> bool {
    if !covers(&caches, needed) {
        return false;
    }
    let mut left = usize::try_from(needed.saturating_add(spare)).unwrap_or(usize::MAX);
    caches.sort_by_cached_key(|cache| cache.last_used());
    for cache in caches {
        if left == 0 {
            break;
        }
        let kept = cache.kept_bytes();
        cache.release_oldest(left);
        left = left.saturating_sub(kept.saturating_sub(cache.kept_bytes()));
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::supertable::query::scalar_cache::ByteLru;

    /// What each entry of a test cache counts as.
    const ENTRY: usize = 100;
    const ENTRY_BYTES: u64 = ENTRY as u64;

    /// A cache of keys `0..n`, `0` the least recently used.
    fn cache(n: usize) -> Arc<ByteLru<usize, ()>> {
        let cache = Arc::new(ByteLru::new(n * ENTRY));
        (0..n).for_each(|key| cache.insert(key, (), ENTRY));
        cache
    }

    fn kept(cache: &ByteLru<usize, ()>, n: usize) -> Vec<bool> {
        (0..n).map(|key| cache.get(&key).is_some()).collect()
    }

    #[test]
    fn the_cache_unused_for_longest_gives_back_first_and_its_oldest_entries() {
        let (read_again, idle) = (cache(2), cache(4));
        assert!(read_again.get(&0).is_some());
        let caches: Vec<Arc<dyn KeptMemory>> = vec![read_again.clone(), idle.clone()];
        assert!(release_from(caches.clone(), ENTRY_BYTES, ENTRY_BYTES));
        assert_eq!(kept(&idle, 4), [false, false, true, true]);
        assert!(read_again.get(&0).is_some());

        // More than the idle one keeps: the other makes up the rest, its oldest entry first.
        assert!(release_from(caches, 3 * ENTRY_BYTES, 0));
        assert_eq!(kept(&idle, 4), [false; 4]);
        assert_eq!(kept(&read_again, 2), [true, false]);
    }

    #[test]
    fn nothing_goes_when_all_of_it_would_not_be_enough() {
        let (one, two) = (cache(1), cache(2));
        let caches: Vec<Arc<dyn KeptMemory>> = vec![one.clone(), two.clone()];
        assert!(!release_from(caches.clone(), 3 * ENTRY_BYTES + 1, 0));
        assert_eq!((one.kept_bytes(), two.kept_bytes()), (ENTRY, 2 * ENTRY));
        // What is needed is covered; the spare past it takes what is there.
        assert!(release_from(caches, 3 * ENTRY_BYTES, u64::MAX));
        assert_eq!((one.kept_bytes(), two.kept_bytes()), (0, 0));
    }
}
