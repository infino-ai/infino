// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! What the process keeps between queries only to save work: decoded columns and rows, fetched
//! postings, opened files. Each cache bounds itself, but a process has some of them once per open
//! table, so together they can fill it. When the process passes its SQL memory limit they give
//! memory back before a statement is refused.

use std::{
    sync::{Arc, Mutex, PoisonError, Weak},
    time::{Duration, Instant},
};

use crate::memory::resident::let_go_since;

/// After a release the process did not shrink by at least `1 / PAID_DIVISOR` of, how long no
/// release is tried again, unless a stopped statement let memory go since: a running query still
/// holds what was let go, and letting more go would empty the caches for nothing. Longer than a
/// statement waits for room, so one wait never lets go twice for nothing.
const UNPAID_BACKOFF: Duration = Duration::from_secs(10);

/// A release paid off if the process shrank by at least this fraction of it.
const PAID_DIVISOR: u64 = 2;

/// When the last release that did not pay off was. On an allocator `purge_allocator` cannot purge
/// (the bindings on musl and macOS) a release rarely pays off, so at most one is tried per
/// [`UNPAID_BACKOFF`].
static UNPAID: Unpaid = Unpaid::new(UNPAID_BACKOFF);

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

/// Whether [`release_kept`] would let go of `needed` bytes now.
pub(crate) fn release_could_cover(needed: u64) -> bool {
    UNPAID.allows(let_go_since) && kept_covers(needed)
}

/// Let go of `needed + spare` bytes of what the process keeps, from the cache unused for longest
/// first, then ask `shrank` how far the process shrank. Lets nothing go, and returns `false`, when
/// all of it together is less than `needed`, or a release lately did not pay off.
pub(crate) fn release_kept(needed: u64, spare: u64, shrank: impl FnOnce() -> u64) -> bool {
    if !UNPAID.allows(let_go_since) {
        return false;
    }
    let Some(released) = release_from(live(&KEPT), needed, spare) else {
        return false;
    };
    UNPAID.note(released, shrank());
    true
}

/// The last release the process did not shrink by about as much as it let go.
struct Unpaid {
    at: Mutex<Option<Instant>>,
    backoff: Duration,
}

impl Unpaid {
    const fn new(backoff: Duration) -> Self {
        Self {
            at: Mutex::new(None),
            backoff,
        }
    }

    /// Whether a release may be tried: none unpaid in the last `backoff`, unless `let_go_since`
    /// says a stopped statement let memory go after it.
    fn allows(&self, let_go_since: impl Fn(Instant) -> bool) -> bool {
        let at = self.at.lock().unwrap_or_else(PoisonError::into_inner);
        at.is_none_or(|at| at.elapsed() >= self.backoff || let_go_since(at))
    }

    /// Note a release of `released` bytes after which the process shrank by `shrank`.
    fn note(&self, released: u64, shrank: u64) {
        let unpaid = shrank < released / PAID_DIVISOR;
        *self.at.lock().unwrap_or_else(PoisonError::into_inner) = unpaid.then(Instant::now);
    }
}

fn live(caches: &Caches) -> Vec<Arc<dyn KeptMemory>> {
    let caches = caches.lock().unwrap_or_else(PoisonError::into_inner);
    caches.iter().filter_map(Weak::upgrade).collect()
}

fn covers(caches: &[Arc<dyn KeptMemory>], needed: u64) -> bool {
    let kept: usize = caches.iter().map(|cache| cache.kept_bytes()).sum();
    kept as u64 >= needed
}

/// The bytes let go, or `None`, letting nothing go, when all of it is less than `needed`.
fn release_from(mut caches: Vec<Arc<dyn KeptMemory>>, needed: u64, spare: u64) -> Option<u64> {
    if !covers(&caches, needed) {
        return None;
    }
    let asked = usize::try_from(needed.saturating_add(spare)).unwrap_or(usize::MAX);
    let mut left = asked;
    caches.sort_by_cached_key(|cache| cache.last_used());
    for cache in caches {
        if left == 0 {
            break;
        }
        let kept = cache.kept_bytes();
        cache.release_oldest(left);
        left = left.saturating_sub(kept.saturating_sub(cache.kept_bytes()));
    }
    Some((asked - left) as u64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::supertable::query::scalar_cache::ByteLru;

    /// What each entry of a test cache counts as.
    const ENTRY: usize = 100;
    const ENTRY_BYTES: u64 = ENTRY as u64;
    /// What a release in the backoff tests let go.
    const RELEASED: u64 = 1000;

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
        assert_eq!(
            release_from(caches.clone(), ENTRY_BYTES, ENTRY_BYTES),
            Some(2 * ENTRY_BYTES)
        );
        assert_eq!(kept(&idle, 4), [false, false, true, true]);
        assert!(read_again.get(&0).is_some());

        // More than the idle one keeps: the other makes up the rest, its oldest entry first.
        assert_eq!(
            release_from(caches, 3 * ENTRY_BYTES, 0),
            Some(3 * ENTRY_BYTES)
        );
        assert_eq!(kept(&idle, 4), [false; 4]);
        assert_eq!(kept(&read_again, 2), [true, false]);
    }

    #[test]
    fn nothing_goes_when_all_of_it_would_not_be_enough() {
        let (one, two) = (cache(1), cache(2));
        let caches: Vec<Arc<dyn KeptMemory>> = vec![one.clone(), two.clone()];
        assert_eq!(release_from(caches.clone(), 3 * ENTRY_BYTES + 1, 0), None);
        assert_eq!((one.kept_bytes(), two.kept_bytes()), (ENTRY, 2 * ENTRY));
        // What is needed is covered; the spare past it takes what is there.
        assert_eq!(
            release_from(caches, 3 * ENTRY_BYTES, u64::MAX),
            Some(3 * ENTRY_BYTES)
        );
        assert_eq!((one.kept_bytes(), two.kept_bytes()), (0, 0));
    }

    #[test]
    fn a_release_the_process_did_not_shrink_by_holds_off_the_next() {
        let unpaid = Unpaid::new(UNPAID_BACKOFF);
        let never = |_: Instant| false;
        assert!(unpaid.allows(never), "no release yet");
        unpaid.note(RELEASED, RELEASED / PAID_DIVISOR - 1);
        assert!(!unpaid.allows(never), "a running query still holds it");
        assert!(
            unpaid.allows(|_| true),
            "a stopped statement let memory go since"
        );
        unpaid.note(RELEASED, RELEASED / PAID_DIVISOR);
        assert!(unpaid.allows(never), "the last one paid off");
        let over = Unpaid::new(Duration::ZERO);
        over.note(RELEASED, 0);
        assert!(over.allows(never), "the backoff is over");
    }
}
