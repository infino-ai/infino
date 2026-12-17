// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! The lazy readers a table keeps between queries.
//!
//! A table with durable storage and no disk cache (every connection without
//! `cache_dir`, the default) opens each superfile a query reads as a lazy
//! reader over range reads. Keeping that reader saves the next query the
//! footer read and parse, and on its first scan the page indexes. But a kept
//! reader also keeps what later reads loaded into it: the FTS doc-id map (4
//! bytes a document), the norms, the vector columns' norms, the range
//! directory. So the readers are weighed by what they hold
//! ([`SuperfileReader::held_bytes`]), bounded by bytes, and charged to the
//! connection's memory budget, which can take them all back.
//!
//! A reader is weighed when it is kept, again after each read that loads
//! something into it ([`SuperfileReader::watch_loads`]), and again each time
//! it is handed out, so a query that loads a doc map into every superfile it
//! reads is charged for each map as it lands. Past the bound, or when the
//! budget refuses the charge, the least recently used readers are dropped; a
//! caller holding one keeps it alive until it is done, and a load into a
//! dropped reader does not keep it again.

use std::{
    collections::{BTreeMap, HashMap},
    sync::{Arc, Mutex, PoisonError, Weak},
    time::Instant,
};

use crate::{
    memory::{ConnectionMemoryBudget, KeptMemory, Reclaim, Reservation},
    superfile::SuperfileReader,
    supertable::manifest::SuperfileUri,
};

/// Most bytes one table's kept readers hold, by
/// [`SuperfileReader::held_bytes`].
pub(super) const KEPT_LAZY_MAX_BYTES: usize = 256 << 20;

/// One table's kept lazy readers.
pub(super) struct KeptLazyReaders {
    /// Most bytes the readers hold together.
    max_bytes: usize,
    state: Mutex<State>,
}

#[derive(Default)]
struct State {
    readers: HashMap<SuperfileUri, Kept>,
    /// The kept readers by when each was last used, oldest first.
    recency: BTreeMap<u64, SuperfileUri>,
    /// Ticks once per use; orders `recency`.
    clock: u64,
    /// Sum of the kept readers' weights.
    bytes: usize,
    /// When a reader was last kept or handed out.
    last_used: Option<Instant>,
    /// The budget the readers are charged to, once the table attached one.
    budget: Option<Arc<ConnectionMemoryBudget>>,
}

struct Kept {
    reader: Arc<SuperfileReader>,
    /// What the reader held when last weighed.
    bytes: usize,
    /// Its key in `recency`.
    used: u64,
    /// Its weight, held against the budget; `None` without one.
    charge: Option<Reservation>,
}

impl KeptLazyReaders {
    /// Readers holding at most `max_bytes` together.
    pub(super) fn new(max_bytes: usize) -> Self {
        Self {
            max_bytes,
            state: Mutex::new(State::default()),
        }
    }

    fn state(&self) -> std::sync::MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Charge the readers to `budget` from now on, moving what they hold
    /// off any budget charged before, and let it take them back when a
    /// reservation does not fit.
    pub(super) fn attach(self: &Arc<Self>, budget: &Arc<ConnectionMemoryBudget>) {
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
            let uris: Vec<SuperfileUri> = state.readers.keys().copied().collect();
            for uri in uris {
                let kept = state.readers.get_mut(&uri).expect("listed above");
                kept.charge = None;
                match budget.try_reserve_without_reclaim(kept.bytes) {
                    Ok(charge) => kept.charge = Some(charge),
                    Err(_) => state.drop_reader(&uri),
                }
            }
        }
        let holder: Weak<Self> = Arc::downgrade(self);
        budget.register_reclaim(holder);
    }

    /// The reader kept for `uri`, weighed again and marked used.
    pub(super) fn get(&self, uri: &SuperfileUri) -> Option<Arc<SuperfileReader>> {
        let mut state = self.state();
        let reader = Arc::clone(&state.readers.get(uri)?.reader);
        state.touch(uri);
        state.reweigh(uri, reader.held_bytes(), self.max_bytes);
        Some(reader)
    }

    /// Keep `reader` for `uri` and return the reader kept for it: the first
    /// one kept wins, so opens racing on one superfile all share a reader.
    /// A reader that does not fit the bound or the budget is handed back
    /// without being kept.
    pub(super) fn keep(
        self: &Arc<Self>,
        uri: SuperfileUri,
        reader: Arc<SuperfileReader>,
    ) -> Arc<SuperfileReader> {
        let mut state = self.state();
        if let Some(kept) = state.readers.get(&uri) {
            let kept = Arc::clone(&kept.reader);
            state.touch(&uri);
            return kept;
        }
        let used = state.tick();
        state.recency.insert(used, uri);
        state.readers.insert(
            uri,
            Kept {
                reader: Arc::clone(&reader),
                bytes: 0,
                used,
                charge: None,
            },
        );
        if let Some(budget) = state.budget.clone() {
            // Empty for now: the weighing below grows it to the reader's
            // weight, or drops the reader when the budget refuses.
            let charge = budget
                .try_reserve_without_reclaim(0)
                .expect("an empty reservation always fits");
            state.readers.get_mut(&uri).expect("kept above").charge = Some(charge);
        }
        state.reweigh(&uri, reader.held_bytes(), self.max_bytes);
        if state.readers.contains_key(&uri) {
            drop(state);
            self.watch(uri, &reader);
        }
        reader
    }

    /// Weigh `uri`'s reader again after a read loaded something into it,
    /// without marking it used. A reader no longer kept for `uri` (dropped,
    /// or replaced by a later open) is left alone.
    fn loaded(&self, uri: &SuperfileUri, reader: &Weak<SuperfileReader>) {
        let mut state = self.state();
        let Some(kept) = state.readers.get(uri) else {
            return;
        };
        if !std::ptr::eq(Arc::as_ptr(&kept.reader), reader.as_ptr()) {
            return;
        }
        let bytes = kept.reader.held_bytes();
        state.reweigh(uri, bytes, self.max_bytes);
    }

    /// Swap every kept reader holding something a query loaded from its
    /// file's data for one holding only the file's metadata
    /// ([`SuperfileReader::without_query_data`]), weighed again, so nothing a
    /// query loaded into a reader reaches the next. A reader holding no such
    /// data, as after a query that never read its file, stays as it is. A
    /// caller still holding a replaced reader keeps it until it is done; its
    /// later loads land in it, not in the reader kept now.
    pub(super) fn keep_only_metadata(self: &Arc<Self>) {
        let uris: Vec<SuperfileUri> = self.state().readers.keys().copied().collect();
        for uri in uris {
            let (fresh, dropped) = {
                let mut state = self.state();
                let Some(kept) = state.readers.get_mut(&uri) else {
                    continue;
                };
                if kept.reader.query_data_bytes() == 0 {
                    continue;
                }
                let fresh = Arc::new(kept.reader.without_query_data());
                let dropped = std::mem::replace(&mut kept.reader, Arc::clone(&fresh));
                state.reweigh(&uri, fresh.held_bytes(), self.max_bytes);
                (fresh, dropped)
            };
            // The old reader drops outside the lock.
            drop(dropped);
            if self.state().readers.contains_key(&uri) {
                self.watch(uri, &fresh);
            }
        }
    }

    /// Weigh `reader`, kept for `uri`, again after each load into it.
    fn watch(self: &Arc<Self>, uri: SuperfileUri, reader: &Arc<SuperfileReader>) {
        // Weak both ways: the reader must not keep its holder alive, nor
        // the listener the reader.
        let holder = Arc::downgrade(self);
        let loaded_into = Arc::downgrade(reader);
        reader.watch_loads(Arc::new(move || {
            if let Some(holder) = holder.upgrade() {
                holder.loaded(&uri, &loaded_into);
            }
        }));
    }

    /// The kept readers, for a test that looks at what they hold.
    #[cfg(test)]
    pub(super) fn readers(&self) -> Vec<Arc<SuperfileReader>> {
        self.state()
            .readers
            .values()
            .map(|kept| Arc::clone(&kept.reader))
            .collect()
    }

    /// Drop the reader kept for `uri`, if any.
    pub(super) fn remove(&self, uri: &SuperfileUri) {
        self.state().drop_reader(uri);
    }

    /// How many readers are kept.
    #[cfg(test)]
    pub(super) fn len(&self) -> usize {
        self.state().readers.len()
    }

    /// The bytes the kept readers weigh together.
    #[cfg(any(test, feature = "test-helpers"))]
    pub(super) fn bytes(&self) -> usize {
        self.state().bytes
    }
}

impl State {
    fn tick(&mut self) -> u64 {
        self.clock += 1;
        self.last_used = Some(Instant::now());
        self.clock
    }

    /// Mark `uri`'s reader the most recently used.
    fn touch(&mut self, uri: &SuperfileUri) {
        let used = self.tick();
        if let Some(kept) = self.readers.get_mut(uri) {
            self.recency.remove(&kept.used);
            kept.used = used;
            self.recency.insert(used, *uri);
        }
    }

    /// Set `uri`'s weight to `bytes`, charging the difference to the budget,
    /// then drop the least recently used readers until the rest fit
    /// `max_bytes`. A reader that alone outweighs the bound, or whose growth
    /// the budget refuses, is dropped itself.
    fn reweigh(&mut self, uri: &SuperfileUri, bytes: usize, max_bytes: usize) {
        let Some(kept) = self.readers.get_mut(uri) else {
            return;
        };
        let before = kept.bytes;
        if bytes > before {
            if let Some(charge) = kept.charge.as_mut()
                && charge.try_grow_without_reclaim(bytes - before).is_err()
            {
                self.drop_reader(uri);
                return;
            }
        } else if let Some(charge) = kept.charge.as_mut() {
            charge.shrink(before - bytes);
        }
        kept.bytes = bytes;
        self.bytes = self.bytes - before + bytes;
        if bytes > max_bytes {
            self.drop_reader(uri);
            return;
        }
        drop(self.drop_oldest_to(max_bytes));
    }

    /// Stop keeping the least recently used readers until the rest weigh at most `target`, handing
    /// them back to be freed, outside the lock where the caller can.
    fn drop_oldest_to(&mut self, target: usize) -> Vec<Kept> {
        let mut dropped = Vec::new();
        while self.bytes > target {
            let Some(oldest) = self.recency.first_key_value().map(|(_, uri)| *uri) else {
                break;
            };
            dropped.extend(self.take_reader(&oldest));
        }
        dropped
    }

    /// Stop keeping `uri`'s reader, giving its charge back.
    fn drop_reader(&mut self, uri: &SuperfileUri) {
        drop(self.take_reader(uri));
    }

    fn take_reader(&mut self, uri: &SuperfileUri) -> Option<Kept> {
        let kept = self.readers.remove(uri)?;
        self.recency.remove(&kept.used);
        self.bytes -= kept.bytes;
        Some(kept)
    }
}

impl KeptMemory for KeptLazyReaders {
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

impl Reclaim for KeptLazyReaders {
    /// Give back every kept reader. A later open of a superfile opens it
    /// again and keeps that one.
    fn reclaim(&self) {
        let dropped = {
            let mut state = self.state();
            state.recency.clear();
            state.bytes = 0;
            std::mem::take(&mut state.readers)
        };
        // Readers drop outside the lock.
        drop(dropped);
    }
}
