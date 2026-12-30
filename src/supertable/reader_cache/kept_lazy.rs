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
//! A reader is weighed when it is kept, again after each read that reports a
//! load into it ([`SuperfileReader::watch_loads`]), and again each time it is
//! handed out, so a query that loads a doc map into every superfile it reads is
//! charged for each map as it lands. Past the bound, or when the budget refuses
//! the charge, the least recently used readers first give up what queries
//! loaded into them from their files' data, keeping their files' metadata
//! ([`SuperfileReader::without_query_data`]), and only then are dropped whole.
//! A load a reader does not report counts from the reader's next weighing, and
//! until then nothing knows the reader holds it, so each weighing past the
//! bound also looks at the next [`SWEEP_PER_SHED`] readers in turn for such
//! data: a reader can be dropped whole while readers not yet looked at still
//! hold some. The budget asking for memory back walks the readers oldest first
//! until they let go of enough, and drops one whole only after looking at all
//! of them. The metadata is what saves a later read its round trips: a reader
//! dropped whole is opened again, its footer read again, before anything else
//! of the file can be read, while the data is what any query reading the file
//! reads anyway. A caller holding a reader keeps it, with what it loaded, alive
//! until it is done, and a load into a reader no longer kept does not keep it
//! again.

use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    mem,
    sync::{Arc, Mutex, PoisonError, Weak},
    time::Instant,
};

use crate::{
    memory::{ConnectionMemoryBudget, KeptMemory, Reclaim, Reservation},
    superfile::SuperfileReader,
    supertable::manifest::SuperfileUri,
};

/// Most bytes one table's kept readers hold, by
/// [`SuperfileReader::held_bytes`]. A reader stripped to what describes its
/// file (footer, page index, dictionary and id directories) holds a few
/// megabytes at a large file's scale: a gigabyte keeps that much for a few
/// hundred files, so a table of that many reads none of it again between
/// queries. What queries load past it goes first, and the connection's memory
/// budget still reclaims the readers under pressure.
pub(super) const KEPT_LAZY_MAX_BYTES: usize = 1 << 30;

/// How many kept readers each shed past the bound looks at for query data they never reported
/// ([`State::sweep_unreported`]): with N readers kept, a full round takes about N keeps, since each
/// keep also adds a reader at the end.
pub(super) const SWEEP_PER_SHED: usize = 2;

/// One table's kept lazy readers.
pub(super) struct KeptLazyReaders {
    /// Most bytes the readers hold together.
    max_bytes: usize,
    state: Mutex<State>,
}

#[derive(Default)]
struct State {
    /// The readers' holder, which a reader kept in place of another watches
    /// for loads ([`watch`]).
    holder: Weak<KeptLazyReaders>,
    readers: HashMap<SuperfileUri, Kept>,
    /// The kept readers by when each was last used, oldest first.
    recency: BTreeMap<u64, SuperfileUri>,
    /// The `recency` keys of the readers whose last weighing found query data in them, oldest
    /// first: what [`Self::drop_oldest_to`] sheds, without walking the readers holding none.
    holding_data: BTreeSet<u64>,
    /// The `recency` key [`Self::sweep_unreported`] looked at last.
    swept_to: u64,
    /// Ticks once per use; orders `recency`.
    clock: u64,
    /// Sum of the kept readers' weights.
    bytes: usize,
    /// When a reader was last kept or handed out.
    last_used: Option<Instant>,
    /// The budget the readers are charged to, once the table attached one.
    budget: Option<Arc<ConnectionMemoryBudget>>,
    /// Calls to [`Self::keep_metadata_of`] that found a reader, for a test of the work a keep does.
    #[cfg(test)]
    probes: usize,
}

/// What shedding the readers' memory let go of ([`State::drop_oldest_to`]),
/// held until the caller frees it.
#[derive(Default)]
struct LetGo {
    /// Readers replaced by ones holding only their files' metadata.
    replaced: Vec<Arc<SuperfileReader>>,
    /// Readers no longer kept.
    dropped: Vec<Kept>,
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
    pub(super) fn new(max_bytes: usize) -> Arc<Self> {
        Arc::new_cyclic(|holder| Self {
            max_bytes,
            state: Mutex::new(State {
                holder: holder.clone(),
                ..State::default()
            }),
        })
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
        // Empty for now: the weighing below grows it to the reader's weight, or drops the reader
        // when the budget refuses. A budget already past its limit, as memory it grants without
        // a check can take it, refuses even this, and the reader is handed back unkept.
        let charge = match state.budget.clone() {
            Some(budget) => match budget.try_reserve_without_reclaim(0) {
                Ok(charge) => Some(charge),
                Err(_) => return reader,
            },
            None => None,
        };
        let used = state.tick();
        state.recency.insert(used, uri);
        state.readers.insert(
            uri,
            Kept {
                reader: Arc::clone(&reader),
                bytes: 0,
                used,
                charge,
            },
        );
        state.reweigh(&uri, reader.held_bytes(), self.max_bytes);
        // Watched before the lock goes, so a racing open handed this reader reports its loads.
        if state.readers.contains_key(&uri) {
            watch(Arc::downgrade(self), uri, &reader);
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
    pub(super) fn keep_only_metadata(&self) {
        let uris: Vec<SuperfileUri> = self.state().readers.keys().copied().collect();
        for uri in uris {
            let replaced = self.state().keep_metadata_of(&uri);
            // The old reader drops outside the lock.
            drop(replaced);
        }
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

    /// Calls to `keep_metadata_of` that found a reader, so far.
    #[cfg(test)]
    pub(super) fn probes(&self) -> usize {
        self.state().probes
    }

    /// The bytes the kept readers weigh together.
    #[cfg(any(test, feature = "test-helpers"))]
    pub(super) fn bytes(&self) -> usize {
        self.state().bytes
    }
}

/// Weigh `reader`, kept for `uri` by `holder`, again after each load into it.
fn watch(holder: Weak<KeptLazyReaders>, uri: SuperfileUri, reader: &Arc<SuperfileReader>) {
    // Weak both ways: the reader must not keep its holder alive, nor the
    // listener the reader.
    let loaded_into = Arc::downgrade(reader);
    reader.watch_loads(Arc::new(move || {
        if let Some(holder) = holder.upgrade() {
            holder.loaded(&uri, &loaded_into);
        }
    }));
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
            if self.holding_data.remove(&kept.used) {
                self.holding_data.insert(used);
            }
            kept.used = used;
            self.recency.insert(used, *uri);
        }
    }

    /// Set `uri`'s weight to `bytes`, charging the difference to the budget,
    /// then shed the least recently used readers' memory until the readers
    /// fit `max_bytes` ([`Self::drop_oldest_to`]). A reader whose growth the
    /// budget refuses, or that alone outweighs the bound, keeps its file's
    /// metadata alone, or is dropped itself when that does not fit either.
    fn reweigh(&mut self, uri: &SuperfileUri, bytes: usize, max_bytes: usize) {
        if !self.readers.contains_key(uri) {
            return;
        }
        // The readers replaced below drop here, as a dropped one does.
        if !self.set_weight(uri, bytes) && self.keep_metadata_of(uri).is_none() {
            self.drop_reader(uri);
        }
        let outweighs = |state: &Self| {
            state
                .readers
                .get(uri)
                .is_some_and(|kept| kept.bytes > max_bytes)
        };
        if outweighs(self) {
            drop(self.keep_metadata_of(uri));
            if outweighs(self) {
                self.drop_reader(uri);
            }
        }
        self.note_query_data(uri);
        drop(self.drop_oldest_to(max_bytes));
    }

    /// Index `uri`'s reader in `holding_data` by whether it holds query data now.
    fn note_query_data(&mut self, uri: &SuperfileUri) {
        let Some(kept) = self.readers.get(uri) else {
            return;
        };
        if kept.reader.query_data_bytes() > 0 {
            self.holding_data.insert(kept.used);
        } else {
            self.holding_data.remove(&kept.used);
        }
    }

    /// Set `uri`'s weight to `bytes`, charging the difference to the budget.
    /// `false`, changing nothing, when the budget refuses the growth.
    fn set_weight(&mut self, uri: &SuperfileUri, bytes: usize) -> bool {
        let Some(kept) = self.readers.get_mut(uri) else {
            return true;
        };
        let before = kept.bytes;
        if bytes > before {
            if let Some(charge) = kept.charge.as_mut()
                && charge.try_grow_without_reclaim(bytes - before).is_err()
            {
                return false;
            }
        } else if let Some(charge) = kept.charge.as_mut() {
            charge.shrink(before - bytes);
        }
        kept.bytes = bytes;
        self.bytes = self.bytes - before + bytes;
        true
    }

    /// Keep, for `uri`, a reader of its file holding only the file's
    /// metadata ([`SuperfileReader::without_query_data`]) in place of the one
    /// kept, weighed again and watched for loads; when the budget refuses
    /// even that, the reader is dropped. Returns the replaced reader, for the
    /// caller to free; `None`, replacing nothing, when no reader is kept for
    /// `uri` or it holds nothing a query loaded from the file's data.
    fn keep_metadata_of(&mut self, uri: &SuperfileUri) -> Option<Arc<SuperfileReader>> {
        let kept = self.readers.get_mut(uri)?;
        #[cfg(test)]
        {
            self.probes += 1;
        }
        // It holds no query data once this returns.
        self.holding_data.remove(&kept.used);
        if kept.reader.query_data_bytes() == 0 {
            return None;
        }
        let fresh = Arc::new(kept.reader.without_query_data());
        let replaced = mem::replace(&mut kept.reader, Arc::clone(&fresh));
        if self.set_weight(uri, fresh.held_bytes()) {
            watch(self.holder.clone(), *uri, &fresh);
        } else {
            self.drop_reader(uri);
        }
        Some(replaced)
    }

    /// Shed the least recently used readers' memory until the readers weigh
    /// at most `target`: first what queries loaded into them from their
    /// files' data, oldest first, then, if that is not enough, the oldest
    /// readers whole. Hands back what it let go, to be freed outside the lock
    /// where the caller can.
    ///
    /// Only the readers in `holding_data` are looked at for query data, so a keep past the bound
    /// costs what it sheds, not a walk of every kept reader. Data loaded without a report
    /// ([`SuperfileReader::watch_loads`]) is in neither a weight nor `holding_data` until the
    /// reader is next weighed: [`Self::sweep_unreported`] looks for it first, so it goes even when
    /// shedding reported data alone gets the readers under `target`.
    fn drop_oldest_to(&mut self, target: usize) -> LetGo {
        let mut let_go = LetGo::default();
        if self.bytes > target {
            self.sweep_unreported(&mut let_go);
        }
        while self.bytes > target {
            let Some(&used) = self.holding_data.first() else {
                break;
            };
            let Some(&uri) = self.recency.get(&used) else {
                debug_assert!(false, "a reader holding data is not kept");
                self.holding_data.remove(&used);
                continue;
            };
            let_go.replaced.extend(self.keep_metadata_of(&uri));
        }
        self.drop_whole_to(target, &mut let_go);
        let_go
    }

    /// [`Self::drop_oldest_to`] for the budget asking for memory back: looks at the readers oldest
    /// first until they weigh at most `target`, reported data or not, and drops any whole only
    /// after looking at all of them.
    fn walk_oldest_to(&mut self, target: usize) -> LetGo {
        let mut let_go = LetGo::default();
        let oldest_first: Vec<SuperfileUri> = self.recency.values().copied().collect();
        for uri in oldest_first {
            if self.bytes <= target {
                break;
            }
            let_go.replaced.extend(self.keep_metadata_of(&uri));
        }
        self.drop_whole_to(target, &mut let_go);
        let_go
    }

    /// Drop the oldest readers whole until they weigh at most `target`.
    fn drop_whole_to(&mut self, target: usize, let_go: &mut LetGo) {
        while self.bytes > target {
            let Some(oldest) = self.recency.first_key_value().map(|(_, uri)| *uri) else {
                break;
            };
            let_go.dropped.extend(self.take_reader(&oldest));
        }
    }

    /// Look at the next [`SWEEP_PER_SHED`] kept readers after the last one looked at, in recency
    /// order and round again from the oldest, and shed the query data of those outside
    /// `holding_data`: a load a reader does not report leaves it out, and this is what sheds it.
    fn sweep_unreported(&mut self, let_go: &mut LetGo) {
        for _ in 0..SWEEP_PER_SHED {
            let next = self
                .recency
                .range(self.swept_to + 1..)
                .next()
                .or_else(|| self.recency.first_key_value());
            let Some((&used, &uri)) = next else {
                return;
            };
            self.swept_to = used;
            if !self.holding_data.contains(&used) {
                let_go.replaced.extend(self.keep_metadata_of(&uri));
            }
        }
    }

    /// Stop keeping `uri`'s reader, giving its charge back.
    fn drop_reader(&mut self, uri: &SuperfileUri) {
        drop(self.take_reader(uri));
    }

    fn take_reader(&mut self, uri: &SuperfileUri) -> Option<Kept> {
        let kept = self.readers.remove(uri)?;
        self.recency.remove(&kept.used);
        self.holding_data.remove(&kept.used);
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
            state.walk_oldest_to(target)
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
            state.holding_data.clear();
            state.bytes = 0;
            std::mem::take(&mut state.readers)
        };
        // Readers drop outside the lock.
        drop(dropped);
    }
}
