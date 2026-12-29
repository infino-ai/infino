// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! In-memory reader cache.
//!
//! Holds every inserted superfile's bytes in RAM for the
//! supertable's lifetime. No eviction — total RAM is the sum of
//! every published superfile's bytes. Suitable for the in-memory
//! supertable shape; not for corpora that exceed the host's RAM
//! budget.
//!
//! ## Concurrency
//!
//! `RwLock<HashMap<...>>`. The `reader()` hot path takes a *read*
//! lock so a fan-out (rayon `par_iter` across N non-pruned
//! superfiles) can resolve all N URIs in parallel — readers never
//! serialize on each other. `insert()` takes a write lock; its
//! window is bounded by the in-flight `HashMap::entry +
//! or_insert` (the bytes parse runs outside both locks, in the
//! optimistic-then-recheck flow below).
//!
//! ## Idempotent insert
//!
//! `insert(uri, bytes)` is a no-op if the URI already exists —
//! superfiles are immutable, so the same URI always names the
//! same bytes (caller's contract). Re-inserting doesn't re-parse
//! the bytes or re-build the reader.

use std::{
    collections::HashMap,
    sync::{Arc, RwLock},
};

use bytes::Bytes;

use super::{
    ReaderCacheError, SuperfileReaderCache,
    disk::release_temp_file,
    kept_lazy::{KEPT_LAZY_MAX_BYTES, KeptLazyReaders},
};
use crate::{
    memory::{ConnectionMemoryBudget, Reclaim, register_kept},
    superfile::{
        SuperfileReader,
        fts::reader::kept_ranges::{KEPT_RANGES_MAX_BYTES, KeptRanges, KeptRangesHandle},
    },
    supertable::manifest::SuperfileUri,
};

/// Per-URI entry. Holds the raw bytes alongside the parsed reader
/// so `resident_bytes()` can attribute storage back to specific
/// URIs cheaply (without re-walking each `SuperfileReader`'s
/// internal state).
struct Entry {
    bytes: Bytes,
    reader: Arc<SuperfileReader>,
}

/// `RwLock<HashMap<SuperfileUri, Entry>>`-backed superfile store.
///
/// Cheap to clone *as `Arc<dyn SuperfileReaderCache>`* — but `Clone` is
/// not implemented directly because cloning the inner map (vs the
/// `Arc`) almost always indicates a bug. Wrap `Self` in `Arc` at
/// construction and pass that around instead.
pub struct InMemoryReaderCache {
    inner: RwLock<HashMap<SuperfileUri, Entry>>,
    /// The lazy readers the storage-only open of `superfile_reader_tiered`
    /// opened on this table, by superfile. A table with durable storage and
    /// no disk cache (every connection without `cache_dir`, the default)
    /// otherwise opened every superfile a query read anew: a footer read and
    /// parse, then on its first scan the page indexes, read and parsed for
    /// every column. A superfile never changes once written, so its reader,
    /// with what it parsed, serves every later query on the table.
    ///
    /// Kept here, beside the table's own reader cache, rather than for the
    /// process: each reader reads through the storage handle it was opened
    /// with, and the store belongs to one table handle, opened by one
    /// connection with that connection's storage. So a reader is only ever
    /// reused by the handle that opened it, and is dropped with it.
    ///
    /// Each reader is weighed by what it holds, which grows as queries load
    /// into it, and charged to the connection's memory budget once the
    /// table attached it (see [`KeptLazyReaders`]).
    kept_lazy: Arc<KeptLazyReaders>,
    /// The postings and positions the kept readers fetched, by file and byte range: a kept reader
    /// otherwise fetched each term's postings again for every query that asked for it. Bounded
    /// apart from the readers, so keeping a range never drops a reader, and charged to the same
    /// budget (see [`KeptRanges`]).
    kept_ranges: Arc<KeptRanges>,
}

impl InMemoryReaderCache {
    /// Empty store.
    pub fn new() -> Self {
        let kept_lazy = KeptLazyReaders::new(KEPT_LAZY_MAX_BYTES);
        let kept_ranges = Arc::new(KeptRanges::new(KEPT_RANGES_MAX_BYTES));
        register_kept(&kept_lazy);
        register_kept(&kept_ranges);
        Self {
            inner: RwLock::new(HashMap::new()),
            kept_lazy,
            kept_ranges,
        }
    }

    /// Number of superfiles currently registered. Read lock — does
    /// not serialize against concurrent `reader()` calls.
    pub fn n_superfiles(&self) -> usize {
        self.inner
            .read()
            .expect("InMemoryReaderCache rwlock poisoned")
            .len()
    }
}

impl Default for InMemoryReaderCache {
    fn default() -> Self {
        Self::new()
    }
}

impl SuperfileReaderCache for InMemoryReaderCache {
    fn reader(&self, uri: &SuperfileUri) -> Result<Arc<SuperfileReader>, ReaderCacheError> {
        let map = self
            .inner
            .read()
            .expect("InMemoryReaderCache rwlock poisoned");
        map.get(uri)
            .map(|entry| Arc::clone(&entry.reader))
            .ok_or(ReaderCacheError::NotFound { uri: *uri })
    }

    fn insert(&self, uri: SuperfileUri, bytes: Bytes) -> Result<(), ReaderCacheError> {
        // Bytes arrive here once published, and the store keeps them for the
        // table's life: the scratch file a build sealed them to has served
        // its purpose and is unlinked now, not when the table drops.
        release_temp_file(&bytes);
        // Optimistic read first — same-URI re-puts are the hot
        // path for the writer's idempotent-publish flow.
        {
            let map = self
                .inner
                .read()
                .expect("InMemoryReaderCache rwlock poisoned");
            if map.contains_key(&uri) {
                return Ok(());
            }
        }

        // Open + reader-build OUTSIDE both locks so concurrent
        // puts of different URIs don't serialize on the parse.
        let reader = SuperfileReader::open(bytes.clone())
            .map_err(|source| ReaderCacheError::OpenFailed { source })?;

        let mut map = self
            .inner
            .write()
            .expect("InMemoryReaderCache rwlock poisoned");
        // Re-check under the write lock — between the read above
        // and now, another caller may have raced the same URI in.
        // First-writer-wins; we drop our parsed reader on the
        // floor (cheap; just an Arc + the parsed Bytes view).
        map.entry(uri).or_insert(Entry {
            bytes,
            reader: Arc::new(reader),
        });
        Ok(())
    }

    fn resident_bytes(&self) -> usize {
        self.inner
            .read()
            .expect("InMemoryReaderCache rwlock poisoned")
            .values()
            .map(|e| e.bytes.len())
            .sum()
    }

    fn remove(&self, uri: &SuperfileUri) {
        self.inner
            .write()
            .expect("InMemoryReaderCache rwlock poisoned")
            .remove(uri);
        self.kept_lazy.remove(uri);
        self.kept_ranges.forget(uri);
    }

    fn lazy(&self, uri: &SuperfileUri) -> Option<Arc<SuperfileReader>> {
        self.kept_lazy.get(uri)
    }

    fn keep_lazy(
        &self,
        uri: SuperfileUri,
        reader: Arc<SuperfileReader>,
        keep_ranges: bool,
    ) -> Arc<SuperfileReader> {
        let kept = self.kept_lazy.keep(uri, reader);
        if keep_ranges {
            kept.keep_ranges_in(KeptRangesHandle::new(Arc::clone(&self.kept_ranges), uri));
        }
        kept
    }

    fn attach_memory_budget(&self, budget: &Arc<ConnectionMemoryBudget>) {
        self.kept_lazy.attach(budget);
        self.kept_ranges.attach(budget);
    }

    fn forget_query_data(&self) {
        self.kept_lazy.keep_only_metadata();
        self.kept_ranges.reclaim();
    }

    #[cfg(test)]
    fn query_data_bytes(&self) -> usize {
        self.kept_lazy
            .readers()
            .iter()
            .map(|reader| reader.query_data_bytes())
            .sum()
    }

    #[cfg(test)]
    fn kept_ranges_bytes(&self) -> usize {
        self.kept_ranges.bytes()
    }

    #[cfg(test)]
    fn kept_reader_addresses(&self) -> Vec<usize> {
        let mut addresses: Vec<usize> = self
            .kept_lazy
            .readers()
            .iter()
            .map(|reader| Arc::as_ptr(reader) as usize)
            .collect();
        addresses.sort_unstable();
        addresses
    }

    #[cfg(test)]
    fn kept_readers(&self) -> (usize, usize) {
        let readers = self.kept_lazy.readers();
        let bytes = readers.iter().map(|reader| reader.held_bytes()).sum();
        (readers.len(), bytes)
    }

    #[cfg(any(test, feature = "test-helpers"))]
    fn kept_lazy_bytes(&self) -> usize {
        self.kept_lazy.bytes() + self.kept_ranges.bytes()
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow_array::{LargeStringArray, RecordBatch};
    use arrow_schema::{Field, Schema};

    use super::*;
    use crate::{
        memory::KeptMemory,
        superfile::{
            LazyByteSource,
            builder::{BuilderOptions, SuperfileBuilder},
        },
        supertable::{
            query::read_ahead::fixture::Superfile, reader_cache::kept_lazy::SWEEP_PER_SHED,
        },
        test_helpers::{decimal128_id_field, decimal128_ids},
    };

    /// Build minimal valid superfile bytes (no FTS, no vectors —
    /// just the parquet body + KV metadata that
    /// `SuperfileReader::open` requires).
    fn minimal_superfile_bytes() -> Bytes {
        let schema: Arc<Schema> = Arc::new(Schema::new(vec![
            decimal128_id_field("doc_id"),
            Field::new("title", arrow_schema::DataType::LargeUtf8, false),
        ]));
        let opts = BuilderOptions::new(schema.clone(), "doc_id", vec![], vec![]);
        let mut b = SuperfileBuilder::new(opts).expect("new SuperfileBuilder");
        let ids = decimal128_ids(vec![1u64, 2, 3]);
        let title = LargeStringArray::from(vec!["a", "b", "c"]);
        let batch = RecordBatch::try_new(schema, vec![Arc::new(ids), Arc::new(title)])
            .expect("build RecordBatch");
        b.add_batch(&batch, &[]).expect("add_batch");
        Bytes::from(b.finish().expect("finish builder"))
    }

    fn fresh_uri() -> SuperfileUri {
        SuperfileUri::new_v4()
    }

    // ---- empty / round-trip -------------------------------------------

    #[test]
    fn new_store_is_empty() {
        let store = InMemoryReaderCache::new();
        assert_eq!(store.n_superfiles(), 0);
        assert_eq!(store.resident_bytes(), 0);
    }

    #[test]
    fn insert_then_reader_round_trips() {
        let store = InMemoryReaderCache::new();
        let bytes = minimal_superfile_bytes();
        let uri = fresh_uri();

        store
            .insert(uri, bytes.clone())
            .expect("insert should succeed");

        let r = store.reader(&uri).expect("reader should find uri");
        assert_eq!(r.n_docs(), 3, "minimal superfile carries 3 docs");
        assert_eq!(store.n_superfiles(), 1);
        assert_eq!(store.resident_bytes(), bytes.len());
    }

    #[test]
    fn reader_on_unknown_uri_returns_not_found() {
        let store = InMemoryReaderCache::new();
        let unknown = fresh_uri();
        let err = store.reader(&unknown).expect_err("expected error");
        match err {
            ReaderCacheError::NotFound { uri } => {
                assert_eq!(uri, unknown);
            }
            other => panic!("expected NotFound, got {:?}", other),
        }
    }

    #[test]
    fn insert_with_invalid_bytes_returns_open_failed() {
        let store = InMemoryReaderCache::new();
        let uri = fresh_uri();
        let garbage = Bytes::from(vec![0u8; 16]);
        let err = store.insert(uri, garbage).expect_err("expected error");
        assert!(matches!(err, ReaderCacheError::OpenFailed { .. }));
        // Failed put should leave the store empty.
        assert_eq!(store.n_superfiles(), 0);
        assert_eq!(store.resident_bytes(), 0);
        assert!(store.reader(&uri).is_err());
    }

    // ---- idempotent put ------------------------------------------------

    #[test]
    fn insert_is_idempotent_on_duplicate_uri() {
        let store = InMemoryReaderCache::new();
        let bytes = minimal_superfile_bytes();
        let uri = fresh_uri();

        store.insert(uri, bytes.clone()).expect("first insert");
        let bytes_after_first = store.resident_bytes();
        let r1 = store.reader(&uri).expect("first reader");

        // Second put with same URI: no-op semantics. Even if we
        // pass DIFFERENT bytes, the contract says same URI →
        // same bytes (caller invariant); the store doesn't
        // re-parse.
        store.insert(uri, bytes.clone()).expect("idempotent insert");
        let r2 = store.reader(&uri).expect("second reader");

        assert_eq!(store.n_superfiles(), 1, "still one superfile");
        assert_eq!(
            store.resident_bytes(),
            bytes_after_first,
            "byte accounting unchanged",
        );
        // Same Arc<SuperfileReader> on both reads — re-put didn't
        // replace the parsed reader.
        assert!(Arc::ptr_eq(&r1, &r2));
    }

    // ---- multi-superfile accounting --------------------------------------

    #[test]
    fn resident_bytes_sums_across_superfiles() {
        let store = InMemoryReaderCache::new();
        let bytes_a = minimal_superfile_bytes();
        let bytes_b = minimal_superfile_bytes();
        store
            .insert(fresh_uri(), bytes_a.clone())
            .expect("insert a");
        store
            .insert(fresh_uri(), bytes_b.clone())
            .expect("insert b");
        assert_eq!(store.n_superfiles(), 2);
        assert_eq!(store.resident_bytes(), bytes_a.len() + bytes_b.len());
    }

    // ---- reader Arc identity -------------------------------------------

    #[test]
    fn concurrent_reader_clones_share_arc() {
        // Two reader() calls for the same URI return Arcs to the
        // same underlying SuperfileReader.
        let store = InMemoryReaderCache::new();
        let uri = fresh_uri();
        store
            .insert(uri, minimal_superfile_bytes())
            .expect("insert");
        let a = store.reader(&uri).expect("a");
        let b = store.reader(&uri).expect("b");
        assert!(Arc::ptr_eq(&a, &b));
    }

    // ---- threading -----------------------------------------------------

    #[test]
    fn store_is_send_and_sync() {
        // Compile-time check that the trait + impl are both
        // Send + Sync, which is the contract that lets multiple
        // reader threads share `Arc<dyn SuperfileReaderCache>`.
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<InMemoryReaderCache>();
        assert_send_sync::<Arc<dyn SuperfileReaderCache>>();
    }

    #[test]
    fn concurrent_reads_after_put_succeed() {
        // Smoke test: pre-populate a few URIs, then spawn several
        // threads each doing many reader() lookups. Verify all
        // succeed and return Arcs that share the underlying
        // SuperfileReader per URI.
        use std::thread;

        let store: Arc<dyn SuperfileReaderCache> = Arc::new(InMemoryReaderCache::new());
        let bytes = minimal_superfile_bytes();
        let uris: Vec<SuperfileUri> = (0..4).map(|_| fresh_uri()).collect();
        for u in &uris {
            store.insert(*u, bytes.clone()).expect("insert");
        }

        let mut handles = Vec::new();
        for _ in 0..4 {
            let store = Arc::clone(&store);
            let uris = uris.clone();
            handles.push(thread::spawn(move || {
                for _ in 0..100 {
                    for u in &uris {
                        let r = store.reader(u).expect("reader");
                        assert_eq!(r.n_docs(), 3);
                    }
                }
            }));
        }
        for h in handles {
            h.join().expect("thread panicked");
        }
    }

    #[test]
    fn concurrent_puts_of_distinct_uris_all_succeed() {
        // Each put builds its parsed SuperfileReader OUTSIDE the
        // mutex; this test exercises that doesn't break under
        // concurrent puts.
        use std::thread;

        let store: Arc<dyn SuperfileReaderCache> = Arc::new(InMemoryReaderCache::new());
        let mut handles = Vec::new();
        let n_threads = 4;
        let n_per_thread = 4;
        for _ in 0..n_threads {
            let store = Arc::clone(&store);
            handles.push(thread::spawn(move || {
                for _ in 0..n_per_thread {
                    let uri = fresh_uri();
                    store
                        .insert(uri, minimal_superfile_bytes())
                        .expect("insert should succeed");
                }
            }));
        }
        for h in handles {
            h.join().expect("thread panicked");
        }
        // All puts should land — every UUID is unique.
        let store_concrete = InMemoryReaderCache::new();
        let _ = store_concrete; // just type-check
        // n_superfiles check via the trait.
        let n = (0..n_threads * n_per_thread).map(|_| ()).count();
        // We can't downcast Arc<dyn SuperfileReaderCache> easily; instead
        // verify resident_bytes is positive and grows
        // proportionally.
        let resident = store.resident_bytes();
        assert!(resident > 0);
        // Each superfile is the same size (minimal_superfile_bytes
        // is deterministic).
        let expected_per_seg = minimal_superfile_bytes().len();
        assert_eq!(resident, expected_per_seg * n);
    }

    #[test]
    fn concurrent_puts_of_same_uri_resolve_to_one_entry() {
        // Idempotent semantics under contention: if N threads
        // race the same URI in, exactly one entry lands and all
        // subsequent reader() calls see the same Arc.
        use std::thread;

        let store: Arc<dyn SuperfileReaderCache> = Arc::new(InMemoryReaderCache::new());
        let uri = fresh_uri();

        let mut handles = Vec::new();
        for _ in 0..8 {
            let store = Arc::clone(&store);
            handles.push(thread::spawn(move || {
                store
                    .insert(uri, minimal_superfile_bytes())
                    .expect("insert should succeed");
            }));
        }
        for h in handles {
            h.join().expect("thread panicked");
        }

        // Exactly one superfile in the store.
        assert_eq!(store.resident_bytes(), minimal_superfile_bytes().len());
        // All reads return the same Arc.
        let r1 = store.reader(&uri).expect("r1");
        let r2 = store.reader(&uri).expect("r2");
        assert!(Arc::ptr_eq(&r1, &r2));
    }

    // ---- kept lazy readers -------------------------------------------

    /// A configured budget that holds several readers (the enforced
    /// ceiling is 90% of it).
    const ROOMY_BUDGET_BYTES: u64 = 64 << 20;

    /// A configured budget too small for any reader's footer.
    const TINY_BUDGET_BYTES: u64 = 16;

    /// Readers loading unreported in the test of the budget's walk: more than a sweep looks at.
    const LOADING: usize = SWEEP_PER_SHED + 2;

    /// Readers kept up to the bound in the test of a keep's work.
    const KEPT: usize = 10_000;

    /// Keeps past the bound in that test.
    const MORE: usize = 100;

    /// A reader over the minimal superfile, as the storage-only tier would
    /// keep one.
    fn reader() -> Arc<SuperfileReader> {
        Arc::new(SuperfileReader::open(minimal_superfile_bytes()).expect("open"))
    }

    /// Bytes the kept-ranges tests keep for a file.
    const KEPT_RANGE_TEST_BYTES: usize = 100;

    /// Removing a file forgets the ranges its reader kept, and the table's ranges are charged to
    /// the budget it attaches.
    #[test]
    fn a_removed_file_forgets_its_ranges_and_kept_ranges_charge_the_budget() {
        let store = InMemoryReaderCache::new();
        let budget = ConnectionMemoryBudget::with_limit(ROOMY_BUDGET_BYTES);
        store.attach_memory_budget(&budget);
        let (kept_file, other_file) = (fresh_uri(), fresh_uri());
        store.keep_lazy(kept_file, reader(), true);
        let readers_only = store.kept_lazy_bytes();
        let used_before = budget.used();
        let range = 0..KEPT_RANGE_TEST_BYTES;
        let bytes = vec![1u8; KEPT_RANGE_TEST_BYTES];
        for file in [kept_file, other_file] {
            KeptRangesHandle::new(Arc::clone(&store.kept_ranges), file).insert(&range, &bytes);
        }
        let with_ranges = store.kept_lazy_bytes();
        assert!(with_ranges > readers_only, "the ranges are counted");
        assert_eq!(
            budget.used() - used_before,
            with_ranges - readers_only,
            "and charged to the attached budget"
        );
        store.remove(&kept_file);
        let other = KeptRangesHandle::new(Arc::clone(&store.kept_ranges), other_file);
        let removed = KeptRangesHandle::new(Arc::clone(&store.kept_ranges), kept_file);
        assert!(
            removed.get(&range).is_none(),
            "the removed file's range is forgotten"
        );
        assert!(other.get(&range).is_some(), "another file's range stays");
    }

    /// Kept readers are weighed by what they hold and bounded by bytes:
    /// past the bound the least recently used goes, and a hit makes a
    /// reader the newest. The first reader kept for a superfile wins.
    #[test]
    fn kept_readers_are_bounded_by_what_they_hold() {
        let (a, b, c) = (reader(), reader(), reader());
        let (ua, ub, uc) = (fresh_uri(), fresh_uri(), fresh_uri());
        let weight = a.held_bytes();
        assert!(weight > 0, "a reader holds at least its parsed footer");
        // Room for two of these readers, not three.
        let kept = KeptLazyReaders::new(weight * 2 + weight / 2);

        assert!(Arc::ptr_eq(&kept.keep(ua, Arc::clone(&a)), &a));
        // A racing open of the same superfile is handed the first reader.
        assert!(Arc::ptr_eq(&kept.keep(ua, reader()), &a));
        kept.keep(ub, Arc::clone(&b));
        assert_eq!(kept.len(), 2);
        assert_eq!(kept.bytes(), a.held_bytes() + b.held_bytes());

        // `a` is used again, so `b` is the least recently used when `c`
        // pushes the readers past the bound.
        assert!(kept.get(&ua).is_some());
        kept.keep(uc, Arc::clone(&c));
        assert!(kept.get(&ub).is_none(), "the least recently used goes");
        assert!(kept.get(&ua).is_some());
        assert!(kept.get(&uc).is_some());
        assert_eq!(kept.bytes(), a.held_bytes() + c.held_bytes());

        // A reader heavier than the whole bound is handed back, not kept.
        let small = KeptLazyReaders::new(weight / 2);
        assert!(Arc::ptr_eq(&small.keep(ua, Arc::clone(&a)), &a));
        assert_eq!(small.len(), 0);
        assert_eq!(small.bytes(), 0);
    }

    /// Memory asked of the kept readers comes from the least recently used
    /// first, and only as much as was asked.
    #[test]
    fn released_memory_comes_from_the_least_recently_used_readers() {
        let (a, b, c) = (reader(), reader(), reader());
        let (ua, ub, uc) = (fresh_uri(), fresh_uri(), fresh_uri());
        let weight = a.held_bytes();
        let kept = KeptLazyReaders::new(weight * 4);
        for (uri, reader) in [(ua, &a), (ub, &b), (uc, &c)] {
            kept.keep(uri, Arc::clone(reader));
        }
        // `a` is used again, so `b` is the least recently used.
        assert!(kept.get(&ua).is_some());
        kept.release_oldest(b.held_bytes());
        assert!(kept.get(&ub).is_none(), "the least recently used goes");
        assert!(kept.get(&ua).is_some() && kept.get(&uc).is_some());
        assert_eq!(kept.kept_bytes(), a.held_bytes() + c.held_bytes());
        kept.release_oldest(0);
        assert_eq!(kept.len(), 2, "nothing asked: nothing goes");
        kept.release_oldest(weight * 4);
        assert_eq!((kept.len(), kept.kept_bytes()), (0, 0), "all of it");
    }

    /// The kept readers are charged to the connection's budget once the
    /// table attaches it, are given back when they are dropped, and are all
    /// taken back when a reservation on the connection does not fit.
    #[test]
    fn kept_readers_charge_the_connection_budget_which_can_take_them_back() {
        let budget = ConnectionMemoryBudget::with_limit(ROOMY_BUDGET_BYTES);
        let kept = KeptLazyReaders::new(KEPT_LAZY_MAX_BYTES);
        let (ua, ub) = (fresh_uri(), fresh_uri());
        kept.keep(ua, reader());
        // Attaching moves what is already kept onto the budget.
        kept.attach(&budget);
        assert_eq!(budget.used(), kept.bytes());
        kept.keep(ub, reader());
        assert_eq!(kept.len(), 2);
        assert_eq!(budget.used(), kept.bytes());

        kept.remove(&ua);
        assert_eq!(kept.len(), 1);
        assert_eq!(
            budget.used(),
            kept.bytes(),
            "a dropped reader's charge comes back"
        );

        // A reservation that only fits once the readers are given back
        // takes them back.
        let limit = budget.limit().expect("bounded");
        let wanted = limit - budget.used() + 1;
        let held = budget
            .try_reserve(wanted)
            .expect("fits once the readers are reclaimed");
        assert_eq!(kept.len(), 0);
        assert_eq!(kept.bytes(), 0);
        assert_eq!(budget.used(), wanted);
        drop(held);
        assert_eq!(budget.used(), 0);
    }

    /// Load into `reader` what a table scan keeps of it: a scan footer of
    /// its own, as large as its parsed footer. Returns the bytes it adds.
    fn load_a_scan_footer(reader: &SuperfileReader) -> usize {
        let before = reader.held_bytes();
        reader
            .scan_footer(
                reader.parquet_metadata(),
                |footer| Ok::<_, ()>(Arc::new((*footer).clone())),
                || true,
            )
            .expect("derived");
        let added = reader.held_bytes() - before;
        assert!(added > 0, "a scan footer of its own adds to what it holds");
        added
    }

    /// What a query loads into a kept reader is weighed and charged as it
    /// lands, not when the reader is next handed out: the readers' bytes and
    /// the budget follow the load with no further open of the superfile.
    #[test]
    fn a_load_into_a_kept_reader_is_charged_as_it_lands() {
        let budget = ConnectionMemoryBudget::with_limit(ROOMY_BUDGET_BYTES);
        let kept = KeptLazyReaders::new(KEPT_LAZY_MAX_BYTES);
        kept.attach(&budget);
        let a = reader();
        assert!(Arc::ptr_eq(&kept.keep(fresh_uri(), Arc::clone(&a)), &a));
        let at_keep = kept.bytes();
        assert_eq!(budget.used(), at_keep);

        let added = load_a_scan_footer(&a);
        assert_eq!(kept.bytes(), at_keep + added);
        assert_eq!(kept.bytes(), a.held_bytes());
        assert_eq!(budget.used(), kept.bytes());
    }

    /// A load that takes the kept readers past their bound drops the least
    /// recently used as it lands.
    #[test]
    fn a_load_past_the_bound_drops_the_least_recently_used() {
        let (a, b) = (reader(), reader());
        let (ua, ub) = (fresh_uri(), fresh_uri());
        let weight = a.held_bytes();
        // Room for two of these readers as opened, not once one of them
        // holds a scan footer as large as its parsed one.
        let bound = weight * 2 + weight / 2;
        let budget = ConnectionMemoryBudget::with_limit(ROOMY_BUDGET_BYTES);
        let kept = KeptLazyReaders::new(bound);
        kept.attach(&budget);
        kept.keep(ua, Arc::clone(&a));
        kept.keep(ub, Arc::clone(&b));
        assert_eq!(kept.len(), 2);

        load_a_scan_footer(&b);
        assert!(a.held_bytes() + b.held_bytes() > bound);
        assert!(b.held_bytes() <= bound);
        assert_eq!(kept.len(), 1, "the load pushed the readers past the bound");
        assert_eq!(kept.bytes(), b.held_bytes(), "`a` went, `b` stayed");
        assert_eq!(budget.used(), kept.bytes());
        assert!(kept.get(&ua).is_none());
        assert!(Arc::ptr_eq(&kept.get(&ub).expect("kept"), &b));
    }

    /// A load into a reader no longer kept, because it was dropped or a
    /// later open replaced it, leaves the kept readers as they are: a query
    /// still holding a dropped reader does not bring it back.
    #[test]
    fn a_load_into_a_reader_no_longer_kept_is_not_charged() {
        let budget = ConnectionMemoryBudget::with_limit(ROOMY_BUDGET_BYTES);
        let kept = KeptLazyReaders::new(KEPT_LAZY_MAX_BYTES);
        kept.attach(&budget);
        let ua = fresh_uri();
        let (dropped, replacement) = (reader(), reader());
        kept.keep(ua, Arc::clone(&dropped));
        kept.remove(&ua);
        load_a_scan_footer(&dropped);
        assert_eq!(kept.len(), 0, "a dropped reader is not kept again");
        assert_eq!(kept.bytes(), 0);
        assert_eq!(budget.used(), 0);

        let replaced = reader();
        kept.keep(ua, Arc::clone(&replaced));
        kept.remove(&ua);
        kept.keep(ua, Arc::clone(&replacement));
        let weighed = kept.bytes();
        load_a_scan_footer(&replaced);
        assert_eq!(
            kept.bytes(),
            weighed,
            "a load into the replaced reader is not charged to its successor"
        );
        assert_eq!(budget.used(), weighed);
        assert!(Arc::ptr_eq(&kept.get(&ua).expect("kept"), &replacement));
    }

    /// A reader opened lazily over `source`, as the storage-only tier opens
    /// one, with what resolving hits' `_id`s loads into it: the id sidecar's
    /// directory, which describes the file, and the sidecar blocks' bounds,
    /// which a query read from the file's data.
    async fn loaded_lazy_reader(source: &Arc<Superfile>) -> Arc<SuperfileReader> {
        let reader = lazy_reader(source).await;
        load_id_blocks(&reader).await;
        reader
    }

    /// A reader opened lazily over `source` holding its file's metadata alone.
    async fn lazy_reader(source: &Arc<Superfile>) -> Arc<SuperfileReader> {
        let bytes: Arc<dyn LazyByteSource> = Arc::clone(source) as _;
        let reader = Arc::new(SuperfileReader::open_lazy(bytes).await.expect("open lazy"));
        reader.prewarm_id_directory().await;
        assert_eq!(reader.query_data_bytes(), 0, "the directory is metadata");
        reader
    }

    /// Load the id sidecar's block bounds into `reader`: query data.
    async fn load_id_blocks(reader: &SuperfileReader) {
        assert!(reader.id_blocks().await.is_some(), "the sidecar is packed");
        assert!(reader.query_data_bytes() > 0, "the bounds are query data");
    }

    /// Readers past the bound give up what queries loaded into them before
    /// any of them is dropped: the least recently used keeps its file's
    /// metadata, so a later read of the file opens nothing again.
    #[tokio::test]
    async fn past_the_bound_query_data_goes_before_a_reader() {
        // Two lazily opened readers holding the id sidecar's directory and
        // block bounds, kept under a bound that holds the older with its
        // metadata alone and the newer whole, not both whole:
        //  - both stay kept, the older replaced by one holding no query data,
        //    the newer kept as it was;
        //  - resolving a row's `_id` through the replacement gives the same id
        //    and reads at most the row's block: not the file's tail, which an
        //    open reads, nor the directory.
        // This test pins shedding query data first: the older reader used to
        // be dropped whole, so the next read of its file opened it again and
        // read its directory again before the block, round trips one after
        // another on every hot query of a table whose readers fill the bound.
        let bytes = minimal_superfile_bytes();
        let (older_source, newer_source) = (
            Superfile::new(bytes.clone(), false),
            Superfile::new(bytes, false),
        );
        let older = loaded_lazy_reader(&older_source).await;
        let newer = loaded_lazy_reader(&newer_source).await;
        let (uo, un) = (fresh_uri(), fresh_uri());
        let older_metadata = older.without_query_data().held_bytes();
        let kept = KeptLazyReaders::new(older_metadata + newer.held_bytes());
        kept.keep(uo, Arc::clone(&older));
        kept.keep(un, Arc::clone(&newer));

        assert_eq!(kept.len(), 2, "no reader is dropped");
        assert!(Arc::ptr_eq(&kept.get(&un).expect("kept"), &newer));
        let replacement = kept.get(&uo).expect("the older reader's file stays kept");
        assert!(!Arc::ptr_eq(&replacement, &older), "replaced");
        assert_eq!(replacement.query_data_bytes(), 0, "its query data went");
        assert_eq!(kept.bytes(), older_metadata + newer.held_bytes());

        let want = older
            .ids_from_sidecar_blocks(&[0], 0)
            .await
            .expect("read")
            .expect("served");
        older_source.clear();
        let got = replacement
            .ids_from_sidecar_blocks(&[0], 0)
            .await
            .expect("read")
            .expect("served");
        assert_eq!(&got, &want, "the same id");
        assert!(
            older_source.reads().len() <= 1,
            "the row's block at most: {:?}",
            older_source.reads()
        );
    }

    /// Past the bound, query data goes from the reader used least recently, wherever the data was
    /// loaded: a reader that loads after it is kept sheds before an older one used since.
    #[tokio::test]
    async fn past_the_bound_query_data_goes_by_last_use() {
        // Three readers, the second loading its bounds only once kept, the first used again
        // after. A bound that holds two whole and one with its metadata alone:
        //  - the second, now the least recently used holding query data, gives it up;
        //  - the first and third stay as they were, and no reader is dropped.
        let bytes = minimal_superfile_bytes();
        let sources = [(); 3].map(|()| Superfile::new(bytes.clone(), false));
        let first = loaded_lazy_reader(&sources[0]).await;
        let second = lazy_reader(&sources[1]).await;
        let third = loaded_lazy_reader(&sources[2]).await;
        let (whole, metadata) = (first.held_bytes(), first.without_query_data().held_bytes());
        let kept = KeptLazyReaders::new(2 * whole + metadata);
        let uris = [(); 3].map(|()| fresh_uri());
        kept.keep(uris[0], Arc::clone(&first));
        kept.keep(uris[1], Arc::clone(&second));
        assert!(kept.get(&uris[0]).is_some());
        load_id_blocks(&second).await;
        assert_eq!(kept.bytes(), 2 * whole, "the load is charged as it lands");
        kept.keep(uris[2], Arc::clone(&third));

        assert_eq!(kept.len(), 3, "no reader is dropped");
        let shed = kept.get(&uris[1]).expect("kept");
        assert!(!Arc::ptr_eq(&shed, &second), "the second gave up its data");
        assert_eq!(shed.query_data_bytes(), 0);
        assert!(Arc::ptr_eq(&kept.get(&uris[0]).expect("kept"), &first));
        assert!(Arc::ptr_eq(&kept.get(&uris[2]).expect("kept"), &third));
        assert_eq!(kept.bytes(), 2 * whole + metadata);
    }

    /// The readers holding query data stay tracked through a hit, a removal and a reclaim: past
    /// the bound, the least recently used of those still kept sheds its data.
    #[tokio::test]
    async fn readers_holding_data_stay_tracked_through_hits_removals_and_reclaims() {
        // Readers all holding query data, under a bound of three whole and one with its
        // metadata alone:
        //  - after a hit on the first and the second's removal, a fifth reader past the bound
        //    sheds the third's data, the least recently used still kept;
        //  - after a reclaim, the same holds for readers kept from empty.
        let bytes = minimal_superfile_bytes();
        let sources = [(); 5].map(|()| Superfile::new(bytes.clone(), false));
        let mut readers = Vec::new();
        for source in &sources {
            readers.push(loaded_lazy_reader(source).await);
        }
        let (whole, metadata) = (
            readers[0].held_bytes(),
            readers[0].without_query_data().held_bytes(),
        );
        let kept = KeptLazyReaders::new(3 * whole + metadata);
        for round in ["first", "after a reclaim"] {
            let uris = [(); 5].map(|()| fresh_uri());
            for (uri, reader) in uris.iter().zip(&readers).take(3) {
                kept.keep(*uri, Arc::clone(reader));
            }
            assert!(kept.get(&uris[0]).is_some());
            kept.remove(&uris[1]);
            kept.keep(uris[3], Arc::clone(&readers[3]));
            kept.keep(uris[4], Arc::clone(&readers[4]));

            assert_eq!(kept.len(), 4, "{round}: no reader is dropped");
            let shed = kept.get(&uris[2]).expect("kept");
            assert_eq!(
                shed.query_data_bytes(),
                0,
                "{round}: the third shed its data"
            );
            for i in [0, 3, 4] {
                let reader = kept.get(&uris[i]).expect("kept");
                assert!(
                    Arc::ptr_eq(&reader, &readers[i]),
                    "{round}: reader {i} as it was"
                );
            }
            assert_eq!(kept.bytes(), 3 * whole + metadata, "{round}");
            kept.reclaim();
            assert_eq!(
                (kept.len(), kept.bytes()),
                (0, 0),
                "{round}: all taken back"
            );
        }
    }

    /// Past the bound, query data a kept reader loaded without reporting it is shed too: here
    /// the reader reports its loads to another table's readers, which watched it first.
    #[tokio::test]
    async fn past_the_bound_a_load_not_reported_is_shed() {
        // Two readers, the newer loading its bounds unreported, then a third kept past a bound
        // of two readers and a half:
        //  - the load is not charged, so nothing knows the newer holds query data;
        //  - the keep still sheds it, and the newer stays kept with its metadata.
        let bytes = minimal_superfile_bytes();
        let sources = [(); 3].map(|()| Superfile::new(bytes.clone(), false));
        let older = lazy_reader(&sources[0]).await;
        let newer = lazy_reader(&sources[1]).await;
        let third = lazy_reader(&sources[2]).await;
        let whole = older.held_bytes();
        let elsewhere = KeptLazyReaders::new(KEPT_LAZY_MAX_BYTES);
        elsewhere.keep(fresh_uri(), Arc::clone(&newer));
        let kept = KeptLazyReaders::new(2 * whole + whole / 2);
        let (uo, un) = (fresh_uri(), fresh_uri());
        kept.keep(uo, Arc::clone(&older));
        kept.keep(un, Arc::clone(&newer));
        let before = kept.bytes();

        load_id_blocks(&newer).await;
        assert_eq!(kept.bytes(), before, "not reported here, so not charged");
        kept.keep(fresh_uri(), third);
        let shed = kept.get(&un).expect("the newer stays kept");
        assert!(!Arc::ptr_eq(&shed, &newer), "replaced");
        assert_eq!(shed.query_data_bytes(), 0, "its unreported data went");
    }

    /// The budget asking for memory back walks the kept readers oldest first, reported data or not.
    #[tokio::test]
    async fn the_budget_asking_for_memory_back_walks_the_readers_oldest_first() {
        // An older reader, then more readers loading unreported than a keep looks at. The
        // budget asks the readers for a byte:
        //  - with reported query data in the older, it gives that up, which is enough, so the
        //    newer keep theirs;
        //  - with none, every newer reader gives up what it never reported before the older is
        //    dropped whole.
        // This test pins that memory pressure sheds in last-use order, reaching every reader.
        let with_data = UnreportedLoads::after(true).await;
        let kept = &with_data.kept;
        kept.release_oldest(1);
        let shed = kept.get(&with_data.older.0).expect("the older stays kept");
        assert!(
            !Arc::ptr_eq(&shed, &with_data.older.1),
            "the older gave up its data"
        );
        for (uri, reader) in &with_data.loading {
            let same = kept.get(uri).expect("stays kept");
            assert!(Arc::ptr_eq(&same, reader), "the newer keep theirs");
        }

        let without = UnreportedLoads::after(false).await;
        let kept = &without.kept;
        kept.release_oldest(1);
        assert!(
            kept.get(&without.older.0).is_none(),
            "the older is dropped whole"
        );
        for (uri, reader) in &without.loading {
            let shed = kept.get(uri).expect("stays kept");
            assert!(!Arc::ptr_eq(&shed, reader), "replaced");
            assert_eq!(shed.query_data_bytes(), 0, "its unreported data went");
        }
    }

    /// Kept readers: an older one, then [`LOADING`] readers that loaded query data reported only
    /// to `elsewhere`, which watched them first.
    struct UnreportedLoads {
        kept: Arc<KeptLazyReaders>,
        older: (SuperfileUri, Arc<SuperfileReader>),
        loading: Vec<(SuperfileUri, Arc<SuperfileReader>)>,
        _elsewhere: Arc<KeptLazyReaders>,
    }

    impl UnreportedLoads {
        /// The older reader holds query data when `older_loaded`.
        async fn after(older_loaded: bool) -> Self {
            let bytes = minimal_superfile_bytes();
            let source = Superfile::new(bytes.clone(), false);
            let older = if older_loaded {
                loaded_lazy_reader(&source).await
            } else {
                lazy_reader(&source).await
            };
            let elsewhere = KeptLazyReaders::new(KEPT_LAZY_MAX_BYTES);
            let kept = KeptLazyReaders::new(KEPT_LAZY_MAX_BYTES);
            let uo = fresh_uri();
            kept.keep(uo, Arc::clone(&older));
            let mut loading = Vec::with_capacity(LOADING);
            for _ in 0..LOADING {
                let reader = lazy_reader(&Superfile::new(bytes.clone(), false)).await;
                elsewhere.keep(fresh_uri(), Arc::clone(&reader));
                let uri = fresh_uri();
                kept.keep(uri, Arc::clone(&reader));
                loading.push((uri, reader));
            }
            for (_, reader) in &loading {
                load_id_blocks(reader).await;
            }
            Self {
                kept,
                older: (uo, older),
                loading,
                _elsewhere: elsewhere,
            }
        }
    }

    /// A keep past the bound costs what it sheds: with [`KEPT`] readers holding no query data
    /// kept, each further keep drops the oldest after looking at a couple, not the rest.
    #[test]
    fn a_keep_past_the_bound_does_not_walk_the_kept_readers() {
        // One reader under every file, so the test holds one footer, not KEPT.
        let shared = reader();
        let weight = shared.held_bytes();
        let kept = KeptLazyReaders::new(KEPT * weight);
        let uris: Vec<SuperfileUri> = (0..KEPT + MORE).map(|_| fresh_uri()).collect();
        for uri in &uris[..KEPT] {
            kept.keep(*uri, Arc::clone(&shared));
        }
        assert_eq!(kept.len(), KEPT, "the bound holds them all");
        let before = kept.probes();
        for uri in &uris[KEPT..] {
            kept.keep(*uri, Arc::clone(&shared));
        }
        assert_eq!(kept.len(), KEPT, "each keep dropped one");
        assert!(kept.get(&uris[MORE - 1]).is_none(), "the oldest went");
        assert!(kept.get(&uris[MORE]).is_some());
        let probes = kept.probes() - before;
        assert!(
            probes <= SWEEP_PER_SHED * MORE,
            "{probes} readers looked at over {MORE} keeps: a few per keep"
        );
    }

    /// A reader the budget has no room for is handed back without being
    /// kept, so keeping never takes the connection past its budget.
    #[test]
    fn a_reader_the_budget_refuses_is_not_kept() {
        let budget = ConnectionMemoryBudget::with_limit(TINY_BUDGET_BYTES);
        let kept = KeptLazyReaders::new(KEPT_LAZY_MAX_BYTES);
        kept.attach(&budget);
        let a = reader();
        assert!(Arc::ptr_eq(&kept.keep(fresh_uri(), Arc::clone(&a)), &a));
        assert_eq!(kept.len(), 0);
        assert_eq!(budget.used(), 0);
    }

    /// A budget already past its limit, as memory granted without a check can take it, hands a
    /// reader back unkept instead of failing to keep it.
    #[test]
    fn a_reader_opened_past_the_limit_is_not_kept() {
        let budget = ConnectionMemoryBudget::with_limit(ROOMY_BUDGET_BYTES);
        let limit = budget.limit().expect("bounded");
        budget.grow_unchecked(limit + 1);
        let kept = KeptLazyReaders::new(KEPT_LAZY_MAX_BYTES);
        kept.attach(&budget);
        let a = reader();
        assert!(Arc::ptr_eq(&kept.keep(fresh_uri(), Arc::clone(&a)), &a));
        assert_eq!(kept.len(), 0);
        assert_eq!(budget.used(), limit + 1, "nothing charged for it");
        budget.release(limit + 1);
    }
}
