// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! Tiered superfile-bytes lookup.
//!
//! [`superfile_reader`] is the single accessor the query paths
//! (`bm25_search`, `vector_search`, `query_sql`) use to turn a
//! `SuperfileUri` into an `Arc<SuperfileReader>`. The policy:
//!
//!   1. **In-memory tier first.** If `store.reader(uri)`
//!      succeeds — i.e., this process's writer recently
//!      published the superfile and the bytes are still in
//!      `InMemoryReaderCache` — return that reader. Fast
//!      path; no syscalls.
//!   2. **Disk cache fallback.** Miss in the in-memory tier
//!      AND a `DiskCacheStore` is attached →
//!      `DiskCacheStore::open_for_query(uri, ...)` (`await`ed directly).
//!      The cache itself handles cold-fetch from object
//!      storage, pwrite to the local cache directory, and
//!      mmap. A lazy open past the budget is kept as a lazy
//!      entry that charges only the blocks it reads; a
//!      whole-file fetch that cannot be admitted (larger than
//!      the whole budget) degrades to an uncached range-only
//!      reader, so a budget miss never fails the query.
//!   3. **No cache.** Miss in the in-memory tier and no
//!      cache attached → surface the in-memory tier's
//!      `ReaderCacheError::NotFound`. The in-process-only
//!      path; supports callers without storage attached.
//!
//! The accessor is `async`: the query paths
//! (`SupertableReader::vector_search` / `bm25_search` /
//! `query_sql`) are themselves async and run on the owning
//! tokio runtime, so the cold object-store fetch the cache
//! issues is driven by that runtime's reactor — no sync
//! bridge, no throwaway `current_thread` runtime, and
//! object-store retries fire correctly.

use std::{
    error::Error,
    io,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
};

use tracing::Span;

use crate::{
    storage::StorageProvider,
    superfile::{
        LazyByteSource, PrefetchedSource, ReadError,
        reader::{DEFAULT_TAIL_SPECULATIVE_BYTES, SuperfileReader, Vectors},
    },
    supertable::{
        lazy_source::StorageRangeSource,
        manifest::{SubsectionOffsets, SuperfileUri},
        reader_cache::{
            DiskCacheStore, OpenTier, ReadIntent, ReaderCacheError, SuperfileReaderCache,
            disk::{DiskCacheError, open_batch_overlay},
        },
    },
};

/// Look up `uri`'s `SuperfileReader`, preferring the in-
/// memory tier and falling back to the disk cache when
/// configured. See the module-level docs for the precise
/// policy.
///
/// `storage_key` is the object key the bytes live at (the manifest entry's
/// `storage_path()`); [`DiskCacheStore::open_for_query`] says why it travels
/// beside `uri`.
///
/// `offsets` is an optional pre-known layout hint
/// pulled from the manifest's [`SubsectionOffsets`]. When `Some`
/// the disk-cache cold-fetch path fires the parquet-footer,
/// vector subsection, and FTS subsection GETs **in parallel**
/// (1 RTT cold open) instead of doing the parquet footer first
/// and the subsection fetches second (2 RTTs). `None` falls back
/// to the 2-RTT path — same shape, slower.
///
/// `intent` is the read policy; see [`ReadIntent`].
pub async fn superfile_reader(
    store: &Arc<dyn SuperfileReaderCache>,
    disk_cache: Option<&Arc<DiskCacheStore>>,
    storage: Option<&Arc<dyn StorageProvider>>,
    uri: &SuperfileUri,
    storage_key: &str,
    offsets: Option<&SubsectionOffsets>,
    intent: ReadIntent,
) -> Result<Arc<SuperfileReader>, ReaderCacheError> {
    superfile_reader_tiered(
        store,
        disk_cache,
        storage,
        uri,
        storage_key,
        offsets,
        intent,
    )
    .await
    .map(|(reader, _)| reader)
}

/// [`superfile_reader`], also saying which tier served the file: the
/// in-memory tier is [`OpenTier::Memory`], the disk cache reports its own
/// walk, and the storage-only fallback opens a lazy reader over range reads
/// of the object, [`OpenTier::Source`], or reuses one it opened before on
/// this table, [`OpenTier::Lazy`]. For a scan that counts where its files
/// came from.
pub async fn superfile_reader_tiered(
    store: &Arc<dyn SuperfileReaderCache>,
    disk_cache: Option<&Arc<DiskCacheStore>>,
    storage: Option<&Arc<dyn StorageProvider>>,
    uri: &SuperfileUri,
    storage_key: &str,
    offsets: Option<&SubsectionOffsets>,
    intent: ReadIntent,
) -> Result<(Arc<SuperfileReader>, OpenTier), ReaderCacheError> {
    let file = (uri, storage_key, offsets);
    open_tiered(store, disk_cache, storage, file, intent, Vectors::Open).await
}

/// [`superfile_reader_tiered`] for a caller that reads only rows. The reader's
/// vector index may be unopened: opening it reads a header per cell, spread
/// over the whole vector blob, and a read of rows uses none of it.
pub(crate) async fn superfile_rows_tiered(
    store: &Arc<dyn SuperfileReaderCache>,
    disk_cache: Option<&Arc<DiskCacheStore>>,
    storage: Option<&Arc<dyn StorageProvider>>,
    uri: &SuperfileUri,
    storage_key: &str,
    offsets: Option<&SubsectionOffsets>,
    intent: ReadIntent,
) -> Result<(Arc<SuperfileReader>, OpenTier), ReaderCacheError> {
    let file = (uri, storage_key, offsets);
    open_tiered(store, disk_cache, storage, file, intent, Vectors::Skip).await
}

/// The walk behind both. With [`Vectors::Open`] the reader's vector index is
/// open: a miss opens it with the file, and a file held for its rows alone
/// opens it now.
async fn open_tiered(
    store: &Arc<dyn SuperfileReaderCache>,
    disk_cache: Option<&Arc<DiskCacheStore>>,
    storage: Option<&Arc<dyn StorageProvider>>,
    (uri, storage_key, offsets): (&SuperfileUri, &str, Option<&SubsectionOffsets>),
    intent: ReadIntent,
    vectors: Vectors,
) -> Result<(Arc<SuperfileReader>, OpenTier), ReaderCacheError> {
    let held = |reader: Arc<SuperfileReader>, tier| async move {
        if vectors == Vectors::Open {
            reader
                .open_vectors()
                .await
                .map_err(|source| ReaderCacheError::OpenFailed { source })?;
        }
        Ok((reader, tier))
    };
    // 1. In-memory tier.
    match store.reader(uri) {
        Ok(r) => return held(r, OpenTier::Memory).await,
        Err(ReaderCacheError::NotFound { .. }) => {
            // Fall through to the cache.
        }
        Err(other) => return Err(other),
    }

    // 2. Disk cache, when attached. It streams uncached when it cannot admit
    //    the file, so a budget miss never fails here.
    if let Some(cache) = disk_cache {
        let opened = match vectors {
            Vectors::Open => {
                cache
                    .open_for_query_tiered(uri, storage_key, offsets, storage, intent)
                    .await
            }
            Vectors::Skip => {
                cache
                    .open_rows_tiered(uri, storage_key, offsets, storage, intent)
                    .await
            }
        };
        return opened.map_err(cache_open_failed);
    }

    // 3. Storage-only fallback, for handles configured with durable storage
    // but no disk cache: every connection without a `cache_dir`, which is
    // the default. A lazy reader over range reads of the object: a query
    // then fetches the footer and the row groups it touches, and the scan's
    // read-ahead batches the rest. Fetching the whole object here cost a
    // one-hour query over a 1 GiB superfile the whole gigabyte, and a scan
    // over many files that many gigabytes resident at once.
    if let Some(storage) = storage {
        // A reader this table opened before is reused, with the footer and
        // page indexes it parsed. `store` keeps it (see
        // `SuperfileReaderCache::keep_lazy`): it belongs to the table handle
        // `storage` does, so the reader reads through the caller's own
        // storage handle.
        if let Some(reader) = store.lazy(uri) {
            return held(reader, OpenTier::Lazy).await;
        }
        let source: Arc<dyn LazyByteSource> = match offsets {
            // The manifest entry says how big the object is and carries its
            // open batch, or what to fetch for one: the same overlay the disk
            // cache's lazy open builds, so the open costs the same round
            // trips with or without a cache, and none when the manifest
            // carried the batch whole.
            Some(offsets) => {
                let ranges: Arc<dyn LazyByteSource> =
                    Arc::new(StorageRangeSource::with_known_size(
                        Arc::clone(storage),
                        storage_key.to_owned(),
                        offsets.total_size,
                    ));
                let overlay = open_batch_overlay(
                    Arc::clone(storage),
                    storage_key.to_owned(),
                    offsets,
                    ranges,
                )
                .await
                .map_err(|e| ReaderCacheError::OpenFailed {
                    source: fetch_failed(format!("storage open batch {storage_key}"), e),
                })?;
                Arc::new(overlay)
            }
            // Without one, a suffix GET learns the object's size and its
            // parquet tail. The tail stays in an overlay in front of the
            // range source, so the open's footer read and the page-index
            // read are served from it rather than fetched a second time.
            // With nothing caching the object, the overlay is the only thing
            // that remembers the tail.
            None => {
                let (tail, total) = storage
                    .tail(storage_key, DEFAULT_TAIL_SPECULATIVE_BYTES)
                    .await
                    .map_err(|e| ReaderCacheError::OpenFailed {
                        source: fetch_failed(format!("storage tail {storage_key}"), e),
                    })?;
                let ranges: Arc<dyn LazyByteSource> =
                    Arc::new(StorageRangeSource::with_known_size(
                        Arc::clone(storage),
                        storage_key.to_owned(),
                        total,
                    ));
                let mut source = PrefetchedSource::new(ranges);
                source.install(total - tail.len() as u64, tail);
                Arc::new(source)
            }
        };
        // No CRC check: it reads the whole file, and this path reads only
        // the ranges a query touches.
        let reader = SuperfileReader::open_lazy_as(source, vectors)
            .await
            .map_err(|source| ReaderCacheError::OpenFailed { source })?;
        // A reader over an object store keeps the ranges it fetches; one over a local directory
        // leaves them to the page cache.
        let remote = storage.local_path(storage_key).is_none();
        // Another open's reader may have been kept first, without vectors.
        let reader = store.keep_lazy(*uri, Arc::new(reader), remote);
        return held(reader, OpenTier::Source).await;
    }

    Err(ReaderCacheError::NotFound { uri: *uri })
}

/// The in-memory tiers of [`superfile_reader_tiered`] alone, with nothing to
/// await: `uri`'s reader when this process already holds it, from the reader
/// cache or as a whole file in the disk cache ([`OpenTier::Memory`]), or as
/// the lazy reader the storage-only tier kept for it ([`OpenTier::Lazy`]),
/// served as [`superfile_rows_tiered`] serves it. `None` when an open would have to read
/// or map the file, or when the reader cache fails, which the full walk then
/// reports.
pub(crate) fn superfile_reader_in_memory(
    store: &Arc<dyn SuperfileReaderCache>,
    disk_cache: Option<&Arc<DiskCacheStore>>,
    storage: Option<&Arc<dyn StorageProvider>>,
    uri: &SuperfileUri,
    storage_key: &str,
    intent: ReadIntent,
) -> Option<(Arc<SuperfileReader>, OpenTier)> {
    match store.reader(uri) {
        Ok(reader) => return Some((reader, OpenTier::Memory)),
        Err(ReaderCacheError::NotFound { .. }) => {}
        Err(_) => return None,
    }
    match disk_cache {
        Some(cache) => cache
            .reader_in_memory(uri, storage_key, intent, storage)
            .map(|reader| (reader, OpenTier::Memory)),
        // The storage-only tier's reader, when it opened this one before.
        None => storage
            .and_then(|_| store.lazy(uri))
            .map(|reader| (reader, OpenTier::Lazy)),
    }
}

/// How many of a read's opens each cache tier served. One line of counts on the
/// span that opened them instead of a span per file: enough for a trace to say
/// whether a slow read was a cold one, at a cost that does not grow with the
/// table. Counted with relaxed atomics, so the concurrent opens of a fan-out
/// can share one tally.
///
/// A fan-out counts one open per work unit, and a ranged search can split one
/// superfile into several units, so the counts add up to the phase's `units`,
/// not its superfiles. The repeats show as `memory` or `coalesced`.
#[derive(Debug, Default)]
pub(crate) struct OpenTierCounts {
    memory: AtomicU64,
    disk: AtomicU64,
    lazy: AtomicU64,
    source: AtomicU64,
    coalesced: AtomicU64,
    streamed: AtomicU64,
}

impl OpenTierCounts {
    /// A tally for the opens `span` will report, or `None` when there is
    /// nowhere to put them: tracing is off, the span is disabled, or it does
    /// not declare the tier fields (made by `tiered_span!`).
    pub(crate) fn for_span(span: &Span) -> Option<Arc<Self>> {
        if !cfg!(feature = "detailed-tracing") {
            return None;
        }
        span.metadata()
            .is_some_and(|meta| meta.fields().field("memory").is_some())
            .then(Arc::default)
    }

    /// [`Self::for_span`] on the current span, looked up only with
    /// `detailed-tracing`.
    pub(crate) fn for_current_span() -> Option<Arc<Self>> {
        if !cfg!(feature = "detailed-tracing") {
            return None;
        }
        Self::for_span(&Span::current())
    }

    pub(crate) fn add(&self, tier: OpenTier) {
        let slot = match tier {
            OpenTier::Memory => &self.memory,
            OpenTier::Disk => &self.disk,
            OpenTier::Lazy => &self.lazy,
            OpenTier::Source => &self.source,
            OpenTier::Coalesced => &self.coalesced,
            OpenTier::Streamed => &self.streamed,
        };
        slot.fetch_add(1, Ordering::Relaxed);
    }

    /// The counts in `[memory, disk, lazy, source, coalesced, streamed]` order.
    #[cfg(test)]
    pub(crate) fn snapshot(&self) -> [u64; 6] {
        [
            self.memory.load(Ordering::Relaxed),
            self.disk.load(Ordering::Relaxed),
            self.lazy.load(Ordering::Relaxed),
            self.source.load(Ordering::Relaxed),
            self.coalesced.load(Ordering::Relaxed),
            self.streamed.load(Ordering::Relaxed),
        ]
    }

    /// Record the counts on `span`, into the `memory`, `disk`, `lazy`,
    /// `source`, `coalesced` and `streamed` fields it declares.
    pub(crate) fn record_on(&self, span: &Span) {
        span.record("memory", self.memory.load(Ordering::Relaxed));
        span.record("disk", self.disk.load(Ordering::Relaxed));
        span.record("lazy", self.lazy.load(Ordering::Relaxed));
        span.record("source", self.source.load(Ordering::Relaxed));
        span.record("coalesced", self.coalesced.load(Ordering::Relaxed));
        span.record("streamed", self.streamed.load(Ordering::Relaxed));
    }
}

fn cache_open_failed(e: DiskCacheError) -> ReaderCacheError {
    ReaderCacheError::OpenFailed {
        source: fetch_failed("disk cache fetch".to_string(), e),
    }
}

/// A fetch of a superfile's bytes that failed, read as `{label}: {source}`.
/// The store's error stays typed underneath, so a refused credential is still
/// found under the read error rather than lost in its text.
#[derive(Debug, thiserror::Error)]
#[error("{label}: {source}")]
struct FetchFailed {
    label: String,
    source: Box<dyn Error + Send + Sync>,
}

fn fetch_failed(label: String, source: impl Error + Send + Sync + 'static) -> ReadError {
    ReadError::Io(io::Error::other(FetchFailed {
        label,
        source: Box::new(source),
    }))
}

#[cfg(test)]
mod tests {
    use arrow_array::{LargeStringArray, RecordBatch};
    use arrow_schema::{DataType, Field, Schema};
    use bytes::Bytes;
    use tempfile::TempDir;

    use super::*;
    use crate::{
        runtime_metrics::io::{UriClass, UsageMeter},
        storage::{LocalFsStorageProvider, StorageError},
        superfile::{
            FtsError, ReadError,
            builder::{BuilderOptions, SuperfileBuilder},
        },
        supertable::{
            QueryError, Supertable,
            reader_cache::{InMemoryReaderCache, config::DiskCacheConfig},
        },
        test_helpers::{
            build_title_batch, decimal128_id_field, decimal128_ids, default_supertable_options,
        },
    };

    /// `n_docs()` of the superfile every helper below builds — three
    /// scalar rows, no FTS / vector indexes.
    const N_DOCS: u64 = 3;

    /// A `disk_budget_bytes` smaller than any real superfile, so the
    /// disk cache cannot hold one whole and a Warm open stays lazy.
    const TINY_BUDGET_BYTES: u64 = 4;

    /// Build minimal valid superfile bytes (parquet body + KV metadata
    /// only — what `SuperfileReader::open` requires, no indexes).
    fn minimal_superfile_bytes() -> Bytes {
        let schema: Arc<Schema> = Arc::new(Schema::new(vec![
            decimal128_id_field("doc_id"),
            Field::new("title", DataType::LargeUtf8, false),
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

    /// An empty in-memory tier — every lookup misses with `NotFound`,
    /// so the accessor falls through to whatever fallback is attached.
    fn empty_store() -> Arc<dyn SuperfileReaderCache> {
        Arc::new(InMemoryReaderCache::new())
    }

    /// A local-FS storage provider rooted at `dir`.
    fn local_storage(dir: &TempDir) -> Arc<dyn StorageProvider> {
        Arc::new(LocalFsStorageProvider::new(dir.path()).expect("localfs"))
    }

    /// Build a `DiskCacheStore` over `storage`, applying `mutate` to
    /// the default config (cache files live under `<dir>/cache`).
    fn disk_cache(
        dir: &TempDir,
        storage: &Arc<dyn StorageProvider>,
        mutate: impl FnOnce(&mut DiskCacheConfig),
    ) -> Arc<DiskCacheStore> {
        let mut cfg = DiskCacheConfig {
            cache_root: dir.path().join("cache"),
            mmap_cold_threshold_secs: 0,
            ..Default::default()
        };
        mutate(&mut cfg);
        DiskCacheStore::new_unpinned(Arc::clone(storage), cfg).expect("disk cache store")
    }

    /// Put `bytes` at the storage path the accessor cold-fetches from.
    async fn put_at_storage(storage: &Arc<dyn StorageProvider>, uri: &SuperfileUri, bytes: Bytes) {
        storage
            .put_atomic(&uri.storage_path(), bytes)
            .await
            .expect("put superfile bytes");
    }

    // ---- tier 1: in-memory hit -----------------------------------------

    #[tokio::test]
    async fn in_memory_hit_returns_reader_without_touching_fallbacks() {
        let store = empty_store();
        let uri = SuperfileUri::new_v4();
        store
            .insert(uri, minimal_superfile_bytes())
            .expect("insert into in-memory tier");

        // No disk cache, no storage attached: if the in-memory tier is
        // consulted first (it is), neither fallback is needed.
        let reader = superfile_reader(
            &store,
            None,
            None,
            &uri,
            &uri.storage_path(),
            None,
            ReadIntent::Warm,
        )
        .await
        .expect("in-memory hit");
        assert_eq!(reader.n_docs(), N_DOCS);
    }

    /// The tiered accessor names where the reader came from: the in-memory
    /// tier is `Memory`, and the storage-only fallback, a lazy open against
    /// the object with no cache attached, is `Source`.
    #[tokio::test]
    async fn tiered_accessor_reports_memory_and_source() {
        let store = empty_store();
        let uri = SuperfileUri::new_v4();
        store
            .insert(uri, minimal_superfile_bytes())
            .expect("insert into in-memory tier");
        let (_, tier) = superfile_reader_tiered(
            &store,
            None,
            None,
            &uri,
            &uri.storage_path(),
            None,
            ReadIntent::Warm,
        )
        .await
        .expect("in-memory hit");
        assert_eq!(tier, OpenTier::Memory);

        let dir = TempDir::new().expect("tempdir");
        let storage = local_storage(&dir);
        let cold = SuperfileUri::new_v4();
        put_at_storage(&storage, &cold, minimal_superfile_bytes()).await;
        let (reader, tier) = superfile_reader_tiered(
            &empty_store(),
            None,
            Some(&storage),
            &cold,
            &cold.storage_path(),
            None,
            ReadIntent::Warm,
        )
        .await
        .expect("storage-only fallback");
        assert_eq!(reader.n_docs(), N_DOCS);
        assert_eq!(tier, OpenTier::Source, "a cacheless open reads the object");
    }

    /// A cacheless open of a superfile whose manifest entry carries its open
    /// batch fetches nothing from the object: the batch rides in from the
    /// manifest, as it does for the disk cache's lazy open, so the open costs
    /// the same round trips with or without a cache.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_cacheless_open_with_the_manifest_open_batch_fetches_nothing() {
        let dir = TempDir::new().expect("tempdir");
        let meter = UsageMeter::new();
        let storage: Arc<dyn StorageProvider> = Arc::new(
            LocalFsStorageProvider::new_with_meter(dir.path(), Arc::clone(&meter))
                .expect("localfs"),
        );
        let st =
            Supertable::create(default_supertable_options().with_storage(Arc::clone(&storage)))
                .expect("create");
        let mut w = st.writer().expect("writer");
        w.append(&build_title_batch(&["a", "b", "c"]))
            .expect("append");
        w.commit().expect("commit");
        let manifest = st.inner().manifest.load_full();
        let entry = manifest.superfiles.first().expect("one superfile");
        let offsets = entry.subsection_offsets.as_ref().expect("offsets");
        assert!(
            !offsets.open_blob.is_empty(),
            "the writer carried the open batch"
        );

        let before = meter.snapshot();
        let (reader, tier) = superfile_reader_tiered(
            &empty_store(),
            None,
            Some(&storage),
            &entry.uri,
            &entry.storage_path(),
            Some(offsets),
            ReadIntent::Warm,
        )
        .await
        .expect("storage-only fallback");
        assert_eq!(tier, OpenTier::Source);
        assert_eq!(reader.n_docs(), N_DOCS);
        let data = meter.snapshot().since(&before).class_io(UriClass::UserData);
        assert_eq!(
            data.get_count, 0,
            "the open batch came from the manifest, not the object"
        );
    }

    /// A storage provider over `dir` that records its reads into its own
    /// meter, as each connection's provider does.
    fn metered_storage(dir: &TempDir) -> (Arc<UsageMeter>, Arc<dyn StorageProvider>) {
        let meter = UsageMeter::new();
        let storage: Arc<dyn StorageProvider> = Arc::new(
            LocalFsStorageProvider::new_with_meter(dir.path(), Arc::clone(&meter))
                .expect("localfs"),
        );
        (meter, storage)
    }

    /// A second cacheless open of a superfile on the same table is served
    /// the reader the first opened, footer parsed and all, without touching
    /// the object, and reported as `Lazy`; the in-memory lookup the scan
    /// tries first finds it too. The table's store keeps it, so the test's
    /// own store holds it and no other test can evict it.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_cacheless_open_reuses_the_reader_the_first_one_opened() {
        let dir = TempDir::new().expect("tempdir");
        let (meter, storage) = metered_storage(&dir);
        let uri = SuperfileUri::new_v4();
        put_at_storage(&storage, &uri, minimal_superfile_bytes()).await;
        let store = empty_store();
        let key = uri.storage_path();
        let open = || {
            superfile_reader_tiered(
                &store,
                None,
                Some(&storage),
                &uri,
                &key,
                None,
                ReadIntent::Warm,
            )
        };
        let (first, tier) = open().await.expect("first open");
        assert_eq!(tier, OpenTier::Source);
        let before = meter.snapshot();
        let (second, tier) = open().await.expect("second open");
        assert_eq!(tier, OpenTier::Lazy);
        assert!(Arc::ptr_eq(&first, &second), "one reader for the superfile");
        let data = meter.snapshot().since(&before).class_io(UriClass::UserData);
        assert_eq!(data.get_count, 0, "the second open read nothing");
        let (resident, tier) =
            superfile_reader_in_memory(&store, None, Some(&storage), &uri, &key, ReadIntent::Warm)
                .expect("the in-memory lookup finds it");
        assert!(Arc::ptr_eq(&first, &resident));
        assert_eq!(tier, OpenTier::Lazy);
        // Without storage the tier does not apply, and neither does what it
        // kept.
        assert!(
            superfile_reader_in_memory(&store, None, None, &uri, &key, ReadIntent::Warm).is_none()
        );
        let err = superfile_reader_tiered(&store, None, None, &uri, &key, None, ReadIntent::Warm)
            .await
            .expect_err("without storage the kept reader is not served");
        assert!(
            matches!(err, ReaderCacheError::NotFound { .. }),
            "expected NotFound, got {err:?}"
        );
        // A superfile the table drops (merged away, say) is not kept either.
        store.remove(&uri);
        let (_, tier) = open().await.expect("open after remove");
        assert_eq!(tier, OpenTier::Source);
    }

    /// Two handles on one table, each with its own store and its own storage
    /// provider over the same objects, as two connections to one table have:
    /// neither is served a reader the other opened, so each reads through
    /// its own provider and charges its own meter.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn two_connections_on_one_table_each_read_through_their_own_storage() {
        let dir = TempDir::new().expect("tempdir");
        let (meter_a, storage_a) = metered_storage(&dir);
        let (meter_b, storage_b) = metered_storage(&dir);
        let uri = SuperfileUri::new_v4();
        put_at_storage(&storage_a, &uri, minimal_superfile_bytes()).await;
        let key = uri.storage_path();
        let (store_a, store_b) = (empty_store(), empty_store());
        let open = |store: Arc<dyn SuperfileReaderCache>, storage: Arc<dyn StorageProvider>| {
            let key = key.clone();
            async move {
                superfile_reader_tiered(
                    &store,
                    None,
                    Some(&storage),
                    &uri,
                    &key,
                    None,
                    ReadIntent::Warm,
                )
                .await
                .expect("open")
            }
        };
        let (a, tier) = open(Arc::clone(&store_a), Arc::clone(&storage_a)).await;
        assert_eq!(tier, OpenTier::Source);

        let (before_a, before_b) = (meter_a.snapshot(), meter_b.snapshot());
        let (b, tier) = open(Arc::clone(&store_b), Arc::clone(&storage_b)).await;
        assert_eq!(tier, OpenTier::Source, "b does not reuse a's reader");
        assert!(!Arc::ptr_eq(&a, &b));
        let read_a = meter_a
            .snapshot()
            .since(&before_a)
            .class_io(UriClass::UserData);
        let read_b = meter_b
            .snapshot()
            .since(&before_b)
            .class_io(UriClass::UserData);
        assert_eq!(read_a.get_count, 0, "b's open is not charged to a");
        assert!(read_b.get_count > 0, "b's open is charged to b");

        // Each handle reuses only its own reader.
        let (again_a, tier) = open(Arc::clone(&store_a), Arc::clone(&storage_a)).await;
        assert_eq!(tier, OpenTier::Lazy);
        assert!(Arc::ptr_eq(&a, &again_a));
        let (again_b, tier) = open(Arc::clone(&store_b), Arc::clone(&storage_b)).await;
        assert_eq!(tier, OpenTier::Lazy);
        assert!(Arc::ptr_eq(&b, &again_b));

        // Dropping a's handle drops what it kept; b still reads.
        drop((a, again_a, store_a, storage_a));
        assert_eq!(b.n_docs(), N_DOCS);
    }

    // ---- tier 1: non-NotFound error short-circuits ---------------------

    /// In-memory tier that always fails with a non-`NotFound` error.
    /// Used to prove the accessor surfaces such errors immediately
    /// rather than falling through to a fallback.
    #[derive(Debug)]
    struct AlwaysOpenFailedCache;

    impl SuperfileReaderCache for AlwaysOpenFailedCache {
        fn reader(&self, _uri: &SuperfileUri) -> Result<Arc<SuperfileReader>, ReaderCacheError> {
            Err(ReaderCacheError::OpenFailed {
                source: ReadError::Io(io::Error::other("in-memory tier boom")),
            })
        }
        fn insert(&self, _uri: SuperfileUri, _bytes: Bytes) -> Result<(), ReaderCacheError> {
            Ok(())
        }
        fn resident_bytes(&self) -> usize {
            0
        }
    }

    #[tokio::test]
    async fn in_memory_non_not_found_error_short_circuits_before_fallback() {
        let store: Arc<dyn SuperfileReaderCache> = Arc::new(AlwaysOpenFailedCache);
        let uri = SuperfileUri::new_v4();
        let dir = TempDir::new().expect("tempdir");
        let storage = local_storage(&dir);
        // A working fallback is attached; the in-memory error must win.
        put_at_storage(&storage, &uri, minimal_superfile_bytes()).await;

        let err = superfile_reader(
            &store,
            None,
            Some(&storage),
            &uri,
            &uri.storage_path(),
            None,
            ReadIntent::Warm,
        )
        .await
        .expect_err("in-memory error must propagate");
        assert!(
            matches!(err, ReaderCacheError::OpenFailed { .. }),
            "expected the in-memory OpenFailed to surface, got {err:?}",
        );
    }

    // ---- tier 2: disk cache fallback -----------------------------------

    #[tokio::test]
    async fn disk_cache_cold_fetch_on_in_memory_miss() {
        let dir = TempDir::new().expect("tempdir");
        let storage = local_storage(&dir);
        let uri = SuperfileUri::new_v4();
        put_at_storage(&storage, &uri, minimal_superfile_bytes()).await;
        let cache = disk_cache(&dir, &storage, |_| {});

        let reader = superfile_reader(
            &empty_store(),
            Some(&cache),
            None,
            &uri,
            &uri.storage_path(),
            None,
            ReadIntent::Warm,
        )
        .await
        .expect("disk cache cold fetch");
        assert_eq!(reader.n_docs(), N_DOCS);
    }

    /// A budget too small to hold the superfile whole still serves it: the
    /// Warm open stays a lazy cache entry, and the next open of the file
    /// rides it instead of opening the file again.
    #[tokio::test]
    async fn disk_cache_budget_too_small_for_the_file_keeps_a_lazy_entry() {
        let dir = TempDir::new().expect("tempdir");
        let storage = local_storage(&dir);
        let uri = SuperfileUri::new_v4();
        put_at_storage(&storage, &uri, minimal_superfile_bytes()).await;
        let cache = disk_cache(&dir, &storage, |cfg| {
            cfg.disk_budget_bytes = TINY_BUDGET_BYTES;
        });

        let (reader, tier) = superfile_reader_tiered(
            &empty_store(),
            Some(&cache),
            None,
            &uri,
            &uri.storage_path(),
            None,
            ReadIntent::Warm,
        )
        .await
        .expect("served past the budget");
        assert_eq!(reader.n_docs(), N_DOCS);
        assert_eq!(tier, OpenTier::Source);
        assert!(cache.is_cached(&uri), "kept as a lazy entry");

        let (again, tier) = superfile_reader_tiered(
            &empty_store(),
            Some(&cache),
            None,
            &uri,
            &uri.storage_path(),
            None,
            ReadIntent::Warm,
        )
        .await
        .expect("served again");
        assert_eq!(tier, OpenTier::Lazy, "the next open rides the entry");
        assert!(Arc::ptr_eq(&reader, &again), "the same reader");
    }

    #[tokio::test]
    async fn disk_cache_open_failure_surfaces_as_open_failed() {
        let dir = TempDir::new().expect("tempdir");
        let storage = local_storage(&dir);
        let cache = disk_cache(&dir, &storage, |_| {});
        // Nothing put at storage: the cold fetch can't find the bytes.
        let uri = SuperfileUri::new_v4();

        let err = superfile_reader(
            &empty_store(),
            Some(&cache),
            None,
            &uri,
            &uri.storage_path(),
            None,
            ReadIntent::Warm,
        )
        .await
        .expect_err("missing storage object must error");
        assert!(
            matches!(err, ReaderCacheError::OpenFailed { .. }),
            "expected OpenFailed, got {err:?}",
        );
    }

    // ---- tier 3: storage-only fallback ---------------------------------

    #[tokio::test]
    async fn storage_only_fallback_opens_whole_object() {
        let dir = TempDir::new().expect("tempdir");
        let storage = local_storage(&dir);
        let uri = SuperfileUri::new_v4();
        put_at_storage(&storage, &uri, minimal_superfile_bytes()).await;

        // No disk cache, but durable storage attached: whole-object open.
        let reader = superfile_reader(
            &empty_store(),
            None,
            Some(&storage),
            &uri,
            &uri.storage_path(),
            None,
            ReadIntent::Warm,
        )
        .await
        .expect("storage-only fallback");
        assert_eq!(reader.n_docs(), N_DOCS);
    }

    #[tokio::test]
    async fn storage_only_fallback_missing_object_is_open_failed() {
        let dir = TempDir::new().expect("tempdir");
        let storage = local_storage(&dir);
        let uri = SuperfileUri::new_v4();
        // Nothing put at storage → the GET fails.

        let err = superfile_reader(
            &empty_store(),
            None,
            Some(&storage),
            &uri,
            &uri.storage_path(),
            None,
            ReadIntent::Warm,
        )
        .await
        .expect_err("missing object must error");
        assert!(
            matches!(err, ReaderCacheError::OpenFailed { .. }),
            "expected OpenFailed, got {err:?}",
        );
    }

    // ---- tier 3: no cache, no storage ----------------------------------

    #[tokio::test]
    async fn no_cache_no_storage_returns_not_found() {
        let uri = SuperfileUri::new_v4();
        let err = superfile_reader(
            &empty_store(),
            None,
            None,
            &uri,
            &uri.storage_path(),
            None,
            ReadIntent::Warm,
        )
        .await
        .expect_err("in-process-only miss must be NotFound");
        match err {
            ReaderCacheError::NotFound { uri: got } => assert_eq!(got, uri),
            other => panic!("expected NotFound, got {other:?}"),
        }
    }

    // ---- cache_open_failed mapping -------------------------------------

    #[test]
    fn cache_open_failed_maps_to_open_failed_and_preserves_message() {
        let mapped = cache_open_failed(DiskCacheError::BudgetExceeded);
        match mapped {
            ReaderCacheError::OpenFailed { source } => {
                let msg = source.to_string();
                assert!(
                    msg.contains("disk cache fetch"),
                    "wrapped message should name the disk cache path, got {msg:?}",
                );
            }
            other => panic!("expected OpenFailed, got {other:?}"),
        }
    }

    /// A cold fetch the disk cache could not make keeps the store's error
    /// typed under the read error, so a refused credential is still one; the
    /// message reads as it always has.
    #[test]
    fn a_failed_cold_fetch_keeps_the_stores_error_under_its_label() {
        let refused = cache_open_failed(DiskCacheError::Storage(StorageError::PermissionDenied {
            uri: "u".into(),
        }));
        assert_eq!(
            refused.to_string(),
            "failed to open superfile bytes: io error during read: disk cache fetch: storage error during cold fetch"
        );
        assert!(matches!(
            QueryError::store(refused),
            QueryError::PermissionDenied(_)
        ));
    }

    /// A superfile the disk cache could not open because its index is too
    /// old to read stays `Unsupported` under the cache's own wrapping, with
    /// the message that says to reindex.
    #[test]
    fn an_index_too_old_under_the_disk_cache_stays_unsupported() {
        let too_old = ReadError::Fts(Box::new(FtsError::IndexTooOld { version: 6 }));
        let wrapped = cache_open_failed(DiskCacheError::SuperfileOpenRead(too_old));
        match QueryError::store(wrapped) {
            QueryError::Unsupported(m) => assert!(m.contains("reindex"), "{m}"),
            other => panic!("expected Unsupported, got {other:?}"),
        }
    }
}
