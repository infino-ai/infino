// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! Cold fetch: pull a superfile from object storage into the cache. The three
//! fetch shapes (whole, hybrid, lazy), the byte pumps that download it, and the
//! finalize step that lands it on disk as an mmap-backed entry.

use std::{
    fs,
    future::Future,
    io::{ErrorKind, SeekFrom},
    mem,
    ops::Range,
    os::unix::fs::FileExt,
    path::{Path, PathBuf},
    sync::{
        Arc, Weak,
        atomic::{AtomicU64, Ordering},
    },
    time::Duration,
};

use async_trait::async_trait;
use bytes::Bytes;
use dashmap::mapref::entry::Entry;
use futures::{
    future::try_join_all,
    stream::{FuturesUnordered, StreamExt},
};
use memmap2::Mmap;
use tokio::{
    io::{AsyncSeekExt, AsyncWriteExt},
    sync::{AcquireError, OwnedSemaphorePermit, oneshot},
    task::{JoinHandle, JoinSet, spawn_blocking},
    time::sleep,
};
use tracing::{Instrument, debug_span};

use crate::{
    config::global as global_config,
    memory::{ColdReadPermit, ConnectionMemoryBudget},
    runtime_bridge::carry_span,
    runtime_metrics::io::scope_background,
    storage::{StorageError, StorageProvider},
    superfile::{
        BytesLazyByteSource, LazyByteSource, LazyByteSourceError, PrefetchedSource, ReadError,
        format::{footer, kv},
        reader::{DEFAULT_TAIL_SPECULATIVE_BYTES, OpenOptions, SuperfileReader, Vectors},
    },
    supertable::{
        StorageRangeSource,
        manifest::{SubsectionOffsets, SuperfileUri},
        query::read_ahead::BUDGET_SHARE_PERCENT as READ_AHEAD_SHARE_PERCENT,
        reader_cache::{
            block_source::{BlockCachedSource, SourceLayout},
            config::ColdFetchMode,
            disk::{
                fill_wait::{FillWait, FillWaiters, PromotionDefer},
                sources::{mmap_readonly_with_handle, open_mapped_reader},
                *,
            },
        },
    },
    utils::trace::{OpOrigin, detached},
};

/// Share of the connection's memory limit that background downloads (all tables together) may
/// hold. Half of read-ahead's share, since a download only speeds up a later read.
///
/// - Downloads count only their own bytes against it, so they keep going during a cold scan.
/// - A download never takes the connection past the other 75%, so queries always keep this much
///   room to grow.
/// - If the share is smaller than one chunk (`cold_fetch_chunk_bytes`), nothing is downloaded and
///   files are read in ranges.
const FILL_BUDGET_SHARE_PERCENT: usize = READ_AHEAD_SHARE_PERCENT / 2;

/// How long a background download waits before asking again for memory for its next chunk, when
/// it has none in flight to give memory back. Queries free memory as they finish, so a short wait
/// resumes the download soon after, and a try is cheap.
const FILL_MEMORY_RETRY_INTERVAL: Duration = Duration::from_millis(100);

/// A hybrid fill's temp file, deleted on drop until the finalizer takes it over
/// ([`Self::claim`]). Pwrites still in flight write into the unlinked file and free it as they
/// finish.
struct UnclaimedTmp(Option<PathBuf>);

impl UnclaimedTmp {
    fn claim(mut self) {
        self.0 = None;
    }
}

impl Drop for UnclaimedTmp {
    fn drop(&mut self) {
        if let Some(path) = self.0.take() {
            let _ = fs::remove_file(path);
        }
    }
}

/// A lazy open's block sources, until its entry is admitted ([`Self::admitted`]). A source that
/// adopts a `.blocks` file left on disk takes over the charge of the file's record, and gives it
/// back when it drops. Dropped unadmitted (an open that fails, is cancelled, or loses its slot to a
/// whole file), a source hands the file back to a record instead, so the file stays charged and
/// eviction can still reach it.
struct UnadmittedBlockSources<'a> {
    store: &'a DiskCacheStore,
    uri: SuperfileUri,
    sources: Vec<Arc<BlockCachedSource>>,
}

impl UnadmittedBlockSources<'_> {
    fn admitted(mut self) {
        self.sources.clear();
    }
}

impl Drop for UnadmittedBlockSources<'_> {
    fn drop(&mut self) {
        for source in &self.sources {
            self.store.retain_unadmitted_block_file(&self.uri, source);
        }
    }
}

impl DiskCacheStore {
    /// Mmap a cache file and open it as a [`Residency::Mapped`] entry. The caller owns the budget
    /// and the map insert. The reader and the entry share one `Arc<Mmap>`, so the idle-page sweep's
    /// `madvise` reaches the mapping the reader uses.
    pub(crate) fn open_cached_entry(
        &self,
        path: &Path,
        size: u64,
        verify_crc: bool,
    ) -> Result<Arc<CachedEntry>, DiskCacheError> {
        let (mmap, bytes) = mmap_readonly_with_handle(path).map_err(DiskCacheError::Io)?;
        let reader = open_mapped_reader(&mmap, bytes, None, OpenOptions { verify_crc })?;
        Ok(self.build_mmap_entry(Arc::new(reader), mmap, size, None))
    }

    /// [`Self::open_cached_entry`] for a copy at [`Self::hole_path`]: opened the way its fill left
    /// it, with the vector blob read through a block cache over the superfile's `.blocks` file, and
    /// charged its size minus the hole. The hole's range comes from the copy's own footer. The
    /// vector index is opened as `vectors` says.
    pub(crate) async fn open_holed_entry(
        self: &Arc<Self>,
        uri: &SuperfileUri,
        size: u64,
        storage_key: &str,
        fetch_storage: Arc<dyn StorageProvider>,
        vectors: Vectors,
    ) -> Result<Arc<CachedEntry>, DiskCacheError> {
        let (mmap, bytes) =
            mmap_readonly_with_handle(&self.hole_path(uri)).map_err(DiskCacheError::Io)?;

        let kv_map = footer::read_kv_metadata(&bytes).map_err(ReadError::Footer)?;

        let hole = vector_blob_range_in(&kv_map).ok_or_else(|| {
            DiskCacheError::SuperfileOpen("holed cache copy has no vector blob".into())
        })?;

        let remote: Arc<dyn LazyByteSource> = Arc::new(StorageRangeSource::with_known_size(
            fetch_storage,
            storage_key.to_owned(),
            size,
        ));

        // This source charges the vector blocks it holds, so the entry is charged only for the
        // bytes the copy holds. It serves only vector bytes, so every GET is aligned.
        let vector_source = BlockCachedSource::new_with_accounting(
            remote,
            Arc::downgrade(self),
            *uri,
            self.blocks_path(uri),
            true,
            SourceLayout::ALL_ALIGNED,
        );

        self.holed_mmap_entry(mmap, bytes, hole, vector_source, size, vectors)
            .await
    }

    /// A [`Residency::Mapped`] entry for a local copy missing its vector blob: reads inside `hole`
    /// go to `vector_source`, the rest to `bytes`. Parquet is installed resident, so sync decodes
    /// (take, id scans) run off the local bytes; there is no CRC check, since the vector bytes are
    /// not local to check. The hole is not on disk, so when `vector_source` charges its own blocks
    /// the entry is charged `size` minus the hole; otherwise the hole's blocks ride on `size`.
    async fn holed_mmap_entry(
        &self,
        mmap: Arc<Mmap>,
        bytes: Bytes,
        (hole_start, hole_len): (u64, u64),
        vector_source: Arc<BlockCachedSource>,
        size: u64,
        vectors: Vectors,
    ) -> Result<Arc<CachedEntry>, DiskCacheError> {
        let source: Arc<dyn LazyByteSource> = Arc::new(HoleFallbackSource {
            local: Arc::new(BytesLazyByteSource::new(bytes.clone())),
            hole_start,
            hole_len,
            fallback: Arc::clone(&vector_source),
        });
        let mut reader = SuperfileReader::open_lazy_as(source, vectors).await?;
        reader.install_resident_parquet(bytes, (hole_start, hole_len))?;

        let charge = if vector_source.owns_accounting() {
            size.saturating_sub(hole_len)
        } else {
            size
        };
        Ok(self.build_mmap_entry(Arc::new(reader), mmap, charge, Some(vector_source)))
    }

    /// Build a [`Residency::Mapped`] entry, always `Eager`. `charge` is the file size, or less when
    /// the vector blob stays on a block source that charges its own blocks. `vector_source` is
    /// `Some` only when the vector blob was left out of the mmap.
    pub(crate) fn build_mmap_entry(
        &self,
        reader: Arc<SuperfileReader>,
        mmap: Arc<Mmap>,
        charge: u64,
        vector_source: Option<Arc<BlockCachedSource>>,
    ) -> Arc<CachedEntry> {
        Arc::new(CachedEntry {
            heap: OnceLock::new(),
            reader,
            residency: Residency::Mapped {
                mmap,
                vector_source,
            },
            size_bytes: Arc::new(AtomicU64::new(charge)),
            accounting: EntryAccounting::Eager,
            last_access_us: AtomicU64::new(self.now_us()),
        })
    }

    /// Swap the whole file a background fill (or the hybrid finalizer) downloaded into the
    /// file's cached entry, when `may_replace` allows it. `entry` is already mmapped from
    /// `tmp_path`. Never into an empty slot: an evicted file stays evicted.
    ///
    /// The new entry is paid for by what the old one reserved, then `own_reservation`, then free
    /// space; what is left over is given back. Installed, the tempfile is renamed to
    /// `final_path`. Not installed, it is deleted and `own_reservation` is given back.
    fn install_promoted_entry(
        &self,
        uri: SuperfileUri,
        entry: Arc<CachedEntry>,
        tmp_path: &Path,
        final_path: &Path,
        may_replace: impl Fn(&CachedEntry) -> bool,
        own_reservation: u64,
    ) -> Option<Arc<CachedEntry>> {
        let charge = entry.size_bytes.load(Ordering::Acquire);

        // Decide under the entry's lock, touch the files after it.
        let (installed, to_release) = match self.cached.entry(uri) {
            // Read under the entry's lock, so a cancel and an install never cross.
            Entry::Occupied(mut occupied) if may_replace(occupied.get()) => {
                // A Stream-opened entry's block source keeps reserving its own blocks.
                let held = own_reservation + occupied.get().whole_file_charge();
                if held >= charge || self.try_reserve_without_evicting(charge - held) {
                    let replaced = mem::replace(occupied.get_mut(), Arc::clone(&entry));
                    // Leave the lock before the old entry drops: its last reference may munmap
                    // its block file.
                    drop(occupied);
                    drop(replaced);
                    (true, held.saturating_sub(charge))
                } else {
                    (false, own_reservation)
                }
            }
            // No entry, someone else's whole file, or an entry this download may not replace.
            Entry::Occupied(_) | Entry::Vacant(_) => (false, own_reservation),
        };

        if installed {
            self.move_into_cache(uri, tmp_path, final_path);
        } else {
            let _ = fs::remove_file(tmp_path);
        }
        if to_release > 0 {
            self.release_block_bytes(to_release);
        }
        installed.then_some(entry)
    }

    /// Whether `fill`'s download is still wanted: its store is still in use, and the download may
    /// replace whatever the file has cached (see [`BackgroundFill::may_replace`]). The landing
    /// checks again under the lock; this check only saves work.
    fn fill_can_install(self: &Arc<Self>, uri: &SuperfileUri, fill: &BackgroundFill) -> bool {
        !background_store_abandoned(self)
            && fill.may_replace(self.cached.get(uri).as_deref().map(Arc::as_ref))
    }

    /// What `uri`'s cached entry reserved for the whole file (see
    /// [`CachedEntry::whole_file_charge`]), or `None` with no entry.
    fn entry_whole_file_charge(&self, uri: &SuperfileUri) -> Option<u64> {
        self.cached.get(uri).map(|entry| entry.whole_file_charge())
    }

    /// Whether a query holds `uri`'s reader. The file's background download waits while one does.
    pub(super) fn file_in_use(&self, uri: &SuperfileUri) -> bool {
        self.cached
            .get(uri)
            .is_some_and(|entry| entry.held_by_query())
    }

    /// Remove `uri`'s entry when `removable` says so, and cancel its download, both under the
    /// entry's lock. The download is unregistered, so the next Warm read can start a new one; the
    /// old one stops at its next check and never lands.
    /// - a download finishing at the same time either lands first and is removed with the entry,
    ///   or sees the cancel;
    /// - a Warm read starting a download at the same time finds the entry gone (see
    ///   [`Self::maybe_spawn_background_fill`]).
    ///
    /// With no entry, the download is cancelled all the same: the idle cap may have dropped it.
    pub(super) fn remove_entry_cancelling_fill(
        &self,
        uri: &SuperfileUri,
        removable: impl Fn(&CachedEntry) -> bool,
    ) -> Option<Arc<CachedEntry>> {
        let slot = self.cached.entry(*uri);
        self.cancel_fill(uri);
        match slot {
            Entry::Occupied(entry) if removable(entry.get()) => Some(entry.remove()),
            Entry::Occupied(_) | Entry::Vacant(_) => None,
        }
    }

    /// Remove `uri`'s entry and cancel its download, under the entry's lock as
    /// [`Self::remove_entry_cancelling_fill`] does, unless a query holds it then: both stay. A
    /// query may still take it just after, as it may any entry eviction removes. With no entry,
    /// the download is cancelled all the same.
    pub(super) fn remove_unheld_entry_cancelling_fill(
        &self,
        uri: &SuperfileUri,
    ) -> Option<Arc<CachedEntry>> {
        match self.cached.entry(*uri) {
            Entry::Occupied(entry) if !entry.get().held_by_query() => {
                self.cancel_fill(uri);
                Some(entry.remove())
            }
            Entry::Occupied(_) => None,
            // The idle cap may have dropped it: nothing holds its download now.
            Entry::Vacant(_) => {
                self.cancel_fill(uri);
                None
            }
        }
    }

    /// Unregister `uri`'s download and tell it to stop at its next check.
    fn cancel_fill(&self, uri: &SuperfileUri) {
        if let Some((_, fill)) = self.fills.remove(uri) {
            fill.cancelled.store(true, Ordering::Release);
        }
    }

    /// The one place a background download reserves disk: grow `fill`'s reservation to `bytes`.
    /// With `make_room`, evict to find the room, but never `uri` itself, which would cancel this
    /// download. Without it, use only free space, and return `Ok(false)` when there is not enough.
    ///
    /// Each caller reads the file's entry once and decides both from that one read: with the
    /// entry cached, a query has the file open and the download may evict; with none, it may not.
    async fn reserve_for_fill(
        &self,
        uri: &SuperfileUri,
        fill: &BackgroundFill,
        bytes: u64,
        make_room: bool,
    ) -> Result<bool, DiskCacheError> {
        let short = bytes.saturating_sub(fill.reserved.load(Ordering::Acquire));
        if short == 0 {
            return Ok(true);
        }
        if make_room {
            self.reserve_manual_keeping(short, uri).await?;
        } else if !self.try_reserve_without_evicting(short) {
            return Ok(false);
        }
        fill.reserved.fetch_add(short, Ordering::AcqRel);
        Ok(true)
    }

    /// Rename an installed fill's tempfile to the cache name, after the shard lock is released.
    /// An eviction in between leaves the slot empty, and the renamed file would then belong to no
    /// entry and no budget, so it is deleted; a release in between leaves it recorded, and kept.
    /// If the rename fails, the tempfile is deleted; the entry keeps serving from its mmap.
    fn move_into_cache(&self, uri: SuperfileUri, tmp_path: &Path, final_path: &Path) {
        if let Err(error) = fs::rename(tmp_path, final_path) {
            tracing::warn!(target: "infino::cache", uri = %uri.0, %error, "fill: rename into the cache failed");
            let _ = fs::remove_file(tmp_path);
            return;
        }
        // Delete only when the slot is empty: any entry in it may be serving this file, since
        // tier 2 adopts whatever sits under the cache name. A copy the metadata budget let go
        // since the install is recorded and charged, so it stays too.
        if !self.cached.contains_key(&uri) && !self.is_released(&uri) {
            let _ = fs::remove_file(final_path);
        }
    }

    /// Hybrid cold-fetch. Returns the foreground reader
    /// (in-memory-bytes-backed) as soon as range-fetches
    /// complete; spawns a background task to fsync + rename +
    /// mmap + register the cache entry. Subsequent callers on
    /// the same URI either see the in-flight OnceCell (same
    /// foreground reader) or, once finalize completes, hit
    /// the mmap-backed cache entry.
    pub(crate) async fn cold_fetch_hybrid(
        self: &Arc<Self>,
        uri: &SuperfileUri,
        storage_key: &str,
        fetch_storage: Arc<dyn StorageProvider>,
    ) -> Result<Arc<CachedEntry>, DiskCacheError> {
        let storage_uri = storage_key.to_owned();
        let head = fetch_storage.head(&storage_uri).await?;

        let size = head.size;
        // Guarded: any `?` below hands the bytes back. Committed once the entry is admitted; from
        // then on the entry's own accounting carries them.
        let reservation = self.reserve(size).await?;

        let tmp = self.tmp_path(uri);
        let final_path = self.cache_path(uri);

        // 1. Parallel range-GETs. Each task: get_range →
        //    save Bytes for foreground assembly + spawn a
        //    fire-and-forget pwrite.
        let n_streams = self.config.cold_fetch_streams.max(1) as u64;
        let chunk_size = self
            .config
            .cold_fetch_chunk_bytes
            .max(size.div_ceil(n_streams));
        let n_chunks = if size == 0 {
            0
        } else {
            size.div_ceil(chunk_size)
        };

        // Deleted unless the entry is admitted, when the finalizer takes the file over: an open that
        // errors or is dropped midway (a cancelled query) leaves no full-size download on disk
        // that nothing charges. Created here rather than on the blocking pool, so no await falls
        // between the file appearing and its guard: a cancel there would leave the file unguarded.
        let file = fs::File::create(&tmp)?;
        let unclaimed_tmp = UnclaimedTmp(Some(tmp.clone()));
        file.set_len(size)?;
        let file = Arc::new(tokio::sync::Mutex::new(tokio::fs::File::from_std(file)));

        // Per-chunk slot for the foreground buffer assembly.
        let chunks: Arc<tokio::sync::Mutex<Vec<Option<(u64, Bytes)>>>> =
            Arc::new(tokio::sync::Mutex::new(vec![None; n_chunks as usize]));

        // A `JoinSet`, so dropping this open (an error, or a cancelled query) aborts the GETs still
        // in flight rather than leaving them to download the rest of the file.
        let mut fetches = JoinSet::new();
        let mut write_handles = Vec::with_capacity(n_chunks as usize);

        for i in 0..n_chunks {
            let start = i * chunk_size;
            let end = (start + chunk_size).min(size);
            let storage = Arc::clone(&fetch_storage);
            let file = Arc::clone(&file);
            let chunks = Arc::clone(&chunks);
            let uri_s = storage_uri.clone();

            // Spawn the fetch task. It captures a Sender for
            // its pwrite handle so the outer task can join
            // pwrites separately from fetches.
            let (write_tx, write_rx) = oneshot::channel::<JoinHandle<Result<(), DiskCacheError>>>();
            write_handles.push(write_rx);

            fetches.spawn(
                async move {
                    let bytes = storage.get_range(&uri_s, start..end).await?;
                    // Save Bytes for the foreground.
                    {
                        let mut guard = chunks.lock().await;
                        guard[i as usize] = Some((start, bytes.clone()));
                    }
                    // Spawn the pwrite as a fire-and-forget task.
                    // Its JoinHandle goes to the background
                    // finalizer (via oneshot) so the foreground
                    // doesn't wait for it.
                    let pwrite_handle = tokio::spawn(
                        async move {
                            let mut guard = file.lock().await;
                            guard.seek(SeekFrom::Start(start)).await?;
                            guard.write_all(&bytes).await?;
                            Ok::<(), DiskCacheError>(())
                        }
                        .in_current_span(),
                    );
                    let _ = write_tx.send(pwrite_handle);
                    Ok::<(), DiskCacheError>(())
                }
                .in_current_span(),
            );
        }

        // 2. Await all fetches (NOT pwrites). Foreground bytes
        //    are now complete.
        while let Some(fetched) = fetches.join_next().await {
            fetched.map_err(|e| DiskCacheError::SuperfileOpen(format!("fetch join: {e}")))??;
        }

        // 3. Assemble the in-memory buffer for the foreground.
        let buffer = {
            let chunks_guard = chunks.lock().await;
            let mut buf = vec![0u8; size as usize];
            for (start, bytes) in chunks_guard.iter().flatten() {
                let s = *start as usize;
                let e = s + bytes.len();
                buf[s..e].copy_from_slice(bytes);
            }
            buf
        };
        let foreground_bytes = Bytes::from(buffer);
        // Not a landing: this buffer answers the query in flight and the
        // durable copy is verified by the finalizer below, so checking here
        // would scan the same bytes twice on the cold path. The buffer
        // arrived under TLS, which is the integrity guarantee the read path
        // rests on.
        let foreground_reader = SuperfileReader::open_with(
            foreground_bytes,
            OpenOptions {
                verify_crc: self.config.crc_verification.verifies_on_open(),
            },
        )?;
        let foreground_reader = Arc::new(foreground_reader);

        // 4. Construct a CachedEntry with the foreground
        //    reader. Multiple foreground callers waiting on
        //    the coordinator's OnceCell each get an Arc clone
        //    of this reader. Once the background finalizer
        //    completes, the same `cached` slot gets replaced
        //    by a mmap-backed reader; from that point on,
        //    cache hits serve the mmap reader instead.
        let entry = Arc::new(CachedEntry {
            heap: OnceLock::new(),
            reader: Arc::clone(&foreground_reader),
            // Hybrid foreground: the whole file is in a heap buffer; the finalizer mmaps it later.
            residency: Residency::Buffered,
            size_bytes: Arc::new(AtomicU64::new(size)),
            accounting: EntryAccounting::Eager,
            last_access_us: AtomicU64::new(self.now_us()),
        });
        self.n_cold_fetches.fetch_add(1, Ordering::AcqRel);
        // Admit the entry so later readers hit tier 1 instead of re-entering the coordinator.
        let entry = self.admit_entry(*uri, entry);
        reservation.commit();
        unclaimed_tmp.claim();

        // 5. Spawn the background finalizer: wait for pwrites,
        //    fsync, rename, mmap, and atomically replace the
        //    cached entry with a mmap-backed reader. On error,
        //    release the manual reservation back to the pool.
        let store = Arc::clone(self);
        // The finalizer may only replace the buffered entry it is promoting; this is how it tells.
        let owner = Arc::downgrade(&foreground_reader);
        let uri_owned = *uri;
        let tmp_owned = tmp.clone();
        let final_owned = final_path.clone();
        let file_owned = Arc::clone(&file);
        // Detached: the finalizer outlives the fetch that spawned it, so it
        // gets a root of its own that merely follows from the caller. See
        // `trace::detached` for why inheriting the caller's span here would
        // corrupt that span's reported duration.
        let finalize_span = detached(debug_span!(
            "cache.finalize_fill",
            uri = %uri_owned.0,
            bytes = size,
            origin = OpOrigin::Maintenance.as_str(),
        ));
        tokio::spawn(
            async move {
                let _ = finalize_to_mmap(
                    store,
                    uri_owned,
                    tmp_owned,
                    final_owned,
                    file_owned,
                    write_handles,
                    size,
                    owner,
                )
                .await;
            }
            .instrument(finalize_span),
        );

        Ok(entry)
    }

    /// Tier 4: fetch from the object store, the one place a fetch shape is chosen. A
    /// [`ReadIntent::Load`] downloads the whole file and mmaps it. `Warm` and `Stream` follow the
    /// configured cold-fetch mode; only `Warm` lets a lazy open start a background fill. A lazy
    /// open opens the vector index as `vectors` says; the others map the whole file and always do.
    pub(crate) async fn fetch_from_source(
        self: &Arc<Self>,
        uri: &SuperfileUri,
        storage_key: &str,
        intent: ReadIntent,
        offsets: Option<&SubsectionOffsets>,
        storage: Option<&Arc<dyn StorageProvider>>,
        vectors: Vectors,
    ) -> Result<Arc<CachedEntry>, DiskCacheError> {
        let fetch_storage = self.resolve_storage(storage);

        if intent == ReadIntent::Load {
            return self.cold_fetch(uri, storage_key, fetch_storage).await;
        }
        match self.config.cold_fetch_mode {
            ColdFetchMode::HybridWithPrefetch => {
                self.cold_fetch_hybrid(uri, storage_key, fetch_storage)
                    .await
            }
            ColdFetchMode::RangeOnly => Err(DiskCacheError::SuperfileOpen(
                "ColdFetchMode::RangeOnly bypasses the disk cache; \
                 construct StorageRangeSource + open_lazy directly"
                    .into(),
            )),
            ColdFetchMode::LazyForegroundWithBackgroundFill => {
                let allow_background_fill = intent == ReadIntent::Warm;
                self.cold_fetch_lazy(
                    uri,
                    storage_key,
                    offsets,
                    fetch_storage,
                    allow_background_fill,
                    vectors,
                )
                .await
            }
        }
    }

    /// Download `[start, start + len)` of a lazily opened `uri` into its block cache in a few
    /// parallel GETs, so a scan of that range reads from disk. Meant for a scan that reads most of
    /// the range, such as a pass over the FTS section, whose reads would otherwise each be a GET.
    /// Does nothing when `uri` is not open lazily: a whole file needs no prefetch.
    pub(crate) async fn prefetch_range(
        &self,
        uri: &SuperfileUri,
        start: u64,
        len: u64,
    ) -> Result<(), LazyByteSourceError> {
        let block_source = match self.cached.get(uri) {
            Some(entry) => match &entry.residency {
                Residency::Paged { block_source, .. } => Arc::clone(block_source),
                _ => return Ok(()),
            },
            None => return Ok(()),
        };
        block_source
            .prefetch(
                start,
                len,
                self.config.cold_fetch_chunk_bytes,
                self.config.cold_fetch_streams,
            )
            .await
    }

    /// Start the background download of `uri` from its lazy `entry`, unless the file already has
    /// one (see [`BackgroundFill`]). Only `Warm` reads call this. The vector blob, if any, is left
    /// out of the download and keeps coming from the block cache.
    pub(crate) fn maybe_spawn_background_fill(
        self: &Arc<Self>,
        uri: &SuperfileUri,
        storage_key: &str,
        entry: &CachedEntry,
        storage: Option<&Arc<dyn StorageProvider>>,
    ) {
        if skip_background_fill() || entry.has_whole_file() {
            return;
        }
        // Most Warm reads find the download already there, so look under a read lock first.
        let now_us = self.now_us();
        if self
            .fills
            .get(uri)
            .is_some_and(|fill| !fill.may_retry(now_us))
        {
            return;
        }
        // A whole copy already on disk (an earlier download landed it while this entry was being
        // opened) is what the next open maps: nothing to download.
        if self.cache_path(uri).exists() || self.hole_path(uri).exists() {
            return;
        }
        let fill = Arc::<BackgroundFill>::default();
        match self.fills.entry(*uri) {
            Entry::Occupied(current) if !current.get().may_retry(now_us) => return,
            slot => drop(slot.insert(Arc::clone(&fill))),
        }
        // Built before the task is spawned, so the download is unregistered even if the task never
        // runs.
        let exit = FillExit::new(self, *uri, fill);
        // The file may have been evicted since `entry` was looked up. Eviction cancels under the
        // entry's lock (see [`Self::remove_entry_cancelling_fill`]): either it cancelled this
        // download, or the entry is gone here.
        if !self.cached.contains_key(uri) {
            return;
        }
        // A Stream-opened (SourceOwned) entry charges only its filled blocks, so `size_bytes` is
        // not the file size. Take the size from the block source.
        let size = entry
            .block_source()
            .map(|bs| bs.size())
            .filter(|&s| s > 0)
            .unwrap_or_else(|| entry.size_bytes.load(Ordering::Acquire));
        // The vector blob stays in the block cache, so the download writes only the rest.
        let skip_vec = vector_blob_range(&entry.reader);

        // The defer window opens now, not when the task is scheduled, so a queued task cannot
        // extend it.
        let defer = PromotionDefer::start(self.config.promotion_defer_timeout);
        let uri_owned = *uri;
        let storage_uri_owned = storage_key.to_owned();
        let fetch_storage = self.resolve_storage(storage);
        // Detached, and deliberately long-lived: the fill waits for the
        // foreground's lazy readers to release before it downloads. Parenting
        // it to the query that happened to trigger it would bill the query for
        // every second of that wait.
        let fill_span = detached(debug_span!(
            "cache.background_fill",
            uri = %uri_owned.0,
            bytes = size,
            origin = OpOrigin::Maintenance.as_str(),
        ));
        tokio::spawn(
            async move {
                let result = lazy_background_fill(
                    &exit,
                    storage_uri_owned,
                    size,
                    fetch_storage,
                    skip_vec,
                    defer,
                )
                .await;
                match result {
                    Ok(()) => {}
                    // The download's own file is gone: its cache directory was removed (a
                    // dropped store's, say). Like a cancel, nothing to retry.
                    Err(DiskCacheError::Io(error)) if error.kind() == ErrorKind::NotFound => {}
                    // The budget is too small for any download. That is configuration, not a
                    // fault, so no warning.
                    Err(DiskCacheError::FillOverMemoryBudget) => {
                        tracing::debug!(target: "infino::cache", uri = %uri_owned.0, "fill: memory budget share under one chunk");
                        exit.failed();
                    }
                    // The file is gone from storage: deleted under the download, as when its
                    // table is dropped or its prefix removed. Still a failure, so the next read
                    // does not download it again, but nothing is wrong with the cache, so no
                    // warning. It is counted instead (`n_fills_gone_from_storage`), so a file
                    // missing while its table still lists it stays visible.
                    Err(DiskCacheError::Storage(StorageError::NotFound { .. })) => {
                        tracing::debug!(target: "infino::cache", uri = %uri_owned.0, "fill: the file is gone from storage");
                        exit.gone_from_storage();
                    }
                    // The entry still serves reads. A read after `FAILED_FILL_RETRY_AFTER` tries
                    // again.
                    Err(error) => {
                        tracing::warn!(target: "infino::cache", uri = %uri_owned.0, %error, "fill: download failed");
                        exit.failed();
                    }
                }
            }
            .instrument(fill_span),
        );
    }

    /// Lazy cold-fetch path. Foreground builds a reader via
    /// `SuperfileReader::open_lazy_with(StorageRangeSource)`;
    /// the file's background download (see [`BackgroundFill`]) waits for
    /// foreground lazy readers to release, then downloads the full
    /// superfile and swaps it into the entry.
    ///
    /// If `offsets` is present, the lazy source starts with a known
    /// superfile size and an optional open-batch overlay:
    ///   - with a complete `open_blob`: zero superfile-object GETs at
    ///     open time, because the manifest-part fetch already carried
    ///     the bytes.
    ///   - otherwise: the parquet tail and whichever vector / FTS open
    ///     ranges the blob lacks are fetched in one parallel batch.
    ///
    /// If `offsets` is absent, the source starts with unknown size and
    /// discovers it through the first suffix-tail fetch.
    ///
    /// A Warm open (`allow_background_fill`) reserves the whole file for its
    /// background download. When the disk budget cannot hold it, or the memory
    /// budget is too small for any download, the open goes on as a Stream open does: the
    /// entry stays lazy, charges only the blocks it reads, and later reads of
    /// the file find it in the cache. Opening the file again for each read
    /// would cost every read the footer and column metadata over again,
    /// hundreds of small range reads a file.
    ///
    /// The vector index is opened as `vectors` says.
    pub(crate) async fn cold_fetch_lazy(
        self: &Arc<Self>,
        uri: &SuperfileUri,
        storage_key: &str,
        offsets: Option<&SubsectionOffsets>,
        fetch_storage: Arc<dyn StorageProvider>,
        allow_background_fill: bool,
        vectors: Vectors,
    ) -> Result<Arc<CachedEntry>, DiskCacheError> {
        let storage_uri = storage_key.to_owned();
        // A Warm open reserves the whole file, which can evict other files. If the budget can
        // never hold the download's first chunk, the download never runs, so open as Stream.
        let chunk_bytes = self.config.cold_fetch_chunk_bytes.max(1);
        let allow_background_fill = allow_background_fill
            && fill_chunk_could_fit(
                self,
                offsets.map_or(chunk_bytes, |offsets| {
                    first_fetch_bytes(offsets.total_size, chunk_bytes, offsets.vec)
                }),
            );

        // The whole file reserved for a background download, so the entry is charged its full
        // size up front; without it the block source charges what it fills. A guard, committed
        // only once the entry is admitted: an open that errors or is dropped midway (a cancelled
        // query) gives the bytes back instead of charging the budget for an entry nobody holds.
        // The block sources are guarded until then too, for a `.blocks` file they adopt.
        let mut unadmitted = UnadmittedBlockSources {
            store: self,
            uri: *uri,
            sources: Vec::new(),
        };
        let (lazy_reader, size, whole_file, block_source) = if let Some(offsets) = offsets {
            let total_size = offsets.total_size;

            let whole_file = self
                .reserve_whole_file(allow_background_fill, total_size)
                .await;
            let eager = whole_file.is_some();

            // Build the lazy source with the size baked in (no HEAD or suffix
            // discovery), then overlay the open-time byte ranges.
            let inner: Arc<dyn LazyByteSource> = Arc::new(StorageRangeSource::with_known_size(
                Arc::clone(&fetch_storage),
                storage_uri.clone(),
                total_size,
            ));
            let block_source = BlockCachedSource::new_with_accounting(
                inner,
                Arc::downgrade(self),
                *uri,
                self.blocks_path(uri),
                !eager,
                SourceLayout {
                    fts_hole: offsets.fts,
                    aligned_region: offsets.vec,
                },
            );
            unadmitted.sources.push(Arc::clone(&block_source));
            let block_source_arc = Arc::clone(&block_source);
            let overlay = open_batch_overlay(
                Arc::clone(&fetch_storage),
                storage_uri.clone(),
                offsets,
                block_source,
            )
            .await?;
            let source: Arc<dyn LazyByteSource> = Arc::new(overlay);

            // Every internal read inside `open_lazy_with` (parquet tail,
            // vec subsection head, fts subsection) hits the overlay sync
            // when the open batch is present. Lazy opens intentionally
            // skip full CRC scans: verifying every subsection would force
            // whole-superfile range reads, defeating the lazy/open-batch
            // path. Eager cache promotion can still verify when it
            // materializes the full superfile.
            let lazy_reader = SuperfileReader::open_lazy_as(Arc::clone(&source), vectors).await?;
            (lazy_reader, total_size, whole_file, block_source_arc)
        } else {
            // Unknown-size path: avoid the cold-open HEAD round-trip.
            // The first `tail()` inside `open_lazy_with` is a native
            // suffix-range GET that returns both footer bytes and total
            // object size, then patches the source's size atomic. The size
            // is known only after the open, so a Warm open reserves after
            // it; when the budget cannot hold the file, the source built to
            // ride on that reservation is dropped and the file is opened
            // once more as a Stream open, charging its own blocks (the
            // blocks the first open wrote are adopted when their index has
            // landed, fetched again otherwise).
            let opened = self
                .open_lazy_unknown_size(
                    uri,
                    &storage_uri,
                    &fetch_storage,
                    !allow_background_fill,
                    &mut unadmitted,
                    vectors,
                )
                .await?;
            let whole_file = self
                .reserve_whole_file(allow_background_fill, opened.1)
                .await;

            let (lazy_reader, size, block_source) = if allow_background_fill && whole_file.is_none()
            {
                drop(opened);
                self.open_lazy_unknown_size(
                    uri,
                    &storage_uri,
                    &fetch_storage,
                    true,
                    &mut unadmitted,
                    vectors,
                )
                .await?
            } else {
                opened
            };
            (lazy_reader, size, whole_file, block_source)
        };

        let eager = whole_file.is_some();

        // A Stream open, or a Warm open the budget could not hold whole, charges only the blocks
        // it fills (SourceOwned), so a fanout over many superfiles does not reserve them all in
        // full and evict live peers. A Warm open the budget holds will download the whole file,
        // and has reserved the full size above.
        let lazy_reader = Arc::new(lazy_reader);
        let (size_bytes, accounting) = if eager {
            (Arc::new(AtomicU64::new(size)), EntryAccounting::Eager)
        } else {
            (
                block_source.filled_bytes_handle(),
                EntryAccounting::SourceOwned,
            )
        };
        let entry = Arc::new(CachedEntry {
            heap: OnceLock::new(),
            reader: Arc::clone(&lazy_reader),
            residency: Residency::Paged {
                block_source: Arc::clone(&block_source),
            },
            size_bytes,
            accounting,
            last_access_us: AtomicU64::new(self.now_us()),
        });
        self.n_cold_fetches.fetch_add(1, Ordering::AcqRel);

        // Admission may return an existing whole file instead; serve what it returns. Either way
        // admission takes the reserved bytes over: the new entry holds them, or admission
        // releases them when a whole file already holds the slot.
        let admitted = self.admit_entry(*uri, Arc::clone(&entry));
        if let Some(reservation) = whole_file {
            reservation.commit();
        }
        if Arc::ptr_eq(&admitted, &entry) {
            unadmitted.admitted();
        }

        Ok(admitted)
    }

    /// A lazy open of `storage_uri` whose size is not known up front: the first `tail()` inside
    /// `open_lazy_with` is a suffix-range GET that returns the footer bytes and the object's size.
    /// `owns_accounting` is the block source's (see [`BlockCachedSource::new_with_accounting`]),
    /// and the source joins `unadmitted`. Returns the reader, the size the open discovered and the
    /// block source it reads through.
    async fn open_lazy_unknown_size(
        self: &Arc<Self>,
        uri: &SuperfileUri,
        storage_uri: &str,
        fetch_storage: &Arc<dyn StorageProvider>,
        owns_accounting: bool,
        unadmitted: &mut UnadmittedBlockSources<'_>,
        vectors: Vectors,
    ) -> Result<(SuperfileReader, u64, Arc<BlockCachedSource>), DiskCacheError> {
        let range_src: Arc<dyn LazyByteSource> = Arc::new(StorageRangeSource::with_unknown_size(
            Arc::clone(fetch_storage),
            storage_uri.to_owned(),
        ));
        let block_source = BlockCachedSource::new_with_accounting(
            range_src,
            Arc::downgrade(self),
            *uri,
            self.blocks_path(uri),
            owns_accounting,
            // No manifest hints here, so the layout is unknown.
            SourceLayout::ALL_ALIGNED,
        );
        unadmitted.sources.push(Arc::clone(&block_source));
        let source: Arc<dyn LazyByteSource> = Arc::clone(&block_source) as Arc<dyn LazyByteSource>;
        let lazy_reader = SuperfileReader::open_lazy_as(Arc::clone(&source), vectors).await?;
        let size = source.size();
        Ok((lazy_reader, size, block_source))
    }

    /// Download the whole file to local disk and admit it as a mapped entry. What a `Load` miss
    /// uses.
    pub(crate) async fn cold_fetch(
        &self,
        uri: &SuperfileUri,
        storage_key: &str,
        fetch_storage: Arc<dyn StorageProvider>,
    ) -> Result<Arc<CachedEntry>, DiskCacheError> {
        let storage_uri = storage_key.to_owned();
        let head = fetch_storage.head(&storage_uri).await?;
        let size = head.size;

        // Reserve budget (CAS-loop with eviction on miss).
        let reservation = self.reserve(size).await?;

        // Pump bytes from storage to a sparse destination.
        let tmp = self.tmp_path(uri);
        let final_path = self.cache_path(uri);
        self.cold_fetch_to_disk(&fetch_storage, &storage_uri, &tmp, size)
            .await?;

        // A landing: the whole superfile has just been written to local disk,
        // the one copy nothing else guards. Verify it once here rather than
        // on every open of it hereafter.
        //
        // Before the promote, not after, and that order is the whole of it.
        // A file that fails here must never reach the name a later read — or
        // a later process scanning this directory — would adopt, because
        // adoption does not re-check it. The two other fill paths verify
        // their tempfile for the same reason; the mmap survives the rename,
        // since it is the same inode under a new name.
        let (mmap, bytes) = mmap_readonly_with_handle(&tmp).map_err(DiskCacheError::Io)?;
        let reader = match open_mapped_reader(
            &mmap,
            bytes,
            None,
            OpenOptions {
                verify_crc: self.config.crc_verification.verifies_on_landing(),
            },
        ) {
            Ok(reader) => reader,
            Err(error) => {
                let _ = fs::remove_file(&tmp);
                return Err(error.into());
            }
        };
        tokio::fs::rename(&tmp, &final_path).await?;
        let entry = self.build_mmap_entry(Arc::new(reader), mmap, size, None);

        let entry = self.admit_entry(*uri, entry);
        self.n_cold_fetches.fetch_add(1, Ordering::AcqRel);

        reservation.commit();

        Ok(entry)
    }

    /// Fetch `size` bytes from `storage_uri` into `dest_path` via parallel range-GETs. Each chunk
    /// is its own spawned task capped by a semaphore; positioned (`pwrite`) writes go straight to
    /// the file with no shared lock. Foreground path: a query is waiting on the whole file.
    pub(crate) async fn cold_fetch_to_disk(
        &self,
        fetch_storage: &Arc<dyn StorageProvider>,
        storage_uri: &str,
        dest_path: &Path,
        size: u64,
    ) -> Result<(), DiskCacheError> {
        let n_streams = self.config.cold_fetch_streams.max(1);
        // Fixed chunk size — do NOT scale with `size`. Peak
        // in-flight memory is `n_streams × chunk_size`
        // regardless of superfile size, because the per-fill
        // semaphore below caps concurrent chunks at `n_streams`.
        let chunk_size = self.config.cold_fetch_chunk_bytes.max(1);

        // Preallocate the destination as a plain `std::fs::File`
        // so chunk writers can use positioned (`pwrite`) writes
        // off the async reactor without a shared file lock.
        let file = {
            let f = fs::OpenOptions::new()
                .write(true)
                .create(true)
                .truncate(true)
                .open(dest_path)?;
            f.set_len(size)?;
            Arc::new(f)
        };

        let n_chunks = if size == 0 {
            0
        } else {
            size.div_ceil(chunk_size)
        };
        // Per-fill concurrency cap: at most `n_streams` chunks
        // hold their fetched `Bytes` resident at once.
        let stream_sem = Arc::new(tokio::sync::Semaphore::new(n_streams));
        let mut joins = Vec::with_capacity(n_chunks as usize);
        for i in 0..n_chunks {
            let start = i * chunk_size;
            let end = (start + chunk_size).min(size);
            let storage = Arc::clone(fetch_storage);
            let file = Arc::clone(&file);
            let uri = storage_uri.to_string();
            let stream_sem = Arc::clone(&stream_sem);
            joins.push(tokio::spawn(
                async move {
                    let _permit = stream_sem.acquire_owned().await.map_err(|e| {
                        DiskCacheError::SuperfileOpen(format!("stream semaphore closed: {e}"))
                    })?;
                    fetch_and_pwrite(&storage, &uri, &file, start, end, false, None).await
                }
                .in_current_span(),
            ));
        }
        for h in joins {
            h.await
                .map_err(|e| DiskCacheError::SuperfileOpen(format!("join error: {e}")))??;
        }
        spawn_blocking(carry_span(move || file.sync_all()))
            .await
            .map_err(|e| DiskCacheError::SuperfileOpen(format!("fsync join: {e}")))??;
        Ok(())
    }
}

pub(crate) struct PromotionWaitGuard<'a>(&'a AtomicU64);

impl<'a> PromotionWaitGuard<'a> {
    pub(crate) fn new(counter: &'a AtomicU64) -> Self {
        counter.fetch_add(1, Ordering::AcqRel);
        Self(counter)
    }
}

impl Drop for PromotionWaitGuard<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Background finalizer for the hybrid cold-fetch. Awaits all pwrites, fsyncs the tempfile, mmaps
/// it, and swaps the buffered entry for the mmap-backed one (the install renames the file into the
/// cache). On failure, drops the buffered entry and its budget, and the tempfile.
async fn finalize_to_mmap(
    store: Arc<DiskCacheStore>,
    uri: SuperfileUri,
    tmp_path: PathBuf,
    final_path: PathBuf,
    file: Arc<tokio::sync::Mutex<tokio::fs::File>>,
    pwrite_handles: Vec<oneshot::Receiver<JoinHandle<Result<(), DiskCacheError>>>>,
    size: u64,
    owner: Weak<SuperfileReader>,
) -> Result<(), DiskCacheError> {
    let res: Result<(), DiskCacheError> = async {
        // 1. Resolve every pwrite handle through its oneshot,
        //    then await the underlying join.
        for recv in pwrite_handles {
            let handle = recv
                .await
                .map_err(|e| DiskCacheError::SuperfileOpen(format!("pwrite handle: {e}")))?;
            handle
                .await
                .map_err(|e| DiskCacheError::SuperfileOpen(format!("pwrite join: {e}")))??;
        }
        // 2. fsync + drop the file before rename.
        {
            let mut guard = file.lock().await;
            guard.flush().await?;
            guard.sync_all().await?;
        }
        drop(file);
        // A landing: the finalizer has just completed the file on disk.
        let (mmap, bytes) = mmap_readonly_with_handle(&tmp_path)?;
        let reader = open_mapped_reader(
            &mmap,
            bytes,
            None,
            OpenOptions {
                verify_crc: store.config.crc_verification.verifies_on_landing(),
            },
        )?;
        // Swap in over the buffered entry, which already carries the whole-size charge. The
        // finalizer reserved nothing of its own.
        let entry = store.build_mmap_entry(Arc::new(reader), mmap, size, None);
        store.install_promoted_entry(
            uri,
            entry,
            &tmp_path,
            &final_path,
            // The entry it promotes, or any lazy one; never someone else's whole file.
            |current| is_mine(current, &owner) || !current.has_whole_file(),
            0,
        );
        Ok::<(), DiskCacheError>(())
    }
    .await;
    if res.is_err() {
        // Drop only the entry this finalizer was promoting, and its partial download.
        if let Some((_, mine)) = store
            .cached
            .remove_if(&uri, |_, entry| is_mine(entry, &owner))
        {
            store.release_entry_accounting(&mine);
        }
        let _ = fs::remove_file(&tmp_path);
    }
    res
}

/// The `(offset, len)` ranges of `wanted` that no entry of `blob`
/// covers whole — what the open wave still has to fetch when the
/// manifest inlined only part of the open batch.
fn uncovered_ranges(blob: &[(u64, Vec<u8>)], wanted: &[(u64, u64)]) -> Vec<(u64, u64)> {
    wanted
        .iter()
        .copied()
        .filter(|&(off, len)| {
            len > 0
                && !blob
                    .iter()
                    .any(|(start, bytes)| *start <= off && off + len <= *start + bytes.len() as u64)
        })
        .collect()
}

/// The open batch of a lazy open over `inner`, a range source of the object
/// `offsets` describes, in an overlay in front of it. Whatever the manifest
/// part carried in its open blob rides straight in; the rest, the parquet
/// tail and any open range the writer left out of the blob because copying
/// it into every manifest read would cost more than the round trip (a large
/// vector index, or the term dictionary an older writer recorded as an open
/// range), is fetched over the wire in one parallel wave. A complete blob
/// means zero open-time GETs against the object. Older or incomplete hints
/// fall back to fixed headers; the readers then discover the rest. Shared by
/// the disk cache's lazy open and the cacheless fallback, so both open a
/// superfile with the same round trips.
pub(crate) async fn open_batch_overlay(
    storage: Arc<dyn StorageProvider>,
    storage_uri: String,
    offsets: &SubsectionOffsets,
    inner: Arc<dyn LazyByteSource>,
) -> Result<PrefetchedSource, StorageError> {
    let total_size = offsets.total_size;
    let ((parquet_tail_start, parquet_tail_len), vec_ranges, fts_ranges) =
        open_batch_ranges(offsets);
    let mut overlay = PrefetchedSource::new(inner);
    for (off, bytes) in &offsets.open_blob {
        overlay.install(*off, Bytes::copy_from_slice(bytes));
    }
    let tail_range = (parquet_tail_start, parquet_tail_len);
    let tail_missing =
        parquet_tail_len > 0 && !uncovered_ranges(&offsets.open_blob, &[tail_range]).is_empty();
    let vec_missing = uncovered_ranges(&offsets.open_blob, &vec_ranges);
    let fts_missing = uncovered_ranges(&offsets.open_blob, &fts_ranges);
    if tail_missing || !vec_missing.is_empty() || !fts_missing.is_empty() {
        let storage_for_parquet = Arc::clone(&storage);
        let storage_for_vec = Arc::clone(&storage);
        let storage_for_fts = Arc::clone(&storage);
        let parquet_uri = storage_uri.clone();
        let vec_uri = storage_uri.clone();
        let fts_uri = storage_uri.clone();

        let parquet_fut = async move {
            if !tail_missing {
                return Ok::<_, StorageError>(Bytes::new());
            }
            storage_for_parquet
                .get_range(&parquet_uri, parquet_tail_start..total_size)
                .await
        };
        let vec_fut = async move { fetch_hint_ranges(storage_for_vec, vec_uri, vec_missing).await };
        let fts_fut = async move { fetch_hint_ranges(storage_for_fts, fts_uri, fts_missing).await };

        let (parquet_bytes, vec_pre, fts_pre) = futures::try_join!(parquet_fut, vec_fut, fts_fut)?;
        if !parquet_bytes.is_empty() {
            overlay.install(parquet_tail_start, parquet_bytes);
        }
        for (off, bytes) in vec_pre {
            overlay.install(off, bytes);
        }
        for (off, bytes) in fts_pre {
            overlay.install(off, bytes);
        }
    }
    Ok(overlay)
}

/// Whether the manifest entry `offsets` belongs to carries its whole open batch inline, so the
/// open over [`open_batch_overlay`] fetches nothing from the object: the parquet tail and every
/// vector and FTS open range lie within its open blob.
pub(crate) fn open_batch_inline(offsets: &SubsectionOffsets) -> bool {
    let (tail, vec_ranges, fts_ranges) = open_batch_ranges(offsets);
    (tail.1 == 0 || uncovered_ranges(&offsets.open_blob, &[tail]).is_empty())
        && uncovered_ranges(&offsets.open_blob, &vec_ranges).is_empty()
        && uncovered_ranges(&offsets.open_blob, &fts_ranges).is_empty()
}

/// The ranges a lazy open of the object `offsets` describes reads, as `(offset, len)`: the
/// parquet tail, then the vector and the FTS open ranges.
fn open_batch_ranges(
    offsets: &SubsectionOffsets,
) -> ((u64, u64), Vec<(u64, u64)>, Vec<(u64, u64)>) {
    let total_size = offsets.total_size;
    // Match `SuperfileReader::open_lazy_with`'s parquet tail
    // speculation length so the overlay covers the entire
    // upcoming `source.tail()` call.
    let parquet_tail_len = DEFAULT_TAIL_SPECULATIVE_BYTES.min(total_size);
    let parquet_tail_start = total_size.saturating_sub(parquet_tail_len);

    // Seed the inner lazy readers with exact open-time metadata
    // when the manifest carries it. Older/incomplete hints fall
    // back to fixed headers; the readers then discover the rest.
    let vec_ranges = if !offsets.vec_open_ranges.is_empty() {
        offsets.vec_open_ranges.clone()
    } else {
        match offsets.vec {
            Some((off, len)) if len > 0 => {
                vec![(off, VECTOR_OPEN_HEADER_FALLBACK_BYTES.min(len))]
            }
            _ => Vec::new(),
        }
    };
    let fts_ranges = if !offsets.fts_open_ranges.is_empty() {
        offsets.fts_open_ranges.clone()
    } else {
        match offsets.fts {
            Some((off, len)) if len > 0 => {
                vec![(off, FTS_OPEN_HEADER_FALLBACK_BYTES.min(len))]
            }
            _ => Vec::new(),
        }
    };
    (
        (parquet_tail_start, parquet_tail_len),
        vec_ranges,
        fts_ranges,
    )
}

async fn fetch_hint_ranges(
    storage: Arc<dyn StorageProvider>,
    storage_uri: String,
    ranges: Vec<(u64, u64)>,
) -> Result<Vec<(u64, Bytes)>, StorageError> {
    try_join_all(
        ranges
            .into_iter()
            .filter(|&(_, len)| len > 0)
            .map(|(off, len)| {
                let storage = Arc::clone(&storage);
                let storage_uri = storage_uri.clone();
                async move {
                    let bytes = storage.get_range(&storage_uri, off..off + len).await?;
                    Ok::<_, StorageError>((off, bytes))
                }
            }),
    )
    .await
}

fn background_store_abandoned(store: &Arc<DiskCacheStore>) -> bool {
    Arc::strong_count(store) == 1
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BackgroundFillOutcome {
    Complete,
    Paused,
    Abandoned,
    /// No memory for the next chunk and no chunk in flight to give some back. The caller waits
    /// holding the store only weakly, so a dropped store's download ends, then resumes from the
    /// chunks already written.
    ShortOfMemory,
}

/// Whether nobody wants a background download any more: its store was dropped or it was cancelled.
fn download_unwanted(store: &Arc<DiskCacheStore>, fill: &BackgroundFill) -> bool {
    background_store_abandoned(store) || fill.is_cancelled()
}

/// Whether a background download must stop now: `Abandoned` when nobody wants it
/// ([`download_unwanted`]), `Paused` when a query holds its file inside the defer window.
fn download_interrupted(
    store: &Arc<DiskCacheStore>,
    uri: &SuperfileUri,
    fill: &BackgroundFill,
    defer: PromotionDefer,
) -> Option<BackgroundFillOutcome> {
    if download_unwanted(store, fill) {
        Some(BackgroundFillOutcome::Abandoned)
    } else if defer.yields_to(store, uri) {
        Some(BackgroundFillOutcome::Paused)
    } else {
        None
    }
}

/// Stop a download for `stop`. A pause starts no new chunk but lets the chunks in flight finish
/// and marks them written, so the resume does not fetch them again: the query that paused it
/// competes for storage bandwidth with at most those chunks. An abandoned download drops them. A
/// pause cancelled, or whose store is dropped, while it waits drops the rest once a chunk
/// finishes, as the download itself notices only between chunks. A chunk that fails while the
/// pause waits fails the download, as it does when not paused.
async fn stop_download(
    store: &Arc<DiskCacheStore>,
    fill: &BackgroundFill,
    stop: BackgroundFillOutcome,
    in_flight: &mut FuturesUnordered<impl Future<Output = Result<u64, DiskCacheError>>>,
    filled: &mut [bool],
) -> Result<BackgroundFillOutcome, DiskCacheError> {
    if stop == BackgroundFillOutcome::Paused {
        #[cfg(test)]
        fill.drain_entered.notify_one();
        while let Some(chunk) = in_flight.next().await {
            filled[chunk? as usize] = true;
            if download_unwanted(store, fill) {
                return Ok(BackgroundFillOutcome::Abandoned);
            }
        }
    }
    Ok(stop)
}

/// Fetch one byte range and pwrite it into `file` at `range_start`. The positioned write runs on
/// the blocking pool, off the async reactor. `background` tags the GET so meters attribute it to
/// fill rather than to a foreground query. Shared by both byte pumps.
///
/// `memory` is the budget charge for the fetched bytes. The write moves it in with the bytes and
/// drops both together, so the charge lasts until the bytes are freed even when the caller drops
/// this future mid-write (an abandoned or failed download): the write itself still runs to the end.
async fn fetch_and_pwrite(
    storage: &Arc<dyn StorageProvider>,
    uri: &str,
    file: &Arc<fs::File>,
    range_start: u64,
    range_end: u64,
    background: bool,
    memory: Option<Arc<ColdReadPermit>>,
) -> Result<(), DiskCacheError> {
    let get = storage.get_range(uri, range_start..range_end);
    let bytes = if background {
        scope_background(get).await?
    } else {
        get.await?
    };
    let file = Arc::clone(file);
    spawn_blocking(carry_span(move || {
        let written = file.write_all_at(&bytes, range_start);
        drop(bytes);
        drop(memory);
        written
    }))
    .await
    .map_err(|error| DiskCacheError::SuperfileOpen(format!("write join: {error}")))??;
    Ok(())
}

async fn cold_fetch_to_disk_cancelable(
    store: &Arc<DiskCacheStore>,
    uri: &SuperfileUri,
    fill: &BackgroundFill,
    fetch_storage: &Arc<dyn StorageProvider>,
    storage_uri: &str,
    dest_path: &Path,
    size: u64,
    filled: &mut Vec<bool>,
    skip_vec: Option<(u64, u64)>,
    defer: PromotionDefer,
) -> Result<BackgroundFillOutcome, DiskCacheError> {
    let n_streams = store.config.cold_fetch_streams.max(1);
    let chunk_size = store.config.cold_fetch_chunk_bytes.max(1);
    let n_chunks = if size == 0 {
        0
    } else {
        size.div_ceil(chunk_size)
    };
    // `filled` is the resume cursor, owned by the caller across pause/resume:
    // an entry is `true` once its chunk is durably written. On the first
    // attempt it is empty; size it and truncate the destination. On a resume
    // (a same-URI reader paused the previous attempt) it carries the
    // already-written chunks, so the fetch skips them instead of
    // re-downloading the whole object from byte 0.
    let first_attempt = filled.len() != n_chunks as usize;
    if first_attempt {
        filled.clear();
        filled.resize(n_chunks as usize, false);
    }
    let file = {
        let mut opts = fs::OpenOptions::new();
        // A resume opens only the partial file it wrote. If that file is gone, it fails with
        // `NotFound` instead of creating an empty file and skipping the chunks the cursor marks
        // written.
        opts.write(true).create(first_attempt);
        if first_attempt {
            opts.truncate(true);
        }
        let file = opts.open(dest_path)?;
        if first_attempt {
            file.set_len(size)?;
        }
        Arc::new(file)
    };

    let mut next_chunk = 0u64;
    let mut in_flight = FuturesUnordered::new();

    // At most `n_streams` chunks are in flight, each charged to the memory budget from its GET
    // until it is written. Stop promptly when the store that wants the download is dropped.
    loop {
        while next_chunk < n_chunks && in_flight.len() < n_streams {
            // Skip chunks a prior attempt already wrote (resume cursor).
            if filled[next_chunk as usize] {
                next_chunk += 1;
                continue;
            }
            if let Some(stop) = download_interrupted(store, uri, fill, defer) {
                return stop_download(store, fill, stop, &mut in_flight, filled).await;
            }
            let chunk_idx = next_chunk;
            let start = chunk_idx * chunk_size;
            let end = (start + chunk_size).min(size);
            // Vector blob stays on the block cache: leave those bytes sparse
            // in the fill file (no GET). Parquet + FTS ranges still download.
            let fetch_ranges = chunk_fetch_ranges(start, end, skip_vec);
            if fetch_ranges.is_empty() {
                filled[chunk_idx as usize] = true;
                next_chunk += 1;
                continue;
            }
            // The chunk sits in memory from its GET until it is written, so charge it to the
            // budget first. Without room, wait for memory instead of stopping: the download has
            // reserved its disk already, maybe by evicting other files, and may have chunks
            // written. With chunks in flight, wait for them to be written and give memory back
            // (the `select!` below); with none, the caller waits (`ShortOfMemory`). Whether a
            // download starts at all is decided before its disk is reserved (`fill_chunk_fits`).
            let memory = match reserve_fill_chunk(store, fetched_bytes(&fetch_ranges)) {
                Ok(memory) => memory.map(Arc::new),
                Err(_) if in_flight.is_empty() => {
                    return Ok(BackgroundFillOutcome::ShortOfMemory);
                }
                Err(_) => break,
            };
            let storage = Arc::clone(fetch_storage);
            let file = Arc::clone(&file);
            let key = storage_uri.to_string();
            // Fill GETs are tagged background (see `fetch_and_pwrite`) so query-window meters
            // attribute only foreground lazy/probe GETs to the cold query cost.
            in_flight.push(async move {
                for (range_start, range_end) in fetch_ranges {
                    let memory = memory.clone();
                    fetch_and_pwrite(&storage, &key, &file, range_start, range_end, true, memory)
                        .await?;
                }
                Ok::<u64, DiskCacheError>(chunk_idx)
            });
            next_chunk += 1;
        }
        if next_chunk == n_chunks && in_flight.is_empty() {
            break;
        }

        let foreground = foreground_notify().notified();
        tokio::pin!(foreground);
        let _ = foreground.as_mut().enable();
        if let Some(stop) = download_interrupted(store, uri, fill, defer) {
            return stop_download(store, fill, stop, &mut in_flight, filled).await;
        }
        tokio::select! {
            biased;
            _ = &mut foreground => {
                // A query started: re-check same-URI hold. Unrelated fills
                // (file not in use) fall through and keep downloading.
                if let Some(stop) = download_interrupted(store, uri, fill, defer) {
                    return stop_download(store, fill, stop, &mut in_flight, filled).await;
                }
            }
            // Mark the chunk written only once its write completes: the resume skips marked
            // chunks, so marking one early would leave zeros in the file.
            Some(result) = in_flight.next(), if !in_flight.is_empty() => {
                filled[result? as usize] = true;
            }
        }
        if background_store_abandoned(store) {
            return Ok(BackgroundFillOutcome::Abandoned);
        }
    }

    if let Some(stop) = download_interrupted(store, uri, fill, defer) {
        return Ok(stop);
    }
    spawn_blocking(carry_span(move || file.sync_all()))
        .await
        .map_err(|error| DiskCacheError::SuperfileOpen(format!("fsync join: {error}")))??;
    Ok(BackgroundFillOutcome::Complete)
}

/// Reserve memory for a download chunk of `bytes` from the store's fill budget, within
/// [`FILL_BUDGET_SHARE_PERCENT`]. Held as a cold read, so a query's cold read refused for room
/// waits for the chunk to be written instead of failing. `Ok(None)` when the store has no budget.
fn reserve_fill_chunk(
    store: &DiskCacheStore,
    bytes: u64,
) -> Result<Option<ColdReadPermit>, DiskCacheError> {
    let Some(budget) = &store.config.fill_memory_budget else {
        return Ok(None);
    };
    budget
        .try_admit_background(saturating_usize(bytes), FILL_BUDGET_SHARE_PERCENT)
        .map(Some)
        .ok_or(DiskCacheError::FillOverMemoryBudget)
}

/// Whether a download chunk of `bytes` has memory now, as [`reserve_fill_chunk`] would find it.
fn fill_chunk_fits(store: &DiskCacheStore, bytes: u64) -> bool {
    #[cfg(test)]
    store.fill_memory_checks.fetch_add(1, Ordering::Relaxed);
    fill_budget_allows(store, bytes, ConnectionMemoryBudget::fits_background)
}

/// Whether a download chunk of `bytes` could ever get memory: false only when the budget is
/// too small for any download.
fn fill_chunk_could_fit(store: &DiskCacheStore, bytes: u64) -> bool {
    fill_budget_allows(store, bytes, ConnectionMemoryBudget::share_holds)
}

/// Runs `check` on the store's fill budget. Always true with no budget or nothing to fetch.
fn fill_budget_allows(
    store: &DiskCacheStore,
    bytes: u64,
    check: impl FnOnce(&ConnectionMemoryBudget, usize, usize) -> bool,
) -> bool {
    bytes == 0
        || store
            .config
            .fill_memory_budget
            .as_ref()
            .is_none_or(|budget| check(budget, saturating_usize(bytes), FILL_BUDGET_SHARE_PERCENT))
}

/// `bytes` as a `usize`, capped at `usize::MAX` where it does not fit.
fn saturating_usize(bytes: u64) -> usize {
    usize::try_from(bytes).unwrap_or(usize::MAX)
}

/// Is `entry` the one the hybrid finalizer is promoting? Same reader, by pointer.
fn is_mine(entry: &CachedEntry, owner: &Weak<SuperfileReader>) -> bool {
    owner
        .upgrade()
        .is_some_and(|mine| Arc::ptr_eq(&entry.reader, &mine))
}

/// Diagnostic gate for measuring lazy foreground reads without promotion,
/// from `diagnostics.disable_background_fill` (YAML-only; no env override).
pub(crate) fn skip_background_fill() -> bool {
    global_config().diagnostics.disable_background_fill
}

/// Ends a background download however it ends, even when its task never ran: unregisters it so
/// a later read can start a new one, gives back what it reserved, and deletes the partial file. A
/// failed download stays registered (see [`BackgroundFill::may_retry`]).
struct FillExit {
    store: Weak<DiskCacheStore>,
    uri: SuperfileUri,
    fill: Arc<BackgroundFill>,
    tmp: PathBuf,
}

impl FillExit {
    /// Count `fill`, just registered for `uri`, as running, and take over its ending.
    fn new(store: &Arc<DiskCacheStore>, uri: SuperfileUri, fill: Arc<BackgroundFill>) -> Self {
        store.fills_running.fetch_add(1, Ordering::AcqRel);
        Self {
            store: Arc::downgrade(store),
            uri,
            fill,
            tmp: store.tmp_path(&uri),
        }
    }

    /// Mark the download failed: it stays registered, so the file is not downloaded again before
    /// [`FAILED_FILL_RETRY_AFTER`].
    fn failed(&self) {
        if let Some(store) = self.store.upgrade() {
            let _ = self.fill.failed_at_us.set(store.now_us());
        }
    }

    /// Mark the download failed because its file is gone from storage, and count it in
    /// [`CacheStats::n_fills_gone_from_storage`](super::CacheStats::n_fills_gone_from_storage).
    fn gone_from_storage(&self) {
        if let Some(store) = self.store.upgrade() {
            let _ = self.fill.failed_at_us.set(store.now_us());
            store
                .n_fills_gone_from_storage
                .fetch_add(1, Ordering::AcqRel);
        }
    }
}

impl Drop for FillExit {
    fn drop(&mut self) {
        // A dropped store took the reservation with it.
        if let Some(store) = self.store.upgrade() {
            if self.fill.failed_at_us.get().is_none() {
                // Only this download: a cancel unregisters it at once, and a newer one for the same
                // file must stay.
                store
                    .fills
                    .remove_if(&self.uri, |_, fill| Arc::ptr_eq(fill, &self.fill));
            }
            self.fill.downloading.store(false, Ordering::Release);
            store.release_block_bytes(self.fill.reserved.swap(0, Ordering::AcqRel));
            store.fills_running.fetch_sub(1, Ordering::AcqRel);
        }
        let _ = fs::remove_file(&self.tmp);
    }
}

/// Wait for memory for the first chunk, then a download slot, so a download a merge holds back
/// takes no slot. One waiter per slot polls; the rest queue in order. `None` once unwanted.
async fn wait_for_memory_then_slot(
    weak_store: &Weak<DiskCacheStore>,
    uri: &SuperfileUri,
    fill: &BackgroundFill,
    bytes: u64,
) -> Result<Option<(Arc<DiskCacheStore>, OwnedSemaphorePermit)>, DiskCacheError> {
    let wanted = || {
        weak_store
            .upgrade()
            .filter(|store| store.fill_can_install(uri, fill))
    };
    let Some((waiters, slots)) = wanted().map(|store| {
        (
            Arc::clone(&store.fill_memory_waiters),
            Arc::clone(&store.prefetch_semaphore),
        )
    }) else {
        return Ok(None);
    };
    // A download nobody wants any more leaves this queue only at its front, costing its task's
    // memory until then.
    let _waiting = waiters.acquire_owned().await.map_err(semaphore_closed)?;
    loop {
        let Some(store) = wanted() else {
            return Ok(None);
        };
        if !fill_chunk_fits(&store, bytes) {
            drop(store);
            sleep(FILL_MEMORY_RETRY_INTERVAL).await;
            continue;
        }
        drop(store);
        let slot = Arc::clone(&slots)
            .acquire_owned()
            .await
            .map_err(semaphore_closed)?;
        let Some(store) = wanted() else {
            return Ok(None);
        };
        // Memory taken while the slot was waited for: give the slot back and wait again.
        if fill_chunk_fits(&store, bytes) {
            return Ok(Some((store, slot)));
        }
    }
}

fn semaphore_closed(error: AcquireError) -> DiskCacheError {
    DiskCacheError::SuperfileOpen(format!("prefetch semaphore closed: {error}"))
}

/// The background download of a file (see [`BackgroundFill`]), step by step:
/// 1. wait until no query holds the file, or `defer` runs out;
/// 2. wait for memory for its first chunk, then for a download slot;
/// 3. reserve what the file's entry has not reserved already: the file minus its vector blob when
///    `skip_vec` leaves the blob in the block cache (see [`HoleFallbackSource`]);
/// 4. download, pausing while a query reads the file inside `defer`;
/// 5. swap the file into its lazy entry, or, with no entry, leave it on disk for the next read.
async fn lazy_background_fill(
    exit: &FillExit,
    storage_uri: String,
    size: u64,
    fetch_storage: Arc<dyn StorageProvider>,
    skip_vec: Option<(u64, u64)>,
    defer: PromotionDefer,
) -> Result<(), DiskCacheError> {
    let FillExit {
        store: weak_store,
        uri,
        fill,
        tmp,
    } = exit;

    // Hold the store only weakly while waiting: a queue can hold a download for every file a scan
    // touched, and must not keep a dropped store alive.
    let Some(store) = FillWaiters::park(weak_store, uri, fill, defer, FillWait::Release).await
    else {
        return Ok(());
    };
    if !store.fill_can_install(uri, fill) {
        return Ok(());
    }
    let chunk_bytes = store.config.cold_fetch_chunk_bytes.max(1);
    let first_chunk = first_fetch_bytes(size, chunk_bytes, skip_vec);
    if !fill_chunk_could_fit(&store, first_chunk) {
        return Err(DiskCacheError::FillOverMemoryBudget);
    }
    drop(store);
    // Wait for memory before reserving disk, since reserving disk can evict other files. Failing
    // instead would leave the file to range reads until a later read restarts the download.
    let Some((store, _prefetch_permit)) =
        wait_for_memory_then_slot(weak_store, uri, fill, first_chunk).await?
    else {
        return Ok(());
    };
    // From here the idle cap keeps the file's entry, so the entry's Warm reservation covers the
    // download (see `reclaimable_lazy_entry`). With no entry, nobody has the file open: the
    // download reserves the whole file it will leave on disk, from free space only.
    // Set the flag before reading the entry: the cap checks it under the entry's lock.
    fill.downloading.store(true, Ordering::Release);
    let reserved = match store.entry_whole_file_charge(uri) {
        Some(held) => {
            // The vector blob stays in the block cache, so the download writes only the rest.
            let file_bytes = skip_vec.map_or(size, |(_, vec_len)| size.saturating_sub(vec_len));
            // Past the defer window, files a statement still holds cannot be evicted for the
            // room. With none, skip the download as a Warm open with no room stays lazy: it is
            // not a failure, so a later statement that arms the file and decodes its rows tries
            // again.
            match store
                .reserve_for_fill(uri, fill, file_bytes.saturating_sub(held), true)
                .await
            {
                Err(DiskCacheError::BudgetExceeded) => false,
                reserved => reserved?,
            }
        }
        None => store.reserve_for_fill(uri, fill, size, false).await?,
    };
    if !reserved {
        return Ok(());
    }
    drop(store);
    // Resume cursor: chunks durably written so far, preserved across
    // pause/resume so a same-URI reader interrupting the fill costs only
    // the unfinished chunks rather than a re-download of the whole object.
    let mut filled: Vec<bool> = Vec::new();
    let store = loop {
        let Some(store) =
            FillWaiters::park(weak_store, uri, fill, defer, FillWait::Quiescence).await
        else {
            return Ok(());
        };
        // Cancelled, or a whole copy is cached: the download would be thrown away.
        if !store.fill_can_install(uri, fill) {
            return Ok(());
        }
        let outcome = cold_fetch_to_disk_cancelable(
            &store,
            uri,
            fill,
            &fetch_storage,
            &storage_uri,
            tmp,
            size,
            &mut filled,
            skip_vec,
            defer,
        )
        .await?;
        match outcome {
            BackgroundFillOutcome::Complete => break store,
            // Keep the partial `tmp` and the `filled` cursor: the next attempt resumes from the
            // first unwritten chunk. The store is dropped here, so it is not held while parked.
            BackgroundFillOutcome::Paused => {}
            BackgroundFillOutcome::Abandoned => return Ok(()),
            // Wait without the store, so dropping the table ends it; keep the slot to bound partial
            // files. No deadline: memory comes back, and giving up would discard written chunks.
            BackgroundFillOutcome::ShortOfMemory => {
                drop(store);
                sleep(FILL_MEMORY_RETRY_INTERVAL).await;
            }
        }
    };

    // Cancelled, or a whole copy landed during the download: nothing to install.
    if !store.fill_can_install(uri, fill) {
        return Ok(());
    }

    // A copy missing its vector blob goes under its own name, so that nothing, a restart included,
    // can take it for a complete file.
    let holed = skip_vec.is_some();
    let final_path = if holed {
        store.hole_path(uri)
    } else {
        store.cache_path(uri)
    };
    // Without its vector blob a copy can't take a whole copy's landing check below: give it the
    // same checks, the vector blob aside.
    if holed && store.config.crc_verification.verifies_on_landing() {
        let (_, mapped) = mmap_readonly_with_handle(tmp)?;
        SuperfileReader::check_without_vectors(mapped)?;
    }

    // No entry holds the file: leave the download on disk, and the next read opens it from there.
    // The lazy entry's footer is already decoded: the swapped-in reader shares it.
    let Some((block_source, lazy_footer, vectors)) = store.cached.get(uri).and_then(|entry| {
        let source = entry.block_source().cloned()?;
        let footer = (!holed).then(|| entry.reader.parquet_metadata());
        // A file read only for its rows so far stays without its vector index.
        let vectors = match entry.reader.vectors_opened() {
            true => Vectors::Open,
            false => Vectors::Skip,
        };
        Some((source, footer, vectors))
    }) else {
        // Check the bytes as an install would: a file under the cache name has always passed.
        if !holed && store.config.crc_verification.verifies_on_landing() {
            let (_, mapped) = mmap_readonly_with_handle(tmp)?;
            SuperfileReader::open_with(mapped, OpenOptions { verify_crc: true })?;
        }
        // Nobody has the file open, so use only free space. With none, the download failed, and
        // a later read may try again after the retry wait.
        if !store.reserve_for_fill(uri, fill, size, false).await? {
            return Err(DiskCacheError::BudgetExceeded);
        }
        let reserved = fill.reserved.swap(0, Ordering::AcqRel);
        store.land_on_disk(uri, fill, tmp, &final_path, holed, size, reserved);
        return Ok(());
    };

    // The file's lazy entry is cached: open the download and swap it in.
    let (mmap_arc, mapped) = mmap_readonly_with_handle(tmp)?;
    let entry = match skip_vec {
        // Keep the entry's block cache for the vector blob, so the vector ranges already read stay
        // local.
        Some(hole) => {
            store
                .holed_mmap_entry(mmap_arc, mapped, hole, block_source, size, vectors)
                .await?
        }
        None => {
            let reader = open_mapped_reader(
                &mmap_arc,
                mapped,
                lazy_footer,
                OpenOptions {
                    verify_crc: store.config.crc_verification.verifies_on_landing(),
                },
            )?;
            store.build_mmap_entry(Arc::new(reader), mmap_arc, size, None)
        }
    };

    // The new entry may cost more than the download reserved (a holed copy whose block source
    // reserves nothing for itself costs the whole file). What the old entry reserved goes to the
    // install, so top up only the rest; the download is done, so make room for it.
    let charge = entry.size_bytes.load(Ordering::Acquire);
    let held_by_entry = store.entry_whole_file_charge(uri).unwrap_or(0);
    store
        .reserve_for_fill(uri, fill, charge.saturating_sub(held_by_entry), true)
        .await?;
    // The install keeps the reservation for the new entry or gives it back; the exit then has
    // nothing left to give back.
    let own_reservation = fill.reserved.swap(0, Ordering::AcqRel);
    let installed = store.install_promoted_entry(
        *uri,
        entry,
        tmp,
        &final_path,
        |current| fill.may_replace(Some(current)),
        own_reservation,
    );
    // With no vector hole the mmap serves every range, and the block file is dead weight.
    if let Some(installed) = installed.filter(|_| !holed) {
        // The footer the landing shared is counted now, not at a first scan that may never come;
        // then, as a scan does after counting a file, a pass over budget lets go of what no query
        // holds, this file included once its statement ended.
        store.count_footer(uri, &installed.reader);
        store.drop_block_file(uri);
        store.heap_budget().release_over_budget_if_due();
    }
    Ok(())
}

/// Absolute `(offset, length)` of the vector blob from Parquet KV metadata.
pub(crate) fn vector_blob_range(reader: &SuperfileReader) -> Option<(u64, u64)> {
    vector_blob_range_in(&footer::extract_kv_map(&reader.parquet_metadata()).ok()?)
}

fn vector_blob_range_in(kv_map: &footer::KvMap) -> Option<(u64, u64)> {
    let off: u64 = kv_map.get(kv::VEC_OFFSET)?.parse().ok()?;
    let len: u64 = kv_map.get(kv::VEC_LENGTH)?.parse().ok()?;
    (len > 0).then_some((off, len))
}

/// Bytes the download GETs for `ranges`, which is what it holds in memory until they are written.
fn fetched_bytes(ranges: &[(u64, u64)]) -> u64 {
    ranges.iter().map(|(start, end)| end - start).sum()
}

/// Bytes of the first `chunk_size` chunk of a `size`-byte file that fetches anything, as the
/// download splits it (the vector blob in `skip_vec` stays in the block cache, see
/// [`chunk_fetch_ranges`]): the memory a download needs before it can start. Zero when it fetches
/// nothing.
fn first_fetch_bytes(size: u64, chunk_size: u64, skip_vec: Option<(u64, u64)>) -> u64 {
    (0..size)
        .step_by(saturating_usize(chunk_size))
        .map(|start| {
            fetched_bytes(&chunk_fetch_ranges(
                start,
                (start + chunk_size).min(size),
                skip_vec,
            ))
        })
        .find(|&bytes| bytes > 0)
        .unwrap_or(0)
}

/// Sub-ranges of `[start, end)` that are outside an optional skip hole.
///
/// Empty means the whole chunk lies inside the hole (no GET).
fn chunk_fetch_ranges(start: u64, end: u64, skip: Option<(u64, u64)>) -> Vec<(u64, u64)> {
    debug_assert!(start <= end);
    let Some((hole_start, hole_len)) = skip else {
        return vec![(start, end)];
    };
    if hole_len == 0 || start == end {
        return vec![(start, end)];
    }
    let hole_end = hole_start.saturating_add(hole_len);
    if end <= hole_start || start >= hole_end {
        return vec![(start, end)];
    }
    let mut out = Vec::with_capacity(2);
    if start < hole_start {
        out.push((start, hole_start.min(end)));
    }
    if end > hole_end {
        out.push((hole_end.max(start), end));
    }
    out
}

/// Local mmap/bytes source with a hole that falls through to another source.
///
/// Used after background fill excludes the vector blob: parquet + FTS come
/// from the filled mmap; vector ranges keep using the block cache.
struct HoleFallbackSource {
    local: Arc<dyn LazyByteSource>,
    hole_start: u64,
    hole_len: u64,
    fallback: Arc<BlockCachedSource>,
}

impl HoleFallbackSource {
    fn hole_end(&self) -> u64 {
        self.hole_start.saturating_add(self.hole_len)
    }

    fn overlaps_hole(&self, start: u64, len: u64) -> bool {
        let end = start.saturating_add(len);
        end > self.hole_start && start < self.hole_end()
    }

    fn fully_in_hole(&self, start: u64, len: u64) -> bool {
        let end = start.saturating_add(len);
        start >= self.hole_start && end <= self.hole_end()
    }
}

#[async_trait]
impl LazyByteSource for HoleFallbackSource {
    fn size(&self) -> u64 {
        self.local.size()
    }

    async fn range(&self, start: u64, len: u64) -> Result<Bytes, LazyByteSourceError> {
        if len == 0 {
            return Ok(Bytes::new());
        }
        if !self.overlaps_hole(start, len) {
            return self.local.range(start, len).await;
        }
        if self.fully_in_hole(start, len) {
            return self.fallback.range(start, len).await;
        }
        // Spanning request: stitch local and fallback pieces in order.
        let end = start + len;
        let hole_end = self.hole_end();
        let mut pieces = Vec::with_capacity(3);
        let mut cursor = start;
        if cursor < self.hole_start {
            let piece_end = self.hole_start.min(end);
            pieces.push(self.local.range(cursor, piece_end - cursor).await?);
            cursor = piece_end;
        }
        if cursor < end && cursor < hole_end {
            let piece_end = hole_end.min(end);
            pieces.push(self.fallback.range(cursor, piece_end - cursor).await?);
            cursor = piece_end;
        }
        if cursor < end {
            pieces.push(self.local.range(cursor, end - cursor).await?);
        }
        if pieces.len() == 1 {
            return Ok(pieces.pop().expect("one piece"));
        }
        let mut out = Vec::with_capacity(len as usize);
        for piece in pieces {
            out.extend_from_slice(&piece);
        }
        Ok(Bytes::from(out))
    }

    fn is_local(&self, start: u64, len: u64) -> bool {
        if len == 0 {
            return true;
        }
        let end = start.saturating_add(len);
        let hole_start = self.hole_start.clamp(start, end);
        let hole_end = self.hole_end().clamp(start, end);
        // The parts before and after the hole come from the local copy.
        (hole_start == start || self.local.is_local(start, hole_start - start))
            && (hole_end == hole_start || self.fallback.is_local(hole_start, hole_end - hole_start))
            && (hole_end == end || self.local.is_local(hole_end, end - hole_end))
    }

    fn note_read(&self, start: u64, len: u64) {
        self.local.note_read(start, len);
        self.fallback.note_read(start, len);
    }

    fn try_get_range_sync(&self, start: u64, len: u64) -> Option<Bytes> {
        if len == 0 {
            return Some(Bytes::new());
        }
        if !self.overlaps_hole(start, len) {
            return self.local.try_get_range_sync(start, len);
        }
        if self.fully_in_hole(start, len) {
            return self.fallback.try_get_range_sync(start, len);
        }
        // Spanning sync reads are rare; force the async path.
        None
    }

    fn will_need(&self, ranges: &[Range<u64>]) {
        let (mut local, mut fallback) = (Vec::new(), Vec::new());
        for r in ranges {
            let len = r.end - r.start;
            if !self.overlaps_hole(r.start, len) {
                local.push(r.clone());
            } else if self.fully_in_hole(r.start, len) {
                fallback.push(r.clone());
            }
        }
        self.local.will_need(&local);
        self.fallback.will_need(&fallback);
    }
}

#[cfg(test)]
mod tests {
    use std::{
        collections::HashSet,
        fs,
        future::poll_fn,
        io::ErrorKind,
        os::unix::fs::MetadataExt,
        path::PathBuf,
        sync::{
            Arc,
            atomic::{AtomicU64, AtomicUsize, Ordering},
        },
        thread,
        time::{Duration, Instant},
    };

    use bytes::Bytes;
    use futures::FutureExt;
    use tempfile::TempDir;
    use tokio::{
        join,
        runtime::Builder,
        spawn,
        task::yield_now,
        time::{sleep, timeout},
    };
    use tracing::Level;

    use crate::{
        config::CrcVerification,
        memory::{ConnectionMemoryBudget, Reservation},
        storage::{LocalFsStorageProvider, StorageProvider},
        superfile::{
            LazyByteSource,
            reader::{OpenOptions, SuperfileReader},
        },
        supertable::{
            StorageRangeSource,
            manifest::{SubsectionOffsets, SuperfileUri},
            reader_cache::{
                OpenTier,
                block_source::{
                    ArmingStatement, BlockCachedSource, CACHE_BLOCK_BYTES, SourceLayout,
                    indexed_filled_bytes,
                },
                config::{ColdFetchMode, DiskCacheConfig},
                disk::{
                    CachedEntry, EntryAccounting, HeapBudget, Residency, fetch::*,
                    sources::mmap_readonly_with_handle, test_support::*,
                },
            },
        },
        test_helpers::{
            capture_logs,
            fault_storage::{FaultKind, FaultOp, FaultStorage},
            slow_storage::SlowStorage,
        },
    };

    /// Fills parked behind one held reader in the polling test.
    const PARKED_FILLS: usize = 64;

    /// What the holed-copy release test counts of its reader's decoded metadata.
    const COUNTED_METADATA_BYTES: u64 = 100;

    /// How long the short-lived runtime in the runtime-shutdown test lives.
    const SHORT_RUNTIME_LIFE: Duration = Duration::from_millis(50);

    /// How long a test watches a parked fill: many ticks of the store's ticker.
    const HELD_FOR: Duration = Duration::from_millis(200);

    /// A defer window short enough for a test to wait out.
    const SHORT_WINDOW: Duration = Duration::from_millis(100);

    /// Chunk size of the download in the reopen test: small enough that the tiny fixture takes
    /// several, so its first chunk's GET stands apart from every other read.
    const DOWNLOAD_CHUNK_BYTES: u64 = 256;

    /// Download streams in the memory-budget tests: more than the budget gives room for, so the
    /// budget, not the stream count, bounds what a download holds.
    const BUDGET_TEST_STREAMS: usize = 4;

    /// A connection budget whose downloads' share is under one download chunk.
    const BUDGET_UNDER_ONE_CHUNK: u64 = DOWNLOAD_CHUNK_BYTES;

    /// A connection budget whose downloads' share (25% of its enforced 90%) holds one download
    /// chunk but not two.
    const BUDGET_FOR_ONE_CHUNK: u64 = DOWNLOAD_CHUNK_BYTES * 6;

    /// Share of the limit a query holds in the memory-budget tests: everything downloads leave
    /// to queries, so any download chunk has to wait.
    const QUERY_SHARE_PERCENT: usize = 100 - FILL_BUDGET_SHARE_PERCENT;

    /// Memory retries a waiting download makes before a test checks it is still waiting.
    const MEMORY_RETRIES_WATCHED: u32 = 3;

    /// Downloads waiting to start behind one slot in the polling test.
    const QUEUED_DOWNLOADS: usize = 3;

    /// Retry intervals over which the polling test counts memory checks.
    const POLL_WINDOW_RETRIES: u32 = 6;

    /// Bytes a fill test reserves, and the size of the file it pretends to fill.
    const RESERVED_BYTES: u64 = 4096;

    /// Poll cadence while a test waits for a background fill to finish.
    const FILL_POLL_INTERVAL: Duration = Duration::from_millis(10);

    /// How long a read that must finish gets before the test calls it stuck.
    const READ_DEADLINE: Duration = Duration::from_secs(5);

    /// Bytes the unknown-size refusal test reads from a block no open touched.
    const REFUSAL_READ_BYTES: u64 = 4096;

    /// The byte a download test's object is made of. Not zero, so a written chunk is told apart
    /// from the zeros of a file sized but not yet written.
    const PAYLOAD_BYTE: u8 = 7;

    /// Chunk size of the paused-download test: small, so its object is a few chunks.
    const PAUSE_TEST_CHUNK_BYTES: u64 = 4096;

    /// Chunks in the paused-download test's object: one parked mid-GET, and more after it.
    const PAUSE_TEST_CHUNKS: u64 = 3;

    /// Streams of the paused-download tests that pause with a chunk landing.
    const PAUSE_TEST_STREAMS: usize = 2;

    /// The paused-download test's object repeats its bytes every this many: a prime, so no chunk
    /// holds the same bytes as another and a chunk written at the wrong offset shows.
    const PAUSE_TEST_BYTE_CYCLE: u64 = 251;

    /// A store over recording storage holding one vector superfile, with a Warm open whose fill is
    /// parked at the only fill permit. Returns the held reader, the permit and the vector hole.
    async fn store_with_a_parked_fill() -> (
        TempDir,
        Arc<DiskCacheStore>,
        Arc<RecordingStorage>,
        SuperfileUri,
        Arc<SuperfileReader>,
        tokio::sync::OwnedSemaphorePermit,
        (u64, u64),
    ) {
        let dir = TempDir::new().expect("tempdir");
        let local: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("localfs"));
        let recording = RecordingStorage::over(local);
        let storage: Arc<dyn StorageProvider> = Arc::clone(&recording) as Arc<dyn StorageProvider>;
        let store = DiskCacheStore::new_unpinned(
            Arc::clone(&storage),
            DiskCacheConfig {
                cache_root: dir.path().join("cache"),
                cold_fetch_mode: ColdFetchMode::LazyForegroundWithBackgroundFill,
                mmap_cold_threshold_secs: 0,
                // The fill runs alongside the held reader, and parks at its permit until released.
                promotion_defer_timeout: Duration::ZERO,
                prefetch_concurrency: 1,
                ..Default::default()
            },
        )
        .expect("store");
        let uri = SuperfileUri::new_v4();
        storage
            .put_atomic(&uri.storage_path(), tiny_vector_superfile_bytes())
            .await
            .expect("put");
        let permit = hold_fill_slot(&store).await;
        let held = store
            .open_for_query(&uri, &uri.storage_path(), None, None, ReadIntent::Warm)
            .await
            .expect("warm open starts the fill");
        let hole = vector_blob_range(&held).expect("vector blob");
        // With no defer window the fill's first wait lets it go at once, so the first time this
        // single-threaded test yields, the fill runs up to the permit and waits there.
        assert_eq!(
            store.fills_running.load(Ordering::Acquire),
            1,
            "the fill is running"
        );
        sleep(FILL_POLL_INTERVAL).await;
        (dir, store, recording, uri, held, permit, hole)
    }

    /// Wait for the parked fill to run and exit.
    async fn wait_for_the_fill_to_exit(store: &Arc<DiskCacheStore>) {
        timeout(PROMOTE_TIMEOUT, async {
            while store.fills_running.load(Ordering::Acquire) > 0 {
                sleep(FILL_POLL_INTERVAL).await;
            }
        })
        .await
        .expect("the fill exits");
    }

    fn overlaps(range: &std::ops::Range<u64>, (off, len): (u64, u64)) -> bool {
        range.start < off + len && off < range.end
    }

    /// A fill whose entry was evicted before it started downloading gives up without a single GET.
    #[tokio::test]
    async fn fill_whose_entry_was_evicted_does_not_download() {
        let (_dir, store, recording, uri, held, permit, _) = store_with_a_parked_fill().await;
        store.evict_at_least(1).await.expect("evict the entry");

        let from = recording.n_ranges();
        drop(permit);
        wait_for_the_fill_to_exit(&store).await;
        drop(held);

        assert!(
            recording.ranges_since(from).is_empty(),
            "no GET after the eviction"
        );
        assert!(!store.is_cached(&uri), "nothing is reinstated");
        assert!(
            !store.cache_path(&uri).exists(),
            "no file under the cache name"
        );
        store.assert_budget_consistent();
    }

    /// A fill that finds someone else's whole file in its slot gives up without a single GET, and
    /// leaves that file alone.
    #[tokio::test]
    async fn fill_over_a_whole_file_does_not_download() {
        let (_dir, store, recording, uri, held, permit, _) = store_with_a_parked_fill().await;
        store
            .reader_synchronous(&uri)
            .await
            .expect("a Load puts the whole file in the slot");

        let from = recording.n_ranges();
        drop(permit);
        wait_for_the_fill_to_exit(&store).await;
        drop(held);

        assert!(
            recording.ranges_since(from).is_empty(),
            "no GET once the whole file is there"
        );
        assert!(store.is_mmap_promoted(&uri), "the Load's whole file stays");
        assert!(store.cache_path(&uri).exists());
        store.assert_budget_consistent();
    }

    /// A fill whose entry is evicted while it downloads skips the promotion. The download never
    /// reads the vector blob, so any GET inside it would come from the promotion.
    #[tokio::test]
    async fn fill_whose_entry_was_evicted_mid_download_skips_the_promotion() {
        let (_dir, store, recording, uri, held, permit, hole) = store_with_a_parked_fill().await;

        let from = recording.n_ranges();
        recording.pause_next_read();
        drop(permit);
        until_a_read_is_paused(&recording).await;
        store
            .evict_at_least(1)
            .await
            .expect("evict the entry mid-download");
        recording.resume();
        wait_for_the_fill_to_exit(&store).await;
        drop(held);

        let in_hole: Vec<_> = recording
            .ranges_since(from)
            .into_iter()
            .filter(|r| overlaps(r, hole))
            .collect();
        assert!(
            in_hole.is_empty(),
            "promotion reads reached storage: {in_hole:?}"
        );
        assert!(!store.is_cached(&uri), "nothing is reinstated");
        assert!(
            !store.cache_path(&uri).exists(),
            "no file under the cache name"
        );
        assert_eq!(leftover_tempfiles(&store), 0, "the download is deleted");
        store.assert_budget_consistent();
    }

    /// A store over a recording storage for the fill-lifecycle tests: one download slot, no defer
    /// window, downloads of several small chunks, and `budget` bytes of disk (`None`: the default).
    fn recording_store(
        budget: Option<u64>,
    ) -> (TempDir, Arc<DiskCacheStore>, Arc<RecordingStorage>) {
        recording_store_with(budget, |_| {})
    }

    /// [`recording_store`], with `tweak` applied to its config last.
    fn recording_store_with(
        budget: Option<u64>,
        tweak: impl FnOnce(&mut DiskCacheConfig),
    ) -> (TempDir, Arc<DiskCacheStore>, Arc<RecordingStorage>) {
        let dir = TempDir::new().expect("tempdir");
        let local: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("localfs"));
        recording_store_over(dir, local, budget, tweak)
    }

    /// [`recording_store_with`], recording `storage` (rooted in `dir`) instead of a plain local
    /// store, so a test can put a fault-injecting store under it.
    fn recording_store_over(
        dir: TempDir,
        storage: Arc<dyn StorageProvider>,
        budget: Option<u64>,
        tweak: impl FnOnce(&mut DiskCacheConfig),
    ) -> (TempDir, Arc<DiskCacheStore>, Arc<RecordingStorage>) {
        let recording = RecordingStorage::over(storage);
        let defaults = DiskCacheConfig::default();
        let mut cfg = DiskCacheConfig {
            cache_root: dir.path().join("cache"),
            cold_fetch_mode: ColdFetchMode::LazyForegroundWithBackgroundFill,
            mmap_cold_threshold_secs: 0,
            promotion_defer_timeout: Duration::ZERO,
            prefetch_concurrency: 1,
            cold_fetch_streams: 1,
            cold_fetch_chunk_bytes: DOWNLOAD_CHUNK_BYTES,
            disk_budget_bytes: budget.unwrap_or(defaults.disk_budget_bytes),
            ..defaults
        };
        tweak(&mut cfg);
        let store =
            DiskCacheStore::new_unpinned(Arc::clone(&recording) as Arc<dyn StorageProvider>, cfg)
                .expect("store");
        (dir, store, recording)
    }

    /// Put a small non-vector superfile in storage, larger than one download chunk.
    async fn put_tiny_superfile(recording: &RecordingStorage) -> (SuperfileUri, u64) {
        let uri = SuperfileUri::new_v4();
        let bytes = tiny_superfile_bytes();
        assert!(
            bytes.len() as u64 > DOWNLOAD_CHUNK_BYTES,
            "a download of several chunks"
        );
        let size = bytes.len() as u64;
        recording
            .put_atomic(&uri.storage_path(), bytes)
            .await
            .expect("put");
        (uri, size)
    }

    /// Open `uri` Warm, which starts its download, and let go of the reader.
    async fn warm_open(store: &Arc<DiskCacheStore>, uri: &SuperfileUri) {
        drop(
            store
                .open_for_query(uri, &uri.storage_path(), None, None, ReadIntent::Warm)
                .await
                .expect("a Warm open"),
        );
    }

    /// Push the idle-entry cap down to one entry and run it, with a second lazy entry so the
    /// table is over the cap. The store needs a heap budget with no room to spare, or the cap
    /// drops nothing. Returns that second entry's file.
    fn run_the_cap_over(store: &Arc<DiskCacheStore>) -> SuperfileUri {
        let other = SuperfileUri::new_v4();
        store.install_block_entry_for_test(other, dummy_block_source(store, other));
        store.set_lazy_entry_cap(1);
        drop(store.release_unheld_lazy_entries_over_cap());
        other
    }

    /// The landing rule a live download installs under (see [`BackgroundFill::may_replace`]).
    fn a_download_may_replace(current: &CachedEntry) -> bool {
        BackgroundFill::default().may_replace(Some(current))
    }

    /// The download registered for `uri`.
    fn fill_of(store: &DiskCacheStore, uri: &SuperfileUri) -> Arc<BackgroundFill> {
        Arc::clone(
            store
                .fills
                .get(uri)
                .expect("a download is registered")
                .value(),
        )
    }

    /// Land a finished download of the tiny superfile for `uri` on disk, as `fill`, reserving its
    /// size first as a download does. Returns the size.
    fn land_tiny_file(
        store: &DiskCacheStore,
        uri: &SuperfileUri,
        fill: &BackgroundFill,
        holed: bool,
    ) -> u64 {
        let bytes = tiny_superfile_bytes();
        let size = bytes.len() as u64;
        let tmp = store.tmp_path(uri);
        fs::write(&tmp, &bytes).expect("write the download");
        assert!(store.try_reserve_without_evicting(size));
        let final_path = if holed {
            store.hole_path(uri)
        } else {
            store.cache_path(uri)
        };
        store.land_on_disk(uri, fill, &tmp, &final_path, holed, size, size);
        size
    }

    /// Ranges of the first download chunk fetched since `from`, one per download of a file.
    fn first_chunks_since(recording: &RecordingStorage, from: usize) -> usize {
        recording
            .ranges_since(from)
            .into_iter()
            .filter(|r| r.start == 0 && r.end == DOWNLOAD_CHUNK_BYTES)
            .count()
    }

    /// A store whose downloads charge `budget`, with more streams than the budget may give room
    /// for.
    fn memory_budgeted_store(
        budget: &Arc<ConnectionMemoryBudget>,
    ) -> (TempDir, Arc<DiskCacheStore>, Arc<RecordingStorage>) {
        recording_store_with(None, |cfg| {
            cfg.cold_fetch_streams = BUDGET_TEST_STREAMS;
            cfg.fill_memory_budget = Some(Arc::clone(budget));
        })
    }

    /// A query's reservation of [`QUERY_SHARE_PERCENT`] of `budget`'s limit, so a download has no
    /// memory for a chunk until it lets go.
    fn query_holding_its_share(budget: &Arc<ConnectionMemoryBudget>) -> Reservation {
        let limit = budget.limit().expect("bounded");
        budget
            .try_reserve(limit * QUERY_SHARE_PERCENT / 100)
            .expect("the query fits")
    }

    /// A download charges each chunk to the memory budget while it holds it, never more than its
    /// streams, and gives all of it back.
    #[tokio::test]
    async fn a_download_charges_its_chunks_to_the_memory_budget() {
        let budget = ConnectionMemoryBudget::measured();
        let (_dir, store, recording) = memory_budgeted_store(&budget);
        let (uri, _) = put_tiny_superfile(&recording).await;

        warm_open(&store, &uri).await;
        store
            .wait_until_fills_settled(PROMOTE_TIMEOUT)
            .await
            .expect("the download finishes");

        assert!(store.is_mmap_promoted(&uri), "the download lands");
        assert!(
            budget.peak() >= DOWNLOAD_CHUNK_BYTES as usize,
            "chunks are charged"
        );
        assert!(
            budget.peak() <= BUDGET_TEST_STREAMS * DOWNLOAD_CHUNK_BYTES as usize,
            "never more than the streams hold"
        );
        assert_eq!(budget.used_bytes(), 0, "every chunk is given back");
    }

    /// A chunk stays charged while its bytes are in memory, not only when it is admitted: with its
    /// GET held, the budget still counts it.
    #[tokio::test]
    async fn a_download_chunk_stays_charged_while_its_get_runs() {
        let budget = ConnectionMemoryBudget::measured();
        let (_dir, store, recording) = memory_budgeted_store(&budget);
        let (uri, _) = put_tiny_superfile(&recording).await;
        let permit = hold_fill_slot(&store).await;
        warm_open(&store, &uri).await;
        recording.pause_next_read();
        drop(permit);
        until_a_read_is_paused(&recording).await;

        assert!(
            budget.used_bytes() >= DOWNLOAD_CHUNK_BYTES as usize,
            "the held chunk is charged, used {}",
            budget.used_bytes()
        );
        recording.resume();
        store
            .wait_until_fills_settled(PROMOTE_TIMEOUT)
            .await
            .expect("the download finishes");
        assert!(store.is_mmap_promoted(&uri), "the download lands");
        assert_eq!(budget.used_bytes(), 0, "every chunk is given back");
    }

    /// The start check counts what the first fetching chunk GETs: vector blob bytes left in the
    /// block cache are not fetched, and a chunk wholly inside the blob is skipped.
    #[test]
    fn first_fetch_bytes_leave_out_the_vector_blob() {
        let chunk = DOWNLOAD_CHUNK_BYTES;
        assert_eq!(first_fetch_bytes(4 * chunk, chunk, None), chunk);
        assert_eq!(
            first_fetch_bytes(chunk / 2, chunk, None),
            chunk / 2,
            "a file under one chunk"
        );
        assert_eq!(
            first_fetch_bytes(4 * chunk, chunk, Some((chunk / 4, chunk / 2))),
            chunk / 2,
            "the blob inside the first chunk is not fetched"
        );
        assert_eq!(
            first_fetch_bytes(4 * chunk, chunk, Some((0, chunk + chunk / 4))),
            3 * chunk / 4,
            "a first chunk wholly in the blob: the next chunk counts"
        );
        assert_eq!(
            first_fetch_bytes(chunk, chunk, Some((0, chunk))),
            0,
            "nothing to fetch"
        );
    }

    /// Memory taken between the start check and the first chunk: the download has reserved its
    /// disk, maybe by evicting other files, so it waits for memory instead of failing, and fetches
    /// nothing meanwhile.
    #[tokio::test]
    async fn a_download_short_of_memory_for_its_first_chunk_waits_instead_of_failing() {
        let budget = ConnectionMemoryBudget::with_limit(BUDGET_FOR_ONE_CHUNK);
        let (dir, store, recording) = memory_budgeted_store(&budget);
        let (uri, size) = put_tiny_superfile(&recording).await;
        let _query = query_holding_its_share(&budget);
        let from = recording.n_ranges();

        // A second handle, as a running download holds, so the store does not look dropped.
        let fill_store = Arc::clone(&store);
        let mut filled = Vec::new();
        let outcome = cold_fetch_to_disk_cancelable(
            &fill_store,
            &uri,
            &BackgroundFill::default(),
            &fill_store.storage,
            &uri.storage_path(),
            &dir.path().join("short-of-memory.tmp"),
            size,
            &mut filled,
            None,
            PromotionDefer::Forever,
        )
        .await;

        assert_eq!(
            outcome.expect("waiting is not a failure"),
            BackgroundFillOutcome::ShortOfMemory
        );
        assert_eq!(recording.n_ranges(), from, "no GET");
        assert!(!filled.contains(&true), "no chunk written");
    }

    /// With no room in the memory budget for a chunk, the download stops before its first GET and
    /// counts as failed, so reads wait out the retry delay before starting it again.
    #[tokio::test]
    async fn a_download_with_no_memory_room_fetches_nothing() {
        let budget = ConnectionMemoryBudget::with_limit(BUDGET_UNDER_ONE_CHUNK);
        let (_dir, store, recording) = memory_budgeted_store(&budget);
        let (uri, _) = put_tiny_superfile(&recording).await;
        let from = recording.ranges_since(0).len();

        warm_open(&store, &uri).await;
        store
            .wait_until_fills_settled(PROMOTE_TIMEOUT)
            .await
            .expect("the download stops");

        assert!(!store.is_mmap_promoted(&uri), "nothing lands");
        assert_eq!(first_chunks_since(&recording, from), 0, "no download GET");
        assert!(
            fill_of(&store, &uri).failed_at_us.get().is_some(),
            "the download waits out the retry delay"
        );
        assert_eq!(budget.used_bytes(), 0, "nothing stays charged");
    }

    /// Wait until a download waiting to start has checked for memory.
    async fn until_a_download_waits_for_memory(store: &DiskCacheStore) {
        timeout(READ_DEADLINE, async {
            while store.fill_memory_checks.load(Ordering::Relaxed) == 0 {
                sleep(FILL_POLL_INTERVAL).await;
            }
        })
        .await
        .expect("the download waits for memory");
    }

    /// A query holds the memory a download needs to start. The file still opens Warm, the
    /// download waits without its download slot, reserving disk or fetching, and finishes once
    /// the query lets go.
    #[tokio::test]
    async fn a_download_waits_for_memory_to_start_and_then_finishes() {
        let budget = ConnectionMemoryBudget::with_limit(BUDGET_FOR_ONE_CHUNK);
        let (_dir, store, recording) = memory_budgeted_store(&budget);
        let (uri, _) = put_tiny_superfile(&recording).await;
        let query = query_holding_its_share(&budget);
        let from = recording.n_ranges();

        warm_open(&store, &uri).await;
        let entry = store.cached.get(&uri).expect("the file is cached");
        assert!(
            matches!(entry.accounting, EntryAccounting::Eager),
            "a busy budget still opens Warm: the download runs later"
        );
        drop(entry);
        until_a_download_waits_for_memory(&store).await;
        sleep(FILL_MEMORY_RETRY_INTERVAL * MEMORY_RETRIES_WATCHED).await;
        assert_eq!(
            store.prefetch_semaphore.available_permits(),
            1,
            "it waits without the store's only download slot, so downloads that fit can start"
        );
        let fill = fill_of(&store, &uri);
        assert!(fill.failed_at_us.get().is_none(), "it waits, not fails");
        assert_eq!(fill.reserved.load(Ordering::Acquire), 0, "no disk reserved");
        assert_eq!(first_chunks_since(&recording, from), 0, "no download GET");

        drop(query);
        store
            .wait_until_fills_settled(PROMOTE_TIMEOUT)
            .await
            .expect("the download finishes");
        assert!(store.is_mmap_promoted(&uri), "the download lands");
        assert_eq!(budget.used_bytes(), 0, "every chunk is given back");
    }

    /// A merge holds the whole memory budget. The file still opens Warm, and the download waits
    /// for the merge, without its download slot, instead of being dropped, then lands once the
    /// merge lets go.
    #[tokio::test]
    async fn a_download_waits_for_a_merge_and_then_finishes() {
        let budget = ConnectionMemoryBudget::with_limit(BUDGET_FOR_ONE_CHUNK);
        let (_dir, store, recording) = memory_budgeted_store(&budget);
        let (uri, _) = put_tiny_superfile(&recording).await;
        let merge = budget.charge(budget.limit().expect("bounded"));

        warm_open(&store, &uri).await;
        let entry = store.cached.get(&uri).expect("the file is cached");
        assert!(
            matches!(entry.accounting, EntryAccounting::Eager),
            "a merge running still opens Warm: the download runs after it"
        );
        drop(entry);
        until_a_download_waits_for_memory(&store).await;
        sleep(FILL_MEMORY_RETRY_INTERVAL * MEMORY_RETRIES_WATCHED).await;
        assert!(
            fill_of(&store, &uri).failed_at_us.get().is_none(),
            "it waits, not fails"
        );
        assert_eq!(
            store.prefetch_semaphore.available_permits(),
            1,
            "it waits without its download slot, which the merge may hold up for its whole run"
        );

        drop(merge);
        store
            .wait_until_fills_settled(PROMOTE_TIMEOUT)
            .await
            .expect("the download finishes");
        assert!(store.is_mmap_promoted(&uri), "the download lands");
        assert_eq!(budget.used_bytes(), 0, "every chunk is given back");
    }

    /// A budget too small for any download opens Warm files as Stream: it charges only the blocks
    /// it reads, instead of reserving the whole file (and evicting others) for a download that
    /// never runs.
    #[tokio::test]
    async fn a_budget_too_small_for_downloads_opens_warm_files_as_stream() {
        let budget = ConnectionMemoryBudget::with_limit(BUDGET_UNDER_ONE_CHUNK);
        let (_dir, store, recording) = memory_budgeted_store(&budget);
        let (uri, _) = put_tiny_superfile(&recording).await;

        warm_open(&store, &uri).await;

        let entry = store.cached.get(&uri).expect("the file is cached");
        assert!(
            matches!(entry.accounting, EntryAccounting::SourceOwned),
            "opened as a Stream open, charging only its blocks"
        );
    }

    /// With room for one chunk, a download with more streams never holds two full chunks: it
    /// waits for its own chunks to give memory back, and finishes.
    #[tokio::test]
    async fn a_download_waits_for_its_own_chunks_to_free_memory() {
        let budget = ConnectionMemoryBudget::with_limit(BUDGET_FOR_ONE_CHUNK);
        let (_dir, store, recording) = memory_budgeted_store(&budget);
        let (uri, _) = put_tiny_superfile(&recording).await;

        warm_open(&store, &uri).await;
        store
            .wait_until_fills_settled(PROMOTE_TIMEOUT)
            .await
            .expect("the download finishes");

        assert!(store.is_mmap_promoted(&uri), "the download lands");
        let chunk = DOWNLOAD_CHUNK_BYTES as usize;
        assert!(
            (chunk..2 * chunk).contains(&budget.peak()),
            "never two full chunks at once, peak {}",
            budget.peak()
        );
        assert_eq!(budget.used_bytes(), 0, "every chunk is given back");
    }

    /// A query takes the memory partway through a download, while none of its chunks is in
    /// flight. The download keeps the chunks it has written and waits for room, instead of
    /// stopping and downloading them again on retry; it finishes once the query lets go.
    #[tokio::test]
    async fn a_download_out_of_memory_midway_waits_and_keeps_its_chunks() {
        let budget = ConnectionMemoryBudget::with_limit(BUDGET_FOR_ONE_CHUNK);
        let (_dir, store, recording) = memory_budgeted_store(&budget);
        let (uri, size) = put_tiny_superfile(&recording).await;
        assert!(
            size > 2 * DOWNLOAD_CHUNK_BYTES,
            "a chunk left after the one in flight"
        );
        let permit = hold_fill_slot(&store).await;
        warm_open(&store, &uri).await;
        let from = recording.n_ranges();
        // Hold the download's second chunk in flight, past the first one.
        recording.pause_read_after(1);
        drop(permit);
        until_a_read_is_paused(&recording).await;

        // A query takes the memory the next chunk needs.
        let query = query_holding_its_share(&budget);
        recording.resume();
        // While waiting, the download drops its hold on the store. It takes it back briefly on
        // each retry, so poll.
        timeout(READ_DEADLINE, async {
            while Arc::strong_count(&store) > 1 {
                sleep(FILL_POLL_INTERVAL).await;
            }
        })
        .await
        .expect("the download waits for memory without holding the store");
        // Let it retry a few times while the query still holds the memory.
        sleep(FILL_MEMORY_RETRY_INTERVAL * MEMORY_RETRIES_WATCHED).await;
        assert_eq!(
            store.prefetch_semaphore.available_permits(),
            0,
            "it keeps its slot, so partly written files stay bounded by the slots"
        );
        assert!(
            fill_of(&store, &uri).failed_at_us.get().is_none(),
            "the download keeps waiting instead of failing"
        );
        assert!(!store.is_mmap_promoted(&uri), "the download is not done");

        drop(query);
        store
            .wait_until_fills_settled(PROMOTE_TIMEOUT)
            .await
            .expect("the download finishes");
        assert!(store.is_mmap_promoted(&uri), "the download lands");
        let fetched = recording.ranges_since(from);
        let distinct: HashSet<_> = fetched.iter().map(|r| (r.start, r.end)).collect();
        assert_eq!(
            distinct.len(),
            fetched.len(),
            "no chunk downloaded twice: {fetched:?}"
        );
        assert_eq!(fetched.len() as u64, size.div_ceil(DOWNLOAD_CHUNK_BYTES));
        assert_eq!(budget.used_bytes(), 0, "every chunk is given back");
    }

    /// One slot, memory held, three downloads waiting: only one polls memory, and all three land
    /// in queue order once memory comes back.
    #[tokio::test]
    async fn downloads_waiting_to_start_poll_one_per_slot_and_start_in_order() {
        let budget = ConnectionMemoryBudget::with_limit(BUDGET_FOR_ONE_CHUNK);
        let (_dir, store, recording) = memory_budgeted_store(&budget);
        let mut files = Vec::new();
        for _ in 0..QUEUED_DOWNLOADS {
            files.push(put_tiny_superfile(&recording).await.0);
        }
        let query = query_holding_its_share(&budget);
        for uri in &files {
            warm_open(&store, uri).await;
            // Let this download take its place in the queue before the next one opens.
            sleep(FILL_MEMORY_RETRY_INTERVAL).await;
        }
        until_a_download_waits_for_memory(&store).await;

        let checks_before = store.fill_memory_checks.load(Ordering::Relaxed);
        sleep(FILL_MEMORY_RETRY_INTERVAL * POLL_WINDOW_RETRIES).await;
        let checks = store.fill_memory_checks.load(Ordering::Relaxed) - checks_before;
        assert!(
            (1..2 * POLL_WINDOW_RETRIES as usize).contains(&checks),
            "one download per slot checks memory: {checks} checks in {POLL_WINDOW_RETRIES} retries"
        );

        drop(query);
        store
            .wait_until_fills_settled(PROMOTE_TIMEOUT)
            .await
            .expect("every download finishes");
        let first_gets: Vec<usize> = files
            .iter()
            .map(|uri| {
                recording
                    .ranges_containing("")
                    .iter()
                    .position(|(key, range)| {
                        key.ends_with(&uri.storage_path())
                            && range.start == 0
                            && range.end == DOWNLOAD_CHUNK_BYTES
                    })
                    .expect("each download fetches its first chunk")
            })
            .collect();
        assert!(
            first_gets.is_sorted(),
            "downloads start in the order they queued: {first_gets:?}"
        );
        assert!(files.iter().all(|uri| store.is_mmap_promoted(uri)));
        assert_eq!(budget.used_bytes(), 0, "every chunk is given back");
    }

    /// One slot: a download parked on memory keeps it, so a second file waits instead of starting
    /// another partial file. Once memory comes back, both finish in order.
    #[tokio::test]
    async fn a_download_parked_midway_holds_the_next_one_back_and_finishes_first() {
        let budget = ConnectionMemoryBudget::with_limit(BUDGET_FOR_ONE_CHUNK);
        let (_dir, store, recording) = memory_budgeted_store(&budget);
        let (first, _) = put_tiny_superfile(&recording).await;
        let (second, _) = put_tiny_superfile(&recording).await;
        let permit = hold_fill_slot(&store).await;
        warm_open(&store, &first).await;
        // Hold the first download's second chunk in flight, past its first one.
        recording.pause_read_after(1);
        drop(permit);
        until_a_read_is_paused(&recording).await;
        let query = query_holding_its_share(&budget);
        recording.resume();
        timeout(READ_DEADLINE, async {
            while Arc::strong_count(&store) > 1 {
                sleep(FILL_POLL_INTERVAL).await;
            }
        })
        .await
        .expect("the first download parks on memory");

        warm_open(&store, &second).await;
        sleep(FILL_MEMORY_RETRY_INTERVAL * MEMORY_RETRIES_WATCHED).await;
        assert_eq!(
            store.prefetch_semaphore.available_permits(),
            0,
            "the parked download keeps the only slot"
        );
        // Where in the order of all GETs each of a file's reads came; `first_chunk` keeps only
        // its download's first chunk, which no open reads.
        let reads = |uri: &SuperfileUri, first_chunk: bool| {
            recording
                .ranges_containing("")
                .iter()
                .enumerate()
                .filter(|(_, (key, range))| {
                    key.ends_with(&uri.storage_path())
                        && (!first_chunk || (range.start == 0 && range.end == DOWNLOAD_CHUNK_BYTES))
                })
                .map(|(at, _)| at)
                .collect::<Vec<_>>()
        };
        assert!(
            reads(&second, true).is_empty(),
            "the second has not started"
        );

        drop(query);
        store
            .wait_until_fills_settled(PROMOTE_TIMEOUT)
            .await
            .expect("both downloads finish");
        assert!(store.is_mmap_promoted(&first) && store.is_mmap_promoted(&second));
        let (first_at, second_at) = (reads(&first, false), reads(&second, true));
        assert!(
            first_at.last() < second_at.first(),
            "the parked download finishes before the next starts: {first_at:?} {second_at:?}"
        );
        assert_eq!(budget.used_bytes(), 0, "every chunk is given back");
    }

    /// A file's download outlives its entry.
    /// - The idle-entry cap drops the entry while the download waits for its slot.
    /// - A query opens the file again: the reopen starts no second download.
    /// - The one download lands in the reopened entry.
    #[tokio::test]
    async fn a_download_survives_its_entry_being_dropped_and_the_file_reopened() {
        let (_dir, store, recording) = recording_store(None);
        store.use_heap_budget(HeapBudget::with_budget(None));
        let (uri, _) = put_tiny_superfile(&recording).await;
        let permit = hold_fill_slot(&store).await;
        warm_open(&store, &uri).await;
        let fill = fill_of(&store, &uri);

        run_the_cap_over(&store);
        assert!(!store.is_cached(&uri), "the cap drops the idle entry");
        store.assert_budget_consistent();

        let from = recording.n_ranges();
        let reopened = store
            .open_for_query(&uri, &uri.storage_path(), None, None, ReadIntent::Warm)
            .await
            .expect("a query opens the file again");
        assert_eq!(store.fills.len(), 1, "the reopen starts no second download");
        assert!(Arc::ptr_eq(&fill_of(&store, &uri), &fill));

        drop(permit);
        store
            .wait_until_fills_settled(PROMOTE_TIMEOUT)
            .await
            .expect("the download finishes");
        drop(reopened);

        assert!(
            store.is_mmap_promoted(&uri),
            "installed into the reopened entry"
        );
        assert_eq!(first_chunks_since(&recording, from), 1, "one download");
        assert_eq!(leftover_tempfiles(&store), 0);
        store.assert_budget_consistent();
    }

    /// While a download runs, the idle cap keeps its file's entry, so the file stays reserved while
    /// it is written to disk.
    #[tokio::test]
    async fn a_downloading_files_entry_stays_charged_over_the_cap() {
        let (_dir, store, recording) = recording_store(None);
        store.use_heap_budget(HeapBudget::with_budget(None));
        let (uri, size) = put_tiny_superfile(&recording).await;
        let permit = hold_fill_slot(&store).await;
        warm_open(&store, &uri).await;
        // Hold the download at its first chunk.
        recording.pause_next_read();
        drop(permit);
        until_a_read_is_paused(&recording).await;

        run_the_cap_over(&store);
        assert!(store.is_cached(&uri), "the downloading file's entry stays");
        assert!(
            store.stats().current_bytes >= size,
            "the file stays charged while it downloads"
        );

        recording.resume();
        store
            .wait_until_fills_settled(PROMOTE_TIMEOUT)
            .await
            .expect("the download finishes");
        assert!(store.is_mmap_promoted(&uri));
        store.assert_budget_consistent();
    }

    /// A table with more files than the idle-entry cap, read twice: each file is downloaded once,
    /// however often the cap drops and reopens its entry.
    #[tokio::test]
    async fn each_file_is_downloaded_once_over_the_cap() {
        const FILES: usize = 4;
        let (_dir, store, recording) = recording_store(None);
        store.use_heap_budget(HeapBudget::with_budget(None));
        store.set_lazy_entry_cap(1);
        let mut uris = Vec::new();
        for _ in 0..FILES {
            uris.push(put_tiny_superfile(&recording).await.0);
        }
        let from = recording.n_ranges();
        let permit = hold_fill_slot(&store).await;
        for _ in 0..2 {
            for uri in &uris {
                warm_open(&store, uri).await;
                drop(store.release_unheld_lazy_entries_over_cap());
            }
        }
        assert_eq!(store.fills.len(), FILES, "one download per file");
        drop(permit);
        store
            .wait_until_fills_settled(PROMOTE_TIMEOUT)
            .await
            .expect("the downloads finish");

        assert_eq!(
            first_chunks_since(&recording, from),
            FILES,
            "each file once"
        );
        store.assert_budget_consistent();

        // Every file is now local: in its entry, or on disk for the next read.
        let after = recording.n_ranges();
        for uri in &uris {
            warm_open(&store, uri).await;
        }
        assert_eq!(recording.n_ranges(), after, "a third pass makes no GET");
    }

    /// A failed download stays registered, so the next Warm read does not download the file again;
    /// only a read after `FAILED_FILL_RETRY_AFTER` may.
    #[tokio::test]
    async fn a_failed_download_is_not_started_again_by_the_next_read() {
        let (_dir, store, recording) = recording_store(None);
        let (uri, _) = put_tiny_superfile(&recording).await;
        let permit = hold_fill_slot(&store).await;
        warm_open(&store, &uri).await;
        let fill = fill_of(&store, &uri);
        // Every GET of the download now fails.
        recording.delete(&uri.storage_path()).await.expect("delete");
        drop(permit);
        store
            .wait_until_fills_settled(PROMOTE_TIMEOUT)
            .await
            .expect("the download ends");
        let failed_at_us = *fill.failed_at_us.get().expect("the download failed");

        let from = recording.n_ranges();
        let entry = Arc::clone(&store.cached.get(&uri).expect("still lazy"));
        store.maybe_spawn_background_fill(&uri, &uri.storage_path(), &entry, None);
        store
            .wait_until_fills_settled(PROMOTE_TIMEOUT)
            .await
            .expect("nothing runs");
        assert_eq!(recording.n_ranges(), from, "no second download");
        assert!(Arc::ptr_eq(&fill_of(&store, &uri), &fill));

        let retry_after_us = FAILED_FILL_RETRY_AFTER.as_micros() as u64;
        assert!(!fill.may_retry(failed_at_us + retry_after_us - 1));
        assert!(fill.may_retry(failed_at_us + retry_after_us));
    }

    /// A download whose file is deleted from storage under it (its table dropped, its prefix
    /// removed) is still a failure, so the next read does not download it again, but it logs no
    /// warning: nothing is wrong with the cache. It is counted instead.
    ///
    /// Setup: the download waits for its slot, and the file is deleted from storage meanwhile.
    /// The runtime runs on this thread, so the captured logs hold the download's own.
    #[test]
    fn a_download_whose_file_is_gone_from_storage_logs_no_warning() {
        let runtime = Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("runtime");
        let ((fill, gone), logs) = capture_logs(Level::WARN, || {
            runtime.block_on(async {
                let (_dir, store, recording) = recording_store(None);
                let (uri, _) = put_tiny_superfile(&recording).await;
                let permit = hold_fill_slot(&store).await;
                warm_open(&store, &uri).await;
                let fill = fill_of(&store, &uri);
                recording.delete(&uri.storage_path()).await.expect("delete");
                drop(permit);
                store
                    .wait_until_fills_settled(PROMOTE_TIMEOUT)
                    .await
                    .expect("the download ends");
                (fill, store.stats().n_fills_gone_from_storage)
            })
        });

        assert!(fill.failed_at_us.get().is_some(), "still a failure");
        assert!(logs.is_empty(), "no warning, got: {logs}");
        assert_eq!(gone, 1, "counted as gone from storage");
    }

    /// A download that fails for any other storage error still logs a warning, and is not counted
    /// as gone from storage: only a file gone from storage is quiet.
    ///
    /// Setup: as above, but every read of the file fails with `kind` instead of finding it gone.
    #[test]
    fn a_download_failing_for_another_storage_error_logs_a_warning() {
        for kind in [FaultKind::Transient, FaultKind::PermissionDenied] {
            let runtime = Builder::new_current_thread()
                .enable_all()
                .build()
                .expect("runtime");
            let ((fill, gone), logs) = capture_logs(Level::WARN, || {
                runtime.block_on(async {
                    let dir = TempDir::new().expect("tempdir");
                    let local: Arc<dyn StorageProvider> =
                        Arc::new(LocalFsStorageProvider::new(dir.path()).expect("localfs"));
                    let faults = FaultStorage::wrap(local);
                    let (_dir, store, recording) = recording_store_over(
                        dir,
                        Arc::clone(&faults) as Arc<dyn StorageProvider>,
                        None,
                        |_| {},
                    );
                    let (uri, _) = put_tiny_superfile(&recording).await;
                    let permit = hold_fill_slot(&store).await;
                    warm_open(&store, &uri).await;
                    let fill = fill_of(&store, &uri);
                    for op in [FaultOp::Get, FaultOp::GetRange] {
                        faults.fail_with(kind, op, &uri.0.to_string(), usize::MAX);
                    }
                    drop(permit);
                    store
                        .wait_until_fills_settled(PROMOTE_TIMEOUT)
                        .await
                        .expect("the download ends");
                    assert!(faults.fired() > 0, "{kind:?}: the download hit the fault");
                    (fill, store.stats().n_fills_gone_from_storage)
                })
            });

            assert!(fill.failed_at_us.get().is_some(), "{kind:?}: a failure");
            assert!(
                logs.contains("fill: download failed"),
                "{kind:?}: a warning, got: {logs}"
            );
            assert_eq!(gone, 0, "{kind:?}: not counted as gone from storage");
        }
    }

    /// A download whose cache directory is removed under it (a dropped store's, say) ends like a
    /// cancel, not a failure.
    ///
    /// Setup: the download waits for its slot, and the cache directory is removed meanwhile, so it
    /// cannot create its file.
    ///
    /// This test pins that the download is not marked failed and does not stay registered.
    #[tokio::test]
    async fn a_download_whose_cache_directory_is_removed_is_not_a_failure() {
        let (_dir, store, recording) = recording_store(None);
        let (uri, _) = put_tiny_superfile(&recording).await;
        let permit = hold_fill_slot(&store).await;
        warm_open(&store, &uri).await;
        let fill = fill_of(&store, &uri);
        fs::remove_dir_all(&store.config.cache_root).expect("remove the cache directory");
        drop(permit);
        store
            .wait_until_fills_settled(PROMOTE_TIMEOUT)
            .await
            .expect("the download ends");

        assert!(fill.failed_at_us.get().is_none(), "not failed");
        assert!(store.fills.get(&uri).is_none(), "not registered");
    }

    /// A download whose task never runs (its runtime shut down first) still unregisters, or the
    /// file would never download again.
    #[test]
    fn a_fill_dropped_before_it_runs_leaves_no_registration() {
        let runtime = Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("runtime");
        let (_dir, store) = test_store();
        let uri = SuperfileUri::new_v4();
        store.install_block_entry_for_test(uri, dummy_block_source(&store, uri));
        let entry = Arc::clone(&store.cached.get(&uri).expect("entry"));
        // A future that is ready at once never lets the spawned fill run.
        runtime.block_on(async {
            store.maybe_spawn_background_fill(&uri, &uri.storage_path(), &entry, None);
        });
        assert_eq!(store.fills.len(), 1, "registered, not yet run");
        drop(runtime);
        assert!(store.fills.is_empty(), "the dropped task unregistered it");
        assert_eq!(store.fills_running.load(Ordering::Acquire), 0);
    }

    /// A download for a file nobody has open takes only free space. With none, it ends with no GET
    /// and evicts nothing.
    #[tokio::test]
    async fn a_download_for_a_file_nobody_has_open_does_not_evict() {
        let (_dir, store, recording) = recording_store(None);
        store.use_heap_budget(HeapBudget::with_budget(None));
        let (uri, _) = put_tiny_superfile(&recording).await;
        let permit = hold_fill_slot(&store).await;
        warm_open(&store, &uri).await;
        let other = run_the_cap_over(&store);
        assert!(!store.is_cached(&uri), "the cap drops the idle entry");
        // Leave no free space.
        let free = store.disk_budget_bytes() - store.stats().current_bytes;
        assert!(store.try_reserve_without_evicting(free));

        let from = recording.n_ranges();
        drop(permit);
        store
            .wait_until_fills_settled(PROMOTE_TIMEOUT)
            .await
            .expect("the download ends");
        assert_eq!(recording.n_ranges(), from, "no GET");
        assert!(store.is_cached(&other), "nothing evicted");
        assert!(
            store.fills.is_empty(),
            "ended, not failed: a later read may start it"
        );
        store.release_block_bytes(free);
        store.assert_budget_consistent();
    }

    /// A download with no entry to land in is opened and checked before it goes under the cache
    /// name, as an install would check it: the next read opens that file without checking.
    #[tokio::test]
    async fn a_corrupt_download_does_not_land() {
        let (_dir, store, recording) = recording_store(None);
        store.use_heap_budget(HeapBudget::with_budget(None));
        let (uri, _) = put_tiny_superfile(&recording).await;
        let permit = hold_fill_slot(&store).await;
        warm_open(&store, &uri).await;
        run_the_cap_over(&store);
        assert!(!store.is_cached(&uri), "the cap drops the idle entry");
        // The object now arrives with a broken footer.
        let mut corrupt = tiny_superfile_bytes().to_vec();
        let end = corrupt.len();
        corrupt[end - CORRUPT_FOOTER_BYTES..end].fill(0);
        recording
            .put_overwrite(&uri.storage_path(), Bytes::from(corrupt))
            .await
            .expect("overwrite");

        drop(permit);
        store
            .wait_until_fills_settled(PROMOTE_TIMEOUT)
            .await
            .expect("the download ends");
        assert!(!store.cache_path(&uri).exists(), "nothing lands");
        let fill = fill_of(&store, &uri);
        assert!(fill.failed_at_us.get().is_some(), "it failed");
        assert_eq!(leftover_tempfiles(&store), 0);
        store.assert_budget_consistent();
    }

    /// A copy missing its vector blob gets a whole copy's landing checks, the vector blob aside: a
    /// clean one lands with its hole and one with a corrupt full-text byte does not, while with the
    /// checks off the corrupt one lands unchecked.
    #[tokio::test]
    async fn a_holed_copy_gets_a_whole_copys_landing_checks() {
        let clean = tiny_text_vector_superfile_bytes();
        let corrupt = flip_a_byte_only_crcs_notice(&clean);
        for (policy, bytes, lands) in [
            (CrcVerification::Auto, corrupt.clone(), false),
            (CrcVerification::Auto, clean, true),
            (CrcVerification::Never, corrupt, true),
        ] {
            let (_dir, store, _storage) = recording_store_with(None, |cfg| {
                cfg.cold_fetch_mode = ColdFetchMode::LazyForegroundWithBackgroundFill;
                cfg.crc_verification = policy;
            });
            let uri = SuperfileUri::new_v4();
            put_superfile(&store, &uri, bytes).await;
            drop(
                store
                    .open_for_query(&uri, &uri.storage_path(), None, None, ReadIntent::Warm)
                    .await
                    .expect("warm open"),
            );
            store
                .wait_until_fills_settled(PROMOTE_TIMEOUT)
                .await
                .expect("the download ends");
            assert_eq!(
                store.hole_path(&uri).exists(),
                lands,
                "{policy:?}: lands {lands}"
            );
            assert!(!store.cache_path(&uri).exists(), "never as a whole copy");
            assert_eq!(leftover_tempfiles(&store), 0);
            store.assert_budget_consistent();
        }
    }

    /// `bytes` with one byte of its full-text blob flipped that an open without checks reads
    /// clean: damage only the section CRCs notice.
    fn flip_a_byte_only_crcs_notice(bytes: &Bytes) -> Bytes {
        let kv_map = footer::read_kv_metadata(bytes).expect("key-value metadata");
        let at = |key: &str| kv_map[key].parse::<usize>().expect("an offset");
        let fts = at(kv::FTS_OFFSET)..at(kv::FTS_OFFSET) + at(kv::FTS_LENGTH);
        fts.into_iter()
            .map(|at| {
                let mut flipped = bytes.to_vec();
                flipped[at] ^= 0xff;
                Bytes::from(flipped)
            })
            .find(|flipped| {
                SuperfileReader::open_with(flipped.clone(), OpenOptions { verify_crc: false })
                    .is_ok()
                    && SuperfileReader::check_without_vectors(flipped.clone()).is_err()
            })
            .expect("a byte only the CRCs notice")
    }

    /// A download landing on disk replaces an older copy under the other name, so no file is left
    /// that nothing counts.
    #[tokio::test]
    async fn a_landed_download_replaces_a_copy_under_the_other_name() {
        let (_dir, store) = test_store();
        let uri = SuperfileUri::new_v4();
        let size = tiny_superfile_bytes().len() as u64;
        for holed in [true, false] {
            land_tiny_file(&store, &uri, &BackgroundFill::default(), holed);
        }
        assert!(store.cache_path(&uri).exists());
        assert!(
            !store.hole_path(&uri).exists(),
            "the older holed copy is gone"
        );
        assert_eq!(store.stats().current_bytes, size);
        store.assert_budget_consistent();
    }

    /// A cancelled download never lands: the cancel and the landing take the same lock.
    #[tokio::test]
    async fn a_cancelled_download_does_not_land() {
        let (_dir, store) = test_store();
        let uri = SuperfileUri::new_v4();
        land_tiny_file(&store, &uri, &cancelled_fill(), false);
        assert!(!store.cache_path(&uri).exists());
        assert_eq!(leftover_tempfiles(&store), 0);
        assert_eq!(
            store.stats().current_bytes,
            0,
            "its reservation is given back"
        );
        store.assert_budget_consistent();
    }

    /// A lazy entry opened while an earlier download was landing the file starts no second
    /// download: the copy on disk is what the next open maps.
    #[tokio::test]
    async fn a_file_already_on_disk_is_not_downloaded_again() {
        let (_dir, store) = test_store();
        let uri = SuperfileUri::new_v4();
        land_tiny_file(&store, &uri, &BackgroundFill::default(), false);
        store.install_block_entry_for_test(uri, dummy_block_source(&store, uri));
        let entry = Arc::clone(&store.cached.get(&uri).expect("the lazy entry"));

        store.maybe_spawn_background_fill(&uri, &uri.storage_path(), &entry, None);
        assert!(store.fills.is_empty(), "no second download");
    }

    /// Eviction for a download never takes the file the download is for: not its entry, not a copy
    /// on disk, not its block file.
    #[tokio::test]
    async fn eviction_keeps_the_file_it_makes_room_for() {
        let (_dir, store) = test_store();
        let uri = SuperfileUri::new_v4();
        land_tiny_file(&store, &uri, &BackgroundFill::default(), false);

        assert!(store.evict_except(1, Some(&uri)).await.is_err());
        assert!(store.cache_path(&uri).exists(), "kept");
        store.evict_at_least(1).await.expect("evict without keep");
        assert!(!store.cache_path(&uri).exists(), "evicted");
        store.assert_budget_consistent();
    }

    /// A download never evicts its own file to make room, which would cancel it.
    /// - The file's entry holds the only bytes eviction could free.
    /// - The budget is one byte short of what the download needs.
    ///
    /// So the download is skipped, as a Warm open with no room stays lazy: not a failure, so a
    /// later statement may try again. The entry stays.
    #[tokio::test]
    async fn a_download_never_evicts_its_own_file() {
        const ENTRY_BYTES: u64 = 1;
        let (_dir, store) = test_store_with(|cfg| {
            cfg.disk_budget_bytes = RESERVED_BYTES - 1;
            cfg.prefetch_concurrency = 1;
        });
        let uri = SuperfileUri::new_v4();
        insert_lazy_entry(&store, uri, ENTRY_BYTES);
        let result = run_fill_of_reserved_bytes(&store, uri).await;
        assert!(
            matches!(result, Ok(())),
            "no room: it is skipped, not failed"
        );
        assert!(!store.is_mmap_promoted(&uri), "nothing downloaded");
        assert!(store.is_cached(&uri), "the file's entry stays");
        store.assert_budget_consistent();
    }

    /// A download with no memory for its first chunk stops before it reserves disk:
    /// - Another file fills the disk budget, so reserving disk for the download would evict it.
    /// - The memory budget has no room for a chunk.
    ///
    /// So the download fails on memory, and the other file stays.
    #[tokio::test]
    async fn a_download_with_no_memory_room_evicts_nothing() {
        const ENTRY_BYTES: u64 = 1;
        let budget = ConnectionMemoryBudget::with_limit(BUDGET_UNDER_ONE_CHUNK);
        let (_dir, store) = test_store_with(|cfg| {
            cfg.disk_budget_bytes = RESERVED_BYTES;
            cfg.prefetch_concurrency = 1;
            cfg.fill_memory_budget = Some(Arc::clone(&budget));
        });
        let other = SuperfileUri::new_v4();
        insert_lazy_entry(&store, other, RESERVED_BYTES - ENTRY_BYTES);
        let uri = SuperfileUri::new_v4();
        insert_lazy_entry(&store, uri, ENTRY_BYTES);
        let result = run_fill_of_reserved_bytes(&store, uri).await;
        assert!(
            matches!(result, Err(DiskCacheError::FillOverMemoryBudget)),
            "no memory: it fails"
        );
        assert!(store.is_cached(&other), "nothing evicted");
        store.assert_budget_consistent();
    }

    /// Cache a lazy entry for `uri` holding `bytes` of the disk budget, over the tiny superfile.
    fn insert_lazy_entry(store: &Arc<DiskCacheStore>, uri: SuperfileUri, bytes: u64) {
        let reader = SuperfileReader::open(tiny_superfile_bytes()).expect("tiny superfile opens");
        assert!(store.try_reserve_without_evicting(bytes));
        let residency = Residency::Paged {
            block_source: dummy_block_source(store, uri),
        };
        let size_bytes = Arc::new(AtomicU64::new(bytes));
        let accounting = EntryAccounting::Eager;
        cache_entry(
            store,
            uri,
            Arc::new(reader),
            residency,
            size_bytes,
            accounting,
            0,
        );
    }

    /// Run a download of a [`RESERVED_BYTES`] file for `uri` to its end, with no wait to yield to
    /// readers.
    async fn run_fill_of_reserved_bytes(
        store: &Arc<DiskCacheStore>,
        uri: SuperfileUri,
    ) -> Result<(), DiskCacheError> {
        let exit = FillExit::new(store, uri, Arc::default());
        lazy_background_fill(
            &exit,
            uri.storage_path(),
            RESERVED_BYTES,
            Arc::clone(&store.storage),
            None,
            PromotionDefer::start(Duration::ZERO),
        )
        .await
    }

    /// An erased file's waiting download is cancelled: GC deletes the object next, and the local
    /// copy must never outlive it.
    #[tokio::test]
    async fn an_erased_files_download_is_cancelled() {
        let (_dir, store, recording, uri, held, permit, _hole) = store_with_a_parked_fill().await;
        drop(held);
        assert!(store.erase_superfile_local_copy(&uri));
        let from = recording.n_ranges();
        drop(permit);
        wait_for_the_fill_to_exit(&store).await;
        assert_eq!(recording.n_ranges(), from, "no GET");
        assert!(!store.is_cached(&uri));
        assert_eq!(leftover_tempfiles(&store), 0);
        store.assert_budget_consistent();
    }

    /// A cancelled download's exit unregisters only itself, not the newer download a later Warm
    /// read registered for the same file.
    #[tokio::test]
    async fn a_cancelled_downloads_exit_keeps_the_newer_one() {
        // A held reader holds the second download back: any query in the process may wake the
        // cancelled first one early, and the resume meant for its GET would let the second through.
        let (_dir, store, recording) = recording_store_with(None, |cfg| {
            cfg.promotion_defer_timeout = Duration::MAX;
        });
        let (uri, _) = put_tiny_superfile(&recording).await;
        let permit = hold_fill_slot(&store).await;
        warm_open(&store, &uri).await;
        recording.pause_next_read();
        drop(permit);
        until_a_read_is_paused(&recording).await;
        let first = fill_of(&store, &uri);

        store.evict_at_least(1).await.expect("evict the file");
        assert!(first.is_cancelled());
        let held = store
            .open_for_query(&uri, &uri.storage_path(), None, None, ReadIntent::Warm)
            .await
            .expect("a Warm open");
        let second = fill_of(&store, &uri);
        assert!(!Arc::ptr_eq(&first, &second));

        // The first download wakes, sees its cancel and exits; the second, waiting for the held
        // reader, keeps its registration.
        recording.resume();
        timeout(PROMOTE_TIMEOUT, async {
            while store.fills_running.load(Ordering::Acquire) > 1 {
                sleep(FILL_POLL_INTERVAL).await;
            }
        })
        .await
        .expect("the first download exits");
        assert!(
            Arc::ptr_eq(
                store
                    .fills
                    .get(&uri)
                    .expect("the newer one is registered")
                    .value(),
                &second
            ),
            "the newer one stays"
        );
        drop(held);
        store
            .wait_until_fills_settled(PROMOTE_TIMEOUT)
            .await
            .expect("the second download finishes");
        assert!(store.is_mmap_promoted(&uri), "and installs");
        store.assert_budget_consistent();
    }

    /// How much smaller than the file the surplus test's promoted charge is: any amount works, it
    /// only has to leave a surplus in the fill's full-size reservation.
    const SURPLUS_TEST_BYTES: u64 = 100;

    /// How many bytes at the end of a file the corrupt-download test zeroes: enough to break the
    /// footer, which every open reads.
    const CORRUPT_FOOTER_BYTES: usize = 16;

    /// How many bytes at the end of a file the damaged-tail test zeroes: the footer length and
    /// the trailing magic, which a landing sharing a decoded footer reads nowhere else.
    const DAMAGED_TAIL_BYTES: usize = 8;

    /// However a fill ends, its exit unregisters it, gives back what it still holds reserved and
    /// deletes its partial download, and leaves the file's entry alone: the entry serves reads
    /// without it.
    #[tokio::test]
    async fn a_fill_that_ends_gives_back_its_reservation_and_its_download() {
        let (_dir, store) = test_store();
        let uri = SuperfileUri::new_v4();
        store.install_block_entry_for_test(uri, dummy_block_source(&store, uri));
        let before = store.stats().current_bytes;
        let fill: Arc<BackgroundFill> = Arc::default();
        store.fills.insert(uri, Arc::clone(&fill));
        assert!(store.try_reserve_without_evicting(RESERVED_BYTES));
        fill.reserved.store(RESERVED_BYTES, Ordering::Release);
        let tmp = store.tmp_path(&uri);
        std::fs::write(&tmp, b"partial-download-bytes").expect("seed tmp scratch file");

        drop(FillExit {
            store: Arc::downgrade(&store),
            uri,
            fill,
            tmp: tmp.clone(),
        });

        assert!(store.fills.is_empty(), "unregistered");
        assert_eq!(
            store.stats().current_bytes,
            before,
            "its reservation came back"
        );
        assert!(!tmp.exists(), "its partial download is deleted");
        assert!(store.is_cached(&uri), "the file's entry stays");
        store.assert_budget_consistent();
    }

    // ----- warm insert path (insert_warm + cold-free path) -----

    #[tokio::test]
    async fn reader_hybrid_cold_then_stays_lazy_without_full_promotion() {
        let (_dir, store) = test_store();
        let uri = SuperfileUri::new_v4();
        put_superfile(&store, &uri, tiny_superfile_bytes()).await;

        // reader() dispatches by config default.
        let r = store.reader(&uri).await.expect("cold hybrid");
        assert_eq!(r.n_docs(), 1);
        assert_eq!(store.stats().n_cold_fetches, 1);
        assert_eq!(store.stats().n_entries, 1);

        // Warm path remains lazy/block-backed by design (no full-file barrier).
        assert!(!store.is_mmap_promoted(&uri));

        // Warm hit reuses cached reader; no extra cold fetch.
        let _r2 = store.reader(&uri).await.expect("warm");
        assert_eq!(store.stats().n_cold_fetches, 1);
    }

    #[tokio::test]
    async fn reader_hybrid_empty_object_zero_chunks() {
        // size == 0 takes the n_chunks == 0 branch in cold_fetch_hybrid;
        // the empty buffer fails to parse as a superfile, surfacing an
        // open error rather than a cache entry.
        let (_dir, store) = test_store();
        let uri = SuperfileUri::new_v4();
        put_superfile(&store, &uri, Bytes::new()).await;
        let err = store.reader(&uri).await.expect_err("empty not a superfile");
        let _ = format!("{err}");
    }

    /// A hybrid fetch that fails after reserving must give the reservation back, or every failed
    /// open shrinks the budget for good.
    #[tokio::test]
    async fn hybrid_fetch_failure_leaves_the_ledger_balanced() {
        let (_dir, store) = test_store_with(|cfg| {
            cfg.cold_fetch_mode = ColdFetchMode::HybridWithPrefetch;
        });
        let uri = SuperfileUri::new_v4();
        put_superfile(&store, &uri, Bytes::from_static(b"not a superfile")).await;

        store
            .reader(&uri)
            .await
            .expect_err("garbage does not open as a superfile");

        assert_eq!(
            store.stats().current_bytes,
            0,
            "the failed fetch's reservation came back"
        );
        assert_eq!(store.stats().n_entries, 0);
        store.assert_budget_consistent();
    }

    /// A finished fill's download: `bytes` in a fresh fill tempfile, mmapped and opened the way the
    /// fill opens it, charged `size`.
    fn finished_fill(
        store: &Arc<DiskCacheStore>,
        uri: &SuperfileUri,
        bytes: &Bytes,
        size: u64,
    ) -> (PathBuf, Arc<CachedEntry>) {
        let tmp = store.tmp_path(uri);
        std::fs::write(&tmp, bytes.as_ref()).expect("write the fill's tempfile");
        let (mmap, mapped) = mmap_readonly_with_handle(&tmp).expect("mmap");
        let reader = Arc::new(
            SuperfileReader::open_with(mapped, OpenOptions { verify_crc: false }).expect("open"),
        );
        (tmp, store.build_mmap_entry(reader, mmap, size, None))
    }

    /// A fill whose file was evicted.
    fn cancelled_fill() -> BackgroundFill {
        let fill = BackgroundFill::default();
        fill.cancelled.store(true, Ordering::Release);
        fill
    }

    /// Temp files left in the cache root: fetch and fill tempfiles alike.
    fn leftover_tempfiles(store: &Arc<DiskCacheStore>) -> usize {
        std::fs::read_dir(&store.config.cache_root)
            .expect("cache root")
            .flatten()
            .filter(|e| {
                e.file_name()
                    .to_str()
                    .is_some_and(|n| SuperfileUri::from_cache_tmp_filename(n).is_some())
            })
            .count()
    }

    /// Evicted mid-fill: the fill is cancelled, so nothing is installed, the tempfile goes, nothing
    /// lands under the cache name, and a fill with no reservation of its own touches no budget.
    #[tokio::test]
    async fn fill_finishing_on_an_evicted_slot_deletes_its_tempfile() {
        let (_dir, store) = test_store();
        let uri = SuperfileUri::new_v4();
        let bytes = tiny_superfile_bytes();
        let size = bytes.len() as u64;
        let (tmp, entry) = finished_fill(&store, &uri, &bytes, size);
        let final_path = store.cache_path(&uri);

        let before = store.current_bytes.load(Ordering::Acquire);
        let fill = cancelled_fill();
        let installed = store.install_promoted_entry(
            uri,
            entry,
            &tmp,
            &final_path,
            |current| fill.may_replace(Some(current)),
            0,
        );

        assert!(installed.is_none(), "an evicted file is not reinstated");
        assert!(!tmp.exists(), "the tempfile is deleted");
        assert!(!final_path.exists(), "nothing lands under the cache name");
        assert_eq!(store.current_bytes.load(Ordering::Acquire), before);
        assert_eq!(store.stats().n_entries, 0);
        store.assert_budget_consistent();
    }

    /// A fill that reserved for itself (the Stream-then-Warm shape) and finds its file evicted must
    /// give that reservation back, or every evict-during-fill shrinks the budget for good.
    #[tokio::test]
    async fn fill_finishing_on_an_evicted_slot_releases_its_own_reservation() {
        let (_dir, store) = test_store();
        let uri = SuperfileUri::new_v4();
        let bytes = tiny_superfile_bytes();
        let size = bytes.len() as u64;
        let (tmp, entry) = finished_fill(&store, &uri, &bytes, size);

        let before = store.current_bytes.load(Ordering::Acquire);
        store
            .reserve_manual(size)
            .await
            .expect("the fill's own reservation");
        let fill = cancelled_fill();
        let installed = store.install_promoted_entry(
            uri,
            entry,
            &tmp,
            &store.cache_path(&uri),
            |current| fill.may_replace(Some(current)),
            size,
        );

        assert!(installed.is_none(), "an evicted file is not reinstated");
        assert_eq!(
            store.current_bytes.load(Ordering::Acquire),
            before,
            "the fill's reservation came back"
        );
        store.assert_budget_consistent();
    }

    /// Someone else's whole file beats a finishing fill: it keeps its entry, its charge and its
    /// file on disk, byte for byte (the fill never renames over it), and the fill gives back only
    /// what it reserved for itself.
    #[tokio::test]
    async fn fill_finishing_over_a_whole_file_keeps_it_and_its_file() {
        let (_dir, store) = test_store();
        let uri = SuperfileUri::new_v4();
        let bytes = tiny_superfile_bytes();
        let size = bytes.len() as u64;
        seed_cache_file(&store, &uri, &bytes);
        let stranger = store
            .fetch_from_disk_cache(
                &uri,
                &uri.storage_path(),
                None,
                ReadIntent::Warm,
                None,
                Vectors::Open,
            )
            .await
            .expect("disk probe")
            .expect("whole file admitted");

        store
            .reserve_manual(size)
            .await
            .expect("the fill's own reservation");

        let charged_before = store.stats().current_bytes;

        // Different bytes in the fill's download, so an overwrite would show.
        let other = tiny_vector_superfile_bytes();
        let (tmp, promoted) = finished_fill(&store, &uri, &other, other.len() as u64);
        let final_path = store.cache_path(&uri);
        let installed = store.install_promoted_entry(
            uri,
            promoted,
            &tmp,
            &final_path,
            a_download_may_replace,
            size,
        );

        assert!(installed.is_none(), "a redundant download is not installed");
        assert!(Arc::ptr_eq(
            &store.cached.get(&uri).expect("still cached").reader,
            &stranger.reader
        ));
        assert_eq!(
            std::fs::read(&final_path).expect("the stranger's file"),
            bytes.as_ref(),
            "the stranger's file on disk is untouched"
        );
        assert!(!tmp.exists(), "the fill's tempfile is deleted");
        assert_eq!(
            store.stats().current_bytes,
            charged_before - size,
            "only the fill's own reservation is released"
        );
        store.assert_budget_consistent();
    }

    /// A finished local copy beats range reads: a fill installs over the file's lazy entry, takes
    /// over that entry's full charge, and only then moves its file under the cache name.
    #[tokio::test]
    async fn fill_installs_over_the_files_lazy_entry() {
        let (_dir, store) = test_store();
        let uri = SuperfileUri::new_v4();
        let bytes = tiny_superfile_bytes();
        let size = bytes.len() as u64;
        put_superfile(&store, &uri, bytes.clone()).await;
        store
            .open_for_query(&uri, &uri.storage_path(), None, None, ReadIntent::Warm)
            .await
            .expect("a Warm open: lazy, charged in full");
        assert_eq!(store.stats().current_bytes, size);

        let (tmp, promoted) = finished_fill(&store, &uri, &bytes, size);
        let final_path = store.cache_path(&uri);
        let installed = store.install_promoted_entry(
            uri,
            promoted,
            &tmp,
            &final_path,
            a_download_may_replace,
            0,
        );

        assert!(
            installed.is_some(),
            "the finished copy replaces the lazy one"
        );
        assert!(store.is_mmap_promoted(&uri));
        assert!(
            final_path.exists() && !tmp.exists(),
            "renamed into the cache"
        );
        assert_eq!(
            store.stats().current_bytes,
            size,
            "the lazy entry's charge now backs the mmap"
        );
        store.assert_budget_consistent();
    }

    /// A lazy entry charged per block leaves no full charge to inherit. With room in the budget the
    /// fill tops up and installs; without room the download is thrown away, leaving no file.
    #[tokio::test]
    async fn fill_over_a_per_block_lazy_entry_installs_only_with_room() {
        let bytes = tiny_superfile_bytes();
        let size = bytes.len() as u64;
        for (budget, expect_installed) in [(u64::MAX, true), (size - 1, false)] {
            let (_dir, store) = test_store_with(|cfg| cfg.disk_budget_bytes = budget);
            let uri = SuperfileUri::new_v4();
            put_superfile(&store, &uri, bytes.clone()).await;
            store
                .open_for_query(&uri, &uri.storage_path(), None, None, ReadIntent::Stream)
                .await
                .expect("a Stream open: lazy, charged per block");

            let (tmp, promoted) = finished_fill(&store, &uri, &bytes, size);
            let final_path = store.cache_path(&uri);
            let installed = store.install_promoted_entry(
                uri,
                promoted,
                &tmp,
                &final_path,
                a_download_may_replace,
                0,
            );

            assert_eq!(installed.is_some(), expect_installed, "budget {budget}");
            assert_eq!(store.is_mmap_promoted(&uri), expect_installed);
            assert_eq!(final_path.exists(), expect_installed);
            assert!(!tmp.exists(), "the tempfile never outlives the install");
            store.assert_budget_consistent();
        }
    }

    /// `uri`'s Stream-opened entry and its block source, the way a statement's planning opens a
    /// file it may read only the metadata of.
    async fn stream_entry(
        store: &Arc<DiskCacheStore>,
        uri: &SuperfileUri,
    ) -> (Arc<SuperfileReader>, Arc<BlockCachedSource>) {
        let reader = store
            .open_for_query(uri, &uri.storage_path(), None, None, ReadIntent::Stream)
            .await
            .expect("a Stream open: lazy, charged per block");
        let source = Arc::clone(
            store
                .cached
                .get(uri)
                .expect("entry cached")
                .block_source()
                .expect("a Stream entry is Paged"),
        );
        (reader, source)
    }

    /// The bytes charged once `other` is read whole and `uri` is opened for a statement, with no
    /// budget in the way: what the cache holds when `uri`'s download asks for room.
    async fn charged_before_download(
        bytes: &Bytes,
        other: &SuperfileUri,
        uri: &SuperfileUri,
    ) -> u64 {
        let (_dir, store) = test_store_with(|cfg| cfg.disk_budget_bytes = u64::MAX);
        put_superfile(&store, other, bytes.clone()).await;
        put_superfile(&store, uri, bytes.clone()).await;
        let (_other_reader, other_source) = stream_entry(&store, other).await;
        other_source
            .range(0, other_source.size())
            .await
            .expect("read the other file whole");
        let _entry = stream_entry(&store, uri).await;
        store.block_jobs_settled().await;
        store.stats().current_bytes
    }

    /// A file armed to download when its rows are decoded, in a cache that holds it only once an
    /// idle file is evicted, downloads after the statement lets it go: its entry is still cached,
    /// so the download may evict for its room.
    #[tokio::test]
    async fn a_decoded_files_download_evicts_for_its_room_after_the_statement() {
        let bytes = tiny_superfile_bytes();
        let size = bytes.len() as u64;
        let (other, uri) = (SuperfileUri::new_v4(), SuperfileUri::new_v4());
        let charged = charged_before_download(&bytes, &other, &uri).await;
        // One byte short of the file on top of what is charged: the download needs the other
        // file's room, and has it once that file is evicted.
        let (_dir, store) = test_store_with(|cfg| cfg.disk_budget_bytes = charged + size - 1);
        put_superfile(&store, &other, bytes.clone()).await;
        put_superfile(&store, &uri, bytes.clone()).await;
        let (other_reader, other_source) = stream_entry(&store, &other).await;
        other_source
            .range(0, other_source.size())
            .await
            .expect("read the other file whole");
        drop(other_source);
        drop(other_reader);
        let (reader, source) = stream_entry(&store, &uri).await;
        store.block_jobs_settled().await;
        let statement = Arc::new(ArmingStatement);
        store.download_on_row_read(&uri, &uri.storage_path(), None, &statement);
        source.decoding_rows();
        drop(source);
        drop(reader);
        store
            .wait_until_fills_settled(PROMOTE_TIMEOUT)
            .await
            .expect("the download settles");
        assert!(store.is_mmap_promoted(&uri), "the file is on disk whole");
        assert!(!store.is_cached(&other), "the idle file was evicted for it");
        store.assert_budget_consistent();
    }

    /// A file whose download ended without landing is armed again by the next statement whose
    /// planning opens it, and downloads when that statement decodes its rows: a skipped download
    /// is retried, never final for the life of the file's entry.
    #[tokio::test]
    async fn a_file_whose_download_was_skipped_downloads_when_decoded_again() {
        let (_dir, store) = test_store();
        let uri = SuperfileUri::new_v4();
        put_superfile(&store, &uri, tiny_superfile_bytes()).await;
        let (reader, source) = stream_entry(&store, &uri).await;
        let statement = Arc::new(ArmingStatement);
        store.download_on_row_read(&uri, &uri.storage_path(), None, &statement);
        source.decoding_rows();
        // The download waits while the reader holds the file. Cancel it, as a download that
        // found no room ends: unregistered, never landing.
        store.cancel_fill(&uri);
        store.download_on_row_read(&uri, &uri.storage_path(), None, &statement);
        source.decoding_rows();
        drop(source);
        drop(reader);
        store
            .wait_until_fills_settled(PROMOTE_TIMEOUT)
            .await
            .expect("the downloads settle");
        assert!(
            store.is_mmap_promoted(&uri),
            "the second decode downloaded it"
        );
        store.assert_budget_consistent();
    }

    /// A download that finds no room while a statement still holds the other files, past the
    /// defer window, ends quietly: not a failure, so nothing waits out a retry, and the next
    /// statement that decodes the file's rows downloads it.
    #[tokio::test]
    async fn a_download_with_no_room_past_the_defer_window_is_retried_by_the_next_statement() {
        let bytes = tiny_superfile_bytes();
        let size = bytes.len() as u64;
        let (other, uri) = (SuperfileUri::new_v4(), SuperfileUri::new_v4());
        let charged = charged_before_download(&bytes, &other, &uri).await;
        // One byte short of the file on top of what is charged: the download needs the other
        // file's room, which it cannot have while that file is held.
        let (_dir, store) = test_store_with(|cfg| {
            cfg.disk_budget_bytes = charged + size - 1;
            cfg.promotion_defer_timeout = Duration::ZERO;
        });
        put_superfile(&store, &other, bytes.clone()).await;
        put_superfile(&store, &uri, bytes.clone()).await;
        let (other_reader, other_source) = stream_entry(&store, &other).await;
        other_source
            .range(0, other_source.size())
            .await
            .expect("read the other file whole");
        let (reader, source) = stream_entry(&store, &uri).await;
        store.block_jobs_settled().await;
        let first = Arc::new(ArmingStatement);
        store.download_on_row_read(&uri, &uri.storage_path(), None, &first);
        source.decoding_rows();
        store
            .wait_until_fills_settled(PROMOTE_TIMEOUT)
            .await
            .expect("the download settles");
        assert!(
            !store.is_mmap_promoted(&uri),
            "no room while the other file is held"
        );
        assert!(
            !store.fills.contains_key(&uri),
            "skipped, not failed: no download waits out a retry"
        );
        drop((first, other_source, other_reader));
        let next = Arc::new(ArmingStatement);
        store.download_on_row_read(&uri, &uri.storage_path(), None, &next);
        source.decoding_rows();
        drop((source, reader));
        store
            .wait_until_fills_settled(PROMOTE_TIMEOUT)
            .await
            .expect("the download settles");
        assert!(
            store.is_mmap_promoted(&uri),
            "the next statement downloaded it"
        );
        store.assert_budget_consistent();
    }

    /// An arm whose statement has ended starts nothing: a later statement that decodes the
    /// file's rows without arming it, as one reading by ranges alone does, downloads nothing.
    #[tokio::test]
    async fn an_arm_ends_with_its_statement() {
        let (_dir, store) = test_store();
        let uri = SuperfileUri::new_v4();
        put_superfile(&store, &uri, tiny_superfile_bytes()).await;
        let (reader, source) = stream_entry(&store, &uri).await;
        let statement = Arc::new(ArmingStatement);
        store.download_on_row_read(&uri, &uri.storage_path(), None, &statement);
        drop(statement);
        source.decoding_rows();
        drop((source, reader));
        store
            .wait_until_fills_settled(PROMOTE_TIMEOUT)
            .await
            .expect("nothing to settle");
        assert!(!store.is_mmap_promoted(&uri), "nothing downloaded");
        assert!(store.is_cached(&uri), "the file stays cached by ranges");
    }

    /// A finished download is never installed into an empty slot; the fill leaves it on disk
    /// instead.
    #[tokio::test]
    async fn fill_with_no_entry_is_not_installed() {
        let (_dir, store) = test_store();
        let uri = SuperfileUri::new_v4();
        let bytes = tiny_superfile_bytes();
        let (tmp, promoted) = finished_fill(&store, &uri, &bytes, bytes.len() as u64);
        let installed = store.install_promoted_entry(
            uri,
            promoted,
            &tmp,
            &store.cache_path(&uri),
            a_download_may_replace,
            0,
        );
        assert!(installed.is_none());
        assert!(!store.is_cached(&uri));
        assert!(!tmp.exists(), "the tempfile never outlives the install");
        store.assert_budget_consistent();
    }

    /// A download left on disk is charged its size once, from its reservation, also over an older
    /// record for the same file.
    #[tokio::test]
    async fn a_landed_download_is_charged_once() {
        let (_dir, store) = test_store();
        let uri = SuperfileUri::new_v4();
        let bytes = tiny_superfile_bytes();
        let size = bytes.len() as u64;
        for reserved in [size, size + SURPLUS_TEST_BYTES] {
            let tmp = store.tmp_path(&uri);
            fs::write(&tmp, &bytes).expect("write the download");
            assert!(store.try_reserve_without_evicting(reserved));
            store.land_on_disk(
                &uri,
                &BackgroundFill::default(),
                &tmp,
                &store.cache_path(&uri),
                false,
                size,
                reserved,
            );
            assert!(!tmp.exists());
            assert!(store.cache_path(&uri).exists());
            assert_eq!(store.stats().current_bytes, size, "reserved {reserved}");
            store.assert_budget_consistent();
        }
    }

    /// The whole race, end to end: a Warm fill runs while a query holds the reader, the file is
    /// evicted, which cancels the fill, and a query reopens the file lazily. A Warm reopen starts
    /// the file's download again and that one wins the slot; a Stream reopen leaves it lazy. Either
    /// way the setup is complete (no stray tempfiles), the ledger honest, and the next read must not
    /// fetch or throw anything away. The fixture has vectors, so the copy lands under the hole name.
    #[tokio::test]
    async fn an_evicted_file_downloads_again_only_on_a_warm_reopen() {
        for reopen in [ReadIntent::Stream, ReadIntent::Warm] {
            let (_dir, store) = test_store_with(|cfg| {
                cfg.cold_fetch_mode = ColdFetchMode::LazyForegroundWithBackgroundFill;
                // The fill runs alongside the held query, as it does once the window closes.
                cfg.promotion_defer_timeout = Duration::ZERO;
                cfg.prefetch_concurrency = 1;
            });
            let uri = SuperfileUri::new_v4();
            put_superfile(&store, &uri, tiny_vector_superfile_bytes()).await;
            // Hold the only fill permit, so the fill parks right before its download until the
            // eviction and the reopen have happened.
            let permit = hold_fill_slot(&store).await;

            let held = store
                .open_for_query(&uri, &uri.storage_path(), None, None, ReadIntent::Warm)
                .await
                .expect("warm open starts the fill");
            store.evict_at_least(1).await.expect("evict mid-fill");
            let reopened = store
                .open_for_query(&uri, &uri.storage_path(), None, None, reopen)
                .await
                .expect("a query reopens the file");
            drop(permit);
            let warm = reopen == ReadIntent::Warm;

            if warm {
                assert!(
                    poll_until_mmap_promoted(&store, &uri, PROMOTE_TIMEOUT).await,
                    "the new fill wins the slot"
                );
            }
            drop(held);
            drop(reopened);
            store
                .wait_until_fills_settled(PROMOTE_TIMEOUT)
                .await
                .expect("fills settle");

            assert_eq!(
                store.hole_path(&uri).exists(),
                warm,
                "{reopen:?}: file in the cache only after a Warm reopen"
            );
            assert_eq!(
                leftover_tempfiles(&store),
                0,
                "{reopen:?}: no stray tempfiles"
            );
            // The reopened query's block write may still be queued: its run is charged
            // before it lands.
            store.block_jobs_settled().await;
            store.assert_budget_consistent();

            let fetches = store.stats().n_cold_fetches;
            store
                .open_for_query(&uri, &uri.storage_path(), None, None, ReadIntent::Stream)
                .await
                .expect("next read");
            assert_eq!(
                store.stats().n_cold_fetches,
                fetches,
                "{reopen:?}: the next read is served locally"
            );
            assert_eq!(
                store.hole_path(&uri).exists(),
                warm,
                "{reopen:?}: nothing local was thrown away"
            );
            assert!(
                store.blocks_path(&uri).exists(),
                "{reopen:?}: nothing local was thrown away"
            );
        }
    }

    /// A promotion that keeps the vector blob on a block source charging its own blocks is charged
    /// the file minus its hole: the hole is not on disk, and its blocks are already charged.
    #[tokio::test]
    async fn vector_hole_promotion_charges_the_file_minus_its_hole() {
        let (_dir, store) = test_store_with(|cfg| {
            cfg.cold_fetch_mode = ColdFetchMode::LazyForegroundWithBackgroundFill;
        });
        let uri = SuperfileUri::new_v4();
        let bytes = tiny_vector_superfile_bytes();
        let size = bytes.len() as u64;
        put_superfile(&store, &uri, bytes).await;

        let reader = store
            .open_for_query(&uri, &uri.storage_path(), None, None, ReadIntent::Stream)
            .await
            .expect("stream open");
        let (vec_off, vec_len) = vector_blob_range(&reader).expect("vector blob");
        let source = Arc::clone(
            store
                .cached
                .get(&uri)
                .expect("lazy entry")
                .block_source()
                .expect("paged"),
        );
        source
            .range(vec_off, vec_len)
            .await
            .expect("a query touches the vector blocks");
        store.block_jobs_settled().await;
        let blocks = source.filled_bytes_handle().load(Ordering::Acquire);
        drop(source);
        drop(reader);

        drop(
            store
                .open_for_query(&uri, &uri.storage_path(), None, None, ReadIntent::Warm)
                .await
                .expect("warm open starts the fill"),
        );
        store
            .wait_until_mmap_promoted(&uri, PROMOTE_TIMEOUT)
            .await
            .expect("promote");

        assert_eq!(
            store.stats().current_bytes,
            size - vec_len + blocks,
            "mmap charged without the hole, blocks charged once"
        );
        store.assert_budget_consistent();
    }

    /// A fill that reserved more than its entry is charged (the Stream-then-Warm shape) gives the
    /// surplus back when it installs over a per-block lazy entry.
    #[tokio::test]
    async fn fill_returns_the_surplus_of_its_own_reservation() {
        let (_dir, store) = test_store();
        let uri = SuperfileUri::new_v4();
        let bytes = tiny_superfile_bytes();
        let size = bytes.len() as u64;
        put_superfile(&store, &uri, bytes.clone()).await;
        store
            .open_for_query(&uri, &uri.storage_path(), None, None, ReadIntent::Stream)
            .await
            .expect("a Stream open: lazy, charged per block");
        store
            .reserve_manual(size)
            .await
            .expect("the fill's own reservation");

        let charge = size - SURPLUS_TEST_BYTES;
        let (tmp, promoted) = finished_fill(&store, &uri, &bytes, charge);
        let installed = store.install_promoted_entry(
            uri,
            promoted,
            &tmp,
            &store.cache_path(&uri),
            a_download_may_replace,
            size,
        );

        assert!(installed.is_some());
        assert_eq!(
            store.stats().current_bytes,
            charge,
            "the surplus came back, the lazy entry's blocks went with it"
        );
        store.assert_budget_consistent();
    }

    /// An eviction that lands between the install and the rename leaves the slot empty; the file
    /// the rename then puts under the cache name belongs to nobody and must go.
    #[tokio::test]
    async fn file_renamed_after_an_eviction_is_removed() {
        let (_dir, store) = test_store();
        let uri = SuperfileUri::new_v4();
        let tmp = store.tmp_path(&uri);
        std::fs::write(&tmp, tiny_superfile_bytes().as_ref()).expect("the fill's tempfile");
        let final_path = store.cache_path(&uri);

        // The slot is already empty, as if eviction ran right after the install.
        store.move_into_cache(uri, &tmp, &final_path);

        assert!(
            !tmp.exists() && !final_path.exists(),
            "no orphan left behind"
        );
    }

    /// A release that lands between the install and the rename leaves the copy recorded and
    /// charged, so the rename keeps the file and the next read reopens it from disk.
    #[tokio::test]
    async fn a_copy_released_between_install_and_rename_is_kept() {
        let (_dir, store) = test_store();
        let uri = SuperfileUri::new_v4();
        let bytes = tiny_superfile_bytes();
        let size = bytes.len() as u64;
        put_superfile(&store, &uri, bytes.clone()).await;
        store
            .reserve_manual(size)
            .await
            .expect("the fill's own reservation");
        let (tmp, entry) = finished_fill(&store, &uri, &bytes, size);
        // Installed, as the fill does under the shard lock, and not yet renamed.
        store.cached.insert(uri, entry);
        drop(store.release_entry(&uri).expect("let go at rest"));

        let final_path = store.cache_path(&uri);
        store.move_into_cache(uri, &tmp, &final_path);
        assert!(final_path.exists(), "the released copy stayed");
        store.assert_budget_consistent();

        let before = store.stats();
        store
            .open_for_query(&uri, &uri.storage_path(), None, None, ReadIntent::Stream)
            .await
            .expect("reopen");
        let after = store.stats();
        assert_eq!(after.n_cold_fetches, before.n_cold_fetches, "no refetch");
        assert_eq!(after.n_disk_reuses - before.n_disk_reuses, 1, "copy reused");
        store.assert_budget_consistent();
    }

    /// A rename that fails leaves the installed entry serving from its mmap and deletes the
    /// tempfile, which would otherwise sit uncharged until a restart reclaims it.
    #[tokio::test]
    async fn a_failed_rename_keeps_the_entry_and_drops_the_tempfile() {
        let (_dir, store) = test_store();
        let uri = SuperfileUri::new_v4();
        let bytes = tiny_superfile_bytes();
        let size = bytes.len() as u64;
        put_superfile(&store, &uri, bytes.clone()).await;
        store
            .open_for_query(&uri, &uri.storage_path(), None, None, ReadIntent::Warm)
            .await
            .expect("a Warm open: lazy, charged in full");
        // A directory under the cache name makes the rename fail.
        let final_path = store.cache_path(&uri);
        std::fs::create_dir(&final_path).expect("block the cache name");

        let (tmp, promoted) = finished_fill(&store, &uri, &bytes, size);
        let installed = store.install_promoted_entry(
            uri,
            promoted,
            &tmp,
            &final_path,
            a_download_may_replace,
            0,
        );

        let installed = installed.expect("the install itself succeeds");
        assert_eq!(installed.reader.n_docs(), 1, "served from the mmap");
        assert!(!tmp.exists(), "the tempfile is deleted");
        store.assert_budget_consistent();
    }

    /// The hybrid finalizer takes the same path: install first, then rename, so the finished file
    /// ends up under the cache name with no tempfile left over.
    #[tokio::test]
    async fn hybrid_finalizer_lands_its_file_under_the_cache_name() {
        let (_dir, store) = test_store_with(|cfg| {
            cfg.cold_fetch_mode = ColdFetchMode::HybridWithPrefetch;
        });
        let uri = SuperfileUri::new_v4();
        put_superfile(&store, &uri, tiny_superfile_bytes()).await;

        drop(store.reader(&uri).await.expect("hybrid cold fetch"));
        store
            .wait_until_mmap_promoted(&uri, PROMOTE_TIMEOUT)
            .await
            .expect("the finalizer promotes");

        assert!(store.cache_path(&uri).exists(), "file under the cache name");
        assert_eq!(leftover_tempfiles(&store), 0, "no stray tempfiles");
        store.assert_budget_consistent();
    }

    /// A fill that will keep the vector blob on its entry's block source reserves only what the
    /// file will hold, not the file plus a hole it never writes.
    #[tokio::test]
    async fn vector_hole_fill_reserves_the_file_minus_its_hole() {
        let (_dir, store) = test_store_with(|cfg| {
            cfg.cold_fetch_mode = ColdFetchMode::LazyForegroundWithBackgroundFill;
            cfg.prefetch_concurrency = 1;
        });
        let uri = SuperfileUri::new_v4();
        let bytes = tiny_vector_superfile_bytes();
        let size = bytes.len() as u64;
        put_superfile(&store, &uri, bytes).await;
        let reader = store
            .open_for_query(&uri, &uri.storage_path(), None, None, ReadIntent::Stream)
            .await
            .expect("stream open");
        let (_, vec_len) = vector_blob_range(&reader).expect("vector blob");
        drop(reader);

        drop(
            store
                .open_for_query(&uri, &uri.storage_path(), None, None, ReadIntent::Warm)
                .await
                .expect("warm open starts the fill"),
        );
        let fill = fill_of(&store, &uri);
        let most_reserved = timeout(PROMOTE_TIMEOUT, async {
            let mut most = 0;
            while !store.fills.is_empty() {
                most = most.max(fill.reserved.load(Ordering::Acquire));
                yield_now().await;
            }
            most
        })
        .await
        .expect("the fill finishes");

        assert!(store.is_mmap_promoted(&uri));
        assert_eq!(most_reserved, size - vec_len, "the hole is never reserved");
        // The stream open's block write may still be queued: its run is charged before it lands,
        // and it lands on the shared I/O runtime, which under load can run it after the download
        // is done.
        store.block_jobs_settled().await;
        store.assert_budget_consistent();
    }

    #[test]
    fn every_download_gets_its_own_tempfile() {
        let (_dir, store) = test_store();
        let uri = SuperfileUri::new_v4();
        let (a, b) = (store.tmp_path(&uri), store.tmp_path(&uri));
        assert_ne!(
            a, b,
            "two downloads of one superfile never share a tempfile"
        );
        for path in [&a, &b] {
            let name = path.file_name().and_then(|n| n.to_str()).expect("name");
            assert_eq!(
                SuperfileUri::from_cache_tmp_filename(name),
                Some(uri),
                "the scan still recognises it"
            );
        }
    }

    /// Two stores over one directory, as two connections to one table build, number their
    /// downloads apart: the first download of one superfile in each never shares a tempfile.
    #[test]
    fn two_stores_over_one_directory_never_share_a_tempfile() {
        let (_dir, store) = test_store();
        let other = reopen_store(&store, |_| {});
        let uri = SuperfileUri::new_v4();
        assert_ne!(store.tmp_path(&uri), other.tmp_path(&uri));
    }

    #[tokio::test]
    async fn cold_fetch_uses_caller_storage_not_cache_embedded_storage() {
        use crate::storage::{LocalFsStorageProvider, PrefixedStorageProvider};

        let dir = TempDir::new().expect("tempdir");
        let user_storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("user root"));
        let hidden_root = dir.path().join("hidden_prefix");
        std::fs::create_dir_all(&hidden_root).expect("hidden root");
        let hidden_storage: Arc<dyn StorageProvider> = Arc::new(PrefixedStorageProvider::new(
            Arc::clone(&user_storage),
            "hidden_prefix",
        ));

        let cache = DiskCacheStore::new_unpinned(
            Arc::clone(&user_storage),
            DiskCacheConfig {
                cache_root: dir.path().join("cache"),
                mmap_cold_threshold_secs: 0,
                ..Default::default()
            },
        )
        .expect("cache");

        let uri = SuperfileUri::new_v4();
        let bytes = tiny_superfile_bytes();
        hidden_storage
            .put_atomic(&uri.storage_path(), bytes.clone())
            .await
            .expect("put at hidden prefix");

        let reader = cache
            .open_for_query(
                &uri,
                &uri.storage_path(),
                None,
                Some(&hidden_storage),
                ReadIntent::Warm,
            )
            .await
            .expect("cold fetch via caller storage");
        assert_eq!(reader.n_docs(), 1);
        assert_eq!(cache.stats().n_cold_fetches, 1);
    }

    /// Bench default (`LazyForegroundWithBackgroundFill`): the lazy inner
    /// `StorageRangeSource` must honor the caller's prefixed storage, not
    /// the cache's embedded user-root provider.
    #[tokio::test]
    async fn lazy_cold_fetch_uses_caller_storage_not_cache_embedded_storage() {
        use crate::storage::{LocalFsStorageProvider, PrefixedStorageProvider};

        let dir = TempDir::new().expect("tempdir");
        let user_storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("user root"));
        let hidden_root = dir.path().join("hidden_prefix");
        std::fs::create_dir_all(&hidden_root).expect("hidden root");
        let hidden_storage: Arc<dyn StorageProvider> = Arc::new(PrefixedStorageProvider::new(
            Arc::clone(&user_storage),
            "hidden_prefix",
        ));

        let cache = DiskCacheStore::new_unpinned(
            Arc::clone(&user_storage),
            DiskCacheConfig {
                cache_root: dir.path().join("cache"),
                cold_fetch_mode: ColdFetchMode::LazyForegroundWithBackgroundFill,
                mmap_cold_threshold_secs: 0,
                ..Default::default()
            },
        )
        .expect("cache");

        let uri = SuperfileUri::new_v4();
        let bytes = tiny_superfile_bytes();
        hidden_storage
            .put_atomic(&uri.storage_path(), bytes.clone())
            .await
            .expect("put at hidden prefix");

        let reader = cache
            .open_for_query(
                &uri,
                &uri.storage_path(),
                None,
                Some(&hidden_storage),
                ReadIntent::Warm,
            )
            .await
            .expect("lazy cold fetch via caller storage");
        assert_eq!(reader.n_docs(), 1);
        assert_eq!(cache.stats().n_cold_fetches, 1);
    }

    #[tokio::test]
    async fn reader_lazy_unknown_size_promotes_after_release() {
        let (_dir, store) = test_store_with(|cfg| {
            cfg.cold_fetch_mode = ColdFetchMode::LazyForegroundWithBackgroundFill;
        });
        let uri = SuperfileUri::new_v4();
        put_superfile(&store, &uri, tiny_superfile_bytes()).await;

        // open_for_query(None) → unknown-size lazy cold fetch.
        let r = store.reader(&uri).await.expect("lazy cold");
        assert_eq!(r.n_docs(), 1);
        assert_eq!(store.stats().n_cold_fetches, 1);

        // Releasing the foreground reader permits the full-file background
        // fill to replace the lazy entry with an mmap-backed reader.
        drop(r);
        store
            .wait_until_mmap_promoted(&uri, PROMOTE_TIMEOUT)
            .await
            .expect("background promotion");
        let r2 = store.reader(&uri).await.expect("warm mmap");
        assert_eq!(store.stats().n_cold_fetches, 1);
        assert!(store.is_mmap_promoted(&uri));
        assert!(r2.parquet_bytes().is_some());
    }

    /// A held foreground reader must not defer the background fill forever.
    /// Once the promotion window closes the fill runs alongside the query,
    /// so the superfile stops serving reads from a heap-resident lazy reader
    /// for the life of the process.
    ///
    /// Polls promotion directly: `wait_until_mmap_promoted` registers a
    /// promotion waiter, which is itself an override of the deferral, so a
    /// test using it could not tell whether the window did the work.
    #[tokio::test]
    async fn lazy_fill_promotes_while_a_foreground_reader_is_still_held() {
        let (_dir, store) = test_store_with(|cfg| {
            cfg.cold_fetch_mode = ColdFetchMode::LazyForegroundWithBackgroundFill;
            cfg.promotion_defer_timeout = Duration::ZERO;
        });
        let uri = SuperfileUri::new_v4();
        put_superfile(&store, &uri, tiny_superfile_bytes()).await;

        // Never dropped for the length of the assertion: this stands in for a
        // superfile under continuous query load.
        let held = store.reader(&uri).await.expect("lazy cold");
        assert_eq!(held.n_docs(), 1);

        assert!(
            poll_until_mmap_promoted(&store, &uri, PROMOTE_TIMEOUT).await,
            "closed promotion window must let the fill run under load"
        );
        assert_eq!(
            store.stats().n_cold_fetches,
            1,
            "promotion re-reads the object once, not per query"
        );
        drop(held);
    }

    /// With the window left open the fill still yields: a held reader keeps
    /// the superfile lazy, and promotion happens once the reader releases.
    #[tokio::test]
    async fn unbounded_promotion_defer_keeps_yielding_to_a_held_reader() {
        let (_dir, store) = test_store_with(|cfg| {
            cfg.cold_fetch_mode = ColdFetchMode::LazyForegroundWithBackgroundFill;
            cfg.promotion_defer_timeout = Duration::MAX;
        });
        let uri = SuperfileUri::new_v4();
        put_superfile(&store, &uri, tiny_superfile_bytes()).await;

        let held = store.reader(&uri).await.expect("lazy cold");
        assert!(
            !poll_until_mmap_promoted(&store, &uri, DEFER_OBSERVATION).await,
            "an open window must keep deferring to the held reader"
        );

        drop(held);
        assert!(
            poll_until_mmap_promoted(&store, &uri, PROMOTE_TIMEOUT).await,
            "releasing the reader must let the deferred fill finish"
        );
    }

    /// A store with a lazy entry for a file, and that entry's reader as a query holds it.
    /// Installing the entry directly starts no background fill of the store's own, so a test sees
    /// only the fills it parks.
    fn store_with_held_file() -> (
        TempDir,
        Arc<DiskCacheStore>,
        SuperfileUri,
        Arc<SuperfileReader>,
    ) {
        let (dir, store) = test_store();
        let uri = SuperfileUri::new_v4();
        store.install_block_entry_for_test(uri, dummy_block_source(&store, uri));
        let query = Arc::clone(&store.cached.get(&uri).expect("cached").reader);
        (dir, store, uri, query)
    }

    /// Wait until `n` fills are parked on `store`.
    async fn until_parked(store: &DiskCacheStore, n: usize) {
        timeout(PROMOTE_TIMEOUT, async {
            while store.fill_waiters.parked() != n {
                sleep(FILL_POLL_INTERVAL).await;
            }
        })
        .await
        .expect("fills parked");
    }

    /// A fill parked behind a held reader is not polled again until the reader is free, however
    /// many fills wait: they cost the runtime no wake-ups of their own. Each one then goes after
    /// the reader is released, and the list empties.
    #[tokio::test]
    async fn waiting_fills_are_not_polled_while_the_reader_is_held() {
        let (_dir, store, uri, query) = store_with_held_file();
        let mut waits = Vec::new();
        for _ in 0..PARKED_FILLS {
            let polls = Arc::new(AtomicUsize::new(0));
            let counted = Arc::clone(&polls);
            let store = Arc::downgrade(&store);
            let mut wait = Box::pin(async move {
                FillWaiters::park(
                    &store,
                    &uri,
                    &Arc::default(),
                    PromotionDefer::Forever,
                    FillWait::Quiescence,
                )
                .await
            });
            let task = spawn(poll_fn(move |cx| {
                counted.fetch_add(1, Ordering::Relaxed);
                wait.as_mut().poll(cx)
            }));
            waits.push((polls, task));
        }
        until_parked(&store, PARKED_FILLS).await;

        sleep(HELD_FOR).await;
        for (polls, _) in &waits {
            assert_eq!(
                polls.load(Ordering::Relaxed),
                1,
                "a parked fill is polled once, then not again while the reader is held"
            );
        }

        drop(query);
        for (_, task) in waits {
            timeout(PROMOTE_TIMEOUT, task)
                .await
                .expect("a released reader wakes the fill")
                .expect("join");
        }
        assert_eq!(
            store.fill_waiters.parked(),
            0,
            "every woken fill left the list"
        );
    }

    /// A fill can park from a short-lived runtime, and that one starts the store's ticker. The
    /// ticker must not die with that runtime, or every fill parked after it would wait for good.
    #[tokio::test]
    async fn fills_parked_after_another_runtime_shuts_down_still_wake() {
        let (_dir, store, uri, query) = store_with_held_file();

        let first_store = Arc::downgrade(&store);
        thread::spawn(move || {
            let runtime = Builder::new_current_thread()
                .enable_all()
                .build()
                .expect("runtime");
            // The timer is built inside `block_on`: it needs the runtime's clock.
            let parked = runtime.block_on(async {
                timeout(
                    SHORT_RUNTIME_LIFE,
                    FillWaiters::park(
                        &first_store,
                        &uri,
                        &Arc::default(),
                        PromotionDefer::Forever,
                        FillWait::Quiescence,
                    ),
                )
                .await
            });
            assert!(
                parked.is_err(),
                "the reader is held, so the fill stays parked"
            );
        })
        .join()
        .expect("short-lived runtime");

        let weak_store = Arc::downgrade(&store);
        let wait = spawn(async move {
            FillWaiters::park(
                &weak_store,
                &uri,
                &Arc::default(),
                PromotionDefer::Forever,
                FillWait::Quiescence,
            )
            .await
        });
        until_parked(&store, 1).await;
        drop(query);
        timeout(PROMOTE_TIMEOUT, wait)
            .await
            .expect("the ticker outlives the runtime that started it")
            .expect("join");
    }

    /// Dropping the store wakes the fills parked on it, rather than leaving them parked forever.
    #[tokio::test]
    async fn dropping_the_store_wakes_its_parked_fills() {
        let (_dir, store, uri, _query) = store_with_held_file();
        let weak_store = Arc::downgrade(&store);
        let wait = spawn(async move {
            FillWaiters::park(
                &weak_store,
                &uri,
                &Arc::default(),
                PromotionDefer::Forever,
                FillWait::Release,
            )
            .await
        });
        until_parked(&store, 1).await;
        drop(store);
        timeout(PROMOTE_TIMEOUT, wait)
            .await
            .expect("a dropped store wakes the fill")
            .expect("join");
    }

    /// A parked fill goes once its defer window closes, even though the query still holds the
    /// reader: a file under steady load must not stay lazy for good.
    #[tokio::test]
    async fn a_closed_defer_window_wakes_a_parked_fill() {
        let (_dir, store, uri, _query) = store_with_held_file();
        let start = Instant::now();
        let defer = PromotionDefer::start(SHORT_WINDOW);
        let weak_store = Arc::downgrade(&store);
        timeout(
            PROMOTE_TIMEOUT,
            FillWaiters::park(
                &weak_store,
                &uri,
                &Arc::default(),
                defer,
                FillWait::Quiescence,
            ),
        )
        .await
        .expect("the closed window wakes the fill");
        assert!(
            start.elapsed() >= SHORT_WINDOW,
            "the fill waits out the window first"
        );
    }

    /// A fill cancelled while it waits (its file evicted) is woken, though a query still holds
    /// the file, rather than left parked.
    #[tokio::test]
    async fn a_cancelled_fill_is_woken() {
        let (_dir, store, uri, _query) = store_with_held_file();
        let weak_store = Arc::downgrade(&store);
        let fill: Arc<BackgroundFill> = Arc::default();
        let parked = Arc::clone(&fill);
        let wait = spawn(async move {
            FillWaiters::park(
                &weak_store,
                &uri,
                &parked,
                PromotionDefer::Forever,
                FillWait::Release,
            )
            .await
        });
        until_parked(&store, 1).await;
        fill.cancelled.store(true, Ordering::Release);
        timeout(PROMOTE_TIMEOUT, wait)
            .await
            .expect("the cancellation wakes the fill")
            .expect("join");
    }

    /// A fill already cancelled does not park at all: it returns at once, without waiting two
    /// ticks for the file to look free.
    #[test]
    fn a_cancelled_fill_does_not_park() {
        let (_dir, store, uri, _query) = store_with_held_file();
        assert!(
            FillWaiters::park(
                &Arc::downgrade(&store),
                &uri,
                &Arc::new(cancelled_fill()),
                PromotionDefer::Forever,
                FillWait::Quiescence,
            )
            .now_or_never()
            .is_some(),
            "a cancelled fill goes without parking"
        );
        assert_eq!(store.fill_waiters.parked(), 0);
    }

    /// A caller waiting for promotion lets a fill past its first wait at once, but not past the
    /// wait before a download: the download would pause for the held reader again straight away.
    #[tokio::test]
    async fn a_promotion_waiter_releases_only_the_first_wait() {
        let (_dir, store, uri, query) = store_with_held_file();
        store.n_promotion_waiters.fetch_add(1, Ordering::AcqRel);
        let weak_store = Arc::downgrade(&store);
        timeout(
            PROMOTE_TIMEOUT,
            FillWaiters::park(
                &weak_store,
                &uri,
                &Arc::default(),
                PromotionDefer::Forever,
                FillWait::Release,
            ),
        )
        .await
        .expect("a promotion waiter releases the first wait");

        let wait = spawn(async move {
            FillWaiters::park(
                &weak_store,
                &uri,
                &Arc::default(),
                PromotionDefer::Forever,
                FillWait::Quiescence,
            )
            .await
        });
        until_parked(&store, 1).await;
        sleep(HELD_FOR).await;
        assert!(
            !wait.is_finished(),
            "the wait before a download ignores promotion waiters"
        );
        store.n_promotion_waiters.fetch_sub(1, Ordering::AcqRel);
        drop(query);
        timeout(PROMOTE_TIMEOUT, wait)
            .await
            .expect("a released reader wakes the fill")
            .expect("join");
    }

    /// A download cancelled while it waits for a slot reserves nothing once it gets one.
    /// - The budget has no room for the download, and the only entry is the file's own.
    /// - So a download that reserved before checking its cancel would fail.
    ///
    /// This test pins the check after the slot.
    #[tokio::test]
    async fn a_fill_cancelled_while_queued_reserves_nothing() {
        let (_dir, store) = test_store_with(|cfg| {
            cfg.disk_budget_bytes = RESERVED_BYTES - 1;
            cfg.prefetch_concurrency = 1;
        });
        let uri = SuperfileUri::new_v4();
        store.install_block_entry_for_test(uri, dummy_block_source(&store, uri));
        let before = store.current_bytes.load(Ordering::Acquire);
        let permit = hold_fill_slot(&store).await;
        let fill: Arc<BackgroundFill> = Arc::default();
        store.fills.insert(uri, Arc::clone(&fill));
        let exit = FillExit::new(&store, uri, Arc::clone(&fill));
        let storage = Arc::clone(&store.storage);
        let task = spawn(async move {
            let result = lazy_background_fill(
                &exit,
                uri.storage_path(),
                RESERVED_BYTES,
                storage,
                None,
                // A closed window: the first wait lets it go at once, straight to the slot.
                PromotionDefer::start(Duration::ZERO),
            )
            .await;
            drop(exit);
            result
        });
        // One yield runs the fill up to the slot it waits for.
        sleep(FILL_POLL_INTERVAL).await;
        // Cancel with the entry left in place.
        store.remove_entry_cancelling_fill(&uri, |_| false);
        drop(permit);
        timeout(PROMOTE_TIMEOUT, task)
            .await
            .expect("the fill ends")
            .expect("join")
            .expect("a cancelled fill reserves nothing, so it cannot fail to");
        assert_eq!(
            store.current_bytes.load(Ordering::Acquire),
            before,
            "nothing stays charged"
        );
        assert!(store.is_cached(&uri), "and evicted nothing");
    }

    /// Eviction passes over a held entry without cancelling its download, and takes it, download
    /// and all, once the query lets go. A download whose entry is gone is cancelled.
    #[tokio::test]
    async fn a_held_entry_keeps_its_download_until_the_query_lets_go() {
        let (_dir, store, uri, query) = store_with_held_file();
        let fill: Arc<BackgroundFill> = Arc::default();
        store.fills.insert(uri, Arc::clone(&fill));

        assert!(store.remove_unheld_entry_cancelling_fill(&uri).is_none());
        assert!(store.is_cached(&uri));
        assert!(
            !fill.cancelled.load(Ordering::Acquire),
            "its download goes on"
        );
        assert!(store.fills.contains_key(&uri));

        drop(query);
        assert!(store.remove_unheld_entry_cancelling_fill(&uri).is_some());
        assert!(!store.is_cached(&uri));
        assert!(fill.cancelled.load(Ordering::Acquire));
        assert!(!store.fills.contains_key(&uri));

        let orphan: Arc<BackgroundFill> = Arc::default();
        store.fills.insert(uri, Arc::clone(&orphan));
        assert!(store.remove_unheld_entry_cancelling_fill(&uri).is_none());
        assert!(
            orphan.cancelled.load(Ordering::Acquire),
            "no entry, no reason to download"
        );
        assert!(
            !store.fills.contains_key(&uri),
            "so the next read can start one"
        );
    }

    /// A fill waiting to download holds only a weak reference to its store, so dropping the store
    /// ends the fill instead of the fill keeping the whole store alive while a query holds the
    /// reader.
    #[tokio::test]
    async fn a_waiting_fill_does_not_keep_a_dropped_store_alive() {
        let (_dir, store, uri, _query) = store_with_held_file();
        // Let the fill past its first wait, so it parks in the wait before a download.
        store.n_promotion_waiters.fetch_add(1, Ordering::AcqRel);
        let exit = FillExit::new(&store, uri, Arc::default());
        let storage = Arc::clone(&store.storage);
        let fill = spawn(async move {
            lazy_background_fill(
                &exit,
                uri.storage_path(),
                RESERVED_BYTES,
                storage,
                None,
                PromotionDefer::Forever,
            )
            .await
        });
        until_parked(&store, 1).await;
        drop(store);
        timeout(PROMOTE_TIMEOUT, fill)
            .await
            .expect("the fill ends once its store is dropped")
            .expect("join")
            .expect("fill");
    }

    #[test]
    fn uncovered_ranges_are_the_open_ranges_the_blob_does_not_hold_whole() {
        let blob = vec![(100u64, vec![0u8; 50]), (1_000, vec![0u8; 10])];
        let wanted = [
            (100u64, 50u64),
            (110, 20),
            (90, 20),
            (140, 20),
            (1_000, 10),
            (2_000, 5),
            (3_000, 0),
        ];
        assert_eq!(
            uncovered_ranges(&blob, &wanted),
            vec![(90, 20), (140, 20), (2_000, 5)],
            "whole-inside ranges are covered; straddling, outside and only empty ranges are not"
        );
        assert!(uncovered_ranges(&[], &[]).is_empty());
        assert_eq!(uncovered_ranges(&[], &[(0, 1)]), vec![(0, 1)]);
    }

    #[tokio::test]
    async fn reader_lazy_with_hints_known_size_promotes_after_release() {
        let (_dir, store) = test_store_with(|cfg| {
            cfg.cold_fetch_mode = ColdFetchMode::LazyForegroundWithBackgroundFill;
        });
        let uri = SuperfileUri::new_v4();
        let bytes = tiny_superfile_bytes();
        let total = bytes.len() as u64;
        put_superfile(&store, &uri, bytes).await;

        // Known size, no open_blob → fetches the open batch over the
        // wire (parquet tail + vec + fts ranges) using the fallback
        // header lengths derived from `vec`/`fts` hints.
        let offsets = SubsectionOffsets {
            total_size: total,
            vec: None,
            fts: None,
            vec_open_ranges: Vec::new(),
            fts_open_ranges: Vec::new(),
            open_blob: Vec::new(),
        };
        let r = store
            .open_for_query(
                &uri,
                &uri.storage_path(),
                Some(&offsets),
                None,
                ReadIntent::Warm,
            )
            .await
            .expect("lazy hinted cold");
        assert_eq!(r.n_docs(), 1);
        assert_eq!(store.stats().n_cold_fetches, 1);
        drop(r);
        store
            .wait_until_mmap_promoted(&uri, PROMOTE_TIMEOUT)
            .await
            .expect("background promotion");
        let r2 = store
            .open_for_query(
                &uri,
                &uri.storage_path(),
                Some(&offsets),
                None,
                ReadIntent::Warm,
            )
            .await
            .expect("warm hinted mmap");
        assert_eq!(store.stats().n_cold_fetches, 1);
        assert!(store.is_mmap_promoted(&uri));
        assert!(r2.parquet_bytes().is_some());
    }

    /// A Warm open of a file the budget cannot hold whole stays a cache entry: lazy, charging
    /// only the blocks it reads, and served to the next open without a second cold fetch. Both
    /// open paths: the size known before the open from the manifest's offsets, and not.
    #[tokio::test]
    async fn a_warm_open_past_the_budget_keeps_a_lazy_entry_for_the_next_open() {
        let bytes = tiny_superfile_bytes();
        let hinted = SubsectionOffsets {
            total_size: bytes.len() as u64,
            vec: None,
            fts: None,
            vec_open_ranges: Vec::new(),
            fts_open_ranges: Vec::new(),
            open_blob: Vec::new(),
        };
        for (path, offsets) in [("unknown size", None), ("known size", Some(&hinted))] {
            let (_dir, store) = test_store_with(|cfg| {
                cfg.cold_fetch_mode = ColdFetchMode::LazyForegroundWithBackgroundFill;
                cfg.disk_budget_bytes = TEST_TINY_BUDGET_BYTES;
            });
            let uri = SuperfileUri::new_v4();
            put_superfile(&store, &uri, bytes.clone()).await;

            let (first, tier) = store
                .open_for_query_tiered(&uri, &uri.storage_path(), offsets, None, ReadIntent::Warm)
                .await
                .expect("served past the budget");
            assert_eq!(first.n_docs(), 1, "{path}");
            assert_eq!(
                tier,
                OpenTier::Source,
                "{path}: opened against the object store"
            );
            assert!(store.is_cached(&uri), "{path}: kept as a lazy entry");
            assert!(
                !store.is_mmap_promoted(&uri),
                "{path}: nothing downloaded whole"
            );

            let (second, tier) = store
                .open_for_query_tiered(&uri, &uri.storage_path(), offsets, None, ReadIntent::Warm)
                .await
                .expect("served again");
            assert_eq!(
                tier,
                OpenTier::Lazy,
                "{path}: the next open rides the entry"
            );
            assert!(Arc::ptr_eq(&first, &second), "{path}: the same reader");
            assert_eq!(
                store.stats().n_cold_fetches,
                1,
                "{path}: one open for both reads"
            );
            assert!(
                store.stats().current_bytes <= TEST_TINY_BUDGET_BYTES,
                "{path}: the budget still holds"
            );
            store.assert_budget_consistent();
        }
    }

    /// The unknown-size Warm open the budget refuses, step by step: the first open learns the
    /// size on a block source that rides on a whole-file reserve and so charges nothing, the
    /// reserve fails, that source is dropped, and the file is opened once more as a Stream open
    /// whose block source charges what it fills. The entry is that second source's - charged by
    /// its blocks, nothing on disk outside the charge - so a block a later read fills is charged
    /// as it lands, and the next open rides the entry. The budget holds blocks, never the whole
    /// file.
    #[tokio::test]
    async fn an_unknown_size_warm_open_past_the_budget_charges_its_own_blocks() {
        let bytes = multi_block_superfile_bytes();
        let size = bytes.len() as u64;
        assert!(
            size > 2 * CACHE_BLOCK_BYTES,
            "the fixture spans several blocks"
        );
        let (_dir, store) = test_store_with(|cfg| {
            cfg.cold_fetch_mode = ColdFetchMode::LazyForegroundWithBackgroundFill;
            cfg.disk_budget_bytes = size - 1;
        });
        let uri = SuperfileUri::new_v4();
        put_superfile(&store, &uri, bytes.clone()).await;

        let (first, tier) = store
            .open_for_query_tiered(&uri, &uri.storage_path(), None, None, ReadIntent::Warm)
            .await
            .expect("served past the budget");
        assert_eq!(tier, OpenTier::Source, "opened against the object store");
        store.block_jobs_settled().await;

        let entry = store
            .cached
            .get(&uri)
            .map(|e| Arc::clone(e.value()))
            .expect("an entry");
        assert_eq!(
            entry.accounting,
            EntryAccounting::SourceOwned,
            "the entry is charged by its blocks, not by a whole-file reserve"
        );
        let source = entry
            .block_source()
            .cloned()
            .expect("a lazy entry and its block source");
        assert!(
            source.owns_accounting(),
            "the entry's source is the second open's, which charges its own blocks"
        );
        // The entry is not in the cache while the opens run, so both block sources read
        // straight from storage and write nothing: no block file, nothing to charge.
        let opened = source.filled_bytes_handle().load(Ordering::Acquire);
        assert_eq!(opened, 0, "the opens leave nothing filled");
        assert_eq!(
            store.stats().current_bytes,
            0,
            "and nothing charged before the first read"
        );

        // A block no open read: the entry's source fetches it and charges it.
        let (start, len) = (CACHE_BLOCK_BYTES, REFUSAL_READ_BYTES);
        let want = bytes.slice(start as usize..(start + len) as usize);
        assert!(
            source.range(start, len).await.expect("read") == want,
            "the read returns the file's bytes"
        );
        store.block_jobs_settled().await;
        let filled = source.filled_bytes_handle().load(Ordering::Acquire);
        assert!(filled > opened, "the read filled a block");
        assert_eq!(
            store.stats().current_bytes,
            filled,
            "the block the read filled is charged, by the entry's source"
        );
        let mut idx_path = store.blocks_path(&uri).into_os_string();
        idx_path.push(".idx");
        if let Ok(idx) = fs::read(PathBuf::from(idx_path)) {
            let ino = fs::metadata(store.blocks_path(&uri))
                .expect("block file")
                .ino();
            let (_, on_disk) = indexed_filled_bytes(size, &idx, ino).expect("a valid block index");
            assert!(
                on_disk <= filled,
                "no block on disk outside the charge ({on_disk} > {filled})"
            );
        }
        store.assert_budget_consistent();

        let (second, tier) = store
            .open_for_query_tiered(&uri, &uri.storage_path(), None, None, ReadIntent::Warm)
            .await
            .expect("served again");
        assert_eq!(tier, OpenTier::Lazy, "the next open rides the entry");
        assert!(Arc::ptr_eq(&first, &second), "the same reader");
        assert_eq!(store.stats().n_cold_fetches, 1, "one cold fetch for both");
    }

    #[tokio::test]
    async fn vector_open_skips_fill_fts_open_starts_it() {
        let (_dir, store) = test_store_with(|cfg| {
            cfg.cold_fetch_mode = ColdFetchMode::LazyForegroundWithBackgroundFill;
        });
        let uri = SuperfileUri::new_v4();
        put_superfile(&store, &uri, tiny_superfile_bytes()).await;

        // Vector modality: block-cache only — no background fill.
        let vector_reader = store
            .open_for_query(&uri, &uri.storage_path(), None, None, ReadIntent::Stream)
            .await
            .expect("vector lazy open");
        drop(vector_reader);
        sleep(FOREGROUND_GUARD_HOLD).await;
        assert!(
            !store.is_mmap_promoted(&uri),
            "vector open must not spawn background fill"
        );

        // FTS/SQL modality on the same URI starts fill after the fact.
        let fts_reader = store
            .open_for_query(&uri, &uri.storage_path(), None, None, ReadIntent::Warm)
            .await
            .expect("fts lazy open");
        drop(fts_reader);
        store
            .wait_until_mmap_promoted(&uri, PROMOTE_TIMEOUT)
            .await
            .expect("FTS open must start background fill");
        assert!(store.is_mmap_promoted(&uri));
    }

    /// A vector-opened entry that later gets an FTS open promotes to a Mapped entry that KEEPS its
    /// block source as the vector hole: parquet and FTS serve from the mmap, the vector blob stays
    /// on the block cache. Pins the `Residency::Mapped { vector_source: Some }` path and its
    /// `block_source()` accessor arm, which the scalar fixtures never reach.
    #[tokio::test]
    async fn vector_open_promotes_to_mapped_keeping_the_hole() {
        let (_dir, store) = test_store_with(|cfg| {
            cfg.cold_fetch_mode = ColdFetchMode::LazyForegroundWithBackgroundFill;
        });
        let uri = SuperfileUri::new_v4();
        put_superfile(&store, &uri, tiny_vector_superfile_bytes()).await;

        // Vector modality: lazy, block-cache only, no fill.
        let vector_reader = store
            .open_for_query(&uri, &uri.storage_path(), None, None, ReadIntent::Stream)
            .await
            .expect("vector open");
        drop(vector_reader);

        // FTS modality starts the fill, which promotes while leaving the vector blob sparse.
        let fts_reader = store
            .open_for_query(&uri, &uri.storage_path(), None, None, ReadIntent::Warm)
            .await
            .expect("fts open");
        drop(fts_reader);
        store
            .wait_until_mmap_promoted(&uri, PROMOTE_TIMEOUT)
            .await
            .expect("promote");

        let entry = store.cached.get(&uri).expect("entry cached");
        assert!(entry.is_mapped(), "promoted to a Mapped entry");
        assert!(
            entry.block_source().is_some(),
            "the vector blob stays on the block cache as the retained hole",
        );
    }

    /// A promotion that left the vector blob on the block cache must survive a restart. The next
    /// process reuses the local copy and its `.blocks`, with no GET; before, it took the copy for a
    /// complete file, failed to open it (the hole reads as zeros where the vector header should
    /// be), deleted both and fetched the superfile again.
    #[tokio::test]
    async fn vector_hole_promotion_is_reused_after_a_restart() {
        for intent in [ReadIntent::Stream, ReadIntent::Warm] {
            let dir = TempDir::new().expect("tempdir");
            let local: Arc<dyn StorageProvider> =
                Arc::new(LocalFsStorageProvider::new(dir.path()).expect("localfs"));
            let recording = RecordingStorage::over(local);
            let store = DiskCacheStore::new_unpinned(
                Arc::clone(&recording) as Arc<dyn StorageProvider>,
                DiskCacheConfig {
                    cache_root: dir.path().join("cache"),
                    cold_fetch_mode: ColdFetchMode::LazyForegroundWithBackgroundFill,
                    mmap_cold_threshold_secs: 0,
                    ..Default::default()
                },
            )
            .expect("store");
            let uri = SuperfileUri::new_v4();
            put_superfile(&store, &uri, tiny_vector_superfile_bytes()).await;

            // An FTS or SQL read warms the file; the fill leaves the vector blob out of it.
            drop(
                store
                    .open_for_query(&uri, &uri.storage_path(), None, None, ReadIntent::Warm)
                    .await
                    .expect("warm open"),
            );
            store
                .wait_until_mmap_promoted(&uri, PROMOTE_TIMEOUT)
                .await
                .expect("promote");
            store.block_jobs_settled().await;
            assert!(
                store.hole_path(&uri).exists() && !store.cache_path(&uri).exists(),
                "a copy missing its vector blob is kept under its own name"
            );

            // Restart: a fresh store over the same directory, and the old one gone.
            let restarted = reopen_store(&store, |cfg| {
                cfg.cold_fetch_mode = ColdFetchMode::LazyForegroundWithBackgroundFill;
            });
            drop(store);

            let before = restarted.stats();
            let gets_before = recording.n_ranges();
            restarted
                .open_for_query(&uri, &uri.storage_path(), None, None, intent)
                .await
                .expect("read after the restart");
            let after = restarted.stats();
            assert_eq!(
                after.n_cold_fetches - before.n_cold_fetches,
                0,
                "{intent:?}: the restart must not fetch the superfile again"
            );
            assert_eq!(
                after.n_disk_reuses - before.n_disk_reuses,
                1,
                "{intent:?}: the restart must reuse the local copy"
            );
            assert_eq!(
                recording.n_ranges(),
                gets_before,
                "{intent:?}: the vector header comes from .blocks, not object storage"
            );
            assert!(
                restarted.hole_path(&uri).exists() && restarted.blocks_path(&uri).exists(),
                "{intent:?}: the copy and its .blocks are still on disk"
            );
            restarted.assert_budget_consistent();
        }
    }

    /// A holed copy whose `.blocks` is gone (evicted under budget pressure, or dropped by the scan
    /// for a broken index) is still reused after a restart: the vector header is fetched by range,
    /// not the whole superfile again.
    #[tokio::test]
    async fn holed_copy_without_its_blocks_is_still_reused_after_a_restart() {
        let (_dir, store) = test_store_with(|cfg| {
            cfg.cold_fetch_mode = ColdFetchMode::LazyForegroundWithBackgroundFill;
        });
        let uri = SuperfileUri::new_v4();
        put_superfile(&store, &uri, tiny_vector_superfile_bytes()).await;
        drop(
            store
                .open_for_query(&uri, &uri.storage_path(), None, None, ReadIntent::Warm)
                .await
                .expect("warm open"),
        );
        store
            .wait_until_mmap_promoted(&uri, PROMOTE_TIMEOUT)
            .await
            .expect("promote");

        let restarted = reopen_store(&store, |cfg| {
            cfg.cold_fetch_mode = ColdFetchMode::LazyForegroundWithBackgroundFill;
        });
        drop(store);
        restarted.drop_block_file(&uri);

        let before = restarted.stats();
        restarted
            .open_for_query(&uri, &uri.storage_path(), None, None, ReadIntent::Stream)
            .await
            .expect("read after the restart");
        let after = restarted.stats();
        assert_eq!(after.n_cold_fetches, before.n_cold_fetches, "no refetch");
        assert_eq!(after.n_disk_reuses - before.n_disk_reuses, 1, "copy reused");
        assert!(restarted.hole_path(&uri).exists(), "copy still on disk");
        restarted.assert_budget_consistent();
    }

    /// Assert `store` charges what `uri`'s released holed copy and its blocks hold on disk: the
    /// copy's length less `hole`, and the blocks its block file's record counts.
    fn assert_charged_as_on_disk(store: &DiskCacheStore, uri: &SuperfileUri, hole: u64) {
        let length = std::fs::metadata(store.hole_path(uri))
            .expect("the copy")
            .len();
        let blocks = store.block_files.get(uri).map_or(0, |file| file.size_bytes);
        assert_eq!(
            store.stats().current_bytes,
            length - hole + blocks,
            "charged what is on disk"
        );
    }

    /// Short of memory, the metadata budget lets a holed copy's reader go like any other file's,
    /// and the next read reopens the copy from disk.
    #[tokio::test]
    async fn a_holed_copy_leaves_under_memory_pressure_and_is_reopened_from_disk() {
        // A promoted copy with a hole, its reader counted against a budget of 0, the process short
        // of memory.
        //  - the pass lets its reader go, and its count with it;
        //  - its copy stays on disk, and the disk budget matches what is there;
        //  - the next read reopens the copy, with no read of the whole file.
        // This test pins that a copy of a file with a vector index counts against the budget and
        // leaves under pressure. Uncounted, every copy a run of scans mapped kept its footer.
        let (_dir, store, storage) = recording_store_with(None, |cfg| {
            cfg.cold_fetch_mode = ColdFetchMode::LazyForegroundWithBackgroundFill;
        });
        let budget = HeapBudget::with_budget(Some(0));
        budget.set_short_of_memory(true);
        store.use_heap_budget(budget);
        let uri = SuperfileUri::new_v4();
        put_superfile(&store, &uri, tiny_vector_superfile_bytes()).await;
        drop(
            store
                .open_for_query(&uri, &uri.storage_path(), None, None, ReadIntent::Warm)
                .await
                .expect("warm open"),
        );
        store
            .wait_until_mmap_promoted(&uri, PROMOTE_TIMEOUT)
            .await
            .expect("promote");
        assert!(store.hole_path(&uri).exists(), "promoted with a hole");
        let reader = store
            .cached
            .get(&uri)
            .map(|entry| Arc::clone(&entry.reader))
            .expect("cached");
        let (_, hole) = vector_blob_range(&reader).expect("a vector blob");
        store.charge_heap(&uri, &reader, COUNTED_METADATA_BYTES);
        drop(reader);
        assert_eq!(budget.charged(), COUNTED_METADATA_BYTES, "counted");
        // Let go only at rest: once the open's vector block writes land.
        store.block_jobs_settled().await;

        budget.release_over_budget();
        assert!(!store.is_cached(&uri), "its reader went");
        assert_eq!(budget.charged(), 0, "and its count with it");
        assert!(store.hole_path(&uri).exists(), "its copy stayed");
        assert_charged_as_on_disk(&store, &uri, hole);
        store.assert_budget_consistent();

        let before = store.stats();
        let (ranges, gets) = (storage.n_ranges(), storage.gets().len());
        store
            .open_for_query(&uri, &uri.storage_path(), None, None, ReadIntent::Stream)
            .await
            .expect("reopen");
        let after = store.stats();
        assert_eq!(after.n_cold_fetches, before.n_cold_fetches, "no refetch");
        assert_eq!(after.n_disk_reuses - before.n_disk_reuses, 1, "copy reused");
        assert_eq!(
            (storage.n_ranges(), storage.gets().len()),
            (ranges, gets),
            "no read of storage"
        );
        store.assert_budget_consistent();
    }

    /// A holed copy stays while its vector blocks are written: let go before, its block file would
    /// not list them, and the next read would fetch them again. Let go after, it and its blocks
    /// are charged what they hold on disk, and eviction takes both.
    #[tokio::test]
    async fn a_holed_copy_stays_while_its_vector_blocks_are_written() {
        // A promoted copy with a hole, counted against a budget of 0, the process short of memory.
        // Promoted from a Warm open, its vector source rides on the copy's charge; reopened from
        // disk, it charges its own blocks.
        //  - promoted and let go, it is charged what is on disk;
        //  - reopened with its block file gone, a vector read fetches a block, and while that
        //    block's write is stalled the pass keeps the copy;
        //  - once the write lands, the pass lets it go, charged what is on disk the other way too;
        //  - eviction takes the copy and its blocks, and their charge.
        let (_dir, store) = test_store_with(|cfg| {
            cfg.cold_fetch_mode = ColdFetchMode::LazyForegroundWithBackgroundFill;
        });
        let budget = HeapBudget::with_budget(Some(0));
        budget.set_short_of_memory(true);
        store.use_heap_budget(budget);
        let uri = SuperfileUri::new_v4();
        put_superfile(&store, &uri, tiny_vector_superfile_bytes()).await;
        drop(
            store
                .open_for_query(&uri, &uri.storage_path(), None, None, ReadIntent::Warm)
                .await
                .expect("warm open"),
        );
        store
            .wait_until_mmap_promoted(&uri, PROMOTE_TIMEOUT)
            .await
            .expect("promote");
        let cached = |store: &DiskCacheStore| {
            store
                .cached
                .get(&uri)
                .map(|entry| {
                    let source = entry.block_source().cloned().expect("its vector source");
                    (Arc::clone(&entry.reader), source)
                })
                .expect("cached")
        };
        let (reader, source) = cached(&store);
        assert!(
            !source.owns_accounting(),
            "promoted: blocks ride on the copy"
        );
        let (hole_start, hole) = vector_blob_range(&reader).expect("a vector blob");
        store.charge_heap(&uri, &reader, COUNTED_METADATA_BYTES);
        drop(reader);
        store.block_jobs_settled().await;
        drop(source);
        budget.release_over_budget();
        assert!(!store.is_cached(&uri), "it goes");
        assert!(
            store.blocks_path(&uri).exists(),
            "its blocks stay beside it"
        );
        assert_charged_as_on_disk(&store, &uri, hole);
        store.assert_budget_consistent();

        // With its block file gone, the reopened copy has no vector block on disk.
        store.drop_block_file(&uri);
        store.assert_budget_consistent();
        drop(
            store
                .open_for_query(&uri, &uri.storage_path(), None, None, ReadIntent::Stream)
                .await
                .expect("reopen"),
        );
        let (reader, source) = cached(&store);
        assert!(
            source.owns_accounting(),
            "reopened: blocks charge themselves"
        );
        store.charge_heap(&uri, &reader, COUNTED_METADATA_BYTES);
        drop(reader);
        let stall = source.stall_writes();
        source.range(hole_start, 1).await.expect("vector read");
        assert!(source.has_unfinished_writes(), "the read's write is held");
        budget.release_over_budget();
        assert!(store.is_cached(&uri), "the copy waits for its write");

        drop(stall);
        store.block_jobs_settled().await;
        drop(source);
        budget.release_over_budget();
        assert!(!store.is_cached(&uri), "then it goes");
        assert_charged_as_on_disk(&store, &uri, hole);
        store.assert_budget_consistent();

        store.evict_at_least(1).await.expect("evict");
        assert!(
            !store.hole_path(&uri).exists() && !store.blocks_path(&uri).exists(),
            "eviction takes the copy and its blocks"
        );
        assert_eq!(store.stats().current_bytes, 0, "and their charge");
        store.assert_budget_consistent();
    }

    /// Evicting a promoted copy with a hole deletes it under its own name, together with the
    /// `.blocks` that held its vector ranges.
    #[tokio::test]
    async fn evicting_a_holed_copy_deletes_it_and_its_blocks() {
        let (_dir, store) = test_store_with(|cfg| {
            cfg.cold_fetch_mode = ColdFetchMode::LazyForegroundWithBackgroundFill;
        });
        let uri = SuperfileUri::new_v4();
        put_superfile(&store, &uri, tiny_vector_superfile_bytes()).await;
        drop(
            store
                .open_for_query(&uri, &uri.storage_path(), None, None, ReadIntent::Warm)
                .await
                .expect("warm open"),
        );
        store
            .wait_until_mmap_promoted(&uri, PROMOTE_TIMEOUT)
            .await
            .expect("promote");
        assert!(store.hole_path(&uri).exists(), "promoted with a hole");

        store.evict_at_least(1).await.expect("evict");

        assert!(!store.hole_path(&uri).exists(), "the holed copy is deleted");
        assert!(!store.blocks_path(&uri).exists(), "and so is its .blocks");
        store.assert_budget_consistent();
    }

    /// A query holds its lazy reader while the background fill promotes the file. The reader's
    /// block source is no longer the entry's, so it cannot fill; a block it never read must come
    /// from the promoted local copy, not from object storage.
    #[tokio::test]
    async fn a_replaced_block_source_reads_the_promoted_copy() {
        let dir = TempDir::new().expect("tempdir");
        let local: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("localfs"));
        let recording = RecordingStorage::over(local);
        let store = DiskCacheStore::new_unpinned(
            Arc::clone(&recording) as Arc<dyn StorageProvider>,
            DiskCacheConfig {
                cache_root: dir.path().join("cache"),
                cold_fetch_mode: ColdFetchMode::LazyForegroundWithBackgroundFill,
                mmap_cold_threshold_secs: 0,
                // The fill goes ahead while the query still holds its reader.
                promotion_defer_timeout: Duration::ZERO,
                ..Default::default()
            },
        )
        .expect("store");
        let uri = SuperfileUri::new_v4();
        let bytes = multi_block_superfile_bytes();
        assert!(
            bytes.len() as u64 > 2 * CACHE_BLOCK_BYTES,
            "the fixture spans several blocks"
        );
        put_superfile(&store, &uri, bytes.clone()).await;

        let held = store
            .open_for_query(&uri, &uri.storage_path(), None, None, ReadIntent::Warm)
            .await
            .expect("warm open");
        let stale = store
            .cached
            .get(&uri)
            .and_then(|entry| entry.block_source().cloned())
            .expect("a lazy entry and its block source");
        store
            .wait_until_mmap_promoted(&uri, PROMOTE_TIMEOUT)
            .await
            .expect("promote");

        // A block in the middle of the file: no open read touched it.
        let (start, len) = (CACHE_BLOCK_BYTES, 4096);
        let want = bytes.slice(start as usize..(start + len) as usize);
        let gets = recording.n_ranges();
        assert!(
            stale.range(start, len).await.expect("read") == want,
            "the read returns the file's bytes"
        );
        assert_eq!(recording.n_ranges(), gets, "the read made no GET");
        drop(held);
    }

    /// Every read a replaced source cannot serve from its blocks comes from the whole-file copy:
    /// an exact passthrough range (how FTS subsection reads go) as much as a block it never filled.
    #[tokio::test]
    async fn every_bypassed_read_of_a_replaced_source_reads_the_whole_file_copy() {
        let dir = TempDir::new().expect("tempdir");
        let local: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("localfs"));
        let recording = RecordingStorage::over(local);
        let storage = Arc::clone(&recording) as Arc<dyn StorageProvider>;
        let store = DiskCacheStore::new_unpinned(
            Arc::clone(&storage),
            DiskCacheConfig {
                cache_root: dir.path().join("cache"),
                ..Default::default()
            },
        )
        .expect("store");
        let uri = SuperfileUri::new_v4();
        let bytes = multi_block_superfile_bytes();
        put_superfile(&store, &uri, bytes.clone()).await;

        let passthrough = (CACHE_BLOCK_BYTES / 2, 4096);
        let inner: Arc<dyn LazyByteSource> = Arc::new(StorageRangeSource::with_known_size(
            storage,
            uri.storage_path(),
            bytes.len() as u64,
        ));
        let source = BlockCachedSource::new_with_accounting(
            inner,
            Arc::downgrade(&store),
            uri,
            store.blocks_path(&uri),
            true,
            SourceLayout {
                fts_hole: Some(passthrough),
                ..SourceLayout::default()
            },
        );
        // The whole file lands in the cache; this source is not the entry's.
        store
            .insert_warm(&uri, bytes.clone())
            .await
            .expect("whole-file copy");

        let gets = recording.n_ranges();
        for (start, len) in [passthrough, (CACHE_BLOCK_BYTES, 4096)] {
            let want = bytes.slice(start as usize..(start + len) as usize);
            assert!(
                source.range(start, len).await.expect("read") == want,
                "range {start}+{len} returns the file's bytes"
            );
            assert!(
                source.range_exact(start, len).await.expect("exact read") == want,
                "an exact range {start}+{len} returns the file's bytes"
            );
        }
        assert_eq!(recording.n_ranges(), gets, "no read went to object storage");
    }

    /// A copy with a vector hole is not used by a replaced source: its hole is zeros on disk. A
    /// read of the hole through the replaced source goes to object storage and returns the real
    /// vector bytes, never the zeros.
    #[tokio::test]
    async fn a_replaced_source_never_reads_a_holed_copys_zeros() {
        let (_dir, store) = test_store_with(|cfg| {
            cfg.cold_fetch_mode = ColdFetchMode::LazyForegroundWithBackgroundFill;
        });
        let uri = SuperfileUri::new_v4();
        let bytes = tiny_vector_superfile_bytes();
        put_superfile(&store, &uri, bytes.clone()).await;
        let inner: Arc<dyn LazyByteSource> = Arc::new(StorageRangeSource::with_known_size(
            Arc::clone(&store.storage),
            uri.storage_path(),
            bytes.len() as u64,
        ));
        // Its own block file, so its blocks start empty and every read takes the replaced path;
        // sharing the entry's would adopt the blocks the open already filled.
        let replaced = BlockCachedSource::new_with_accounting(
            inner,
            Arc::downgrade(&store),
            uri,
            store.config.cache_root.join("replaced.blocks"),
            true,
            SourceLayout::ALL_ALIGNED,
        );
        drop(
            store
                .open_for_query(&uri, &uri.storage_path(), None, None, ReadIntent::Warm)
                .await
                .expect("warm open"),
        );
        store
            .wait_until_mmap_promoted(&uri, PROMOTE_TIMEOUT)
            .await
            .expect("promote");
        assert!(
            store
                .cached
                .get(&uri)
                .is_some_and(|entry| entry.block_source().is_some()),
            "promoted with the vector blob left out of the file"
        );

        let (start, len) = {
            let reader = SuperfileReader::open(bytes.clone()).expect("open original");
            vector_blob_range(&reader).expect("vector range")
        };
        let want = bytes.slice(start as usize..(start + len) as usize);
        assert!(
            replaced.range(start, len).await.expect("read the hole") == want,
            "the hole reads as the real vector bytes"
        );
    }

    /// A holed copy's own block source that cannot fill (budget full, the file pinned so nothing
    /// can be evicted) still finishes a read of the hole, from object storage. It must not ask the
    /// cache for the whole file: the holed copy's hole fallback is this same source.
    #[tokio::test]
    async fn a_holed_copys_own_source_that_cannot_fill_still_finishes_a_read() {
        let (_dir, store) = test_store();
        let uri = SuperfileUri::new_v4();
        let bytes = tiny_vector_superfile_bytes();
        put_superfile(&store, &uri, bytes.clone()).await;
        let (hole_start, hole_len) = {
            let reader = SuperfileReader::open(bytes.clone()).expect("open original");
            vector_blob_range(&reader).expect("vector range")
        };

        // Nothing can be charged and nothing evicted, so the source can never fill a block.
        store.budget_bytes.store(0, Ordering::Release);
        store.set_pinned_fn(Arc::new(move || HashSet::from([uri])));

        // The holed copy as a fill leaves it: the vector range zeroed on disk, served by `source`.
        let mut holed = bytes.to_vec();
        holed[hole_start as usize..(hole_start + hole_len) as usize].fill(0);
        fs::create_dir_all(&store.config.cache_root).expect("cache root");
        fs::write(store.hole_path(&uri), &holed).expect("holed copy");
        let (mmap, local) = mmap_readonly_with_handle(&store.hole_path(&uri)).expect("mmap");
        let inner: Arc<dyn LazyByteSource> = Arc::new(StorageRangeSource::with_known_size(
            Arc::clone(&store.storage),
            uri.storage_path(),
            bytes.len() as u64,
        ));
        let source = BlockCachedSource::new_with_accounting(
            inner,
            Arc::downgrade(&store),
            uri,
            store.blocks_path(&uri),
            true,
            SourceLayout::ALL_ALIGNED,
        );
        let entry = store
            .holed_mmap_entry(
                mmap,
                local,
                (hole_start, hole_len),
                Arc::clone(&source),
                bytes.len() as u64,
                Vectors::Open,
            )
            .await
            .expect("holed entry");
        store.admit_entry(uri, entry);

        let read = timeout(READ_DEADLINE, source.range(hole_start, hole_len))
            .await
            .expect("the read finishes")
            .expect("read the hole");
        let want = bytes.slice(hole_start as usize..(hole_start + hole_len) as usize);
        assert!(read == want, "the hole reads as the real vector bytes");
    }

    #[tokio::test]
    async fn background_fill_waits_for_same_uri_reader() {
        let (_dir, store) = test_store_with(|cfg| {
            cfg.cold_fetch_mode = ColdFetchMode::LazyForegroundWithBackgroundFill;
        });
        let uri = SuperfileUri::new_v4();
        put_superfile(&store, &uri, tiny_superfile_bytes()).await;

        let reader = store.reader(&uri).await.expect("lazy cold");
        let _foreground = ForegroundQueryGuard::enter();
        sleep(FOREGROUND_GUARD_HOLD).await;
        assert!(
            !store.is_mmap_promoted(&uri),
            "background promotion must yield while this URI's lazy reader is held"
        );

        drop(reader);
        store
            .wait_until_mmap_promoted(&uri, PROMOTE_TIMEOUT)
            .await
            .expect("promotion resumes after the URI reader is released");
    }

    #[tokio::test]
    async fn reader_for_one_uri_does_not_pause_another_uri_fill() {
        let (_dir, store) = test_store_with(|cfg| {
            cfg.cold_fetch_mode = ColdFetchMode::LazyForegroundWithBackgroundFill;
            cfg.prefetch_concurrency = 2;
        });
        let held_uri = SuperfileUri::new_v4();
        let fill_uri = SuperfileUri::new_v4();
        put_superfile(&store, &held_uri, tiny_superfile_bytes()).await;
        put_superfile(&store, &fill_uri, tiny_superfile_bytes()).await;

        let held_reader = store.reader(&held_uri).await.expect("held lazy reader");
        let _fill_reader = store.reader(&fill_uri).await.expect("fill lazy reader");
        drop(_fill_reader);
        let _foreground = ForegroundQueryGuard::enter();
        store
            .wait_until_mmap_promoted(&fill_uri, PROMOTE_TIMEOUT)
            .await
            .expect("unrelated URI fill must proceed while another URI is held");
        assert!(
            !store.is_mmap_promoted(&held_uri),
            "held URI must still wait for its own reader release"
        );
        drop(held_reader);
    }

    /// `HoleFallbackSource` serves ranges outside the vector hole from the
    /// local (filled) bytes and ranges inside the hole from the fallback block
    /// cache, stitching a spanning read from both halves. Covers the geometry
    /// helpers (`overlaps_hole` / `fully_in_hole` / `hole_end`) alongside
    /// `size`, `range`, and the `try_get_range_sync` fast path.
    #[tokio::test]
    async fn hole_fallback_source_routes_local_and_fallback_by_hole() {
        use crate::superfile::lazy_source::BytesLazyByteSource;

        let (_dir, store) = test_store();
        let uri = SuperfileUri::new_v4();
        // local = the "filled" bytes (0xAA); the fallback's inner = the block
        // cache side (0xBB) that serves the excluded vector hole.
        let local: Arc<dyn LazyByteSource> =
            Arc::new(BytesLazyByteSource::new(Bytes::from(vec![0xAAu8; 100])));
        let remote: Arc<dyn LazyByteSource> =
            Arc::new(BytesLazyByteSource::new(Bytes::from(vec![0xBBu8; 100])));
        let fallback = BlockCachedSource::new_pre_reserved(
            remote,
            Arc::downgrade(&store),
            uri,
            store.blocks_path(&uri),
            SourceLayout::ALL_ALIGNED,
        );
        let hfs = HoleFallbackSource {
            local,
            hole_start: 40,
            hole_len: 20,
            fallback,
        };

        assert_eq!(hfs.size(), 100, "size reflects the local (full) source");

        // Wholly before the hole → local bytes.
        assert_eq!(
            &hfs.range(0, 10).await.expect("pre-hole")[..],
            &[0xAAu8; 10]
        );
        // Wholly inside the hole → fallback bytes.
        assert_eq!(
            &hfs.range(40, 20).await.expect("in-hole")[..],
            &[0xBBu8; 20]
        );
        // Spanning: local[30..40] + fallback[40..60] + local[60..70].
        let mut want = vec![0xAAu8; 10];
        want.extend_from_slice(&[0xBBu8; 20]);
        want.extend_from_slice(&[0xAAu8; 10]);
        assert_eq!(
            &hfs.range(30, 40).await.expect("spanning")[..],
            &want[..],
            "spanning read stitches local + fallback + local in order",
        );

        // Sync fast path: a read outside the hole resolves locally; a spanning
        // read returns None to force the async path.
        assert_eq!(
            hfs.try_get_range_sync(0, 10).as_deref(),
            Some(&[0xAAu8; 10][..]),
            "sync read outside the hole comes from local",
        );
        assert!(
            hfs.try_get_range_sync(30, 40).is_none(),
            "spanning sync read forces the async path",
        );
    }

    #[test]
    fn chunk_fetch_ranges_skips_vector_hole() {
        assert_eq!(
            chunk_fetch_ranges(0, 100, None),
            vec![(0, 100)],
            "no hole ⇒ full chunk"
        );
        assert_eq!(
            chunk_fetch_ranges(0, 100, Some((100, 50))),
            vec![(0, 100)],
            "hole after chunk ⇒ full chunk"
        );
        assert_eq!(
            chunk_fetch_ranges(0, 100, Some((0, 100))),
            Vec::<(u64, u64)>::new(),
            "chunk fully inside hole ⇒ no GET"
        );
        assert_eq!(
            chunk_fetch_ranges(50, 150, Some((0, 200))),
            Vec::<(u64, u64)>::new(),
            "chunk fully inside larger hole ⇒ no GET"
        );
        assert_eq!(
            chunk_fetch_ranges(0, 100, Some((40, 20))),
            vec![(0, 40), (60, 100)],
            "hole splits chunk into two fetch ranges"
        );
        assert_eq!(
            chunk_fetch_ranges(0, 100, Some((80, 40))),
            vec![(0, 80)],
            "hole overlapping chunk end ⇒ leading fetch only"
        );
        assert_eq!(
            chunk_fetch_ranges(0, 100, Some((0, 40))),
            vec![(40, 100)],
            "hole overlapping chunk start ⇒ trailing fetch only"
        );
    }

    #[tokio::test]
    async fn same_uri_reader_pauses_in_flight_background_ranges() {
        let (dir, store) = test_store_with(|cfg| {
            cfg.cold_fetch_streams = 1;
            cfg.cold_fetch_chunk_bytes = 1;
        });
        let uri = SuperfileUri::new_v4();
        let storage_uri = uri.storage_path();
        store
            .storage
            .put_atomic(&storage_uri, Bytes::from(vec![7u8; PREEMPT_TEST_BYTES]))
            .await
            .expect("put background-fill payload");
        let destination = dir.path().join("preempt.tmp");
        let fill_store = Arc::clone(&store);
        let fill_storage = Arc::clone(&store.storage);
        let fill_destination = destination.clone();
        store.install_block_entry_for_test(uri, dummy_block_source(&store, uri));
        let signal = Arc::downgrade(&store.cached.get(&uri).expect("cached").reader);
        let fill = spawn(async move {
            let mut filled = Vec::new();
            let outcome = cold_fetch_to_disk_cancelable(
                &fill_store,
                &uri,
                &BackgroundFill::default(),
                &fill_storage,
                &storage_uri,
                &fill_destination,
                PREEMPT_TEST_BYTES as u64,
                &mut filled,
                None,
                // This test is about the yield itself, so keep the window
                // open for its whole duration.
                PromotionDefer::Forever,
            )
            .await;
            (outcome, filled)
        });

        timeout(PROMOTE_TIMEOUT, async {
            while !destination.exists() {
                yield_now().await;
            }
        })
        .await
        .expect("background fill started");
        // A query holding the file's reader is the per-URI pause.
        let foreground = signal.upgrade().expect("the entry holds the reader");
        let _ = ForegroundQueryGuard::enter();
        let (outcome, filled) = fill.await.expect("background task joined");
        let outcome = outcome.expect("background fill returned an outcome");
        assert_eq!(outcome, BackgroundFillOutcome::Paused);
        // Resume cursor is sized to the object's chunk count and preserved
        // across the pause so a later attempt resumes rather than restarting.
        assert_eq!(filled.len(), PREEMPT_TEST_BYTES);
        assert!(
            filled.iter().any(|&done| !done),
            "a same-URI pause must leave unfinished chunks for the resume"
        );
        drop(foreground);
    }

    /// One object over recording storage, itself over storage that can hold reads, with an entry a
    /// query can hold to pause the download.
    struct PauseTest {
        _dir: TempDir,
        store: Arc<DiskCacheStore>,
        recording: Arc<RecordingStorage>,
        held: Arc<SlowStorage>,
        uri: SuperfileUri,
        payload: Vec<u8>,
        destination: PathBuf,
    }

    impl PauseTest {
        /// An object of [`PAUSE_TEST_CHUNKS`] chunks downloaded one chunk at a time, with the first
        /// chunk's GET set to park.
        async fn new() -> Self {
            let test = Self::with(1, PAUSE_TEST_CHUNKS).await;
            test.recording.pause_next_read();
            test
        }

        /// An object of `chunks` chunks downloaded `streams` chunks at a time, its entry installed.
        async fn with(streams: usize, chunks: u64) -> Self {
            let (dir, store) = test_store_with(|cfg| {
                cfg.cold_fetch_streams = streams;
                cfg.cold_fetch_chunk_bytes = PAUSE_TEST_CHUNK_BYTES;
            });
            let held = SlowStorage::wrap(Arc::clone(&store.storage), Duration::ZERO);
            let recording = RecordingStorage::over(held.clone());
            let uri = SuperfileUri::new_v4();
            let payload: Vec<u8> = (0..chunks * PAUSE_TEST_CHUNK_BYTES)
                .map(|i| (i % PAUSE_TEST_BYTE_CYCLE) as u8)
                .collect();
            store
                .storage
                .put_atomic(&uri.storage_path(), Bytes::from(payload.clone()))
                .await
                .expect("put the object");
            store.install_block_entry_for_test(uri, dummy_block_source(&store, uri));
            let destination = dir.path().join("paused.tmp");
            Self {
                _dir: dir,
                store,
                recording,
                held,
                uri,
                payload,
                destination,
            }
        }

        /// Download from `filled`'s cursor until the download stops.
        async fn download(
            &self,
            fill: &BackgroundFill,
            filled: &mut Vec<bool>,
        ) -> BackgroundFillOutcome {
            self.try_download(fill, filled).await.expect("download")
        }

        /// [`Self::download`], returning its error.
        async fn try_download(
            &self,
            fill: &BackgroundFill,
            filled: &mut Vec<bool>,
        ) -> Result<BackgroundFillOutcome, DiskCacheError> {
            let storage: Arc<dyn StorageProvider> = self.recording.clone();
            // A second handle, as a running download holds: with only one, the download takes
            // its store for dropped and stops.
            let store = Arc::clone(&self.store);
            cold_fetch_to_disk_cancelable(
                &store,
                &self.uri,
                fill,
                &storage,
                &self.uri.storage_path(),
                &self.destination,
                self.payload.len() as u64,
                filled,
                None,
                PromotionDefer::Forever,
            )
            .await
        }

        /// Wait for the parked GET, then take the file's reader as a query does, which pauses
        /// the download. Returns the reader, to hold for as long as the query runs.
        async fn query_once_parked(&self) -> Arc<SuperfileReader> {
            until_a_read_is_paused(&self.recording).await;
            let query = Arc::clone(&self.store.cached.get(&self.uri).expect("cached").reader);
            // A query starting wakes the downloads, which then find this file held.
            drop(ForegroundQueryGuard::enter());
            query
        }
    }

    /// A download paused while a chunk's GET is in flight fetches every byte once.
    ///
    /// Setup:
    /// - one download stream, and an object of [`PAUSE_TEST_CHUNKS`] chunks;
    /// - the first chunk's GET is parked in storage;
    /// - a query takes the file's reader, which pauses the download, and the GET then finishes;
    /// - the query lets go and the download resumes from its cursor.
    ///
    /// This test pins that the chunk in flight at the pause is kept and marked written, so the
    /// resume does not GET it again, and that the file ends up byte for byte the object.
    #[tokio::test]
    async fn a_download_paused_mid_chunk_fetches_each_chunk_once() {
        let test = PauseTest::new().await;
        let fill = BackgroundFill::default();
        let mut filled = Vec::new();
        let (outcome, query) = join!(test.download(&fill, &mut filled), async {
            let query = test.query_once_parked().await;
            test.recording.resume();
            query
        });
        assert_eq!(outcome, BackgroundFillOutcome::Paused);
        assert!(filled[0], "the chunk in flight at the pause is kept");

        drop(query);
        assert_eq!(
            test.download(&fill, &mut filled).await,
            BackgroundFillOutcome::Complete
        );
        let mut fetched = test.recording.ranges_of_since(&test.uri.storage_path(), 0);
        fetched.sort_by_key(|range| range.start);
        let chunks: Vec<_> = (0..PAUSE_TEST_CHUNKS)
            .map(|chunk| chunk * PAUSE_TEST_CHUNK_BYTES..(chunk + 1) * PAUSE_TEST_CHUNK_BYTES)
            .collect();
        assert_eq!(fetched, chunks, "every chunk is fetched once");
        assert_eq!(
            fs::read(&test.destination).expect("read the download"),
            test.payload
        );
    }

    /// A download cancelled while its pause waits for the chunk in flight stops there.
    ///
    /// Setup:
    /// - as [`a_download_paused_mid_chunk_fetches_each_chunk_once`], up to the pause;
    /// - while the pause waits for the parked GET, the download is cancelled, as evicting or
    ///   erasing its file does; then the GET finishes.
    ///
    /// This test pins that the pause reports the download abandoned rather than paused, so it
    /// is not resumed for a file nobody wants, and that it saw the cancel while waiting: only that
    /// wait marks the chunk in flight written.
    #[tokio::test]
    async fn a_download_cancelled_during_its_pause_is_abandoned() {
        let test = PauseTest::new().await;
        let fill = BackgroundFill::default();
        let mut filled = Vec::new();
        let (outcome, _query) = join!(test.download(&fill, &mut filled), async {
            let query = test.query_once_parked().await;
            until_the_pause_waits(&fill).await;
            fill.cancelled.store(true, Ordering::Release);
            test.recording.resume();
            query
        });
        assert_eq!(outcome, BackgroundFillOutcome::Abandoned);
        assert!(filled[0], "the cancel is seen while the pause waits");
    }

    /// A download cancelled while a chunk's GET is in flight stops without waiting for it.
    ///
    /// Setup:
    /// - as [`a_download_paused_mid_chunk_fetches_each_chunk_once`], with the first chunk's GET
    ///   parked in storage;
    /// - the download is cancelled, and a query starting wakes it; the GET stays parked.
    ///
    /// This test pins that only a pause waits for its chunks in flight: an abandoned download
    /// drops them at once, so a stalled GET does not keep a download nobody wants.
    #[tokio::test]
    async fn a_download_cancelled_mid_chunk_drops_the_chunk_in_flight() {
        let test = PauseTest::new().await;
        let fill = BackgroundFill::default();
        let mut filled = Vec::new();
        let (outcome, ()) = join!(
            timeout(READ_DEADLINE, test.download(&fill, &mut filled)),
            async {
                until_a_read_is_paused(&test.recording).await;
                fill.cancelled.store(true, Ordering::Release);
                drop(ForegroundQueryGuard::enter());
            }
        );
        let outcome = outcome.expect("the cancelled download waited for its parked GET");
        test.recording.resume();
        assert_eq!(outcome, BackgroundFillOutcome::Abandoned);
        assert!(!filled[0], "the chunk in flight is dropped, not kept");
    }

    /// A download that sees the pause as a chunk lands, while it has a chunk to start next, keeps
    /// the chunk still in flight.
    ///
    /// Setup:
    /// - two download streams, an object of three chunks;
    /// - the first chunk's GET is held, the second's parked;
    /// - a query takes the file's reader without waking the download, and the first chunk lands.
    ///
    /// This test pins the pause seen before the download starts its third chunk: it waits for
    /// the second chunk and marks it written, as a pause seen while waiting does.
    #[tokio::test]
    async fn a_download_paused_before_its_next_chunk_keeps_the_chunk_in_flight() {
        let (outcome, filled) = paused_as_a_chunk_lands(3).await;
        assert_eq!(outcome, BackgroundFillOutcome::Paused);
        assert_eq!(filled, [true, true, false], "the chunk in flight is kept");
    }

    /// A download that sees the pause as a chunk lands, with every chunk started, keeps the chunk
    /// still in flight.
    ///
    /// Setup: as [`a_download_paused_before_its_next_chunk_keeps_the_chunk_in_flight`], with an
    /// object of two chunks, so none is left to start.
    ///
    /// This test pins the pause seen before the download waits again for its chunks in flight.
    #[tokio::test]
    async fn a_download_paused_with_every_chunk_started_keeps_the_chunk_in_flight() {
        let (outcome, filled) = paused_as_a_chunk_lands(2).await;
        assert_eq!(outcome, BackgroundFillOutcome::Paused);
        assert_eq!(filled, [true, true], "the chunk in flight is kept");
    }

    /// A chunk whose GET fails while the pause waits for it fails the download.
    ///
    /// Setup: as [`a_download_paused_mid_chunk_fetches_each_chunk_once`], up to the pause; while
    /// the pause waits for the parked GET, the object is deleted, so the GET fails.
    ///
    /// This test pins that the pause passes the error on, as the download does when not paused,
    /// rather than reporting a pause whose chunk never landed.
    #[tokio::test]
    async fn a_chunk_failing_while_its_pause_waits_fails_the_download() {
        let test = PauseTest::new().await;
        let fill = BackgroundFill::default();
        let mut filled = Vec::new();
        let (outcome, _query) = join!(test.try_download(&fill, &mut filled), async {
            let query = test.query_once_parked().await;
            until_the_pause_waits(&fill).await;
            test.store
                .storage
                .delete(&test.uri.storage_path())
                .await
                .expect("delete the object");
            test.recording.resume();
            query
        });
        assert!(outcome.is_err(), "the failed chunk failed the download");
        assert!(!filled[0], "the failed chunk is not marked written");
    }

    /// Run a download of `chunks` chunks over [`PAUSE_TEST_STREAMS`] streams that sees a query's
    /// pause only as its first chunk lands, with its second chunk's GET parked. Returns how it
    /// stopped and its cursor.
    async fn paused_as_a_chunk_lands(chunks: u64) -> (BackgroundFillOutcome, Vec<bool>) {
        let test = PauseTest::with(PAUSE_TEST_STREAMS, chunks).await;
        test.held.hold_reads();
        test.recording.pause_read_after(1);
        let fill = BackgroundFill::default();
        let mut filled = Vec::new();
        let (outcome, _query) = join!(test.download(&fill, &mut filled), async {
            until_a_read_is_paused(&test.recording).await;
            // Taking the reader wakes no download: it sees the query when the first chunk lands.
            let query = Arc::clone(&test.store.cached.get(&test.uri).expect("cached").reader);
            test.held.release_reads();
            until_the_pause_waits(&fill).await;
            test.recording.resume();
            query
        });
        (outcome, filled)
    }

    /// Wait until `fill`'s pause waits for its chunks in flight.
    async fn until_the_pause_waits(fill: &BackgroundFill) {
        timeout(READ_DEADLINE, fill.drain_entered.notified())
            .await
            .expect("the pause waits for its chunks in flight");
    }

    /// A paused download whose partial file is deleted does not rebuild it with holes.
    ///
    /// Setup:
    /// - a download pauses for a query holding the file, after writing some chunks;
    /// - its partial file is deleted (its cache directory being removed, say);
    /// - the download resumes with the same cursor.
    ///
    /// This test pins that the resume fails with `NotFound` and leaves no file behind. Creating
    /// the file again would skip the chunks the cursor marks written and leave zeros in their place.
    #[tokio::test]
    async fn a_resumed_download_whose_partial_file_is_gone_does_not_recreate_it() {
        let (dir, store) = test_store_with(|cfg| {
            cfg.cold_fetch_streams = 1;
            cfg.cold_fetch_chunk_bytes = 1;
        });
        let uri = SuperfileUri::new_v4();
        let storage_uri = uri.storage_path();
        store
            .storage
            .put_atomic(
                &storage_uri,
                Bytes::from(vec![PAYLOAD_BYTE; PREEMPT_TEST_BYTES]),
            )
            .await
            .expect("put background-fill payload");
        let destination = dir.path().join("preempt.tmp");
        let fill_store = Arc::clone(&store);
        let fill_destination = destination.clone();
        store.install_block_entry_for_test(uri, dummy_block_source(&store, uri));
        let signal = Arc::downgrade(&store.cached.get(&uri).expect("cached").reader);
        let first = spawn(async move {
            let mut filled = Vec::new();
            let outcome = cold_fetch_to_disk_cancelable(
                &fill_store,
                &uri,
                &BackgroundFill::default(),
                &fill_store.storage,
                &storage_uri,
                &fill_destination,
                PREEMPT_TEST_BYTES as u64,
                &mut filled,
                None,
                PromotionDefer::Forever,
            )
            .await;
            (outcome, filled)
        });
        // Wait for two written chunks. With one stream the second starts only after the first is
        // marked written, so the cursor then has a chunk for the resume to skip.
        timeout(PROMOTE_TIMEOUT, async {
            while fs::read(&destination).map_or(0, |bytes| {
                bytes.iter().filter(|&&byte| byte == PAYLOAD_BYTE).count()
            }) < 2
            {
                yield_now().await;
            }
        })
        .await
        .expect("the download wrote two chunks");
        // A query holding the file's reader is the per-file pause.
        let foreground = signal.upgrade().expect("the entry holds the reader");
        let _ = ForegroundQueryGuard::enter();
        let (outcome, mut filled) = first.await.expect("the download joined");
        assert_eq!(outcome.expect("an outcome"), BackgroundFillOutcome::Paused);
        assert_eq!(
            filled.len(),
            PREEMPT_TEST_BYTES,
            "the cursor makes the next call a resume"
        );
        assert!(
            filled.iter().any(|&done| done),
            "some chunks are written before the pause"
        );
        drop(foreground);

        fs::remove_file(&destination).expect("delete the partial file");
        // A second handle, as a running download holds, so the store does not look dropped.
        let fill_store = Arc::clone(&store);
        let resumed = cold_fetch_to_disk_cancelable(
            &fill_store,
            &uri,
            &BackgroundFill::default(),
            &fill_store.storage,
            &uri.storage_path(),
            &destination,
            PREEMPT_TEST_BYTES as u64,
            &mut filled,
            None,
            PromotionDefer::Forever,
        )
        .await;
        assert!(
            matches!(&resumed, Err(DiskCacheError::Io(error)) if error.kind() == ErrorKind::NotFound),
            "the resume fails with NotFound, got {resumed:?}"
        );
        assert!(!destination.exists(), "no file is created again");
    }

    // ----- wait_until_mmap_promoted timeout path -----

    // ----- an open dropped midway, as a cancelled query drops it -----

    /// Offsets for a file of `total_size` with no open blob, so a known-size open fetches its open
    /// batch over the wire and has a read to be stopped in.
    fn offsets_without_open_blob(total_size: u64) -> SubsectionOffsets {
        SubsectionOffsets {
            total_size,
            vec: None,
            fts: None,
            vec_open_ranges: Vec::new(),
            fts_open_ranges: Vec::new(),
            open_blob: Vec::new(),
        }
    }

    /// Size of the object in the open-batch completeness test.
    const INLINE_TEST_SIZE: u64 = 1 << 20;
    /// Where its FTS open range starts, and how long it is.
    const INLINE_TEST_FTS_AT: u64 = 4096;
    const INLINE_TEST_FTS_LEN: u64 = 512;
    /// Where its vector open range starts, and how long it is.
    const INLINE_TEST_VEC_AT: u64 = 8192;
    const INLINE_TEST_VEC_LEN: u64 = 256;

    /// An open batch is inline only when the blob covers the parquet tail and every open range.
    #[test]
    fn an_open_batch_is_inline_only_when_its_blob_covers_every_open_range() {
        let blob_of = |at: u64, len: u64| (at, vec![0u8; usize::try_from(len).expect("fits")]);
        let tail_len = DEFAULT_TAIL_SPECULATIVE_BYTES.min(INLINE_TEST_SIZE);
        let tail = blob_of(INLINE_TEST_SIZE - tail_len, tail_len);
        let fts = blob_of(INLINE_TEST_FTS_AT, INLINE_TEST_FTS_LEN);
        let vec_range = blob_of(INLINE_TEST_VEC_AT, INLINE_TEST_VEC_LEN);
        let offsets = |open_blob: Vec<(u64, Vec<u8>)>| SubsectionOffsets {
            fts_open_ranges: vec![(INLINE_TEST_FTS_AT, INLINE_TEST_FTS_LEN)],
            vec_open_ranges: vec![(INLINE_TEST_VEC_AT, INLINE_TEST_VEC_LEN)],
            open_blob,
            ..offsets_without_open_blob(INLINE_TEST_SIZE)
        };
        let all = vec![tail.clone(), fts.clone(), vec_range.clone()];
        assert!(open_batch_inline(&offsets(all)));
        let missing = [
            (vec![tail.clone(), vec_range.clone()], "the FTS open range"),
            (vec![tail, fts.clone()], "the vector open range"),
            (vec![fts, vec_range], "the tail"),
            (Vec::new(), "everything"),
        ];
        for (blob, what) in missing {
            assert!(!open_batch_inline(&offsets(blob)), "{what} is missing");
        }
    }

    /// A store over recording storage with background fill on, and the recording.
    fn store_over_recording() -> (TempDir, Arc<DiskCacheStore>, Arc<RecordingStorage>) {
        let dir = TempDir::new().expect("tempdir");
        let local: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("localfs"));
        let recording = RecordingStorage::over(local);
        let store = DiskCacheStore::new_unpinned(
            Arc::clone(&recording) as Arc<dyn StorageProvider>,
            DiskCacheConfig {
                cache_root: dir.path().join("cache"),
                cold_fetch_mode: ColdFetchMode::LazyForegroundWithBackgroundFill,
                mmap_cold_threshold_secs: 0,
                ..Default::default()
            },
        )
        .expect("store");
        (dir, store, recording)
    }

    /// Wait until `recording` holds a read paused.
    async fn until_a_read_is_paused(recording: &RecordingStorage) {
        timeout(READ_DEADLINE, async {
            while !recording.is_paused() {
                sleep(FILL_POLL_INTERVAL).await;
            }
        })
        .await
        .expect("a read starts");
    }

    /// A known-size Warm open reserves the whole file for its background download before it
    /// fetches the open batch. Dropped during that fetch, the reservation comes back: nothing was
    /// admitted to own it, and a charge left behind would hold budget for no file until restart.
    #[tokio::test]
    async fn a_lazy_open_dropped_mid_read_gives_back_its_whole_file_reservation() {
        let (_dir, store, recording) = store_over_recording();
        let uri = SuperfileUri::new_v4();
        let bytes = tiny_superfile_bytes();
        let total = bytes.len() as u64;
        put_superfile(&store, &uri, bytes).await;

        recording.pause_next_read();
        let opening = spawn({
            let store = Arc::clone(&store);
            async move {
                let offsets = offsets_without_open_blob(total);
                store
                    .cold_fetch_lazy(
                        &uri,
                        &uri.storage_path(),
                        Some(&offsets),
                        store.resolve_storage(None),
                        true,
                        Vectors::Open,
                    )
                    .await
                    .map(|_| ())
            }
        });
        until_a_read_is_paused(&recording).await;
        assert_eq!(
            store.stats().current_bytes,
            total,
            "the open holds the whole file reserved while it reads"
        );

        opening.abort();
        assert!(opening.await.expect_err("aborted").is_cancelled());
        assert_eq!(store.stats().current_bytes, 0, "the reservation came back");
        assert!(!store.is_cached(&uri), "nothing was admitted");
        store.assert_budget_consistent();
    }

    /// A lazy open that adopts a `.blocks` file left on disk takes over the charge the file's
    /// record carried. Dropped before its entry is admitted (a cancelled query), it hands the file
    /// back to a record, so the file stays charged, eviction can still reach it, and the record
    /// keeps the file's mtime.
    #[tokio::test]
    async fn a_lazy_open_dropped_after_adopting_a_block_file_keeps_the_file_charged() {
        let (_dir, store, recording) = store_over_recording();
        let uri = SuperfileUri::new_v4();
        let bytes = multi_block_vector_superfile_bytes();
        let total = bytes.len() as u64;
        put_superfile(&store, &uri, bytes).await;
        // The open reads only the tail and the vector header, neither of them in the last block.
        let last = ((total - 1) / CACHE_BLOCK_BYTES) as u32;
        let seeded = seed_valid_block_file(&store, &uri, total, &[last]);
        let restarted = reopen_store(&store, |cfg| {
            cfg.cold_fetch_mode = ColdFetchMode::LazyForegroundWithBackgroundFill;
        });
        drop(store);
        assert_eq!(
            restarted.stats().current_bytes,
            seeded,
            "the restart counted the file"
        );
        let scanned_mtime_us = restarted.block_files.get(&uri).expect("a record").mtime_us;

        // With no size hints the open reads the tail first, then the vector header through its
        // block source, which adopts the file before it reads.
        recording.pause_read_after(1);
        let opening = spawn({
            let restarted = Arc::clone(&restarted);
            async move {
                restarted
                    .cold_fetch_lazy(
                        &uri,
                        &uri.storage_path(),
                        None,
                        restarted.resolve_storage(None),
                        false,
                        Vectors::Open,
                    )
                    .await
                    .map(|_| ())
            }
        });
        until_a_read_is_paused(&recording).await;
        opening.abort();
        assert!(opening.await.expect_err("aborted").is_cancelled());

        assert!(!restarted.is_cached(&uri), "nothing was admitted");
        assert_eq!(
            restarted.stats().current_bytes,
            seeded,
            "the file is still charged"
        );
        restarted.assert_budget_consistent();
        assert_eq!(
            restarted.block_files.get(&uri).expect("a record").mtime_us,
            scanned_mtime_us,
            "the record keeps the file's mtime"
        );
        restarted.evict_at_least(seeded).await.expect("evict");
        assert!(
            !restarted.blocks_path(&uri).exists(),
            "eviction reaches the file"
        );
        assert_eq!(restarted.stats().current_bytes, 0);
    }

    /// The same reservation comes back when a read of the open batch fails, not only when the open
    /// is dropped.
    #[tokio::test]
    async fn a_lazy_open_whose_open_batch_read_fails_gives_back_its_reservation() {
        let (dir, store) = test_store_with(|cfg| {
            cfg.cold_fetch_mode = ColdFetchMode::LazyForegroundWithBackgroundFill;
        });
        let uri = SuperfileUri::new_v4();
        let bytes = tiny_superfile_bytes();
        let total = bytes.len() as u64;
        put_superfile(&store, &uri, bytes).await;
        let local: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("localfs"));
        let faults = FaultStorage::wrap(local);
        faults.fail(FaultOp::GetRange, &uri.0.to_string(), 1);

        let offsets = offsets_without_open_blob(total);
        let opened = store
            .cold_fetch_lazy(
                &uri,
                &uri.storage_path(),
                Some(&offsets),
                Arc::clone(&faults) as Arc<dyn StorageProvider>,
                true,
                Vectors::Open,
            )
            .await;
        assert!(opened.is_err(), "the failed read fails the open");
        assert_eq!(faults.fired(), 1, "the armed read is the one that failed");
        assert_eq!(store.stats().current_bytes, 0, "the reservation came back");
        store.assert_budget_consistent();
    }

    /// A restart counts a holed copy found on disk and reuses it on the next open, which reads the
    /// copy's vector header through the block cache. Dropped during that read, the reuse gives the
    /// restart's charge back and leaves no record, so nothing can count the copy twice; the next
    /// open still finds the copy and reuses it, charged once.
    #[tokio::test]
    async fn a_holed_copy_reuse_dropped_mid_read_gives_back_its_charge() {
        let (_dir, store, recording) = store_over_recording();
        let uri = SuperfileUri::new_v4();
        put_superfile(&store, &uri, tiny_vector_superfile_bytes()).await;
        drop(
            store
                .open_for_query(&uri, &uri.storage_path(), None, None, ReadIntent::Warm)
                .await
                .expect("warm open"),
        );
        store
            .wait_until_mmap_promoted(&uri, PROMOTE_TIMEOUT)
            .await
            .expect("promote");
        store.block_jobs_settled().await;
        let restarted = reopen_store(&store, |cfg| {
            cfg.cold_fetch_mode = ColdFetchMode::LazyForegroundWithBackgroundFill;
        });
        drop(store);
        // Without its blocks the copy's vector header is fetched by range.
        restarted.drop_block_file(&uri);
        let counted = restarted.stats().current_bytes;
        assert!(counted > 0, "the restart counted the copy");

        recording.pause_next_read();
        let reusing = spawn({
            let restarted = Arc::clone(&restarted);
            async move {
                restarted
                    .open_for_query(&uri, &uri.storage_path(), None, None, ReadIntent::Stream)
                    .await
                    .map(|_| ())
            }
        });
        until_a_read_is_paused(&recording).await;
        reusing.abort();
        assert!(reusing.await.expect_err("aborted").is_cancelled());
        assert_eq!(restarted.stats().current_bytes, 0, "the charge came back");
        assert!(!restarted.unindexed.contains_key(&uri), "no record left");
        restarted.assert_budget_consistent();

        let before = restarted.stats();
        restarted
            .open_for_query(&uri, &uri.storage_path(), None, None, ReadIntent::Stream)
            .await
            .expect("read after the dropped one");
        let after = restarted.stats();
        assert_eq!(after.n_cold_fetches, before.n_cold_fetches, "no refetch");
        assert_eq!(after.n_disk_reuses - before.n_disk_reuses, 1, "copy reused");
        restarted.assert_budget_consistent();
    }

    /// Download streams and chunk size for the dropped hybrid-fill test: small chunks, so the
    /// file is split across several downloads and some land while one is held.
    const HYBRID_TEST_STREAMS: usize = 4;
    const HYBRID_TEST_CHUNK_BYTES: u64 = 256;

    /// A hybrid open dropped while its chunk downloads run, as a cancelled query drops it, leaves
    /// nothing behind: its reservation comes back, and the temp file the downloads were filling is
    /// deleted rather than left on disk at full size where nothing charges it.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_hybrid_open_dropped_mid_download_leaves_no_temp_file() {
        let dir = TempDir::new().expect("tempdir");
        let local: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("localfs"));
        let recording = RecordingStorage::over(local);
        let store = DiskCacheStore::new_unpinned(
            Arc::clone(&recording) as Arc<dyn StorageProvider>,
            DiskCacheConfig {
                cache_root: dir.path().join("cache"),
                cold_fetch_mode: ColdFetchMode::HybridWithPrefetch,
                cold_fetch_streams: HYBRID_TEST_STREAMS,
                cold_fetch_chunk_bytes: HYBRID_TEST_CHUNK_BYTES,
                mmap_cold_threshold_secs: 0,
                ..Default::default()
            },
        )
        .expect("store");
        let uri = SuperfileUri::new_v4();
        put_superfile(&store, &uri, tiny_superfile_bytes()).await;

        // Every chunk download holds the storage; once they are all gone the count is back here.
        let holders_at_rest = Arc::strong_count(&recording);
        recording.pause_next_read();
        let opening = spawn({
            let store = Arc::clone(&store);
            async move {
                store
                    .cold_fetch_hybrid(&uri, &uri.storage_path(), store.resolve_storage(None))
                    .await
                    .map(|_| ())
            }
        });
        until_a_read_is_paused(&recording).await;
        assert_eq!(leftover_tempfiles(&store), 1, "the download is under way");

        opening.abort();
        assert!(opening.await.expect_err("aborted").is_cancelled());
        timeout(READ_DEADLINE, async {
            while Arc::strong_count(&recording) > holders_at_rest {
                sleep(FILL_POLL_INTERVAL).await;
            }
        })
        .await
        .expect("the held download is aborted, not left running");
        assert_eq!(leftover_tempfiles(&store), 0, "the temp file is deleted");
        assert_eq!(store.stats().current_bytes, 0, "the reservation came back");
        store.assert_budget_consistent();
    }

    /// A metadata budget nothing in these tests fills.
    const UNBOUNDED_HEAP: u64 = 1 << 40;
    /// A metadata budget any counted file fills.
    const ONE_BYTE_HEAP: u64 = 1;
    /// Gap between checks of the metadata budget while a landing finishes.
    const LANDING_POLL: Duration = Duration::from_millis(5);

    /// A store whose downloads start at once and land while a query holds the file, counting
    /// decoded metadata against a budget of `budget_bytes` of its own.
    fn landing_store(budget_bytes: u64) -> (TempDir, Arc<DiskCacheStore>, &'static HeapBudget) {
        let (dir, store) = test_store_with(|cfg| {
            cfg.cold_fetch_mode = ColdFetchMode::LazyForegroundWithBackgroundFill;
            cfg.promotion_defer_timeout = Duration::ZERO;
        });
        let budget = HeapBudget::with_budget(Some(budget_bytes));
        store.use_heap_budget(budget);
        (dir, store, budget)
    }

    /// A download landing over a lazy entry shares the lazy reader's decoded footer, with the page
    /// index a scan loaded, instead of parsing it again, whether or not a query still holds that
    /// reader, and counts it against the metadata budget though no statement scanned the file. The
    /// repeat read finds it mapped, with no fetch and no parse. (A held reader reads the landed
    /// copy with no GET: see `a_replaced_block_source_reads_the_promoted_copy`.)
    #[tokio::test]
    async fn a_landed_file_shares_the_lazy_footer_and_counts_it_unscanned() {
        for (held, scanned) in [(false, false), (true, false), (false, true), (true, true)] {
            let (_dir, store, budget) = landing_store(UNBOUNDED_HEAP);
            let uri = SuperfileUri::new_v4();
            put_superfile(&store, &uri, tiny_superfile_bytes()).await;
            // The download waits until the scan has loaded what it loads, so it lands after: one
            // landing mid-load shares the footer without the index, which a later scan loads again.
            let downloads = hold_every_fill_slot(&store).await;
            let lazy = store.reader(&uri).await.expect("lazy cold");
            // A scan loads the page index into the lazy reader's footer; the landing shares that.
            let footer = match scanned {
                true => lazy
                    .parquet_metadata_with_page_index()
                    .await
                    .expect("page index"),
                false => lazy.parquet_metadata(),
            };
            let lazy = held.then_some(lazy);
            drop(downloads);
            assert!(
                poll_until_mmap_promoted(&store, &uri, PROMOTE_TIMEOUT).await,
                "held {held}"
            );
            let deadline = Instant::now() + PROMOTE_TIMEOUT;
            while budget.charged() == 0 && Instant::now() < deadline {
                sleep(LANDING_POLL).await;
            }

            let mapped = store.reader(&uri).await.expect("warm repeat");
            assert!(
                Arc::ptr_eq(&mapped.parquet_metadata(), &footer),
                "the footer is not parsed again, held {held}, scanned {scanned}"
            );
            if scanned {
                let indexed = mapped
                    .parquet_metadata_with_page_index()
                    .await
                    .expect("page index");
                assert!(
                    Arc::ptr_eq(&indexed, &footer),
                    "nor its page index, held {held}"
                );
            }
            assert_eq!(
                budget.charged(),
                mapped.footer_heap_bytes(),
                "the landed footer is counted, held {held}"
            );
            assert_eq!(
                store.stats().n_cold_fetches,
                1,
                "no fetch after the landing, held {held}"
            );
            drop(lazy);
        }
    }

    /// A download landing in the file's lazy entry shares the footer that entry decoded, and still
    /// has its own tail checked: one whose tail is damaged is refused before the rename.
    #[tokio::test]
    async fn a_download_with_a_damaged_tail_does_not_land_in_the_lazy_entry() {
        let (_dir, store, _budget) = landing_store(UNBOUNDED_HEAP);
        let uri = SuperfileUri::new_v4();
        put_superfile(&store, &uri, tiny_superfile_bytes()).await;
        let downloads = hold_every_fill_slot(&store).await;
        let lazy = store.reader(&uri).await.expect("lazy cold");
        // The object now arrives with a damaged tail, after the lazy entry decoded its footer.
        let mut damaged = tiny_superfile_bytes().to_vec();
        let end = damaged.len();
        damaged[end - DAMAGED_TAIL_BYTES..end].fill(0);
        store
            .storage
            .put_overwrite(&uri.storage_path(), Bytes::from(damaged))
            .await
            .expect("overwrite");
        drop(lazy);
        drop(downloads);
        store
            .wait_until_fills_settled(PROMOTE_TIMEOUT)
            .await
            .expect("the download ends");
        assert!(!store.cache_path(&uri).exists(), "nothing lands");
        assert!(!store.is_mmap_promoted(&uri));
        assert!(
            fill_of(&store, &uri).failed_at_us.get().is_some(),
            "it failed"
        );
        assert_eq!(leftover_tempfiles(&store), 0);
        store.assert_budget_consistent();
    }

    /// Over its budget, a download that lands after its query let go of the file is counted and
    /// let go by the landing's own pass, as a scan's pass lets go of the files it no longer holds.
    #[tokio::test]
    async fn a_file_landing_unheld_over_budget_is_let_go_by_its_landing() {
        // One file read cold and let go, behind a budget of one byte, short of memory; then its
        // download lands.
        // This test pins that the landing runs the pass its count made due.
        let (_dir, store, budget) = landing_store(ONE_BYTE_HEAP);
        budget.set_short_of_memory(true);
        let uri = SuperfileUri::new_v4();
        put_superfile(&store, &uri, tiny_superfile_bytes()).await;
        drop(store.reader(&uri).await.expect("lazy cold"));
        store
            .wait_until_fills_settled(PROMOTE_TIMEOUT)
            .await
            .expect("the download lands");
        assert_eq!(store.stats().n_entries, 0, "its landing lets it go");
        assert_eq!(budget.charged(), 0, "and the count with it");
    }
}
