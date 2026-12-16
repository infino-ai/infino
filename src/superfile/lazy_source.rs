// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! [`LazyByteSource`] — pulls byte ranges from an arbitrary
//! backing (mmap, network range-fetch, broadcast subscription)
//! so [`SuperfileReader::open_lazy`] can construct a reader
//! without materializing the full superfile up-front.
//!
//! The trait lives next to the `superfile` reader; concrete
//! impls live wherever the backing does. Errors propagate
//! the typed [`crate::storage::StorageError`] directly —
//! `storage` is a foundational module that both `superfile`
//! and `supertable` build on, so no layering inversion.
//!
//! ## What "lazy" means here
//!
//! [`SuperfileReader::open_lazy`] accepts a source instead
//! of bytes-in-hand. The caller no longer materializes the
//! superfile before calling; the source decides where the
//! bytes come from (mmap of a local file, range-fetched
//! object store, a coalescing broadcaster that fans one
//! fetch out to many subscribers).
//!
//! Opening reads only the metadata ranges the reader needs,
//! not the whole superfile: the Parquet footer, then the FTS
//! and vector section headers and directories. The inner
//! readers thread the source through their own lookups, so
//! queries fetch only the bytes they touch — `FtsReader`
//! fetches each query term's posting list on demand (the
//! postings region is never read in full), and `VectorReader`
//! fetches centroids and then only the probed clusters'
//! blocks. A source-opened [`SuperfileReader`] therefore does
//! not retain the full superfile; `parquet_bytes()` returns
//! `None`, and pass-through Parquet callers use the eager
//! `open` path instead.
//!
//! See [`SuperfileReader::open_lazy`].
//!
//! [`SuperfileReader::open_lazy`]: crate::superfile::reader::SuperfileReader::open_lazy

use std::{fmt, ops::Range, sync::Arc};

use async_trait::async_trait;
use bytes::{Bytes, BytesMut};
use futures::future::try_join_all;

use crate::runtime_bridge::bridge_sync_to_async_send;

/// How a cache sizes its download for a miss: whole `block_bytes` blocks, and
/// at least `min_get_bytes`. A shorter miss grows to a window around it, which
/// can reach behind the miss as well as ahead. An end of a miss that falls in
/// `grouped` (the groups touching a vector section) rounds out to a whole group
/// of `group_bytes` instead.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CacheBlocks {
    pub block_bytes: u64,
    pub min_get_bytes: u64,
    pub group_bytes: u64,
    /// Byte range `(start, end)`; `(0, 0)` when the file has no such section.
    pub grouped: (u64, u64),
}

impl CacheBlocks {
    /// Every byte a cold miss of `range` could download: its blocks, plus the
    /// spare room of a short miss's window on both sides, wherever the cache
    /// places it.
    ///
    /// ```text
    ///   spare = min_get_bytes - the miss's blocks
    ///   |<-- spare -->[ miss's blocks ]<-- spare -->|
    /// ```
    pub fn reach(&self, range: &Range<u64>) -> Range<u64> {
        let blocks = self.rounded(range);
        let spare = self.min_get_bytes.saturating_sub(blocks.end - blocks.start);
        self.rounded(&(blocks.start.saturating_sub(spare)..blocks.end + spare))
    }

    /// The most bytes one cold miss of `range` downloads: its blocks, or one
    /// `min_get_bytes` window if that's more. A window that runs into a group
    /// takes the whole group, so near one it's all of [`Self::reach`].
    pub fn download_len(&self, range: &Range<u64>) -> u64 {
        let blocks = self.rounded(range);
        let window = (blocks.end - blocks.start).max(self.min_get_bytes);
        let reach = self.reach(range);
        if reach.start < self.grouped.1 && self.grouped.0 < reach.end {
            window.max(reach.end - reach.start)
        } else {
            window
        }
    }

    /// `range` with each end rounded out to its block, or to its group inside
    /// `grouped`, the way the cache rounds a miss.
    fn rounded(&self, range: &Range<u64>) -> Range<u64> {
        let unit = |at: u64| {
            if (self.grouped.0..self.grouped.1).contains(&at) {
                self.group_bytes
            } else {
                self.block_bytes
            }
        };
        let (first, last) = (unit(range.start), unit(range.end.saturating_sub(1)));
        range.start / first * first..range.end.div_ceil(last) * last
    }
}

/// Room a cache reserved for a download ahead of reads, given back on drop
/// (see [`LazyByteSource::cache_room_ahead`]).
pub type CacheRoom = Box<dyn Send + Sync>;

/// The memory mapping under a reader's in-memory bytes, told which of its pages
/// the reader touches next.
pub(crate) trait RangeHint: Send + Sync + fmt::Debug {
    /// Start reading the pages under each of `ranges` of `base`, a slice of
    /// this mapping, in the background. A `base` from anywhere else is ignored.
    fn will_need(&self, base: &[u8], ranges: &[Range<usize>]);
}

/// Source of byte ranges from an arbitrary backing.
///
/// Async because the non-trivial impls (object-store
/// range-fetch, broadcast subscription) are async. The
/// in-memory `Bytes`-backed impl is also async for trait
/// consistency (it just resolves immediately).
#[async_trait]
pub trait LazyByteSource: Send + Sync {
    /// Total size of the backing object, in bytes.
    fn size(&self) -> u64;

    /// Fetch a contiguous range of `len` bytes starting at
    /// `start`. The returned `Bytes` must equal what
    /// `&full_object[start..start+len]` would have returned.
    ///
    /// Out-of-bounds requests (start + len > size()) return
    /// [`LazyByteSourceError::OutOfBounds`]. Underlying
    /// storage failures propagate via
    /// [`LazyByteSourceError::Storage`].
    async fn range(&self, start: u64, len: u64) -> Result<Bytes, LazyByteSourceError>;

    /// Best-effort sync access to a contiguous range without
    /// I/O. Implementations that always have the bytes
    /// resident in memory (e.g. [`BytesLazyByteSource`], a
    /// mmap'd file with the pages already faulted in) return
    /// `Some` zero-copy. Implementations backed by network
    /// fetches return `Some` only if the range happens to be
    /// in an in-process LRU cache, otherwise `None`.
    ///
    /// This method exists so the vector reader's sync
    /// `search()` path can stay sync on the in-memory
    /// source without spawning an async runtime. On an
    /// out-of-bounds range the implementation may return
    /// `None` (treated as "not available sync" by the
    /// caller, which then either falls back to the async
    /// `range` or surfaces an `OutOfBounds` error itself).
    ///
    /// The default impl returns `None`; in-memory and warm-
    /// cache sources override.
    fn try_get_range_sync(&self, _start: u64, _len: u64) -> Option<Bytes> {
        None
    }

    /// Start reading each of `ranges` into memory in the background, for ranges
    /// the caller reads soon. Only a source over a local file acts on it, and
    /// only for bytes already on that file; it never downloads.
    fn will_need(&self, _ranges: &[Range<u64>]) {}

    /// Whether `[start, start + len)` can be read without a download (in
    /// memory, mapped, or held by a cache). It's only a question, so a cache
    /// doesn't count it as a read. Defaults to [`Self::try_get_range_sync`].
    fn is_local(&self, start: u64, len: u64) -> bool {
        self.try_get_range_sync(start, len).is_some()
    }

    /// Whether no byte of `[start, start + len)` is local or being downloaded
    /// by another read, so a read of it downloads all of it in one go. Like
    /// [`Self::is_local`] it's only a question. Only a cache that tracks its
    /// blocks can tell; the default says no.
    fn is_untouched(&self, _start: u64, _len: u64) -> bool {
        false
    }

    /// [`Self::range`] for bytes downloaded ahead of the reader. A cache that
    /// tracks which way reads move doesn't count it, since the reader's next
    /// reads come from behind it. Defaults to [`Self::range`].
    async fn range_ahead(&self, start: u64, len: u64) -> Result<Bytes, LazyByteSourceError> {
        self.range(start, len).await
    }

    /// [`Self::range`] for a caller that knows exactly which bytes it needs:
    /// a cache that grows a short miss into a wider window, for the reads
    /// that usually follow it, fetches just these bytes instead. Defaults to
    /// [`Self::range`].
    async fn range_exact(&self, start: u64, len: u64) -> Result<Bytes, LazyByteSourceError> {
        self.range(start, len).await
    }

    /// [`Self::range_exact`] for a caller the cache has no room for: bytes the
    /// cache holds come from it, the rest is fetched and not kept. Defaults to
    /// [`Self::range_exact`].
    async fn range_uncached(&self, start: u64, len: u64) -> Result<Bytes, LazyByteSourceError> {
        self.range_exact(start, len).await
    }

    /// Count `[start, start + len)` as read, for a reader served those bytes
    /// from what it downloaded ahead, so a cache that tracks which way reads
    /// move still follows it. Downloads nothing. Does nothing by default.
    fn note_read(&self, _start: u64, _len: u64) {}

    /// How the cache in front of the object sizes a miss's download, so a
    /// caller reading ahead can keep clear of other reads' downloads. `None`
    /// (the default) when nothing caches the object.
    fn cache_blocks(&self) -> Option<CacheBlocks> {
        None
    }

    /// Reserve room in the cache for `bytes` downloaded ahead of reads, held
    /// until the download ends. `None` when there's no room now: the cache
    /// would drop the download, and a later read would download it again.
    /// Always room (the default) when nothing caches the object.
    fn cache_room_ahead(&self, _bytes: u64) -> Option<CacheRoom> {
        Some(Box::new(()))
    }

    /// Push the buffers this source keeps in memory to serve reads, and those
    /// of the sources it reads through. Several sources may push slices of
    /// one buffer; [`held_buffer_bytes`] counts each byte once. Default:
    /// none, for a source that keeps nothing or whose bytes are the file
    /// itself.
    fn held_buffers(&self, _out: &mut Vec<Bytes>) {}

    /// Push the lookup tables this source keeps beside its buffers, and
    /// those of the sources it reads through, each as its address and heap
    /// bytes, so [`held_table_bytes`] counts a table reached twice once.
    /// Default: none.
    fn held_tables(&self, _out: &mut Vec<(usize, usize)>) {}

    /// Tail-fetch path: — fetch the last `len` bytes of the
    /// backing object AND surface the total object size.
    ///
    /// Lets the cold-open path (parquet footer, format
    /// trailer parsing) skip the upfront `head()` round-trip
    /// it would otherwise need to learn `size` before issuing
    /// a tail-relative range GET. Implementations backed by
    /// object stores should override to issue a native
    /// `bytes=-len` suffix range; implementations that
    /// already know their size return it trivially via the
    /// default impl below.
    ///
    /// Default impl: read `size()`, error if zero (the source
    /// genuinely doesn't know its size and hasn't been
    /// overridden to handle that case), else clamp `len` and
    /// fall through to `range(size - len, len)`.
    ///
    /// Returns `(bytes, total_size)`. `bytes.len() == len`
    /// when the object is at least `len` bytes; otherwise
    /// the returned slice covers the entire object and
    /// `total_size == bytes.len()`.
    async fn tail(&self, len: u64) -> Result<(Bytes, u64), LazyByteSourceError> {
        let size = self.size();
        if size == 0 {
            return Err(LazyByteSourceError::OutOfBounds {
                start: 0,
                len,
                size: 0,
            });
        }
        let len = len.min(size);
        let bytes = self.range(size - len, len).await?;
        Ok((bytes, size))
    }
}

/// Errors surfaced by [`LazyByteSource`] implementations.
#[derive(Debug, thiserror::Error)]
pub enum LazyByteSourceError {
    /// Underlying storage / network failure.
    /// `#[from]`-convertible from
    /// [`crate::storage::StorageError`] so impls backed by
    /// the storage layer (range-fetch over an object store,
    /// LocalFS) propagate the typed error directly instead
    /// of stringifying it.
    #[error("lazy source storage: {0}")]
    Storage(#[from] crate::storage::StorageError),

    /// Caller requested a range outside `size()`.
    #[error("range out of bounds: start={start} len={len} size={size}")]
    OutOfBounds { start: u64, len: u64, size: u64 },

    /// The backing storage returned fewer bytes than the
    /// requested range without erroring (a clamped/partial
    /// range, e.g. an object_store GET that hit a truncated
    /// body or an object shorter than the cached size). The
    /// [`LazyByteSource::range`] contract requires the returned
    /// bytes to equal `full_object[start..start + len]`, so a
    /// read that cannot be completed surfaces here rather than
    /// being handed up truncated — a short buffer otherwise
    /// panics deep in a sub-reader's slice math.
    #[error("short read: start={start} requested={requested} got={got}")]
    ShortRead {
        start: u64,
        requested: u64,
        got: u64,
    },
}

impl LazyByteSourceError {
    /// The same failure again, for another caller it ends ([`StorageError::duplicate`]).
    ///
    /// [`StorageError::duplicate`]: crate::storage::StorageError::duplicate
    pub(crate) fn duplicate(&self) -> Self {
        match self {
            LazyByteSourceError::Storage(e) => LazyByteSourceError::Storage(e.duplicate()),
            &LazyByteSourceError::OutOfBounds { start, len, size } => {
                LazyByteSourceError::OutOfBounds { start, len, size }
            }
            &LazyByteSourceError::ShortRead {
                start,
                requested,
                got,
            } => LazyByteSourceError::ShortRead {
                start,
                requested,
                got,
            },
        }
    }
}

/// Backing for source-aware superfile sub-readers.
///
/// `InMemory` is the eager path: callers already hold the complete
/// subsection and every access is a zero-copy [`Bytes::slice`].
/// `Lazy` is a range-fetching source: mmap, object storage, or a
/// foreground cold-fetch subscriber.
#[derive(Clone)]
pub(crate) enum Source {
    InMemory(Bytes),
    Lazy(Arc<dyn LazyByteSource>),
}

/// Plan for fetching nearby byte ranges as fewer contiguous spans and slicing
/// the original ranges back out in caller order.
///
/// The caller supplies domain-specific overfetch limits. This keeps the
/// request-count optimization shared between vector cluster blocks and FTS
/// posting lists without forcing either subsystem's cost policy on the other.
pub(crate) struct RangeCoalescePlan {
    fetch_ranges: Vec<Range<usize>>,
    /// Per original range: `(fetch_range_index, offset, length)`.
    scatter: Vec<(usize, usize, usize)>,
}

impl RangeCoalescePlan {
    pub(crate) fn new(ranges: &[Range<usize>], max_gap: usize, max_overfetch: usize) -> Self {
        let mut sorted: Vec<(usize, Range<usize>)> = ranges.iter().cloned().enumerate().collect();
        sorted.sort_unstable_by_key(|(_, range)| (range.start, range.end));

        // (merged range, requested payload bytes, original members)
        let mut groups: Vec<(Range<usize>, usize, Vec<(usize, Range<usize>)>)> = Vec::new();
        for (index, range) in sorted {
            if let Some((merged, payload_bytes, members)) = groups.last_mut() {
                let gap = range.start.saturating_sub(merged.end);
                let merged_end = merged.end.max(range.end);
                let new_payload_bytes = *payload_bytes + range.len();
                let overfetch = (merged_end - merged.start).saturating_sub(new_payload_bytes);
                if range.start <= merged.end || (gap <= max_gap && overfetch <= max_overfetch) {
                    merged.end = merged_end;
                    *payload_bytes = new_payload_bytes;
                    members.push((index, range));
                    continue;
                }
            }
            groups.push((range.clone(), range.len(), vec![(index, range)]));
        }

        let fetch_ranges = groups.iter().map(|(range, _, _)| range.clone()).collect();
        let mut scatter = vec![(0, 0, 0); ranges.len()];
        for (fetch_index, (merged, _, members)) in groups.iter().enumerate() {
            for (original_index, range) in members {
                scatter[*original_index] = (fetch_index, range.start - merged.start, range.len());
            }
        }
        Self {
            fetch_ranges,
            scatter,
        }
    }

    pub(crate) fn fetch_ranges(&self) -> &[Range<usize>] {
        &self.fetch_ranges
    }

    /// For each fetch range, the original ranges it serves: each one's index
    /// and where it sits in the fetched bytes.
    pub(crate) fn members(&self) -> Vec<Vec<(usize, Range<usize>)>> {
        let mut members = vec![Vec::new(); self.fetch_ranges.len()];
        for (index, &(fetch_index, offset, len)) in self.scatter.iter().enumerate() {
            members[fetch_index].push((index, offset..offset + len));
        }
        members
    }

    pub(crate) fn restore(&self, fetched: &[Bytes]) -> Vec<Bytes> {
        self.scatter
            .iter()
            .map(|&(fetch_index, offset, len)| fetched[fetch_index].slice(offset..offset + len))
            .collect()
    }
}

impl fmt::Debug for Source {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InMemory(b) => f.debug_tuple("InMemory").field(&b.len()).finish(),
            Self::Lazy(_) => f.debug_struct("Lazy").finish_non_exhaustive(),
        }
    }
}

impl Source {
    /// [`LazyByteSource::held_buffers`] of a lazy source. An in-memory one
    /// is the file's own bytes, so it pushes nothing.
    pub(crate) fn held_buffers(&self, out: &mut Vec<Bytes>) {
        if let Self::Lazy(source) = self {
            source.held_buffers(out);
        }
    }

    /// [`LazyByteSource::held_tables`] of a lazy source.
    pub(crate) fn held_tables(&self, out: &mut Vec<(usize, usize)>) {
        if let Self::Lazy(source) = self {
            source.held_tables(out);
        }
    }

    /// Total backing size in bytes.
    pub(crate) fn len(&self) -> usize {
        match self {
            Self::InMemory(b) => b.len(),
            Self::Lazy(s) => s.size() as usize,
        }
    }

    /// Best-effort sync fetch. Always succeeds for in-bounds
    /// `InMemory` ranges; `Lazy` sources may return `Some` for
    /// already-resident ranges.
    pub fn try_get_range_sync(&self, range: Range<usize>) -> Option<Bytes> {
        let start = range.start as u64;
        let len = range.len() as u64;
        match self {
            Self::InMemory(b) => {
                if range.end > b.len() {
                    return None;
                }
                Some(b.slice(range))
            }
            Self::Lazy(s) => s.try_get_range_sync(start, len),
        }
    }

    /// Sync range fetch with an internal async bridge for cold lazy
    /// misses. Hot in-memory and mmap-backed paths resolve through
    /// [`Self::try_get_range_sync`] and do not enter a runtime.
    pub fn get_range(&self, range: Range<usize>) -> Result<Bytes, LazyByteSourceError> {
        if let Some(bytes) = self.try_get_range_sync(range.clone()) {
            return Ok(bytes);
        }
        let Self::Lazy(s) = self else {
            return Err(LazyByteSourceError::OutOfBounds {
                start: range.start as u64,
                len: range.len() as u64,
                size: self.len() as u64,
            });
        };
        let start = range.start as u64;
        let len = range.len() as u64;
        // All three runtime contexts (multi-thread worker, rayon
        // reader-pool thread with no ambient runtime, or a
        // `current_thread` test runtime) are handled by the shared
        // bridge in `runtime_bridge`. Clone the `Arc` into the future
        // so it is `Send + 'static`.
        let src = Arc::clone(s);
        bridge_sync_to_async_send(async move { src.range(start, len).await })
    }

    /// Concurrent multi-range fetch. Sync-resident ranges are served
    /// immediately; cold lazy misses are dispatched under one async
    /// bridge and returned in input order.
    pub fn get_ranges_parallel(
        &self,
        ranges: &[Range<usize>],
    ) -> Result<Vec<Bytes>, LazyByteSourceError> {
        if ranges.is_empty() {
            return Ok(Vec::new());
        }

        let mut out: Vec<Option<Bytes>> = Vec::with_capacity(ranges.len());
        let mut pending: Vec<(usize, u64, u64)> = Vec::new();
        for (i, r) in ranges.iter().enumerate() {
            if let Some(b) = self.try_get_range_sync(r.clone()) {
                out.push(Some(b));
                continue;
            }
            if !matches!(self, Self::Lazy(_)) {
                return Err(LazyByteSourceError::OutOfBounds {
                    start: r.start as u64,
                    len: r.len() as u64,
                    size: self.len() as u64,
                });
            }
            pending.push((i, r.start as u64, r.len() as u64));
            out.push(None);
        }

        if !pending.is_empty() {
            let Self::Lazy(s) = self else {
                unreachable!("pending non-empty implies Source::Lazy");
            };
            let src = Arc::clone(s);
            let order: Vec<usize> = pending.iter().map(|(i, _, _)| *i).collect();
            let fut = async move {
                let futs = pending
                    .into_iter()
                    .map(|(_i, start, len)| {
                        let s = Arc::clone(&src);
                        async move { s.range(start, len).await }
                    })
                    .collect::<Vec<_>>();
                try_join_all(futs).await
            };
            // Shared bridge handles every runtime context; the future
            // owns its `Arc` clones so it is `Send + 'static`.
            let bytes: Vec<Bytes> = bridge_sync_to_async_send(fut)?;
            for (slot, b) in order.into_iter().zip(bytes) {
                out[slot] = Some(b);
            }
        }

        Ok(out
            .into_iter()
            .map(|b| b.expect("every slot filled by sync or async path"))
            .collect())
    }

    /// Async single-range fetch. Sync-resident ranges (in-memory,
    /// warm mmap, in-process cache hits) resolve with zero I/O;
    /// cold `Lazy` misses `await` the source's async `range`
    /// directly on the caller's runtime — no `block_on`, no
    /// throwaway runtime, so the object-store client's reqwest
    /// connections stay on the runtime that owns them.
    pub async fn range_async(&self, range: Range<usize>) -> Result<Bytes, LazyByteSourceError> {
        match self.resident_or_lazy(&range)? {
            Fetch::Resident(bytes) => Ok(bytes),
            Fetch::Lazy(s) => s.range(range.start as u64, range.len() as u64).await,
        }
    }

    /// `range` when it is resident, else the lazy source to fetch it from;
    /// out of bounds for an in-memory source that does not hold it.
    fn resident_or_lazy(&self, range: &Range<usize>) -> Result<Fetch<'_>, LazyByteSourceError> {
        if let Some(bytes) = self.try_get_range_sync(range.clone()) {
            return Ok(Fetch::Resident(bytes));
        }
        match self {
            Self::Lazy(s) => Ok(Fetch::Lazy(s)),
            _ => Err(LazyByteSourceError::OutOfBounds {
                start: range.start as u64,
                len: range.len() as u64,
                size: self.len() as u64,
            }),
        }
    }

    /// [`Self::range_async`] for exactly `range`: a cache in front of a lazy
    /// source fetches just these bytes on a miss rather than a wider window
    /// (see [`LazyByteSource::range_exact`]).
    pub async fn range_exact_async(
        &self,
        range: Range<usize>,
    ) -> Result<Bytes, LazyByteSourceError> {
        match self.resident_or_lazy(&range)? {
            Fetch::Resident(bytes) => Ok(bytes),
            Fetch::Lazy(s) => s.range_exact(range.start as u64, range.len() as u64).await,
        }
    }

    /// [`Self::range_exact_async`] through [`LazyByteSource::range_uncached`].
    pub async fn range_uncached_async(
        &self,
        range: Range<usize>,
    ) -> Result<Bytes, LazyByteSourceError> {
        match self.resident_or_lazy(&range)? {
            Fetch::Resident(bytes) => Ok(bytes),
            Fetch::Lazy(s) => {
                s.range_uncached(range.start as u64, range.len() as u64)
                    .await
            }
        }
    }

    /// Async concurrent multi-range fetch. Sync-resident ranges are
    /// served immediately; cold `Lazy` misses are dispatched as one
    /// `try_join_all` batch and `await`ed on the caller's runtime.
    /// Returns bytes in input order. This is the async sibling of
    /// [`Self::get_ranges_parallel`] and carries the same ordering
    /// and bounds-check contract without the sync→async bridge.
    pub async fn get_ranges_parallel_async(
        &self,
        ranges: &[Range<usize>],
    ) -> Result<Vec<Bytes>, LazyByteSourceError> {
        if ranges.is_empty() {
            return Ok(Vec::new());
        }
        let mut out: Vec<Option<Bytes>> = Vec::with_capacity(ranges.len());
        let mut pending: Vec<(usize, u64, u64)> = Vec::new();
        for (i, r) in ranges.iter().enumerate() {
            if let Some(b) = self.try_get_range_sync(r.clone()) {
                out.push(Some(b));
                continue;
            }
            if !matches!(self, Self::Lazy(_)) {
                return Err(LazyByteSourceError::OutOfBounds {
                    start: r.start as u64,
                    len: r.len() as u64,
                    size: self.len() as u64,
                });
            }
            pending.push((i, r.start as u64, r.len() as u64));
            out.push(None);
        }

        if !pending.is_empty() {
            let Self::Lazy(s) = self else {
                unreachable!("pending non-empty implies Source::Lazy");
            };
            let order: Vec<usize> = pending.iter().map(|(i, _, _)| *i).collect();
            let futs = pending
                .into_iter()
                .map(|(_i, start, len)| {
                    let s = Arc::clone(s);
                    async move { s.range(start, len).await }
                })
                .collect::<Vec<_>>();
            let bytes = try_join_all(futs).await?;
            for (slot, b) in order.into_iter().zip(bytes) {
                out[slot] = Some(b);
            }
        }

        Ok(out
            .into_iter()
            .map(|b| b.expect("every slot filled by sync or async path"))
            .collect())
    }

    /// `range`, fetched as contiguous parts of at most `part_bytes` at once and joined in order:
    /// for a read on a query's critical path, which one request would stream over one
    /// connection, so it arrives in the time of a part rather than of the whole. A range the
    /// source holds, or one no larger than a part, is one read.
    pub async fn range_in_parts_async(
        &self,
        range: Range<usize>,
        part_bytes: usize,
    ) -> Result<Bytes, LazyByteSourceError> {
        if range.len() <= part_bytes.max(1) || self.try_get_range_sync(range.clone()).is_some() {
            return self.range_async(range).await;
        }
        let parts: Vec<Range<usize>> = range
            .clone()
            .step_by(part_bytes)
            .map(|start| start..(start + part_bytes).min(range.end))
            .collect();
        let fetched = self.get_ranges_parallel_async(&parts).await?;
        let mut joined = BytesMut::with_capacity(range.len());
        for part in fetched {
            joined.extend_from_slice(&part);
        }
        Ok(joined.freeze())
    }
}

/// In-memory `LazyByteSource` adapter — useful for tests and
/// for callers that already have the full superfile bytes.
#[derive(Debug, Clone)]
pub struct BytesLazyByteSource {
    bytes: Bytes,
}

impl BytesLazyByteSource {
    pub fn new(bytes: Bytes) -> Self {
        Self { bytes }
    }
}

#[async_trait]
impl LazyByteSource for BytesLazyByteSource {
    fn size(&self) -> u64 {
        self.bytes.len() as u64
    }

    async fn range(&self, start: u64, len: u64) -> Result<Bytes, LazyByteSourceError> {
        let total = self.bytes.len() as u64;
        if start.saturating_add(len) > total {
            return Err(LazyByteSourceError::OutOfBounds {
                start,
                len,
                size: total,
            });
        }
        let s = start as usize;
        let e = s + len as usize;
        Ok(self.bytes.slice(s..e))
    }

    /// In-memory bytes are always available without I/O.
    /// Returns a zero-copy `Bytes::slice` of the backing
    /// buffer (atomic refcount bump only, no allocation).
    /// `None` on out-of-bounds — the caller falls back to
    /// `range` for a typed error if it cares.
    fn try_get_range_sync(&self, start: u64, len: u64) -> Option<Bytes> {
        let total = self.bytes.len() as u64;
        if start.saturating_add(len) > total {
            return None;
        }
        let s = start as usize;
        let e = s + len as usize;
        Some(self.bytes.slice(s..e))
    }
}

/// Lazy sub-range path: — sub-range view onto another [`LazyByteSource`].
///
/// `SuperfileReader::open_lazy` uses this to hand a sub-region
/// of the outer superfile (the vector subsection, the FTS
/// subsection) through to the inner readers without each
/// inner reader having to do absolute-offset arithmetic.
///
/// Every `range(start, len)` on the sub-source translates to
/// `inner.range(offset + start, len)`. `size()` is the
/// sub-region length (`len`), not the inner source's total.
/// `try_get_range_sync` shifts the offset the same way and
/// passes through to the inner.
///
/// Bounds: out-of-bounds requests (start + len > self.size())
/// surface as `OutOfBounds` errors with `size = self.size`,
/// not the inner's larger size — keeps caller-visible errors
/// scoped to the slice the caller actually sees.
pub(crate) struct LazySubSource {
    inner: Arc<dyn LazyByteSource>,
    /// Absolute offset of the sub-region's start inside the
    /// inner source.
    offset: u64,
    /// Length of the sub-region.
    len: u64,
}

/// Where a [`Source`] read comes from: bytes already resident, or the lazy
/// source to fetch them from.
enum Fetch<'a> {
    Resident(Bytes),
    Lazy(&'a Arc<dyn LazyByteSource>),
}

impl LazySubSource {
    pub fn new(inner: Arc<dyn LazyByteSource>, offset: u64, len: u64) -> Self {
        debug_assert!(offset + len <= inner.size(), "sub-source overruns inner");
        Self { inner, offset, len }
    }

    /// Where `[start, start + len)` of this sub-source starts in `inner`, or
    /// out of bounds when it runs past the sub-source.
    fn inner_offset(&self, start: u64, len: u64) -> Result<u64, LazyByteSourceError> {
        if start.saturating_add(len) > self.len {
            return Err(LazyByteSourceError::OutOfBounds {
                start,
                len,
                size: self.len,
            });
        }
        Ok(self.offset + start)
    }
}

impl fmt::Debug for LazySubSource {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LazySubSource")
            .field("offset", &self.offset)
            .field("len", &self.len)
            .finish()
    }
}

#[async_trait]
impl LazyByteSource for LazySubSource {
    fn size(&self) -> u64 {
        self.len
    }

    async fn range(&self, start: u64, len: u64) -> Result<Bytes, LazyByteSourceError> {
        self.inner.range(self.inner_offset(start, len)?, len).await
    }

    async fn range_exact(&self, start: u64, len: u64) -> Result<Bytes, LazyByteSourceError> {
        self.inner
            .range_exact(self.inner_offset(start, len)?, len)
            .await
    }

    async fn range_uncached(&self, start: u64, len: u64) -> Result<Bytes, LazyByteSourceError> {
        self.inner
            .range_uncached(self.inner_offset(start, len)?, len)
            .await
    }

    fn try_get_range_sync(&self, start: u64, len: u64) -> Option<Bytes> {
        if start.saturating_add(len) > self.len {
            return None;
        }
        self.inner.try_get_range_sync(self.offset + start, len)
    }

    fn will_need(&self, ranges: &[Range<u64>]) {
        let shifted: Vec<Range<u64>> = ranges
            .iter()
            .filter(|r| r.end <= self.len)
            .map(|r| self.offset + r.start..self.offset + r.end)
            .collect();
        self.inner.will_need(&shifted);
    }

    fn is_local(&self, start: u64, len: u64) -> bool {
        start.saturating_add(len) <= self.len && self.inner.is_local(self.offset + start, len)
    }

    fn is_untouched(&self, start: u64, len: u64) -> bool {
        start.saturating_add(len) <= self.len && self.inner.is_untouched(self.offset + start, len)
    }

    fn note_read(&self, start: u64, len: u64) {
        if start.saturating_add(len) <= self.len {
            self.inner.note_read(self.offset + start, len);
        }
    }

    fn held_buffers(&self, out: &mut Vec<Bytes>) {
        self.inner.held_buffers(out);
    }

    fn held_tables(&self, out: &mut Vec<(usize, usize)>) {
        self.inner.held_tables(out);
    }
}

/// Prefetched overlay: — overlay that serves pre-fetched byte ranges
/// from memory and falls through to an underlying
/// [`LazyByteSource`] on miss.
///
/// `VectorReader::open_lazy` uses this to install the open-time
/// range fetches it issues against the underlying source (a
/// multi-cell blob adds two per cell), then hands the overlay
/// to `open_with_source`. Every
/// per-region read inside `open_with_source` (sub-header,
/// codec_meta, etc.) lives inside one of the installed ranges
/// and resolves zero-copy via [`Self::try_get_range_sync`] —
/// no extra GETs against the underlying source.
///
/// Concurrency: `install` is non-mutating (`&self`) and uses
/// an interior `Vec` to allow staged construction during
/// `open_lazy`, then the overlay is wrapped in `Arc` and
/// shared by every subsequent read. The Vec is read-only after
/// the open completes, so the racy-read-during-install pattern
/// the lazy open path actually uses is single-threaded.
pub(crate) struct PrefetchedSource {
    inner: Arc<dyn LazyByteSource>,
    /// (absolute_start, bytes). One entry per pre-fetched
    /// range. Lookup walks the vec linearly.
    prefetched: Vec<(u64, Bytes)>,
}

impl PrefetchedSource {
    pub fn new(inner: Arc<dyn LazyByteSource>) -> Self {
        Self {
            inner,
            prefetched: Vec::new(),
        }
    }

    /// Install a pre-fetched range. `start` is the absolute
    /// offset into the backing object; `bytes.len()` is the
    /// range length. Subsequent `try_get_range_sync` /
    /// `range` requests for any sub-range of
    /// `[start..start + bytes.len())` resolve from this
    /// buffer without touching the underlying source.
    pub fn install(&mut self, start: u64, bytes: Bytes) {
        self.prefetched.push((start, bytes));
    }

    /// Lookup helper — returns a zero-copy slice if any
    /// installed range covers the request.
    fn lookup(&self, start: u64, len: u64) -> Option<Bytes> {
        let req_end = start.checked_add(len)?;
        for (p_start, p_bytes) in &self.prefetched {
            let p_end = *p_start + p_bytes.len() as u64;
            if *p_start <= start && req_end <= p_end {
                let offset = (start - *p_start) as usize;
                return Some(p_bytes.slice(offset..offset + len as usize));
            }
        }
        None
    }
}

impl fmt::Debug for PrefetchedSource {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PrefetchedSource")
            .field("size", &self.inner.size())
            .field("prefetched_count", &self.prefetched.len())
            .field(
                "prefetched_bytes",
                &self.prefetched.iter().map(|(_, b)| b.len()).sum::<usize>(),
            )
            .finish()
    }
}

#[async_trait]
impl LazyByteSource for PrefetchedSource {
    fn size(&self) -> u64 {
        self.inner.size()
    }

    async fn range(&self, start: u64, len: u64) -> Result<Bytes, LazyByteSourceError> {
        if let Some(b) = self.lookup(start, len) {
            return Ok(b);
        }
        self.inner.range(start, len).await
    }

    fn try_get_range_sync(&self, start: u64, len: u64) -> Option<Bytes> {
        if let Some(b) = self.lookup(start, len) {
            return Some(b);
        }
        self.inner.try_get_range_sync(start, len)
    }

    fn will_need(&self, ranges: &[Range<u64>]) {
        let unheld: Vec<Range<u64>> = ranges
            .iter()
            .filter(|r| self.lookup(r.start, r.end - r.start).is_none())
            .cloned()
            .collect();
        self.inner.will_need(&unheld);
    }

    fn is_local(&self, start: u64, len: u64) -> bool {
        self.lookup(start, len).is_some() || self.inner.is_local(start, len)
    }

    fn is_untouched(&self, start: u64, len: u64) -> bool {
        self.lookup(start, len).is_none() && self.inner.is_untouched(start, len)
    }

    async fn range_ahead(&self, start: u64, len: u64) -> Result<Bytes, LazyByteSourceError> {
        if let Some(b) = self.lookup(start, len) {
            return Ok(b);
        }
        self.inner.range_ahead(start, len).await
    }

    async fn range_exact(&self, start: u64, len: u64) -> Result<Bytes, LazyByteSourceError> {
        if let Some(b) = self.lookup(start, len) {
            return Ok(b);
        }
        self.inner.range_exact(start, len).await
    }

    async fn range_uncached(&self, start: u64, len: u64) -> Result<Bytes, LazyByteSourceError> {
        if let Some(b) = self.lookup(start, len) {
            return Ok(b);
        }
        self.inner.range_uncached(start, len).await
    }

    fn note_read(&self, start: u64, len: u64) {
        self.inner.note_read(start, len);
    }

    fn cache_blocks(&self) -> Option<CacheBlocks> {
        self.inner.cache_blocks()
    }

    fn cache_room_ahead(&self, bytes: u64) -> Option<CacheRoom> {
        self.inner.cache_room_ahead(bytes)
    }

    fn held_buffers(&self, out: &mut Vec<Bytes>) {
        out.extend(self.prefetched.iter().map(|(_, bytes)| bytes.clone()));
        self.inner.held_buffers(out);
    }

    fn held_tables(&self, out: &mut Vec<(usize, usize)>) {
        out.push((
            self.prefetched.as_ptr() as usize,
            self.prefetched.capacity() * size_of::<(u64, Bytes)>(),
        ));
        self.inner.held_tables(out);
    }
}

/// The strong and weak counts an `Arc` allocation carries ahead of its value.
pub(crate) const ARC_COUNTS_BYTES: usize = 2 * size_of::<usize>();

/// The bytes `buffers` cover in memory, counting a byte several of them
/// share once: an overlay a sub-reader builds over its parent's often holds
/// slices of the parent's buffers. A slice keeps its whole allocation alive
/// but counts only its own length.
pub(crate) fn held_buffer_bytes(buffers: &mut [Bytes]) -> usize {
    buffers.sort_unstable_by_key(|bytes| bytes.as_ptr() as usize);
    let mut held = 0;
    let mut covered_to = 0usize;
    for bytes in buffers.iter().filter(|bytes| !bytes.is_empty()) {
        let start = bytes.as_ptr() as usize;
        let end = start + bytes.len();
        held += end.saturating_sub(start.max(covered_to));
        covered_to = covered_to.max(end);
    }
    held
}

/// The heap bytes of `tables` (address, bytes), counting a table several
/// sources reach once.
pub(crate) fn held_table_bytes(tables: &mut Vec<(usize, usize)>) -> usize {
    tables.sort_unstable();
    tables.dedup();
    tables.iter().map(|&(_, bytes)| bytes).sum()
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};

    use super::*;

    /// Bytes of the parts test's source, and the part size it reads them in.
    const PARTS_SOURCE_BYTES: usize = 10_000;
    const PARTS_PART_BYTES: usize = 3_000;

    /// A lazy source over bytes that counts the reads that reach it.
    #[derive(Debug)]
    struct ReadCountingSource {
        inner: BytesLazyByteSource,
        reads: AtomicUsize,
    }

    #[async_trait]
    impl LazyByteSource for ReadCountingSource {
        fn size(&self) -> u64 {
            self.inner.size()
        }
        async fn range(&self, start: u64, len: u64) -> Result<Bytes, LazyByteSourceError> {
            self.reads.fetch_add(1, AtomicOrdering::SeqCst);
            self.inner.range(start, len).await
        }
        fn try_get_range_sync(&self, _: u64, _: u64) -> Option<Bytes> {
            None
        }
    }

    /// A range read in parts is the range's bytes, in one read per part; one no larger than a
    /// part is one read, and so is a range an in-memory source holds.
    #[tokio::test]
    async fn a_range_read_in_parts_is_its_bytes_in_one_read_per_part() {
        // A lazy source of PARTS_SOURCE_BYTES distinct-ish bytes that counts its reads:
        //  - 1..9_001 in parts of PARTS_PART_BYTES is those bytes, in three reads;
        //  - 0..PARTS_PART_BYTES is one read;
        //  - an in-memory source answers a range of many parts whole.
        // This test pins the split and the join of a read in parts.
        let payload = Bytes::from(
            (0..PARTS_SOURCE_BYTES)
                .map(|i| (i % 251) as u8)
                .collect::<Vec<_>>(),
        );
        let counting = Arc::new(ReadCountingSource {
            inner: BytesLazyByteSource::new(payload.clone()),
            reads: AtomicUsize::new(0),
        });
        let source = Source::Lazy(Arc::clone(&counting) as Arc<dyn LazyByteSource>);
        let range = 1..9_001;
        let read = source
            .range_in_parts_async(range.clone(), PARTS_PART_BYTES)
            .await
            .expect("read");
        assert_eq!(read, payload.slice(range));
        assert_eq!(counting.reads.load(AtomicOrdering::SeqCst), 3);

        let before = counting.reads.load(AtomicOrdering::SeqCst);
        let one = source
            .range_in_parts_async(0..PARTS_PART_BYTES, PARTS_PART_BYTES)
            .await
            .expect("read");
        assert_eq!(one, payload.slice(0..PARTS_PART_BYTES));
        assert_eq!(counting.reads.load(AtomicOrdering::SeqCst), before + 1);

        let resident = Source::InMemory(payload.clone());
        let whole = resident
            .range_in_parts_async(0..PARTS_SOURCE_BYTES, PARTS_PART_BYTES)
            .await
            .expect("read");
        assert_eq!(whole, payload);
    }

    /// Ranges in any order, overlapping, repeated and far apart.
    ///  - each range's piece from `members` is the bytes `restore` gives it.
    /// This test pins `members` to `restore` for every shape of plan.
    #[test]
    fn members_cut_each_range_where_restore_does() {
        let file = Bytes::from((0..=255u8).cycle().take(4096).collect::<Vec<u8>>());
        let ranges = [100..200, 0..50, 150..300, 100..200, 3000..3100, 40..60];
        let plan = RangeCoalescePlan::new(&ranges, 64, 64);
        let fetched: Vec<Bytes> = plan
            .fetch_ranges()
            .iter()
            .map(|r| file.slice(r.clone()))
            .collect();
        let restored = plan.restore(&fetched);
        let mut seen = vec![false; ranges.len()];
        for (members, bytes) in plan.members().into_iter().zip(&fetched) {
            for (i, piece) in members {
                assert_eq!(bytes.slice(piece), restored[i], "range {i}");
                seen[i] = true;
            }
        }
        assert!(seen.iter().all(|&s| s), "every range is a member once");
    }

    /// Slices of one buffer count the bytes they cover between them once;
    /// a separate buffer counts on its own.
    #[test]
    fn held_buffer_bytes_counts_a_shared_byte_once() {
        let parent = Bytes::from(vec![7u8; 100]);
        let other = Bytes::from(vec![1u8; 10]);
        let mut buffers = vec![
            parent.slice(20..60),
            other.clone(),
            parent.slice(0..40),
            parent.slice(70..80),
            Bytes::new(),
        ];
        assert_eq!(held_buffer_bytes(&mut buffers), 60 + 10 + 10);
        let mut buffers = vec![parent.clone(), parent.slice(10..20)];
        assert_eq!(held_buffer_bytes(&mut buffers), 100);
    }

    /// An overlay keeps what was installed in it, and pushes what the source
    /// it reads through keeps; a sub-source pushes its parent's.
    #[test]
    fn an_overlay_pushes_what_it_keeps_and_its_parents() {
        let file: Arc<dyn LazyByteSource> =
            Arc::new(BytesLazyByteSource::new(Bytes::from(vec![0u8; 64])));
        let mut parent = PrefetchedSource::new(file);
        parent.install(48, Bytes::from(vec![1u8; 16]));
        let parent: Arc<dyn LazyByteSource> = Arc::new(parent);
        let mut child =
            PrefetchedSource::new(Arc::new(LazySubSource::new(Arc::clone(&parent), 32, 32)));
        child.install(0, Bytes::from(vec![2u8; 4]));
        let mut buffers = Vec::new();
        child.held_buffers(&mut buffers);
        assert_eq!(buffers.len(), 2, "its own and its parent's");
        assert_eq!(held_buffer_bytes(&mut buffers), 4 + 16);
        let mut tables = Vec::new();
        child.held_tables(&mut tables);
        assert_eq!(tables.len(), 2, "its table and its parent's");
        let both = tables.iter().map(|&(_, bytes)| bytes).sum::<usize>();
        assert!(both > 0, "a table with an entry holds heap");
        parent.held_tables(&mut tables);
        assert_eq!(
            held_table_bytes(&mut tables),
            both,
            "a table reached twice counts once"
        );
    }

    #[tokio::test]
    async fn bytes_lazy_source_size_and_range() {
        let payload = Bytes::from(vec![0u8, 1, 2, 3, 4, 5, 6, 7, 8, 9]);
        let src = BytesLazyByteSource::new(payload.clone());
        assert_eq!(src.size(), payload.len() as u64);

        let slice = src.range(2, 4).await.expect("range");
        assert_eq!(slice.as_ref(), &payload[2..6]);
    }

    #[tokio::test]
    async fn bytes_lazy_source_out_of_bounds_surfaces_typed_error() {
        let src = BytesLazyByteSource::new(Bytes::from(vec![0u8; 4]));
        let err = src
            .range(2, 100)
            .await
            .expect_err("must reject out-of-bounds");
        assert!(
            matches!(err, LazyByteSourceError::OutOfBounds { .. }),
            "expected OutOfBounds, got {err:?}"
        );
    }

    /// Sync access on `BytesLazyByteSource` must always
    /// succeed for in-bounds ranges (it's in-memory backed)
    /// and must return a zero-copy slice of the source's
    /// underlying buffer.
    #[test]
    fn bytes_lazy_source_try_get_range_sync_returns_zero_copy_slice() {
        let payload = Bytes::from(vec![10u8, 20, 30, 40, 50, 60, 70, 80]);
        let src = BytesLazyByteSource::new(payload.clone());
        let got = src
            .try_get_range_sync(2, 4)
            .expect("in-bounds sync must succeed");
        assert_eq!(got.as_ref(), &payload[2..6]);
        // Zero-copy: the returned Bytes shares the same
        // allocation as the source (Bytes::slice does a
        // refcount bump, never copies). Compare the raw
        // backing pointers to assert that — Bytes::as_ptr()
        // points at the slice's first byte, so for
        // `slice(2..6)` it lands at `payload.as_ptr() + 2`.
        let expected_ptr = unsafe { payload.as_ptr().add(2) };
        assert_eq!(got.as_ptr(), expected_ptr);
    }

    #[test]
    fn bytes_lazy_source_try_get_range_sync_returns_none_out_of_bounds() {
        let src = BytesLazyByteSource::new(Bytes::from(vec![0u8; 4]));
        assert!(src.try_get_range_sync(2, 100).is_none());
        assert!(src.try_get_range_sync(100, 0).is_none());
    }

    /// Prefetched overlay: — overlay serves an installed range
    /// zero-copy via `try_get_range_sync` without calling
    /// into the underlying source.
    #[tokio::test]
    async fn prefetched_source_serves_installed_range_zero_copy() {
        let payload = Bytes::from(vec![1u8, 2, 3, 4, 5, 6, 7, 8, 9, 10]);
        let inner = Arc::new(BytesLazyByteSource::new(payload.clone()));
        let mut overlay = PrefetchedSource::new(inner);
        let installed = payload.slice(2..7);
        overlay.install(2, installed.clone());

        let got = overlay
            .try_get_range_sync(3, 3)
            .expect("installed range covers (3..6)");
        assert_eq!(got.as_ref(), &payload[3..6]);

        let async_got = overlay.range(3, 3).await.expect("async path also serves");
        assert_eq!(async_got.as_ref(), &payload[3..6]);
    }

    /// Lazy sub-range path: — sub-source slices into a parent's range.
    /// `range(start, len)` resolves against the parent at
    /// `offset + start`; `size()` returns the slice length.
    #[tokio::test]
    async fn lazy_sub_source_translates_offsets_and_reports_slice_size() {
        let payload = Bytes::from((0u8..32).collect::<Vec<_>>());
        let inner: Arc<dyn LazyByteSource> = Arc::new(BytesLazyByteSource::new(payload.clone()));
        // Slice the middle 16 bytes (offset 8, len 16).
        let sub = LazySubSource::new(Arc::clone(&inner), 8, 16);
        assert_eq!(sub.size(), 16, "sub-source size must equal slice length");

        let got = sub.range(0, 4).await.expect("range(0..4) in slice");
        assert_eq!(got.as_ref(), &payload[8..12]);
        let got = sub.range(12, 4).await.expect("range(12..16) in slice");
        assert_eq!(got.as_ref(), &payload[20..24]);

        let sync_got = sub.try_get_range_sync(2, 6).expect("sync in slice");
        assert_eq!(sync_got.as_ref(), &payload[10..16]);
    }

    /// Lazy sub-range path: — out-of-bounds requests against a sub-source
    /// surface with the slice's `size`, not the inner's larger
    /// size — keeps the caller-visible error scoped to the slice
    /// the caller actually addressed.
    #[tokio::test]
    async fn lazy_sub_source_out_of_bounds_uses_slice_size_in_error() {
        let payload = Bytes::from(vec![0u8; 32]);
        let inner: Arc<dyn LazyByteSource> = Arc::new(BytesLazyByteSource::new(payload));
        let sub = LazySubSource::new(Arc::clone(&inner), 8, 16);
        let err = sub
            .range(10, 10)
            .await
            .expect_err("10+10 overruns the 16-byte slice");
        match err {
            LazyByteSourceError::OutOfBounds { start, len, size } => {
                assert_eq!(start, 10);
                assert_eq!(len, 10);
                assert_eq!(size, 16, "size must be the slice's, not the inner's");
            }
            other => panic!("expected OutOfBounds, got {other:?}"),
        }
        assert!(sub.try_get_range_sync(10, 10).is_none());
    }

    /// Prefetched overlay: — counting source confirms a range request
    /// that hits the overlay never reaches the underlying source.
    #[tokio::test]
    async fn prefetched_source_overlay_hit_skips_underlying_range_call() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        #[derive(Debug)]
        struct CountingSource {
            inner: BytesLazyByteSource,
            range_calls: AtomicUsize,
        }

        #[async_trait]
        impl LazyByteSource for CountingSource {
            fn size(&self) -> u64 {
                self.inner.size()
            }
            async fn range(&self, start: u64, len: u64) -> Result<Bytes, LazyByteSourceError> {
                self.range_calls.fetch_add(1, Ordering::SeqCst);
                self.inner.range(start, len).await
            }
            fn try_get_range_sync(&self, _: u64, _: u64) -> Option<Bytes> {
                None
            }
        }

        let payload = Bytes::from(vec![0u8, 1, 2, 3, 4, 5, 6, 7]);
        let counting = Arc::new(CountingSource {
            inner: BytesLazyByteSource::new(payload.clone()),
            range_calls: AtomicUsize::new(0),
        });
        let prefetched = counting.range(0, 4).await.expect("seed prefetch");
        assert_eq!(counting.range_calls.load(Ordering::SeqCst), 1);

        let mut overlay = PrefetchedSource::new(counting.clone());
        overlay.install(0, prefetched);

        let _ = overlay.range(1, 2).await.expect("overlay serves");
        let _ = overlay.range(0, 4).await.expect("overlay serves");
        assert_eq!(
            counting.range_calls.load(Ordering::SeqCst),
            1,
            "overlay hits must not bump the underlying range counter"
        );

        let _ = overlay.range(4, 4).await.expect("miss falls through");
        assert_eq!(
            counting.range_calls.load(Ordering::SeqCst),
            2,
            "an overlay miss must reach the underlying source exactly once"
        );
    }

    /// The `Debug` impls on `Source`, `LazySubSource`, and
    /// `PrefetchedSource` render without panicking and name their type.
    #[test]
    fn debug_impls_render_each_source_kind() {
        let payload = Bytes::from(vec![0u8; 16]);
        let in_mem = Source::InMemory(payload.clone());
        assert!(format!("{in_mem:?}").contains("InMemory"));

        let inner: Arc<dyn LazyByteSource> = Arc::new(BytesLazyByteSource::new(payload.clone()));
        let lazy = Source::Lazy(Arc::clone(&inner));
        assert!(format!("{lazy:?}").contains("Lazy"));

        let sub = LazySubSource::new(Arc::clone(&inner), 4, 8);
        assert!(format!("{sub:?}").contains("LazySubSource"));

        let mut overlay = PrefetchedSource::new(Arc::clone(&inner));
        overlay.install(0, payload.slice(0..4));
        assert!(format!("{overlay:?}").contains("PrefetchedSource"));
    }

    /// The `Source` enum's sync + async fetch surface: in-memory happy
    /// paths, the empty-range fast path, and the out-of-bounds error
    /// branches that the non-`Source` tests above never reach.
    #[tokio::test]
    async fn source_enum_fetch_surface_and_bounds() {
        let payload = Bytes::from((0u8..16).collect::<Vec<_>>());
        let src = Source::InMemory(payload.clone());
        assert_eq!(src.len(), 16);
        assert_eq!(
            src.try_get_range_sync(2..6)
                .expect("in-bounds sync")
                .as_ref(),
            &payload[2..6]
        );
        assert_eq!(
            src.get_range(0..4).expect("get_range").as_ref(),
            &payload[0..4]
        );

        // Out-of-bounds on an in-memory source surfaces a typed error
        // (no lazy fallback).
        assert!(matches!(
            src.get_range(8..100),
            Err(LazyByteSourceError::OutOfBounds { .. })
        ));

        // Multi-range: empty fast path, happy path, and OOB.
        assert!(src.get_ranges_parallel(&[]).expect("empty").is_empty());
        let got = src.get_ranges_parallel(&[0..2, 4..8]).expect("multi-range");
        assert_eq!(got.len(), 2);
        assert!(matches!(
            src.get_ranges_parallel(&[0..2, 8..100]),
            Err(LazyByteSourceError::OutOfBounds { .. })
        ));

        // Async siblings: happy, empty, and OOB.
        assert_eq!(
            src.range_async(4..8).await.expect("range_async").as_ref(),
            &payload[4..8]
        );
        assert!(matches!(
            src.range_async(8..100).await,
            Err(LazyByteSourceError::OutOfBounds { .. })
        ));
        assert!(
            src.get_ranges_parallel_async(&[])
                .await
                .expect("empty async")
                .is_empty()
        );
        assert!(matches!(
            src.get_ranges_parallel_async(&[0..2, 8..100]).await,
            Err(LazyByteSourceError::OutOfBounds { .. })
        ));
    }
}
