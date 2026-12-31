// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! Building a term index from per-superfile *contributions*.
//!
//! A contribution is one superfile's dictionary walked in key order: for
//! each `(column, term)` its `df`, its score bound and where its postings
//! sit. Contributions are spilled to files as they are produced, so the
//! build never holds more than one superfile's terms plus one slice in
//! memory, however many superfiles the table has: the maintenance pass
//! opens one reader at a time, writes its contribution, drops the reader,
//! and only then merges. The merge is a k-way heap over the sorted files.
//!
//! Slices are cut at term boundaries once the pending slice reaches its
//! target size, so every slice is one contiguous key range and a lookup
//! fetches exactly one.
//!
//! An index can also be rebuilt from its own layers
//! ([`merge_layers`]) rather than from the superfiles: a posting depends
//! only on its superfile, which never changes, so copying it out of an
//! existing layer gives exactly what walking the superfile again would.

use std::{
    cmp::{Ordering, Reverse},
    collections::{BTreeMap, BinaryHeap, HashMap, HashSet, VecDeque, btree_map::Entry},
    fmt,
    fs::{self, File},
    io::{self, BufReader, BufWriter, Read, Seek, SeekFrom, Write},
    mem,
    ops::Range,
    os::unix::fs::FileExt,
    path::{Path, PathBuf},
    sync::{
        Arc, LazyLock, Mutex, PoisonError,
        atomic::{AtomicBool, Ordering as AtomicOrdering},
    },
    time::Instant,
};

use async_trait::async_trait;
use bytes::Bytes;
use memmap2::Mmap;
use rayon::{ThreadPool, current_num_threads, prelude::*};
use tempfile::TempDir;
use tokio::{sync::mpsc::UnboundedSender, task::JoinHandle};
use tracing::debug;
use uuid::Uuid;

use super::{
    FOLD_CURSOR_BYTES, REMOTE_TIER_WINDOW_BYTES, REMOTE_TIER_WINDOW_MAX_BYTES, RemoteSlice,
    TermIndexError,
    format::{
        Layer, Location, Posting, Root, Run, Slice, SliceDictionary, SliceHeader, SliceRef,
        TierRef, encode_run, encode_slice, legacy_bound_as_key, push_checked_run, push_posting,
        read_posting,
    },
    level_head::{
        BucketMaxTf, HeadRef, KeyedEntry, LEVEL_GROWTH, LEVEL0_ENTRIES, LevelBlock, LevelRef,
        cut_head, decode_framed_block, decode_segment, encode_segment, framed_block_len,
        head_depth, head_order, level_ranges, push_framed_block,
    },
    tier::{
        BLOCK_ENTRIES, ColumnScoring, EncodedChunk, HeadGroup, SplicedBlock, TierChunk,
        TierChunkRef, TierEntry, encode_block, encode_spliced_chunk, encode_tier,
    },
};
use crate::{
    config::scratch_root,
    superfile::{
        error::BuildError,
        format::checksum::crc32c,
        fts::builder::{TermHeadFacts, TermHeadSink},
    },
    supertable::{manifest::part::ContentHash, schema::FieldId},
    utils::{
        terms::{DictEntry, TermBlockWriter},
        trace::{detail_span, record},
        varint::{CONTINUATION_BIT, push_head, push_varint, read_head, read_u64_varint},
    },
};

/// Target slice size. A smaller slice means a larger root; a larger one
/// means a larger block index for a lookup's first read, and a larger whole
/// read for prefix scans and background promotions.
pub(crate) const SLICE_TARGET_BYTES: usize = 8 * 1024 * 1024;

/// A tier of at most this many entries rides in its run instead of a
/// chunk: a few bytes against a chunk's fixed header, directory and block
/// header, which on a titles table — where most terms have a posting or
/// two — came to more than the entries themselves.
pub(crate) const TIER_INLINE_MAX: usize = 8;
/// Documents a superfile keeps per term in its head: deep enough that a
/// superfile's tail — the key of the first document it leaves out — sits
/// well below its best, which is what lets a query rule the superfile out
/// without opening it. Measured on a billion-document table: a two-term
/// top-10 opened 26 superfiles of 1,080 at a depth of 128 and 10 at 512.
pub(crate) const HEAD_DEPTH: usize = 512;
/// Most documents a superfile keeps per term, whatever the caller asks.
pub(crate) const HEAD_DEPTH_MAX: usize = 4096;

/// Each superfile's scoring facts per full-text column, by superfile id.
pub(crate) type SuperfileScoring = HashMap<Uuid, BTreeMap<FieldId, ColumnScoring>>;

/// [`SuperfileScoring`] laid out when it is first read. It holds an entry per
/// superfile and column, and most commits run no fold to read it.
pub(crate) type LazyScoring =
    LazyLock<SuperfileScoring, Box<dyn FnOnce() -> SuperfileScoring + Send>>;

/// Knobs the build takes from its caller.
#[derive(Debug, Clone)]
pub(crate) struct BuildPolicy {
    /// See [`SLICE_TARGET_BYTES`].
    pub(crate) slice_target_bytes: usize,
    /// Most entries a term's tier keeps across all superfiles: when the
    /// superfiles' heads together exceed it, every head is cut to the
    /// same shallower depth. `0` keeps no tiers.
    pub(crate) tier_entries_per_term: u64,
    /// Whether the build keeps a level head per term and layer; off, the
    /// ranked path opens by its ceilings alone (or a tier the build keeps).
    pub(crate) level_heads: bool,
    /// Entries a superfile keeps per term in its head; see [`HEAD_DEPTH`].
    pub(crate) head_depth_per_superfile: usize,
    /// Where the build encodes tiers in parallel; the process-wide pool
    /// when the caller has none to offer.
    pub(crate) pool: Option<Arc<ThreadPool>>,
    /// Write each finished slice and tier object to a scratch file as it is
    /// cut rather than keep its bytes: a table-wide rebuild produces more
    /// index than a host holds in memory.
    pub(crate) spill_to_disk: bool,
    /// Where scratch goes — contributions, spilled slices, a merge's
    /// downloads — when set: the table's disk, not the system temporary
    /// directory, which on a host sized for a large table may be small or
    /// in memory.
    pub(crate) scratch_root: Option<PathBuf>,
    /// Key ranges a merge of layers, or a build from contributions, is cut
    /// into and run in parallel; `None` chooses by the input's size and the
    /// pool's width (see [`merge_layers`] and [`build_layer`]).
    pub(crate) merge_ranges: Option<usize>,
    /// The most key ranges a merge that `merge_ranges` leaves to choose is
    /// cut into: an optimize fold's budget sets it, and a merge under
    /// [`MERGE_RANGE_MIN_BYTES`] still takes one range.
    pub(crate) merge_ranges_max: Option<usize>,
    /// For a merge: per superfile of the merged root, by ordinal, the
    /// average length and parameters its tier keys are computed at — the
    /// superfile's own, as the manifest records them. A build takes these
    /// from its contributions instead. A superfile or column absent here
    /// keys at [`ColumnScoring::default`].
    pub(crate) scoring_by_ordinal: Arc<Vec<BTreeMap<FieldId, ColumnScoring>>>,
    /// The same facts by superfile id, for a commit: its root's ordinals
    /// are assigned as the commit's layer is reserved, so the fold that
    /// follows the commit keys the layers it merges by ordinal from this
    /// map and the root it folds. Empty, a fold keys at
    /// [`ColumnScoring::default`] like any merge without the table.
    pub(crate) scoring_by_superfile: Arc<LazyScoring>,
    /// Where that fold finds the scoring of a superfile
    /// `scoring_by_superfile` leaves out, as a commit through a handle that
    /// holds only some of the manifest's parts does. Asked only for the
    /// superfiles of the layers a fold merges. `None`, they key at
    /// [`ColumnScoring::default`].
    pub(crate) scoring_source: Option<Arc<dyn ScoringSource>>,
    /// Bytes a merge cursor reads from a tier object at a time; see
    /// [`TIER_READ_WINDOW_BYTES`].
    pub(crate) tier_read_window_bytes: u64,
    /// Marks a merge cuts each key range from, about; see
    /// [`MARKS_PER_RANGE`].
    pub(crate) merge_marks_per_range: usize,
    /// Slices per key range from which a merge cuts its ranges at one mark
    /// per slice; see [`ONE_MARK_SLICES_PER_RANGE`].
    pub(crate) one_mark_slices_per_range: usize,
    /// Bytes a merge first reads from a streamed tier object at a time, and
    /// what the window grows to while the reads stay sequential; see
    /// [`REMOTE_TIER_WINDOW_BYTES`] and [`REMOTE_TIER_WINDOW_MAX_BYTES`].
    pub(crate) remote_tier_window_bytes: u64,
    pub(crate) remote_tier_window_max_bytes: u64,
    /// A merged term whose source head holds more entries than this is
    /// folded a block at a time; see [`HEAD_STREAM_MIN_ENTRIES`].
    pub(crate) head_stream_min_entries: u64,
    /// Whether a merge carries tier blocks over from its sources' chunks
    /// (see `splice_term`); off, every term takes the decoding path. Tests
    /// compare the two paths byte for byte.
    #[cfg(test)]
    pub(crate) splice_tiers: bool,
    /// Called as each key range of a build or merge finishes, on the
    /// thread that ran it, so a test can watch what happens meanwhile.
    #[cfg(test)]
    pub(crate) after_range: Option<RangeHook>,
}

/// The scoring of superfiles a commit's fold keys tiers by, read from the
/// manifest the commit builds on (see [`BuildPolicy::scoring_source`]).
#[async_trait]
pub(crate) trait ScoringSource: fmt::Debug + Send + Sync {
    /// The scoring of each of `superfiles`, given with its smallest doc id,
    /// that the manifest lists. One it does not list is left out.
    async fn scoring_of(
        &self,
        superfiles: &[(Uuid, i128)],
    ) -> Result<HashMap<Uuid, BTreeMap<FieldId, ColumnScoring>>, TermIndexError>;
}

/// A test's callback on [`BuildPolicy::after_range`].
#[cfg(test)]
#[derive(Clone)]
pub(crate) struct RangeHook(pub(crate) Arc<dyn Fn() + Send + Sync>);

#[cfg(test)]
impl fmt::Debug for RangeHook {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("RangeHook(..)")
    }
}

impl BuildPolicy {
    /// Whether a merge may splice tier blocks.
    fn splices_tiers(&self) -> bool {
        #[cfg(test)]
        {
            self.splice_tiers
        }
        #[cfg(not(test))]
        {
            true
        }
    }
}

/// How a layer writer keys an entry: by the superfile ordinal and column
/// it belongs to.
type ScoringOf = Arc<dyn Fn(u32, FieldId) -> ColumnScoring + Send + Sync>;

/// Bytes a build produced: resident, or in a scratch file the build spilled
/// them to, whose directory lives as long as any reference to it.
#[derive(Clone)]
pub(crate) enum BuiltBytes {
    Resident(Vec<u8>),
    Spilled {
        /// Held only to keep the scratch directory, and the file, alive.
        _dir: Arc<TempDir>,
        path: PathBuf,
        len: usize,
    },
}

impl BuiltBytes {
    /// The object's size, without reading a spilled one back.
    pub(crate) fn len(&self) -> usize {
        match self {
            Self::Resident(bytes) => bytes.len(),
            Self::Spilled { len, .. } => *len,
        }
    }
}

#[cfg(test)]
impl BuiltBytes {
    /// The bytes, read back when spilled.
    pub(crate) fn read(&self) -> io::Result<Vec<u8>> {
        match self {
            Self::Resident(bytes) => Ok(bytes.clone()),
            Self::Spilled { path, .. } => fs::read(path),
        }
    }
}

impl fmt::Debug for BuiltBytes {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Resident(bytes) => write!(f, "Resident({} bytes)", bytes.len()),
            Self::Spilled { path, .. } => write!(f, "Spilled({})", path.display()),
        }
    }
}

/// Equal when the bytes are, wherever they sit.
#[cfg(test)]
impl PartialEq for BuiltBytes {
    fn eq(&self, other: &Self) -> bool {
        match (self.read(), other.read()) {
            (Ok(a), Ok(b)) => a == b,
            _ => false,
        }
    }
}

impl Default for BuildPolicy {
    fn default() -> Self {
        Self {
            slice_target_bytes: SLICE_TARGET_BYTES,
            tier_entries_per_term: u64::MAX,
            level_heads: true,
            head_depth_per_superfile: HEAD_DEPTH_MAX,
            pool: None,
            spill_to_disk: false,
            scratch_root: None,
            merge_ranges: None,
            scoring_by_ordinal: Arc::new(Vec::new()),
            scoring_by_superfile: Arc::new(LazyLock::new(Box::new(HashMap::new))),
            scoring_source: None,
            tier_read_window_bytes: TIER_READ_WINDOW_BYTES,
            merge_marks_per_range: MARKS_PER_RANGE,
            one_mark_slices_per_range: ONE_MARK_SLICES_PER_RANGE,
            remote_tier_window_bytes: REMOTE_TIER_WINDOW_BYTES,
            remote_tier_window_max_bytes: REMOTE_TIER_WINDOW_MAX_BYTES,
            head_stream_min_entries: HEAD_STREAM_MIN_ENTRIES,
            merge_ranges_max: None,
            #[cfg(test)]
            splice_tiers: true,
            #[cfg(test)]
            after_range: None,
        }
    }
}

/// Tier entries a batch of terms gathers before the batch's tiers are
/// sorted, cut and encoded in parallel; a batch also closes at
/// [`ENCODE_BATCH_TERMS`]. Bounds the entries held decoded at once.
const ENCODE_BATCH_ENTRIES: usize = 1 << 21;
/// Most terms in one encoding batch.
const ENCODE_BATCH_TERMS: usize = 1 << 13;
/// Fewest terms one parallel job of a batch takes: a spliced term is
/// microseconds of work, less than a job's scheduling.
const ENCODE_JOB_MIN_TERMS: usize = 64;
/// Bytes a merge cursor reads from a tier object at a time, so the terms
/// of a window share one read rather than each seeking for its own chunks.
/// A cursor keeps its current window, and a term whose chunks are still
/// being encoded keeps the window they were read from, so a merge holds a
/// few windows per cursor on top of the slice's bytes. A merge holds one
/// cursor per input layer and key range, so the window is most of what a
/// wide merge holds; a term whose chunks span more is still read whole.
const TIER_READ_WINDOW_BYTES: u64 = 256 * 1024;

/// One term as the merge hands it over: its postings and the tier entries
/// gathered for it, in any order.
struct TermInput {
    key: Vec<u8>,
    postings: Vec<Posting>,
    /// Entries already decoded and numbered (a build's heads).
    entries: Vec<TierEntry>,
    /// Tiers still to decode and renumber (a merge's sources), so the
    /// decoding runs in the parallel batch rather than on the merge thread.
    sources: Vec<TierSource>,
    /// What the term's level head is cut from.
    head: HeadInput,
}

/// What a term's level head is cut from: the level heads of the sources
/// that have one, and for every source without, its tier entries (or a
/// build's superfile heads) bounded by its postings' tails.
#[derive(Default)]
struct HeadInput {
    /// Entries of sources' inline heads, renumbered.
    inline: Vec<TierEntry>,
    /// Sources' head levels still to decode and renumber.
    sources: Vec<HeadSource>,
    /// The largest floor of a source with a head: no document of its left
    /// out of its head keys above it.
    floor: f32,
    /// Whether some source has no head, so the term's tier entries (a
    /// build's superfile heads) are candidates too, and `tail` bounds what
    /// they leave out.
    headless: bool,
    /// The largest posting tail of a source without a head.
    tail: f32,
    /// The sources' per-bucket maxima; `None` once one source lacks them.
    buckets: Option<BucketMaxTf>,
    /// Whether a source holds the term in a layer from before level heads:
    /// its tier names documents by row where a head names them by the
    /// superfile's own id, so the term keeps no head until a rebuild.
    blocked: bool,
    /// Whether any source was seen yet (the first sets `buckets`).
    seen: bool,
}

impl HeadInput {
    /// Fold in a source without a head, whose postings' tails are `tails`
    /// and whose per-bucket maxima are `buckets`.
    fn add_headless(&mut self, tails: impl Iterator<Item = f32>, buckets: Option<&BucketMaxTf>) {
        self.headless = true;
        self.tail = tails.fold(self.tail, f32::max);
        self.add_buckets(buckets);
    }

    /// Fold in a source's per-bucket maxima.
    fn add_buckets(&mut self, buckets: Option<&BucketMaxTf>) {
        self.buckets = match (self.seen, self.buckets.take(), buckets) {
            (false, _, b) => b.cloned(),
            (true, Some(mut a), Some(b)) => {
                a.merge(b);
                Some(a)
            }
            _ => None,
        };
        self.seen = true;
    }

    /// Entries this input holds or names, for batch accounting.
    fn n_entries(&self) -> usize {
        self.inline.len()
            + self
                .sources
                .iter()
                .flat_map(|s| s.levels.iter())
                .map(|l| l.n_entries as usize)
                .sum::<usize>()
    }
}

/// A source head with more entries than this is folded a block at a time
/// rather than decoded whole: a common term's head on a large table is
/// billions of entries, and the merged head is about their sum.
pub(crate) const HEAD_STREAM_MIN_ENTRIES: u64 = 1 << 20;
/// Bytes a streamed head source reads from its object at a time.
const HEAD_STREAM_WINDOW_BYTES: u64 = 1 << 20;
/// Bytes that always hold a framed block's length prefix.
const FRAME_PREFIX_BYTES: u64 = 10;

/// The slice object a streamed head is read from, pinned when its term
/// was taken, so its cursor may move on to the next slice meanwhile.
#[derive(Clone)]
enum ObjectReader {
    Local(PathBuf),
    Remote(RemoteSlice),
}

impl ObjectReader {
    fn read(&self, range: Range<u64>) -> Result<Bytes, TermIndexError> {
        let want = range.end - range.start;
        let bytes = match self {
            Self::Local(path) => {
                let mut bytes = vec![0u8; want as usize];
                File::open(path)?.read_exact_at(&mut bytes, range.start)?;
                Bytes::from(bytes)
            }
            Self::Remote(remote) => remote.wait(remote.spawn_tier_range(range))?,
        };
        if bytes.len() as u64 != want {
            return Err(TermIndexError::Malformed("short head level read".into()));
        }
        Ok(bytes)
    }
}

/// One source's head read a window of blocks at a time, in head order:
/// each block decoded, renumbered, keyed and sorted as it is reached.
struct HeadBlocks {
    reader: ObjectReader,
    levels: Vec<LevelRef>,
    /// The level being read, and where in the object the next block starts.
    level: usize,
    at: u64,
    window: Bytes,
    window_base: u64,
    ordinal_base: u32,
    pending: VecDeque<KeyedEntry>,
}

impl HeadBlocks {
    fn new(reader: ObjectReader, levels: Vec<LevelRef>, ordinal_base: u32) -> Self {
        let at = levels.first().map_or(0, |l| l.offset);
        Self {
            reader,
            levels,
            level: 0,
            at,
            window: Bytes::new(),
            window_base: 0,
            ordinal_base,
            pending: VecDeque::new(),
        }
    }

    /// The source's next entry in head order, `None` past its end.
    fn next(
        &mut self,
        ordinals: &[Option<u32>],
        scoring_of: &dyn Fn(u32) -> ColumnScoring,
    ) -> Result<Option<KeyedEntry>, TermIndexError> {
        loop {
            if let Some(e) = self.pending.pop_front() {
                return Ok(Some(e));
            }
            let end = loop {
                let Some(level) = self.levels.get(self.level) else {
                    return Ok(None);
                };
                let end = level.offset + level.len;
                if self.at < end {
                    break end;
                }
                self.level += 1;
                if let Some(next) = self.levels.get(self.level) {
                    self.at = next.offset;
                }
            };
            let block = self.read_block(end)?;
            let mut block_keyed: Vec<KeyedEntry> = block
                .entries
                .iter()
                .filter_map(|e| renumbered(e, self.ordinal_base, ordinals))
                .map(|e| keyed(e, scoring_of))
                .collect();
            block_keyed.sort_unstable_by(head_order);
            self.pending.extend(block_keyed);
        }
    }

    /// The framed block at `at`, in a level ending at `end`.
    fn read_block(&mut self, end: u64) -> Result<LevelBlock, TermIndexError> {
        let window_end = self.window_base + self.window.len() as u64;
        if self.at < self.window_base
            || self.at + FRAME_PREFIX_BYTES.min(end - self.at) > window_end
        {
            self.refill(end, 0)?;
        }
        let rel = (self.at - self.window_base) as usize;
        let len = framed_block_len(&self.window[rel..])
            .ok_or_else(|| TermIndexError::Malformed("head block frame".into()))?
            as u64;
        if self.at + len > end {
            return Err(TermIndexError::Malformed(
                "head block past its level".into(),
            ));
        }
        if self.at + len > self.window_base + self.window.len() as u64 {
            self.refill(end, len)?;
        }
        let mut pos = (self.at - self.window_base) as usize;
        let block = decode_framed_block(&self.window, &mut pos)?;
        self.at = self.window_base + pos as u64;
        Ok(block)
    }

    /// Read a window from `at`: at least `need` bytes, up to the level's
    /// end.
    fn refill(&mut self, end: u64, need: u64) -> Result<(), TermIndexError> {
        let want = need.max(HEAD_STREAM_WINDOW_BYTES).min(end - self.at);
        self.window = self.reader.read(self.at..self.at + want)?;
        self.window_base = self.at;
        Ok(())
    }
}

/// `e`, stored relative to `ordinal_base`, renumbered through `ordinals`;
/// `None` for a superfile that is gone.
fn renumbered(e: &TierEntry, ordinal_base: u32, ordinals: &[Option<u32>]) -> Option<TierEntry> {
    Some(TierEntry {
        superfile: renumber(ordinals, ordinal_base + e.superfile)?,
        ..*e
    })
}

/// `e` with its key at its superfile's scoring.
fn keyed(e: TierEntry, scoring_of: &dyn Fn(u32) -> ColumnScoring) -> KeyedEntry {
    KeyedEntry {
        key: scoring_of(e.superfile).key(e.tf, e.len),
        entry: e,
    }
}

/// One stream of a streamed fold's heap: the entry it offers and which
/// stream offers it. Ordered so the heap pops the head order's first.
struct StreamHead(KeyedEntry, usize);

impl PartialEq for StreamHead {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}
impl Eq for StreamHead {}
impl PartialOrd for StreamHead {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for StreamHead {
    fn cmp(&self, other: &Self) -> Ordering {
        // Reversed: the max-heap pops the entry that comes first.
        head_order(&other.0, &self.0).then(other.1.cmp(&self.1))
    }
}

/// One source's level head in a merge: its levels, and a window of its
/// slice's head object they lie in.
struct HeadSource {
    bytes: Bytes,
    /// Offset of the window in the head object.
    base: u64,
    levels: Vec<LevelRef>,
    /// What the ordinals in the levels are relative to: the source
    /// layer's base.
    ordinal_base: u32,
}

impl HeadSource {
    /// Every entry of the source's head, renumbered through `ordinals`;
    /// entries of superfiles that are gone are dropped.
    fn entries(
        &self,
        ordinals: &[Option<u32>],
        out: &mut Vec<TierEntry>,
    ) -> Result<(), TermIndexError> {
        let mut blocks: Vec<LevelBlock> = Vec::new();
        for level in &self.levels {
            decode_segment(
                span_bytes(&self.bytes, self.base, level.offset, level.len)?,
                &mut blocks,
            )?;
            out.extend(
                blocks
                    .iter()
                    .flat_map(|b| b.entries.iter())
                    .filter_map(|e| renumbered(e, self.ordinal_base, ordinals)),
            );
        }
        Ok(())
    }

    /// A pinned head read whole after all: its levels' span.
    fn whole(blocks: HeadBlocks) -> Result<Self, TermIndexError> {
        let base = blocks.levels.iter().map(|l| l.offset).min().unwrap_or(0);
        let end = blocks
            .levels
            .iter()
            .map(|l| l.offset + l.len)
            .max()
            .unwrap_or(0);
        Ok(Self {
            bytes: blocks.reader.read(base..end)?,
            base,
            levels: blocks.levels,
            ordinal_base: blocks.ordinal_base,
        })
    }
}

/// A scratch directory for a build, removed when dropped: under `root`
/// when one is set, else under `storage.scratch_root`.
pub(crate) fn scratch_dir(root: Option<&Path>) -> io::Result<TempDir> {
    let builder = {
        let mut b = tempfile::Builder::new();
        b.prefix("infino-term-index-");
        b
    };
    match root {
        Some(root) => {
            fs::create_dir_all(root)?;
            builder.tempdir_in(root)
        }
        None => builder.tempdir_in(scratch_root()),
    }
}

/// One source run's tier in a merge: its chunks, and the bytes of the
/// tier object from `base` through the last of them — the span the chunks
/// lie in, read from the object rather than the object whole.
struct TierSource {
    /// A window of the tier object the chunks lie in, shared with the
    /// cursor that read it.
    bytes: Bytes,
    /// Offset of the window in the tier object.
    base: u64,
    chunks: Vec<TierChunkRef>,
    /// What the ordinals in the chunks are relative to: the source
    /// layer's base.
    ordinal_base: u32,
}

/// A term's tier, cut to the budget and encoded, before it is placed: in
/// chunks, or inline when small.
struct EncodedTier {
    chunks: Vec<EncodedChunk>,
    inline: Vec<TierEntry>,
}

/// A term ready to be written: postings with their tails raised, and the
/// encoded tier when it keeps one.
struct EncodedTerm {
    key: Vec<u8>,
    postings: Vec<Posting>,
    tier: Option<EncodedTier>,
    head: Option<EncodedHead>,
}

/// A term's level head, cut and encoded, before it is placed: one segment
/// per level, or the entries inline when few.
struct EncodedHead {
    floor: f32,
    buckets: Option<BucketMaxTf>,
    /// Each level's segment and entry count.
    segments: Vec<(Vec<u8>, u32)>,
    inline: Vec<TierEntry>,
}

/// Cut and encode a term's level head from `input`, plus `tier_entries`
/// when some source has no head (a build's superfile heads, or a layer
/// from before level heads). Entries are keyed at their superfile's
/// scoring; the depth follows the term's document count in the layer.
/// `None` when nothing is a candidate.
fn encode_head(
    input: &HeadInput,
    tier_entries: &[TierEntry],
    df: u64,
    ordinals: &[Option<u32>],
    scoring_of: &dyn Fn(u32) -> ColumnScoring,
) -> Result<Option<EncodedHead>, TermIndexError> {
    if input.blocked {
        return Ok(None);
    }
    let mut entries: Vec<TierEntry> = input.inline.clone();
    if input.headless {
        entries.extend_from_slice(tier_entries);
    }
    for source in &input.sources {
        source.entries(ordinals, &mut entries)?;
    }
    if entries.is_empty() {
        return Ok(None);
    }
    // A document a tier and a head both hold is one candidate.
    entries.sort_unstable_by_key(|e| (e.superfile, e.doc_id));
    entries.dedup_by_key(|e| (e.superfile, e.doc_id));
    let candidates: Vec<KeyedEntry> = entries.into_iter().map(|e| keyed(e, scoring_of)).collect();
    let outside = match input.headless {
        true => input.floor.max(input.tail),
        false => input.floor,
    };
    let cut = cut_head(candidates, outside, head_depth(df) as usize);
    let (segments, inline) = match cut.entries.len() <= TIER_INLINE_MAX {
        true => (Vec::new(), cut.entries.iter().map(|k| k.entry).collect()),
        false => (
            level_ranges(cut.entries.len())
                .into_iter()
                .map(|r| (encode_segment(&cut.entries[r.clone()]), r.len() as u32))
                .collect(),
            Vec::new(),
        ),
    };
    Ok(Some(EncodedHead {
        floor: cut.floor,
        buckets: input.buckets.clone(),
        segments,
        inline,
    }))
}

/// The bytes at `offset..offset + len` of an object, out of a window of it
/// starting at `base`.
fn span_bytes(object: &[u8], base: u64, offset: u64, len: u64) -> Result<&[u8], TermIndexError> {
    let start = offset
        .checked_sub(base)
        .ok_or_else(|| TermIndexError::Malformed("tier chunk before its span".into()))?;
    let end = start
        .checked_add(len)
        .filter(|end| *end <= object.len() as u64)
        .ok_or_else(|| TermIndexError::Malformed("tier chunk past its object".into()))?;
    Ok(&object[start as usize..end as usize])
}

/// Group, cut and encode one term's tier: each superfile keeps its best
/// `depth` entries (keyed at its own scoring, `scoring_of` by ordinal), a
/// posting whose superfile loses entries to the cut has its tail raised to
/// the best key dropped, and when the superfiles' heads together exceed
/// `budget` the depth is lowered for all of them alike until they fit.
fn encode_term(
    mut term: TermInput,
    budget: u64,
    depth: usize,
    heads: bool,
    ordinals: &[Option<u32>],
    scoring_of: &dyn Fn(u32) -> ColumnScoring,
    splice: bool,
) -> Result<EncodedTerm, TermIndexError> {
    let df: u64 = term.postings.iter().map(|p| p.df).sum();
    // A source without a level head lends the head its tier entries, which
    // the splice leaves undecoded.
    if splice
        && budget > 0
        && depth > 0
        && !term.sources.is_empty()
        && !term.head.headless
        && let Some(mut spliced) = splice_term(&mut term, budget, depth, ordinals)?
    {
        spliced.head = encode_head(&term.head, &[], df, ordinals, scoring_of)?.filter(|_| heads);
        return Ok(spliced);
    }
    for source in &term.sources {
        tier_entries(
            &source.chunks,
            &source.bytes,
            source.base,
            source.ordinal_base,
            ordinals,
            &mut term.entries,
        )?;
    }
    let head = match heads {
        true => encode_head(&term.head, &term.entries, df, ordinals, scoring_of)?,
        false => None,
    };
    if budget == 0 || depth == 0 || term.entries.is_empty() {
        // No tier: the postings stand on their bounds. A contribution
        // writes a tail of zero when its head held every document, and
        // zero reads as "the tier holds them all" once a later merge gives
        // the term a tier, so the tail is raised past any key here.
        for p in &mut term.postings {
            p.tail = f32::INFINITY;
        }
        return Ok(EncodedTerm {
            key: term.key,
            postings: term.postings,
            tier: None,
            head,
        });
    }
    // One group per superfile, each keyed at that superfile's scoring and
    // put in descending key.
    term.entries.sort_unstable_by_key(|e| e.superfile);
    let mut keyed: Vec<(f32, TierEntry)> = Vec::with_capacity(term.entries.len());
    for g in term.entries.chunk_by(|a, b| a.superfile == b.superfile) {
        let scoring = scoring_of(g[0].superfile);
        let start = keyed.len();
        keyed.extend(g.iter().map(|e| (scoring.key(e.tf, e.len), *e)));
        keyed[start..]
            .sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(a.1.doc_id.cmp(&b.1.doc_id)));
    }
    let n_groups = keyed
        .chunk_by(|a, b| a.1.superfile == b.1.superfile)
        .count();
    let mut depth = depth;
    let held = |depth: usize| -> u64 {
        keyed
            .chunk_by(|a, b| a.1.superfile == b.1.superfile)
            .map(|g| g.len().min(depth) as u64)
            .sum()
    };
    if held(depth) > budget {
        depth = ((budget / n_groups.max(1) as u64) as usize).max(1);
    }
    let mut groups: Vec<HeadGroup> = Vec::with_capacity(n_groups);
    for g in keyed.chunk_by(|a, b| a.1.superfile == b.1.superfile) {
        let ordinal = g[0].1.superfile;
        let keep = g.len().min(depth);
        // The group's tail: the key of the best document it leaves out, or
        // the posting's own tail — what its head left out before this build
        // — when the group is kept whole; the posting records the larger.
        let posting = term
            .postings
            .binary_search_by_key(&ordinal, |p| p.superfile)
            .ok();
        let mut tail = posting.map_or(0.0, |i| term.postings[i].tail);
        if keep < g.len() {
            tail = tail.max(g[keep].0);
            if let Some(i) = posting {
                term.postings[i].tail = tail;
            }
        }
        groups.push(HeadGroup {
            ordinal,
            entries: g[..keep].iter().map(|(_, e)| *e).collect(),
            keys: g[..keep].iter().map(|(k, _)| *k).collect(),
            tail,
        });
    }
    // A superfile with no entry in the tier — its layer kept no heads —
    // has nothing in the head its posting's tail would bound: the tail is
    // raised past any key, where zero would read as a head that holds
    // every document and drop the superfile's documents.
    let mut with_heads: Vec<u32> = groups.iter().map(|g| g.ordinal).collect();
    with_heads.sort_unstable();
    for p in &mut term.postings {
        if with_heads.binary_search(&p.superfile).is_err() {
            p.tail = f32::INFINITY;
        }
    }
    let n_entries: usize = groups.iter().map(|g| g.entries.len()).sum();
    let (chunks, inline) = match n_entries <= TIER_INLINE_MAX {
        true => (
            Vec::new(),
            groups
                .iter()
                .flat_map(|g| g.entries.iter().copied())
                .collect(),
        ),
        false => (encode_tier(&groups), Vec::new()),
    };
    Ok(EncodedTerm {
        key: term.key,
        postings: term.postings,
        tier: Some(EncodedTier { chunks, inline }),
        head,
    })
}

/// A merge's tier for one term carried over from its sources' chunks
/// without decoding an entry, when that gives the bytes [`encode_term`]'s
/// decode, re-key, cut and re-encode would give: every group arrives
/// whole and within `depth`, in the blocks [`encode_tier`] cuts (full
/// blocks but the last), the groups together fit `budget`, and the result
/// is too large to be kept inline. A block's body depends only on its
/// entries, and its directory facts — tail, count, CRC — on the group it
/// came from, so the merged chunks are the sources' blocks, regrouped by
/// rank and in ascending ordinal. `None` when some group needs the full
/// path, which then runs instead.
///
/// The group's order and tails were computed at the scoring its source
/// keyed the superfile at. The full path keys at the scoring the merge is
/// given for the superfile, which is the same: a column's parameters are
/// fixed when it is created and a superfile's average length is baked
/// into it, and both paths read them from the superfile. A superfile the
/// merge has no scoring for (one no longer in the manifest, folded before
/// a rebuild drops it) keeps its own keys here where the full path would
/// re-key it at the default; its postings are dropped at the next rebuild.
fn splice_term(
    term: &mut TermInput,
    budget: u64,
    depth: usize,
    ordinals: &[Option<u32>],
) -> Result<Option<EncodedTerm>, TermIndexError> {
    // Every chunk of every source, opened once: its blocks are carried by
    // reference into the chunks written below.
    let mut opened: Vec<Vec<TierChunk<'_>>> = Vec::with_capacity(term.sources.len());
    for source in &term.sources {
        let mut chunks = Vec::with_capacity(source.chunks.len());
        for chunk in &source.chunks {
            chunks.push(TierChunk::open(
                chunk_bytes(&source.bytes, source.base, chunk)?,
                chunk.n_blocks,
            )?);
        }
        opened.push(chunks);
    }
    // One group per superfile, by ascending new ordinal: blocks carried
    // from a source, in rank order (a source's chunk `r` holds the rank-`r`
    // block of each of its groups), or entries that sat inline in a run
    // and are encoded fresh. A group split across sources, out of rank
    // order, or with both kinds is not spliced.
    enum Group<'a> {
        Carried(Vec<SplicedBlock<'a>>),
        Fresh(Vec<TierEntry>),
    }
    let mut groups: BTreeMap<u32, Group<'_>> = BTreeMap::new();
    for (chunks, source) in opened.iter().zip(&term.sources) {
        let source_base = source.ordinal_base;
        for (r, chunk) in chunks.iter().enumerate() {
            for b in 0..chunk.n_blocks() {
                let block = chunk.spliced_block(b);
                let Some(ordinal) = renumber(ordinals, source_base + block.ordinal) else {
                    continue;
                };
                match groups.entry(ordinal) {
                    Entry::Vacant(slot) if r == 0 => {
                        slot.insert(Group::Carried(vec![block]));
                    }
                    Entry::Occupied(mut slot) => match slot.get_mut() {
                        Group::Carried(blocks) if blocks.len() == r => blocks.push(block),
                        _ => return Ok(None),
                    },
                    Entry::Vacant(_) => return Ok(None),
                }
            }
        }
    }
    for e in &term.entries {
        match groups.entry(e.superfile) {
            Entry::Vacant(slot) => {
                slot.insert(Group::Fresh(vec![*e]));
            }
            Entry::Occupied(mut slot) => match slot.get_mut() {
                Group::Fresh(entries) => entries.push(*e),
                Group::Carried(_) => return Ok(None),
            },
        }
    }
    // Sizes and shapes: every group within depth and cut as a build cuts
    // it, all of them within budget, and too many entries to inline.
    let mut held = 0u64;
    for group in groups.values() {
        let n = match group {
            Group::Carried(blocks) => {
                let canonical = blocks
                    .iter()
                    .enumerate()
                    .all(|(i, b)| b.n_entries == BLOCK_ENTRIES || i + 1 == blocks.len());
                if !canonical {
                    return Ok(None);
                }
                blocks.iter().map(|b| b.n_entries).sum()
            }
            Group::Fresh(entries) => entries.len(),
        };
        if n > depth {
            return Ok(None);
        }
        held += n as u64;
    }
    if held > budget || held as usize <= TIER_INLINE_MAX {
        return Ok(None);
    }
    // A fresh group is one block; its tail is the posting's, as a group
    // kept whole gets.
    let tail_of = |ordinal: u32| -> f32 {
        term.postings
            .binary_search_by_key(&ordinal, |p| p.superfile)
            .map_or(0.0, |i| term.postings[i].tail)
    };
    let fresh: Vec<(u32, Vec<u8>, usize)> = groups
        .iter()
        .filter_map(|(ordinal, group)| match group {
            Group::Fresh(entries) => {
                let mut body = Vec::new();
                encode_block(entries, &mut body);
                Some((*ordinal, body, entries.len()))
            }
            Group::Carried(_) => None,
        })
        .collect();
    // Chunk `r` takes every group's rank-`r` block, in ascending ordinal.
    let deepest = groups
        .values()
        .map(|g| match g {
            Group::Carried(blocks) => blocks.len(),
            Group::Fresh(_) => 1,
        })
        .max()
        .unwrap_or(0);
    let mut chunks: Vec<EncodedChunk> = Vec::with_capacity(deepest);
    let mut blocks: Vec<SplicedBlock<'_>> = Vec::new();
    for r in 0..deepest {
        blocks.clear();
        let mut fresh = fresh.iter();
        for (ordinal, group) in &groups {
            match group {
                Group::Carried(carried) => {
                    if let Some(block) = carried.get(r) {
                        // The block names its superfile by the source's
                        // ordinal; the merged chunk names it by the new one.
                        blocks.push(SplicedBlock {
                            ordinal: *ordinal,
                            ..*block
                        });
                    }
                }
                Group::Fresh(_) => {
                    let (_, body, n) = fresh.next().expect("one fresh block per fresh group");
                    if r == 0 {
                        blocks.push(SplicedBlock {
                            ordinal: *ordinal,
                            tail: tail_of(*ordinal),
                            n_entries: *n,
                            crc: crc32c(body),
                            body,
                        });
                    }
                }
            }
        }
        chunks.push(encode_spliced_chunk(&blocks));
    }
    // A superfile with no entry in the tier has nothing in the head its
    // posting's tail would bound: the tail is raised past any key.
    for p in &mut term.postings {
        if !groups.contains_key(&p.superfile) {
            p.tail = f32::INFINITY;
        }
    }
    Ok(Some(EncodedTerm {
        key: mem::take(&mut term.key),
        postings: mem::take(&mut term.postings),
        tier: Some(EncodedTier {
            chunks,
            inline: Vec::new(),
        }),
        head: None,
    }))
}

/// One superfile's terms, spilled to a file in key order.
///
/// Record: `record_len varint | key_len varint | key | posting
/// | n_head varint | per head doc: row varint, tf varint, len u8`, where the
/// posting's superfile ordinal is left zero — the merge assigns ordinals
/// by the order contributions are handed to it. The outer length lets the
/// reader take exactly one record from the stream.
pub(crate) struct ContributionWriter {
    out: BufWriter<File>,
    path: PathBuf,
    /// A scratch directory this writer owns, removed when the finished
    /// contribution is dropped. `None` when the caller supplied the
    /// directory.
    scratch: Option<TempDir>,
    superfile_id: Uuid,
    id_min: i128,
    scoring: BTreeMap<FieldId, ColumnScoring>,
    prev_key: Vec<u8>,
    n_terms: u64,
    record: Vec<u8>,
    /// The record's length prefix.
    frame: Vec<u8>,
    /// A head handed over as documents, encoded for the record.
    head: Vec<u8>,
    /// Bytes written so far: where the next record starts.
    offset: u64,
    /// Some records' keys with the offsets they start at (see
    /// [`CONTRIBUTION_MARK_BYTES`]).
    marks: Vec<(Vec<u8>, u64)>,
}

/// Bytes between the records a contribution marks, so a build cut into
/// key ranges starts each range's reader near its first key instead of
/// reading the file from the start. At 1 MB a 1.26 TB build keeps about
/// 1.3M marks, tens of MB.
const CONTRIBUTION_MARK_BYTES: u64 = if cfg!(test) { 256 } else { 1024 * 1024 };

impl ContributionWriter {
    /// Record the scoring `column`'s heads are keyed at.
    pub(crate) fn set_scoring(&mut self, column: FieldId, scoring: ColumnScoring) {
        self.scoring.insert(column, scoring);
    }

    /// Start a contribution for `superfile_id`, whose smallest doc id is
    /// `id_min`, spilling under `dir`.
    pub(crate) fn create(
        dir: &Path,
        superfile_id: Uuid,
        id_min: i128,
    ) -> Result<Self, TermIndexError> {
        fs::create_dir_all(dir)?;
        Self::create_at(
            dir.join(format!("{superfile_id}.terms")),
            superfile_id,
            id_min,
        )
    }

    /// A writer for one part of a contribution — one column's terms —
    /// under `dir`, named `part`; the parts are joined in key order once
    /// every column is written.
    fn create_part(dir: &Path, part: usize) -> Result<Self, TermIndexError> {
        Self::create_at(dir.join(format!("part-{part}.terms")), Uuid::nil(), 0)
    }

    fn create_at(path: PathBuf, superfile_id: Uuid, id_min: i128) -> Result<Self, TermIndexError> {
        let out = BufWriter::new(File::create(&path)?);
        Ok(Self {
            out,
            path,
            scratch: None,
            superfile_id,
            id_min,
            scoring: BTreeMap::new(),
            prev_key: Vec::new(),
            n_terms: 0,
            record: Vec::new(),
            frame: Vec::new(),
            head: Vec::new(),
            offset: 0,
            marks: Vec::new(),
        })
    }

    /// Like [`Self::create`], spilling into a scratch directory of its own
    /// under `root` (see [`scratch_dir`]); the directory lives as long as
    /// the finished contribution does.
    pub(crate) fn create_in_scratch(
        superfile_id: Uuid,
        id_min: i128,
        root: Option<&Path>,
    ) -> Result<Self, TermIndexError> {
        let scratch = scratch_dir(root)?;
        let mut writer = Self::create(scratch.path(), superfile_id, id_min)?;
        writer.scratch = Some(scratch);
        Ok(writer)
    }

    /// Append one term with its head — `(row, term frequency, length
    /// bucket)` in descending key — and the tail the head leaves. Keys must
    /// arrive in strictly ascending order.
    #[cfg(test)]
    pub(crate) fn push(
        &mut self,
        key: &[u8],
        df: u64,
        bound: f32,
        location: Location,
        tail: f32,
        head: &[(u32, u32, u8)],
    ) -> Result<(), TermIndexError> {
        self.push_with_buckets(key, df, bound, location, tail, head, None)
    }

    /// [`Self::push`] with the term's per-bucket maxima, when known.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn push_with_buckets(
        &mut self,
        key: &[u8],
        df: u64,
        bound: f32,
        location: Location,
        tail: f32,
        head: &[(u32, u32, u8)],
        buckets: Option<&[(u8, u32)]>,
    ) -> Result<(), TermIndexError> {
        let mut encoded = mem::take(&mut self.head);
        encoded.clear();
        push_head(&mut encoded, head.iter().copied());
        let pushed = self.push_encoded(key, df, bound, location, tail, &encoded, buckets);
        self.head = encoded;
        pushed
    }

    /// [`Self::push`] with the head already encoded by [`push_head`], as a
    /// superfile build's encoders hand it over: the record copies it.
    pub(crate) fn push_encoded(
        &mut self,
        key: &[u8],
        df: u64,
        bound: f32,
        location: Location,
        tail: f32,
        head: &[u8],
        buckets: Option<&[(u8, u32)]>,
    ) -> Result<(), TermIndexError> {
        if self.n_terms > 0 && key <= self.prev_key.as_slice() {
            return Err(TermIndexError::Build(format!(
                "contribution for {} is not in ascending key order",
                self.superfile_id
            )));
        }
        self.record.clear();
        push_varint(&mut self.record, key.len() as u32);
        self.record.extend_from_slice(key);
        push_posting(
            &mut self.record,
            &Posting {
                superfile: 0,
                df,
                bound,
                tail,
                location,
            },
        );
        self.record.extend_from_slice(head);
        match buckets {
            None => self.record.push(RECORD_BUCKETS_ABSENT),
            Some(pairs) => {
                self.record.push(RECORD_BUCKETS_PRESENT);
                BucketMaxTf::encode_pairs(pairs, &mut self.record);
            }
        }
        self.frame.clear();
        push_varint(&mut self.frame, self.record.len() as u32);
        if self
            .marks
            .last()
            .is_none_or(|(_, at)| self.offset - at >= CONTRIBUTION_MARK_BYTES)
        {
            self.marks.push((key.to_vec(), self.offset));
        }
        self.out.write_all(&self.frame)?;
        self.out.write_all(&self.record)?;
        self.offset += (self.frame.len() + self.record.len()) as u64;
        self.prev_key.clear();
        self.prev_key.extend_from_slice(key);
        self.n_terms += 1;
        Ok(())
    }

    /// Flush and hand back the finished contribution.
    pub(crate) fn finish(mut self) -> Result<Contribution, TermIndexError> {
        self.out.flush()?;
        Ok(Contribution {
            superfile_id: self.superfile_id,
            id_min: self.id_min,
            scoring: self.scoring,
            path: self.path,
            last_key: (self.n_terms > 0).then_some(self.prev_key),
            marks: self.marks,
            _scratch: self.scratch.map(Arc::new),
        })
    }
}

/// Gathers a superfile's term-index contribution from the builder that
/// writes the superfile, term by term as the postings are written, so no
/// second pass reads them back. The builder hands terms over column by
/// column in its own column order; each column's terms land in a part of
/// their own, and the parts are joined in ascending key order at the end.
/// Shared between the builder, which drives it, and the caller, which
/// takes the contribution once the build is done.
#[derive(Clone)]
pub(crate) struct HeadSink {
    inner: Arc<Mutex<HeadSinkState>>,
}

struct HeadSinkState {
    scratch: TempDir,
    /// Column name to the id its keys are written under; a column not
    /// here is not indexed and contributes nothing.
    columns: HashMap<String, FieldId>,
    /// `(key prefix, writer)` per column seen so far.
    parts: Vec<(Vec<u8>, ContributionWriter)>,
    /// The column the last term belonged to, so a run of terms finds its
    /// part without a lookup.
    current: Option<(String, usize)>,
    /// Per column, the scoring the builder's heads are keyed at.
    scoring: BTreeMap<FieldId, ColumnScoring>,
    /// The key of the term being written: the part's prefix and the term.
    key: Vec<u8>,
    /// The builder said it was done: without that the sink holds part of
    /// a contribution, not one.
    finished: bool,
}

impl HeadSink {
    /// A sink for `columns`, spilling under `root` (see [`scratch_dir`]).
    pub(crate) fn new(
        columns: HashMap<String, FieldId>,
        root: Option<&Path>,
    ) -> Result<Self, TermIndexError> {
        let scratch = scratch_dir(root)?;
        Ok(Self {
            inner: Arc::new(Mutex::new(HeadSinkState {
                scratch,
                columns,
                parts: Vec::new(),
                current: None,
                scoring: BTreeMap::new(),
                key: Vec::new(),
                finished: false,
            })),
        })
    }

    /// The finished contribution for `superfile_id`, once the builder that
    /// fed this sink has finished; `None` when no builder drove the sink to
    /// its end — a superfile without a text index has nothing to
    /// contribute, and a caller must not take an empty contribution for one.
    pub(crate) fn into_contribution(
        self,
        superfile_id: Uuid,
        id_min: i128,
    ) -> Result<Option<Contribution>, TermIndexError> {
        let state = Arc::try_unwrap(self.inner)
            .map_err(|_| TermIndexError::Build("term head sink still in use".into()))?
            .into_inner()
            .map_err(|_| TermIndexError::Build("term head sink poisoned".into()))?;
        if !state.finished {
            return Ok(None);
        }
        let HeadSinkState {
            scratch,
            mut parts,
            scoring,
            ..
        } = state;
        parts.sort_by(|a, b| a.0.cmp(&b.0));
        let path = scratch.path().join(format!("{superfile_id}.terms"));
        let mut out = BufWriter::new(File::create(&path)?);
        let mut marks = Vec::new();
        let mut last_key = None;
        let mut base = 0u64;
        for (_, writer) in parts {
            let part = writer.finish()?;
            marks.extend(part.marks.into_iter().map(|(key, at)| (key, base + at)));
            last_key = part.last_key.or(last_key);
            let mut file = File::open(&part.path)?;
            base += io::copy(&mut file, &mut out)?;
            fs::remove_file(&part.path)?;
        }
        out.flush()?;
        // A range's reader finds its start by binary search over the marks.
        debug_assert!(
            marks.windows(2).all(|w| w[0].0 < w[1].0 && w[0].1 < w[1].1),
            "joined marks ascend by key and offset"
        );
        Ok(Some(Contribution {
            superfile_id,
            id_min,
            scoring,
            path,
            marks,
            last_key,
            _scratch: Some(Arc::new(scratch)),
        }))
    }
}

impl TermHeadSink for HeadSink {
    fn term(
        &mut self,
        column: &str,
        term: &str,
        facts: &TermHeadFacts<'_>,
    ) -> Result<(), BuildError> {
        let mut state = self
            .inner
            .lock()
            .map_err(|_| BuildError::Io(io::Error::other("term head sink poisoned")))?;
        let state = &mut *state;
        let part = match &state.current {
            Some((name, part)) if name == column => *part,
            _ => {
                let Some(id) = state.columns.get(column).copied() else {
                    return Ok(());
                };
                // The scoring is the column's, so a column change records
                // it once for the run of terms that follows.
                state.scoring.insert(
                    id,
                    ColumnScoring {
                        avgdl: facts.avgdl,
                        params: facts.params,
                        scored_docs: 0,
                    },
                );
                let prefix = id.term_key("");
                let part = match state.parts.iter().position(|(p, _)| *p == prefix) {
                    Some(part) => part,
                    None => {
                        let writer = ContributionWriter::create_part(
                            state.scratch.path(),
                            state.parts.len(),
                        )
                        .map_err(|e| BuildError::Io(io::Error::other(e.to_string())))?;
                        state.parts.push((prefix, writer));
                        state.parts.len() - 1
                    }
                };
                state.current = Some((column.to_owned(), part));
                part
            }
        };
        let (prefix, writer) = &mut state.parts[part];
        state.key.clear();
        state.key.extend_from_slice(prefix);
        state.key.extend_from_slice(term.as_bytes());
        writer
            .push_encoded(
                &state.key,
                facts.df,
                facts.bound,
                Location::from_dict_value(facts.entry).with_positions(facts.positions),
                facts.tail,
                facts.head,
                Some(facts.buckets),
            )
            .map_err(|e| BuildError::Io(io::Error::other(e.to_string())))
    }

    fn finish(&mut self) -> Result<(), BuildError> {
        let mut state = self
            .inner
            .lock()
            .map_err(|_| BuildError::Io(io::Error::other("term head sink poisoned")))?;
        for (_, writer) in &mut state.parts {
            writer
                .out
                .flush()
                .map_err(|e| BuildError::Io(io::Error::other(e.to_string())))?;
        }
        state.finished = true;
        Ok(())
    }
}

/// Every key a contribution file lists, in order.
#[cfg(test)]
pub(crate) fn contribution_keys(path: &Path) -> Result<Vec<Vec<u8>>, TermIndexError> {
    let mut reader = ContributionReader::open_at(path, 0)?;
    let mut keys = Vec::new();
    while let Some(record) = reader.next_in(None, None)? {
        keys.push(record.key);
    }
    Ok(keys)
}

/// Every record a contribution file lists, in order: its key, its
/// posting's df, bound and tail, and how many documents its head holds.
#[cfg(test)]
pub(crate) fn contribution_heads(
    path: &Path,
) -> Result<Vec<(Vec<u8>, u64, f32, f32, usize)>, TermIndexError> {
    let mut reader = ContributionReader::open_at(path, 0)?;
    let mut records = Vec::new();
    while let Some(record) = reader.next_in(None, None)? {
        records.push((
            record.key,
            record.posting.df,
            record.posting.bound,
            record.posting.tail,
            record.head.len(),
        ));
    }
    Ok(records)
}

/// The first record on which two contributions differ, described, or
/// `None` when they are the same record for record.
#[cfg(test)]
pub(crate) fn first_contribution_difference(
    a: &Path,
    b: &Path,
) -> Result<Option<String>, TermIndexError> {
    let (mut ra, mut rb) = (
        ContributionReader::open_at(a, 0)?,
        ContributionReader::open_at(b, 0)?,
    );
    let mut n = 0usize;
    loop {
        let (x, y) = (ra.next_in(None, None)?, rb.next_in(None, None)?);
        match (x, y) {
            (None, None) => return Ok(None),
            (Some(x), None) | (None, Some(x)) => {
                return Ok(Some(format!(
                    "record {n}: only one side has {:?}",
                    String::from_utf8_lossy(&x.key)
                )));
            }
            (Some(x), Some(y)) => {
                let same = x.key == y.key
                    && x.posting.df == y.posting.df
                    && x.posting.bound.to_bits() == y.posting.bound.to_bits()
                    && x.posting.tail.to_bits() == y.posting.tail.to_bits()
                    && x.posting.location == y.posting.location
                    && x.head == y.head;
                if !same {
                    return Ok(Some(format!(
                        "record {n} {:?} / {:?}: df {} vs {}, bound {:?} vs {:?}, tail {:?} vs {:?}, location {:?} vs {:?}, head {:?} vs {:?}",
                        String::from_utf8_lossy(&x.key),
                        String::from_utf8_lossy(&y.key),
                        x.posting.df,
                        y.posting.df,
                        x.posting.bound,
                        y.posting.bound,
                        x.posting.tail,
                        y.posting.tail,
                        x.posting.location,
                        y.posting.location,
                        &x.head[..x.head.len().min(6)],
                        &y.head[..y.head.len().min(6)],
                    )));
                }
            }
        }
        n += 1;
    }
}

/// A finished, spilled contribution. A copy shares the spill file, which
/// goes with the last copy.
#[derive(Debug, Clone)]
pub(crate) struct Contribution {
    /// The superfile these terms came from.
    pub(crate) superfile_id: Uuid,
    /// That superfile's smallest doc id.
    pub(crate) id_min: i128,
    /// Per column, the average length and parameters the superfile scores
    /// at: what its entries' keys and tails are computed at.
    pub(crate) scoring: BTreeMap<FieldId, ColumnScoring>,
    /// The spill file.
    pub(crate) path: PathBuf,
    /// Some records' keys with the offsets they start at, ascending, the
    /// first record's among them.
    pub(crate) marks: Vec<(Vec<u8>, u64)>,
    /// The last record's key; `None` when there are no records.
    pub(crate) last_key: Option<Vec<u8>>,
    /// The scratch directory holding it, when this contribution owns one;
    /// dropping the contribution's last copy removes both.
    _scratch: Option<Arc<TempDir>>,
}

/// Sequential reader over one spilled contribution.
struct ContributionReader {
    rd: BufReader<File>,
    buf: Vec<u8>,
}

/// One decoded record: the key, the posting (ordinal not yet set) and the
/// head as `(row, term frequency, length bucket)` in descending key.
struct Record {
    key: Vec<u8>,
    posting: Posting,
    head: Vec<(u32, u32, u8)>,
    /// `None` when the contribution did not record them.
    buckets: Option<BucketMaxTf>,
}

/// A contribution record's flag before its per-bucket maxima: absent.
const RECORD_BUCKETS_ABSENT: u8 = 0;
/// The record's per-bucket maxima follow.
const RECORD_BUCKETS_PRESENT: u8 = 1;

/// Largest byte length one encoded `u64` can occupy (10 × 7 bits).
const MAX_U64_VARINT_BYTES: usize = 10;

/// Read one LEB128 varint from a stream, with the bytes it took; `None`
/// at a clean end of file *before* the first byte. The bytes are decoded by
/// the crate's one varint reader, so a value the slice reader would refuse
/// is refused here too.
fn read_varint_stream(rd: &mut impl Read) -> io::Result<Option<(u64, usize)>> {
    let mut buf = [0u8; MAX_U64_VARINT_BYTES];
    let mut n = 0usize;
    loop {
        let mut b = [0u8; 1];
        if rd.read(&mut b)? == 0 {
            return match n {
                0 => Ok(None),
                _ => Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "varint cut short",
                )),
            };
        }
        if n == buf.len() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "varint too long",
            ));
        }
        buf[n] = b[0];
        n += 1;
        if b[0] & CONTINUATION_BIT == 0 {
            break;
        }
    }
    let mut at = 0usize;
    read_u64_varint(&buf[..n], &mut at)
        .map(|v| Some((v, n)))
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "varint overflows u64"))
}

impl ContributionReader {
    /// A reader whose first record starts at byte `offset`.
    fn open_at(path: &Path, offset: u64) -> Result<Self, TermIndexError> {
        let mut file = File::open(path)?;
        if offset > 0 {
            file.seek(SeekFrom::Start(offset))?;
        }
        Ok(Self {
            rd: BufReader::new(file),
            buf: Vec::new(),
        })
    }

    /// The next record whose key is in `start..end`, `None` past `end` or at
    /// end of file. A record before `start` is read up to its key and the
    /// rest skipped undecoded.
    fn next_in(
        &mut self,
        start: Option<&[u8]>,
        end: Option<&[u8]>,
    ) -> Result<Option<Record>, TermIndexError> {
        let malformed = |what: &str| TermIndexError::Malformed(format!("contribution {what}"));
        loop {
            let Some((record_len, _)) = read_varint_stream(&mut self.rd)? else {
                return Ok(None);
            };
            let (key_len, key_len_bytes) =
                read_varint_stream(&mut self.rd)?.ok_or_else(|| malformed("key length"))?;
            let rest = record_len
                .checked_sub(key_len_bytes as u64 + key_len)
                .ok_or_else(|| malformed("key"))?;
            let mut key = vec![0u8; key_len as usize];
            self.rd.read_exact(&mut key)?;
            if start.is_some_and(|s| key.as_slice() < s) {
                self.rd.seek_relative(rest as i64)?;
                continue;
            }
            if end.is_some_and(|e| key.as_slice() >= e) {
                return Ok(None);
            }
            self.buf.clear();
            self.buf.resize(rest as usize, 0);
            self.rd.read_exact(&mut self.buf)?;
            let mut at = 0usize;
            let posting = read_posting(&self.buf, &mut at)?;
            let head =
                read_head(&self.buf, &mut at).ok_or_else(|| malformed("head count or entry"))?;
            let flag = *self
                .buf
                .get(at)
                .ok_or_else(|| malformed("bucket maxima flag"))?;
            at += 1;
            let buckets = match flag {
                RECORD_BUCKETS_ABSENT => None,
                RECORD_BUCKETS_PRESENT => Some(BucketMaxTf::decode(&self.buf, &mut at)?),
                _ => return Err(malformed("bucket maxima flag")),
            };
            if at != self.buf.len() {
                return Err(malformed("record: trailing bytes"));
            }
            return Ok(Some(Record {
                key,
                posting,
                head,
                buckets,
            }));
        }
    }
}

/// A heap entry: the record's key, and which contribution it came from.
/// Ordered by key then ordinal so equal keys pop in ascending ordinal.
struct MergeHead {
    /// The key's first eight bytes, big-endian and zero-padded: most
    /// comparisons end here, short of a byte-wise compare of the keys.
    prefix: u64,
    key: Vec<u8>,
    ordinal: u32,
}

impl MergeHead {
    fn new(key: Vec<u8>, ordinal: u32) -> Self {
        let mut head = [0u8; 8];
        let len = key.len().min(8);
        head[..len].copy_from_slice(&key[..len]);
        Self {
            prefix: u64::from_be_bytes(head),
            key,
            ordinal,
        }
    }
}

impl PartialEq for MergeHead {
    fn eq(&self, other: &Self) -> bool {
        self.key == other.key && self.ordinal == other.ordinal
    }
}
impl Eq for MergeHead {}
impl PartialOrd for MergeHead {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for MergeHead {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.prefix
            .cmp(&other.prefix)
            .then_with(|| self.key.cmp(&other.key))
            .then(self.ordinal.cmp(&other.ordinal))
    }
}

/// A slice object past this size moves to a scratch file when the build
/// spills: a common term's level head is gigabytes on a large table, and
/// the object holding it is cut only after the term is written.
/// Small under test, so a fixture's objects take the spilled path.
const OBJECT_SPILL_BYTES: usize = if cfg!(test) { 4 << 10 } else { 64 << 20 };

/// The open slice's object as it grows — its terms' tier chunks and head
/// levels — hashed as it is written: in memory, or past
/// [`OBJECT_SPILL_BYTES`] in a scratch file when the build spills.
struct ObjectBuffer {
    mem: Vec<u8>,
    file: Option<(BufWriter<File>, PathBuf)>,
    hasher: blake3::Hasher,
    len: u64,
}

/// A finished slice object: resident, or in the scratch file it was
/// spilled to.
enum ObjectBytes {
    Resident(Vec<u8>),
    File(PathBuf, u64),
}

impl ObjectBuffer {
    fn new() -> Self {
        Self {
            mem: Vec::new(),
            file: None,
            hasher: blake3::Hasher::new(),
            len: 0,
        }
    }

    fn len(&self) -> u64 {
        self.len
    }

    /// Append `bytes`, moving to a file under `spill` once past the
    /// threshold when there is one.
    fn write(&mut self, bytes: &[u8], spill: Option<&TempDir>) -> io::Result<()> {
        self.hasher.update(bytes);
        self.len += bytes.len() as u64;
        if let Some((file, _)) = &mut self.file {
            return file.write_all(bytes);
        }
        self.mem.extend_from_slice(bytes);
        if self.mem.len() > OBJECT_SPILL_BYTES
            && let Some(dir) = spill
        {
            let path = dir.path().join(format!("object-{}", Uuid::new_v4()));
            let mut file = BufWriter::new(File::create(&path)?);
            file.write_all(&self.mem)?;
            self.mem = Vec::new();
            self.file = Some((file, path));
        }
        Ok(())
    }

    /// The object's hash and bytes, `None` when nothing was written; the
    /// buffer is left empty.
    fn finish(&mut self) -> io::Result<Option<(ContentHash, ObjectBytes)>> {
        let done = mem::replace(self, Self::new());
        if done.len == 0 {
            return Ok(None);
        }
        let hash = ContentHash(*done.hasher.finalize().as_bytes());
        let bytes = match done.file {
            None => ObjectBytes::Resident(done.mem),
            Some((file, path)) => {
                file.into_inner().map_err(|e| e.into_error())?.sync_data()?;
                ObjectBytes::File(path, done.len)
            }
        };
        Ok(Some((hash, bytes)))
    }
}

/// The slice under construction.
struct SliceBuilder {
    /// Keys arrive in order from the merge, so the dictionary streams into
    /// its final bytes and its size is known exactly as it grows.
    dict: TermBlockWriter<Vec<u8>>,
    postings: Vec<u8>,
    first_key: Option<Vec<u8>>,
    last_key: Vec<u8>,
    n_terms: usize,
}

impl SliceBuilder {
    fn new() -> Self {
        Self {
            dict: TermBlockWriter::new(Vec::new()),
            postings: Vec::new(),
            first_key: None,
            last_key: Vec::new(),
            n_terms: 0,
        }
    }

    fn add(&mut self, key: &[u8], run: &[u8]) {
        let at = self.postings.len() as u64;
        let len = push_checked_run(&mut self.postings, run);
        self.dict
            .insert_sorted(
                key,
                DictEntry::Pfor {
                    metadata_offset: at,
                    postings_length: len as u32,
                    short: false,
                },
            )
            .expect("Vec sink cannot fail");
        if self.first_key.is_none() {
            self.first_key = Some(key.to_vec());
        }
        self.last_key.clear();
        self.last_key.extend_from_slice(key);
        self.n_terms += 1;
    }

    /// The slice's size so far, its fixed-size header aside. Measured, not
    /// estimated: how much of a key front-coding keeps depends on the
    /// column, and a column of random keys shares almost no prefix, so a
    /// fixed guess undercounted those slices to about twice the target.
    fn encoded_bytes(&self) -> usize {
        self.postings.len() + self.dict.encoded_len()
    }

    /// The slice and its tier object, when its terms wrote any tier chunks.
    fn finish(self, tier: Option<ContentHash>) -> Option<(SliceRef, Vec<u8>)> {
        let first_key = self.first_key?;
        let dict = self.dict.finish().expect("Vec sink cannot fail");
        let (bytes, index_end) = encode_slice(&dict, &self.postings);
        let content_hash = ContentHash::of(&bytes);
        Some((
            SliceRef {
                first_key,
                last_key: self.last_key,
                content_hash,
                tier,
                len: bytes.len() as u64,
                index_end,
            },
            bytes,
        ))
    }
}

/// Cuts a stream of `(key, encoded run)` in key order into slices. The
/// build and the merge both write through it, so equal input gives equal
/// bytes.
struct LayerWriter {
    current: SliceBuilder,
    /// The open slice's object so far: its terms' tier chunks and head
    /// levels back to back.
    current_tier: ObjectBuffer,
    slices: Vec<SliceRef>,
    slice_bytes: Vec<(ContentHash, BuiltBytes)>,
    /// Where each cut slice and its tier object go at once, when set: in
    /// place of `slice_bytes` and `tier_bytes`, or beside them when
    /// `keeps_sent`.
    sink: Option<ObjectSink>,
    /// Whether the objects handed to `sink` are kept as well. A build's
    /// layer holds its own bytes, as a reserved layer must; a merge's
    /// objects are handed over and not kept.
    keeps_sent: bool,
    /// The tier objects of the slices cut so far, keyed by content hash.
    tier_bytes: Vec<(ContentHash, BuiltBytes)>,
    /// The tier objects this writer handed over so far. Two of its slices
    /// can cut the same tier bytes, which are one object under one file
    /// name, so a repeat is handed over once. Writers of other key ranges
    /// spill to their own directories, so a repeat across them is only a
    /// second store of the same bytes.
    tiers_cut: HashSet<ContentHash>,
    /// Where cut slices and tier objects are spilled, when they are.
    spill: Option<Arc<TempDir>>,
    target_bytes: usize,
    tier_entries_per_term: u64,
    /// Whether terms keep level heads.
    level_heads: bool,
    /// Entries a superfile keeps per term.
    head_depth: usize,
    /// The scoring an entry is keyed at, by superfile ordinal and column.
    scoring: ScoringOf,
    /// Terms gathered for the next parallel encoding batch, in key order.
    pending: Vec<TermInput>,
    /// Tier entries across `pending`, decoded or still to decode.
    pending_entries: usize,
    pool: Option<Arc<ThreadPool>>,
    /// How a merge renumbers the ordinals of the tiers it decodes; empty for
    /// a build, whose entries arrive numbered.
    ordinals: Arc<[Option<u32>]>,
    /// Seconds spent in the parallel encoding of batches (the writer's
    /// thread waits on each), in cutting slices, and the terms and tier
    /// entries written: reported per range by the merge.
    stats: WriterStats,
    /// Whether terms may splice their sources' tier blocks.
    splice: bool,
}

/// Whether a layer writer on this thread spreads a batch of terms over
/// `pool`, the pool it would install on. Only one off that pool's threads
/// does. A writer on one of them is one range of a build whose ranges are
/// the parallelism, and encodes on its own thread: a fan-out from there
/// waits by running whatever the pool holds — the build's other ranges —
/// and a range of a commit's layer took ten seconds of wall for a fraction
/// of one of work. A lone writer on another pool's thread, such as a small
/// fold's single range run on a reader-pool worker, has no ranges beside it
/// and still spreads.
fn spreads_batches(pool: &ThreadPool) -> bool {
    pool.current_thread_index().is_none()
}

/// What a layer writer spent its time on, for the merge's per-range
/// trace event.
#[derive(Debug, Default, Clone, Copy)]
struct WriterStats {
    encode_secs: f64,
    cut_secs: f64,
    terms: u64,
    entries: u64,
}

impl LayerWriter {
    fn new(policy: &BuildPolicy, scoring: ScoringOf) -> Result<Self, TermIndexError> {
        let spill = match policy.spill_to_disk {
            true => Some(Arc::new(scratch_dir(policy.scratch_root.as_deref())?)),
            false => None,
        };
        Ok(Self {
            current: SliceBuilder::new(),
            current_tier: ObjectBuffer::new(),
            slices: Vec::new(),
            slice_bytes: Vec::new(),
            tier_bytes: Vec::new(),
            tiers_cut: HashSet::new(),
            sink: None,
            keeps_sent: true,
            spill,
            target_bytes: policy.slice_target_bytes,
            tier_entries_per_term: policy.tier_entries_per_term,
            level_heads: policy.level_heads,
            head_depth: policy.head_depth_per_superfile.min(HEAD_DEPTH_MAX),
            scoring,
            pending: Vec::new(),
            pending_entries: 0,
            pool: policy.pool.clone(),
            ordinals: Arc::from(Vec::new()),
            stats: WriterStats::default(),
            splice: policy.splices_tiers(),
        })
    }

    /// A writer for a merge, renumbering decoded tiers through `ordinals`
    /// and keying entries by the policy's per-ordinal scoring.
    fn for_merge(policy: &BuildPolicy, ordinals: &[Option<u32>]) -> Result<Self, TermIndexError> {
        let scoring = scoring_lookup(Arc::clone(&policy.scoring_by_ordinal), 0);
        Ok(Self {
            ordinals: Arc::from(ordinals.to_vec()),
            keeps_sent: false,
            ..Self::new(policy, scoring)?
        })
    }

    /// Keep `bytes` resident, or spill them to `name` under the scratch
    /// directory when the build spills.
    fn keep(&self, name: &str, bytes: Vec<u8>) -> Result<BuiltBytes, TermIndexError> {
        match &self.spill {
            None => Ok(BuiltBytes::Resident(bytes)),
            Some(dir) => {
                let path = dir.path().join(name);
                fs::write(&path, &bytes)?;
                Ok(BuiltBytes::Spilled {
                    _dir: Arc::clone(dir),
                    path,
                    len: bytes.len(),
                })
            }
        }
    }

    /// Whether a run of `run_len` bytes starts a new slice.
    fn cuts_before(&self, run_len: usize) -> bool {
        self.current.n_terms > 0 && self.current.encoded_bytes() + run_len > self.target_bytes
    }

    /// The chunk list `chunks` get at the end of the open slice's tier
    /// object.
    fn refs_at(&self, chunks: &[EncodedChunk]) -> Vec<TierChunkRef> {
        let mut at = self.current_tier.len();
        chunks
            .iter()
            .map(|c| {
                let r = TierChunkRef {
                    offset: at,
                    len: c.bytes.len() as u64,
                    n_blocks: c.n_blocks,
                };
                at += r.len;
                r
            })
            .collect()
    }

    /// Place `chunks` at the end of the open slice's tier object, where
    /// [`Self::refs_at`] named them.
    fn place_chunks(&mut self, chunks: &[EncodedChunk]) -> io::Result<()> {
        for c in chunks {
            self.current_tier.write(&c.bytes, self.spill.as_deref())?;
        }
        Ok(())
    }

    /// Queue one term with its postings (ascending superfile) and the tier
    /// entries gathered for it, in any order. Terms are encoded in parallel
    /// a batch at a time and written in the order queued.
    fn add_term(
        &mut self,
        key: &[u8],
        postings: Vec<Posting>,
        entries: Vec<TierEntry>,
        sources: Vec<TierSource>,
        head: HeadInput,
    ) -> Result<(), TermIndexError> {
        self.stats.terms += 1;
        self.pending_entries += entries.len() + head.n_entries();
        for source in &sources {
            self.pending_entries += source
                .chunks
                .iter()
                .map(|c| c.n_blocks as usize * BLOCK_ENTRIES)
                .sum::<usize>();
        }
        self.pending.push(TermInput {
            key: key.to_vec(),
            postings,
            entries,
            sources,
            head,
        });
        if self.pending_entries >= ENCODE_BATCH_ENTRIES || self.pending.len() >= ENCODE_BATCH_TERMS
        {
            self.flush_pending()?;
        }
        Ok(())
    }

    /// Decode and encode the queued terms' tiers in parallel, then write
    /// each in order.
    fn flush_pending(&mut self) -> Result<(), TermIndexError> {
        let started = Instant::now();
        let batch = mem::take(&mut self.pending);
        self.stats.entries += self.pending_entries as u64;
        self.pending_entries = 0;
        let budget = self.tier_entries_per_term;
        let depth = self.head_depth;
        let heads = self.keeps_heads();
        let splice = self.splice;
        let ordinals = Arc::clone(&self.ordinals);
        let scoring = Arc::clone(&self.scoring);
        let one = |term: TermInput| {
            let column = FieldId::of_term_key(&term.key).unwrap_or(FieldId(u32::MAX));
            encode_term(
                term,
                budget,
                depth,
                heads,
                &ordinals,
                &|ordinal| scoring(ordinal, column),
                splice,
            )
        };
        let encoded = match self.pool.as_deref().filter(|pool| spreads_batches(pool)) {
            Some(pool) => pool.install(|| {
                batch
                    .into_par_iter()
                    .with_min_len(ENCODE_JOB_MIN_TERMS)
                    .map(one)
                    .collect::<Result<Vec<EncodedTerm>, TermIndexError>>()
            }),
            None => batch
                .into_iter()
                .map(one)
                .collect::<Result<Vec<EncodedTerm>, TermIndexError>>(),
        }?;
        self.stats.encode_secs += started.elapsed().as_secs_f64();
        for term in encoded {
            self.add_encoded(term)?;
        }
        Ok(())
    }

    /// Write one encoded term: its tier chunks, then its head's level
    /// segments, go in the object of the slice the term lands in, so a cut
    /// moves them to the fresh slice's object.
    fn add_encoded(&mut self, term: EncodedTerm) -> Result<(), TermIndexError> {
        let mut run = self.encode_placed(&term);
        if self.cuts_before(run.len()) {
            self.cut()?;
            run = self.encode_placed(&term);
        }
        if let Some(tier) = &term.tier {
            self.place_chunks(&tier.chunks)?;
        }
        if let Some(head) = &term.head {
            for (segment, _) in &head.segments {
                self.current_tier.write(segment, self.spill.as_deref())?;
            }
        }
        self.current.add(&term.key, &run);
        Ok(())
    }

    /// `term`'s run with its tier chunks and head levels named where they
    /// would land at the end of the open slice's object.
    fn encode_placed(&self, term: &EncodedTerm) -> Vec<u8> {
        let tier = term.tier.as_ref().map(|t| TierRef {
            chunks: self.refs_at(&t.chunks),
            inline: t.inline.clone(),
        });
        let head = term.head.as_ref().map(|h| {
            let mut at = self.current_tier.len()
                + term
                    .tier
                    .as_ref()
                    .map_or(0, |t| t.chunks.iter().map(|c| c.bytes.len() as u64).sum());
            HeadRef {
                floor: h.floor,
                buckets: h.buckets.clone(),
                levels: h
                    .segments
                    .iter()
                    .map(|(bytes, n_entries)| {
                        let level = LevelRef {
                            offset: at,
                            len: bytes.len() as u64,
                            n_entries: *n_entries,
                        };
                        at += level.len;
                        level
                    })
                    .collect(),
                inline: h.inline.clone(),
            }
        });
        encode_run(tier.as_ref(), head.as_ref(), &term.postings)
    }

    /// Encode one term here, on the writer's thread, as a batch would.
    fn encode_now(&self, term: TermInput) -> Result<EncodedTerm, TermIndexError> {
        let column = FieldId::of_term_key(&term.key).unwrap_or(FieldId(u32::MAX));
        encode_term(
            term,
            self.tier_entries_per_term,
            self.head_depth,
            self.keeps_heads(),
            &self.ordinals,
            &|ordinal| (self.scoring)(ordinal, column),
            self.splice,
        )
    }

    /// Whether this writer keeps level heads at all (see `encode_term`).
    fn keeps_heads(&self) -> bool {
        self.level_heads
    }

    /// Write a term whose level head is folded a block at a time: `next`
    /// yields the merged candidates in head order, of which the first
    /// `depth` are written as levels straight into the open slice's object
    /// after the term's tier chunks. The term starts a slice of its own
    /// when the open one has terms, so its head never lands in an object
    /// cut before its run. `floor` bounds what the sources left out of
    /// their heads; the first candidate past `depth` raises it.
    fn add_streamed_term(
        &mut self,
        term: EncodedTerm,
        depth: usize,
        mut floor: f32,
        buckets: Option<BucketMaxTf>,
        mut next: impl FnMut() -> Result<Option<KeyedEntry>, TermIndexError>,
    ) -> Result<(), TermIndexError> {
        self.flush_pending()?;
        if self.current.n_terms > 0 {
            self.cut()?;
        }
        let tier = term.tier.as_ref().map(|t| TierRef {
            chunks: self.refs_at(&t.chunks),
            inline: t.inline.clone(),
        });
        if let Some(t) = &term.tier {
            self.place_chunks(&t.chunks)?;
        }
        // A head of a few entries rides in the run, as a batch writes it.
        let mut first: Vec<KeyedEntry> = Vec::with_capacity(TIER_INLINE_MAX + 1);
        while first.len() <= TIER_INLINE_MAX && first.len() < depth {
            match next()? {
                Some(e) => first.push(e),
                None => break,
            }
        }
        // No candidate survived the renumbering: no head, as a batch has.
        if first.is_empty() {
            let run = encode_run(tier.as_ref(), None, &term.postings);
            self.current.add(&term.key, &run);
            return Ok(());
        }
        let mut levels = Vec::new();
        let mut inline = Vec::new();
        let complete_inline = first.len() <= TIER_INLINE_MAX;
        if complete_inline {
            if first.len() == depth
                && let Some(e) = next()?
            {
                floor = floor.max(e.key);
            }
            inline = first.iter().map(|k| k.entry).collect();
        } else {
            let (mut block, mut body, mut framed) =
                (Vec::with_capacity(BLOCK_ENTRIES), Vec::new(), Vec::new());
            let (mut written, mut level_start_n, mut level_size) = (0usize, 0usize, LEVEL0_ENTRIES);
            let mut level_start = self.current_tier.len();
            let mut pending = first.into_iter();
            loop {
                let e = match pending.next() {
                    Some(e) => Some(e),
                    None => next()?,
                };
                let Some(e) = e else { break };
                if written == depth {
                    floor = floor.max(e.key);
                    break;
                }
                block.push(e);
                written += 1;
                let level_full = written - level_start_n == level_size;
                if block.len() == BLOCK_ENTRIES || level_full {
                    framed.clear();
                    push_framed_block(&block, &mut body, &mut framed);
                    self.current_tier.write(&framed, self.spill.as_deref())?;
                    block.clear();
                }
                if level_full {
                    levels.push(LevelRef {
                        offset: level_start,
                        len: self.current_tier.len() - level_start,
                        n_entries: level_size as u32,
                    });
                    level_start = self.current_tier.len();
                    level_start_n = written;
                    level_size *= LEVEL_GROWTH;
                }
            }
            if !block.is_empty() {
                framed.clear();
                push_framed_block(&block, &mut body, &mut framed);
                self.current_tier.write(&framed, self.spill.as_deref())?;
            }
            if written > level_start_n {
                levels.push(LevelRef {
                    offset: level_start,
                    len: self.current_tier.len() - level_start,
                    n_entries: (written - level_start_n) as u32,
                });
            }
        }
        let head = HeadRef {
            floor,
            buckets,
            levels,
            inline,
        };
        let run = encode_run(tier.as_ref(), Some(&head), &term.postings);
        self.current.add(&term.key, &run);
        Ok(())
    }

    /// Cut the open slice, and its tier object when it has one. A spilled
    /// slice is named by its hash and its tier object by its own, as
    /// [`tier_path`] places them for a merge.
    fn cut(&mut self) -> Result<(), TermIndexError> {
        let started = Instant::now();
        let object = self.current_tier.finish()?;
        let tier = object.as_ref().map(|(hash, _)| *hash);
        if let Some((reference, bytes)) =
            mem::replace(&mut self.current, SliceBuilder::new()).finish(tier)
        {
            let object = match object {
                // Another slice cut the same bytes, already handed over.
                Some((hash, bytes)) if !self.tiers_cut.insert(hash) => {
                    if let ObjectBytes::File(path, _) = bytes {
                        // The scratch directory goes with the writer anyway.
                        let _ = fs::remove_file(path);
                    }
                    None
                }
                object => object,
            };
            if let Some((hash, bytes)) = object {
                let name = tier_file_name(&hash);
                let kept = match bytes {
                    ObjectBytes::Resident(bytes) => self.keep(&name, bytes)?,
                    ObjectBytes::File(path, len) => {
                        let dir = self.spill.as_ref().ok_or_else(|| {
                            TermIndexError::Build("a spilled object without its scratch".into())
                        })?;
                        let named = dir.path().join(&name);
                        fs::rename(&path, &named)?;
                        BuiltBytes::Spilled {
                            _dir: Arc::clone(dir),
                            path: named,
                            len: len as usize,
                        }
                    }
                };
                hand_over(
                    self.sink.as_ref(),
                    self.keeps_sent,
                    &mut self.tier_bytes,
                    ("tier", hash, kept),
                )?;
            }
            let kept = self.keep(&format!("{}.slice", reference.content_hash.to_hex()), bytes)?;
            hand_over(
                self.sink.as_ref(),
                self.keeps_sent,
                &mut self.slice_bytes,
                ("slice", reference.content_hash, kept),
            )?;
            self.slices.push(reference);
        }
        self.stats.cut_secs += started.elapsed().as_secs_f64();
        Ok(())
    }

    /// The layer, its slices and their tier objects, each tier object once
    /// under its own hash, and what the writer spent its time on.
    #[allow(clippy::type_complexity)]
    fn finish(
        mut self,
    ) -> Result<
        (
            Layer,
            Vec<(ContentHash, BuiltBytes)>,
            Vec<(ContentHash, BuiltBytes)>,
            WriterStats,
        ),
        TermIndexError,
    > {
        self.flush_pending()?;
        self.cut()?;
        Ok((
            Layer {
                slices: self.slices,
                ordinals: None,
                base: 0,
            },
            self.slice_bytes,
            self.tier_bytes,
            self.stats,
        ))
    }
}

/// Hand a cut object to `sink`, when there is one, and keep it in `kept`
/// when there is none or the writer keeps what it sends.
fn hand_over(
    sink: Option<&ObjectSink>,
    keeps_sent: bool,
    kept: &mut Vec<(ContentHash, BuiltBytes)>,
    (kind, hash, bytes): (&'static str, ContentHash, BuiltBytes),
) -> Result<(), TermIndexError> {
    let Some(sink) = sink else {
        kept.push((hash, bytes));
        return Ok(());
    };
    if keeps_sent {
        kept.push((hash, bytes.clone()));
    }
    sink.send((kind, hash, bytes)).map_err(|_| uploader_gone())
}

/// A finished build: the root and every slice, ready to be written.
pub(crate) struct Built {
    /// The root, not yet written.
    pub(crate) root: Root,
    /// Slice bytes keyed by content hash, in key order.
    pub(crate) slices: Vec<(ContentHash, BuiltBytes)>,
    /// The slices' tier objects, keyed by content hash.
    pub(crate) tiers: Vec<(ContentHash, BuiltBytes)>,
}

/// One merged layer: the superfiles it covers (in ordinal order, starting
/// at the base the caller passed), its slice list, and the slice bytes.
pub(crate) struct BuiltLayer {
    /// Superfiles this layer's postings name, in ordinal order.
    pub(crate) superfiles: Vec<Uuid>,
    /// Their smallest doc ids, parallel to `superfiles`.
    pub(crate) id_mins: Vec<i128>,
    /// The layer's slices, in key order.
    pub(crate) layer: Layer,
    /// Slice bytes keyed by content hash, in key order.
    pub(crate) slices: Vec<(ContentHash, BuiltBytes)>,
    /// The slices' tier objects, keyed by content hash.
    pub(crate) tiers: Vec<(ContentHash, BuiltBytes)>,
}

/// Merge contributions into a base root: one layer, ordinals from zero.
#[cfg(test)]
pub(crate) fn build(
    contributions: &[Contribution],
    policy: &BuildPolicy,
) -> Result<Built, TermIndexError> {
    build_onto(Root::default(), contributions, policy)
}

/// `base` with `contributions` merged into one more layer, whose
/// ordinals continue from `base`'s superfile count. Onto an empty root this
/// is a full build: one layer, ordinals from zero.
///
/// A change to what this writes reaches an existing table's next commit at
/// once, in the layer the commit adds; its older layers change only as
/// folds rewrite them, since optimize skips the rebuild when the index
/// already has a full build's shape. Roots from version 3 on, and their
/// slices, still load, and are read as their layout allows.
#[cfg_attr(
    feature = "detailed-tracing",
    tracing::instrument(skip_all, fields(inputs = contributions.len()))
)]
pub(crate) fn build_onto(
    mut base: Root,
    contributions: &[Contribution],
    policy: &BuildPolicy,
) -> Result<Built, TermIndexError> {
    let mut built = build_layer(contributions, policy, None)?;
    built
        .layer
        .place_at(base.superfiles.len() as u32, contributions.len() as u32);
    base.superfiles.extend(built.superfiles);
    base.id_mins.extend(built.id_mins);
    base.layers.push(built.layer);
    Ok(Built {
        root: base,
        slices: built.slices,
        tiers: built.tiers,
    })
}

/// Merge contributions into one layer of slices. Superfile ordinals
/// follow the order of `contributions` from zero: the layer stores them
/// relative to a base it is given when the root places it
/// ([`Layer::place_at`]), so it is built before that base is known.
///
/// With a `sink`, each slice and tier object is also handed to it as its
/// range cuts it, so it can upload while the other ranges still build; the
/// built layer keeps its own handles on them all the same.
pub(crate) fn build_layer(
    contributions: &[Contribution],
    policy: &BuildPolicy,
    sink: Option<&ObjectSink>,
) -> Result<BuiltLayer, TermIndexError> {
    let scoring = scoring_lookup(
        Arc::new(contributions.iter().map(|c| c.scoring.clone()).collect()),
        0,
    );
    let ranges = build_ranges(contributions, policy)?;
    let mut built = run_ranges(&ranges, policy, |start, end| {
        build_range(contributions, start, end, policy, &scoring, sink)
    })?;
    built.layer.ordinals = Some(0..contributions.len() as u32);
    Ok(BuiltLayer {
        superfiles: contributions.iter().map(|c| c.superfile_id).collect(),
        id_mins: contributions.iter().map(|c| c.id_min).collect(),
        layer: built.layer,
        slices: built.slices,
        tiers: built.tiers,
    })
}

/// Ranges a build from contributions is cut into at most. A range holds a
/// reader per contribution and the writer's open slice and tier chunk, a
/// few tens of megabytes, so a wide host's pool is the bound in practice
/// and this only keeps a very wide one to a few gigabytes. An optimize's
/// final build of 13 GB of contributions ran in 32 ranges of 7–9 s each on
/// a 180-thread pool under the merge's cap; its work is per posting, not
/// per byte, and spreads over whatever width it is given.
const BUILD_RANGES_MAX: usize = 256;

/// Bytes of contributions one key range of a layer build takes: a build of
/// `n` times this runs in `n` ranges side by side, up to the pool's width
/// and [`BUILD_RANGES_MAX`]. A commit's 5M-row append brings about 100 MiB
/// of contributions and built them on one writer for three to five
/// seconds while the pool idled; at this size it runs in a handful of
/// ranges, a rebuild over thousands of superfiles in the full width, and a
/// contribution set below one range's worth builds on one writer as before.
const BUILD_RANGE_BYTES: u64 = 16 * 1024 * 1024;

/// The key ranges a build of `contributions` is cut into (see
/// [`range_count`] and [`cut_ranges`]). A mark weighs the bytes up to its
/// contribution's next mark.
fn build_ranges(
    contributions: &[Contribution],
    policy: &BuildPolicy,
) -> Result<Vec<KeyRange>, TermIndexError> {
    let mut lens = Vec::with_capacity(contributions.len());
    for c in contributions {
        lens.push(fs::metadata(&c.path)?.len());
    }
    let bytes: u64 = lens.iter().sum();
    let want = build_range_count(policy, bytes)?;
    record("bytes", bytes);
    record("ranges", want as u64);
    if want <= 1 {
        return Ok(vec![(None, None)]);
    }
    let mut marks: Vec<(&[u8], u64)> = contributions
        .iter()
        .zip(&lens)
        .flat_map(|(c, &len)| {
            c.marks.iter().enumerate().map(move |(i, (key, at))| {
                let next = c.marks.get(i + 1).map_or(len, |m| m.1);
                (key.as_slice(), next.saturating_sub(*at))
            })
        })
        .collect();
    marks.sort_by(|a, b| a.0.cmp(b.0));
    Ok(cut_ranges(&marks, want))
}

/// Merge the keys in `start..end` of `contributions` into one run of
/// slices. A contribution whose keys miss the range is not opened; the
/// others start reading at their last mark at or before `start`.
fn build_range(
    contributions: &[Contribution],
    start: Option<&[u8]>,
    end: Option<&[u8]>,
    policy: &BuildPolicy,
    scoring: &ScoringOf,
    sink: Option<&ObjectSink>,
) -> Result<MergedLayer, TermIndexError> {
    let mut readers = Vec::with_capacity(contributions.len());
    let mut heap: BinaryHeap<Reverse<MergeHead>> = BinaryHeap::new();
    let mut pending: Vec<Option<PendingRecord>> = Vec::with_capacity(contributions.len());
    for (ordinal, c) in contributions.iter().enumerate() {
        let reaches = c
            .marks
            .first()
            .is_some_and(|(first, _)| end.is_none_or(|e| first.as_slice() < e))
            && c.last_key
                .as_ref()
                .is_some_and(|last| start.is_none_or(|s| last.as_slice() >= s));
        if !reaches {
            readers.push(None);
            pending.push(None);
            continue;
        }
        let offset = start.map_or(0, |s| {
            let at = c.marks.partition_point(|(key, _)| key.as_slice() <= s);
            at.checked_sub(1).map_or(0, |i| c.marks[i].1)
        });
        let mut rd = ContributionReader::open_at(&c.path, offset)?;
        match rd.next_in(start, end)? {
            Some(rec) => {
                heap.push(Reverse(MergeHead::new(rec.key, ordinal as u32)));
                pending.push(Some((rec.posting, rec.head, rec.buckets)));
            }
            None => pending.push(None),
        }
        readers.push(Some(rd));
    }

    let mut writer = LayerWriter::new(policy, scoring.clone())?;
    writer.sink = sink.cloned();
    let mut run: Vec<Posting> = Vec::new();
    let mut entries: Vec<TierEntry> = Vec::new();
    let mut head_input = HeadInput::default();
    let (mut n_terms, mut n_postings) = (0u64, 0u64);

    while let Some(Reverse(head)) = heap.pop() {
        let key = head.key;
        run.clear();
        entries.clear();
        n_terms += 1;
        let mut take = |ordinal: u32,
                        run: &mut Vec<Posting>,
                        head_input: &mut HeadInput,
                        pending: &mut Vec<Option<PendingRecord>>,
                        readers: &mut Vec<Option<ContributionReader>>,
                        heap: &mut BinaryHeap<Reverse<MergeHead>>|
         -> Result<(), TermIndexError> {
            let (mut p, h, buckets) = pending[ordinal as usize]
                .take()
                .expect("pending posting for heap head");
            p.superfile = ordinal;
            // A superfile's head is a candidate for the layer's; its tail
            // bounds what it left out.
            head_input.add_headless([p.tail].into_iter(), buckets.as_ref());
            entries.extend(h.iter().map(|&(doc_id, tf, len)| TierEntry {
                superfile: p.superfile,
                doc_id,
                tf,
                len,
            }));
            run.push(p);
            if let Some(next) = readers[ordinal as usize]
                .as_mut()
                .expect("a reader for each pending record")
                .next_in(None, end)?
            {
                heap.push(Reverse(MergeHead::new(next.key, ordinal)));
                pending[ordinal as usize] = Some((next.posting, next.head, next.buckets));
            }
            Ok(())
        };
        take(
            head.ordinal,
            &mut run,
            &mut head_input,
            &mut pending,
            &mut readers,
            &mut heap,
        )?;
        while let Some(Reverse(peek)) = heap.peek() {
            if peek.key != key {
                break;
            }
            let Reverse(next) = heap.pop().expect("peeked");
            take(
                next.ordinal,
                &mut run,
                &mut head_input,
                &mut pending,
                &mut readers,
                &mut heap,
            )?;
        }
        // Every posting keeps its location, however many superfiles the
        // term is in. A common term opens most of the table, and each open
        // that lacks a location reads the superfile's whole dictionary —
        // megabytes per superfile, per query, where the postings it wants
        // are kilobytes — so the location is worth most exactly where it
        // was once dropped.
        n_postings += run.len() as u64;
        writer.add_term(
            &key,
            mem::take(&mut run),
            mem::take(&mut entries),
            Vec::new(),
            mem::take(&mut head_input),
        )?;
    }
    let (layer, slices, tiers, _) = writer.finish()?;
    record("terms", n_terms);
    record("postings", n_postings);
    Ok(MergedLayer {
        layer,
        slices,
        tiers,
    })
}

/// A contribution record waiting on the merge heap: its posting, its
/// superfile head and its per-bucket maxima.
type PendingRecord = (Posting, Vec<(u32, u32, u8)>, Option<BucketMaxTf>);

/// Terms a merge cursor decodes from a slice at a time, so a cursor holds
/// one slice's bytes and a batch of decoded runs rather than the whole
/// slice decoded.
const MERGE_BATCH_TERMS: usize = 4096;

/// Decoded bytes a merge cursor's batch holds at most: half of what a fold
/// plans per cursor, leaving the rest for its tier windows. A term whose run
/// alone is larger is still decoded whole.
const MERGE_BATCH_BYTES: usize = (FOLD_CURSOR_BYTES / 2) as usize;

/// Where a merge reads a slice from.
#[derive(Debug, Clone)]
pub(crate) enum SliceSource {
    /// The slice's bytes as downloaded or spilled, its tier object beside it.
    Local(PathBuf),
    /// Fetched from storage as the merge reaches it.
    Remote(RemoteSlice),
}

/// A slice, with the key range its layer records for it, so a merge can be
/// range-cut and its sources selected without opening a slice.
#[derive(Debug, Clone)]
pub(crate) struct SliceFile {
    pub(crate) source: SliceSource,
    /// Smallest key the slice holds.
    pub(crate) first_key: Vec<u8>,
    /// Largest key the slice holds.
    pub(crate) last_key: Vec<u8>,
    /// What the ordinals stored in the slice are relative to: its layer's
    /// base.
    pub(crate) base: u32,
    /// The slice's tier object, when it has one.
    pub(crate) tier: Option<ContentHash>,
}

impl SliceFile {
    /// The slice's bytes and its tier object's, zero for a slice without one.
    fn lens(&self) -> io::Result<(u64, u64)> {
        match &self.source {
            SliceSource::Remote(remote) => Ok((remote.len, remote.tier_len)),
            SliceSource::Local(path) => Ok((
                fs::metadata(path)?.len(),
                self.tier_file()
                    .and_then(|tier| fs::metadata(tier).ok())
                    .map_or(0, |m| m.len()),
            )),
        }
    }

    /// Where a slice on local disk finds its tier object: beside it, named
    /// by the object's own hash. `None` for a streamed slice or one without
    /// a tier.
    fn tier_file(&self) -> Option<PathBuf> {
        match &self.source {
            SliceSource::Local(path) => Some(tier_path(path.parent()?, &self.tier?)),
            SliceSource::Remote(_) => None,
        }
    }
}

/// `path`'s bytes, mapped read-only; empty for an empty file, which cannot
/// be mapped.
fn map_file(path: &Path) -> io::Result<Bytes> {
    let file = File::open(path)?;
    if file.metadata()?.len() == 0 {
        return Ok(Bytes::new());
    }
    // SAFETY: the slice files are this merge's own scratch copies, written
    // before the merge starts and not changed or removed while it reads them.
    let map = unsafe { Mmap::map(&file)? };
    Ok(Bytes::from_owner(map))
}

/// Reads one layer's slices term by term in key order, from local disk or
/// streamed from storage.
pub(super) struct LayerCursor {
    /// What the ordinals in the files are relative to: their layer's base.
    base: u32,
    /// Slices not opened yet, in key order.
    files: VecDeque<SliceFile>,
    /// The next streamed slice, fetched while this one is read.
    next_fetch: Option<JoinHandle<Result<Bytes, TermIndexError>>>,
    /// The open slice's bytes, mapped rather than read, so the many cursors
    /// a merge of many layers keeps open hold their slices in page cache,
    /// which the kernel can drop and read back, not in the heap; empty
    /// before the first file.
    bytes: Bytes,
    /// The open slice's tier object and its length, opened on the first
    /// tier the slice yields; `None` until then and after every slice
    /// change.
    tier: Option<(File, u64)>,
    /// Where the open slice's tier object sits (see [`tier_path`]).
    tier_file: Option<PathBuf>,
    /// The open slice when streamed.
    remote: Option<RemoteSlice>,
    /// The streamed tier window after the one last read, fetched while
    /// the merge reads that one: where it starts and its length.
    next_window: Option<(u64, u64, JoinHandle<Result<Bytes, TermIndexError>>)>,
    /// Bytes the next streamed tier window asks for: doubled each time the
    /// window fetched ahead serves, from `remote_window_min` up to
    /// `remote_window_max`.
    remote_window: u64,
    remote_window_min: u64,
    remote_window_max: u64,
    /// The window of the tier object last read, and where it starts. A
    /// slice's chunks lie in key order, so a merge reads the object front
    /// to back and one window serves the terms that fall in it.
    window: Bytes,
    window_base: u64,
    /// Least bytes a window holds.
    window_bytes: u64,
    /// Decoded terms not handed out yet.
    batch: VecDeque<(Vec<u8>, Run)>,
    /// The last key decoded from the open slice, where the next batch
    /// resumes.
    last_key: Option<Vec<u8>>,
    /// The keys the cursor yields: from `start` on, when set, and short of
    /// `end`, when set.
    start: Option<Vec<u8>>,
    end: Option<Vec<u8>>,
    /// Seconds spent reading slice files and decoding batches, and
    /// reading tier windows, for the merge's per-range trace event.
    decode_secs: f64,
    read_secs: f64,
}

impl Drop for LayerCursor {
    fn drop(&mut self) {
        self.abort_fetches();
    }
}

impl LayerCursor {
    /// A cursor over `files` in key order, yielding the keys in
    /// `start..end` (either bound open when `None`), reading tier objects
    /// in windows of at least the policy's tier read window, and streamed
    /// ones in the policy's remote windows.
    pub(super) fn new(
        files: &[SliceFile],
        start: Option<&[u8]>,
        end: Option<&[u8]>,
        policy: &BuildPolicy,
    ) -> Self {
        Self {
            base: files.first().map_or(0, |f| f.base),
            files: files.iter().cloned().collect(),
            next_fetch: None,
            remote: None,
            next_window: None,
            remote_window: policy.remote_tier_window_bytes,
            remote_window_min: policy.remote_tier_window_bytes,
            remote_window_max: policy.remote_tier_window_max_bytes,
            bytes: Bytes::new(),
            tier: None,
            tier_file: None,
            window: Bytes::new(),
            window_base: 0,
            window_bytes: policy.tier_read_window_bytes,
            batch: VecDeque::new(),
            last_key: None,
            start: start.map(<[u8]>::to_vec),
            end: end.map(<[u8]>::to_vec),
            decode_secs: 0.0,
            read_secs: 0.0,
        }
    }

    /// Heap bytes held by the decoded terms not yet handed out.
    #[cfg(test)]
    pub(super) fn decoded_bytes(&self) -> usize {
        self.batch
            .iter()
            .map(|(key, run)| key.len() + run.decoded_bytes())
            .sum()
    }

    /// Stop the fetches started ahead of the merge.
    fn abort_fetches(&mut self) {
        if let Some(fetch) = self.next_fetch.take() {
            fetch.abort();
        }
        if let Some((_, _, fetch)) = self.next_window.take() {
            fetch.abort();
        }
    }

    /// The next term and its run, `None` once every slice is read or the
    /// range's end is reached.
    pub(super) fn next(&mut self) -> Result<Option<(Vec<u8>, Run)>, TermIndexError> {
        loop {
            if let Some(term) = self.batch.pop_front() {
                if self
                    .end
                    .as_deref()
                    .is_some_and(|end| term.0.as_slice() >= end)
                {
                    // Past the range: nothing later in this file or the
                    // files after it belongs to it.
                    self.batch.clear();
                    self.files.clear();
                    self.abort_fetches();
                    self.bytes = Bytes::new();
                    return Ok(None);
                }
                let (key, mut run) = term;
                rebase_run(&mut run, self.base);
                return Ok(Some((key, run)));
            }
            let started = Instant::now();
            if !self.bytes.is_empty() {
                let slice = Slice::open(&self.bytes)?;
                let batch = match (&self.last_key, &self.start) {
                    (None, Some(start)) => {
                        slice.terms_from(Some(start), MERGE_BATCH_TERMS, MERGE_BATCH_BYTES)?
                    }
                    _ => slice.terms_after(
                        self.last_key.as_deref(),
                        MERGE_BATCH_TERMS,
                        MERGE_BATCH_BYTES,
                    )?,
                };
                self.decode_secs += started.elapsed().as_secs_f64();
                if let Some((key, _)) = batch.last() {
                    self.last_key = Some(key.clone());
                    self.batch = batch.into();
                    continue;
                }
            }
            let Some(file) = self.files.pop_front() else {
                return Ok(None);
            };
            let tier_file = file.tier_file();
            // The tier window fetched ahead was the last slice's.
            if let Some((_, _, fetch)) = self.next_window.take() {
                fetch.abort();
            }
            self.remote_window = self.remote_window_min;
            match file.source {
                SliceSource::Remote(remote) => {
                    let fetch = match self.next_fetch.take() {
                        Some(fetch) => fetch,
                        None => remote.spawn_fetch(),
                    };
                    self.bytes = remote.wait(fetch)?;
                    self.next_fetch = self.files.front().and_then(|next| match &next.source {
                        SliceSource::Remote(remote) => Some(remote.spawn_fetch()),
                        SliceSource::Local(_) => None,
                    });
                    self.read_secs += started.elapsed().as_secs_f64();
                    self.tier_file = None;
                    self.remote = Some(remote);
                }
                SliceSource::Local(path) => {
                    self.bytes = map_file(&path)?;
                    self.decode_secs += started.elapsed().as_secs_f64();
                    self.tier_file = tier_file;
                    self.remote = None;
                }
            }
            self.tier = None;
            self.window = Bytes::new();
            self.window_base = 0;
            self.last_key = None;
        }
    }

    /// The bytes of the open slice's tier object that `chunks` lie in, and
    /// where they start: served from the window last read when it holds
    /// them, else from a fresh window of at least `window_bytes` starting
    /// at them. A run with a tier always comes from a slice that has one,
    /// so a missing file is an error, not an empty tier.
    ///
    /// A streamed window is not checked against the object's hash, which
    /// covers only the whole object, so every block of `chunks` is checked
    /// against its CRC before the merge decodes or carries it.
    fn tier_span(&mut self, chunks: &[TierChunkRef]) -> Result<(Bytes, u64), TermIndexError> {
        let (bytes, base) = self.read_tier_span(chunks)?;
        if self.remote.is_some() {
            for chunk in chunks {
                TierChunk::verify(chunk_bytes(&bytes, base, chunk)?, chunk.n_blocks)?;
            }
        }
        Ok((bytes, base))
    }

    /// The open slice's object, pinned for a head read past this term.
    fn object_reader(&self) -> Option<ObjectReader> {
        match (&self.remote, &self.tier_file) {
            (Some(remote), _) => Some(ObjectReader::Remote(remote.clone())),
            (None, Some(path)) => Some(ObjectReader::Local(path.clone())),
            (None, None) => None,
        }
    }

    /// [`LayerCursor::tier_span`] before the streamed chunks are checked.
    fn read_tier_span(&mut self, chunks: &[TierChunkRef]) -> Result<(Bytes, u64), TermIndexError> {
        let base = chunks.iter().map(|c| c.offset).min().unwrap_or(0);
        let end = chunks
            .iter()
            .try_fold(0u64, |end, c| Some(end.max(c.offset.checked_add(c.len)?)))
            .ok_or_else(|| TermIndexError::Malformed("tier chunk range".into()))?;
        let window_end = self.window_base + self.window.len() as u64;
        if base >= self.window_base && end <= window_end {
            return Ok((self.window.clone(), self.window_base));
        }
        let started = Instant::now();
        if let Some(remote) = &self.remote {
            let total = remote.tier_len;
            if end > total {
                return Err(TermIndexError::Malformed(
                    "tier chunk past its object".into(),
                ));
            }
            let window = self.window_bytes.max(self.remote_window);
            // The window fetched ahead serves when it holds the chunks, joined
            // to the current window's tail when the chunks start there; else
            // it is dropped unread and they are fetched now.
            let ahead = match self.next_window.take() {
                Some((at, len, fetch)) if at <= base && end <= at + len => {
                    Some((at, remote.wait(fetch)?))
                }
                Some((at, len, fetch))
                    if at == window_end
                        && base >= self.window_base
                        && base < window_end
                        && end <= at + len =>
                {
                    let tail = &self.window[(base - self.window_base) as usize..];
                    let next = remote.wait(fetch)?;
                    let mut joined = Vec::with_capacity(tail.len() + next.len());
                    joined.extend_from_slice(tail);
                    joined.extend_from_slice(&next);
                    Some((base, Bytes::from(joined)))
                }
                Some((_, _, fetch)) => {
                    fetch.abort();
                    None
                }
                None => None,
            };
            let (at, bytes) = match ahead {
                Some((at, bytes)) if end <= at + bytes.len() as u64 => {
                    self.remote_window = (self.remote_window * 2).min(self.remote_window_max);
                    (at, bytes)
                }
                _ => {
                    let want = (end - base).max(window).min(total - base);
                    (
                        base,
                        remote.wait(remote.spawn_tier_range(base..base + want))?,
                    )
                }
            };
            let next = at + bytes.len() as u64;
            if next < total {
                let end = (next + self.window_bytes.max(self.remote_window)).min(total);
                self.next_window = Some((next, end - next, remote.spawn_tier_range(next..end)));
            }
            self.window = bytes;
            self.window_base = at;
            self.read_secs += started.elapsed().as_secs_f64();
            return Ok((self.window.clone(), at));
        }
        if self.tier.is_none() {
            let path = self
                .tier_file
                .as_ref()
                .ok_or_else(|| TermIndexError::Build("tier read before any slice".into()))?;
            let file = File::open(path)?;
            let len = file.metadata()?.len();
            self.tier = Some((file, len));
        }
        let (file, len) = self.tier.as_mut().expect("opened above");
        if end > *len {
            return Err(TermIndexError::Malformed(
                "tier chunk past its object".into(),
            ));
        }
        let want = (end - base).max(self.window_bytes).min(*len - base);
        let mut bytes = vec![0u8; want as usize];
        file.seek(SeekFrom::Start(base))?;
        file.read_exact(&mut bytes)?;
        self.window = Bytes::from(bytes);
        self.window_base = base;
        self.read_secs += started.elapsed().as_secs_f64();
        Ok((self.window.clone(), base))
    }
}

/// Extension of a tier object's file on local disk, named by the object's
/// own hash (see [`tier_path`]).
const TIER_FILE_EXTENSION: &str = "tier";

/// Where a tier object sits on local disk once downloaded or spilled:
/// beside the slices that name it, by its own hash. Not by a slice's: a
/// slice's hash does not cover its tier, and two layers can write the same
/// slice over different tiers, whose best documents would then share a file.
pub(crate) fn tier_path(dir: &Path, tier: &ContentHash) -> PathBuf {
    dir.join(tier_file_name(tier))
}

/// The file name [`tier_path`] gives the tier object `tier`.
fn tier_file_name(tier: &ContentHash) -> String {
    format!("{}.{TIER_FILE_EXTENSION}", tier.to_hex())
}

/// The new ordinal of old ordinal `old` under `ordinals`; `None` for a
/// superfile that is gone, or padding.
fn renumber(ordinals: &[Option<u32>], old: u32) -> Option<u32> {
    *ordinals.get(old as usize)?
}

/// Turn the ordinals a run stores — its postings' and its inline tier
/// entries' — into the absolute ones they name, by its layer's `base`.
pub(crate) fn rebase_run(run: &mut Run, base: u32) {
    if base == 0 {
        return;
    }
    for p in &mut run.postings {
        p.superfile += base;
    }
    if let Some(tier) = &mut run.tier {
        for e in &mut tier.inline {
            e.superfile += base;
        }
    }
    if let Some(head) = &mut run.head {
        for e in &mut head.inline {
            e.superfile += base;
        }
    }
}

/// The per-ordinal scoring of a build's contributions, ordinals counted
/// from `base`; a superfile with none scores at the defaults.
fn scoring_lookup(table: Arc<Vec<BTreeMap<FieldId, ColumnScoring>>>, base: u32) -> ScoringOf {
    Arc::new(move |ordinal: u32, column| {
        ordinal
            .checked_sub(base)
            .and_then(|i| table.get(i as usize))
            .and_then(|columns| columns.get(&column).copied())
            .unwrap_or_default()
    })
}

/// The bytes of `chunk` in `object`, a span of its tier object starting
/// at offset `base`.
fn chunk_bytes<'a>(
    object: &'a [u8],
    base: u64,
    chunk: &TierChunkRef,
) -> Result<&'a [u8], TermIndexError> {
    span_bytes(object, base, chunk.offset, chunk.len)
}

/// Every entry of `chunks` in `object`, renumbered through `ordinals`;
/// entries of superfiles that are gone are dropped.
fn tier_entries(
    chunks: &[TierChunkRef],
    object: &[u8],
    base: u64,
    ordinal_base: u32,
    ordinals: &[Option<u32>],
    out: &mut Vec<TierEntry>,
) -> Result<(), TermIndexError> {
    let mut block = Vec::new();
    for chunk in chunks {
        let bytes = chunk_bytes(object, base, chunk)?;
        block.clear();
        TierChunk::open(bytes, chunk.n_blocks)?.entries(&mut block)?;
        out.extend(block.iter().filter_map(|e| {
            Some(TierEntry {
                superfile: renumber(ordinals, ordinal_base + e.superfile)?,
                ..*e
            })
        }));
    }
    Ok(())
}

/// Merge layers into one, in key ranges on the pool when the
/// sources are large (see [`key_ranges`]), renumbering every posting through
/// `ordinals`: a posting naming old ordinal `i` names `ordinals[i]` in the
/// result, and is dropped when that is `None` (a superfile that is gone, or
/// padding). `sources` holds each layer's slices in key order, each with
/// its tier object beside it (see [`tier_path`]). Tiers merge the same way:
/// their entries are pooled, renumbered and re-cut at the policy's budget.
///
/// Runs come out in ascending new ordinal and are cut into slices as
/// [`build_layer`] cuts them, with a cut at every range bound as well.
/// A merge in one range whose ordinals follow the order a build would give
/// its contributions writes the same bytes as that build; a range-cut one
/// writes the same terms, each with the same postings and tier entries,
/// in slices cut at the range bounds too.
#[cfg(test)]
pub(crate) fn merge_layers(
    sources: &[Vec<SliceFile>],
    ordinals: &[Option<u32>],
    policy: &BuildPolicy,
) -> Result<MergedLayer, TermIndexError> {
    merge_layers_into(sources, ordinals, policy, None)
}

/// The error a merge stops with once its uploader has failed and closed
/// the sink; the uploader reports the cause.
fn uploader_gone() -> TermIndexError {
    TermIndexError::Build("the term-index uploader stopped".into())
}

/// Where a merge hands each tier object and slice as it cuts them, by kind,
/// so they upload while the merge goes on.
pub(crate) type ObjectSink = UnboundedSender<(&'static str, ContentHash, BuiltBytes)>;

/// [`merge_layers`], handing each slice and tier object to `sink` as its
/// range writes it; the merged layer then holds none. A closed sink drops
/// them, and the uploader that closed it reports why.
pub(crate) fn merge_layers_into(
    sources: &[Vec<SliceFile>],
    ordinals: &[Option<u32>],
    policy: &BuildPolicy,
    sink: Option<&ObjectSink>,
) -> Result<MergedLayer, TermIndexError> {
    let ranges = detail_span!("fold.key_ranges").in_scope(|| key_ranges(sources, policy))?;
    // Each range merges the slices that reach into it, on its own writer.
    let mut merged = run_ranges(&ranges, policy, |start, end| {
        let in_range: Vec<Vec<SliceFile>> = sources
            .iter()
            .map(|files| {
                files
                    .iter()
                    .filter(|slice| slice_reaches(slice, start, end))
                    .cloned()
                    .collect()
            })
            .collect();
        merge_range(&in_range, start, end, ordinals, policy, sink)
    })?;
    merged.layer.ordinals = Some(ordinals_span(ordinals));
    Ok(merged)
}

/// The ordinals a merge through `ordinals` may name: from the smallest it
/// maps to past the largest, or empty when it keeps none. A fold that
/// knows its inputs' ranges narrows this to what they name.
fn ordinals_span(ordinals: &[Option<u32>]) -> Range<u32> {
    let mut kept = ordinals.iter().flatten();
    let Some(&first) = kept.next() else {
        return 0..0;
    };
    kept.fold(first..first + 1, |span, &o| {
        span.start.min(o)..span.end.max(o + 1)
    })
}

/// A key range: from its start, when set, short of its end, when set.
type KeyRange = (Option<Vec<u8>>, Option<Vec<u8>>);

/// Run `one` on each of `ranges` on the policy's pool, or the one range in
/// place, and join their outputs: they follow each other in key order,
/// which is what one writer over everything would have produced, slice cuts
/// aside.
fn run_ranges(
    ranges: &[KeyRange],
    policy: &BuildPolicy,
    one: impl Fn(Option<&[u8]>, Option<&[u8]>) -> Result<MergedLayer, TermIndexError> + Sync,
) -> Result<MergedLayer, TermIndexError> {
    #[cfg(test)]
    let one = |start: Option<&[u8]>, end: Option<&[u8]>| {
        let part = one(start, end);
        if let Some(hook) = &policy.after_range {
            (hook.0)();
        }
        part
    };
    if let [(start, end)] = ranges {
        return one(start.as_deref(), end.as_deref());
    }
    let parts = match policy.pool.as_deref() {
        // Each range a task of its own, this thread waiting here. A
        // commit's layer is built from a thread outside the pool, which
        // waits for its ranges and nothing else: under `install` the pool
        // thread that owned the build ran whatever else was queued while
        // its ranges ran, and with thirty appends in flight that was other
        // commits' piece builds — a layer took 7.7 s of wall for 1.8 s of
        // work, and every publish queued behind its ticket waited with it.
        // The fold at optimize calls this from a reader-pool worker, which
        // waits by running other queued jobs just as under `install`.
        Some(pool) => {
            let slots: Vec<Mutex<Option<Result<MergedLayer, TermIndexError>>>> =
                ranges.iter().map(|_| Mutex::new(None)).collect();
            let one = &one;
            let failed = &AtomicBool::new(false);
            pool.in_place_scope(|scope| {
                for ((start, end), slot) in ranges.iter().zip(&slots) {
                    scope.spawn(move |_| {
                        // A failed range ends the merge: ranges still queued
                        // do no work, so a failed fold stops early.
                        if failed.load(AtomicOrdering::Relaxed) {
                            return;
                        }
                        let _span = detail_span!(
                            "build.range",
                            start = start.as_ref().map_or(0, |key| key.len()),
                            terms = tracing::field::Empty,
                            postings = tracing::field::Empty,
                        )
                        .entered();
                        let part = one(start.as_deref(), end.as_deref());
                        if part.is_err() {
                            failed.store(true, AtomicOrdering::Relaxed);
                        }
                        *slot.lock().unwrap_or_else(PoisonError::into_inner) = Some(part);
                    });
                }
            });
            // Ranges skipped after a failure hold no result; the error
            // returned is the failure's.
            let mut parts = Vec::with_capacity(ranges.len());
            for slot in slots {
                if let Some(part) = slot.into_inner().unwrap_or_else(PoisonError::into_inner) {
                    parts.push(part?);
                }
            }
            if parts.len() < ranges.len() {
                return Err(TermIndexError::Build(
                    "a build range ended without a result".into(),
                ));
            }
            parts
        }
        None => ranges
            .par_iter()
            .map(|(start, end)| one(start.as_deref(), end.as_deref()))
            .collect::<Result<Vec<_>, _>>()?,
    };
    let mut layer = Layer::default();
    let mut slices = Vec::new();
    let mut tiers = Vec::new();
    for part in parts {
        layer.slices.extend(part.layer.slices);
        slices.extend(part.slices);
        tiers.extend(part.tiers);
    }
    Ok(MergedLayer {
        layer,
        slices,
        tiers,
    })
}

/// How many key ranges a build of `bytes` of contributions is cut into: the
/// policy's count when set, else one per [`BUILD_RANGE_BYTES`], at least
/// one and at most the pool's width and [`BUILD_RANGES_MAX`].
fn build_range_count(policy: &BuildPolicy, bytes: u64) -> Result<usize, TermIndexError> {
    let width = range_count(policy, 0, BUILD_RANGES_MAX, || Ok(bytes))?;
    if policy.merge_ranges.is_some() {
        return Ok(width);
    }
    let by_bytes = bytes.div_ceil(BUILD_RANGE_BYTES).max(1);
    Ok((by_bytes.min(width as u64)) as usize)
}

/// How many key ranges to cut work of `bytes` into: the policy's count when
/// set, one when the work is under `min_bytes`, else the pool's width, at
/// most `cap`.
fn range_count(
    policy: &BuildPolicy,
    min_bytes: u64,
    cap: usize,
    bytes: impl FnOnce() -> Result<u64, TermIndexError>,
) -> Result<usize, TermIndexError> {
    Ok(match policy.merge_ranges {
        Some(n) => n.max(1),
        None if bytes()? < min_bytes => 1,
        None => policy
            .pool
            .as_deref()
            .map_or_else(current_num_threads, ThreadPool::current_num_threads)
            .clamp(
                1,
                policy.merge_ranges_max.map_or(cap, |max| max.clamp(1, cap)),
            ),
    })
}

/// Cut `marks` — `(key, weight)` in ascending key — into up to `want`
/// ranges of about equal weight, cutting where the running weight crosses
/// each range's share. The smallest key is never a cut (every input may
/// start there), and no key is cut twice. One mark holding nearly all the
/// weight leaves no cut, and the work runs in one range.
fn cut_ranges<K: AsRef<[u8]>>(marks: &[(K, u64)], want: usize) -> Vec<KeyRange> {
    let total: u64 = marks.iter().map(|m| m.1).sum();
    if want <= 1 || marks.len() < 2 || total == 0 {
        return vec![(None, None)];
    }
    let n = want.min(marks.len());
    let share = total.div_ceil(n as u64);
    let mut cuts: Vec<&[u8]> = Vec::with_capacity(n);
    let mut acc = 0u64;
    let mut next_at = share;
    let first = marks[0].0.as_ref();
    for (key, weight) in marks {
        let key = key.as_ref();
        if key > first && acc >= next_at && cuts.last().is_none_or(|c| *c < key) {
            cuts.push(key);
            next_at = (acc / share + 1) * share;
            if cuts.len() + 1 >= n {
                break;
            }
        }
        acc += weight;
    }
    let mut ranges = Vec::with_capacity(cuts.len() + 1);
    let mut start: Option<Vec<u8>> = None;
    for cut in cuts {
        ranges.push((start.take(), Some(cut.to_vec())));
        start = Some(cut.to_vec());
    }
    ranges.push((start, None));
    ranges
}

/// Sources of at least this many bytes are merged in key ranges.
pub(crate) const MERGE_RANGE_MIN_BYTES: u64 = 64 * 1024 * 1024;
/// Slices per key range from which a merge cuts its ranges at one mark per
/// slice instead of reading each slice's dictionary.
pub(crate) const ONE_MARK_SLICES_PER_RANGE: usize = 64;

/// Whether a merge of `layers`, each as its slice count and bytes, in
/// `ranges` key ranges cuts them at one mark per slice: at least
/// `per_range` slices per range, and the layers of fewer slices than ranges
/// holding at most one range's share of the bytes. Such a layer's marks
/// lump its bytes at a few keys, so the cuts can't spread them.
pub(crate) fn one_mark_per_slice(layers: &[(usize, u64)], ranges: usize, per_range: usize) -> bool {
    let slices: usize = layers.iter().map(|&(slices, _)| slices).sum();
    let bytes: u64 = layers.iter().map(|&(_, bytes)| bytes).sum();
    let coarse: u64 = layers
        .iter()
        .filter(|&&(slices, _)| slices < ranges)
        .map(|&(_, bytes)| bytes)
        .sum();
    slices >= ranges.saturating_mul(per_range) && coarse.saturating_mul(ranges as u64) <= bytes
}
/// Runs read past a group's first block to find where its tier chunks
/// start, before the group joins the one before it.
const TIER_AT_SCAN_RUNS: usize = 8;
/// Marks a merge cuts each key range from, about: enough to place a cut
/// well within a range, few enough that sorting every slice's marks stays
/// cheap. A slice's dictionary blocks are grouped to keep its share.
pub(crate) const MARKS_PER_RANGE: usize = 2048;

/// Ranges a merge is cut into at most: each holds a cursor per layer
/// with a slice's bytes and a few tier windows resident, so the width is
/// bounded by memory as well as by threads.
pub(crate) const MERGE_RANGES_MAX: usize = 32;

/// Whether `slice` holds a key in `start..end`.
fn slice_reaches(slice: &SliceFile, start: Option<&[u8]>, end: Option<&[u8]>) -> bool {
    start.is_none_or(|s| slice.last_key.as_slice() >= s)
        && end.is_none_or(|e| slice.first_key.as_slice() < e)
}

/// The key ranges a merge of `sources` is cut into: one when the sources
/// are small or the policy says so, else up to the pool's width (at most
/// [`MERGE_RANGES_MAX`]), cut so that each range holds about the same
/// bytes of runs and tier chunks. The weights come from the slices'
/// dictionary block marks (see [`Slice::block_marks`]): a block's bytes
/// are what lies between its mark and the next, and a cut falls on a
/// block's first key. Cutting by slice count instead left the common
/// terms' ranges — a few thousand terms carrying most of the tier bytes —
/// in a handful of ranges that took the whole merge's wall time.
pub(crate) fn key_ranges(
    sources: &[Vec<SliceFile>],
    policy: &BuildPolicy,
) -> Result<Vec<KeyRange>, TermIndexError> {
    let files: Vec<&SliceFile> = sources.iter().flatten().collect();
    let slice_len = |file: &SliceFile| file.lens().map(|(slice, _)| slice);
    let want = range_count(policy, MERGE_RANGE_MIN_BYTES, MERGE_RANGES_MAX, || {
        let mut bytes = 0u64;
        for file in &files {
            bytes += slice_len(file)?;
        }
        Ok(bytes)
    })?;
    if want <= 1 {
        return Ok(vec![(None, None)]);
    }
    // Each slice's dictionary blocks, in groups of about its share of the
    // marks, weighed by the bytes of their runs and tier chunks. Only the
    // header and dictionary are read, and one run where a group starts
    // inside the slice to find its tier offset: the merge reads the
    // postings next, and a slice read whole here is read twice. A group
    // whose first runs carry no chunks joins the group before it.
    let per_slice = (want * policy.merge_marks_per_range)
        .div_ceil(files.len().max(1))
        .max(1);
    // One mark per slice needs no slice opened: its first key, weighed by
    // its bytes and its tier object's. It places the cuts finely enough
    // when there are a few dozen slices per range and the layers too
    // coarse to spread their marks over the key space hold little of the
    // bytes; a layer of one slice spanning every key puts its only mark at
    // the start.
    let mut layers = Vec::with_capacity(sources.len());
    for source in sources {
        let mut bytes = 0u64;
        for file in source {
            bytes += slice_len(file)?;
        }
        layers.push((source.len(), bytes));
    }
    if one_mark_per_slice(&layers, want, policy.one_mark_slices_per_range) {
        let mut marks = Vec::with_capacity(files.len());
        for file in &files {
            let (slice, tier) = file.lens()?;
            marks.push((file.first_key.clone(), slice + tier));
        }
        marks.sort_by(|a, b| a.0.cmp(&b.0));
        return Ok(cut_ranges(&marks, want));
    }
    // A fold streams only slices it cuts at one mark each, so every slice
    // here is on local disk.
    let weigh = |file: &SliceFile| -> Result<Vec<(Vec<u8>, u64)>, TermIndexError> {
        let SliceSource::Local(path) = &file.source else {
            return Err(TermIndexError::Build(
                "a streamed slice reached the dictionary cut".into(),
            ));
        };
        let handle = File::open(path)?;
        let read_at = |offset: u64, len: usize| -> Result<Vec<u8>, TermIndexError> {
            let mut bytes = vec![0u8; len];
            handle.read_exact_at(&mut bytes, offset)?;
            Ok(bytes)
        };
        let header = SliceHeader::decode(&read_at(0, SliceHeader::MAX_LEN)?)?;
        let bytes = read_at(0, header.postings_start() as usize)?;
        let dictionary = SliceDictionary::open(header, &bytes)?;
        let starts = dictionary.block_starts()?;
        let (_, tier_len) = file.lens()?;
        let group = starts.len().div_ceil(per_slice).max(1);
        // The tier offset where the group starting at block `from` begins.
        let tier_at = |from: usize| -> Result<Option<u64>, TermIndexError> {
            if tier_len == 0 {
                return Ok(Some(0));
            }
            for start in starts.iter().skip(from).take(TIER_AT_SCAN_RUNS) {
                let run = read_at(
                    dictionary.postings_start() + start.postings_at,
                    start.run_len as usize,
                )?;
                if let Some(at) = dictionary.tier_at(&run)? {
                    return Ok(Some(at));
                }
            }
            Ok(None)
        };
        // (first block, postings offset, tier offset) of each group.
        let mut cuts: Vec<(usize, u64, u64)> = vec![(0, 0, 0)];
        for from in (group..starts.len()).step_by(group) {
            if let Some(at) = tier_at(from)? {
                cuts.push((from, starts[from].postings_at, at));
            }
        }
        let ends = cuts
            .iter()
            .skip(1)
            .map(|&(_, postings, tier)| (postings, tier))
            .chain([(dictionary.postings_len(), tier_len)]);
        Ok(cuts
            .iter()
            .zip(ends)
            .filter_map(|(&(first, postings, tier), (postings_end, tier_end))| {
                let start = starts.get(first)?;
                let weight = postings_end.saturating_sub(postings) + tier_end.saturating_sub(tier);
                Some((start.key.clone(), weight))
            })
            .collect())
    };
    let weigh_all = || -> Result<Vec<Vec<(Vec<u8>, u64)>>, TermIndexError> {
        files.par_iter().map(|file| weigh(file)).collect()
    };
    let mut marks: Vec<(Vec<u8>, u64)> = match policy.pool.as_deref() {
        Some(pool) => pool.install(weigh_all)?,
        None => weigh_all()?,
    }
    .into_iter()
    .flatten()
    .collect();
    marks.sort_by(|a, b| a.0.cmp(&b.0));
    Ok(cut_ranges(&marks, want))
}

/// Merge the keys in `start..end` of `sources` into one run of slices.
fn merge_range(
    sources: &[Vec<SliceFile>],
    start: Option<&[u8]>,
    end: Option<&[u8]>,
    ordinals: &[Option<u32>],
    policy: &BuildPolicy,
    sink: Option<&ObjectSink>,
) -> Result<MergedLayer, TermIndexError> {
    let mut cursors: Vec<LayerCursor> = sources
        .iter()
        .map(|s| LayerCursor::new(s, start, end, policy))
        .collect();
    let mut pending: Vec<Option<Run>> = Vec::with_capacity(cursors.len());
    let mut heap: BinaryHeap<Reverse<MergeHead>> = BinaryHeap::new();
    for (source, cursor) in cursors.iter_mut().enumerate() {
        match cursor.next()? {
            Some((key, run)) => {
                heap.push(Reverse(MergeHead::new(key, source as u32)));
                pending.push(Some(run));
            }
            None => pending.push(None),
        }
    }

    let mut writer = LayerWriter::for_merge(policy, ordinals)?;
    writer.sink = sink.cloned();
    let mut run: Vec<Posting> = Vec::new();
    let mut sources: Vec<TierSource> = Vec::new();
    let mut entries: Vec<TierEntry> = Vec::new();
    let mut head_input = HeadInput::default();
    let mut streamed: Vec<HeadBlocks> = Vec::new();
    let started = Instant::now();
    let mut tier_bytes = 0u64;
    while let Some(Reverse(head)) = heap.pop() {
        let key = head.key;
        run.clear();
        sources.clear();
        entries.clear();
        streamed.clear();
        let mut next = Some(head.ordinal);
        while let Some(source) = next {
            let mut source_run = pending[source as usize]
                .take()
                .expect("pending run for heap head");
            match source_run.head.take() {
                Some(head) => {
                    head_input.floor = head_input.floor.max(head.floor);
                    head_input.add_buckets(head.buckets.as_ref());
                    head_input.inline.extend(head.inline.iter().filter_map(|e| {
                        Some(TierEntry {
                            superfile: renumber(ordinals, e.superfile)?,
                            ..*e
                        })
                    }));
                    let n: u64 = head.levels.iter().map(|l| u64::from(l.n_entries)).sum();
                    let reader = cursors[source as usize].object_reader();
                    if n > policy.head_stream_min_entries
                        && let Some(reader) = reader
                    {
                        streamed.push(HeadBlocks::new(
                            reader,
                            head.levels,
                            cursors[source as usize].base,
                        ));
                    } else if !head.levels.is_empty() {
                        let cursor = &mut cursors[source as usize];
                        let spans: Vec<TierChunkRef> = head
                            .levels
                            .iter()
                            .map(|l| TierChunkRef {
                                offset: l.offset,
                                len: l.len,
                                n_blocks: 0,
                            })
                            .collect();
                        let (bytes, base) = cursor.read_tier_span(&spans)?;
                        tier_bytes += spans.iter().map(|c| c.len).sum::<u64>();
                        head_input.sources.push(HeadSource {
                            bytes,
                            base,
                            levels: head.levels,
                            ordinal_base: cursor.base,
                        });
                    }
                }
                // A layer from before level heads names documents by row:
                // the term keeps no head until the index is rebuilt.
                None if !source_run.postings.is_empty() => head_input.blocked = true,
                None => {}
            }
            // A run without a tier contributes no entries; its postings
            // stand on their bounds in the merged term (see `encode_term`).
            if let Some(tier) = source_run.tier {
                if tier.chunks.is_empty() {
                    entries.extend(tier.inline.iter().filter_map(|e| {
                        Some(TierEntry {
                            superfile: renumber(ordinals, e.superfile)?,
                            ..*e
                        })
                    }));
                } else {
                    let cursor = &mut cursors[source as usize];
                    let (bytes, base) = cursor.tier_span(&tier.chunks)?;
                    tier_bytes += tier.chunks.iter().map(|c| c.len).sum::<u64>();
                    sources.push(TierSource {
                        bytes,
                        base,
                        chunks: tier.chunks,
                        ordinal_base: cursor.base,
                    });
                }
            }
            // A layer of the layout before tiers bounds a posting by a
            // score at the superfile's own idf; it is written on as the
            // key the current layout stores.
            let legacy = source_run.legacy_bound;
            let column = FieldId::of_term_key(&key).unwrap_or(FieldId(u32::MAX));
            run.extend(source_run.postings.into_iter().filter_map(|mut p| {
                p.superfile = renumber(ordinals, p.superfile)?;
                if legacy {
                    let n = (writer.scoring)(p.superfile, column).scored_docs;
                    p.bound = legacy_bound_as_key(p.bound, p.df, n);
                }
                Some(p)
            }));
            if let Some((key, next_run)) = cursors[source as usize].next()? {
                heap.push(Reverse(MergeHead::new(key, source)));
                pending[source as usize] = Some(next_run);
            }
            next = match heap.peek() {
                Some(Reverse(peek)) if peek.key == key => {
                    heap.pop().map(|Reverse(head)| head.ordinal)
                }
                _ => None,
            };
        }
        if run.is_empty() {
            continue;
        }
        run.sort_unstable_by_key(|p| p.superfile);
        if !streamed.is_empty()
            && !head_input.headless
            && !head_input.blocked
            && writer.keeps_heads()
        {
            let input = mem::take(&mut head_input);
            let df: u64 = run.iter().map(|p| p.df).sum();
            let term = writer.encode_now(TermInput {
                key: key.clone(),
                postings: mem::take(&mut run),
                entries: mem::take(&mut entries),
                sources: mem::take(&mut sources),
                head: HeadInput::default(),
            })?;
            fold_streamed_head(
                &mut writer,
                term,
                df,
                input,
                mem::take(&mut streamed),
                ordinals,
            )?;
            continue;
        }
        // A head too small to stream was read whole after all.
        for blocks in streamed.drain(..) {
            head_input.sources.push(HeadSource::whole(blocks)?);
        }
        writer.add_term(
            &key,
            mem::take(&mut run),
            mem::take(&mut entries),
            mem::take(&mut sources),
            mem::take(&mut head_input),
        )?;
    }
    let (layer, slices, tiers, stats) = writer.finish()?;
    debug!(
        target: "term_index::fold",
        start = %String::from_utf8_lossy(start.unwrap_or(b"")),
        end = %String::from_utf8_lossy(end.unwrap_or(b"")),
        secs = started.elapsed().as_secs_f64(),
        decode_secs = cursors.iter().map(|c| c.decode_secs).sum::<f64>(),
        read_secs = cursors.iter().map(|c| c.read_secs).sum::<f64>(),
        tier_mib = tier_bytes as f64 / (1024.0 * 1024.0),
        encode_secs = stats.encode_secs,
        cut_secs = stats.cut_secs,
        terms = stats.terms,
        entries = stats.entries,
        out_slices = slices.len(),
        "fold range"
    );
    Ok(MergedLayer {
        layer,
        slices,
        tiers,
    })
}

/// Write `term` with its level head merged from `streams`, each a source's
/// head read a block at a time, and `input`'s heads small enough to read
/// whole: a k-way merge in head order, cut at the depth the term's
/// document count asks for.
fn fold_streamed_head(
    writer: &mut LayerWriter,
    term: EncodedTerm,
    df: u64,
    input: HeadInput,
    mut streams: Vec<HeadBlocks>,
    ordinals: &[Option<u32>],
) -> Result<(), TermIndexError> {
    let column = FieldId::of_term_key(&term.key).unwrap_or(FieldId(u32::MAX));
    let scoring_by_ordinal = Arc::clone(&writer.scoring);
    let scoring = move |ordinal: u32| scoring_by_ordinal(ordinal, column);
    // The small heads, decoded whole into one sorted stream.
    let mut entries = input.inline.clone();
    for source in &input.sources {
        source.entries(ordinals, &mut entries)?;
    }
    let mut small: Vec<KeyedEntry> = entries.into_iter().map(|e| keyed(e, &scoring)).collect();
    small.sort_unstable_by(head_order);
    let mut small = small.into_iter();
    let small_stream = streams.len();
    let mut heap: BinaryHeap<StreamHead> = BinaryHeap::with_capacity(streams.len() + 1);
    for (i, stream) in streams.iter_mut().enumerate() {
        if let Some(e) = stream.next(ordinals, &scoring)? {
            heap.push(StreamHead(e, i));
        }
    }
    if let Some(e) = small.next() {
        heap.push(StreamHead(e, small_stream));
    }
    let next = || -> Result<Option<KeyedEntry>, TermIndexError> {
        let Some(StreamHead(e, i)) = heap.pop() else {
            return Ok(None);
        };
        let refill = match i == small_stream {
            true => small.next(),
            false => streams[i].next(ordinals, &scoring)?,
        };
        if let Some(r) = refill {
            heap.push(StreamHead(r, i));
        }
        Ok(Some(e))
    };
    let depth = head_depth(df) as usize;
    writer.add_streamed_term(term, depth, input.floor, input.buckets, next)
}

/// What [`merge_layers`] produces: the layer and the bytes it names.
pub(crate) struct MergedLayer {
    pub(crate) layer: Layer,
    pub(crate) slices: Vec<(ContentHash, BuiltBytes)>,
    pub(crate) tiers: Vec<(ContentHash, BuiltBytes)>,
}

#[cfg(test)]
mod contribution_mark_tests {
    use rayon::ThreadPoolBuilder;

    use super::*;
    use crate::superfile::fts::bm25::Bm25Params;

    /// Once a range fails, the ranges still queued do no work, and the
    /// error returned is the failure's.
    #[test]
    fn run_ranges_starts_no_range_after_one_fails() {
        let pool = Arc::new(
            ThreadPoolBuilder::new()
                .num_threads(2)
                .build()
                .expect("pool"),
        );
        let policy = BuildPolicy {
            pool: Some(pool),
            ..BuildPolicy::default()
        };
        let ranges: Vec<KeyRange> = (0..32u8)
            .map(|i| ((i > 0).then(|| vec![i]), (i < 31).then(|| vec![i + 1])))
            .collect();
        let ran = std::sync::atomic::AtomicUsize::new(0);
        let result = run_ranges(&ranges, &policy, |_, _| {
            ran.fetch_add(1, AtomicOrdering::Relaxed);
            std::thread::sleep(std::time::Duration::from_millis(20));
            Err(TermIndexError::Build("range failed".into()))
        });
        let error = result.err().expect("the merge fails").to_string();
        assert!(error.contains("range failed"), "{error}");
        let ran = ran.load(AtomicOrdering::Relaxed);
        assert!(ran < ranges.len(), "every range ran: {ran}");
    }

    /// A contribution gathered through a [`HeadSink`] from two columns, ids
    /// 3 and 12, with 3's terms handed over first: `"12\x1f…"` sorts before
    /// `"3\x1f…"`, so the parts are reordered when they are joined.
    fn two_column_contribution() -> Contribution {
        let columns = HashMap::from([
            ("three".to_owned(), FieldId(3)),
            ("twelve".to_owned(), FieldId(12)),
        ]);
        let mut sink = HeadSink::new(columns, None).expect("sink");
        let head: Vec<(u32, u32, u8)> = (0..8).map(|row| (row, 1 + row % 3, 4)).collect();
        let mut facts = Vec::new();
        push_head(&mut facts, head.iter().copied());
        for column in ["three", "twelve"] {
            for i in 0..300 {
                sink.term(
                    column,
                    &format!("term{i:04}"),
                    &TermHeadFacts {
                        df: head.len() as u64,
                        bound: 0.5,
                        entry: DictEntry::Pfor {
                            metadata_offset: i * 64,
                            postings_length: 64,
                            short: true,
                        },
                        head: &facts,
                        tail: 0.1,
                        avgdl: 4.0,
                        params: Bm25Params::default(),
                        buckets: &[],
                        positions: None,
                    },
                )
                .expect("term");
            }
        }
        sink.finish().expect("finish");
        sink.into_contribution(Uuid::from_u128(7), 0)
            .expect("join")
            .expect("the sink was finished")
    }

    /// A head handed over already encoded, as a superfile build's encoders
    /// hand it, writes the record the same head handed over as documents
    /// writes, byte for byte, and reads back as those documents. Heads run
    /// from empty to several documents, with rows and term frequencies
    /// across the varint widths.
    #[test]
    fn an_encoded_head_writes_the_record_its_documents_write() {
        /// Terms written, each with its own head.
        const TERMS: u32 = 40;
        /// Values spanning one to five varint bytes.
        const WIDTHS: [u32; 5] = [0, 127, 128, 16_384, u32::MAX];
        let heads: Vec<Vec<(u32, u32, u8)>> = (0..TERMS)
            .map(|t| {
                (0..t % 7)
                    .map(|d| {
                        let row = WIDTHS[((t + d) % 5) as usize];
                        let tf = WIDTHS[((t * 3 + d) % 5) as usize].max(1);
                        (row, tf, (t * 31 + d) as u8)
                    })
                    .collect()
            })
            .collect();
        let dir = TempDir::new().expect("tempdir");
        let write = |name: &str, encoded: bool| {
            let mut w = ContributionWriter::create(&dir.path().join(name), Uuid::from_u128(9), 0)
                .expect("writer");
            let mut facts = Vec::new();
            for (t, head) in heads.iter().enumerate() {
                let key = format!("term{t:04}");
                let location = Location::Pfor {
                    offset: t as u64 * 64,
                    len: 64,
                    positions: None,
                };
                let pushed = match encoded {
                    true => {
                        facts.clear();
                        push_head(&mut facts, head.iter().copied());
                        w.push_encoded(
                            key.as_bytes(),
                            1 + t as u64,
                            0.5,
                            location,
                            0.1,
                            &facts,
                            None,
                        )
                    }
                    false => w.push(key.as_bytes(), 1 + t as u64, 0.5, location, 0.1, head),
                };
                pushed.expect("push");
            }
            w.finish().expect("finish")
        };
        let (from_docs, from_encoded) = (write("docs", false), write("encoded", true));
        assert_eq!(
            fs::read(&from_encoded.path).expect("read"),
            fs::read(&from_docs.path).expect("read"),
            "the same record bytes"
        );
        let mut rd = ContributionReader::open_at(&from_encoded.path, 0).expect("open");
        for (t, head) in heads.iter().enumerate() {
            let rec = rd.next_in(None, None).expect("read").expect("a record");
            assert_eq!(rec.key, format!("term{t:04}").into_bytes());
            assert_eq!(&rec.head, head, "term {t}");
        }
        assert!(rd.next_in(None, None).expect("read").is_none());
    }

    /// Every mark of a contribution joined from parts names the record at
    /// its offset: the parts are joined in key order and each part's marks
    /// shifted by the bytes before it.
    #[test]
    fn a_joined_contributions_marks_name_the_records_at_their_offsets() {
        let c = two_column_contribution();
        assert!(c.marks.len() >= 8, "{} marks", c.marks.len());
        assert!(
            c.marks[0].0.starts_with(b"12\x1f"),
            "column 12's terms come first in key order"
        );
        assert!(
            c.marks.iter().any(|(key, _)| key.starts_with(b"3\x1f")),
            "the second part is marked too"
        );
        assert!(
            c.marks
                .windows(2)
                .all(|w| w[0].0 < w[1].0 && w[0].1 < w[1].1),
            "marks ascend by key and offset"
        );
        for (key, at) in &c.marks {
            let rec = ContributionReader::open_at(&c.path, *at)
                .expect("open")
                .next_in(None, None)
                .expect("read")
                .expect("a record at the mark");
            assert_eq!(&rec.key, key, "the record at offset {at}");
        }
        assert_eq!(
            c.last_key.as_deref(),
            Some(FieldId(3).term_key("term0299").as_slice()),
            "the last key is the last part's"
        );
    }

    /// A reader asked for `start..end` skips the records before `start`
    /// and stops at `end`, from any mark at or before `start`.
    #[test]
    fn a_range_reader_yields_exactly_the_keys_in_its_range() {
        let c = two_column_contribution();
        let all: Vec<Vec<u8>> = {
            let mut rd = ContributionReader::open_at(&c.path, 0).expect("open");
            std::iter::from_fn(|| rd.next_in(None, None).expect("read").map(|r| r.key)).collect()
        };
        let (start, end) = (all[150].clone(), all[450].clone());
        for (_, at) in c
            .marks
            .iter()
            .filter(|(key, _)| key.as_slice() <= start.as_slice())
        {
            let mut rd = ContributionReader::open_at(&c.path, *at).expect("open");
            let got: Vec<Vec<u8>> = std::iter::from_fn(|| {
                rd.next_in(Some(&start), Some(&end))
                    .expect("read")
                    .map(|r| r.key)
            })
            .collect();
            assert_eq!(got, all[150..450], "from the mark at {at}");
        }
    }

    /// A writer spreads its batches over its pool from any thread but that
    /// pool's own: on one of them it is one range of a build whose ranges
    /// are the parallelism, and encodes on that thread. A thread of another
    /// pool, where a small fold's single range runs, still spreads.
    #[test]
    fn a_writer_spreads_its_batches_unless_on_its_own_pool() {
        let writer_pool = ThreadPoolBuilder::new()
            .num_threads(2)
            .build()
            .expect("writer pool");
        let other_pool = ThreadPoolBuilder::new()
            .num_threads(2)
            .build()
            .expect("other pool");
        assert!(
            spreads_batches(&writer_pool),
            "the test thread is on no pool"
        );
        assert!(
            !writer_pool.install(|| spreads_batches(&writer_pool)),
            "a thread of the writer's own pool encodes on itself"
        );
        assert!(
            other_pool.install(|| spreads_batches(&writer_pool)),
            "a thread of another pool spreads over the writer's"
        );
    }

    #[test]
    fn build_range_count_follows_the_contribution_bytes_up_to_the_pool() {
        let pool = Arc::new(
            ThreadPoolBuilder::new()
                .num_threads(8)
                .build()
                .expect("pool"),
        );
        let policy = BuildPolicy {
            pool: Some(pool),
            ..BuildPolicy::default()
        };
        // Below one range's worth: one writer, as before.
        assert_eq!(
            build_range_count(&policy, BUILD_RANGE_BYTES / 2).expect("count"),
            1
        );
        // A commit's ~100 MiB of contributions: one range per BUILD_RANGE_BYTES.
        assert_eq!(
            build_range_count(&policy, 7 * BUILD_RANGE_BYTES).expect("count"),
            7
        );
        // Never more ranges than the pool has threads.
        assert_eq!(
            build_range_count(&policy, 1000 * BUILD_RANGE_BYTES).expect("count"),
            8
        );
        // An explicit count from the policy wins.
        let fixed = BuildPolicy {
            merge_ranges: Some(3),
            ..policy
        };
        assert_eq!(
            build_range_count(&fixed, BUILD_RANGE_BYTES / 2).expect("count"),
            3
        );
    }
}
