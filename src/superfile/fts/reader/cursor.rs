// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! Low-level FTS posting cursors: the parsed per-term header/skip table
//! ([`TermMeta`], [`BlockMeta`]) and the block-at-a-time [`TermCursor`]
//! the scorers, phrase walk, and count kernels drive. Scoped `pub(super)`
//! to the `reader/` module — never referenced outside the FTS layer.

use std::{
    collections::HashMap,
    ops::Range,
    sync::{
        Arc, Mutex, PoisonError,
        atomic::{AtomicUsize, Ordering as AtomicOrdering},
    },
};

use bytes::Bytes;
use wide::i32x8;

use super::{
    bounds::BoundDecoder,
    core::{TermIdf, read_u32_le, read_u64_le, short_body_malformed},
    count_work,
    metadata::ColumnMeta,
};
#[cfg(target_arch = "x86_64")]
use crate::superfile::fts::posting::ENCODING_BITSET;
use crate::superfile::{
    ReadError,
    error::FtsError,
    format::{
        self,
        fts::{U32_BYTES, U64_BYTES, coarse_slot, skip_entry, term_meta},
    },
    fts::{
        bm25,
        builder::{TERM_META_POSITIONAL_SIZE, TERM_META_SIZE},
        posting::{
            BLOCK_LEN, BlockHeader, ENCODING_RUN, SUB_BLOCK_LEN, block_lanes, decode_block,
            decode_block_doc_ids, decode_block_tfs, dense_next_doc, dense_tf_at, is_dense_encoding,
        },
        short::decode_short,
    },
    load_watch::LoadWatch,
};

/// Parsed per-(column, term) metadata header from the postings
/// region. The byte layout is documented once, on the writer side —
/// see [`TERM_META_SIZE`] in `builder.rs` — this struct is its
/// read-side mirror and must stay in sync with that doc.
///
/// [`TermMeta::parse`] is the single place that validates untrusted
/// offsets (the dictionary entry points here) against the postings region:
/// both the fixed 20-byte header and the skip table it declares are
/// bounds-checked before any caller touches a byte. Both the
/// single-term BMW path and [`TermCursor::new`] go through here, so
/// the header layout is interpreted in exactly one spot.
#[derive(Debug, Copy, Clone)]
pub(super) struct TermMeta {
    /// Document frequency — number of docs containing the term.
    pub(super) df: u64,
    /// Number of PFOR blocks (= number of skip-table entries).
    pub(super) num_blocks: usize,
    /// Absolute offset (within the postings region) of the first
    /// skip-table entry: `metadata_offset + TERM_META_SIZE`.
    pub(super) skip_start: usize,
    /// This term's byte offset in the positions region (positional
    /// columns; zero otherwise).
    pub(super) positions_offset: u64,
    /// Byte length of this term's position groups (positional columns;
    /// zero otherwise).
    pub(super) positions_length: u32,
    /// Absolute offset (within the postings region) of the coarse
    /// block-max table — `ceil(num_blocks / COARSE_BLOCK_MAX_SPAN)`
    /// slots at the tail of the term region.
    pub(super) coarse_start: usize,
    /// Whether this term carries a coarse block-max table: every
    /// long-form term does, a short-form term has none.
    pub(super) has_coarse: bool,
    /// A short-form term (`fts::short`): one block, no header, skip
    /// table or coarse table in its bytes. Only `df`,
    /// `num_blocks == 1` and the positions fields are meaningful; the
    /// per-block accessors that read the skip table must not be called.
    /// Its one block's position group starts at offset 0 of the term's
    /// positions bytes.
    pub(super) short: bool,
    /// Bytes per skip entry on this column.
    skip_entry_bytes: usize,
}

impl TermMeta {
    /// Parse + bounds-validate the header and its skip table.
    /// Returns `Err` (never panics) on a corrupt or malicious
    /// `metadata_offset` — the crate-wide "untrusted input yields
    /// `Err`, not a slice-index panic" rule.
    pub(super) fn parse(
        postings: &[u8],
        metadata_offset: usize,
        positional: bool,
    ) -> Result<Self, FtsError> {
        let (mut meta, postings_length) = Self::parse_head(postings, metadata_offset, positional)?;
        // The last block's end offset comes straight from
        // `postings_length`; bound it now instead of slicing OOB later.
        if metadata_offset + postings_length > postings.len() {
            return Err(FtsError::Read(ReadError::Malformed(
                "term postings length exceeds the fetched term range".into(),
            )));
        }
        // The coarse block-max table: `ceil(num_blocks / span)` slots at
        // the tail of the term region, so the blocks end where it begins.
        let coarse_size = Self::coarse_len(meta.num_blocks);
        if coarse_size > postings_length {
            return Err(FtsError::Read(ReadError::Malformed(
                "coarse block-max table larger than the term region".into(),
            )));
        }
        meta.coarse_start = metadata_offset + postings_length - coarse_size;
        meta.has_coarse = true;
        Ok(meta)
    }

    /// Parse + bounds-validate the header and its skip table alone, with
    /// the term's byte length the header records: what a probe reads
    /// before it fetches only the blocks it needs. The coarse table is
    /// not read, so `has_coarse` is false and the blocks' ranges are
    /// found by summing the skip table's block lengths.
    pub(super) fn parse_head(
        postings: &[u8],
        metadata_offset: usize,
        positional: bool,
    ) -> Result<(Self, usize), FtsError> {
        let skip_entry_bytes = skip_entry::bytes(positional);
        // Positional columns carry the extended 32-byte header (the
        // term's positions offset + length after `num_blocks`); the
        // skip table starts after whichever stride applies. The
        // positions fields themselves are consumed by the phrase read
        // path, not here.
        let term_meta_size = match positional {
            true => TERM_META_POSITIONAL_SIZE,
            false => TERM_META_SIZE,
        };
        if metadata_offset + term_meta_size > postings.len() {
            return Err(FtsError::Read(ReadError::Malformed(
                "term metadata offset out of postings region".into(),
            )));
        }
        let df = read_u32_le(
            &postings[metadata_offset + term_meta::DF_OFF
                ..metadata_offset + term_meta::DF_OFF + U32_BYTES],
        ) as u64;
        // bytes [4..12] = self-offset (redundant; u64); skip
        let postings_length = read_u32_le(
            &postings[metadata_offset + term_meta::POSTINGS_LENGTH_OFF
                ..metadata_offset + term_meta::POSTINGS_LENGTH_OFF + U32_BYTES],
        ) as usize;
        let num_blocks = read_u32_le(
            &postings[metadata_offset + term_meta::NUM_BLOCKS_OFF
                ..metadata_offset + term_meta::NUM_BLOCKS_OFF + U32_BYTES],
        ) as usize;

        let (positions_offset, positions_length) = match positional {
            true => (
                read_u64_le(
                    &postings[metadata_offset + term_meta::POSITIONS_OFFSET_OFF
                        ..metadata_offset + term_meta::POSITIONS_OFFSET_OFF + U64_BYTES],
                ),
                read_u32_le(
                    &postings[metadata_offset + term_meta::POSITIONS_LENGTH_OFF
                        ..metadata_offset + term_meta::POSITIONS_LENGTH_OFF + U32_BYTES],
                ),
            ),
            false => (0, 0),
        };
        let skip_start = metadata_offset + term_meta_size;
        let skip_end = skip_start + num_blocks * skip_entry_bytes;
        if skip_end > postings.len() {
            return Err(FtsError::Read(ReadError::Malformed(
                "skip table runs past postings region".into(),
            )));
        }
        Ok((
            Self {
                df,
                num_blocks,
                skip_start,
                positions_offset,
                positions_length,
                coarse_start: 0,
                has_coarse: false,
                short: false,
                skip_entry_bytes,
            },
            postings_length,
        ))
    }

    /// The block count a long term's header records, when `bytes` holds
    /// the header.
    pub(super) fn header_num_blocks(bytes: &[u8]) -> Option<usize> {
        bytes
            .get(term_meta::NUM_BLOCKS_OFF..term_meta::NUM_BLOCKS_OFF + U32_BYTES)
            .map(|b| read_u32_le(b) as usize)
    }

    /// Bytes a long term's header and skip table take, for `num_blocks`
    /// blocks on a column of `positional` layout.
    pub(super) fn head_len(num_blocks: usize, positional: bool) -> usize {
        let term_meta_size = match positional {
            true => TERM_META_POSITIONAL_SIZE,
            false => TERM_META_SIZE,
        };
        term_meta_size + num_blocks * skip_entry::bytes(positional)
    }

    /// Bytes a long term's coarse block-max table takes at its tail, for
    /// `num_blocks` blocks.
    pub(super) fn coarse_len(num_blocks: usize) -> usize {
        num_blocks.div_ceil(format::fts::COARSE_BLOCK_MAX_SPAN) * coarse_slot::BYTES
    }

    /// Each block's term-relative start, and where the last one ends: the
    /// blocks follow the skip table back to back. `head` holds the header
    /// and skip table.
    pub(super) fn block_offsets(&self, head: &[u8], positional: bool) -> Vec<usize> {
        let mut offsets = Vec::with_capacity(self.num_blocks + 1);
        let mut at = Self::head_len(self.num_blocks, positional);
        for i in 0..self.num_blocks {
            offsets.push(at);
            at += self.block_len(head, i);
        }
        offsets.push(at);
        offsets
    }

    /// The metadata a short-form term implies: it has no header to
    /// parse, so the phrase path builds this from the decoded body's
    /// `df`. Its position group is inline in the body (the member's
    /// `positions` bytes are that slice), so the region fields are zero.
    pub(super) fn for_short(df: u64) -> Self {
        Self {
            df,
            num_blocks: 1,
            skip_start: 0,
            positions_offset: 0,
            positions_length: 0,
            coarse_start: 0,
            has_coarse: false,
            short: true,
            skip_entry_bytes: 0,
        }
    }

    /// Raw coarse slot `g`, bounding every block in span `g` (blocks
    /// `[g*SPAN .. (g+1)*SPAN)`) once a [`super::bounds::BoundDecoder`]
    /// has interpreted it. Coarse entries exist only where `has_coarse`.
    #[inline]
    pub(super) fn coarse_slot(&self, postings: &[u8], g: usize) -> u32 {
        let at = self.coarse_start + g * coarse_slot::BYTES + coarse_slot::BOUND_OFF;
        read_u32_le(&postings[at..at + U32_BYTES])
    }

    /// Term-relative byte offset of span `g`'s first block.
    #[inline]
    fn coarse_span_start(&self, postings: &[u8], g: usize) -> usize {
        let at = self.coarse_start + g * coarse_slot::BYTES + coarse_slot::SPAN_START_OFF;
        read_u32_le(&postings[at..at + U32_BYTES]) as usize
    }

    /// Byte offset of skip entry `i`.
    #[inline]
    fn entry_off(&self, i: usize) -> usize {
        debug_assert!(!self.short, "a short-form term has no skip table");
        debug_assert!(i < self.num_blocks, "skip entry {i} >= {}", self.num_blocks);
        self.skip_start + i * self.skip_entry_bytes
    }

    /// Skip-table entry `i` as `(last_doc_id, raw bound slot)`. The slot
    /// is what a [`super::bounds::BoundDecoder`] turns into the block's
    /// upper bound. Per-entry on purpose — the single-term BMW walk
    /// streams entries without materializing a `Vec`.
    #[inline]
    pub(super) fn skip_entry(&self, postings: &[u8], i: usize) -> (u32, u32) {
        let entry_off = self.entry_off(i);
        let last_doc_id = read_u32_le(
            &postings[entry_off + skip_entry::LAST_DOC_ID_OFF
                ..entry_off + skip_entry::LAST_DOC_ID_OFF + U32_BYTES],
        );
        let bound_at = entry_off + skip_entry::BOUND_OFF;
        let bound_slot = read_u32_le(&postings[bound_at..bound_at + U32_BYTES]);
        (last_doc_id, bound_slot)
    }

    /// The last doc id of the block before `i` — what block `i`'s
    /// compact header derives its base from. `None` for the first block.
    #[inline]
    pub(super) fn prev_last_doc_id(&self, postings: &[u8], i: usize) -> Option<u32> {
        match i {
            0 => None,
            _ => {
                let entry_off = self.entry_off(i - 1);
                Some(read_u32_le(
                    &postings[entry_off + skip_entry::LAST_DOC_ID_OFF
                        ..entry_off + skip_entry::LAST_DOC_ID_OFF + U32_BYTES],
                ))
            }
        }
    }

    /// Block `i`'s encoded byte length.
    #[inline]
    pub(super) fn block_len(&self, postings: &[u8], i: usize) -> usize {
        let at = self.entry_off(i) + skip_entry::BLOCK_LEN_OFF;
        u16::from_le_bytes([postings[at], postings[at + 1]]) as usize
    }

    /// Block `i`'s term-relative byte range. A sequential walk passes the
    /// previous block's `end` and pays one `u16` read; a random block sums
    /// the lengths from its span's recorded start, at most
    /// `COARSE_BLOCK_MAX_SPAN - 1` of them.
    #[inline]
    pub(super) fn block_range_in_term(
        &self,
        postings: &[u8],
        i: usize,
        prev_end: Option<usize>,
    ) -> Range<usize> {
        let start = match prev_end {
            Some(end) => end,
            None => {
                let span = format::fts::COARSE_BLOCK_MAX_SPAN;
                let g = i / span;
                let mut at = self.coarse_span_start(postings, g);
                for j in g * span..i {
                    at += self.block_len(postings, j);
                }
                at
            }
        };
        start..start + self.block_len(postings, i)
    }

    /// This block's position-group byte offset within the term's
    /// positions bytes (zero on a positionless column).
    #[inline]
    pub(super) fn positions_block_offset(&self, postings: &[u8], i: usize) -> u32 {
        debug_assert!(i < self.num_blocks, "skip entry {i} >= {}", self.num_blocks);
        if self.short {
            // One block whose runs are the whole of the term's positions.
            return 0;
        }
        if self.skip_entry_bytes <= skip_entry::POSITIONS_OFF {
            return 0; // positionless column: no field
        }
        let at = self.entry_off(i) + skip_entry::POSITIONS_OFF;
        read_u32_le(&postings[at..at + U32_BYTES])
    }
}

/// Long terms' decoded block tables, kept for the life of a reader so a
/// term every query names (a stopword) builds its table once rather than
/// on each query. Keyed by the term's offset in the postings region and the
/// bound scale its slots were decoded at; only terms of at least
/// [`BLOCK_TABLE_CACHE_MIN_BLOCKS`] blocks are kept, up to
/// [`BLOCK_TABLE_CACHE_MAX_BLOCKS`] in all.
///
/// A poisoned lock is read through: each change is one map insert, so a
/// panic elsewhere while it was held leaves the map whole, and failing every
/// later query on this reader would be worse.
#[derive(Debug, Default)]
pub(crate) struct BlockTableCache {
    tables: Mutex<HashMap<(u64, u32), (Arc<[BlockMeta]>, f32)>>,
    blocks: AtomicUsize,
    /// Told when a table is cached: the reader's own watch.
    loads: LoadWatch,
}

/// Shortest table worth caching: below it the build costs well under a
/// microsecond (about a nanosecond a block).
const BLOCK_TABLE_CACHE_MIN_BLOCKS: usize = 256;

/// Most blocks the cache holds across all terms (24 bytes each).
const BLOCK_TABLE_CACHE_MAX_BLOCKS: usize = 1 << 20;

impl BlockTableCache {
    /// An empty cache that reports each table it caches to `loads`.
    pub(super) fn new(loads: LoadWatch) -> Self {
        Self {
            loads,
            ..Self::default()
        }
    }

    /// Heap bytes the cached block tables hold.
    pub(super) fn held_bytes(&self) -> usize {
        self.blocks.load(AtomicOrdering::Relaxed) * size_of::<BlockMeta>()
    }

    /// Blocks held across all cached tables.
    #[cfg(test)]
    pub(super) fn cached_blocks(&self) -> usize {
        self.blocks.load(AtomicOrdering::Relaxed)
    }

    fn get(&self, key: (u64, u32)) -> Option<(Arc<[BlockMeta]>, f32)> {
        self.tables
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get(&key)
            .cloned()
    }

    fn put(&self, key: (u64, u32), table: &Arc<[BlockMeta]>, term_max: f32) {
        let n = table.len();
        if n < BLOCK_TABLE_CACHE_MIN_BLOCKS
            || self.blocks.load(AtomicOrdering::Relaxed) + n > BLOCK_TABLE_CACHE_MAX_BLOCKS
        {
            return;
        }
        {
            let mut tables = self.tables.lock().unwrap_or_else(PoisonError::into_inner);
            if tables.insert(key, (Arc::clone(table), term_max)).is_some() {
                return;
            }
            self.blocks.fetch_add(n, AtomicOrdering::Relaxed);
        }
        self.loads.loaded();
    }
}

/// Per-term per-block metadata, parsed once at `TermCursor` construction.
#[derive(Debug, Clone, Copy)]
pub(super) struct BlockMeta {
    /// Largest doc_id present in this block.
    pub(super) last_doc_id: u32,
    /// Absolute byte offset (within the FTS postings region) of this
    /// block's encoded bytes.
    pub(super) block_byte_offset: usize,
    /// Absolute byte offset of the first byte AFTER this block. For
    /// the last block of a term it's `metadata_offset + postings_length`.
    pub(super) block_byte_end: usize,
    /// Per-block BM25 upper bound, decoded from the skip table's
    /// block-max slot.
    pub(super) block_max_bm25: f32,
}

/// What a cursor is built for, which decides what its build reads and what
/// its blocks decode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum CursorUse {
    /// Ranked: idf and bounds from the column's norms, and every block's tfs.
    Score,
    /// Matched but never ranked: every block's tfs (a phrase walks its
    /// positions with them), and no idf, bounds or norms.
    Match,
    /// Counted: doc ids only; no tfs, idf, bounds or norms.
    Count,
}

impl CursorUse {
    /// Whether the cursor scores, so its build needs the column's norms.
    pub(super) fn scores(self) -> bool {
        self == CursorUse::Score
    }

    /// Whether the cursor's blocks decode their tfs; a `Count` cursor reads
    /// doc ids alone.
    pub(super) fn decodes_tfs(self) -> bool {
        self != CursorUse::Count
    }
}

/// Per-query-term cursor used by [`FtsReader::run_max_score_bmm`]
/// (and by [`FtsReader::run_wand_bmw`] in the bench-only path).
///
/// State:
///   - `blocks`: parsed skip table — one entry per block, lets us
///     decide whether to decode a block before paying the cost.
///   - `current_block` + `pos`: where we are in the term's posting
///     list. `pos == block_n` is treated as "advance to next block".
///   - `block_doc_ids` / `block_tfs`: decoded buffers for the current
///     block, reused across blocks.
///
/// `current_doc_id() == u32::MAX` is the "exhausted" sentinel; the
/// WAND loop drops cursors that are exhausted at the top of each
/// iteration.
#[derive(Clone)]
pub(crate) struct TermCursor {
    /// The effective inverse document frequency this cursor scores
    /// with: the table-wide value when the query uses table-wide
    /// statistics, otherwise this superfile's own, with a repeated
    /// term's query-side frequency already folded in.
    ///
    /// It is the whole per-cursor constant of the score numerator —
    /// there is no separate `(k1 + 1)` factor to carry — so the hot
    /// inner loop is one multiply, one add and one divide.
    pub(super) idf_weight: f32,
    /// Maximum block-max-BM25 across all blocks. Used by the WAND
    /// pivot test (term-level upper bound).
    pub(super) term_max_bm25: f32,
    /// Document frequency of the term (postings list length). Used by
    /// the 2-term OR router to detect a rare anchor term (short list),
    /// where WAND+BMW can skip the other term's long list.
    pub(super) df: u64,
    /// Per-block metadata (the parsed skip table). Read-only after
    /// build and `Arc`-shared, so cloning a cursor for another doc-id
    /// sub-range costs the ~1 KiB decode buffers, never a re-parse.
    pub(super) blocks: Arc<[BlockMeta]>,
    /// Decoded buffers for the current block. Reused across decodes.
    pub(super) block_doc_ids: Vec<u32>,
    pub(super) block_tfs: Vec<u32>,
    /// Number of valid entries in the decoded block buffers (the
    /// last block may be partial).
    pub(super) block_n: usize,
    /// Index into `blocks` of the currently-decoded block. Equal to
    /// `blocks.len()` once exhausted.
    pub(super) current_block: usize,
    /// Position within the currently-decoded block. Always `<
    /// block_n` while not exhausted.
    pub(super) pos: usize,
    /// Index into `blocks` of the block being inspected by the BMW
    /// upper-bound check. Standard block-cursor split:
    /// `shallow_advance_block_to(pivot_doc)` updates this without
    /// decoding the block, so subsequent BMW UB lookups for
    /// monotonically-increasing pivot docs are amortized O(1). Always
    /// `>= current_block`; synced up whenever `current_block` is
    /// advanced.
    pub(super) inspect_block: usize,
    /// This term's own postings bytes — the metadata header (offset
    /// 0), skip table, and encoded blocks, fetched as a single
    /// contiguous range by [`FtsReader::fetch_term_postings`]. All
    /// `BlockMeta` byte offsets are relative to the start of this
    /// buffer. Empty for inline (df=1) cursors, which never decode.
    /// Mirrors the vector reader's per-probed-cluster buffers: the
    /// search hot loops index only the bytes this term touches, never
    /// the whole postings region.
    ///
    /// Deliberately carries NO positional state: term cursors are the
    /// hot per-query unit the multi-cursor kernels iterate over, and
    /// the positional extras matter only to phrase members —
    /// [`PhraseMember`] re-derives them from these bytes instead, so
    /// plain term queries never pay for them in cursor or block-meta
    /// footprint.
    pub(super) bytes: Bytes,
    /// What the cursor was built for. A `Count` cursor's
    /// `decode_current_block` skips the tf half of each block (see
    /// [`decode_block_doc_ids`]) and leaves `block_tfs` stale, so it must
    /// not be used where tfs are read.
    pub(super) purpose: CursorUse,
    /// The file's header reading: wide blocks (two sub-blocks, count's top
    /// bit in header bit 31) or the one-sub-block form before it.
    pub(super) wide_blocks: bool,
    /// Which block index is currently decoded into `block_doc_ids`
    /// ([`NO_BLOCK`] = none). Lets [`Self::contains`] skip re-decoding a
    /// PACKED block it already holds while probing membership across a
    /// run of ascending target docs.
    pub(super) decoded_block: usize,
    /// Which block index has its tf array decoded into `block_tfs`
    /// ([`NO_BLOCK`] = none). Set whenever `block_tfs` is filled — by a full
    /// [`Self::decode_current_block`] (non-count) or by a tf-only decode in
    /// [`Self::bitset_probe_tf`], which reads a single doc's tf by rank
    /// without expanding the block's doc ids. Lets the probe reuse the
    /// decoded tfs across a run of candidates landing in the same block.
    pub(super) tf_decoded_block: usize,
    /// The whole posting list is already in `block_doc_ids[..block_n]` /
    /// `block_tfs[..block_n]` and `blocks` has exactly one entry with no
    /// bytes behind it: the df=1 inline form and the short form
    /// (`fts::short`). Such a cursor never decodes; the membership probes
    /// binary-search the buffer instead of reading a block encoding.
    pub(super) predecoded: bool,
    /// The parsed header of the block it names — the membership probes
    /// visit one block many times and must not re-parse it per probe.
    header_cache: Option<(usize, BlockHeader)>,
    /// Set-bit index within the current block while the cursor sits on a
    /// bitset block it entered by a skip and has not expanded: the decoded
    /// buffers then hold exactly one doc (`block_n == 1`). [`NOT_LAZY`] when
    /// the current block is fully decoded (or not a bitset block).
    lazy_bit: u32,
    /// Consecutive `advance_block` steps taken inside the lazy block. A
    /// second one means the caller is walking the block, and the full
    /// expansion is cheaper than one lane read per doc.
    lazy_steps: u8,
    /// Consecutive bitset blocks whose lazy probe had to give way to the
    /// full expansion. Two in a row mean the caller is walking dense
    /// blocks by skips, and later bitset blocks are expanded outright;
    /// a skip that jumps past whole blocks, or leaves a block after its
    /// single lazy doc, resets the streak.
    dense_streak: u8,
    /// Bitset blocks entered eagerly since the streak last saturated. Every
    /// [`EAGER_RETRY_BLOCKS`] of them one lazy probe is tried again, so a
    /// cursor whose caller turned sparse can leave eager mode.
    eager_blocks: u8,
    /// The batch probes' buffers, reused across blocks.
    scratch: ProbeScratch,
    /// Set when only some of the term's blocks were read: `blocks` then
    /// lists those alone, so no walk can reach a block that was not.
    partial: Option<Arc<PartialBlocks>>,
}

/// What a cursor over some of a term's blocks needs that its block table,
/// which leaves the others out, cannot give.
pub(super) struct PartialBlocks {
    /// The last doc of the block before each listed one in the whole term,
    /// `None` for its first block: a packed block's ids count from it.
    prev_last: Vec<Option<u32>>,
    /// Bytes of the term read from storage.
    read: u64,
}

/// `decoded_block`, `tf_decoded_block` and a prefix table's block when no
/// block is held.
const NO_BLOCK: usize = usize::MAX;

/// `lazy_bit` when the current block is not held lazily.
const NOT_LAZY: u32 = u32::MAX;

/// Buffers the batch probes reuse from block to block.
#[derive(Clone)]
struct ProbeScratch {
    /// The phrase filter's bitmap ranks.
    ranks: Vec<u32>,
    /// Set bits before each presence word of bitset block `prefix_block`,
    /// so a probe ranks a doc with one lookup and one popcount instead of
    /// counting every word before it.
    prefix: Vec<u32>,
    prefix_block: usize,
}

impl Default for ProbeScratch {
    fn default() -> Self {
        Self {
            ranks: Vec::new(),
            prefix: Vec::new(),
            prefix_block: NO_BLOCK,
        }
    }
}

/// Targets in one bitset block at or above which the batch probe ranks them
/// from a table of prefix popcounts built for the block.
const BITSET_PREFIX_MIN_TARGETS: usize = 2;

/// While a cursor is eager, retry a lazy probe once per this many blocks.
const EAGER_RETRY_BLOCKS: u8 = 8;

/// Postings per probe target at or under which [`TermCursor::probe_tfs`]
/// merges a packed block branch-free rather than stepping through it.
const BALANCED_PROBE_RATIO: usize = 4;

/// Doc span, in 64-doc words, the bitmap probe covers at most: one block's
/// postings of a term dense enough to be probed this way span far less.
const PROBE_BITMAP_WORDS: usize = 128;

/// Rank every target against a block's postings at once: mark `ids`
/// (ascending) in a bitmap over their span, then give each target in
/// `targets` (ascending) its posting's index plus one when its bit is set,
/// else 0. The index is the bit's rank among the marked bits (prefix
/// popcounts per word), so no target waits on another, unlike a merge where
/// every step depends on the last comparison. Returns `false`, writing
/// nothing, when the span is too wide for the bitmap.
fn rank_by_bitmap(ids: &[u32], targets: &[u32], out: &mut [u32]) -> bool {
    let (Some(&first), Some(&last)) = (ids.first(), ids.last()) else {
        return false;
    };
    let base = first & !63;
    let words = ((last - base) / 64) as usize + 1;
    if words > PROBE_BITMAP_WORDS {
        return false;
    }
    // The ids ascend, so a word is complete once they move past it: the word
    // being filled stays in a register and is stored whole on every id, with
    // no load of the store before it, which `|=` into memory would wait on.
    let mut bits = [0u64; PROBE_BITMAP_WORDS];
    let (mut prev, mut acc) = (usize::MAX, 0u64);
    for &d in ids {
        let local = d - base;
        let wi = (local >> 6) as usize;
        let bit = 1u64 << (local & 63);
        acc = if wi == prev { acc | bit } else { bit };
        bits[wi] = acc;
        prev = wi;
    }
    let mut prefix = [0u32; PROBE_BITMAP_WORDS];
    let mut acc = 0u32;
    for (slot, w) in prefix.iter_mut().zip(&bits).take(words) {
        *slot = acc;
        acc += w.count_ones();
    }
    for (o, &t) in out.iter_mut().zip(targets) {
        *o = match t.checked_sub(base).filter(|&l| (l as usize) < words * 64) {
            Some(local) => {
                let (wi, bit) = ((local >> 6) as usize, local & 63);
                let word = bits[wi];
                match (word >> bit) & 1 {
                    1 => prefix[wi] + (word & ((1u64 << bit) - 1)).count_ones() + 1,
                    _ => 0,
                }
            }
            None => 0,
        };
    }
    true
}

/// A balanced probe answered by [`rank_by_bitmap`]: each target's tf from
/// `tfs`, or 0 when the block does not hold it.
fn probe_by_bitmap(ids: &[u32], tfs: &[u32], targets: &[u32], out: &mut [u32]) -> bool {
    if !rank_by_bitmap(ids, targets, out) {
        return false;
    }
    for o in out.iter_mut() {
        *o = match *o {
            0 => 0,
            r => tfs[r as usize - 1],
        };
    }
    true
}

/// Postings per candidate at or under which the phrase filter ranks a
/// packed block's candidates by bitmap rather than merging.
const FILTER_BITMAP_RATIO: usize = 16;

/// A doc id as a signed lane that orders as the unsigned id does.
#[inline(always)]
fn order_key(doc: u32) -> i32 {
    (doc ^ 0x8000_0000) as i32
}

/// How far ahead [`seek_sorted`] looks before it bisects a packed block
/// rather than stepping: past this many docs behind the target, a
/// bisection's ~7 steps beat the walk.
const PROBE_GALLOP: usize = 16;

/// The first index at or after `p` whose id in `ids` (ascending) is not
/// below `t`. Far behind the target (a list much denser than the one
/// probing it), it bisects the rest; near it, it steps. With `WIDE` it
/// steps eight ids at a time: the sorted lanes below the target form a
/// prefix, so its popcount is how far to move, one compare where stepping
/// would take a branch per id. That pays off where targets sit many ids
/// apart (the intersection probe); where the next one is usually a step or
/// two on (the phrase filter), plain stepping measured faster.
#[inline(always)]
pub(super) fn seek_sorted<const WIDE: bool>(ids: &[u32], mut p: usize, t: u32) -> usize {
    let n = ids.len();
    if p + PROBE_GALLOP < n && ids[p + PROBE_GALLOP] < t {
        p += PROBE_GALLOP + ids[p + PROBE_GALLOP..].partition_point(|&x| x < t);
    }
    while WIDE && p + 8 <= n {
        let lanes: [u32; 8] = ids[p..p + 8]
            .try_into()
            .expect("invariant: an 8-wide slice");
        let below = i32x8::from(lanes.map(order_key))
            .simd_lt(i32x8::splat(order_key(t)))
            .to_bitmask()
            .count_ones() as usize;
        p += below;
        if below < 8 {
            return p;
        }
    }
    while p < n && ids[p] < t {
        p += 1;
    }
    p
}

impl TermCursor {
    /// Parse one term's metadata + skip table out of its own postings
    /// byte range and decode its first block. `term_bytes` starts at
    /// the term's 20-byte metadata header (offset 0) and runs to the
    /// end of its last block — the contiguous range
    /// [`FtsReader::fetch_term_postings`] fetched for this term.
    pub(super) fn new(
        term_bytes: Bytes,
        col: &ColumnMeta,
        idf: TermIdf,
        weight: u32,
        purpose: CursorUse,
        cached: Option<(&BlockTableCache, u64)>,
    ) -> Result<Self, FtsError> {
        Self::build(term_bytes, col, idf, weight, purpose, cached, None)
    }

    /// A ranked cursor over the blocks `held` (ascending) of a long-form
    /// term, the only ones in `term_bytes`, which is as long as the term and
    /// holds its header and skip table; `read` of its bytes came from
    /// storage. It walks those blocks' postings as if they were the term's
    /// all, so it never touches another; its term bound and `df` stay the
    /// whole term's, which the kernels order and route terms by. Only a walk
    /// whose floor leaves out every document of another block may use it.
    pub(super) fn over_blocks(
        term_bytes: Bytes,
        held: &[usize],
        read: u64,
        col: &ColumnMeta,
        idf: TermIdf,
        weight: u32,
        cached: Option<(&BlockTableCache, u64)>,
    ) -> Result<Self, FtsError> {
        let held = Some((held, read));
        Self::build(term_bytes, col, idf, weight, CursorUse::Score, cached, held)
    }

    /// [`Self::new`], over only the blocks `held` names when given.
    fn build(
        term_bytes: Bytes,
        col: &ColumnMeta,
        idf: TermIdf,
        weight: u32,
        purpose: CursorUse,
        cached: Option<(&BlockTableCache, u64)>,
        held: Option<(&[usize], u64)>,
    ) -> Result<Self, FtsError> {
        let postings: &[u8] = term_bytes.as_ref();
        let metadata_offset = 0usize;

        let term_meta = TermMeta::parse(postings, metadata_offset, col.positions)?;
        // An unscored cursor (`Match` or `Count`) needs neither the idf nor
        // the bounds, both of which read the norms the length array holds.
        // Otherwise the effective idf folds in the query-term-frequency
        // `weight` (> 1 only for a deduplicated repeated term) on top of the
        // query's idf, and every stored bound is decoded at it, so the bounds
        // stay consistent with the scores computed from it.
        let (idf, bounds) = match purpose.scores() {
            false => (0.0, BoundDecoder::unscored()),
            true => {
                let local_idf = bm25::file_idf(col.scored_doc_count(), term_meta.df);
                let idf = idf.resolve(col, term_meta.df)? * weight as f32;
                (idf, BoundDecoder::new(col, idf, local_idf))
            }
        };

        // Collect straight into the `Arc` allocation: `0..num_blocks` is
        // an exact-size iterator, so this writes each entry in place —
        // one allocation, no intermediate `Vec` + copy. The skip table
        // is ~a quarter of a long term's cursor-build bytes (one 32-byte
        // entry per block), so the doubled write showed up on common-term
        // queries.
        let key = cached.map(|(_, offset)| (offset, bounds.scale_bits()));
        let hit = cached.zip(key).and_then(|((cache, _), key)| cache.get(key));
        let (blocks, term_max_bm25) = match hit {
            Some(hit) => hit,
            None => {
                let mut term_max_bm25: f32 = 0.0;
                let mut prev_end: Option<usize> = None;
                let blocks: Arc<[BlockMeta]> = (0..term_meta.num_blocks)
                    .map(|i| {
                        let (last_doc_id, raw) = term_meta.skip_entry(postings, i);
                        let block_max_bm25 = bounds.bound(raw);
                        term_max_bm25 = term_max_bm25.max(block_max_bm25);
                        let range = term_meta.block_range_in_term(postings, i, prev_end);
                        prev_end = Some(range.end);

                        BlockMeta {
                            last_doc_id,
                            block_byte_offset: metadata_offset + range.start,
                            block_byte_end: metadata_offset + range.end,
                            block_max_bm25,
                        }
                    })
                    .collect();
                if let (Some((cache, _)), Some(key)) = (cached, key) {
                    cache.put(key, &blocks, term_max_bm25);
                }
                (blocks, term_max_bm25)
            }
        };

        let mut cursor = Self {
            idf_weight: idf,
            term_max_bm25,
            df: term_meta.df,
            blocks,
            block_doc_ids: vec![0u32; BLOCK_LEN],
            block_tfs: vec![0u32; BLOCK_LEN],
            block_n: 0,
            current_block: 0,
            pos: 0,
            inspect_block: 0,
            bytes: term_bytes,
            purpose,
            wide_blocks: col.wide_blocks,
            decoded_block: NO_BLOCK,
            tf_decoded_block: NO_BLOCK,
            predecoded: false,
            header_cache: None,
            lazy_bit: NOT_LAZY,
            lazy_steps: 0,
            dense_streak: 0,
            eager_blocks: 0,
            scratch: ProbeScratch::default(),
            partial: None,
        };
        if let Some((held, read)) = held {
            cursor.keep_blocks(held, read)?;
        }
        if !cursor.blocks.is_empty() {
            cursor.decode_current_block();
        }
        Ok(cursor)
    }

    /// A cursor over one term's fetched body in whichever form its
    /// dictionary value names: the short form ([`Self::new_short`]) or the
    /// long one ([`Self::new`]). The one place a `Pfor` value's bytes become
    /// a cursor, so every build reads the two forms alike.
    pub(super) fn for_body(
        bytes: Bytes,
        short: bool,
        col: &ColumnMeta,
        idf: TermIdf,
        weight: u32,
        purpose: CursorUse,
        cached: Option<(&BlockTableCache, u64)>,
    ) -> Result<Self, FtsError> {
        match short {
            true => Self::new_short(bytes, col, idf, weight, purpose),
            false => Self::new(bytes, col, idf, weight, purpose, cached),
        }
    }

    /// Build a cursor from a short-form body (`fts::short`): decode the
    /// whole list — at most one block — into the cursor's buffers and
    /// synthesize its single block's metadata. The block's upper bound
    /// is computed here, at the query's own statistics, as the maximum
    /// per-doc score over the decoded postings: exact, and no stored
    /// slot to decode. `body` is kept as `bytes` so the work tallies
    /// count the range that was fetched.
    pub(super) fn new_short(
        body: Bytes,
        col: &ColumnMeta,
        idf: TermIdf,
        weight: u32,
        purpose: CursorUse,
    ) -> Result<Self, FtsError> {
        let mut block_doc_ids = vec![0u32; BLOCK_LEN];
        let mut block_tfs = vec![0u32; BLOCK_LEN];
        let decoded = decode_short(
            body.as_ref(),
            col.positions,
            &mut block_doc_ids,
            &mut block_tfs,
        )
        .ok_or_else(short_body_malformed)?;
        let n = decoded.n;
        // An unscored cursor (`Match` or `Count`): no idf, no block maximum,
        // and no read of the length array to compute either.
        let (idf_weight, block_max_bm25) = match purpose.scores() {
            false => (0.0, 0.0),
            true => {
                let idf_weight = idf.resolve(col, n as u64)? * weight as f32;
                let block_max_bm25 = block_doc_ids[..n]
                    .iter()
                    .zip(&block_tfs[..n])
                    .map(|(&d, &t)| {
                        bm25::score_with_dl_norm_k1(idf_weight, t, col.dl_norm_k1().get(d))
                    })
                    .fold(0.0f32, f32::max);
                (idf_weight, block_max_bm25)
            }
        };
        let blocks: Arc<[BlockMeta]> = Arc::from([BlockMeta {
            last_doc_id: block_doc_ids[n - 1],
            block_byte_offset: 0,
            block_byte_end: 0,
            block_max_bm25,
        }]);
        Ok(Self {
            idf_weight,
            term_max_bm25: block_max_bm25,
            df: n as u64,
            blocks,
            block_doc_ids,
            block_tfs,
            block_n: n,
            current_block: 0,
            pos: 0,
            inspect_block: 0,
            bytes: body,
            purpose,
            wide_blocks: col.wide_blocks,
            decoded_block: 0,
            tf_decoded_block: 0,
            predecoded: true,
            header_cache: None,
            lazy_bit: NOT_LAZY,
            lazy_steps: 0,
            dense_streak: 0,
            eager_blocks: 0,
            scratch: ProbeScratch::default(),
            partial: None,
        })
    }

    /// Synthesize a cursor for a df=1 inline-encoded term. Skips the
    /// postings-region read entirely — the caller already has
    /// (doc_id, tf) from unpacking the dictionary entry, and BMW upper bound
    /// for a 1-doc term equals that doc's actual BM25 score (only one
    /// doc means min_dl = dl and max_tf = tf, so the per-block UB
    /// formula collapses to the score itself). Computed at query time
    /// since there's no skip-table entry stored for inline terms.
    pub(super) fn new_inline(
        doc_id: u32,
        tf: u32,
        col: &ColumnMeta,
        idf: TermIdf,
        weight: u32,
        purpose: CursorUse,
    ) -> Result<Self, FtsError> {
        // An unscored cursor (`Match` or `Count`): no idf, no block maximum,
        // and no read of the length array to compute either. Otherwise the
        // qtf `weight` folds into the effective idf, so the single-doc
        // block maximum scales together with the score.
        let (idf_weight, block_max_bm25) = match purpose.scores() {
            false => (0.0, 0.0),
            true => {
                let idf_weight = idf.resolve(col, 1)? * weight as f32;
                let dl_norm_k1 = col.dl_norm_k1().get(doc_id);
                (
                    idf_weight,
                    bm25::score_with_dl_norm_k1(idf_weight, tf, dl_norm_k1),
                )
            }
        };

        let blocks: Arc<[BlockMeta]> = Arc::from([BlockMeta {
            last_doc_id: doc_id,
            // No postings-region bytes back this cursor; the decoded
            // buffer is pre-filled below so `decode_current_block` is
            // never called against these offsets.
            block_byte_offset: 0,
            block_byte_end: 0,
            block_max_bm25,
        }]);

        let mut block_doc_ids = vec![0u32; BLOCK_LEN];
        let mut block_tfs = vec![0u32; BLOCK_LEN];
        block_doc_ids[0] = doc_id;
        block_tfs[0] = tf;

        Ok(Self {
            idf_weight,
            term_max_bm25: block_max_bm25,
            df: 1,
            blocks,
            block_doc_ids,
            block_tfs,
            block_n: 1,
            current_block: 0,
            pos: 0,
            inspect_block: 0,
            bytes: Bytes::new(),
            // Inline cursors carry their single posting pre-decoded and
            // never call `decode_current_block`, so no block decode reads
            // `purpose` here.
            purpose,
            wide_blocks: col.wide_blocks,
            decoded_block: 0,
            tf_decoded_block: 0,
            predecoded: true,
            header_cache: None,
            lazy_bit: NOT_LAZY,
            lazy_steps: 0,
            dense_streak: 0,
            eager_blocks: 0,
            scratch: ProbeScratch::default(),
            partial: None,
        })
    }

    /// Keep only the blocks `held` (ascending) of the whole table, `read`
    /// bytes of the term having come from storage.
    fn keep_blocks(&mut self, held: &[usize], read: u64) -> Result<(), FtsError> {
        let n = self.blocks.len();
        if !held.is_sorted_by(|a, b| a < b) || held.last().is_some_and(|&last| last >= n) {
            return Err(FtsError::Read(ReadError::Malformed(
                "blocks read out of order or past the term".into(),
            )));
        }
        let prev_last = held
            .iter()
            .map(|&i| i.checked_sub(1).map(|p| self.blocks[p].last_doc_id))
            .collect();
        self.blocks = held.iter().map(|&i| self.blocks[i]).collect();
        self.partial = Some(Arc::new(PartialBlocks { prev_last, read }));
        Ok(())
    }

    /// Bytes of the term this cursor's build read from storage: the whole
    /// buffer, unless only some blocks were read.
    pub(super) fn fetched_bytes(&self) -> u64 {
        self.partial
            .as_ref()
            .map_or(self.bytes.len() as u64, |partial| partial.read)
    }

    /// Block `b`'s parsed header. A packed or patched block derives its
    /// base doc id from the previous block's `last_doc_id`, which the skip
    /// table gave us at construction.
    #[inline]
    pub(super) fn block_header(&self, b: usize) -> BlockHeader {
        let block = self.blocks[b];
        let prev = match &self.partial {
            Some(partial) => partial.prev_last[b],
            None => b.checked_sub(1).map(|p| self.blocks[p].last_doc_id),
        };
        BlockHeader::parse(
            &self.bytes[block.block_byte_offset..block.block_byte_end],
            prev,
            self.wide_blocks,
        )
    }

    /// The current block's parsed header, cached across probes of the
    /// same block.
    /// The current block's parsed header and its byte range within the
    /// term's postings, for callers that read the block's raw bytes.
    #[inline]
    fn current_block_bytes(&mut self) -> (BlockHeader, Range<usize>) {
        let block = self.blocks[self.current_block];
        let hdr = self.current_header();
        (hdr, block.block_byte_offset..block.block_byte_end)
    }

    /// Decode block `b` into `ids` and `tfs` without moving the cursor, and
    /// return its doc count. For a term on the long form only.
    pub(super) fn decode_block_into(
        &self,
        b: usize,
        ids: &mut [u32; BLOCK_LEN],
        tfs: &mut [u32; BLOCK_LEN],
    ) -> usize {
        debug_assert!(!self.predecoded, "a pre-decoded cursor has no block bytes");
        let block = self.blocks[b];
        let hdr = self.block_header(b);
        decode_block(
            &self.bytes[block.block_byte_offset..block.block_byte_end],
            &hdr,
            ids,
            tfs,
        )
    }

    #[inline]
    fn current_header(&mut self) -> BlockHeader {
        let b = self.current_block;
        if let Some((cached, hdr)) = self.header_cache
            && cached == b
        {
            return hdr;
        }
        let hdr = self.block_header(b);
        self.header_cache = Some((b, hdr));
        hdr
    }

    #[inline(never)]
    pub(super) fn decode_current_block(&mut self) {
        debug_assert!(!self.predecoded, "a pre-decoded cursor has no block bytes");
        count_work!(CursorBlockDecodes, 1);
        self.lazy_bit = NOT_LAZY;
        let block = self.blocks[self.current_block];
        // Borrow in place rather than clone an owned `Bytes` (disjoint from the
        // `&mut self.block_*` decode targets, which are separate fields).
        let hdr = self.current_header();
        let bytes = &self.bytes[block.block_byte_offset..block.block_byte_end];
        // A `Count` cursor skips the tf half of the block; the count
        // kernels never read `block_tfs`, so it is left stale.
        self.block_n = match self.purpose.decodes_tfs() {
            false => decode_block_doc_ids(bytes, &hdr, &mut self.block_doc_ids),
            true => decode_block(bytes, &hdr, &mut self.block_doc_ids, &mut self.block_tfs),
        };
        self.pos = 0;
        self.decoded_block = self.current_block;
        // A non-count decode also fills `block_tfs` for this block, so the
        // tf-only probe can reuse it without re-decoding.
        if self.purpose.decodes_tfs() {
            self.tf_decoded_block = self.current_block;
        }
    }

    /// Move the block cursor forward to the first block whose last doc is at
    /// or past `doc`, reading only the skip table. `false` when every block
    /// ends before `doc`, which leaves the cursor exhausted.
    #[inline(always)]
    fn advance_current_block_to(&mut self, doc: u32) -> bool {
        while self.current_block < self.blocks.len()
            && self.blocks[self.current_block].last_doc_id < doc
        {
            self.current_block += 1;
        }
        self.current_block < self.blocks.len()
    }

    /// Whether the cursor holds its current block lazily: one doc of a
    /// dense block it entered by a skip, the rest not expanded.
    #[inline(always)]
    fn is_lazy(&self) -> bool {
        self.lazy_bit != NOT_LAZY
    }

    /// Membership probe: does this term contain `doc`? Advances the block
    /// cursor forward to the block that could hold `doc` (targets arrive
    /// ascending on the AND-count leapfrog) and, on a **bitset block**,
    /// answers with a single bit-test — no decode. A PACKED block is
    /// decoded once (cached via `decoded_block`) and binary-searched. Used
    /// by the count leapfrog and to leave out a term's docs from a split
    /// query's single-term part; it moves `current_block`, so a cursor
    /// probed with `contains` must not also be iterated.
    pub(super) fn contains(&mut self, doc: u32) -> bool {
        if !self.advance_current_block_to(doc) {
            return false;
        }
        // Pre-decoded (inline or short-form) cursor: the whole list is in
        // the buffer, no block bytes to read.
        if self.predecoded {
            return self.block_doc_ids[..self.block_n]
                .binary_search(&doc)
                .is_ok();
        }
        let block = self.blocks[self.current_block];
        // Borrow the block's bytes in place — `self.bytes` is held for the
        // cursor's life, so a subslice needs no owned `Bytes` clone. A
        // per-probe `.slice()` here bumps and drops an atomic refcount on
        // every membership probe; over a long driver it was ~11% of the
        // intersection-count time (and wasted on the PACKED path, which
        // only reads the encoding byte before falling to the decode cache).
        let hdr = self.current_header();
        let raw = &self.bytes[block.block_byte_offset..block.block_byte_end];
        if is_dense_encoding(hdr.encoding) {
            Self::dense_contains(raw, &hdr, doc)
        } else {
            // Borrow of `raw` ends above; the decode needs `&mut self`.
            if self.decoded_block != self.current_block {
                self.decode_current_block();
            }
            // A bisection, measured against a scan from the last probe's
            // position: the driver's docs land far apart in another term's
            // block, so the scan's steps cost more than the halvings here
            // (the opposite of the tf probe's dense completion pass).
            self.block_doc_ids[..self.block_n]
                .binary_search(&doc)
                .is_ok()
        }
    }

    /// Keep, in place, the docs of the ascending list `docs` that this term
    /// contains, and say where each kept doc sits in this term's postings:
    /// `locs` receives its (block, pair index) and `kept` its index in the
    /// list as it was passed, both in step with the kept docs. The pair index
    /// is the doc's position among its block's postings: the merge position
    /// in a packed block, the popcount rank in a bitset block, the offset
    /// from the origin in a run block. With it a caller reads the doc's tf
    /// and positions without walking a second cursor to the doc.
    ///
    /// The block-at-a-time form of [`Self::contains`]: the block cursor
    /// advances forward once per block, a dense block ranks each doc with
    /// its header parsed once, and a packed block is decoded once and merged
    /// (or ranked by bitmap) against the list. Like `contains` it moves
    /// `current_block`, so a cursor filtered this way must not also be
    /// iterated.
    pub(super) fn retain_contained_located(
        &mut self,
        docs: &mut Vec<u32>,
        locs: &mut Vec<(u32, u32)>,
        kept: &mut Vec<u32>,
    ) {
        locs.clear();
        kept.clear();
        let n = docs.len();
        let mut w = 0usize;
        let mut r = 0usize;
        if self.predecoded {
            let ids = &self.block_doc_ids[..self.block_n];
            let mut p = 0usize;
            while r < n {
                let d = docs[r];
                p = seek_sorted::<false>(ids, p, d);
                if p < ids.len() && ids[p] == d {
                    docs[w] = d;
                    w += 1;
                    locs.push((0, p as u32));
                    kept.push(r as u32);
                }
                r += 1;
            }
            docs.truncate(w);
            return;
        }
        while r < n {
            let doc = docs[r];
            #[cfg(any(test, feature = "work-counts"))]
            let (from_block, kept_before) = (self.current_block, w);
            if !self.advance_current_block_to(doc) {
                break;
            }
            count_work!(RetainSkipSteps, self.current_block - from_block);
            let b = self.current_block as u32;
            let block = self.blocks[self.current_block];
            let block_last = block.last_doc_id;
            let hdr = self.current_header();
            if is_dense_encoding(hdr.encoding) {
                count_work!(RetainBlocksDense, 1);
                let raw = &self.bytes[block.block_byte_offset..block.block_byte_end];
                while r < n && docs[r] <= block_last {
                    let d = docs[r];
                    if let Some(rank) = Self::dense_rank(raw, &hdr, d) {
                        docs[w] = d;
                        w += 1;
                        locs.push((b, rank as u32));
                        kept.push(r as u32);
                    }
                    r += 1;
                }
            } else {
                if self.decoded_block != self.current_block {
                    count_work!(RetainBlocksDecoded, 1);
                    self.decode_current_block();
                }
                let ids = &self.block_doc_ids[..self.block_n];
                let mut p = 0usize;
                // Enough candidates in the block to pay for marking it: rank
                // them all by bitmap, none waiting on another. Fewer, and a
                // bisection or two per candidate is cheaper.
                let r_end = r + docs[r..].partition_point(|&d| d <= block_last);
                if (r_end - r) * FILTER_BITMAP_RATIO >= ids.len() {
                    let ranks = &mut self.scratch.ranks;
                    ranks.clear();
                    ranks.resize(r_end - r, 0);
                    if rank_by_bitmap(ids, &docs[r..r_end], ranks) {
                        for (i, &rank) in ranks.iter().enumerate() {
                            if rank != 0 {
                                docs[w] = docs[r + i];
                                w += 1;
                                locs.push((b, rank - 1));
                                kept.push((r + i) as u32);
                            }
                        }
                        let last_candidate = docs[r_end - 1];
                        p = ids.partition_point(|&x| x < last_candidate);
                        r = r_end;
                    }
                }
                while r < n && docs[r] <= block_last {
                    let d = docs[r];
                    p = seek_sorted::<false>(ids, p, d);
                    if p < ids.len() && ids[p] == d {
                        docs[w] = d;
                        w += 1;
                        locs.push((b, p as u32));
                        kept.push(r as u32);
                    }
                    r += 1;
                }
                self.pos = p.min(ids.len().saturating_sub(1));
            }
            count_work!(RetainBlocksNoSurvivor, w == kept_before);
        }
        docs.truncate(w);
    }

    /// Block `b`'s tfs, decoded into `out` (resized to the block's count)
    /// without expanding its doc ids. A pre-decoded cursor's single block is
    /// its buffer.
    pub(super) fn block_tfs_into(&self, b: usize, out: &mut Vec<u32>) {
        if self.predecoded {
            out.clear();
            out.extend_from_slice(&self.block_tfs[..self.block_n]);
            return;
        }
        let block = self.blocks[b];
        let hdr = self.block_header(b);
        let raw = &self.bytes[block.block_byte_offset..block.block_byte_end];
        out.clear();
        out.resize(BLOCK_LEN, 0);
        decode_block_tfs(raw, &hdr, out);
        out.truncate(hdr.count());
    }

    /// Materialize a `contains`-probed cursor at `doc`: ensure the current
    /// block is decoded and `pos` points at `doc`. A membership probe
    /// (`contains`) advances `current_block` but, on a **bitset block**,
    /// answers by bit-test without decoding — leaving `block_doc_ids`,
    /// `block_tfs`, and `pos` stale. The phrase position-verification path
    /// needs the fully decoded block; this decodes it (only when the current
    /// block isn't already decoded) and scans `pos` up to `doc`. Callers
    /// pass a `doc` a preceding `contains(doc)` confirmed is present, arriving
    /// in ascending order, so the forward `pos` scan always lands on it.
    pub(super) fn materialize_at(&mut self, doc: u32) {
        if self.decoded_block != self.current_block {
            self.decode_current_block();
        }
        while self.pos < self.block_n && self.block_doc_ids[self.pos] < doc {
            self.pos += 1;
        }
    }

    /// Put a cursor that was only probed back into iteration at its first
    /// doc at or after `target`: a probe may have left the buffers on another
    /// block, so the block holding `target` is found from the block table,
    /// decoded whole, and `pos` set in it. For a term on the long form only.
    pub(super) fn reseek(&mut self, target: u32) {
        debug_assert!(!self.predecoded, "a pre-decoded cursor needs no reseek");
        if !self.advance_current_block_to(target) {
            return;
        }
        if self.current_block > self.inspect_block {
            self.inspect_block = self.current_block;
        }
        self.decode_current_block();
        self.pos = self.block_doc_ids[..self.block_n].partition_point(|&d| d < target);
    }

    /// Make the buffers hold the whole current block with the cursor still
    /// on its current doc: a block held lazily, or only probed, is decoded
    /// and `pos` brought back to that doc. A no-op when the block is already
    /// decoded. Callers that read the block's pair index or positions need
    /// this first.
    pub(super) fn hold_whole_block(&mut self) {
        if self.decoded_block != self.current_block {
            let doc = self.current_doc_id();
            self.materialize_at(doc);
        }
    }

    /// Locate `doc` in a bitset block: its bit index within the presence
    /// bitset, the word holding it and where the bitset ends (the tf
    /// array's start). `None` when `doc` lies below the block's origin or
    /// past its last word — absent either way.
    #[inline]
    fn bitset_word(raw: &[u8], hdr: &BlockHeader, doc: u32) -> Option<(usize, u64, usize)> {
        if doc < hdr.base {
            return None;
        }
        let bit = (doc - hdr.base) as usize;
        let bitset_end = raw.len() - hdr.tfs_size();
        let word_at = hdr.payload() + (bit / 64) * 8;
        if word_at + 8 > bitset_end {
            return None;
        }
        let word = u64::from_le_bytes(raw[word_at..word_at + 8].try_into().expect("8 bytes"));
        Some((bit, word, bitset_end))
    }

    /// Whether a dense (bitset or run) block holds `doc`: a bit test, or a
    /// range check for a run. Unlike [`Self::dense_rank`] it counts no
    /// presence bits.
    #[inline(always)]
    fn dense_contains(raw: &[u8], hdr: &BlockHeader, doc: u32) -> bool {
        if hdr.encoding == ENCODING_RUN {
            return doc
                .checked_sub(hdr.base)
                .is_some_and(|rank| (rank as usize) < hdr.count());
        }
        Self::bitset_word(raw, hdr, doc).is_some_and(|(bit, word, _)| (word >> (bit % 64)) & 1 == 1)
    }

    /// Rank of `doc` among a dense (bitset or run) block's docs, which is
    /// its index into the block's tf array, or `None` when the block does
    /// not hold it.
    #[inline(always)]
    fn dense_rank(raw: &[u8], hdr: &BlockHeader, doc: u32) -> Option<usize> {
        if hdr.encoding == ENCODING_RUN {
            let rank = doc.checked_sub(hdr.base)? as usize;
            return (rank < hdr.count()).then_some(rank);
        }
        let (bit, word, bitset_end) = Self::bitset_word(raw, hdr, doc)?;
        ((word >> (bit % 64)) & 1 == 1)
            .then(|| Self::bitset_tf_rank(raw, hdr.payload(), bit, word, bitset_end) as usize)
    }

    /// Rank of the doc at in-block position `bit` among a bitset block's
    /// presence bits — the count of set bits before `bit`, i.e. that doc's
    /// index into the block's doc-order tf array. `word` is the presence word
    /// already loaded at `bit`'s position; `bitset_end` is the end of the
    /// presence bitmap (start of the tf array). The caller has checked the
    /// bit is set.
    #[inline]
    fn bitset_tf_rank(raw: &[u8], payload: usize, bit: usize, word: u64, bitset_end: usize) -> u32 {
        let word_idx = bit / 64;
        let presence = &raw[payload..bitset_end];
        let mut rank: u32 = 0;
        for w in presence[..word_idx * 8].chunks_exact(8) {
            rank += u64::from_le_bytes(w.try_into().expect("8 bytes")).count_ones();
        }
        let below = if bit.is_multiple_of(64) {
            0u64
        } else {
            (1u64 << (bit % 64)) - 1
        };
        rank + (word & below).count_ones()
    }

    /// The tf at `rank` of the current bitset block for a probe. Normally
    /// the block's tf array is unpacked once (doc order) and reused across
    /// a run of probes into the same block — the union and intersection
    /// kernels probe a dense block many times, and one unpack of its lanes
    /// beats a bit-field read per probe (measured: reading the single lane
    /// cost union 7% and intersection 5%). While the block is held lazily,
    /// though, `block_tfs[0]` is the published doc's tf and `pos` names
    /// it; unpacking the block over it would make `current_tf()` report
    /// rank 0's tf for the published doc, so a probe then reads its lane
    /// alone and leaves the buffers as they are.
    #[inline]
    fn bitset_tf_for_probe(
        lazy: bool,
        current_block: usize,
        tf_decoded_block: &mut usize,
        block_tfs: &mut [u32],
        raw: &[u8],
        hdr: &BlockHeader,
        rank: usize,
    ) -> u32 {
        if lazy {
            return dense_tf_at(raw, hdr, rank);
        }
        if *tf_decoded_block != current_block {
            decode_block_tfs(raw, hdr, block_tfs);
            *tf_decoded_block = current_block;
        }
        block_tfs[rank]
    }

    /// The postings in `[lo, hi]`, appended to `docs` and `tfs` in doc
    /// order. Moves the block cursor forward as [`Self::probe_tfs`] does, so
    /// the two can share a cursor while each asks only about docs past every
    /// doc or range asked before. Decodes only blocks that overlap the range.
    pub(super) fn collect_range(
        &mut self,
        lo: u32,
        hi: u32,
        docs: &mut Vec<u32>,
        tfs: &mut Vec<u32>,
    ) {
        if self.predecoded {
            let ids = &self.block_doc_ids[..self.block_n];
            let (a, b) = (
                ids.partition_point(|&d| d < lo),
                ids.partition_point(|&d| d <= hi),
            );
            docs.extend_from_slice(&ids[a..b]);
            tfs.extend_from_slice(&self.block_tfs[a..b]);
            return;
        }
        self.advance_current_block_to(lo);
        while self.current_block < self.blocks.len() {
            if self.decoded_block != self.current_block || self.is_lazy() {
                self.decode_current_block();
            }
            let n = self.block_n;
            let ids = &self.block_doc_ids[..n];
            let (a, b) = (
                ids.partition_point(|&d| d < lo),
                ids.partition_point(|&d| d <= hi),
            );
            docs.extend_from_slice(&ids[a..b]);
            tfs.extend_from_slice(&self.block_tfs[a..b]);
            if self.blocks[self.current_block].last_doc_id >= hi {
                self.pos = b.min(n.saturating_sub(1));
                return;
            }
            self.current_block += 1;
        }
    }

    /// [`Self::bitset_probe_tf`] over an ascending batch: `out[i]` is the tf
    /// of `docs[i]` in this term, or `0` when the term does not hold it. The
    /// block covering the next doc is found from the skip table without a
    /// decode; a dense block answers each doc by rank, and a packed block is
    /// decoded once and walked with one forward pointer for every doc of
    /// the batch it covers. Same contract as the single probe: docs only
    /// ascend across calls, and a cursor probed this way is not iterated.
    pub(super) fn probe_tfs(&mut self, docs: &[u32], out: &mut [u32]) {
        debug_assert_eq!(docs.len(), out.len());
        if self.predecoded {
            let ids = &self.block_doc_ids[..self.block_n];
            for (o, d) in out.iter_mut().zip(docs) {
                *o = ids.binary_search(d).map_or(0, |i| self.block_tfs[i]);
            }
            return;
        }
        let n_docs = docs.len();
        let mut k = 0usize;
        while k < n_docs {
            let d = docs[k];
            if !self.advance_current_block_to(d) {
                out[k..].fill(0);
                return;
            }
            let block = self.blocks[self.current_block];
            let last = block.last_doc_id;
            let hdr = self.current_header();
            if is_dense_encoding(hdr.encoding) {
                let lazy = self.is_lazy();
                let raw = &self.bytes[block.block_byte_offset..block.block_byte_end];
                // Several targets in this block (or its table already built):
                // count the presence words once. A lone target counts only
                // the words before it, cheaper than building the table.
                let in_block = docs[k..].partition_point(|&d| d <= last);
                if hdr.encoding != ENCODING_RUN
                    && (in_block >= BITSET_PREFIX_MIN_TARGETS
                        || self.scratch.prefix_block == self.current_block)
                {
                    if self.scratch.prefix_block != self.current_block {
                        let bitset_end = raw.len() - hdr.tfs_size();
                        let presence = &raw[hdr.payload()..bitset_end];
                        self.scratch.prefix.clear();
                        self.scratch.prefix.resize(presence.len() / 8, 0);
                        let mut acc = 0u32;
                        for (slot, w) in
                            self.scratch.prefix.iter_mut().zip(presence.chunks_exact(8))
                        {
                            *slot = acc;
                            acc += u64::from_le_bytes(w.try_into().expect("8 bytes")).count_ones();
                        }
                        self.scratch.prefix_block = self.current_block;
                    }
                    while k < n_docs && docs[k] <= last {
                        let rank =
                            Self::bitset_word(raw, &hdr, docs[k]).and_then(|(bit, word, _)| {
                                let below = (1u64 << (bit % 64)).wrapping_sub(1);
                                ((word >> (bit % 64)) & 1 == 1).then(|| {
                                    (self.scratch.prefix[bit / 64] + (word & below).count_ones())
                                        as usize
                                })
                            });
                        out[k] = match rank {
                            Some(rank) => Self::bitset_tf_for_probe(
                                lazy,
                                self.current_block,
                                &mut self.tf_decoded_block,
                                &mut self.block_tfs,
                                raw,
                                &hdr,
                                rank,
                            ),
                            None => 0,
                        };
                        k += 1;
                    }
                    continue;
                }
                while k < n_docs && docs[k] <= last {
                    out[k] = match Self::dense_rank(raw, &hdr, docs[k]) {
                        Some(rank) => Self::bitset_tf_for_probe(
                            lazy,
                            self.current_block,
                            &mut self.tf_decoded_block,
                            &mut self.block_tfs,
                            raw,
                            &hdr,
                            rank,
                        ),
                        None => 0,
                    };
                    k += 1;
                }
                continue;
            }
            if self.decoded_block != self.current_block || self.is_lazy() {
                self.decode_current_block();
            }
            let n = self.block_n;
            let ids = &self.block_doc_ids[..n];
            let mut p = self.pos.min(n);
            // Targets in this block about as dense as its postings (a
            // balanced pair): rank them all against the block's remaining
            // postings by bitmap, no target waiting on another; when their
            // span is too wide for the bitmap, a branch-free merge, which
            // writes every target's answer and advances whichever side is
            // behind by its comparison. The stepping loop below mispredicts
            // on nearly every step when the two lists interleave; it stays
            // for sparse targets, where it skips long stretches of postings.
            let k_end = k + docs[k..].partition_point(|&d| d <= last);
            if (k_end - k) * BALANCED_PROBE_RATIO >= n - p {
                let tfs = &self.block_tfs[..n];
                if p < n
                    && probe_by_bitmap(&ids[p..], &tfs[p..], &docs[k..k_end], &mut out[k..k_end])
                {
                    // A later probe may bring more targets in this block: leave
                    // the cursor at the first posting not below the last target,
                    // as the merge would.
                    let last_target = docs[k_end - 1];
                    p += ids[p..].partition_point(|&x| x < last_target);
                    k = k_end;
                    self.pos = p.min(n.saturating_sub(1));
                    continue;
                }
                while k < k_end && p < n {
                    let (t, x) = (docs[k], ids[p]);
                    out[k] = if t == x { tfs[p] } else { 0 };
                    k += usize::from(t <= x);
                    p += usize::from(x <= t);
                }
                out[k..k_end].fill(0);
                k = k_end;
                self.pos = p.min(n.saturating_sub(1));
                continue;
            }
            while k < n_docs && docs[k] <= last {
                let t = docs[k];
                p = seek_sorted::<true>(ids, p, t);
                out[k] = match p < n && ids[p] == t {
                    true => self.block_tfs[p],
                    false => 0,
                };
                k += 1;
            }
            self.pos = p.min(n.saturating_sub(1));
        }
    }

    /// Membership probe returning the doc's tf **without expanding the
    /// block's doc ids**, `None` when the term does not hold `doc`. On a
    /// dense (bitset or run) block it locates the doc by rank and reads its
    /// one tf from the tf array (decoded once per block) — never
    /// materializing the 128 doc ids, which is the dominant cost of a
    /// completion probe on common terms. On a packed block there is no rank
    /// shortcut (the doc ids must be decoded to locate the doc), so it falls
    /// back to `skip_to` + `current_tf`. Like [`Self::contains`] it advances
    /// `current_block`, so a cursor probed this way must not also be
    /// iterated.
    pub(super) fn bitset_probe_tf(&mut self, doc: u32) -> Option<u32> {
        if !self.advance_current_block_to(doc) {
            return None;
        }
        // Pre-decoded (inline or short-form) cursor: locate in the buffer.
        if self.predecoded {
            return self.block_doc_ids[..self.block_n]
                .binary_search(&doc)
                .ok()
                .map(|i| self.block_tfs[i]);
        }
        let block = self.blocks[self.current_block];
        let hdr = self.current_header();
        if !is_dense_encoding(hdr.encoding) {
            // PACKED: no rank shortcut — decode + locate like a skip. The
            // in-block step is a linear scan from the cursor's position on
            // purpose: a completion pass probes a block a few docs apart,
            // and every search that bisects (whole block, after a few
            // linear steps, or galloping) measured a quarter slower on a
            // long query — the predictable scan beats the mispredicted
            // halving for gaps under a block.
            self.skip_to(doc);
            return if self.current_doc_id() == doc {
                Some(self.current_tf())
            } else {
                None
            };
        }
        let raw = &self.bytes[block.block_byte_offset..block.block_byte_end];
        // Present: the r-th doc maps to the r-th tf in doc order.
        let rank = Self::dense_rank(raw, &hdr, doc)?;
        Some(Self::bitset_tf_for_probe(
            self.is_lazy(),
            self.current_block,
            &mut self.tf_decoded_block,
            &mut self.block_tfs,
            raw,
            &hdr,
            rank,
        ))
    }

    /// Whether the current block's doc ids and tfs are all decoded in the
    /// buffers (not a lazily held bitset block showing one doc).
    #[inline]
    pub(super) fn holds_whole_block(&self) -> bool {
        !self.is_exhausted()
            && !self.is_lazy()
            && self.decoded_block == self.current_block
            && self.purpose.decodes_tfs()
    }

    /// The current block's presence bitset when it is stored as one: the
    /// doc its first bit stands for, and where its bytes sit in
    /// [`Self::bytes`]. The cursor must hold the block whole
    /// ([`Self::holds_whole_block`]).
    #[cfg(target_arch = "x86_64")]
    pub(super) fn whole_bitset(&mut self) -> Option<(u32, Range<usize>)> {
        debug_assert!(self.holds_whole_block(), "the block is held whole");
        if self.predecoded {
            return None;
        }
        let hdr = self.current_header();
        if hdr.encoding != ENCODING_BITSET {
            return None;
        }
        let block = self.blocks[self.current_block];
        Some((
            hdr.base,
            block.block_byte_offset + hdr.payload()..block.block_byte_end - hdr.tfs_size(),
        ))
    }

    pub(super) fn is_exhausted(&self) -> bool {
        self.current_block >= self.blocks.len()
    }

    /// Docs a full block of this term holds. A wide file writes its
    /// common terms in two sub-blocks and its rarer ones in one, so the
    /// length is the term's: more postings than one sub-block per block
    /// could hold means two. An estimate's unit, not a decoded block's
    /// count, which the header gives.
    #[inline]
    pub(super) fn block_len(&self) -> usize {
        let one_each = (SUB_BLOCK_LEN * self.blocks.len()) as u64;
        block_lanes(self.wide_blocks && self.df > one_each)
    }

    /// The term's posting blocks here. Not an order on terms: a wide file
    /// gives its common terms twice the docs per block, so a term with more
    /// blocks may hold fewer postings — rank by `df`. Inline cursors have 1.
    #[inline(always)]
    pub(super) fn block_count(&self) -> usize {
        self.blocks.len()
    }

    #[inline(always)]
    pub(super) fn current_doc_id(&self) -> u32 {
        if self.is_exhausted() {
            u32::MAX
        } else {
            // A live cursor always has `pos < block_n` — every mutator
            // (`next`, `advance_by`, `skip_to`, `advance_block`) restores it
            // or marks the cursor exhausted (see the `pos` field doc). The
            // extra `pos >= block_n` guard was dead on this hot walk
            // primitive; the debug tripwire fires if a future change breaks
            // the invariant.
            debug_assert!(self.pos < self.block_n);
            self.block_doc_ids[self.pos]
        }
    }

    #[inline(always)]
    pub(super) fn current_tf(&self) -> u32 {
        debug_assert!(!self.is_exhausted() && self.pos < self.block_n);
        debug_assert!(
            !self.is_lazy() || self.tf_decoded_block != self.current_block,
            "a lazily held block's tf buffer was replaced by a whole-block unpack"
        );
        self.block_tfs[self.pos]
    }

    #[inline(always)]
    pub(super) fn current_block_max_bm25(&self) -> f32 {
        if self.is_exhausted() {
            0.0
        } else {
            self.blocks[self.current_block].block_max_bm25
        }
    }

    /// Largest doc_id in the cursor's current block. Used by the BMW
    /// skip step to compute the smallest "next interesting doc_id"
    /// across the prefix.
    #[inline(always)]
    pub(super) fn current_block_last_doc_id(&self) -> u32 {
        if self.is_exhausted() {
            u32::MAX
        } else {
            self.blocks[self.current_block].last_doc_id
        }
    }

    /// Shallow-advance the inspect-block pointer to the block that
    /// would contain `target`. Does NOT decode and does NOT touch the
    /// doc cursor (`current_block`, `pos`, decoded buffers stay put);
    /// only the lightweight `inspect_block` index moves. Used by the
    /// BMW UB sum at `pivot_doc` for cursors whose current_doc lags
    /// pivot_doc — their relevant block-max is the block containing
    /// pivot_doc, not their current decoded block.
    ///
    /// Monotonically advances; calling this for monotonically-
    /// increasing `target` across WAND iterations gives amortized
    /// O(1) per call.
    pub(super) fn shallow_advance_block_to(&mut self, target: u32) {
        // Never let inspect_block fall behind current_block — once
        // the doc cursor has decoded past a block, that block's
        // metadata is no longer relevant.
        if self.inspect_block < self.current_block {
            self.inspect_block = self.current_block;
        }
        while self.inspect_block < self.blocks.len()
            && self.blocks[self.inspect_block].last_doc_id < target
        {
            self.inspect_block += 1;
        }
    }

    /// Maximum `block_max_bm25` across all blocks of this cursor whose
    /// doc-id range overlaps `[range_start, range_end]` (inclusive on
    /// both ends). Used by AND block-max pruning to compute a safe
    /// upper bound on this cursor's contribution across the leader's
    /// current block — a single-block lookup at one boundary
    /// underestimates when the leader's range spans multiple
    /// cursor blocks with varying block_max. Uses `inspect_block` as
    /// a hint pointer so monotonically-advancing leader ranges amortize
    /// to O(1) amortized per call.
    pub(super) fn block_max_in_range(&mut self, range_start: u32, range_end: u32) -> f32 {
        self.block_max_and_density_in_range(range_start, range_end)
            .0
    }

    /// [`Self::block_max_in_range`] together with an estimate of this
    /// term's docs in the range: the overlapping blocks hold
    /// [`BLOCK_LEN`] docs each over their combined doc-id span, so the
    /// range's share of that span is its share of those docs. `0` when the
    /// cursor is exhausted.
    pub(super) fn block_max_and_density_in_range(
        &mut self,
        range_start: u32,
        range_end: u32,
    ) -> (f32, f32) {
        if self.is_exhausted() {
            return (0.0, 0.0);
        }
        // Nothing of this term lies before its current doc, so the range
        // starts there: a range the cursor has already passed is bounded by
        // 0, not by the maximum of the block the cursor still sits in (a
        // rare term held in one block would otherwise bound every window).
        // A probed cursor's current doc may trail its true position, never
        // lead it, so this start stays at or below the term's next doc.
        let range_start = range_start.max(self.current_doc_id());
        if range_start > range_end {
            return (0.0, 0.0);
        }
        // Advance inspect_block to the first block whose last_doc_id
        // could intersect the range. shallow_advance_block_to lands on
        // the first block with last_doc_id >= range_start, which is
        // exactly the first block that can overlap the range.
        self.shallow_advance_block_to(range_start);
        let mut max: f32 = 0.0;
        let mut i = self.inspect_block;
        while i < self.blocks.len() {
            // Block i starts at the doc right after the previous block's
            // last_doc_id (or doc 0 if i == 0). Once block_start exceeds
            // range_end the rest of the blocks lie strictly past the
            // range; stop walking.
            let block_start = if i == 0 {
                0u32
            } else {
                self.blocks[i - 1].last_doc_id.saturating_add(1)
            };
            if block_start > range_end {
                break;
            }
            let m = self.blocks[i].block_max_bm25;
            if m > max {
                max = m;
            }
            i += 1;
        }
        let first = self.inspect_block;
        if i == first {
            return (max, 0.0);
        }
        let span_start = match first {
            0 => 0u32,
            _ => self.blocks[first - 1].last_doc_id.saturating_add(1),
        };
        let span = f64::from(self.blocks[i - 1].last_doc_id) - f64::from(span_start) + 1.0;
        let range = f64::from(range_end.max(range_start)) - f64::from(range_start) + 1.0;
        let docs = (i - first) as f64 * self.block_len() as f64 * (range / span).clamp(0.0, 1.0);
        (max, docs as f32)
    }

    /// Block-max-BM25 at the inspect-block pointer. Pair with
    /// `shallow_advance_block_to(pivot_doc)` to bound the cursor's
    /// contribution at pivot_doc.
    pub(super) fn inspect_block_max_bm25(&self) -> f32 {
        if self.inspect_block >= self.blocks.len() {
            0.0
        } else {
            self.blocks[self.inspect_block].block_max_bm25
        }
    }

    /// Last doc_id in the block at the inspect-block pointer. Used
    /// for the BMW skip target — the smallest "next interesting doc"
    /// across the prefix is one past the smallest such block-end.
    pub(super) fn inspect_block_last_doc_id(&self) -> u32 {
        if self.inspect_block >= self.blocks.len() {
            u32::MAX
        } else {
            self.blocks[self.inspect_block].last_doc_id
        }
    }

    /// Advance one position. Crosses block boundaries automatically;
    /// decodes the next block on demand.
    #[inline(always)]
    pub(super) fn next(&mut self) {
        if self.is_exhausted() {
            return;
        }
        self.pos += 1;
        if self.pos >= self.block_n {
            self.advance_block();
        }
    }

    /// Advance a known in-block batch, crossing to the next block when
    /// `count` consumes its remaining postings. Unlike [`Self::next`],
    /// callers must not start at or advance past the decoded block end.
    #[inline(always)]
    pub(super) fn advance_by(&mut self, count: usize) {
        debug_assert!(!self.is_exhausted());
        debug_assert!(count > 0 && self.pos + count <= self.block_n);
        self.pos += count;
        // The assertion above makes equality equivalent to `>=` here.
        if self.pos == self.block_n {
            self.advance_block();
        }
    }

    /// Move to and decode the next posting block, or mark the cursor
    /// exhausted when the current block is the last one.
    #[inline(never)]
    pub(super) fn advance_block(&mut self) {
        if self.is_lazy() && self.step_within_lazy_block() {
            return;
        }
        self.current_block += 1;
        if self.current_block > self.inspect_block {
            self.inspect_block = self.current_block;
        }
        if self.current_block < self.blocks.len() {
            self.decode_current_block();
        }
    }

    /// Continue inside a bitset block the cursor entered by a skip. One
    /// more doc is published lazily; on the second consecutive step the
    /// block is expanded and the cursor positioned after the current doc,
    /// since a caller walking the block is better served by the arrays.
    /// Returns `false` when the block holds no further doc.
    fn step_within_lazy_block(&mut self) -> bool {
        let cur = self.block_doc_ids[0];
        let (hdr, range) = self.current_block_bytes();
        let raw = &self.bytes[range];
        if self.lazy_steps == 0 {
            self.lazy_steps = 1;
            return match dense_next_doc(raw, &hdr, cur.saturating_add(1)) {
                Some((doc, rank)) => {
                    self.publish_lazy(doc, rank);
                    true
                }
                None => false,
            };
        }
        self.dense_streak = self.dense_streak.saturating_add(1);
        self.decode_current_block();
        while self.pos < self.block_n && self.block_doc_ids[self.pos] <= cur {
            self.pos += 1;
        }
        self.pos < self.block_n
    }

    /// Publish one doc of the current bitset block as the whole decoded
    /// block. The tf is one lane read (skipped for a `Count` cursor);
    /// the arrays are marked undecoded so `materialize_at`, positions and
    /// the tf probes expand the block if they need it.
    fn publish_lazy(&mut self, doc: u32, rank: usize) {
        let (hdr, range) = self.current_block_bytes();
        let raw = &self.bytes[range];
        self.block_doc_ids[0] = doc;
        if self.purpose.decodes_tfs() {
            self.block_tfs[0] = dense_tf_at(raw, &hdr, rank);
        }
        self.block_n = 1;
        self.pos = 0;
        self.lazy_bit = doc - hdr.base;
        // The buffers now hold one doc, not the block: anything that needs
        // the whole block — `materialize_at`, the phrase path's pair index
        // and tf run, the tf probes' unpack — must see it as undecoded and
        // expand. `decode_current_positions` asserts this on entry.
        self.decoded_block = NO_BLOCK;
        self.tf_decoded_block = NO_BLOCK;
    }

    /// Skip forward so `current_doc_id() >= target`. Uses the skip
    /// table to skip whole blocks when the entire block precedes
    /// `target`. Common-case fast path (target lies within the
    /// already-decoded current block) is just an inlined `pos++`
    /// scan — no re-decode, no `is_exhausted` rechecks.
    #[inline(always)]
    pub(super) fn skip_to(&mut self, target: u32) {
        if self.is_exhausted() {
            return;
        }
        let cur_block = self.current_block;
        let cur_block_last = self.blocks[cur_block].last_doc_id;
        if cur_block_last >= target {
            // Fast path: target is in our currently-decoded block.
            // Just scan pos forward. The `current_doc_id() >= target`
            // guard is folded into this scan — if pos is
            // already at-or-past, the loop body doesn't execute.
            let n = self.block_n;
            while self.pos < n && self.block_doc_ids[self.pos] < target {
                self.pos += 1;
            }
            if self.pos < n {
                return;
            }
            // Walked off the end of the decoded block (rare under
            // skip-table invariants); fall through to cross-block.
        }
        self.skip_to_cross_block(target);
    }

    /// Skip whole blocks from the current one on, while each block's max
    /// plus `others_ub` stays at or under `threshold` and the block ends
    /// before `end_doc`. The caller has already found the current block
    /// under that bar. Only block metadata is read on the way; the one
    /// block the cursor lands on is decoded. A block reaching `end_doc` is
    /// never skipped, because the bar may not hold past it.
    pub(super) fn skip_blocks_under(&mut self, others_ub: f32, threshold: f32, end_doc: u32) {
        debug_assert!(!self.is_exhausted());
        let mut b = self.current_block;
        while b + 1 < self.blocks.len()
            && self.blocks[b + 1].block_max_bm25 + others_ub <= threshold
            && self.blocks[b + 1].last_doc_id < end_doc
        {
            b += 1;
        }
        self.skip_to_cross_block(self.blocks[b].last_doc_id.saturating_add(1));
    }

    /// Cross-block path of `skip_to`: target is past the current
    /// decoded block. Advances `current_block` via the skip table,
    /// decodes the new block (only when crossing), and scans pos.
    /// Pulled out so the within-block fast path stays small enough
    /// to inline at every call site.
    #[cold]
    pub(super) fn skip_to_cross_block(&mut self, target: u32) {
        let from_block = self.current_block;
        self.advance_current_block_to(target);
        if self.current_block > self.inspect_block {
            self.inspect_block = self.current_block;
        }
        if self.is_exhausted() {
            return;
        }
        let left_lazy = self.is_lazy() && self.current_block != from_block;
        if left_lazy || self.current_block > from_block + 1 {
            // A probe that leaves a lazy block after one doc, or jumps past
            // whole blocks, is sparse: serve the next bitset block lazily.
            self.dense_streak = 0;
            self.eager_blocks = 0;
        } else if self.dense_streak >= 2 && self.current_block != from_block {
            // Eager, moving block to block: every so often try one lazy
            // probe again; if the block expands anyway the streak returns.
            self.eager_blocks += 1;
            if self.eager_blocks >= EAGER_RETRY_BLOCKS {
                self.eager_blocks = 0;
                self.dense_streak = 1;
            }
        }
        if !self.predecoded
            && self.dense_streak < 2
            && is_dense_encoding(self.current_header().encoding)
        {
            // A skip into a bitset block is a probe: publish the one doc
            // the caller asked for instead of expanding all 128. A rare
            // anchor's WAND touches a stopword block twice (the pivot, then
            // the doc after it), so two lazy probes are allowed; a third
            // skip into the same block is a caller walking it by skips (a
            // stopword AND), which the expansion serves better.
            let again = self.is_lazy() && self.current_block == from_block;
            let steps = match again {
                true => self.lazy_steps + 1,
                false => 0,
            };
            if steps < 2 {
                let (hdr, range) = self.current_block_bytes();
                let raw = &self.bytes[range];
                if let Some((doc, rank)) = dense_next_doc(raw, &hdr, target) {
                    self.publish_lazy(doc, rank);
                    self.lazy_steps = steps;
                    return;
                }
            }
            self.dense_streak = self.dense_streak.saturating_add(1);
        }
        self.decode_current_block();
        while self.pos < self.block_n && self.block_doc_ids[self.pos] < target {
            self.pos += 1;
        }
        if self.pos >= self.block_n {
            self.current_block += 1;
            if self.current_block > self.inspect_block {
                self.inspect_block = self.current_block;
            }
            if self.current_block < self.blocks.len() {
                self.decode_current_block();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::thread;

    use bytes::Bytes;
    use rand::{RngExt, SeedableRng, rngs::StdRng};
    use rand_distr::{Distribution, LogNormal};

    use super::*;
    use crate::superfile::{
        format::fts::COARSE_BLOCK_MAX_SPAN,
        fts::{
            bm25,
            builder::FtsBuilder,
            posting::{ENCODING_BITSET, ENCODING_PACKED, ENCODING_PATCHED, block_encoding},
            reader::{FtsReader, QueryIdf},
        },
    };

    #[test]
    fn a_poisoned_block_table_cache_still_serves() {
        // A cache whose lock a panicking thread held, then a table put in
        // and read back.
        // - The table goes in and comes back out.
        // This test pins that one panic does not fail every later query on
        // the reader that owns the cache.
        let cache = BlockTableCache::default();
        let poisoner = thread::scope(|s| {
            s.spawn(|| {
                let _held = cache.tables.lock();
                panic!("poison the lock");
            })
            .join()
        });
        assert!(poisoner.is_err() && cache.tables.is_poisoned());
        let block = BlockMeta {
            last_doc_id: 0,
            block_byte_offset: 0,
            block_byte_end: 0,
            block_max_bm25: 1.0,
        };
        let table: Arc<[BlockMeta]> = vec![block; BLOCK_TABLE_CACHE_MIN_BLOCKS].into();
        cache.put((0, 1), &table, 1.0);
        let (got, _) = cache.get((0, 1)).expect("the table was cached");
        assert!(Arc::ptr_eq(&got, &table));
    }

    #[test]
    fn seek_sorted_lands_where_a_partition_point_does() {
        let mut x: u64 = 0x2545_F491_4F6C_DD1D;
        let mut rng = move |m: u64| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x % m
        };
        for case in 0..400 {
            let n = rng(160) as usize;
            let gap = 1 + rng(if case % 2 == 0 { 3 } else { 40 }) as u32;
            // Straddle the sign bit, where the lanes' ordering key flips.
            let mut d = if case % 5 == 0 {
                0x7FFF_FF00
            } else {
                rng(64) as u32
            };
            let ids: Vec<u32> = (0..n)
                .map(|_| {
                    d += 1 + rng(u64::from(gap)) as u32;
                    d
                })
                .collect();
            let hi = ids.last().map_or(64, |&l| u64::from(l) + 3);
            let mut p = 0;
            for _ in 0..20 {
                let t = (rng(hi) as u32).max(ids.get(p).copied().unwrap_or(0));
                let want = p + ids[p..].partition_point(|&v| v < t);
                assert_eq!(
                    super::seek_sorted::<false>(&ids, p, t),
                    want,
                    "case {case} target {t}"
                );
                p = super::seek_sorted::<true>(&ids, p, t);
                assert_eq!(p, want, "case {case} target {t}");
            }
            assert_eq!(
                super::seek_sorted::<true>(&ids, 0, u32::MAX),
                ids.partition_point(|&v| v < u32::MAX)
            );
        }
    }

    #[test]
    fn probe_by_bitmap_answers_as_a_lookup_does() {
        let mut x: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut rng = move |m: u64| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x % m
        };
        for case in 0..400 {
            let start = rng(10_000) as u32;
            let mut ids: Vec<u32> = Vec::new();
            let mut d = start;
            for _ in 0..1 + rng(128) {
                d += 1 + rng(case % 7 + 1) as u32;
                ids.push(d);
            }
            let tfs: Vec<u32> = (0..ids.len()).map(|_| 1 + rng(9) as u32).collect();
            let mut targets: Vec<u32> = (0..1 + rng(128))
                .map(|_| start + rng(u64::from(d - start) + 64) as u32)
                .collect();
            targets.sort_unstable();
            targets.dedup();
            let mut out = vec![u32::MAX; targets.len()];
            // At most 128 ids at most seven apart: always inside the bitmap.
            assert!(super::probe_by_bitmap(&ids, &tfs, &targets, &mut out));
            for (t, o) in targets.iter().zip(&out) {
                let want = ids.binary_search(t).map_or(0, |i| tfs[i]);
                assert_eq!(*o, want, "case {case} target {t}");
            }
        }
    }

    #[test]
    fn rank_by_bitmap_refuses_an_empty_block_or_a_span_past_the_bitmap() {
        let mut out = [7u32; 2];
        assert!(!rank_by_bitmap(&[], &[1, 2], &mut out));
        // Ids one bit past the bitmap's span apart: refused.
        let span = (PROBE_BITMAP_WORDS * 64) as u32;
        assert!(!rank_by_bitmap(&[0, span], &[0, span], &mut out));
        assert_eq!(out, [7, 7], "nothing written on a refusal");
        // One bit less fits, and ranks both ends.
        assert!(rank_by_bitmap(&[0, span - 1], &[0, span - 1], &mut out));
        assert_eq!(out, [1, 2]);
    }

    /// The per-block BM25 upper bound stored in the skip table must be a
    /// valid upper bound over the *query-time* score of every document in
    /// that block. Query-time scoring reads each document's length from the
    /// byte-quantized norm table, which truncates the length downward — and
    /// a shorter length yields a *higher* BM25 score. If the stored block
    /// max is computed from the exact (un-truncated) length, it lands below
    /// the query score of a doc whose length quantizes down, and the
    /// block-max skip in the ranked-OR walk drops that doc from the top-k.
    ///
    /// This plants a term spanning several blocks whose documents
    /// all have a length in the quantize-down region, then walks the term's
    /// cursor and asserts `block_max >= query_score` for every posting.
    /// Without the length-consistent block bound the assertion fires on the
    /// highest-tf doc in each block; a small-doc corpus (every length in the
    /// exact-quantization region) never exercises it.
    /// A corpus shaped like real text: log-normal lengths (median 89
    /// tokens, a long tail) and one common term drawn per token with the
    /// probability of a Zipf rank-1 word, so its frequency grows with the
    /// document and every block holds documents scoring within a hair of
    /// each other — the shape block-max pruning is most sensitive to.
    fn realistic_reader(n_docs: u32) -> FtsReader {
        let mut rng = StdRng::seed_from_u64(114);
        let lengths = LogNormal::new(4.4886, 1.55).expect("log-normal params");
        let mut b = FtsBuilder::new();
        b.register_column("body".into(), false).expect("register");
        let mut text = String::new();
        for doc_id in 0..n_docs {
            let len = (lengths.sample(&mut rng) as usize).clamp(1, 3000);
            text.clear();
            for _ in 0..len {
                if rng.random_bool(0.069) {
                    text.push_str("common ");
                } else {
                    text.push_str(&format!("f{} ", rng.random_range(0..5000u32)));
                }
            }
            b.add_doc(0, doc_id, text.trim_end()).expect("add doc");
        }
        let json = r#"[{"name":"body","tokenizer":"standard","k1":1.2,"b":0.75}]"#;
        FtsReader::open(Bytes::from(b.finish().expect("finish")), json).expect("open")
    }

    /// Docs of the two-column fixture: `common` in every one spans more
    /// than a coarse span of wide blocks.
    const TWO_COLUMN_DOCS: u32 = (3 * COARSE_BLOCK_MAX_SPAN / 2 * BLOCK_LEN) as u32;

    /// A positional and a positionless column, each with a term spanning
    /// many blocks whose gaps vary, so the length-coded skip table has
    /// to be right in both entry widths.
    fn two_column_reader() -> FtsReader {
        let mut b = FtsBuilder::new();
        b.register_column("pos".into(), true).expect("register");
        b.register_column("flat".into(), false).expect("register");
        let mut text = String::new();
        for doc_id in 0..TWO_COLUMN_DOCS {
            // Every doc has `common`; a stretch of docs carries it several
            // times, and every 500th doc is a long one.
            text.clear();
            let reps = if (doc_id / SUB_BLOCK_LEN as u32).is_multiple_of(3) {
                3
            } else {
                1
            };
            for r in 0..reps {
                text.push_str(&format!("filler{} common ", (doc_id + r) % 97));
            }
            if doc_id % 500 == 0 {
                for i in 0..300 {
                    text.push_str(&format!("w{i} "));
                }
            }
            b.add_doc(0, doc_id, text.trim_end()).expect("add pos");
            b.add_doc(1, doc_id, text.trim_end()).expect("add flat");
        }
        let json = r#"[{"name":"pos","tokenizer":"standard","k1":1.2,"b":0.75,"positions":true},{"name":"flat","tokenizer":"standard","k1":1.2,"b":0.75}]"#;
        FtsReader::open(Bytes::from(b.finish().expect("finish")), json).expect("open")
    }

    /// A same-block tf probe on a lazily held cursor must not disturb the
    /// published doc: `current_tf()` still answers for `current_doc_id()`.
    /// The corpus varies tf within a block, so a buffer overwritten by a
    /// whole-block unpack would show a different doc's tf. Checked on a
    /// term in every doc (run blocks) and one with holes (bitset blocks).
    #[tokio::test]
    async fn same_block_tf_probes_leave_the_lazy_doc_intact() {
        const HOLE_EVERY: u32 = 61;
        let mut b = FtsBuilder::new();
        b.register_column("flat".into(), false).expect("register");
        for doc_id in 0..6000u32 {
            let mut text = String::new();
            for _ in 0..(1 + doc_id % 5) {
                text.push_str("common ");
                if doc_id % HOLE_EVERY != 0 {
                    text.push_str("holey ");
                }
            }
            b.add_doc(0, doc_id, text.trim_end()).expect("add");
        }
        let json = r#"[{"name":"flat","tokenizer":"standard","k1":1.2,"b":0.75}]"#;
        let view = FtsReader::open(Bytes::from(b.finish().expect("finish")), json).expect("open");
        let tf_of = |doc: u32| 1 + doc % 5;
        for (term, holds) in [
            ("common", (|_| true) as fn(u32) -> bool),
            ("holey", |d| d % HOLE_EVERY != 0),
        ] {
            let cursors = view
                .build_term_cursors(0, &[term], QueryIdf::ThisFile, CursorUse::Score, None, None)
                .await
                .expect("cursors");
            let mut c = cursors[0].clone();
            c.skip_to(4_100);
            assert_eq!(c.block_n, 1, "{term}: lazy hold");
            assert_eq!((c.current_doc_id(), c.current_tf()), (4_100, tf_of(4_100)));
            let got = c.bitset_probe_tf(4_105).expect("present");
            assert_eq!(got, tf_of(4_105), "{term}");
            assert_eq!(
                (c.current_doc_id(), c.current_tf()),
                (4_100, tf_of(4_100)),
                "{term}: the lazy doc must be intact after the probe"
            );
            // And the walk on from the lazy doc stays exact.
            for d in (4_100..4_400).filter(|&d| holds(d)) {
                assert_eq!(
                    (c.current_doc_id(), c.current_tf()),
                    (d, tf_of(d)),
                    "{term}: walk {d}"
                );
                c.next();
            }
        }
    }

    /// The tf probe on a packed block steps the cursor to the doc. Every
    /// doc across several blocks must answer exactly as the walk does for
    /// ascending probes, and the cursor must stay on a valid in-block
    /// position throughout.
    #[tokio::test]
    async fn packed_block_tf_probes_match_the_walk() {
        let mut b = FtsBuilder::new();
        b.register_column("flat".into(), false).expect("register");
        let tf_of = |doc: u32| doc.is_multiple_of(37).then(|| 1 + doc % 5);
        for doc_id in 0..60_000u32 {
            let text = match tf_of(doc_id) {
                Some(tf) => vec!["sparse"; tf as usize].join(" "),
                None => "filler".to_string(),
            };
            b.add_doc(0, doc_id, &text).expect("add");
        }
        let json = r#"[{"name":"flat","tokenizer":"standard","k1":1.2,"b":0.75}]"#;
        let view = FtsReader::open(Bytes::from(b.finish().expect("finish")), json).expect("open");
        let cursors = view
            .build_term_cursors(
                0,
                &["sparse"],
                QueryIdf::ThisFile,
                CursorUse::Score,
                None,
                None,
            )
            .await
            .expect("cursors");
        let mut c = cursors[0].clone();
        assert!(c.blocks.len() >= 4, "several blocks");
        for blk in c.blocks.iter() {
            assert_ne!(
                block_encoding(&c.bytes[blk.block_byte_offset..blk.block_byte_end]),
                ENCODING_BITSET,
                "the gap-37 list must pack, or the packed path is not under test"
            );
        }
        for doc in 0..12_000u32 {
            assert_eq!(c.bitset_probe_tf(doc), tf_of(doc), "probe {doc}");
            assert!(c.pos < c.block_n, "probe {doc} left pos out of the block");
            let _ = c.current_doc_id();
        }
        // Past the last block: absent, and the cursor reports exhaustion.
        assert_eq!(c.bitset_probe_tf(100_000), None);
        assert!(c.is_exhausted());
    }

    /// A lazily published block must expand on demand for the callers
    /// that need the whole block: `materialize_at` (positions read the
    /// block's tf array by pair index), `contains` and `bitset_probe_tf` on
    /// the same block, and the doc-at-a-time walk that follows.
    #[tokio::test]
    async fn lazy_block_expands_for_materialize_contains_and_walk() {
        let view = two_column_reader();
        let cursors = view
            .build_term_cursors(
                1,
                &["common"],
                QueryIdf::ThisFile,
                CursorUse::Score,
                None,
                None,
            )
            .await
            .expect("cursors");
        let mut reference = cursors[0].clone();
        let mut walked: Vec<(u32, u32)> = Vec::new();
        while !reference.is_exhausted() {
            walked.push((reference.current_doc_id(), reference.current_tf()));
            reference.next();
        }
        let tf_of = |doc: u32| walked.iter().find(|(d, _)| *d == doc).expect("present").1;

        // materialize_at after a lazy skip: whole block, position on the doc.
        let mut c = cursors[0].clone();
        c.skip_to(3_001);
        assert_eq!(c.block_n, 1, "a skip into a bitset block is lazy");
        c.materialize_at(3_001);
        assert!(c.block_n > 1, "materialize_at expands the block");
        assert_eq!(c.current_doc_id(), 3_001);
        assert_eq!(c.current_tf(), tf_of(3_001));
        // Walking on from there matches the reference.
        let start = walked
            .iter()
            .position(|(d, _)| *d == 3_001)
            .expect("in range");
        for &(d, tf) in &walked[start..start + 200] {
            assert_eq!((c.current_doc_id(), c.current_tf()), (d, tf));
            c.next();
        }

        // contains / bitset_probe_tf on a lazily entered block.
        let mut c = cursors[0].clone();
        c.skip_to(4_100);
        assert!(c.contains(4_105));
        assert_eq!(c.bitset_probe_tf(4_105), Some(tf_of(4_105)));
        assert!(!c.contains(TWO_COLUMN_DOCS));
    }

    /// The lazy probes must stay exact when a caller alternates between
    /// dense stretches (several skips into every block, which switch the
    /// cursor to eager expansion) and sparse jumps (which bring lazy
    /// probing back), including the periodic retry while eager.
    #[tokio::test]
    async fn dense_and_sparse_skip_patterns_match_the_decoded_walk() {
        let view = two_column_reader();
        for purpose in [CursorUse::Score, CursorUse::Count] {
            let cursors = view
                .build_term_cursors(
                    1,
                    &["common"],
                    QueryIdf::ThisFile,
                    CursorUse::Score,
                    None,
                    None,
                )
                .await
                .expect("cursors");
            let mut reference = cursors[0].clone();
            let mut walked: Vec<(u32, u32)> = Vec::new();
            while !reference.is_exhausted() {
                walked.push((reference.current_doc_id(), reference.current_tf()));
                reference.next();
            }
            let expect_at = |target: u32| walked.iter().find(|(d, _)| *d >= target).copied();
            let mut c = cursors[0].clone();
            c.purpose = purpose;
            let mut target = 0u32;
            let mut strides: Vec<u32> = Vec::new();
            strides.extend(std::iter::repeat_n(1, 300)); // dense: every doc, several per block
            strides.extend(std::iter::repeat_n(41, 40)); // one probe per block
            strides.extend(std::iter::repeat_n(2, 200)); // dense again
            strides.extend([700, 700, 700, 3, 3, 3, 900]); // jumps past whole blocks, then dense
            for (k, stride) in strides.into_iter().enumerate() {
                target += stride;
                c.skip_to(target);
                match expect_at(target) {
                    None => assert!(c.is_exhausted(), "step {k} target {target}"),
                    Some((d, tf)) => {
                        assert_eq!(c.current_doc_id(), d, "step {k} target {target}");
                        if purpose.decodes_tfs() {
                            assert_eq!(c.current_tf(), tf, "step {k} target {target}");
                        }
                    }
                }
            }
        }
    }

    /// Every doc of `two_column_reader` carries `common`, so its blocks
    /// are bitset-encoded and a skip publishes one doc lazily. Whatever
    /// mix of skips and steps a kernel takes, the cursor must report the
    /// same (doc, tf) sequence as a plain walk of the fully decoded
    /// blocks — including the step that expands a lazy block mid-walk.
    #[tokio::test]
    async fn lazy_bitset_skips_match_the_decoded_walk() {
        let view = two_column_reader();
        for purpose in [CursorUse::Score, CursorUse::Count] {
            let cursors = view
                .build_term_cursors(
                    1,
                    &["common"],
                    QueryIdf::ThisFile,
                    CursorUse::Score,
                    None,
                    None,
                )
                .await
                .expect("cursors");
            let mut reference = cursors[0].clone();
            let mut walked: Vec<(u32, u32)> = Vec::new();
            while !reference.is_exhausted() {
                walked.push((reference.current_doc_id(), reference.current_tf()));
                reference.next();
            }
            assert_eq!(walked.len(), TWO_COLUMN_DOCS as usize);
            let expect_at = |target: u32| walked.iter().find(|(d, _)| *d >= target).copied();

            let mut c = cursors[0].clone();
            c.purpose = purpose;
            // Probe pattern: strides that land in a new block each time,
            // then inside the same block, then a long jump.
            let mut target = 0u32;
            for stride in [131u32, 7, 1, 1, 1, 3, 2, 900, 1, 5000] {
                target += stride;
                c.skip_to(target);
                match expect_at(target) {
                    None => assert!(c.is_exhausted(), "target {target}"),
                    Some((d, tf)) => {
                        assert_eq!(c.current_doc_id(), d, "target {target}");
                        if purpose.decodes_tfs() {
                            assert_eq!(c.current_tf(), tf, "target {target}");
                        }
                    }
                }
            }
            // Walk pattern after a skip: the steps expand the lazy block
            // and continue from the right position, then cross blocks.
            let mut c = cursors[0].clone();
            c.purpose = purpose;
            c.skip_to(2_600);
            let start = walked
                .iter()
                .position(|(d, _)| *d >= 2_600)
                .expect("in range");
            for (k, &(d, tf)) in walked[start..start + 300].iter().enumerate() {
                assert_eq!(c.current_doc_id(), d, "step {k}");
                if purpose.decodes_tfs() {
                    assert_eq!(c.current_tf(), tf, "step {k}");
                }
                c.next();
            }
            // A skip that stays inside the block the walk is in.
            let target = walked[start + 300].0 + 2;
            c.skip_to(target);
            let (d, tf) = expect_at(target).expect("in range");
            assert_eq!(c.current_doc_id(), d);
            if purpose.decodes_tfs() {
                assert_eq!(c.current_tf(), tf);
            }
        }
    }

    #[tokio::test]
    async fn length_coded_skip_entries_locate_every_block_by_either_route() {
        let view = two_column_reader();
        for (col, positional) in [(0u32, true), (1u32, false)] {
            let cursors = view
                .build_term_cursors(
                    col,
                    &["common"],
                    QueryIdf::ThisFile,
                    CursorUse::Score,
                    None,
                    None,
                )
                .await
                .expect("cursors");
            let cursor = &cursors[0];
            assert!(
                cursor.blocks.len() > COARSE_BLOCK_MAX_SPAN,
                "premise: {} blocks cross a span",
                cursor.blocks.len()
            );
            let postings: &[u8] = cursor.bytes.as_ref();
            let meta = TermMeta::parse(postings, 0, positional).expect("meta");
            assert_eq!(meta.num_blocks, cursor.blocks.len());
            assert_eq!(meta.skip_entry_bytes, skip_entry::bytes(positional));
            // Sequential accumulation and the random route (span start plus
            // summed lengths) agree with each other and with the cursor.
            let mut prev_end = None;
            let mut last_pos_off = 0u32;
            for i in 0..meta.num_blocks {
                let sequential = meta.block_range_in_term(postings, i, prev_end);
                let random = meta.block_range_in_term(postings, i, None);
                assert_eq!(sequential, random, "block {i}");
                assert_eq!(
                    sequential.start, cursor.blocks[i].block_byte_offset,
                    "block {i}"
                );
                assert_eq!(sequential.end, cursor.blocks[i].block_byte_end, "block {i}");
                prev_end = Some(sequential.end);
                let (last_doc, _) = meta.skip_entry(postings, i);
                assert_eq!(last_doc, cursor.blocks[i].last_doc_id);
                assert_eq!(
                    meta.prev_last_doc_id(postings, i),
                    (i > 0).then(|| cursor.blocks[i - 1].last_doc_id)
                );
                let pos_off = meta.positions_block_offset(postings, i);
                match positional {
                    true => {
                        assert!(i == 0 || pos_off > last_pos_off, "block {i} group offset");
                        last_pos_off = pos_off;
                    }
                    false => assert_eq!(pos_off, 0, "no positions field"),
                }
            }
            // The last block ends where the coarse table begins.
            assert_eq!(prev_end, Some(meta.coarse_start));
            // Every block decodes from its own range and its predecessor's
            // last doc, and the term's docs come out ascending across blocks.
            let mut prev_last: Option<u32> = None;
            let mut d = vec![0u32; BLOCK_LEN];
            for i in 0..meta.num_blocks {
                let range = meta.block_range_in_term(postings, i, None);
                let hdr = BlockHeader::parse(&postings[range.clone()], prev_last, true);
                let n = decode_block_doc_ids(&postings[range], &hdr, &mut d);
                assert!(
                    prev_last.is_none_or(|p| p < d[0]),
                    "block {i} starts after its predecessor"
                );
                assert!(
                    d[..n].windows(2).all(|w| w[0] < w[1]),
                    "block {i} ascending"
                );
                assert_eq!(d[n - 1], cursor.blocks[i].last_doc_id, "block {i} last doc");
                prev_last = Some(d[n - 1]);
            }
        }
    }

    /// Per block of `common`: the bound its cursor decoded and the exact
    /// maximum score under `view`'s statistics, in block order.
    async fn block_bounds_and_maxima(view: &FtsReader) -> Vec<(f32, f32)> {
        let col = &view.columns[0];
        let mut cursors = view
            .build_term_cursors(
                0,
                &["common"],
                QueryIdf::ThisFile,
                CursorUse::Score,
                None,
                None,
            )
            .await
            .expect("cursors");
        let cursor = cursors.first_mut().expect("term present");
        let idf = cursor.idf_weight;
        let blocks: Vec<(u32, f32)> = cursor
            .blocks
            .iter()
            .map(|b| (b.last_doc_id, b.block_max_bm25))
            .collect();
        let mut exact = vec![0.0f32; blocks.len()];
        let mut blk = 0usize;
        while !cursor.is_exhausted() {
            let doc = cursor.current_doc_id();
            while blk + 1 < blocks.len() && doc > blocks[blk].0 {
                blk += 1;
            }
            let score =
                bm25::score_with_dl_norm_k1(idf, cursor.current_tf(), col.dl_norm_k1().get(doc));
            exact[blk] = exact[blk].max(score);
            cursor.next();
        }
        blocks.iter().map(|b| b.1).zip(exact).collect()
    }

    /// At the statistics the file declares, every stored bound is the
    /// block's maximum to the last bit (plus the one-ULP guard), and a
    /// `k1`/`b` override — the only remaining reason a bound is scored
    /// away from what it was baked at — leaves it sound. Exactness on the
    /// default path is what keeps pruning intact: a common term's block
    /// maxima sit so close together that even a percent of looseness
    /// admits most of the blocks a tight bound would skip.
    #[tokio::test]
    async fn bounds_are_exact_at_the_declared_statistics_and_sound_under_an_override() {
        let reader = realistic_reader(12_000);
        assert_eq!(reader.columns[0].bound_scale(), 1.0);
        let baked = block_bounds_and_maxima(&reader).await;
        assert!(baked.len() > 30, "need a long posting list to say anything");
        for (i, &(bound, max)) in baked.iter().enumerate() {
            assert!(
                bound == max.next_up(),
                "block {i}: bound {bound} is not the exact maximum {max} plus one ULP"
            );
        }

        let view = reader.with_bm25_override(bm25::Bm25Params::new(0.9, 0.4));
        assert!(
            view.columns[0].bound_scale() > 1.0,
            "an override owes an inflation factor"
        );
        let overridden = block_bounds_and_maxima(&view).await;
        for (i, &(bound, max)) in overridden.iter().enumerate() {
            assert!(
                bound >= max,
                "override block {i}: bound {bound} below max {max}"
            );
        }
    }

    /// The declared average is a rounded fixed-point value. Bounds are
    /// baked at exactly that value and the norm table is built from it,
    /// so an average the fixed point cannot represent exactly still
    /// leaves every bound one ULP above its block's maximum.
    #[tokio::test]
    async fn bounds_stay_exact_when_the_average_is_not_exactly_representable() {
        let mut b = FtsBuilder::new();
        b.register_column("body".into(), false).expect("register");
        // 501 tokens over 500 documents: an average of 1.002.
        for doc in 0..500u32 {
            let text = if doc == 250 {
                "common common"
            } else {
                "common"
            };
            b.add_doc(0, doc, text).expect("add doc");
        }
        let json = r#"[{"name":"body","tokenizer":"standard","k1":1.2,"b":0.75}]"#;
        let reader = FtsReader::open(Bytes::from(b.finish().expect("finish")), json).expect("open");
        assert_eq!(reader.columns[0].avgdl(), bm25::stored_avgdl(1.002));
        for (i, (bound, max)) in block_bounds_and_maxima(&reader)
            .await
            .into_iter()
            .enumerate()
        {
            assert!(
                bound == max.next_up(),
                "block {i}: bound {bound} vs max {max}"
            );
        }
    }

    #[tokio::test]
    async fn block_max_bounds_query_time_score() {
        // A length that truncates under the one-byte length quantizer:
        // `dequantize_len(quantize_len(200)) == 192`, so a length-200 doc is
        // scored as if length 192 and scores *higher* than at its true
        // length.
        const DOC_LEN: usize = 200;
        assert!(
            bm25::dequantize_len(bm25::quantize_len(DOC_LEN as u32)) < DOC_LEN as u32,
            "corpus doc length must quantize downward to exercise the bound"
        );
        // The term under test lives in this many docs — enough to span
        // multiple blocks so the block-max skip engages.
        const TERM_DOCS: u32 = 2 * BLOCK_LEN as u32 + 4;
        // Total corpus size. Kept well above `TERM_DOCS` so the term's IDF
        // is large enough that the quantization-induced score gap is well
        // clear of `f32` rounding and the assertion is decisive.
        const N_DOCS: u32 = 5 * TERM_DOCS;

        let mut b = FtsBuilder::new();
        b.register_column("body".into(), false)
            .expect("register column");
        for doc_id in 0..N_DOCS {
            // Every doc is `DOC_LEN` tokens long (so `avgdl == DOC_LEN` and
            // every length quantizes down identically). The term docs carry
            // `common` with a term frequency of 1..=3 — a genuine per-block
            // spread of scores whose maximum is the highest-tf doc — padded
            // with a filler token; the rest are filler only.
            let common_tf = if doc_id < TERM_DOCS {
                1 + (doc_id % 3) as usize
            } else {
                0
            };
            let mut text = String::with_capacity(DOC_LEN * 5);
            for _ in 0..common_tf {
                text.push_str("common ");
            }
            for _ in 0..(DOC_LEN - common_tf) {
                text.push_str("pad ");
            }
            b.add_doc(0, doc_id, text.trim_end()).expect("add doc");
        }
        let bytes = Bytes::from(b.finish().expect("finish builder"));
        let json = r#"[{"name":"body","tokenizer":"standard","k1":1.2,"b":0.75}]"#;
        let reader = FtsReader::open(bytes, json).expect("open FtsReader");

        let mut cursors = reader
            .build_term_cursors(
                0,
                &["common"],
                QueryIdf::ThisFile,
                CursorUse::Score,
                None,
                None,
            )
            .await
            .expect("build term cursors");
        let cursor = cursors.first_mut().expect("`common` present in dictionary");
        assert!(
            cursor.blocks.len() >= 2,
            "term must span multiple blocks so the block-max skip engages \
             (got {} block(s))",
            cursor.blocks.len()
        );
        let col_meta = &reader.columns[0];

        let mut checked = 0u32;
        while !cursor.is_exhausted() {
            let doc = cursor.current_doc_id();
            let tf = cursor.current_tf();
            let query_score =
                bm25::score_with_dl_norm_k1(cursor.idf_weight, tf, col_meta.dl_norm_k1().get(doc));
            let block_max = cursor.current_block_max_bm25();
            assert!(
                block_max >= query_score,
                "stored block max {block_max} < query-time score {query_score} for \
                 doc {doc} (tf={tf}): the per-block BM25 bound under-estimates a \
                 document in its own block, so the ranked-OR block-max skip can drop it",
            );
            checked += 1;
            cursor.next();
        }
        assert_eq!(
            checked, TERM_DOCS,
            "every posting for the term must be visited"
        );
    }

    // ── Seeks across every block encoding ─────────────────────────────

    /// Tokens per term in the planted seek corpora: `t0` is the long
    /// multi-encoding list, `t1` the short-form list (`df <= BLOCK_LEN`),
    /// `t2` the inline df=1 term.
    const SEEK_TERMS: [&str; 3] = ["t0", "t1", "t2"];
    /// Widest gap the planted "outlier" lanes take, so a block holding one
    /// packs the other lanes narrow and lists the outlier as an exception.
    const OUTLIER_GAP: u32 = 1 << 18;
    /// Term frequency of the planted tf outlier lane.
    const OUTLIER_TF: u32 = 700;
    /// Proptest cases for the seek property; each builds a reader.
    const SEEK_CASES: u32 = 24;

    /// One term's planted postings: ascending `(doc, tf)`.
    type Planted = Vec<(u32, u32)>;

    /// Build a positionless reader over `terms[i]` holding `planted[i]`,
    /// with `n_docs` rows (rows no term mentions carry a filler token so
    /// every row is a document). Doc ids are the row indices.
    fn planted_reader(planted: &[Planted], n_docs: u32) -> FtsReader {
        let mut b = FtsBuilder::new();
        b.register_column("body".into(), false).expect("register");
        let mut at = vec![0usize; planted.len()];
        let mut text = String::new();
        for doc in 0..n_docs {
            text.clear();
            for (t, list) in planted.iter().enumerate() {
                if let Some(&(d, tf)) = list.get(at[t])
                    && d == doc
                {
                    for _ in 0..tf {
                        text.push_str(SEEK_TERMS[t]);
                        text.push(' ');
                    }
                    at[t] += 1;
                }
            }
            if text.is_empty() {
                text.push_str("filler");
            }
            b.add_doc(0, doc, text.trim_end()).expect("add doc");
        }
        for (t, list) in planted.iter().enumerate() {
            assert_eq!(at[t], list.len(), "term {t}: every planted doc emitted");
        }
        let json = r#"[{"name":"body","tokenizer":"standard","k1":1.2,"b":0.75}]"#;
        FtsReader::open(Bytes::from(b.finish().expect("finish")), json).expect("open")
    }

    /// The encodings a cursor's blocks take, in block order.
    fn block_encodings(c: &TermCursor) -> Vec<u8> {
        c.blocks
            .iter()
            .map(|b| block_encoding(&c.bytes[b.block_byte_offset..b.block_byte_end]))
            .collect()
    }

    /// Seek targets that hit every block boundary of `c`: each block's
    /// first doc, last doc and last+1, one interior doc, plus a target
    /// past the list. Ascending, deduplicated.
    fn boundary_targets(c: &TermCursor, walked: &[(u32, u32)], interior_pick: u32) -> Vec<u32> {
        let mut targets: Vec<u32> = Vec::new();
        let mut start = 0usize;
        for b in c.blocks.iter() {
            let end = walked.partition_point(|(d, _)| *d <= b.last_doc_id);
            let block = &walked[start..end];
            if let (Some(first), Some(last)) = (block.first(), block.last()) {
                targets.push(first.0);
                targets.push(last.0);
                targets.push(last.0.saturating_add(1));
                let pick = block[(interior_pick as usize) % block.len()].0;
                targets.push(pick);
            }
            start = end;
        }
        targets.push(walked.last().map_or(0, |(d, _)| d.saturating_add(1)));
        targets.push(u32::MAX);
        targets.sort_unstable();
        targets.dedup();
        targets
    }

    /// Every posting of `c` in order, from a fresh clone.
    fn walk_all(c: &TermCursor) -> Vec<(u32, u32)> {
        let mut r = c.clone();
        let mut out = Vec::new();
        while !r.is_exhausted() {
            out.push((r.current_doc_id(), r.current_tf()));
            r.next();
        }
        out
    }

    /// The seek contract, checked against the decoded walk: after
    /// `skip_to(t)` the cursor sits on the first posting with doc ≥ `t`
    /// (or is exhausted when none), reports that posting's tf, and a few
    /// `next()` steps continue the walk from there. `contains` and
    /// `bitset_probe_tf` on separate clones agree with the same walk.
    fn assert_seeks_match_walk(c: &TermCursor, walked: &[(u32, u32)], targets: &[u32]) {
        let expect_at = |t: u32| -> Option<usize> { walked.iter().position(|(d, _)| *d >= t) };
        let mut seeker = c.clone();
        let mut prober = c.clone();
        let mut tf_prober = c.clone();
        for &t in targets {
            seeker.skip_to(t);
            match expect_at(t) {
                None => assert!(seeker.is_exhausted(), "target {t}: past the list"),
                Some(i) => {
                    let (d, tf) = walked[i];
                    assert_eq!(seeker.current_doc_id(), d, "target {t}: landed doc");
                    assert_eq!(seeker.current_tf(), tf, "target {t}: tf at landed doc");
                    // A short walk from the landed doc stays in step.
                    let mut stepper = seeker.clone();
                    for &(wd, wtf) in walked[i..].iter().take(5) {
                        assert_eq!(stepper.current_doc_id(), wd, "target {t}: walk doc");
                        assert_eq!(stepper.current_tf(), wtf, "target {t}: walk tf");
                        stepper.next();
                    }
                    if i + 5 >= walked.len() {
                        assert!(
                            stepper.is_exhausted(),
                            "target {t}: walk ends with the list"
                        );
                    }
                }
            }
            if t == u32::MAX {
                continue;
            }
            let present = walked.iter().find(|(d, _)| *d == t).map(|(_, tf)| *tf);
            assert_eq!(
                prober.contains(t),
                present.is_some(),
                "target {t}: contains"
            );
            assert_eq!(
                tf_prober.bitset_probe_tf(t),
                present,
                "target {t}: probe tf"
            );
        }
    }

    /// A long list whose blocks take every encoding: a dense stretch
    /// (bitset), a stretch with one outlier gap and one outlier tf per
    /// block (patched), a uniform-gap stretch (packed), and a partial last
    /// block. Guards the corpus premise (all three encodings present, last
    /// block partial) and then checks every boundary seek. Catches a seek
    /// that lands one doc off at a block edge, a stale tf after a
    /// cross-encoding jump, or a partial block read past its count.
    #[tokio::test]
    async fn seeks_land_on_the_first_doc_at_every_block_edge_of_every_encoding() {
        let mut list: Planted = Vec::new();
        // Dense: two blocks' worth of docs from 10 with every seventh
        // missing, so the blocks are bitsets rather than runs.
        for d in 10..(10 + 2 * BLOCK_LEN as u32 + 40) {
            if d % 7 != 3 {
                list.push((d, 1 + d % 3));
            }
        }
        // Patched: 4 blocks of docs two apart, each with one gap and one
        // tf outlier.
        let mut d = 10 + 2 * BLOCK_LEN as u32 + 42;
        for blk in 0..4u32 {
            for lane in 0..BLOCK_LEN as u32 {
                let tf = if lane == 40 + blk {
                    OUTLIER_TF
                } else {
                    1 + lane % 4
                };
                list.push((d, tf));
                d += if lane == 90 { OUTLIER_GAP } else { 2 };
            }
        }
        // Packed: 3 blocks at a uniform gap of 37.
        for _ in 0..(3 * BLOCK_LEN) {
            list.push((d, 2));
            d += 37;
        }
        // Partial last block: 50 docs.
        for _ in 0..50 {
            list.push((d, 3));
            d += 5;
        }
        let n_docs = d + 1;
        let view = planted_reader(&[list.clone()], n_docs);
        let cursors = view
            .build_term_cursors(
                0,
                &SEEK_TERMS[..1],
                QueryIdf::ThisFile,
                CursorUse::Score,
                None,
                None,
            )
            .await
            .expect("cursors");
        let c = &cursors[0];
        let encodings = block_encodings(c);
        assert!(
            encodings.contains(&ENCODING_BITSET),
            "premise: a bitset block"
        );
        assert!(
            encodings.contains(&ENCODING_PATCHED),
            "premise: a patched block"
        );
        assert!(
            encodings.contains(&ENCODING_PACKED),
            "premise: a packed block"
        );
        let walked = walk_all(c);
        assert_eq!(walked, list, "the decoded walk is the planted list");
        assert_ne!(
            list.len() % BLOCK_LEN,
            0,
            "premise: the last block is partial"
        );
        for pick in [0u32, 1, 63, 64, 127] {
            let targets = boundary_targets(c, &walked, pick);
            assert_seeks_match_walk(c, &walked, &targets);
        }
    }

    /// Random posting lists over the same three encodings plus the short
    /// and inline forms, with random boundary and interior seeks, all
    /// against the decoded walk. The long term's segments are drawn per
    /// case (dense runs, outlier stretches, uniform gaps, a partial tail),
    /// the short term has at most `BLOCK_LEN` docs, the inline term one.
    #[test]
    fn prop_seeks_match_the_decoded_walk_on_random_lists() {
        use proptest::{
            prelude::*,
            test_runner::{Config, TestRunner},
        };

        /// One planted segment of the long list.
        #[derive(Clone, Debug)]
        enum Segment {
            /// `n` consecutive docs.
            Dense(u16),
            /// `n` docs two apart with an outlier gap and tf at `lane`.
            Outlier(u16, u8),
            /// `n` docs `gap` apart.
            Uniform(u16, u8),
        }
        let segment = prop_oneof![
            (1u16..=300).prop_map(Segment::Dense),
            ((64u16..=256), any::<u8>()).prop_map(|(n, l)| Segment::Outlier(n, l)),
            ((1u16..=300), (1u8..=60)).prop_map(|(n, g)| Segment::Uniform(n, g)),
        ];
        let strategy = (
            prop::collection::vec(segment, 1..=5),
            prop::collection::vec(any::<u16>(), 0..=BLOCK_LEN),
            any::<u16>(),
            prop::collection::vec(any::<u32>(), 1..=12),
            any::<u64>(),
        );
        let mut runner = TestRunner::new(Config {
            cases: SEEK_CASES,
            ..Config::default()
        });
        runner
            .run(
                &strategy,
                |(segments, short_seed, inline_seed, picks, tf_seed)| {
                    let mut long: Planted = Vec::new();
                    let mut d = 3u32;
                    let mut rng = tf_seed | 1;
                    let next_tf = |rng: &mut u64| -> u32 {
                        *rng ^= *rng << 13;
                        *rng ^= *rng >> 7;
                        *rng ^= *rng << 17;
                        1 + (*rng % 5) as u32
                    };
                    for s in &segments {
                        match *s {
                            Segment::Dense(n) => {
                                for _ in 0..n {
                                    long.push((d, next_tf(&mut rng)));
                                    d += 1;
                                }
                            }
                            Segment::Outlier(n, lane) => {
                                for i in 0..n {
                                    let tf = if i % 128 == u16::from(lane) % 128 {
                                        OUTLIER_TF
                                    } else {
                                        next_tf(&mut rng)
                                    };
                                    long.push((d, tf));
                                    d += if i % 128 == 100 { OUTLIER_GAP } else { 2 };
                                }
                            }
                            Segment::Uniform(n, gap) => {
                                for _ in 0..n {
                                    long.push((d, next_tf(&mut rng)));
                                    d += u32::from(gap);
                                }
                            }
                        }
                        d += 1;
                    }
                    let n_docs = d + 2;
                    // Short term: distinct docs below `n_docs`, at most one block.
                    let mut short: Vec<u32> =
                        short_seed.iter().map(|&s| u32::from(s) % n_docs).collect();
                    short.sort_unstable();
                    short.dedup();
                    let short: Planted =
                        short.into_iter().map(|d| (d, next_tf(&mut rng))).collect();
                    let inline: Planted = vec![(u32::from(inline_seed) % n_docs, 2)];
                    let view =
                        planted_reader(&[long.clone(), short.clone(), inline.clone()], n_docs);
                    let rt = tokio::runtime::Builder::new_current_thread()
                        .build()
                        .expect("runtime");
                    for (t, planted) in [&long, &short, &inline].into_iter().enumerate() {
                        if planted.is_empty() {
                            continue;
                        }
                        let cursors = rt
                            .block_on(view.build_term_cursors(
                                0,
                                &SEEK_TERMS[t..=t],
                                QueryIdf::ThisFile,
                                CursorUse::Score,
                                None,
                                None,
                            ))
                            .expect("cursors");
                        let c = &cursors[0];
                        let walked = walk_all(c);
                        prop_assert_eq!(&walked, planted, "term {}: decoded walk", t);
                        for &pick in &picks {
                            let mut targets = boundary_targets(c, &walked, pick);
                            // A few random interior targets too, kept ascending.
                            targets.push(pick % n_docs);
                            targets.sort_unstable();
                            targets.dedup();
                            assert_seeks_match_walk(c, &walked, &targets);
                        }
                    }
                    Ok(())
                },
            )
            .expect("seek property holds");
    }

    /// The lazy-probe retry: a cursor walking a dense bitset term block by
    /// block by skips expands each block eagerly, and every
    /// `EAGER_RETRY_BLOCKS` block crossings it tries one lazy probe again.
    /// Whatever the mode, the reported postings must match the decoded
    /// walk; and the retry must actually happen, or a cursor that once
    /// went eager would expand every stopword block for the rest of a
    /// sparse query.
    #[tokio::test]
    async fn eager_mode_retries_a_lazy_probe_every_few_blocks() {
        let view = two_column_reader();
        let cursors = view
            .build_term_cursors(
                1,
                &["common"],
                QueryIdf::ThisFile,
                CursorUse::Score,
                None,
                None,
            )
            .await
            .expect("cursors");
        let walked = walk_all(&cursors[0]);
        let expect_at = |t: u32| walked.iter().find(|(d, _)| *d >= t).copied();
        let mut c = cursors[0].clone();
        assert!(
            is_dense_encoding(c.block_header(0).encoding),
            "premise: a dense term"
        );
        // The first block is decoded at construction, so the streak is
        // built in later blocks: a third skip into the same bitset block
        // expands it, and two such expansions in a row make the cursor
        // eager.
        let b = BLOCK_LEN as u32;
        for t in [b + 2, b + 3, b + 4, 2 * b + 4, 2 * b + 5, 2 * b + 6] {
            c.skip_to(t);
            let (d, tf) = expect_at(t).expect("in range");
            assert_eq!(c.current_doc_id(), d, "target {t}");
            assert_eq!(c.current_tf(), tf, "target {t}");
        }
        assert!(c.dense_streak >= 2, "premise: the streak is eager");
        assert_eq!(c.lazy_bit, u32::MAX, "an eager cursor holds no lazy doc");
        // Now exactly one skip per block (every doc carries the term, so
        // a block is `BLOCK_LEN` docs): the retry fires within the budget.
        let mut crossings_until_retry = 0u32;
        let mut t = c.current_doc_id() + BLOCK_LEN as u32;
        loop {
            c.skip_to(t);
            crossings_until_retry += 1;
            let (d, tf) = expect_at(t).expect("in range");
            assert_eq!(c.current_doc_id(), d, "target {t}");
            assert_eq!(c.current_tf(), tf, "target {t}");
            if c.lazy_bit != u32::MAX {
                break;
            }
            assert!(
                crossings_until_retry <= u32::from(EAGER_RETRY_BLOCKS) + 1,
                "no lazy retry within {EAGER_RETRY_BLOCKS} block crossings"
            );
            t += BLOCK_LEN as u32;
        }
        // And the walk continues correctly out of the lazily held block.
        let start = walked
            .iter()
            .position(|(d, _)| *d == c.current_doc_id())
            .expect("landed doc is a posting");
        for &(wd, wtf) in walked[start..].iter().take(300) {
            assert_eq!(c.current_doc_id(), wd);
            assert_eq!(c.current_tf(), wtf);
            c.next();
        }
    }
}
