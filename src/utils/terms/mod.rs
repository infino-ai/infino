// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! Term dictionary of the FTS blob: `(column, term)` keys to the term's
//! posting metadata.
//!
//! Every key is `<column_name>\x1F<term>` (ASCII Unit Separator, below
//! every printable byte), so the terms of one column are exactly the keys
//! with the `<column>\x1F` prefix, in sorted order.
//!
//! # Term blocks
//!
//! Keys are sorted and cut into blocks of [`TERM_BLOCK_SIZE`]. Inside a
//! block every entry is **front-coded** against the entry before it: a
//! varint shared-prefix length, a varint suffix length, the suffix bytes,
//! then a form byte and the form's fields — an inline df=1 term carries
//! its doc id and tf as varints; a short- or long-form term carries its
//! metadata offset as a varint delta from the previous such offset and
//! its postings length as a varint. After the blocks comes an **index**:
//! every block's first full key, concatenated, then a fixed-width table
//! with each block's byte offset and where its first key begins. A
//! trailing footer holds the term and block counts, the block size and
//! the offset of the key area. Fixed-width entries mean the index is
//! binary-searched in place — opening a dictionary reads only the
//! footer, however many terms it holds — for the last first-key `<=`
//! the probe, and that one block is decoded sequentially; a prefix scan
//! starts the same way and walks blocks until the prefix stops matching.
//! This is a third smaller than an FST over the same keys: an FST spends
//! bytes on transitions and on the value at every leaf, front-coding
//! spends them only on each key's unshared tail.

use std::{cmp::Ordering, collections::BTreeMap, io::Write, mem::take, ops::Range};

use crate::utils::{
    bytes::{u32_le_at, u64_le_at},
    varint::{push_u64_varint, push_varint, read_u64_varint, read_varint},
};

pub(crate) mod value;
pub(crate) use value::{DictEntry, INLINE_TF_MAX};

/// Reserved separator byte inside dictionary keys (`<column>\x1F<term>`).
/// User column names must not contain this byte. ASCII Unit Separator
/// (U+001F) is below every printable ASCII char, so prefix iteration over a
/// column's terms works via a plain range scan.
pub const KEY_SEPARATOR: u8 = 0x1F;

/// Build a canonical dictionary key from `(column_name, term)`.
///
/// Encoding: `<column_name_utf8> | 0x1F | <term_utf8>`. The separator
/// byte ([`KEY_SEPARATOR`], ASCII Unit Separator) is below every printable
/// ASCII byte, so prefix iteration `column_name\x1F` cleanly captures
/// every term in that column.
///
/// Callers must ensure `column_name` does not itself contain the
/// separator byte — see [`validate_column_name`]. That is the invariant
/// the encoding rests on. `term` may be any bytes a tokenizer produced,
/// the separator included: `standard` never emits a control byte inside
/// a token, but a `keyword` term is the raw value and can hold `0x1F`.
/// A key still decodes unambiguously because every reader splits it at
/// the *first* separator, which is always the one after the column name.
pub fn make_key(column_name: &str, term: &str) -> Vec<u8> {
    let mut k = Vec::with_capacity(column_name.len() + 1 + term.len());
    k.extend_from_slice(column_name.as_bytes());
    k.push(KEY_SEPARATOR);
    k.extend_from_slice(term.as_bytes());
    k
}

/// Returns `true` if `column_name` is safe to use as the column part of
/// a dictionary key: it must not contain the separator byte (otherwise
/// prefix iteration could return cross-column matches).
///
/// All other bytes are allowed; format-level naming rules (no `inf.`
/// prefix, etc.) are enforced elsewhere.
#[inline]
pub fn validate_column_name(column_name: &str) -> bool {
    !column_name.as_bytes().contains(&KEY_SEPARATOR)
}

// ---------------------------------------------------------------------------
// Term-block dictionary: front-coded blocks behind a first-key index.
// ---------------------------------------------------------------------------

/// Terms per block. Small enough that a lookup's scan after the index
/// probe touches a few hundred bytes; large enough that the index (one
/// full key per block) is a rounding error.
pub(crate) const TERM_BLOCK_SIZE: usize = 32;
/// Trailing footer of a term-block region: `n_terms`, `n_blocks`,
/// `block_size` (`u32` each) and the offset of the key area (`u64`),
/// which is also where the blocks end.
pub(crate) const TERM_BLOCKS_FOOTER_BYTES: usize = 3 * 4 + 8;
/// One index-table entry: the block's byte offset (`u64`) and the start
/// of its first key within the key area (`u32`).
const INDEX_ENTRY_BYTES: usize = 8 + 4;
/// Term forms in a block entry.
const FORM_INLINE: u8 = 0;
const FORM_SHORT: u8 = 1;
const FORM_LONG: u8 = 2;

/// Streams sorted `(key, entry)` pairs into the term-block layout:
/// blocks as they fill, then the index, then the footer — so the
/// spilled build writes it to scratch without holding the dictionary,
/// and the in-RAM build writes it to a `Vec`.
pub(crate) struct TermBlockWriter<W: Write> {
    out: W,
    written: u64,
    /// The current block's encoded terms.
    block: Vec<u8>,
    /// First key of the current block (also the index entry).
    block_first_key: Vec<u8>,
    /// Previous key within the block, for front-coding.
    prev_key: Vec<u8>,
    /// Offset of the previous postings-form term in the block.
    prev_offset: u64,
    in_block: usize,
    /// `(first key, byte offset)` of every finished block.
    index: Vec<(Vec<u8>, u64)>,
    /// Total length of the keys in `index`, kept so [`Self::encoded_len`]
    /// is constant-time.
    index_key_bytes: usize,
    n_terms: u64,
}

impl<W: Write> TermBlockWriter<W> {
    pub(crate) fn new(out: W) -> Self {
        Self {
            out,
            written: 0,
            block: Vec::new(),
            block_first_key: Vec::new(),
            prev_key: Vec::new(),
            prev_offset: 0,
            in_block: 0,
            index: Vec::new(),
            index_key_bytes: 0,
            n_terms: 0,
        }
    }

    /// Bytes [`Self::finish`] would write if called now: the blocks so far,
    /// the open one, and the index and footer covering them.
    pub(crate) fn encoded_len(&self) -> usize {
        let (open_blocks, open_key) = match self.in_block {
            0 => (0, 0),
            _ => (1, self.block_first_key.len()),
        };
        self.written as usize
            + self.block.len()
            + self.index_key_bytes
            + open_key
            + (self.index.len() + open_blocks) * INDEX_ENTRY_BYTES
            + TERM_BLOCKS_FOOTER_BYTES
    }

    /// Append one term. Keys must arrive strictly ascending.
    pub(crate) fn insert_sorted(&mut self, key: &[u8], entry: DictEntry) -> std::io::Result<()> {
        debug_assert!(
            self.in_block == 0 || self.prev_key.as_slice() < key,
            "term-block dictionary keys must be strictly ascending"
        );
        if self.in_block == 0 {
            self.block_first_key.clear();
            self.block_first_key.extend_from_slice(key);
            self.prev_offset = 0;
        }
        let lcp = match self.in_block {
            0 => 0,
            _ => self
                .prev_key
                .iter()
                .zip(key)
                .take_while(|(a, b)| a == b)
                .count(),
        };
        push_varint(&mut self.block, lcp as u32);
        push_varint(&mut self.block, (key.len() - lcp) as u32);
        self.block.extend_from_slice(&key[lcp..]);
        match entry {
            DictEntry::Inline { doc_id, tf } => {
                self.block.push(FORM_INLINE);
                push_varint(&mut self.block, doc_id);
                push_varint(&mut self.block, tf);
            }
            DictEntry::Pfor {
                metadata_offset,
                postings_length,
                short,
            } => {
                self.block.push(if short { FORM_SHORT } else { FORM_LONG });
                push_u64_varint(
                    &mut self.block,
                    metadata_offset.wrapping_sub(self.prev_offset),
                );
                push_varint(&mut self.block, postings_length);
                self.prev_offset = metadata_offset;
            }
        }
        self.prev_key.clear();
        self.prev_key.extend_from_slice(key);
        self.in_block += 1;
        self.n_terms += 1;
        if self.in_block == TERM_BLOCK_SIZE {
            self.flush_block()?;
        }
        Ok(())
    }

    fn flush_block(&mut self) -> std::io::Result<()> {
        if self.in_block == 0 {
            return Ok(());
        }
        self.index_key_bytes += self.block_first_key.len();
        self.index
            .push((take(&mut self.block_first_key), self.written));
        self.out.write_all(&self.block)?;
        self.written += self.block.len() as u64;
        self.block.clear();
        self.in_block = 0;
        Ok(())
    }

    /// Write the last block, the index and the footer; return the sink.
    pub(crate) fn finish(mut self) -> std::io::Result<W> {
        self.flush_block()?;
        let keys_offset = self.written;
        let mut tail = Vec::new();
        for (key, _) in &self.index {
            tail.extend_from_slice(key);
        }
        let mut key_start = 0u32;
        for (key, offset) in &self.index {
            tail.extend_from_slice(&offset.to_le_bytes());
            tail.extend_from_slice(&key_start.to_le_bytes());
            key_start += key.len() as u32;
        }
        tail.extend_from_slice(&(self.n_terms as u32).to_le_bytes());
        tail.extend_from_slice(&(self.index.len() as u32).to_le_bytes());
        tail.extend_from_slice(&(TERM_BLOCK_SIZE as u32).to_le_bytes());
        tail.extend_from_slice(&keys_offset.to_le_bytes());
        self.out.write_all(&tail)?;
        Ok(self.out)
    }
}

/// A term-block dictionary over borrowed bytes. Opening reads the
/// footer only; the index table is consulted in place per lookup, and a
/// malformed entry answers as an absent key rather than a panic (the
/// region is CRC-checked at open, so this is defensive).
pub(crate) struct TermBlocks<'a> {
    bytes: &'a [u8],
    index: BlockIndex<'a>,
}

impl<'a> TermBlocks<'a> {
    pub(crate) fn open(bytes: &'a [u8]) -> Result<Self, String> {
        let keys_offset = BlockIndex::start(bytes)?;
        if keys_offset > bytes.len() {
            return Err("term-block dictionary footer is malformed".into());
        }
        let (blocks, tail) = bytes.split_at(keys_offset);
        Self::from_parts(blocks, tail)
    }

    /// A dictionary stored in two parts: its `blocks`, and its index `tail`
    /// (key area, table and footer), which a reader can fetch without them.
    pub(crate) fn from_parts(blocks: &'a [u8], tail: &'a [u8]) -> Result<Self, String> {
        let keys_offset = blocks.len();
        let index = BlockIndex::open(tail, keys_offset)?;
        // The first block starts the region and its first entry is the
        // first indexed key; the table and footer sit at the end, so a
        // region whose bytes shifted still parses them yet misreads the
        // blocks — this one decode catches that.
        let anchored = match index.n_blocks {
            0 => keys_offset == index.keys_end(),
            _ => {
                index.entry(0) == Some((0, 0))
                    && index.block_range(0).is_some_and(|range| {
                        let mut cur = BlockCursor::new(&blocks[range]);
                        cur.next().is_some() && Some(cur.key.as_slice()) == index.first_key(0)
                    })
            }
        };
        if !anchored {
            return Err("term-block index is misaligned".into());
        }
        Ok(Self {
            bytes: blocks,
            index,
        })
    }

    /// Blocks in the dictionary.
    pub(crate) fn n_blocks(&self) -> usize {
        self.index.n_blocks
    }

    /// Block `b`'s first entry: its key, from the index table, and its
    /// value, decoded from the block.
    pub(crate) fn block_first(&self, b: usize) -> Option<(&'a [u8], DictEntry)> {
        let key = self.index.first_key(b)?;
        let entry = BlockCursor::new(&self.bytes[self.index.block_range(b)?]).next()?;
        Some((key, entry))
    }

    /// Exact lookup.
    pub(crate) fn lookup(&self, key: &[u8]) -> Option<DictEntry> {
        let b = self.index.block_for(key)?;
        lookup_in_block(&self.bytes[self.index.block_range(b)?], key)
    }

    /// [`Self::lookup`] of each of `keys`, which ascend: one pass over the blocks they fall in.
    pub(crate) fn lookup_ascending<'k>(
        &self,
        keys: impl IntoIterator<Item = &'k [u8]>,
    ) -> Vec<Option<DictEntry>> {
        let mut open: Option<(usize, AscendingLookup<'a>)> = None;
        keys.into_iter()
            .map(|key| {
                let from = open.as_ref().map_or(0, |(b, _)| *b);
                let b = self.index.block_for_from(from, key)?;
                if open.as_ref().is_none_or(|(at, _)| *at != b) {
                    let block = &self.bytes[self.index.block_range(b)?];
                    open = Some((b, AscendingLookup::new(block)));
                }
                open.as_mut()?.1.lookup(key)
            })
            .collect()
    }

    /// Every `(key, entry)` whose key starts with `prefix`, in order.
    pub(crate) fn iter_prefix(&self, prefix: &[u8]) -> Vec<(Vec<u8>, DictEntry)> {
        let mut out = Vec::new();
        self.for_each_prefix(prefix, |key, value| {
            out.push((key.to_vec(), value));
            true
        });
        out
    }

    /// Visit every `(key, entry)` whose key starts with `prefix`, in
    /// order, until `visit` returns `false`.
    pub(crate) fn for_each_prefix(
        &self,
        prefix: &[u8],
        visit: impl FnMut(&[u8], DictEntry) -> bool,
    ) {
        self.for_each_from(prefix, prefix, visit);
    }

    /// Visit every `(key, entry)` whose key starts with `prefix` and is
    /// `>= from`, in order, until `visit` returns `false`, so a walk can
    /// resume where an earlier one stopped. `from` must be `>= prefix`.
    pub(crate) fn for_each_from(
        &self,
        prefix: &[u8],
        from: &[u8],
        mut visit: impl FnMut(&[u8], DictEntry) -> bool,
    ) {
        let mut b = self.index.block_for(from).unwrap_or(0);
        while b < self.index.n_blocks {
            let Some(range) = self.index.block_range(b) else {
                return;
            };
            let mut cur = BlockCursor::new(&self.bytes[range]);
            while let Some(entry) = cur.next() {
                let key = cur.key.as_slice();
                if key < from {
                    continue;
                }
                if !key.starts_with(prefix) || !visit(key, entry) {
                    return;
                }
            }
            b += 1;
        }
    }
}

/// A term-block dictionary's index on its own: each block's first key and
/// byte range, read from the key area, table and footer, so a lookup can
/// fetch only the one block it needs.
#[derive(Debug, Clone, Copy)]
pub(crate) struct BlockIndex<'a> {
    /// The dictionary's bytes from its key area to its end.
    tail: &'a [u8],
    n_blocks: usize,
    /// Where the blocks end and the key area starts, in the dictionary.
    blocks_end: usize,
    /// Where the index table starts in `tail`.
    table_at: usize,
}

impl<'a> BlockIndex<'a> {
    /// Where the index starts in `dict`, read from its footer.
    pub(crate) fn start(dict: &[u8]) -> Result<usize, String> {
        let footer = "term-block dictionary footer is malformed";
        let f = dict
            .len()
            .checked_sub(TERM_BLOCKS_FOOTER_BYTES)
            .ok_or("term-block dictionary shorter than its footer")?;
        Ok(u64_le_at(dict, f + 12).ok_or(footer)? as usize)
    }

    /// The index of a dictionary from `tail`, its bytes from `blocks_end`
    /// (where [`Self::start`] says the index starts) to its end.
    pub(crate) fn open(tail: &'a [u8], blocks_end: usize) -> Result<Self, String> {
        let footer = "term-block dictionary footer is malformed";
        let f = tail
            .len()
            .checked_sub(TERM_BLOCKS_FOOTER_BYTES)
            .ok_or("term-block dictionary shorter than its footer")?;
        let n_terms = u32_le_at(tail, f).ok_or(footer)? as usize;
        let n_blocks = u32_le_at(tail, f + 4).ok_or(footer)? as usize;
        let block_size = u32_le_at(tail, f + 8).ok_or(footer)? as usize;
        let keys_offset = u64_le_at(tail, f + 12).ok_or(footer)? as usize;
        let table_bytes = n_blocks.checked_mul(INDEX_ENTRY_BYTES).ok_or(footer)?;
        let table_at = f
            .checked_sub(table_bytes)
            .ok_or("term-block index does not fit before the footer")?;
        if block_size != TERM_BLOCK_SIZE || keys_offset != blocks_end || n_terms < n_blocks {
            return Err(footer.into());
        }
        Ok(Self {
            tail,
            n_blocks,
            blocks_end,
            table_at,
        })
    }

    /// Blocks in the dictionary.
    pub(crate) fn n_blocks(&self) -> usize {
        self.n_blocks
    }

    /// Where the index table starts in the dictionary.
    fn keys_end(&self) -> usize {
        self.blocks_end + self.table_at
    }

    /// Block `b`'s byte offset in the dictionary and the start of its first
    /// key within the key area, straight from the table; `None` past the last
    /// block.
    fn entry(&self, b: usize) -> Option<(usize, usize)> {
        if b >= self.n_blocks {
            return None;
        }
        let at = self.table_at + b * INDEX_ENTRY_BYTES;
        let block_start = u64_le_at(self.tail, at)? as usize;
        let key_start = u32_le_at(self.tail, at + 8)? as usize;
        Some((block_start, key_start))
    }

    /// Block `b`'s first key.
    pub(crate) fn first_key(&self, b: usize) -> Option<&'a [u8]> {
        let (_, start) = self.entry(b)?;
        let end = match self.entry(b + 1) {
            Some((_, next)) => next,
            None => self.table_at,
        };
        self.tail.get(start..end)
    }

    /// Index of the last block whose first key is `<= key`, if any. A
    /// malformed entry sorts as greater, so it is never chosen.
    pub(crate) fn block_for(&self, key: &[u8]) -> Option<usize> {
        self.block_within(0..self.n_blocks, key)
    }

    /// [`Self::block_for`] of a key no block before `from` holds. Costs the distance from `from`,
    /// not the number of blocks.
    fn block_for_from(&self, from: usize, key: &[u8]) -> Option<usize> {
        let (mut lo, mut step) = (from, 1);
        while self.starts_by(lo + step - 1, key) {
            lo += step;
            step *= 2;
        }
        self.block_within(lo..self.n_blocks.min(lo + step - 1), key)
    }

    /// [`Self::block_for`] where blocks before `within` start by `key` and those after it do not.
    fn block_within(&self, within: Range<usize>, key: &[u8]) -> Option<usize> {
        let (mut lo, mut hi) = (within.start, within.end);
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            match self.starts_by(mid, key) {
                true => lo = mid + 1,
                false => hi = mid,
            }
        }
        lo.checked_sub(1)
    }

    /// Whether block `b` is there and its first key is `<= key`.
    fn starts_by(&self, b: usize, key: &[u8]) -> bool {
        self.first_key(b).is_some_and(|first| first <= key)
    }

    /// The first block and the byte range in the dictionary of the blocks that may hold a key
    /// starting with `prefix`; `None` when no block can. A key holding the prefix sorts below the
    /// prefix followed by `0xFF`, a byte no UTF-8 key holds, so the last such block is the last
    /// one starting at or below that.
    pub(crate) fn prefix_span(&self, prefix: &[u8]) -> Option<(usize, Range<usize>)> {
        let mut upper = prefix.to_vec();
        upper.push(u8::MAX);
        let last = self.block_for(&upper)?;
        let first = self.block_for(prefix).unwrap_or(0);
        Some((
            first,
            self.block_range(first)?.start..self.block_range(last)?.end,
        ))
    }

    /// Visit every `(key, entry)` starting with `prefix` in `span`, the bytes of the blocks from
    /// `first` on that [`Self::prefix_span`] named, in order, until `visit` returns `false`.
    pub(crate) fn for_each_prefix_in_span(
        &self,
        span: &[u8],
        first: usize,
        prefix: &[u8],
        mut visit: impl FnMut(&[u8], DictEntry) -> bool,
    ) {
        let Some(base) = self.block_range(first).map(|range| range.start) else {
            return;
        };
        let mut b = first;
        while let Some(range) = self.block_range(b) {
            let Some(bytes) = span.get(range.start - base..range.end - base) else {
                return;
            };
            let mut cur = BlockCursor::new(bytes);
            while let Some(entry) = cur.next() {
                let key = cur.key.as_slice();
                if key < prefix {
                    continue;
                }
                if !key.starts_with(prefix) || !visit(key, entry) {
                    return;
                }
            }
            b += 1;
        }
    }

    /// Block `b`'s byte range in the dictionary.
    pub(crate) fn block_range(&self, b: usize) -> Option<Range<usize>> {
        let (start, _) = self.entry(b)?;
        let end = match self.entry(b + 1) {
            Some((next, _)) => next,
            None => self.blocks_end,
        };
        (start <= end && end <= self.blocks_end).then_some(start..end)
    }
}

/// Visit every `(key, entry)` of one block, read from that block's bytes
/// alone, in order.
pub(crate) fn for_each_in_block(block: &[u8], mut visit: impl FnMut(&[u8], DictEntry)) {
    let mut cur = BlockCursor::new(block);
    while let Some(entry) = cur.next() {
        visit(cur.key.as_slice(), entry);
    }
}

/// The entry for `key` in one block, read from that block's bytes alone.
pub(crate) fn lookup_in_block(block: &[u8], key: &[u8]) -> Option<DictEntry> {
    AscendingLookup::new(block).lookup(key)
}

/// Lookups of ascending keys in one block, read once from its start.
pub(crate) struct AscendingLookup<'a> {
    cur: BlockCursor<'a>,
    /// The entry `cur` stands at; `None` past the block's end.
    entry: Option<DictEntry>,
    /// The last key asked, as a smaller one would read as absent.
    #[cfg(debug_assertions)]
    asked: Vec<u8>,
}

impl<'a> AscendingLookup<'a> {
    pub(crate) fn new(block: &'a [u8]) -> Self {
        let mut cur = BlockCursor::new(block);
        let entry = cur.next();
        Self {
            cur,
            entry,
            #[cfg(debug_assertions)]
            asked: Vec::new(),
        }
    }

    /// The entry for `key`, which is at or past every key asked before.
    pub(crate) fn lookup(&mut self, key: &[u8]) -> Option<DictEntry> {
        #[cfg(debug_assertions)]
        {
            debug_assert!(self.asked.as_slice() <= key, "keys asked out of order");
            self.asked = key.to_vec();
        }
        while let Some(entry) = self.entry {
            match self.cur.key.as_slice().cmp(key) {
                Ordering::Less => self.entry = self.cur.next(),
                Ordering::Equal => return Some(entry),
                Ordering::Greater => return None,
            }
        }
        None
    }
}

/// Sequential decoder over one block's front-coded entries.
struct BlockCursor<'a> {
    bytes: &'a [u8],
    at: usize,
    key: Vec<u8>,
    prev_offset: u64,
}

impl<'a> BlockCursor<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self {
            bytes,
            at: 0,
            key: Vec::new(),
            prev_offset: 0,
        }
    }

    /// Decode the next entry into `self.key` and return its value;
    /// `None` at the block's end. A malformed block ends the walk early
    /// (the region is CRC-checked at open, so this is defensive).
    fn next(&mut self) -> Option<DictEntry> {
        if self.at >= self.bytes.len() {
            return None;
        }
        let lcp = read_varint(self.bytes, &mut self.at)? as usize;
        let suffix_len = read_varint(self.bytes, &mut self.at)? as usize;
        let suffix = self.bytes.get(self.at..self.at + suffix_len)?;
        self.at += suffix_len;
        if lcp > self.key.len() {
            return None;
        }
        self.key.truncate(lcp);
        self.key.extend_from_slice(suffix);
        let form = *self.bytes.get(self.at)?;
        self.at += 1;
        match form {
            FORM_INLINE => {
                let doc_id = read_varint(self.bytes, &mut self.at)?;
                let tf = read_varint(self.bytes, &mut self.at)?;
                Some(DictEntry::Inline { doc_id, tf })
            }
            FORM_SHORT | FORM_LONG => {
                let delta = read_u64_varint(self.bytes, &mut self.at)?;
                let length = read_varint(self.bytes, &mut self.at)?;
                let offset = self.prev_offset.wrapping_add(delta);
                self.prev_offset = offset;
                Some(DictEntry::Pfor {
                    metadata_offset: offset,
                    postings_length: length,
                    short: form == FORM_SHORT,
                })
            }
            _ => None,
        }
    }
}

/// Builds the term dictionary of an FTS blob: staged in a `BTreeMap`
/// (any insertion order) and finished to bytes.
#[derive(Default)]
pub(crate) struct TermDictBuilder {
    sorted: BTreeMap<Vec<u8>, DictEntry>,
}

impl TermDictBuilder {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    pub(crate) fn insert(&mut self, key: &[u8], entry: DictEntry) {
        self.sorted.insert(key.to_vec(), entry);
    }

    pub(crate) fn finish(self) -> Vec<u8> {
        let mut w = TermBlockWriter::new(Vec::new());
        for (k, v) in self.sorted {
            w.insert_sorted(&k, v).expect("Vec sink cannot fail");
        }
        w.finish().expect("Vec sink cannot fail")
    }
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::*;

    fn entries(n: u32) -> Vec<(Vec<u8>, DictEntry)> {
        // Sorted keys with realistic shapes: shared prefixes, a block
        // boundary in the middle of a run, inline and both postings forms.
        let mut v: Vec<(Vec<u8>, DictEntry)> = (0..n)
            .map(|i| {
                let key = make_key("body", &format!("term{i:05}x{}", i % 7));
                let value = match i % 3 {
                    0 => DictEntry::Inline {
                        doc_id: i * 7,
                        tf: 1 + i % 4,
                    },
                    1 => DictEntry::Pfor {
                        metadata_offset: u64::from(i) * 13,
                        postings_length: 9 + i % 5,
                        short: true,
                    },
                    _ => DictEntry::Pfor {
                        metadata_offset: u64::from(i) * 13 + 4,
                        postings_length: 1000 + i,
                        short: false,
                    },
                };
                (key, value)
            })
            .collect();
        v.sort_by(|a, b| a.0.cmp(&b.0));
        v
    }

    #[test]
    fn term_blocks_look_up_every_key_and_refuse_absent_ones() {
        for n in [1u32, 5, 31, 32, 33, 64, 65, 1000] {
            let items = entries(n);
            let mut w = TermBlockWriter::new(Vec::new());
            for (k, v) in &items {
                w.insert_sorted(k, *v).expect("vec sink");
            }
            let bytes = w.finish().expect("vec sink");
            let d = TermBlocks::open(&bytes).expect("opens");
            for (k, v) in &items {
                assert_eq!(
                    d.lookup(k),
                    Some(*v),
                    "n={n} key {:?}",
                    String::from_utf8_lossy(k)
                );
            }
            assert_eq!(d.lookup(b"body\x1Fa"), None, "before the first key");
            assert_eq!(d.lookup(b"body\x1Fzzz"), None, "after the last key");
            assert_eq!(
                d.lookup(&make_key("body", "term00000x0!")),
                None,
                "between keys"
            );
            assert_eq!(
                d.lookup(&make_key("other", "term00000x0")),
                None,
                "other column"
            );
            // Prefix walks: whole column, a prefix spanning blocks, none.
            let all: Vec<_> = TermBlocks::open(&bytes)
                .expect("opens")
                .iter_prefix(&make_key("body", ""));
            assert_eq!(all, items);
            let some: Vec<_> = TermBlocks::open(&bytes)
                .expect("opens")
                .iter_prefix(&make_key("body", "term0003"));
            let want: Vec<_> = items
                .iter()
                .filter(|(k, _)| k.starts_with(&make_key("body", "term0003")))
                .cloned()
                .collect();
            assert_eq!(some, want);
            assert!(
                TermBlocks::open(&bytes)
                    .expect("opens")
                    .iter_prefix(&make_key("body", "zzz"))
                    .is_empty()
            );
        }
    }

    #[test]
    fn encoded_len_matches_the_finished_bytes() {
        // Empty, one term, mid-block, one short of a block, exactly on a
        // block boundary, one past it, and several blocks in. Guards the
        // estimate against drifting from the layout `finish` writes.
        for n in [
            0usize,
            1,
            TERM_BLOCK_SIZE / 2,
            TERM_BLOCK_SIZE - 1,
            TERM_BLOCK_SIZE,
            TERM_BLOCK_SIZE + 1,
            2 * TERM_BLOCK_SIZE,
            5 * TERM_BLOCK_SIZE + 7,
        ] {
            let items = entries(n as u32);
            let mut w = TermBlockWriter::new(Vec::new());
            for (k, v) in &items {
                w.insert_sorted(k, *v).expect("vec sink");
            }
            let estimate = w.encoded_len();
            let bytes = w.finish().expect("vec sink");
            assert_eq!(estimate, bytes.len(), "n={n}");
        }
    }

    #[test]
    fn for_each_from_resumes_at_a_key() {
        let items = entries(5_000);
        let mut blocks = TermBlockWriter::new(Vec::new());
        for (k, v) in &items {
            blocks.insert_sorted(k, *v).expect("vec sink");
        }
        let blocks = blocks.finish().expect("vec sink");
        let prefix = make_key("body", "");
        // Column start, keys on and between block edges, and past the end.
        let froms = [
            prefix.clone(),
            items[0].0.clone(),
            items[TERM_BLOCK_SIZE].0.clone(),
            make_key("body", "term02500"),
            items[items.len() - 1].0.clone(),
            make_key("body", "zzz"),
        ];
        let d = TermBlocks::open(&blocks).expect("opens");
        for from in &froms {
            let mut got = Vec::new();
            d.for_each_from(&prefix, from, |k, v| {
                got.push((k.to_vec(), v));
                true
            });
            let want: Vec<_> = items.iter().filter(|(k, _)| k >= from).cloned().collect();
            assert_eq!(got, want, "from {from:?}");
        }
    }

    #[test]
    fn term_blocks_refuse_malformed_regions() {
        let items = entries(100);
        let mut w = TermBlockWriter::new(Vec::new());
        for (k, v) in &items {
            w.insert_sorted(k, *v).expect("vec sink");
        }
        let bytes = w.finish().expect("vec sink");
        assert!(
            TermBlocks::open(&bytes[..bytes.len() - 1]).is_err(),
            "truncated footer"
        );
        assert!(TermBlocks::open(&bytes[1..]).is_err(), "shifted bytes");
        assert!(TermBlocks::open(&[]).is_err(), "empty");
        // A table entry pointing past the blocks answers as absent, not
        // a panic: corrupt the last entry's block offset.
        let mut bad = bytes.clone();
        let f = bad.len() - TERM_BLOCKS_FOOTER_BYTES;
        let last = f - INDEX_ENTRY_BYTES;
        bad[last..last + 8].copy_from_slice(&u64::MAX.to_le_bytes());
        let d = TermBlocks::open(&bad).expect("footer intact");
        let (k, _) = items.last().expect("items");
        assert_eq!(d.lookup(k), None);
        assert!(
            TermBlocks::open(&bad)
                .expect("footer intact")
                .iter_prefix(k)
                .is_empty()
        );
    }

    proptest! {
        /// One pass over ascending keys finds what a lookup of each key alone finds, for keys
        /// present, repeated, between two terms and past either end.
        #[test]
        fn ascending_lookups_match_single_ones(
            stored in prop::collection::btree_set("[ab]{0,8}", 0..200),
            mut asked in prop::collection::vec("[abc]{0,8}", 0..100),
            repeated in prop::collection::vec(any::<prop::sample::Index>(), 0..50),
        ) {
            let stored: Vec<String> = stored.into_iter().collect();
            if !stored.is_empty() {
                asked.extend(repeated.iter().map(|at| at.get(&stored).clone()));
            }
            asked.sort_unstable();
            let mut w = TermBlockWriter::new(Vec::new());
            for (i, term) in stored.iter().enumerate() {
                let value = DictEntry::Inline { doc_id: i as u32, tf: 1 };
                w.insert_sorted(term.as_bytes(), value).expect("vec sink");
            }
            let bytes = w.finish().expect("vec sink");
            let terms = TermBlocks::open(&bytes).expect("opens");
            let alone: Vec<_> = asked.iter().map(|key| terms.lookup(key.as_bytes())).collect();
            for (key, found) in asked.iter().zip(&alone) {
                prop_assert_eq!(found.is_some(), stored.binary_search(key).is_ok());
            }
            prop_assert_eq!(terms.lookup_ascending(asked.iter().map(|key| key.as_bytes())), alone);
        }
    }

    #[test]
    fn a_block_index_finds_each_key_from_the_index_and_one_block() {
        // A dictionary whose index is opened from its tail alone, as a ranged
        // read sees it.
        //  - every key is found in the one block the index names;
        //  - a key between two terms is not found;
        //  - a tail opened at the wrong offset, or cut short, is refused.
        // This test pins a lookup that needs the index and one block, not the
        // whole dictionary.
        for n in [1u32, 32, 33, 1000] {
            let items = entries(n);
            let mut w = TermBlockWriter::new(Vec::new());
            for (k, v) in &items {
                w.insert_sorted(k, *v).expect("vec sink");
            }
            let bytes = w.finish().expect("vec sink");
            let start = BlockIndex::start(&bytes).expect("footer");
            let index = BlockIndex::open(&bytes[start..], start).expect("index");
            let find = |key: &[u8]| {
                let range = index.block_range(index.block_for(key)?)?;
                lookup_in_block(&bytes[range], key)
            };
            for (k, v) in &items {
                assert_eq!(find(k), Some(*v), "n={n}");
            }
            assert_eq!(
                find(&make_key("body", "term00000x0!")),
                None,
                "between keys"
            );
            assert!(
                BlockIndex::open(&bytes[start..], start + 1).is_err(),
                "wrong offset"
            );
            assert!(
                BlockIndex::open(&bytes[start..bytes.len() - 1], start).is_err(),
                "cut short"
            );
        }
    }

    // --- make_key -------------------------------------------------------

    #[test]
    fn make_key_encodes_with_unit_separator() {
        assert_eq!(make_key("title", "rust"), b"title\x1Frust");
    }

    #[test]
    fn make_key_handles_empty_term() {
        // The bare prefix used by iter_prefix to "list all terms in column".
        assert_eq!(make_key("title", ""), b"title\x1F");
    }

    #[test]
    fn make_key_handles_empty_column() {
        // Edge case; not produced in practice but must not panic.
        assert_eq!(make_key("", "rust"), b"\x1Frust");
    }

    #[test]
    fn make_key_handles_both_empty() {
        assert_eq!(make_key("", ""), b"\x1F");
    }

    #[test]
    fn make_key_preserves_term_bytes() {
        // make_key is byte-transparent: multi-byte UTF-8 in a term
        // comes through exactly.
        let key = make_key("body", "café");
        assert_eq!(&key[0..4], b"body");
        assert_eq!(key[4], KEY_SEPARATOR);
        assert_eq!(&key[5..], "café".as_bytes());
    }

    #[test]
    fn make_key_capacity_avoids_realloc() {
        // Sanity: the Vec is sized exactly. Not a behaviour requirement
        // but a perf one — protects the hot-path call against
        // accidental realloc.
        let key = make_key("title", "rust");
        assert_eq!(key.len(), key.capacity());
    }

    // --- validate_column_name -------------------------------------------

    #[test]
    fn validate_column_name_rejects_separator_byte() {
        // A column name containing 0x1F would let prefix iteration leak
        // across columns. Format-level validation rejects this at the
        // builder boundary.
        let bad = "ti\x1Ftle";
        assert!(!validate_column_name(bad));
    }

    #[test]
    fn validate_column_name_accepts_normal_names() {
        for name in [
            "title",
            "body",
            "headline",
            "field_1",
            "field-2",
            "MyField",
            "snake_case",
            "camelCase",
            "PascalCase",
            "with spaces",
            "with.dots",
        ] {
            assert!(validate_column_name(name), "expected {name:?} to be valid");
        }
    }

    #[test]
    fn validate_column_name_accepts_empty_string() {
        // Length restrictions are enforced at the builder level, not here.
        assert!(validate_column_name(""));
    }

    #[test]
    fn validate_column_name_accepts_high_unicode() {
        // No restriction on non-ASCII bytes. Format-level rules can add
        // restrictions if needed; the dict layer is byte-transparent.
        assert!(validate_column_name("café"));
        assert!(validate_column_name("日本語"));
    }
}
