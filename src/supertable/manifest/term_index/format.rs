// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! On-disk layout of the term index: a resident *root* over
//! content-addressed *slices*.
//!
//! **Root** — small enough to stay resident at any table size:
//!
//! ```text
//! magic "INFTIDX1" | version u32 | n_superfiles u32
//! | per superfile: uuid | smallest doc id i128 LE
//! | n_layers u32 | per layer: ordinal range (u8 flag; when 1, start u32 | end u32)
//!     | base u32 | n_slices u32
//!     | per slice: first_key (u32 len + bytes) | last_key (u32 len + bytes)
//!                | content hash (32 B)
//!                | tier object content hash (32 B, all zero when no run of the slice has one)
//!                | slice length u64
//!                | block index end u64 (end of the header, block index and checks;
//!                  zero for an older slice, which is read whole)
//! ```
//!
//! A layer's *ordinal range* is the superfile ordinals its postings may
//! name, so a fold that drops every one of them can drop the layer unread;
//! no range (a root of an earlier version) is never dropped. Its *base* is
//! added to every ordinal its slices and tier objects store, so a layer
//! built before its superfiles' place in the list was known is placed by
//! recording where they landed, not rewritten. Earlier versions read with
//! no range and base 0; the version before them carried no slice length,
//! and the one before that a length in place of the tier object hash. A
//! root before version 7 records no block index ends, so every slice it
//! names is read whole.
//!
//! A slice's *tier object* holds its terms' tier chunks (`tier.rs`) back
//! to back; a run names its chunks by offset into it. Both the slice and
//! its tier object are content-addressed, so garbage collection enumerates
//! them from the root alone.
//!
//! Superfiles are listed once; every posting names its superfile by
//! *ordinal* into that list, so a posting is a few bytes rather than a
//! uuid. Each carries its smallest doc id: a manifest part's list entry
//! records the id range its superfiles span, so a query that has routed
//! to a set of superfiles can pick the parts to load without loading any
//! — the id is the join key between the two. Layers exist so a later
//! commit can append a delta (its own slice list, appending to the
//! superfile list) without rewriting the base.
//!
//! **Slice**, one contiguous key range:
//!
//! ```text
//! magic "INFTSLC1" | version u32
//! | index_len u64 | checks_len u64 | blocks_len u64 | postings_len u64
//! | block index | checks | dictionary blocks | postings region
//! ```
//!
//! The dictionary is front-coded term blocks (`utils::terms`). Its block
//! index (each block's first key and offset, and the footer) sits at the
//! front, so a lookup reads the header and block index in one request, then
//! only the term's block and run. `checks` holds a crc32c of the block
//! index, then one per block, and each run ends in its own crc32c, so each
//! piece a lookup reads is checked on its own. A slice read whole is checked
//! by its content hash.
//!
//! Slices before version 4 hold
//! `dict_len u64 | postings_len u64 | dictionary | postings`, with the block
//! index at the dictionary's end and no checks. They are read whole.
//!
//! The dictionary's value for a term is a byte range into the postings
//! region, which holds that term's *run*:
//!
//! ```text
//! n_postings varint
//! | tier tag u8: absent | chunked [| n_chunks varint
//!                                  | per chunk: offset varint | byte length varint | n_blocks varint]
//!                      | inline [| n_entries varint | per entry: ordinal varint | row varint | tf varint | len u8]
//! | per posting: superfile ordinal varint (<< 1 | has tail) | df varint
//!                   | bound f32 LE [| tail f32 LE] | location tag u8 [| location payload]
//! ```
//!
//! `tier` names the term's tier chunks (`tier.rs`): per superfile, its
//! best documents, read ahead of any superfile open; absent when the
//! build's policy keeps no tier for the term, inline in the run when it
//! is a handful of entries. `bound` is the largest *key* — the
//! length-normalized term frequency, the factor a score multiplies the
//! idf by — of a document of the term in that superfile, and `tail` the
//! largest key of one the tier does *not* hold — zero when it holds them
//! all — so a reader that has consumed the tier knows what the superfile
//! can still contribute. Keys are at the superfile's own average length
//! and the column's parameters, so a superfile's entries, bound and tail
//! order consistently, and a reader scales them to the table's statistics
//! as it rescales any ceiling.
//!
//! `location` mirrors the superfile dictionary's own value for the term —
//! a PFOR or short-form byte range relative to that superfile's postings
//! region, or the inline `(doc id, tf)` of a single-document term — so a
//! reader holding the artifact can go straight to the bytes without
//! opening the superfile's dictionary. `None` when the build's field
//! policy chose not to carry it (a term in so many superfiles that a query
//! opens most of the table regardless).
//!
//! Every decoder here refuses an unknown magic or version *loudly*: the
//! block dictionary returns "absent" for an entry it cannot decode, and an
//! artifact read as "terms absent" would silently route to nothing.

use std::{cmp::Ordering, ops::Range};

use bytes::Bytes;
use uuid::Uuid;

use super::{
    TermIndexError,
    level_head::HeadRef,
    tier::{TierChunkRef, TierEntry, push_chunk_refs, read_chunk_refs},
};
#[cfg(test)]
use crate::utils::terms::TermDictBuilder;
use crate::{
    superfile::format::checksum::crc32c,
    supertable::manifest::{
        part::ContentHash,
        term_range::{prefix_overlaps_range, prefix_upper_bound},
    },
    utils::{
        bytes::{u32_le_at, u64_le_at},
        terms::{AscendingLookup, BlockIndex, DictEntry, TermBlocks, for_each_in_block},
        varint::{
            push_doc_facts, push_u64_varint, push_varint, read_doc_facts, read_u64_varint,
            read_varint,
        },
    },
};

/// Identifies the root file and its major layout family.
pub(crate) const ROOT_MAGIC: &[u8; 8] = b"INFTIDX1";
/// Identifies a slice file and its major layout family.
pub(crate) const SLICE_MAGIC: &[u8; 8] = b"INFTSLC1";
/// Layout version of the root. `2` added each superfile's smallest doc id;
/// `3` keys terms by the column's field id instead of its name; `4` names
/// each slice's tier object beside the slice; `5` records each slice's
/// byte length again beside its tier, which the fold at commit sizes
/// layers by. A root at version `4` decodes with every length zero, until
/// optimize reads each slice's length from storage and writes it in; one
/// at version `3` still decodes — its slices are at version 1 and serve
/// ceilings until a fold rewrites them in the current layout; anything
/// older does not, and the index is built again from the superfiles, not
/// translated. `6` records each layer's ordinal range and base. `7` records
/// where each checked slice's header, block index and checks end
/// ([`SliceRef::index_end`]), so a lookup reads them in one exact request,
/// and knows to read an older slice whole without a request to find out.
pub(crate) const ROOT_FORMAT_VERSION: u32 = 7;
/// The root version before index ends; every slice it names is read whole.
pub(crate) const ROOT_WITHOUT_INDEX_ENDS_VERSION: u32 = 6;
/// The root version with slice lengths but no ordinal range or base per
/// layer: its layers' ordinals are absolute, which is base zero.
pub(crate) const UNRANGED_ROOT_FORMAT_VERSION: u32 = 5;
/// The root version that named tiers but not slice lengths.
pub(crate) const UNSIZED_ROOT_FORMAT_VERSION: u32 = 4;
/// The root version before tiers: slices named with their byte length and
/// no tier object.
pub(crate) const LEGACY_ROOT_FORMAT_VERSION: u32 = 3;
/// Layout version of a slice. `2` adds the per-posting tail and the run's
/// tier reference (a small tier in the run itself, a larger one in the
/// slice's tier object, laid out per superfile in regions of one block
/// per superfile, each block with its own CRC), and stores a posting's
/// bound as a key rather than a score.
/// `3` adds the term's level head after the tier reference (see
/// `level_head.rs`): one head per term and layer, its levels in the
/// slice's head object beside the tier chunks.
/// `4` moves the dictionary's block index to the front and gives each piece
/// a lookup reads its own crc32c ([`SliceHeader`]): a lookup reads the
/// header and block index in one request, then only the term's block and
/// run.
pub(crate) const CHECKED_SLICE_FORMAT_VERSION: u32 = 4;
/// `5` adds, after the checks, where each dictionary block's runs start in
/// the postings region ([`SliceIndex::block_runs`]). Runs are written in key
/// order, so a block's terms' runs lie back to back, and a lookup reads the
/// term's block and that span of runs at once rather than one after the
/// other.
pub(crate) const RUN_STARTS_SLICE_FORMAT_VERSION: u32 = 5;
/// `6` lets a long-form posting carry where the term's positions sit in the
/// superfile ([`LOC_PFOR_POSITIONS`]), so a phrase reads them beside the
/// postings rather than after the postings' header names them.
pub(crate) const POSITIONS_SLICE_FORMAT_VERSION: u32 = 6;
/// The slice version written.
pub(crate) const SLICE_FORMAT_VERSION: u32 = POSITIONS_SLICE_FORMAT_VERSION;
/// The slice version with level heads, no checks, and the block index at
/// the dictionary's end.
pub(crate) const HEADS_SLICE_FORMAT_VERSION: u32 = 3;
/// The slice version with tiers and no level heads.
pub(crate) const TIERED_SLICE_FORMAT_VERSION: u32 = 2;
/// The slice version before tiers: a run is its postings alone, each a
/// superfile, a document frequency, a bound that is a BM25 score at the
/// superfile's own idf, and a location.
pub(crate) const LEGACY_SLICE_FORMAT_VERSION: u32 = 1;
/// Why a run is refused whose count says it holds more postings than it has bytes left.
const RUN_COUNT_PAST_ITS_BYTES: &str = "run count past its bytes";
/// Run tag after the tier reference: the term has no level head.
const HEAD_ABSENT: u8 = 0;
/// Run tag after the tier reference: a level head follows.
const HEAD_PRESENT: u8 = 1;
/// Every slice version a reader accepts, the current one first.
const SLICE_VERSIONS: [u32; 6] = [
    POSITIONS_SLICE_FORMAT_VERSION,
    RUN_STARTS_SLICE_FORMAT_VERSION,
    CHECKED_SLICE_FORMAT_VERSION,
    HEADS_SLICE_FORMAT_VERSION,
    TIERED_SLICE_FORMAT_VERSION,
    LEGACY_SLICE_FORMAT_VERSION,
];
/// Run header tag: the term has no tier.
const TIER_ABSENT: u8 = 0;
/// Run header tag: a tier reference follows.
const TIER_PRESENT: u8 = 1;
/// Run header tag: the tier's entries follow in the run itself. A term of a
/// few postings keeps its whole tier here — a handful of bytes — rather
/// than in a chunk of its own, whose fixed cost would outweigh them.
const TIER_INLINE: u8 = 2;

const MAGIC_LEN: usize = 8;
const U32_LEN: usize = 4;
const U64_LEN: usize = 8;
const UUID_LEN: usize = 16;
const I128_LEN: usize = 16;
/// blake3 digest width; asserted against `ContentHash` in tests.
const HASH_LEN: usize = 32;
const F32_LEN: usize = 4;
/// Root fixed header: magic, version, superfile count.
const ROOT_HEADER_LEN: usize = MAGIC_LEN + U32_LEN + U32_LEN;
/// An older slice's header: magic, version, dictionary and postings lengths.
#[cfg(test)]
const UNCHECKED_SLICE_HEADER_LEN: usize = MAGIC_LEN + U32_LEN + U64_LEN + U64_LEN;
/// A checked slice's header: magic, version, then the lengths of its block
/// index, checks, run starts, dictionary blocks and postings. A slice at
/// [`CHECKED_SLICE_FORMAT_VERSION`] has no run starts, and no length for them.
const SLICE_HEADER_LEN: usize =
    MAGIC_LEN + U32_LEN + U64_LEN + U64_LEN + U64_LEN + U64_LEN + U64_LEN;
/// Width of a crc32c.
const CRC_LEN: usize = 4;

/// Location tags, one byte each in a posting.
const LOC_NONE: u8 = 0;
const LOC_PFOR: u8 = 1;
const LOC_SHORT: u8 = 2;
const LOC_INLINE: u8 = 3;
/// A long-form location followed by the term's positions' offset within the
/// superfile's positions region and their length (from
/// [`POSITIONS_SLICE_FORMAT_VERSION`]).
const LOC_PFOR_POSITIONS: u8 = 4;

/// Where a term's postings sit inside one superfile — the superfile
/// dictionary's own value for the term, carried here so a routed query
/// need not read that dictionary.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Location {
    /// Not carried (field policy), or not applicable.
    None,
    /// Long form: `len` bytes at `offset` within the superfile's postings
    /// region — header, skip table, PFOR blocks.
    Pfor {
        /// Offset within the superfile's FTS postings region.
        offset: u64,
        /// Byte length of the term's postings.
        len: u32,
        /// The term's positions as their offset within the superfile's FTS
        /// positions region and their byte length, on a column with
        /// positions; `None` without, or when not carried.
        positions: Option<(u64, u32)>,
    },
    /// Short form (`df ≤ 128`): `len` bytes at `offset`, decoded whole.
    Short {
        /// Offset within the superfile's FTS postings region.
        offset: u64,
        /// Byte length of the short body.
        len: u32,
    },
    /// Single-document term: the whole posting.
    Inline {
        /// Local doc id within the superfile.
        doc_id: u32,
        /// Term frequency in that document.
        tf: u32,
    },
}

impl Location {
    /// The location a superfile dictionary entry describes.
    pub(crate) fn from_dict_value(value: DictEntry) -> Self {
        match value {
            DictEntry::Inline { doc_id, tf } => Self::Inline { doc_id, tf },
            DictEntry::Pfor {
                metadata_offset,
                postings_length: len,
                short: true,
            } => Self::Short {
                offset: metadata_offset,
                len,
            },
            DictEntry::Pfor {
                metadata_offset,
                postings_length: len,
                short: false,
            } => Self::Pfor {
                offset: metadata_offset,
                len,
                positions: None,
            },
        }
    }

    /// This location with the term's `positions` (offset within the positions region, length)
    /// when it is long-form; any other location as it is.
    pub(crate) fn with_positions(self, positions: Option<(u64, u32)>) -> Self {
        match self {
            Self::Pfor { offset, len, .. } => Self::Pfor {
                offset,
                len,
                positions,
            },
            other => other,
        }
    }

    /// Where the term's positions sit (offset within the positions region, length), when the
    /// location carries them.
    pub(crate) fn positions(self) -> Option<(u64, u32)> {
        match self {
            Self::Pfor { positions, .. } => positions,
            _ => None,
        }
    }
}

impl Location {
    /// The superfile dictionary value this location stands for, or `None`
    /// when no location was carried.
    pub(crate) fn to_dict_value(self) -> Option<DictEntry> {
        match self {
            Self::None => None,
            Self::Pfor { offset, len, .. } => Some(DictEntry::Pfor {
                metadata_offset: offset,
                postings_length: len,
                short: false,
            }),
            Self::Short { offset, len } => Some(DictEntry::Pfor {
                metadata_offset: offset,
                postings_length: len,
                short: true,
            }),
            Self::Inline { doc_id, tf } => Some(DictEntry::Inline { doc_id, tf }),
        }
    }
}

/// One `(term, superfile)` fact.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Posting {
    /// Ordinal into the root's superfile list.
    pub(crate) superfile: u32,
    /// Gross document frequency of the term in that superfile.
    pub(crate) df: u64,
    /// Upper bound on the tier key — the length-normalized term frequency
    /// at the superfile's own average length and the column's parameters,
    /// the factor a score multiplies the term's idf by — of any document of
    /// the term in that superfile: the key of its best document.
    /// `f32::INFINITY` is a valid (useless) bound and is what a build that
    /// did not collect bounds writes.
    pub(crate) bound: f32,
    /// Upper bound on the tier key — the length-normalized term frequency
    /// at the superfile's own average length and the column's parameters —
    /// of any document of the term in that superfile that the term's tier
    /// does not hold; `0.0` when the tier holds every one (or the
    /// superfile has none), `f32::INFINITY` when no head was collected for
    /// it.
    pub(crate) tail: f32,
    /// Where the postings sit in that superfile, if carried.
    pub(crate) location: Location,
}

/// A term's tier, as its run names it.
#[derive(Debug, Clone, PartialEq, Default)]
pub(crate) struct TierRef {
    /// The chunks in tier order; empty when the entries are inline.
    pub(crate) chunks: Vec<TierChunkRef>,
    /// The entries themselves, in tier order, when the tier is small
    /// enough to ride in the run.
    pub(crate) inline: Vec<TierEntry>,
}

/// A term's run: its tier, if any, and one posting per superfile.
#[derive(Debug, Clone, PartialEq, Default)]
pub(crate) struct Run {
    pub(crate) tier: Option<TierRef>,
    /// The term's level head in this layer; `None` in a slice from before
    /// level heads, or for a term the build kept no head for.
    pub(crate) head: Option<HeadRef>,
    pub(crate) postings: Vec<Posting>,
    /// Whether the run came from a slice of the layout before tiers:
    /// its postings' bounds are BM25 scores at each superfile's own idf
    /// rather than keys, and carry no tail. A reader divides such a bound
    /// by that idf, which needs the superfile's scored document count.
    pub(crate) legacy_bound: bool,
}

impl Run {
    /// Heap bytes the run holds decoded: its postings and inline tier entries.
    pub(crate) fn decoded_bytes(&self) -> usize {
        let inline = self.tier.as_ref().map_or(0, |tier| tier.inline.len());
        self.postings.len() * size_of::<Posting>() + inline * size_of::<TierEntry>()
    }
}

/// A bound stored by the layout before tiers — the term's best BM25 score
/// in a superfile at that superfile's own idf — as the key the current
/// layout stores: the factor the score multiplies the idf by. `n` is the
/// superfile's scored document count; with none known, nothing is bounded.
pub(crate) fn legacy_bound_as_key(bound: f32, df: u64, n: u64) -> f32 {
    if n == 0 {
        return f32::INFINITY;
    }
    let local_idf = crate::superfile::fts::bm25::idf(n, df.min(n));
    if local_idf > 0.0 {
        bound / local_idf
    } else {
        bound
    }
}

/// A slice's place in the key space and in storage.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct SliceRef {
    /// Smallest key the slice holds.
    pub(crate) first_key: Vec<u8>,
    /// Largest key the slice holds.
    pub(crate) last_key: Vec<u8>,
    /// Content hash of the slice bytes; also names the object.
    pub(crate) content_hash: ContentHash,
    /// The content hash of the slice's tier object — its terms' tier chunks
    /// back to back, in key order — when any of its runs has a tier.
    pub(crate) tier: Option<ContentHash>,
    /// The slice object's byte length, as the root records it; zero in a
    /// root written before lengths were recorded beside tiers.
    pub(crate) len: u64,
    /// Where a checked slice's header, block index and checks end, so one
    /// read of its first `index_end` bytes gets them all. Zero for an older
    /// slice, or any slice of a root before version 7; those are read whole.
    pub(crate) index_end: u64,
}

/// One build's slice list. The base is layer 0; deltas append.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub(crate) struct Layer {
    /// Slices in ascending key order, non-overlapping.
    pub(crate) slices: Vec<SliceRef>,
    /// The ordinals the layer's postings may name: a delta's base to its
    /// end, a fold's the union of its inputs' through the fold's
    /// renumbering. `None` for a layer written before ranges were
    /// recorded, which may name anything. A fold that drops every ordinal
    /// of a layer's range — a compaction's inputs, say — drops the layer
    /// without reading it.
    pub(crate) ordinals: Option<Range<u32>>,
    /// What the ordinals stored in the layer's slices and tier objects are
    /// relative to: a posting's superfile ordinal is `base` plus the stored
    /// one. A commit's layer is built before the root tells it its base and
    /// takes it when published; a fold's output and every layer from before
    /// bases store absolute ordinals, base zero.
    pub(crate) base: u32,
}

impl Layer {
    /// Place a layer built from `superfiles` superfiles at `base`: the
    /// ordinals it names are then `base..base + superfiles`.
    pub(crate) fn place_at(&mut self, base: u32, superfiles: u32) {
        self.base = base;
        self.ordinals = Some(base..base + superfiles);
    }
}

/// The resident root.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub(crate) struct Root {
    /// Superfiles with postings in some layer; postings name them by
    /// ordinal. Never reordered — a delta appends. May hold nil padding,
    /// which no posting names (see `rebase`).
    pub(crate) superfiles: Vec<Uuid>,
    /// Each superfile's smallest doc id, parallel to `superfiles`.
    pub(crate) id_mins: Vec<i128>,
    /// Base first, then deltas in commit order.
    pub(crate) layers: Vec<Layer>,
}

fn push_bytes_u32_len(out: &mut Vec<u8>, bytes: &[u8]) {
    out.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(bytes);
}

fn malformed(what: &str) -> TermIndexError {
    TermIndexError::Malformed(what.to_owned())
}

/// A bounds-checked cursor over an encoded root or slice.
struct Cursor<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl<'a> Cursor<'a> {
    fn u32(&mut self, what: &str) -> Result<u32, TermIndexError> {
        let v = u32_le_at(self.bytes, self.at).ok_or_else(|| malformed(what))?;
        self.at += U32_LEN;
        Ok(v)
    }
    fn u64(&mut self, what: &str) -> Result<u64, TermIndexError> {
        let v = u64_le_at(self.bytes, self.at).ok_or_else(|| malformed(what))?;
        self.at += U64_LEN;
        Ok(v)
    }
    fn take(&mut self, n: usize, what: &str) -> Result<&'a [u8], TermIndexError> {
        let end = self.at.checked_add(n).ok_or_else(|| malformed(what))?;
        let s = self
            .bytes
            .get(self.at..end)
            .ok_or_else(|| malformed(what))?;
        self.at = end;
        Ok(s)
    }
    fn bytes_u32_len(&mut self, what: &str) -> Result<&'a [u8], TermIndexError> {
        let n = self.u32(what)? as usize;
        self.take(n, what)
    }
}

/// Bytes at the front of a slice that name its layout: magic, then version.
pub(crate) const SLICE_VERSION_PREFIX_LEN: u64 = (MAGIC_LEN + U32_LEN) as u64;

/// Whether a slice whose first [`SLICE_VERSION_PREFIX_LEN`] bytes are
/// `prefix` is of a layout before level heads, refusing a magic or version
/// [`Slice::open`] would refuse. Such a layer names documents by row, so
/// its terms get level heads only from a rebuild from the superfiles.
pub(crate) fn slice_predates_heads(prefix: &[u8]) -> Result<bool, TermIndexError> {
    let mut c = Cursor {
        bytes: prefix,
        at: 0,
    };
    let version = check_magic_version(&mut c, SLICE_MAGIC, &SLICE_VERSIONS, "slice")?;
    Ok(version < HEADS_SLICE_FORMAT_VERSION)
}

/// Check the magic and read the version, which must be the current one
/// (`accepted[0]`) or a legacy one still read; the version found.
fn check_magic_version(
    c: &mut Cursor<'_>,
    magic: &[u8; 8],
    accepted: &[u32],
    what: &'static str,
) -> Result<u32, TermIndexError> {
    if c.take(MAGIC_LEN, what)? != magic {
        return Err(malformed(&format!("{what}: bad magic")));
    }
    let found = c.u32(what)?;
    if !accepted.contains(&found) {
        return Err(TermIndexError::UnsupportedVersion {
            what,
            found,
            expected: accepted[0],
        });
    }
    Ok(found)
}

impl Root {
    /// Serialize.
    pub(crate) fn encode(&self) -> Vec<u8> {
        self.encode_as(ROOT_FORMAT_VERSION)
    }

    /// Serialize at `version`: the current one, or the one before, which
    /// records no index ends.
    fn encode_as(&self, version: u32) -> Vec<u8> {
        debug_assert!(
            version == ROOT_FORMAT_VERSION || version == ROOT_WITHOUT_INDEX_ENDS_VERSION,
            "only the root versions with ordinal ranges are written this way"
        );
        let mut out = Vec::with_capacity(
            ROOT_HEADER_LEN
                + self.superfiles.len() * UUID_LEN
                + U32_LEN
                + self.layers.len() * U32_LEN,
        );
        debug_assert_eq!(self.superfiles.len(), self.id_mins.len());
        out.extend_from_slice(ROOT_MAGIC);
        out.extend_from_slice(&version.to_le_bytes());
        out.extend_from_slice(&(self.superfiles.len() as u32).to_le_bytes());
        for (id, id_min) in self.superfiles.iter().zip(&self.id_mins) {
            out.extend_from_slice(id.as_bytes());
            out.extend_from_slice(&id_min.to_le_bytes());
        }
        out.extend_from_slice(&(self.layers.len() as u32).to_le_bytes());
        for seg in &self.layers {
            push_ordinal_range(&mut out, seg.ordinals.as_ref());
            out.extend_from_slice(&seg.base.to_le_bytes());
            out.extend_from_slice(&(seg.slices.len() as u32).to_le_bytes());
            for s in &seg.slices {
                push_bytes_u32_len(&mut out, &s.first_key);
                push_bytes_u32_len(&mut out, &s.last_key);
                out.extend_from_slice(&s.content_hash.0);
                let tier = s.tier.unwrap_or(ContentHash([0u8; HASH_LEN]));
                out.extend_from_slice(&tier.0);
                out.extend_from_slice(&s.len.to_le_bytes());
                if version == ROOT_FORMAT_VERSION {
                    out.extend_from_slice(&s.index_end.to_le_bytes());
                }
            }
        }
        out
    }

    /// Parse, refusing an unknown magic or a version no longer read. A
    /// root of the layout before tiers names each slice with its byte
    /// length and no tier object.
    pub(crate) fn decode(bytes: &[u8]) -> Result<Self, TermIndexError> {
        let mut c = Cursor { bytes, at: 0 };
        let version = check_magic_version(
            &mut c,
            ROOT_MAGIC,
            &[
                ROOT_FORMAT_VERSION,
                ROOT_WITHOUT_INDEX_ENDS_VERSION,
                UNRANGED_ROOT_FORMAT_VERSION,
                UNSIZED_ROOT_FORMAT_VERSION,
                LEGACY_ROOT_FORMAT_VERSION,
            ],
            "root",
        )?;
        let n_superfiles = c.u32("root superfile count")? as usize;
        let mut superfiles = Vec::with_capacity(n_superfiles);
        let mut id_mins = Vec::with_capacity(n_superfiles);
        for _ in 0..n_superfiles {
            let raw = c.take(UUID_LEN, "root superfile id")?;
            superfiles.push(Uuid::from_bytes(raw.try_into().expect("16 bytes")));
            let raw = c.take(I128_LEN, "root superfile id_min")?;
            id_mins.push(i128::from_le_bytes(raw.try_into().expect("16 bytes")));
        }
        let n_layers = c.u32("root layer count")? as usize;
        let mut layers = Vec::with_capacity(n_layers);
        for _ in 0..n_layers {
            let ranged = version >= ROOT_WITHOUT_INDEX_ENDS_VERSION;
            let ordinals = match ranged {
                true => match c.take(1, "layer ordinal range flag")?[0] {
                    0 => None,
                    _ => {
                        let start = c.u32("layer ordinal range start")?;
                        let end = c.u32("layer ordinal range end")?;
                        if end < start {
                            return Err(malformed(
                                "root: a layer's ordinal range ends before it starts",
                            ));
                        }
                        Some(start..end)
                    }
                },
                false => None,
            };
            let base = match ranged {
                true => c.u32("layer ordinal base")?,
                false => 0,
            };
            let n_slices = c.u32("layer slice count")? as usize;
            let mut slices = Vec::with_capacity(n_slices);
            for _ in 0..n_slices {
                let first_key = c.bytes_u32_len("slice first key")?.to_vec();
                let last_key = c.bytes_u32_len("slice last key")?.to_vec();
                let hash = c.take(HASH_LEN, "slice hash")?;
                let content_hash = ContentHash(hash.try_into().expect("32 bytes"));
                let (tier, len) = if version == LEGACY_ROOT_FORMAT_VERSION {
                    (None, c.u64("slice length")?)
                } else {
                    let hash = c.take(HASH_LEN, "slice tier hash")?;
                    let tier = match hash.iter().all(|b| *b == 0) {
                        true => None,
                        false => Some(ContentHash(hash.try_into().expect("32 bytes"))),
                    };
                    let len = match version == UNSIZED_ROOT_FORMAT_VERSION {
                        true => 0,
                        false => c.u64("slice length")?,
                    };
                    (tier, len)
                };
                let index_end = match version == ROOT_FORMAT_VERSION {
                    true => c.u64("slice index end")?,
                    false => 0,
                };
                slices.push(SliceRef {
                    first_key,
                    last_key,
                    content_hash,
                    tier,
                    len,
                    index_end,
                });
            }
            layers.push(Layer {
                slices,
                ordinals,
                base,
            });
        }
        if c.at != bytes.len() {
            return Err(malformed("root: trailing bytes"));
        }
        Ok(Self {
            superfiles,
            id_mins,
            layers,
        })
    }

    /// The slices that may hold `key`, one per layer at most — the
    /// last slice whose first key is `≤ key`, if `key ≤` its last key.
    #[cfg(test)]
    pub(crate) fn slices_for_key<'a>(&'a self, key: &[u8]) -> impl Iterator<Item = &'a SliceRef> {
        self.based_slices_for_key(key).map(|(_, _, slice)| slice)
    }

    /// [`Self::slices_for_key`] with each slice's layer, by position, and that layer's base, which its
    /// stored ordinals are relative to.
    pub(crate) fn based_slices_for_key<'a>(
        &'a self,
        key: &[u8],
    ) -> impl Iterator<Item = (usize, u32, &'a SliceRef)> {
        self.layers
            .iter()
            .enumerate()
            .filter_map(move |(layer, seg)| {
                let i = seg
                    .slices
                    .partition_point(|s| s.first_key.as_slice() <= key);
                let s = seg.slices.get(i.checked_sub(1)?)?;
                (key <= s.last_key.as_slice()).then_some((layer, seg.base, s))
            })
    }

    /// The slices whose key range intersects `[prefix, prefix_upper)`,
    /// in key order per layer. A prefix with no upper bound (all
    /// `0xFF`) runs to the end.
    #[cfg(test)]
    pub(crate) fn slices_for_prefix<'a>(
        &'a self,
        prefix: &[u8],
    ) -> impl Iterator<Item = &'a SliceRef> {
        self.based_slices_for_prefix(prefix).map(|(_, slice)| slice)
    }

    /// [`Self::slices_for_prefix`] with each slice's layer base, which its
    /// stored ordinals are relative to.
    pub(crate) fn based_slices_for_prefix<'a>(
        &'a self,
        prefix: &[u8],
    ) -> impl Iterator<Item = (u32, &'a SliceRef)> {
        let upper = prefix_upper_bound(prefix);
        self.layers.iter().flat_map(move |seg| {
            let window = prefix_window(
                &seg.slices,
                |s| (s.first_key.as_slice(), s.last_key.as_slice()),
                prefix,
                upper.as_deref(),
            );
            seg.slices[window].iter().map(move |s| (seg.base, s))
        })
    }
}

/// The run of `slices` whose key ranges can hold a term starting with
/// `prefix`, given its [`prefix_upper_bound`] `upper`. `keys` gives a
/// slice's first and last key; the slices ascend by both, as a layer's do.
///
/// A binary search on last keys finds the run's start and a scan of first
/// keys its end, so a query reads only the slices
/// [`prefix_overlaps_range`] keeps, without asking it of each.
fn prefix_window<T>(
    slices: &[T],
    keys: impl Fn(&T) -> (&[u8], &[u8]),
    prefix: &[u8],
    upper: Option<&[u8]>,
) -> Range<usize> {
    let start = slices.partition_point(|s| keys(s).1 < prefix);
    let len = slices[start..]
        .iter()
        .take_while(|s| {
            let (first, last) = keys(s);
            prefix_overlaps_range(prefix, upper, first, last)
        })
        .count();
    start..start + len
}

/// Append one posting to a run.
pub(crate) fn push_posting(out: &mut Vec<u8>, p: &Posting) {
    // The tail rides a flag bit on the ordinal: most terms' tiers hold
    // their whole list in every superfile, and a zero tail costs nothing.
    let has_tail = p.tail != 0.0;
    push_varint(out, (p.superfile << 1) | u32::from(has_tail));
    push_u64_varint(out, p.df);
    out.extend_from_slice(&p.bound.to_le_bytes());
    if has_tail {
        out.extend_from_slice(&p.tail.to_le_bytes());
    }
    match p.location {
        Location::None => out.push(LOC_NONE),
        Location::Pfor {
            offset,
            len,
            positions: None,
        } => {
            out.push(LOC_PFOR);
            push_u64_varint(out, offset);
            push_varint(out, len);
        }
        Location::Pfor {
            offset,
            len,
            positions: Some((at, positions_len)),
        } => {
            out.push(LOC_PFOR_POSITIONS);
            push_u64_varint(out, offset);
            push_varint(out, len);
            push_u64_varint(out, at);
            push_varint(out, positions_len);
        }
        Location::Short { offset, len } => {
            out.push(LOC_SHORT);
            push_u64_varint(out, offset);
            push_varint(out, len);
        }
        Location::Inline { doc_id, tf } => {
            out.push(LOC_INLINE);
            push_varint(out, doc_id);
            push_varint(out, tf);
        }
    }
}

/// Encode a term's run: count, the tier reference, the level head, then
/// its postings in ascending superfile ordinal.
pub(crate) fn encode_run(
    tier: Option<&TierRef>,
    head: Option<&HeadRef>,
    postings: &[Posting],
) -> Vec<u8> {
    let mut out = Vec::with_capacity(postings.len() * (1 + 2 + 2 * F32_LEN + 1 + 8));
    push_varint(&mut out, postings.len() as u32);
    match tier {
        None => out.push(TIER_ABSENT),
        Some(t) if t.chunks.is_empty() => {
            out.push(TIER_INLINE);
            push_varint(&mut out, t.inline.len() as u32);
            for e in &t.inline {
                push_varint(&mut out, e.superfile);
                push_doc_facts(&mut out, e.doc_id, e.tf, e.len);
            }
        }
        Some(t) => {
            out.push(TIER_PRESENT);
            push_chunk_refs(&mut out, &t.chunks);
        }
    }
    match head {
        None => out.push(HEAD_ABSENT),
        Some(h) => {
            out.push(HEAD_PRESENT);
            h.encode(&mut out);
        }
    }
    for p in postings {
        push_posting(&mut out, p);
    }
    out
}

/// Decode a posting's location at `at`, advancing it.
fn read_location(bytes: &[u8], at: &mut usize) -> Result<Location, TermIndexError> {
    let tag = *bytes
        .get(*at)
        .ok_or_else(|| malformed("posting location tag"))?;
    *at += 1;
    Ok(match tag {
        LOC_NONE => Location::None,
        LOC_PFOR | LOC_SHORT | LOC_PFOR_POSITIONS => {
            let offset = read_u64_varint(bytes, at).ok_or_else(|| malformed("location offset"))?;
            let len = read_varint(bytes, at).ok_or_else(|| malformed("location len"))?;
            match tag {
                LOC_PFOR => Location::Pfor {
                    offset,
                    len,
                    positions: None,
                },
                LOC_PFOR_POSITIONS => {
                    let positions_at = read_u64_varint(bytes, at)
                        .ok_or_else(|| malformed("location positions offset"))?;
                    let positions_len = read_varint(bytes, at)
                        .ok_or_else(|| malformed("location positions len"))?;
                    Location::Pfor {
                        offset,
                        len,
                        positions: Some((positions_at, positions_len)),
                    }
                }
                _ => Location::Short { offset, len },
            }
        }
        LOC_INLINE => {
            let doc_id = read_varint(bytes, at).ok_or_else(|| malformed("inline doc id"))?;
            let tf = read_varint(bytes, at).ok_or_else(|| malformed("inline tf"))?;
            Location::Inline { doc_id, tf }
        }
        other => {
            return Err(TermIndexError::Malformed(format!(
                "posting: unknown location tag {other}"
            )));
        }
    })
}

/// Decode one posting at `at`, advancing it.
pub(crate) fn read_posting(bytes: &[u8], at: &mut usize) -> Result<Posting, TermIndexError> {
    let tagged = read_varint(bytes, at).ok_or_else(|| malformed("posting superfile"))?;
    let (superfile, has_tail) = (tagged >> 1, tagged & 1 == 1);
    let df = read_u64_varint(bytes, at).ok_or_else(|| malformed("posting df"))?;
    let end = at
        .checked_add(F32_LEN)
        .ok_or_else(|| malformed("posting bound"))?;
    let bound_bytes = bytes
        .get(*at..end)
        .ok_or_else(|| malformed("posting bound"))?;
    let bound = f32::from_le_bytes(bound_bytes.try_into().expect("4 bytes"));
    *at = end;
    let tail = if has_tail {
        let end = at
            .checked_add(F32_LEN)
            .ok_or_else(|| malformed("posting tail"))?;
        let tail_bytes = bytes
            .get(*at..end)
            .ok_or_else(|| malformed("posting tail"))?;
        *at = end;
        f32::from_le_bytes(tail_bytes.try_into().expect("4 bytes"))
    } else {
        0.0
    };
    let location = read_location(bytes, at)?;
    Ok(Posting {
        superfile,
        df,
        bound,
        tail,
        location,
    })
}

/// Decode a term's run, postings only.
#[cfg(test)]
pub(crate) fn decode_run(bytes: &[u8]) -> Result<Vec<Posting>, TermIndexError> {
    decode_run_with_tier(bytes).map(|r| r.postings)
}

/// Decode a term's run of the current layout: its tier reference, its
/// level head and its postings.
#[cfg(test)]
pub(crate) fn decode_run_with_tier(bytes: &[u8]) -> Result<Run, TermIndexError> {
    decode_tiered_run(bytes, true)
}

/// Decode a run of a slice with tiers; `with_head` when the slice's
/// version carries level heads.
fn decode_tiered_run(bytes: &[u8], with_head: bool) -> Result<Run, TermIndexError> {
    let mut at = 0usize;
    let n = read_varint(bytes, &mut at).ok_or_else(|| malformed("run count"))? as usize;
    let tag = *bytes.get(at).ok_or_else(|| malformed("run tier tag"))?;
    at += 1;
    let tier = match tag {
        TIER_ABSENT => None,
        TIER_PRESENT => {
            let chunks = read_chunk_refs(bytes, &mut at)?;
            Some(TierRef {
                chunks,
                inline: Vec::new(),
            })
        }
        TIER_INLINE => {
            let n =
                read_varint(bytes, &mut at).ok_or_else(|| malformed("run tier entries"))? as usize;
            let mut inline = Vec::with_capacity(n.min(64));
            for _ in 0..n {
                let superfile =
                    read_varint(bytes, &mut at).ok_or_else(|| malformed("inline entry ordinal"))?;
                let (doc_id, tf, len) =
                    read_doc_facts(bytes, &mut at).ok_or_else(|| malformed("inline entry"))?;
                inline.push(TierEntry {
                    superfile,
                    doc_id,
                    tf,
                    len,
                });
            }
            Some(TierRef {
                chunks: Vec::new(),
                inline,
            })
        }
        other => {
            return Err(TermIndexError::Malformed(format!(
                "run: unknown tier tag {other}"
            )));
        }
    };
    let head = match with_head {
        false => None,
        true => {
            let tag = *bytes.get(at).ok_or_else(|| malformed("run head tag"))?;
            at += 1;
            match tag {
                HEAD_ABSENT => None,
                HEAD_PRESENT => Some(HeadRef::decode(bytes, &mut at)?),
                other => {
                    return Err(TermIndexError::Malformed(format!(
                        "run: unknown head tag {other}"
                    )));
                }
            }
        }
    };
    let mut postings = postings_for(n, bytes, at)?;
    for _ in 0..n {
        postings.push(read_posting(bytes, &mut at)?);
    }
    if at != bytes.len() {
        return Err(malformed("run: trailing bytes"));
    }
    Ok(Run {
        tier,
        head,
        postings,
        legacy_bound: false,
    })
}

/// Decode a run of a slice at `version`, one [`SLICE_VERSIONS`] holds.
fn decode_run_of(version: u32, run: &[u8]) -> Result<Run, TermIndexError> {
    match version {
        LEGACY_SLICE_FORMAT_VERSION => decode_legacy_run(run),
        TIERED_SLICE_FORMAT_VERSION => decode_tiered_run(run, false),
        HEADS_SLICE_FORMAT_VERSION => decode_tiered_run(run, true),
        CHECKED_SLICE_FORMAT_VERSION
        | RUN_STARTS_SLICE_FORMAT_VERSION
        | POSITIONS_SLICE_FORMAT_VERSION => decode_tiered_run(checked(run, "slice run")?, true),
        _ => Err(TermIndexError::UnsupportedVersion {
            what: "slice",
            found: version,
            expected: SLICE_FORMAT_VERSION,
        }),
    }
}

/// `bytes` without their trailing crc32c; an error when it does not match.
fn checked<'a>(bytes: &'a [u8], what: &str) -> Result<&'a [u8], TermIndexError> {
    let body_len = bytes
        .len()
        .checked_sub(CRC_LEN)
        .ok_or_else(|| malformed(&format!("{what}: shorter than its crc")))?;
    let (body, crc) = bytes.split_at(body_len);
    check_crc(crc, 0, body, what)?;
    Ok(body)
}

/// Check that the crc32c at `at` in `crcs` matches `bytes`; the error names
/// `what`.
fn check_crc(crcs: &[u8], at: usize, bytes: &[u8], what: &str) -> Result<(), TermIndexError> {
    match u32_le_at(crcs, at) == Some(crc32c(bytes)) {
        true => Ok(()),
        false => Err(malformed(&format!("{what}: crc mismatch"))),
    }
}

/// Append `run` and its crc32c to a checked slice's `postings`, returning
/// how many bytes it appended.
pub(crate) fn push_checked_run(postings: &mut Vec<u8>, run: &[u8]) -> usize {
    postings.extend_from_slice(run);
    postings.extend_from_slice(&crc32c(run).to_le_bytes());
    run.len() + CRC_LEN
}

/// The buffer for a run that says it holds `n` postings, read from `bytes` from `at`. Every
/// posting takes at least a byte, so a count the bytes left cannot hold is corrupt, and is refused
/// before it sizes the buffer.
fn postings_for(n: usize, bytes: &[u8], at: usize) -> Result<Vec<Posting>, TermIndexError> {
    if n > bytes.len().saturating_sub(at) {
        return Err(malformed(RUN_COUNT_PAST_ITS_BYTES));
    }
    Ok(Vec::with_capacity(n))
}

/// Decode a run of the layout before tiers: a count, then postings of a
/// superfile ordinal, a document frequency, a bound (a BM25 score at the
/// superfile's own idf) and a location; no tail, no tier.
fn decode_legacy_run(bytes: &[u8]) -> Result<Run, TermIndexError> {
    let mut at = 0usize;
    let n = read_varint(bytes, &mut at).ok_or_else(|| malformed("run count"))? as usize;
    let mut postings = postings_for(n, bytes, at)?;
    for _ in 0..n {
        let superfile =
            read_varint(bytes, &mut at).ok_or_else(|| malformed("posting superfile"))?;
        let df = read_u64_varint(bytes, &mut at).ok_or_else(|| malformed("posting df"))?;
        let end = at
            .checked_add(F32_LEN)
            .ok_or_else(|| malformed("posting bound"))?;
        let bound_bytes = bytes
            .get(at..end)
            .ok_or_else(|| malformed("posting bound"))?;
        let bound = f32::from_le_bytes(bound_bytes.try_into().expect("4 bytes"));
        at = end;
        let location = read_location(bytes, &mut at)?;
        postings.push(Posting {
            superfile,
            df,
            bound,
            tail: f32::INFINITY,
            location,
        });
    }
    if at != bytes.len() {
        return Err(malformed("run: trailing bytes"));
    }
    Ok(Run {
        tier: None,
        head: None,
        postings,
        legacy_bound: true,
    })
}

/// Encode `root` as the layout before tiers wrote it: each slice named
/// with its byte length (`lens`, parallel to the slices in order) and no
/// tier object. What a table indexed by that layout holds.
/// A root at [`UNSIZED_ROOT_FORMAT_VERSION`]: tiers named, no lengths.
/// A layer's ordinal range as the root writes it: a flag byte, then the
/// range's bounds when there is one.
fn push_ordinal_range(out: &mut Vec<u8>, range: Option<&Range<u32>>) {
    match range {
        Some(range) => {
            out.push(1);
            out.extend_from_slice(&range.start.to_le_bytes());
            out.extend_from_slice(&range.end.to_le_bytes());
        }
        None => out.push(0),
    }
}

/// Encode `root` as a root of `version` wrote it, for tests of the older
/// layouts: `lens` gives the slice lengths a legacy root wrote in place of
/// tier hashes.
#[cfg(test)]
fn encode_root_as(root: &Root, version: u32, lens: &[u64]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(ROOT_MAGIC);
    out.extend_from_slice(&version.to_le_bytes());
    out.extend_from_slice(&(root.superfiles.len() as u32).to_le_bytes());
    for (id, id_min) in root.superfiles.iter().zip(&root.id_mins) {
        out.extend_from_slice(id.as_bytes());
        out.extend_from_slice(&id_min.to_le_bytes());
    }
    out.extend_from_slice(&(root.layers.len() as u32).to_le_bytes());
    let mut lens = lens.iter();
    for seg in &root.layers {
        out.extend_from_slice(&(seg.slices.len() as u32).to_le_bytes());
        for s in &seg.slices {
            push_bytes_u32_len(&mut out, &s.first_key);
            push_bytes_u32_len(&mut out, &s.last_key);
            out.extend_from_slice(&s.content_hash.0);
            if version == LEGACY_ROOT_FORMAT_VERSION {
                out.extend_from_slice(&lens.next().copied().unwrap_or(0).to_le_bytes());
                continue;
            }
            let tier = s.tier.unwrap_or(ContentHash([0u8; HASH_LEN]));
            out.extend_from_slice(&tier.0);
            if version == UNRANGED_ROOT_FORMAT_VERSION {
                out.extend_from_slice(&s.len.to_le_bytes());
            }
        }
    }
    out
}

#[cfg(test)]
pub(crate) fn encode_unindexed_root(root: &Root) -> Vec<u8> {
    root.encode_as(ROOT_WITHOUT_INDEX_ENDS_VERSION)
}

#[cfg(test)]
pub(crate) fn encode_unranged_root(root: &Root) -> Vec<u8> {
    encode_root_as(root, UNRANGED_ROOT_FORMAT_VERSION, &[])
}

#[cfg(test)]
pub(crate) fn encode_unsized_root(root: &Root) -> Vec<u8> {
    encode_root_as(root, UNSIZED_ROOT_FORMAT_VERSION, &[])
}

#[cfg(test)]
pub(crate) fn encode_legacy_root(root: &Root, lens: &[u64]) -> Vec<u8> {
    encode_root_as(root, LEGACY_ROOT_FORMAT_VERSION, lens)
}

/// Encode a slice as the layout before tiers wrote it: per term, a run of
/// `(superfile, df, bound, location)` postings, the bound a BM25 score at
/// the superfile's own idf.
#[cfg(test)]
pub(crate) fn encode_legacy_slice(terms: &[(Vec<u8>, Vec<(u32, u64, f32, Location)>)]) -> Vec<u8> {
    let mut dict = TermDictBuilder::new();
    let mut postings = Vec::new();
    for (key, run) in terms {
        let mut bytes = Vec::new();
        push_varint(&mut bytes, run.len() as u32);
        for &(superfile, df, bound, location) in run {
            push_varint(&mut bytes, superfile);
            push_u64_varint(&mut bytes, df);
            bytes.extend_from_slice(&bound.to_le_bytes());
            match location {
                Location::None => bytes.push(LOC_NONE),
                Location::Pfor { offset, len, .. } => {
                    bytes.push(LOC_PFOR);
                    push_u64_varint(&mut bytes, offset);
                    push_varint(&mut bytes, len);
                }
                Location::Short { offset, len } => {
                    bytes.push(LOC_SHORT);
                    push_u64_varint(&mut bytes, offset);
                    push_varint(&mut bytes, len);
                }
                Location::Inline { doc_id, tf } => {
                    bytes.push(LOC_INLINE);
                    push_varint(&mut bytes, doc_id);
                    push_varint(&mut bytes, tf);
                }
            }
        }
        dict.insert(
            key,
            DictEntry::Pfor {
                metadata_offset: postings.len() as u64,
                postings_length: bytes.len() as u32,
                short: false,
            },
        );
        postings.extend_from_slice(&bytes);
    }
    unchecked_slice(LEGACY_SLICE_FORMAT_VERSION, &dict.finish(), &postings)
}

/// A slice in the layout before checks: per term, a run of its postings
/// with no tier and no level head, the block index at the dictionary's end.
#[cfg(test)]
pub(crate) fn encode_unchecked_slice(terms: &[(Vec<u8>, Vec<Posting>)]) -> Vec<u8> {
    let mut dict = TermDictBuilder::new();
    let mut postings = Vec::new();
    for (key, run) in terms {
        let bytes = encode_run(None, None, run);
        dict.insert(
            key,
            DictEntry::Pfor {
                metadata_offset: postings.len() as u64,
                postings_length: bytes.len() as u32,
                short: false,
            },
        );
        postings.extend_from_slice(&bytes);
    }
    unchecked_slice(HEADS_SLICE_FORMAT_VERSION, &dict.finish(), &postings)
}

/// A slice of an older layout at `version`: header, `dict`, `postings`.
#[cfg(test)]
fn unchecked_slice(version: u32, dict: &[u8], postings: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(UNCHECKED_SLICE_HEADER_LEN + dict.len() + postings.len());
    out.extend_from_slice(SLICE_MAGIC);
    out.extend_from_slice(&version.to_le_bytes());
    out.extend_from_slice(&(dict.len() as u64).to_le_bytes());
    out.extend_from_slice(&(postings.len() as u64).to_le_bytes());
    out.extend_from_slice(dict);
    out.extend_from_slice(postings);
    out
}

/// Assemble a checked slice from an encoded block dictionary and a postings
/// region whose runs [`push_checked_run`] wrote. The block index moves to
/// the front, after the header, and gets a crc32c, as does each block.
/// Returns the slice and its [`SliceRef::index_end`].
pub(crate) fn encode_slice(dict: &[u8], postings: &[u8]) -> (Vec<u8>, u64) {
    let keys_offset = BlockIndex::start(dict).expect("a dictionary this build wrote has a footer");
    let (blocks, index_tail) = dict.split_at(keys_offset);
    let index = BlockIndex::open(index_tail, keys_offset)
        .expect("a dictionary this build wrote has an index");
    let mut checks = Vec::with_capacity(CRC_LEN * (1 + index.n_blocks()));
    checks.extend_from_slice(&crc32c(index_tail).to_le_bytes());
    for b in 0..index.n_blocks() {
        let block = index
            .block_range(b)
            .expect("a dictionary this build wrote has every block");
        checks.extend_from_slice(&crc32c(&blocks[block]).to_le_bytes());
    }
    let run_starts = encode_run_starts(blocks, index_tail);
    let mut out = Vec::with_capacity(
        SLICE_HEADER_LEN + dict.len() + checks.len() + run_starts.len() + postings.len(),
    );
    out.extend_from_slice(SLICE_MAGIC);
    out.extend_from_slice(&SLICE_FORMAT_VERSION.to_le_bytes());
    for len in [
        index_tail.len(),
        checks.len(),
        run_starts.len(),
        blocks.len(),
        postings.len(),
    ] {
        out.extend_from_slice(&(len as u64).to_le_bytes());
    }
    out.extend_from_slice(index_tail);
    out.extend_from_slice(&checks);
    out.extend_from_slice(&run_starts);
    let index_end = out.len() as u64;
    out.extend_from_slice(blocks);
    out.extend_from_slice(postings);
    (out, index_end)
}

/// `slice`, a slice this build wrote, as the layout before run starts wrote it
/// ([`CHECKED_SLICE_FORMAT_VERSION`]): the same regions with the run starts and
/// their length left out. With its [`SliceRef::index_end`]. For tests that read
/// a slice an older build wrote.
#[cfg(test)]
pub(crate) fn slice_without_run_starts(slice: &[u8]) -> (Vec<u8>, u64) {
    let header = SliceHeader::decode(slice).expect("header");
    let Dictionary::Checked {
        index,
        checks,
        run_starts: Some(run_starts),
        blocks,
    } = &header.dictionary
    else {
        panic!("a slice with run starts");
    };
    let mut out = Vec::with_capacity(slice.len());
    out.extend_from_slice(SLICE_MAGIC);
    out.extend_from_slice(&CHECKED_SLICE_FORMAT_VERSION.to_le_bytes());
    for region in [index, checks, blocks, &header.postings] {
        out.extend_from_slice(&(region.end - region.start).to_le_bytes());
    }
    out.extend_from_slice(&slice[index.start as usize..checks.end as usize]);
    let index_end = out.len() as u64;
    out.extend_from_slice(&slice[run_starts.end as usize..]);
    (out, index_end)
}

/// Where each dictionary block's first run starts in the postings region,
/// one `u64` LE per block, then their crc32c: [`SliceIndex::block_runs`]
/// reads a block's runs from them. Runs are written in key order, so a
/// block's first term's run is where the block's runs begin.
fn encode_run_starts(blocks: &[u8], index_tail: &[u8]) -> Vec<u8> {
    let dict =
        TermBlocks::from_parts(blocks, index_tail).expect("a dictionary this build wrote opens");
    let mut out = Vec::with_capacity(U64_LEN * dict.n_blocks() + CRC_LEN);
    for b in 0..dict.n_blocks() {
        let Some((
            _,
            DictEntry::Pfor {
                metadata_offset, ..
            },
        )) = dict.block_first(b)
        else {
            unreachable!("every block a slice build writes starts with a run");
        };
        out.extend_from_slice(&metadata_offset.to_le_bytes());
    }
    let crc = crc32c(&out);
    out.extend_from_slice(&crc.to_le_bytes());
    out
}

/// A slice's header: its layout version and where its regions sit.
///
/// ```text
/// checked:  header | block index | checks [| run starts] | dictionary blocks | postings
/// older:    header | dictionary (blocks, then block index) | postings
/// ```
///
/// The block index is the dictionary's key area, table and footer
/// (`utils::terms`). A checked slice's checks are a crc32c of the block
/// index, then one per dictionary block; each run ends in its own crc32c.
#[derive(Debug, Clone)]
pub(crate) struct SliceHeader {
    version: u32,
    dictionary: Dictionary,
    postings: Range<u64>,
}

/// A slice header's region lengths, as each version lays them out.
enum SliceLens {
    Checked {
        index: u64,
        checks: u64,
        run_starts: Option<u64>,
        blocks: u64,
        postings: u64,
    },
    Whole {
        dict: u64,
        postings: u64,
    },
}

/// Where a slice's dictionary sits.
#[derive(Debug, Clone)]
enum Dictionary {
    /// A checked slice's: block index and checks first, then the blocks.
    /// The run starts sit between the checks and the blocks, from
    /// [`RUN_STARTS_SLICE_FORMAT_VERSION`] on.
    Checked {
        index: Range<u64>,
        checks: Range<u64>,
        run_starts: Option<Range<u64>>,
        blocks: Range<u64>,
    },
    /// An older slice's: one region, its block index at its end.
    Whole(Range<u64>),
}

impl SliceHeader {
    /// Bytes from a slice's start that hold its header, whatever its version.
    pub(crate) const MAX_LEN: usize = SLICE_HEADER_LEN;

    /// Parse the header at the front of `bytes`. Refuses an unknown magic or
    /// version, and region lengths whose offsets overflow.
    pub(crate) fn decode(bytes: &[u8]) -> Result<Self, TermIndexError> {
        let mut c = Cursor { bytes, at: 0 };
        let version = check_magic_version(&mut c, SLICE_MAGIC, &SLICE_VERSIONS, "slice")?;
        // Region lengths, in the order the regions follow the header.
        let lens = match version {
            CHECKED_SLICE_FORMAT_VERSION
            | RUN_STARTS_SLICE_FORMAT_VERSION
            | POSITIONS_SLICE_FORMAT_VERSION => SliceLens::Checked {
                index: c.u64("slice block index length")?,
                checks: c.u64("slice checks length")?,
                run_starts: match version {
                    RUN_STARTS_SLICE_FORMAT_VERSION | POSITIONS_SLICE_FORMAT_VERSION => {
                        Some(c.u64("slice run starts length")?)
                    }
                    _ => None,
                },
                blocks: c.u64("slice blocks length")?,
                postings: c.u64("slice postings length")?,
            },
            LEGACY_SLICE_FORMAT_VERSION
            | TIERED_SLICE_FORMAT_VERSION
            | HEADS_SLICE_FORMAT_VERSION => SliceLens::Whole {
                dict: c.u64("slice dict length")?,
                postings: c.u64("slice postings length")?,
            },
            found => {
                return Err(TermIndexError::UnsupportedVersion {
                    what: "slice",
                    found,
                    expected: SLICE_FORMAT_VERSION,
                });
            }
        };
        let mut at = c.at as u64;
        let mut region = |len: u64| -> Result<Range<u64>, TermIndexError> {
            let end = at
                .checked_add(len)
                .ok_or_else(|| malformed("slice regions past any length"))?;
            let start = at;
            at = end;
            Ok(start..end)
        };
        let (dictionary, postings) = match lens {
            SliceLens::Checked {
                index,
                checks,
                run_starts,
                blocks,
                postings,
            } => (
                Dictionary::Checked {
                    index: region(index)?,
                    checks: region(checks)?,
                    run_starts: run_starts.map(&mut region).transpose()?,
                    blocks: region(blocks)?,
                },
                postings,
            ),
            SliceLens::Whole { dict, postings } => (Dictionary::Whole(region(dict)?), postings),
        };
        Ok(Self {
            version,
            dictionary,
            postings: region(postings)?,
        })
    }

    /// Where the postings start: a reader of the whole dictionary needs the
    /// slice's bytes up to here.
    pub(crate) fn postings_start(&self) -> u64 {
        self.postings.start
    }

    /// The slice's length in bytes.
    pub(crate) fn len(&self) -> u64 {
        self.postings.end
    }

    /// A checked slice's block index, checks and run starts, back to back:
    /// what a lookup reads once per slice. `None` for an older slice.
    pub(crate) fn index_range(&self) -> Option<Range<u64>> {
        match &self.dictionary {
            Dictionary::Checked {
                index,
                checks,
                run_starts,
                ..
            } => Some(index.start..run_starts.as_ref().unwrap_or(checks).end),
            Dictionary::Whole(_) => None,
        }
    }

    /// The dictionary, from the slice's first [`Self::postings_start`] bytes.
    fn dictionary<'a>(&self, bytes: &'a [u8]) -> Result<TermBlocks<'a>, TermIndexError> {
        let part = |range: &Range<u64>| {
            bytes
                .get(range.start as usize..range.end as usize)
                .ok_or_else(|| malformed("slice dictionary past the bytes read"))
        };
        let dict = match &self.dictionary {
            Dictionary::Checked { index, blocks, .. } => {
                TermBlocks::from_parts(part(blocks)?, part(index)?)
            }
            Dictionary::Whole(dict) => TermBlocks::open(part(dict)?),
        };
        dict.map_err(|e| TermIndexError::Malformed(format!("slice dictionary: {e}")))
    }
}

/// A checked slice's block index and checks, read once and kept, so later
/// lookups read only the term's dictionary block and run.
#[derive(Debug, Clone)]
pub(crate) struct SliceIndex {
    /// The bytes of [`SliceHeader::index_range`]: block index, checks, then
    /// run starts. Copied, so a resident index never pins the larger read it
    /// came from.
    bytes: Bytes,
    /// Length of the block index at the front of `bytes`.
    index_len: usize,
    /// Where the run starts begin in `bytes`, past the checks; `None` for a
    /// slice that has none ([`CHECKED_SLICE_FORMAT_VERSION`]).
    run_starts_at: Option<usize>,
    /// Where the dictionary blocks sit in the slice.
    blocks: Range<u64>,
    /// Where the postings sit in the slice.
    postings: Range<u64>,
    n_blocks: usize,
}

impl SliceIndex {
    /// Open the index of the checked slice `header` describes from the bytes
    /// of its [`SliceHeader::index_range`]. Refuses bytes of the wrong size, a
    /// block index failing its crc32c, a check count not one per block, or run
    /// starts not one per block or failing their crc32c.
    pub(crate) fn open(header: &SliceHeader, bytes: &[u8]) -> Result<Self, TermIndexError> {
        let Dictionary::Checked {
            index,
            checks,
            run_starts,
            blocks,
        } = &header.dictionary
        else {
            return Err(malformed("slice block index: the slice has none"));
        };
        let index_len = (index.end - index.start) as usize;
        let checks_len = (checks.end - checks.start) as usize;
        if Some(bytes.len() as u64) != header.index_range().map(|range| range.end - range.start) {
            return Err(malformed(
                "slice block index: not the bytes its header names",
            ));
        }
        let (index_bytes, rest) = bytes.split_at(index_len);
        let (check_bytes, run_start_bytes) = rest.split_at(checks_len);
        check_crc(check_bytes, 0, index_bytes, "slice block index")?;
        let n_blocks = BlockIndex::open(index_bytes, (blocks.end - blocks.start) as usize)
            .map_err(|e| TermIndexError::Malformed(format!("slice block index: {e}")))?
            .n_blocks();
        if check_bytes.len() != CRC_LEN * (1 + n_blocks) {
            return Err(malformed("slice checks: not one per block"));
        }
        if run_starts.is_some() {
            if run_start_bytes.len() != U64_LEN * n_blocks + CRC_LEN {
                return Err(malformed("slice run starts: not one per block"));
            }
            checked(run_start_bytes, "slice run starts")?;
        }
        Ok(Self {
            bytes: Bytes::copy_from_slice(bytes),
            index_len,
            run_starts_at: run_starts.as_ref().map(|_| index_len + checks_len),
            blocks: blocks.clone(),
            postings: header.postings.clone(),
            n_blocks,
        })
    }

    /// The block index. It cannot fail: [`Self::open`] parsed these bytes.
    fn block_index(&self) -> BlockIndex<'_> {
        BlockIndex::open(
            &self.bytes[..self.index_len],
            (self.blocks.end - self.blocks.start) as usize,
        )
        .expect("parsed when the index was opened")
    }

    /// Where block `b`'s runs lie in the slice: from its first term's run to
    /// the next block's, or to the postings' end for the last block. `None`
    /// for a slice with no run starts, a block past the index, or starts that
    /// do not fit the postings, which leave the lookup to read the block
    /// first and its term's run after.
    pub(crate) fn block_runs(&self, b: usize) -> Option<Range<u64>> {
        let at = self.run_starts_at?;
        if b >= self.n_blocks {
            return None;
        }
        let start_of = |b: usize| u64_le_at(&self.bytes, at + U64_LEN * b);
        let start = start_of(b)?;
        let end = match b + 1 == self.n_blocks {
            true => self.postings.end - self.postings.start,
            false => start_of(b + 1)?,
        };
        (start <= end && end <= self.postings.end - self.postings.start)
            .then(|| self.postings.start + start..self.postings.start + end)
    }

    /// The block `key` would be in: its number and its byte range in the
    /// slice. `None` when `key` sorts before the first block.
    pub(crate) fn block_for(&self, key: &[u8]) -> Option<(usize, Range<u64>)> {
        let blocks = self.block_index();
        let b = blocks.block_for(key)?;
        let range = blocks.block_range(b)?;
        let at = self.blocks.start;
        Some((b, at + range.start as u64..at + range.end as u64))
    }

    /// The blocks that may hold a key starting with `prefix`, by number;
    /// `None` when none can.
    pub(crate) fn prefix_blocks(&self, prefix: &[u8]) -> Option<Range<usize>> {
        let blocks = self.block_index();
        let mut upper = prefix.to_vec();
        upper.push(u8::MAX);
        let last = blocks.block_for(&upper)?;
        let first = blocks.block_for(prefix).unwrap_or(0);
        Some(first..last + 1)
    }

    /// The bytes every key of block `b` starts with: those its first key
    /// shares with the next block's, which bound its keys from above. Only
    /// the slice's last block has no such bound, and gets nothing.
    pub(crate) fn block_shared_prefix(&self, b: usize) -> &[u8] {
        let blocks = self.block_index();
        match (blocks.first_key(b), blocks.first_key(b + 1)) {
            (Some(first), Some(next)) => {
                let shared = first.iter().zip(next).take_while(|(a, b)| a == b).count();
                &first[..shared]
            }
            _ => &[],
        }
    }

    /// Block `b`'s byte range in the slice.
    pub(crate) fn block_byte_range(&self, b: usize) -> Option<Range<u64>> {
        let range = self.block_index().block_range(b)?;
        let at = self.blocks.start;
        Some(at + range.start as u64..at + range.end as u64)
    }

    /// Block `b` of this slice, from its `bytes` once they match their
    /// crc32c. Checked once, then asked for any of its terms.
    pub(crate) fn block<'a>(
        &'a self,
        b: usize,
        bytes: &'a [u8],
    ) -> Result<CheckedBlock<'a>, TermIndexError> {
        if b >= self.n_blocks {
            return Err(malformed("slice dictionary block past the index"));
        }
        let checks = &self.bytes[self.index_len..];
        check_crc(checks, CRC_LEN * (1 + b), bytes, "slice dictionary block")?;
        Ok(CheckedBlock { index: self, bytes })
    }

    /// Decode a run that [`CheckedBlock::run_range`] located, once it
    /// matches its crc32c.
    pub(crate) fn decode_run(&self, bytes: &[u8]) -> Result<Run, TermIndexError> {
        decode_run_of(CHECKED_SLICE_FORMAT_VERSION, bytes)
    }

    /// Bytes this index holds, for the resident set's budget.
    pub(crate) fn weight(&self) -> usize {
        self.bytes.len()
    }
}

/// One dictionary block of a checked slice whose bytes matched their crc32c.
pub(crate) struct CheckedBlock<'a> {
    index: &'a SliceIndex,
    bytes: &'a [u8],
}

impl CheckedBlock<'_> {
    /// Where `key`'s run sits in the slice; `None` when the block has no such
    /// term.
    #[cfg(test)]
    pub(crate) fn run_range(&self, key: &[u8]) -> Result<Option<Range<u64>>, TermIndexError> {
        Ok(self.run_ranges([key])?.pop().flatten())
    }

    /// Where the run of each of `keys`, which ascend, sits in the slice; `None` for a key the
    /// block lacks.
    pub(crate) fn run_ranges<'k>(
        &self,
        keys: impl IntoIterator<Item = &'k [u8]>,
    ) -> Result<Vec<Option<Range<u64>>>, TermIndexError> {
        let mut block = AscendingLookup::new(self.bytes);
        keys.into_iter()
            .map(|key| {
                block
                    .lookup(key)
                    .map(|entry| self.entry_run(entry))
                    .transpose()
            })
            .collect()
    }

    /// Each key of the block that `wanted` takes, in order, with where its run
    /// sits in the slice.
    pub(crate) fn runs_where(
        &self,
        mut wanted: impl FnMut(&[u8]) -> bool,
    ) -> Result<Vec<(Vec<u8>, Range<u64>)>, TermIndexError> {
        let mut out = Vec::new();
        let mut failed = None;
        for_each_in_block(self.bytes, |key, entry| {
            if failed.is_none() && wanted(key) {
                match self.entry_run(entry) {
                    Ok(run) => out.push((key.to_vec(), run)),
                    Err(e) => failed = Some(e),
                }
            }
        });
        match failed {
            Some(e) => Err(e),
            None => Ok(out),
        }
    }

    /// Where the run of a block's `entry` sits in the slice.
    fn entry_run(&self, entry: DictEntry) -> Result<Range<u64>, TermIndexError> {
        let DictEntry::Pfor {
            metadata_offset,
            postings_length,
            ..
        } = entry
        else {
            return Err(malformed("slice entry is not a postings range"));
        };
        self.index
            .postings
            .start
            .checked_add(metadata_offset)
            .and_then(|start| Some(start..start.checked_add(u64::from(postings_length))?))
            .filter(|run| run.end <= self.index.postings.end)
            .ok_or_else(|| malformed("slice entry range past postings region"))
    }
}

/// Where one dictionary block of a slice starts: its first key, and that
/// key's run as an offset and length in the postings region.
#[derive(Debug, Clone)]
pub(crate) struct BlockStart {
    pub(crate) key: Vec<u8>,
    pub(crate) postings_at: u64,
    pub(crate) run_len: u64,
}

/// A slice's dictionary, read without its postings: what a merge needs to
/// cut the key space into ranges.
pub(crate) struct SliceDictionary<'a> {
    dict: TermBlocks<'a>,
    header: SliceHeader,
}

impl<'a> SliceDictionary<'a> {
    /// The dictionary of the slice `header` describes, from `bytes`, the
    /// slice's first [`SliceHeader::postings_start`] bytes. Bytes past the
    /// dictionary are ignored.
    pub(crate) fn open(header: SliceHeader, bytes: &'a [u8]) -> Result<Self, TermIndexError> {
        Ok(Self {
            dict: header.dictionary(bytes)?,
            header,
        })
    }

    /// Where each dictionary block starts, in key order.
    pub(crate) fn block_starts(&self) -> Result<Vec<BlockStart>, TermIndexError> {
        (0..self.dict.n_blocks())
            .map(|b| match self.dict.block_first(b) {
                Some((
                    key,
                    DictEntry::Pfor {
                        metadata_offset,
                        postings_length,
                        ..
                    },
                )) => Ok(BlockStart {
                    key: key.to_vec(),
                    postings_at: metadata_offset,
                    run_len: u64::from(postings_length),
                }),
                _ => Err(malformed("slice dictionary block")),
            })
            .collect()
    }

    /// Where the postings region starts in the slice's bytes.
    pub(crate) fn postings_start(&self) -> u64 {
        self.header.postings_start()
    }

    /// Bytes in the postings region.
    pub(crate) fn postings_len(&self) -> u64 {
        self.header.postings.end - self.header.postings.start
    }

    /// The offset in the slice's object of the first tier chunk or head
    /// level of `run`, the bytes of one run a [`BlockStart`] names, when it
    /// has either.
    pub(crate) fn tier_at(&self, run: &[u8]) -> Result<Option<u64>, TermIndexError> {
        let run = decode_run_of(self.header.version, run)?;
        let chunks = run
            .tier
            .iter()
            .flat_map(|t| t.chunks.iter().map(|c| c.offset));
        let levels = run
            .head
            .iter()
            .flat_map(|h| h.levels.iter().map(|l| l.offset));
        Ok(chunks.chain(levels).min())
    }
}

/// An opened slice: its dictionary and postings region, borrowed.
pub(crate) struct Slice<'a> {
    dict: TermBlocks<'a>,
    postings: &'a [u8],
    /// The slice's layout version, which says how its runs decode (a run
    /// of the layout before tiers is marked [`Run::legacy_bound`]).
    version: u32,
}

impl<'a> Slice<'a> {
    /// Parse a slice, refusing an unknown magic or a version no longer
    /// read; a slice of the layout before tiers is read with its runs'
    /// bounds marked as the scores they are.
    pub(crate) fn open(bytes: &'a [u8]) -> Result<Self, TermIndexError> {
        let header = SliceHeader::decode(bytes)?;
        match (bytes.len() as u64).cmp(&header.len()) {
            Ordering::Greater => return Err(malformed("slice: trailing bytes")),
            Ordering::Less => return Err(malformed("slice: shorter than its header says")),
            Ordering::Equal => {}
        }
        Ok(Self {
            dict: header.dictionary(bytes)?,
            postings: &bytes[header.postings_start() as usize..],
            version: header.version,
        })
    }

    fn run_at(&self, value: DictEntry) -> Result<Run, TermIndexError> {
        let DictEntry::Pfor {
            metadata_offset,
            postings_length: len,
            ..
        } = value
        else {
            return Err(malformed("slice entry is not a postings range"));
        };
        let start = metadata_offset as usize;
        let end = start
            .checked_add(len as usize)
            .ok_or_else(|| malformed("slice entry range"))?;
        let run = self
            .postings
            .get(start..end)
            .ok_or_else(|| malformed("slice entry range past postings region"))?;
        decode_run_of(self.version, run)
    }

    /// The postings for `key`, `None` when the slice holds no such term.
    #[cfg(test)]
    pub(crate) fn postings(&self, key: &[u8]) -> Result<Option<Vec<Posting>>, TermIndexError> {
        Ok(self.run(key)?.map(|r| r.postings))
    }

    /// The run for `key` — tier reference and postings — `None` when the
    /// slice holds no such term.
    #[cfg(test)]
    pub(crate) fn run(&self, key: &[u8]) -> Result<Option<Run>, TermIndexError> {
        match self.dict.lookup(key) {
            None => Ok(None),
            Some(v) => self.run_at(v).map(Some),
        }
    }

    /// [`Self::run`] of each of `keys`, which ascend.
    pub(crate) fn runs_ascending<'k>(
        &self,
        keys: impl IntoIterator<Item = &'k [u8]>,
    ) -> Result<Vec<Option<Run>>, TermIndexError> {
        self.dict
            .lookup_ascending(keys)
            .into_iter()
            .map(|found| found.map(|value| self.run_at(value)).transpose())
            .collect()
    }

    /// Up to `limit` terms from `start` on, `start` included (from the
    /// first term when `None`), in key order, with their runs, stopping
    /// once they hold `max_bytes` decoded.
    pub(crate) fn terms_from(
        &self,
        start: Option<&[u8]>,
        limit: usize,
        max_bytes: usize,
    ) -> Result<Vec<(Vec<u8>, Run)>, TermIndexError> {
        let mut out = Vec::new();
        let mut held = 0;
        let mut failed: Option<TermIndexError> = None;
        self.dict
            .for_each_from(b"", start.unwrap_or_default(), |key, value| {
                match self.run_at(value) {
                    Ok(run) => {
                        held += key.len() + run.decoded_bytes();
                        out.push((key.to_vec(), run));
                        out.len() < limit && held < max_bytes
                    }
                    Err(e) => {
                        failed = Some(e);
                        false
                    }
                }
            });
        match failed {
            Some(e) => Err(e),
            None => Ok(out),
        }
    }

    /// Up to `limit` terms after `after` (from the first term when `None`),
    /// in key order, with their runs, stopping once they hold `max_bytes`
    /// decoded. A walk resumes by passing the last key it got back.
    pub(crate) fn terms_after(
        &self,
        after: Option<&[u8]>,
        limit: usize,
        max_bytes: usize,
    ) -> Result<Vec<(Vec<u8>, Run)>, TermIndexError> {
        let mut out = Vec::new();
        let mut held = 0;
        let mut failed: Option<TermIndexError> = None;
        self.dict
            .for_each_from(b"", after.unwrap_or_default(), |key, value| {
                if Some(key) == after {
                    return true;
                }
                match self.run_at(value) {
                    Ok(run) => {
                        held += key.len() + run.decoded_bytes();
                        out.push((key.to_vec(), run));
                        out.len() < limit && held < max_bytes
                    }
                    Err(e) => {
                        failed = Some(e);
                        false
                    }
                }
            });
        match failed {
            Some(e) => Err(e),
            None => Ok(out),
        }
    }

    /// Visit every term with `prefix`, in key order, until `visit`
    /// returns `false`. The first decode error stops the walk and is
    /// returned.
    pub(crate) fn for_each_prefix(
        &self,
        prefix: &[u8],
        visit: impl FnMut(&[u8], Vec<Posting>) -> bool,
    ) -> Result<(), TermIndexError> {
        self.for_each_prefix_where(prefix, |_| true, visit)
    }

    /// [`Self::for_each_prefix`] over only the terms `wanted` takes: the
    /// others' postings are never decoded.
    pub(crate) fn for_each_prefix_where(
        &self,
        prefix: &[u8],
        mut wanted: impl FnMut(&[u8]) -> bool,
        mut visit: impl FnMut(&[u8], Vec<Posting>) -> bool,
    ) -> Result<(), TermIndexError> {
        let mut failed: Option<TermIndexError> = None;
        self.dict.for_each_prefix(prefix, |key, value| {
            if !wanted(key) {
                return true;
            }
            match self.run_at(value) {
                Ok(run) => visit(key, run.postings),
                Err(e) => {
                    failed = Some(e);
                    false
                }
            }
        });
        match failed {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::utils::terms::{TermDictBuilder, make_key};

    #[test]
    fn hash_width_matches_content_hash() {
        assert_eq!(ContentHash::of(b"").0.len(), HASH_LEN);
    }

    fn sample_postings() -> Vec<Posting> {
        vec![
            Posting {
                superfile: 0,
                df: 1,
                bound: 0.5,
                tail: 0.0,
                location: Location::Inline { doc_id: 7, tf: 3 },
            },
            Posting {
                superfile: 3,
                df: 40,
                bound: f32::INFINITY,
                tail: f32::INFINITY,
                location: Location::Short {
                    offset: 1 << 33,
                    len: 900,
                },
            },
            Posting {
                superfile: 1_000_000,
                df: 1 << 40,
                bound: 12.25,
                tail: 11.5,
                location: Location::Pfor {
                    offset: 123_456_789_012,
                    len: u32::MAX - 1,
                    positions: Some((98_765_432_101, u32::MAX - 2)),
                },
            },
            Posting {
                superfile: 5,
                df: 2,
                bound: 0.0,
                tail: 0.0,
                location: Location::None,
            },
        ]
    }

    fn sample_tier() -> TierRef {
        TierRef {
            chunks: (0..2)
                .map(|i| TierChunkRef {
                    offset: i * 4_000_000,
                    len: 4_000_000 - i,
                    n_blocks: 1_078,
                })
                .collect(),
            inline: Vec::new(),
        }
    }

    /// A tier small enough to ride in the run.
    fn sample_inline_tier() -> TierRef {
        TierRef {
            chunks: Vec::new(),
            inline: vec![
                TierEntry {
                    superfile: 0,
                    doc_id: 7,
                    tf: 3,
                    len: 12,
                },
                TierEntry {
                    superfile: 3,
                    doc_id: 100_000,
                    tf: 2,
                    len: 12,
                },
                TierEntry {
                    superfile: 3,
                    doc_id: 100_001,
                    tf: 1,
                    len: 200,
                },
            ],
        }
    }

    #[test]
    fn run_round_trips_its_tier_reference() {
        let postings = sample_postings();
        let bytes = encode_run(Some(&sample_tier()), None, &postings);
        let run = decode_run_with_tier(&bytes).expect("decode");
        assert_eq!(run.tier, Some(sample_tier()));
        assert_eq!(run.postings, postings);
        assert_eq!(decode_run(&bytes).expect("postings only"), postings);
        let inline = encode_run(Some(&sample_inline_tier()), None, &postings);
        let run = decode_run_with_tier(&inline).expect("decode");
        assert_eq!(run.tier, Some(sample_inline_tier()));
        assert_eq!(run.postings, postings);
        assert_eq!(decode_run(&inline).expect("postings only"), postings);
        assert!(
            decode_run_with_tier(&inline[..inline.len() - 1]).is_err(),
            "a truncated inline tier is refused"
        );
        let without = encode_run(None, None, &postings);
        assert_eq!(decode_run_with_tier(&without).expect("decode").tier, None);
        let mut bad = without.clone();
        bad[1] = 7;
        assert!(
            matches!(decode_run_with_tier(&bad), Err(TermIndexError::Malformed(m)) if m.contains("unknown tier tag"))
        );
    }

    #[test]
    fn run_round_trips_every_location_kind() {
        let postings = sample_postings();
        let bytes = encode_run(None, None, &postings);
        assert_eq!(decode_run(&bytes).expect("decode"), postings);
    }

    #[test]
    fn run_rejects_truncation_and_unknown_tag() {
        let bytes = encode_run(None, None, &sample_postings());
        assert!(decode_run(&bytes[..bytes.len() - 1]).is_err(), "truncated");
        let mut bad = encode_run(None, None, &sample_postings()[3..]);
        // The last byte of a `None` posting is its tag.
        *bad.last_mut().expect("tag") = 200;
        assert!(
            matches!(decode_run(&bad), Err(TermIndexError::Malformed(m)) if m.contains("unknown location tag"))
        );
    }

    /// A run whose count claims billions of postings over a few bytes is
    /// refused for its count, before the count sizes a buffer, in every layout
    /// that reads it unchecked. Sized by the count, the buffer took 275 GB,
    /// which aborted the process wherever the allocator refused it.
    #[test]
    fn a_corrupt_run_count_is_refused_before_it_sizes_a_buffer() {
        // A LEB128 u32::MAX count, the layout's absent tier and head, then
        // one byte of what would be postings.
        const COUNT: [u8; 5] = [0xFF, 0xFF, 0xFF, 0xFF, 0x0F];
        for (version, tags) in [
            (LEGACY_SLICE_FORMAT_VERSION, &[][..]),
            (TIERED_SLICE_FORMAT_VERSION, &[TIER_ABSENT][..]),
            (HEADS_SLICE_FORMAT_VERSION, &[TIER_ABSENT, HEAD_ABSENT][..]),
        ] {
            let run = [&COUNT[..], tags, &[0]].concat();
            assert!(
                matches!(
                    decode_run_of(version, &run),
                    Err(TermIndexError::Malformed(what)) if what == RUN_COUNT_PAST_ITS_BYTES
                ),
                "slice version {version}"
            );
        }
    }

    #[test]
    fn location_mirrors_dictionary_value() {
        assert_eq!(
            Location::from_dict_value(DictEntry::Inline { doc_id: 1, tf: 2 }),
            Location::Inline { doc_id: 1, tf: 2 }
        );
        assert_eq!(
            Location::from_dict_value(DictEntry::Pfor {
                metadata_offset: 10,
                postings_length: 20,
                short: true
            }),
            Location::Short {
                offset: 10,
                len: 20
            }
        );
        assert_eq!(
            Location::from_dict_value(DictEntry::Pfor {
                metadata_offset: 10,
                postings_length: 20,
                short: false
            }),
            Location::Pfor {
                offset: 10,
                len: 20,
                positions: None,
            }
        );
    }

    fn slice_ref(first: &str, last: &str, tag: u8) -> SliceRef {
        SliceRef {
            first_key: first.as_bytes().to_vec(),
            last_key: last.as_bytes().to_vec(),
            content_hash: ContentHash([tag; HASH_LEN]),
            tier: tag
                .is_multiple_of(2)
                .then_some(ContentHash([tag ^ 0xFF; HASH_LEN])),
            len: u64::from(tag) * 1000,
            index_end: 0,
        }
    }

    #[test]
    fn a_root_records_each_layers_ordinal_range_and_an_unranged_root_reads_none() {
        let root = Root {
            superfiles: vec![Uuid::from_u128(1), Uuid::from_u128(2)],
            id_mins: vec![7, 9],
            layers: vec![
                Layer {
                    base: 3,
                    ordinals: Some(3..4),
                    slices: vec![slice_ref("a", "b", 1)],
                },
                Layer {
                    base: 0,
                    ordinals: None,
                    slices: vec![slice_ref("c", "d", 3)],
                },
            ],
        };
        assert_eq!(Root::decode(&root.encode()).expect("decodes"), root);
        let unranged = Root::decode(&encode_unranged_root(&root)).expect("decodes");
        assert!(
            unranged
                .layers
                .iter()
                .all(|layer| layer.ordinals.is_none() && layer.base == 0),
            "a root from before ranges reads with none, its ordinals absolute"
        );
        assert_eq!(unranged.layers[0].slices, root.layers[0].slices);
    }

    #[test]
    fn a_root_records_each_slice_index_end_and_an_older_root_reads_as_zero() {
        // A root whose slice records a block index end, encoded at the current
        // version and at the one before.
        //  - the current version keeps the index end;
        //  - the one before reads it as zero (read the slice whole) and keeps
        //    every other field.
        // This test pins the root field that sizes a lookup's first read.
        let mut root = Root {
            superfiles: vec![Uuid::from_u128(1)],
            id_mins: vec![7],
            layers: vec![Layer {
                base: 0,
                ordinals: Some(0..1),
                slices: vec![SliceRef {
                    index_end: 640,
                    ..slice_ref("a", "b", 1)
                }],
            }],
        };
        assert_eq!(Root::decode(&root.encode()).expect("decodes"), root);
        let older = Root::decode(&encode_unindexed_root(&root)).expect("decodes");
        root.layers[0].slices[0].index_end = 0;
        assert_eq!(older, root);
    }

    #[test]
    fn a_root_records_each_slice_length_and_an_unsized_root_reads_as_zero() {
        let root = Root {
            superfiles: vec![Uuid::from_u128(1)],
            id_mins: vec![7],
            layers: vec![
                Layer {
                    base: 0,
                    ordinals: None,
                    slices: vec![slice_ref("a", "b", 1), slice_ref("c", "d", 2)],
                },
                Layer {
                    base: 0,
                    ordinals: None,
                    slices: vec![slice_ref("c", "d", 3)],
                },
            ],
        };
        let back = Root::decode(&root.encode()).expect("decodes");
        assert_eq!(back, root);
        let lens: Vec<u64> = back
            .layers
            .iter()
            .flat_map(|s| s.slices.iter().map(|r| r.len))
            .collect();
        assert_eq!(lens, vec![1000, 2000, 3000]);
        let without = Root::decode(&encode_unsized_root(&root)).expect("an unsized root decodes");
        let mut expect = root.clone();
        for r in expect.layers.iter_mut().flat_map(|s| s.slices.iter_mut()) {
            r.len = 0;
        }
        assert_eq!(
            without, expect,
            "lengths read as zero, everything else as written"
        );
    }

    #[test]
    fn root_round_trips_and_rejects_bad_version() {
        let root = Root {
            superfiles: vec![Uuid::from_u128(1), Uuid::from_u128(2)],
            id_mins: vec![10, -20],
            layers: vec![
                Layer {
                    base: 0,
                    ordinals: None,
                    slices: vec![slice_ref("a", "m", 1), slice_ref("n", "z", 2)],
                },
                Layer {
                    base: 0,
                    ordinals: None,
                    slices: vec![slice_ref("c", "d", 3)],
                },
            ],
        };
        let bytes = root.encode();
        assert_eq!(Root::decode(&bytes).expect("decode"), root);
        assert_eq!(Root::decode(&bytes).expect("decode").id_mins, vec![10, -20]);
        let mut wrong = bytes.clone();
        wrong[MAGIC_LEN] = 9;
        assert!(matches!(
            Root::decode(&wrong),
            Err(TermIndexError::UnsupportedVersion {
                what: "root",
                found: 9,
                expected: ROOT_FORMAT_VERSION
            })
        ));
        let mut magic = bytes.clone();
        magic[0] = b'X';
        assert!(
            matches!(Root::decode(&magic), Err(TermIndexError::Malformed(m)) if m.contains("bad magic"))
        );
        assert!(
            Root::decode(&bytes[..bytes.len() - 3]).is_err(),
            "truncated"
        );
        // The previous layout carried no smallest doc ids: a root written
        // by it names its version, and is refused on that alone.
        let mut previous = bytes.clone();
        previous[MAGIC_LEN..MAGIC_LEN + U32_LEN].copy_from_slice(&1u32.to_le_bytes());
        assert!(matches!(
            Root::decode(&previous),
            Err(TermIndexError::UnsupportedVersion { found: 1, .. })
        ));
        // The layout before this one keyed terms by column name; a root
        // written by it is refused the same way and the index rebuilt.
        let mut named = bytes.clone();
        named[MAGIC_LEN..MAGIC_LEN + U32_LEN].copy_from_slice(&2u32.to_le_bytes());
        assert!(matches!(
            Root::decode(&named),
            Err(TermIndexError::UnsupportedVersion { found: 2, .. })
        ));
        let mut trailing = bytes.clone();
        trailing.push(0);
        assert!(
            matches!(Root::decode(&trailing), Err(TermIndexError::Malformed(m)) if m.contains("trailing")),
            "bytes past the last layer are malformed, not ignored"
        );
    }

    /// A prefix with no upper bound (all `0xFF`) runs to the end of each
    /// layer: every slice from the first that can hold it onward.
    #[test]
    fn a_prefix_with_no_upper_bound_scans_to_the_end_of_each_layer() {
        let hi = |a: &[u8], b: &[u8], n: u8| SliceRef {
            first_key: a.to_vec(),
            last_key: b.to_vec(),
            content_hash: ContentHash([n; 32]),
            tier: None,
            len: 0,
            index_end: 0,
        };
        let root = Root {
            superfiles: vec![],
            id_mins: vec![],
            layers: vec![Layer {
                base: 0,
                ordinals: None,
                slices: vec![
                    slice_ref("a", "m", 1),
                    hi(&[0xFF, 0x01], &[0xFF, 0x05], 2),
                    hi(&[0xFF, 0x06], &[0xFF, 0xFF], 3),
                ],
            }],
        };
        let hashes: Vec<u8> = root
            .slices_for_prefix(&[0xFF])
            .map(|s| s.content_hash.0[0])
            .collect();
        assert_eq!(
            hashes,
            vec![2, 3],
            "from the first slice that can hold it to the end"
        );
    }

    #[test]
    fn root_routes_a_key_to_the_one_slice_per_layer_that_can_hold_it() {
        let root = Root {
            superfiles: vec![],
            id_mins: vec![],
            layers: vec![
                Layer {
                    base: 0,
                    ordinals: None,
                    slices: vec![slice_ref("a", "m", 1), slice_ref("n", "z", 2)],
                },
                Layer {
                    base: 0,
                    ordinals: None,
                    slices: vec![slice_ref("c", "d", 3)],
                },
            ],
        };
        let hits: Vec<u8> = root
            .slices_for_key(b"cat")
            .map(|s| s.content_hash.0[0])
            .collect();
        assert_eq!(hits, vec![1, 3]);
        let hits: Vec<u8> = root
            .slices_for_key(b"q")
            .map(|s| s.content_hash.0[0])
            .collect();
        assert_eq!(hits, vec![2]);
        // Between two slices' ranges: no slice can hold it.
        let hits: Vec<u8> = root
            .slices_for_key(b"mm")
            .map(|s| s.content_hash.0[0])
            .collect();
        assert!(hits.is_empty());
        // Below every slice.
        assert_eq!(root.slices_for_key(b"0").count(), 0);
    }

    #[test]
    fn root_routes_a_prefix_to_every_intersecting_slice() {
        let root = Root {
            superfiles: vec![],
            id_mins: vec![],
            layers: vec![Layer {
                base: 0,
                ordinals: None,
                slices: vec![
                    slice_ref("aa", "ab", 1),
                    slice_ref("ac", "b", 2),
                    slice_ref("ba", "c", 3),
                ],
            }],
        };
        let hits: Vec<u8> = root
            .slices_for_prefix(b"a")
            .map(|s| s.content_hash.0[0])
            .collect();
        assert_eq!(
            hits,
            vec![1, 2],
            "a prefix spans the slices whose ranges it touches"
        );
        let hits: Vec<u8> = root
            .slices_for_prefix(b"b")
            .map(|s| s.content_hash.0[0])
            .collect();
        assert_eq!(
            hits,
            vec![2, 3],
            "`b` sits at the end of slice 2 and the start of 3"
        );
        let hits: Vec<u8> = root
            .slices_for_prefix(b"z")
            .map(|s| s.content_hash.0[0])
            .collect();
        assert!(hits.is_empty());
    }

    fn build_slice(entries: &[(&str, &str, Vec<Posting>)]) -> Vec<u8> {
        let mut dict = TermDictBuilder::new();
        let mut postings = Vec::new();
        for (col, term, run) in entries {
            let at = postings.len() as u64;
            let len = push_checked_run(&mut postings, &encode_run(None, None, run));
            dict.insert(
                &make_key(col, term),
                DictEntry::Pfor {
                    metadata_offset: at,
                    postings_length: len as u32,
                    short: false,
                },
            );
        }
        encode_slice(&dict.finish(), &postings).0
    }

    #[test]
    fn slice_looks_up_terms_and_scans_prefixes() {
        let one = |sf: u32| {
            vec![Posting {
                superfile: sf,
                df: 3,
                bound: 1.0,
                tail: 1.0,
                location: Location::None,
            }]
        };
        let bytes = build_slice(&[
            ("body", "alpha", one(1)),
            ("body", "alphabet", one(2)),
            ("body", "beta", one(3)),
            ("title", "alpha", one(4)),
        ]);
        let slice = Slice::open(&bytes).expect("open");
        assert_eq!(
            slice.postings(&make_key("body", "alpha")).expect("ok"),
            Some(one(1))
        );
        assert_eq!(
            slice.postings(&make_key("body", "gamma")).expect("ok"),
            None
        );
        assert_eq!(
            slice.postings(&make_key("title", "beta")).expect("ok"),
            None,
            "column is part of the key"
        );
        let mut seen = Vec::new();
        slice
            .for_each_prefix(&make_key("body", "alph"), |key, run| {
                seen.push((key.to_vec(), run[0].superfile));
                true
            })
            .expect("scan");
        assert_eq!(
            seen,
            vec![
                (make_key("body", "alpha"), 1),
                (make_key("body", "alphabet"), 2)
            ]
        );
        let mut n = 0;
        slice
            .for_each_prefix(&make_key("body", ""), |_, _| {
                n += 1;
                n < 2
            })
            .expect("scan");
        assert_eq!(n, 2, "the visitor can stop the walk");
    }

    /// A root written by the layout before tiers decodes: its slices carry
    /// no tier object, and the length it named each with is dropped.
    #[test]
    fn a_root_of_the_layout_before_tiers_decodes_without_tier_objects() {
        let untiered = |a: &str, b: &str, n: u8| SliceRef {
            tier: None,
            ..slice_ref(a, b, n)
        };
        let root = Root {
            superfiles: vec![Uuid::from_u128(1), Uuid::from_u128(2)],
            id_mins: vec![10, -20],
            layers: vec![
                Layer {
                    base: 0,
                    ordinals: None,
                    slices: vec![untiered("a", "b", 1), untiered("c", "d", 2)],
                },
                Layer {
                    base: 0,
                    ordinals: None,
                    slices: vec![untiered("c", "d", 3)],
                },
            ],
        };
        let mut root = root;
        for (r, len) in root
            .layers
            .iter_mut()
            .flat_map(|s| s.slices.iter_mut())
            .zip([100u64, 200, 300])
        {
            r.len = len;
        }
        let legacy = encode_legacy_root(&root, &[100, 200, 300]);
        assert_eq!(
            u32::from_le_bytes(
                legacy[MAGIC_LEN..MAGIC_LEN + U32_LEN]
                    .try_into()
                    .expect("4")
            ),
            LEGACY_ROOT_FORMAT_VERSION
        );
        assert_eq!(Root::decode(&legacy).expect("decodes"), root);
        assert_ne!(
            legacy,
            root.encode(),
            "the current layout writes its own version"
        );
    }

    /// A slice written by the layout before tiers opens; its runs carry no
    /// tier and no tail, and are marked for what their bounds are: scores
    /// at the superfile's own idf, which become keys through that idf.
    #[test]
    fn a_slice_of_the_layout_before_tiers_opens_with_its_bounds_as_scores() {
        let key = make_key("body", "alpha");
        let bytes = encode_legacy_slice(&[(
            key.clone(),
            vec![
                (0, 5, 2.5, Location::None),
                (
                    3,
                    40,
                    1.25,
                    Location::Pfor {
                        offset: 77,
                        len: 9,
                        positions: None,
                    },
                ),
            ],
        )]);
        let slice = Slice::open(&bytes).expect("a legacy slice opens");
        let run = slice.run(&key).expect("run").expect("indexed");
        assert!(run.legacy_bound && run.tier.is_none());
        assert_eq!(run.postings.len(), 2);
        assert_eq!(
            (
                run.postings[0].superfile,
                run.postings[0].df,
                run.postings[0].bound
            ),
            (0, 5, 2.5)
        );
        assert_eq!(
            run.postings[1].location,
            Location::Pfor {
                offset: 77,
                len: 9,
                positions: None,
            }
        );
        assert!(
            run.postings.iter().all(|p| p.tail == f32::INFINITY),
            "no tail was stored: nothing below the bound is known"
        );
        assert!(slice.run(&make_key("body", "zzz")).expect("run").is_none());
        // The conversion main's ceilings made: score over the local idf.
        let local_idf = crate::superfile::fts::bm25::idf(100, 5);
        assert_eq!(legacy_bound_as_key(2.5, 5, 100), 2.5 / local_idf);
        assert_eq!(
            legacy_bound_as_key(2.5, 5, 0),
            f32::INFINITY,
            "with no document count the bound is unknown"
        );
        // The current layout's runs are not marked.
        let current = build_slice(&[("body", "alpha", vec![])]);
        let run = Slice::open(&current)
            .expect("open")
            .run(&key)
            .expect("run")
            .expect("indexed");
        assert!(!run.legacy_bound);
    }

    /// Terms in the ranged-lookup tests: enough for several dictionary blocks.
    const RANGED_TEST_TERMS: usize = 100;

    /// A checked slice of [`RANGED_TEST_TERMS`] terms, and their keys.
    fn ranged_slice() -> (Vec<u8>, Vec<Vec<u8>>) {
        let terms: Vec<String> = (0..RANGED_TEST_TERMS).map(|t| format!("t{t:03}")).collect();
        let entries: Vec<(&str, &str, Vec<Posting>)> = terms
            .iter()
            .map(|t| ("body", t.as_str(), sample_postings()))
            .collect();
        let keys = terms.iter().map(|t| make_key("body", t)).collect();
        (build_slice(&entries), keys)
    }

    /// The index a ranged lookup reads from `slice`: header, then block index
    /// and checks.
    fn ranged_index(slice: &[u8]) -> SliceIndex {
        let header = SliceHeader::decode(&slice[..SliceHeader::MAX_LEN]).expect("header");
        let range = header.index_range().expect("a checked slice");
        SliceIndex::open(&header, &slice[range.start as usize..range.end as usize]).expect("index")
    }

    fn at(slice: &[u8], range: Range<u64>) -> &[u8] {
        &slice[range.start as usize..range.end as usize]
    }

    #[test]
    fn a_checked_slice_answers_each_term_from_its_index_one_block_and_one_run() {
        // A checked slice read as a ranged lookup reads it: header and block
        // index, then one dictionary block and one run per term.
        //  - every term's run equals the whole-slice read's;
        //  - a term between two of its terms is absent.
        // This test pins a lookup that reads only those pieces.
        let (slice, keys) = ranged_slice();
        let whole = Slice::open(&slice).expect("whole");
        let index = ranged_index(&slice);
        let ranged = |key: &[u8]| -> Option<Run> {
            let (b, block) = index.block_for(key)?;
            let run = index
                .block(b, at(&slice, block))
                .expect("block")
                .run_range(key)
                .expect("entry")?;
            Some(index.decode_run(at(&slice, run)).expect("run"))
        };
        for key in &keys {
            let want = whole.run(key).expect("whole run").expect("present");
            assert_eq!(ranged(key).map(|r| r.postings), Some(want.postings));
        }
        assert!(
            ranged(&make_key("body", "t0505")).is_none(),
            "between two terms"
        );
    }

    #[test]
    fn a_checked_slice_refuses_a_corrupt_index_block_or_run() {
        // One byte flipped in each piece a ranged lookup reads.
        //  - a flipped block index, block or run is refused, never read as
        //    absent;
        //  - the whole-slice read refuses the flipped run too.
        // This test pins that a lookup never answers from bytes failing a check.
        let (slice, keys) = ranged_slice();
        let key = &keys[RANGED_TEST_TERMS / 2];
        let header = SliceHeader::decode(&slice).expect("header");
        let index = ranged_index(&slice);
        let (b, block) = index.block_for(key).expect("a block");
        let run = index
            .block(b, at(&slice, block.clone()))
            .expect("block")
            .run_range(key)
            .expect("entry")
            .expect("present");

        let range = header.index_range().expect("a checked slice");
        let mut bad = slice.clone();
        bad[range.start as usize] ^= 1;
        assert!(SliceIndex::open(&header, at(&bad, range)).is_err());

        let mut bad = slice.clone();
        bad[block.start as usize] ^= 1;
        assert!(index.block(b, at(&bad, block)).is_err());

        let mut bad = slice.clone();
        bad[run.start as usize] ^= 1;
        assert!(index.decode_run(at(&bad, run)).is_err());
        assert!(Slice::open(&bad).expect("whole").run(key).is_err());
    }

    #[test]
    fn each_blocks_runs_hold_the_runs_of_its_terms() {
        // Every term of a slice of several blocks, located through its block.
        //  - its run lies inside the span of runs its block's run starts give;
        //  - the spans tile the postings, the last ending where they end.
        // This test pins the span a lookup reads beside a block.
        let (slice, keys) = ranged_slice();
        let header = SliceHeader::decode(&slice).expect("header");
        let index = ranged_index(&slice);
        assert!(index.n_blocks > 1, "several blocks");
        for key in &keys {
            let (b, block) = index.block_for(key).expect("a block");
            let run = index
                .block(b, at(&slice, block))
                .expect("block")
                .run_range(key)
                .expect("entry")
                .expect("present");
            let span = index.block_runs(b).expect("run starts");
            assert!(
                span.start <= run.start && run.end <= span.end,
                "{span:?} holds {run:?}"
            );
        }
        let spans: Vec<Range<u64>> = (0..index.n_blocks)
            .map(|b| index.block_runs(b).expect("run starts"))
            .collect();
        assert_eq!(spans[0].start, header.postings.start);
        assert!(spans.windows(2).all(|pair| pair[0].end == pair[1].start));
        assert_eq!(spans[spans.len() - 1].end, header.postings.end);
        assert!(index.block_runs(index.n_blocks).is_none(), "past the index");
    }

    #[test]
    fn a_checked_slice_without_run_starts_still_answers_by_block_then_run() {
        // The same slice in the layout before run starts.
        //  - its index opens, and gives no span of runs for any block;
        //  - every term's run reads as the whole-slice read's.
        // This test pins that slices written before run starts still read.
        let (current, keys) = ranged_slice();
        let (slice, _) = slice_without_run_starts(&current);
        let whole = Slice::open(&slice).expect("whole");
        let index = ranged_index(&slice);
        assert!((0..index.n_blocks).all(|b| index.block_runs(b).is_none()));
        for key in &keys {
            let (b, block) = index.block_for(key).expect("a block");
            let run = index
                .block(b, at(&slice, block))
                .expect("block")
                .run_range(key)
                .expect("entry")
                .expect("present");
            let want = whole.run(key).expect("whole run").expect("present");
            assert_eq!(
                index.decode_run(at(&slice, run)).expect("run").postings,
                want.postings
            );
        }
    }

    #[test]
    fn a_slice_of_the_layout_before_positions_reads_as_before() {
        // A slice in the layout before positions locations, which the previous release writes:
        // run starts kept, every long-form location the plain kind.
        //  - its index opens and gives each block its span of runs;
        //  - every term's run reads by block then run as the whole-slice read's, with no
        //    positions on any location.
        // This test pins that indexes the previous release wrote still read.
        let terms: Vec<String> = (0..RANGED_TEST_TERMS).map(|t| format!("t{t:03}")).collect();
        let plain: Vec<Posting> = sample_postings()
            .into_iter()
            .map(|p| Posting {
                location: p.location.with_positions(None),
                ..p
            })
            .collect();
        let entries: Vec<(&str, &str, Vec<Posting>)> = terms
            .iter()
            .map(|t| ("body", t.as_str(), plain.clone()))
            .collect();
        let mut slice = build_slice(&entries);
        let version_at = SLICE_MAGIC.len();
        slice[version_at..version_at + U32_LEN]
            .copy_from_slice(&RUN_STARTS_SLICE_FORMAT_VERSION.to_le_bytes());
        let header = SliceHeader::decode(&slice).expect("header");
        assert_eq!(header.version, RUN_STARTS_SLICE_FORMAT_VERSION);
        let whole = Slice::open(&slice).expect("whole");
        let index = ranged_index(&slice);
        assert!((0..index.n_blocks).all(|b| index.block_runs(b).is_some()));
        for t in &terms {
            let key = make_key("body", t);
            let (b, block) = index.block_for(&key).expect("a block");
            let run = index
                .block(b, at(&slice, block))
                .expect("block")
                .run_range(&key)
                .expect("entry")
                .expect("present");
            let got = index.decode_run(at(&slice, run)).expect("run").postings;
            let want = whole.run(&key).expect("whole run").expect("present");
            assert_eq!(got, want.postings);
            assert_eq!(got, plain);
        }
    }

    #[test]
    fn a_slice_refuses_corrupt_run_starts() {
        // One byte flipped in a slice's run starts.
        //  - its index is refused, never read with spans that are wrong.
        // This test pins that a span a lookup reads comes from checked bytes.
        let (slice, _) = ranged_slice();
        let header = SliceHeader::decode(&slice).expect("header");
        let Dictionary::Checked {
            run_starts: Some(run_starts),
            ..
        } = &header.dictionary
        else {
            panic!("a slice with run starts");
        };
        let mut bad = slice.clone();
        bad[run_starts.start as usize] ^= 1;
        let range = header.index_range().expect("a checked slice");
        assert!(SliceIndex::open(&header, at(&bad, range)).is_err());
    }

    #[test]
    fn a_slice_of_the_layout_before_checks_reads_whole() {
        // A slice in the layout before checks: level heads, no crc32c.
        //  - its header has no block index range, so lookups read it whole;
        //  - the whole read answers its term.
        // This test pins that older slices still read after the layout change.
        let postings = sample_postings();
        let key = make_key("body", "alpha");
        let slice = encode_unchecked_slice(&[(key.clone(), postings.clone())]);
        assert!(
            SliceHeader::decode(&slice)
                .expect("header")
                .index_range()
                .is_none()
        );
        let found = Slice::open(&slice).expect("opens").run(&key).expect("run");
        assert_eq!(found.map(|r| r.postings), Some(postings));
    }

    #[test]
    fn a_slice_header_whose_regions_overflow_is_refused() {
        // A checked header naming a block index of u64::MAX bytes.
        //  - decode refuses it.
        // This test pins that a bad header cannot overflow the region offsets.
        let (mut slice, _) = ranged_slice();
        slice[MAGIC_LEN + U32_LEN..MAGIC_LEN + U32_LEN + U64_LEN]
            .copy_from_slice(&u64::MAX.to_le_bytes());
        assert!(SliceHeader::decode(&slice).is_err());
    }

    #[test]
    fn slice_rejects_unknown_version_loudly_not_as_absent() {
        let mut bytes = build_slice(&[("body", "alpha", vec![])]);
        bytes[MAGIC_LEN] = 9;
        assert!(matches!(
            Slice::open(&bytes),
            Err(TermIndexError::UnsupportedVersion {
                what: "slice",
                found: 9,
                expected: SLICE_FORMAT_VERSION
            })
        ));
    }
}

#[cfg(kani)]
mod proofs;
