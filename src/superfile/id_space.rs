// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! The three identifier spaces a superfile addresses its documents in,
//! as distinct types rather than three shapes of bare integer.
//!
//! A superfile numbers the same document three ways, and the numbers are
//! not interchangeable:
//!
//! * [`RowId`] — the document's position among the superfile's Parquet
//!   rows. Tombstones, the `_id` pages, the vector blob, row groups and
//!   any row set a SQL predicate pushes down are all expressed here.
//! * [`FtsDocId`] — the document's position inside the superfile's FTS
//!   blob. Postings, skip tables, the term dictionary and the
//!   doc-length arrays are all expressed here.
//! * [`StableId`] — the `_id` the user sees, minted once at ingest and
//!   carried unchanged through every compaction. The only one of the
//!   three that means anything outside the superfile that holds it.
//!
//! The two positional spaces were the same number for the whole life of
//! the format up to and including version 7: the FTS blob stored its
//! documents in arrival order, so blob position and row position were
//! equal and the distinction cost nothing to ignore. Version 8 lets a
//! compaction store the blob's documents in an order of its own, which
//! makes them different numbers for the same document, and a value that
//! crosses from one space to the other untranslated is not a crash but a
//! wrong answer: a search names rows nobody asked for.
//!
//! [`DocMap`] is the one translation between them, and the types make
//! the places that need it impossible to miss.

use std::{
    fmt::{self, Display, Formatter},
    sync::Arc,
};

use bytes::Bytes;
use roaring::RoaringBitmap;

/// A document's position among a superfile's Parquet rows.
///
/// This is the superfile's outward-facing numbering: what a tombstone
/// marks, what an `_id` page resolves, what a pushed-down row set names,
/// and what every search this crate exposes returns. Meaningful only
/// within the one superfile that holds the row.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct RowId(u32);

impl RowId {
    /// The row at position `n`.
    #[inline]
    pub const fn new(n: u32) -> Self {
        Self(n)
    }

    /// The position as a plain integer, for indexing and for the crate
    /// boundary where rows leave as numbers.
    #[inline]
    pub const fn get(self) -> u32 {
        self.0
    }
}

/// Which ids a superfile's set of documents is built in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SetSpace {
    /// Parquet rows, usable by any caller.
    Rows,
    /// Blob ids, the superfile's own text-index document numbers. Only its own index (its
    /// postings, its other columns' postings) can be checked against them, but they need no
    /// doc-id map: a count of them is a count of rows.
    BlobIds,
}

/// `rows` as a bitmap of their positions. A match hands its rows back ascending, so they append to
/// the bitmap's last chunk instead of each being searched for its place in it; rows that are not
/// strictly ascending (only a corrupt doc-id map, naming a row twice, gives them) are inserted one
/// by one.
pub(crate) fn row_bitmap(rows: &[RowId]) -> RoaringBitmap {
    bitmap_of(rows.iter().map(|row| row.get()))
}

/// [`row_bitmap`] for blob ids. A match walks postings in blob order, so `ids` come ascending.
pub(crate) fn blob_id_bitmap(ids: &[FtsDocId]) -> RoaringBitmap {
    bitmap_of(ids.iter().map(|id| id.get()))
}

/// A bitmap of `positions`. A dense set (at least one position in [`DENSE_WORDS_PER_POSITION`]
/// words up to its highest) is set in a word bitset and handed to the bitmap whole
/// ([`bitset_bitmap`]), which settles each chunk's form once; inserting millions of positions one
/// at a time rechecks the chunk's form at every insert, and was most of a grouped count's time. A
/// sparse set is appended in one pass when ascending, else inserted one by one.
fn bitmap_of(positions: impl ExactSizeIterator<Item = u32> + Clone) -> RoaringBitmap {
    let len = positions.len();
    if len >= DENSE_MIN_POSITIONS
        && let Some(highest) = positions.clone().max()
        && (highest as usize / u64::BITS as usize) < len * DENSE_WORDS_PER_POSITION
    {
        let mut words = vec![0u64; highest as usize / u64::BITS as usize + 1];
        for position in positions {
            words[(position / u64::BITS) as usize] |= 1u64 << (position % u64::BITS);
        }
        return bitset_bitmap(&words);
    }
    RoaringBitmap::from_sorted_iter(positions.clone()).unwrap_or_else(|_| positions.collect())
}

/// Fewest positions [`bitmap_of`] sets in a word bitset; fewer are appended.
const DENSE_MIN_POSITIONS: usize = 4_096;
/// Most bitset words per position [`bitmap_of`] sets in a bitset: one position in 256 bits.
const DENSE_WORDS_PER_POSITION: usize = 4;

/// The positions set in `words`, bit `i` of word `w` standing for position `64 * w + i`.
pub(crate) fn bitset_bitmap(words: &[u64]) -> RoaringBitmap {
    let bytes: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
    RoaringBitmap::from_lsb0_bytes(0, &bytes)
}

impl Display for RowId {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        Display::fmt(&self.0, f)
    }
}

/// Comparison against a plain number, for the assertions and literals
/// that name a row directly. It relates a row to an untyped integer,
/// never to a [`FtsDocId`]: the operations that actually confuse the two
/// spaces, indexing an array or probing a row set, still have to name
/// the conversion.
impl PartialEq<u32> for RowId {
    fn eq(&self, other: &u32) -> bool {
        self.0 == *other
    }
}

impl From<RowId> for u64 {
    fn from(r: RowId) -> Self {
        Self::from(r.0)
    }
}

/// A document's position inside a superfile's FTS blob.
///
/// This is the FTS kernel's internal numbering: the id a posting list
/// stores, a skip table seeks on, and a doc-length array is indexed by.
/// Equal to the document's [`RowId`] up to format version 7 and in any
/// blob written in arrival order; different once a compaction reorders
/// the blob. It must be translated through [`DocMap`] before it is used
/// against anything keyed by rows.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct FtsDocId(u32);

impl FtsDocId {
    /// The blob document at position `n`.
    #[inline]
    pub const fn new(n: u32) -> Self {
        Self(n)
    }

    /// The position as a plain integer, for indexing the blob's own
    /// arrays and for the kernels that walk in this space throughout.
    #[inline]
    pub const fn get(self) -> u32 {
        self.0
    }
}

impl Display for FtsDocId {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        Display::fmt(&self.0, f)
    }
}

/// Comparison against a plain number, as for [`RowId`].
impl PartialEq<u32> for FtsDocId {
    fn eq(&self, other: &u32) -> bool {
        self.0 == *other
    }
}

/// The `_id` a document carries for as long as it exists.
///
/// Minted once by the writer that ingested the row and never rewritten,
/// so it survives compaction, reordering and the move from one superfile
/// into another. Unlike [`RowId`] and [`FtsDocId`] it identifies a
/// document across the whole table rather than a position within one
/// file.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct StableId(i128);

impl StableId {
    /// The id with value `v`.
    #[inline]
    pub const fn new(v: i128) -> Self {
        Self(v)
    }

    /// The value as a plain integer, the form it is stored and compared
    /// in.
    #[inline]
    pub const fn get(self) -> i128 {
        self.0
    }
}

/// How a superfile's FTS blob numbers its documents relative to its
/// Parquet rows: the translation from [`FtsDocId`] to [`RowId`].
///
/// A blob written in arrival order needs no translation and carries
/// [`DocMap::Identity`], which costs nothing to consult. A blob a
/// compaction reordered carries [`DocMap::Permuted`], the row each blob
/// position stands for, in the bytes of the blob's doc-id map region.
///
/// Cloning is cheap either way — the permuted form is one reference-count
/// bump on the region — so every gate that needs to translate can hold
/// its own handle.
#[derive(Clone, Debug, Default)]
pub enum DocMap {
    /// Blob position and row are the same number, which is every blob
    /// below format version 8 and every version 8 blob written in
    /// arrival order.
    #[default]
    Identity,
    /// The row each blob position stands for, indexed by [`FtsDocId`],
    /// left in the bytes it was read from: four little-endian bytes per
    /// blob position.
    ///
    /// A blob read from a memory mapping gets its map for free this way.
    /// Decoding the region onto the heap would copy four bytes per
    /// document at every open, where they stay pinned for the life of
    /// the reader; held here they stay in the mapping, which the page
    /// cache can evict and reload without the reader's help.
    Permuted(Bytes),
}

/// Bytes per entry in a doc-id map region: one little-endian `u32` row.
const MAP_ENTRY_BYTES: usize = 4;

impl DocMap {
    /// The map `region`, a reordered blob's doc-id map bytes, describes,
    /// read straight out of those bytes. Entries past the last whole one
    /// are not addressable, so a region that is not a whole number of
    /// entries cannot be indexed into beyond them.
    #[inline]
    pub fn permuted(region: Bytes) -> Self {
        Self::Permuted(region)
    }

    /// Entries the map holds. Zero for the identity, which has no region.
    #[inline]
    fn len(&self) -> usize {
        match self {
            Self::Identity => 0,
            Self::Permuted(region) => region.len() / MAP_ENTRY_BYTES,
        }
    }

    /// The row `doc` stands for.
    ///
    /// A blob id past the end of a permuted map is a bug in the caller
    /// or a blob the CRC over the map region should already have
    /// rejected, so it trips an assertion where assertions run. In a
    /// release build it falls back to the identity instead of
    /// panicking, because a corrupt map should not take down a query.
    #[inline]
    pub fn row_of(&self, doc: FtsDocId) -> RowId {
        match self {
            Self::Identity => RowId(doc.get()),
            Self::Permuted(region) => {
                debug_assert!(
                    (doc.get() as usize) < self.len(),
                    "blob doc id {} is past the {} entries of this blob's map",
                    doc.get(),
                    self.len()
                );
                // An unaligned little-endian load, so the region is read where it
                // lies: no alignment demand on the blob and no byte order assumed
                // about the host.
                let at = (doc.get() as usize) * MAP_ENTRY_BYTES;
                region
                    .get(at..at + MAP_ENTRY_BYTES)
                    .and_then(|b| b.try_into().ok())
                    .map(|b| RowId(u32::from_le_bytes(b)))
                    .unwrap_or(RowId(doc.get()))
            }
        }
    }

    /// Whether the blob stores its documents in an order of its own, so
    /// that blob position and row are different numbers.
    #[inline]
    pub fn is_permuted(&self) -> bool {
        matches!(self, Self::Permuted(_))
    }
}

/// The rows a caller admits at all: a SQL `WHERE`'s candidate set,
/// resolved for one superfile.
///
/// A thin wrapper over the bitmap rather than the bitmap itself because
/// this set is the one thing that travels *into* an FTS kernel in row
/// space, while the kernel walks blob ids. Taking a [`RowId`] means a
/// blob id cannot reach [`Self::contains`] without going through
/// [`DocMap`] first — which is exactly the mistake that makes a scoped
/// search on a reordered blob match almost nothing.
///
/// Holding the `Arc` rather than the bitmap keeps the wrap free: the
/// set is resolved once per superfile and handed to a gate that outlives
/// the call, so wrapping must not copy it.
#[derive(Clone, Debug)]
pub struct RowSet(Arc<RoaringBitmap>);

impl RowSet {
    /// The set of the rows in `bitmap`, which is already in row space.
    #[inline]
    pub fn new(bitmap: Arc<RoaringBitmap>) -> Self {
        Self(bitmap)
    }

    /// Whether `row` is admitted.
    #[inline]
    pub fn contains(&self, row: RowId) -> bool {
        self.0.contains(row.get())
    }
}

/// The blob ids a pushed-down SQL `WHERE` admits in one superfile. A kernel checks the blob id it
/// walks directly, with no [`DocMap`].
/// [`RowSet`] is the same gate in rows.
#[derive(Clone, Debug)]
pub(crate) struct BlobIdSet(Arc<RoaringBitmap>);

impl BlobIdSet {
    /// Wraps `bitmap`, which must already hold blob ids, not rows.
    #[inline]
    pub fn new(bitmap: Arc<RoaringBitmap>) -> Self {
        Self(bitmap)
    }

    /// Whether `doc` is admitted.
    #[inline]
    pub fn contains(&self, doc: FtsDocId) -> bool {
        self.0.contains(doc.get())
    }
}

/// What a pushed-down SQL `WHERE` admits in one superfile, as rows or as blob ids.
#[derive(Clone, Debug)]
pub(crate) enum Admitted {
    /// Rows. A kernel turns each blob id into its row through the blob's [`DocMap`] to check it.
    Rows(Arc<RoaringBitmap>),
    /// Blob ids, when a ranked search's scope chooses them (`SupertableReader::rank_scope` says
    /// when). A kernel checks them directly and reads no map.
    BlobIds(Arc<RoaringBitmap>),
}

impl Admitted {
    /// How many documents it admits, the same count in either space.
    #[inline]
    pub fn len(&self) -> u64 {
        match self {
            Self::Rows(set) | Self::BlobIds(set) => set.len(),
        }
    }

    /// Whether it admits no document.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Rows ascending append; a row named twice, the one way a match's rows stop being strictly
    /// ascending, and rows out of order still make the same set.
    #[test]
    fn row_bitmap_holds_each_row_once_however_they_come() {
        let rows = |ids: &[u32]| ids.iter().map(|&id| RowId::new(id)).collect::<Vec<_>>();
        let want: RoaringBitmap = [1, 3, 7].into_iter().collect();
        assert_eq!(row_bitmap(&rows(&[1, 3, 7])), want);
        assert_eq!(row_bitmap(&rows(&[1, 3, 3, 7])), want);
        assert_eq!(row_bitmap(&rows(&[3, 1, 7])), want);
        assert!(row_bitmap(&[]).is_empty());
    }

    /// The identity map hands back the row a blob id already is.
    #[test]
    fn an_identity_map_translates_a_blob_id_to_the_same_row() {
        let map = DocMap::Identity;
        assert_eq!(map.row_of(FtsDocId::new(7)), RowId::new(7));
        assert!(!map.is_permuted());
    }

    /// A permuted map hands back the row its region recorded.
    #[test]
    fn a_permuted_map_translates_a_blob_id_to_its_recorded_row() {
        let mut region = Vec::new();
        for row in [2u32, 0, 1] {
            region.extend_from_slice(&row.to_le_bytes());
        }
        let map = DocMap::permuted(Bytes::from(region));
        assert_eq!(map.row_of(FtsDocId::new(0)), RowId::new(2));
        assert_eq!(map.row_of(FtsDocId::new(1)), RowId::new(0));
        assert_eq!(map.row_of(FtsDocId::new(2)), RowId::new(1));
        assert!(map.is_permuted());
    }

    /// The row set answers in row space.
    #[test]
    fn a_row_set_admits_exactly_the_rows_it_was_built_from() {
        let set = RowSet::new(Arc::new([1u32, 4].into_iter().collect()));
        assert!(set.contains(RowId::new(1)));
        assert!(set.contains(RowId::new(4)));
        assert!(!set.contains(RowId::new(2)));
    }

    proptest::proptest! {
        /// Positions dense and sparse, ascending, out of order and repeated: the bitmap built from
        /// them holds exactly the positions inserted one by one.
        #[test]
        fn a_bitmap_holds_exactly_its_positions(
            mut positions in proptest::collection::vec(0u32..200_000, 0..20_000),
            spread in 1u32..64,
            sort in proptest::bool::ANY,
        ) {
            for position in &mut positions {
                *position = position.saturating_mul(spread);
            }
            if sort {
                positions.sort_unstable();
            }
            let want: RoaringBitmap = positions.iter().copied().collect();
            let rows: Vec<RowId> = positions.iter().map(|&p| RowId::new(p)).collect();
            let ids: Vec<FtsDocId> = positions.iter().map(|&p| FtsDocId::new(p)).collect();
            proptest::prop_assert_eq!(row_bitmap(&rows), want.clone());
            proptest::prop_assert_eq!(blob_id_bitmap(&ids), want);
        }
    }

    /// A word bitset's set bits, across words and chunks, are the bitmap's positions.
    #[test]
    fn a_bitset_becomes_the_bitmap_of_its_set_bits() {
        let mut words = vec![0u64; 3_000];
        let set = [0u32, 1, 63, 64, 65_535, 65_536, 100_000, 191_999];
        for &position in &set {
            words[(position / 64) as usize] |= 1 << (position % 64);
        }
        assert_eq!(
            bitset_bitmap(&words),
            set.iter().copied().collect::<RoaringBitmap>()
        );
        assert!(bitset_bitmap(&[]).is_empty());
    }
}
