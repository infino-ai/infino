// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! The SQL scan's decoded columns, kept across statements.
//!
//! A table scan decompresses and decodes each row group's column chunks on
//! every statement, and on a column of numbers that decode is most of what a
//! filter or an aggregate over it costs. Superfiles are immutable, so one row
//! group's column reads to the same array for as long as the file lives, under
//! one schema generation. Keeping that array lets the next scan of the column
//! read it instead of the pages ([`CachedScanExec`]).
//!
//! One cache serves the process, bounded by `memory.decoded_column_cache_bytes`
//! (unset, a share of the process's SQL memory limit, or of the host's memory
//! without one) or, when the embedder sized it first, by
//! [`set_decoded_column_cache_bytes`];
//! the least recently used arrays leave first. At a size of `0` there is none,
//! and every scan decodes as it always has.
//!
//! A statement whose columns the cache neither keeps nor has seen read
//! reads through the Parquet scan, which prunes pages and stops early under a
//! `LIMIT`, and the scan notes the columns as seen when it runs
//! ([`ReadNote`]); the next statement reading them reads through the cache,
//! and keeps them.
//!
//! A column is kept the second time a scan decodes it, not the first: one
//! statement that reads a large table once, or a column no other statement
//! reads, leaves the columns statements keep reading in place. The cache
//! remembers each superfile's columns it has seen read, and each `WHERE` it
//! has seen checked, in small tables of their keys' fingerprints
//! ([`Seen`]).
//!
//! A scan that uses a few rows of a row group reads just those rows and keeps
//! nothing the first time, so one selective statement doesn't push out the
//! columns others read whole. The cache remembers that row group, and a
//! later scan of it decodes and keeps its columns.
//!
//! [`CachedScanExec`]: super::exec::cached_scan_exec::CachedScanExec

use std::{
    fmt,
    hash::{BuildHasher, Hash},
    sync::{
        Arc, OnceLock,
        atomic::{AtomicU64, Ordering},
    },
};

use arrow_array::ArrayRef;
use rustc_hash::FxBuildHasher;
use tracing::{debug, info};

use crate::{
    config::{self, DECODED_COLUMN_CACHE_LIMIT_PERCENT, FALLBACK_DECODED_COLUMN_CACHE_BYTES},
    memory::{memory_limit, percent_of, register_kept},
    supertable::{
        manifest::SuperfileUri,
        query::{
            predicate_matches::{BoundsKey, MatchKey, MatchedBounds, Matches, PredicateKey},
            scalar_cache::ByteLru,
        },
    },
};

/// One row group's column of one superfile, as a scan reads it.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) struct ColumnKey {
    pub(crate) uri: SuperfileUri,
    /// The schema generation the column was read under: a column's name,
    /// type and identity belong to it, so the array answers only for it.
    pub(crate) schema_id: u32,
    /// The table's name for the column.
    pub(crate) column: String,
    pub(crate) row_group: usize,
}

/// One column of one superfile, under one schema generation: what the cache
/// notes as seen read ([`ReadNote`]).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) struct FileColumnKey {
    pub(crate) uri: SuperfileUri,
    pub(crate) schema_id: u32,
    pub(crate) column: String,
}

impl FileColumnKey {
    /// The superfile's column `key` is a row group of.
    fn of(key: &ColumnKey) -> Self {
        Self {
            uri: key.uri,
            schema_id: key.schema_id,
            column: key.column.clone(),
        }
    }
}

/// A `WHERE` checked over a table's rows under one schema generation: what
/// the cache notes as seen checked ([`ReadNote`]). Two tables that share a
/// schema generation's number share these; a mix-up costs a choice of scan,
/// never an answer.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) struct WhereKey {
    pub(crate) schema_id: u32,
    pub(crate) predicate: PredicateKey,
}

/// One row group of one superfile, under one schema generation.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) struct RowGroupKey {
    pub(crate) uri: SuperfileUri,
    pub(crate) schema_id: u32,
    pub(crate) row_group: usize,
}

/// The rows `WHERE`s matched are kept within this fraction of the bytes the
/// decoded columns may take: a row group's rows take a bit each, where its
/// columns take bytes each.
const MATCHES_SHARE_DIVISOR: usize = 16;

/// Sort columns' bounds over the rows `WHERE`s matched are kept within this
/// fraction of the bytes the decoded columns may take: a few values per row
/// group.
const BOUNDS_SHARE_DIVISOR: usize = 256;

/// How many row groups the cache remembers as read in part; the least
/// recently read leave first.
const READ_IN_PART_REMEMBERED: usize = 1 << 16;

/// How many superfile columns' fingerprints the cache holds as seen read:
/// 4 MiB of them, more superfiles' columns than a workload reads.
const SEEN_COLUMNS_SLOTS: usize = 1 << 19;

/// How many `WHERE`s' fingerprints the cache holds as seen checked.
const SEEN_WHERES_SLOTS: usize = 1 << 16;

/// Keys seen once: each key's 64-bit fingerprint in a slot its fingerprint
/// picks. A key whose slot another key took since is forgotten, and seen
/// again the next time, so a collision costs a choice of scan or a decode,
/// never a wrong answer: the table decides only how to read and what to
/// keep, and a kept column is found by its whole key.
struct Seen {
    slots: Box<[AtomicU64]>,
}

impl Seen {
    fn new(slots: usize) -> Self {
        Self {
            slots: (0..slots).map(|_| AtomicU64::new(0)).collect(),
        }
    }

    /// `key`'s fingerprint, never 0 (which marks an empty slot), and its slot.
    fn slot(&self, key: &impl Hash) -> (u64, &AtomicU64) {
        let fingerprint = FxBuildHasher.hash_one(key) | 1;
        let slot = &self.slots[(fingerprint >> 1) as usize % self.slots.len()];
        (fingerprint, slot)
    }

    /// Note `key` as seen.
    fn note(&self, key: &impl Hash) {
        let (fingerprint, slot) = self.slot(key);
        slot.store(fingerprint, Ordering::Relaxed);
    }

    /// Whether `key` was seen before.
    fn seen(&self, key: &impl Hash) -> bool {
        let (fingerprint, slot) = self.slot(key);
        slot.load(Ordering::Relaxed) == fingerprint
    }
}

impl fmt::Debug for Seen {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Seen")
            .field("slots", &self.slots.len())
            .finish()
    }
}

/// Decoded row-group columns by [`ColumnKey`], bounded by their bytes, the
/// columns decoded once and not kept, and the row groups a scan read only
/// some rows of without keeping them.
#[derive(Debug)]
pub(crate) struct DecodedColumnCache {
    columns: Arc<ByteLru<ColumnKey, ArrayRef>>,
    /// Superfile columns a scan read ([`FileColumnKey`]).
    seen: Seen,
    /// `WHERE`s a scan checked ([`WhereKey`]).
    seen_wheres: Seen,
    /// Keeps a column the first time it is decoded, and reads every scan
    /// through the cache: for tests of the scan of kept columns that start
    /// from an empty cache, before any statement read their columns.
    eager: bool,
    /// Each counted as one byte against [`READ_IN_PART_REMEMBERED`].
    read_in_part: ByteLru<RowGroupKey, ()>,
    /// The rows each `WHERE` matched in each row group a scan checked it on,
    /// within a [`MATCHES_SHARE_DIVISOR`]th of the columns' bytes.
    matches: Arc<ByteLru<MatchKey, Matches>>,
    /// Each sort column's bounds over the rows a `WHERE` matched in a row
    /// group, within a [`BOUNDS_SHARE_DIVISOR`]th of the columns' bytes.
    bounds: Arc<ByteLru<BoundsKey, Arc<MatchedBounds>>>,
}

impl DecodedColumnCache {
    /// A cache keeping up to `max_bytes` of decoded columns.
    pub(crate) fn new(max_bytes: usize) -> Self {
        Self {
            columns: Arc::new(ByteLru::new(max_bytes)),
            seen: Seen::new(SEEN_COLUMNS_SLOTS),
            seen_wheres: Seen::new(SEEN_WHERES_SLOTS),
            eager: false,
            read_in_part: ByteLru::new(READ_IN_PART_REMEMBERED),
            matches: Arc::new(ByteLru::new(max_bytes / MATCHES_SHARE_DIVISOR)),
            bounds: Arc::new(ByteLru::new(max_bytes / BOUNDS_SHARE_DIVISOR)),
        }
    }

    /// A cache keeping up to `max_bytes`, a column the first time it is
    /// decoded, and reading every scan through it (see [`Self::eager`]).
    #[cfg(test)]
    pub(crate) fn eager(max_bytes: usize) -> Self {
        Self {
            eager: true,
            ..Self::new(max_bytes)
        }
    }

    /// The most bytes the kept columns may hold together.
    pub(crate) fn max_bytes(&self) -> usize {
        self.columns.max_bytes()
    }

    /// The column kept under `key`, marking it used.
    pub(crate) fn get(&self, key: &ColumnKey) -> Option<ArrayRef> {
        self.columns.get(key)
    }

    /// Keep `column`, which holds `bytes`, under `key`, when a scan read its
    /// superfile's column before or read its row group in part before: a
    /// column read the first time is only noted. Returns whether it was
    /// kept.
    pub(crate) fn insert(&self, key: ColumnKey, column: ArrayRef, bytes: usize) -> bool {
        let row_group = RowGroupKey {
            uri: key.uri,
            schema_id: key.schema_id,
            row_group: key.row_group,
        };
        let file_column = FileColumnKey::of(&key);
        let seen = self.seen.seen(&file_column);
        if !self.eager && !seen && !self.read_in_part_before(&row_group) {
            self.seen.note(&file_column);
            return false;
        }
        self.columns.insert(key, column, bytes);
        true
    }

    /// The rows a `WHERE` matched in a row group, as a scan kept them.
    pub(crate) fn matches(&self, key: &MatchKey) -> Option<Matches> {
        self.matches.get(key)
    }

    /// Keep the rows a `WHERE` matched in a row group.
    pub(crate) fn keep_matches(&self, key: MatchKey, matches: Matches) {
        let bytes = matches.bytes(&key);
        self.matches.insert(key, matches, bytes);
    }

    /// A column's bounds over the rows a `WHERE` matched in a row group.
    pub(crate) fn matched_bounds(&self, key: &BoundsKey) -> Option<Arc<MatchedBounds>> {
        self.bounds.get(key)
    }

    /// Keep a column's bounds over the rows a `WHERE` matched in a row group.
    pub(crate) fn keep_matched_bounds(&self, key: BoundsKey, bounds: MatchedBounds) {
        let bytes = bounds.bytes(&key);
        self.bounds.insert(key, Arc::new(bounds), bytes);
    }

    /// Whether a scan read the superfile's column under `key` before: a scan
    /// reading it again decodes and keeps it. Always, for an eager cache.
    pub(crate) fn seen_before(&self, key: &FileColumnKey) -> bool {
        self.eager || self.seen.seen(key)
    }

    /// Whether a scan checked the `WHERE` under `key` before. Always, for an
    /// eager cache.
    pub(crate) fn where_seen_before(&self, key: &WhereKey) -> bool {
        self.eager || self.seen_wheres.seen(key)
    }

    /// Whether the column under `key` is kept. Always, for an eager cache,
    /// which reads every scan through itself whatever it holds.
    pub(crate) fn kept(&self, key: &ColumnKey) -> bool {
        self.eager || self.columns.get(key).is_some()
    }

    /// Whether a scan read some rows of `row_group` before without keeping
    /// its columns.
    pub(crate) fn read_in_part_before(&self, row_group: &RowGroupKey) -> bool {
        self.read_in_part.get(row_group).is_some()
    }

    /// Remember that a scan read some rows of `row_group` without keeping
    /// its columns.
    pub(crate) fn note_read_in_part(&self, row_group: RowGroupKey) {
        self.read_in_part.insert(row_group, (), 1);
    }

    /// How many columns are kept.
    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.columns.len()
    }
}

/// The process's decoded-column cache: built once, by the first table
/// options the process makes ([`process_decoded_column_cache`]), and shared
/// by every table after it.
static PROCESS_CACHE: OnceLock<Option<Arc<DecodedColumnCache>>> = OnceLock::new();

/// A cache keeping up to `bytes`, `None` for `0`.
fn sized(bytes: u64) -> Option<Arc<DecodedColumnCache>> {
    (bytes > 0).then(|| {
        let cache = DecodedColumnCache::new(usize::try_from(bytes).unwrap_or(usize::MAX));
        register_kept(&cache.columns);
        register_kept(&cache.matches);
        register_kept(&cache.bounds);
        Arc::new(cache)
    })
}

/// Build `cell`'s cache at `bytes`; `false`, leaving it as it is, when it is
/// already built.
fn size_once(cell: &OnceLock<Option<Arc<DecodedColumnCache>>>, bytes: u64) -> bool {
    cell.set(sized(bytes)).is_ok()
}

/// The process's decoded-column cache, `None` when it keeps none. Sized by
/// [`set_decoded_column_cache_bytes`] when the embedder called it first, else
/// by `memory.decoded_column_cache_bytes`.
pub(crate) fn process_decoded_column_cache() -> Option<Arc<DecodedColumnCache>> {
    PROCESS_CACHE
        .get_or_init(|| {
            let configured = config::global().memory.decoded_column_cache_bytes;
            let bytes = configured.unwrap_or_else(|| {
                let derived = derived_bytes(memory_limit());
                info!(bytes = derived, "decoded-column cache sized from memory");
                derived
            });
            sized(PROCESS_CACHE_BYTES(bytes))
        })
        .clone()
}

/// The cache's size when the config leaves it unset:
/// [`DECODED_COLUMN_CACHE_LIMIT_PERCENT`] of `memory` (the process's SQL
/// memory limit, else the host's memory), and
/// [`FALLBACK_DECODED_COLUMN_CACHE_BYTES`] where neither is known.
fn derived_bytes(memory: Option<u64>) -> u64 {
    memory.map_or(FALLBACK_DECODED_COLUMN_CACHE_BYTES, |bytes| {
        percent_of(bytes, DECODED_COLUMN_CACHE_LIMIT_PERCENT)
    })
}

/// The process cache's size from the configured one. A crate's unit tests run
/// at once in one process: a cache they all read would carry one test's
/// columns into another's plans, so they keep none, and a test of the cache
/// brings its own.
#[cfg(not(test))]
const PROCESS_CACHE_BYTES: fn(u64) -> u64 = |configured| configured;
#[cfg(test)]
const PROCESS_CACHE_BYTES: fn(u64) -> u64 = |_| 0;

/// Size the process's decoded-column cache to `bytes` of decoded columns,
/// in place of the config's `memory.decoded_column_cache_bytes`; `0` keeps
/// none.
///
/// For an embedder that sizes the cache from its own settings. The cache is
/// built once, the first time the process makes a table's options, and
/// keeps its size for the life of the process. Any connection call that
/// touches a table makes them: creating, opening, querying or dropping one,
/// including a call that then fails. So call this right after startup,
/// before the first connection call that names a table.
/// Returns whether it took effect: `false`, changing nothing, once the cache
/// is built.
#[must_use = "the cache keeps the size it was built with when this returns false"]
pub fn set_decoded_column_cache_bytes(bytes: u64) -> bool {
    let took = size_once(&PROCESS_CACHE, bytes);
    if !took {
        debug!(
            bytes,
            "decoded-column cache already built; keeping its size"
        );
    }
    took
}

/// What a scan that reads without the cache notes in it when it runs, not
/// when it is planned: a statement planned and not run (`EXPLAIN`), or two
/// scans of one table in one statement, must not have the cache take columns
/// as read before any scan read them.
#[derive(Debug)]
pub(crate) struct ReadNote {
    cache: Arc<DecodedColumnCache>,
    /// The superfile columns the scan reads.
    columns: Vec<FileColumnKey>,
    /// The scan's `WHERE`, when it can be keyed.
    filter: Option<WhereKey>,
}

impl ReadNote {
    /// A note of `columns` and `filter` as read, in `cache`.
    pub(crate) fn new(
        cache: Arc<DecodedColumnCache>,
        columns: Vec<FileColumnKey>,
        filter: Option<WhereKey>,
    ) -> Self {
        Self {
            cache,
            columns,
            filter,
        }
    }

    /// Note the scan's columns and `WHERE` as read.
    pub(crate) fn note(&self) {
        for column in &self.columns {
            self.cache.seen.note(column);
        }
        if let Some(filter) = &self.filter {
            self.cache.seen_wheres.note(filter);
        }
    }
}

#[cfg(test)]
mod tests {
    use arrow_array::Int64Array;
    use arrow_schema::{DataType, Field, Schema};
    use datafusion::{
        common::ScalarValue,
        logical_expr::Operator,
        physical_expr::expressions::{binary, col, lit},
    };

    use super::*;
    use crate::supertable::query::predicate_matches::predicate_key;

    /// A gibibyte.
    const GIB: u64 = 1 << 30;
    /// The budget-bound test's cache holds this many columns' bytes.
    const BUDGET_COLUMNS: usize = 4;
    /// Row groups the budget-bound test's scan decodes: far past the budget.
    const SCANNED_ROW_GROUPS: usize = 32;

    /// The size a cell is built with.
    const FIRST_BYTES: u64 = 1 << 20;

    /// A larger size given once the cell is built.
    const LATER_BYTES: u64 = 1 << 30;

    #[test]
    fn size_once_sizes_an_unbuilt_cache_and_leaves_a_built_one() {
        let cell = OnceLock::new();
        assert!(size_once(&cell, FIRST_BYTES));
        assert_eq!(
            cell.get()
                .expect("built")
                .as_ref()
                .expect("sized")
                .max_bytes(),
            usize::try_from(FIRST_BYTES).expect("fits")
        );

        // Built: a second size changes nothing, larger, smaller or none.
        assert!(!size_once(&cell, LATER_BYTES));
        assert!(!size_once(&cell, 0));
        assert_eq!(
            cell.get()
                .expect("built")
                .as_ref()
                .expect("sized")
                .max_bytes(),
            usize::try_from(FIRST_BYTES).expect("fits")
        );
    }

    /// Rows of each test column.
    const TEST_ROWS: i64 = 1024;

    fn key(row_group: usize, column: &str) -> ColumnKey {
        ColumnKey {
            uri: SuperfileUri::new_v4(),
            schema_id: 0,
            column: column.to_string(),
            row_group,
        }
    }

    fn column() -> (ArrayRef, usize) {
        let array: ArrayRef = Arc::new(Int64Array::from_iter_values(0..TEST_ROWS));
        let bytes = array.get_array_memory_size();
        (array, bytes)
    }

    /// A column decoded once is only remembered; decoded again, it is kept.
    #[test]
    fn a_column_is_kept_on_its_second_decode() {
        let cache = DecodedColumnCache::new(usize::MAX);
        let key = key(0, "a");
        let (array, bytes) = column();
        assert!(
            !cache.insert(key.clone(), Arc::clone(&array), bytes),
            "first decode"
        );
        assert!(cache.get(&key).is_none());
        assert!(cache.insert(key.clone(), array, bytes), "second decode");
        assert!(cache.get(&key).is_some());
        // Another column of the same row group is a column of its own.
        let (other, bytes) = column();
        let other_key = ColumnKey {
            column: "b".to_string(),
            ..key
        };
        assert!(!cache.insert(other_key.clone(), other, bytes));
        // Another row group of a superfile column read before is kept the
        // first time it is decoded.
        let (later, bytes) = column();
        let later_key = ColumnKey {
            row_group: 1,
            column: "a".to_string(),
            ..other_key
        };
        assert!(cache.insert(later_key, later, bytes));
    }

    /// A scan that reads without the cache notes its columns and its `WHERE`
    /// only when it runs: the next decode of a noted column keeps it.
    #[test]
    fn a_read_note_takes_effect_when_noted() {
        let cache = Arc::new(DecodedColumnCache::new(usize::MAX));
        let key = key(0, "a");
        let file_column = FileColumnKey::of(&key);
        let schema = Schema::new(vec![Field::new("a", DataType::Int64, true)]);
        let predicate = binary(
            col("a", &schema).expect("column"),
            Operator::Gt,
            lit(ScalarValue::Int64(Some(1))),
            &schema,
        )
        .expect("a > 1");
        let filter = WhereKey {
            schema_id: 0,
            predicate: predicate_key(&predicate).expect("a key"),
        };
        let note = ReadNote::new(
            Arc::clone(&cache),
            vec![file_column.clone()],
            Some(filter.clone()),
        );
        assert!(!cache.seen_before(&file_column));
        assert!(!cache.where_seen_before(&filter));
        note.note();
        assert!(cache.seen_before(&file_column));
        assert!(cache.where_seen_before(&filter));
        let (array, bytes) = column();
        assert!(cache.insert(key, array, bytes), "kept on its first decode");
    }

    /// A row group a scan read in part before keeps its columns the first
    /// time a scan decodes them whole.
    #[test]
    fn a_row_group_read_in_part_keeps_its_columns_on_their_first_decode() {
        let cache = DecodedColumnCache::new(usize::MAX);
        let key = key(3, "a");
        cache.note_read_in_part(RowGroupKey {
            uri: key.uri,
            schema_id: key.schema_id,
            row_group: key.row_group,
        });
        let (array, bytes) = column();
        assert!(cache.insert(key.clone(), array, bytes));
        assert!(cache.get(&key).is_some());
    }

    /// Unset, the cache keeps a quarter of the memory it is sized from, and
    /// a fixed size where that is not known.
    #[test]
    fn an_unset_size_is_a_share_of_memory() {
        assert_eq!(derived_bytes(Some(8 * GIB)), 2 * GIB);
        assert_eq!(derived_bytes(None), FALLBACK_DECODED_COLUMN_CACHE_BYTES);
    }

    /// Columns past the budget push the least recently used out: what is
    /// kept stays within it, however much a scan decodes.
    #[test]
    fn a_scan_larger_than_the_budget_stays_within_it() {
        let (_, bytes) = column();
        let budget = bytes * BUDGET_COLUMNS;
        let cache = DecodedColumnCache::new(budget);
        for row_group in 0..SCANNED_ROW_GROUPS {
            let key = key(row_group, "a");
            for _ in 0..2 {
                let (array, bytes) = column();
                cache.insert(key.clone(), array, bytes);
            }
        }
        assert!(
            cache.len() <= BUDGET_COLUMNS,
            "kept {} columns",
            cache.len()
        );
        assert!(cache.columns.bytes() <= budget);
    }

    #[test]
    fn size_once_at_zero_keeps_no_cache() {
        let cell = OnceLock::new();
        assert!(size_once(&cell, 0));
        assert!(cell.get().expect("built").is_none());
        assert!(!size_once(&cell, FIRST_BYTES));
        assert!(cell.get().expect("built").is_none());
    }
}
