// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! A part's summaries section: every superfile's per-column scalar
//! statistics in one content-addressed object beside the part, read by
//! column on demand instead of decoded into every entry at open.
//!
//! A part holds its superfiles' identities, sizes, id ranges, partition
//! tags and offsets, which a handle must have resident. The per-column
//! statistics are the part's weight at thousands of columns, and a query
//! reads a handful of columns of them. So they live here, grouped by
//! Arrow type into a few record batches whose rows are (column,
//! superfile) pairs, with a directory from column to its rows. A handle
//! keeps the section's header and decodes a type group the first time a
//! query asks for a column in it, reading the group's bytes back from the
//! table's metadata disk cache, where the loader or the commit wrote the
//! section, or, with no cache, by range from the section's object in
//! storage, whose groups are read together on first use. Only a section
//! not yet stored (one a commit has encoded and not yet published, or one
//! of a table with no storage) keeps its bytes. So an open table, and one
//! a long ingest keeps committing to, costs each section's header, not its
//! bytes, which at thousands of columns over thousands of superfiles are
//! most of the manifest's weight. A bound read out of a group is a slice
//! of the group's arrays, never a buffer of its own.
//!
//! A decoded group is kept for the handle's next reads while the process's
//! memory is under the group line of the heap budget it counts against, that
//! of the table's disk cache when the section reads through one. Past it, a
//! group is decoded for the reads that hold it and freed when they let it go
//! (see [`GroupCells`]).
//!
//! Layout, little-endian:
//!
//! ```text
//! "ISUM" | u32 version | 16 bytes part id
//! u32 n_superfiles | u32 n_entries | u32 n_groups
//! n_superfiles x 16 bytes   superfile ids, in row order
//! n_entries x 16 bytes      the directory: u32 field id, u32 group,
//!                           u32 row start, u32 row count; by field id
//! n_groups x 16 bytes       each group's IPC stream: u64 offset, u64 length
//! the IPC streams
//! ```
//!
//! The part id is the part's own random id, so a rebuild of the same
//! superfiles never writes a section byte-identical to an earlier one: a
//! section's name is its content hash, a PUT of a name that exists is
//! skipped, and the earlier section may already be queued for deletion.
//! Version 1 sections, written before the id was carried, have no id
//! bytes and are read without the check.
//!
//! A group's batch has `column: UInt32`, `superfile: UInt32`, `min` and
//! `max` of the group's type, `null_count: UInt64`, and, where the type
//! has them, `sum` (the SUM result type), `hll: Binary` and
//! `value_counts: List<Struct<value, count: UInt64>>`. Every column but
//! the first two is nullable: a null bound is an all-null column, a null
//! count or sketch or table is one the superfile does not carry. A
//! superfile that lacks a column has no row for it. A column's rows sit
//! in one run per group, sorted by superfile; a column retyped between
//! superfiles has a run in each type's group.

#[cfg(test)]
use std::cell::Cell;
#[cfg(test)]
use std::ptr;
#[cfg(test)]
use std::sync::atomic::AtomicUsize;
use std::{
    cell::OnceCell,
    collections::{HashMap, hash_map::Entry},
    fmt,
    io::Cursor,
    ops::Deref,
    sync::{
        Arc, Mutex, MutexGuard, OnceLock, PoisonError, Weak,
        atomic::{AtomicBool, AtomicU8, Ordering},
    },
    time::{Duration, Instant},
};

use arc_swap::ArcSwap;
use arrow::{
    array::{ArrayData, MutableArrayData, make_array, make_comparator},
    buffer::{NullBuffer, OffsetBuffer},
    compute::{SortOptions, concat},
    ipc::{reader::StreamReader, writer::StreamWriter},
};
use arrow_array::{
    Array, ArrayRef, BinaryArray, ListArray, RecordBatch, StructArray, UInt32Array, UInt64Array,
    cast::AsArray, new_null_array, types::UInt64Type,
};
use arrow_schema::{DataType, Field, Fields, Schema};
use bytes::Bytes;
use datafusion::{logical_expr::type_coercion::binary::comparison_coercion, scalar::ScalarValue};
use futures::stream::{self, StreamExt};
use rustc_hash::FxHashMap;
use thiserror::Error;
use tokio_util::sync::CancellationToken;
use tracing::{debug, warn};
use uuid::Uuid;

use crate::{
    memory::stop::Stopped,
    runtime_bridge::bridge_sync_to_async_send,
    storage::StorageProvider,
    supertable::{
        manifest::{
            SuperfileEntry, column_hll,
            disk_cache::{CachePin, MetadataDiskCache},
            encoding::stats_ipc_options,
            hll::{HLL_REGISTERS, HllSketch},
            list::{ScalarStatsAgg, ScalarValueCounts, held_rows, value_order},
            part::{ContentHash, ContentHasher, PartId},
            summaries::slices::{
                BLOCK_BYTES, BlockReader, GroupLayout, SLICE_DIVISOR, SLICE_FLOOR_BYTES,
                SliceError, block_hashes,
            },
        },
        reader_cache::disk::{HeapBudget, HeapReservation, RunCharge},
        schema::FieldId,
    },
};

mod slices;

/// Storage directory of the sections, beside the parts.
pub const MANIFEST_SUMMARIES_DIR: &str = "manifest-summaries";

/// Where a section with content hash `hash` lives.
pub fn summaries_uri(hash: &ContentHash) -> String {
    format!("{MANIFEST_SUMMARIES_DIR}/summ-{}.bin", hash.to_hex())
}

#[cfg(test)]
thread_local! {
    /// How many times this thread asked a column's statistics for its value table's sketch
    /// ([`ColumnStats::values_sketch`]).
    pub(crate) static VALUES_SKETCH_CALLS: Cell<u64> = const { Cell::new(0) };
}

/// The first four bytes of a section.
const MAGIC: &[u8; 4] = b"ISUM";
/// The layout version this engine writes: the part id follows the version.
const VERSION: u32 = 2;
/// The first layout, without the part id; still read.
const VERSION_WITHOUT_PART_ID: u32 = 1;
/// Magic, the version, the part id and three `u32` counts.
pub(crate) const HEADER_BYTES: usize = MAGIC.len() + U32_BYTES + ID_BYTES + 3 * U32_BYTES;
/// Width of a little-endian `u32`.
const U32_BYTES: usize = 4;
/// Width of a little-endian `u64`.
const U64_BYTES: usize = 8;
/// A superfile id, or the part id, on the wire.
const ID_BYTES: usize = 16;
/// A directory entry: four `u32`s.
const DIRECTORY_ENTRY_BYTES: usize = 4 * U32_BYTES;
/// A group table entry: two `u64`s.
const GROUP_ENTRY_BYTES: usize = 2 * U64_BYTES;
/// The most bytes a group's variable-width array may address: Arrow's
/// 32-bit offsets. A group past it is refused as an error rather than
/// left to the array builders, which panic on the overflow.
const MAX_GROUP_OFFSET: usize = i32::MAX as usize;
/// Range reads of one section's groups from storage in flight at once: a
/// section with many type groups (decimals of many precisions and scales)
/// fetches them in waves this wide, not all at once.
const STORED_GROUP_READS_IN_FLIGHT: usize = 16;
/// How long a group whose read from storage failed reads as no statistics
/// before a per-row read tries storage again, so a section whose object is
/// unreachable costs one request per this span, not one per row read. A
/// query's preload of its columns' groups and a writer's readability check
/// try again at once.
const STORED_READ_RETRY_AFTER: Duration = Duration::from_secs(30);

/// The holders of a kept group no one else holds: its cell.
#[cfg(test)]
const CELL_ONLY: usize = 1;

/// The group batch's column names.
const COLUMN_FIELD: &str = "column";
const SUPERFILE_FIELD: &str = "superfile";
const MIN_FIELD: &str = "min";
const MAX_FIELD: &str = "max";
const NULL_COUNT_FIELD: &str = "null_count";
const SUM_FIELD: &str = "sum";
const HLL_FIELD: &str = "hll";
const VALUE_COUNTS_FIELD: &str = "value_counts";
/// The value-count struct's members and the list item's name.
const VALUE_FIELD: &str = "value";
const COUNT_FIELD: &str = "count";
const ITEM_FIELD: &str = "item";

/// A section's address: the content-addressed object a list entry names,
/// with its size, which counts toward the part's split cap beside the
/// part's own bytes (a commit re-encodes the latest part's section whole).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SummariesRef {
    pub uri: String,
    pub content_hash: ContentHash,
    pub size_bytes: u64,
}

/// Why a section could not be encoded or read.
#[derive(Debug, Clone, Error)]
pub enum SummariesError {
    #[error("summaries section truncated: needed {needed} bytes for {what}, had {had}")]
    Truncated {
        what: &'static str,
        needed: usize,
        had: usize,
    },
    #[error("summaries section does not start with its magic")]
    BadMagic,
    #[error("summaries section version {0} is newer than this engine reads")]
    Version(u32),
    #[error("summaries section is malformed: {0}")]
    Malformed(String),
    #[error("summaries section arrow: {0}")]
    Arrow(String),
    /// A group's bytes could not be read back from the metadata disk cache
    /// the section was parsed through: the file is gone, shorter than the
    /// group table says, or the range does not hash to what it held when
    /// the section was verified.
    #[error("summaries section bytes could not be read back from the metadata cache: {0}")]
    CacheRead(String),
    /// A group's bytes could not be read back from the section's object in
    /// storage, or the range read does not hash to what it held when the
    /// section was stored or verified.
    #[error("summaries section bytes could not be read back from storage: {0}")]
    StoredRead(String),
}

impl SummariesError {
    fn arrow(error: impl fmt::Display) -> Self {
        Self::Arrow(error.to_string())
    }
}

/// One run of a column's rows inside a group.
#[derive(Debug, Clone, Copy)]
struct DirectoryEntry {
    field: FieldId,
    group: u32,
    row_start: u32,
    row_count: u32,
}

/// One type group, decoded. The batch's `column` array is not kept: the
/// directory says which rows are a column's, and the array is on the
/// wire for a reader of the bytes alone.
struct Group {
    superfile: UInt32Array,
    min: ArrayRef,
    max: ArrayRef,
    null_count: UInt64Array,
    sum: Option<ArrayRef>,
    hll: Option<BinaryArray>,
    value_counts: Option<ListArray>,
    /// The sketches of the group's larger value tables, by row, each taken
    /// the first time it is asked for (see [`ColumnRow::values_sketch`]).
    values_sketches: Mutex<HashMap<usize, HllSketch>>,
    /// The budget a kept group counts against, which its kept sketches count
    /// against too: `None` until the group is kept or passes.
    budget: Option<&'static HeapBudget>,
    /// Whether each row's value table can be searched (see [`table_searchable`]), checked the first
    /// time an `=` or `IN` reads it: a byte per row, none when the group keeps no tables.
    searchable: Box<[AtomicU8]>,
    /// The bytes of a run read by slices that no budget keeps, reserved while a reader holds it.
    _reserved: Option<HeapReservation>,
    /// The group's bytes counted as decoded in its section's budget until it drops, kept or not.
    #[cfg(test)]
    _live: Option<LiveDecoded>,
}

/// Bytes of a decoded group counted in a test budget's decoded total until it drops (see
/// [`HeapBudget::peak_decoded_bytes`]).
#[cfg(test)]
struct LiveDecoded {
    budget: &'static HeapBudget,
    bytes: u64,
}

#[cfg(test)]
impl Drop for LiveDecoded {
    fn drop(&mut self) {
        self.budget.uncount_decoded(self.bytes);
    }
}

/// A row's table not yet checked, in [`Group::searchable`].
const TABLE_UNCHECKED: u8 = 0;
/// A row's table checked and searchable.
const TABLE_SEARCHABLE: u8 = 1;
/// A row's table checked and not searchable: it settles no literal.
const TABLE_UNSEARCHABLE: u8 = 2;

/// [`Group::searchable`] for a group of `rows`, every table unchecked.
fn unchecked_tables(value_counts: Option<&ListArray>, rows: usize) -> Box<[AtomicU8]> {
    let rows = if value_counts.is_some() { rows } else { 0 };
    (0..rows).map(|_| AtomicU8::new(TABLE_UNCHECKED)).collect()
}

impl Group {
    /// The `len` rows from `start`, copied into arrays of their own and
    /// counted against `budget`: a slice would keep the whole group's
    /// buffers alive. The caller checked the range against the group's rows.
    fn rows(&self, start: usize, len: usize, budget: &'static HeapBudget) -> Self {
        let value_counts = self
            .value_counts
            .as_ref()
            .map(|list| ListArray::from(copied(list, start, len)));
        let searchable = unchecked_tables(value_counts.as_ref(), len);
        Self {
            superfile: UInt32Array::from(copied(&self.superfile, start, len)),
            min: make_array(copied(&self.min, start, len)),
            max: make_array(copied(&self.max, start, len)),
            null_count: UInt64Array::from(copied(&self.null_count, start, len)),
            sum: self
                .sum
                .as_ref()
                .map(|sum| make_array(copied(sum, start, len))),
            hll: self
                .hll
                .as_ref()
                .map(|hll| BinaryArray::from(copied(hll, start, len))),
            value_counts,
            values_sketches: Mutex::default(),
            budget: Some(budget),
            searchable,
            _reserved: None,
            #[cfg(test)]
            _live: None,
        }
    }

    /// The bytes the group's arrays hold, each counted whole: the group's
    /// size only when no two arrays share a buffer, as in a copy.
    fn arrays_size(&self) -> usize {
        self.superfile.get_array_memory_size()
            + self.min.get_array_memory_size()
            + self.max.get_array_memory_size()
            + self.null_count.get_array_memory_size()
            + self
                .sum
                .as_ref()
                .map_or(0, |sum| sum.get_array_memory_size())
            + self
                .hll
                .as_ref()
                .map_or(0, |hll| hll.get_array_memory_size())
            + self
                .value_counts
                .as_ref()
                .map_or(0, |list| list.get_array_memory_size())
            + self.searchable.len()
    }
}

/// The `len` rows of `array` from `start`, in buffers of their own.
fn copied(array: &dyn Array, start: usize, len: usize) -> ArrayData {
    let data = array.to_data();
    let mut copy = MutableArrayData::new(vec![&data], false, len);
    copy.extend(0, start, start + len);
    copy.freeze()
}

/// A directory run's rows, copied out of a group decoded past the group
/// line ([`SummariesSection::keep_runs`]), counted in the budget's runs
/// total until the section drops.
struct KeptRun {
    rows: Group,
    _charge: RunCharge,
}

/// One slot per directory run for its kept rows, made on a section's first
/// kept run and counted with the runs, so a section that keeps none pays
/// one pointer.
struct RunSlots {
    slots: Box<[OnceLock<Box<KeptRun>>]>,
    _charge: RunCharge,
}

/// The fewest entries a value table holds for its sketch to be kept once
/// taken: its counts alone then take more than the sketch, so the kept
/// sketches never take more than the tables they stand for. A smaller
/// table is sketched each time; it hashes fewer values than this.
const SKETCH_KEPT_ENTRIES: usize = HLL_REGISTERS / size_of::<u64>() + 1;

/// One column's statistics for one superfile, read in place from the
/// decoded group: each accessor reads the one array it needs. The value
/// table alone is built on request, since building it converts every
/// value; an `=` or `IN` reads it to skip a file ([`ColumnStats::literal_count`]).
#[derive(Clone)]
pub struct ColumnRow<'a> {
    group: GroupRef<'a>,
    index: usize,
}

/// The decoded group a row reads.
#[derive(Clone)]
enum GroupRef<'a> {
    /// Kept in its section, as a group or a run copied out of one, for the
    /// section's life.
    Kept(&'a Group),
    /// Decoded past the group line, so not kept: held by the row, and freed
    /// when the last holder lets it go.
    Passing(Arc<Group>),
}

impl Deref for GroupRef<'_> {
    type Target = Group;

    fn deref(&self) -> &Group {
        match self {
            Self::Kept(group) => group,
            Self::Passing(group) => group,
        }
    }
}

impl ColumnRow<'_> {
    /// The lower bound as a one-row array; null when the column is null
    /// throughout the superfile.
    pub fn min(&self) -> ArrayRef {
        self.group.min.slice(self.index, 1)
    }

    /// The upper bound as a one-row array.
    pub fn max(&self) -> ArrayRef {
        self.group.max.slice(self.index, 1)
    }

    /// Both bounds as values, when they convert.
    pub fn min_max_values(&self) -> Option<(ScalarValue, ScalarValue)> {
        let min = ScalarValue::try_from_array(&self.group.min, self.index).ok()?;
        let max = ScalarValue::try_from_array(&self.group.max, self.index).ok()?;
        Some((min, max))
    }

    /// Whether the column had no non-null value in the superfile.
    pub fn all_null(&self) -> bool {
        self.group.min.is_null(self.index)
    }

    /// The null count, when the superfile carries it.
    pub fn null_count(&self) -> Option<u64> {
        self.group
            .null_count
            .is_valid(self.index)
            .then(|| self.group.null_count.value(self.index))
    }

    /// The exact sum as a one-row array, when the superfile carries it.
    pub fn sum(&self) -> Option<ArrayRef> {
        self.group
            .sum
            .as_ref()
            .filter(|sum| sum.is_valid(self.index))
            .map(|sum| sum.slice(self.index, 1))
    }

    /// The distinct-count sketch's bytes, borrowed, when the superfile
    /// carries one.
    pub fn sketch(&self) -> Option<&[u8]> {
        self.group
            .hll
            .as_ref()
            .filter(|hll| hll.is_valid(self.index))
            .map(|hll| hll.value(self.index))
    }

    /// The sketch of the exact value table's values, hashed as the column
    /// sketch hashes them, when the superfile carries a table: the
    /// distinct estimate of a column counted exactly, taken from the
    /// table's value array without converting a value.
    ///
    /// The planner asks for it on every statement that reads the column's
    /// statistics, once per superfile, so the sketch of a table of
    /// [`SKETCH_KEPT_ENTRIES`] or more is taken once and kept with the
    /// group: hashing a table of hundreds of values on every statement
    /// costs more than reading a stored sketch.
    pub fn values_sketch(&self) -> Option<HllSketch> {
        let list = self.group.value_counts.as_ref()?;
        if !list.is_valid(self.index) {
            return None;
        }
        let kept = list.value_length(self.index) as usize >= SKETCH_KEPT_ENTRIES;
        if kept && let Some(sketch) = self.kept_values_sketches().get(&self.index) {
            return Some(sketch.clone());
        }
        let item = list.value(self.index);
        let item = item.as_any().downcast_ref::<StructArray>()?;
        let sketch = column_hll(&[Arc::clone(item.column(0))])?;
        // Kept as the group is: not past the group line, and counted.
        if kept
            && self
                .group
                .budget
                .is_none_or(|budget| budget.keeps_group(HLL_REGISTERS as u64))
        {
            self.kept_values_sketches()
                .insert(self.index, sketch.clone());
        }
        Some(sketch)
    }

    /// The group's kept table sketches. A sketch is only ever added, the
    /// same one whoever takes it, so one left by a panicking reader is
    /// still good.
    fn kept_values_sketches(&self) -> std::sync::MutexGuard<'_, HashMap<usize, HllSketch>> {
        self.group
            .values_sketches
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }

    /// The exact value table as it sits in the section: one list item, a
    /// struct of values and counts, when the superfile carries a table.
    /// What a re-encode of this row carries over, bytes for bytes, in
    /// place of a rebuild.
    fn value_table_array(&self) -> Option<ArrayRef> {
        self.group
            .value_counts
            .as_ref()
            .filter(|list| list.is_valid(self.index))
            .map(|list| list.value(self.index))
    }

    /// The exact value table, built from its row, when the superfile
    /// carries one.
    pub(crate) fn value_counts(&self) -> Option<ScalarValueCounts> {
        self.value_table_array()
            .and_then(|item| value_counts_of(&item))
    }

    /// The rows the value table counts for `literals`, searched where it sits in the section (see
    /// [`ColumnStats::literal_count`]).
    fn literal_count(&self, literals: &ExactLiterals) -> Option<u64> {
        let list = self.group.value_counts.as_ref()?;
        if !list.is_valid(self.index) {
            return None;
        }
        let [values, counts] = list.values().as_struct_opt()?.columns() else {
            return None;
        };
        let counts = counts.as_primitive_opt::<UInt64Type>()?;
        if values.data_type() != &literals.column_type {
            return None;
        }
        let start = list.value_offsets()[self.index] as usize;
        let len = list.value_length(self.index) as usize;
        // Two readers may both check an unchecked table; they store the same answer.
        let checked = self.group.searchable.get(self.index)?;
        let searchable = match checked.load(Ordering::Relaxed) {
            TABLE_UNCHECKED => {
                let searchable = table_searchable(values, counts, start, len);
                let state = if searchable {
                    TABLE_SEARCHABLE
                } else {
                    TABLE_UNSEARCHABLE
                };
                checked.store(state, Ordering::Relaxed);
                searchable
            }
            state => state == TABLE_SEARCHABLE,
        };
        if !searchable {
            return None;
        }
        let order = make_comparator(values, &literals.array, SortOptions::default()).ok()?;
        held_rows(
            len,
            literals.values.len(),
            |entry, value| order(start + entry, value),
            |entry| counts.value(start + entry),
        )
    }

    /// Every statistic, in the decoded shape.
    pub fn stats(&self) -> ScalarStatsAgg {
        ScalarStatsAgg {
            min: self.min(),
            max: self.max(),
            null_count: self.null_count(),
            sum: self.sum(),
            hll: self.sketch().map(<[u8]>::to_vec),
            value_counts: self.value_counts(),
        }
    }
}

/// Whether the value table at `start..start + len` of a section's `values` and `counts` can be
/// searched: not empty, its values distinct, sorted and not null, its counts neither null nor zero.
/// A file's own table always is; one that is not, from a foreign or damaged section, skips nothing.
fn table_searchable(values: &ArrayRef, counts: &UInt64Array, start: usize, len: usize) -> bool {
    let Ok(order) = make_comparator(values, values, SortOptions::default()) else {
        return false;
    };
    let rows = start..start + len;
    len > 0
        && rows
            .clone()
            .all(|at| values.is_valid(at) && counts.is_valid(at) && counts.value(at) != 0)
        && rows.skip(1).all(|at| order(at - 1, at).is_lt())
}

/// `=` and `IN` literals cast once to a column's type, sorted and distinct: built per statement,
/// read per file by [`ColumnStats::literal_count`].
pub(crate) struct ExactLiterals {
    /// The literals in [`value_order`], distinct, for a decoded table's search
    /// ([`ScalarValueCounts::rows_holding`]).
    values: Vec<ScalarValue>,
    /// The same literals as an array of the column's type, for a section's table, searched where it
    /// sits ([`ColumnRow::literal_count`]).
    array: ArrayRef,
    column_type: DataType,
}

impl ExactLiterals {
    /// `None` for a float column (`=` on floats is not value identity: `-0.0` and `0.0`, `NaN`),
    /// when SQL would compare a literal by casting the column (a number against a string column),
    /// when no literal is left after dropping nulls, which `=` never matches, or when arrow orders
    /// the literals otherwise than [`value_order`].
    pub(crate) fn new(literals: &[ScalarValue], column_type: &DataType) -> Option<Self> {
        if column_type.is_floating() {
            return None;
        }
        let mut values = Vec::with_capacity(literals.len());
        for literal in literals {
            if !compares_as_column(column_type, &literal.data_type()) {
                return None;
            }
            let cast = literal.cast_to(column_type).ok()?;
            if !cast.is_null() {
                values.push(cast);
            }
        }
        if values.is_empty() {
            return None;
        }
        values.sort_by(value_order);
        values.dedup();
        let array = ScalarValue::iter_to_array(values.iter().cloned()).ok()?;
        // A section's table is searched in arrow's order, so the literals must sort the same way.
        let order = make_comparator(&array, &array, SortOptions::default()).ok()?;
        if !(1..array.len()).all(|at| order(at - 1, at).is_lt()) {
            return None;
        }
        Some(Self {
            values,
            array,
            column_type: column_type.clone(),
        })
    }

    /// How many distinct values are asked for.
    pub(crate) fn distinct_count(&self) -> usize {
        self.values.len()
    }
}

/// Whether SQL compares `literal_type` with a `column_type` column as the column's own value.
/// String literals arrive as `Utf8View`, and every string type compares by its bytes.
fn compares_as_column(column_type: &DataType, literal_type: &DataType) -> bool {
    match comparison_coercion(column_type, literal_type) {
        Some(common) if &common == column_type => true,
        Some(common) => common.is_string() && column_type.is_string(),
        None => false,
    }
}

/// One column's statistics for one superfile, wherever they live, read
/// one statistic at a time. Decoded statistics are borrowed; a section's
/// are read from the decoded group's arrays. Only [`Self::value_counts`]
/// builds anything, so the pruner, the planner's statistics and the
/// rollup fold, which read bounds, counts, sums and sketches, cost one
/// array read each per superfile and column. An `=` or `IN` searches a
/// section's value table where it sits ([`Self::literal_count`]).
#[derive(Clone)]
pub enum ColumnStats<'a> {
    Inline(&'a ScalarStatsAgg),
    Section(ColumnRow<'a>),
}

impl ColumnStats<'_> {
    /// The lower bound as a one-row array; null when the column is null
    /// throughout the superfile.
    pub fn min(&self) -> ArrayRef {
        match self {
            Self::Inline(agg) => Arc::clone(&agg.min),
            Self::Section(row) => row.min(),
        }
    }

    /// The upper bound as a one-row array.
    pub fn max(&self) -> ArrayRef {
        match self {
            Self::Inline(agg) => Arc::clone(&agg.max),
            Self::Section(row) => row.max(),
        }
    }

    /// Both bounds as values, when they convert.
    pub fn min_max_values(&self) -> Option<(ScalarValue, ScalarValue)> {
        match self {
            Self::Inline(agg) => {
                let min = ScalarValue::try_from_array(agg.min.as_ref(), 0).ok()?;
                let max = ScalarValue::try_from_array(agg.max.as_ref(), 0).ok()?;
                Some((min, max))
            }
            Self::Section(row) => row.min_max_values(),
        }
    }

    /// Whether the column had no non-null value in the superfile.
    pub fn all_null(&self) -> bool {
        match self {
            Self::Inline(agg) => agg.all_null(),
            Self::Section(row) => row.all_null(),
        }
    }

    /// The null count, when the superfile carries it.
    pub fn null_count(&self) -> Option<u64> {
        match self {
            Self::Inline(agg) => agg.null_count,
            Self::Section(row) => row.null_count(),
        }
    }

    /// The exact sum as a one-row array, when the superfile carries it.
    pub fn sum(&self) -> Option<ArrayRef> {
        match self {
            Self::Inline(agg) => agg.sum.clone(),
            Self::Section(row) => row.sum(),
        }
    }

    /// The distinct-count sketch's bytes, when the superfile carries one.
    pub fn sketch(&self) -> Option<&[u8]> {
        match self {
            Self::Inline(agg) => agg.hll.as_deref(),
            Self::Section(row) => row.sketch(),
        }
    }

    /// The sketch that stands in for the exact value table of a column
    /// counted exactly, when the superfile carries a table: the table's
    /// values hashed as the column sketch hashes them, so a table's
    /// estimate and a sketch's merge into one.
    pub fn values_sketch(&self) -> Option<HllSketch> {
        #[cfg(test)]
        VALUES_SKETCH_CALLS.with(|calls| calls.set(calls.get() + 1));
        match self {
            Self::Inline(agg) => agg.value_counts.as_ref().and_then(table_sketch),
            Self::Section(row) => row.values_sketch(),
        }
    }

    /// Whether the superfile carries an exact value table for the column.
    pub(crate) fn has_value_table(&self) -> bool {
        match self {
            Self::Inline(agg) => agg.value_counts.is_some(),
            Self::Section(row) => row.value_table_array().is_some(),
        }
    }

    /// The exact value table as a struct array of values and counts, for
    /// the encoder: a section's row is carried over as it is, a decoded
    /// table is built into one. `None` when the superfile carries no table,
    /// or its values are not of `data_type`.
    fn value_table_array(&self, data_type: &DataType) -> Option<ArrayRef> {
        let item = match self {
            Self::Inline(agg) => {
                let table = agg.value_counts.as_ref()?;
                let values = ScalarValue::iter_to_array(
                    table.entries().iter().map(|(value, _)| value.clone()),
                )
                .ok()?;
                let counts: ArrayRef = Arc::new(UInt64Array::from_iter_values(
                    table.entries().iter().map(|(_, n)| *n),
                ));
                let item =
                    StructArray::try_new(value_table_fields(data_type), vec![values, counts], None)
                        .ok()?;
                Arc::new(item) as ArrayRef
            }
            Self::Section(row) => row.value_table_array()?,
        };
        let fields = match item.data_type() {
            DataType::Struct(fields) => fields,
            _ => return None,
        };
        (fields.len() == 2 && fields[0].data_type() == data_type).then_some(item)
    }

    /// The exact value table, when the superfile carries one.
    pub(crate) fn value_counts(&self) -> Option<ScalarValueCounts> {
        match self {
            Self::Inline(agg) => agg.value_counts.clone(),
            Self::Section(row) => row.value_counts(),
        }
    }

    /// The rows the exact value table counts for `literals`; `None` when the file has no table, its
    /// table is in another type, a stored table is malformed (empty, out of order, a null or zero
    /// count), or the counts sum past u64. An in-memory table is checked once, when it is built; a
    /// stored one the first time it is read.
    pub(crate) fn literal_count(&self, literals: &ExactLiterals) -> Option<u64> {
        match self {
            Self::Inline(agg) => agg.value_counts.as_ref()?.rows_holding(&literals.values),
            Self::Section(row) => row.literal_count(literals),
        }
    }

    /// How many values the exact value table holds, read without building
    /// it; `None` when the superfile carries no table.
    pub(crate) fn value_table_len(&self) -> Option<usize> {
        match self {
            Self::Inline(agg) => agg.value_counts.as_ref().map(|t| t.entries().len()),
            Self::Section(row) => row.value_table_array().map(|table| table.len()),
        }
    }

    /// Every statistic, in the decoded shape.
    pub fn stats(&self) -> ScalarStatsAgg {
        match self {
            Self::Inline(agg) => (*agg).clone(),
            Self::Section(row) => row.stats(),
        }
    }

    /// What the planner's statistics fold reads of the column, copied out, so it outlives the
    /// group it was read from. `None` when a bound doesn't copy out whole: a nested value is a
    /// slice that would keep the group's arrays alive.
    pub(crate) fn slim(&self) -> Option<SlimColumnStats> {
        let min_max = self.min_max_values();
        if min_max
            .as_ref()
            .is_some_and(|(min, max)| !owns_its_value(min) || !owns_its_value(max))
        {
            return None;
        }
        let sum = self
            .sum()
            .map(|sum| make_array(copied(sum.as_ref(), 0, sum.len())));
        let sketch = self.sketch().map(Box::<[u8]>::from);
        let values_sketch = match sketch {
            Some(_) => None,
            None => self.values_sketch(),
        };
        Some(SlimColumnStats {
            min_max,
            null_count: self.null_count(),
            sum,
            sketch,
            values_sketch,
            all_null: self.all_null(),
        })
    }
}

/// Whether `value` holds its data itself rather than a slice of an array.
fn owns_its_value(value: &ScalarValue) -> bool {
    match value {
        ScalarValue::Dictionary(_, inner) => owns_its_value(inner),
        other => !other.data_type().is_nested(),
    }
}

/// One column's statistics for one superfile as the planner folds them, owned: bounds, null
/// count, sum and the distinct-count sketch, with nothing borrowed from a decoded group.
#[derive(Clone, Debug)]
pub(crate) struct SlimColumnStats {
    min_max: Option<(ScalarValue, ScalarValue)>,
    null_count: Option<u64>,
    sum: Option<ArrayRef>,
    sketch: Option<Box<[u8]>>,
    values_sketch: Option<HllSketch>,
    all_null: bool,
}

impl SlimColumnStats {
    /// The bytes it holds.
    pub(crate) fn size(&self) -> usize {
        size_of::<Self>()
            + self
                .min_max
                .as_ref()
                .map_or(0, |(min, max)| min.size() + max.size())
            + self
                .sum
                .as_ref()
                .map_or(0, |sum| sum.get_array_memory_size())
            + self.sketch.as_ref().map_or(0, |sketch| sketch.len())
            + self.values_sketch.as_ref().map_or(0, |_| HLL_REGISTERS)
    }
}

/// The statistics a fold of one column across superfiles reads of each superfile, from a
/// decoded group or from a copy of them.
pub(crate) trait FoldedStats {
    fn min_max_values(&self) -> Option<(ScalarValue, ScalarValue)>;
    fn null_count(&self) -> Option<u64>;
    fn sum(&self) -> Option<ArrayRef>;
    fn sketch(&self) -> Option<&[u8]>;
    fn values_sketch(&self) -> Option<HllSketch>;
    fn all_null(&self) -> bool;
}

impl FoldedStats for ColumnStats<'_> {
    fn min_max_values(&self) -> Option<(ScalarValue, ScalarValue)> {
        ColumnStats::min_max_values(self)
    }

    fn null_count(&self) -> Option<u64> {
        ColumnStats::null_count(self)
    }

    fn sum(&self) -> Option<ArrayRef> {
        ColumnStats::sum(self)
    }

    fn sketch(&self) -> Option<&[u8]> {
        ColumnStats::sketch(self)
    }

    fn values_sketch(&self) -> Option<HllSketch> {
        ColumnStats::values_sketch(self)
    }

    fn all_null(&self) -> bool {
        ColumnStats::all_null(self)
    }
}

impl FoldedStats for SlimColumnStats {
    fn min_max_values(&self) -> Option<(ScalarValue, ScalarValue)> {
        self.min_max.clone()
    }

    fn null_count(&self) -> Option<u64> {
        self.null_count
    }

    fn sum(&self) -> Option<ArrayRef> {
        self.sum.clone()
    }

    fn sketch(&self) -> Option<&[u8]> {
        self.sketch.as_deref()
    }

    fn values_sketch(&self) -> Option<HllSketch> {
        self.values_sketch.clone()
    }

    fn all_null(&self) -> bool {
        self.all_null
    }
}

/// The sketch of an exact value table's values, hashed as the column
/// sketch hashes them: `None` for a value type the sketch does not cover.
pub(crate) fn table_sketch(table: &ScalarValueCounts) -> Option<HllSketch> {
    let values =
        ScalarValue::iter_to_array(table.entries().iter().map(|(value, _)| value.clone())).ok()?;
    column_hll(&[values])
}

/// The struct fields of a value table item: the values, of the group's
/// type, and their counts.
fn value_table_fields(data_type: &DataType) -> Fields {
    Fields::from(vec![
        Field::new(VALUE_FIELD, data_type.clone(), false),
        Field::new(COUNT_FIELD, DataType::UInt64, false),
    ])
}

/// The exact value table stored as one list item: a struct of values and
/// counts. `None` when the item does not decode as one.
fn value_counts_of(item: &ArrayRef) -> Option<ScalarValueCounts> {
    let item = item.as_any().downcast_ref::<StructArray>()?;
    let values = item.column(0);
    let counts = item.column(1).as_any().downcast_ref::<UInt64Array>()?;
    let mut entries = Vec::with_capacity(values.len());
    for row in 0..values.len() {
        if values.is_null(row) || counts.is_null(row) {
            return None;
        }
        let value = ScalarValue::try_from_array(values, row).ok()?;
        entries.push((value, counts.value(row)));
    }
    ScalarValueCounts::from_entries(entries)
}

/// What a header-only open keeps to check the read that fetches a
/// section's groups together: the section's content hash, where its groups
/// start, and the running hash of the header already read. Cloning the
/// hasher continues from the header without keeping its bytes.
#[derive(Clone)]
struct SectionVerification {
    content_hash: ContentHash,
    tables_end: usize,
    len: usize,
    header_hash: ContentHasher,
}

/// A stored section's group hashes, and what learns them.
struct StoredGroups {
    /// Each group's hash, in group order, once the groups have been read
    /// together and checked against the section's content hash.
    hashes: Option<Arc<Vec<ContentHash>>>,
    /// Present until the first read learns `hashes`: cloned for that read,
    /// and cleared once it succeeds, so a failed read leaves it for the
    /// next one to retry.
    verification: Option<Box<SectionVerification>>,
}

/// The budget a section counts its decoded groups against when no cache
/// beside it has one: the process's.
#[cfg(not(test))]
fn default_group_budget() -> &'static HeapBudget {
    HeapBudget::process()
}

/// Under test, one with room and no limit, so a test's reads don't depend on
/// the host's memory; a test of the budget sets its own with
/// [`SummariesSection::count_groups_against`].
#[cfg(test)]
fn default_group_budget() -> &'static HeapBudget {
    static ROOMY: OnceLock<&'static HeapBudget> = OnceLock::new();
    ROOMY.get_or_init(|| {
        let budget = HeapBudget::with_budget(None);
        budget.set_short_of_memory(false);
        budget
    })
}

/// Where a section's group bytes are read from.
enum GroupSource {
    /// The whole section, resident: a section a commit has just encoded,
    /// until its object is stored, and a section of a table with no
    /// storage to read it back from.
    Resident(Bytes),
    /// The section's file in the table's metadata disk cache, under its
    /// content hash: each group is read from it on first use, and the
    /// handle holds no section bytes. The pin keeps eviction off the file
    /// while the section lives; each group's bytes are checked against
    /// their hash, taken when the whole section was verified, so a file
    /// that changed under the handle reads as unreadable, never as other
    /// statistics.
    Cached {
        pin: CachePin,
        /// Each group's hash, in group order.
        group_hashes: Vec<ContentHash>,
    },
    /// The section's object in the table's storage, at `uri`: its groups are
    /// fetched together on first use, checked against the section's hash
    /// and then each by range against its own hash, so the handle holds no
    /// section bytes. What a handle with no metadata disk cache reads a
    /// stored section through.
    Stored {
        storage: Arc<dyn StorageProvider>,
        uri: String,
        /// The groups' hashes. A section opened by its header alone learns
        /// them from one read of every group together; a section whose
        /// bytes the writer already had starts with them.
        groups: Mutex<StoredGroups>,
    },
}

/// A cached group's block hashes and layout, learned from a whole read of its bytes checked
/// against its hash.
struct GroupSlices {
    hashes: Box<[u64]>,
    layout: GroupLayout,
    /// The block bytes a read of every row's superfile and bounds reads, when the group has them
    /// ([`SummariesSection::float_bounds_of`]).
    bounds_bytes: Option<usize>,
    /// The bytes these hold, reserved while the section lives.
    _reserved: HeapReservation,
}

impl GroupSlices {
    /// Group `index`'s, from its whole `bytes`, reserved against `budget`: `None` when slices do
    /// not read its layout, or a directory run passes its rows, which a whole read reports.
    fn learn(
        index: usize,
        bytes: &[u8],
        directory: &[DirectoryEntry],
        budget: &'static HeapBudget,
    ) -> Option<Self> {
        let len = bytes.len();
        let head = &bytes[..len.min(BLOCK_BYTES)];
        let layout = match GroupLayout::parse(head, len) {
            Ok(layout) => layout,
            Err(error) => {
                debug!(%error, group = index, "statistics group read whole: its layout is not read by slices");
                return None;
            }
        };
        let runs_fit = directory
            .iter()
            .filter(|entry| entry.group as usize == index)
            .all(|entry| (entry.row_start as usize + entry.row_count as usize) <= layout.rows);
        let ids_fit = [COLUMN_FIELD, SUPERFILE_FIELD].iter().all(|name| {
            layout
                .array(name)
                .is_some_and(|array| array.data_type() == &DataType::UInt32)
        });
        if !runs_fit || !ids_fit {
            return None;
        }
        let bounds_bytes = [SUPERFILE_FIELD, MIN_FIELD, MAX_FIELD]
            .iter()
            .map(|name| layout.array(name).map(|array| array.block_bytes()))
            .sum::<Option<usize>>();
        let hashes = block_hashes(bytes);
        let size = size_of::<Self>() + size_of_val(&*hashes) + layout.size();
        Some(Self {
            hashes,
            layout,
            bounds_bytes,
            _reserved: budget.reserve(size as u64),
        })
    }
}

impl GroupSource {
    /// The bytes of group `index`, at `offset..offset + length`.
    fn read(
        &self,
        groups: &[(usize, usize)],
        index: usize,
        offset: usize,
        length: usize,
    ) -> Result<Bytes, SummariesError> {
        match self {
            Self::Resident(bytes) => Ok(bytes.slice(offset..offset + length)),
            Self::Cached { pin, group_hashes } => {
                let expected = group_hashes.get(index).ok_or_else(|| {
                    SummariesError::Malformed(format!("no hash for group {index}"))
                })?;
                pin.cache()
                    .read_range_verified(pin.hash(), offset as u64, length, expected)
                    .map(Bytes::from)
                    .map_err(|error| SummariesError::CacheRead(error.to_string()))
            }
            Self::Stored {
                storage,
                uri,
                groups: state,
            } => {
                let (hashes, tail) = Self::stored_hashes(storage, uri, state, groups)?;
                if let Some((tail, tables_end)) = tail {
                    return slice_group(&tail, tables_end, offset, length);
                }
                let expected = hashes.get(index).ok_or_else(|| {
                    SummariesError::Malformed(format!("no hash for group {index}"))
                })?;
                read_stored_range(storage, uri, index, offset, length, expected)
            }
        }
    }

    /// The bytes of every group in `indices`, fetched together where the
    /// source reads remotely: a section whose hashes are not known yet is
    /// read once, every group together, and its groups come out of those
    /// bytes; one whose hashes are known has its ranges fetched
    /// concurrently in one batch.
    fn read_batch(
        &self,
        groups: &[(usize, usize)],
        indices: &[usize],
    ) -> Vec<Result<Bytes, SummariesError>> {
        match self {
            Self::Resident(bytes) => indices
                .iter()
                .map(|&index| {
                    let (offset, length) = groups[index];
                    Ok(bytes.slice(offset..offset + length))
                })
                .collect(),
            Self::Cached { .. } => indices
                .iter()
                .map(|&index| {
                    let (offset, length) = groups[index];
                    self.read(groups, index, offset, length)
                })
                .collect(),
            Self::Stored {
                storage,
                uri,
                groups: state,
            } => {
                let (hashes, tail) = match Self::stored_hashes(storage, uri, state, groups) {
                    Ok(found) => found,
                    Err(error) => {
                        return indices.iter().map(|_| Err(error.clone())).collect();
                    }
                };
                if let Some((tail, tables_end)) = tail {
                    return indices
                        .iter()
                        .map(|&index| {
                            let (offset, length) = groups[index];
                            slice_group(&tail, tables_end, offset, length)
                        })
                        .collect();
                }
                let ranges: Vec<(usize, usize)> =
                    indices.iter().map(|&index| groups[index]).collect();
                let fetched = read_stored_ranges(storage, uri, &ranges);
                indices
                    .iter()
                    .zip(fetched)
                    .map(|(&index, bytes)| {
                        let expected = hashes.get(index).ok_or_else(|| {
                            SummariesError::Malformed(format!("no hash for group {index}"))
                        })?;
                        let (_, length) = groups[index];
                        checked_group(index, bytes?, length, expected)
                    })
                    .collect()
            }
        }
    }

    /// The group hashes of a stored section, learned with one fetch of
    /// every group when they are not known yet. The caller that makes that
    /// fetch also gets the tail it read, to slice its groups from.
    fn stored_hashes(
        storage: &Arc<dyn StorageProvider>,
        uri: &str,
        state: &Mutex<StoredGroups>,
        groups: &[(usize, usize)],
    ) -> Result<(Arc<Vec<ContentHash>>, Option<(Bytes, usize)>), SummariesError> {
        let mut state = state.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(hashes) = &state.hashes {
            return Ok((Arc::clone(hashes), None));
        }
        let Some(verification) = state.verification.as_deref().cloned() else {
            return Err(SummariesError::StoredRead(
                "the section has neither group hashes nor a way to verify them".to_string(),
            ));
        };
        match read_all_groups(storage, uri, &verification, groups) {
            Ok((tail, hashes)) => {
                let hashes = Arc::new(hashes);
                state.hashes = Some(Arc::clone(&hashes));
                state.verification = None;
                Ok((hashes, Some((tail, verification.tables_end))))
            }
            Err(error) => Err(error),
        }
    }

    /// The cache file a cached source reads.
    fn cached_pin(&self) -> Option<&CachePin> {
        match self {
            Self::Cached { pin, .. } => Some(pin),
            Self::Resident(_) | Self::Stored { .. } => None,
        }
    }

    /// The section bytes this source holds resident.
    fn resident_bytes(&self) -> usize {
        match self {
            Self::Resident(bytes) => bytes.len(),
            Self::Cached { .. } | Self::Stored { .. } => 0,
        }
    }

    /// Whether a read goes to the table's storage, so a failed one is not
    /// tried again on every row (see [`STORED_READ_RETRY_AFTER`]).
    fn reads_remotely(&self) -> bool {
        matches!(self, Self::Stored { .. })
    }

    /// The budget a group decoded from here is counted against: that of the
    /// table's disk cache, for a section read back from the metadata cache
    /// beside it, else [`default_group_budget`]. Every source has one, so no
    /// decoded group is kept past the group line.
    fn heap_budget(&self) -> &'static HeapBudget {
        match self {
            Self::Cached { pin, .. } => pin
                .cache()
                .heap_budget()
                .unwrap_or_else(default_group_budget),
            Self::Resident(_) | Self::Stored { .. } => default_group_budget(),
        }
    }

    /// Whether the section this source reads is the one its header was
    /// taken for. Only a section opened by its header alone has not been
    /// checked against its content hash yet: the read that fetches its
    /// groups checks it, and this makes that read when it has not been
    /// made. Every other source was verified or encoded whole.
    fn verified(&self, groups: &[(usize, usize)]) -> bool {
        match self {
            Self::Resident(_) | Self::Cached { .. } => true,
            Self::Stored {
                storage,
                uri,
                groups: state,
            } => Self::stored_hashes(storage, uri, state, groups).is_ok(),
        }
    }
}

/// The content hash of a section's `bytes`, and each of its `groups`' own
/// hash, in one pass: each group's bytes feed both hashers while they are
/// at hand. Groups laid out in order, as the encoder writes them, take the
/// one pass; any other layout hashes the section again whole. Every range
/// is within `bytes`, as [`SummariesSection::parse`] checked.
fn hash_section_and_groups(
    bytes: &[u8],
    groups: &[(usize, usize)],
) -> (ContentHash, Vec<ContentHash>) {
    let mut whole = ContentHasher::new();
    let mut hashed_to = 0;
    let mut in_order = true;
    let group_hashes: Vec<ContentHash> = groups
        .iter()
        .map(|&(offset, length)| {
            let group = &bytes[offset..offset + length];
            if in_order && offset >= hashed_to {
                whole.update(&bytes[hashed_to..offset]);
                whole.update(group);
                hashed_to = offset + length;
            } else {
                in_order = false;
            }
            ContentHash::of(group)
        })
        .collect();
    let content_hash = if in_order {
        whole.update(&bytes[hashed_to..]);
        whole.finalize()
    } else {
        ContentHash::of(bytes)
    };
    (content_hash, group_hashes)
}

/// The bytes of the group at `offset..offset + length` out of a section's
/// tail, which starts at `tables_end`.
fn slice_group(
    tail: &Bytes,
    tables_end: usize,
    offset: usize,
    length: usize,
) -> Result<Bytes, SummariesError> {
    let start = offset.checked_sub(tables_end).ok_or_else(|| {
        SummariesError::Malformed("a group starts before the section's tables".to_string())
    })?;
    let end = start
        .checked_add(length)
        .ok_or_else(|| SummariesError::Malformed("group range overflows".to_string()))?;
    tail.get(start..end)
        .map(|_| tail.slice(start..end))
        .ok_or(SummariesError::Truncated {
            what: "group payload",
            needed: end,
            had: tail.len(),
        })
}

/// One group's bytes from storage, checked against the hash it had when
/// the section was verified.
fn read_stored_range(
    storage: &Arc<dyn StorageProvider>,
    uri: &str,
    index: usize,
    offset: usize,
    length: usize,
    expected: &ContentHash,
) -> Result<Bytes, SummariesError> {
    let (storage, uri) = (Arc::clone(storage), uri.to_owned());
    let range = offset as u64..(offset + length) as u64;
    let bytes = bridge_sync_to_async_send(async move { storage.get_range(&uri, range).await })
        .map_err(|error| SummariesError::StoredRead(error.to_string()))?;
    checked_group(index, bytes, length, expected)
}

/// `ranges` fetched from storage concurrently, at most
/// [`STORED_GROUP_READS_IN_FLIGHT`] at once, in order.
fn read_stored_ranges(
    storage: &Arc<dyn StorageProvider>,
    uri: &str,
    ranges: &[(usize, usize)],
) -> Vec<Result<Bytes, SummariesError>> {
    let fetches: Vec<_> = ranges
        .iter()
        .map(|&(offset, length)| {
            let storage = Arc::clone(storage);
            let uri = uri.to_owned();
            async move {
                storage
                    .get_range(&uri, offset as u64..(offset + length) as u64)
                    .await
            }
        })
        .collect();
    let fetched = stream::iter(fetches)
        .buffered(STORED_GROUP_READS_IN_FLIGHT)
        .collect::<Vec<_>>();
    bridge_sync_to_async_send(fetched)
        .into_iter()
        .map(|result| result.map_err(|error| SummariesError::StoredRead(error.to_string())))
        .collect()
}

/// `bytes` of group `index`, checked against its length and the hash it had
/// when the section was verified.
fn checked_group(
    index: usize,
    bytes: Bytes,
    length: usize,
    expected: &ContentHash,
) -> Result<Bytes, SummariesError> {
    if bytes.len() != length || ContentHash::of(&bytes) != *expected {
        return Err(SummariesError::StoredRead(format!(
            "group {index} does not hold what it held when the section was verified"
        )));
    }
    Ok(bytes)
}

/// Read every group of a section in one range read, check the section's
/// content hash over its header and those bytes, and hash each group. The
/// header's running hash is continued over the tail, so the header's bytes
/// need not be kept after the open that read them.
fn read_all_groups(
    storage: &Arc<dyn StorageProvider>,
    uri: &str,
    verification: &SectionVerification,
    groups: &[(usize, usize)],
) -> Result<(Bytes, Vec<ContentHash>), SummariesError> {
    let tail_len = verification
        .len
        .checked_sub(verification.tables_end)
        .ok_or_else(|| {
            SummariesError::Malformed("a section's tables reach past its end".to_string())
        })?;
    let tail = if tail_len == 0 {
        Bytes::new()
    } else {
        let storage = Arc::clone(storage);
        let uri = uri.to_owned();
        let range = verification.tables_end as u64..verification.len as u64;
        let tail = bridge_sync_to_async_send(async move { storage.get_range(&uri, range).await })
            .map_err(|error| SummariesError::StoredRead(error.to_string()))?;
        if tail.len() != tail_len {
            return Err(SummariesError::StoredRead(format!(
                "the section's groups read as {} bytes, expected {tail_len}",
                tail.len()
            )));
        }
        tail
    };
    let mut hasher = verification.header_hash.clone();
    hasher.update(&tail);
    let actual = hasher.finalize();
    if actual != verification.content_hash {
        return Err(SummariesError::StoredRead(format!(
            "the section does not hash to {} as it did when it was stored",
            verification.content_hash.to_hex()
        )));
    }
    let mut hashes = Vec::with_capacity(groups.len());
    for &(offset, length) in groups {
        let start = offset.checked_sub(verification.tables_end).ok_or_else(|| {
            SummariesError::Malformed(format!(
                "group at {offset} starts before the section's tables end at {}",
                verification.tables_end
            ))
        })?;
        let end = start
            .checked_add(length)
            .ok_or_else(|| SummariesError::Malformed("group range overflows".to_string()))?;
        let bytes = tail.get(start..end).ok_or(SummariesError::Truncated {
            what: "group payload",
            needed: end,
            had: tail.len(),
        })?;
        hashes.push(ContentHash::of(bytes));
    }
    Ok((tail, hashes))
}

/// A section's header and tables, parsed: everything but the groups.
struct Head {
    /// The part the section was written for; `None` on a version 1
    /// section, from before the id was carried.
    part_id: Option<PartId>,
    superfile_ids: Vec<Uuid>,
    /// Sorted by field id, then group.
    directory: Vec<DirectoryEntry>,
    /// Each group's `(offset, length)` in the section.
    groups: Vec<(usize, usize)>,
}

/// The fixed-width start of a section: its version's part id and the
/// three counts that size the tables.
struct FixedHeader {
    part_id: Option<PartId>,
    n_superfiles: usize,
    n_entries: usize,
    n_groups: usize,
}

impl FixedHeader {
    /// Where the tables end and the groups begin. Saturates, so counts no
    /// section could hold read as tables past any section's end.
    fn tables_end(&self, version_header_bytes: usize) -> usize {
        version_header_bytes
            .saturating_add(self.n_superfiles.saturating_mul(ID_BYTES))
            .saturating_add(self.n_entries.saturating_mul(DIRECTORY_ENTRY_BYTES))
            .saturating_add(self.n_groups.saturating_mul(GROUP_ENTRY_BYTES))
    }
}

/// The read state of one group.
#[derive(Default)]
struct GroupCell {
    /// The group, decoded and checked: set when its bytes are read and
    /// decode while the process is under the group line, and kept from then
    /// on (see [`GroupCells`]).
    decoded: OnceLock<Arc<Group>>,
    /// The group, decoded for a statement that holds it while the process
    /// is past the group line, so not kept: readable through here while
    /// anyone holds it, and gone, uncounted, when the last does.
    passing: Mutex<Weak<Group>>,
    /// Why the group does not decode, or disagrees with the directory: set
    /// the first time its bytes are read and found so, and kept, since the
    /// same bytes decode the same way. Every run of such a group reads as no
    /// statistics. A read that fails sets nothing (see `read_failed`).
    defect: OnceLock<SummariesError>,
    /// What reads of a few of the group's rows need, learned from its first whole read past the
    /// group line when it is cached and of [`SLICE_FLOOR_BYTES`] or more; `None` when slices do
    /// not read it. Kept while the section lives.
    slices: OnceLock<Option<GroupSlices>>,
    /// How many times the group's bytes were decoded.
    #[cfg(test)]
    decodes: AtomicUsize,
    /// How many times the group's block hashes were learned.
    #[cfg(test)]
    learns: AtomicUsize,
    /// How many times runs of the group were read by slices.
    #[cfg(test)]
    slice_reads: AtomicUsize,
    /// The block bytes read by slices of the group, failed reads included.
    #[cfg(test)]
    slice_bytes: AtomicUsize,
    /// Held while the group is read, so concurrent first readers read it
    /// once.
    reading: Mutex<()>,
    /// Whether the last read of the group's bytes failed. Such a failure
    /// is not kept: the cache file may be back by the next read, which
    /// tries again.
    read_failed: AtomicBool,
    /// Until when a per-row read of a group whose read from storage failed
    /// reads it as no statistics without trying storage again; `None` when
    /// no such read has failed since the last one that worked.
    retry_after: Mutex<Option<Instant>>,
}

impl GroupCell {
    /// Whether the group has been read: it is decoded, or does not decode.
    #[cfg(test)]
    fn read(&self) -> bool {
        self.decoded_now() || self.defect.get().is_some()
    }

    /// Whether the group is decoded now: kept, or held while passing.
    fn decoded_now(&self) -> bool {
        self.decoded.get().is_some() || self.passing_group().is_some()
    }

    /// The passing group, while someone holds it.
    fn passing_group(&self) -> Option<Arc<Group>> {
        self.passing
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .upgrade()
    }

    /// Whether a read from storage failed for this group within the last
    /// [`STORED_READ_RETRY_AFTER`].
    fn waiting_to_retry(&self) -> bool {
        self.retry_after
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .is_some_and(|at| Instant::now() < at)
    }

    /// Record how the last read went: a failed read from storage waits
    /// [`STORED_READ_RETRY_AFTER`] before a per-row read tries it again, and
    /// any read that works clears that wait.
    fn record_read(&self, failed_remotely: bool) {
        let mut retry_after = self
            .retry_after
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        *retry_after = failed_remotely.then(|| Instant::now() + STORED_READ_RETRY_AFTER);
    }
}

/// A section's group cells, and the heap budget its decoded groups count
/// against. Every group decoded is kept until the process passes the group
/// line (`HeapBudget::past_group_line`), and none after it.
///
/// A group decoded past the line passes through its cell
/// (`GroupCell::passing`) while someone holds it, so the rows read under the
/// hold read it without decoding it again, and is freed when the last holder
/// drops it: a statement holds what it reads ([`HeldGroups`],
/// [`SectionWalkHold`](super::SectionWalkHold)) while it reads it, and a row
/// read out of a group holds it while the row lives.
#[derive(Default)]
struct GroupCells {
    cells: Vec<GroupCell>,
    /// The budget decoded groups are counted against: set by the first kept.
    budget: OnceLock<&'static HeapBudget>,
}

/// The groups a statement is reading, held until it drops: one part's, as a
/// walk ([`SectionWalkHold`](super::SectionWalkHold)) or a streamed prune
/// holds them. A group no cell keeps (past the group line) is freed when
/// this drops, so a walk holds one part's at a time.
#[derive(Default)]
#[must_use = "the groups not kept are freed as soon as this drops"]
pub(crate) struct HeldGroups(Vec<Arc<Group>>);

/// What ends a read-and-decode of groups early, checked before the read and between groups: a
/// warm-up that is done (raised by its owner, or by the warm-up itself once it stops warming: a
/// healthy end, whose groups are read on first use instead), and the stop of the statement it reads
/// for. Only the statement's stop makes the result [`Stopped`].
#[derive(Clone, Copy, Default)]
pub(crate) struct DecodeStop<'a> {
    pub(crate) warm_done: Option<&'a AtomicBool>,
    pub(crate) statement: Option<&'a CancellationToken>,
}

impl DecodeStop<'_> {
    fn raised(&self) -> bool {
        self.warm_done
            .is_some_and(|done| done.load(Ordering::Acquire))
            || self.statement.is_some_and(CancellationToken::is_cancelled)
    }
}

impl HeldGroups {
    /// Hold `other`'s groups too.
    pub(crate) fn extend(&mut self, mut other: HeldGroups) {
        self.0.append(&mut other.0);
    }
}

/// A section, parsed to its directory; groups decode on first use, from
/// resident bytes, the metadata disk cache or storage (see
/// [`GroupSource`]). The source moves from resident bytes to the cache or
/// storage once the section is stored, while entries share the section.
pub struct SummariesSection {
    source: ArcSwap<GroupSource>,
    /// The section's length on the wire, which a group range is checked
    /// against.
    len: usize,
    /// The part the section was written for; `None` on a version 1
    /// section, from before the id was carried.
    part_id: Option<PartId>,
    superfile_ids: Vec<Uuid>,
    /// Sorted by field id, then group.
    directory: Vec<DirectoryEntry>,
    /// Each group's `(offset, length)` in the section.
    groups: Vec<(usize, usize)>,
    /// Each group's read state, in group order.
    cells: GroupCells,
    /// Each directory run's rows, when kept past the group line, in
    /// directory order ([`Self::keep_runs`]): none until the first is kept.
    runs: OnceLock<Box<RunSlots>>,
    /// Runs read by slices that no budget keeps, by directory run, while a reader holds them.
    passing_runs: Mutex<FxHashMap<usize, Weak<Group>>>,
    /// Whether a group may read by slices: the source is cached, with a group of
    /// [`SLICE_FLOOR_BYTES`] or more. Never set without a cache, so such a read skips the line,
    /// the cells' slices and `passing_runs`.
    slices_any: AtomicBool,
    /// Lookups of the source or `passing_runs` for a read by slices.
    #[cfg(test)]
    slice_lookups: AtomicUsize,
    /// Asks of the group line for reads by slices.
    #[cfg(test)]
    line_asks: AtomicUsize,
    /// Locks of `passing_runs` by a lookup.
    #[cfg(test)]
    passing_locks: AtomicUsize,
}

impl fmt::Debug for SummariesSection {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SummariesSection")
            .field("len", &self.len)
            .field("resident_bytes", &self.source.load().resident_bytes())
            .field("part_id", &self.part_id)
            .field("superfiles", &self.superfile_ids.len())
            .field("directory_entries", &self.directory.len())
            .field("groups", &self.groups.len())
            .finish()
    }
}

/// One row of the section as it is given to the encoder: a column's
/// statistics for one superfile, read from wherever they live. A row
/// read from an earlier section is carried into the new one array for
/// array; only a decoded row is built.
pub struct SummaryRow<'a> {
    pub column: FieldId,
    /// Index into the superfile ids the section is written for.
    pub superfile: u32,
    pub stats: ColumnStats<'a>,
}

impl SummariesSection {
    /// Encode the section of part `part_id` for the superfiles `ids`, in
    /// row order, from `rows`.
    ///
    /// A statistic that cannot be written is left out rather than failing
    /// the commit that writes the section: a row whose bounds are not one
    /// row of one type, or whose superfile is not among `ids`, is dropped
    /// with a warning, and the superfile then reads as having no
    /// statistics for that column, which keeps it in every prune. The
    /// errors left are the ones that mean the encoder itself is broken.
    pub fn encode(
        part_id: PartId,
        ids: &[Uuid],
        rows: Vec<SummaryRow<'_>>,
    ) -> Result<Vec<u8>, SummariesError> {
        // Group by the bounds' type, in a fixed order so equal input gives
        // equal bytes, which content addressing relies on.
        let mut by_type: Vec<(DataType, Vec<SummaryRow<'_>>)> = Vec::new();
        for row in rows {
            let (min, max) = (row.stats.min(), row.stats.max());
            if min.len() != 1 || max.len() != 1 {
                warn!(column = ?row.column, superfile = row.superfile, "a bound is not one row; the statistic is left out of the section");
                continue;
            }
            if min.data_type() != max.data_type() {
                warn!(column = ?row.column, superfile = row.superfile, "min and max differ in type; the statistic is left out of the section");
                continue;
            }
            if row.superfile as usize >= ids.len() {
                warn!(column = ?row.column, superfile = row.superfile, superfiles = ids.len(), "a statistic names a superfile the section has no row for; left out");
                continue;
            }
            let data_type = min.data_type().clone();
            match by_type.iter_mut().find(|(t, _)| *t == data_type) {
                Some((_, rows)) => rows.push(row),
                None => by_type.push((data_type, vec![row])),
            }
        }
        by_type.sort_by_key(|(data_type, _)| data_type.to_string());

        let mut directory: Vec<DirectoryEntry> = Vec::new();
        let mut payloads: Vec<Vec<u8>> = Vec::with_capacity(by_type.len());
        for (group_index, (data_type, mut rows)) in by_type.into_iter().enumerate() {
            rows.sort_by_key(|row| (row.column, row.superfile));
            let mut start = 0usize;
            while start < rows.len() {
                let field = rows[start].column;
                let mut end = start + 1;
                while end < rows.len() && rows[end].column == field {
                    end += 1;
                }
                directory.push(DirectoryEntry {
                    field,
                    group: group_index as u32,
                    row_start: start as u32,
                    row_count: (end - start) as u32,
                });
                start = end;
            }
            payloads.push(encode_group(&data_type, &rows)?);
        }
        directory.sort_by_key(|entry| (entry.field, entry.group));

        let tables_end = HEADER_BYTES
            + ids.len() * ID_BYTES
            + directory.len() * DIRECTORY_ENTRY_BYTES
            + payloads.len() * GROUP_ENTRY_BYTES;
        let mut out = Vec::with_capacity(tables_end + payloads.iter().map(Vec::len).sum::<usize>());
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&VERSION.to_le_bytes());
        out.extend_from_slice(part_id.0.as_bytes());
        out.extend_from_slice(&(ids.len() as u32).to_le_bytes());
        out.extend_from_slice(&(directory.len() as u32).to_le_bytes());
        out.extend_from_slice(&(payloads.len() as u32).to_le_bytes());
        for id in ids {
            out.extend_from_slice(id.as_bytes());
        }
        for entry in &directory {
            out.extend_from_slice(&entry.field.0.to_le_bytes());
            out.extend_from_slice(&entry.group.to_le_bytes());
            out.extend_from_slice(&entry.row_start.to_le_bytes());
            out.extend_from_slice(&entry.row_count.to_le_bytes());
        }
        let mut offset = tables_end as u64;
        for payload in &payloads {
            out.extend_from_slice(&offset.to_le_bytes());
            out.extend_from_slice(&(payload.len() as u64).to_le_bytes());
            offset += payload.len() as u64;
        }
        for payload in &payloads {
            out.extend_from_slice(payload);
        }
        Ok(out)
    }

    /// Parse a section held whole: its header, ids, directory and group
    /// table now, the groups from its bytes on first use.
    pub fn parse(bytes: Bytes) -> Result<Self, SummariesError> {
        let len = bytes.len();
        let head = parse_head(&bytes, len)?;
        Ok(Self::new(GroupSource::Resident(bytes), len, head))
    }

    /// [`Self::parse`], hashing the bytes in the same pass: the section's
    /// content hash, for the caller to check against the hash it was named
    /// by before it trusts the section, and each group's, which a read of
    /// the group from the cache or storage is checked against once the
    /// section lets go of its bytes ([`Self::read_groups_from`]). Each group
    /// is hashed while its bytes are at hand for the content hash, so a
    /// loader does not walk the section a second time to release it.
    ///
    /// Blocking: it hashes the section on the calling thread.
    pub(crate) fn parse_hashed(
        bytes: Bytes,
    ) -> Result<(Self, ContentHash, Vec<ContentHash>), SummariesError> {
        let section = Self::parse(bytes.clone())?;
        let (content_hash, group_hashes) = hash_section_and_groups(&bytes, &section.groups);
        Ok((section, content_hash, group_hashes))
    }

    /// Open a section by its header alone, `head` being exactly its bytes
    /// through the tables: the groups are fetched together from `storage`
    /// on first use, checked against `content_hash` and kept by hash, so
    /// the handle holds none of the section's group bytes. `len` is the
    /// section's length on the wire.
    pub(crate) fn open_stored(
        head: Bytes,
        len: usize,
        content_hash: ContentHash,
        storage: Arc<dyn StorageProvider>,
        uri: String,
    ) -> Result<Self, SummariesError> {
        let tables_end = head_length(&head)?;
        if tables_end != head.len() {
            return Err(SummariesError::Malformed(
                "a section's head is not exactly its header and tables".to_string(),
            ));
        }
        if tables_end > len {
            return Err(SummariesError::Truncated {
                what: "tables",
                needed: tables_end,
                had: len,
            });
        }
        let mut header_hash = ContentHasher::new();
        header_hash.update(&head);
        let head = parse_head(&head, len)?;
        Ok(Self::new(
            GroupSource::Stored {
                storage,
                uri,
                groups: Mutex::new(StoredGroups {
                    hashes: None,
                    verification: Some(Box::new(SectionVerification {
                        content_hash,
                        tables_end,
                        len,
                        header_hash,
                    })),
                }),
            },
            len,
            head,
        ))
    }

    /// Open the section cached under `hash` in `cache`, holding its header
    /// and tables: the file is verified against `hash` end to end, streamed
    /// and never held whole, and each group's hash is kept, against which
    /// the group is checked when it is read from the file on first use. The
    /// section pins the file, so eviction leaves it while the section lives.
    ///
    /// `Ok(None)` when the cache does not hold the section, or holds a file
    /// that is not it (one a crash left torn, which is removed), or cannot
    /// read the file: the caller fetches the section from storage. An error
    /// only for a file that is the section and does not parse.
    ///
    /// Blocking: it reads the cache file on the calling thread.
    pub fn open_cached(
        cache: &Arc<MetadataDiskCache>,
        hash: ContentHash,
    ) -> Result<Option<Self>, SummariesError> {
        let Some(pin) = cache.pin(hash) else {
            return Ok(None);
        };
        let Some(len) = cache.size_of(&hash) else {
            return Ok(None);
        };
        let len = len as usize;
        let head = match read_cached_head(cache, &hash, len) {
            Ok(Some(head)) => head,
            Ok(None) => return Ok(None),
            // A head that does not parse is the section's own defect only
            // when the file is the section; a file that is not is removed
            // by the check, and the section is fetched again.
            Err(error) => {
                return match cache.verify(&hash, &[]) {
                    Ok(_) => Err(error),
                    Err(_) => Ok(None),
                };
            }
        };
        let (tables_bytes, tables_hash, head) = head;
        let mut ranges = Vec::with_capacity(head.groups.len() + 1);
        ranges.push((0, tables_bytes));
        ranges.extend_from_slice(&head.groups);
        let mut hashes = match cache.verify(&hash, &ranges) {
            Ok(hashes) => hashes,
            Err(error) => {
                warn!(%error, hash = %hash.to_hex(), "cached summaries section could not be verified; reading it from storage");
                return Ok(None);
            }
        };
        // The tables parsed are the ones verified.
        if hashes.remove(0) != tables_hash {
            return Ok(None);
        }
        Ok(Some(Self::new(
            GroupSource::Cached {
                pin,
                group_hashes: hashes,
            },
            len,
            head,
        )))
    }

    /// Let go of the resident bytes of a section just written to the cache
    /// that `pin` holds it in: the groups read from the cache file from here
    /// on, as [`Self::open_cached`]'s do, each checked against its hash:
    /// `group_hashes` when the caller already has them
    /// ([`Self::parse_hashed`]), else taken here from the bytes, which were
    /// verified or encoded here. A group decoded before this is kept as
    /// decoded.
    ///
    /// Blocking: with no `group_hashes` it hashes the section on the
    /// calling thread.
    pub(crate) fn read_groups_from(&self, pin: CachePin, group_hashes: Option<Vec<ContentHash>>) {
        self.release(group_hashes, |group_hashes| GroupSource::Cached {
            pin,
            group_hashes,
        });
    }

    /// Let go of the resident bytes of a section whose object is stored at
    /// `uri` in `storage`: each group is fetched by range from there on
    /// first use, checked against its hash, `group_hashes` or taken here from
    /// the bytes as [`Self::read_groups_from`] does. For a handle with no
    /// metadata disk cache to hand the section to.
    ///
    /// Blocking: with no `group_hashes` it hashes the section on the
    /// calling thread.
    pub(crate) fn read_groups_from_storage(
        &self,
        storage: Arc<dyn StorageProvider>,
        uri: String,
        group_hashes: Option<Vec<ContentHash>>,
    ) {
        self.release(group_hashes, |group_hashes| GroupSource::Stored {
            storage,
            uri,
            groups: Mutex::new(StoredGroups {
                hashes: Some(Arc::new(group_hashes)),
                verification: None,
            }),
        });
    }

    /// The section's bytes while it holds them, else `None`.
    pub(crate) fn held_bytes(&self) -> Option<Bytes> {
        match self.source.load().as_ref() {
            GroupSource::Resident(bytes) => Some(bytes.clone()),
            GroupSource::Cached { .. } | GroupSource::Stored { .. } => None,
        }
    }

    /// Replace resident bytes with the source `to` makes from each group's
    /// hash: `known` when the caller has them and they are one per group,
    /// else taken from the bytes. A section that holds no bytes is left as
    /// it is.
    fn release(
        &self,
        known: Option<Vec<ContentHash>>,
        to: impl FnOnce(Vec<ContentHash>) -> GroupSource,
    ) {
        let Some(bytes) = self.held_bytes() else {
            return;
        };
        let group_hashes = match known {
            Some(hashes) if hashes.len() == self.groups.len() => hashes,
            _ => self
                .groups
                .iter()
                .map(|(offset, length)| ContentHash::of(&bytes[*offset..*offset + *length]))
                .collect(),
        };
        let source = to(group_hashes);
        let slices = may_slice(&source, &self.groups);
        self.source.store(Arc::new(source));
        if slices {
            self.slices_any.store(true, Ordering::Release);
        }
    }

    fn new(source: GroupSource, len: usize, head: Head) -> Self {
        let slices_any = may_slice(&source, &head.groups);
        let Head {
            part_id,
            superfile_ids,
            directory,
            groups,
        } = head;
        let cells = GroupCells {
            cells: (0..groups.len()).map(|_| GroupCell::default()).collect(),
            budget: OnceLock::new(),
        };
        Self {
            source: ArcSwap::from_pointee(source),
            len,
            part_id,
            superfile_ids,
            directory,
            groups,
            cells,
            runs: OnceLock::new(),
            passing_runs: Mutex::default(),
            slices_any: AtomicBool::new(slices_any),
            #[cfg(test)]
            slice_lookups: AtomicUsize::new(0),
            #[cfg(test)]
            line_asks: AtomicUsize::new(0),
            #[cfg(test)]
            passing_locks: AtomicUsize::new(0),
        }
    }

    /// The part this section was written for; `None` on a version 1
    /// section.
    pub fn part_id(&self) -> Option<PartId> {
        self.part_id
    }

    /// The superfiles this section holds rows for, in row order.
    pub fn superfile_ids(&self) -> &[Uuid] {
        &self.superfile_ids
    }

    /// The row of superfile `id`, if the section holds it.
    pub fn row_of(&self, id: Uuid) -> Option<u32> {
        self.superfile_ids
            .iter()
            .position(|known| *known == id)
            .map(|row| row as u32)
    }

    /// The statistics of `column` for the superfile at `row`, read in
    /// place, or `None` when that superfile carries no row for the
    /// column. A group that does not decode reads as no statistics, after
    /// a warning: the bytes were hash-verified when loaded, so that is a
    /// defect, and reading no statistics keeps every superfile rather
    /// than dropping one.
    ///
    /// A column retyped between superfiles has a run per type: the run that holds the superfile
    /// is found from the runs' superfile rows alone where they read by slices.
    pub fn column(&self, row: u32, column: FieldId) -> Option<ColumnRow<'_>> {
        let first = self.directory.partition_point(|entry| entry.field < column);
        let runs = (first..self.directory.len())
            .take_while(|&run| self.directory[run].field == column)
            .count();
        let retyped = runs > 1;
        let line = OnceCell::new();
        (first..first + runs)
            .filter(|&run| !retyped || self.run_holds(run, row, &line) != Some(false))
            .find_map(|run| self.row_in_run(run, row, &line))
    }

    /// The row of superfile `row` inside directory run `run`, when the run
    /// is readable and holds it: from its group when kept, else from the
    /// run's own rows when kept, else from its group, decoded or passing.
    /// The run was checked against the group's length when the group
    /// decoded, so the slice is in bounds; `get` keeps a defect from
    /// reaching a panic regardless.
    fn row_in_run(&self, run: usize, row: u32, line: &OnceCell<bool>) -> Option<ColumnRow<'_>> {
        let entry = self.directory.get(run)?;
        let (group, start) = self.run_rows(run, entry, line)?;
        let end = start.checked_add(entry.row_count as usize)?;
        let i = group
            .superfile
            .values()
            .get(start..end)?
            .binary_search(&row)
            .ok()?;
        Some(ColumnRow {
            group,
            index: start + i,
        })
    }

    /// Run `run`'s rows and where they start among them, read in this order:
    ///  - its group, kept;
    ///  - its own rows, kept or held;
    ///  - its group, held;
    ///  - its own rows read by slices, past the group line ([`Self::slice_runs`]);
    ///  - its group, decoded.
    fn run_rows(
        &self,
        run: usize,
        entry: &DirectoryEntry,
        line: &OnceCell<bool>,
    ) -> Option<(GroupRef<'_>, usize)> {
        let index = entry.group as usize;
        let row_start = entry.row_start as usize;
        let cell = self.cells.cells.get(index)?;
        if let Some(group) = cell.decoded.get() {
            return Some((GroupRef::Kept(group), row_start));
        }
        if let Some(kept) = self.kept_run(run) {
            return Some((GroupRef::Kept(&kept.rows), 0));
        }
        if let Some(group) = cell.passing_group() {
            return Some((GroupRef::Passing(group), row_start));
        }
        if let Some(group) = self.passing_run(run) {
            return Some((GroupRef::Passing(group), 0));
        }
        if let Some(held) = self.slice_runs(index, &[entry.field], line) {
            if let Some(kept) = self.kept_run(run) {
                return Some((GroupRef::Kept(&kept.rows), 0));
            }
            if let Some((_, group)) = held.into_iter().find(|(held, _)| *held == run) {
                return Some((GroupRef::Passing(group), 0));
            }
        }
        Some((self.group(index, entry.field)?, row_start))
    }

    /// Whether run `run` holds superfile `row`, from the run's superfile rows alone, read by
    /// slices; `None` when the run reads in place, or only a read of it tells.
    fn run_holds(&self, run: usize, row: u32, line: &OnceCell<bool>) -> Option<bool> {
        let entry = *self.directory.get(run)?;
        let index = entry.group as usize;
        let cell = self.cells.cells.get(index)?;
        if cell.decoded_now() || self.kept_run(run).is_some() || self.passing_run(run).is_some() {
            return None;
        }
        let (source, slices) = self.slicing(index, line)?;
        let pin = source.cached_pin()?;
        let (start, end) = run_range(&entry);
        let first = start / 8 * 8;
        let (offset, len) = self.groups[index];
        let read = pin
            .cache()
            .open_object(pin.hash())
            .map_err(SliceError::Io)
            .and_then(|file| {
                let mut reader =
                    BlockReader::new(&file, offset, len, &slices.hashes, len / SLICE_DIVISOR);
                slices
                    .layout
                    .array(SUPERFILE_FIELD)
                    .ok_or_else(|| SliceError::Malformed("a group without superfile rows".into()))?
                    .read_rows(&mut reader, first, end)
            });
        let superfiles = match read {
            Ok(data) => UInt32Array::from(data),
            Err(error) => {
                Self::slice_failed(pin, index, error);
                return None;
            }
        };
        Some(
            superfiles.values()[start - first..]
                .binary_search(&row)
                .is_ok(),
        )
    }

    /// [`Self::column`] in the decoded shape, every statistic built.
    pub fn stat(&self, row: u32, column: FieldId) -> Option<ScalarStatsAgg> {
        self.column(row, column).map(|found| found.stats())
    }

    /// Every column the superfile at `row` carries, each read in place.
    pub fn row_columns(&self, row: u32) -> Vec<(FieldId, ColumnRow<'_>)> {
        let line = OnceCell::new();
        self.directory
            .iter()
            .enumerate()
            .filter_map(|(run, entry)| Some((entry.field, self.row_in_run(run, row, &line)?)))
            .collect()
    }

    /// Whether the superfile at `row` carries statistics for any column:
    /// the directory is walked until a run holds the row, decoding only
    /// the groups walked.
    pub fn row_has_statistics(&self, row: u32) -> bool {
        let line = OnceCell::new();
        (0..self.directory.len()).any(|run| match self.run_holds(run, row, &line) {
            Some(holds) => holds,
            None => self.row_in_run(run, row, &line).is_some(),
        })
    }

    /// Every column's statistics for the superfile at `row`, every
    /// statistic built.
    pub fn row_map(&self, row: u32) -> HashMap<FieldId, ScalarStatsAgg> {
        self.row_columns(row)
            .into_iter()
            .map(|(column, found)| (column, found.stats()))
            .collect()
    }

    /// The columns the section holds, each once.
    pub fn columns(&self) -> impl Iterator<Item = FieldId> + '_ {
        let mut last: Option<FieldId> = None;
        self.directory.iter().filter_map(move |entry| {
            if last == Some(entry.field) {
                None
            } else {
                last = Some(entry.field);
                Some(entry.field)
            }
        })
    }

    /// Every group that holds a row of one of `columns`, held (see
    /// [`HeldGroups`]) and marked used now: the kept ones as they are, the
    /// rest read and decoded together first. Blocking when one is not kept:
    /// the loader's caller runs it off the runtime
    /// ([`warm_section_groups`](super::warm_section_groups)). A group that
    /// cannot be read is not held, and reads as it would on first use.
    ///
    /// Past the group line, a cached group's runs of `columns` are read by slices instead, and
    /// each is kept or held as rows of its own ([`Self::slice_runs`]).
    pub(crate) fn hold_groups_of(&self, columns: &[FieldId]) -> HeldGroups {
        self.hold_groups_until(columns, DecodeStop::default())
    }

    /// [`Self::hold_groups_of`] for a statement: once its `stop` is cancelled it decodes no
    /// further group and returns [`Stopped`], holding none, so its caller reads no statistics of
    /// the section after it (each read would decode the group on first use). The groups are read
    /// in one batch before any decodes, so a stop during that read lets it finish: only the
    /// decoding stops.
    pub(crate) fn hold_groups_for(
        &self,
        columns: &[FieldId],
        stop: Option<&CancellationToken>,
    ) -> Result<HeldGroups, Stopped> {
        let held = self.hold_groups_until(
            columns,
            DecodeStop {
                warm_done: None,
                statement: stop,
            },
        );
        if stop.is_some_and(CancellationToken::is_cancelled) {
            return Err(Stopped);
        }
        Ok(held)
    }

    fn hold_groups_until(&self, columns: &[FieldId], stop: DecodeStop<'_>) -> HeldGroups {
        let mut held = Vec::new();
        let mut unkept: Vec<usize> = self.unkept_groups_of(columns).collect();
        unkept.sort_unstable();
        unkept.dedup();
        let line = OnceCell::new();
        unkept.retain(|&index| match self.slice_runs(index, columns, &line) {
            Some(runs) => {
                held.extend(runs.into_iter().map(|(_, run)| run));
                false
            }
            None => true,
        });
        held.extend(
            self.hold_group_indices(unkept, columns, stop)
                .into_iter()
                .map(|(_, group)| group),
        );
        HeldGroups(held)
    }

    /// Read and decode the groups of `columns` not decoded, until `warm_done`
    /// is raised, holding none of them: what a load ahead of a statement does,
    /// so the statement's reads find them kept. Whether every one is kept,
    /// so the load can stop once the process is past the group line.
    pub(crate) fn decode_groups_of(&self, columns: &[FieldId], warm_done: &AtomicBool) -> bool {
        drop(self.hold_group_indices(
            self.unkept_groups_of(columns).collect(),
            columns,
            DecodeStop {
                warm_done: Some(warm_done),
                statement: None,
            },
        ));
        self.groups_kept_of(columns)
    }

    /// The section's groups' budget from now on: the one already bound, else
    /// `budget`.
    fn bind_budget(&self, budget: &'static HeapBudget) -> &'static HeapBudget {
        self.cells.budget.get_or_init(|| budget)
    }

    /// Count this section's decoded groups against `budget` in place of its
    /// source's, before any is kept.
    #[cfg(test)]
    pub(crate) fn count_groups_against(&self, budget: &'static HeapBudget) {
        assert!(
            ptr::eq(self.bind_budget(budget), budget),
            "a group was kept on another budget first"
        );
    }

    /// The budget the section's decoded groups are counted against: the one
    /// its first kept group was counted against, else its source's (see
    /// [`GroupSource::heap_budget`]). A section's groups stay on one budget
    /// when its source moves from resident bytes to the cache.
    pub(crate) fn heap_budget(&self) -> &'static HeapBudget {
        self.cells
            .budget
            .get()
            .copied()
            .unwrap_or_else(|| self.source.load().heap_budget())
    }

    /// The stored bytes of the groups that hold a row of one of `columns`,
    /// each group once: about what decoding them costs. Reads nothing.
    pub(crate) fn group_bytes_of(&self, columns: &[FieldId]) -> usize {
        let mut indices: Vec<usize> = self.groups_of(columns).collect();
        indices.sort_unstable();
        indices.dedup();
        indices
            .into_iter()
            .filter_map(|index| self.groups.get(index))
            .map(|&(_, length)| length)
            .sum()
    }

    /// Whether every run of `columns` is kept, as its group or as its own
    /// rows, or its group is found defective: then a read of them reads
    /// nothing and needs no hold. Reads nothing.
    pub(crate) fn groups_kept_of(&self, columns: &[FieldId]) -> bool {
        self.unkept_groups_of(columns).all(|index| {
            self.cells
                .cells
                .get(index)
                .is_none_or(|cell| cell.defect.get().is_some())
        })
    }

    /// The groups of the runs of `columns` that are not kept, as their
    /// group or as their own rows, a group once per such run.
    fn unkept_groups_of<'a>(&'a self, columns: &'a [FieldId]) -> impl Iterator<Item = usize> + 'a {
        self.runs_of(columns).filter_map(move |run| {
            let index = self.directory[run].group as usize;
            let kept = self.kept_run(run).is_some()
                || self
                    .cells
                    .cells
                    .get(index)
                    .is_some_and(|cell| cell.decoded.get().is_some());
            (!kept).then_some(index)
        })
    }

    /// The directory runs of `columns`.
    fn runs_of<'a>(&'a self, columns: &'a [FieldId]) -> impl Iterator<Item = usize> + 'a {
        columns.iter().flat_map(move |column| {
            let first = self
                .directory
                .partition_point(|entry| entry.field < *column);
            (first..self.directory.len())
                .take_while(move |&run| self.directory[run].field == *column)
        })
    }

    /// Whether every group that holds a row of one of `columns` has been
    /// read, decoded or found defective.
    #[cfg(test)]
    pub(crate) fn groups_of_read(&self, columns: &[FieldId]) -> bool {
        self.groups_of(columns)
            .all(|index| self.cells.cells.get(index).is_none_or(GroupCell::read))
    }

    /// The groups that hold a row of one of `columns`, a group once per
    /// column that names it.
    fn groups_of<'a>(&'a self, columns: &'a [FieldId]) -> impl Iterator<Item = usize> + 'a {
        self.runs_of(columns)
            .map(|run| self.directory[run].group as usize)
    }

    /// The groups `indices`, held: the kept ones taken as they are, which
    /// holds them, and the rest read and decoded (see
    /// [`Self::decode_group_indices`]), until `stop` is raised. A group that
    /// is defective, or whose read failed, is left out.
    fn hold_group_indices(
        &self,
        mut indices: Vec<usize>,
        wanted: &[FieldId],
        stop: DecodeStop<'_>,
    ) -> Vec<(usize, Arc<Group>)> {
        indices.sort_unstable();
        indices.dedup();
        let mut held = Vec::with_capacity(indices.len());
        indices.retain(|&index| {
            let Some(cell) = self.cells.cells.get(index) else {
                return false;
            };
            match self.kept(cell) {
                Some(group) => {
                    held.push((index, group));
                    false
                }
                None => cell.defect.get().is_none(),
            }
        });
        held.extend(self.decode_group_indices(indices, wanted, stop));
        held
    }

    /// Read and decode the groups `indices`, sorted and none of them kept
    /// when asked for, fetching their bytes together where the source reads
    /// remotely, and return the ones that decode. A group whose read from
    /// storage failed lately is read again here: this is a query's one
    /// preload of its columns or a writer's check, not a per-row read.
    ///
    /// The groups' cells are locked before their bytes are read, in
    /// ascending order as every caller locks them, so loads of the same
    /// groups arriving together fetch them once: the one that comes second
    /// waits for the first and takes what it kept.
    fn decode_group_indices(
        &self,
        mut indices: Vec<usize>,
        wanted: &[FieldId],
        stop: DecodeStop<'_>,
    ) -> Vec<(usize, Arc<Group>)> {
        let mut decoded = Vec::with_capacity(indices.len());
        // A stopped statement reads nothing, so it never waits on a group another one is reading.
        if indices.is_empty() || stop.raised() {
            return decoded;
        }
        let reading: Vec<MutexGuard<'_, ()>> = indices
            .iter()
            .map(|&index| {
                self.cells.cells[index]
                    .reading
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
            })
            .collect();
        indices.retain(|&index| {
            let cell = &self.cells.cells[index];
            match self.kept(cell) {
                Some(group) => {
                    decoded.push((index, group));
                    false
                }
                None => cell.defect.get().is_none(),
            }
        });
        if indices.is_empty() {
            return decoded;
        }
        if stop.raised() {
            return decoded;
        }
        let source = self.source.load_full();
        let results = source.read_batch(&self.groups, &indices);
        for (index, result) in indices.into_iter().zip(results) {
            if stop.raised() {
                break;
            }
            decoded.extend(
                self.fill_group(index, result, source.reads_remotely(), wanted)
                    .map(|group| (index, group)),
            );
        }
        drop(reading);
        decoded
    }

    /// Whether every group decodes, reading each that has not been read:
    /// what a writer asks before it re-encodes the section's rows into a
    /// new section, or carries an entry's statistics into a rewritten
    /// superfile, since a group that cannot be read would be written as no
    /// statistics, for good. False when any group cannot be read or does
    /// not decode. A group whose read failed before is read again, so a
    /// section whose cache file is back reads whole again.
    ///
    /// A section opened by its header alone is checked against its content
    /// hash by the read that fetches its groups. One whose header names no
    /// group has none to fetch, so it is checked here: a header that does
    /// not belong to the section must not pass for a section with no
    /// statistics.
    #[cfg(test)]
    pub(crate) fn all_groups_readable(&self) -> bool {
        self.hold_all_groups().is_some()
    }

    /// Every group, held, when each decodes ([`Self::all_groups_readable`]):
    /// a writer holds them from its check through its read, so none is let
    /// go and read again between the two, where a failed read would be
    /// written as no statistics.
    pub(crate) fn hold_all_groups(&self) -> Option<HeldGroups> {
        if self.groups.is_empty() {
            return self
                .source
                .load_full()
                .verified(&self.groups)
                .then(HeldGroups::default);
        }
        let held =
            self.hold_group_indices((0..self.groups.len()).collect(), &[], DecodeStop::default());
        (held.len() == self.groups.len())
            .then(|| HeldGroups(held.into_iter().map(|(_, group)| group).collect()))
    }

    /// Whether a group of `columns` does not decode, or its last read
    /// failed. Reads nothing.
    pub(crate) fn has_unreadable_group_of(&self, columns: &[FieldId]) -> bool {
        self.groups_of(columns).any(|index| {
            self.cells.cells.get(index).is_some_and(|cell| {
                cell.read_failed.load(Ordering::Acquire) || cell.defect.get().is_some()
            })
        })
    }

    /// Whether a group does not decode, or its last read failed. Cheap: it
    /// reads nothing, so a handle can ask per superfile.
    pub(crate) fn has_unreadable_group(&self) -> bool {
        self.cells
            .cells
            .iter()
            .any(|cell| cell.read_failed.load(Ordering::Acquire) || cell.defect.get().is_some())
    }

    /// How many times the section's groups were decoded.
    #[cfg(test)]
    pub(crate) fn group_decodes(&self) -> usize {
        self.cells
            .cells
            .iter()
            .map(|cell| cell.decodes.load(Ordering::Relaxed))
            .sum()
    }

    /// How many of the section's groups are decoded now, kept or passing.
    #[cfg(test)]
    pub(crate) fn kept_groups(&self) -> usize {
        self.cells
            .cells
            .iter()
            .filter(|cell| cell.decoded_now())
            .count()
    }

    /// How many of the section's groups someone holds besides the section.
    #[cfg(test)]
    pub(crate) fn held_groups(&self) -> usize {
        self.cells
            .cells
            .iter()
            .filter(|cell| match cell.decoded.get() {
                Some(group) => Arc::strong_count(group) > CELL_ONLY,
                None => cell.passing_group().is_some(),
            })
            .count()
    }

    /// Whether the section holds its bytes rather than reading them back
    /// from the cache.
    #[cfg(test)]
    pub(crate) fn holds_bytes(&self) -> bool {
        matches!(self.source.load().as_ref(), GroupSource::Resident(_))
    }

    /// Bytes resident for this section: its bytes when it holds them, and
    /// each decoded group once, since the IPC reader copies a group's body
    /// into its arrays, and the runs kept as rows of their own with their
    /// slots. (The arrays themselves report that shared body
    /// once per array, so they are not what is summed here.) A section
    /// read through the cache costs its header and the groups decoded so
    /// far.
    pub fn resident_bytes(&self) -> usize {
        self.source.load().resident_bytes()
            + self
                .cells
                .cells
                .iter()
                .zip(&self.groups)
                .filter(|(cell, _)| cell.decoded_now())
                .map(|(_, (_, length))| *length)
                .sum::<usize>()
            + self.runs.get().map_or(0, |runs| {
                size_of_val(&*runs.slots)
                    + runs
                        .slots
                        .iter()
                        .filter_map(OnceLock::get)
                        .map(|run| run.rows.arrays_size())
                        .sum::<usize>()
            })
    }

    /// Group `index`, decoded on first use and checked against the
    /// directory: a run that reaches past the group's rows makes the whole
    /// group read as no statistics, since the directory and the group
    /// disagree and neither can be trusted. That is kept, and logged once.
    ///
    /// A group whose bytes cannot be read back from the cache or storage
    /// (the file or object is gone or unreachable, or does not hold what it
    /// held when verified) reads as no statistics too, but is not kept: a
    /// later read tries again, so a handle recovers once it is back. From
    /// the cache that is the next read; from storage it is the next read
    /// after [`STORED_READ_RETRY_AFTER`], or the next preload or
    /// readability check, so a section whose object is unreachable does not
    /// cost a request per row. Logged once per run of failures.
    fn group(&self, index: usize, column: FieldId) -> Option<GroupRef<'_>> {
        let cell = self.cells.cells.get(index)?;
        if let Some(group) = Self::group_ref(cell) {
            return Some(group);
        }
        if cell.defect.get().is_some() || cell.waiting_to_retry() {
            return None;
        }
        let _reading = cell.reading.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(group) = Self::group_ref(cell) {
            return Some(group);
        }
        if cell.defect.get().is_some() || cell.waiting_to_retry() {
            return None;
        }
        let (offset, length) = self.groups[index];
        let source = self.source.load_full();
        let bytes = source.read(&self.groups, index, offset, length);
        let group = self.fill_group(index, bytes, source.reads_remotely(), &[column])?;
        Some(match cell.decoded.get() {
            Some(kept) => GroupRef::Kept(kept),
            None => GroupRef::Passing(group),
        })
    }

    /// `cell`'s decoded group, kept or passing, for a read of it.
    fn group_ref(cell: &GroupCell) -> Option<GroupRef<'_>> {
        match cell.decoded.get() {
            Some(kept) => Some(GroupRef::Kept(kept)),
            None => cell.passing_group().map(GroupRef::Passing),
        }
    }

    /// `cell`'s decoded group, kept or passing, for a hold of it.
    fn kept(&self, cell: &GroupCell) -> Option<Arc<Group>> {
        cell.decoded.get().cloned().or_else(|| cell.passing_group())
    }

    /// Record the read `result` of group `index` in its cell and return the
    /// group when it read and decodes. The caller holds the cell's `reading`
    /// lock. A failed read is not kept, so a later read tries again: the
    /// next one when the source is local, and when it is storage
    /// (`remote`), a per-row read only after [`STORED_READ_RETRY_AFTER`].
    fn fill_group(
        &self,
        index: usize,
        result: Result<Bytes, SummariesError>,
        remote: bool,
        wanted: &[FieldId],
    ) -> Option<Arc<Group>> {
        let cell = self.cells.cells.get(index)?;
        let bytes = match result {
            Ok(bytes) => bytes,
            Err(error) => {
                cell.record_read(remote);
                if !cell.read_failed.swap(true, Ordering::AcqRel) {
                    warn!(%error, group = index, "summaries section group could not be read");
                }
                return None;
            }
        };
        cell.record_read(false);
        cell.read_failed.store(false, Ordering::Release);
        match self.decode_checked(index, &bytes) {
            Ok(group) => {
                let group = self.keep(index, group, bytes.len(), wanted);
                if cell.decoded.get().is_none() {
                    self.learn_slices(index, &bytes);
                }
                Some(group)
            }
            Err(error) => {
                warn!(%error, group = index, "summaries section group does not decode");
                let _ = cell.defect.set(error);
                None
            }
        }
    }

    /// Keep group `index`, decoded from `bytes` bytes, in its cell, counted
    /// against the section's budget ([`GroupSource::heap_budget`]). While
    /// the process is past the group line ([`HeapBudget::keeps_group`]) the
    /// group passes through the cell instead, while someone holds it, so
    /// readers holding it together share one decode, and the runs of
    /// `wanted` in it are kept as rows of their own where the budget lets
    /// them ([`Self::keep_runs`]). The caller holds the cell's `reading`
    /// lock and found nothing kept under it, so this is the one decode kept.
    fn keep(&self, index: usize, group: Group, bytes: usize, wanted: &[FieldId]) -> Arc<Group> {
        let cell = &self.cells.cells[index];
        let budget = self.bind_budget(self.source.load().heap_budget());
        #[cfg(test)]
        let group = {
            budget.count_decoded(bytes as u64);
            Group {
                _live: Some(LiveDecoded {
                    budget,
                    bytes: bytes as u64,
                }),
                ..group
            }
        };
        let group = Arc::new(Group {
            budget: Some(budget),
            ..group
        });
        if budget.keeps_group(bytes as u64) {
            let _ = cell.decoded.set(Arc::clone(&group));
        } else {
            *cell.passing.lock().unwrap_or_else(PoisonError::into_inner) = Arc::downgrade(&group);
            self.keep_runs(index, &group, bytes, wanted, budget);
        }
        group
    }

    /// Keep each run of `wanted` in group `index`, decoded past the group
    /// line from `bytes` bytes, as rows of its own, where `budget` lets it
    /// ([`HeapBudget::keep_run`]): a later read of the run reads them, and
    /// decodes nothing. The run is let in on its share of `bytes` and
    /// counted at the size of its copy. The first copy of a run is kept.
    fn keep_runs(
        &self,
        index: usize,
        group: &Group,
        bytes: usize,
        wanted: &[FieldId],
        budget: &'static HeapBudget,
    ) {
        let rows = group.superfile.len().max(1) as u64;
        let mut kept = 0;
        for run in self.runs_of(wanted) {
            let entry = self.directory[run];
            if entry.group as usize != index || self.kept_run(run).is_some() {
                continue;
            }
            let share = (bytes as u64).saturating_mul(u64::from(entry.row_count)) / rows;
            if !budget.may_keep_run(share) {
                continue;
            }
            let Some(slots) = self.run_slots(budget) else {
                return;
            };
            let rows = group.rows(entry.row_start as usize, entry.row_count as usize, budget);
            let Some(charge) = budget.keep_run(rows.arrays_size() as u64) else {
                continue;
            };
            kept += usize::from(
                slots.slots[run]
                    .set(Box::new(KeptRun {
                        rows,
                        _charge: charge,
                    }))
                    .is_ok(),
            );
        }
        if kept > 0 {
            debug!(
                group = index,
                kept,
                statistics_run_bytes = budget.run_bytes(),
                "statistics runs kept past the group line"
            );
        }
    }

    /// The section's run slots, made and counted against `budget` on the
    /// first kept run; `None` when the budget does not let them be made.
    fn run_slots(&self, budget: &'static HeapBudget) -> Option<&RunSlots> {
        if let Some(slots) = self.runs.get() {
            return Some(slots);
        }
        let bytes = self.directory.len() * size_of::<OnceLock<Box<KeptRun>>>();
        let charge = budget.keep_run(bytes as u64)?;
        Some(self.runs.get_or_init(|| {
            Box::new(RunSlots {
                slots: (0..self.directory.len()).map(|_| OnceLock::new()).collect(),
                _charge: charge,
            })
        }))
    }

    /// Directory run `run`'s rows, when kept as rows of their own.
    fn kept_run(&self, run: usize) -> Option<&KeptRun> {
        self.runs.get()?.slots.get(run)?.get().map(|run| &**run)
    }

    /// How many directory runs the section keeps as rows of their own.
    #[cfg(test)]
    pub(crate) fn kept_runs(&self) -> usize {
        self.runs.get().map_or(0, |runs| {
            runs.slots.iter().filter(|run| run.get().is_some()).count()
        })
    }

    /// Learn group `index`'s slices from its whole `bytes`, read and decoded past the group line
    /// and checked against its hash, when the section is cached and the group is large enough.
    /// The caller holds the cell's `reading` lock, so the group learns once.
    fn learn_slices(&self, index: usize, bytes: &[u8]) {
        let cell = &self.cells.cells[index];
        if !self.slices_any.load(Ordering::Acquire)
            || bytes.len() < SLICE_FLOOR_BYTES
            || cell.slices.get().is_some()
            || self.source.load().cached_pin().is_none()
        {
            return;
        }
        #[cfg(test)]
        cell.learns.fetch_add(1, Ordering::Relaxed);
        let budget = self.heap_budget();
        let _ = cell
            .slices
            .set(GroupSlices::learn(index, bytes, &self.directory, budget));
    }

    /// Whether this call is past the group line for reads by slices, asked once a call: `line`
    /// holds the answer from the first ask. A section that cannot slice never asks.
    fn past_line(&self, line: &OnceCell<bool>) -> bool {
        *line.get_or_init(|| {
            #[cfg(test)]
            self.line_asks.fetch_add(1, Ordering::Relaxed);
            self.slices_any.load(Ordering::Acquire) && self.heap_budget().past_group_line()
        })
    }

    /// The source and group `index`'s slices, when it reads by slices: it has learned them, and
    /// the process is past the group line, so a read of the whole group would not be kept.
    fn slicing(
        &self,
        index: usize,
        line: &OnceCell<bool>,
    ) -> Option<(Arc<GroupSource>, &GroupSlices)> {
        if !self.slices_any.load(Ordering::Acquire) {
            return None;
        }
        #[cfg(test)]
        self.slice_lookups.fetch_add(1, Ordering::Relaxed);
        let slices = self.cells.cells.get(index)?.slices.get()?.as_ref()?;
        if !self.past_line(line) {
            return None;
        }
        let source = self.source.load_full();
        source.cached_pin()?;
        Some((source, slices))
    }

    /// Whether a read of group `index`'s bounds reads only their blocks
    /// ([`Self::float_bounds_of`]): the group reads by slices ([`Self::slicing`]), is not
    /// decoded now, and its superfile rows and bounds are at most 1/8 of its bytes.
    fn slices(&self, index: usize, line: &OnceCell<bool>) -> bool {
        let Some((_, slices)) = self.slicing(index, line) else {
            return false;
        };
        let decoded = self
            .cells
            .cells
            .get(index)
            .is_none_or(GroupCell::decoded_now);
        !decoded
            && slices
                .bounds_bytes
                .is_some_and(|bytes| bytes <= self.groups[index].1 / SLICE_DIVISOR)
    }

    /// Whether every group of `columns` reads its bounds by slices ([`Self::slices`]).
    pub(crate) fn slices_bounds_of(&self, columns: &[FieldId]) -> bool {
        let line = OnceCell::new();
        self.groups_of(columns)
            .all(|index| self.slices(index, &line))
    }

    /// The `(min, max)` of each of `columns` for the superfile at `row`, as
    /// [`ColumnStats::min_max_values`] reads them, from the blocks of each group's superfile rows
    /// and bounds alone; `None` when a read fails, and the caller reads them whole. For a caller
    /// that read [`Self::slices_bounds_of`] first. Holds nothing past the call.
    pub(crate) fn float_bounds_of(
        &self,
        row: u32,
        columns: &[FieldId],
    ) -> Option<HashMap<FieldId, Option<(ScalarValue, ScalarValue)>>> {
        let line = OnceCell::new();
        let mut groups: HashMap<usize, [ArrayRef; 3]> = HashMap::new();
        let mut bounds = HashMap::with_capacity(columns.len());
        for &column in columns {
            let first = self.directory.partition_point(|entry| entry.field < column);
            let mut found = None;
            for entry in self.directory[first..]
                .iter()
                .take_while(|entry| entry.field == column)
            {
                let index = entry.group as usize;
                let [superfiles, min, max] = match groups.entry(index) {
                    Entry::Occupied(read) => read.into_mut(),
                    Entry::Vacant(slot) => slot.insert(self.read_bounds(index, &line)?),
                };
                let (start, end) = run_range(entry);
                let superfiles = superfiles.as_any().downcast_ref::<UInt32Array>()?;
                if let Ok(at) = superfiles.values().get(start..end)?.binary_search(&row) {
                    let min = ScalarValue::try_from_array(min, start + at).ok();
                    let max = ScalarValue::try_from_array(max, start + at).ok();
                    found = Some(min.zip(max));
                    break;
                }
            }
            bounds.insert(column, found.flatten());
        }
        Some(bounds)
    }

    /// Group `index`'s superfile rows, mins and maxes, every row, read by slices.
    fn read_bounds(&self, index: usize, line: &OnceCell<bool>) -> Option<[ArrayRef; 3]> {
        let (source, slices) = self.slicing(index, line)?;
        let pin = source.cached_pin()?;
        let (offset, len) = self.groups[index];
        let read =
            pin.cache()
                .open_object(pin.hash())
                .map_err(SliceError::Io)
                .and_then(|file| {
                    let mut reader =
                        BlockReader::new(&file, offset, len, &slices.hashes, len / SLICE_DIVISOR);
                    let mut read = |name: &str| {
                        let array = slices.layout.array(name).ok_or_else(|| {
                            SliceError::Malformed(format!("a group without {name}"))
                        })?;
                        Ok::<_, SliceError>(make_array(array.read_rows(
                            &mut reader,
                            0,
                            slices.layout.rows,
                        )?))
                    };
                    Ok([read(SUPERFILE_FIELD)?, read(MIN_FIELD)?, read(MAX_FIELD)?])
                });
        read.map_err(|error| Self::slice_failed(pin, index, error))
            .ok()
    }

    /// The runs of `wanted` in group `index` read by slices as rows of their own, past the group
    /// line ([`Self::slicing`]): each kept where the budget lets it ([`HeapBudget::keep_run`]),
    /// else returned for the caller to hold, its bytes reserved until it drops. `None`, and the
    /// caller reads the group whole, when:
    ///  - the group is decoded already, or does not decode;
    ///  - the runs' blocks pass 1/8 of the group's bytes;
    ///  - a read fails.
    fn slice_runs(
        &self,
        index: usize,
        wanted: &[FieldId],
        line: &OnceCell<bool>,
    ) -> Option<Vec<(usize, Arc<Group>)>> {
        let (source, slices) = self.slicing(index, line)?;
        let pin = source.cached_pin()?;
        let cell = self.cells.cells.get(index)?;
        let (offset, len) = self.groups[index];
        let room = len / SLICE_DIVISOR;
        let runs: Vec<usize> = self
            .runs_of(wanted)
            .filter(|&run| self.directory[run].group as usize == index)
            .collect();
        let least: usize = runs
            .iter()
            .filter(|&&run| self.kept_run(run).is_none() && self.passing_run(run).is_none())
            .map(|&run| {
                let (start, end) = run_range(&self.directory[run]);
                slices
                    .layout
                    .names()
                    .filter(|&name| name != COLUMN_FIELD)
                    .filter_map(|name| slices.layout.array(name))
                    .map(|array| array.least_block_bytes(start / 8 * 8, end))
                    .fold(0usize, usize::saturating_add)
            })
            .fold(0usize, usize::saturating_add);
        if least > room {
            return None;
        }
        // Entries of runs whose holds dropped are swept here, so the map holds at most the runs
        // of the holds alive now and of this read.
        self.passing_runs
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .retain(|_, run| run.strong_count() > 0);
        let _reading = cell.reading.lock().unwrap_or_else(PoisonError::into_inner);
        if cell.decoded_now() || cell.defect.get().is_some() {
            return None;
        }
        let file = match pin.cache().open_object(pin.hash()) {
            Ok(file) => file,
            Err(error) => {
                Self::slice_failed(pin, index, SliceError::Io(error));
                return None;
            }
        };
        let budget = self.bind_budget(source.heap_budget());
        let mut reader = BlockReader::new(&file, offset, len, &slices.hashes, room);
        let mut held = Vec::new();
        let read = runs.into_iter().try_for_each(|run| {
            if self.kept_run(run).is_some() {
                return Ok(());
            }
            if let Some(group) = self.passing_run(run) {
                held.push((run, group));
                return Ok(());
            }
            let rows = self.read_run(&slices.layout, &mut reader, run)?;
            held.extend(
                self.keep_sliced(run, rows, budget)
                    .map(|group| (run, group)),
            );
            Ok(())
        });
        #[cfg(test)]
        cell.slice_bytes.fetch_add(reader.read, Ordering::Relaxed);
        if let Err(error) = read {
            Self::slice_failed(pin, index, error);
            return None;
        }
        #[cfg(test)]
        cell.slice_reads.fetch_add(1, Ordering::Relaxed);
        Some(held)
    }

    /// Directory run `run`'s rows of every array its group carries, read by slices.
    fn read_run(
        &self,
        layout: &GroupLayout,
        reader: &mut BlockReader<'_>,
        run: usize,
    ) -> Result<Group, SliceError> {
        let (start, end) = run_range(&self.directory[run]);
        let first = start / 8 * 8;
        let mut arrays: HashMap<&str, ArrayRef> = HashMap::new();
        for name in [
            SUPERFILE_FIELD,
            MIN_FIELD,
            MAX_FIELD,
            NULL_COUNT_FIELD,
            SUM_FIELD,
            HLL_FIELD,
            VALUE_COUNTS_FIELD,
        ] {
            if let Some(array) = layout.array(name) {
                let read = make_array(array.read_rows(reader, first, end)?);
                arrays.insert(name, make_array(copied(&read, start - first, end - start)));
            }
        }
        group_from(|name| arrays.get(name).cloned())
            .map_err(|error| SliceError::Malformed(error.to_string()))
    }

    /// Keep `rows`, run `run`'s read by slices, where `budget` lets it, as a run decoded past the
    /// line is kept ([`Self::keep_runs`]); else the rows, reserved, for the caller to hold.
    fn keep_sliced(
        &self,
        run: usize,
        rows: Group,
        budget: &'static HeapBudget,
    ) -> Option<Arc<Group>> {
        let bytes = rows.arrays_size() as u64;
        if let Some(slots) = self.run_slots(budget)
            && let Some(charge) = budget.keep_run(bytes)
        {
            let _ = slots.slots[run].set(Box::new(KeptRun {
                rows: Group {
                    budget: Some(budget),
                    ..rows
                },
                _charge: charge,
            }));
            return None;
        }
        let group = Arc::new(Group {
            budget: Some(budget),
            _reserved: Some(budget.reserve(bytes)),
            ..rows
        });
        self.passing_runs
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .insert(run, Arc::downgrade(&group));
        Some(group)
    }

    /// Run `run`'s rows read by slices, while a reader holds them.
    fn passing_run(&self, run: usize) -> Option<Arc<Group>> {
        if !self.slices_any.load(Ordering::Acquire) {
            return None;
        }
        #[cfg(test)]
        self.slice_lookups.fetch_add(1, Ordering::Relaxed);
        // A run is read by slices only from a group that has learned them.
        let index = self.directory.get(run)?.group as usize;
        self.cells.cells.get(index)?.slices.get()?.as_ref()?;
        #[cfg(test)]
        self.passing_locks.fetch_add(1, Ordering::Relaxed);
        let mut passing = self
            .passing_runs
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let group = passing.get(&run)?.upgrade();
        if group.is_none() {
            passing.remove(&run);
        }
        group
    }

    /// A slice read of group `index` that failed: the caller reads the group whole. A block that
    /// changed since the section was verified removes the file, as a whole read's check does.
    fn slice_failed(pin: &CachePin, index: usize, error: SliceError) {
        match error {
            SliceError::Mismatch => {
                warn!(
                    group = index,
                    "a cached statistics block changed since it was verified; the file is removed"
                );
                pin.cache().remove(pin.hash());
            }
            SliceError::Io(error) => debug!(%error, group = index, "statistics slice read failed"),
            SliceError::OverBudget => {}
            SliceError::Malformed(error) => {
                debug!(%error, group = index, "statistics group read whole: its slices do not read")
            }
        }
    }

    /// Read each group large enough to read by slices whole, keeping no run, as a first
    /// statement past the group line reads it, so each learns its block hashes; then start the
    /// decode count again from zero. How many groups have learned slices.
    #[cfg(test)]
    pub(crate) fn learn_large_groups(&self) -> usize {
        let large: Vec<usize> = (0..self.groups.len())
            .filter(|&index| self.groups[index].1 >= SLICE_FLOOR_BYTES)
            .collect();
        drop(self.decode_group_indices(large, &[], DecodeStop::default()));
        for cell in &self.cells.cells {
            cell.decodes.store(0, Ordering::Relaxed);
            cell.slice_reads.store(0, Ordering::Relaxed);
            cell.slice_bytes.store(0, Ordering::Relaxed);
        }
        self.slice_lookups.store(0, Ordering::Relaxed);
        self.cells
            .cells
            .iter()
            .filter(|cell| cell.slices.get().is_some_and(Option::is_some))
            .count()
    }

    /// How many times the section's runs were read by slices, a group's runs at a time.
    #[cfg(test)]
    pub(crate) fn group_slice_reads(&self) -> usize {
        self.cells
            .cells
            .iter()
            .map(|cell| cell.slice_reads.load(Ordering::Relaxed))
            .sum()
    }

    /// The block bytes read by slices of the section's groups, failed reads included.
    #[cfg(test)]
    pub(crate) fn group_slice_bytes(&self) -> usize {
        self.cells
            .cells
            .iter()
            .map(|cell| cell.slice_bytes.load(Ordering::Relaxed))
            .sum()
    }

    /// Decode group `index` from `bytes` and check it against the
    /// directory (see [`Self::group`]).
    fn decode_checked(&self, index: usize, bytes: &[u8]) -> Result<Group, SummariesError> {
        #[cfg(test)]
        if let Some(cell) = self.cells.cells.get(index) {
            cell.decodes.fetch_add(1, Ordering::Relaxed);
        }
        let group = decode_group(bytes)?;
        let rows = group.superfile.len();
        let run_past_the_group = self
            .directory
            .iter()
            .filter(|entry| entry.group as usize == index)
            .any(|entry| {
                (entry.row_start as usize)
                    .checked_add(entry.row_count as usize)
                    .is_none_or(|end| end > rows)
            });
        if run_past_the_group {
            return Err(SummariesError::Malformed(format!(
                "a directory run reaches past group {index}'s {rows} rows"
            )));
        }
        Ok(group)
    }
}

/// The rows `[start, end)` of a directory run in its group.
fn run_range(entry: &DirectoryEntry) -> (usize, usize) {
    let start = entry.row_start as usize;
    (start, start + entry.row_count as usize)
}

/// Read the head of the section cached under `hash`, `len` bytes long:
/// `(tables_bytes, hash of those bytes, head)`, where `tables_bytes` is
/// how many leading bytes hold the header and tables. `Ok(None)` when the
/// file cannot be read. Not verified: [`SummariesSection::open_cached`]
/// checks what this read against the whole file's hash.
fn read_cached_head(
    cache: &MetadataDiskCache,
    hash: &ContentHash,
    len: usize,
) -> Result<Option<(usize, ContentHash, Head)>, SummariesError> {
    let Ok(prefix) = cache.read_range(hash, 0, HEADER_BYTES.min(len)) else {
        return Ok(None);
    };
    let tables_end = head_length(&prefix)?;
    if tables_end > len {
        return Err(SummariesError::Truncated {
            what: "tables",
            needed: tables_end,
            had: len,
        });
    }
    let Ok(tables) = cache.read_range(hash, 0, tables_end) else {
        return Ok(None);
    };
    let head = parse_head(&tables, len)?;
    Ok(Some((tables_end, ContentHash::of(&tables), head)))
}

/// Parse the fixed-width start of a section from `reader`: the magic, the
/// version, the part id when the version carries one, and the counts.
fn parse_fixed_header(reader: &mut Reader<'_>) -> Result<FixedHeader, SummariesError> {
    if reader.take(MAGIC.len(), "magic")? != MAGIC {
        return Err(SummariesError::BadMagic);
    }
    let version = reader.u32("version")?;
    if version > VERSION {
        return Err(SummariesError::Version(version));
    }
    let part_id = if version == VERSION_WITHOUT_PART_ID {
        None
    } else {
        let id = reader.take(ID_BYTES, "part id")?;
        Some(PartId(Uuid::from_slice(id).map_err(|e| {
            SummariesError::Malformed(format!("part id: {e}"))
        })?))
    };
    Ok(FixedHeader {
        part_id,
        n_superfiles: reader.u32("superfile count")? as usize,
        n_entries: reader.u32("directory size")? as usize,
        n_groups: reader.u32("group count")? as usize,
    })
}

/// How many bytes of a section, whose first bytes are `prefix`, hold its
/// header and tables: what a reader of the header alone must read.
pub(crate) fn head_length(prefix: &[u8]) -> Result<usize, SummariesError> {
    let mut reader = Reader {
        bytes: prefix,
        at: 0,
    };
    let fixed = parse_fixed_header(&mut reader)?;
    Ok(fixed.tables_end(reader.at))
}

/// Parse a section's header, ids, directory and group table from `bytes`,
/// its first bytes, checking each group's range against `len`, the
/// section's whole length.
fn parse_head(bytes: &[u8], len: usize) -> Result<Head, SummariesError> {
    let mut reader = Reader { bytes, at: 0 };
    let fixed = parse_fixed_header(&mut reader)?;
    // The counts size the allocations below, so they are checked against
    // the bytes first: a malformed count must not reserve gigabytes.
    let tables_end = fixed.tables_end(reader.at);
    if tables_end > bytes.len() {
        return Err(SummariesError::Truncated {
            what: "tables",
            needed: tables_end,
            had: bytes.len(),
        });
    }
    let FixedHeader {
        part_id,
        n_superfiles,
        n_entries,
        n_groups,
    } = fixed;
    let mut superfile_ids = Vec::with_capacity(n_superfiles);
    for _ in 0..n_superfiles {
        let id = reader.take(ID_BYTES, "superfile id")?;
        superfile_ids.push(
            Uuid::from_slice(id)
                .map_err(|e| SummariesError::Malformed(format!("superfile id: {e}")))?,
        );
    }
    let mut directory = Vec::with_capacity(n_entries);
    for _ in 0..n_entries {
        let entry = DirectoryEntry {
            field: FieldId(reader.u32("directory field")?),
            group: reader.u32("directory group")?,
            row_start: reader.u32("directory row start")?,
            row_count: reader.u32("directory row count")?,
        };
        if entry.group as usize >= n_groups {
            return Err(SummariesError::Malformed(format!(
                "directory names group {} of {n_groups}",
                entry.group
            )));
        }
        directory.push(entry);
    }
    let mut groups = Vec::with_capacity(n_groups);
    for _ in 0..n_groups {
        let offset = reader.u64("group offset")? as usize;
        let length = reader.u64("group length")? as usize;
        let end = offset
            .checked_add(length)
            .ok_or_else(|| SummariesError::Malformed("group range overflows".to_string()))?;
        if end > len {
            return Err(SummariesError::Truncated {
                what: "group payload",
                needed: end,
                had: len,
            });
        }
        groups.push((offset, length));
    }
    Ok(Head {
        part_id,
        superfile_ids,
        directory,
        groups,
    })
}

/// A cursor over the fixed-width head of a section.
struct Reader<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize, what: &'static str) -> Result<&'a [u8], SummariesError> {
        let end = self.at + n;
        if end > self.bytes.len() {
            return Err(SummariesError::Truncated {
                what,
                needed: end,
                had: self.bytes.len(),
            });
        }
        let out = &self.bytes[self.at..end];
        self.at = end;
        Ok(out)
    }

    fn u32(&mut self, what: &'static str) -> Result<u32, SummariesError> {
        let bytes = self.take(U32_BYTES, what)?;
        Ok(u32::from_le_bytes(
            bytes.try_into().expect("four bytes were taken"),
        ))
    }

    fn u64(&mut self, what: &'static str) -> Result<u64, SummariesError> {
        let bytes = self.take(U64_BYTES, what)?;
        Ok(u64::from_le_bytes(
            bytes.try_into().expect("eight bytes were taken"),
        ))
    }
}

/// One group's batch as an IPC stream. `rows` are sorted by (column,
/// superfile) and share `data_type` as their bounds' type.
///
/// The bounds and the null counts are the group; the sums, the sketches
/// and the value tables are carried when they fit the group's 32-bit
/// offsets and left out, with a warning, when they do not: a group that
/// big has lost those statistics, not its bounds, and the commit goes on.
fn encode_group(data_type: &DataType, rows: &[SummaryRow<'_>]) -> Result<Vec<u8>, SummariesError> {
    let column = UInt32Array::from(rows.iter().map(|row| row.column.0).collect::<Vec<_>>());
    let superfile = UInt32Array::from(rows.iter().map(|row| row.superfile).collect::<Vec<_>>());
    let mins: Vec<ArrayRef> = rows.iter().map(|row| row.stats.min()).collect();
    let maxes: Vec<ArrayRef> = rows.iter().map(|row| row.stats.max()).collect();
    let min = concat(&as_dyn(&mins)).map_err(SummariesError::arrow)?;
    let max = concat(&as_dyn(&maxes)).map_err(SummariesError::arrow)?;
    let null_count = UInt64Array::from(
        rows.iter()
            .map(|row| row.stats.null_count())
            .collect::<Vec<_>>(),
    );

    let mut fields = vec![
        Field::new(COLUMN_FIELD, DataType::UInt32, false),
        Field::new(SUPERFILE_FIELD, DataType::UInt32, false),
        Field::new(MIN_FIELD, data_type.clone(), true),
        Field::new(MAX_FIELD, data_type.clone(), true),
        Field::new(NULL_COUNT_FIELD, DataType::UInt64, true),
    ];
    let mut arrays: Vec<ArrayRef> = vec![
        Arc::new(column),
        Arc::new(superfile),
        min,
        max,
        Arc::new(null_count),
    ];

    let sums: Vec<Option<ArrayRef>> = rows.iter().map(|row| row.stats.sum()).collect();
    if let Some(sum_type) = sums
        .iter()
        .flatten()
        .map(|sum| sum.data_type().clone())
        .next()
    {
        let null_sum = new_null_array(&sum_type, 1);
        let sums: Vec<ArrayRef> = sums
            .iter()
            .map(|sum| match sum {
                Some(sum) if sum.data_type() == &sum_type && sum.len() == 1 => Arc::clone(sum),
                _ => Arc::clone(&null_sum),
            })
            .collect();
        match concat(&as_dyn(&sums)) {
            Ok(array) => {
                fields.push(Field::new(SUM_FIELD, sum_type, true));
                arrays.push(array);
            }
            Err(error) => {
                warn!(%error, group = %data_type, "the group's sums do not encode; left out of the section");
            }
        }
    }

    let sketches: Vec<Option<&[u8]>> = rows.iter().map(|row| row.stats.sketch()).collect();
    if sketches.iter().any(Option::is_some) {
        let total: usize = sketches.iter().flatten().map(|bytes| bytes.len()).sum();
        if total > MAX_GROUP_OFFSET {
            warn!(group = %data_type, bytes = total, "the group's sketches pass the 32-bit offsets; left out of the section");
        } else {
            fields.push(Field::new(HLL_FIELD, DataType::Binary, true));
            arrays.push(Arc::new(BinaryArray::from(sketches)));
        }
    }

    if rows.iter().any(|row| row.stats.has_value_table()) {
        let mut items: Vec<ArrayRef> = Vec::new();
        let mut lengths: Vec<usize> = Vec::with_capacity(rows.len());
        let mut present: Vec<bool> = Vec::with_capacity(rows.len());
        let mut entries = 0usize;
        for row in rows {
            match row.stats.value_table_array(data_type) {
                Some(item) => {
                    entries = entries.saturating_add(item.len());
                    lengths.push(item.len());
                    present.push(true);
                    items.push(item);
                }
                None => {
                    lengths.push(0);
                    present.push(false);
                }
            }
        }
        let list = if entries > MAX_GROUP_OFFSET {
            warn!(group = %data_type, entries, "the group's value tables pass the 32-bit offsets; left out of the section");
            None
        } else if items.is_empty() {
            None
        } else {
            value_table_list(data_type, &items, lengths, present)
                .map_err(|error| {
                    warn!(%error, group = %data_type, "the group's value tables do not encode; left out of the section");
                })
                .ok()
        };
        if let Some((field, list)) = list {
            fields.push(field);
            arrays.push(list);
        }
    }

    let schema = Arc::new(Schema::new(fields));
    let batch = RecordBatch::try_new(Arc::clone(&schema), arrays).map_err(SummariesError::arrow)?;
    let mut out = Vec::new();
    {
        let mut writer = StreamWriter::try_new_with_options(&mut out, &schema, stats_ipc_options())
            .map_err(SummariesError::arrow)?;
        writer.write(&batch).map_err(SummariesError::arrow)?;
        writer.finish().map_err(SummariesError::arrow)?;
    }
    Ok(out)
}

/// The value-table column of a group: one list item per row, each a
/// struct of values and counts, from the per-row items.
fn value_table_list(
    data_type: &DataType,
    items: &[ArrayRef],
    lengths: Vec<usize>,
    present: Vec<bool>,
) -> Result<(Field, ArrayRef), SummariesError> {
    let items = concat(&as_dyn(items)).map_err(SummariesError::arrow)?;
    let item_field = Arc::new(Field::new(
        ITEM_FIELD,
        DataType::Struct(value_table_fields(data_type)),
        false,
    ));
    let list = ListArray::try_new(
        Arc::clone(&item_field),
        OffsetBuffer::<i32>::from_lengths(lengths),
        items,
        Some(NullBuffer::from(present)),
    )
    .map_err(SummariesError::arrow)?;
    Ok((
        Field::new(VALUE_COUNTS_FIELD, DataType::List(item_field), true),
        Arc::new(list),
    ))
}

/// The arrays as `concat` takes them.
fn as_dyn(arrays: &[ArrayRef]) -> Vec<&dyn Array> {
    arrays.iter().map(AsRef::as_ref).collect()
}

/// A group's IPC stream back to its arrays.
/// Whether a section read through `source` may read a group by slices: it is cached, and one of
/// its `groups` is [`SLICE_FLOOR_BYTES`] or more.
fn may_slice(source: &GroupSource, groups: &[(usize, usize)]) -> bool {
    source.cached_pin().is_some() && groups.iter().any(|&(_, len)| len >= SLICE_FLOOR_BYTES)
}

fn decode_group(bytes: &[u8]) -> Result<Group, SummariesError> {
    let reader = StreamReader::try_new(Cursor::new(bytes), None).map_err(SummariesError::arrow)?;
    let batches: Vec<RecordBatch> = reader
        .collect::<Result<Vec<_>, _>>()
        .map_err(SummariesError::arrow)?;
    if batches.len() != 1 {
        return Err(SummariesError::Malformed(format!(
            "a group holds one batch, found {}",
            batches.len()
        )));
    }
    let batch = &batches[0];
    let column_by_name = |name: &str| -> Option<ArrayRef> {
        batch
            .schema()
            .index_of(name)
            .ok()
            .map(|i| Arc::clone(batch.column(i)))
    };
    match column_by_name(COLUMN_FIELD) {
        Some(column) if column.data_type() == &DataType::UInt32 => group_from(column_by_name),
        Some(_) => Err(SummariesError::Malformed(
            "column ids are not UInt32".into(),
        )),
        None => Err(SummariesError::Malformed(format!(
            "a group without {COLUMN_FIELD}"
        ))),
    }
}

/// A group from its arrays, each found by name: a decoded batch's, or a run's read by slices.
fn group_from(array: impl Fn(&str) -> Option<ArrayRef>) -> Result<Group, SummariesError> {
    let required = |name: &'static str| -> Result<ArrayRef, SummariesError> {
        array(name).ok_or_else(|| SummariesError::Malformed(format!("a group without {name}")))
    };
    let superfile = required(SUPERFILE_FIELD)?
        .as_any()
        .downcast_ref::<UInt32Array>()
        .cloned()
        .ok_or_else(|| SummariesError::Malformed("superfile rows are not UInt32".into()))?;
    let null_count = required(NULL_COUNT_FIELD)?
        .as_any()
        .downcast_ref::<UInt64Array>()
        .cloned()
        .ok_or_else(|| SummariesError::Malformed("null counts are not UInt64".into()))?;
    let hll = match array(HLL_FIELD) {
        Some(array) => Some(
            array
                .as_any()
                .downcast_ref::<BinaryArray>()
                .cloned()
                .ok_or_else(|| SummariesError::Malformed("sketches are not Binary".into()))?,
        ),
        None => None,
    };
    let value_counts = match array(VALUE_COUNTS_FIELD) {
        Some(array) => Some(
            array
                .as_any()
                .downcast_ref::<ListArray>()
                .cloned()
                .ok_or_else(|| SummariesError::Malformed("value tables are not a List".into()))?,
        ),
        None => None,
    };
    let searchable = unchecked_tables(value_counts.as_ref(), superfile.len());
    Ok(Group {
        superfile,
        min: required(MIN_FIELD)?,
        max: required(MAX_FIELD)?,
        null_count,
        sum: array(SUM_FIELD),
        hll,
        value_counts,
        #[cfg(test)]
        _live: None,
        values_sketches: Mutex::default(),
        budget: None,
        searchable,
        _reserved: None,
    })
}

/// Rows for the encoder from entries' statistics, read in place: every
/// column of every entry, with the entry's position as the superfile
/// row. An entry that reads its statistics from an earlier section hands
/// the encoder that section's rows, which it carries over array for
/// array; nothing is decoded to be encoded again.
pub fn rows_from_entries(entries: &[Arc<SuperfileEntry>]) -> Vec<SummaryRow<'_>> {
    let mut rows = Vec::new();
    for (superfile, entry) in entries.iter().enumerate() {
        for (column, stats) in entry.scalar_stats.columns() {
            rows.push(SummaryRow {
                column,
                superfile: superfile as u32,
                stats,
            });
        }
    }
    rows
}

/// Sections read through a metadata cache whose decoded groups count against a test budget, for
/// tests across the manifest and query layers.
#[cfg(test)]
pub(crate) mod test_support {
    use std::{ptr, sync::Arc};

    use bytes::Bytes;
    use tempfile::TempDir;
    use uuid::Uuid;

    use super::{SummariesSection, rows_from_entries};
    use crate::supertable::{
        manifest::{
            ScalarStats, SuperfileEntry,
            disk_cache::MetadataDiskCache,
            part::{ContentHash, PartId},
        },
        reader_cache::disk::{HeapBudget, test_support::test_store},
    };

    /// Room for every test section in a metadata cache.
    const CACHE_BYTES: u64 = 1 << 20;

    /// A metadata cache beside a table cache counted against a budget, and the directories under
    /// both.
    pub(crate) struct BudgetedCache {
        _dirs: (TempDir, TempDir),
        pub(crate) cache: Arc<MetadataDiskCache>,
    }

    impl BudgetedCache {
        /// The directory the cache's files are in.
        pub(crate) fn files(&self) -> std::path::PathBuf {
            self._dirs.1.path().join("cache")
        }
    }

    /// A metadata cache whose sections count their decoded groups against `budget`.
    pub(crate) fn budgeted_cache(budget: &'static HeapBudget) -> BudgetedCache {
        budgeted_cache_of(budget, CACHE_BYTES)
    }

    /// [`budgeted_cache`] with room for `bytes` of sections.
    pub(crate) fn budgeted_cache_of(budget: &'static HeapBudget, bytes: u64) -> BudgetedCache {
        let (table_dir, store) = test_store();
        store.use_heap_budget(budget);
        let dir = TempDir::new().expect("tempdir");
        let cache =
            MetadataDiskCache::new(dir.path().join("cache"), bytes, Some(store)).expect("cache");
        assert!(cache.heap_budget().is_some_and(|it| ptr::eq(it, budget)));
        BudgetedCache {
            _dirs: (table_dir, dir),
            cache,
        }
    }

    /// The section encoded as `bytes`, put in `cache` and opened from it.
    pub(crate) async fn open_through(
        cache: &Arc<MetadataDiskCache>,
        bytes: &[u8],
    ) -> SummariesSection {
        let hash = ContentHash::of(bytes);
        assert!(cache.put(hash, Bytes::copy_from_slice(bytes)).await);
        SummariesSection::open_cached(cache, hash)
            .expect("open")
            .expect("the cache holds the section")
    }

    /// The summaries section a commit writes over `entries`, encoded.
    pub(crate) fn section_bytes(entries: &[Arc<SuperfileEntry>]) -> Vec<u8> {
        let ids: Vec<Uuid> = entries.iter().map(|entry| entry.superfile_id).collect();
        SummariesSection::encode(PartId::new_v4(), &ids, rows_from_entries(entries))
            .expect("encode")
    }

    /// `entries` as a commit hands them to readers: each reading its row of one section written
    /// over all of them and opened from `cache`. Returns the section too, so a test can watch it.
    pub(crate) async fn sectioned_through(
        cache: &Arc<MetadataDiskCache>,
        entries: &[Arc<SuperfileEntry>],
    ) -> (Vec<Arc<SuperfileEntry>>, Arc<SummariesSection>) {
        let section = Arc::new(open_through(cache, &section_bytes(entries)).await);
        (reading(entries, &section), section)
    }

    /// `entries`, each reading its row of `section`.
    pub(crate) fn reading(
        entries: &[Arc<SuperfileEntry>],
        section: &Arc<SummariesSection>,
    ) -> Vec<Arc<SuperfileEntry>> {
        entries
            .iter()
            .enumerate()
            .map(|(row, entry)| {
                Arc::new(SuperfileEntry {
                    scalar_stats: ScalarStats::Section {
                        section: Arc::clone(section),
                        row: row as u32,
                    },
                    ..(**entry).clone()
                })
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use std::{
        fs,
        iter::repeat_n,
        slice,
        sync::{
            atomic::{AtomicUsize, Ordering},
            mpsc,
        },
        thread,
        time::Duration,
    };

    use arrow_array::{
        BooleanArray, Decimal128Array, Float64Array, Int64Array, LargeStringArray, StringArray,
        UInt16Array,
    };
    use tempfile::TempDir;

    use super::*;
    use crate::{
        storage::LocalFsStorageProvider,
        supertable::{
            manifest::summaries::test_support::{
                BudgetedCache, budgeted_cache, budgeted_cache_of, open_through,
            },
            query::provider::DistinctFold,
            reader_cache::disk::HeapBudget,
        },
        test_helpers::fault_storage::{FaultOp, FaultStorage},
    };

    /// Room for every test section in a metadata cache.
    const TEST_CACHE_BUDGET_BYTES: u64 = 1 << 20;
    /// GetRange calls a test counts before it stops counting.
    const GROUP_READ_PROBES: usize = 4;
    /// How long a test holds the first range read open, so a second load
    /// arrives while it is in flight.
    const SLOW_READ: Duration = Duration::from_millis(200);
    /// Loads a test starts at once.
    const LOADS_TOGETHER: usize = 2;
    /// Far longer than a stopped hold takes to return when it waits on nothing.
    const STOPPED_HOLD_RETURNS_WITHIN: Duration = Duration::from_secs(5);

    /// Build the statistics of one column from an array, as the writer
    /// does.
    fn stats_of(array: ArrayRef) -> ScalarStatsAgg {
        ScalarStatsAgg::from_column(&array).expect("a type with statistics")
    }

    fn ids(n: usize) -> Vec<Uuid> {
        (0..n).map(|i| Uuid::from_u128(i as u128 + 1)).collect()
    }

    /// The part the test sections are written for.
    fn part() -> PartId {
        PartId(Uuid::from_u128(0xabc))
    }

    const AMOUNT: FieldId = FieldId(3);
    const KIND: FieldId = FieldId(7);
    const FLAG: FieldId = FieldId(9);
    const RATIO: FieldId = FieldId(11);
    const EMPTY: FieldId = FieldId(12);
    const ONLY_SECOND: FieldId = FieldId(20);

    /// Statistics the test rows borrow from: `(column, superfile, stats)`.
    #[derive(Clone)]
    struct Owned(Vec<(FieldId, u32, ScalarStatsAgg)>);

    impl Owned {
        /// The rows for the encoder, each borrowing its statistics here.
        fn rows(&self) -> Vec<SummaryRow<'_>> {
            self.0
                .iter()
                .map(|(column, superfile, stats)| SummaryRow {
                    column: *column,
                    superfile: *superfile,
                    stats: ColumnStats::Inline(stats),
                })
                .collect()
        }
    }

    /// Two superfiles of mixed columns, one column only in the second.
    fn two_superfiles() -> (Vec<Uuid>, Owned) {
        let first: Vec<(FieldId, ScalarStatsAgg)> = vec![
            (
                AMOUNT,
                stats_of(Arc::new(Int64Array::from(vec![Some(3), None, Some(9)]))),
            ),
            (
                KIND,
                stats_of(Arc::new(StringArray::from(vec!["a", "b", "a"]))),
            ),
            (
                FLAG,
                stats_of(Arc::new(BooleanArray::from(vec![true, false, true]))),
            ),
            (
                RATIO,
                stats_of(Arc::new(Float64Array::from(vec![0.5, 1.5]))),
            ),
            (
                EMPTY,
                stats_of(Arc::new(Int64Array::from(vec![None::<i64>, None]))),
            ),
        ];
        let second: Vec<(FieldId, ScalarStatsAgg)> = vec![
            (AMOUNT, stats_of(Arc::new(Int64Array::from(vec![10, 20])))),
            (KIND, stats_of(Arc::new(StringArray::from(vec!["z"])))),
            (FLAG, stats_of(Arc::new(BooleanArray::from(vec![false])))),
            (
                ONLY_SECOND,
                stats_of(Arc::new(Int64Array::from(vec![1, 2, 3]))),
            ),
        ];
        let mut owned = Vec::new();
        for (superfile, columns) in [first, second].into_iter().enumerate() {
            for (column, stats) in columns {
                owned.push((column, superfile as u32, stats));
            }
        }
        (ids(2), Owned(owned))
    }

    #[test]
    fn a_section_round_trips_every_statistic_by_column() {
        let (ids, owned) = two_superfiles();
        let expected = owned.0.clone();
        let bytes = SummariesSection::encode(part(), &ids, owned.rows()).expect("encode");
        let section = SummariesSection::parse(Bytes::from(bytes)).expect("parse");
        assert_eq!(section.superfile_ids(), ids.as_slice());
        assert_eq!(section.part_id(), Some(part()));
        for (column, superfile, stats) in &expected {
            let back = section
                .stat(*superfile, *column)
                .unwrap_or_else(|| panic!("column {column:?} of superfile {superfile}"));
            assert_eq!(&back, stats, "column {column:?} of superfile {superfile}");
        }
        // Columns a superfile does not hold, and columns nobody holds.
        assert!(section.stat(0, ONLY_SECOND).is_none());
        assert!(section.stat(1, RATIO).is_none());
        assert!(section.stat(1, EMPTY).is_none());
        assert!(section.stat(0, FieldId(99)).is_none());
        assert!(section.stat(5, AMOUNT).is_none(), "no such row");
        let columns: Vec<FieldId> = section.columns().collect();
        assert_eq!(columns, vec![AMOUNT, KIND, FLAG, RATIO, EMPTY, ONLY_SECOND]);
    }

    #[test]
    fn a_column_row_reads_each_statistic_in_place() {
        let (ids, owned) = two_superfiles();
        let bytes = SummariesSection::encode(part(), &ids, owned.rows()).expect("encode");
        let section = SummariesSection::parse(Bytes::from(bytes)).expect("parse");
        let amount = section.column(0, AMOUNT).expect("amount of the first");
        assert_eq!(
            amount.min_max_values(),
            Some((ScalarValue::Int64(Some(3)), ScalarValue::Int64(Some(9))))
        );
        assert_eq!(amount.null_count(), Some(1));
        assert!(!amount.all_null());
        let sum = amount.sum().expect("integers sum");
        assert_eq!(
            ScalarValue::try_from_array(&sum, 0).expect("one row"),
            ScalarValue::Int64(Some(12))
        );
        // Two distinct values: counted exactly, so no sketch, and the
        // table's own sketch is the column's register for register.
        assert!(amount.sketch().is_none());
        let table = amount.value_counts().expect("a value table");
        assert_eq!(table.entries().len(), 2);
        let from_table = amount.values_sketch().expect("the table sketches");
        let from_values: ArrayRef = Arc::new(Int64Array::from(vec![3, 9]));
        let from_values = column_hll(&[from_values]).expect("values sketch");
        assert_eq!(from_table.as_bytes(), from_values.as_bytes());
        assert_eq!(amount.stats(), section.row_map(0)[&AMOUNT]);
        let columns: Vec<FieldId> = section
            .row_columns(0)
            .into_iter()
            .map(|(column, _)| column)
            .collect();
        assert_eq!(columns, vec![AMOUNT, KIND, FLAG, RATIO, EMPTY]);

        let empty = section.column(0, EMPTY).expect("the null column");
        assert!(empty.all_null());
        assert_eq!(empty.null_count(), Some(2));
        assert!(empty.sketch().is_none() && empty.values_sketch().is_none());
        assert!(empty.value_counts().is_none());
        assert!(section.column(0, ONLY_SECOND).is_none());
    }

    #[test]
    fn a_section_names_its_part_and_a_rebuild_differs_by_it() {
        let (ids, owned) = two_superfiles();
        let first = SummariesSection::encode(part(), &ids, owned.rows()).expect("encode");
        let rebuilt = PartId(Uuid::from_u128(0xdef));
        let second = SummariesSection::encode(rebuilt, &ids, owned.rows()).expect("encode");
        assert_ne!(ContentHash::of(&first), ContentHash::of(&second));
        assert_eq!(
            SummariesSection::parse(Bytes::from(second))
                .expect("parse")
                .part_id(),
            Some(rebuilt)
        );
    }

    /// A version 1 section, from before the part id was carried, reads
    /// as one with no part id: the same bytes less the id, with the
    /// group table's offsets moved up by its width.
    #[test]
    fn a_section_from_before_the_part_id_still_reads() {
        let (ids, owned) = two_superfiles();
        let expected = owned.0.clone();
        let current = SummariesSection::encode(part(), &ids, owned.rows()).expect("encode");
        let counts_at = MAGIC.len() + U32_BYTES + ID_BYTES;
        let n_superfiles = u32::from_le_bytes(
            current[counts_at..counts_at + U32_BYTES]
                .try_into()
                .expect("four bytes"),
        ) as usize;
        let n_entries = u32::from_le_bytes(
            current[counts_at + U32_BYTES..counts_at + 2 * U32_BYTES]
                .try_into()
                .expect("four bytes"),
        ) as usize;
        let n_groups = u32::from_le_bytes(
            current[counts_at + 2 * U32_BYTES..counts_at + 3 * U32_BYTES]
                .try_into()
                .expect("four bytes"),
        ) as usize;
        let mut legacy = Vec::with_capacity(current.len() - ID_BYTES);
        legacy.extend_from_slice(MAGIC);
        legacy.extend_from_slice(&VERSION_WITHOUT_PART_ID.to_le_bytes());
        legacy.extend_from_slice(&current[counts_at..]);
        let group_table_at = MAGIC.len()
            + 4 * U32_BYTES
            + n_superfiles * ID_BYTES
            + n_entries * DIRECTORY_ENTRY_BYTES;
        for group in 0..n_groups {
            let at = group_table_at + group * GROUP_ENTRY_BYTES;
            let offset =
                u64::from_le_bytes(legacy[at..at + U64_BYTES].try_into().expect("eight bytes"))
                    - ID_BYTES as u64;
            legacy[at..at + U64_BYTES].copy_from_slice(&offset.to_le_bytes());
        }
        let section = SummariesSection::parse(Bytes::from(legacy)).expect("parse");
        assert_eq!(section.part_id(), None);
        assert_eq!(section.superfile_ids(), ids.as_slice());
        for (column, superfile, stats) in &expected {
            assert_eq!(section.stat(*superfile, *column).as_ref(), Some(stats));
        }
    }

    #[test]
    fn a_row_map_holds_every_column_of_its_superfile() {
        let (ids, owned) = two_superfiles();
        let bytes = SummariesSection::encode(part(), &ids, owned.rows()).expect("encode");
        let section = SummariesSection::parse(Bytes::from(bytes)).expect("parse");
        let first = section.row_map(0);
        assert_eq!(first.len(), 5);
        assert!(first[&EMPTY].all_null());
        assert_eq!(first[&AMOUNT].null_count, Some(1));
        let second = section.row_map(1);
        assert_eq!(second.len(), 4);
        assert!(second.contains_key(&ONLY_SECOND));
        assert_eq!(section.row_of(ids[1]), Some(1));
        assert_eq!(section.row_of(Uuid::nil()), None);
        assert!(section.row_has_statistics(0) && section.row_has_statistics(1));
        assert!(!section.row_has_statistics(2), "no such row");
    }

    #[test]
    fn a_column_retyped_between_superfiles_reads_from_both_groups() {
        let ids = ids(2);
        let owned = Owned(vec![
            (AMOUNT, 0, stats_of(Arc::new(Int64Array::from(vec![1, 2])))),
            (
                AMOUNT,
                1,
                stats_of(Arc::new(StringArray::from(vec!["1", "2"]))),
            ),
        ]);
        let bytes = SummariesSection::encode(part(), &ids, owned.rows()).expect("encode");
        let section = SummariesSection::parse(Bytes::from(bytes)).expect("parse");
        assert_eq!(
            section.stat(0, AMOUNT).expect("int").min.data_type(),
            &DataType::Int64
        );
        assert_eq!(
            section.stat(1, AMOUNT).expect("text").min.data_type(),
            &DataType::Utf8
        );
    }

    #[test]
    fn an_empty_section_holds_nothing() {
        let bytes = SummariesSection::encode(part(), &ids(1), Vec::new()).expect("encode");
        let section = SummariesSection::parse(Bytes::from(bytes)).expect("parse");
        assert!(section.stat(0, AMOUNT).is_none());
        assert!(section.row_map(0).is_empty());
    }

    #[test]
    fn a_section_that_is_not_one_is_refused() {
        assert!(matches!(
            SummariesSection::parse(Bytes::from_static(b"nop")),
            Err(SummariesError::Truncated { .. })
        ));
        assert!(matches!(
            SummariesSection::parse(Bytes::from_static(b"nope")),
            Err(SummariesError::BadMagic)
        ));
        assert!(matches!(
            SummariesSection::parse(Bytes::from_static(b"XXXX\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0")),
            Err(SummariesError::BadMagic)
        ));
        let (ids, owned) = two_superfiles();
        let mut bytes = SummariesSection::encode(part(), &ids, owned.rows()).expect("encode");
        bytes.truncate(bytes.len() / 2);
        assert!(matches!(
            SummariesSection::parse(Bytes::from(bytes)),
            Err(SummariesError::Truncated { .. })
        ));
    }

    /// A section written by a later layout than this engine reads is
    /// refused by its version, which the loader turns into no statistics.
    #[test]
    fn a_section_from_a_newer_layout_is_refused_by_its_version() {
        let (ids, owned) = two_superfiles();
        let mut bytes = SummariesSection::encode(part(), &ids, owned.rows()).expect("encode");
        let newer = VERSION + 1;
        bytes[MAGIC.len()..MAGIC.len() + U32_BYTES].copy_from_slice(&newer.to_le_bytes());
        assert!(matches!(
            SummariesSection::parse(Bytes::from(bytes)),
            Err(SummariesError::Version(version)) if version == newer
        ));
    }

    /// A directory run that reaches past its group's rows is bad bytes;
    /// the group reads as no statistics, and nothing panics.
    #[test]
    fn a_directory_run_past_its_group_reads_as_no_statistics() {
        let (ids, owned) = two_superfiles();
        let mut bytes = SummariesSection::encode(part(), &ids, owned.rows()).expect("encode");
        // The first directory entry's row count, past the end of any group.
        let row_count_at = HEADER_BYTES + ids.len() * ID_BYTES + 3 * U32_BYTES;
        bytes[row_count_at..row_count_at + U32_BYTES].copy_from_slice(&u32::MAX.to_le_bytes());
        let section = SummariesSection::parse(Bytes::from(bytes)).expect("the head parses");
        let first_column = section.columns().next().expect("a column");
        assert!(section.column(0, first_column).is_none());
        assert!(section.stat(1, first_column).is_none());
        // Columns of other groups are untouched.
        assert!(section.column(0, KIND).is_some());
    }

    /// A row the encoder cannot write is left out, not fatal: the
    /// superfile reads as having no statistics for that column.
    #[test]
    fn a_row_that_cannot_be_written_is_left_out() {
        let (ids, mut owned) = two_superfiles();
        let first = owned.0[0].2.clone();
        let mismatched = ScalarStatsAgg {
            max: Arc::new(StringArray::from(vec!["z"])) as ArrayRef,
            ..first.clone()
        };
        owned.0.push((FieldId(40), 0, mismatched));
        owned.0.push((FieldId(41), 7, first));
        let bytes = SummariesSection::encode(part(), &ids, owned.rows()).expect("encode");
        let section = SummariesSection::parse(Bytes::from(bytes)).expect("parse");
        assert!(
            section.column(0, FieldId(40)).is_none(),
            "min and max differ in type"
        );
        assert!(
            section.column(0, FieldId(41)).is_none(),
            "no such superfile row"
        );
        assert!(
            section.column(0, AMOUNT).is_some(),
            "the other rows are written"
        );
    }

    /// Rows read from an earlier section are carried into a new one as
    /// they are, beside freshly decoded rows, and read back the same.
    #[test]
    fn rows_from_a_section_carry_into_the_next_one() {
        let (superfile_ids, owned) = two_superfiles();
        let earlier =
            SummariesSection::encode(part(), &superfile_ids, owned.rows()).expect("encode");
        let earlier = SummariesSection::parse(Bytes::from(earlier)).expect("parse");
        let third = stats_of(Arc::new(Int64Array::from(vec![Some(100), None])));
        let mut rows: Vec<SummaryRow<'_>> = Vec::new();
        for (column, superfile, _) in &owned.0 {
            rows.push(SummaryRow {
                column: *column,
                superfile: *superfile,
                stats: ColumnStats::Section(
                    earlier
                        .column(*superfile, *column)
                        .expect("the earlier section holds the row"),
                ),
            });
        }
        rows.push(SummaryRow {
            column: AMOUNT,
            superfile: 2,
            stats: ColumnStats::Inline(&third),
        });
        let next = SummariesSection::encode(PartId(Uuid::from_u128(0xdef)), &ids(3), rows)
            .expect("encode");
        let next = SummariesSection::parse(Bytes::from(next)).expect("parse");
        for (column, superfile, stats) in &owned.0 {
            assert_eq!(next.stat(*superfile, *column).as_ref(), Some(stats));
        }
        assert_eq!(next.stat(2, AMOUNT).as_ref(), Some(&third));
    }

    #[test]
    fn equal_rows_encode_to_equal_bytes() {
        let (ids, owned) = two_superfiles();
        let once = SummariesSection::encode(part(), &ids, owned.rows()).expect("encode");
        let mut reversed = owned.clone();
        reversed.0.reverse();
        let again = SummariesSection::encode(part(), &ids, reversed.rows()).expect("encode");
        assert_eq!(once, again, "row order does not change the bytes");
    }

    /// A metadata cache in a directory of its own, holding `bytes` under
    /// their hash.
    async fn cache_holding(bytes: &[u8]) -> (TempDir, Arc<MetadataDiskCache>, ContentHash) {
        let dir = TempDir::new().expect("tempdir");
        let cache = MetadataDiskCache::new(dir.path().join("cache"), TEST_CACHE_BUDGET_BYTES, None)
            .expect("cache");
        let hash = ContentHash::of(bytes);
        assert!(cache.put(hash, Bytes::copy_from_slice(bytes)).await);
        (dir, cache, hash)
    }

    /// Delete every file of the cache under `dir` from outside it, as an
    /// operator clearing disk would.
    fn delete_cache_files(dir: &TempDir) {
        for entry in fs::read_dir(dir.path().join("cache")).expect("cache dir") {
            fs::remove_file(entry.expect("entry").path()).expect("remove");
        }
    }

    /// A section opened from the cache holds no bytes and answers every
    /// statistic a section parsed whole does; its resident size is the
    /// groups it has decoded, not the section.
    #[tokio::test]
    async fn a_section_opened_from_the_cache_reads_as_one_parsed_whole() {
        let (ids, owned) = two_superfiles();
        let bytes = SummariesSection::encode(part(), &ids, owned.rows()).expect("encode");
        let (_dir, cache, hash) = cache_holding(&bytes).await;
        let whole = SummariesSection::parse(Bytes::from(bytes.clone())).expect("parse");
        let cached = SummariesSection::open_cached(&cache, hash)
            .expect("open")
            .expect("the cache holds the section");

        assert!(whole.holds_bytes());
        assert!(!cached.holds_bytes());
        assert_eq!(cached.part_id(), whole.part_id());
        assert_eq!(cached.superfile_ids(), whole.superfile_ids());
        assert_eq!(cached.resident_bytes(), 0, "the header alone");
        assert_eq!(whole.resident_bytes(), bytes.len());

        let amount = cached.stat(0, AMOUNT).expect("amount");
        assert_eq!(Some(amount), whole.stat(0, AMOUNT));
        let (_, int_group_length) = cached.groups[cached
            .directory
            .iter()
            .find(|entry| entry.field == AMOUNT)
            .expect("amount is in the directory")
            .group as usize];
        assert_eq!(
            cached.resident_bytes(),
            int_group_length,
            "one group decoded"
        );
        assert!(cached.resident_bytes() < bytes.len());

        for (column, superfile, stats) in &owned.0 {
            assert_eq!(cached.stat(*superfile, *column).as_ref(), Some(stats));
        }
        assert_eq!(cached.row_map(1), whole.row_map(1));
        assert!(cached.stat(0, ONLY_SECOND).is_none());
        assert!(cached.all_groups_readable());
        assert!(!cached.has_unreadable_group());
        assert_eq!(
            cached.resident_bytes(),
            whole.resident_bytes() - bytes.len()
        );
    }

    /// A section the cache does not hold opens as none, so the loader
    /// fetches it; one it holds short of its tables is refused.
    #[tokio::test]
    async fn a_section_the_cache_does_not_hold_whole_is_none_or_refused() {
        let (ids, owned) = two_superfiles();
        let bytes = SummariesSection::encode(part(), &ids, owned.rows()).expect("encode");
        let (_dir, cache, _) = cache_holding(&bytes).await;
        let other = ContentHash::of(b"another object");
        assert!(
            SummariesSection::open_cached(&cache, other)
                .expect("no error")
                .is_none()
        );

        let short = &bytes[..HEADER_BYTES + ids.len() * ID_BYTES];
        let short_hash = ContentHash::of(short);
        assert!(cache.put(short_hash, Bytes::copy_from_slice(short)).await);
        assert!(matches!(
            SummariesSection::open_cached(&cache, short_hash),
            Err(SummariesError::Truncated { what: "tables", .. })
        ));
    }

    /// A cache file gone before a group is read makes that group read as
    /// no statistics and marks the section as not readable whole; a group
    /// read before stays. The failure is not kept: once the file is back,
    /// as a later load of the section puts it, the group reads, and the
    /// section is readable whole again. A section parsed whole that then
    /// reads from the cache behaves as one opened from it.
    #[tokio::test]
    async fn a_group_whose_cache_file_is_gone_reads_as_no_statistics_until_it_is_back() {
        let (ids, owned) = two_superfiles();
        let bytes = SummariesSection::encode(part(), &ids, owned.rows()).expect("encode");
        let (dir, cache, hash) = cache_holding(&bytes).await;
        let section = SummariesSection::parse(Bytes::from(bytes.clone())).expect("parse");
        section.read_groups_from(cache.pin(hash).expect("cached"), None);
        assert!(!section.holds_bytes());
        let amount = section
            .stat(0, AMOUNT)
            .expect("read while the file is there");

        delete_cache_files(&dir);
        assert!(
            section.stat(0, KIND).is_none(),
            "its group was not yet read"
        );
        assert!(section.has_unreadable_group());
        assert!(!section.all_groups_readable());
        assert_eq!(
            section.stat(0, AMOUNT),
            Some(amount),
            "a decoded group stays"
        );
        assert!(section.stat(1, KIND).is_none(), "still gone");
        assert!(
            section.row_has_statistics(0),
            "the superfile still has the statistics of the groups read"
        );
        assert!(
            SummariesSection::open_cached(&cache, hash)
                .expect("no error")
                .is_none(),
            "a later open finds the cache without the section"
        );

        assert!(cache.put(hash, Bytes::from(bytes.clone())).await);
        assert_eq!(
            section.stat(1, KIND).as_ref(),
            Some(
                &owned
                    .0
                    .iter()
                    .find(|(c, s, _)| *c == KIND && *s == 1)
                    .expect("kind")
                    .2
            ),
            "the group is read again once the file is back"
        );
        assert!(section.all_groups_readable(), "every group read again");
        assert!(!section.has_unreadable_group());
    }

    /// Two encodings of one layout with other values, the same length:
    /// what a cache file that no longer holds what was verified, a crash's
    /// torn write or a corrupted block, can hold, and still decode.
    fn section_and_impostor() -> (Vec<u8>, Vec<u8>) {
        let ids = ids(2);
        let section = |first: i64, second: i64| {
            let owned = Owned(vec![
                (
                    AMOUNT,
                    0,
                    stats_of(Arc::new(Int64Array::from(vec![first, 9]))),
                ),
                (
                    AMOUNT,
                    1,
                    stats_of(Arc::new(Int64Array::from(vec![second, 20]))),
                ),
            ]);
            SummariesSection::encode(part(), &ids, owned.rows()).expect("encode")
        };
        let real = section(3, 10);
        let impostor = section(4, 11);
        assert_ne!(real, impostor);
        assert_eq!(real.len(), impostor.len(), "the same layout");
        (real, impostor)
    }

    /// A section whose object is stored, its bytes let go of, reads each
    /// group back by range and answers as the section parsed whole does. An
    /// object that changed under it reads as unreadable, never as the other
    /// object's values.
    #[tokio::test]
    async fn a_section_read_back_from_storage_reads_as_one_parsed_whole() {
        let (real, impostor) = section_and_impostor();
        let dir = TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(crate::storage::LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let uri = summaries_uri(&ContentHash::of(&real));
        storage
            .put_overwrite(&uri, Bytes::from(real.clone()))
            .await
            .expect("store");
        let whole = SummariesSection::parse(Bytes::from(real.clone())).expect("parse");
        let stored = SummariesSection::parse(Bytes::from(real.clone())).expect("parse");
        stored.read_groups_from_storage(Arc::clone(&storage), uri.clone(), None);
        assert!(!stored.holds_bytes());
        assert_eq!(stored.resident_bytes(), 0, "nothing decoded yet");
        assert_eq!(stored.stat(0, AMOUNT), whole.stat(0, AMOUNT));
        assert_eq!(stored.stat(1, AMOUNT), whole.stat(1, AMOUNT));
        assert!(stored.all_groups_readable());

        let changed = SummariesSection::parse(Bytes::from(real.clone())).expect("parse");
        changed.read_groups_from_storage(Arc::clone(&storage), uri.clone(), None);
        storage
            .put_overwrite(&uri, Bytes::from(impostor))
            .await
            .expect("overwrite");
        assert_eq!(
            changed.stat(0, AMOUNT),
            None,
            "not the impostor's statistics"
        );
        assert!(changed.has_unreadable_group());
        assert_eq!(
            stored.stat(0, AMOUNT),
            whole.stat(0, AMOUNT),
            "a decoded group stays"
        );
    }

    /// A section opened by its header alone learns every group's hash from
    /// one read of the groups together, so one failed range read leaves
    /// every group unread and a retry reads them all. A section whose
    /// object changed under the handle reads as unreadable, never as the
    /// other object's values.
    #[tokio::test]
    async fn a_header_only_open_reads_the_groups_together_once() {
        let (ids, owned) = two_superfiles();
        let real = SummariesSection::encode(part(), &ids, owned.rows()).expect("encode");
        let dir = TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(crate::storage::LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let uri = summaries_uri(&ContentHash::of(&real));
        storage
            .put_overwrite(&uri, Bytes::from(real.clone()))
            .await
            .expect("store");
        let hash = ContentHash::of(&real);
        let len = real.len();
        let tables_end = head_length(&real).expect("head");
        let head = Bytes::from(real[..tables_end].to_vec());
        let whole = SummariesSection::parse(Bytes::from(real.clone())).expect("parse");

        let faults = FaultStorage::wrap(Arc::clone(&storage));
        let faulty: Arc<dyn StorageProvider> = Arc::<FaultStorage>::clone(&faults);
        let opened = SummariesSection::open_stored(
            head.clone(),
            len,
            hash,
            Arc::clone(&faulty),
            uri.clone(),
        )
        .expect("open");
        assert!(!opened.holds_bytes(), "the groups read back from storage");

        faults.fail(FaultOp::GetRange, &uri, 1);
        let reads = Arc::new(AtomicUsize::new(0));
        for _ in 0..GROUP_READ_PROBES {
            let reads = Arc::clone(&reads);
            faults.before(FaultOp::GetRange, &uri, move || {
                reads.fetch_add(1, Ordering::SeqCst);
            });
        }
        assert_eq!(opened.stat(0, AMOUNT), None);
        assert_eq!(
            reads.load(Ordering::SeqCst),
            1,
            "one read fetched every group"
        );
        assert!(opened.has_unreadable_group());

        // A failed read from storage is not tried again by the next row's
        // read for a while, so a gone object does not cost a request per
        // row; a readability check, like a query's preload, tries at once.
        faults.clear();
        assert_eq!(opened.stat(0, AMOUNT), None, "a row read waits to retry");
        assert_eq!(reads.load(Ordering::SeqCst), 1, "no request for that row");
        assert!(opened.all_groups_readable());
        assert_eq!(opened.stat(0, AMOUNT), whole.stat(0, AMOUNT));
        assert_eq!(opened.stat(0, KIND), whole.stat(0, KIND));
        assert_eq!(opened.stat(0, FLAG), whole.stat(0, FLAG));
        assert_eq!(opened.stat(1, ONLY_SECOND), whole.stat(1, ONLY_SECOND));
        assert!(!opened.has_unreadable_group());

        // The same header and hash against an object whose groups changed:
        // the one read that learns the group hashes refuses it.
        let mut impostor = real;
        let last = impostor.len() - 1;
        impostor[last] ^= 0xff;
        storage
            .put_overwrite(&uri, Bytes::from(impostor))
            .await
            .expect("overwrite");
        let changed = SummariesSection::open_stored(head, len, hash, Arc::clone(&storage), uri)
            .expect("open");
        assert_eq!(changed.stat(0, AMOUNT), None);
        assert!(changed.has_unreadable_group());
    }

    /// Store `bytes` under the section's own uri in a fresh local storage,
    /// and return the storage, the uri and the directory that holds it.
    async fn stored_section(bytes: &[u8]) -> (TempDir, Arc<dyn StorageProvider>, String) {
        let dir = TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(crate::storage::LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let uri = summaries_uri(&ContentHash::of(bytes));
        storage
            .put_overwrite(&uri, Bytes::from(bytes.to_vec()))
            .await
            .expect("store");
        (dir, storage, uri)
    }

    /// A section opened by its header alone whose header names no group has
    /// no group read to check it against its content hash, so the
    /// readability check reads it and checks it: a header that is not the
    /// section's does not pass for a section with no statistics.
    #[tokio::test]
    async fn a_header_with_no_groups_is_checked_against_the_section_hash() {
        let (ids, _) = two_superfiles();
        let empty = SummariesSection::encode(part(), &ids, Vec::new()).expect("encode");
        let (_dir, storage, uri) = stored_section(&empty).await;
        let tables_end = head_length(&empty).expect("head");
        let head = Bytes::from(empty[..tables_end].to_vec());
        let open = |hash: ContentHash| {
            SummariesSection::open_stored(
                head.clone(),
                empty.len(),
                hash,
                Arc::clone(&storage),
                uri.clone(),
            )
            .expect("open")
        };

        let real = open(ContentHash::of(&empty));
        assert!(real.groups.is_empty(), "a section with no statistics");
        assert!(real.all_groups_readable());

        let other = open(ContentHash::of(b"another section"));
        assert!(
            !other.all_groups_readable(),
            "a header that does not hash to the section's hash is refused"
        );
    }

    /// Loads of the same groups arriving together fetch them once: the
    /// load that comes second waits for the first and finds them decoded.
    #[tokio::test]
    async fn loads_arriving_together_fetch_a_group_once() {
        let (ids, owned) = two_superfiles();
        let bytes = SummariesSection::encode(part(), &ids, owned.rows()).expect("encode");
        let (_dir, storage, uri) = stored_section(&bytes).await;
        let faults = FaultStorage::wrap(Arc::clone(&storage));
        let faulty: Arc<dyn StorageProvider> = Arc::<FaultStorage>::clone(&faults);
        let section = SummariesSection::parse(Bytes::from(bytes)).expect("parse");
        section.read_groups_from_storage(faulty, uri.clone(), None);

        let reads = Arc::new(AtomicUsize::new(0));
        {
            let reads = Arc::clone(&reads);
            faults.before(FaultOp::GetRange, &uri, move || {
                reads.fetch_add(1, Ordering::SeqCst);
                thread::sleep(SLOW_READ);
            });
        }
        for _ in 0..GROUP_READ_PROBES {
            let reads = Arc::clone(&reads);
            faults.before(FaultOp::GetRange, &uri, move || {
                reads.fetch_add(1, Ordering::SeqCst);
            });
        }
        thread::scope(|scope| {
            for _ in 0..LOADS_TOGETHER {
                scope.spawn(|| drop(section.hold_groups_of(&[AMOUNT])));
            }
        });
        assert_eq!(reads.load(Ordering::SeqCst), 1, "one fetch of the group");
        assert!(section.stat(0, AMOUNT).is_some());
    }

    /// The one file of the cache under `dir`.
    fn the_cache_file(dir: &TempDir) -> std::path::PathBuf {
        let mut files: Vec<_> = fs::read_dir(dir.path().join("cache"))
            .expect("cache dir")
            .map(|entry| entry.expect("entry").path())
            .collect();
        assert_eq!(files.len(), 1);
        files.remove(0)
    }

    /// A cache file overwritten under a section a handle has open, with
    /// bytes that decode to the same rows and other values, reads as no
    /// statistics, never as the other values, and the file leaves the
    /// cache, so the next load fetches the section again.
    #[tokio::test]
    async fn a_cache_file_that_changed_under_a_section_reads_as_unreadable_not_as_other_values() {
        let (real, impostor) = section_and_impostor();
        let (dir, cache, hash) = cache_holding(&real).await;
        let opened = SummariesSection::open_cached(&cache, hash)
            .expect("open")
            .expect("cached");
        let parsed = SummariesSection::parse(Bytes::from(real.clone())).expect("parse");
        parsed.read_groups_from(cache.pin(hash).expect("cached"), None);
        let impostor_section =
            SummariesSection::parse(Bytes::from(impostor.clone())).expect("parse");
        assert_ne!(impostor_section.stat(0, AMOUNT), None);

        fs::write(the_cache_file(&dir), &impostor).expect("overwrite");
        assert_eq!(
            opened.stat(0, AMOUNT),
            None,
            "not the impostor's statistics"
        );
        assert!(opened.has_unreadable_group());
        assert!(!opened.all_groups_readable());
        assert!(!cache.contains(&hash), "the file left the cache");
        assert_eq!(parsed.stat(0, AMOUNT), None);
        assert!(!parsed.all_groups_readable());
    }

    /// A cache file that is not the section it is named for, as a crash
    /// can leave one that the restart's scan indexes on its length alone,
    /// is not opened: the open reads as not cached, so the loader fetches
    /// the section from storage, and the file leaves the cache.
    #[tokio::test]
    async fn a_torn_cache_file_found_at_restart_is_fetched_again_not_read() {
        let (real, impostor) = section_and_impostor();
        let (dir, cache, hash) = cache_holding(&real).await;
        drop(cache);
        fs::write(the_cache_file(&dir), &impostor).expect("tear");

        let restarted =
            MetadataDiskCache::new(dir.path().join("cache"), TEST_CACHE_BUDGET_BYTES, None)
                .expect("cache");
        assert!(restarted.contains(&hash), "indexed on its name and length");
        assert!(
            SummariesSection::open_cached(&restarted, hash)
                .expect("no error")
                .is_none(),
            "not opened"
        );
        assert!(!restarted.contains(&hash), "the file left the cache");

        // A head torn past parsing is fetched again too, not refused.
        assert!(restarted.put(hash, Bytes::from(real.clone())).await);
        fs::write(the_cache_file(&dir), vec![0xff; real.len()]).expect("tear");
        assert!(
            SummariesSection::open_cached(&restarted, hash)
                .expect("no error")
                .is_none()
        );
    }

    /// A section a handle reads from the cache stays there while the
    /// handle lives, whatever else fills the budget: another object that
    /// needs the room is refused rather than evicting it. Once the section
    /// is dropped, its file is evictable again.
    #[tokio::test]
    async fn a_live_section_is_not_evicted_by_another_occupant() {
        let (ids, owned) = two_superfiles();
        let bytes = SummariesSection::encode(part(), &ids, owned.rows()).expect("encode");
        let dir = TempDir::new().expect("tempdir");
        let other = vec![7u8; 64];
        let cache = MetadataDiskCache::new(
            dir.path().join("cache"),
            (bytes.len() + other.len() / 2) as u64,
            None,
        )
        .expect("cache");
        let hash = ContentHash::of(&bytes);
        assert!(cache.put(hash, Bytes::from(bytes.clone())).await);
        let section = SummariesSection::open_cached(&cache, hash)
            .expect("open")
            .expect("cached");

        let other_hash = ContentHash::of(&other);
        assert!(
            !cache.put(other_hash, Bytes::from(other.clone())).await,
            "no room but the live section's"
        );
        assert!(cache.contains(&hash));
        assert!(section.all_groups_readable());
        assert_eq!(
            section.stat(0, AMOUNT),
            SummariesSection::parse(Bytes::from(bytes))
                .expect("parse")
                .stat(0, AMOUNT)
        );

        drop(section);
        assert!(cache.put(other_hash, Bytes::from(other)).await);
        assert!(!cache.contains(&hash), "evicted once no section reads it");
    }

    /// A section row of one `Int64` column whose value table holds `entries` as persisted,
    /// without the checks a table built by the writer passes.
    fn group_with_table(entries: &[(i64, u64)]) -> Group {
        group_with_tables(&[entries])
    }

    /// [`group_with_table`] with a row for each of `tables`, in order.
    fn group_with_tables(tables: &[&[(i64, u64)]]) -> Group {
        let items: Vec<ArrayRef> = tables
            .iter()
            .map(|entries| -> ArrayRef {
                let values: ArrayRef = Arc::new(Int64Array::from_iter_values(
                    entries.iter().map(|(value, _)| *value),
                ));
                let counts: ArrayRef = Arc::new(UInt64Array::from_iter_values(
                    entries.iter().map(|(_, count)| *count),
                ));
                Arc::new(
                    StructArray::try_new(
                        value_table_fields(&DataType::Int64),
                        vec![values, counts],
                        None,
                    )
                    .expect("a value table item"),
                )
            })
            .collect();
        let bound: ArrayRef = Arc::new(Int64Array::from(vec![0; tables.len()]));
        Group {
            min: Arc::clone(&bound),
            max: bound,
            ..group_of_tables(&DataType::Int64, items)
        }
    }

    /// A group of one row per value table in `items`, of `data_type`, its bounds null.
    fn group_of_tables(data_type: &DataType, items: Vec<ArrayRef>) -> Group {
        let rows = items.len();
        let (_, list) = value_table_list(
            data_type,
            &items,
            items.iter().map(|item| item.len()).collect(),
            vec![true; rows],
        )
        .expect("a value table list");
        group_of_list(data_type, list.as_list::<i32>().clone())
    }

    /// A group of one row per item of `value_counts`, tables of `data_type`, its bounds null.
    fn group_of_list(data_type: &DataType, value_counts: ListArray) -> Group {
        let rows = value_counts.len();
        let bound = new_null_array(data_type, rows);
        Group {
            superfile: UInt32Array::from_iter_values(0..rows as u32),
            min: Arc::clone(&bound),
            max: bound,
            null_count: UInt64Array::from(vec![0; rows]),
            sum: None,
            #[cfg(test)]
            _live: None,
            hll: None,
            searchable: unchecked_tables(Some(&value_counts), rows),
            value_counts: Some(value_counts),
            values_sketches: Mutex::default(),
            budget: None,
            _reserved: None,
        }
    }

    /// A row's table sketch is the sketch of the table's values whether it
    /// is taken or kept. A table of [`SKETCH_KEPT_ENTRIES`] entries or more
    /// keeps its sketch with the group the first time it is taken, each row
    /// its own; a smaller one is sketched each time.
    #[test]
    fn a_tables_sketch_is_the_same_taken_or_kept() {
        let table = |len: usize, step: i64| -> Vec<(i64, u64)> {
            (0..len as i64)
                .map(|at| (at * step, 1 + at as u64 % 3))
                .collect()
        };
        let tables = [
            table(1, 1),
            table(SKETCH_KEPT_ENTRIES - 1, 3),
            table(SKETCH_KEPT_ENTRIES, 5),
            table(600, 7),
            table(600, 11),
        ];
        let group = Arc::new(group_with_tables(
            &tables.iter().map(Vec::as_slice).collect::<Vec<_>>(),
        ));
        for _ in 0..2 {
            for (index, entries) in tables.iter().enumerate() {
                let values: ArrayRef = Arc::new(Int64Array::from_iter_values(
                    entries.iter().map(|(value, _)| *value),
                ));
                let want = column_hll(&[values]).expect("integers sketch");
                let row = ColumnRow {
                    group: GroupRef::Passing(Arc::clone(&group)),
                    index,
                };
                assert_eq!(row.values_sketch(), Some(want), "row {index}");
                let kept = group
                    .values_sketches
                    .lock()
                    .expect("not poisoned")
                    .contains_key(&index);
                assert_eq!(kept, entries.len() >= SKETCH_KEPT_ENTRIES, "row {index}");
            }
        }
    }

    #[test]
    fn a_tables_count_for_literals_is_the_rows_equal_to_one_of_them() {
        // Random columns of every counted type, each counted in memory and as a stored section:
        //  - literals fewer than the values, about as many, and more, some repeated and some the
        //    table does not hold.
        // This test pins that a table's count is the rows equal to one of the literals, the same in
        // memory and stored.
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        let mut next = move |below: u64| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state % below
        };
        let decimal = DataType::Decimal128(12, 2);
        for _ in 0..40 {
            let distinct = next(400) as i64 + 1;
            let rows: Vec<i64> = (0..next(2_000) + 1)
                .map(|_| next(distinct as u64) as i64)
                .collect();
            let int64: ArrayRef = Arc::new(Int64Array::from_iter_values(rows.iter().copied()));
            let text: ArrayRef = Arc::new(StringArray::from_iter_values(
                rows.iter().map(|row| format!("v{row}")),
            ));
            let long_text: ArrayRef = Arc::new(LargeStringArray::from_iter_values(
                rows.iter().map(|row| format!("w{row}")),
            ));
            let small: ArrayRef = Arc::new(UInt16Array::from_iter_values(
                rows.iter().map(|row| *row as u16),
            ));
            let flags: ArrayRef = Arc::new(BooleanArray::from_iter(
                rows.iter().map(|row| Some(row % 3 == 0)),
            ));
            let amounts: ArrayRef = Arc::new(
                Decimal128Array::from_iter_values(rows.iter().map(|row| i128::from(*row) * 25))
                    .with_data_type(decimal.clone()),
            );
            // Fewer literals than values (each searched in the table), about as many (both walked)
            // and more (both walked, or each value searched in the literals for a small table).
            for literal_count in [1, 2, 3, 9, 30, 400, 1_000] {
                // Some held, some repeated, some past the column's values.
                let wanted: Vec<i64> = (0..literal_count)
                    .map(|_| next(distinct as u64 + 20) as i64)
                    .collect();
                let held = |matches: &dyn Fn(i64) -> bool| -> u64 {
                    rows.iter().filter(|row| matches(**row)).count() as u64
                };
                // Counted in memory and from the table as a section stores it, which must agree.
                let count = |column: &ArrayRef, literals: Vec<ScalarValue>| {
                    let agg = ScalarStatsAgg::from_column(column).expect("counted type");
                    assert!(agg.value_counts.is_some(), "the column is counted");
                    let literals = ExactLiterals::new(&literals, column.data_type())
                        .expect("literals of the column's type");
                    let in_memory = ColumnStats::Inline(&agg).literal_count(&literals);
                    let table = ColumnStats::Inline(&agg)
                        .value_table_array(column.data_type())
                        .expect("a value table item");
                    let group = Arc::new(group_of_tables(column.data_type(), vec![table]));
                    let stored = ColumnStats::Section(ColumnRow {
                        group: GroupRef::Passing(Arc::clone(&group)),
                        index: 0,
                    })
                    .literal_count(&literals);
                    assert_eq!(stored, in_memory, "{:?} section", column.data_type());
                    in_memory
                };
                assert_eq!(
                    count(
                        &int64,
                        wanted
                            .iter()
                            .map(|v| ScalarValue::Int64(Some(*v)))
                            .collect()
                    ),
                    Some(held(&|row| wanted.contains(&row))),
                    "Int64 {wanted:?}"
                );
                assert_eq!(
                    count(
                        &text,
                        wanted
                            .iter()
                            .map(|v| ScalarValue::Utf8(Some(format!("v{v}"))))
                            .collect()
                    ),
                    Some(held(&|row| wanted.contains(&row))),
                    "Utf8 {wanted:?}"
                );
                // String literals arrive as `Utf8View`; they are cast to the column's type.
                assert_eq!(
                    count(
                        &text,
                        wanted
                            .iter()
                            .map(|v| ScalarValue::Utf8View(Some(format!("v{v}"))))
                            .collect()
                    ),
                    Some(held(&|row| wanted.contains(&row))),
                    "Utf8View against Utf8 {wanted:?}"
                );
                assert_eq!(
                    count(
                        &long_text,
                        wanted
                            .iter()
                            .map(|v| ScalarValue::LargeUtf8(Some(format!("w{v}"))))
                            .collect()
                    ),
                    Some(held(&|row| wanted.contains(&row))),
                    "LargeUtf8 {wanted:?}"
                );
                assert_eq!(
                    count(
                        &small,
                        wanted
                            .iter()
                            .map(|v| ScalarValue::UInt16(Some(*v as u16)))
                            .collect()
                    ),
                    Some(held(&|row| wanted.contains(&row))),
                    "UInt16 {wanted:?}"
                );
                let flags_wanted: Vec<bool> = wanted.iter().map(|v| v % 2 == 0).collect();
                assert_eq!(
                    count(
                        &flags,
                        flags_wanted
                            .iter()
                            .map(|v| ScalarValue::Boolean(Some(*v)))
                            .collect()
                    ),
                    Some(held(&|row| flags_wanted.contains(&(row % 3 == 0)))),
                    "Boolean {flags_wanted:?}"
                );
                assert_eq!(
                    count(
                        &amounts,
                        wanted
                            .iter()
                            .map(|v| ScalarValue::Decimal128(Some(i128::from(*v) * 25), 12, 2))
                            .collect()
                    ),
                    Some(held(&|row| wanted.contains(&row))),
                    "Decimal128 {wanted:?}"
                );
            }
        }
    }

    /// The rows a section's table of `entries` counts for `IN (literals)`.
    fn persisted_literal_count(entries: &[(i64, u64)], literals: &[i64]) -> Option<u64> {
        let group = Arc::new(group_with_table(entries));
        let stats = ColumnStats::Section(ColumnRow {
            group: GroupRef::Passing(Arc::clone(&group)),
            index: 0,
        });
        let literals: Vec<ScalarValue> = literals
            .iter()
            .map(|value| ScalarValue::Int64(Some(*value)))
            .collect();
        let literals = ExactLiterals::new(&literals, &DataType::Int64).expect("int literals");
        stats.literal_count(&literals)
    }

    /// [`ColumnStats::literal_count`] of `literals` over an in-memory table of `entries`.
    fn inline_literal_count(entries: &[(i64, u64)], literals: &[i64]) -> Option<u64> {
        let rows: Vec<i64> = entries
            .iter()
            .flat_map(|(value, count)| repeat_n(*value, *count as usize))
            .collect();
        let stats = stats_of(Arc::new(Int64Array::from(rows)));
        let literals: Vec<ScalarValue> = literals
            .iter()
            .map(|value| ScalarValue::Int64(Some(*value)))
            .collect();
        let literals = ExactLiterals::new(&literals, &DataType::Int64).expect("int literals");
        ColumnStats::Inline(&stats).literal_count(&literals)
    }

    #[test]
    fn an_in_memory_table_counts_as_its_stored_copy() {
        // One table with counts 2, 3 and 4, read in memory and as a stored section:
        //  - fewer literals than values search the table; more literals are searched instead.
        //  - a literal asked twice counts once, and a value the table lacks counts 0.
        // This test pins that both shapes count every list of literals alike.
        let table = [(1, 2), (2, 3), (9, 4)];
        for (literals, rows) in [
            (&[1, 2][..], 5),
            (&[2, 2][..], 3),
            (&[7][..], 0),
            (&[9, 1, 3, 5, 0][..], 6),
            (&[0, 3, 4, 5, 6][..], 0),
        ] {
            assert_eq!(
                inline_literal_count(&table, literals),
                Some(rows),
                "in memory {literals:?}"
            );
            assert_eq!(
                persisted_literal_count(&table, literals),
                Some(rows),
                "stored {literals:?}"
            );
        }
    }

    #[test]
    fn a_persisted_table_no_file_can_hold_settles_no_literal() {
        // A section's table as stored, without the writer's checks:
        //  - a zero count could prove a value absent from a file that holds it.
        //  - so could values out of order or repeated, which a search can miss.
        //  - so could counts whose sum overflows, which wraps to 0.
        //  - a sound table still counts, and so does a sum that fits.
        // This test pins that the malformed tables settle nothing.
        assert_eq!(persisted_literal_count(&[(1, 2), (2, 3)], &[1, 2]), Some(5));
        assert_eq!(persisted_literal_count(&[(1, 2), (2, 3)], &[7]), Some(0));
        assert_eq!(persisted_literal_count(&[(1, 0), (2, 3)], &[1]), None);
        // Out of order, a search could miss 5 and count 0 rows for it; a repeat could count short.
        assert_eq!(persisted_literal_count(&[(5, 1), (1, 2)], &[5]), None);
        assert_eq!(persisted_literal_count(&[(1, 1), (1, 2)], &[1]), None);
        assert_eq!(
            persisted_literal_count(&[(1, u64::MAX), (2, 1)], &[1, 2]),
            None
        );
        assert_eq!(
            persisted_literal_count(&[(1, u64::MAX), (2, 1)], &[1]),
            Some(u64::MAX),
            "a sum that fits is still counted"
        );
    }

    #[test]
    fn each_row_of_a_section_counts_from_its_own_table() {
        // A section of three rows, each its own value table, the middle one sound:
        //  - the middle row counts only its own values, though its neighbours hold the literals.
        //  - an out-of-order first row and an empty last row count nothing, which the middle row's
        //    search does not change, read once or again.
        // This test pins that a row is searched and checked within its own slice of the section.
        let group = Arc::new(group_with_tables(&[
            &[(9, 1), (3, 1)],
            &[(3, 2), (5, 4)],
            &[],
        ]));
        let count = |index: usize, literals: &[i64]| {
            let literals: Vec<ScalarValue> = literals
                .iter()
                .map(|v| ScalarValue::Int64(Some(*v)))
                .collect();
            let literals = ExactLiterals::new(&literals, &DataType::Int64).expect("int literals");
            ColumnStats::Section(ColumnRow {
                group: GroupRef::Passing(Arc::clone(&group)),
                index,
            })
            .literal_count(&literals)
        };
        assert_eq!(count(1, &[3]), Some(2));
        assert_eq!(count(1, &[5, 9]), Some(4));
        assert_eq!(count(1, &[9]), Some(0));
        assert_eq!(count(0, &[3]), None);
        assert_eq!(count(2, &[3]), None);
        assert_eq!(count(1, &[3, 5]), Some(6));
        // Read again, each row answers from its remembered check.
        assert_eq!(count(0, &[3]), None, "out of order, remembered");
        assert_eq!(count(2, &[3]), None, "empty, remembered");
        assert_eq!(count(1, &[5]), Some(4), "sound, remembered");
    }

    #[test]
    fn a_stored_table_without_its_counts_settles_no_literal() {
        // A section's value table whose items hold only the values, no counts field, as a foreign
        // or damaged section could:
        //  - the `=` check keeps the file rather than panicking.
        // This test pins that a table of the wrong shape settles nothing.
        let values: ArrayRef = Arc::new(Int64Array::from(vec![1, 2]));
        let item_fields = Fields::from(vec![Field::new(VALUE_FIELD, DataType::Int64, false)]);
        let items = StructArray::try_new(item_fields.clone(), vec![values], None).expect("items");
        let list = ListArray::try_new(
            Arc::new(Field::new(ITEM_FIELD, DataType::Struct(item_fields), false)),
            OffsetBuffer::<i32>::from_lengths([2]),
            Arc::new(items),
            None,
        )
        .expect("a one-field table list");
        let group = Arc::new(group_of_list(&DataType::Int64, list));
        let literals = ExactLiterals::new(&[ScalarValue::Int64(Some(7))], &DataType::Int64)
            .expect("int literals");
        let stats = ColumnStats::Section(ColumnRow {
            group: GroupRef::Passing(Arc::clone(&group)),
            index: 0,
        });
        assert_eq!(stats.literal_count(&literals), None);
    }

    /// A section whose counts promise more tables than it holds is refused
    /// before the tables are sized from them, so a malformed count cannot
    /// reserve gigabytes.
    #[test]
    fn a_section_whose_counts_overrun_it_is_refused_before_it_allocates() {
        let (ids, owned) = two_superfiles();
        let mut bytes = SummariesSection::encode(part(), &ids, owned.rows()).expect("encode");
        let counts_at = MAGIC.len() + U32_BYTES + ID_BYTES;
        bytes[counts_at..counts_at + U32_BYTES].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(matches!(
            SummariesSection::parse(Bytes::from(bytes)),
            Err(SummariesError::Truncated { what: "tables", .. })
        ));
    }

    // ---- Decoded groups held to the heap budget ----

    /// A test budget of `bytes` in a process with memory to spare for its files. Its groups stay
    /// until the test puts the process past the group line.
    fn test_budget(bytes: u64) -> &'static HeapBudget {
        let budget = HeapBudget::with_budget(Some(bytes));
        budget.set_short_of_memory(false);
        budget
    }

    /// `bytes` in a metadata cache beside a table cache counted against `budget`, and the section
    /// opened from it, which counts its decoded groups there.
    async fn budgeted_section(
        bytes: &[u8],
        budget: &'static HeapBudget,
    ) -> (BudgetedCache, SummariesSection) {
        let kept = budgeted_cache(budget);
        let section = open_through(&kept.cache, bytes).await;
        (kept, section)
    }

    /// The test superfiles' section, encoded.
    fn two_superfiles_section() -> (Owned, Vec<u8>) {
        let (ids, owned) = two_superfiles();
        let bytes = SummariesSection::encode(part(), &ids, owned.rows()).expect("encode");
        (owned, bytes)
    }

    /// The encoded length of every group, summed: what a section keeping every group decoded
    /// counts.
    fn every_group_bytes(section: &SummariesSection) -> u64 {
        section
            .groups
            .iter()
            .map(|&(_, length)| length as u64)
            .sum()
    }

    /// Assert `section` answers every statistic as `whole` (a section parsed whole, on a test budget
    /// with memory to spare) and as the statistics it was written from, through every accessor.
    /// One call is one statement: each value it reads is dropped before it returns.
    fn assert_reads_as_written(
        section: &SummariesSection,
        whole: &SummariesSection,
        owned: &Owned,
    ) {
        for (column, superfile, stats) in &owned.0 {
            let at = format!("column {column:?} of superfile {superfile}");
            assert_eq!(
                section.stat(*superfile, *column).as_ref(),
                Some(stats),
                "{at}"
            );
            let row = section.column(*superfile, *column).expect(&at);
            let expected = whole.column(*superfile, *column).expect(&at);
            assert_eq!(row.stats(), expected.stats(), "{at}");
            assert_eq!(row.min_max_values(), expected.min_max_values(), "{at}");
            assert_eq!(row.all_null(), expected.all_null(), "{at}");
            assert_eq!(row.null_count(), expected.null_count(), "{at}");
            assert_eq!(row.sum(), expected.sum(), "{at}");
            assert!(
                row.values_sketch() == expected.values_sketch(),
                "{at}: sketch"
            );
            assert_eq!(row.value_counts(), expected.value_counts(), "{at}");
            if let Some((min, _)) = expected.min_max_values()
                && let Some(literals) = ExactLiterals::new(slice::from_ref(&min), &min.data_type())
            {
                assert_eq!(
                    row.literal_count(&literals),
                    expected.literal_count(&literals),
                    "{at}"
                );
            }
        }
        for superfile in 0..section.superfile_ids().len() as u32 {
            assert_eq!(section.row_map(superfile), whole.row_map(superfile));
            let columns = |of: &SummariesSection| -> Vec<(FieldId, ScalarStatsAgg)> {
                of.row_columns(superfile)
                    .into_iter()
                    .map(|(column, row)| (column, row.stats()))
                    .collect()
            };
            assert_eq!(
                columns(section),
                columns(whole),
                "row columns of superfile {superfile}"
            );
        }
        assert!(section.stat(0, ONLY_SECOND).is_none());
        assert!(section.stat(1, RATIO).is_none());
        assert!(section.stat(0, FieldId(99)).is_none());
        assert_eq!(
            section.columns().collect::<Vec<_>>(),
            whole.columns().collect::<Vec<_>>()
        );
        assert!(section.all_groups_readable());
        assert!(!section.has_unreadable_group());
    }

    /// With memory to spare, every group read is kept, whatever the budget: a second read decodes
    /// nothing, and a statement's end lets nothing go.
    ///
    /// Past the line, none more is kept.
    #[tokio::test]
    async fn with_memory_to_spare_every_group_read_is_kept() {
        let (owned, bytes) = two_superfiles_section();
        let whole = SummariesSection::parse(Bytes::from(bytes.clone())).expect("parse");
        let every_column = [AMOUNT, KIND, FLAG, RATIO, EMPTY, ONLY_SECOND];
        let budget = test_budget(1);
        let (_cache, section) = budgeted_section(&bytes, budget).await;

        drop(section.hold_groups_of(&every_column));
        let decodes = section.group_decodes();
        assert_eq!(
            section.kept_groups(),
            whole.groups.len(),
            "every group is kept"
        );
        budget.release_over_budget();
        drop(section.hold_groups_of(&every_column));
        assert_eq!(section.group_decodes(), decodes, "read again, decoded once");
        assert_eq!(section.kept_groups(), whole.groups.len());
        assert_reads_as_written(&section, &whole, &owned);
        assert_eq!(section.group_decodes(), decodes);
    }

    /// Past the group line, a group read is decoded for its holders and freed when they let it
    /// go: none is kept, and each read decodes it again.
    #[tokio::test]
    async fn past_the_group_line_no_group_is_kept() {
        let (owned, bytes) = two_superfiles_section();
        let whole = SummariesSection::parse(Bytes::from(bytes.clone())).expect("parse");
        let every_column = [AMOUNT, KIND, FLAG, RATIO, EMPTY, ONLY_SECOND];
        let budget = test_budget(1);
        budget.set_past_group_line(true);
        let (_cache, section) = budgeted_section(&bytes, budget).await;

        let held = section.hold_groups_of(&every_column);
        assert_eq!(section.kept_groups(), whole.groups.len(), "held, passing");
        let decodes = section.group_decodes();
        drop(held);
        assert_eq!(section.kept_groups(), 0, "none kept");
        drop(section.hold_groups_of(&every_column));
        assert_eq!(section.group_decodes(), decodes * 2, "each read decodes");
        assert_reads_as_written(&section, &whole, &owned);
        assert_eq!(section.kept_groups(), 0);
    }

    /// A statement refused or cancelled before its hold reads: the hold reads and decodes no group
    /// and returns `Stopped`, not an empty hold a caller could take for one with no statistics,
    /// and it marks no group unreadable, so the next statement reads every group as written.
    #[tokio::test]
    async fn a_stopped_statement_holds_no_group_and_leaves_them_readable() {
        let (owned, bytes) = two_superfiles_section();
        let whole = SummariesSection::parse(Bytes::from(bytes.clone())).expect("parse");
        let every_column = [AMOUNT, KIND, FLAG, RATIO, EMPTY, ONLY_SECOND];
        let budget = test_budget(1);
        budget.set_past_group_line(true);
        let (_cache, section) = budgeted_section(&bytes, budget).await;
        let decodes = section.group_decodes();

        let stopped = CancellationToken::new();
        stopped.cancel();
        assert_eq!(
            section.hold_groups_for(&every_column, Some(&stopped)).err(),
            Some(Stopped),
            "a stopped statement's hold is the stop, not an empty hold"
        );
        assert_eq!(
            section.group_decodes(),
            decodes,
            "a stopped statement decodes no group"
        );
        assert!(
            !section.has_unreadable_group(),
            "a stop is not a failed read"
        );

        let running = CancellationToken::new();
        let held = section
            .hold_groups_for(&every_column, Some(&running))
            .expect("a statement still running holds its groups");
        assert_eq!(section.kept_groups(), whole.groups.len(), "held, passing");
        drop(held);
        assert_reads_as_written(&section, &whole, &owned);
    }

    /// A stopped statement never waits on a group another statement is reading: it reads nothing,
    /// so it returns its stop at once and leaves the group to the statement reading it.
    #[tokio::test]
    async fn a_stopped_statement_never_waits_on_a_group_another_is_reading() {
        let (_owned, bytes) = two_superfiles_section();
        let every_column = [AMOUNT, KIND, FLAG, RATIO, EMPTY, ONLY_SECOND];
        let (_cache, section) = budgeted_section(&bytes, test_budget(1)).await;
        let section = Arc::new(section);
        // Another statement's read of the first group, in flight.
        let in_flight = section.cells.cells[0]
            .reading
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let (returned, answer) = mpsc::channel();
        let stopped = CancellationToken::new();
        stopped.cancel();
        // A thread of its own, not joined: one that waits must not hang the test.
        thread::spawn({
            let section = Arc::clone(&section);
            move || {
                let _ = returned.send(section.hold_groups_for(&every_column, Some(&stopped)).err());
            }
        });
        let answer = answer.recv_timeout(STOPPED_HOLD_RETURNS_WITHIN);
        drop(in_flight);
        assert_eq!(
            answer,
            Ok(Some(Stopped)),
            "a stopped statement returns its stop without waiting on the read in flight"
        );
    }

    /// Between two memory readings, what was kept since the reading counts on top of it: keeps
    /// faster than the readings stop at the group line, never past it.
    #[tokio::test]
    async fn between_two_readings_keeps_stop_at_the_group_line() {
        let (_owned, bytes) = two_superfiles_section();
        let whole = SummariesSection::parse(Bytes::from(bytes.clone())).expect("parse");
        let every_column = [AMOUNT, KIND, FLAG, RATIO, EMPTY, ONLY_SECOND];
        let budget = test_budget(1);
        let room = every_group_bytes(&whole) / 2;
        // A limit leaving `room` under the line, read once: the reading never moves.
        budget.set_memory_reading(room + 1, 0);
        let section = SummariesSection::parse(Bytes::from(bytes)).expect("parse");
        section.count_groups_against(budget);

        drop(section.hold_groups_of(&every_column));
        let kept: u64 = section
            .cells
            .cells
            .iter()
            .zip(&section.groups)
            .filter(|(cell, _)| cell.decoded.get().is_some())
            .map(|(_, &(_, length))| length as u64)
            .sum();
        assert!(kept > 0, "groups are kept under the line");
        assert!(kept <= room, "kept {kept} past the line of {room}");
        let kept_groups = section.kept_groups();
        assert!(kept_groups < whole.groups.len(), "the rest pass");

        // A new reading that shows them: at the line, so none more is kept.
        budget.set_memory_reading(room + 1, kept);
        drop(section.hold_groups_of(&every_column));
        assert_eq!(section.kept_groups(), kept_groups);
    }

    /// Past the group line a column's runs are kept as rows of their own: a
    /// second statement reading the column decodes nothing, and every run
    /// answers as its whole group does.
    #[tokio::test]
    async fn past_the_group_line_a_column_s_runs_are_kept() {
        let (owned, bytes) = two_superfiles_section();
        let whole = SummariesSection::parse(Bytes::from(bytes.clone())).expect("parse");
        let budget = test_budget(1 << 30);
        budget.set_past_group_line(true);
        let (_cache, section) = budgeted_section(&bytes, budget).await;

        assert!(!section.groups_kept_of(&[AMOUNT]));
        drop(section.hold_groups_of(&[AMOUNT]));
        assert_eq!(section.kept_groups(), 0, "no group is kept");
        assert!(section.kept_runs() > 0);
        assert!(section.groups_kept_of(&[AMOUNT]), "its runs are");
        let decodes = section.group_decodes();
        drop(section.hold_groups_of(&[AMOUNT]));
        for (column, superfile, _) in &owned.0 {
            if *column == AMOUNT {
                assert!(section.column(*superfile, AMOUNT).is_some());
            }
        }
        assert_eq!(
            section.group_decodes(),
            decodes,
            "a second read decodes nothing"
        );
        assert_reads_as_written(&section, &whole, &owned);
        assert_eq!(section.kept_groups(), 0);
        assert!(budget.run_bytes() > 0);
    }

    /// Near the memory limit no run is kept either: each read decodes again.
    #[tokio::test]
    async fn near_the_limit_no_run_is_kept() {
        let (owned, bytes) = two_superfiles_section();
        let whole = SummariesSection::parse(Bytes::from(bytes.clone())).expect("parse");
        let budget = test_budget(1 << 30);
        budget.set_memory_reading(1 << 31, 1 << 31);
        let section = SummariesSection::parse(Bytes::from(bytes)).expect("parse");
        section.count_groups_against(budget);

        drop(section.hold_groups_of(&[AMOUNT]));
        assert_eq!(section.kept_groups(), 0);
        assert_eq!(section.kept_runs(), 0);
        let decodes = section.group_decodes();
        drop(section.hold_groups_of(&[AMOUNT]));
        assert_eq!(section.group_decodes(), decodes * 2);
        assert_reads_as_written(&section, &whole, &owned);
        assert_eq!(budget.run_bytes(), 0);
    }

    /// A section that keeps no run pays one pointer for its run slots, and
    /// a slot, once made, is a pointer.
    #[test]
    fn run_slots_cost_a_pointer_until_used() {
        assert!(size_of::<OnceLock<Box<RunSlots>>>() <= 16);
        assert!(size_of::<OnceLock<Box<KeptRun>>>() <= 16);
    }

    /// A distinct-count fold that met a superfile without the column has no estimate to give, so
    /// it takes no further table's sketch: tables large enough to keep theirs keep none.
    #[test]
    fn a_distinct_fold_past_an_unknown_superfile_takes_no_tables_sketch() {
        let table = |step: i64| -> Vec<(i64, u64)> {
            (0..SKETCH_KEPT_ENTRIES as i64)
                .map(|at| (at * step, 1))
                .collect()
        };
        let tables = [table(3), table(5)];
        let group = Arc::new(group_with_tables(
            &tables.iter().map(Vec::as_slice).collect::<Vec<_>>(),
        ));
        let mut fold = DistinctFold::default();
        fold.add(None::<&ColumnStats<'_>>);
        for index in 0..tables.len() {
            let row = ColumnRow {
                group: GroupRef::Passing(Arc::clone(&group)),
                index,
            };
            fold.add(Some(&ColumnStats::Section(row)));
        }
        assert_eq!(
            fold.finish(),
            None,
            "a superfile without the column: no estimate"
        );
        assert!(
            group
                .values_sketches
                .lock()
                .expect("not poisoned")
                .is_empty(),
            "no table's sketch was taken"
        );
    }

    /// `n` of the test columns whose statistics are each in groups of their own, so a read of one
    /// decodes none of another's.
    fn columns_in_separate_groups(section: &SummariesSection, n: usize) -> Vec<FieldId> {
        let mut picked: Vec<(FieldId, Vec<usize>)> = Vec::new();
        for column in [AMOUNT, KIND, FLAG, RATIO, EMPTY, ONLY_SECOND] {
            let groups: Vec<usize> = section.groups_of(&[column]).collect();
            if !groups.is_empty()
                && picked
                    .iter()
                    .all(|(_, seen)| seen.iter().all(|group| !groups.contains(group)))
            {
                picked.push((column, groups));
            }
        }
        assert!(picked.len() >= n, "{n} columns in separate groups");
        picked
            .into_iter()
            .take(n)
            .map(|(column, _)| column)
            .collect()
    }

    /// A section a table with no metadata cache reads from storage by its header counts the groups
    /// it keeps against a budget, as a cached section does: with memory to spare it keeps what it
    /// reads, as main does; past the group line it keeps nothing more, and reads as written.
    #[tokio::test]
    async fn a_stored_section_keeps_what_it_reads_until_the_group_line() {
        let (ids, owned) = two_superfiles();
        let real = SummariesSection::encode(part(), &ids, owned.rows()).expect("encode");
        let whole = SummariesSection::parse(Bytes::from(real.clone())).expect("parse");
        let [first, second] = columns_in_separate_groups(&whole, 2)[..] else {
            unreachable!("two columns");
        };
        let dir = TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let uri = summaries_uri(&ContentHash::of(&real));
        storage
            .put_overwrite(&uri, Bytes::from(real.clone()))
            .await
            .expect("store");
        let tables_end = head_length(&real).expect("head");
        let stored = SummariesSection::open_stored(
            Bytes::from(real[..tables_end].to_vec()),
            real.len(),
            ContentHash::of(&real),
            storage,
            uri,
        )
        .expect("open");
        let budget = test_budget(every_group_bytes(&whole));
        stored.count_groups_against(budget);

        assert_eq!(stored.stat(0, first), whole.stat(0, first));
        let kept = stored.kept_groups();
        assert!(kept > 0, "with memory to spare it keeps what it read");

        budget.set_past_run_line(true);
        assert_eq!(stored.stat(0, second), whole.stat(0, second));
        assert_eq!(
            stored.kept_groups(),
            kept,
            "past the line it keeps nothing more"
        );
        let decodes = stored.group_decodes();
        assert_eq!(stored.stat(0, second), whole.stat(0, second));
        assert!(
            stored.group_decodes() > decodes,
            "so a second read decodes again"
        );
        assert_eq!(stored.held_groups(), 0, "and holds nothing after");
    }

    // ---- Runs read by slices ----

    /// Columns of each type in the wide test section, and the superfiles it covers: enough rows
    /// that a run's blocks are a small share of its group.
    const WIDE_COLUMNS: u32 = 128;
    const WIDE_SUPERFILES: u32 = 12;
    const WIDE_INTS: u32 = 1000;
    const WIDE_TEXTS: u32 = 2000;
    const WIDE_FLOATS: u32 = 3000;
    /// A column in a group too small to read by slices.
    const WIDE_FLAG: FieldId = FieldId(4000);
    /// A column written as integers in even superfiles and floats in odd ones.
    const RETYPED: FieldId = FieldId(5000);
    /// Room for the wide section in a metadata cache.
    const WIDE_CACHE_BYTES: u64 = 64 << 20;

    /// The statistics of `array`, with a sketch, and a value table when `table`.
    fn sketched(array: ArrayRef, table: bool) -> ScalarStatsAgg {
        let mut stats = stats_of(Arc::clone(&array));
        stats.hll = column_hll(&[array]).map(|sketch| sketch.as_bytes().to_vec());
        if !table {
            stats.value_counts = None;
        }
        stats
    }

    /// Whether the wide section leaves column `c` out of `superfile`, so runs differ in length.
    fn wide_skips(c: u32, superfile: u32) -> bool {
        (c + superfile).is_multiple_of(7)
    }

    /// A wide section's rows: integer, text and float columns with sketches, text value tables,
    /// nulls, NaN at either end of some float columns, a small flag group and a retyped column.
    fn wide_superfiles() -> (Vec<Uuid>, Owned) {
        let mut owned = Vec::new();
        for superfile in 0..WIDE_SUPERFILES {
            let s = i64::from(superfile);
            for c in (0..WIDE_COLUMNS).filter(|&c| !wide_skips(c, superfile)) {
                let k = i64::from(c);
                let ints: ArrayRef = Arc::new(Int64Array::from(vec![Some(k * 100 + s), None]));
                owned.push((FieldId(WIDE_INTS + c), superfile, sketched(ints, false)));
                let texts: ArrayRef = Arc::new(StringArray::from(vec![
                    Some(format!("t{c}-{superfile}")),
                    None,
                    Some(format!("a{c}")),
                ]));
                owned.push((
                    FieldId(WIDE_TEXTS + c),
                    superfile,
                    sketched(texts, c.is_multiple_of(2)),
                ));
                let low = if c.is_multiple_of(5) && superfile == 3 {
                    -f64::NAN
                } else {
                    k as f64 - 0.5
                };
                let high = if c % 5 == 1 && superfile == 4 {
                    f64::NAN
                } else {
                    (k + s) as f64
                };
                let floats: ArrayRef =
                    Arc::new(Float64Array::from(vec![Some(low), None, Some(high)]));
                owned.push((FieldId(WIDE_FLOATS + c), superfile, sketched(floats, false)));
            }
            let flag: ArrayRef = Arc::new(BooleanArray::from(vec![superfile.is_multiple_of(2)]));
            owned.push((WIDE_FLAG, superfile, stats_of(flag)));
            let retyped: ArrayRef = match superfile % 2 {
                0 => Arc::new(Int64Array::from(vec![s])),
                _ => Arc::new(Float64Array::from(vec![s as f64])),
            };
            owned.push((RETYPED, superfile, sketched(retyped, false)));
        }
        (ids(WIDE_SUPERFILES as usize), Owned(owned))
    }

    /// Every column of the wide section.
    fn wide_columns() -> Vec<FieldId> {
        let mut columns: Vec<FieldId> = [WIDE_INTS, WIDE_TEXTS, WIDE_FLOATS]
            .into_iter()
            .flat_map(|base| (0..WIDE_COLUMNS).map(move |c| FieldId(base + c)))
            .collect();
        columns.extend([WIDE_FLAG, RETYPED]);
        columns
    }

    /// The wide section's bytes, its rows, and the section parsed whole to compare against.
    fn wide_section() -> (Vec<u8>, Owned, SummariesSection) {
        let (ids, owned) = wide_superfiles();
        let bytes = SummariesSection::encode(part(), &ids, owned.rows()).expect("encode");
        let whole = SummariesSection::parse(Bytes::from(bytes.clone())).expect("parse");
        (bytes, owned, whole)
    }

    /// The wide section cached and opened on `budget`.
    async fn wide_cached(
        bytes: &[u8],
        budget: &'static HeapBudget,
    ) -> (BudgetedCache, SummariesSection) {
        let kept = budgeted_cache_of(budget, WIDE_CACHE_BYTES);
        let section = open_through(&kept.cache, bytes).await;
        (kept, section)
    }

    /// Decodes of the section's groups large enough to read by slices.
    fn large_group_decodes(section: &SummariesSection) -> usize {
        section
            .cells
            .cells
            .iter()
            .zip(&section.groups)
            .filter(|(_, (_, length))| *length >= SLICE_FLOOR_BYTES)
            .map(|(cell, _)| cell.decodes.load(Ordering::Relaxed))
            .sum()
    }

    /// The indices of the section's groups large enough to read by slices.
    fn large_groups(section: &SummariesSection) -> Vec<usize> {
        (0..section.groups.len())
            .filter(|&index| section.groups[index].1 >= SLICE_FLOOR_BYTES)
            .collect()
    }

    /// Group `index`'s learned slices, if any.
    fn learned(section: &SummariesSection, index: usize) -> Option<&GroupSlices> {
        section.cells.cells[index].slices.get()?.as_ref()
    }

    /// How many times the section's groups learned their block hashes.
    fn learns(section: &SummariesSection) -> usize {
        section
            .cells
            .cells
            .iter()
            .map(|cell| cell.learns.load(Ordering::Relaxed))
            .sum()
    }

    /// The wide section cached and opened on `budget`, past the group line, with its large
    /// groups read whole once, keeping no run, as a first statement past the line reads them:
    /// each learns its block hashes. The read counters start again from zero.
    async fn wide_learned(
        bytes: &[u8],
        budget: &'static HeapBudget,
    ) -> (BudgetedCache, SummariesSection) {
        assert!(budget.past_group_line(), "learning is past the group line");
        let (cache, section) = wide_cached(bytes, budget).await;
        assert_eq!(
            section.learn_large_groups(),
            large_groups(&section).len(),
            "every large group learns"
        );
        (cache, section)
    }

    #[tokio::test]
    async fn under_the_line_a_whole_read_learns_no_blocks() {
        // The wide section cached, under the group line: a statement holds every column, so
        // every group is read whole and kept. No group learns block hashes, so a table that
        // never passes the line pays nothing for slices.
        let (bytes, _, _) = wide_section();
        let (_cache, section) = wide_cached(&bytes, test_budget(1 << 30)).await;

        drop(section.hold_groups_of(&wide_columns()));
        assert_eq!(section.kept_groups(), section.groups.len());
        assert_eq!(learns(&section), 0, "nothing is learned");
        assert!((0..section.groups.len()).all(|index| learned(&section, index).is_none()));
    }

    #[tokio::test]
    async fn past_the_line_the_first_read_is_whole_and_learns_and_the_next_reads_by_slices() {
        // The wide section cached, past both lines, so no group or run is kept.
        //  - the first read of a column decodes its group whole, and the group learns its
        //    blocks;
        //  - the next read of the column reads its run by slices and decodes nothing.
        let (bytes, _, whole) = wide_section();
        let budget = test_budget(1 << 30);
        budget.set_past_run_line(true);
        let (_cache, section) = wide_cached(&bytes, budget).await;
        let column = FieldId(WIDE_INTS + 1);

        assert_eq!(section.stat(1, column), whole.stat(1, column));
        assert_eq!(large_group_decodes(&section), 1, "the first read is whole");
        assert_eq!(learns(&section), 1, "the group learns");
        assert_eq!(section.group_slice_reads(), 0);

        assert_eq!(section.stat(2, column), whole.stat(2, column));
        assert_eq!(
            large_group_decodes(&section),
            1,
            "the next read decodes nothing"
        );
        assert_eq!(section.group_slice_reads(), 1, "the next read is by slices");
        assert_eq!(learns(&section), 1);
    }

    #[tokio::test]
    async fn first_readers_together_learn_a_group_once() {
        // The wide section cached, past both lines. Eight statements hold one column's group at
        // once, each its first read: the group is read whole under its cell's lock, so it learns
        // once, and a later read reads by slices.
        let (bytes, _, whole) = wide_section();
        let budget = test_budget(1 << 30);
        budget.set_past_run_line(true);
        let (_cache, section) = wide_cached(&bytes, budget).await;
        let column = FieldId(WIDE_TEXTS + 4);

        std::thread::scope(|scope| {
            for _ in 0..8 {
                scope.spawn(|| drop(section.hold_groups_of(&[column])));
            }
        });
        assert_eq!(learns(&section), 1, "learned once");
        // Past the line nothing is kept, so a waiter that misses the held group decodes it, as main.
        assert!(
            (1..=8).contains(&large_group_decodes(&section)),
            "whole reads"
        );
        // Holds that started after the group learned read by slices too.
        let before = section.group_slice_reads();
        assert_eq!(section.stat(3, column), whole.stat(3, column));
        assert_eq!(
            section.group_slice_reads(),
            before + 1,
            "a later read is by slices"
        );
    }

    #[tokio::test]
    async fn a_reopened_section_learns_again_on_its_first_read_past_the_line() {
        // The wide section cached and learned past the group line, then dropped and opened again
        // from the cache, as after its handle leaves the reader cache: the new handle has learned
        // nothing, and its first read is whole and learns again.
        let (bytes, _, whole) = wide_section();
        let budget = test_budget(1 << 30);
        budget.set_past_run_line(true);
        let (cache, section) = wide_learned(&bytes, budget).await;
        drop(section);
        let section = SummariesSection::open_cached(&cache.cache, ContentHash::of(&bytes))
            .expect("open")
            .expect("cached");
        let column = FieldId(WIDE_INTS + 1);
        assert!(
            large_groups(&section)
                .iter()
                .all(|&index| learned(&section, index).is_none())
        );

        assert_eq!(section.stat(1, column), whole.stat(1, column));
        assert_eq!(learns(&section), 1, "learned again");
        assert_eq!(section.stat(2, column), whole.stat(2, column));
        assert_eq!(section.group_slice_reads(), 1);
    }

    #[tokio::test]
    async fn a_first_read_that_fails_its_check_learns_nothing() {
        // The wide section cached and opened, past the group line; then a byte of a large group
        // changes in the cache file. The first read of the group fails its hash check: it reads
        // as no statistics, the file leaves the cache, and the group learns nothing.
        let (bytes, _, _) = wide_section();
        let budget = test_budget(1 << 30);
        budget.set_past_group_line(true);
        let (cache, section) = wide_cached(&bytes, budget).await;
        let column = FieldId(WIDE_INTS + 1);
        let index = section
            .directory
            .iter()
            .find(|entry| entry.field == column)
            .expect("run")
            .group as usize;
        let (offset, length) = section.groups[index];
        let mut changed = bytes.clone();
        changed[offset + length / 2] ^= 1;
        let file = fs::read_dir(cache.files())
            .expect("cache dir")
            .map(|entry| entry.expect("entry").path())
            .find(|path| fs::metadata(path).is_ok_and(|meta| meta.len() == bytes.len() as u64))
            .expect("the section's file");
        fs::write(&file, &changed).expect("overwrite");

        assert_eq!(section.stat(1, column), None, "no statistics");
        assert_eq!(learns(&section), 0, "nothing is learned");
        assert!(learned(&section, index).is_none());
    }

    #[tokio::test]
    async fn past_the_line_a_run_read_by_slices_reads_as_its_whole_group() {
        // The wide section cached, past the group line, every run kept.
        //  - every column of every superfile is read one at a time;
        //  - the large groups' runs are read by slices, and none of those groups is decoded;
        //  - every statistic reads as the section parsed whole, and a left-out row as none.
        // This test pins slice reads to the whole decode, type by type.
        let (bytes, _, whole) = wide_section();
        assert!(
            whole
                .groups
                .iter()
                .filter(|&&(_, length)| length >= SLICE_FLOOR_BYTES)
                .count()
                >= 3,
            "the section has groups large enough to read by slices"
        );
        let budget = test_budget(1 << 30);
        budget.set_past_group_line(true);
        let (_cache, section) = wide_learned(&bytes, budget).await;

        for column in wide_columns() {
            for superfile in 0..WIDE_SUPERFILES {
                assert_eq!(
                    section.stat(superfile, column),
                    whole.stat(superfile, column),
                    "column {column:?} of superfile {superfile}"
                );
            }
        }
        assert!(section.group_slice_reads() > 0);
        assert_eq!(
            large_group_decodes(&section),
            0,
            "no large group is decoded"
        );
    }

    #[tokio::test]
    async fn past_the_line_a_repeat_read_of_a_few_columns_decodes_no_group() {
        // The wide section cached, past the group line.
        //  - a statement holds two columns' groups, as a walk does, and reads them;
        //  - a second statement does the same.
        // Both read the runs by slices, kept after the first: no group is decoded.
        let (bytes, _, whole) = wide_section();
        let budget = test_budget(1 << 30);
        budget.set_past_group_line(true);
        let (_cache, section) = wide_learned(&bytes, budget).await;
        let columns = [FieldId(WIDE_INTS + 1), FieldId(WIDE_TEXTS + 2)];

        for _ in 0..2 {
            let held = section.hold_groups_of(&columns);
            for column in columns {
                for superfile in 0..WIDE_SUPERFILES {
                    assert_eq!(
                        section.stat(superfile, column),
                        whole.stat(superfile, column)
                    );
                }
            }
            drop(held);
        }
        assert_eq!(section.group_decodes(), 0, "no group is decoded");
        assert!(section.kept_runs() > 0, "the runs are kept");
        assert_eq!(
            section.group_slice_reads(),
            columns.len(),
            "each group's runs read once"
        );
    }

    #[tokio::test]
    async fn under_the_line_a_miss_keeps_the_whole_group() {
        // The wide section cached, its groups learned past the group line; then the process is
        // back under it: a read decodes and keeps the whole group, as before, and nothing is read
        // by slices.
        let (bytes, _, _) = wide_section();
        let budget = test_budget(1 << 30);
        budget.set_past_group_line(true);
        let (_cache, section) = wide_learned(&bytes, budget).await;
        budget.set_past_group_line(false);

        drop(section.hold_groups_of(&[FieldId(WIDE_INTS + 1)]));
        assert_eq!(section.kept_groups(), 1, "the group is kept");
        assert_eq!(section.group_slice_reads(), 0);
    }

    #[tokio::test]
    async fn runs_past_an_eighth_of_their_group_read_it_whole() {
        // The wide section cached, past the group line: one statement holds every integer
        // column, whose runs together are the whole integer group, so it is decoded once rather
        // than read by slices.
        let (bytes, _, whole) = wide_section();
        let budget = test_budget(1 << 30);
        budget.set_past_group_line(true);
        let (_cache, section) = wide_learned(&bytes, budget).await;
        let ints: Vec<FieldId> = (0..WIDE_COLUMNS).map(|c| FieldId(WIDE_INTS + c)).collect();

        let index = section
            .directory
            .iter()
            .find(|entry| entry.field == ints[0])
            .expect("run")
            .group as usize;
        assert_eq!(
            section.group_bytes_of(&ints),
            section.groups[index].1,
            "a hold is admitted on the group's bytes"
        );
        let held = section.hold_groups_of(&ints);
        assert_eq!(section.group_slice_reads(), 0, "nothing is read by slices");
        assert_eq!(section.group_slice_bytes(), 0, "no block is read");
        assert_eq!(section.group_decodes(), 1, "the integer group is decoded");
        assert_eq!(
            section.cells.cells[index].learns.load(Ordering::Relaxed),
            1,
            "a later whole read learns nothing again"
        );
        assert_eq!(section.stat(5, ints[1]), whole.stat(5, ints[1]));
        drop(held);
    }

    #[tokio::test]
    async fn a_block_changed_since_open_removes_the_file_and_reads_as_no_statistics() {
        // The wide section cached and learned, past the group line; then one byte of each min
        // value in an integer column's run is flipped in the cache file. Offsets and lengths
        // stay valid, so the changed group decodes, to other statistics.
        //  - a read of the column finds a block that does not hash as it did when learned;
        //  - the file leaves the cache, and the read is no statistics, never the changed min.
        // This test pins block hashes to catch a change that Arrow's checks pass.
        let (bytes, _, whole) = wide_section();
        let budget = test_budget(1 << 30);
        budget.set_past_group_line(true);
        let (cache, section) = wide_learned(&bytes, budget).await;
        let column = FieldId(WIDE_INTS + 1);
        let entry = *section
            .directory
            .iter()
            .find(|entry| entry.field == column)
            .expect("run");
        let index = entry.group as usize;
        let (offset, _) = section.groups[index];
        let slices = learned(&section, index).expect("the group reads by slices");
        let min = slices.layout.array(MIN_FIELD).expect("min");
        let width = min
            .data_type()
            .primitive_width()
            .expect("fixed-width bounds");
        let values = min.buffer(1);
        let mut changed = bytes.clone();
        let (start, end) = run_range(&entry);
        for row in start..end {
            changed[offset + values.start + row * width] ^= 1;
        }
        let parsed = SummariesSection::parse(Bytes::from(changed.clone())).expect("parse");
        assert!(parsed.stat(1, column).is_some());
        assert_ne!(
            parsed.stat(1, column),
            whole.stat(1, column),
            "the change reads as other statistics"
        );
        let file = fs::read_dir(cache.files())
            .expect("cache dir")
            .map(|entry| entry.expect("entry").path())
            .find(|path| fs::metadata(path).is_ok_and(|meta| meta.len() == bytes.len() as u64))
            .expect("the section's file");
        fs::write(&file, &changed).expect("overwrite");

        assert_eq!(section.stat(1, column), None, "no statistics");
        assert!(
            !cache.cache.contains(&ContentHash::of(&bytes)),
            "the file is removed"
        );
    }

    #[tokio::test]
    async fn a_retyped_column_reads_only_the_run_that_holds_the_superfile() {
        // The wide section cached, past both lines, so no run is kept and each read reads again.
        //  - the retyped column has a run in the integer group and one in the float group;
        //  - a read of an even superfile reads the integer run, an odd one the float run;
        //  - each read finds its run from the runs' superfile rows, and reads only that run.
        let (bytes, _, whole) = wide_section();
        let budget = test_budget(1 << 30);
        budget.set_past_group_line(true);
        budget.set_past_run_line(true);
        let (_cache, section) = wide_learned(&bytes, budget).await;

        for superfile in [0, 1] {
            assert_eq!(
                section.stat(superfile, RETYPED),
                whole.stat(superfile, RETYPED)
            );
        }
        assert_eq!(section.group_slice_reads(), 2, "one run read per statement");
        assert_eq!(large_group_decodes(&section), 0);
    }

    #[test]
    fn without_a_cache_a_read_never_looks_for_slices() {
        // The wide section parsed with no cache, past both lines, so no group or run is kept.
        //  - every column of every superfile is read, the retyped one too;
        //  - whether each superfile has statistics is asked.
        // This test pins a read without a cache to skip the source and the held runs.
        let (_, _, section) = wide_section();
        let budget = test_budget(1 << 30);
        budget.set_past_group_line(true);
        budget.set_past_run_line(true);
        section.count_groups_against(budget);

        for column in wide_columns() {
            for superfile in 0..WIDE_SUPERFILES {
                let _ = section.stat(superfile, column);
            }
        }
        for superfile in 0..WIDE_SUPERFILES {
            assert!(section.row_has_statistics(superfile));
        }
        assert_eq!(
            section.slice_lookups.load(Ordering::Relaxed),
            0,
            "no lookup for slices"
        );
    }

    #[tokio::test]
    async fn whether_a_superfile_has_statistics_reads_only_superfile_rows() {
        // The wide section cached, past the group line: asking whether each superfile has
        // statistics reads runs' superfile rows only, never a whole run or group.
        let (bytes, _, whole) = wide_section();
        let budget = test_budget(1 << 30);
        budget.set_past_group_line(true);
        let (_cache, section) = wide_learned(&bytes, budget).await;

        for superfile in 0..WIDE_SUPERFILES {
            assert_eq!(
                section.row_has_statistics(superfile),
                whole.row_has_statistics(superfile)
            );
        }
        assert_eq!(section.group_slice_reads(), 0);
        assert_eq!(large_group_decodes(&section), 0);
    }

    #[tokio::test]
    async fn a_run_no_budget_keeps_is_held_reserved_and_read_once() {
        // The wide section cached, past both lines, so no run is kept.
        //  - a statement holds a column's runs: they are read by slices once, and reserved;
        //  - every read under the hold reads the held runs, and reads nothing again;
        //  - letting go of the hold gives the reservation back.
        let (bytes, _, whole) = wide_section();
        let budget = test_budget(1 << 30);
        budget.set_past_group_line(true);
        budget.set_past_run_line(true);
        let (_cache, section) = wide_learned(&bytes, budget).await;
        let column = FieldId(WIDE_INTS + 3);
        let before = budget.charged();

        let held = section.hold_groups_of(&[column]);
        assert!(budget.charged() > before, "the held runs are reserved");
        for superfile in 0..WIDE_SUPERFILES {
            assert_eq!(
                section.stat(superfile, column),
                whole.stat(superfile, column)
            );
        }
        assert_eq!(section.kept_runs(), 0);
        assert_eq!(section.group_slice_reads(), 1, "read once under the hold");
        drop(held);
        assert_eq!(budget.charged(), before, "given back");
        for run in 0..section.directory.len() {
            assert!(section.passing_run(run).is_none());
        }
        assert!(
            section
                .passing_runs
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .is_empty(),
            "no entry outlives its runs"
        );
    }

    #[tokio::test]
    async fn under_the_line_a_cached_read_never_locks_the_held_runs() {
        // The wide section cached, under the group line: every column of every superfile is read,
        // the retyped one too, and whether each superfile has statistics is asked. Nothing has
        // learned slices, so no read locks the map of runs held past the line.
        let (bytes, _, whole) = wide_section();
        let (_cache, section) = wide_cached(&bytes, test_budget(1 << 30)).await;

        for column in wide_columns() {
            for superfile in 0..WIDE_SUPERFILES {
                assert_eq!(
                    section.stat(superfile, column),
                    whole.stat(superfile, column)
                );
            }
        }
        for superfile in 0..WIDE_SUPERFILES {
            assert!(section.row_has_statistics(superfile));
        }
        assert_eq!(
            section.passing_locks.load(Ordering::Relaxed),
            0,
            "no lock of the held runs"
        );
    }

    #[tokio::test]
    async fn a_read_of_a_column_asks_the_line_once() {
        // The wide section cached and learned, past both lines, so no run is kept: a read of the
        // retyped column finds its run from the runs' superfile rows and then reads the run, both
        // by slices, asking the group line once between them.
        let (bytes, _, whole) = wide_section();
        let budget = test_budget(1 << 30);
        budget.set_past_run_line(true);
        let (_cache, section) = wide_learned(&bytes, budget).await;

        for superfile in [0, 1] {
            let before = section.line_asks.load(Ordering::Relaxed);
            assert_eq!(
                section.stat(superfile, RETYPED),
                whole.stat(superfile, RETYPED)
            );
            assert_eq!(
                section.line_asks.load(Ordering::Relaxed) - before,
                1,
                "one ask of the line per read"
            );
        }
    }

    #[tokio::test]
    async fn holds_that_drop_leave_no_more_entries_than_the_last_read() {
        // The wide section cached and learned, past both lines, so no run is kept. Statements
        // hold one integer column's runs each in turn, each read by slices and never read again.
        // Entries of dropped holds are swept at the next read by slices, so the map ends with
        // the last read's runs alone, not one per statement.
        let (bytes, _, _) = wide_section();
        let budget = test_budget(1 << 30);
        budget.set_past_run_line(true);
        let (_cache, section) = wide_learned(&bytes, budget).await;
        let columns: Vec<FieldId> = (0..16).map(|c| FieldId(WIDE_INTS + c)).collect();

        for column in &columns {
            drop(section.hold_groups_of(&[*column]));
        }
        assert_eq!(
            section.group_slice_reads(),
            columns.len(),
            "each read by slices"
        );
        let entries = section
            .passing_runs
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .len();
        assert!(
            entries <= 1,
            "the map holds the last read's run alone, not {entries}"
        );
    }

    /// `value` in a form that tells a negative NaN from a positive one.
    fn exact(value: &ScalarValue) -> String {
        match value {
            ScalarValue::Float64(Some(float)) => format!("f64 {:x}", float.to_bits()),
            other => format!("{other:?}"),
        }
    }

    #[tokio::test]
    async fn a_bounds_read_reads_each_file_s_bounds_as_the_whole_group_and_keeps_nothing() {
        // The wide section cached, past the group line.
        //  - every superfile's float bounds are read by slices, NaN ends and the retyped column
        //    among them;
        //  - each reads as the section parsed whole;
        //  - the read keeps no run and decodes no group, so a later read of the same columns reads
        //    as the whole section too.
        let (bytes, _, whole) = wide_section();
        let budget = test_budget(1 << 30);
        budget.set_past_group_line(true);
        let (_cache, section) = wide_learned(&bytes, budget).await;
        let mut floats: Vec<FieldId> = (0..WIDE_COLUMNS)
            .map(|c| FieldId(WIDE_FLOATS + c))
            .collect();
        floats.push(RETYPED);
        assert!(section.slices_bounds_of(&floats[..WIDE_COLUMNS as usize]));

        for superfile in 0..WIDE_SUPERFILES {
            let bounds = section
                .float_bounds_of(superfile, &floats)
                .expect("read by slices");
            for column in &floats {
                let expected = whole
                    .column(superfile, *column)
                    .and_then(|row| row.min_max_values());
                let exact_pair = |pair: Option<&(ScalarValue, ScalarValue)>| {
                    pair.map(|(min, max)| (exact(min), exact(max)))
                };
                assert_eq!(
                    exact_pair(bounds[column].as_ref()),
                    exact_pair(expected.as_ref()),
                    "column {column:?} of superfile {superfile}"
                );
            }
        }
        assert_eq!(section.kept_runs(), 0, "nothing is kept");
        assert_eq!(large_group_decodes(&section), 0);
        for superfile in 0..WIDE_SUPERFILES {
            assert_eq!(
                section.stat(superfile, floats[0]),
                whole.stat(superfile, floats[0])
            );
        }
    }

    #[tokio::test]
    async fn under_the_line_bounds_are_not_read_by_slices() {
        // Under the group line the footer's derive decodes and keeps the groups as before.
        let (bytes, _, _) = wide_section();
        let (_cache, section) = wide_cached(&bytes, test_budget(1 << 30)).await;
        assert!(!section.slices_bounds_of(&[FieldId(WIDE_FLOATS)]));
    }
}
