// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! Typed JSON paths: for a text column of JSON documents, each superfile
//! stores the values of the paths its own rows hold as typed columns, with
//! per-path statistics, so a JSON function on a path can read a column
//! instead of parsing every document.
//!
//! ## What is stored
//!
//! A **path** here is a chain of object keys from the document's root,
//! encoded as the `json_path` analyzer encodes it
//! ([`encode_path`](crate::superfile::fts::json_path::encode_path)). A path that steps into an array is not
//! stored: a function call with an array position parses the text.
//!
//! For each path, and for each of the four JSON functions `json_get_int`,
//! `json_get_float`, `json_get_bool` and `json_get_str`, the writer computes
//! the value the function returns on every row ([`json_values`](crate::superfile::json_values)). A path
//! gets a **type**, the function that returns a value on the most rows
//! (ties go int, float, bool, str), and a typed column holding that
//! function's value on every row, null included. So on that file the
//! function *is* the column. At most `cap` paths of a column are typed,
//! ranked by how many rows their type holds; the rest are **overflowed**:
//! listed with their statistics, and their values stored in the region's
//! **overflow column**, one `(row, value)` entry per row on which the path's
//! type returns a value, sorted by path and then row. Each overflowed
//! path's entries are a slice of it whose place its dictionary entry
//! gives, so reading one path reads that slice and not the documents. A
//! string path whose values average more than [`TEXT_BYTES`] is text, not
//! a value, and is neither typed nor overflowed: it is read by parsing.
//!
//! ## What is listed
//!
//! A column lists at most `listed` paths per superfile, the paths present
//! in the most rows. Its statistics are kept for at most twice that many
//! paths while the rows are read: a new path found with that many kept lets
//! go of the half present in the fewest rows so far, so a path common
//! anywhere in the file is kept whenever it first appears. A path kept
//! after some path was let go may have been let go itself, so its
//! statistics may miss rows: unless the file stores its values, its entry
//! answers every function by parsing. A column that left a path out says
//! its **listing is partial**, and then a path's absence from the
//! dictionary is no proof that no row holds it.
//!
//! For every function on every path the dictionary says how the file
//! answers it ([`Answer`]): from the column, from the column cast to
//! `Float64` (an integer path whose every float reading is the integer's),
//! as null (no row holds a value of that type), or by parsing.
//!
//! ## Rows the walk reads differently from the functions
//!
//! The walk reports every node of a document once, in order. The functions
//! read differently in three cases, and a row in any of them is
//! **irregular**:
//!
//!   - an object names a key twice: the functions read the first, and never
//!     step into the second, whose nodes the walk still reports;
//!   - a node nests deeper than [`MAX_DEPTH`](crate::superfile::fts::json_path::MAX_DEPTH): the walk does not
//!     enter it, and the functions do;
//!   - the text stops parsing part way: the walk stops there.
//!
//! An irregular row's values are not taken from the walk: each path is read
//! by the same lookup the functions make ([`find`](crate::superfile::json_values::find)). For the
//! typed paths this is done for every path the walk reported in the row, or
//! for every typed path when the text broke, so a typed column and its
//! statistics are exact on every row. The overflowed paths are looked up
//! for every path the walk reported, broken or not: the lookup reads the
//! same bytes with the same parser, in order, so in a text that stops
//! parsing it reaches no path the walk did not report before the break. A
//! path the walk never reported in an irregular row may still hold a value
//! there (a node past the depth bound), so a reader may take a path's
//! **absence** from the dictionary as exact only when the column has no
//! irregular rows and its listing is whole.
//!
//! ## The region
//!
//! ```text
//!   directory
//!     header   8 B magic | u32 version | u32 revision | u32 n_columns |
//!              u32 n_blocks | u64 typed_offset | u64 typed_length |
//!              u32 keys_length | u32 reserved | u64 overflow_offset |
//!              u64 overflow_length
//!     column   n_columns × 40 B: u32 field_id | u32 n_typed | u64 n_paths |
//!              u64 rows | u64 irregular_rows | u32 flags (bit 0: the
//!              listing is partial) | u32 reserved
//!     block    n_blocks × 24 B: u64 offset (from the region's start) |
//!              u32 length | u32 n_entries | u32 first_key_at | u32 crc32c
//!     keys     each block's first key, laid end to end (keys_length bytes)
//!     crc      u32 crc32c of everything above
//!   blocks     entries, sorted by key, front-coded within a block
//!   typed      a Parquet file: the typed columns, `inf.p.<leaf>`, in row
//!              groups of exactly the body's rows (typed_length 0: none)
//!   overflow   a Parquet file of the overflowed paths' entries, sorted by
//!              path and then row ([`OVERFLOW_ROW`], one value column per
//!              type, the entry's type's alone not null; overflow_length
//!              0: none)
//! ```
//!
//! Version 1 had a 48-byte header ending at `reserved`, 32-byte columns
//! ending at `irregular_rows`, no overflow column and no partial listings;
//! it is read as such.
//!
//! A key is the column's field id (`u32`, big-endian, so keys sort by
//! column) followed by the encoded path. A block's first key is in the
//! directory, so a reader finds a path's block by a binary search there and
//! decodes that block alone. Every fixed-width field is little-endian.
//!
//! An entry is: `varint shared | varint suffix_length | suffix |
//! varint rows_present | u8 store |` then, by `store`: 0, the path is
//! neither typed nor overflowed; a [`Kind`], it is typed, `varint leaf`;
//! [`OVERFLOWED`] plus a [`Kind`], it is overflowed, `varint first |
//! varint entries`, its slice of the overflow column. Then the four
//! functions' statistics, int, float, bool, str, each `u8 answer | varint
//! nonnull |` and, when `nonnull > 0`, the bounds below; then `varint
//! text_rows | varint text_words`, the path's words as a field
//! ([`TextCounts`]); and last `varint integers | varint floats | varint
//! bools | varint strings | varint arrays`, the rows holding the path by
//! the type of their value there ([`ValueTypes`]):
//!
//! | function | bounds |
//! | --- | --- |
//! | int | `zigzag min`, `zigzag max`, `u8 has_sum`, `[zigzag sum]` |
//! | float | `f64 min`, `f64 max`, `f64 sum` |
//! | bool | `u8 min`, `u8 max` |
//! | str | `u8 exact` (bit 0 min, bit 1 max), `varint length`, min, `varint length`, max |
//!
//! Float bounds are in the IEEE total order, the order Arrow compares
//! floats in. A string bound is cut to [`STRING_BOUND_BYTES`]: a cut
//! minimum is still at most every value, and a cut maximum is a prefix that
//! every value is below or starts with.
//!
//! The typed values are the registered functions' semantics, so the
//! dictionary records [`REVISION`]: a reader whose revision differs reads
//! the file as if it had no typed paths.

use std::{
    collections::{HashMap, HashSet},
    fs::File,
    io::{self, BufWriter, Cursor, Read, Seek, SeekFrom, Write},
    ops::Range,
    path::Path,
    sync::Arc,
};

use arrow_array::{
    Array, ArrayRef, BooleanArray, Float64Array, Int64Array, RecordBatch, StringArray, UInt32Array,
    builder::{BooleanBuilder, Float64Builder, Int64Builder, StringBuilder},
    cast::AsArray,
    new_null_array,
};
use arrow_schema::{ArrowError, DataType, Field, Schema, SchemaRef};
use parquet::{
    arrow::ArrowWriter,
    basic::{Compression, Encoding},
    errors::ParquetError,
    file::{metadata::KeyValue, properties::WriterProperties},
    schema::types::ColumnPath,
};

use crate::{
    superfile::{
        format::{checksum::crc32c, u32_le_at, u64_le_at},
        fts::{
            json_path::{FlattenVisitor, JsonNode, PathStep, decode_path, encode_path, flatten},
            tokenize::StandardTokenizer,
        },
        json_values::{
            Step, ValueType, Values, field_texts, find, node_type, node_values, read_type,
            read_values,
        },
    },
    utils::varint::{push_u64_varint, read_u64_varint},
};

/// 8-byte magic at the start of the region: `INF` + `PTH` + `01`. The
/// trailing `01` is part of the region's identity, not its version, which
/// is the `u32` after it.
pub(crate) const MAGIC: &[u8; 8] = b"INFPTH01";

/// The region version this engine writes. It reads this one,
/// [`VERSION_2`] and [`VERSION_1`].
pub(crate) const VERSION: u32 = 3;

/// The second region version: entries count a path's words and value
/// types, with no overflow column and no partial listings.
pub(crate) const VERSION_2: u32 = 2;

/// The first region version: entries count neither a path's words nor its
/// value types, with no overflow column and no partial listings.
pub(crate) const VERSION_1: u32 = 1;

/// The semantics of the stored values: what each function returns for each
/// value ([`json_values`](crate::superfile::json_values)). Bumped whenever a function changes what it
/// reads, so files written before read as having no typed paths.
pub(crate) const REVISION: u32 = 1;

/// Typed paths per column per superfile, unless the table sets its own.
pub(crate) const DEFAULT_CAP: usize = 1024;

/// Paths listed per column per superfile, per path the column types: the
/// listing is bounded by the cap, not by the keys the documents hold.
pub(crate) const LISTED_PER_TYPED: usize = 16;

/// The store tag of an overflowed path's entry, plus its [`Kind`].
pub(crate) const OVERFLOWED: u8 = 0x10;

/// A column flag: the column's listing left some path out.
const LISTING_PARTIAL: u32 = 1;

/// The overflow column's row column: the entry's row in the superfile.
pub(crate) const OVERFLOW_ROW: &str = "row";

/// The overflow column's value columns, one per [`Kind`], in
/// [`Kind::ALL`]'s order.
pub(crate) const OVERFLOW_VALUES: [&str; 4] = ["int", "float", "bool", "str"];

/// Entries per row group of the overflow column.
const OVERFLOW_GROUP_ROWS: usize = 1 << 20;

/// Entries per data page of the overflow column: a path's slice reads the
/// pages it falls in, so a rare path reads a page or two per column.
const OVERFLOW_PAGE_ROWS: usize = 4096;

/// Entries written to the overflow column at once.
const OVERFLOW_BATCH: usize = 8192;

/// Bytes of overflowed values held decoded at once while their entries are
/// sorted by path: the values are spilled to buckets of whole paths, each
/// about this size, and sorted a bucket at a time.
const OVERFLOW_BUCKET_BYTES: u64 = 64 << 20;

/// Most overflow buckets, each an open scratch file while the rows are
/// read: past this, the buckets grow instead.
const OVERFLOW_MAX_BUCKETS: u64 = 32;

/// A string path whose values average more than this many bytes is text,
/// which the full-text index serves, and is not typed.
pub(crate) const TEXT_BYTES: u64 = 256;

/// A string bound keeps at most this many bytes of its value.
pub(crate) const STRING_BOUND_BYTES: usize = 64;

/// Entries per dictionary block.
const BLOCK_ENTRIES: usize = 64;

/// Rows of typed values held decoded at once while writing: the columns
/// are filled and written a slice at a time, so memory follows the typed
/// path count and not the row count.
const SLICE_ROWS: usize = 4096;

/// Prefix of a typed column's name in the region's Parquet file.
pub(crate) const LEAF_PREFIX: &str = "inf.p.";

const HEADER_BYTES: usize = 64;
const HEADER_BYTES_V1: usize = 48;
const COLUMN_BYTES: usize = 40;
const COLUMN_BYTES_V1: usize = 32;
const BLOCK_BYTES: usize = 24;
const CRC_BYTES: usize = 4;

/// A column whose paths a superfile stores typed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct JsonPathsColumn {
    /// The column's name in the rows the region is built from.
    pub(crate) name: String,
    /// The column's field id, which keys its paths in the region.
    pub(crate) field_id: u32,
    /// At most this many of its paths are typed per superfile.
    pub(crate) cap: usize,
    /// At most this many of its paths are listed per superfile; at least
    /// `cap`.
    pub(crate) listed: usize,
}

impl JsonPathsColumn {
    /// The column `name` with table id `field_id`, typing at most `cap`
    /// paths and listing [`LISTED_PER_TYPED`] times as many.
    pub(crate) fn new(name: String, field_id: u32, cap: usize) -> Self {
        Self {
            name,
            field_id,
            cap,
            listed: cap.saturating_mul(LISTED_PER_TYPED),
        }
    }
}

/// The type of a typed path: the function whose value its column holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(crate) enum Kind {
    Int = 1,
    Float = 2,
    Bool = 3,
    Str = 4,
}

impl Kind {
    /// In the order a tie between two functions is broken.
    pub(crate) const ALL: [Kind; 4] = [Kind::Int, Kind::Float, Kind::Bool, Kind::Str];

    pub(crate) fn from_tag(tag: u8) -> Option<Self> {
        Some(match tag {
            1 => Kind::Int,
            2 => Kind::Float,
            3 => Kind::Bool,
            4 => Kind::Str,
            _ => return None,
        })
    }

    /// Its place among the functions: in [`Kind::ALL`], a route's answers
    /// and the overflow column's value columns.
    pub(crate) fn index(self) -> usize {
        self as usize - 1
    }

    /// The Arrow type of a column of this kind, the function's return type.
    pub(crate) fn data_type(self) -> DataType {
        match self {
            Kind::Int => DataType::Int64,
            Kind::Float => DataType::Float64,
            Kind::Bool => DataType::Boolean,
            Kind::Str => DataType::Utf8,
        }
    }
}

/// The typed Parquet file's key-value entry that says, for each of its
/// columns in order, which JSON column and path it holds and how the file
/// answers each function there: what a scan needs to read the column in
/// place of the function, without the dictionary.
pub(crate) const ROUTES_KEY: &str = "inf.paths.routes";

/// One typed column's place: the JSON column and path it holds, and how the
/// file answers `json_get_int`, `json_get_float`, `json_get_bool` and
/// `json_get_str` there, in that order. The column's own type is the
/// function answered by [`Answer::Column`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Route {
    pub(crate) field_id: u32,
    /// The encoded path.
    pub(crate) path: String,
    pub(crate) answers: [Answer; 4],
}

/// `routes` as the text of [`ROUTES_KEY`]: a JSON array with one
/// `[field_id, path, answers]` per typed column, `answers` four digits.
pub(crate) fn encode_routes(routes: &[Route]) -> String {
    let rows: Vec<serde_json::Value> = routes
        .iter()
        .map(|r| {
            let answers: String = r
                .answers
                .iter()
                .map(|a| char::from(b'0' + *a as u8))
                .collect();
            serde_json::json!([r.field_id, r.path, answers])
        })
        .collect();
    serde_json::Value::Array(rows).to_string()
}

/// The routes [`encode_routes`] wrote; `None` for text it did not write.
pub(crate) fn decode_routes(text: &str) -> Option<Vec<Route>> {
    let rows: Vec<(u32, String, String)> = serde_json::from_str(text).ok()?;
    rows.into_iter()
        .map(|(field_id, path, answers)| {
            let mut tags = answers
                .bytes()
                .map(|b| Answer::from_tag(b.checked_sub(b'0')?));
            let mut next = || tags.next().flatten();
            let answers = [next()?, next()?, next()?, next()?];
            Some(Route {
                field_id,
                path,
                answers,
            })
        })
        .collect()
}

/// How a file answers one function on one path.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) enum Answer {
    /// By parsing the text.
    #[default]
    Parse = 0,
    /// From the path's typed column: the function is the path's type.
    Column = 1,
    /// From the typed column cast to `Float64`: the path is typed int, and
    /// every row's float reading is its integer's.
    Cast = 2,
    /// As null: no row holds a value the function reads.
    Null = 3,
}

impl Answer {
    pub(crate) fn from_tag(tag: u8) -> Option<Self> {
        Some(match tag {
            0 => Answer::Parse,
            1 => Answer::Column,
            2 => Answer::Cast,
            3 => Answer::Null,
            _ => return None,
        })
    }
}

/// One function's statistics on one path, over the rows of a superfile.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Stats<B> {
    pub(crate) answer: Answer,
    /// Rows on which the function returns a value.
    pub(crate) nonnull: u64,
    /// The values' bounds, when `nonnull > 0`.
    pub(crate) bounds: Option<B>,
}

impl<B> Default for Stats<B> {
    fn default() -> Self {
        Self {
            answer: Answer::Parse,
            nonnull: 0,
            bounds: None,
        }
    }
}

/// `json_get_int`'s bounds on a path.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct IntBounds {
    pub(crate) min: i64,
    pub(crate) max: i64,
    /// The values' sum; `None` past `i64`.
    pub(crate) sum: Option<i64>,
}

/// `json_get_float`'s bounds on a path, in the IEEE total order.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct FloatBounds {
    pub(crate) min: f64,
    pub(crate) max: f64,
    /// The values' sum, added in row order.
    pub(crate) sum: f64,
}

/// `json_get_bool`'s bounds on a path.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct BoolBounds {
    pub(crate) min: bool,
    pub(crate) max: bool,
}

/// `json_get_str`'s bounds on a path, each cut to [`STRING_BOUND_BYTES`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct StrBounds {
    /// At most every value; the least value itself when `min_exact`.
    pub(crate) min: String,
    pub(crate) min_exact: bool,
    /// The greatest value when `max_exact`; otherwise a prefix that every
    /// value is below or starts with.
    pub(crate) max: String,
    pub(crate) max_exact: bool,
}

/// One path of one column in a superfile's dictionary.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct PathEntry {
    pub(crate) field_id: u32,
    /// The encoded path.
    pub(crate) path: String,
    /// Rows in which the walk reports a node at the path.
    pub(crate) rows_present: u64,
    /// The path's words as a field.
    pub(crate) text: TextCounts,
    /// The rows holding the path, by the type of their value there.
    pub(crate) types: ValueTypes,
    /// The path's type and its column's index in the typed Parquet file;
    /// `None` for a path that is not typed.
    pub(crate) typed: Option<(Kind, u32)>,
    /// The path's type and its slice of the overflow column, as entries;
    /// `None` for a path that is not overflowed.
    pub(crate) overflow: Option<(Kind, Range<u64>)>,
    pub(crate) int: Stats<IntBounds>,
    pub(crate) float: Stats<FloatBounds>,
    pub(crate) bool: Stats<BoolBounds>,
    pub(crate) str: Stats<StrBounds>,
}

#[cfg(test)]
impl PathEntry {
    /// How the file answers `kind`'s function on this path.
    pub(crate) fn answer(&self, kind: Kind) -> Answer {
        match kind {
            Kind::Int => self.int.answer,
            Kind::Float => self.float.answer,
            Kind::Bool => self.bool.answer,
            Kind::Str => self.str.answer,
        }
    }

    /// Rows on which `kind`'s function returns a value.
    pub(crate) fn nonnull(&self, kind: Kind) -> u64 {
        match kind {
            Kind::Int => self.int.nonnull,
            Kind::Float => self.float.nonnull,
            Kind::Bool => self.bool.nonnull,
            Kind::Str => self.str.nonnull,
        }
    }
}

/// One column's totals in a superfile's dictionary.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ColumnTotals {
    pub(crate) field_id: u32,
    /// Paths listed.
    pub(crate) paths: u64,
    /// Paths typed.
    pub(crate) typed: u32,
    /// Rows of the superfile.
    pub(crate) rows: u64,
    /// Rows the walk reads differently from the functions (see the module
    /// docs).
    pub(crate) irregular_rows: u64,
    /// Whether the listing left some path out (see the module docs).
    pub(crate) listing_partial: bool,
}

impl ColumnTotals {
    /// Whether a path missing from the column's listing is held by no row:
    /// the listing is whole and the walk read every row as the functions
    /// do.
    pub(crate) fn absence_is_exact(&self) -> bool {
        !self.listing_partial && self.irregular_rows == 0
    }
}

// ---------------------------------------------------------------------------
// Statistics, accumulated
// ---------------------------------------------------------------------------

/// A string cut to at most `max` bytes, on a character boundary.
fn cut(value: &str, max: usize) -> &str {
    if value.len() <= max {
        return value;
    }
    let mut end = max;
    while !value.is_char_boundary(end) {
        end -= 1;
    }
    &value[..end]
}

/// One path's statistics as rows are added.
#[derive(Debug, Clone, Default)]
struct PathStats {
    rows_present: u64,
    int_nonnull: u64,
    int_min: i64,
    int_max: i64,
    int_sum: i128,
    float_nonnull: u64,
    float_min: f64,
    float_max: f64,
    float_sum: f64,
    bool_nonnull: u64,
    bool_false: bool,
    bool_true: bool,
    str_nonnull: u64,
    str_bytes: u64,
    str_bounds: Option<StrBounds>,
    /// Rows whose float reading is not their integer reading cast to
    /// `Float64`, bit for bit (both null counts as equal).
    float_not_int: u64,
    text: TextCounts,
    types: ValueTypes,
}

/// A path's words as a field: the texts a ranked search on the field scores
/// ([`field_texts`]), counted the way a text column's index counts its
/// rows' words for BM25.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct TextCounts {
    /// Rows whose text at the path has at least one word.
    pub(crate) rows: u64,
    /// Those rows' words, summed.
    pub(crate) words: u64,
}

/// The rows holding a path, by the type of the value they hold there: the
/// types a loader that gives each field a column of its own types the field
/// by. An object or a null is not counted: an object's members are paths of
/// their own, and a null holds no value.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct ValueTypes {
    /// An integer that fits `i64`.
    pub(crate) integers: u64,
    /// Any other number.
    pub(crate) floats: u64,
    pub(crate) bools: u64,
    pub(crate) strings: u64,
    pub(crate) arrays: u64,
}

impl ValueTypes {
    fn add(&mut self, value: Option<ValueType>) {
        match value {
            Some(ValueType::Integer) => self.integers += 1,
            Some(ValueType::Float) => self.floats += 1,
            Some(ValueType::Bool) => self.bools += 1,
            Some(ValueType::String) => self.strings += 1,
            Some(ValueType::Array) => self.arrays += 1,
            Some(ValueType::Object | ValueType::Null) | None => {}
        }
    }
}

/// How many words `text` holds, by the tokenizer the path index takes a
/// document's words with.
pub(crate) fn word_count(text: &str) -> u64 {
    let mut n = 0u64;
    StandardTokenizer.tokenize_each_inline(text, |_| n += 1);
    n
}

/// A field's keys as its encoded path.
pub(crate) fn key_path(keys: &[impl AsRef<str>]) -> String {
    let steps: Vec<PathStep<'_>> = keys.iter().map(|key| PathStep::Key(key.as_ref())).collect();
    encode_path(&steps)
}

impl PathStats {
    fn add(&mut self, values: &Values<impl AsRef<str>>) {
        if let Some(v) = values.int {
            if self.int_nonnull == 0 {
                (self.int_min, self.int_max) = (v, v);
            } else {
                self.int_min = self.int_min.min(v);
                self.int_max = self.int_max.max(v);
            }
            self.int_nonnull += 1;
            self.int_sum += i128::from(v);
        }
        if let Some(v) = values.float {
            if self.float_nonnull == 0 {
                (self.float_min, self.float_max) = (v, v);
            } else {
                if v.total_cmp(&self.float_min).is_lt() {
                    self.float_min = v;
                }
                if v.total_cmp(&self.float_max).is_gt() {
                    self.float_max = v;
                }
            }
            self.float_nonnull += 1;
            self.float_sum += v;
        }
        if let Some(v) = values.bool {
            self.bool_nonnull += 1;
            if v {
                self.bool_true = true;
            } else {
                self.bool_false = true;
            }
        }
        if let Some(v) = &values.str {
            self.add_str(v.as_ref());
        }
        let int_as_float = values.int.map(|v| v as f64);
        if int_as_float.map(f64::to_bits) != values.float.map(f64::to_bits) {
            self.float_not_int += 1;
        }
    }

    fn add_str(&mut self, value: &str) {
        self.str_nonnull += 1;
        self.str_bytes += value.len() as u64;
        let bound = |value: &str| {
            let head = cut(value, STRING_BOUND_BYTES);
            (head.to_owned(), head.len() == value.len())
        };
        let Some(bounds) = &mut self.str_bounds else {
            let (head, exact) = bound(value);
            self.str_bounds = Some(StrBounds {
                min: head.clone(),
                min_exact: exact,
                max: head,
                max_exact: exact,
            });
            return;
        };
        // A cut minimum is at most every value seen, so anything below it
        // is the new least value.
        if value < bounds.min.as_str() {
            (bounds.min, bounds.min_exact) = bound(value);
        }
        // Every value seen is below the maximum or, when it is cut, starts
        // with it. A value above it that does not start with it is above
        // every value seen.
        let above = value > bounds.max.as_str()
            && (bounds.max_exact || !value.starts_with(bounds.max.as_str()));
        if above {
            (bounds.max, bounds.max_exact) = bound(value);
        }
    }

    fn nonnull(&self, kind: Kind) -> u64 {
        match kind {
            Kind::Int => self.int_nonnull,
            Kind::Float => self.float_nonnull,
            Kind::Bool => self.bool_nonnull,
            Kind::Str => self.str_nonnull,
        }
    }

    /// The path's type: the function holding a value on the most rows,
    /// ties broken in [`Kind::ALL`]'s order. `None` when no function holds
    /// one, or when the strings are text.
    fn kind(&self) -> Option<Kind> {
        let mut best: Option<(Kind, u64)> = None;
        for kind in Kind::ALL {
            let n = self.nonnull(kind);
            if n > 0 && best.is_none_or(|(_, b)| n > b) {
                best = Some((kind, n));
            }
        }
        let (kind, n) = best?;
        (kind != Kind::Str || self.str_bytes <= TEXT_BYTES * n).then_some(kind)
    }

    /// The dictionary entry these statistics make, for a path stored as
    /// `store`.
    fn entry(&self, field_id: u32, path: String, store: Store) -> PathEntry {
        let (typed, overflow) = match store {
            Store::None => (None, None),
            Store::Typed(kind, leaf) => (Some((kind, leaf)), None),
            Store::Overflow(kind, slice) => (None, Some((kind, slice))),
        };
        let stored = typed.map(|(k, _)| k).or(overflow.as_ref().map(|(k, _)| *k));
        let answer = |kind: Kind| match stored {
            Some(t) if t == kind => Answer::Column,
            Some(Kind::Int) if kind == Kind::Float && self.float_not_int == 0 => Answer::Cast,
            _ if self.nonnull(kind) == 0 => Answer::Null,
            _ => Answer::Parse,
        };
        let stats = |kind: Kind| (answer(kind), self.nonnull(kind));
        let (int_answer, int_nonnull) = stats(Kind::Int);
        let (float_answer, float_nonnull) = stats(Kind::Float);
        let (bool_answer, bool_nonnull) = stats(Kind::Bool);
        let (str_answer, str_nonnull) = stats(Kind::Str);
        PathEntry {
            field_id,
            path,
            rows_present: self.rows_present,
            text: self.text,
            types: self.types,
            typed,
            overflow,
            int: Stats {
                answer: int_answer,
                nonnull: int_nonnull,
                bounds: (int_nonnull > 0).then(|| IntBounds {
                    min: self.int_min,
                    max: self.int_max,
                    sum: i64::try_from(self.int_sum).ok(),
                }),
            },
            float: Stats {
                answer: float_answer,
                nonnull: float_nonnull,
                bounds: (float_nonnull > 0).then_some(FloatBounds {
                    min: self.float_min,
                    max: self.float_max,
                    sum: self.float_sum,
                }),
            },
            bool: Stats {
                answer: bool_answer,
                nonnull: bool_nonnull,
                bounds: (bool_nonnull > 0).then_some(BoolBounds {
                    min: !self.bool_false,
                    max: self.bool_true,
                }),
            },
            str: Stats {
                answer: str_answer,
                nonnull: str_nonnull,
                bounds: self.str_bounds.clone().filter(|_| str_nonnull > 0),
            },
        }
    }
}

/// Where a listed path's values are stored.
enum Store {
    /// Nowhere: the file parses the path.
    None,
    /// In the typed column of this leaf.
    Typed(Kind, u32),
    /// In this slice of the overflow column.
    Overflow(Kind, Range<u64>),
}

// ---------------------------------------------------------------------------
// One row's walk
// ---------------------------------------------------------------------------

/// Whether an encoded path steps through keys alone: no unescaped `[`.
pub(crate) fn is_key_path(path: &str) -> bool {
    let mut bytes = path.bytes();
    while let Some(b) = bytes.next() {
        match b {
            b'\\' => {
                bytes.next();
            }
            b'[' => return false,
            _ => {}
        }
    }
    true
}

/// A path's keys, outermost first; `None` for a path with an array step.
pub(crate) fn key_steps(path: &str) -> Option<Vec<String>> {
    decode_path(path)?.into_iter().collect()
}

/// A path's value in `text`, as the functions read it.
fn find_values(text: &str, path: &str) -> Values<String> {
    let Some(keys) = key_steps(path) else {
        return Values::default();
    };
    let steps: Vec<Step<'_>> = keys.iter().map(|key| Step::Key(key)).collect();
    find(text, &steps, read_values).unwrap_or_default()
}

/// The type of a path's value in `text`, as [`find_values`] finds it.
fn find_type(text: &str, path: &str) -> Option<ValueType> {
    let keys = key_steps(path)?;
    let steps: Vec<Step<'_>> = keys.iter().map(|key| Step::Key(key)).collect();
    find(text, &steps, read_type)
}

/// One node the walk reported at a key path, its path and string value
/// held in the row's buffers.
#[derive(Debug, Clone)]
struct Node {
    path: Range<usize>,
    values: Values<Range<usize>>,
    value_type: ValueType,
}

/// One document's key-path nodes, as the walk reports them.
#[derive(Default)]
struct Row {
    paths: String,
    strings: String,
    nodes: Vec<Node>,
    irregular: bool,
    broken: bool,
}

impl Row {
    fn read(&mut self, text: Option<&str>) {
        self.paths.clear();
        self.strings.clear();
        self.nodes.clear();
        self.irregular = false;
        self.broken = false;
        if let Some(text) = text {
            flatten(text, self);
        }
    }

    fn path(&self, node: &Node) -> &str {
        &self.paths[node.path.clone()]
    }

    fn values(&self, node: &Node) -> Values<&str> {
        let Values {
            int,
            float,
            bool,
            str,
        } = &node.values;
        Values {
            int: *int,
            float: *float,
            bool: *bool,
            str: str.clone().map(|r| &self.strings[r]),
        }
    }

    /// The distinct paths the walk reported, in the order first reported.
    fn distinct_paths(&self) -> Vec<&str> {
        let mut seen = HashSet::new();
        self.nodes
            .iter()
            .map(|node| self.path(node))
            .filter(|path| seen.insert(*path))
            .collect()
    }
}

impl FlattenVisitor for Row {
    fn node(&mut self, path: &str, node: JsonNode<'_>, _ordinal: usize) {
        if !is_key_path(path) {
            return;
        }
        let start = self.paths.len();
        self.paths.push_str(path);
        let values = node_values(&node);
        let value_type = node_type(&node);
        let str = values.str.map(|value| {
            let at = self.strings.len();
            self.strings.push_str(value);
            at..self.strings.len()
        });
        self.nodes.push(Node {
            path: start..self.paths.len(),
            values: Values {
                int: values.int,
                float: values.float,
                bool: values.bool,
                str,
            },
            value_type,
        });
    }

    fn too_deep(&mut self, _path: &str) {
        self.irregular = true;
    }

    fn broken(&mut self) {
        self.irregular = true;
        self.broken = true;
    }

    fn repeated_key(&mut self, _path: &str) {
        self.irregular = true;
    }
}

// ---------------------------------------------------------------------------
// Documents
// ---------------------------------------------------------------------------

/// A column of documents, read row by row.
enum Texts<'a> {
    Utf8(&'a arrow_array::StringArray),
    LargeUtf8(&'a arrow_array::LargeStringArray),
    Utf8View(&'a arrow_array::StringViewArray),
    Other(ArrayRef),
}

impl<'a> Texts<'a> {
    fn new(array: &'a ArrayRef) -> Result<Self, ArrowError> {
        Ok(match array.data_type() {
            DataType::Utf8 => Texts::Utf8(array.as_string::<i32>()),
            DataType::LargeUtf8 => Texts::LargeUtf8(array.as_string::<i64>()),
            DataType::Utf8View => Texts::Utf8View(array.as_string_view()),
            _ => Texts::Other(arrow::compute::cast(array, &DataType::Utf8)?),
        })
    }

    fn get(&self, row: usize) -> Option<&str> {
        match self {
            Texts::Utf8(a) => a.is_valid(row).then(|| a.value(row)),
            Texts::LargeUtf8(a) => a.is_valid(row).then(|| a.value(row)),
            Texts::Utf8View(a) => a.is_valid(row).then(|| a.value(row)),
            Texts::Other(a) => {
                let a = a.as_string::<i32>();
                a.is_valid(row).then(|| a.value(row))
            }
        }
    }
}

/// Call `each` with every row's documents, one per column of `columns`
/// (`None` where the batch lacks the column or the row is null), in row
/// order.
fn for_each_row<I>(
    batches: I,
    columns: &[JsonPathsColumn],
    mut each: impl FnMut(&[Option<&str>]) -> Result<(), RegionError>,
) -> Result<(), RegionError>
where
    I: IntoIterator<Item = Result<RecordBatch, ArrowError>>,
{
    for batch in batches {
        let batch = batch?;
        let arrays: Vec<Option<ArrayRef>> = columns
            .iter()
            .map(|c| batch.column_by_name(&c.name).cloned())
            .collect();
        let texts = arrays
            .iter()
            .map(|a| a.as_ref().map(Texts::new).transpose())
            .collect::<Result<Vec<_>, _>>()?;
        let mut texts_of_row: Vec<Option<&str>> = Vec::with_capacity(columns.len());
        for row in 0..batch.num_rows() {
            texts_of_row.clear();
            texts_of_row.extend(texts.iter().map(|t| t.as_ref().and_then(|t| t.get(row))));
            each(&texts_of_row)?;
        }
    }
    Ok(())
}

/// An error building the region.
#[derive(Debug, thiserror::Error)]
pub(crate) enum RegionError {
    #[error("arrow: {0}")]
    Arrow(#[from] ArrowError),
    #[error("parquet: {0}")]
    Parquet(#[from] ParquetError),
    #[error("I/O: {0}")]
    Io(#[from] io::Error),
}

impl From<RegionError> for io::Error {
    fn from(e: RegionError) -> Self {
        match e {
            RegionError::Io(e) => e,
            other => io::Error::other(other),
        }
    }
}

// ---------------------------------------------------------------------------
// Building
// ---------------------------------------------------------------------------

/// A built region: its bytes as a stream, the stream's length and the
/// length of the directory at its head. A zero `length` writes no region.
pub(crate) struct PathsRegion {
    pub(crate) region: Box<dyn Read + Send>,
    pub(crate) length: u64,
    pub(crate) directory_length: u64,
}

impl PathsRegion {
    /// No region.
    pub(crate) fn none() -> Self {
        Self {
            region: Box::new(io::empty()),
            length: 0,
            directory_length: 0,
        }
    }
}

/// One column's pass-1 state: the statistics of the key paths it keeps.
struct ColumnPass {
    paths: HashMap<Box<str>, PathStats>,
    irregular_rows: u64,
    /// Paths kept at most. A new path found with this many kept lets go of
    /// the half present in the fewest rows so far, so the paths kept are
    /// the most present whenever they first appear.
    keep: usize,
    /// Whether some path was let go.
    dropped: bool,
}

impl ColumnPass {
    fn new(column: &JsonPathsColumn) -> Self {
        Self {
            paths: HashMap::new(),
            irregular_rows: 0,
            keep: column.listed.max(column.cap).saturating_mul(2),
            dropped: false,
        }
    }

    /// The statistics of `path`, kept from now on if it is new.
    fn stats(&mut self, path: &str) -> &mut PathStats {
        if !self.paths.contains_key(path) {
            if self.paths.len() >= self.keep.max(1) {
                self.let_go();
            }
            self.paths.insert(path.into(), PathStats::default());
        }
        self.paths.get_mut(path).expect("kept above")
    }

    /// Let go of the half of the kept paths present in the fewest rows
    /// (ties by path). A path kept from then on may be one let go, so its
    /// statistics may miss rows: they rank it, and pass 2 counts it again.
    fn let_go(&mut self) {
        let mut ranked: Vec<(u64, Box<str>)> = self
            .paths
            .iter()
            .map(|(path, stats)| (stats.rows_present, path.clone()))
            .collect();
        ranked.sort_unstable();
        for (_, path) in ranked.into_iter().take(self.paths.len().div_ceil(2)) {
            self.paths.remove(&path);
        }
        self.dropped = true;
    }

    /// Add one row, its text `text` and its walk `row`.
    fn add(&mut self, text: Option<&str>, row: &Row) {
        if !row.irregular {
            for node in &row.nodes {
                let values = row.values(node);
                let stats = self.stats(row.path(node));
                stats.rows_present += 1;
                stats.add(&values);
            }
        } else {
            self.irregular_rows += 1;
            let text = text.unwrap_or_default();
            for path in row.distinct_paths() {
                let values = find_values(text, path);
                let stats = self.stats(path);
                stats.rows_present += 1;
                stats.add(&values);
            }
        }
    }

    /// The column's listing: at most `listed` of the kept paths, those
    /// present in the most rows (ties by path).
    fn listing(self, listed: usize) -> Listing {
        let ColumnPass {
            paths,
            irregular_rows,
            dropped,
            ..
        } = self;
        let mut paths: Vec<(Box<str>, PathStats)> = paths.into_iter().collect();
        let mut partial = dropped;
        if paths.len() > listed {
            paths.sort_by(|a, b| {
                b.1.rows_present
                    .cmp(&a.1.rows_present)
                    .then_with(|| a.0.cmp(&b.0))
            });
            paths.truncate(listed);
            partial = true;
        }
        Listing {
            paths,
            irregular_rows,
            partial,
        }
    }
}

/// Call `count` with each field of `text` ([`field_texts`]) that has words,
/// at a path the walk reported in `row`, and its words: so every path
/// counted is one the dictionary can list.
fn field_words(text: &str, row: &Row, mut count: impl FnMut(&str, u64)) {
    if row.nodes.is_empty() {
        return;
    }
    let Some(fields) = field_texts(text) else {
        return;
    };
    let reported: HashSet<&str> = row.distinct_paths().into_iter().collect();
    for (keys, field) in fields {
        let words = word_count(&field);
        if words == 0 {
            continue;
        }
        let path = key_path(keys.as_slice());
        if reported.contains(path.as_str()) {
            count(&path, words);
        }
    }
}

/// One column's listed paths, with their pass-1 statistics.
struct Listing {
    paths: Vec<(Box<str>, PathStats)>,
    irregular_rows: u64,
    /// Whether some path the rows hold is not listed.
    partial: bool,
}

/// A typed column's values in the current slice, by row within it.
enum Slice {
    Int(Vec<(u32, i64)>),
    Float(Vec<(u32, f64)>),
    Bool(Vec<(u32, bool)>),
    Str(Vec<(u32, Range<usize>)>, String),
}

impl Slice {
    fn new(kind: Kind) -> Self {
        match kind {
            Kind::Int => Slice::Int(Vec::new()),
            Kind::Float => Slice::Float(Vec::new()),
            Kind::Bool => Slice::Bool(Vec::new()),
            Kind::Str => Slice::Str(Vec::new(), String::new()),
        }
    }

    fn push(&mut self, row: u32, values: &Values<impl AsRef<str>>) {
        match self {
            Slice::Int(v) => v.extend(values.int.map(|x| (row, x))),
            Slice::Float(v) => v.extend(values.float.map(|x| (row, x))),
            Slice::Bool(v) => v.extend(values.bool.map(|x| (row, x))),
            Slice::Str(v, data) => {
                if let Some(s) = &values.str {
                    let at = data.len();
                    data.push_str(s.as_ref());
                    v.push((row, at..data.len()));
                }
            }
        }
    }

    fn is_empty(&self) -> bool {
        match self {
            Slice::Int(v) => v.is_empty(),
            Slice::Float(v) => v.is_empty(),
            Slice::Bool(v) => v.is_empty(),
            Slice::Str(v, _) => v.is_empty(),
        }
    }

    /// The slice's `rows` values as a column, and the slice emptied.
    fn take(&mut self, kind: Kind, rows: usize) -> ArrayRef {
        if self.is_empty() {
            return new_null_array(&kind.data_type(), rows);
        }
        fn dense<T: Copy>(values: &[(u32, T)], rows: usize) -> Vec<Option<T>> {
            let mut out = vec![None; rows];
            for &(row, v) in values {
                out[row as usize] = Some(v);
            }
            out
        }
        let array: ArrayRef = match self {
            Slice::Int(v) => Arc::new(Int64Array::from(dense(v, rows))),
            Slice::Float(v) => Arc::new(Float64Array::from(dense(v, rows))),
            Slice::Bool(v) => Arc::new(BooleanArray::from(dense(v, rows))),
            Slice::Str(v, data) => {
                let mut out: Vec<Option<&str>> = vec![None; rows];
                for (row, range) in v.iter() {
                    out[*row as usize] = Some(&data[range.clone()]);
                }
                Arc::new(StringArray::from(out))
            }
        };
        *self = Slice::new(kind);
        array
    }
}

/// The typed Parquet file as pass 2 writes it: a slice of rows at a time,
/// in the body's row groups.
struct TypedWriter {
    writer: ArrowWriter<File>,
    schema: SchemaRef,
    kinds: Vec<Kind>,
    slices: Vec<Slice>,
    /// The body's row groups not begun yet.
    groups: std::vec::IntoIter<usize>,
    /// Rows left in the current row group.
    group_left: usize,
    /// Rows in the current slice.
    slice_rows: usize,
}

impl TypedWriter {
    fn new(
        kinds: Vec<Kind>,
        row_groups: &[usize],
        compression: Compression,
        scratch: &Path,
    ) -> Result<Self, RegionError> {
        let schema: SchemaRef = Arc::new(Schema::new(
            kinds
                .iter()
                .enumerate()
                .map(|(leaf, kind)| {
                    Field::new(format!("{LEAF_PREFIX}{leaf}"), kind.data_type(), true)
                })
                .collect::<Vec<_>>(),
        ));
        let props = WriterProperties::builder()
            .set_compression(compression)
            .set_max_row_group_row_count(None)
            .build();
        let file = tempfile::tempfile_in(scratch)?;
        let writer = ArrowWriter::try_new(file, Arc::clone(&schema), Some(props))?;
        let mut groups: std::vec::IntoIter<usize> = row_groups
            .iter()
            .copied()
            .filter(|&n| n > 0)
            .collect::<Vec<_>>()
            .into_iter();
        let group_left = groups.next().unwrap_or(0);
        Ok(Self {
            writer,
            schema,
            slices: kinds.iter().map(|kind| Slice::new(*kind)).collect(),
            kinds,
            groups,
            group_left,
            slice_rows: 0,
        })
    }

    /// Put `values` in `leaf`'s column on the current row.
    fn put(&mut self, leaf: usize, values: &Values<&str>) {
        self.slices[leaf].push(self.slice_rows as u32, values);
    }

    /// End the current row: write the slice when it is full or ends the row
    /// group, and end the row group when it is full.
    fn row_done(&mut self) -> Result<(), RegionError> {
        if self.group_left == 0 {
            return Err(RegionError::Io(io::Error::other(
                "typed paths: more rows than the body's row groups hold",
            )));
        }
        self.slice_rows += 1;
        self.group_left -= 1;
        if self.slice_rows == SLICE_ROWS || self.group_left == 0 {
            let rows = self.slice_rows;
            let arrays: Vec<ArrayRef> = self
                .slices
                .iter_mut()
                .zip(&self.kinds)
                .map(|(slice, kind)| slice.take(*kind, rows))
                .collect();
            self.writer
                .write(&RecordBatch::try_new(Arc::clone(&self.schema), arrays)?)?;
            self.slice_rows = 0;
        }
        if self.group_left == 0 {
            self.writer.flush()?;
            self.group_left = self.groups.next().unwrap_or(0);
        }
        Ok(())
    }

    /// The file, with `routes` in its footer, and its length.
    fn finish(mut self, routes: &[Route]) -> Result<(File, u64), RegionError> {
        self.writer.append_key_value_metadata(KeyValue::new(
            ROUTES_KEY.to_string(),
            encode_routes(routes),
        ));
        let mut file = self.writer.into_inner()?;
        let length = file.seek(SeekFrom::End(0))?;
        file.seek(SeekFrom::Start(0))?;
        Ok((file, length))
    }
}

/// The overflow column's schema: [`OVERFLOW_ROW`], then one value column per
/// [`Kind`].
pub(crate) fn overflow_schema() -> SchemaRef {
    let mut fields = vec![Field::new(OVERFLOW_ROW, DataType::UInt32, false)];
    fields.extend(
        Kind::ALL
            .iter()
            .zip(OVERFLOW_VALUES)
            .map(|(kind, name)| Field::new(name, kind.data_type(), true)),
    );
    Arc::new(Schema::new(fields))
}

/// Overflow entries gathered for one write.
#[derive(Default)]
struct OverflowBatch {
    rows: Vec<u32>,
    int: Int64Builder,
    float: Float64Builder,
    bool: BooleanBuilder,
    str: StringBuilder,
}

impl OverflowBatch {
    fn len(&self) -> usize {
        self.rows.len()
    }

    /// Add an entry of `kind`: `row`, and the value a spill record holds at
    /// `bytes[at..]`.
    fn push(&mut self, kind: Kind, row: u32, bytes: &[u8], at: usize) -> Result<(), RegionError> {
        let bad = || RegionError::Io(io::Error::other("typed paths: overflow spill cut short"));
        let mut at = at;
        self.rows.push(row);
        match kind {
            Kind::Int => self
                .int
                .append_value(unzigzag(read_u64_varint(bytes, &mut at).ok_or_else(bad)?)),
            Kind::Float => {
                let raw = bytes.get(at..at + 8).ok_or_else(bad)?;
                self.float
                    .append_value(f64::from_le_bytes(raw.try_into().expect("eight bytes")));
            }
            Kind::Bool => self.bool.append_value(*bytes.get(at).ok_or_else(bad)? != 0),
            Kind::Str => {
                let len = read_u64_varint(bytes, &mut at).ok_or_else(bad)? as usize;
                let raw = at
                    .checked_add(len)
                    .and_then(|end| bytes.get(at..end))
                    .ok_or_else(bad)?;
                self.str
                    .append_value(std::str::from_utf8(raw).map_err(|_| bad())?);
            }
        }
        if kind != Kind::Int {
            self.int.append_null();
        }
        if kind != Kind::Float {
            self.float.append_null();
        }
        if kind != Kind::Bool {
            self.bool.append_null();
        }
        if kind != Kind::Str {
            self.str.append_null();
        }
        Ok(())
    }

    /// The entries gathered as a batch of `schema`, and the batch emptied.
    fn take(&mut self, schema: &SchemaRef) -> Result<RecordBatch, ArrowError> {
        let rows = UInt32Array::from(std::mem::take(&mut self.rows));
        RecordBatch::try_new(
            Arc::clone(schema),
            vec![
                Arc::new(rows),
                Arc::new(self.int.finish()),
                Arc::new(self.float.finish()),
                Arc::new(self.bool.finish()),
                Arc::new(self.str.finish()),
            ],
        )
    }
}

/// The overflowed paths' values as pass 2 reads them, in row order,
/// spilled to buckets of whole paths, which are sorted by path one at a
/// time when the column is written.
///
/// A spill record is `varint path | varint row |` and the value: a zigzag
/// varint, 8 bytes of float, a byte of bool, or `varint length |` bytes.
struct OverflowSpill {
    /// Per overflowed path, in key order: its type and its bucket.
    kinds: Vec<Kind>,
    bucket_of: Vec<usize>,
    /// Per overflowed path: the statistics of the values stored.
    stats: Vec<PathStats>,
    buckets: Vec<BufWriter<File>>,
    record: Vec<u8>,
}

impl OverflowSpill {
    /// Buckets for `paths`, in key order: each path's type and its pass-1
    /// statistics, which say how many values it will hold.
    fn new(paths: &[(Kind, &PathStats)], scratch: &Path) -> io::Result<Self> {
        // A record's path, row and value, roughly.
        let bytes = |kind: Kind, stats: &PathStats| {
            let strings = if kind == Kind::Str {
                stats.str_bytes
            } else {
                0
            };
            stats.nonnull(kind) * 12 + strings
        };
        let total: u64 = paths.iter().map(|(k, s)| bytes(*k, s)).sum();
        let budget = OVERFLOW_BUCKET_BYTES.max(total.div_ceil(OVERFLOW_MAX_BUCKETS));
        let mut bucket_of = Vec::with_capacity(paths.len());
        let (mut bucket, mut filled) = (0usize, 0u64);
        for (kind, stats) in paths {
            let b = bytes(*kind, stats);
            if filled > 0 && filled + b > budget {
                bucket += 1;
                filled = 0;
            }
            filled += b;
            bucket_of.push(bucket);
        }
        let n_buckets = if paths.is_empty() { 0 } else { bucket + 1 };
        let buckets = (0..n_buckets)
            .map(|_| Ok(BufWriter::new(tempfile::tempfile_in(scratch)?)))
            .collect::<io::Result<_>>()?;
        Ok(Self {
            kinds: paths.iter().map(|(kind, _)| *kind).collect(),
            bucket_of,
            stats: vec![PathStats::default(); paths.len()],
            buckets,
            record: Vec::new(),
        })
    }

    /// Add overflowed path `path`'s values on row `row`.
    fn push(&mut self, path: usize, row: u32, values: &Values<&str>) -> io::Result<()> {
        self.stats[path].add(values);
        let record = &mut self.record;
        record.clear();
        push_u64_varint(record, path as u64);
        push_u64_varint(record, u64::from(row));
        match self.kinds[path] {
            Kind::Int => match values.int {
                Some(v) => push_u64_varint(record, zigzag(v)),
                None => return Ok(()),
            },
            Kind::Float => match values.float {
                Some(v) => record.extend_from_slice(&v.to_le_bytes()),
                None => return Ok(()),
            },
            Kind::Bool => match values.bool {
                Some(v) => record.push(u8::from(v)),
                None => return Ok(()),
            },
            Kind::Str => match values.str {
                Some(v) => {
                    push_u64_varint(record, v.len() as u64);
                    record.extend_from_slice(v.as_bytes());
                }
                None => return Ok(()),
            },
        }
        self.buckets[self.bucket_of[path]].write_all(record)
    }

    /// The overflow column, in a scratch file, and its length; each path's
    /// slice of it; and each path's statistics.
    fn finish(self, compression: Compression, scratch: &Path) -> Result<Overflowed, RegionError> {
        let bad = || RegionError::Io(io::Error::other("typed paths: overflow spill cut short"));
        let OverflowSpill {
            kinds,
            bucket_of,
            stats,
            buckets,
            ..
        } = self;
        let schema = overflow_schema();
        // Each path's rows ascend, so the row column delta-encodes to a
        // few bits an entry where a dictionary or plain u32s take four bytes.
        let row = ColumnPath::from(OVERFLOW_ROW);
        let props = WriterProperties::builder()
            .set_compression(compression)
            .set_max_row_group_row_count(Some(OVERFLOW_GROUP_ROWS))
            .set_data_page_row_count_limit(OVERFLOW_PAGE_ROWS)
            .set_write_batch_size(OVERFLOW_PAGE_ROWS)
            .set_column_dictionary_enabled(row.clone(), false)
            .set_column_encoding(row, Encoding::DELTA_BINARY_PACKED)
            .build();
        let mut writer = ArrowWriter::try_new(
            tempfile::tempfile_in(scratch)?,
            Arc::clone(&schema),
            Some(props),
        )?;
        let mut batch = OverflowBatch::default();
        let mut slices = vec![0..0; kinds.len()];
        let mut written = 0u64;
        let mut first = 0usize;
        for (b, bucket) in buckets.into_iter().enumerate() {
            let mut file = bucket.into_inner().map_err(|e| e.into_error())?;
            file.seek(SeekFrom::Start(0))?;
            let mut bytes = Vec::new();
            file.read_to_end(&mut bytes)?;
            drop(file);
            // (path, row, where its value starts), in row order per path.
            let mut records: Vec<(u32, u32, usize)> = Vec::new();
            let mut at = 0usize;
            while at < bytes.len() {
                let path = read_u64_varint(&bytes, &mut at).ok_or_else(bad)?;
                let row = read_u64_varint(&bytes, &mut at).ok_or_else(bad)?;
                let path = u32::try_from(path).map_err(|_| bad())?;
                let row = u32::try_from(row).map_err(|_| bad())?;
                let value_at = at;
                match kinds.get(path as usize).ok_or_else(bad)? {
                    Kind::Int => {
                        read_u64_varint(&bytes, &mut at).ok_or_else(bad)?;
                    }
                    Kind::Float => at += 8,
                    Kind::Bool => at += 1,
                    Kind::Str => {
                        let len = read_u64_varint(&bytes, &mut at).ok_or_else(bad)?;
                        at = at.checked_add(len as usize).ok_or_else(bad)?;
                    }
                }
                records.push((path, row, value_at));
            }
            // Stable: each path's rows stay in row order.
            records.sort_by_key(|r| r.0);
            let end = first + bucket_of[first..].iter().take_while(|&&x| x == b).count();
            let mut next = records.iter().peekable();
            for path in first..end {
                let start = written;
                while let Some(&&(p, row, value_at)) = next.peek() {
                    if p as usize != path {
                        break;
                    }
                    next.next();
                    batch.push(kinds[path], row, &bytes, value_at)?;
                    written += 1;
                    if batch.len() == OVERFLOW_BATCH {
                        writer.write(&batch.take(&schema)?)?;
                    }
                }
                slices[path] = start..written;
            }
            if next.peek().is_some() {
                return Err(bad());
            }
            first = end;
        }
        if batch.len() > 0 {
            writer.write(&batch.take(&schema)?)?;
        }
        let mut file = writer.into_inner()?;
        let length = file.seek(SeekFrom::End(0))?;
        file.seek(SeekFrom::Start(0))?;
        Ok(Overflowed {
            file,
            length,
            slices,
            stats,
        })
    }
}

/// The overflow column as written: its file and length, and per overflowed
/// path its slice and the statistics of its stored values.
struct Overflowed {
    file: File,
    length: u64,
    slices: Vec<Range<u64>>,
    stats: Vec<PathStats>,
}

/// Where pass 2 puts a listed path's values.
#[derive(Debug, Clone, Copy)]
enum Target {
    /// In this leaf's typed column.
    Leaf(usize),
    /// In the overflow column, as this overflowed path.
    Overflow(usize),
}

/// One column's listed paths in pass 2.
struct ColumnStored {
    /// The typed and overflowed paths, by encoded path.
    targets: HashMap<Box<str>, Target>,
    /// Indices of this column's leaves.
    own: Vec<usize>,
    /// Each listed path's place in the column's listing.
    listed: HashMap<Box<str>, usize>,
    /// Each listed path's statistics over every row, in listing order.
    counts: Vec<PathStats>,
}

/// `values` borrowed.
fn borrowed(values: &Values<String>) -> Values<&str> {
    Values {
        int: values.int,
        float: values.float,
        bool: values.bool,
        str: values.str.as_deref(),
    }
}

/// The region over `columns` of the superfile's rows.
///
/// `batches` gives the rows in file order, fresh on each call: the rows are
/// read twice, once for every path's statistics and once for the typed and
/// overflowed paths' values. `row_groups` is the row count of each of the
/// body's row groups, which the typed file's row groups repeat. The typed
/// file, the overflow column and its spill are written to temporary files
/// under `scratch`.
pub(crate) fn build_region<F, I>(
    batches: F,
    row_groups: &[usize],
    columns: &[JsonPathsColumn],
    compression: Compression,
    scratch: &Path,
) -> Result<PathsRegion, RegionError>
where
    F: Fn() -> Result<I, RegionError>,
    I: IntoIterator<Item = Result<RecordBatch, ArrowError>>,
{
    let total_rows: usize = row_groups.iter().sum();
    if columns.is_empty() || total_rows == 0 {
        return Ok(PathsRegion::none());
    }

    // Pass 1: the kept key paths' statistics, per column.
    let mut passes: Vec<ColumnPass> = columns.iter().map(ColumnPass::new).collect();
    let mut row = Row::default();
    for_each_row(batches()?, columns, |texts| {
        for (pass, text) in passes.iter_mut().zip(texts) {
            row.read(*text);
            pass.add(*text, &row);
        }
        Ok(())
    })?;
    if passes.iter().all(|p| p.paths.is_empty()) {
        return Ok(PathsRegion::none());
    }
    let listings: Vec<Listing> = passes
        .into_iter()
        .zip(columns)
        .map(|(pass, column)| pass.listing(column.listed.max(column.cap)))
        .collect();

    // The typed paths: per column, the `cap` listed paths whose type holds
    // the most rows, then numbered as leaves in (column, path) order. The
    // other listed paths with a type are overflowed, numbered in key order.
    // An overflow entry names its row as a `u32`.
    let overflows = u32::try_from(total_rows).is_ok();
    let mut leaves: Vec<(usize, Box<str>, Kind)> = Vec::new();
    let mut overflowed: Vec<(usize, Box<str>, Kind, &PathStats)> = Vec::new();
    for (c, (column, listing)) in columns.iter().zip(&listings).enumerate() {
        let mut ranked: Vec<(&Box<str>, Kind, u64, &PathStats)> = listing
            .paths
            .iter()
            .filter_map(|(path, stats)| {
                let kind = stats.kind()?;
                Some((path, kind, stats.nonnull(kind), stats))
            })
            .collect();
        ranked.sort_by(|a, b| b.2.cmp(&a.2).then_with(|| a.0.cmp(b.0)));
        let rest = ranked.split_off(column.cap.min(ranked.len()));
        ranked.sort_by(|a, b| a.0.cmp(b.0));
        leaves.extend(
            ranked
                .into_iter()
                .map(|(path, kind, ..)| (c, path.clone(), kind)),
        );
        if overflows {
            overflowed.extend(
                rest.into_iter()
                    .map(|(path, kind, _, stats)| (c, path.clone(), kind, stats)),
            );
        }
    }
    overflowed.sort_by_cached_key(|(c, path, ..)| key(columns[*c].field_id, path));

    let mut stored: Vec<ColumnStored> = listings
        .iter()
        .map(|listing| ColumnStored {
            targets: HashMap::new(),
            own: Vec::new(),
            listed: listing
                .paths
                .iter()
                .enumerate()
                .map(|(at, (path, _))| (path.clone(), at))
                .collect(),
            counts: vec![PathStats::default(); listing.paths.len()],
        })
        .collect();
    for (leaf, (c, path, _)) in leaves.iter().enumerate() {
        stored[*c].targets.insert(path.clone(), Target::Leaf(leaf));
        stored[*c].own.push(leaf);
    }
    for (o, (c, path, ..)) in overflowed.iter().enumerate() {
        stored[*c].targets.insert(path.clone(), Target::Overflow(o));
    }

    // Pass 2: every listed path counted again over every row, since pass 1
    // may have let it go for a while; the typed paths' values, written a
    // slice at a time in the body's row groups, and the overflowed paths'
    // values, spilled, with the statistics of both taken from the values
    // stored.
    let mut leaf_stats: Vec<PathStats> = leaves.iter().map(|_| PathStats::default()).collect();
    let mut typed_writer = if leaves.is_empty() {
        None
    } else {
        Some(TypedWriter::new(
            leaves.iter().map(|(.., kind)| *kind).collect(),
            row_groups,
            compression,
            scratch,
        )?)
    };
    let mut spill = if overflowed.is_empty() {
        None
    } else {
        let paths: Vec<(Kind, &PathStats)> = overflowed
            .iter()
            .map(|(_, _, kind, stats)| (*kind, *stats))
            .collect();
        Some(OverflowSpill::new(&paths, scratch)?)
    };
    {
        let mut row_of_column: Vec<Row> = columns.iter().map(|_| Row::default()).collect();
        let mut rows_read = 0usize;
        for_each_row(batches()?, columns, |texts| {
            if rows_read == total_rows {
                return Err(RegionError::Io(io::Error::other(
                    "typed paths: more rows than the body's row groups hold",
                )));
            }
            // Below `u32::MAX` wherever there is a spill.
            let at = rows_read as u32;
            for ((column, text), row) in stored.iter_mut().zip(texts).zip(&mut row_of_column) {
                let ColumnStored {
                    targets,
                    own,
                    listed,
                    counts,
                } = column;
                if listed.is_empty() {
                    continue;
                }
                row.read(*text);
                let mut put = |target: Target, values: &Values<&str>| -> io::Result<()> {
                    match target {
                        Target::Leaf(leaf) => {
                            leaf_stats[leaf].add(values);
                            if let Some(writer) = typed_writer.as_mut() {
                                writer.put(leaf, values);
                            }
                            Ok(())
                        }
                        Target::Overflow(o) => match spill.as_mut() {
                            Some(spill) => spill.push(o, at, values),
                            None => Ok(()),
                        },
                    }
                };
                if let Some(text) = text {
                    field_words(text, row, |path, words| {
                        if let Some(&at) = listed.get(path) {
                            counts[at].text.rows += 1;
                            counts[at].text.words += words;
                        }
                    });
                }
                if !row.irregular {
                    for node in &row.nodes {
                        let path = row.path(node);
                        let Some(&at) = listed.get(path) else {
                            continue;
                        };
                        let values = row.values(node);
                        let count = &mut counts[at];
                        count.rows_present += 1;
                        count.add(&values);
                        count.types.add(Some(node.value_type));
                        if let Some(&target) = targets.get(path) {
                            put(target, &values)?;
                        }
                    }
                    continue;
                }
                let text = text.unwrap_or_default();
                // Where the text stops parsing, the walk reported only what
                // came before. The lookup has stopped at the same place in
                // every text tried, but every typed path is looked up all
                // the same, so a value it reads past the break is never
                // missed: broken rows are rare, and this keeps the column
                // the function's without relying on the two parses agreeing.
                // The overflowed paths, which can be many, are looked up
                // where the walk reported them (see the module docs).
                if row.broken {
                    for &leaf in own.iter() {
                        let found = find_values(text, &leaves[leaf].1);
                        put(Target::Leaf(leaf), &borrowed(&found))?;
                    }
                }
                for path in row.distinct_paths() {
                    let Some(&at) = listed.get(path) else {
                        continue;
                    };
                    let found = find_values(text, path);
                    let count = &mut counts[at];
                    count.rows_present += 1;
                    count.add(&found);
                    count.types.add(find_type(text, path));
                    match targets.get(path) {
                        Some(Target::Leaf(_)) if row.broken => {}
                        Some(&target) => put(target, &borrowed(&found))?,
                        None => {}
                    }
                }
            }
            rows_read += 1;
            if let Some(writer) = typed_writer.as_mut() {
                writer.row_done()?;
            }
            Ok(())
        })?;
        if rows_read != total_rows {
            return Err(RegionError::Io(io::Error::other(format!(
                "typed paths: {rows_read} rows read, the body's row groups hold {total_rows}"
            ))));
        }
    }
    let typed_file = match typed_writer {
        None => None,
        Some(writer) => {
            let routes: Vec<Route> = leaves
                .iter()
                .enumerate()
                .map(|(leaf, (c, path, kind))| {
                    let field_id = columns[*c].field_id;
                    let entry = leaf_stats[leaf].entry(
                        field_id,
                        path.to_string(),
                        Store::Typed(*kind, leaf as u32),
                    );
                    Route {
                        field_id,
                        path: path.to_string(),
                        answers: [
                            entry.int.answer,
                            entry.float.answer,
                            entry.bool.answer,
                            entry.str.answer,
                        ],
                    }
                })
                .collect();
            Some(writer.finish(&routes)?)
        }
    };
    let overflow = spill
        .map(|spill| spill.finish(compression, scratch))
        .transpose()?;

    // The dictionary: every listed path of every column, the stored ones
    // with the statistics of their stored values.
    let mut entries: Vec<PathEntry> = Vec::new();
    let mut totals: Vec<ColumnTotals> = Vec::new();
    for (c, (column, listing)) in columns.iter().zip(&listings).enumerate() {
        let column_stored = &stored[c];
        let start = entries.len();
        for ((path, _), count) in listing.paths.iter().zip(&column_stored.counts) {
            // A stored path's function statistics are its stored values';
            // the rest, every listed path's, are counted over every row.
            let with_counts = |mut exact: PathStats| {
                exact.rows_present = count.rows_present;
                exact.text = count.text;
                exact.types = count.types;
                exact
            };
            let entry = match column_stored.targets.get(path) {
                Some(&Target::Leaf(leaf)) => {
                    let exact = with_counts(leaf_stats[leaf].clone());
                    exact.entry(
                        column.field_id,
                        path.to_string(),
                        Store::Typed(leaves[leaf].2, leaf as u32),
                    )
                }
                Some(&Target::Overflow(o)) => {
                    let overflow = overflow.as_ref().expect("an overflowed path's column");
                    let exact = with_counts(overflow.stats[o].clone());
                    exact.entry(
                        column.field_id,
                        path.to_string(),
                        Store::Overflow(overflowed[o].2, overflow.slices[o].clone()),
                    )
                }
                None => count.entry(column.field_id, path.to_string(), Store::None),
            };
            entries.push(entry);
        }
        totals.push(ColumnTotals {
            field_id: column.field_id,
            paths: (entries.len() - start) as u64,
            typed: column_stored.own.len() as u32,
            rows: total_rows as u64,
            irregular_rows: listing.irregular_rows,
            listing_partial: listing.partial,
        });
    }
    entries.sort_by_cached_key(|a| key(a.field_id, &a.path));
    totals.sort_by_key(|t| t.field_id);

    let typed_length = typed_file.as_ref().map_or(0, |(_, length)| *length);
    let overflow_length = overflow.as_ref().map_or(0, |o| o.length);
    let (directory, blocks) = encode(&totals, &entries, typed_length, overflow_length);
    let directory_length = directory.len() as u64;
    let head = Cursor::new([directory, blocks].concat());
    let length = head.get_ref().len() as u64 + typed_length + overflow_length;
    let mut region: Box<dyn Read + Send> = Box::new(head);
    if let Some((file, _)) = typed_file {
        region = Box::new(region.chain(file));
    }
    if let Some(overflow) = overflow {
        region = Box::new(region.chain(overflow.file));
    }
    Ok(PathsRegion {
        region,
        length,
        directory_length,
    })
}

// ---------------------------------------------------------------------------
// Encoding
// ---------------------------------------------------------------------------

/// The key an entry sorts and is found by.
fn key(field_id: u32, path: &str) -> Vec<u8> {
    let mut key = Vec::with_capacity(4 + path.len());
    key.extend_from_slice(&field_id.to_be_bytes());
    key.extend_from_slice(path.as_bytes());
    key
}

fn zigzag(v: i64) -> u64 {
    ((v << 1) ^ (v >> 63)) as u64
}

fn unzigzag(v: u64) -> i64 {
    ((v >> 1) as i64) ^ -((v & 1) as i64)
}

fn push_entry(out: &mut Vec<u8>, previous: &[u8], entry: &PathEntry) {
    let key = key(entry.field_id, &entry.path);
    let shared = previous
        .iter()
        .zip(&key)
        .take_while(|(a, b)| a == b)
        .count();
    push_u64_varint(out, shared as u64);
    push_u64_varint(out, (key.len() - shared) as u64);
    out.extend_from_slice(&key[shared..]);
    push_u64_varint(out, entry.rows_present);
    match (&entry.typed, &entry.overflow) {
        (Some((kind, leaf)), _) => {
            out.push(*kind as u8);
            push_u64_varint(out, u64::from(*leaf));
        }
        (None, Some((kind, slice))) => {
            out.push(OVERFLOWED | *kind as u8);
            push_u64_varint(out, slice.start);
            push_u64_varint(out, slice.end - slice.start);
        }
        (None, None) => out.push(0),
    }
    let head = |out: &mut Vec<u8>, answer: Answer, nonnull: u64| {
        out.push(answer as u8);
        push_u64_varint(out, nonnull);
    };
    head(out, entry.int.answer, entry.int.nonnull);
    if let Some(b) = &entry.int.bounds {
        push_u64_varint(out, zigzag(b.min));
        push_u64_varint(out, zigzag(b.max));
        out.push(u8::from(b.sum.is_some()));
        if let Some(sum) = b.sum {
            push_u64_varint(out, zigzag(sum));
        }
    }
    head(out, entry.float.answer, entry.float.nonnull);
    if let Some(b) = &entry.float.bounds {
        out.extend_from_slice(&b.min.to_le_bytes());
        out.extend_from_slice(&b.max.to_le_bytes());
        out.extend_from_slice(&b.sum.to_le_bytes());
    }
    head(out, entry.bool.answer, entry.bool.nonnull);
    if let Some(b) = &entry.bool.bounds {
        out.push(u8::from(b.min));
        out.push(u8::from(b.max));
    }
    head(out, entry.str.answer, entry.str.nonnull);
    if let Some(b) = &entry.str.bounds {
        out.push(u8::from(b.min_exact) | (u8::from(b.max_exact) << 1));
        push_u64_varint(out, b.min.len() as u64);
        out.extend_from_slice(b.min.as_bytes());
        push_u64_varint(out, b.max.len() as u64);
        out.extend_from_slice(b.max.as_bytes());
    }
    push_u64_varint(out, entry.text.rows);
    push_u64_varint(out, entry.text.words);
    for count in [
        entry.types.integers,
        entry.types.floats,
        entry.types.bools,
        entry.types.strings,
        entry.types.arrays,
    ] {
        push_u64_varint(out, count);
    }
}

/// The directory and the blocks for `entries`, sorted by key, with the
/// typed file and the overflow column of these lengths after the blocks.
fn encode(
    totals: &[ColumnTotals],
    entries: &[PathEntry],
    typed_length: u64,
    overflow_length: u64,
) -> (Vec<u8>, Vec<u8>) {
    let mut blocks = Vec::new();
    // (offset in `blocks`, length, entries, first key)
    let mut block_list: Vec<(u64, u32, u32, Vec<u8>)> = Vec::new();
    for chunk in entries.chunks(BLOCK_ENTRIES) {
        let start = blocks.len();
        let mut previous = Vec::new();
        for entry in chunk {
            push_entry(&mut blocks, &previous, entry);
            previous = key(entry.field_id, &entry.path);
        }
        let first = key(chunk[0].field_id, &chunk[0].path);
        block_list.push((
            start as u64,
            (blocks.len() - start) as u32,
            chunk.len() as u32,
            first,
        ));
    }
    let keys_length: usize = block_list.iter().map(|b| b.3.len()).sum();
    let directory_length = HEADER_BYTES
        + totals.len() * COLUMN_BYTES
        + block_list.len() * BLOCK_BYTES
        + keys_length
        + CRC_BYTES;
    let blocks_at = directory_length as u64;
    let blocks_end = blocks_at + blocks.len() as u64;
    let typed_offset = if typed_length > 0 { blocks_end } else { 0 };
    let overflow_offset = if overflow_length > 0 {
        blocks_end + typed_length
    } else {
        0
    };

    let mut dir = Vec::with_capacity(directory_length);
    dir.extend_from_slice(MAGIC);
    dir.extend_from_slice(&VERSION.to_le_bytes());
    dir.extend_from_slice(&REVISION.to_le_bytes());
    dir.extend_from_slice(&(totals.len() as u32).to_le_bytes());
    dir.extend_from_slice(&(block_list.len() as u32).to_le_bytes());
    dir.extend_from_slice(&typed_offset.to_le_bytes());
    dir.extend_from_slice(&typed_length.to_le_bytes());
    dir.extend_from_slice(&(keys_length as u32).to_le_bytes());
    dir.extend_from_slice(&0u32.to_le_bytes());
    dir.extend_from_slice(&overflow_offset.to_le_bytes());
    dir.extend_from_slice(&overflow_length.to_le_bytes());
    for t in totals {
        dir.extend_from_slice(&t.field_id.to_le_bytes());
        dir.extend_from_slice(&t.typed.to_le_bytes());
        dir.extend_from_slice(&t.paths.to_le_bytes());
        dir.extend_from_slice(&t.rows.to_le_bytes());
        dir.extend_from_slice(&t.irregular_rows.to_le_bytes());
        let flags = if t.listing_partial {
            LISTING_PARTIAL
        } else {
            0
        };
        dir.extend_from_slice(&flags.to_le_bytes());
        dir.extend_from_slice(&0u32.to_le_bytes());
    }
    let mut key_at = 0u32;
    for (offset, length, n, first) in &block_list {
        let bytes = &blocks[*offset as usize..*offset as usize + *length as usize];
        dir.extend_from_slice(&(blocks_at + offset).to_le_bytes());
        dir.extend_from_slice(&length.to_le_bytes());
        dir.extend_from_slice(&n.to_le_bytes());
        dir.extend_from_slice(&key_at.to_le_bytes());
        dir.extend_from_slice(&crc32c(bytes).to_le_bytes());
        key_at += first.len() as u32;
    }
    for (.., first) in &block_list {
        dir.extend_from_slice(first);
    }
    let crc = crc32c(&dir);
    dir.extend_from_slice(&crc.to_le_bytes());
    debug_assert_eq!(dir.len(), directory_length);
    (dir, blocks)
}

// ---------------------------------------------------------------------------
// Decoding
// ---------------------------------------------------------------------------

/// The region is damaged or of a layout this engine does not read.
#[derive(Debug, Clone, thiserror::Error, PartialEq, Eq)]
#[error("typed JSON paths region: {0}")]
pub(crate) struct Malformed(&'static str);

impl Malformed {
    /// The bytes do not start with the region's magic.
    pub(crate) const NO_MAGIC: Self = Self("no region magic");
}

/// One block's place in the region.
#[derive(Debug, Clone)]
struct BlockRef {
    offset: u64,
    length: u32,
    entries: u32,
    crc: u32,
    first_key: Vec<u8>,
}

/// A region's directory, decoded: enough to find any path's block.
#[derive(Debug, Clone)]
pub(crate) struct PathsDirectory {
    /// The region version: what its column entries and path entries hold.
    pub(crate) version: u32,
    pub(crate) revision: u32,
    pub(crate) columns: Vec<ColumnTotals>,
    /// The typed Parquet file's place in the region; `None` when no path is
    /// typed.
    pub(crate) typed: Option<Range<u64>>,
    /// The overflow column's place in the region; `None` when no path is
    /// overflowed.
    pub(crate) overflow: Option<Range<u64>>,
    blocks: Vec<BlockRef>,
}

impl PathsDirectory {
    /// The region version a directory's head records; `None` for bytes too
    /// short to hold one or without the region's magic.
    pub(crate) fn version_of(bytes: &[u8]) -> Option<u32> {
        if bytes.get(..MAGIC.len()) != Some(MAGIC.as_slice()) {
            return None;
        }
        u32_le_at(bytes, MAGIC.len())
    }

    /// Heap bytes this directory holds.
    pub(crate) fn memory_size(&self) -> usize {
        size_of::<Self>()
            + self.columns.capacity() * size_of::<ColumnTotals>()
            + self.blocks.capacity() * size_of::<BlockRef>()
            + self
                .blocks
                .iter()
                .map(|b| b.first_key.capacity())
                .sum::<usize>()
    }

    /// Decode the directory at the head of a region.
    pub(crate) fn parse(bytes: &[u8]) -> Result<Self, Malformed> {
        let short = Malformed("directory is cut short");
        if bytes.len() < HEADER_BYTES_V1 + CRC_BYTES || &bytes[..8] != MAGIC {
            return Err(Malformed::NO_MAGIC);
        }
        // Every read below is inside the length checked against `bytes`
        // before it is made.
        let u32_at = |at: usize| u32_le_at(bytes, at).expect("inside the checked length");
        let u64_at = |at: usize| u64_le_at(bytes, at).expect("inside the checked length");
        let version = u32_at(8);
        let (header_bytes, column_bytes) = match version {
            VERSION => (HEADER_BYTES, COLUMN_BYTES),
            VERSION_1 | VERSION_2 => (HEADER_BYTES_V1, COLUMN_BYTES_V1),
            _ => return Err(Malformed("unknown region version")),
        };
        if bytes.len() < header_bytes + CRC_BYTES {
            return Err(short);
        }
        let revision = u32_at(12);
        let n_columns = u32_at(16) as usize;
        let n_blocks = u32_at(20) as usize;
        let typed_offset = u64_at(24);
        let typed_length = u64_at(32);
        let keys_length = u32_at(40) as usize;
        let (overflow_offset, overflow_length) = if version == VERSION {
            (u64_at(48), u64_at(56))
        } else {
            (0, 0)
        };
        let length = header_bytes
            .checked_add(n_columns.checked_mul(column_bytes).ok_or(short.clone())?)
            .and_then(|n| n.checked_add(n_blocks.checked_mul(BLOCK_BYTES)?))
            .and_then(|n| n.checked_add(keys_length))
            .and_then(|n| n.checked_add(CRC_BYTES))
            .ok_or(short.clone())?;
        if bytes.len() < length {
            return Err(short);
        }
        if crc32c(&bytes[..length - CRC_BYTES]) != u32_at(length - CRC_BYTES) {
            return Err(Malformed("directory checksum mismatch"));
        }
        let columns = (0..n_columns)
            .map(|i| {
                let at = header_bytes + i * column_bytes;
                let flags = if version == VERSION {
                    u32_at(at + 32)
                } else {
                    0
                };
                ColumnTotals {
                    field_id: u32_at(at),
                    typed: u32_at(at + 4),
                    paths: u64_at(at + 8),
                    rows: u64_at(at + 16),
                    irregular_rows: u64_at(at + 24),
                    listing_partial: flags & LISTING_PARTIAL != 0,
                }
            })
            .collect();
        let blocks_at = header_bytes + n_columns * column_bytes;
        let keys_at = blocks_at + n_blocks * BLOCK_BYTES;
        let key_starts: Vec<usize> = (0..n_blocks)
            .map(|i| u32_at(blocks_at + i * BLOCK_BYTES + 16) as usize)
            .chain([keys_length])
            .collect();
        let blocks = (0..n_blocks)
            .map(|i| {
                let at = blocks_at + i * BLOCK_BYTES;
                let (from, to) = (key_starts[i], key_starts[i + 1]);
                if from > to || to > keys_length {
                    return Err(Malformed("block keys out of order"));
                }
                Ok(BlockRef {
                    offset: u64_at(at),
                    length: u32_at(at + 8),
                    entries: u32_at(at + 12),
                    crc: u32_at(at + 20),
                    first_key: bytes[keys_at + from..keys_at + to].to_vec(),
                })
            })
            .collect::<Result<_, _>>()?;
        let range = |offset: u64, length: u64| {
            (length > 0)
                .then(|| {
                    offset
                        .checked_add(length)
                        .map(|end| offset..end)
                        .ok_or(Malformed("a file past the region"))
                })
                .transpose()
        };
        Ok(Self {
            version,
            revision,
            columns,
            typed: range(typed_offset, typed_length)?,
            overflow: range(overflow_offset, overflow_length)?,
            blocks,
        })
    }

    /// The totals of the column with `field_id`.
    pub(crate) fn column(&self, field_id: u32) -> Option<&ColumnTotals> {
        self.columns.iter().find(|c| c.field_id == field_id)
    }

    /// The range of the region a path of `field_id` would be in, if any:
    /// its block's bytes, which [`PathsDirectory::find_in_block`] reads.
    pub(crate) fn block_of(&self, field_id: u32, path: &str) -> Option<Range<u64>> {
        let key = key(field_id, path);
        let i = self
            .blocks
            .partition_point(|b| b.first_key.as_slice() <= key.as_slice())
            .checked_sub(1)?;
        let b = &self.blocks[i];
        Some(b.offset..b.offset + u64::from(b.length))
    }

    /// The entry for `path` of `field_id` in `block`, the bytes
    /// [`PathsDirectory::block_of`] located.
    pub(crate) fn find_in_block(
        &self,
        block: &[u8],
        field_id: u32,
        path: &str,
    ) -> Result<Option<PathEntry>, Malformed> {
        let key = key(field_id, path);
        let Some(b) = self.block_by_bytes(block, &key)? else {
            return Ok(None);
        };
        Ok(decode_block(block, b.entries, self.version)?
            .into_iter()
            .find(|e| e.field_id == field_id && e.path == path))
    }

    /// The block `key` would be in, checked against `block`'s bytes; `None`
    /// when `key` sorts before every block.
    fn block_by_bytes(&self, block: &[u8], key: &[u8]) -> Result<Option<&BlockRef>, Malformed> {
        let Some(i) = self
            .blocks
            .partition_point(|b| b.first_key.as_slice() <= key)
            .checked_sub(1)
        else {
            return Ok(None);
        };
        let b = &self.blocks[i];
        if b.length as usize != block.len() || crc32c(block) != b.crc {
            return Err(Malformed("block checksum mismatch"));
        }
        Ok(Some(b))
    }

    /// Every entry of the region `bytes`, in key order.
    #[cfg(any(test, feature = "test-helpers"))]
    pub(crate) fn entries(&self, region: &[u8]) -> Result<Vec<PathEntry>, Malformed> {
        let mut out = Vec::new();
        for b in &self.blocks {
            let range = b.offset as usize..(b.offset + u64::from(b.length)) as usize;
            let bytes = region
                .get(range)
                .ok_or(Malformed("block out of the region"))?;
            if crc32c(bytes) != b.crc {
                return Err(Malformed("block checksum mismatch"));
            }
            out.extend(decode_block(bytes, b.entries, self.version)?);
        }
        Ok(out)
    }
}

/// Decode the `n` entries of one block.
fn decode_block(bytes: &[u8], n: u32, version: u32) -> Result<Vec<PathEntry>, Malformed> {
    let bad = Malformed("block entry cut short");
    let mut at = 0usize;
    let varint = |at: &mut usize| read_u64_varint(bytes, at).ok_or(bad.clone());
    let byte = |at: &mut usize| -> Result<u8, Malformed> {
        let b = *bytes.get(*at).ok_or(bad.clone())?;
        *at += 1;
        Ok(b)
    };
    let take = |at: &mut usize, n: usize| -> Result<&[u8], Malformed> {
        let end = at
            .checked_add(n)
            .filter(|&e| e <= bytes.len())
            .ok_or(bad.clone())?;
        let out = &bytes[*at..end];
        *at = end;
        Ok(out)
    };
    let f64_at = |at: &mut usize| -> Result<f64, Malformed> {
        Ok(f64::from_le_bytes(
            take(at, 8)?.try_into().expect("eight bytes"),
        ))
    };
    let string = |at: &mut usize| -> Result<String, Malformed> {
        let len = varint(at)? as usize;
        String::from_utf8(take(at, len)?.to_vec()).map_err(|_| Malformed("bound is not UTF-8"))
    };
    let answer = |at: &mut usize| Answer::from_tag(byte(at)?).ok_or(Malformed("unknown answer"));
    let mut previous: Vec<u8> = Vec::new();
    let mut out = Vec::with_capacity(n as usize);
    for _ in 0..n {
        let shared = varint(&mut at)? as usize;
        let suffix = varint(&mut at)? as usize;
        if shared > previous.len() {
            return Err(Malformed("shared prefix past the previous key"));
        }
        let mut key = previous[..shared].to_vec();
        key.extend_from_slice(take(&mut at, suffix)?);
        if key.len() < 4 {
            return Err(Malformed("key shorter than a field id"));
        }
        let field_id = u32::from_be_bytes(key[..4].try_into().expect("four bytes"));
        let path =
            String::from_utf8(key[4..].to_vec()).map_err(|_| Malformed("path is not UTF-8"))?;
        let rows_present = varint(&mut at)?;
        let (typed, overflow) = match byte(&mut at)? {
            0 => (None, None),
            tag if tag & OVERFLOWED != 0 && version == VERSION => {
                let kind = Kind::from_tag(tag & !OVERFLOWED).ok_or(Malformed("unknown type"))?;
                let first = varint(&mut at)?;
                let n = varint(&mut at)?;
                let end = first
                    .checked_add(n)
                    .ok_or(Malformed("overflow slice past u64"))?;
                (None, Some((kind, first..end)))
            }
            tag => {
                let kind = Kind::from_tag(tag).ok_or(Malformed("unknown type"))?;
                let leaf =
                    u32::try_from(varint(&mut at)?).map_err(|_| Malformed("leaf past u32"))?;
                (Some((kind, leaf)), None)
            }
        };
        let int_answer = answer(&mut at)?;
        let int_nonnull = varint(&mut at)?;
        let int_bounds = if int_nonnull > 0 {
            let min = unzigzag(varint(&mut at)?);
            let max = unzigzag(varint(&mut at)?);
            let sum = match byte(&mut at)? {
                0 => None,
                _ => Some(unzigzag(varint(&mut at)?)),
            };
            Some(IntBounds { min, max, sum })
        } else {
            None
        };
        let float_answer = answer(&mut at)?;
        let float_nonnull = varint(&mut at)?;
        let float_bounds = if float_nonnull > 0 {
            Some(FloatBounds {
                min: f64_at(&mut at)?,
                max: f64_at(&mut at)?,
                sum: f64_at(&mut at)?,
            })
        } else {
            None
        };
        let bool_answer = answer(&mut at)?;
        let bool_nonnull = varint(&mut at)?;
        let bool_bounds = if bool_nonnull > 0 {
            Some(BoolBounds {
                min: byte(&mut at)? != 0,
                max: byte(&mut at)? != 0,
            })
        } else {
            None
        };
        let str_answer = answer(&mut at)?;
        let str_nonnull = varint(&mut at)?;
        let str_bounds = if str_nonnull > 0 {
            let exact = byte(&mut at)?;
            Some(StrBounds {
                min: string(&mut at)?,
                min_exact: exact & 1 != 0,
                max: string(&mut at)?,
                max_exact: exact & 2 != 0,
            })
        } else {
            None
        };
        // Version 1 counts neither a path's words nor its value types.
        let (text, types) = if version == VERSION_1 {
            (TextCounts::default(), ValueTypes::default())
        } else {
            let text = TextCounts {
                rows: varint(&mut at)?,
                words: varint(&mut at)?,
            };
            let types = ValueTypes {
                integers: varint(&mut at)?,
                floats: varint(&mut at)?,
                bools: varint(&mut at)?,
                strings: varint(&mut at)?,
                arrays: varint(&mut at)?,
            };
            (text, types)
        };
        out.push(PathEntry {
            field_id,
            path,
            rows_present,
            text,
            types,
            typed,
            overflow,
            int: Stats {
                answer: int_answer,
                nonnull: int_nonnull,
                bounds: int_bounds,
            },
            float: Stats {
                answer: float_answer,
                nonnull: float_nonnull,
                bounds: float_bounds,
            },
            bool: Stats {
                answer: bool_answer,
                nonnull: bool_nonnull,
                bounds: bool_bounds,
            },
            str: Stats {
                answer: str_answer,
                nonnull: str_nonnull,
                bounds: str_bounds,
            },
        });
        previous = key;
    }
    if at != bytes.len() {
        return Err(Malformed("bytes after the block's last entry"));
    }
    Ok(out)
}

#[cfg(test)]
#[path = "json_paths_tests.rs"]
mod tests;
