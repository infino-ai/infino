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
//! listed with their statistics, read by parsing. A string path whose
//! values average more than [`TEXT_BYTES`] is text, not a value, and is not
//! typed.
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
//! statistics are exact on every row. A path the walk never reported in an
//! irregular row may still hold a value there, so a reader may take a
//! path's **absence** from the dictionary, and an overflowed path's
//! statistics, as exact only when the column has no irregular rows.
//!
//! ## The region
//!
//! ```text
//!   directory
//!     header   8 B magic | u32 version | u32 revision | u32 n_columns |
//!              u32 n_blocks | u64 typed_offset | u64 typed_length |
//!              u32 keys_length | u32 reserved
//!     column   n_columns × 32 B: u32 field_id | u32 n_typed | u64 n_paths |
//!              u64 rows | u64 irregular_rows
//!     block    n_blocks × 24 B: u64 offset (from the region's start) |
//!              u32 length | u32 n_entries | u32 first_key_at | u32 crc32c
//!     keys     each block's first key, laid end to end (keys_length bytes)
//!     crc      u32 crc32c of everything above
//!   blocks     entries, sorted by key, front-coded within a block
//!   typed      a Parquet file: the typed columns, `inf.p.<leaf>`, in row
//!              groups of exactly the body's rows (typed_length 0: none)
//! ```
//!
//! A key is the column's field id (`u32`, big-endian, so keys sort by
//! column) followed by the encoded path. A block's first key is in the
//! directory, so a reader finds a path's block by a binary search there and
//! decodes that block alone. Every fixed-width field is little-endian.
//!
//! An entry is: `varint shared | varint suffix_length | suffix |
//! varint rows_present | u8 type (0: not typed, else a [`Kind`]) |
//! [varint leaf] |` then the four functions' statistics, int, float, bool,
//! str, each `u8 answer | varint nonnull |` and, when `nonnull > 0`, the
//! bounds below; then `varint text_rows | varint text_words`, the path's
//! words as a field ([`TextCounts`]); and last `varint integers | varint
//! floats | varint bools | varint strings | varint arrays`, the rows holding
//! the path by the type of their value there ([`ValueTypes`]):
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
    io::{self, Cursor, Read, Seek, SeekFrom},
    ops::Range,
    path::Path,
    sync::Arc,
};

use arrow_array::{
    Array, ArrayRef, BooleanArray, Float64Array, Int64Array, RecordBatch, StringArray,
    cast::AsArray, new_null_array,
};
use arrow_schema::{ArrowError, DataType, Field, Schema, SchemaRef};
use parquet::{
    arrow::ArrowWriter,
    basic::Compression,
    errors::ParquetError,
    file::{metadata::KeyValue, properties::WriterProperties},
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

/// The region version this engine writes and reads.
pub(crate) const VERSION: u32 = 2;

/// The semantics of the stored values: what each function returns for each
/// value ([`json_values`](crate::superfile::json_values)). Bumped whenever a function changes what it
/// reads, so files written before read as having no typed paths.
pub(crate) const REVISION: u32 = 1;

/// Typed paths per column per superfile, unless the table sets its own.
pub(crate) const DEFAULT_CAP: usize = 1024;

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

const HEADER_BYTES: usize = 48;
const COLUMN_BYTES: usize = 32;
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

    fn from_tag(tag: u8) -> Option<Self> {
        Some(match tag {
            1 => Kind::Int,
            2 => Kind::Float,
            3 => Kind::Bool,
            4 => Kind::Str,
            _ => return None,
        })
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

    /// The dictionary entry these statistics make, for a path typed as
    /// `typed` or not typed.
    fn entry(&self, field_id: u32, path: String, typed: Option<(Kind, u32)>) -> PathEntry {
        let answer = |kind: Kind| match typed {
            Some((t, _)) if t == kind => Answer::Column,
            Some((Kind::Int, _)) if kind == Kind::Float && self.float_not_int == 0 => Answer::Cast,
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

// ---------------------------------------------------------------------------
// One row's walk
// ---------------------------------------------------------------------------

/// Whether an encoded path steps through keys alone: no unescaped `[`.
fn is_key_path(path: &str) -> bool {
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
    /// The words of the node's field text ([`field_texts`]).
    words: u64,
}

/// An array at a key path, while the walk reads its elements: the node it
/// is, and whether an element so far is an object or an array, which makes
/// the field's text the array as written.
struct OpenArray {
    node: usize,
    nested: bool,
}

/// One document's key-path nodes, as the walk reports them.
#[derive(Default)]
struct Row {
    paths: String,
    strings: String,
    nodes: Vec<Node>,
    irregular: bool,
    broken: bool,
    /// The array at a key path whose elements the walk is reading.
    array: Option<OpenArray>,
    /// Whether the text holds the document alone, nothing after it: only
    /// then does it have field texts.
    alone: bool,
}

impl Row {
    fn read(&mut self, text: Option<&str>) {
        self.paths.clear();
        self.strings.clear();
        self.nodes.clear();
        self.irregular = false;
        self.broken = false;
        self.array = None;
        self.alone = false;
        if let Some(text) = text {
            flatten(text, self);
        }
    }

    /// Count the element `node` at `path` into the words of the open array
    /// it is an element of, if any.
    fn element(&mut self, path: &str, node: JsonNode<'_>) {
        let Some(open) = self.array.as_mut() else {
            return;
        };
        let array = &self.nodes[open.node];
        let of_open = path.strip_prefix(&self.paths[array.path.clone()]) == Some("[]");
        if !of_open || open.nested {
            return;
        }
        match node {
            JsonNode::Object | JsonNode::Array => open.nested = true,
            _ => self.nodes[open.node].words += node_words(node),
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

/// The words of a node's text, for a node that is a field or an element
/// of one: a string unescaped, a number as written, a bool by name.
fn node_words(node: JsonNode<'_>) -> u64 {
    match node {
        JsonNode::String { value, .. } => word_count(value),
        JsonNode::Number(written) => std::str::from_utf8(written).map_or(0, word_count),
        JsonNode::Bool(value) => word_count(if value { "true" } else { "false" }),
        JsonNode::Object | JsonNode::Array | JsonNode::Null => 0,
    }
}

impl FlattenVisitor for Row {
    fn node(&mut self, path: &str, node: JsonNode<'_>, _ordinal: usize) {
        if !is_key_path(path) {
            self.element(path, node);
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
            words: node_words(node),
        });
        if node == JsonNode::Array {
            self.array = Some(OpenArray {
                node: self.nodes.len() - 1,
                nested: false,
            });
        }
    }

    fn array_end(&mut self, path: &str, written: &[u8]) {
        if !is_key_path(path) {
            return;
        }
        // An array at a key path holds no other: the one ending is the
        // open one.
        if let Some(open) = self.array.take()
            && open.nested
        {
            self.nodes[open.node].words = std::str::from_utf8(written).map_or(0, word_count);
        }
    }

    fn root_end(&mut self, alone: bool) {
        self.alone = alone;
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

/// One column's pass-1 state: every key path's statistics.
#[derive(Default)]
struct ColumnPass {
    paths: HashMap<Box<str>, PathStats>,
    irregular_rows: u64,
}

impl ColumnPass {
    fn stats(&mut self, path: &str) -> &mut PathStats {
        if !self.paths.contains_key(path) {
            self.paths.insert(path.into(), PathStats::default());
        }
        self.paths.get_mut(path).expect("inserted above")
    }

    /// Add one row, its text `text` and its walk `row`.
    fn add(&mut self, text: Option<&str>, row: &Row) {
        if !row.irregular {
            for node in &row.nodes {
                let values = row.values(node);
                let stats = self.stats(row.path(node));
                stats.rows_present += 1;
                stats.add(&values);
                stats.types.add(Some(node.value_type));
                if row.alone && node.words > 0 {
                    stats.text.rows += 1;
                    stats.text.words += node.words;
                }
            }
        } else {
            self.irregular_rows += 1;
            let text = text.unwrap_or_default();
            for path in row.distinct_paths() {
                let values = find_values(text, path);
                let stats = self.stats(path);
                stats.rows_present += 1;
                stats.add(&values);
                stats.types.add(find_type(text, path));
            }
            self.add_words(text, row);
        }
    }

    /// Count the words of each field of an irregular row's `text`
    /// ([`field_texts`]) at a path the walk reported in `row`, so every path
    /// counted is one the dictionary lists. A regular row's words are its
    /// walk's nodes' own ([`Node::words`]).
    fn add_words(&mut self, text: &str, row: &Row) {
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
            if !reported.contains(path.as_str()) {
                continue;
            }
            let counts = &mut self.stats(&path).text;
            counts.rows += 1;
            counts.words += words;
        }
    }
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

/// One column's typed paths in pass 2.
struct ColumnTyped {
    /// The typed paths, by encoded path: the leaf each is stored at, its
    /// type, and its statistics recomputed from the stored values.
    leaves: HashMap<Box<str>, usize>,
    /// Indices of this column's leaves.
    own: Vec<usize>,
}

/// The region over `columns` of the superfile's rows.
///
/// `batches` gives the rows in file order, fresh on each call: the rows are
/// read twice, once for every path's statistics and once for the typed
/// paths' values. `row_groups` is the row count of each of the body's row
/// groups, which the typed file's row groups repeat. The typed file is
/// written to a temporary file under `scratch`.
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

    // Pass 1: every key path's statistics, per column.
    let mut passes: Vec<ColumnPass> = columns.iter().map(|_| ColumnPass::default()).collect();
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

    // The typed paths: per column, the `cap` paths whose type holds the
    // most rows, then numbered as leaves in (column, path) order.
    let mut leaves: Vec<(usize, Box<str>, Kind)> = Vec::new();
    for (c, (column, pass)) in columns.iter().zip(&passes).enumerate() {
        let mut ranked: Vec<(&Box<str>, Kind, u64)> = pass
            .paths
            .iter()
            .filter_map(|(path, stats)| {
                let kind = stats.kind()?;
                Some((path, kind, stats.nonnull(kind)))
            })
            .collect();
        ranked.sort_by(|a, b| b.2.cmp(&a.2).then_with(|| a.0.cmp(b.0)));
        ranked.truncate(column.cap);
        ranked.sort_by(|a, b| a.0.cmp(b.0));
        leaves.extend(
            ranked
                .into_iter()
                .map(|(path, kind, _)| (c, path.clone(), kind)),
        );
    }

    let mut typed: Vec<ColumnTyped> = columns
        .iter()
        .map(|_| ColumnTyped {
            leaves: HashMap::new(),
            own: Vec::new(),
        })
        .collect();
    for (leaf, (c, path, _)) in leaves.iter().enumerate() {
        typed[*c].leaves.insert(path.clone(), leaf);
        typed[*c].own.push(leaf);
    }

    // Pass 2: the typed paths' values, written a slice at a time in the
    // body's row groups, and their statistics recomputed from them.
    let mut leaf_stats: Vec<PathStats> = leaves.iter().map(|_| PathStats::default()).collect();
    let mut row_of_column: Vec<Row> = columns.iter().map(|_| Row::default()).collect();
    let typed_file = if leaves.is_empty() {
        None
    } else {
        let schema: SchemaRef = Arc::new(Schema::new(
            leaves
                .iter()
                .enumerate()
                .map(|(leaf, (_, _, kind))| {
                    Field::new(format!("{LEAF_PREFIX}{leaf}"), kind.data_type(), true)
                })
                .collect::<Vec<_>>(),
        ));
        let props = WriterProperties::builder()
            .set_compression(compression)
            .set_max_row_group_row_count(None)
            .build();
        let file = tempfile::tempfile_in(scratch)?;
        let mut writer = ArrowWriter::try_new(file, Arc::clone(&schema), Some(props))?;
        let mut slices: Vec<Slice> = leaves
            .iter()
            .map(|(_, _, kind)| Slice::new(*kind))
            .collect();
        let mut groups = row_groups.iter().copied().filter(|&n| n > 0);
        let mut group_left = groups.next().unwrap_or(0);
        let mut slice_rows = 0usize;
        let mut rows_written = 0usize;
        for_each_row(batches()?, columns, |texts| {
            for ((column, text), row) in typed.iter().zip(texts).zip(&mut row_of_column) {
                if column.own.is_empty() {
                    continue;
                }
                row.read(*text);
                let mut put = |leaf: usize, values: &Values<&str>| {
                    leaf_stats[leaf].add(values);
                    slices[leaf].push(slice_rows as u32, values);
                };
                if !row.irregular {
                    for node in &row.nodes {
                        if let Some(&leaf) = column.leaves.get(row.path(node)) {
                            put(leaf, &row.values(node));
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
                let paths: Vec<&str> = if row.broken {
                    column.own.iter().map(|&leaf| &*leaves[leaf].1).collect()
                } else {
                    row.distinct_paths()
                };
                for path in paths {
                    if let Some(&leaf) = column.leaves.get(path) {
                        let found = find_values(text, path);
                        put(
                            leaf,
                            &Values {
                                int: found.int,
                                float: found.float,
                                bool: found.bool,
                                str: found.str.as_deref(),
                            },
                        );
                    }
                }
            }
            if group_left == 0 {
                return Err(RegionError::Io(io::Error::other(
                    "typed paths: more rows than the body's row groups hold",
                )));
            }
            slice_rows += 1;
            group_left -= 1;
            rows_written += 1;
            if slice_rows == SLICE_ROWS || group_left == 0 {
                let arrays: Vec<ArrayRef> = slices
                    .iter_mut()
                    .zip(&leaves)
                    .map(|(slice, (_, _, kind))| slice.take(*kind, slice_rows))
                    .collect();
                writer.write(&RecordBatch::try_new(Arc::clone(&schema), arrays)?)?;
                slice_rows = 0;
            }
            if group_left == 0 {
                writer.flush()?;
                group_left = groups.next().unwrap_or(0);
            }
            Ok(())
        })?;
        if rows_written != total_rows {
            return Err(RegionError::Io(io::Error::other(format!(
                "typed paths: {rows_written} rows read, the body's row groups hold {total_rows}"
            ))));
        }
        let routes: Vec<Route> = leaves
            .iter()
            .enumerate()
            .map(|(leaf, (c, path, kind))| {
                let field_id = columns[*c].field_id;
                let entry =
                    leaf_stats[leaf].entry(field_id, path.to_string(), Some((*kind, leaf as u32)));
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
        writer.append_key_value_metadata(KeyValue::new(
            ROUTES_KEY.to_string(),
            encode_routes(&routes),
        ));
        let mut file = writer.into_inner()?;
        let length = file.seek(SeekFrom::End(0))?;
        file.seek(SeekFrom::Start(0))?;
        Some((file, length))
    };

    // The dictionary: every path of every column, typed ones with the
    // statistics of their stored values.
    let mut entries: Vec<PathEntry> = Vec::new();
    let mut totals: Vec<ColumnTotals> = Vec::new();
    for (c, (column, pass)) in columns.iter().zip(passes).enumerate() {
        let ColumnPass {
            paths,
            irregular_rows,
        } = pass;
        let column_typed = &typed[c];
        let start = entries.len();
        for (path, stats) in paths {
            let entry = match column_typed.leaves.get(&path) {
                Some(&leaf) => {
                    let mut exact = leaf_stats[leaf].clone();
                    exact.rows_present = stats.rows_present;
                    exact.text = stats.text;
                    exact.types = stats.types;
                    exact.entry(
                        column.field_id,
                        path.into(),
                        Some((leaves[leaf].2, leaf as u32)),
                    )
                }
                None => stats.entry(column.field_id, path.into(), None),
            };
            entries.push(entry);
        }
        totals.push(ColumnTotals {
            field_id: column.field_id,
            paths: (entries.len() - start) as u64,
            typed: column_typed.own.len() as u32,
            rows: total_rows as u64,
            irregular_rows,
        });
    }
    entries.sort_by_key(|a| key(a.field_id, &a.path));
    totals.sort_by_key(|t| t.field_id);

    let typed_length = typed_file.as_ref().map_or(0, |(_, length)| *length);
    let (directory, blocks) = encode(&totals, &entries, typed_length);
    let directory_length = directory.len() as u64;
    let head = Cursor::new([directory, blocks].concat());
    let length = head.get_ref().len() as u64 + typed_length;
    let region: Box<dyn Read + Send> = match typed_file {
        Some((file, _)) => Box::new(head.chain(file)),
        None => Box::new(head),
    };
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
    match entry.typed {
        Some((kind, leaf)) => {
            out.push(kind as u8);
            push_u64_varint(out, u64::from(leaf));
        }
        None => out.push(0),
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

/// The directory and the blocks for `entries`, sorted by key.
fn encode(totals: &[ColumnTotals], entries: &[PathEntry], typed_length: u64) -> (Vec<u8>, Vec<u8>) {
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
    let typed_offset = if typed_length > 0 {
        blocks_at + blocks.len() as u64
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
    for t in totals {
        dir.extend_from_slice(&t.field_id.to_le_bytes());
        dir.extend_from_slice(&t.typed.to_le_bytes());
        dir.extend_from_slice(&t.paths.to_le_bytes());
        dir.extend_from_slice(&t.rows.to_le_bytes());
        dir.extend_from_slice(&t.irregular_rows.to_le_bytes());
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
    pub(crate) revision: u32,
    pub(crate) columns: Vec<ColumnTotals>,
    /// The typed Parquet file's place in the region; `None` when no path is
    /// typed.
    pub(crate) typed: Option<Range<u64>>,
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

    /// Decode the directory at the head of a region.
    pub(crate) fn parse(bytes: &[u8]) -> Result<Self, Malformed> {
        let short = Malformed("directory is cut short");
        if bytes.len() < HEADER_BYTES + CRC_BYTES || &bytes[..8] != MAGIC {
            return Err(Malformed::NO_MAGIC);
        }
        // Every read below is inside the length checked against `bytes`
        // before it is made.
        let u32_at = |at: usize| u32_le_at(bytes, at).expect("inside the checked length");
        let u64_at = |at: usize| u64_le_at(bytes, at).expect("inside the checked length");
        if u32_at(8) != VERSION {
            return Err(Malformed("unknown region version"));
        }
        let revision = u32_at(12);
        let n_columns = u32_at(16) as usize;
        let n_blocks = u32_at(20) as usize;
        let typed_offset = u64_at(24);
        let typed_length = u64_at(32);
        let keys_length = u32_at(40) as usize;
        let length = HEADER_BYTES
            .checked_add(n_columns.checked_mul(COLUMN_BYTES).ok_or(short.clone())?)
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
                let at = HEADER_BYTES + i * COLUMN_BYTES;
                ColumnTotals {
                    field_id: u32_at(at),
                    typed: u32_at(at + 4),
                    paths: u64_at(at + 8),
                    rows: u64_at(at + 16),
                    irregular_rows: u64_at(at + 24),
                }
            })
            .collect();
        let blocks_at = HEADER_BYTES + n_columns * COLUMN_BYTES;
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
        Ok(Self {
            revision,
            columns,
            typed: (typed_length > 0).then(|| typed_offset..typed_offset + typed_length),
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
        Ok(decode_block(block, b.entries)?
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

    /// The blocks that can hold paths of `field_id`. They are next to each
    /// other, as keys sort by column. The first may hold only another
    /// column's paths.
    #[cfg(any(test, feature = "test-helpers"))]
    fn column_blocks(&self, field_id: u32) -> &[BlockRef] {
        let prefix = key(field_id, "");
        let start = self
            .blocks
            .partition_point(|b| b.first_key.as_slice() < prefix.as_slice());
        let own = self.blocks[start..].partition_point(|b| b.first_key.starts_with(&prefix));
        &self.blocks[start.saturating_sub(1)..start + own]
    }

    /// The range of the region the paths of `field_id` are in, if any: the
    /// bytes [`PathsDirectory::column_entries`] reads.
    #[cfg(any(test, feature = "test-helpers"))]
    pub(crate) fn column_range(&self, field_id: u32) -> Option<Range<u64>> {
        span(self.column_blocks(field_id))
    }

    /// Every entry of `field_id`, in key order, from `bytes`, the range
    /// [`PathsDirectory::column_range`] located.
    #[cfg(any(test, feature = "test-helpers"))]
    pub(crate) fn column_entries(
        &self,
        bytes: &[u8],
        field_id: u32,
    ) -> Result<Vec<PathEntry>, Malformed> {
        let blocks = self.column_blocks(field_id);
        let start = blocks.first().map_or(0, |b| b.offset);
        let mut entries = decode_blocks(blocks, bytes, start)?;
        entries.retain(|entry| entry.field_id == field_id);
        Ok(entries)
    }

    /// The range of the region every block is in, if any: the bytes
    /// [`PathsDirectory::every_entry`] reads. The blocks lie between the
    /// directory and the typed values, so the range holds neither.
    #[cfg(any(test, feature = "test-helpers"))]
    pub(crate) fn blocks_range(&self) -> Option<Range<u64>> {
        span(&self.blocks)
    }

    /// Every entry of every column, in key order, from `bytes`, the range
    /// [`PathsDirectory::blocks_range`] located.
    #[cfg(any(test, feature = "test-helpers"))]
    pub(crate) fn every_entry(&self, bytes: &[u8]) -> Result<Vec<PathEntry>, Malformed> {
        let start = self.blocks.first().map_or(0, |b| b.offset);
        decode_blocks(&self.blocks, bytes, start)
    }

    /// Every entry of the region `bytes`, in key order.
    #[cfg(test)]
    pub(crate) fn entries(&self, region: &[u8]) -> Result<Vec<PathEntry>, Malformed> {
        decode_blocks(&self.blocks, region, 0)
    }
}

/// The range of the region from the first of `blocks` to the end of the
/// last, if any. Blocks lie in key order, one after another.
#[cfg(any(test, feature = "test-helpers"))]
fn span(blocks: &[BlockRef]) -> Option<Range<u64>> {
    let (first, last) = (blocks.first()?, blocks.last()?);
    Some(first.offset..last.offset + u64::from(last.length))
}

/// Check and decode `blocks` from `bytes`, which start at `start` in the
/// region.
#[cfg(any(test, feature = "test-helpers"))]
fn decode_blocks(
    blocks: &[BlockRef],
    bytes: &[u8],
    start: u64,
) -> Result<Vec<PathEntry>, Malformed> {
    let mut out = Vec::new();
    for b in blocks {
        let block = b
            .offset
            .checked_sub(start)
            .and_then(|at| bytes.get(at as usize..)?.get(..b.length as usize))
            .ok_or(Malformed("block out of the region"))?;
        if crc32c(block) != b.crc {
            return Err(Malformed("block checksum mismatch"));
        }
        out.extend(decode_block(block, b.entries)?);
    }
    Ok(out)
}

/// Decode the `n` entries of one block.
fn decode_block(bytes: &[u8], n: u32) -> Result<Vec<PathEntry>, Malformed> {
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
        let typed = match byte(&mut at)? {
            0 => None,
            tag => {
                let kind = Kind::from_tag(tag).ok_or(Malformed("unknown type"))?;
                let leaf =
                    u32::try_from(varint(&mut at)?).map_err(|_| Malformed("leaf past u32"))?;
                Some((kind, leaf))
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
        out.push(PathEntry {
            field_id,
            path,
            rows_present,
            text,
            types,
            typed,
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
