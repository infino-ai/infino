// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! The typed JSON paths region against the JSON functions themselves.
//!
//! Random documents are written into a region, and every path it lists is
//! checked against the registered `json_get_int`, `json_get_float`,
//! `json_get_bool` and `json_get_str` evaluated over the same documents: a
//! typed column must equal its function row for row, every answer the
//! dictionary gives must hold, and every statistic must be the function's.
//! The expected values never come from the code under test.

use std::{
    collections::{BTreeMap, BTreeSet, HashSet},
    io::Read,
    ops::Range,
    sync::Arc,
};

use arrow::compute::concat;
use arrow_array::{
    Array, ArrayRef, Decimal128Array, LargeStringArray, RecordBatch, StringArray,
    cast::AsArray,
    types::{Float64Type, Int64Type},
};
use arrow_schema::{DataType, Field, Schema};
use bytes::Bytes;
use datafusion::{
    common::{ScalarValue, config::ConfigOptions},
    execution::FunctionRegistry,
    logical_expr::{ColumnarValue, ScalarFunctionArgs, ScalarUDF},
    prelude::SessionContext,
};
use futures::executor::block_on;
use jiter::{Jiter, Peek};
use parquet::{arrow::arrow_reader::ParquetRecordBatchReaderBuilder, basic::Compression};
use rand::{RngExt, SeedableRng, rngs::StdRng};

use super::*;
use crate::{
    superfile::{
        SuperfileReader,
        builder::{BuilderOptions, FtsConfig, SuperfileBuilder},
        format::{footer::read_kv_metadata, kv},
        fts::json_path::MAX_DEPTH,
        json_values::{field_text, field_texts, read_bool, read_float, read_int, read_str},
        reader::FieldWords,
    },
    supertable::query::json_functions::register_json_functions,
};

/// Number literals that probe the edges.
const NUMBERS: [&str; 16] = [
    "0",
    "-0",
    "7",
    "-7",
    "9223372036854775807",
    "-9223372036854775808",
    "9223372036854775808",
    "123456789012345678901234567890",
    "1.5",
    "-1.5",
    "-0.0",
    "1e3",
    "-2.5E-3",
    "1E400",
    "2.0",
    "-12",
];

/// String values, some of which spell a number or a boolean.
const STRINGS: [&str; 10] = [
    r#""-7""#,
    r#""12""#,
    r#""-1.25""#,
    r#""1e2""#,
    r#""true""#,
    r#""false""#,
    r#""abc""#,
    r#""\u002d5""#,
    r#""""#,
    r#""a\"b.c""#,
];

/// Object keys: a dot and a bracket inside a key are one key.
const KEYS: [&str; 5] = ["a", "b", "c", "x.y", "k[0]"];

/// A random JSON value, nested up to `depth` more levels.
fn value(rng: &mut StdRng, depth: u32) -> String {
    let nests = depth > 0;
    match rng.random_range(0..if nests { 10 } else { 8 }) {
        0 => NUMBERS[rng.random_range(0..NUMBERS.len())].to_string(),
        1 => rng.random_range(-1_000_i64..1_000).to_string(),
        2 => format!("{}", rng.random_range(-1e3..1e3)),
        3 | 4 => STRINGS[rng.random_range(0..STRINGS.len())].to_string(),
        5 => ["true", "false", "null"][rng.random_range(0..3)].to_string(),
        6 => format!(r#""s{}""#, rng.random_range(0..50)),
        7 => rng.random_range(0_i64..100).to_string(),
        8 => {
            let items: Vec<String> = (0..rng.random_range(0..3))
                .map(|_| value(rng, depth - 1))
                .collect();
            format!("[{}]", items.join(","))
        }
        _ => object(rng, depth - 1, false),
    }
}

/// A random object. Its keys repeat only when `repeats` allows it.
fn object(rng: &mut StdRng, depth: u32, repeats: bool) -> String {
    let mut keys: Vec<&str> = KEYS.to_vec();
    let members: Vec<String> = (0..rng.random_range(0..5))
        .filter_map(|_| {
            let key = if repeats {
                KEYS[rng.random_range(0..KEYS.len())]
            } else {
                if keys.is_empty() {
                    return None;
                }
                keys.swap_remove(rng.random_range(0..keys.len()))
            };
            Some(format!(r#""{key}":{}"#, value(rng, depth)))
        })
        .collect();
    format!("{{{}}}", members.join(","))
}

/// A document nested past the walk's depth bound, holding `a` at its root.
fn too_deep() -> String {
    let depth = MAX_DEPTH + 2;
    format!(
        r#"{{"a":3,"d":{}1{}}}"#,
        r#"{"d":"#.repeat(depth),
        "}".repeat(depth)
    )
}

/// A random document. `broken` allows text that stops parsing part way.
fn document(rng: &mut StdRng, broken: bool) -> Option<String> {
    match rng.random_range(0..40) {
        0 => None,
        1 => Some("not json".to_string()),
        2 => Some(value(rng, 2)),
        3..=6 => Some(object(rng, 3, true)),
        7 => Some(too_deep()),
        8 if broken => Some(r#"{"a": 5, "b": tr"#.to_string()),
        9 if broken => Some(r#"{"b": {"c": -2.5}, "a": [1, }"#.to_string()),
        // Escapes the walk's decode refuses: the text stops parsing there.
        10 if broken => Some(r#"{"a": "\ud800", "c": 4}"#.to_string()),
        11 if broken => Some(r#"{"a": "\q", "c": "s1"}"#.to_string()),
        _ => Some(object(rng, 3, false)),
    }
}

/// The registered JSON functions: int, float, bool and str.
fn functions() -> [Arc<ScalarUDF>; 4] {
    let ctx = SessionContext::new();
    register_json_functions(&ctx);
    [
        "json_get_int",
        "json_get_float",
        "json_get_bool",
        "json_get_str",
    ]
    .map(|name| ctx.udf(name).expect("registered"))
}

/// Evaluate `udf` on the documents at the literal key path `keys`.
fn call(udf: &ScalarUDF, docs: &ArrayRef, keys: &[String]) -> ArrayRef {
    let mut args = vec![ColumnarValue::Array(Arc::clone(docs))];
    args.extend(
        keys.iter()
            .map(|k| ColumnarValue::Scalar(ScalarValue::from(k.as_str()))),
    );
    let types: Vec<DataType> = args.iter().map(ColumnarValue::data_type).collect();
    let return_type = udf.return_type(&types).expect("return type");
    let arg_fields = types
        .iter()
        .map(|t| Arc::new(Field::new("arg", t.clone(), true)))
        .collect();
    let rows = docs.len();
    udf.invoke_with_args(ScalarFunctionArgs {
        args,
        arg_fields,
        number_rows: rows,
        return_field: Arc::new(Field::new("out", return_type, true)),
        config_options: Arc::new(ConfigOptions::default()),
    })
    .expect("invoke")
    .into_array(rows)
    .expect("array")
}

/// What each function returns on every row, at one path.
struct Expected {
    int: Vec<Option<i64>>,
    float: Vec<Option<f64>>,
    bool: Vec<Option<bool>>,
    str: Vec<Option<String>>,
}

impl Expected {
    fn of(functions: &[Arc<ScalarUDF>; 4], docs: &ArrayRef, path: &str) -> Self {
        let keys = key_steps(path).expect("a key path");
        let [int, float, bool, str] = functions.each_ref().map(|f| call(f, docs, &keys));
        let str = arrow::compute::cast(&str, &DataType::Utf8).expect("utf8");
        Self {
            int: int.as_primitive::<Int64Type>().iter().collect(),
            float: float.as_primitive::<Float64Type>().iter().collect(),
            bool: bool.as_boolean().iter().collect(),
            str: str
                .as_string::<i32>()
                .iter()
                .map(|s| s.map(str::to_owned))
                .collect(),
        }
    }

    fn nonnull(&self, kind: Kind) -> u64 {
        (match kind {
            Kind::Int => self.int.iter().flatten().count(),
            Kind::Float => self.float.iter().flatten().count(),
            Kind::Bool => self.bool.iter().flatten().count(),
            Kind::Str => self.str.iter().flatten().count(),
        }) as u64
    }
}

/// The key paths the walk reports in `docs`.
fn walked_paths(docs: &[Option<String>]) -> BTreeSet<String> {
    let mut row = Row::default();
    let mut out = BTreeSet::new();
    for doc in docs {
        row.read(doc.as_deref());
        out.extend(row.distinct_paths().into_iter().map(str::to_owned));
    }
    out
}

/// The documents as one text column.
fn doc_array(docs: &[Option<String>]) -> ArrayRef {
    Arc::new(StringArray::from(
        docs.iter().map(Option::as_deref).collect::<Vec<_>>(),
    ))
}

/// Every column of a Parquet file in `bytes`, whole, and its row groups'
/// row counts.
fn read_typed(bytes: &[u8]) -> (Vec<ArrayRef>, Vec<usize>) {
    let reader =
        ParquetRecordBatchReaderBuilder::try_new(Bytes::copy_from_slice(bytes)).expect("typed");
    let groups = reader
        .metadata()
        .row_groups()
        .iter()
        .map(|rg| rg.num_rows() as usize)
        .collect();
    let batches: Vec<RecordBatch> = reader
        .build()
        .expect("reader")
        .collect::<Result<_, _>>()
        .expect("typed rows");
    let n = batches.first().map_or(0, RecordBatch::num_columns);
    let columns = (0..n)
        .map(|i| {
            let parts: Vec<&dyn Array> = batches.iter().map(|b| b.column(i).as_ref()).collect();
            concat(&parts).expect("concat")
        })
        .collect();
    (columns, groups)
}

/// A region, decoded: the directory, the entries, the typed columns,
/// whole, by leaf, and the overflow column's columns, whole.
struct Built {
    directory: PathsDirectory,
    entries: Vec<PathEntry>,
    typed: Vec<ArrayRef>,
    typed_row_groups: Vec<usize>,
    overflow: Vec<ArrayRef>,
    bytes: Vec<u8>,
    directory_length: usize,
}

impl Built {
    fn decode(bytes: &[u8], directory_length: usize) -> Self {
        let directory = PathsDirectory::parse(&bytes[..directory_length]).expect("directory");
        let entries = directory.entries(bytes).expect("entries");
        let (typed, typed_row_groups) = match &directory.typed {
            None => (Vec::new(), Vec::new()),
            Some(range) => read_typed(&bytes[range.start as usize..range.end as usize]),
        };
        let overflow = match &directory.overflow {
            None => Vec::new(),
            Some(range) => read_typed(&bytes[range.start as usize..range.end as usize]).0,
        };
        Self {
            directory,
            entries,
            typed,
            typed_row_groups,
            overflow,
            bytes: bytes.to_vec(),
            directory_length,
        }
    }

    /// The entries of `slice` of the overflow column: rows, and the values
    /// of type `kind`.
    fn overflow_slice(&self, kind: Kind, slice: &Range<u64>) -> (Vec<u32>, ArrayRef) {
        let at = slice.start as usize;
        let n = (slice.end - slice.start) as usize;
        let rows = self.overflow[0]
            .slice(at, n)
            .as_primitive::<arrow_array::types::UInt32Type>()
            .values()
            .to_vec();
        let values = self.overflow[1 + kind.index()].slice(at, n);
        // Every entry holds its type's value and no other.
        for (i, column) in self.overflow[1..].iter().enumerate() {
            let held = column.slice(at, n);
            if i == kind.index() {
                assert_eq!(held.null_count(), 0, "an overflow entry without its value");
            } else {
                assert_eq!(held.null_count(), n, "an overflow entry of two types");
            }
        }
        (rows, values)
    }

    fn entry(&self, path: &str) -> &PathEntry {
        self.entries
            .iter()
            .find(|e| e.path == path)
            .unwrap_or_else(|| panic!("{path} listed"))
    }
}

const FIELD_ID: u32 = 7;

/// The region over `docs`, in batches of a thousand rows that cut across
/// `row_groups`, so the region's row groups follow the body's and not the
/// batches'. `None` when there is none.
fn build(docs: &[Option<String>], row_groups: &[usize], cap: usize) -> Option<Built> {
    build_listing(docs, row_groups, cap, cap * LISTED_PER_TYPED)
}

/// [`build`], listing at most `listed` paths.
fn build_listing(
    docs: &[Option<String>],
    row_groups: &[usize],
    cap: usize,
    listed: usize,
) -> Option<Built> {
    let array = doc_array(docs);
    let schema = Arc::new(Schema::new(vec![Field::new("doc", DataType::Utf8, true)]));
    let batches: Vec<RecordBatch> = (0..array.len())
        .step_by(1000)
        .map(|at| {
            let len = 1000.min(array.len() - at);
            RecordBatch::try_new(Arc::clone(&schema), vec![array.slice(at, len)]).expect("batch")
        })
        .collect();
    let columns = [JsonPathsColumn {
        listed,
        ..JsonPathsColumn::new("doc".into(), FIELD_ID, cap)
    }];
    let scratch = tempfile::tempdir().expect("scratch");
    let mut region = build_region(
        || Ok(batches.iter().cloned().map(Ok)),
        row_groups,
        &columns,
        Compression::SNAPPY,
        scratch.path(),
    )
    .expect("region");
    if region.length == 0 {
        return None;
    }
    let mut bytes = Vec::new();
    region.region.read_to_end(&mut bytes).expect("read");
    assert_eq!(bytes.len() as u64, region.length);
    Some(Built::decode(&bytes, region.directory_length as usize))
}

/// Bit-exact float equality, nulls equal.
fn same_floats(a: &[Option<f64>], b: &[Option<f64>]) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b)
            .all(|(x, y)| x.map(f64::to_bits) == y.map(f64::to_bits))
}

/// Check one entry against the functions. `whole` says whether the
/// statistics of a path that is neither typed nor overflowed must be exact
/// too: they are, unless the walk could not read part of some row.
fn check_entry(entry: &PathEntry, expected: &Expected, built: &Built, whole: bool) {
    let path = &entry.path;
    let typed = &built.typed;
    if let Some((kind, slice)) = &entry.overflow {
        assert!(entry.typed.is_none(), "{path}: typed and overflowed");
        let (rows, values) = built.overflow_slice(*kind, slice);
        let want_rows: Vec<u32> = (0..expected.int.len() as u32)
            .filter(|&row| match kind {
                Kind::Int => expected.int[row as usize].is_some(),
                Kind::Float => expected.float[row as usize].is_some(),
                Kind::Bool => expected.bool[row as usize].is_some(),
                Kind::Str => expected.str[row as usize].is_some(),
            })
            .collect();
        assert_eq!(rows, want_rows, "{path}: overflow rows");
        let at = |i: usize| want_rows[i] as usize;
        match kind {
            Kind::Int => assert_eq!(
                values.as_primitive::<Int64Type>().values().to_vec(),
                (0..rows.len())
                    .map(|i| expected.int[at(i)].expect("held"))
                    .collect::<Vec<_>>(),
                "{path}: overflow ints"
            ),
            Kind::Float => assert!(
                same_floats(
                    &values
                        .as_primitive::<Float64Type>()
                        .iter()
                        .collect::<Vec<_>>(),
                    &(0..rows.len())
                        .map(|i| expected.float[at(i)])
                        .collect::<Vec<_>>()
                ),
                "{path}: overflow floats"
            ),
            Kind::Bool => assert_eq!(
                values.as_boolean().iter().collect::<Vec<_>>(),
                (0..rows.len())
                    .map(|i| expected.bool[at(i)])
                    .collect::<Vec<_>>(),
                "{path}: overflow bools"
            ),
            Kind::Str => assert_eq!(
                values
                    .as_string::<i32>()
                    .iter()
                    .map(|s| s.map(str::to_owned))
                    .collect::<Vec<_>>(),
                (0..rows.len())
                    .map(|i| expected.str[at(i)].clone())
                    .collect::<Vec<_>>(),
                "{path}: overflow strings"
            ),
        }
        let best = Kind::ALL
            .into_iter()
            .max_by(|a, b| {
                expected
                    .nonnull(*a)
                    .cmp(&expected.nonnull(*b))
                    .then(b.cmp(a))
            })
            .expect("four kinds");
        assert_eq!(*kind, best, "{path}: overflow type");
    }
    if let Some((kind, leaf)) = entry.typed {
        let column = &typed[leaf as usize];
        assert_eq!(column.data_type(), &kind.data_type(), "{path}: leaf type");
        match kind {
            Kind::Int => assert_eq!(
                column
                    .as_primitive::<Int64Type>()
                    .iter()
                    .collect::<Vec<_>>(),
                expected.int,
                "{path}: int column"
            ),
            Kind::Float => assert!(
                same_floats(
                    &column
                        .as_primitive::<Float64Type>()
                        .iter()
                        .collect::<Vec<_>>(),
                    &expected.float
                ),
                "{path}: float column"
            ),
            Kind::Bool => assert_eq!(
                column.as_boolean().iter().collect::<Vec<_>>(),
                expected.bool,
                "{path}: bool column"
            ),
            Kind::Str => assert_eq!(
                column
                    .as_string::<i32>()
                    .iter()
                    .map(|s| s.map(str::to_owned))
                    .collect::<Vec<_>>(),
                expected.str,
                "{path}: str column"
            ),
        }
        // The type is the function with the most values, ties in order.
        let best = Kind::ALL
            .into_iter()
            .max_by(|a, b| {
                expected
                    .nonnull(*a)
                    .cmp(&expected.nonnull(*b))
                    .then(b.cmp(a))
            })
            .expect("four kinds");
        assert_eq!(kind, best, "{path}: type");
    }
    if entry.typed.is_none() && entry.overflow.is_none() && !whole {
        return;
    }
    // A path whose statistics may miss rows answers every function by
    // parsing and claims no value: never wrong, whatever the rows hold.
    let parses_all = Kind::ALL
        .into_iter()
        .all(|kind| entry.answer(kind) == Answer::Parse && entry.nonnull(kind) == 0);
    if entry.typed.is_none() && entry.overflow.is_none() && parses_all {
        assert!(
            Kind::ALL.into_iter().all(|kind| match kind {
                Kind::Int => entry.int.bounds.is_none(),
                Kind::Float => entry.float.bounds.is_none(),
                Kind::Bool => entry.bool.bounds.is_none(),
                Kind::Str => entry.str.bounds.is_none(),
            }),
            "{path}: bounds on a path that parses"
        );
        return;
    }
    let int_as_float: Vec<Option<f64>> = expected.int.iter().map(|v| v.map(|v| v as f64)).collect();
    for kind in Kind::ALL {
        let nonnull = expected.nonnull(kind);
        assert_eq!(entry.nonnull(kind), nonnull, "{path}: {kind:?} nonnull");
        let cast = same_floats(&int_as_float, &expected.float);
        let stored = entry
            .typed
            .map(|(t, _)| t)
            .or(entry.overflow.as_ref().map(|(t, _)| *t));
        let want = match stored {
            Some(t) if t == kind => Answer::Column,
            Some(Kind::Int) if kind == Kind::Float && cast => Answer::Cast,
            _ if nonnull == 0 => Answer::Null,
            _ => Answer::Parse,
        };
        assert_eq!(entry.answer(kind), want, "{path}: {kind:?} answer");
    }
    let ints: Vec<i64> = expected.int.iter().flatten().copied().collect();
    match &entry.int.bounds {
        None => assert!(ints.is_empty(), "{path}: int bounds"),
        Some(b) => {
            assert_eq!(
                b.min,
                *ints.iter().min().expect("values"),
                "{path}: int min"
            );
            assert_eq!(
                b.max,
                *ints.iter().max().expect("values"),
                "{path}: int max"
            );
            let sum: i128 = ints.iter().map(|&v| i128::from(v)).sum();
            assert_eq!(b.sum, i64::try_from(sum).ok(), "{path}: int sum");
        }
    }
    let floats: Vec<f64> = expected.float.iter().flatten().copied().collect();
    match &entry.float.bounds {
        None => assert!(floats.is_empty(), "{path}: float bounds"),
        Some(b) => {
            let min = floats
                .iter()
                .copied()
                .min_by(f64::total_cmp)
                .expect("values");
            let max = floats
                .iter()
                .copied()
                .max_by(f64::total_cmp)
                .expect("values");
            assert_eq!(b.min.to_bits(), min.to_bits(), "{path}: float min");
            assert_eq!(b.max.to_bits(), max.to_bits(), "{path}: float max");
            let sum = floats.iter().fold(0.0, |a, v| a + v);
            assert_eq!(b.sum.to_bits(), sum.to_bits(), "{path}: float sum");
        }
    }
    let bools: Vec<bool> = expected.bool.iter().flatten().copied().collect();
    match &entry.bool.bounds {
        None => assert!(bools.is_empty(), "{path}: bool bounds"),
        Some(b) => {
            assert_eq!(
                b.min,
                *bools.iter().min().expect("values"),
                "{path}: bool min"
            );
            assert_eq!(
                b.max,
                *bools.iter().max().expect("values"),
                "{path}: bool max"
            );
        }
    }
    let strs: Vec<&str> = expected.str.iter().flatten().map(String::as_str).collect();
    match &entry.str.bounds {
        None => assert!(strs.is_empty(), "{path}: str bounds"),
        Some(b) => {
            let min = *strs.iter().min().expect("values");
            let max = *strs.iter().max().expect("values");
            assert!(b.min.as_str() <= min, "{path}: str min is a lower bound");
            if b.min_exact {
                assert_eq!(b.min, min, "{path}: exact str min");
            }
            for v in &strs {
                assert!(
                    *v <= b.max.as_str() || (!b.max_exact && v.starts_with(b.max.as_str())),
                    "{path}: {v:?} past the str max {:?}",
                    b.max
                );
            }
            if b.max_exact {
                assert_eq!(b.max, max, "{path}: exact str max");
            }
        }
    }
}

/// Check every entry of `built`, the region over `docs`.
fn check_built(built: &Built, docs: &[Option<String>], whole: bool) {
    assert_eq!(built.directory.revision, REVISION);
    let functions = functions();
    let array = doc_array(docs);
    let listed: BTreeSet<String> = built.entries.iter().map(|e| e.path.clone()).collect();
    let totals = built.directory.column(FIELD_ID).expect("column totals");
    if totals.listing_partial {
        assert!(listed.is_subset(&walked_paths(docs)), "listed paths");
    } else if whole {
        assert_eq!(listed, walked_paths(docs), "listed paths");
    }
    assert!(built.entries.iter().all(|e| e.field_id == FIELD_ID));
    // The overflowed paths' slices tile the overflow column in key order.
    let mut next = 0u64;
    for (_, slice) in built.entries.iter().filter_map(|e| e.overflow.as_ref()) {
        assert_eq!(slice.start, next, "overflow slices out of order");
        next = slice.end;
    }
    let overflow_entries = built.overflow.first().map_or(0, |c| c.len() as u64);
    assert_eq!(
        next, overflow_entries,
        "overflow entries outside every slice"
    );
    assert_eq!(totals.rows, docs.len() as u64);
    assert_eq!(totals.paths, built.entries.len() as u64);
    let mut leaves = HashSet::new();
    for entry in &built.entries {
        let expected = Expected::of(&functions, &array, &entry.path);
        check_entry(entry, &expected, built, whole);
        if let Some((_, leaf)) = entry.typed {
            assert!(leaves.insert(leaf), "{}: leaf shared", entry.path);
        }
    }
    assert_eq!(leaves.len(), built.typed.len(), "every leaf is a path's");
    assert_eq!(totals.typed as usize, built.typed.len());
}

/// Build a region over `docs` and check all of it.
fn check(docs: &[Option<String>], row_groups: &[usize], cap: usize, whole: bool) -> Built {
    let built = build(docs, row_groups, cap).expect("a region");
    if !built.typed.is_empty() {
        assert_eq!(built.typed_row_groups, row_groups, "typed row groups");
    }
    check_built(&built, docs, whole);
    built
}

#[test]
fn every_typed_column_and_statistic_is_the_functions() {
    let mut rng = StdRng::seed_from_u64(0x7970_6564);
    let docs: Vec<Option<String>> = (0..5_000).map(|_| document(&mut rng, false)).collect();
    // A row group past one written slice, and one of a single row.
    let built = check(&docs, &[1, 4_100, 899], 1_024, true);
    let totals = built.directory.column(FIELD_ID).expect("totals");
    assert!(
        totals.irregular_rows > 0,
        "the documents hold irregular rows"
    );
    assert!(built.entries.iter().any(|e| e.typed.is_some()));
    for answer in [Answer::Column, Answer::Cast, Answer::Null, Answer::Parse] {
        assert!(
            built
                .entries
                .iter()
                .any(|e| Kind::ALL.into_iter().any(|k| e.answer(k) == answer)),
            "{answer:?} never given"
        );
    }
}

#[test]
fn rows_that_stop_parsing_keep_typed_columns_exact() {
    let mut rng = StdRng::seed_from_u64(0x6272_6f6b);
    let docs: Vec<Option<String>> = (0..2_000).map(|_| document(&mut rng, true)).collect();
    // The walk cannot list what follows a break, so only the typed paths'
    // statistics are held to the functions' on every row.
    check(&docs, &[2_000], 1_024, false);
}

#[test]
fn the_cap_types_the_paths_whose_type_holds_most_rows() {
    let mut rng = StdRng::seed_from_u64(0x6361_7073);
    let docs: Vec<Option<String>> = (0..1_500).map(|_| document(&mut rng, false)).collect();
    let built = check(&docs, &[700, 800], 3, true);
    assert_eq!(built.typed.len(), 3);
    let typed_least = built
        .entries
        .iter()
        .filter_map(|e| Some(e.nonnull(e.typed?.0)))
        .min()
        .expect("typed paths");
    for entry in built.entries.iter().filter(|e| e.typed.is_none()) {
        let best = Kind::ALL
            .into_iter()
            .map(|k| entry.nonnull(k))
            .max()
            .unwrap_or(0);
        assert!(
            best <= typed_least,
            "{} overflowed past a smaller typed path",
            entry.path
        );
    }
}

#[test]
fn long_strings_are_text_and_not_typed() {
    let long = "w".repeat(TEXT_BYTES as usize + 1);
    let docs: Vec<Option<String>> = (0..10)
        .map(|i| Some(format!(r#"{{"body":"{long}","n":{i}}}"#)))
        .collect();
    let built = check(&docs, &[10], 16, true);
    let body = built.entry(".body");
    assert_eq!(body.typed, None);
    assert_eq!(body.str.answer, Answer::Parse);
    let n = built.entry(".n");
    assert_eq!(n.typed.map(|t| t.0), Some(Kind::Int));
    assert_eq!(n.float.answer, Answer::Cast);
}

#[test]
fn an_integer_path_is_cast_to_float_only_where_every_row_agrees() {
    // The string "-0" reads as the integer 0 and as the float -0.0, which
    // the integer cast to float is not.
    let docs = vec![
        Some(r#"{"n":"-0"}"#.to_string()),
        Some(r#"{"n":1}"#.to_string()),
    ];
    let built = check(&docs, &[2], 16, true);
    assert_eq!(built.entry(".n").typed.map(|t| t.0), Some(Kind::Int));
    assert_eq!(built.entry(".n").float.answer, Answer::Parse);
    let docs = vec![
        Some(r#"{"n":"12"}"#.to_string()),
        Some(r#"{"n":-3}"#.to_string()),
    ];
    let built = check(&docs, &[2], 16, true);
    assert_eq!(built.entry(".n").float.answer, Answer::Cast);
}

#[test]
fn a_repeated_key_reads_the_first_as_the_functions_do() {
    let docs = vec![
        Some(r#"{"a":1,"a":2,"b":{"c":5},"b":{"c":6,"d":7}}"#.to_string()),
        Some(r#"{"a":3,"b":{"c":8}}"#.to_string()),
    ];
    let built = check(&docs, &[2], 16, true);
    // The walk saw `.b.d` in the second `b`, which no function reads.
    let d = built.entry(".b.d");
    assert_eq!(d.int.nonnull, 0);
    assert_eq!(d.int.answer, Answer::Null);
    let a = built.entry(".a");
    assert_eq!(a.int.bounds.map(|b| (b.min, b.max)), Some((1, 3)));
}

#[test]
fn a_row_that_stops_parsing_holds_what_the_functions_read() {
    // The walk stops at an escape it cannot decode, and so does the
    // functions' lookup when it skips the string: `c` after it reads as
    // null, in the typed column as in the function.
    for bad in [r#""\q""#, r#""\ud800""#] {
        let docs = vec![
            Some(r#"{"c":1}"#.to_string()),
            Some(r#"{"c":2}"#.to_string()),
            Some(format!(r#"{{"a":{bad},"c":4}}"#)),
        ];
        let built = check(&docs, &[3], 16, false);
        let c = built.entry(".c");
        assert_eq!(c.typed.map(|t| t.0), Some(Kind::Int), "{bad}");
        assert_eq!(c.int.bounds.map(|b| (b.min, b.max)), Some((1, 2)), "{bad}");
        assert_eq!(
            built.directory.column(FIELD_ID).map(|t| t.irregular_rows),
            Some(1),
            "{bad}"
        );
    }
}

#[test]
fn no_path_no_region() {
    let docs = vec![None, Some("[1,2]".to_string()), Some("7".to_string())];
    assert!(build(&docs, &[3], 16).is_none());
}

#[test]
fn a_damaged_directory_or_block_is_refused() {
    let docs: Vec<Option<String>> = (0..50)
        .map(|i| Some(format!(r#"{{"a":{i},"b":"v{i}"}}"#)))
        .collect();
    let schema = Arc::new(Schema::new(vec![Field::new("doc", DataType::Utf8, true)]));
    let batch = RecordBatch::try_new(schema, vec![doc_array(&docs)]).expect("batch");
    let columns = [JsonPathsColumn::new("doc".into(), FIELD_ID, 4)];
    let scratch = tempfile::tempdir().expect("scratch");
    let mut region = build_region(
        || Ok([Ok(batch.clone())]),
        &[50],
        &columns,
        Compression::UNCOMPRESSED,
        scratch.path(),
    )
    .expect("region");
    let mut bytes = Vec::new();
    region.region.read_to_end(&mut bytes).expect("read");
    let dir_len = region.directory_length as usize;
    let mut damaged = bytes.clone();
    damaged[HEADER_BYTES] ^= 1;
    assert!(PathsDirectory::parse(&damaged[..dir_len]).is_err());
    let directory = PathsDirectory::parse(&bytes[..dir_len]).expect("directory");
    let mut damaged = bytes.clone();
    damaged[dir_len] ^= 1;
    assert!(directory.entries(&damaged).is_err());
    // One block, found by its path.
    let block = directory.block_of(FIELD_ID, ".b").expect("block");
    let found = directory
        .find_in_block(
            &bytes[block.start as usize..block.end as usize],
            FIELD_ID,
            ".b",
        )
        .expect("decodes")
        .expect("listed");
    assert_eq!(found.typed.map(|t| t.0), Some(Kind::Str));
    assert_eq!(directory.block_of(FIELD_ID - 1, ".b"), None);
}

/// The value readers against the registered functions on every value the
/// generator writes: the extension's own `json_get_bool` and
/// `json_get_str`, and the engine's `json_get_int` and `json_get_float`.
#[test]
fn the_value_readers_are_the_functions() {
    let functions = functions();
    let mut rng = StdRng::seed_from_u64(0x7661_6c73);
    let docs: Vec<Option<String>> = (0..500)
        .map(|_| Some(format!(r#"{{"v":{}}}"#, value(&mut rng, 1))))
        .collect();
    let expected = Expected::of(&functions, &doc_array(&docs), ".v");
    for (row, doc) in docs.iter().flatten().enumerate() {
        fn at<N>(doc: &str, read: fn(&mut Jiter<'_>, Peek) -> Option<N>) -> Option<N> {
            let mut jiter = Jiter::new(doc.as_bytes());
            jiter.known_object().ok()??;
            let peek = jiter.peek().ok()?;
            read(&mut jiter, peek)
        }
        assert_eq!(at(doc, read_int), expected.int[row], "{doc}: int");
        assert_eq!(
            at(doc, read_float).map(f64::to_bits),
            expected.float[row].map(f64::to_bits),
            "{doc}: float"
        );
        assert_eq!(at(doc, read_bool), expected.bool[row], "{doc}: bool");
        assert_eq!(at(doc, read_str), expected.str[row], "{doc}: str");
    }
}

/// A superfile of `docs` in a `doc` column, in row groups of 1,500 rows,
/// typing at most `cap` of their paths when there is one; with the `doc`
/// column's table id.
fn superfile_of(docs: &[Option<String>], cap: Option<usize>) -> (u32, Bytes) {
    let schema = Arc::new(Schema::new(vec![
        Field::new("_id", DataType::Decimal128(38, 0), false),
        Field::new("doc", DataType::LargeUtf8, true),
    ]));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(
                Decimal128Array::from_iter_values(0..docs.len() as i128)
                    .with_precision_and_scale(38, 0)
                    .expect("decimal"),
            ),
            Arc::new(LargeStringArray::from(
                docs.iter().map(Option::as_deref).collect::<Vec<_>>(),
            )),
        ],
    )
    .expect("batch");
    let mut opts = BuilderOptions::new(
        Arc::clone(&schema),
        "_id",
        vec![FtsConfig::new("doc")],
        vec![],
    );
    opts.row_group_size = 1_500;
    if let Some(cap) = cap {
        opts = opts.with_json_paths(vec![("doc".into(), cap)]);
    }
    let field_id = opts.field_id_of_column("doc").expect("field id").0;
    let mut builder = SuperfileBuilder::new(opts).expect("builder");
    builder.add_batch(&batch, &[]).expect("rows");
    (field_id, Bytes::from(builder.finish().expect("finish")))
}

/// A superfile built with typed paths carries the region, in the body's
/// row groups, and reads its rows back as one built without it does.
#[test]
fn a_superfile_carries_the_region_beside_its_body() {
    let mut rng = StdRng::seed_from_u64(0x7375_7066);
    let docs: Vec<Option<String>> = (0..5_000).map(|_| document(&mut rng, false)).collect();
    let (_, plain) = superfile_of(&docs, None);
    let (field_id, typed) = superfile_of(&docs, Some(64));
    let plain_kv = read_kv_metadata(&plain).expect("kv");
    assert!(kv::PATHS_KEYS.iter().all(|k| !plain_kv.contains_key(*k)));
    let kv_map = read_kv_metadata(&typed).expect("kv");
    let at = |k: &str| -> usize { kv_map[k].parse().expect("number") };
    let region = &typed[at(kv::PATHS_OFFSET)..at(kv::PATHS_OFFSET) + at(kv::PATHS_LENGTH)];
    let built = Built::decode(region, at(kv::PATHS_DIRECTORY_LENGTH));
    assert_eq!(built.typed_row_groups, vec![1_500, 1_500, 1_500, 500]);
    assert!(!built.typed.is_empty() && built.typed.len() <= 64);
    assert!(built.entries.iter().all(|e| e.field_id == field_id));

    // The rows read back the same, the region unread.
    let rows = |bytes: &Bytes| -> Vec<RecordBatch> {
        ParquetRecordBatchReaderBuilder::try_new(bytes.clone())
            .expect("body")
            .build()
            .expect("reader")
            .collect::<Result<_, _>>()
            .expect("rows")
    };
    assert_eq!(rows(&plain), rows(&typed));
    let reader = SuperfileReader::open(typed.clone()).expect("open");
    assert_eq!(reader.n_docs(), docs.len() as u64);

    // Every typed path's entry is the functions' over the rows.
    let functions = functions();
    let array = doc_array(&docs);
    let mut by_kind: BTreeMap<Kind, usize> = BTreeMap::new();
    for entry in built.entries.iter().filter(|e| e.typed.is_some()) {
        check_entry(
            entry,
            &Expected::of(&functions, &array, &entry.path),
            &built,
            true,
        );
        *by_kind.entry(entry.typed.expect("typed").0).or_default() += 1;
    }
    assert_eq!(by_kind.values().sum::<usize>(), built.typed.len());
}

/// A superfile's count of a field's words comes from its path dictionary;
/// one whose dictionary is of another version reports it, which a field
/// search refuses, and one with no dictionary says so.
#[test]
fn a_superfile_reports_its_field_words_or_why_it_has_none() {
    let schema = Arc::new(Schema::new(vec![
        Field::new("_id", DataType::Decimal128(38, 0), false),
        Field::new("doc", DataType::LargeUtf8, true),
    ]));
    let docs = [
        Some(r#"{"a":"one two","b":1}"#),
        Some(r#"{"a":"three"}"#),
        Some(r#"{"b":2}"#),
    ];
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(
                Decimal128Array::from_iter_values(0..docs.len() as i128)
                    .with_precision_and_scale(38, 0)
                    .expect("decimal"),
            ),
            Arc::new(LargeStringArray::from(docs.to_vec())),
        ],
    )
    .expect("batch");
    let finish = |typed: bool| {
        let mut opts = BuilderOptions::new(
            Arc::clone(&schema),
            "_id",
            vec![FtsConfig::new("doc")],
            vec![],
        );
        if typed {
            opts = opts.with_json_paths(vec![("doc".into(), 64)]);
        }
        let field_id = opts.field_id_of_column("doc").expect("field id").0;
        let mut builder = SuperfileBuilder::new(opts).expect("builder");
        builder.add_batch(&batch, &[]).expect("rows");
        (field_id, builder.finish().expect("finish"))
    };
    let words = |bytes: Vec<u8>, field_id: u32, path: &str| {
        let reader = SuperfileReader::open(Bytes::from(bytes)).expect("open");
        block_on(reader.json_field_words(field_id, path)).expect("words")
    };

    let (field_id, typed) = finish(true);
    assert_eq!(
        words(typed.clone(), field_id, ".a"),
        FieldWords::Counted(TextCounts { rows: 2, words: 3 })
    );
    assert_eq!(
        words(typed.clone(), field_id, ".nowhere"),
        FieldWords::Counted(TextCounts::default())
    );

    let mut older = typed;
    let kv_map = read_kv_metadata(&older).expect("kv");
    let offset: usize = kv_map[kv::PATHS_OFFSET].parse().expect("offset");
    assert_eq!(PathsDirectory::version_of(&older[offset..]), Some(VERSION));
    older[offset + MAGIC.len()..offset + MAGIC.len() + 4].copy_from_slice(&1u32.to_le_bytes());
    assert_eq!(words(older, field_id, ".a"), FieldWords::OtherVersion(1));

    let (field_id, plain) = finish(false);
    assert_eq!(words(plain, field_id, ".a"), FieldWords::NoDictionary);
}

/// A superfile listing only its most present paths counts each listed
/// one's words over every row, and says it does not count an unlisted one
/// rather than count it as holding none.
#[tokio::test]
async fn a_partial_listing_says_it_does_not_count_an_unlisted_field() {
    let docs: Vec<Option<String>> = (0..400)
        .map(|i| Some(format!(r#"{{"id{i}":"rare word","note":"two words"}}"#)))
        .collect();
    let (field_id, bytes) = superfile_of(&docs, Some(1));
    let reader = SuperfileReader::open(bytes).expect("open");
    assert_eq!(
        reader
            .json_field_words(field_id, ".note")
            .await
            .expect("words"),
        FieldWords::Counted(TextCounts {
            rows: 400,
            words: 800
        })
    );
    assert_eq!(
        reader
            .json_field_words(field_id, ".id7")
            .await
            .expect("words"),
        FieldWords::Unlisted
    );
}

#[test]
fn a_field_reads_as_the_text_a_column_of_its_values_would_hold() {
    let text = |json: &str, keys: &[&str]| field_text(json, keys);
    assert_eq!(
        text(r#"{"a":{"b":"x \"y\""}}"#, &["a", "b"]),
        Some(r#"x "y""#.into())
    );
    assert_eq!(text(r#"{"a":-1.50e3}"#, &["a"]), Some("-1.50e3".into()));
    assert_eq!(text(r#"{"a":true}"#, &["a"]), Some("true".into()));
    assert_eq!(text(r#"{"a":null}"#, &["a"]), None);
    assert_eq!(text(r#"{"a":{"b":1}}"#, &["a"]), None);
    assert_eq!(
        text(r#"{"a":["p q",null,3,false]}"#, &["a"]),
        Some("p q\n3\nfalse".into())
    );
    assert_eq!(
        text(r#"{"a":[[1,2],"x"]}"#, &["a"]),
        Some(r#"[[1,2],"x"]"#.into())
    );
    assert_eq!(
        text(r#"{"a":"first","a":"second"}"#, &["a"]),
        Some("first".into())
    );
    assert_eq!(text(r#"{"a":"x"}"#, &["b"]), None);
    assert_eq!(text(r#"["a"]"#, &["a"]), None);
    assert_eq!(text(r#"{"a":"x""#, &["a"]), None);
    let all = field_texts(r#"{"a":"x","b":{"c":"y z"},"d":[1]}"#).expect("well-formed");
    let keys: Vec<Vec<String>> = all.iter().map(|(keys, _)| keys.clone()).collect();
    assert_eq!(
        keys,
        vec![
            vec!["a".to_string()],
            vec!["b".into(), "c".into()],
            vec!["d".into()]
        ]
    );
}

#[test]
fn a_path_counts_the_rows_and_words_of_its_text() {
    let docs = vec![
        Some(r#"{"a":"one two three","n":1}"#.to_string()),
        Some(r#"{"a":"four"}"#.to_string()),
        Some(r#"{"a":""}"#.to_string()),
        Some(r#"{"a":["five six","seven"]}"#.to_string()),
        Some(r#"{"a":null}"#.to_string()),
        Some(r#"{"b":{"c":"eight nine"}}"#.to_string()),
        None,
    ];
    let built = check(&docs, &[docs.len()], 16, true);
    assert_eq!(built.entry(".a").text, TextCounts { rows: 3, words: 7 });
    assert_eq!(built.entry(".b.c").text, TextCounts { rows: 1, words: 2 });
    assert_eq!(built.entry(".n").text, TextCounts { rows: 1, words: 1 });
}

/// Each path counts its rows by the type of the value they hold there: an
/// integer apart from any other number, a numeric string as a string, an
/// object and a null not at all.
#[test]
fn a_path_counts_its_rows_by_the_type_of_their_value() {
    let docs = vec![
        Some(r#"{"v":1,"w":{"x":1}}"#.to_string()),
        Some(r#"{"v":2.5,"w":3}"#.to_string()),
        Some(r#"{"v":"7","w":null}"#.to_string()),
        Some(r#"{"v":true,"w":[1]}"#.to_string()),
        Some(r#"{"v":[1,2],"w":99999999999999999999}"#.to_string()),
        Some(r#"{"v":null}"#.to_string()),
        Some(r#"{"v":{"k":1}}"#.to_string()),
    ];
    let built = check(&docs, &[docs.len()], 16, true);
    assert_eq!(
        built.entry(".v").types,
        ValueTypes {
            integers: 1,
            floats: 1,
            bools: 1,
            strings: 1,
            arrays: 1,
        }
    );
    assert_eq!(
        built.entry(".w").types,
        ValueTypes {
            integers: 1,
            floats: 1,
            bools: 0,
            strings: 0,
            arrays: 1,
        }
    );
}

/// A reader builds a typed file for the paths a superfile overflows, and a
/// reader keeping only metadata leaves it behind: it holds rows' values.
#[tokio::test]
async fn a_reader_keeping_only_metadata_drops_the_typed_files_it_built() {
    let docs: Vec<Option<String>> = (0..2_000)
        .map(|i| Some(format!(r#"{{"a":{i},"b":{}}}"#, i * 2)))
        .collect();
    let (field_id, bytes) = superfile_of(&docs, Some(1));
    let reader = SuperfileReader::open(bytes).expect("open");
    assert_eq!(reader.query_data_bytes(), 0);
    let built = reader
        .overflow_typed_paths(&[(field_id, ".b".into())])
        .await
        .expect("the overflowed path is built");
    assert!(built.typed.routes(field_id, ".b"));
    assert!(reader.query_data_bytes() >= built.memory_size());
    let stripped = reader.without_query_data();
    assert_eq!(stripped.query_data_bytes(), 0);
    // The next query builds the same file again.
    let again = stripped
        .overflow_typed_paths(&[(field_id, ".b".into())])
        .await
        .expect("built again");
    assert_eq!(again.bytes, built.bytes);
}

#[tokio::test]
async fn a_scan_footer_narrowed_to_some_paths_is_kept_and_counted() {
    let docs: Vec<Option<String>> = (0..2_000)
        .map(|i| Some(format!(r#"{{"a":{i},"b":{},"c":"x{i}"}}"#, i * 2)))
        .collect();
    let (field_id, bytes) = superfile_of(&docs, Some(1_024));
    let reader = SuperfileReader::open(bytes).expect("open");
    let body = reader
        .parquet_metadata_with_page_index()
        .await
        .expect("footer");
    // Loads the typed file, as a scan's open does.
    assert!(reader.typed_path_stats(field_id, ".a", 0).await.is_some());
    let typed_columns = |footer: &parquet::file::metadata::ParquetMetaData| {
        footer.file_metadata().schema_descr().num_columns()
            - body.file_metadata().schema_descr().num_columns()
    };
    let (held, query) = (reader.held_bytes(), reader.query_data_bytes());

    // Narrowed straight from the scan footer, with no splice of every typed column made first.
    let paths = [(field_id, ".b".to_string())];
    let narrowed = reader
        .with_typed_paths_only(&body, &paths)
        .expect("narrowed");
    assert_eq!(typed_columns(&narrowed), 1);
    // Held, and counted both as the reader's memory and as query data.
    assert!(reader.held_bytes() >= held + narrowed.memory_size());
    assert!(reader.query_data_bytes() >= query + narrowed.memory_size());
    // The same paths read the same footer again.
    let again = reader
        .with_typed_paths_only(&body, &paths)
        .expect("narrowed again");
    assert!(Arc::ptr_eq(&again, &narrowed));
    // Another scan footer of the file is narrowed on its own, not served the first one's.
    let other = Arc::new((*body).clone());
    let from_other = reader
        .with_typed_paths_only(&other, &paths)
        .expect("narrowed from another footer");
    assert!(!Arc::ptr_eq(&from_other, &narrowed));
    assert_eq!(typed_columns(&from_other), 1);
    // A scan whose paths are not known reads every typed column.
    let every = reader.with_typed_paths(Arc::clone(&body));
    assert_eq!(typed_columns(&every), 3);
    // The typed file's page index, decoded for the one column picked, is the one decoded for
    // every column: the same pages at the same places, and the same bounds.
    let narrowed_name = narrowed
        .file_metadata()
        .schema_descr()
        .column(body.file_metadata().schema_descr().num_columns())
        .name()
        .to_string();
    let of_b = |footer: &parquet::file::metadata::ParquetMetaData| {
        let leaves = footer.file_metadata().schema_descr();
        let at = (0..leaves.num_columns())
            .find(|&i| leaves.column(i).name() == narrowed_name)
            .expect("the column of .b");
        let index = footer.page_index().expect("a page index");
        let groups = 0..footer.num_row_groups();
        let offsets: Vec<_> = groups
            .clone()
            .map(|g| {
                index
                    .offset_index(g, at)
                    .expect("an offset index")
                    .page_locations()
                    .to_vec()
            })
            .collect();
        let bounds: Vec<_> = groups
            .map(|g| format!("{:?}", index.column_index(g, at).expect("a column index")))
            .collect();
        (offsets, bounds)
    };
    let (offsets, bounds) = of_b(&narrowed);
    assert!(offsets.iter().all(|pages| !pages.is_empty()));
    assert_eq!((offsets, bounds), of_b(&every));
    // A reader keeping only metadata lets them go.
    assert_eq!(reader.without_query_data().query_data_bytes(), 0);
}

#[test]
fn overflowed_paths_hold_the_functions_values() {
    let mut rng = StdRng::seed_from_u64(0x6f76_6572);
    let docs: Vec<Option<String>> = (0..5_000).map(|_| document(&mut rng, false)).collect();
    let built = build_listing(&docs, &[1, 4_100, 899], 2, 10_000).expect("a region");
    check_built(&built, &docs, true);
    assert_eq!(built.typed.len(), 2);
    let overflowed = built
        .entries
        .iter()
        .filter(|e| e.overflow.is_some())
        .count();
    assert!(overflowed >= 3, "{overflowed} paths overflowed");
    let totals = built.directory.column(FIELD_ID).expect("totals");
    assert!(!totals.listing_partial);
}

#[test]
fn overflowed_paths_stay_exact_on_rows_that_stop_parsing() {
    let mut rng = StdRng::seed_from_u64(0x6f62_726b);
    let docs: Vec<Option<String>> = (0..4_000).map(|_| document(&mut rng, true)).collect();
    // `check` holds an overflowed path's slice and statistics to the
    // functions' on every row, broken ones included.
    let built = check(&docs, &[4_000], 1, false);
    assert!(built.entries.iter().any(|e| e.overflow.is_some()));
}

/// Documents with a few keys on every row and a map keyed by one of
/// `ids` ids.
fn keyed_docs(rows: usize, ids: usize) -> Vec<Option<String>> {
    (0..rows)
        .map(|i| {
            Some(format!(
                r#"{{"n":{i},"tag":"t{}","by_id":{{"id{}":{}}}}}"#,
                i % 3,
                i % ids,
                i % 7
            ))
        })
        .collect()
}

#[test]
fn a_listing_past_its_bound_keeps_the_most_present_paths_and_says_so() {
    let docs = keyed_docs(3_000, 500);
    let built = build_listing(&docs, &[3_000], 2, 6).expect("a region");
    let totals = built.directory.column(FIELD_ID).expect("totals");
    assert!(totals.listing_partial);
    assert!(!totals.absence_is_exact());
    assert_eq!(built.entries.len(), 6);
    for path in [".n", ".tag", ".by_id"] {
        built.entry(path);
    }
    check_built(&built, &docs, true);
    // Under the bound, the same documents list every path.
    let built = build_listing(&docs, &[3_000], 2, 1_000).expect("a region");
    let totals = built.directory.column(FIELD_ID).expect("totals");
    assert!(!totals.listing_partial);
    assert!(totals.absence_is_exact());
    assert_eq!(built.entries.len(), 503);
    check_built(&built, &docs, true);
}

#[test]
fn a_path_common_once_it_appears_is_typed_after_many_rare_keys() {
    // The first rows each hold a key no other row holds, far more than the
    // listing keeps; the common path only appears after them.
    const RARE: usize = 2_000;
    const COMMON: usize = 1_000;
    let docs: Vec<Option<String>> = (0..RARE)
        .map(|i| Some(format!(r#"{{"by_id":{{"id{i}":{i}}}}}"#)))
        .chain((0..COMMON).map(|i| Some(format!(r#"{{"late":{i},"by_id":{{"id{i}":1}}}}"#))))
        .collect();
    let built = build_listing(&docs, &[RARE + COMMON], 2, 32).expect("a region");
    let totals = built.directory.column(FIELD_ID).expect("totals");
    assert!(totals.listing_partial);
    let late = built.entry(".late");
    assert_eq!(late.typed.map(|(kind, _)| kind), Some(Kind::Int));
    // Counted again over every row, though pass 1 met it after letting
    // paths go.
    assert_eq!(late.rows_present, COMMON as u64);
    assert_eq!(late.types.integers, COMMON as u64);
    assert_eq!(
        late.text,
        TextCounts {
            rows: COMMON as u64,
            words: COMMON as u64
        }
    );
    check_built(&built, &docs, true);
}

#[test]
fn a_region_lists_no_more_than_its_bound_whatever_the_keys() {
    let docs = keyed_docs(20_000, 20_000);
    let built = build_listing(&docs, &[20_000], 4, 64).expect("a region");
    assert_eq!(built.entries.len(), 64);
    assert!(
        built
            .directory
            .column(FIELD_ID)
            .expect("totals")
            .listing_partial
    );
    check_built(&built, &docs, true);
}

/// `bytes`, a region of this version with no overflow column and a
/// directory of `directory_length` bytes, as version 2 wrote it, and the
/// length of that directory.
fn as_version_2(bytes: &[u8], directory_length: usize) -> (Vec<u8>, usize) {
    let u32_at = |at: usize| u32_le_at(bytes, at).expect("in the header");
    let u64_at = |at: usize| u64_le_at(bytes, at).expect("in the header");
    assert_eq!(u64_at(56), 0, "an overflow column");
    let n_columns = u32_at(16) as usize;
    let n_blocks = u32_at(20) as usize;
    let shrink =
        (HEADER_BYTES - HEADER_BYTES_V1 + n_columns * (COLUMN_BYTES - COLUMN_BYTES_V1)) as u64;
    let mut dir = Vec::new();
    dir.extend_from_slice(&bytes[..8]);
    dir.extend_from_slice(&VERSION_2.to_le_bytes());
    dir.extend_from_slice(&bytes[12..24]);
    let typed_offset = u64_at(24);
    dir.extend_from_slice(&typed_offset.saturating_sub(shrink).to_le_bytes());
    dir.extend_from_slice(&bytes[32..48]);
    for c in 0..n_columns {
        let at = HEADER_BYTES + c * COLUMN_BYTES;
        dir.extend_from_slice(&bytes[at..at + COLUMN_BYTES_V1]);
    }
    let blocks_at = HEADER_BYTES + n_columns * COLUMN_BYTES;
    for b in 0..n_blocks {
        let at = blocks_at + b * BLOCK_BYTES;
        dir.extend_from_slice(&(u64_at(at) - shrink).to_le_bytes());
        dir.extend_from_slice(&bytes[at + 8..at + BLOCK_BYTES]);
    }
    dir.extend_from_slice(&bytes[blocks_at + n_blocks * BLOCK_BYTES..directory_length - CRC_BYTES]);
    let crc = crc32c(&dir);
    dir.extend_from_slice(&crc.to_le_bytes());
    let length = dir.len();
    dir.extend_from_slice(&bytes[directory_length..]);
    (dir, length)
}

/// Version 1 entries end at the functions' statistics: they count neither
/// a path's words nor its value types, and read with both empty.
#[test]
fn a_version_1_entry_reads_without_word_or_type_counts() {
    let mut rng = StdRng::seed_from_u64(0x7631_0001);
    let docs: Vec<Option<String>> = (0..500).map(|_| document(&mut rng, false)).collect();
    let built = check(&docs, &[500], 1_024, true);
    let mut block = Vec::new();
    let mut previous = Vec::new();
    for entry in &built.entries {
        let mut bytes = Vec::new();
        push_entry(&mut bytes, &previous, entry);
        let mut counts = Vec::new();
        for n in [
            entry.text.rows,
            entry.text.words,
            entry.types.integers,
            entry.types.floats,
            entry.types.bools,
            entry.types.strings,
            entry.types.arrays,
        ] {
            push_u64_varint(&mut counts, n);
        }
        assert!(bytes.ends_with(&counts));
        bytes.truncate(bytes.len() - counts.len());
        block.extend_from_slice(&bytes);
        previous = key(entry.field_id, &entry.path);
    }
    let old = decode_block(&block, built.entries.len() as u32, VERSION_1).expect("decodes");
    let without_counts: Vec<PathEntry> = built
        .entries
        .iter()
        .cloned()
        .map(|entry| PathEntry {
            text: TextCounts::default(),
            types: ValueTypes::default(),
            ..entry
        })
        .collect();
    assert_eq!(old, without_counts);
    assert!(built.entries.iter().any(|e| e.text.words > 0));
    // A version-1 or version-2 entry never names an overflow slice.
    let overflowed = PathEntry {
        typed: None,
        overflow: Some((Kind::Int, 0..1)),
        ..built.entries[0].clone()
    };
    let mut bytes = Vec::new();
    push_entry(&mut bytes, &[], &overflowed);
    assert!(decode_block(&bytes, 1, VERSION_2).is_err());
}

#[test]
fn a_version_2_region_reads_as_it_was_written() {
    let mut rng = StdRng::seed_from_u64(0x7631_7631);
    let docs: Vec<Option<String>> = (0..2_000).map(|_| document(&mut rng, false)).collect();
    let built = check(&docs, &[700, 1_300], 1_024, true);
    assert!(built.directory.overflow.is_none());
    let (v2, v2_length) = as_version_2(&built.bytes, built.directory_length);
    let old = Built::decode(&v2, v2_length);
    assert_eq!(old.entries, built.entries);
    assert_eq!(old.typed.len(), built.typed.len());
    let totals = old.directory.column(FIELD_ID).expect("totals");
    assert!(!totals.listing_partial);
    check_built(&old, &docs, true);
}
