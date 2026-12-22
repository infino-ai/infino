// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! How a superfile's built typed file answers the paths it does not type.

use arrow_array::{Int64Array, StringArray, cast::AsArray, types::Int64Type};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

use super::*;
use crate::superfile::json_paths::{IntBounds, Stats, StrBounds, TextCounts, ValueTypes};

fn totals(irregular_rows: u64, listing_partial: bool) -> ColumnTotals {
    ColumnTotals {
        field_id: 3,
        paths: 10,
        typed: 2,
        rows: 100,
        irregular_rows,
        listing_partial,
    }
}

fn entry(typed: Option<(Kind, u32)>, overflow: Option<(Kind, Range<u64>)>) -> PathEntry {
    PathEntry {
        field_id: 3,
        path: ".a".into(),
        rows_present: 5,
        text: TextCounts::default(),
        types: ValueTypes::default(),
        typed,
        overflow,
        int: Stats {
            answer: Answer::Column,
            nonnull: 5,
            bounds: Some(IntBounds {
                min: 1,
                max: 9,
                sum: Some(20),
            }),
        },
        float: Stats {
            answer: Answer::Cast,
            nonnull: 5,
            bounds: None,
        },
        bool: Stats {
            answer: Answer::Null,
            nonnull: 0,
            bounds: None,
        },
        str: Stats {
            answer: Answer::Parse,
            nonnull: 1,
            bounds: Some(StrBounds {
                min: "1".into(),
                min_exact: true,
                max: "1".into(),
                max_exact: true,
            }),
        },
    }
}

#[test]
fn a_path_missing_from_a_whole_regular_listing_reads_null() {
    assert_eq!(
        plan(None, &totals(0, false), ".zz"),
        Some(Planned::Answers([Answer::Null; 4]))
    );
    // Past the listing bound, behind irregular rows, or through an array,
    // absence says nothing.
    assert_eq!(plan(None, &totals(0, true), ".zz"), None);
    assert_eq!(plan(None, &totals(1, false), ".zz"), None);
    assert_eq!(plan(None, &totals(0, false), ".k[0]"), None);
}

#[test]
fn an_overflowed_path_reads_its_slice_and_a_typed_one_is_left_alone() {
    let overflowed = entry(None, Some((Kind::Int, 4..9)));
    assert_eq!(
        plan(Some(&overflowed), &totals(0, false), ".a"),
        Some(Planned::Values {
            kind: Kind::Int,
            slice: 4..9,
            answers: [Answer::Column, Answer::Cast, Answer::Null, Answer::Parse],
        })
    );
    let typed = entry(Some((Kind::Int, 0)), None);
    assert_eq!(plan(Some(&typed), &totals(0, false), ".a"), None);
}

#[test]
fn a_listed_path_with_no_values_stored_answers_only_its_nulls() {
    let mut text = entry(None, None);
    (text.int.answer, text.float.answer) = (Answer::Parse, Answer::Parse);
    assert_eq!(
        plan(Some(&text), &totals(3, true), ".a"),
        Some(Planned::Answers([
            Answer::Parse,
            Answer::Parse,
            Answer::Null,
            Answer::Parse
        ]))
    );
    text.bool.answer = Answer::Parse;
    assert_eq!(plan(Some(&text), &totals(0, false), ".a"), None);
}

#[test]
fn a_column_puts_each_value_on_its_row_a_row_group_at_a_time_and_refuses_disorder() {
    let values: ArrayRef = Arc::new(Int64Array::from(vec![10, 20, 30]));
    let column = VirtualColumn::entries(UInt32Array::from(vec![1, 4, 5]), Arc::clone(&values), 7)
        .expect("in order");
    let ints = |range: Range<usize>| {
        column
            .group(range)
            .expect("a group")
            .as_primitive::<Int64Type>()
            .iter()
            .collect::<Vec<_>>()
    };
    assert_eq!(ints(0..3), vec![None, Some(10), None]);
    assert_eq!(ints(3..7), vec![None, Some(20), Some(30), None]);
    assert_eq!(ints(0..0), Vec::<Option<i64>>::new());
    let disordered = UInt32Array::from(vec![4, 1, 5]);
    assert!(VirtualColumn::entries(disordered, Arc::clone(&values), 7).is_none());
    let repeated = UInt32Array::from(vec![1, 4, 4]);
    assert!(VirtualColumn::entries(repeated, Arc::clone(&values), 7).is_none());
    let past = UInt32Array::from(vec![1, 4, 7]);
    assert!(VirtualColumn::entries(past, values, 7).is_none());
}

#[test]
fn a_built_file_has_the_body_row_groups_and_serves_its_bytes() {
    let route = |path: &str| Route {
        field_id: 3,
        path: path.into(),
        answers: [Answer::Parse, Answer::Parse, Answer::Null, Answer::Column],
    };
    let held: Vec<u32> = (0..10).filter(|i| i % 3 == 0).collect();
    let strings: ArrayRef = Arc::new(StringArray::from(
        held.iter().map(|i| format!("v{i}")).collect::<Vec<_>>(),
    ));
    let strings = VirtualColumn::entries(UInt32Array::from(held), strings, 10).expect("in order");
    let built = VirtualPaths::build(
        &[4, 0, 6],
        vec![(route(".a"), strings), (route(".b"), VirtualColumn::Null)],
        iter::once(3..9).collect(),
    )
    .expect("built");
    assert_eq!(built.read, Vec::from_iter(iter::once(3..9)));
    assert!(built.typed.routes(3, ".a"));
    assert!(built.typed.routes(3, ".b"));
    assert!(!built.typed.routes(4, ".a"));
    let len = built.bytes.len() as u64;
    assert_eq!(
        built.range(&(VIRTUAL_BASE..VIRTUAL_BASE + 4)),
        Some(Bytes::from_static(b"PAR1"))
    );
    assert!(
        built
            .range(&(VIRTUAL_BASE..VIRTUAL_BASE + len + 1))
            .is_none()
    );
    assert!(built.range(&(0..4)).is_none());
    // Each value on its row, in the body's non-empty row groups.
    let builder = ParquetRecordBatchReaderBuilder::try_new(built.bytes.clone()).expect("a file");
    assert_eq!(
        builder
            .metadata()
            .row_groups()
            .iter()
            .map(|group| group.num_rows())
            .collect::<Vec<_>>(),
        vec![4, 6]
    );
    let batches: Vec<RecordBatch> = builder
        .build()
        .expect("a reader")
        .map(|batch| batch.expect("a batch"))
        .collect();
    let strings: Vec<Option<String>> = batches
        .iter()
        .flat_map(|batch| {
            batch
                .column(0)
                .as_string::<i32>()
                .iter()
                .map(|s| s.map(str::to_owned))
                .collect::<Vec<_>>()
        })
        .collect();
    assert_eq!(
        strings,
        (0..10)
            .map(|i| (i % 3 == 0).then(|| format!("v{i}")))
            .collect::<Vec<_>>()
    );
    assert!(
        batches
            .iter()
            .all(|batch| batch.column(1).null_count() == batch.num_rows())
    );
}
