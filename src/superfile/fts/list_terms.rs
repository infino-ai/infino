// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! A full-text index over a list of strings.
//!
//! A list column (`List` or `LargeList` of `Utf8`, `LargeUtf8` or
//! `Utf8View`) takes a full-text index under the `keyword` analyzer only,
//! without positions. Each element is one term of its row, byte for byte,
//! the way a `keyword` string column indexes its whole value: the row stays
//! the document, so a match on any element matches the row and returns its
//! `_id`. A repeated element is one term of the row; a null list, an empty
//! list and a null element add nothing.
//!
//! Elements are not tokenized because the lists this is for hold codes,
//! ids and labels, where a lookup is an exact element match
//! (`array_has(column, 'US')`). Positions are refused because elements
//! have no word order to search by.

use arrow_array::{Array, ArrayAccessor, GenericListArray, OffsetSizeTrait, cast::AsArray};
use arrow_schema::DataType;

use super::analysis::Analyzer;

/// Whether `data_type` is a list of strings: what a `keyword` index takes
/// element by element.
pub(crate) fn is_string_list(data_type: &DataType) -> bool {
    match data_type {
        DataType::List(item) | DataType::LargeList(item) => matches!(
            item.data_type(),
            DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View
        ),
        _ => false,
    }
}

/// Why a full-text index with `analyzer`, and with `positions` when it is
/// set, cannot index a list of strings; `None` when it can. Only `keyword`
/// keeps an element whole, and elements have no word order to record.
pub(crate) fn list_index_refusal(analyzer: Analyzer, positions: bool) -> Option<String> {
    if analyzer != Analyzer::Keyword {
        return Some(format!(
            "a list of strings takes only the `keyword` analyzer, which keeps each \
             element as one term, not `{}`",
            analyzer.as_str()
        ));
    }
    positions
        .then(|| "a list of strings takes no positions: its elements have no word order".to_owned())
}

/// Calls `each(row, element)` for every element of `array`, a list of
/// strings, in row order and, within a row, in list order: nothing for a
/// null list, an empty list or a null element. `false` when `array` is not
/// a list of strings, and nothing is called.
pub(crate) fn each_list_element<'a>(
    array: &'a dyn Array,
    mut each: impl FnMut(usize, &'a str),
) -> bool {
    match array.data_type() {
        DataType::List(_) => each_of(array.as_list::<i32>(), &mut each),
        DataType::LargeList(_) => each_of(array.as_list::<i64>(), &mut each),
        _ => false,
    }
}

/// [`each_list_element`] over one list layout, dispatched on its strings'.
fn each_of<'a, O: OffsetSizeTrait>(
    list: &'a GenericListArray<O>,
    each: &mut impl FnMut(usize, &'a str),
) -> bool {
    let values = list.values();
    match values.data_type() {
        DataType::Utf8 => each_row(list, values.as_string::<i32>(), each),
        DataType::LargeUtf8 => each_row(list, values.as_string::<i64>(), each),
        DataType::Utf8View => each_row(list, values.as_string_view(), each),
        _ => return false,
    }
    true
}

/// [`each_list_element`] over one list layout and one string layout.
fn each_row<'a, O: OffsetSizeTrait, V: ArrayAccessor<Item = &'a str>>(
    list: &'a GenericListArray<O>,
    values: V,
    each: &mut impl FnMut(usize, &'a str),
) {
    let offsets = list.value_offsets();
    for row in 0..list.len() {
        if list.is_null(row) {
            continue;
        }
        for at in offsets[row].as_usize()..offsets[row + 1].as_usize() {
            if !values.is_null(at) {
                each(row, values.value(at));
            }
        }
    }
}

/// The longest element of `array`, a list of strings, in bytes; `None`
/// when it holds none or is not a list of strings.
pub(crate) fn longest_element(array: &dyn Array) -> Option<usize> {
    let mut longest = None;
    each_list_element(array, |_, element| {
        longest = longest.max(Some(element.len()));
    });
    longest
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow::buffer::OffsetBuffer;
    use arrow_array::{
        LargeListArray, LargeStringArray, ListArray, StringViewArray,
        builder::{Int64Builder, LargeStringBuilder, ListBuilder, StringBuilder},
    };
    use arrow_schema::Field;

    use super::*;

    /// Every element `each_list_element` calls with, as `(row, element)`.
    fn elements(array: &dyn Array) -> Vec<(usize, String)> {
        let mut out = Vec::new();
        assert!(each_list_element(array, |row, element| {
            out.push((row, element.to_owned()));
        }));
        out
    }

    /// Rows `[a, b]`, null, `[]`, `[c, null, c]` in a `List(Utf8)`.
    fn utf8_list() -> ListArray {
        let mut builder = ListBuilder::new(StringBuilder::new());
        builder.values().append_value("a");
        builder.values().append_value("b");
        builder.append(true);
        builder.append(false);
        builder.append(true);
        builder.values().append_value("c");
        builder.values().append_null();
        builder.values().append_value("c");
        builder.append(true);
        builder.finish()
    }

    /// Nulls, empty lists and null elements add nothing; a repeated element
    /// is called each time, in list order, under its own row.
    #[test]
    fn elements_come_in_row_order_and_skip_every_null() {
        let expected: Vec<(usize, String)> = [(0, "a"), (0, "b"), (3, "c"), (3, "c")]
            .into_iter()
            .map(|(row, element)| (row, element.to_owned()))
            .collect();
        assert_eq!(elements(&utf8_list()), expected);
    }

    /// A slice reads only its own rows, renumbered from zero: a commit's
    /// lanes index slices of one batch.
    #[test]
    fn a_slice_reads_its_own_rows() {
        let list = utf8_list();
        assert_eq!(
            elements(&list.slice(3, 1)),
            vec![(0, "c".to_owned()), (0, "c".to_owned())]
        );
        assert!(elements(&list.slice(1, 2)).is_empty());
    }

    /// Every list layout and every string layout reads the same.
    #[test]
    fn every_list_and_string_layout_reads_the_same() {
        let mut large = ListBuilder::new(LargeStringBuilder::new());
        large.values().append_value("x");
        large.values().append_value("y");
        large.append(true);
        let large = large.finish();
        let views = Arc::new(StringViewArray::from(vec!["x", "y"]));
        let view_list = ListArray::new(
            Arc::new(Field::new("item", DataType::Utf8View, true)),
            OffsetBuffer::from_lengths([2]),
            views,
            None,
        );
        let mut long_offsets = LargeStringBuilder::new();
        long_offsets.append_value("x");
        long_offsets.append_value("y");
        let large_list = LargeListArray::new(
            Arc::new(Field::new("item", DataType::LargeUtf8, true)),
            OffsetBuffer::from_lengths([2]),
            Arc::new(long_offsets.finish()),
            None,
        );
        let expected = vec![(0, "x".to_owned()), (0, "y".to_owned())];
        for array in [&large as &dyn Array, &view_list, &large_list] {
            assert!(is_string_list(array.data_type()), "{}", array.data_type());
            assert_eq!(elements(array), expected, "{}", array.data_type());
        }
    }

    /// Anything else is no list of strings, and nothing is called.
    #[test]
    fn anything_else_is_not_a_list_of_strings() {
        let strings = LargeStringArray::from(vec!["a"]);
        assert!(!is_string_list(strings.data_type()));
        assert!(!each_list_element(&strings, |_, _| panic!("called")));
        let mut ints = ListBuilder::new(Int64Builder::new());
        ints.values().append_value(1);
        ints.append(true);
        let ints = ints.finish();
        assert!(!is_string_list(ints.data_type()));
        assert!(!each_list_element(&ints, |_, _| panic!("called")));
    }

    /// Only `keyword` without positions indexes a list.
    #[test]
    fn only_keyword_without_positions_indexes_a_list() {
        assert_eq!(list_index_refusal(Analyzer::Keyword, false), None);
        assert!(list_index_refusal(Analyzer::Keyword, true).is_some());
        for analyzer in [
            Analyzer::Standard,
            Analyzer::Pattern,
            Analyzer::SplitByNonAlpha,
        ] {
            assert!(
                list_index_refusal(analyzer, false).is_some(),
                "{analyzer:?}"
            );
        }
    }

    /// The longest element counts bytes, over every row.
    #[test]
    fn the_longest_element_counts_bytes() {
        let mut builder = ListBuilder::new(StringBuilder::new());
        builder.values().append_value("ab");
        builder.append(true);
        builder.values().append_value("éé");
        builder.append(true);
        assert_eq!(longest_element(&builder.finish()), Some(4));
        let mut empty = ListBuilder::new(StringBuilder::new());
        empty.append(true);
        assert_eq!(longest_element(&empty.finish()), None);
    }
}
