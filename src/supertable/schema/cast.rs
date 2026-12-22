// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! The one cast a column goes through when a file holds it in a type other
//! than the table's.
//!
//! A column's type can change after files were written in the old one.
//! Until compaction rewrites such a file, every read of it casts the
//! column on the way out, and compaction casts it once more as it rewrites
//! the file. Both go through this kernel with the same options, so a row
//! reads the same value before and after its file is rewritten: a value
//! that does not cast is null on both sides, never an error on one.

use std::sync::Arc;

use arrow::{
    compute::{CastOptions, cast_with_options, nullif},
    util::display::FormatOptions,
};
use arrow_array::{Array, ArrayRef, BooleanArray, cast::AsArray};
use arrow_schema::{ArrowError, DataType};

/// The options every type conversion in the engine uses: a value that
/// cannot be represented in the target type becomes null.
pub const CAST_OPTIONS: CastOptions<'static> = CastOptions {
    safe: true,
    format_options: FormatOptions::new(),
};

/// `array` in type `to`, under [`CAST_OPTIONS`]. Text cast to a number is
/// read as written: a value with whitespace around it is not a number.
pub fn cast_column(array: &ArrayRef, to: &DataType) -> Result<ArrayRef, ArrowError> {
    if to.is_integer() || to.is_floating() {
        let unpadded = without_padded_text(array)?;
        return cast_with_options(&unpadded, to, &CAST_OPTIONS);
    }
    cast_with_options(array, to, &CAST_OPTIONS)
}

/// `array` with each text value that starts or ends in ASCII whitespace made
/// null; any other array as it is. Arrow's number parsers trim that
/// whitespace from its release 59 on, and earlier ones read such a value as
/// no number. Files compacted before then hold it as null, so a file not
/// rewritten yet must read it as null too.
fn without_padded_text(array: &ArrayRef) -> Result<ArrayRef, ArrowError> {
    let padded: BooleanArray = match array.data_type() {
        DataType::Utf8 => array.as_string::<i32>().iter().map(is_padded).collect(),
        DataType::LargeUtf8 => array.as_string::<i64>().iter().map(is_padded).collect(),
        DataType::Utf8View => array.as_string_view().iter().map(is_padded).collect(),
        _ => return Ok(Arc::clone(array)),
    };
    if padded.true_count() == 0 {
        return Ok(Arc::clone(array));
    }
    nullif(array.as_ref(), &padded)
}

/// Whether `value` starts or ends in ASCII whitespace.
fn is_padded(value: Option<&str>) -> Option<bool> {
    let bytes = value.unwrap_or_default().as_bytes();
    Some(
        bytes.first().is_some_and(u8::is_ascii_whitespace)
            || bytes.last().is_some_and(u8::is_ascii_whitespace),
    )
}

#[cfg(test)]
mod tests {
    use arrow_array::{Float64Array, Int32Array, Int64Array, LargeStringArray};

    use super::*;

    #[test]
    fn a_value_that_does_not_cast_becomes_null_not_an_error() {
        let strings: ArrayRef = Arc::new(LargeStringArray::from(vec![
            Some("5"),
            Some("5.0"),
            Some(" 5"),
            Some(""),
            Some("99999999999999999999"),
            None,
        ]));
        let ints = cast_column(&strings, &DataType::Int64).expect("cast");
        let ints = ints.as_any().downcast_ref::<Int64Array>().expect("i64");
        assert_eq!(ints.value(0), 5);
        assert!(ints.is_null(1), "a float literal is not an integer");
        assert!(ints.is_null(2), "no trimming");
        assert!(ints.is_null(3));
        assert!(ints.is_null(4), "overflow is null");
        assert!(ints.is_null(5));
    }

    #[test]
    fn padded_text_is_no_number_of_either_kind() {
        let strings: ArrayRef = Arc::new(LargeStringArray::from(vec![
            Some("5"),
            Some(" 5"),
            Some("5 "),
            Some("\t1.5"),
            Some("1.5"),
        ]));
        let ints = cast_column(&strings, &DataType::Int32).expect("cast");
        let ints = ints.as_any().downcast_ref::<Int32Array>().expect("i32");
        assert_eq!(ints.value(0), 5);
        assert!(ints.is_null(1) && ints.is_null(2) && ints.is_null(3) && ints.is_null(4));
        let floats = cast_column(&strings, &DataType::Float64).expect("cast");
        let floats = floats.as_any().downcast_ref::<Float64Array>().expect("f64");
        assert_eq!((floats.value(0), floats.value(4)), (5.0, 1.5));
        assert!(floats.is_null(1) && floats.is_null(2) && floats.is_null(3));
    }

    #[test]
    fn a_narrowing_cast_nulls_what_does_not_fit() {
        let wide: ArrayRef = Arc::new(Int64Array::from(vec![1, i64::from(i32::MAX) + 1]));
        let narrow = cast_column(&wide, &DataType::Int32).expect("cast");
        let narrow = narrow.as_any().downcast_ref::<Int32Array>().expect("i32");
        assert_eq!(narrow.value(0), 1);
        assert!(narrow.is_null(1));
    }
}
