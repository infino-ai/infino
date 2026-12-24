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
//!
//! A file compacted by an engine on Arrow before release 59 keeps what that
//! cast gave it: Arrow then read text with whitespace around a number or a
//! date as no value at all, and an empty text as a decimal zero, where it now
//! trims the whitespace and reads the empty text as null.

use arrow::{
    compute::{CastOptions, cast_with_options},
    util::display::FormatOptions,
};
use arrow_array::ArrayRef;
use arrow_schema::{ArrowError, DataType};

/// The options every type conversion in the engine uses: a value that
/// cannot be represented in the target type becomes null.
pub const CAST_OPTIONS: CastOptions<'static> = CastOptions {
    safe: true,
    format_options: FormatOptions::new(),
};

/// `array` in type `to`, under [`CAST_OPTIONS`]: Arrow's cast, as SQL's
/// `CAST` and every read of a file not rewritten yet apply it. Text cast to
/// a number or a date has the ASCII whitespace around it trimmed first.
pub fn cast_column(array: &ArrayRef, to: &DataType) -> Result<ArrayRef, ArrowError> {
    cast_with_options(array, to, &CAST_OPTIONS)
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow_array::{Array, Date32Array, Float64Array, Int32Array, Int64Array, LargeStringArray};

    use super::*;

    /// A decimal type to cast to.
    const DECIMAL_PRECISION: u8 = 10;
    const DECIMAL_SCALE: i8 = 2;
    /// Days from 1970-01-01 to 2024-01-02.
    const DAYS_TO_2024_01_02: i32 = 19_724;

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
        assert_eq!(ints.value(2), 5, "the whitespace is trimmed");
        assert!(ints.is_null(3));
        assert!(ints.is_null(4), "overflow is null");
        assert!(ints.is_null(5));
    }

    #[test]
    fn text_with_whitespace_around_it_casts_to_its_number() {
        let strings: ArrayRef = Arc::new(LargeStringArray::from(vec![
            Some("5"),
            Some(" 5"),
            Some("5 "),
            Some("\t1.5"),
            Some("1.5"),
        ]));
        let ints = cast_column(&strings, &DataType::Int32).expect("cast");
        let ints = ints.as_any().downcast_ref::<Int32Array>().expect("i32");
        assert_eq!((ints.value(0), ints.value(1), ints.value(2)), (5, 5, 5));
        assert!(ints.is_null(3) && ints.is_null(4), "a float is no integer");
        let floats = cast_column(&strings, &DataType::Float64).expect("cast");
        let floats = floats.as_any().downcast_ref::<Float64Array>().expect("f64");
        assert_eq!(
            (0..5).map(|i| floats.value(i)).collect::<Vec<_>>(),
            [5.0, 5.0, 5.0, 1.5, 1.5]
        );
    }

    #[test]
    fn empty_text_is_no_decimal_and_padded_text_a_date() {
        let strings: ArrayRef =
            Arc::new(LargeStringArray::from(vec![Some(""), Some(" 2024-01-02 ")]));
        let decimals = cast_column(
            &strings,
            &DataType::Decimal128(DECIMAL_PRECISION, DECIMAL_SCALE),
        )
        .expect("cast");
        assert!(decimals.is_null(0), "empty text is no decimal");
        let dates = cast_column(&strings, &DataType::Date32).expect("cast");
        let dates = dates
            .as_any()
            .downcast_ref::<Date32Array>()
            .expect("date32");
        assert!(dates.is_null(0));
        assert_eq!(dates.value(1), DAYS_TO_2024_01_02);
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
