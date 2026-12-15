// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! A string array of any of arrow's three string types, read by position.

use arrow_array::{Array, LargeStringArray, StringArray, StringViewArray, cast::AsArray};
use arrow_schema::DataType;

/// An array of `Utf8`, `LargeUtf8` or `Utf8View` values, so a caller reads
/// strings by position without matching on the type itself.
#[derive(Clone, Copy)]
pub(crate) enum Strings<'a> {
    Utf8(&'a StringArray),
    LargeUtf8(&'a LargeStringArray),
    Utf8View(&'a StringViewArray),
}

impl<'a> Strings<'a> {
    /// `array` read as strings; `None` when it holds another type.
    pub(crate) fn of(array: &'a dyn Array) -> Option<Self> {
        Some(match array.data_type() {
            DataType::Utf8 => Self::Utf8(array.as_string::<i32>()),
            DataType::LargeUtf8 => Self::LargeUtf8(array.as_string::<i64>()),
            DataType::Utf8View => Self::Utf8View(array.as_string_view()),
            _ => return None,
        })
    }

    /// The string at `at`; `None` when it is null.
    pub(crate) fn get(self, at: usize) -> Option<&'a str> {
        match self {
            Self::Utf8(strings) => strings.is_valid(at).then(|| strings.value(at)),
            Self::LargeUtf8(strings) => strings.is_valid(at).then(|| strings.value(at)),
            Self::Utf8View(strings) => strings.is_valid(at).then(|| strings.value(at)),
        }
    }
}

#[cfg(test)]
mod tests {
    use arrow_array::Int32Array;

    use super::*;

    #[test]
    fn each_string_type_reads_the_same_and_another_type_is_none() {
        let values = [Some("a"), None, Some("")];
        let arrays: [&dyn Array; 3] = [
            &StringArray::from(values.to_vec()),
            &LargeStringArray::from(values.to_vec()),
            &StringViewArray::from(values.to_vec()),
        ];
        for array in arrays {
            let strings = Strings::of(array).expect("a string array");
            let read: Vec<Option<&str>> = (0..array.len()).map(|at| strings.get(at)).collect();
            assert_eq!(read, values, "{}", array.data_type());
        }
        assert!(Strings::of(&Int32Array::from(vec![1])).is_none());
    }
}
