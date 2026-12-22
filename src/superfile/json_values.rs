// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! What each JSON function reads from one value of a document.
//!
//! `json_get_int`, `json_get_float`, `json_get_bool` and `json_get_str` each
//! read a value as one type, and read null where the value is not of it.
//! This module is the one place those conversions are written: the engine's
//! own `json_get_int` and `json_get_float` read through it, and so does the
//! superfile writer that stores each path's values typed, so a stored value
//! is the function's value by construction. `json_get_bool` and
//! `json_get_str` are the DataFusion JSON extension's; [`read_bool`] and
//! [`read_str`] mirror them, and a differential test holds them to it.
//!
//! | value | int | float | bool | str |
//! | --- | --- | --- | --- | --- |
//! | integer literal | itself, if it fits in `i64` | itself | null | null |
//! | other number | null | itself | null | null |
//! | string | parsed as `i64` | parsed as `f64` | `"true"`, `"false"` | itself |
//! | `true`, `false` | null | null | itself | null |
//! | null, object, array | null | null | null | null |

use std::collections::HashSet;

use jiter::{Jiter, NumberAny, NumberInt, Peek};

use crate::superfile::fts::json_path::{JsonNode, MAX_DEPTH};

/// Reads the value at the JSON parser's position, given what it peeked.
pub(crate) type ReadValue<N> = fn(&mut Jiter<'_>, Peek) -> Option<N>;

/// An `i64`: an integer that fits, or a string that parses as one.
pub(crate) fn read_int(jiter: &mut Jiter<'_>, peek: Peek) -> Option<i64> {
    match peek {
        Peek::String => int_of_str(jiter.known_str().ok()?),
        // Every other peek, `Minus` included, starts a number.
        Peek::Null
        | Peek::True
        | Peek::False
        | Peek::Infinity
        | Peek::NaN
        | Peek::Array
        | Peek::Object => None,
        _ => match jiter.known_int(peek).ok()? {
            NumberInt::Int(value) => Some(value),
            // The parser hands back a big integer for some values that fit.
            NumberInt::BigInt(value) => i64::try_from(value).ok(),
        },
    }
}

/// An `f64`: any number, or a string that parses as one.
pub(crate) fn read_float(jiter: &mut Jiter<'_>, peek: Peek) -> Option<f64> {
    match peek {
        Peek::String => float_of_str(jiter.known_str().ok()?),
        // Every other peek, `Minus` included, starts a number.
        Peek::Null
        | Peek::True
        | Peek::False
        | Peek::Infinity
        | Peek::NaN
        | Peek::Array
        | Peek::Object => None,
        _ => match jiter.known_number(peek).ok()? {
            NumberAny::Float(value) => Some(value),
            NumberAny::Int(value) => Some(value.into()),
        },
    }
}

/// A boolean: `true` or `false`, or a string that is one of them.
#[cfg(test)]
pub(crate) fn read_bool(jiter: &mut Jiter<'_>, peek: Peek) -> Option<bool> {
    match peek {
        Peek::True | Peek::False => jiter.known_bool(peek).ok(),
        Peek::String => bool_of_str(jiter.known_str().ok()?),
        _ => None,
    }
}

/// A string, unescaped.
#[cfg(test)]
pub(crate) fn read_str(jiter: &mut Jiter<'_>, peek: Peek) -> Option<String> {
    match peek {
        Peek::String => jiter.known_str().ok().map(str::to_owned),
        _ => None,
    }
}

/// A string as `json_get_int` reads it.
fn int_of_str(value: &str) -> Option<i64> {
    value.parse().ok()
}

/// A string as `json_get_float` reads it.
fn float_of_str(value: &str) -> Option<f64> {
    value.parse().ok()
}

/// A string as `json_get_bool` reads it.
fn bool_of_str(value: &str) -> Option<bool> {
    value.parse().ok()
}

/// What the four functions read from one value.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct Values<S> {
    pub(crate) int: Option<i64>,
    pub(crate) float: Option<f64>,
    pub(crate) bool: Option<bool>,
    pub(crate) str: Option<S>,
}

/// What the four functions read from the number written as `raw`.
fn number_values<S>(raw: &[u8]) -> Values<S> {
    fn read<N>(raw: &[u8], read: ReadValue<N>) -> Option<N> {
        let mut jiter = Jiter::new(raw);
        let peek = jiter.peek().ok()?;
        read(&mut jiter, peek)
    }
    Values {
        int: read(raw, read_int),
        float: read(raw, read_float),
        bool: None,
        str: None,
    }
}

/// What the four functions read from `node`, as the document walk reports
/// it.
pub(crate) fn node_values<'a>(node: &JsonNode<'a>) -> Values<&'a str> {
    match *node {
        JsonNode::Number(raw) => number_values(raw),
        JsonNode::String { value, .. } => Values {
            int: int_of_str(value),
            float: float_of_str(value),
            bool: bool_of_str(value),
            str: Some(value),
        },
        JsonNode::Bool(value) => Values {
            bool: Some(value),
            ..Values::default()
        },
        JsonNode::Null | JsonNode::Object | JsonNode::Array => Values::default(),
    }
}

/// A JSON value's type, an integer that fits `i64` told apart from any
/// other number: the types a loader that gives each field a column of its
/// own types the field by.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ValueType {
    Integer,
    Float,
    Bool,
    String,
    Array,
    Object,
    Null,
}

/// The type of a number written as `raw`.
fn number_type(raw: &[u8]) -> ValueType {
    if number_values::<&str>(raw).int.is_some() {
        ValueType::Integer
    } else {
        ValueType::Float
    }
}

/// The type of a node the walk reports.
pub(crate) fn node_type(node: &JsonNode<'_>) -> ValueType {
    match *node {
        JsonNode::Object => ValueType::Object,
        JsonNode::Array => ValueType::Array,
        JsonNode::String { .. } => ValueType::String,
        JsonNode::Number(raw) => number_type(raw),
        JsonNode::Bool(_) => ValueType::Bool,
        JsonNode::Null => ValueType::Null,
    }
}

/// The type of the value at the JSON parser's position.
pub(crate) fn read_type(jiter: &mut Jiter<'_>, peek: Peek) -> Option<ValueType> {
    Some(match peek {
        Peek::String => ValueType::String,
        Peek::True | Peek::False => ValueType::Bool,
        Peek::Null => ValueType::Null,
        Peek::Array => ValueType::Array,
        Peek::Object => ValueType::Object,
        Peek::Infinity | Peek::NaN => ValueType::Float,
        _ => number_type(jiter.known_number_bytes(peek).ok()?),
    })
}

/// What the four functions read from the value at the JSON parser's
/// position.
pub(crate) fn read_values(jiter: &mut Jiter<'_>, peek: Peek) -> Option<Values<String>> {
    Some(match peek {
        Peek::String => {
            let value = jiter.known_str().ok()?;
            Values {
                int: int_of_str(value),
                float: float_of_str(value),
                bool: bool_of_str(value),
                str: Some(value.to_owned()),
            }
        }
        Peek::True | Peek::False => Values {
            bool: Some(jiter.known_bool(peek).ok()?),
            ..Values::default()
        },
        Peek::Null | Peek::Infinity | Peek::NaN | Peek::Array | Peek::Object => Values::default(),
        _ => number_values(jiter.known_number_bytes(peek).ok()?),
    })
}

/// One step of a path: an object key or an array position.
#[derive(Debug, Clone, Copy)]
pub(crate) enum Step<'a> {
    /// An object's key; on an array, the position it spells, if it spells
    /// one.
    Key(&'a str),
    /// A position from an array's start.
    Index(usize),
    /// A position from an array's end: `1` is the last element.
    FromEnd(usize),
    /// A null step, which no document has.
    Nowhere,
}

impl From<i64> for Step<'_> {
    fn from(index: i64) -> Self {
        match usize::try_from(index) {
            Ok(index) => Step::Index(index),
            Err(_) => usize::try_from(index.unsigned_abs()).map_or(Step::Nowhere, Step::FromEnd),
        }
    }
}

impl From<u64> for Step<'_> {
    fn from(index: u64) -> Self {
        usize::try_from(index).map_or(Step::Nowhere, Step::Index)
    }
}

/// The value at `steps` in `json`, as `read` reads it, or `None` where the
/// path is missing or `json` is not JSON. Of two equal keys in one object,
/// the first is read, and a key that reaches an array is the position it
/// spells, if it spells one, as the JSON functions read them.
pub(crate) fn find<N>(json: &str, steps: &[Step<'_>], read: ReadValue<N>) -> Option<N> {
    let mut jiter = Jiter::new(json.as_bytes());
    let mut peek = jiter.peek().ok()?;
    for step in steps {
        let step = match (*step, peek) {
            (Step::Key(key), Peek::Array) => Step::from(key.parse::<i64>().ok()?),
            (step, _) => step,
        };
        match (step, peek) {
            (Step::Key(key), Peek::Object) => {
                let mut next = jiter.known_object().ok()??;
                while next != key {
                    jiter.next_skip().ok()?;
                    next = jiter.next_key().ok()??;
                }
                peek = jiter.peek().ok()?;
            }
            (Step::Index(index), Peek::Array) => peek = array_step(&mut jiter, index)?,
            (Step::FromEnd(back), Peek::Array) => {
                let len = array_len(&mut jiter.clone())?;
                peek = array_step(&mut jiter, len.checked_sub(back)?)?;
            }
            _ => return None,
        }
    }
    read(&mut jiter, peek)
}

/// Step into the array at the parser's position, to element `index`.
fn array_step(jiter: &mut Jiter<'_>, index: usize) -> Option<Peek> {
    let mut item = jiter.known_array().ok()??;
    for _ in 0..index {
        jiter.known_skip(item).ok()?;
        item = jiter.array_step().ok()??;
    }
    Some(item)
}

/// The elements of the array at the parser's position, read past.
fn array_len(jiter: &mut Jiter<'_>) -> Option<usize> {
    let mut len = 0;
    let mut item = jiter.known_array().ok()?;
    while let Some(peek) = item {
        jiter.known_skip(peek).ok()?;
        len += 1;
        item = jiter.array_step().ok()?;
    }
    Some(len)
}

// ---------------------------------------------------------------------------
// A field's text
// ---------------------------------------------------------------------------

/// A field's value as one text: what a ranked search on a JSON field scores,
/// and what the field's word counts in a superfile's path dictionary count.
///
/// A field is a key path of a document, keys only. Its text is:
///
/// | value | text |
/// | --- | --- |
/// | string | the string, unescaped |
/// | number | the number as written |
/// | `true`, `false` | `true`, `false` |
/// | array of scalars | its items' texts, one to a line, nulls left out |
/// | array holding an array or an object | the array as written |
/// | null, object | none: an object's keys are fields of their own |
///
/// A document that is not well-formed JSON has no field texts at all, and of
/// two equal keys in one object only the first is read, as the JSON
/// functions read it. A field of more than [`MAX_DEPTH`] keys is past the
/// depth the path index reads, and is not a field.
fn read_field_text(jiter: &mut Jiter<'_>, peek: Peek) -> Result<Option<String>, ()> {
    Ok(match peek {
        Peek::Null => {
            jiter.known_null().map_err(drop)?;
            None
        }
        Peek::True | Peek::False => Some(jiter.known_bool(peek).map_err(drop)?.to_string()),
        Peek::String => Some(jiter.known_str().map_err(drop)?.to_owned()),
        Peek::Object => {
            jiter.known_skip(peek).map_err(drop)?;
            None
        }
        Peek::Array => {
            let start = jiter.current_index();
            let mut items: Vec<String> = Vec::new();
            let mut nested = false;
            let mut next = jiter.known_array().map_err(drop)?;
            while let Some(item) = next {
                match item {
                    Peek::Array | Peek::Object => {
                        nested = true;
                        jiter.known_skip(item).map_err(drop)?;
                    }
                    _ if nested => jiter.known_skip(item).map_err(drop)?,
                    Peek::Null => jiter.known_null().map_err(drop)?,
                    Peek::String => items.push(jiter.known_str().map_err(drop)?.to_owned()),
                    Peek::True | Peek::False => {
                        items.push(jiter.known_bool(item).map_err(drop)?.to_string())
                    }
                    _ => items.push(number_text(jiter, item)?),
                }
                next = jiter.array_step().map_err(drop)?;
            }
            if nested {
                Some(written(jiter, start)?)
            } else {
                Some(items.join("\n"))
            }
        }
        // Every other peek, a minus sign included, starts a number.
        _ => Some(number_text(jiter, peek)?),
    })
}

/// The text from `start` to the parser's position, as written.
fn written(jiter: &Jiter<'_>, start: usize) -> Result<String, ()> {
    std::str::from_utf8(jiter.slice_to_current(start))
        .map(str::to_owned)
        .map_err(drop)
}

/// The number at the parser's position, as written.
fn number_text(jiter: &mut Jiter<'_>, peek: Peek) -> Result<String, ()> {
    let start = jiter.current_index();
    jiter.known_skip(peek).map_err(drop)?;
    written(jiter, start)
}

/// Walk the members of the object the parser stands at, under `keys`, and
/// every object below them: `each` gets each field's keys and text. `want`
/// says whether a field under the given keys is wanted at all; a member
/// that leads to none is skipped unread, though still parsed.
fn walk_object(
    jiter: &mut Jiter<'_>,
    keys: &mut Vec<String>,
    want: &dyn Fn(&[String]) -> bool,
    each: &mut dyn FnMut(&[String], String),
) -> Result<(), ()> {
    let mut seen: HashSet<String> = HashSet::new();
    let mut key = jiter.known_object().map_err(drop)?.map(str::to_owned);
    while let Some(name) = key {
        let peek = jiter.peek().map_err(drop)?;
        let first = seen.insert(name.clone());
        keys.push(name);
        if !first || keys.len() > MAX_DEPTH || !want(keys.as_slice()) {
            jiter.known_skip(peek).map_err(drop)?;
        } else if peek == Peek::Object {
            walk_object(jiter, keys, want, each)?;
        } else if let Some(text) = read_field_text(jiter, peek)? {
            each(keys.as_slice(), text);
        }
        keys.pop();
        key = jiter.next_key().map_err(drop)?.map(str::to_owned);
    }
    Ok(())
}

/// Every field of `json` with its text ([`read_field_text`]), in document
/// order; `None` when `json` is not well-formed JSON. A document that is not
/// an object has no fields.
pub(crate) fn field_texts(json: &str) -> Option<Vec<(Vec<String>, String)>> {
    let mut out = Vec::new();
    walk_fields(json, &|_| true, &mut |keys, text| {
        out.push((keys.to_vec(), text))
    })?;
    Some(out)
}

/// The text of the field at `keys` in `json` ([`read_field_text`]); `None`
/// when the field has none or `json` is not well-formed JSON.
pub(crate) fn field_text(json: &str, keys: &[&str]) -> Option<String> {
    let mut found = None;
    let want = |at: &[String]| at.len() <= keys.len() && at.iter().zip(keys).all(|(a, b)| a == b);
    walk_fields(json, &want, &mut |at, text| {
        if at.len() == keys.len() {
            found = Some(text);
        }
    })?;
    found
}

/// Walk `json`'s fields; `None` when it is not well-formed JSON, a value
/// after the document's own included.
fn walk_fields(
    json: &str,
    want: &dyn Fn(&[String]) -> bool,
    each: &mut dyn FnMut(&[String], String),
) -> Option<()> {
    let mut jiter = Jiter::new(json.as_bytes());
    let peek = jiter.peek().ok()?;
    if peek == Peek::Object {
        walk_object(&mut jiter, &mut Vec::new(), want, each).ok()?;
    } else {
        jiter.known_skip(peek).ok()?;
    }
    jiter.finish().ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The string at `steps` in `json`.
    fn str_at(json: &str, steps: &[Step<'_>]) -> Option<String> {
        find(json, steps, read_str)
    }

    /// A key that reaches an array is the position it spells; on an object
    /// it is a key, and a key that spells no position reads nothing in an
    /// array.
    #[test]
    fn a_key_that_reaches_an_array_is_its_position() {
        let json = r#"{"a":["x","y","z"],"o":{"1":"key"}}"#;
        assert_eq!(
            str_at(json, &[Step::Key("a"), Step::Key("1")]).as_deref(),
            Some("y")
        );
        assert_eq!(
            str_at(json, &[Step::Key("o"), Step::Key("1")]).as_deref(),
            Some("key")
        );
        assert_eq!(str_at(json, &[Step::Key("a"), Step::Key("one")]), None);
        assert_eq!(str_at(json, &[Step::Key("a"), Step::Key("9")]), None);
    }

    /// A negative position counts from the array's end, and one past its
    /// start reads nothing.
    #[test]
    fn a_negative_position_counts_from_the_end() {
        let json = r#"{"a":["x","y","z"]}"#;
        assert_eq!(
            str_at(json, &[Step::Key("a"), Step::from(-1i64)]).as_deref(),
            Some("z")
        );
        assert_eq!(
            str_at(json, &[Step::Key("a"), Step::from(-3i64)]).as_deref(),
            Some("x")
        );
        assert_eq!(str_at(json, &[Step::Key("a"), Step::from(-4i64)]), None);
        assert_eq!(
            str_at(json, &[Step::Key("a"), Step::Key("-2")]).as_deref(),
            Some("y")
        );
    }
}
