// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! JSON accessors for text columns.
//!
//! A column that holds a JSON document as text is read field by field:
//! `json_get_str(col, 'key')` and its typed siblings take the column and a
//! path of keys or array positions, and read as null where the path is
//! missing or the text is not JSON. Most of the functions come from the
//! DataFusion JSON extension; this module chooses which of them a session
//! offers.
//!
//! `json_get_int` and `json_get_float` are the engine's own, registered under
//! the extension's names. The extension's 0.54 release reads every negative
//! number as null, and its integer reader also returns null for an integer
//! that fits in `i64` but that the JSON parser hands back as a big integer.
//! The engine's two functions behave as the extension's 0.55 release does:
//! both read as their value. Everything else about them (argument types,
//! path handling, what reads as null) matches the extension, but for one
//! later change the engine does not follow: from its 0.56 release the
//! extension's `json_get_int` reads an integral number written with an
//! exponent (`1e3`) as an integer, where the engine's reads it as null, as
//! every fraction and exponent is.
//!
//! `json_field_text` is the engine's alone: the text of the field at a path
//! of keys, read as a text column of that field holds it (a string as it
//! is, a number or flag as written, an array of scalars as its items one to
//! a line, any other array as written). `json_get_str` reads null for
//! anything but a string, so a field holding strings beside numbers, flags
//! or arrays is read whole only by `json_field_text`. It is the same text a
//! ranked search on the field scores.
//!
//! The list is spelled out rather than taken whole from the extension, so a
//! version bump cannot add a function to the SQL surface on its own.
//!
//! The `->` and `->>` operators are left out on purpose. In the dialect SQL
//! is parsed with they bind looser than a comparison, so `col->>'k' = 'v'`
//! reads as `col->>('k' = 'v')` and fails at planning with a type error that
//! says nothing about precedence. `json_get_str(col, 'k') = 'v'` has no such
//! trap.

use std::sync::Arc;

use datafusion::{
    arrow::{
        array::{
            Array, ArrayRef, AsArray, LargeStringArray, LargeStringBuilder, PrimitiveBuilder,
            StringArray, StringViewArray,
        },
        compute::{cast, take},
        datatypes::{ArrowPrimitiveType, DataType, Float64Type, Int64Type, UInt64Type},
    },
    common::{Result as DfResult, ScalarValue, exec_err, plan_err},
    logical_expr::{
        ColumnarValue, ExpressionPlacement, ScalarFunctionArgs, ScalarUDF, ScalarUDFImpl,
        Signature, Volatility,
    },
    prelude::SessionContext,
};
use datafusion_functions_json::udfs::{
    json_contains_udf, json_get_array_udf, json_get_bool_udf, json_get_float_udf, json_get_int_udf,
    json_get_json_udf, json_get_str_udf, json_length_udf, json_object_keys_udf,
};

use crate::superfile::json_values::{ReadValue, Step, field_text, find, read_float, read_int};

/// Register the JSON functions a session offers on `ctx`.
pub(crate) fn register_json_functions(ctx: &SessionContext) {
    for udf in [
        json_get_str_udf(),
        json_get_number_udf(NumberKind::Int),
        json_get_number_udf(NumberKind::Float),
        json_get_bool_udf(),
        json_get_json_udf(),
        json_get_array_udf(),
        json_contains_udf(),
        json_length_udf(),
        json_object_keys_udf(),
        json_field_text_udf(),
    ] {
        ctx.register_udf(udf.as_ref().clone());
    }
}

/// Which number a [`JsonGetNumber`] reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum NumberKind {
    /// `json_get_int`: an `i64`.
    Int,
    /// `json_get_float`: an `f64`.
    Float,
}

impl NumberKind {
    /// The SQL name, the same as the extension's function.
    fn name(self) -> &'static str {
        match self {
            NumberKind::Int => "json_get_int",
            NumberKind::Float => "json_get_float",
        }
    }

    /// The extension's function of the same name. It decides the return
    /// type, so planning accepts and rejects exactly what the extension does,
    /// and it evaluates the one input shape the engine does not read itself.
    fn extension(self) -> Arc<ScalarUDF> {
        match self {
            NumberKind::Int => json_get_int_udf(),
            NumberKind::Float => json_get_float_udf(),
        }
    }
}

/// The engine's `json_get_int` or `json_get_float`.
fn json_get_number_udf(kind: NumberKind) -> Arc<ScalarUDF> {
    Arc::new(ScalarUDF::new_from_impl(JsonGetNumber::new(kind)))
}

/// `json_get_int(json, path...)` or `json_get_float(json, path...)`: the
/// number at `path` in each JSON document, or null.
///
/// A number reads as itself, negative or not. A string reads as the number
/// it spells (`"-7"` is `-7`). Anything else, a missing path, and text that
/// is not JSON read as null. `json_get_int` reads null for a number with a
/// fraction or an exponent, and for an integer outside `i64`.
#[derive(Debug, PartialEq, Eq, Hash)]
struct JsonGetNumber {
    kind: NumberKind,
    signature: Signature,
    aliases: [String; 1],
}

impl JsonGetNumber {
    fn new(kind: NumberKind) -> Self {
        Self {
            kind,
            signature: Signature::variadic_any(Volatility::Immutable),
            aliases: [kind.name().to_string()],
        }
    }
}

impl ScalarUDFImpl for JsonGetNumber {
    fn name(&self) -> &str {
        self.kind.name()
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn return_type(&self, arg_types: &[DataType]) -> DfResult<DataType> {
        self.kind.extension().return_type(arg_types)
    }

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> DfResult<ColumnarValue> {
        // A JSON union document comes only from the extension's `json_get`,
        // which a session does not offer; the extension reads it.
        if args
            .args
            .first()
            .is_some_and(|json| is_union(&json.data_type()))
        {
            return self.kind.extension().invoke_with_args(args);
        }
        match self.kind {
            NumberKind::Int => invoke::<Int64Type>(self.name(), &args.args, read_int),
            NumberKind::Float => invoke::<Float64Type>(self.name(), &args.args, read_float),
        }
    }

    fn aliases(&self) -> &[String] {
        &self.aliases
    }

    fn placement(&self, args: &[ExpressionPlacement]) -> ExpressionPlacement {
        path_call_placement(args)
    }
}

/// Where a JSON function's call goes in a plan: one on a column with a
/// literal path moves toward the scan, as the extension's functions do.
fn path_call_placement(args: &[ExpressionPlacement]) -> ExpressionPlacement {
    match args.split_first() {
        Some((ExpressionPlacement::Column, path))
            if !path.is_empty()
                && path
                    .iter()
                    .all(|arg| matches!(arg, ExpressionPlacement::Literal)) =>
        {
            ExpressionPlacement::MoveTowardsLeafNodes
        }
        _ => ExpressionPlacement::KeepInPlace,
    }
}

/// The SQL name of [`JsonFieldText`].
const JSON_FIELD_TEXT: &str = "json_field_text";

/// The engine's `json_field_text`.
fn json_field_text_udf() -> Arc<ScalarUDF> {
    Arc::new(ScalarUDF::new_from_impl(JsonFieldText {
        signature: Signature::variadic_any(Volatility::Immutable),
    }))
}

/// `json_field_text(json, key...)`: the text of the field at `key...` in
/// each JSON document ([`field_text`]), or null where the document holds no
/// value there, holds an object or null there, or is not JSON. A field is a
/// path of keys: an array position, or a path given per row, is refused
/// rather than read as no field.
#[derive(Debug, PartialEq, Eq, Hash)]
struct JsonFieldText {
    signature: Signature,
}

impl ScalarUDFImpl for JsonFieldText {
    fn name(&self) -> &str {
        JSON_FIELD_TEXT
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn return_type(&self, arg_types: &[DataType]) -> DfResult<DataType> {
        let Some((json, keys)) = arg_types.split_first() else {
            return plan_err!("{JSON_FIELD_TEXT} takes a JSON column and the keys of a field");
        };
        if keys.is_empty() {
            return plan_err!("{JSON_FIELD_TEXT} takes the keys of a field after its column");
        }
        if !is_text_or_null(json) {
            return plan_err!("{JSON_FIELD_TEXT} reads a text column of JSON, not {json}");
        }
        if let Some(key) = keys.iter().find(|key| !is_text_or_null(key)) {
            return plan_err!("{JSON_FIELD_TEXT} takes keys as strings, not {key}");
        }
        Ok(DataType::LargeUtf8)
    }

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> DfResult<ColumnarValue> {
        let Some((json, path)) = args.args.split_first() else {
            return exec_err!("{JSON_FIELD_TEXT} takes a JSON column and the keys of a field");
        };
        let keys = field_keys(path)?;
        match json {
            ColumnarValue::Scalar(json) => {
                let json = match json {
                    ScalarValue::Null => None,
                    json => json_scalar(JSON_FIELD_TEXT, json)?,
                };
                let text = keys
                    .as_deref()
                    .zip(json)
                    .and_then(|(keys, json)| field_text(json, keys));
                Ok(ColumnarValue::Scalar(ScalarValue::LargeUtf8(text)))
            }
            ColumnarValue::Array(json) => {
                Ok(ColumnarValue::Array(field_texts_of(json, keys.as_deref())?))
            }
        }
    }

    fn placement(&self, args: &[ExpressionPlacement]) -> ExpressionPlacement {
        path_call_placement(args)
    }
}

/// Whether `data_type` is a string type, a dictionary of one, or null.
fn is_text_or_null(data_type: &DataType) -> bool {
    match data_type {
        DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View | DataType::Null => true,
        DataType::Dictionary(_, value) => is_text_or_null(value),
        _ => false,
    }
}

/// The keys of a `json_field_text` call; `None` when one is null, which
/// names no field.
fn field_keys(path: &[ColumnarValue]) -> DfResult<Option<Vec<&str>>> {
    let mut keys = Vec::with_capacity(path.len());
    for arg in path {
        match arg {
            ColumnarValue::Scalar(
                ScalarValue::Utf8(key) | ScalarValue::Utf8View(key) | ScalarValue::LargeUtf8(key),
            ) => match key {
                Some(key) => keys.push(key.as_str()),
                None => return Ok(None),
            },
            ColumnarValue::Scalar(ScalarValue::Null) => return Ok(None),
            ColumnarValue::Scalar(other) => {
                return exec_err!(
                    "{JSON_FIELD_TEXT} takes the keys of a field as strings, not {}",
                    other.data_type()
                );
            }
            ColumnarValue::Array(_) => {
                return exec_err!(
                    "{JSON_FIELD_TEXT} takes literal keys, not a path that changes by row"
                );
            }
        }
    }
    Ok(Some(keys))
}

/// The text of the field at `keys` in every document of `json`; all null
/// when `keys` is `None`.
pub(crate) fn field_texts_of(json: &ArrayRef, keys: Option<&[&str]>) -> DfResult<ArrayRef> {
    if let DataType::Dictionary(..) = json.data_type() {
        // Read each distinct document once, then spread the results by key.
        let dictionary = json.as_any_dictionary();
        let values = field_texts_of(dictionary.values(), keys)?;
        return Ok(take(&values, dictionary.keys(), None)?);
    }
    let documents = Documents::new(JSON_FIELD_TEXT, json)?;
    let mut builder = LargeStringBuilder::with_capacity(json.len(), 0);
    for row in 0..json.len() {
        let text = keys
            .zip(documents.get(row))
            .and_then(|(keys, json)| field_text(json, keys));
        builder.append_option(text);
    }
    Ok(Arc::new(builder.finish()))
}

/// Whether `data_type` is a union, or a dictionary of one.
fn is_union(data_type: &DataType) -> bool {
    match data_type {
        DataType::Union(..) => true,
        DataType::Dictionary(_, value) => is_union(value),
        _ => false,
    }
}

/// The path arguments of a call.
enum PathArgs<'a> {
    /// Literal steps, the same for every row.
    Steps(Vec<Step<'a>>),
    /// One step per row, from a single array argument.
    PerRow(ArrayRef),
}

impl<'a> PathArgs<'a> {
    fn new(name: &str, args: &'a [ColumnarValue]) -> DfResult<Self> {
        if let [ColumnarValue::Array(array)] = args {
            // A dictionary of steps reads as its values.
            let array = match array.data_type() {
                DataType::Dictionary(_, value) => cast(array, value)?,
                _ => Arc::clone(array),
            };
            return match array.data_type() {
                DataType::Utf8
                | DataType::LargeUtf8
                | DataType::Utf8View
                | DataType::Int64
                | DataType::UInt64 => Ok(PathArgs::PerRow(array)),
                other => exec_err!(
                    "unexpected second argument type to '{name}', expected string or int array, got {other:?}"
                ),
            };
        }
        args.iter()
            .enumerate()
            .map(|(pos, arg)| match arg {
                ColumnarValue::Scalar(
                    ScalarValue::Utf8(Some(key))
                    | ScalarValue::Utf8View(Some(key))
                    | ScalarValue::LargeUtf8(Some(key)),
                ) => Ok(Step::Key(key)),
                ColumnarValue::Scalar(ScalarValue::Int64(Some(index))) => Ok((*index).into()),
                ColumnarValue::Scalar(ScalarValue::UInt64(Some(index))) => Ok((*index).into()),
                ColumnarValue::Scalar(
                    ScalarValue::Null
                    | ScalarValue::Utf8(None)
                    | ScalarValue::Utf8View(None)
                    | ScalarValue::LargeUtf8(None)
                    | ScalarValue::Int64(None)
                    | ScalarValue::UInt64(None),
                ) => Ok(Step::Nowhere),
                ColumnarValue::Array(_) => exec_err!(
                    "More than 1 path element is not supported when querying JSON using an array."
                ),
                ColumnarValue::Scalar(other) => exec_err!(
                    "Unexpected argument type to '{name}' at position {}, expected string or int, got {other:?}.",
                    pos + 2
                ),
            })
            .collect::<DfResult<_>>()
            .map(PathArgs::Steps)
    }
}

/// The step at `row` of a per-row path array, or `None` where it is null.
fn row_step(steps: &ArrayRef, row: usize) -> Option<Step<'_>> {
    if steps.is_null(row) {
        return None;
    }
    Some(match steps.data_type() {
        DataType::Utf8 => Step::Key(steps.as_string::<i32>().value(row)),
        DataType::LargeUtf8 => Step::Key(steps.as_string::<i64>().value(row)),
        DataType::Utf8View => Step::Key(steps.as_string_view().value(row)),
        DataType::Int64 => steps.as_primitive::<Int64Type>().value(row).into(),
        DataType::UInt64 => steps.as_primitive::<UInt64Type>().value(row).into(),
        // `PathArgs::new` admits no other type.
        _ => Step::Nowhere,
    })
}

/// A column of JSON documents, by string type.
enum Documents<'a> {
    Utf8(&'a StringArray),
    LargeUtf8(&'a LargeStringArray),
    Utf8View(&'a StringViewArray),
    /// A column of the null type: every row is null.
    Null,
}

impl<'a> Documents<'a> {
    fn new(name: &str, array: &'a ArrayRef) -> DfResult<Self> {
        Ok(match array.data_type() {
            DataType::Utf8 => Documents::Utf8(array.as_string()),
            DataType::LargeUtf8 => Documents::LargeUtf8(array.as_string()),
            DataType::Utf8View => Documents::Utf8View(array.as_string_view()),
            DataType::Null => Documents::Null,
            other => return exec_err!("unexpected json array type {other:?} in '{name}'"),
        })
    }

    fn get(&self, row: usize) -> Option<&'a str> {
        match self {
            Documents::Utf8(array) => array.is_valid(row).then(|| array.value(row)),
            Documents::LargeUtf8(array) => array.is_valid(row).then(|| array.value(row)),
            Documents::Utf8View(array) => array.is_valid(row).then(|| array.value(row)),
            Documents::Null => None,
        }
    }
}

/// Evaluate a call whose first argument is a string column or scalar.
fn invoke<T: ArrowPrimitiveType>(
    name: &str,
    args: &[ColumnarValue],
    read: ReadValue<T::Native>,
) -> DfResult<ColumnarValue> {
    let Some((json, path)) = args.split_first() else {
        return exec_err!("expected at least one argument");
    };
    match (json, PathArgs::new(name, path)?) {
        (ColumnarValue::Scalar(json), PathArgs::Steps(steps)) => {
            let value = json_scalar(name, json)?.and_then(|json| find(json, &steps, read));
            Ok(ColumnarValue::Scalar(ScalarValue::new_primitive::<T>(
                value,
                &T::DATA_TYPE,
            )?))
        }
        (ColumnarValue::Scalar(json), PathArgs::PerRow(steps)) => {
            let json = json_scalar(name, json)?;
            Ok(ColumnarValue::Array(per_row::<T>(|_| json, &steps, read)))
        }
        (ColumnarValue::Array(json), PathArgs::Steps(steps)) => Ok(ColumnarValue::Array(
            same_path::<T>(name, json, &steps, read)?,
        )),
        (ColumnarValue::Array(json), PathArgs::PerRow(steps)) => {
            // A dictionary of documents reads as its values.
            let json = match json.data_type() {
                DataType::Dictionary(_, value) => cast(json, value)?,
                _ => Arc::clone(json),
            };
            let documents = Documents::new(name, &json)?;
            Ok(ColumnarValue::Array(per_row::<T>(
                |row| documents.get(row),
                &steps,
                read,
            )))
        }
    }
}

/// The document a scalar first argument holds, or `None` where it is null.
fn json_scalar<'a>(name: &str, scalar: &'a ScalarValue) -> DfResult<Option<&'a str>> {
    match scalar {
        ScalarValue::Dictionary(_, value) => json_scalar(name, value),
        ScalarValue::Utf8(json) | ScalarValue::Utf8View(json) | ScalarValue::LargeUtf8(json) => {
            Ok(json.as_deref())
        }
        _ => exec_err!("unexpected first argument type to '{name}', expected string"),
    }
}

/// The number at the same literal path in every document of `json`.
fn same_path<T: ArrowPrimitiveType>(
    name: &str,
    json: &ArrayRef,
    steps: &[Step<'_>],
    read: ReadValue<T::Native>,
) -> DfResult<ArrayRef> {
    if let DataType::Dictionary(..) = json.data_type() {
        // Read each distinct document once, then spread the results by key.
        let dictionary = json.as_any_dictionary();
        let values = same_path::<T>(name, dictionary.values(), steps, read)?;
        return Ok(take(&values, dictionary.keys(), None)?);
    }
    let documents = Documents::new(name, json)?;
    let mut builder = PrimitiveBuilder::<T>::with_capacity(json.len());
    for row in 0..json.len() {
        builder.append_option(documents.get(row).and_then(|json| find(json, steps, read)));
    }
    Ok(Arc::new(builder.finish()))
}

/// The number at each row's one-step path in that row's document.
fn per_row<'a, T: ArrowPrimitiveType>(
    document: impl Fn(usize) -> Option<&'a str>,
    steps: &ArrayRef,
    read: ReadValue<T::Native>,
) -> ArrayRef {
    let mut builder = PrimitiveBuilder::<T>::with_capacity(steps.len());
    for row in 0..steps.len() {
        let value = row_step(steps, row)
            .zip(document(row))
            .and_then(|(step, json)| find(json, &[step], read));
        builder.append_option(value);
    }
    Arc::new(builder.finish())
}

#[cfg(test)]
mod tests {
    //! The engine's `json_get_int` and `json_get_float` against the
    //! extension's, over seeded random documents and every input shape.
    //!
    //! Where the extension reads a value, the engine must read the same one.
    //! Where it reads null, the engine must read what the value's own text
    //! says: an integer literal as itself if it fits in `i64`, and a negative
    //! number as the extension's reading of it without its sign, negated.
    //! The text comes from the extension's `json_get_json`, so the expected
    //! value never comes from the code under test.

    use std::sync::Arc;

    use datafusion::{
        arrow::{
            array::{Array, ArrayRef, AsArray, Int64Array, StringArray},
            compute::cast,
            datatypes::{DataType, Field, Float64Type, Int64Type},
        },
        common::{ScalarValue, config::ConfigOptions},
        logical_expr::{ColumnarValue, ScalarFunctionArgs, ScalarUDF},
    };
    use datafusion_functions_json::udfs::{
        json_get_float_udf, json_get_int_udf, json_get_json_udf,
    };
    use rand::{RngExt, SeedableRng, rngs::StdRng};

    use super::{NumberKind, json_field_text_udf, json_get_number_udf};

    /// Documents per run.
    const DOCUMENTS: usize = 2_000;

    /// Literal paths per run.
    const PATHS: usize = 60;

    /// Number literals that probe the edges: signs, zero, `i64`'s bounds and
    /// one past them, integers far outside `i64`, fractions and exponents.
    const NUMBERS: [&str; 22] = [
        "0",
        "-0",
        "7",
        "-7",
        "9223372036854775807",
        "-9223372036854775807",
        "-9223372036854775808",
        "9223372036854775808",
        "-9223372036854775809",
        "123456789012345678901234567890",
        "-123456789012345678901234567890",
        "1.5",
        "-1.5",
        "-0.0",
        "1e3",
        "-1e3",
        "-2.5E-3",
        "1E400",
        "-1E400",
        "-01",
        "-",
        "--1",
    ];

    /// String values, some of which spell a number.
    const STRINGS: [&str; 8] = [
        r#""-7""#,
        r#""12""#,
        r#""-1.25""#,
        r#""1e2""#,
        r#""true""#,
        r#""abc""#,
        r#""\u002d5""#,
        r#""""#,
    ];

    /// Object keys a document uses and a path asks for.
    const KEYS: [&str; 3] = ["a", "b", "c"];

    /// A random JSON value, nested up to `depth` more levels.
    fn value(rng: &mut StdRng, depth: u32) -> String {
        let nests = depth > 0;
        match rng.random_range(0..if nests { 9 } else { 7 }) {
            0 => NUMBERS[rng.random_range(0..NUMBERS.len())].to_string(),
            1 => rng.random::<i64>().to_string(),
            2 => format!("{:e}", rng.random_range(-1e6..1e6)),
            3 => format!("{}", rng.random_range(-1e3..1e3)),
            4 => STRINGS[rng.random_range(0..STRINGS.len())].to_string(),
            5 => ["true", "false", "null"][rng.random_range(0..3)].to_string(),
            6 => rng.random_range(-1_000_i64..1_000).to_string(),
            7 => {
                let items: Vec<String> = (0..rng.random_range(0..4))
                    .map(|_| value(rng, depth - 1))
                    .collect();
                format!("[{}]", items.join(","))
            }
            _ => object(rng, depth - 1),
        }
    }

    /// A random JSON object; its keys may repeat.
    fn object(rng: &mut StdRng, depth: u32) -> String {
        let members: Vec<String> = (0..rng.random_range(0..5))
            .map(|_| {
                let key = KEYS[rng.random_range(0..KEYS.len())];
                format!(r#""{key}":{}"#, value(rng, depth))
            })
            .collect();
        format!("{{{}}}", members.join(","))
    }

    /// A random document: mostly an object, sometimes a bare value, broken
    /// text, or null.
    fn document(rng: &mut StdRng) -> Option<String> {
        match rng.random_range(0..20) {
            0 => None,
            1 => Some(r#"{"a": -"#.to_string()),
            2 => Some("not json".to_string()),
            3 => Some(value(rng, 2)),
            _ => Some(object(rng, 3)),
        }
    }

    /// A random literal path of one to three steps.
    fn path(rng: &mut StdRng) -> Vec<ScalarValue> {
        (0..rng.random_range(1..4))
            .map(|_| match rng.random_range(0..10) {
                0..=5 => ScalarValue::from(KEYS[rng.random_range(0..KEYS.len())]),
                6 | 7 => ScalarValue::Int64(Some(rng.random_range(0..3))),
                8 => ScalarValue::UInt64(Some(rng.random_range(0..3))),
                _ => [
                    ScalarValue::Int64(Some(-1)),
                    ScalarValue::Utf8(None),
                    ScalarValue::Int64(None),
                ][rng.random_range(0..3)]
                .clone(),
            })
            .collect()
    }

    /// Evaluate `udf` on `args` over `rows` rows, as an array.
    fn call(udf: &ScalarUDF, args: Vec<ColumnarValue>, rows: usize) -> ArrayRef {
        let types: Vec<DataType> = args.iter().map(ColumnarValue::data_type).collect();
        let return_type = udf.return_type(&types).expect("return type");
        let arg_fields = types
            .iter()
            .map(|data_type| Arc::new(Field::new("arg", data_type.clone(), true)))
            .collect();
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

    /// The extension's `json_get_int` of a whole document.
    fn extension_int(json: &str) -> Option<i64> {
        let out = call(
            &json_get_int_udf(),
            vec![ColumnarValue::Scalar(ScalarValue::from(json))],
            1,
        );
        let out = out.as_primitive::<Int64Type>();
        out.is_valid(0).then(|| out.value(0))
    }

    /// The extension's `json_get_float` of a whole document.
    fn extension_float(json: &str) -> Option<f64> {
        let out = call(
            &json_get_float_udf(),
            vec![ColumnarValue::Scalar(ScalarValue::from(json))],
            1,
        );
        let out = out.as_primitive::<Float64Type>();
        out.is_valid(0).then(|| out.value(0))
    }

    /// What `json_get_int` must read, given the extension's reading and the
    /// value's text.
    fn expected_int(extension: Option<i64>, text: Option<&str>) -> Option<i64> {
        // A fraction or an exponent is no integer, though the extension
        // reads `1e3` as one from its 0.56 release on.
        if text.is_some_and(|text| text.bytes().any(|b| matches!(b, b'.' | b'e' | b'E'))) {
            return None;
        }
        if extension.is_some() {
            return extension;
        }
        let text = text?;
        let digits = text.strip_prefix('-').unwrap_or(text);
        if !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit()) {
            return text.parse().ok();
        }
        extension_int(text.strip_prefix('-')?)?.checked_neg()
    }

    /// What `json_get_float` must read, given the extension's reading and
    /// the value's text.
    fn expected_float(extension: Option<f64>, text: Option<&str>) -> Option<f64> {
        if extension.is_some() {
            return extension;
        }
        extension_float(text?.strip_prefix('-')?).map(|value| -value)
    }

    /// How many rows read differently from the extension, per function.
    #[derive(Default)]
    struct Fixed {
        int: usize,
        float: usize,
    }

    /// Check the engine's two functions against the extension's for one
    /// call shape, and count the rows the engine reads that the extension
    /// does not.
    fn check(args: &[ColumnarValue], rows: usize, fixed: &mut Fixed, what: &str) {
        let text = call(&json_get_json_udf(), args.to_vec(), rows);
        let text = cast(&text, &DataType::Utf8).expect("text as utf8");
        let text: &StringArray = text.as_string();
        let text = |row: usize| text.is_valid(row).then(|| text.value(row));

        let engine = call(&json_get_number_udf(NumberKind::Int), args.to_vec(), rows);
        let extension = call(&json_get_int_udf(), args.to_vec(), rows);
        let (engine, extension) = (
            engine.as_primitive::<Int64Type>(),
            extension.as_primitive::<Int64Type>(),
        );
        for row in 0..rows {
            let ours = engine.is_valid(row).then(|| engine.value(row));
            let theirs = extension.is_valid(row).then(|| extension.value(row));
            assert_eq!(
                ours,
                expected_int(theirs, text(row)),
                "json_get_int, {what}, row {row}, value {:?}",
                text(row)
            );
            fixed.int += usize::from(ours != theirs);
        }

        let engine = call(&json_get_number_udf(NumberKind::Float), args.to_vec(), rows);
        let extension = call(&json_get_float_udf(), args.to_vec(), rows);
        let (engine, extension) = (
            engine.as_primitive::<Float64Type>(),
            extension.as_primitive::<Float64Type>(),
        );
        for row in 0..rows {
            let ours = engine.is_valid(row).then(|| engine.value(row));
            let theirs = extension.is_valid(row).then(|| extension.value(row));
            assert_eq!(
                ours,
                expected_float(theirs, text(row)),
                "json_get_float, {what}, row {row}, value {:?}",
                text(row)
            );
            fixed.float += usize::from(ours != theirs);
        }
    }

    #[test]
    fn numbers_match_the_extension_except_where_it_drops_a_value() {
        let mut rng = StdRng::seed_from_u64(0x6a73_6f6e);
        let documents: Vec<Option<String>> = (0..DOCUMENTS).map(|_| document(&mut rng)).collect();
        let utf8: ArrayRef = Arc::new(StringArray::from(documents.clone()));
        let columns: Vec<(&str, ArrayRef)> = [
            ("Utf8", DataType::Utf8),
            ("LargeUtf8", DataType::LargeUtf8),
            ("Utf8View", DataType::Utf8View),
            (
                "Dictionary(Int32, Utf8)",
                DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8)),
            ),
        ]
        .into_iter()
        .map(|(name, data_type)| (name, cast(&utf8, &data_type).expect("cast documents")))
        .collect();
        let mut fixed = Fixed::default();

        // A literal path, the same for every row.
        for _ in 0..PATHS {
            let path = path(&mut rng);
            for (name, column) in &columns {
                let mut args = vec![ColumnarValue::Array(Arc::clone(column))];
                args.extend(path.iter().cloned().map(ColumnarValue::Scalar));
                check(&args, DOCUMENTS, &mut fixed, &format!("{name} at {path:?}"));
            }
        }

        // One step per row: a key column, then an index column.
        let keys: ArrayRef =
            Arc::new(StringArray::from_iter((0..DOCUMENTS).map(|row| {
                (row % 7 != 0).then(|| KEYS[rng.random_range(0..KEYS.len())])
            })));
        let indexes: ArrayRef = Arc::new(Int64Array::from_iter(
            (0..DOCUMENTS).map(|row| (row % 7 != 0).then(|| rng.random_range(-1..3))),
        ));
        for (name, column) in &columns {
            for (steps_name, steps) in [("keys", &keys), ("indexes", &indexes)] {
                let args = [
                    ColumnarValue::Array(Arc::clone(column)),
                    ColumnarValue::Array(Arc::clone(steps)),
                ];
                check(
                    &args,
                    DOCUMENTS,
                    &mut fixed,
                    &format!("{name} by row {steps_name}"),
                );
            }
        }

        // A literal document, with a literal path and with a key column.
        for document in documents.iter().take(200) {
            let json = ColumnarValue::Scalar(ScalarValue::Utf8(document.clone()));
            for path in [vec![ScalarValue::from("a")], path(&mut rng)] {
                let mut args = vec![json.clone()];
                args.extend(path.into_iter().map(ColumnarValue::Scalar));
                check(&args, 1, &mut fixed, &format!("literal {document:?}"));
            }
            check(
                &[json, ColumnarValue::Array(Arc::clone(&keys))],
                DOCUMENTS,
                &mut fixed,
                &format!("literal {document:?} by row keys"),
            );
        }

        // The run reaches the integers the two read differently (an
        // exponent, which the extension reads as an integer). Every float
        // the extension reads as the engine does, from its 0.55 release on.
        assert!(
            fixed.int > 0,
            "no integer read differently from the extension"
        );
        assert_eq!(
            fixed.float, 0,
            "a float read differently from the extension"
        );
    }

    #[test]
    fn a_negative_number_reads_as_itself() {
        let json = r#"{"delta":-3,"ratio":-2.5,"min":-9223372036854775808,"nested":{"x":[-1]}}"#;
        let read = |kind: NumberKind, path: &[&str]| {
            let mut args = vec![ColumnarValue::Scalar(ScalarValue::from(json))];
            args.extend(
                path.iter()
                    .map(|key| ColumnarValue::Scalar(ScalarValue::from(*key))),
            );
            call(&json_get_number_udf(kind), args, 1)
        };
        let int = |path: &[&str]| {
            let out = read(NumberKind::Int, path);
            let out = out.as_primitive::<Int64Type>();
            out.is_valid(0).then(|| out.value(0))
        };
        let float = |path: &[&str]| {
            let out = read(NumberKind::Float, path);
            let out = out.as_primitive::<Float64Type>();
            out.is_valid(0).then(|| out.value(0))
        };
        assert_eq!(int(&["delta"]), Some(-3));
        assert_eq!(int(&["ratio"]), None);
        assert_eq!(int(&["min"]), Some(i64::MIN));
        assert_eq!(float(&["delta"]), Some(-3.0));
        assert_eq!(float(&["ratio"]), Some(-2.5));
        assert_eq!(float(&["missing"]), None);
    }

    #[test]
    fn a_column_with_a_literal_path_moves_toward_the_scan() {
        use datafusion::logical_expr::ExpressionPlacement::{
            Column, KeepInPlace, Literal, MoveTowardsLeafNodes,
        };
        for kind in [NumberKind::Int, NumberKind::Float] {
            let udf = json_get_number_udf(kind);
            let extension = kind.extension();
            for args in [
                vec![Column, Literal],
                vec![Column, Literal, Literal],
                vec![Column],
                vec![Literal, Literal],
                vec![Column, Column],
                vec![KeepInPlace, Literal],
            ] {
                assert_eq!(
                    udf.placement(&args),
                    extension.placement(&args),
                    "{} {args:?}",
                    kind.name()
                );
            }
            assert_eq!(udf.placement(&[Column, Literal]), MoveTowardsLeafNodes);
        }
    }

    /// `json_field_text` of `json` at `keys`, from a scalar document and
    /// from a column of one, which must agree.
    fn field_text_of(json: Option<&str>, keys: &[&str]) -> Option<String> {
        let keys: Vec<ColumnarValue> = keys
            .iter()
            .map(|key| ColumnarValue::Scalar(ScalarValue::from(*key)))
            .collect();
        let read = |document: ColumnarValue| {
            let mut args = vec![document];
            args.extend(keys.iter().cloned());
            let out = call(&json_field_text_udf(), args, 1);
            let out = out.as_string::<i64>();
            out.is_valid(0).then(|| out.value(0).to_string())
        };
        let scalar = read(ColumnarValue::Scalar(ScalarValue::LargeUtf8(
            json.map(str::to_string),
        )));
        let column = read(ColumnarValue::Array(Arc::new(StringArray::from(vec![
            json,
        ]))));
        assert_eq!(scalar, column, "{json:?} {keys:?}");
        scalar
    }

    #[test]
    fn a_field_reads_as_its_column_text() {
        let json = r#"{"s":"x \"y\"","n":-1.50,"b":true,"a":["p",2,null,false],
            "o":{"k":"v"},"m":[{"x":1}],"z":null,"d":"first","d":"second"}"#;
        let text = |keys: &[&str]| field_text_of(Some(json), keys);
        assert_eq!(text(&["s"]).as_deref(), Some(r#"x "y""#));
        assert_eq!(text(&["n"]).as_deref(), Some("-1.50"));
        assert_eq!(text(&["b"]).as_deref(), Some("true"));
        assert_eq!(text(&["a"]).as_deref(), Some("p\n2\nfalse"));
        assert_eq!(text(&["o", "k"]).as_deref(), Some("v"));
        assert_eq!(text(&["m"]).as_deref(), Some(r#"[{"x":1}]"#));
        assert_eq!(text(&["d"]).as_deref(), Some("first"));
        assert_eq!(text(&["o"]), None, "an object");
        assert_eq!(text(&["z"]), None, "a null");
        assert_eq!(text(&["missing"]), None);
        assert_eq!(text(&["s", "deeper"]), None);
        assert_eq!(field_text_of(Some("{not json"), &["s"]), None);
        assert_eq!(field_text_of(None, &["s"]), None);
    }

    #[test]
    fn a_field_text_call_takes_literal_keys_only() {
        let udf = json_field_text_udf();
        let json = ColumnarValue::Scalar(ScalarValue::from(r#"{"a":[1]}"#));
        let invoke = |path: Vec<ColumnarValue>| {
            let mut args = vec![json.clone()];
            args.extend(path);
            let arg_fields = args
                .iter()
                .map(|arg| Arc::new(Field::new("arg", arg.data_type(), true)))
                .collect();
            udf.invoke_with_args(ScalarFunctionArgs {
                args,
                arg_fields,
                number_rows: 1,
                return_field: Arc::new(Field::new("out", DataType::LargeUtf8, true)),
                config_options: Arc::new(ConfigOptions::default()),
            })
        };
        let position = invoke(vec![
            ColumnarValue::Scalar(ScalarValue::from("a")),
            ColumnarValue::Scalar(ScalarValue::Int64(Some(0))),
        ]);
        assert!(position.is_err(), "an array position is no key");
        let per_row = invoke(vec![ColumnarValue::Array(Arc::new(StringArray::from(
            vec!["a"],
        )))]);
        assert!(per_row.is_err(), "a path that changes by row");
        assert!(udf.return_type(&[DataType::LargeUtf8]).is_err(), "no keys");
        assert!(
            udf.return_type(&[DataType::Int64, DataType::Utf8]).is_err(),
            "not a text column"
        );
        assert!(
            udf.return_type(&[DataType::Utf8, DataType::Int64]).is_err(),
            "a position, not a key"
        );
        assert_eq!(
            udf.return_type(&[DataType::Utf8View, DataType::Utf8])
                .expect("keys"),
            DataType::LargeUtf8
        );
    }
}
