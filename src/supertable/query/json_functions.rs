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
//! path handling, what reads as null) matches the extension.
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
            Array, ArrayRef, AsArray, LargeStringArray, PrimitiveBuilder, StringArray,
            StringViewArray,
        },
        compute::{cast, take},
        datatypes::{ArrowPrimitiveType, DataType, Float64Type, Int64Type, UInt64Type},
    },
    common::{Result as DfResult, ScalarValue, exec_err},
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
use jiter::{Jiter, NumberAny, NumberInt, Peek};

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
        // A call on a column with a literal path moves toward the scan, as
        // the extension's functions do.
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
}

/// Whether `data_type` is a union, or a dictionary of one.
fn is_union(data_type: &DataType) -> bool {
    match data_type {
        DataType::Union(..) => true,
        DataType::Dictionary(_, value) => is_union(value),
        _ => false,
    }
}

/// Reads the number at the JSON parser's position, given what it peeked.
type ReadNumber<N> = fn(&mut Jiter<'_>, Peek) -> Option<N>;

/// An `i64`: an integer that fits, or a string that parses as one.
fn read_int(jiter: &mut Jiter<'_>, peek: Peek) -> Option<i64> {
    match peek {
        Peek::String => jiter.known_str().ok()?.parse().ok(),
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
fn read_float(jiter: &mut Jiter<'_>, peek: Peek) -> Option<f64> {
    match peek {
        Peek::String => jiter.known_str().ok()?.parse().ok(),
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

/// One step of a path: an object key or an array position.
#[derive(Debug, Clone, Copy)]
enum Step<'a> {
    Key(&'a str),
    Index(usize),
    /// A null or negative step, which no document has.
    Nowhere,
}

impl From<i64> for Step<'_> {
    fn from(index: i64) -> Self {
        usize::try_from(index).map_or(Step::Nowhere, Step::Index)
    }
}

impl From<u64> for Step<'_> {
    fn from(index: u64) -> Self {
        usize::try_from(index).map_or(Step::Nowhere, Step::Index)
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
    read: ReadNumber<T::Native>,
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
    read: ReadNumber<T::Native>,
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
    read: ReadNumber<T::Native>,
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

/// The number at `steps` in `json`, or `None` where the path is missing, the
/// value is not a number, or `json` is not JSON. Of two equal keys in one
/// object, the first is read.
fn find<N>(json: &str, steps: &[Step<'_>], read: ReadNumber<N>) -> Option<N> {
    let mut jiter = Jiter::new(json.as_bytes());
    let mut peek = jiter.peek().ok()?;
    for step in steps {
        match (step, peek) {
            (Step::Key(key), Peek::Object) => {
                let mut next = jiter.known_object().ok()??;
                while next != *key {
                    jiter.next_skip().ok()?;
                    next = jiter.next_key().ok()??;
                }
                peek = jiter.peek().ok()?;
            }
            (Step::Index(index), Peek::Array) => {
                let mut item = jiter.known_array().ok()??;
                for _ in 0..*index {
                    jiter.known_skip(item).ok()?;
                    item = jiter.array_step().ok()??;
                }
                peek = item;
            }
            _ => return None,
        }
    }
    read(&mut jiter, peek)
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

    use super::{NumberKind, json_get_number_udf};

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

        // The run reaches the values the extension drops.
        assert!(
            fixed.int > 0,
            "no integer read differently from the extension"
        );
        assert!(
            fixed.float > 0,
            "no float read differently from the extension"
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
}
