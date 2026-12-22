// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! [`Levenshtein`]: DataFusion's `levenshtein`, its two arguments of one
//! string type.
//!
//! DataFusion's function picks its kernel by the first argument's type and
//! reads the second as the same type, but accepts any string type for each.
//! A call that mixes widths, a `Utf8` literal before a `LargeUtf8` column as
//! `levenshtein('connection', body)` is on a text column, fails to read the
//! column and raises an internal error. This is the same function under the
//! same name, with both arguments coerced to the one string type that holds
//! them, so the planner casts the narrower one before the call.

use std::sync::Arc;

use arrow_schema::DataType;
use datafusion::{
    common::{Result as DfResult, plan_err},
    functions::string::levenshtein as datafusion_levenshtein,
    logical_expr::{
        ColumnarValue, Documentation, ScalarFunctionArgs, ScalarUDF, ScalarUDFImpl, Signature,
        Volatility,
        type_coercion::binary::{binary_to_string_coercion, string_coercion},
    },
};

/// The function's name, as DataFusion's own is called.
const NAME: &str = "levenshtein";

/// `levenshtein` with both arguments coerced to one string type; see the
/// module docs.
#[derive(Debug, PartialEq, Eq, Hash)]
pub(crate) struct Levenshtein {
    /// DataFusion's own function, which every call is handed to.
    inner: Arc<ScalarUDF>,
    signature: Signature,
}

impl Levenshtein {
    pub(crate) fn new() -> Self {
        Self {
            inner: datafusion_levenshtein(),
            signature: Signature::user_defined(Volatility::Immutable),
        }
    }
}

impl ScalarUDFImpl for Levenshtein {
    fn name(&self) -> &str {
        NAME
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn coerce_types(&self, arg_types: &[DataType]) -> DfResult<Vec<DataType>> {
        let [first, second] = arg_types else {
            return plan_err!(
                "{NAME} takes two strings, not {} arguments",
                arg_types.len()
            );
        };
        match string_coercion(first, second).or_else(|| binary_to_string_coercion(first, second)) {
            Some(common) => Ok(vec![common.clone(), common]),
            None => plan_err!("{NAME} takes two strings, not {first} and {second}"),
        }
    }

    fn return_type(&self, arg_types: &[DataType]) -> DfResult<DataType> {
        self.inner.return_type(arg_types)
    }

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> DfResult<ColumnarValue> {
        self.inner.invoke_with_args(args)
    }

    fn documentation(&self) -> Option<&Documentation> {
        self.inner.documentation()
    }
}

#[cfg(test)]
mod tests {
    use arrow_array::{LargeStringArray, RecordBatch, cast::AsArray};
    use arrow_schema::{Field, Schema};
    use datafusion::{arrow::datatypes::Int64Type, prelude::SessionContext};

    use super::*;

    /// A literal before a `LargeUtf8` column, and the column before it, each
    /// give the distance, as two columns of one width do.
    #[tokio::test]
    async fn a_literal_and_a_wider_column_give_the_distance() {
        let ctx = SessionContext::new();
        ctx.register_udf(ScalarUDF::from(Levenshtein::new()));
        let schema = Arc::new(Schema::new(vec![Field::new(
            "body",
            DataType::LargeUtf8,
            false,
        )]));
        let batch = RecordBatch::try_new(
            schema,
            vec![Arc::new(LargeStringArray::from(vec![
                "connection",
                "conection",
                "kitten",
            ]))],
        )
        .expect("batch");
        ctx.register_batch("logs", batch).expect("register");
        for sql in [
            "SELECT CAST(levenshtein('connection', body) AS BIGINT) AS d FROM logs",
            "SELECT CAST(levenshtein(body, 'connection') AS BIGINT) AS d FROM logs",
        ] {
            let batches = ctx
                .sql(sql)
                .await
                .expect("plan")
                .collect()
                .await
                .unwrap_or_else(|e| panic!("{sql}: {e}"));
            let distances: Vec<i64> = batches
                .iter()
                .flat_map(|b| {
                    let d = b.column(0).as_primitive::<Int64Type>();
                    (0..d.len()).map(|i| d.value(i)).collect::<Vec<_>>()
                })
                .collect();
            assert_eq!(distances, vec![0, 1, 8], "{sql}");
        }
    }
}
