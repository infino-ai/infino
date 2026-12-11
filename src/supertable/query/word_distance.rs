// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! [`WordDistanceRewrite`]: a distinct over the rows of a table whose
//! lowercased text holds a word within an edit distance of a target, asked as
//! an unnest of the text's words, read as a filter on the rows instead.
//!
//! A log query asks for the rows holding a word near a target by splitting
//! the text into words and filtering them:
//!
//! ```sql
//! SELECT count(DISTINCT rid) FROM (
//!   SELECT _id AS rid, unnest(string_to_array(
//!     regexp_replace(lower(body), '[^a-z0-9]+', ' ', 'g'), ' ')) AS tok
//!   FROM logs)
//! WHERE tok <> '' AND levenshtein(tok, 'connection') <= 1
//! ```
//!
//! The unnest makes a row per word of every row, and the filter keeps the
//! words near the target. Under a distinct (a `count(DISTINCT ...)`, a
//! `DISTINCT`, a `GROUP BY` with no aggregate) a row counts once however many
//! of its words are near, so the same answer comes from the rows themselves,
//! kept by [`WORD_WITHIN_UDF`]: whether some word of the lowercased text is
//! within the edits. That reads no word row at all, and over a
//! `split_by_non_alpha` column the term dictionary answers it (see
//! `FuzzyWord`).
//!
//! The rewrite applies only to that shape: a distinct with no aggregate over
//! the filter (through a projection, or not), the filter over an unnest of
//! one list, depth one, built by exactly that split of the lowercased text,
//! and the filter's conditions on the word being `levenshtein(word, 'target')
//! <= k` (or `< k + 1`) and optionally `word <> ''`. Nothing above the filter
//! may read the word. Its other conditions are kept beside the new one.

use std::{collections::HashMap, sync::Arc};

use arrow::{
    array::{Array, ArrayRef, AsArray, BooleanArray},
    compute::cast,
};
use arrow_schema::DataType;
use datafusion::{
    common::{
        Column, ScalarValue,
        tree_node::{Transformed, TreeNode},
    },
    error::Result as DfResult,
    logical_expr::{
        Aggregate, BinaryExpr, ColumnarValue, Expr, Filter, LogicalPlan, Operator, Projection,
        ScalarFunctionArgs, ScalarUDF, ScalarUDFImpl, Signature, Volatility,
        expr::ScalarFunction,
        utils::{conjunction, split_conjunction},
    },
    optimizer::{OptimizerConfig, OptimizerRule, optimizer::ApplyOrder},
    prelude::lit,
};

use crate::superfile::fts::fuzzy_word::FuzzyWord;

/// The filter the rewrite reads the rows by: `__word_within(text, target, max_edits)`, whether
/// some word of `lower(text)` (a run of `[a-z0-9]`) is within `max_edits` of `target`.
pub(crate) const WORD_WITHIN_UDF: &str = "__word_within";

/// The split the unnest must be of: the lowercased text's runs of other characters replaced by
/// a space, then split at the spaces.
const WORD_SEPARATORS: &str = "[^a-z0-9]+";
/// What the separators are replaced by, and what the text is then split at.
const WORD_SPACE: &str = " ";
/// The flags the replacement must carry: every run, not the first.
const EVERY_RUN: &str = "g";

/// The rewrite. Registered on the `query_sql` session ahead of the other rules of ours, so the
/// filter it leaves is pushed into the scan on the optimizer's next pass.
#[derive(Debug, Default)]
pub(crate) struct WordDistanceRewrite;

impl OptimizerRule for WordDistanceRewrite {
    fn name(&self) -> &str {
        "word_distance_rewrite"
    }

    fn apply_order(&self) -> Option<ApplyOrder> {
        Some(ApplyOrder::TopDown)
    }

    fn supports_rewrite(&self) -> bool {
        true
    }

    fn rewrite(
        &self,
        plan: LogicalPlan,
        _config: &dyn OptimizerConfig,
    ) -> DfResult<Transformed<LogicalPlan>> {
        match try_rewrite(&plan)? {
            Some(rewritten) => Ok(Transformed::yes(rewritten)),
            None => Ok(Transformed::no(plan)),
        }
    }
}

/// `plan`, a distinct over the words of a text near a target, as a distinct over the rows that
/// hold one; `None` for any other shape (see the module docs).
fn try_rewrite(plan: &LogicalPlan) -> DfResult<Option<LogicalPlan>> {
    let LogicalPlan::Aggregate(distinct) = plan else {
        return Ok(None);
    };
    if !distinct.aggr_expr.is_empty() {
        return Ok(None);
    }
    let (above, filter) = match distinct.input.as_ref() {
        LogicalPlan::Projection(above) => match above.input.as_ref() {
            LogicalPlan::Filter(filter) => (Some(above), filter),
            _ => return Ok(None),
        },
        LogicalPlan::Filter(filter) => (None, filter),
        _ => return Ok(None),
    };
    let LogicalPlan::Unnest(unnest) = filter.input.as_ref() else {
        return Ok(None);
    };
    let ([listed], [(_, unnested)], []) = (
        unnest.exec_columns.as_slice(),
        unnest.list_type_columns.as_slice(),
        unnest.struct_type_columns.as_slice(),
    ) else {
        return Ok(None);
    };
    if unnested.depth != 1 {
        return Ok(None);
    }
    let word = &unnested.output_column;
    let LogicalPlan::Projection(below) = unnest.input.as_ref() else {
        return Ok(None);
    };
    // The list the unnest reads: the one projected expression named as it is, the split of a
    // column's lowercase. No other projected expression may be the word list.
    let Some(at) = below
        .schema
        .columns()
        .iter()
        .position(|column| column == listed)
    else {
        return Ok(None);
    };
    let Some(text) = split_text_column(&below.expr[at]) else {
        return Ok(None);
    };
    // The word's conditions: one edit bound, and at most a non-empty test; the rest must not
    // read the word.
    let mut bound: Option<(String, usize)> = None;
    let mut others: Vec<Expr> = Vec::new();
    for condition in split_conjunction(&filter.predicate) {
        if !condition.column_refs().contains(word) {
            others.push(condition.clone());
        } else if is_non_empty(condition, word) {
            continue;
        } else if let (None, Some(found)) = (&bound, edit_bound(condition, word)) {
            bound = Some(found);
        } else {
            return Ok(None);
        }
    }
    let Some((target, max_edits)) = bound else {
        return Ok(None);
    };
    let Some(fuzzy) = FuzzyWord::new(&target, max_edits) else {
        return Ok(None);
    };
    let reads_word = |exprs: &[Expr]| exprs.iter().any(|e| e.column_refs().contains(word));
    if above.is_some_and(|above| reads_word(&above.expr)) || reads_word(&distinct.group_expr) {
        return Ok(None);
    }
    // The other conditions read the projection's output: put back what each name stands for,
    // so they can sit under it with the new one.
    let named: HashMap<Column, Expr> = below
        .schema
        .columns()
        .into_iter()
        .zip(&below.expr)
        .map(|(column, expr)| (column, expr.clone().unalias()))
        .collect();
    let mut conditions = others
        .into_iter()
        .map(|condition| {
            condition
                .transform(|e| match e {
                    Expr::Column(column) => match named.get(&column) {
                        Some(expr) => Ok(Transformed::yes(expr.clone())),
                        None => Ok(Transformed::no(Expr::Column(column))),
                    },
                    other => Ok(Transformed::no(other)),
                })
                .map(|t| t.data)
        })
        .collect::<DfResult<Vec<_>>>()?;
    conditions.push(word_within(text, &fuzzy));
    let Some(predicate) = conjunction(conditions) else {
        return Ok(None);
    };
    let filtered = LogicalPlan::Filter(Filter::try_new(predicate, Arc::clone(&below.input))?);
    let kept: Vec<Expr> = below
        .expr
        .iter()
        .enumerate()
        .filter(|(i, _)| *i != at)
        .map(|(_, e)| e.clone())
        .collect();
    let mut input = LogicalPlan::Projection(Projection::try_new(kept, Arc::new(filtered))?);
    if let Some(above) = above {
        input = LogicalPlan::Projection(Projection::try_new(above.expr.clone(), Arc::new(input))?);
    }
    Ok(Some(LogicalPlan::Aggregate(Aggregate::try_new(
        Arc::new(input),
        distinct.group_expr.clone(),
        Vec::new(),
    )?)))
}

/// The column `expr` splits into words, when it is
/// `string_to_array(regexp_replace(lower(column), '[^a-z0-9]+', ' ', 'g'), ' ')`, casts aside.
fn split_text_column(expr: &Expr) -> Option<Column> {
    let [replaced, space]: [Expr; 2] = call_args(expr.clone().unalias(), "string_to_array")?
        .try_into()
        .ok()?;
    if literal_str(&space)? != WORD_SPACE {
        return None;
    }
    let [lowered, separators, space, flags]: [Expr; 4] =
        call_args(replaced, "regexp_replace")?.try_into().ok()?;
    if literal_str(&separators)? != WORD_SEPARATORS
        || literal_str(&space)? != WORD_SPACE
        || literal_str(&flags)? != EVERY_RUN
    {
        return None;
    }
    let [text]: [Expr; 1] = call_args(lowered, "lower")?.try_into().ok()?;
    match uncast(text, is_text) {
        Expr::Column(column) => Some(column),
        _ => None,
    }
}

/// The arguments of `expr`, casts to text (or lists of it) aside, when it is a call of `name`.
fn call_args(expr: Expr, name: &str) -> Option<Vec<Expr>> {
    call_args_through(expr, name, is_text)
}

/// The arguments of `expr`, casts `keeps` accepts aside, when it is a call of `name`.
fn call_args_through(expr: Expr, name: &str, keeps: fn(&DataType) -> bool) -> Option<Vec<Expr>> {
    match uncast(expr, keeps) {
        Expr::ScalarFunction(call) if call.func.name() == name => Some(call.args),
        _ => None,
    }
}

/// `expr` without the casts around it to a type `keeps` accepts: the casts that leave the
/// value as it is. A cast to any other type may change the value (`TRY_CAST(body AS BIGINT)`
/// turns `007` into `7`), so it ends the match.
fn uncast(expr: Expr, keeps: fn(&DataType) -> bool) -> Expr {
    match expr {
        Expr::Cast(cast) if keeps(cast.field.data_type()) => uncast(*cast.expr, keeps),
        Expr::TryCast(cast) if keeps(cast.field.data_type()) => uncast(*cast.expr, keeps),
        other => other,
    }
}

/// Whether a cast to `data_type` leaves text, or a list of it, as it is.
fn is_text(data_type: &DataType) -> bool {
    match data_type {
        DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View => true,
        DataType::List(item) | DataType::LargeList(item) | DataType::ListView(item) => {
            is_text(item.data_type())
        }
        _ => false,
    }
}

/// Whether a cast to `data_type` leaves an edit distance as it is: an integer at least as
/// wide as the `Int32` `levenshtein` returns.
fn is_wide_integer(data_type: &DataType) -> bool {
    matches!(
        data_type,
        DataType::Int32 | DataType::Int64 | DataType::UInt32 | DataType::UInt64
    )
}

/// The value of a literal, with the casts around it applied.
fn literal_value(expr: &Expr) -> Option<ScalarValue> {
    match expr {
        Expr::Literal(value, _) => Some(value.clone()),
        Expr::Cast(cast) => literal_value(&cast.expr)?
            .cast_to(cast.field.data_type())
            .ok(),
        Expr::TryCast(cast) => literal_value(&cast.expr)?
            .cast_to(cast.field.data_type())
            .ok(),
        _ => None,
    }
}

/// A string literal's value, its casts applied.
fn literal_str(expr: &Expr) -> Option<String> {
    match literal_value(expr)? {
        ScalarValue::Utf8(Some(s))
        | ScalarValue::LargeUtf8(Some(s))
        | ScalarValue::Utf8View(Some(s)) => Some(s),
        _ => None,
    }
}

/// An integer literal's value, its casts applied.
fn literal_int(expr: &Expr) -> Option<i64> {
    match literal_value(expr) {
        Some(value) => match value {
            ScalarValue::Int8(Some(v)) => Some(i64::from(v)),
            ScalarValue::Int16(Some(v)) => Some(i64::from(v)),
            ScalarValue::Int32(Some(v)) => Some(i64::from(v)),
            ScalarValue::Int64(Some(v)) => Some(v),
            ScalarValue::UInt8(Some(v)) => Some(i64::from(v)),
            ScalarValue::UInt16(Some(v)) => Some(i64::from(v)),
            ScalarValue::UInt32(Some(v)) => Some(i64::from(v)),
            ScalarValue::UInt64(Some(v)) => i64::try_from(v).ok(),
            _ => None,
        },
        _ => None,
    }
}

/// Whether `condition` is `word <> ''`, either way round.
fn is_non_empty(condition: &Expr, word: &Column) -> bool {
    let Expr::BinaryExpr(BinaryExpr { left, op, right }) = condition else {
        return false;
    };
    let is_word = |e: &Expr| matches!(uncast(e.clone(), is_text), Expr::Column(c) if &c == word);
    let is_empty = |e: &Expr| literal_str(e).is_some_and(|s| s.is_empty());
    *op == Operator::NotEq
        && ((is_word(left) && is_empty(right)) || (is_empty(left) && is_word(right)))
}

/// The target and the most edits `condition` allows, when it bounds
/// `levenshtein(word, 'target')` (either argument order) by `<=` or `<` an integer, written
/// either way round.
fn edit_bound(condition: &Expr, word: &Column) -> Option<(String, usize)> {
    let Expr::BinaryExpr(BinaryExpr { left, op, right }) = condition else {
        return None;
    };
    // `distance OP bound`, with `bound OP' distance` turned round.
    let (distance, op, bound) = match op {
        Operator::LtEq | Operator::Lt => (left.as_ref(), *op, right.as_ref()),
        Operator::GtEq => (right.as_ref(), Operator::LtEq, left.as_ref()),
        Operator::Gt => (right.as_ref(), Operator::Lt, left.as_ref()),
        _ => return None,
    };
    let args = call_args_through(distance.clone(), "levenshtein", is_wide_integer)?;
    let [a, b] = args.as_slice() else {
        return None;
    };
    let is_word = |e: &Expr| matches!(uncast(e.clone(), is_text), Expr::Column(c) if &c == word);
    let target = match (is_word(a), is_word(b)) {
        (true, false) => literal_str(b)?,
        (false, true) => literal_str(a)?,
        _ => return None,
    };
    let bound = literal_int(bound)?;
    let max_edits = match op {
        Operator::LtEq => bound,
        _ => bound - 1,
    };
    Some((target, usize::try_from(max_edits).ok()?))
}

/// `__word_within(text, target, max_edits)` for `fuzzy`.
fn word_within(text: Column, fuzzy: &FuzzyWord) -> Expr {
    Expr::ScalarFunction(ScalarFunction::new_udf(
        Arc::new(ScalarUDF::from(WordWithin::new())),
        vec![
            Expr::Column(text),
            lit(fuzzy.target()),
            lit(fuzzy.max_edits() as u64),
        ],
    ))
}

/// The fuzzy word a `__word_within(column, 'target', max_edits)` call asks for, with its
/// column; `None` for any other expression.
pub(crate) fn word_within_call(expr: &Expr) -> Option<(&Column, FuzzyWord)> {
    let Expr::ScalarFunction(call) = expr else {
        return None;
    };
    if call.func.name() != WORD_WITHIN_UDF {
        return None;
    }
    let [Expr::Column(column), target, max_edits] = call.args.as_slice() else {
        return None;
    };
    let fuzzy = FuzzyWord::new(
        &literal_str(target)?,
        usize::try_from(literal_int(max_edits)?).ok()?,
    )?;
    Some((column, fuzzy))
}

/// The scalar function behind [`WORD_WITHIN_UDF`], evaluated row by row where the index does not
/// answer it.
#[derive(Debug, PartialEq, Eq, Hash)]
pub(crate) struct WordWithin {
    signature: Signature,
}

impl WordWithin {
    pub(crate) fn new() -> Self {
        Self {
            signature: Signature::any(3, Volatility::Immutable),
        }
    }
}

impl ScalarUDFImpl for WordWithin {
    fn name(&self) -> &str {
        WORD_WITHIN_UDF
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn return_type(&self, _arg_types: &[DataType]) -> DfResult<DataType> {
        Ok(DataType::Boolean)
    }

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> DfResult<ColumnarValue> {
        let ScalarFunctionArgs {
            args, number_rows, ..
        } = args;
        // The target and the bound are literals; anything else, a NULL included, holds for no row.
        let literal = |value: &ColumnarValue| match value {
            ColumnarValue::Scalar(scalar) => Some(Expr::Literal(scalar.clone(), None)),
            ColumnarValue::Array(_) => None,
        };
        let fuzzy = (|| {
            let target = literal_str(&literal(args.get(1)?)?)?;
            let max_edits = usize::try_from(literal_int(&literal(args.get(2)?)?)?).ok()?;
            FuzzyWord::new(&target, max_edits)
        })();
        let Some(fuzzy) = fuzzy else {
            return Ok(ColumnarValue::Scalar(ScalarValue::Boolean(None)));
        };
        let text: ArrayRef = match &args[0] {
            ColumnarValue::Array(array) => Arc::clone(array),
            ColumnarValue::Scalar(scalar) => scalar.to_array_of_size(number_rows.max(1))?,
        };
        let text = cast(&text, &DataType::LargeUtf8)?;
        let text = text.as_string::<i64>();
        let matched: BooleanArray = (0..text.len())
            .map(|i| (!text.is_null(i)).then(|| fuzzy.matches_text(text.value(i))))
            .collect();
        Ok(ColumnarValue::Array(Arc::new(matched)))
    }
}
