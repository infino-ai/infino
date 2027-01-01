// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! [`CountedValuesFilter`]: a filter over a scan that estimates its `IN` at the
//! rows the table counts for the values keeps that estimate.
//!
//! On a scan of every file whole, a `keyword` column's `IN ('a', 'b')`, or an
//! `OR` of its values, keeps the rows the table counts for them, and the scan
//! says so. DataFusion's filter has no estimate for an `IN` on a string, so it
//! cuts the scan's rows to its default selectivity (20%) anyway, and a join
//! then compares a fifth of the real rows with its other side's:
//!
//! ```text
//!   FilterExec  few IN ('hot', 'warm')         FilterExec  (same), default 100%
//!     scan  1,800 rows (counted)                 scan  1,800 rows (counted)
//!   estimate: 360                              estimate: 1,800
//! ```
//!
//! The rule fires on a filter over the scan's meter, directly or through the
//! filters a scan that checks conjuncts over its decoded rows stacks above it,
//! when the scan counted values ([`MeteredExec::counted_values`]) and every
//! other part of the filter is an equality DataFusion estimates from the column's
//! distinct values: then the default applies to the counted values alone, and
//! is set to keep every row. It runs before `JoinSelection`, which picks the
//! side to hash from these estimates. It changes no answer: the filter still
//! checks every row.

use std::sync::Arc;

use datafusion::{
    common::{
        Statistics,
        tree_node::{Transformed, TreeNode},
    },
    config::ConfigOptions,
    error::Result as DfResult,
    logical_expr::Operator,
    physical_expr::{
        PhysicalExpr,
        expressions::{BinaryExpr, Column, InListExpr, Literal},
        split_conjunction,
    },
    physical_optimizer::PhysicalOptimizerRule,
    physical_plan::{
        ExecutionPlan, StatisticsArgs, filter::FilterExec, statistics::StatisticsContext,
    },
};

use crate::supertable::query::exec::metered_exec::MeteredExec;

/// Rule name, as DataFusion lists it in `EXPLAIN VERBOSE`.
const RULE_NAME: &str = "CountedValuesFilter";

/// The default selectivity that keeps every row.
const KEEP_EVERY_ROW: u8 = 100;

/// Keeps a scan's counted `IN` from being cut again by the filter above it;
/// see the module docs.
#[derive(Debug, Default)]
pub(crate) struct CountedValuesFilter;

impl PhysicalOptimizerRule for CountedValuesFilter {
    fn optimize(
        &self,
        plan: Arc<dyn ExecutionPlan>,
        _config: &ConfigOptions,
    ) -> DfResult<Arc<dyn ExecutionPlan>> {
        plan.transform_up(|node| {
            let Some(filter) = node.downcast_ref::<FilterExec>() else {
                return Ok(Transformed::no(node));
            };
            let Some(column) = counted_values_below(filter.input()) else {
                return Ok(Transformed::no(node));
            };
            let input = StatisticsContext::new()
                .compute(filter.input().as_ref(), &StatisticsArgs::new())?;
            let only_counted_unestimated =
                split_conjunction(filter.predicate())
                    .into_iter()
                    .all(|conjunct| {
                        values_of(conjunct, column) || estimated_equality(conjunct, &input)
                    });
            if !only_counted_unestimated {
                return Ok(Transformed::no(node));
            }
            let kept = filter.clone().with_default_selectivity(KEEP_EVERY_ROW)?;
            Ok(Transformed::yes(Arc::new(kept)))
        })
        .map(|transformed| transformed.data)
    }

    fn name(&self) -> &str {
        RULE_NAME
    }

    fn schema_check(&self) -> bool {
        true
    }
}

/// The column whose values the scan under `input` counted ([`MeteredExec::counted_values`]),
/// through the filters a scan that checks some conjuncts over its decoded rows stacks above it.
fn counted_values_below(input: &Arc<dyn ExecutionPlan>) -> Option<&str> {
    match input.downcast_ref::<FilterExec>() {
        Some(filter) => counted_values_below(filter.input()),
        None => input
            .downcast_ref::<MeteredExec>()
            .and_then(MeteredExec::counted_values),
    }
}

/// Whether `expr` keeps `column` to some string values, as the scan counts them: `column =
/// value`, a `column IN` list of them, or an `OR` of those.
fn values_of(expr: &Arc<dyn PhysicalExpr>, column: &str) -> bool {
    let is_column = |named: &Column| named.name() == column;
    let is_string = |literal: &Literal| literal.value().try_as_str().is_some();
    if let Some(list) = expr.downcast_ref::<InListExpr>() {
        return !list.negated()
            && list.expr().downcast_ref::<Column>().is_some_and(is_column)
            && list
                .list()
                .iter()
                .all(|item| item.downcast_ref::<Literal>().is_some_and(is_string));
    }
    if let Some(binary) = expr.downcast_ref::<BinaryExpr>()
        && *binary.op() == Operator::Or
    {
        return values_of(binary.left(), column) && values_of(binary.right(), column);
    }
    column_equals(expr).is_some_and(|(named, literal)| is_column(named) && is_string(literal))
}

/// Whether DataFusion estimates `expr` without its default selectivity: `column = literal` on
/// a column whose distinct values `input` gives.
fn estimated_equality(expr: &Arc<dyn PhysicalExpr>, input: &Statistics) -> bool {
    column_equals(expr)
        .and_then(|(column, _)| input.column_statistics.get(column.index()))
        .and_then(|statistics| statistics.distinct_count.get_value())
        .is_some_and(|&distinct| distinct > 0)
}

/// The column and the literal of `expr` when it is `column = literal`, either way round.
fn column_equals(expr: &Arc<dyn PhysicalExpr>) -> Option<(&Column, &Literal)> {
    let binary = expr
        .downcast_ref::<BinaryExpr>()
        .filter(|binary| *binary.op() == Operator::Eq)?;
    [
        (binary.left(), binary.right()),
        (binary.right(), binary.left()),
    ]
    .into_iter()
    .find_map(|(column, literal)| {
        Some((
            column.downcast_ref::<Column>()?,
            literal.downcast_ref::<Literal>()?,
        ))
    })
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow::datatypes::{DataType, Field, Schema};
    use datafusion::{
        config::ConfigOptions,
        logical_expr::Operator,
        physical_expr::{
            PhysicalExpr,
            expressions::{BinaryExpr, col, in_list, lit},
        },
        physical_optimizer::PhysicalOptimizerRule,
        physical_plan::{ExecutionPlan, empty::EmptyExec, filter::FilterExec},
    };

    use super::{CountedValuesFilter, KEEP_EVERY_ROW};
    use crate::supertable::query::exec::metered_exec::MeteredExec;

    /// DataFusion's default selectivity, which the rule leaves to a filter it does not fire on.
    const DEFAULT_SELECTIVITY: u8 = 20;

    fn schema() -> Schema {
        Schema::new(vec![
            Field::new("few", DataType::Utf8, true),
            Field::new("title", DataType::Utf8, true),
        ])
    }

    /// `few IN (values)`.
    fn few_in(values: Vec<Arc<dyn PhysicalExpr>>) -> Arc<dyn PhysicalExpr> {
        in_list(
            col("few", &schema()).expect("few"),
            values,
            &false,
            &schema(),
        )
        .expect("in list")
    }

    /// `title = few`, a conjunct DataFusion has no estimate for.
    fn opaque() -> Arc<dyn PhysicalExpr> {
        let schema = schema();
        Arc::new(BinaryExpr::new(
            col("title", &schema).expect("title"),
            Operator::Eq,
            col("few", &schema).expect("few"),
        ))
    }

    /// A scan's meter, marked as counting `few` when `counted`.
    fn meter(counted: bool) -> Arc<dyn ExecutionPlan> {
        let scan = Arc::new(EmptyExec::new(Arc::new(schema())));
        Arc::new(
            MeteredExec::new(scan, None).with_counted_values(counted.then(|| Arc::from("few"))),
        )
    }

    fn filter(
        predicate: Arc<dyn PhysicalExpr>,
        input: Arc<dyn ExecutionPlan>,
    ) -> Arc<dyn ExecutionPlan> {
        Arc::new(FilterExec::try_new(predicate, input).expect("filter"))
    }

    /// The default selectivity of the filter at the root of `plan` once the rule ran, and of
    /// the filter under it, if one is.
    fn selectivities(plan: Arc<dyn ExecutionPlan>) -> (u8, Option<u8>) {
        let plan = CountedValuesFilter
            .optimize(plan, &ConfigOptions::default())
            .expect("optimize");
        let root = plan.downcast_ref::<FilterExec>().expect("a filter");
        let under = root.input().downcast_ref::<FilterExec>();
        (
            root.default_selectivity(),
            under.map(FilterExec::default_selectivity),
        )
    }

    #[test]
    fn a_filter_keeps_the_rows_a_scan_counted_for_its_values_and_nothing_else() {
        let hot_or_warm = || few_in(vec![lit("hot"), lit("warm")]);
        // Over the scan, and over a filter of conjuncts checked over decoded rows.
        assert_eq!(
            selectivities(filter(hot_or_warm(), meter(true))),
            (KEEP_EVERY_ROW, None)
        );
        assert_eq!(
            selectivities(filter(hot_or_warm(), filter(opaque(), meter(true)))),
            (KEEP_EVERY_ROW, Some(DEFAULT_SELECTIVITY))
        );
        let both = Arc::new(BinaryExpr::new(hot_or_warm(), Operator::And, opaque()));
        let title_in = in_list(
            col("title", &schema()).expect("title"),
            vec![lit("hot"), lit("warm")],
            &false,
            &schema(),
        )
        .expect("in list");
        for (why, plan) in [
            (
                "a conjunct DataFusion cannot estimate",
                filter(both, meter(true)),
            ),
            (
                "a scan that counted nothing",
                filter(hot_or_warm(), meter(false)),
            ),
            (
                "values of a column the scan did not count",
                filter(title_in, meter(true)),
            ),
        ] {
            assert_eq!(selectivities(plan), (DEFAULT_SELECTIVITY, None), "{why}");
        }
    }
}
