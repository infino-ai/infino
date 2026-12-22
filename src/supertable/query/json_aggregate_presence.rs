// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! Aggregates of a JSON value, read only from the rows holding its path.
//!
//! `COUNT`, `SUM`, `MIN`, `MAX` and `AVG` of an expression skip the rows
//! where it is NULL, and a JSON function is NULL wherever its path holds no
//! value of its type. So an ungrouped aggregate whose every output reads the
//! same `json_get_*` call on a column indexed with `json_path` answers the
//! same over the rows where the call is not NULL:
//!
//! ```text
//! Aggregate(avg(v))                       Aggregate(avg(v))
//!   └─ Projection(json_get_int(doc,       └─ Filter(v IS NOT NULL)
//!        'a', 'b') AS v)          →            └─ Projection(json_get_int(doc, 'a', 'b') AS v)
//!        └─ TableScan                               └─ TableScan(filters: json_get_int(doc, 'a', 'b') IS NOT NULL)
//! ```
//!
//! A call the optimizer computes in a projection under the aggregate is read
//! through that projection: the filter reads the column it computes, so the
//! call runs once a row, and the scan is handed the filter as the call, as
//! DataFusion hands it a `WHERE` clause it can bound. There the index looks
//! it up as the path's presence (see `json_index`): a superfile
//! whose blooms lack the path is skipped, and one where few rows hold it
//! reads, and parses, only those rows.
//!
//! Only an aggregate with no grouping is rewritten: a group whose rows all
//! read NULL would vanish under the filter, where it answers NULL without
//! it. An ungrouped aggregate answers one row either way.

use std::sync::Arc;

use datafusion::{
    catalog::TableProvider,
    common::tree_node::{Transformed, TreeNode},
    datasource::DefaultTableSource,
    error::Result as DfResult,
    logical_expr::{
        Aggregate, Expr, Filter, LogicalPlan, Projection, TableProviderFilterPushDown, TableScan,
        expr::AggregateFunction, utils::split_conjunction,
    },
    optimizer::{OptimizerConfig, OptimizerRule, optimizer::ApplyOrder},
};

use crate::supertable::query::provider::SupertableProvider;

/// The aggregates that skip their argument's nulls.
const NULL_SKIPPING: [&str; 5] = ["count", "sum", "min", "max", "avg"];

/// Filters an ungrouped aggregate of one JSON value to the rows where the
/// value is not NULL (see the module docs).
#[derive(Debug, Default)]
pub(crate) struct AggregatePathPresence;

impl OptimizerRule for AggregatePathPresence {
    fn name(&self) -> &str {
        "aggregate_path_presence"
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
        let LogicalPlan::Aggregate(agg) = &plan else {
            return Ok(Transformed::no(plan));
        };
        let Some(value) = aggregated_value(agg) else {
            return Ok(Transformed::no(plan));
        };
        let Some(under) = Under::of(agg.input.as_ref()) else {
            return Ok(Transformed::no(plan));
        };
        // The value as the projection computes it, when the optimizer moved
        // a call the outputs share into one.
        let computed = under.computed(value);
        let present = value.clone().is_not_null();
        let computed_present = computed.clone().is_not_null();
        let indexed = under
            .scan
            .source
            .downcast_ref::<DefaultTableSource>()
            .and_then(|source| source.table_provider.downcast_ref::<SupertableProvider>())
            .is_some_and(|provider| {
                provider.reads_indexed_json_value(computed)
                    && provider
                        .supports_filters_pushdown(&[&computed_present])
                        .is_ok_and(|support| {
                            support
                                .iter()
                                .all(|s| *s != TableProviderFilterPushDown::Unsupported)
                        })
            });
        // Filtered already, by this rule on an earlier pass or by the query,
        // above the projection or in the scan.
        let filtered = under
            .filters
            .into_iter()
            .chain(&under.scan.filters)
            .flat_map(split_conjunction)
            .any(|filter| *filter == present || *filter == computed_present);
        if !indexed || filtered {
            return Ok(Transformed::no(plan));
        }
        // The filter reads the value the aggregate does, computed once; the
        // scan is handed it as the call, which a filter above a projection of
        // the call never reaches by pushdown.
        let input = agg.input.as_ref().clone().transform_up(|node| match node {
            LogicalPlan::TableScan(mut scan) => {
                scan.filters.push(computed_present.clone());
                Ok(Transformed::yes(LogicalPlan::TableScan(scan)))
            }
            node => Ok(Transformed::no(node)),
        })?;
        let input = LogicalPlan::Filter(Filter::try_new(present, Arc::new(input.data))?);
        let rewritten = Aggregate::try_new(
            Arc::new(input),
            agg.group_expr.clone(),
            agg.aggr_expr.clone(),
        )?;
        Ok(Transformed::yes(LogicalPlan::Aggregate(rewritten)))
    }
}

/// The one expression every output of `agg` aggregates, when `agg` has no
/// grouping and each output is one of [`NULL_SKIPPING`] over it, or over a
/// cast of it (a cast of NULL is NULL, and of a value is a value or an
/// error, which the filter does not change). `None` otherwise.
fn aggregated_value(agg: &Aggregate) -> Option<&Expr> {
    if !agg.group_expr.is_empty() || agg.aggr_expr.is_empty() {
        return None;
    }
    let mut value: Option<&Expr> = None;
    for output in &agg.aggr_expr {
        let Expr::AggregateFunction(AggregateFunction { func, params }) = unaliased(output) else {
            return None;
        };
        if !NULL_SKIPPING.contains(&func.name()) || params.distinct || params.args.len() != 1 {
            return None;
        }
        let arg = uncast(&params.args[0]);
        match value {
            None => value = Some(arg),
            Some(seen) if seen == arg => {}
            Some(_) => return None,
        }
    }
    value
}

/// The table scan under an aggregate's input: through a filter, a
/// projection and a filter under it, each there or not.
pub(crate) struct Under<'a> {
    /// The predicates of the filters on the way.
    pub(crate) filters: Vec<&'a Expr>,
    projection: Option<&'a Projection>,
    pub(crate) scan: &'a TableScan,
}

impl<'a> Under<'a> {
    pub(crate) fn of(input: &'a LogicalPlan) -> Option<Self> {
        let mut node = input;
        let mut filters = Vec::new();
        if let LogicalPlan::Filter(filter) = node {
            filters.push(&filter.predicate);
            node = filter.input.as_ref();
        }
        let mut projection = None;
        if let LogicalPlan::Projection(p) = node {
            projection = Some(p);
            node = p.input.as_ref();
        }
        if let LogicalPlan::Filter(filter) = node {
            filters.push(&filter.predicate);
            node = filter.input.as_ref();
        }
        match node {
            LogicalPlan::TableScan(scan) => Some(Self {
                filters,
                projection,
                scan,
            }),
            _ => None,
        }
    }

    /// `value`, a column the projection computes, as the expression that
    /// computes it, less a cast around it; `value` itself otherwise.
    pub(crate) fn computed(&self, value: &'a Expr) -> &'a Expr {
        uncast(self.projected(value))
    }

    /// `value`, a column the projection computes, as the expression that
    /// computes it, cast and all; `value` itself otherwise.
    pub(crate) fn projected(&self, value: &'a Expr) -> &'a Expr {
        let (Expr::Column(column), Some(projection)) = (value, self.projection) else {
            return value;
        };
        projection
            .schema
            .maybe_index_of_column(column)
            .map_or(value, |i| unaliased(&projection.expr[i]))
    }
}

pub(crate) fn unaliased(mut expr: &Expr) -> &Expr {
    while let Expr::Alias(alias) = expr {
        expr = alias.expr.as_ref();
    }
    expr
}

fn uncast(expr: &Expr) -> &Expr {
    match expr {
        Expr::Cast(cast) => cast.expr.as_ref(),
        Expr::TryCast(cast) => cast.expr.as_ref(),
        expr => expr,
    }
}
