// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! [`LimitedGroupsByKeys`]: a `GROUP BY ... LIMIT k` with no `ORDER BY`
//! aggregates only the rows of the first `k` groups it finds.
//!
//! SQL lets such a statement return any `k` groups, each with its whole
//! aggregate. Planned as written, it aggregates every group first and keeps
//! `k` of them after: on a key of millions of values, a hash table of
//! millions of groups for ten answers. The rule plans it as:
//!
//! ```text
//!   Limit k                           Limit k
//!     Aggregate keys, aggs              Aggregate keys, aggs
//!       input                             LeftSemi join on keys (null = null)
//!                                           input
//!                                           Limit k
//!                                             Aggregate keys (no aggregate)
//!                                               input
//! ```
//!
//! The first `k` distinct keys stop the input early (DataFusion's limited
//! distinct aggregation), and the aggregate then sees only the rows holding
//! one of them, every such row, so each group's aggregate is whole. Keys
//! match with null equal to null, as `GROUP BY` groups them.
//!
//! The input is read twice, so it must give the same rows both times: the
//! rule fires only on an input of one table's scan, filters, projections and
//! aliases, none of them holding a volatile expression, and the scan not
//! stopping early. The keys must be columns of the table.
//!
//! Reading the input twice pays only when the groups are many: with fewer
//! groups than `k` the first keys never stop the input, and over a few
//! thousand groups the plain aggregate's hash table is cheap anyway. So the
//! rule fires only when the manifest's statistics estimate at least
//! [`MANY_GROUPS`] groups (the product of the keys' distinct counts), and
//! more than the limit allows; with no estimate it leaves the statement as
//! written.

use std::sync::Arc;

use datafusion::{
    common::{
        Column, NullEquality,
        tree_node::{Transformed, TreeNode, TreeNodeRecursion},
    },
    error::Result as DfResult,
    logical_expr::{
        Aggregate, Expr, FetchType, JoinType, Limit, LogicalPlan, LogicalPlanBuilder, Projection,
        SkipType,
    },
    optimizer::{OptimizerConfig, OptimizerRule, optimizer::ApplyOrder},
};

use super::covered_agg::supertable_provider;

/// Rule name, as DataFusion lists it in `EXPLAIN VERBOSE`.
const RULE_NAME: &str = "limited_groups_by_keys";

/// The alias the first keys are read under, so the join names each side's
/// columns apart.
const KEYS_ALIAS: &str = "__limited_group_keys";

/// The fewest groups the keys must be estimated to form for the rule to
/// fire: below this, a hash table of every group costs less than reading the
/// input a second time.
const MANY_GROUPS: usize = 1 << 16;

/// The rows a statement keeps must be at most this fraction of the groups
/// estimated: the rule reads the input a second time to save aggregating
/// the groups past the limit, which saves little when most groups are kept.
const GROUPS_PER_ANSWER: usize = 16;

/// Plans a `GROUP BY ... LIMIT k` with no `ORDER BY` as the aggregate of the
/// first `k` groups' rows; see the module docs.
#[derive(Debug, Default)]
pub(crate) struct LimitedGroupsByKeys;

impl OptimizerRule for LimitedGroupsByKeys {
    fn name(&self) -> &str {
        RULE_NAME
    }

    fn apply_order(&self) -> Option<ApplyOrder> {
        Some(ApplyOrder::TopDown)
    }

    fn rewrite(
        &self,
        plan: LogicalPlan,
        _config: &dyn OptimizerConfig,
    ) -> DfResult<Transformed<LogicalPlan>> {
        let LogicalPlan::Limit(limit) = &plan else {
            return Ok(Transformed::no(plan));
        };
        match limited_groups(limit)? {
            Some(rewritten) => Ok(Transformed::yes(rewritten)),
            None => Ok(Transformed::no(plan)),
        }
    }
}

/// `limit` rewritten, when it sits over a grouped aggregate the rule serves
/// (directly or through a projection); `None` otherwise.
fn limited_groups(limit: &Limit) -> DfResult<Option<LogicalPlan>> {
    let (SkipType::Literal(skip), FetchType::Literal(Some(fetch))) =
        (limit.get_skip_type()?, limit.get_fetch_type()?)
    else {
        return Ok(None);
    };
    let (projection, aggregate) = match limit.input.as_ref() {
        LogicalPlan::Aggregate(aggregate) => (None, aggregate),
        LogicalPlan::Projection(projection) => match projection.input.as_ref() {
            LogicalPlan::Aggregate(aggregate) => (Some(projection), aggregate),
            _ => return Ok(None),
        },
        _ => return Ok(None),
    };
    let Some(keys) = key_columns(aggregate) else {
        return Ok(None);
    };
    if !reads_the_same_rows_twice(&aggregate.input)? {
        return Ok(None);
    }
    let answers = skip.saturating_add(fetch);
    match estimated_groups(&aggregate.input, &keys) {
        Some(groups)
            if groups >= MANY_GROUPS && answers.saturating_mul(GROUPS_PER_ANSWER) <= groups => {}
        _ => return Ok(None),
    }
    let first_keys = LogicalPlanBuilder::from(aggregate.input.as_ref().clone())
        .aggregate(
            keys.iter().cloned().map(Expr::Column).collect::<Vec<_>>(),
            Vec::<Expr>::new(),
        )?
        .limit(0, Some(answers))?
        .alias(KEYS_ALIAS)?
        .build()?;
    let first_key_columns: Vec<Column> = keys
        .iter()
        .map(|key| Column::new(Some(KEYS_ALIAS), key.name.clone()))
        .collect();
    let rows_of_first_keys = LogicalPlanBuilder::from(aggregate.input.as_ref().clone())
        .join_detailed(
            first_keys,
            JoinType::LeftSemi,
            (keys.clone(), first_key_columns),
            None,
            NullEquality::NullEqualsNull,
        )?
        .build()?;
    let aggregated = LogicalPlan::Aggregate(Aggregate::try_new(
        Arc::new(rows_of_first_keys),
        aggregate.group_expr.clone(),
        aggregate.aggr_expr.clone(),
    )?);
    let below_limit = match projection {
        Some(projection) => LogicalPlan::Projection(Projection::try_new(
            projection.expr.clone(),
            Arc::new(aggregated),
        )?),
        None => aggregated,
    };
    Ok(Some(LogicalPlan::Limit(Limit {
        skip: limit.skip.clone(),
        fetch: limit.fetch.clone(),
        input: Arc::new(below_limit),
    })))
}

/// The columns `aggregate` groups by, when every key is a column and it
/// computes at least one aggregate (one with none is a `DISTINCT`, which
/// DataFusion already stops early under a `LIMIT`); `None` otherwise, and for
/// grouping sets.
fn key_columns(aggregate: &Aggregate) -> Option<Vec<Column>> {
    if aggregate.aggr_expr.is_empty() || aggregate.group_expr.is_empty() {
        return None;
    }
    aggregate
        .group_expr
        .iter()
        .map(|expr| match expr {
            Expr::Column(column) => Some(column.clone()),
            _ => None,
        })
        .collect()
}

/// How many groups `keys` form over `input`, estimated as the product of
/// each key's distinct count in the one table `input` scans; `None` when
/// `input` scans anything but one of our tables, a key has no estimate (one
/// a projection renamed, say), or a `WHERE` filters the rows: the counts are
/// the whole table's, and a selective `WHERE` leaves far fewer groups.
fn estimated_groups(input: &LogicalPlan, keys: &[Column]) -> Option<usize> {
    let mut scans = Vec::new();
    let mut filtered = false;
    input
        .apply(|node| {
            match node {
                LogicalPlan::TableScan(scan) => {
                    filtered |= !scan.filters.is_empty();
                    scans.push(scan);
                }
                LogicalPlan::Filter(_) => filtered = true,
                _ => {}
            }
            Ok(TreeNodeRecursion::Continue)
        })
        .ok()?;
    let [scan] = scans.as_slice() else {
        return None;
    };
    if filtered {
        return None;
    }
    let provider = supertable_provider(&scan.source)?;
    let names: Vec<&str> = keys.iter().map(|key| key.name.as_str()).collect();
    let estimates = provider.distinct_estimates(&names)?;
    Some(estimates.into_iter().fold(1usize, usize::saturating_mul))
}

/// Whether `plan` gives the same rows each time it runs: built only of
/// scans that read every row they match, filters, projections and aliases,
/// none of them holding a volatile expression.
fn reads_the_same_rows_twice(plan: &LogicalPlan) -> DfResult<bool> {
    let mut same = true;
    plan.apply(|node| {
        let plain = match node {
            LogicalPlan::TableScan(scan) => scan.fetch.is_none(),
            LogicalPlan::Filter(_) | LogicalPlan::Projection(_) | LogicalPlan::SubqueryAlias(_) => {
                true
            }
            _ => false,
        };
        let stable = plain && !node.expressions().iter().any(Expr::is_volatile);
        same &= stable;
        Ok(match stable {
            true => TreeNodeRecursion::Continue,
            false => TreeNodeRecursion::Stop,
        })
    })?;
    Ok(same)
}
