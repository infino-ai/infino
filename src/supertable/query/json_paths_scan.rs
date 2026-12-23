// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! [`JsonPathsIntoScan`]: a JSON function call on a column that stores its
//! paths typed is computed in the scan, where each file reads it from its
//! typed column.
//!
//! DataFusion moves every `json_get_*` call with literal keys into a
//! projection right above the scan. For a projection, an aggregate, a group
//! key or a sort, that projection lands in the scan itself. For a filter it
//! stays above the scan's meter and the round-robin repartition that spreads
//! the scan's batches, so every row the scan hands up is parsed there, typed
//! path or not:
//!
//! ```text
//!   FilterExec  v < -100                     FilterExec  v < -100
//!     ProjectionExec  json_get_float(doc,'f')    MeteredExec
//!       MeteredExec                                RepartitionExec  round robin
//!         RepartitionExec  round robin               DataSourceExec  projection=
//!           DataSourceExec  projection=[doc]           [json_get_float(doc,'f')]
//! ```
//!
//! Moved into the scan, the call is rewritten per file by the scan's
//! expression adapter (`schema_adapter`): a file that types the path reads
//! its column, and a file that does not parses, as it would have above. The
//! answer is the same either way. The rule fires only on a scan of a table
//! that stores some column's paths typed, through that scan's meter, and only
//! for a projection that calls a JSON function on such a column: anywhere
//! else, parsing above the repartition spreads it over more partitions.

use std::sync::Arc;

use datafusion::{
    common::tree_node::{Transformed, TreeNode, TreeNodeRecursion},
    config::ConfigOptions,
    datasource::source::DataSourceExec,
    error::Result as DfResult,
    physical_expr::{PhysicalExpr, ScalarFunctionExpr, expressions::Column},
    physical_optimizer::PhysicalOptimizerRule,
    physical_plan::{
        ExecutionPlan, Partitioning, projection::ProjectionExec, repartition::RepartitionExec,
        replace_children_if_necessary,
    },
};

use crate::supertable::query::exec::metered_exec::MeteredExec;

/// Rule name, as DataFusion lists it in `EXPLAIN VERBOSE`.
const RULE_NAME: &str = "JsonPathsIntoScan";

/// The JSON functions a typed path can answer.
const JSON_FUNCTIONS: [&str; 4] = [
    "json_get_int",
    "json_get_float",
    "json_get_bool",
    "json_get_str",
];

/// Moves a projection of JSON function calls on typed columns into the scan;
/// see the module docs.
#[derive(Debug, Default)]
pub(crate) struct JsonPathsIntoScan;

impl PhysicalOptimizerRule for JsonPathsIntoScan {
    fn optimize(
        &self,
        plan: Arc<dyn ExecutionPlan>,
        _config: &ConfigOptions,
    ) -> DfResult<Arc<dyn ExecutionPlan>> {
        plan.transform_up(|node| {
            let Some(projection) = node.downcast_ref::<ProjectionExec>() else {
                return Ok(Transformed::no(node));
            };
            let meter_node = projection.input();
            let Some(meter) = meter_node.downcast_ref::<MeteredExec>() else {
                return Ok(Transformed::no(node));
            };
            let Some(typed) = meter.typed_json() else {
                return Ok(Transformed::no(node));
            };
            let calls_typed = projection
                .expr()
                .iter()
                .any(|e| calls_json_on(&e.expr, typed));
            if !calls_typed {
                return Ok(Transformed::no(node));
            }
            // Through a round-robin spread, which keeps the scan's schema,
            // and nothing else.
            let (spread, scan_node) = match meter.input().downcast_ref::<RepartitionExec>() {
                Some(r) if matches!(r.partitioning(), Partitioning::RoundRobinBatch(_)) => {
                    (Some(meter.input()), r.input())
                }
                Some(_) => return Ok(Transformed::no(node)),
                None => (None, meter.input()),
            };
            let Some(scan) = scan_node.downcast_ref::<DataSourceExec>() else {
                return Ok(Transformed::no(node));
            };
            let Some(projected) = scan.try_swapping_with_projection(projection)? else {
                return Ok(Transformed::no(node));
            };
            let spread = match spread {
                Some(spread) => replace_children_if_necessary(Arc::clone(spread), vec![projected])?,
                None => projected,
            };
            Ok(Transformed::yes(replace_children_if_necessary(
                Arc::clone(meter_node),
                vec![spread],
            )?))
        })
        .map(|t| t.data)
    }

    fn name(&self) -> &str {
        RULE_NAME
    }

    fn schema_check(&self) -> bool {
        true
    }
}

/// Whether `expr` calls a JSON function on a column named in `typed`.
fn calls_json_on(expr: &Arc<dyn PhysicalExpr>, typed: &[String]) -> bool {
    let mut found = false;
    let _ = expr.apply(|e| {
        let on_typed = e
            .downcast_ref::<ScalarFunctionExpr>()
            .filter(|call| JSON_FUNCTIONS.contains(&call.name()))
            .and_then(|call| call.args().first())
            .and_then(|document| document.downcast_ref::<Column>())
            .is_some_and(|column| typed.iter().any(|t| t == column.name()));
        found |= on_typed;
        Ok(if found {
            TreeNodeRecursion::Stop
        } else {
            TreeNodeRecursion::Continue
        })
    });
    found
}
