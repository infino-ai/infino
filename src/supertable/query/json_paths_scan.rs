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

use std::{
    collections::{BTreeSet, HashMap},
    sync::{Arc, Mutex, PoisonError},
};

use datafusion::{
    common::tree_node::{Transformed, TreeNode, TreeNodeRecursion},
    config::ConfigOptions,
    datasource::{physical_plan::FileScanConfig, source::DataSourceExec},
    error::Result as DfResult,
    physical_expr::{PhysicalExpr, ScalarFunctionExpr, expressions::Column},
    physical_optimizer::PhysicalOptimizerRule,
    physical_plan::{
        ExecutionPlan, Partitioning, projection::ProjectionExec, repartition::RepartitionExec,
        replace_children_if_necessary,
    },
};

use crate::{
    superfile::json_paths_overflow::VirtualPaths,
    supertable::query::{exec::metered_exec::MeteredExec, schema_adapter::json_key_call},
};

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

/// The JSON paths one scan calls a JSON function on, on the scanned table's
/// columns that store their paths typed: what each file's reader builds a
/// typed file for when the file overflows those paths
/// (`SuperfileReader::overflow_typed_paths`). Filled by [`RecordJsonCalls`]
/// once the plan is final; empty until then, and for a scan that calls none.
#[derive(Debug, Default)]
pub(crate) struct ScanJsonCalls {
    /// The table ids of the columns that store their paths typed, by name.
    columns: HashMap<String, u32>,
    /// `(table id, encoded path)`, sorted.
    paths: Mutex<Arc<[(u32, String)]>>,
    /// The typed file built for those paths of each file the scan has
    /// spliced one into, by the file's location. Kept for the scan: a file's
    /// footer names the built file's bytes, which every later reader of the
    /// file in the scan must serve, whatever the superfile's reader has
    /// let go of since.
    built: Mutex<HashMap<String, Option<Arc<VirtualPaths>>>>,
}

impl ScanJsonCalls {
    /// For a scan of a table whose columns `columns` (name and table id)
    /// store their paths typed.
    pub(crate) fn new(columns: impl IntoIterator<Item = (String, u32)>) -> Self {
        Self {
            columns: columns.into_iter().collect(),
            paths: Mutex::new(Arc::from([])),
            built: Mutex::new(HashMap::new()),
        }
    }

    /// The typed file a reader of `file` in this scan took, if one has.
    pub(crate) fn built(&self, file: &str) -> Option<Option<Arc<VirtualPaths>>> {
        self.built
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get(file)
            .cloned()
    }

    /// Keep `built` as the typed file of `file` for the rest of the scan,
    /// unless a reader kept one first; the one kept.
    pub(crate) fn keep(
        &self,
        file: &str,
        built: Option<Arc<VirtualPaths>>,
    ) -> Option<Arc<VirtualPaths>> {
        self.built
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .entry(file.to_owned())
            .or_insert(built)
            .clone()
    }

    /// The paths recorded.
    pub(crate) fn paths(&self) -> Arc<[(u32, String)]> {
        Arc::clone(&self.paths.lock().unwrap_or_else(PoisonError::into_inner))
    }

    /// Record the calls in `exprs`.
    fn record<'a>(&self, exprs: impl IntoIterator<Item = &'a Arc<dyn PhysicalExpr>>) {
        let mut found = BTreeSet::new();
        for expr in exprs {
            let _ = expr.apply(|e| {
                if let Some(call) = json_key_call(e)
                    && let Some(&id) = self.columns.get(call.column)
                {
                    found.insert((id, call.path));
                }
                Ok(TreeNodeRecursion::Continue)
            });
        }
        *self.paths.lock().unwrap_or_else(PoisonError::into_inner) =
            found.into_iter().collect::<Vec<_>>().into();
    }
}

/// Rule name, as DataFusion lists it in `EXPLAIN VERBOSE`.
const RECORD_RULE_NAME: &str = "RecordJsonCalls";

/// Records, on each scan of a table that stores some column's paths typed,
/// the JSON function calls the scan computes: in its projection, which
/// [`JsonPathsIntoScan`] and DataFusion's own pushdown fill, and in its
/// filter. Runs after both, so it sees the calls where the scan computes
/// them. Changes no plan.
#[derive(Debug, Default)]
pub(crate) struct RecordJsonCalls;

impl PhysicalOptimizerRule for RecordJsonCalls {
    fn optimize(
        &self,
        plan: Arc<dyn ExecutionPlan>,
        _config: &ConfigOptions,
    ) -> DfResult<Arc<dyn ExecutionPlan>> {
        plan.apply(|node| {
            let Some(meter) = node.downcast_ref::<MeteredExec>() else {
                return Ok(TreeNodeRecursion::Continue);
            };
            let Some(calls) = meter.json_calls() else {
                return Ok(TreeNodeRecursion::Continue);
            };
            let mut scan = meter.input();
            if let Some(spread) = scan.downcast_ref::<RepartitionExec>() {
                scan = spread.input();
            }
            let config = scan
                .downcast_ref::<DataSourceExec>()
                .and_then(|scan| scan.data_source().downcast_ref::<FileScanConfig>());
            if let Some(config) = config {
                let source = config.file_source();
                let filter = source.filter();
                let projection = source.projection().into_iter().flat_map(|p| p.iter());
                calls.record(projection.map(|p| &p.expr).chain(filter.as_ref()));
            }
            Ok(TreeNodeRecursion::Continue)
        })?;
        Ok(plan)
    }

    fn name(&self) -> &str {
        RECORD_RULE_NAME
    }

    fn schema_check(&self) -> bool {
        true
    }
}
