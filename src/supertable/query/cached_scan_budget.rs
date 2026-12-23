// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! [`CachedScansWithinBudget`]: the scans of kept decoded columns in one
//! statement keep no more than their cache holds, together.
//!
//! A scan reads through the cache only when the columns it keeps fit it
//! (`CachedScanExec::try_new`), but a statement can hold several such scans:
//! a join of two tables, each of whose columns fits alone. Kept together they
//! don't, so each scan pushes out the columns the other kept, and every run
//! of the statement decodes all of them again, keeping nothing for the next,
//! where the Parquet scan would decode only what it reads:
//!
//! ```text
//!   HashJoinExec                               HashJoinExec
//!     CachedScanExec orders    0.3 GB            CachedScanExec orders   0.3 GB
//!     CachedScanExec lineitem  1.0 GB            DataSourceExec lineitem (Parquet)
//!   1.3 GB over a 1 GB cache: nothing stays    0.3 GB kept, and read again from it
//! ```
//!
//! While they don't fit together, the scan keeping the most hands its place
//! back to the Parquet scan it stands in for. The rule runs before every
//! other, so DataFusion's own rules and ours see the scan the statement runs.
//!
//! [`MatchesOnlyNeedAWhere`]: a scan whose columns don't fit the cache at all
//! stands in for the Parquet scan only to keep the rows its `WHERE` matches.
//! Once the plan's filters have settled, one that checks no `WHERE` whose
//! matches can be kept hands its place back.

use std::{cmp::Reverse, collections::HashMap, sync::Arc};

use datafusion::{
    common::tree_node::{Transformed, TreeNode, TreeNodeRecursion},
    config::ConfigOptions,
    error::Result as DfResult,
    physical_optimizer::PhysicalOptimizerRule,
    physical_plan::ExecutionPlan,
};

use crate::supertable::query::{
    column_cache::DecodedColumnCache,
    exec::{cached_scan_exec::CachedScanExec, metered_exec::MeteredExec},
};

/// Rule name, as DataFusion lists it in `EXPLAIN VERBOSE`.
const RULE_NAME: &str = "CachedScansWithinBudget";

/// Hands the largest scans of kept columns back to the Parquet scan until
/// the rest fit their cache together; see the module docs.
#[derive(Debug, Default)]
pub(crate) struct CachedScansWithinBudget;

/// Hands a scan that keeps only matches back to the Parquet scan when it
/// checks no `WHERE` whose matches it can keep; see the module docs.
#[derive(Debug, Default)]
pub(crate) struct MatchesOnlyNeedAWhere;

/// [`MatchesOnlyNeedAWhere`]'s name, as DataFusion lists it in `EXPLAIN
/// VERBOSE`.
const MATCHES_ONLY_RULE_NAME: &str = "MatchesOnlyNeedAWhere";

impl PhysicalOptimizerRule for MatchesOnlyNeedAWhere {
    fn optimize(
        &self,
        plan: Arc<dyn ExecutionPlan>,
        _config: &ConfigOptions,
    ) -> DfResult<Arc<dyn ExecutionPlan>> {
        plan.transform_down(|node| {
            let Some(cached) = cached_scan(&node) else {
                return Ok(Transformed::no(node));
            };
            match cached.keeps_columns() || cached.keeps_matches() {
                true => Ok(Transformed::new(node, false, TreeNodeRecursion::Jump)),
                false => Ok(Transformed::new(
                    Arc::clone(cached.parquet()),
                    true,
                    TreeNodeRecursion::Jump,
                )),
            }
        })
        .map(|t| t.data)
    }

    fn name(&self) -> &str {
        MATCHES_ONLY_RULE_NAME
    }

    fn schema_check(&self) -> bool {
        true
    }
}

/// The scan of kept columns `node` is, through its meter or not.
fn cached_scan(node: &Arc<dyn ExecutionPlan>) -> Option<&CachedScanExec> {
    match node.downcast_ref::<MeteredExec>() {
        Some(meter) => meter.input().downcast_ref::<CachedScanExec>(),
        None => node.downcast_ref::<CachedScanExec>(),
    }
}

/// A cache, by its address: the scans of one table share their table's.
fn cache_id(cache: &Arc<DecodedColumnCache>) -> usize {
    Arc::as_ptr(cache) as usize
}

impl PhysicalOptimizerRule for CachedScansWithinBudget {
    fn optimize(
        &self,
        plan: Arc<dyn ExecutionPlan>,
        _config: &ConfigOptions,
    ) -> DfResult<Arc<dyn ExecutionPlan>> {
        // Each scan of kept columns, in plan order, with its cache and bytes.
        let mut scans: Vec<(usize, usize, usize)> = Vec::new();
        let mut budgets: HashMap<usize, usize> = HashMap::new();
        plan.apply(|node| {
            if let Some(cached) = cached_scan(node) {
                let cache = cache_id(cached.cache());
                budgets.insert(cache, cached.cache().max_bytes());
                scans.push((scans.len(), cache, cached.kept_bytes()));
                return Ok(TreeNodeRecursion::Jump);
            }
            Ok(TreeNodeRecursion::Continue)
        })?;
        if scans.len() < 2 {
            return Ok(plan);
        }
        // Per cache, give back the largest scans until the rest fit.
        let mut given_back = vec![false; scans.len()];
        for (&cache, &budget) in &budgets {
            let mut kept: Vec<&(usize, usize, usize)> =
                scans.iter().filter(|(_, c, _)| *c == cache).collect();
            let mut total: usize = kept.iter().map(|(_, _, bytes)| bytes).sum();
            kept.sort_by_key(|(_, _, bytes)| Reverse(*bytes));
            for &&(index, _, bytes) in &kept {
                if total <= budget {
                    break;
                }
                given_back[index] = true;
                total -= bytes;
            }
        }
        if !given_back.contains(&true) {
            return Ok(plan);
        }
        let mut next = 0;
        plan.transform_down(|node| {
            let Some(cached) = cached_scan(&node) else {
                return Ok(Transformed::no(node));
            };
            let index = next;
            next += 1;
            match given_back[index] {
                true => Ok(Transformed::new(
                    Arc::clone(cached.parquet()),
                    true,
                    TreeNodeRecursion::Jump,
                )),
                false => Ok(Transformed::new(node, false, TreeNodeRecursion::Jump)),
            }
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
