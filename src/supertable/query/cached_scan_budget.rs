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
//!     CachedScanExec small     0.3 GB            CachedScanExec small    0.3 GB
//!     CachedScanExec large     1.0 GB            DataSourceExec large (Parquet)
//!   1.3 GB over a 1 GB cache: nothing stays    0.3 GB kept, and read again from it
//! ```
//!
//! While they don't fit together, the scan keeping the most hands its place
//! back to the Parquet scan it stands in for. A column two scans of one
//! table both keep (a self-join's) is one copy in the cache, and counts
//! once. The rule runs before every other, so DataFusion's own rules and
//! ours see the scan the statement runs.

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

/// The bytes `scans` keep together, a column several keep counted once at
/// the most any of them takes.
fn kept_once<'a>(scans: impl Iterator<Item = &'a HashMap<(usize, String), usize>>) -> usize {
    let mut columns: HashMap<&(usize, String), usize> = HashMap::new();
    for scan in scans {
        for (column, &bytes) in scan {
            let most = columns.entry(column).or_default();
            *most = (*most).max(bytes);
        }
    }
    columns.values().copied().fold(0, usize::saturating_add)
}

impl PhysicalOptimizerRule for CachedScansWithinBudget {
    fn optimize(
        &self,
        plan: Arc<dyn ExecutionPlan>,
        _config: &ConfigOptions,
    ) -> DfResult<Arc<dyn ExecutionPlan>> {
        // Each scan of kept columns, in plan order: its cache, its bytes, and
        // what each column it keeps takes.
        let mut scans: Vec<(usize, usize, HashMap<(usize, String), usize>)> = Vec::new();
        let mut budgets: HashMap<usize, usize> = HashMap::new();
        plan.apply(|node| {
            if let Some(cached) = cached_scan(node) {
                let cache = cache_id(cached.cache());
                budgets.insert(cache, cached.cache().max_bytes());
                let columns = cached
                    .kept_columns()
                    .map(|((table, column), bytes)| ((table, column.to_owned()), bytes))
                    .collect();
                scans.push((cache, cached.kept_bytes(), columns));
                return Ok(TreeNodeRecursion::Jump);
            }
            Ok(TreeNodeRecursion::Continue)
        })?;
        if scans.len() < 2 {
            return Ok(plan);
        }
        // Per cache, give back the largest scans until the columns the rest
        // keep, each counted once, fit.
        let mut given_back = vec![false; scans.len()];
        for (&cache, &budget) in &budgets {
            let mut kept: Vec<usize> = (0..scans.len())
                .filter(|&index| scans[index].0 == cache)
                .collect();
            kept.sort_by_key(|&index| Reverse(scans[index].1));
            for at in 0..kept.len() {
                if kept_once(kept[at..].iter().map(|&index| &scans[index].2)) <= budget {
                    break;
                }
                given_back[kept[at]] = true;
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
