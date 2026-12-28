// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! Restores the sort orders and partitionings a plan's operators require,
//! when a DataFusion rule has lost the proof that they hold.
//!
//! `EnsureRequirements` leaves out of a sort any column a filter pins to one
//! value. `ProjectionPushdown` runs after it and may move a projection into
//! that filter which drops the column the pinned expression reads. The rows
//! are the same, but nothing in the plan shows the column constant any more,
//! and DataFusion's final check refuses the plan. A window partitioned by
//! `COALESCE(tag, 'zz')` under the filter `COALESCE(tag, 'zz') = 'zz'` hits
//! this.
//!
//! The rule repeats that check and, only where it fails, enforces the
//! requirements on the plan as it now stands, which sorts by the column too.
//!
//! It runs right after the first `ProjectionPushdown`. There the statement's
//! own order is still a requirement in the plan, and the rules that move
//! limits and hand a top-k's bound to its scan have yet to run: enforcing
//! after those could split a partition that carries a limit.

use std::sync::Arc;

use datafusion::{
    common::config::ConfigOptions,
    error::Result as DfResult,
    physical_optimizer::{
        PhysicalOptimizerRule, ensure_requirements::EnsureRequirements,
        sanity_checker::input_requirements_hold,
    },
    physical_plan::ExecutionPlan,
};

/// Enforces the plan's order and partitioning requirements again when they no
/// longer hold; see the module.
#[derive(Debug)]
pub(crate) struct RestoreRequirements;

impl PhysicalOptimizerRule for RestoreRequirements {
    fn optimize(
        &self,
        plan: Arc<dyn ExecutionPlan>,
        config: &ConfigOptions,
    ) -> DfResult<Arc<dyn ExecutionPlan>> {
        if input_requirements_hold(&plan) {
            return Ok(plan);
        }
        EnsureRequirements::new().optimize(plan, config)
    }

    fn name(&self) -> &str {
        "RestoreRequirements"
    }

    fn schema_check(&self) -> bool {
        true
    }
}
