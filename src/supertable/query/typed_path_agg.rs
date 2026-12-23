// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! `MIN`, `MAX` and `COUNT` of a JSON value on a typed path, answered from
//! the typed column's statistics.
//!
//! A superfile that types a JSON column's paths stores each typed path as a
//! Parquet column of its own, whose column chunks carry the column's least
//! and greatest value and its null count (see `superfile::json_paths_scan`).
//! Where the superfile answers `json_get_int`, `json_get_float` or
//! `json_get_bool` on the path from that column, the function's `MIN`,
//! `MAX` and `COUNT` over the superfile's rows are those statistics, so an
//! ungrouped aggregate of one such call with no filter is answered as
//! promoted columns are from the manifest's statistics
//! (`covered_agg`): each superfile the statistics answer contributes them as
//! literals, and the rest are scanned and combined with them:
//!
//! ```text
//! Projection(greatest(max_resid, <max of the answered superfiles>))
//!   └─ Aggregate(max(json_get_int(doc, 'a')) AS max_resid)
//!        └─ TableScan(the superfiles the statistics do not answer)
//! ```
//!
//! A superfile is scanned when it has deleted rows (its statistics count
//! them), parses the path for the function, does not type the path, or
//! keeps bounds that are not exact; and for `MAX` of a float, since the
//! bounds leave out a NaN, which `MAX` returns. When every superfile is answered, the
//! aggregate is one literal row and reads no rows.
//!
//! The statistics live in each superfile's typed footer, not in the
//! manifest: a typed path is one of up to a cap of paths per superfile, and
//! carrying every superfile's bounds for every path in each manifest would
//! grow it by paths times superfiles, which keeping the paths out of the
//! table's schema avoids. The footers are read before the statement is
//! optimized ([`read_typed_stats`]), by the readers the scan opens anyway,
//! and kept with them.

use std::{cmp::Ordering, collections::HashSet, sync::Arc, time::Instant};

use datafusion::{
    catalog::TableProvider,
    common::{
        ScalarValue,
        tree_node::{Transformed, TreeNodeRecursion},
    },
    datasource::{DefaultTableSource, provider_as_source},
    error::Result as DfResult,
    functions::core::expr_fn::{greatest, least},
    functions_aggregate::expr_fn::{count, max, min},
    logical_expr::{
        Aggregate, Expr, LogicalPlan, LogicalPlanBuilder, TableScan, expr::AggregateFunction, lit,
    },
    optimizer::{OptimizerConfig, OptimizerRule, optimizer::ApplyOrder},
    prelude::{cast, col},
};
use uuid::Uuid;

use crate::supertable::query::{
    json_aggregate_presence::{Under, unaliased},
    provider::SupertableProvider,
};

/// The JSON functions whose typed path's statistics an aggregate reads, in
/// the order a route lists its answers.
pub(crate) const TYPED_FUNCTIONS: [&str; 3] = ["json_get_int", "json_get_float", "json_get_bool"];

/// Superfiles whose typed footers are read at once.
pub(crate) const TYPED_STATS_OPENS: usize = 16;

/// One JSON function call on a typed path: the JSON column's table id, the
/// encoded path, and the function's place in [`TYPED_FUNCTIONS`].
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct TypedCall {
    pub(crate) field_id: u32,
    pub(crate) path: String,
    pub(crate) function: usize,
}

/// One aggregate output the statistics answer.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Kind {
    Count,
    Min,
    Max,
}

/// The aggregate's shape, read off its plan: what each output computes, the
/// call they all read (as the scan computes it), and the scan.
struct Shape<'a> {
    kinds: Vec<Kind>,
    call: &'a Expr,
    scan: &'a TableScan,
    provider: &'a SupertableProvider,
}

/// `agg` when it is ungrouped, unfiltered, and each output is `MIN`, `MAX`
/// or `COUNT` of the same call of one of [`TYPED_FUNCTIONS`] on a typed path,
/// over a table scan of ours that is no residual of this or another rewrite.
fn shape(agg: &Aggregate) -> Option<Shape<'_>> {
    if !agg.group_expr.is_empty() || agg.aggr_expr.is_empty() {
        return None;
    }
    let mut kinds = Vec::with_capacity(agg.aggr_expr.len());
    let mut value: Option<&Expr> = None;
    for output in &agg.aggr_expr {
        let Expr::AggregateFunction(AggregateFunction { func, params }) = unaliased(output) else {
            return None;
        };
        if params.distinct || params.filter.is_some() || params.args.len() != 1 {
            return None;
        }
        kinds.push(match func.name() {
            "count" => Kind::Count,
            "min" => Kind::Min,
            "max" => Kind::Max,
            _ => return None,
        });
        let arg = &params.args[0];
        match value {
            None => value = Some(arg),
            Some(seen) if seen == arg => {}
            Some(_) => return None,
        }
    }
    let under = Under::of(agg.input.as_ref())?;
    if !under.filters.is_empty() || !under.scan.filters.is_empty() {
        return None;
    }
    // Cast and all: a cast changes the value aggregated, and its order.
    let call = under.projected(value?);
    let provider = under
        .scan
        .source
        .downcast_ref::<DefaultTableSource>()?
        .table_provider
        .downcast_ref::<SupertableProvider>()?;
    if provider.is_segment_restricted() {
        return None;
    }
    Some(Shape {
        kinds,
        call,
        scan: under.scan,
        provider,
    })
}

/// Read the typed footers' statistics of every aggregate in `plan` the rule
/// could answer from them, so the rule, which cannot wait on a read, finds
/// them (see [`SupertableProvider::read_typed_path_stats`]).
pub(crate) async fn read_typed_stats(plan: &LogicalPlan) {
    let mut wanted: Vec<(SupertableProvider, TypedCall)> = Vec::new();
    let _ = plan.apply_with_subqueries(|node| {
        if let LogicalPlan::Aggregate(agg) = node
            && let Some(shape) = shape(agg)
            && let Some(call) = shape.provider.typed_call(shape.call)
        {
            wanted.push((shape.provider.share(), call));
        }
        Ok(TreeNodeRecursion::Continue)
    });
    for (provider, call) in wanted {
        provider.read_typed_path_stats(&[call]).await;
    }
}

/// The partial answer of the superfiles the statistics answer.
#[derive(Default)]
struct Answered {
    superfiles: usize,
    values: u64,
    min: Option<ScalarValue>,
    max: Option<ScalarValue>,
}

/// `seen` and `next` folded to the one `wanted` of the other: the lesser
/// for [`Ordering::Less`], the greater for [`Ordering::Greater`]. `None`
/// when the two do not compare.
fn fold(
    seen: Option<ScalarValue>,
    next: Option<ScalarValue>,
    wanted: Ordering,
) -> Option<Option<ScalarValue>> {
    Some(match (seen, next) {
        (Some(seen), Some(next)) => match next.partial_cmp(&seen)? == wanted {
            true => Some(next),
            false => Some(seen),
        },
        (seen, next) => seen.or(next),
    })
}

/// Answers an ungrouped `MIN`, `MAX` or `COUNT` of a JSON value on a typed
/// path from the typed column's statistics (see the module docs).
#[derive(Debug, Default)]
pub(crate) struct TypedPathStatsAggregate;

impl OptimizerRule for TypedPathStatsAggregate {
    fn name(&self) -> &str {
        "typed_path_stats_aggregate"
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
        match rewrite(agg)? {
            Some(rewritten) => Ok(Transformed::yes(rewritten)),
            None => Ok(Transformed::no(plan)),
        }
    }
}

fn rewrite(agg: &Aggregate) -> DfResult<Option<LogicalPlan>> {
    let Some(shape) = shape(agg) else {
        return Ok(None);
    };
    let provider = shape.provider;
    let Some(call) = provider.typed_call(shape.call) else {
        return Ok(None);
    };
    let Some(superfiles) = provider.manifest().complete_flat_superfiles() else {
        return Ok(None);
    };
    let now = Instant::now();
    let mut answered = Answered::default();
    let mut scanned: HashSet<Uuid> = HashSet::new();
    for entry in superfiles {
        let id = entry.superfile_id;
        let live = provider
            .deleted_rows(id, now)
            .is_ok_and(|deleted| deleted.is_empty());
        let Some(stats) = provider
            .typed_path_stats(id, &call)
            .filter(|stats| live && !(stats.nan_unknown && shape.kinds.contains(&Kind::Max)))
        else {
            scanned.insert(id);
            continue;
        };
        answered.superfiles += 1;
        answered.values += stats.values;
        let (Some(min), Some(max)) = (
            fold(answered.min.take(), stats.min, Ordering::Less),
            fold(answered.max.take(), stats.max, Ordering::Greater),
        ) else {
            return Ok(None);
        };
        (answered.min, answered.max) = (min, max);
    }
    if answered.superfiles == 0 {
        return Ok(None);
    }
    let Ok(values) = i64::try_from(answered.values) else {
        return Ok(None);
    };
    let field = |i: usize| agg.schema.field(i);
    let bound = |value: &Option<ScalarValue>, i: usize| -> DfResult<Expr> {
        let output = field(i).data_type();
        Ok(match value {
            Some(value) if &value.data_type() == output => lit(value.clone()),
            Some(value) => cast(lit(value.clone()), output.clone()),
            None => lit(ScalarValue::try_from(output)?),
        })
    };
    if scanned.is_empty() {
        let row = shape
            .kinds
            .iter()
            .enumerate()
            .map(|(i, kind)| {
                let expr = match kind {
                    Kind::Count => lit(values),
                    Kind::Min => bound(&answered.min, i)?,
                    Kind::Max => bound(&answered.max, i)?,
                };
                Ok(expr.alias(field(i).name()))
            })
            .collect::<DfResult<Vec<_>>>()?;
        return Ok(Some(LogicalPlanBuilder::empty(true).project(row)?.build()?));
    }
    let note = format!(
        "scans {} superfiles; {} answered from typed path statistics",
        scanned.len(),
        answered.superfiles
    );
    let restricted = Arc::new(provider.restricted_to(scanned).with_scan_note(note));
    let partials = shape
        .kinds
        .iter()
        .enumerate()
        .map(|(i, kind)| {
            let name = format!("__typed_resid_{i}");
            let value = shape.call.clone();
            match kind {
                Kind::Count => count(value).alias(name),
                Kind::Min => min(value).alias(name),
                Kind::Max => max(value).alias(name),
            }
        })
        .collect::<Vec<_>>();
    let combined = shape
        .kinds
        .iter()
        .enumerate()
        .map(|(i, kind)| {
            let resid = col(format!("__typed_resid_{i}"));
            let expr = match (kind, &answered.min, &answered.max) {
                (Kind::Count, _, _) => resid + lit(values),
                (Kind::Min, None, _) | (Kind::Max, _, None) => resid,
                (Kind::Min, Some(_), _) => least(vec![resid, bound(&answered.min, i)?]),
                (Kind::Max, _, Some(_)) => greatest(vec![resid, bound(&answered.max, i)?]),
            };
            Ok(expr.alias(field(i).name()))
        })
        .collect::<DfResult<Vec<_>>>()?;
    let rewritten = LogicalPlanBuilder::scan(
        shape.scan.table_name.clone(),
        provider_as_source(restricted as Arc<dyn TableProvider>),
        None,
    )?
    .aggregate(Vec::<Expr>::new(), partials)?
    .project(combined)?
    .build()?;
    Ok(Some(rewritten))
}
