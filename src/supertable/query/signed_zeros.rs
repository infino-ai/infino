// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! The bound of an `ORDER BY ... LIMIT` over a float key, with the zeros
//! ordered as the sort orders them.
//!
//! A sort puts `-0.0` before `0.0`; a comparison holds the two equal. The
//! bound a top-k drops rows by is made of comparisons, so once its worst row
//! holds a zero, rows holding the other zero look like ties and are dropped,
//! though they sort first:
//!
//! ```text
//!   ORDER BY f, g LIMIT 1      kept: (0.0, 3)     bound: f < 0.0 OR (f = 0.0 AND g < 3)
//!                              next: (-0.0, 7)    dropped, though it is the answer
//! ```
//!
//! Two comparisons lose a zero that sorts first: `f < 0.0`, and `f > -0.0`
//! under `DESC`. [`ZerosInTopK`] has the top-k write them as
//! `f <= 0.0 AND f is not 0.0`, where the last part ([`OtherThan`]) tells the
//! zeros apart. The sort and the scans below share the bound, so both read it
//! so. To prune files, row groups and pages, whose statistics do not tell the
//! zeros apart, a scan uses the part it knows, `f <= 0.0`.
//!
//! No other bound changes, nor does that of a column whose statistics show no
//! `-0.0`: over many `0.0`, it still rules out every file that starts at one.
//!
//! Two sorts keep the bound as DataFusion writes it, and may still lose a zero:
//! one in a recursive query, which gives it a new bound on each round, and one
//! where a key holds the comparison itself, as in `ORDER BY f < 0.0, f`.

use std::{
    any::Any,
    cmp::Ordering,
    fmt,
    hash::{Hash, Hasher},
    sync::Arc,
};

use datafusion::{
    arrow::{
        array::{
            Array, ArrayRef, ArrowNativeTypeOp, ArrowPrimitiveType, AsArray, BooleanArray,
            RecordBatch,
        },
        buffer::BooleanBuffer,
        datatypes::{DataType, Float16Type, Float32Type, Float64Type, Schema},
    },
    common::{
        ColumnStatistics, ScalarValue,
        stats::Precision,
        tree_node::{Transformed, TreeNode},
    },
    config::ConfigOptions,
    error::{DataFusionError, Result as DfResult},
    logical_expr::{ColumnarValue, Operator},
    physical_expr::{
        PhysicalExpr, PhysicalSortExpr,
        expressions::{BinaryExpr, Column, DynamicFilterPhysicalExpr, lit},
    },
    physical_optimizer::PhysicalOptimizerRule,
    physical_plan::{
        ExecutionPlan, StatisticsArgs, projection::ProjectionExec, sorts::sort::SortExec,
        statistics::StatisticsContext,
    },
};

/// Rule name, as DataFusion lists it in `EXPLAIN VERBOSE`.
const RULE_NAME: &str = "ZerosInTopK";

/// A half-precision float.
type F16 = <Float16Type as ArrowPrimitiveType>::Native;

/// Has each `ORDER BY ... LIMIT` over a float key order the zeros in its
/// bound as it sorts them; see the module docs. Runs before the bound is
/// handed to the scans, which then share it.
#[derive(Debug, Default)]
pub(crate) struct ZerosInTopK;

impl PhysicalOptimizerRule for ZerosInTopK {
    fn optimize(
        &self,
        plan: Arc<dyn ExecutionPlan>,
        _config: &ConfigOptions,
    ) -> DfResult<Arc<dyn ExecutionPlan>> {
        plan.transform_up(|node| {
            let sort = node.downcast_ref::<SortExec>();
            match sort.map(with_ordered_zeros).transpose()?.flatten() {
                Some(sort) => Ok(Transformed::yes(Arc::new(sort))),
                None => Ok(Transformed::no(node)),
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

/// `sort` with a bound that orders the zeros of its float keys; `None` when it
/// has no bound, or no float key that may hold `-0.0`.
///
/// A bound replaces the expressions it was made over by the ones it was given
/// since, each time the top-k writes it. So it is made over the comparisons
/// that lose a zero, and then given the ones to write for them.
fn with_ordered_zeros(sort: &SortExec) -> DfResult<Option<SortExec>> {
    if sort.fetch().is_none() {
        return Ok(None);
    }
    let schema = sort.input().schema();
    let mut losing: Vec<Arc<dyn PhysicalExpr>> = Vec::new();
    let mut ordered: Vec<Arc<dyn PhysicalExpr>> = Vec::new();
    for key in sort.expr() {
        let Some(zero) = losing_zero(key, &schema)? else {
            continue;
        };
        if !may_hold_negative_zero(&key.expr, sort.input()) {
            continue;
        }
        let (strict, or_equal) = match key.options.descending {
            true => (Operator::Gt, Operator::GtEq),
            false => (Operator::Lt, Operator::LtEq),
        };
        let compare = |op| -> Arc<dyn PhysicalExpr> {
            let zero = lit(zero.clone());
            Arc::new(BinaryExpr::new(Arc::clone(&key.expr), op, zero))
        };
        let strict = compare(strict);
        // The bound replaces it wherever it stands, inside a key too.
        let mut keys = sort.expr().iter();
        if keys.any(|key| holds(&key.expr, &strict)) {
            continue;
        }
        losing.push(strict);
        let other = Arc::new(OtherThan {
            expr: Arc::clone(&key.expr),
            zero: zero.clone(),
        });
        ordered.push(Arc::new(BinaryExpr::new(
            compare(or_equal),
            Operator::And,
            other,
        )));
    }
    if losing.is_empty() {
        return Ok(None);
    }
    let keys = || sort.expr().iter().map(|key| Arc::clone(&key.expr));
    let bound = DynamicFilterPhysicalExpr::new(keys().chain(losing).collect(), lit(true));
    let bound: Arc<dyn Any + Send + Sync> =
        Arc::new(bound).with_new_children(keys().chain(ordered).collect())?;
    let bound = bound
        .downcast::<DynamicFilterPhysicalExpr>()
        .map_err(|_| DataFusionError::Internal("a bound changed its type".to_owned()))?;
    // DataFusion's one way to give a sort its bound; the plan is not sent anywhere.
    #[allow(deprecated)]
    sort.clone().with_dynamic_filter_expr(bound).map(Some)
}

/// Whether `part` is `expr` or stands inside it.
fn holds(expr: &Arc<dyn PhysicalExpr>, part: &Arc<dyn PhysicalExpr>) -> bool {
    expr.exists(|node| Ok(node == part))
        .is_ok_and(|found| found)
}

/// The zero of `key`'s type that sorts after the other, which a strict
/// comparison with it loses: `-0.0` under `DESC`, `0.0` otherwise. `None` for a
/// key that is not a float.
fn losing_zero(key: &PhysicalSortExpr, schema: &Schema) -> DfResult<Option<ScalarValue>> {
    let down = key.options.descending;
    Ok(match key.expr.data_type(schema)? {
        DataType::Float16 => {
            let zero = if down { F16::NEG_ZERO } else { F16::ZERO };
            Some(ScalarValue::Float16(Some(zero)))
        }
        DataType::Float32 => Some(ScalarValue::from(if down { -0.0_f32 } else { 0.0 })),
        DataType::Float64 => Some(ScalarValue::from(if down { -0.0_f64 } else { 0.0 })),
        _ => None,
    })
}

/// Whether the float `key` over `input` may hold `-0.0`: unless it is a column
/// of a scan whose statistics rule it out. Nodes between the two are
/// passed only while they hand the scan's columns on, and not asked: a filter
/// narrows its statistics by comparisons, which do not tell the zeros apart.
fn may_hold_negative_zero(key: &Arc<dyn PhysicalExpr>, input: &Arc<dyn ExecutionPlan>) -> bool {
    let (mut key, mut node) = (key, input);
    loop {
        let Some(column) = key.downcast_ref::<Column>() else {
            return true;
        };
        if node.children().is_empty() {
            let statistics =
                StatisticsContext::new().compute(node.as_ref(), &StatisticsArgs::new());
            return statistics
                .ok()
                .and_then(|scan| {
                    let column = scan.column_statistics.get(column.index())?;
                    Some(may_reach_negative_zero(column))
                })
                .unwrap_or(true);
        }
        let [child] = node.children()[..] else {
            return true;
        };
        if let Some(projection) = node.downcast_ref::<ProjectionExec>() {
            let Some(output) = projection.expr().get(column.index()) else {
                return true;
            };
            key = &output.expr;
        } else if node.schema() != child.schema() {
            return true;
        }
        node = child;
    }
}

/// Whether a float column of `statistics` may hold `-0.0`: unless its least
/// value sorts after it or its greatest before.
fn may_reach_negative_zero(statistics: &ColumnStatistics) -> bool {
    let against_zero = |bound: &Precision<ScalarValue>| {
        let order = match bound.get_value()? {
            ScalarValue::Float16(Some(value)) => value.total_cmp(&F16::NEG_ZERO),
            ScalarValue::Float32(Some(value)) => value.total_cmp(&-0.0),
            ScalarValue::Float64(Some(value)) => value.total_cmp(&-0.0),
            _ => return None,
        };
        Some(order)
    };
    against_zero(&statistics.min_value) != Some(Ordering::Greater)
        && against_zero(&statistics.max_value) != Some(Ordering::Less)
}

/// Whether a float is another value than `zero`, which the other zero is.
#[derive(Debug, Clone, Eq)]
struct OtherThan {
    expr: Arc<dyn PhysicalExpr>,
    zero: ScalarValue,
}

impl PartialEq for OtherThan {
    fn eq(&self, other: &Self) -> bool {
        self.expr.eq(&other.expr) && self.zero == other.zero
    }
}

impl Hash for OtherThan {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.expr.hash(state);
        self.zero.hash(state);
    }
}

impl fmt::Display for OtherThan {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} is not {:?}", self.expr, self.zero)
    }
}

impl PhysicalExpr for OtherThan {
    fn data_type(&self, _input_schema: &Schema) -> DfResult<DataType> {
        Ok(DataType::Boolean)
    }

    fn nullable(&self, input_schema: &Schema) -> DfResult<bool> {
        self.expr.nullable(input_schema)
    }

    fn evaluate(&self, batch: &RecordBatch) -> DfResult<ColumnarValue> {
        let values = self.expr.evaluate(batch)?.into_array(batch.num_rows())?;
        let other = match &self.zero {
            ScalarValue::Float16(Some(zero)) => other_than::<Float16Type>(&values, *zero),
            ScalarValue::Float32(Some(zero)) => other_than::<Float32Type>(&values, *zero),
            ScalarValue::Float64(Some(zero)) => other_than::<Float64Type>(&values, *zero),
            _ => None,
        };
        let other = other.ok_or_else(|| {
            DataFusionError::Internal(format!("{self} over {}", values.data_type()))
        })?;
        Ok(ColumnarValue::Array(Arc::new(other)))
    }

    fn children(&self) -> Vec<&Arc<dyn PhysicalExpr>> {
        vec![&self.expr]
    }

    fn with_new_children(
        self: Arc<Self>,
        mut children: Vec<Arc<dyn PhysicalExpr>>,
    ) -> DfResult<Arc<dyn PhysicalExpr>> {
        Ok(Arc::new(Self {
            expr: children.swap_remove(0),
            zero: self.zero.clone(),
        }))
    }

    fn fmt_sql(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(self, f)
    }
}

/// Which of `values` are not `zero`, told apart from the other zero as Arrow
/// compares floats; `None` when they are of another type.
fn other_than<T: ArrowPrimitiveType>(values: &ArrayRef, zero: T::Native) -> Option<BooleanArray> {
    let floats = values.as_primitive_opt::<T>()?;
    let other = BooleanBuffer::from_iter(floats.values().iter().map(|value| value.is_ne(zero)));
    Some(BooleanArray::new(other, floats.nulls().cloned()))
}

#[cfg(test)]
mod tests {
    use datafusion::{
        arrow::{array::Float64Array, compute::SortOptions},
        common::{Statistics, pruning::PrunableStatistics},
        datasource::memory::MemorySourceConfig,
        physical_expr::{
            LexOrdering,
            expressions::{NotExpr, col},
        },
        physical_optimizer::pruning::PruningPredicateBuilder,
    };

    use super::*;

    /// One column `f`, with every zero, sign and `NaN` a comparison could mix up.
    fn floats() -> RecordBatch {
        let smallest = f64::from_bits(1);
        let values = [
            -0.0,
            0.0,
            smallest,
            -smallest,
            1.0,
            -1.0,
            f64::NAN,
            -f64::NAN,
        ];
        let values = values.into_iter().map(Some).chain([None]);
        let values = Arc::new(Float64Array::from_iter(values)) as ArrayRef;
        RecordBatch::try_from_iter([("f", values)]).expect("batch")
    }

    /// A top-k over `rows` by `keys`, its bound corrected if it needs to be.
    fn top_k(rows: &RecordBatch, keys: Vec<PhysicalSortExpr>) -> Option<SortExec> {
        let input = MemorySourceConfig::try_new_exec(&[vec![rows.clone()]], rows.schema(), None)
            .expect("input");
        let sort = SortExec::new(LexOrdering::new(keys).expect("order"), input);
        with_ordered_zeros(&sort.with_fetch(Some(1))).expect("bound")
    }

    /// The bound a top-k over `f` writes as `f < worst`, or `f > worst` when
    /// `descending`, as the sort and the scans below read it.
    fn bound(rows: &RecordBatch, descending: bool, worst: f64) -> Arc<dyn PhysicalExpr> {
        let f = col("f", &rows.schema()).expect("f");
        let options = SortOptions::default().with_descending(descending);
        let key = PhysicalSortExpr::new(Arc::clone(&f), options);
        let sort = top_k(rows, vec![key]).expect("a float key");
        let bound = sort.dynamic_expressions_produced().remove(0);
        let shared = bound
            .downcast_ref::<DynamicFilterPhysicalExpr>()
            .expect("dynamic");
        let op = match descending {
            true => Operator::Gt,
            false => Operator::Lt,
        };
        shared
            .update(Arc::new(BinaryExpr::new(f, op, lit(worst))))
            .expect("update");
        shared.current().expect("current")
    }

    /// The rows a bound keeps are those that sort before its value: neither a
    /// zero lost nor one tied with it kept.
    #[test]
    fn a_bound_keeps_the_rows_that_sort_before_it() {
        let rows = floats();
        let values = rows.column(0).as_primitive::<Float64Type>();
        for worst in values.iter().flatten() {
            for descending in [false, true] {
                let bound = bound(&rows, descending, worst);
                let kept = bound.evaluate(&rows).expect("evaluate");
                let kept = kept.into_array(rows.num_rows()).expect("array");
                let kept = kept.as_boolean();
                for (at, value) in values.iter().enumerate() {
                    let first = value.is_some_and(|value| match descending {
                        true => value.total_cmp(&worst).is_gt(),
                        false => value.total_cmp(&worst).is_lt(),
                    });
                    let keeps = kept.is_valid(at) && kept.value(at);
                    assert_eq!(keeps, first, "{bound}: {value:?}");
                }
            }
        }
    }

    /// A bound at a zero prunes the files past it and none that hold a zero.
    #[test]
    fn a_bound_at_a_zero_prunes() {
        let rows = floats();
        let file = |min: f64, max: f64| {
            let mut statistics = Statistics::new_unknown(&rows.schema());
            statistics.column_statistics[0].min_value = Precision::Exact(ScalarValue::from(min));
            statistics.column_statistics[0].max_value = Precision::Exact(ScalarValue::from(max));
            Arc::new(statistics)
        };
        let files = [file(1.0, 2.0), file(-2.0, -1.0), file(0.0, 0.0)];
        let files = PrunableStatistics::new(files.to_vec(), rows.schema());
        for descending in [false, true] {
            let zero = if descending { -0.0 } else { 0.0 };
            let pruning = PruningPredicateBuilder::new()
                .with_file_schema(rows.schema())
                .try_build(bound(&rows, descending, zero))
                .expect("pruning");
            let kept = pruning.prune(&files).expect("prune");
            assert_eq!(kept, [descending, !descending, true]);
        }
    }

    /// A key that holds the comparison a zero is lost by is not rewritten.
    #[test]
    fn a_key_holding_the_comparison_is_left_alone() {
        let rows = floats();
        let f = col("f", &rows.schema()).expect("f");
        let negative = Arc::new(BinaryExpr::new(Arc::clone(&f), Operator::Lt, lit(0.0)));
        let inside = Arc::new(NotExpr::new(negative));
        let key = |expr| PhysicalSortExpr::new(expr, SortOptions::default());
        assert!(top_k(&rows, vec![key(inside), key(Arc::clone(&f))]).is_none());
        assert!(top_k(&rows, vec![key(f)]).is_some());
    }

    #[test]
    fn only_a_range_past_negative_zero_rules_it_out() {
        let may_hold = |min: Option<f64>, max: Option<f64>| {
            let bound = |value: Option<f64>| match value {
                Some(value) => Precision::Inexact(ScalarValue::from(value)),
                None => Precision::Absent,
            };
            may_reach_negative_zero(&ColumnStatistics {
                min_value: bound(min),
                max_value: bound(max),
                ..ColumnStatistics::new_unknown()
            })
        };
        assert!(!may_hold(Some(0.0), Some(5.0)));
        assert!(!may_hold(Some(-5.0), Some(-1.0)));
        assert!(may_hold(Some(-0.0), Some(5.0)));
        assert!(may_hold(Some(-1.0), Some(5.0)));
        assert!(may_hold(None, None));
        assert!(may_hold(None, Some(5.0)));
    }
}
