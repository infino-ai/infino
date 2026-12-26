// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! [`RightSizeJoinBuild`]: a physical optimizer rule that copies a hash
//! join's build-side columns into buffers of their own size when the buffers
//! they point into are much larger than their rows.
//!
//! A hash join reserves memory for each build batch it collects by counting
//! the full capacity of every buffer the batch points into. A buffer is
//! counted once within a batch but again for every batch, so a buffer that
//! several build batches share is charged once per batch. Two common inputs
//! hand the join batches whose buffers are far larger than their rows:
//!
//! - A grouped aggregate emits its whole result as one large batch and passes
//!   it on in zero-copy slices of a few thousand rows, so each slice is
//!   charged for the entire buffer behind it:
//!
//! ```text
//!   aggregate result: 6.25M int64 keys (50 MB) in one buffer of 64 MiB capacity
//!   ┌──────────────────────────────────────────────────────────────┐
//!   │ slice 0 │ slice 1 │ slice 2 │ ...                │ slice 762  │  8,192 rows each
//!   └──────────────────────────────────────────────────────────────┘
//!   hash join build: asks for 64 MiB for slice 0, 64 MiB for slice 1, ...
//!                    763 x 64 MiB ≈ 48 GiB asked for 50 MB of keys
//! ```
//!
//!   Each further column adds its own full buffer to every slice's charge.
//! - A hash repartition or a filter assembles its output with arrow's batch
//!   coalescer. When an input's string buffers hold more than twice the bytes
//!   its rows use, as a `take` or filter result's do, the coalescer copies the
//!   strings into blocks that double up to 1 MiB and stay that size for later
//!   batches. An output batch of 8,192 names longer than 12 bytes (shorter
//!   strings live inline in the view) can own a 1 MiB block holding 150 KB of
//!   them, so every batch is charged several times what its strings take.
//!
//! Either way a build that easily fits fails with `ResourcesExhausted` under a
//! realistic budget.
//!
//! The rule puts a [`RightSizeBuildExec`] directly under every hash join's
//! build side. Each column of each batch is judged on its own: one charged
//! more than [`OVERCOUNT_FACTOR`] times the bytes its rows use is copied into
//! fresh buffers, and every other column passes through as the same array.
//! A struct's fields and a list's values are judged the same way, so a
//! nested column is right-sized like a top-level one. The copy has the same
//! values, nulls and order, so the join's result cannot change; it costs one
//! copy of the over-counted columns, and the larger buffers are freed once no
//! batch points into them. Until then a slice's source is charged to nobody
//! (an aggregate shrinks its reservation once it has emitted), so while the
//! slices are copied the budget sees less than the process holds.
//!
//! Nested-loop and cross joins also charge each build batch for the full
//! capacity of its buffers, are not wrapped, and are not covered by
//! DataFusion 55's fix below; an input like these feeding one of them can
//! still overrun the budget.
//!
//! [`RightSizeSortInput`] puts the same node under a sort. DataFusion's
//! external sort counts a buffer its buffered batches share once, except when
//! a column is, or nests, a string or binary view, a dictionary or a list
//! view: a sorted copy of one keeps its data buffers, so the sort charges
//! every batch for them in full.
//!
//! Of those, the node can copy only views into buffers of their own: a
//! dictionary keeps its values, and the rest come back as they are. Views
//! are also the only ones that reach a sort from the engine. The scan hands
//! strings to SQL as views into whole Parquet pages, even where its cache
//! keeps a dictionary, and a filter's coalescer packs them into part-filled
//! blocks, so a sort carrying strings was charged many times their size and
//! refused at budgets well above the data.
//!
//! Only a sort that buffers its whole input is wrapped: a top-k (a sort
//! with a `LIMIT`) keeps just its k rows.
//!
//! A sort key that is a view stays over-charged after the copy: DataFusion
//! charges the sorted runs and the merge's cursors for view buffers again
//! (<https://github.com/apache/datafusion/issues/25271>). So a view key
//! column is also cast, under the sort, to the type with offsets
//! (`LargeUtf8` or `LargeBinary`) by a [`SortKeyCastExec`], which DataFusion
//! sorts and charges by its own bytes. Another casts it back to the view
//! type above the sort, and reports the sort's order and partitioning: the
//! round trip gives back the sort's own output, and a value sorts the same
//! as either type. A key computed from a column isn't cast.
//!
//! The cast gives every row its own copy of its text, so it pays only where
//! most rows hold a value of their own. A column of few values is read as
//! views into one small dictionary, which the sort charges about 16 bytes a
//! row; cast, it would be charged each row's whole text:
//!
//! ```text
//!   2 Mi rows of 50 distinct 100-byte values, ORDER BY v
//!   left as views   ~16 B a row + the 5 KB dictionary
//!   cast            ~108 B a row: the text, and its offset
//! ```
//!
//! So a key is cast only where the planner estimates its column has at
//! least one distinct value per [`MOST_ROWS_PER_CAST_VALUE`] rows; without
//! an estimate, it is left a view, as plain DataFusion leaves it.
//!
//! TODO: DataFusion 55 and later count a buffer shared by several build
//! batches once (<https://github.com/apache/datafusion/pull/22862>), so
//! aggregate slices no longer need the copy, which they still get. A batch
//! that owns a part-filled buffer, like a coalesced string batch, is still
//! charged for all of it: narrow the rule to that case, or drop it if that
//! case alone doesn't earn the copy.

use std::{collections::HashSet, fmt, sync::Arc};

use arrow::{
    array::{Capacities, MutableArrayData, make_array},
    buffer::{BooleanBuffer, NullBuffer, OffsetBuffer},
    compute::cast,
};
use arrow_array::{
    Array, ArrayRef, DictionaryArray, FixedSizeListArray, GenericListArray, OffsetSizeTrait,
    RecordBatch, StructArray, cast::AsArray, downcast_dictionary_array,
    types::ArrowDictionaryKeyType,
};
use arrow_schema::{DataType, FieldRef, Schema, SchemaRef};
use datafusion::{
    common::{
        ColumnStatistics, Statistics,
        config::ConfigOptions,
        stats::Precision,
        tree_node::{Transformed, TransformedResult, TreeNode, TreeNodeRecursion},
    },
    error::{DataFusionError, Result as DfResult},
    execution::TaskContext,
    physical_expr::{
        EquivalenceProperties, PhysicalExpr, expressions::Column, utils::collect_columns,
    },
    physical_optimizer::PhysicalOptimizerRule,
    physical_plan::{
        ChildStats, DisplayAs, DisplayFormatType, ExecutionPlan, PlanProperties,
        SendableRecordBatchStream,
        execution_plan::CardinalityEffect,
        joins::HashJoinExec,
        metrics::{Count, ExecutionPlanMetricsSet, MetricBuilder, MetricsSet},
        replace_children_if_necessary,
        sorts::sort::SortExec,
        statistics::{StatisticsArgs, StatisticsContext},
        stream::RecordBatchStreamAdapter,
    },
};
use futures::StreamExt;

use crate::runtime_metrics::ingest::{offset_window, visible_array_bytes};

/// Rule name, as DataFusion lists it in `EXPLAIN VERBOSE`.
const RULE_NAME: &str = "RightSizeJoinBuild";

/// [`RightSizeSortInput`]'s name, as DataFusion lists it in `EXPLAIN VERBOSE`.
const SORT_RULE_NAME: &str = "RightSizeSortInput";

/// Metric counting the batches that had at least one column copied, as
/// `EXPLAIN ANALYZE` lists it.
pub(crate) const RIGHT_SIZED_BATCHES: &str = "right_sized_batches";

/// Metric summing, over copied columns, the charge before the copy minus
/// after. An accounting figure, not memory freed: slices of one buffer each
/// count it in full, so the sum can far exceed what the process ever held.
const UNCHARGED_BYTES: &str = "uncharged_bytes";

/// A column is copied when the buffers it points into hold more than this
/// many times the bytes of its own rows. Arrow grows buffers by doubling, so
/// a column that owns its buffers carries at most 2x slack and passes. An
/// aggregate's slice sits at result rows / slice rows or more (763 in the
/// module example), and a coalesced column of short strings above 2. A batch
/// of a few rows can pass 2 from 64-byte allocation rounding alone and is
/// copied for nothing, at negligible cost.
const OVERCOUNT_FACTOR: u64 = 2;

/// A view sort key is cast only where its column is estimated to have at
/// least one distinct value per this many non-null rows. Cast, a row costs
/// its text and an 8-byte offset; a view costs 16 bytes and its share of the
/// buffers. Where values are mostly unique, the buffers already hold each
/// row's text, so the cast only drops the sort's second count of it; where
/// they repeat, the views share one copy, and the cast would copy it per
/// row. The sketch behind the estimate is within a few percent, so a column
/// of unique values passes.
const MOST_ROWS_PER_CAST_VALUE: usize = 2;

/// Puts a [`RightSizeBuildExec`] under every hash join's build side; see the
/// module docs.
#[derive(Debug, Default)]
pub(crate) struct RightSizeJoinBuild;

impl PhysicalOptimizerRule for RightSizeJoinBuild {
    fn optimize(
        &self,
        plan: Arc<dyn ExecutionPlan>,
        _config: &ConfigOptions,
    ) -> DfResult<Arc<dyn ExecutionPlan>> {
        plan.transform_up(|node| {
            let Some(join) = node.downcast_ref::<HashJoinExec>() else {
                return Ok(Transformed::no(node));
            };
            let build: Arc<dyn ExecutionPlan> =
                Arc::new(RightSizeBuildExec::new(Arc::clone(join.left())));
            let probe = Arc::clone(join.right());
            Ok(Transformed::yes(replace_children_if_necessary(
                Arc::clone(&node),
                vec![build, probe],
            )?))
        })
        .data()
    }

    fn name(&self) -> &str {
        RULE_NAME
    }

    fn schema_check(&self) -> bool {
        true
    }
}

/// Puts a [`RightSizeBuildExec`] under every sort that buffers its whole input
/// and carries a column it charges in full ([`sort_keeps_buffers`]); see the
/// module docs. It wraps for exactly DataFusion's predicate, even where the
/// node can only copy views.
#[derive(Debug, Default)]
pub(crate) struct RightSizeSortInput;

impl PhysicalOptimizerRule for RightSizeSortInput {
    fn optimize(
        &self,
        plan: Arc<dyn ExecutionPlan>,
        _config: &ConfigOptions,
    ) -> DfResult<Arc<dyn ExecutionPlan>> {
        // One context for the pass, so sorts over the same input share its
        // statistics.
        let statistics = StatisticsContext::new();
        plan.transform_up(|node| {
            let Some(sort) = node.downcast_ref::<SortExec>() else {
                return Ok(Transformed::no(node));
            };
            let keeps_buffers = sort
                .input()
                .schema()
                .fields()
                .iter()
                .any(|field| sort_keeps_buffers(field.data_type()));
            if sort.fetch().is_some() || !keeps_buffers {
                return Ok(Transformed::no(node));
            }
            let schema = sort.input().schema();
            let mut keys = view_sort_keys(sort, &schema);
            if !keys.is_empty() {
                // Statistics only steer the cast: an input that can't give
                // them gets no estimate, and its keys stay views.
                let stats = statistics
                    .compute_arc(sort.input(), &StatisticsArgs::new())
                    .ok();
                keys.retain(|&key| stats.as_deref().is_some_and(|s| mostly_distinct(s, key)));
            }
            if keys.is_empty() {
                let input = Arc::new(RightSizeBuildExec::new(Arc::clone(sort.input())));
                return Ok(Transformed::yes(replace_children_if_necessary(
                    Arc::clone(&node),
                    vec![input],
                )?));
            }
            let sorted_properties = sort.properties().equivalence_properties().clone();
            // The keys are cast first: a cast copies a key's values into
            // buffers of their own size, so copying the keys first as well
            // would only make a copy the cast drops.
            let cast: Arc<dyn ExecutionPlan> = Arc::new(SortKeyCastExec::new(
                Arc::clone(sort.input()),
                keys.clone(),
                retype_keys(&schema, &keys, |_, data_type| {
                    bytes_type_of(data_type).unwrap_or_else(|| data_type.clone())
                }),
                None,
            ));
            let input = Arc::new(RightSizeBuildExec::new(cast));
            let sorted = replace_children_if_necessary(Arc::clone(&node), vec![input])?;
            Ok(Transformed::yes(Arc::new(SortKeyCastExec::new(
                sorted,
                keys,
                schema,
                Some(sorted_properties),
            ))))
        })
        .data()
    }

    fn name(&self) -> &str {
        SORT_RULE_NAME
    }

    fn schema_check(&self) -> bool {
        true
    }
}

/// Indices of `sort`'s keys that are plain string or binary view columns of
/// `schema`, its input's schema, in column order. A key computed from a
/// column, or one nesting views, isn't cast, and nor is a column such a key
/// reads: that key was planned against the view type.
fn view_sort_keys(sort: &SortExec, schema: &SchemaRef) -> Vec<usize> {
    let read_by_computed: HashSet<usize> = sort
        .expr()
        .iter()
        .filter(|key| key.expr.downcast_ref::<Column>().is_none())
        .flat_map(|key| collect_columns(&key.expr))
        .map(|column| column.index())
        .collect();
    let mut keys: Vec<usize> = sort
        .expr()
        .iter()
        .filter_map(|key| key.expr.downcast_ref::<Column>())
        .map(Column::index)
        .filter(|i| !read_by_computed.contains(i))
        .filter(|&i| bytes_type_of(schema.field(i).data_type()).is_some())
        .collect();
    keys.sort_unstable();
    keys.dedup();
    keys
}

/// Whether `stats` estimate that `column` has at least one distinct value
/// per [`MOST_ROWS_PER_CAST_VALUE`] non-null rows. The distinct count leaves
/// nulls out, so an exact null count is left out of the rows too. An
/// estimated one isn't: a filter scales the rows down but only caps the
/// nulls at them, so a column that is partly null could read as all null.
/// A missing row or distinct count answers no.
fn mostly_distinct(stats: &Statistics, column: usize) -> bool {
    let Some(column) = stats.column_statistics.get(column) else {
        return false;
    };
    let (Some(&rows), Some(&distinct)) = (
        stats.num_rows.get_value(),
        column.distinct_count.get_value(),
    ) else {
        return false;
    };
    let values = match column.null_count {
        Precision::Exact(nulls) => rows.saturating_sub(nulls),
        _ => rows,
    };
    distinct.saturating_mul(MOST_ROWS_PER_CAST_VALUE) >= values
}

/// The type with offsets a view type's values cast to: `LargeUtf8` for
/// `Utf8View` and `LargeBinary` for `BinaryView`. Their 64-bit offsets
/// address any batch's keys, where a 32-bit offset array tops out at 2 GiB.
fn bytes_type_of(data_type: &DataType) -> Option<DataType> {
    match data_type {
        DataType::Utf8View => Some(DataType::LargeUtf8),
        DataType::BinaryView => Some(DataType::LargeBinary),
        _ => None,
    }
}

/// `schema` with each of its `keys` columns retyped by `type_of`, given the
/// column's index and type.
fn retype_keys(
    schema: &Schema,
    keys: &[usize],
    type_of: impl Fn(usize, &DataType) -> DataType,
) -> SchemaRef {
    let fields = schema
        .fields()
        .iter()
        .enumerate()
        .map(|(i, field)| {
            if keys.contains(&i) {
                Arc::new(
                    field
                        .as_ref()
                        .clone()
                        .with_data_type(type_of(i, field.data_type())),
                )
            } else {
                Arc::clone(field)
            }
        })
        .collect::<Vec<FieldRef>>();
    Arc::new(Schema::new_with_metadata(fields, schema.metadata().clone()))
}

/// Whether DataFusion's external sort charges every batch of a
/// `data_type` column for its shared buffers in full: the same predicate as
/// its `sorted_copy_keeps_buffers`, since a sorted copy of such a column
/// keeps them.
fn sort_keeps_buffers(data_type: &DataType) -> bool {
    match data_type {
        DataType::Utf8View
        | DataType::BinaryView
        | DataType::Dictionary(..)
        | DataType::ListView(_)
        | DataType::LargeListView(_) => true,
        DataType::List(field)
        | DataType::LargeList(field)
        | DataType::FixedSizeList(field, _)
        | DataType::Map(field, _) => sort_keeps_buffers(field.data_type()),
        DataType::Struct(fields) => fields
            .iter()
            .any(|field| sort_keeps_buffers(field.data_type())),
        DataType::Union(fields, _) => fields
            .iter()
            .any(|(_, field)| sort_keeps_buffers(field.data_type())),
        DataType::RunEndEncoded(_, values) => sort_keeps_buffers(values.data_type()),
        _ => false,
    }
}

/// Casts a sort's view key columns to the types in `schema`. Under the sort
/// it casts them to the types with offsets ([`bytes_type_of`]), so
/// DataFusion sorts them by value rather than by view and charges the sorted
/// data for its own bytes; it reports no ordering, which a sort doesn't
/// need. Over the sort it casts them back to the view types and reports the
/// replaced sort's equivalence properties (its ordering, constants and
/// equal columns) and partitioning: the round trip gives back the values the
/// sort would have output, so the sort's parent gets what it required.
#[derive(Debug)]
struct SortKeyCastExec {
    input: Arc<dyn ExecutionPlan>,
    keys: Vec<usize>,
    schema: SchemaRef,
    /// The replaced sort's equivalence properties, when this casts back over
    /// the sort.
    sorted_properties: Option<EquivalenceProperties>,
    properties: Arc<PlanProperties>,
}

impl SortKeyCastExec {
    fn new(
        input: Arc<dyn ExecutionPlan>,
        keys: Vec<usize>,
        schema: SchemaRef,
        sorted_properties: Option<EquivalenceProperties>,
    ) -> Self {
        let eq_properties = sorted_properties
            .clone()
            .unwrap_or_else(|| EquivalenceProperties::new(Arc::clone(&schema)));
        let properties = Arc::new(
            input
                .properties()
                .as_ref()
                .clone()
                .with_eq_properties(eq_properties),
        );
        Self {
            input,
            keys,
            schema,
            sorted_properties,
            properties,
        }
    }
}

impl DisplayAs for SortKeyCastExec {
    fn fmt_as(&self, _t: DisplayFormatType, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let keys: Vec<String> = self
            .keys
            .iter()
            .map(|&i| {
                let field = self.schema.field(i);
                format!("{} AS {}", field.name(), field.data_type())
            })
            .collect();
        write!(f, "SortKeyCastExec: keys=[{}]", keys.join(", "))
    }
}

impl ExecutionPlan for SortKeyCastExec {
    fn name(&self) -> &'static str {
        "SortKeyCastExec"
    }

    /// Evaluates no expressions of its own.
    fn apply_expressions(
        &self,
        _f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> DfResult<TreeNodeRecursion>,
    ) -> DfResult<TreeNodeRecursion> {
        Ok(TreeNodeRecursion::Continue)
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        &self.properties
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![&self.input]
    }

    fn with_new_children(
        self: Arc<Self>,
        mut children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> DfResult<Arc<dyn ExecutionPlan>> {
        if children.len() != 1 {
            return Err(DataFusionError::Internal(format!(
                "SortKeyCastExec requires exactly one child; got {}",
                children.len()
            )));
        }
        Ok(Arc::new(Self::new(
            children.swap_remove(0),
            self.keys.clone(),
            Arc::clone(&self.schema),
            self.sorted_properties.clone(),
        )))
    }

    /// Passes its input's row counts through. A cast column keeps its null and
    /// distinct counts, which a cast doesn't change, so a sort above can still
    /// decide on them; its values' statistics are of the other type, and its
    /// bytes differ, so those become unknown.
    fn child_stats_requests(&self, partition: Option<usize>) -> Vec<ChildStats> {
        vec![ChildStats::At(partition)]
    }

    fn statistics_from_inputs(
        &self,
        input_stats: &[Arc<Statistics>],
        _args: &StatisticsArgs,
    ) -> DfResult<Arc<Statistics>> {
        let mut stats = input_stats[0].as_ref().clone();
        for &i in &self.keys {
            if let Some(column) = stats.column_statistics.get_mut(i) {
                *column = ColumnStatistics {
                    null_count: column.null_count,
                    distinct_count: column.distinct_count,
                    ..ColumnStatistics::new_unknown()
                };
            }
        }
        Ok(Arc::new(stats))
    }

    fn cardinality_effect(&self) -> CardinalityEffect {
        CardinalityEffect::Equal
    }

    fn execute(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> DfResult<SendableRecordBatchStream> {
        let inner = self.input.execute(partition, context)?;
        let keys = self.keys.clone();
        let schema = Arc::clone(&self.schema);
        let cast = inner.map(move |batch| cast_keys(&batch?, &keys, &schema));
        Ok(Box::pin(RecordBatchStreamAdapter::new(
            Arc::clone(&self.schema),
            cast,
        )))
    }
}

/// `batch` with its `keys` columns cast to `schema`'s types. The rest of
/// the batch's own schema is kept, as the sort takes it, so a batch whose
/// nullability or field names drift from the plan's still passes.
fn cast_keys(batch: &RecordBatch, keys: &[usize], schema: &SchemaRef) -> DfResult<RecordBatch> {
    let out = retype_keys(&batch.schema(), keys, |i, _| {
        schema.field(i).data_type().clone()
    });
    let columns = batch
        .columns()
        .iter()
        .zip(out.fields())
        .enumerate()
        .map(|(i, (column, field))| {
            if keys.contains(&i) {
                Ok(cast(column, field.data_type())?)
            } else {
                Ok(Arc::clone(column))
            }
        })
        .collect::<DfResult<Vec<_>>>()?;
    Ok(RecordBatch::try_new(out, columns)?)
}

/// Passes its input through, copying each column whose buffers hold more
/// than [`OVERCOUNT_FACTOR`] times the bytes of its rows into fresh buffers.
/// It reports its input's partitioning, ordering and statistics, but like any
/// node that does not opt in it stops filter and projection pushdown, which
/// is why the rule runs after DataFusion's.
#[derive(Debug)]
struct RightSizeBuildExec {
    input: Arc<dyn ExecutionPlan>,
    metrics: ExecutionPlanMetricsSet,
}

impl RightSizeBuildExec {
    fn new(input: Arc<dyn ExecutionPlan>) -> Self {
        Self {
            input,
            metrics: ExecutionPlanMetricsSet::new(),
        }
    }
}

impl DisplayAs for RightSizeBuildExec {
    fn fmt_as(&self, _t: DisplayFormatType, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "RightSizeBuildExec")
    }
}

impl ExecutionPlan for RightSizeBuildExec {
    fn name(&self) -> &'static str {
        "RightSizeBuildExec"
    }
    /// Evaluates no expressions of its own.
    fn apply_expressions(
        &self,
        _f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> DfResult<TreeNodeRecursion>,
    ) -> DfResult<TreeNodeRecursion> {
        Ok(TreeNodeRecursion::Continue)
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        self.input.properties()
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![&self.input]
    }

    fn with_new_children(
        self: Arc<Self>,
        mut children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> DfResult<Arc<dyn ExecutionPlan>> {
        if children.len() != 1 {
            return Err(DataFusionError::Internal(format!(
                "RightSizeBuildExec requires exactly one child; got {}",
                children.len()
            )));
        }
        Ok(Arc::new(Self::new(children.swap_remove(0))))
    }

    fn maintains_input_order(&self) -> Vec<bool> {
        vec![true]
    }

    /// Passes its input's statistics through: the rows are the input's.
    fn child_stats_requests(&self, partition: Option<usize>) -> Vec<ChildStats> {
        vec![ChildStats::At(partition)]
    }

    fn statistics_from_inputs(
        &self,
        input_stats: &[Arc<Statistics>],
        _args: &StatisticsArgs,
    ) -> DfResult<Arc<Statistics>> {
        Ok(Arc::clone(&input_stats[0]))
    }

    fn cardinality_effect(&self) -> CardinalityEffect {
        CardinalityEffect::Equal
    }

    fn metrics(&self) -> Option<MetricsSet> {
        Some(self.metrics.clone_inner())
    }

    fn execute(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> DfResult<SendableRecordBatchStream> {
        let inner = self.input.execute(partition, context)?;
        let sizer = BuildSizer::new(&self.metrics, partition);
        Ok(Box::pin(RecordBatchStreamAdapter::new(
            inner.schema(),
            inner.map(move |batch| sizer.right_size(batch?)),
        )))
    }
}

/// One partition's counters, and the copy they count.
struct BuildSizer {
    right_sized: Count,
    uncharged: Count,
}

impl BuildSizer {
    fn new(metrics: &ExecutionPlanMetricsSet, partition: usize) -> Self {
        Self {
            right_sized: MetricBuilder::new(metrics).counter(RIGHT_SIZED_BATCHES, partition),
            uncharged: MetricBuilder::new(metrics).counter(UNCHARGED_BYTES, partition),
        }
    }

    /// `batch` with each column passed through [`right_size_column`];
    /// `batch` itself when no column is copied. A batch with no rows passes
    /// through: it holds nothing to charge, and its columns' rounding
    /// capacity would read as over-counted.
    fn right_size(&self, batch: RecordBatch) -> DfResult<RecordBatch> {
        if batch.num_rows() == 0 {
            return Ok(batch);
        }
        let mut columns: Option<Vec<ArrayRef>> = None;
        for (i, column) in batch.columns().iter().enumerate() {
            let copy = right_size_column(column)?;
            if Arc::ptr_eq(&copy, column) {
                if let Some(columns) = columns.as_mut() {
                    columns.push(copy);
                }
                continue;
            }
            self.uncharged.add(
                column
                    .get_array_memory_size()
                    .saturating_sub(copy.get_array_memory_size()),
            );
            columns
                .get_or_insert_with(|| batch.columns()[..i].to_vec())
                .push(copy);
        }
        let Some(columns) = columns else {
            return Ok(batch);
        };
        self.right_sized.add(1);
        Ok(RecordBatch::try_new(batch.schema(), columns)?)
    }
}

/// `column` copied into buffers of its own when it [`is_overcounted`] and the
/// copy is charged less; `column` itself otherwise. The second test keeps a
/// column the size check misjudges, like a `NULL` literal (no bytes to
/// compare against), from being swapped for a copy that saves nothing.
fn right_size_column(column: &ArrayRef) -> DfResult<ArrayRef> {
    if !is_overcounted(column.as_ref()) {
        return Ok(Arc::clone(column));
    }
    let copy = copy_column(column)?;
    if copy.get_array_memory_size() < column.get_array_memory_size() {
        Ok(copy)
    } else {
        Ok(Arc::clone(column))
    }
}

/// Whether a hash join would charge `column` more than [`OVERCOUNT_FACTOR`]
/// times the bytes its rows use.
pub(crate) fn is_overcounted(column: &dyn Array) -> bool {
    column.get_array_memory_size() as u64 > visible_array_bytes(column) * OVERCOUNT_FACTOR
}

/// `column` with the same values, nulls and order in buffers sized to its
/// rows. A struct is rebuilt from its fields, each through
/// [`right_size_column`], and a list from offsets starting at zero and only
/// the child values its rows address, so nested columns are right-sized the
/// same way as top-level ones. A dictionary gets keys of its own and keeps
/// its values, which every slice legitimately holds. Everything else is
/// copied by arrow's `MutableArrayData`, and a view column is then
/// compacted to only the out-of-line bytes its rows reference. Map, union,
/// run-end encoded and list-view columns come back as they are: their slices
/// are measured with their children in full and never read as over-counted.
fn copy_column(column: &ArrayRef) -> DfResult<ArrayRef> {
    Ok(match column.data_type() {
        DataType::Struct(fields) => {
            let record = column.as_struct();
            let fields_copied = record
                .columns()
                .iter()
                .map(right_size_column)
                .collect::<DfResult<Vec<_>>>()?;
            Arc::new(StructArray::try_new(
                fields.clone(),
                fields_copied,
                copy_nulls(record.nulls()),
            )?)
        }
        DataType::List(field) => copy_list(column.as_list::<i32>(), field)?,
        DataType::LargeList(field) => copy_list(column.as_list::<i64>(), field)?,
        DataType::FixedSizeList(field, size) => {
            // A sliced fixed-size list's values are already its own window.
            let list = column.as_fixed_size_list();
            Arc::new(FixedSizeListArray::try_new(
                Arc::clone(field),
                *size,
                right_size_column(list.values())?,
                copy_nulls(list.nulls()),
            )?)
        }
        DataType::Dictionary(..) => {
            let dictionary = column.as_ref();
            downcast_dictionary_array! {
                dictionary => copy_dictionary(dictionary)?,
                other => {
                    return Err(DataFusionError::Internal(format!(
                        "RightSizeBuildExec cannot copy a dictionary of {other}"
                    )));
                }
            }
        }
        DataType::Map(..)
        | DataType::Union(..)
        | DataType::RunEndEncoded(..)
        | DataType::ListView(_)
        | DataType::LargeListView(_) => Arc::clone(column),
        _ => {
            let data = column.to_data();
            let mut copy =
                MutableArrayData::with_capacities(vec![&data], false, flat_capacities(column));
            copy.try_extend(0, 0, data.len())?;
            let copy = make_array(copy.freeze());
            match copy.data_type() {
                DataType::Utf8View => Arc::new(copy.as_string_view().gc()),
                DataType::BinaryView => Arc::new(copy.as_binary_view().gc()),
                _ => copy,
            }
        }
    })
}

/// `list` with offsets of its own starting at zero, a null bitmap of its own,
/// and only the child values its rows address, right-sized.
fn copy_list<O: OffsetSizeTrait>(
    list: &GenericListArray<O>,
    field: &FieldRef,
) -> DfResult<ArrayRef> {
    let (start, end) = offset_window(list.value_offsets());
    let offsets: Vec<O> = list
        .value_offsets()
        .iter()
        .map(|offset| O::usize_as(offset.as_usize() - start))
        .collect();
    let values = right_size_column(&list.values().slice(start, end - start))?;
    Ok(Arc::new(GenericListArray::try_new(
        Arc::clone(field),
        OffsetBuffer::new(offsets.into()),
        values,
        copy_nulls(list.nulls()),
    )?))
}

/// `dictionary` with keys of its own and the same values. Arrow's
/// `MutableArrayData` would reject a dictionary whose values fill its key
/// type (128 values for an `Int8` key), so only the keys go through it.
fn copy_dictionary<K: ArrowDictionaryKeyType>(
    dictionary: &DictionaryArray<K>,
) -> DfResult<ArrayRef> {
    let keys: ArrayRef = Arc::new(dictionary.keys().clone());
    let keys = copy_column(&keys)?.as_primitive::<K>().clone();
    Ok(Arc::new(DictionaryArray::try_new(
        keys,
        Arc::clone(dictionary.values()),
    )?))
}

/// A null bitmap of its own for `nulls`: a slice's bitmap points into its
/// source's, which is charged in full.
fn copy_nulls(nulls: Option<&NullBuffer>) -> Option<NullBuffer> {
    nulls.map(|nulls| {
        NullBuffer::new(BooleanBuffer::collect_bool(nulls.len(), |row| {
            nulls.is_valid(row)
        }))
    })
}

/// Capacities that fit a flat `column`'s rows exactly: for offset strings
/// and binaries, the value bytes its window addresses rather than arrow's
/// default of one byte a row, which a copy of longer values outgrows by
/// doubling.
fn flat_capacities(column: &dyn Array) -> Capacities {
    let len = column.len();
    let bytes = |offsets: (usize, usize)| Capacities::Binary(len, Some(offsets.1 - offsets.0));
    match column.data_type() {
        DataType::Utf8 => bytes(offset_window(column.as_string::<i32>().value_offsets())),
        DataType::LargeUtf8 => bytes(offset_window(column.as_string::<i64>().value_offsets())),
        DataType::Binary => bytes(offset_window(column.as_binary::<i32>().value_offsets())),
        DataType::LargeBinary => bytes(offset_window(column.as_binary::<i64>().value_offsets())),
        _ => Capacities::Array(len),
    }
}

#[cfg(test)]
mod tests {
    use arrow::{
        buffer::{NullBuffer, OffsetBuffer},
        compute::{BatchCoalescer, take_record_batch},
    };
    use arrow_array::{
        BinaryViewArray, BooleanArray, DictionaryArray, FixedSizeListArray, Float32Array,
        Int64Array, LargeStringArray, ListArray, NullArray, StringArray, StringViewArray,
        StructArray, UInt32Array,
        types::{Int8Type, Int32Type, Int64Type},
    };
    use arrow_schema::{Field, Fields, Schema, UnionFields, UnionMode};
    use datafusion::common::utils::memory::get_record_batch_memory_size;
    use tempfile::TempDir;

    use super::*;
    use crate::{
        storage::{LocalFsStorageProvider, StorageProvider},
        supertable::{Supertable, SupertableOptions},
    };

    /// A sort is wrapped exactly when DataFusion's external sort charges a
    /// column's shared buffers to every batch: a view, dictionary or list
    /// view, at the top level or inside a list, map, struct, union or
    /// run-end encoded column.
    #[test]
    fn a_sort_is_wrapped_for_the_types_it_charges_in_full() {
        let item = |data_type: DataType| Arc::new(Field::new("item", data_type, true));
        let fields = |data_type: DataType| Fields::from(vec![Field::new("f", data_type, true)]);
        let map = |value: DataType| {
            let entries = Fields::from(vec![
                Field::new("key", DataType::Utf8, false),
                Field::new("value", value, true),
            ]);
            DataType::Map(
                Arc::new(Field::new("entries", DataType::Struct(entries), false)),
                false,
            )
        };
        let union = |data_type: DataType| {
            DataType::Union(
                UnionFields::from_fields(vec![Field::new("u", data_type, true)]),
                UnionMode::Dense,
            )
        };
        let run_ends = |data_type: DataType| {
            DataType::RunEndEncoded(
                Arc::new(Field::new("run_ends", DataType::Int32, false)),
                Arc::new(Field::new("values", data_type, true)),
            )
        };
        let dictionary = DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8));
        let cases = [
            (DataType::Utf8View, true),
            (DataType::BinaryView, true),
            (dictionary.clone(), true),
            (DataType::ListView(item(DataType::Int64)), true),
            (DataType::LargeListView(item(DataType::Int64)), true),
            (DataType::List(item(DataType::Utf8View)), true),
            (DataType::LargeList(item(DataType::Utf8View)), true),
            (DataType::FixedSizeList(item(DataType::BinaryView), 2), true),
            (map(DataType::Utf8View), true),
            (DataType::Struct(fields(DataType::Utf8View)), true),
            (union(dictionary), true),
            (run_ends(DataType::Utf8View), true),
            (DataType::Utf8, false),
            (DataType::LargeUtf8, false),
            (DataType::Int64, false),
            (DataType::List(item(DataType::Utf8)), false),
            (map(DataType::Utf8), false),
            (DataType::Struct(fields(DataType::Int64)), false),
            (union(DataType::Binary), false),
            (run_ends(DataType::Utf8), false),
        ];
        for (data_type, wrapped) in cases {
            assert_eq!(sort_keeps_buffers(&data_type), wrapped, "{data_type}");
        }
    }

    /// Rows in the "aggregate result" the tests slice.
    const BIG_ROWS: usize = 1 << 16;
    /// Rows in a result large enough that a slice still pointing at its null
    /// bitmap or views would read as over-counted.
    const HUGE_ROWS: usize = 1 << 20;
    /// Rows in one slice of it: DataFusion's default batch size.
    const SLICE_ROWS: usize = 8192;
    /// Where the slice starts: not at offset 0 and not a multiple of 8, so
    /// offsets and bit offsets into boolean and null bitmaps are exercised.
    const SLICE_OFFSET: usize = 1001;
    /// Every this-many values is null, so null buffers are exercised.
    const NULL_EVERY: usize = 7;
    /// Distinct values in the dictionary column.
    const DICTIONARY_VALUES: usize = 16;
    /// The copy must be charged at least this many times less than the slice.
    const MIN_SHRINK: usize = 4;
    /// Output partitions of the simulated hash repartition: each takes one row
    /// in this many.
    const REPARTITION_FANOUT: usize = 32;
    /// Coalesced batches to build before checking one, so the coalescer's
    /// string blocks have grown to their full size.
    const COALESCED_BATCHES: usize = 8;
    /// Values a `Dictionary(Int8, _)` can index: every key from 0 to 127.
    const INT8_KEYS: usize = 128;
    /// Values in each list row of the list test.
    const LIST_WIDTH: usize = 4;
    /// In the sparse list test, one row in this many holds a value.
    const SPARSE_EVERY: usize = 4;
    /// Floats in each vector of the sparse list test.
    const VECTOR_WIDTH: i32 = 8;
    /// Distinct short keys in the inline-strings test: each at most 4 bytes,
    /// so it lives inline in its view.
    const SHORT_KEYS: usize = 1000;

    fn valid(i: usize) -> bool {
        !i.is_multiple_of(NULL_EVERY)
    }

    /// A string long enough to live out of line in a view.
    fn long_text(i: usize) -> Option<String> {
        valid(i).then(|| format!("a string long enough {i}"))
    }

    fn sizer() -> BuildSizer {
        BuildSizer::new(&ExecutionPlanMetricsSet::new(), 0)
    }

    /// One column of each common layout family a build side carries:
    /// primitive, string and binary views, offset strings (32- and 64-bit
    /// offsets), bit-packed boolean, dictionary, list and struct. Nullable
    /// where the type allows, strings long enough to live out of line.
    fn wide_batch(rows: usize) -> RecordBatch {
        let dictionary_text: Vec<Option<String>> = (0..rows)
            .map(|i| long_text(i % DICTIONARY_VALUES))
            .collect();
        let struct_fields = vec![
            Arc::new(Field::new("n", DataType::Int64, false)),
            Arc::new(Field::new("s", DataType::Utf8, true)),
        ];
        let schema = Arc::new(Schema::new(vec![
            Field::new("k", DataType::Int64, true),
            Field::new("view", DataType::Utf8View, true),
            Field::new("bytes", DataType::BinaryView, true),
            Field::new("utf8", DataType::Utf8, true),
            Field::new("large", DataType::LargeUtf8, true),
            Field::new("flag", DataType::Boolean, true),
            Field::new(
                "dict",
                DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8)),
                true,
            ),
            Field::new_list("list", Field::new_list_field(DataType::Int64, true), true),
            Field::new_struct("record", struct_fields.clone(), false),
        ]));
        let columns: Vec<ArrayRef> = vec![
            Arc::new(Int64Array::from_iter(
                (0..rows).map(|i| valid(i).then_some(i as i64)),
            )),
            Arc::new(StringViewArray::from_iter((0..rows).map(long_text))),
            Arc::new(BinaryViewArray::from_iter(
                (0..rows).map(|i| long_text(i).map(String::into_bytes)),
            )),
            Arc::new(StringArray::from_iter((0..rows).map(long_text))),
            Arc::new(LargeStringArray::from_iter((0..rows).map(long_text))),
            Arc::new(BooleanArray::from_iter(
                (0..rows).map(|i| valid(i).then_some(i % 2 == 0)),
            )),
            Arc::new(
                dictionary_text
                    .iter()
                    .map(Option::as_deref)
                    .collect::<DictionaryArray<Int32Type>>(),
            ),
            Arc::new(ListArray::from_iter_primitive::<Int64Type, _, _>(
                (0..rows).map(|i| valid(i).then(|| vec![Some(i as i64), None])),
            )),
            Arc::new(
                StructArray::try_new(
                    struct_fields.into(),
                    vec![
                        Arc::new(Int64Array::from_iter_values((0..rows).map(|i| i as i64))),
                        Arc::new(StringArray::from_iter((0..rows).map(long_text))),
                    ],
                    None,
                )
                .expect("struct"),
            ),
        ];
        RecordBatch::try_new(schema, columns).expect("batch")
    }

    /// Every column of a small slice of a large batch is over-counted; its
    /// right-sized copy holds the same rows, no column of it is over-counted,
    /// and it is charged a fraction of the slice. A dictionary's values stay
    /// shared with the large batch, which every slice legitimately holds.
    #[test]
    fn a_small_slice_of_a_large_batch_is_copied() {
        let big = wide_batch(BIG_ROWS);
        let slice = big.slice(SLICE_OFFSET, SLICE_ROWS);
        let copied = sizer().right_size(slice.clone()).expect("right_size");
        assert_eq!(copied, slice, "same rows, nulls and strings, same order");
        for (field, column) in copied.schema().fields().iter().zip(copied.columns()) {
            assert!(
                !is_overcounted(column.as_ref()),
                "{}: {} B charged for {} B of rows",
                field.name(),
                column.get_array_memory_size(),
                visible_array_bytes(column.as_ref())
            );
        }
        let before = get_record_batch_memory_size(&slice);
        let after = get_record_batch_memory_size(&copied);
        assert!(
            after * MIN_SHRINK < before,
            "the copy is charged {after} B, the slice {before} B"
        );
    }

    /// A view column's copy gets views and a null bitmap of its own, not the
    /// large result's: short strings, which live inline in the views, and
    /// nullable long strings alike.
    #[test]
    fn a_slice_of_short_or_nullable_strings_gets_views_and_nulls_of_its_own() {
        let short = Arc::new(StringViewArray::from_iter(
            (0..HUGE_ROWS).map(|i| valid(i).then(|| format!("k{}", i % SHORT_KEYS))),
        )) as ArrayRef;
        let long = Arc::new(StringViewArray::from_iter((0..HUGE_ROWS).map(long_text))) as ArrayRef;
        for (name, column) in [("short", short), ("long", long)] {
            let slice = column.slice(SLICE_OFFSET, SLICE_ROWS);
            assert!(
                is_overcounted(slice.as_ref()),
                "{name}: the slice is over-counted"
            );
            let copy = copy_column(&slice).expect("copy");
            assert_eq!(&copy, &slice, "{name}: same strings and nulls");
            assert!(
                !is_overcounted(copy.as_ref()),
                "{name}: the copy is charged for its rows"
            );
            let nulls = copy.nulls().expect("nulls");
            assert_eq!(
                nulls.buffer().len(),
                SLICE_ROWS.div_ceil(8),
                "{name}: the copy's null bitmap is its own"
            );
        }
    }

    /// A slice of a list column is over-counted by its share of the large
    /// result's child values, and its copy keeps only its own child window.
    #[test]
    fn a_slice_of_a_list_column_is_copied() {
        let list = Arc::new(ListArray::from_iter_primitive::<Int64Type, _, _>(
            (0..BIG_ROWS).map(|i| Some((0..LIST_WIDTH).map(move |j| Some((i + j) as i64)))),
        )) as ArrayRef;
        let slice = list.slice(SLICE_OFFSET, SLICE_ROWS);
        assert!(is_overcounted(slice.as_ref()), "the slice is over-counted");
        let copy = copy_column(&slice).expect("copy");
        assert_eq!(&copy, &slice, "same lists");
        assert!(
            !is_overcounted(copy.as_ref()),
            "the copy is charged for its rows"
        );
    }

    /// A dictionary whose values fill its key type (all 128 an `Int8` key can
    /// index) is copied, keys and all, without overflowing the key type.
    #[test]
    fn a_dictionary_that_fills_its_key_type_is_copied() {
        let values: Vec<String> = (0..BIG_ROWS)
            .map(|i| format!("value {}", i % INT8_KEYS))
            .collect();
        let dictionary = Arc::new(
            values
                .iter()
                .map(String::as_str)
                .collect::<DictionaryArray<Int8Type>>(),
        ) as ArrayRef;
        assert_eq!(dictionary.as_any_dictionary().values().len(), INT8_KEYS);
        let slice = dictionary.slice(SLICE_OFFSET, SLICE_ROWS);
        assert!(
            is_overcounted(slice.as_ref()),
            "the slice's keys are over-counted"
        );
        let copy = copy_column(&slice).expect("copy");
        assert_eq!(&copy, &slice, "same keys and values");
        assert!(
            !is_overcounted(copy.as_ref()),
            "the copy is charged for its rows"
        );
    }

    /// A slice of a sparse list column is copied with only the child values
    /// its rows address, not one per row: a list with a value in one row of
    /// four, an all-null list, and a sparse list of fixed-size lists.
    #[test]
    fn a_slice_of_a_sparse_list_column_is_copied() {
        let sparse = Arc::new(ListArray::from_iter_primitive::<Int64Type, _, _>(
            (0..BIG_ROWS).map(|i| Some((i % SPARSE_EVERY == 0).then_some(Some(i as i64)))),
        )) as ArrayRef;
        let all_null = Arc::new(ListArray::from_iter_primitive::<Int64Type, _, _>(
            (0..BIG_ROWS).map(|_| None::<Vec<Option<i64>>>),
        )) as ArrayRef;
        let vectors = FixedSizeListArray::try_new(
            Arc::new(Field::new_list_field(DataType::Float32, false)),
            VECTOR_WIDTH,
            Arc::new(Float32Array::from_iter_values(
                (0..BIG_ROWS / SPARSE_EVERY * VECTOR_WIDTH as usize).map(|i| i as f32),
            )),
            None,
        )
        .expect("vectors");
        let sparse_vectors = Arc::new(
            ListArray::try_new(
                Arc::new(Field::new_list_field(vectors.data_type().clone(), false)),
                OffsetBuffer::from_lengths(
                    (0..BIG_ROWS).map(|i| usize::from(i % SPARSE_EVERY == 0)),
                ),
                Arc::new(vectors),
                None,
            )
            .expect("list of vectors"),
        ) as ArrayRef;
        for (name, column) in [
            ("sparse", sparse),
            ("all null", all_null),
            ("sparse vectors", sparse_vectors),
        ] {
            let slice = column.slice(SLICE_OFFSET, SLICE_ROWS);
            assert!(
                is_overcounted(slice.as_ref()),
                "{name}: the slice is over-counted"
            );
            let copy = copy_column(&slice).expect("copy");
            assert_eq!(&copy, &slice, "{name}: same lists");
            assert!(
                !is_overcounted(copy.as_ref()),
                "{name}: {} B charged for {} B of rows",
                copy.get_array_memory_size(),
                visible_array_bytes(copy.as_ref())
            );
        }
    }

    /// A slice of nested columns is right-sized field by field: a struct of a
    /// dictionary whose values fill its key type, long string views and
    /// integers, and a list of long string views. The copy holds the same
    /// rows, no field or list of it is over-counted, and it is charged a
    /// fraction of the slice.
    #[test]
    fn a_slice_of_nested_dictionaries_and_views_is_copied() {
        let values: Vec<String> = (0..BIG_ROWS)
            .map(|i| format!("value {}", i % INT8_KEYS))
            .collect();
        let codes: ArrayRef = Arc::new(
            values
                .iter()
                .map(String::as_str)
                .collect::<DictionaryArray<Int8Type>>(),
        );
        let names: ArrayRef = Arc::new(StringViewArray::from_iter((0..BIG_ROWS).map(long_text)));
        let ids: ArrayRef = Arc::new(Int64Array::from_iter_values(0..BIG_ROWS as i64));
        let record_fields = vec![
            Arc::new(Field::new("code", codes.data_type().clone(), false)),
            Arc::new(Field::new("name", DataType::Utf8View, true)),
            Arc::new(Field::new("id", DataType::Int64, false)),
        ];
        let record: ArrayRef = Arc::new(
            StructArray::try_new(
                record_fields.into(),
                vec![codes, Arc::clone(&names), ids],
                Some(NullBuffer::from_iter((0..BIG_ROWS).map(valid))),
            )
            .expect("struct"),
        );
        let name_lists: ArrayRef = Arc::new(
            ListArray::try_new(
                Arc::new(Field::new_list_field(DataType::Utf8View, true)),
                OffsetBuffer::from_lengths(std::iter::repeat_n(1, BIG_ROWS)),
                names,
                None,
            )
            .expect("list"),
        );
        let schema = Arc::new(Schema::new(vec![
            Field::new("record", record.data_type().clone(), true),
            Field::new("names", name_lists.data_type().clone(), false),
        ]));
        let big = RecordBatch::try_new(schema, vec![record, name_lists]).expect("batch");
        let slice = big.slice(SLICE_OFFSET, SLICE_ROWS);

        let copied = sizer().right_size(slice.clone()).expect("right_size");
        assert_eq!(copied, slice, "same rows, keys, strings and nulls");
        let record = copied.column(0).as_struct();
        assert_eq!(
            record.nulls().expect("nulls").buffer().len(),
            SLICE_ROWS.div_ceil(8),
            "the struct's null bitmap is its own"
        );
        for (field, column) in record.fields().iter().zip(record.columns()) {
            assert!(
                !is_overcounted(column.as_ref()),
                "{}: {} B charged for {} B of rows",
                field.name(),
                column.get_array_memory_size(),
                visible_array_bytes(column.as_ref())
            );
        }
        assert!(
            !is_overcounted(copied.column(1).as_ref()),
            "the list of names is charged for its rows"
        );
        let before = get_record_batch_memory_size(&slice);
        let after = get_record_batch_memory_size(&copied);
        assert!(
            after * MIN_SHRINK < before,
            "the copy is charged {after} B, the slice {before} B"
        );
    }

    /// A struct of long view strings it owns is measured with their
    /// out-of-line payload, so it does not read as over-counted and passes
    /// through as the same array.
    #[test]
    fn a_struct_that_owns_its_strings_passes_through() {
        let names: ArrayRef = Arc::new(StringViewArray::from_iter(
            (0..SLICE_ROWS).map(|i| Some(format!("a string much longer than a view {i}"))),
        ));
        let field = Arc::new(Field::new("name", DataType::Utf8View, true));
        let record: ArrayRef =
            Arc::new(StructArray::try_new(vec![field].into(), vec![names], None).expect("struct"));
        assert!(
            !is_overcounted(record.as_ref()),
            "the struct's strings are measured with their payload"
        );
        let schema = Arc::new(Schema::new(vec![Field::new(
            "record",
            record.data_type().clone(),
            false,
        )]));
        let batch = RecordBatch::try_new(schema, vec![Arc::clone(&record)]).expect("batch");
        let sizer = sizer();
        let out = sizer.right_size(batch).expect("right_size");
        assert!(Arc::ptr_eq(out.column(0), &record));
        assert_eq!(sizer.right_sized.value(), 0);
    }

    /// A `NULL` literal column uses no bytes and is never copied.
    #[test]
    fn a_null_column_passes_through() {
        let schema = Arc::new(Schema::new(vec![Field::new("x", DataType::Null, true)]));
        let nulls: ArrayRef = Arc::new(NullArray::new(BIG_ROWS));
        let sizer = sizer();
        for column in [nulls.slice(SLICE_OFFSET, SLICE_ROWS), nulls] {
            let batch = RecordBatch::try_new(Arc::clone(&schema), vec![column]).expect("batch");
            let out = sizer.right_size(batch.clone()).expect("right_size");
            assert_eq!(out, batch);
        }
        assert_eq!(sizer.right_sized.value(), 0);
    }

    /// A batch arrow's coalescer assembles from sparse string views, as a hash
    /// repartition does for each output partition, owns string blocks it fills
    /// only in part: it is over-counted, and its copy is not.
    #[test]
    fn a_coalesced_batch_of_part_filled_string_blocks_is_copied() {
        let schema = Arc::new(Schema::new(vec![Field::new(
            "s",
            DataType::Utf8View,
            false,
        )]));
        let source = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![Arc::new(StringViewArray::from_iter_values(
                (0..BIG_ROWS).map(|i| format!("customer name {i:09}")),
            ))],
        )
        .expect("batch");
        // One output partition's share of every input batch.
        let partition_rows =
            UInt32Array::from_iter_values((0..BIG_ROWS as u32).step_by(REPARTITION_FANOUT));
        let mut coalescer = BatchCoalescer::new(Arc::clone(&schema), SLICE_ROWS);
        let mut coalesced = Vec::new();
        while coalesced.len() < COALESCED_BATCHES {
            let share = take_record_batch(&source, &partition_rows).expect("take");
            coalescer.push_batch(share).expect("push");
            while let Some(batch) = coalescer.next_completed_batch() {
                coalesced.push(batch);
            }
        }
        let last = coalesced.last().expect("a coalesced batch");
        assert!(
            is_overcounted(last.column(0).as_ref()),
            "the coalesced batch is over-counted"
        );

        let copied = sizer().right_size(last.clone()).expect("right_size");
        assert_eq!(&copied, last, "same strings, same order");
        assert!(
            !is_overcounted(copied.column(0).as_ref()),
            "the copy is charged for its rows"
        );
    }

    /// Only the over-counted columns of a batch are copied; a column that owns
    /// its buffers comes back as the same array.
    #[test]
    fn only_the_over_counted_columns_are_copied() {
        let owned: ArrayRef = Arc::new(Int64Array::from_iter_values(0..SLICE_ROWS as i64));
        let big: ArrayRef = Arc::new(Int64Array::from_iter_values(0..BIG_ROWS as i64));
        let sliced = big.slice(SLICE_OFFSET, SLICE_ROWS);
        let schema = Arc::new(Schema::new(vec![
            Field::new("owned", DataType::Int64, false),
            Field::new("sliced", DataType::Int64, false),
        ]));
        let batch = RecordBatch::try_new(schema, vec![Arc::clone(&owned), sliced]).expect("batch");
        let out = sizer().right_size(batch.clone()).expect("right_size");
        assert_eq!(out, batch);
        assert!(
            Arc::ptr_eq(out.column(0), &owned),
            "the owned column is not copied"
        );
        assert!(
            !is_overcounted(out.column(1).as_ref()),
            "the slice is copied"
        );
    }

    /// A batch whose columns own their buffers, and a batch with no rows, pass
    /// through as they came, without counting a copy.
    #[test]
    fn a_batch_that_owns_its_buffers_passes_through() {
        let metrics = ExecutionPlanMetricsSet::new();
        let sizer = BuildSizer::new(&metrics, 0);
        for batch in [wide_batch(SLICE_ROWS), wide_batch(0)] {
            let out = sizer.right_size(batch.clone()).expect("right_size");
            assert_eq!(out, batch);
        }
        assert_eq!(sizer.right_sized.value(), 0);
        assert_eq!(sizer.uncharged.value(), 0);
    }

    /// A key is cast from one distinct value per two non-null rows: at
    /// exactly half, not one below, and not when the row or distinct count is
    /// missing. Nulls are left out of the rows only when their count is
    /// exact.
    #[test]
    fn a_key_is_mostly_distinct_from_one_value_per_two_set_rows() {
        let schema = Schema::new(vec![Field::new("v", DataType::Utf8View, true)]);
        let stats = |rows: Option<usize>, distinct: Option<usize>, nulls: Precision<usize>| {
            let mut stats = Statistics::new_unknown(&schema);
            stats.num_rows = rows.map_or(Precision::Absent, Precision::Exact);
            let column = &mut stats.column_statistics[0];
            column.distinct_count = distinct.map_or(Precision::Absent, Precision::Inexact);
            column.null_count = nulls;
            stats
        };
        let unknown = Precision::Absent;
        for (rows, distinct, nulls, cast) in [
            (Some(100), Some(50), unknown, true),
            (Some(100), Some(49), unknown, false),
            (Some(100), Some(100), unknown, true),
            (None, Some(50), unknown, false),
            (Some(100), None, unknown, false),
            (Some(100), Some(20), Precision::Exact(60), true),
            (Some(100), Some(19), Precision::Exact(60), false),
            (Some(100), Some(0), Precision::Exact(100), true),
            // A filter's null count, capped at its rows: all rows count.
            (Some(100), Some(20), Precision::Inexact(100), false),
        ] {
            assert_eq!(
                mostly_distinct(&stats(rows, distinct, nulls), 0),
                cast,
                "rows {rows:?}, distinct {distinct:?}, nulls {nulls:?}"
            );
        }
    }

    /// Files of [`sketched_table`].
    const SKETCHED_FILES: usize = 2;
    /// Rows of each of them.
    const SKETCHED_ROWS_PER_FILE: usize = 2_000;
    /// Distinct values of [`sketched_table`]'s `few` column.
    const SKETCHED_FEW_VALUES: usize = 10;
    /// [`sketched_table`]'s `sparse` column is set on one row in this many:
    /// fewer than one distinct value per two rows, counting its nulls.
    const SKETCHED_SPARSE_EVERY: usize = 3;

    /// A table of `k`, unique, and three text columns long enough to sit out
    /// of line in a view: `many`, unique; `few`, one of
    /// [`SKETCHED_FEW_VALUES`] values; and `sparse`, unique where set, set on
    /// one row in [`SKETCHED_SPARSE_EVERY`]. Its files carry each column's
    /// distinct-count sketch and null count, as every table's do.
    fn sketched_table(dir: &TempDir) -> Supertable {
        let schema = Arc::new(Schema::new(vec![
            Field::new("k", DataType::Int64, false),
            Field::new("few", DataType::Utf8, false),
            Field::new("many", DataType::Utf8, false),
            Field::new("sparse", DataType::Utf8, true),
        ]));
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let options = SupertableOptions::new(Arc::clone(&schema), vec![], vec![])
            .expect("options")
            .with_storage(storage);
        let st = Supertable::create(options).expect("create");
        for file in 0..SKETCHED_FILES {
            let rows = file * SKETCHED_ROWS_PER_FILE..(file + 1) * SKETCHED_ROWS_PER_FILE;
            let batch = RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(Int64Array::from_iter_values(rows.clone().map(|i| i as i64))),
                    Arc::new(StringArray::from_iter_values(
                        rows.clone()
                            .map(|i| format!("a value of few {}", i % SKETCHED_FEW_VALUES)),
                    )),
                    Arc::new(StringArray::from_iter_values(
                        rows.clone().map(|i| format!("a value of its own {i:08}")),
                    )),
                    Arc::new(StringArray::from_iter(rows.map(|i| {
                        (i % SKETCHED_SPARSE_EVERY == 0).then(|| format!("a sparse value {i:08}"))
                    }))),
                ],
            )
            .expect("batch");
            let mut writer = st.writer().expect("writer");
            writer.append(&batch).expect("append");
            writer.commit().expect("commit");
        }
        st
    }

    /// Over a table's own scan, a sort casts a text key only where the
    /// table's sketches put its set values at mostly distinct, through a
    /// filter as well, and gives the rows in order either way.
    #[test]
    fn a_tables_sketches_decide_which_text_keys_are_cast() {
        let dir = TempDir::new().expect("tempdir");
        let reader = sketched_table(&dir).reader().expect("reader");
        for (sql, casts) in [
            ("SELECT k, many FROM supertable ORDER BY many", true),
            (
                "SELECT k, many FROM supertable WHERE k % 3 = 0 ORDER BY many",
                true,
            ),
            ("SELECT k, few FROM supertable ORDER BY few, k", false),
            // The sorted check reads a null as "", so it passes only with
            // the nulls first.
            (
                "SELECT k, sparse FROM supertable ORDER BY sparse NULLS FIRST",
                true,
            ),
        ] {
            let plan = reader
                .query_sql(&format!("EXPLAIN {sql}"))
                .expect("explain")
                .iter()
                .flat_map(|batch| {
                    let lines = batch.column(1).as_string::<i32>().clone();
                    (0..lines.len()).map(move |i| lines.value(i).to_owned())
                })
                .collect::<Vec<_>>()
                .join("\n");
            assert_eq!(plan.contains("SortKeyCastExec"), casts, "{sql}:\n{plan}");
            let out = reader.query_sql(sql).expect("query");
            let keys: Vec<String> = out
                .iter()
                .flat_map(|batch| {
                    let key = cast(batch.column(1), &DataType::Utf8).expect("text");
                    let key = key.as_string::<i32>().clone();
                    (0..key.len()).map(move |i| key.value(i).to_owned())
                })
                .collect();
            assert!(!keys.is_empty(), "{sql}: rows");
            assert!(keys.is_sorted(), "{sql}: rows in key order");
        }
    }
}
