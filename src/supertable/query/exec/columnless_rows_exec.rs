// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! [`ColumnlessRowsExec`]: the rows of a count an index answered, with no
//! columns, made a batch at a time as they are read.

use std::{fmt, sync::Arc};

use arrow_array::{RecordBatch, RecordBatchOptions};
use arrow_schema::{Schema, SchemaRef};
use datafusion::{
    common::{Statistics, stats::Precision, tree_node::TreeNodeRecursion},
    error::{DataFusionError, Result as DfResult},
    execution::TaskContext,
    physical_expr::{LexOrdering, PhysicalExpr},
    physical_plan::{
        DisplayAs, DisplayFormatType, ExecutionPlan, PlanProperties, SendableRecordBatchStream,
        stream::RecordBatchStreamAdapter,
        streaming::{PartitionStream, StreamingTableExec},
    },
};
use futures::stream;

/// `total` rows with no columns, in batches of at most `batch_size`, each made
/// when it is read. Its statistics hold the exact row count, so a `COUNT(*)`
/// above it is answered without reading a batch; a constant evaluated per row
/// is never wider than a batch. Nothing is held for the rows up front, so a
/// count of billions of rows costs no memory for its batches.
#[derive(Debug)]
pub(crate) struct ColumnlessRowsExec {
    rows: StreamingTableExec,
    total: u64,
}

impl ColumnlessRowsExec {
    pub(crate) fn try_new(total: u64, batch_size: usize) -> DfResult<Self> {
        let schema: SchemaRef = Arc::new(Schema::empty());
        let partition = ColumnlessRows {
            schema: Arc::clone(&schema),
            total,
            batch_size: batch_size.max(1) as u64,
        };
        let rows = StreamingTableExec::try_new(
            schema,
            vec![Arc::new(partition)],
            None,
            Vec::<LexOrdering>::new(),
            false,
            None,
        )?;
        Ok(Self { rows, total })
    }
}

impl DisplayAs for ColumnlessRowsExec {
    fn fmt_as(&self, _t: DisplayFormatType, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "ColumnlessRowsExec: rows={}", self.total)
    }
}

impl ExecutionPlan for ColumnlessRowsExec {
    fn name(&self) -> &'static str {
        "ColumnlessRowsExec"
    }
    /// Evaluates no expressions of its own.
    fn apply_expressions(
        &self,
        _f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> DfResult<TreeNodeRecursion>,
    ) -> DfResult<TreeNodeRecursion> {
        Ok(TreeNodeRecursion::Continue)
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        self.rows.properties()
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        Vec::new()
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> DfResult<Arc<dyn ExecutionPlan>> {
        if !children.is_empty() {
            return Err(DataFusionError::Internal(format!(
                "ColumnlessRowsExec has no children; got {}",
                children.len()
            )));
        }
        Ok(self)
    }

    fn partition_statistics(&self, _partition: Option<usize>) -> DfResult<Arc<Statistics>> {
        let mut statistics = Statistics::new_unknown(&self.schema());
        statistics.num_rows = Precision::Exact(usize::try_from(self.total).unwrap_or(usize::MAX));
        statistics.total_byte_size = Precision::Exact(0);
        Ok(Arc::new(statistics))
    }

    fn execute(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> DfResult<SendableRecordBatchStream> {
        self.rows.execute(partition, context)
    }
}

/// The one partition of a [`ColumnlessRowsExec`].
#[derive(Debug)]
struct ColumnlessRows {
    schema: SchemaRef,
    total: u64,
    batch_size: u64,
}

impl PartitionStream for ColumnlessRows {
    fn schema(&self) -> &SchemaRef {
        &self.schema
    }

    fn execute(&self, _context: Arc<TaskContext>) -> SendableRecordBatchStream {
        let schema = Arc::clone(&self.schema);
        let (total, batch_size) = (self.total, self.batch_size);
        let batches = stream::iter((0..total.div_ceil(batch_size)).map(move |batch| {
            let rows = (total - batch * batch_size).min(batch_size) as usize;
            RecordBatch::try_new_with_options(
                Arc::clone(&schema),
                vec![],
                &RecordBatchOptions::new().with_row_count(Some(rows)),
            )
            .map_err(DataFusionError::from)
        }));
        Box::pin(RecordBatchStreamAdapter::new(
            Arc::clone(&self.schema),
            batches,
        ))
    }
}

#[cfg(test)]
mod tests {
    use datafusion::{
        physical_plan::{StatisticsArgs, StatisticsContext},
        prelude::SessionContext,
    };
    use futures::StreamExt;

    use super::*;

    /// Rows in a batch of the tests' plans.
    const BATCH: usize = 8;
    /// Rows a count over billions of rows reports.
    const HUGE_TOTAL: u64 = 100_000_000_000;

    /// The rows come in batches of `BATCH`, the last holding the rest, and the statistics
    /// hold their exact count.
    #[tokio::test]
    async fn the_rows_come_a_batch_at_a_time_and_the_statistics_count_them() {
        let total = 3 * BATCH as u64 + 5;
        let exec = ColumnlessRowsExec::try_new(total, BATCH).expect("exec");
        let statistics = StatisticsContext::new()
            .compute(&exec, &StatisticsArgs::new())
            .expect("statistics");
        assert_eq!(statistics.num_rows, Precision::Exact(total as usize));
        let context = SessionContext::new().task_ctx();
        let rows: Vec<usize> = exec
            .execute(0, context)
            .expect("execute")
            .map(|batch| batch.expect("batch").num_rows())
            .collect()
            .await;
        assert_eq!(rows, [BATCH, BATCH, BATCH, 5]);
        let empty = ColumnlessRowsExec::try_new(0, BATCH).expect("exec");
        let context = SessionContext::new().task_ctx();
        assert_eq!(empty.execute(0, context).expect("execute").count().await, 0);
    }

    /// A count of billions of rows builds nothing up front: its first batch is read at once,
    /// and its statistics hold the count.
    #[tokio::test]
    async fn a_count_of_billions_of_rows_makes_its_batches_as_they_are_read() {
        let exec = ColumnlessRowsExec::try_new(HUGE_TOTAL, BATCH).expect("exec");
        assert_eq!(
            StatisticsContext::new()
                .compute(&exec, &StatisticsArgs::new())
                .expect("statistics")
                .num_rows,
            Precision::Exact(HUGE_TOTAL as usize)
        );
        let context = SessionContext::new().task_ctx();
        let mut batches = exec.execute(0, context).expect("execute");
        let first = batches.next().await.expect("a batch").expect("batch");
        assert_eq!(first.num_rows(), BATCH);
    }
}
