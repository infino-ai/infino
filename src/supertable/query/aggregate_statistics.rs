// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! [`AggregateStatisticsWithoutJoins`]: DataFusion's `AggregateStatistics`, kept to the parts of
//! a plan whose statistics are known to describe their rows.
//!
//! `AggregateStatistics` answers an aggregate with no `GROUP BY` (`COUNT(*)`, `COUNT(DISTINCT c)`,
//! `SUM`, `MIN`, `MAX`) from its input's statistics, without reading a row, when the statistics
//! it needs are exact. A scan's often are: on a table with no deletes the scan reports its row
//! count, `_id`'s distinct count, and each column's sum, minimum and maximum as exact.
//!
//! DataFusion 56's joins copy each input's column statistics to their output and leave them
//! marked exact, though a join drops and repeats rows. Over a join, `COUNT(DISTINCT a._id)` was
//! answered with the table's row count when no row matched, and `SUM(a.v)` with the whole
//! column's sum when only some rows did.
//!
//! This rule runs DataFusion's on a subtree only when every row it produces comes from a leaf
//! whose statistics are its own (a table scan, a count, no rows, one placeholder row), through
//! nodes with one input or a union. A union adds its inputs' row counts, null counts and sums,
//! and takes the least minimum and the greatest maximum, all of which stay exact for
//! `UNION ALL`. Anything else, a join or a leaf that carries statistics from elsewhere (a
//! materialized CTE's scan carries its body's), leaves the aggregate above it to read its rows.
//!
//! Once DataFusion's joins mark the statistics they copy as inexact, DataFusion's own rule is
//! right over joins too, and this one can go.

use std::sync::Arc;

use datafusion::{
    common::tree_node::{Transformed, TransformedResult, TreeNode, TreeNodeRecursion},
    config::ConfigOptions,
    datasource::source::DataSourceExec,
    error::Result as DfResult,
    physical_optimizer::{
        ConfigOnlyContext, PhysicalOptimizerContext, PhysicalOptimizerRule,
        aggregate_statistics::AggregateStatistics,
    },
    physical_plan::{
        ExecutionPlan,
        empty::EmptyExec,
        placeholder_row::PlaceholderRowExec,
        union::{InterleaveExec, UnionExec},
    },
};

use crate::supertable::query::exec::{
    cached_scan_exec::CachedScanExec, columnless_rows_exec::ColumnlessRowsExec,
};

/// Rule name, as DataFusion lists it in `EXPLAIN VERBOSE`.
const RULE_NAME: &str = "AggregateStatisticsWithoutJoins";

/// DataFusion's `AggregateStatistics`, run only where every statistic describes the rows it
/// counts; see the module docs.
#[derive(Debug, Default)]
pub(crate) struct AggregateStatisticsWithoutJoins;

impl PhysicalOptimizerRule for AggregateStatisticsWithoutJoins {
    fn optimize(
        &self,
        plan: Arc<dyn ExecutionPlan>,
        config: &ConfigOptions,
    ) -> DfResult<Arc<dyn ExecutionPlan>> {
        self.optimize_with_context(plan, &ConfigOnlyContext::new(config))
    }

    fn optimize_with_context(
        &self,
        plan: Arc<dyn ExecutionPlan>,
        context: &dyn PhysicalOptimizerContext,
    ) -> DfResult<Arc<dyn ExecutionPlan>> {
        // Below a node that stops it, each input may hold an aggregate of its own. DataFusion's
        // walks guard their recursion, so a deep plan does not run out of stack here. Each node
        // checks its whole subtree, so a plan is walked once per level; plans are tens of nodes.
        plan.transform_down(|node| {
            if !statistics_describe_rows(&node)? {
                return Ok(Transformed::no(node));
            }
            let answered =
                AggregateStatistics::new().optimize_with_context(Arc::clone(&node), context)?;
            let replaced = !Arc::ptr_eq(&node, &answered);
            Ok(Transformed::new(
                answered,
                replaced,
                TreeNodeRecursion::Jump,
            ))
        })
        .data()
    }

    fn name(&self) -> &str {
        RULE_NAME
    }

    /// DataFusion's rule changes the nullability of the columns it answers, so its schema check
    /// is off, and this one's with it.
    fn schema_check(&self) -> bool {
        AggregateStatistics::new().schema_check()
    }
}

/// Whether every row `plan` produces comes from a leaf whose statistics are its own, through
/// nodes with one input or unions.
fn statistics_describe_rows(plan: &Arc<dyn ExecutionPlan>) -> DfResult<bool> {
    plan.exists(|node| Ok(!statistics_stay_true(node.as_ref())))
        .map(|stopped| !stopped)
}

/// Whether `node`'s statistics describe its rows when its inputs' do: a leaf whose statistics
/// are its own, a node with one input, or a union. A node with one input either passes its
/// input's statistics on or reports them as unknown or inexact, which no aggregate is answered
/// from.
fn statistics_stay_true(node: &dyn ExecutionPlan) -> bool {
    match node.children().len() {
        0 => {
            node.is::<DataSourceExec>()
                || node.is::<CachedScanExec>()
                || node.is::<ColumnlessRowsExec>()
                || node.is::<EmptyExec>()
                || node.is::<PlaceholderRowExec>()
        }
        1 => true,
        _ => node.is::<UnionExec>() || node.is::<InterleaveExec>(),
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow_array::{Array, Int64Array, RecordBatch, StringArray, cast::AsArray};
    use arrow_schema::{DataType, Field, Schema};
    use datafusion::{
        common::{ScalarValue, Statistics, stats::Precision, utils::expr::COUNT_STAR_EXPANSION},
        config::ConfigOptions,
        functions_aggregate::count::count_udaf,
        physical_expr::{
            aggregate::AggregateExprBuilder,
            expressions::{Literal, col, lit},
        },
        physical_optimizer::PhysicalOptimizerRule,
        physical_plan::{
            ExecutionPlan, Partitioning,
            aggregates::{AggregateExec, AggregateMode, PhysicalGroupBy},
            empty::EmptyExec,
            materialized_cte::MaterializedCteScanExec,
            placeholder_row::PlaceholderRowExec,
            projection::ProjectionExec,
            repartition::RepartitionExec,
            union::InterleaveExec,
        },
    };
    use tempfile::TempDir;

    use crate::{
        storage::{LocalFsStorageProvider, StorageProvider},
        supertable::{
            Supertable, SupertableOptions, SupertableReader,
            query::{
                aggregate_statistics::AggregateStatisticsWithoutJoins,
                column_cache::DecodedColumnCache,
            },
        },
    };

    /// The keys of [`small_table`], one row each.
    const KEYS: [&str; 4] = ["a", "b", "c", "d"];
    /// The values of [`small_table`], by row: they sum to 10.
    const VALUES: [i64; 4] = [1, 2, 3, 4];
    /// The rows a materialized CTE's body reports in the plan-level test.
    const CTE_BODY_ROWS: usize = 7;
    /// Bytes of decoded columns a table may keep: room for all of [`small_table`]'s.
    const DECODED_KEPT_BYTES: usize = 1 << 20;
    /// Inputs to the plan-level interleave, one row each.
    const INTERLEAVED_INPUTS: usize = 2;
    /// Partitions of each input to the plan-level interleave.
    const INTERLEAVED_PARTITIONS: usize = 2;

    /// A table of `k` and `v`, one row per entry of [`KEYS`] and [`VALUES`], in one file with no
    /// deletes, so its scan's statistics are exact. With `keep_decoded`, the table keeps decoded
    /// columns between statements, and its scan is a `CachedScanExec`.
    fn small_table(dir: &TempDir, keep_decoded: bool) -> Supertable {
        let schema = Arc::new(Schema::new(vec![
            Field::new("k", DataType::Utf8, false),
            Field::new("v", DataType::Int64, false),
        ]));
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let mut options = SupertableOptions::new(Arc::clone(&schema), vec![], vec![])
            .expect("options")
            .with_storage(storage);
        if keep_decoded {
            options.decoded_columns = Some(Arc::new(DecodedColumnCache::new(DECODED_KEPT_BYTES)));
        }
        let st = Supertable::create(options).expect("create");
        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(StringArray::from(KEYS.to_vec())),
                Arc::new(Int64Array::from(VALUES.to_vec())),
            ],
        )
        .expect("batch");
        let mut writer = st.writer().expect("writer");
        writer.append(&batch).expect("append");
        writer.commit().expect("commit");
        st
    }

    /// The one row `sql` returns, each column as an `i64`.
    fn one_row(reader: &SupertableReader, sql: &str) -> Vec<i64> {
        let batches = reader.query_sql(sql).expect("query");
        let batch = batches
            .iter()
            .find(|batch| batch.num_rows() > 0)
            .expect("a row");
        assert_eq!(batch.num_rows(), 1, "{sql}");
        batch
            .columns()
            .iter()
            .map(|column| {
                column
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .expect("an Int64 column")
                    .value(0)
            })
            .collect()
    }

    /// The physical plan DataFusion runs for `sql`, as `EXPLAIN` prints it.
    fn explained_plan(reader: &SupertableReader, sql: &str) -> String {
        reader
            .query_sql(&format!("EXPLAIN {sql}"))
            .expect("explain")
            .iter()
            .flat_map(|batch| {
                let lines = batch.column(1).as_string::<i32>().clone();
                (0..lines.len()).map(move |i| lines.value(i).to_owned())
            })
            .collect::<Vec<_>>()
            .join("\n")
    }

    /// Whether DataFusion answered `sql`'s aggregate from statistics: it replaces the aggregate
    /// and its input with a one-row placeholder.
    fn answered_from_statistics(reader: &SupertableReader, sql: &str) -> bool {
        explained_plan(reader, sql).contains("PlaceholderRowExec")
    }

    /// Aggregates over joins that drop or repeat rows read those rows: each answer is the join's,
    /// not the table's that the scan's exact statistics describe.
    #[test]
    fn aggregates_over_joins_read_the_rows_the_join_keeps() {
        let dir = TempDir::new().expect("tempdir");
        let st = small_table(&dir, false);
        let reader = st.reader().expect("reader");
        for (sql, want) in [
            // No key equals a value, so the join keeps no row.
            (
                "SELECT count(DISTINCT a._id), count(DISTINCT b._id) \
                 FROM supertable a JOIN supertable b ON a.k = CAST(b.v AS VARCHAR)",
                vec![0, 0],
            ),
            // The join keeps c and d.
            (
                "SELECT sum(a.v), min(a.v), max(a.v) \
                 FROM supertable a JOIN supertable b ON a.k = b.k AND b.v > 2",
                vec![7, 3, 4],
            ),
            // Each row pairs with the rows of its value or more: 4 + 3 + 2 + 1 rows.
            (
                "SELECT count(*), sum(a.v) FROM supertable a JOIN supertable b ON a.v <= b.v",
                vec![10, 20],
            ),
            // Each row of a, once per row of b.
            (
                "SELECT count(*), sum(a.v), count(DISTINCT a._id), count(DISTINCT b._id) \
                 FROM supertable a CROSS JOIN supertable b",
                vec![16, 40, 4, 4],
            ),
            // A left join keeps every row of a, and b's side is null where it doesn't match.
            (
                "SELECT sum(a.v), sum(b.v), count(b.v) \
                 FROM supertable a LEFT JOIN supertable b ON a.k = b.k AND b.v > 3",
                vec![10, 4, 1],
            ),
            // A semi join keeps c and d.
            (
                "SELECT count(*), sum(v) FROM supertable \
                 WHERE k IN (SELECT k FROM supertable WHERE v > 2)",
                vec![2, 7],
            ),
            (
                "SELECT count(*), sum(a.v) FROM supertable a \
                 WHERE EXISTS (SELECT 1 FROM supertable b WHERE b.k = a.k AND b.v > 3)",
                vec![1, 4],
            ),
            // An anti join keeps a and b.
            (
                "SELECT count(*), sum(v) FROM supertable \
                 WHERE k NOT IN (SELECT k FROM supertable WHERE v > 2)",
                vec![2, 3],
            ),
            // A union with a join in one branch: the table's 4 rows, and d once from the join.
            (
                "SELECT count(*), sum(v) FROM (SELECT v FROM supertable UNION ALL \
                 SELECT a.v FROM supertable a JOIN supertable b ON a.k = b.k AND b.v > 3)",
                vec![5, 14],
            ),
        ] {
            assert_eq!(one_row(&reader, sql), want, "{sql}");
            assert!(!answered_from_statistics(&reader, sql), "{sql}");
        }
    }

    /// Where every row comes from a scan through single inputs or unions, DataFusion still
    /// answers from statistics: over the table alone, over a `UNION ALL`, and inside a join's
    /// input, whether the table's scan reads its files or the columns it keeps decoded. A
    /// union's distinct count, which no statistic gives exactly, reads its rows.
    #[test]
    fn aggregates_without_a_join_below_still_answer_from_statistics() {
        for keep_decoded in [false, true] {
            let dir = TempDir::new().expect("tempdir");
            let st = small_table(&dir, keep_decoded);
            let reader = st.reader().expect("reader");
            assert_eq!(
                explained_plan(&reader, "SELECT v FROM supertable").contains("CachedScanExec"),
                keep_decoded
            );
            let alone = "SELECT count(*), min(v), max(v), sum(v) FROM supertable";
            assert_eq!(one_row(&reader, alone), vec![4, 1, 4, 10]);
            assert!(answered_from_statistics(&reader, alone), "{alone}");
            let union = "SELECT count(*), min(v), max(v), sum(v) \
                         FROM (SELECT v FROM supertable UNION ALL SELECT v FROM supertable)";
            assert_eq!(one_row(&reader, union), vec![8, 1, 4, 20]);
            assert!(answered_from_statistics(&reader, union), "{union}");
            // A union's distinct count is not the sum of its inputs': both hold the same 4 ids.
            let distinct = "SELECT count(DISTINCT _id) \
                            FROM (SELECT _id FROM supertable UNION ALL SELECT _id FROM supertable)";
            assert_eq!(one_row(&reader, distinct), vec![4]);
            assert!(!answered_from_statistics(&reader, distinct));
            // The subquery's maximum is answered from statistics; the join reads its rows.
            let inside = "SELECT a.v FROM supertable a \
                          JOIN (SELECT max(v) AS m FROM supertable) s ON a.v = s.m";
            assert_eq!(one_row(&reader, inside), vec![4]);
            assert!(answered_from_statistics(&reader, inside), "{inside}");
        }
    }

    /// `COUNT(*)` over `input`, as DataFusion plans it in one step.
    fn count_over(input: Arc<dyn ExecutionPlan>) -> Arc<dyn ExecutionPlan> {
        let schema = input.schema();
        let count = AggregateExprBuilder::new(count_udaf(), vec![lit(COUNT_STAR_EXPANSION)])
            .schema(Arc::clone(&schema))
            .alias("count(*)")
            .build()
            .expect("count");
        Arc::new(
            AggregateExec::try_new(
                AggregateMode::Single,
                PhysicalGroupBy::default(),
                vec![Arc::new(count)],
                vec![None],
                input,
                schema,
            )
            .expect("aggregate"),
        )
    }

    /// A leaf whose statistics come from elsewhere stops the rule, however the SQL reached it: a
    /// materialized CTE's scan reports its body's statistics, join and all. A leaf of no rows,
    /// whose statistics are its own, still answers.
    #[test]
    fn a_leaf_with_borrowed_statistics_stops_the_rule() {
        let schema = Arc::new(Schema::new(vec![Field::new("v", DataType::Int64, false)]));
        let mut body = Statistics::new_unknown(&schema);
        body.num_rows = Precision::Exact(CTE_BODY_ROWS);
        let scan = MaterializedCteScanExec::new(0, "j", Arc::clone(&schema), 1)
            .with_body_statistics(Arc::new(body));
        let rule = AggregateStatisticsWithoutJoins;
        let config = ConfigOptions::new();
        let over_scan = rule
            .optimize(count_over(Arc::new(scan)), &config)
            .expect("optimize");
        assert!(
            over_scan.is::<AggregateExec>(),
            "a CTE scan's count reads its rows"
        );
        let over_empty = rule
            .optimize(
                count_over(Arc::new(EmptyExec::new(Arc::clone(&schema)))),
                &config,
            )
            .expect("optimize");
        assert!(
            !over_empty.is::<AggregateExec>(),
            "no rows' count is answered"
        );
        // An interleave of inputs partitioned alike is a union: its count is its inputs' rows,
        // one each, added up.
        let partitioned = || -> Arc<dyn ExecutionPlan> {
            let key = col("v", &schema).expect("v");
            Arc::new(
                RepartitionExec::try_new(
                    Arc::new(PlaceholderRowExec::new(Arc::clone(&schema))),
                    Partitioning::Hash(vec![key], INTERLEAVED_PARTITIONS),
                )
                .expect("repartition"),
            )
        };
        let interleave =
            InterleaveExec::try_new((0..INTERLEAVED_INPUTS).map(|_| partitioned()).collect())
                .expect("interleave");
        let over_interleave = rule
            .optimize(count_over(Arc::new(interleave)), &config)
            .expect("optimize");
        let answer = over_interleave
            .downcast_ref::<ProjectionExec>()
            .and_then(|projection| projection.expr()[0].expr.downcast_ref::<Literal>())
            .map(Literal::value);
        let rows = i64::try_from(INTERLEAVED_INPUTS).expect("rows");
        assert_eq!(answer, Some(&ScalarValue::Int64(Some(rows))));
    }
}
