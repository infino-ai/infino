// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! [`EmptyInputPlan`] — a physical optimizer rule that plans an operator
//! over a scan known to return no rows as a scan of no rows itself.
//!
//! A table scan whose filters rule out every superfile (a term no superfile
//! holds, a range outside every superfile's min/max) is planned as an
//! `EmptyExec`. DataFusion still plans and runs everything above it: the
//! filter, the round-robin repartition `EnforceDistribution` adds to spread
//! it over every core, the final projection. Running that tree starts one
//! task per partition and builds each operator's metrics per partition,
//! and dropping it frees them again, all to return nothing. For a selective
//! query that matches no row this is most of the time the query takes.
//!
//! The rule runs first among the physical rules, on the plan as DataFusion
//! first builds it. It walks the plan bottom-up and replaces each operator
//! that returns no row when its inputs return none (a filter, a projection,
//! a sort, a limit, a repartition, a merge of partitions, a union of empty
//! inputs) by an `EmptyExec` of the operator's own schema and partition
//! count. The rules after it then plan around a plan of no rows. Operators
//! that make rows from no input are left alone: an aggregate without
//! `GROUP BY` still returns its one row (`COUNT(*)` of nothing is 0), and
//! a join is left as DataFusion planned it.
//!
//! [`ruled_out_selection`] goes further for the commonest such statement, a
//! selection from one table: its filters, read against the manifest's
//! statistics before the statement is optimized, can rule out every
//! superfile, and then the statement returns no row whatever the optimizer
//! and the physical planner would make of it. Planning those is most of
//! what such a statement costs once its scan reads nothing, so the caller
//! answers it as no rows of the statement's own columns instead.

use std::sync::Arc;

use arrow_schema::SchemaRef;
use datafusion::{
    common::tree_node::{Transformed, TreeNode, TreeNodeRecursion},
    config::ConfigOptions,
    error::Result as DfResult,
    execution::session_state::SessionState,
    logical_expr::{Expr, FetchType, Limit, LogicalPlan, SkipType, utils::split_conjunction},
    optimizer::{Optimizer, simplify_expressions::SimplifyExpressions},
    physical_optimizer::PhysicalOptimizerRule,
    physical_plan::{
        ExecutionPlan, ExecutionPlanProperties,
        coalesce_partitions::CoalescePartitionsExec,
        coop::CooperativeExec,
        empty::EmptyExec,
        filter::FilterExec,
        limit::{GlobalLimitExec, LocalLimitExec},
        projection::ProjectionExec,
        repartition::RepartitionExec,
        sorts::{sort::SortExec, sort_preserving_merge::SortPreservingMergeExec},
        union::UnionExec,
    },
};

use crate::supertable::query::{covered_agg::supertable_provider, provider::SupertableProvider};

/// Rule name, as DataFusion lists it in `EXPLAIN VERBOSE`.
const RULE_NAME: &str = "EmptyInputPlan";

/// Plans an operator over inputs of no rows as no rows; see the module docs.
#[derive(Debug, Default)]
pub(crate) struct EmptyInputPlan;

impl PhysicalOptimizerRule for EmptyInputPlan {
    fn optimize(
        &self,
        plan: Arc<dyn ExecutionPlan>,
        _config: &ConfigOptions,
    ) -> DfResult<Arc<dyn ExecutionPlan>> {
        // Bottom-up, so a chain of such operators over one empty scan folds
        // into a single `EmptyExec` in one walk.
        plan.transform_up(|node| {
            if returns_no_rows_on_empty_inputs(node.as_ref())
                && !node.children().is_empty()
                && node.children().iter().all(|child| is_empty(child.as_ref()))
            {
                let partitions = node.output_partitioning().partition_count();
                let empty = EmptyExec::new(node.schema()).with_partitions(partitions);
                return Ok(Transformed::yes(Arc::new(empty) as Arc<dyn ExecutionPlan>));
            }
            Ok(Transformed::no(node))
        })
        .map(|transformed| transformed.data)
    }

    fn name(&self) -> &str {
        RULE_NAME
    }

    fn schema_check(&self) -> bool {
        true
    }
}

/// Whether `plan` is a plan of no rows.
fn is_empty(plan: &dyn ExecutionPlan) -> bool {
    plan.downcast_ref::<EmptyExec>().is_some()
}

/// Whether `plan` returns no row whenever its inputs return none: each of
/// these only filters, reorders, regroups or reshapes the rows it reads.
fn returns_no_rows_on_empty_inputs(plan: &dyn ExecutionPlan) -> bool {
    plan.downcast_ref::<FilterExec>().is_some()
        || plan.downcast_ref::<ProjectionExec>().is_some()
        || plan.downcast_ref::<RepartitionExec>().is_some()
        || plan.downcast_ref::<CoalescePartitionsExec>().is_some()
        || plan.downcast_ref::<SortExec>().is_some()
        || plan.downcast_ref::<SortPreservingMergeExec>().is_some()
        || plan.downcast_ref::<GlobalLimitExec>().is_some()
        || plan.downcast_ref::<LocalLimitExec>().is_some()
        || plan.downcast_ref::<CooperativeExec>().is_some()
        || plan.downcast_ref::<UnionExec>().is_some()
}

/// The columns `plan` returns when it is a selection from one table that
/// returns no row: a plan of projections, filters, sorts, limits of
/// literal bounds and aliases over one scan of a catalog table, no other
/// relation, whose filters right over the scan rule out every superfile by
/// the manifest's statistics. `None` for any other plan, when a superfile
/// is kept, or when the physical planner cannot build one of the plan's
/// expressions.
///
/// A filter higher up is not read: a projection under it may have given
/// another column the name a table column has. The columns are the plan's
/// once analyzed and its expressions simplified, as the optimizer first
/// does, then typed again from those expressions: they already carry the
/// output types the optimizer would leave (string views widened back) and
/// the nullability folding settles, as the planned statement's do.
pub(crate) async fn ruled_out_selection(
    plan: &LogicalPlan,
    state: &SessionState,
) -> DfResult<Option<SchemaRef>> {
    let mut scans: Vec<SupertableProvider> = Vec::new();
    let mut filters: Vec<Expr> = Vec::new();
    let mut selection = true;
    plan.apply_with_subqueries(|node| {
        match node {
            LogicalPlan::Projection(_) | LogicalPlan::Sort(_) | LogicalPlan::SubqueryAlias(_) => {}
            LogicalPlan::Limit(limit) => {
                if !has_literal_bounds(limit) {
                    selection = false;
                }
            }
            LogicalPlan::Filter(filter) => {
                if matches!(filter.input.as_ref(), LogicalPlan::TableScan(_)) {
                    filters.extend(split_conjunction(&filter.predicate).into_iter().cloned());
                }
            }
            LogicalPlan::TableScan(scan) => match supertable_provider(&scan.source) {
                Some(provider) => {
                    scans.push(provider.share());
                    filters.extend(scan.filters.iter().cloned());
                }
                None => selection = false,
            },
            _ => selection = false,
        }
        Ok(if selection {
            TreeNodeRecursion::Continue
        } else {
            TreeNodeRecursion::Stop
        })
    })?;
    let [provider] = &scans[..] else {
        return Ok(None);
    };
    if !selection || filters.is_empty() || !provider.rules_out_every_superfile(&filters).await? {
        return Ok(None);
    }
    let analyzed =
        state
            .analyzer()
            .execute_and_check(plan.clone(), state.config_options(), |_, _| {})?;
    // The optimizer's expression simplification folds constants, and a
    // constant that does not evaluate (`CAST('bad' AS BIGINT)`) fails the
    // statement there; the analyzer folds nothing. Running that one rule as
    // the optimizer runs it keeps such a statement refused, with the same
    // error, whatever its filters rule out.
    let simplified = Optimizer::with_rules(vec![Arc::new(SimplifyExpressions::new())]).optimize(
        analyzed,
        state,
        |_, _| {},
    )?;
    // The rule keeps each node's schema as the analyzer typed it, so a
    // column folded to a non-null literal (`TRY_CAST('42' AS BIGINT)`) is
    // still nullable there. The physical planner types the columns from the
    // folded expressions; typing them again bottom-up returns the same.
    let retyped = simplified
        .transform_up(|node| node.recompute_schema().map(Transformed::yes))?
        .data;
    // Neither the analyzer nor the simplification checks that the physical
    // planner can build each expression (a cast between types with no
    // conversion, `CAST(n AS INTERVAL)`, passes both). A statement with one
    // it cannot build is left to normal planning, which refuses it with
    // its own error.
    if !builds_every_expression(&retyped, state)? {
        return Ok(None);
    }
    Ok(Some(Arc::clone(retyped.schema().inner())))
}

/// Whether the physical planner can build every expression of `plan`, each
/// against the columns its node reads, as planning the statement does.
pub(crate) fn builds_every_expression(plan: &LogicalPlan, state: &SessionState) -> DfResult<bool> {
    let mut builds = true;
    plan.apply(|node| {
        // A selection's nodes read at most one input; a scan's own filters
        // read the scan's columns.
        let columns = match node.inputs()[..] {
            [input] => input.schema(),
            _ => node.schema(),
        };
        builds = node
            .expressions()
            .into_iter()
            .all(|expr| state.create_physical_expr(expr, columns).is_ok());
        Ok(if builds {
            TreeNodeRecursion::Continue
        } else {
            TreeNodeRecursion::Stop
        })
    })?;
    Ok(builds)
}

/// Whether `limit`'s offset and fetch are non-negative literals, the only
/// bounds the optimizer and the physical planner accept as they are. A
/// negative bound, or an expression still to be folded, is left to them,
/// so the statement is refused or planned as it would be with no shortcut.
fn has_literal_bounds(limit: &Limit) -> bool {
    matches!(limit.get_skip_type(), Ok(SkipType::Literal(_)))
        && matches!(limit.get_fetch_type(), Ok(FetchType::Literal(_)))
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow_array::{Array, Int64Array, LargeStringArray, RecordBatch};
    use arrow_schema::{DataType, Field, Schema, SchemaRef};
    use datafusion::{
        config::ConfigOptions,
        datasource::memory::MemorySourceConfig,
        logical_expr::Operator,
        physical_optimizer::PhysicalOptimizerRule,
        physical_plan::{
            ExecutionPlan, ExecutionPlanProperties, Partitioning,
            aggregates::{AggregateExec, AggregateMode, PhysicalGroupBy},
            displayable,
            empty::EmptyExec,
            expressions::{BinaryExpr, col, lit},
            filter::FilterExec,
            projection::ProjectionExec,
            repartition::RepartitionExec,
        },
    };

    use super::EmptyInputPlan;
    use crate::{Connection, IndexSpec, connect};

    /// Partitions the round-robin repartition in the rule tests spreads over.
    const PARTITIONS: usize = 4;
    /// Rows the SQL tests' table holds, valued `0..ROWS`.
    const ROWS: i64 = 100;
    /// A value past every row's: a filter on it rules out every superfile.
    const PAST_EVERY_ROW: i64 = 1_000;
    /// A row the SQL tests' table holds.
    const SOME_ROW: i64 = 42;
    /// A `LIMIT` or `OFFSET` bound the planner refuses.
    const NEGATIVE_BOUND: i64 = -1;
    /// A constant whose evaluation fails when the optimizer folds it.
    const UNCASTABLE: &str = "CAST('bad' AS BIGINT)";
    /// A constant of the same shape the optimizer folds to a value.
    const CASTABLE: &str = "CAST('42' AS BIGINT)";
    /// A cast between types with no conversion, which the analyzer accepts
    /// and the physical planner refuses, and a value of the type it casts to.
    const UNSUPPORTED_CAST: (&str, &str) = ("CAST(n AS INTERVAL)", "INTERVAL '1 day'");
    /// A cast of the same column the physical planner builds, and a value of
    /// the type it casts to.
    const SUPPORTED_CAST: (&str, &str) = ("CAST(n AS VARCHAR)", "'1'");
    /// Columns the analyzer types as nullable and folding makes a non-null
    /// literal, so the planned statement returns them non-nullable.
    const FOLDS_NON_NULL: &str =
        "TRY_CAST('42' AS BIGINT) AS tried, CASE WHEN true THEN 1 ELSE NULL END AS picked";

    fn schema() -> SchemaRef {
        Arc::new(Schema::new(vec![Field::new("a", DataType::Int64, false)]))
    }

    fn optimized(plan: Arc<dyn ExecutionPlan>) -> Arc<dyn ExecutionPlan> {
        EmptyInputPlan
            .optimize(plan, &ConfigOptions::default())
            .expect("optimize")
    }

    /// `a > 0` over `input`, spread over [`PARTITIONS`] and projected.
    fn filtered_spread_projected(input: Arc<dyn ExecutionPlan>) -> Arc<dyn ExecutionPlan> {
        let schema = input.schema();
        let predicate = Arc::new(BinaryExpr::new(
            col("a", &schema).expect("column"),
            Operator::Gt,
            lit(0i64),
        ));
        let filter = Arc::new(FilterExec::try_new(predicate, input).expect("filter"));
        let spread = Arc::new(
            RepartitionExec::try_new(filter, Partitioning::RoundRobinBatch(PARTITIONS))
                .expect("repartition"),
        );
        let a = col("a", &schema).expect("column");
        Arc::new(ProjectionExec::try_new(vec![(a, "a".to_string())], spread).expect("projection"))
    }

    #[test]
    fn a_chain_over_an_empty_scan_is_planned_as_no_rows() {
        let plan = filtered_spread_projected(Arc::new(EmptyExec::new(schema())));
        let partitions = plan.output_partitioning().partition_count();
        let folded = optimized(Arc::clone(&plan));
        assert!(
            folded.downcast_ref::<EmptyExec>().is_some(),
            "folded to no rows: {}",
            displayable(folded.as_ref()).indent(true)
        );
        assert_eq!(folded.schema(), plan.schema(), "the same columns");
        assert_eq!(
            folded.output_partitioning().partition_count(),
            partitions,
            "the same partitions"
        );
    }

    #[test]
    fn a_chain_over_rows_is_left_alone() {
        let rows = RecordBatch::try_new(schema(), vec![Arc::new(Int64Array::from(vec![1i64]))])
            .expect("batch");
        let scan = MemorySourceConfig::try_new_exec(&[vec![rows]], schema(), None).expect("scan");
        let plan = filtered_spread_projected(scan);
        let kept = optimized(Arc::clone(&plan));
        assert!(Arc::ptr_eq(&kept, &plan), "unchanged");
    }

    #[test]
    fn an_aggregate_over_an_empty_scan_still_returns_its_row() {
        let input: Arc<dyn ExecutionPlan> = Arc::new(EmptyExec::new(schema()));
        let aggregate: Arc<dyn ExecutionPlan> = Arc::new(
            AggregateExec::try_new(
                AggregateMode::Single,
                PhysicalGroupBy::new_single(vec![]),
                vec![],
                vec![],
                Arc::clone(&input),
                input.schema(),
            )
            .expect("aggregate"),
        );
        let kept = optimized(Arc::clone(&aggregate));
        assert!(
            kept.downcast_ref::<AggregateExec>().is_some(),
            "an aggregate makes a row from no input, so it is kept"
        );
    }

    /// A table of one `Int64` column `n` holding `0..ROWS`.
    /// A table `numbers` of an `Int64` column `n` holding `0..ROWS` and a
    /// string column `name` holding each number spelled out.
    fn numbers() -> Connection {
        let conn = connect("memory://").expect("connect");
        let schema = Arc::new(Schema::new(vec![
            Field::new("n", DataType::Int64, false),
            Field::new("name", DataType::LargeUtf8, true),
        ]));
        let table = conn
            .create_table("numbers", Arc::clone(&schema), IndexSpec::new())
            .expect("create");
        let values = Int64Array::from((0..ROWS).collect::<Vec<_>>());
        let names = LargeStringArray::from((0..ROWS).map(|n| format!("n{n}")).collect::<Vec<_>>());
        table
            .append(
                &RecordBatch::try_new(schema, vec![Arc::new(values), Arc::new(names)])
                    .expect("batch"),
                None,
            )
            .expect("append");
        conn
    }

    fn rows(batches: &[RecordBatch]) -> usize {
        batches.iter().map(RecordBatch::num_rows).sum()
    }

    #[test]
    fn a_query_no_superfile_can_match_plans_and_returns_no_rows() {
        let conn = numbers();
        let none = format!("SELECT n FROM numbers WHERE n > {PAST_EVERY_ROW} LIMIT 10");
        let answered = conn.query_sql(&none).expect("query");
        assert_eq!(rows(&answered), 0);
        assert_eq!(
            answered[0].schema().field(0).name(),
            "n",
            "the query's columns"
        );

        let explained = conn.query_sql(&format!("EXPLAIN {none}")).expect("explain");
        let text = format!("{:?}", explained);
        assert!(
            text.contains("EmptyExec") && !text.contains("FilterExec"),
            "planned as no rows: {text}"
        );

        let sorted =
            format!("SELECT n FROM numbers WHERE n > {PAST_EVERY_ROW} ORDER BY n DESC LIMIT 10");
        assert_eq!(rows(&conn.query_sql(&sorted).expect("sorted")), 0);
    }

    #[test]
    fn counts_and_matches_are_unchanged() {
        let conn = numbers();
        let counted = conn
            .query_sql(&format!(
                "SELECT COUNT(*) AS c FROM numbers WHERE n > {PAST_EVERY_ROW}"
            ))
            .expect("count");
        assert_eq!(rows(&counted), 1, "a count of no rows is one row");
        let c = counted[0]
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .expect("int64");
        assert_eq!(c.value(0), 0);

        let one = conn
            .query_sql(&format!("SELECT n FROM numbers WHERE n = {SOME_ROW}"))
            .expect("match");
        assert_eq!(rows(&one), 1, "a row a superfile holds is still found");
    }

    /// A selection whose filters rule out every superfile is answered as no
    /// rows of the columns the planned statement returns: the same names,
    /// types and nullability as a selection that plans, reads and finds
    /// nothing, including columns whose nullability only folding settles.
    #[test]
    fn a_ruled_out_selection_returns_the_statement_columns() {
        let conn = numbers();
        let columns = format!("n, name, n * 2 AS twice, {FOLDS_NON_NULL}");
        let ruled_out = conn
            .query_sql(&format!(
                "SELECT {columns} FROM numbers WHERE n > {PAST_EVERY_ROW} ORDER BY n LIMIT 10"
            ))
            .expect("ruled out");
        // An expression the statistics do not read: every superfile is kept,
        // the statement is planned and its scan finds nothing.
        let planned = conn
            .query_sql(&format!(
                "SELECT {columns} FROM numbers WHERE n + 0 > {PAST_EVERY_ROW} ORDER BY n LIMIT 10"
            ))
            .expect("planned");
        assert_eq!(rows(&ruled_out), 0);
        assert_eq!(rows(&planned), 0);
        let fields = |batches: &[RecordBatch]| {
            batches[0]
                .schema()
                .fields()
                .iter()
                .map(|f| (f.name().clone(), f.data_type().clone(), f.is_nullable()))
                .collect::<Vec<_>>()
        };
        assert_eq!(fields(&ruled_out), fields(&planned));
    }

    /// A negative `LIMIT` or `OFFSET` is refused whether or not the filters
    /// rule out every superfile: the shortcut does not skip the planner's
    /// check of the bounds.
    #[test]
    fn a_ruled_out_selection_with_a_negative_bound_is_refused() {
        let conn = numbers();
        for bound in [
            format!("LIMIT {NEGATIVE_BOUND}"),
            format!("OFFSET {NEGATIVE_BOUND}"),
        ] {
            for filter in [
                format!("n > {PAST_EVERY_ROW}"),
                format!("n + 0 > {PAST_EVERY_ROW}"),
            ] {
                let statement = format!("SELECT n FROM numbers WHERE {filter} {bound}");
                assert!(conn.query_sql(&statement).is_err(), "refused: {statement}");
            }
        }
    }

    /// A constant the optimizer cannot fold, in the columns or in a filter
    /// beside one that rules out every superfile, is refused with the same
    /// error as when the statement is planned; one it can fold still
    /// answers as no rows.
    #[test]
    fn a_ruled_out_selection_with_a_constant_that_does_not_evaluate_is_refused() {
        let conn = numbers();
        let ruled_out = format!("n > {PAST_EVERY_ROW}");
        let kept = format!("n + 0 > {PAST_EVERY_ROW}");
        for cast in [UNCASTABLE, CASTABLE] {
            for (columns, conjunct) in [
                (cast.to_string(), "TRUE".to_string()),
                ("n".to_string(), format!("{cast} > 0")),
            ] {
                let statement = |filter: &str| {
                    format!("SELECT {columns} FROM numbers WHERE {filter} AND {conjunct}")
                };
                let shortcut = conn.query_sql(&statement(&ruled_out));
                let planned = conn.query_sql(&statement(&kept));
                if cast == UNCASTABLE {
                    let shortcut = shortcut.expect_err("refused when ruled out").to_string();
                    let planned = planned.expect_err("refused when planned").to_string();
                    assert_eq!(shortcut, planned, "{}", statement(&ruled_out));
                } else {
                    assert_eq!(rows(&shortcut.expect("ruled out")), 0);
                    assert_eq!(rows(&planned.expect("planned")), 0);
                }
            }
        }
    }

    /// An expression the physical planner cannot build, in the columns or
    /// in a filter beside one that rules out every superfile, is refused
    /// with the same error as when the statement is planned; one it can
    /// build still answers as no rows of the planned statement's columns.
    #[test]
    fn a_ruled_out_selection_with_a_cast_the_planner_cannot_build_is_refused() {
        let conn = numbers();
        let ruled_out = format!("n > {PAST_EVERY_ROW}");
        let kept = format!("n + 0 > {PAST_EVERY_ROW}");
        for (cast, value) in [UNSUPPORTED_CAST, SUPPORTED_CAST] {
            // A comparison, not `IS NOT NULL`: on a column that holds no null,
            // simplification folds that to `true` and drops the cast.
            for (columns, conjunct) in [
                (cast.to_string(), "TRUE".to_string()),
                ("n".to_string(), format!("{cast} <> {value}")),
            ] {
                let statement = |filter: &str| {
                    format!("SELECT {columns} FROM numbers WHERE {filter} AND {conjunct}")
                };
                let shortcut = conn.query_sql(&statement(&ruled_out));
                let planned = conn.query_sql(&statement(&kept));
                if cast == UNSUPPORTED_CAST.0 {
                    let shortcut = shortcut.expect_err("refused when ruled out").to_string();
                    let planned = planned.expect_err("refused when planned").to_string();
                    assert_eq!(shortcut, planned, "{}", statement(&ruled_out));
                } else {
                    let shortcut = shortcut.expect("ruled out");
                    let planned = planned.expect("planned");
                    assert_eq!(rows(&shortcut), 0);
                    assert_eq!(rows(&planned), 0);
                    assert_eq!(shortcut[0].schema(), planned[0].schema());
                }
            }
        }
    }

    /// Only the filters right over the scan are read: one over a projection
    /// that gives another value a table column's name is not mistaken for a
    /// filter on that column.
    #[test]
    fn a_filter_over_a_renamed_column_is_not_read_as_the_table_column() {
        let conn = numbers();
        let shifted = conn
            .query_sql(&format!(
                "SELECT n FROM (SELECT n + {PAST_EVERY_ROW} AS n FROM numbers) WHERE n > {PAST_EVERY_ROW}"
            ))
            .expect("shifted");
        assert_eq!(rows(&shifted) as i64, ROWS - 1, "every row but 0");
    }
}
