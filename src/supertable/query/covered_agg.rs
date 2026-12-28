// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! Covered/residual evaluation for filter-aligned aggregates over the
//! manifest-statistics "aggregation tree".
//!
//! Exact low-cardinality frequencies answer `COUNT(*)` over a
//! single-column equality/range and `GROUP BY column, COUNT(*)` directly,
//! unfiltered or filtered to the column's non-null values.
//! `COUNT(*)` over a range on a range-indexed column is counted from each
//! superfile's range index, by a scan that emits the count as rows with no
//! columns (`SupertableProvider::counting`); so is each bucket of a
//! bucketed range aggregation written as `COUNT(*) FILTER (WHERE range)`
//! outputs, every bucket's count in one row of one scan (`RangeCounts`).
//! A lone `column IS NOT NULL` changes no `COUNT`, `SUM`, `MIN`, `MAX` or
//! `AVG` of that column (each skips nulls), and under it `COUNT(*)` counts
//! what `COUNT(column)` does: such an aggregate is answered as the
//! unfiltered one, the range index counting a lone `COUNT(*)`'s superfiles
//! the statistics leave. A `column IS NOT NULL` beside a comparison of the
//! same column narrows nothing and is dropped.
//! Other ungrouped aggregates whose `WHERE` clause is a single-column range
//! use the manifest's segment bounds. Segments fall into three classes:
//!
//!   * **disjoint** — bounds outside the range: contribute nothing;
//!   * **covered** — bounds fully inside the range AND carrying the
//!     stats the aggregate needs, as its live rows have them: their
//!     contribution is computed from manifest statistics, no scan. A
//!     segment with deletes has its statistics corrected for its deleted
//!     rows (see [`super::deleted_stats`]);
//!   * **boundary** — everything else: scanned for real (the
//!     *residual*), with the original predicate re-applied.
//!
//! The rewrite turns `Aggregate(Filter(TableScan))` into
//!
//! ```text
//! Projection(combine(literal partials, residual partials))
//!   └─ Aggregate(partial fns)
//!        └─ Filter(original predicate)
//!             └─ TableScan(provider restricted to boundary segments)
//! ```
//!
//! so cost scales with the *boundary* segments instead of the rows in
//! range. Time-range partitioned tables align range filters with
//! segment bounds by construction, collapsing wide range aggregates
//! to a couple of boundary scans.
//!
//! Soundness rules (each bail leaves the plan untouched — the normal
//! scan path is always correct):
//!
//!   * the filter must be EXACTLY a conjunction of range comparisons
//!     over one column, perhaps beside `IS NOT NULL` on it, or that column's
//!     `IS NOT NULL` alone (an unrecognized conjunct disables the
//!     rewrite — partial predicate coverage would answer the wrong query);
//!   * a segment with deletes whose statistics are not corrected for
//!     them exactly, or whose deletes are unknown, demotes to boundary —
//!     one superfile's deletes send that superfile to the scan, not the
//!     whole table;
//!   * a segment whose range column holds any (or an unknown number of)
//!     nulls is boundary: a NULL never matches the range, but the
//!     segment's statistics count its row;
//!   * a covered segment missing a required stat demotes to boundary;
//!   * only `COUNT(*)`, `COUNT`, `SUM`, `MIN`, `MAX`, `AVG` over bare
//!     columns, no DISTINCT / FILTER / ORDER BY; the sole grouped shape is
//!     one low-cardinality column plus `COUNT(*)`, over the whole table or
//!     filtered by `column IS NOT NULL` alone;
//!   * a provider already restricted to a segment subset is the
//!     rewrite's own residual — never rewritten again (idempotency);
//!   * a scan carrying a filter the provider answers exactly (which
//!     leaves no `Filter` node to read) is never rewritten.
//!
//! The grouped count answers its covered segments from their value counts
//! and groups the boundary ones by a scan, adding the two sets of groups up
//! by value. A residual scan says in `EXPLAIN` how many segments statistics
//! answered and why it reads the others; a `debug` event says the same, and
//! why an aggregate is left to the scan entirely.

use std::{
    cmp::Ordering,
    collections::{BTreeMap, BTreeSet, HashMap, HashSet},
    fmt, mem, ptr,
    sync::{Arc, Mutex},
    time::Instant,
};

use arrow_array::{ArrayRef, Int64Array, RecordBatch, new_empty_array};
use arrow_schema::{DataType, Field, Schema, SchemaRef};
use datafusion::{
    catalog::TableProvider,
    common::{
        Column, DFSchema, ScalarValue,
        tree_node::{Transformed, TreeNode, TreeNodeRecursion},
    },
    datasource::{DefaultTableSource, MemTable, provider_as_source},
    error::{DataFusionError, Result as DfResult},
    execution::{SessionState, SessionStateBuilder},
    functions::core::expr_fn::{coalesce, greatest, least},
    functions_aggregate::expr_fn::{count, max, min, sum},
    logical_expr::{
        Aggregate, Distinct, EmptyRelation, Expr, Filter, LogicalPlan, LogicalPlanBuilder,
        Operator, TableScan, TableScanBuilder, TableSource, lit,
        utils::{conjunction, split_binary, split_conjunction},
    },
    optimizer::{OptimizerConfig, OptimizerRule, optimizer::ApplyOrder},
    prelude::{cast, col, ident},
};
use futures::future::{join_all, try_join_all};
use roaring::RoaringBitmap;
use tracing::debug;
use uuid::Uuid;

use crate::{
    superfile::fts::{analysis::Analyzer, list_terms::is_string_list},
    supertable::{
        error::QueryError,
        manifest::{
            ManifestSnapshot, SectionWalkHold, SuperfileEntry, add_sum_arrays,
            list::ScalarValueCounts, signed_sum_value, warm_section_groups,
            warm_section_groups_blocking,
        },
        query::{
            deleted_stats::{
                CountsChange, DeletedRowStatsRequest, LiveBound, LiveColumn, RequestedColumn,
                Unknown, better_bound, read_requested, strictly_better,
            },
            fts::TermCounts,
            group_counts::GROUP_COUNTS_COUNT,
            provider::{CountedRange, SupertableProvider, flag_shape},
            range_counts::RangeBucket,
            skip::{ColumnTypeGuard, compare_as_sql, file_lacks_column},
            sql::term_counts_batch,
            time_buckets::{Spanned, TIME_BUCKET, TIME_BUCKET_COUNT, TimeBuckets, Truncation},
            typed_path_agg::read_typed_stats,
            value_count_carry::{counts_of, counts_without, take_off},
        },
        schema::{DECIMAL128_PRECISION, DECIMAL128_SCALE, FieldId},
    },
};

/// The fewest rows per term (rows over each superfile's distinct terms
/// added up; see [`term_counts_pay`]) at which a `keyword` column's grouping
/// is read from its term counts rather than scanned. Measured on a warm
/// local table of 16 superfiles of 250,000 rows each, grouping one keyword
/// column: at about 10 rows per term the term counts cost what the scan
/// does (17 ms each), at about 20 they take a quarter of it (3.7 ms against
/// 15 ms), and at 50 an eighth. Below the threshold the grouping is scanned
/// as planned.
pub(crate) const TERM_COUNTS_MIN_ROWS_PER_TERM: u64 = 16;

/// The memory table a grouping answered from term counts reads.
pub(crate) const TERM_COUNTS_TABLE: &str = "__term_counts";

/// The comparisons that are never true when their column is null (a null
/// compared is null), so a `column IS NOT NULL` beside one narrows nothing.
const NULL_REJECTING_COMPARISONS: [Operator; 6] = [
    Operator::Eq,
    Operator::NotEq,
    Operator::Lt,
    Operator::LtEq,
    Operator::Gt,
    Operator::GtEq,
];

/// What a dry run's rewrite collects, each by the provider to read it
/// through: the deleted rows each rewritten aggregate wants, and the
/// `keyword` columns whose term counts would answer a grouping the
/// statistics do not.
#[derive(Default)]
struct Wanted {
    deleted: Vec<(SupertableProvider, Vec<DeletedRowStatsRequest>)>,
    terms: Vec<(SupertableProvider, String)>,
}

type StatsCollector = Mutex<Wanted>;

/// The covered/residual aggregate rewrite. Registered on the
/// `query_sql` session after DataFusion's built-in rules.
#[derive(Default)]
pub(crate) struct CoveredAggregateRewrite {
    /// Set on the rule of a dry run (see [`prepare_aggregate_inputs`]): the
    /// deleted rows each rewritten aggregate wants, by the provider to read
    /// them through. A collecting rule logs nothing; the statement's own
    /// optimization reports what it does.
    collector: Option<Arc<StatsCollector>>,
}

impl fmt::Debug for CoveredAggregateRewrite {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CoveredAggregateRewrite")
            .field("collecting", &self.collector.is_some())
            .finish()
    }
}

impl OptimizerRule for CoveredAggregateRewrite {
    fn name(&self) -> &str {
        "covered_aggregate_rewrite"
    }

    fn apply_order(&self) -> Option<ApplyOrder> {
        Some(ApplyOrder::TopDown)
    }

    fn rewrite(
        &self,
        plan: LogicalPlan,
        _config: &dyn OptimizerConfig,
    ) -> DfResult<Transformed<LogicalPlan>> {
        // `try_rewrite` declines with `None`. An error is a failure building
        // our replacement from the manifest's own statistics: ours, never the
        // query's, so it crosses DataFusion as an engine fault.
        match try_rewrite(&plan, self.collector.as_deref()).map_err(QueryError::internal)? {
            Some(rewritten) => Ok(Transformed::yes(rewritten)),
            None => Ok(Transformed::no(plan)),
        }
    }
}

/// One supported aggregate output.
#[derive(Clone, Debug, PartialEq)]
enum AggKind {
    CountStar,
    /// `COUNT(column)`: the column's non-null rows.
    Count(String),
    /// `SUM(column)`, with the lossless cast the planner put over the column
    /// (`SUM(int16)` plans as `sum(CAST(int16 AS Int64))`), which the
    /// residual scan applies again.
    Sum(String, Option<DataType>),
    Min(String),
    Max(String),
    Avg(String),
}

impl AggKind {
    /// The column the aggregate reads; `None` for `COUNT(*)`.
    fn column(&self) -> Option<&str> {
        match self {
            Self::CountStar => None,
            Self::Count(column)
            | Self::Sum(column, _)
            | Self::Min(column)
            | Self::Max(column)
            | Self::Avg(column) => Some(column),
        }
    }
}

/// One side of the range, with inclusivity.
#[derive(Clone)]
struct Bound {
    value: ScalarValue,
    inclusive: bool,
}

/// The extracted single-column filter: a range, the values it rejects, and
/// the values it lists. A row passes when its value is in the range, is none
/// of the rejected ones, and, when values are listed, is one of them; a null
/// passes none of these.
struct RangeFilter {
    column: String,
    lo: Option<Bound>,
    hi: Option<Bound>,
    /// `column <> value`, and `column NOT IN (..)`.
    excluded: Vec<ScalarValue>,
    /// `column IN (..)`, and an `OR` of equalities of the column, as the
    /// planner lowers a short list; `None` lists no values.
    listed: Option<Vec<ScalarValue>>,
}

impl RangeFilter {
    /// Whether each of the filter's values casts to the column's type in
    /// `schema`, as each value count is compared with it: a filter one of
    /// whose values doesn't is left to the scan before any file's statistics
    /// are read, where it would be declined on the first value count.
    fn compares_with(&self, schema: &Schema) -> bool {
        let Ok(field) = schema.field_with_name(&self.column) else {
            return false;
        };
        let data_type = field.data_type();
        self.lo
            .iter()
            .chain(&self.hi)
            .map(|bound| &bound.value)
            .chain(&self.excluded)
            .chain(self.listed.iter().flatten())
            .all(|value| value.cast_to(data_type).is_ok())
    }
}

/// Segment classification against the range.
enum Class {
    Disjoint,
    Covered,
    Boundary,
}

/// Prepare `plan`'s aggregates to be answered from statistics, before it is
/// optimized:
///
///   * load every manifest part of each table an unfiltered, ungrouped
///     aggregate reads, or one under a filter that changes none of its
///     outputs ([`whole_table_input`]), subqueries included, so the rewrite
///     finds the whole table in memory
///     (that aggregate's scan would load every part anyway);
///   * for a table with deletes under an aggregate of a shape the rewrite
///     answers, read its superfiles' deleted rows, so the rewrite's lookups
///     of them are cache reads;
///   * optimize the statement as it will be planned, and read the statistics
///     of the deleted rows the rewrite would use to answer superfiles with
///     deletes from their statistics, where those rows are at most half of
///     the superfile's (see [`read_requested`]). They
///     are kept for the table, so a later statement reads only rows deleted
///     since.
///
/// The rewrite stays exact without any of this: what is not read here, it
/// scans. `EXPLAIN` runs this too, as it plans the statement.
pub(crate) async fn prepare_aggregate_inputs(
    plan: &LogicalPlan,
    state: &SessionState,
) -> Result<(), QueryError> {
    read_value_frequencies(plan).await?;
    read_typed_stats(plan).await;
    let mut sources: Vec<Arc<dyn TableSource>> = Vec::new();
    let mut aggregated: Vec<Arc<dyn TableSource>> = Vec::new();
    // The columns the plan groups by alone, and the tables it reads: term
    // counts can answer only a grouping of a `keyword` column of one of
    // those, so only such a plan pays for the dry run below.
    let mut grouped: Vec<String> = Vec::new();
    let mut scanned: Vec<Arc<dyn TableSource>> = Vec::new();
    plan.apply_with_subqueries(|node| {
        if let Some(column) = single_grouped_column(node) {
            grouped.push(column.to_string());
        }
        if let LogicalPlan::TableScan(scan) = node
            && supertable_provider(&scan.source).is_some()
        {
            scanned.push(Arc::clone(&scan.source));
        }
        let inlined = match node {
            LogicalPlan::Aggregate(agg) => inline_input_projection(agg)?,
            _ => None,
        };
        if let LogicalPlan::Aggregate(agg) = node
            && let agg = inlined.as_ref().unwrap_or(agg)
            && let Some(scan) = aggregated_scan(agg)
        {
            if agg.group_expr.is_empty() && reads_whole_table(agg) {
                sources.push(Arc::clone(&scan.source));
            }
            if answerable_shape(agg) {
                aggregated.push(Arc::clone(&scan.source));
            }
        }
        Ok(TreeNodeRecursion::Continue)
    })
    .map_err(QueryError::DataFusion)?;
    // The dry run costs about what a small grouping does, so it runs for
    // term counts only when a grouped `keyword` column would read them. Only
    // the grouped columns are looked up: a wide table holds hundreds of
    // `keyword` columns, and a plan groups by one at most.
    let mut over_keywords = false;
    'tables: for provider in scanned.iter().filter_map(supertable_provider) {
        for column in &grouped {
            if is_keyword_column(provider.manifest(), column)
                && term_counts_wanted(provider, column).await
            {
                over_keywords = true;
                break 'tables;
            }
        }
    }
    try_join_all(
        sources
            .iter()
            .filter_map(|source| Some(supertable_provider(source)?.load_every_part())),
    )
    .await?;

    // A table without deletes has nothing to read: its statistics answer as
    // they are. Each table's deleted rows are read once, before the rewrite
    // looks them up.
    let mut with_deletes: Vec<&SupertableProvider> = Vec::new();
    for source in &aggregated {
        if let Some(provider) = supertable_provider(source)
            && provider.may_have_deletes()
            && !with_deletes
                .iter()
                .any(|seen| ptr::eq(seen.deleted_stats(), provider.deleted_stats()))
        {
            with_deletes.push(provider);
        }
    }
    // A grouping of a `keyword` column may be answered from its term
    // counts, which only a dry run of the rewrite asks for.
    if with_deletes.is_empty() && !over_keywords {
        return Ok(());
    }
    join_all(
        with_deletes
            .iter()
            .map(|provider| provider.prefetch_listed_tombstones()),
    )
    .await;

    // The rewrite runs on the plan the optimizer's other rules leave it:
    // literals coerced, ranges simplified, aliases flattened. Optimizing the
    // statement here, as it will be planned, has the rewrite name the
    // deleted rows it would read in exactly that shape. A plan it fails to
    // optimize is the planner's to report when it runs.
    let collector = Arc::default();
    if let Err(error) = dry_run(state, &collector).optimize(plan) {
        debug!(%error, "aggregate inputs left unread: the statement does not optimize");
        return Ok(());
    }
    let wanted = mem::take(&mut *collector.lock().expect("requests rows poisoned"));
    for (provider, requests) in wanted.deleted {
        read_requested(&provider, state, provider.deleted_stats(), requests).await;
    }
    // The optimizer runs its rules over several passes, and the dry run asks
    // again on each: each column of each table is read once.
    let mut terms: Vec<(SupertableProvider, String)> = Vec::new();
    for (provider, column) in wanted.terms {
        if !terms
            .iter()
            .any(|(seen, name)| *name == column && seen.shares_term_counts(&provider))
        {
            terms.push((provider, column));
        }
    }
    for (provider, column) in terms {
        keep_term_counts(&provider, state, &column).await;
    }
    Ok(())
}

/// For each table `plan` reads, how many rows hold the `keyword` values its
/// filters compare to, read from the term index before the plan is
/// optimized: the pushdown decides by them whether an equality is read from
/// the postings (see [`SupertableProvider::read_value_frequencies`]). The
/// values the statistics list for each `keyword` column the plan groups by,
/// which a grouped count looks up, go in the same lookups.
async fn read_value_frequencies(plan: &LogicalPlan) -> Result<(), QueryError> {
    let mut providers: Vec<SupertableProvider> = Vec::new();
    let mut filters: Vec<Expr> = Vec::new();
    let mut grouped: HashSet<String> = HashSet::new();
    plan.apply_with_subqueries(|node| {
        match node {
            LogicalPlan::Aggregate(aggregate) => {
                for expr in &aggregate.group_expr {
                    if let Expr::Column(column) = expr {
                        grouped.insert(column.name.clone());
                    }
                }
            }
            LogicalPlan::Filter(filter) => {
                filters.extend(split_conjunction(&filter.predicate).into_iter().cloned());
            }
            LogicalPlan::TableScan(scan) => {
                filters.extend(scan.filters.iter().cloned());
                if let Some(provider) = supertable_provider(&scan.source)
                    && provider.manifest().table_schema().has_keyword_column()
                {
                    providers.push(provider.share());
                }
            }
            _ => {}
        }
        Ok(TreeNodeRecursion::Continue)
    })
    .map_err(QueryError::DataFusion)?;
    if filters.is_empty() {
        return Ok(());
    }
    join_all(providers.iter().map(|provider| {
        let also = grouped_values(provider, &grouped);
        let filters = &filters;
        async move { provider.read_value_frequencies(filters, &also).await }
    }))
    .await;
    Ok(())
}

/// Each of `grouped` that is a `keyword` column of `provider`, with the values its statistics
/// list, when they are few enough for a grouped count to look them up
/// ([`GROUP_POSTINGS_MAX_VALUES`]).
fn grouped_values(
    provider: &SupertableProvider,
    grouped: &HashSet<String>,
) -> Vec<(String, Vec<String>)> {
    let mut keyword: Vec<&String> = grouped
        .iter()
        .filter(|column| is_keyword_column(provider.manifest(), column))
        .collect();
    keyword.sort_unstable();
    keyword
        .into_iter()
        .filter_map(|column| {
            let counts = provider.exact_value_counts(column)?;
            let values = counts
                .entries()
                .iter()
                .filter_map(|(value, _)| match value {
                    ScalarValue::Utf8(Some(s))
                    | ScalarValue::LargeUtf8(Some(s))
                    | ScalarValue::Utf8View(Some(s)) => Some(s.clone()),
                    _ => None,
                })
                .collect::<Vec<String>>();
            (values.len() <= GROUP_POSTINGS_MAX_VALUES).then_some((column.clone(), values))
        })
        .collect()
}

/// A `keyword` column's live value counts read from its term index before
/// the statement is optimized, for the rewrite to answer a grouping of the
/// column from (see [`prepare_aggregate_inputs`]). The counts stay charged
/// to the connection memory budget until the rewrite takes them. Counts the
/// rewrite never takes (planning failed between the read and the rewrite)
/// stay charged until a later statement grouping the same column replaces
/// them or the session context is dropped: at most one entry per column.
pub(crate) struct LiveTermCounts {
    pub(crate) counts: TermCounts,
    /// The live rows that hold no value.
    pub(crate) nulls: u64,
    /// How many rows of each superfile were deleted when they were counted:
    /// the rewrite answers from the counts only while those are still the
    /// rows its provider sees deleted.
    pub(crate) deleted_rows: Vec<(Uuid, u64)>,
}

/// Read `column`'s term counts through `provider` and keep them on it for
/// the rewrite, unless the statistics answer the column without them. What
/// the provider kept from an earlier statement is dropped first.
///
/// The provider lives in the cached session context and keeps one entry per
/// column, not per statement, so two statements running at once on the same
/// reader can drop or take each other's counts: one of them then scans, and
/// both hold budget for a moment. The answer stays exact either way, since
/// both read the same snapshot and the rewrite checks the deleted rows
/// again before it uses any counts (see [`grouping_from_terms`]).
///
/// A failed read keeps nothing: the grouping then runs as planned, which
/// reports a fault the scan shares.
async fn keep_term_counts(provider: &SupertableProvider, state: &SessionState, column: &str) {
    drop(provider.take_term_counts(column));
    if !term_counts_wanted(provider, column).await {
        return;
    }
    let Some(reader) = provider.reader() else {
        return;
    };
    match reader.live_term_counts(provider, state, column).await {
        Ok(Some(counts)) => provider.keep_term_counts(column, counts),
        Ok(None) => debug!(column, "term counts declined: the grouping is scanned"),
        Err(error) => debug!(%error, column, "term counts unread: the grouping is scanned"),
    }
}

/// Whether a grouping of `column` would be answered from its term counts:
/// the statistics do not answer it, and the counts cost less than a scan
/// (see [`term_counts_worth_reading`]).
async fn term_counts_wanted(provider: &SupertableProvider, column: &str) -> bool {
    value_counts_from_statistics(provider, column).is_none()
        && term_counts_worth_reading(provider.manifest(), column)
}

/// Whether `column` is a string column indexed by the `keyword` analyzer,
/// which holds each whole value as one term. Read from the column's
/// analyzer and type, found by name. A `keyword` list column is not one: it
/// holds each element as a term, so a term's rows are the rows holding that
/// element, not the rows holding that value.
pub(crate) fn is_keyword_column(manifest: &ManifestSnapshot, column: &str) -> bool {
    let schema = manifest.table_schema();
    schema.fts_analyzer_for(column) == Some(Analyzer::Keyword)
        && schema
            .field_named(column)
            .is_some_and(|field| !is_string_list(&field.data_type))
}

/// The one column `node` groups by, as the statement is written, before
/// the optimizer has turned a distinct listing or a distinct count into a
/// grouping: `GROUP BY column` (under an alias or not), `SELECT DISTINCT
/// column`, or `COUNT(DISTINCT column)` with no `GROUP BY`. These are the
/// shapes term counts can answer (see
/// [`rewrite_grouped_count_from_value_counts`]); `None` for any other node.
/// A column renamed by a subquery is missed, and its grouping is then
/// scanned, as it would be without term counts.
fn single_grouped_column(node: &LogicalPlan) -> Option<&str> {
    match node {
        LogicalPlan::Aggregate(aggregate) => {
            if let Some(column) = grouping_column(aggregate) {
                return Some(column.name.as_str());
            }
            let ([], [expr]) = (
                aggregate.group_expr.as_slice(),
                aggregate.aggr_expr.as_slice(),
            ) else {
                return None;
            };
            let Expr::AggregateFunction(func) = unaliased(expr) else {
                return None;
            };
            match func.params.args.as_slice() {
                [Expr::Column(column)] if func.params.distinct && func.func.name() == "count" => {
                    Some(column.name.as_str())
                }
                _ => None,
            }
        }
        LogicalPlan::Distinct(Distinct::All(input)) => match input.schema().fields().as_ref() {
            [field] => Some(field.name().as_str()),
            _ => None,
        },
        _ => None,
    }
}

/// Our provider behind `source`, when it is one.
pub(crate) fn supertable_provider(source: &Arc<dyn TableSource>) -> Option<&SupertableProvider> {
    source
        .downcast_ref::<DefaultTableSource>()?
        .table_provider
        .downcast_ref::<SupertableProvider>()
}

/// Whether `agg` has a shape the rewrite answers: at most one grouping
/// column, and only `COUNT`, `SUM`, `MIN`, `MAX` and `AVG`, none of them
/// distinct or ordered. Any other aggregate never reads deleted rows' or
/// tombstones' state.
fn answerable_shape(agg: &Aggregate) -> bool {
    agg.group_expr.len() <= 1
        && agg.aggr_expr.iter().all(|expr| match unaliased(expr) {
            Expr::AggregateFunction(func) => {
                matches!(func.func.name(), "count" | "sum" | "min" | "max" | "avg")
                    && !func.params.distinct
                    && func.params.order_by.is_empty()
            }
            _ => false,
        })
}

/// Whether `agg` reads every row of its table: under no filter, or one that
/// changes none of its outputs ([`whole_table_input`]).
fn reads_whole_table(agg: &Aggregate) -> bool {
    peel_unfiltered_scan(agg.input.as_ref()).is_some()
        || parse_aggregates(&agg.aggr_expr, agg.input.schema())
            .is_some_and(|kinds| whole_table_input(agg, &kinds).is_some())
}

/// `agg`'s scan, and `kinds` as they read every row of it: under no filter,
/// or under a lone `column IS NOT NULL` when each output is `COUNT(*)`
/// (then `COUNT(column)`, the rows that filter keeps) or a `COUNT`, `SUM`,
/// `MIN`, `MAX` or `AVG` of `column`, which skips its nulls anyway. With
/// that filter, when there is one. `None` for any other input.
fn whole_table_input<'a>(
    agg: &'a Aggregate,
    kinds: &[AggKind],
) -> Option<(&'a TableScan, Vec<AggKind>, Option<Expr>)> {
    if let Some(scan) = peel_unfiltered_scan(agg.input.as_ref()) {
        return Some((scan, kinds.to_vec(), None));
    }
    let (predicate, scan) = peel_input(agg.input.as_ref())?;
    let column = lone_not_null_column(&predicate)?;
    let kinds = kinds
        .iter()
        .map(|kind| match kind {
            AggKind::CountStar => Some(AggKind::Count(column.to_string())),
            kind => (kind.column() == Some(column)).then(|| kind.clone()),
        })
        .collect::<Option<_>>()?;
    Some((scan, kinds, Some(predicate)))
}

/// `state` with the rewrite collecting into `collector` what it wants.
fn dry_run(state: &SessionState, collector: &Arc<StatsCollector>) -> SessionState {
    let collecting: Arc<dyn OptimizerRule + Send + Sync> = Arc::new(CoveredAggregateRewrite {
        collector: Some(Arc::clone(collector)),
    });
    let rules = state
        .optimizers()
        .iter()
        .map(|rule| match rule.name() == collecting.name() {
            true => Arc::clone(&collecting),
            false => Arc::clone(rule),
        })
        .collect();
    SessionStateBuilder::new_from_existing(state.clone())
        .with_optimizer_rules(rules)
        .build()
}

/// The deleted rows whose statistics a statement wants, and whether the
/// rewrite looking for them only looks (see
/// [`CoveredAggregateRewrite::collector`]).
struct StatsRequests {
    list: Vec<DeletedRowStatsRequest>,
    /// The `keyword` columns whose term counts would answer a grouping the
    /// statistics leave to the scan; asked for only while looking.
    terms: Vec<String>,
    quiet: bool,
}

impl StatsRequests {
    fn new(quiet: bool) -> Self {
        Self {
            list: Vec::new(),
            terms: Vec::new(),
            quiet,
        }
    }

    fn logged() -> Self {
        Self::new(false)
    }
}

/// The scan an aggregate the rewrite may answer reads: under no filter, or
/// under one filter, behind at most a projection of columns.
fn aggregated_scan(agg: &Aggregate) -> Option<&TableScan> {
    let scan = peel_unfiltered_scan(agg.input.as_ref())
        .or_else(|| peel_input(agg.input.as_ref()).map(|(_, scan)| scan))?;
    provider_of(scan).is_some().then_some(scan)
}

fn try_rewrite(
    plan: &LogicalPlan,
    collector: Option<&StatsCollector>,
) -> DfResult<Option<LogicalPlan>> {
    let LogicalPlan::Aggregate(agg) = plan else {
        return Ok(None);
    };
    let inlined = inline_input_projection(agg)?;
    let agg = inlined.as_ref().unwrap_or(agg);
    let mut wants = StatsRequests::new(collector.is_some());
    let rewritten = match sums_without_offsets(agg)? {
        Some((summed, outputs)) => match try_rewrite_wanting(&summed, &mut wants)? {
            Some(rewritten) => Some(
                LogicalPlanBuilder::from(rewritten)
                    .project(outputs)?
                    .build()?,
            ),
            None => None,
        },
        None => try_rewrite_wanting(agg, &mut wants)?,
    };
    if let Some(collector) = collector
        && let Some(provider) = aggregated_scan(agg).and_then(provider_of)
    {
        let mut wanted = collector.lock().expect("requests rows poisoned");
        if !wants.list.is_empty() {
            wanted.deleted.push((provider.share(), wants.list));
        }
        for column in wants.terms {
            wanted.terms.push((provider.share(), column));
        }
    }
    Ok(rewritten)
}

/// `agg` with the projection under it folded into its expressions, when that
/// projection only names columns, or casts them (the planner puts a cast its
/// aggregates share there: `SUM(c), SUM(c + 1)` over an `int16` aggregate
/// `CAST(c AS Int64)` computed once below them). The same aggregate, read
/// straight off the projection's input, with the same output schema; `None`
/// for any other input, or when the aggregate doesn't rebuild over it. An
/// alias inside an aggregate's arguments, which names nothing in its output,
/// is dropped.
fn inline_input_projection(agg: &Aggregate) -> DfResult<Option<Aggregate>> {
    let LogicalPlan::Projection(projection) = agg.input.as_ref() else {
        return Ok(None);
    };
    let mut named: HashMap<Column, Expr> = HashMap::new();
    for (expr, (qualifier, field)) in projection.expr.iter().zip(projection.schema.iter()) {
        let expr = unaliased(expr);
        let inlinable = match expr {
            Expr::Column(_) => true,
            Expr::Cast(cast) => matches!(unaliased(&cast.expr), Expr::Column(_)),
            _ => false,
        };
        if !inlinable {
            return Ok(None);
        }
        named.insert(
            Column::new(qualifier.cloned(), field.name()),
            expr.clone().unalias_nested().data,
        );
    }
    let inline = |expr: &Expr| -> DfResult<Expr> {
        let inlined = expr
            .clone()
            .transform_up(|node| {
                Ok(match &node {
                    Expr::Column(column) => match named.get(column) {
                        Some(inlined) => Transformed::yes(inlined.clone()),
                        None => Transformed::no(node),
                    },
                    _ => Transformed::no(node),
                })
            })?
            .data;
        // The aggregate keeps its own output names: only what is inside an
        // output loses its aliases.
        match inlined {
            Expr::Alias(alias) => Ok((*alias.expr)
                .unalias_nested()
                .data
                .alias_qualified(alias.relation, alias.name)),
            other => Ok(other.unalias_nested().data),
        }
    };
    let group_expr = agg
        .group_expr
        .iter()
        .map(inline)
        .collect::<DfResult<Vec<_>>>()?;
    let aggr_expr = agg
        .aggr_expr
        .iter()
        .map(inline)
        .collect::<DfResult<Vec<_>>>()?;
    // An aggregate that doesn't rebuild over the projection's input is left
    // as it is: the rewrite declines, and the statement runs as planned.
    Ok(Aggregate::try_new_with_schema(
        Arc::clone(&projection.input),
        group_expr,
        aggr_expr,
        Arc::clone(&agg.schema),
    )
    .ok())
}

/// An ungrouped `agg` with each `SUM(x + k)`, `SUM(k + x)` and `SUM(x - k)`
/// of an integer `x` (a column, or one under a lossless cast) and an integer
/// literal `k` split into `SUM(x)` and `COUNT(x)`, and the projection that
/// puts each output back together over it: `SUM(x ± k)` is
/// `SUM(x) ± k * COUNT(x)`, null with `SUM(x)` when `x` holds no value. The
/// statistics answer `SUM(x)` and `COUNT(x)`; they hold nothing of `x ± k`.
/// The arithmetic is `Int64`'s, as the scan's sum is, so an answer the scan
/// would wrap wraps the same way. `None` when no output is such a sum, or one
/// is but its result is not `Int64`.
fn sums_without_offsets(agg: &Aggregate) -> DfResult<Option<(Aggregate, Vec<Expr>)>> {
    if !agg.group_expr.is_empty() {
        return Ok(None);
    }
    let offsets: Vec<Option<(Expr, i64)>> = agg
        .aggr_expr
        .iter()
        .zip(agg.schema.fields())
        .map(|(expr, field)| {
            (field.data_type() == &DataType::Int64)
                .then(|| summed_offset(unaliased(expr), agg.input.schema()))
                .flatten()
        })
        .collect();
    if offsets.iter().all(Option::is_none) {
        return Ok(None);
    }
    // The new aggregate's outputs, each once, and where each original output
    // reads them. Outputs are the same only when their expressions are: a
    // name leaves out a cast (`SUM(CAST(x AS TINYINT))` is named `sum(x)`).
    let mut aggregates: Vec<Expr> = Vec::new();
    let mut at = |expr: Expr| -> usize {
        match aggregates.iter().position(|seen| seen == &expr) {
            Some(at) => at,
            None => {
                aggregates.push(expr);
                aggregates.len() - 1
            }
        }
    };
    enum Output {
        Kept(usize),
        Offset { sum: usize, count: usize, k: i64 },
    }
    let outputs: Vec<Output> = agg
        .aggr_expr
        .iter()
        .zip(&offsets)
        .map(|(expr, offset)| match offset {
            None => Output::Kept(at(unaliased(expr).clone())),
            Some((x, k)) => Output::Offset {
                sum: at(sum(x.clone())),
                count: at(count(x.clone())),
                k: *k,
            },
        })
        .collect();
    // The statistics name what they answer by an aggregate's name, which
    // leaves out a cast: two outputs that differ but share one are left as
    // planned.
    let names: HashSet<String> = aggregates
        .iter()
        .map(|expr| expr.schema_name().to_string())
        .collect();
    if names.len() < aggregates.len() {
        return Ok(None);
    }
    let summed = Aggregate::try_new(Arc::clone(&agg.input), Vec::new(), aggregates)?;
    let output = |at: usize| Expr::Column(Column::from(summed.schema.qualified_field(at)));
    let exprs = outputs
        .into_iter()
        .map(|out| match out {
            Output::Kept(at) => output(at),
            Output::Offset { sum, count, k } => output(sum) + lit(k) * output(count),
        })
        .collect();
    Ok(Some((summed, as_output(&agg.schema, exprs))))
}

/// `x` and `k` when `expr` is `SUM(x + k)`, `SUM(k + x)` or `SUM(x - k)` (as
/// `-k`), plain (no DISTINCT, FILTER or ORDER BY), for `x` a column or a
/// lossless cast of one to `Int64` ([`widened_column`]) and `k` an integer
/// literal that fits `i64`.
fn summed_offset(expr: &Expr, schema: &DFSchema) -> Option<(Expr, i64)> {
    let Expr::AggregateFunction(func) = expr else {
        return None;
    };
    let params = &func.params;
    if func.func.name() != "sum"
        || params.distinct
        || params.filter.is_some()
        || !params.order_by.is_empty()
    {
        return None;
    }
    let [Expr::BinaryExpr(binary)] = params.args.as_slice() else {
        return None;
    };
    let integer = |value: &ScalarValue| -> Option<i64> {
        if !value.data_type().is_integer() {
            return None;
        }
        match value.cast_to(&DataType::Int64).ok()? {
            ScalarValue::Int64(Some(k)) => Some(k),
            _ => None,
        }
    };
    let (x, k) = match (binary.left.as_ref(), binary.op, binary.right.as_ref()) {
        (x, Operator::Plus, Expr::Literal(k, _)) | (Expr::Literal(k, _), Operator::Plus, x) => {
            (x, integer(k)?)
        }
        (x, Operator::Minus, Expr::Literal(k, _)) => (x, integer(k)?.checked_neg()?),
        _ => return None,
    };
    let (column, widened) = widened_column(x, schema)?;
    let (_, field) = schema.qualified_field_from_column(column).ok()?;
    let summed_as = widened.unwrap_or(field.data_type());
    (summed_as == &DataType::Int64).then(|| (unaliased(x).clone(), k))
}

/// [`try_rewrite`] of one aggregate, adding to `requests` the deleted rows
/// whose statistics would answer superfiles it leaves to the scan.
fn try_rewrite_wanting(
    agg: &Aggregate,
    requests: &mut StatsRequests,
) -> DfResult<Option<LogicalPlan>> {
    if let Some(rewritten) = rewrite_grouped_count_from_value_counts(agg, requests)? {
        return Ok(Some(rewritten));
    }
    if let Some(rewritten) = rewrite_grouped_count_from_postings(agg)? {
        return Ok(Some(rewritten));
    }
    if let Some(rewritten) = rewrite_time_bucket_count(agg)? {
        return Ok(Some(rewritten));
    }
    if !agg.group_expr.is_empty() {
        return Ok(None);
    }
    if let Some(rewritten) = rewrite_bucketed_range_counts(agg)? {
        return Ok(Some(rewritten));
    }
    if let Some(rewritten) = rewrite_one_filtered_count(agg)? {
        return Ok(Some(rewritten));
    }
    let Some(kinds) = parse_aggregates(&agg.aggr_expr, agg.input.schema()) else {
        return Ok(None);
    };

    // Unfiltered aggregate over a complete snapshot: every superfile is
    // answered from its statistics, corrected for its deleted rows, where
    // those answer for its live rows. When every superfile is, emit one
    // literal row directly. This handles SUM/AVG as well as COUNT/MIN/MAX
    // and avoids invoking the provider's Parquet scan at all. Otherwise only
    // the superfiles they don't answer for are scanned. So is an aggregate
    // under a filter that changes none of its outputs, the scan's own
    // filters included when each holds for every row. A scan whose filters
    // an index answers exactly keeps fewer rows than the statistics describe:
    // it is left to the filtered shapes below, which count flag filters the
    // scan applies itself ([`peel_flag_scan`]).
    if let Some((scan, whole, filter)) = whole_table_input(agg, &kinds)
        && let Some(provider) = provider_of(scan)
    {
        // One read of each superfile's deleted rows for the statement: the
        // statistics and the residual scan see the same ones.
        let provider = &provider.reading_tombstones_once();
        let answered = table_statistics(provider, &whole, "unfiltered aggregate", requests);
        if let Some(predicate) = filter.filter(|_| matches!(kinds.as_slice(), [AggKind::CountStar]))
            && let Some(counted) = provider.counted_range(&predicate)
        {
            return count_rest_from_index(agg, scan, provider, counted, &predicate, answered);
        }
        let Some((partials, split)) = answered else {
            return Ok(None);
        };
        return answer_or_scan_rest(agg, scan, provider, &whole, partials, split, None);
    }

    // Input shape: Filter over TableScan (a pure-column Projection in
    // between is looked through), or a scan that applies its flag filters
    // itself ([`peel_flag_scan`]).
    let (predicate, scan, provider) = match peel_input(agg.input.as_ref()) {
        Some((predicate, scan)) => (predicate, scan, provider_of(scan)),
        None => match peel_flag_scan(agg.input.as_ref()) {
            Some((predicate, scan)) => (predicate, scan, provider_beside_filters(scan)),
            None => return Ok(None),
        },
    };
    let Some(provider) = provider else {
        return Ok(None);
    };
    let predicate = without_implied_not_null(&predicate);
    let Some(range) =
        extract_range(&predicate).filter(|range| range.compares_with(&provider.schema()))
    else {
        return Ok(None);
    };
    let provider = &provider.reading_tombstones_once();

    let manifest = provider.manifest();
    // Hierarchical manifests may expose a partial flat view. Answer from
    // statistics only when the resident entries are provably complete;
    // eagerly hydrated persisted tables then receive the same no-scan
    // aggregate path as in-process tables, while genuinely lazy views
    // decline safely. The range count below scans, so it needs no complete
    // view.
    let superfiles = manifest.complete_flat_superfiles();
    let id_column = manifest.options.id_column.as_str();

    // A range index counts every superfile, deleted rows left out, from a
    // block or two each: cheaper than scanning the ones with deletes, so
    // with any to scan it answers below, and no deleted row is read for
    // the value counts.
    let counted = provider.counted_range(&predicate);
    let range_indexed = counted.is_some();
    let mut unread = StatsRequests::new(requests.quiet);
    let counts_wanted = match range_indexed {
        true => &mut unread,
        false => &mut *requests,
    };
    if matches!(kinds.as_slice(), [AggKind::CountStar])
        && let Some(counts_split) =
            split_value_counts(provider, &range.column, false, "value count", counts_wanted)
    {
        let scans = counts_split.split.scans_any();
        if (!scans || !range_indexed)
            && let Some(counts) = answered_counts(provider, &range.column, &counts_split)
            && let Some(count) = count_range_from_value_counts(counts.iter(), &range)
        {
            let split = counts_split.split;
            if !scans {
                split.log();
                let name = agg.schema.field(0).name().clone();
                return Ok(Some(
                    LogicalPlanBuilder::empty(true)
                        .project(vec![lit(count).alias(name)])?
                        .build()?,
                ));
            }
            return rewrite_with_residual(
                agg,
                scan,
                provider,
                &kinds,
                vec![Partial::Count(count)],
                split,
                Some(&predicate),
            );
        }
    }

    // A range-indexed column counts the range from each superfile's index:
    // the count reads a block or two per superfile, not the rows.
    if matches!(kinds.as_slice(), [AggKind::CountStar])
        && let Some(counted) = counted
    {
        return range_count(agg, scan, provider, counted, &predicate).map(Some);
    }

    let Some(superfiles) = superfiles else {
        return Ok(None);
    };
    let Some((partials, split)) = answer_from_statistics(
        provider,
        &kinds,
        superfiles,
        Some((&range, id_column)),
        "range aggregate",
        requests,
    ) else {
        return Ok(None);
    };
    answer_or_scan_rest(
        agg,
        scan,
        provider,
        &kinds,
        partials,
        split,
        Some(&predicate),
    )
}

/// `kinds` over every row of the table, answered from the statistics of each
/// superfile, corrected for its deleted rows (see [`answer_from_statistics`]),
/// and the superfiles they do not answer for. `None` while a part of the
/// manifest is not in memory, or when nothing is answered.
fn table_statistics(
    provider: &SupertableProvider,
    kinds: &[AggKind],
    shape: &'static str,
    requests: &mut StatsRequests,
) -> Option<(Vec<Partial>, Split)> {
    let superfiles = provider.manifest().resident_superfiles()?;
    answer_from_statistics(provider, kinds, &superfiles, None, shape, requests)
}

/// `agg` from `partials`: one literal row when `split` scans no superfile,
/// otherwise `partials` plus a scan of the superfiles it does, filtered by
/// `predicate` when the query has one.
fn answer_or_scan_rest(
    agg: &Aggregate,
    scan: &TableScan,
    provider: &SupertableProvider,
    kinds: &[AggKind],
    partials: Vec<Partial>,
    split: Split,
    predicate: Option<&Expr>,
) -> DfResult<Option<LogicalPlan>> {
    if split.scans_any() {
        return rewrite_with_residual(agg, scan, provider, kinds, partials, split, predicate);
    }
    split.log();
    literal_answer(agg, &partials).map(Some)
}

/// `agg`, a lone `COUNT(*)` of a range-indexed column's present rows
/// (`predicate`, `counted` by its index): the superfiles the statistics
/// answer (`answered`) from them, the rest from their range index, whose keys
/// are every value and no null, a block or two each instead of their rows.
fn count_rest_from_index(
    agg: &Aggregate,
    scan: &TableScan,
    provider: &SupertableProvider,
    counted: CountedRange,
    predicate: &Expr,
    answered: Option<(Vec<Partial>, Split)>,
) -> DfResult<Option<LogicalPlan>> {
    let Some((partials, split)) = answered else {
        return range_count(agg, scan, provider, counted, predicate).map(Some);
    };
    split.log();
    if !split.scans_any() {
        return literal_answer(agg, &partials).map(Some);
    }
    let rest = counting_scan(&split.restrict(provider), scan, counted, predicate)?;
    combine_with_residual(
        agg,
        LogicalPlanBuilder::from(rest),
        &[AggKind::CountStar],
        &partials,
    )
}

/// `agg`, a lone `COUNT(*)`, over the counting scan of `counted`
/// (`predicate`'s rows), counted from each superfile's range index.
fn range_count(
    agg: &Aggregate,
    scan: &TableScan,
    provider: &SupertableProvider,
    counted: CountedRange,
    predicate: &Expr,
) -> DfResult<LogicalPlan> {
    let input = counting_scan(provider, scan, counted, predicate)?;
    Ok(LogicalPlan::Aggregate(Aggregate::try_new_with_schema(
        Arc::new(input),
        Vec::new(),
        agg.aggr_expr.clone(),
        Arc::clone(&agg.schema),
    )?))
}

/// `COUNT(column)` over the table's live rows — the rows `column IS NOT
/// NULL` keeps — from the manifest's statistics alone, corrected for the
/// deleted rows `provider` reads, whose statistics are read first where they
/// are wanted ([`read_requested`]). `None` when they leave a superfile to
/// scan (too many deleted rows to read, a column mid-retype, a part of the
/// manifest not in memory).
pub(crate) async fn non_null_count(
    provider: &SupertableProvider,
    state: &SessionState,
    column: &str,
) -> Option<u64> {
    let kinds = [AggKind::Count(column.to_string())];
    let mut requests = StatsRequests::new(true);
    let mut answered = table_statistics(provider, &kinds, "non-null count", &mut requests);
    if !requests.list.is_empty() {
        let wanted = mem::take(&mut requests.list);
        read_requested(provider, state, provider.deleted_stats(), wanted).await;
        answered = table_statistics(provider, &kinds, "non-null count", &mut requests);
    }
    let (partials, split) = answered?;
    if split.scans_any() {
        return None;
    }
    match partials.as_slice() {
        [Partial::Count(count)] => u64::try_from(*count).ok(),
        _ => None,
    }
}

/// The column every conjunct of `predicate` asks to be non-null
/// (`column IS NOT NULL`, perhaps repeated); `None` for any other predicate.
pub(crate) fn lone_not_null_column(predicate: &Expr) -> Option<&str> {
    let mut columns = split_conjunction(predicate)
        .into_iter()
        .map(not_null_column);
    let first = columns.next()??;
    columns.all(|column| column == Some(first)).then_some(first)
}

/// `predicate` without each `column IS NOT NULL` conjunct that sits beside a
/// comparison (or `BETWEEN`) of the same column to a non-null literal: a
/// comparison is never true on a null, so the `IS NOT NULL` narrows nothing.
/// `predicate` unchanged otherwise.
fn without_implied_not_null(predicate: &Expr) -> Expr {
    let conjuncts = split_conjunction(predicate);
    let implied = |conjunct: &Expr| {
        not_null_column(conjunct).is_some_and(|column| {
            conjuncts
                .iter()
                .any(|other| compares_to_literal(other, column))
        })
    };
    let kept: Vec<Expr> = conjuncts
        .iter()
        .filter(|conjunct| !implied(conjunct))
        .map(|conjunct| (*conjunct).clone())
        .collect();
    if kept.len() == conjuncts.len() {
        return predicate.clone();
    }
    conjunction(kept).unwrap_or_else(|| predicate.clone())
}

/// `column` when `expr` is `column IS NOT NULL`.
pub(crate) fn not_null_column(expr: &Expr) -> Option<&str> {
    match expr {
        Expr::IsNotNull(inner) => match inner.as_ref() {
            Expr::Column(c) => Some(c.name.as_str()),
            _ => None,
        },
        _ => None,
    }
}

/// Whether `expr` compares `column` to a non-null literal, or is a `BETWEEN`
/// of it and two: true on no row where `column` is null. Only the plain
/// comparisons: `IS DISTINCT FROM` and the like are true on a null.
fn compares_to_literal(expr: &Expr, column: &str) -> bool {
    let mut leaves = Vec::new();
    collect_range_leaves(expr, &mut leaves).is_some()
        && leaves
            .iter()
            .all(|(name, op, _)| name == column && NULL_REJECTING_COMPARISONS.contains(op))
}

/// `agg` answered by `partials` alone, one literal row: every superfile it
/// reads was answered from statistics, and none is scanned.
fn literal_answer(agg: &Aggregate, partials: &[Partial]) -> DfResult<LogicalPlan> {
    let mut expressions = Vec::with_capacity(partials.len());
    for (i, partial) in partials.iter().enumerate() {
        let field = agg.schema.field(i);
        let output = field.data_type();
        let expression = match partial {
            Partial::Count(count) => lit(*count),
            Partial::Sum(Some(value)) | Partial::Bound(Some(value)) => {
                covered_literal(value, output)
            }
            // No live value: SUM, MIN and MAX of nothing are NULL.
            Partial::Sum(None) | Partial::Bound(None) | Partial::Avg(None) => {
                lit(ScalarValue::try_from(output)?)
            }
            Partial::Avg(Some((sum, count))) => {
                cast(lit(sum.clone()), DataType::Float64) / cast(lit(*count), DataType::Float64)
            }
        };
        expressions.push(expression.alias(field.name().clone()));
    }
    LogicalPlanBuilder::empty(true)
        .project(expressions)?
        .build()
}

/// A column an aggregate reads, as the manifest's statistics know it.
struct StatsColumn {
    name: String,
    id: FieldId,
    /// The type the table stores the column as, which its deleted rows are
    /// read as.
    data_type: Option<DataType>,
    guard: ColumnTypeGuard,
}

impl StatsColumn {
    fn new(manifest: &ManifestSnapshot, name: &str) -> Option<Self> {
        let id = manifest.field_id(name)?;
        let data_type = manifest
            .stored_schema()
            .field_with_name(name)
            .ok()
            .map(|field| field.data_type().clone());
        Some(Self {
            name: name.to_string(),
            id,
            data_type,
            guard: ColumnTypeGuard::new(manifest, id),
        })
    }

    /// Whether `entry`'s statistics for the column describe its values as
    /// the table reads them today.
    ///
    /// A statistic is only usable when it was recorded in the type the
    /// table reads the column as today. After a retype the recorded bounds
    /// describe the old type, and they do not survive the cast: a
    /// `LargeUtf8` column holding "7" and "10" records min "10" and max "7"
    /// lexicographically, so answering `MAX` from them after a change to
    /// `Int64` returns 7 and `MIN` returns 10 — wrong, and wrong in opposite
    /// directions. A sum or a null count recorded in the old type is no
    /// better. So a file whose statistics have gone stale, or a column
    /// mid-conversion whose files disagree, falls back to the scan, which
    /// reads the data through the cast and derives the answer afresh.
    /// Compaction re-derives the statistics in the new type when it
    /// rewrites the file, and the statistics answer again.
    fn current_in(&self, entry: &SuperfileEntry) -> bool {
        !self.guard.aggregates_mix_types() && !self.guard.stats_are_stale(entry)
    }

    /// The column as a read of deleted rows names it.
    fn requests(&self) -> RequestedColumn {
        RequestedColumn {
            field: self.id,
            name: self.name.clone(),
        }
    }
}

/// What one superfile's live rows give one aggregate.
enum Term {
    Count(i64),
    /// The sum; `None` when no live row holds a value.
    Sum(Option<ScalarValue>),
    /// The sum and the count of the values; `None` when there are none.
    Avg(Option<(ScalarValue, i64)>),
    Bound(LiveBound),
}

/// The terms of one superfile answered from statistics, one per aggregate.
struct Answered {
    entry: Arc<SuperfileEntry>,
    deleted: Arc<RoaringBitmap>,
    terms: Vec<Term>,
}

/// Answer `kinds` from the statistics of each of `superfiles` that holds a
/// row the `range` (with the table's id column) keeps, corrected for its
/// deleted rows, and split off the ones they don't answer for to be
/// scanned. Deleted rows whose statistics would answer a scanned superfile
/// are added to `requests`. `None`, logged, when nothing is answered or the
/// answers do not fold.
fn answer_from_statistics(
    provider: &SupertableProvider,
    kinds: &[AggKind],
    superfiles: &[Arc<SuperfileEntry>],
    range: Option<(&RangeFilter, &str)>,
    shape: &'static str,
    requests: &mut StatsRequests,
) -> Option<(Vec<Partial>, Split)> {
    let manifest = provider.manifest();
    let mut split = Split::new(shape, requests.quiet);
    let columns: Vec<Option<StatsColumn>> = kinds
        .iter()
        .map(|kind| match kind.column() {
            None => Some(None),
            Some(name) => StatsColumn::new(manifest, name).map(Some),
        })
        .collect::<Option<_>>()?;
    let mut candidates: Vec<Answered> = Vec::new();
    // The range's column, to classify each superfile, a part's statistics
    // groups at a time (see `SectionWalkHold`). None for the id column,
    // which the entry's id bounds classify.
    let range_read: Vec<FieldId> = range
        .filter(|(range, id_column)| range.column != *id_column)
        .and_then(|(range, _)| manifest.field_id(&range.column))
        .into_iter()
        .collect();
    // The columns the aggregates read, only for superfiles the range covers:
    // a disjoint or boundary one is skipped or scanned.
    let read: Vec<FieldId> = columns.iter().flatten().map(|column| column.id).collect();
    let mut range_walk = SectionWalkHold::default();
    let mut walk = SectionWalkHold::default();
    for entry in superfiles {
        if let Some((range, id_column)) = range {
            if !range_read.is_empty() {
                range_walk.enter(entry, &range_read);
            }
            match classify(manifest, entry, id_column, range) {
                Class::Disjoint => {
                    split.skip();
                    continue;
                }
                Class::Boundary => {
                    split.scan(ScanReason::Boundary, entry);
                    continue;
                }
                Class::Covered => {}
            }
        }
        if !read.is_empty() {
            walk.enter(entry, &read);
        }
        let Ok(deleted) = provider.deleted_rows(entry.superfile_id, Instant::now()) else {
            split.scan(ScanReason::DeletesUnknown, entry);
            continue;
        };
        let mut terms = Vec::with_capacity(kinds.len());
        let mut want: BTreeSet<RequestedColumn> = BTreeSet::new();
        let mut unknown = None;
        // One view of each column per superfile, whatever number of
        // aggregates read it.
        let mut lives: HashMap<FieldId, Result<LiveColumn, Unknown>> = HashMap::new();
        for (kind, column) in kinds.iter().zip(&columns) {
            let live = column.as_ref().map(|column| {
                lives
                    .entry(column.id)
                    .or_insert_with(|| live_of(provider, column, entry, &deleted))
                    .as_ref()
                    .map_err(|why| *why)
            });
            match term(kind, live, entry, &deleted) {
                Ok(term) => terms.push(term),
                Err(why) => {
                    if let (Unknown::Unread, Some(column)) = (why, column) {
                        want.insert(column.requests());
                    }
                    unknown = Some(unknown.map_or(why, |seen: Unknown| seen.max(why)));
                }
            }
        }
        match unknown {
            None => candidates.push(Answered {
                entry: Arc::clone(entry),
                deleted,
                terms,
            }),
            Some(why) => {
                split.scan(scan_reason(why, &deleted), entry);
                if why == Unknown::Unread {
                    requests.list.push(DeletedRowStatsRequest {
                        entry: Arc::clone(entry),
                        deleted,
                        columns: want,
                    });
                }
            }
        }
    }

    let candidates = settle_one_sided_bounds(kinds, &columns, candidates, &mut split, requests);

    if candidates.is_empty() && split.scans_any() {
        // Nothing answerable from statistics — the rewrite would only add
        // plan noise over the normal scan.
        split.decline("no superfile is answerable from statistics");
        return None;
    }
    let Some(partials) = fold_terms(kinds, &candidates) else {
        // A fold failure (overflow, type surprise) is always safe to
        // decline.
        split.decline("a statistic does not fold");
        return None;
    };
    for answered in candidates {
        split.answer_past(&answered.entry, !answered.deleted.is_empty());
    }
    Some((partials, split))
}

/// The `candidates` whose `MIN` or `MAX` bounds a column only from one side
/// (see [`LiveBound::OneSided`]) settled: such a bound answers when another
/// superfile's exact bound is no worse, since the answer lies on that bound
/// or beyond it, whatever the first one's live rows hold. A superfile it
/// does not answer for is split off to be scanned, its deleted rows added
/// to `requests` when their statistics would answer it.
fn settle_one_sided_bounds(
    kinds: &[AggKind],
    columns: &[Option<StatsColumn>],
    mut candidates: Vec<Answered>,
    split: &mut Split,
    requests: &mut StatsRequests,
) -> Vec<Answered> {
    for (at, kind) in kinds.iter().enumerate() {
        let max = match kind {
            AggKind::Min(_) => false,
            AggKind::Max(_) => true,
            _ => continue,
        };
        let best = candidates
            .iter()
            .filter_map(|answered| match &answered.terms[at] {
                Term::Bound(LiveBound::Exact(Some(value))) => Some(value),
                _ => None,
            })
            .try_fold(None, |best: Option<&ScalarValue>, value| {
                Some(Some(match best {
                    None => value,
                    Some(best) => better_bound(best, value, max)?,
                }))
            })
            .flatten()
            .cloned();
        let mut kept = Vec::with_capacity(candidates.len());
        for mut answered in candidates {
            if let Term::Bound(LiveBound::OneSided {
                bound,
                exact_once_read,
            }) = &answered.terms[at]
            {
                let beaten = best
                    .as_ref()
                    .and_then(|best| strictly_better(bound, best, max))
                    .is_some_and(|better| !better);
                if !beaten {
                    if *exact_once_read && let Some(column) = &columns[at] {
                        requests.list.push(DeletedRowStatsRequest {
                            entry: Arc::clone(&answered.entry),
                            deleted: Arc::clone(&answered.deleted),
                            columns: [column.requests()].into_iter().collect(),
                        });
                    }
                    split.scan(ScanReason::DeletedRows, &answered.entry);
                    continue;
                }
                answered.terms[at] = Term::Bound(LiveBound::Exact(None));
            }
            kept.push(answered);
        }
        candidates = kept;
    }
    candidates
}

/// `column` of `entry` as its live rows have it, `deleted` of its rows
/// deleted; unknown when its statistics are of a type the column no longer
/// has.
fn live_of<'a>(
    provider: &SupertableProvider,
    column: &StatsColumn,
    entry: &'a SuperfileEntry,
    deleted: &Arc<RoaringBitmap>,
) -> Result<LiveColumn<'a>, Unknown> {
    if !file_lacks_column(entry, column.id) && !column.current_in(entry) {
        return Err(Unknown::Scan);
    }
    let data_type = column.data_type.as_ref().ok_or(Unknown::Scan)?;
    Ok(live_column(provider, entry, column.id, data_type, deleted))
}

/// What `entry`'s live rows give `kind`, `deleted` of its rows deleted,
/// from `live`, the view of the column it reads (`None` for `COUNT(*)`).
fn term(
    kind: &AggKind,
    live: Option<Result<&LiveColumn, Unknown>>,
    entry: &SuperfileEntry,
    deleted: &RoaringBitmap,
) -> Result<Term, Unknown> {
    let live_rows = || {
        entry
            .n_docs
            .checked_sub(deleted.len())
            .and_then(|rows| i64::try_from(rows).ok())
            .ok_or(Unknown::Scan)
    };
    let Some(live) = live else {
        // `COUNT(*)`: the rows less the deleted ones.
        return live_rows().map(Term::Count);
    };
    let live = live?;
    let count = |live: &LiveColumn| {
        live.non_null()
            .and_then(|n| i64::try_from(n).map_err(|_| Unknown::Scan))
    };
    Ok(match kind {
        AggKind::CountStar => Term::Count(live_rows()?),
        AggKind::Count(_) => Term::Count(count(live)?),
        AggKind::Sum(..) => Term::Sum(live.sum()?),
        AggKind::Avg(_) => Term::Avg(match live.sum()? {
            None => None,
            Some(sum) => Some((sum, count(live)?)),
        }),
        AggKind::Min(_) => Term::Bound(live.bound(false)?),
        AggKind::Max(_) => Term::Bound(live.bound(true)?),
    })
}

/// `entry`'s column `id`, read as `data_type`, as its live rows have it,
/// `deleted` of its rows deleted: corrected by the statistics the table
/// keeps of exactly those rows, when it has them.
fn live_column<'a>(
    provider: &SupertableProvider,
    entry: &'a SuperfileEntry,
    id: FieldId,
    data_type: &DataType,
    deleted: &Arc<RoaringBitmap>,
) -> LiveColumn<'a> {
    let lacks = file_lacks_column(entry, id);
    let delta = match deleted.is_empty() || lacks {
        true => None,
        false => provider
            .deleted_stats()
            .get(entry.superfile_id, id, data_type, deleted),
    };
    LiveColumn::new(entry, id, lacks, deleted.len(), delta)
}

/// Each aggregate's contribution from `answered`; `None` when one does not
/// fold (overflow, a type surprise).
fn fold_terms(kinds: &[AggKind], answered: &[Answered]) -> Option<Vec<Partial>> {
    let mut partials = Vec::with_capacity(kinds.len());
    for (at, kind) in kinds.iter().enumerate() {
        let terms = answered.iter().map(|answered| &answered.terms[at]);
        let partial = match kind {
            AggKind::CountStar | AggKind::Count(_) => {
                let mut total = 0i64;
                for term in terms {
                    let Term::Count(count) = term else {
                        return None;
                    };
                    total = total.checked_add(*count)?;
                }
                Partial::Count(total)
            }
            AggKind::Sum(..) => {
                let mut total: Option<ArrayRef> = None;
                for term in terms {
                    let Term::Sum(sum) = term else {
                        return None;
                    };
                    total = add_sum(total, sum.as_ref())?;
                }
                // A signed sum is kept wider than `SUM`'s `Int64`: one past
                // it is left to the scan, whose accumulator is `Int64`.
                Partial::Sum(match total {
                    None => None,
                    Some(total) => Some(signed_sum_value(
                        &ScalarValue::try_from_array(&total, 0).ok()?,
                    )?),
                })
            }
            AggKind::Avg(_) => {
                let (mut total, mut values): (Option<ArrayRef>, i64) = (None, 0);
                for term in terms {
                    let Term::Avg(avg) = term else {
                        return None;
                    };
                    if let Some((sum, count)) = avg {
                        total = add_sum(total, Some(sum))?;
                        values = values.checked_add(*count)?;
                    }
                }
                let sum = total.and_then(|total| ScalarValue::try_from_array(&total, 0).ok());
                Partial::Avg(match (sum, values) {
                    (Some(sum), values) if values > 0 => Some((sum, values)),
                    (None, 0) => None,
                    _ => return None,
                })
            }
            AggKind::Min(_) | AggKind::Max(_) => {
                let max = matches!(kind, AggKind::Max(_));
                let mut best: Option<ScalarValue> = None;
                for term in terms {
                    match term {
                        Term::Bound(LiveBound::Exact(None)) => {}
                        Term::Bound(LiveBound::Exact(Some(value))) => {
                            best = Some(match best {
                                None => value.clone(),
                                Some(best) => better_bound(&best, value, max)?.clone(),
                            });
                        }
                        _ => return None,
                    }
                }
                Partial::Bound(best)
            }
        };
        partials.push(partial);
    }
    Some(partials)
}

/// `total` plus `sum`, as one-row sum arrays; `total` unchanged for no sum.
/// `None` when they don't add (overflow, a type mismatch).
fn add_sum(total: Option<ArrayRef>, sum: Option<&ScalarValue>) -> Option<Option<ArrayRef>> {
    let Some(sum) = sum else {
        return Some(total);
    };
    let sum = sum.to_array().ok()?;
    Some(Some(match total {
        None => sum,
        Some(total) => add_sum_arrays(&total, &sum)?,
    }))
}

/// Why a superfile whose live rows its statistics don't answer for is
/// scanned, by why they don't and whether it has deleted rows.
fn scan_reason(why: Unknown, deleted: &RoaringBitmap) -> ScanReason {
    match (why, deleted.is_empty()) {
        (Unknown::Unread, _) | (Unknown::Scan, false) => ScanReason::DeletedRows,
        (Unknown::Scan, true) => ScanReason::MissingStatistics,
    }
}

/// Why one superfile is scanned rather than answered from its statistics.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum ScanReason {
    /// The range cuts across its bounds, or its range column holds nulls.
    Boundary,
    /// It has deleted rows its statistics can't be corrected for.
    DeletedRows,
    /// Its deleted rows could not be read.
    DeletesUnknown,
    /// It lacks a statistic the aggregate needs, or recorded it in a type
    /// the column no longer has.
    MissingStatistics,
}

impl ScanReason {
    fn describe(self) -> &'static str {
        match self {
            Self::Boundary => "cut by the range",
            Self::DeletedRows => "with deleted rows",
            Self::DeletesUnknown => "with unreadable deletes",
            Self::MissingStatistics => "missing statistics",
        }
    }
}

/// Which superfiles one aggregate answers from statistics and which it
/// scans, and why: the residual scan's note in `EXPLAIN`, and a `debug`
/// event, so a slow aggregate says what sent it to the data.
struct Split {
    /// The aggregate's shape, for the event.
    shape: &'static str,
    /// Superfiles answered from statistics.
    answered: Vec<Arc<SuperfileEntry>>,
    /// Of those, the ones with deleted rows, corrected for them.
    corrected: usize,
    /// Superfiles that hold no row the aggregate reads.
    skipped: usize,
    /// Superfiles scanned.
    scanned: Vec<Arc<SuperfileEntry>>,
    /// How many are scanned for each reason.
    reasons: BTreeMap<ScanReason, usize>,
    /// Log nothing: the split is only looked at (see [`StatsRequests`]).
    quiet: bool,
}

impl Split {
    fn new(shape: &'static str, quiet: bool) -> Self {
        Self {
            quiet,
            shape,
            answered: Vec::new(),
            corrected: 0,
            skipped: 0,
            scanned: Vec::new(),
            reasons: BTreeMap::new(),
        }
    }

    /// `entry` answered from its statistics, `corrected` for its deleted
    /// rows when it has some.
    fn answer_past(&mut self, entry: &Arc<SuperfileEntry>, corrected: bool) {
        self.answered.push(Arc::clone(entry));
        self.corrected += usize::from(corrected);
    }

    fn skip(&mut self) {
        self.skipped += 1;
    }

    fn scan(&mut self, reason: ScanReason, entry: &Arc<SuperfileEntry>) {
        *self.reasons.entry(reason).or_default() += 1;
        self.scanned.push(Arc::clone(entry));
    }

    fn scans_any(&self) -> bool {
        !self.scanned.is_empty()
    }

    /// `provider` restricted to the superfiles scanned, its scan noted with
    /// what it stands for.
    fn restrict(&self, provider: &SupertableProvider) -> SupertableProvider {
        let scanned = self
            .scanned
            .iter()
            .map(|entry| entry.superfile_id)
            .collect();
        provider.restricted_to(scanned).with_scan_note(self.note())
    }

    /// What the residual scan stands for, as `EXPLAIN` shows it: e.g.
    /// "scans 2 superfiles (2 with deleted rows); 14 answered from
    /// statistics, 9 of them past their deleted rows".
    fn note(&self) -> String {
        let reasons: Vec<String> = self
            .reasons
            .iter()
            .map(|(reason, n)| format!("{n} {}", reason.describe()))
            .collect();
        let mut note = format!(
            "scans {} superfiles ({}); {} answered from statistics",
            self.scanned.len(),
            reasons.join(", "),
            self.answered.len()
        );
        if self.corrected > 0 {
            note.push_str(&format!(
                ", {} of them past their deleted rows",
                self.corrected
            ));
        }
        if self.skipped > 0 {
            note.push_str(&format!(", {} outside the range", self.skipped));
        }
        note
    }

    /// Record the split taken.
    fn log(&self) {
        if self.quiet {
            return;
        }
        debug!(
            shape = self.shape,
            answered = self.answered.len(),
            corrected = self.corrected,
            skipped = self.skipped,
            scanned = ?self.reasons,
            "aggregate answered from statistics"
        );
    }

    /// Record why the aggregate is left to the scan.
    fn decline(&self, why: &str) {
        if self.quiet {
            return;
        }
        debug!(
            shape = self.shape,
            answered = self.answered.len(),
            corrected = self.corrected,
            skipped = self.skipped,
            scanned = ?self.reasons,
            why,
            "aggregate not answered from statistics"
        );
    }
}

/// Answer `agg` from `partials`, each aggregate's contribution from
/// statistics, plus a scan of the superfiles `split` scans, filtered by
/// `predicate` when the query has one.
fn rewrite_with_residual(
    agg: &Aggregate,
    scan: &TableScan,
    provider: &SupertableProvider,
    kinds: &[AggKind],
    partials: Vec<Partial>,
    split: Split,
    predicate: Option<&Expr>,
) -> DfResult<Option<LogicalPlan>> {
    split.log();
    // Residual: the original predicate over the boundary-restricted
    // provider. An empty boundary set still scans (an empty relation),
    // and the global Aggregate below then yields its empty-input row —
    // exactly what the combiners expect.
    let restricted = Arc::new(split.restrict(provider));
    let mut builder = LogicalPlanBuilder::scan(
        scan.table_name.clone(),
        provider_as_source(restricted as Arc<dyn TableProvider>),
        None,
    )?;
    if let Some(predicate) = predicate {
        builder = builder.filter(predicate.clone())?;
    }
    combine_with_residual(agg, builder, kinds, &partials)
}

/// `agg` from `partials` and the same aggregates, `kinds`, over the rows
/// `builder` reads: each partial combined with the residual's.
fn combine_with_residual(
    agg: &Aggregate,
    mut builder: LogicalPlanBuilder,
    kinds: &[AggKind],
    partials: &[Partial],
) -> DfResult<Option<LogicalPlan>> {
    // Partial aggregates over the residual, one batch per output (AVG
    // needs two: sum + non-null count). Each column is named exactly, as
    // the query named it: `col` would parse the name as SQL, folding
    // `AvgTicketPrice` to `avgticketprice` and reading `geo.bytes` as
    // column `bytes` of a table `geo`.
    let mut partial_exprs: Vec<Expr> = Vec::new();
    for (i, kind) in kinds.iter().enumerate() {
        match kind {
            AggKind::CountStar => {
                partial_exprs.push(count(lit(1i64)).alias(format!("__resid_{i}_cnt")));
            }
            AggKind::Count(column) => {
                partial_exprs.push(count(ident(column)).alias(format!("__resid_{i}_cnt")));
            }
            AggKind::Sum(column, widened) => {
                let column = match widened {
                    Some(data_type) => cast(ident(column), data_type.clone()),
                    None => ident(column),
                };
                partial_exprs.push(sum(column).alias(format!("__resid_{i}_sum")));
            }
            AggKind::Min(column) => {
                partial_exprs.push(min(ident(column)).alias(format!("__resid_{i}_min")));
            }
            AggKind::Max(column) => {
                partial_exprs.push(max(ident(column)).alias(format!("__resid_{i}_max")));
            }
            AggKind::Avg(column) => {
                // Explicitly cast: the analyzer's coercion pass has already
                // run, so a bare `sum(col)` over a numeric narrower than
                // the sum accumulator (Int32, Float32, ...) is untypeable
                // here. Float64 matches the cast the planner had put on
                // the original AVG argument, which parse_aggregates peeled.
                partial_exprs.push(
                    sum(cast(ident(column), DataType::Float64)).alias(format!("__resid_{i}_sum")),
                );
                partial_exprs.push(count(ident(column)).alias(format!("__resid_{i}_cnt")));
            }
        }
    }
    builder = builder.aggregate(Vec::<Expr>::new(), partial_exprs)?;

    // Final projection: combine each residual partial with its covered
    // literal, aliased to the original aggregate's output name so the
    // rewritten plan's schema matches the original node's exactly. A
    // covered side with no live value leaves the residual's own answer,
    // NULL when the residual has none either.
    let mut final_exprs: Vec<Expr> = Vec::with_capacity(kinds.len());
    for (i, (kind, partial)) in kinds.iter().zip(partials).enumerate() {
        let field = agg.schema.field(i);
        let name = field.name().clone();
        let resid = |suffix: &str| col(format!("__resid_{i}_{suffix}"));
        let expr = match (kind, partial) {
            (AggKind::CountStar | AggKind::Count(_), Partial::Count(n)) => {
                // COUNT over an empty residual is 0, never NULL.
                resid("cnt") + lit(*n)
            }
            (AggKind::Sum(..), Partial::Sum(None)) => resid("sum"),
            (AggKind::Sum(..), Partial::Sum(Some(value))) => {
                let zero = typed_zero(value)?;
                coalesce(vec![resid("sum"), lit(zero)]) + lit(value.clone())
            }
            (AggKind::Min(_), Partial::Bound(None)) => resid("min"),
            (AggKind::Min(_), Partial::Bound(Some(value))) => least(vec![
                resid("min"),
                covered_literal(value, field.data_type()),
            ]),
            (AggKind::Max(_), Partial::Bound(None)) => resid("max"),
            (AggKind::Max(_), Partial::Bound(Some(value))) => greatest(vec![
                resid("max"),
                covered_literal(value, field.data_type()),
            ]),
            (AggKind::Avg(_), Partial::Avg(None)) => {
                resid("sum") / cast(resid("cnt"), DataType::Float64)
            }
            (AggKind::Avg(_), Partial::Avg(Some((sum, count)))) => {
                // The residual partial is Float64 by construction (its sum
                // is over an explicit cast), so the whole combiner stays in
                // Float64 — the coalesce zero and the covered sum must
                // match it, since nothing coerces after this rule.
                let total_sum = coalesce(vec![resid("sum"), lit(0.0_f64)])
                    + cast(lit(sum.clone()), DataType::Float64);
                let total_cnt = resid("cnt") + lit(*count);
                total_sum / cast(total_cnt, DataType::Float64)
            }
            _ => return Ok(None),
        };
        final_exprs.push(expr.alias(name));
    }

    let rewritten = builder.project(final_exprs)?.build()?;
    Ok(Some(rewritten))
}

/// The covered statistic as a literal, cast to the aggregate's own output
/// type when the stored value's type differs. Optimizer rules run after
/// the analyzer's type-coercion pass, so nothing downstream repairs a
/// mismatch — and one exists for every non-FTS string column: the scan
/// serves it as `Utf8View` while the manifest stores its bounds as
/// `LargeUtf8`. Uncast, the bound fails arrow's comparison kernel at
/// execution (filtered arm) or breaks the rewritten plan's schema
/// (unfiltered arm).
fn covered_literal(value: &ScalarValue, output: &DataType) -> Expr {
    if &value.data_type() == output {
        lit(value.clone())
    } else {
        cast(lit(value.clone()), output.clone())
    }
}

/// `GROUP BY column, COUNT(*)`, over the whole table or filtered to the
/// column's non-null values, from the superfiles' exact value counts. A
/// superfile whose statistics do not describe its live rows (it has deleted
/// rows, or does not record its nulls where the null group is counted) is
/// scanned and grouped on its own; the two sets of groups are added up by
/// value:
///
/// ```text
/// Projection(the aggregate's names)
///   └─ Aggregate(group by value, SUM(count))
///        └─ Union
///             ├─ Aggregate(group by column, COUNT(*))
///             │    └─ [Filter(column IS NOT NULL)]
///             │         └─ TableScan(the scanned superfiles)
///             └─ Values(value, count)               -- from statistics
/// ```
fn rewrite_grouped_count_from_value_counts(
    aggregate: &Aggregate,
    requests: &mut StatsRequests,
) -> DfResult<Option<LogicalPlan>> {
    let Some(group_column) = grouping_column(aggregate) else {
        return Ok(None);
    };
    let Some(kinds) = parse_aggregates(&aggregate.aggr_expr, aggregate.input.schema()) else {
        return Ok(None);
    };
    // `GROUP BY column` with no aggregate is the column's distinct values:
    // `SELECT DISTINCT column`, and `COUNT(DISTINCT column)` once DataFusion
    // has turned it into a grouping.
    let counted = match kinds.as_slice() {
        [AggKind::CountStar] => true,
        [] => false,
        _ => return Ok(None),
    };
    // The value counts are exact counts of the column's non-null values.
    // Over the whole table the null group is counted from the null counts
    // as well; filtered to the non-null values, there is none. Filtered by a
    // test of the column's values ([`extract_range`]), which no null passes,
    // the counts of the values it keeps are the groups.
    let (scan, nulls_filtered, kept) = match peel_unfiltered_scan(aggregate.input.as_ref()) {
        Some(scan) => (scan, false, None),
        None => match peel_not_null_filter(aggregate.input.as_ref(), &group_column.name) {
            Some(scan) => (scan, true, None),
            None => {
                let Some((predicate, scan)) = peel_input(aggregate.input.as_ref()) else {
                    return Ok(None);
                };
                let predicate = without_implied_not_null(&predicate);
                let Some(range) =
                    extract_range(&predicate).filter(|range| range.column == group_column.name)
                else {
                    return Ok(None);
                };
                (scan, true, Some((predicate, range)))
            }
        },
    };
    let Some(provider) = provider_of(scan) else {
        return Ok(None);
    };
    if let Some((_, range)) = &kept
        && !range.compares_with(&provider.schema())
    {
        return Ok(None);
    }
    // One read of each superfile's deleted rows for the statement: the
    // counts and the residual scan see the same ones.
    let provider = &provider.reading_tombstones_once();
    let column = group_column.name.as_str();
    let keyword = is_keyword_column(provider.manifest(), column);
    // Counts read for this statement are taken whichever way it is
    // answered, so their budget is released with the rewrite.
    let term_counts = match keyword && !requests.quiet {
        true => provider.take_term_counts(column),
        false => None,
    };
    // The term counts count every value: a grouping that keeps some is
    // answered from the statistics or scanned.
    let filtered = kept.is_some();
    let from_terms = |requests: &mut StatsRequests| match requests.quiet {
        true => {
            if keyword && !filtered {
                requests.terms.push(column.to_string());
            }
            Ok(None)
        }
        false if filtered => Ok(None),
        false => grouping_from_terms(aggregate, provider, counted, nulls_filtered, term_counts),
    };
    // The statistics count values but list none without their counts: a
    // distinct grouping is answered from the term counts alone.
    if !counted {
        return from_terms(requests);
    }
    let Some(counts_split) =
        split_value_counts(provider, column, !nulls_filtered, "grouped count", requests)
    else {
        return from_terms(requests);
    };
    let Some(counts) = answered_counts(provider, column, &counts_split) else {
        counts_split
            .split
            .decline("the column has no exact value counts");
        return from_terms(requests);
    };
    let CountsSplit { split, nulls, .. } = counts_split;

    let group_type = aggregate.schema.field(0).data_type();
    let nulls = if nulls_filtered { 0 } else { nulls };
    let rows = match group_rows(
        &counts,
        nulls,
        group_type,
        kept.as_ref().map(|(_, range)| range),
    ) {
        Ok(rows) => rows,
        Err(why) => {
            split.decline(why);
            return from_terms(requests);
        }
    };

    if !split.scans_any() {
        split.log();
        // No live row holds a group: the grouping is empty.
        if rows.is_empty() {
            return Ok(Some(LogicalPlan::EmptyRelation(EmptyRelation {
                produce_one_row: false,
                schema: Arc::clone(&aggregate.schema),
            })));
        }
        // Named and qualified exactly as the aggregate's output, which may be
        // the plan's root: the schema a rule leaves must be the one it found.
        let schema = Arc::new(Schema::new(vec![
            aggregate
                .schema
                .field(0)
                .as_ref()
                .clone()
                .with_name(GROUP_VALUE),
            aggregate
                .schema
                .field(1)
                .as_ref()
                .clone()
                .with_name(GROUP_COUNT),
        ]));
        return Ok(Some(
            LogicalPlanBuilder::from(groups_plan(rows, schema)?)
                .project(as_output(
                    &aggregate.schema,
                    vec![col(GROUP_VALUE), col(GROUP_COUNT)],
                ))?
                .build()?,
        ));
    }

    // The term counts answer every superfile; the statistics leave some to
    // the scan.
    if let Some(plan) = from_terms(requests)? {
        return Ok(Some(plan));
    }
    split.log();
    let restricted = split.restrict(provider);
    let filter = match kept {
        Some((predicate, _)) => Some(predicate),
        None => nulls_filtered.then(|| Expr::Column(group_column.clone()).is_not_null()),
    };
    union_with_scanned_groups(aggregate, scan, restricted, group_column, filter, rows).map(Some)
}

/// Most values of one key a grouping is counted from the postings by: each is a
/// read of its postings in every superfile. A key with more is grouped by the
/// scan.
const GROUP_POSTINGS_MAX_VALUES: usize = 256;
/// Most groups two keys' values may make for a grouping to be counted from the
/// postings: each pair is an intersection in every superfile.
const GROUP_POSTINGS_MAX_PAIRS: usize = 4096;
/// The name the grouped count from the postings scans its groups under.
const GROUP_POSTINGS_TABLE: &str = "__group_counts";

/// `GROUP BY k1 [, k2], COUNT(*)` of one or two `keyword` columns over a scan
/// whose every filter the scan answers exactly, counted from the postings: each
/// group is the rows the selection and its values share, with no column read
/// (see [`GroupCounts`](crate::supertable::query::group_counts::GroupCounts)).
///
/// ```text
/// Projection(the aggregate's names)
///   └─ TableScan(GroupCounts: one row per group)
/// ```
///
/// `None` for any other shape, when there is no filter (the statistics answer
/// an unfiltered grouping), and when the statistics list no values for a key or
/// more than [`GROUP_POSTINGS_MAX_VALUES`] (or, for two keys, more than
/// [`GROUP_POSTINGS_MAX_PAIRS`] pairs): the scan groups those.
fn rewrite_grouped_count_from_postings(aggregate: &Aggregate) -> DfResult<Option<LogicalPlan>> {
    let Some(keys) = aggregate
        .group_expr
        .iter()
        .map(|expr| match unaliased(expr) {
            Expr::Column(column) => Some(column),
            _ => None,
        })
        .collect::<Option<Vec<&Column>>>()
    else {
        return Ok(None);
    };
    if !(1..=2).contains(&keys.len()) {
        return Ok(None);
    }
    if !matches!(
        parse_aggregates(&aggregate.aggr_expr, aggregate.input.schema()).as_deref(),
        Some([AggKind::CountStar])
    ) {
        return Ok(None);
    }
    let Some(scan) = peel_unfiltered_scan(aggregate.input.as_ref()) else {
        return Ok(None);
    };
    let Some(provider) = scan
        .source
        .downcast_ref::<DefaultTableSource>()
        .and_then(|source| source.table_provider.downcast_ref::<SupertableProvider>())
    else {
        return Ok(None);
    };
    if provider.is_segment_restricted()
        || provider.is_counting()
        || scan.filters.is_empty()
        || !provider.answers_exactly(&scan.filters)
    {
        return Ok(None);
    }
    let manifest = provider.manifest();
    let mut with_values: Vec<(String, Vec<String>)> = Vec::with_capacity(keys.len());
    let mut key_fields = Vec::with_capacity(keys.len());
    for key in &keys {
        if !is_keyword_column(manifest, &key.name) {
            return Ok(None);
        }
        let Some(counts) = provider.exact_value_counts(&key.name) else {
            return Ok(None);
        };
        let Some(values) = counts
            .entries()
            .iter()
            .map(|(value, _)| match value {
                ScalarValue::Utf8(Some(s))
                | ScalarValue::LargeUtf8(Some(s))
                | ScalarValue::Utf8View(Some(s)) => Some(s.clone()),
                _ => None,
            })
            .collect::<Option<Vec<String>>>()
        else {
            return Ok(None);
        };
        if values.len() > GROUP_POSTINGS_MAX_VALUES {
            return Ok(None);
        }
        let Ok(field) = provider.schema().field_with_name(&key.name).cloned() else {
            return Ok(None);
        };
        key_fields.push(field);
        with_values.push((key.name.clone(), values));
    }
    let pairs: usize = with_values
        .iter()
        .map(|(_, values)| values.len().max(1))
        .product();
    if pairs > GROUP_POSTINGS_MAX_PAIRS {
        return Ok(None);
    }
    let names: Vec<String> = key_fields
        .iter()
        .map(|field| field.name().clone())
        .collect();
    let table = provider.group_counts_table(with_values, key_fields, scan.filters.clone());
    let mut columns: Vec<Expr> = names.iter().map(col).collect();
    columns.push(col(GROUP_COUNTS_COUNT));
    debug!(keys = names.len(), "grouping counted from the postings");
    let plan = LogicalPlanBuilder::scan(
        GROUP_POSTINGS_TABLE,
        provider_as_source(Arc::new(table) as Arc<dyn TableProvider>),
        None,
    )?
    .project(as_output(&aggregate.schema, columns))?
    .build()?;
    Ok(Some(plan))
}

/// The name the time-bucket counts scan their counted superfiles under.
const TIME_BUCKETS_TABLE: &str = "__time_buckets";
/// The sum of each bucket's counts, between the rewrite's own nodes.
const TIME_BUCKET_TOTAL: &str = "__time_bucket_total";

/// `GROUP BY date_trunc(unit, column)` with `COUNT(*)` over a scan whose every filter the scan
/// answers exactly, `column` a timestamp without a time zone and `unit` one a bucket of a fixed
/// length truncates to (see [`Truncation`]): each superfile whose statistics put every row in one
/// bucket is counted from the index, with no column read ([`TimeBuckets`]); the others are
/// scanned and their rows truncated, and the two are summed by bucket.
///
/// ```text
/// Projection(the aggregate's names)
///   └─ Aggregate(bucket; SUM(count))
///        └─ Union
///             ├─ TableScan(TimeBuckets: one row per bucket of the counted superfiles)
///             └─ Projection(date_trunc(unit, column), 1)      only with superfiles left
///                  └─ TableScan(the other superfiles, the same filters)
/// ```
///
/// `None` for any other shape, when no superfile's statistics put its rows in one bucket, or
/// when the table's superfiles are not all in memory.
fn rewrite_time_bucket_count(aggregate: &Aggregate) -> DfResult<Option<LogicalPlan>> {
    let [group] = aggregate.group_expr.as_slice() else {
        return Ok(None);
    };
    let truncated = unaliased(group);
    let Expr::ScalarFunction(call) = truncated else {
        return Ok(None);
    };
    if call.func.name() != "date_trunc" {
        return Ok(None);
    }
    let [
        Expr::Literal(
            ScalarValue::Utf8(Some(unit))
            | ScalarValue::LargeUtf8(Some(unit))
            | ScalarValue::Utf8View(Some(unit)),
            _,
        ),
        Expr::Column(column),
    ] = call.args.as_slice()
    else {
        return Ok(None);
    };
    if !matches!(
        parse_aggregates(&aggregate.aggr_expr, aggregate.input.schema()).as_deref(),
        Some([AggKind::CountStar])
    ) {
        return Ok(None);
    }
    let Some(scan) = peel_unfiltered_scan(aggregate.input.as_ref()) else {
        return Ok(None);
    };
    let Some(provider) = scan
        .source
        .downcast_ref::<DefaultTableSource>()
        .and_then(|source| source.table_provider.downcast_ref::<SupertableProvider>())
    else {
        return Ok(None);
    };
    if provider.is_segment_restricted()
        || provider.is_counting()
        || scan.filters.is_empty()
        || !provider.answers_exactly(&scan.filters)
    {
        return Ok(None);
    }
    let manifest = provider.manifest();
    let schema = provider.schema();
    let Ok(field) = schema.field_with_name(&column.name) else {
        return Ok(None);
    };
    let (Some(truncation), Some(field_id)) = (
        Truncation::new(unit, field.data_type()),
        manifest.field_id(&column.name),
    ) else {
        return Ok(None);
    };
    let Some(files) = manifest.complete_flat_superfiles() else {
        return Ok(None);
    };
    // A file spanning buckets is split by the column's range index, when the table keeps one.
    let range_indexed = manifest
        .table_schema()
        .range_column_types()
        .get(&column.name)
        .is_some_and(|(id, data_type)| *id == field_id && data_type == field.data_type());
    let mut counted: HashMap<Uuid, i64> = HashMap::new();
    let mut spanned: HashMap<Uuid, Spanned> = HashMap::new();
    let mut scanned: HashSet<Uuid> = HashSet::new();
    // A part's statistics groups at a time (see `SectionWalkHold`).
    let mut walk = SectionWalkHold::default();
    for entry in files {
        walk.enter(entry, &[field_id]);
        if let Some(bucket) = truncation.single_bucket(entry, field_id) {
            counted.insert(entry.superfile_id, bucket);
        } else if let Some(spans) = range_indexed
            .then(|| truncation.spans(entry, field_id))
            .flatten()
        {
            spanned.insert(entry.superfile_id, spans);
        } else {
            scanned.insert(entry.superfile_id);
        }
    }
    if counted.is_empty() && spanned.is_empty() {
        return Ok(None);
    }
    debug!(
        counted = counted.len(),
        spanned = spanned.len(),
        scanned = scanned.len(),
        "time buckets counted from the index"
    );
    let bucket_type = aggregate.schema.field(0).data_type().clone();
    let counted_ids: HashSet<Uuid> = counted.keys().chain(spanned.keys()).copied().collect();
    let table = TimeBuckets::new(
        provider.restricted_to(counted_ids),
        counted,
        spanned,
        (column.name.clone(), field_id, field.data_type().clone()),
        truncation,
        scan.filters.clone(),
        bucket_type,
    );
    let mut builder = LogicalPlanBuilder::scan(
        TIME_BUCKETS_TABLE,
        provider_as_source(Arc::new(table) as Arc<dyn TableProvider>),
        None,
    )?;
    if !scanned.is_empty() {
        let note = format!("scans {} superfiles whose rows span buckets", scanned.len());
        let rest = provider.restricted_to(scanned).with_scan_note(note);
        let rest = LogicalPlanBuilder::table_scan(
            TableScanBuilder::new(
                scan.table_name.clone(),
                provider_as_source(Arc::new(rest) as Arc<dyn TableProvider>),
            )
            .with_projection(scan.projection.clone())
            .with_filters(scan.filters.clone())
            .build()?,
        )?
        .project(vec![
            truncated.clone().alias(TIME_BUCKET),
            lit(1i64).alias(TIME_BUCKET_COUNT),
        ])?
        .build()?;
        builder = builder.union(rest)?;
    }
    let plan = builder
        .aggregate(
            vec![col(TIME_BUCKET)],
            vec![sum(col(TIME_BUCKET_COUNT)).alias(TIME_BUCKET_TOTAL)],
        )?
        .project(as_output(
            &aggregate.schema,
            vec![col(TIME_BUCKET), col(TIME_BUCKET_TOTAL)],
        ))?
        .build()?;
    Ok(Some(plan))
}

/// The single grouping column of `aggregate`, under an alias or not (as
/// DataFusion names the column of a distinct count it turns into a
/// grouping).
fn grouping_column(aggregate: &Aggregate) -> Option<&Column> {
    match aggregate.group_expr.as_slice() {
        [expr] => match unaliased(expr) {
            Expr::Column(column) => Some(column),
            _ => None,
        },
        _ => None,
    }
}

/// `aggregate`, a grouping of a `keyword` column with `COUNT(*)`
/// (`counted`) or with no aggregate, answered from `term_counts`, the
/// column's live value counts read before the statement was optimized:
///
/// ```text
/// Projection(the aggregate's names)
///   └─ TableScan(a memory table of (value, count), or of value alone)
/// ```
///
/// `None`, leaving the grouping to the scan, when there are no counts (the
/// term path declined, or the column is not `keyword`), when the provider
/// now sees other rows deleted than the counts left out, or when a value or
/// a count does not fit the aggregate's output.
pub(super) fn grouping_from_terms(
    aggregate: &Aggregate,
    provider: &SupertableProvider,
    counted: bool,
    nulls_filtered: bool,
    term_counts: Option<LiveTermCounts>,
) -> DfResult<Option<LogicalPlan>> {
    let Some(live) = term_counts else {
        return Ok(None);
    };
    let unchanged = live.deleted_rows.iter().all(|&(superfile_id, deleted)| {
        provider
            .deleted_rows(superfile_id, Instant::now())
            .is_ok_and(|rows| rows.len() == deleted)
    });
    if !unchanged {
        debug!("term counts set aside: rows were deleted since they were read");
        return Ok(None);
    }
    let value = aggregate.schema.field(0).as_ref().clone();
    let schema = Arc::new(Schema::new(vec![
        value.with_name(GROUP_VALUE),
        Field::new(GROUP_COUNT, DataType::Int64, false),
    ]));
    let nulls = if nulls_filtered { 0 } else { live.nulls };
    let Some(batch) = term_counts_batch(&schema, live.counts.counts(), nulls)? else {
        debug!("term counts set aside: a value or a count does not fit");
        return Ok(None);
    };
    // The budget held the counts; the rows built from them leave it. The
    // memory table is not charged: it holds one row per distinct value, which
    // the cost check keeps to at most one per
    // `TERM_COUNTS_MIN_ROWS_PER_TERM` rows, and is about the size of the
    // counts just released.
    drop(live);
    let (batch, columns) = match counted {
        true => (batch, vec![col(GROUP_VALUE), col(GROUP_COUNT)]),
        false => (batch.project(&[0])?, vec![col(GROUP_VALUE)]),
    };
    debug!(
        groups = batch.num_rows(),
        "grouping answered from the term index"
    );
    let table = MemTable::try_new(batch.schema(), vec![vec![batch]])?;
    let plan = LogicalPlanBuilder::scan(
        TERM_COUNTS_TABLE,
        provider_as_source(Arc::new(table) as Arc<dyn TableProvider>),
        None,
    )?
    .project(as_output(&aggregate.schema, columns))?
    .build()?;
    Ok(Some(plan))
}

/// One `(value, count)` per value of `counts` that `kept` keeps (every one
/// with no filter), cast to the grouping column's `group_type`, and one for
/// the null group when `nulls` rows are null; why not, when one does not fit
/// or does not compare with the filter.
fn group_rows(
    counts: &Counts,
    nulls: u64,
    group_type: &DataType,
    kept: Option<&RangeFilter>,
) -> Result<Vec<(ScalarValue, i64)>, &'static str> {
    let mut rows = Vec::with_capacity(counts.len() + 1);
    for (value, count) in counts.iter() {
        if let Some(range) = kept {
            match value_matches_range(value, range) {
                Some(true) => {}
                Some(false) => continue,
                None => return Err("a value does not compare with the filter"),
            }
        }
        let count = i64::try_from(count).map_err(|_| "a count overflows")?;
        let value = value
            .cast_to(group_type)
            .map_err(|_| "a value does not cast to the column's type")?;
        rows.push((value, count));
    }
    if nulls > 0 {
        let (Ok(nulls), Ok(null)) = (i64::try_from(nulls), ScalarValue::try_from(group_type))
        else {
            return Err("the null group does not fit");
        };
        rows.push((null, nulls));
    }
    Ok(rows)
}

/// A scan of `rows`, the groups answered from statistics, as one batch of
/// `schema`: the group's value, then its count. A batch in a memory table,
/// not a `VALUES` list of literals: the optimizer rewrites every expression
/// of a plan on each of its passes, so a column of a thousand values as
/// literals cost several milliseconds a statement, more than scanning a
/// small table's rows.
fn groups_plan(rows: Vec<(ScalarValue, i64)>, schema: SchemaRef) -> DfResult<LogicalPlan> {
    let (values, counts): (Vec<ScalarValue>, Vec<i64>) = rows.into_iter().unzip();
    let values = if values.is_empty() {
        new_empty_array(schema.field(0).data_type())
    } else {
        ScalarValue::iter_to_array(values)?
    };
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![values, Arc::new(Int64Array::from(counts)) as ArrayRef],
    )?;
    let table = MemTable::try_new(schema, vec![vec![batch]])?;
    LogicalPlanBuilder::scan(
        STATISTICS_GROUPS_TABLE,
        provider_as_source(Arc::new(table) as Arc<dyn TableProvider>),
        None,
    )?
    .build()
}

/// The relation [`groups_plan`] scans.
pub(crate) const STATISTICS_GROUPS_TABLE: &str = "__statistics_groups";

/// Whether an `EXPLAIN`'s text reads a table: a `TableScan` of any relation
/// but the groups answered from statistics ([`groups_plan`]), which hold no
/// row of the table.
#[cfg(test)]
pub(crate) fn reads_a_table(explained: &str) -> bool {
    explained
        .lines()
        .any(|line| line.contains("TableScan") && !line.contains(STATISTICS_GROUPS_TABLE))
}

/// The grouped count over the `restricted` scan of `scan`'s superfiles,
/// added up by value with the `rows` answered from statistics, and named
/// as `aggregate`'s output.
fn union_with_scanned_groups(
    aggregate: &Aggregate,
    scan: &TableScan,
    restricted: SupertableProvider,
    group_column: &Column,
    filter: Option<Expr>,
    rows: Vec<(ScalarValue, i64)>,
) -> DfResult<LogicalPlan> {
    let mut scanned = LogicalPlanBuilder::scan(
        scan.table_name.clone(),
        provider_as_source(Arc::new(restricted) as Arc<dyn TableProvider>),
        None,
    )?;
    if let Some(filter) = filter {
        scanned = scanned.filter(filter)?;
    }
    let scanned = scanned
        .aggregate(
            vec![Expr::Column(group_column.clone()).alias(GROUP_VALUE)],
            vec![count(lit(1i64)).alias(GROUP_COUNT)],
        )?
        .build()?;
    // The groups from statistics take the scanned groups' schema, so the
    // union, and the sum over it, keep the grouping column's nullability.
    let groups = if rows.is_empty() {
        LogicalPlanBuilder::from(scanned)
    } else {
        let schema = Arc::new(Schema::new(
            scanned
                .schema()
                .fields()
                .iter()
                .map(|field| field.as_ref().clone())
                .collect::<Vec<_>>(),
        ));
        // A union is named by its first input.
        let answered = groups_plan(rows, schema)?;
        LogicalPlanBuilder::from(scanned).union(answered)?
    };
    // A group's sum is never null: a group has at least one row. The
    // coalesce says so, keeping the count as non-null as `COUNT(*)`.
    let summed = groups.aggregate(
        vec![col(GROUP_VALUE)],
        vec![sum(col(GROUP_COUNT)).alias(GROUP_COUNT)],
    )?;
    summed
        .project(as_output(
            &aggregate.schema,
            vec![
                col(GROUP_VALUE),
                coalesce(vec![col(GROUP_COUNT), lit(0i64)]),
            ],
        ))?
        .build()
}

/// The grouped count's value and count, between its own nodes.
const GROUP_VALUE: &str = "__group_value";
const GROUP_COUNT: &str = "__group_count";

/// `exprs`, one per field of `schema`, each named as that field and under its
/// qualifier, so the plan they top has exactly `schema`.
fn as_output(schema: &DFSchema, exprs: Vec<Expr>) -> Vec<Expr> {
    exprs
        .into_iter()
        .zip(schema.iter())
        .map(|(expr, (qualifier, field))| expr.alias_qualified(qualifier.cloned(), field.name()))
        .collect()
}

/// How a column's value counts answer one statement: the superfiles whose
/// statistics, corrected for their deleted rows, describe their live rows,
/// and the rows among them holding no value; the rest are scanned.
struct CountsSplit {
    id: FieldId,
    split: Split,
    /// What each answered superfile's deleted rows take off its stored
    /// counts, in the order of `split.answered`.
    changes: Vec<CountsChange>,
    /// The answered superfiles' live null rows; 0 unless they were counted.
    nulls: u64,
}

/// Split the superfiles for counting `column` by value from statistics: one
/// whose deleted rows' values are not known, or (with `count_nulls`) whose
/// live null rows are not, is scanned, and the deleted rows whose
/// statistics would tell are added to `requests`. `None`, logged, when the
/// counts can't answer at all: a segment-restricted provider (the rewrite's
/// own residual), a manifest not fully loaded, a column mid-retype, or no
/// superfile answered.
fn split_value_counts(
    provider: &SupertableProvider,
    column: &str,
    count_nulls: bool,
    shape: &'static str,
    requests: &mut StatsRequests,
) -> Option<CountsSplit> {
    let split = Split::new(shape, requests.quiet);
    if provider.is_segment_restricted() {
        return None;
    }
    let manifest = provider.manifest();
    let Some(superfiles) = manifest.complete_flat_superfiles() else {
        split.decline("the manifest is not fully loaded");
        return None;
    };
    if !counts_describe_column(manifest, column, superfiles) {
        split.decline("the column's statistics are of another type");
        return None;
    }
    let stats_column = StatsColumn::new(manifest, column)?;
    let data_type = stats_column.data_type.clone()?;
    let id = stats_column.id;
    // The null counts and value counts are read in place; their groups are
    // read and decoded off the runtime's queue first, as a scan's are.
    warm_section_groups_blocking(superfiles, &[id]);
    let mut counts_split = CountsSplit {
        id,
        split,
        changes: Vec::new(),
        nulls: 0,
    };
    // A part's groups at a time: the warm-up holds none.
    let mut walk = SectionWalkHold::default();
    for entry in superfiles {
        walk.enter(entry, &[id]);
        let Ok(deleted) = provider.deleted_rows(entry.superfile_id, Instant::now()) else {
            counts_split.split.scan(ScanReason::DeletesUnknown, entry);
            continue;
        };
        let live = live_column(provider, entry, id, &data_type, &deleted);
        let answer = live.counts_change().and_then(|change| match count_nulls {
            true => live.live_nulls().map(|nulls| (change, nulls)),
            false => Ok((change, 0)),
        });
        match answer {
            Ok((change, nulls)) => {
                let Some(total) = counts_split.nulls.checked_add(nulls) else {
                    counts_split.split.decline("the null count overflows");
                    return None;
                };
                counts_split.nulls = total;
                counts_split.changes.push(change);
                counts_split.split.answer_past(entry, !deleted.is_empty());
            }
            Err(why) => {
                counts_split.split.scan(scan_reason(why, &deleted), entry);
                if why == Unknown::Unread {
                    requests.list.push(DeletedRowStatsRequest {
                        entry: Arc::clone(entry),
                        deleted,
                        columns: [stats_column.requests()].into_iter().collect(),
                    });
                }
            }
        }
    }
    if counts_split.split.answered.is_empty() && counts_split.split.scans_any() {
        counts_split
            .split
            .decline("no superfile is answerable from statistics");
        return None;
    }
    Some(counts_split)
}

/// A column's value counts over the superfiles a [`CountsSplit`] answers.
enum Counts {
    /// Every superfile's, none with deletes: the table's own counts.
    Table(Arc<ScalarValueCounts>),
    /// Some of them, or some with deletes.
    Answered(HashMap<ScalarValue, u64>),
}

impl Counts {
    fn len(&self) -> usize {
        match self {
            Self::Table(counts) => counts.entries().len(),
            Self::Answered(counts) => counts.len(),
        }
    }

    fn iter(&self) -> Box<dyn Iterator<Item = (&ScalarValue, u64)> + '_> {
        match self {
            Self::Table(counts) => Box::new(counts.entries().iter().map(|(v, n)| (v, *n))),
            Self::Answered(counts) => Box::new(counts.iter().map(|(v, n)| (v, *n))),
        }
    }
}

/// `column`'s live value counts over the superfiles `counts_split`
/// answers: the table's carried counts less the scanned superfiles' own,
/// or, where those can't be taken off (a scanned superfile holding more
/// distinct values than it counts), the answered superfiles' counts added
/// up; then less what each answered superfile's deleted rows held. `None`
/// when the answered superfiles' values are not all counted.
fn answered_counts(
    provider: &SupertableProvider,
    column: &str,
    counts_split: &CountsSplit,
) -> Option<Counts> {
    let total = provider.exact_value_counts(column);
    let CountsSplit {
        id, split, changes, ..
    } = counts_split;
    let unchanged = changes.iter().all(|c| *c == CountsChange::Unchanged);
    if !split.scans_any() && unchanged {
        return total.map(Counts::Table);
    }
    let mut counts = total
        .and_then(|total| counts_without(&total, &split.scanned, *id))
        .or_else(|| counts_of(&split.answered, *id))?;
    // A part's statistics groups at a time (see `SectionWalkHold`), read only
    // where a superfile's whole table comes off.
    let mut walk = SectionWalkHold::default();
    for (entry, change) in split.answered.iter().zip(changes) {
        match change {
            CountsChange::Unchanged => {}
            CountsChange::All => {
                walk.enter(entry, &[*id]);
                let stored = entry.scalar_stats.column(*id)?.value_counts()?;
                counts = take_off(counts, stored.entries().iter().map(|(v, n)| (v, *n)))?;
            }
            CountsChange::Less(less) => {
                counts = take_off(counts, less.iter().map(|(v, n)| (v, *n)))?;
            }
        }
    }
    Some(Counts::Answered(counts))
}

/// `column`'s live rows by value, and the rows holding no value, when the
/// manifest's statistics, corrected for each superfile's deleted rows from
/// what the table has read of them, describe every superfile's live rows
/// (see [`split_value_counts`]); `None` otherwise.
pub(crate) fn value_counts_from_statistics(
    provider: &SupertableProvider,
    column: &str,
) -> Option<(Vec<(ScalarValue, u64)>, u64)> {
    let provider = &provider.reading_tombstones_once();
    let counts_split = split_value_counts(
        provider,
        column,
        true,
        "value_counts",
        &mut StatsRequests::logged(),
    )?;
    if counts_split.split.scans_any() {
        return None;
    }
    let counts = answered_counts(provider, column, &counts_split)?;
    let values = counts.iter().map(|(v, n)| (v.clone(), n)).collect();
    Some((values, counts_split.nulls))
}

/// What the statistics must give to sum a `keyword` column's term counts:
/// the superfiles holding a live value, the values their deleted rows held
/// (term counts include them, so they are subtracted), and the live nulls.
pub(crate) struct TermCountInputs {
    pub(crate) files: Vec<Arc<SuperfileEntry>>,
    pub(crate) deleted: Vec<(ScalarValue, u64)>,
    pub(crate) nulls: u64,
    /// How many rows of each superfile were deleted when they were counted.
    pub(crate) deleted_rows: Vec<(Uuid, u64)>,
}

/// [`TermCountInputs`] for `column`, reading the deleted rows' statistics
/// where needed, as [`non_null_count`] does. `None` when one is
/// not known exactly (a manifest not fully loaded, a column mid-retype,
/// deleted rows too many to read or holding too many values), or when a
/// superfile's index of the column does not hold one term per value.
pub(crate) async fn term_count_inputs(
    provider: &SupertableProvider,
    state: &SessionState,
    column: &str,
) -> Option<TermCountInputs> {
    let manifest = provider.manifest();
    let superfiles = manifest.complete_flat_superfiles()?;
    if !counts_describe_column(manifest, column, superfiles) {
        return None;
    }
    let stats_column = StatsColumn::new(manifest, column)?;
    warm_section_groups(superfiles, &[stats_column.id]).await;
    let mut requests = Vec::new();
    let mut inputs = term_count_pass(provider, superfiles, &stats_column, &mut requests)?;
    if !requests.is_empty() {
        read_requested(
            provider,
            state,
            provider.deleted_stats(),
            mem::take(&mut requests),
        )
        .await;
        inputs = term_count_pass(provider, superfiles, &stats_column, &mut requests)?;
    }
    requests.is_empty().then_some(inputs)
}

/// Whether reading `column`'s live value counts from its term counts costs
/// less than scanning and grouping its rows (see [`term_counts_pay`]): what
/// `value_counts` and the covered-aggregate rewrite each ask before taking
/// the term path. `false` when the manifest is not fully loaded or does not
/// know the column.
pub(crate) fn term_counts_worth_reading(manifest: &ManifestSnapshot, column: &str) -> bool {
    let Some(superfiles) = manifest.complete_flat_superfiles() else {
        return false;
    };
    let Some(id) = manifest.field_id(column) else {
        return false;
    };
    let pays = term_counts_pay(superfiles, id);
    if !pays {
        debug!(column, "term counts not read: too few rows per value");
    }
    pays
}

/// Whether summing `id`'s term counts over `superfiles` costs less than
/// scanning and grouping their rows: whether the rows are at least
/// [`TERM_COUNTS_MIN_ROWS_PER_TERM`] times the terms the sum walks. The sum
/// walks one entry per term and superfile, so the terms are each
/// superfile's distinct terms added up, as its summary records them; a
/// value held in several superfiles counts once in each, as it is walked.
/// `false` when a superfile holding values records no term count.
///
/// The rows are each superfile's `n_docs`, which include its deleted rows
/// and the rows of superfiles that lack the column. On a table that is
/// mostly deleted this can choose the term counts when scanning the few
/// live rows would cost less; the answer is exact either way.
fn term_counts_pay(superfiles: &[Arc<SuperfileEntry>], id: FieldId) -> bool {
    let mut rows: u64 = 0;
    let mut terms: u64 = 0;
    for entry in superfiles {
        rows = rows.saturating_add(entry.n_docs);
        if file_lacks_column(entry, id) {
            continue;
        }
        let Some(summary) = entry.fts_summary.get(&id) else {
            return false;
        };
        let holds_values = summary
            .length_stats
            .is_some_and(|lengths| lengths.n_scored_docs > 0);
        if holds_values && summary.n_terms_distinct == 0 {
            return false;
        }
        terms = terms.saturating_add(summary.n_terms_distinct);
    }
    rows >= terms.saturating_mul(TERM_COUNTS_MIN_ROWS_PER_TERM)
}

/// One pass of [`term_count_inputs`]: a superfile whose deleted rows'
/// statistics are not read yet is added to `requests` instead.
fn term_count_pass(
    provider: &SupertableProvider,
    superfiles: &[Arc<SuperfileEntry>],
    column: &StatsColumn,
    requests: &mut Vec<DeletedRowStatsRequest>,
) -> Option<TermCountInputs> {
    let data_type = column.data_type.as_ref()?;
    let mut inputs = TermCountInputs {
        files: Vec::new(),
        deleted: Vec::new(),
        nulls: 0,
        deleted_rows: Vec::with_capacity(superfiles.len()),
    };
    // A part's statistics groups at a time (see `SectionWalkHold`).
    let mut walk = SectionWalkHold::default();
    for entry in superfiles {
        walk.enter(entry, &[column.id]);
        let deleted = provider
            .deleted_rows(entry.superfile_id, Instant::now())
            .ok()?;
        inputs
            .deleted_rows
            .push((entry.superfile_id, deleted.len()));
        // No live row: no value and no null, and no deleted rows to read.
        if deleted.len() >= entry.n_docs {
            continue;
        }
        let live = live_column(provider, entry, column.id, data_type, &deleted);
        let answer = live
            .live_nulls()
            .and_then(|nulls| Ok((nulls, live.deleted_counts()?)));
        let (nulls, deleted_counts) = match answer {
            Ok(answer) => answer,
            Err(Unknown::Unread) => {
                requests.push(DeletedRowStatsRequest {
                    entry: Arc::clone(entry),
                    deleted,
                    columns: [column.requests()].into_iter().collect(),
                });
                continue;
            }
            Err(Unknown::Scan) => return None,
        };
        inputs.nulls = inputs.nulls.checked_add(nulls)?;
        if file_lacks_column(entry, column.id) {
            continue;
        }
        // Every document with a token has exactly one: the file's index
        // holds one term per value.
        let lengths = entry.fts_summary.get(&column.id)?.length_stats?;
        if lengths.total_tokens != lengths.n_scored_docs {
            return None;
        }
        inputs.deleted.extend(deleted_counts);
        inputs.files.push(Arc::clone(entry));
    }
    Some(inputs)
}

fn count_range_from_value_counts<'a>(
    value_counts: impl Iterator<Item = (&'a ScalarValue, u64)>,
    range: &RangeFilter,
) -> Option<i64> {
    let mut total = 0u64;
    for (value, count) in value_counts {
        if value_matches_range(value, range)? {
            total = total.checked_add(count)?;
        }
    }
    i64::try_from(total).ok()
}

fn value_matches_range(value: &ScalarValue, range: &RangeFilter) -> Option<bool> {
    if let Some(lo) = &range.lo {
        let bound = lo.value.cast_to(&value.data_type()).ok()?;
        let ordering = compare_as_sql(value, &bound)?;
        if ordering == Ordering::Less || (ordering == Ordering::Equal && !lo.inclusive) {
            return Some(false);
        }
    }
    if let Some(hi) = &range.hi {
        let bound = hi.value.cast_to(&value.data_type()).ok()?;
        let ordering = compare_as_sql(value, &bound)?;
        if ordering == Ordering::Greater || (ordering == Ordering::Equal && !hi.inclusive) {
            return Some(false);
        }
    }
    let equals = |literal: &ScalarValue| -> Option<bool> {
        let literal = literal.cast_to(&value.data_type()).ok()?;
        Some(value.partial_cmp(&literal)? == Ordering::Equal)
    };
    for excluded in &range.excluded {
        if equals(excluded)? {
            return Some(false);
        }
    }
    let Some(listed) = &range.listed else {
        return Some(true);
    };
    for listed in listed {
        if equals(listed)? {
            return Some(true);
        }
    }
    Some(false)
}

/// Each aggregate's contribution from the superfiles answered from
/// statistics.
enum Partial {
    Count(i64),
    /// The sum; `None` when no answered row holds a value.
    Sum(Option<ScalarValue>),
    /// The bound; `None` when no answered row holds a value.
    Bound(Option<ScalarValue>),
    /// The sum and count of the values; `None` when there are none.
    Avg(Option<(ScalarValue, i64)>),
}

/// A zero literal of the same type as `value`, for `coalesce` over an
/// empty residual SUM. `Err` only for types `column_sum` never emits.
fn typed_zero(value: &ScalarValue) -> DfResult<ScalarValue> {
    match value {
        ScalarValue::Int64(_) => Ok(ScalarValue::Int64(Some(0))),
        ScalarValue::UInt64(_) => Ok(ScalarValue::UInt64(Some(0))),
        ScalarValue::Float64(_) => Ok(ScalarValue::Float64(Some(0.0))),
        other => Err(DataFusionError::Internal(format!(
            "covered_agg: unexpected sum type {other:?}"
        ))),
    }
}

/// The scan under a range count: `predicate`'s rows, counted from each
/// superfile's range index and emitted as rows with no columns.
fn counting_scan(
    provider: &SupertableProvider,
    scan: &TableScan,
    counted: CountedRange,
    predicate: &Expr,
) -> DfResult<LogicalPlan> {
    let counting = Arc::new(provider.counting(counted));
    let filters = split_conjunction(predicate).into_iter().cloned().collect();
    LogicalPlanBuilder::table_scan(
        TableScanBuilder::new(
            scan.table_name.clone(),
            provider_as_source(counting as Arc<dyn TableProvider>),
        )
        .with_projection(Some(Vec::new()))
        .with_filters(filters)
        .build()?,
    )?
    .build()
}

/// A bucketed range aggregation in one statement — `COUNT(*) FILTER
/// (WHERE r)` for several ranges `r`, ungrouped — counted from the range
/// index. A bucket's rows are those of the `WHERE` and its own filter
/// together, so each is one range count over that conjunction; one
/// [`RangeCounts`](super::range_counts::RangeCounts) scan counts them all,
/// as one row, under the aggregate's own names. Buckets may overlap, as a
/// range aggregation's may: each is counted on its own. An unfiltered
/// `COUNT(*)` beside them with no `WHERE` (the request's total) is the
/// table's live rows, counted in the same scan.
///
/// Declines (the scan answers) unless every output is a `COUNT(*)` and at
/// least one carries a filter, and every bucket's rows are one interval on
/// one range-indexed column.
fn rewrite_bucketed_range_counts(agg: &Aggregate) -> DfResult<Option<LogicalPlan>> {
    let Some(buckets) = bucket_counts(&agg.aggr_expr) else {
        return Ok(None);
    };
    if buckets.iter().all(|(_, filter)| filter.is_none()) {
        return Ok(None);
    }
    let (outer, scan) = match peel_input(agg.input.as_ref()) {
        Some((predicate, scan)) => (Some(predicate), scan),
        None => match peel_unfiltered_scan(agg.input.as_ref()) {
            Some(scan) => (None, scan),
            None => return Ok(None),
        },
    };
    let Some(provider) = provider_of(scan) else {
        return Ok(None);
    };

    let mut ranges = Vec::with_capacity(buckets.len());
    for (i, (_, filter)) in buckets.into_iter().enumerate() {
        let predicate = match (outer.clone(), filter) {
            (Some(outer), Some(filter)) => outer.and(filter),
            (Some(predicate), None) | (None, Some(predicate)) => predicate,
            (None, None) => {
                ranges.push(RangeBucket {
                    name: bucket_name(i),
                    range: None,
                    filters: Vec::new(),
                });
                continue;
            }
        };
        let Some(range) = provider.counted_range(&predicate) else {
            return Ok(None);
        };
        ranges.push(RangeBucket {
            name: bucket_name(i),
            range: Some(range),
            filters: split_conjunction(&predicate).into_iter().cloned().collect(),
        });
    }

    let counts = Arc::new(provider.range_counts(ranges));
    let joined = LogicalPlanBuilder::scan(
        scan.table_name.clone(),
        provider_as_source(counts as Arc<dyn TableProvider>),
        None,
    )?;
    let names = agg
        .schema
        .fields()
        .iter()
        .enumerate()
        .map(|(i, field)| ident(bucket_name(i)).alias(field.name().clone()));
    Ok(Some(joined.project(names)?.build()?))
}

/// A lone `COUNT(*) FILTER (WHERE p)`, ungrouped, as `COUNT(*)` over the rows
/// `p` keeps, under the aggregate's own name. The two count the same rows,
/// and the second is a filter the scan can take: the index and the
/// statistics then answer it as they answer `COUNT(*) WHERE p`, where an
/// aggregate's own filter is checked on every row the scan reads. A count
/// the range index answers bucket by bucket is
/// [`rewrite_bucketed_range_counts`]'s, which runs first.
///
/// Declines unless the aggregate has exactly one output, a `COUNT(*)` with
/// a filter.
fn rewrite_one_filtered_count(agg: &Aggregate) -> DfResult<Option<LogicalPlan>> {
    let Some(mut buckets) = bucket_counts(&agg.aggr_expr) else {
        return Ok(None);
    };
    let (Some((count, Some(filter))), true) = (buckets.pop(), buckets.is_empty()) else {
        return Ok(None);
    };
    let name = agg.schema.field(0).name().clone();
    let plan = LogicalPlanBuilder::from(agg.input.as_ref().clone())
        .filter(filter)?
        .aggregate(Vec::<Expr>::new(), vec![count.alias(name)])?
        .build()?;
    Ok(Some(plan))
}

/// The name a bucket's count carries until the bucketed rewrite's final
/// projection gives it the aggregate's own.
fn bucket_name(bucket: usize) -> String {
    format!("__range_bucket_{bucket}")
}

/// Each output as a `COUNT(*)` without its filter, beside the filter;
/// `None` if any output is not a `COUNT(*)` or is DISTINCT or ordered.
fn bucket_counts(exprs: &[Expr]) -> Option<Vec<(Expr, Option<Expr>)>> {
    exprs
        .iter()
        .map(|expr| {
            let inner = unaliased(expr);
            let Expr::AggregateFunction(agg) = inner else {
                return None;
            };
            let params = &agg.params;
            if params.distinct
                || !params.order_by.is_empty()
                || !counts_rows(agg.func.name(), &params.args)
            {
                return None;
            }
            let mut unfiltered = agg.clone();
            let filter = unfiltered.params.filter.take().map(|filter| *filter);
            Some((Expr::AggregateFunction(unfiltered), filter))
        })
        .collect()
}

/// Whether an aggregate named `name` over `args` counts rows: `COUNT(*)`,
/// or `COUNT` of a non-null literal.
fn counts_rows(name: &str, args: &[Expr]) -> bool {
    match (name, args) {
        ("count", []) => true,
        ("count", [Expr::Literal(value, _)]) => !value.is_null(),
        _ => false,
    }
}

/// `expr` under every alias it carries. A plan built through the DataFrame
/// API names an aggregate as it is made (`count_all()` is `COUNT(*)` named
/// so) and again as it is selected, and is only flattened once analyzed.
fn unaliased(mut expr: &Expr) -> &Expr {
    while let Expr::Alias(alias) = expr {
        expr = alias.expr.as_ref();
    }
    expr
}

/// Parse the aggregate outputs; `None` if any is unsupported.
fn parse_aggregates(exprs: &[Expr], schema: &DFSchema) -> Option<Vec<AggKind>> {
    let mut kinds = Vec::with_capacity(exprs.len());
    for expr in exprs {
        // Outputs may carry an alias wrapper, or several.
        let inner = unaliased(expr);
        let Expr::AggregateFunction(agg) = inner else {
            return None;
        };
        let params = &agg.params;
        if params.distinct || params.filter.is_some() || !params.order_by.is_empty() {
            return None;
        }
        let kind = match (agg.func.name(), params.args.as_slice()) {
            (name, args) if counts_rows(name, args) => AggKind::CountStar,
            // A lossless cast keeps every value and every null: `COUNT` of it
            // is `COUNT` of the column, `SUM` of it the column's sum.
            ("count", [arg]) => AggKind::Count(widened_column(arg, schema)?.0.name.clone()),
            ("sum", [arg]) => {
                let (column, widened) = widened_column(arg, schema)?;
                AggKind::Sum(column.name.clone(), widened.cloned())
            }
            ("min", [Expr::Column(c)]) => AggKind::Min(c.name.clone()),
            ("max", [Expr::Column(c)]) => AggKind::Max(c.name.clone()),
            // AVG's int arguments arrive wrapped in a coercion cast to
            // Float64; peeling it is safe here (and only here) because
            // the residual partial re-applies the cast explicitly and the
            // combiner works in Float64 throughout — no coercion pass runs
            // after an optimizer rule, so every expression this rewrite
            // emits must arrive fully typed.
            ("avg", [arg]) => AggKind::Avg(avg_column(arg)?),
            _ => return None,
        };
        kinds.push(kind);
    }
    Some(kinds)
}

/// The column an aggregate's argument reads, and the lossless cast over it
/// when there is one: a bare column, or a column of `schema` under a cast
/// to the widest type of its own kind ([`widens`]). `None` for anything
/// else.
fn widened_column<'a>(
    arg: &'a Expr,
    schema: &DFSchema,
) -> Option<(&'a Column, Option<&'a DataType>)> {
    match unaliased(arg) {
        Expr::Column(column) => Some((column, None)),
        Expr::Cast(cast) => {
            let Expr::Column(column) = unaliased(&cast.expr) else {
                return None;
            };
            let (_, field) = schema.qualified_field_from_column(column).ok()?;
            let to = cast.field.data_type();
            widens(field.data_type(), to).then_some((column, Some(to)))
        }
        _ => None,
    }
}

/// Whether a cast from `from` to `to` keeps every value as it is and adds
/// none: a signed integer to `Int64`, an unsigned one to `UInt64`, a float
/// to `Float64`. Within one kind the column's sum is the sum of the cast
/// values, in the type the statistics keep it in.
fn widens(from: &DataType, to: &DataType) -> bool {
    match to {
        DataType::Int64 => matches!(
            from,
            DataType::Int8 | DataType::Int16 | DataType::Int32 | DataType::Int64
        ),
        DataType::UInt64 => matches!(
            from,
            DataType::UInt8 | DataType::UInt16 | DataType::UInt32 | DataType::UInt64
        ),
        DataType::Float64 => matches!(from, DataType::Float32 | DataType::Float64),
        _ => false,
    }
}

/// AVG's argument: a bare column, or a column under the planner's
/// numeric-coercion cast (`AVG(int_col)` plans as
/// `avg(CAST(int_col AS Float64))`).
fn avg_column(arg: &Expr) -> Option<String> {
    match unaliased(arg) {
        Expr::Column(c) => Some(c.name.clone()),
        // The cast `AVG` puts over an integer column, and no other: an
        // average over a decimal cast is a decimal, which the statistics'
        // `Float64` answer is not.
        Expr::Cast(cast) if cast.field.data_type() == &DataType::Float64 => {
            match unaliased(&cast.expr) {
                Expr::Column(c) => Some(c.name.clone()),
                _ => None,
            }
        }
        _ => None,
    }
}

/// Peel `Aggregate`'s input down to `(predicate, scan)`: a `Filter`
/// directly over a `TableScan`, optionally with a pure-column
/// `Projection` above the filter. `None` for any other shape.
fn peel_input(input: &LogicalPlan) -> Option<(Expr, &TableScan)> {
    let mut node = input;
    if let LogicalPlan::Projection(projection) = node {
        if !projection.expr.iter().all(|e| matches!(e, Expr::Column(_))) {
            return None;
        }
        node = projection.input.as_ref();
    }
    let LogicalPlan::Filter(Filter {
        predicate, input, ..
    }) = node
    else {
        return None;
    };
    let LogicalPlan::TableScan(scan) = input.as_ref() else {
        return None;
    };
    Some((predicate.clone(), scan))
}

/// A table scan that applies its own filters, each a flag tested on its own
/// ([`flag_shape`]), with nothing left above it: the shape a flag filter
/// takes once the provider pushes it down exact, so the planner leaves no
/// `Filter`. The provider pushes a flag filter down inexact today, so it
/// keeps its `Filter` and comes through [`peel_input`] instead. The filters
/// are still what the flag's statistics count, so their conjunction is
/// returned beside the scan; a residual scan applies it again as a filter.
/// `None` for a scan with no filters or with any other kind.
fn peel_flag_scan(input: &LogicalPlan) -> Option<(Expr, &TableScan)> {
    let scan = peel_unfiltered_scan(input)?;
    if !scan
        .filters
        .iter()
        .all(|filter| flag_shape(filter).is_some())
    {
        return None;
    }
    Some((conjunction(scan.filters.iter().cloned())?, scan))
}

/// Peel an unfiltered aggregate input down to its table scan, looking through
/// the same pure-column projection admitted by [`peel_input`].
fn peel_unfiltered_scan(input: &LogicalPlan) -> Option<&TableScan> {
    let mut node = input;
    if let LogicalPlan::Projection(projection) = node {
        if !projection
            .expr
            .iter()
            .all(|expr| matches!(expr, Expr::Column(_)))
        {
            return None;
        }
        node = projection.input.as_ref();
    }
    match node {
        LogicalPlan::TableScan(scan) => Some(scan),
        _ => None,
    }
}

/// Peel a grouped count's input down to its table scan when its one filter is
/// `column IS NOT NULL` on the grouping column, looking through the same
/// pure-column projection [`peel_input`] admits. `None` for any other filter.
fn peel_not_null_filter<'a>(input: &'a LogicalPlan, column: &str) -> Option<&'a TableScan> {
    let (predicate, scan) = peel_input(input)?;
    (not_null_column(&predicate) == Some(column)).then_some(scan)
}

/// The provider behind a scan, when it is ours, not this rule's own
/// residual scan (which is never rewritten again), and the scan carries no
/// filter the provider answers exactly.
///
/// A filter the index answers or narrows makes the scan return fewer rows
/// than its statistics describe, and an exact one leaves no `Filter` node
/// above the scan, so the scan looks unfiltered while its rows are only the
/// filter's. Every rewrite here answers from statistics that
/// describe whole segments, so each would count rows the filter excludes;
/// refusing the provider leaves the plan to the scan, which is exact. A
/// counting provider (this rule's own range count) is refused for the same
/// reason.
fn provider_of(scan: &TableScan) -> Option<&SupertableProvider> {
    provider_beside_filters(scan).filter(|provider| !provider.has_exact_filter(&scan.filters))
}

/// [`provider_of`] without its refusal of a scan's exact filters, for a
/// rewrite that answers those filters itself ([`peel_flag_scan`]).
fn provider_beside_filters(scan: &TableScan) -> Option<&SupertableProvider> {
    // DataFusion 54 dropped `as_any` for an `Any` supertrait; downcast through
    // its provided `downcast_ref` (auto-derefs the `Arc`).
    let source = scan.source.downcast_ref::<DefaultTableSource>()?;
    let provider = source.table_provider.downcast_ref::<SupertableProvider>()?;
    (!provider.is_segment_restricted() && !provider.is_counting()).then_some(provider)
}

/// Strictly extract a single-column filter from the predicate: a
/// conjunction whose every leaf is `col <op> literal` (or `literal
/// <op> col`) over ONE shared column, ops in `> >= < <= = <>` /
/// `BETWEEN`, a column tested on its own ([`flag_shape`]: `= true` or
/// `= false`), or one list of the column's values ([`listed_values`]), or
/// `NOT IN` of literals. Any other leaf → `None` (the rewrite must see the
/// whole predicate or nothing).
fn extract_range(predicate: &Expr) -> Option<RangeFilter> {
    let mut leaves: Vec<(String, Operator, ScalarValue)> = Vec::new();
    let mut listed: Option<(String, Vec<ScalarValue>)> = None;
    let mut excluded: Vec<(String, Vec<ScalarValue>)> = Vec::new();
    for conjunct in split_conjunction(predicate) {
        if let Some((column, values, negated)) = listed_values(conjunct) {
            match negated {
                true => excluded.push((column, values)),
                // Two lists keep the values both list: not worth the edge
                // cases; decline.
                false if listed.is_some() => return None,
                false => listed = Some((column, values)),
            }
            continue;
        }
        collect_range_leaves(conjunct, &mut leaves)?;
    }
    let mut range: Option<RangeFilter> = listed.map(|(column, values)| RangeFilter {
        column,
        lo: None,
        hi: None,
        excluded: Vec::new(),
        listed: Some(values),
    });
    let excluded_leaves = excluded.into_iter().flat_map(|(column, values)| {
        values
            .into_iter()
            .map(move |v| (column.clone(), Operator::NotEq, v))
    });
    for (column, op, value) in leaves.into_iter().chain(excluded_leaves) {
        let entry = range.get_or_insert_with(|| RangeFilter {
            column: column.clone(),
            lo: None,
            hi: None,
            excluded: Vec::new(),
            listed: None,
        });
        if entry.column != column {
            return None;
        }
        let (slot, inclusive) = match op {
            Operator::Gt => (&mut entry.lo, false),
            Operator::GtEq => (&mut entry.lo, true),
            Operator::Lt => (&mut entry.hi, false),
            Operator::LtEq => (&mut entry.hi, true),
            Operator::NotEq => {
                entry.excluded.push(value);
                continue;
            }
            Operator::Eq => {
                // Equality = both bounds inclusive. Two different Eq
                // literals would be an always-false predicate — decline
                // rather than reason about it.
                if entry.lo.is_some() || entry.hi.is_some() {
                    return None;
                }
                entry.lo = Some(Bound {
                    value: value.clone(),
                    inclusive: true,
                });
                entry.hi = Some(Bound {
                    value,
                    inclusive: true,
                });
                continue;
            }
            _ => return None,
        };
        if slot.is_some() {
            // Duplicate bound on one side: tightest-wins logic isn't
            // worth the edge cases; decline.
            return None;
        }
        *slot = Some(Bound { value, inclusive });
    }
    let range = range?;
    // Value counts keep `0.0` and `-0.0` apart, as two values, where SQL's
    // `=` takes them as one: a rejected or listed float would count one zero
    // and not the other. The scan answers those.
    let float = |value: &ScalarValue| {
        matches!(
            value,
            ScalarValue::Float16(_) | ScalarValue::Float32(_) | ScalarValue::Float64(_)
        )
    };
    if range.excluded.iter().any(float) || range.listed.iter().flatten().any(float) {
        return None;
    }
    (range.lo.is_some()
        || range.hi.is_some()
        || !range.excluded.is_empty()
        || range.listed.is_some())
    .then_some(range)
}

/// The column and the values a list of them names, and whether the list is
/// negated: `column [NOT] IN (literals)`, or an `OR` of equalities of one
/// column to literals, the shape the planner lowers a short `IN` list to.
/// `None` for anything else, a lone equality (a range leaf) and a list
/// holding a null (`NOT IN` with a null keeps no row) included.
fn listed_values(expr: &Expr) -> Option<(String, Vec<ScalarValue>, bool)> {
    match expr {
        Expr::InList(in_list) => {
            let Expr::Column(column) = in_list.expr.as_ref() else {
                return None;
            };
            let values = in_list
                .list
                .iter()
                .map(|item| match item {
                    Expr::Literal(value, _) if !value.is_null() => Some(value.clone()),
                    _ => None,
                })
                .collect::<Option<Vec<_>>>()?;
            Some((column.name.clone(), values, in_list.negated))
        }
        Expr::BinaryExpr(binary) if binary.op == Operator::Or => {
            let mut column: Option<String> = None;
            let mut values = Vec::new();
            for leaf in split_binary(expr, Operator::Or) {
                let mut leaves = Vec::new();
                collect_range_leaves(leaf, &mut leaves)?;
                let [(name, Operator::Eq, value)] = leaves.as_slice() else {
                    return None;
                };
                if column.get_or_insert_with(|| name.clone()) != name {
                    return None;
                }
                values.push(value.clone());
            }
            Some((column?, values, false))
        }
        _ => None,
    }
}

fn collect_range_leaves(expr: &Expr, out: &mut Vec<(String, Operator, ScalarValue)>) -> Option<()> {
    // A column tested on its own is the equality it means in a filter
    // (`flag` is `flag = true`, `NOT flag` is `flag = false`), which the
    // planner has already simplified away. Nothing here checks the column is
    // boolean (`COUNT(*) FILTER (WHERE n)` is not cast, and a filter also
    // takes a null or dictionary-of-boolean column); the leaf only classifies
    // files on the column's statistics, which for any other type never
    // compare with a boolean, so such a file is scanned, not counted.
    if let Some((column, value)) = flag_shape(expr) {
        out.push((
            column.name.clone(),
            Operator::Eq,
            ScalarValue::Boolean(Some(value)),
        ));
        return Some(());
    }
    match expr {
        Expr::BinaryExpr(binary) if binary.op == Operator::And => {
            collect_range_leaves(&binary.left, out)?;
            collect_range_leaves(&binary.right, out)
        }
        Expr::BinaryExpr(binary) => {
            let (column, op, value) = match (binary.left.as_ref(), binary.right.as_ref()) {
                (Expr::Column(c), Expr::Literal(v, _)) => (c.name.clone(), binary.op, v.clone()),
                (Expr::Literal(v, _), Expr::Column(c)) => {
                    (c.name.clone(), binary.op.swap()?, v.clone())
                }
                _ => return None,
            };
            if value.is_null() {
                return None;
            }
            out.push((column, op, value));
            Some(())
        }
        Expr::Between(between) if !between.negated => {
            let Expr::Column(c) = between.expr.as_ref() else {
                return None;
            };
            let (Expr::Literal(lo, _), Expr::Literal(hi, _)) =
                (between.low.as_ref(), between.high.as_ref())
            else {
                return None;
            };
            if lo.is_null() || hi.is_null() {
                return None;
            }
            out.push((c.name.clone(), Operator::GtEq, lo.clone()));
            out.push((c.name.clone(), Operator::LtEq, hi.clone()));
            Some(())
        }
        _ => None,
    }
}

/// Classify one segment's `[seg_min, seg_max]` for `range.column`
/// against the range. Missing bounds → `Boundary` (conservative).
///
/// A NULL never matches a range, so a segment whose range column holds
/// nulls (or an unknown number of them) is never covered: its row count,
/// and every other column's statistics, include rows the filter drops.
/// `_id` is never null.
fn classify(
    manifest: &ManifestSnapshot,
    entry: &SuperfileEntry,
    id_column: &str,
    range: &RangeFilter,
) -> Class {
    let (bounds, null_free) = if range.column == id_column {
        (
            Some((
                ScalarValue::Decimal128(Some(entry.id_min), DECIMAL128_PRECISION, DECIMAL128_SCALE),
                ScalarValue::Decimal128(Some(entry.id_max), DECIMAL128_PRECISION, DECIMAL128_SCALE),
            )),
            true,
        )
    } else {
        let stats = manifest
            .field_id(&range.column)
            .and_then(|id| entry.scalar_stats.column(id));
        (
            stats.as_ref().and_then(|stats| {
                let (mn, mx) = stats.min_max_values()?;
                (!mn.is_null() && !mx.is_null()).then_some((mn, mx))
            }),
            stats.is_some_and(|stats| stats.null_count() == Some(0)),
        )
    };
    let Some((seg_min, seg_max)) = bounds else {
        return Class::Boundary;
    };

    // Disjoint: the whole segment sits outside the range.
    if let Some(lo) = &range.lo {
        let cmp = compare_as_sql(&seg_max, &lo.value);
        match (cmp, lo.inclusive) {
            (Some(Ordering::Less), _) => return Class::Disjoint,
            (Some(Ordering::Equal), false) => return Class::Disjoint,
            (None, _) => return Class::Boundary,
            _ => {}
        }
    }
    if let Some(hi) = &range.hi {
        let cmp = compare_as_sql(&seg_min, &hi.value);
        match (cmp, hi.inclusive) {
            (Some(Ordering::Greater), _) => return Class::Disjoint,
            (Some(Ordering::Equal), false) => return Class::Disjoint,
            (None, _) => return Class::Boundary,
            _ => {}
        }
    }

    // Every value listed or rejected against the segment's bounds: inside
    // them (`Some(true)`), outside (`Some(false)`), or incomparable.
    let inside = |value: &ScalarValue| -> Option<bool> {
        Some(
            seg_min.partial_cmp(value)? != Ordering::Greater
                && seg_max.partial_cmp(value)? != Ordering::Less,
        )
    };
    let single = seg_min.partial_cmp(&seg_max) == Some(Ordering::Equal);
    // A listed filter keeps nothing of a segment holding none of its values,
    // and a rejected value nothing of a segment holding only that value.
    if let Some(listed) = &range.listed {
        match listed.iter().map(inside).collect::<Option<Vec<bool>>>() {
            None => return Class::Boundary,
            Some(inside) if !inside.contains(&true) => return Class::Disjoint,
            Some(_) => {}
        }
    }
    let excluded_inside = match range
        .excluded
        .iter()
        .map(inside)
        .collect::<Option<Vec<bool>>>()
    {
        None => return Class::Boundary,
        Some(inside) => inside.contains(&true),
    };
    if single && excluded_inside {
        return Class::Disjoint;
    }
    // Every value of the segment is listed only when it holds one value, a
    // listed one.
    let listed_ok = range.listed.as_ref().is_none_or(|listed| {
        single
            && listed
                .iter()
                .any(|value| seg_min.partial_cmp(value) == Some(Ordering::Equal))
    });

    // Covered: the whole segment sits inside the range.
    let lo_ok = match &range.lo {
        None => true,
        Some(lo) => match (compare_as_sql(&seg_min, &lo.value), lo.inclusive) {
            (Some(Ordering::Greater), _) => true,
            (Some(Ordering::Equal), true) => true,
            (None, _) => return Class::Boundary,
            _ => false,
        },
    };
    let hi_ok = match &range.hi {
        None => true,
        Some(hi) => match (compare_as_sql(&seg_max, &hi.value), hi.inclusive) {
            (Some(Ordering::Less), _) => true,
            (Some(Ordering::Equal), true) => true,
            (None, _) => return Class::Boundary,
            _ => false,
        },
    };
    if lo_ok && hi_ok && null_free && listed_ok && !excluded_inside {
        Class::Covered
    } else {
        Class::Boundary
    }
}

/// Whether `column`'s recorded counts describe what its rows read as, across
/// every one of `superfiles`.
///
/// A count shortcut answers from per-file `value_counts`, recorded in whatever
/// type each file was written in. While a column is converting, its files hold
/// two types, so counts taken from them key values that are now one value
/// apart and order them as the old type did: a `Utf8` `"7"` and a retyped `7`
/// are separate keys, and `"7" >= "10"` holds as text where `7 >= 10` does
/// not. The scan sees the column as the table now holds it, so a shortcut has
/// to decline exactly where [`StatsColumn::current_in`] does.
fn counts_describe_column(
    manifest: &ManifestSnapshot,
    column: &str,
    superfiles: &[Arc<SuperfileEntry>],
) -> bool {
    let Some(id) = manifest.field_id(column) else {
        return false;
    };
    let guard = ColumnTypeGuard::new(manifest, id);
    !guard.aggregates_mix_types() && !superfiles.iter().any(|e| guard.stats_are_stale(e))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::supertable::manifest::ScalarStats;

    /// The rule opts into the `rewrite` entry point (rather than the
    /// legacy `try_optimize`), and carries its registered name. Neither
    /// the `supports_rewrite` flag nor `name` is observed during a plain
    /// query, so assert them directly.
    /// `classify` buckets a segment against an id-column range: disjoint when
    /// the segment sits wholly outside, covered when wholly inside, boundary
    /// when it straddles an edge or the column has no usable stats.
    #[test]
    fn classify_buckets_segment_against_id_range() {
        use std::collections::HashMap;

        use crate::{
            superfile::vector::layout::VectorLayout, supertable::manifest::SuperfileEntry,
        };
        let entry = SuperfileEntry {
            constant_columns: None,
            physical_schema: None,
            stem: None,
            birth_version: 0,
            superfile_id: uuid::Uuid::new_v4(),
            uri: crate::supertable::manifest::SuperfileUri::new_v4(),
            n_docs: 1,
            id_min: 10,
            id_max: 20,
            scalar_stats: ScalarStats::default(),
            fts_summary: HashMap::new(),
            vector_summary: HashMap::new(),
            partition_key: Vec::new(),
            partition_hint: None,
            vector_layout: VectorLayout::Ivf,
            subsection_offsets: None,
        };
        let dec =
            |v: i128| ScalarValue::Decimal128(Some(v), DECIMAL128_PRECISION, DECIMAL128_SCALE);
        let bound = |v: i128, inclusive: bool| Bound {
            value: dec(v),
            inclusive,
        };
        let rf = |lo: Option<Bound>, hi: Option<Bound>| RangeFilter {
            column: "_id".to_string(),
            lo,
            hi,
            excluded: Vec::new(),
            listed: None,
        };
        let manifest = ManifestSnapshot::empty(Arc::new(
            crate::supertable::options::SupertableOptions::new(
                Arc::new(arrow_schema::Schema::empty()),
                vec![],
                vec![],
            )
            .expect("options"),
        ));

        assert!(matches!(
            classify(&manifest, &entry, "_id", &rf(Some(bound(25, true)), None)),
            Class::Disjoint
        ));
        assert!(matches!(
            classify(&manifest, &entry, "_id", &rf(None, Some(bound(5, true)))),
            Class::Disjoint
        ));
        assert!(matches!(
            classify(
                &manifest,
                &entry,
                "_id",
                &rf(Some(bound(0, true)), Some(bound(30, true)))
            ),
            Class::Covered
        ));
        assert!(matches!(
            classify(&manifest, &entry, "_id", &rf(Some(bound(15, true)), None)),
            Class::Boundary
        ));
        // Listed values: none inside the segment's ids skips it; one inside
        // leaves it to the scan, since the segment holds other ids too.
        let listed = |values: &[i128]| RangeFilter {
            listed: Some(values.iter().map(|v| dec(*v)).collect()),
            ..rf(None, None)
        };
        assert!(matches!(
            classify(&manifest, &entry, "_id", &listed(&[5, 25])),
            Class::Disjoint
        ));
        assert!(matches!(
            classify(&manifest, &entry, "_id", &listed(&[15])),
            Class::Boundary
        ));
        // A rejected id outside the segment rejects none of its rows; one
        // inside it some.
        let excluded = |values: &[i128]| RangeFilter {
            excluded: values.iter().map(|v| dec(*v)).collect(),
            ..rf(None, None)
        };
        assert!(matches!(
            classify(&manifest, &entry, "_id", &excluded(&[5, 25])),
            Class::Covered
        ));
        assert!(matches!(
            classify(&manifest, &entry, "_id", &excluded(&[15])),
            Class::Boundary
        ));
        // Unknown column with no scalar stats → boundary (can't prune).
        assert!(matches!(
            classify(
                &manifest,
                &entry,
                "_id",
                &RangeFilter {
                    column: "other".to_string(),
                    lo: None,
                    hi: None,
                    excluded: Vec::new(),
                    listed: None,
                }
            ),
            Class::Boundary
        ));
    }

    /// `typed_zero` maps each supported sum type to its zero and errors on
    /// an unsupported type.
    #[test]
    fn typed_zero_maps_numeric_types_and_rejects_others() {
        assert!(matches!(
            typed_zero(&ScalarValue::Int64(Some(5))),
            Ok(ScalarValue::Int64(Some(0)))
        ));
        assert!(matches!(
            typed_zero(&ScalarValue::UInt64(Some(5))),
            Ok(ScalarValue::UInt64(Some(0)))
        ));
        assert!(matches!(
            typed_zero(&ScalarValue::Float64(Some(5.0))),
            Ok(ScalarValue::Float64(Some(v))) if v == 0.0
        ));
        assert!(typed_zero(&ScalarValue::Utf8(Some("x".into()))).is_err());
    }

    /// `avg_column` reads the column name directly and through a wrapping
    /// cast; a non-column argument yields `None`.
    #[test]
    fn avg_column_reads_through_cast_and_rejects_non_column() {
        use arrow_schema::DataType;
        use datafusion::{
            logical_expr::{Cast, Expr},
            prelude::{col, lit},
        };

        assert_eq!(avg_column(&col("price")), Some("price".to_string()));
        let casted = Expr::Cast(Cast::new(Box::new(col("price")), DataType::Float64));
        assert_eq!(avg_column(&casted), Some("price".to_string()));
        let decimal = Expr::Cast(Cast::new(
            Box::new(col("price")),
            DataType::Decimal128(10, 2),
        ));
        assert_eq!(avg_column(&decimal), None);
        assert_eq!(avg_column(&lit(1.0)), None);
    }

    /// `parse_aggregates` reads `COUNT(column)` as that column's non-null
    /// count, and still reads `COUNT(1)` as a row count.
    #[test]
    fn parse_aggregates_reads_count_of_a_column() {
        let schema = fare_schema();
        let kinds = parse_aggregates(
            &[count(col("fare")), count(lit(1i64)), sum(col("fare"))],
            &schema,
        )
        .expect("every aggregate is supported");
        assert_eq!(
            kinds,
            vec![
                AggKind::Count("fare".to_string()),
                AggKind::CountStar,
                AggKind::Sum("fare".to_string(), None),
            ]
        );
    }

    /// A schema of one `Int16` column, `fare`, and one `UInt64`, `tips`.
    fn fare_schema() -> DFSchema {
        DFSchema::try_from(Schema::new(vec![
            Field::new("fare", DataType::Int16, true),
            Field::new("tips", DataType::UInt64, true),
        ]))
        .expect("schema")
    }

    /// `SUM` and `COUNT` read through a cast that keeps every value, and
    /// through no other: the residual scan applies the cast again.
    #[test]
    fn parse_aggregates_reads_through_a_lossless_cast_only() {
        let schema = fare_schema();
        let widened = cast(col("fare"), DataType::Int64);
        assert_eq!(
            parse_aggregates(&[sum(widened.clone()), count(widened)], &schema),
            Some(vec![
                AggKind::Sum("fare".to_string(), Some(DataType::Int64)),
                AggKind::Count("fare".to_string()),
            ])
        );
        // Narrowing, crossing signedness, or into a float: not the column's
        // own sum.
        for lossy in [
            cast(col("fare"), DataType::Int8),
            cast(col("tips"), DataType::Int64),
            cast(col("fare"), DataType::Float64),
            cast(col("fare"), DataType::Utf8),
        ] {
            assert_eq!(
                parse_aggregates(&[sum(lossy.clone())], &schema),
                None,
                "{lossy}"
            );
            assert_eq!(
                parse_aggregates(&[count(lossy.clone())], &schema),
                None,
                "{lossy}"
            );
        }
    }

    /// `<>`, `NOT IN`, `IN` and an `OR` of equalities of one column are
    /// value filters; an `OR` across columns, or of other comparisons, or a
    /// list holding a null, is not.
    /// A filter whose values cast to the column's type compares with its
    /// value counts; one whose value doesn't is declined before any file is
    /// read.
    #[test]
    fn a_range_compares_with_its_column_only_when_its_values_cast() {
        let schema = Schema::new(vec![Field::new("fare", DataType::Int16, true)]);
        let fits = extract_range(&col("fare").not_eq(lit(3i64))).expect("<>");
        assert!(fits.compares_with(&schema));
        let word = extract_range(&col("fare").not_eq(lit("three"))).expect("<>");
        assert!(!word.compares_with(&schema));
        let elsewhere = extract_range(&col("tips").not_eq(lit(3i64))).expect("<>");
        assert!(!elsewhere.compares_with(&schema));
    }

    #[test]
    fn extract_range_reads_rejected_and_listed_values() {
        let range = extract_range(&col("fare").not_eq(lit(0i16))).expect("<>");
        assert_eq!(range.excluded, vec![ScalarValue::Int16(Some(0))]);
        let range =
            extract_range(&col("fare").in_list(vec![lit(1i16), lit(2i16)], true)).expect("NOT IN");
        assert_eq!(range.excluded.len(), 2);
        let range = extract_range(&col("fare").eq(lit(1i16)).or(col("fare").eq(lit(3i16))))
            .expect("OR of equalities");
        assert_eq!(
            range.listed,
            Some(vec![
                ScalarValue::Int16(Some(1)),
                ScalarValue::Int16(Some(3))
            ])
        );
        let range = extract_range(
            &col("fare")
                .in_list(vec![lit(1i16), lit(5i16)], false)
                .and(col("fare").gt(lit(2i16))),
        )
        .expect("IN beside a bound");
        assert!(range.listed.is_some() && range.lo.is_some());
        for declined in [
            col("fare").eq(lit(1i16)).or(col("tips").eq(lit(1u64))),
            col("fare").eq(lit(1i16)).or(col("fare").gt(lit(5i16))),
            col("fare").in_list(vec![lit(1i16), lit(ScalarValue::Int16(None))], true),
            col("fare")
                .not_eq(lit(1i16))
                .and(col("tips").not_eq(lit(1u64))),
        ] {
            assert!(extract_range(&declined).is_none(), "{declined}");
        }
        // A rejected or listed float is left to the scan: value counts keep
        // the two zeros apart.
        assert!(extract_range(&col("price").not_eq(lit(0.0f64))).is_none());
        assert!(extract_range(&col("price").in_list(vec![lit(0.0f64)], false)).is_none());
    }

    /// A value passes a filter only outside its rejected values and, when it
    /// lists values, among them.
    #[test]
    fn value_matches_rejected_and_listed_values() {
        let range = extract_range(
            &col("fare")
                .not_eq(lit(2i16))
                .and(col("fare").in_list(vec![lit(1i16), lit(2i16), lit(4i16)], false)),
        )
        .expect("filter");
        let matches = |v: i16| value_matches_range(&ScalarValue::Int16(Some(v)), &range);
        assert_eq!(matches(1), Some(true));
        assert_eq!(matches(2), Some(false));
        assert_eq!(matches(3), Some(false));
        assert_eq!(matches(4), Some(true));
    }

    #[test]
    fn rule_reports_name() {
        let rule = CoveredAggregateRewrite::default();
        assert_eq!(rule.name(), "covered_aggregate_rewrite");
    }
}
