// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! Unranked token / exact match as DataFusion table-valued functions.
//!
//! `token_match(column, query [, mode])` and `exact_match(column,
//! value)` are the **unranked** siblings of `bm25_search`. They register
//! via `register_udtf` and lower to [`MatchExec`], a custom
//! `ExecutionPlan` that calls the unranked kernels
//! ([`SupertableReader::token_match`](crate::supertable::handle::SupertableReader::token_match)
//! / `exact_match`) inside `execute()` and resolves each
//! [`SuperfileHit`](crate::supertable::query::SuperfileHit) to the
//! supertable's `_id` + projected scalar columns + `score` via the
//! shared [`resolve_hits`](super::common::resolve_hits).
//!
//! ## Query shape
//!
//! ```sql
//! -- rows whose `title` contains every token (AND) / any token (OR):
//! SELECT _id FROM token_match('title', 'rust async', 'and');
//! SELECT _id FROM token_match('title', 'rust async');          -- OR (default)
//! -- rows whose `title` holds at least two of the tokens:
//! SELECT _id FROM token_match('title', 'rust async web', 'or', 2);
//! -- rows whose `title` equals the raw string exactly:
//! SELECT _id FROM exact_match('title', 'Rust Compiler');
//! ```
//!
//! These are unranked: the `score` column is present (for schema
//! uniformity with the other search TVFs) but constant `0.0`. Order is
//! unspecified — add a SQL `ORDER BY` / `LIMIT` for control.

use std::{fmt, sync::Arc};

use arrow_array::{RecordBatch, RecordBatchOptions};
use arrow_schema::SchemaRef;
use async_trait::async_trait;
use datafusion::{
    catalog::{Session, TableFunctionArgs, TableFunctionImpl, TableProvider},
    common::tree_node::{Transformed, TreeNodeRecursion},
    datasource::{DefaultTableSource, provider_as_source},
    error::{DataFusionError, Result as DfResult},
    execution::{TaskContext, context::SessionContext},
    logical_expr::{
        Expr, LogicalPlan, TableProviderFilterPushDown, TableType, utils::split_conjunction,
    },
    optimizer::{OptimizerConfig, OptimizerRule, optimizer::ApplyOrder},
    physical_expr::{EquivalenceProperties, PhysicalExpr},
    physical_plan::{
        DisplayAs, DisplayFormatType, ExecutionPlan, Partitioning, PlanProperties,
        SendableRecordBatchStream,
        execution_plan::{Boundedness, EmissionType},
        stream::{RecordBatchReceiverStream, RecordBatchStreamAdapter},
    },
};
use futures::{StreamExt, TryFutureExt, stream};

use crate::{
    runtime_metrics::op_stats::{attached_to_future, current as current_op_stats, timed_future},
    superfile::fts::reader::BoolMode,
    supertable::{
        error::QueryError,
        handle::{SupertableReader, WeakReader},
        query::{
            exec::{
                common::{
                    Arity, arg_to_string, live_reader, output_schema_with_score, resolve_hits,
                    scope_to_call, traced_tvf, traced_tvf_rows, unqualified,
                },
                fts_exec::{arg_to_bool_mode, arg_to_min_should_match},
            },
            match_order::MatchOrder,
            range_top_k::{sort_over_scan, with_scan_source},
        },
    },
    utils::trace::detail_span,
};

/// Batches that finished superfiles can leave in a match's channel before the
/// next one has to wait for the consumer. Kept small: the superfiles in flight
/// already keep the consumer busy, so this only smooths their uneven finish
/// times.
const MATCH_BATCHES_AHEAD: usize = 2;

/// SQL name for the unranked token-match TVF.
pub(crate) const TOKEN_MATCH_UDTF: &str = "token_match";
/// SQL name for the unranked exact-match TVF.
pub(crate) const EXACT_MATCH_UDTF: &str = "exact_match";
/// Arguments of `token_match(column, query)`; the optional `mode` makes it
/// `token_match(column, query, mode)`.
pub(crate) const TOKEN_MATCH_ARITY: Arity = Arity {
    min: 2,
    max: 4,
    arguments: "column, query[, mode[, min_should_match]]",
};
/// Arguments of `exact_match(column, value)`.
pub(crate) const EXACT_MATCH_ARITY: Arity = Arity {
    min: 2,
    max: 2,
    arguments: "column, value",
};

/// Register `token_match` + `exact_match` on `ctx`, bound to the
/// query's pinned `reader` + scalar `schema`. Called from
/// [`Supertable::query_sql`](crate::supertable::handle::Supertable::query_sql).
pub(crate) fn register_match(
    ctx: &SessionContext,
    reader: Arc<SupertableReader>,
    scalar_schema: SchemaRef,
) {
    ctx.register_udtf(
        TOKEN_MATCH_UDTF,
        Arc::new(TokenMatchFunc::new(
            Arc::clone(&reader),
            Arc::clone(&scalar_schema),
        )),
    );
    ctx.register_udtf(
        EXACT_MATCH_UDTF,
        Arc::new(ExactMatchFunc::new(reader, scalar_schema)),
    );
}

/// Which unranked kernel a `MatchExec` invocation runs.
#[derive(Debug, Clone)]
enum MatchQuery {
    /// `token_match(col, query, mode, min_should_match)`: token AND/OR
    /// retrieval.
    Token {
        query: String,
        mode: BoolMode,
        min_should_match: u32,
    },
    /// `exact_match(col, value)` — two-pass raw-string match.
    Exact { value: String },
}

/// `TableFunctionImpl` for `token_match`.
#[derive(Debug)]
pub(crate) struct TokenMatchFunc {
    reader: WeakReader,
    scalar_schema: SchemaRef,
    output_schema: SchemaRef,
}

impl TokenMatchFunc {
    pub(crate) fn new(reader: Arc<SupertableReader>, scalar_schema: SchemaRef) -> Self {
        let output_schema = output_schema_with_score(&scalar_schema);
        Self {
            reader: WeakReader::from_reader(&reader),
            scalar_schema,
            output_schema,
        }
    }
}

impl TableFunctionImpl for TokenMatchFunc {
    fn call_with_args(&self, args: TableFunctionArgs) -> DfResult<Arc<dyn TableProvider>> {
        let args = args.exprs();
        TOKEN_MATCH_ARITY.check(TOKEN_MATCH_UDTF, args.len())?;
        let column = arg_to_string(&args[0], "token_match column")?;
        let query = arg_to_string(&args[1], "token_match query")?;
        let mode = match args.get(2) {
            Some(expr) => arg_to_bool_mode(expr)?,
            None => BoolMode::Or,
        };
        let min_should_match = match args.get(3) {
            Some(expr) => arg_to_min_should_match(expr, "token_match min_should_match")?,
            None => 0,
        };
        let reader = live_reader(&self.reader, "token_match")?;
        scope_to_call(
            TOKEN_MATCH_UDTF,
            Arc::new(MatchTable {
                reader,
                column,
                query: MatchQuery::Token {
                    query,
                    mode,
                    min_should_match,
                },
                scalar_schema: Arc::clone(&self.scalar_schema),
                output_schema: Arc::clone(&self.output_schema),
                order: None,
            }),
        )
    }
}

/// `TableFunctionImpl` for `exact_match`.
#[derive(Debug)]
pub(crate) struct ExactMatchFunc {
    reader: WeakReader,
    scalar_schema: SchemaRef,
    output_schema: SchemaRef,
}

impl ExactMatchFunc {
    pub(crate) fn new(reader: Arc<SupertableReader>, scalar_schema: SchemaRef) -> Self {
        let output_schema = output_schema_with_score(&scalar_schema);
        Self {
            reader: WeakReader::from_reader(&reader),
            scalar_schema,
            output_schema,
        }
    }
}

impl TableFunctionImpl for ExactMatchFunc {
    fn call_with_args(&self, args: TableFunctionArgs) -> DfResult<Arc<dyn TableProvider>> {
        let args = args.exprs();
        EXACT_MATCH_ARITY.check(EXACT_MATCH_UDTF, args.len())?;
        let column = arg_to_string(&args[0], "exact_match column")?;
        let value = arg_to_string(&args[1], "exact_match value")?;
        let reader = live_reader(&self.reader, "exact_match")?;
        scope_to_call(
            EXACT_MATCH_UDTF,
            Arc::new(MatchTable {
                reader,
                column,
                query: MatchQuery::Exact { value },
                scalar_schema: Arc::clone(&self.scalar_schema),
                output_schema: Arc::clone(&self.output_schema),
                order: None,
            }),
        )
    }
}

/// One parsed match invocation as a `TableProvider`. `scan` lowers to
/// [`MatchExec`].
pub(super) struct MatchTable {
    pub(super) reader: Arc<SupertableReader>,
    column: String,
    query: MatchQuery,
    scalar_schema: SchemaRef,
    output_schema: SchemaRef,
    /// The `ORDER BY column LIMIT n` above the match, when the plan is one
    /// the walk can honour (see [`MatchTopK`]).
    order: Option<OrderHint>,
}

/// An `ORDER BY column [DESC] LIMIT fetch` over a match.
#[derive(Debug, Clone)]
struct OrderHint {
    column: String,
    descending: bool,
    fetch: usize,
}

impl MatchTable {
    /// This match with `hint` for its walk.
    fn with_order(&self, hint: OrderHint) -> Self {
        Self {
            reader: Arc::clone(&self.reader),
            column: self.column.clone(),
            query: self.query.clone(),
            scalar_schema: Arc::clone(&self.scalar_schema),
            output_schema: Arc::clone(&self.output_schema),
            order: Some(hint),
        }
    }
}

impl fmt::Debug for MatchTable {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MatchTable")
            .field("column", &self.column)
            .field("query", &self.query)
            .field("order", &self.order)
            .finish()
    }
}

#[async_trait]
impl TableProvider for MatchTable {
    fn schema(&self) -> SchemaRef {
        Arc::clone(&self.output_schema)
    }

    fn table_type(&self) -> TableType {
        TableType::Base
    }

    async fn scan(
        &self,
        _state: &dyn Session,
        projection: Option<&[usize]>,
        filters: &[Expr],
        _limit: Option<usize>,
    ) -> DfResult<Arc<dyn ExecutionPlan>> {
        let exec = MatchExec::try_new(
            Arc::clone(&self.reader),
            self.column.clone(),
            self.query.clone(),
            Arc::clone(&self.scalar_schema),
            Arc::clone(&self.output_schema),
            projection.map(<[usize]>::to_vec),
        )?
        .with_filters(filters.to_vec())
        .with_order(self.order.clone());
        Ok(Arc::new(exec))
    }

    /// Every `WHERE` filter is `Inexact`, as on `bm25_search`: the scan
    /// uses it to skip superfiles that cannot pass, and
    /// DataFusion keeps a `FilterExec` above that applies it exactly.
    fn supports_filters_pushdown(
        &self,
        filters: &[&Expr],
    ) -> DfResult<Vec<TableProviderFilterPushDown>> {
        Ok(vec![TableProviderFilterPushDown::Inexact; filters.len()])
    }
}

/// [`MatchTopK`]: `ORDER BY column LIMIT n` over `token_match` /
/// `exact_match` hands the match the order and the limit, so it opens its
/// superfiles in the column's order and stops once none left can place a
/// row (see [`MatchOrder`]). The rule only marks the match's provider; the
/// sort and the filters stay above it, and the answer is the one they give
/// over the rows the match returns. It fires for a sort on a single stored
/// integer, date or timestamp column, through plain column projections,
/// aliases and filters the scan was handed too. Whether the walk can
/// evaluate the `WHERE`, and whether every superfile's statistics can rank
/// it, is the match's call, made when it runs.
#[derive(Debug, Default)]
pub(crate) struct MatchTopK;

impl OptimizerRule for MatchTopK {
    fn name(&self) -> &str {
        "match_top_k"
    }

    fn apply_order(&self) -> Option<ApplyOrder> {
        Some(ApplyOrder::TopDown)
    }

    fn rewrite(
        &self,
        plan: LogicalPlan,
        _config: &dyn OptimizerConfig,
    ) -> DfResult<Transformed<LogicalPlan>> {
        match order_match(&plan)? {
            Some(rewritten) => Ok(Transformed::yes(rewritten)),
            None => Ok(Transformed::no(plan)),
        }
    }
}

/// The sort with its match's provider swapped for one carrying the order,
/// or `None` when the plan is not a sort the walk can honour over a match.
fn order_match(plan: &LogicalPlan) -> DfResult<Option<LogicalPlan>> {
    let Some(sort) = sort_over_scan(plan) else {
        return Ok(None);
    };
    if !sort.later.is_empty() || sort.fetch == 0 {
        return Ok(None);
    }
    let Some(table) = sort
        .scan
        .source
        .downcast_ref::<DefaultTableSource>()
        .and_then(|source| source.table_provider.downcast_ref::<MatchTable>())
    else {
        return Ok(None);
    };
    if table.order.is_some()
        || MatchOrder::sort_key(table.reader.manifest(), &sort.column.name).is_none()
    {
        return Ok(None);
    }
    // The walk counts the rows the scan's filters keep. A filter DataFusion
    // left above the scan alone — a volatile one, one holding a subquery —
    // would drop rows the walk counted, and it could stop short.
    let pushed: Vec<Expr> = sort
        .scan
        .filters
        .iter()
        .flat_map(split_conjunction)
        .map(|e| unqualified(e.clone()))
        .collect::<DfResult<_>>()?;
    for predicate in sort.predicates {
        if !pushed.contains(&unqualified(predicate)?) {
            return Ok(None);
        }
    }
    let hinted = Arc::new(table.with_order(OrderHint {
        column: sort.column.name.clone(),
        descending: !sort.first.asc,
        fetch: sort.fetch,
    }));
    let source = provider_as_source(hinted as Arc<dyn TableProvider>);
    Ok(Some(with_scan_source(plan, &source)?))
}

/// Custom `ExecutionPlan` that runs an unranked match kernel on the
/// query runtime inside `execute()` and emits the resolved `_id` +
/// scalar columns + (constant) `score`.
struct MatchExec {
    reader: Arc<SupertableReader>,
    column: String,
    query: MatchQuery,
    scalar_schema: SchemaRef,
    output_schema: SchemaRef,
    projection: Option<Vec<usize>>,
    projected_schema: SchemaRef,
    /// The pushed-down `WHERE`, used only to read less.
    filters: Vec<Expr>,
    /// The `ORDER BY column LIMIT n` above, when the walk can honour it.
    order: Option<OrderHint>,
    cache: Arc<PlanProperties>,
}

impl MatchExec {
    fn try_new(
        reader: Arc<SupertableReader>,
        column: String,
        query: MatchQuery,
        scalar_schema: SchemaRef,
        output_schema: SchemaRef,
        projection: Option<Vec<usize>>,
    ) -> DfResult<Self> {
        let projected_schema = match &projection {
            Some(indices) => Arc::new(
                output_schema
                    .project(indices)
                    .map_err(QueryError::internal)?,
            ),
            None => Arc::clone(&output_schema),
        };
        let cache = Arc::new(PlanProperties::new(
            EquivalenceProperties::new(Arc::clone(&projected_schema)),
            Partitioning::UnknownPartitioning(1),
            EmissionType::Incremental,
            Boundedness::Bounded,
        ));
        Ok(Self {
            reader,
            column,
            query,
            scalar_schema,
            output_schema,
            projection,
            projected_schema,
            filters: Vec::new(),
            order: None,
            cache,
        })
    }

    fn with_filters(mut self, filters: Vec<Expr>) -> Self {
        self.filters = filters;
        self
    }

    fn with_order(mut self, order: Option<OrderHint>) -> Self {
        self.order = order;
        self
    }

    fn describe(&self) -> String {
        let text = match &self.query {
            MatchQuery::Token { mode, .. } => {
                format!(
                    "MatchExec: kind=token, column={}, mode={:?}",
                    self.column, mode
                )
            }
            MatchQuery::Exact { .. } => {
                format!("MatchExec: kind=exact, column={}", self.column)
            }
        };
        let text = match &self.order {
            Some(hint) => format!(
                "{text}, order={} {} fetch={}",
                hint.column,
                if hint.descending { "desc" } else { "asc" },
                hint.fetch
            ),
            None => text,
        };
        if self.filters.is_empty() {
            text
        } else {
            format!("{text}, filters={}", self.filters.len())
        }
    }
}

impl fmt::Debug for MatchExec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.describe())
    }
}

impl DisplayAs for MatchExec {
    fn fmt_as(&self, _t: DisplayFormatType, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.describe())
    }
}

impl ExecutionPlan for MatchExec {
    fn name(&self) -> &'static str {
        "MatchExec"
    }
    /// Evaluates no expressions of its own.
    fn apply_expressions(
        &self,
        _f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> DfResult<TreeNodeRecursion>,
    ) -> DfResult<TreeNodeRecursion> {
        Ok(TreeNodeRecursion::Continue)
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        &self.cache
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![]
    }

    fn with_new_children(
        self: Arc<Self>,
        _children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> DfResult<Arc<dyn ExecutionPlan>> {
        Ok(self)
    }

    fn execute(
        &self,
        partition: usize,
        _context: Arc<TaskContext>,
    ) -> DfResult<SendableRecordBatchStream> {
        if partition != 0 {
            return Err(DataFusionError::Internal(format!(
                "MatchExec has a single partition; asked for {partition}"
            )));
        }
        let reader = Arc::clone(&self.reader);
        let column = self.column.clone();
        let query = self.query.clone();
        let scalar_schema = Arc::clone(&self.scalar_schema);
        let output_schema = Arc::clone(&self.output_schema);
        let projection = self.projection.clone();
        let projected_schema = Arc::clone(&self.projected_schema);
        let filters = self.filters.clone();
        // Under an `ORDER BY column LIMIT n` the walk can honour, the match
        // opens its superfiles in the column's order and stops once none
        // left can place a row.
        let order = match &self.order {
            Some(hint) => MatchOrder::new(
                &reader,
                &hint.column,
                hint.descending,
                hint.fetch,
                &filters,
                &output_schema,
            )?
            .map(Arc::new),
            None => None,
        };

        // What the consumer reads decides how much of a hit to build. A
        // projection of no columns at all is `COUNT(*)`: the count
        // primitive answers it without a hit per row. One that leaves out
        // `_id` (an aggregate over scalar columns) skips stamping stable
        // ids, which reads an `_id` column only on a cell-packed or
        // gapped-span file; elsewhere the hits arrive already stamped.
        let id_column = reader.options().id_column.clone();
        let id_idx = scalar_schema.index_of(&id_column).ok();
        let needs_ids = match (&projection, id_idx) {
            (None, _) => true,
            (Some(indices), Some(id_idx)) => indices.contains(&id_idx),
            (Some(_), None) => false,
        };
        // A count with a filter takes the hit walk below, which prunes by it;
        // so does a match under an `ORDER BY ... LIMIT`, which walks in order.
        let counts_only = filters.is_empty()
            && order.is_none()
            && matches!(&projection, Some(indices) if indices.is_empty());
        let score_idx = scalar_schema.fields().len();
        let needs_score = match &projection {
            None => true,
            Some(indices) => indices.contains(&score_idx),
        };
        let span = match &self.query {
            MatchQuery::Token { .. } => {
                detail_span!("tvf.token_match", rows_out = tracing::field::Empty)
            }
            MatchQuery::Exact { .. } => {
                detail_span!("tvf.exact_match", rows_out = tracing::field::Empty)
            }
        };

        // Scalar columns only, neither `_id` nor the score: each
        // superfile's matching rows come out as their own batch as soon as
        // that superfile is done, straight from the walk to a column take,
        // and the consumer (an aggregate, a filter) takes them in any order.
        // No more of them are alive at once than the fan-out runs, plus
        // `MATCH_BATCHES_AHEAD` in the channel, plus the one the consumer
        // holds, however many superfiles match; the decoded-column cache also
        // keeps copies, within its own budget. Dropping the stream (a
        // cancelled or failed statement, a `LIMIT` with its rows) aborts the
        // fan-out. The projection may name a column twice; the batches carry
        // each distinct column once and are laid out to the projection here.
        if !counts_only
            && !needs_ids
            && !needs_score
            && order.is_none()
            && let (
                Some(indices),
                MatchQuery::Token {
                    query,
                    mode,
                    min_should_match,
                },
            ) = (projection.clone(), query.clone())
        {
            let mut names: Vec<String> = Vec::new();
            for &p in &indices {
                let name = scalar_schema.field(p).name();
                if !names.contains(name) {
                    names.push(name.clone());
                }
            }
            // Never read: `flatten` keeps only the channel's batches, which
            // carry each distinct column once.
            let channel_schema = Arc::clone(&projected_schema);
            // Built on the first poll, inside the runtime that drives the
            // statement (`execute` itself may run outside one), and under the
            // statement's stats collector, which the producer's own task then
            // carries, so the prune still counts the superfiles it weighed and
            // the match's CPU still bills the statement.
            let batches = stream::once(async move {
                let op_stats = current_op_stats();
                let mut batches =
                    RecordBatchReceiverStream::builder(channel_schema, MATCH_BATCHES_AHEAD);
                let out = batches.tx();
                let produce = async move {
                    let rows = reader
                        .token_match_columns_async(
                            &column,
                            &query,
                            mode,
                            min_should_match,
                            names,
                            &filters,
                            out,
                        )
                        .await?;
                    Ok::<usize, DataFusionError>(rows)
                };
                // `rows_out` is recorded when the match runs to the end. A
                // stream dropped early aborts the producer before that, so
                // the span then records no count rather than a partial one.
                let produce = traced_tvf_rows(span, produce, |rows: &usize| *rows);
                // The task runs outside the `MeteredExec` polls that bill a
                // statement's CPU, so each of its polls is billed here.
                let produce = timed_future(op_stats.clone(), produce);
                batches.spawn(attached_to_future(op_stats, produce).map_ok(|_| ()));
                batches.build()
            })
            .flatten();
            let laid_out_schema = Arc::clone(&projected_schema);
            let stream = batches.map(move |batch| {
                let batch = batch?;
                let columns: Vec<_> = indices
                    .iter()
                    .map(|&p| {
                        let name = scalar_schema.field(p).name();
                        let idx = batch
                            .schema()
                            .index_of(name)
                            .map_err(QueryError::internal)?;
                        Ok::<_, QueryError>(Arc::clone(batch.column(idx)))
                    })
                    .collect::<Result<_, _>>()?;
                RecordBatch::try_new_with_options(
                    Arc::clone(&laid_out_schema),
                    columns,
                    &RecordBatchOptions::new().with_row_count(Some(batch.num_rows())),
                )
                .map_err(|e| QueryError::internal(e).into())
            });
            return Ok(Box::pin(RecordBatchStreamAdapter::new(
                projected_schema,
                stream,
            )));
        }
        let count_schema = Arc::clone(&projected_schema);

        let fut = async move {
            if counts_only
                && let MatchQuery::Token {
                    query,
                    mode,
                    min_should_match,
                } = &query
            {
                let n = reader
                    .token_match_count_async(&column, query, *mode, *min_should_match)
                    .await?;
                let n = usize::try_from(n).map_err(QueryError::internal)?;
                return RecordBatch::try_new_with_options(
                    count_schema,
                    Vec::new(),
                    &RecordBatchOptions::new().with_row_count(Some(n)),
                )
                .map_err(|e| QueryError::internal(e).into());
            }
            let hits = match &query {
                MatchQuery::Token {
                    query,
                    mode,
                    min_should_match,
                } => {
                    reader
                        .token_match_hits_async(
                            &column,
                            query,
                            *mode,
                            *min_should_match,
                            needs_ids,
                            &filters,
                            order.as_ref(),
                        )
                        .await
                }
                MatchQuery::Exact { value } => {
                    reader
                        .exact_match_async(&column, value, &filters, order.as_ref())
                        .await
                }
            }?;
            resolve_hits(
                &reader,
                &hits,
                &scalar_schema,
                &output_schema,
                projection.as_deref(),
            )
            .await
        };
        let fut = traced_tvf(span, fut);
        let stream = stream::once(fut);
        Ok(Box::pin(RecordBatchStreamAdapter::new(
            projected_schema,
            stream,
        )))
    }
}

#[cfg(test)]
mod tests {
    use std::{
        fmt,
        iter::repeat_n,
        sync::Arc,
        time::{Duration, Instant},
    };

    use arrow::util::display::array_value_to_string;
    use arrow_array::{
        Array, Date32Array, Float64Array, Int64Array, LargeStringArray, RecordBatch, StringArray,
        TimestampNanosecondArray, UInt64Array,
    };
    use arrow_schema::{DataType, Field, Schema, TimeUnit};
    use datafusion::{
        error::DataFusionError,
        execution::TaskContext,
        logical_expr::Expr,
        physical_plan::{
            ChildrenPropertiesMode, DisplayFormatType, ExecutionPlan, ReplaceChildrenOptions,
            collect,
        },
        prelude::{col, lit},
    };
    use futures::StreamExt;
    use rayon::ThreadPoolBuilder;
    use tempfile::TempDir;
    use tokio::{
        runtime::Runtime,
        time::{sleep, timeout},
    };

    use super::{
        EXACT_MATCH_UDTF, ExactMatchFunc, MATCH_BATCHES_AHEAD, MatchExec, MatchQuery, OrderHint,
        TokenMatchFunc,
    };
    use crate::{
        Bm25Params, ColumnIndex, Connection, FieldPatch, FtsField, IndexSpec, SchemaPatch, Stemmer,
        Stopwords, connect,
        runtime_metrics::op_stats::with_op_stats,
        storage::{LocalFsStorageProvider, StorageProvider},
        superfile::{builder::FtsConfig, fts::reader::BoolMode},
        supertable::{
            Supertable, SupertableOptions,
            error::QueryError,
            handle::SupertableReader,
            manifest::{SUPERFILE_KEY_SUFFIX, SuperfileEntry},
            query::{
                exec::common::{output_schema_with_score, test_support::sql_row_count},
                fts::ROW_FILTER_MIN_HITS,
                match_order::{MAX_OVERLAPPING_FETCH, MatchOrder, ORDERED_WINDOW},
            },
        },
        test_helpers::slow_storage::SlowStorage,
    };

    fn title_schema() -> Arc<Schema> {
        Arc::new(Schema::new(vec![Field::new(
            "title",
            DataType::LargeUtf8,
            false,
        )]))
    }

    fn options_title_fts() -> SupertableOptions {
        let pool = Arc::new(
            ThreadPoolBuilder::new()
                .num_threads(1)
                .build()
                .expect("pool"),
        );
        SupertableOptions::new(title_schema(), vec![FtsConfig::new("title")], vec![])
            .expect("valid options")
            .with_writer_pool(pool)
    }

    fn titles_batch(titles: &[&str]) -> RecordBatch {
        let arr = LargeStringArray::from(titles.to_vec());
        RecordBatch::try_new(title_schema(), vec![Arc::new(arr)]).expect("batch")
    }

    fn supertable_with_titles(titles: &[&str]) -> Supertable {
        let st = Supertable::create(options_title_fts()).expect("create");
        let mut w = st.writer().expect("writer");
        w.append(&titles_batch(titles)).expect("append");
        w.commit().expect("commit");
        st
    }

    fn demo() -> Supertable {
        supertable_with_titles(&[
            "rust async runtime",       // 0
            "python data science",      // 1
            "rust systems programming", // 2
            "go routines",              // 3
        ])
    }

    /// Superfiles of the streamed-match fixture: many more than it runs at once.
    const STREAMED_SUPERFILES: usize = 32;
    /// Superfiles the streamed-match fixture runs at once.
    const STREAMED_IN_FLIGHT: usize = 2;
    /// How long the streamed-match tests leave the fan-out alone: ample for
    /// one that ignored its consumer to take every superfile's rows.
    const RUN_AHEAD: Duration = Duration::from_millis(200);
    /// Most superfiles the match can have taken while its consumer pauses:
    /// the one the consumer holds, the ones waiting in the channel, and one
    /// waiting to send per superfile in flight.
    const STREAMED_MOST_TAKEN: usize = 1 + MATCH_BATCHES_AHEAD + STREAMED_IN_FLIGHT;
    /// Superfiles of the drop test: more than it runs at once.
    const DROPPED_SUPERFILES: usize = 4;
    /// Rows per superfile of the drop test: enough that a superfile's data
    /// lies past what the manifest carries, so the match reads it.
    const DROPPED_ROWS_PER_SUPERFILE: usize = 5_000;
    /// An odd multiplier that scatters consecutive row numbers across the
    /// 128-bit range, so the drop test's titles compress poorly.
    const SCATTER: u128 = 0x9e37_79b9_7f4a_7c15_f39c_c060_5ced_c835;
    /// Longest the drop test waits for a read to start or for the dropped
    /// match's tasks to end: far beyond any scheduling delay.
    const READ_BOUND: Duration = Duration::from_secs(30);
    /// How often the drop test checks on the reads and the match's tasks.
    const READ_POLL: Duration = Duration::from_millis(5);

    /// A table of [`STREAMED_SUPERFILES`] superfiles of one `rust` row each,
    /// read [`STREAMED_IN_FLIGHT`] superfiles at a time, and a `MatchExec`
    /// of `rust` projecting only `title`: the per-superfile column path.
    fn streamed_match() -> (Supertable, Arc<SupertableReader>, MatchExec) {
        let options = options_title_fts().with_superfiles_in_flight(STREAMED_IN_FLIGHT);
        let st = Supertable::create(options).expect("create");
        for i in 0..STREAMED_SUPERFILES {
            let mut w = st.writer().expect("writer");
            w.append(&titles_batch(&[&format!("rust {i}")]))
                .expect("append");
            w.commit().expect("commit");
        }
        let reader = Arc::new(st.reader().expect("reader"));
        let exec = streamed_exec(&reader);
        (st, reader, exec)
    }

    /// A `MatchExec` of `rust` over `reader` projecting only `title`: the
    /// per-superfile column path.
    fn streamed_exec(reader: &Arc<SupertableReader>) -> MatchExec {
        let scalar_schema = reader.manifest().scalar_schema();
        let output_schema = output_schema_with_score(&scalar_schema);
        let title = scalar_schema.index_of("title").expect("title column");
        MatchExec::try_new(
            Arc::clone(reader),
            "title".into(),
            MatchQuery::Token {
                query: "rust".into(),
                mode: BoolMode::Or,
                min_should_match: 0,
            },
            scalar_schema,
            output_schema,
            Some(vec![title]),
        )
        .expect("exec")
    }

    #[test]
    fn a_match_takes_only_as_far_ahead_as_its_consumer_reads() {
        // A consumer reads one batch of a match over 32 superfiles, then waits.
        //  - each superfile's batch goes out as that superfile finishes.
        //  - a finished superfile waits to send while the consumer is behind.
        //  - so only a few superfiles' rows are taken meanwhile, not all 32.
        // Read to the end, the stream still yields every match.
        // This test pins that a match's memory follows its fan-out, not its rows.
        let (_st, reader, exec) = streamed_match();
        let rt = Runtime::new().expect("runtime");
        rt.block_on(async {
            let mut batches = exec
                .execute(0, Arc::new(TaskContext::default()))
                .expect("execute");
            let first = batches.next().await.expect("a batch").expect("batch");
            sleep(RUN_AHEAD).await;
            let taken = reader.decoded_scalar_cache().len();
            assert!(
                taken <= STREAMED_MOST_TAKEN,
                "{taken} superfiles taken while the consumer waited"
            );
            let mut rows = first.num_rows();
            while let Some(batch) = batches.next().await {
                rows += batch.expect("batch").num_rows();
            }
            assert_eq!(rows, STREAMED_SUPERFILES, "every match comes out");
            assert_eq!(
                reader.decoded_scalar_cache().len(),
                STREAMED_SUPERFILES,
                "premise: each superfile's rows were taken on the column path"
            );
        });
    }

    #[test]
    fn dropping_a_match_stops_its_fan_out() {
        // A match over stored superfiles whose data lies past what the
        // manifest carries, with every superfile read held, so the match
        // parks on one. The consumer then drops the stream, as a cancelled
        // statement or a filled LIMIT does.
        //  - every task of its fan-out ends, the held read's future with it.
        //  - a task inside a poll at the drop may still read its own superfile, but no superfile
        //    beyond those in flight is read.
        //  - once its tasks have ended and the reads are let go, no superfile read starts.
        // This test pins that a dropped match stops reading.
        let dir = TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let st = Supertable::create(options_title_fts().with_storage(Arc::clone(&storage)))
            .expect("create");
        for file in 0..DROPPED_SUPERFILES {
            let titles: Vec<String> = (0..DROPPED_ROWS_PER_SUPERFILE)
                .map(|row| {
                    let n = (file * DROPPED_ROWS_PER_SUPERFILE + row) as u128;
                    format!("rust {:032x}", n.wrapping_mul(SCATTER))
                })
                .collect();
            let refs: Vec<&str> = titles.iter().map(String::as_str).collect();
            let mut w = st.writer().expect("writer");
            w.append(&titles_batch(&refs)).expect("append");
            w.commit().expect("commit");
        }
        let slow = SlowStorage::wrap(storage, Duration::ZERO);
        let options = options_title_fts()
            .with_storage(slow.clone())
            .with_superfiles_in_flight(STREAMED_IN_FLIGHT);
        let reader = Arc::new(
            Supertable::open(options)
                .expect("open")
                .reader()
                .expect("reader"),
        );
        let exec = streamed_exec(&reader);
        let rt = Runtime::new().expect("runtime");
        let tasks = rt.metrics();
        rt.block_on(async {
            slow.hold_reads_of(SUPERFILE_KEY_SUFFIX);
            let mut batches = exec
                .execute(0, Arc::new(TaskContext::default()))
                .expect("execute");
            let started = Instant::now();
            while slow.reads_of(SUPERFILE_KEY_SUFFIX) == 0 {
                assert!(
                    started.elapsed() < READ_BOUND,
                    "premise: the match starts a superfile read within {READ_BOUND:?}"
                );
                // The first poll starts the match; later ones take what it
                // sends before it parks.
                let _ = timeout(READ_POLL, batches.next()).await;
            }
            // The stream's producer and the unit parked on the held read, at least.
            assert!(
                tasks.num_alive_tasks() > 1,
                "premise: the match fans out on this runtime"
            );
            // An abort lands where a task next waits, so a task mid-poll may still start a read
            // (see `run_within_process_limit`): the reads are judged once every task has ended.
            let at_drop = slow.log_mark();
            drop(batches);
            let started = Instant::now();
            while tasks.num_alive_tasks() > 0 {
                assert!(
                    started.elapsed() < READ_BOUND,
                    "the dropped match still has {} tasks alive after {READ_BOUND:?}",
                    tasks.num_alive_tasks()
                );
                sleep(READ_POLL).await;
            }
            assert_eq!(slow.in_flight(), 0, "no read outlives the match");
            // Each task parks on its first superfile read, held, so even a last poll past the drop
            // reads only its own superfile: no more superfiles than tasks in flight are read.
            let (read, after_drop) = (
                slow.objects_read_since(SUPERFILE_KEY_SUFFIX, 0),
                slow.objects_read_since(SUPERFILE_KEY_SUFFIX, at_drop),
            );
            assert!(
                read <= STREAMED_IN_FLIGHT,
                "more superfiles read than tasks in flight: {read}, {after_drop} of them after \
                 the drop, against {STREAMED_IN_FLIGHT}"
            );
            // With every task gone nothing races the release: a read now would be work the drop
            // left running.
            let reads = slow.reads_of(SUPERFILE_KEY_SUFFIX);
            slow.release_reads();
            sleep(RUN_AHEAD).await;
            assert_eq!(
                slow.reads_of(SUPERFILE_KEY_SUFFIX),
                reads,
                "a superfile read started after the dropped match's tasks ended"
            );
        });
    }

    /// The `MatchExec` line of `sql`'s physical plan with its output schema.
    fn match_exec_with_schema(reader: &SupertableReader, sql: &str) -> String {
        let batches = reader
            .query_sql(&format!("EXPLAIN VERBOSE {sql}"))
            .expect("explain");
        let mut line = None;
        for batch in &batches {
            let kinds = batch
                .column(0)
                .as_any()
                .downcast_ref::<StringArray>()
                .expect("plan type");
            let plans = batch
                .column(1)
                .as_any()
                .downcast_ref::<StringArray>()
                .expect("plan");
            for row in 0..batch.num_rows() {
                if kinds.value(row) == "physical_plan_with_schema" {
                    line = plans
                        .value(row)
                        .lines()
                        .find(|l| l.contains("MatchExec"))
                        .map(str::to_string);
                }
            }
        }
        line.unwrap_or_else(|| panic!("no MatchExec with a schema in the plan of {sql}"))
    }

    #[test]
    fn a_streamed_match_answers_as_the_hit_path_does() {
        // The same grouped, ordered and limited queries, run twice.
        //  - once over the column path: `title` only, no order the match walks.
        //  - once over the hit path: `_id` kept in the output.
        //  - each side's path is checked in its plan.
        // Both return the same titles. This test pins that streaming changes
        // no answer.
        let (_st, reader, _exec) = streamed_match();
        let column = |sql: &str, c: usize| -> Vec<String> {
            let batches = reader.query_sql(sql).expect("query_sql");
            batches
                .iter()
                .flat_map(|batch| {
                    (0..batch.num_rows())
                        .map(move |row| array_value_to_string(batch.column(c), row).expect("value"))
                })
                .collect()
        };
        let column_path = |sql: &str| {
            let plan = match_exec_with_schema(&reader, sql);
            assert!(
                !plan.contains("_id") && !plan.contains("score") && !plan.contains("order="),
                "{sql} takes the column path: {plan}"
            );
        };
        let hit_path = |sql: &str| {
            let plan = match_exec_with_schema(&reader, sql);
            assert!(plan.contains("_id"), "{sql} takes the hit path: {plan}");
        };
        let tvf = "token_match('title', 'rust')";

        let grouped =
            format!("SELECT title, COUNT(*) AS c FROM {tvf} GROUP BY title ORDER BY title");
        let grouped_hits =
            format!("SELECT title, COUNT(_id) AS c FROM {tvf} GROUP BY title ORDER BY title");
        column_path(&grouped);
        hit_path(&grouped_hits);
        assert_eq!(column(&grouped, 0).len(), STREAMED_SUPERFILES);
        assert_eq!(column(&grouped, 0), column(&grouped_hits, 0));
        assert_eq!(column(&grouped, 1), column(&grouped_hits, 1));

        // An order on an expression, which the match cannot walk, so the
        // sort and limit run above it on either path.
        let order = "ORDER BY length(title) DESC, title LIMIT 5";
        let limited = format!("SELECT title FROM {tvf} {order}");
        let limited_hits = format!("SELECT title, _id FROM {tvf} {order}");
        column_path(&limited);
        hit_path(&limited_hits);
        assert_eq!(column(&limited, 0), column(&limited_hits, 0));

        let first = format!("SELECT title FROM {tvf} LIMIT 5");
        column_path(&first);
        assert_eq!(column(&first, 0).len(), 5);
    }

    #[test]
    fn a_word_count_narrows_every_match_path() {
        // Titles `rust`, `rust zero`, `rust`, `rust one`.
        //  - two of `rust zero one` keeps the two rows holding a second word.
        //  - a repeated word counts each time, so two of `rust rust` keeps all.
        //  - the id, column and count paths each agree; `and` is refused.
        let reader = two_bucket_superfiles().reader().expect("reader");
        let rows = |sql: &str| -> usize {
            let batches = reader.query_sql(sql).expect(sql);
            batches.iter().map(RecordBatch::num_rows).sum()
        };
        let counted = |sql: &str| -> i64 {
            let batches = reader.query_sql(sql).expect(sql);
            batches[0]
                .column(0)
                .as_any()
                .downcast_ref::<Int64Array>()
                .expect("count")
                .value(0)
        };
        for (query, want) in [("rust zero one", 2), ("rust rust", 4), ("rust zero", 1)] {
            let tvf = format!("token_match('title', '{query}', 'or', 2)");
            assert_eq!(rows(&format!("SELECT _id FROM {tvf}")), want, "{query} ids");
            assert_eq!(
                rows(&format!("SELECT title FROM {tvf}")),
                want,
                "{query} titles"
            );
            assert_eq!(
                counted(&format!("SELECT count(*) FROM {tvf}")),
                want as i64,
                "{query} count"
            );
            let ranked = format!("SELECT _id FROM bm25_search('title', '{query}', 10, 'or', 2)");
            assert_eq!(rows(&ranked), want, "{query} ranked");
        }
        let err = reader
            .query_sql("SELECT _id FROM token_match('title', 'rust zero', 'and', 2)")
            .expect_err("a count under and");
        assert!(err.to_string().contains("min_should_match"), "{err}");
    }

    #[test]
    fn an_error_on_the_column_path_fails_the_query() {
        // A match on a column with no text index fails in the match itself,
        // which runs on the producer's task.
        //  - the error must reach the query, not end the stream as empty.
        // This test pins that the column path hands its error on.
        let st = two_bucket_superfiles();
        let err = st
            .reader()
            .expect("reader")
            .query_sql("SELECT title FROM token_match('bucket', 'rust')")
            .expect_err("a match on a column with no text index fails");
        assert!(
            err.to_string().contains("bucket"),
            "names the column: {err}"
        );
    }

    #[test]
    fn a_streamed_match_counts_the_superfiles_its_prune_weighed() {
        // The column path's match runs on a task of its own.
        //  - its prune must still count into the statement's stats.
        //  - so it counts the superfiles weighed and kept as the hit path does.
        // This test pins the stats collector on that task.
        let schema = Arc::new(Schema::new(vec![
            Field::new("title", DataType::LargeUtf8, false),
            Field::new("bucket", DataType::Int64, false),
        ]));
        let commits: Vec<_> = [
            (0_i64, ["rust", "rust zero"]),
            (1, ["rust", "rust one"]),
            (2, ["go", "go two"]),
        ]
        .into_iter()
        .map(|(bucket, titles)| {
            titled_batch(
                &schema,
                &titles,
                Arc::new(Int64Array::from(vec![bucket; 2])),
            )
        })
        .collect();
        let conn = metered_table(&schema, IndexSpec::new().fts("title"), &commits);
        let stats = |sql: &str| {
            let (_, stats) = with_op_stats(|| conn.query_sql(sql).expect("query_sql"));
            (
                stats.superfiles_considered,
                stats.presence_pruning_survived,
                stats.score_pruning_survived,
            )
        };
        let tvf = format!("token_match('{METERED_TABLE}', 'title', 'rust')");
        let hits = stats(&format!("SELECT _id FROM {tvf}"));
        assert!(hits.0 > 0, "premise: the hit path counts its prune");
        assert_eq!(stats(&format!("SELECT title FROM {tvf}")), hits);
    }

    /// Times the absent token repeats in the CPU-billing test's query: enough
    /// that parsing and looking it up outweighs the rest of the statement.
    const ABSENT_TOKEN_REPEATS: usize = 200_000;
    /// Least share of the hit path's CPU the column path must bill for the
    /// same match. The match's own work dominates both, so an unbilled
    /// producer bills a small fraction of it.
    const COLUMN_PATH_LEAST_CPU_SHARE: u64 = 2;

    #[test]
    #[cfg_attr(
        not(target_os = "linux"),
        ignore = "per-thread CPU clock is Linux procfs (schedstat); off Linux kernel_cpu_ns is always 0"
    )]
    fn a_streamed_match_bills_its_cpu_as_the_hit_path_does() {
        // A token no row holds, repeated until the match's own work dominates.
        //  - on the hit path the match runs inside the plan's metered polls.
        //  - on the column path it runs on a task of its own.
        // Both match no row; the column path must still bill the match's CPU.
        // This test pins the CPU clock around that task's polls.
        let schema = title_schema();
        let conn = metered_table(
            &schema,
            IndexSpec::new().fts("title"),
            &[titles_batch(&["rust"])],
        );
        let query = vec!["absent"; ABSENT_TOKEN_REPEATS].join(" ");
        let cpu = |projection: &str| {
            let sql = format!(
                "SELECT {projection} FROM token_match('{METERED_TABLE}', 'title', '{query}')"
            );
            let (rows, stats) = with_op_stats(|| {
                conn.query_sql(&sql)
                    .expect("query_sql")
                    .iter()
                    .map(RecordBatch::num_rows)
                    .sum::<usize>()
            });
            assert_eq!(rows, 0, "premise: no row holds the token");
            stats.kernel_cpu_ns
        };
        let hits = cpu("_id");
        let columns = cpu("title");
        assert!(hits > 0, "premise: the hit path bills its CPU");
        assert!(
            columns * COLUMN_PATH_LEAST_CPU_SHARE >= hits,
            "the column path billed {columns} ns against the hit path's {hits} ns"
        );
    }

    /// Queries whose aggregates are held to the materialized rows: a bare
    /// term (the one the term index can count alone), a union, a `+must`
    /// clause, and a term no row holds.
    const AGGREGATED_QUERIES: [&str; 4] = ["rust", "rust python", "+rust systems", "nothing_here"];
    /// A table with storage written over several commits, and the row its
    /// delete removes: one the bare term matches, so a count that kept it
    /// would disagree with the rows.
    const STORED_COMMITS: [&[&str]; 3] = [
        &["rust async runtime", "python data science"],
        &["rust systems programming", "go routines"],
        &["rust rust rust", "python rust bindings"],
    ];
    const DELETED_TITLE: &str = "rust systems programming";

    /// `COUNT(*)` over the match function projects no column and is
    /// answered by the count primitive; it must equal the row count the
    /// materialized match gives, and an aggregate over a scalar column
    /// (which projects no `_id`), a grouped aggregate and a projection
    /// naming a column twice must equal the same over the materialized
    /// rows.
    fn assert_aggregates_equal_the_rows(st: &Supertable) {
        for query in AGGREGATED_QUERIES {
            let tvf = format!("token_match('title', '{query}')");
            let counted = sql_row_count(st, &format!("SELECT _id FROM {tvf}"));
            let batches = st
                .reader()
                .expect("reader")
                .query_sql(&format!("SELECT count(*) AS n FROM {tvf}"))
                .expect("count(*)");
            let n = batches[0]
                .column(0)
                .as_any()
                .downcast_ref::<Int64Array>()
                .expect("count is Int64")
                .value(0);
            assert_eq!(n as usize, counted, "count(*) over {tvf}");
            // A scalar aggregate projects `title` and no `_id`: the hits
            // leave unstamped and the rows must still be the matched ones.
            let longest = st
                .reader()
                .expect("reader")
                .query_sql(&format!("SELECT max(length(title)) AS m FROM {tvf}"))
                .expect("max over the match");
            let via_rows = st
                .reader()
                .expect("reader")
                .query_sql(&format!(
                    "SELECT max(length(title)) AS m FROM (SELECT title FROM {tvf} ORDER BY _id)"
                ))
                .expect("max over the rows");
            assert_eq!(
                format!("{:?}", longest[0].column(0)),
                format!("{:?}", via_rows[0].column(0)),
                "max over {tvf}"
            );
            // A grouped aggregate and a projection naming a column twice go
            // the same per-superfile way; the rows must still be the matched
            // ones under every grouping.
            let grouped = st
                .reader()
                .expect("reader")
                .query_sql(&format!(
                    "SELECT length(title) AS l, count(*) AS n, min(title) AS t FROM {tvf} \
                     GROUP BY length(title) ORDER BY l"
                ))
                .expect("grouped over the match");
            let grouped_via_rows = st
                .reader()
                .expect("reader")
                .query_sql(&format!(
                    "SELECT length(title) AS l, count(*) AS n, min(title) AS t \
                     FROM (SELECT title FROM {tvf} ORDER BY _id) GROUP BY length(title) ORDER BY l"
                ))
                .expect("grouped over the rows");
            assert_eq!(
                format!("{grouped:?}"),
                format!("{grouped_via_rows:?}"),
                "grouped aggregate over {tvf}"
            );
            let twice = sql_row_count(st, &format!("SELECT title AS a, title AS b FROM {tvf}"));
            assert_eq!(twice, counted, "a column named twice over {tvf}");
        }
    }

    #[test]
    fn aggregates_over_the_match_function_equal_the_materialized_rows() {
        let st = supertable_with_titles(&[
            "rust async runtime",
            "python data science",
            "rust systems programming",
            "go routines",
            "rust rust rust",
        ]);
        assert_aggregates_equal_the_rows(&st);
    }

    /// The same agreement on a table with storage, which keeps a term
    /// index: over several commits a bare term is counted from the
    /// document frequencies the index holds, and once a delete lands the
    /// count falls back to the fan-out, which leaves the deleted row out.
    #[test]
    fn aggregates_over_the_match_function_on_stored_superfiles_equal_the_rows() {
        let dir = TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let st = Supertable::create(options_title_fts().with_storage(storage)).expect("create");
        for titles in STORED_COMMITS {
            let mut w = st.writer().expect("writer");
            w.append(&titles_batch(titles)).expect("append");
            w.commit().expect("commit");
        }
        let index = Runtime::new()
            .expect("runtime")
            .block_on(st.reader().expect("reader").manifest().term_index())
            .expect("term index readable");
        assert!(index.is_some(), "a table with storage keeps a term index");
        assert_aggregates_equal_the_rows(&st);

        let stats = st
            .delete(col("title").eq(lit(DELETED_TITLE)))
            .expect("delete");
        assert_eq!(stats.matched(), 1);
        assert_aggregates_equal_the_rows(&st);
    }

    /// Threads of the reader pool the sliced-match fixture reads with: more
    /// than one, so a large superfile's match is cut into doc-id slices.
    const SLICING_READER_THREADS: usize = 4;
    /// Rows of the sliced-match fixture's one superfile: enough for three
    /// slices at the fewest docs a slice is cut at.
    const SLICED_ROWS: usize = 150_000;
    /// Plain unions of terms, the shape whose match is sliced.
    const SLICED_QUERIES: [&str; 2] = ["rust", "rust python"];
    /// A conjunction of two terms, which walks its superfile whole.
    const WHOLE_QUERY: &str = "rust systems";

    /// The rows of each batch the column path gives for `query`: one batch
    /// per superfile, or per slice of one.
    fn column_batch_rows(st: &Supertable, query: &str, mode: BoolMode) -> Vec<usize> {
        let reader = st.reader().expect("reader");
        reader
            .block_on(reader.token_match_columns_collected("title", query, mode, &["title"], &[]))
            .expect("columns over the match")
            .iter()
            .map(RecordBatch::num_rows)
            .collect()
    }

    /// The fixture's one superfile is really cut: a plain union comes back
    /// as several slices, together every matched row once, and a
    /// conjunction as one batch.
    fn assert_the_match_is_sliced(st: &Supertable) {
        assert_eq!(st.reader().expect("reader").n_superfiles(), 1);
        for query in SLICED_QUERIES {
            let slices = column_batch_rows(st, query, BoolMode::Or);
            assert!(slices.len() > 1, "{query}: {slices:?} is one batch");
            let matched = sql_row_count(
                st,
                &format!("SELECT _id FROM token_match('title', '{query}')"),
            );
            assert_eq!(slices.iter().sum::<usize>(), matched, "{query}");
        }
        assert_eq!(column_batch_rows(st, WHOLE_QUERY, BoolMode::And).len(), 1);
    }

    /// The same agreement when one superfile is large enough, and the
    /// reader pool wide enough, for an aggregate's match to be cut into
    /// doc-id slices walked side by side: before and after a delete, whose
    /// row each slice must leave out on its own.
    #[test]
    fn aggregates_over_a_sliced_match_equal_the_rows() {
        let dir = TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let reader_pool = Arc::new(
            ThreadPoolBuilder::new()
                .num_threads(SLICING_READER_THREADS)
                .build()
                .expect("reader pool"),
        );
        let st = Supertable::create(
            options_title_fts()
                .with_storage(storage)
                .with_reader_pool(reader_pool),
        )
        .expect("create");
        let titles: Vec<&str> = STORED_COMMITS
            .iter()
            .flat_map(|commit| commit.iter().copied())
            .cycle()
            .take(SLICED_ROWS)
            .collect();
        {
            let mut w = st.writer().expect("writer");
            w.append(&titles_batch(&titles)).expect("append");
            w.commit().expect("commit");
        }
        assert_the_match_is_sliced(&st);
        assert_aggregates_equal_the_rows(&st);

        st.delete(col("title").eq(lit(DELETED_TITLE)))
            .expect("delete");
        assert_the_match_is_sliced(&st);
        assert_aggregates_equal_the_rows(&st);
    }

    /// Two superfiles, one per `bucket`: bucket 0 then bucket 1. Every
    /// title holds `rust`, and each bucket has one title that is exactly
    /// `rust`.
    fn two_bucket_superfiles() -> Supertable {
        let schema = Arc::new(Schema::new(vec![
            Field::new("title", DataType::LargeUtf8, false),
            Field::new("bucket", DataType::Int64, false),
        ]));
        let pool = Arc::new(
            ThreadPoolBuilder::new()
                .num_threads(1)
                .build()
                .expect("pool"),
        );
        let options =
            SupertableOptions::new(Arc::clone(&schema), vec![FtsConfig::new("title")], vec![])
                .expect("valid options")
                .with_writer_pool(pool);
        let st = Supertable::create(options).expect("create");
        for (bucket, titles) in [(0_i64, ["rust", "rust zero"]), (1, ["rust", "rust one"])] {
            let batch = RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(LargeStringArray::from(titles.to_vec())),
                    Arc::new(Int64Array::from(vec![bucket; titles.len()])),
                ],
            )
            .expect("batch");
            let mut w = st.writer().expect("writer");
            w.append(&batch).expect("append");
            w.commit().expect("commit");
        }
        st
    }

    /// A `WHERE` on the match functions reaches the scan, and the rows
    /// stay what the filter keeps.
    #[test]
    fn where_on_match_functions_is_pushed_to_the_scan() {
        let st = two_bucket_superfiles();
        let cases = [
            ("SELECT title, bucket FROM token_match('title', 'rust')", 2),
            (
                "SELECT _id, title, bucket FROM token_match('title', 'rust')",
                2,
            ),
            ("SELECT title, bucket FROM exact_match('title', 'rust')", 1),
        ];
        for (sql, rows_in_bucket) in cases {
            assert_eq!(
                sql_row_count(&st, sql),
                2 * rows_in_bucket,
                "premise: {sql}"
            );
            let filtered = format!("{sql} WHERE bucket = 1");
            assert_eq!(sql_row_count(&st, &filtered), rows_in_bucket, "{filtered}");
            let plan = explain(&st, &filtered);
            assert!(plan.contains("filters=1"), "filter not pushed: {plan}");
            assert_eq!(sql_row_count(&st, &format!("{sql} WHERE bucket = 7")), 0);
        }
    }

    /// Given the `WHERE`, every match kernel opens only the superfiles whose
    /// statistics can pass it: the hit walk, the column take and the exact
    /// match.
    #[test]
    fn match_kernels_open_only_the_superfiles_the_where_admits() {
        let st = two_bucket_superfiles();
        let rt = Runtime::new().expect("runtime");
        // Rows out and superfiles opened by each kernel, under `filter`.
        let run = |filter: Option<i64>| {
            let (rows, stats) = with_op_stats(|| {
                let reader = st.reader().expect("reader");
                rt.block_on(async {
                    let filters: Vec<_> = filter
                        .map(|bucket| col("bucket").eq(lit(bucket)))
                        .into_iter()
                        .collect();
                    let hits = reader
                        .token_match_hits_async(
                            "title",
                            "rust",
                            BoolMode::Or,
                            0,
                            true,
                            &filters,
                            None,
                        )
                        .await
                        .expect("hits");
                    let batches = reader
                        .token_match_columns_collected(
                            "title",
                            "rust",
                            BoolMode::Or,
                            &["title"],
                            &filters,
                        )
                        .await
                        .expect("columns");
                    let exact = reader
                        .exact_match_async("title", "rust", &filters, None)
                        .await
                        .expect("exact");
                    let taken: usize = batches.iter().map(RecordBatch::num_rows).sum();
                    (hits.len(), taken, exact.len())
                })
            });
            (rows, stats.score_pruning_survived)
        };
        assert_eq!(run(None), ((4, 4, 2), 6), "premise: each kernel opens both");
        assert_eq!(run(Some(1)), ((2, 2, 1), 3), "each kernel opens one");
        assert_eq!(run(Some(7)), ((0, 0, 0), 0), "no superfile holds bucket 7");
    }

    /// Name of the table the metered SQL fixtures register.
    const METERED_TABLE: &str = "docs";

    /// A `memory://` connection holding [`METERED_TABLE`] with `spec`, and
    /// one superfile per batch of `commits`. Its `query_sql` meters the
    /// work a match function does; `Supertable::query_sql` does not.
    fn metered_table(schema: &Arc<Schema>, spec: IndexSpec, commits: &[RecordBatch]) -> Connection {
        metered_table_in(
            connect("memory://").expect("connect"),
            schema,
            spec,
            commits,
        )
    }

    /// [`metered_table`] created in `conn`.
    fn metered_table_in(
        conn: Connection,
        schema: &Arc<Schema>,
        spec: IndexSpec,
        commits: &[RecordBatch],
    ) -> Connection {
        let table = conn
            .create_table(METERED_TABLE, Arc::clone(schema), spec)
            .expect("create");
        for batch in commits {
            table.append(batch, None).expect("append");
        }
        conn
    }

    /// The SQL of each match path a `WHERE` reaches: the column take, the
    /// hit walk (`_id`) and the exact match, each over `term` on `title`.
    fn match_path_sqls(term: &str) -> [String; 3] {
        [
            format!("SELECT title FROM token_match('{METERED_TABLE}', 'title', '{term}')"),
            format!("SELECT _id FROM token_match('{METERED_TABLE}', 'title', '{term}')"),
            format!("SELECT _id FROM exact_match('{METERED_TABLE}', 'title', '{term}')"),
        ]
    }

    /// Rows `sql` returns and the superfiles it opened.
    fn metered_rows(conn: &Connection, sql: &str) -> (usize, u64) {
        let (rows, stats) = with_op_stats(|| {
            conn.query_sql(sql)
                .expect("query_sql")
                .iter()
                .map(RecordBatch::num_rows)
                .sum()
        });
        (rows, stats.score_pruning_survived)
    }

    /// One batch of `title` and a second column `other`.
    fn titled_batch(schema: &Arc<Schema>, titles: &[&str], other: Arc<dyn Array>) -> RecordBatch {
        RecordBatch::try_new(
            Arc::clone(schema),
            vec![Arc::new(LargeStringArray::from(titles.to_vec())), other],
        )
        .expect("batch")
    }

    /// A `WHERE` on a match function in SQL reaches the scan: every match
    /// path opens only the superfile whose statistics can pass it, and
    /// none when no superfile can.
    #[test]
    fn sql_where_on_match_functions_opens_only_the_superfiles_it_admits() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("title", DataType::LargeUtf8, false),
            Field::new("bucket", DataType::Int64, false),
        ]));
        let commits: Vec<_> = [(0_i64, ["rust", "rust zero"]), (1, ["rust", "rust one"])]
            .into_iter()
            .map(|(bucket, titles)| {
                titled_batch(
                    &schema,
                    &titles,
                    Arc::new(Int64Array::from(vec![bucket; 2])),
                )
            })
            .collect();
        let conn = metered_table(&schema, IndexSpec::new().fts("title"), &commits);
        for sql in match_path_sqls("rust") {
            let per_bucket = if sql.contains(EXACT_MATCH_UDTF) { 1 } else { 2 };
            assert_eq!(
                metered_rows(&conn, &sql),
                (2 * per_bucket, 2),
                "premise: {sql}"
            );
            let one = format!("{sql} WHERE bucket = 1");
            assert_eq!(metered_rows(&conn, &one), (per_bucket, 1), "{one}");
            let none = format!("{sql} WHERE bucket = 7");
            assert_eq!(metered_rows(&conn, &none), (0, 0), "{none}");
        }
    }

    /// A `WHERE` on an indexed column opens no superfile beyond what the
    /// match's own terms keep: no index is read to build the scope.
    #[test]
    fn sql_where_on_an_indexed_column_opens_no_extra_superfile() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("title", DataType::LargeUtf8, false),
            Field::new("tag", DataType::LargeUtf8, false),
        ]));
        // Both superfiles are tagged `common`; only the first holds `rare`.
        let commits: Vec<_> = [["rare", "plain"], ["plain", "other"]]
            .iter()
            .map(|titles| {
                titled_batch(
                    &schema,
                    titles,
                    Arc::new(LargeStringArray::from(vec!["common"; 2])),
                )
            })
            .collect();
        let conn = metered_table(&schema, IndexSpec::new().fts("title").fts("tag"), &commits);
        for sql in match_path_sqls("rare") {
            let filtered = format!("{sql} WHERE tag = 'common'");
            assert_eq!(metered_rows(&conn, &filtered), (1, 1), "{filtered}");
        }
        for sql in match_path_sqls("zyzzyva") {
            let filtered = format!("{sql} WHERE tag = 'common'");
            assert_eq!(metered_rows(&conn, &filtered), (0, 0), "{filtered}");
        }
    }

    /// `WHERE` shapes that reach statistics pruning on the match paths keep
    /// exactly the rows they should: the synthetic `score`, `_id`, `OR`
    /// branches, and a column added after the superfiles were written.
    #[test]
    fn sql_where_shapes_keep_their_rows() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("title", DataType::LargeUtf8, false),
            Field::new("bucket", DataType::Int64, false),
        ]));
        let commits: Vec<_> = [(0_i64, ["rust", "rust zero"]), (1, ["rust", "rust one"])]
            .into_iter()
            .map(|(bucket, titles)| {
                titled_batch(
                    &schema,
                    &titles,
                    Arc::new(Int64Array::from(vec![bucket; 2])),
                )
            })
            .collect();
        let conn = metered_table(&schema, IndexSpec::new().fts("title"), &commits);
        conn.apply_schema(
            METERED_TABLE,
            &SchemaPatch::new(vec![FieldPatch::named("added").with_type(DataType::Int64)]),
            None,
        )
        .expect("add a column");
        let id_batches = conn
            .query_sql(&format!(
                "SELECT _id FROM {METERED_TABLE} WHERE bucket = 1 AND title = 'rust'"
            ))
            .expect("id");
        let id = array_value_to_string(id_batches[0].column(0), 0).expect("id text");
        // `rust` is in all four titles, and is exactly one title per bucket.
        // Each case: projection, `WHERE`, rows for token_match, exact_match.
        let cases = [
            ("_id", "score >= 0".to_owned(), 4, 2),
            ("_id", "score < 0".to_owned(), 0, 0),
            ("_id", format!("_id = {id}"), 1, 1),
            ("title", format!("_id = {id}"), 1, 1),
            ("title", "bucket = 0 OR bucket = 1".to_owned(), 4, 2),
            ("title", "bucket = 7 OR title = 'rust one'".to_owned(), 1, 0),
            ("title", "added IS NULL".to_owned(), 4, 2),
            ("_id", "added IS NULL AND bucket = 1".to_owned(), 2, 1),
            ("title", "added = 3".to_owned(), 0, 0),
        ];
        for (projection, filter, token_rows, exact_rows) in cases {
            for (func, rows) in [("token_match", token_rows), ("exact_match", exact_rows)] {
                let sql = format!(
                    "SELECT {projection} FROM {func}('{METERED_TABLE}', 'title', 'rust') \
                     WHERE {filter}"
                );
                assert_eq!(metered_rows(&conn, &sql).0, rows, "{sql}");
            }
        }
    }

    /// A table of `title` and `tag`, both full-text indexed, one superfile
    /// per batch of `(title, tag)` rows, read with `reader_threads` when set.
    fn tagged_table(reader_threads: Option<usize>, commits: &[&[(&str, &str)]]) -> Supertable {
        let schema = Arc::new(Schema::new(vec![
            Field::new("title", DataType::LargeUtf8, false),
            Field::new("tag", DataType::LargeUtf8, false),
        ]));
        let mut options = SupertableOptions::new(
            Arc::clone(&schema),
            vec![FtsConfig::new("title"), FtsConfig::new("tag")],
            vec![],
        )
        .expect("valid options");
        if let Some(threads) = reader_threads {
            let pool = ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .expect("reader pool");
            options = options.with_reader_pool(Arc::new(pool));
        }
        let st = Supertable::create(options).expect("create");
        for rows in commits {
            let titles: Vec<&str> = rows.iter().map(|(t, _)| *t).collect();
            let tags: Vec<&str> = rows.iter().map(|(_, g)| *g).collect();
            let mut w = st.writer().expect("writer");
            w.append(&titled_batch(
                &schema,
                &titles,
                Arc::new(LargeStringArray::from(tags)),
            ))
            .expect("append");
            w.commit().expect("commit");
        }
        st
    }

    /// Rows each match kernel returns for `term` under `filters`, before any
    /// `FilterExec`: the hit walk, the column take and the exact match.
    fn kernel_rows(st: &Supertable, term: &str, filters: &[Expr]) -> (usize, usize, usize) {
        let reader = st.reader().expect("reader");
        let rt = Runtime::new().expect("runtime");
        rt.block_on(async {
            let hits = reader
                .token_match_hits_async("title", term, BoolMode::Or, 0, true, filters, None)
                .await
                .expect("hits");
            let batches = reader
                .token_match_columns_collected("title", term, BoolMode::Or, &["title"], filters)
                .await
                .expect("columns");
            let exact = reader
                .exact_match_async("title", term, filters, None)
                .await
                .expect("exact");
            let taken: usize = batches.iter().map(RecordBatch::num_rows).sum();
            (hits.len(), taken, exact.len())
        })
    }

    /// Copies of each fixture row, so a match keeps enough rows in a
    /// superfile for the row filter to be tried there.
    const NARROWED_REPEAT: usize = ROW_FILTER_MIN_HITS as usize;

    /// Each of `rows` repeated `n` times in a row.
    fn repeated<'a>(rows: &[(&'a str, &'a str)], n: usize) -> Vec<(&'a str, &'a str)> {
        rows.iter().flat_map(|row| repeat_n(*row, n)).collect()
    }

    /// A `WHERE` on an indexed column narrows the rows each match kernel
    /// returns inside a superfile: the first superfile keeps only its `y`
    /// rows, the second holds no `y` and is pruned, and the third is all
    /// `y`, so the filter keeps as many rows as the match and is not walked.
    #[test]
    fn match_kernels_return_only_the_rows_an_indexed_where_keeps() {
        let n = NARROWED_REPEAT;
        let st = tagged_table(
            None,
            &[
                &repeated(&[("rust", "x"), ("rust", "y"), ("rust", "x")], n),
                &repeated(&[("rust", "x"), ("rust", "x")], n),
                &repeated(&[("rust", "y"), ("rust", "y")], n),
            ],
        );
        assert_eq!(
            kernel_rows(&st, "rust", &[]),
            (7 * n, 7 * n, 7 * n),
            "premise"
        );
        let y = [col("tag").eq(lit("y"))];
        assert_eq!(
            kernel_rows(&st, "rust", &y),
            (3 * n, 3 * n, 3 * n),
            "only the y rows"
        );
        let z = [col("tag").eq(lit("z"))];
        assert_eq!(
            kernel_rows(&st, "rust", &z),
            (0, 0, 0),
            "no row is tagged z"
        );
    }

    /// The filter narrows a superfile only where its index says it keeps
    /// well fewer rows than the match: under `tag = 'x'` (five rows in
    /// seven) the `rare` hits come back unnarrowed, for the `FilterExec` to
    /// check, and under `tag = 'y'` (two in seven) the `rust` hits are
    /// narrowed to the `y` ones. A match with fewer hits than
    /// [`ROW_FILTER_MIN_HITS`] is not narrowed at all.
    #[test]
    fn a_filter_narrows_only_where_it_keeps_fewer_rows_than_the_match() {
        let rows = [
            ("rare", "x"),
            ("rare", "y"),
            ("rust", "x"),
            ("rust", "x"),
            ("rust", "x"),
            ("rust", "x"),
            ("rust", "y"),
        ];
        let n = NARROWED_REPEAT;
        let st = tagged_table(None, &[&repeated(&rows, n)]);
        let x = [col("tag").eq(lit("x"))];
        assert_eq!(
            kernel_rows(&st, "rare", &x),
            (2 * n, 2 * n, 2 * n),
            "not narrowed"
        );
        let y = [col("tag").eq(lit("y"))];
        assert_eq!(kernel_rows(&st, "rust", &y), (n, n, n), "narrowed");

        let few = tagged_table(None, &[&rows]);
        assert_eq!(kernel_rows(&few, "rust", &y), (5, 5, 5), "too few hits");
    }
    /// One row in this many of the sliced fixture is tagged `y`.
    const SLICED_TAG_EVERY: usize = 1_000;

    /// A match cut into doc-id slices is narrowed too: each slice keeps
    /// only its `y` rows, and the slices share one walk of the filter.
    #[test]
    fn a_sliced_match_returns_only_the_rows_an_indexed_where_keeps() {
        let rows: Vec<(&str, &str)> = (0..SLICED_ROWS)
            .map(|i| match i % SLICED_TAG_EVERY {
                0 => ("rust", "y"),
                _ => ("rust", "x"),
            })
            .collect();
        let st = tagged_table(Some(SLICING_READER_THREADS), &[&rows]);
        let y = [col("tag").eq(lit("y"))];
        let reader = st.reader().expect("reader");
        let slices: Vec<usize> = reader
            .block_on(reader.token_match_columns_collected(
                "title",
                "rust",
                BoolMode::Or,
                &["title"],
                &y,
            ))
            .expect("columns")
            .iter()
            .map(RecordBatch::num_rows)
            .collect();
        let kept = SLICED_ROWS / SLICED_TAG_EVERY;
        assert!(slices.len() > 1, "{slices:?} is one batch");
        assert_eq!(slices.iter().sum::<usize>(), kept, "only the y rows");
        assert_eq!(kernel_rows(&st, "rust", &y), (kept, kept, kept));
    }

    /// Row narrowing finds a renamed column's terms by its id: after two
    /// full-text columns swap names, every match path still returns the
    /// row the filter keeps, and each kernel returns only that row.
    #[test]
    fn sql_where_narrowing_follows_a_name_swap() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("title", DataType::LargeUtf8, false),
            Field::new("a", DataType::LargeUtf8, false),
            Field::new("b", DataType::LargeUtf8, false),
        ]));
        let n = NARROWED_REPEAT;
        // Only row 1 has `a = 'q'`, and only row 0 has `b = 'v'`.
        let mut a = vec!["p"; n];
        a[1] = "q";
        let mut b = vec!["w"; n];
        b[0] = "v";
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(LargeStringArray::from(vec!["rust"; n])),
                Arc::new(LargeStringArray::from(a)),
                Arc::new(LargeStringArray::from(b)),
            ],
        )
        .expect("batch");
        let spec = IndexSpec::new().fts("title").fts("a").fts("b");
        let conn = metered_table(&schema, spec, &[batch]);
        let id = |name: &str| {
            conn.schema(METERED_TABLE)
                .expect("schema")
                .fields()
                .iter()
                .find(|f| f.name == name)
                .expect("field")
                .id
        };
        let (a, b) = (id("a"), id("b"));
        for (name, field) in [("tmp", a), ("a", b), ("b", a)] {
            conn.apply_schema(
                METERED_TABLE,
                &SchemaPatch::new(vec![FieldPatch::named(name).with_id(field)]),
                None,
            )
            .expect("rename");
        }
        for sql in match_path_sqls("rust") {
            for filter in ["a = 'v'", "b = 'q'"] {
                let filtered = format!("{sql} WHERE {filter}");
                assert_eq!(metered_rows(&conn, &filtered).0, 1, "{filtered}");
            }
        }
        let table = conn.open_table(METERED_TABLE).expect("open");
        for (name, value) in [("a", "v"), ("b", "q")] {
            let filter = [col(name).eq(lit(value))];
            assert_eq!(
                kernel_rows(table.local_handle(), "rust", &filter),
                (1, 1, 1),
                "narrowed by {name}"
            );
        }
    }

    /// A deleted row stays out of a narrowed match, and each kernel returns
    /// only the row kept.
    #[test]
    fn sql_where_narrowing_leaves_out_deleted_rows() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("title", DataType::LargeUtf8, false),
            Field::new("tag", DataType::LargeUtf8, false),
            Field::new("n", DataType::Int64, false),
        ]));
        let n = NARROWED_REPEAT;
        // Rows 1 and 2 are tagged `y`; row 1 is deleted below.
        let mut tags = vec!["x"; n];
        tags[1] = "y";
        tags[2] = "y";
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(LargeStringArray::from(vec!["rust"; n])),
                Arc::new(LargeStringArray::from(tags)),
                Arc::new(Int64Array::from_iter_values(0..n as i64)),
            ],
        )
        .expect("batch");
        // Deletes need durable storage.
        let dir = TempDir::new().expect("tempdir");
        let conn = connect(dir.path().to_str().expect("utf-8 path")).expect("connect");
        conn.create_table(
            METERED_TABLE,
            Arc::clone(&schema),
            IndexSpec::new().fts("title").fts("tag"),
        )
        .expect("create")
        .append(&batch, None)
        .expect("append");
        conn.open_table(METERED_TABLE)
            .expect("open")
            .delete(col("n").eq(lit(1_i64)))
            .expect("delete");
        for sql in match_path_sqls("rust") {
            let filtered = format!("{sql} WHERE tag = 'y'");
            assert_eq!(metered_rows(&conn, &filtered).0, 1, "{filtered}");
        }
        let table = conn.open_table(METERED_TABLE).expect("open");
        let y = [col("tag").eq(lit("y"))];
        assert_eq!(kernel_rows(table.local_handle(), "rust", &y), (1, 1, 1));
    }

    /// Sorted `_id`s `sql` returns.
    fn sorted_ids(conn: &Connection, sql: &str) -> Vec<String> {
        let mut ids: Vec<String> = conn
            .query_sql(sql)
            .expect("query_sql")
            .iter()
            .flat_map(|batch| {
                (0..batch.num_rows())
                    .map(|i| array_value_to_string(batch.column(0), i).expect("id text"))
                    .collect::<Vec<_>>()
            })
            .collect();
        ids.sort();
        ids
    }

    /// Most rows the reference query below may take: more than any fixture
    /// holds. A `WHERE` is not pushed below a `LIMIT`, so the reference
    /// query is the same match with no narrowing.
    const NO_PUSHDOWN_LIMIT: usize = 1_000_000;

    /// Narrowed matches keep the rows the same match keeps without
    /// narrowing, for a range filter, an `OR` of two indexed columns, an
    /// `AND` with an unindexed column, and plain, `AND`, phrase and negated
    /// matches.
    #[test]
    fn narrowed_match_shapes_keep_the_unnarrowed_rows() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("title", DataType::LargeUtf8, false),
            Field::new("tag", DataType::LargeUtf8, false),
            Field::new("kind", DataType::LargeUtf8, false),
            Field::new("note", DataType::LargeUtf8, false),
            Field::new("n", DataType::Int64, false),
        ]));
        let rows = 4 * NARROWED_REPEAT;
        let titles = ["rust fast", "rust slow", "fast rust"];
        let title: Vec<&str> = (0..rows).map(|i| titles[i % titles.len()]).collect();
        let tag: Vec<&str> = (0..rows)
            .map(|i| if i % 64 == 0 { "y" } else { "x" })
            .collect();
        let kind: Vec<&str> = (0..rows)
            .map(|i| if i % 50 == 1 { "k" } else { "j" })
            .collect();
        let note: Vec<&str> = (0..rows)
            .map(|i| if i % 2 == 0 { "a" } else { "b" })
            .collect();
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(LargeStringArray::from(title)),
                Arc::new(LargeStringArray::from(tag)),
                Arc::new(LargeStringArray::from(kind)),
                Arc::new(LargeStringArray::from(note)),
                Arc::new(Int64Array::from_iter_values(0..rows as i64)),
            ],
        )
        .expect("batch");
        let spec = IndexSpec::new()
            .fts(FtsField::new("title").positions(true))
            .fts("tag")
            .fts("kind")
            .range("n");
        let conn = metered_table(&schema, spec, &[batch]);
        let last = rows as i64 - 100;
        let filters = [
            format!("n >= {last}"),
            "tag = 'y' OR kind = 'k'".to_owned(),
            "tag = 'y' AND note = 'a'".to_owned(),
        ];
        let matches = [
            format!("token_match('{METERED_TABLE}', 'title', 'rust', 'or')"),
            format!("token_match('{METERED_TABLE}', 'title', 'rust fast', 'and')"),
            format!("token_match('{METERED_TABLE}', 'title', '\"rust fast\"', 'or')"),
            format!("token_match('{METERED_TABLE}', 'title', 'rust -slow', 'or')"),
            format!("exact_match('{METERED_TABLE}', 'title', 'rust fast')"),
        ];
        for source in &matches {
            for filter in &filters {
                let narrowed = format!("SELECT _id FROM {source} WHERE {filter}");
                let reference = format!(
                    "SELECT _id FROM (SELECT * FROM {source} LIMIT {NO_PUSHDOWN_LIMIT}) \
                     WHERE {filter}"
                );
                let want = sorted_ids(&conn, &reference);
                assert!(!want.is_empty(), "premise: {reference}");
                assert_eq!(sorted_ids(&conn, &narrowed), want, "{narrowed}");
            }
        }
    }

    /// A superfile written before a filter column was indexed holds no
    /// postings for it. Kept by the `OR`'s other branch, every match path
    /// over it still returns the rows the filter keeps, without an error.
    #[test]
    fn a_filter_on_a_column_indexed_later_skips_older_superfiles() {
        let n = NARROWED_REPEAT;
        let tagged = Arc::new(Schema::new(vec![
            Field::new("title", DataType::LargeUtf8, false),
            Field::new("tag", DataType::LargeUtf8, false),
        ]));
        // Only the first row of the older superfile is tagged `y`.
        let mut tags = vec!["x"; n];
        tags[0] = "y";
        let older = titled_batch(
            &tagged,
            &vec!["rust"; n],
            Arc::new(LargeStringArray::from(tags)),
        );
        let conn = metered_table(&tagged, IndexSpec::new().fts("title").fts("tag"), &[older]);
        conn.apply_schema(
            METERED_TABLE,
            &SchemaPatch::new(vec![
                FieldPatch::named("body")
                    .with_type(DataType::LargeUtf8)
                    .with_index(ColumnIndex::Fts {
                        analyzer: Default::default(),
                        stopwords: Stopwords::None,
                        stemmer: Stemmer::None,
                        positions: false,
                        stored: true,
                        bm25: Bm25Params::default(),
                    }),
            ]),
            None,
        )
        .expect("add an indexed column");
        // Only the first row of the later superfile has `body = 'v'`.
        let mut body = vec!["w"; n];
        body[0] = "v";
        let schema = Arc::new(Schema::new(vec![
            Field::new("title", DataType::LargeUtf8, false),
            Field::new("tag", DataType::LargeUtf8, false),
            Field::new("body", DataType::LargeUtf8, true),
        ]));
        let later = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(LargeStringArray::from(vec!["rust"; n])),
                Arc::new(LargeStringArray::from(vec!["x"; n])),
                Arc::new(LargeStringArray::from(body)),
            ],
        )
        .expect("batch");
        let table = conn.open_table(METERED_TABLE).expect("open");
        table.append(&later, None).expect("append with the column");
        for sql in match_path_sqls("rust") {
            let filtered = format!("{sql} WHERE body = 'v' OR tag = 'y'");
            assert_eq!(metered_rows(&conn, &filtered).0, 2, "{filtered}");
        }
    }
    /// A `WHERE` on a range-indexed column retyped after its superfile was
    /// written still finds the row it keeps, on every match path. Only row
    /// 0 holds the kept value. A float narrowed to `Float32` rounds
    /// `1.00000001` to `1.0`, a key the file's range index never wrote.
    #[test]
    fn sql_where_on_a_retyped_range_column_keeps_its_rows() {
        /// `first` in row 0, `rest` in each of the other rows.
        fn pick<T: Copy>(first: T, rest: T) -> impl Iterator<Item = T> {
            (0..NARROWED_REPEAT).map(move |i| if i == 0 { first } else { rest })
        }
        let n = NARROWED_REPEAT;
        let cases: [(Arc<dyn Array>, DataType, &str, &str); 3] = [
            (
                Arc::new(Int64Array::from_iter_values(pick(1_i64, 2))),
                DataType::Float64,
                "1.0",
                "7.0",
            ),
            (
                Arc::new(Date32Array::from_iter_values(pick(1, 2))),
                DataType::Timestamp(TimeUnit::Nanosecond, None),
                "TIMESTAMP '1970-01-02 00:00:00'",
                "TIMESTAMP '1970-01-08 00:00:00'",
            ),
            (
                Arc::new(Float64Array::from_iter_values(pick(1.000_000_01_f64, 2.0))),
                DataType::Float32,
                "CAST(1 AS REAL)",
                "CAST(7 AS REAL)",
            ),
        ];
        for (values, new_type, kept, absent) in cases {
            let schema = Arc::new(Schema::new(vec![
                Field::new("title", DataType::LargeUtf8, false),
                Field::new("bucket", values.data_type().clone(), false),
            ]));
            let batch = titled_batch(&schema, &vec!["rust"; n], values);
            let conn = metered_table(
                &schema,
                IndexSpec::new().fts("title").range("bucket"),
                &[batch],
            );
            conn.apply_schema(
                METERED_TABLE,
                &SchemaPatch::new(vec![
                    FieldPatch::named("bucket").with_type(new_type.clone()),
                ]),
                None,
            )
            .expect("retype");
            for sql in match_path_sqls("rust") {
                let one = format!("{sql} WHERE bucket = {kept}");
                assert_eq!(metered_rows(&conn, &one).0, 1, "{new_type}: {one}");
                let none = format!("{sql} WHERE bucket = {absent}");
                assert_eq!(metered_rows(&conn, &none).0, 0, "{new_type}: {none}");
            }
        }
    }

    #[test]
    fn token_match_tvf_or_unions_and_intersects() {
        let st = demo();
        // OR (default): rows containing `rust` OR `python` → 0, 1, 2.
        assert_eq!(
            sql_row_count(&st, "SELECT _id FROM token_match('title', 'rust python')"),
            3
        );
        // AND: rows containing both `rust` and `systems` → only doc 2.
        assert_eq!(
            sql_row_count(
                &st,
                "SELECT _id FROM token_match('title', 'rust systems', 'and')"
            ),
            1
        );
    }

    #[test]
    fn exact_match_tvf_matches_only_exact_value() {
        let st = supertable_with_titles(&["rust async", "rust async runtime"]);
        // Both rows contain {rust, async}, but only one equals the string.
        assert_eq!(
            sql_row_count(&st, "SELECT _id FROM exact_match('title', 'rust async')"),
            1
        );
        assert_eq!(
            sql_row_count(
                &st,
                "SELECT _id FROM exact_match('title', 'rust async runtime')"
            ),
            1
        );
        assert_eq!(
            sql_row_count(&st, "SELECT _id FROM exact_match('title', 'rust')"),
            0
        );
    }

    #[test]
    fn token_match_tvf_star_projection_appends_score() {
        let st = demo();
        let batches = st
            .reader()
            .expect("reader")
            .query_sql("SELECT * FROM token_match('title', 'rust')")
            .expect("query_sql");
        let b = &batches[0];
        // scalar schema (_id, title) + score.
        assert_eq!(b.num_columns(), 3);
        assert_eq!(b.schema().field(2).name(), "score");
    }

    #[test]
    fn match_tvf_arity_errors() {
        let st = demo();
        assert!(
            st.reader()
                .expect("reader")
                .query_sql("SELECT _id FROM token_match('title')")
                .is_err(),
            "token_match needs >= 2 args"
        );
        assert!(
            st.reader()
                .expect("reader")
                .query_sql("SELECT _id FROM exact_match('title')")
                .is_err(),
            "exact_match needs 2 args"
        );
    }

    #[test]
    fn public_methods_agree_with_tvfs() {
        let st = demo();
        let reader = st.reader().expect("reader");
        let method = reader
            .token_match("title", "rust systems", BoolMode::And)
            .expect("token_match");
        assert_eq!(method.len(), 1);
        let exact = reader
            .exact_match("title", "go routines")
            .expect("exact_match");
        assert_eq!(exact.len(), 1);
    }

    /// Flatten an `EXPLAIN` result into one searchable string — exercises
    /// `MatchExec`'s `DisplayAs`/`describe`.
    fn explain(st: &Supertable, sql: &str) -> String {
        let batches = st
            .reader()
            .expect("reader")
            .query_sql(&format!("EXPLAIN {sql}"))
            .expect("explain");
        let mut out = String::new();
        for batch in &batches {
            for column in batch.columns() {
                if let Some(strings) = column.as_any().downcast_ref::<StringArray>() {
                    for i in 0..strings.len() {
                        if !strings.is_null(i) {
                            out.push_str(strings.value(i));
                            out.push('\n');
                        }
                    }
                }
            }
        }
        out
    }

    #[test]
    fn match_exec_display_describes_token_and_exact_branches() {
        let st = demo();
        let token = explain(&st, "SELECT _id FROM token_match('title', 'rust', 'and')");
        assert!(
            token.contains("MatchExec") && token.contains("kind=token") && token.contains("And"),
            "token describe missing: {token}"
        );
        let exact = explain(
            &st,
            "SELECT _id FROM exact_match('title', 'rust async runtime')",
        );
        assert!(
            exact.contains("MatchExec") && exact.contains("kind=exact"),
            "exact describe missing: {exact}"
        );
    }

    /// Build an `Arc<SupertableReader>` plus the scalar + output
    /// schemas a `MatchExec` needs, from a committed demo table.
    fn reader_and_schemas() -> (Arc<SupertableReader>, Arc<Schema>, Arc<Schema>) {
        let st = demo();
        let reader = Arc::new(st.reader().expect("reader"));
        let scalar_schema = reader.manifest().scalar_schema();
        let output_schema = output_schema_with_score(&scalar_schema);
        (reader, scalar_schema, output_schema)
    }

    #[test]
    fn match_exec_try_new_rejects_out_of_range_projection() {
        // An index past the end of the output schema fails the
        // `output_schema.project(indices)` call inside `try_new`.
        let (reader, scalar_schema, output_schema) = reader_and_schemas();
        let n_cols = output_schema.fields().len();
        let err = MatchExec::try_new(
            reader,
            "title".into(),
            MatchQuery::Exact {
                value: "rust".into(),
            },
            scalar_schema,
            output_schema,
            Some(vec![n_cols + 5]),
        )
        .expect_err("out-of-range projection must fail");
        // DataFusion only hands in valid indices, so this is our invariant,
        // carried through the plan typed.
        assert!(
            matches!(
                &err,
                DataFusionError::External(e)
                    if matches!(e.downcast_ref::<QueryError>(), Some(QueryError::Internal(_)))
            ),
            "got {err:?}"
        );
    }

    #[test]
    fn match_exec_plan_metadata_and_children() {
        let (reader, scalar_schema, output_schema) = reader_and_schemas();
        let exec = MatchExec::try_new(
            reader,
            "title".into(),
            MatchQuery::Token {
                query: "rust".into(),
                mode: BoolMode::Or,
                min_should_match: 0,
            },
            scalar_schema,
            output_schema,
            None,
        )
        .expect("try_new");

        assert_eq!(exec.name(), "MatchExec");
        // Single leaf node — no children.
        assert!(exec.children().is_empty());
        // PlanProperties is exposed; single partition.
        let _ = exec.properties();
        // `as_any` downcasts back to the concrete type.
        let arc: Arc<dyn ExecutionPlan> = Arc::new(exec);
        assert!(arc.downcast_ref::<MatchExec>().is_some());

        // Replacing its children returns the same node (it has none).
        let same = Arc::clone(&arc)
            .replace_children(
                vec![],
                ReplaceChildrenOptions::new(ChildrenPropertiesMode::Recompute),
            )
            .expect("replace_children");
        assert_eq!(same.name(), "MatchExec");
    }

    #[test]
    fn match_exec_execute_rejects_nonzero_partition() {
        let (reader, scalar_schema, output_schema) = reader_and_schemas();
        let exec = MatchExec::try_new(
            reader,
            "title".into(),
            MatchQuery::Exact {
                value: "rust".into(),
            },
            scalar_schema,
            output_schema,
            None,
        )
        .expect("try_new");
        let ctx = Arc::new(TaskContext::default());
        match exec.execute(1, ctx) {
            Err(DataFusionError::Internal(_)) => {}
            Err(other) => panic!("expected Internal error, got {other:?}"),
            Ok(_) => panic!("nonzero partition must error"),
        }
    }

    #[test]
    fn match_exec_debug_and_display_render_describe() {
        let (reader, scalar_schema, output_schema) = reader_and_schemas();
        let exec = MatchExec::try_new(
            reader,
            "title".into(),
            MatchQuery::Token {
                query: "rust".into(),
                mode: BoolMode::And,
                min_should_match: 0,
            },
            scalar_schema,
            output_schema,
            None,
        )
        .expect("try_new");
        // `Debug` routes through `describe`.
        let dbg = format!("{exec:?}");
        assert!(
            dbg.contains("MatchExec") && dbg.contains("kind=token") && dbg.contains("And"),
            "got {dbg}"
        );
        // `DisplayAs::fmt_as` also routes through `describe`. Drive it
        // directly via a tiny `Display` adapter.
        struct D<'a>(&'a MatchExec);
        impl fmt::Display for D<'_> {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                use datafusion::physical_plan::DisplayAs;
                self.0.fmt_as(DisplayFormatType::Default, f)
            }
        }
        let shown = format!("{}", D(&exec));
        assert!(
            shown.contains("MatchExec") && shown.contains("kind=token"),
            "got {shown}"
        );
    }

    #[test]
    fn token_and_exact_func_call_reject_bad_arity() {
        // Direct `TableFunctionImpl::call` arity checks, without the
        // SQL layer. A live reader keeps the WeakReader upgrade-able.
        use crate::supertable::query::exec::common::test_support::call_tvf;
        let st = demo();
        let reader = Arc::new(st.reader().expect("reader"));
        let scalar_schema = reader.manifest().scalar_schema();
        let tf = TokenMatchFunc::new(Arc::clone(&reader), Arc::clone(&scalar_schema));
        // 1 arg → error; 2 args → ok.
        assert!(call_tvf(&tf, &[]).is_err(), "0 args must fail");
        let ef = ExactMatchFunc::new(reader, scalar_schema);
        assert!(call_tvf(&ef, &[]).is_err(), "0 args must fail");
    }

    /// Construct `MatchTable` directly through the `token_match` TVF
    /// `call` path and exercise its `TableProvider` metadata methods
    /// (`Debug`, `as_any`, `table_type`) — none of which normal query
    /// execution touches.
    #[test]
    fn match_table_trait_methods() {
        use datafusion::{logical_expr::TableType, prelude::lit};

        use super::MatchTable;
        use crate::supertable::query::exec::common::test_support::{call_tvf, scoped_inner};

        let st = demo();
        let reader = Arc::new(st.reader().expect("reader"));
        let scalar_schema = reader.manifest().scalar_schema();
        let func = TokenMatchFunc::new(reader, scalar_schema);
        let table = call_tvf(&func, &[lit("title"), lit("rust")]).expect("match table");

        let dbg = format!("{table:?}");
        assert!(dbg.contains("MatchTable"), "Debug missing: {dbg}");
        assert!(
            scoped_inner(&table).downcast_ref::<MatchTable>().is_some(),
            "as_any downcasts to MatchTable"
        );
        assert_eq!(table.table_type(), TableType::Base);
    }

    #[test]
    fn match_tvf_bad_arg_types_error() {
        let st = demo();
        // Non-string column literal.
        assert!(
            st.reader()
                .expect("reader")
                .query_sql("SELECT _id FROM token_match(5, 'rust')")
                .is_err(),
            "non-string column must error"
        );
        // Bad mode value (third arg).
        assert!(
            st.reader()
                .expect("reader")
                .query_sql("SELECT _id FROM token_match('title', 'rust', 'xor')")
                .is_err(),
            "invalid bool mode must error"
        );
    }

    /// Superfiles of the hourly match table, one commit each, hours ascending.
    const HOURLY_FILES: i64 = 24;
    /// Leading hours the rare monument is viewed in.
    const MONUMENT_HOURS: i64 = 5;
    /// Filler pages per hour.
    const HOURLY_FILLER: usize = 20;

    /// A page-view log: per superfile, "Zyzzyva" in two languages, the
    /// monument in the first hours, and filler, every row of superfile `i`
    /// at hour `file_hours[i]` — so `hour` orders the superfiles as time
    /// orders a log's. With `null_hour_in` naming a superfile, `hour` is
    /// nullable and that superfile's English "Zyzzyva" has no hour. The
    /// table is created in `conn`.
    fn page_view_log(
        conn: Connection,
        file_hours: &[i64],
        null_hour_in: Option<usize>,
    ) -> Connection {
        let schema = Arc::new(Schema::new(vec![
            Field::new("title", DataType::LargeUtf8, false),
            Field::new("lang", DataType::Utf8, false),
            Field::new("hour", DataType::Int64, null_hour_in.is_some()),
        ]));
        let commits: Vec<RecordBatch> = file_hours
            .iter()
            .enumerate()
            .map(|(file, &hour)| {
                let mut titles: Vec<String> = vec!["Zyzzyva".into(), "Zyzzyva".into()];
                let mut langs: Vec<&str> = vec!["en", "de"];
                if hour < MONUMENT_HOURS {
                    titles.push("Hunnestad Monument".into());
                    langs.push("sv");
                }
                for i in 0..HOURLY_FILLER {
                    titles.push(format!("page {hour} {i}"));
                    langs.push("en");
                }
                let mut hours = vec![Some(hour); titles.len()];
                if null_hour_in == Some(file) {
                    hours[0] = None;
                }
                RecordBatch::try_new(
                    Arc::clone(&schema),
                    vec![
                        Arc::new(LargeStringArray::from(
                            titles.iter().map(String::as_str).collect::<Vec<_>>(),
                        )),
                        Arc::new(StringArray::from(langs)),
                        Arc::new(Int64Array::from(hours)),
                    ],
                )
                .expect("batch")
            })
            .collect();
        metered_table_in(conn, &schema, IndexSpec::new().fts("title"), &commits)
    }

    /// One superfile per hour of [`HOURLY_FILES`].
    fn every_hour() -> Vec<i64> {
        (0..HOURLY_FILES).collect()
    }

    /// The page-view log in memory, one superfile per hour.
    fn hourly_conn() -> Connection {
        page_view_log(connect("memory://").expect("connect"), &every_hour(), None)
    }

    /// The `hour`s `sql` returns, in its order.
    fn hours(conn: &Connection, sql: &str) -> Vec<i64> {
        conn.query_sql(sql)
            .expect("query_sql")
            .iter()
            .flat_map(|b| {
                let hours = b
                    .column_by_name("hour")
                    .expect("hour")
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .expect("Int64")
                    .clone();
                hours.values().to_vec()
            })
            .collect()
    }

    /// `ORDER BY hour DESC LIMIT n` over a match opens the newest superfiles
    /// holding a match the `WHERE` keeps, and no more than a window past
    /// them; a second sort key, which the walk does not honour, opens every
    /// one and returns the same hours.
    #[test]
    fn token_match_order_by_time_desc_limit_opens_newest_only() {
        const N: usize = 3;
        let conn = hourly_conn();
        let ordered = format!(
            "SELECT hour, lang FROM token_match('{METERED_TABLE}', 'title', 'zyzzyva') \
             WHERE lang = 'en' ORDER BY hour DESC LIMIT {N}"
        );
        let unordered = format!(
            "SELECT hour, lang FROM token_match('{METERED_TABLE}', 'title', 'zyzzyva') \
             WHERE lang = 'en' ORDER BY hour DESC, lang LIMIT {N}"
        );
        assert_eq!(hours(&conn, &ordered), hours(&conn, &unordered));
        assert_eq!(hours(&conn, &ordered), vec![23, 22, 21]);
        let (rows, opened) = metered_rows(&conn, &ordered);
        assert_eq!(rows, N);
        assert!(
            opened <= (N + ORDERED_WINDOW) as u64,
            "opened {opened} superfiles for the newest {N}"
        );
        let (_, all) = metered_rows(&conn, &unordered);
        assert_eq!(all, HOURLY_FILES as u64, "a second sort key walks them all");
    }

    /// Ascending, through `exact_match`: the oldest superfiles first.
    #[test]
    fn exact_match_order_by_time_asc_limit_opens_oldest_only() {
        const N: usize = 2;
        let conn = hourly_conn();
        let sql = format!(
            "SELECT hour FROM exact_match('{METERED_TABLE}', 'title', 'Hunnestad Monument') \
             ORDER BY hour LIMIT {N}"
        );
        assert_eq!(hours(&conn, &sql), vec![0, 1]);
        let (_, opened) = metered_rows(&conn, &sql);
        assert!(
            opened <= (N + ORDERED_WINDOW) as u64,
            "opened {opened} superfiles for the oldest {N}"
        );
    }

    /// A `WHERE` the walk cannot evaluate from stored columns leaves the
    /// match to every superfile, and the answer as the sort gives it.
    #[test]
    fn order_by_time_under_an_uncheckable_where_walks_every_superfile() {
        let conn = hourly_conn();
        let sql = format!(
            "SELECT hour FROM token_match('{METERED_TABLE}', 'title', 'zyzzyva') \
             WHERE score >= 0 ORDER BY hour DESC LIMIT 2"
        );
        assert_eq!(hours(&conn, &sql), vec![23, 23]);
        let (_, opened) = metered_rows(&conn, &sql);
        assert_eq!(opened, HOURLY_FILES as u64);
    }

    /// The `EXPLAIN` of `sql` over `conn`, every plan line joined.
    fn explain_conn(conn: &Connection, sql: &str) -> String {
        conn.query_sql(&format!("EXPLAIN {sql}"))
            .expect("explain")
            .iter()
            .flat_map(|b| {
                (0..b.num_rows())
                    .map(|i| array_value_to_string(b.column(1), i).expect("plan text"))
                    .collect::<Vec<_>>()
            })
            .collect()
    }

    /// The plan names the order the match walks in.
    #[test]
    fn explain_match_exec_carries_the_order() {
        let conn = hourly_conn();
        let text = explain_conn(
            &conn,
            &format!(
                "SELECT hour FROM token_match('{METERED_TABLE}', 'title', 'zyzzyva') \
                 ORDER BY hour DESC LIMIT 5"
            ),
        );
        assert!(text.contains("order=hour desc fetch=5"), "{text}");
    }

    /// The `column` values `sql` returns as text, in its order; a null is
    /// empty.
    fn column_text(conn: &Connection, sql: &str, column: &str) -> Vec<String> {
        conn.query_sql(sql)
            .expect("query_sql")
            .iter()
            .flat_map(|b| {
                let values = b.column_by_name(column).expect("column");
                (0..values.len())
                    .map(|i| array_value_to_string(values, i).expect("value text"))
                    .collect::<Vec<_>>()
            })
            .collect()
    }

    /// The `column` values `SELECT column FROM token_match(term) filter
    /// ORDER BY order limit` returns, held to the same query with `_id` as
    /// a second sort key, which the walk does not honour.
    fn walked(
        conn: &Connection,
        term: &str,
        filter: &str,
        order: &str,
        limit: &str,
        column: &str,
    ) -> Vec<String> {
        let tvf = format!("token_match('{METERED_TABLE}', 'title', '{term}')");
        let sql = format!("SELECT {column} FROM {tvf} {filter} ORDER BY {order} {limit}");
        let got = column_text(conn, &sql, column);
        let whole = format!("SELECT {column} FROM {tvf} {filter} ORDER BY {order}, _id {limit}");
        assert_eq!(got, column_text(conn, &whole, column), "{sql}");
        got
    }

    /// Text of every hour in `hours`, as [`walked`] returns them.
    fn hour_text(hours: &[i64]) -> Vec<String> {
        hours.iter().map(i64::to_string).collect()
    }

    /// A `WHERE` DataFusion keeps above the scan rather than pushing to it
    /// — a volatile one, one holding a subquery — is not one the walk can
    /// count rows by: it is not taken, and the answer is the sort's.
    #[test]
    fn order_by_time_under_a_where_left_above_the_scan_keeps_its_rows() {
        let conn = hourly_conn();
        for filter in ["WHERE hour + random() * 0 < 20", "WHERE hour < (SELECT 20)"] {
            assert_eq!(
                walked(&conn, "zyzzyva", filter, "hour DESC", "LIMIT 3", "hour"),
                hour_text(&[19, 19, 18]),
                "{filter}"
            );
        }
    }

    /// Superfiles of the typed-column walk test, one hour each.
    const TYPED_FILES: i64 = 12;
    /// Nanoseconds in an hour.
    const NANOS_PER_HOUR: i64 = 3_600_000_000_000;
    /// Views each superfile of the typed-column walk test adds to the last.
    const VIEWS_STEP: u64 = 10;

    /// A walk over a zoned timestamp column, and over an unsigned one, ranks
    /// superfiles by their ranges as it does an `Int64`: it opens the ones
    /// holding the best keys and a window past them, and returns the rows
    /// the full sort does.
    #[test]
    fn order_by_a_timestamp_or_unsigned_column_walks() {
        const N: usize = 3;
        let schema = Arc::new(Schema::new(vec![
            Field::new("title", DataType::LargeUtf8, false),
            Field::new(
                "at",
                DataType::Timestamp(TimeUnit::Nanosecond, Some("UTC".into())),
                false,
            ),
            Field::new("views", DataType::UInt64, false),
        ]));
        let commits: Vec<RecordBatch> = (0..TYPED_FILES)
            .map(|file| {
                let at = file * NANOS_PER_HOUR;
                let views = file as u64 * VIEWS_STEP;
                RecordBatch::try_new(
                    Arc::clone(&schema),
                    vec![
                        Arc::new(LargeStringArray::from(vec!["Zyzzyva", "Zyzzyva"])),
                        Arc::new(
                            TimestampNanosecondArray::from(vec![at, at + 1]).with_timezone("UTC"),
                        ),
                        Arc::new(UInt64Array::from(vec![views, views + 1])),
                    ],
                )
                .expect("batch")
            })
            .collect();
        let conn = metered_table(&schema, IndexSpec::new().fts("title"), &commits);
        for (order, column) in [
            ("at DESC", "at"),
            ("at", "at"),
            ("views DESC", "views"),
            ("views", "views"),
        ] {
            assert_eq!(
                walked(&conn, "zyzzyva", "", order, &format!("LIMIT {N}"), column).len(),
                N,
                "{order}"
            );
            let sql = format!(
                "SELECT {column} FROM token_match('{METERED_TABLE}', 'title', 'zyzzyva') \
                 ORDER BY {order} LIMIT {N}"
            );
            let (rows, opened) = metered_rows(&conn, &sql);
            assert_eq!(rows, N, "{order}");
            assert!(
                opened <= (N + ORDERED_WINDOW) as u64,
                "{order}: opened {opened} of {TYPED_FILES} superfiles for {N} rows"
            );
        }
    }

    /// Day of the superfile written before the retype: later than every day
    /// written after it, so a walk that read its statistics as the new
    /// type's values would rank it last.
    const DAY_BEFORE_RETYPE: i32 = 1000;
    /// Days of the superfiles written after the retype.
    const DAYS_AFTER_RETYPE: [i64; 2] = [1, 2];
    /// Nanoseconds in a day.
    const NANOS_PER_DAY: i64 = 86_400_000_000_000;

    /// A date column retyped to a timestamp leaves its older superfiles'
    /// statistics in days: the walk does not rank by them, and the newest
    /// day is the one the older superfile holds.
    #[test]
    fn order_by_a_retyped_time_column_ignores_stale_statistics() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("title", DataType::LargeUtf8, false),
            Field::new("day", DataType::Date32, false),
        ]));
        let before = titled_batch(
            &schema,
            &["Zyzzyva", "page"],
            Arc::new(Date32Array::from(vec![DAY_BEFORE_RETYPE; 2])),
        );
        let conn = metered_table(&schema, IndexSpec::new().fts("title"), &[before]);
        let nanos = DataType::Timestamp(TimeUnit::Nanosecond, None);
        conn.apply_schema(
            METERED_TABLE,
            &SchemaPatch::new(vec![FieldPatch::named("day").with_type(nanos.clone())]),
            None,
        )
        .expect("retype");
        let retyped = Arc::new(Schema::new(vec![
            Field::new("title", DataType::LargeUtf8, false),
            Field::new("day", nanos, false),
        ]));
        let table = conn.open_table(METERED_TABLE).expect("table");
        for day in DAYS_AFTER_RETYPE {
            let at = TimestampNanosecondArray::from(vec![day * NANOS_PER_DAY; 2]);
            table
                .append(
                    &titled_batch(&retyped, &["Zyzzyva", "page"], Arc::new(at)),
                    None,
                )
                .expect("append");
        }
        let got = walked(&conn, "zyzzyva", "", "day DESC", "LIMIT 1", "day");
        assert_eq!(got.len(), 1);
    }

    /// A pushed `WHERE` the match cannot compile is no `WHERE` the walk can
    /// count rows by: it takes none, and every match comes back for the
    /// filter above to judge.
    #[test]
    fn an_order_under_a_where_that_does_not_compile_walks_every_superfile() {
        let conn = hourly_conn();
        let reader = Arc::new(
            conn.open_table(METERED_TABLE)
                .expect("table")
                .local_handle()
                .reader()
                .expect("reader"),
        );
        let scalar_schema = reader.manifest().scalar_schema();
        let output_schema = output_schema_with_score(&scalar_schema);
        let exec = MatchExec::try_new(
            Arc::clone(&reader),
            "title".into(),
            MatchQuery::Token {
                query: "zyzzyva".into(),
                mode: BoolMode::Or,
                min_should_match: 0,
            },
            scalar_schema,
            output_schema,
            None,
        )
        .expect("try_new")
        .with_filters(vec![col("ghost").eq(lit(1_i64))])
        .with_order(Some(OrderHint {
            column: "hour".into(),
            descending: true,
            fetch: 1,
        }));
        let batches = reader
            .block_on(collect(Arc::new(exec), Arc::new(TaskContext::default())))
            .expect("rows");
        let rows: usize = batches.iter().map(RecordBatch::num_rows).sum();
        assert_eq!(rows, 2 * HOURLY_FILES as usize);
    }

    /// A sort the walk cannot order by — a string column — leaves the
    /// match unmarked: the plan names no order, and the answer is the
    /// sort's.
    #[test]
    fn order_by_a_column_the_walk_cannot_order_marks_no_order() {
        let conn = hourly_conn();
        assert_eq!(
            walked(&conn, "zyzzyva", "", "lang", "LIMIT 5", "lang"),
            vec!["de".to_owned(); 5]
        );
        let plan = explain_conn(
            &conn,
            &format!(
                "SELECT lang FROM token_match('{METERED_TABLE}', 'title', 'zyzzyva') \
                 ORDER BY lang LIMIT 5"
            ),
        );
        assert!(
            plan.contains("MatchExec") && !plan.contains("order="),
            "{plan}"
        );
    }

    /// A limit landing among rows tied on the sort key, two superfiles of
    /// the same newest hour: the walk opens both and returns tied rows.
    #[test]
    fn a_limit_landing_mid_tie_across_superfiles_returns_tied_rows() {
        let newest = HOURLY_FILES - 1;
        let mut file_hours = every_hour();
        file_hours.push(newest);
        let conn = page_view_log(connect("memory://").expect("connect"), &file_hours, None);
        // Four "Zyzzyva" rows hold the newest hour, two in each superfile.
        assert_eq!(
            walked(&conn, "zyzzyva", "", "hour DESC", "LIMIT 3", "hour"),
            hour_text(&[newest; 3])
        );
        // The English ones are one per superfile.
        assert_eq!(
            walked(
                &conn,
                "zyzzyva",
                "WHERE lang = 'en'",
                "hour DESC",
                "LIMIT 2",
                "hour"
            ),
            hour_text(&[newest; 2])
        );
    }

    /// An offset is part of the sort's fetch: the walk keeps enough rows
    /// for the rows it skips and the rows it returns.
    #[test]
    fn order_by_time_with_an_offset_skips_the_newest() {
        let conn = hourly_conn();
        let sql_tail = "LIMIT 2 OFFSET 3";
        assert_eq!(
            walked(&conn, "zyzzyva", "", "hour DESC", sql_tail, "hour"),
            hour_text(&[22, 21])
        );
        let plan = explain_conn(
            &conn,
            &format!(
                "SELECT hour FROM token_match('{METERED_TABLE}', 'title', 'zyzzyva') \
                 ORDER BY hour DESC {sql_tail}"
            ),
        );
        assert!(plan.contains("order=hour desc fetch=5"), "{plan}");
    }

    /// Deleted matches place no row: with the newest hours' matches
    /// deleted, the walk goes on to the hours below them.
    #[test]
    fn order_by_time_leaves_out_deleted_matches() {
        // A delete needs storage.
        let dir = TempDir::new().expect("tempdir");
        let conn = page_view_log(
            connect(dir.path().to_str().expect("utf8 path")).expect("connect"),
            &every_hour(),
            None,
        );
        conn.open_table(METERED_TABLE)
            .expect("table")
            .delete(
                col("title")
                    .eq(lit("Zyzzyva"))
                    .and(col("hour").gt_eq(lit(22_i64))),
            )
            .expect("delete");
        assert_eq!(
            walked(&conn, "zyzzyva", "", "hour DESC", "LIMIT 3", "hour"),
            hour_text(&[21, 21, 20])
        );
    }

    /// The superfile whose English "Zyzzyva" has no hour.
    const FILE_WITH_A_NULL_HOUR: usize = 5;

    /// A null in the sort column sorts first under a descending sort,
    /// outside every superfile's range: the walk opens every superfile.
    #[test]
    fn order_by_a_column_holding_a_null_puts_it_first() {
        let conn = page_view_log(
            connect("memory://").expect("connect"),
            &every_hour(),
            Some(FILE_WITH_A_NULL_HOUR),
        );
        let mut want = vec![String::new()];
        want.extend(hour_text(&[23, 23]));
        assert_eq!(
            walked(&conn, "zyzzyva", "", "hour DESC", "LIMIT 3", "hour"),
            want
        );
    }

    /// A term no row holds returns nothing under the walk.
    #[test]
    fn order_by_time_over_no_match_is_empty() {
        let conn = hourly_conn();
        assert!(walked(&conn, "nothingatall", "", "hour DESC", "LIMIT 3", "hour").is_empty());
    }

    /// A sort column whose range spans the same values in every superfile:
    /// no superfile can be passed, but the walk still runs, keeping only the
    /// rows that can place, with the same answer as the plan without it.
    #[test]
    fn order_by_a_column_overlapping_in_every_superfile_walks() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("title", DataType::LargeUtf8, false),
            Field::new("hour", DataType::Int64, false),
        ]));
        let commits: Vec<RecordBatch> = (0..OVERLAPPING_FILES)
            .map(|file| {
                RecordBatch::try_new(
                    Arc::clone(&schema),
                    vec![
                        Arc::new(LargeStringArray::from(vec!["Zyzzyva", "Zyzzyva"])),
                        Arc::new(Int64Array::from(vec![0, OVERLAPPING_TOP + file])),
                    ],
                )
                .expect("batch")
            })
            .collect();
        let conn = metered_table_in(
            connect("memory://").expect("connect"),
            &schema,
            IndexSpec::new().fts("title"),
            &commits,
        );
        assert!(walks_by_hour(&conn), "overlapping ranges walk too");
        walked(&conn, "zyzzyva", "", "hour DESC", "LIMIT 3", "hour");
        assert!(
            walks_by_hour(&hourly_conn()),
            "superfiles of one hour each walk"
        );
    }

    /// Rows per superfile of the overlapping-walk tests.
    const OVERLAPPING_ROWS: i64 = 200;
    /// Hours the overlapping-walk tests spread their rows over, the same in
    /// every superfile.
    const OVERLAPPING_HOURS: i64 = 500;
    /// The `LIMIT` of the overlapping-walk tests.
    const OVERLAPPING_FETCH: usize = 3;

    /// The hour of `row` in superfile `file`: distinct within a superfile,
    /// overlapping across them.
    fn spread_hour(file: i64, row: i64) -> i64 {
        (row * 7 + file * 13) % OVERLAPPING_HOURS
    }

    /// `conn` with [`OVERLAPPING_FILES`] superfiles of [`OVERLAPPING_ROWS`]
    /// rows matching "Zyzzyva", row `row` of superfile `file` at
    /// `hour(file, row)`.
    fn overlapping_conn(conn: Connection, hour: impl Fn(i64, i64) -> Option<i64>) -> Connection {
        let schema = Arc::new(Schema::new(vec![
            Field::new("title", DataType::LargeUtf8, false),
            Field::new("hour", DataType::Int64, true),
        ]));
        let commits: Vec<RecordBatch> = (0..OVERLAPPING_FILES)
            .map(|file| {
                let rows = 0..OVERLAPPING_ROWS;
                RecordBatch::try_new(
                    Arc::clone(&schema),
                    vec![
                        Arc::new(LargeStringArray::from_iter_values(
                            rows.clone().map(|_| "Zyzzyva"),
                        )),
                        Arc::new(Int64Array::from_iter(rows.map(|row| hour(file, row)))),
                    ],
                )
                .expect("batch")
            })
            .collect();
        metered_table_in(conn, &schema, IndexSpec::new().fts("title"), &commits)
    }

    /// Every [`spread_hour`], best first.
    fn spread_hours_desc() -> Vec<i64> {
        let mut every: Vec<i64> = (0..OVERLAPPING_FILES)
            .flat_map(|file| (0..OVERLAPPING_ROWS).map(move |row| spread_hour(file, row)))
            .collect();
        every.sort_unstable_by(|a, b| b.cmp(a));
        every
    }

    /// The order `ORDER BY hour DESC LIMIT fetch` builds over the metered
    /// table, if any.
    fn hour_order(conn: &Connection, fetch: usize) -> Option<MatchOrder> {
        let reader = conn
            .open_table(METERED_TABLE)
            .expect("table")
            .local_handle()
            .reader()
            .expect("reader");
        let output_schema = output_schema_with_score(&reader.manifest().scalar_schema());
        MatchOrder::new(&reader, "hour", true, fetch, &[], &output_schema).expect("order")
    }

    /// Rows deleted before the match are not in its hits, so a deleted row
    /// holding the best key never raises the floor: the rows after it still
    /// place.
    #[test]
    fn an_overlapping_walk_leaves_out_a_deleted_top_row() {
        // A delete needs storage.
        let dir = TempDir::new().expect("tempdir");
        let conn = overlapping_conn(
            connect(dir.path().to_str().expect("utf8 path")).expect("connect"),
            |file, row| Some(spread_hour(file, row)),
        );
        let every = spread_hours_desc();
        let top = every[0];
        conn.open_table(METERED_TABLE)
            .expect("table")
            .delete(col("hour").eq(lit(top)))
            .expect("delete");
        let live: Vec<i64> = every.into_iter().filter(|&h| h != top).collect();
        assert_eq!(
            walked(&conn, "zyzzyva", "", "hour DESC", "LIMIT 3", "hour"),
            hour_text(&live[..OVERLAPPING_FETCH])
        );
    }

    /// Rows with no key are never dropped: under `DESC` nulls sort first, so
    /// they are the answer; under `ASC` they sort last and the best keys are.
    #[test]
    fn an_overlapping_walk_keeps_rows_with_no_key() {
        // Every tenth row of each superfile has no hour.
        let conn = overlapping_conn(connect("memory://").expect("connect"), |file, row| {
            (row % 10 != 0).then(|| spread_hour(file, row))
        });
        assert_eq!(
            walked(&conn, "zyzzyva", "", "hour DESC", "LIMIT 3", "hour"),
            vec![String::new(); OVERLAPPING_FETCH],
            "nulls first under DESC"
        );
        let mut keyed: Vec<i64> = (0..OVERLAPPING_FILES)
            .flat_map(|file| {
                (0..OVERLAPPING_ROWS)
                    .filter(|row| row % 10 != 0)
                    .map(move |row| spread_hour(file, row))
            })
            .collect();
        keyed.sort_unstable();
        assert_eq!(
            walked(&conn, "zyzzyva", "", "hour ASC", "LIMIT 3", "hour"),
            hour_text(&keyed[..OVERLAPPING_FETCH])
        );
    }

    /// With few distinct keys the best one is held by many rows in every
    /// superfile. Each superfile hands up at most `LIMIT` of them, and a
    /// `LIMIT` ending inside a group of ties, or past it, still gets the
    /// full sort's keys.
    #[test]
    fn an_overlapping_walk_keeps_enough_ties_at_the_floor() {
        const KEYS: i64 = 5;
        let conn = overlapping_conn(connect("memory://").expect("connect"), |_, row| {
            Some(row % KEYS)
        });
        let mut every: Vec<i64> = (0..OVERLAPPING_FILES)
            .flat_map(|_| (0..OVERLAPPING_ROWS).map(|row| row % KEYS))
            .collect();
        every.sort_unstable_by(|a, b| b.cmp(a));
        let top_ties = every.iter().filter(|&&h| h == KEYS - 1).count();
        for limit in [OVERLAPPING_FETCH, top_ties + 7] {
            assert_eq!(
                walked(
                    &conn,
                    "zyzzyva",
                    "",
                    "hour DESC",
                    &format!("LIMIT {limit}"),
                    "hour"
                ),
                hour_text(&every[..limit]),
                "LIMIT {limit}"
            );
        }
    }

    /// A walk over overlapping ranges hands up at most `LIMIT` rows per
    /// superfile, whether its keys are distinct or all the same.
    #[test]
    fn an_overlapping_walk_hands_up_at_most_fetch_rows_a_superfile() {
        let distinct = |file, row| Some(spread_hour(file, row));
        let tied = |_, _| Some(1);
        for (name, conn) in [
            (
                "distinct",
                overlapping_conn(connect("memory://").expect("connect"), distinct),
            ),
            (
                "tied",
                overlapping_conn(connect("memory://").expect("connect"), tied),
            ),
        ] {
            let order = hour_order(&conn, OVERLAPPING_FETCH).expect("an order");
            let reader = conn
                .open_table(METERED_TABLE)
                .expect("table")
                .local_handle()
                .reader()
                .expect("reader");
            let hits = Runtime::new()
                .expect("runtime")
                .block_on(reader.token_match_hits_async(
                    "title",
                    "zyzzyva",
                    BoolMode::Or,
                    0,
                    false,
                    &[],
                    Some(&Arc::new(order)),
                ))
                .expect("hits");
            assert!(
                hits.len() >= OVERLAPPING_FETCH,
                "{name}: {} rows",
                hits.len()
            );
            assert!(
                hits.len() <= OVERLAPPING_FETCH * OVERLAPPING_FILES as usize,
                "{name}: {} of {} rows handed up",
                hits.len(),
                OVERLAPPING_FILES * OVERLAPPING_ROWS
            );
        }
    }

    /// Above [`MAX_OVERLAPPING_FETCH`] a walk that cannot stop early is not
    /// built, and the match runs as it would without one; one that can stop
    /// early is still built.
    #[test]
    fn an_overlapping_walk_past_the_cap_is_not_built() {
        let conn = overlapping_conn(connect("memory://").expect("connect"), |file, row| {
            Some(spread_hour(file, row))
        });
        assert!(hour_order(&conn, MAX_OVERLAPPING_FETCH).is_some());
        assert!(hour_order(&conn, MAX_OVERLAPPING_FETCH + 1).is_none());
        assert!(hour_order(&hourly_conn(), MAX_OVERLAPPING_FETCH + 1).is_some());
        let limit = MAX_OVERLAPPING_FETCH + 1;
        assert_eq!(
            walked(
                &conn,
                "zyzzyva",
                "",
                "hour DESC",
                &format!("LIMIT {limit}"),
                "hour"
            ),
            hour_text(&spread_hours_desc()[..limit.min(spread_hours_desc().len())])
        );
    }

    /// Whether `ORDER BY hour DESC LIMIT 3` walks the metered table's
    /// superfiles in order.
    fn walks_by_hour(conn: &Connection) -> bool {
        let reader = conn
            .open_table(METERED_TABLE)
            .expect("table")
            .local_handle()
            .reader()
            .expect("reader");
        let output_schema = output_schema_with_score(&reader.manifest().scalar_schema());
        let Some(order) =
            MatchOrder::new(&reader, "hour", true, 3, &[], &output_schema).expect("order")
        else {
            return false;
        };
        let units: Vec<(Arc<SuperfileEntry>, ())> = reader
            .manifest()
            .superfiles
            .iter()
            .map(|e| (Arc::clone(e), ()))
            .collect();
        order.best_ranks(&units).is_some()
    }

    /// Superfiles of the overlapping-range test.
    const OVERLAPPING_FILES: i64 = 6;
    /// The top of the overlapping-range test's first superfile's range.
    const OVERLAPPING_TOP: i64 = 1000;

    /// Opens a fan-out may keep in flight, as the window test caps it.
    const WIDEST: usize = 16;
    /// Answered superfiles past which the window test's walk is capped.
    const PAST_WIDEST: usize = 100;

    /// The walk's window grows with the superfiles that have answered, up
    /// to the fan-out's width: a walk that cannot stop early — a selective
    /// `WHERE`, or ranges that overlap in every superfile — does not open
    /// every superfile two at a time.
    #[test]
    fn the_ordered_window_grows_with_the_superfiles_answered() {
        assert_eq!(MatchOrder::window(0, WIDEST), ORDERED_WINDOW);
        assert_eq!(MatchOrder::window(WIDEST / 2, WIDEST), WIDEST / 2);
        assert_eq!(MatchOrder::window(PAST_WIDEST, WIDEST), WIDEST);
    }
}
