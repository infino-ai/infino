// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! BM25 full-text search as DataFusion table-valued functions.
//!
//! `bm25_search(column, query, k [, mode [, min_should_match]])` and
//! `bm25_search_prefix(column, prefix, k)` register via `register_udtf`
//! and lower to [`Bm25Exec`], a custom `ExecutionPlan` that calls the
//! existing async BM25 kernels
//! ([`SupertableReader::bm25_search`](crate::supertable::handle::SupertableReader::bm25_search)
//! / `bm25_search_prefix`) inside `execute()` and resolves
//! each [`SuperfileHit`](crate::supertable::query::SuperfileHit) to the
//! supertable's `_id` + projected scalar columns + `score` via
//! the shared [`resolve_hits`](super::common::resolve_hits).
//!
//! ## Query shape
//!
//! ```sql
//! SELECT _id, score FROM bm25_search('body', 'error timeout', 10) ORDER BY score DESC;
//! SELECT _id, score FROM bm25_search('body', 'error rust', 10, 'and') ORDER BY score DESC;
//! SELECT _id, score FROM bm25_search('body', 'error rust disk', 10, 'or', 2) ORDER BY score DESC;
//! SELECT _id, score FROM bm25_search_prefix('body', 'err', 10) ORDER BY score DESC;
//! ```
//!
//! `score` is BM25 relevance — **higher is better**, so `ORDER BY score
//! DESC` lists the best matches first (the kernels already emit
//! descending). The optional `mode` is `'or'` (default) or `'and'`;
//! prefix search always runs OR over the expanded term set. The optional
//! `min_should_match` keeps only rows holding that many of the query's bare
//! words under `'or'`, a repeated word counted each time.
//!
//! ## `WHERE` on the function
//!
//! A `WHERE` over the function's output means *the top k among rows
//! satisfying the predicate*, never the predicate applied to a global
//! top-k. Filters are reported `Inexact`, so DataFusion hands them to
//! `scan` and keeps a `FilterExec` above. `bm25_search` lowers them to a
//! [`CandidateScope`](crate::supertable::query::candidate::CandidateScope):
//! the superfiles the manifest statistics and term blooms keep, and —
//! when an FTS-indexed column bounds the rows — the candidate rows the
//! kernel admits into its heap. The function then ranks within the scope,
//! applies the exact predicate to the rows it gets, and widens the search
//! until `k` survive or the fill's ceiling is reached
//! ([`fill_ceiling`]). Stopped short at a ceiling below the table's
//! size, the rows the predicate keeps may rank below everything it looked
//! at: the function then ranks once more within the rows the query's
//! terms match ([`SupertableReader::match_scope`]), checking the predicate
//! on each superfile's best-scoring rows as the search reaches them
//! ([`SupertableReader::bm25_search_checked_async`]), so the answer is the
//! top `k` among matching rows however deep they rank, and the predicate
//! is decoded only for rows that could place. A predicate that
//! cannot be evaluated before ranking (one on `score`) keeps what the
//! widening found. A `LIKE` that takes a walk of whole dictionaries bounds
//! nothing at first ([`SearchPlans`]): the search's best hits are checked
//! against its text, and the walk runs only when they come back short and
//! the search matches more rows than are cheap to read. `bm25_search_prefix` takes the widening alone.

use std::{fmt, sync::Arc};

use arrow_array::RecordBatch;
use arrow_schema::SchemaRef;
use async_trait::async_trait;
use datafusion::{
    catalog::{Session, TableFunctionArgs, TableFunctionImpl, TableProvider},
    common::{Statistics, tree_node::TreeNodeRecursion},
    error::{DataFusionError, Result as DfResult},
    execution::{TaskContext, context::SessionContext},
    logical_expr::{Expr, TableProviderFilterPushDown, TableType},
    physical_expr::{EquivalenceProperties, PhysicalExpr},
    physical_plan::{
        DisplayAs, DisplayFormatType, ExecutionPlan, Partitioning, PlanProperties,
        SendableRecordBatchStream,
        execution_plan::{Boundedness, EmissionType},
        stream::RecordBatchStreamAdapter,
    },
};

use crate::{
    superfile::fts::reader::{Bm25SearchOptions, BoolMode},
    supertable::{
        error::QueryError,
        handle::{SupertableReader, WeakReader},
        query::{
            SuperfileHit,
            candidate::RankScope,
            exec::common::{
                Arity, PushedPredicate, RowCheck, SCORE_COLUMN, SearchPlans, arg_to_string,
                arg_to_usize, fill_ceiling, fill_top_k_within, live_reader,
                output_schema_with_score, scope_to_call, top_k_statistics, traced_tvf,
                widening_ended_short,
            },
            json_field::JsonField,
        },
    },
    utils::trace::detail_span,
};

/// SQL name for the term-based BM25 TVF.
pub(crate) const BM25_SEARCH_UDTF: &str = "bm25_search";
/// SQL name for the prefix BM25 TVF.
pub(crate) const BM25_PREFIX_UDTF: &str = "bm25_search_prefix";

/// Arguments of `bm25_search(column, query, k)`; the optional `mode` makes
/// it `bm25_search(column, query, k, mode)`.
pub(crate) const BM25_SEARCH_ARITY: Arity = Arity {
    min: 3,
    max: 5,
    arguments: "column, query, k[, mode[, min_should_match]]",
};
/// Arguments of `bm25_search_prefix(column, prefix, k)`.
pub(crate) const BM25_PREFIX_SEARCH_ARITY: Arity = Arity {
    min: 3,
    max: 3,
    arguments: "column, prefix, k",
};

/// Register `bm25_search` + `bm25_search_prefix` on `ctx`, bound to
/// the query's pinned `reader` + scalar `schema`. Called from
/// [`Supertable::query_sql`](crate::supertable::handle::Supertable::query_sql).
pub(crate) fn register_bm25(
    ctx: &SessionContext,
    reader: Arc<SupertableReader>,
    scalar_schema: SchemaRef,
) {
    ctx.register_udtf(
        BM25_SEARCH_UDTF,
        Arc::new(Bm25SearchFunc::new(
            Arc::clone(&reader),
            Arc::clone(&scalar_schema),
        )),
    );
    ctx.register_udtf(
        BM25_PREFIX_UDTF,
        Arc::new(Bm25PrefixFunc::new(reader, scalar_schema)),
    );
}

/// Which BM25 kernel a `Bm25Exec` invocation runs.
#[derive(Debug, Clone)]
enum Bm25Query {
    /// `bm25_search(col, query, k, mode, min_should_match)`: tokenized
    /// term query.
    Terms {
        query: String,
        mode: BoolMode,
        min_should_match: u32,
    },
    /// `bm25_search_prefix(col, prefix, k)` — last token expanded to
    /// its lex range, OR-scored.
    Prefix { prefix: String },
}

/// `TableFunctionImpl` for `bm25_search`.
#[derive(Debug)]
pub(crate) struct Bm25SearchFunc {
    reader: WeakReader,
    scalar_schema: SchemaRef,
    output_schema: SchemaRef,
}

impl Bm25SearchFunc {
    pub(crate) fn new(reader: Arc<SupertableReader>, scalar_schema: SchemaRef) -> Self {
        let output_schema = output_schema_with_score(&scalar_schema);
        Self {
            reader: WeakReader::from_reader(&reader),
            scalar_schema,
            output_schema,
        }
    }
}

impl TableFunctionImpl for Bm25SearchFunc {
    fn call_with_args(&self, args: TableFunctionArgs) -> DfResult<Arc<dyn TableProvider>> {
        let args = args.exprs();
        BM25_SEARCH_ARITY.check(BM25_SEARCH_UDTF, args.len())?;
        let column = arg_to_string(&args[0], "bm25_search column")?;
        let query = arg_to_string(&args[1], "bm25_search query")?;
        let k = arg_to_usize(&args[2], "bm25_search k")?;
        let mode = match args.get(3) {
            Some(expr) => arg_to_bool_mode(expr)?,
            None => BoolMode::Or,
        };
        let min_should_match = match args.get(4) {
            Some(expr) => arg_to_min_should_match(expr, "bm25_search min_should_match")?,
            None => 0,
        };
        let reader = live_reader(&self.reader, "bm25_search")?;
        scope_to_call(
            BM25_SEARCH_UDTF,
            Arc::new(Bm25Table {
                reader,
                column,
                query: Bm25Query::Terms {
                    query,
                    mode,
                    min_should_match,
                },
                k,
                scalar_schema: Arc::clone(&self.scalar_schema),
                output_schema: Arc::clone(&self.output_schema),
            }),
        )
    }
}

/// `TableFunctionImpl` for `bm25_search_prefix`.
#[derive(Debug)]
pub(crate) struct Bm25PrefixFunc {
    reader: WeakReader,
    scalar_schema: SchemaRef,
    output_schema: SchemaRef,
}

impl Bm25PrefixFunc {
    pub(crate) fn new(reader: Arc<SupertableReader>, scalar_schema: SchemaRef) -> Self {
        let output_schema = output_schema_with_score(&scalar_schema);
        Self {
            reader: WeakReader::from_reader(&reader),
            scalar_schema,
            output_schema,
        }
    }
}

impl TableFunctionImpl for Bm25PrefixFunc {
    fn call_with_args(&self, args: TableFunctionArgs) -> DfResult<Arc<dyn TableProvider>> {
        let args = args.exprs();

        BM25_PREFIX_SEARCH_ARITY.check(BM25_PREFIX_UDTF, args.len())?;

        let column = arg_to_string(&args[0], "bm25_search_prefix column")?;
        let prefix = arg_to_string(&args[1], "bm25_search_prefix prefix")?;
        let k = arg_to_usize(&args[2], "bm25_search_prefix k")?;
        let reader = live_reader(&self.reader, "bm25_search_prefix")?;

        scope_to_call(
            BM25_PREFIX_UDTF,
            Arc::new(Bm25Table {
                reader,
                column,
                query: Bm25Query::Prefix { prefix },
                k,
                scalar_schema: Arc::clone(&self.scalar_schema),
                output_schema: Arc::clone(&self.output_schema),
            }),
        )
    }
}

/// One parsed BM25 invocation as a `TableProvider`. `scan` lowers to
/// [`Bm25Exec`]; the TVF's `k` is the top-k bound.
pub(super) struct Bm25Table {
    pub(super) reader: Arc<SupertableReader>,
    column: String,
    query: Bm25Query,
    k: usize,
    scalar_schema: SchemaRef,
    output_schema: SchemaRef,
}

impl fmt::Debug for Bm25Table {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Bm25Table")
            .field("column", &self.column)
            .field("query", &self.query)
            .field("k", &self.k)
            .finish()
    }
}

#[async_trait]
impl TableProvider for Bm25Table {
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
        let exec = Bm25Exec::try_new(
            Arc::clone(&self.reader),
            self.column.clone(),
            self.query.clone(),
            self.k,
            Arc::clone(&self.scalar_schema),
            Arc::clone(&self.output_schema),
            projection.map(<[usize]>::to_vec),
            filters.to_vec(),
        )?;
        Ok(Arc::new(exec))
    }

    /// Report every `WHERE` filter as `Inexact`: DataFusion hands the
    /// predicates to [`scan`](Self::scan), where they scope the search to
    /// the rows that can satisfy them, **and** keeps a `FilterExec` above
    /// the scan that re-applies the exact predicate. Correctness never
    /// depends on the pushdown.
    fn supports_filters_pushdown(
        &self,
        filters: &[&Expr],
    ) -> DfResult<Vec<TableProviderFilterPushDown>> {
        Ok(vec![TableProviderFilterPushDown::Inexact; filters.len()])
    }
}

/// Custom `ExecutionPlan` that runs a BM25 kernel on the query
/// runtime inside `execute()` and emits the resolved `_id` +
/// scalar columns + `score`.
struct Bm25Exec {
    reader: Arc<SupertableReader>,
    column: String,
    query: Bm25Query,
    k: usize,
    /// `WHERE` predicates DataFusion pushed into this scan (reported
    /// `Inexact`); scope the search and fill its `k` in `execute`.
    filters: Vec<Expr>,
    scalar_schema: SchemaRef,
    output_schema: SchemaRef,
    projection: Option<Vec<usize>>,
    projected_schema: SchemaRef,
    cache: Arc<PlanProperties>,
    /// What the planner is told about this search's size, built once:
    /// DataFusion asks on every optimizer pass. See [`top_k_statistics`].
    statistics: Arc<Statistics>,
}

impl Bm25Exec {
    #[allow(clippy::too_many_arguments)]
    fn try_new(
        reader: Arc<SupertableReader>,
        column: String,
        query: Bm25Query,
        k: usize,
        scalar_schema: SchemaRef,
        output_schema: SchemaRef,
        projection: Option<Vec<usize>>,
        filters: Vec<Expr>,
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
        let statistics = top_k_statistics(&projected_schema, k, reader.manifest().n_docs_total());
        Ok(Self {
            reader,
            column,
            query,
            k,
            filters,
            scalar_schema,
            output_schema,
            projection,
            projected_schema,
            cache,
            statistics,
        })
    }

    /// Concise one-line description shared by `Debug` + `DisplayAs`.
    fn describe(&self) -> String {
        match &self.query {
            Bm25Query::Terms {
                mode,
                min_should_match,
                ..
            } => format!(
                "Bm25Exec: kind=search, column={}, k={}, mode={:?}, min_should_match={}",
                self.column, self.k, mode, min_should_match
            ),
            Bm25Query::Prefix { .. } => {
                format!(
                    "Bm25Exec: kind=prefix, column={}, k={}",
                    self.column, self.k
                )
            }
        }
    }
}

impl fmt::Debug for Bm25Exec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.describe())
    }
}

impl DisplayAs for Bm25Exec {
    fn fmt_as(&self, _t: DisplayFormatType, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.describe())
    }
}

impl ExecutionPlan for Bm25Exec {
    fn name(&self) -> &'static str {
        "Bm25Exec"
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

    fn partition_statistics(&self, _partition: Option<usize>) -> DfResult<Arc<Statistics>> {
        Ok(Arc::clone(&self.statistics))
    }

    fn execute(
        &self,
        partition: usize,
        _context: Arc<TaskContext>,
    ) -> DfResult<SendableRecordBatchStream> {
        if partition != 0 {
            return Err(DataFusionError::Internal(format!(
                "Bm25Exec has a single partition; asked for {partition}"
            )));
        }
        let reader = Arc::clone(&self.reader);
        let column = self.column.clone();
        let query = self.query.clone();
        let k = self.k;
        let filters = self.filters.clone();
        let scalar_schema = Arc::clone(&self.scalar_schema);
        let output_schema = Arc::clone(&self.output_schema);
        let projection = self.projection.clone();
        let projected_schema = Arc::clone(&self.projected_schema);

        let fut = async move {
            // What the pushed-down `WHERE` admits: the superfiles the manifest
            // keeps and, under an index-bounded predicate, the documents in each.
            // Prefix search has no scoped kernel (its term set is only known per
            // superfile), so it fills its `k` under the exact predicate alone.
            let predicate = PushedPredicate::compile(&filters, &output_schema);
            // A term search under a `WHERE` that bounds superfiles and can be
            // checked from stored columns ranks within the checked rows once
            // widening comes back short.
            let check = match (&predicate, &query) {
                (Some(predicate), Bm25Query::Terms { .. }) => {
                    RowCheck::new(&reader, predicate, &output_schema)?.map(Arc::new)
                }
                _ => None,
            };
            let checked_when_short = check.is_some() && widening_ended_short(&reader, k, 0);
            let plans = SearchPlans::new(reader.manifest(), &filters, checked_when_short);
            let scope = match &query {
                Bm25Query::Terms {
                    query: text, mode, ..
                } if !filters.is_empty() => {
                    // The search's terms are looked up in the term index while the `WHERE`
                    // finds its files, and the files' postings and length arrays are read while
                    // it resolves its rows, which reads other postings: each round of the search's
                    // reads overlaps one of the scope's.
                    let (superfiles, ()) = tokio::join!(
                        reader.superfiles_a_where_may_match(&filters, &plans.first),
                        reader.prefetch_term_runs(&column, text, *mode),
                    );
                    let superfiles = superfiles?;
                    let (scope, ()) = tokio::join!(
                        reader.rank_scope_over(superfiles.clone(), &plans.first),
                        reader.read_ahead_search(
                            &column,
                            text,
                            *mode,
                            &superfiles,
                            reads_rows(&reader, &output_schema, projection.as_deref()),
                        ),
                    );
                    Some(scope?)
                }
                Bm25Query::Terms { .. } | Bm25Query::Prefix { .. } => None,
            };
            let call = RankedCall {
                reader: &reader,
                column: &column,
                query: &query,
                k,
                predicate: predicate.as_ref(),
                scalar_schema: &scalar_schema,
                output_schema: &output_schema,
                projection: projection.as_deref(),
            };
            // A JSON field's search reads every row it may rank whatever `k`
            // it is asked for. With a check it ranks within the scope and
            // checks the predicate on every row it ranks, so one round fills
            // `k`; otherwise it ranks once, at the ceiling, and each widening
            // round takes a longer prefix of those hits.
            if JsonField::resolve(reader.manifest(), &column)?.is_some() {
                if let (
                    Some(scope),
                    Some(check),
                    Bm25Query::Terms {
                        query: text,
                        mode,
                        min_should_match,
                    },
                ) = (scope.as_ref(), check.as_ref(), &query)
                {
                    return call
                        .checked_rows(scope, Arc::clone(check), text, *mode, *min_should_match)
                        .await;
                }
                return call
                    .rows_ranked_once(
                        scope.as_ref(),
                        checked_when_short,
                        plans.ceiling(&reader, k),
                    )
                    .await;
            }
            // Widen within the scope first, up to the fill's ceiling: the
            // rounds stop as soon as `k` of the kernel's best pass the
            // predicate, which for a predicate most top-ranked rows satisfy
            // is a round or two of the search alone.
            let widened = call
                .rows(
                    scope.as_ref(),
                    checked_when_short,
                    plans.ceiling(&reader, k),
                )
                .await?;
            let (
                Some(scope),
                Some(check),
                Bm25Query::Terms {
                    query: text,
                    mode,
                    min_should_match,
                },
            ) = (scope.as_ref(), check, &query)
            else {
                return Ok(widened);
            };
            if !widening_ended_short(&reader, k, widened.num_rows()) {
                return Ok(widened);
            }
            // Short at the ceiling: rows the predicate keeps may rank below
            // every hit the widening looked at. Rank once within the rows the
            // query's terms match, checking the predicate on each superfile's
            // best rows as the search reaches them.
            let mut matched = reader.match_scope(&column, text, *mode, scope).await?;
            if let Some(walked) = plans.walk_for(reader.manifest(), &matched) {
                let superfiles = reader
                    .superfiles_a_where_may_match(&filters, &walked)
                    .await?;
                let scope = reader.rank_scope_over(superfiles, &walked).await?;
                let widened = call
                    .rows(Some(&scope), true, fill_ceiling(&reader, k))
                    .await?;
                if !widening_ended_short(&reader, k, widened.num_rows()) {
                    return Ok(widened);
                }
                matched = reader.match_scope(&column, text, *mode, &scope).await?;
            }
            call.checked_rows(
                &RankScope::from(matched),
                check,
                text,
                *mode,
                *min_should_match,
            )
            .await
        };

        let span = match &self.query {
            Bm25Query::Terms { .. } => {
                detail_span!(
                    "tvf.bm25_search",
                    k = self.k,
                    rows_out = tracing::field::Empty
                )
            }
            Bm25Query::Prefix { .. } => {
                detail_span!(
                    "tvf.bm25_search_prefix",
                    k = self.k,
                    rows_out = tracing::field::Empty
                )
            }
        };
        let fut = traced_tvf(span, fut);
        let stream = futures::stream::once(fut);
        Ok(Box::pin(RecordBatchStreamAdapter::new(
            projected_schema,
            stream,
        )))
    }
}

/// Whether a search's `projection` of `output_schema` takes columns beyond the id and the score,
/// which its hits' rows are read for after the search.
fn reads_rows(
    reader: &SupertableReader,
    output_schema: &SchemaRef,
    projection: Option<&[usize]>,
) -> bool {
    let fields = output_schema.fields();
    let id = reader.options().id_column.as_str();
    let beyond = |at: usize| {
        fields
            .get(at)
            .is_some_and(|field| field.name() != id && field.name() != SCORE_COLUMN)
    };
    match projection {
        Some(projection) => projection.iter().any(|&at| beyond(at)),
        None => (0..fields.len()).any(beyond),
    }
}

/// One `bm25_search` call's fixed inputs, borrowed by each ranking round
/// [`Bm25Exec::execute`] runs.
struct RankedCall<'a> {
    reader: &'a SupertableReader,
    column: &'a str,
    query: &'a Bm25Query,
    k: usize,
    predicate: Option<&'a PushedPredicate>,
    scalar_schema: &'a SchemaRef,
    output_schema: &'a SchemaRef,
    projection: Option<&'a [usize]>,
}

impl RankedCall<'_> {
    /// Whether the call returns columns beyond the id and the score, which its hits' rows are
    /// read for after the search.
    fn reads_rows(&self) -> bool {
        reads_rows(self.reader, self.output_schema, self.projection)
    }

    /// The kernel's `want` best hits within `scope` (`None` searches the
    /// whole table; the prefix kernel has no scoped form and ignores it).
    async fn hits(
        &self,
        want: usize,
        scope: Option<&RankScope>,
    ) -> Result<Vec<SuperfileHit>, QueryError> {
        match self.query {
            Bm25Query::Terms {
                query,
                mode,
                min_should_match,
            } => {
                self.reader
                    .bm25_search_scoped_async(
                        self.column,
                        query,
                        want,
                        Bm25SearchOptions::new()
                            .with_mode(*mode)
                            .with_min_should_match(*min_should_match)
                            .reading_rows(self.reads_rows())
                            .resolving_ids_after(),
                        scope,
                    )
                    .await
            }
            Bm25Query::Prefix { prefix } => {
                self.reader
                    .bm25_search_prefix_async(self.column, prefix, want, self.reads_rows())
                    .await
            }
        }
    }

    /// The call's `k` rows within `scope` whose hits pass `check`: one round,
    /// since every hit the search returns has passed it.
    async fn checked_rows(
        &self,
        scope: &RankScope,
        check: Arc<RowCheck>,
        text: &str,
        mode: BoolMode,
        min_should_match: u32,
    ) -> DfResult<RecordBatch> {
        fill_top_k_within(
            self.reader,
            self.k,
            self.predicate,
            self.scalar_schema,
            self.output_schema,
            self.projection,
            self.k,
            false,
            |want: usize| {
                self.reader.bm25_search_checked_async(
                    self.column,
                    text,
                    want,
                    Bm25SearchOptions::new()
                        .with_mode(mode)
                        .with_min_should_match(min_should_match)
                        .reading_rows(self.reads_rows())
                        .resolving_ids_after(),
                    scope,
                    Arc::clone(&check),
                )
            },
        )
        .await
    }

    /// [`Self::rows`] for a search whose cost does not depend on how many
    /// hits it is asked for: it runs once, for `ceiling` hits when a
    /// predicate may widen the rounds and for `k` when none does, and each
    /// round takes the first of those hits. A search asked for more hits
    /// returns the fewer it would return for fewer first, in their order, so
    /// a round's prefix is what the round would have asked for.
    async fn rows_ranked_once(
        &self,
        scope: Option<&RankScope>,
        checked_when_short: bool,
        ceiling: usize,
    ) -> DfResult<RecordBatch> {
        let ranked: tokio::sync::OnceCell<Vec<SuperfileHit>> = tokio::sync::OnceCell::new();
        let once = match self.predicate {
            Some(_) => ceiling.max(self.k),
            None => self.k,
        };
        fill_top_k_within(
            self.reader,
            self.k,
            self.predicate,
            self.scalar_schema,
            self.output_schema,
            self.projection,
            ceiling,
            checked_when_short,
            |want: usize| {
                let ranked = &ranked;
                async move {
                    let hits = ranked.get_or_try_init(|| self.hits(once, scope)).await?;
                    Ok(hits[..want.min(hits.len())].to_vec())
                }
            },
        )
        .await
    }

    /// The call's `k` rows within `scope` under the predicate, widening up to
    /// `ceiling` hits a round. With `checked_when_short` the
    /// caller checks the predicate exactly if the rows come back short.
    async fn rows(
        &self,
        scope: Option<&RankScope>,
        checked_when_short: bool,
        ceiling: usize,
    ) -> DfResult<RecordBatch> {
        fill_top_k_within(
            self.reader,
            self.k,
            self.predicate,
            self.scalar_schema,
            self.output_schema,
            self.projection,
            ceiling,
            checked_when_short,
            |want: usize| self.hits(want, scope),
        )
        .await
    }
}

/// Parse an optional `min_should_match` argument: how many of the query's
/// words a match must hold, an integer literal.
pub(crate) fn arg_to_min_should_match(expr: &Expr, what: &str) -> DfResult<u32> {
    let n = arg_to_usize(expr, what)?;
    u32::try_from(n).map_err(|_| DataFusionError::Plan(format!("{what} is too large: {n}")))
}

/// Parse the optional `mode` argument: `'or'` (default) or `'and'`.
pub(crate) fn arg_to_bool_mode(expr: &Expr) -> DfResult<BoolMode> {
    let s = arg_to_string(expr, "bm25_search mode")?;
    match s.to_ascii_lowercase().as_str() {
        "or" => Ok(BoolMode::Or),
        "and" => Ok(BoolMode::And),
        other => Err(DataFusionError::Plan(format!(
            "bm25_search mode must be 'or' or 'and', got '{other}'"
        ))),
    }
}

#[cfg(test)]
mod tests {
    use std::{
        collections::HashSet,
        time::{Duration, Instant},
    };

    use arrow_array::{Array, Float32Array, Int64Array, LargeStringArray, RecordBatch};
    use arrow_schema::{DataType, Field, Schema};
    use datafusion::prelude::{col, lit, upper};
    use rayon::ThreadPoolBuilder;
    use tempfile::TempDir;
    use tokio::task::spawn_blocking;

    use super::*;
    use crate::{
        FieldPatch, SchemaPatch,
        config::{CompactionSettings, OptimizeOptions},
        storage::{LocalFsStorageProvider, StorageProvider},
        superfile::{
            SuperfileReader,
            builder::FtsConfig,
            fts::{analysis::Analyzer, tokenize::MAX_TOKEN_CHARS},
            id_space::Admitted,
        },
        supertable::{
            Supertable, SupertableOptions,
            handle::PausePoint,
            query::{
                candidate::CandidatePlan,
                dispatch::open_reader,
                exec::common::{OVER_FETCH_MIN_CEILING, candidate_plan_for_filters},
                provider::dictionary_walk_pays,
            },
            reader_cache::ReadIntent,
        },
        test_helpers::{lazy_foreground_disk_cache, slow_storage::SlowStorage},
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
            rayon::ThreadPoolBuilder::new()
                .num_threads(1)
                .build()
                .expect("pool"),
        );
        SupertableOptions::new(title_schema(), vec![FtsConfig::new("title")], vec![])
            .expect("valid options")
            .with_writer_pool(pool)
    }

    fn supertable_with_titles(titles: &[&str]) -> Supertable {
        let st = Supertable::create(options_title_fts()).expect("create");
        let mut w = st.writer().expect("writer");
        let arr = LargeStringArray::from(titles.to_vec());
        let batch = RecordBatch::try_new(title_schema(), vec![Arc::new(arr)]).expect("batch");
        w.append(&batch).expect("append");
        w.commit().expect("commit");
        st
    }

    /// Demo corpus: `rust` in docs 0 + 4, `systems` only in doc 4.
    fn demo_corpus() -> Supertable {
        supertable_with_titles(&[
            "rust async runtime",       // 0
            "python data science",      // 1
            "java spring boot",         // 2
            "go routines channels",     // 3
            "rust systems programming", // 4
            "ruby on rails",            // 5
        ])
    }

    fn titles_of(batches: &[RecordBatch]) -> Vec<String> {
        strings_of(batches, "title")
    }

    /// The values of the `LargeUtf8` column `column` in `batches`, in order.
    fn strings_of(batches: &[RecordBatch], column: &str) -> Vec<String> {
        let mut out = Vec::new();
        for b in batches {
            let col = b
                .column_by_name(column)
                .expect("column projected")
                .as_any()
                .downcast_ref::<LargeStringArray>()
                .expect("utf8");
            out.extend((0..col.len()).map(|i| col.value(i).to_string()));
        }
        out
    }

    fn scores_of(batches: &[RecordBatch]) -> Vec<f32> {
        let mut out = Vec::new();
        for b in batches {
            let idx = b.schema().index_of("score").expect("score col");
            let col = b
                .column(idx)
                .as_any()
                .downcast_ref::<Float32Array>()
                .expect("f32");
            for i in 0..col.len() {
                out.push(col.value(i));
            }
        }
        out
    }

    // ---- WHERE on the function: the top-k among rows satisfying it ----

    /// Titles for the pushdown corpora: every row holds `rust`, but the
    /// first `n_strong` rows hold it twice in a two-word title while the
    /// rest hold it once in a five-word title, so BM25 ranks every strong
    /// row above every weak one (tf 2 in a short doc beats tf 1 in a long
    /// doc). A `WHERE` selecting the weak rows is then exactly the case a
    /// post-filtered global top-k gets wrong.
    fn strong_then_weak_titles(n_strong: usize, n_weak: usize) -> Vec<&'static str> {
        let mut titles = vec!["rust rust"; n_strong];
        titles.extend(vec!["rust with four more words"; n_weak]);
        titles
    }

    /// Row count across `batches`.
    fn rows_of(batches: &[RecordBatch]) -> usize {
        batches.iter().map(|b| b.num_rows()).sum()
    }

    /// `title` (FTS) + `category` (FTS, one keyword per row): the predicate
    /// column the index can bound.
    fn options_title_category_fts() -> SupertableOptions {
        let pool = Arc::new(
            rayon::ThreadPoolBuilder::new()
                .num_threads(1)
                .build()
                .expect("pool"),
        );
        let schema = Arc::new(Schema::new(vec![
            Field::new("title", DataType::LargeUtf8, false),
            Field::new("category", DataType::LargeUtf8, false),
        ]));
        SupertableOptions::new(
            schema,
            vec![FtsConfig::new("title"), FtsConfig::new("category")],
            vec![],
        )
        .expect("valid options")
        .with_writer_pool(pool)
    }

    /// Five strong `a` rows above three weak `b` rows.
    fn supertable_title_category() -> Supertable {
        let st = Supertable::create(options_title_category_fts()).expect("create");
        let mut w = st.writer().expect("writer");
        let titles = LargeStringArray::from(strong_then_weak_titles(5, 3));
        let categories = LargeStringArray::from(vec!["a", "a", "a", "a", "a", "b", "b", "b"]);
        let batch = RecordBatch::try_new(
            st.options().schema.clone(),
            vec![Arc::new(titles), Arc::new(categories)],
        )
        .expect("batch");
        w.append(&batch).expect("append");
        w.commit().expect("commit");
        st
    }

    /// `title` (FTS) + `bucket` (Int64, no index): the predicate column
    /// the index cannot bound at all.
    fn options_title_bucket() -> SupertableOptions {
        let pool = Arc::new(
            rayon::ThreadPoolBuilder::new()
                .num_threads(1)
                .build()
                .expect("pool"),
        );
        let schema = Arc::new(Schema::new(vec![
            Field::new("title", DataType::LargeUtf8, false),
            Field::new("bucket", DataType::Int64, false),
        ]));
        SupertableOptions::new(schema, vec![FtsConfig::new("title")], vec![])
            .expect("valid options")
            .with_writer_pool(pool)
    }

    /// One batch of strong rows in `bucket` 0 then weak rows in `bucket` 1.
    fn title_bucket_batch(schema: Arc<Schema>, n_strong: usize, n_weak: usize) -> RecordBatch {
        let titles = LargeStringArray::from(strong_then_weak_titles(n_strong, n_weak));
        let buckets: Vec<i64> = (0..n_strong + n_weak)
            .map(|i| i64::from(i >= n_strong))
            .collect();
        RecordBatch::try_new(
            schema,
            vec![Arc::new(titles), Arc::new(Int64Array::from(buckets))],
        )
        .expect("batch")
    }

    /// Five strong rows in `bucket` 0 above three weak rows in `bucket` 1,
    /// one superfile.
    fn supertable_title_bucket() -> Supertable {
        let st = Supertable::create(options_title_bucket()).expect("create");
        let mut w = st.writer().expect("writer");
        w.append(&title_bucket_batch(st.options().schema.clone(), 5, 3))
            .expect("append");
        w.commit().expect("commit");
        st
    }

    /// The condition the pushdown exists to fix, asserted before every
    /// filtered query below: the unfiltered top-`k` holds none of the rows
    /// the predicate selects, so filtering it afterwards would return
    /// nothing.
    fn assert_unfiltered_top_k_misses(st: &Supertable, k: usize, column: &str, want: &str) {
        let unfiltered = st
            .reader()
            .expect("reader")
            .query_sql(&format!(
                "SELECT {column} FROM bm25_search('title', 'rust', {k})"
            ))
            .expect("unfiltered query_sql");
        let matching = unfiltered
            .iter()
            .map(|b| {
                let idx = b.schema().index_of(column).expect("column");
                (0..b.num_rows())
                    .filter(|&i| {
                        let value = b.column(idx);
                        match value.as_any().downcast_ref::<LargeStringArray>() {
                            Some(s) => s.value(i) == want,
                            None => {
                                let n = value
                                    .as_any()
                                    .downcast_ref::<Int64Array>()
                                    .expect("int64 or large utf8");
                                n.value(i).to_string() == want
                            }
                        }
                    })
                    .count()
            })
            .sum::<usize>();
        assert_eq!(
            matching, 0,
            "guard: the unfiltered top-{k} must hold no {column} = {want} row"
        );
    }

    /// A `WHERE` on an FTS-indexed column: the index bounds the rows, the
    /// kernel ranks only within them, and the function returns exactly the
    /// `k` best matching rows — where a post-filtered global top-k had none.
    #[test]
    fn bm25_search_tvf_where_on_indexed_column_ranks_among_matching() {
        let st = supertable_title_category();
        let k = 3;
        assert_unfiltered_top_k_misses(&st, k, "category", "b");
        let rows = st
            .reader()
            .expect("reader")
            .query_sql(&format!(
                "SELECT title, category, score FROM bm25_search('title', 'rust', {k}) \
                 WHERE category = 'b'"
            ))
            .expect("filtered query_sql");
        assert_eq!(
            rows_of(&rows),
            k,
            "exactly k rows, all satisfying the predicate"
        );
        for b in &rows {
            let idx = b.schema().index_of("category").expect("category");
            let c = b
                .column(idx)
                .as_any()
                .downcast_ref::<LargeStringArray>()
                .expect("utf8");
            for i in 0..b.num_rows() {
                assert_eq!(c.value(i), "b");
            }
        }
        let scores = scores_of(&rows);
        for w in scores.windows(2) {
            assert!(w[0] >= w[1], "still ranked: {scores:?}");
        }
        // An aggregate over the filtered relation counts the matching rows,
        // not the survivors of a global top-k.
        let count = st
            .reader()
            .expect("reader")
            .query_sql(&format!(
                "SELECT COUNT(*) AS n FROM bm25_search('title', 'rust', {k}) WHERE category = 'b'"
            ))
            .expect("count query_sql");
        let n = count[0]
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .expect("count is int64")
            .value(0);
        assert_eq!(n, k as i64);
    }

    /// Rows holding `rust` twice, which BM25 ranks above every weak row.
    /// All of them are deleted in the test below. Deep enough to empty the
    /// first TWO rounds at the `k` used there (10, then 20) — one empty
    /// round catches a fill that reads a short round as exhaustion, two
    /// catch one that reads a flat hit count as exhaustion, and neither
    /// kernel has run out while the weak rows below are still live.
    const N_TOMBSTONED_STRONG: usize = 20;

    /// Live rows the same query matches, more than `k` of them, every one
    /// ranked below the tombstoned rows.
    const N_LIVE_WEAK: usize = 12;

    /// Neither a short round nor a flat hit count means the kernel is out
    /// of candidates: tombstones are subtracted *after* each unit's
    /// `k`-sized heap (`dispatch::fanout_local_hits`), so deleting the
    /// top-scoring hits empties a round on its own, and deleting enough of
    /// them empties several in a row. Either reading ends the fill early
    /// and returns nothing — the same underflow the pushdown exists to
    /// prevent, reached through the delete path.
    #[test]
    fn bm25_search_tvf_where_fills_past_rounds_emptied_by_tombstones() {
        let dir = tempfile::TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let st = Supertable::create(options_title_bucket().with_storage(storage)).expect("create");
        let mut w = st.writer().expect("writer");
        w.append(&title_bucket_batch(
            st.options().schema.clone(),
            N_TOMBSTONED_STRONG,
            N_LIVE_WEAK,
        ))
        .expect("append");
        w.commit().expect("commit");
        drop(w); // release the writer slot so `delete` can acquire it

        let stats = st
            .delete(col("title").eq(lit("rust rust")))
            .expect("delete");
        assert_eq!(stats.matched() as usize, N_TOMBSTONED_STRONG);

        // At this `k` the fill asks for 10 then 20, and every hit in both
        // rounds is a deleted row, so both come back empty before the live
        // rows below are ever reached.
        let k = 10;
        let rows = st
            .reader()
            .expect("reader")
            .query_sql(&format!(
                "SELECT title, bucket, score FROM bm25_search('title', 'rust', {k}) \
                 WHERE bucket = 1"
            ))
            .expect("filtered query_sql");
        assert_eq!(
            rows_of(&rows),
            k,
            "the fill must widen past a round the tombstones emptied"
        );
    }

    /// A `WHERE` on a column with no index: nothing bounds the rows, so
    /// the function applies the exact predicate itself and widens the
    /// search until `k` rows survive.
    #[test]
    fn bm25_search_tvf_where_on_unindexed_column_fills_k() {
        let st = supertable_title_bucket();
        let k = 3;
        assert_unfiltered_top_k_misses(&st, k, "bucket", "1");
        let rows = st
            .reader()
            .expect("reader")
            .query_sql(&format!(
                "SELECT title, bucket FROM bm25_search('title', 'rust', {k}) WHERE bucket = 1"
            ))
            .expect("filtered query_sql");
        assert_eq!(rows_of(&rows), k, "k rows survive after over-fetching");
        for b in &rows {
            let idx = b.schema().index_of("bucket").expect("bucket");
            let v = b
                .column(idx)
                .as_any()
                .downcast_ref::<Int64Array>()
                .expect("int64");
            for i in 0..b.num_rows() {
                assert_eq!(v.value(i), 1);
            }
        }
        // Fewer matching rows than `k` exist: every one of them, no more.
        let all = st
            .reader()
            .expect("reader")
            .query_sql("SELECT bucket FROM bm25_search('title', 'rust', 10) WHERE bucket = 1")
            .expect("filtered query_sql");
        assert_eq!(rows_of(&all), 3, "the table holds three bucket-1 rows");
        // The predicate's column need not be projected for the fill to
        // work — it is decoded for the check and dropped again.
        let titles_only = st
            .reader()
            .expect("reader")
            .query_sql(&format!(
                "SELECT title FROM bm25_search('title', 'rust', {k}) WHERE bucket = 1"
            ))
            .expect("filtered query_sql");
        assert_eq!(rows_of(&titles_only), k);
        assert_eq!(titles_only[0].num_columns(), 1);
    }

    /// Strong rows above the weak ones in the test below: more than the
    /// widening's ceiling lets a small `k` look at, so a fill that only
    /// widens stops with every weak row still below it.
    const N_STRONG_PAST_THE_CEILING: usize = OVER_FETCH_MIN_CEILING + 100;

    /// Weak rows, the only ones the predicate keeps, all ranked below
    /// [`N_STRONG_PAST_THE_CEILING`] strong ones.
    const N_WEAK_PAST_THE_CEILING: usize = 5;

    /// A `WHERE` on a column with no index whose rows rank below the
    /// widening's ceiling: the function finds them anyway, because widening
    /// that stops short at the ceiling makes it check the predicate on the
    /// query's matches and rank within exactly the ones it keeps. Returns
    /// `k` when `k` match, every one when fewer do, and an aggregate counts
    /// all of them.
    #[test]
    fn bm25_search_tvf_where_on_unindexed_column_reaches_rows_below_the_fill_ceiling() {
        let st = Supertable::create(options_title_bucket()).expect("create");
        let mut w = st.writer().expect("writer");
        w.append(&title_bucket_batch(
            st.options().schema.clone(),
            N_STRONG_PAST_THE_CEILING,
            N_WEAK_PAST_THE_CEILING,
        ))
        .expect("append");
        w.commit().expect("commit");
        drop(w);
        assert_unfiltered_top_k_misses(&st, OVER_FETCH_MIN_CEILING, "bucket", "1");

        let k = 3;
        let rows = st
            .reader()
            .expect("reader")
            .query_sql(&format!(
                "SELECT title, bucket, score FROM bm25_search('title', 'rust', {k}) \
                 WHERE bucket = 1"
            ))
            .expect("filtered query_sql");
        assert_eq!(
            rows_of(&rows),
            k,
            "the k best of the rows the predicate keeps"
        );
        assert!(
            titles_of(&rows)
                .iter()
                .all(|t| t == "rust with four more words"),
            "every row is a weak bucket-1 row"
        );
        let scores = scores_of(&rows);
        for w in scores.windows(2) {
            assert!(w[0] >= w[1], "still ranked: {scores:?}");
        }

        let all = st
            .reader()
            .expect("reader")
            .query_sql("SELECT bucket FROM bm25_search('title', 'rust', 10) WHERE bucket = 1")
            .expect("filtered query_sql");
        assert_eq!(
            rows_of(&all),
            N_WEAK_PAST_THE_CEILING,
            "fewer than k match: every one of them, no more"
        );

        let count = st
            .reader()
            .expect("reader")
            .query_sql(
                "SELECT COUNT(*) AS n FROM bm25_search('title', 'rust', 10) WHERE bucket = 1",
            )
            .expect("count query_sql");
        let n = count[0]
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .expect("count is int64")
            .value(0);
        assert_eq!(n, N_WEAK_PAST_THE_CEILING as i64);
    }

    /// Words only one row holds, per row: enough over the table that walking its dictionary
    /// costs more than reading its text.
    const OWN_WORDS: usize = 7;

    #[test]
    fn bm25_search_tvf_where_like_is_the_same_whether_or_not_it_walks() {
        // Every row holds "rust"; "Common" is in each, "Rarely" in the weak rows alone, which
        // rank below the ceiling, and "few" in three rows.
        // - "common" fills `k` from the best hits; "rarely" and "few" come back short.
        // - Without words of their own the rows' dictionary is small, so it is walked. With them
        //   it is not, and the text of the rows the search matches is read.
        // This test pins that each path returns every live row it should.
        for own_words in [0, OWN_WORDS] {
            let dir = TempDir::new().expect("tempdir");
            let storage: Arc<dyn StorageProvider> =
                Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
            let st =
                Supertable::create(options_title_bucket().with_storage(storage)).expect("create");
            let mut titles = vec!["rust rust Common"; N_STRONG_PAST_THE_CEILING];
            titles.extend(vec![
                "rust four words Common Rarely";
                N_WEAK_PAST_THE_CEILING
            ]);
            titles.extend([
                "few rust Common",
                "few rust Common Rarely",
                "few rust Common",
            ]);
            let n = titles.len() as i64;
            let titles = titles.iter().enumerate().map(|(row, title)| {
                let own: String = (0..own_words).map(|w| format!(" w{row}x{w}")).collect();
                format!("{title}{own}")
            });
            let batch = RecordBatch::try_new(
                st.options().schema.clone(),
                vec![
                    Arc::new(LargeStringArray::from_iter_values(titles)),
                    Arc::new(Int64Array::from_iter_values(0..n)),
                ],
            )
            .expect("batch");
            let mut w = st.writer().expect("writer");
            w.append(&batch).expect("append");
            w.commit().expect("commit");
            drop(w);
            // The last row holds "few" and "common".
            st.delete(col("bucket").eq(lit(n - 1))).expect("delete");
            let reader = st.reader().expect("reader");
            let walks = |rows| dictionary_walk_pays(reader.manifest(), "title", rows);
            assert_eq!(walks(Some(3)), own_words == 0);
            assert_eq!(walks(None), own_words == 0);
            for (search, word, k, want) in [
                ("rust", "common", 10, 10),
                ("rust", "rarely", 3, 3),
                ("rust", "rarely", 10, N_WEAK_PAST_THE_CEILING + 1),
                ("rust", "absent", 10, 0),
                ("few", "rarely", 10, 1),
                ("few", "common", 10, 2),
            ] {
                for predicate in [
                    format!("lower(title) LIKE '%{word}%'"),
                    format!("title ILIKE '%{word}%'"),
                    format!("lower(title) LIKE '%{word}%' OR title LIKE '%nowhere%'"),
                ] {
                    let what = format!("{own_words} own words, {search} {k} {predicate}");
                    let rows = reader
                        .query_sql(&format!(
                            "SELECT title, score FROM bm25_search('title', '{search}', {k}) \
                             WHERE {predicate}"
                        ))
                        .expect("filtered query_sql");
                    assert_eq!(rows_of(&rows), want, "{what}");
                    assert!(
                        titles_of(&rows)
                            .iter()
                            .all(|title| title.to_lowercase().contains(word)),
                        "{what}"
                    );
                }
            }
        }
    }

    /// Weak rows in the first superfile of the spread case below.
    const N_WEAK_IN_FIRST: usize = 2;

    /// Strong rows only, in the spread case's middle superfile: it holds no
    /// row the predicate keeps.
    const N_STRONG_ONLY: usize = 50;

    /// Weak rows in the spread case's last superfile.
    const N_WEAK_IN_LAST: usize = 3;

    /// `bm25_search('title', 'rust', k) WHERE {predicate}`'s rows, `title`
    /// and `score` projected.
    fn filtered(st: &Supertable, k: usize, predicate: &str) -> Vec<RecordBatch> {
        st.reader()
            .expect("reader")
            .query_sql(&format!(
                "SELECT title, score FROM bm25_search('title', 'rust', {k}) WHERE {predicate}"
            ))
            .expect("filtered query_sql")
    }

    /// The rows past the ceiling spread over several superfiles, one of
    /// which holds none of them: the exact pass checks each superfile's
    /// matches and ranks across all of them.
    #[test]
    fn bm25_search_tvf_where_reaches_rows_past_the_ceiling_across_superfiles() {
        let st = Supertable::create(options_title_bucket()).expect("create");
        let schema = st.options().schema.clone();
        for (strong, weak) in [
            (N_STRONG_PAST_THE_CEILING, N_WEAK_IN_FIRST),
            (N_STRONG_ONLY, 0),
            (0, N_WEAK_IN_LAST),
        ] {
            let mut w = st.writer().expect("writer");
            w.append(&title_bucket_batch(Arc::clone(&schema), strong, weak))
                .expect("append");
            w.commit().expect("commit");
        }
        let k = 3;
        assert_eq!(
            titles_of(&filtered(&st, k, "bucket = 1")),
            vec!["rust with four more words"; k],
            "the k best weak rows"
        );
        let past_every_match = N_WEAK_IN_FIRST + N_WEAK_IN_LAST + 1;
        assert_eq!(
            rows_of(&filtered(&st, past_every_match, "bucket = 1")),
            N_WEAK_IN_FIRST + N_WEAK_IN_LAST,
            "every weak row, from both superfiles that hold one"
        );
    }

    /// `title` (FTS) + `category` (FTS) + `bucket` (Int64, no index): a
    /// predicate on both bounds the scope by `category` and leaves `bucket`
    /// to the exact pass.
    fn options_title_category_bucket() -> SupertableOptions {
        let pool = Arc::new(
            rayon::ThreadPoolBuilder::new()
                .num_threads(1)
                .build()
                .expect("pool"),
        );
        let schema = Arc::new(Schema::new(vec![
            Field::new("title", DataType::LargeUtf8, false),
            Field::new("category", DataType::LargeUtf8, false),
            Field::new("bucket", DataType::Int64, false),
        ]));
        SupertableOptions::new(
            schema,
            vec![FtsConfig::new("title"), FtsConfig::new("category")],
            vec![],
        )
        .expect("valid options")
        .with_writer_pool(pool)
    }

    /// Weak `bucket` 1 rows outside the category the bounded case selects:
    /// the scope leaves them out, so they must never come back.
    const N_WEAK_OTHER_CATEGORY: usize = 4;

    /// A predicate on an indexed column and a column with no index: the
    /// indexed one bounds the scope, widening within it stops short at the
    /// ceiling, and the exact pass checks the other column on the query's
    /// matches inside that scope only.
    #[test]
    fn bm25_search_tvf_where_past_the_ceiling_within_a_bounded_scope() {
        let st = Supertable::create(options_title_category_bucket()).expect("create");
        let n_in = N_STRONG_PAST_THE_CEILING + N_WEAK_PAST_THE_CEILING;
        let n = n_in + N_WEAK_OTHER_CATEGORY;
        let mut titles =
            strong_then_weak_titles(N_STRONG_PAST_THE_CEILING, N_WEAK_PAST_THE_CEILING);
        titles.extend(vec!["rust with four more words"; N_WEAK_OTHER_CATEGORY]);
        let categories: Vec<&str> = (0..n).map(|i| if i < n_in { "b" } else { "a" }).collect();
        let buckets: Vec<i64> = (0..n)
            .map(|i| i64::from(i >= N_STRONG_PAST_THE_CEILING))
            .collect();
        let batch = RecordBatch::try_new(
            st.options().schema.clone(),
            vec![
                Arc::new(LargeStringArray::from(titles)),
                Arc::new(LargeStringArray::from(categories)),
                Arc::new(Int64Array::from(buckets)),
            ],
        )
        .expect("batch");
        let mut w = st.writer().expect("writer");
        w.append(&batch).expect("append");
        w.commit().expect("commit");
        drop(w);

        let rows = st
            .reader()
            .expect("reader")
            .query_sql(&format!(
                "SELECT category, bucket FROM bm25_search('title', 'rust', {}) \
                 WHERE category = 'b' AND bucket = 1",
                N_WEAK_PAST_THE_CEILING + 1
            ))
            .expect("filtered query_sql");
        assert_eq!(
            rows_of(&rows),
            N_WEAK_PAST_THE_CEILING,
            "every weak row of the category, none of the other"
        );
        for b in &rows {
            let idx = b.schema().index_of("category").expect("category");
            let c = b
                .column(idx)
                .as_any()
                .downcast_ref::<LargeStringArray>()
                .expect("utf8");
            for i in 0..b.num_rows() {
                assert_eq!(c.value(i), "b");
            }
        }
    }

    /// An `IS NULL` on a column the table gained after its first superfile
    /// was written: that superfile has no such column, its rows read as
    /// null, and the exact pass must read them so rather than as missing.
    #[test]
    fn bm25_search_tvf_where_is_null_reaches_a_superfile_older_than_its_column() {
        let st = Supertable::create(options_title_bucket()).expect("create");
        let mut w = st.writer().expect("writer");
        w.append(&title_bucket_batch(
            st.options().schema.clone(),
            0,
            N_WEAK_PAST_THE_CEILING,
        ))
        .expect("append");
        w.commit().expect("commit");
        drop(w);
        st.apply_schema(
            &SchemaPatch::new(vec![
                FieldPatch::named("note")
                    .with_type(DataType::Int64)
                    .with_nullable(true),
            ]),
            None,
        )
        .expect("add the column");

        let schema = Arc::new(Schema::new(vec![
            Field::new("title", DataType::LargeUtf8, false),
            Field::new("bucket", DataType::Int64, false),
            Field::new("note", DataType::Int64, true),
        ]));
        let strong = title_bucket_batch(
            Arc::new(Schema::new(vec![
                Field::new("title", DataType::LargeUtf8, false),
                Field::new("bucket", DataType::Int64, false),
            ])),
            N_STRONG_PAST_THE_CEILING,
            0,
        );
        let notes = Int64Array::from(vec![0_i64; N_STRONG_PAST_THE_CEILING]);
        let strong = RecordBatch::try_new(
            schema,
            vec![
                Arc::clone(strong.column(0)),
                Arc::clone(strong.column(1)),
                Arc::new(notes),
            ],
        )
        .expect("batch with the new column");
        let mut w = st.writer().expect("writer");
        w.append(&strong).expect("append");
        w.commit().expect("commit");
        drop(w);

        let k = 3;
        assert_eq!(
            titles_of(&filtered(&st, k, "note IS NULL")),
            vec!["rust with four more words"; k],
            "the k best rows of the superfile older than the column"
        );
    }

    /// Rows holding the rare term the cost case below searches for.
    const N_RARE: usize = 3;

    /// Of the [`N_RARE`] rows, how many the predicate keeps.
    const N_RARE_KEPT: usize = 2;

    /// A rare term under a predicate no index bounds, in a table larger than
    /// the ceiling: widening stops short, and the exact pass checks the
    /// predicate on the term's few matches, never on the rest of the table,
    /// which it would have to decode a column of to check.
    #[test]
    fn bm25_search_tvf_where_on_a_rare_term_checks_only_its_matches() {
        let st = Supertable::create(options_title_bucket()).expect("create");
        let n = N_STRONG_PAST_THE_CEILING + N_RARE;
        let titles: Vec<&str> = (0..n)
            .map(|i| {
                if i < N_STRONG_PAST_THE_CEILING {
                    "rust rust"
                } else {
                    "zyzzyva"
                }
            })
            .collect();
        let buckets: Vec<i64> = (0..n).map(|i| i64::from(i >= n - N_RARE_KEPT)).collect();
        let batch = RecordBatch::try_new(
            st.options().schema.clone(),
            vec![
                Arc::new(LargeStringArray::from(titles)),
                Arc::new(Int64Array::from(buckets)),
            ],
        )
        .expect("batch");
        let mut w = st.writer().expect("writer");
        w.append(&batch).expect("append");
        w.commit().expect("commit");
        drop(w);

        let k = 10;
        let reader = st.reader().expect("reader");
        let rows = reader
            .query_sql(&format!(
                "SELECT title FROM bm25_search('title', 'zyzzyva', {k}) WHERE bucket = 1"
            ))
            .expect("filtered query_sql");
        assert_eq!(rows_of(&rows), N_RARE_KEPT);

        // What the exact pass is handed to check: the same scope the
        // function builds for this `WHERE`, narrowed to the term's matches.
        let filters = vec![col("bucket").eq(lit(1_i64))];
        let plan = candidate_plan_for_filters(reader.manifest(), &filters);
        let matched = reader.block_on(async {
            let scope = reader
                .candidate_scope(&filters, &plan)
                .await
                .expect("scope");
            reader
                .match_scope("title", "zyzzyva", BoolMode::Or, &RankScope::from(scope))
                .await
                .expect("match scope")
        });
        let checked: u64 = matched
            .allow
            .as_ref()
            .expect("a bounded scope")
            .values()
            .map(|rows| rows.len())
            .sum();
        assert_eq!(
            checked, N_RARE as u64,
            "the exact pass checks the term's matches, not the table's rows"
        );
    }

    /// A predicate that reads `score` cannot be evaluated before ranking,
    /// so the function keeps widening instead, and still fills `k`.
    #[test]
    fn bm25_search_tvf_where_on_score_still_fills_k() {
        let st = supertable_title_bucket();
        let k = 3;
        let rows = st
            .reader()
            .expect("reader")
            .query_sql(&format!(
                "SELECT bucket FROM bm25_search('title', 'rust', {k}) \
                 WHERE bucket = 1 AND score > 0"
            ))
            .expect("filtered query_sql");
        assert_eq!(rows_of(&rows), k);
    }

    /// The prefix function has no scoped kernel and takes the fill path
    /// alone; it fills `k` all the same.
    #[test]
    fn bm25_search_prefix_tvf_where_fills_k() {
        let st = supertable_title_bucket();
        let k = 3;
        let rows = st
            .reader()
            .expect("reader")
            .query_sql(&format!(
                "SELECT title, bucket FROM bm25_search_prefix('title', 'rus', {k}) WHERE bucket = 1"
            ))
            .expect("filtered prefix query_sql");
        assert_eq!(rows_of(&rows), k);
    }

    /// A qualified column reference — the shape a `FROM ... AS t` alias
    /// produces — resolves against the function's own output.
    #[test]
    fn bm25_search_tvf_where_with_table_alias_fills_k() {
        let st = supertable_title_bucket();
        let k = 3;
        let rows = st
            .reader()
            .expect("reader")
            .query_sql(&format!(
                "SELECT t.title FROM bm25_search('title', 'rust', {k}) AS t WHERE t.bucket = 1"
            ))
            .expect("aliased query_sql");
        assert_eq!(rows_of(&rows), k);
    }

    /// Manifest statistics scope the search before any superfile opens: a
    /// predicate on an unindexed column whose per-superfile min/max are
    /// disjoint keeps only the superfile that can hold a match, and a
    /// predicate no superfile can satisfy keeps none.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn candidate_scope_prunes_superfiles_by_statistics() {
        let st = Supertable::create(options_title_bucket()).expect("create");
        let schema = st.options().schema.clone();
        // Two commits, two superfiles: bucket 0 only, then bucket 1 only.
        {
            let mut w = st.writer().expect("writer");
            w.append(&title_bucket_batch(Arc::clone(&schema), 4, 0))
                .expect("append");
            w.commit().expect("commit");
        }
        {
            let mut w = st.writer().expect("writer");
            let weak_only = title_bucket_batch(schema, 0, 4);
            w.append(&weak_only).expect("append");
            w.commit().expect("commit");
        }
        let reader = st.reader().expect("reader");
        assert_eq!(
            reader.manifest().superfiles.len(),
            2,
            "premise: two superfiles"
        );

        let filters = [col("bucket").eq(lit(1_i64))];
        let plan = candidate_plan_for_filters(reader.manifest(), &filters);
        assert_eq!(plan, CandidatePlan::Unbounded, "no index bounds `bucket`");
        let scope = reader
            .candidate_scope(&filters, &plan)
            .await
            .expect("scope");
        assert_eq!(
            scope.superfiles.len(),
            1,
            "only the bucket-1 superfile survives"
        );
        assert_eq!(scope.superfiles[0].n_docs, 4);
        assert!(scope.allow.is_none(), "an unbounded plan bounds no row");

        let none = [col("bucket").eq(lit(7_i64))];
        let scope = reader
            .candidate_scope(&none, &candidate_plan_for_filters(reader.manifest(), &none))
            .await
            .expect("scope");
        assert!(
            scope.superfiles.is_empty(),
            "no superfile can hold bucket 7"
        );

        // An indexed predicate bounds rows as well, and the statistics
        // still prune first: `title = 'rust rust'` tokenizes to a term-AND
        // every row of both superfiles holds, but the weak superfile's
        // `title` min/max (one distinct value, `rust with four more words`)
        // cannot contain the literal, so only the strong superfile survives
        // — and within it every row is a candidate.
        let indexed = [col("title").eq(lit("rust rust"))];
        let plan = candidate_plan_for_filters(reader.manifest(), &indexed);
        assert!(
            matches!(plan, CandidatePlan::TermsAll { .. }),
            "the index bounds `title`"
        );
        let scope = reader
            .candidate_scope(&indexed, &plan)
            .await
            .expect("scope");
        assert_eq!(
            scope.superfiles.len(),
            1,
            "the title range of the weak superfile excludes the literal"
        );
        assert_eq!(scope.superfiles[0].n_docs, 4);
        let allow = scope.allow.expect("a bounded plan resolves rows");
        let rows: u64 = allow.values().map(|bm| bm.len()).sum();
        assert_eq!(rows, 4, "every row of the survivor holds the term-AND");
    }

    /// Distinct tags in the last superfile of [`tag_u_supertable`]: past what the manifest's exact
    /// value table for a superfile keeps (128 KiB of values).
    const MANY_DISTINCT_TAGS: usize = 20_000;

    /// Five superfiles with text-indexed `tag` and `u` and range-indexed `n`, in commit order:
    ///
    /// | superfile | tag                              | u     | n      |
    /// |-----------|----------------------------------|-------|--------|
    /// | 0         | a a a a                          | y ... | 0-3    |
    /// | 1         | b rare b rare                    | x x y y | 10-13 |
    /// | 2         | c c c c                          | x ... | 20-23  |
    /// | 3         | b c z z, then `w0` to `w19999`   | y ... | from 30 |
    /// | 4         | !! !! d d                        | v ... | from 20,034 |
    ///
    /// Only superfile 1 holds `rare`, and one row of it holds `rare` beside `x`. Superfile 3 holds
    /// words of several values without holding any one value's words together, and so many
    /// distinct values that the manifest keeps no exact table of them: a value set checks it by
    /// its min/max range alone. Superfile 4 holds `!!`, a value with no words.
    /// On local storage, so commits build the table's term index and a word routes to exactly the
    /// superfiles holding it; the directory lives as long as the table is used.
    fn tag_u_supertable() -> (Supertable, tempfile::TempDir) {
        let schema = Arc::new(Schema::new(vec![
            Field::new("tag", DataType::LargeUtf8, false),
            Field::new("u", DataType::LargeUtf8, false),
            Field::new("n", DataType::Int64, false),
        ]));
        let options = SupertableOptions::new(
            Arc::clone(&schema),
            vec![FtsConfig::new("tag"), FtsConfig::new("u")],
            vec![],
        )
        .expect("valid options")
        .with_range_indexes(&["n".to_owned()]);
        let dir = tempfile::TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let st = Supertable::create(options.with_storage(storage)).expect("create");
        let words = |w: &[&str]| w.iter().map(|w| (*w).to_owned()).collect::<Vec<_>>();
        // Too many distinct values for the manifest to keep the superfile's exact table of them.
        let many: Vec<String> = ["b", "c", "z", "z"]
            .into_iter()
            .map(str::to_owned)
            .chain((0..MANY_DISTINCT_TAGS).map(|i| format!("w{i}")))
            .collect();
        for (base, tags, u) in [
            (
                0,
                words(&["a", "a", "a", "a"]),
                words(&["y", "y", "y", "y"]),
            ),
            (
                10,
                words(&["b", "rare", "b", "rare"]),
                words(&["x", "x", "y", "y"]),
            ),
            (
                20,
                words(&["c", "c", "c", "c"]),
                words(&["x", "x", "x", "x"]),
            ),
            (30, many.clone(), vec!["y".to_owned(); many.len()]),
            (
                30 + many.len() as i64,
                words(&["!!", "!!", "d", "d"]),
                words(&["v", "v", "v", "v"]),
            ),
        ] {
            let rows = tags.len() as i64;
            let batch = RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(LargeStringArray::from(tags)),
                    Arc::new(LargeStringArray::from(u)),
                    Arc::new(Int64Array::from_iter_values(base..base + rows)),
                ],
            )
            .expect("batch");
            let mut w = st.writer().expect("writer");
            w.append(&batch).expect("append");
            w.commit().expect("commit");
        }
        (st, dir)
    }

    /// The superfiles a `WHERE` on text-indexed columns may match in, as a pushed-down search's
    /// scope and a filtered vector search both choose them, for each shape the `WHERE` can take.
    /// An `OR` under an `AND` prunes, a value of several words prunes a superfile holding its words
    /// but not the value, and an `OR` with a side that bounds nothing prunes by the rest of the
    /// conjunction alone.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_where_keeps_exactly_the_superfiles_its_words_allow() {
        let (st, _dir) = tag_u_supertable();
        let reader = st.reader().expect("reader");
        let manifest = reader.manifest();
        // The manifest lists superfiles in commit order, the fixture's numbering.
        let in_commit_order = &manifest.superfiles;
        assert_eq!(in_commit_order.len(), 5, "premise: five superfiles");
        let ids = |kept: &[usize]| -> HashSet<u128> {
            kept.iter()
                .map(|&i| in_commit_order[i].superfile_id.as_u128())
                .collect()
        };
        let in_list =
            |values: &[&str]| col("tag").in_list(values.iter().map(|v| lit(*v)).collect(), false);
        let shapes: [(&str, Expr, &[usize]); 7] = [
            ("=", col("tag").eq(lit("rare")), &[1]),
            ("IN", in_list(&["rare", "c"]), &[1, 2, 3]),
            (
                "IN AND word",
                in_list(&["rare", "absent"]).and(col("u").eq(lit("x"))),
                &[1],
            ),
            // Superfile 3's value range spans both values and it holds `b` and `c`, so only the
            // plan's check that a value's words are together rules it out. Superfile 1's exact
            // table of values rules it out.
            ("IN of two-word values", in_list(&["b x", "c y"]), &[]),
            (
                "OR of ANDs under AND",
                col("tag")
                    .eq(lit("rare"))
                    .and(col("u").eq(lit("y")))
                    .or(col("tag").eq(lit("c")).and(col("u").eq(lit("x"))))
                    .and(col("n").gt_eq(lit(0_i64))),
                &[1, 2],
            ),
            (
                "OR with a side that bounds nothing, AND word",
                col("tag")
                    .eq(lit("rare"))
                    .or(upper(col("tag")).eq(lit("Y")))
                    .and(col("u").eq(lit("x"))),
                &[1, 2],
            ),
            // `!!` has no words, so no word check can stand for it: superfile 4 stays for its
            // exact table of values, which holds `!!`.
            (
                "IN with a value of no words, AND word",
                in_list(&["!!", "rare"]).and(col("u").eq(lit("v"))),
                &[4],
            ),
        ];
        for (what, filter, want) in shapes {
            let filters = [filter];
            let plan = candidate_plan_for_filters(manifest, &filters);
            let kept: HashSet<u128> = reader
                .superfiles_a_where_may_match(&filters, &plan)
                .await
                .expect("prune")
                .iter()
                .map(|e| e.superfile_id.as_u128())
                .collect();
            assert_eq!(kept, ids(want), "{what}");
        }
        // The scope for `IN AND word` admits the one row holding `rare` beside `x`.
        let filters = [in_list(&["rare", "absent"]).and(col("u").eq(lit("x")))];
        let plan = candidate_plan_for_filters(manifest, &filters);
        let scope = reader
            .candidate_scope(&filters, &plan)
            .await
            .expect("scope");
        let allow = scope.allow.expect("a bounded plan resolves rows");
        let rows: Vec<Vec<u32>> = allow.values().map(|bm| bm.iter().collect()).collect();
        assert_eq!(rows, vec![vec![1]]);
    }

    // ---- unit ----

    #[test]
    fn arg_to_bool_mode_accepts_or_and_case_insensitive_rejects_junk() {
        assert_eq!(arg_to_bool_mode(&lit("or")).expect("or"), BoolMode::Or);
        assert_eq!(arg_to_bool_mode(&lit("OR")).expect("OR"), BoolMode::Or);
        assert_eq!(arg_to_bool_mode(&lit("and")).expect("and"), BoolMode::And);
        assert_eq!(arg_to_bool_mode(&lit("AND")).expect("AND"), BoolMode::And);
        assert!(arg_to_bool_mode(&lit("xor")).is_err());
        assert!(arg_to_bool_mode(&lit(5_i64)).is_err());
    }

    // ---- end-to-end through query_sql ----

    #[test]
    fn bm25_search_tvf_returns_matches_in_descending_score() {
        let st = demo_corpus();
        let batches = st
            .reader()
            .expect("reader")
            .query_sql("SELECT title, score FROM bm25_search('title', 'rust', 10)")
            .expect("query_sql");
        let titles = titles_of(&batches);
        assert_eq!(titles.len(), 2, "only docs 0 + 4 contain 'rust'");
        assert!(titles.iter().all(|t| t.contains("rust")));
        let scores = scores_of(&batches);
        for w in scores.windows(2) {
            assert!(w[0] >= w[1], "BM25 scores must be descending: {w:?}");
        }
    }

    #[test]
    fn bm25_search_tvf_and_mode_narrows_to_docs_with_all_terms() {
        let st = demo_corpus();
        // AND: only doc 4 has both `rust` and `systems`.
        let and_rows = st
            .reader()
            .expect("reader")
            .query_sql("SELECT title FROM bm25_search('title', 'rust systems', 10, 'and')")
            .expect("query_sql");
        let and_titles = titles_of(&and_rows);
        assert_eq!(and_titles, vec!["rust systems programming".to_string()]);

        // OR (default): docs 0 + 4 (union of `rust` and `systems`).
        let or_rows = st
            .reader()
            .expect("reader")
            .query_sql("SELECT title FROM bm25_search('title', 'rust systems', 10)")
            .expect("query_sql");
        assert_eq!(titles_of(&or_rows).len(), 2);
    }

    #[test]
    fn bm25_search_tvf_negation_excludes_term() {
        let st = demo_corpus();
        // `-systems` drops doc 4; only doc 0 matches `rust` without it.
        let rows = st
            .reader()
            .expect("reader")
            .query_sql("SELECT title FROM bm25_search('title', 'rust -systems', 10)")
            .expect("query_sql");
        assert_eq!(titles_of(&rows), vec!["rust async runtime".to_string()]);

        // A negation-only query has nothing to rank → error.
        let res = st
            .reader()
            .expect("reader")
            .query_sql("SELECT title FROM bm25_search('title', '-rust', 10)");
        assert!(res.is_err(), "negation-only must error; got {res:?}");
    }

    #[test]
    fn bm25_search_prefix_tvf_expands_prefix() {
        let st = demo_corpus();
        // `rus` expands to `rust` → docs 0 + 4.
        let batches = st
            .reader()
            .expect("reader")
            .query_sql("SELECT title FROM bm25_search_prefix('title', 'rus', 10)")
            .expect("query_sql");
        let titles = titles_of(&batches);
        assert_eq!(titles.len(), 2);
        assert!(titles.iter().all(|t| t.contains("rust")));
    }

    #[test]
    fn bm25_search_tvf_star_projection_appends_score_column() {
        let st = demo_corpus();
        let batches = st
            .reader()
            .expect("reader")
            .query_sql("SELECT * FROM bm25_search('title', 'rust', 10)")
            .expect("query_sql");
        let b = &batches[0];
        // Scalar schema (_id, title) + score.
        assert_eq!(b.num_columns(), 3);
        assert_eq!(b.schema().field(0).name(), "_id");
        assert_eq!(b.schema().field(1).name(), "title");
        assert_eq!(b.schema().field(2).name(), "score");
    }

    #[test]
    fn bm25_search_tvf_empty_supertable_returns_no_rows() {
        let st = Supertable::create(options_title_fts()).expect("create");
        let batches = st
            .reader()
            .expect("reader")
            .query_sql("SELECT title, score FROM bm25_search('title', 'rust', 5)")
            .expect("query_sql");
        let total: usize = batches.iter().map(|b| b.num_rows()).sum();
        assert_eq!(total, 0);
    }

    #[test]
    fn bm25_search_tvf_arity_error() {
        let st = demo_corpus();
        // 2 args (missing k) → a planning error, the caller's mistake.
        assert!(
            st.reader()
                .expect("reader")
                .query_sql("SELECT title FROM bm25_search('title', 'rust')")
                .is_err()
        );
    }

    #[test]
    fn bm25_search_prefix_tvf_arity_error() {
        let st = demo_corpus();
        // prefix wants exactly 3 args; 2 → planning error.
        assert!(
            st.reader()
                .expect("reader")
                .query_sql("SELECT title FROM bm25_search_prefix('title', 'rus')")
                .is_err()
        );
    }

    #[test]
    fn bm25_search_tvf_bad_arg_types_error() {
        let st = demo_corpus();
        // Non-integer k.
        assert!(
            st.reader()
                .expect("reader")
                .query_sql("SELECT title FROM bm25_search('title', 'rust', 'ten')")
                .is_err(),
            "non-integer k must error"
        );
        // Invalid mode literal.
        assert!(
            st.reader()
                .expect("reader")
                .query_sql("SELECT title FROM bm25_search('title', 'rust', 10, 'nand')")
                .is_err(),
            "invalid mode must error"
        );
    }

    /// Flatten an `EXPLAIN` result into one searchable string — exercises
    /// `Bm25Exec`'s `DisplayAs`/`describe`.
    fn explain(st: &Supertable, sql: &str) -> String {
        let batches = st
            .reader()
            .expect("reader")
            .query_sql(&format!("EXPLAIN {sql}"))
            .expect("explain");
        let mut out = String::new();
        for batch in &batches {
            for column in batch.columns() {
                if let Some(strings) = column.as_any().downcast_ref::<arrow_array::StringArray>() {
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

    /// Construct `Bm25Table` directly through the TVF `call` path and
    /// exercise its `TableProvider` metadata methods (`Debug`,
    /// `as_any`, `table_type`) plus the lowered `Bm25Exec`'s `name` /
    /// `Debug` — none of which normal query execution touches.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn bm25_table_and_exec_trait_methods() {
        use crate::supertable::query::exec::common::test_support::{call_tvf, scoped_inner};
        let st = demo_corpus();
        let reader = Arc::new(st.reader().expect("reader"));
        let scalar_schema = reader.manifest().scalar_schema();
        let func = Bm25SearchFunc::new(reader, scalar_schema);
        let table = call_tvf(&func, &[lit("title"), lit("rust"), lit(10_i64)]).expect("bm25 table");

        // TableProvider metadata.
        let dbg = format!("{table:?}");
        assert!(dbg.contains("Bm25Table"), "Debug missing: {dbg}");
        assert!(
            scoped_inner(&table).downcast_ref::<Bm25Table>().is_some(),
            "as_any downcasts to Bm25Table"
        );
        assert_eq!(table.table_type(), TableType::Base);

        // Lower to the ExecutionPlan and hit its name / Debug.
        let ctx = SessionContext::new();
        let plan = table
            .scan(&ctx.state(), None, &[], None)
            .await
            .expect("scan");
        assert_eq!(plan.name(), "Bm25Exec");
        assert!(
            format!("{plan:?}").contains("Bm25Exec"),
            "Exec Debug missing"
        );
    }

    #[test]
    fn bm25_exec_display_describes_search_and_prefix_branches() {
        let st = demo_corpus();
        let terms = explain(
            &st,
            "SELECT _id FROM bm25_search('title', 'rust', 10, 'and')",
        );
        assert!(
            terms.contains("Bm25Exec") && terms.contains("kind=search") && terms.contains("And"),
            "search describe missing: {terms}"
        );
        let prefix = explain(
            &st,
            "SELECT _id FROM bm25_search_prefix('title', 'rus', 10)",
        );
        assert!(
            prefix.contains("Bm25Exec") && prefix.contains("kind=prefix"),
            "prefix describe missing: {prefix}"
        );
    }

    // ---- A WHERE on text columns over a reordered superfile ------------

    /// Commits the mapped fixture writes: enough that their merge reorders the
    /// documents (a smaller merge keeps arrival order) and so has a doc-id map.
    const MAPPED_COMMITS: usize = 60;
    /// Rows in each of [`MAPPED_COMMITS`].
    const MAPPED_PER_COMMIT: usize = 80;
    /// Rows in the mapped fixture.
    const MAPPED_ROWS: usize = MAPPED_COMMITS * MAPPED_PER_COMMIT;
    /// Values the `tag` column cycles through, row by row.
    const MAPPED_TAGS: [&str; 3] = ["red", "blue", "green"];
    /// Compaction target for the mapped fixture, in MiB: larger than all the
    /// commits together, so they merge into one file.
    const MAPPED_TARGET_MB: u64 = 64;
    /// A `k` above the row count, so a search returns every match.
    const MAPPED_EVERY_HIT: usize = 2 * MAPPED_ROWS;
    /// A `k` well below the match count, so the kernel's heap prunes.
    const MAPPED_FEW_HITS: usize = 10;
    /// Queries the concurrency test runs at once on one reader.
    const MAPPED_CONCURRENT: usize = 8;
    /// Rows the deletes test removes: two that `tag = 'red'` keeps, one it does not.
    const MAPPED_DELETED: [usize; 3] = [3, 2223, 1000];
    /// Commits of the checked fixture: past the fill's smallest ceiling, so a
    /// widening that keeps fewer than `k` rows stops short.
    const CHECKED_COMMITS: usize = OVER_FETCH_MIN_CEILING / MAPPED_PER_COMMIT + 1;
    /// The one row [`checked_where`] keeps.
    const CHECKED_ROW: usize = 6;
    /// Moduli that give each body two words shared with many other rows, so
    /// most terms match many documents.
    const MAPPED_SHARED_WORDS: [usize; 2] = [37, 53];
    /// The `n` range the range test keeps, inclusive.
    const MAPPED_RANGE: [i64; 2] = [1000, 1999];

    /// A `WHERE` only row [`CHECKED_ROW`] passes: it is `red` and the only body
    /// holding its `uq` word.
    fn checked_where() -> String {
        format!("tag = 'red' AND body LIKE '%uq{CHECKED_ROW} %'")
    }

    /// [`checked_where`] as an expression.
    fn checked_filter() -> Expr {
        col("tag")
            .eq(lit("red"))
            .and(col("body").like(lit(format!("%uq{CHECKED_ROW} %"))))
    }

    /// Row `n`'s `body`: every row holds `shared`, the searched word.
    fn mapped_body(n: usize) -> String {
        let [a, b] = MAPPED_SHARED_WORDS;
        format!("uq{n} shared t{} t{}", n % a, n % b)
    }

    /// Whether row `n`'s `body` holds the word `t{w}`.
    fn mapped_holds(n: usize, w: usize) -> bool {
        MAPPED_SHARED_WORDS.iter().any(|m| n % m == w)
    }

    /// A query for each way the search walks, with the rows it matches: a phrase and a negated
    /// phrase (the phrase walk), a negated term, every term required, required terms beside
    /// optional ones (both must-should walks), and any term.
    fn mapped_queries() -> Vec<(&'static str, fn(usize) -> bool)> {
        vec![
            ("\"shared t1\"", |n| n % MAPPED_SHARED_WORDS[0] == 1),
            ("shared -\"shared t1\"", |n| n % MAPPED_SHARED_WORDS[0] != 1),
            ("shared -t1", |n| !mapped_holds(n, 1)),
            ("+shared +t1", |n| mapped_holds(n, 1)),
            ("+t1 shared", |n| mapped_holds(n, 1)),
            ("+shared +t1 t2", |n| mapped_holds(n, 1)),
            ("t1 t2", |n| mapped_holds(n, 1) || mapped_holds(n, 2)),
        ]
    }

    /// Row `n`'s `tag`.
    fn mapped_tag(n: usize) -> &'static str {
        MAPPED_TAGS[n % MAPPED_TAGS.len()]
    }

    /// Commits of the overlapped-lookups test's table, each a superfile and a term index layer,
    /// and rows in each.
    const OVERLAP_COMMITS: usize = 3;
    const OVERLAP_ROWS: usize = 60;
    /// Every this-many rows holds the searched word.
    const OVERLAP_NEEDLE_EVERY: usize = 7;
    /// Every this-many rows holds the `WHERE`'s tag.
    const OVERLAP_TAG_EVERY: usize = 3;
    /// How long the test waits, at most, for the search's runs to be read while the `WHERE`
    /// is held.
    const OVERLAP_WAIT: Duration = Duration::from_secs(10);
    /// How often it looks.
    const OVERLAP_POLL: Duration = Duration::from_millis(5);

    /// A `bm25_search` under a `WHERE` looks its own terms up in the term index while the
    /// `WHERE` resolves, not after.
    #[test]
    fn a_search_under_a_where_looks_its_terms_up_beside_the_where() {
        // OVERLAP_COMMITS commits of OVERLAP_ROWS rows, `body` holding `needle` every
        // OVERLAP_NEEDLE_EVERY rows and `tag` holding `tagx` every OVERLAP_TAG_EVERY rows, both
        // text-indexed; the `WHERE`'s resolution held before it returns.
        //  - while it is held, the search's term runs come to be resident: their lookup does
        //    not wait for the `WHERE`;
        //  - the search's hits are the rows a search with the `WHERE` checked row by row ranks.
        // This test pins the search's lookups started beside the `WHERE`'s resolution.
        let storage_dir = TempDir::new().expect("storage tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(storage_dir.path()).expect("provider"));
        let schema = Arc::new(Schema::new(vec![
            Field::new("body", DataType::LargeUtf8, false),
            Field::new("tag", DataType::LargeUtf8, false),
            Field::new("n", DataType::Int64, false),
        ]));
        let table = Supertable::create(
            SupertableOptions::new(
                Arc::clone(&schema),
                vec![FtsConfig::new("body"), FtsConfig::new("tag")],
                vec![],
            )
            .expect("valid options")
            .with_storage(storage),
        )
        .expect("create");
        for commit in 0..OVERLAP_COMMITS {
            let rows = commit * OVERLAP_ROWS..(commit + 1) * OVERLAP_ROWS;
            let bodies: Vec<String> = rows
                .clone()
                .map(|i| match i % OVERLAP_NEEDLE_EVERY {
                    0 => format!("row{i} needle"),
                    _ => format!("row{i}"),
                })
                .collect();
            let tags: Vec<&str> = rows
                .clone()
                .map(|i| match i % OVERLAP_TAG_EVERY {
                    0 => "tagx",
                    _ => "tagy",
                })
                .collect();
            let batch = RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(LargeStringArray::from(bodies)),
                    Arc::new(LargeStringArray::from(tags)),
                    Arc::new(Int64Array::from_iter_values(rows.map(|i| i as i64))),
                ],
            )
            .expect("batch");
            let mut writer = table.writer().expect("writer");
            writer.append(&batch).expect("append");
            writer.commit().expect("commit");
        }
        let hits = |reader: &SupertableReader, filter: &str| -> Vec<i64> {
            let mut n: Vec<i64> = reader
                .query_sql(&format!(
                    "SELECT n FROM bm25_search('body', 'needle', {OVERLAP_ROWS}) WHERE {filter}"
                ))
                .expect("sql")
                .iter()
                .flat_map(|b| {
                    b.column(0)
                        .as_any()
                        .downcast_ref::<Int64Array>()
                        .expect("n")
                        .values()
                        .to_vec()
                })
                .collect();
            n.sort_unstable();
            n
        };
        let reader = table.reader().expect("reader");
        let index = table
            .block_on_query(reader.manifest().term_index())
            .expect("term index")
            .expect("the table has a term index");
        let body = reader.manifest().field_id("body").expect("body's id");
        assert!(!index.run_resident(body, "needle"), "nothing read yet");
        let (resolved, resume) = table.inner().arm_pause(PausePoint::ScopeResolved);
        let query = {
            let reader = table.reader().expect("reader");
            std::thread::spawn(move || hits(&reader, "text_match(tag, 'tagx')"))
        };
        resolved.recv().expect("the `WHERE` resolved");
        let deadline = Instant::now() + OVERLAP_WAIT;
        while !index.run_resident(body, "needle") && Instant::now() < deadline {
            std::thread::sleep(OVERLAP_POLL);
        }
        let looked_up = index.run_resident(body, "needle");
        resume.notify_one();
        let got = query.join().expect("join the query");
        assert!(
            looked_up,
            "the search's term was looked up while its `WHERE` resolved"
        );
        assert!(!got.is_empty(), "the search finds rows");
        assert_eq!(got, hits(&reader, "upper(tag) = 'TAGX'"));
    }

    fn body_tag_schema() -> Arc<Schema> {
        Arc::new(Schema::new(vec![
            Field::new("body", DataType::LargeUtf8, false),
            Field::new("tag", DataType::LargeUtf8, false),
            Field::new("n", DataType::Int64, false),
        ]))
    }

    /// `commits` commits with `body` (with token positions, for phrases) and `tag` text-indexed
    /// and `n`, the row number, range-indexed, merged into one superfile that reorders its
    /// documents. Reopened cold behind a lazily filled disk cache, so a query reads the doc-id map
    /// only if it needs it.
    fn mapped_body_tag_table(commits: usize) -> (Supertable, TempDir, TempDir) {
        let storage_dir = TempDir::new().expect("storage tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(storage_dir.path()).expect("provider"));
        let options = || {
            let pool = Arc::new(
                ThreadPoolBuilder::new()
                    .num_threads(1)
                    .build()
                    .expect("pool"),
            );
            SupertableOptions::new(
                body_tag_schema(),
                vec![
                    FtsConfig::new("body").positions(true),
                    FtsConfig::new("tag"),
                ],
                vec![],
            )
            .expect("valid options")
            .with_range_indexes(&["n".to_owned()])
            .with_writer_pool(pool)
            .with_storage(Arc::clone(&storage))
        };
        {
            let table = Supertable::create(options()).expect("create");
            for commit in 0..commits {
                let rows = commit * MAPPED_PER_COMMIT..(commit + 1) * MAPPED_PER_COMMIT;
                let bodies: Vec<String> = rows.clone().map(mapped_body).collect();
                let tags: Vec<&str> = rows.clone().map(mapped_tag).collect();
                let ns: Vec<i64> = rows.map(|n| n as i64).collect();
                let batch = RecordBatch::try_new(
                    body_tag_schema(),
                    vec![
                        Arc::new(LargeStringArray::from(bodies)),
                        Arc::new(LargeStringArray::from(tags)),
                        Arc::new(Int64Array::from(ns)),
                    ],
                )
                .expect("batch");
                let mut w = table.writer().expect("writer");
                w.append(&batch).expect("append");
                w.commit().expect("commit");
            }
            table
                .optimize(&OptimizeOptions::compact(CompactionSettings {
                    target_superfile_size_mb: MAPPED_TARGET_MB,
                    min_fill_percent: 1,
                    ..CompactionSettings::default()
                }))
                .expect("optimize");
        }
        let cache_dir = TempDir::new().expect("cache tempdir");
        let cache = lazy_foreground_disk_cache(Arc::clone(&storage), cache_dir.path());
        let table = Supertable::open(options().with_disk_cache(cache)).expect("open");
        assert_eq!(
            table.reader().expect("reader").n_superfiles(),
            1,
            "one merged file"
        );
        (table, storage_dir, cache_dir)
    }

    /// Deletes the rows [`MAPPED_DELETED`] names.
    fn delete_mapped(st: &Supertable) {
        for n in MAPPED_DELETED {
            st.delete(col("body").eq(lit(mapped_body(n))))
                .expect("delete");
        }
    }

    /// Asserts every superfile's set in `scope` is in blob ids.
    fn assert_in_blob_ids(scope: &RankScope) {
        let sets = scope.allow.as_ref().expect("a bounded scope");
        assert!(!sets.is_empty(), "a superfile in scope");
        assert!(sets.values().all(|set| matches!(set, Admitted::BlobIds(_))));
    }

    /// Asserts every superfile's set in `scope` is in rows.
    fn assert_in_rows(scope: &RankScope) {
        let sets = scope.allow.as_ref().expect("a bounded scope");
        assert!(!sets.is_empty(), "a superfile in scope");
        assert!(sets.values().all(|set| matches!(set, Admitted::Rows(_))));
    }

    /// The scope `filters` gives in blob ids (asserted so), and the same scope in rows.
    fn scopes_both_ways(reader: &SupertableReader, filters: &[Expr]) -> [RankScope; 2] {
        let plan = candidate_plan_for_filters(reader.manifest(), filters);
        let in_blob_ids = reader
            .block_on(reader.rank_scope(filters, &plan))
            .expect("scope");
        assert_in_blob_ids(&in_blob_ids);
        let in_rows = reader
            .block_on(reader.candidate_scope(filters, &plan))
            .expect("scope");
        [in_blob_ids, RankScope::from(in_rows)]
    }

    /// The top-`k` hits of `query` on `body` under each of `scopes`.
    fn hits_under(
        reader: &SupertableReader,
        query: &str,
        k: usize,
        scopes: [&RankScope; 2],
    ) -> [Vec<SuperfileHit>; 2] {
        scopes.map(|scope| {
            let opts = Bm25SearchOptions::new();
            let search = reader.bm25_search_scoped_async("body", query, k, opts, Some(scope));
            reader.block_on(search).expect("search")
        })
    }

    /// The reader of the table's one superfile, the same one its queries use.
    async fn the_superfile_reader(st: &Supertable) -> Arc<SuperfileReader> {
        let reader = st.reader().expect("reader");
        let manifest = reader.manifest();
        let entry = manifest.get_all_superfiles()[0].clone();
        open_reader(
            &manifest.options.store,
            manifest.options.disk_cache.as_ref(),
            manifest.options.storage.as_ref(),
            &entry,
            ReadIntent::Warm,
        )
        .await
        .expect("open superfile")
    }

    /// The `body` of each row `sql` returns, sorted.
    fn bodies_of(reader: &SupertableReader, sql: &str) -> Vec<String> {
        let mut out = strings_of(&reader.query_sql(sql).expect("sql"), "body");
        out.sort();
        out
    }

    /// The bodies of the rows `keep` admits, sorted.
    fn bodies_kept(keep: impl Fn(usize) -> bool) -> Vec<String> {
        let mut out: Vec<String> = (0..MAPPED_ROWS)
            .filter(|&n| keep(n))
            .map(mapped_body)
            .collect();
        out.sort();
        out
    }

    /// How many rows `keep` admits.
    fn count_kept(keep: impl Fn(usize) -> bool) -> usize {
        (0..MAPPED_ROWS).filter(|&n| keep(n)).count()
    }

    /// SQL for a top-`k` `bm25_search` of `shared` (in every row) under `filter`.
    fn shared_search(k: usize, filter: &str) -> String {
        format!("SELECT body FROM bm25_search('body', 'shared', {k}) WHERE {filter}")
    }

    /// Each `WHERE` the search runs under, with the rows it keeps. The text indexes bound all but
    /// the `NOT`, which the exact predicate fills.
    fn mapped_wheres() -> Vec<(&'static str, Box<dyn Fn(usize) -> bool>)> {
        vec![
            ("tag = 'red'", Box::new(|n| mapped_tag(n) == "red")),
            (
                "tag = 'red' OR tag = 'blue'",
                Box::new(|n| mapped_tag(n) != "green"),
            ),
            ("NOT (tag = 'red')", Box::new(|n| mapped_tag(n) != "red")),
            (
                "tag = 'red' AND body LIKE '%t5 %'",
                Box::new(|n| mapped_tag(n) == "red" && mapped_body(n).contains("t5 ")),
            ),
            ("tag = 'purple'", Box::new(|_| false)),
            ("body LIKE '%shared%'", Box::new(|_| true)),
        ]
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_text_where_on_a_reordered_file_keeps_no_doc_id_map() {
        // A reordered superfile, top hits for `shared` under `tag = 'red'`.
        // - The text index bounds the `WHERE`, so the set is in blob ids.
        // - The kernel checks blob ids directly, with no doc-id map.
        // - Only the few top hits become rows, reading just their map pages.
        // This test pins that the whole doc-id map (hundreds of MB on a large
        // file) is never loaded.
        let (st, _storage_dir, _cache_dir) = mapped_body_tag_table(MAPPED_COMMITS);
        let file = the_superfile_reader(&st).await;
        let fts = file.fts().expect("fts");
        assert!(
            fts.has_doc_map(),
            "the merge must reorder for this test to mean anything"
        );
        let reader = st.reader().expect("reader");
        let want = bodies_kept(|n| mapped_tag(n) == "red");
        let few = bodies_of(&reader, &shared_search(MAPPED_FEW_HITS, "tag = 'red'"));
        assert_eq!(few.len(), MAPPED_FEW_HITS);
        assert!(few.iter().all(|b| want.binary_search(b).is_ok()), "{few:?}");
        assert!(
            !fts.doc_map_is_read(),
            "the WHERE kept the whole doc-id map"
        );
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_text_where_on_a_reordered_file_ranks_exactly_its_rows() {
        // A reordered superfile, searched under each `WHERE` of `mapped_wheres`:
        // `OR`, `NOT`, an `AND` across two columns, none kept and all kept.
        // - With `k` above the row count, the hits are exactly the kept rows.
        // - With a small `k`, every hit is a kept row.
        // This test pins that a bounded `WHERE` checked in blob ids keeps the same rows as rows.
        let (st, _storage_dir, _cache_dir) = mapped_body_tag_table(MAPPED_COMMITS);
        let reader = st.reader().expect("reader");
        for (filter, keep) in mapped_wheres() {
            let want = bodies_kept(keep.as_ref());
            assert_eq!(
                bodies_of(&reader, &shared_search(MAPPED_EVERY_HIT, filter)),
                want,
                "every match of {filter}"
            );
            let few = bodies_of(&reader, &shared_search(MAPPED_FEW_HITS, filter));
            assert_eq!(few.len(), want.len().min(MAPPED_FEW_HITS), "{filter}");
            assert!(
                few.iter().all(|b| want.binary_search(b).is_ok()),
                "the top {MAPPED_FEW_HITS} of {filter} are rows it keeps: {few:?}"
            );
        }
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_checked_search_on_a_reordered_file_returns_exactly_its_rows() {
        // A reordered superfile past the fill's smallest ceiling, under a
        // `WHERE` that keeps one row, fewer than `k`.
        // - The widening stops short at the ceiling.
        // - The search ranks again within the rows its terms match, checking
        //   the predicate on them in rows, through the doc-id map.
        // - From a blob-id scope and a row scope, the rows the check works on are the same.
        // This test pins that the answer is exactly the one row the `WHERE` keeps, from either
        // scope.
        let (st, _storage_dir, _cache_dir) = mapped_body_tag_table(CHECKED_COMMITS);
        let file = the_superfile_reader(&st).await;
        assert!(
            file.fts().expect("fts").has_doc_map(),
            "the merge must reorder for this test to mean anything"
        );
        let reader = st.reader().expect("reader");
        assert_eq!(
            bodies_of(&reader, &shared_search(MAPPED_FEW_HITS, &checked_where())),
            vec![mapped_body(CHECKED_ROW)]
        );
        let [in_blob_ids, in_rows] = scopes_both_ways(&reader, &[checked_filter()]);
        let matched = [&in_blob_ids, &in_rows].map(|scope| {
            let scope = reader.match_scope("body", "shared", BoolMode::Or, scope);
            reader.block_on(scope).expect("match scope").allow
        });
        assert_eq!(
            matched[0], matched[1],
            "blob-id and row scopes check the same rows"
        );
        let rows: u64 = matched[0]
            .as_ref()
            .expect("a bounded scope")
            .values()
            .map(|set| set.len())
            .sum();
        assert!(rows > 0, "the scope holds the row the `WHERE` keeps");
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn concurrent_searches_with_and_without_a_where_each_rank_their_rows() {
        // Queries at once on one reader, half under `tag = 'red'` and half not.
        // - All of them translate their hits through the one reader's doc-id map.
        // This test pins that each query still ranks exactly its own rows.
        let (st, _storage_dir, _cache_dir) = mapped_body_tag_table(MAPPED_COMMITS);
        let reader = Arc::new(st.reader().expect("reader"));
        let red = bodies_kept(|n| mapped_tag(n) == "red");
        let every = bodies_kept(|_| true);
        let runs: Vec<_> = (0..MAPPED_CONCURRENT)
            .map(|i| {
                let reader = Arc::clone(&reader);
                let sql = match i % 2 {
                    0 => shared_search(MAPPED_EVERY_HIT, "tag = 'red'"),
                    _ => format!(
                        "SELECT body FROM bm25_search('body', 'shared', {MAPPED_EVERY_HIT})"
                    ),
                };
                spawn_blocking(move || (i, bodies_of(&reader, &sql)))
            })
            .collect();
        for run in runs {
            let (i, got) = run.await.expect("query task");
            let want = match i % 2 {
                0 => &red,
                _ => &every,
            };
            assert_eq!(&got, want, "query {i}");
        }
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_text_where_on_a_reordered_file_with_deletes_ranks_its_live_rows() {
        // A reordered superfile with three deleted rows, under `tag = 'red'`.
        // - Deletes are rows, so this superfile's set is in rows, not blob ids.
        // This test pins that the search ranks exactly the live rows the
        // `WHERE` keeps.
        let (st, _storage_dir, _cache_dir) = mapped_body_tag_table(MAPPED_COMMITS);
        delete_mapped(&st);
        let reader = st.reader().expect("reader");
        assert_eq!(
            bodies_of(&reader, &shared_search(MAPPED_EVERY_HIT, "tag = 'red'")),
            bodies_kept(|n| mapped_tag(n) == "red" && !MAPPED_DELETED.contains(&n)),
        );
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_text_where_in_blob_ids_ranks_the_same_hits_as_in_rows() {
        // A reordered superfile under `tag = 'red'`, ranked with the scope in blob ids and with
        // the same scope in rows, for a query whose hits score one, two or three terms.
        // - For each `k`, both give the same hits, scores and order.
        // This test pins that checking in blob ids changes no hit, tie or cut at `k`.
        let (st, _storage_dir, _cache_dir) = mapped_body_tag_table(MAPPED_COMMITS);
        let reader = st.reader().expect("reader");
        let red = count_kept(|n| mapped_tag(n) == "red");
        let [in_blob_ids, in_rows] = scopes_both_ways(&reader, &[col("tag").eq(lit("red"))]);
        for k in [1, MAPPED_FEW_HITS, red - 1, red, red + 1] {
            let hits = hits_under(&reader, "shared t1 t2", k, [&in_blob_ids, &in_rows]);
            assert_eq!(hits[0], hits[1], "k = {k}");
        }
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_blob_id_scope_meeting_new_deletes_ranks_only_live_rows() {
        // A reordered superfile's scope under `tag = 'red'` built in blob ids, then three rows
        // deleted, then searches on the new snapshot under that scope, with `k` small, at the
        // live red count and past it.
        // - The search turns the blob ids into rows and takes the deleted rows out before it
        //   ranks, so it still fills `k`.
        // - It ranks the same hits as a scope built after the deletes, which is in rows.
        // This test pins that a delete seen after the scope was built is never ranked.
        let (st, _storage_dir, _cache_dir) = mapped_body_tag_table(MAPPED_COMMITS);
        let before = st.reader().expect("reader");
        let filters = vec![col("tag").eq(lit("red"))];
        let plan = candidate_plan_for_filters(before.manifest(), &filters);
        let scope = before
            .block_on(before.rank_scope(&filters, &plan))
            .expect("scope");
        assert_in_blob_ids(&scope);
        delete_mapped(&st);
        let after = st.reader().expect("reader");
        let fresh = after
            .block_on(after.rank_scope(&filters, &plan))
            .expect("scope");
        assert_in_rows(&fresh);
        let live = count_kept(|n| mapped_tag(n) == "red" && !MAPPED_DELETED.contains(&n));
        for k in [MAPPED_FEW_HITS, live, MAPPED_EVERY_HIT] {
            let hits = hits_under(&after, "shared", k, [&scope, &fresh]);
            assert_eq!(hits[0].len(), k.min(live), "k = {k}: live red rows only");
            assert_eq!(hits[0], hits[1], "k = {k}");
        }
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn each_query_shape_under_a_blob_id_scope_ranks_the_same_hits_as_in_rows() {
        // A reordered superfile under `tag = 'red'`, each of `mapped_queries` in both scopes.
        // - At a small `k` and past the row count, blob ids and rows give the same hits.
        // - The hit count is the red rows the query matches, up to `k`.
        // - Through SQL, the rows are exactly the red rows the query matches.
        // This test pins that every walk checks a blob-id set as it checks rows.
        let (st, _storage_dir, _cache_dir) = mapped_body_tag_table(MAPPED_COMMITS);
        let reader = st.reader().expect("reader");
        let [in_blob_ids, in_rows] = scopes_both_ways(&reader, &[col("tag").eq(lit("red"))]);
        for (query, matches) in mapped_queries() {
            let want = count_kept(|n| mapped_tag(n) == "red" && matches(n));
            assert!(want > 0, "{query} matches no red row");
            let sql = format!(
                "SELECT body FROM bm25_search('body', '{query}', {MAPPED_EVERY_HIT}) \
                 WHERE tag = 'red'"
            );
            assert_eq!(
                bodies_of(&reader, &sql),
                bodies_kept(|n| mapped_tag(n) == "red" && matches(n)),
                "{query}: exactly the red rows it matches"
            );
            for k in [MAPPED_FEW_HITS, MAPPED_EVERY_HIT] {
                let hits = hits_under(&reader, query, k, [&in_blob_ids, &in_rows]);
                assert_eq!(
                    hits[0].len(),
                    k.min(want),
                    "{query}, k = {k}: red rows it matches"
                );
                assert_eq!(hits[0], hits[1], "{query}, k = {k}");
            }
        }
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_text_and_range_where_on_a_reordered_file_ranks_exactly_its_rows() {
        // A reordered superfile under `tag = 'red'` and a range on `n` that cuts the file.
        // - The scope stays in rows: a range leaf cutting a file is checked in rows.
        // - With `k` above the row count, the hits are exactly the rows both keep.
        // This test pins that a range leaf cutting the file never goes through blob ids.
        let (st, _storage_dir, _cache_dir) = mapped_body_tag_table(MAPPED_COMMITS);
        let file = the_superfile_reader(&st).await;
        assert!(
            file.fts().expect("fts").has_doc_map(),
            "the merge must reorder for this test to mean anything"
        );
        let reader = st.reader().expect("reader");
        let [lo, hi] = MAPPED_RANGE;
        let filters = vec![
            col("tag")
                .eq(lit("red"))
                .and(col("n").gt_eq(lit(lo)))
                .and(col("n").lt_eq(lit(hi))),
        ];
        let plan = candidate_plan_for_filters(reader.manifest(), &filters);
        assert!(plan.has_range(), "the plan holds a range leaf");
        let scope = reader
            .block_on(reader.rank_scope(&filters, &plan))
            .expect("scope");
        assert_in_rows(&scope);
        let filter = format!("tag = 'red' AND n >= {lo} AND n <= {hi}");
        assert_eq!(
            bodies_of(&reader, &shared_search(MAPPED_EVERY_HIT, &filter)),
            bodies_kept(|n| mapped_tag(n) == "red" && (lo..=hi).contains(&(n as i64))),
        );
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_range_holding_every_row_keeps_a_ranked_scope_in_blob_ids() {
        // A reordered superfile under `tag = 'red'` and a range on `n` that every row of the
        // file lies in, by its statistics.
        // - The scope is in blob ids: the range bounds nothing there.
        // - With a small `k`, the hits are rows both keep, and no doc-id map is read.
        // - With `k` above the row count, the hits are exactly the rows both keep.
        // This test pins that a range the statistics prove does not force rows.
        let (st, _storage_dir, _cache_dir) = mapped_body_tag_table(MAPPED_COMMITS);
        let file = the_superfile_reader(&st).await;
        let fts = file.fts().expect("fts");
        assert!(fts.has_doc_map(), "the merge must reorder");
        let reader = st.reader().expect("reader");
        let (lo, hi) = (-1_i64, 1_000_000_i64);
        let filters = vec![
            col("tag")
                .eq(lit("red"))
                .and(col("n").gt_eq(lit(lo)))
                .and(col("n").lt_eq(lit(hi))),
        ];
        let plan = candidate_plan_for_filters(reader.manifest(), &filters);
        assert!(plan.has_range(), "the plan holds a range leaf");
        let scope = reader
            .block_on(reader.rank_scope(&filters, &plan))
            .expect("scope");
        assert_in_blob_ids(&scope);
        let filter = format!("tag = 'red' AND n >= {lo} AND n <= {hi}");
        let want = bodies_kept(|n| mapped_tag(n) == "red");
        let few = bodies_of(&reader, &shared_search(MAPPED_FEW_HITS, &filter));
        assert_eq!(few.len(), MAPPED_FEW_HITS);
        assert!(few.iter().all(|b| want.binary_search(b).is_ok()), "{few:?}");
        // Checked before every hit becomes a row below, which reads the map.
        assert!(!fts.doc_map_is_read(), "the scope read the doc-id map");
        assert_eq!(
            bodies_of(&reader, &shared_search(MAPPED_EVERY_HIT, &filter)),
            want
        );
    }

    /// Rows of the count fixtures: past the reorder threshold once merged.
    const COUNTED_ROWS: usize = 4_800;
    /// Rows in each commit of the count fixtures.
    const COUNTED_PER_COMMIT: usize = 80;
    /// Rows the count fixtures' deletes remove.
    const COUNTED_DELETED: [usize; 3] = [7, 1_001, 4_000];

    /// Row `n`'s `body` in the count fixtures: an id word, a word every row holds, two words many
    /// rows share and, on every seventh row, a line the word patterns read (with words cut by
    /// the tokenizer, whose rows the patterns leave doubtful). Every eleventh row's is NULL.
    fn counted_body(n: usize) -> Option<String> {
        if n % 11 == 10 {
            return None;
        }
        let cut = MAX_TOKEN_CHARS;
        let lines = [
            "Charge failed for order".to_owned(),
            "recharge ok".to_owned(),
            "send_charge timeout".to_owned(),
            "CHARGING card".to_owned(),
            "connection refused".to_owned(),
            "\u{130}nfo x".to_owned(),
            format!("{}charge after the cut", "x".repeat(cut)),
            format!("{}charge across the cut", "x".repeat(cut - 3)),
            // Cut two characters before its end: only the text shows the word ends in `tion`.
            format!("{}tion across the cut", "x".repeat(cut - 2)),
        ];
        let line = match n % 7 {
            0 => format!(" {}", lines[(n / 7) % lines.len()]),
            _ => String::new(),
        };
        Some(format!("uq{n} shared t{} t{}{line}", n % 37, n % 53))
    }

    /// Row `n`'s `svc`: four values, one of them empty, and NULL.
    fn counted_svc(n: usize) -> Option<&'static str> {
        [Some("web"), Some("api"), Some(""), Some("db"), None][n % 5]
    }

    /// Row `n`'s `lvl`: three values, never NULL.
    fn counted_lvl(n: usize) -> &'static str {
        ["INFO", "WARN", "ERROR"][n % 3]
    }

    /// The count fixture's columns: `body`, `svc`, `lvl` and `n`.
    fn counted_schema() -> SchemaRef {
        Arc::new(Schema::new(vec![
            Field::new("body", DataType::LargeUtf8, true),
            Field::new("svc", DataType::LargeUtf8, true),
            Field::new("lvl", DataType::LargeUtf8, false),
            Field::new("n", DataType::Int64, false),
        ]))
    }

    /// The count fixture's options, over `storage`.
    fn counted_options(storage: &Arc<dyn StorageProvider>) -> SupertableOptions {
        let pool = Arc::new(
            ThreadPoolBuilder::new()
                .num_threads(1)
                .build()
                .expect("pool"),
        );
        SupertableOptions::new(
            counted_schema(),
            vec![
                FtsConfig::new("body")
                    .analyzer(Analyzer::SplitByNonAlpha)
                    .positions(true),
                FtsConfig::new("svc").analyzer(Analyzer::Keyword),
                FtsConfig::new("lvl").analyzer(Analyzer::Keyword),
            ],
            vec![],
        )
        .expect("valid options")
        .with_range_indexes(&["n".to_owned()])
        .with_writer_pool(pool)
        .with_storage(Arc::clone(storage))
    }

    /// The count fixture's rows written to a fresh directory, merged into one reordered file when
    /// `merge`; the storage they are in.
    fn counted_storage(merge: bool) -> (Arc<dyn StorageProvider>, TempDir) {
        let schema = counted_schema();
        let storage_dir = TempDir::new().expect("storage tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(storage_dir.path()).expect("provider"));
        let table = Supertable::create(counted_options(&storage)).expect("create");
        for start in (0..COUNTED_ROWS).step_by(COUNTED_PER_COMMIT) {
            let rows = start..start + COUNTED_PER_COMMIT;
            let batch = RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(LargeStringArray::from(
                        rows.clone().map(counted_body).collect::<Vec<_>>(),
                    )),
                    Arc::new(LargeStringArray::from(
                        rows.clone().map(counted_svc).collect::<Vec<_>>(),
                    )),
                    Arc::new(LargeStringArray::from(
                        rows.clone().map(counted_lvl).collect::<Vec<_>>(),
                    )),
                    Arc::new(Int64Array::from(rows.map(|n| n as i64).collect::<Vec<_>>())),
                ],
            )
            .expect("batch");
            let mut w = table.writer().expect("writer");
            w.append(&batch).expect("append");
            w.commit().expect("commit");
        }
        if merge {
            table
                .optimize(&OptimizeOptions::compact(CompactionSettings {
                    target_superfile_size_mb: MAPPED_TARGET_MB,
                    min_fill_percent: 1,
                    ..CompactionSettings::default()
                }))
                .expect("optimize");
        }
        (storage, storage_dir)
    }

    /// The count fixture: `body` split by non-alphanumerics with positions, `svc` and `lvl`
    /// keyword-indexed, `n` range-indexed. Merged (`merge`) into one superfile that reorders its
    /// documents and reopened cold behind a lazily filled disk cache, or left as one row-ordered
    /// superfile per commit, which no doc-id map numbers apart from its rows.
    fn counted_table(merge: bool) -> (Supertable, TempDir, TempDir) {
        let (storage, storage_dir) = counted_storage(merge);
        let cache_dir = TempDir::new().expect("cache tempdir");
        let cache = lazy_foreground_disk_cache(Arc::clone(&storage), cache_dir.path());
        let table =
            Supertable::open(counted_options(&storage).with_disk_cache(cache)).expect("open");
        (table, storage_dir, cache_dir)
    }

    /// The count fixture opened over its storage alone, as a connection with no cache directory
    /// opens a table over an object store: its readers, and the postings they fetch, are kept
    /// between queries. The storage reports no local path, as an object store does.
    fn counted_table_uncached(merge: bool) -> (Supertable, Arc<SlowStorage>, TempDir) {
        let (storage, storage_dir) = counted_storage(merge);
        let remote = SlowStorage::wrap(storage, Duration::ZERO);
        let table = Supertable::open(counted_options(
            &(Arc::clone(&remote) as Arc<dyn StorageProvider>),
        ))
        .expect("open");
        (table, remote, storage_dir)
    }

    /// The count `WHERE`s: terms under `OR` and `AND`, a negated term inside the query and a
    /// `NOT` beside it, a phrase, word patterns (with doubtful rows), keyword equalities beside
    /// terms (the empty value among them), a range every row holds and one cutting the file, a
    /// term no row holds, and a `NOT` beside another column's conjunct, which rows with a NULL
    /// body pass (`NOT NULL` is unknown) and the row filter answers.
    const COUNTED_WHERES: [&str; 15] = [
        "text_match(body, 'shared')",
        "text_match(body, 't1')",
        "text_match(body, 't1 t2', 'and')",
        "text_match(body, 't1 t2')",
        "text_match(body, 'shared -t1')",
        "text_match(body, '\"shared t1\"')",
        "text_match(body, 'shared') AND NOT text_match(body, 't1')",
        "regexp_like(lower(body), '(^|[^a-z0-9])charg')",
        "regexp_like(lower(body), 'tion([^a-z0-9]|$)')",
        "svc = 'web' AND text_match(body, 't1')",
        "svc = '' AND text_match(body, 'shared')",
        "text_match(body, 't1') AND n BETWEEN 0 AND 100000000",
        "text_match(body, 't1') AND n BETWEEN 1000 AND 1999",
        "text_match(body, 'nosuchword')",
        "svc = 'web' AND NOT text_match(body, 't1')",
    ];

    /// What a superfile's path holds, so a test counts only its reads.
    const SUPERFILE_PATH_FRAGMENT: &str = "seg-";

    /// How many of the [`COUNTED_WHERES`], from the first, a count answers in blob ids on the
    /// merged fixture, so with no doc-id map: those before the range cutting the file.
    const COUNTED_IN_BLOB_IDS: usize = 12;

    /// The rows of `sql`, formatted, for comparing two tables' answers.
    fn answer_of(reader: &SupertableReader, sql: &str) -> String {
        let batches = reader.query_sql(sql).expect("sql");
        arrow::util::pretty::pretty_format_batches(&batches)
            .expect("format")
            .to_string()
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_count_on_a_reordered_file_counts_postings_without_the_doc_id_map() {
        // The count fixture merged into one reordered superfile, beside the same rows in
        // row-ordered superfiles, counted under each of `COUNTED_WHERES`:
        // - the reordered file's count equals the row-ordered table's, which counts in rows;
        // - the doubtful rows of the word patterns are checked, and counted only where the text
        //   holds a match (a word cut before its `tion` is, the cut `charge` words are not);
        // - every count but the one whose range cuts the file reads no doc-id map;
        // - after deletes, the counts still agree, the deleted rows left out.
        // This test pins that counting in blob ids gives the rows' answer and needs no map.
        let (merged, _merged_storage, _merged_cache) = counted_table(true);
        let (plain, _plain_storage, _plain_cache) = counted_table(false);
        let file = the_superfile_reader(&merged).await;
        let fts = file.fts().expect("fts");
        assert!(
            fts.has_doc_map(),
            "the merge must reorder for this test to mean anything"
        );
        let count = |st: &Supertable, filter: &str| -> String {
            answer_of(
                &st.reader().expect("reader"),
                &format!("SELECT count(*) AS n FROM supertable WHERE {filter}"),
            )
        };
        for (at, filter) in COUNTED_WHERES.iter().enumerate() {
            assert_eq!(count(&merged, filter), count(&plain, filter), "{filter}");
            if at < COUNTED_IN_BLOB_IDS {
                assert!(
                    !fts.doc_map_is_read(),
                    "the count under {filter} read the doc-id map"
                );
            }
        }
        // Spot checks against the generator, so both tables are not wrong the same way.
        let ones = (0..COUNTED_ROWS)
            .filter(|n| n % 11 != 10 && (n % 37 == 1 || n % 53 == 1))
            .count();
        assert!(count(&merged, "text_match(body, 't1')").contains(&ones.to_string()));
        for st in [&merged, &plain] {
            for n in COUNTED_DELETED {
                st.delete(col("body").eq(lit(counted_body(n).expect("a deleted row has a body"))))
                    .expect("delete");
            }
        }
        for filter in COUNTED_WHERES {
            assert_eq!(
                count(&merged, filter),
                count(&plain, filter),
                "{filter} after deletes"
            );
        }
    }

    #[test]
    fn a_count_asked_again_from_kept_postings_answers_the_same() {
        // The count fixture, reordered and row-ordered, over its storage alone, so the postings a
        // count fetches are kept; each of `COUNTED_WHERES` counted, then counted again, then the
        // same after deletes:
        // - every second count equals the first, and the reordered table's the row-ordered one's;
        // - after deletes the kept postings still answer right: the deleted rows are left out.
        // This test pins that serving a count from kept postings changes no answer.
        let (merged, merged_reads, _merged_storage) = counted_table_uncached(true);
        let (plain, _plain_reads, _plain_storage) = counted_table_uncached(false);
        // The same rows over a disk cache, which keeps no ranges: the oracle.
        let (oracle, _oracle_storage, _oracle_cache) = counted_table(true);
        let count = |st: &Supertable, filter: &str| -> String {
            answer_of(
                &st.reader().expect("reader"),
                &format!("SELECT count(*) AS n FROM supertable WHERE {filter}"),
            )
        };
        let check = |when: &str| {
            for filter in COUNTED_WHERES {
                let first = count(&merged, filter);
                assert_eq!(
                    count(&oracle, filter),
                    first,
                    "{filter} against the oracle {when}"
                );
                assert_eq!(count(&merged, filter), first, "{filter} asked again {when}");
                assert_eq!(count(&plain, filter), first, "{filter} row-ordered {when}");
                assert_eq!(
                    count(&plain, filter),
                    first,
                    "{filter} row-ordered again {when}"
                );
            }
        };
        check("before deletes");
        // The kept path ran: a term's count asked again reads nothing of the file.
        let read_before = merged_reads.reads_of(SUPERFILE_PATH_FRAGMENT);
        count(&merged, COUNTED_WHERES[0]);
        assert_eq!(
            merged_reads.reads_of(SUPERFILE_PATH_FRAGMENT),
            read_before,
            "{} asked again read the file",
            COUNTED_WHERES[0]
        );
        for st in [&merged, &plain, &oracle] {
            for n in COUNTED_DELETED {
                st.delete(col("body").eq(lit(counted_body(n).expect("a deleted row has a body"))))
                    .expect("delete");
            }
        }
        check("after deletes");
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_grouped_count_on_a_reordered_file_groups_postings() {
        // The count fixture, reordered and row-ordered as above, grouped by `svc` (with NULL and
        // the empty value), by `lvl`, and by both, under each of `COUNTED_WHERES`:
        // - the groups and their counts equal the row-ordered table's;
        // - grouped by `lvl` alone, which every row holds a value of, no doc-id map is read for
        //   a filter answered in blob ids;
        // - after deletes, the groups still agree, and no group counts zero rows.
        // This test pins that a grouped count in blob ids gives the rows' answer.
        let (merged, _merged_storage, _merged_cache) = counted_table(true);
        let (plain, _plain_storage, _plain_cache) = counted_table(false);
        let file = the_superfile_reader(&merged).await;
        let fts = file.fts().expect("fts");
        assert!(fts.has_doc_map(), "the merge must reorder");
        let grouped = |st: &Supertable, keys: &str, filter: &str| -> String {
            answer_of(
                &st.reader().expect("reader"),
                &format!(
                    "SELECT {keys}, count(*) AS c FROM supertable WHERE {filter} \
                     GROUP BY {keys} ORDER BY {keys} NULLS FIRST"
                ),
            )
        };
        for filter in &COUNTED_WHERES[..COUNTED_IN_BLOB_IDS] {
            assert_eq!(
                grouped(&merged, "lvl", filter),
                grouped(&plain, "lvl", filter),
                "{filter}"
            );
            assert!(
                !fts.doc_map_is_read(),
                "grouping {filter} by lvl read the doc-id map"
            );
        }
        for keys in ["svc", "lvl", "svc, lvl"] {
            for filter in COUNTED_WHERES {
                assert_eq!(
                    grouped(&merged, keys, filter),
                    grouped(&plain, keys, filter),
                    "{keys} under {filter}"
                );
            }
        }
        // After the deletes, `uq7` names only a deleted row: its group must not show as zero.
        for st in [&merged, &plain] {
            for n in COUNTED_DELETED {
                st.delete(col("body").eq(lit(counted_body(n).expect("a deleted row has a body"))))
                    .expect("delete");
            }
        }
        for keys in ["svc", "svc, lvl"] {
            for filter in COUNTED_WHERES {
                let answer = grouped(&merged, keys, filter);
                assert_eq!(
                    answer,
                    grouped(&plain, keys, filter),
                    "{keys} under {filter}"
                );
                assert!(
                    !answer.contains("| 0 |"),
                    "a zero group under {filter}: {answer}"
                );
            }
        }
        assert_eq!(
            grouped(&merged, "svc", "text_match(body, 'uq7')"),
            grouped(&plain, "svc", "text_match(body, 'uq7')"),
        );
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_ranked_search_reads_its_files_page_index_beside_it() {
        // A reordered superfile opened cold, then ranked searches with no row fetched after them:
        // - before them the reader holds no page index;
        // - a search for ids and scores alone reads none: its caller takes no rows;
        // - a search whose caller reads rows reads it, beside its own reads, so the take after it
        //   finds it.
        // This test pins the page index read ahead of the take that needs it, and only then.
        let (st, _storage_dir, _cache_dir) = mapped_body_tag_table(MAPPED_COMMITS);
        let file = the_superfile_reader(&st).await;
        assert!(
            file.loaded_parquet_metadata_with_page_index().is_none(),
            "a cold reader holds no page index"
        );
        let reader = st.reader().expect("reader");
        let search = |opts: Bm25SearchOptions| {
            reader
                .block_on(reader.bm25_search_scoped_async(
                    "body",
                    "shared",
                    MAPPED_FEW_HITS,
                    opts,
                    None,
                ))
                .expect("search")
        };
        assert_eq!(search(Bm25SearchOptions::new()).len(), MAPPED_FEW_HITS);
        tokio::time::sleep(Duration::from_millis(200)).await;
        assert!(
            file.loaded_parquet_metadata_with_page_index().is_none(),
            "a search for ids and scores reads no page index"
        );
        let hits = search(Bm25SearchOptions::new().reading_rows(true));
        assert_eq!(hits.len(), MAPPED_FEW_HITS);
        let read = tokio::time::timeout(Duration::from_secs(10), async {
            while file.loaded_parquet_metadata_with_page_index().is_none() {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await;
        assert!(read.is_ok(), "the search read the page index");
    }

    /// The prefix of the word every row of the mapped table's bodies says.
    const SHARED_PREFIX: &str = "shar";

    #[tokio::test(flavor = "multi_thread")]
    async fn a_prefix_search_reads_its_files_page_index_when_rows_follow() {
        // The same cold reordered superfile, then prefix searches:
        // - one for ids and scores alone reads no page index;
        // - one whose caller reads rows reads it beside the search, as a term search does.
        // This test pins the prefix search's page index read ahead of the take that needs it.
        let (st, _storage_dir, _cache_dir) = mapped_body_tag_table(MAPPED_COMMITS);
        let file = the_superfile_reader(&st).await;
        let reader = st.reader().expect("reader");
        let search = |rows_after: bool| {
            reader
                .block_on(reader.bm25_search_prefix_async(
                    "body",
                    SHARED_PREFIX,
                    MAPPED_FEW_HITS,
                    rows_after,
                ))
                .expect("search")
        };
        assert_eq!(search(false).len(), MAPPED_FEW_HITS);
        tokio::time::sleep(Duration::from_millis(200)).await;
        assert!(
            file.loaded_parquet_metadata_with_page_index().is_none(),
            "a search for ids and scores reads no page index"
        );
        assert_eq!(search(true).len(), MAPPED_FEW_HITS);
        let read = tokio::time::timeout(Duration::from_secs(10), async {
            while file.loaded_parquet_metadata_with_page_index().is_none() {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await;
        assert!(read.is_ok(), "the search read the page index");
    }
}
