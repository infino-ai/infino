// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! Vector kNN as a DataFusion table-valued function.
//!
//! `vector_search(column, query, k)` registers via `register_udtf`
//! and lowers to [`VectorSearchExec`], a custom `ExecutionPlan` that
//! calls the existing async
//! [`SupertableReader::vector_search`](crate::supertable::handle::SupertableReader::vector_search)
//! kernel inside `execute()` and resolves each
//! [`SuperfileHit`] to the supertable's `_id` + projected scalar
//! columns through
//! [`SuperfileReader::take_by_local_doc_ids`].
//!
//! ## Query shape
//!
//! ```sql
//! SELECT _id, score
//! FROM vector_search('embedding', '0.1,0.2, ... ,0.9', 10)
//! ORDER BY score
//! ```
//!
//! The query vector is a *function argument* — the vector column is
//! stripped from the SQL schema at commit and lives in the embedded
//! blob, so it can never be a scanned column. It is passed
//! either as a comma-separated string literal (robust; what the
//! benchmark harness emits) or a SQL array literal `[...]`
//! (`make_array`).
//!
//! Output schema = the supertable scalar schema (`_id` + scalar +
//! FTS columns) plus a `score: Float32` column. `score` is the
//! vector distance under the column's metric (cosine: `1 - dot`,
//! L2-sq: squared distance); **smaller is nearer**, so `ORDER BY
//! score` ascending lists nearest neighbours first. See
//! [`SuperfileHit::score`].

use std::{fmt, sync::Arc};

use arrow::compute::cast;
use arrow_array::{Array, ArrayRef, Float32Array, ListArray};
use arrow_schema::{DataType, SchemaRef};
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
    scalar::ScalarValue,
};
use futures::stream;

use crate::{
    superfile::reader::VectorSearchOptions,
    supertable::{
        error::QueryError,
        handle::{SupertableReader, WeakReader},
        query::{
            candidate::CandidatePlan,
            exec::common::{
                Arity, PushedPredicate, RowCheck, arg_to_string, arg_to_usize,
                candidate_plan_where_walks_pay, exact_scope, fill_top_k, fill_top_k_within,
                live_reader, output_schema_with_score, resolve_hits, scope_to_call,
                top_k_statistics, traced_tvf, widening_ended_short,
            },
            vector::{
                hits_id_score_batch, sql_id_score_projection, user_placement_for_scalar_resolve,
            },
        },
    },
    utils::trace::detail_span,
};

/// SQL name the TVF is registered under.
pub(crate) const VECTOR_SEARCH_UDTF: &str = "vector_search";

/// Arguments of `vector_search(column, query_vector, k)`.
pub(crate) const VECTOR_SEARCH_ARITY: Arity = Arity {
    min: 3,
    max: 3,
    arguments: "column, query_vector, k",
};

/// Register `vector_search(column, query, k)` on `ctx`, bound to the
/// query's pinned `reader` + scalar `schema`. Called from
/// [`Supertable::query_sql`](crate::supertable::handle::Supertable::query_sql).
pub(crate) fn register_vector_search(
    ctx: &SessionContext,
    reader: Arc<SupertableReader>,
    scalar_schema: SchemaRef,
) {
    ctx.register_udtf(
        VECTOR_SEARCH_UDTF,
        Arc::new(VectorSearchFunc::new(reader, scalar_schema)),
    );
}

/// `TableFunctionImpl` for `vector_search`. Holds the query's pinned
/// snapshot; `call` parses the SQL arguments and hands back a
/// per-invocation [`VectorSearchTable`].
#[derive(Debug)]
pub(crate) struct VectorSearchFunc {
    reader: WeakReader,
    scalar_schema: SchemaRef,
    output_schema: SchemaRef,
}

impl VectorSearchFunc {
    pub(crate) fn new(reader: Arc<SupertableReader>, scalar_schema: SchemaRef) -> Self {
        let output_schema = output_schema_with_score(&scalar_schema);
        Self {
            reader: WeakReader::from_reader(&reader),
            scalar_schema,
            output_schema,
        }
    }
}

impl TableFunctionImpl for VectorSearchFunc {
    fn call_with_args(&self, args: TableFunctionArgs) -> DfResult<Arc<dyn TableProvider>> {
        let args = args.exprs();
        VECTOR_SEARCH_ARITY.check(VECTOR_SEARCH_UDTF, args.len())?;
        let column = arg_to_string(&args[0], "column")?;
        let query = arg_to_query_vector(&args[1])?;
        let k = arg_to_usize(&args[2], "k")?;
        let reader = live_reader(&self.reader, "vector_search")?;
        scope_to_call(
            VECTOR_SEARCH_UDTF,
            Arc::new(VectorSearchTable {
                reader,
                column,
                query,
                k,
                options: VectorSearchOptions::new(),
                scalar_schema: Arc::clone(&self.scalar_schema),
                output_schema: Arc::clone(&self.output_schema),
            }),
        )
    }
}

/// One parsed `vector_search(...)` invocation as a `TableProvider`.
/// `scan` lowers to [`VectorSearchExec`]; the TVF's `k` is the top-k
/// bound, `WHERE` filters scope the kNN and fill that `k` (see
/// [`supports_filters_pushdown`](Self::supports_filters_pushdown)),
/// and `LIMIT` is not pushed in.
pub(super) struct VectorSearchTable {
    pub(super) reader: Arc<SupertableReader>,
    column: String,
    query: Vec<f32>,
    k: usize,
    options: VectorSearchOptions,
    scalar_schema: SchemaRef,
    output_schema: SchemaRef,
}

impl fmt::Debug for VectorSearchTable {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("VectorSearchTable")
            .field("column", &self.column)
            .field("k", &self.k)
            .field("dim", &self.query.len())
            .finish()
    }
}

#[async_trait]
impl TableProvider for VectorSearchTable {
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
        let exec = VectorSearchExec::try_new(
            Arc::clone(&self.reader),
            self.column.clone(),
            self.query.clone(),
            self.k,
            self.options,
            Arc::clone(&self.scalar_schema),
            Arc::clone(&self.output_schema),
            projection.map(<[usize]>::to_vec),
            filters.to_vec(),
        )?;
        Ok(Arc::new(exec))
    }

    /// Report every `WHERE` filter as `Inexact`. DataFusion then both hands
    /// the predicates to [`scan`](Self::scan) — so a bounded FTS predicate
    /// is pushed into the kNN (each superfile's kernel ranks distance only
    /// among matching rows, yielding the true k-nearest among matches
    /// instead of a post-filtered global top-k that underflows for selective
    /// filters) — **and** keeps a `FilterExec` above the scan that re-applies
    /// the exact predicate. Correctness never depends on the pushdown.
    ///
    /// The FTS candidate plan is a token-match *superset* of exact SQL
    /// equality. For columns whose tokenization is 1:1 with the literal
    /// (keyword / categorical values) the pushdown is exact and the
    /// `FilterExec` drops nothing. Where it is not — a literal that is a
    /// sub-token of larger text, or a predicate no index bounds at all —
    /// the exec applies the exact predicate to its own rows and widens the
    /// kNN until `k` survive (`fill_top_k`). When that widening ends short
    /// at a ceiling below the table's size, it evaluates the predicate over
    /// the scope's rows (`exact_scope`) and runs one filtered search within
    /// exactly the rows it keeps, so the rows the predicate rejects no
    /// longer use up the search. That search is still approximate: the
    /// filtered kernel probes a bounded number of clusters (raised for a
    /// rare filter) and sub-clusters per cell, so a matching row in a
    /// cluster it never reaches is missed. Its recall is the filtered
    /// kernel's, the same as a bounded plan's. A predicate it cannot
    /// evaluate before ranking (one on `score`) keeps what the widening
    /// found.
    fn supports_filters_pushdown(
        &self,
        filters: &[&Expr],
    ) -> DfResult<Vec<TableProviderFilterPushDown>> {
        Ok(vec![TableProviderFilterPushDown::Inexact; filters.len()])
    }
}

/// Custom `ExecutionPlan` that runs the vector kNN kernel on the
/// query runtime inside `execute()` and emits the resolved
/// `_id` + scalar columns + `score`.
struct VectorSearchExec {
    reader: Arc<SupertableReader>,
    column: String,
    query: Vec<f32>,
    k: usize,
    options: VectorSearchOptions,
    /// `WHERE` predicates DataFusion pushed into this scan (reported
    /// `Inexact`); lowered to a [`CandidatePlan`] in `execute`.
    filters: Vec<Expr>,
    /// Scalar schema, used as the resolve projection.
    scalar_schema: SchemaRef,
    /// Full (pre-projection) output schema: scalar columns + score.
    output_schema: SchemaRef,
    /// Optional projection into `output_schema`.
    projection: Option<Vec<usize>>,
    /// Output schema after `projection`.
    projected_schema: SchemaRef,
    cache: Arc<PlanProperties>,
    /// What the planner is told about this search's size, built once:
    /// DataFusion asks on every optimizer pass. See [`top_k_statistics`].
    statistics: Arc<Statistics>,
}

impl VectorSearchExec {
    #[allow(clippy::too_many_arguments)]
    fn try_new(
        reader: Arc<SupertableReader>,
        column: String,
        query: Vec<f32>,
        k: usize,
        options: VectorSearchOptions,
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
            options,
            filters,
            scalar_schema,
            output_schema,
            projection,
            projected_schema,
            cache,
            statistics,
        })
    }
}

impl fmt::Debug for VectorSearchExec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "VectorSearchExec: column={}, k={}, dim={}",
            self.column,
            self.k,
            self.query.len()
        )
    }
}

impl DisplayAs for VectorSearchExec {
    fn fmt_as(&self, _t: DisplayFormatType, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "VectorSearchExec: column={}, k={}, dim={}",
            self.column,
            self.k,
            self.query.len()
        )
    }
}

impl ExecutionPlan for VectorSearchExec {
    fn name(&self) -> &'static str {
        "VectorSearchExec"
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
                "VectorSearchExec has a single partition; asked for {partition}"
            )));
        }
        let reader = Arc::clone(&self.reader);
        let column = self.column.clone();
        let query = self.query.clone();
        let k = self.k;
        let options = self.options;
        let filters = self.filters.clone();
        let scalar_schema = Arc::clone(&self.scalar_schema);
        let output_schema = Arc::clone(&self.output_schema);
        let projection = self.projection.clone();
        let projected_schema = Arc::clone(&self.projected_schema);
        let id_score_projection = sql_id_score_projection(
            &output_schema,
            projection.as_deref(),
            reader.options().id_column.as_str(),
        );

        let fut = async move {
            // Lower the pushed-down `WHERE` filters to an FTS candidate
            // plan. A bounded plan is pushed into the kNN (the kernel ranks
            // distance only among matching rows); `Unbounded` (no
            // FTS-resolvable predicate, or none pushed) runs the plain kNN.
            // Either way the exact predicate is then applied to the
            // resolved rows and the search widened until `k` survive; when
            // the widening ends short at a ceiling below the table's size,
            // the function evaluates the predicate over the scope's rows
            // itself and searches within exactly those (`exact_scope`), so
            // nearer rows a superset bound or a scalar predicate rejects no
            // longer use up the search. What the filtered search then misses
            // is what its cluster probes don't reach.
            let predicate = PushedPredicate::compile(&filters, &output_schema);
            let checks_rows = match &predicate {
                Some(predicate) => RowCheck::new(&reader, predicate, &output_schema)?.is_some(),
                None => false,
            };
            let plan = candidate_plan_where_walks_pay(reader.manifest(), &filters, checks_rows);
            // The superfiles a bounded plan may match in, chosen once for every widening round. A
            // search for no rows finds none, so it reads nothing to choose them.
            let superfiles = match &plan {
                plan if k == 0 || matches!(plan, CandidatePlan::Unbounded) => Vec::new(),
                bounded => {
                    reader
                        .superfiles_a_where_may_match(&filters, bounded)
                        .await?
                }
            };
            let search = |want: usize| {
                let reader = &reader;
                let column = &column;
                let query = &query;
                let plan = &plan;
                let superfiles = &superfiles;
                async move {
                    let hits = match plan {
                        CandidatePlan::Unbounded => {
                            reader
                                .vector_search_async(column, query, want, options)
                                .await?
                        }
                        bounded => {
                            reader
                                .vector_hits_filtered_by_plan(
                                    column, query, want, options, superfiles, bounded,
                                )
                                .await?
                        }
                    };
                    Ok::<_, QueryError>(hits)
                }
            };
            // Unstamped hits fall through to placement rather than failing
            // the query. The free-column fast path decodes nothing, so it
            // can only serve a query with no predicate to check.
            if filters.is_empty()
                && let Some(indices) = id_score_projection
            {
                let hits = search(k).await?;
                if hits.iter().all(|hit| hit.stable_id.is_some()) {
                    return hits_id_score_batch(&reader, &hits)?
                        .project(&indices)
                        .map_err(|e| QueryError::internal(e).into());
                }
                let hits = user_placement_for_scalar_resolve(&reader, &hits).await?;
                return resolve_hits(
                    &reader,
                    &hits,
                    &scalar_schema,
                    &output_schema,
                    projection.as_deref(),
                )
                .await;
            }
            let placed = |want: usize| {
                let search = &search;
                let reader = &reader;
                async move {
                    let hits = search(want).await?;
                    user_placement_for_scalar_resolve(reader, &hits).await
                }
            };
            // Widen first, up to the fill's ceiling: the rounds stop as soon
            // as `k` of the nearest pass the predicate, which for a predicate
            // most rows near the query satisfy is a round or two.
            let widened = fill_top_k(
                &reader,
                k,
                predicate.as_ref(),
                &scalar_schema,
                &output_schema,
                projection.as_deref(),
                placed,
            )
            .await?;
            let Some(predicate) = predicate.as_ref() else {
                return Ok(widened);
            };
            if !widening_ended_short(&reader, k, widened.num_rows()) {
                return Ok(widened);
            }
            // Short at the ceiling: rows the predicate keeps may sit farther
            // than every hit the widening looked at. Check the predicate on
            // the scope's rows, and search within exactly the ones it keeps.
            let scope = reader.candidate_scope(&filters, &plan).await?;
            let Some(exact) = exact_scope(&reader, &scope, predicate, &output_schema).await? else {
                return Ok(widened);
            };
            let within = |want: usize| {
                let reader = &reader;
                let column = &column;
                let query = &query;
                let exact = &exact;
                async move {
                    let hits = reader
                        .vector_hits_within_scope(column, query, want, options, exact)
                        .await?;
                    user_placement_for_scalar_resolve(reader, &hits).await
                }
            };
            fill_top_k_within(
                &reader,
                k,
                Some(predicate),
                &scalar_schema,
                &output_schema,
                projection.as_deref(),
                k,
                false,
                within,
            )
            .await
        };

        let span = detail_span!(
            "tvf.vector_search",
            k = self.k,
            rows_out = tracing::field::Empty
        );
        let fut = traced_tvf(span, fut);
        let stream = stream::once(fut);
        Ok(Box::pin(RecordBatchStreamAdapter::new(
            projected_schema,
            stream,
        )))
    }
}

/// Extract the query vector from a comma-separated string literal or
/// a SQL array literal (`make_array(...)`).
///
/// `pub(crate)` so `hybrid_search` parses its `q_vec` argument
/// through the exact same path as `vector_search`.
pub(crate) fn arg_to_query_vector(expr: &Expr) -> DfResult<Vec<f32>> {
    match expr {
        Expr::Literal(ScalarValue::Utf8(Some(s)), _)
        | Expr::Literal(ScalarValue::LargeUtf8(Some(s)), _)
        | Expr::Literal(ScalarValue::Utf8View(Some(s)), _) => parse_csv_floats(s),
        // SQL array literal `[...]`: the planner const-folds an
        // all-literal `make_array(...)` into a single-row `List`
        // scalar before the TVF is called.
        Expr::Literal(ScalarValue::List(list), _) => list_literal_to_f32(list),
        // Unfolded `make_array(...)` (e.g. with a non-literal arg).
        Expr::ScalarFunction(sf) if sf.func.name() == "make_array" => {
            sf.args.iter().map(scalar_expr_to_f32).collect()
        }
        other => Err(DataFusionError::Plan(format!(
            "vector_search query vector must be a comma-separated string or array literal, got {other:?}"
        ))),
    }
}

/// Convert a single-row `List` scalar (`[a, b, c]`) to `Vec<f32>`.
fn list_literal_to_f32(list: &ListArray) -> DfResult<Vec<f32>> {
    if list.len() != 1 {
        return Err(DataFusionError::Plan(format!(
            "vector_search query vector list literal must have exactly one row, got {}",
            list.len()
        )));
    }
    array_to_f32(&list.value(0))
}

/// Cast an arbitrary numeric array to `f32` and collect, rejecting
/// nulls (a query vector must be fully specified).
fn array_to_f32(values: &ArrayRef) -> DfResult<Vec<f32>> {
    let casted = cast(values, &DataType::Float32).map_err(|e| {
        DataFusionError::Plan(format!(
            "vector_search query vector: cannot cast elements to f32: {e}"
        ))
    })?;
    let arr = casted
        .as_any()
        .downcast_ref::<Float32Array>()
        .ok_or_else(|| {
            DataFusionError::Plan("vector_search query vector: cast did not yield Float32".into())
        })?;
    if arr.null_count() > 0 {
        return Err(DataFusionError::Plan(
            "vector_search query vector contains null elements".into(),
        ));
    }
    Ok(arr.values().iter().copied().collect())
}

fn parse_csv_floats(s: &str) -> DfResult<Vec<f32>> {
    let out: Vec<f32> = s
        .split(',')
        .map(str::trim)
        .filter(|p| !p.is_empty())
        .map(|p| {
            p.parse::<f32>().map_err(|e| {
                DataFusionError::Plan(format!(
                    "vector_search query vector: cannot parse '{p}' as f32: {e}"
                ))
            })
        })
        .collect::<DfResult<_>>()?;
    if out.is_empty() {
        return Err(DataFusionError::Plan(
            "vector_search query vector is empty".to_string(),
        ));
    }
    Ok(out)
}

fn scalar_expr_to_f32(expr: &Expr) -> DfResult<f32> {
    match expr {
        Expr::Literal(sv, _) => scalar_to_f32(sv),
        other => Err(DataFusionError::Plan(format!(
            "vector_search array element must be a numeric literal, got {other:?}"
        ))),
    }
}

fn scalar_to_f32(sv: &ScalarValue) -> DfResult<f32> {
    match sv {
        ScalarValue::Float32(Some(v)) => Ok(*v),
        ScalarValue::Float64(Some(v)) => Ok(*v as f32),
        ScalarValue::Int64(Some(v)) => Ok(*v as f32),
        ScalarValue::Int32(Some(v)) => Ok(*v as f32),
        ScalarValue::UInt64(Some(v)) => Ok(*v as f32),
        ScalarValue::UInt32(Some(v)) => Ok(*v as f32),
        other => Err(DataFusionError::Plan(format!(
            "vector_search numeric literal expected, got {other:?}"
        ))),
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use arrow_array::{
        Array, Decimal128Array, FixedSizeListArray, Int32Array, Int64Array, LargeStringArray,
        RecordBatch, StringArray,
        types::{Float32Type, Int32Type},
    };
    use arrow_schema::{Field, Schema};
    use datafusion::prelude::{col, lit};
    use rayon::ThreadPoolBuilder;
    use tempfile::TempDir;

    use super::*;
    use crate::{
        memory::ConnectionMemoryBudget,
        storage::{LocalFsStorageProvider, StorageProvider},
        superfile::{
            builder::{FtsConfig, VectorConfig},
            fts::reader::{BoolMode, QUERY_DICT_SHARE_PERCENT},
            vector::{distance::Metric, rerank_codec::RerankCodec},
        },
        supertable::{
            Supertable, SupertableOptions,
            manifest::ManifestSnapshot,
            query::{
                candidate::LIKE_MAX_TERMS, exec::common::OVER_FETCH_MIN_CEILING,
                provider::dictionary_walk_pays,
            },
            reader_cache::disk::test_support::RecordingStorage,
        },
        test_helpers::{
            fault_storage::{FaultOp, FaultStorage},
            lazy_disk_cache_without_promotion,
        },
    };

    /// Part of the URI of every object of a table's term index: its root and its slices.
    const TERM_INDEX_URI_FRAGMENT: &str = "term-index/";

    /// Moves manifest id ranges away from every real generated id.
    const INVALID_ID_RANGE_OFFSET: i128 = 1_i128 << 100;

    /// Rows in the filtered vector search test's table; with [`DICT_TEST_WORDS_PER_ROW`] they make
    /// a dictionary of a few MiB.
    const DICT_TEST_ROWS: usize = 20_000;

    /// Words per row that no other row has, which set the dictionary's size.
    const DICT_TEST_WORDS_PER_ROW: usize = 30;

    /// Distinct `rust…` words across those rows: the vocabulary the test's `LIKE 'rust…%'`s expand
    /// over.
    const DICT_TEST_RUST_WORDS: usize = 500;

    /// Distinct `tokio…` words across those rows; no `LIKE` in the test matches them.
    const DICT_TEST_TOKIO_WORDS: usize = 300;

    /// A limit that dictionary fits under but its share does not, leaving the query room.
    const NO_ROOM_FOR_A_DICTIONARY: u64 = 8 * 1024 * 1024;

    // ---- vector-column test harness (mirrors query::vector tests) ----

    fn fixed_list_f32(dim: usize) -> DataType {
        DataType::FixedSizeList(
            Arc::new(Field::new("item", DataType::Float32, true)),
            dim as i32,
        )
    }

    fn options_one_superfile_per_commit(dim: usize) -> SupertableOptions {
        let pool = Arc::new(
            ThreadPoolBuilder::new()
                .num_threads(1)
                .build()
                .expect("pool"),
        );
        let schema = Arc::new(Schema::new(vec![
            Field::new("title", DataType::LargeUtf8, false),
            Field::new("emb", fixed_list_f32(dim), false),
        ]));
        SupertableOptions::new(
            schema,
            vec![FtsConfig::new("title")],
            vec![VectorConfig {
                column: "emb".into(),
                dim,
                rot_seed: 7,
                metric: Metric::Cosine,
                rerank_codec: RerankCodec::Fp32,
                provided_centroids: None,
            }],
        )
        .expect("valid options")
        .with_writer_pool(pool)
    }

    /// Doc `i` gets a one-hot vector at dim `(start + i) % dim`.
    fn build_vector_batch(start: u64, n: usize, dim: usize, schema: Arc<Schema>) -> RecordBatch {
        let titles = LargeStringArray::from((0..n).map(|i| format!("doc {i}")).collect::<Vec<_>>());
        let mut flat = Vec::<f32>::with_capacity(n * dim);
        for i in 0..n {
            let global = (start as usize) + i;
            for d in 0..dim {
                flat.push(if d == global % dim { 1.0 } else { 0.0 });
            }
        }
        let fsl = FixedSizeListArray::try_new(
            Arc::new(Field::new("item", DataType::Float32, true)),
            dim as i32,
            Arc::new(Float32Array::from(flat)) as ArrayRef,
            None,
        )
        .expect("FSL");
        RecordBatch::try_new(schema, vec![Arc::new(titles), Arc::new(fsl)]).expect("batch")
    }

    /// Single-superfile supertable with `n` one-hot docs.
    fn supertable_one_superfile(dim: usize, n: usize) -> Supertable {
        let st = Supertable::create(options_one_superfile_per_commit(dim)).expect("create");
        let mut w = st.writer().expect("writer");
        let schema = st.options().schema.clone();
        w.append(&build_vector_batch(0, n, dim, schema))
            .expect("append");
        w.commit().expect("commit");
        st
    }

    /// Single-superfile table for filter-pushdown tests. Doc `i` has vector
    /// `[1, i, 0, …]`, whose cosine distance to the query `[1, 0, …]` is
    /// `1 - 1/√(1+i²)` — strictly increasing in `i`, so doc 0 is nearest and
    /// distance ranks by index. The nearest `n_common` docs get title
    /// `"common"`, the farther ones `"rare"`. So the unfiltered top-k is
    /// all-`common` while `rare` docs sit farther out: a post-filter on
    /// `title = 'rare'` over the global top-k would underflow, which is
    /// exactly what the pushdown must avoid. Requires `dim >= 2`.
    fn supertable_for_pushdown(dim: usize, n: usize, n_common: usize) -> Supertable {
        let titles: Vec<String> = (0..n)
            .map(|i| if i < n_common { "common" } else { "rare" }.to_owned())
            .collect();
        supertable_ranked_by_index(dim, &titles)
    }

    /// Single-superfile table where doc `i` carries `titles[i]` and the
    /// vector `[1, i, 0, …]`, so distance to the query `[1, 0, …]` ranks by
    /// index (see [`supertable_for_pushdown`]). Requires `dim >= 2`.
    fn supertable_ranked_by_index(dim: usize, titles: &[String]) -> Supertable {
        supertable_ranked_by_index_with(options_one_superfile_per_commit(dim), dim, titles)
    }

    /// [`supertable_ranked_by_index`] created with `options`.
    fn supertable_ranked_by_index_with(
        options: SupertableOptions,
        dim: usize,
        titles: &[String],
    ) -> Supertable {
        let n = titles.len();
        let st = Supertable::create(options).expect("create");
        let mut w = st.writer().expect("writer");
        let schema = st.options().schema.clone();
        let titles = LargeStringArray::from(titles.iter().map(String::as_str).collect::<Vec<_>>());
        let mut flat = Vec::<f32>::with_capacity(n * dim);
        for i in 0..n {
            for d in 0..dim {
                flat.push(match d {
                    0 => 1.0,
                    1 => i as f32,
                    _ => 0.0,
                });
            }
        }
        let fsl = FixedSizeListArray::try_new(
            Arc::new(Field::new("item", DataType::Float32, true)),
            dim as i32,
            Arc::new(Float32Array::from(flat)) as ArrayRef,
            None,
        )
        .expect("FSL");
        let batch =
            RecordBatch::try_new(schema, vec![Arc::new(titles), Arc::new(fsl)]).expect("batch");
        w.append(&batch).expect("append");
        w.commit().expect("commit");
        st
    }

    /// Count rows across `batches` whose `title` equals `want`.
    fn count_title(batches: &[RecordBatch], want: &str) -> usize {
        batches
            .iter()
            .map(|b| {
                let t = col_str(b, "title");
                (0..t.len()).filter(|&i| t.value(i) == want).count()
            })
            .sum()
    }

    /// `"1,0,0,..."` one-hot query targeting `active`.
    fn csv_one_hot(dim: usize, active: usize) -> String {
        (0..dim)
            .map(|d| if d == active { "1" } else { "0" })
            .collect::<Vec<_>>()
            .join(",")
    }

    fn col_f32<'a>(batch: &'a RecordBatch, name: &str) -> &'a Float32Array {
        let idx = batch.schema().index_of(name).expect("column present");
        batch
            .column(idx)
            .as_any()
            .downcast_ref::<Float32Array>()
            .expect("f32 column")
    }

    fn col_id<'a>(batch: &'a RecordBatch, name: &str) -> &'a Decimal128Array {
        let idx = batch.schema().index_of(name).expect("column present");
        batch
            .column(idx)
            .as_any()
            .downcast_ref::<Decimal128Array>()
            .expect("decimal128 _id column")
    }

    fn col_str<'a>(batch: &'a RecordBatch, name: &str) -> &'a LargeStringArray {
        let idx = batch.schema().index_of(name).expect("column present");
        batch
            .column(idx)
            .as_any()
            .downcast_ref::<LargeStringArray>()
            .expect("large utf8 column")
    }

    // ---- arg parsing (unit) ----

    /// `array_to_f32` casts numeric elements to f32 and rejects null elements
    /// (a query vector cannot carry missing components).
    #[test]
    fn array_to_f32_casts_ints_and_rejects_nulls() {
        use std::sync::Arc;

        use arrow_array::ArrayRef;
        let ints: ArrayRef = Arc::new(Int32Array::from(vec![1, 2, 3]));
        assert_eq!(
            super::array_to_f32(&ints).expect("cast ints"),
            vec![1.0f32, 2.0, 3.0]
        );
        let with_null: ArrayRef = Arc::new(Int32Array::from(vec![Some(1), None]));
        assert!(super::array_to_f32(&with_null).is_err());
    }

    #[test]
    fn arg_to_query_vector_parses_csv_string() {
        let v = arg_to_query_vector(&lit("0.5, 1, -2.25")).expect("csv vector");
        assert_eq!(v, vec![0.5, 1.0, -2.25]);
    }

    #[test]
    fn arg_to_query_vector_rejects_empty_and_garbage() {
        assert!(arg_to_query_vector(&lit("")).is_err());
        assert!(arg_to_query_vector(&lit("1,foo,3")).is_err());
    }

    // ---- end-to-end through query_sql ----

    #[test]
    fn vector_search_tvf_emits_id_and_score_in_distance_order() {
        // 6 docs → 6 one-doc cells, within the default probe budget
        // (`DEFAULT_NPROBE` = 6), so k = n_docs resolves every doc. Same IVF
        // semantics as a drained hidden table of this shape; 8 docs would
        // leave 2 cells unprobed by design (approximate search), which is not
        // what this test is about.
        let dim = 16;
        let n = 6;
        let st = supertable_one_superfile(dim, n);
        let sql = format!(
            "SELECT _id, title, score FROM vector_search('emb', '{}', {n})",
            csv_one_hot(dim, 0)
        );
        let batches = st
            .reader()
            .expect("reader")
            .query_sql(&sql)
            .expect("query_sql");
        let total: usize = batches.iter().map(|b| b.num_rows()).sum();
        assert_eq!(total, n, "single superfile, k=n → all docs resolved");

        let b = &batches[0];
        assert_eq!(b.num_columns(), 3);
        // Doc 0 is the exact one-hot match at dim 0 → nearest. `title`
        // is the deterministic anchor (`_id` is generator-assigned).
        assert_eq!(col_str(b, "title").value(0), "doc 0");
        // `_id` resolved for every row: n distinct, non-null keys.
        let ids = col_id(b, "_id");
        assert_eq!(ids.null_count(), 0);
        let unique: HashSet<i128> = (0..ids.len()).map(|i| ids.value(i)).collect();
        assert_eq!(unique.len(), n, "each hit resolves to a distinct _id");
        // Native emission order (no ORDER BY) is ascending distance.
        let score = col_f32(b, "score");
        for i in 1..score.len() {
            assert!(
                score.value(i - 1) <= score.value(i),
                "scores must be ascending: {} then {}",
                score.value(i - 1),
                score.value(i)
            );
        }
    }

    #[test]
    fn vector_search_tvf_id_only_uses_stable_ids_without_scalar_placement() {
        let dim = 16;
        let n = 6;
        let st = supertable_one_superfile(dim, n);
        let query = csv_one_hot(dim, 0);
        let resolved = st
            .reader()
            .expect("reader")
            .query_sql(&format!(
                "SELECT _id, title FROM vector_search('emb', '{query}', {n})"
            ))
            .expect("baseline scalar-resolved query");
        let expected: Vec<i128> = (0..resolved[0].num_rows())
            .map(|row| col_id(&resolved[0], "_id").value(row))
            .collect();

        // Make manifest range lookup unable to locate any generated id.
        // MultiCell vector hits still carry their exact stable ids inline, so
        // an id-only SQL projection must not enter scalar-placement lookup.
        let manifest = st.inner().manifest.load_full();
        let entries = manifest
            .superfiles
            .iter()
            .map(|entry| {
                let mut shifted = entry.as_ref().clone();
                shifted.id_min += INVALID_ID_RANGE_OFFSET;
                shifted.id_max += INVALID_ID_RANGE_OFFSET;
                Arc::new(shifted)
            })
            .collect();
        let altered = ManifestSnapshot::new(
            manifest.manifest_id,
            Arc::clone(&manifest.options),
            entries,
            None,
            None,
        )
        .with_partition_strategy(manifest.get_partition_strategy());
        let altered = match manifest.get_global_vector_index() {
            Some(index) => altered.with_global_vector_index(index),
            None => altered,
        };
        drop(manifest);
        st.inner().manifest.store(Arc::new(altered));

        let batches = st
            .reader()
            .expect("reader")
            .query_sql(&format!(
                "SELECT _id FROM vector_search('emb', '{query}', {n})"
            ))
            .expect("id-only query must use inline stable ids");
        let actual: Vec<i128> = (0..batches[0].num_rows())
            .map(|row| col_id(&batches[0], "_id").value(row))
            .collect();
        assert_eq!(actual, expected);
    }

    #[test]
    fn vector_search_tvf_where_pushdown_returns_knn_among_matching() {
        let dim = 16;
        let k = 3;
        // Docs 0..=2 are "common" (nearest), docs 3..=7 are "rare" (farther).
        let st = supertable_for_pushdown(dim, 8, 3);
        let q = csv_one_hot(dim, 0);

        // Guard: the unfiltered top-k is entirely "common", so post-filtering
        // it on `title = 'rare'` would underflow (fewer than k rows). This is
        // the condition the pushdown exists to fix.
        let unfiltered = st
            .reader()
            .expect("reader")
            .query_sql(&format!(
                "SELECT title, score FROM vector_search('emb', '{q}', {k})"
            ))
            .expect("query_sql");
        let rare_in_topk = count_title(&unfiltered, "rare");
        assert!(
            rare_in_topk < k,
            "guard: unfiltered top-{k} holds {rare_in_topk} rare rows (< {k}); \
             a post-filter would underflow"
        );

        // Pushdown: rank distance only among matching ("rare") rows, so we get
        // exactly the k nearest rare docs — no underflow, every row matches.
        let filtered = st
            .reader()
            .expect("reader")
            .query_sql(&format!(
                "SELECT title, score FROM vector_search('emb', '{q}', {k}) WHERE title = 'rare'"
            ))
            .expect("query_sql");
        let total: usize = filtered.iter().map(|b| b.num_rows()).sum();
        assert_eq!(
            total, k,
            "filtered search returns exactly k rows (the k nearest rare docs)"
        );
        assert_eq!(
            count_title(&filtered, "rare"),
            k,
            "every returned row satisfies the filter"
        );
        for b in &filtered {
            let s = col_f32(b, "score");
            for i in 1..s.len() {
                assert!(s.value(i - 1) <= s.value(i), "scores must be ascending");
            }
        }
    }

    #[test]
    fn vector_search_tvf_where_non_fts_predicate_falls_back() {
        let dim = 16;
        let k = 3;
        let st = supertable_for_pushdown(dim, 8, 3);
        let q = csv_one_hot(dim, 0);
        // `score` is not an FTS column, so the candidate plan is Unbounded:
        // the plain kNN runs and the FilterExec applies the predicate. Every
        // cosine distance here is >= 0, so all k rows survive — proving the
        // unbounded path still returns correct results end-to-end.
        let rows = st
            .reader()
            .expect("reader")
            .query_sql(&format!(
                "SELECT title, score FROM vector_search('emb', '{q}', {k}) WHERE score >= 0.0"
            ))
            .expect("query_sql");
        let total: usize = rows.iter().map(|b| b.num_rows()).sum();
        assert_eq!(total, k, "unbounded predicate falls back to plain kNN");
    }

    /// A predicate the index cannot bound at all (`<>` lowers to
    /// `Unbounded`) still fills `k`: the function applies it to its own
    /// rows and widens the kNN until `k` survive — where a post-filtered
    /// global top-k returned nothing.
    #[test]
    fn vector_search_tvf_where_unbounded_predicate_fills_k() {
        let dim = 16;
        let k = 3;
        // Docs 0..=2 are "common" (nearest), docs 3..=7 are "rare".
        let st = supertable_for_pushdown(dim, 8, 3);
        let q = csv_one_hot(dim, 0);
        let rows = st
            .reader()
            .expect("reader")
            .query_sql(&format!(
                "SELECT title, score FROM vector_search('emb', '{q}', {k}) WHERE title <> 'common'"
            ))
            .expect("query_sql");
        let total: usize = rows.iter().map(|b| b.num_rows()).sum();
        assert_eq!(total, k, "k rows survive after over-fetching");
        assert_eq!(
            count_title(&rows, "rare"),
            k,
            "every row satisfies the predicate"
        );
        for b in &rows {
            let s = col_f32(b, "score");
            for i in 1..s.len() {
                assert!(s.value(i - 1) <= s.value(i), "still nearest-first");
            }
        }
    }

    /// Rows nearer the query than every matching one in the test below: more
    /// than the widening's ceiling lets a small `k` look at, so a fill that
    /// only widens stops with every matching row still beyond it.
    const N_NEAR_PAST_THE_CEILING: usize = OVER_FETCH_MIN_CEILING + 100;

    /// Matching rows, all farther from the query than the
    /// [`N_NEAR_PAST_THE_CEILING`] rows the predicate rejects.
    const N_FAR_PAST_THE_CEILING: usize = 5;

    /// Matching rows past the rejected ones in the common-match test: three
    /// of every four rows, so the filter's selectivity raises the filtered
    /// search's cluster probes only twofold.
    const N_MANY_FAR: usize = 30_000;

    /// Vector width of the past-the-ceiling tests: the engine's smallest.
    const PAST_THE_CEILING_DIM: usize = 16;

    /// A predicate no index bounds, whose rows all sit past the widening's
    /// ceiling: the function still finds them, because a short first round
    /// makes it evaluate the predicate over the scope's rows and search
    /// within exactly those. Returns `k` when `k` match, every one when
    /// fewer do, and an aggregate counts all of them.
    #[test]
    fn vector_search_tvf_where_unbounded_predicate_reaches_rows_past_the_fill_ceiling() {
        let titles = common_then_rare(N_NEAR_PAST_THE_CEILING);
        let st = supertable_ranked_by_index(PAST_THE_CEILING_DIM, &titles);
        assert_finds_the_rare_rows(&st);
    }

    /// The same search on a table whose rows have been moved into the hidden
    /// vector index: the filtered search over the exact pass's rows routes
    /// drained rows to the index's cells, and still finds the rare rows.
    #[test]
    fn vector_search_tvf_where_reaches_rows_past_the_fill_ceiling_in_the_vector_index() {
        let dir = TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let titles = common_then_rare(N_NEAR_PAST_THE_CEILING);
        let options = options_one_superfile_per_commit(PAST_THE_CEILING_DIM).with_storage(storage);
        let st = supertable_ranked_by_index_with(options, PAST_THE_CEILING_DIM, &titles);
        st.drain_vectors_to_cells_sync().expect("drain");
        let hidden = st.vector_index_table().expect("hidden index");
        assert_eq!(
            hidden.reader().expect("hidden reader").n_docs_total(),
            titles.len() as u64,
            "every row is in the vector index"
        );
        assert_finds_the_rare_rows(&st);
    }

    /// A table whose rows are not in the vector index yet, where most rows
    /// match but every one sits past the rejected rows nearest the query:
    /// the widening finds none, and the filter keeps so many rows that the
    /// filtered search raises its cluster probes little. The nearest
    /// matching rows must still come back.
    #[test]
    fn vector_search_tvf_where_reaches_a_common_match_past_the_fill_ceiling() {
        let titles: Vec<String> = (0..N_NEAR_PAST_THE_CEILING + N_MANY_FAR)
            .map(|i| {
                if i < N_NEAR_PAST_THE_CEILING {
                    "common"
                } else {
                    "rare"
                }
                .to_owned()
            })
            .collect();
        let st = supertable_ranked_by_index(PAST_THE_CEILING_DIM, &titles);
        let reader = st.reader().expect("reader");
        let q = csv_one_hot(PAST_THE_CEILING_DIM, 0);
        let k = 10;
        let rows = reader
            .query_sql(&format!(
                "SELECT title, _id FROM vector_search('emb', '{q}', {k}) WHERE title <> 'common'"
            ))
            .expect("filtered query_sql");
        assert_eq!(titles_of(&rows), vec!["rare"; k]);
        // Distance grows with the row's place, and ids follow it: the k
        // nearest matching rows are the k first.
        let nearest = reader
            .query_sql(&format!(
                "SELECT _id FROM supertable WHERE title <> 'common' ORDER BY _id LIMIT {k}"
            ))
            .expect("nearest by place");
        let ids = |batches: &[RecordBatch]| -> Vec<i128> {
            batches
                .iter()
                .flat_map(|b| {
                    let ids = col_id(b, "_id");
                    (0..ids.len()).map(|i| ids.value(i)).collect::<Vec<_>>()
                })
                .collect()
        };
        assert_eq!(ids(&rows), ids(&nearest), "the k nearest matching rows");
    }

    /// `n_common` titles `"common"`, then [`N_FAR_PAST_THE_CEILING`] `"rare"`.
    fn common_then_rare(n_common: usize) -> Vec<String> {
        (0..n_common + N_FAR_PAST_THE_CEILING)
            .map(|i| if i < n_common { "common" } else { "rare" }.to_owned())
            .collect()
    }

    /// Over a [`common_then_rare`] table ranked by index, `WHERE title <>
    /// 'common'` finds the rare rows however many common rows sit nearer:
    /// the `k` nearest when `k` match, all of them and no more when fewer
    /// do, and an aggregate counts every one.
    fn assert_finds_the_rare_rows(st: &Supertable) {
        let q = csv_one_hot(PAST_THE_CEILING_DIM, 0);
        let query = |k: usize, select: &str| {
            st.reader()
                .expect("reader")
                .query_sql(&format!(
                    "SELECT {select} FROM vector_search('emb', '{q}', {k}) WHERE title <> 'common'"
                ))
                .expect("filtered query_sql")
        };

        let k = 3;
        let rows = query(k, "title, score");
        assert_eq!(titles_of(&rows), vec!["rare"; k], "the k nearest rare rows");
        for b in &rows {
            let s = col_f32(b, "score");
            for i in 1..s.len() {
                assert!(s.value(i - 1) <= s.value(i), "still nearest-first");
            }
        }

        let all = query(10, "title");
        assert_eq!(
            count_title(&all, "rare"),
            N_FAR_PAST_THE_CEILING,
            "fewer than k match: every one of them, no more"
        );

        let count = query(10, "COUNT(*) AS n");
        let n = count[0]
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .expect("count is int64")
            .value(0);
        assert_eq!(n, N_FAR_PAST_THE_CEILING as i64);
    }

    /// Titles across `batches`, in hit order.
    fn titles_of(batches: &[RecordBatch]) -> Vec<String> {
        batches
            .iter()
            .flat_map(|b| {
                let t = col_str(b, "title");
                (0..t.len())
                    .map(|i| t.value(i).to_owned())
                    .collect::<Vec<_>>()
            })
            .collect()
    }

    /// Runs `query` over a table whose one file has a dictionary of a few MiB, read lazily from its
    /// store on a fresh cache: with room to keep the dictionary, then with
    /// [`NO_ROOM_FOR_A_DICTIONARY`], then with no limit at all. With `term_index` off, a term is
    /// looked up in the file's dictionary rather than in the index. Returns each run's rows,
    /// sorted, and how many times it read the dictionary.
    fn dictionary_runs(
        dim: usize,
        term_index: bool,
        query: impl Fn(&SupertableReader) -> Vec<String>,
    ) -> [(Vec<String>, usize); 3] {
        let titles: Vec<String> = (0..DICT_TEST_ROWS)
            .map(|n| {
                let words: Vec<String> = (0..DICT_TEST_WORDS_PER_ROW)
                    .map(|w| format!("u{n}x{w}"))
                    .collect();
                format!(
                    "rust{} tokio{} {}",
                    n % DICT_TEST_RUST_WORDS,
                    n % DICT_TEST_TOKIO_WORDS,
                    words.join(" ")
                )
            })
            .collect();
        let dir = TempDir::new().expect("dir");
        let local: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("local"));
        let written = options_one_superfile_per_commit(dim)
            .with_term_index(term_index)
            .with_storage(Arc::clone(&local));
        drop(supertable_ranked_by_index_with(written, dim, &titles));
        // Each run's rows and the sizes of its reads from the files' full-text sections.
        let run = |budget: Arc<ConnectionMemoryBudget>| {
            let cache_dir = TempDir::new().expect("cache dir");
            let recording = RecordingStorage::over(Arc::clone(&local));
            let storage = Arc::clone(&recording) as Arc<dyn StorageProvider>;
            let cache = lazy_disk_cache_without_promotion(Arc::clone(&storage), cache_dir.path());
            let mut options = options_one_superfile_per_commit(dim).with_term_index(term_index);
            options.connection_memory_budget = budget;
            let st = Supertable::open(options.with_storage(storage).with_disk_cache(cache))
                .expect("open lazily");
            let reader = st.reader().expect("reader");
            let fts: Vec<(u64, u64)> = (reader.manifest().superfiles.iter())
                .filter_map(|e| e.subsection_offsets.as_ref().and_then(|o| o.fts))
                .collect();
            let before = recording.n_ranges();
            let mut rows = query(&reader);
            rows.sort_unstable();
            let reads: Vec<u64> = (recording.ranges_since(before).iter())
                .filter(|r| {
                    fts.iter()
                        .any(|&(at, len)| r.start >= at && r.end <= at + len)
                })
                .map(|r| r.end - r.start)
                .collect();
            (rows, reads)
        };
        let no_room = ConnectionMemoryBudget::with_limit(NO_ROOM_FOR_A_DICTIONARY);
        let limit = no_room.remaining().expect("a set limit") as u64;
        let (kept_rows, kept) = run(ConnectionMemoryBudget::with_room());
        let (plain_rows, plain) = run(no_room);
        let (unlimited_rows, unlimited) = run(ConnectionMemoryBudget::measured());
        // The dictionary is the largest full-text read; the test needs it to fit the limit but
        // not its share, so the share is what keeps it out.
        let dictionary = kept.iter().copied().max().expect("a full-text read");
        assert!(
            limit * QUERY_DICT_SHARE_PERCENT as u64 / 100 < dictionary && dictionary < limit,
            "the dictionary ({dictionary} bytes) fits the limit ({limit} bytes) but not its share"
        );
        let reads = |sizes: &[u64]| sizes.iter().filter(|&&n| n == dictionary).count();
        [
            (kept_rows, reads(&kept)),
            (plain_rows, reads(&plain)),
            (unlimited_rows, reads(&unlimited)),
        ]
    }

    /// A vector search for no rows finds none without reading anything for its `WHERE`: with every
    /// read of the term index failing, `k = 0` still answers empty, while `k = 1` reaches the
    /// failing read.
    #[test]
    fn vector_search_for_no_rows_reads_nothing_for_its_where() {
        let dim = 16;
        let titles: Vec<String> = ["rust a", "tokio b", "rust c"].map(str::to_owned).into();
        let dir = TempDir::new().expect("dir");
        let local: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("local"));
        let written = options_one_superfile_per_commit(dim)
            .with_term_index(true)
            .with_storage(Arc::clone(&local));
        drop(supertable_ranked_by_index_with(written, dim, &titles));
        let faults = FaultStorage::wrap(local);
        let storage = Arc::clone(&faults) as Arc<dyn StorageProvider>;
        let options = options_one_superfile_per_commit(dim).with_term_index(true);
        let st = Supertable::open(options.with_storage(storage)).expect("open");
        faults.fail(FaultOp::Get, TERM_INDEX_URI_FRAGMENT, usize::MAX);
        faults.fail(FaultOp::GetRange, TERM_INDEX_URI_FRAGMENT, usize::MAX);
        let reader = st.reader().expect("reader");
        let q = csv_one_hot(dim, 0);
        let sql = |k: usize| {
            format!("SELECT title FROM vector_search('emb', '{q}', {k}) WHERE title = 'rust'")
        };
        let none = reader
            .query_sql(&sql(0))
            .expect("k = 0 reads nothing, so nothing fails");
        assert_eq!(none.iter().map(RecordBatch::num_rows).sum::<usize>(), 0);
        assert_eq!(faults.fired(), 0, "k = 0 read no part of the term index");
        assert!(
            reader.query_sql(&sql(1)).is_err(),
            "premise: k = 1 reads the term index, and the read fails"
        );
        assert!(
            faults.fired() > 0,
            "premise: the failed read was the term index's"
        );
    }

    #[test]
    fn vector_search_where_two_likes_reads_the_dictionary_once_when_it_is_kept() {
        // A vector search filtered by two `LIKE`s, on a table read lazily from its store.
        //  - with room, the dictionary is read once for both expansions, the estimate and the match;
        //  - with no room or no limit, the expansions, the estimate and the match read only the
        //    blocks their terms fall in, and the dictionary is never read whole;
        //  - the rows are the same.
        // This test pins the filtered vector search reading the dictionary once.
        let dim = 16;
        let q = csv_one_hot(dim, 0);
        let sql = format!(
            "SELECT title FROM vector_search('emb', '{q}', 50) \
             WHERE title LIKE 'rust12%' AND title LIKE 'rust1%'"
        );
        let [
            (kept_rows, kept),
            (plain_rows, plain),
            (unlimited_rows, unlimited),
        ] = dictionary_runs(dim, true, |r| titles_of(&r.query_sql(&sql).expect("query")));
        assert!(!kept_rows.is_empty(), "the filter matches rows");
        assert_eq!(kept_rows, plain_rows, "the same rows either way");
        assert_eq!(kept_rows, unlimited_rows, "the same rows with no limit");
        assert_eq!(
            (kept, plain, unlimited),
            (1, 0, 0),
            "dictionary reads: kept, no room, no limit"
        );
    }

    #[test]
    fn sql_where_two_likes_reads_the_dictionary_once_when_it_is_kept() {
        // A SQL query filtered by two `LIKE`s, on a table read lazily from its store.
        //  - with room, the dictionary is read once for both expansions, the estimate and the match;
        //  - with no room or no limit, each step reads only the blocks its terms fall in, and the
        //    dictionary is never read whole;
        //  - the rows are the same.
        // This test pins a SQL `LIKE` reading the dictionary once.
        let dim = 16;
        let sql = "SELECT title FROM supertable WHERE title LIKE 'rust12%' AND title LIKE 'rust1%'";
        let [
            (kept_rows, kept),
            (plain_rows, plain),
            (unlimited_rows, unlimited),
        ] = dictionary_runs(dim, true, |r| titles_of(&r.query_sql(sql).expect("query")));
        assert!(!kept_rows.is_empty(), "the filter matches rows");
        assert_eq!(kept_rows, plain_rows, "the same rows either way");
        assert_eq!(kept_rows, unlimited_rows, "the same rows with no limit");
        assert_eq!(
            (kept, plain, unlimited),
            (1, 0, 0),
            "dictionary reads: kept, no room, no limit"
        );
    }

    #[test]
    fn text_match_terms_share_the_dictionary_before_an_ilike_on_the_same_file() {
        // A SQL query with a two-term `text_match` and an `ILIKE` on one file, on a table with no
        // term index, so each term is looked up in the file's dictionary.
        //  - with room, the two terms share one dictionary read before the `ILIKE` walk reads its
        //    own;
        //  - with no room or no limit, the terms read only the blocks they fall in, and only the
        //    `ILIKE` walk reads the dictionary whole;
        //  - the rows are the same.
        // This test pins the `text_match` columns going first, so they share the dictionary before
        // the `ILIKE` walk lets it go.
        let dim = 16;
        let sql = "SELECT title FROM supertable \
                   WHERE text_match(title, 'rust12 tokio12') AND title ILIKE '%u1%'";
        let [
            (kept_rows, kept),
            (plain_rows, plain),
            (unlimited_rows, unlimited),
        ] = dictionary_runs(dim, false, |r| titles_of(&r.query_sql(sql).expect("query")));
        assert!(!kept_rows.is_empty(), "the filter matches rows");
        assert_eq!(kept_rows, plain_rows, "the same rows either way");
        assert_eq!(kept_rows, unlimited_rows, "the same rows with no limit");
        assert_eq!(
            (kept, plain, unlimited),
            (2, 1, 1),
            "dictionary reads: kept, no room, no limit"
        );
    }

    #[test]
    fn a_match_with_a_negated_term_shares_one_dictionary_read_for_both_walks() {
        // `token_match` of a term and a negated term on one file, on a table with no term index, so
        // both walks look their terms up in the file's dictionary.
        //  - with room, the positive and the negated walk share one dictionary read;
        //  - with no room or no limit, each walk reads only the blocks its terms fall in;
        //  - the hits are the same.
        // This test pins the match kernel sharing the dictionary between its two walks.
        let dim = 16;
        let hits = |r: &SupertableReader| -> Vec<String> {
            (r.token_match("title", "rust12 -tokio12", BoolMode::And)
                .expect("match"))
            .iter()
            .map(|hit| format!("{hit:?}"))
            .collect()
        };
        let [
            (kept_hits, kept),
            (plain_hits, plain),
            (unlimited_hits, unlimited),
        ] = dictionary_runs(dim, false, hits);
        assert!(!kept_hits.is_empty(), "the match finds rows");
        assert_eq!(kept_hits, plain_hits, "the same hits either way");
        assert_eq!(kept_hits, unlimited_hits, "the same hits with no limit");
        assert_eq!(
            (kept, plain, unlimited),
            (1, 0, 0),
            "dictionary reads: kept, no room, no limit"
        );
    }

    #[test]
    fn vector_search_tvf_where_like_contains_ranks_among_matching() {
        // `%fox%` bounds no manifest summary (no bloom term, no prefix), so
        // the plan must keep every superfile and bound the rows from each
        // superfile's dictionary — the three nearest titles containing
        // `fox` come back, not zero rows and not the unfiltered top-k.
        let dim = 16;
        let k = 3;
        let titles: Vec<String> = [
            "common",
            "common",
            "common",
            "firefox browser",
            "outfoxed",
            "plain",
            "fox",
            "nothing",
        ]
        .iter()
        .map(|t| (*t).to_owned())
        .collect();
        let st = supertable_ranked_by_index(dim, &titles);
        let q = csv_one_hot(dim, 0);
        for title in ["title", "lower(title)"] {
            let filtered = st
                .reader()
                .expect("reader")
                .query_sql(&format!(
                    "SELECT title, score FROM vector_search('emb', '{q}', {k}) \
                     WHERE {title} LIKE '%fox%'"
                ))
                .expect("query_sql");
            assert_eq!(
                titles_of(&filtered),
                vec!["firefox browser", "outfoxed", "fox"],
                "the k nearest rows whose {title} contains `fox`, by distance"
            );
        }
    }

    /// Words only one row holds, per row: enough over the table that walking its dictionary
    /// costs more than reading its text.
    const OWN_WORDS: usize = 7;

    #[test]
    fn vector_search_tvf_where_like_and_score_reaches_rows_past_the_ceiling() {
        // Only the farthest rows hold "outfoxed", past the most hits a widened search asks for.
        // `score` is not stored, so the predicate cannot be checked before ranking.
        // - Every row has words of its own, so walking the dictionary costs more than the text.
        // - Without `score` the walk is skipped and the search checks its own rows instead.
        // This test pins that either way the search reaches those rows.
        let dim = 16;
        let k = 3;
        let titles: Vec<String> = (0..N_NEAR_PAST_THE_CEILING + k)
            .map(|row| {
                let own: String = (0..OWN_WORDS).map(|w| format!("w{row}x{w} ")).collect();
                match row < N_NEAR_PAST_THE_CEILING {
                    true => own,
                    false => own + "outfoxed",
                }
            })
            .collect();
        let st = supertable_ranked_by_index(dim, &titles);
        let reader = st.reader().expect("reader");
        assert!(!dictionary_walk_pays(reader.manifest(), "title", None));
        let q = csv_one_hot(dim, 0);
        for (title, rest) in [
            ("title", " AND score >= 0"),
            ("lower(title)", " AND score >= 0"),
            ("title", ""),
            ("lower(title)", ""),
        ] {
            let rows = reader
                .query_sql(&format!(
                    "SELECT title, score FROM vector_search('emb', '{q}', {k}) \
                     WHERE {title} LIKE '%fox%'{rest}"
                ))
                .expect("query_sql");
            assert_eq!(
                titles_of(&rows),
                titles[N_NEAR_PAST_THE_CEILING..],
                "{title}{rest}"
            );
        }
    }

    #[test]
    fn vector_search_tvf_where_like_token_over_the_cap_keeps_every_row() {
        // Every title is a distinct term containing `zz`, more of them than
        // a LIKE token may widen to, so the index bounds nothing in this
        // superfile. That must fall back to ranking every row (the
        // FilterExec re-checks the pattern), never to an error or to an
        // empty candidate set.
        let dim = 16;
        let k = 3;
        let titles: Vec<String> = (0..LIKE_MAX_TERMS + 8).map(|i| format!("w{i}zz")).collect();
        let st = supertable_ranked_by_index(dim, &titles);
        let q = csv_one_hot(dim, 0);
        // Contains: no manifest gate at all.
        let contains = st
            .reader()
            .expect("reader")
            .query_sql(&format!(
                "SELECT title, score FROM vector_search('emb', '{q}', {k}) WHERE title LIKE '%zz%'"
            ))
            .expect("query_sql");
        assert_eq!(titles_of(&contains), vec!["w0zz", "w1zz", "w2zz"]);
        // Prefix: the term-range gate keeps the superfile, then the same
        // over-cap fallback applies.
        let prefix = st
            .reader()
            .expect("reader")
            .query_sql(&format!(
                "SELECT title, score FROM vector_search('emb', '{q}', {k}) WHERE title LIKE 'w%'"
            ))
            .expect("query_sql");
        assert_eq!(titles_of(&prefix), vec!["w0zz", "w1zz", "w2zz"]);
    }

    #[test]
    fn vector_search_tvf_star_projection_appends_score_column() {
        let dim = 16;
        let st = supertable_one_superfile(dim, 8);
        let sql = format!(
            "SELECT * FROM vector_search('emb', '{}', 3)",
            csv_one_hot(dim, 0)
        );
        let batches = st
            .reader()
            .expect("reader")
            .query_sql(&sql)
            .expect("query_sql");
        let b = &batches[0];
        // Scalar schema (_id, title) + score.
        assert_eq!(b.num_columns(), 3);
        assert_eq!(b.schema().field(0).name(), "_id");
        assert_eq!(b.schema().field(1).name(), "title");
        assert_eq!(b.schema().field(2).name(), "score");
        assert_eq!(b.num_rows(), 3);
    }

    #[test]
    fn vector_search_tvf_score_only_projection() {
        let dim = 16;
        let st = supertable_one_superfile(dim, 8);
        let sql = format!(
            "SELECT score FROM vector_search('emb', '{}', 2)",
            csv_one_hot(dim, 0)
        );
        let batches = st
            .reader()
            .expect("reader")
            .query_sql(&sql)
            .expect("query_sql");
        let b = &batches[0];
        assert_eq!(b.num_columns(), 1);
        assert_eq!(b.schema().field(0).name(), "score");
        assert_eq!(b.num_rows(), 2);
    }

    #[test]
    fn vector_search_tvf_score_only_matches_full_projection_scores() {
        // The `score`-only projection decodes no scalar columns (opens
        // no superfile readers); it must still produce the exact scores
        // and row count of the fully-resolved projection.
        let dim = 16;
        let st = supertable_one_superfile(dim, 8);
        let q = csv_one_hot(dim, 0);
        let full = st
            .reader()
            .expect("reader")
            .query_sql(&format!(
                "SELECT _id, title, score FROM vector_search('emb', '{q}', 5)"
            ))
            .expect("query_sql");
        let only = st
            .reader()
            .expect("reader")
            .query_sql(&format!("SELECT score FROM vector_search('emb', '{q}', 5)"))
            .expect("query_sql");

        let collect_scores = |batches: &[RecordBatch]| -> Vec<f32> {
            let mut out = Vec::new();
            for b in batches {
                let c = col_f32(b, "score");
                out.extend((0..c.len()).map(|i| c.value(i)));
            }
            out
        };
        let full_scores = collect_scores(&full);
        let only_scores = collect_scores(&only);
        assert_eq!(only_scores.len(), 5);
        assert_eq!(
            full_scores, only_scores,
            "score-only projection must not change scores or order"
        );
    }

    #[test]
    fn vector_search_tvf_accepts_sql_array_literal() {
        let dim = 16;
        let st = supertable_one_superfile(dim, 8);
        let arr = (0..dim)
            .map(|d| if d == 0 { "1.0" } else { "0.0" })
            .collect::<Vec<_>>()
            .join(",");
        let sql = format!("SELECT title FROM vector_search('emb', [{arr}], 1)");
        let batches = st
            .reader()
            .expect("reader")
            .query_sql(&sql)
            .expect("query_sql");
        let total: usize = batches.iter().map(|b| b.num_rows()).sum();
        assert_eq!(total, 1);
        assert_eq!(col_str(&batches[0], "title").value(0), "doc 0");
    }

    #[test]
    fn vector_search_tvf_empty_supertable_returns_no_rows() {
        let dim = 16;
        let st = Supertable::create(options_one_superfile_per_commit(dim)).expect("create");
        let sql = format!(
            "SELECT _id, score FROM vector_search('emb', '{}', 5)",
            csv_one_hot(dim, 0)
        );
        let batches = st
            .reader()
            .expect("reader")
            .query_sql(&sql)
            .expect("query_sql");
        let total: usize = batches.iter().map(|b| b.num_rows()).sum();
        assert_eq!(total, 0);
    }

    // ---- arg-parsing helper unit coverage ----

    #[test]
    fn scalar_to_f32_accepts_every_numeric_variant_rejects_other() {
        assert_eq!(
            scalar_to_f32(&ScalarValue::Float32(Some(1.5))).expect("test"),
            1.5
        );
        assert_eq!(
            scalar_to_f32(&ScalarValue::Float64(Some(2.5))).expect("test"),
            2.5
        );
        assert_eq!(
            scalar_to_f32(&ScalarValue::Int64(Some(3))).expect("test"),
            3.0
        );
        assert_eq!(
            scalar_to_f32(&ScalarValue::Int32(Some(4))).expect("test"),
            4.0
        );
        assert_eq!(
            scalar_to_f32(&ScalarValue::UInt64(Some(5))).expect("test"),
            5.0
        );
        assert_eq!(
            scalar_to_f32(&ScalarValue::UInt32(Some(6))).expect("test"),
            6.0
        );
        assert!(scalar_to_f32(&ScalarValue::Utf8(Some("x".into()))).is_err());
    }

    #[test]
    fn scalar_expr_to_f32_rejects_non_literal() {
        // A literal flows through to scalar_to_f32.
        assert_eq!(scalar_expr_to_f32(&lit(2.0_f32)).expect("test"), 2.0);
        // A column reference is not a literal → error.
        let col = col("x");
        assert!(scalar_expr_to_f32(&col).is_err());
    }

    #[test]
    fn array_to_f32_casts_and_rejects_nulls() {
        let ok: ArrayRef = Arc::new(Int32Array::from(vec![1, 2, 3]));
        assert_eq!(array_to_f32(&ok).expect("test"), vec![1.0, 2.0, 3.0]);
        let with_null: ArrayRef = Arc::new(Float32Array::from(vec![Some(1.0), None]));
        assert!(
            array_to_f32(&with_null).is_err(),
            "null query-vector element must error"
        );
    }

    #[test]
    fn list_literal_to_f32_requires_single_row() {
        // Single-row list `[1, 2]` → ok.
        let single =
            ListArray::from_iter_primitive::<Int32Type, _, _>(vec![Some(vec![Some(1), Some(2)])]);
        assert_eq!(list_literal_to_f32(&single).expect("test"), vec![1.0, 2.0]);
        // Two-row list → error.
        let two = ListArray::from_iter_primitive::<Int32Type, _, _>(vec![
            Some(vec![Some(1)]),
            Some(vec![Some(2)]),
        ]);
        assert!(
            list_literal_to_f32(&two).is_err(),
            "multi-row list must error"
        );
    }

    #[test]
    fn arg_to_query_vector_parses_list_scalar_literal() {
        // `ScalarValue::List` branch (a const-folded SQL array literal).
        let list = ListArray::from_iter_primitive::<Float32Type, _, _>(vec![Some(vec![
            Some(0.1_f32),
            Some(0.2),
            Some(0.3),
        ])]);
        let expr = Expr::Literal(ScalarValue::List(Arc::new(list)), None);
        assert_eq!(
            arg_to_query_vector(&expr).expect("test"),
            vec![0.1_f32, 0.2, 0.3]
        );
    }

    #[test]
    fn arg_to_query_vector_rejects_unsupported_expr() {
        // A bare column reference is neither string, list, nor make_array.
        let col = col("x");
        assert!(arg_to_query_vector(&col).is_err());
    }

    #[test]
    fn vector_search_tvf_arity_error() {
        let dim = 16;
        let st = supertable_one_superfile(dim, 8);
        // 2 args (missing k) → planning error.
        assert!(
            st.reader()
                .expect("reader")
                .query_sql(&format!(
                    "SELECT _id FROM vector_search('emb', '{}')",
                    csv_one_hot(dim, 0)
                ))
                .is_err()
        );
    }

    /// Construct `VectorSearchTable` directly through the TVF `call`
    /// path and exercise its `TableProvider` metadata methods (`Debug`,
    /// `as_any`, `table_type`) plus the lowered `VectorSearchExec`'s
    /// `name` / `Debug` — none of which normal query execution touches.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn vector_table_and_exec_trait_methods() {
        let dim = 16;
        let st = supertable_one_superfile(dim, 8);
        let reader = Arc::new(st.reader().expect("reader"));
        let scalar_schema = reader.manifest().scalar_schema();
        use crate::supertable::query::exec::common::test_support::{call_tvf, scoped_inner};
        let func = VectorSearchFunc::new(reader, scalar_schema);
        let table = call_tvf(&func, &[lit("emb"), lit(csv_one_hot(dim, 0)), lit(5_i64)])
            .expect("vector table");

        let dbg = format!("{table:?}");
        assert!(dbg.contains("VectorSearchTable"), "Debug missing: {dbg}");
        assert!(
            scoped_inner(&table)
                .downcast_ref::<VectorSearchTable>()
                .is_some(),
            "as_any downcasts to VectorSearchTable"
        );
        assert_eq!(table.table_type(), TableType::Base);

        let ctx = SessionContext::new();
        let plan = table
            .scan(&ctx.state(), None, &[], None)
            .await
            .expect("scan");
        assert_eq!(plan.name(), "VectorSearchExec");
        assert!(
            format!("{plan:?}").contains("VectorSearchExec"),
            "Exec Debug missing"
        );
    }

    #[test]
    fn vector_search_exec_display_describes_invocation() {
        let dim = 16;
        let st = supertable_one_superfile(dim, 8);
        let batches = st
            .reader()
            .expect("reader")
            .query_sql(&format!(
                "EXPLAIN SELECT _id FROM vector_search('emb', '{}', 5)",
                csv_one_hot(dim, 0)
            ))
            .expect("explain");
        let mut text = String::new();
        for b in &batches {
            for c in b.columns() {
                if let Some(s) = c.as_any().downcast_ref::<StringArray>() {
                    for i in 0..s.len() {
                        if !s.is_null(i) {
                            text.push_str(s.value(i));
                            text.push('\n');
                        }
                    }
                }
            }
        }
        assert!(
            text.contains("VectorSearchExec")
                && text.contains("column=emb")
                && text.contains("k=5")
                && text.contains(&format!("dim={dim}")),
            "vector describe missing: {text}"
        );
    }
}
