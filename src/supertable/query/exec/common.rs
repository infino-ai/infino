// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! Shared machinery for the search TVFs' custom `ExecutionPlan`s.
//!
//! All search TVFs (`vector_search`, `bm25_search`,
//! `bm25_search_prefix`, ...) produce a `Vec<SuperfileHit>` from a
//! kernel and then face the same two jobs:
//!
//!   1. **Resolve** each `(superfile, local_doc_id)` hit to the
//!      supertable's `_id` + projected scalar columns via
//!      [`SuperfileReader::take_by_local_doc_ids`], preserving the
//!      kernel's rank order, and append a `score` column.
//!   2. **Parse** the literal SQL arguments (`column`, `k`, ...).
//!
//! [`SuperfileReader::take_by_local_doc_ids`]: crate::superfile::SuperfileReader::take_by_local_doc_ids

use std::{
    borrow::Cow,
    collections::{HashMap, HashSet},
    fmt,
    future::{Future, pending},
    mem,
    ops::Range,
    sync::{
        Arc, OnceLock,
        atomic::{AtomicU64, Ordering},
    },
    time::{Duration, Instant},
};

use arrow::compute::{
    concat_batches, filter_record_batch, interleave, interleave_record_batch, take,
};
use arrow_array::{
    Array, ArrayRef, BooleanArray, Decimal128Array, Float32Array, RecordBatch, RecordBatchOptions,
};
use arrow_schema::{DataType, Field, Schema, SchemaRef};
use async_trait::async_trait;
use bytes::{Buf, Bytes, buf::Reader};
use datafusion::{
    catalog::{Session, TableProvider},
    common::{
        Column, DFSchema, Statistics, TableReference,
        runtime::SpawnedTask,
        stats::Precision,
        tree_node::{Transformed, TreeNode},
    },
    datasource::provider_as_source,
    error::{DataFusionError, Result as DfResult},
    execution::{TaskContext, context::ExecutionProps},
    logical_expr::{
        Expr, LogicalPlan, LogicalPlanBuilder, TableProviderFilterPushDown, TableType,
        physical_planning_context::PhysicalPlanningContext,
    },
    physical_expr::{PhysicalExpr, create_physical_expr},
    physical_plan::{ExecutionPlan, execute_stream},
    scalar::ScalarValue,
};
use futures::{
    FutureExt, StreamExt, TryStreamExt,
    future::{BoxFuture, try_join},
    stream,
};
use object_store::{ObjectStore, path::Path as ObjPath};
use parquet::{
    arrow::{
        ProjectionMask,
        arrow_reader::{
            ArrowReaderMetadata, ArrowReaderOptions, ParquetRecordBatchReaderBuilder,
            RowSelectionPolicy, statistics::StatisticsConverter,
        },
        async_reader::{AsyncFileReader, ParquetRecordBatchStreamBuilder},
    },
    errors::{ParquetError, Result as ParquetResult},
    file::{
        metadata::{ParquetMetaData, RowGroupMetaData},
        reader::{ChunkReader, Length},
        statistics::Statistics as ParquetStatistics,
    },
};
use rayon::{ThreadPool, prelude::*};
use roaring::RoaringBitmap;
use tokio::{
    sync::Semaphore,
    task::JoinError,
    time::{self, sleep},
};
use tracing::{Instrument, Span, warn};

use crate::{
    error::{capped_column_list, closest_name},
    memory::{
        ConnectionMemoryBudget, LONGEST_REST, ROOM_WAIT, StatementMemory,
        a_running_statement_accounts_for, collect_unless_stopped, hand_back_freed,
        hand_back_freed_everywhere, handed_back_since, kept_covers, metered, over_process_limit,
        over_process_limit_while_draining, process_limit, process_limit_exceeded,
        process_over_limit, process_over_limit_after_hand_back, release_could_cover, release_kept,
        stop::{current as current_stop, stopping},
        stopped_lately, stopped_statements_hold, tolerance,
    },
    runtime_bridge::{run_on_pool, run_on_pool_unless_blocking},
    runtime_metrics::{
        op_stats::{self, OpStatsCollector, attached_to_future, timed_future, timed_section},
        rss::{status_anon_rss_bytes, total_memory_bytes},
    },
    superfile::{
        ReadError, SuperfileReader,
        lazy_source::Source,
        reader::{
            WHOLE_COLUMN_TAKE_DIVISOR, in_projection_order, rank_back_indices,
            row_selection_for_ids, view_read_options, whole_row_group,
        },
    },
    supertable::{
        error::QueryError,
        handle::{SupertableReader, WeakReader},
        manifest::{ManifestSnapshot, SuperfileEntry, SuperfileUri},
        query::{
            SuperfileHit,
            candidate::{CandidatePlan, CandidateScope},
            df_object_store::{EXACT_MERGE_GAP_BYTES, merged_within},
            dispatch::{ReplanFuture, fanout_with_ordered, tombstone_deny_set},
            exec::{
                fields_exec::Bm25FieldsTable, fts_exec::Bm25Table, hybrid_exec::HybridSearchTable,
                match_exec::MatchTable, metered_exec::MeteredExec, vector_exec::VectorSearchTable,
            },
            json_field::JsonField,
            json_functions::field_texts_of,
            provider::dictionary_walk_pays,
            read_ahead::BUDGET_SHARE_PERCENT,
            sql::SqlSchemas,
            store_reader::StoreReader,
            superfile_reader::superfile_rows_tiered,
            vector::row_id_from_manifest_entry,
            widening::{OVER_FETCH_GROWTH_NONE_PASSED, next_want},
        },
        schema::{DECIMAL128_PRECISION, DECIMAL128_SCALE, PhysicalSchema, map::FileSchemaMap},
        tombstones::SidecarCache,
    },
    utils::{join::try_join_bounded, trace::record},
};

/// A table function's search, run under `span` with the batch's row count
/// recorded as its `rows_out`. `execute` makes the span under `sql.execute`,
/// so the search kernel's phase spans nest beneath it.
pub(crate) fn traced_tvf<F>(span: Span, search: F) -> impl Future<Output = F::Output>
where
    F: Future<Output = DfResult<RecordBatch>>,
{
    traced_tvf_rows(span, search, RecordBatch::num_rows)
}

/// [`traced_tvf`] for a search that reports its row count through `rows`,
/// such as a streamed match that returns the rows it sent.
pub(crate) fn traced_tvf_rows<T, F>(
    span: Span,
    search: F,
    rows: fn(&T) -> usize,
) -> impl Future<Output = F::Output>
where
    F: Future<Output = DfResult<T>>,
{
    async move {
        let out = search.await;
        if let Ok(output) = &out {
            record("rows_out", rows(output));
        }
        out
    }
    .instrument(span)
}

/// Catalog the per-call scans of [`scope_to_call`] are named under. No
/// user table lives in it, so a call's scan can never share a name — and
/// with it plan equality — with a scan of a real table.
const CALL_SCOPE_CATALOG: &str = "__infino_internal";

/// Schema, inside [`CALL_SCOPE_CATALOG`], of the per-call scans.
const CALL_SCOPE_SCHEMA: &str = "search_tvf_call";

/// Numbers the search table-function calls, so each call's scan gets a
/// name no other call shares (see [`scope_to_call`]).
static SEARCH_CALL_SEQ: AtomicU64 = AtomicU64::new(0);

/// How many times `k` a fill may grow to before it gives up and returns
/// what it has (see [`over_fetch_ceiling`]). Without a ceiling the growth
/// runs to the table's row count, so a predicate the index cannot bound
/// and that almost nothing satisfies ends by asking the kernel for a heap
/// the size of the table and resolving every match into one batch — an
/// out-of-memory risk on a query that is cheap to state.
const OVER_FETCH_MAX_K_MULTIPLE: usize = 64;

/// The smallest ceiling a fill will use, whatever `k` is. A multiple
/// alone would give a small `k` a tiny budget — 64 hits at `k = 1` — and
/// a selective predicate needs to look past that before concluding its
/// rows are not there.
pub(crate) const OVER_FETCH_MIN_CEILING: usize = 10_000;

/// The absolute ceiling on one fill's hit count, bounding the rows any
/// single round resolves into memory. A caller asking for more than this
/// still gets its `k`: [`over_fetch_ceiling`] never returns less.
const OVER_FETCH_MAX_HITS: usize = 100_000;

/// Rows of one superfile [`exact_scope`] decodes and checks at a time, when
/// the superfile is too large to take its rows in one read: past
/// `EXACT_SCOPE_TAKE_ROWS` × [`WHOLE_COLUMN_TAKE_DIVISOR`] rows a chunk this
/// size is a sparse take, which decodes only the pages its rows land on, so
/// the predicate's columns over a large superfile never sit in memory whole.
pub(crate) const EXACT_SCOPE_TAKE_ROWS: usize = 1 << 20;

/// Rows of the first chunk [`exact_scope`] reads of a variable-width column,
/// before it knows how many bytes a row decodes to.
const EXACT_SCOPE_FIRST_TAKE_ROWS: usize = 1 << 16;

/// Decoded bytes a chunk of a variable-width column is sized to, from the
/// bytes per row of the chunk before: a string column's chunk holds about
/// this much, however long its values run, where a fixed count of rows of
/// long text could hold gigabytes.
const EXACT_SCOPE_TAKE_BYTES: usize = 32 << 20;

/// The most rows a search tells the planner it returns (see
/// [`top_k_statistics`]), whatever its `k`. DataFusion sizes a join by
/// multiplying its two sides' row counts unchecked: an overflow is a panic
/// in a debug build, a garbage estimate in release. The table's row count
/// already bounds a huge `k`, but a search joined back to a table past 2^32
/// rows (about 4.3 billion) still overflows the product at that bound.
/// 2^20 keeps the product inside `usize` for tables up to 2^44 rows (17
/// trillion), and sits above the 128K rows under which DataFusion's default
/// collects a join's build side into one hash table, so a search this large
/// still builds partitioned.
const MAX_REPORTED_HITS: usize = 1 << 20;

/// The most hits one fill will ask a kernel for: [`OVER_FETCH_MAX_K_MULTIPLE`]
/// times `k`, floored at [`OVER_FETCH_MIN_CEILING`], capped at
/// [`OVER_FETCH_MAX_HITS`], never below the `k` actually asked for, and
/// never above the table's row count.
pub(crate) fn over_fetch_ceiling(k: usize, total: usize) -> usize {
    k.saturating_mul(OVER_FETCH_MAX_K_MULTIPLE)
        .clamp(OVER_FETCH_MIN_CEILING, OVER_FETCH_MAX_HITS)
        .max(k)
        .min(total)
}

/// Rows in `reader`'s table, the `total` every fill ceiling is capped at.
fn table_rows(reader: &SupertableReader) -> usize {
    usize::try_from(reader.manifest().n_docs_total()).unwrap_or(usize::MAX)
}

/// The fill's own ceiling for `k` on `reader`'s table:
/// [`over_fetch_ceiling`] against the table's row count.
pub(crate) fn fill_ceiling(reader: &SupertableReader, k: usize) -> usize {
    over_fetch_ceiling(k, table_rows(reader))
}

/// Whether a widening that kept `kept` rows ended short at its ceiling: fewer
/// than `k` passed, and the ceiling stopped the rounds below the table's
/// size, so rows the predicate keeps may rank below every hit the rounds
/// looked at. A ceiling at the table's size is not short: the last round
/// asked for every row, and the kernels return every row they are asked for
/// (BM25 every match, the vector search widening its probes until they hold
/// the hits asked for), so the rows kept are all there are.
pub(crate) fn widening_ended_short(reader: &SupertableReader, k: usize, kept: usize) -> bool {
    let total = table_rows(reader);
    kept < k && over_fetch_ceiling(k, total) < total
}

/// The reader a search table function captured, still alive when the query
/// runs. The function holds it weakly; finding it gone means the table handle
/// was dropped under a running plan, which is ours, not the query's.
pub(crate) fn live_reader(reader: &WeakReader, function: &str) -> DfResult<Arc<SupertableReader>> {
    reader.upgrade().ok_or_else(|| {
        QueryError::Internal(format!(
            "{function}: supertable consumer dropped before execution"
        ))
        .into()
    })
}

/// Give one search table-function call a scan name of its own, so
/// DataFusion never merges two calls.
///
/// - DataFusion names every table-function scan after the function alone
///   (`token_match()`) and compares scans without their arguments, so two
///   calls with different arguments looked equal and both returned the
///   first call's rows.
/// - The returned provider swaps in a scan of `provider` named
///   `__infino_internal.search_tvf_call.token_match#7`, unique per call,
///   under the function's own alias, so column names don't change.
/// - Identical calls are not merged either; they now run twice.
pub(crate) fn scope_to_call(
    function: &str,
    provider: Arc<dyn TableProvider>,
) -> DfResult<Arc<dyn TableProvider>> {
    let seq = SEARCH_CALL_SEQ.fetch_add(1, Ordering::Relaxed);
    let plan = LogicalPlanBuilder::scan(
        TableReference::full(
            CALL_SCOPE_CATALOG,
            CALL_SCOPE_SCHEMA,
            format!("{function}#{seq}"),
        ),
        provider_as_source(Arc::clone(&provider)),
        None,
    )?
    .build()?;
    Ok(Arc::new(CallScopedTable {
        inner: provider,
        plan,
    }))
}

/// The table a search table function's scan reads, when `provider` is one
/// of the search functions' providers (the scan [`scope_to_call`] plans).
pub(crate) fn searched_reader(provider: &dyn TableProvider) -> Option<&SupertableReader> {
    let reader = if let Some(table) = provider.downcast_ref::<Bm25Table>() {
        &table.reader
    } else if let Some(table) = provider.downcast_ref::<MatchTable>() {
        &table.reader
    } else if let Some(table) = provider.downcast_ref::<Bm25FieldsTable>() {
        &table.reader
    } else if let Some(table) = provider.downcast_ref::<VectorSearchTable>() {
        &table.reader
    } else {
        &provider.downcast_ref::<HybridSearchTable>()?.reader
    };
    Some(reader)
}

/// One search table-function call with a scan of its own; built by
/// [`scope_to_call`]. Everything but the logical plan is the wrapped
/// call's, so a planner that scans this provider directly instead of
/// inlining its plan still runs the same search.
struct CallScopedTable {
    inner: Arc<dyn TableProvider>,
    plan: LogicalPlan,
}

impl fmt::Debug for CallScopedTable {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(&self.inner, f)
    }
}

#[async_trait]
impl TableProvider for CallScopedTable {
    fn schema(&self) -> SchemaRef {
        self.inner.schema()
    }

    fn table_type(&self) -> TableType {
        self.inner.table_type()
    }

    fn get_logical_plan(&self) -> Option<Cow<'_, LogicalPlan>> {
        Some(Cow::Borrowed(&self.plan))
    }

    async fn scan(
        &self,
        state: &dyn Session,
        projection: Option<&[usize]>,
        filters: &[Expr],
        limit: Option<usize>,
    ) -> DfResult<Arc<dyn ExecutionPlan>> {
        self.inner.scan(state, projection, filters, limit).await
    }

    fn supports_filters_pushdown(
        &self,
        filters: &[&Expr],
    ) -> DfResult<Vec<TableProviderFilterPushDown>> {
        self.inner.supports_filters_pushdown(filters)
    }
}

/// Meter, execute and account for one physical plan: wrap the root in
/// [`MeteredExec`], collect, then harvest the executed plan's own
/// metrics. The three steps belong together — a site that collects
/// without harvesting reports CPU, page bytes and ranges with no row
/// count beside them, which is how the mutation predicate resolve once
/// reported zero decoded rows for a scan it genuinely paid for. Every
/// SQL execution site (catalog, reader-level, predicate resolve) goes
/// through here; error mapping stays with the caller, whose surface it
/// belongs to.
///
/// The process memory limit is watched around the whole statement (see
/// [`run_within_process_limit`]).
pub(crate) async fn collect_plan_metered(
    plan: &Arc<dyn ExecutionPlan>,
    task_ctx: Arc<TaskContext>,
    op_stats: &Option<Arc<OpStatsCollector>>,
) -> DfResult<Vec<RecordBatch>> {
    let metered_plan: Arc<dyn ExecutionPlan> =
        Arc::new(MeteredExec::new(Arc::clone(plan), op_stats.clone()));
    let stream = execute_stream(metered_plan, metered(task_ctx))?;
    let batches = collect_unless_stopped(stream).await?;
    // Harvesting the unwrapped plan and the wrapped one reach the same
    // leaves — the walk dedupes by node identity and sums childless nodes
    // only, and the meter delegates `execute` to this same tree.
    harvest_datafusion_metrics(plan, op_stats);
    Ok(batches)
}

/// When [`make_room`] lets what is kept go, it goes on until the process is this fraction of its
/// limit below it, so the statement has memory to run in.
const ROOM_DIVISOR: u64 = 10;

/// How long a statement waiting for room ([`ROOM_WAIT`]) waits between tries. The hand-back skips
/// a try too soon after one that left the process over, unless a stopped statement let memory go
/// since.
const FUTILE_ROOM_BACKOFF: Duration = Duration::from_millis(100);

/// How long it waits at most while statements stopped earlier still hold more than the process is
/// over by. Their work ends only where each task next waits, so the more partitions and the busier
/// the runtime, the longer that takes: a union of 50 aggregates on 16 cores takes most of a second.
const DRAIN_WAIT: Duration = Duration::from_secs(10);

/// How long that wait goes on without what the stopped statements hold falling: their work ends
/// task by task, so a drain that stops falling has a task stuck in a long poll, and a statement
/// waiting longer would only hold what it holds (an update or delete holds its table's writer).
const DRAIN_STALL: Duration = ROOM_WAIT;

/// While memory is given back for a running statement, the process may grow by [`tolerance`] over
/// this before the statement is refused. Counted from where the process is, not from the limit: a
/// statement just stopped can leave it well past the limit without anything growing.
const GROWTH_DIVISOR: u64 = 4;

/// Run one SQL statement, planning through its last batch, raced against the process memory limit
/// (see `memory::resident`). Planning holds the metadata of every file a scan keeps, which on a
/// table of tens of thousands of files passes the limit before execution starts; execution streams
/// batches the connection budget never sees. A refusal is `ResourcesExhausted`, a panic comes back
/// as `ExecutionJoin`.
///  - over the limit before it starts: memory nothing uses is given back ([`make_room`]), and the
///    statement waits a moment for more ([`ROOM_WAIT`]). Refused, and never run, if the process is
///    still over.
///  - over the limit while it runs: refused, unless giving back what a statement stopped lately
///    freed, or what is kept between queries, brings the process back under. Left running while a
///    larger statement accounts for the excess ([`StatementMemory::is_outweighed`]), as that one
///    is being stopped, until the process is past the limit by [`tolerance`]. Refused as well if
///    the process grows on while memory is given back ([`GROWTH_DIVISOR`]).
///  - it runs on a task of its own, limit or not, as work over cached data can finish in one poll:
///    a check in the same task would only run after it, and so would the caller's cancel. The task
///    keeps this call's span and `collector`.
///  - limit wins: the task is dropped, which aborts it (file opens while planning, DataFusion's
///    partition tasks and the search fan-out while executing). Work already inside a poll finishes
///    that poll first.
///  - `biased`: a reading over the limit wins even if the result lands in the same wakeup.
///
/// The statement runs with a stop of its own (see `memory::stop`), cancelled unless it succeeds:
/// when it is refused, fails, panics or is dropped before it finishes, with a limit or without.
/// The statistics work it started inside a poll then ends at its next group instead of running on
/// for a result no one reads.
pub(crate) fn run_within_process_limit<T: Send + 'static, E: Send + 'static>(
    collector: Option<Arc<OpStatsCollector>>,
    statement: impl Future<Output = Result<T, E>> + Send + 'static,
) -> impl Future<Output = DfResult<Result<T, E>>> {
    // Every layer below moves the statement, whose future can be tens of kilobytes.
    let statement = Box::pin(statement);
    async move {
        let limit = process_limit();
        if let Some(limit) = limit
            && process_over_limit(limit).is_some()
            && let Some(anon) = still_over_after_waiting(
                limit,
                stopped_statements_hold,
                handed_back_since,
                |kept, longest_rest| still_over_after_making_room(limit, kept, longest_rest),
            )
            .await
        {
            return Err(over_process_limit_while_draining(
                anon,
                limit,
                stopped_statements_hold(),
            ));
        }
        let running = NoteIfStopped(StatementMemory::start());
        let unfinished = running.0.stop().clone().drop_guard();
        let statement = stopping(Some(running.0.stop().clone()), statement);
        let statement = attached_to_future(collector, statement.in_current_span());
        let mut task = SpawnedTask::spawn(Arc::clone(&running.0).scope(statement));
        let finished = async {
            loop {
                tokio::select! {
                    biased;
                    (anon, limit) = passing(limit) => {
                        let excess = anon - limit;
                        let tolerance = tolerance(limit);
                        if running.0.is_outweighed(excess, tolerance) {
                            if excess < tolerance {
                                continue;
                            }
                            return Err(over_process_limit(anon, limit));
                        }
                        // It may be what is growing, so it is stopped at once unless there is likely
                        // memory to give back: a stopped statement's, or kept memory that covers the
                        // excess. It grows on while that is given back, so it is still watched.
                        if !stopped_lately() && !kept_covers(excess) {
                            return Err(over_process_limit(anon, limit));
                        }
                        let over = tokio::select! {
                            biased;
                            anon = process_limit_exceeded(anon + tolerance / GROWTH_DIVISOR) => Some(anon),
                            over = still_over_after_making_room(limit, Kept::MayGo, LONGEST_REST) => over,
                            joined = &mut task => return finished(&running.0, joined),
                        };
                        // A larger statement may have grown meanwhile, and be the one to stop.
                        if let Some(anon) = over
                            && !(anon - limit < tolerance && running.0.is_outweighed(anon - limit, tolerance))
                        {
                            return Err(over_process_limit(anon, limit));
                        }
                    }
                    joined = &mut task => return finished(&running.0, joined),
                }
            }
        }
        .await;
        // A failure or a panic leaves the stop cancelled: what the statement started has no one left
        // to answer.
        if matches!(finished, Ok(Ok(_))) {
            unfinished.disarm();
        }
        finished
    }
}

/// Run part of a statement (its planning, or a mutation's predicate resolve) on a task of its own.
/// A `SpawnedTask` aborts the task when dropped, so a refusal or a cancel stops the file opens it
/// is making instead of leaving them to run on, detached. The task carries the query's collector,
/// as the prune counts the superfiles it weighed into it, and the statement's stop, which the scan
/// opens it starts take with them.
pub(crate) fn spawn_for_statement<T: Send + 'static>(
    op_stats: Option<Arc<OpStatsCollector>>,
    work: impl Future<Output = T> + Send + 'static,
) -> SpawnedTask<T> {
    SpawnedTask::spawn(stopping(current_stop(), attached_to_future(op_stats, work)))
}

/// Run `futures` each on a task of its own, at most `limit` at a time, and return their outputs
/// in input order (see [`try_join_bounded`]).
///
/// Joined in one task, the futures share its thread: whatever each decodes once its reads are in
/// runs one after another on a single core, however many files are read at once. On tasks of their
/// own, the runtime's threads decode them side by side. Each task carries the statement's stop, its
/// collector, whose CPU it bills (the task runs outside the polls that bill a statement), and the
/// current span; a task dropped unfinished, on the first error or a cancel, is aborted.
pub(crate) async fn try_join_tasks<I, F, T>(futures: I, limit: usize) -> DfResult<Vec<T>>
where
    I: IntoIterator<Item = F>,
    F: Future<Output = DfResult<T>> + Send + 'static,
    T: Send + 'static,
{
    let (stop, collector) = (current_stop(), op_stats::current());
    try_join_bounded(
        futures.into_iter().map(|work| {
            let work = timed_future(collector.clone(), work.in_current_span());
            let task = SpawnedTask::spawn(stopping(
                stop.clone(),
                attached_to_future(collector.clone(), work),
            ));
            async move {
                task.await
                    .map_err(|join| DataFusionError::ExecutionJoin(Box::new(join)))?
            }
        }),
        limit,
    )
    .await
}

/// The result of a statement whose task ended.
fn finished<T>(statement: &StatementMemory, joined: Result<T, JoinError>) -> DfResult<T> {
    statement.finish();
    joined.map_err(|join| DataFusionError::ExecutionJoin(Box::new(join)))
}

/// Resolves with the process's memory and `limit` once it is over it; never without a limit.
async fn passing(limit: Option<u64>) -> (u64, u64) {
    match limit {
        Some(limit) => (process_limit_exceeded(limit).await, limit),
        None => pending().await,
    }
}

/// Notes the statement as stopped if it drops before the statement finished: refused, or cancelled
/// by its caller.
struct NoteIfStopped(Arc<StatementMemory>);

impl Drop for NoteIfStopped {
    fn drop(&mut self) {
        self.0.stop_unless_finished();
    }
}

/// `make_room`'s reading of the process, tried again for up to [`ROOM_WAIT`], or for up to
/// [`DRAIN_WAIT`] while what stopped statements still hold (`draining`) covers how far the process
/// is over `limit` and has fallen in the last [`DRAIN_STALL`]. Only for a statement not yet
/// started, which holds no memory while it waits, so it never waits on itself. Only the first try
/// may let go of what is kept: the later ones wait for stopped statements to let theirs go.
///
/// Whether a try is the last is known before it runs, from the reading before it. The last takes
/// no more rest after a slow hand-back, so the statement is not refused for memory freed since
/// that one, unless a hand-back started (`handed_back_since`) after this statement's first try
/// ended: that one, its own or another statement's, gave back what was freed while it waited.
/// Statements waiting together so share one more hand-back, not one each. The tries before it
/// rest, however long the drain lasts.
async fn still_over_after_waiting<F: Future<Output = Option<u64>>>(
    limit: u64,
    draining: impl Fn() -> u64,
    handed_back_since: impl Fn(Instant) -> bool,
    mut try_room: impl FnMut(Kept, Duration) -> F,
) -> Option<u64> {
    let started = time::Instant::now();
    let (mut lowest, mut fell) = (draining(), started);
    let (mut kept, mut waiting_since, mut over) = (Kept::MayGoUnlessHeld, None, None);
    loop {
        let now = draining();
        if now < lowest {
            (lowest, fell) = (now, time::Instant::now());
        }
        let waited = started.elapsed();
        let drains = waited < DRAIN_WAIT
            && fell.elapsed() < DRAIN_STALL
            && over.is_some_and(|anon: u64| now >= anon.saturating_sub(limit));
        let last = waited >= ROOM_WAIT && !drains;
        let rests = !last || waiting_since.is_some_and(&handed_back_since);
        let longest_rest = if rests { LONGEST_REST } else { Duration::ZERO };
        let anon = try_room(mem::replace(&mut kept, Kept::Stays), longest_rest).await?;
        if last {
            return Some(anon);
        }
        waiting_since.get_or_insert_with(Instant::now);
        over = Some(anon);
        sleep(FUTILE_ROOM_BACKOFF).await;
    }
}

/// [`make_room`] through the hand-back every statement over the limit shares (see
/// `memory::resident`): one at a time, off the runtime's workers, as returning gigabytes to the OS
/// takes a while. Returns the process's memory if it is still over `limit`.
async fn still_over_after_making_room(
    limit: u64,
    kept: Kept,
    longest_rest: Duration,
) -> Option<u64> {
    let kept_can_go = |anon| kept.may_go(anon - limit) && release_could_cover(anon - limit);
    process_over_limit_after_hand_back(limit, longest_rest, kept_can_go, move || {
        make_room(limit, kept)
    })
    .await
}

/// Whether making room may let go of what is kept between queries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kept {
    /// It may: a running statement over the limit makes room for itself.
    MayGo,
    /// Unless a running statement holds the excess: that one is stopped instead, which frees it. A
    /// waiting statement's first try.
    MayGoUnlessHeld,
    /// It stays: a waiting statement's later tries wait for stopped statements to let theirs go.
    Stays,
}

impl Kept {
    /// Whether it may go for a process `excess` bytes over its limit.
    fn may_go(self, excess: u64) -> bool {
        match self {
            Self::MayGo => true,
            Self::MayGoUnlessHeld => !a_running_statement_accounts_for(excess),
            Self::Stays => false,
        }
    }
}

/// Bring the process back under `limit` by giving back memory no statement uses: first what is
/// freed but still held by the allocator, as a stopped statement leaves behind, then what is kept
/// between queries, least recently used first, if `kept` allows and it can cover the rest. Returns
/// the process's memory if it is still over, and how long its purges took. Letting kept memory go takes
/// a second purge, to see how far the process shrank: on glibc each can take 200 ms on a heap of 5 GB.
fn make_room(limit: u64, kept: Kept) -> (Option<u64>, Duration) {
    let mut purging = hand_back_freed_everywhere();
    let Some(anon) = process_over_limit(limit) else {
        return (None, purging);
    };
    let excess = anon - limit;
    if !kept.may_go(excess) {
        return (Some(anon), purging);
    }
    let shrank = || {
        purging += hand_back_freed();
        status_anon_rss_bytes().map_or(0, |after| anon.saturating_sub(after))
    };
    if !release_kept(excess, limit / ROOM_DIVISOR, shrank) {
        return (Some(anon), purging);
    }
    (process_over_limit(limit), purging)
}

/// Fold DataFusion's row instrumentation into the per-query stats after a
/// SQL plan has executed: leaf (source) operators' `output_rows` sum into
/// `rows_materialized` — the rows the scans decoded from storage.
///
/// Deliberately NOT `elapsed_compute`. That is an `Instant` timer around
/// synchronous poll sections — wall time, so on a busy host it counts
/// whatever the thread was descheduled for, the exact contention bleed
/// per-op metering exists to remove. It also omits Parquet decode
/// entirely. CPU now comes from
/// [`MeteredExec`](crate::supertable::query::exec::metered_exec::MeteredExec),
/// which brackets each scan poll with the same thread-CPU clock the
/// search kernels use, so SQL and search are priced on one clock.
pub(crate) fn harvest_datafusion_metrics(
    plan: &Arc<dyn ExecutionPlan>,
    op_stats: &Option<Arc<OpStatsCollector>>,
) {
    // Deduped by node identity: plans are trees in practice, but nothing
    // forbids an operator `Arc` appearing under two parents, and a shared
    // node's metrics must not be added once per path.
    fn walk(node: &Arc<dyn ExecutionPlan>, seen: &mut HashSet<usize>, leaf_rows: &mut u64) {
        if !seen.insert(Arc::as_ptr(node) as *const () as usize) {
            return;
        }
        if let Some(metrics) = node.metrics()
            && node.children().is_empty()
            && let Some(rows) = metrics.output_rows()
        {
            *leaf_rows += rows as u64;
        }
        for child in node.children() {
            walk(child, seen, leaf_rows);
        }
    }
    let Some(stats) = op_stats else {
        return;
    };
    let mut seen = HashSet::new();
    let mut leaf_rows = 0u64;
    walk(plan, &mut seen, &mut leaf_rows);
    stats.add_rows_materialized(leaf_rows);
}

/// Resolve `hits` to one `RecordBatch`, with `projection` naming the
/// output columns (any of `_id`, the visible scalar columns, the
/// trailing `score`, or a field of a JSON column by the name the search
/// functions take for it); `None` returns the engine-native `_id` + `score`
/// pair. A field is read from its column's documents as `json_field_text`
/// reads it. Names are resolved to output-schema indices and forwarded to
/// [`resolve_hits`], which decodes only the projected columns. Shared
/// by every public row-returning search method (`bm25_search`,
/// `vector_search`, `token_match`, `exact_match`); `what` labels error
/// messages with the calling method.
pub(crate) async fn resolve_hits_named(
    reader: &SupertableReader,
    hits: &[SuperfileHit],
    projection: Option<&[&str]>,
) -> Result<RecordBatch, QueryError> {
    // Stored shape: an index-only FTS column has no Parquet data to
    // project, so its name is rejected up front like any unknown column.
    let scalar_schema = reader.manifest().stored_schema();
    let output_schema = reader.manifest().scored_schema();
    // `None` is the engine-native result: `_id` + `score` only.
    // `_id` decodes from its own dedicated id pages (cheap by
    // design) and `score` is synthesized from the hits, so the
    // bare call never touches user-column data pages — projecting
    // those is an explicit opt-in by name.
    let id_column = reader.options().id_column.clone();
    let bare: [&str; 2] = [id_column.as_str(), SCORE_COLUMN];
    let names: &[&str] = projection.unwrap_or(&bare);
    // A field of a JSON column is read from that column, so the column is
    // what the hits are resolved for.
    let schemas = reader.sql_schemas();
    let (columns, fields) = field_projection(reader.manifest(), names, &schemas)?;
    let columns: Vec<&str> = columns.iter().map(String::as_str).collect();
    // Resolving a projected name to a column is caller-input validation, not
    // query execution: the single-table search methods run their own kernels
    // (no SQL engine involved), so an unknown column must read as a bad request
    // that names the column and the valid set — never as an internal execution
    // failure. The same check runs early (before any search I/O) at the search
    // entry points via [`validate_projection`]; this call is the one source of
    // truth so the two never drift.
    let place = |name: &str| schemas.scored_column(name);
    let indices = validate_projection(&columns, place, &output_schema)?;
    // Past name resolution, a failure is ours reading the projected columns;
    // keep it typed so a storage fault or budget refusal keeps its class.
    let batch = resolve_hits(reader, hits, &scalar_schema, &output_schema, Some(&indices))
        .await
        .map_err(QueryError::DataFusion)?;
    with_fields(batch, names, &fields)
}

/// `names`, a search's projection, with each field of a JSON column among
/// them asked as that column, and beside each name the field it names
/// (`None` for a column). A name the search output carries is a column;
/// any other is a field when [`JsonField::resolve`] reads it as one, as the
/// search functions do, and is otherwise left for [`validate_projection`]
/// to refuse as an unknown column.
fn field_projection(
    manifest: &ManifestSnapshot,
    names: &[&str],
    schemas: &SqlSchemas,
) -> Result<(Vec<String>, Vec<Option<JsonField>>), QueryError> {
    let mut columns = Vec::with_capacity(names.len());
    let mut fields = Vec::with_capacity(names.len());
    for &name in names {
        let field = match schemas.scored_column(name) {
            Some(_) => None,
            None => JsonField::resolve(manifest, name)?,
        };
        if let Some(field) = &field
            && schemas.scored_column(&field.column).is_none()
        {
            return Err(QueryError::InvalidQuery(format!(
                "'{name}': the JSON column '{}' holds no stored text to read the field from",
                field.column
            )));
        }
        columns.push(
            field
                .as_ref()
                .map_or(name, |f| f.column.as_str())
                .to_owned(),
        );
        fields.push(field);
    }
    Ok((columns, fields))
}

/// `batch`, the hits' columns for `names` with each field's JSON column in
/// its place ([`field_projection`]), with each field read from that
/// column's documents under its own name, as `json_field_text` reads it.
fn with_fields(
    batch: RecordBatch,
    names: &[&str],
    fields: &[Option<JsonField>],
) -> Result<RecordBatch, QueryError> {
    if fields.iter().all(Option::is_none) {
        return Ok(batch);
    }
    let schema = batch.schema();
    let mut out_fields = Vec::with_capacity(names.len());
    let mut columns = Vec::with_capacity(names.len());
    for (at, (name, field)) in names.iter().zip(fields).enumerate() {
        match field {
            None => {
                out_fields.push(schema.field(at).as_ref().clone());
                columns.push(Arc::clone(batch.column(at)));
            }
            Some(field) => {
                let keys: Vec<&str> = field.keys.iter().map(String::as_str).collect();
                columns.push(
                    field_texts_of(batch.column(at), Some(&keys))
                        .map_err(QueryError::DataFusion)?,
                );
                out_fields.push(Field::new(*name, DataType::LargeUtf8, true));
            }
        }
    }
    RecordBatch::try_new_with_options(
        Arc::new(Schema::new(out_fields)),
        columns,
        &RecordBatchOptions::new().with_row_count(Some(batch.num_rows())),
    )
    .map_err(QueryError::internal)
}

/// Resolve each projected column name to its index in the search output
/// schema, erroring with [`unknown_column_message`] on the first name the
/// output does not carry. `index_of` finds a name in `output_schema`.
///
/// This is the single source of truth for projection-name validation. It
/// runs at output-materialization time inside [`resolve_hits_named`], and —
/// for the row-returning search entry points — early, before any search or
/// placement I/O, so a projection naming a nonexistent column fails fast
/// instead of after a full (at billion scale, multi-gigabyte) search whose
/// result is then thrown away. `output_schema` is resident
/// ([`output_schema_with_score`] over the stored scalar schema), so the
/// early check touches no object storage.
pub(crate) fn validate_projection(
    names: &[&str],
    index_of: impl Fn(&str) -> Option<usize>,
    output_schema: &SchemaRef,
) -> Result<Vec<usize>, QueryError> {
    names
        .iter()
        .map(|name| {
            index_of(name).ok_or_else(|| {
                QueryError::InvalidQuery(unknown_column_message(name, output_schema))
            })
        })
        .collect()
}

/// Message for a projection naming a column the search output does not
/// carry. Lists the selectable columns (`_id`, the visible scalar columns,
/// and the trailing `score`) so the caller can correct the request, after the
/// closest one when it is close enough to suggest (see [`closest_name`]). The
/// list is bounded to the names closest to `name` (see [`capped_column_list`]):
/// a wide table carries thousands of columns, and the whole list in every
/// rejected projection would run to hundreds of kilobytes in logs and responses.
fn unknown_column_message(name: &str, output_schema: &SchemaRef) -> String {
    let names: Vec<&str> = output_schema
        .fields()
        .iter()
        .map(|f| f.name().as_str())
        .collect();
    let available = capped_column_list(&names, name);
    let suggestion = closest_name(name, &names)
        .map(|closest| format!("did you mean {closest:?}? "))
        .unwrap_or_default();
    format!("unknown column {name:?} in projection; {suggestion}valid columns: {available}")
}

impl SupertableReader {
    /// Reject a projection naming a column the search output does not carry,
    /// before any search or placement I/O. Resident-only: the stored scalar
    /// schema plus the synthesized `score`, no object storage touched. Every
    /// row-returning search entry point calls this at its top so a doomed
    /// projection fails fast instead of after a full (at billion scale,
    /// multi-gigabyte) search whose result is then thrown away. The valid set
    /// is the same one [`resolve_hits_named`] checks at output materialization,
    /// so the two share one source of truth and the error message is identical.
    pub(crate) fn check_projection(&self, projection: Option<&[&str]>) -> Result<(), QueryError> {
        let output_schema = self.manifest().scored_schema();
        let id_column = self.options().id_column.as_str();
        let bare: [&str; 2] = [id_column, SCORE_COLUMN];
        let names: &[&str] = projection.unwrap_or(&bare);
        let schemas = self.sql_schemas();
        let (columns, _) = field_projection(self.manifest(), names, &schemas)?;
        let columns: Vec<&str> = columns.iter().map(String::as_str).collect();
        validate_projection(&columns, |name| schemas.scored_column(name), &output_schema)?;
        Ok(())
    }
}

/// The most hits a search checks against a `LIKE` before it may walk dictionaries instead. A word
/// one hit in a hundred holds fills a `k` of 10 within it. It is under 16 times the second round of
/// 160, so a search with no match by then stops there.
const BEFORE_WALK_MAX_HITS: usize = 2_500;

/// What a ranked text search narrows by. A `LIKE` that takes a walk of whole dictionaries is left
/// out of `first`: checking the text of the search's own rows is cheaper when a common word fills
/// `k` early, or when the search matches few rows.
pub(crate) struct SearchPlans {
    pub(crate) first: CandidatePlan,
    /// The plan with those walks, for a search that comes back short. `None` when there are none.
    walked: Option<CandidatePlan>,
}

impl SearchPlans {
    /// `defers` is whether the caller checks the predicate on the rows themselves when the search
    /// comes back short; without that the index alone bounds the search, so every walk is taken.
    pub(crate) fn new(manifest: &ManifestSnapshot, filters: &[Expr], defers: bool) -> Self {
        let plan = candidate_plan_for_filters(manifest, filters);
        if !defers {
            return Self {
                first: plan,
                walked: None,
            };
        }
        let first = plan.without_dictionary_walks(&|_| true);
        Self {
            walked: (plan != first).then_some(plan),
            first,
        }
    }

    /// The most hits a round of the first search asks for. A walk left to take ends it sooner.
    pub(crate) fn ceiling(&self, reader: &SupertableReader, k: usize) -> usize {
        let ceiling = fill_ceiling(reader, k);
        match self.walked {
            Some(_) => ceiling.min(BEFORE_WALK_MAX_HITS.max(k)),
            None => ceiling,
        }
    }

    /// Whether a walk was left out of `first`.
    pub(crate) fn defers_walk(&self) -> bool {
        self.walked.is_some()
    }

    /// The plan to narrow by once the search came back short, its terms matching `matched`: the
    /// walks that cost less than reading the text of those rows. `None` when no walk does.
    pub(crate) fn walk_for(
        &self,
        manifest: &ManifestSnapshot,
        matched: &CandidateScope,
    ) -> Option<CandidatePlan> {
        let rows = matched.n_rows();
        let plan = self
            .walked
            .as_ref()?
            .without_dictionary_walks(&|column| !dictionary_walk_pays(manifest, column, rows));
        (plan != self.first).then_some(plan)
    }
}

/// Lower a search table function's pushed-down `WHERE` filters to the
/// candidate plan its kernel ranks within: a token-match superset over
/// the FTS-indexed columns and a range superset over the range-indexed
/// ones, [`Unbounded`](CandidatePlan::Unbounded) when no filter is
/// index-resolvable. One lowering for all three search functions; each
/// then leaves out the dictionary walks that do not pay for it where it can
/// check its own rows instead.
pub(crate) fn candidate_plan_for_filters(
    manifest: &ManifestSnapshot,
    filters: &[Expr],
) -> CandidatePlan {
    let fts_cols: HashSet<&str> = manifest
        .options
        .fts_columns
        .iter()
        .map(|c| c.column.as_str())
        .collect();
    let range_cols = manifest.table_schema().range_column_types();
    CandidatePlan::from_filters(
        filters,
        &fts_cols,
        &range_cols,
        &|col| manifest.try_fts_tokenizer_for(col),
        &|col| manifest.field_id(col),
    )
}

/// [`candidate_plan_for_filters`], without the walks of a whole dictionary that cost more than
/// reading the column's text when the search `checks_rows` of its `WHERE` itself ([`RowCheck`]):
/// those conjuncts are then checked on its own rows. A `WHERE` it cannot check, as one on `score`,
/// keeps every walk, so the plan alone bounds the rows it ranks.
pub(crate) fn candidate_plan_where_walks_pay(
    manifest: &ManifestSnapshot,
    filters: &[Expr],
    checks_rows: bool,
) -> CandidatePlan {
    let plan = candidate_plan_for_filters(manifest, filters);
    match checks_rows {
        true => {
            plan.without_dictionary_walks(&|column| !dictionary_walk_pays(manifest, column, None))
        }
        false => plan,
    }
}

/// The exact `WHERE` a search table function was handed, ready to run
/// over the function's own resolved rows.
///
/// What a kernel ranks within is a superset of the predicate: a token
/// match stands in for a string equality, and a column with no full-text
/// index bounds nothing at all. DataFusion's `FilterExec` above the
/// function re-applies the exact predicate, so a function that returned
/// exactly `k` rows can come out under `k` — silently, since the function
/// never sees what the filter dropped. This is the same predicate compiled
/// for the function to apply itself, so it can count the survivors and
/// fetch more until `k` stand (see [`fill_top_k`]).
pub(crate) struct PushedPredicate {
    /// Indices into the function's output schema of the columns the
    /// predicate reads.
    columns: Vec<usize>,
    /// The conjunction of the pushed filters, column references stripped
    /// of their table qualifier so they resolve against the function's
    /// own (unqualified) output schema.
    conjunction: Expr,
}

impl PushedPredicate {
    /// `None` when nothing was pushed, or when the predicate reads a
    /// column the function's output does not carry — nothing here could
    /// evaluate it, and the `FilterExec` above still applies it, exactly
    /// as before the pushdown existed.
    pub(crate) fn compile(filters: &[Expr], output_schema: &SchemaRef) -> Option<Self> {
        let conjunction = unqualified(filters.iter().cloned().reduce(Expr::and)?).ok()?;
        let mut columns = Vec::new();
        for column in conjunction.column_refs() {
            let index = output_schema.index_of(&column.name).ok()?;
            if !columns.contains(&index) {
                columns.push(index);
            }
        }
        Some(Self {
            columns,
            conjunction,
        })
    }

    /// Indices into the output schema of the columns the predicate reads,
    /// in first-seen order.
    pub(crate) fn columns(&self) -> &[usize] {
        &self.columns
    }

    /// Bind the predicate to `schema`, a projection of the output schema
    /// that carries every column in `self.columns`.
    pub(crate) fn bind(&self, schema: &SchemaRef) -> DfResult<BoundPredicate> {
        let df_schema = DFSchema::try_from(Arc::clone(schema))?;
        create_physical_expr(
            &self.conjunction,
            &df_schema,
            &ExecutionProps::new(),
            &PhysicalPlanningContext::default(),
        )
        .map(BoundPredicate)
    }
}

/// A [`PushedPredicate`] bound to the schema of the batches it checks.
#[derive(Clone)]
pub(crate) struct BoundPredicate(Arc<dyn PhysicalExpr>);

impl BoundPredicate {
    /// One boolean per row of `batch`: whether the predicate holds there.
    /// A null result is kept as null; like SQL's `WHERE`, every caller
    /// keeps only the rows that are `true`.
    pub(crate) fn mask(&self, batch: &RecordBatch) -> DfResult<BooleanArray> {
        let mask = self.0.evaluate(batch)?.into_array(batch.num_rows())?;
        mask.as_any()
            .downcast_ref::<BooleanArray>()
            .cloned()
            .ok_or_else(|| {
                DataFusionError::Internal(
                    "a pushed-down predicate did not evaluate to a boolean".into(),
                )
            })
    }
}

/// `expr` with every column reference stripped of its table qualifier.
/// DataFusion hands a table function its filters as the planner wrote
/// them — `t.category = 'x'` under `FROM bm25_search(...) AS t` — while
/// the function's output schema names bare columns.
pub(crate) fn unqualified(expr: Expr) -> DfResult<Expr> {
    expr.transform(|e| {
        Ok(match e {
            Expr::Column(c) if c.relation.is_some() => {
                Transformed::yes(Expr::Column(Column::new_unqualified(c.name)))
            }
            other => Transformed::no(other),
        })
    })
    .map(|t| t.data)
}

/// Resolve a search table function's top-`k` under its pushed-down
/// `WHERE`, so the rows it emits are the `k` best *among rows satisfying
/// the predicate*.
///
/// `search(want)` runs the kernel for `want` hits, already scoped to
/// whatever the index could bound. Without a predicate that is the whole
/// job: search `k`, resolve, done. With one, the resolved rows are
/// checked against the exact predicate; when fewer than `k` survive and
/// the kernel had more to give, the search is rerun for enough hits to find
/// `k` at the pass rate seen so far, twice over and at least
/// [`OVER_FETCH_GROWTH`] times as many ([`next_want`]), until `k` survive,
/// the kernel runs dry, or the fill hits its ceiling. The survivors, in
/// kernel rank order and cut to `k`, are the result — the `FilterExec`
/// above re-checks them and drops nothing. Cost scales with the
/// predicate's selectivity: an exact pushdown pays one round, a bare
/// scalar predicate on a row in a million pays the log₂ of that.
///
/// **The fill is bounded, so it may return fewer than `k` rows even
/// though more satisfy the predicate.** Growth stops at
/// [`over_fetch_ceiling`]; past that the survivors so
/// far are the answer. The alternative is unbounded: a predicate no index
/// can bound and almost no row satisfies would otherwise grow `want` to
/// the table's row count and resolve every match into a single batch.
/// Returning short is the deliberate trade, and it is still strictly more
/// than the caller used to get — before the pushdown, `k` was applied
/// table-wide and the `WHERE` ran afterwards, so the same query returned
/// only whatever survived from one unfiltered top-`k`.
///
/// **The ceiling is the only stopping condition besides finding `k`, and
/// that is deliberate: the hit count carries no exhaustion signal.** A
/// round can come back short, or no longer than the round before it,
/// without the kernel having run out — tombstones are subtracted after
/// each unit's `k`-sized heap (`dispatch::fanout_local_hits`), and fusion
/// and stable-id de-duplication shrink a round too. Reading either as
/// exhaustion returns early while matching rows remain, which is the
/// underflow this function exists to prevent, reached through the delete
/// path instead of the ranking one. So the fill keeps widening until `k`
/// survive or the ceiling stops it, and pays extra rounds on a query that
/// was going to come up short anyway. The signal that would end those
/// rounds honestly is the kernel reporting its own saturation, before
/// tombstones and fusion touch the hits; that is not plumbed today.
///
/// The predicate's columns are decoded alongside the requested ones for
/// the check and projected away before the batch is returned.
///
/// [`OVER_FETCH_GROWTH`]: crate::supertable::query::widening::OVER_FETCH_GROWTH
pub(crate) async fn fill_top_k<F, Fut>(
    reader: &SupertableReader,
    k: usize,
    predicate: Option<&PushedPredicate>,
    scalar_schema: &SchemaRef,
    output_schema: &SchemaRef,
    projection: Option<&[usize]>,
    search: F,
) -> DfResult<RecordBatch>
where
    F: Fn(usize) -> Fut,
    Fut: Future<Output = Result<Vec<SuperfileHit>, QueryError>>,
{
    fill_top_k_within(
        reader,
        k,
        predicate,
        scalar_schema,
        output_schema,
        projection,
        fill_ceiling(reader, k),
        false,
        search,
    )
    .await
}

/// [`fill_top_k`] with the caller's own `ceiling` on the hits a round may
/// ask for. A ceiling of `k` runs exactly one round: the kernel's `k` best
/// within its scope, checked against the predicate and returned however
/// many survive — what a caller wants when it has a better move than
/// widening, or when its scope already admits only rows the predicate keeps
/// (see [`exact_scope`]).
///
/// With `checked_when_short` the caller checks the predicate exactly when
/// the fill comes back short, so a fill stops once a round in which no row
/// passed says the rest of its rounds, up to the ceiling, would find none.
#[allow(clippy::too_many_arguments)]
pub(crate) async fn fill_top_k_within<F, Fut>(
    reader: &SupertableReader,
    k: usize,
    predicate: Option<&PushedPredicate>,
    scalar_schema: &SchemaRef,
    output_schema: &SchemaRef,
    projection: Option<&[usize]>,
    ceiling: usize,
    checked_when_short: bool,
    search: F,
) -> DfResult<RecordBatch>
where
    F: Fn(usize) -> Fut,
    Fut: Future<Output = Result<Vec<SuperfileHit>, QueryError>>,
{
    let Some(predicate) = predicate else {
        let hits = search(k).await?;
        return resolve_hits(reader, &hits, scalar_schema, output_schema, projection).await;
    };
    let requested: Vec<usize> = match projection {
        Some(indices) => indices.to_vec(),
        None => (0..output_schema.fields().len()).collect(),
    };
    // Decode the requested columns first, in order, then whatever else the
    // predicate reads — so the requested projection is a prefix of the
    // decoded batch and comes back out as its first columns.
    let mut decoded = requested.clone();
    for &column in &predicate.columns {
        if !decoded.contains(&column) {
            decoded.push(column);
        }
    }
    let decoded_schema = Arc::new(
        output_schema
            .project(&decoded)
            .map_err(QueryError::internal)?,
    );
    let bound = predicate.bind(&decoded_schema)?;
    let requested_positions: Vec<usize> = (0..requested.len()).collect();
    let mut want = k.min(ceiling);
    loop {
        let hits = search(want).await?;
        let batch =
            resolve_hits(reader, &hits, scalar_schema, output_schema, Some(&decoded)).await?;
        let mask = bound.mask(&batch)?;
        let kept = filter_record_batch(&batch, &mask).map_err(QueryError::internal)?;
        // The ceiling is the only stopping condition other than finding `k`.
        // Nothing observable here distinguishes a kernel that is out of
        // candidates from one whose hits were thinned after it ran: tombstones
        // are subtracted after each unit's heap, and fusion and stable-id
        // de-duplication also shrink a round. So neither a short round nor a
        // round that returned no more than the last one is evidence, and
        // treating either as exhaustion under-returns.
        let exhausted = want >= ceiling;
        let hopeless = checked_when_short
            && kept.num_rows() == 0
            && want.saturating_mul(OVER_FETCH_GROWTH_NONE_PASSED) > ceiling;
        if kept.num_rows() >= k || exhausted || hopeless {
            let rows = kept.num_rows().min(k);
            return kept
                .slice(0, rows)
                .project(&requested_positions)
                .map_err(|e| QueryError::internal(e).into());
        }
        want = next_want(k, want, kept.num_rows(), ceiling);
    }
}

/// `scope` narrowed to exactly the rows its pushed-down `predicate` keeps:
/// each admitted superfile's candidate rows, decoded on the predicate's
/// columns and kept where it holds. A bounded scope's sets are read as they
/// are, already free of tombstones; an unbounded one stands for every row
/// of each superfile, less its tombstones. A kernel gated on the result
/// admits only rows the `WHERE` keeps, so one round at `k` returns the `k`
/// best of them, or every one when fewer exist: no widening, and no
/// ceiling to come up short at.
///
/// This is how a predicate the index cannot bound — a scalar equality, a
/// range — still means the top `k` among the rows satisfying it. The cost
/// is a decode of the predicate's columns over the scope's rows, so a
/// caller narrows the scope to the rows its search can return first (a
/// text search, to the rows its terms match) and asks for this only once
/// widening has stopped short at its ceiling. With no index to narrow it,
/// the scope is every row the statistics keep, often the whole table.
///
/// What it holds at once is bounded, whatever the table's size:
/// - fixed-width columns over a superfile small enough that its rows are a
///   dense take ([`WHOLE_COLUMN_TAKE_DIVISOR`]) are read in one take, which
///   reads each column once; a larger one in sparse chunks of
///   [`EXACT_SCOPE_TAKE_ROWS`];
/// - variable-width columns in chunks of about [`EXACT_SCOPE_TAKE_BYTES`]
///   decoded;
/// - each chunk is reserved against the connection's memory budget while it
///   is checked, and a budget it doesn't fit refuses the query;
/// - superfiles are checked as many at a time as the reader pool has
///   threads, each holding one chunk.
///
/// `None` when the predicate reads no column or one no superfile stores —
/// the score, the id column, an index-only text column — so it cannot be
/// evaluated before ranking; the caller then keeps what widening found.
pub(crate) async fn exact_scope(
    reader: &SupertableReader,
    scope: &CandidateScope,
    predicate: &PushedPredicate,
    output_schema: &SchemaRef,
) -> DfResult<Option<CandidateScope>> {
    let Some(check) = RowCheck::new(reader, predicate, output_schema)? else {
        return Ok(None);
    };
    let check = Arc::new(check);
    // Superfiles are checked this many at a time, each holding one chunk:
    // the most the pass holds at once, whatever the table's size.
    let window = reader
        .manifest()
        .options
        .reader_pool
        .current_num_threads()
        .max(1);
    // A bounded scope hands each superfile its set, tombstones already
    // subtracted; an unbounded one hands `None`, read as all of its rows.
    let units: Vec<(Arc<SuperfileEntry>, Option<Arc<RoaringBitmap>>)> = scope
        .admitted_superfiles()
        .map(|entry| {
            let rows = scope
                .allow
                .as_ref()
                .and_then(|allow| allow.get(&entry.uri).cloned());
            (Arc::clone(entry), rows)
        })
        .collect();
    let body = move |r: Arc<SuperfileReader>,
                     entry: Arc<SuperfileEntry>,
                     cache: Option<Arc<SidecarCache>>,
                     now: Instant,
                     rows: Option<Arc<RoaringBitmap>>| {
        let check = Arc::clone(&check);
        async move {
            let candidates = match rows {
                Some(rows) => rows,
                None => {
                    let n_docs = u32::try_from(r.n_docs()).map_err(QueryError::internal)?;
                    let mut all = RoaringBitmap::new();
                    all.insert_range(0..n_docs);
                    if let Some(cache) = cache.as_ref()
                        && let Some(deny) = tombstone_deny_set(cache, entry.superfile_id, now)?
                    {
                        all -= deny.as_ref();
                    }
                    Arc::new(all)
                }
            };
            let kept = check.keep(&r, &candidates).await?;
            Ok((entry.uri, kept))
        }
    };
    let kept = fanout_with_ordered(
        reader,
        units,
        |_| window,
        true,
        |_| false,
        body,
        |_| {},
        None::<ReplanFuture<'_, _, _>>,
    )
    .await?;
    let allow = kept
        .into_iter()
        .filter(|(_, rows)| !rows.is_empty())
        .map(|(uri, rows)| (uri, Arc::new(rows)))
        .collect();
    Ok(Some(CandidateScope {
        superfiles: scope.superfiles.clone(),
        allow: Some(allow),
    }))
}

/// A pushed-down predicate bound to the stored columns it reads, checked
/// over a superfile's rows by decoding those columns for just those rows.
///
/// What it holds at once is bounded, whatever the superfile's size:
/// fixed-width columns over a superfile small enough that its rows are a
/// dense take ([`WHOLE_COLUMN_TAKE_DIVISOR`]) are read in one take, a
/// larger one in sparse chunks of [`EXACT_SCOPE_TAKE_ROWS`]; variable-width
/// columns in chunks of about [`EXACT_SCOPE_TAKE_BYTES`] decoded; and each
/// chunk is reserved against the connection's memory budget while it is
/// checked, a budget it doesn't fit refusing the query.
pub(crate) struct RowCheck {
    manifest: Arc<ManifestSnapshot>,
    names: Vec<String>,
    out_schema: SchemaRef,
    bound: Arc<BoundPredicate>,
    fixed_width: bool,
    op_stats: Option<Arc<OpStatsCollector>>,
    budget: Arc<ConnectionMemoryBudget>,
}

impl RowCheck {
    /// `predicate` bound to the stored columns it reads. `None` when it reads
    /// no column or one no superfile stores — the score, the id column, an
    /// index-only text column — so it cannot be evaluated from stored
    /// columns.
    pub(crate) fn new(
        reader: &SupertableReader,
        predicate: &PushedPredicate,
        output_schema: &SchemaRef,
    ) -> DfResult<Option<Self>> {
        let manifest = Arc::clone(reader.manifest());
        let stored = manifest.stored_schema();
        let id_column = reader.options().id_column.as_str();
        let mut names = Vec::with_capacity(predicate.columns().len());
        for &index in predicate.columns() {
            let name = output_schema.field(index).name();
            if name == SCORE_COLUMN || name == id_column || stored.field_with_name(name).is_err() {
                return Ok(None);
            }
            names.push(name.clone());
        }
        if names.is_empty() {
            return Ok(None);
        }
        let refs: Vec<&str> = names.iter().map(String::as_str).collect();
        let out_schema = hit_output_schema(&stored, &refs)?;
        let fixed_width = out_schema
            .fields()
            .iter()
            .all(|field| field.data_type().primitive_width().is_some());
        let bound = Arc::new(predicate.bind(&out_schema)?);
        let budget = Arc::clone(&manifest.options.connection_memory_budget);
        Ok(Some(Self {
            manifest,
            names,
            out_schema,
            bound,
            fixed_width,
            op_stats: reader.op_stats.clone(),
            budget,
        }))
    }

    /// Of `candidates`, rows of the superfile `r` reads, those the
    /// predicate holds at.
    pub(crate) async fn keep(
        &self,
        r: &Arc<SuperfileReader>,
        candidates: &RoaringBitmap,
    ) -> Result<RoaringBitmap, QueryError> {
        // Fixed-width columns over a superfile a chunk could cover are
        // read in one take, which reads each column once; past that, in
        // chunks small enough to stay sparse takes. Variable-width
        // columns are read in chunks sized by their decoded bytes.
        let n_docs = usize::try_from(r.n_docs()).map_err(QueryError::internal)?;
        let whole_file_rows =
            EXACT_SCOPE_TAKE_ROWS.saturating_mul(WHOLE_COLUMN_TAKE_DIVISOR as usize);
        let mut take_rows = match (self.fixed_width, n_docs <= whole_file_rows) {
            (true, true) => n_docs.max(1),
            (true, false) => EXACT_SCOPE_TAKE_ROWS,
            (false, _) => EXACT_SCOPE_FIRST_TAKE_ROWS,
        };
        let refs: Vec<&str> = self.names.iter().map(String::as_str).collect();
        let mut kept = RoaringBitmap::new();
        let mut remaining = candidates.iter();
        loop {
            let chunk: Vec<u32> = remaining.by_ref().take(take_rows).collect();
            if chunk.is_empty() {
                break;
            }
            if let Some(stats) = &self.op_stats {
                stats.add_rows_materialized(chunk.len() as u64);
            }
            let batch = take_file_columns(
                &self.manifest,
                r,
                chunk.clone(),
                &refs,
                &self.out_schema,
                &self.op_stats,
            )
            .await
            .map_err(QueryError::DataFusion)?;
            // The chunk's columns count against the connection's budget
            // while they are checked; a budget they don't fit refuses
            // the query, as a SQL operator that can't spill is refused.
            let bytes = batch.get_array_memory_size();
            let _held = self.budget.try_reserve(bytes).map_err(|over| {
                QueryError::OverBudget(format!("during a WHERE's exact pass, {over}"))
            })?;
            if !self.fixed_width {
                let per_row = (bytes / chunk.len()).max(1);
                take_rows = (EXACT_SCOPE_TAKE_BYTES / per_row)
                    .clamp(EXACT_SCOPE_FIRST_TAKE_ROWS, EXACT_SCOPE_TAKE_ROWS);
            }
            let bound = Arc::clone(&self.bound);
            // The predicate runs over up to a chunk of rows: compute, so
            // the reader pool takes it rather than the tokio worker. It
            // hands back the positions it holds at; the chunk maps them
            // to rows here.
            let (held, ns) = run_on_pool(
                Some(&self.manifest.options.reader_pool),
                "exact scope check",
                move || {
                    timed_section(|| {
                        bound.mask(&batch).map(|mask| {
                            mask.iter()
                                .enumerate()
                                .filter_map(|(at, holds)| (holds == Some(true)).then_some(at))
                                .collect::<Vec<usize>>()
                        })
                    })
                },
            )
            .await
            .map_err(QueryError::internal)?;
            if let Some(stats) = &self.op_stats {
                stats.add_kernel_cpu_ns(ns);
            }
            kept.extend(
                held.map_err(QueryError::DataFusion)?
                    .into_iter()
                    .map(|at| chunk[at]),
            );
        }
        Ok(kept)
    }
}

/// Output column carrying the per-hit score (vector distance or BM25
/// relevance — direction is the originating TVF's contract).
pub(crate) const SCORE_COLUMN: &str = "score";

/// What a ranked search tells the planner about its size: about `k` rows,
/// and never more than the `table_rows` it searches.
///
/// DataFusion builds a join's hash table on the side it expects to be
/// smaller. Knowing nothing about a search, it builds on the table instead,
/// holding the whole table in memory to match a handful of hits. Told the
/// search's size, it builds on the hits, and any join that drops the table
/// rows no hit matches (inner, semi, or a left join from the search) hands
/// the hits' `_id`s to the table scan as a filter.
///
/// The bound by `table_rows` matters for a large `k`: a search asking for a
/// million rows over a 500K-row table would otherwise look the larger side
/// and send the build to the table.
///
/// The count is an estimate, never exact: a `WHERE` or fewer matches can
/// leave fewer rows, and DataFusion answers `COUNT(*)` from an exact count
/// without running the search.
pub(crate) fn top_k_statistics(schema: &SchemaRef, k: usize, table_rows: u64) -> Arc<Statistics> {
    let table_rows = usize::try_from(table_rows).unwrap_or(usize::MAX);
    let mut statistics = Statistics::new_unknown(schema);
    statistics.num_rows = Precision::Inexact(k.min(table_rows).min(MAX_REPORTED_HITS));
    Arc::new(statistics)
}

/// Search-TVF output schema: the scalar schema with a trailing
/// non-null `score: Float32` appended.
pub(crate) fn output_schema_with_score(scalar_schema: &SchemaRef) -> SchemaRef {
    let mut fields: Vec<Field> = scalar_schema
        .fields()
        .iter()
        .map(|f| f.as_ref().clone())
        .collect();
    fields.push(Field::new(SCORE_COLUMN, DataType::Float32, false));
    Arc::new(Schema::new(fields))
}

/// Resolve `hits` (in kernel rank order) to a `RecordBatch` matching
/// `output_schema` projected by `projection`, preserving rank order.
///
/// `output_schema` is the scalar schema with a trailing `score`
/// column ([`output_schema_with_score`]); `projection` indexes into
/// it, exactly as DataFusion hands to `scan`. **Only the scalar
/// columns the projection actually selects are decoded** — a query
/// that selects just `score` opens no superfile readers and touches no
/// scalar bytes (cost-first: never decode a column the query did not
/// select). The `score` column is synthesized from the hits.
///
/// Selected scalar columns are read per superfile (each
/// `take_by_local_doc_ids` is a column-projected read), concatenated,
/// then a single `take` reorders rows back into the global rank order
/// so row `i` is the `i`-th hit.
pub(crate) async fn resolve_hits(
    reader: &SupertableReader,
    hits: &[SuperfileHit],
    scalar_schema: &SchemaRef,
    output_schema: &SchemaRef,
    projection: Option<&[usize]>,
) -> DfResult<RecordBatch> {
    let projected_schema = match projection {
        Some(indices) => Arc::new(
            output_schema
                .project(indices)
                .map_err(QueryError::internal)?,
        ),
        None => Arc::clone(output_schema),
    };
    if hits.is_empty() {
        return Ok(RecordBatch::new_empty(projected_schema));
    }

    // `score` is the trailing column of `output_schema`; every
    // smaller index is a scalar column.
    let score_idx = scalar_schema.fields().len();
    let requested: Vec<usize> = match projection {
        Some(indices) => indices.to_vec(),
        None => (0..output_schema.fields().len()).collect(),
    };

    // Distinct scalar columns the projection selects, in first-seen
    // order — the only columns we decode.
    let mut needed: Vec<&str> = Vec::new();
    for &p in &requested {
        if p != score_idx {
            let name = scalar_schema.field(p).name().as_str();
            if !needed.contains(&name) {
                needed.push(name);
            }
        }
    }

    let id_column = reader.options().id_column.as_str();
    let resolved = if needed.is_empty() {
        None
    } else if needed == [id_column] {
        // Hit → `_id` translation without touching the file: prefer
        // `hit.stable_id` (inline on MultiCell / hidden IVF), else
        // contiguous-span arithmetic. Falls back to the id-page read
        // only when a hit has neither.
        match resolve_ids_arithmetic(reader, hits) {
            Some(batch) => Some(batch?),
            None => Some(resolve_columns(reader, hits, &needed).await?),
        }
    } else if needed.contains(&id_column) {
        // `_id` + scalars: never Parquet-decode `_id` for identity.
        // MultiCell / hidden hits already carry stable `_id` on the hit;
        // id-ordered files use span arithmetic. Only the non-id columns
        // come from `take_by_local_doc_ids`.
        let other: Vec<&str> = needed
            .iter()
            .copied()
            .filter(|name| *name != id_column)
            .collect();
        // A hit whose `_id` neither the search stamped nor span arithmetic gives (a file whose
        // ids are stored) has it read beside the other columns, not before them.
        let (other_batch, id_batch) = match resolve_ids_arithmetic(reader, hits) {
            Some(ids) => (resolve_columns(reader, hits, &other).await?, ids?),
            None => {
                let mut stamped = hits.to_vec();
                let (other_batch, ()) = try_join(
                    resolve_columns(reader, hits, &other),
                    stamp_stable_ids(reader, &mut stamped),
                )
                .await?;
                let ids = resolve_ids_arithmetic(reader, &stamped).ok_or_else(|| {
                    QueryError::Internal(
                        "resolve_hits: a hit is missing its stable _id after stamping".into(),
                    )
                })??;
                (other_batch, ids)
            }
        };
        let mut fields = vec![id_batch.schema().field(0).as_ref().clone()];
        fields.extend(
            other_batch
                .schema()
                .fields()
                .iter()
                .map(|f| f.as_ref().clone()),
        );
        let mut columns = vec![Arc::clone(id_batch.column(0))];
        columns.extend(other_batch.columns().iter().map(Arc::clone));
        Some(
            RecordBatch::try_new(Arc::new(Schema::new(fields)), columns)
                .map_err(QueryError::internal)?,
        )
    } else {
        Some(resolve_columns(reader, hits, &needed).await?)
    };

    // Assemble output columns in the projection's emit order, each
    // drawn from the decoded scalar batch or the synthesized score. The
    // score array is one float per hit, built the first time a
    // projection asks for it.
    let mut score: Option<ArrayRef> = None;
    let mut columns: Vec<ArrayRef> = Vec::with_capacity(requested.len());
    for &p in &requested {
        if p == score_idx {
            let built = score.get_or_insert_with(|| {
                Arc::new(Float32Array::from_iter_values(hits.iter().map(|h| h.score))) as ArrayRef
            });
            columns.push(Arc::clone(built));
        } else {
            let name = scalar_schema.field(p).name();
            let rb = resolved
                .as_ref()
                .expect("a scalar column is projected => columns resolved");
            let idx = rb.schema().index_of(name).map_err(QueryError::internal)?;
            columns.push(Arc::clone(rb.column(idx)));
        }
    }

    // `try_new_with_options` carries the row count so a projection
    // that selects no columns (e.g. `COUNT(*)`) still reports
    // `hits.len()` rows.
    RecordBatch::try_new_with_options(
        projected_schema,
        columns,
        &RecordBatchOptions::new().with_row_count(Some(hits.len())),
    )
    .map_err(|e| QueryError::internal(e).into())
}

/// Hit → stable-`_id` translation by manifest arithmetic — the
/// no-I/O fast path for the bare (`None`) projection.
///
/// Ids are minted in contiguous spans and the superfile body stores
/// rows in id order, so when a superfile's manifest stats satisfy
/// `id_max - id_min + 1 == n_docs` the stable id of row `local` is
/// exactly `id_min + local`. Returns the single-`_id`-column batch in
/// hit (rank) order, or `None` when any hit's superfile fails the span
/// check (e.g. a multi-span commit gapped the range) — the caller
/// then falls back to the id-page read.
fn resolve_ids_arithmetic(
    reader: &SupertableReader,
    hits: &[SuperfileHit],
) -> Option<DfResult<RecordBatch>> {
    let manifest = reader.manifest();
    // Hit sets are top-k sized, so per-superfile memoization via a
    // linear scan is cheaper than building a map.
    let mut memo: Vec<(SuperfileUri, i128)> = Vec::new();
    let mut ids: Vec<i128> = Vec::with_capacity(hits.len());
    for hit in hits {
        if let Some(id) = hit.stable_id {
            ids.push(id);
            continue;
        }
        let base = match memo.iter().find(|(uri, _)| *uri == hit.superfile) {
            Some((_, base)) => *base,
            None => {
                let entry = manifest
                    .superfiles
                    .iter()
                    .find(|e| e.uri == hit.superfile)?;
                // `None` when the span is gapped (not contiguous single-append),
                // in which case arithmetic id resolution doesn't apply.
                let base = row_id_from_manifest_entry(entry, 0)?;
                memo.push((hit.superfile, base));
                base
            }
        };
        ids.push(base + i128::from(hit.local_doc_id));
    }

    let array = match Decimal128Array::from_iter_values(ids)
        .with_precision_and_scale(DECIMAL128_PRECISION, DECIMAL128_SCALE)
    {
        Ok(a) => a,
        Err(e) => {
            return Some(Err(DataFusionError::from(QueryError::Internal(
                e.to_string(),
            ))));
        }
    };
    let schema = Arc::new(Schema::new(vec![Field::new(
        reader.options().id_column.clone(),
        DataType::Decimal128(DECIMAL128_PRECISION, DECIMAL128_SCALE),
        false,
    )]));
    Some(
        RecordBatch::try_new(schema, vec![Arc::new(array) as ArrayRef])
            .map_err(|e| QueryError::internal(e).into()),
    )
}

/// Fill the `stable_id` of each hit that lacks one, in place, using the
/// cheap, cache-backed resolution path: contiguous-span arithmetic where it
/// applies, else a `_id`-column read routed through `resolve_columns` (and
/// thus `decoded_scalar_cache`), so a warm reader decodes each superfile's
/// `_id` column at most once and later queries hit the cache.
///
/// A hit that already has an id is never read again. Its local may not
/// address a Parquet row: a vector hit in a cell-packed file carries the
/// position in its cell's postings (boundary stubs included), stamped from
/// the inline id region at search time, so reading `_id` at that local would
/// overwrite a right id with another row's.
///
/// This is the resolution `resolve_hits` already uses for an id-only
/// projection. The scored fan-out uses it to stamp its final top-k instead
/// of a per-superfile `take_by_local_doc_ids`, which re-runs a scattered
/// Parquet page read (~one page + decompress per hit) on *every* query and
/// dominates large-k scored latency on real corpora (it is ~free only on a
/// tiny table with few pages, which is why synthetic benches never saw it).
pub(crate) async fn stamp_stable_ids(
    reader: &SupertableReader,
    hits: &mut [SuperfileHit],
) -> DfResult<()> {
    let unstamped = hits.iter().filter(|h| h.stable_id.is_none()).count();
    if unstamped == 0 {
        return Ok(());
    }
    // No hit has an id: resolve the slice as it is. An FTS hit set over
    // cell-packed files arrives this way and can hold every row of the
    // table, so copying it out first would cost a pass over all of them.
    if unstamped == hits.len() {
        let ids = resolve_hit_ids(reader, hits).await?;
        for (hit, id) in hits.iter_mut().zip(ids.values()) {
            hit.stable_id = Some(*id);
        }
        return Ok(());
    }
    // Some hits have one (hybrid fuses stamped vector hits with unstamped
    // FTS hits): resolve only the rest, a set no larger than the fused k.
    let missing: Vec<usize> = (0..hits.len())
        .filter(|&i| hits[i].stable_id.is_none())
        .collect();
    let subset: Vec<SuperfileHit> = missing.iter().map(|&i| hits[i]).collect();
    let ids = resolve_hit_ids(reader, &subset).await?;
    for (&i, id) in missing.iter().zip(ids.values()) {
        hits[i].stable_id = Some(*id);
    }
    Ok(())
}

/// The `_id` of each hit in `hits`, in order: span arithmetic where it
/// applies, else a cache-backed `_id`-column read.
async fn resolve_hit_ids(
    reader: &SupertableReader,
    hits: &[SuperfileHit],
) -> DfResult<Decimal128Array> {
    let id_batch = match resolve_ids_arithmetic(reader, hits) {
        Some(batch) => batch?,
        None => {
            let id_column = reader.options().id_column.clone();
            resolve_columns(reader, hits, &[id_column.as_str()]).await?
        }
    };
    let ids = id_batch
        .column(0)
        .as_any()
        .downcast_ref::<Decimal128Array>()
        .ok_or_else(|| QueryError::Internal("stamp_stable_ids: _id column not Decimal128".into()))?
        .clone();
    Ok(ids)
}

/// Build the engine-native `_id` + `score` batch directly from already-resolved
/// stable ids and per-hit scores — the same two-column shape `resolve_hits_named`
/// returns for a `None` projection, but synthesized without opening any
/// superfile. Used by the hidden-index id-only fast path, which holds the
/// stable `_id` after the remap's id-resolution step and so needs neither the
/// user-superfile lookup nor a data-page read. `ids` and `scores` are parallel
/// and already in global rank order.
pub(crate) fn id_score_batch(
    reader: &SupertableReader,
    ids: &[i128],
    scores: &[f32],
) -> DfResult<RecordBatch> {
    let id_array = Decimal128Array::from_iter_values(ids.iter().copied())
        .with_precision_and_scale(DECIMAL128_PRECISION, DECIMAL128_SCALE)
        .map_err(QueryError::internal)?;
    let score_array = Float32Array::from_iter_values(scores.iter().copied());
    let schema = Arc::new(Schema::new(vec![
        Field::new(
            reader.options().id_column.clone(),
            DataType::Decimal128(DECIMAL128_PRECISION, DECIMAL128_SCALE),
            false,
        ),
        Field::new(SCORE_COLUMN, DataType::Float32, false),
    ]));
    RecordBatch::try_new(
        schema,
        vec![
            Arc::new(id_array) as ArrayRef,
            Arc::new(score_array) as ArrayRef,
        ],
    )
    .map_err(|e| QueryError::internal(e).into())
}

/// One superfile of [`resolve_columns`] once its reader is open: its rows
/// taken already (a lazy reader, dropped since), or a resident reader whose
/// rows are decoded with the others in one pool job.
enum Resolved {
    Taken(usize, RecordBatch),
    Resident(usize, Arc<SuperfileReader>, Option<FileSchemaMap>),
}

/// Read `names` (scalar columns) at the `hits`' `(superfile,
/// local_doc_id)` rows and return them in global rank order.
///
/// Hits are grouped by superfile for one column-projected
/// [`take_by_local_doc_ids`] per superfile; the per-superfile batches are
/// concatenated and a single `take` restores rank order. Caller
/// guarantees `hits` and `names` are both non-empty.
///
/// [`take_by_local_doc_ids`]: crate::superfile::SuperfileReader::take_by_local_doc_ids
async fn resolve_columns(
    reader: &SupertableReader,
    hits: &[SuperfileHit],
    names: &[&str],
) -> DfResult<RecordBatch> {
    // Group local_doc_ids by superfile, preserving first-seen superfile
    // order and recording where each global hit lands.
    let mut seg_order: Vec<SuperfileUri> = Vec::new();
    let mut seg_locals: Vec<Vec<u32>> = Vec::new();
    let mut placement: Vec<(usize, usize)> = Vec::with_capacity(hits.len());
    // An unranked match can hold millions of hits across thousands of
    // superfiles, so a superfile's slot is looked up, not searched for.
    let mut seg_index: HashMap<SuperfileUri, usize> = HashMap::new();
    let mut last = None;
    for hit in hits {
        let seg_idx = match last {
            // Hits often come a superfile at a time, and then need no lookup.
            Some((superfile, seg_idx)) if superfile == hit.superfile => seg_idx,
            _ => *seg_index.entry(hit.superfile).or_insert_with(|| {
                seg_order.push(hit.superfile);
                seg_locals.push(Vec::new());
                seg_order.len() - 1
            }),
        };
        last = Some((hit.superfile, seg_idx));
        let row = seg_locals[seg_idx].len();
        seg_locals[seg_idx].push(hit.local_doc_id);
        placement.push((seg_idx, row));
    }

    // Open every distinct superfile reader concurrently on the tokio
    // runtime — these are async I/O (in-memory cache lookups /
    // disk-cache cold fetches), so overlapping them is the right
    // model and they cost ~microseconds when warm.
    let manifest = reader.manifest();
    let out_schema = hit_schema(reader, names)?;
    let decoded_cache = reader.decoded_scalar_cache();
    let schema_id = manifest.table_schema().schema_id();
    let mut slots: Vec<Option<RecordBatch>> = vec![None; seg_order.len()];
    let mut misses = Vec::new();
    for (index, (&uri, locals)) in seg_order.iter().zip(&seg_locals).enumerate() {
        if let Some(batch) = decoded_cache.get(uri, schema_id, locals, names) {
            slots[index] = Some(batch);
        } else {
            misses.push((index, uri));
        }
    }

    // Opened as the search that found the hits opened: by ranges alone on a
    // table the cache cannot hold, so resolving a hit's columns never starts
    // a whole-file download the search itself declined.
    let intent = reader.open_intent();
    // Each superfile opens, takes its hit rows and drops its reader in one
    // task, at most `superfiles_in_flight` at once: a ranked result touches
    // a few superfiles, but an unranked match can touch every superfile of
    // the table, and a lazy reader holds its parsed footer and page index,
    // several MB of heap, for as long as it is held.
    //
    //   - **Resident readers** (in-memory tier / freshly written):
    //     `take_by_local_doc_ids` is a CPU-bound Parquet page decode over
    //     already-resident bytes, so it runs on `options.reader_pool`
    //     (rayon), bridged back so no tokio worker blocks under it.
    //   - **Lazy readers** stream only projected hit rows through their
    //     existing `LazyByteSource`. That preserves the disk cache's block
    //     layer: cold misses range-fetch, repeated warm reads hit local
    //     blocks, and the file is never materialized.
    //
    // A file whose columns match the table's reads by name; any other reads
    // through its map: the table's columns are projected under the file's
    // names and reshaped to the table's.
    let in_flight = manifest.options.superfiles_in_flight.max(1);
    let manifest_arc = Arc::clone(reader.manifest());
    let names_owned: Arc<Vec<String>> = Arc::new(names.iter().map(|s| (*s).to_string()).collect());
    // Collected before the join: the futures do no work until polled, and a
    // lazy iterator held across the join's awaits trips rustc's "`FnOnce` is
    // not general enough" in the callers' streams. Each unit is spawned when
    // the join first polls it, so at most `in_flight` exist at once, and on a
    // task of its own: polled inside the join they would all decode on one
    // thread.
    let units: Vec<_> = misses
        .into_iter()
        .map(|(index, uri)| {
            let manifest = Arc::clone(&manifest_arc);
            let names = Arc::clone(&names_owned);
            let locals = seg_locals[index].clone();
            let out_schema = Arc::clone(&out_schema);
            async move {
                let entry = manifest
                    .lookup_superfile_entry(uri)
                    .await
                    .map_err(QueryError::ManifestLoad)?
                    .ok_or_else(|| {
                        QueryError::Internal(format!(
                            "resolve_hits: superfile {uri:?} missing from manifest"
                        ))
                    })?;
                let options = &manifest.options;
                let (rd, _) = superfile_rows_tiered(
                    &options.store,
                    options.disk_cache.as_ref(),
                    options.storage.as_ref(),
                    &entry.uri,
                    &entry.storage_path(),
                    entry.subsection_offsets.as_ref(),
                    intent,
                )
                .await
                .map_err(QueryError::store)?;
                let adapter = file_adapter(&manifest, &rd);
                if rd.can_take_by_local_doc_ids() {
                    // Resident: decoded below with the other resident
                    // files, in one pool job.
                    return Ok::<_, DataFusionError>(Resolved::Resident(index, rd, adapter));
                }
                // A lazy take fetches here and decodes on the reader pool.
                let name_refs: Vec<&str> = names.iter().map(String::as_str).collect();
                let batch = take_lazy_file(
                    &rd,
                    &locals,
                    &name_refs,
                    &adapter,
                    &out_schema,
                    &manifest.options.reader_pool,
                    &manifest.options.connection_memory_budget,
                )
                .await?;
                Ok(Resolved::Taken(index, batch))
            }
        })
        .collect();
    let mut resident: Vec<(usize, Arc<SuperfileReader>, Vec<u32>, Option<FileSchemaMap>)> =
        Vec::new();
    let mut done: Vec<(usize, RecordBatch)> = Vec::new();
    for unit in try_join_bounded(units, in_flight).await? {
        match unit {
            Resolved::Taken(i, batch) => done.push((i, batch)),
            Resolved::Resident(i, rd, adapter) => {
                resident.push((i, rd, seg_locals[i].clone(), adapter))
            }
        }
    }
    if !resident.is_empty() {
        // Owned inputs so the rayon closure is `'static`.
        let owned_names: Vec<String> = names.iter().map(|s| (*s).to_string()).collect();
        let out_schema = Arc::clone(&out_schema);
        let decoded: Vec<((usize, RecordBatch), u64)> = run_on_pool(
            Some(&manifest.options.reader_pool),
            "resolve decode",
            move || {
                let name_refs: Vec<&str> = owned_names.iter().map(String::as_str).collect();
                resident
                    .into_par_iter()
                    .map(|(i, sf, locals, adapter)| {
                        let (batch, ns) = timed_section(|| {
                            take_resident_file(&sf, &locals, &name_refs, &adapter, &out_schema)
                        });
                        batch.map(|batch| ((i, batch), ns))
                    })
                    .collect::<Result<Vec<_>, _>>()
            },
        )
        .await
        .map_err(QueryError::internal)?
        .map_err(|e| DataFusionError::from(QueryError::from(e)))?;
        if let Some(stats) = &reader.op_stats {
            stats.add_kernel_cpu_ns(decoded.iter().map(|(_, ns)| *ns).sum());
        }
        done.extend(decoded.into_iter().map(|(item, _)| item));
    }
    for (i, batch) in done {
        decoded_cache.insert(
            seg_order[i],
            schema_id,
            &seg_locals[i],
            names,
            batch.clone(),
        );
        slots[i] = Some(batch);
    }
    let per_superfile: Vec<RecordBatch> = slots
        .into_iter()
        .map(|s| s.expect("invariant: every superfile resolved by exactly one wave"))
        .collect();
    // Assemble directly into global rank order. `interleave_record_batch`
    // gathers from the per-superfile arrays in one pass; the old
    // concatenate-then-take path allocated and copied every projected column
    // twice before producing the same top-k-sized output.
    // Every hit row was decoded from stored columns (cache hits included:
    // the decoded-scalar cache is per reader generation, so a served batch
    // is still this query's planned materialization).
    if let Some(stats) = &reader.op_stats {
        stats.add_rows_materialized(hits.len() as u64);
    }
    let batches: Vec<&RecordBatch> = per_superfile.iter().collect();
    interleave_record_batch(&batches, &placement)
        .map_err(|error| QueryError::internal(error).into())
}

/// The map from a file's own column names to the table's, when the file
/// was written under different ones (before a rename); `None` when the
/// file's columns are the table's and reads need no translation.
pub(crate) fn file_adapter(
    manifest: &ManifestSnapshot,
    rd: &SuperfileReader,
) -> Option<FileSchemaMap> {
    let map = FileSchemaMap::new(
        &manifest.table_schema(),
        &manifest.options.id_column,
        &PhysicalSchema::of_reader(rd, &manifest.options.legacy_names()),
    );
    (!map.is_identity()).then_some(map)
}

/// `names` at `locals` of one resident superfile, under the table's
/// column names: a CPU-bound Parquet page decode over resident bytes, so
/// callers run it on the reader pool.
fn take_resident_file(
    rd: &SuperfileReader,
    locals: &[u32],
    names: &[&str],
    adapter: &Option<FileSchemaMap>,
    out_schema: &SchemaRef,
) -> Result<RecordBatch, ReadError> {
    match adapter {
        None => rd.take_by_local_doc_ids(locals, names),
        Some(map) => {
            let physical = map.stored_names(names);
            let read = rd.take_by_local_doc_ids(locals, &physical)?;
            map.adapt(&read, out_schema)
                .map_err(|e| ReadError::Columnar(e.to_string()))
        }
    }
}

/// `names` at `locals` of one lazily opened superfile, streamed through
/// its byte source so the disk cache's block layer serves repeated reads.
async fn take_lazy_file(
    rd: &SuperfileReader,
    locals: &[u32],
    names: &[&str],
    adapter: &Option<FileSchemaMap>,
    out_schema: &SchemaRef,
    pool: &ThreadPool,
    budget: &Arc<ConnectionMemoryBudget>,
) -> DfResult<RecordBatch> {
    match adapter {
        None => take_rows_byte_source(rd, locals, names, Some(pool), Some(budget)).await,
        Some(map) => {
            let physical = map.stored_names(names);
            let read =
                take_rows_byte_source(rd, locals, &physical, Some(pool), Some(budget)).await?;
            map.adapt(&read, out_schema)
                .map_err(|e| DataFusionError::Execution(e.to_string()))
        }
    }
}

/// `names` at `locals` of one superfile, for a caller that wants the rows
/// of each superfile as its own batch rather than a global hit set: the
/// resident decode goes to the reader pool, a lazy reader streams, and the
/// decode is counted as kernel CPU like [`resolve_hits`]'s. The batch
/// carries `out_schema`, [`hit_output_schema`] for `names`.
pub(crate) async fn take_file_columns(
    manifest: &ManifestSnapshot,
    rd: &Arc<SuperfileReader>,
    locals: Vec<u32>,
    names: &[&str],
    out_schema: &SchemaRef,
    op_stats: &Option<Arc<OpStatsCollector>>,
) -> DfResult<RecordBatch> {
    let adapter = file_adapter(manifest, rd);
    if !rd.can_take_by_local_doc_ids() {
        return take_lazy_file(
            rd,
            &locals,
            names,
            &adapter,
            out_schema,
            &manifest.options.reader_pool,
            &manifest.options.connection_memory_budget,
        )
        .await;
    }
    let owned_names: Vec<String> = names.iter().map(|s| (*s).to_string()).collect();
    let out_schema = Arc::clone(out_schema);
    let rd = Arc::clone(rd);
    let (batch, ns) = run_on_pool(
        Some(&manifest.options.reader_pool),
        "file columns decode",
        move || {
            let name_refs: Vec<&str> = owned_names.iter().map(String::as_str).collect();
            timed_section(|| take_resident_file(&rd, &locals, &name_refs, &adapter, &out_schema))
        },
    )
    .await
    .map_err(QueryError::internal)?;
    if let Some(stats) = op_stats {
        stats.add_kernel_cpu_ns(ns);
    }
    batch.map_err(|e| QueryError::from(e).into())
}

/// `names` of every row of row group `row_group` of one superfile, in file
/// order, under the table's column names: [`take_file_columns`] for a scan
/// reading whole row groups. Each column is decoded once, with no list of
/// the rows to sort and no copy to put them in its order, which a take of
/// every row would pay. The resident decode goes to the reader pool and is
/// counted as kernel CPU; a lazy reader streams.
///
/// `out_schema` types the batch, field for field with `names`, where the
/// file's columns need adapting. A string or binary column it types as a
/// view decodes straight into views, so a scan that works on views copies
/// no value to make them; the file's own types serve every other column.
pub(crate) async fn read_file_row_group(
    manifest: &ManifestSnapshot,
    rd: &Arc<SuperfileReader>,
    row_group: usize,
    names: &[&str],
    out_schema: &SchemaRef,
    op_stats: &Option<Arc<OpStatsCollector>>,
) -> DfResult<RecordBatch> {
    let adapter = file_adapter(manifest, rd);
    let stored = |names: &[&str]| -> Vec<String> {
        match &adapter {
            Some(map) => map
                .stored_names(names)
                .into_iter()
                .map(str::to_owned)
                .collect(),
            None => names.iter().map(|name| (*name).to_owned()).collect(),
        }
    };
    let physical = stored(names);
    let viewed: Vec<&str> = names
        .iter()
        .zip(out_schema.fields())
        .filter(|(_, field)| matches!(field.data_type(), DataType::Utf8View | DataType::BinaryView))
        .map(|(name, _)| *name)
        .collect();
    let views = stored(&viewed);
    let read = if rd.can_take_by_local_doc_ids() {
        let rd = Arc::clone(rd);
        let (read, ns) = run_on_pool(
            Some(&manifest.options.reader_pool),
            "row group decode",
            move || {
                let refs: Vec<&str> = physical.iter().map(String::as_str).collect();
                let views: Vec<&str> = views.iter().map(String::as_str).collect();
                timed_section(|| rd.read_row_group(row_group, &refs, &views))
            },
        )
        .await
        .map_err(QueryError::internal)?;
        if let Some(stats) = op_stats {
            stats.add_kernel_cpu_ns(ns);
        }
        read.map_err(QueryError::from)?
    } else {
        let refs: Vec<&str> = physical.iter().map(String::as_str).collect();
        let views: Vec<&str> = views.iter().map(String::as_str).collect();
        read_row_group_byte_source(rd, row_group, &refs, &views).await?
    };
    match adapter {
        None => Ok(read),
        Some(map) => map
            .adapt(&read, out_schema)
            .map_err(|e| DataFusionError::Execution(e.to_string())),
    }
}

/// [`SuperfileReader::read_row_group`] for a lazily opened superfile,
/// streamed through its byte source so the disk cache's block layer serves
/// repeated reads. Reading whole row groups needs no page index.
async fn read_row_group_byte_source(
    reader: &SuperfileReader,
    row_group: usize,
    names: &[&str],
    views: &[&str],
) -> DfResult<RecordBatch> {
    reader.decoding_rows();
    let input = ByteSourceAsyncReader {
        source: Source::Lazy(reader.byte_source()),
        metadata: reader.parquet_metadata(),
        prefetched: Vec::new(),
    };
    let options = if views.is_empty() {
        ArrowReaderOptions::new()
    } else {
        view_read_options(reader.schema(), views)
    };
    let builder = ParquetRecordBatchStreamBuilder::new_with_options(input, options)
        .await
        .map_err(QueryError::store)?;
    let (builder, rows) = whole_row_group(builder, row_group, names).map_err(QueryError::from)?;
    let stream = builder.build().map_err(QueryError::store)?;
    let read_schema = stream.schema().clone();
    let batches: Vec<RecordBatch> = stream.try_collect().await.map_err(QueryError::store)?;
    in_projection_order(&read_schema, batches, names, rows).map_err(|e| QueryError::from(e).into())
}

/// Parquet async reader backed by the `SuperfileReader`'s existing byte source.
/// For disk-cache readers this preserves the block-cache layer instead of
/// bypassing it with a new object-store handle on every scalar projection.
/// The fields a hit batch carries for `names`, in that order: the table's
/// stored columns, which is the shape every adapted file reads into.
pub(crate) fn hit_output_schema(stored: &Schema, names: &[&str]) -> DfResult<SchemaRef> {
    fields_named(stored, names, |name| stored.index_of(name).ok())
}

/// [`hit_output_schema`] of the table `reader` reads, each name found
/// without a walk over the table's columns.
fn hit_schema(reader: &SupertableReader, names: &[&str]) -> DfResult<SchemaRef> {
    let schemas = reader.sql_schemas();
    fields_named(&reader.manifest().stored_schema(), names, |name| {
        schemas.scan_column(name)
    })
}

/// The fields of `stored` that `names` name, in that order; `index_of` finds
/// a name in it.
fn fields_named(
    stored: &Schema,
    names: &[&str],
    index_of: impl Fn(&str) -> Option<usize>,
) -> DfResult<SchemaRef> {
    let fields = names
        .iter()
        .map(|name| {
            index_of(name)
                .map(|at| Arc::clone(&stored.fields()[at]))
                .ok_or_else(|| DataFusionError::Execution(format!("unknown column {name}")))
        })
        .collect::<DfResult<Vec<_>>>()?;
    Ok(Arc::new(Schema::new(fields)))
}

struct ByteSourceAsyncReader {
    source: Source,
    metadata: Arc<ParquetMetaData>,
    /// Spans fetched ahead of the decode, ascending and disjoint: a read
    /// inside one is served from it (see [`take_prefetch_spans`]).
    prefetched: Vec<(Range<u64>, Bytes)>,
}

impl ByteSourceAsyncReader {
    /// `range` from a prefetched span that holds it whole.
    fn prefetched(&self, range: &Range<u64>) -> Option<Bytes> {
        prefetched_slice(&self.prefetched, range)
    }
}

/// `range` from the one of `spans` (ascending, disjoint) that holds it whole.
fn prefetched_slice(spans: &[(Range<u64>, Bytes)], range: &Range<u64>) -> Option<Bytes> {
    let at = spans.partition_point(|(span, _)| span.end <= range.start);
    let (span, bytes) = spans.get(at)?;
    (span.start <= range.start && range.end <= span.end).then(|| {
        bytes.slice((range.start - span.start) as usize..(range.end - span.start) as usize)
    })
}

/// A take's prefetched spans as a file the synchronous Parquet reader can
/// decode from, off the async runtime. A read outside them is an error, and
/// the take then decodes through its byte source instead.
struct PrefetchedChunks {
    len: u64,
    spans: Vec<(Range<u64>, Bytes)>,
}

impl Length for PrefetchedChunks {
    fn len(&self) -> u64 {
        self.len
    }
}

impl ChunkReader for PrefetchedChunks {
    type T = Reader<Bytes>;

    fn get_read(&self, start: u64) -> ParquetResult<Self::T> {
        let at = self.spans.partition_point(|(span, _)| span.end <= start);
        match self.spans.get(at) {
            Some((span, bytes)) if span.start <= start => {
                Ok(bytes.slice((start - span.start) as usize..).reader())
            }
            _ => Err(ParquetError::General(format!(
                "byte {start} is not prefetched"
            ))),
        }
    }

    fn get_bytes(&self, start: u64, length: usize) -> ParquetResult<Bytes> {
        prefetched_slice(&self.spans, &(start..start + length as u64)).ok_or_else(|| {
            ParquetError::General(format!("bytes {start}+{length} are not prefetched"))
        })
    }
}

/// Most bytes a take fetches ahead for one superfile; past this it streams
/// row group by row group as before.
const TAKE_PREFETCH_MAX_BYTES: u64 = 64 * 1024 * 1024;
/// Spans of one superfile's take prefetch in flight at once. A top-k whose hits sit in one file
/// reads a page or two per hit, a hundred and more spans: under a cap of 16 they went out in seven
/// waves, each a round trip to the store, most of a cold top-k's row fetch. At this cap such a take
/// is one wave; the process-wide [`TAKE_PREFETCH_READS_IN_FLIGHT`] still bounds every take at once.
const TAKE_PREFETCH_CONCURRENCY: usize = 128;
/// Take prefetch reads in flight at once across the process, shared by every
/// query. On 100B rows a 4M-row take ran as fast under 1024 as with no cap,
/// and 1.7x slower under 256; eight takes at once under 1024 saw no timeouts.
const TAKE_PREFETCH_READS_IN_FLIGHT: usize = 1024;
/// The share of the host's memory every take's prefetch together may hold.
const TAKE_PREFETCH_MEMORY_SHARE: u64 = 16;

/// Prefetched bytes every take in the process holds at once, in KiB: a share
/// of the host's memory, never less than one take's
/// [`TAKE_PREFETCH_MAX_BYTES`]. A take waits for room, and holds it until
/// its decode is done. The ceiling for a connection whose budget has no
/// limit, as the scan's read-ahead has its per-scan cap.
fn take_prefetch_budget() -> &'static Semaphore {
    static BUDGET: OnceLock<Semaphore> = OnceLock::new();
    BUDGET.get_or_init(|| {
        let bytes = total_memory_bytes()
            .map_or(TAKE_PREFETCH_MAX_BYTES, |total| {
                total / TAKE_PREFETCH_MEMORY_SHARE
            })
            .max(TAKE_PREFETCH_MAX_BYTES);
        Semaphore::new((bytes / 1024) as usize)
    })
}

/// The process's [`TAKE_PREFETCH_READS_IN_FLIGHT`] permits. A take holds one
/// for each read it can have in flight, while it fetches.
fn take_prefetch_reads() -> &'static Semaphore {
    static READS: OnceLock<Semaphore> = OnceLock::new();
    READS.get_or_init(|| Semaphore::new(TAKE_PREFETCH_READS_IN_FLIGHT))
}

/// What a take fetches ahead, and what its decode needs from the same walk.
#[derive(Clone)]
struct TakePrefetch {
    /// The bytes to fetch, merged.
    spans: Vec<Range<u64>>,
    /// The row groups with a hit, in file order.
    row_groups: Vec<usize>,
    /// The take's rows numbered as if only `row_groups` were in the file.
    rows: Vec<u32>,
    /// Whether `spans` hold every page of every row group in `row_groups`.
    whole: bool,
}

/// The column chunks of the `roots` columns (top-level, as the Arrow
/// schema numbers them) in every row group `sorted` (ascending, distinct
/// rows) falls in, merged where at most `gap` bytes apart: the bytes a take's decode reads,
/// so they can be fetched at once instead of one row group after another. A
/// nested root contributes every leaf under it. `None` when they come to
/// more than `max_bytes` ([`TAKE_PREFETCH_MAX_BYTES`]) or a root is not in
/// the file.
fn take_prefetch_spans(
    metadata: &ParquetMetaData,
    sorted: &[u32],
    roots: &[usize],
    max_bytes: u64,
    gap: u64,
) -> Option<TakePrefetch> {
    let descr = metadata.file_metadata().schema_descr();
    if roots
        .iter()
        .any(|&r| r >= descr.root_schema().get_fields().len())
    {
        return None;
    }
    // Chunks are per Parquet leaf, so a struct before a projected column
    // shifts its chunk past its Arrow index.
    let columns: Vec<usize> = (0..descr.num_columns())
        .filter(|&leaf| roots.contains(&descr.get_column_root_idx(leaf)))
        .collect();
    let mut spans: Vec<Range<u64>> = Vec::new();
    let mut row_groups = Vec::new();
    let mut rows = Vec::with_capacity(sorted.len());
    let mut whole = true;
    let (mut first_row, mut kept_rows, mut next) = (0u64, 0u64, 0usize);
    for (index, rg) in metadata.row_groups().iter().enumerate() {
        let end_row = first_row + rg.num_rows() as u64;
        let before = next;
        while next < sorted.len() && u64::from(sorted[next]) < end_row {
            // At most the row's own number, so it fits in a u32.
            rows.push((kept_rows + u64::from(sorted[next]) - first_row) as u32);
            next += 1;
        }
        if next > before {
            for &c in &columns {
                whole &= hit_pages(
                    metadata,
                    index,
                    c,
                    first_row,
                    end_row,
                    &sorted[before..next],
                    &mut spans,
                );
            }
            row_groups.push(index);
            kept_rows += end_row - first_row;
        }
        first_row = end_row;
    }
    let merged = merged_within(&spans, gap);
    let bytes: u64 = merged.iter().map(|r| r.end - r.start).sum();
    (bytes <= max_bytes).then_some(TakePrefetch {
        spans: merged,
        row_groups,
        rows,
        whole,
    })
}

/// The bytes of leaf column `c` in row group `index` (rows `first_row` to
/// `end_row`) that a decode of rows `hits` reads, pushed onto `spans`. With
/// the page index loaded the decode skips pages without a hit, so that is
/// each page holding one, plus the dictionary page; without it, the chunk.
/// Whether that is every page of the chunk.
fn hit_pages(
    metadata: &ParquetMetaData,
    index: usize,
    c: usize,
    first_row: u64,
    end_row: u64,
    hits: &[u32],
    spans: &mut Vec<Range<u64>>,
) -> bool {
    let (offset, len) = metadata.row_group(index).column(c).byte_range();
    let pages = metadata
        .page_index()
        .and_then(|pages| pages.page_locations(index, c))
        .filter(|pages| !pages.is_empty());
    let Some(pages) = pages else {
        spans.push(offset..offset + len);
        return true;
    };
    let first_page = pages[0].offset as u64;
    if first_page > offset {
        spans.push(offset..first_page);
    }
    let (mut hit, mut every) = (0, true);
    for (i, page) in pages.iter().enumerate() {
        let start_row = first_row + page.first_row_index as u64;
        let page_end_row = pages
            .get(i + 1)
            .map_or(end_row, |next| first_row + next.first_row_index as u64);
        while hit < hits.len() && u64::from(hits[hit]) < start_row {
            hit += 1;
        }
        if hit < hits.len() && u64::from(hits[hit]) < page_end_row {
            let start = page.offset as u64;
            spans.push(start..start + page.compressed_page_size as u64);
        } else {
            every = false;
        }
    }
    every
}

impl AsyncFileReader for ByteSourceAsyncReader {
    fn get_bytes(&mut self, range: Range<u64>) -> BoxFuture<'_, ParquetResult<Bytes>> {
        if let Some(bytes) = self.prefetched(&range) {
            return async move { Ok(bytes) }.boxed();
        }
        // `range_async` resolves mmap/block-resident ranges synchronously
        // via `try_get_range_sync` (a slice of a mapping, or a small block
        // file range read with one `pread` on this thread), and only
        // `await`s a real fetch on a cold miss — the same fast path the FTS
        // reader's posting fetches ride.
        let source = self.source.clone();
        let range = range.start as usize..range.end as usize;
        async move {
            source
                .range_async(range)
                .await
                .map_err(|error| ParquetError::External(Box::new(error)))
        }
        .boxed()
    }

    fn get_byte_ranges(
        &mut self,
        ranges: Vec<Range<u64>>,
    ) -> BoxFuture<'_, ParquetResult<Vec<Bytes>>> {
        // Each range the prefetch holds is served from it; only the rest go
        // to the source. `get_ranges_parallel_async` serves each resident one
        // synchronously and batches the cold misses into one `try_join_all`,
        // returning bytes in input order.
        let mut out: Vec<Option<Bytes>> = ranges.iter().map(|r| self.prefetched(r)).collect();
        let missing: Vec<usize> = (0..out.len()).filter(|&i| out[i].is_none()).collect();
        if missing.is_empty() {
            return async move { Ok(out.into_iter().flatten().collect()) }.boxed();
        }
        let source = self.source.clone();
        let wanted: Vec<Range<usize>> = missing
            .iter()
            .map(|&i| ranges[i].start as usize..ranges[i].end as usize)
            .collect();
        async move {
            let fetched = source
                .get_ranges_parallel_async(&wanted)
                .await
                .map_err(|error| ParquetError::External(Box::new(error)))?;
            for (i, bytes) in missing.into_iter().zip(fetched) {
                out[i] = Some(bytes);
            }
            Ok(out.into_iter().flatten().collect())
        }
        .boxed()
    }

    fn get_metadata<'a>(
        &'a mut self,
        _options: Option<&'a ArrowReaderOptions>,
    ) -> BoxFuture<'a, ParquetResult<Arc<ParquetMetaData>>> {
        let metadata = Arc::clone(&self.metadata);
        async move { Ok(metadata) }.boxed()
    }
}

/// Stream projected rows through a reader's cache-aware byte source.
///
/// Deliberately reports NO planned ranges: whether a take streams page
/// ranges (lazy reader) or decodes resident bytes in place (promoted
/// reader) is reader-cache state, so counting the streamed ranges would
/// make the priced counter cache-dependent. The invariant materialization
/// signals are `rows_materialized` and the decode CPU brackets.
pub(crate) async fn take_rows_byte_source(
    reader: &SuperfileReader,
    local_doc_ids: &[u32],
    names: &[&str],
    pool: Option<&ThreadPool>,
    budget: Option<&Arc<ConnectionMemoryBudget>>,
) -> DfResult<RecordBatch> {
    // The bare `_id` projection of a few rows comes from the packed sidecar's
    // blocks when the superfile carries one: a couple of kilobytes a block,
    // no page index. A read of enough rows takes the sidecar whole instead,
    // through the path below. A sidecar that cannot be read leaves the rows
    // to the Parquet column, which holds the same ids.
    if let [name] = names
        && *name == reader.id_column()
        && !reader.id_sidecar_serves(local_doc_ids, name)
    {
        match reader
            .ids_from_sidecar_blocks(local_doc_ids, EXACT_MERGE_GAP_BYTES)
            .await
        {
            Ok(Some(ids)) => {
                let field = reader
                    .schema()
                    .field_with_name(name)
                    .map_err(QueryError::internal)?
                    .clone();
                return RecordBatch::try_new(Arc::new(Schema::new(vec![field])), vec![ids])
                    .map_err(|e| QueryError::internal(e).into());
            }
            Ok(None) => {}
            Err(error) => {
                warn!(%error, "reading _id from Parquet, the id sidecar blocks did not serve");
            }
        }
    }
    reader.decoding_rows();
    let metadata = reader
        .parquet_metadata_with_page_index()
        .await
        .map_err(QueryError::from)?;
    let source = Source::Lazy(reader.byte_source());
    if let Some(batch) =
        take_with_constant_chunks(reader, &metadata, local_doc_ids, names, pool, budget).await?
    {
        return Ok(batch);
    }
    // Fetch the take's column chunks at once rather than letting the decode
    // fetch them a row group at a time: a hit set spread over hundreds of
    // row groups otherwise costs that many round trips one after another.
    let mut sorted = local_doc_ids.to_vec();
    sorted.sort_unstable();
    sorted.dedup();
    let roots: Vec<usize> = names
        .iter()
        .filter_map(|name| reader.schema().index_of(name).ok())
        .collect();
    let prefetch = take_prefetch_spans(
        &metadata,
        &sorted,
        &roots,
        TAKE_PREFETCH_MAX_BYTES,
        EXACT_MERGE_GAP_BYTES,
    );
    take_prefetched(
        reader,
        source,
        metadata,
        prefetch,
        local_doc_ids,
        names,
        pool,
        budget,
    )
    .await
}

/// Per row group, whether every row of `name` holds one value the footer
/// records exactly (min == max, both exact, no nulls), with the row groups'
/// minimums. `None` for a float, nested or dictionary column or unreadable
/// statistics: Parquet's converter reads a dictionary's statistics as its
/// values' without the checks [`decimal_statistics_fit`] makes, and their
/// minimums would not have the column's type anyway.
fn constant_row_groups(
    metadata: &ParquetMetaData,
    schema: &Schema,
    name: &str,
) -> Option<(ArrayRef, Vec<bool>)> {
    let field = schema.field_with_name(name).ok()?;
    if field.data_type().is_floating()
        || field.data_type().is_nested()
        || matches!(field.data_type(), DataType::Dictionary(..))
    {
        return None;
    }
    let converter =
        StatisticsConverter::try_new(name, schema, metadata.file_metadata().schema_descr()).ok()?;
    let column = converter.parquet_column_index()?;
    let row_groups = metadata.row_groups();
    if !decimal_statistics_fit(field.data_type(), row_groups, column) {
        return None;
    }
    let mins = converter.row_group_mins(row_groups.iter()).ok()?;
    let maxes = converter.row_group_maxes(row_groups.iter()).ok()?;
    if mins.data_type() != field.data_type() {
        return None;
    }
    let constant = row_groups
        .iter()
        .enumerate()
        .map(|(i, rg)| {
            rg.column(column).statistics().is_some_and(|s| {
                s.null_count_opt() == Some(0) && s.min_is_exact() && s.max_is_exact()
            }) && mins.is_valid(i)
                && maxes.is_valid(i)
                && matches!(
                    (ScalarValue::try_from_array(&mins, i), ScalarValue::try_from_array(&maxes, i)),
                    (Ok(min), Ok(max)) if min == max
                )
        })
        .collect();
    Some((mins, constant))
}

/// Whether every byte-array minimum and maximum of decimal `column` is
/// 1 to the decimal's width in bytes long. Parquet's statistics converter
/// panics on any other length (it indexes the first byte and asserts the
/// width), and a footer that holds one still parses and decodes. `true` for
/// a column that is not a decimal.
fn decimal_statistics_fit(
    data_type: &DataType,
    row_groups: &[RowGroupMetaData],
    column: usize,
) -> bool {
    let width = match data_type {
        DataType::Decimal32(..)
        | DataType::Decimal64(..)
        | DataType::Decimal128(..)
        | DataType::Decimal256(..) => data_type.primitive_width().unwrap_or(0),
        _ => return true,
    };
    row_groups
        .iter()
        .all(|rg| match rg.column(column).statistics() {
            Some(
                s @ (ParquetStatistics::ByteArray(_) | ParquetStatistics::FixedLenByteArray(_)),
            ) => [s.min_bytes_opt(), s.max_bytes_opt()]
                .into_iter()
                .flatten()
                .all(|b| (1..=width).contains(&b.len())),
            _ => true,
        })
}

/// Whether `rg` is a row group the column of `constant` holds one value in.
fn constant_in(constant: &Option<(ArrayRef, Vec<bool>)>, rg: usize) -> bool {
    constant
        .as_ref()
        .is_some_and(|(_, flags)| flags.get(rg).copied().unwrap_or(false))
}

/// A take where some projected column is constant in some of the hit row
/// groups: those rows come from the footer, and each column reads only its
/// other rows. A filtered take over hour-long superfiles otherwise spends
/// one small GET per row group on a column (such as `time`) whose value the
/// footer already holds. Columns reading the same rows read them in one
/// take, so their ranges coalesce as in a take without constants. `None`
/// when no column has such a row group.
async fn take_with_constant_chunks(
    reader: &SuperfileReader,
    metadata: &Arc<ParquetMetaData>,
    local_doc_ids: &[u32],
    names: &[&str],
    pool: Option<&ThreadPool>,
    budget: Option<&Arc<ConnectionMemoryBudget>>,
) -> DfResult<Option<RecordBatch>> {
    let schema = reader.schema();
    let starts: Vec<u64> = metadata
        .row_groups()
        .iter()
        .scan(0u64, |next, rg| {
            let start = *next;
            *next += rg.num_rows() as u64;
            Some(start)
        })
        .collect();
    let n_rows = metadata.file_metadata().num_rows().max(0) as u64;
    if starts.is_empty() || local_doc_ids.iter().any(|&d| u64::from(d) >= n_rows) {
        return Ok(None);
    }
    let doc_rgs: Vec<usize> = local_doc_ids
        .iter()
        .map(|&d| {
            starts
                .partition_point(|&s| s <= u64::from(d))
                .saturating_sub(1)
        })
        .collect();
    let constants: Vec<Option<(ArrayRef, Vec<bool>)>> = names
        .iter()
        .map(|name| constant_row_groups(metadata, schema, name))
        .collect();
    if !constants
        .iter()
        .any(|c| doc_rgs.iter().any(|&rg| constant_in(c, rg)))
    {
        return Ok(None);
    }
    // Columns grouped by the hit rows they read, in first-seen order, with
    // each column's group.
    let mut groups: Vec<(Vec<u32>, Vec<&str>)> = Vec::new();
    let mut slots: Vec<Option<usize>> = Vec::with_capacity(names.len());
    for (name, c) in names.iter().zip(&constants) {
        let read_ids: Vec<u32> = local_doc_ids
            .iter()
            .zip(&doc_rgs)
            .filter(|(_, rg)| !constant_in(c, **rg))
            .map(|(d, _)| *d)
            .collect();
        if read_ids.is_empty() {
            slots.push(None);
            continue;
        }
        let group = match groups.iter().position(|(ids, _)| *ids == read_ids) {
            Some(group) => group,
            None => {
                groups.push((read_ids, Vec::new()));
                groups.len() - 1
            }
        };
        slots.push(Some(group));
        groups[group].1.push(name);
    }
    let reads = groups.iter().map(|(read_ids, group_names)| async move {
        let mut sorted = read_ids.clone();
        sorted.sort_unstable();
        sorted.dedup();
        let roots: Vec<usize> = group_names
            .iter()
            .filter_map(|name| schema.index_of(name).ok())
            .collect();
        let spans = take_prefetch_spans(
            metadata,
            &sorted,
            &roots,
            TAKE_PREFETCH_MAX_BYTES,
            EXACT_MERGE_GAP_BYTES,
        );
        take_prefetched(
            reader,
            Source::Lazy(reader.byte_source()),
            Arc::clone(metadata),
            spans,
            read_ids,
            group_names,
            pool,
            budget,
        )
        .await
    });
    let read = futures::future::try_join_all(reads).await?;
    let mut fields = Vec::with_capacity(names.len());
    let mut columns = Vec::with_capacity(names.len());
    for ((name, c), slot) in names.iter().zip(constants).zip(slots) {
        // A column constant in none of the hit row groups is its read as is.
        let c = match doc_rgs.iter().any(|&rg| constant_in(&c, rg)) {
            true => c,
            false => None,
        };
        fields.push(
            schema
                .field_with_name(name)
                .map_err(QueryError::internal)?
                .clone(),
        );
        let read = match slot {
            Some(group) => Some(Arc::clone(read[group].column_by_name(name).ok_or_else(
                || QueryError::Internal(format!("take read no column {name}")),
            )?)),
            None => None,
        };
        columns.push((c, read));
    }
    let n_hits = local_doc_ids.len();
    // Assembling the rows is CPU over every hit, so it runs on the reader
    // pool as the column decodes do.
    let assembled = run_on_pool_unless_blocking(pool, "take assembly", move || {
        let mut assembled = Vec::with_capacity(columns.len());
        for (constant, read) in columns {
            assembled.push(match (constant, read) {
                (None, Some(read)) => read,
                (Some((mins, flags)), read) => {
                    let mut k = 0;
                    let picks: Vec<(usize, usize)> = doc_rgs
                        .iter()
                        .map(|&rg| match flags.get(rg).copied().unwrap_or(false) {
                            true => (0, rg),
                            false => {
                                k += 1;
                                (1, k - 1)
                            }
                        })
                        .collect();
                    let mut sources: Vec<&dyn Array> = vec![mins.as_ref()];
                    if let Some(read) = &read {
                        sources.push(read.as_ref());
                    }
                    interleave(&sources, &picks)?
                }
                (None, None) => return Ok(None),
            });
        }
        RecordBatch::try_new_with_options(
            Arc::new(Schema::new(fields)),
            assembled,
            &RecordBatchOptions::new().with_row_count(Some(n_hits)),
        )
        .map(Some)
    })
    .await
    .map_err(QueryError::internal)?;
    assembled.map_err(|e| QueryError::internal(e).into())
}

/// Takes whose decode read outside their prefetch and decoded again through
/// the byte source. Expected to stay zero: a nonzero count means
/// [`take_prefetch_spans`] misses bytes the decode reads.
static TAKE_PREFETCH_FALLBACKS: AtomicU64 = AtomicU64::new(0);

/// Snapshot of [`TAKE_PREFETCH_FALLBACKS`]; callers report deltas.
#[cfg(test)]
fn take_prefetch_fallbacks() -> u64 {
    TAKE_PREFETCH_FALLBACKS.load(Ordering::Relaxed)
}

/// Fetch the spans of `prefetch` at once and decode from them on the reader
/// pool, or with no prefetch stream through `source`, as does a decode that
/// reads outside it. The prefetch is reserved from `budget` (at most
/// [`BUDGET_SHARE_PERCENT`] of it, as the scan's read-ahead), and streams
/// without room there; without room under the cache's write-behind cap it is
/// fetched but not cached.
async fn take_prefetched(
    reader: &SuperfileReader,
    source: Source,
    metadata: Arc<ParquetMetaData>,
    prefetch: Option<TakePrefetch>,
    local_doc_ids: &[u32],
    names: &[&str],
    pool: Option<&ThreadPool>,
    budget: Option<&Arc<ConnectionMemoryBudget>>,
) -> DfResult<RecordBatch> {
    let mut prefetched = Vec::new();
    // Held until the decode is done: the prefetched bytes live that long.
    let (mut _reserved, mut _room) = (None, None);
    let prefetch = prefetch.filter(|p| !p.spans.is_empty());
    let bytes: u64 = prefetch
        .iter()
        .flat_map(|p| &p.spans)
        .map(|r| r.end - r.start)
        .sum();
    // Bytes the connection's budget has no room for are streamed instead, as
    // the scan's read-ahead leaves them to the scan. Bytes the cache's write
    // queue has no room for are still fetched at once, but not cached: a
    // full queue would drop them anyway, and streaming them reads several
    // times the bytes.
    let reserved = match budget {
        Some(budget) if prefetch.is_some() => budget
            .try_reserve_within_share(bytes as usize, BUDGET_SHARE_PERCENT)
            .map(Some),
        _ => Some(None),
    };
    if let (Some(prefetch), Some(reserved)) = (prefetch, reserved) {
        let TakePrefetch {
            spans,
            row_groups,
            rows,
            whole,
        } = prefetch;
        _reserved = reserved;
        _room = Some(
            take_prefetch_budget()
                .acquire_many(bytes.div_ceil(1024) as u32)
                .await
                .map_err(QueryError::internal)?,
        );
        let cache_room = reader.byte_source().cache_room_ahead(bytes);
        let cached = cache_room.is_some();
        // Once per take, not once per read: a take has hundreds of reads, and
        // a per-read acquire made this shared semaphore's lock a hot spot.
        let reads = take_prefetch_reads()
            .acquire_many(spans.len().min(TAKE_PREFETCH_CONCURRENCY) as u32)
            .await
            .map_err(QueryError::internal)?;
        let fetched: Vec<Bytes> = stream::iter(spans.iter().cloned().map(|span| {
            let source = source.clone();
            async move {
                let span = span.start as usize..span.end as usize;
                match cached {
                    true => source.range_exact_async(span).await,
                    false => source.range_uncached_async(span).await,
                }
                .map_err(|e| QueryError::Internal(format!("take prefetch: {e}")))
            }
        }))
        .buffered(TAKE_PREFETCH_CONCURRENCY)
        .try_collect()
        .await?;
        // The cache holds room only until the download ends, and the read
        // permits are not needed for the decode.
        drop(cache_room);
        drop(reads);
        prefetched = spans.into_iter().zip(fetched).collect();
        // The fetch was the I/O; the decode is CPU, and goes to the reader
        // pool, reading only the prefetched bytes.
        let chunks = PrefetchedChunks {
            len: reader.byte_source().size(),
            spans: prefetched.clone(),
        };
        let kept = reader.kept_arrow_footer(&metadata);
        let newly_resolved = kept.is_none();
        let (metadata, schema, n_docs) = (
            Arc::clone(&metadata),
            Arc::clone(reader.schema()),
            reader.n_docs(),
        );
        let ids = local_doc_ids.to_vec();
        let owned: Vec<String> = names.iter().map(|n| (*n).to_string()).collect();
        let decoded = run_on_pool_unless_blocking(pool, "take decode", move || {
            let names: Vec<&str> = owned.iter().map(String::as_str).collect();
            let hits = HitRowGroups {
                row_groups,
                rows,
                whole,
            };
            let resolved = match kept {
                Some(kept) => kept,
                None => {
                    let options = ArrowReaderOptions::new().with_schema(Arc::clone(&schema));
                    ArrowReaderMetadata::try_new(metadata, options).map_err(QueryError::store)?
                }
            };
            take_rows_prefetched(
                chunks,
                resolved.clone(),
                &schema,
                n_docs,
                hits,
                &ids,
                &names,
            )
            .map(|batch| (batch, resolved))
        })
        .await
        .map_err(QueryError::internal)?;
        match decoded {
            Ok((batch, resolved)) => {
                if newly_resolved {
                    reader.keep_arrow_footer(resolved);
                }
                return Ok(batch);
            }
            // A read outside the prefetch: decode through the source, which
            // still serves the prefetched spans from memory.
            Err(error) => {
                TAKE_PREFETCH_FALLBACKS.fetch_add(1, Ordering::Relaxed);
                warn!(%error, "take read outside its prefetch, decoding through its byte source");
            }
        }
    }
    let input = ByteSourceAsyncReader {
        source,
        metadata,
        prefetched,
    };
    take_rows_async(
        input,
        reader.schema(),
        reader.n_docs(),
        local_doc_ids,
        names,
    )
    .await
}

/// Stream the projected `names` columns at `local_doc_ids` from an object-store
/// superfile. Used when a MultiCell tombstone resolve must read `_id` pages
/// without resident parquet bytes; also driven directly by parity tests.
///
/// [`SuperfileReader::take_by_local_doc_ids`]: crate::superfile::SuperfileReader::take_by_local_doc_ids
pub(crate) async fn take_rows_object_store(
    store: Arc<dyn ObjectStore>,
    path: ObjPath,
    file_size: Option<u64>,
    file_schema: &SchemaRef,
    n_docs: u64,
    local_doc_ids: &[u32],
    names: &[&str],
) -> DfResult<RecordBatch> {
    let mut object_reader = StoreReader::new(store, path).with_preload_offset_index(true);
    if let Some(size) = file_size.filter(|&s| s > 0) {
        // Skip the size-discovery HEAD when the manifest already knows it.
        object_reader = object_reader.with_file_size(size);
    }
    take_rows_async(object_reader, file_schema, n_docs, local_doc_ids, names).await
}

async fn take_rows_async<R>(
    input: R,
    file_schema: &SchemaRef,
    n_docs: u64,
    local_doc_ids: &[u32],
    names: &[&str],
) -> DfResult<RecordBatch>
where
    R: AsyncFileReader + Unpin + Send + 'static,
{
    let plan = match take_plan(file_schema, n_docs, local_doc_ids, names)? {
        Ok(plan) => plan,
        Err(done) => return Ok(done),
    };
    let builder = ParquetRecordBatchStreamBuilder::new(input)
        .await
        .map_err(QueryError::store)?;
    let mask = ProjectionMask::roots(builder.parquet_schema(), plan.col_indices.iter().copied());
    let (_, selection) = row_selection_for_ids(&plan.sorted);
    let stream = builder
        .with_projection(mask)
        .with_row_selection(selection)
        .build()
        .map_err(QueryError::store)?;
    let batches: Vec<RecordBatch> = stream.try_collect().await.map_err(QueryError::store)?;
    finish_take(&plan, batches, local_doc_ids, names)
}

/// The row groups a prefetched take decodes, from [`TakePrefetch`].
struct HitRowGroups {
    row_groups: Vec<usize>,
    rows: Vec<u32>,
    whole: bool,
}

/// [`take_rows_async`] decoding from `chunks`, synchronously: the reader-pool
/// half of a prefetched take.
fn take_rows_prefetched(
    chunks: PrefetchedChunks,
    metadata: ArrowReaderMetadata,
    file_schema: &SchemaRef,
    n_docs: u64,
    hits: HitRowGroups,
    local_doc_ids: &[u32],
    names: &[&str],
) -> DfResult<RecordBatch> {
    let plan = match take_plan(file_schema, n_docs, local_doc_ids, names)? {
        Ok(plan) => plan,
        Err(done) => return Ok(done),
    };
    // Only the row groups with a hit: a row group with none would still read
    // its dictionary page, which the prefetch leaves out.
    let (_, selection) = row_selection_for_ids(&hits.rows);
    let policy = take_selection_policy(hits.whole, file_schema, &plan.col_indices);
    let builder = ParquetRecordBatchReaderBuilder::new_with_metadata(chunks, metadata);
    let mask = ProjectionMask::roots(builder.parquet_schema(), plan.col_indices.iter().copied());
    let batches: Vec<RecordBatch> = builder
        .with_projection(mask)
        .with_row_groups(hits.row_groups)
        .with_row_selection(selection)
        .with_row_selection_policy(policy)
        .build()
        .map_err(QueryError::store)?
        .collect::<Result<_, _>>()
        .map_err(QueryError::store)?;
    finish_take(&plan, batches, local_doc_ids, names)
}

/// How a prefetched take of the `col_indices` columns of `file_schema`
/// applies its row selection. A mask reads every page of a row group, also
/// pages the prefetch skipped, so only a prefetch of `whole` row groups may
/// choose one; and only for fixed-width columns, where it decodes a dense
/// take faster. Over strings, selectors decoded faster at every density
/// measured.
fn take_selection_policy(
    whole: bool,
    file_schema: &SchemaRef,
    col_indices: &[usize],
) -> RowSelectionPolicy {
    let fixed_width = col_indices
        .iter()
        .all(|&i| file_schema.field(i).data_type().is_primitive());
    match whole && fixed_width {
        true => RowSelectionPolicy::default(),
        false => RowSelectionPolicy::Selectors,
    }
}

/// What a take of `local_doc_ids` decodes: the projected columns, the output
/// schema, and the rows sorted and distinct.
struct TakePlan {
    col_indices: Vec<usize>,
    out_schema: SchemaRef,
    sorted: Vec<u32>,
}

/// The [`TakePlan`] of a take, or the batch itself when there is nothing to
/// decode: no rows, or no columns this file has.
fn take_plan(
    file_schema: &SchemaRef,
    n_docs: u64,
    local_doc_ids: &[u32],
    names: &[&str],
) -> DfResult<Result<TakePlan, RecordBatch>> {
    // Projected column indices (file order) + output fields (caller order).
    let mut col_indices = Vec::with_capacity(names.len());
    let mut out_fields: Vec<Field> = Vec::with_capacity(names.len());
    for &name in names {
        let idx = file_schema
            .index_of(name)
            .map_err(|_| QueryError::Internal(format!("unknown column {name}")))?;
        col_indices.push(idx);
        out_fields.push(file_schema.field(idx).clone());
    }
    let out_schema = Arc::new(Schema::new(out_fields));

    if local_doc_ids.is_empty() {
        return Ok(Err(RecordBatch::new_empty(out_schema)));
    }
    for &d in local_doc_ids {
        if u64::from(d) >= n_docs {
            return Err(DataFusionError::from(QueryError::Internal(format!(
                "doc id {d} out of range (n_docs={n_docs})"
            ))));
        }
    }

    // A projection resolves to no columns at all when every name it asks
    // for belongs to a column this file predates. There is nothing to read,
    // but the row count still has to be right: the caller null-fills to it,
    // and a batch reporting no rows would drop the hits instead.
    if names.is_empty() {
        return RecordBatch::try_new_with_options(
            out_schema,
            vec![],
            &RecordBatchOptions::new().with_row_count(Some(local_doc_ids.len())),
        )
        .map(Err)
        .map_err(|e| QueryError::internal(e).into());
    }

    // Distinct, sorted ids. Each path builds its own selection from them:
    // the prefetched one over only the row groups with a hit.
    let mut sorted = local_doc_ids.to_vec();
    sorted.sort_unstable();
    sorted.dedup();
    Ok(Ok(TakePlan {
        col_indices,
        out_schema,
        sorted,
    }))
}

/// A take's decoded `batches` (file column order, sorted rows) as the
/// caller asked: `names` in its order, rows in `local_doc_ids` order.
fn finish_take(
    plan: &TakePlan,
    batches: Vec<RecordBatch>,
    local_doc_ids: &[u32],
    names: &[&str],
) -> DfResult<RecordBatch> {
    let out_schema = Arc::clone(&plan.out_schema);
    if batches.is_empty() {
        return Ok(RecordBatch::new_empty(out_schema));
    }
    let read_schema = batches[0].schema();
    let selected = concat_batches(&read_schema, &batches).map_err(QueryError::internal)?;

    // Rank back into the caller's (possibly duplicated) order.
    let indices = rank_back_indices(local_doc_ids, &plan.sorted);

    // Gather columns in caller projection order (parquet returns file order).
    let mut columns: Vec<ArrayRef> = Vec::with_capacity(names.len());
    for &name in names {
        let idx = selected
            .schema()
            .index_of(name)
            .map_err(|_| QueryError::Internal(format!("unknown column {name}")))?;
        columns.push(take(selected.column(idx), &indices, None).map_err(QueryError::internal)?);
    }
    RecordBatch::try_new(out_schema, columns).map_err(|e| QueryError::internal(e).into())
}

/// The arguments a search function takes in its column-first form: how
/// many, and how an error names them. The single-table function checks a
/// call against it, and the catalog's table-first form checks against the
/// same with the table in front, so the two never disagree about a count.
/// The graph walks, which take the table first only, check against one too.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Arity {
    /// Fewest arguments.
    pub(crate) min: usize,
    /// Most arguments; `min` when none is optional.
    pub(crate) max: usize,
    /// The arguments as an error names them, e.g. `"column, query, k[, mode]"`.
    pub(crate) arguments: &'static str,
}

impl Arity {
    /// Whether a column-first call with `got` arguments has the right count.
    pub(crate) fn takes(&self, got: usize) -> bool {
        (self.min..=self.max).contains(&got)
    }

    /// The count an error states with `leading` more arguments in front:
    /// `3`, `3 or 4` when the last is optional, `3 to 5` when more are.
    pub(crate) fn count(&self, leading: usize) -> String {
        let (min, max) = (self.min + leading, self.max + leading);
        match max - min {
            0 => min.to_string(),
            1 => format!("{min} or {max}"),
            _ => format!("{min} to {max}"),
        }
    }

    /// The refusal for a call of `name` that passed `got` arguments after
    /// the `leading` ones, stated in the form the caller wrote: the leading
    /// arguments named and counted. `leading` is empty for a column-first
    /// call and `["table"]` for a table-first one.
    pub(crate) fn expects(&self, name: &str, got: usize, leading: &[&str]) -> String {
        let mut named = leading.to_vec();
        named.push(self.arguments);
        format!(
            "{name} expects {} arguments ({}), got {}",
            self.count(leading.len()),
            named.join(", "),
            got + leading.len()
        )
    }

    /// Refuses a column-first call of `name` with `got` arguments when that
    /// is the wrong count.
    pub(crate) fn check(&self, name: &str, got: usize) -> DfResult<()> {
        if self.takes(got) {
            return Ok(());
        }
        Err(DataFusionError::Plan(self.expects(name, got, &[])))
    }
}

/// Extract a string literal argument (a column name, query text, ...).
pub(crate) fn arg_to_string(expr: &Expr, what: &str) -> DfResult<String> {
    match expr {
        Expr::Literal(ScalarValue::Utf8(Some(s)), _)
        | Expr::Literal(ScalarValue::LargeUtf8(Some(s)), _)
        | Expr::Literal(ScalarValue::Utf8View(Some(s)), _) => Ok(s.clone()),
        other => Err(DataFusionError::Plan(format!(
            "{what} must be a string literal, got {other:?}"
        ))),
    }
}

/// Extract a non-negative integer literal argument (`k`).
pub(crate) fn arg_to_usize(expr: &Expr, what: &str) -> DfResult<usize> {
    let n: i64 = match expr {
        Expr::Literal(ScalarValue::Int64(Some(n)), _) => *n,
        Expr::Literal(ScalarValue::Int32(Some(n)), _) => i64::from(*n),
        Expr::Literal(ScalarValue::UInt64(Some(n)), _) => *n as i64,
        Expr::Literal(ScalarValue::UInt32(Some(n)), _) => i64::from(*n),
        other => {
            return Err(DataFusionError::Plan(format!(
                "{what} must be an integer literal, got {other:?}"
            )));
        }
    };
    usize::try_from(n).map_err(|_| DataFusionError::Plan(format!("{what} must be >= 0, got {n}")))
}

/// Shared test support for the exec-module tests.
#[cfg(test)]
pub(crate) mod test_support {
    use std::sync::Arc;

    use arrow_array::RecordBatch;
    use datafusion::{
        catalog::{TableFunctionArgs, TableFunctionImpl, TableProvider},
        error::Result as DfResult,
        logical_expr::Expr,
        prelude::SessionContext,
    };

    use super::CallScopedTable;
    use crate::supertable::Supertable;

    /// How many rows `sql` returns over `st`.
    pub(crate) fn sql_row_count(st: &Supertable, sql: &str) -> usize {
        st.reader()
            .expect("reader")
            .query_sql(sql)
            .expect("query_sql")
            .iter()
            .map(RecordBatch::num_rows)
            .sum()
    }

    /// Invoke a table function's `call_with_args` with a throwaway session.
    /// The search TVFs read only the argument exprs, not the session, so a
    /// fresh empty context is enough to satisfy the DataFusion 54 signature.
    pub(crate) fn call_tvf<F: TableFunctionImpl>(
        func: &F,
        exprs: &[Expr],
    ) -> DfResult<Arc<dyn TableProvider>> {
        let ctx = SessionContext::new();
        let state = ctx.state();
        func.call_with_args(TableFunctionArgs::new(exprs, &state))
    }

    /// The call's own provider beneath the per-call scope every search
    /// table function returns (see [`super::scope_to_call`]).
    pub(crate) fn scoped_inner(table: &Arc<dyn TableProvider>) -> &dyn TableProvider {
        table
            .downcast_ref::<CallScopedTable>()
            .expect("search table functions return a call-scoped provider")
            .inner
            .as_ref()
    }
}

#[cfg(test)]
mod tests {
    use std::{
        sync::{Mutex, atomic::AtomicUsize},
        thread::sleep,
        time::Duration,
    };

    use arrow_array::{
        Array, FixedSizeListArray, Int64Array, LargeStringArray, StructArray, new_null_array,
    };
    use arrow_schema::{Field, Fields, TimeUnit};
    use async_trait::async_trait;
    use bytes::Bytes;
    use datafusion::{
        execution::memory_pool::MemoryConsumer,
        prelude::{col, lit},
    };
    use futures::future::{join_all, pending, ready};
    use object_store::{ObjectStore, ObjectStoreExt, PutPayload, memory, path::Path as ObjPath};
    use parquet::{
        arrow::{ArrowSchemaConverter, ArrowWriter},
        data_type::FixedLenByteArray,
        file::{
            metadata::{ColumnChunkMetaData, FileMetaData, PageIndexPolicy, ParquetMetaDataReader},
            properties::WriterProperties,
        },
        schema::types::{SchemaDescriptor, Type},
    };
    use rayon::ThreadPoolBuilder;
    use tempfile::TempDir;
    use tokio::sync::oneshot;

    use super::*;
    #[cfg(all(not(miri), feature = "mimalloc"))]
    use crate::runtime_bridge::{asking_for_collects_alone, collects_asked};
    use crate::{
        memory::HandBack,
        runtime_bridge::shared_io_runtime,
        storage::{LocalFsStorageProvider, StorageProvider},
        superfile::{
            builder::{BuilderOptions, FtsConfig, SuperfileBuilder, VectorConfig},
            fts::reader::{Bm25SearchOptions, BoolMode},
            lazy_source::{LazyByteSource, LazyByteSourceError},
            vector::{distance::Metric, layout::VectorLayout, rerank_codec::RerankCodec},
        },
        supertable::{
            Supertable, SupertableOptions,
            manifest::term_index::{STORAGE_PREFIX, slice_uri},
            query::{fts::TIE_NARROW_BATCH, read_ahead::fixture::Superfile},
            reader_cache::{
                ColdFetchMode, DiskCacheConfig, DiskCacheStore,
                disk::test_support::RecordingStorage,
            },
        },
        test_helpers::{
            build_title_batch, decimal128_id_field, decimal128_ids, default_supertable_options,
        },
    };

    /// An in-memory source that records every range asked of it.
    struct RecordingSource {
        blob: Bytes,
        asked: Mutex<Vec<Range<u64>>>,
    }

    impl RecordingSource {
        fn new(blob: Bytes) -> Self {
            Self {
                blob,
                asked: Default::default(),
            }
        }

        fn ranges(&self) -> Vec<Range<u64>> {
            self.asked.lock().expect("asked").clone()
        }
    }

    #[async_trait]
    impl LazyByteSource for RecordingSource {
        fn size(&self) -> u64 {
            self.blob.len() as u64
        }

        async fn range(&self, start: u64, len: u64) -> Result<Bytes, LazyByteSourceError> {
            self.asked.lock().expect("asked").push(start..start + len);
            Ok(self.blob.slice(start as usize..(start + len) as usize))
        }
    }

    /// When far more hits tie at the k-th score than there are places, the
    /// top-k is still exactly the smallest `_id`s among the ties: narrowing
    /// the ties by superfile `id_min` before resolving their ids changes
    /// which ids are read, never which hits are returned.
    #[test]
    fn a_tie_far_past_k_keeps_the_smallest_ids() {
        // Within one batch of superfiles, and across several: one row a
        // superfile puts the smallest 20 ids in 20 superfiles, past the first
        // batch, so a walk that stops too early returns larger ids.
        smallest_ids_survive_a_tie(12, 20, 5);
        const _: () = assert!(20 > TIE_NARROW_BATCH);
        smallest_ids_survive_a_tie(100, 1, 20);
    }

    /// Hits scoring strictly better than the k-th always place, and the
    /// places they leave go to the smallest `_id`s among the ties: the top k
    /// with the narrowing equal the top k of the whole ranking.
    #[test]
    fn hits_better_than_the_tie_always_place() {
        let st = Supertable::create(default_supertable_options()).expect("create");
        for i in 0..100 {
            // Every 30th superfile holds one row the term scores higher in.
            let title = if i % 30 == 7 { "tie tie" } else { "tie" };
            let mut w = st.writer().expect("writer");
            w.append(&build_title_batch(&[title])).expect("append");
            w.commit().expect("commit");
        }
        let ranked = |k: usize| -> Vec<(i128, f32)> {
            let batches = st
                .bm25_search(
                    "title",
                    "tie",
                    k,
                    Bm25SearchOptions::new(),
                    Some(&["_id", "score"]),
                )
                .expect("bm25_search");
            batches
                .iter()
                .flat_map(|b| {
                    let ids = b
                        .column(0)
                        .as_any()
                        .downcast_ref::<Decimal128Array>()
                        .expect("decimal ids")
                        .clone();
                    let scores = b
                        .column(1)
                        .as_any()
                        .downcast_ref::<Float32Array>()
                        .expect("scores")
                        .clone();
                    (0..ids.len()).map(move |i| (ids.value(i), scores.value(i)))
                })
                .collect()
        };
        let all = ranked(100);
        let better = all.iter().filter(|(_, s)| *s > all[99].1).count();
        assert_eq!(better, 4, "rows 7, 37, 67 and 97 score higher");
        assert_eq!(ranked(20), all[..20], "the top 20 of the whole ranking");
    }

    /// `superfiles` commits of `rows` equal titles each: BM25's top `k` are
    /// the `k` smallest `_id`s among them.
    fn smallest_ids_survive_a_tie(superfiles: usize, rows: usize, k: usize) {
        let st = Supertable::create(default_supertable_options()).expect("create");
        for _ in 0..superfiles {
            let mut w = st.writer().expect("writer");
            w.append(&build_title_batch(&vec!["tie"; rows]))
                .expect("append");
            w.commit().expect("commit");
        }
        let ids = |batches: Vec<RecordBatch>| -> Vec<i128> {
            batches
                .iter()
                .flat_map(|b| {
                    let col = b
                        .column_by_name("_id")
                        .expect("_id")
                        .as_any()
                        .downcast_ref::<Decimal128Array>()
                        .expect("decimal ids")
                        .clone();
                    (0..col.len()).map(move |i| col.value(i))
                })
                .collect()
        };
        let mut all = ids(st
            .token_match("title", "tie", BoolMode::Or, Some(&["_id"]))
            .expect("token_match"));
        assert_eq!(all.len(), superfiles * rows);
        all.sort_unstable();
        let mut top = ids(st
            .bm25_search("title", "tie", k, Bm25SearchOptions::new(), Some(&["_id"]))
            .expect("bm25_search"));
        top.sort_unstable();
        assert_eq!(
            top,
            all[..k],
            "the {k} smallest ids among {} ties",
            all.len()
        );
    }

    /// A take's prefetch covers the projected column chunks of exactly the
    /// row groups its rows fall in, and declines a column the file lacks.
    #[test]
    fn take_prefetch_spans_cover_the_hit_row_groups_projected_chunks() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("a", DataType::Int64, false),
            Field::new("b", DataType::Int64, false),
            Field::new("c", DataType::Int64, false),
        ]));
        let col =
            |m: i64| Arc::new(Int64Array::from_iter_values((0..1000).map(|i| i * m))) as ArrayRef;
        let batch =
            RecordBatch::try_new(Arc::clone(&schema), vec![col(1), col(2), col(3)]).expect("batch");
        let mut bytes = Vec::new();
        let props = WriterProperties::builder()
            .set_max_row_group_row_count(Some(100))
            .build();
        let mut writer = ArrowWriter::try_new(&mut bytes, schema, Some(props)).expect("writer");
        writer.write(&batch).expect("write");
        writer.close().expect("close");
        let metadata = ParquetMetaDataReader::new()
            .parse_and_finish(&Bytes::from(bytes))
            .expect("metadata");
        assert_eq!(metadata.num_row_groups(), 10);

        let rows = [5u32, 150, 151, 950];
        let spans = take_prefetch_spans(&metadata, &rows, &[0, 2], TAKE_PREFETCH_MAX_BYTES, 0)
            .expect("spans")
            .spans;
        let covered = |(offset, len): (u64, u64)| {
            spans
                .iter()
                .any(|s| s.start <= offset && offset + len <= s.end)
        };
        for rg in [0, 1, 9] {
            for c in [0, 2] {
                assert!(
                    covered(metadata.row_group(rg).column(c).byte_range()),
                    "rg {rg} col {c}"
                );
            }
        }
        for rg in [2, 5, 8] {
            assert!(
                !covered(metadata.row_group(rg).column(0).byte_range()),
                "rg {rg} not hit"
            );
        }
        assert!(
            !covered(metadata.row_group(0).column(1).byte_range()),
            "an unprojected column is not fetched"
        );
        assert!(take_prefetch_spans(&metadata, &rows, &[3], TAKE_PREFETCH_MAX_BYTES, 0).is_none());
        // Past the limit there is no prefetch: the take streams instead.
        let need: u64 = spans.iter().map(|r| r.end - r.start).sum();
        assert!(take_prefetch_spans(&metadata, &rows, &[0, 2], need, 0).is_some());
        assert!(take_prefetch_spans(&metadata, &rows, &[0, 2], need - 1, 0).is_none());
        // Spans within the gap share one read, the bytes between included.
        assert!(spans.len() > 1);
        let one = take_prefetch_spans(
            &metadata,
            &rows,
            &[0, 2],
            TAKE_PREFETCH_MAX_BYTES,
            u64::MAX / 2,
        )
        .expect("spans")
        .spans;
        assert_eq!(one, vec![spans[0].start..spans[spans.len() - 1].end]);
    }

    /// With the page index loaded, a take's prefetch covers only the pages
    /// that hold its rows, plus each chunk's dictionary page.
    #[test]
    fn take_prefetch_spans_cover_only_the_hit_pages_with_a_page_index() {
        let schema = Arc::new(Schema::new(vec![Field::new("a", DataType::Int64, false)]));
        let values = Arc::new(Int64Array::from_iter_values((0..1000).map(|i| i % 7))) as ArrayRef;
        let batch = RecordBatch::try_new(Arc::clone(&schema), vec![values]).expect("batch");
        let mut bytes = Vec::new();
        let props = WriterProperties::builder()
            .set_max_row_group_row_count(Some(100))
            .set_data_page_row_count_limit(10)
            .set_write_batch_size(10)
            .build();
        let mut writer = ArrowWriter::try_new(&mut bytes, schema, Some(props)).expect("writer");
        writer.write(&batch).expect("write");
        writer.close().expect("close");
        let metadata = ParquetMetaDataReader::new()
            .with_page_index_policy(PageIndexPolicy::Required)
            .parse_and_finish(&Bytes::from(bytes))
            .expect("metadata");
        let pages = |rg: usize| {
            metadata
                .page_index()
                .and_then(|i| i.page_locations(rg, 0))
                .expect("page index")
        };
        assert_eq!(pages(0).len(), 10, "ten pages a row group");

        let rows = [5u32, 37, 150];
        let spans = take_prefetch_spans(&metadata, &rows, &[0], TAKE_PREFETCH_MAX_BYTES, 0)
            .expect("spans")
            .spans;
        let covered = |offset: u64, len: u64| {
            spans
                .iter()
                .any(|s| s.start <= offset && offset + len <= s.end)
        };
        let page = |rg: usize, i: usize| {
            let p = &pages(rg)[i];
            (p.offset as u64, p.compressed_page_size as u64)
        };
        for (rg, i) in [(0, 0), (0, 3), (1, 5)] {
            let (offset, len) = page(rg, i);
            assert!(covered(offset, len), "rg {rg} page {i} holds a hit");
        }
        for (rg, i) in [(0, 1), (0, 2), (1, 4), (2, 0)] {
            let (offset, len) = page(rg, i);
            assert!(!covered(offset, len), "rg {rg} page {i} holds none");
        }
        let (chunk_start, _) = metadata.row_group(0).column(0).byte_range();
        let first_page = pages(0)[0].offset as u64;
        assert!(chunk_start < first_page, "the chunk has a dictionary page");
        assert!(
            covered(chunk_start, first_page - chunk_start),
            "the dictionary page"
        );
    }

    /// `metadata` with its columns typed as `schema` types them.
    fn typed_as(metadata: Arc<ParquetMetaData>, schema: &SchemaRef) -> ArrowReaderMetadata {
        let options = ArrowReaderOptions::new().with_schema(Arc::clone(schema));
        ArrowReaderMetadata::try_new(metadata, options).expect("types")
    }

    /// `bytes` held only at `prefetch`'s spans, as a prefetched decode reads
    /// them.
    fn chunks_of(bytes: &Bytes, prefetch: &TakePrefetch) -> PrefetchedChunks {
        PrefetchedChunks {
            len: bytes.len() as u64,
            spans: prefetch
                .spans
                .iter()
                .map(|s| (s.clone(), bytes.slice(s.start as usize..s.end as usize)))
                .collect(),
        }
    }

    /// The row groups `prefetch` decodes.
    fn hits_of(prefetch: &TakePrefetch) -> HitRowGroups {
        HitRowGroups {
            row_groups: prefetch.row_groups.clone(),
            rows: prefetch.rows.clone(),
            whole: prefetch.whole,
        }
    }

    /// A prefetched take may use a mask only over whole row groups of
    /// fixed-width columns.
    #[test]
    fn a_mask_needs_whole_row_groups_of_fixed_width_columns() {
        let schema: SchemaRef = Arc::new(Schema::new(vec![
            Field::new("hits", DataType::Int64, false),
            Field::new("lang", DataType::LargeUtf8, false),
        ]));
        let auto = RowSelectionPolicy::default();
        assert_eq!(take_selection_policy(true, &schema, &[0]), auto);
        assert_eq!(
            take_selection_policy(false, &schema, &[0]),
            RowSelectionPolicy::Selectors,
            "pages the prefetch skipped"
        );
        assert_eq!(
            take_selection_policy(true, &schema, &[1]),
            RowSelectionPolicy::Selectors,
            "a string column"
        );
        assert_eq!(
            take_selection_policy(true, &schema, &[0, 1]),
            RowSelectionPolicy::Selectors,
            "a string among the columns"
        );
    }

    /// A dense take with a hit in every page of the row groups it reads
    /// fetches those row groups whole, so its decode may use a mask, and
    /// still decodes from its prefetch alone. A row group with no hit stays
    /// out.
    #[test]
    fn dense_take_of_whole_row_groups_decodes_from_its_prefetch_alone() {
        let schema = Arc::new(Schema::new(vec![Field::new("a", DataType::Int64, false)]));
        let values = Arc::new(Int64Array::from_iter_values(0..300)) as ArrayRef;
        let batch = RecordBatch::try_new(Arc::clone(&schema), vec![values]).expect("batch");
        let mut bytes = Vec::new();
        let props = WriterProperties::builder()
            .set_max_row_group_row_count(Some(100))
            .set_data_page_row_count_limit(10)
            .set_write_batch_size(10)
            .build();
        let mut writer =
            ArrowWriter::try_new(&mut bytes, Arc::clone(&schema), Some(props)).expect("writer");
        writer.write(&batch).expect("write");
        writer.close().expect("close");
        let bytes = Bytes::from(bytes);
        let metadata = Arc::new(
            ParquetMetaDataReader::new()
                .with_page_index_policy(PageIndexPolicy::Required)
                .parse_and_finish(&bytes)
                .expect("metadata"),
        );
        // Every other row of row groups 0 and 2: short runs, a hit in every
        // page of both, none in row group 1.
        let rows: Vec<u32> = (0..100).chain(200..300).step_by(2).collect();
        let prefetch =
            take_prefetch_spans(&metadata, &rows, &[0], TAKE_PREFETCH_MAX_BYTES, 0).expect("spans");
        assert!(
            prefetch.whole,
            "every page of row groups 0 and 2 is fetched"
        );
        assert_eq!(prefetch.row_groups, vec![0, 2]);
        let got = take_rows_prefetched(
            chunks_of(&bytes, &prefetch),
            typed_as(metadata, &schema),
            &schema,
            300,
            hits_of(&prefetch),
            &rows,
            &["a"],
        )
        .expect("decodes from the prefetch alone");
        let want: Vec<i64> = rows.iter().map(|&r| i64::from(r)).collect();
        assert_eq!(
            got.column(0)
                .as_any()
                .downcast_ref::<Int64Array>()
                .expect("int64")
                .values(),
            want.as_slice()
        );
    }

    /// A dense take that skips a page between two hit pages decodes from its
    /// prefetch alone: the decode must not read the skipped page.
    #[test]
    fn dense_take_decodes_from_its_prefetch_alone() {
        let schema = Arc::new(Schema::new(vec![Field::new("a", DataType::Int64, false)]));
        let values = Arc::new(Int64Array::from_iter_values(0..1000)) as ArrayRef;
        let batch = RecordBatch::try_new(Arc::clone(&schema), vec![values]).expect("batch");
        let mut bytes = Vec::new();
        let props = WriterProperties::builder()
            .set_max_row_group_row_count(Some(100))
            .set_data_page_row_count_limit(10)
            .set_write_batch_size(10)
            .build();
        let mut writer =
            ArrowWriter::try_new(&mut bytes, Arc::clone(&schema), Some(props)).expect("writer");
        writer.write(&batch).expect("write");
        writer.close().expect("close");
        let bytes = Bytes::from(bytes);
        let metadata = Arc::new(
            ParquetMetaDataReader::new()
                .with_page_index_policy(PageIndexPolicy::Required)
                .parse_and_finish(&bytes)
                .expect("metadata"),
        );
        // Every other row of pages 0 and 2: short runs, page 1 has no hit.
        let rows: Vec<u32> = (0..10).chain(20..30).step_by(2).collect();
        let prefetch =
            take_prefetch_spans(&metadata, &rows, &[0], TAKE_PREFETCH_MAX_BYTES, 0).expect("spans");
        assert!(!prefetch.whole, "page 1 is not fetched");
        let chunks = chunks_of(&bytes, &prefetch);
        let got = take_rows_prefetched(
            chunks,
            typed_as(metadata, &schema),
            &schema,
            1000,
            hits_of(&prefetch),
            &rows,
            &["a"],
        )
        .expect("decodes from the prefetch alone");
        let want: Vec<i64> = rows.iter().map(|&r| i64::from(r)).collect();
        assert_eq!(
            got.column(0)
                .as_any()
                .downcast_ref::<Int64Array>()
                .expect("int64")
                .values(),
            want.as_slice()
        );
    }

    /// A prefetched take reads by the schema the file's reader parsed, never the footer's own copy
    /// (taken out here), and every column type and its field metadata reads back as written.
    #[test]
    fn a_prefetched_take_reads_every_type_by_the_schema_it_is_handed() {
        let item = Arc::new(Field::new("item", DataType::LargeUtf8, true));
        let point = Fields::from(vec![
            Field::new("x", DataType::Float32, false),
            Field::new("tag", DataType::Utf8View, true),
        ]);
        let entries = Fields::from(vec![
            Field::new("keys", DataType::Utf8, false),
            Field::new("values", DataType::Int16, true),
        ]);
        let types = [
            DataType::Int8,
            DataType::UInt32,
            DataType::LargeUtf8,
            DataType::Utf8View,
            DataType::LargeBinary,
            DataType::FixedSizeBinary(3),
            DataType::Date64,
            DataType::Time64(TimeUnit::Nanosecond),
            DataType::Timestamp(TimeUnit::Second, Some("+05:30".into())),
            DataType::Duration(TimeUnit::Millisecond),
            DataType::Decimal128(38, 0),
            DataType::Decimal256(50, 2),
            DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8)),
            DataType::List(Arc::clone(&item)),
            DataType::LargeList(Arc::clone(&item)),
            DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float32, true)), 4),
            DataType::Struct(point),
            DataType::Map(
                Arc::new(Field::new("entries", DataType::Struct(entries), false)),
                false,
            ),
        ];
        let fields: Vec<Field> = types
            .into_iter()
            .enumerate()
            .map(|(i, data_type)| {
                Field::new(format!("c{i}"), data_type, true)
                    .with_metadata([("note".to_string(), format!("m{i}"))])
            })
            .collect();
        let schema = Arc::new(Schema::new(fields));
        let columns = schema
            .fields()
            .iter()
            .map(|field| new_null_array(field.data_type(), 4))
            .collect();
        let batch = RecordBatch::try_new(Arc::clone(&schema), columns).expect("batch");
        let mut bytes = Vec::new();
        let mut writer =
            ArrowWriter::try_new(&mut bytes, Arc::clone(&schema), None).expect("writer");
        writer.write(&batch).expect("write");
        writer.close().expect("close");
        let bytes = Bytes::from(bytes);
        let metadata = Arc::new(
            ParquetMetaDataReader::new()
                .with_page_index_policy(PageIndexPolicy::Required)
                .parse_and_finish(&bytes)
                .expect("metadata"),
        );
        let parsed = Arc::clone(
            ArrowReaderMetadata::try_new(Arc::clone(&metadata), ArrowReaderOptions::new())
                .expect("the reader's parse")
                .schema(),
        );
        let own = metadata.file_metadata();
        let bare = Arc::new(ParquetMetaData::new(
            FileMetaData::new(
                own.version(),
                own.num_rows(),
                None,
                None,
                own.schema_descr_ptr(),
                own.column_orders().cloned(),
            ),
            metadata.row_groups().to_vec(),
        ));
        let names: Vec<&str> = parsed.fields().iter().map(|f| f.name().as_str()).collect();
        let roots: Vec<usize> = (0..names.len()).collect();
        let prefetch = take_prefetch_spans(
            &metadata,
            &[0, 2],
            &roots,
            TAKE_PREFETCH_MAX_BYTES,
            u64::MAX,
        )
        .expect("spans");
        for metadata in [metadata, bare] {
            let got = take_rows_prefetched(
                PrefetchedChunks {
                    len: bytes.len() as u64,
                    spans: vec![(0..bytes.len() as u64, bytes.clone())],
                },
                typed_as(metadata, &parsed),
                &parsed,
                4,
                hits_of(&prefetch),
                &[0, 2],
                &names,
            )
            .expect("decodes by the schema handed over");
            assert_eq!(got.num_rows(), 2);
            assert_eq!(got.schema().fields(), schema.fields());
        }
    }

    /// A take whose rows skip a whole row group decodes from its prefetch
    /// alone: the row group with no hit must not read its dictionary page,
    /// which the prefetch leaves out.
    #[test]
    fn take_skipping_a_row_group_decodes_from_its_prefetch_alone() {
        let schema = Arc::new(Schema::new(vec![Field::new(
            "lang",
            DataType::LargeUtf8,
            false,
        )]));
        const LANGS: [&str; 3] = ["en", "fr", "de"];
        let values = LargeStringArray::from_iter_values((0..300).map(|i| LANGS[i % 3]));
        let batch = RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(values) as ArrayRef])
            .expect("batch");
        let mut bytes = Vec::new();
        let props = WriterProperties::builder()
            .set_max_row_group_row_count(Some(100))
            .set_data_page_row_count_limit(10)
            .set_write_batch_size(10)
            .build();
        let mut writer =
            ArrowWriter::try_new(&mut bytes, Arc::clone(&schema), Some(props)).expect("writer");
        writer.write(&batch).expect("write");
        writer.close().expect("close");
        let bytes = Bytes::from(bytes);
        let metadata = Arc::new(
            ParquetMetaDataReader::new()
                .with_page_index_policy(PageIndexPolicy::Required)
                .parse_and_finish(&bytes)
                .expect("metadata"),
        );
        assert!(
            metadata
                .row_group(1)
                .column(0)
                .dictionary_page_offset()
                .is_some(),
            "the column is dictionary encoded"
        );
        // Hits in row groups 0 and 2; row group 1 has none.
        let rows: Vec<u32> = vec![3, 41, 205, 299];
        let prefetch =
            take_prefetch_spans(&metadata, &rows, &[0], TAKE_PREFETCH_MAX_BYTES, 0).expect("spans");
        assert_eq!(prefetch.row_groups, vec![0, 2]);
        assert_eq!(
            prefetch.rows,
            vec![3, 41, 105, 199],
            "rows of 0 and 2 laid end to end"
        );
        let chunks = chunks_of(&bytes, &prefetch);
        let got = take_rows_prefetched(
            chunks,
            typed_as(metadata, &schema),
            &schema,
            300,
            hits_of(&prefetch),
            &rows,
            &["lang"],
        )
        .expect("decodes from the prefetch alone");
        let got: Vec<&str> = got
            .column(0)
            .as_any()
            .downcast_ref::<LargeStringArray>()
            .expect("large utf8")
            .iter()
            .map(|v| v.expect("not null"))
            .collect();
        let want: Vec<&str> = rows.iter().map(|&r| LANGS[r as usize % 3]).collect();
        assert_eq!(got, want);
    }

    /// A batch of ranges the prefetch holds only some of fetches just the
    /// others from the source.
    #[tokio::test]
    async fn ranges_the_prefetch_holds_are_not_fetched_again() {
        let blob = Bytes::from((0..4096u32).map(|i| i as u8).collect::<Vec<_>>());
        let inner = Arc::new(RecordingSource::new(blob.clone()));
        let mut reader = ByteSourceAsyncReader {
            source: Source::Lazy(Arc::clone(&inner) as Arc<dyn LazyByteSource>),
            metadata: Arc::new(ParquetMetaData::new(
                FileMetaData::new(
                    0,
                    0,
                    None,
                    None,
                    Arc::new(SchemaDescriptor::new(Arc::new(
                        Type::group_type_builder("s").build().expect("schema"),
                    ))),
                    None,
                ),
                Vec::new(),
            )),
            prefetched: vec![(100..200, blob.slice(100..200))],
        };
        let got = reader
            .get_byte_ranges(vec![120..180, 1000..1100, 150..160])
            .await
            .expect("ranges");
        assert_eq!(
            got,
            vec![
                blob.slice(120..180),
                blob.slice(1000..1100),
                blob.slice(150..160)
            ]
        );
        assert_eq!(
            inner.ranges(),
            vec![1000..1100],
            "only the range outside the prefetch"
        );
    }

    /// A struct before a projected column fills two leaf chunks, so the
    /// projected column's chunk is found by its leaf, not its Arrow index;
    /// a projected struct brings every leaf under it.
    #[test]
    fn take_prefetch_spans_find_a_column_after_a_struct_by_its_leaves() {
        let leaf =
            |m: i64| Arc::new(Int64Array::from_iter_values((0..100).map(|i| i * m))) as ArrayRef;
        let s = StructArray::from(vec![
            (Arc::new(Field::new("x", DataType::Int64, false)), leaf(1)),
            (Arc::new(Field::new("y", DataType::Int64, false)), leaf(2)),
        ]);
        let schema = Arc::new(Schema::new(vec![
            Field::new("s", s.data_type().clone(), false),
            Field::new("b", DataType::Int64, false),
        ]));
        let batch =
            RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(s), leaf(3)]).expect("batch");
        let mut bytes = Vec::new();
        let props = WriterProperties::builder()
            .set_max_row_group_row_count(Some(50))
            .build();
        let mut writer = ArrowWriter::try_new(&mut bytes, schema, Some(props)).expect("writer");
        writer.write(&batch).expect("write");
        writer.close().expect("close");
        let metadata = ParquetMetaDataReader::new()
            .parse_and_finish(&Bytes::from(bytes))
            .expect("metadata");
        let rg = metadata.row_group(0);
        assert_eq!(rg.num_columns(), 3, "s.x, s.y, b");
        let covered = |spans: &[Range<u64>], leaf: usize| {
            let (offset, len) = rg.column(leaf).byte_range();
            spans
                .iter()
                .any(|s| s.start <= offset && offset + len <= s.end)
        };

        let b = take_prefetch_spans(&metadata, &[3], &[1], TAKE_PREFETCH_MAX_BYTES, 0)
            .expect("spans")
            .spans;
        assert!(covered(&b, 2), "b is leaf 2");
        assert!(!covered(&b, 1), "s.y is not projected");
        let s = take_prefetch_spans(&metadata, &[3], &[0], TAKE_PREFETCH_MAX_BYTES, 0)
            .expect("spans")
            .spans;
        assert!(covered(&s, 0) && covered(&s, 1), "both leaves of s");
        assert!(!covered(&s, 2), "b is not projected");
        assert!(take_prefetch_spans(&metadata, &[3], &[2], TAKE_PREFETCH_MAX_BYTES, 0).is_none());
    }

    /// Force Snowflake ids in one committed superfile across an ms boundary.
    const ID_GAP_WAIT: Duration = Duration::from_millis(20);

    /// A table far larger than any ceiling, so `total` is never the binding
    /// limit in the ceiling tests below.
    const HUGE_TABLE: usize = 100_000_000;

    /// Rows past 2^32, where a search's count bounded only by the table's
    /// rows would overflow the join-size product against that table.
    const TABLE_PAST_THE_ROW_BOUND: u64 = 1 << 40;

    /// A table small enough that its row count binds a search's count.
    const SMALL_TABLE_ROWS: usize = 16;

    /// A `k` below every cap.
    const SMALL_K: usize = 10;

    /// A round sized from its pass rate asks for enough hits to find `k`
    /// twice over, never less than double the last and never past the
    /// ceiling; a round where nothing passed grows sixteenfold.
    #[test]
    fn the_next_round_is_sized_from_the_pass_rate() {
        // 2 of 160 passed: 10 need 800 at that rate, 1,600 twice over.
        assert_eq!(next_want(10, 160, 2, 10_000), 1_600);
        // 9 of 10 passed: 12 at that rate, 24 twice over.
        assert_eq!(next_want(10, 10, 9, 10_000), 24);
        // All passed but fewer than k came back: doubling is the least.
        assert_eq!(next_want(10, 100, 100, 10_000), 200);
        assert_eq!(next_want(10, 160, 0, 10_000), 2_560);
        assert_eq!(next_want(10, 1_000, 1, 10_000), 10_000);
    }

    /// The over-fetch ceiling is bounded from above in every direction a
    /// caller can push it, and never below the `k` that was asked for.
    /// Before it existed the fill grew to the table's row count, so an
    /// unbounded predicate that almost nothing satisfies ended by asking
    /// the kernel for a table-sized heap.
    #[test]
    fn over_fetch_ceiling_is_bounded_and_never_below_k() {
        // A small k takes the floor, not the (tiny) multiple.
        assert_eq!(over_fetch_ceiling(1, HUGE_TABLE), OVER_FETCH_MIN_CEILING);
        assert_eq!(over_fetch_ceiling(10, HUGE_TABLE), OVER_FETCH_MIN_CEILING);
        // Once the multiple clears the floor it governs.
        assert_eq!(over_fetch_ceiling(1_000, HUGE_TABLE), 64_000);
        // ... until the absolute cap does.
        assert_eq!(over_fetch_ceiling(5_000, HUGE_TABLE), OVER_FETCH_MAX_HITS);
        // A caller asking for more than the cap still gets its own k: the
        // ceiling bounds the over-fetch, never the request.
        let big = OVER_FETCH_MAX_HITS * 2;
        assert_eq!(over_fetch_ceiling(big, HUGE_TABLE), big);
        // The table is always the last word.
        assert_eq!(over_fetch_ceiling(10, 7), 7);
        assert_eq!(over_fetch_ceiling(0, 0), 0);
    }

    /// On a table too large for its row count to bound the join-size
    /// product, a search reports at most [`MAX_REPORTED_HITS`]. A small
    /// table never reaches this cap: its row count binds first.
    #[test]
    fn a_search_on_a_huge_table_reports_at_most_the_hit_cap() {
        let schema = Arc::new(Schema::new(vec![Field::new("a", DataType::Int64, false)]));
        let reported = |k, table_rows| top_k_statistics(&schema, k, table_rows).num_rows;
        assert_eq!(
            reported(usize::MAX, TABLE_PAST_THE_ROW_BOUND),
            Precision::Inexact(MAX_REPORTED_HITS)
        );
        assert_eq!(
            reported(SMALL_K, TABLE_PAST_THE_ROW_BOUND),
            Precision::Inexact(SMALL_K)
        );
        assert_eq!(
            reported(usize::MAX, SMALL_TABLE_ROWS as u64),
            Precision::Inexact(SMALL_TABLE_ROWS)
        );
    }

    #[test]
    fn arg_to_string_accepts_utf8_literal_rejects_int() {
        assert_eq!(
            arg_to_string(&lit("emb"), "column").expect("utf8 literal"),
            "emb"
        );
        assert!(arg_to_string(&lit(3_i64), "column").is_err());
    }

    #[test]
    fn arg_to_string_accepts_large_utf8_and_utf8_view() {
        let large = Expr::Literal(ScalarValue::LargeUtf8(Some("body".into())), None);
        assert_eq!(arg_to_string(&large, "column").expect("large utf8"), "body");
        let view = Expr::Literal(ScalarValue::Utf8View(Some("title".into())), None);
        assert_eq!(arg_to_string(&view, "column").expect("utf8 view"), "title");
    }

    #[test]
    fn arg_to_usize_accepts_int_rejects_negative_and_nonint() {
        assert_eq!(arg_to_usize(&lit(10_i64), "k").expect("int literal"), 10);
        assert!(arg_to_usize(&lit(-1_i64), "k").is_err());
        assert!(arg_to_usize(&lit("nope"), "k").is_err());
    }

    #[test]
    fn arg_to_usize_accepts_all_integer_widths() {
        let i32e = Expr::Literal(ScalarValue::Int32(Some(7)), None);
        let u64e = Expr::Literal(ScalarValue::UInt64(Some(8)), None);
        let u32e = Expr::Literal(ScalarValue::UInt32(Some(9)), None);
        assert_eq!(arg_to_usize(&i32e, "k").expect("i32"), 7);
        assert_eq!(arg_to_usize(&u64e, "k").expect("u64"), 8);
        assert_eq!(arg_to_usize(&u32e, "k").expect("u32"), 9);
    }

    #[test]
    fn output_schema_appends_score() {
        let s = Arc::new(Schema::new(vec![Field::new("a", DataType::Int64, true)]));
        let out = output_schema_with_score(&s);
        assert_eq!(out.fields().len(), 2);
        assert_eq!(out.field(1).name(), "score");
        assert_eq!(out.field(1).data_type(), &DataType::Float32);
    }

    /// [`validate_projection`] is the shared, resident-only (no I/O)
    /// projection-name check the search entry points run *before* any search,
    /// so a doomed projection fails fast. It resolves known names to output
    /// indices and rejects an unknown name with the exact `unknown column … in projection` message
    /// `resolve_hits_named` produces at materialization.
    #[test]
    fn validate_projection_rejects_unknown_and_resolves_known() {
        let output_schema = output_schema_with_score(&Arc::new(Schema::new(vec![
            Field::new("_id", DataType::Int64, false),
            Field::new("title", DataType::LargeUtf8, false),
        ])));
        let index_of = |name: &str| output_schema.index_of(name).ok();
        // score is appended after _id (0) and title (1).
        assert_eq!(
            validate_projection(&["_id", "score"], index_of, &output_schema).expect("valid"),
            vec![0, 2],
            "the engine-native _id + score pair resolves"
        );
        assert_eq!(
            validate_projection(&["title", "_id", "score"], index_of, &output_schema)
                .expect("known columns resolve"),
            vec![1, 0, 2],
            "known names resolve to their output-schema indices in order"
        );
        let err = validate_projection(&["title", "nope"], index_of, &output_schema)
            .expect_err("an unknown projected column must error");
        assert!(
            matches!(err, QueryError::InvalidQuery(_)),
            "expected InvalidQuery, got {err:?}"
        );
        let msg = err.to_string();
        assert!(
            msg.contains("unknown column") && msg.contains("in projection"),
            "message must name the unknown column and the projection, got {msg:?}"
        );
    }

    /// The pushed predicate binds to the function's output by bare column
    /// name — a table alias on the reference is dropped — and reports the
    /// columns it reads; a reference to a column the output lacks, or no
    /// filter at all, compiles to nothing.
    #[test]
    fn pushed_predicate_compiles_against_the_output_schema() {
        let out = output_schema_with_score(&Arc::new(Schema::new(vec![
            Field::new("_id", DataType::Int64, false),
            Field::new("title", DataType::LargeUtf8, false),
            Field::new("bucket", DataType::Int64, false),
        ])));
        // Literals arrive type-coerced from the planner (a `LargeUtf8`
        // column compares against a `LargeUtf8` literal), so the test hands
        // over the same shape.
        let qualified = [
            col("t.bucket").eq(lit(1_i64)),
            col("t.title").eq(lit(ScalarValue::LargeUtf8(Some("x".into())))),
        ];
        let predicate = PushedPredicate::compile(&qualified, &out).expect("compiles");
        let mut columns = predicate.columns.clone();
        columns.sort_unstable();
        assert_eq!(columns, vec![1, 2], "title and bucket, by output index");
        assert!(
            predicate
                .conjunction
                .column_refs()
                .iter()
                .all(|c| c.relation.is_none()),
            "qualifiers are stripped: {:?}",
            predicate.conjunction
        );
        // Bound to a projection carrying its columns, it evaluates.
        let projected = Arc::new(out.project(&[2, 1]).expect("project"));
        let bound = predicate.bind(&projected).expect("binds");
        let batch = RecordBatch::try_new(
            Arc::clone(&projected),
            vec![
                Arc::new(Int64Array::from(vec![1, 2, 1])) as ArrayRef,
                Arc::new(LargeStringArray::from(vec!["x", "x", "y"])) as ArrayRef,
            ],
        )
        .expect("batch");
        let mask = bound.mask(&batch).expect("mask");
        assert_eq!(
            (0..3).map(|i| mask.value(i)).collect::<Vec<_>>(),
            vec![true, false, false]
        );

        assert!(
            PushedPredicate::compile(&[], &out).is_none(),
            "nothing pushed"
        );
        assert!(
            PushedPredicate::compile(&[col("elsewhere").eq(lit(1_i64))], &out).is_none(),
            "a column the output lacks cannot be checked here"
        );
    }

    // ---- harness exercising resolve_hits_named / resolve_ids_arithmetic /
    //      resolve_columns through the public search methods ----

    fn fixed_list_f32(dim: usize) -> DataType {
        DataType::FixedSizeList(
            Arc::new(Field::new("item", DataType::Float32, true)),
            dim as i32,
        )
    }

    fn options_title_emb(dim: usize) -> SupertableOptions {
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

    fn build_batch(titles: &[&str], dim: usize, schema: Arc<Schema>) -> RecordBatch {
        let n = titles.len();
        let title_arr = LargeStringArray::from(titles.to_vec());
        let mut flat = Vec::<f32>::with_capacity(n * dim);
        for i in 0..n {
            for d in 0..dim {
                flat.push(if d == i % dim { 1.0 } else { 0.0 });
            }
        }
        let fsl = FixedSizeListArray::try_new(
            Arc::new(Field::new("item", DataType::Float32, true)),
            dim as i32,
            Arc::new(Float32Array::from(flat)) as ArrayRef,
            None,
        )
        .expect("FSL");
        RecordBatch::try_new(schema, vec![Arc::new(title_arr), Arc::new(fsl)]).expect("batch")
    }

    fn demo(dim: usize) -> Supertable {
        let st = Supertable::create(options_title_emb(dim)).expect("create");
        let mut w = st.writer().expect("writer");
        let schema = st.options().schema.clone();
        w.append(&build_batch(
            &["rust async", "python data", "rust systems", "go routines"],
            dim,
            schema,
        ))
        .expect("append");
        w.commit().expect("commit");
        st
    }

    #[test]
    fn resolve_hits_named_id_only_takes_arithmetic_fast_path() {
        // `_id`-only projection drives resolve_hits_named → the
        // resolve_ids_arithmetic no-I/O fast path (single contiguous
        // span: id_max - id_min + 1 == n_docs).
        let st = demo(16);
        let batches = st
            .reader()
            .expect("reader")
            .bm25_search(
                "title",
                "rust",
                10,
                Bm25SearchOptions::new().with_mode(BoolMode::Or),
                Some(&["_id"]),
            )
            .expect("bm25_search _id");
        let b = &batches[0];
        assert_eq!(b.num_columns(), 1);
        assert_eq!(b.schema().field(0).name(), "_id");
        assert_eq!(b.num_rows(), 2, "two docs contain 'rust'");
    }

    #[test]
    fn resolve_hits_named_default_is_id_and_score() {
        // `None` projection is the engine-native `_id` + `score` pair.
        let st = demo(16);
        let batches = st
            .reader()
            .expect("reader")
            .bm25_search(
                "title",
                "rust",
                10,
                Bm25SearchOptions::new().with_mode(BoolMode::Or),
                None,
            )
            .expect("bm25_search default");
        let b = &batches[0];
        assert_eq!(b.num_columns(), 2);
        assert_eq!(b.schema().field(0).name(), "_id");
        assert_eq!(b.schema().field(1).name(), "score");
    }

    #[test]
    fn resolve_hits_named_scalar_column_decodes_via_resolve_columns() {
        // Naming a scalar column (`title`) forces resolve_columns to
        // decode the column bytes; `score` synthesized alongside.
        let st = demo(16);
        let batches = st
            .reader()
            .expect("reader")
            .bm25_search(
                "title",
                "rust",
                10,
                Bm25SearchOptions::new().with_mode(BoolMode::Or),
                Some(&["_id", "title", "score"]),
            )
            .expect("bm25_search title");
        let b = &batches[0];
        assert_eq!(b.num_columns(), 3);
        let titles = b
            .column(1)
            .as_any()
            .downcast_ref::<LargeStringArray>()
            .expect("title col");
        for i in 0..titles.len() {
            assert!(titles.value(i).contains("rust"));
        }
    }

    #[test]
    fn resolve_hits_named_unknown_column_errors() {
        let st = demo(16);
        let res = st.reader().expect("reader").bm25_search(
            "title",
            "rust",
            10,
            Bm25SearchOptions::new().with_mode(BoolMode::Or),
            Some(&["nope"]),
        );
        assert!(res.is_err(), "unknown projected column must error");
    }

    #[test]
    fn resolve_hits_named_empty_hits_returns_empty_batch() {
        let st = demo(16);
        let batches = st
            .reader()
            .expect("reader")
            .bm25_search(
                "title",
                "nonexistentterm",
                10,
                Bm25SearchOptions::new().with_mode(BoolMode::Or),
                Some(&["_id"]),
            )
            .expect("bm25_search empty");
        let total: usize = batches.iter().map(RecordBatch::num_rows).sum();
        assert_eq!(total, 0);
    }

    // ---- resolve_hits direct: projection branches that the named
    //      wrapper never reaches (score-only, empty projection) ----

    /// Two hits against the demo superfile, with deliberately distinct
    /// scores so the synthesized `score` column can be checked.
    fn two_hits(reader: &SupertableReader) -> Vec<SuperfileHit> {
        let entry = Arc::clone(&reader.manifest().superfiles[0]);
        vec![
            SuperfileHit {
                superfile: entry.uri,
                local_doc_id: 0,
                score: 1.5,
                stable_id: None,
            },
            SuperfileHit {
                superfile: entry.uri,
                local_doc_id: (entry.n_docs - 1) as u32,
                score: 0.5,
                stable_id: None,
            },
        ]
    }

    #[test]
    fn resolve_hits_score_only_synthesizes_score_without_decoding_scalars() {
        // Projecting just the trailing `score` index decodes no scalar
        // columns (the cost-first "open no readers" branch): `needed`
        // is empty, `score` is synthesized straight from the hits.
        let st = demo(16);
        let reader = st.reader().expect("reader");
        let hits = two_hits(&reader);
        let scalar_schema = reader.manifest().scalar_schema();
        let output_schema = output_schema_with_score(&scalar_schema);
        let score_idx = scalar_schema.fields().len();

        let batch = reader
            .block_on(resolve_hits(
                &reader,
                &hits,
                &scalar_schema,
                &output_schema,
                Some(&[score_idx]),
            ))
            .expect("score-only resolve");

        assert_eq!(batch.num_columns(), 1);
        assert_eq!(batch.schema().field(0).name(), SCORE_COLUMN);
        assert_eq!(batch.num_rows(), hits.len());
        let scores = batch
            .column(0)
            .as_any()
            .downcast_ref::<Float32Array>()
            .expect("score col");
        assert_eq!(scores.value(0), 1.5);
        assert_eq!(scores.value(1), 0.5);
    }

    #[test]
    fn resolve_hits_none_projection_returns_all_scalar_columns_and_score() {
        // `projection: None` (distinct from `resolve_hits_named`'s
        // `_id`+`score` default) materializes every scalar column plus
        // the trailing synthesized `score`, in schema order.
        let st = demo(16);
        let reader = st.reader().expect("reader");
        let mut hits = two_hits(&reader);
        reader
            .block_on(
                crate::supertable::query::dispatch::attach_stable_ids_to_hits(&reader, &mut hits),
            )
            .expect("stamp stable ids before scalar resolution");
        let scalar_schema = reader.manifest().scalar_schema();
        let output_schema = output_schema_with_score(&scalar_schema);

        let batch = reader
            .block_on(resolve_hits(
                &reader,
                &hits,
                &scalar_schema,
                &output_schema,
                None,
            ))
            .expect("none-projection resolve");

        assert_eq!(batch.num_columns(), output_schema.fields().len());
        assert_eq!(batch.num_rows(), hits.len());
        let last = batch.num_columns() - 1;
        assert_eq!(batch.schema().field(last).name(), SCORE_COLUMN);
        assert_eq!(batch.schema().field(0).name(), "_id");
    }

    #[test]
    fn resolve_hits_empty_projection_preserves_hit_row_count() {
        // A zero-column projection (the `COUNT(*)` shape) emits no
        // columns but must still report `hits.len()` rows — the
        // `with_row_count` path.
        let st = demo(16);
        let reader = st.reader().expect("reader");
        let hits = two_hits(&reader);
        let scalar_schema = reader.manifest().scalar_schema();
        let output_schema = output_schema_with_score(&scalar_schema);

        let batch = reader
            .block_on(resolve_hits(
                &reader,
                &hits,
                &scalar_schema,
                &output_schema,
                Some(&[]),
            ))
            .expect("empty-projection resolve");

        assert_eq!(batch.num_columns(), 0);
        assert_eq!(batch.num_rows(), hits.len());
    }

    // ---- resolve_ids_arithmetic direct: the no-I/O span arithmetic
    //      and its fallback when the span check can't apply ----

    /// FTS-only table (no vector column): commits stay id-ordered, so the
    /// span-arithmetic fast path applies. Vector commits are cell-packed
    /// (`MultiCellIvf`, Parquet reordered by cell) and are covered by
    /// [`resolve_ids_arithmetic_declines_cell_packed_vector_superfiles`].
    fn demo_fts_only() -> Supertable {
        let pool = Arc::new(
            ThreadPoolBuilder::new()
                .num_threads(1)
                .build()
                .expect("pool"),
        );
        let schema = Arc::new(Schema::new(vec![Field::new(
            "title",
            DataType::LargeUtf8,
            false,
        )]));
        let opts = SupertableOptions::new(schema.clone(), vec![FtsConfig::new("title")], vec![])
            .expect("valid options")
            .with_writer_pool(pool);
        let st = Supertable::create(opts).expect("create");
        let mut w = st.writer().expect("writer");
        let titles = LargeStringArray::from(vec![
            "rust async",
            "python data",
            "rust systems",
            "go routines",
        ]);
        let batch =
            RecordBatch::try_new(schema, vec![Arc::new(titles) as ArrayRef]).expect("batch");
        w.append(&batch).expect("append");
        w.commit().expect("commit");
        st
    }

    #[test]
    fn resolve_ids_arithmetic_maps_local_ids_via_manifest_span() {
        // Single contiguous id-ordered commit => `id_max - id_min + 1 ==
        // n_docs`, so row `local` resolves to `id_min + local` with no file
        // read.
        let st = demo_fts_only();
        let reader = st.reader().expect("reader");
        let entry = Arc::clone(&reader.manifest().superfiles[0]);
        let last = (entry.n_docs - 1) as u32;
        let hits = vec![
            SuperfileHit {
                superfile: entry.uri,
                local_doc_id: 0,
                score: 0.0,
                stable_id: None,
            },
            SuperfileHit {
                superfile: entry.uri,
                local_doc_id: last,
                score: 0.0,
                stable_id: None,
            },
        ];

        let batch = resolve_ids_arithmetic(&reader, &hits)
            .expect("contiguous span => Some")
            .expect("ok batch");
        assert_eq!(batch.num_columns(), 1);
        assert_eq!(batch.schema().field(0).name(), "_id");
        let ids = batch
            .column(0)
            .as_any()
            .downcast_ref::<Decimal128Array>()
            .expect("decimal id col");
        assert_eq!(ids.value(0), entry.id_min);
        assert_eq!(ids.value(1), entry.id_min + i128::from(last));
    }

    #[test]
    fn resolve_ids_arithmetic_declines_cell_packed_vector_superfiles() {
        // Vector commits write cell-packed MultiCell superfiles whose Parquet
        // rows are cell-ordered, not id-ordered — span arithmetic must bail
        // to the id-page read even though the id span looks contiguous.
        let st = demo(16);
        let reader = st.reader().expect("reader");
        let entry = Arc::clone(&reader.manifest().superfiles[0]);
        assert_eq!(entry.vector_layout, VectorLayout::MultiCellIvf);
        let hits = vec![SuperfileHit {
            superfile: entry.uri,
            local_doc_id: 0,
            score: 0.0,
            stable_id: None,
        }];
        assert!(
            resolve_ids_arithmetic(&reader, &hits).is_none(),
            "cell-packed superfiles must fall back to the id-page read",
        );
    }

    #[test]
    fn resolve_ids_arithmetic_returns_none_when_superfile_absent() {
        // A hit naming a superfile not in the manifest fails the
        // lookup, so arithmetic bails to `None` and the caller falls
        // back to the id-page read.
        let st = demo(16);
        let reader = st.reader().expect("reader");
        let hits = vec![SuperfileHit {
            superfile: SuperfileUri::new_v4(),
            local_doc_id: 0,
            score: 0.0,
            stable_id: None,
        }];
        assert!(
            resolve_ids_arithmetic(&reader, &hits).is_none(),
            "unknown superfile must abandon the arithmetic fast path",
        );
    }

    // ---- take_rows_object_store: the cold/object-store row-resolution
    //      path, exercised directly against an in-memory object store ----

    /// Titles for the standalone superfile the cold-path tests stream
    /// rows out of. Five rows so a sub-selection genuinely skips some.
    const TITLES: [&str; 5] = ["alpha", "bravo", "charlie", "delta", "echo"];

    /// Build a standalone superfile (id + `title` scalar columns, no
    /// indexes) whose `title` rows are [`TITLES`], in row order.
    fn titled_superfile_bytes() -> Bytes {
        let schema: Arc<Schema> = Arc::new(Schema::new(vec![
            decimal128_id_field("doc_id"),
            Field::new("title", DataType::LargeUtf8, false),
        ]));
        let opts = BuilderOptions::new(schema.clone(), "doc_id", vec![], vec![]);
        let mut b = SuperfileBuilder::new(opts).expect("builder");
        let ids = decimal128_ids(0..TITLES.len() as u64);
        let title = LargeStringArray::from(TITLES.to_vec());
        let batch = RecordBatch::try_new(schema, vec![Arc::new(ids), Arc::new(title)])
            .expect("build batch");
        b.add_batch(&batch, &[]).expect("add_batch");
        Bytes::from(b.finish().expect("finish builder"))
    }

    /// Open `bytes` eagerly just to read the parquet schema + row count
    /// that the cold path passes to [`take_rows_object_store`].
    fn schema_and_n_docs(bytes: &Bytes) -> (SchemaRef, u64) {
        let reader = SuperfileReader::open(bytes.clone()).expect("open");
        (Arc::clone(reader.schema()), reader.n_docs())
    }

    /// Put `bytes` into a fresh in-memory object store and return the
    /// handle + path the cold reader will range-GET against.
    async fn object_store_with(bytes: &Bytes) -> (Arc<dyn ObjectStore>, ObjPath) {
        let store: Arc<dyn ObjectStore> = Arc::new(memory::InMemory::new());
        let path = ObjPath::from("data/seg.sf.parquet");
        store
            .put(&path, PutPayload::from_bytes(bytes.clone()))
            .await
            .expect("put superfile into object store");
        (store, path)
    }

    /// Downcast the single returned `title` column to a string array.
    fn titles_of(batch: &RecordBatch) -> Vec<String> {
        let arr = batch
            .column(0)
            .as_any()
            .downcast_ref::<LargeStringArray>()
            .expect("title col");
        (0..arr.len()).map(|i| arr.value(i).to_string()).collect()
    }

    /// A take whose prefetch lacks bytes its decode reads falls back to
    /// streaming through the source, returns the same rows, and is counted.
    #[tokio::test]
    async fn a_take_reading_outside_its_prefetch_falls_back_and_is_counted() {
        let bytes = titled_superfile_bytes();
        let source: Arc<dyn LazyByteSource> = Arc::new(RecordingSource::new(bytes));
        let reader = SuperfileReader::open_lazy(source).await.expect("open lazy");
        let metadata = reader
            .parquet_metadata_with_page_index()
            .await
            .expect("metadata");
        let root = reader.schema().index_of("title").expect("title");
        let mut prefetch =
            take_prefetch_spans(&metadata, &[0, 3], &[root], u64::MAX, 0).expect("spans");
        let take = |prefetch| {
            take_prefetched(
                &reader,
                Source::Lazy(reader.byte_source()),
                Arc::clone(&metadata),
                prefetch,
                &[3, 0],
                &["title"],
                None,
                None,
            )
        };
        let before = take_prefetch_fallbacks();
        let whole = take(Some(prefetch.clone())).await.expect("take");
        assert_eq!(titles_of(&whole), vec!["delta", "alpha"]);
        assert_eq!(
            take_prefetch_fallbacks(),
            before,
            "a whole prefetch decodes"
        );

        // A prefetch missing its last span cannot decode on its own.
        let last = prefetch.spans.pop().expect("a span");
        prefetch.spans.push(last.start..last.end - 1);
        let partial = take(Some(prefetch)).await.expect("take");
        assert_eq!(partial, whole);
        assert!(
            take_prefetch_fallbacks() > before,
            "the fallback is counted"
        );
    }

    /// A source that holds each read for a moment and counts the reads in flight at once.
    struct HeldReadsSource {
        blob: Bytes,
        in_flight: AtomicUsize,
        most: AtomicUsize,
    }

    #[async_trait]
    impl LazyByteSource for HeldReadsSource {
        fn size(&self) -> u64 {
            self.blob.len() as u64
        }

        async fn range(&self, start: u64, len: u64) -> Result<Bytes, LazyByteSourceError> {
            let now = self.in_flight.fetch_add(1, Ordering::SeqCst) + 1;
            self.most.fetch_max(now, Ordering::SeqCst);
            tokio::time::sleep(Duration::from_millis(20)).await;
            self.in_flight.fetch_sub(1, Ordering::SeqCst);
            Ok(self.blob.slice(start as usize..(start + len) as usize))
        }

        fn try_get_range_sync(&self, _start: u64, _len: u64) -> Option<Bytes> {
            None
        }
    }

    /// Spans the one-wave take test splits its prefetch into: more than the old cap of 16.
    const ONE_WAVE_SPANS: usize = 100;

    /// A take whose prefetch is many spans sends them all at once: one round trip to the store,
    /// not one per handful.
    #[tokio::test]
    async fn a_take_sends_its_prefetch_spans_in_one_wave() {
        // The titled superfile's take of rows 3 and 0, its prefetch cut into ONE_WAVE_SPANS
        // pieces over a source that holds each read:
        // - every piece is in flight at once;
        // - the rows are the take's, whether or not its decode found them in the pieces.
        // This test pins a take's prefetch to one wave.
        let bytes = titled_superfile_bytes();
        let source = Arc::new(HeldReadsSource {
            blob: bytes,
            in_flight: AtomicUsize::new(0),
            most: AtomicUsize::new(0),
        });
        let reader = SuperfileReader::open_lazy(Arc::clone(&source) as Arc<dyn LazyByteSource>)
            .await
            .expect("open lazy");
        let metadata = reader
            .parquet_metadata_with_page_index()
            .await
            .expect("metadata");
        let root = reader.schema().index_of("title").expect("title");
        let mut prefetch =
            take_prefetch_spans(&metadata, &[0, 3], &[root], u64::MAX, 0).expect("spans");
        let (start, end) = (
            prefetch.spans.first().expect("a span").start,
            prefetch.spans.last().expect("a span").end,
        );
        let piece = (end - start).div_ceil(ONE_WAVE_SPANS as u64).max(1);
        prefetch.spans = (start..end)
            .step_by(piece as usize)
            .map(|at| at..(at + piece).min(end))
            .collect();
        assert!(prefetch.spans.len() > 16, "more spans than the old cap");
        source.most.store(0, Ordering::SeqCst);
        let batch = take_prefetched(
            &reader,
            Source::Lazy(reader.byte_source()),
            Arc::clone(&metadata),
            Some(prefetch.clone()),
            &[3, 0],
            &["title"],
            None,
            None,
        )
        .await
        .expect("take");
        assert_eq!(titles_of(&batch), vec!["delta", "alpha"]);
        assert!(
            source.most.load(Ordering::SeqCst) >= prefetch.spans.len(),
            "{} of {} spans in flight at once",
            source.most.load(Ordering::SeqCst),
            prefetch.spans.len()
        );
    }

    /// The row of `rating` that holds its only null.
    const RATING_NULL_ROW: i64 = 1;

    /// A take reads a column only in the row groups where it varies: in the
    /// others the footer's exact min == max is every row's value. The rows,
    /// in request order and with repeats, match the column's own.
    #[tokio::test]
    async fn a_take_serves_constant_row_groups_from_statistics() {
        let schema: Arc<Schema> = Arc::new(Schema::new(vec![
            decimal128_id_field("doc_id"),
            Field::new("day", DataType::Int64, false),
            Field::new("views", DataType::Int64, false),
            Field::new("rating", DataType::Int64, true),
        ]));
        let mut opts = BuilderOptions::new(schema.clone(), "doc_id", vec![], vec![]);
        opts.row_group_size = 1000;
        let mut b = SuperfileBuilder::new(opts).expect("builder");
        // `day` is constant in the first and last row groups only.
        let day = |i: i64| match i {
            0..1000 => 7,
            1000..2000 => i % 3,
            _ => 9,
        };
        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(decimal128_ids(0..3000)),
                Arc::new(Int64Array::from_iter_values((0..3000).map(day))),
                Arc::new(Int64Array::from_iter_values((0..3000).map(|i| i * 10))),
                // Equal minimum and maximum everywhere, with a null in the
                // first row group.
                Arc::new(Int64Array::from_iter(
                    (0..3000).map(|i| (i != RATING_NULL_ROW).then_some(7)),
                )),
            ],
        )
        .expect("build batch");
        b.add_batch(&batch, &[]).expect("add_batch");
        let bytes = Bytes::from(b.finish().expect("finish"));
        // A reader over its own recording source, with its footer and page
        // index loaded, and the ranges it has read so far.
        let open = || async {
            let source = Arc::new(RecordingSource::new(bytes.clone()));
            let reader = SuperfileReader::open_lazy(Arc::clone(&source) as Arc<dyn LazyByteSource>)
                .await
                .expect("open lazy");
            let metadata = reader
                .parquet_metadata_with_page_index()
                .await
                .expect("metadata");
            let read = source.ranges().len();
            (source, reader, metadata, read)
        };
        let (source, reader, metadata, _) = open().await;
        let (_, constant) =
            constant_row_groups(&metadata, reader.schema(), "day").expect("statistics");
        assert_eq!(constant, vec![true, false, true]);
        assert!(
            constant_row_groups(&metadata, reader.schema(), "views")
                .expect("statistics")
                .1
                .iter()
                .all(|c| !c)
        );

        let ids = [2500u32, 10, 1500, 10, 1001];
        let batch = take_rows_byte_source(&reader, &ids, &["day", "views"], None, None)
            .await
            .expect("take");
        let column = |name: &str| -> Vec<i64> {
            batch
                .column_by_name(name)
                .expect("column")
                .as_any()
                .downcast_ref::<Int64Array>()
                .expect("int64")
                .values()
                .to_vec()
        };
        let want_day: Vec<i64> = ids.iter().map(|&i| day(i64::from(i))).collect();
        let want_views: Vec<i64> = ids.iter().map(|&i| i64::from(i) * 10).collect();
        assert_eq!(column("day"), want_day);
        assert_eq!(column("views"), want_views);
        assert_eq!(
            batch
                .schema()
                .field_with_name("day")
                .expect("day")
                .data_type(),
            &DataType::Int64
        );

        // `day` alone in its constant row groups reads nothing past the
        // footer and page index.
        let read = source.ranges().len();
        let constant_ids = [2500u32, 10, 999];
        let days = take_rows_byte_source(&reader, &constant_ids, &["day"], None, None)
            .await
            .expect("take");
        assert_eq!(
            days.column(0)
                .as_any()
                .downcast_ref::<Int64Array>()
                .expect("int64")
                .values()
                .to_vec(),
            vec![9, 7, 7]
        );
        assert_eq!(
            source.ranges().len(),
            read,
            "a constant take reads no column"
        );

        // Columns reading the same rows read them together: with `day`
        // served from the footer, `views` and `doc_id` read the same ranges
        // as a take of those two alone.
        let ranges_of = |names: &'static [&'static str]| {
            let open = &open;
            async move {
                let (source, reader, _, read) = open().await;
                take_rows_byte_source(&reader, &constant_ids, names, None, None)
                    .await
                    .expect("take");
                source.ranges().split_off(read)
            }
        };
        let together = ranges_of(&["views", "doc_id"]).await;
        assert!(!together.is_empty());
        assert_eq!(ranges_of(&["day", "views", "doc_id"]).await, together);

        // A row group holding a null is not constant though its minimum
        // and maximum agree: its null row stays null, read from the column.
        let rating = |ids: &[u32]| {
            let open = &open;
            let ids = ids.to_vec();
            async move {
                let (source, reader, _, read) = open().await;
                let batch = take_rows_byte_source(&reader, &ids, &["rating"], None, None)
                    .await
                    .expect("take");
                let column = batch
                    .column(0)
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .expect("int64")
                    .iter()
                    .collect::<Vec<_>>();
                (column, source.ranges().len() - read)
            }
        };
        let (null_row, reads) = rating(&[RATING_NULL_ROW as u32]).await;
        assert_eq!(null_row, vec![None]);
        assert!(reads > 0, "the null row's row group is read");
        let (constant_row, reads) = rating(&[1500]).await;
        assert_eq!(constant_row, vec![Some(7)]);
        assert_eq!(
            reads, 0,
            "a row group without nulls is served from statistics"
        );
    }

    /// The bytes of a `Decimal128` value.
    const DECIMAL128_BYTES: usize = 16;

    /// A footer whose decimal minimum or maximum is empty, or wider than the
    /// decimal, leaves the column without constant row groups rather than
    /// panicking in Parquet's statistics converter, as a column that reads
    /// it as a dictionary of decimals does; one of the decimal's width still
    /// reads.
    #[test]
    fn malformed_decimal_statistics_are_not_constant() {
        let schema = Schema::new(vec![decimal128_id_field("doc_id")]);
        let dictionary = Schema::new(vec![Field::new(
            "doc_id",
            DataType::Dictionary(
                Box::new(DataType::Int32),
                Box::new(DataType::Decimal128(38, 0)),
            ),
            false,
        )]);
        let descr = Arc::new(
            ArrowSchemaConverter::new()
                .convert(&schema)
                .expect("parquet schema"),
        );
        let metadata = |min: Vec<u8>| {
            let stats = ParquetStatistics::fixed_len_byte_array(
                Some(FixedLenByteArray::from(min)),
                Some(FixedLenByteArray::from(vec![0u8; DECIMAL128_BYTES])),
                None,
                Some(0),
                false,
            );
            let column = ColumnChunkMetaData::builder(descr.column(0))
                .set_statistics(stats)
                .build()
                .expect("column");
            let row_group = RowGroupMetaData::builder(Arc::clone(&descr))
                .set_num_rows(1)
                .set_column_metadata(vec![column])
                .build()
                .expect("row group");
            ParquetMetaData::new(
                FileMetaData::new(0, 1, None, None, Arc::clone(&descr), None),
                vec![row_group],
            )
        };
        for min in [Vec::new(), vec![0u8; DECIMAL128_BYTES + 1]] {
            let len = min.len();
            let metadata = metadata(min);
            assert!(
                constant_row_groups(&metadata, &schema, "doc_id").is_none(),
                "a {len}-byte minimum"
            );
            assert!(
                constant_row_groups(&metadata, &dictionary, "doc_id").is_none(),
                "a {len}-byte minimum of a dictionary"
            );
        }
        let (_, constant) =
            constant_row_groups(&metadata(vec![0u8; DECIMAL128_BYTES]), &schema, "doc_id")
                .expect("statistics");
        assert_eq!(constant, vec![true]);
    }

    /// A take reserves its prefetch from the connection's budget and gives it
    /// back when done; with no room there it streams instead. With no room
    /// under the cache's write-behind cap it still prefetches. The same rows
    /// either way.
    #[tokio::test]
    async fn a_take_without_room_streams_the_same_rows() {
        let source = Superfile::new(titled_superfile_bytes(), false);
        let reader = SuperfileReader::open_lazy(Arc::clone(&source) as Arc<dyn LazyByteSource>)
            .await
            .expect("open lazy");
        let metadata = reader
            .parquet_metadata_with_page_index()
            .await
            .expect("metadata");
        let root = reader.schema().index_of("title").expect("title");
        let spans = take_prefetch_spans(&metadata, &[0, 3], &[root], u64::MAX, 0);
        let take = |budget| {
            let (reader, metadata, spans) = (&reader, Arc::clone(&metadata), spans.clone());
            async move {
                take_prefetched(
                    reader,
                    Source::Lazy(reader.byte_source()),
                    metadata,
                    spans,
                    &[3, 0],
                    &["title"],
                    None,
                    Some(&budget),
                )
                .await
                .expect("take")
            }
        };

        let roomy = ConnectionMemoryBudget::measured();
        let batch = take(Arc::clone(&roomy)).await;
        assert_eq!(titles_of(&batch), vec!["delta", "alpha"]);
        assert!(roomy.peak() > 0, "the prefetch was reserved");
        assert_eq!(roomy.used_bytes(), 0, "and given back");

        let full = ConnectionMemoryBudget::with_limit(1);
        assert_eq!(take(Arc::clone(&full)).await, batch);
        assert_eq!(full.peak(), 0, "no room in the budget: nothing reserved");

        source.has_room.store(false, Ordering::Relaxed);
        let roomy = ConnectionMemoryBudget::measured();
        assert_eq!(take(Arc::clone(&roomy)).await, batch);
        assert!(roomy.peak() > 0, "no room in the cache: still prefetched");
    }

    #[tokio::test]
    async fn take_rows_object_store_streams_rows_in_caller_rank_order() {
        // Out-of-order ids: rows are decoded sorted but ranked back into
        // the caller's order, so output row i is the i-th requested id.
        let bytes = titled_superfile_bytes();
        let (schema, n_docs) = schema_and_n_docs(&bytes);
        let (store, path) = object_store_with(&bytes).await;

        let batch = take_rows_object_store(
            store,
            path,
            Some(bytes.len() as u64),
            &schema,
            n_docs,
            &[2, 0, 3],
            &["title"],
        )
        .await
        .expect("take rows");

        assert_eq!(batch.num_columns(), 1);
        assert_eq!(batch.schema().field(0).name(), "title");
        assert_eq!(titles_of(&batch), vec!["charlie", "alpha", "delta"]);
    }

    #[tokio::test]
    async fn take_rows_object_store_ranks_back_duplicate_ids() {
        // The same id requested twice must appear twice in the output —
        // rows are decoded once (distinct) and gathered back per request.
        let bytes = titled_superfile_bytes();
        let (schema, n_docs) = schema_and_n_docs(&bytes);
        let (store, path) = object_store_with(&bytes).await;

        let batch = take_rows_object_store(
            store,
            path,
            Some(bytes.len() as u64),
            &schema,
            n_docs,
            &[1, 1, 0],
            &["title"],
        )
        .await
        .expect("take rows");

        assert_eq!(titles_of(&batch), vec!["bravo", "bravo", "alpha"]);
    }

    #[tokio::test]
    async fn take_rows_object_store_discovers_size_when_file_size_none() {
        // `None` file_size omits the `with_file_size` shortcut, so the
        // parquet reader discovers the size itself — same rows out.
        let bytes = titled_superfile_bytes();
        let (schema, n_docs) = schema_and_n_docs(&bytes);
        let (store, path) = object_store_with(&bytes).await;

        let batch = take_rows_object_store(store, path, None, &schema, n_docs, &[4], &["title"])
            .await
            .expect("take rows");

        assert_eq!(titles_of(&batch), vec!["echo"]);
    }

    #[tokio::test]
    async fn take_rows_object_store_empty_ids_returns_empty_batch() {
        let bytes = titled_superfile_bytes();
        let (schema, n_docs) = schema_and_n_docs(&bytes);
        let (store, path) = object_store_with(&bytes).await;

        let batch = take_rows_object_store(
            store,
            path,
            Some(bytes.len() as u64),
            &schema,
            n_docs,
            &[],
            &["title"],
        )
        .await
        .expect("empty ids");

        assert_eq!(batch.num_rows(), 0);
        assert_eq!(batch.schema().field(0).name(), "title");
    }

    /// A projection naming only columns this file predates resolves to no
    /// columns at all. There is nothing to read, but the batch still has to
    /// report the rows the caller asked for: it null-fills to that count, and
    /// a batch saying it has none drops the hits instead.
    ///
    /// On the cold path specifically. The resident reader has its own arm for
    /// this, and a `memory://` table only ever takes that one, so a search
    /// through the public API cannot reach here — this is the path an
    /// object-store or cache-cold read uses, which is the one production
    /// takes.
    #[tokio::test]
    async fn take_rows_object_store_empty_projection_keeps_the_row_count() {
        let bytes = titled_superfile_bytes();
        let (schema, n_docs) = schema_and_n_docs(&bytes);
        let (store, path) = object_store_with(&bytes).await;
        let ids: Vec<u32> = (0..n_docs as u32).collect();

        let batch = take_rows_object_store(
            store,
            path,
            Some(bytes.len() as u64),
            &schema,
            n_docs,
            &ids,
            &[],
        )
        .await
        .expect("a projection of no columns is a batch of no columns");

        assert_eq!(batch.num_columns(), 0, "nothing was asked for");
        assert_eq!(
            batch.num_rows(),
            ids.len(),
            "the rows asked for are still counted, so the caller null-fills them"
        );
    }

    #[tokio::test]
    async fn take_rows_object_store_out_of_range_id_errors() {
        let bytes = titled_superfile_bytes();
        let (schema, n_docs) = schema_and_n_docs(&bytes);
        let (store, path) = object_store_with(&bytes).await;

        let err = take_rows_object_store(
            store,
            path,
            Some(bytes.len() as u64),
            &schema,
            n_docs,
            &[n_docs as u32],
            &["title"],
        )
        .await
        .expect_err("doc id past n_docs must error");
        assert!(
            err.to_string().contains("out of range"),
            "expected an out-of-range error, got {err}",
        );
    }

    #[tokio::test]
    async fn take_rows_object_store_unknown_column_errors() {
        let bytes = titled_superfile_bytes();
        let (schema, n_docs) = schema_and_n_docs(&bytes);
        let (store, path) = object_store_with(&bytes).await;

        let err = take_rows_object_store(
            store,
            path,
            Some(bytes.len() as u64),
            &schema,
            n_docs,
            &[0],
            &["nope"],
        )
        .await
        .expect_err("unknown column must error");
        assert!(
            err.to_string().contains("unknown column"),
            "expected an unknown-column error, got {err}",
        );
    }

    // ---- resolve_columns cold path: lazy (object-store) readers ----
    //
    // `demo()` keeps superfile bytes resident, so its readers are warm
    // and `resolve_columns` only ever takes the rayon decode branch. To
    // drive the cold branch (lazy readers → `take_rows_object_store`),
    // commit to durable storage, then *reopen* with a lazy disk cache:
    // the reopened handle's in-memory tier is empty, so every read cold-
    // fetches a lazy reader from object storage.

    /// Commit four titled docs to `storage` via a throwaway producer.
    fn commit_titles_to(storage: &Arc<dyn StorageProvider>) {
        let pool = Arc::new(
            ThreadPoolBuilder::new()
                .num_threads(1)
                .build()
                .expect("single writer pool"),
        );
        let producer = Supertable::create(
            default_supertable_options()
                .with_storage(Arc::clone(storage))
                .with_writer_pool(pool),
        )
        .expect("create producer");
        let mut w = producer.writer().expect("writer");
        w.append(&build_title_batch(&["rust async", "python data"]))
            .expect("first append");
        sleep(ID_GAP_WAIT);
        w.append(&build_title_batch(&["rust systems", "go routines"]))
            .expect("second append");
        w.commit().expect("commit");
        let reader = producer.reader().expect("reader");
        let entry = reader
            .manifest()
            .superfiles
            .first()
            .expect("one committed superfile");
        assert!(
            row_id_from_manifest_entry(entry, 0).is_none(),
            "fixture must force a gapped id span"
        );
    }

    /// A hit set spanning a gapped file and a contiguous one arrives part
    /// stamped (the contiguous file's hits get their id by arithmetic when
    /// tagged), so stamping reads `_id` for the gapped file's hits alone.
    /// Every hit must still end up with its own row's id: the term's ids
    /// equal a scan's.
    #[test]
    fn stamp_stable_ids_over_gapped_and_contiguous_files_matches_a_scan() {
        let dir = TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("storage"));
        commit_titles_to(&storage);
        let st = Supertable::open(default_supertable_options().with_storage(Arc::clone(&storage)))
            .expect("open");
        let mut w = st.writer().expect("writer");
        w.append(&build_title_batch(&["rust tooling", "java beans"]))
            .expect("append");
        w.commit().expect("commit");
        let reader = st.reader().expect("reader");
        let spans: Vec<bool> = reader
            .manifest()
            .superfiles
            .iter()
            .map(|e| row_id_from_manifest_entry(e, 0).is_some())
            .collect();
        assert_eq!(
            spans.len(),
            2,
            "one gapped file and one contiguous file, got {spans:?}"
        );
        assert!(
            spans.contains(&true) && spans.contains(&false),
            "one gapped file and one contiguous file, got {spans:?}"
        );

        // Each hit's title is read at its own (superfile, local), which the
        // stamp does not touch, so a pair holds only if the id is that row's.
        let hits = reader
            .token_match("title", "rust", BoolMode::And)
            .expect("token_match");
        let titles = reader
            .block_on(resolve_columns(&reader, &hits, &["title"]))
            .expect("read titles");
        let titles = titles
            .column(0)
            .as_any()
            .downcast_ref::<LargeStringArray>()
            .expect("title");
        let mut matched: Vec<(String, i128)> = hits
            .iter()
            .enumerate()
            .map(|(i, h)| (titles.value(i).to_string(), h.stable_id.expect("stamped")))
            .collect();
        matched.sort_unstable();
        let mut scanned: Vec<(String, i128)> = reader
            .query_sql("SELECT title, _id FROM supertable WHERE title LIKE '%rust%'")
            .expect("scan")
            .iter()
            .flat_map(|b| {
                let titles = b
                    .column(0)
                    .as_any()
                    .downcast_ref::<LargeStringArray>()
                    .expect("title");
                let ids = b
                    .column(1)
                    .as_any()
                    .downcast_ref::<Decimal128Array>()
                    .expect("decimal `_id`");
                (0..b.num_rows())
                    .map(|i| (titles.value(i).to_string(), ids.value(i)))
                    .collect::<Vec<_>>()
            })
            .collect();
        scanned.sort_unstable();
        assert_eq!(scanned.len(), 3, "rust is in three rows");
        assert_eq!(matched, scanned, "each hit carries its own row's `_id`");
    }

    /// Stamping reads `_id` only for the hits that lack one. A hit that has
    /// one keeps it even when the call must read the `_id` column for another
    /// hit: its local can be a cell-postings position rather than a Parquet
    /// row, so reading `_id` there would replace a right id with a wrong one.
    #[test]
    fn stamp_stable_ids_reads_only_the_hits_without_an_id() {
        /// An id no row holds, so a hit still carrying it was left alone.
        const KEPT_ID: i128 = -7;
        let dir = TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("storage"));
        commit_titles_to(&storage);
        let st =
            Supertable::open(default_supertable_options().with_storage(storage)).expect("open");
        let reader = st.reader().expect("reader");
        let entry = Arc::clone(&reader.manifest().superfiles[0]);
        let hit = |local_doc_id, stable_id| SuperfileHit {
            superfile: entry.uri,
            local_doc_id,
            score: 0.0,
            stable_id,
        };
        let mut hits = [hit(0, None), hit(1, Some(KEPT_ID))];
        reader
            .block_on(stamp_stable_ids(&reader, &mut hits))
            .expect("stamp");
        assert_eq!(
            hits[1].stable_id,
            Some(KEPT_ID),
            "a stamped hit is not read again"
        );

        let row_0 = reader
            .block_on(resolve_columns(&reader, &[hit(0, None)], &["_id"]))
            .expect("read row 0's `_id`");
        let row_0 = row_0
            .column(0)
            .as_any()
            .downcast_ref::<Decimal128Array>()
            .expect("decimal `_id`")
            .value(0);
        assert_eq!(
            hits[0].stable_id,
            Some(row_0),
            "an unstamped hit gets its own row's id"
        );
    }

    /// Reopen the supertable at `consumer_storage` with a lazy
    /// (`LazyForegroundWithBackgroundFill`) disk cache so reads resolve to
    /// lazy range-GET readers. The reopened handle's in-memory tier is
    /// empty, so every read cold-fetches.
    fn open_cold(
        consumer_storage: Arc<dyn StorageProvider>,
        cache_dir: &TempDir,
    ) -> (Arc<DiskCacheStore>, Supertable) {
        let cfg = DiskCacheConfig {
            cache_root: cache_dir.path().to_path_buf(),
            cold_fetch_mode: ColdFetchMode::LazyForegroundWithBackgroundFill,
            mmap_cold_threshold_secs: 0,
            mmap_sweep_interval_secs: 0,
            ..Default::default()
        };
        let cache =
            DiskCacheStore::new_unpinned(Arc::clone(&consumer_storage), cfg).expect("cache");
        let consumer = Supertable::open(
            default_supertable_options()
                .with_storage(consumer_storage)
                .with_disk_cache(Arc::clone(&cache)),
        )
        .expect("open consumer");
        (cache, consumer)
    }

    /// Producer commits to local-FS storage; consumer reopens cold over
    /// the same storage. Returns the temp dirs (kept alive as RAII
    /// guards), the cache (for stats), and the cold consumer handle.
    fn cold_consumer() -> (TempDir, TempDir, Arc<DiskCacheStore>, Supertable) {
        let storage_dir = TempDir::new().expect("storage tempdir");
        let cache_dir = TempDir::new().expect("cache tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(storage_dir.path()).expect("provider"));
        commit_titles_to(&storage);
        let (cache, consumer) = open_cold(Arc::clone(&storage), &cache_dir);
        (storage_dir, cache_dir, cache, consumer)
    }

    /// The same take run twice reads its rows from storage once: the bytes
    /// its exact reads fetched are kept, so the second run finds them local.
    #[test]
    fn a_repeated_cold_take_reads_storage_once() {
        let storage_dir = TempDir::new().expect("storage tempdir");
        let cache_dir = TempDir::new().expect("cache tempdir");
        let local: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(storage_dir.path()).expect("provider"));
        // Big enough that a take reads past the open's tail into many blocks.
        let titles: Vec<String> = (0..50_000)
            .map(|i| format!("rust title {i} {}", i * 7919))
            .collect();
        let refs: Vec<&str> = titles.iter().map(String::as_str).collect();
        let producer =
            Supertable::create(default_supertable_options().with_storage(Arc::clone(&local)))
                .expect("create producer");
        let mut w = producer.writer().expect("writer");
        w.append(&build_title_batch(&refs)).expect("append");
        w.commit().expect("commit");
        drop(producer);
        // A cache smaller than the table reads ranges and keeps their blocks,
        // where one that holds it would download whole files.
        let table_bytes =
            Supertable::open(default_supertable_options().with_storage(Arc::clone(&local)))
                .expect("open")
                .storage_bytes()
                .expect("table size");
        let recording = RecordingStorage::over(local);
        let cfg = DiskCacheConfig {
            cache_root: cache_dir.path().to_path_buf(),
            cold_fetch_mode: ColdFetchMode::LazyForegroundWithBackgroundFill,
            disk_budget_bytes: table_bytes / 2,
            promotion_defer_timeout: Duration::MAX,
            ..Default::default()
        };
        let storage = Arc::clone(&recording) as Arc<dyn StorageProvider>;
        let cache = DiskCacheStore::new_unpinned(Arc::clone(&storage), cfg).expect("cache");
        // A fresh handle per take, so the second finds only what the disk
        // cache kept, not what the first handle holds in memory.
        let open = || {
            Supertable::open(
                default_supertable_options()
                    .with_storage(Arc::clone(&storage))
                    .with_disk_cache(Arc::clone(&cache)),
            )
            .expect("open consumer")
        };
        let take = || {
            open()
                .reader()
                .expect("reader")
                .bm25_search(
                    "title",
                    "rust",
                    10,
                    Bm25SearchOptions::new(),
                    Some(&["title"]),
                )
                .expect("cold bm25 with a scalar projection")
        };
        let first = take();
        let after_first = recording.n_ranges();
        assert!(after_first > 0, "the first take reads storage");
        assert_eq!(take(), first);
        // The FTS subsection is read through, never kept, by design; what the
        // take read is kept. Only superfile reads are counted: with no metadata
        // disk cache, a fresh handle reads the term index from storage again.
        let reader = open().reader().expect("reader");
        let entry = &reader.manifest().superfiles[0];
        let (fts_at, fts_len) = entry
            .subsection_offsets
            .as_ref()
            .and_then(|o| o.fts)
            .expect("an FTS subsection");
        let superfile = entry.storage_path();
        assert!(
            !recording.ranges_of_since(&superfile, 0).is_empty(),
            "the first take reads the superfile by range"
        );
        let outside: Vec<Range<u64>> = recording
            .ranges_of_since(&superfile, after_first)
            .into_iter()
            .filter(|r| r.start < fts_at || r.end > fts_at + fts_len)
            .collect();
        assert_eq!(
            outside,
            Vec::<Range<u64>>::new(),
            "the second take reads nothing again"
        );
    }

    /// Rows of the table whose term index slice is over the small-slice size.
    const LARGE_SLICE_ROWS: usize = 30_000;
    /// The size up to which a checked term index slice is read whole.
    const SMALL_SLICE_BYTES_PINNED: u64 = 256 * 1024;
    /// Spreads each row's own word over many values, so no two rows share it.
    const WORD_SPREAD: usize = 7919;
    /// Rows that also hold [`RARE_WORD`].
    const RARE_ROWS: [usize; 2] = [7, 20_000];
    /// A word only [`RARE_ROWS`] hold.
    const RARE_WORD: &str = "needle";

    /// A search on a table whose term index slice is over the small-slice size
    /// reads it by range, and answers right.
    #[test]
    fn a_search_reads_a_large_term_index_slice_by_range() {
        // One commit of rows that each hold two words no other row holds, so
        // its term index slice is far over the small-slice size; two rows also
        // hold a rare word. No disk cache, the default.
        //  - a search for the rare word, and one for a row's own word, return
        //    exactly the rows that hold it;
        //  - no read of a slice over the small-slice size covers all of it, and
        //    the first search makes no whole GET of one (the second reuses the
        //    slice, which reads it whole in the background).
        // This test pins the ranged slice read under a real search, where the
        // index's runs and level heads choose the superfiles it reads.
        let storage_dir = TempDir::new().expect("storage tempdir");
        let local: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(storage_dir.path()).expect("provider"));
        let titles: Vec<String> = (0..LARGE_SLICE_ROWS)
            .map(|i| match RARE_ROWS.contains(&i) {
                true => format!("row{i} word{} {RARE_WORD}", i * WORD_SPREAD),
                false => format!("row{i} word{}", i * WORD_SPREAD),
            })
            .collect();
        let refs: Vec<&str> = titles.iter().map(String::as_str).collect();
        let producer =
            Supertable::create(default_supertable_options().with_storage(Arc::clone(&local)))
                .expect("create producer");
        let mut w = producer.writer().expect("writer");
        w.append(&build_title_batch(&refs)).expect("append");
        w.commit().expect("commit");
        drop(producer);

        let recording = RecordingStorage::over(local);
        let table = Supertable::open(
            default_supertable_options()
                .with_storage(Arc::clone(&recording) as Arc<dyn StorageProvider>),
        )
        .expect("open");
        let search = |word: &str| -> Vec<String> {
            let batches = table
                .reader()
                .expect("reader")
                .bm25_search(
                    "title",
                    word,
                    10,
                    Bm25SearchOptions::new(),
                    Some(&["title"]),
                )
                .expect("bm25");
            let mut found: Vec<String> = batches
                .iter()
                .flat_map(|b| {
                    let column = b.column_by_name("title").expect("title");
                    let titles = column
                        .as_any()
                        .downcast_ref::<LargeStringArray>()
                        .expect("large string titles");
                    (0..titles.len()).map(|i| titles.value(i).to_string())
                })
                .collect();
            found.sort();
            found
        };
        let mut rare: Vec<String> = RARE_ROWS.iter().map(|&i| titles[i].clone()).collect();
        rare.sort();
        assert_eq!(search(RARE_WORD), rare);
        // Taken before the second search, whose reuse of the slice reads it
        // whole in the background.
        let whole_reads = recording.gets();
        assert_eq!(search("row123"), vec![titles[123].clone()]);

        let reader = table.reader().expect("reader");
        let index = shared_io_runtime()
            .block_on(reader.manifest().term_index())
            .expect("term index")
            .expect("a term index");
        let large: HashMap<String, u64> = index
            .root()
            .layers
            .iter()
            .flat_map(|layer| &layer.slices)
            .filter(|slice| slice.len > SMALL_SLICE_BYTES_PINNED)
            .map(|slice| (slice_uri(&slice.content_hash), slice.len))
            .collect();
        assert!(!large.is_empty(), "a slice over the small-slice size");
        let reads = recording.ranges_containing(&format!("{STORAGE_PREFIX}slice-"));
        assert!(
            reads.iter().any(|(uri, _)| large.contains_key(uri)),
            "a large slice read by range"
        );
        for (uri, range) in &reads {
            if let Some(&len) = large.get(uri) {
                assert!(range.end - range.start < len, "{uri} read whole: {range:?}");
            }
        }
        let whole: Vec<&String> = whole_reads
            .iter()
            .filter(|uri| large.contains_key(*uri))
            .collect();
        assert!(whole.is_empty(), "large slices read whole: {whole:?}");
    }

    #[test]
    fn resolve_columns_cold_path_streams_scalar_via_object_store() {
        // Naming a non-id scalar column forces resolve_columns; the lazy
        // readers route it through take_rows_object_store (range GETs),
        // and `score` is synthesized alongside in rank order.
        let (_sd, _cd, cache, consumer) = cold_consumer();

        let batches = consumer
            .reader()
            .expect("reader")
            .bm25_search(
                "title",
                "rust",
                10,
                Bm25SearchOptions::new().with_mode(BoolMode::Or),
                Some(&["title", "score"]),
            )
            .expect("cold bm25 with scalar projection");

        let b = &batches[0];
        assert_eq!(b.num_columns(), 2);
        assert_eq!(b.schema().field(0).name(), "title");
        assert_eq!(b.schema().field(1).name(), "score");
        let titles = b
            .column(0)
            .as_any()
            .downcast_ref::<LargeStringArray>()
            .expect("title col");
        assert_eq!(titles.len(), 2, "two docs contain 'rust'");
        for i in 0..titles.len() {
            assert!(titles.value(i).contains("rust"));
        }
        // The reopened consumer's in-memory tier is empty, so resolving
        // the rows genuinely cold-fetched through the disk cache — this
        // is what put us on the cold branch.
        assert!(
            cache.stats().n_cold_fetches >= 1,
            "scalar resolution must cold-fetch lazy readers; got {}",
            cache.stats().n_cold_fetches,
        );
    }

    /// An aggregate over the match function that projects scalar columns
    /// only reads each superfile's rows through the lazy take on a cold
    /// reopen, and leaves a deleted row out as the hit path does: it equals
    /// the same aggregate over the materialized rows.
    #[test]
    fn match_columns_cold_path_leaves_deleted_rows_out() {
        let storage_dir = TempDir::new().expect("storage tempdir");
        let cache_dir = TempDir::new().expect("cache tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(storage_dir.path()).expect("provider"));
        commit_titles_to(&storage);
        let producer =
            Supertable::open(default_supertable_options().with_storage(Arc::clone(&storage)))
                .expect("open producer");
        let stats = producer
            .delete(col("title").eq(lit("rust systems")))
            .expect("delete");
        assert_eq!(stats.matched(), 1);
        drop(producer);

        let (cache, consumer) = open_cold(Arc::clone(&storage), &cache_dir);
        let reader = consumer.reader().expect("reader");
        let scalar_only = reader
            .query_sql(
                "SELECT count(title) AS n, max(length(title)) AS m \
                 FROM token_match('title', 'rust')",
            )
            .expect("aggregate over the match");
        assert!(
            cache.stats().n_cold_fetches >= 1,
            "the scalar-only take must cold-fetch lazy readers; got {}",
            cache.stats().n_cold_fetches,
        );
        let via_rows = reader
            .query_sql(
                "SELECT count(title) AS n, max(length(title)) AS m \
                 FROM (SELECT title FROM token_match('title', 'rust') ORDER BY _id)",
            )
            .expect("aggregate over the rows");
        assert_eq!(format!("{scalar_only:?}"), format!("{via_rows:?}"));
        let n = scalar_only[0]
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .expect("count is Int64")
            .value(0);
        assert_eq!(n, 1, "only the live 'rust' row is counted");
    }

    #[test]
    fn resolve_id_and_scalar_cold_path_uses_final_hit_stamps() {
        let (_sd, _cd, _cache, consumer) = cold_consumer();

        let batches = consumer
            .reader()
            .expect("reader")
            .bm25_search(
                "title",
                "rust",
                10,
                Bm25SearchOptions::new().with_mode(BoolMode::Or),
                Some(&["_id", "title", "score"]),
            )
            .expect("cold bm25 with id and scalar projection");

        let batch = &batches[0];
        assert_eq!(batch.num_rows(), 2);
        assert_eq!(batch.schema().field(0).name(), "_id");
        assert_eq!(batch.schema().field(1).name(), "title");
        assert_eq!(batch.schema().field(2).name(), "score");
    }

    #[test]
    fn resolve_columns_cold_path_empty_hits_opens_no_readers() {
        // A query that matches nothing produces no hits, so resolve_hits
        // short-circuits before resolve_columns ever opens a reader — no
        // cold-fetch is issued for the (absent) scalar resolution.
        let (_sd, _cd, _cache, consumer) = cold_consumer();

        let batches = consumer
            .reader()
            .expect("reader")
            .bm25_search(
                "title",
                "nonexistentterm",
                10,
                Bm25SearchOptions::new().with_mode(BoolMode::Or),
                Some(&["title", "score"]),
            )
            .expect("cold bm25 with no matches");

        let rows: usize = batches.iter().map(RecordBatch::num_rows).sum();
        assert_eq!(rows, 0);
    }

    /// A statement runs with a stop of its own. Dropped before it finishes (a cancel) or failed,
    /// it cancels the stop, so the statistics work it started ends at its next group; one that
    /// succeeds leaves it down.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_dropped_or_failed_statement_cancels_its_stop_and_a_finished_one_does_not() {
        let (sent, seen) = oneshot::channel();
        let running = tokio::spawn(run_within_process_limit(None, async move {
            let _ = sent.send(current_stop());
            pending::<Result<(), ()>>().await
        }));
        let parked = seen
            .await
            .expect("the statement started")
            .expect("a statement runs with a stop");
        assert!(!parked.is_cancelled(), "running, not stopped");
        running.abort();
        assert!(
            running.await.expect_err("dropped").is_cancelled(),
            "the statement was dropped before it finished"
        );
        assert!(
            parked.is_cancelled(),
            "a dropped statement cancels its stop"
        );

        for (succeeds, stopped, says) in [
            (true, false, "a statement that succeeds stops nothing"),
            (false, true, "a failed statement cancels its stop"),
        ] {
            let (sent, seen) = oneshot::channel();
            let ran = run_within_process_limit(None, async move {
                let _ = sent.send(current_stop());
                if succeeds { Ok(()) } else { Err(()) }
            })
            .await
            .expect("the statement runs");
            assert_eq!(ran.is_ok(), succeeds, "the statement's own result");
            let stop = seen
                .await
                .expect("the statement ran")
                .expect("a statement runs with a stop");
            assert_eq!(stop.is_cancelled(), stopped, "{says}");
        }
    }

    /// The stop a statement's memory pool reads is the statement's own: once it fails, the work it
    /// started is refused more memory, as once it is refused or dropped. One that succeeds leaves
    /// its pool open.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_failed_statement_refuses_its_work_more_memory() {
        for (succeeds, refused) in [(true, false), (false, true)] {
            let (sent, seen) = oneshot::channel();
            let ran = run_within_process_limit(None, async move {
                let _ = sent.send(metered(Arc::new(TaskContext::default())));
                if succeeds { Ok(()) } else { Err(()) }
            })
            .await
            .expect("the statement runs");
            assert_eq!(ran.is_ok(), succeeds, "the statement's own result");
            let task_ctx = seen.await.expect("the statement ran");
            let reservation = MemoryConsumer::new("sort").register(task_ctx.memory_pool());
            assert_eq!(
                reservation.try_grow(1).is_err(),
                refused,
                "succeeds: {succeeds}"
            );
        }
    }

    /// A process this far over its limit, as a wait for room reads it each try.
    const OVER: u64 = 1 << 30;
    /// A purge after which the rest ends only once a wait for room that began with it is up.
    const SLOW_PURGE: Duration = Duration::from_millis(700);

    /// A statement waiting for room lets what is kept go on its first try only: the later tries
    /// wait for stopped statements to let theirs go, and leave the other tables' caches be.
    #[tokio::test]
    async fn a_wait_for_room_lets_kept_memory_go_on_its_first_try_only() {
        let tries = Mutex::new(Vec::new());
        let over = still_over_after_waiting(
            0,
            || 0,
            |_| false,
            |kept, _| {
                tries.lock().expect("tries").push(kept);
                ready(Some(OVER))
            },
        )
        .await;
        assert_eq!(over, Some(OVER), "still over once the wait is up");
        let tries = tries.into_inner().expect("tries");
        assert!(tries.len() > 1, "tried again while it waited: {tries:?}");
        assert_eq!(tries[0], Kept::MayGoUnlessHeld, "the first try may let go");
        assert!(
            tries[1..].iter().all(|&kept| kept == Kept::Stays),
            "the later ones may not: {tries:?}"
        );
    }

    /// However slow the first hand-back was, a waiting statement gets another before it is refused:
    /// memory may have been freed since. Unless a hand-back started after its first try: that one
    /// gave it back.
    #[tokio::test]
    async fn a_wait_for_room_ends_with_a_hand_back_however_slow_the_last() {
        for (handed_back, want) in [(false, 2), (true, 1)] {
            let hand_back = HandBack::new(FUTILE_ROOM_BACKOFF, |_| false);
            let purges = Arc::new(AtomicUsize::new(0));
            let over = still_over_after_waiting(
                0,
                || 0,
                |_| handed_back,
                |_, longest_rest| {
                    let purges = Arc::clone(&purges);
                    let purge = move || {
                        purges.fetch_add(1, Ordering::Relaxed);
                        sleep(SLOW_PURGE);
                        (Some(OVER), SLOW_PURGE)
                    };
                    hand_back.over_after(|| Some(OVER), longest_rest, |_| false, purge)
                },
            )
            .await;
            assert_eq!(over, Some(OVER));
            assert_eq!(
                purges.load(Ordering::Relaxed),
                want,
                "handed back since its first try: {handed_back}"
            );
        }
    }

    /// While stopped statements drain past [`ROOM_WAIT`], a waiting statement's tries keep the rest
    /// after a slow hand-back that did not help: the allocator is purged about once a rest, not on
    /// every try. The drain ending lets memory go, which ends the rest in the hand-back itself.
    #[tokio::test]
    async fn a_wait_on_a_drain_keeps_the_rest_between_hand_backs() {
        /// What each purge reports it took, so the rest after one is [`LONGEST_REST`].
        const PURGE_TOOK: Duration = Duration::from_millis(200);
        let drain_for = ROOM_WAIT * 2;
        let hand_back = HandBack::new(FUTILE_ROOM_BACKOFF, |_| false);
        let purged = Arc::new(Mutex::new(Vec::new()));
        let started = Instant::now();
        // Covers the excess and falls on every try while the drain lasts, then is gone.
        let draining = || match drain_for.saturating_sub(started.elapsed()) {
            Duration::ZERO => 0,
            left => OVER.saturating_add(u64::try_from(left.as_millis()).unwrap_or(u64::MAX)),
        };
        let handed_back_since = |then| {
            purged
                .lock()
                .expect("purged")
                .last()
                .is_some_and(|&at| at > then)
        };
        let over =
            still_over_after_waiting(OVER, draining, handed_back_since, |_, longest_rest| {
                let purged = Arc::clone(&purged);
                let purge = move || {
                    purged.lock().expect("purged").push(Instant::now());
                    (Some(OVER * 2), PURGE_TOOK)
                };
                hand_back.over_after(|| Some(OVER * 2), longest_rest, |_| false, purge)
            })
            .await;
        assert_eq!(over, Some(OVER * 2), "refused once the drain is gone");
        let purged = purged.lock().expect("purged").clone();
        let waited = started.elapsed();
        let most = waited.as_millis() / LONGEST_REST.as_millis() + 2;
        assert!(
            purged.len() as u128 <= most,
            "{} purges in {waited:?}, at most {most}: {purged:?}",
            purged.len()
        );
    }

    /// Statements that wait for room together share the hand-back before each is refused: one that
    /// started after a statement's first try counts for it, so their last tries do not purge one
    /// after another.
    #[tokio::test]
    async fn statements_waiting_together_keep_the_rest_between_hand_backs() {
        /// A purge of a heap of several gigabytes on glibc.
        const PURGE: Duration = Duration::from_millis(200);
        /// Waiting statements, and how far apart they start: far enough that each one's last try
        /// comes after the previous one's purge and the hand-back's own wait after it, so only
        /// the rest can hold it off.
        const STATEMENTS: u32 = 12;
        const APART: Duration = PURGE
            .saturating_add(FUTILE_ROOM_BACKOFF)
            .saturating_add(Duration::from_millis(50));
        /// How long after the first purge ends the purges are counted.
        const WINDOW: Duration = Duration::from_secs(3);
        let hand_back = HandBack::new(FUTILE_ROOM_BACKOFF, |_| false);
        let purged = Arc::new(Mutex::new(Vec::new()));
        let handed_back_since = |then| {
            purged
                .lock()
                .expect("purged")
                .iter()
                .any(|&(at, _): &(Instant, Instant)| at > then)
        };
        let waits = (0..STATEMENTS).map(|nth| {
            let (hand_back, handed_back_since, purged) = (&hand_back, &handed_back_since, &purged);
            async move {
                time::sleep(APART * nth).await;
                still_over_after_waiting(
                    0,
                    || 0,
                    handed_back_since,
                    |_, longest_rest| {
                        let purged = Arc::clone(purged);
                        let purge = move || {
                            let started = Instant::now();
                            sleep(PURGE);
                            purged
                                .lock()
                                .expect("purged")
                                .push((started, Instant::now()));
                            (Some(OVER), PURGE)
                        };
                        hand_back.over_after(|| Some(OVER), longest_rest, |_| false, purge)
                    },
                )
                .await
            }
        });
        let refused = join_all(waits).await;
        assert!(
            refused.iter().all(|over| *over == Some(OVER)),
            "{refused:?}"
        );
        let purged = purged.lock().expect("purged").clone();
        let (_, first_ended) = purged[0];
        let in_window = purged
            .iter()
            .filter(|&&(started, _)| started > first_ended && started <= first_ended + WINDOW)
            .count() as u128;
        // Each purge holds off the next for the rest after it.
        let most = WINDOW.as_millis() / (LONGEST_REST + PURGE).as_millis() + 1;
        assert!(
            in_window <= most,
            "{in_window} purges in the {WINDOW:?} after the first, at most {most}"
        );
    }

    /// A statement that finds the process over its limit waits past [`ROOM_WAIT`] while what
    /// statements stopped earlier still hold covers the excess and keeps falling, is served once
    /// they let it go, and is refused at [`DRAIN_WAIT`] if they never do. With less on its way back,
    /// or a drain that stops falling, it waits [`ROOM_WAIT`] only.
    #[tokio::test(start_paused = true)]
    async fn a_statement_waits_while_stopped_statements_still_hold_the_excess() {
        const LIMIT: u64 = 1 << 30;
        let gone_after = ROOM_WAIT * 3;
        // What stopped statements hold: `excess` plus a byte per millisecond left of `falls_for`,
        // so it falls on every try while that lasts.
        let wait = |excess: u64, falls_for: Duration, gone_after: Duration| async move {
            let started = time::Instant::now();
            let draining = || {
                let left = falls_for.saturating_sub(started.elapsed());
                excess.saturating_add(u64::try_from(left.as_millis()).unwrap_or(u64::MAX))
            };
            let over = still_over_after_waiting(
                LIMIT,
                draining,
                |_| false,
                |_, _| ready((started.elapsed() < gone_after).then_some(LIMIT + OVER)),
            )
            .await;
            (over, started.elapsed())
        };

        let (over, waited) = wait(OVER, DRAIN_WAIT, gone_after).await;
        assert_eq!(over, None, "served once the stopped statements let go");
        assert!(waited >= gone_after, "waited for them: {waited:?}");

        let (over, waited) = wait(OVER - 1, Duration::ZERO, gone_after).await;
        assert_eq!(
            over,
            Some(LIMIT + OVER),
            "less than the excess on its way back"
        );
        assert!(waited < ROOM_WAIT + FUTILE_ROOM_BACKOFF * 2, "{waited:?}");

        let (over, waited) = wait(OVER, Duration::ZERO, gone_after).await;
        assert_eq!(over, Some(LIMIT + OVER), "the drain does not fall");
        assert!(
            waited < DRAIN_STALL + FUTILE_ROOM_BACKOFF * 2,
            "gave up on a drain that stopped: {waited:?}"
        );

        let (over, waited) = wait(OVER, DRAIN_WAIT * 2, Duration::MAX).await;
        assert_eq!(over, Some(LIMIT + OVER), "they never let go");
        assert!(
            waited >= DRAIN_WAIT && waited < DRAIN_WAIT + FUTILE_ROOM_BACKOFF * 2,
            "{waited:?}"
        );
    }

    /// A cache keeping more than any process can be over by, counting what it is asked to let go.
    #[cfg(target_os = "linux")]
    struct CountedRelease {
        kept: AtomicUsize,
        releases: AtomicUsize,
    }

    #[cfg(target_os = "linux")]
    impl crate::memory::KeptMemory for CountedRelease {
        fn kept_bytes(&self) -> usize {
            self.kept.load(Ordering::Relaxed)
        }

        fn last_used(&self) -> Option<Instant> {
            None
        }

        fn release_oldest(&self, _: usize) {
            self.releases.fetch_add(1, Ordering::Relaxed);
            self.kept.store(0, Ordering::Relaxed);
        }
    }

    /// While a running statement holds what the process is over by, stopping it is what frees
    /// that, so a waiting statement leaves what is kept alone. The running one lets it go for
    /// itself.
    #[cfg(target_os = "linux")]
    #[test]
    fn kept_memory_stays_while_a_running_statement_holds_the_excess() {
        #[cfg(all(not(miri), feature = "mimalloc"))]
        let _asking = asking_for_collects_alone();
        let cache = Arc::new(CountedRelease {
            kept: AtomicUsize::new(usize::MAX / 2),
            releases: AtomicUsize::new(0),
        });
        crate::memory::register_kept(&cache);
        // The process stays over this whatever the tests beside this one free.
        let limit = 1;
        let statement = StatementMemory::start();
        let task_ctx = shared_io_runtime().block_on(
            Arc::clone(&statement).scope(async { metered(Arc::new(TaskContext::default())) }),
        );
        let held = MemoryConsumer::new("sort").register(task_ctx.memory_pool());
        // More than the process can be over by, however other tests grow it meanwhile. Under the
        // `u64::MAX / 2` no running statement may hold in the statement tests.
        held.grow(usize::MAX / 4);
        assert!(
            make_room(limit, Kept::MayGoUnlessHeld).0.is_some(),
            "the statement holds the excess"
        );
        assert_eq!(
            cache.releases.load(Ordering::Relaxed),
            0,
            "what is kept stays"
        );
        // The statement itself over the limit lets it go, to keep running.
        make_room(limit, Kept::MayGo);
        assert_eq!(
            cache.releases.load(Ordering::Relaxed),
            1,
            "a running statement makes room for itself"
        );
    }

    /// Making room asks every query worker to collect, not just the calling thread: the allocator
    /// keeps what a worker freed on that worker's own heap until the worker collects.
    #[cfg(all(not(miri), feature = "mimalloc"))]
    #[test]
    fn making_room_asks_the_query_workers_to_collect() {
        let _asking = asking_for_collects_alone();
        shared_io_runtime();
        let asked = collects_asked();
        make_room(u64::MAX, Kept::Stays);
        assert!(
            collects_asked() > asked,
            "making room asked the query workers to collect"
        );
    }
}
