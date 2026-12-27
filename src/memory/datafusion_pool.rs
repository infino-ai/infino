// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! DataFusion [`MemoryPool`] backed by a connection's [`ConnectionMemoryBudget`].
//!
//! SQL is the one path where DataFusion, not infino, allocates the working set
//! (sort / aggregate / join buffers). This pool charges those against the
//! connection budget and lets DataFusion spill instead of us reserving by hand.
//!
//! One counter per connection: a fresh pool per `SessionContext` still shares it.
//!
//! # Spill vs OverBudget
//!
//! For SQL query paths, when the gate refuses (`try_grow` returns `ResourcesExhausted`), what happens
//! next is up to the operator that asked for memory:
//!
//! - Spillable operator like sort, grouped aggregate, sort-merge join: frees
//!   memory by writing its buffered run to disk, then continues. The query still
//!   succeeds, just slower.
//! - Otherwise it surfaces as [`InfinoError::OverBudget`], when:
//!     - the operator can't spill at all (hash-join build side, nested-loop join), or
//!     - it is spillable but can't reserve even the minimum it needs to run the
//!       spill / merge (e.g. the sort's merge reservation).
//!
//! Some operators never ask this pool: the streaming ones — scan, filter,
//! projection, `unnest` — and window functions, which buffer without
//! reserving. Nothing they allocate is gated, however large; the process
//! memory limit (see `resident`) is what bounds them.
//!
//! Spilling needs a disk manager. A connection with a disk cache folder spills
//! into that folder, within a share of the disk ([`SqlSpill`]); any other uses
//! DataFusion's default (the OS temp dir).
//!

use std::{
    error::Error,
    fmt, io,
    path::{Path, PathBuf},
    sync::{Arc, OnceLock},
};

use datafusion::{
    error::{DataFusionError, Result as DfResult},
    execution::{
        disk_manager::{DEFAULT_MAX_TEMP_DIRECTORY_SIZE, DiskManager, DiskManagerMode},
        memory_pool::{MemoryLimit, MemoryPool, MemoryReservation},
        runtime_env::{RuntimeEnv, RuntimeEnvBuilder},
        session_state::SessionStateBuilder,
    },
    physical_optimizer::{
        PhysicalOptimizerRule, aggregate_statistics::AggregateStatistics,
        optimizer::PhysicalOptimizer, projection_pushdown::ProjectionPushdown,
    },
    prelude::{SessionConfig, SessionContext},
};
use tracing::warn;

use crate::{
    memory::ConnectionMemoryBudget,
    storage::error_chain,
    supertable::{
        query::{
            aggregate_statistics::AggregateStatisticsWithoutJoins,
            filter_in_scan::FilterIntoCachedScan,
            id_order::IdOrderUnderTopK,
            join_build_size::{RightSizeJoinBuild, RightSizeSortInput},
            json_paths_scan::JsonPathsIntoScan,
            limit_stage::StageLimitGathers,
            read_ahead_rule::ReadAheadUnderLimit,
            requirements_hold::RestoreRequirements,
            scan_order::ScanOrderUnderLimit,
            signed_zeros::ZerosInTopK,
            sorted_root::KeepSortedRoot,
            topk_row_filter::RowFilterUnderTopK,
            values_subquery::ValuesSubqueryRewrite,
        },
        reader_cache::RunScratch,
    },
    utils::disk::disk_space,
};

/// A DataFusion memory pool over a [`ConnectionMemoryBudget`]: measured never
/// refuses, bounded refuses at the 90% gate (DataFusion then spills, or errors
/// if it can't).
#[derive(Debug)]
struct ConnectionBudgetPool {
    budget: Arc<ConnectionMemoryBudget>,
}

/// Pool name for DataFusion 54's `MemoryPool::name` + `Display` (both required;
/// used only in its diagnostics). The budget has no extra state worth printing.
const POOL_NAME: &str = "ConnectionBudgetPool";

/// Name of DataFusion's rule that hands the bounds of top-ks and joins to scans.
const BOUNDS_PUSHDOWN: &str = "FilterPushdown(Post)";

/// Unique-key fraction above which DataFusion abandons the partial
/// (per-partition) pre-aggregation phase of a grouped aggregate. DataFusion's
/// default is 0.8; 0.5 abandons it sooner. On a high-cardinality `GROUP BY` the
/// partial phase barely reduces the row count yet re-hashes every key, so
/// skipping it and letting the final aggregate hash once is faster. Low-
/// cardinality groupings, which still dedup below this fraction, keep it.
const PARTIAL_AGG_SKIP_PROBE_RATIO: f64 = 0.5;

/// The smallest file DataFusion splits across partitions by byte range:
/// 10 MiB, DataFusion's default until its release 56 lowered it to 1 MiB. A
/// split file is opened once per partition, so a scan of many small
/// superfiles would open each several times; kept here until a benchmark
/// shows the lower one pays.
pub(crate) const REPARTITION_FILE_MIN_BYTES: usize = 10 * 1024 * 1024;

/// Folder, under a connection's disk cache folder, that its SQL spills into.
/// A table name cannot start with `_`, so it never names a table's cache.
const SQL_SPILL_SUBDIR: &str = "_sql-spill";

/// Share of the disk holding the cache folder that a connection's SQL may
/// spill to, in divisor form (`total / this`). The spill is never allowed
/// more than DataFusion's own default.
const SQL_SPILL_DISK_SHARE_DIVISOR: u64 = 10;

/// How DataFusion's spill files begin the error they fail a write with once
/// the spill folder's limit is reached. DataFusion raises it as an I/O error
/// from inside the file's writer, with no variant of its own, so this is how
/// a refusal is told apart from a write that failed.
const SPILL_LIMIT_MESSAGE: &str =
    "The used disk space during the spilling process has exceeded the allowable limit";

/// Whether `e` is a refusal by the spill folder's limit: a query that needs
/// more spill room than its connection allows, not a failed write.
pub(crate) fn is_spill_limit_refusal(e: &(dyn Error + 'static)) -> bool {
    error_chain(e).any(|link| {
        link.downcast_ref::<io::Error>()
            .is_some_and(|io| io.to_string().starts_with(SPILL_LIMIT_MESSAGE))
    })
}

/// Where a connection's SQL spills when it has a disk cache folder: a folder
/// of this process's own under it, removed when the connection closes and,
/// after a crash, by the next connection to open the cache folder. One disk
/// manager serves every query of the connection, so together they spill at
/// most [`SQL_SPILL_DISK_SHARE_DIVISOR`]'s share of the disk; a query that
/// would pass it fails with DataFusion's resources error.
///
/// Opened on the first query: a connection that runs no SQL makes no folder.
pub(crate) struct SqlSpill {
    root: PathBuf,
    /// The most bytes the connection's queries spill together; `None` takes
    /// the disk's share.
    limit: Option<u64>,
    opened: OnceLock<Option<OpenSqlSpill>>,
}

struct OpenSqlSpill {
    /// Declared first, so its files go before the folder they are in.
    disk_manager: Arc<DiskManager>,
    _folder: RunScratch,
}

impl SqlSpill {
    /// The SQL spill of a connection whose disk cache folder is `cache_dir`.
    pub(crate) fn under(cache_dir: &Path) -> Arc<Self> {
        Arc::new(Self {
            root: cache_dir.join(SQL_SPILL_SUBDIR),
            limit: None,
            opened: OnceLock::new(),
        })
    }

    /// [`Self::under`], spilling at most `limit` bytes.
    #[cfg(test)]
    fn under_with_limit(cache_dir: &Path, limit: u64) -> Arc<Self> {
        Arc::new(Self {
            root: cache_dir.join(SQL_SPILL_SUBDIR),
            limit: Some(limit),
            opened: OnceLock::new(),
        })
    }

    /// The disk manager queries spill through. `None` when the folder could
    /// not be made, which leaves DataFusion's default.
    fn disk_manager(&self) -> Option<Arc<DiskManager>> {
        self.opened
            .get_or_init(|| match self.open() {
                Ok(opened) => Some(opened),
                Err(error) => {
                    warn!(
                        path = %self.root.display(),
                        %error,
                        "SQL spill folder not opened; queries spill to the OS temp directory"
                    );
                    None
                }
            })
            .as_ref()
            .map(|opened| Arc::clone(&opened.disk_manager))
    }

    fn open(&self) -> DfResult<OpenSqlSpill> {
        let folder = RunScratch::open(&self.root)?;
        let limit = self.limit.unwrap_or_else(|| {
            disk_space(&self.root)
                .map_or(DEFAULT_MAX_TEMP_DIRECTORY_SIZE, |(_, total)| {
                    total / SQL_SPILL_DISK_SHARE_DIVISOR
                })
                .min(DEFAULT_MAX_TEMP_DIRECTORY_SIZE)
        });
        let disk_manager = DiskManager::builder()
            .with_mode(DiskManagerMode::Directories(vec![folder.dir()]))
            .with_max_temp_directory_size(limit)
            .build()?;
        Ok(OpenSqlSpill {
            disk_manager: Arc::new(disk_manager),
            _folder: folder,
        })
    }
}

impl fmt::Display for ConnectionBudgetPool {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(POOL_NAME)
    }
}

impl MemoryPool for ConnectionBudgetPool {
    fn name(&self) -> &str {
        POOL_NAME
    }

    fn grow(&self, _reservation: &MemoryReservation, additional: usize) {
        self.budget.grow_unchecked(additional);
    }

    fn shrink(&self, _reservation: &MemoryReservation, shrink: usize) {
        self.budget.release(shrink);
    }

    fn try_grow(&self, _reservation: &MemoryReservation, additional: usize) -> DfResult<()> {
        // DataFusion's spilling operators (sort, aggregate) call try_grow and, on `Err`, spill to disk
        // and retry rather than fail. They branch on the error variant (`ResourcesExhausted`), never on
        // its message, so the text here only surfaces if the query still can't fit after spilling.
        //
        // We label it "during SQL query" so that final error matches the ingest and vector over-budget
        // messages once it reaches InfinoError::OverBudget.
        self.budget.try_grow(additional).map_err(|over| {
            DataFusionError::ResourcesExhausted(format!("during SQL query, {over}"))
        })
    }

    fn reserved(&self) -> usize {
        self.budget.used()
    }

    fn memory_limit(&self) -> MemoryLimit {
        match self.budget.limit() {
            Some(limit) => MemoryLimit::Finite(limit),
            None => MemoryLimit::Infinite,
        }
    }
}

/// A `RuntimeEnv` whose memory pool is `budget`. Spillable operators spill
/// through `spill` when the connection has one, else through the default
/// disk manager (OS temp).
fn budgeted_runtime(
    budget: &Arc<ConnectionMemoryBudget>,
    spill: Option<&SqlSpill>,
) -> DfResult<Arc<RuntimeEnv>> {
    let pool: Arc<dyn MemoryPool> = Arc::new(ConnectionBudgetPool {
        budget: Arc::clone(budget),
    });

    let mut runtime = RuntimeEnvBuilder::new().with_memory_pool(pool).build()?;
    if let Some(disk_manager) = spill.and_then(SqlSpill::disk_manager) {
        runtime.disk_manager = disk_manager;
    }
    Ok(Arc::new(runtime))
}

/// The most queries and ingest held at once, with half again for shapes not measured: 302 MiB
/// peak (`used` less merge charges, sampled every 20 ms) on a table of 200,000 rows by 1,004
/// columns, against 237 MiB on one of 10M rows by 4 columns, under 4 threads cycling each
/// table's SQL and a writer appending 10,000 rows every 200 ms, during a merge. That load's peak,
/// not every load's; it holds no sort's spill reservation, added per partition. It sets the floor
/// only while a quarter of the limit is smaller: limits under about 2.4 GiB on 16 cores.
const FOREGROUND_QUERY_BYTES: usize = 454 << 20;

/// The floor is at least this fraction of the limit: one part in this many.
const FLOOR_SHARE_DIVISOR: usize = 4;

/// Bytes of `limit` that merges are never admitted into, so queries and ingest keep room: a
/// quarter of it, or one query's peak plus the sort reservation each partition of a session
/// keeps, whichever is larger, and never more than the limit. Partitions are the default
/// session's, the host's cores, so the floor grows with them. A budget that floor takes whole
/// leaves merges no share: each optimize pass then starts one merge of two inputs at a time when
/// nothing else of that pass merges, and that merge still charges the floor.
pub(crate) fn foreground_floor(limit: usize) -> usize {
    let config = SessionConfig::new();
    let sorts =
        config.target_partitions() * config.options().execution.sort_spill_reservation_bytes;
    (limit / FLOOR_SHARE_DIVISOR)
        .max(FOREGROUND_QUERY_BYTES + sorts)
        .min(limit)
}

/// A `SessionContext` whose SQL allocations are gated by `budget` and whose
/// operators spill through `spill` when the connection has one.
pub(crate) fn budgeted_session_context(
    budget: &Arc<ConnectionMemoryBudget>,
    spill: Option<&SqlSpill>,
) -> DfResult<SessionContext> {
    let mut config = SessionConfig::new();
    // We scan string columns as `Utf8View` for fast comparisons, but a SQL
    // result should be `LargeUtf8`. This flag makes DataFusion convert every
    // `Utf8View` back to `LargeUtf8` at the query output, so the view stays
    // internal to the scan and never reaches the caller.
    //
    // It also dodges a DataFusion 54 bug: an ungrouped MIN/MAX over a `Utf8View`
    // column crashes the planner (`ProjectionPushdown`, `Utf8View`-vs-`LargeUtf8`
    // mismatch). Converting the output to `LargeUtf8` keeps the types consistent.
    //
    // One consequence: a column the user themselves declared `Utf8View` is also
    // converted, so SQL string results are always `LargeUtf8`, never a view.
    config.options_mut().optimizer.expand_views_at_output = true;

    // Skip DataFusion's partial (pre-)aggregation sooner on high-cardinality
    // GROUP BY (see PARTIAL_AGG_SKIP_PROBE_RATIO). Execution strategy only;
    // results are identical.
    config
        .options_mut()
        .execution
        .skip_partial_aggregation_probe_ratio_threshold = PARTIAL_AGG_SKIP_PROBE_RATIO;

    // Predicates run in a `FilterExec` above the scan, not as Parquet row
    // filters, except under a `LIMIT` (see `RowFilterUnderTopK`).
    // Pinned off here because the scan's own flag is ORed with this option.
    config.options_mut().execution.parquet.pushdown_filters = false;

    // The smallest file DataFusion splits across partitions by byte range,
    // held where it was before DataFusion 56 lowered its default (see
    // REPARTITION_FILE_MIN_BYTES).
    config.options_mut().optimizer.repartition_file_min_size = REPARTITION_FILE_MIN_BYTES;

    // Expose the `information_schema` virtual tables (`tables`, `columns`, …)
    // so schema-introspection queries plan and run: `SHOW TABLES`,
    // `SHOW COLUMNS`, and `SELECT ... FROM information_schema.columns`. The
    // provider is synthesized lazily from the registered catalog, so it
    // reflects exactly the tables registered into the session.
    config.options_mut().catalog.information_schema = true;

    // DataFusion's rules, with ours before, between and after them:
    //  - `RowFilterUnderTopK` first, so DataFusion's filter pushdown sees the
    //    marked scans and drops their `FilterExec`.
    //  - `IdOrderUnderTopK` next, on the scans `RowFilterUnderTopK` left as
    //    scans of kept columns, so the filter pushdown that hands a top-k's
    //    bound to the scan finds it already reading in id order.
    //  - `RestoreRequirements` right after DataFusion's first projection
    //    pushdown, which can leave a sort without a column it needs.
    //  - `RightSizeJoinBuild` after DataFusion's, for two reasons: its node
    //    passes no filter or projection down, so it must not be in the plan
    //    while DataFusion pushes those into a join's build side, and
    //    `JoinSelection` swaps join sides, which would carry a node placed
    //    earlier onto the probe side. It copies build columns whose buffers
    //    are much larger than their rows, so the join is charged for the rows
    //    it keeps.
    //  - `RightSizeSortInput` after DataFusion's too, since its node also
    //    stops pushdown. Under a sort that buffers view columns, it copies
    //    those whose buffers are much larger than their rows, so the sort is
    //    charged for the rows it holds.
    //  - `JsonPathsIntoScan` after DataFusion's rules, once its projection
    //    pushdown has left a filter's JSON function calls above the scan, to
    //    compute them in the scan, where a file reads a typed path's column.
    //  - `FilterIntoCachedScan` after DataFusion's rules, once filters sit
    //    over the scans they read, to check a `WHERE` in a scan of kept
    //    columns on the columns as kept.
    //  - `KeepSortedRoot` after DataFusion's rules, to remove the round-robin
    //    repartition that `EnforceDistribution` adds above a sorted result,
    //    which would return an `ORDER BY` out of order.
    //  - `ScanOrderUnderLimit` after DataFusion's rules, once `LimitPushdown`
    //    has set the gather's fetch, to read a scan under a `LIMIT` with no
    //    `ORDER BY` in file order, the same rows on every run. Before
    //    `StageLimitGathers`, which keeps that order.
    //  - `StageLimitGathers` after DataFusion's rules, once `EnforceDistribution`
    //    has split a filtered scan and `LimitPushdown` has set the gather's
    //    fetch, to start its partitions in two stages under a small `LIMIT`.
    //  - `ZerosInTopK` right before DataFusion's last filter pushdown, once
    //    every top-k is placed, so the scans are handed the bound it corrects.
    //  - `ReadAheadUnderLimit` last, once DataFusion has placed every limit,
    //    to mark the scans a `LIMIT` or top-k can stop early, so their
    //    read-ahead holds to what they read.
    // And one of DataFusion's is swapped for our own: `AggregateStatistics`
    // becomes `AggregateStatisticsWithoutJoins`, so an aggregate over a join
    // is not answered from statistics the join copied from its inputs.
    let mut rules = PhysicalOptimizer::new().rules;
    let replaced = AggregateStatistics::new();
    if let Some(rule) = rules.iter_mut().find(|rule| rule.name() == replaced.name()) {
        *rule = Arc::new(AggregateStatisticsWithoutJoins);
    }
    let pushdown = ProjectionPushdown::new();
    let pushed = rules.iter().position(|rule| rule.name() == pushdown.name());
    let pushed = pushed.ok_or_else(|| {
        DataFusionError::Internal(format!("no optimizer rule is named {}", pushdown.name()))
    })?;
    rules.insert(pushed + 1, Arc::new(RestoreRequirements));
    rules.insert(0, Arc::new(RowFilterUnderTopK::new(Arc::clone(budget))));
    rules.insert(1, Arc::new(IdOrderUnderTopK));
    let bounds_pushed = rules
        .iter()
        .rposition(|rule| rule.name() == BOUNDS_PUSHDOWN);
    let bounds_pushed = bounds_pushed.ok_or_else(|| {
        DataFusionError::Internal(format!("no optimizer rule is named {BOUNDS_PUSHDOWN}"))
    })?;
    rules.insert(bounds_pushed, Arc::new(ZerosInTopK));
    rules.push(Arc::new(RightSizeJoinBuild));
    rules.push(Arc::new(RightSizeSortInput));
    rules.push(Arc::new(JsonPathsIntoScan));
    rules.push(Arc::new(FilterIntoCachedScan));
    rules.push(Arc::new(KeepSortedRoot));
    rules.push(Arc::new(ScanOrderUnderLimit));
    rules.push(Arc::new(StageLimitGathers));
    rules.push(Arc::new(ReadAheadUnderLimit));
    let mut builder = SessionStateBuilder::new()
        .with_config(config)
        .with_runtime_env(budgeted_runtime(budget, spill)?)
        .with_default_features()
        // A scalar subquery in a `VALUES` cell would be evaluated while the
        // list is planned, before the subquery has run; this plans such a
        // list as one-row projections instead (see the rule's module).
        .with_optimizer_rule(Arc::new(ValuesSubqueryRewrite));
    *builder.physical_optimizers() = Some(PhysicalOptimizer::with_rules(rules));
    Ok(SessionContext::new_with_state(builder.build()))
}

#[cfg(test)]
mod tests {
    use std::{fmt, io::Write};

    use async_trait::async_trait;
    use datafusion::{
        arrow::{
            array::{
                Array, AsArray, BinaryViewArray, Int64Array, StringArray, StringViewArray,
                StringViewBuilder, UInt32Array,
            },
            compute::take,
            datatypes::{DataType, Field, Int64Type, Schema, SchemaRef},
            record_batch::RecordBatch,
            util::{display::array_value_to_string, pretty::pretty_format_batches},
        },
        catalog::Session,
        common::{Statistics, stats::Precision, tree_node::TreeNodeRecursion},
        datasource::{MemTable, TableProvider},
        execution::{TaskContext, memory_pool::MemoryConsumer},
        logical_expr::{Expr, TableType},
        physical_expr::PhysicalExpr,
        physical_plan::{
            ChildStats, DisplayAs, DisplayFormatType, ExecutionPlan, PlanProperties,
            SendableRecordBatchStream, collect, displayable, metrics::MetricsSet,
            statistics::StatisticsArgs,
        },
    };
    use tokio::runtime::{Builder, Runtime};

    use super::*;
    use crate::{memory::tests::Holder, supertable::query::join_build_size::RIGHT_SIZED_BATCHES};

    /// A limit far above one query's needs: the floor is its quarter.
    const LARGE_LIMIT: usize = 64 << 30;
    /// A limit below one query's needs: the floor is all of it.
    const SMALL_LIMIT: usize = 100 << 20;

    /// The floor is a quarter of a large limit, one query's peak plus a sort reservation per
    /// partition where that is more, and the whole of a limit smaller than that.
    #[test]
    fn the_floor_is_a_quarter_or_a_query_with_its_sorts() {
        let config = SessionConfig::new();
        let query = FOREGROUND_QUERY_BYTES
            + config.target_partitions() * config.options().execution.sort_spill_reservation_bytes;
        assert_eq!(
            foreground_floor(LARGE_LIMIT),
            (LARGE_LIMIT / FLOOR_SHARE_DIVISOR).max(query)
        );
        let middle = 2 * query;
        assert_eq!(foreground_floor(middle), query);
        assert_eq!(foreground_floor(SMALL_LIMIT), SMALL_LIMIT);
    }

    /// Rows per input batch in the tests below: DataFusion's default batch
    /// size.
    const BATCH_ROWS: usize = 8 * 1024;
    /// Partitions the partitioned hash join test runs on.
    const JOIN_PARTITIONS: usize = 4;
    /// DataFusion's hash join metric for the bytes its build side charged to
    /// the memory pool, summed over its partitions.
    const BUILD_MEM_USED: &str = "build_mem_used";

    #[test]
    fn measured_pool_never_refuses() {
        let budget = ConnectionMemoryBudget::measured();
        let pool: Arc<dyn MemoryPool> = Arc::new(ConnectionBudgetPool {
            budget: Arc::clone(&budget),
        });
        let res = MemoryConsumer::new("t").register(&pool);
        res.try_grow(1 << 30).expect("measured never refuses");
        assert_eq!(pool.reserved(), 1 << 30);
        assert!(matches!(pool.memory_limit(), MemoryLimit::Infinite));
    }

    #[test]
    fn bounded_pool_refuses_past_the_gate() {
        // 1000 configured -> gate at 900.
        let budget = ConnectionMemoryBudget::with_limit(1000);
        let pool: Arc<dyn MemoryPool> = Arc::new(ConnectionBudgetPool {
            budget: Arc::clone(&budget),
        });
        assert!(matches!(pool.memory_limit(), MemoryLimit::Finite(900)));

        let res = MemoryConsumer::new("t").register(&pool);
        res.try_grow(900).expect("exactly at the gate fits");
        res.try_grow(1)
            .expect_err("one byte over the gate is refused");

        // A refusal leaves the counter untouched, and shrink frees it.
        assert_eq!(pool.reserved(), 900);
        res.shrink(900);
        assert_eq!(pool.reserved(), 0);
    }

    #[test]
    fn a_refused_operator_takes_back_what_read_ahead_holds() {
        // A hash join's build side can't spill, so it needs read-ahead's
        // memory back. 1000 configured -> gate 900, 600 held.
        let budget = ConnectionMemoryBudget::with_limit(1000);
        let held = Holder::holding(&budget, 600);
        let pool: Arc<dyn MemoryPool> = Arc::new(ConnectionBudgetPool {
            budget: Arc::clone(&budget),
        });
        let build = MemoryConsumer::new("build").register(&pool);
        build
            .try_grow(800)
            .expect("fits once read-ahead gives back");
        assert_eq!(held.asked(), 1);
        assert_eq!(pool.reserved(), 800);
    }

    #[test]
    fn pools_over_one_budget_share_the_counter() {
        // Two pools, one budget: the ceiling binds the connection, not one ctx.
        let budget = ConnectionMemoryBudget::with_limit(1000); // gate 900
        let pool_a: Arc<dyn MemoryPool> = Arc::new(ConnectionBudgetPool {
            budget: Arc::clone(&budget),
        });
        let pool_b: Arc<dyn MemoryPool> = Arc::new(ConnectionBudgetPool {
            budget: Arc::clone(&budget),
        });
        let a = MemoryConsumer::new("a").register(&pool_a);
        let b = MemoryConsumer::new("b").register(&pool_b);

        a.try_grow(600).expect("fits");
        b.try_grow(300).expect("600 + 300 = 900 fits");
        b.try_grow(1).expect_err("the two pools share one ceiling");
    }

    #[test]
    fn grow_charges_past_the_limit_for_unspillable_reservations() {
        // `grow` is infallible (DataFusion's must-succeed reservations): it
        // charges via grow_unchecked, so usage can pass the gate.
        let budget = ConnectionMemoryBudget::with_limit(1000); // gate 900
        let pool: Arc<dyn MemoryPool> = Arc::new(ConnectionBudgetPool { budget });
        let res = MemoryConsumer::new("must-succeed").register(&pool);
        res.grow(5000); // far past the gate, infallible
        assert_eq!(pool.reserved(), 5000);
    }

    // Sum, over the whole plan tree, of the metric `read` picks from each node.
    fn total_metric(
        plan: &dyn ExecutionPlan,
        read: &dyn Fn(&MetricsSet) -> Option<usize>,
    ) -> usize {
        let here = plan.metrics().and_then(|m| read(&m)).unwrap_or(0);
        here + plan
            .children()
            .iter()
            .map(|c| total_metric(c.as_ref(), read))
            .sum::<usize>()
    }

    /// Whether the first column of `batches` is in ascending order, comparing
    /// each value's display string (so keys must sort as strings).
    fn is_sorted(batches: &[RecordBatch]) -> bool {
        let values: Vec<String> = batches
            .iter()
            .flat_map(|b| {
                (0..b.num_rows())
                    .map(move |row| array_value_to_string(b.column(0), row).expect("value"))
            })
            .collect();
        values.windows(2).all(|w| w[0] <= w[1])
    }

    /// Sort `batches` by their string column under a bounded budget; returns
    /// `(rows_out, in_order, spill_count)`. Reservation + single partition are
    /// pinned so the sizing is deterministic (see the caller).
    async fn run_sorted_query(
        schema: &Arc<Schema>,
        batches: &[RecordBatch],
        configured_bytes: u64,
        reservation_bytes: usize,
    ) -> (usize, bool, usize) {
        sort_through(schema, batches, configured_bytes, reservation_bytes, None)
            .await
            .expect("collect")
    }

    /// [`run_sorted_query`], spilling through `spill`, with the query's
    /// error handed back.
    async fn sort_through(
        schema: &Arc<Schema>,
        batches: &[RecordBatch],
        configured_bytes: u64,
        reservation_bytes: usize,
        spill: Option<&SqlSpill>,
    ) -> DfResult<(usize, bool, usize)> {
        let budget = ConnectionMemoryBudget::with_limit(configured_bytes);

        // Build through the production runtime + pool wiring (`budgeted_runtime`);
        // only the SessionConfig is tuned here (that's DataFusion's, not our
        // wiring) so the sort spills deterministically.
        let runtime = budgeted_runtime(&budget, spill).expect("runtime env");
        let mut cfg = SessionConfig::new();
        cfg.options_mut().execution.sort_spill_reservation_bytes = reservation_bytes;
        // One partition = one sorter. The default (num_cpus) gives N sorters,
        // each reserving its own merge budget, which crosses the gate for
        // unrelated reasons.
        cfg.options_mut().execution.target_partitions = 1;
        let ctx = SessionContext::new_with_config_rt(cfg, runtime);
        let table =
            MemTable::try_new(Arc::clone(schema), vec![batches.to_vec()]).expect("memtable");
        ctx.register_table("t", Arc::new(table)).expect("register");

        let df = ctx.sql("SELECT s FROM t ORDER BY s").await.expect("plan");
        let plan = df.create_physical_plan().await.expect("physical plan");
        let out = collect(Arc::clone(&plan), ctx.task_ctx()).await?;
        let rows: usize = out.iter().map(|b| b.num_rows()).sum();
        Ok((
            rows,
            is_sorted(&out),
            total_metric(plan.as_ref(), &MetricsSet::spill_count),
        ))
    }

    /// `rows` rows of one 64-byte string column `s`: an 8-digit key counting
    /// down, so `ORDER BY` reverses them all, and filler. In batches of
    /// [`BATCH_ROWS`], so a sort can spill between them.
    fn descending_key_batches(rows: usize) -> (Arc<Schema>, Vec<RecordBatch>) {
        let filler = "x".repeat(56);
        let schema = Arc::new(Schema::new(vec![Field::new("s", DataType::Utf8, false)]));
        let batches = (0..rows)
            .step_by(BATCH_ROWS)
            .map(|start| {
                let vals: Vec<String> = (start..(start + BATCH_ROWS).min(rows))
                    .map(|i| format!("{:08}{filler}", rows - 1 - i))
                    .collect();
                RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(StringArray::from(vals))])
                    .expect("batch")
            })
            .collect();
        (schema, batches)
    }

    /// A connection with a disk cache folder spills its SQL into a folder
    /// under it, within a share of the disk, through one disk manager. A
    /// query that would spill past the limit fails alone, and the folder
    /// goes with the connection.
    #[test]
    fn sql_spills_under_the_cache_folder_within_a_limit() {
        const ROWS: usize = 512 * 1024;
        const RESERVATION: usize = 20 * 1024 * 1024;
        const TIGHT_BUDGET_BYTES: u64 = 32 * 1024 * 1024;
        const ROOMY_BUDGET_BYTES: u64 = 256 * 1024 * 1024;
        /// Less than the sort spills.
        const TINY_SPILL_LIMIT_BYTES: u64 = 1024 * 1024;
        let cache = tempfile::tempdir().expect("cache folder");
        let folder = cache.path().join(SQL_SPILL_SUBDIR);
        let (schema, batches) = descending_key_batches(ROWS);
        let runtime = Runtime::new().expect("tokio runtime");

        let spill = SqlSpill::under(cache.path());
        let disk_manager = spill.disk_manager().expect("spill folder");
        assert!(
            disk_manager
                .temp_dir_paths()
                .iter()
                .all(|path| path.starts_with(&folder))
        );
        let (_, disk_bytes) = disk_space(cache.path()).expect("disk size");
        let disk_share = disk_bytes / SQL_SPILL_DISK_SHARE_DIVISOR;
        assert_eq!(
            disk_manager.max_temp_directory_size(),
            disk_share.min(DEFAULT_MAX_TEMP_DIRECTORY_SIZE)
        );
        assert!(Arc::ptr_eq(
            &disk_manager,
            &spill.disk_manager().expect("spill folder")
        ));
        let (rows, sorted, spills) = runtime
            .block_on(sort_through(
                &schema,
                &batches,
                TIGHT_BUDGET_BYTES,
                RESERVATION,
                Some(&spill),
            ))
            .expect("a sort that spills within the limit");
        assert_eq!((rows, sorted), (ROWS, true));
        assert!(spills > 0);
        drop(disk_manager);
        drop(spill);
        assert_eq!(
            std::fs::read_dir(&folder).expect("spill folder").count(),
            0,
            "the connection's folder goes with it"
        );

        let spill = SqlSpill::under_with_limit(cache.path(), TINY_SPILL_LIMIT_BYTES);
        let error = runtime
            .block_on(sort_through(
                &schema,
                &batches,
                TIGHT_BUDGET_BYTES,
                RESERVATION,
                Some(&spill),
            ))
            .expect_err("a sort that spills past the limit");
        assert!(is_spill_limit_refusal(&error), "{error}");
        let (rows, sorted, spills) = runtime
            .block_on(sort_through(
                &schema,
                &batches,
                ROOMY_BUDGET_BYTES,
                RESERVATION,
                Some(&spill),
            ))
            .expect("the next query runs");
        assert_eq!((rows, sorted, spills), (ROWS, true, 0));
    }

    /// A connection's queries share one spill limit: what one query has
    /// spilled counts against the next, which fails alone with the
    /// resources error, and runs once the first has let its spill go.
    #[test]
    fn a_connections_queries_share_the_spill_limit() {
        const ROWS: usize = 512 * 1024;
        const RESERVATION: usize = 20 * 1024 * 1024;
        const TIGHT_BUDGET_BYTES: u64 = 32 * 1024 * 1024;
        /// More than the sort spills.
        const SPILL_LIMIT_BYTES: u64 = 256 * 1024 * 1024;
        let cache = tempfile::tempdir().expect("cache folder");
        let (schema, batches) = descending_key_batches(ROWS);
        let runtime = Runtime::new().expect("tokio runtime");
        let spill = SqlSpill::under_with_limit(cache.path(), SPILL_LIMIT_BYTES);
        let sort = || {
            runtime.block_on(sort_through(
                &schema,
                &batches,
                TIGHT_BUDGET_BYTES,
                RESERVATION,
                Some(&spill),
            ))
        };

        // What another query of the connection holds on disk mid-sort.
        let disk_manager = spill.disk_manager().expect("spill folder");
        let held = disk_manager
            .create_tmp_file("another query's spill")
            .expect("spill file");
        // Bytes written through the spill file's writer count against the limit.
        let mut writer = held.open_writer().expect("spill writer");
        writer
            .write_all(&vec![0u8; SPILL_LIMIT_BYTES as usize])
            .expect("fill");
        writer.finish().expect("count the spill");
        drop(writer);

        let error = sort().expect_err("the limit is already spilled");
        assert!(is_spill_limit_refusal(&error), "{error}");
        drop(held);
        let (rows, sorted, spills) = sort().expect("room once the other spill is gone");
        assert_eq!((rows, sorted), (ROWS, true));
        assert!(spills > 0);
    }

    /// A connection whose spill folder cannot be made still runs its SQL:
    /// its queries spill to the OS temp directory, as without a disk cache.
    #[test]
    fn sql_still_spills_when_its_folder_cannot_be_made() {
        const ROWS: usize = 512 * 1024;
        const RESERVATION: usize = 20 * 1024 * 1024;
        const TIGHT_BUDGET_BYTES: u64 = 32 * 1024 * 1024;
        let cache = tempfile::tempdir().expect("cache folder");
        // A file where the folder would go.
        std::fs::write(cache.path().join(SQL_SPILL_SUBDIR), b"").expect("blocking file");
        let (schema, batches) = descending_key_batches(ROWS);
        let spill = SqlSpill::under(cache.path());
        assert!(spill.disk_manager().is_none());

        let (rows, sorted, spills) = Runtime::new()
            .expect("tokio runtime")
            .block_on(sort_through(
                &schema,
                &batches,
                TIGHT_BUDGET_BYTES,
                RESERVATION,
                Some(&spill),
            ))
            .expect("the sort spills elsewhere");
        assert_eq!((rows, sorted), (ROWS, true));
        assert!(spills > 0);
    }

    #[test]
    fn bounded_pool_spills_a_large_sort_and_returns_correct_results() {
        // Spill, don't refuse. 32 MiB of data through an 8.8 MiB buffer can only
        // finish by spilling, so correct+complete output proves it spilled, and
        // spill_count > 0 confirms it. The generous run below (no spill) shows
        // the spill was the budget's doing. Sizing:
        //
        //   gate               28.8 MiB   (90% of 32 MiB configured)
        //   merge reservation  20 MiB     (held back for the merge; RESERVATION)
        //   sort buffer         8.8 MiB   (gate - reservation)
        //   data               32 MiB     (524,288 rows x 64 B)
        const ROWS: usize = 512 * 1024; // 524,288 rows
        const RESERVATION: usize = 20 * 1024 * 1024; // big, to shrink the buffer

        // Column `s`: 8-digit key + 56 B filler = 64 B/row, keys counting DOWN so
        // ORDER BY must reverse all of them:
        //   "00524287xxx..." ... "00000000xxx..."  ->  "00000000..." ... "00524287..."
        // Filler just pads to 64 B (so ~512k rows = ~32 MiB). Many small batches
        // so the sort can spill between them, not one un-splittable input.
        let (schema, batches) = descending_key_batches(ROWS);

        let runtime = Runtime::new().expect("tokio runtime");
        runtime.block_on(async {
            // Tight: 32 MiB budget, data > buffer -> spills.
            let (rows, sorted, spills) =
                run_sorted_query(&schema, &batches, 32 * 1024 * 1024, RESERVATION).await;
            assert_eq!(rows, ROWS, "every row comes back despite spilling");
            assert!(sorted, "spilled sort still returns rows in order");
            assert!(spills > 0, "the sort must spill under the tight budget");

            // Generous: 256 MiB budget, gate >> data -> no spill.
            let (rows, sorted, spills) =
                run_sorted_query(&schema, &batches, 256 * 1024 * 1024, RESERVATION).await;
            assert_eq!(rows, ROWS);
            assert!(sorted);
            assert_eq!(spills, 0, "a generous budget sorts in memory, no spill");
        });
    }

    #[test]
    fn budget_counter_climbs_per_query_and_returns_to_baseline() {
        // A measured budget tracks usage without ever refusing. Run the same
        // GROUP BY three times on one shared budget:
        //  - each query reserves (peak climbs above 0), then frees it all (used -> 0);
        //  - the peak stays flat across runs, so nothing leaks between queries.
        // Single partition keeps the reservations reproducible run-to-run.
        const GROUPS: usize = 50 * 1024;

        let schema = Arc::new(Schema::new(vec![Field::new("s", DataType::Utf8, false)]));
        let vals: Vec<String> = (0..GROUPS).map(|i| format!("key-{i}")).collect();
        let batch =
            RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(StringArray::from(vals))])
                .expect("batch");

        // One shared budget across all the queries below (as on a connection).
        let budget = ConnectionMemoryBudget::measured();

        let runtime_env = Runtime::new().expect("tokio runtime");
        runtime_env.block_on(async {
            let mut prev_peak = 0;
            for i in 0..3 {
                // Fresh ctx per query, all sharing the one budget.
                let rt = budgeted_runtime(&budget, None).expect("runtime env");

                let mut cfg = SessionConfig::new();
                cfg.options_mut().execution.target_partitions = 1;

                let ctx = SessionContext::new_with_config_rt(cfg, rt);
                let table = MemTable::try_new(Arc::clone(&schema), vec![vec![batch.clone()]])
                    .expect("memtable");

                ctx.register_table("t", Arc::new(table)).expect("register");

                let rows: usize = ctx
                    .sql("SELECT s, COUNT(*) FROM t GROUP BY s")
                    .await
                    .expect("plan")
                    .collect()
                    .await
                    .expect("collect")
                    .iter()
                    .map(|b| b.num_rows())
                    .sum();

                assert_eq!(rows, GROUPS);

                let peak = budget.peak();

                assert!(peak > 0, "query {i} reserved against the budget");
                assert_eq!(budget.used(), 0, "query {i} freed all its reservations");

                if i > 0 {
                    assert_eq!(
                        peak, prev_peak,
                        "identical queries hold a flat peak (no leak)"
                    );
                }

                prev_peak = peak;
            }
        });
    }

    /// `t`: a `Utf8View` group key `g` (zero-padded, so it sorts as a string)
    /// and an `Int64` value `v`, spread over `PARTITIONS` partitions.
    const PARTITIONS: usize = 8;
    const ROWS_PER_PARTITION: usize = 8192;
    /// Enough groups that the result spans several batches, so a split of the
    /// sorted result into partitions shows. With one batch, a split leaves it
    /// all in one partition and the result looks sorted by luck.
    const GROUPS: usize = 20_000;
    /// Digits of the zero-padded group key.
    const KEY_DIGITS: usize = 5;
    /// Rows the top-k shape keeps.
    const TOP_K: usize = 100;

    /// A session over `t`, pinned to `PARTITIONS` target partitions so the
    /// plan is parallel on any host.
    async fn scalar_subquery_session() -> SessionContext {
        let schema = Arc::new(Schema::new(vec![
            Field::new("g", DataType::Utf8View, false),
            Field::new("v", DataType::Int64, false),
        ]));
        let partitions: Vec<Vec<RecordBatch>> = (0..PARTITIONS)
            .map(|p| {
                let groups = StringViewArray::from_iter_values(
                    (0..ROWS_PER_PARTITION)
                        .map(|i| format!("{:0KEY_DIGITS$}", (i * PARTITIONS + p) % GROUPS)),
                );
                let vals = Int64Array::from_iter_values(0..ROWS_PER_PARTITION as i64);
                vec![
                    RecordBatch::try_new(
                        Arc::clone(&schema),
                        vec![Arc::new(groups), Arc::new(vals)],
                    )
                    .expect("batch"),
                ]
            })
            .collect();
        let ctx =
            budgeted_session_context(&ConnectionMemoryBudget::measured(), None).expect("session");
        ctx.sql(&format!(
            "SET datafusion.execution.target_partitions = {PARTITIONS}"
        ))
        .await
        .expect("set partitions");
        let table = MemTable::try_new(schema, partitions).expect("memtable");
        ctx.register_table("t", Arc::new(table)).expect("register");
        ctx
    }

    /// Grouped queries over a string key with an uncorrelated scalar subquery,
    /// in `WHERE`, in the `SELECT` list, in `ORDER BY` and under a top-k,
    /// return their groups in `ORDER BY` order from one partition. Without
    /// `KeepSortedRoot`'s step into the `ScalarSubqueryExec` root's first
    /// child, the round-robin repartition above the output cast splits the
    /// sorted result. A top-k's result fits one batch and comes back sorted
    /// even when split, so the partition count is what catches it there.
    #[test]
    fn order_by_survives_an_uncorrelated_scalar_subquery() {
        let queries = [
            (
                "SELECT g, count(*) AS n FROM t \
                 WHERE v > (SELECT avg(v) FROM t) GROUP BY g ORDER BY g"
                    .to_string(),
                GROUPS,
            ),
            (
                "SELECT g, (SELECT max(v) FROM t) AS m FROM t GROUP BY g ORDER BY g".to_string(),
                GROUPS,
            ),
            (
                "SELECT g FROM t GROUP BY g \
                 ORDER BY concat(g, (SELECT CAST(max(v) AS VARCHAR) FROM t))"
                    .to_string(),
                GROUPS,
            ),
            (
                format!(
                    "SELECT g, count(*) AS n FROM t \
                     WHERE v > (SELECT avg(v) FROM t) GROUP BY g ORDER BY g LIMIT {TOP_K}"
                ),
                TOP_K,
            ),
        ];
        let runtime = Runtime::new().expect("tokio runtime");
        runtime.block_on(async {
            let ctx = scalar_subquery_session().await;
            for (sql, rows) in queries {
                let plan = ctx
                    .sql(&sql)
                    .await
                    .expect("plan")
                    .create_physical_plan()
                    .await
                    .expect("physical plan");
                assert_eq!(
                    plan.properties().output_partitioning().partition_count(),
                    1,
                    "the sorted result is split into partitions: {sql}"
                );
                let out = collect(plan, ctx.task_ctx()).await.expect("collect");
                assert_eq!(
                    out.iter().map(|b| b.num_rows()).sum::<usize>(),
                    rows,
                    "{sql}"
                );
                assert!(is_sorted(&out), "groups came back unsorted: {sql}");
            }
        });
    }

    /// A scalar subquery that returns more than one row is an error, not a
    /// join that repeats the outer rows: DataFusion's `ScalarSubqueryExec`
    /// stays on, and its older plan, a left join, would give a wrong count.
    #[test]
    fn a_scalar_subquery_returning_many_rows_is_an_error() {
        let runtime = Runtime::new().expect("tokio runtime");
        runtime.block_on(async {
            let ctx = scalar_subquery_session().await;
            let result = ctx
                .sql("SELECT count(*) FROM t WHERE v > (SELECT v FROM t)")
                .await
                .expect("plan")
                .collect()
                .await;
            let err = result.expect_err("a many-row scalar subquery fails");
            assert!(err.to_string().contains("more than one row"), "{err}");
        });
    }

    /// Names of the nodes directly under each sort in `plan`, a top-k
    /// included, each with the name of the node over that sort.
    fn sort_inputs(plan: &dyn ExecutionPlan, parent: &str) -> Vec<(String, String)> {
        let mut found: Vec<(String, String)> = plan
            .children()
            .iter()
            .flat_map(|child| sort_inputs(child.as_ref(), plan.name()))
            .collect();
        // A top-k is named `SortExec(TopK)`.
        if plan.name().starts_with("SortExec") {
            found.extend(
                plan.children()
                    .iter()
                    .map(|child| (child.name().to_owned(), parent.to_owned())),
            );
        }
        found
    }

    /// A [`MemTable`] whose scan estimates each column's distinct values as
    /// `distinct` does, as a table with distinct-count sketches reports them;
    /// a `MemTable` reports none.
    #[derive(Debug)]
    struct SketchedTable {
        table: MemTable,
        distinct: Vec<usize>,
    }

    impl SketchedTable {
        fn new(table: MemTable, distinct: &[usize]) -> Arc<Self> {
            assert_eq!(
                distinct.len(),
                table.schema().fields().len(),
                "one count per column"
            );
            Arc::new(Self {
                table,
                distinct: distinct.to_vec(),
            })
        }
    }

    #[async_trait]
    impl TableProvider for SketchedTable {
        fn schema(&self) -> SchemaRef {
            self.table.schema()
        }

        fn table_type(&self) -> TableType {
            TableType::Base
        }

        async fn scan(
            &self,
            state: &dyn Session,
            projection: Option<&[usize]>,
            filters: &[Expr],
            limit: Option<usize>,
        ) -> DfResult<Arc<dyn ExecutionPlan>> {
            let input = self.table.scan(state, projection, filters, limit).await?;
            let distinct = match projection {
                Some(columns) => columns.iter().map(|&i| self.distinct[i]).collect(),
                None => self.distinct.clone(),
            };
            Ok(Arc::new(SketchedExec { input, distinct }))
        }
    }

    /// [`SketchedTable`]'s scan: its input, with each column's distinct count
    /// estimated as `distinct` says.
    #[derive(Debug)]
    struct SketchedExec {
        input: Arc<dyn ExecutionPlan>,
        distinct: Vec<usize>,
    }

    impl DisplayAs for SketchedExec {
        fn fmt_as(&self, _t: DisplayFormatType, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            write!(f, "SketchedExec")
        }
    }

    impl ExecutionPlan for SketchedExec {
        fn name(&self) -> &'static str {
            "SketchedExec"
        }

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
            Ok(Arc::new(Self {
                input: children.remove(0),
                distinct: self.distinct.clone(),
            }))
        }

        fn child_stats_requests(&self, partition: Option<usize>) -> Vec<ChildStats> {
            vec![ChildStats::At(partition)]
        }

        fn statistics_from_inputs(
            &self,
            input_stats: &[Arc<Statistics>],
            _args: &StatisticsArgs,
        ) -> DfResult<Arc<Statistics>> {
            let mut stats = input_stats[0].as_ref().clone();
            for (column, &distinct) in stats.column_statistics.iter_mut().zip(&self.distinct) {
                column.distinct_count = Precision::Inexact(distinct);
            }
            Ok(Arc::new(stats))
        }

        fn execute(
            &self,
            partition: usize,
            context: Arc<TaskContext>,
        ) -> DfResult<SendableRecordBatchStream> {
            self.input.execute(partition, context)
        }
    }

    /// The schema of the sort tests' tables: an integer `k` and a text `v`,
    /// both non-null.
    fn key_value_schema() -> SchemaRef {
        Arc::new(Schema::new(vec![
            Field::new("k", DataType::Int64, false),
            Field::new("v", DataType::Utf8View, false),
        ]))
    }

    /// `RightSizeSortInput` copies the input of a sort that buffers view
    /// columns, and also casts a view key under the sort and back above it
    /// when the key's values are estimated mostly distinct. It leaves a
    /// top-k, a sort of plain columns and a computed key's view as they are,
    /// and doesn't cast a key of few values or one with no estimate.
    #[test]
    fn only_a_full_sort_of_view_columns_is_rewritten() {
        const ROWS: usize = 1000;
        /// Distinct values of `few`'s `v`.
        const FEW: usize = 10;
        let schema = key_value_schema();
        let table = |distinct: usize| {
            let batch = RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(Int64Array::from_iter_values((0..ROWS as i64).rev())),
                    Arc::new(StringViewArray::from_iter_values(
                        (0..ROWS).map(|i| format!("value {}", i % distinct)),
                    )),
                ],
            )
            .expect("batch");
            MemTable::try_new(Arc::clone(&schema), vec![vec![batch]]).expect("memtable")
        };
        let runtime = Runtime::new().expect("tokio runtime");
        runtime.block_on(async {
            let ctx = budgeted_session_context(&ConnectionMemoryBudget::measured(), None)
                .expect("session");
            ctx.register_table("t", SketchedTable::new(table(ROWS), &[ROWS, ROWS]))
                .expect("register");
            ctx.register_table("few", SketchedTable::new(table(FEW), &[ROWS, FEW]))
                .expect("register");
            ctx.register_table("unsketched", Arc::new(table(ROWS)))
                .expect("register");
            // The node under each sort, and the node over it when that is
            // the rule's cast; `None` where the sort's input is left alone.
            for (sql, rewritten) in [
                (
                    "SELECT k, v FROM t ORDER BY k",
                    Some(("RightSizeBuildExec", None)),
                ),
                (
                    "SELECT k, v FROM t ORDER BY v",
                    Some(("RightSizeBuildExec", Some("SortKeyCastExec"))),
                ),
                (
                    "SELECT k, v FROM t ORDER BY upper(v)",
                    Some(("RightSizeBuildExec", None)),
                ),
                (
                    "SELECT k, v FROM t ORDER BY upper(v), v",
                    Some(("RightSizeBuildExec", None)),
                ),
                // Each sort is cast: the cast under the window's keeps the
                // estimate for the final one.
                (
                    "SELECT k, v, row_number() OVER (PARTITION BY v ORDER BY k) AS n \
                     FROM t ORDER BY v DESC",
                    Some(("RightSizeBuildExec", Some("SortKeyCastExec"))),
                ),
                ("SELECT k, v FROM t ORDER BY v LIMIT 10", None),
                ("SELECT k FROM t ORDER BY k", None),
                (
                    "SELECT k, v FROM few ORDER BY v",
                    Some(("RightSizeBuildExec", None)),
                ),
                (
                    "SELECT k, v FROM unsketched ORDER BY v",
                    Some(("RightSizeBuildExec", None)),
                ),
            ] {
                let plan = ctx
                    .sql(sql)
                    .await
                    .expect("plan")
                    .create_physical_plan()
                    .await
                    .expect("physical plan");
                let shape = displayable(plan.as_ref()).indent(true).to_string();
                let sorts = sort_inputs(plan.as_ref(), "");
                assert!(!sorts.is_empty(), "{sql}: no sort in\n{shape}");
                for (input, parent) in &sorts {
                    match rewritten {
                        Some((node, over)) => {
                            assert_eq!(input, node, "{sql}:\n{shape}");
                            match over {
                                Some(over) => assert_eq!(parent, over, "{sql}:\n{shape}"),
                                None => assert!(
                                    !shape.contains("SortKeyCastExec"),
                                    "{sql}: no key is cast:\n{shape}"
                                ),
                            }
                        }
                        None => assert!(
                            !["RightSizeBuildExec", "SortKeyCastExec"].contains(&input.as_str()),
                            "{sql}:\n{shape}"
                        ),
                    }
                }
            }
        });
    }

    /// Filler after each value's 16-digit row number in [`view_slices`]:
    /// 64-byte strings, long enough to live in the buffers, not inline in
    /// the view.
    const SLICE_FILLER_BYTES: usize = 48;

    /// The value [`view_slices`] gives source row `i`; values sort as their
    /// rows do.
    fn slice_value(i: usize) -> String {
        format!("{i:016}{}", "x".repeat(SLICE_FILLER_BYTES))
    }

    /// A table of `k` and `v`, a [`slice_value`] string view, over one in
    /// every `keep_every` of `source_rows` source rows. Each `v` is a slice
    /// of one array whose buffers hold every source row, as a scan's or a
    /// filter's string batches point into a whole page or block (a `take`
    /// keeps the buffers). `k` counts down, so sorting by either column
    /// reverses the rows. Returns the table's batches of [`BATCH_ROWS`] and
    /// the kept source rows.
    fn view_slices(source_rows: usize, keep_every: usize) -> (Vec<RecordBatch>, Vec<usize>) {
        let source = StringViewArray::from_iter_values((0..source_rows).map(slice_value));
        let kept_rows: Vec<usize> = (0..source_rows).step_by(keep_every).collect();
        let indices = UInt32Array::from_iter_values(kept_rows.iter().map(|&i| i as u32));
        let values = take(&source, &indices, None).expect("take");
        let keys = Int64Array::from_iter_values(kept_rows.iter().map(|&i| -(i as i64)));
        let schema = key_value_schema();
        let batches = (0..kept_rows.len())
            .step_by(BATCH_ROWS)
            .map(|start| {
                let len = BATCH_ROWS.min(kept_rows.len() - start);
                RecordBatch::try_new(
                    Arc::clone(&schema),
                    vec![Arc::new(keys.slice(start, len)), values.slice(start, len)],
                )
                .expect("batch")
            })
            .collect();
        (batches, kept_rows)
    }

    /// The `(k, v)` rows of `batches`, in order.
    fn key_value_rows(batches: &[RecordBatch]) -> Vec<(i64, String)> {
        batches
            .iter()
            .flat_map(|batch| {
                let keys = batch.column(0).as_primitive::<Int64Type>();
                (0..batch.num_rows())
                    .map(|row| {
                        let value = array_value_to_string(batch.column(1), row).expect("value");
                        (keys.value(row), value)
                    })
                    .collect::<Vec<_>>()
            })
            .collect()
    }

    /// Runs `sql` over `batches` as table `t`, its columns estimated to hold
    /// `distinct` values each, on one partition, in our session on a
    /// `configured`-byte budget, or in plain DataFusion on the same budget
    /// when `plain`. Returns the result, the plan's total
    /// `RIGHT_SIZED_BATCHES`, and the most the budget was charged.
    async fn sort_on_budget(
        batches: &[RecordBatch],
        distinct: &[usize],
        sql: &str,
        configured: u64,
        plain: bool,
    ) -> DfResult<(Vec<RecordBatch>, usize, usize)> {
        let budget = ConnectionMemoryBudget::with_limit(configured);
        let ctx = if plain {
            SessionContext::new_with_config_rt(
                SessionConfig::new(),
                budgeted_runtime(&budget, None)?,
            )
        } else {
            budgeted_session_context(&budget, None)?
        };
        ctx.sql("SET datafusion.execution.target_partitions = 1")
            .await?;
        let table = MemTable::try_new(batches[0].schema(), vec![batches.to_vec()])?;
        ctx.register_table("t", SketchedTable::new(table, distinct))?;
        let plan = ctx.sql(sql).await?.create_physical_plan().await?;
        let out = collect(Arc::clone(&plan), ctx.task_ctx()).await?;
        let right_sized = total_metric(plan.as_ref(), &|m| {
            m.sum_by_name(RIGHT_SIZED_BATCHES).map(|v| v.as_usize())
        });
        Ok((out, right_sized, budget.peak()))
    }

    /// A sort by a plain column of [`view_slices`], each charged for the
    /// whole source buffer, fits a 32 MiB budget once `RightSizeSortInput`
    /// copies them, with the rows in order. Plain DataFusion refuses it:
    ///
    ///   source       512 Ki 64-byte strings, ~32 MiB of buffers
    ///   kept         every 16th row: 32 Ki rows
    ///   each slice   8,192 rows, ~0.7 MB of rows, charged ~32 MiB
    ///   gate         28.8 MiB (90% of 32 MiB), less the merge's reservation
    #[test]
    fn a_sort_of_view_slices_of_one_large_buffer_fits_once_they_are_copied() {
        const SOURCE_ROWS: usize = 512 * 1024;
        const KEEP_EVERY: usize = 16;
        const CONFIGURED: u64 = 32 * 1024 * 1024;
        const SQL: &str = "SELECT k, v FROM t ORDER BY k";
        let (batches, kept_rows) = view_slices(SOURCE_ROWS, KEEP_EVERY);
        assert!(batches.len() > 1, "the sort buffers several slices");
        let want: Vec<(i64, String)> = kept_rows
            .iter()
            .rev()
            .map(|&i| (-(i as i64), slice_value(i)))
            .collect();
        let runtime = Runtime::new().expect("tokio runtime");
        runtime.block_on(async {
            let distinct = [kept_rows.len(); 2];
            let (out, right_sized, _) = sort_on_budget(&batches, &distinct, SQL, CONFIGURED, false)
                .await
                .expect("the copied slices fit the budget");
            assert_eq!(key_value_rows(&out), want, "every row, in key order");
            assert!(right_sized > 0, "the slices were copied");
            let err = sort_on_budget(&batches, &distinct, SQL, CONFIGURED, true)
                .await
                .expect_err("without the copy each slice is charged the whole buffer");
            assert!(
                matches!(err.find_root(), DataFusionError::ResourcesExhausted(_)),
                "{err}"
            );
        });
    }

    /// `batches` batches of [`BATCH_ROWS`] rows of `k` and a [`slice_value`]
    /// string view `v`, each owning buffers sized to its rows, so the copy
    /// step finds nothing to copy. `k` counts down.
    fn owned_view_batches(batches: usize) -> Vec<RecordBatch> {
        let schema = key_value_schema();
        (0..batches)
            .map(|b| {
                let rows = b * BATCH_ROWS..(b + 1) * BATCH_ROWS;
                RecordBatch::try_new(
                    Arc::clone(&schema),
                    vec![
                        Arc::new(Int64Array::from_iter_values(
                            rows.clone().map(|i| -(i as i64)),
                        )),
                        Arc::new(StringViewArray::from_iter_values(rows.map(slice_value))),
                    ],
                )
                .expect("batch")
            })
            .collect()
    }

    /// A sort by a text key of unique values is charged about what the same
    /// sort of plain strings is, once `RightSizeSortInput` casts the key to
    /// `LargeUtf8` under it, with the rows in order. DataFusion charges a
    /// sort by view keys about twice their size; these batches own tight
    /// buffers, so the copy alone saves nothing. Measured without the cast:
    /// 610 MiB against 330 MiB.
    ///
    ///   rows    2 Mi 64-byte keys, ~128 MiB of text, one partition
    ///   budget  4 GiB, far above what either sort needs
    #[test]
    fn a_sort_by_a_text_key_is_charged_like_one_by_plain_strings() {
        const BATCHES: usize = 256;
        const CONFIGURED: u64 = 4 * 1024 * 1024 * 1024;
        /// Most the view-key sort may be charged over the plain-string one.
        const SLACK: f64 = 1.25;
        const SQL: &str = "SELECT k, v FROM t ORDER BY v DESC";
        const PLAIN_SQL: &str =
            "SELECT k, v FROM (SELECT k, arrow_cast(v, 'LargeUtf8') AS v FROM t) ORDER BY v DESC";
        let batches = owned_view_batches(BATCHES);
        let want: Vec<(i64, String)> = (0..BATCHES * BATCH_ROWS)
            .rev()
            .map(|i| (-(i as i64), slice_value(i)))
            .collect();
        let runtime = Runtime::new().expect("tokio runtime");
        runtime.block_on(async {
            let distinct = [BATCHES * BATCH_ROWS; 2];
            let (out, _, peak) = sort_on_budget(&batches, &distinct, SQL, CONFIGURED, false)
                .await
                .expect("the view-key sort runs");
            assert_eq!(key_value_rows(&out), want, "every row, in key order");
            let (_, _, plain_peak) =
                sort_on_budget(&batches, &distinct, PLAIN_SQL, CONFIGURED, false)
                    .await
                    .expect("the plain-string sort runs");
            assert!(
                peak as f64 <= plain_peak as f64 * SLACK,
                "the view-key sort was charged {peak} B, the plain-string one {plain_peak} B"
            );
        });
    }

    /// Distinct values of `v` in [`few_value_batches`].
    const FEW_VALUES: usize = 50;
    /// Bytes of each of them: long enough to live in the buffers, not inline
    /// in the view.
    const FEW_VALUE_BYTES: usize = 100;

    /// `batches` batches of [`BATCH_ROWS`] rows of `k`, counting down, and
    /// `v`, one of [`FEW_VALUES`] values, each batch's views pointing into
    /// one buffer that holds every value once, as a scan reads a column from
    /// its dictionary.
    fn few_value_batches(batches: usize) -> Vec<RecordBatch> {
        let schema = key_value_schema();
        let value = |i: usize| format!("{:0width$}", i % FEW_VALUES, width = FEW_VALUE_BYTES);
        (0..batches)
            .map(|b| {
                let rows = b * BATCH_ROWS..(b + 1) * BATCH_ROWS;
                let mut values = StringViewBuilder::new().with_deduplicate_strings();
                rows.clone().for_each(|i| values.append_value(value(i)));
                RecordBatch::try_new(
                    Arc::clone(&schema),
                    vec![
                        Arc::new(Int64Array::from_iter_values(rows.map(|i| -(i as i64)))),
                        Arc::new(values.finish()),
                    ],
                )
                .expect("batch")
            })
            .collect()
    }

    /// A sort by a text key of few values is charged about what plain
    /// DataFusion charges it: `RightSizeSortInput` leaves the key a view, so
    /// each row costs its 16-byte view and not its whole text. Measured with
    /// the key cast: 538 MiB against 358 MiB.
    ///
    ///   rows    2 Mi, `v` one of 50 100-byte values, ~5 KB of buffer a batch
    ///   budget  4 GiB, far above what either sort needs
    #[test]
    fn a_sort_by_a_text_key_of_few_values_is_charged_like_plain_datafusion() {
        const BATCHES: usize = 256;
        const CONFIGURED: u64 = 4 * 1024 * 1024 * 1024;
        /// Most our sort may be charged over plain DataFusion's.
        const SLACK: f64 = 1.25;
        const SQL: &str = "SELECT k, v FROM t ORDER BY v, k";
        let batches = few_value_batches(BATCHES);
        let distinct = [BATCHES * BATCH_ROWS, FEW_VALUES];
        let runtime = Runtime::new().expect("tokio runtime");
        runtime.block_on(async {
            let (out, _, peak) = sort_on_budget(&batches, &distinct, SQL, CONFIGURED, false)
                .await
                .expect("our sort runs");
            let (plain_out, _, plain_peak) =
                sort_on_budget(&batches, &distinct, SQL, CONFIGURED, true)
                    .await
                    .expect("plain DataFusion's sort runs");
            assert_eq!(
                key_value_rows(&out),
                key_value_rows(&plain_out),
                "the same rows, in the same order"
            );
            assert!(
                peak as f64 <= plain_peak as f64 * SLACK,
                "our sort was charged {peak} B, plain DataFusion's {plain_peak} B"
            );
        });
    }

    /// Sorts by text keys of every shape, across partitions merged in order,
    /// under windows, joins and aggregates, plan through DataFusion's checks
    /// and give the rows, order and output types of plain DataFusion merging
    /// onto one partition. A key is cast only where it is a bare column that
    /// no computed key reads, and a sort with a `LIMIT` is left alone.
    #[test]
    fn sorts_by_text_keys_match_plain_datafusion() {
        const PARTITIONS: usize = 4;
        const ROWS_PER_PARTITION: usize = 3000;
        /// Distinct `v` values, so keys repeat and ties are broken by `k`.
        const DISTINCT: usize = 500;
        /// Distinct `w` values, fewer, so `w` ties more often than `v`; drawn
        /// from the same values, so `v = w` holds on some rows.
        const DISTINCT_W: usize = 113;
        /// Distinct `g` values, an integer that repeats.
        const GROUPS: i64 = 10;
        /// One `v` in this many is null.
        const NULL_EVERY: usize = 97;
        let schema = Arc::new(Schema::new(vec![
            Field::new("k", DataType::Int64, false),
            Field::new("v", DataType::Utf8View, true),
            Field::new("w", DataType::Utf8View, false),
            Field::new("g", DataType::Int64, false),
            Field::new("b", DataType::BinaryView, true),
        ]));
        let partitions: Vec<Vec<RecordBatch>> = (0..PARTITIONS)
            .map(|p| {
                let rows = (p * ROWS_PER_PARTITION)..((p + 1) * ROWS_PER_PARTITION);
                let keys = Int64Array::from_iter_values(rows.clone().map(|i| i as i64));
                // Long enough to sit out of line in the views.
                let values = StringViewArray::from_iter(rows.clone().map(|i| {
                    (i % NULL_EVERY != 0)
                        .then(|| format!("text value number {:05}", (i * 7919) % DISTINCT))
                }));
                let others = StringViewArray::from_iter_values(
                    rows.clone()
                        .map(|i| format!("text value number {:05}", (i * 31) % DISTINCT_W)),
                );
                let groups = Int64Array::from_iter_values(rows.clone().map(|i| i as i64 % GROUPS));
                // `v`'s values as bytes, so a binary key sorts as `v` does.
                let bytes = BinaryViewArray::from_iter(rows.map(|i| {
                    (i % NULL_EVERY != 0).then(|| {
                        format!("text value number {:05}", (i * 7919) % DISTINCT).into_bytes()
                    })
                }));
                vec![
                    RecordBatch::try_new(
                        Arc::clone(&schema),
                        vec![
                            Arc::new(keys),
                            Arc::new(values),
                            Arc::new(others),
                            Arc::new(groups),
                            Arc::new(bytes),
                        ],
                    )
                    .expect("batch"),
                ]
            })
            .collect();
        // Each query and whether our plan casts a key.
        let cases = [
            ("SELECT k, v FROM t ORDER BY v, k", true),
            ("SELECT k, b FROM t ORDER BY b DESC, k", true),
            ("SELECT k, v FROM t ORDER BY v DESC NULLS LAST, k", true),
            ("SELECT k, v FROM t ORDER BY v NULLS FIRST, k DESC", true),
            ("SELECT k, v FROM t ORDER BY v, v DESC, k", true),
            ("SELECT k, v, w FROM t ORDER BY w, v DESC, k", true),
            ("SELECT k, v FROM t ORDER BY k % 7, v, k", true),
            ("SELECT k, v, w FROM t ORDER BY v, upper(w), k", true),
            ("SELECT k, v FROM t ORDER BY upper(v), k", false),
            ("SELECT k, v FROM t ORDER BY upper(v), v, k", false),
            ("SELECT k, v FROM t ORDER BY length(v), v, k", false),
            (
                "SELECT k, v FROM t ORDER BY v = 'text value number 00001', v, k",
                false,
            ),
            ("SELECT k, v FROM t ORDER BY v, k LIMIT 10", false),
            (
                "SELECT k, v, row_number() OVER (PARTITION BY v ORDER BY k) AS n \
                 FROM t ORDER BY v, k",
                true,
            ),
            (
                "SELECT k, v, rank() OVER (ORDER BY w, k) AS n FROM t ORDER BY k",
                true,
            ),
            (
                "SELECT a.k, b.v FROM t a JOIN (SELECT k, v FROM t ORDER BY v, k) b \
                 ON a.k = b.k ORDER BY b.v, a.k",
                true,
            ),
            ("SELECT v, count(*) AS c FROM t GROUP BY v ORDER BY v", true),
            // The window's partition key is constant, so the sort may order
            // by `v` alone: the node over it must keep the constant.
            (
                "SELECT k, v, row_number() OVER (PARTITION BY g ORDER BY v, k) AS n \
                 FROM t WHERE g = 1 ORDER BY v, k",
                true,
            ),
            (
                "SELECT k, v, row_number() OVER (PARTITION BY w ORDER BY v, k) AS n \
                 FROM t WHERE w = 'text value number 00005' ORDER BY v, k",
                true,
            ),
            // `v = w`, so an order on one is an order on the other: the node
            // over the sort must keep the equality.
            (
                "SELECT k, v, w, row_number() OVER (PARTITION BY w ORDER BY v, k) AS n \
                 FROM t WHERE v = w ORDER BY v, k",
                true,
            ),
            (
                "SELECT w, array_agg(k ORDER BY v, k) AS ks FROM t WHERE v = w \
                 GROUP BY w ORDER BY w",
                true,
            ),
        ];
        let runtime = Runtime::new().expect("tokio runtime");
        runtime.block_on(async {
            for (sql, casts) in cases {
                let mut results = Vec::new();
                for plain in [false, true] {
                    let budget = ConnectionMemoryBudget::measured();
                    let ctx = if plain {
                        // Our session hands strings back as `LargeUtf8`.
                        let mut config = SessionConfig::new();
                        config.options_mut().optimizer.expand_views_at_output = true;
                        SessionContext::new_with_config_rt(
                            config,
                            budgeted_runtime(&budget, None).expect("runtime"),
                        )
                    } else {
                        budgeted_session_context(&budget, None).expect("session")
                    };
                    // Plain DataFusion merges onto one partition, the
                    // reference: on more, it can put a round-robin
                    // repartition under the cast to `LargeUtf8` and return
                    // the rows out of order, which `KeepSortedRoot` fixes.
                    let target = if plain { 1 } else { PARTITIONS };
                    ctx.sql(&format!(
                        "SET datafusion.execution.target_partitions = {target}"
                    ))
                    .await
                    .expect("set");
                    let table = MemTable::try_new(Arc::clone(&schema), partitions.clone())
                        .expect("memtable");
                    // Every column estimated as distinct as it has rows, so
                    // each bare key is cast: this test is of the cast's round
                    // trip, which keeps its keys' ties.
                    let rows = PARTITIONS * ROWS_PER_PARTITION;
                    let distinct = [rows; 5];
                    ctx.register_table("t", SketchedTable::new(table, &distinct))
                        .expect("register");
                    let plan = ctx
                        .sql(sql)
                        .await
                        .expect("plan")
                        .create_physical_plan()
                        .await
                        .unwrap_or_else(|e| panic!("{sql}: plans: {e}"));
                    let shape = displayable(plan.as_ref()).indent(true).to_string();
                    assert_eq!(
                        shape.contains("SortKeyCastExec"),
                        casts && !plain,
                        "{sql}:\n{shape}"
                    );
                    // The keys are cast under the copy of the other columns,
                    // so the copy never copies a key the cast copies again.
                    let lines: Vec<&str> = shape.lines().collect();
                    let cast_under_copy = lines.windows(2).any(|pair| {
                        pair[0].contains("RightSizeBuildExec")
                            && pair[1].contains("SortKeyCastExec")
                    });
                    assert_eq!(cast_under_copy, casts && !plain, "{sql}:\n{shape}");
                    let out = collect(plan, ctx.task_ctx())
                        .await
                        .unwrap_or_else(|e| panic!("{sql}: runs: {e}"));
                    let schema = out[0].schema();
                    let text = pretty_format_batches(&out).expect("format").to_string();
                    results.push((schema, text));
                }
                assert_eq!(results[0].0, results[1].0, "{sql}: column types");
                assert_eq!(results[0].1, results[1].1, "{sql}: rows and order");
            }
        });
    }

    /// Runs `sql` over tables `a` (`small`) and `b` (`large`) with its hash
    /// join in `mode`: one partition for `CollectLeft`, or `JOIN_PARTITIONS`
    /// partitions with every build too big to collect for `Partitioned`.
    /// Returns the result, the plan's total `RIGHT_SIZED_BATCHES`, and the
    /// bytes its join builds charged.
    async fn run_join(
        ctx: SessionContext,
        tables: &[(&str, Arc<MemTable>)],
        mode: &str,
        sql: &str,
    ) -> DfResult<(Vec<RecordBatch>, usize, usize)> {
        let partitions = if mode == "Partitioned" {
            JOIN_PARTITIONS
        } else {
            1
        };
        ctx.sql(&format!(
            "SET datafusion.execution.target_partitions = {partitions}"
        ))
        .await?;
        if mode == "Partitioned" {
            for threshold in [
                "hash_join_single_partition_threshold",
                "hash_join_single_partition_threshold_rows",
            ] {
                ctx.sql(&format!("SET datafusion.optimizer.{threshold} = 0"))
                    .await?;
            }
        }
        for (name, table) in tables {
            ctx.register_table(*name, Arc::clone(table) as Arc<dyn TableProvider>)?;
        }
        let plan = ctx.sql(sql).await?.create_physical_plan().await?;
        let shape = displayable(plan.as_ref()).indent(true).to_string();
        assert!(shape.contains(&format!("mode={mode}")), "{shape}");
        let out = collect(Arc::clone(&plan), ctx.task_ctx()).await?;
        let sum = |name: &str| {
            total_metric(plan.as_ref(), &|m| {
                m.sum_by_name(name).map(|v| v.as_usize())
            })
        };
        Ok((out, sum(RIGHT_SIZED_BATCHES), sum(BUILD_MEM_USED)))
    }

    /// An aggregate's result feeding a hash join's build side fits a 64 MiB
    /// budget with `RightSizeJoinBuild`, with the join collecting one build
    /// and with it partitioned. Before DataFusion 55, without the rule every
    /// 8,192-row slice of the aggregate's result was charged for the whole
    /// buffers behind it:
    /// The outer query reads both `g.k` and `g.s`, so the build holds both
    /// columns:
    ///
    ///   aggregate result  300,000 groups, key + sum buffers of ~4 MiB capacity each
    ///   build, charged    37 slices x ~8 MiB ≈ 300 MiB without the rule
    ///   build, real       ~5 MB
    ///   gate              57.6 MiB (90% of 64 MiB configured)
    ///
    /// The second session is plain DataFusion, with none of our rules or
    /// settings, on a budget that only measures. DataFusion 55 and later count
    /// a buffer shared by several build batches once, so its build now fits
    /// the gate too: aggregate slices no longer need the rule's copy (see its
    /// module docs). It measures rather than refuses because a refusal makes
    /// the aggregates give memory back, and then what the build is charged
    /// turns on what else is held at that instant.
    #[test]
    fn an_aggregate_feeding_a_join_build_fits_once_its_slices_are_copied() {
        const GROUPS: usize = 300_000;
        const PROBE_REPEATS: usize = 4;
        const CONFIGURED: u64 = 64 * 1024 * 1024;
        const SQL: &str = "SELECT COUNT(*), SUM(g.s) \
                           FROM (SELECT k, SUM(v) AS s FROM a GROUP BY k) g \
                           JOIN b ON g.k = b.k";

        let schema = Arc::new(Schema::new(vec![
            Field::new("k", DataType::Int64, false),
            Field::new("v", DataType::Int64, false),
        ]));
        // Row `i` has key `i % GROUPS` and value `i`.
        let table_of = |rows: usize| -> Arc<MemTable> {
            let batches = (0..rows)
                .step_by(BATCH_ROWS)
                .map(|start| {
                    let rows = start..(start + BATCH_ROWS).min(rows);
                    let keys =
                        Int64Array::from_iter_values(rows.clone().map(|i| (i % GROUPS) as i64));
                    let vals = Int64Array::from_iter_values(rows.map(|i| i as i64));
                    RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(keys), Arc::new(vals)])
                        .expect("batch")
                })
                .collect();
            Arc::new(MemTable::try_new(Arc::clone(&schema), vec![batches]).expect("memtable"))
        };
        let tables = [
            ("a", table_of(GROUPS)),
            ("b", table_of(GROUPS * PROBE_REPEATS)),
        ];
        // In `a` each key is one row whose value is the key, so each group's
        // sum is its key, and every group meets `PROBE_REPEATS` rows of `b`.
        let expected_count = (GROUPS * PROBE_REPEATS) as i64;
        let expected_sum = (PROBE_REPEATS * GROUPS * (GROUPS - 1) / 2) as i64;

        // One thread, so batches reach the aggregates in the same order on
        // every run. The charge sums each build batch's buffer size, and
        // those sizes change with that order; the partitioned case clears
        // the gate by only about a megabyte.
        let runtime = Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("tokio runtime");
        runtime.block_on(async {
            for mode in ["CollectLeft", "Partitioned"] {
                let budget = ConnectionMemoryBudget::with_limit(CONFIGURED);
                let with_rule = budgeted_session_context(&budget, None).expect("session");
                let (out, right_sized, _) = run_join(with_rule, &tables, mode, SQL)
                    .await
                    .unwrap_or_else(|e| panic!("{mode}: fits with the rule: {e}"));
                let column = |i: usize| out[0].column(i).as_primitive::<Int64Type>().value(0);
                assert_eq!(column(0), expected_count, "{mode}");
                assert_eq!(column(1), expected_sum, "{mode}");
                assert!(right_sized > 0, "{mode}: the build's slices were copied");

                let gate = budget.limit().expect("a bounded budget");
                let without_rule = SessionContext::new_with_config_rt(
                    SessionConfig::new(),
                    budgeted_runtime(&ConnectionMemoryBudget::measured(), None).expect("runtime"),
                );
                let (_, _, charged) = run_join(without_rule, &tables, mode, SQL)
                    .await
                    .unwrap_or_else(|e| panic!("{mode}: a measured budget refuses nothing: {e}"));
                assert!(
                    charged <= gate,
                    "{mode}: without the rule the build was expected to fit the {gate} B gate, but charges {charged} B"
                );
            }
        });
    }
}
