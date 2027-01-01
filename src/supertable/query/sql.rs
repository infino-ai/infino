// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! `SupertableReader::query_sql` — DataFusion SQL over a pinned supertable snapshot.
//!
//! ## Public API
//!
//! ```ignore
//! let reader = supertable.reader().expect("reader");
//! let batches: Vec<RecordBatch> =
//!     reader.query_sql("SELECT category, COUNT(*) FROM supertable GROUP BY category")?;
//! ```
//!
//! Sync return type: callers don't need a tokio runtime.
//! Internally the reader drives the async DataFusion plan through the same
//! sync→async bridge used by BM25 and vector search.
//!
//! ## Strategy
//!
//! At `query_sql` time we:
//!
//!   1. Use the reader's already-pinned `Arc<ManifestSnapshot>`.
//!   2. Register a [`SupertableProvider`] as `supertable` in a
//!      fresh `SessionContext`.
//!   3. `ctx.sql(sql).await.collect().await`.
//!
//! The provider's `scan` does the real work — see
//! [`crate::supertable::query::provider`]. In short, it applies
//! **two tiers of pruning**: infino's [`scalar_skip`] drops
//! definitely-irrelevant *superfiles* from the pushed-down `WHERE`
//! predicates, then DataFusion's `ParquetSource` prunes *row
//! groups / pages* and pushes projection + limit into the Parquet
//! reader over the surviving superfiles. This replaces the v1
//! `MemTable` path, which eagerly decoded every row group of every
//! superfile regardless of the query.
//!
//! [`scalar_skip`]: crate::supertable::query::skip::scalar_skip
//! [`SupertableProvider`]: crate::supertable::query::provider::SupertableProvider
//!
//! ## Schema
//!
//! The supertable's *user-visible* schema (`options.scalar_schema`)
//! contains id + scalar columns + FTS columns; vector columns are
//! stored in the embedded vector blob and never exposed via SQL
//! (callers reach them through `vector_search`). The parquet body
//! of each superfile was written with this same scalar schema, so
//! round-trip shape matches without projection or rewrite.
//!
//! **String result type.** String columns are always returned as
//! `LargeUtf8`, regardless of how they are stored or scanned. The scan may
//! run a non-FTS string column internally as `Utf8View` (a comparison
//! optimization), but that view is coerced back to `LargeUtf8` at the plan
//! output and never reaches a caller — a `SELECT`, `GROUP BY` key, or
//! `MIN`/`MAX` over a string column always comes back `LargeUtf8`.

#[cfg(test)]
use std::cell::Cell;
use std::{
    collections::{HashMap, HashSet},
    future::Future,
    mem, slice,
    sync::{
        Arc, Mutex, OnceLock, PoisonError, Weak,
        atomic::{AtomicU64, Ordering},
    },
    time::Instant,
};

use arrow::{
    compute::{cast, concat_batches},
    record_batch::RecordBatch,
};
use arrow_array::{
    Array, Decimal128Array, Int64Array, builder::LargeStringBuilder, new_empty_array,
};
use arrow_schema::{DataType, Field, Schema, SchemaRef};
use datafusion::{
    catalog::{CatalogProviderList, MemoryCatalogProviderList, TableProvider},
    common::{
        Column, DFSchema, ScalarValue, TableReference,
        float_semantics::has_float_leaf,
        tree_node::{Transformed, TreeNode, TreeNodeRecursion},
    },
    dataframe::DataFrame,
    datasource::{DefaultTableSource, provider_as_source},
    error::DataFusionError,
    execution::{
        SessionStateDefaults, TaskContext,
        context::{SessionContext, SessionState},
        object_store::ObjectStoreUrl,
        runtime_env::RuntimeEnv,
    },
    functions_aggregate::{count::count_all, expr_fn::count},
    logical_expr::{
        Expr, ExprFunctionExt, LogicalPlan, LogicalPlanBuilder, LogicalTableSource, Operator,
        ScalarUDF, TableScan, lit,
        simplify::SimplifyContext,
        utils::{conjunction, split_conjunction},
    },
    optimizer::simplify_expressions::ExprSimplifier,
    physical_expr::intervals::utils::is_datatype_supported,
};
use futures::future::try_join_all;
use parquet::file::metadata::ParquetMetaData;
use tracing::debug;
use uuid::Uuid;

#[cfg(test)]
use crate::supertable::query::provider::walk_probe;
#[cfg(feature = "detailed-tracing")]
use crate::utils::trace::OpOrigin;
use crate::{
    InfinoError,
    memory::{
        ConnectionMemoryBudget, Reclaim, Reservation, SqlSpill, budgeted_session_context,
        past_process_limit, register_kept,
    },
    runtime_metrics::op_stats::{self, OpStatsCollector},
    storage::StorageProvider,
    superfile::SuperfileReader,
    supertable::{
        error::QueryError,
        handle::{Supertable, SupertableReader},
        manifest::{ManifestSnapshot, SuperfileEntry, unkept_sections, warm_section_groups},
        query::{
            SuperfileHit,
            covered_agg::{
                CoveredAggregateRewrite, LiveTermCounts, element_count_files, is_keyword_column,
                lone_not_null_column, non_null_count, prepare_aggregate_inputs, term_count_inputs,
                term_counts_worth_reading, value_counts_from_statistics,
            },
            dispatch::{tag_hits, tombstone_deny_set},
            exec::{
                common::{SCORE_COLUMN, collect_plan_metered, run_within_process_limit},
                fields_exec::register_bm25_fields,
                fts_exec::register_bm25,
                hybrid_exec::register_hybrid_search,
                match_exec::{MatchTopK, register_match},
                vector_exec::register_vector_search,
            },
            json_aggregate_presence::AggregatePathPresence,
            json_functions::register_json_functions,
            levenshtein::Levenshtein,
            provider::{
                IndexedRows, SupertableProvider, TABLE_NAME, prune_leaves_for_filters,
                view_string_schema,
            },
            prune::{PruneLeaf, filter_columns, select_superfiles},
            range_counts::RangeBucket,
            range_top_k::RangeTopK,
            scalar_cache::ByteLru,
            sorted::{MAX_WALKED_ROWS, WINDOW_GROWTH, WINDOW_MARGIN, is_row_condition},
            superfile_reader::{superfile_reader, superfile_reader_in_memory},
            text_match::{BindTextMatch, holds_text_match, register_text_match},
            typed_path_agg::TypedPathStatsAggregate,
            word_distance::WordDistanceRewrite,
        },
        reader_cache::disk::{ForegroundQueryGuard, ReadIntent},
        schema::{FieldId, sql_schema},
        tombstones::SidecarCache,
    },
};

/// Per-table SQL schemas, built once (`build_sql_schemas`) and cached on the
/// handle instead of recomputed per query. Cheap to clone (fields are `Arc`s).
///
/// - `scalar`: id + scalar + FTS columns, no vectors. What the search TVFs bind to.
/// - `scan`: `scalar` with non-FTS strings viewed as `Utf8View`
///   (`view_string_schema`). What the provider plans against.
/// - `scan_columns`: each `scan` column's index by name, so a lookup of the
///   few columns a predicate names does not search a wide schema by name.
#[derive(Clone)]
pub(crate) struct SqlSchemas {
    scalar: SchemaRef,
    scan: SchemaRef,
    scan_columns: Arc<HashMap<String, usize>>,
}

impl SqlSchemas {
    /// Plain scalar schema (id + scalar + FTS, no vectors) the TVFs bind to.
    pub(crate) fn scalar(&self) -> &SchemaRef {
        &self.scalar
    }

    /// String-viewed schema the provider plans against.
    pub(crate) fn scan(&self) -> &SchemaRef {
        &self.scan
    }

    /// The index in [`Self::scan`] of the column `name`, the first of that
    /// name as [`Schema::index_of`] finds it; `None` when it has none.
    pub(crate) fn scan_column(&self, name: &str) -> Option<usize> {
        self.scan_columns.get(name).copied()
    }

    /// The index of the column `name` in a search's output, which is the
    /// stored columns, in the order [`Self::scan`] holds them, and then
    /// `score`.
    pub(crate) fn scored_column(&self, name: &str) -> Option<usize> {
        self.scan_column(name)
            .or_else(|| (name == SCORE_COLUMN).then(|| self.scan.fields().len()))
    }

    /// The indices in [`Self::scan`] of the columns `names` hold, in its
    /// order. A name it lacks is left out.
    pub(crate) fn scan_columns_named<'a>(
        &self,
        names: impl IntoIterator<Item = &'a str>,
    ) -> Vec<usize> {
        let mut found: Vec<usize> = names
            .into_iter()
            .filter_map(|name| self.scan_column(name))
            .collect();
        found.sort_unstable();
        found.dedup();
        found
    }
}

/// Build the [`SqlSchemas`] for `options`. Called once per table; the result is
/// cached on the handle. This is the one place that walks the full column set,
/// so a wide (thousands of columns) table pays it once, not per query.
pub(crate) fn build_sql_schemas(manifest: &ManifestSnapshot) -> SqlSchemas {
    // Stored shape: index-only FTS columns are absent from Parquet, so
    // SQL never sees them — selecting or filtering one fails at plan
    // time like any unknown column. Field ids stay out of what SQL plans
    // against (`sql_schema`).
    let scalar = sql_schema(manifest.stored_schema());
    let fts_configs = manifest.fts_configs();
    let fts: HashSet<&str> = fts_configs.iter().map(|c| c.column.as_str()).collect();
    let scan = view_string_schema(&scalar, &fts);
    let mut scan_columns = HashMap::with_capacity(scan.fields().len());
    for (i, field) in scan.fields().iter().enumerate() {
        scan_columns.entry(field.name().clone()).or_insert(i);
    }
    SqlSchemas {
        scalar,
        scan,
        scan_columns: Arc::new(scan_columns),
    }
}

/// Name of the count column in [`SupertableReader::value_counts`]'s rows:
/// the name a `GROUP BY`'s `COUNT(*)` takes, so the rows read the same as
/// that query's.
pub(crate) const VALUE_COUNT_COLUMN: &str = "count(*)";

/// The schema of the value counts of the column `field` describes: the value,
/// typed and nullable as the table holds the column, then its count as
/// `Int64`, as `COUNT(*)` gives it. A column itself named
/// [`VALUE_COUNT_COLUMN`] is refused: its counts would come back under its
/// own name.
pub(crate) fn value_count_schema(field: &Field) -> Result<SchemaRef, QueryError> {
    let column = field.name();
    if column == VALUE_COUNT_COLUMN {
        return Err(QueryError::InvalidQuery(format!(
            "column `{column}` can't be counted by value: the counts are named `{VALUE_COUNT_COLUMN}`"
        )));
    }
    Ok(Arc::new(Schema::new(vec![
        Field::new(column, field.data_type().clone(), field.is_nullable()),
        Field::new(VALUE_COUNT_COLUMN, DataType::Int64, false),
    ])))
}

/// The grouping and the aggregate of `GROUP BY column, COUNT(*)`. The column
/// is named as given, never parsed as SQL, so a name with capitals, spaces or
/// dots needs no quoting.
pub(crate) fn value_count_exprs(column: &str) -> (Vec<Expr>, Vec<Expr>) {
    (
        vec![Expr::Column(Column::new_unqualified(column))],
        vec![count_all().alias(VALUE_COUNT_COLUMN)],
    )
}

/// Value-count rows of `schema`: each value with its count, then a null-keyed
/// row counting `nulls` when there are any. `None` when a count is past what
/// the count column holds.
fn value_counts_batch(
    schema: &SchemaRef,
    counts: impl IntoIterator<Item = (ScalarValue, u64)>,
    nulls: u64,
) -> Result<Option<RecordBatch>, QueryError> {
    let value_type = schema.field(0).data_type();
    let mut values = Vec::new();
    let mut tallies = Vec::new();
    let null_group = (nulls > 0).then_some((ScalarValue::Null, nulls));
    for (value, count) in counts.into_iter().chain(null_group) {
        let Ok(count) = i64::try_from(count) else {
            return Ok(None);
        };
        let value = match value.is_null() {
            true => ScalarValue::try_from(value_type),
            false => value.cast_to(value_type),
        };
        values.push(value.map_err(QueryError::DataFusion)?);
        tallies.push(count);
    }
    // A table with no rows has neither a value nor a null.
    let values = if values.is_empty() {
        new_empty_array(value_type)
    } else {
        ScalarValue::iter_to_array(values).map_err(QueryError::DataFusion)?
    };
    RecordBatch::try_new(
        Arc::clone(schema),
        vec![values, Arc::new(Int64Array::from(tallies))],
    )
    .map(Some)
    .map_err(QueryError::internal)
}

/// The bytes the columns `named` take once decoded, from the footer: each value
/// at its full length, where a dictionary stores a repeated one once. A null
/// list of a fixed size is one value here, though it decodes to that size.
fn decoded_bytes(footer: &ParquetMetaData, named: &[&str]) -> u64 {
    let leaves = footer.file_metadata().schema_descr().columns().iter();
    leaves
        .enumerate()
        .filter(|(_, leaf)| named.contains(&leaf.path().parts()[0].as_str()))
        .flat_map(|(at, leaf)| {
            let width = i64::from(leaf.type_length()).max(MAX_NUMBER_BYTES);
            footer.row_groups().iter().map(move |group| {
                let chunk = group.column(at);
                let text = chunk
                    .unencoded_byte_array_data_bytes()
                    .unwrap_or_else(|| chunk.uncompressed_size());
                text.max(chunk.num_values().saturating_mul(width))
            })
        })
        .map(|bytes| bytes.max(0) as u64)
        .sum()
}

/// The bytes every value of `data_type` takes once decoded, a null one too.
/// `None` for a type whose values differ in length.
pub(crate) fn fixed_width(data_type: &DataType) -> Option<u64> {
    match data_type {
        DataType::Boolean => Some(1),
        DataType::FixedSizeList(item, len) => {
            fixed_width(item.data_type())?.checked_mul(u64::try_from(*len).ok()?)
        }
        of => of.primitive_width().map(|width| width as u64),
    }
}

/// Whether the footer proves that no list of `column` holds a null element:
/// the elements cannot be null, or every row group counts none at the level a
/// null element is written at, one below a value's.
fn holds_no_null_element(footer: &ParquetMetaData, column: &str) -> bool {
    let schema = footer.file_metadata().schema_descr();
    let mut leaves = schema.columns().iter().enumerate();
    let Some((leaf, stored)) = leaves.find(|(_, leaf)| leaf.path().parts()[0] == column) else {
        return false;
    };
    if !stored.self_type().is_optional() {
        return true;
    }
    let Some(null_element) = usize::try_from(stored.max_def_level() - 1).ok() else {
        return false;
    };
    footer.row_groups().iter().all(|group| {
        let levels = group.column(leaf).definition_level_histogram();
        levels.is_some_and(|levels| levels.values().get(null_element) == Some(&0))
    })
}

/// [`value_counts_batch`] for values held as UTF-8 bytes, as terms are:
/// each value of `counts` above zero, then a null-keyed row counting `nulls`
/// when there are any. Each column is built in one pass, not one scalar per
/// value, which is slow with many distinct values.
/// `None` when a value is not UTF-8 or a count is past what the count column
/// holds.
pub(crate) fn term_counts_batch(
    schema: &SchemaRef,
    counts: &HashMap<Vec<u8>, u64>,
    nulls: u64,
) -> Result<Option<RecordBatch>, QueryError> {
    let held = || counts.iter().filter(|(_, count)| **count > 0);
    let (terms, bytes) = held().fold((0, 0), |(terms, bytes), (term, _)| {
        (terms + 1, bytes + term.len())
    });
    let rows = terms + usize::from(nulls > 0);
    let mut values = LargeStringBuilder::with_capacity(rows, bytes);
    let mut tallies = Vec::with_capacity(rows);
    for (term, &count) in held() {
        let (Ok(text), Ok(count)) = (str::from_utf8(term), i64::try_from(count)) else {
            return Ok(None);
        };
        values.append_value(text);
        tallies.push(count);
    }
    if nulls > 0 {
        let Ok(count) = i64::try_from(nulls) else {
            return Ok(None);
        };
        values.append_null();
        tallies.push(count);
    }
    let value_type = schema.field(0).data_type();
    // A table with no rows has neither a value nor a null.
    let values = if rows == 0 {
        new_empty_array(value_type)
    } else {
        cast(&values.finish(), value_type).map_err(QueryError::internal)?
    };
    RecordBatch::try_new(
        Arc::clone(schema),
        vec![values, Arc::new(Int64Array::from(tallies))],
    )
    .map(Some)
    .map_err(QueryError::internal)
}

/// The rows of a `GROUP BY column, COUNT(*)` as one batch of `schema`
/// ([`value_count_schema`]): each column found by its name, since a hosted
/// table answers the count first, and cast to its type there, so a string
/// the scan read as a view comes back as the table holds it.
pub(crate) fn conform_value_counts(
    batches: &[RecordBatch],
    schema: &SchemaRef,
) -> Result<RecordBatch, QueryError> {
    let conformed = batches
        .iter()
        .map(|batch| {
            let columns = schema
                .fields()
                .iter()
                .map(|field| {
                    let column = batch.column(batch.schema_ref().index_of(field.name())?);
                    cast(column, field.data_type())
                })
                .collect::<Result<Vec<_>, _>>()?;
            RecordBatch::try_new(Arc::clone(schema), columns)
        })
        .collect::<Result<Vec<_>, _>>()
        .map_err(QueryError::internal)?;
    concat_batches(schema, &conformed).map_err(QueryError::internal)
}

/// Maximum distinct scalar SQL statements cached per manifest snapshot.
const SQL_LOGICAL_PLAN_CACHE_ENTRIES: usize = 64;

/// Bytes of the widest number a column stores, for the ones a dictionary packs smaller.
const MAX_NUMBER_BYTES: i64 = 8;

/// Most decoded bytes of the columns a walk checks its rows on and sorts a page by, whether an index
/// finds the rows or the table is small. It leaves out the page's own columns. Each
/// caller holds its own, where a statement streams them, so this and one group
/// of [`RowGroups`] bound what one of many callers adds.
const MAX_HELD_BYTES: u64 = 4 * 1024 * 1024;

/// Rows of unknown length read first, to learn their length: the footers tell only that of all of a
/// file's rows, and the rows read may be its longest.
const FIRST_ROWS_OF_UNKNOWN_LENGTH: usize = 16;

/// How many times the rows read so far the next group of them may hold. Each group costs a read of
/// its own, so few are better, but a larger one may meet longer rows than those seen.
const ROW_GROUP_GROWTH: u64 = 4;

/// Most decoded bytes of a condition's columns that a count walks. Decoding more
/// takes about as long as planning its statement, which may answer from an index instead.
const MAX_COUNT_WALK_BYTES: u64 = 256 * 1024;

/// Most rows an ordered page sorts of those an index finds, on one thread, where a statement reads
/// and sorts on several. For found rows that lie together, in tables of 1M and 2M, 24,000 took a page
/// 1.0 to 1.7 ms and a statement 1.3 to 1.9 ms, 32,000 took 1.2 to 2.2 ms and 1.4 to 2.0 ms, and
/// 48,000 took 1.5 to 3.0 ms and 1.4 to 2.7 ms.
pub(crate) const MAX_SORTED_ROWS: u64 = 32 * 1024;

/// Most superfiles pruned for a count, or for an ordered page of a table of many rows, that reads no
/// index, and most a count walks. Its statement prunes them again when such a read then declines.
/// Any number is pruned twice for a page with no order, and for a read whose filters name an index
/// but find too many rows by it. Each costs a few statistics lookups and no read.
const MAX_FILES_PRUNED_TWICE: usize = 64;

/// Cache only plans that scan at least one table and whose table scans,
/// subqueries' included, all use [`SupertableProvider`].
///
/// Search TVF providers hold a live reader in their logical plan. Caching
/// those plans on `SupertableInner` would create a reference cycle; scalar
/// providers own only the pinned manifest and storage/cache handles.
fn cacheable_scalar_plan(plan: &LogicalPlan) -> bool {
    let mut catalog_tables_only = true;
    let mut found_scan = false;
    let walked = plan.apply_with_subqueries(|node| {
        if let LogicalPlan::TableScan(scan) = node {
            found_scan = true;
            let catalog_table = scan
                .source
                .downcast_ref::<DefaultTableSource>()
                .is_some_and(|s| {
                    s.table_provider
                        .downcast_ref::<SupertableProvider>()
                        .is_some()
                });
            if !catalog_table {
                catalog_tables_only = false;
                return Ok(TreeNodeRecursion::Stop);
            }
        }
        Ok(TreeNodeRecursion::Continue)
    });
    walked.is_ok() && catalog_tables_only && found_scan
}

/// Most bytes a connection's kept statements hold together, when its memory
/// budget has room for them; past it the least recently run go first.
const STATEMENT_PLANS_BYTES: usize = 16 * 1024 * 1024;

/// Most bytes one kept statement may hold: a statement past it, a long `IN`
/// list say, is parsed again each time it runs rather than kept.
pub(crate) const STATEMENT_PLAN_MAX_BYTES: usize = 1024 * 1024;

/// The share of the connection's memory budget, in percent, past which no
/// statement is kept: a kept plan only saves parsing, so it never takes the
/// room a query needs.
const STATEMENT_PLANS_BUDGET_SHARE_PERCENT: usize = 10;

/// A hash set fills at most this many of each [`HASH_SET_LOAD_SLOTS`] slots
/// it holds: its capacity is that share of its slots.
const HASH_SET_LOAD_VALUES: usize = 7;

/// See [`HASH_SET_LOAD_VALUES`].
const HASH_SET_LOAD_SLOTS: usize = 8;

/// Bytes a hash set keeps per slot beside the slot's value: its control
/// byte.
const HASH_SLOT_CONTROL_BYTES: usize = 1;

/// Control bytes a hash set keeps past its last slot: one group, the slots
/// it reads at once.
const HASH_SET_TRAILING_CONTROL_BYTES: usize = 16;

/// What a kept statement's parse found about its tables, for a later run to
/// register them as the parse would have: the catalog tables it names,
/// whether running it reads their data, whether it can use their column
/// statistics, whether it shows their columns' declared types, whether it
/// describes the whole catalog, and the columns it may name.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct KeptTables {
    pub(crate) names: Vec<String>,
    pub(crate) reads_data: bool,
    pub(crate) statistics: bool,
    pub(crate) declared_types: bool,
    /// Whether the statement reads `information_schema`, directly or through
    /// a `SHOW` statement the planner rewrites into it. Never true in a kept
    /// entry: such a statement is planned afresh each time.
    pub(crate) describes_catalog: bool,
    /// The columns the statement may name, when it can only read those
    /// (see [`NamedColumns`]); `None` when it may read every column.
    pub(crate) columns: Option<Arc<NamedColumns>>,
    /// Whether the statement is a page, or a count, that a walk may answer
    /// without its plan.
    pub(crate) page: bool,
}

/// The names a statement may give its tables' columns, as the catalog's
/// parse of it collects them (`named_columns`), normalized as the planner
/// normalizes them. The planner resolves a column only by one of these names, so
/// they are a superset of the columns the statement reads. A table is
/// registered for the statement with only the columns they name (see
/// [`SupertableProvider::narrowed`]).
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct NamedColumns(HashSet<String>);

impl NamedColumns {
    /// The names `names` holds, already normalized.
    pub(crate) fn new(names: HashSet<String>) -> Self {
        Self(names)
    }

    /// The columns `exprs` name; `None` when one holds a subquery, which may
    /// name columns not seen here.
    fn of_exprs<'a>(exprs: impl IntoIterator<Item = &'a Expr>) -> Option<Self> {
        let mut names = HashSet::new();
        for expr in exprs {
            if holds_subquery(expr) {
                return None;
            }
            names.extend(expr.column_refs().into_iter().map(|c| c.name.clone()));
        }
        Some(Self(names))
    }

    /// The names, in no order. The planner matches a normalized name to a
    /// column's exactly.
    pub(crate) fn iter(&self) -> impl Iterator<Item = &str> {
        self.0.iter().map(String::as_str)
    }

    /// Whether every name is a column of `schema`.
    fn all_in(&self, schema: &Schema) -> bool {
        self.0.iter().all(|name| schema.index_of(name).is_ok())
    }

    /// About the heap the names hold, erring high: each slot the set
    /// holds, its control bytes, and each name's text.
    fn heap_bytes(&self) -> usize {
        let capacity = self.0.capacity();
        if capacity == 0 {
            return 0;
        }
        let slots = capacity.div_ceil(HASH_SET_LOAD_VALUES) * HASH_SET_LOAD_SLOTS;
        slots * (size_of::<String>() + HASH_SLOT_CONTROL_BYTES)
            + HASH_SET_TRAILING_CONTROL_BYTES
            + self.0.iter().map(String::len).sum::<usize>()
    }
}

/// A kept statement: what its parse found about its tables, its parsed
/// plan, and the bytes it holds against the connection's budget, given back
/// when it is dropped.
struct KeptStatement {
    tables: KeptTables,
    plan: LogicalPlan,
    /// Of a page: how many times it was asked for since its plan was first kept.
    asked: AtomicU64,
    _reservation: Reservation,
}

/// A connection's parsed statements, by their text: the logical plan a
/// statement parses to, before any optimization, and the catalog tables it
/// names. Parsing and building that plan is a fifth of a small statement's
/// planning; the optimizer and the physical planner still run for every
/// statement, on its own snapshot of each table.
///
/// A plan is kept only when every table it scans, its subqueries' included,
/// is a catalog table ([`cacheable_scalar_plan`]'s rule): a search function's
/// relation holds a live reader. A kept plan scans a placeholder carrying
/// only the table's schema, so it pins no snapshot; [`Self::bind`] puts the
/// statement's own tables back.
///
/// A page a walk declined, over files not open yet say, may be one it answers
/// later. So a kept page is held back, for the walk to try it first, on the 1st,
/// 2nd, 4th, 8th... time it is asked for: one no walk answers costs little
/// however often it runs. The plan of one a walk answers is let go.
///
/// Bounded by bytes ([`statement_bytes`]): at most
/// [`STATEMENT_PLANS_BYTES`] together, the least recently run statement
/// dropped first to make room, and no statement past
/// [`STATEMENT_PLAN_MAX_BYTES`]. Each kept statement's bytes are reserved
/// against the connection's memory budget, within
/// [`STATEMENT_PLANS_BUDGET_SHARE_PERCENT`] of it, and every kept statement
/// is given back when the budget needs room for something else.
pub(crate) struct StatementPlans {
    budget: Arc<ConnectionMemoryBudget>,
    plans: ByteLru<String, Arc<KeptStatement>>,
}

impl StatementPlans {
    /// An empty cache charging `budget`, registered to give its plans back
    /// when the budget needs the room.
    pub(crate) fn new(budget: &Arc<ConnectionMemoryBudget>) -> Arc<Self> {
        Self::with_max_bytes(budget, STATEMENT_PLANS_BYTES)
    }

    /// [`Self::new`], holding at most `max_bytes` of statements together.
    pub(crate) fn with_max_bytes(
        budget: &Arc<ConnectionMemoryBudget>,
        max_bytes: usize,
    ) -> Arc<Self> {
        let plans = Arc::new(Self {
            budget: Arc::clone(budget),
            plans: ByteLru::new(max_bytes),
        });
        let holder: Weak<Self> = Arc::downgrade(&plans);
        budget.register_reclaim(holder);
        plans
    }

    /// What `sql`'s parse found about its tables, and its parsed plan, when
    /// kept and not a page to walk this time.
    pub(crate) fn get(&self, sql: &str) -> Option<(KeptTables, LogicalPlan)> {
        let kept = self.plans.get(&sql.to_owned())?;
        if kept.tables.page {
            let asked = kept.asked.fetch_add(1, Ordering::Relaxed) + 1;
            if asked.is_power_of_two() {
                return None;
            }
        }
        Some((kept.tables.clone(), kept.plan.clone()))
    }

    /// Let go of the plan of `sql`, a page a walk answered, so that it is walked
    /// the next time too.
    pub(crate) fn walked(&self, sql: &str) {
        self.plans.remove(&sql.to_owned());
    }

    /// Keep `plan`, what `sql` parses to, with what the parse found about
    /// its `tables`, when every table it scans is a catalog table, it holds
    /// no more than [`STATEMENT_PLAN_MAX_BYTES`], and the connection's budget
    /// has room.
    pub(crate) fn keep(&self, sql: &str, tables: KeptTables, plan: &LogicalPlan) {
        if !cacheable_scalar_plan(plan) {
            return;
        }
        let bytes = statement_bytes(sql, &tables, plan);
        if bytes > STATEMENT_PLAN_MAX_BYTES {
            return;
        }
        let Ok(stripped) = plan
            .clone()
            .transform_up_with_subqueries(|node| match node {
                LogicalPlan::TableScan(scan) => {
                    let source = Arc::new(LogicalTableSource::new(scan.source.schema()));
                    Ok(Transformed::yes(LogicalPlan::TableScan(TableScan {
                        source,
                        ..scan
                    })))
                }
                other => Ok(Transformed::no(other)),
            })
        else {
            return;
        };
        let Some(reservation) = self
            .budget
            .try_reserve_within_share(bytes, STATEMENT_PLANS_BUDGET_SHARE_PERCENT)
        else {
            return;
        };
        let sql = sql.to_owned();
        let asked = self.plans.get(&sql);
        let asked = asked.map_or(0, |kept| kept.asked.load(Ordering::Relaxed));
        let kept = KeptStatement {
            tables,
            plan: stripped.data,
            asked: AtomicU64::new(asked),
            _reservation: reservation,
        };
        self.plans.insert(sql, Arc::new(kept), bytes);
    }

    /// How many statements are kept.
    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.plans.len()
    }

    /// The bytes the kept statements hold against the budget.
    #[cfg(test)]
    pub(crate) fn bytes(&self) -> usize {
        self.plans.bytes()
    }

    /// `plan`, a kept one, scanning the tables registered in `ctx` in place of
    /// its placeholders, or `None` when a table is missing from `ctx` or its
    /// schema is no longer the one the plan was parsed against: the
    /// statement is then parsed again.
    pub(crate) async fn bind(
        plan: LogicalPlan,
        ctx: &SessionContext,
    ) -> Result<Option<LogicalPlan>, DataFusionError> {
        let mut names = Vec::new();
        plan.apply_with_subqueries(|node| {
            if let LogicalPlan::TableScan(scan) = node {
                names.push(scan.table_name.clone());
            }
            Ok(TreeNodeRecursion::Continue)
        })?;
        let mut tables = HashMap::new();
        for name in names {
            if tables.contains_key(&name) {
                continue;
            }
            let Ok(provider) = ctx.table_provider(name.clone()).await else {
                return Ok(None);
            };
            tables.insert(name, provider);
        }
        let mut stale = false;
        let bound = plan.transform_up_with_subqueries(|node| match node {
            LogicalPlan::TableScan(scan) => {
                let provider = &tables[&scan.table_name];
                if provider.schema() != scan.source.schema() {
                    stale = true;
                    return Ok(Transformed::no(LogicalPlan::TableScan(scan)));
                }
                let source = provider_as_source(Arc::clone(provider));
                Ok(Transformed::yes(LogicalPlan::TableScan(TableScan {
                    source,
                    ..scan
                })))
            }
            other => Ok(Transformed::no(other)),
        })?;
        Ok((!stale).then_some(bound.data))
    }
}

impl Reclaim for StatementPlans {
    /// Drop every kept statement: each is parsed again the next time it runs.
    fn reclaim(&self) {
        self.plans.clear();
    }
}

/// About the heap a kept statement holds: its text, its table names and the
/// columns it names, and for each node of its plan, subqueries' included,
/// the node, its output schema's fields and its expressions, a literal with
/// its own heap (a long string, a list), a column or alias with its name and a
/// cast with its type. A schema a node shares with its
/// input is counted again, so this errs high.
pub(crate) fn statement_bytes(sql: &str, tables: &KeptTables, plan: &LogicalPlan) -> usize {
    let mut bytes = sql.len()
        + tables
            .names
            .iter()
            .map(|t| size_of::<String>() + t.len())
            .sum::<usize>()
        + tables
            .columns
            .as_deref()
            .map_or(0, NamedColumns::heap_bytes);
    let _ = plan.apply_with_subqueries(|node| {
        bytes += size_of::<LogicalPlan>();
        bytes += node
            .schema()
            .fields()
            .iter()
            .map(|f| size_of::<Field>() + f.name().len())
            .sum::<usize>();
        node.apply_expressions(|expr| {
            expr.apply(|e| {
                bytes += expr_bytes(e).0;
                Ok(TreeNodeRecursion::Continue)
            })
        })
    });
    bytes
}

/// The SQL context every entry point plans in: DataFusion's memory gated on `budget`, plus the
/// covered-aggregate rewrite, which answers covered aggregates from manifest statistics and scans
/// only the boundary segments. One constructor, so a query plans the same way whichever API
/// (`Connection::query_sql` or a reader's) it arrives through. Its operators spill through
/// `spill` when the connection has a disk cache folder.
pub(crate) fn sql_session_context(
    budget: &Arc<ConnectionMemoryBudget>,
    spill: Option<&SqlSpill>,
) -> Result<SessionContext, DataFusionError> {
    let ctx = budgeted_session_context(budget, spill)?;
    // Appended after the built-in rules, so they see pushed-down, normalized
    // plans: a `LIMIT` already folded into its sort as the fetch.
    // A distinct over the words of a text near a target, read as a filter on its rows, ahead
    // of the rules below and of the next pass's filter pushdown.
    ctx.add_optimizer_rule(Arc::new(WordDistanceRewrite));
    ctx.add_optimizer_rule(Arc::new(CoveredAggregateRewrite::default()));
    // The same for a JSON value on a typed path, from the typed footers'
    // statistics, ahead of the presence filter below.
    ctx.add_optimizer_rule(Arc::new(TypedPathStatsAggregate));
    // An aggregate of a JSON value that skips its nulls reads only the rows
    // holding the value's path, filtered ahead of the next pass's pushdown.
    ctx.add_optimizer_rule(Arc::new(AggregatePathPresence));
    ctx.add_optimizer_rule(Arc::new(RangeTopK));
    ctx.add_optimizer_rule(Arc::new(MatchTopK));
    // Each `text_match` call split by the analyzer of the column it reads,
    // before the optimizer pushes it into a scan.
    ctx.add_analyzer_rule(Arc::new(BindTextMatch));
    // JSON accessors for text columns that hold a JSON document. Scalar
    // functions belong to the session, not to a table, so every copy of a
    // template carries them.
    register_json_functions(&ctx);
    // DataFusion's `levenshtein` with its arguments of one string type, so a
    // literal beside a `LargeUtf8` column reads it.
    ctx.register_udf(ScalarUDF::from(Levenshtein::new()));
    Ok(ctx)
}

/// [`sql_session_context`] built once and handed out as a copy per
/// context: its configuration, its optimizer rules and DataFusion's
/// function library are the same for every statement on a connection, so
/// copying them skips rebuilding that setup for each statement. Each copy
/// gets a catalog list of its own, so the tables and table functions one
/// context registers are never seen by another.
///
/// The one way a SQL session is set up: a connection keeps one for its
/// statements, and a table handle one for its readers' contexts (see
/// [`SupertableReader::sql_session_context`]).
#[derive(Default)]
pub(crate) struct SessionTemplate(OnceLock<SessionState>);

impl SessionTemplate {
    /// The session every statement's context is copied from, for what reads
    /// a statement and registers nothing. `budget` and `spill` are the same
    /// on every call to one template (its connection's, or its table's), so
    /// the first call's build serves them all.
    pub(crate) fn state(
        &self,
        budget: &Arc<ConnectionMemoryBudget>,
        spill: Option<&SqlSpill>,
    ) -> Result<&SessionState, DataFusionError> {
        Ok(match self.0.get() {
            Some(template) => template,
            None => {
                let built = sql_session_context(budget, spill)?.state();
                self.0.get_or_init(|| built)
            }
        })
    }

    /// A context for one statement, as [`sql_session_context`] builds it,
    /// with an empty catalog of its own. `budget` and `spill` are those of
    /// [`Self::state`].
    pub(crate) fn context(
        &self,
        budget: &Arc<ConnectionMemoryBudget>,
        spill: Option<&SqlSpill>,
    ) -> Result<SessionContext, DataFusionError> {
        // A copy of the template shares its catalog list: a fresh list, with
        // the default catalog and schema the template was built with.
        let mut state = self.state(budget, spill)?.clone();
        let catalogs = MemoryCatalogProviderList::new();
        let default_catalog = SessionStateDefaults::default_catalog(
            state.config(),
            state.table_factories(),
            state.runtime_env(),
        );
        catalogs.register_catalog(
            state.config().options().catalog.default_catalog.clone(),
            Arc::new(default_catalog),
        );
        state.register_catalog_list(Arc::new(catalogs));
        // It shares the template's runtime too, whose object-store registry
        // keeps what a scan registers until it is removed.
        let stores = StatementStores {
            runtime: Arc::clone(state.runtime_env()),
            urls: Mutex::default(),
        };
        state.config_mut().set_extension(Arc::new(stores));
        Ok(SessionContext::new_with_state(state))
    }

    /// The session this template has built, if a context has been asked of it.
    #[cfg(test)]
    pub(crate) fn built(&self) -> Option<&SessionState> {
        self.0.get()
    }
}

/// The object stores one context's scans registered in the runtime it shares
/// with every other copy of its [`SessionTemplate`], removed from it when the
/// context's last session handle is dropped. A connection's statement drops
/// its context when it returns, fails or is cancelled, and after a planning
/// task it abandoned has stopped; a reader's cached context is dropped once
/// a newer snapshot replaces it and the statements using it are done. Scans
/// register under URLs unique to their provider, so removing them touches no
/// other context's.
pub(crate) struct StatementStores {
    runtime: Arc<RuntimeEnv>,
    urls: Mutex<HashSet<ObjectStoreUrl>>,
}

impl StatementStores {
    /// Note that a scan of this statement registered `url`.
    pub(crate) fn record(&self, url: &ObjectStoreUrl) {
        self.urls
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .insert(url.clone());
    }
}

impl Drop for StatementStores {
    fn drop(&mut self) {
        let urls = self.urls.get_mut().unwrap_or_else(PoisonError::into_inner);
        for url in urls.drain() {
            // Every recorded URL was registered and only this removes it, so
            // the store is always there to remove; the store is what drops.
            drop(self.runtime.deregister_object_store(url.as_ref()));
        }
    }
}

impl SupertableReader {
    fn cached_sql_logical_plan(&self, sql: &str) -> Option<LogicalPlan> {
        let guard = self
            .sql_logical_plan_cache()
            .lock()
            .expect("sql logical-plan cache mutex poisoned");
        let (manifest, plans) = guard.as_ref()?;
        Arc::ptr_eq(manifest, self.manifest())
            .then(|| plans.get(sql).cloned())
            .flatten()
    }

    fn cache_sql_logical_plan(&self, sql: String, plan: LogicalPlan) {
        let mut guard = self
            .sql_logical_plan_cache()
            .lock()
            .expect("sql logical-plan cache mutex poisoned");
        // Plans hold their table's provider, so replaced ones are dropped after the lock, as in
        // `sql_session_context`.
        let mut replaced = None;
        if guard
            .as_ref()
            .is_none_or(|(manifest, _)| !Arc::ptr_eq(manifest, self.manifest()))
        {
            replaced = guard.replace((Arc::clone(self.manifest()), Default::default()));
        }
        let (_, plans) = guard.as_mut().expect("cache initialized above");
        let mut cleared = None;
        if plans.len() >= SQL_LOGICAL_PLAN_CACHE_ENTRIES && !plans.contains_key(&sql) {
            cleared = Some(mem::take(plans));
        }
        let same_text = plans.insert(sql, plan);
        drop(guard);
        drop((replaced, cleared, same_text));
    }

    /// Run a SQL query against this reader's pinned snapshot.
    ///
    /// The snapshot is captured at `query_sql` entry — concurrent
    /// commits don't affect the in-flight query. Returns the
    /// concatenated `Vec<RecordBatch>` from
    /// `DataFrame::collect`.
    ///
    /// The SQL must reference the table as `supertable`. The
    /// available columns are id + scalar + FTS columns; vector
    /// columns are not exposed (use `vector_search` instead).
    ///
    /// Sync API. The first call allocates a tokio Runtime
    /// (single worker thread) cached on the `SupertableInner`;
    /// subsequent calls reuse it.
    ///
    /// Not metered: this entry runs on the cached, collector-detached
    /// [`SessionContext`] (see [`Self::sql_session_context`]), so a
    /// surrounding `with_op_stats` scope reports zero SQL work for it.
    /// The metered SQL surfaces are the catalog `Connection::query_sql`,
    /// which builds a fresh per-query provider carrying the scope's
    /// collector, and mutation predicate resolves, which go through
    /// [`Self::metered_session_context`] for the same reason.
    // Single-table SQL — off the public surface; catalog-level SQL is the
    // public entry point. Reachable from tests/benches via `test-helpers`.
    #[cfg(any(test, feature = "test-helpers"))]
    pub fn query_sql(&self, sql: &str) -> Result<Vec<RecordBatch>, QueryError> {
        self.run_sql(sql)
    }

    /// [`Self::query_sql`] for the engine's own statements, in every build:
    /// what a search method runs where its index cannot answer.
    #[cfg_attr(
        feature = "detailed-tracing",
        tracing::instrument(skip_all, fields(sql = sql, role = self.role().as_str(), origin = OpOrigin::Query.as_str()))
    )]
    pub(crate) fn run_sql(&self, sql: &str) -> Result<Vec<RecordBatch>, QueryError> {
        let _foreground = ForegroundQueryGuard::enter();
        // Read-consistency was applied when `Supertable::reader()` created
        // this pinned reader. SQL therefore observes the same snapshot as
        // `bm25_search` and `vector_search` on this handle.

        // Build (or reuse the cached) SessionContext for the pinned
        // snapshot — the pushdown-aware SupertableProvider plus the
        // search TVFs. See [`SupertableReader::sql_session_context`].
        let ctx = self.sql_session_context()?;
        let cached_plan = self.cached_sql_logical_plan(sql);
        let cache_reader = self.clone();
        // Picked up on the caller's thread, like reader mint: the drive
        // future polls on runtime threads where the scope's slot is
        // invisible. This is what lets the cached, collector-detached
        // context still report the plan's CPU — the meter rides the
        // wrapper below, not the context.
        let op_stats = op_stats::current();
        let collector = op_stats.clone();

        let sql = sql.to_owned();
        let drive = async move {
            // The scan runs strings as `Utf8View`; `expand_views_at_output`
            // (set in `budgeted_session_context`) coerces them back to
            // `LargeUtf8` at the plan output, so the result carries no view.
            let df = match cached_plan {
                Some(plan) => ctx
                    .execute_logical_plan(plan)
                    .await
                    .map_err(QueryError::DataFusion)?,
                None => {
                    let df = ctx.sql(&sql).await.map_err(QueryError::DataFusion)?;
                    let plan = df.logical_plan().clone();
                    if cacheable_scalar_plan(&plan) {
                        cache_reader.cache_sql_logical_plan(sql.clone(), plan);
                    }
                    df
                }
            };
            // The plan is optimized when it is made physical, below: an
            // aggregate's inputs (parts, deleted rows) are read first, so the
            // rewrite can answer it from manifest statistics.
            prepare_aggregate_inputs(df.logical_plan(), &ctx.state()).await?;
            // Meter the executed plan on the thread-CPU clock, the same
            // way the catalog path does. The context is cached and
            // deliberately carries no collector, so without this the
            // reader-level SQL surface reports nothing at all.
            Self::collect_metered_df(df, ctx.task_ctx(), &op_stats).await
        };

        self.block_on_statement(collector, drive)
    }

    /// The tombstone cache and every superfile of a fully loaded snapshot,
    /// for a prefetch of their delete views before planning: manifest
    /// statistics answer only for files whose delete view is known clean.
    fn tombstone_prefetch(&self) -> Option<(Arc<SidecarCache>, Vec<Uuid>)> {
        let cache = self.tombstone_cache.as_ref()?;
        let entries = self.manifest().complete_flat_superfiles()?;
        let ids = entries.iter().map(|entry| entry.superfile_id).collect();
        Some((Arc::clone(cache), ids))
    }

    /// `column`'s live rows grouped by value: one row per distinct value and
    /// its count, plus a null-keyed row counting the rows that hold no value,
    /// as `SELECT column, COUNT(*) ... GROUP BY column` gives them (see
    /// [`value_count_schema`]). Rows come in no particular order.
    ///
    /// Read from the manifest's per-file value counts with no statement
    /// planned when those describe every live row
    /// ([`Self::value_counts_from_stats`]), else, on a `keyword` column with
    /// enough rows per value for its term counts to cost less than a scan
    /// ([`term_counts_worth_reading`]), from the term index
    /// ([`Self::value_counts_from_terms`]); otherwise the grouped count runs,
    /// built as a plan.
    pub(crate) fn value_counts(&self, column: &str) -> Result<RecordBatch, QueryError> {
        let _foreground = ForegroundQueryGuard::enter();
        let schemas = self.sql_schemas();
        let field = schemas
            .scalar()
            .field_with_name(column)
            .map_err(|_| QueryError::InvalidQuery(format!("no column `{column}` to count")))?;
        let schema = value_count_schema(field)?;
        if let Some(batch) = self.value_counts_from_stats(column, &schema)? {
            return Ok(batch);
        }
        if term_counts_worth_reading(self.manifest(), column)
            && let Some(batch) = self.value_counts_from_terms(column, &schema)?
        {
            return Ok(batch);
        }
        let ctx = self.sql_session_context()?;
        let op_stats = op_stats::current();
        let collector = op_stats.clone();
        let (group, aggregate) = value_count_exprs(column);
        let names = NamedColumns::of_exprs(&group);
        let schemas = self.sql_schemas();
        let drive = async move {
            let df = Self::narrowed_table(&ctx, names, &schemas)
                .await
                .and_then(|table| table.aggregate(group, aggregate))
                .map_err(QueryError::DataFusion)?;
            prepare_aggregate_inputs(df.logical_plan(), &ctx.state()).await?;
            Self::collect_metered_df(df, ctx.task_ctx(), &op_stats).await
        };
        conform_value_counts(&self.block_on_statement(collector, drive)?, &schema)
    }

    /// [`Self::value_counts`] from the manifest's statistics alone, as rows
    /// of `schema`. `None` when they don't describe every live row: a file
    /// with deletes, a column whose values were not counted in some file (more
    /// than the per-file cap of distinct values, or none recorded), more
    /// distinct values across the table than the cap, a column mid-retype, a
    /// file that doesn't record its nulls, or a manifest not fully loaded. A
    /// file whose column holds only nulls counts as its nulls.
    pub(crate) fn value_counts_from_stats(
        &self,
        column: &str,
        schema: &SchemaRef,
    ) -> Result<Option<RecordBatch>, QueryError> {
        // The statistics answer only for files whose delete view is known
        // clean. Only fetching the views waits on the runtime; the checks
        // below read what it cached.
        if let Some((cache, ids)) = self.tombstone_prefetch() {
            self.block_on(cache.prefetch(&ids, Instant::now()));
        }
        let provider = op_stats::suppressed(|| self.sql_provider());
        let Some((counts, nulls)) = value_counts_from_statistics(&provider, column) else {
            return Ok(None);
        };
        value_counts_batch(schema, counts, nulls)
    }

    /// [`Self::value_counts`] for a `keyword` column, from the term index:
    /// there each term is one whole value, so a term's document count in a
    /// superfile is the rows holding that value. The deleted rows' values
    /// are taken off and the nulls added, both from the statistics. `None`
    /// on another analyzer, when those statistics are not exact (see
    /// [`term_count_inputs`]), or when the terms do not fit the connection
    /// memory budget (see [`Self::term_doc_counts`]).
    pub(crate) fn value_counts_from_terms(
        &self,
        column: &str,
        schema: &SchemaRef,
    ) -> Result<Option<RecordBatch>, QueryError> {
        if !is_keyword_column(self.manifest(), column) {
            return Ok(None);
        }
        let provider = op_stats::suppressed(|| self.sql_provider());
        let state = self.sql_session_context()?.state();
        let Some(live) = self.block_on(self.live_term_counts(&provider, &state, column))? else {
            return Ok(None);
        };
        // The counts stay charged to the budget until the rows are built.
        term_counts_batch(schema, live.counts.counts(), live.nulls)
    }

    /// A `keyword` column's live rows by value, from the term index, read
    /// through `provider`: each term's document count, less what the deleted
    /// rows held, and the live nulls from the statistics. What
    /// [`Self::value_counts_from_terms`] and the covered-aggregate rewrite
    /// answer from (see [`prepare_aggregate_inputs`]). `None` on another
    /// analyzer, when the statistics are not exact (see
    /// [`term_count_inputs`]), or when the terms do not fit the connection
    /// memory budget (see [`Self::term_doc_counts`]).
    pub(crate) async fn live_term_counts(
        &self,
        provider: &SupertableProvider,
        state: &SessionState,
        column: &str,
    ) -> Result<Option<LiveTermCounts>, QueryError> {
        if !is_keyword_column(self.manifest(), column) {
            return Ok(None);
        }
        let Some(inputs) = term_count_inputs(provider, state, column).await else {
            return Ok(None);
        };
        let Some(mut counts) = self.term_doc_counts(column, inputs.files).await? else {
            return Ok(None);
        };
        for (value, deleted) in inputs.deleted {
            let held = value.try_as_str().flatten();
            let Some(count) = held.and_then(|text| counts.get_mut(text.as_bytes())) else {
                return Ok(None);
            };
            let Some(live) = count.checked_sub(deleted) else {
                return Ok(None);
            };
            *count = live;
        }
        Ok(Some(LiveTermCounts {
            counts,
            nulls: inputs.nulls,
            deleted_rows: inputs.deleted_rows,
        }))
    }

    async fn open_file(&self, entry: &SuperfileEntry) -> Result<Arc<SuperfileReader>, QueryError> {
        let options = &self.manifest().options;
        superfile_reader(
            &options.store,
            options.disk_cache.as_ref(),
            options.storage.as_ref(),
            &entry.uri,
            &entry.storage_path(),
            entry.subsection_offsets.as_ref(),
            self.open_intent(),
        )
        .await
        .map_err(QueryError::store)
    }

    /// How many rows hold each element of `column`, a `keyword` list, from the
    /// term index. A null element is no term, so each superfile's footer must
    /// show it holds none: `None` when one does not, when the terms may not
    /// describe the rows (see [`element_count_files`]), or when they do not fit
    /// the connection memory budget.
    pub(crate) async fn element_counts(
        &self,
        provider: &SupertableProvider,
        column: &str,
    ) -> Result<Option<LiveTermCounts>, QueryError> {
        let Some(files) = element_count_files(provider, column) else {
            return Ok(None);
        };
        let in_flight = self.options().superfiles_in_flight.max(1);
        // Each file is let go once its footer is read, and the first group
        // with a null element ends the pass.
        for group in files.chunks(in_flight) {
            let checks = group.iter().map(|(entry, name)| async move {
                let file = self.open_file(entry).await?;
                Ok::<_, QueryError>(holds_no_null_element(&file.parquet_metadata(), name))
            });
            if !try_join_all(checks).await?.into_iter().all(|none| none) {
                return Ok(None);
            }
        }
        let deleted_rows = files.iter().map(|(entry, _)| (entry.superfile_id, 0));
        let deleted_rows = deleted_rows.collect();
        let files = files.into_iter().map(|(entry, _)| entry).collect();
        let counts = self.term_doc_counts(column, files).await?;
        Ok(counts.map(|counts| LiveTermCounts {
            counts,
            nulls: 0,
            deleted_rows,
        }))
    }

    /// The live rows each of `predicates` holds, in order, exactly as
    /// `SELECT COUNT(*) FILTER (WHERE p) ...` counts them.
    ///
    /// Counted with no statement planned when every predicate, simplified, is
    /// `column IS NOT NULL` alone, which the manifest's null counts answer
    /// for every superfile, or one interval on one range-indexed column
    /// (perhaps beside `IS NOT NULL` on it), or the literal `true` (every
    /// live row), and every superfile it keeps carries that column's range
    /// index ([`Self::count_where_from_index`]), or when a lone predicate is
    /// answered by the postings or keeps few enough rows to walk
    /// ([`Self::rows_counted`]). Otherwise the
    /// counts run as one aggregate, built as a plan; a predicate holding a
    /// subquery, which a FILTER clause cannot, is counted under its own WHERE.
    pub(crate) fn count_where(&self, predicates: &[Expr]) -> Result<Vec<u64>, QueryError> {
        let _foreground = ForegroundQueryGuard::enter();
        if predicates.is_empty() {
            return Ok(Vec::new());
        }
        if predicates.iter().all(is_true)
            && let Some(superfiles) = self.superfiles_with_none_deleted()
        {
            // Each count takes in every superfile, as its pruning would.
            if let Some(stats) = op_stats::current() {
                let considered = (superfiles.len() * predicates.len()) as u64;
                stats.add_superfiles_considered(considered);
                stats.add_presence_pruning_survived(considered);
            }
            let rows = superfiles.iter().map(|entry| entry.n_docs).sum();
            return Ok(vec![rows; predicates.len()]);
        }
        let (schema, simplifier) = self.scan_simplifier(predicates)?;
        // A predicate already one interval on a range-indexed column counts
        // as it is: simplifying it, a pass of the optimizer's rules each,
        // would cost a histogram of thousands of buckets more than counting.
        let provider = op_stats::suppressed(|| self.sql_provider());
        let predicates = predicates
            .iter()
            .map(|predicate| match provider.counted_range(predicate) {
                Some(_) => Ok(predicate.clone()),
                None => simplifier.simplify(predicate.clone()),
            })
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| QueryError::InvalidQuery(format!("count_where: {e}")))?;
        if let Some(counts) = self.count_where_from_index(&provider, &predicates)? {
            return Ok(counts);
        }
        // A predicate the table's statistics rule out on every superfile, as
        // its scan would before reading a file ([`Self::may_match`]), holds
        // no live row: it counts 0 with no statement planned. One condition
        // counted over many tables holds no row of most of them.
        let kept: Vec<Option<Vec<Arc<SuperfileEntry>>>> = predicates
            .iter()
            .map(|predicate| self.statistics_kept(&provider, &schema, &simplifier, predicate))
            .collect::<Result<_, _>>()?;
        let ruled_out: Vec<bool> = kept
            .iter()
            .map(|files| files.as_ref().is_some_and(Vec::is_empty))
            .collect();
        if ruled_out.iter().all(|&out| out) {
            return Ok(vec![0; predicates.len()]);
        }
        if let ([predicate], [Some(files)]) = (predicates.as_slice(), kept.as_slice())
            // A statement refuses any other condition, whatever rows are left.
            && is_row_condition(predicate, &schema)
            && let Some(count) = self.count_unplanned(predicate, files)
        {
            return Ok(vec![count]);
        }
        // A FILTER clause cannot hold a subquery: a predicate that reads
        // another relation is counted under its own WHERE. So is one with a
        // `text_match`, which the scan answers from the postings under a
        // WHERE but a FILTER clause would evaluate on every row, and a lone
        // predicate, which a WHERE counts the same and lets the scan narrow.
        if predicates.len() == 1
            || predicates.iter().any(|p| {
                holds_subquery(p) || crate::supertable::query::text_match::holds_text_match(p)
            })
        {
            return predicates
                .into_iter()
                .zip(ruled_out)
                .map(|(predicate, ruled_out)| {
                    if ruled_out {
                        return Ok(0);
                    }
                    let counted = count_where_exprs([lit(true)]).map_err(QueryError::DataFusion)?;
                    let batches = self.count_where_aggregate(Some(predicate), counted)?;
                    Ok(count_where_row(&batches, 1)?[0])
                })
                .collect();
        }
        let n = predicates.len();
        let aggregates = count_where_exprs(predicates).map_err(QueryError::DataFusion)?;
        count_where_row(&self.count_where_aggregate(None, aggregates)?, n)
    }

    /// [`Self::count_where`] of one predicate with no statement planned
    /// ([`Self::rows_counted`]), over `files`, which its prune kept. `None` when
    /// that declines or fails, or would wait for the process's memory, and the
    /// statement counts instead.
    fn count_unplanned(&self, predicate: &Expr, files: &[Arc<SuperfileEntry>]) -> Option<u64> {
        // The statement waits for room, so a count past the limit would wait twice.
        if past_process_limit() {
            return None;
        }
        let (reader, predicate, files) = (self.clone(), predicate.clone(), files.to_vec());
        let count = async move { reader.rows_counted(&predicate, None, Some(files)).await };
        match self.block_on_statement(op_stats::current(), count) {
            Ok(count) => count.map(RowCount::rows),
            Err(error) => {
                debug!(%error, "a count without a statement failed; its statement counts");
                None
            }
        }
    }

    /// The live rows `predicate` keeps, counted with no statement planned: from
    /// the manifest or the postings, which read no column, else by the walk
    /// that reads a page ([`Self::rows_where_hits`]).
    ///
    /// Under `most`, any count that reaches it answers, so the files past the
    /// first that do are not read. `kept` is what a prune by `predicate` that
    /// the caller ran, and counted, left.
    ///
    /// `None` when the manifest is not in memory, or the process has no room to
    /// keep the statistics of the columns named, or every row is counted and some may be
    /// deleted. Also when the postings do not answer the
    /// whole predicate and the superfiles it keeps are many or not all at hand,
    /// hold much to decode, or the walk cannot answer.
    pub(crate) async fn rows_counted(
        &self,
        predicate: &Expr,
        most: Option<u64>,
        kept: Option<Vec<Arc<SuperfileEntry>>>,
    ) -> Result<Option<RowCount>, QueryError> {
        let _foreground = ForegroundQueryGuard::enter();
        let Some(predicate) = self.walkable_predicate(predicate)? else {
            return Ok(None);
        };
        if most == Some(0) || keeps_no_row(&predicate) {
            return Ok(Some(RowCount::Indexed(0)));
        }
        if is_true(&predicate) {
            let rows = |files: &[Arc<SuperfileEntry>]| files.iter().map(|entry| entry.n_docs).sum();
            let files = self.superfiles_with_none_deleted();
            return Ok(files.map(rows).map(RowCount::Indexed));
        }
        let filters: Vec<Expr> = split_conjunction(&predicate).into_iter().cloned().collect();
        let Some(listed) = self.manifest().complete_flat_superfiles() else {
            return Ok(None);
        };
        let provider = self.sql_provider();
        if listed.len() > MAX_FILES_PRUNED_TWICE {
            // A statement that counts such a table prunes it again.
            if !provider.reads_postings(&filters) {
                return Ok(None);
            }
        }
        // Counted aside until this answers: a statement that counts instead
        // counts its own pruning.
        let pruned = Arc::new(OpStatsCollector::default());
        let files = match kept {
            Some(files) => files,
            None => {
                let leaves = self.prune_leaves_of(&filters)?;
                if !self.keeps_statistics(listed, &leaves).await {
                    return Ok(None);
                }
                let select = select_superfiles(self.manifest(), &leaves);
                op_stats::attached_to_future(Some(Arc::clone(&pruned)), select).await?
            }
        };
        let mut counted = match files.is_empty() {
            true => Some(0),
            false => provider
                .count_from_postings(&filters, &files, most)
                .await
                .map_err(QueryError::DataFusion)?,
        };
        if counted.is_none()
            && self.superfiles_with_none_deleted().is_none()
            && let Some((column, values)) = provider
                .keyword_values(&filters)
                .map_err(QueryError::DataFusion)?
        {
            let state = self.sql_session_context()?.state();
            counted = provider
                .count_less_deleted(column, values, &files, most, &state)
                .await
                .map_err(QueryError::DataFusion)?;
        }
        if counted.is_some() {
            self.count_pruning(&pruned);
            return Ok(counted.map(RowCount::Indexed));
        }
        let rows: u64 = files.iter().map(|entry| entry.n_docs).sum();
        // More rows than a walk reads are walked only where an index finds them.
        let walks = match rows <= MAX_WALKED_ROWS as u64 {
            true => self.open_and_small(&files, &predicate) == Some(true),
            false => provider.reads_postings(&filters),
        };
        if !walks || files.len() > MAX_FILES_PRUNED_TWICE {
            return Ok(None);
        }
        let most = most.map_or(usize::MAX, |most| {
            usize::try_from(most).unwrap_or(usize::MAX)
        });
        let hits = self.hits_in(files, &predicate, &filters, most, &[]).await?;
        if hits.is_some() {
            self.count_pruning(&pruned);
        }
        Ok(hits.map(|(hits, _)| RowCount::Walked(hits.len() as u64)))
    }

    /// Load the statistics that pruning `listed` by `leaves` tests, and say
    /// whether the process keeps them all. Where it does not, pruning reads
    /// them once for itself and once more for a statement that prunes after it.
    async fn keeps_statistics(&self, listed: &[Arc<SuperfileEntry>], leaves: &[PruneLeaf]) -> bool {
        let columns = filter_columns(self.manifest(), leaves);
        warm_section_groups(listed, &columns).await;
        unkept_sections(listed, &columns).is_empty()
    }

    /// Add the pruning `pruned` holds to this reader's counters.
    pub(crate) fn count_pruning(&self, pruned: &OpStatsCollector) {
        if let Some(stats) = &self.op_stats {
            let pruned = pruned.snapshot();
            stats.add_superfiles_considered(pruned.superfiles_considered);
            stats.add_presence_pruning_survived(pruned.presence_pruning_survived);
        }
    }

    /// Whether the columns `predicate` names decode to few bytes in `files`.
    /// `None` unless every file is at hand ([`Self::at_hand`]): for another, the
    /// statement may count from statistics or an index and fetch less than a
    /// walk.
    fn open_and_small(&self, files: &[Arc<SuperfileEntry>], predicate: &Expr) -> Option<bool> {
        let columns = predicate.column_refs();
        let columns: Vec<&str> = columns.iter().map(|column| column.name()).collect();
        self.decodes_within(files, &columns, MAX_COUNT_WALK_BYTES)
    }

    /// Whether `columns` decode to at most `most_bytes` in `files`, by their
    /// footers; `None` unless every file read to tell is at hand
    /// ([`Self::at_hand`]).
    fn decodes_within(
        &self,
        files: &[Arc<SuperfileEntry>],
        columns: &[&str],
        most_bytes: u64,
    ) -> Option<bool> {
        let ids: Vec<(&str, FieldId)> = columns
            .iter()
            .filter_map(|&column| Some((column, self.manifest().field_id(column)?)))
            .collect();
        let mut bytes = 0u64;
        for entry in files {
            let file = self.at_hand(entry)?;
            // A file keeps the names it was written with, so a column is found by
            // id, or by name in a file from before columns had ids.
            let stored = entry.physical_schema.as_ref()?;
            let named: Vec<&str> = ids
                .iter()
                .filter_map(|&(name, id)| {
                    let unnumbered = || stored.column_by_name(name).filter(|c| c.id.is_none());
                    stored.column_by_id(id).or_else(unnumbered)
                })
                .map(|column| column.name.as_str())
                .collect();
            bytes = bytes.saturating_add(decoded_bytes(&file.parquet_metadata(), &named));
            if bytes > most_bytes {
                return Some(false);
            }
        }
        Some(true)
    }

    /// The groups to read `most` rows of `files` in, of the columns `left` checks
    /// on them and of `also_read`, to stay within [`MAX_HELD_BYTES`]. `None` when
    /// rows of average length pass it. Only columns of no fixed width are looked
    /// up in the footers.
    pub(crate) fn row_groups(
        &self,
        most: u64,
        files: &[Arc<SuperfileEntry>],
        left: &[Expr],
        also_read: &[&str],
    ) -> Option<RowGroups> {
        let rows: u64 = files.iter().map(|entry| entry.n_docs).sum();
        let most = most.min(rows).max(1);
        let checked: Vec<_> = left.iter().flat_map(Expr::column_refs).collect();
        let columns: HashSet<&str> = checked
            .iter()
            .map(|column| column.name())
            .chain(also_read.iter().copied())
            .collect();
        let schemas = self.sql_schemas();
        let (mut row_bytes, mut of_any_width) = (0u64, Vec::new());
        for name in columns {
            let column = schemas.scan_column(name);
            match column.and_then(|at| fixed_width(schemas.scan().field(at).data_type())) {
                Some(width) => row_bytes = row_bytes.saturating_add(width),
                None => of_any_width.push(name),
            }
        }
        // What is left of the limit for one row, over every row the footers count.
        let left_bytes = (MAX_HELD_BYTES / most).checked_sub(row_bytes)?;
        let within = |bytes| self.decodes_within(files, &of_any_width, bytes);
        if of_any_width.is_empty() || within(left_bytes.saturating_mul(most))? {
            return Some(RowGroups::WHOLE);
        }
        within(left_bytes.saturating_mul(rows))?.then_some(RowGroups::GROWING)
    }

    /// Whether some live row may hold `predicate`: `false` when the table's
    /// statistics prove that no row does, with no statement planned.
    ///
    /// `predicate` is coerced to the scan's column types and simplified, as
    /// a statement's `WHERE` is, and its conjuncts then select the
    /// superfiles a scan under that `WHERE` would read, by the same prune
    /// ([`SupertableProvider::select_survivors`]). When none survives, the
    /// scan reads no superfile and no row holds the predicate. A conjunct
    /// the statistics cannot test keeps every superfile, so `true` says only
    /// that they rule no row out: deleted rows, and values inside a
    /// superfile's range that it does not hold, still count as possible.
    pub(crate) fn may_match(&self, predicate: &Expr) -> Result<bool, QueryError> {
        let _foreground = ForegroundQueryGuard::enter();
        let (schema, simplifier) = self.scan_simplifier(std::slice::from_ref(predicate))?;
        let predicate = simplifier
            .coerce(predicate.clone(), &schema)
            .and_then(|coerced| simplifier.simplify(coerced))
            .map_err(|e| QueryError::InvalidQuery(format!("may_match: {e}")))?;
        let provider = op_stats::suppressed(|| self.sql_provider());
        let kept = self.statistics_keep(&provider, schema.inner(), &predicate)?;
        Ok(!kept.is_empty())
    }

    /// The superfiles that survive the prune of `predicate`, coerced and
    /// simplified. `schema` has at least the columns it names.
    fn statistics_keep(
        &self,
        provider: &SupertableProvider,
        schema: &SchemaRef,
        predicate: &Expr,
    ) -> Result<Vec<Arc<SuperfileEntry>>, QueryError> {
        let filters: Vec<Expr> = split_conjunction(predicate).into_iter().cloned().collect();
        self.block_on(provider.survivors_over(schema, &filters))
            .map_err(QueryError::DataFusion)
    }

    /// `predicate` coerced to the scan's types and simplified, as a
    /// statement reads it, for a walk that checks it outside one. `None`
    /// when it holds a subquery or a `text_match`, which only a statement
    /// runs, or does not coerce.
    pub(crate) fn walkable_predicate(&self, predicate: &Expr) -> Result<Option<Expr>, QueryError> {
        if holds_subquery(predicate) || holds_text_match(predicate) {
            return Ok(None);
        }
        let (schema, simplifier) = self.scan_simplifier(slice::from_ref(predicate))?;
        Ok(simplifier
            .coerce(predicate.clone(), &schema)
            .and_then(|coerced| simplifier.simplify(coerced))
            .ok())
    }

    /// `exprs`, values of one row or aggregates of them, coerced to the scan's
    /// types and simplified as a statement reads them, with the schema of the
    /// columns they read. `None` when one holds a subquery or a `text_match`, or
    /// does not coerce.
    pub(crate) fn planned_over_scan(
        &self,
        exprs: Vec<Expr>,
    ) -> Result<Option<(Arc<DFSchema>, Vec<Expr>)>, QueryError> {
        if exprs
            .iter()
            .any(|e| holds_subquery(e) || holds_text_match(e))
        {
            return Ok(None);
        }
        let (schema, simplifier) = self.scan_simplifier(&exprs)?;
        let planned = exprs
            .into_iter()
            .map(|expr| simplifier.simplify(simplifier.coerce(expr, &schema)?))
            .collect::<Result<_, _>>();
        Ok(planned.ok().map(|planned| (schema, planned)))
    }

    /// What pruning by `filters` tests, lowered over the columns they name
    /// alone, so a wide table costs what a narrow one does.
    fn prune_leaves_of(&self, filters: &[Expr]) -> Result<Vec<PruneLeaf>, QueryError> {
        let schemas = self.sql_schemas();
        let named: Vec<_> = filters.iter().flat_map(Expr::column_refs).collect();
        let columns = schemas.scan_columns_named(named.iter().map(|column| column.name.as_str()));
        let schema = schemas.scan().project(&columns);
        let schema = Arc::new(schema.map_err(QueryError::internal)?);
        Ok(prune_leaves_for_filters(self.manifest(), &schema, filters))
    }

    /// The first `k` live rows `predicate` keeps, as `SELECT … WHERE
    /// predicate LIMIT k` reads them with no `ORDER BY`: the files its scan
    /// keeps, in the order the scan lists them, each in row order (the order
    /// `ScanOrderUnderLimit` holds such a scan to). No
    /// statement is planned: the superfiles are pruned as
    /// [`Self::may_match`] prunes them, and `predicate` is checked on the
    /// columns it names of their live rows alone.
    ///
    /// Kept files holding more than [`MAX_WALKED_ROWS`] rows together are
    /// walked over the rows the term index finds in them, when it counts few
    /// ([`SupertableProvider::keyword_rows`]), every file is at hand
    /// ([`Self::at_hand`]) and the columns to check on them stay within
    /// [`MAX_HELD_BYTES`] ([`Self::row_groups`]).
    ///
    /// `None`, and the statement reads the page, when the walk cannot
    /// answer: a predicate holding a subquery or a `text_match`, one that
    /// does not coerce to the scan's types or cannot run outside a
    /// statement, more rows than that under a filter (declined before any row
    /// is read), checked columns that pass the byte limit once read, or, with
    /// no filter, more rows before the page is full.
    pub(crate) async fn rows_where_hits(
        &self,
        predicate: &Expr,
        k: usize,
    ) -> Result<Option<WalkedHits>, QueryError> {
        self.walked_hits(predicate, k, AlsoRead::Nothing).await
    }

    /// [`Self::rows_where_hits`] for a caller that then reads `also_read` of
    /// every row kept: with any, declined before a row is read unless every file
    /// is at hand ([`Self::at_hand`]) and, to sort by them, the statement sorts by
    /// the same columns ([`Self::sorts_as_stated`]). They count to what is held at
    /// once. Declined too before pruning for a table of many files and rows whose
    /// filters read no index ([`MAX_FILES_PRUNED_TWICE`]), and for more found rows
    /// than `k` or [`MAX_SORTED_ROWS`].
    pub(crate) async fn walked_hits(
        &self,
        predicate: &Expr,
        k: usize,
        also_read: AlsoRead<'_>,
    ) -> Result<Option<WalkedHits>, QueryError> {
        let _foreground = ForegroundQueryGuard::enter();
        let Some(predicate) = self.walkable_predicate(predicate)? else {
            return Ok(None);
        };
        if k == 0 || keeps_no_row(&predicate) {
            return Ok(Some(WalkedHits::default()));
        }
        let also_read = match also_read {
            AlsoRead::Nothing => &[],
            AlsoRead::ToSort(sort) if !self.sorts_as_stated(&predicate, sort) => return Ok(None),
            AlsoRead::ToSort(columns) | AlsoRead::ToGroup(columns) => columns,
        };
        let filters: Vec<Expr> = split_conjunction(&predicate).into_iter().cloned().collect();
        let files = self.manifest().complete_flat_superfiles();
        // A statement over a table of many files prunes them again, unless
        // its rows are few enough to walk whatever pruning keeps.
        let is_pruned_again = |files: &[Arc<SuperfileEntry>]| {
            let rows: u64 = files.iter().map(|entry| entry.n_docs).sum();
            files.len() > MAX_FILES_PRUNED_TWICE && rows > MAX_WALKED_ROWS as u64
        };
        if !also_read.is_empty()
            && files.is_some_and(is_pruned_again)
            && !self.sql_provider().reads_postings(&filters)
        {
            return Ok(None);
        }
        let leaves = self.prune_leaves_of(&filters)?;
        if !also_read.is_empty() {
            match files {
                Some(files) if self.keeps_statistics(files, &leaves).await => {}
                _ => return Ok(None),
            }
        }
        #[cfg(test)]
        walk_probe::page_pruned(&self.manifest().superfiles);
        // Counted aside until the page is read: a statement that reads the
        // page instead counts its own pruning.
        let pruned = Arc::new(OpStatsCollector::default());
        let survivors = op_stats::attached_to_future(
            Some(Arc::clone(&pruned)),
            select_superfiles(self.manifest(), &leaves),
        )
        .await?;
        let hits = self
            .hits_in(survivors, &predicate, &filters, k, also_read)
            .await?;
        Ok(hits.map(|(hits, groups)| WalkedHits {
            hits,
            groups,
            pruned,
        }))
    }

    /// Whether a statement that keeps rows by `predicate`, coerced and
    /// simplified, sorts them by each of the columns `sort`, as a direct sort
    /// does. A plan drops a column its condition leaves one value, and works
    /// that out through casts and arithmetic, where rounding makes different
    /// values equal. A plain comparison leaves equal values alone, but for the
    /// two float zeros (`hold_both_zeros`).
    fn sorts_as_stated(&self, predicate: &Expr, sort: &[&str]) -> bool {
        let schemas = self.sql_schemas();
        sort.iter().all(|name| {
            let Some(at) = schemas.scan_column(name) else {
                return false;
            };
            match schemas.scan().field(at).data_type() {
                of if is_datatype_supported(of) => compares_plainly(predicate, name, of),
                of if has_float_leaf(of) && !of.is_floating() => !names(predicate, name),
                // A plan's interval analysis does not read these types.
                _ => true,
            }
        })
    }

    /// [`Self::walked_hits`] over `survivors`, the files a prune by `filters`,
    /// the conjuncts of the walkable `predicate`, kept, with the groups to read
    /// `also_read` of them in.
    async fn hits_in(
        &self,
        survivors: Vec<Arc<SuperfileEntry>>,
        predicate: &Expr,
        filters: &[Expr],
        k: usize,
        also_read: &[&str],
    ) -> Result<Option<(Vec<SuperfileHit>, RowGroups)>, QueryError> {
        let every_row = is_true(predicate);
        // The leading files whose rows fit the walk; a page those leave
        // short is the statement's.
        let mut walked = 0usize;
        let mut units = Vec::with_capacity(survivors.len());
        for entry in &survivors {
            walked = walked.saturating_add(usize::try_from(entry.n_docs).unwrap_or(usize::MAX));
            if walked > MAX_WALKED_ROWS {
                break;
            }
            units.push(Arc::clone(entry));
        }
        let every_file = units.len() == survivors.len();
        if every_row && !every_file && k > MAX_WALKED_ROWS {
            return Ok(None);
        }
        // A filter can leave the leading files' page short, and the
        // statement then reads it after the walk has read the filter's
        // columns for nothing. Only a page the walk is sure to answer is
        // walked: every kept file within the walk, or no filter, whose
        // page the live rows alone fill.
        let at_hand = || survivors.iter().all(|entry| self.at_hand(entry).is_some());
        let mut indexed = None;
        let mut groups = RowGroups::WHOLE;
        if !every_file && !every_row {
            let provider = self.sql_provider();
            let rows = provider
                .keyword_rows(filters, &survivors, |most, left| {
                    let too_many = !also_read.is_empty() && most > MAX_SORTED_ROWS.min(k as u64);
                    if too_many || !at_hand() {
                        return false;
                    }
                    let fitting = self.row_groups(most, &survivors, left, also_read);
                    groups = fitting.unwrap_or(RowGroups::WHOLE);
                    fitting.is_some()
                })
                .await
                .map_err(QueryError::DataFusion)?;
            let Some(rows) = rows else {
                return Ok(None);
            };
            indexed = Some((provider, rows));
            units = survivors;
        } else if !(every_row && also_read.is_empty()) {
            // Files not at hand are read whole and with no limit on their bytes, as
            // each group would ask storage again. A page not sorted may be full
            // before it passes the limit.
            groups = match self.row_groups(u64::MAX, &survivors, filters, also_read) {
                Some(fitting) if at_hand() => fitting,
                _ if !also_read.is_empty() => return Ok(None),
                _ if at_hand() => RowGroups::GROWING,
                _ => RowGroups::WHOLE,
            };
        }
        let every_file = every_file || indexed.is_some();
        // What is left to check on the rows read.
        let check = match &indexed {
            Some((_, rows)) => conjunction(rows.left.clone()),
            None => (!every_row).then(|| predicate.clone()),
        };
        // Read in waves, so a page the leading files fill reads no others.
        let mut page: Vec<SuperfileHit> = Vec::new();
        let mut wave = leading_files(&units, (k as f64 * WINDOW_MARGIN) as u64);
        let mut checked = groups;
        while !units.is_empty() && page.len() < k {
            let rest = units.split_off(wave.min(units.len()));
            let read = mem::replace(&mut units, rest);
            wave = read.len().saturating_mul(WINDOW_GROWTH);
            let hits = match &indexed {
                Some((provider, rows)) => indexed_hits(provider, rows, &read).await?,
                None => self.live_rows(&read).await?,
            };
            let Some(check) = check.as_ref().filter(|_| !hits.is_empty()) else {
                page.extend(hits);
                continue;
            };
            #[cfg(test)]
            walk_probe::window_read(&self.manifest().superfiles, hits.len());
            let mut unread = hits.as_slice();
            while !unread.is_empty() && page.len() < k {
                let hits = checked.next_of(&mut unread);
                let Some((kept, bytes)) = self.kept_by(hits, check).await? else {
                    return Ok(None);
                };
                page.extend(
                    hits.iter()
                        .zip(kept)
                        .filter_map(|(hit, kept)| kept.then_some(*hit)),
                );
                if checked.passes_limit(hits.len(), bytes) && page.len() < k {
                    return Ok(None);
                }
            }
        }
        if page.len() < k && !every_file {
            return Ok(None);
        }
        page.truncate(k);
        Ok(Some((page, groups)))
    }

    /// `entry`'s reader, when this process has it open, whole in memory or on
    /// local disk: a read of a few of its rows then waits on no object store.
    pub(crate) fn at_hand(&self, entry: &SuperfileEntry) -> Option<Arc<SuperfileReader>> {
        let options = &self.manifest().options;
        let (file, _) = superfile_reader_in_memory(
            &options.store,
            options.disk_cache.as_ref(),
            options.storage.as_ref(),
            &entry.uri,
            &entry.storage_path(),
            ReadIntent::Stream,
        )?;
        let on_disk = |storage: &Arc<dyn StorageProvider>| {
            storage.local_path(&entry.storage_path()).is_some()
        };
        (file.can_take_by_local_doc_ids() || options.storage.as_ref().is_some_and(on_disk))
            .then_some(file)
    }

    /// Every live row of `files`, in their order, each file's in row order.
    /// Reads their deleted rows, and opens none of them.
    async fn live_rows(
        &self,
        files: &[Arc<SuperfileEntry>],
    ) -> Result<Vec<SuperfileHit>, QueryError> {
        let now = Instant::now();
        if let Some(cache) = &self.tombstone_cache {
            let ids: Vec<Uuid> = files.iter().map(|entry| entry.superfile_id).collect();
            cache.prefetch(&ids, now).await;
        }
        let mut live = Vec::new();
        for entry in files {
            let deleted = match &self.tombstone_cache {
                Some(cache) => tombstone_deny_set(cache, entry.superfile_id, now)?,
                None => None,
            };
            let rows = u32::try_from(entry.n_docs).map_err(QueryError::internal)?;
            let kept = (0..rows)
                .filter(|row| {
                    deleted
                        .as_ref()
                        .is_none_or(|deleted| !deleted.contains(*row))
                })
                .map(|row| (row, 0.0))
                .collect();
            live.extend(tag_hits(entry, kept));
        }
        Ok(live)
    }

    /// The superfiles the table's statistics keep for `predicate`: none when
    /// no live row holds it, as [`Self::may_match`] answers `false`. `None`
    /// for a predicate that reads another relation or the token index, or
    /// does not coerce to the scan's types: its statement counts it, and
    /// reports what it cannot plan.
    fn statistics_kept(
        &self,
        provider: &SupertableProvider,
        schema: &DFSchema,
        simplifier: &ExprSimplifier,
        predicate: &Expr,
    ) -> Result<Option<Vec<Arc<SuperfileEntry>>>, QueryError> {
        if holds_subquery(predicate) || holds_text_match(predicate) {
            return Ok(None);
        }
        let Ok(predicate) = simplifier
            .coerce(predicate.clone(), schema)
            .and_then(|coerced| simplifier.simplify(coerced))
        else {
            return Ok(None);
        };
        self.statistics_keep(provider, schema.inner(), &predicate)
            .map(Some)
    }

    /// The scan's schema over the columns `predicates` read, and a
    /// simplifier over it: what [`Self::count_where`] and
    /// [`Self::may_match`] simplify a predicate against, as a statement's
    /// `WHERE` is. Only the columns a predicate names decide its types and
    /// nullability, and a schema of every column, built for each call, cost
    /// a wide table more than the count.
    fn scan_simplifier(
        &self,
        predicates: &[Expr],
    ) -> Result<(Arc<DFSchema>, ExprSimplifier), QueryError> {
        let schemas = self.sql_schemas();
        let scan = Arc::clone(schemas.scan());
        let columns = predicates.iter().flat_map(Expr::column_refs);
        let read = schemas.scan_columns_named(columns.map(|column| column.name.as_str()));
        let schema = Arc::new(
            DFSchema::try_from(
                scan.project(&read)
                    .map_err(|e| QueryError::DataFusion(e.into()))?,
            )
            .map_err(QueryError::DataFusion)?,
        );
        let simplifier = ExprSimplifier::new(
            SimplifyContext::builder()
                .with_schema(Arc::clone(&schema))
                .build(),
        );
        Ok((schema, simplifier))
    }

    /// The table of `ctx`, planned over only the columns `names` holds: every
    /// optimizer pass rebuilds the plan's schemas, and over every column of a
    /// wide table that costs more than a small statement's read.
    ///
    /// Planned over every column when `names` is `None` or holds a column the
    /// table lacks, so the error lists the table's own.
    async fn narrowed_table(
        ctx: &SessionContext,
        names: Option<NamedColumns>,
        schemas: &SqlSchemas,
    ) -> Result<DataFrame, DataFusionError> {
        let table = ctx.table_provider(TABLE_NAME).await?;
        let (Some(names), Some(provider)) = (names, table.downcast_ref::<SupertableProvider>())
        else {
            return ctx.table(TABLE_NAME).await;
        };
        let narrowed = provider.narrowed_copy(&names, schemas);
        let schema = narrowed.schema();
        if !names.all_in(&schema) {
            return ctx.table(TABLE_NAME).await;
        }
        let scan =
            LogicalPlanBuilder::scan(TABLE_NAME, provider_as_source(Arc::new(narrowed)), None)?;
        Ok(DataFrame::new(ctx.state(), scan.build()?))
    }

    /// `aggregates` over the table's live rows, over those `filter` holds
    /// when there is one: [`Self::count_where`]'s statement, built as a plan.
    fn count_where_aggregate(
        &self,
        filter: Option<Expr>,
        aggregates: Vec<Expr>,
    ) -> Result<Vec<RecordBatch>, QueryError> {
        let ctx = self.sql_session_context()?;
        let op_stats = op_stats::current();
        let collector = op_stats.clone();
        let names = NamedColumns::of_exprs(filter.iter().chain(&aggregates));
        let schemas = self.sql_schemas();
        let drive = async move {
            let df = Self::narrowed_table(&ctx, names, &schemas)
                .await
                .and_then(|table| match filter {
                    Some(filter) => table.filter(filter),
                    None => Ok(table),
                })
                .and_then(|table| table.aggregate(Vec::new(), aggregates))
                .map_err(QueryError::DataFusion)?;
            Self::collect_metered_df(df, ctx.task_ctx(), &op_stats).await
        };
        self.block_on_statement(collector, drive)
    }

    /// The table's superfiles, or `None` when the manifest in memory does not
    /// hold every one, or one of them may have deleted rows.
    fn superfiles_with_none_deleted(&self) -> Option<&[Arc<SuperfileEntry>]> {
        let superfiles = self.manifest().complete_flat_superfiles()?;
        let may_have_deletes = self.tombstone_cache.as_ref().is_some_and(|cache| {
            superfiles
                .iter()
                .any(|entry| cache.may_have_tombstones(entry.superfile_id))
        });
        (!may_have_deletes).then_some(superfiles)
    }

    /// [`Self::count_where`] from the manifest's statistics, the range index
    /// and the tombstones alone. A lone `column IS NOT NULL` is the column's
    /// non-null rows, from each superfile's null count when those answer
    /// for every superfile ([`non_null_count`]), else from the range index
    /// as any other predicate. `None` when a predicate is neither answered
    /// so nor one interval on one range-indexed column nor the literal
    /// `true`, or a superfile it keeps has no range index over the column.
    /// `provider` is the caller's [`Self::sql_provider`], so one call builds
    /// it once.
    fn count_where_from_index(
        &self,
        provider: &SupertableProvider,
        predicates: &[Expr],
    ) -> Result<Option<Vec<u64>>, QueryError> {
        // One read of each superfile's deleted rows for every predicate, so
        // the counts agree with each other as one aggregate's would.
        let provider = op_stats::suppressed(|| provider.reading_tombstones_once());
        // Each predicate's count when the statistics give it, else what the
        // index counts it from.
        let mut known = vec![None; predicates.len()];
        if predicates
            .iter()
            .any(|predicate| lone_not_null_column(predicate).is_some())
        {
            // The statistics answer from the whole manifest in memory, each
            // superfile's deleted rows and those rows' statistics; the count
            // reads them anyway. Only fetching them waits on the runtime.
            let state = self.sql_session_context()?.state();
            self.block_on(async {
                provider.load_every_part().await?;
                if provider.may_have_deletes() {
                    provider.prefetch_listed_tombstones().await;
                }
                for (predicate, count) in predicates.iter().zip(&mut known) {
                    if let Some(column) = lone_not_null_column(predicate) {
                        *count = non_null_count(&provider, &state, column).await;
                    }
                }
                Ok::<_, QueryError>(())
            })?;
        }
        let mut counted = Vec::with_capacity(predicates.len());
        for (predicate, count) in predicates.iter().zip(&known) {
            if count.is_some() {
                continue;
            }
            if is_true(predicate) {
                counted.push((None, Vec::new()));
                continue;
            }
            let Some(range) = provider.counted_range(predicate) else {
                return Ok(None);
            };
            let filters = split_conjunction(predicate).into_iter().cloned().collect();
            counted.push((Some(range), filters));
        }
        // Intervals on one range-indexed column (a histogram's buckets) are
        // counted in one pass, each superfile's range index read once for
        // all of them; any other mix, one predicate at a time.
        let buckets: Vec<RangeBucket> = counted
            .into_iter()
            .map(|(range, filters)| RangeBucket {
                name: String::new(),
                range,
                filters,
            })
            .collect();
        let provider = &provider;
        let batched = self
            .block_on(provider.batched_range_counts(&buckets))
            .map_err(QueryError::DataFusion)?;
        let mut indexed = match batched {
            Some(counts) => counts.into_iter().map(Some).collect::<Vec<_>>(),
            None => self
                .block_on(try_join_all(buckets.iter().map(|bucket| {
                    provider.indexed_rows(bucket.range.as_ref(), &bucket.filters)
                })))
                .map_err(QueryError::DataFusion)?,
        }
        .into_iter();
        Ok(known
            .into_iter()
            .map(|count| count.or_else(|| indexed.next().flatten()))
            .collect())
    }

    /// The pushdown-aware provider over this reader's pinned snapshot,
    /// merging value counts through the table's carried sums.
    pub(crate) fn sql_provider(&self) -> SupertableProvider {
        self.sql_provider_over(self.sql_schemas().scan().clone())
    }

    /// [`Self::sql_provider`] planning against the column types the table
    /// declares, not the string views the scan reads. For a statement that
    /// shows the table's columns (`DESCRIBE`, `information_schema`), which
    /// must report the declared types.
    fn declared_sql_provider(&self) -> SupertableProvider {
        self.sql_provider_over(self.sql_schemas().scalar().clone())
    }

    /// The provider over this reader's pinned snapshot, planning against
    /// `schema`.
    fn sql_provider_over(&self, schema: SchemaRef) -> SupertableProvider {
        SupertableProvider::new(schema, self)
            .with_value_count_carry(self.value_count_carry())
            .with_deleted_stats(self.deleted_stats())
    }

    /// Build (or reuse the cached) [`SessionContext`] for the
    /// current pinned manifest snapshot: the pushdown-aware
    /// [`SupertableProvider`] registered as `supertable`, plus the
    /// vector / BM25 / hybrid search TVFs.
    ///
    /// The cache keys on the manifest `Arc` — commits publish a new
    /// `Arc`, so any committed state since the last call forces a
    /// rebuild. A hit skips the ~1.5 ms `SessionContext::new()` +
    /// `register_*` setup. Shared by [`query_sql`](Self::query_sql)
    /// (SQL string) and [`scan_ids_matching`](Self::scan_ids_matching)
    /// (programmatic `Expr`), so mutation id-capture gets the same
    /// superfile-skip + row-group/page pruning + lazy tombstone
    /// filtering the read path uses.
    ///
    /// Freshness policy is applied when the reader is created by
    /// [`Supertable::reader`](crate::supertable::handle::Supertable::reader).
    #[cfg_attr(feature = "detailed-tracing", tracing::instrument(skip_all))]
    pub(crate) fn sql_session_context(&self) -> Result<SessionContext, QueryError> {
        // This reader already pins the snapshot; clone is a handful of
        // Arc refcount bumps. Detach any per-query work collector: this
        // context is CACHED across queries, and a collector riding into it
        // would bill later queries into this scope. The whole build below
        // runs under `op_stats::suppressed` for the same reason (provider
        // and TVF constructions capture the thread-local).
        let mut detached = self.clone();
        detached.op_stats = None;
        let reader = Arc::new(detached);
        let manifest = Arc::clone(reader.manifest());

        let mut guard = self
            .sql_session_cache()
            .lock()
            .expect("sql_session_cache mutex poisoned");
        if let Some((cached, ctx)) = &*guard
            && Arc::ptr_eq(cached, &manifest)
        {
            return Ok(ctx.clone());
        }

        let ctx = op_stats::suppressed(|| self.build_session_context(reader))?;
        let replaced = guard.replace((Arc::clone(&manifest), ctx.clone()));
        // Dropped after the lock: the last holder of the old session's files lets the cache drop
        // them, which must not run under this table's session lock.
        drop(guard);
        drop(replaced);
        Ok(ctx)
    }

    /// A context bound to **this** reader, collector and all, built fresh
    /// on every call and never cached.
    ///
    /// [`Self::sql_session_context`] detaches the collector because its
    /// context is shared across queries, and one that captured a live
    /// collector would attribute later queries' work back into an old
    /// scope. That makes it unusable for anything whose work should be
    /// reported: a caller running through it measures zero no matter how
    /// much it scans.
    ///
    /// Not caching is what makes carrying the collector safe — nothing
    /// outlives the scope that created it — and it is the same trade the
    /// catalog's `Connection::query_sql` already makes, building a fresh
    /// provider per query so the scope's collector rides along.
    fn metered_session_context(&self) -> Result<SessionContext, QueryError> {
        self.build_session_context(Arc::new(self.clone()))
    }

    /// Assemble a context over `reader`'s pinned snapshot: pushdown-aware
    /// provider, the covered-aggregate rewrite, and the search TVFs.
    ///
    /// Whether the result may be cached is the caller's call, and it turns
    /// entirely on whether `reader` carries a work collector — see the two
    /// callers above.
    fn build_session_context(&self, reader: Arc<Self>) -> Result<SessionContext, QueryError> {
        // Cached per-table schemas: the provider scans the string-viewed `scan`
        // schema; the TVFs bind to the plain `scalar` schema.
        let schemas = self.sql_schemas();
        let provider = reader.sql_provider();

        // A copy of the table's session template, which gates SQL heap on
        // the connection budget (shared across contexts, so this reader's SQL
        // counts against the same ceiling as the rest) and spills through the
        // connection's spill folder when it has one. A session built from our
        // own budget config failing is ours.
        let options = self.options();
        let ctx = self
            .sql_session_template()
            .context(
                &options.connection_memory_budget,
                options.sql_spill.as_deref(),
            )
            .map_err(QueryError::internal)?;
        // Registering the table we just built is ours to get right.
        ctx.register_table(TABLE_NAME, Arc::new(provider))
            .map_err(QueryError::internal)?;

        // Search TVFs (vector kNN, BM25 FTS, hybrid RRF) bound to
        // the pinned snapshot. They lower to custom `ExecutionPlan`
        // nodes that call the async kernels inside `execute()`.
        register_vector_search(&ctx, Arc::clone(&reader), schemas.scalar().clone());
        register_bm25(&ctx, Arc::clone(&reader), schemas.scalar().clone());
        register_bm25_fields(&ctx, Arc::clone(&reader), schemas.scalar().clone());
        // Unranked token / exact match TVFs (siblings of bm25_search).
        register_match(&ctx, Arc::clone(&reader), schemas.scalar().clone());
        // `text_match`, the token match as a WHERE predicate.
        register_text_match(&ctx);
        register_hybrid_search(&ctx, Arc::clone(&reader), schemas.scalar().clone());

        Ok(ctx)
    }

    /// [`Self::block_on`] for one SQL statement, raced against the process memory limit (see
    /// [`run_within_process_limit`]). `collector` is the caller's, carried onto the race's task.
    fn block_on_statement<T: Send + 'static>(
        &self,
        collector: Option<Arc<OpStatsCollector>>,
        statement: impl Future<Output = Result<T, QueryError>> + Send + 'static,
    ) -> Result<T, QueryError> {
        let result = self.block_on(run_within_process_limit(collector, statement));
        // A statement on the table's cached context leaves its files held by that context, so no
        // provider drops at its end to start the cache's pass: it starts here, refused or not.
        if let Some(cache) = self.manifest().options.disk_cache.as_ref() {
            cache.heap_budget().release_over_budget();
        }
        result.map_err(QueryError::DataFusion)?
    }

    /// Plan one DataFrame, then run it through the shared
    /// meter-collect-harvest step every SQL execution site uses
    /// ([`collect_plan_metered`]).
    async fn collect_metered_df(
        df: DataFrame,
        task_ctx: Arc<TaskContext>,
        op_stats: &Option<Arc<OpStatsCollector>>,
    ) -> Result<Vec<RecordBatch>, QueryError> {
        let plan = df
            .create_physical_plan()
            .await
            .map_err(QueryError::DataFusion)?;
        let batches = collect_plan_metered(&plan, task_ctx, op_stats)
            .await
            .map_err(QueryError::DataFusion)?;
        Ok(batches
            .into_iter()
            .map(crate::supertable::schema::strip_field_ids)
            .collect())
    }

    /// Resolve a predicate to the matching `_id` values. Used by
    /// the writer's `delete()` / `update()` entry points to
    /// capture the target-id set at call time (step 0a in the
    /// update / delete pipeline).
    ///
    /// Runs through the same pushdown-aware [`SupertableProvider`]
    /// as `query_sql` (via [`sql_session_context`](Self::sql_session_context)):
    /// `expr` is applied as a `DataFrame::filter` and the result
    /// projected to just `_id`. Superfile skip, row-group / page
    /// pruning, and lazy tombstone filtering all apply, so a
    /// large-table delete/update predicate never materializes every
    /// superfile into memory.
    ///
    /// Note: the resolution is against the **current** manifest
    /// snapshot, exactly like a contemporaneous `query_sql` would
    /// see. Rows that newly match `expr` between this call and
    /// the eventual `commit()` are NOT in the returned set —
    /// captured-at-call semantics match SQL `UPDATE WHERE` /
    /// `DELETE WHERE`.
    pub(crate) fn scan_ids_matching(&self, expr: Expr) -> Result<Vec<i128>, QueryError> {
        // Picked up on the caller's thread, before any runtime hop, so the
        // harvest below folds into this op's collector.
        let op_stats = op_stats::current();
        let collector = op_stats.clone();
        let _foreground = ForegroundQueryGuard::enter();
        // Resolve against this reader's pinned snapshot. Callers that need
        // current-state semantics create a fresh reader immediately before
        // invoking this helper.
        // Metered deliberately: this scan is real read work the caller
        // asked for, and routing it through the cached context would
        // report zero for an arbitrarily large table scan.
        let ctx = self.metered_session_context()?;
        let id_column = self.options().id_column.clone();
        let names = NamedColumns::of_exprs([&expr]);

        let schemas = self.sql_schemas();
        // Runs on this runtime's 16 MiB workers, as every statement does: predicate planning depth
        // must not hang on a caller's stack. The statement's task carries this op's collector for
        // the prune's counts and the statement's stop for the scan opens it starts.
        let drive = async move {
            let df = Self::narrowed_table(&ctx, names, &schemas)
                .await
                .map_err(QueryError::DataFusion)?
                .filter(expr)
                .map_err(QueryError::DataFusion)?
                .select_columns(&[id_column.as_str()])
                .map_err(QueryError::DataFusion)?;
            // Same three steps as `query_sql`, and for the same reason: this scan's rows are
            // real decoded rows. Collecting the DataFrame directly reported CPU, page bytes and
            // ranges for a mutation's predicate resolve while leaving its row count at zero.
            let batches = Self::collect_metered_df(df, ctx.task_ctx(), &op_stats).await?;
            extract_id_column(&batches)
        };

        self.block_on_statement(collector, drive)
    }

    /// Register this reader's pushdown-aware provider into `ctx` under
    /// `name`: what a statement reads its snapshot through.
    ///
    /// With `declared_types` the provider plans against the column types the
    /// table declares rather than the string views the scan reads, so a
    /// statement showing the columns reports what the table holds. With
    /// `columns` it plans over those alone.
    pub(crate) fn register_into(
        &self,
        ctx: &SessionContext,
        name: &str,
        declared_types: bool,
        columns: Option<&NamedColumns>,
    ) -> Result<(), QueryError> {
        let provider = match declared_types {
            true => self.declared_sql_provider(),
            // Provider scans the cached string-viewed schema.
            false => self.sql_provider(),
        };
        let provider = match columns {
            Some(columns) => provider.narrowed(columns, &self.sql_schemas()),
            None => provider,
        };
        // Registering the table we just built is ours to get right.
        // By its exact name, the one the statement resolved: `"Docs"` reads
        // `Docs`. A `&str` is parsed as SQL, which would fold it to `docs`.
        ctx.register_table(TableReference::bare(name), Arc::new(provider))
            .map_err(QueryError::internal)?;
        Ok(())
    }
}

impl Supertable {
    /// `column`'s live rows grouped by value over the current snapshot —
    /// see [`SupertableReader::value_counts`].
    pub fn value_counts(&self, column: &str) -> Result<RecordBatch, InfinoError> {
        self.reader()?
            .value_counts(column)
            .map_err(InfinoError::from)
            .map_err(|e| e.with_context("value_counts", None))
    }

    /// The live rows each of `predicates` holds over the current snapshot —
    /// see [`SupertableReader::count_where`].
    pub fn count_where(&self, predicates: &[Expr]) -> Result<Vec<u64>, InfinoError> {
        self.reader()?
            .count_where(predicates)
            .map_err(InfinoError::from)
            .map_err(|e| e.with_context("count_where", None))
    }

    /// Whether some live row may hold `predicate` over the current snapshot,
    /// as the table's statistics tell it — see [`SupertableReader::may_match`].
    ///
    /// The snapshot is checked for freshness first, as every read is; an
    /// answer this handle already gave for `predicate` over that same
    /// snapshot is then returned without planning again (see
    /// [`MayMatchAnswers`]).
    pub fn may_match(&self, predicate: &Expr) -> Result<bool, InfinoError> {
        let reader = self.reader()?;
        let answers = &self.inner().may_match_answers;
        let bytes = kept_predicate_bytes(predicate);
        if let Some(answer) = bytes.and_then(|_| answers.get(reader.manifest(), predicate)) {
            return Ok(answer);
        }
        let answer = reader
            .may_match(predicate)
            .map_err(InfinoError::from)
            .map_err(|e| e.with_context("may_match", None))?;
        if let Some(bytes) = bytes {
            answers.keep(reader.manifest(), predicate, answer, bytes);
        }
        Ok(answer)
    }
}

/// Most bytes one table keeps of its [`Supertable::may_match`] answers and
/// their predicates: about 256 predicates of 16 KiB, thousands of short ones, or
/// about 60 of the longest kept ([`MAX_KEPT_PREDICATE_BYTES`]).
const MAY_MATCH_ANSWERS_BYTES: usize = 4 * 1024 * 1024;

/// About what the cache holds for one answer beside its predicate.
const KEPT_ANSWER_BYTES: usize = 200;

/// Most bytes a predicate may take for its answer to be kept, since the answer keeps a copy of it.
const MAX_KEPT_PREDICATE_BYTES: usize = 64 * 1024;

/// About the bytes `predicate` holds. `None` past [`MAX_KEPT_PREDICATE_BYTES`],
/// where counting stops, and for a node [`expr_bytes`] cannot count whole.
fn kept_predicate_bytes(predicate: &Expr) -> Option<usize> {
    let mut bytes = 0;
    let end = predicate.apply(|expr| {
        let (node, is_whole) = expr_bytes(expr);
        bytes += node;
        Ok(match is_whole && bytes <= MAX_KEPT_PREDICATE_BYTES {
            true => TreeNodeRecursion::Continue,
            false => TreeNodeRecursion::Stop,
        })
    });
    end.is_ok_and(|end| end != TreeNodeRecursion::Stop)
        .then_some(bytes)
}

/// About the bytes the node `expr` holds, its inputs left out, and whether they
/// are all: a plan, field metadata and other parts of unknown size are not
/// counted.
fn expr_bytes(expr: &Expr) -> (usize, bool) {
    let name_bytes = |relation: &Option<TableReference>, name: &str| {
        let of_table = relation.as_ref().map_or(0, |table| {
            let parts = [table.catalog(), table.schema(), Some(table.table())];
            parts.into_iter().flatten().map(str::len).sum()
        });
        name.len() + of_table
    };
    let (held, is_whole) = match expr {
        Expr::Literal(value, metadata) => (
            value.size().saturating_sub(size_of::<ScalarValue>()),
            metadata.is_none(),
        ),
        Expr::Alias(alias) => (
            name_bytes(&alias.relation, &alias.name),
            alias.metadata.is_none(),
        ),
        Expr::Column(column) => (name_bytes(&column.relation, &column.name), true),
        Expr::Cast(cast) => (cast.field.size(), true),
        Expr::TryCast(cast) => (cast.field.size(), true),
        Expr::BinaryExpr(_)
        | Expr::Like(_)
        | Expr::SimilarTo(_)
        | Expr::Not(_)
        | Expr::IsNotNull(_)
        | Expr::IsNull(_)
        | Expr::IsTrue(_)
        | Expr::IsFalse(_)
        | Expr::IsUnknown(_)
        | Expr::IsNotTrue(_)
        | Expr::IsNotFalse(_)
        | Expr::IsNotUnknown(_)
        | Expr::Negative(_)
        | Expr::Between(_)
        | Expr::Case(_)
        | Expr::ScalarFunction(_)
        | Expr::InList(_) => (0, true),
        _ => (0, false),
    };
    (size_of::<Expr>() + held, is_whole)
}

/// The answers a handle's [`Supertable::may_match`] gave over its latest
/// snapshot, by predicate. An answer is a pure function of the snapshot and
/// the predicate: the snapshot is immutable, and the prune reads only it
/// (its manifest, schema, statistics and term index). Reading statistics or
/// moving to a newer commit swaps in another snapshot, which starts a new
/// set. The snapshot is held weakly, so the set never keeps a manifest
/// alive; a `Weak` keeps its allocation, so another snapshot cannot take
/// its address while the set names it.
#[derive(Default)]
pub(crate) struct MayMatchAnswers {
    /// The snapshot every kept answer is of. Locked while one is read or kept,
    /// so none is taken for another snapshot's.
    snapshot: Mutex<Weak<ManifestSnapshot>>,
    /// Each with its predicate's [`time_literal_types`]. Made when
    /// the first answer is kept, so a table never asked registers nothing.
    answers: OnceLock<Arc<ByteLru<Expr, (bool, Vec<DataType>)>>>,
}

/// The types of the literals in `predicate` that may be a time in a zone, in
/// their order. Two such literals are equal whatever their zones, and so are
/// predicates that differ only in one.
fn time_literal_types(predicate: &Expr) -> Vec<DataType> {
    let mut types = Vec::new();
    let _ = predicate.apply(|expr| {
        if let Expr::Literal(value, _) = expr
            && matches!(
                value,
                ScalarValue::TimestampSecond(..)
                    | ScalarValue::TimestampMillisecond(..)
                    | ScalarValue::TimestampMicrosecond(..)
                    | ScalarValue::TimestampNanosecond(..)
                    | ScalarValue::Dictionary(..)
                    | ScalarValue::RunEndEncoded(..)
            )
        {
            types.push(value.data_type());
        }
        Ok(TreeNodeRecursion::Continue)
    });
    types
}

impl MayMatchAnswers {
    /// The answer kept for `predicate` over `snapshot`, if any.
    fn get(&self, snapshot: &Arc<ManifestSnapshot>, predicate: &Expr) -> Option<bool> {
        let (answer, types) = {
            let kept = self.snapshot.lock().unwrap_or_else(PoisonError::into_inner);
            if kept.as_ptr() != Arc::as_ptr(snapshot) {
                return None;
            }
            self.answers.get()?.get(predicate)?
        };
        (types == time_literal_types(predicate)).then_some(answer)
    }

    /// Keep `answer` for `predicate`, of `bytes`, over `snapshot`. The answers
    /// of any other snapshot are dropped.
    fn keep(&self, snapshot: &Arc<ManifestSnapshot>, predicate: &Expr, answer: bool, bytes: usize) {
        let (key, types) = (predicate.clone(), time_literal_types(predicate));
        let bytes = bytes + KEPT_ANSWER_BYTES + types.len() * size_of::<DataType>();
        let answers = self.answers.get_or_init(|| {
            let answers = Arc::new(ByteLru::new(MAY_MATCH_ANSWERS_BYTES));
            register_kept(&answers);
            answers
        });
        let mut kept = self.snapshot.lock().unwrap_or_else(PoisonError::into_inner);
        if kept.as_ptr() != Arc::as_ptr(snapshot) {
            answers.clear();
            *kept = Arc::downgrade(snapshot);
        }
        answers.insert(key, (answer, types), bytes);
    }
}

/// Rows [`SupertableReader::rows_counted`] counted, by how.
pub(crate) enum RowCount {
    /// From the manifest or an index.
    Indexed(u64),
    /// By reading the columns a condition names.
    Walked(u64),
}

impl RowCount {
    pub(crate) fn rows(self) -> u64 {
        match self {
            Self::Indexed(rows) => rows,
            Self::Walked(rows) => {
                #[cfg(test)]
                COUNTS_WALKED.set(COUNTS_WALKED.get() + 1);
                rows
            }
        }
    }
}

/// The rows of `files` that `indexed` found, in their order, each file's in row
/// order.
async fn indexed_hits(
    provider: &SupertableProvider,
    indexed: &IndexedRows,
    files: &[Arc<SuperfileEntry>],
) -> Result<Vec<SuperfileHit>, QueryError> {
    let rows = provider
        .keyword_rows_in(indexed, files)
        .await
        .map_err(QueryError::DataFusion)?;
    Ok(files
        .iter()
        .zip(rows)
        .flat_map(|(entry, rows)| tag_hits(entry, rows.iter().map(|row| (row, 0.0)).collect()))
        .collect())
}

/// The name [`SupertableReader::count_where`]'s aggregate gives the count of
/// its `i`-th predicate; a hosted table's statement names them the same way.
fn count_where_name(i: usize) -> String {
    format!("count_{i}")
}

/// Whether `expr` reads another relation: an `IN`, `EXISTS`, `ANY`, `ALL` or
/// scalar subquery anywhere in it.
pub(crate) fn holds_subquery(expr: &Expr) -> bool {
    expr.exists(|e| {
        Ok(matches!(
            e,
            Expr::InSubquery(_)
                | Expr::Exists(_)
                | Expr::ScalarSubquery(_)
                | Expr::SetComparison(_)
        ))
    })
    .unwrap_or(true)
}

/// One `COUNT(*) FILTER (WHERE p)` per predicate, named by
/// [`count_where_name`]: the aggregate [`SupertableReader::count_where`] runs
/// when the range index cannot answer, and a hosted table sends.
pub(crate) fn count_where_exprs(
    predicates: impl IntoIterator<Item = Expr>,
) -> Result<Vec<Expr>, DataFusionError> {
    predicates
        .into_iter()
        .enumerate()
        .map(|(i, predicate)| {
            count(lit(1i64))
                .filter(predicate)
                .build()
                .map(|counted| counted.alias(count_where_name(i)))
        })
        .collect()
}

/// The `n` counts of a [`SupertableReader::count_where`] aggregate's one row,
/// by [`count_where_name`].
pub(crate) fn count_where_row(batches: &[RecordBatch], n: usize) -> Result<Vec<u64>, QueryError> {
    let row = batches
        .iter()
        .find(|batch| batch.num_rows() > 0)
        .ok_or_else(|| {
            QueryError::Internal("count_where: the counts came back with no row".to_string())
        })?;
    (0..n)
        .map(|i| {
            let name = count_where_name(i);
            let column = row
                .column_by_name(&name)
                .and_then(|column| column.as_any().downcast_ref::<Int64Array>())
                .ok_or_else(|| {
                    QueryError::Internal(format!("count_where: no Int64 column `{name}`"))
                })?;
            u64::try_from(column.value(0))
                .map_err(|_| QueryError::Internal(format!("count_where: `{name}` is negative")))
        })
        .collect()
}

/// Drain `_id`-only batches into a `Vec<i128>`. The supertable's
/// `_id` is a Decimal128(38, 0) column; we read the raw 128-bit
/// integer value directly.
fn extract_id_column(batches: &[RecordBatch]) -> Result<Vec<i128>, QueryError> {
    let mut out: Vec<i128> = Vec::new();
    for batch in batches {
        if batch.num_columns() != 1 {
            return Err(QueryError::Internal(format!(
                "scan_ids_matching: expected 1-column batch, got {}",
                batch.num_columns()
            )));
        }
        let col = batch.column(0);
        let arr = col
            .as_any()
            .downcast_ref::<Decimal128Array>()
            .ok_or_else(|| {
                QueryError::Internal("scan_ids_matching: _id column not Decimal128".into())
            })?;
        for i in 0..arr.len() {
            if arr.is_null(i) {
                continue;
            }
            out.push(arr.value(i));
        }
    }
    Ok(out)
}

#[cfg(test)]
thread_local! {
    /// The counts this thread's callers got by a walk, with no statement planned.
    pub(crate) static COUNTS_WALKED: Cell<u64> = const { Cell::new(0) };
}

/// How many of the first `files` hold `rows` rows between them, deleted ones
/// included: at least one, at most all.
fn leading_files(files: &[Arc<SuperfileEntry>], rows: u64) -> usize {
    let mut held = 0u64;
    files
        .iter()
        .position(|entry| {
            held = held.saturating_add(entry.n_docs);
            held >= rows
        })
        .map_or(files.len(), |last| last + 1)
}

/// The groups a walk reads its rows in: all in one when their length is known to
/// fit, and else each sized by the rows before it, so the first long ones are
/// seen while few are held.
#[derive(Clone, Copy)]
pub(crate) struct RowGroups {
    /// The most rows of the next group; `usize::MAX` for all.
    next: usize,
    rows: u64,
    bytes: u64,
}

impl Default for RowGroups {
    fn default() -> Self {
        Self::WHOLE
    }
}

impl RowGroups {
    pub(crate) const WHOLE: Self = Self::starting_at(usize::MAX);
    const GROWING: Self = Self::starting_at(FIRST_ROWS_OF_UNKNOWN_LENGTH);

    const fn starting_at(next: usize) -> Self {
        Self {
            next,
            rows: 0,
            bytes: 0,
        }
    }

    /// Take the next group off `unread`.
    pub(crate) fn next_of<'a>(&self, unread: &mut &'a [SuperfileHit]) -> &'a [SuperfileHit] {
        let (group, rest) = unread.split_at(self.next.min(unread.len()));
        *unread = rest;
        group
    }

    /// Count a group read, and return whether the groups so far pass
    /// [`MAX_HELD_BYTES`]. Never for rows known to fit.
    pub(crate) fn passes_limit(&mut self, rows: usize, bytes: usize) -> bool {
        if self.next == usize::MAX {
            return false;
        }
        self.rows += rows as u64;
        self.bytes += bytes as u64;
        let left = MAX_HELD_BYTES.saturating_sub(self.bytes);
        let fitting = left.saturating_mul(self.rows) / self.bytes.max(1);
        let next = fitting.min(self.rows.saturating_mul(ROW_GROUP_GROWTH));
        self.next = next.max(1) as usize;
        self.bytes > MAX_HELD_BYTES
    }
}

/// The columns read of every row a walk keeps, and what for.
#[derive(Clone, Copy)]
pub(crate) enum AlsoRead<'a> {
    Nothing,
    ToSort(&'a [&'a str]),
    ToGroup(&'a [&'a str]),
}

/// Rows a walk kept.
#[derive(Default)]
pub(crate) struct WalkedHits {
    pub(crate) hits: Vec<SuperfileHit>,
    /// The groups to read their other columns in.
    pub(crate) groups: RowGroups,
    /// The pruning before the walk, for the reader to count once it answers.
    pub(crate) pruned: Arc<OpStatsCollector>,
}

fn names(expr: &Expr, column: &str) -> bool {
    expr.column_refs().iter().any(|named| named.name == column)
}

/// Whether every part of `condition` that names `column`, of type `stored`,
/// only compares it with literals: as it is, or in a wider type that holds each
/// of its values.
fn compares_plainly(condition: &Expr, column: &str, stored: &DataType) -> bool {
    let is_named = |expr: &Expr| matches!(expr, Expr::Column(named) if named.name == column);
    let is_column = |expr: &Expr| match expr {
        Expr::Cast(cast) => {
            is_named(&cast.expr)
                && cast.field.data_type() == &DataType::Float64
                && match stored {
                    DataType::Float32 => true,
                    of => of.is_integer() && of.primitive_width() <= Some(size_of::<i32>()),
                }
        }
        expr => is_named(expr),
    };
    let is_literal = |expr: &Expr| matches!(expr, Expr::Literal(..));
    match condition {
        Expr::BinaryExpr(both) if matches!(both.op, Operator::And | Operator::Or) => {
            compares_plainly(&both.left, column, stored)
                && compares_plainly(&both.right, column, stored)
        }
        Expr::Not(inner) => compares_plainly(inner, column, stored),
        Expr::Column(_) => true,
        Expr::IsNull(tested) | Expr::IsNotNull(tested) if is_column(tested) => true,
        Expr::BinaryExpr(both) if is_column(&both.left) && is_literal(&both.right) => true,
        Expr::BinaryExpr(both) if is_literal(&both.left) && is_column(&both.right) => true,
        Expr::InList(list) if is_column(&list.expr) => list.list.iter().all(is_literal),
        Expr::Between(range) if is_column(&range.expr) => {
            is_literal(&range.low) && is_literal(&range.high)
        }
        other => !names(other, column),
    }
}

/// Whether `predicate` is the literal `false` or a null, which keep no row.
pub(crate) fn keeps_no_row(predicate: &Expr) -> bool {
    matches!(
        predicate,
        Expr::Literal(value, _) if value.is_null() || *value == ScalarValue::Boolean(Some(false))
    )
}

/// Whether `predicate` is the literal `true`.
pub(crate) fn is_true(predicate: &Expr) -> bool {
    matches!(
        predicate,
        Expr::Literal(ScalarValue::Boolean(Some(true)), _)
    )
}

#[cfg(test)]
mod tests {
    use std::{
        collections::{HashMap, HashSet},
        slice::from_ref,
        sync::{
            Arc,
            atomic::{AtomicUsize, Ordering},
            mpsc,
        },
        thread::{available_parallelism, scope, sleep, spawn},
        time::{Duration, Instant},
    };

    use arrow::{compute::SortOptions, util::display::array_value_to_string};
    use arrow_array::{
        Array, ArrayRef, Decimal128Array, FixedSizeListArray, Float32Array, Float64Array,
        Int64Array, LargeStringArray, RecordBatch, StringArray, StringViewArray,
        TimestampMillisecondArray, cast::AsArray, new_null_array, types::Int64Type,
    };
    use arrow_schema::{DataType, Field, Schema, SchemaRef, TimeUnit};
    use datafusion::{
        common::{Column, ScalarValue, Spans, metadata::FieldMetadata},
        datasource::{
            MemTable, listing::PartitionedFile, physical_plan::FileScanConfig, provider_as_source,
            source::DataSourceExec,
        },
        logical_expr::{
            Expr, LogicalPlan, LogicalPlanBuilder, Operator, Subquery,
            expr::{SetComparison, SetQuantifier},
            try_cast,
        },
        physical_plan::ExecutionPlan,
        prelude::{SessionContext, cast, col, lit},
    };
    use tempfile::TempDir;
    use tokio::runtime::Runtime;

    use crate::{
        ConnectOptions, IndexSpec, InfinoError, KeepBetweenQueries, QueryCancel, connect,
        connect_with,
        memory::{ConnectionMemoryBudget, KeptMemory},
        runtime_metrics::op_stats::with_op_stats,
        storage::{LocalFsStorageProvider, StorageProvider},
        superfile::{
            builder::{FtsConfig, VectorConfig},
            fts::{analysis::Stemmer, tokenize::MAX_TOKEN_CHARS},
            json_paths::LEAF_PREFIX,
            vector::{distance::Metric, rerank_codec::RerankCodec},
        },
        supertable::{
            Supertable, SupertableOptions, SupertableReader,
            manifest::{
                ManifestSnapshot, ScalarStats, SuperfileUri, disk_cache::MetadataDiskCache,
                list::VALUE_TABLES_BUDGET_BYTES, section_gate::Gate, summaries::SummariesSection,
            },
            query::{
                SuperfileHit,
                candidate::LIKE_MAX_TERMS,
                provider::TABLE_NAME,
                prune::PRUNE_CHUNK_GROUP_BYTES,
                sorted::SortKey,
                sql::{
                    COUNTS_WALKED, KEPT_ANSWER_BYTES, KeptTables, MAX_HELD_BYTES,
                    MAX_KEPT_PREDICATE_BYTES, MAY_MATCH_ANSWERS_BYTES, MayMatchAnswers,
                    NamedColumns, ROW_GROUP_GROWTH, RowGroups, VALUE_COUNT_COLUMN,
                    build_sql_schemas, conform_value_counts, kept_predicate_bytes, statement_bytes,
                    value_count_schema,
                },
                text_match::register_text_match,
            },
            reader_cache::disk::{DiskCacheStore, HeapBudget},
            schema::change::{FieldPatch, SchemaPatch},
        },
        test_helpers::{default_disk_cache, slow_storage::SlowStorage},
    };

    /// Short rows are read in few groups. Long ones pass the limit by no more
    /// than a row when all are as long, also from the first on, and else by at
    /// most a few times the rows before them.
    #[test]
    fn row_groups_are_few_and_stop_near_the_limit() {
        const ROWS: usize = 4096;
        const LIMIT: usize = MAX_HELD_BYTES as usize;
        let hit = SuperfileHit {
            superfile: SuperfileUri::new_v4(),
            local_doc_id: 0,
            score: 0.0,
            stable_id: None,
        };
        let hits = vec![hit; ROWS];
        let read = |bytes_of: &dyn Fn(usize) -> usize| {
            let (mut groups, mut unread) = (RowGroups::GROWING, hits.as_slice());
            let (mut count, mut rows, mut held) = (0, 0, 0);
            while !unread.is_empty() {
                let group = groups.next_of(&mut unread).len();
                let bytes: usize = (rows..rows + group).map(bytes_of).sum();
                (count, rows, held) = (count + 1, rows + group, held + bytes);
                if groups.passes_limit(group, bytes) {
                    break;
                }
            }
            (count, rows, held)
        };
        let (count, rows, _) = read(&|_| 9);
        assert!(count <= 5 && rows == ROWS, "{count} groups");
        for long in [2_000, 12_000, 240_000] {
            let (_, rows, held) = read(&|_| long);
            assert!(rows < ROWS && held <= LIMIT + long, "{rows} rows of {long}");
        }
        let (_, rows, _) = read(&|n| if n < 80 { 9 } else { 240_000 });
        assert_eq!(rows, 80 * (1 + ROW_GROUP_GROWTH as usize));
    }

    /// A grouped count answered with the count before the value, as a hosted
    /// table answers it, keeps each value with its own count.
    #[test]
    fn value_counts_conform_by_name_whatever_the_column_order() {
        let schema =
            value_count_schema(&Field::new("status", DataType::Int64, true)).expect("schema");
        let answered = RecordBatch::try_new(
            Arc::new(Schema::new(vec![
                Field::new(VALUE_COUNT_COLUMN, DataType::Int64, false),
                Field::new("status", DataType::Int64, true),
            ])),
            vec![
                Arc::new(Int64Array::from(vec![1_343_857, 333_147])),
                Arc::new(Int64Array::from(vec![200, 304])),
            ],
        )
        .expect("batch");
        let conformed = conform_value_counts(&[answered], &schema).expect("conformed");
        assert_eq!(conformed.schema(), schema);
        let values = conformed
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .expect("values");
        let counts = conformed
            .column(1)
            .as_any()
            .downcast_ref::<Int64Array>()
            .expect("counts");
        assert_eq!(values.values(), &[200, 304]);
        assert_eq!(counts.values(), &[1_343_857, 333_147]);
    }

    /// One more distinct `i64` than a superfile's value table holds within its
    /// budget (each entry stores the value and its 8-byte count), so a column
    /// of this many distinct values carries no table. Strings longer than
    /// eight bytes pass the budget sooner.
    const HIGH_CARDINALITY_ROWS: usize = VALUE_TABLES_BUDGET_BYTES / (2 * size_of::<u64>()) + 1;

    /// Titles for the `LIKE` oracle, chosen so the index superset and the
    /// exact match differ: `fox` as a whole word, as a head (`foxes`), a
    /// tail (`firefox`), an infix (`outfoxed`), glued to punctuation the
    /// word rules join (`a.fox.b`, `don't`), capitalised (`LIKE` is
    /// case-sensitive, the index is not), beside non-ASCII punctuation
    /// (`Firefox—the`), and a Greek word whose final sigma lowercases by
    /// position.
    const LIKE_TITLES: &[&str] = &[
        "firefox browser",
        "the fox jumped",
        "foxes are quick",
        "Firefox—the browser",
        "fox",
        "outfoxed again",
        "a.fox.b",
        "don't stop",
        "100% sure",
        "quick brown fox",
        "nothing here",
        "ΟΔΟΣ ΟΔΟΣΑ",
    ];

    /// Patterns for the `LIKE` oracle: prefix, suffix, infix, case, an
    /// interior complete token, `_`, joiner punctuation, no match, match
    /// all, no wildcard, Greek, two fragments, and parenthesised.
    const LIKE_PATTERNS: &[&str] = &[
        "fox%",
        "%fox",
        "%fox%",
        "%Fox%",
        "% fox %",
        "%fox jumped",
        "fo_ %",
        "%foxe_%",
        "%don'%",
        "%.fox.%",
        "%zzq%",
        "%",
        "fox",
        "%ΟΔΟΣ%",
        "%ΟΔΟΣ",
        "%brown%fox%",
        "%(fox)%",
        "%100%",
    ];

    /// Titles whose case-folding is where `ILIKE` and lowercasing part
    /// ways: a long s (`ſun riſe`, which Arrow matches against `sun`), a
    /// dotted capital I (`İ`, two characters once lowercased), a
    /// Kelvin sign U+212A (written as an escape — the glyph passes for an
    /// ASCII `K`, which would make every Kelvin case here vacuous: `Kelvin
    /// K`, matched against `k`; `K b`, whose only `k` is the sign), and
    /// Greek with a final sigma, beside plain mixed case.
    const FOLD_TITLES: &[&str] = &[
        "sun set",
        "SUN RISE",
        "ſun riſe",
        "Kelvin \u{212A}",
        "\u{212A} b",
        "sunset boulevard",
        "a sun",
        "Peter Parker",
        "PETER PARKER",
        "nothing here",
        "ΟΔΟΣ ΟΔΟΣΑ",
        "οδος",
        "İ İstanbul",
    ];

    /// The row committed as a second superfile of the `ILIKE` oracle:
    /// `ſun ſet`, spelled only in forms an ASCII token never names. Every
    /// term of the file sorts after `sun`, so a term-range leaf asked
    /// about `sun` would prune the file, and a bloom asked for `sun` or
    /// `set` finds neither — either unsound leaf loses a row Arrow
    /// matches. Nothing here may put a term below `sun` into the file's
    /// range, which is why `K b` sits in [`FOLD_TITLES`] instead.
    const FOLD_TITLES_APART: &[&str] = &["ſun ſet"];

    /// Filler words for that second superfile (see [`filler_rows`]): each
    /// sorts after every probed ASCII prefix and holds neither `s` nor
    /// `k`, so the rows keep the file's whole term range clear of `sun`
    /// while still letting its dictionary walk pay.
    const FOLD_FILLER_WORDS: &[&str] = &[
        "tango", "tempo", "tiger", "timber", "toga", "torch", "total", "tower", "trade", "treaty",
        "trophy", "tulip", "tundra", "tunnel", "turbo", "ultra", "umbra", "uncle", "under",
        "union", "unity", "upper", "urban", "utter", "valley", "vapor", "velvet", "venue",
        "verdant", "vertex", "violet", "viper",
    ];

    /// `(operator, pattern)` pairs judged against DataFusion itself.
    const FOLD_PATTERNS: &[(&str, &str)] = &[
        ("LIKE", "sun%"),
        ("LIKE", "%\u{212A}"),
        ("ILIKE", "sun%"),
        ("ILIKE", "%sun%"),
        ("ILIKE", "%sun"),
        ("ILIKE", "sun set"),
        ("ILIKE", "SUN SET"),
        ("ILIKE", "% sun %"),
        ("ILIKE", "%SUN RISE"),
        ("ILIKE", "k %"),
        ("ILIKE", "%kelvin%"),
        ("ILIKE", "%k"),
        ("ILIKE", "peter %"),
        ("ILIKE", "%parker"),
        ("ILIKE", "%PARKER"),
        ("ILIKE", "%ri_e"),
        ("ILIKE", "%riſe"),
        ("ILIKE", "%ſet"),
        ("LIKE", "ſun%"),
        ("ILIKE", "%οδος%"),
        ("ILIKE", "%οδοσ%"),
        ("ILIKE", "ΟΔΟΣ%"),
        ("ILIKE", "%"),
        ("ILIKE", "%zzq%"),
    ];

    /// Filters on `lower(title)`, judged against DataFusion itself: equalities
    /// either way round, `IN`, an `OR`, `LIKE`s with open and closed edges, and
    /// literals whose own case or non-ASCII letters the index cannot require.
    const LOWER_FILTERS: &[&str] = &[
        "lower(title) = 'peter parker'",
        "'peter parker' = lower(title)",
        "lower(title) = 'Peter Parker'",
        "lower(title) = 'sun rise'",
        "lower(title) = 'ſun riſe'",
        "lower(title) = 'ſun ſet'",
        "lower(title) = 'kelvin k'",
        "lower(title) = lower('ΟΔΟΣ ΟΔΟΣΑ')",
        "lower(title) = lower('İ İstanbul')",
        "lower(title) = ''",
        "lower(title) <> 'peter parker'",
        "lower(title) IN ('peter parker', 'sun set', 'zzq', 'a sun', 'kelvin k')",
        "lower(title) NOT IN ('peter parker', 'sun set', 'zzq', 'a sun', 'kelvin k')",
        "lower(title) IN ('sun set', NULL)",
        "lower(title) LIKE '%sun%' AND NOT lower(title) LIKE '%set%'",
        "lower(title) LIKE '%sun%' AND NOT title ILIKE '%set%'",
        "lower(title) LIKE '%sun%' OR title ILIKE '%parker%'",
        "lower(title) = 'sun set' OR lower(title) = 'a sun'",
        "lower(title) = 'sun set' OR title = 'οδος'",
        "lower(title) LIKE 'sun%'",
        "lower(title) LIKE '%parker'",
        "lower(title) LIKE '%sun%'",
        "lower(title) LIKE '% sun %'",
        "lower(title) LIKE 'peter %'",
        "lower(title) LIKE 'k %'",
        "lower(title) LIKE 'i%'",
        "lower(title) LIKE '%istanbul'",
        "lower(title) LIKE '%i%'",
        "lower(title) LIKE '%οδος%'",
        "lower(title) LIKE '%Parker'",
        "lower(title) NOT LIKE '%parker'",
        "lower(title) ILIKE '%SET'",
        "lower(title) ILIKE '%i%'",
        "lower(title) ILIKE '%sun%'",
        "upper(title) = 'PETER PARKER'",
    ];

    /// The `title` values across `batches`, as a set.
    fn title_set(batches: &[RecordBatch]) -> HashSet<String> {
        batches
            .iter()
            .flat_map(|b| {
                let titles = b
                    .column(0)
                    .as_any()
                    .downcast_ref::<LargeStringArray>()
                    .expect("title column");
                (0..titles.len())
                    .map(|i| titles.value(i).to_owned())
                    .collect::<Vec<_>>()
            })
            .collect()
    }

    /// Textbook `LIKE`: `%` any run, `_` one character, everything else
    /// byte-exact (the fixture patterns carry no escapes). Deliberately
    /// shares nothing with the engine's lowering.
    fn like_oracle(value: &str, pattern: &str) -> bool {
        fn go(v: &[char], p: &[char]) -> bool {
            match p.split_first() {
                None => v.is_empty(),
                Some(('%', rest)) => (0..=v.len()).any(|i| go(&v[i..], rest)),
                Some(('_', rest)) => !v.is_empty() && go(&v[1..], rest),
                Some((c, rest)) => v.first() == Some(c) && go(&v[1..], rest),
            }
        }
        let v: Vec<char> = value.chars().collect();
        let p: Vec<char> = pattern.chars().collect();
        go(&v, &p)
    }

    /// Schema with id + scalar + FTS column. No vector; query_sql
    /// is scalar-only by design.
    fn schema_id_cat_title() -> Arc<Schema> {
        Arc::new(Schema::new(vec![
            Field::new("category", DataType::LargeUtf8, false),
            Field::new("title", DataType::LargeUtf8, false),
        ]))
    }

    fn options_id_cat_title() -> SupertableOptions {
        options_id_cat_title_with(Stemmer::None)
    }

    /// Single-threaded writer pool so each commit produces exactly one
    /// superfile — keeps assertions on per-superfile counts deterministic.
    fn one_superfile_per_commit_pool() -> Arc<rayon::ThreadPool> {
        Arc::new(
            rayon::ThreadPoolBuilder::new()
                .num_threads(1)
                .build()
                .expect("rayon pool"),
        )
    }

    /// [`options_id_cat_title`] with `title` stemmed by `stemmer`.
    fn options_id_cat_title_with(stemmer: Stemmer) -> SupertableOptions {
        SupertableOptions::new(
            schema_id_cat_title(),
            vec![FtsConfig::new("title").stemmer(stemmer)],
            vec![],
        )
        .expect("valid options")
        .with_writer_pool(one_superfile_per_commit_pool())
    }

    // Ingest `batch` on a measured supertable, then return a second handle over
    // the same durable storage under a 0-byte gate. Ingest is gated by the
    // budget too, so a query-gating test can't reuse one tiny-budget handle for
    // both; this does the setup on a measured handle and hands back the gated
    // reader. The returned `TempDir` guard must be held: dropping it deletes the
    // store the reader is still reading through.
    fn zero_gate_reader_after_ingest(batch: &RecordBatch) -> (tempfile::TempDir, Supertable) {
        let dir = tempfile::tempdir().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("localfs"));

        let ingest = Supertable::create(options_id_cat_title().with_storage(Arc::clone(&storage)))
            .expect("create");
        let mut w = ingest.writer().expect("writer");
        w.append(batch).expect("append");
        w.commit().expect("commit");

        let mut qopts = options_id_cat_title().with_storage(storage);
        qopts.connection_memory_budget = ConnectionMemoryBudget::with_limit(1);
        (dir, Supertable::open(qopts).expect("open"))
    }

    /// Rows per superfile in the metered-scan test. Every row holds `shared`,
    /// so a search for it scans instead of using the index.
    const BROAD_ROWS: usize = 300;
    /// Superfiles in the metered-scan test, one per commit.
    const BROAD_SUPERFILES: usize = 3;
    /// Reads per superfile for a one-word estimate without the term index:
    /// the dictionary, then the word's posting header.
    const DICTIONARY_ESTIMATE_READS: u64 = 2;

    /// [`BROAD_SUPERFILES`] superfiles of [`BROAD_ROWS`] titles each, all starting with "shared",
    /// with or without a term index. The directory holds the table's storage.
    fn broad_table(term_index: bool) -> (tempfile::TempDir, Supertable) {
        let dir = tempfile::tempdir().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("localfs"));
        let st = Supertable::create(
            options_id_cat_title()
                .with_storage(storage)
                .with_term_index(term_index),
        )
        .expect("create");
        for superfile in 0..BROAD_SUPERFILES {
            let titles: Vec<String> = (0..BROAD_ROWS)
                .map(|i| format!("shared s{superfile}d{i:03}"))
                .collect();
            let titles: Vec<&str> = titles.iter().map(String::as_str).collect();
            let mut w = st.writer().expect("writer");
            w.append(&build_cat_batch(0, &vec!["c"; BROAD_ROWS], &titles))
                .expect("append");
            w.commit().expect("commit");
        }
        (dir, st)
    }

    /// Planned reads of a SQL scan that matches every row, with or without a term index.
    fn broad_scan_planned_reads(term_index: bool) -> u64 {
        let (_dir, st) = broad_table(term_index);
        let reader = st.reader().expect("reader");
        let (ids, stats) =
            with_op_stats(|| reader.scan_ids_matching(col("title").like(lit("shared %"))));
        assert_eq!(
            ids.expect("scan").len(),
            BROAD_ROWS * BROAD_SUPERFILES,
            "every row matches"
        );
        stats.planned_read_ranges
    }

    #[test]
    fn a_metered_scan_estimates_from_the_term_index() {
        // `title LIKE 'shared %'` on 3 superfiles, every row matches.
        //  - every superfile is scanned, so no postings are read.
        //  - the only reads that differ are the estimate's: the dictionary and
        //    the term's header, 2 per superfile, without the index, 0 with it.
        // This test pins that the SQL scan passes the term index to the
        // estimate.
        let plain = broad_scan_planned_reads(false);
        let indexed = broad_scan_planned_reads(true);
        assert_eq!(
            plain.checked_sub(indexed),
            Some(DICTIONARY_ESTIMATE_READS * BROAD_SUPERFILES as u64),
            "the indexed estimate read nothing: {indexed} vs {plain}"
        );
    }

    #[test]
    fn a_table_scan_reports_the_superfiles_its_plan_considered() {
        // 3 superfiles, a table SQL query and a delete's predicate scan over them.
        //  - both prune while planning, and count the superfiles weighed into the caller's stats.
        //  - no process limit here: the SQL runs inline, the delete's scan on a task of its own.
        // This test pins both counts; `tests/process_memory_limit.rs` checks SQL under a limit.
        let (_dir, st) = broad_table(false);
        let reader = st.reader().expect("reader");
        let (batches, stats) = with_op_stats(|| {
            reader.query_sql("SELECT count(*) FROM supertable WHERE title LIKE 'shared s1%'")
        });
        batches.expect("query");
        assert_eq!(stats.superfiles_considered, BROAD_SUPERFILES as u64);

        let (ids, stats) =
            with_op_stats(|| reader.scan_ids_matching(col("title").like(lit("shared s1%"))));
        ids.expect("delete scan");
        assert_eq!(stats.superfiles_considered, BROAD_SUPERFILES as u64);
    }

    /// Build a small categorical batch — start id sequence at
    /// `start`, plant `cats[i] / titles[i]` per row.
    fn build_cat_batch(_start: u64, cats: &[&str], titles: &[&str]) -> RecordBatch {
        assert_eq!(cats.len(), titles.len());
        let cat_arr = LargeStringArray::from(cats.to_vec());
        let title_arr = LargeStringArray::from(titles.to_vec());
        RecordBatch::try_new(
            schema_id_cat_title(),
            vec![Arc::new(cat_arr), Arc::new(title_arr)],
        )
        .expect("build batch")
    }

    /// A single-superfile table seeded with one committed batch of
    /// `cats`/`titles`. Collapses the create + append + commit boilerplate the
    /// string-view tests share.
    fn seeded(cats: &[&str], titles: &[&str]) -> Supertable {
        let st = Supertable::create(options_id_cat_title()).expect("create");
        let mut w = st.writer().expect("writer");
        w.append(&build_cat_batch(0, cats, titles)).expect("append");
        w.commit().expect("commit");
        st
    }

    fn rating_table(ratings: &[i64]) -> Supertable {
        let schema = Arc::new(Schema::new(vec![Field::new(
            "rating",
            DataType::Int64,
            false,
        )]));
        let pool = Arc::new(
            rayon::ThreadPoolBuilder::new()
                .num_threads(1)
                .build()
                .expect("rayon pool"),
        );
        let options = SupertableOptions::new(schema.clone(), vec![], vec![])
            .expect("rating options")
            .with_writer_pool(pool);
        let table = Supertable::create(options).expect("create rating table");
        let mut writer = table.writer().expect("rating writer");
        let batch =
            RecordBatch::try_new(schema, vec![Arc::new(Int64Array::from(ratings.to_vec()))])
                .expect("rating batch");
        writer.append(&batch).expect("append ratings");
        writer.commit().expect("commit ratings");
        drop(writer);
        table
    }

    /// The same clock time in another zone is another instant: a kept answer for
    /// one is not the other's, and a range index counts each apart.
    #[test]
    fn a_time_in_another_zone_gets_its_own_answer() {
        const HOUR_MS: i64 = 3_600_000;
        const ZONE: &str = "+05:30";
        let time = |hour: i64, zone: Option<&str>| {
            let zone = zone.map(Into::into);
            lit(ScalarValue::TimestampMillisecond(
                Some(hour * HOUR_MS),
                zone,
            ))
        };
        // A time with no zone is read on the other side's clock, 5:30 hours
        // before UTC for `+05:30`.
        for (stored, hour, asked) in [
            (
                Some(ZONE),
                100,
                [(None, 0), (Some(ZONE), 1), (Some("UTC"), 1)],
            ),
            (None, 95, [(None, 0), (Some(ZONE), 1), (Some("UTC"), 0)]),
        ] {
            for range_indexes in [vec![], vec!["at".to_owned()]] {
                let at_type = DataType::Timestamp(TimeUnit::Millisecond, stored.map(Into::into));
                let schema = Arc::new(Schema::new(vec![Field::new("at", at_type, false)]));
                let options = SupertableOptions::new(Arc::clone(&schema), vec![], vec![])
                    .expect("options")
                    .with_range_indexes(&range_indexes);
                let table = Supertable::create(options).expect("create");
                let at =
                    TimestampMillisecondArray::from(vec![99 * HOUR_MS]).with_timezone_opt(stored);
                let batch = RecordBatch::try_new(schema, vec![Arc::new(at)]).expect("batch");
                let mut writer = table.writer().expect("writer");
                writer.append(&batch).expect("append");
                writer.commit().expect("commit");
                drop(writer);
                let reader = table.reader().expect("reader");
                let counts_from_index = |zone: Option<&str>| {
                    let before = col("at").lt(time(hour, zone));
                    reader.sql_provider().counted_range(&before).is_some()
                };
                for (zone, _) in asked {
                    let shares_keys =
                        !range_indexes.is_empty() && zone.is_some() == stored.is_some();
                    assert_eq!(counts_from_index(zone), shares_keys, "{stored:?} {zone:?}");
                }
                for _ in 0..2 {
                    for (zone, rows) in asked {
                        let context = format!("{stored:?} {zone:?} {range_indexes:?}");
                        let within = [
                            col("at").lt(time(hour, zone)),
                            col("at").between(time(80, zone), time(hour, zone)),
                        ];
                        for before in within {
                            let counted = table.count_where(from_ref(&before)).expect("count");
                            assert_eq!(counted, [rows], "{context} {before}");
                            let answer = table.may_match(&before).expect("may_match");
                            assert!(answer || rows == 0, "{context} {before}");
                        }
                    }
                }
            }
        }
    }

    /// Convenience: run a query and pull a single `Int64` aggregate
    /// value from cell (0,0).
    fn run_count(st: &Supertable, sql: &str) -> i64 {
        let batches = st
            .reader()
            .expect("reader")
            .query_sql(sql)
            .expect("query_sql ok");
        assert!(!batches.is_empty(), "expected at least one result batch");
        let n = batches[0]
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .expect("count column is Int64");
        n.value(0)
    }

    /// Value `i` of a string column of whichever Arrow string width
    /// DataFusion chose for it (EXPLAIN's columns are not coerced the way
    /// user columns are).
    fn string_at(column: &ArrayRef, i: usize) -> String {
        let any = column.as_any();
        if let Some(a) = any.downcast_ref::<StringArray>() {
            a.value(i).to_owned()
        } else if let Some(a) = any.downcast_ref::<LargeStringArray>() {
            a.value(i).to_owned()
        } else if let Some(a) = any.downcast_ref::<StringViewArray>() {
            a.value(i).to_owned()
        } else {
            panic!("not a string column: {:?}", column.data_type());
        }
    }

    /// The logical and the physical plan DataFusion prints for `sql`.
    fn explain(st: &Supertable, sql: &str) -> (String, String) {
        let batches = st
            .reader()
            .expect("reader")
            .query_sql(&format!("EXPLAIN {sql}"))
            .expect("explain");
        let (mut logical, mut physical) = (None, None);
        for batch in &batches {
            for i in 0..batch.num_rows() {
                match string_at(batch.column(0), i).as_str() {
                    "logical_plan" => logical = Some(string_at(batch.column(1), i)),
                    "physical_plan" => physical = Some(string_at(batch.column(1), i)),
                    _ => {}
                }
            }
        }
        (
            logical.expect("a logical plan in EXPLAIN output"),
            physical.expect("a physical plan in EXPLAIN output"),
        )
    }

    /// The physical plan DataFusion prints for `sql`.
    fn explain_physical(st: &Supertable, sql: &str) -> String {
        explain(st, sql).1
    }

    /// `sql`'s `ILIKE` is answered exactly: a scan in the logical plan
    /// lists it among the filters the provider answers in full, and nothing
    /// in the physical plan evaluates it. Both halves, so the witness cannot
    /// pass because the filter vanished for some other reason.
    fn assert_answered_exactly(st: &Supertable, sql: &str) -> String {
        let (logical, physical) = explain(st, sql);
        let in_full = logical.lines().any(|line| {
            line.contains("TableScan")
                && line
                    .split_once("full_filters=")
                    .is_some_and(|(_, full)| full.contains("ILIKE"))
        });
        assert!(
            in_full,
            "{sql}: no scan answers the ILIKE in full: {logical}"
        );
        assert!(!physical.contains("ILIKE"), "{sql}: {physical}");
        physical
    }

    #[test]
    fn query_sql_scalar_predicate_runs_above_the_scan() {
        // `category = 'y'`: a scalar column, so the index cannot bound it.
        //  - DataFusion keeps a `FilterExec` above the scan and evaluates the
        //    predicate there, not as a Parquet row filter inside the scan.
        //  - the scan carries the predicate once, for statistics pruning; the
        //    provider adds no copy of its own, so never `p AND p`.
        // This test pins the plan shape and the rows.
        let st = seeded(&["x", "y", "y"], &["alpha", "beta", "gamma"]);
        let plan = explain_physical(&st, "SELECT title FROM supertable WHERE category = 'y'");
        let scan = plan
            .lines()
            .find(|l| l.contains("DataSourceExec"))
            .expect("a DataSourceExec in the physical plan");
        assert!(plan.contains("FilterExec"), "{plan}");
        // The scan prints `, predicate=<expr>` ahead of the `pruning_predicate=`
        // DataFusion derives from it.
        let predicate = scan
            .split_once(", predicate=")
            .map(|(_, rest)| rest.split(", pruning_predicate=").next().unwrap_or(rest))
            .expect("a predicate on the scan");
        assert!(
            predicate.starts_with("category@")
                && predicate.ends_with("= y")
                && !predicate.contains(" AND "),
            "{scan}"
        );
        // A `COUNT(*)` would not do here: the covered-aggregate rewrite answers
        // it from manifest value counts without a scan.
        let rows: HashSet<String> = st
            .reader()
            .expect("reader")
            .query_sql("SELECT title FROM supertable WHERE category = 'y'")
            .expect("query")
            .iter()
            .flat_map(|b| (0..b.num_rows()).map(|i| string_at(b.column(0), i)))
            .collect();
        assert_eq!(rows, HashSet::from(["beta".to_owned(), "gamma".to_owned()]));

        // Control: an index-bounded predicate keeps the `FilterExec` too; it
        // verifies the access plan's candidates.
        let bounded = explain_physical(&st, "SELECT title FROM supertable WHERE title = 'beta'");
        assert!(bounded.contains("FilterExec"), "{bounded}");
    }

    /// `extract_id_column` collects non-null Decimal128 `_id`s from single-column
    /// batches and rejects a batch that isn't exactly one column.
    #[test]
    fn extract_id_column_reads_decimal128_and_rejects_multi_column() {
        use arrow_array::ArrayRef;
        let ids: ArrayRef = Arc::new(
            Decimal128Array::from(vec![Some(1i128), Some(2), None, Some(3)])
                .with_precision_and_scale(38, 0)
                .expect("decimal"),
        );
        let schema = Arc::new(Schema::new(vec![Field::new(
            "_id",
            DataType::Decimal128(38, 0),
            true,
        )]));
        let batch = RecordBatch::try_new(schema, vec![ids]).expect("batch");
        assert_eq!(
            super::extract_id_column(&[batch]).expect("ids"),
            vec![1i128, 2, 3]
        );

        let two = RecordBatch::try_new(
            Arc::new(Schema::new(vec![
                Field::new("a", DataType::Int64, false),
                Field::new("b", DataType::Int64, false),
            ])),
            vec![
                Arc::new(Int64Array::from(vec![1])) as ArrayRef,
                Arc::new(Int64Array::from(vec![2])) as ArrayRef,
            ],
        )
        .expect("two-col batch");
        assert!(super::extract_id_column(&[two]).is_err());
    }

    #[test]
    fn query_sql_count_star_returns_zero_on_empty_supertable() {
        let st = Supertable::create(options_id_cat_title()).expect("create");
        let n = run_count(&st, "SELECT COUNT(*) FROM supertable");
        assert_eq!(n, 0);
    }

    #[test]
    fn query_sql_count_star_returns_total_doc_count() {
        let st = Supertable::create(options_id_cat_title()).expect("create");
        let mut w = st.writer().expect("writer");
        w.append(&build_cat_batch(
            0,
            &["rust", "rust", "python"],
            &["a", "b", "c"],
        ))
        .expect("append");
        w.commit().expect("commit");

        let n = run_count(&st, "SELECT COUNT(*) FROM supertable");
        assert_eq!(n, 3);
    }

    #[test]
    fn query_sql_caches_scalar_plan_but_not_search_tvf_plan() {
        let st = Supertable::create(options_id_cat_title()).expect("create");
        let mut writer = st.writer().expect("writer");
        writer
            .append(&build_cat_batch(0, &["rust"], &["searchable"]))
            .expect("append");
        writer.commit().expect("commit");
        let reader = st.reader().expect("reader");
        let scalar_sql = "SELECT COUNT(*) FROM supertable";

        reader.query_sql(scalar_sql).expect("first scalar query");
        reader.query_sql(scalar_sql).expect("cached scalar query");
        {
            let guard = reader
                .sql_logical_plan_cache()
                .lock()
                .expect("plan cache lock");
            let (_, plans) = guard.as_ref().expect("scalar plan cached");
            assert_eq!(plans.len(), 1);
            assert!(plans.contains_key(scalar_sql));
        }

        reader
            .query_sql("SELECT _id FROM bm25_search('title', 'searchable', 10)")
            .expect("search TVF query");
        reader
            .query_sql(
                "SELECT COUNT(*) FROM supertable \
                 WHERE _id IN (SELECT _id FROM bm25_search('title', 'searchable', 10))",
            )
            .expect("search TVF subquery");
        let guard = reader
            .sql_logical_plan_cache()
            .lock()
            .expect("plan cache lock");
        let (_, plans) = guard.as_ref().expect("scalar plan remains cached");
        assert_eq!(
            plans.len(),
            1,
            "search TVF plans, in a subquery too, hold readers and must not enter the inner cache"
        );
    }

    /// Regression test for the cold-reopen consumer leak. Running
    /// `query_sql` builds and caches a `SessionContext` on the
    /// `SupertableInner`, and that context registers the search TVFs.
    /// When the TVFs held a strong `Arc<SupertableReader>` (which holds
    /// the `Arc<SupertableInner>`), the chain
    /// `inner -> cached SessionContext -> TVF -> reader -> inner` formed a
    /// reference cycle that pinned the whole consumer — every fresh
    /// consumer reopen (the cold query path) leaked one, OOMing at scale.
    /// With the TVFs holding a `WeakReader`, dropping the last external
    /// handle releases the inner; a `Weak` to it must fail to upgrade.
    #[test]
    fn query_sql_session_cache_does_not_leak_consumer() {
        let weak = {
            let st = Supertable::create(options_id_cat_title()).expect("create");
            let mut w = st.writer().expect("writer");
            w.append(&build_cat_batch(0, &["rust"], &["a"]))
                .expect("append");
            w.commit().expect("commit");

            // Populate the cached SessionContext (registers the TVFs).
            assert_eq!(run_count(&st, "SELECT COUNT(*) FROM supertable"), 1);

            let weak = Arc::downgrade(st.inner());
            drop(w);
            drop(st);
            weak
        };

        assert!(
            weak.upgrade().is_none(),
            "SQL session cache leaked the consumer — the \
             inner -> SessionContext -> TVF -> reader -> inner cycle was not broken",
        );
    }

    #[test]
    fn query_sql_filter_predicate_applied_above_mem_table() {
        let st = Supertable::create(options_id_cat_title()).expect("create");
        let mut w = st.writer().expect("writer");
        w.append(&build_cat_batch(
            0,
            &["rust", "rust", "python", "rust", "go"],
            &["a", "b", "c", "d", "e"],
        ))
        .expect("append");
        w.commit().expect("commit");

        let n = run_count(
            &st,
            "SELECT COUNT(*) FROM supertable WHERE category = 'rust'",
        );
        assert_eq!(n, 3);
    }

    #[test]
    fn query_sql_range_count_uses_exact_value_frequencies() {
        let table = rating_table(&[0, 5, 9, 10, 10, 20, 99]);
        assert_eq!(
            run_count(&table, "SELECT COUNT(*) FROM supertable WHERE rating < 10"),
            3
        );
        assert_eq!(
            run_count(
                &table,
                "SELECT COUNT(*) FROM supertable WHERE rating BETWEEN 10 AND 20"
            ),
            3
        );
        assert_eq!(
            run_count(&table, "SELECT COUNT(*) FROM supertable WHERE rating > 100"),
            0
        );
    }

    /// [`Supertable::may_match`] keeps its answer for a predicate over the
    /// snapshot it read, and a commit's new snapshot answers afresh: a value
    /// the first snapshot ruled out may match once a commit adds it.
    #[test]
    fn a_kept_may_match_answer_lasts_until_the_next_commit() {
        let table = rating_table(&[0, 5, 9]);
        let past_range = col("rating").gt(lit(100_i64));
        assert!(!table.may_match(&past_range).expect("may_match"));
        let snapshot = Arc::clone(table.reader().expect("reader").manifest());
        assert_eq!(
            table.inner().may_match_answers.get(&snapshot, &past_range),
            Some(false),
            "the answer is kept for its snapshot"
        );
        assert!(!table.may_match(&past_range).expect("kept may_match"));

        let mut writer = table.writer().expect("rating writer");
        let batch = RecordBatch::try_new(
            table.schema(),
            vec![Arc::new(Int64Array::from(vec![150_i64]))],
        )
        .expect("rating batch");
        writer.append(&batch).expect("append rating");
        writer.commit().expect("commit rating");
        drop(writer);
        assert!(
            table
                .may_match(&past_range)
                .expect("may_match after commit"),
            "the new snapshot holds a rating past 100"
        );
    }

    /// [`Supertable::may_match`] keeps no copy of a large predicate, by its number of values or by
    /// the size of one, and answers it the same.
    #[test]
    fn a_large_predicate_is_answered_and_not_kept() {
        let table = rating_table(&[0, 5, 9]);
        let snapshot = Arc::clone(table.reader().expect("reader").manifest());
        let past_range = || col("rating").gt(lit(100_i64));
        let one_of = |n: i64| col("rating").in_list((0..n).map(lit).collect(), false);
        let long_text =
            cast(col("rating"), DataType::Utf8).eq(lit("x".repeat(MAX_KEPT_PREDICATE_BYTES)));
        for (predicate, kept) in [
            (past_range().and(one_of(10)), Some(false)),
            (past_range().and(one_of(10_000)), None),
            (past_range().and(long_text), None),
        ] {
            assert!(!table.may_match(&predicate).expect("may_match"));
            assert_eq!(
                table.inner().may_match_answers.get(&snapshot, &predicate),
                kept
            );
        }
    }

    /// A predicate as callers ask it, another for each `n`.
    fn word_and_range(n: usize) -> Expr {
        let word = col("category").eq(lit(format!("value {n}")));
        word.and(col("rating").gt(lit(n as i64)))
    }

    /// Keep an answer for `predicate`, the one [`MayMatchAnswers::get`] then
    /// has, and return whether one was there.
    fn ask(answers: &MayMatchAnswers, of: &Arc<ManifestSnapshot>, n: usize) -> bool {
        let predicate = word_and_range(n);
        let kept = answers.get(of, &predicate);
        if let Some(answer) = kept {
            assert_eq!(answer, n.is_multiple_of(3), "{n}");
            return true;
        }
        let bytes = kept_predicate_bytes(&predicate).expect("small");
        answers.keep(of, &predicate, n.is_multiple_of(3), bytes);
        false
    }

    fn kept_bytes(answers: &MayMatchAnswers) -> usize {
        answers.answers.get().expect("one was kept").bytes()
    }

    /// Answers asked for in turn are all found again while they fit the bytes
    /// a table keeps, by many threads too. Past them the least lately asked go.
    #[test]
    fn answers_are_kept_within_their_bytes_and_the_asked_stay() {
        const THREADS: usize = 4;
        let table = rating_table(&[0]);
        let snapshot = Arc::clone(table.reader().expect("reader").manifest());
        let answers = MayMatchAnswers::default();
        let one = KEPT_ANSWER_BYTES + kept_predicate_bytes(&word_and_range(1000)).expect("small");
        let fit = MAY_MATCH_ANSWERS_BYTES / one;
        assert!(fit > 500, "{fit} answers of {one} bytes fit");
        let in_turn = fit * 3 / 4;
        for round in 0..3 {
            let found = (0..in_turn).filter(|&n| ask(&answers, &snapshot, n));
            assert_eq!(found.count(), if round == 0 { 0 } else { in_turn });
        }
        scope(|scope| {
            for _ in 0..THREADS {
                scope.spawn(|| assert!((0..in_turn).all(|n| ask(&answers, &snapshot, n))));
            }
        });

        for n in fit..4 * fit {
            assert!(ask(&answers, &snapshot, 0), "asked for all along, at {n}");
            assert!(!ask(&answers, &snapshot, n));
        }
        assert!(!ask(&answers, &snapshot, 1), "not asked for since");

        for n in (0..200 * 7919).step_by(7919) {
            let text = "x".repeat(n % MAX_KEPT_PREDICATE_BYTES);
            let long = word_and_range(n).and(col("category").eq(lit(text)));
            if let Some(bytes) = kept_predicate_bytes(&long) {
                answers.keep(&snapshot, &long, true, bytes);
                assert_eq!(answers.get(&snapshot, &long), Some(true));
            }
            assert!(kept_bytes(&answers) <= MAY_MATCH_ANSWERS_BYTES);
        }
        assert!(kept_bytes(&answers) > MAY_MATCH_ANSWERS_BYTES / 2);
    }

    /// Two snapshots asked at once never get each other's answer.
    #[test]
    fn an_answer_is_only_its_own_snapshots() {
        const ASKS: usize = 20_000;
        let snapshots = [&[0_i64][..], &[1]].map(|ratings| {
            let table = rating_table(ratings);
            Arc::clone(table.reader().expect("reader").manifest())
        });
        let answers = MayMatchAnswers::default();
        let predicate = word_and_range(7);
        let bytes = kept_predicate_bytes(&predicate).expect("small");
        for (n, answer) in [false, true].into_iter().enumerate() {
            answers.keep(&snapshots[n], &predicate, answer, bytes);
            assert_eq!(answers.get(&snapshots[n], &predicate), Some(answer));
            assert_eq!(answers.get(&snapshots[1 - n], &predicate), None);
        }
        let hits = AtomicUsize::new(0);
        scope(|scope| {
            for (snapshot, answer) in snapshots.iter().zip([false, true]) {
                let (answers, predicate, hits) = (&answers, &predicate, &hits);
                scope.spawn(move || {
                    for _ in 0..ASKS {
                        let kept = answers.get(snapshot, predicate);
                        assert!(kept.is_none_or(|kept| kept == answer));
                        hits.fetch_add(usize::from(kept.is_some()), Ordering::Relaxed);
                        answers.keep(snapshot, predicate, answer, bytes);
                    }
                });
            }
        });
        assert!(hits.into_inner() > 0);
    }

    /// A table keeps the answers of many predicates, and gives the same ones
    /// once their memory was taken back.
    #[test]
    fn a_table_keeps_many_answers_and_works_out_a_dropped_one_again() {
        const PREDICATES: i64 = 1_000;
        let table = rating_table(&[0, PREDICATES / 2]);
        let snapshot = Arc::clone(table.reader().expect("reader").manifest());
        let above = |n: i64| col("rating").gt(lit(n));
        let expected = |n: i64| n < PREDICATES / 2;
        for _ in 0..2 {
            for n in 0..PREDICATES {
                assert_eq!(table.may_match(&above(n)).expect("may_match"), expected(n));
            }
            let kept = &table.inner().may_match_answers;
            assert!((0..PREDICATES).all(|n| kept.get(&snapshot, &above(n)) == Some(expected(n))));
            let answers = kept.answers.get().expect("kept");
            assert_eq!(Arc::weak_count(answers), 1, "the process limit counts it");
            answers.release_oldest(answers.bytes());
            assert_eq!(kept.get(&snapshot, &above(0)), None);
        }
    }

    /// A statement's literal is counted with its text, also one with metadata.
    #[test]
    fn a_statements_bytes_count_a_literal_with_metadata() {
        const TEXT_BYTES: usize = 10_000;
        let metadata = FieldMetadata::from(HashMap::from([("k".to_owned(), "v".to_owned())]));
        let text = ScalarValue::from("x".repeat(TEXT_BYTES));
        let plan = LogicalPlanBuilder::empty(true)
            .project([Expr::Literal(text, Some(metadata)).alias("t")])
            .and_then(LogicalPlanBuilder::build)
            .expect("plan");
        let tables = KeptTables {
            names: Vec::new(),
            reads_data: false,
            statistics: false,
            declared_types: false,
            describes_catalog: false,
            columns: None,
            page: false,
        };
        assert!(statement_bytes("", &tables, &plan) > TEXT_BYTES);
    }

    /// Text in any part of a predicate is counted, or the predicate not kept.
    #[test]
    fn a_kept_predicates_bytes_count_all_its_text() {
        const TEXT_BYTES: usize = 10_000;
        let text = "x".repeat(TEXT_BYTES);
        let zoned = DataType::Timestamp(TimeUnit::Millisecond, Some(text.as_str().into()));
        let bytes = |predicate: Expr| kept_predicate_bytes(&predicate);
        for predicate in [
            col("a").alias(text.as_str()).is_null(),
            Expr::Column(Column::new(Some(text.as_str()), "a")).is_null(),
            col(text.as_str()).is_null(),
            cast(col("a"), zoned.clone()).is_null(),
            try_cast(col("a"), zoned).is_null(),
            col("a").in_list(vec![lit(text.as_str()), lit("b")], false),
        ] {
            assert!(bytes(predicate.clone()) > Some(TEXT_BYTES), "{predicate}");
        }
        let values = |n: i64| col("a").in_list((0..n).map(lit).collect(), false);
        assert!(bytes(values(20)) >= bytes(values(10)).map(|b| b + 10 * size_of::<Expr>()));
        let metadata = FieldMetadata::from(HashMap::from([("k".to_owned(), text)]));
        let named = col("a").alias_with_metadata("b", Some(metadata));
        assert_eq!(bytes(named.is_null()), None);
    }

    /// Columns [`three_rows_of_many_columns`] declares beside `rating` and `category`.
    const UNNAMED_COLUMNS: usize = 50;
    /// Rows of each file in [`statements_naming_different_columns_share_a_session_after_a_delete`].
    const ROWS_PER_FILE: i64 = 40;
    /// Distinct values of that table's `word` column.
    const WORDS: i64 = 7;

    /// Three rows of `rating` and `category`, in a table of many columns.
    fn three_rows_of_many_columns() -> Supertable {
        let mut fields = vec![
            Field::new("rating", DataType::Int64, false),
            Field::new("category", DataType::LargeUtf8, false),
        ];
        fields.extend(
            (0..UNNAMED_COLUMNS).map(|i| Field::new(format!("w{i}"), DataType::Int64, true)),
        );
        let schema = Arc::new(Schema::new(fields));
        let mut columns: Vec<ArrayRef> = vec![
            Arc::new(Int64Array::from(vec![1, 2, 3])),
            Arc::new(LargeStringArray::from(vec!["x", "y", "x"])),
        ];
        columns.extend((0..UNNAMED_COLUMNS).map(|_| new_null_array(&DataType::Int64, 3)));
        let table = Supertable::create(
            SupertableOptions::new(Arc::clone(&schema), vec![], vec![]).expect("options"),
        )
        .expect("create");
        let mut writer = table.writer().expect("writer");
        writer
            .append(&RecordBatch::try_new(schema, columns).expect("batch"))
            .expect("append");
        writer.commit().expect("commit");
        table
    }

    /// A wide table is planned over the columns the expressions name and the id column, and over
    /// every column when a name is not the table's.
    #[test]
    fn a_plan_built_from_expressions_holds_only_the_columns_they_name() {
        let table = three_rows_of_many_columns();
        let reader = table.reader().expect("reader");
        let ctx = reader.sql_session_context().expect("session");
        let planned = |expr: Expr| {
            let planned = reader
                .block_on(SupertableReader::narrowed_table(
                    &ctx,
                    NamedColumns::of_exprs([&expr]),
                    &reader.sql_schemas(),
                ))
                .expect("table");
            let LogicalPlan::TableScan(scan) = planned.logical_plan().clone() else {
                panic!("not a scan");
            };
            scan.source.schema().fields().len()
        };
        // Those named, and the id column every scan keeps.
        assert_eq!(planned(col("rating").gt(lit(1_i64))), 2);
        assert_eq!(
            planned(
                col("rating")
                    .gt(lit(1_i64))
                    .and(col("category").eq(lit("x")))
            ),
            3
        );
        // A misspelt name plans over the whole table, whose columns its error lists.
        assert_eq!(planned(col("ratings").gt(lit(1_i64))), UNNAMED_COLUMNS + 3);
    }

    /// A count and an ordered page of a table on an object store are planned
    /// however often they are asked: a reader kept over the store would fetch
    /// what a walk reads, and the statement may need none of it.
    #[test]
    fn a_count_and_an_ordered_page_over_an_object_store_are_not_walked() {
        const ROWS: i64 = 100;
        let dir = TempDir::new().expect("tempdir");
        let local: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("localfs"));
        let schema = Arc::new(Schema::new(vec![Field::new("n", DataType::Int64, false)]));
        let options = |storage| {
            SupertableOptions::new(Arc::clone(&schema), vec![], vec![])
                .expect("options")
                .with_storage(storage)
        };
        let ns: ArrayRef = Arc::new(Int64Array::from_iter_values(0..ROWS));
        Supertable::create(options(Arc::clone(&local)))
            .expect("create")
            .append(&RecordBatch::try_new(Arc::clone(&schema), vec![ns]).expect("batch"))
            .expect("append");
        let odd = (col("n") % lit(2_i64)).eq(lit(1_i64));
        let walks = |storage: Arc<dyn StorageProvider>| {
            let table = Supertable::open(options(storage)).expect("open");
            let reader = table.reader().expect("reader");
            let before = COUNTS_WALKED.get();
            for _ in 0..3 {
                let counted = reader.count_where(from_ref(&odd)).expect("count");
                assert_eq!(counted, [ROWS as u64 / 2]);
            }
            let by_n = SortKey {
                column: "n".to_owned(),
                options: SortOptions::default(),
            };
            let page = reader
                .block_on(table.rows_where(&reader, &col("n").gt(lit(10_i64)), &[by_n], 5, &["n"]))
                .expect("page");
            (COUNTS_WALKED.get() - before, page.is_some())
        };
        assert_eq!(
            walks(Arc::clone(&local)),
            (2, true),
            "all but the first, which opens"
        );
        assert_eq!(walks(SlowStorage::wrap(local, Duration::ZERO)), (0, false));
    }

    /// Counts, value counts and id lookups over narrowed plans answer as over the whole table,
    /// and a name the table lacks is an error.
    #[test]
    fn narrowed_plans_count_and_resolve_the_rows_their_statements_do() {
        let table = three_rows_of_many_columns();
        let reader = table.reader().expect("reader");
        let of_x = col("rating")
            .gt(lit(1_i64))
            .and(col("category").eq(lit("x")));
        // Twice: the second call plans in the session the first one kept.
        for _ in 0..2 {
            assert_eq!(
                reader
                    .count_where(&[
                        of_x.clone(),
                        col("rating").lt(lit(3_i64)),
                        col("w7").is_null()
                    ])
                    .expect("counts"),
                vec![1, 2, 3]
            );
            assert_eq!(reader.count_where(from_ref(&of_x)).expect("count"), vec![1]);
            assert_eq!(
                reader
                    .value_counts("rating")
                    .expect("value counts")
                    .num_rows(),
                3
            );
            assert_eq!(
                reader.scan_ids_matching(of_x.clone()).expect("ids").len(),
                1
            );
        }
        // No column named: every row.
        assert_eq!(reader.count_where(&[lit(true)]).expect("count"), vec![3]);
        assert!(reader.value_counts("nope").is_err());
        // Qualified by the table's own name, a column is found; by another, it is not.
        let above_one = |column: &str| col(column).gt(lit(1_i64));
        let own = above_one(&format!("{TABLE_NAME}.rating"));
        assert_eq!(reader.count_where(from_ref(&own)).expect("count"), vec![2]);
        assert_eq!(reader.scan_ids_matching(own).expect("ids").len(), 2);
        let other = above_one("wide.rating");
        assert!(reader.count_where(from_ref(&other)).is_err());
        assert!(reader.scan_ids_matching(other).is_err());
        let error = reader
            .scan_ids_matching(col("ratings").gt(lit(1_i64)))
            .expect_err("no such column")
            .to_string();
        assert!(error.contains("w7"), "lists the table's columns: {error}");
    }

    /// `rating > ANY (SELECT floor FROM kinds WHERE kind = category)`: `category` is named inside
    /// the subquery alone.
    fn above_any_floor_of_its_kind() -> Expr {
        let schema = Arc::new(Schema::new(vec![
            Field::new("kind", DataType::Utf8View, false),
            Field::new("floor", DataType::Int64, false),
        ]));
        let rows = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(StringViewArray::from(vec!["x", "y"])),
                Arc::new(Int64Array::from(vec![2, 0])),
            ],
        )
        .expect("kinds");
        let kinds = MemTable::try_new(schema, vec![vec![rows]]).expect("mem table");
        let category = Expr::OuterReferenceColumn(
            Arc::new(Field::new("category", DataType::Utf8View, false)),
            Column::new(Some(TABLE_NAME), "category"),
        );
        let plan = LogicalPlanBuilder::scan("kinds", provider_as_source(Arc::new(kinds)), None)
            .and_then(|b| b.filter(col("kind").eq(category.clone())))
            .and_then(|b| b.project(vec![col("floor")]))
            .and_then(|b| b.build())
            .expect("subquery");
        Expr::SetComparison(SetComparison::new(
            Box::new(col("rating")),
            Subquery {
                subquery: Arc::new(plan),
                outer_ref_columns: vec![category],
                spans: Spans::new(),
            },
            Operator::Gt,
            SetQuantifier::Any,
        ))
    }

    /// The files `plan` scans.
    fn scanned_files(plan: &Arc<dyn ExecutionPlan>) -> Vec<PartitionedFile> {
        let own = plan
            .downcast_ref::<DataSourceExec>()
            .and_then(|scan| scan.data_source().downcast_ref::<FileScanConfig>())
            .into_iter()
            .flat_map(|config| &config.file_groups)
            .flat_map(|group| group.files().to_vec());
        own.chain(plan.children().into_iter().flat_map(scanned_files))
            .collect()
    }

    #[test]
    fn a_scan_reads_each_file_by_the_schema_its_reader_parsed() {
        let table = three_rows_of_many_columns();
        let reader = table.reader().expect("reader");
        let ctx = reader.sql_session_context().expect("session");
        let plan = reader
            .block_on(async move {
                ctx.table(TABLE_NAME)
                    .await?
                    .filter(col("rating").gt(lit(1_i64)))?
                    .select_columns(&["rating"])?
                    .create_physical_plan()
                    .await
            })
            .expect("plan");
        let files = scanned_files(&plan);
        assert_eq!(files.len(), 1);
        let schema = files[0].arrow_schema.as_ref().expect("the parsed schema");
        // The statement reads `rating` alone; the file holds `category` too.
        assert!(schema.field_with_name("category").is_ok(), "{schema:?}");
    }

    /// A JSON function on a path the files store typed reads the path's small column, never the
    /// documents: the scan must read such a file by a schema that lists the typed columns.
    #[test]
    fn a_typed_json_path_is_read_from_its_own_column() {
        const ROWS: i64 = 2_000;
        let schema = Arc::new(Schema::new(vec![
            Field::new("n", DataType::Int64, false),
            Field::new("doc", DataType::LargeUtf8, true),
        ]));
        let docs: Vec<String> = (0..ROWS)
            .map(|n| {
                let pad: String = (0..40)
                    .map(|i| format!("{:x}", (n * 40 + i).wrapping_mul(0x5851_F42D_4C95_7F2D)))
                    .collect();
                format!(r#"{{"f":{}.5,"pad":"{pad}"}}"#, n % 100)
            })
            .collect();
        let text_bytes: usize = docs.iter().map(String::len).sum();
        let dir = TempDir::new().expect("tempdir");
        let db = connect_with(
            dir.path().to_str().expect("utf8 path"),
            ConnectOptions::new().with_keep_between_queries(KeepBetweenQueries::Metadata),
        )
        .expect("connect");
        let table = db
            .create_table("t", Arc::clone(&schema), IndexSpec::new().json_paths("doc"))
            .expect("create");
        table
            .append(
                &RecordBatch::try_new(
                    schema,
                    vec![
                        Arc::new(Int64Array::from_iter_values(0..ROWS)),
                        Arc::new(LargeStringArray::from(docs)),
                    ],
                )
                .expect("batch"),
                None,
            )
            .expect("append");
        let (rows, stats) = with_op_stats(|| {
            db.query_sql(
                "SELECT arrow_cast(sum(json_get_float(doc, 'f')), 'Int64') AS s \
                     FROM t",
            )
            .expect("sum")
        });
        let sum: i64 = (0..ROWS).map(|n| n % 100).sum::<i64>() + ROWS / 2;
        assert_eq!(
            rows[0]
                .column(0)
                .as_any()
                .downcast_ref::<Int64Array>()
                .expect("sum")
                .value(0),
            sum
        );
        assert!(
            stats.sql_page_bytes < text_bytes as u64 / 10,
            "read {} bytes of pages, the documents hold {text_bytes}",
            stats.sql_page_bytes
        );
    }

    /// A column named as a file names its typed JSON paths, added after the
    /// file was written, is null in that file's rows: the file's typed path is
    /// not the column.
    #[test]
    fn a_column_named_like_a_typed_path_is_not_read_from_it() {
        const ROWS: usize = 2_000;
        let schema = Arc::new(Schema::new(vec![Field::new(
            "doc",
            DataType::LargeUtf8,
            true,
        )]));
        let docs = LargeStringArray::from_iter_values(
            (0..ROWS).map(|n| format!(r#"{{"f":{n},"pad":"{}"}}"#, "x".repeat(400))),
        );
        let dir = TempDir::new().expect("tempdir");
        let path = dir.path().to_str().expect("utf8 path");
        let db = connect(path).expect("connect");
        db.create_table("t", Arc::clone(&schema), IndexSpec::new().json_paths("doc"))
            .expect("create")
            .append(
                &RecordBatch::try_new(schema, vec![Arc::new(docs)]).expect("batch"),
                None,
            )
            .expect("append");
        let added = FieldPatch::named(format!("{LEAF_PREFIX}0")).with_type(DataType::Int64);
        db.apply_schema("t", &SchemaPatch::new(vec![added]), None)
            .expect("add the column");
        // One connection saw the table before the change, the other only after.
        for db in [db, connect(path).expect("connect")] {
            let sql = format!(
                "SELECT COUNT(\"{LEAF_PREFIX}0\") AS held, SUM(json_get_int(doc, 'f')) AS s FROM t"
            );
            let rows = db.query_sql(&sql).expect("counts");
            let value = |at: usize| rows[0].column(at).as_primitive::<Int64Type>().value(0);
            assert_eq!(value(0), 0, "the column holds no value in the file");
            assert_eq!(value(1), (0..ROWS as i64).sum::<i64>());
        }
    }

    /// A correlated `ANY` subquery, which plans over every column, counts and resolves the rows
    /// its statement finds.
    #[test]
    fn a_correlated_any_subquery_counts_and_resolves() {
        let table = three_rows_of_many_columns();
        let reader = table.reader().expect("reader");
        let expr = above_any_floor_of_its_kind();
        // What the plan over every column finds.
        let ctx = reader.sql_session_context().expect("session");
        let wide = expr.clone();
        let rows: usize = reader
            .block_on(async move {
                ctx.table(TABLE_NAME)
                    .await?
                    .filter(wide)?
                    .select_columns(&["_id"])?
                    .collect()
                    .await
            })
            .expect("the whole table's plan answers")
            .iter()
            .map(RecordBatch::num_rows)
            .sum();
        assert_eq!(rows, 2);
        assert_eq!(
            reader.count_where(from_ref(&expr)).expect("count"),
            vec![rows as u64]
        );
        assert_eq!(reader.scan_ids_matching(expr).expect("ids").len(), rows);
    }

    /// Statements over different columns, run at once, share the session's opened files and each
    /// count only their own live rows.
    #[test]
    fn statements_naming_different_columns_share_a_session_after_a_delete() {
        let dir = TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("storage"));
        let mut fields = vec![
            Field::new("n", DataType::Int64, false),
            Field::new("word", DataType::LargeUtf8, false),
        ];
        fields.extend(
            (0..UNNAMED_COLUMNS).map(|i| Field::new(format!("w{i}"), DataType::Int64, true)),
        );
        let schema = Arc::new(Schema::new(fields));
        let table = Supertable::create(
            SupertableOptions::new(Arc::clone(&schema), vec![], vec![])
                .expect("options")
                .with_storage(storage),
        )
        .expect("create");
        for file in 0..3 {
            let ns: Vec<i64> = (file * ROWS_PER_FILE..(file + 1) * ROWS_PER_FILE).collect();
            let mut columns: Vec<ArrayRef> = vec![
                Arc::new(Int64Array::from(ns.clone())),
                Arc::new(LargeStringArray::from_iter_values(
                    ns.iter().map(|n| format!("v{}", n % WORDS)),
                )),
            ];
            columns.extend((0..UNNAMED_COLUMNS).map(|i| {
                Arc::new(Int64Array::from_iter(
                    ns.iter().map(|n| (n % 3 == 0).then_some(n + i as i64)),
                )) as ArrayRef
            }));
            table
                .append(&RecordBatch::try_new(Arc::clone(&schema), columns).expect("batch"))
                .expect("append");
        }
        // Deletes n = 0, 30, 60 and 90: found by a column no later statement names.
        let deleted = table
            .delete((col("w5") % lit(30_i64)).eq(lit(5_i64)))
            .expect("delete");
        assert_eq!(deleted.matched, 4);
        let reader = Arc::new(table.reader().expect("reader"));
        let live: Vec<i64> = (0..3 * ROWS_PER_FILE).filter(|n| n % 30 != 0).collect();
        let held = |keep: &dyn Fn(i64) -> bool| live.iter().filter(|&&n| keep(n)).count();
        let asks: Vec<(Expr, usize)> = vec![
            (
                (col("n") % lit(2_i64)).eq(lit(1_i64)),
                held(&|n| n % 2 == 1),
            ),
            (col("word").like(lit("%3")), held(&|n| n % WORDS == 3)),
            (
                (col("w9") % lit(2_i64)).eq(lit(0_i64)),
                held(&|n| n % 3 == 0 && (n + 9) % 2 == 0),
            ),
            (
                (col("w40") + col("n")).gt(lit(100_i64)),
                held(&|n| n % 3 == 0 && 2 * n + 40 > 100),
            ),
        ];
        let threads: Vec<_> = asks
            .into_iter()
            .map(|(ask, expected)| {
                let reader = Arc::clone(&reader);
                spawn(move || {
                    for _ in 0..5 {
                        assert_eq!(
                            reader.count_where(from_ref(&ask)).expect("count"),
                            vec![expected as u64],
                            "{ask}"
                        );
                        assert_eq!(
                            reader.scan_ids_matching(ask.clone()).expect("ids").len(),
                            expected,
                            "{ask}"
                        );
                    }
                })
            })
            .collect();
        for thread in threads {
            thread.join().expect("statement thread");
        }

        // Statistics can't count the values of a file with deletes, so a statement does.
        let schema = value_count_schema(&Field::new("word", DataType::LargeUtf8, false))
            .expect("value count schema");
        assert!(
            reader
                .value_counts_from_stats("word", &schema)
                .expect("statistics")
                .is_none()
        );
        let counts = reader.value_counts("word").expect("value counts");
        let mut counts: Vec<(String, i64)> = (0..counts.num_rows())
            .map(|row| {
                (
                    array_value_to_string(counts.column(0), row).expect("word"),
                    counts.column(1).as_primitive::<Int64Type>().value(row),
                )
            })
            .collect();
        counts.sort();
        let expected: Vec<(String, i64)> = (0..WORDS)
            .map(|word| (format!("v{word}"), held(&|n| n % WORDS == word) as i64))
            .collect();
        assert_eq!(counts, expected);
    }

    #[test]
    fn may_match_is_false_only_where_the_statement_returns_no_row() {
        // Each answer is checked against its statement: `false` only when the
        // statement counts no row, so a caller that skips those statements
        // loses nothing. The statistics rule out a value past the column's
        // range, an `IN` list none of whose values it holds, and a conjunction
        // one side of which is out of range; an `Int32` literal is coerced to
        // the column's `Int64`, as a WHERE's is. A predicate they cannot test
        // stays possible even when no row holds it.
        let table = rating_table(&[0, 5, 9, 10, 20, 99]);
        let reader = table.reader().expect("reader");
        for (predicate, filter, may) in [
            (col("rating").gt(lit(100_i64)), "rating > 100", false),
            (col("rating").gt(lit(100_i32)), "rating > 100", false),
            (col("rating").gt_eq(lit(99_i64)), "rating >= 99", true),
            (
                col("rating").in_list(vec![lit(200_i64), lit(300_i64)], false),
                "rating IN (200, 300)",
                false,
            ),
            (
                col("rating")
                    .eq(lit(10_i64))
                    .and(col("rating").gt(lit(500_i64))),
                "rating = 10 AND rating > 500",
                false,
            ),
            (
                (col("rating") % lit(11_i64)).eq(lit(7_i64)),
                "rating % 11 = 7",
                true,
            ),
        ] {
            let rows = run_count(
                &table,
                &format!("SELECT COUNT(*) FROM supertable WHERE {filter}"),
            );
            assert_eq!(
                reader.may_match(&predicate).expect("may_match"),
                may,
                "{filter}"
            );
            assert!(may || rows == 0, "{filter} ruled out over {rows} rows");
        }
    }

    #[test]
    fn query_sql_range_count_falls_back_above_value_count_cap() {
        let ratings: Vec<i64> = (0..HIGH_CARDINALITY_ROWS)
            .map(|value| value as i64)
            .collect();
        let table = rating_table(&ratings);
        assert_eq!(
            run_count(&table, "SELECT COUNT(*) FROM supertable WHERE rating < 10"),
            10
        );
    }

    #[test]
    fn query_sql_group_by_over_budget_is_refused() {
        // The reader path (second production ctx site) is gated too: a 0-byte
        // gate refuses an aggregate that cannot fold from exact manifest
        // value counts and surfaces as QueryError::OverBudget. High
        // cardinality keeps the count-fold fast path out of play: a
        // low-cardinality batch would fold COUNT DISTINCT from the
        // manifest's exact value counts and never hit the gate.
        let categories: Vec<String> = (0..HIGH_CARDINALITY_ROWS)
            .map(|value| format!("category-{value}"))
            .collect();
        let category_refs: Vec<&str> = categories.iter().map(String::as_str).collect();
        let titles = vec!["title"; HIGH_CARDINALITY_ROWS];
        let (_dir, st) =
            zero_gate_reader_after_ingest(&build_cat_batch(0, &category_refs, &titles));

        let err = st
            .reader()
            .expect("reader")
            .query_sql("SELECT category, COUNT(*) FROM supertable GROUP BY category")
            .expect_err("0-byte gate refuses the aggregate");

        assert!(
            matches!(InfinoError::from(err), InfinoError::OverBudget(_)),
            "the budget refusal survives the SQL path"
        );
    }

    #[test]
    fn query_sql_exact_ilike_over_budget_is_refused() {
        // The exact path charges its term values, postings and bitsets to the
        // connection budget while the plan is built, so its refusal comes out
        // of planning, and it is a budget refusal there too, not a plan error.
        let (_dir, st) =
            zero_gate_reader_after_ingest(&build_cat_batch(0, &["x", "y"], &["BBC News", "other"]));
        let err = st
            .reader()
            .expect("reader")
            .query_sql("SELECT title FROM supertable WHERE title ILIKE '%bbc%'")
            .expect_err("a 0-byte gate refuses the exact path");
        let err = InfinoError::from(err);
        assert!(
            matches!(&err, InfinoError::OverBudget(msg) if msg.contains("exact ILIKE")),
            "got {err:?}"
        );
    }

    #[test]
    fn query_sql_lower_like_over_budget_checks_the_text() {
        let (_dir, st) =
            zero_gate_reader_after_ingest(&build_cat_batch(0, &["x", "y"], &["BBC News", "other"]));
        let rows = st
            .reader()
            .expect("reader")
            .query_sql("SELECT title FROM supertable WHERE lower(title) LIKE '%bbc%'")
            .expect("a 0-byte gate leaves the streamed check");
        assert_eq!(title_set(&rows), HashSet::from(["BBC News".to_owned()]));
    }

    #[test]
    fn query_sql_sort_over_budget_is_refused() {
        // The external sort wraps the pool's refusal in context of its own;
        // the reader path still reports it as OverBudget, not as an execute
        // error.
        let categories: Vec<String> = (0..HIGH_CARDINALITY_ROWS)
            .map(|value| format!("category-{value}"))
            .collect();
        let category_refs: Vec<&str> = categories.iter().map(String::as_str).collect();
        let titles = vec!["title"; HIGH_CARDINALITY_ROWS];
        let (_dir, st) =
            zero_gate_reader_after_ingest(&build_cat_batch(0, &category_refs, &titles));

        let err = st
            .reader()
            .expect("reader")
            .query_sql("SELECT category FROM supertable ORDER BY category")
            .expect_err("0-byte gate refuses the sort");

        let err = InfinoError::from(err);
        assert!(matches!(err, InfinoError::OverBudget(_)), "got {err:?}");
    }

    #[test]
    fn query_sql_streaming_scan_is_not_refused_under_a_zero_gate() {
        // A projection streams (no buffering), so it runs even at a 0-byte gate:
        // the budget bounds sort/aggregate/join, not scans.
        let (_dir, st) =
            zero_gate_reader_after_ingest(&build_cat_batch(0, &["rust", "python"], &["a", "b"]));

        let rows: usize = st
            .reader()
            .expect("reader")
            .query_sql("SELECT title FROM supertable")
            .expect("a streaming scan is not gated")
            .iter()
            .map(|b| b.num_rows())
            .sum();

        assert_eq!(rows, 2);
    }

    #[test]
    fn query_sql_group_by_returns_correct_per_category_counts() {
        let st = Supertable::create(options_id_cat_title()).expect("create");
        let mut w = st.writer().expect("writer");
        w.append(&build_cat_batch(
            0,
            &["rust", "rust", "python", "rust", "python", "go"],
            &["a", "b", "c", "d", "e", "f"],
        ))
        .expect("append");
        w.commit().expect("commit");

        let batches = st
            .reader()
            .expect("reader")
            .query_sql(
                "SELECT category, COUNT(*) AS n FROM supertable \
                 GROUP BY category ORDER BY category",
            )
            .expect("group-by query");
        assert_eq!(batches.len(), 1);

        let cat_col = batches[0].column(0);
        let counts = batches[0]
            .column(1)
            .as_any()
            .downcast_ref::<Int64Array>()
            .expect("count is Int64");
        // DataFusion may materialize the GROUP BY key as Utf8,
        // LargeUtf8, or StringView depending on hash-aggregate
        // type promotion; `string_at` accepts all three.
        let mut got: Vec<(String, i64)> = (0..cat_col.len())
            .map(|i| (string_at(cat_col, i), counts.value(i)))
            .collect();
        got.sort();
        assert_eq!(
            got,
            vec![
                ("go".to_string(), 1),
                ("python".to_string(), 2),
                ("rust".to_string(), 3),
            ]
        );
    }

    // ---- Utf8View scan ----------------------------------------------------

    /// The scan runs strings as `Utf8View`, but `expand_views_at_output` coerces
    /// them to `LargeUtf8` at the plan output, so no view leaks to a caller: a
    /// GROUP BY key on a `LargeUtf8` column comes back `LargeUtf8`, not a view.
    #[test]
    fn query_sql_string_group_by_key_is_large_utf8_not_view() {
        let st = seeded(&["rust", "go", "rust"], &["a", "b", "c"]);

        let batches = st
            .reader()
            .expect("reader")
            .query_sql("SELECT category FROM supertable GROUP BY category")
            .expect("group-by");
        let col = batches[0].column(0);
        assert_eq!(
            col.data_type(),
            &DataType::LargeUtf8,
            "public result must be LargeUtf8, not Utf8View"
        );
        assert!(
            col.as_any().downcast_ref::<LargeStringArray>().is_some(),
            "category should downcast to LargeStringArray"
        );
        assert!(
            col.as_any().downcast_ref::<StringViewArray>().is_none(),
            "Utf8View must not leak to the caller"
        );
    }

    /// A projected + `ORDER BY` string column returns `LargeUtf8` and the
    /// values are correctly sorted (the view compare ran during the sort).
    #[test]
    fn query_sql_ordered_string_projection_is_large_utf8_and_sorted() {
        let st = seeded(&["rust", "go", "python"], &["a", "b", "c"]);
        let batches = st
            .reader()
            .expect("reader")
            .query_sql("SELECT category FROM supertable ORDER BY category")
            .expect("order-by");
        let col = batches[0]
            .column(0)
            .as_any()
            .downcast_ref::<LargeStringArray>()
            .expect("category is LargeUtf8");
        let got: Vec<&str> = (0..col.len()).map(|i| col.value(i)).collect();
        assert_eq!(got, vec!["go", "python", "rust"]);
    }

    /// Grouped `MIN(string)` aggregates on the view and returns `LargeUtf8`,
    /// with correct per-group minima.
    #[test]
    fn query_sql_grouped_min_string_is_large_utf8() {
        let st = seeded(&["rust", "rust", "go", "go"], &["b", "a", "d", "c"]);
        let batches = st
            .reader()
            .expect("reader")
            .query_sql(
                "SELECT category, MIN(title) AS m FROM supertable \
                 GROUP BY category ORDER BY category",
            )
            .expect("grouped min");
        let cat = batches[0]
            .column(0)
            .as_any()
            .downcast_ref::<LargeStringArray>()
            .expect("category is LargeUtf8");
        let m = batches[0]
            .column(1)
            .as_any()
            .downcast_ref::<LargeStringArray>()
            .expect("MIN(title) is LargeUtf8");
        let got: Vec<(&str, &str)> = (0..cat.len()).map(|i| (cat.value(i), m.value(i))).collect();
        assert_eq!(got, vec![("go", "c"), ("rust", "a")]);
    }

    /// Ungrouped `MIN(string)` over a viewed column. On its own this trips a
    /// DataFusion `ProjectionPushdown` schema mismatch (`Utf8View` vs
    /// `LargeUtf8`); `expand_views_at_output` (set in `budgeted_session_context`)
    /// coerces the view at the plan output and sidesteps it. Returns `LargeUtf8`.
    #[test]
    fn query_sql_ungrouped_min_string() {
        let st = seeded(&["rust", "go", "python"], &["a", "b", "c"]);
        let batches = st
            .reader()
            .expect("reader")
            .query_sql("SELECT MIN(category) AS m FROM supertable")
            .expect("ungrouped min");
        let col = batches[0]
            .column(0)
            .as_any()
            .downcast_ref::<LargeStringArray>()
            .expect("MIN(string) is LargeUtf8");
        assert_eq!(col.value(0), "go");
    }

    /// Unit: `build_sql_schemas` views the scan schema (non-FTS strings ->
    /// `Utf8View`, FTS kept) and keeps the plain `scalar`. The walk done once
    /// per table.
    #[test]
    fn build_sql_schemas_views_scan_and_keeps_scalar() {
        let s = build_sql_schemas(&ManifestSnapshot::empty(Arc::new(options_id_cat_title())));
        // scan: `category` (non-FTS string) viewed; `title` (FTS) kept.
        assert_eq!(
            s.scan()
                .field_with_name("category")
                .expect("category")
                .data_type(),
            &DataType::Utf8View,
        );
        assert_eq!(
            s.scan()
                .field_with_name("title")
                .expect("title")
                .data_type(),
            &DataType::LargeUtf8,
            "FTS column stays LargeUtf8 in the scan schema",
        );
        // scalar: no viewing.
        assert_eq!(
            s.scalar()
                .field_with_name("category")
                .expect("category")
                .data_type(),
            &DataType::LargeUtf8,
        );
    }

    /// The per-table schemas are built once and memoized on the handle, not
    /// rebuilt per query (the whole point of the cache for wide tables).
    #[test]
    fn sql_schemas_is_memoized_across_calls() {
        let st = Supertable::create(options_id_cat_title()).expect("create");
        let a = st.reader().expect("reader").sql_schemas();
        let b = st.reader().expect("reader").sql_schemas();
        assert!(
            Arc::ptr_eq(&a, &b),
            "sql_schemas must be cached (same Arc), not recomputed per call",
        );
    }

    /// Each scan column's cached index is the one `Schema::index_of` finds,
    /// and a name the scan does not hold has none.
    #[test]
    fn scan_column_finds_each_column_as_index_of_does() {
        let st = Supertable::create(options_id_cat_title()).expect("create");
        let schemas = st.reader().expect("reader").sql_schemas();
        let scan = schemas.scan();
        assert!(!scan.fields().is_empty());
        for field in scan.fields() {
            assert_eq!(
                schemas.scan_column(field.name()),
                scan.index_of(field.name()).ok(),
                "{}",
                field.name()
            );
        }
        assert_eq!(schemas.scan_column("no_such_column"), None);
    }

    /// A NULL string value survives the view scan + output coercion.
    #[test]
    fn query_sql_null_string_survives() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("category", DataType::LargeUtf8, true), // nullable, so we can plant a NULL
            Field::new("title", DataType::LargeUtf8, false),
        ]));
        let pool = Arc::new(
            rayon::ThreadPoolBuilder::new()
                .num_threads(1)
                .build()
                .expect("rayon pool"),
        );
        let opts =
            SupertableOptions::new(Arc::clone(&schema), vec![FtsConfig::new("title")], vec![])
                .expect("valid options")
                .with_writer_pool(pool);

        let st = Supertable::create(opts).expect("create");
        let mut w = st.writer().expect("writer");
        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(LargeStringArray::from(vec![Some("rust"), None, Some("go")])),
                Arc::new(LargeStringArray::from(vec!["a", "b", "c"])),
            ],
        )
        .expect("batch");
        w.append(&batch).expect("append");
        w.commit().expect("commit");

        let batches = st
            .reader()
            .expect("reader")
            .query_sql("SELECT category FROM supertable")
            .expect("select");
        let col = batches[0]
            .column(0)
            .as_any()
            .downcast_ref::<LargeStringArray>()
            .expect("category is LargeUtf8");
        assert_eq!(col.null_count(), 1, "the NULL survives the view + coercion");
    }

    /// A column the user declared `Utf8View` comes back `LargeUtf8`: the view
    /// is an internal scan type, and `expand_views_at_output` coerces every
    /// view to `LargeUtf8` at the plan output, so SQL results never expose one.
    #[test]
    fn query_sql_declared_utf8view_column_returns_large_utf8() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("category", DataType::Utf8View, false), // user declares a view
            Field::new("title", DataType::LargeUtf8, false),   // FTS column must be LargeUtf8
        ]));
        let pool = Arc::new(
            rayon::ThreadPoolBuilder::new()
                .num_threads(1)
                .build()
                .expect("rayon pool"),
        );
        let opts =
            SupertableOptions::new(Arc::clone(&schema), vec![FtsConfig::new("title")], vec![])
                .expect("valid options")
                .with_writer_pool(pool);

        let st = Supertable::create(opts).expect("create");
        let mut w = st.writer().expect("writer");
        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(StringViewArray::from(vec!["rust", "go", "rust"])),
                Arc::new(LargeStringArray::from(vec!["a", "b", "c"])),
            ],
        )
        .expect("batch");
        w.append(&batch).expect("append");
        w.commit().expect("commit");

        let batches = st
            .reader()
            .expect("reader")
            .query_sql("SELECT category FROM supertable GROUP BY category")
            .expect("group-by");
        assert_eq!(
            batches[0].column(0).data_type(),
            &DataType::LargeUtf8,
            "views are internal; SQL results expose LargeUtf8, not Utf8View"
        );
    }

    /// Alias on a viewed string column: the aliased output name has no declared
    /// type, so it defaults to `LargeUtf8`; values stay correct.
    #[test]
    fn query_sql_aliased_string_column_is_large_utf8() {
        let st = seeded(&["rust", "go", "rust"], &["a", "b", "c"]);

        let batches = st
            .reader()
            .expect("reader")
            .query_sql("SELECT category AS c FROM supertable GROUP BY c ORDER BY c")
            .expect("alias");
        let col = batches[0]
            .column(0)
            .as_any()
            .downcast_ref::<LargeStringArray>()
            .expect("aliased column is LargeUtf8");
        let got: Vec<&str> = (0..col.len()).map(|i| col.value(i)).collect();
        assert_eq!(got, vec!["go", "rust"]);
    }

    /// String column projected through a CTE: the name survives, so it is
    /// returned as `LargeUtf8`.
    #[test]
    fn query_sql_cte_string_column_is_declared_type() {
        let st = seeded(&["rust", "go", "rust"], &["a", "b", "c"]);

        let batches = st
            .reader()
            .expect("reader")
            .query_sql(
                "WITH t AS (SELECT category FROM supertable) \
                 SELECT category FROM t GROUP BY category ORDER BY category",
            )
            .expect("cte");
        let col = batches[0]
            .column(0)
            .as_any()
            .downcast_ref::<LargeStringArray>()
            .expect("CTE column is LargeUtf8");
        let got: Vec<&str> = (0..col.len()).map(|i| col.value(i)).collect();
        assert_eq!(got, vec!["go", "rust"]);
    }

    /// String column projected through a FROM-subquery.
    #[test]
    fn query_sql_subquery_string_column_is_declared_type() {
        let st = seeded(&["rust", "go", "rust"], &["a", "b", "c"]);

        let batches = st
            .reader()
            .expect("reader")
            .query_sql(
                "SELECT category FROM (SELECT category FROM supertable) sub \
                 GROUP BY category ORDER BY category",
            )
            .expect("subquery");
        let col = batches[0]
            .column(0)
            .as_any()
            .downcast_ref::<LargeStringArray>()
            .expect("subquery column is LargeUtf8");
        let got: Vec<&str> = (0..col.len()).map(|i| col.value(i)).collect();
        assert_eq!(got, vec!["go", "rust"]);
    }

    /// No data loss through the view + coercion for values that stress
    /// `Utf8View`'s layout: strings past the 12-byte inline limit (stored
    /// out-of-line), values sharing a 4-byte prefix (the view compares the
    /// prefix first, so it must fall through to the full bytes and keep them
    /// distinct), an empty string, and multi-byte unicode. GROUP BY exercises
    /// both the comparison (distinct groups) and the coercion (exact values).
    #[test]
    fn query_sql_string_values_survive_view_and_coercion() {
        let vals = [
            "",                        // empty
            "short",                   // inline (<= 12 bytes)
            "sixteen_byte_val",        // 16 bytes, out-of-line
            "prefabricated_alpha",     // shares "pref" 4-byte prefix ...
            "prefabricated_omega",     // ... differs later, must stay distinct
            "café_ünïcode_日本語_str", // multi-byte unicode, out-of-line
            "sixteen_byte_val",        // duplicate: must fold to one group
        ];
        let titles: Vec<&str> = (0..vals.len()).map(|_| "t").collect();
        let st = seeded(&vals, &titles);
        let batches = st
            .reader()
            .expect("reader")
            .query_sql("SELECT category FROM supertable GROUP BY category ORDER BY category")
            .expect("group-by over layout-stressing values");
        let col = batches[0]
            .column(0)
            .as_any()
            .downcast_ref::<LargeStringArray>()
            .expect("category is LargeUtf8");
        let mut got: Vec<&str> = (0..col.len()).map(|i| col.value(i)).collect();
        got.sort_unstable();

        // Every distinct value survives byte-for-byte; the duplicate folds to
        // one; the prefix-sharing pair stays as two.
        let mut want: Vec<&str> = vec![
            "",
            "café_ünïcode_日本語_str",
            "prefabricated_alpha",
            "prefabricated_omega",
            "short",
            "sixteen_byte_val",
        ];
        want.sort_unstable();
        assert_eq!(got, want);
    }

    /// `SELECT DISTINCT` on a viewed string column: dedup compares on the view,
    /// result comes back `LargeUtf8`.
    #[test]
    fn query_sql_distinct_string_is_declared_type() {
        let st = seeded(&["rust", "go", "rust"], &["a", "b", "c"]);

        let batches = st
            .reader()
            .expect("reader")
            .query_sql("SELECT DISTINCT category FROM supertable ORDER BY category")
            .expect("distinct");
        let col = batches[0]
            .column(0)
            .as_any()
            .downcast_ref::<LargeStringArray>()
            .expect("distinct column is LargeUtf8");
        let got: Vec<&str> = (0..col.len()).map(|i| col.value(i)).collect();
        assert_eq!(got, vec!["go", "rust"]);
    }

    /// Self-join whose join key is a viewed string column: the equality runs on
    /// `Utf8View`, and the projected key comes back `LargeUtf8`.
    #[test]
    fn query_sql_self_join_on_string_key() {
        let st = seeded(&["rust", "go", "rust"], &["a", "b", "c"]);

        let batches = st
            .reader()
            .expect("reader")
            .query_sql(
                "SELECT a.category AS cat FROM supertable a \
                 JOIN supertable b ON a.category = b.category \
                 GROUP BY a.category ORDER BY a.category",
            )
            .expect("self-join on string key");
        let col = batches[0]
            .column(0)
            .as_any()
            .downcast_ref::<LargeStringArray>()
            .expect("join key projects as LargeUtf8");
        let got: Vec<&str> = (0..col.len()).map(|i| col.value(i)).collect();
        assert_eq!(got, vec!["go", "rust"]);
    }

    #[test]
    fn query_sql_group_by_with_nulls_falls_back_and_keeps_null_group() {
        let schema = Arc::new(Schema::new(vec![Field::new(
            "category",
            DataType::LargeUtf8,
            true,
        )]));
        let options = SupertableOptions::new(schema.clone(), vec![], vec![])
            .expect("nullable category options");
        let table = Supertable::create(options).expect("create");
        let mut writer = table.writer().expect("writer");
        let categories = LargeStringArray::from(vec![Some("rust"), None, Some("rust")]);
        let batch = RecordBatch::try_new(schema, vec![Arc::new(categories)]).expect("batch");
        writer.append(&batch).expect("append");
        writer.commit().expect("commit");

        let batches = table
            .reader()
            .expect("reader")
            .query_sql(
                "SELECT category, COUNT(*) AS n FROM supertable \
                 GROUP BY category ORDER BY category NULLS FIRST",
            )
            .expect("group by nullable category");
        let categories = batches[0]
            .column(0)
            .as_any()
            .downcast_ref::<LargeStringArray>()
            .expect("large utf8 category");
        let counts = batches[0]
            .column(1)
            .as_any()
            .downcast_ref::<Int64Array>()
            .expect("int64 count");
        assert!(categories.is_null(0));
        assert_eq!(counts.value(0), 1);
        assert_eq!(categories.value(1), "rust");
        assert_eq!(counts.value(1), 2);
    }

    #[test]
    fn query_sql_scans_across_multiple_superfiles() {
        // Three commits → three superfiles. SQL must aggregate across
        // all of them.
        let st = Supertable::create(options_id_cat_title()).expect("create");
        let mut w = st.writer().expect("writer");
        w.append(&build_cat_batch(0, &["rust", "rust"], &["a", "b"]))
            .expect("a1");
        w.commit().expect("c1");
        w.append(&build_cat_batch(10, &["python"], &["c"]))
            .expect("a2");
        w.commit().expect("c2");
        w.append(&build_cat_batch(20, &["rust", "go"], &["d", "e"]))
            .expect("a3");
        w.commit().expect("c3");

        assert_eq!(st.reader().expect("reader").n_superfiles(), 3);

        let n_total = run_count(&st, "SELECT COUNT(*) FROM supertable");
        assert_eq!(n_total, 5);

        let n_rust = run_count(
            &st,
            "SELECT COUNT(*) FROM supertable WHERE category = 'rust'",
        );
        assert_eq!(n_rust, 3);
    }

    #[test]
    fn query_sql_equality_on_fts_column_across_superfiles_is_correct() {
        // Equality on the FTS-indexed `title` column drives the new
        // term-bloom prune leaf (plus the scalar min/max leaf). The two
        // superfiles whose bloom lacks "bravo" may be pruned, but the
        // result must still be exactly the one matching row — proving
        // the bloom prune never drops a match.
        let st = Supertable::create(options_id_cat_title()).expect("create");
        let mut w = st.writer().expect("writer");
        w.append(&build_cat_batch(0, &["x"], &["alpha"]))
            .expect("a1");
        w.commit().expect("c1");
        w.append(&build_cat_batch(10, &["y"], &["bravo"]))
            .expect("a2");
        w.commit().expect("c2");
        w.append(&build_cat_batch(20, &["z"], &["charlie"]))
            .expect("a3");
        w.commit().expect("c3");
        assert_eq!(st.reader().expect("reader").n_superfiles(), 3);

        assert_eq!(
            run_count(&st, "SELECT COUNT(*) FROM supertable WHERE title = 'bravo'"),
            1
        );
        assert_eq!(
            run_count(
                &st,
                "SELECT COUNT(*) FROM supertable WHERE title = 'nonexistent'"
            ),
            0
        );
    }

    #[test]
    fn query_sql_multiword_equality_on_fts_column_is_correct() {
        // Multi-word literal: the equality lowers to a `TermPresence`
        // leaf over {rust, async, runtime} (AND). The second superfile's
        // bloom lacks those tokens and is pruned, yet results are exact
        // — DataFusion's FilterExec re-applies the full string equality.
        let st = Supertable::create(options_id_cat_title()).expect("create");
        let mut w = st.writer().expect("writer");
        w.append(&build_cat_batch(0, &["lang"], &["rust async runtime"]))
            .expect("a1");
        w.commit().expect("c1");
        w.append(&build_cat_batch(10, &["lang"], &["python data science"]))
            .expect("a2");
        w.commit().expect("c2");
        assert_eq!(st.reader().expect("reader").n_superfiles(), 2);

        assert_eq!(
            run_count(
                &st,
                "SELECT COUNT(*) FROM supertable WHERE title = 'rust async runtime'"
            ),
            1
        );
        // Tokens present in superfile 1, but no row equals this exact
        // string — the prune is an optimization, correctness holds.
        assert_eq!(
            run_count(
                &st,
                "SELECT COUNT(*) FROM supertable WHERE title = 'rust async'"
            ),
            0
        );
    }

    #[test]
    fn query_sql_fts_equality_superset_is_narrowed_to_exact_match() {
        // Index-driven row selection: the candidate plan resolves
        // `WHERE title = 'rust async'` to the term-AND posting set, which
        // within one superfile is a *superset* — both rows below contain
        // {rust, async}. The FilterExec above the scan must narrow that
        // candidate superset to the single exact-equality row, proving
        // the row-level prune never over-returns.
        let st = Supertable::create(options_id_cat_title()).expect("create");
        let mut w = st.writer().expect("writer");
        w.append(&build_cat_batch(
            0,
            &["x", "y"],
            &["rust async", "rust async runtime"],
        ))
        .expect("append");
        w.commit().expect("commit");

        assert_eq!(
            run_count(
                &st,
                "SELECT COUNT(*) FROM supertable WHERE title = 'rust async'",
            ),
            1,
        );
        let batches = st
            .reader()
            .expect("reader")
            .query_sql("SELECT title FROM supertable WHERE title = 'rust async'")
            .expect("query");
        let total: usize = batches.iter().map(|b| b.num_rows()).sum();
        assert_eq!(total, 1);
    }

    #[test]
    fn query_sql_fts_or_and_in_are_exact() {
        // OR of two FTS equalities, AND with a non-FTS conjunct, and IN —
        // all index-bounded except where a branch is un-boundable, and
        // all verified exact by FilterExec.
        let st = Supertable::create(options_id_cat_title()).expect("create");
        let mut w = st.writer().expect("writer");
        w.append(&build_cat_batch(
            0,
            &["rust", "python", "rust", "go"],
            &["alpha", "beta", "gamma", "delta"],
        ))
        .expect("append");
        w.commit().expect("commit");

        // OR of two FTS equalities → union, exact.
        assert_eq!(
            run_count(
                &st,
                "SELECT COUNT(*) FROM supertable WHERE title = 'alpha' OR title = 'beta'",
            ),
            2,
        );
        // AND with a non-FTS conjunct: FTS branch bounds candidates, the
        // category check is verified in pass 2.
        assert_eq!(
            run_count(
                &st,
                "SELECT COUNT(*) FROM supertable \
                 WHERE title = 'alpha' AND category = 'rust'",
            ),
            1,
        );
        assert_eq!(
            run_count(
                &st,
                "SELECT COUNT(*) FROM supertable \
                 WHERE title = 'alpha' AND category = 'python'",
            ),
            0,
        );
        // IN on the FTS column → OR of equalities.
        assert_eq!(
            run_count(
                &st,
                "SELECT COUNT(*) FROM supertable WHERE title IN ('alpha', 'delta', 'zzz')",
            ),
            2,
        );
    }

    #[test]
    fn query_sql_like_matches_a_brute_force_oracle_with_and_without_a_chain() {
        // The index bounds a LIKE on a plain column through prefix /
        // suffix / infix expansion and leaves a stemmed one unbounded;
        // every bound is a superset the FilterExec narrows. Whatever the
        // plan, the rows must be exactly the textbook LIKE matches —
        // checked against an independent oracle for every pattern on both.
        for stemmer in [Stemmer::None, Stemmer::English] {
            let st = Supertable::create(options_id_cat_title_with(stemmer)).expect("create");
            let mut w = st.writer().expect("writer");
            let titles = with_walk_filler(LIKE_TITLES);
            let title_refs: Vec<&str> = titles.iter().map(String::as_str).collect();
            let cats: Vec<&str> = title_refs.iter().map(|_| "x").collect();
            w.append(&build_cat_batch(0, &cats, &title_refs))
                .expect("append");
            w.commit().expect("commit");
            for pattern in LIKE_PATTERNS {
                let expected: HashSet<&str> = title_refs
                    .iter()
                    .copied()
                    .filter(|title| like_oracle(title, pattern))
                    .collect();
                let quoted = pattern.replace('\'', "''");
                let batches = st
                    .reader()
                    .expect("reader")
                    .query_sql(&format!(
                        "SELECT title FROM supertable WHERE title LIKE '{quoted}'"
                    ))
                    .expect("query");
                let got = title_set(&batches);
                let got: HashSet<&str> = got.iter().map(String::as_str).collect();
                assert_eq!(got, expected, "LIKE {pattern:?} under {stemmer:?}");
            }
        }
    }

    /// Every row of `batches` with each cell rendered as text, sorted: a
    /// comparison that ignores row order and which string width a plan
    /// chose for a column, but not a repeated or missing row.
    fn rendered_rows(batches: &[RecordBatch]) -> Vec<String> {
        let mut rows: Vec<String> = batches
            .iter()
            .flat_map(|b| {
                (0..b.num_rows()).map(move |i| {
                    b.columns()
                        .iter()
                        .map(|c| array_value_to_string(c, i).expect("render cell"))
                        .collect::<Vec<_>>()
                        .join("|")
                })
            })
            .collect();
        rows.sort();
        rows
    }

    /// DataFusion over `batches` in a plain in-memory table named like the
    /// supertable: the oracle the index-bounded plans are judged against.
    fn memtable_oracle(schema: SchemaRef, batches: Vec<RecordBatch>) -> SessionContext {
        let ctx = SessionContext::new();
        let mem = MemTable::try_new(schema, vec![batches]).expect("mem");
        ctx.register_table("supertable", Arc::new(mem))
            .expect("register");
        ctx
    }

    /// Assert `sql` returns exactly the oracle's rows from `st`; `context`
    /// names the fixture in the failure message.
    fn assert_same_rows(
        rt: &Runtime,
        oracle: &SessionContext,
        st: &Supertable,
        sql: &str,
        context: &str,
    ) {
        let expected = rendered_rows(
            &rt.block_on(async { oracle.sql(sql).await?.collect().await })
                .expect("datafusion oracle"),
        );
        let got = rendered_rows(&st.reader().expect("reader").query_sql(sql).expect("query"));
        assert_eq!(got, expected, "{sql} ({context})");
    }

    #[test]
    fn query_sql_like_and_ilike_match_datafusion_on_a_memtable() {
        // The oracle here is DataFusion itself over the same rows in a
        // plain in-memory table: whatever Arrow's `LIKE` / `ILIKE` kernels
        // decide — including the long s and the Kelvin sign that Unicode
        // case folding matches against `s` and `k` — the index-bounded
        // plan must return exactly that, with and without a stemmer.
        let rt = Runtime::new().expect("runtime");
        for stemmer in [Stemmer::None, Stemmer::English] {
            let name = &format!("{stemmer:?}");
            let titles = with_walk_filler(FOLD_TITLES);
            let title_refs: Vec<&str> = titles.iter().map(String::as_str).collect();
            let cats: Vec<&str> = title_refs.iter().map(|_| "x").collect();
            let batch = build_cat_batch(0, &cats, &title_refs);
            let apart = with_filler_rows(FOLD_TITLES_APART, FOLD_FILLER_WORDS);
            let apart_refs: Vec<&str> = apart.iter().map(String::as_str).collect();
            let apart_cats: Vec<&str> = apart_refs.iter().map(|_| "x").collect();
            let apart_batch = build_cat_batch(0, &apart_cats, &apart_refs);

            // Two superfiles: the second holds only rows whose every
            // spelling an ASCII token misses, so an unsound term-bloom or
            // term-range leaf would prune it whole and lose its rows.
            let st = Supertable::create(options_id_cat_title_with(stemmer)).expect("create");
            let mut w = st.writer().expect("writer");
            w.append(&batch).expect("append");
            w.commit().expect("commit");
            w.append(&apart_batch).expect("append apart");
            w.commit().expect("commit apart");
            assert_eq!(st.reader().expect("reader").n_superfiles(), 2);

            let oracle = memtable_oracle(schema_id_cat_title(), vec![batch, apart_batch]);
            for (op, pattern) in FOLD_PATTERNS {
                let quoted = pattern.replace('\'', "''");
                let sql = format!("SELECT title FROM supertable WHERE title {op} '{quoted}'");
                assert_same_rows(&rt, &oracle, &st, &sql, name);
            }
            for filter in LOWER_FILTERS {
                let sql = format!("SELECT title FROM supertable WHERE {filter}");
                assert_same_rows(&rt, &oracle, &st, &sql, name);
            }
        }
    }

    /// Characters planted ahead of a word in the cut rows: one short of
    /// the tokenizer's cut, so the word's first character ends the first
    /// piece and the rest of it starts the second.
    const CUT_HEAD_RUN: usize = MAX_TOKEN_CHARS - 1;

    /// A pattern word past the tokenizer's cut, so the query side cuts it
    /// into a piece of the cut length and a remainder.
    const LONG_PATTERN_WORD: usize = MAX_TOKEN_CHARS + 45;

    #[test]
    fn query_sql_like_finds_matches_across_a_tokenizer_cut() {
        // A word past the cut is indexed as pieces, so a match running
        // across a cut sits in no single term: `x…xBBC` (254 x's) is
        // `x…xb` and `bc`, neither holding `bbc`. And a pattern word past
        // the cut is cut on the query side too, where the edge between two
        // pieces is no word boundary for the row. Both used to drop
        // matching rows; the oracle is DataFusion over the same rows.
        let rt = Runtime::new().expect("runtime");
        let head = "x".repeat(CUT_HEAD_RUN);
        let long_word = "a".repeat(LONG_PATTERN_WORD);
        let planted = [
            format!("{head}BBC"),
            format!("{head}bbc"),
            format!("{}bb cz", "x".repeat(CUT_HEAD_RUN - 1)),
            format!("y{long_word}"),
            "the bbc news".to_owned(),
            format!("\u{130}{long_word}"),
        ];
        let planted_refs: Vec<&str> = planted.iter().map(String::as_str).collect();
        let titles = with_walk_filler(&planted_refs);
        let title_refs: Vec<&str> = titles.iter().map(String::as_str).collect();
        let cats: Vec<&str> = title_refs.iter().map(|_| "x").collect();
        let batch = build_cat_batch(0, &cats, &title_refs);
        let oracle = memtable_oracle(schema_id_cat_title(), vec![batch.clone()]);
        let cases = [
            ("LIKE", "%bbc%".to_owned()),
            ("ILIKE", "%BBC%".to_owned()),
            ("LIKE", "%bbc".to_owned()),
            ("LIKE", format!("%{long_word}%")),
            ("ILIKE", format!("%{long_word}%")),
            ("LIKE", format!("%{long_word}")),
        ];
        for stemmer in [Stemmer::None, Stemmer::English] {
            let name = &format!("{stemmer:?}");
            let st = Supertable::create(options_id_cat_title_with(stemmer)).expect("create");
            let mut w = st.writer().expect("writer");
            w.append(&batch).expect("append");
            w.commit().expect("commit");
            for (op, pattern) in &cases {
                let sql = format!("SELECT title FROM supertable WHERE title {op} '{pattern}'");
                assert_same_rows(&rt, &oracle, &st, &sql, name);
            }
            // A dotted capital I lowercases to two characters, ahead of the cut.
            for title in [&planted[0], &planted[3], &planted[5]] {
                let sql = format!(
                    "SELECT title FROM supertable WHERE lower(title) = '{}'",
                    title.to_lowercase()
                );
                assert_same_rows(&rt, &oracle, &st, &sql, name);
            }
        }
    }

    /// Superfiles the exact-`ILIKE` fixture is committed as, so every
    /// answer is a union across files.
    const EXACT_FIXTURE_COMMITS: usize = 4;

    /// Rows the exact-`ILIKE` path decides from the dictionary alone, the
    /// rows it must check against their text (a cut word, a dotted capital
    /// I), and near misses of both.
    fn exact_ilike_titles() -> Vec<String> {
        let head = "x".repeat(CUT_HEAD_RUN);
        let planted = [
            "BBC News at six".to_owned(),
            "the bbc's report".to_owned(),
            "abbcd".to_owned(),
            "BBC-funded (BBC) www.bbc.co.uk".to_owned(),
            format!("{head}BBC"),
            format!("{}bb cz", "x".repeat(CUT_HEAD_RUN - 1)),
            format!("{head}\u{130}"),
            "TAX\u{130} rank".to_owned(),
            "TAXI rank".to_owned(),
            "\u{17F}un and \u{212A}elvin".to_owned(),
            "don't stop".to_owned(),
            "version 3.5 of the u.s rules".to_owned(),
            "b_c joined".to_owned(),
        ];
        let refs: Vec<&str> = planted.iter().map(String::as_str).collect();
        with_walk_filler(&refs)
    }

    /// `ILIKE` patterns over the fixture: the ones the dictionary answers
    /// exactly under `standard`, then controls that stay verified.
    const EXACT_ILIKE_PATTERNS: &[&str] = &[
        "%bbc%",
        "%BBC%",
        "%%bbc%%",
        "%taxi%",
        "%xi%",
        "%sun%",
        "%kelvin%",
        "%zzq%",
        "%don''t%",
        "%3.5%",
        "%u.s%",
        r"%b\_c%",
        "%lorem%",
        "bbc%",
        "%bbc",
        "%_bbc%",
        "%bbc news%",
        "%bbc%news%",
        // Not ASCII (a long s), so not exact: it stays verified.
        "%\u{17F}un%",
    ];

    /// The fixture committed as [`EXACT_FIXTURE_COMMITS`] superfiles with
    /// `title` stemmed by `stemmer`, categories alternating `x` / `y`, and a
    /// DataFusion oracle over the same rows.
    fn exact_ilike_table(stemmer: Stemmer) -> (Supertable, SessionContext) {
        committed_table(options_id_cat_title_with(stemmer), &exact_ilike_titles())
    }

    /// `titles` over [`EXACT_FIXTURE_COMMITS`] superfiles, and the oracle over the
    /// same rows.
    fn committed_table(
        options: SupertableOptions,
        titles: &[String],
    ) -> (Supertable, SessionContext) {
        let st = Supertable::create(options).expect("create");
        let mut batches = Vec::new();
        let mut offset = 0;
        for chunk in titles.chunks(titles.len().div_ceil(EXACT_FIXTURE_COMMITS)) {
            let refs: Vec<&str> = chunk.iter().map(String::as_str).collect();
            let cats: Vec<&str> = (0..refs.len())
                .map(|i| if (offset + i) % 2 == 0 { "x" } else { "y" })
                .collect();
            let batch = build_cat_batch(offset as u64, &cats, &refs);
            let mut w = st.writer().expect("writer");
            w.append(&batch).expect("append");
            w.commit().expect("commit");
            offset += refs.len();
            batches.push(batch);
        }
        assert_eq!(
            st.reader().expect("reader").n_superfiles(),
            EXACT_FIXTURE_COMMITS
        );
        (st, memtable_oracle(schema_id_cat_title(), batches))
    }

    #[test]
    fn query_sql_exact_ilike_matches_datafusion_on_a_memtable() {
        // `col ILIKE '%word%'` on a `standard` column is answered from the
        // dictionary and reported exact, so nothing re-checks it: every
        // shape of query over it must still return exactly DataFusion's
        // rows, as must every control that stays verified, with and
        // without a stemmer.
        let rt = Runtime::new().expect("runtime");
        for stemmer in [Stemmer::None, Stemmer::English] {
            let name = &format!("{stemmer:?}");
            let (st, oracle) = exact_ilike_table(stemmer);
            for like in EXACT_ILIKE_PATTERNS.iter().flat_map(|pattern| {
                [
                    format!("title ILIKE '{pattern}'"),
                    format!("lower(title) LIKE '{pattern}'"),
                ]
            }) {
                for sql in [
                    format!("SELECT title FROM supertable WHERE {like}"),
                    format!("SELECT COUNT(*) FROM supertable WHERE {like}"),
                    format!(
                        "SELECT category, COUNT(*) FROM supertable WHERE {like} GROUP BY category"
                    ),
                    format!("SELECT MIN(title), MAX(title) FROM supertable WHERE {like}"),
                    format!("SELECT title FROM supertable WHERE {like} AND category = 'y'"),
                    format!(
                        "SELECT COUNT(*) FROM supertable WHERE {like} AND title ILIKE '%news%'"
                    ),
                    format!("SELECT title FROM supertable WHERE {like} OR category = 'y'"),
                    format!(
                        "SELECT COUNT(*) FROM \
                         (SELECT title FROM supertable WHERE {like} LIMIT 3)"
                    ),
                ] {
                    assert_same_rows(&rt, &oracle, &st, &sql, name);
                }
            }
            // A regex match DataFusion rewrites to the same `ILIKE`.
            assert_same_rows(
                &rt,
                &oracle,
                &st,
                "SELECT title FROM supertable WHERE title ~* 'bbc'",
                name,
            );
        }
    }

    #[test]
    fn an_exact_ilike_is_checked_nowhere_and_a_count_reads_no_text() {
        // An exact filter leaves nothing in the plan that evaluates it: no
        // `FilterExec`, no pruning predicate. A verified one shows up in one
        // of those, as `ILIKE`.
        let (st, oracle) = exact_ilike_table(Stemmer::None);
        for sql in [
            "SELECT title FROM supertable WHERE title ILIKE '%bbc%'",
            "SELECT COUNT(*) FROM supertable WHERE title ILIKE '%bbc%'",
            // Through a qualifier, a CTE or a join it is the same filter.
            "SELECT t.title FROM supertable t WHERE t.title ILIKE '%%bbc%%'",
            "WITH c AS (SELECT title FROM supertable) SELECT title FROM c \
             WHERE title ILIKE '%bbc%'",
            "SELECT a.title FROM supertable a JOIN supertable b ON a.title = b.title \
             WHERE a.title ILIKE '%bbc%'",
        ] {
            assert_answered_exactly(&st, sql);
        }
        // A count projects no column: it is counted from the index, with no Parquet scan at all.
        let count = explain_physical(
            &st,
            "SELECT COUNT(*) FROM supertable WHERE title ILIKE '%bbc%'",
        );
        assert!(!count.contains("DataSourceExec"), "{count}");
        // Beside a verified conjunct, only that conjunct is checked.
        let mixed = assert_answered_exactly(
            &st,
            "SELECT title FROM supertable WHERE title ILIKE '%bbc%' AND category = 'y'",
        );
        assert!(mixed.contains("category@"), "{mixed}");
        // Every control keeps its check, and so does a cast column; under
        // an analysis chain nothing is exact.
        let (stemmed, _) = exact_ilike_table(Stemmer::English);
        for (table, sql) in [
            (&st, "SELECT title FROM supertable WHERE title ILIKE 'bbc%'"),
            (&st, "SELECT title FROM supertable WHERE title ILIKE '%bbc'"),
            (
                &st,
                "SELECT title FROM supertable WHERE title ILIKE '%_bbc%'",
            ),
            (
                &st,
                "SELECT title FROM supertable WHERE title ILIKE '%bbc news%'",
            ),
            (
                &st,
                "SELECT title FROM supertable WHERE title ILIKE '%\u{17F}un%'",
            ),
            (
                &st,
                "SELECT title FROM supertable WHERE CAST(title AS VARCHAR) ILIKE '%bbc%'",
            ),
            (
                &stemmed,
                "SELECT title FROM supertable WHERE title ILIKE '%bbc%'",
            ),
        ] {
            let plan = explain_physical(table, sql);
            assert!(plan.contains("ILIKE"), "{sql}: {plan}");
        }
        // And each rewrite still returns DataFusion's rows.
        let rt = Runtime::new().expect("runtime");
        for sql in [
            "SELECT t.title FROM supertable t WHERE t.title ILIKE '%%bbc%%'",
            "WITH c AS (SELECT title FROM supertable) SELECT title FROM c \
             WHERE title ILIKE '%bbc%'",
            "SELECT a.title FROM supertable a JOIN supertable b ON a.title = b.title \
             WHERE a.title ILIKE '%bbc%'",
            "SELECT title FROM supertable WHERE CAST(title AS VARCHAR) ILIKE '%bbc%'",
        ] {
            assert_same_rows(&rt, &oracle, &st, sql, "a rewritten filter");
        }
    }

    /// `text_match` filters over the exact-`ILIKE` fixture: one token, several
    /// under either mode, a token no row holds, a query of no token, tokens
    /// that `standard` splits off punctuation, and trees with other
    /// conjuncts, one of them under `NOT`.
    const TEXT_MATCH_FILTERS: &[&str] = &[
        "text_match(title, 'bbc')",
        "text_match(title, 'BBC news', 'and')",
        "text_match(title, 'bbc taxi kelvin', 'or')",
        "text_match(title, 'bbc taxi', 'AND')",
        "text_match(title, 'zzq')",
        "text_match(title, ' ,; ')",
        "text_match(title, 'don''t')",
        "text_match(title, '3.5 u.s')",
        "text_match(title, 'bbc') AND category = 'y'",
        "text_match(title, 'bbc') OR category = 'y'",
        "text_match(title, 'bbc') OR text_match(title, 'rank')",
        "NOT text_match(title, 'bbc')",
        "text_match(title, 'bbc') AND title ILIKE '%news%'",
    ];

    #[test]
    fn query_sql_text_match_matches_datafusion_on_a_memtable() {
        // On a `standard` column the scan answers `text_match` from the
        // postings; under a stemmer DataFusion calls the function row by
        // row. The oracle always calls it row by row, so both paths must
        // return the function's own rows, through every query shape.
        let rt = Runtime::new().expect("runtime");
        for stemmer in [Stemmer::None, Stemmer::English] {
            let name = &format!("{stemmer:?}");
            let (st, oracle) = exact_ilike_table(stemmer);
            register_text_match(&oracle);
            for filter in TEXT_MATCH_FILTERS {
                for sql in [
                    format!("SELECT title FROM supertable WHERE {filter}"),
                    format!("SELECT COUNT(*) FROM supertable WHERE {filter}"),
                    format!(
                        "SELECT category, COUNT(*) FROM supertable WHERE {filter} GROUP BY category"
                    ),
                    format!(
                        "SELECT COUNT(*) FROM \
                         (SELECT title FROM supertable WHERE {filter} LIMIT 3)"
                    ),
                ] {
                    assert_same_rows(&rt, &oracle, &st, &sql, name);
                }
            }
        }
    }

    #[test]
    fn text_match_holds_the_rows_token_match_returns() {
        // The predicate and the table function are the same match: a row
        // passes `text_match` exactly when `token_match` returns it.
        let (st, _) = exact_ilike_table(Stemmer::None);
        let reader = st.reader().expect("reader");
        for (query, mode) in [
            ("bbc", "or"),
            ("bbc news", "and"),
            ("bbc taxi kelvin", "or"),
            ("taxi rank", "and"),
            ("zzq", "or"),
        ] {
            let predicate = rendered_rows(
                &reader
                    .query_sql(&format!(
                        "SELECT _id FROM supertable WHERE text_match(title, '{query}', '{mode}') ORDER BY _id"
                    ))
                    .expect("text_match"),
            );
            let function = rendered_rows(
                &reader
                    .query_sql(&format!(
                        "SELECT _id FROM token_match('title', '{query}', '{mode}') ORDER BY _id"
                    ))
                    .expect("token_match"),
            );
            assert_eq!(predicate, function, "{query} ({mode})");
        }
    }

    #[test]
    fn count_where_counts_a_text_match_as_its_statement_does() {
        // Alone, beside another predicate, and with a predicate that is no
        // text match, each count is the statement's COUNT(*) WHERE.
        use datafusion::logical_expr::{ScalarUDF, col, lit};

        use crate::supertable::query::text_match::TextMatchFunc;
        let (st, _) = exact_ilike_table(Stemmer::None);
        let reader = st.reader().expect("reader");
        let text_match = ScalarUDF::from(TextMatchFunc::new());
        let matches = |query: &str, mode: &str| {
            text_match.call(vec![
                col("title"),
                lit(query.to_owned()),
                lit(mode.to_owned()),
            ])
        };
        let count_sql = |filter: &str| {
            let batches = reader
                .query_sql(&format!(
                    "SELECT COUNT(*) AS c FROM supertable WHERE {filter}"
                ))
                .expect("count");
            rendered_rows(&batches)
        };
        let one = reader
            .count_where(&[matches("bbc taxi", "or")])
            .expect("count_where");
        assert_eq!(
            vec![format!("{}", one[0])],
            count_sql("text_match(title, 'bbc taxi', 'or')")
                .iter()
                .map(|row| row.trim_matches(|c| c == '[' || c == ']').to_owned())
                .collect::<Vec<_>>()
        );
        let both = reader
            .count_where(&[matches("bbc news", "and"), col("category").eq(lit("y"))])
            .expect("count_where");
        let expected: Vec<u64> = ["text_match(title, 'bbc news', 'and')", "category = 'y'"]
            .iter()
            .map(|filter| {
                count_sql(filter)[0]
                    .trim_matches(|c| c == '[' || c == ']')
                    .parse()
                    .expect("a count")
            })
            .collect();
        assert_eq!(both, expected);
    }

    #[test]
    fn a_text_match_on_a_standard_column_is_checked_nowhere() {
        // Exact on `standard`: listed among the scan's full filters, and
        // nothing in the physical plan evaluates it. Under a stemmer the
        // postings would disagree with the function, so it stays a filter.
        let (st, _) = exact_ilike_table(Stemmer::None);
        for sql in [
            "SELECT title FROM supertable WHERE text_match(title, 'bbc news', 'and')",
            "SELECT title FROM supertable WHERE text_match(title, 'bbc') OR text_match(title, 'taxi')",
            "SELECT COUNT(*) FROM supertable WHERE text_match(title, 'bbc taxi')",
        ] {
            let (logical, physical) = explain(&st, sql);
            assert!(
                logical.lines().any(|line| line.contains("TableScan")
                    && line
                        .split_once("full_filters=")
                        .is_some_and(|(_, full)| full.contains("text_match"))),
                "{sql}: no scan answers text_match in full: {logical}"
            );
            assert!(!physical.contains("text_match"), "{sql}: {physical}");
        }
        let (stemmed, _) = exact_ilike_table(Stemmer::English);
        let plan = explain_physical(
            &stemmed,
            "SELECT title FROM supertable WHERE text_match(title, 'bbc')",
        );
        assert!(plan.contains("text_match"), "{plan}");
    }

    /// Titles with `pope leo` as a phrase, reversed, apart, across punctuation,
    /// and with a repeated word.
    const PHRASE_TITLES: &[&str] = &[
        "Pope Leo XIV",
        "leo the pope",
        "pope and leo",
        "POPE-LEO in rome",
        "the leo leo pope",
        "pope leo pope leo",
        "rome",
    ];

    /// Quoted `text_match` filters: each mode, beside words, a repeated word, an
    /// unpaired quote, signs, empty and one-token quotes, a phrase no row holds,
    /// and trees with other conjuncts.
    const PHRASE_FILTERS: &[&str] = &[
        "text_match(title, '\"pope leo\"')",
        "text_match(title, '\"leo pope\"', 'and')",
        "text_match(title, '\"pope leo\" rome', 'and')",
        "text_match(title, '\"pope leo\" rome', 'or')",
        "text_match(title, '\"pope leo\" \"leo pope\"', 'or')",
        "text_match(title, '\"leo leo pope\"')",
        "text_match(title, '\"pope leo')",
        "text_match(title, '+\"pope leo\" -rome', 'and')",
        "text_match(title, '\"\" \"rome\"')",
        "text_match(title, '\"rome pope\"')",
        "text_match(title, '\"pope leo\"') AND category = 'y'",
        "text_match(title, '\"pope leo\"') AND title >= 'p'",
        "text_match(title, '\"pope leo\"') OR text_match(title, 'rome')",
        "NOT text_match(title, '\"pope leo\"')",
    ];

    /// [`PHRASE_TITLES`] among filler rows, with or without positions, and the
    /// oracle.
    fn phrase_table(stemmer: Stemmer, positions: bool) -> (Supertable, SessionContext) {
        let options = SupertableOptions::new(
            schema_id_cat_title(),
            vec![
                FtsConfig::new("title")
                    .stemmer(stemmer)
                    .positions(positions),
            ],
            vec![],
        )
        .expect("valid options")
        .with_writer_pool(one_superfile_per_commit_pool());
        let (st, oracle) = committed_table(options, &with_walk_filler(PHRASE_TITLES));
        register_text_match(&oracle);
        (st, oracle)
    }

    #[test]
    fn a_quoted_text_match_returns_the_rows_of_its_phrase() {
        // Every path must return the row-by-row oracle's rows:
        // - with positions, the scan walks the phrase;
        // - without, it checks the rows holding the words;
        // - under a stemmer, DataFusion calls the function on each row.
        // So no path changes which rows a quoted query returns.
        let rt = Runtime::new().expect("runtime");
        for (stemmer, positions) in [
            (Stemmer::None, true),
            (Stemmer::None, false),
            (Stemmer::English, true),
        ] {
            let name = &format!("{stemmer:?}, positions {positions}");
            let (st, oracle) = phrase_table(stemmer, positions);
            for filter in PHRASE_FILTERS {
                for sql in [
                    format!("SELECT title FROM supertable WHERE {filter}"),
                    format!("SELECT COUNT(*) FROM supertable WHERE {filter}"),
                    format!(
                        "SELECT category, COUNT(*) FROM supertable WHERE {filter} GROUP BY category"
                    ),
                    format!(
                        "SELECT COUNT(*) FROM \
                         (SELECT title FROM supertable WHERE {filter} LIMIT 1)"
                    ),
                ] {
                    assert_same_rows(&rt, &oracle, &st, &sql, name);
                }
            }
        }
    }

    #[test]
    fn a_quoted_text_match_holds_the_rows_token_match_returns() {
        let (st, _) = phrase_table(Stemmer::None, true);
        let reader = st.reader().expect("reader");
        for (query, mode) in [
            ("\"pope leo\"", "and"),
            ("\"leo pope\"", "or"),
            ("\"pope leo\" rome", "or"),
            ("\"leo leo pope\"", "and"),
        ] {
            let predicate = rendered_rows(
                &reader
                    .query_sql(&format!(
                        "SELECT _id FROM supertable WHERE text_match(title, '{query}', '{mode}') ORDER BY _id"
                    ))
                    .expect("text_match"),
            );
            let function = rendered_rows(
                &reader
                    .query_sql(&format!(
                        "SELECT _id FROM token_match('title', '{query}', '{mode}') ORDER BY _id"
                    ))
                    .expect("token_match"),
            );
            assert_eq!(predicate, function, "{query} ({mode})");
        }
    }

    #[test]
    fn a_quoted_text_match_is_answered_by_the_scan_only_with_positions() {
        // With positions the scan answers the phrase; without, DataFusion checks it
        // above the scan.
        for positions in [true, false] {
            let (st, _) = phrase_table(Stemmer::None, positions);
            let plan = explain_physical(
                &st,
                "SELECT title FROM supertable WHERE text_match(title, '\"pope leo\"')",
            );
            assert_eq!(plan.contains("text_match"), !positions, "{plan}");
        }
    }

    /// `AND` / `OR` trees over the exact-`ILIKE` fixture's one column: exact
    /// when every leaf is, verified when any leaf is not or a `NOT` sits
    /// above them. The doubtful needles (`%xi%`, `%taxi%`) ride along so a
    /// tree's doubtful rows are checked against the whole tree.
    const EXACT_ILIKE_TREES: &[&str] = &[
        "title ILIKE '%bbc%' OR title ILIKE '%taxi%'",
        "title ILIKE '%japan%' OR title ILIKE '%xi%' OR title ILIKE '%kelvin%'",
        "(title ILIKE '%bbc%' AND title ILIKE '%news%') OR title ILIKE '%sun%'",
        "title ILIKE '%bbc%' AND (title ILIKE '%news%' OR title ILIKE '%funded%')",
        "title ILIKE '%bbc%' OR title ILIKE '%BBC%'",
        "(title ILIKE '%xi%' OR title ILIKE '%bbc%') AND category = 'y'",
        // Verified: a leaf that is not exact, or a negation above.
        "title ILIKE '%bbc%' OR title ILIKE 'bbc%'",
        "title ILIKE '%bbc%' OR category = 'y'",
        "NOT (title ILIKE '%bbc%' OR title ILIKE '%taxi%')",
    ];

    #[test]
    fn query_sql_exact_ilike_trees_match_datafusion_on_a_memtable() {
        let rt = Runtime::new().expect("runtime");
        for stemmer in [Stemmer::None, Stemmer::English] {
            let name = &format!("{stemmer:?}");
            let (st, oracle) = exact_ilike_table(stemmer);
            for tree in EXACT_ILIKE_TREES {
                for sql in [
                    format!("SELECT title FROM supertable WHERE {tree}"),
                    format!("SELECT COUNT(*) FROM supertable WHERE {tree}"),
                    format!(
                        "SELECT category, COUNT(*) FROM supertable WHERE {tree} GROUP BY category"
                    ),
                ] {
                    assert_same_rows(&rt, &oracle, &st, &sql, name);
                }
            }
        }
    }

    #[test]
    fn an_exact_ilike_tree_is_checked_nowhere_and_a_mixed_one_keeps_its_check() {
        let (st, _) = exact_ilike_table(Stemmer::None);
        for tree in &EXACT_ILIKE_TREES[..6] {
            assert_answered_exactly(&st, &format!("SELECT title FROM supertable WHERE {tree}"));
        }
        for tree in &EXACT_ILIKE_TREES[6..] {
            let plan = explain_physical(&st, &format!("SELECT title FROM supertable WHERE {tree}"));
            assert!(plan.contains("ILIKE"), "{tree}: {plan}");
        }
    }

    /// Two nullable full-text columns, for trees across columns and the
    /// NULLs an exact tree must read as SQL does.
    fn schema_title_body() -> Arc<Schema> {
        Arc::new(Schema::new(vec![
            Field::new("title", DataType::LargeUtf8, true),
            Field::new("body", DataType::LargeUtf8, true),
        ]))
    }

    /// Rows of the two-column fixture: the needle in either column, both,
    /// neither, or NULL beside it, and a dotted capital I beside a plain
    /// match in the other column.
    const TITLE_BODY_ROWS: &[(Option<&str>, Option<&str>)] = &[
        (Some("BBC News"), Some("the evening news")),
        (Some("BBC News"), None),
        (None, Some("bbc report")),
        (None, None),
        (Some("TAX\u{130} rank"), Some("taxi stand")),
        (Some("TAX\u{130} rank"), None),
        (Some("weather"), Some("sunny")),
        (Some(""), Some("BBC")),
    ];

    /// Trees across the two columns, exact first, then verified ones.
    const TITLE_BODY_TREES: &[&str] = &[
        "title ILIKE '%bbc%' OR body ILIKE '%bbc%'",
        "title ILIKE '%bbc%' AND body ILIKE '%news%'",
        "(title ILIKE '%bbc%' AND body ILIKE '%news%') OR body ILIKE '%taxi%'",
        "title ILIKE '%taxi%' OR body ILIKE '%taxi%'",
        "title ILIKE '%taxi%' AND body ILIKE '%taxi%'",
        "NOT (title ILIKE '%bbc%' OR body ILIKE '%bbc%')",
        "title ILIKE '%bbc%' OR body IS NULL",
    ];

    /// How many of [`TITLE_BODY_TREES`] are exact.
    const TITLE_BODY_EXACT_TREES: usize = 5;

    #[test]
    fn a_text_match_tree_across_columns_is_exact_and_matches_datafusion() {
        // Leaves on two columns, under OR and AND, are one exact tree, as
        // ILIKE leaves on two columns are; NULLs hold no token.
        let rt = Runtime::new().expect("runtime");
        let titles: Vec<Option<&str>> = TITLE_BODY_ROWS.iter().map(|(t, _)| *t).collect();
        let bodies: Vec<Option<&str>> = TITLE_BODY_ROWS.iter().map(|(_, b)| *b).collect();
        let batch = RecordBatch::try_new(
            schema_title_body(),
            vec![
                Arc::new(LargeStringArray::from(titles)),
                Arc::new(LargeStringArray::from(bodies)),
            ],
        )
        .expect("batch");
        let st = Supertable::create(
            SupertableOptions::new(
                schema_title_body(),
                vec![FtsConfig::new("title"), FtsConfig::new("body")],
                vec![],
            )
            .expect("valid options")
            .with_writer_pool(one_superfile_per_commit_pool()),
        )
        .expect("create");
        let mut w = st.writer().expect("writer");
        w.append(&batch).expect("append");
        w.commit().expect("commit");
        let oracle = memtable_oracle(schema_title_body(), vec![batch]);
        register_text_match(&oracle);
        for tree in [
            "text_match(title, 'bbc') OR text_match(body, 'bbc')",
            "text_match(title, 'bbc news', 'and') OR text_match(body, 'evening news', 'and')",
            "text_match(title, 'bbc') AND text_match(body, 'news')",
        ] {
            for sql in [
                format!("SELECT title, body FROM supertable WHERE {tree}"),
                format!("SELECT COUNT(*) FROM supertable WHERE {tree}"),
            ] {
                let physical = explain_physical(&st, &sql);
                assert!(!physical.contains("text_match"), "{sql}: {physical}");
                assert_same_rows(&rt, &oracle, &st, &sql, tree);
            }
        }
    }

    #[test]
    fn exact_ilike_trees_across_nullable_columns_match_datafusion() {
        // A NULL holds no term, so every leaf reads it as false; with only
        // AND and OR above the leaves that is SQL's answer too, which the
        // oracle confirms row by row. A NOT above them is not exact.
        let rt = Runtime::new().expect("runtime");
        let titles: Vec<Option<&str>> = TITLE_BODY_ROWS.iter().map(|(t, _)| *t).collect();
        let bodies: Vec<Option<&str>> = TITLE_BODY_ROWS.iter().map(|(_, b)| *b).collect();
        let batch = RecordBatch::try_new(
            schema_title_body(),
            vec![
                Arc::new(LargeStringArray::from(titles)),
                Arc::new(LargeStringArray::from(bodies)),
            ],
        )
        .expect("batch");
        let half = batch.num_rows() / 2;
        let parts = [
            batch.slice(0, half),
            batch.slice(half, batch.num_rows() - half),
        ];
        let st = Supertable::create(
            SupertableOptions::new(
                schema_title_body(),
                vec![FtsConfig::new("title"), FtsConfig::new("body")],
                vec![],
            )
            .expect("valid options")
            .with_writer_pool(one_superfile_per_commit_pool()),
        )
        .expect("create");
        for part in &parts {
            let mut w = st.writer().expect("writer");
            w.append(part).expect("append");
            w.commit().expect("commit");
        }
        let oracle = memtable_oracle(schema_title_body(), parts.to_vec());
        for filter in LOWER_FILTERS {
            let sql = format!("SELECT title, body FROM supertable WHERE {filter}");
            assert_same_rows(&rt, &oracle, &st, &sql, "nullable lower(title)");
        }
        for (i, tree) in TITLE_BODY_TREES.iter().enumerate() {
            for sql in [
                format!("SELECT title, body FROM supertable WHERE {tree}"),
                format!("SELECT COUNT(*) FROM supertable WHERE {tree}"),
            ] {
                assert_same_rows(&rt, &oracle, &st, &sql, "two columns");
            }
            let probe = format!("SELECT title FROM supertable WHERE {tree}");
            if i < TITLE_BODY_EXACT_TREES {
                assert_answered_exactly(&st, &probe);
            } else {
                let plan = explain_physical(&st, &probe);
                assert!(plan.contains("ILIKE"), "{tree}: {plan}");
            }
        }
    }

    /// Rows of the wide superfile in [`mixed_like_table`]: more distinct
    /// terms containing `zz` than a LIKE token may widen to.
    const OVER_CAP_ROWS: usize = LIKE_MAX_TERMS + 76;

    /// Prose words appended to every wide-superfile title, and making up
    /// the filler rows of [`with_walk_filler`], so a superfile's stored
    /// text dwarfs its vocabulary and a suffix or substring token takes
    /// the whole-dictionary walk (the walk-vs-scan gate compares the two;
    /// a handful of short titles on their own sit far under it and would
    /// only ever exercise the scan).
    const WALK_FILLER_WORDS: &[&str] = &[
        "lorem",
        "ipsum",
        "dolor",
        "amet",
        "consectetur",
        "adipiscing",
        "elit",
        "eiusmod",
        "tempor",
        "incididunt",
        "labore",
        "dolore",
        "magna",
        "aliqua",
        "enim",
        "minim",
        "veniam",
        "quis",
        "nostrud",
        "exercitation",
        "ullamco",
        "laboris",
        "nisi",
        "aliquip",
        "commodo",
        "consequat",
        "duis",
        "aute",
        "irure",
        "reprehenderit",
        "voluptate",
        "velit",
    ];

    /// Filler rows [`filler_rows`] builds: enough to hold well over the
    /// gate's bytes-per-term floor against the fixture titles' vocabulary.
    /// Twice the word count, so every row is a distinct ordering.
    const WALK_FILLER_ROWS: usize = 64;

    /// [`WALK_FILLER_ROWS`] rows over `words`, each a different ordering
    /// (the rotations, then the reversed rotations). The rows must differ:
    /// Parquet dictionary-encodes a repeated string as one entry and the
    /// gate reads the column's encoded size, so identical rows would
    /// weigh as one. Real prose rows are distinct; these are too.
    fn filler_rows(words: &[&str]) -> Vec<String> {
        assert!(WALK_FILLER_ROWS <= 2 * words.len(), "orderings run out");
        (0..WALK_FILLER_ROWS)
            .map(|i| {
                let mut row = words.to_vec();
                row.rotate_left(i % words.len());
                if i >= words.len() {
                    row.reverse();
                }
                row.join(" ")
            })
            .collect()
    }

    /// `titles` followed by the [`filler_rows`] over `words`. The oracles
    /// judge the filler rows like any other, so they may add to a
    /// pattern's expected set (`%` matches them all).
    fn with_filler_rows(titles: &[&str], words: &[&str]) -> Vec<String> {
        titles
            .iter()
            .map(|t| (*t).to_owned())
            .chain(filler_rows(words))
            .collect()
    }

    /// [`with_filler_rows`] over the [`WALK_FILLER_WORDS`] prose.
    fn with_walk_filler(titles: &[&str]) -> Vec<String> {
        with_filler_rows(titles, WALK_FILLER_WORDS)
    }

    /// Two superfiles under the `standard` analyzer: a wide one whose
    /// `q{i}zz` titles hold more distinct `zz` terms than the cap, and a
    /// narrow one with two such terms (plus the filler rows that let it
    /// walk its dictionary).
    fn mixed_like_table() -> Supertable {
        let st = Supertable::create(options_id_cat_title()).expect("create");
        let mut w = st.writer().expect("writer");
        let filler = WALK_FILLER_WORDS.join(" ");
        let wide: Vec<String> = (0..OVER_CAP_ROWS)
            .map(|i| format!("q{i}zz {filler}"))
            .collect();
        let wide_refs: Vec<&str> = wide.iter().map(String::as_str).collect();
        let cats: Vec<&str> = wide_refs.iter().map(|_| "x").collect();
        w.append(&build_cat_batch(0, &cats, &wide_refs))
            .expect("append wide");
        w.commit().expect("commit wide");
        let narrow = with_walk_filler(&["buzz lightyear", "fizz", "plain"]);
        let narrow_refs: Vec<&str> = narrow.iter().map(String::as_str).collect();
        let cats: Vec<&str> = narrow_refs.iter().map(|_| "y").collect();
        w.append(&build_cat_batch(0, &cats, &narrow_refs))
            .expect("append narrow");
        w.commit().expect("commit narrow");
        assert_eq!(st.reader().expect("reader").n_superfiles(), 2);
        st
    }

    #[test]
    fn query_sql_like_mixes_bounded_and_unbounded_superfiles() {
        // The first superfile holds more distinct terms containing `zz`
        // than a LIKE token may widen to, so `%zz%` is unbounded there and
        // that superfile scans in full; the second holds two such terms and
        // is bounded. One query spans both paths and must
        // still be exact. A prefix pattern flips the roles: bounded in the
        // first, empty in the second (no term starts with `q1`), which
        // skips it outright.
        let st = mixed_like_table();

        // Contains: unbounded in the wide superfile, bounded in the narrow.
        assert_eq!(
            run_count(
                &st,
                "SELECT COUNT(*) FROM supertable WHERE title LIKE '%zz%'"
            ),
            (OVER_CAP_ROWS + 2) as i64,
        );
        // Prefix: `q1`, `q10`..`q19`, `q100`..`q199`, `q1000`..`q1099`.
        assert_eq!(
            run_count(
                &st,
                "SELECT COUNT(*) FROM supertable WHERE title LIKE 'q1%'"
            ),
            1 + 10 + 100 + 100,
        );
        // Both, with a scalar conjunct the index cannot bound.
        assert_eq!(
            run_count(
                &st,
                "SELECT COUNT(*) FROM supertable WHERE title LIKE '%zz%' AND category = 'y'"
            ),
            2,
        );
    }

    #[test]
    fn query_sql_filter_exec_stays_above_the_scan_bounded_or_not() {
        // Five predicates the index treats differently, one plan shape:
        //  - a LIKE token past the cap in the wide superfile, so it scans,
        //  - a prefix LIKE bounded in both superfiles,
        //  - equality on the FTS column, bounded,
        //  - `IN ('lorem', 'plain')`, dense, sent to a scan by the gate,
        //  - a scalar column, never bounded.
        // Each keeps a `FilterExec` above the scan, the witness that the source
        // took no row filter. The probes project a column so none folds to a
        // manifest count.
        let st = mixed_like_table();
        for sql in [
            "SELECT title FROM supertable WHERE title LIKE '%zz%'",
            "SELECT title FROM supertable WHERE title LIKE 'q1%'",
            "SELECT title FROM supertable WHERE title = 'fizz'",
            "SELECT title FROM supertable WHERE title IN ('lorem', 'plain')",
            "SELECT title FROM supertable WHERE category = 'y'",
        ] {
            let plan = explain_physical(&st, sql);
            assert!(plan.contains("DataSourceExec"), "{sql}\n{plan}");
            assert!(plan.contains("FilterExec"), "{sql}\n{plan}");
        }
    }

    #[test]
    fn query_sql_not_predicates_are_exact() {
        // NOT / != aren't index-prefiltered (Unbounded → scan), but must
        // still be exact; and `= AND !=` prefilters on the `=` branch
        // while FilterExec applies the negation.
        let st = Supertable::create(options_id_cat_title()).expect("create");
        let mut w = st.writer().expect("writer");
        w.append(&build_cat_batch(
            0,
            &["rust", "python", "rust", "go"],
            &["alpha", "beta", "alpha", "delta"],
        ))
        .expect("append");
        w.commit().expect("commit");

        // Standalone NOT (scan fallback): 4 rows, 2 are 'alpha' → 2 left.
        assert_eq!(
            run_count(
                &st,
                "SELECT COUNT(*) FROM supertable WHERE NOT (title = 'alpha')",
            ),
            2,
        );
        // `!=` (NotEq) likewise.
        assert_eq!(
            run_count(
                &st,
                "SELECT COUNT(*) FROM supertable WHERE title != 'alpha'"
            ),
            2,
        );
        // `= AND !=`: candidates from the `title='alpha'` branch (2 rows),
        // then FilterExec drops category='rust' → 1 remains.
        assert_eq!(
            run_count(
                &st,
                "SELECT COUNT(*) FROM supertable \
                 WHERE title = 'alpha' AND category != 'rust'",
            ),
            0,
        );
        assert_eq!(
            run_count(
                &st,
                "SELECT COUNT(*) FROM supertable \
                 WHERE title = 'alpha' AND category != 'python'",
            ),
            2,
        );
    }

    #[test]
    fn query_sql_or_with_non_fts_branch_matches_full_scan() {
        // `title = 'alpha' OR category = 'go'` is un-boundable (the
        // category branch could match any row), so the planner falls back
        // to a full scan + FilterExec — and must still be exact.
        let st = Supertable::create(options_id_cat_title()).expect("create");
        let mut w = st.writer().expect("writer");
        w.append(&build_cat_batch(
            0,
            &["rust", "python", "go", "go"],
            &["alpha", "beta", "gamma", "delta"],
        ))
        .expect("append");
        w.commit().expect("commit");

        // alpha (1 row) ∪ category=go (2 rows), disjoint → 3.
        assert_eq!(
            run_count(
                &st,
                "SELECT COUNT(*) FROM supertable WHERE title = 'alpha' OR category = 'go'",
            ),
            3,
        );
    }

    #[test]
    fn query_sql_select_orders_ids_across_superfiles() {
        // Verifies row identity round-trips through MemTable +
        // DataFusion: rows planted across two superfiles come back
        // in monotonic _id order under ORDER BY. The _id values
        // are auto-injected by the supertable (timestamp +
        // worker + counter), so we don't assert specific
        // values — only strict-increasing order.
        let st = Supertable::create(options_id_cat_title()).expect("create");
        let mut w = st.writer().expect("writer");
        w.append(&build_cat_batch(100, &["a", "b"], &["t1", "t2"]))
            .expect("a1");
        w.commit().expect("c1");
        w.append(&build_cat_batch(200, &["c"], &["t3"]))
            .expect("a2");
        w.commit().expect("c2");

        let batches = st
            .reader()
            .expect("reader")
            .query_sql("SELECT _id FROM supertable ORDER BY _id")
            .expect("query");
        let ids: Vec<i128> = batches
            .iter()
            .flat_map(|b| {
                let a = b
                    .column(0)
                    .as_any()
                    .downcast_ref::<Decimal128Array>()
                    .expect("_id is Decimal128");
                (0..a.len()).map(|i| a.value(i)).collect::<Vec<_>>()
            })
            .collect();
        assert_eq!(ids.len(), 3);
        for w in ids.windows(2) {
            assert!(w[0] < w[1], "expected strictly increasing _id");
        }
    }

    #[test]
    fn query_sql_select_star_exposes_only_user_columns_plus_id() {
        // The supertable is a thin SQL skin over scalar columns —
        // `inf.*` KV metadata stays invisible. The injected `_id`
        // column is part of the visible schema.
        let st = Supertable::create(options_id_cat_title()).expect("create");
        let mut w = st.writer().expect("writer");
        w.append(&build_cat_batch(0, &["x"], &["t"])).expect("a");
        w.commit().expect("c");

        let batches = st
            .reader()
            .expect("reader")
            .query_sql("SELECT * FROM supertable LIMIT 1")
            .expect("query");
        let schema = batches[0].schema();
        let names: Vec<&str> = schema.fields().iter().map(|f| f.name().as_str()).collect();
        assert_eq!(names, vec!["_id", "category", "title"]);
    }

    #[test]
    fn query_sql_runtime_is_cached_across_calls() {
        // Two queries on the same supertable must share one
        // Runtime — the OnceLock guarantees this; we assert by
        // checking that both calls succeed without spawning a
        // fresh Runtime per call (observed indirectly via the
        // `.await` over `block_on` not double-allocating; if the
        // cache regressed, tests would still pass but would leak
        // a Runtime per call. The functional check below is
        // adequate for correctness; benchmarks would catch leak).
        let st = Supertable::create(options_id_cat_title()).expect("create");
        let mut w = st.writer().expect("writer");
        w.append(&build_cat_batch(0, &["x"], &["t"])).expect("a");
        w.commit().expect("c");
        for _ in 0..3 {
            let n = run_count(&st, "SELECT COUNT(*) FROM supertable");
            assert_eq!(n, 1);
        }
    }

    #[test]
    fn query_sql_invalid_sql_returns_plan_error() {
        let st = Supertable::create(options_id_cat_title()).expect("create");
        let err = st
            .reader()
            .expect("reader")
            .query_sql("SELECT NOT_A_REAL_FN(*) FROM supertable")
            .expect_err("expected a plan error");
        assert!(
            matches!(InfinoError::from(err), InfinoError::Query(_)),
            "an unknown function is the caller's mistake"
        );
    }

    // ---- vector schema integration ----------------------------------

    /// Build a schema that includes a vector column. The supertable
    /// strips it at commit time; SQL surface only sees the scalar
    /// columns. `query_sql` SELECTing the vector column must error
    /// (DataFusion's planner rejects unknown column).
    fn schema_with_vector(dim: usize) -> Arc<Schema> {
        Arc::new(Schema::new(vec![
            Field::new("title", DataType::LargeUtf8, false),
            Field::new(
                "emb",
                DataType::FixedSizeList(
                    Arc::new(Field::new("item", DataType::Float32, true)),
                    dim as i32,
                ),
                false,
            ),
        ]))
    }

    fn options_with_vector(dim: usize) -> SupertableOptions {
        let pool = Arc::new(
            rayon::ThreadPoolBuilder::new()
                .num_threads(1)
                .build()
                .expect("rayon pool"),
        );
        SupertableOptions::new(
            schema_with_vector(dim),
            vec![FtsConfig::new("title")],
            vec![VectorConfig {
                column: "emb".into(),
                dim,
                rot_seed: 0,
                metric: Metric::Cosine,
                rerank_codec: RerankCodec::Fp32,
                provided_centroids: None,
            }],
        )
        .expect("valid options")
        .with_writer_pool(pool)
    }

    fn build_vector_batch(_start: u64, n: usize, dim: usize) -> RecordBatch {
        let titles = LargeStringArray::from((0..n).map(|i| format!("doc {i}")).collect::<Vec<_>>());
        let mut flat = Vec::<f32>::with_capacity(n * dim);
        for i in 0..n {
            for d in 0..dim {
                flat.push(((i + d) as f32) / 100.0);
            }
        }
        let item_field = Arc::new(Field::new("item", DataType::Float32, true));
        let values = Float32Array::from(flat);
        let emb = FixedSizeListArray::try_new(
            item_field,
            dim as i32,
            Arc::new(values) as Arc<dyn Array>,
            None,
        )
        .expect("FixedSizeList build");
        RecordBatch::try_new(
            schema_with_vector(dim),
            vec![Arc::new(titles), Arc::new(emb)],
        )
        .expect("build batch")
    }

    #[test]
    fn query_sql_hides_vector_columns_from_sql_surface() {
        let st = Supertable::create(options_with_vector(16)).expect("create");
        let mut w = st.writer().expect("writer");
        // n=8 ≥ n_cent=4 so kmeans has data to cluster.
        w.append(&build_vector_batch(0, 8, 16)).expect("append");
        w.commit().expect("commit");

        let batches = st
            .reader()
            .expect("reader")
            .query_sql("SELECT * FROM supertable LIMIT 1")
            .expect("query");
        let schema = batches[0].schema();
        let names: Vec<&str> = schema.fields().iter().map(|f| f.name().as_str()).collect();
        // `emb` was stripped by `vector_split` at commit time and
        // lives in the embedded vector blob — not visible to SQL.
        // The supertable-injected `_id` is visible.
        assert_eq!(names, vec!["_id", "title"]);
    }

    #[test]
    fn query_sql_referencing_vector_column_returns_plan_error() {
        let st = Supertable::create(options_with_vector(16)).expect("create");
        let mut w = st.writer().expect("writer");
        w.append(&build_vector_batch(0, 8, 16)).expect("append");
        w.commit().expect("commit");

        let err = st
            .reader()
            .expect("reader")
            .query_sql("SELECT emb FROM supertable")
            .expect_err("vector column should not be in the SQL schema");
        assert!(
            matches!(InfinoError::from(err), InfinoError::Query(_)),
            "a column SQL does not expose is the caller's mistake"
        );
    }

    // ---- A wide table's statistics groups, all kept until the group line ----

    /// Text columns of the wide table: their statistics are one type group per section.
    const WIDE_TEXT_COLUMNS: usize = 100;
    /// Integer columns of the wide table: another type group per section.
    const WIDE_INT_COLUMNS: usize = 20;
    /// Rows each commit writes.
    const WIDE_ROWS_PER_COMMIT: usize = 4;
    /// Superfiles per manifest part: one, so each commit is its own part and its own section.
    const WIDE_SUPERFILES_PER_PART: u64 = 1;
    /// Commits, so parts and sections, of the wide table.
    const WIDE_SECTIONS: usize = 6;
    /// A budget every wide-table group fits in.
    const WIDE_ROOMY_BUDGET_BYTES: u64 = 1 << 40;
    /// A budget no wide-table group fits in.
    const WIDE_TINY_BUDGET_BYTES: u64 = 1;
    /// Room for the wide table's manifest parts in its metadata cache.
    const WIDE_METADATA_CACHE_BYTES: u64 = 1 << 30;
    /// Statements the repeated-statement tests run on one handle.
    const REPEATED_STATEMENTS: usize = 4;
    /// A plan of a filter on one text column of the wide table, which reads the statistics of
    /// every section.
    const WIDE_TEXT_FILTER: &str = "EXPLAIN SELECT t0 FROM supertable WHERE t7 = 'c7-v5'";
    /// The same filter over the integer columns, whose statistics are another group per section.
    const WIDE_INT_FILTER: &str = "EXPLAIN SELECT i0 FROM supertable WHERE i7 = 5";
    /// A filter on another text column, whose statistics share the text group with `t7`'s.
    const WIDE_OTHER_TEXT_FILTER: &str = "EXPLAIN SELECT t0 FROM supertable WHERE t3 = 'c3-v2'";
    /// A count of the rows equal to one value of a text column: the covered aggregate answers it
    /// from the value counts of every section, read table-wide while it is planned.
    const WIDE_TEXT_COUNT: &str = "SELECT COUNT(*) FROM supertable WHERE t7 = 'c7-v5'";
    /// The rows [`WIDE_TEXT_COUNT`] counts: each row's values are its own.
    const WIDE_TEXT_COUNT_ROWS: i64 = 1;
    /// Parts' worth of groups a cold statement may keep before it reaches the test's group line.
    const PARTS_UNDER_THE_LINE: u64 = 2;
    /// Parts the crossing tests' table holds past the line per thread a load reads on: more than
    /// the loads in flight can hold, so the bound on them is not met by the table's size alone.
    const CROSSING_PARTS_PER_THREAD: usize = 3;

    /// A wide table on local storage whose decoded statistics count against its budget, with its
    /// directories.
    struct WideTable {
        table: Supertable,
        budget: &'static HeapBudget,
        storage: Arc<dyn StorageProvider>,
        _dirs: (TempDir, TempDir, TempDir),
    }

    /// The wide table, one commit (so one part and one section) per section, every column with
    /// values of its own per commit, its statistics counted against a budget of `budget` bytes in a
    /// process with memory to spare.
    fn wide_table(budget: u64) -> WideTable {
        wide_table_of(budget, WIDE_SECTIONS)
    }

    /// [`wide_table`] of `sections` sections.
    fn wide_table_of(budget: u64, sections: usize) -> WideTable {
        let budget = HeapBudget::with_budget(Some(budget));
        budget.set_short_of_memory(false);
        let dir = TempDir::new().expect("tempdir");
        let cache_dir = TempDir::new().expect("cache dir");
        let metadata_dir = TempDir::new().expect("metadata dir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("storage"));
        let store: Arc<DiskCacheStore> = default_disk_cache(Arc::clone(&storage), cache_dir.path());
        store.use_heap_budget(budget);
        let metadata = MetadataDiskCache::new(
            metadata_dir.path().to_path_buf(),
            WIDE_METADATA_CACHE_BYTES,
            Some(Arc::clone(&store)),
        )
        .expect("metadata cache");
        let schema = wide_schema();
        let options = wide_options(Arc::clone(&storage))
            .with_disk_cache(store)
            .with_metadata_disk_cache(metadata);
        let table = Supertable::create(options).expect("create");
        for commit in 0..sections {
            let first = (commit * WIDE_ROWS_PER_COMMIT) as i64;
            let keys: Vec<i64> = (first..first + WIDE_ROWS_PER_COMMIT as i64).collect();
            let mut columns: Vec<ArrayRef> = vec![Arc::new(Int64Array::from(keys.clone()))];
            columns.extend((0..WIDE_TEXT_COLUMNS).map(|c| {
                Arc::new(LargeStringArray::from(
                    keys.iter()
                        .map(|k| format!("c{c}-v{k}"))
                        .collect::<Vec<_>>(),
                )) as ArrayRef
            }));
            columns.extend((0..WIDE_INT_COLUMNS).map(|c| {
                Arc::new(Int64Array::from(
                    keys.iter().map(|k| k * c as i64).collect::<Vec<_>>(),
                )) as ArrayRef
            }));
            let batch = RecordBatch::try_new(Arc::clone(&schema), columns).expect("batch");
            let mut writer = table.writer().expect("writer");
            writer.append(&batch).expect("append");
            writer.commit().expect("commit");
        }
        WideTable {
            table,
            budget,
            storage,
            _dirs: (dir, cache_dir, metadata_dir),
        }
    }

    /// The wide table's columns: a key, [`WIDE_TEXT_COLUMNS`] text and [`WIDE_INT_COLUMNS`]
    /// integer columns.
    fn wide_schema() -> SchemaRef {
        let mut fields = vec![Field::new("k", DataType::Int64, false)];
        fields.extend(
            (0..WIDE_TEXT_COLUMNS).map(|c| Field::new(format!("t{c}"), DataType::LargeUtf8, true)),
        );
        fields.extend(
            (0..WIDE_INT_COLUMNS).map(|c| Field::new(format!("i{c}"), DataType::Int64, true)),
        );
        Arc::new(Schema::new(fields))
    }

    /// The wide table's options on `storage`, with no cache.
    fn wide_options(storage: Arc<dyn StorageProvider>) -> SupertableOptions {
        SupertableOptions::new(wide_schema(), vec![], vec![])
            .expect("options")
            .with_storage(storage)
            .with_target_superfiles_per_part(WIDE_SUPERFILES_PER_PART)
    }

    /// Every summaries section the table's superfiles read through its caches, once each: not
    /// one the writer kept from its own commit, which counts against another budget.
    fn sections_of(table: &Supertable) -> Vec<Arc<SummariesSection>> {
        let manifest = table.manifest_snapshot();
        let entries = Runtime::new()
            .expect("runtime")
            .block_on(manifest.get_all_superfiles_loaded())
            .expect("entries");
        let mut sections: Vec<Arc<SummariesSection>> = Vec::new();
        for entry in entries {
            if let ScalarStats::Section { section, .. } = &entry.scalar_stats
                && !section.holds_bytes()
                && !sections.iter().any(|seen| Arc::ptr_eq(seen, section))
            {
                sections.push(Arc::clone(section));
            }
        }
        sections
    }

    /// Every group kept across `sections`, and every group a statement or reader holds.
    fn kept_and_held(sections: &[Arc<SummariesSection>]) -> (usize, usize) {
        sections.iter().fold((0, 0), |(kept, held), section| {
            (kept + section.kept_groups(), held + section.held_groups())
        })
    }

    /// Group decodes across `sections` so far.
    fn decodes(sections: &[Arc<SummariesSection>]) -> usize {
        sections.iter().map(|section| section.group_decodes()).sum()
    }

    /// Float columns of the table of one part ([`float_part_table`]).
    const PART_FLOAT_COLUMNS: usize = 8;
    /// Superfiles per part of that table.
    const PART_FILES: usize = 8;
    /// Its parts: the writer keeps the last one's section, so the ones before it are read through
    /// the caches.
    const FLOAT_PARTS: usize = 2;
    /// A query whose filter reads no float column's statistics and no statistics answer, so it
    /// scans every file, and only deriving the files' footers reads the float bounds.
    const KEY_FILTER: &str = "SELECT SUM(f0) FROM supertable WHERE k % 3 >= 0";

    /// A table of [`FLOAT_PARTS`] parts of [`PART_FILES`] superfiles each, with a key and
    /// [`PART_FLOAT_COLUMNS`] float columns, its statistics charged to a roomy budget.
    fn float_part_table() -> WideTable {
        let budget = HeapBudget::with_budget(Some(WIDE_ROOMY_BUDGET_BYTES));
        budget.set_short_of_memory(false);
        let dir = TempDir::new().expect("tempdir");
        let cache_dir = TempDir::new().expect("cache dir");
        let metadata_dir = TempDir::new().expect("metadata dir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("storage"));
        let store: Arc<DiskCacheStore> = default_disk_cache(Arc::clone(&storage), cache_dir.path());
        store.use_heap_budget(budget);
        let metadata = MetadataDiskCache::new(
            metadata_dir.path().to_path_buf(),
            WIDE_METADATA_CACHE_BYTES,
            Some(Arc::clone(&store)),
        )
        .expect("metadata cache");
        let mut fields = vec![Field::new("k", DataType::Int64, false)];
        fields.extend(
            (0..PART_FLOAT_COLUMNS).map(|c| Field::new(format!("f{c}"), DataType::Float64, true)),
        );
        let schema = Arc::new(Schema::new(fields));
        let options = SupertableOptions::new(Arc::clone(&schema), vec![], vec![])
            .expect("options")
            .with_storage(Arc::clone(&storage))
            .with_disk_cache(store)
            .with_metadata_disk_cache(metadata)
            .with_target_superfiles_per_part(PART_FILES as u64);
        let table = Supertable::create(options).expect("create");
        for commit in 0..PART_FILES * FLOAT_PARTS {
            let first = (commit * WIDE_ROWS_PER_COMMIT) as i64;
            let keys: Vec<i64> = (first..first + WIDE_ROWS_PER_COMMIT as i64).collect();
            let mut columns: Vec<ArrayRef> = vec![Arc::new(Int64Array::from(keys.clone()))];
            columns.extend((0..PART_FLOAT_COLUMNS).map(|c| {
                Arc::new(Float64Array::from(
                    keys.iter()
                        .map(|&k| k as f64 + c as f64)
                        .collect::<Vec<_>>(),
                )) as ArrayRef
            }));
            let batch = RecordBatch::try_new(Arc::clone(&schema), columns).expect("batch");
            let mut writer = table.writer().expect("writer");
            writer.append(&batch).expect("append");
            writer.commit().expect("commit");
        }
        WideTable {
            table,
            budget,
            storage,
            _dirs: (dir, cache_dir, metadata_dir),
        }
    }

    /// Past the group line no group is kept, so a file's footer, which reads the bounds of every
    /// float column, would decode the part's float group once per column. The derive holds the
    /// group, so each file decodes it at most once, whatever the column count.
    #[test]
    fn past_the_group_line_a_footer_decodes_its_parts_float_group_once() {
        let parts = float_part_table();
        let sections = sections_of(&parts.table);
        assert!(!sections.is_empty(), "parts read through the caches");
        parts.budget.set_past_group_line(true);
        let before: Vec<usize> = sections.iter().map(|s| s.group_decodes()).collect();
        let batches = parts
            .table
            .reader()
            .expect("reader")
            .query_sql(KEY_FILTER)
            .expect("query");
        assert_eq!(batches.iter().map(RecordBatch::num_rows).sum::<usize>(), 1);
        for (section, before) in sections.iter().zip(before) {
            // The float group once per file, and the key's group for the filter.
            let decoded = section.group_decodes() - before;
            assert!(decoded > 0, "the footers read the float bounds");
            assert!(
                decoded <= PART_FILES * 2,
                "{decoded} decodes for {PART_FILES} files of {PART_FLOAT_COLUMNS} float columns"
            );
        }
        assert_eq!(
            kept_and_held(&sections),
            (0, 0),
            "nothing kept or held after"
        );
    }

    /// The groups each of [`REPEATED_STATEMENTS`] runs of `sql` on one handle of `wide` decodes,
    /// asserting no statement holds a group past its end.
    fn decodes_per_statement(wide: &WideTable, sql: &str) -> Vec<usize> {
        let reader = wide.table.reader().expect("reader");
        let sections = sections_of(&wide.table);
        assert!(!sections.is_empty(), "sections read through the caches");
        (0..REPEATED_STATEMENTS)
            .map(|_| {
                let before = decodes(&sections);
                reader.query_sql(sql).expect("plans");
                assert_eq!(
                    kept_and_held(&sections).1,
                    0,
                    "no group is held between statements"
                );
                decodes(&sections) - before
            })
            .collect()
    }

    #[test]
    fn a_range_aggregate_reads_no_statistics_of_a_part_the_range_misses() {
        // One file per part, and `SUM(i1) WHERE _id BETWEEN` the first file's ids covers that file
        // and misses the others.
        //  - The id bounds classify a file, so no part's statistics are read to classify it.
        //  - A part the range misses is skipped, so its `i1` groups are not read either.
        // This test pins that only the covered part's groups are decoded.
        let wide = wide_table(WIDE_ROOMY_BUDGET_BYTES);
        let manifest = wide.table.manifest_snapshot();
        let entries = Runtime::new()
            .expect("runtime")
            .block_on(manifest.get_all_superfiles_loaded())
            .expect("entries");
        let first = entries
            .iter()
            .min_by_key(|entry| entry.id_min)
            .expect("a file");
        let ScalarStats::Section {
            section: covered, ..
        } = &first.scalar_stats
        else {
            panic!("the file's statistics are in a section");
        };
        let sections = sections_of(&wide.table);
        assert!(
            sections.len() > 1 && sections.iter().any(|s| Arc::ptr_eq(s, covered)),
            "the covered part and others are read through the caches"
        );
        let before: Vec<usize> = sections.iter().map(|s| s.group_decodes()).collect();
        let sql = format!(
            "SELECT SUM(i1) FROM supertable \
             WHERE _id BETWEEN CAST('{}' AS DECIMAL(38, 0)) AND CAST('{}' AS DECIMAL(38, 0))",
            first.id_min, first.id_max
        );
        wide.table
            .reader()
            .expect("reader")
            .query_sql(&sql)
            .expect("answers");
        for (section, before) in sections.iter().zip(before) {
            let decoded = section.group_decodes() - before;
            match Arc::ptr_eq(section, covered) {
                true => assert!(decoded > 0, "the covered part is read"),
                false => assert_eq!(decoded, 0, "a part the range misses is not read"),
            }
        }
    }

    /// With memory to spare, a handle's statements keep every group they read, so only the first
    /// decodes, whatever the budget: one no group fits in decodes as one they all fit in.
    #[test]
    fn with_memory_to_spare_only_a_handles_first_statement_decodes_whatever_the_budget() {
        let roomy = wide_table(WIDE_ROOMY_BUDGET_BYTES);
        let tiny = wide_table(WIDE_TINY_BUDGET_BYTES);
        let decoded = decodes_per_statement(&roomy, WIDE_TEXT_FILTER);
        assert!(decoded[0] > 0, "the first statement reads the statistics");
        assert!(
            decoded[1..].iter().all(|&n| n == 0),
            "later statements decode nothing: {decoded:?}"
        );
        assert_eq!(decodes_per_statement(&tiny, WIDE_TEXT_FILTER), decoded);
        assert!(
            kept_and_held(&sections_of(&tiny.table)).0 > 0,
            "kept past the budget"
        );
    }

    /// Past the group line, a statement keeps none of the groups it reads and holds none after
    /// it ends. With no room for runs either, each statement decodes them again; with room, it
    /// keeps the read column's runs and the next statement decodes nothing, back under the line
    /// too.
    #[test]
    fn past_the_group_line_a_statement_keeps_no_group_it_reads() {
        let wide = wide_table(WIDE_ROOMY_BUDGET_BYTES);
        wide.budget.set_past_run_line(true);
        let reader = wide.table.reader().expect("reader");
        let sections = sections_of(&wide.table);
        reader.query_sql(WIDE_TEXT_FILTER).expect("plans");
        assert_eq!(kept_and_held(&sections), (0, 0), "keeps none");
        let before = decodes(&sections);
        assert!(before > 0, "it decoded them");
        reader.query_sql(WIDE_TEXT_FILTER).expect("plans");
        assert!(
            decodes(&sections) > before,
            "so the next statement decodes them"
        );
        assert_eq!(kept_and_held(&sections), (0, 0), "and keeps none");

        wide.budget.set_past_run_line(false);
        wide.budget.set_past_group_line(true);
        reader.query_sql(WIDE_TEXT_FILTER).expect("plans");
        assert_eq!(kept_and_held(&sections), (0, 0), "keeps no group");
        let before = decodes(&sections);
        reader.query_sql(WIDE_TEXT_FILTER).expect("plans");
        assert_eq!(
            decodes(&sections),
            before,
            "the column's runs are kept, so the next statement decodes nothing"
        );

        wide.budget.set_past_group_line(false);
        reader.query_sql(WIDE_TEXT_FILTER).expect("plans");
        assert_eq!(decodes(&sections), before, "nor under the line");
    }
    /// With memory to spare, a handle decodes each part's group once, as main does: statements
    /// on other columns of a group already read decode nothing, and repeating any decodes nothing.
    #[test]
    fn with_memory_to_spare_each_parts_group_is_decoded_once() {
        let wide = wide_table(WIDE_TINY_BUDGET_BYTES);
        assert_each_parts_group_is_decoded_once(&wide.table);
    }

    /// The same on a handle with no metadata cache, which reads each section from storage by its
    /// header: its groups count against the process, which has memory to spare.
    #[test]
    fn with_memory_to_spare_a_handle_with_no_metadata_cache_decodes_each_parts_group_once() {
        let wide = wide_table(WIDE_ROOMY_BUDGET_BYTES);
        let table = Supertable::open(wide_options(Arc::clone(&wide.storage))).expect("open");
        assert_each_parts_group_is_decoded_once(&table);
    }

    /// [`with_memory_to_spare_each_parts_group_is_decoded_once`] on `table`.
    fn assert_each_parts_group_is_decoded_once(table: &Supertable) {
        let reader = table.reader().expect("reader");
        let sections = sections_of(table);
        assert!(!sections.is_empty(), "the sections are read cold");
        reader.query_sql(WIDE_TEXT_FILTER).expect("plans");
        let text = decodes(&sections);
        assert!(text > 0, "the text group is read");
        reader.query_sql(WIDE_OTHER_TEXT_FILTER).expect("plans");
        assert_eq!(
            decodes(&sections),
            text,
            "another text column: its group is decoded"
        );
        reader.query_sql(WIDE_INT_FILTER).expect("plans");
        let both = decodes(&sections);
        assert!(both > text, "the integer group is read");
        assert_eq!(run_count(table, WIDE_TEXT_COUNT), WIDE_TEXT_COUNT_ROWS);
        for sql in [WIDE_TEXT_FILTER, WIDE_OTHER_TEXT_FILTER, WIDE_INT_FILTER] {
            reader.query_sql(sql).expect("plans");
        }
        let again = decodes(&sections);
        assert_eq!(
            again - both,
            0,
            "nothing is decoded twice, the count's groups included"
        );
        for section in &sections {
            assert!(section.group_decodes() > 0);
            assert_eq!(
                section.group_decodes(),
                section.kept_groups(),
                "each group of a part decoded once, and kept"
            );
        }
        assert_eq!(kept_and_held(&sections).1, 0, "and nothing is held after");
    }

    /// The bytes of one part's groups `sql` reads on a fresh wide table, and of all of them: kept
    /// with room for all, so the most decoded at once is every group.
    fn one_parts_groups(sql: &str) -> (u64, u64) {
        let probe = wide_table(WIDE_ROOMY_BUDGET_BYTES);
        probe.budget.reset_peak_decoded_bytes();
        probe
            .table
            .reader()
            .expect("reader")
            .query_sql(sql)
            .expect("runs");
        let parts = sections_of(&probe.table).len() as u64;
        let all = probe.budget.peak_decoded_bytes();
        (all.div_ceil(parts), all)
    }

    /// The most a statement past the group line `line` may hold decoded at once, over parts of
    /// `part` bytes read on `threads` threads: the line; the warm-up's tasks, a section each; one
    /// part for the statement's walk; and when it prunes, the streamed prune's runs, each at most
    /// [`PRUNE_CHUNK_GROUP_BYTES`] or one section.
    fn held_past_the_line(line: u64, part: u64, threads: u64, prunes: bool) -> u64 {
        let prune = match prunes {
            true => threads * (PRUNE_CHUNK_GROUP_BYTES as u64).max(part),
            false => 0,
        };
        line + prune + threads * part + part
    }

    /// A cold wide table for `sql`, of more parts than the loads in flight can hold, whose process
    /// reaches the group line [`PARTS_UNDER_THE_LINE`] parts in, read through the production line
    /// math; with the line, and the most `sql` may hold at once past it ([`held_past_the_line`]).
    fn crossing_table(sql: &str, prunes: bool) -> (WideTable, u64, u64) {
        let threads = available_parallelism().map_or(1, |n| n.get());
        let (part, _) = one_parts_groups(sql);
        let line = PARTS_UNDER_THE_LINE * part;
        let parts = PARTS_UNDER_THE_LINE as usize + CROSSING_PARTS_PER_THREAD * (threads + 1);
        let bound = held_past_the_line(line, part, threads as u64, prunes);
        let all = part * parts as u64;
        assert!(
            prunes || bound < all,
            "{sql}: the bound {bound} is under all {all}"
        );
        let wide = wide_table_of(WIDE_ROOMY_BUDGET_BYTES, parts);
        // The line is the limit less the budget; nothing else resident.
        wide.budget
            .set_memory_reading(WIDE_ROOMY_BUDGET_BYTES + line, 0);
        (wide, line, bound)
    }

    /// A cold `sql` crossing the group line ([`crossing_table`]): it keeps groups until the line
    /// and none past it, the most it decodes at once stays within [`held_past_the_line`], a
    /// second run keeps nothing more, and it holds nothing after. Its rows.
    fn assert_crossing_the_group_line_keeps_nothing_past_it(
        sql: &str,
        prunes: bool,
    ) -> Vec<RecordBatch> {
        let (wide, line, bound) = crossing_table(sql, prunes);
        let sections = sections_of(&wide.table);
        let reader = wide.table.reader().expect("reader");
        wide.budget.reset_peak_decoded_bytes();
        let rows = reader.query_sql(sql).expect("runs");
        let peak = wide.budget.peak_decoded_bytes();
        assert!(
            peak <= bound,
            "{sql}: decoded {peak} at once, past the line {line} by more than the loads in flight: {bound}"
        );
        let (kept, held) = kept_and_held(&sections);
        assert_eq!(held, 0, "{sql}: nothing held after");
        assert!(kept > 0, "{sql}: groups are kept up to the line");
        let decoded = decodes(&sections);
        assert!(kept < decoded, "{sql}: and none past it");
        reader.query_sql(sql).expect("runs again");
        assert_eq!(
            kept_and_held(&sections),
            (kept, 0),
            "{sql}: past the line, a second run keeps nothing more"
        );
        rows
    }

    /// The covered count over every section's value counts, read table-wide while it is planned.
    #[test]
    fn a_count_crossing_the_group_line_keeps_nothing_past_it() {
        let rows = assert_crossing_the_group_line_keeps_nothing_past_it(WIDE_TEXT_COUNT, false);
        let count = rows[0]
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .expect("count column is Int64")
            .value(0);
        assert_eq!(count, WIDE_TEXT_COUNT_ROWS);
    }

    /// A filter's plan, through the streamed prune.
    #[test]
    fn a_filter_plan_crossing_the_group_line_keeps_nothing_past_it() {
        assert_crossing_the_group_line_keeps_nothing_past_it(WIDE_TEXT_FILTER, true);
    }

    /// Sections a cancelled statement's table is written as, per thread a load reads on: more
    /// than one per task, so a load that read on past the cancel would show it.
    const CANCEL_SECTIONS_PER_THREAD: usize = 4;
    /// Longest a cancelled statement may take to return.
    const CANCEL_RETURNS_WITHIN: Duration = Duration::from_secs(10);
    /// How long the loads must go without a decode, once released, to count as ended.
    const LEFT_RUNNING_QUIET: Duration = Duration::from_millis(200);
    /// Longest the test waits for them to end.
    const LEFT_RUNNING_ENDS_WITHIN: Duration = Duration::from_secs(10);
    /// How often that wait looks.
    const LEFT_RUNNING_POLL: Duration = Duration::from_millis(1);
    /// The name the in-memory catalog gives a cancelled statement's table.
    const CANCELLED_TABLE: &str = "wide";

    /// `sql` run on `wide` through a connection and cancelled once its loads have read a section,
    /// in a process with no memory limit. With `returns_while_parked`, the call must return
    /// cancelled while the loads are still held at the gate; otherwise they are released at the
    /// cancel. Returns the call's result, once the loads it left running have ended, and the
    /// sections decoded when it was cancelled.
    fn cancelled_mid_load(
        wide: &WideTable,
        sections: &[Arc<SummariesSection>],
        sql: &str,
        returns_while_parked: bool,
    ) -> (Result<Vec<RecordBatch>, InfinoError>, usize) {
        let gate = Gate::over(sections);
        let db = connect("memory://").expect("connect");
        db.register_for_test(CANCELLED_TABLE, wide.table.clone());
        let cancel = QueryCancel::new();
        let (sent, returned) = mpsc::channel();
        let (running, cancelling) = (db.clone(), cancel.clone());
        let sql = sql.replace("supertable", CANCELLED_TABLE);
        let worker = spawn(move || {
            let _ = sent.send(running.query_sql_cancellable(&sql, &cancelling));
        });
        gate.wait_for_a_read();
        let at_cancel = decodes(sections);
        cancel.cancel();
        if !returns_while_parked {
            gate.open();
        }
        let result = returned.recv_timeout(CANCEL_RETURNS_WITHIN);
        // The call can return before the aborted statement task is dropped, and that drop raises
        // the loads' stop flag. A parked load waits for that flag, so the loads must leave while
        // the gate is still shut.
        let left = wait_for_left_running_work(sections, &gate);
        gate.open();
        worker.join().expect("the query thread");
        // Whatever the open released is counted before the caller measures.
        wait_for_left_running_work(sections, &gate);
        assert!(
            left,
            "parked loads did not leave: the stop flag was not raised when the statement was \
             dropped"
        );
        (result.expect("the cancelled statement returns"), at_cancel)
    }

    /// A cold filter's plan cancelled while its streamed prune loads a part's groups: its loads
    /// run as tasks of the statement, so the call returns while they read, and each finishes the
    /// section it is on and reads no other, holding nothing after.
    #[test]
    fn a_filter_plan_cancelled_mid_load_reads_no_further_section() {
        let threads = available_parallelism().map_or(1, |n| n.get());
        let wide = wide_table_of(
            WIDE_ROOMY_BUDGET_BYTES,
            CANCEL_SECTIONS_PER_THREAD * threads,
        );
        let sections = sections_of(&wide.table);
        let (result, at_cancel) = cancelled_mid_load(&wide, &sections, WIDE_TEXT_FILTER, true);
        assert!(
            matches!(result, Err(InfinoError::Cancelled(_))),
            "got {result:?}"
        );
        // Each load under way at the cancel finishes at most the section it is on.
        let read = decodes(&sections);
        assert!(
            read <= at_cancel + threads,
            "{read} of {} sections read, {at_cancel} at the cancel: a load read on past it",
            sections.len()
        );
        assert_eq!(kept_and_held(&sections).1, 0, "nothing held after");
    }

    /// A cold count cancelled while it warms the value counts it is answered from: that warm-up
    /// blocks inside planning and runs to its end, as on main, but past the group line it keeps
    /// nothing more, so the most decoded at once stays within [`held_past_the_line`]. It holds
    /// nothing after, and the count asked again is right.
    #[test]
    fn a_count_cancelled_mid_load_stays_within_the_group_line() {
        let (wide, line, bound) = crossing_table(WIDE_TEXT_COUNT, false);
        let sections = sections_of(&wide.table);
        wide.budget.reset_peak_decoded_bytes();
        let (result, _) = cancelled_mid_load(&wide, &sections, WIDE_TEXT_COUNT, false);
        assert!(
            matches!(result, Err(InfinoError::Cancelled(_))),
            "got {result:?}"
        );
        let peak = wide.budget.peak_decoded_bytes();
        assert!(
            peak <= bound,
            "decoded {peak} at once, past the line {line} by more than the loads in flight: {bound}"
        );
        assert_eq!(kept_and_held(&sections).1, 0, "nothing held after");
        let rows = wide
            .table
            .reader()
            .expect("reader")
            .query_sql(WIDE_TEXT_COUNT)
            .expect("the count");
        let count = rows[0]
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .expect("count column is Int64")
            .value(0);
        assert_eq!(count, WIDE_TEXT_COUNT_ROWS);
    }

    /// Wait for the loads a cancelled statement left running to end: none at `gate`, no group
    /// held in `sections`, and no decode for [`LEFT_RUNNING_QUIET`]; at most
    /// [`LEFT_RUNNING_ENDS_WITHIN`]. Whether they ended by then.
    fn wait_for_left_running_work(sections: &[Arc<SummariesSection>], gate: &Gate) -> bool {
        let deadline = Instant::now() + LEFT_RUNNING_ENDS_WITHIN;
        let mut last = (decodes(sections), Instant::now());
        while Instant::now() < deadline {
            let now = decodes(sections);
            if now != last.0 {
                last = (now, Instant::now());
            }
            if gate.idle()
                && kept_and_held(sections).1 == 0
                && last.1.elapsed() >= LEFT_RUNNING_QUIET
            {
                return true;
            }
            sleep(LEFT_RUNNING_POLL);
        }
        false
    }
}
