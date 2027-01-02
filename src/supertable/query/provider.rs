// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! `SupertableProvider` — a DataFusion [`TableProvider`] that owns
//! superfile selection and hands the rest to DataFusion.
//!
//! ## Two-tier pruning
//!
//! This is the SQL counterpart to the dedicated BM25 / vector
//! entry points: **infino decides which superfiles are relevant;
//! DataFusion executes over them.** Concretely, [`scan`] performs
//! two tiers of skipping:
//!
//!   1. **Superfile skip (infino).** The `WHERE` clause's simple
//!      `column <op> literal` conjuncts are lowered to
//!      [`ScalarPredicate`]s and run through
//!      [`scalar_skip`] against each superfile's persisted
//!      `scalar_stats` min/max. Definitely-irrelevant superfiles
//!      are dropped before any bytes are decoded. This is the same
//!      manifest-level skip philosophy as `fts_bloom_skip` /
//!      `vector_centroid_skip`.
//!   2. **Row-group / page skip (DataFusion).** The surviving
//!      superfiles' Parquet bytes are exposed to a DataFusion
//!      `ParquetSource` via an in-memory object store. DataFusion's
//!      own filter pushdown hands the `FilterExec` predicate to that
//!      source, where `PruningPredicate` prunes row groups and pages.
//!      A predicate the index could not bound runs in DataFusion's
//!      `FilterExec` above the scan, or as a Parquet row filter under
//!      `ORDER BY ... LIMIT` or a plain `LIMIT` (`RowFilterUnderTopK`).
//!      We deliberately do **not** reimplement this commodity layer.
//!
//! Correctness is independent of either tier: every pushed filter
//! but one shape is reported [`TableProviderFilterPushDown::Inexact`],
//! so DataFusion re-applies it in a `FilterExec` above the scan. Both
//! skip tiers are pure *conservative* optimizations — they may keep a
//! non-matching superfile/row group, never drop a matching one.
//!
//! The one shape, `col ILIKE '%word%'` on a full-text column, is
//! reported [`TableProviderFilterPushDown::Exact`]: the term dictionary
//! decides its rows (see `candidate::exact_contains`), [`scan`] selects
//! exactly those, and no `FilterExec` reads the column for it.
//!
//! ## Why an in-memory object store
//!
//! The reader cache already holds warm superfiles as resident Parquet bytes
//! (`SuperfileReader::parquet_bytes`, an `Arc`-backed `Bytes` — cloning is
//! a refcount bump, not a copy). Registering those bytes into a DataFusion
//! [`InMemory`] object store lets us reuse DataFusion's full `ParquetSource`
//! (lazy row-group decode, projection/limit pushdown, row-group pruning)
//! without adding another object-store implementation.

use std::{
    cmp,
    collections::{BTreeSet, HashMap, HashSet},
    fmt,
    future::Future,
    mem,
    ops::Range,
    slice,
    sync::{Arc, LazyLock, Mutex, OnceLock, PoisonError, atomic},
    time::Instant,
};

use arrow::compute::{SortOptions, cast, concat, sort_to_indices};
use arrow_array::{Array, ArrayRef, RecordBatch, StringArray, cast::AsArray};
use arrow_schema::{DataType, Field, Schema, SchemaRef};
use async_trait::async_trait;
use bytes::Bytes;
use dashmap::DashMap;
use datafusion::{
    catalog::{Session, TableProvider},
    common::{
        Column, ColumnStatistics, DFSchema, Statistics,
        runtime::SpawnedTask,
        stats::Precision,
        tree_node::{TreeNode, TreeNodeRecursion},
    },
    datasource::{
        listing::PartitionedFile,
        memory::MemorySourceConfig,
        physical_plan::{
            FileScanConfigBuilder, ParquetFileReaderFactory, ParquetSource,
            parquet::ParquetAccessPlan,
        },
        source::DataSourceExec,
    },
    error::{DataFusionError, Result as DfResult},
    execution::{SessionState, context::ExecutionProps, object_store::ObjectStoreUrl},
    logical_expr::{
        BinaryExpr, Expr, Like, Operator, TableProviderFilterPushDown, TableType,
        physical_planning_context::PhysicalPlanningContext,
        utils::{conjunction, split_binary, split_conjunction},
    },
    object_store::path::Path as ObjPath,
    physical_expr::{create_physical_expr, expressions::Column as PhysicalColumn},
    physical_plan::{
        ExecutionPlan, collect,
        empty::EmptyExec,
        filter::FilterExec,
        metrics::ExecutionPlanMetricsSet,
        projection::{ProjectionExec, ProjectionExpr},
        union::UnionExec,
    },
    scalar::ScalarValue,
};
use futures::{
    FutureExt, StreamExt,
    future::{BoxFuture, join, join_all, try_join_all},
    stream,
};
use object_store::ObjectStore as OsObjectStore;
use parquet::{
    arrow::{
        arrow_reader::{
            ArrowReaderOptions, ParquetRecordBatchReaderBuilder, RowSelection, RowSelector,
        },
        async_reader::AsyncFileReader,
    },
    basic::Type as PhysicalType,
    errors::{ParquetError, Result as ParquetResult},
    file::metadata::{ColumnChunkMetaData, ParquetMetaData},
};
use rayon::ThreadPool;
use roaring::RoaringBitmap;
use tokio::{
    sync::{OnceCell, Semaphore},
    try_join,
};
use tokio_util::sync::CancellationToken;
use tracing::{Instrument, debug, warn};
use uuid::Uuid;

#[cfg(test)]
use crate::supertable::{manifest::ColumnStats, query::provider::tests::FOLDED_FROM_COPIES};
use crate::{
    memory::stop::{Stopped, current as current_stop},
    runtime_bridge::run_on_pool_unless_blocking,
    runtime_metrics::op_stats::{self, timed_section},
    storage::StorageProvider,
    superfile::{
        ReadError, SuperfileReader,
        builder::FLAGS_COLUMN,
        error::FtsError,
        format::footer::DATA_PAGE_ROW_LIMIT,
        fts::{
            fuzzy_term::FuzzyTerm,
            fuzzy_word::FuzzyWord,
            json_path::{
                POSITIONS_REVISION, PathStep, UNINDEXED_TERM, any_element_term, encode_path,
                listed_in_term_index,
            },
            reader::{
                BoolMode, ContainsRows, MatchWork, POOL_MIN_POSTING_MASS, QueryDict, TermPattern,
            },
            tokenize::{STANDARD_TOKENIZER, Tokenizer, unique_tokens},
            word_pattern::WordPattern,
        },
        id_space::Admitted,
        json_paths_scan::PathStats,
        range::KeyKind,
        reader::{ColumnShape, ScanShape},
    },
    supertable::{
        SuperfileEntry, SupertableReader,
        error::QueryError,
        handle::WeakReader,
        manifest::{
            FoldedStats, ManifestSnapshot, ScalarStats, SectionWalkHold, SlimColumnStats,
            add_sum_arrays, hll::HllSketch, list::ScalarValueCounts, term_index::postings_of,
            warm_section_groups, warm_section_groups_blocking,
        },
        query::{
            SuperfileHit,
            candidate::{
                BranchesByWord, CandidatePlan, ExactContains, ExactFilter, ExactText, LeafKind,
                PoolFile, RangeColumns, Resolved, SelectionGate, SetSpace, TermMemos,
                distinct_by_key, exact_filter, exact_range, like_prune_leaves, lowercased_column,
                negation_covered, range_covers, scalar_str, single_range,
            },
            covered_agg::{
                LiveTermCounts, is_keyword_column, not_null_column, term_count_inputs_of,
                term_counts_worth_reading,
            },
            deleted_stats::DeletedStatsCache,
            df_object_store::{StreamedSource, SuperfileObjectStore},
            dispatch::tag_hits,
            exec::{
                cached_scan_exec::{
                    CachedFile, CachedScanExec, RowGroupFilter, VIEW_BYTES_PER_ROW, as_scan_type,
                    has_columns, projected_schema,
                },
                columnless_rows_exec::ColumnlessRowsExec,
                common::{
                    BoundPredicate, PushedPredicate, hit_output_schema, take_file_columns,
                    try_join_tasks, unqualified,
                },
                metered_exec::MeteredExec,
            },
            fts::{
                IndexedSuperfile, LocatedTerms, PlanLocations, index_locations_for,
                memos_from_plan_locations, memos_from_plan_locations_except, plan_locations_for,
            },
            group_counts::GroupCounts,
            json_index::{json_prune_leaves, reads_path_value, spells_position},
            nan_bounds::{float_columns, without_nan_blind_bounds},
            prune::{PruneLeaf, select_superfiles_with},
            range_counts::{RangeBucket, RangeCounts},
            read_ahead::{ReadAhead, ScanReadAhead},
            schema_adapter::TableExprAdapterFactory,
            skip::{ColumnTypeGuard, ScalarOp, ScalarPredicate},
            sorted::{MAX_WALKED_ROWS, by_key_then_id},
            sql::{NamedColumns, SqlSchemas, StatementStores},
            superfile_reader::{
                OpenTierCounts, superfile_reader_in_memory, superfile_reader_tiered,
            },
            text_match::{FuzzyExpansions, text_match_call, text_match_terms},
            typed_path_agg::{TYPED_FUNCTIONS, TYPED_STATS_OPENS, TypedCall},
            value_count_carry::ValueCountCarry,
        },
        reader_cache::{
            DiskCacheStore, OpenTier, ReadIntent, SuperfileReaderCache,
            block_source::ArmingStatement, disk::HeapBudget,
        },
        schema::{ColumnIndex, DECIMAL128_PRECISION, DECIMAL128_SCALE, FieldId},
        tombstones::SidecarCache,
    },
    utils::{
        join::try_join_bounded,
        trace::{self, detail_span, tiered_span},
    },
};

/// Logical name the supertable is registered under in the
/// DataFusion `SessionContext`; callers reference it as
/// `FROM supertable`.
pub(crate) const TABLE_NAME: &str = "supertable";

/// Message for a scan that needs its table's reader after the table closed.
const TABLE_CLOSED_MSG: &str = "the table was closed while a query read it";

/// What one scan's copies of its files' column statistics may hold, as a fraction of the
/// planning share: `1 / DERIVED_STATS_SHARE_DIVISOR` of it. A file whose copy would pass it is
/// walked, as with no copy.
const DERIVED_STATS_SHARE_DIVISOR: u64 = 8;

/// Object-store URL *prefix* the surviving superfiles are registered under
/// for a scan. The authority is arbitrary — only a key into the session's
/// object-store registry — but it must be **unique per provider**: a
/// multi-table catalog query (`Connection::query_sql`) registers several
/// providers into one DataFusion session, and a shared key would let one
/// table's store overwrite another's, so the shadowed table's superfiles
/// would read "not found". A process-global counter makes each provider's
/// URL distinct while staying stable across that provider's own scans (so
/// the cached single-table session re-registers the same key, no growth).
const SUPERFILE_STORE_URL_PREFIX: &str = "superfile://supertable-";

/// Monotonic source of per-provider object-store authorities.
static STORE_URL_SEQ: atomic::AtomicU64 = atomic::AtomicU64::new(0);

/// An object-store registry key no other provider holds.
fn unique_store_url() -> ObjectStoreUrl {
    let seq = STORE_URL_SEQ.fetch_add(1, atomic::Ordering::Relaxed);
    ObjectStoreUrl::parse(format!("{SUPERFILE_STORE_URL_PREFIX}{seq}/"))
        .expect("invariant: a counter-derived store URL is always valid")
}

/// One immutable superfile's query-independent Parquet scan inputs.
///
/// A provider is already pinned to one manifest, so these values cannot change
/// during its lifetime. Caching them avoids reopening every surviving
/// superfile, recreating byte-source wrappers, and rebuilding row-group counts
/// on every SQL statement.
struct PreparedScanFile {
    reader: Arc<SuperfileReader>,
    path: ObjPath,
    size: u64,
    /// Rows per row group, where the row groups end and each column's size: one copy per file,
    /// shared through its reader ([`SuperfileReader::scan_shape`]).
    shape: Arc<ScanShape>,
    /// The footer row-group and page pruning read: the file's own, without
    /// the bounds that leave out a float column's NaNs
    /// ([`without_nan_blind_bounds`]), one copy per superfile shared through
    /// its reader ([`SuperfileReader::scan_footer`]).
    footer: Arc<ParquetMetaData>,
    /// Which cache tier the first open of this file was served from. A
    /// later scan of the same provider reuses the prepared file and reports
    /// the same tier: what it paid, not what it would pay now.
    tier: OpenTier,
}

impl PreparedScanFile {
    /// The file's Arrow schema as its reader parsed it at open, for the scan to read the file by:
    /// parsing a wide table's from the footer costs more than a small statement's rows. `None`
    /// when the footer also lists typed JSON path columns, which only its own schema describes.
    fn arrow_schema(&self) -> Option<SchemaRef> {
        let stored = self.footer.file_metadata().schema().get_fields().len();
        let schema = self.reader.schema();
        (stored == schema.fields().len()).then(|| Arc::clone(schema))
    }

    /// The decoded bytes this file keeps while a statement holds it: its page-indexed footer, and
    /// the scan footer when its reader keeps one apart, which is that footer less a few bounds and
    /// so counted at the same size. Read off the file's scan shape, so a statement over thousands
    /// of files does not walk each footer to size it.
    fn metadata_bytes(&self) -> u64 {
        let copies = 1 + u64::from(self.reader.keeps_scan_footer(&self.footer));
        self.shape.footer_bytes * copies
    }

    /// The bytes `columns` take in this file before compression; `None` when the file stores one
    /// of them under another name, or not at all.
    fn stored_bytes(&self, columns: &HashSet<&str>) -> Option<u64> {
        columns
            .iter()
            .map(|column| Some(self.shape.columns.get(*column)?.bytes))
            .sum()
    }

    /// The average data pages of `columns` in this file; `None` when the
    /// page index names none of them.
    fn pages_per_column(&self, columns: &[&str]) -> Option<u64> {
        let pages: Vec<u64> = columns
            .iter()
            .filter_map(|column| self.shape.columns.get(*column)?.pages)
            .collect();
        (!pages.is_empty()).then(|| pages.iter().sum::<u64>() / pages.len() as u64)
    }
}

/// Register an opened superfile with the scan's store and footers, which
/// DataFusion's Parquet opener reads it through, and describe it for the
/// scan. The footer registered is the one pruning may read
/// ([`without_nan_blind_bounds`]).
fn prepare_scan_file(
    scan_store: &SuperfileObjectStore,
    scan_footers: &ScanFooters,
    entry: &SuperfileEntry,
    reader: Arc<SuperfileReader>,
    tier: OpenTier,
    parquet_meta: Arc<ParquetMetaData>,
    statistics: bool,
    derived: Option<&DerivedStats>,
    stop: Option<&CancellationToken>,
) -> DfResult<Arc<PreparedScanFile>> {
    let prepared =
        describe_scan_file(entry, reader, tier, parquet_meta, statistics, derived, stop)?;
    register_scan_file(scan_store, scan_footers, &prepared);
    Ok(Arc::new(prepared))
}

/// Describe an opened superfile for the scan, without registering it: what
/// [`prepare_scan_file`] hands the scan, before the scan holds it.
fn describe_scan_file(
    entry: &SuperfileEntry,
    reader: Arc<SuperfileReader>,
    tier: OpenTier,
    parquet_meta: Arc<ParquetMetaData>,
    statistics: bool,
    derived: Option<&DerivedStats>,
    stop: Option<&CancellationToken>,
) -> DfResult<PreparedScanFile> {
    let path = ObjPath::from(entry.storage_path());
    let size = reader.byte_source().size();
    let shape = reader.scan_shape(|| scan_shape(&reader, &parquet_meta));
    let footer = scan_footer_of(entry, &reader, parquet_meta, statistics, derived, stop)?;
    Ok(PreparedScanFile {
        reader,
        path,
        size,
        shape,
        footer,
        tier,
    })
}

/// Register `prepared` with the scan's store and footers, which hold it until the statement ends.
fn register_scan_file(
    scan_store: &SuperfileObjectStore,
    scan_footers: &ScanFooters,
    prepared: &PreparedScanFile,
) {
    scan_store.insert_source(prepared.path.clone(), prepared.reader.byte_source());
    scan_footers.insert(
        prepared.path.clone(),
        Arc::new(ScanFooter::new(
            Arc::clone(&prepared.footer),
            Arc::clone(&prepared.shape.columns),
        )),
    );
}

/// Work out what a scan needs from `parquet_meta`, the page-indexed footer of `reader`'s file:
/// rows per row group, where the row groups end, and each column's size.
fn scan_shape(reader: &SuperfileReader, parquet_meta: &ParquetMetaData) -> ScanShape {
    ScanShape {
        row_counts: row_counts(parquet_meta),
        rows_end: rows_end(reader, parquet_meta),
        columns: column_shapes(parquet_meta),
        footer_bytes: parquet_meta.memory_size() as u64,
    }
}

/// Rows per row group of the file `meta` describes.
fn row_counts(meta: &ParquetMetaData) -> Arc<[u32]> {
    meta.row_groups()
        .iter()
        .map(|row_group| row_group.num_rows() as u32)
        .collect()
}

/// The size of each column of `meta`, by name, summed over its parts and row groups.
fn column_shapes(meta: &ParquetMetaData) -> Arc<HashMap<String, ColumnShape>> {
    let mut columns: HashMap<String, ColumnShape> = HashMap::new();
    for (leaf, descriptor) in meta
        .file_metadata()
        .schema_descr()
        .columns()
        .iter()
        .enumerate()
    {
        let Some(name) = descriptor.path().parts().first() else {
            continue;
        };
        let column = columns.entry(name.clone()).or_default();
        let mut largest = 0;
        for (row_group, chunks) in meta.row_groups().iter().enumerate() {
            column.bytes += chunks.column(leaf).uncompressed_size().max(0) as u64;
            largest = largest.max(decoded_bytes(chunks.column(leaf), chunks.num_rows()));
            if let Some(pages) = meta
                .page_index()
                .and_then(|index| index.page_locations(row_group, leaf))
            {
                *column.pages.get_or_insert_default() += pages.len() as u64;
            }
        }
        column.largest_row_group_bytes += largest;
    }
    Arc::new(columns)
}

/// An estimate of what `chunk`, one column part of a row group of `rows` rows, takes decoded: its
/// bytes before compression, or what its values take as Arrow holds them if that is more, as it
/// is for a dictionary column, which the cache holds as plain values. A string or binary column's
/// values are their full length as the footer records it, and a file written without that keeps
/// the estimate from its stored bytes. A string or binary column also takes a view's bytes a row.
fn decoded_bytes(chunk: &ColumnChunkMetaData, rows: i64) -> u64 {
    let (values, views) = if chunk.column_type() == PhysicalType::BYTE_ARRAY {
        let views = VIEW_BYTES_PER_ROW as u64 * rows.max(0) as u64;
        (chunk.unencoded_byte_array_data_bytes().unwrap_or(0), views)
    } else {
        (chunk.num_values() * fixed_width(chunk), 0)
    };
    chunk.uncompressed_size().max(values).max(0) as u64 + views
}

/// The bytes one value of `chunk` takes decoded when its Parquet type has a
/// fixed width: that width, `INT96` as an `i64` timestamp, and fixed-length
/// bytes at least a decimal's 16. A decimal stored as an `INT32` or `INT64`,
/// or in more than 16 bytes, counts at its stored width, though Arrow decodes
/// it to 16 or 32 bytes. 0 for booleans,
/// which Arrow packs into bits, and for strings and binary, whose values vary
/// in length. It is counted for each of the chunk's values, nulls included,
/// since Arrow keeps a slot for each null too.
fn fixed_width(chunk: &ColumnChunkMetaData) -> i64 {
    let width = match chunk.column_type() {
        PhysicalType::INT32 | PhysicalType::FLOAT => size_of::<i32>(),
        PhysicalType::INT64 | PhysicalType::DOUBLE | PhysicalType::INT96 => size_of::<i64>(),
        PhysicalType::FIXED_LEN_BYTE_ARRAY => usize::try_from(chunk.column_descr().type_length())
            .unwrap_or(0)
            .max(size_of::<i128>()),
        PhysicalType::BOOLEAN | PhysicalType::BYTE_ARRAY => 0,
    };
    width as i64
}

/// The footer a scan of `entry` hands DataFusion: `parquet_meta`, the page-indexed footer of
/// `reader`'s file, without the bounds pruning must not trust ([`without_nan_blind_bounds`]).
///
/// Derived once per superfile and kept on its reader: it depends only on the footer and this
/// superfile's own manifest bounds, which never change, so the provider every query builds shares
/// the first one. A handle that could not read the bounds sees none, and derives a copy of its own
/// rather than keep that one for handles that can. A snapshot without `statistics` keeps the file's
/// own footer and copies nothing: it serves only scans with no filter (`scan` reads them before any
/// other).
///
/// A derive in this call that decodes the part's groups copies the statistics `derived` wants of
/// them, for the scan's statistics fold, which would otherwise decode the same groups again.
///
/// A statement refused or cancelled while this derives (`stop`) ends it at the next group: the
/// derive returns the stop, and nothing is kept or copied.
fn scan_footer_of(
    entry: &SuperfileEntry,
    reader: &SuperfileReader,
    parquet_meta: Arc<ParquetMetaData>,
    statistics: bool,
    derived: Option<&DerivedStats>,
    stop: Option<&CancellationToken>,
) -> DfResult<Arc<ParquetMetaData>> {
    let bounds = |column| {
        entry
            .scalar_stats
            .column(column)
            .and_then(|stats| stats.min_max_values())
    };
    let footer = if !statistics {
        parquet_meta
    } else if entry.scalar_stats.is_unavailable() {
        // Derived here, not kept on the reader: a group that could not be
        // read gives no bounds.
        without_nan_blind_bounds(parquet_meta, bounds)?
    } else {
        reader.scan_footer(
            parquet_meta,
            |indexed| {
                #[cfg(test)]
                derive_stops::derived(entry.superfile_id, stop.is_some());
                // A stopped statement derives nothing, even where it would read no group.
                if stop.is_some_and(CancellationToken::is_cancelled) {
                    return Err(Stopped.into());
                }
                let floats = float_columns(&indexed);
                // Past the group line a cached section reads float bounds from their blocks alone,
                // so no group is decoded and nothing is copied for the fold. A column whose runs are
                // kept reads for free, so it goes through the hold with the rest. No float column is
                // ever recorded constant (`ConstantColumns::of_stats`), so each one this file
                // holds has its row in the section.
                let sliced = match &entry.scalar_stats {
                    ScalarStats::Section { section, row, .. } => {
                        section.float_bounds_of(*row, &floats)
                    }
                    _ => HashMap::new(),
                };
                let rest: Vec<FieldId> = floats
                    .iter()
                    .copied()
                    .filter(|column| !sliced.contains_key(column))
                    .collect();
                let bounds = |column| match sliced.get(&column) {
                    Some(sliced) => sliced.clone(),
                    None => bounds(column),
                };
                if rest.is_empty() && !sliced.is_empty() {
                    return Ok(without_nan_blind_bounds(indexed, bounds)?);
                }
                // Held for the derive, which reads every float column's bounds: past the group
                // line no group is kept, and each read would decode the part's groups again.
                // Asked before the hold: under the group line it keeps the groups it reads, which
                // then read as kept.
                let to_copy = derived.and_then(|derived| derived.to_copy(entry, &rest));
                let _held = match &entry.scalar_stats {
                    ScalarStats::Section { section, .. } => {
                        Some(section.hold_groups_for(&rest, stop)?)
                    }
                    _ => None,
                };
                if let (Some(derived), Some(columns)) = (derived, to_copy) {
                    derived.record(entry, columns);
                }
                Ok::<_, DataFusionError>(without_nan_blind_bounds(indexed, bounds)?)
            },
            // A group read while deriving that failed: the same.
            || !entry.scalar_stats.is_unavailable(),
        )?
    };
    // The typed JSON paths' columns, which the scan reads in place of the
    // JSON functions where the file answers them from one.
    Ok(reader.with_typed_paths(footer))
}

/// The column statistics one scan's footer derives copy out of the groups they decode, for the
/// scan's own statistics fold: past the group line those groups are not kept, and the fold
/// would decode them a second time. Built per scan, dropped with it, and bounded by `cap`.
pub(crate) struct DerivedStats {
    /// The columns the scan's statistics read.
    wanted: HashSet<FieldId>,
    /// The bytes the copies may hold.
    cap: usize,
    recorded: Mutex<RecordedStats>,
    /// Set once a copy would have passed the cap: later files build none.
    full: atomic::AtomicBool,
    /// How many column copies were built, kept or not.
    #[cfg(test)]
    built: atomic::AtomicUsize,
}

/// The copies a scan's derives made, by superfile.
#[derive(Default)]
pub(crate) struct RecordedStats {
    bytes: usize,
    files: HashMap<Uuid, RecordedFile>,
}

/// One file's copies: a column the file carries no statistics for is `None`.
struct RecordedFile {
    /// The address of the section they were read from, compared in debug builds only.
    section: usize,
    columns: HashMap<FieldId, Option<SlimColumnStats>>,
}

impl DerivedStats {
    /// The columns among `about_to_hold` to copy of `entry`: those the scan's statistics read,
    /// past the group line only, and unless their groups are already kept. Under the line the
    /// hold keeps the groups, and the fold reads kept groups in place. Asked before the caller
    /// holds them.
    fn to_copy(&self, entry: &SuperfileEntry, about_to_hold: &[FieldId]) -> Option<Vec<FieldId>> {
        let ScalarStats::Section { section, .. } = &entry.scalar_stats else {
            return None;
        };
        if !section.heap_budget().past_group_line() {
            return None;
        }
        let columns: Vec<FieldId> = about_to_hold
            .iter()
            .filter(|column| self.wanted.contains(*column))
            .copied()
            .collect();
        (!columns.is_empty() && !section.groups_kept_of(&columns)).then_some(columns)
    }

    /// Copy `columns` of `entry`, whose groups the caller holds, so reading them decodes
    /// nothing. A column whose runs the hold kept is not copied, nor a copy that would pass the
    /// cap, nor anything after one did.
    fn record(&self, entry: &SuperfileEntry, columns: Vec<FieldId>) {
        let ScalarStats::Section { section, .. } = &entry.scalar_stats else {
            return;
        };
        let columns: Vec<FieldId> = columns
            .into_iter()
            .filter(|column| !section.groups_kept_of(&[*column]))
            .collect();
        if columns.is_empty() || self.full.load(atomic::Ordering::Acquire) {
            return;
        }
        let mut bytes = size_of::<RecordedFile>();
        let columns: HashMap<FieldId, Option<SlimColumnStats>> = columns
            .into_iter()
            .filter_map(|column| match entry.scalar_stats.column(column) {
                None => Some((column, None)),
                Some(stats) => stats.slim().map(|slim| {
                    #[cfg(test)]
                    self.built.fetch_add(1, atomic::Ordering::Relaxed);
                    bytes += slim.size();
                    (column, Some(slim))
                }),
            })
            .collect();
        let mut recorded = self.recorded.lock().unwrap_or_else(PoisonError::into_inner);
        if recorded.bytes.saturating_add(bytes) > self.cap {
            self.full.store(true, atomic::Ordering::Release);
            return;
        }
        recorded.bytes += bytes;
        recorded.files.insert(
            entry.superfile_id,
            RecordedFile {
                section: Arc::as_ptr(section) as usize,
                columns,
            },
        );
    }

    /// The copies made so far, taken out.
    fn take(&self) -> RecordedStats {
        mem::take(&mut *self.recorded.lock().unwrap_or_else(PoisonError::into_inner))
    }
}

impl RecordedStats {
    fn is_empty(&self) -> bool {
        self.files.is_empty()
    }

    /// `entry`'s copies, if a derive made them.
    fn of(&self, entry: &SuperfileEntry) -> Option<&HashMap<FieldId, Option<SlimColumnStats>>> {
        let file = self.files.get(&entry.superfile_id)?;
        debug_assert!(
            matches!(&entry.scalar_stats, ScalarStats::Section { section, .. }
                if Arc::as_ptr(section) as usize == file.section),
            "a file's copies come from the section its statistics read"
        );
        Some(&file.columns)
    }

    /// The bytes the copies hold.
    #[cfg(test)]
    fn bytes(&self) -> usize {
        self.bytes
    }
}

/// `entry`'s reader, opened through the cache tiers, and the tier that served it. Opened as a
/// [`ReadIntent::Stream`] read: an open starts no download, and a statement that reads toward
/// whole local copies arms the file instead (see [`download_on_row_read`]).
async fn open_tiered(
    store: &Arc<dyn SuperfileReaderCache>,
    disk_cache: Option<&Arc<DiskCacheStore>>,
    storage: Option<&Arc<dyn StorageProvider>>,
    entry: &SuperfileEntry,
) -> DfResult<(Arc<SuperfileReader>, OpenTier)> {
    superfile_reader_tiered(
        store,
        disk_cache,
        storage,
        &entry.uri,
        &entry.storage_path(),
        entry.subsection_offsets.as_ref(),
        ReadIntent::Stream,
    )
    .await
    .map_err(|e| QueryError::store(e).into())
}

/// `entry`'s reader and its page-indexed footer: `resident` when the caller found the reader in
/// memory (it only lacks its page indexes, so the tiers are not walked again), else opened through
/// the cache tiers.
///
/// The footer is index-complete (column and offset page indexes), loaded through the reader's own
/// byte source. Serving DataFusion a footer-only parse would make its opener fetch the page-index
/// bytes through the metered store on predicated scans, but only for lazily-opened readers, making
/// `sql_page_bytes` depend on reader-cache state.
async fn open_indexed(
    store: &Arc<dyn SuperfileReaderCache>,
    disk_cache: Option<&Arc<DiskCacheStore>>,
    storage: Option<&Arc<dyn StorageProvider>>,
    entry: &SuperfileEntry,
    resident: Option<(Arc<SuperfileReader>, OpenTier)>,
) -> DfResult<(Arc<SuperfileReader>, OpenTier, Arc<ParquetMetaData>)> {
    let (reader, tier) = match resident {
        Some(resident) => resident,
        None => open_tiered(store, disk_cache, storage, entry).await?,
    };
    let indexed = reader
        .parquet_metadata_with_page_index()
        .await
        .map_err(QueryError::from)?;
    Ok((reader, tier, indexed))
}

/// Count what `entry`'s cached reader keeps decoded against its cache's budget: the parsed footer,
/// topped up to its indexed size when a landing counted it without the page index, and the scan
/// footer once when the reader keeps its own copy, whichever statement first derives it. A scan
/// footer made for one statement alone goes with it, so it is not counted. `parsed_bytes` sizes
/// the parsed footer, and is asked only until a count measured it with its page index.
fn charge_footer(
    disk_cache: Option<&Arc<DiskCacheStore>>,
    entry: &SuperfileEntry,
    reader: &Arc<SuperfileReader>,
    footer: &Arc<ParquetMetaData>,
    parsed_bytes: impl FnOnce() -> u64,
) {
    let Some(cache) = disk_cache else { return };
    // The scan shape the reader keeps beside them (a few fields and a name per column) is left out,
    // so this undercounts it.
    // Until a count measured the footer with its page index (a landing counts it without): a
    // warm statement then pays a load per file, not a cache lookup.
    if !reader.footer_counted_indexed() {
        let grown = reader.footer_charge(parsed_bytes(), true);
        if grown > 0 {
            cache.charge_heap(&entry.uri, reader, grown);
        }
    }
    if !entry.scalar_stats.is_unavailable()
        && reader.keeps_scan_footer(footer)
        && reader.first_scan_footer_heap_count()
    {
        cache.charge_heap(&entry.uri, reader, footer.memory_size() as u64);
    }
}

/// Where a superfile's row groups end, when it is handed to DataFusion as
/// that byte range rather than whole. DataFusion sizes a scan and splits it
/// into byte ranges across partitions by its files' ranges, and a split
/// that holds only index bytes opens the file and reads no row. A superfile
/// carrying a range index, a full-text index or typed JSON paths is handed
/// as its row groups alone, so the index bytes it adds are not counted: a
/// full-text index can
/// outweigh the rows, and counted, it leaves most of a scan's partitions
/// idle. `None` for every other superfile, handed whole.
fn rows_end(reader: &SuperfileReader, parquet_meta: &ParquetMetaData) -> Option<u64> {
    if !reader.has_range_index() && reader.fts().is_none() && !reader.has_typed_paths() {
        return None;
    }
    let end = parquet_meta
        .row_groups()
        .iter()
        .flat_map(|row_group| row_group.columns())
        .map(|chunk| {
            let (start, len) = chunk.byte_range();
            start + len
        })
        .max()
        .unwrap_or(0);
    Some(end)
}

/// Arm `entry` to download whole when a reader first decodes its rows, for the statement
/// `arming` it, one that reads toward whole local copies (see [`SupertableProvider::arming`]).
/// Planning opened the file for its metadata alone, so a file whose metadata or indexes answer
/// the statement is never downloaded, while any decode of its rows while the statement runs, by
/// the scan or any other path, starts the download.
fn download_on_row_read(
    disk_cache: Option<&Arc<DiskCacheStore>>,
    arming: Option<&Arc<ArmingStatement>>,
    entry: &SuperfileEntry,
    storage: Option<&Arc<dyn StorageProvider>>,
) {
    if let (Some(cache), Some(statement)) = (disk_cache, arming) {
        cache.download_on_row_read(&entry.uri, &entry.storage_path(), storage, statement);
    }
}

/// What a scan's planning did with one file that survived pruning.
enum PlanningOpen {
    /// Opened and held to the statement end, with the rows its exact conjuncts select when they
    /// were read as it opened.
    Held(Arc<PreparedScanFile>, Option<EarlyRows>),
    /// Left to the scan to open when it reaches it. The row selection that skips its deleted
    /// rows is made at planning.
    Left {
        /// The tier of planning's open of the file, when planning opened it.
        opened: Option<OpenTier>,
        /// What skipping its deleted rows needs, when it has some.
        deletes: Option<LeftDeletes>,
    },
}

/// What the row selection that skips a left file's deleted rows needs, read once at planning, so
/// the selection the scan gets is over the deletes planning saw.
struct LeftDeletes {
    /// Rows per row group, from the file's footer.
    row_counts: Arc<[u32]>,
    /// The file's deleted rows.
    tombstones: Arc<RoaringBitmap>,
}

/// A map a provider shares across threads, made on its first use: an empty
/// one already allocates a lock for each of its shards, and a statement over
/// few rows may use none.
pub(crate) type LazyMap<K, V> = LazyLock<DashMap<K, V>>;

/// Concurrent first-open coalescing for one immutable superfile.
type PreparedScanCell = Arc<OnceCell<Arc<PreparedScanFile>>>;

/// The files a statement's providers prepared. When the last provider sharing them goes, the
/// statement holds none of their readers, so the cache drops what is over its metadata budget.
struct PreparedFiles {
    /// The statement's prepared files, by superfile.
    files: LazyMap<Uuid, PreparedScanCell>,
    /// Set when a filtered scan prepared its files in a provider of its own (see `with_manifest`).
    /// That provider goes at planning, while the plan still holds them, so this one checks them.
    fallback_prepared: atomic::AtomicBool,
    /// The decoded metadata bytes the prepared files keep (see `count_planned`). A plain scan
    /// stops opening files at planning once this fills the statement's planning share (see
    /// `scan`), so two scans of one table in a statement share one count.
    planned_bytes: atomic::AtomicU64,
    /// The cache whose budget the statement end checks; `None` without a disk cache.
    disk_cache: Option<Arc<DiskCacheStore>>,
}

impl PreparedFiles {
    /// Count `prepared`, just prepared, toward what the statement's planning holds: every file
    /// counts, mapped from disk, cached or streamed uncached, as the statement keeps its footer
    /// and the cache can let it go only once no statement holds it.
    fn count_planned(&self, prepared: &PreparedScanFile) {
        self.planned_bytes
            .fetch_add(prepared.metadata_bytes(), atomic::Ordering::AcqRel);
    }
}

impl Drop for PreparedFiles {
    fn drop(&mut self) {
        // A provider that prepared no file held none, so nothing can have become free: no pass.
        // That also keeps one built and dropped under a table's session lock from starting one.
        let files = LazyLock::get(&self.files).filter(|files| !files.is_empty());
        let held_files = files.is_some() || self.fallback_prepared.load(atomic::Ordering::Acquire);
        if let Some(files) = files {
            files.clear();
        }
        if held_files && let Some(cache) = &self.disk_cache {
            cache.heap_budget().release_over_budget();
        }
    }
}

/// Selectivity gate for the FTS `WHERE` pushdown: only push an index
/// candidate set into the scan when the estimated match count is at
/// most this fraction of the superfile's rows. Above it, matches saturate
/// the Parquet data pages so an index `RowSelection` can't skip any —
/// a plain scan is cheaper than the posting walk + selection overhead.
const PUSHDOWN_MAX_FRACTION: f64 = 0.01;

/// Floor for the gate so the pushdown stays active on small superfiles
/// (where `n_docs * fraction` rounds to ~0). A scan that reads few bytes
/// lowers it (see [`PUSHDOWN_MIN_BYTES_PER_ROW`]).
const PUSHDOWN_MIN_ROWS: u64 = 4096;

/// The stored bytes a scan must read per row an index selects for [`PUSHDOWN_MIN_ROWS`] to hold.
/// At this many, selecting scattered rows adds under a tenth to the scan. Measured on 64 warm
/// superfiles of 16,000 rows, a list keeping 3,840 rows of each: 100 ms through the index against
/// 25 ms scanning a column of a few bytes a row, 420 ms against 355 ms scanning one of 1 KiB a row.
const PUSHDOWN_MIN_BYTES_PER_ROW: u64 = 16 * 1024;

/// Density ceiling that binds even under [`PUSHDOWN_MIN_ROWS`]: when
/// the estimate covers at least this fraction of a superfile's rows, a
/// selection can't skip anything no matter how small the superfile is,
/// so the posting walk + selection build is pure overhead. Measured at
/// 1M docs × 256 superfiles (each under the floor), an all-matching
/// `IN` aggregate ran 2.5× slower through the index path than the
/// plain scan.
const PUSHDOWN_MAX_DENSITY: f64 = 0.5;

/// Most rows an index may select: [`PUSHDOWN_MAX_FRACTION`] of all, at least [`PUSHDOWN_MIN_ROWS`].
fn pushdown_rows(n_docs: u64) -> u64 {
    ((n_docs as f64 * PUSHDOWN_MAX_FRACTION) as u64).max(PUSHDOWN_MIN_ROWS)
}

/// [`pushdown_rows`] for a scan that reads `stored_bytes` of a superfile, with at most one row per
/// [`PUSHDOWN_MIN_BYTES_PER_ROW`] under the floor. Unknown bytes leave the floor as it is.
fn selectable_rows(n_docs: u64, stored_bytes: impl FnOnce() -> Option<u64>) -> u64 {
    let fraction = (n_docs as f64 * PUSHDOWN_MAX_FRACTION) as u64;
    if fraction >= PUSHDOWN_MIN_ROWS {
        return fraction;
    }
    let worth_selecting = stored_bytes().map_or(u64::MAX, |b| b / PUSHDOWN_MIN_BYTES_PER_ROW);
    fraction.max(PUSHDOWN_MIN_ROWS.min(worth_selecting))
}

/// Gate for a `LIKE` token that needs a superfile's whole dictionary
/// walked (a suffix or infix, or an `ILIKE` token that may be spelled
/// with `ſ`): the walk is taken only when the column holds at least this
/// many stored bytes per distinct term, i.e. when the scan it replaces is
/// large next to the vocabulary. Measured on a 127,600-row news corpus
/// split into 40 superfiles (55 bytes of text per dictionary key), the
/// walk path ran at 1.8× the plain scan: a key visit costs about as much
/// as scanning 45 bytes, so break-even sits near 45 bytes per term and
/// 128 keeps the walk under ~35% of the scan. A superfile without a term
/// count passes (nothing to judge by).
const LIKE_WALK_MIN_BYTES_PER_TERM: u64 = 128;

/// Gate for a word pattern, a fuzzy word or a `lower(col) LIKE '%word%'` the index would answer
/// by walking every term of a column's dictionaries, and for the walks of a ranked search's
/// `WHERE`: the index answers it only while the column's files hold at
/// least this many tokens per distinct term, summed over the table, as the manifest counts
/// them; past that it stays a row filter. [`LIKE_WALK_MIN_BYTES_PER_TERM`] in tokens, which the
/// manifest counts where it does not count bytes: log text runs about 7 bytes a token (7.0 to
/// 7.3 measured over a log corpus with and without ids in its lines), so 128 bytes is about 18
/// tokens. Measured on that corpus, plain lines hold about 48 tokens per distinct term and the
/// walk ran at a third of the scan; with three ids a line, about 12, and the walk ran at seven
/// times the scan.
const WORD_WALK_MIN_TOKENS_PER_TERM: u64 = 18;

/// What looking one word up in one layer of the term index costs, in tokens of text a scan reads
/// in that time. Measured at 50 to 75; the low end, so a list near the line uses the index.
const LOOKUP_COST_TOKENS: u64 = 50;

/// What reading and matching one word's rows in one file costs, in tokens of text a scan reads in
/// that time. Measured at 400 to 1,000; the low end, so a conjunct near the line uses the index.
const MATCH_COST_TOKENS: u64 = 400;

/// Tokens in a data page of text: 1 MiB, at about 7 bytes a token.
const TOKENS_PER_TEXT_PAGE: u64 = 150_000;

/// Rows whose text is read rather than walking dictionaries of unknown size.
const UNCOUNTED_WALK_MAX_ROWS: u64 = 100;

/// Distinct terms, summed over a column's files, under which [`WORD_WALK_MIN_TOKENS_PER_TERM`]
/// does not apply: a walk of fewer keys costs, at about 45 bytes of scan a key, under 3 MiB of
/// scan, about one round trip, whatever the tokens per term.
const WORD_WALK_GATED_MIN_TERMS: u64 = 1 << 16;

/// A `keyword` equality or `IN` list is read from the postings only while
/// its values hold at most one row in this many, as the term index counts
/// them; past that it stays a row filter. Turning a value's postings into
/// rows costs per row it holds, while the filter costs about one pass over
/// the column whatever it keeps. Measured on 16 warm superfiles of 1M rows,
/// counting a value held by 90% of rows: 97 ms from the postings against
/// 18 ms through the filter; a value held by 800 rows: 0.56 ms from the
/// postings against 5 ms through the filter.
const POSTINGS_MAX_ROW_SHARE: u64 = 16;

/// Most rows [`SupertableProvider::keyword_rows`] finds for a walk, which checks them on one thread:
/// past this, a statement's threads read a large table's rows sooner. A page that sorts them takes
/// fewer.
const MAX_INDEXED_ROWS: u64 = 64 * 1024;

/// Rows [`SupertableProvider::keyword_rows_in`] checks against their text at a time, where
/// postings leave some in doubt.
const ROWS_CHECKED_AT_ONCE: usize = 8192;

/// How many rows hold a `keyword` value, as the term index counts them
/// before a statement is optimized (see
/// [`SupertableProvider::read_value_frequencies`]).
#[derive(Debug, Clone, Copy, Default)]
struct ValueFrequency {
    /// The value's document frequency in the indexed superfiles, deleted
    /// rows included.
    rows: u64,
    /// The rows of the superfiles the index lists; zero when the value was
    /// not read, which leaves its equality on the postings.
    out_of: u64,
}

/// A [`TableProvider`] over a pinned supertable snapshot.
///
/// Cheap to build (just `Arc` clones); all real work happens in
/// [`scan`](TableProvider::scan), which is invoked per physical
/// plan. See the module docs for the two-tier pruning model.
pub(crate) struct SupertableProvider {
    /// User-visible scalar schema (`_id` + scalar + FTS columns).
    /// Matches the Parquet body each superfile was written with.
    schema: SchemaRef,
    /// Pinned manifest snapshot for this query.
    manifest: Arc<ManifestSnapshot>,
    /// In-memory superfile-bytes tier.
    store: Arc<dyn SuperfileReaderCache>,
    /// Optional disk cache (storage-backed supertables).
    disk_cache: Option<Arc<DiskCacheStore>>,
    /// How the statement reads superfiles through the disk cache: toward whole local copies only
    /// when the cache can hold the table (see [`SupertableReader::open_intent`]). A file planning
    /// opens for its footer alone is opened as a [`ReadIntent::Stream`] read whatever this is, so
    /// a file whose metadata answers the statement is never downloaded; a `Warm` statement arms it
    /// to download when a reader first decodes its rows (see [`download_on_row_read`]).
    open_intent: ReadIntent,
    /// This statement, as the files it arms know it: shared by every provider the statement
    /// builds, so its arms end with the last of them (see [`ArmingStatement`]). A cached SQL
    /// session keeps its provider, so there the session, one snapshot's, holds the arms.
    statement: Arc<ArmingStatement>,
    /// Per-superfile soft-delete (tombstone) overlay. `None` for
    /// in-memory tables with no WAL/mutation surface. When present,
    /// [`scan`](TableProvider::scan) pushes the tombstoned rows into
    /// each superfile's Parquet read as a [`ParquetAccessPlan`] row
    /// selection — the *lazy* delete path: deleted rows are skipped
    /// during decode rather than materialized then dropped. This
    /// keeps the analytical SELECT path's projection/limit/row-group
    /// pushdown intact while still honoring deletes.
    tombstone_cache: Option<Arc<SidecarCache>>,
    /// Each superfile's deleted rows as first read, set by
    /// [`Self::reading_tombstones_once`] for a call that counts several
    /// predicates. The cache answers with the newest deletes the process
    /// has seen, so two counts reading it apart can see different deletes
    /// under a concurrent commit; reading each superfile's once and reusing
    /// them keeps the counts of one call consistent, an unfiltered total
    /// never below a bucket. `None`: every read asks the cache.
    tombstones_read: Option<Arc<DashMap<Uuid, Arc<RoaringBitmap>>>>,
    /// Per-provider object-store registry key (see
    /// [`SUPERFILE_STORE_URL_PREFIX`]). Unique across providers so a
    /// multi-table query's registrations don't collide.
    store_url: Arc<LazyLock<ObjectStoreUrl>>,
    /// Restriction to a segment subset, set only by the
    /// covered/residual aggregate rewrite (the residual scan reads
    /// boundary segments only; covered segments were answered from
    /// manifest statistics). `None` = the whole snapshot. Also the
    /// rewrite's idempotency guard: a restricted provider is never
    /// rewritten again.
    segment_filter: Option<HashSet<Uuid>>,
    /// What the scan of a restricted provider stands for, shown on its node
    /// in `EXPLAIN`: how many superfiles statistics answered and why the
    /// scanned ones were not. Set only by the covered/residual rewrite.
    scan_note: Option<Arc<str>>,
    /// Query-independent scan setup, filled lazily per superfile. Residual
    /// providers share this cache with their parent because both pin the same
    /// manifest and immutable files.
    prepared_scan_files: Arc<PreparedFiles>,
    /// Stable DataFusion object-store registry for this pinned manifest.
    /// Prepared files populate it once; scans reuse it rather than rebuilding
    /// a path→source map for every SQL statement.
    scan_store: Arc<SuperfileObjectStore>,
    /// Open-time Parquet footers shared by every scan and residual provider.
    scan_footers: Arc<ScanFooters>,
    /// Exact table-level low-cardinality frequencies, merged lazily per
    /// column from this provider's immutable manifest snapshot.
    scalar_value_counts: Arc<LazyMap<String, Option<Arc<ScalarValueCounts>>>>,
    /// How many rows hold each `keyword` value an equality names, by
    /// column and value, read before a statement is optimized: what decides
    /// whether the equality is read from the postings (see
    /// [`Self::exact_filter`]). An entry, once in, never changes.
    value_frequencies: Arc<LazyMap<(String, String), ValueFrequency>>,
    /// What a JSON function reads at a typed path over each superfile, from
    /// the typed column's statistics, by superfile and call: read before a
    /// statement is optimized, for the aggregates that answer from them (see
    /// [`typed_path_agg`]). `None` where the superfile does not answer it.
    typed_path_stats: Arc<LazyMap<(Uuid, TypedCall), Option<PathStats>>>,
    /// Whether every file of the snapshot holds the flag index: asked once, the
    /// first time a filter names a flag, as it walks every file.
    flags_indexed: Arc<OnceLock<bool>>,
    /// Whether a walk of every term of each column's dictionaries pays, by column, as
    /// [`Self::dictionary_walk_pays`] first judged it: what decides whether a pattern that walks
    /// them is answered from the index (see [`Self::exact_filter`]). An entry, once in, never
    /// changes, so the pushdown and the scan decide alike, even over a snapshot with statistics
    /// read in between.
    dictionary_walks: Arc<LazyMap<String, bool>>,
    /// The terms each `text_match` fuzzy word expands to over this snapshot,
    /// by column and fuzzy word, read before a scan builds its selection (see
    /// [`Self::prepare_fuzzies`]): what [`Self::exact_filter`] replaces the
    /// fuzzy word with, and what a row check of the word keeps (see
    /// [`FuzzyExpansions`]). An entry, once in, never changes.
    fuzzy_expansions: Arc<FuzzyExpansions>,
    /// The table's value counts carried across snapshots, which the merge
    /// above brings to this snapshot. A provider built without the table's
    /// carries its own, and merges every superfile.
    value_count_carry: Arc<ValueCountCarry>,
    /// Set by the range top-k rule (`range_top_k`) on a scan that feeds `ORDER BY column LIMIT k`
    /// on a range-indexed `column`: the scan then reads only the rows the index puts first, or the
    /// rows its walk finds ([`Self::top_k_rows`]).
    top_k: Option<TopKHint>,
    /// Set by the same rule on a scan feeding `ORDER BY column LIMIT k` that it gives no hint
    /// (the column has no range index, rows with no value sort first, the walk cannot keep the
    /// sort's answer): a sort keeping its first rows still reads this scan, so a check over the
    /// rows that stops early serves it (see [`Self::decoded_conjuncts`]).
    ranked: bool,
    /// The reader the top-k walk reads through, held weakly as a cached session holds the provider.
    walk_reader: WeakReader,
    /// Set by the covered-aggregate rewrite (`covered_agg`) on the scan
    /// under a `COUNT(*)` whose `WHERE` is one range on a range-indexed
    /// column: the scan then emits a row with no columns for each row the
    /// range holds, counted from the range index rather than read
    /// ([`Self::range_count_exec`]).
    count_range: Option<CountedRange>,
    /// Set by [`Self::reading_rows`]: the scan reads only these rows of
    /// this one superfile, deleted or not.
    read_rows: Option<(Arc<SuperfileEntry>, Arc<RoaringBitmap>)>,
    /// The statistics of superfiles' deleted rows, kept for the table (see
    /// [`DeletedStatsCache`]).
    deleted_stats: Arc<DeletedStatsCache>,
    /// `keyword` columns' live value counts, read from the term index
    /// before a statement is optimized and taken by the covered-aggregate
    /// rewrite (see [`LiveTermCounts`]), by column.
    term_counts: Arc<Mutex<HashMap<String, LiveTermCounts>>>,
}

/// What [`SupertableProvider::count_range`] carries: the column, its id
/// and type, and the interval of keys the `WHERE` holds, exactly.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct CountedRange {
    pub(crate) column: String,
    pub(crate) field: FieldId,
    pub(crate) data_type: DataType,
    pub(crate) lo: u64,
    pub(crate) hi: u64,
}

/// What [`SupertableProvider::top_k`] carries: the sort column, its
/// direction and the sort's row count, and whether the sort orders by more
/// keys after the column (`ties`): then rows tied with the `k`-th key are
/// told apart by those keys, so every one of them can be in the answer.
/// When the one later key is the id, ascending (`ties_by_id`), a superfile
/// that keeps its tied rows in id order answers with its first rows alone.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct TopKHint {
    pub(crate) column: String,
    pub(crate) descending: bool,
    pub(crate) k: usize,
    pub(crate) ties: bool,
    pub(crate) ties_by_id: bool,
    /// The filters the walk checks, when they are more than one range on `column` (see
    /// [`SupertableProvider::walked_rows`]).
    pub(crate) walk: Option<Vec<Expr>>,
    /// Whether rows with no value sort first: the walk answers only if a filter keeps them out.
    pub(crate) nulls_first: bool,
}

/// Manual `Debug` (required by `TableProvider`): the cache /
/// disk-cache fields are trait objects without a `Debug` bound, so
/// we print a structural summary instead.
impl fmt::Debug for SupertableProvider {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SupertableProvider")
            .field("schema", &self.schema)
            .field("n_superfiles", &self.manifest.superfiles.len())
            .field("has_disk_cache", &self.disk_cache.is_some())
            .field("has_tombstone_cache", &self.tombstone_cache.is_some())
            .field("prepared_scan_files", &self.prepared_scan_files.files.len())
            .finish()
    }
}

/// Rewrite non-FTS `Utf8`/`LargeUtf8` columns to `Utf8View` for the scan.
///
/// - Why: a view compares a 4-byte prefix before full bytes, so string
///   GROUP BY / ORDER BY / equality skip most `memcmp`.
/// - Stored bytes are unchanged, and `expand_views_at_output` (set in
///   `budgeted_session_context`) coerces the views back to `LargeUtf8` at the
///   plan output, so the view stays internal and SQL results expose no view.
/// - FTS columns keep their stored type: pruning resolves them by it, so
///   viewing one would silently disable its pruning.
pub(crate) fn view_string_schema(schema: &Schema, fts_columns: &HashSet<&str>) -> SchemaRef {
    let fields = schema
        .fields()
        .iter()
        .map(|f| match f.data_type() {
            DataType::Utf8 | DataType::LargeUtf8 if !fts_columns.contains(f.name().as_str()) => {
                // clone + retype: keeps nullability and metadata (`Field::new` drops it).
                Arc::new(f.as_ref().clone().with_data_type(DataType::Utf8View))
            }
            _ => Arc::clone(f),
        })
        .collect::<Vec<_>>();

    Arc::new(Schema::new_with_metadata(fields, schema.metadata().clone()))
}

impl SupertableProvider {
    /// Build a provider over `reader`'s pinned snapshot, opening superfiles
    /// the way the reader's other queries do. `schema` is the scan schema
    /// DataFusion plans against, already string-viewed and cached on the table
    /// (`view_string_schema`); the provider stores it verbatim.
    pub(crate) fn new(schema: SchemaRef, reader: &SupertableReader) -> Self {
        let options = reader.options();
        Self {
            schema,
            manifest: Arc::clone(reader.manifest()),
            store: Arc::clone(&options.store),
            disk_cache: options.disk_cache.clone(),
            open_intent: reader.open_intent(),
            statement: Arc::default(),
            tombstone_cache: reader.tombstone_cache.clone(),
            tombstones_read: None,
            store_url: Arc::new(LazyLock::new(unique_store_url)),
            segment_filter: None,
            scan_note: None,
            prepared_scan_files: Arc::new(PreparedFiles {
                files: LazyMap::default(),
                fallback_prepared: atomic::AtomicBool::new(false),
                planned_bytes: atomic::AtomicU64::new(0),
                disk_cache: options.disk_cache.clone(),
            }),
            scan_store: Arc::new(SuperfileObjectStore::new()),
            scan_footers: Arc::default(),
            scalar_value_counts: Arc::default(),
            value_frequencies: Arc::default(),
            typed_path_stats: Arc::default(),
            flags_indexed: Arc::default(),
            dictionary_walks: Arc::default(),
            fuzzy_expansions: Arc::default(),
            value_count_carry: Arc::default(),
            top_k: None,
            ranked: false,
            walk_reader: WeakReader::from_reader(reader),
            count_range: None,
            read_rows: None,
            deleted_stats: Arc::default(),
            term_counts: Arc::default(),
        }
    }

    /// This provider planning over only the columns a statement may name
    /// (`columns`), in the order the schema holds them, and the id column,
    /// whose statistics it reports for every statement (see `statistics`). A
    /// statement that names a few of a wide table's columns plans over
    /// those: every plan holds the schema of each table it scans, and
    /// checking, copying and merging a schema of a thousand columns is most
    /// of planning a small statement. The scan reads columns by name, so a
    /// narrower schema reads the same values for the columns it keeps.
    ///
    /// This provider plans over the scan schema of `schemas`, which finds each
    /// named column without a walk over the table's.
    pub(crate) fn narrowed(mut self, columns: &NamedColumns, schemas: &SqlSchemas) -> Self {
        let id_column = self.manifest.options.id_column.as_str();
        let kept = schemas.scan_columns_named(columns.iter().chain([id_column]));
        if kept.len() < self.schema.fields().len() {
            self.schema = Arc::new(
                self.schema
                    .project(&kept)
                    .expect("invariant: the indices are the schema's own"),
            );
        }
        self
    }

    /// A copy of this provider [narrowed](Self::narrowed) to `columns`, for one statement of a
    /// session that outlives it. It scans through this provider's store registration, since a
    /// session never gives one back.
    pub(crate) fn narrowed_copy(&self, columns: &NamedColumns, schemas: &SqlSchemas) -> Self {
        self.sibling_in_place().narrowed(columns, schemas)
    }

    /// This provider merging value counts through the table's `carry`, so
    /// each snapshot adds only the superfiles that changed.
    pub(crate) fn with_value_count_carry(mut self, carry: Arc<ValueCountCarry>) -> Self {
        self.value_count_carry = carry;
        self
    }

    /// This provider keeping deleted rows' statistics in the table's
    /// `cache`, so a statement reads only the rows deleted since one before.
    pub(crate) fn with_deleted_stats(mut self, cache: Arc<DeletedStatsCache>) -> Self {
        self.deleted_stats = cache;
        self
    }

    /// The statistics of superfiles' deleted rows kept for the table.
    pub(crate) fn deleted_stats(&self) -> &DeletedStatsCache {
        &self.deleted_stats
    }

    /// Keep `column`'s live term counts for the covered-aggregate rewrite,
    /// in place of any kept before.
    pub(crate) fn keep_term_counts(&self, column: &str, counts: LiveTermCounts) {
        self.term_counts
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .insert(column.to_string(), counts);
    }

    /// Whether `other` keeps its term counts where this provider does.
    pub(crate) fn shares_term_counts(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.term_counts, &other.term_counts)
    }

    /// Take `column`'s kept term counts, if any.
    pub(crate) fn take_term_counts(&self, column: &str) -> Option<LiveTermCounts> {
        self.term_counts
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .remove(column)
    }

    /// The reader over this provider's snapshot, while its table is open.
    pub(crate) fn reader(&self) -> Option<Arc<SupertableReader>> {
        self.walk_reader.upgrade()
    }

    /// Clone of this provider whose scan reads `rows` of superfile `entry`
    /// and nothing else, deleted or not: the deleted rows whose statistics
    /// correct the superfile's own. Shares the parent's snapshot, prepared
    /// files and scan store, as [`Self::restricted_to`] does.
    pub(crate) fn reading_rows(
        &self,
        entry: Arc<SuperfileEntry>,
        rows: Arc<RoaringBitmap>,
    ) -> Self {
        Self {
            segment_filter: Some([entry.superfile_id].into_iter().collect()),
            top_k: None,
            ranked: false,
            count_range: None,
            read_rows: Some((entry, rows)),
            ..self.sibling()
        }
    }

    /// Clone of this provider restricted to `segments` — used by the
    /// covered/residual aggregate rewrite for the residual (boundary
    /// segment) scan. It shares the parent's snapshot, prepared files and
    /// scan store, so its reads count toward the parent query, and gets its
    /// own object-store registry key so the restricted scan's registration
    /// can't collide with the parent's.
    pub(crate) fn restricted_to(&self, segments: HashSet<Uuid>) -> Self {
        Self {
            segment_filter: Some(segments),
            top_k: None,
            ranked: false,
            count_range: None,
            ..self.sibling()
        }
    }

    /// This provider with `note` shown on its scan's node in `EXPLAIN` (see
    /// [`Self::scan_note`]).
    pub(crate) fn with_scan_note(mut self, note: String) -> Self {
        self.scan_note = Some(Arc::from(note));
        self
    }

    /// Clone of this provider for a scan that feeds `ORDER BY hint.column
    /// LIMIT hint.k` (see [`Self::top_k`]). Shares the parent's snapshot,
    /// prepared files and scan store, as [`Self::restricted_to`] does.
    pub(crate) fn with_top_k(&self, hint: TopKHint) -> Self {
        Self {
            top_k: Some(hint),
            ..self.sibling()
        }
    }

    /// This provider read by a sort that keeps its first rows, which gave it no hint (see
    /// `ranked`).
    pub(crate) fn ranked_above(&self) -> Self {
        Self {
            ranked: true,
            ..self.sibling()
        }
    }

    /// Whether a sort keeping its first rows reads this provider, with a hint or without: the
    /// top-k rule's idempotency guard for one it gave none.
    pub(crate) fn is_ranked(&self) -> bool {
        self.ranked || self.top_k.is_some()
    }

    /// The top-k hint this provider carries, for tests of the rule.
    #[cfg(test)]
    pub(crate) fn top_k_hint(&self) -> Option<&TopKHint> {
        self.top_k.as_ref()
    }

    /// Clone of this provider for the scan under a `COUNT(*)` of `range`
    /// (see [`Self::count_range`]). Shares the parent's snapshot, prepared
    /// files and scan store, as [`Self::restricted_to`] does.
    pub(crate) fn counting(&self, range: CountedRange) -> Self {
        Self {
            count_range: Some(range),
            ..self.sibling()
        }
    }

    /// Clone of this provider whose reads of a superfile's deleted rows, and
    /// those of every provider derived from it, take the rows the first read
    /// found (see [`Self::tombstones_read`]). For one call's counts, built
    /// per call: a clone kept across calls would never see a later delete.
    pub(crate) fn reading_tombstones_once(&self) -> Self {
        Self {
            tombstones_read: Some(Arc::default()),
            ..self.sibling()
        }
    }

    /// The rows of superfile `superfile_id` deleted as of `now`, empty with
    /// no tombstone overlay; under [`Self::reading_tombstones_once`], the
    /// rows its first read found.
    pub(crate) fn deleted_rows(
        &self,
        superfile_id: Uuid,
        now: Instant,
    ) -> Result<Arc<RoaringBitmap>, QueryError> {
        let Some(cache) = self.tombstone_cache.as_ref() else {
            return Ok(Arc::new(RoaringBitmap::new()));
        };
        let Some(read) = self.tombstones_read.as_ref() else {
            return cache
                .bitmap_for(superfile_id, now)
                .map_err(QueryError::tombstone_cache);
        };
        if let Some(rows) = read.get(&superfile_id) {
            return Ok(Arc::clone(rows.value()));
        }
        let rows = cache
            .bitmap_for(superfile_id, now)
            .map_err(QueryError::tombstone_cache)?;
        // Two reads racing keep the first one stored, so both use one set.
        Ok(Arc::clone(read.entry(superfile_id).or_insert(rows).value()))
    }

    /// Whether this provider counts a range instead of reading rows: a scan
    /// that looks unfiltered while its rows are only the range's, which no
    /// statistics rewrite may answer for.
    pub(crate) fn is_counting(&self) -> bool {
        self.count_range.is_some()
    }

    /// `predicate` as one interval on one range-indexed column, when it is
    /// a conjunction of comparisons and `BETWEEN`s on that column against
    /// literals (`a <= x AND x < b`), and of `IS NOT NULL` on it: the shape
    /// a range index counts without reading a row. `None` for anything else.
    pub(crate) fn counted_range(&self, predicate: &Expr) -> Option<CountedRange> {
        let column = predicate.column_refs().into_iter().next()?.name.clone();
        // The range index keys every non-null value of its column and no
        // null, so a count of its keys counts the rows `column IS NOT NULL`
        // holds: that conjunct narrows nothing the count reads.
        let conjuncts: Vec<Expr> = split_conjunction(predicate)
            .into_iter()
            .filter(|conjunct| not_null_column(conjunct) != Some(column.as_str()))
            .cloned()
            .collect();
        let range_cols = self.manifest.table_schema().range_column_types();
        let (field, data_type, lo, hi) = single_range(&conjuncts, &column, &range_cols)?;
        Some(CountedRange {
            column,
            field,
            data_type,
            lo,
            hi,
        })
    }

    /// Whether a plain scan may open `entry` itself when it reaches it: no provider of the
    /// statement prepared it yet, and the manifest records its size. A file with deleted rows may
    /// be left too: planning reads its row group sizes for the row selection that skips them (see
    /// `left_file`), and holds nothing of it.
    fn left_to_scan(&self, entry: &SuperfileEntry) -> bool {
        let prepared = self
            .prepared_scan_files
            .files
            .get(&entry.superfile_id)
            .is_some_and(|cell| cell.initialized());
        !prepared && entry.subsection_offsets.is_some()
    }

    /// `entry`'s file left to its scan by planning, opened only when it has deleted rows: the row
    /// selection that skips them (`build_access_plan`) is made at planning and needs the file's
    /// rows per row group, from the footer its reader parses at open, without the page index. The
    /// open is a [`ReadIntent::Stream`] one, as the scan's own open of the file is, so it starts no
    /// download of the whole file. A reader already in memory is read on this task; any other
    /// opens on a task of its own, as `prepared_scan_file` opens one, so the footers of many files
    /// decode in parallel.
    ///
    /// The reader is let go once read, so the cache drops it with the other files no query holds
    /// once it keeps more than its cap of them. Its footer is not charged to the heap budget: the
    /// budget counts a reader once, at its first charge, so charging this footer would leave
    /// uncounted the page index the scan's open of the same reader loads.
    async fn left_file(&self, entry: &Arc<SuperfileEntry>, now: Instant) -> DfResult<PlanningOpen> {
        let tombstones = self.deleted_rows(entry.superfile_id, now)?;
        if tombstones.is_empty() {
            return Ok(PlanningOpen::Left {
                opened: None,
                deletes: None,
            });
        }
        let resident = superfile_reader_in_memory(
            &self.store,
            self.disk_cache.as_ref(),
            self.manifest.options.storage.as_ref(),
            &entry.uri,
            &entry.storage_path(),
            ReadIntent::Stream,
        );
        let (counts, tier) = match resident {
            Some((reader, tier)) => (row_counts(&reader.parquet_metadata()), tier),
            None => {
                let open = self.reader_opening(Arc::clone(entry), None);
                SpawnedTask::spawn(
                    async move {
                        let (reader, tier) = open.await?;
                        Ok::<_, DataFusionError>((row_counts(&reader.parquet_metadata()), tier))
                    }
                    .in_current_span(),
                )
                .join_unwind()
                .await
                .map_err(|e| DataFusionError::ExecutionJoin(Box::new(e)))??
            }
        };
        Ok(PlanningOpen::Left {
            opened: Some(tier),
            deletes: Some(LeftDeletes {
                row_counts: counts,
                tombstones,
            }),
        })
    }

    /// The opens of `files` this provider's scan leaves to its partitions, at most
    /// `superfiles_in_flight` at once across them, as planning opens its own.
    fn deferred_opens(&self, files: HashMap<ObjPath, Arc<SuperfileEntry>>) -> DeferredOpens {
        DeferredOpens {
            files,
            store: Arc::clone(&self.store),
            disk_cache: self.disk_cache.clone(),
            storage: self.manifest.options.storage.clone(),
            scan_store: Arc::clone(&self.scan_store),
            statistics: self.manifest.statistics_loaded(),
            stop: current_stop(),
            open_slots: Semaphore::new(self.manifest.options.superfiles_in_flight.max(1)),
        }
    }

    /// A clone sharing this provider's snapshot and caches, with its own
    /// object-store registry key so the clone's scan registration cannot
    /// collide with the parent's.
    pub(crate) fn sibling(&self) -> Self {
        self.sibling_at(Arc::new(LazyLock::new(unique_store_url)))
    }

    /// A [`Self::sibling`] that scans through this provider's own object-store
    /// registration, for a scan that runs in this one's place.
    fn sibling_in_place(&self) -> Self {
        self.sibling_at(Arc::clone(&self.store_url))
    }

    /// A clone sharing this provider's snapshot and caches, whose scans
    /// register their object store under `store_url`.
    fn sibling_at(&self, store_url: Arc<LazyLock<ObjectStoreUrl>>) -> Self {
        Self {
            schema: Arc::clone(&self.schema),
            manifest: Arc::clone(&self.manifest),
            store: Arc::clone(&self.store),
            disk_cache: self.disk_cache.clone(),
            open_intent: self.open_intent,
            statement: Arc::clone(&self.statement),
            tombstone_cache: self.tombstone_cache.clone(),
            tombstones_read: self.tombstones_read.clone(),
            store_url,
            segment_filter: self.segment_filter.clone(),
            scan_note: self.scan_note.clone(),
            prepared_scan_files: Arc::clone(&self.prepared_scan_files),
            scan_store: Arc::clone(&self.scan_store),
            scan_footers: Arc::clone(&self.scan_footers),
            scalar_value_counts: Arc::clone(&self.scalar_value_counts),
            value_frequencies: Arc::clone(&self.value_frequencies),
            typed_path_stats: Arc::clone(&self.typed_path_stats),
            flags_indexed: Arc::clone(&self.flags_indexed),
            dictionary_walks: Arc::clone(&self.dictionary_walks),
            fuzzy_expansions: Arc::clone(&self.fuzzy_expansions),
            value_count_carry: Arc::clone(&self.value_count_carry),
            top_k: self.top_k.clone(),
            ranked: self.ranked,
            walk_reader: self.walk_reader.clone(),
            count_range: self.count_range.clone(),
            read_rows: self.read_rows.clone(),
            deleted_stats: Arc::clone(&self.deleted_stats),
            term_counts: Arc::clone(&self.term_counts),
        }
    }

    /// This provider over `manifest`, its snapshot with the statistics read, with prepared files of
    /// its own: those of a snapshot without statistics keep each file's raw footer.
    fn with_manifest(&self, manifest: Arc<ManifestSnapshot>) -> Self {
        // The statement's files outlive the provider built here: this one checks them at its end.
        self.prepared_scan_files
            .fallback_prepared
            .store(true, atomic::Ordering::Release);
        Self {
            walk_reader: self.walk_reader.over(Arc::clone(&manifest)),
            manifest,
            prepared_scan_files: Arc::new(PreparedFiles {
                files: LazyMap::default(),
                fallback_prepared: atomic::AtomicBool::new(false),
                planned_bytes: atomic::AtomicU64::new(0),
                disk_cache: None,
            }),
            scan_store: Arc::new(SuperfileObjectStore::new()),
            scan_footers: Arc::default(),
            // Counts read over another snapshot are not this one's.
            term_counts: Arc::default(),
            ..self.sibling()
        }
    }

    /// A clone sharing this provider's snapshot, caches and reads of deleted
    /// rows: one to read through later, as this provider would.
    pub(crate) fn share(&self) -> Self {
        self.sibling()
    }

    /// `true` when this provider is a covered/residual residual scan —
    /// the rewrite's idempotency guard.
    pub(crate) fn is_segment_restricted(&self) -> bool {
        self.segment_filter.is_some()
    }

    /// The pinned manifest snapshot (covered/residual rewrite input).
    pub(crate) fn manifest(&self) -> &Arc<ManifestSnapshot> {
        &self.manifest
    }

    /// Exact table-wide frequencies for one low-cardinality column, empty
    /// when the column holds no value. Brought to this snapshot once from
    /// the table's carried sum (see [`ValueCountCarry`]) and cached for later
    /// statements.
    pub(crate) fn exact_value_counts(&self, column: &str) -> Option<Arc<ScalarValueCounts>> {
        if let Some(cached) = self.scalar_value_counts.get(column) {
            return cached.value().clone();
        }
        let merged = self
            .manifest
            .complete_flat_superfiles()
            .and_then(|entries| {
                let id = self.manifest.field_id(column)?;
                let stored = self.manifest.stored_schema();
                let data_type = stored.field_with_name(column).ok()?.data_type();
                // The counts are the heaviest statistics a section holds;
                // the sum reads them in place a part at a time, so they are
                // read and decoded off the runtime's queue first, as a
                // scan's are.
                warm_section_groups_blocking(entries, &[id]);
                self.value_count_carry
                    .sum(id, data_type, entries)
                    .map(Arc::new)
            });
        // The first answer stored wins, so every caller on this snapshot sees
        // the same one: whether a `keyword` equality is exact depends on it
        // (see [`Self::exact_filter`]).
        self.scalar_value_counts
            .entry(column.to_string())
            .or_insert(merged)
            .value()
            .clone()
    }

    // Lower `filters` to prune leaves and select the superfiles that
    // survive the two-tier prune — per-part aggregates (ManifestPartEntry)
    // first, then per-superfile stats (SuperfileEntry).
    //
    // Pure manifest work: reads stats only, opens no superfile. Returns the
    // survivor entries; `scan` is what opens and reads them.
    pub(crate) async fn select_survivors(
        &self,
        filters: &[Expr],
    ) -> DfResult<Vec<Arc<SuperfileEntry>>> {
        self.survivors_over(&self.schema, filters).await
    }

    /// [`Self::select_survivors`], with `schema` a schema of at least the
    /// columns `filters` name: a caller that has a small one prunes a wide
    /// table with it at the cost of a narrow one.
    pub(crate) async fn survivors_over(
        &self,
        schema: &SchemaRef,
        filters: &[Expr],
    ) -> DfResult<Vec<Arc<SuperfileEntry>>> {
        self.survivors_of(schema, filters, &[]).await
    }

    /// [`Self::survivors_over`] for `routed` and `unrouted` conjuncts, the latter pruned by
    /// the manifest's statistics alone and never routed through the term index.
    async fn survivors_of(
        &self,
        schema: &SchemaRef,
        routed: &[Expr],
        unrouted: &[Expr],
    ) -> DfResult<Vec<Arc<SuperfileEntry>>> {
        let leaves = prune_leaves_for_filters(&self.manifest, schema, routed);
        let unrouted = prune_leaves_for_filters(&self.manifest, schema, unrouted);
        let mut survivors =
            select_superfiles_with(self.manifest.as_ref(), &leaves, unrouted).await?;

        // Covered/residual residual scans read only their boundary
        // superfiles; everything else was answered from statistics.
        if let Some(allowed) = self.segment_filter.as_ref() {
            survivors.retain(|entry| allowed.contains(&entry.superfile_id));
        }

        Ok(survivors)
    }

    /// The places in `filters` of the lists of values whose lookup and matching in `files` cost
    /// more than reading `projection` there, once `min_holders` files may hold a value. Lookups
    /// count only when the index has not `looked_up` the words already.
    async fn slower_to_match_than_scan(
        &self,
        projection: Option<&[usize]>,
        filters: &[Expr],
        files: &[Arc<SuperfileEntry>],
        min_holders: usize,
        looked_up: bool,
    ) -> DfResult<Vec<usize>> {
        // Its own span: the lookups it makes run before the scan starts, on object storage a
        // round trip each.
        let span = detail_span!(
            "scan.judge_lists",
            looked_up = looked_up,
            slower = tracing::field::Empty,
        );
        let judged = async {
            let mut slower = Vec::new();
            // What reading the scan's columns costs, worked out on first need.
            let mut scan = None;
            for (at, filter) in filters.iter().enumerate() {
                let plan = self.candidate_plan(slice::from_ref(filter));
                let Some((column, values)) =
                    plan.values_of_one_column().filter(|(_, v)| v.len() > 1)
                else {
                    continue;
                };
                let Some(scan) =
                    *scan.get_or_insert_with(|| self.scan_tokens(projection, files.iter()))
                else {
                    return Ok::<_, DataFusionError>(Vec::new());
                };
                let words: u64 = values.iter().map(|value| value.len() as u64).sum();
                let index = self.manifest.term_index().await.map_err(QueryError::from)?;
                let (Some(id), Some(index)) = (self.manifest.field_id(column), index) else {
                    continue;
                };
                let most_pairs = words.saturating_mul(files.len() as u64);
                let most_lookups = match looked_up {
                    true => 0,
                    false => words.saturating_mul(index.layers() as u64),
                };
                let most = most_lookups.saturating_mul(LOOKUP_COST_TOKENS);
                if most.saturating_add(most_pairs.saturating_mul(MATCH_COST_TOKENS)) <= scan {
                    continue;
                }
                let costs_more = |lookups: u64, pairs: u64| {
                    let lookups = if looked_up { 0 } else { lookups };
                    let cost = lookups.saturating_mul(LOOKUP_COST_TOKENS);
                    cost.saturating_add(pairs.saturating_mul(MATCH_COST_TOKENS)) > scan
                };
                let costs = index.matching_costs_more(id, &values, files, min_holders, costs_more);
                if costs.await.map_err(QueryError::from)? {
                    slower.push(at);
                }
            }
            Ok(slower)
        };
        let slower = judged.instrument(span.clone()).await;
        if let Ok(slower) = &slower {
            span.record("slower", slower.len());
        }
        trace::end(span);
        slower
    }

    /// Tokens of text to read `projection` whole in `files`, a number counted as one token.
    /// `None` where a column's size is not known from the statistics.
    fn scan_tokens<'f>(
        &self,
        projection: Option<&[usize]>,
        files: impl Iterator<Item = &'f Arc<SuperfileEntry>> + Clone,
    ) -> Option<u64> {
        let fields = projection?.iter().map(|&at| self.schema.field(at));
        fields
            .flat_map(|field| {
                let id = self.manifest.field_id(field.name());
                files.clone().map(move |entry| {
                    if field.data_type().is_primitive() {
                        return Some(entry.n_docs);
                    }
                    Some(entry.fts_summary.get(&id?)?.length_stats?.total_tokens)
                })
            })
            .sum()
    }

    /// The rows `filters` can match, as the indexes bound them.
    fn candidate_plan(&self, filters: &[Expr]) -> CandidatePlan {
        let manifest = &self.manifest;
        CandidatePlan::from_filters(
            filters,
            &self.fts_cols_set(),
            &manifest.table_schema().range_column_types(),
            &|col| manifest.try_fts_tokenizer_for(col),
            &|col| manifest.field_id(col),
        )
    }

    /// `expr` as a call of `json_get_int`, `json_get_float` or `json_get_bool`
    /// on a column whose paths this table types, at a path of literal keys;
    /// `None` for any other expression.
    pub(crate) fn typed_call(&self, expr: &Expr) -> Option<TypedCall> {
        let Expr::ScalarFunction(call) = expr else {
            return None;
        };
        let function = TYPED_FUNCTIONS
            .iter()
            .position(|name| *name == call.func.name())?;
        let (Expr::Column(column), keys) = call.args.split_first()? else {
            return None;
        };
        let schema = self.manifest.table_schema();
        if keys.is_empty()
            || !schema
                .json_paths_columns()
                .iter()
                .any(|(name, _)| *name == column.name)
        {
            return None;
        }
        let steps = keys
            .iter()
            .map(|key| match key {
                Expr::Literal(
                    ScalarValue::Utf8(Some(k))
                    | ScalarValue::LargeUtf8(Some(k))
                    | ScalarValue::Utf8View(Some(k)),
                    _,
                    // A key spelling a position may read an array element,
                    // which no key path stores.
                ) if !spells_position(k) => Some(PathStep::Key(k)),
                _ => None,
            })
            .collect::<Option<Vec<_>>>()?;
        Some(TypedCall {
            field_id: self.manifest.field_id(&column.name)?.0,
            path: encode_path(&steps),
            function,
        })
    }

    /// Read what each of `calls` reads in each superfile of the snapshot from
    /// its typed column's statistics, once per superfile and call, for
    /// [`Self::typed_path_stats`]. Each superfile's typed footer is read
    /// once by its reader, which the scan opens anyway; no page is read.
    pub(crate) async fn read_typed_path_stats(&self, calls: &[TypedCall]) {
        let Some(superfiles) = self.manifest.complete_flat_superfiles() else {
            return;
        };
        let wanted: Vec<(&Arc<SuperfileEntry>, Vec<&TypedCall>)> = superfiles
            .iter()
            .filter_map(|entry| {
                let calls: Vec<&TypedCall> = calls
                    .iter()
                    .filter(|call| {
                        !self
                            .typed_path_stats
                            .contains_key(&(entry.superfile_id, (*call).clone()))
                    })
                    .collect();
                (!calls.is_empty()).then_some((entry, calls))
            })
            .collect();
        stream::iter(wanted)
            .for_each_concurrent(TYPED_STATS_OPENS, |(entry, calls)| async move {
                // A superfile that fails to open is asked again next time.
                let Ok(reader) = self.scan_reader(entry).await else {
                    return;
                };
                for call in calls {
                    let stats = match reader.has_typed_paths() {
                        true => {
                            reader
                                .typed_path_stats(call.field_id, &call.path, call.function)
                                .await
                        }
                        false => None,
                    };
                    self.typed_path_stats
                        .insert((entry.superfile_id, call.clone()), stats);
                }
            })
            .await;
    }

    /// What `call` reads over every row of `superfile`, from its typed
    /// column's statistics, when [`Self::read_typed_path_stats`] read them and
    /// they answer it.
    pub(crate) fn typed_path_stats(&self, superfile: Uuid, call: &TypedCall) -> Option<PathStats> {
        self.typed_path_stats
            .get(&(superfile, call.clone()))
            .and_then(|stats| stats.value().clone())
    }

    /// Whether `expr` reads a value at a literal path of a column this table
    /// indexes with `json_path`, so the path's presence bounds the rows
    /// where it is not NULL.
    pub(crate) fn reads_indexed_json_value(&self, expr: &Expr) -> bool {
        let manifest = &self.manifest;
        reads_path_value(expr, &self.fts_cols_set(), &|col| {
            manifest.try_fts_tokenizer_for(col)
        })
    }

    /// The set of FTS-indexed column names — used by the candidate
    /// planner and by `supports_filters_pushdown` to decide which
    /// filters the index can resolve.
    fn fts_cols_set(&self) -> HashSet<&str> {
        self.manifest
            .options
            .fts_columns
            .iter()
            .map(|c| c.column.as_str())
            .collect()
    }

    /// `filter` as a conjunct the index answers or narrows (see
    /// [`ExactFilter`]; [`Self::exact_conjunct`] says which), or `None` for
    /// one the index only bounds and DataFusion verifies. The one classification
    /// [`supports_filters_pushdown`](TableProvider::supports_filters_pushdown),
    /// [`scan`](TableProvider::scan) and the covered-aggregate rewrite
    /// share, so what DataFusion is told is exact is what the scan answers
    /// exactly. A word pattern, fuzzy word or `lower(col) LIKE '%word%'` whose walk visits every term
    /// of the dictionaries is not exact, and stays a row filter, over a
    /// column where that walk does not pay (see
    /// [`Self::dictionary_walk_pays`]). It reads the expression, the table options and, for a
    /// `keyword` equality, the snapshot's value counts; a cached plan is
    /// kept only for the snapshot it was planned on, so it stays valid.
    ///
    /// An equality or `IN` on a `keyword` column is not exact here, and
    /// stays a row filter, in two cases:
    ///
    ///   * the statistics hold the column's exact table-wide value counts
    ///     (see [`Self::exact_value_counts`]): a count under it is then
    ///     answered from those counts with no scan;
    ///   * its values hold more than one row in [`POSTINGS_MAX_ROW_SHARE`]
    ///     (see [`Self::read_value_frequencies`]): their postings then cost
    ///     more to turn into rows than the filter costs.
    ///
    /// Both read only what this snapshot keeps and never changes once read
    /// (a value whose frequency was not read is recorded as unread on first
    /// sight), so the pushdown and the scan always decide the same way.
    fn exact_filter(&self, filter: &Expr, fts_cols: &HashSet<&str>) -> Option<ExactFilter> {
        let manifest = &self.manifest;
        let exact = exact_filter_on(manifest, &self.flags_indexed, filter, fts_cols)?;
        // A fuzzy word becomes the terms it expands to, once a scan has read
        // them; before that (the pushdown's judgement) it stays a fuzzy leaf,
        // exact all the same.
        let exact = match exact.fuzzies().is_empty() {
            true => exact,
            false => {
                let expansion =
                    |column: &str, fuzzy: &FuzzyTerm| self.fuzzy_expansions.terms(column, fuzzy);
                exact.clone().expand_fuzzies(&expansion).unwrap_or(exact)
            }
        };
        if exact
            .leaves()
            .iter()
            .any(|leaf| walks_every_term_of(leaf) && !self.dictionary_walk_pays(&leaf.column))
        {
            return None;
        }
        let keyword: Vec<_> = exact
            .leaves()
            .into_iter()
            .filter(|leaf| leaf.whole() && is_keyword_column(manifest, &leaf.column))
            .collect();
        if keyword.is_empty() {
            return Some(exact);
        }
        if keyword
            .iter()
            .any(|leaf| self.exact_value_counts(&leaf.column).is_some())
        {
            return None;
        }
        let mut rows: u64 = 0;
        let mut out_of: u64 = 0;
        for leaf in keyword {
            let frequency = *self
                .value_frequencies
                .entry((leaf.column.clone(), leaf.needle.clone()))
                .or_default()
                .value();
            rows = rows.saturating_add(frequency.rows);
            out_of = out_of.max(frequency.out_of);
        }
        let common = rows.saturating_mul(POSTINGS_MAX_ROW_SHARE) > out_of && out_of > 0;
        (!common).then_some(exact)
    }

    /// The column, the number of values and the table's rows holding them when `filter` keeps a
    /// `keyword` column whose values the table counts ([`Self::exact_value_counts`]) to some
    /// values (see [`listed_values`]), deleted rows included. `None` for any other filter: a
    /// `text_match` on the column is answered by the same postings, but the filter above the
    /// scan applies its own guess to it, so a count would be cut again.
    fn keyword_values_rows<'a>(&self, filter: &'a Expr) -> Option<(&'a str, usize, u64)> {
        let mut values = HashSet::new();
        let column = listed_values(filter, EqualityTarget::Bare(&self.schema), &mut values)?;
        if !is_keyword_column(&self.manifest, column) {
            return None;
        }
        let counts = self.exact_value_counts(column)?;
        let rows = counts
            .entries()
            .iter()
            .filter(|(counted, _)| scalar_str(counted).is_some_and(|value| values.contains(value)))
            .map(|(_, rows)| rows)
            .sum();
        Some((column, values.len(), rows))
    }

    /// [`dictionary_walk_pays`] for `column`, judged once and kept (see `dictionary_walks`).
    fn dictionary_walk_pays(&self, column: &str) -> bool {
        if let Some(pays) = self.dictionary_walks.get(column) {
            return *pays.value();
        }
        let pays = dictionary_walk_pays(&self.manifest, column, None);
        *self
            .dictionary_walks
            .entry(column.to_owned())
            .or_insert(pays)
            .value()
    }

    /// Read the terms every `text_match` fuzzy word of `filters` expands to over
    /// the whole table, as Lucene's fuzzy rewrite keeps them (see
    /// [`SupertableReader::expand_fuzzy`]), into [`Self::fuzzy_expansions`], so
    /// the selection a scan builds next reads the fuzzy word as those terms.
    /// Each fuzzy word is read once per snapshot.
    pub(crate) async fn prepare_fuzzies(&self, filters: &[Expr]) -> DfResult<()> {
        let mut wanted = self.fuzzy_expansions.take_wanted();
        for filter in filters {
            filter.apply(|expr| {
                if let Some(call) = text_match_call(expr) {
                    for fuzzy in call.query.fuzzies {
                        let key = (call.column.clone(), fuzzy);
                        if !self.fuzzy_expansions.holds(&key) && !wanted.contains(&key) {
                            wanted.push(key);
                        }
                    }
                }
                Ok(TreeNodeRecursion::Continue)
            })?;
        }
        wanted.retain(|key| !self.fuzzy_expansions.holds(key));
        if wanted.is_empty() {
            return Ok(());
        }
        let Some(reader) = self.reader() else {
            return Err(DataFusionError::Execution(TABLE_CLOSED_MSG.to_owned()));
        };
        for (column, fuzzy) in wanted {
            let terms: Vec<String> = reader
                .expand_fuzzy(&column, &fuzzy)
                .await
                .map_err(|e| DataFusionError::External(Box::new(e)))?
                .into_iter()
                .map(|(term, _)| term)
                .collect();
            self.fuzzy_expansions.insert((column, fuzzy), terms);
        }
        Ok(())
    }

    /// The table's fuzzy-word expansions, shared with the `text_match` calls
    /// bound to its columns.
    pub(crate) fn fuzzy_expansions(&self) -> Arc<FuzzyExpansions> {
        Arc::clone(&self.fuzzy_expansions)
    }

    /// [`Self::exact_filter`], and whether the scan answers it exactly. A quoted
    /// `text_match` on a column without positions is not exact: the scan narrows
    /// the rows by its words and DataFusion checks the phrase on the rows read.
    fn exact_conjunct(
        &self,
        filter: &Expr,
        fts_cols: &HashSet<&str>,
    ) -> Option<(ExactFilter, bool)> {
        let exact = self.exact_filter(filter, fts_cols)?;
        // Only a phrase needs the columns' positions; other queries skip reading them.
        if exact.texts().is_empty() {
            return Some((exact, true));
        }
        let positional = self.positional_columns();
        Some(exact.read_without_positions(&|column| positional.contains(column)))
    }

    /// Each of `filters` (the conjuncts of one `WHERE`) as [`Self::exact_conjunct`]
    /// reads it, and beside it:
    ///  - a `NOT` of an exact tree, as an exact conjunct when a positive exact
    ///    conjunct covers its column ([`negation_covered`]): the scan then
    ///    subtracts its rows;
    ///  - a `keyword` equality or `IN` list [`Self::exact_filter`] leaves to the
    ///    row filter (a common value, or one the statistics count), as an exact
    ///    conjunct when a positive exact conjunct on a column that is not
    ///    `keyword` bounds the selection. Alone, a common value's postings cost
    ///    more than one pass over its column; under another conjunct the scan
    ///    needs only the rows that conjunct keeps, and a selection made exactly
    ///    keeps the scan's count, top-k and limit answers from the index.
    ///
    /// The one classification
    /// [`supports_filters_pushdown`](TableProvider::supports_filters_pushdown)
    /// and [`scan`](TableProvider::scan) share.
    fn exact_conjuncts<'e>(
        &self,
        filters: impl IntoIterator<Item = &'e Expr>,
        fts_cols: &HashSet<&str>,
    ) -> Vec<Option<(ExactFilter, bool)>> {
        let filters: Vec<&Expr> = filters.into_iter().collect();
        let mut out: Vec<Option<(ExactFilter, bool)>> = filters
            .iter()
            .map(|filter| self.exact_conjunct(filter, fts_cols))
            .collect();
        let negated: Vec<(usize, ExactFilter)> = filters
            .iter()
            .enumerate()
            .filter(|(at, _)| out[*at].is_none())
            .filter_map(|(at, filter)| {
                let inner = negated_inner(filter)?;
                match self.exact_conjunct(&inner, fts_cols)? {
                    (tree, true) if tree.leaves().iter().all(|leaf| leaf.kind.negates()) => {
                        Some((at, tree))
                    }
                    _ => None,
                }
            })
            .collect();
        let positives: Vec<ExactFilter> = out
            .iter()
            .flatten()
            .filter(|(_, exact)| *exact)
            .map(|(tree, _)| tree.clone())
            .collect();
        let positives: Vec<&ExactFilter> = positives.iter().collect();
        let bounded_by_text = positives.iter().any(|tree| {
            let columns = tree.columns();
            !columns.is_empty()
                && columns
                    .iter()
                    .all(|column| !is_keyword_column(&self.manifest, column))
        });
        for (at, tree) in negated {
            if negation_covered(&tree, &positives) {
                out[at] = Some((ExactFilter::Not(Box::new(tree)), true));
            }
        }
        if bounded_by_text {
            let manifest = &self.manifest;
            for (at, filter) in filters.iter().enumerate() {
                if out[at].is_some() {
                    continue;
                }
                let keyword = exact_filter_on(manifest, &self.flags_indexed, filter, fts_cols)
                    .filter(|tree| {
                        let leaves = tree.leaves();
                        !leaves.is_empty()
                            && tree.texts().is_empty()
                            && leaves.iter().all(|leaf| {
                                leaf.whole() && is_keyword_column(manifest, &leaf.column)
                            })
                    });
                if let Some(tree) = keyword {
                    out[at] = Some((tree, true));
                }
            }
        }
        out
    }

    /// A scan of `rows`, the rows a top-k handed it in each of `files` (the files holding any),
    /// read at once: every file's pages for its rows in one round, as a search reads its hits,
    /// where the Parquet scan reads a file's row groups one after another. The rows come out in
    /// `projection`'s schema, each file's in file order, under the scan's meter with `note`.
    /// `None`, leaving them to the Parquet scan, when they are more than
    /// [`HANDED_TAKE_MAX_ROWS`], the scan reads no column, or decoded columns are kept across
    /// statements (whose scan serves them).
    async fn handed_rows_exec(
        &self,
        projection: Option<&[usize]>,
        files: &[Arc<SuperfileEntry>],
        rows: &HashMap<Uuid, RoaringBitmap>,
        note: Option<Arc<str>>,
    ) -> DfResult<Option<Arc<dyn ExecutionPlan>>> {
        let handed: u64 = rows.values().map(RoaringBitmap::len).sum();
        if handed > HANDED_TAKE_MAX_ROWS || self.manifest.options.decoded_columns.is_some() {
            return Ok(None);
        }
        let schema = match projection {
            Some(indices) => Arc::new(self.schema.project(indices)?),
            None => Arc::clone(&self.schema),
        };
        if schema.fields().is_empty() {
            return Ok(None);
        }
        let names: Vec<&str> = schema.fields().iter().map(|f| f.name().as_str()).collect();
        let stored = hit_output_schema(&self.manifest.stored_schema(), &names)?;
        let op_stats = self.scan_store.op_stats();
        let in_flight = self.manifest.options.superfiles_in_flight;
        let batches = try_join_bounded(
            files.iter().cloned().map(|entry| {
                let (names, stored, schema, op_stats) = (&names, &stored, &schema, &op_stats);
                async move {
                    // The top-k left deleted rows out of what it handed.
                    let locals: Vec<u32> = rows
                        .get(&entry.superfile_id)
                        .map(|found| found.iter().collect())
                        .unwrap_or_default();
                    if locals.is_empty() {
                        return Ok::<_, DataFusionError>(None);
                    }
                    let prepared = self.prepared_scan_file(Arc::clone(&entry)).await?;
                    let taken = take_file_columns(
                        &self.manifest,
                        &prepared.reader,
                        locals,
                        names,
                        stored,
                        op_stats,
                    )
                    .await?;
                    let columns = taken
                        .columns()
                        .iter()
                        .zip(schema.fields())
                        .map(|(column, field)| as_scan_type(column, field.data_type()))
                        .collect::<DfResult<Vec<_>>>()?;
                    let batch = RecordBatch::try_new(Arc::clone(schema), columns)?;
                    Ok(Some((prepared.path.to_string(), batch)))
                }
            }),
            in_flight,
        )
        .await?;
        let (paths, batches): (Vec<String>, Vec<RecordBatch>) =
            batches.into_iter().flatten().unzip();
        // `EXPLAIN` names the rows read and their files, as the Parquet scan's line would.
        let read = format!(
            "reads {} handed rows at once from {}",
            batches.iter().map(RecordBatch::num_rows).sum::<usize>(),
            paths.join(", ")
        );
        let note = match note.or_else(|| self.scan_note.clone()) {
            Some(note) => format!("{note}; {read}"),
            None => read,
        };
        let taken: Arc<dyn ExecutionPlan> =
            MemorySourceConfig::try_new_exec(&[batches], Arc::clone(&schema), None)?;
        Ok(Some(Arc::new(
            MeteredExec::new(taken, op_stats).with_note(Some(Arc::from(note))),
        )))
    }

    /// A scan of no file: one partition of no rows, in `projection`'s schema, so `COUNT(*)` is 0
    /// and a `SELECT` has the right empty shape. DataFusion checks the physical schema against
    /// the logical one, so the projection is kept, a `COUNT(*)`'s of no column included.
    fn empty_scan(&self, projection: Option<&[usize]>) -> DfResult<Arc<dyn ExecutionPlan>> {
        let projected = match projection {
            // DataFusion projects only columns this table has.
            Some(indices) => Arc::new(self.schema.project(indices).map_err(QueryError::internal)?),
            None => Arc::clone(&self.schema),
        };
        Ok(Arc::new(EmptyExec::new(projected)))
    }

    /// The conjuncts of `filters` this scan checks over its decoded rows rather than from the
    /// index, when it reads `projection` for every row it returns: no top-k or named rows. Under
    /// a plain `LIMIT` those rows are the first the check keeps, read in order until there are
    /// enough. `None` when there are none.
    ///
    /// They are the exact conjuncts whose every leaf is a word pattern (`regexp_like` over the
    /// lowercased text, see [`WordPattern`]) over a column the scan decodes anyway. The walk
    /// that answers one reads the whole dictionary, since a match may start inside a term after
    /// a non-ASCII character or cross a tokenizer cut; it then spares the scan only the pages no
    /// selected row is on, which a pattern matching in every page leaves none of. In front of
    /// the scan that read is a round trip it waits for, and its selection, spread over every
    /// page, decodes slower than the column whole. Checked over the decoded rows, as without the
    /// index, the conjunct costs the scan nothing it does not already read. An `ILIKE` or
    /// `lower(col) LIKE` keeps the dictionary: its walk is the one a rare word's scan is spared
    /// most by.
    ///
    /// A conjunct is exact only beside others (a `NOT` beside the positive conjunct it
    /// subtracts from, a `keyword` equality beside a text one, a range beside any text
    /// conjunct), so one whose reading changes once these leave is checked over the rows too:
    /// DataFusion was told the scan answers it, and checking a conjunct the index also applied
    /// is only redundant. When one of those reads a column the scan does not decode, the index
    /// keeps them all.
    ///
    /// A plain `LIMIT` reads its column for every row it returns too, and stops at the first
    /// rows the check over them keeps, as the row filter under a `LIMIT` does; a top-k ranks
    /// rows it then reads only some of, which the index serves.
    ///
    /// Under a plain `LIMIT` a pattern no word prefix narrows (see
    /// [`WordPattern::word_prefix`]) is checked over the rows even when the scan does not return
    /// its column: the scan reads the column for that check alone. Its walk visits every term of
    /// every dictionary and unions the postings of all that match, which for a pattern most rows
    /// hold reads more than the column and makes every file's whole selection before the first
    /// row returns; the rows, read in order, stop at the first that are enough. A pattern with a
    /// word prefix keeps the index: its walk reads only the dictionary blocks under the prefix.
    ///
    /// So too under a top-k, for a pattern no word prefix narrows: the top-k walk cannot check
    /// a word pattern, so the index's answer is the pattern's whole selection, a union of the
    /// postings of every term it matches in every file, ranked to keep `k` rows. Checked over
    /// the rows of a scan without the top-k, the sort above ranks what the check keeps, as it
    /// did before the index answered the pattern. Any other pattern keeps the index, which ranks
    /// its selection.
    fn decoded_conjuncts(
        &self,
        projection: Option<&[usize]>,
        filters: &[Expr],
        limit: Option<usize>,
    ) -> Option<DecodedConjuncts> {
        if self.read_rows.is_some() || self.count_range.is_some() {
            return None;
        }
        // A top-k the index ranks: a pattern over a column the scan decodes keeps the index.
        let hinted = self.top_k.is_some();
        // A plan that stops at its first rows, whose check over rows read in order stops too.
        let stops_early = limit.is_some() || self.is_ranked();
        let decoded = |column: &str| match projection {
            Some(indices) => indices
                .iter()
                .filter_map(|i| self.schema.fields().get(*i))
                .any(|field| field.name() == column),
            None => true,
        };
        let fts_cols = self.fts_cols_set();
        let before = self.exact_conjuncts(filters, &fts_cols);
        let walked: Vec<usize> = before
            .iter()
            .enumerate()
            .filter_map(|(at, conjunct)| {
                let (tree, true) = conjunct.as_ref()? else {
                    return None;
                };
                let leaves = tree.leaves();
                (!leaves.is_empty()
                    && tree.texts().is_empty()
                    && leaves.iter().all(|leaf| {
                        leaf.kind == LeafKind::Words
                            && ((decoded(&leaf.column) && !hinted)
                                || (stops_early && walks_every_term(&leaf.needle)))
                    }))
                .then_some(at)
            })
            .collect();
        if walked.is_empty() {
            return None;
        }
        let rest: Vec<(usize, &Expr)> = filters
            .iter()
            .enumerate()
            .filter(|(at, _)| !walked.contains(at))
            .collect();
        let after = self.exact_conjuncts(rest.iter().map(|(_, filter)| *filter), &fts_cols);
        // A range is exact only beside a text conjunct (`exact_ranges`), which may be the
        // walked one alone.
        let ranges_before = self.exact_ranges(filters, before.iter().any(Option::is_some));
        let ranges_after = self.exact_ranges(
            rest.iter().map(|(_, filter)| *filter),
            after.iter().any(Option::is_some),
        );
        let mut moved = walked.clone();
        for (((at, _), now), range_now) in rest.iter().zip(after).zip(ranges_after) {
            let was = before[*at].as_ref().map(|(_, exact)| *exact);
            let is = now.as_ref().map(|(_, exact)| *exact);
            let text_changed = was == Some(true) && is != Some(true);
            let range_changed =
                was.is_none() && ranges_before[*at].is_some() && range_now.is_none();
            if text_changed || range_changed {
                moved.push(*at);
            }
        }
        // DataFusion reads no column for a conjunct it was told the scan answers. Under a plain
        // `LIMIT` the scan reads the ones it does not return for the check, and drops them after
        // it; otherwise a conjunct whose columns the scan does not decode stays with the index,
        // and the walk with it.
        let mut read: Vec<usize> = Vec::new();
        for &at in &moved {
            for column in filters[at].column_refs() {
                if decoded(&column.name) {
                    continue;
                }
                let index = self.schema.index_of(&column.name).ok()?;
                if !stops_early {
                    return None;
                }
                if !read.contains(&index) {
                    read.push(index);
                }
            }
        }
        moved.sort_unstable();
        Some(DecodedConjuncts {
            walked,
            moved,
            read,
        })
    }

    /// `filters` (the conjuncts of one `WHERE`) split as the scan reads them: the
    /// ones it answers exactly, compiled into one [`ExactCheck`], and the ones
    /// the index only bounds, which DataFusion checks again above the scan.
    fn exact_selection(&self, filters: &[Expr]) -> DfResult<ExactSelection> {
        let fts_cols = self.fts_cols_set();
        let mut exact_filters: Vec<Expr> = Vec::new();
        let mut exact_conjuncts: Vec<ExactFilter> = Vec::new();
        let mut bounded: Vec<Expr> = Vec::new();
        let mut every_exact = true;
        let text: Vec<Option<(ExactFilter, bool)>> = self.exact_conjuncts(filters, &fts_cols);
        let ranges = self.exact_ranges(filters.iter(), text.iter().any(Option::is_some));
        let mut exact_ranges = Vec::new();
        for ((filter, text), range) in filters.iter().zip(text).zip(ranges) {
            match (text, range) {
                (Some((exact, is_exact)), _) => {
                    every_exact &= is_exact;
                    exact_filters.push(filter.clone());
                    exact_conjuncts.push(exact);
                }
                (None, Some(range)) => {
                    exact_filters.push(filter.clone());
                    exact_ranges.push(range);
                }
                (None, None) => bounded.push(filter.clone()),
            }
        }
        let check =
            ExactCheck::compile(&exact_filters, exact_conjuncts, exact_ranges, &self.schema)?;
        Ok(ExactSelection {
            check,
            bounded,
            every_exact,
        })
    }

    /// Where the term index says each of `terms`' postings sit in `survivors`,
    /// by column, so a superfile reads them from its postings rather than
    /// through its dictionary. `phrase_terms` are phrases, each with its column and its members,
    /// whose positions a superfile reads beside their postings where it holds every member.
    async fn located_terms(
        &self,
        terms: Vec<(String, Vec<String>)>,
        phrase_terms: &[(String, Vec<String>)],
        survivors: &[Arc<SuperfileEntry>],
    ) -> DfResult<PlanLocations> {
        #[cfg(test)]
        walk_probe::terms_located(survivors);
        // One lookup per column, its terms from every entry naming it: the locations are kept by
        // column, so a second lookup of one would replace the first's.
        let mut by_column: Vec<(String, Vec<String>)> = Vec::new();
        for (column, column_terms) in terms {
            match by_column.iter_mut().find(|(seen, _)| *seen == column) {
                Some((_, seen_terms)) => {
                    for term in column_terms {
                        if !seen_terms.contains(&term) {
                            seen_terms.push(term);
                        }
                    }
                }
                None => by_column.push((column, column_terms)),
            }
        }
        // Each column's lookups at once: they read different slices of the index.
        let located = try_join_all(by_column.into_iter().map(|(column, terms)| async move {
            let refs: Vec<&str> = terms.iter().map(String::as_str).collect();
            let at = index_locations_for(&self.manifest, &column, &refs, survivors).await?;
            let phrases: Vec<Vec<&str>> = phrase_terms
                .iter()
                .filter(|(of, _)| *of == column)
                .map(|(_, members)| members.iter().map(String::as_str).collect())
                .collect();
            Ok::<_, DataFusionError>((column, LocatedTerms::with_positions_for(&at, &phrases)))
        }))
        .await?;
        Ok(located.into_iter().collect())
    }

    fn positional_columns(&self) -> HashSet<String> {
        self.manifest
            .fts_configs()
            .into_iter()
            .filter(|config| config.positions)
            .map(|config| config.column)
            .collect()
    }

    /// Read from the term index how many rows hold each `keyword` value an
    /// equality or `IN` list among `filters` names, for [`Self::exact_filter`]
    /// to decide by. Run before the statement is optimized, as that decides
    /// the pushdown. A value read already, by this statement or another on
    /// the same snapshot, is not read again and keeps what was read first.
    /// Nothing is read without a term index; superfiles the index does not
    /// list are left out of both the value's rows and the rows it is
    /// measured against.
    ///
    /// The lookups that read them are a round trip before the statement runs, and the statement
    /// then looks up its own terms: the whole terms of `filters` and `also` (more terms by column,
    /// such as the values a grouping counts). Those are looked up beside the frequencies' values,
    /// in the same round, and the statement finds them in the index's kept runs.
    pub(crate) async fn read_value_frequencies(
        &self,
        filters: &[Expr],
        also: &[(String, Vec<String>)],
    ) {
        let manifest = &self.manifest;
        let fts_cols = self.fts_cols_set();
        let exact: Vec<ExactFilter> = filters
            .iter()
            .filter_map(|filter| exact_filter_on(manifest, &self.flags_indexed, filter, &fts_cols))
            .collect();
        let wanted = distinct_by_key(
            exact
                .iter()
                .flat_map(ExactFilter::leaves)
                .filter(|leaf| {
                    let key = (leaf.column.clone(), leaf.needle.clone());
                    leaf.whole()
                        && is_keyword_column(manifest, &leaf.column)
                        && !self.value_frequencies.contains_key(&key)
                })
                .map(|leaf| (leaf.column.as_str(), leaf.needle.as_str())),
        );
        if wanted.is_empty() {
            return;
        }
        let Some(superfiles) = manifest.complete_flat_superfiles() else {
            return;
        };
        let index = match manifest.term_index().await {
            Ok(Some(index)) => index,
            Ok(None) => return,
            Err(error) => {
                debug!(%error, "value frequencies unread: equalities read the postings");
                return;
            }
        };
        let live: HashSet<Uuid> = superfiles
            .iter()
            .filter(|entry| index.is_indexed(&entry.superfile_id))
            .map(|entry| entry.superfile_id)
            .collect();
        let out_of: u64 = superfiles
            .iter()
            .filter(|entry| live.contains(&entry.superfile_id))
            .map(|entry| entry.n_docs)
            .sum();
        // Every column's terms at once: the frequencies' values, the filters' whole terms and
        // `also`. Each column's lookup reads its own slices of the index.
        let mut ahead: Vec<(String, Vec<String>)> = also.to_vec();
        for filter in &exact {
            whole_terms_of(filter, &mut ahead);
        }
        // A `text_match` is bound to its column's analyzer only when the statement is analyzed,
        // after this: until then one on a column of another analyzer is no exact filter here.
        // Its terms are those it splits into under the column's analyzer, as the scan reads them.
        let configs = manifest.fts_configs();
        let analyzer_of = |column: &str| {
            configs
                .iter()
                .find(|config| config.column == column)
                .map(|config| config.analyzer)
        };
        for filter in filters {
            if let Some((column, tokens)) = text_match_terms(filter, analyzer_of) {
                add_terms(&mut ahead, &column, tokens);
            }
        }
        for (column, needles) in &wanted {
            add_terms(&mut ahead, column, needles.iter().map(|n| (*n).to_owned()));
        }
        join_all(ahead.iter().map(|(column, terms)| {
            let index = &index;
            async move {
                let Some(field) = manifest.field_id(column) else {
                    return;
                };
                let refs: Vec<&str> = terms.iter().map(String::as_str).collect();
                if let Err(error) = index.runs_many(field, &refs).await {
                    debug!(%error, column, "a statement's terms were not looked up ahead of it");
                }
            }
        }))
        .await;
        for (column, needles) in wanted {
            let Some(field) = manifest.field_id(column) else {
                continue;
            };
            let runs = match index.runs_many(field, &needles).await {
                Ok(runs) => runs,
                Err(error) => {
                    debug!(%error, column, "value frequencies unread");
                    continue;
                }
            };
            for (needle, runs) in needles.into_iter().zip(runs) {
                let rows = postings_of(&runs)
                    .filter(|posting| {
                        index
                            .superfile_id(posting.superfile)
                            .is_some_and(|id| live.contains(&id))
                    })
                    .map(|posting| posting.df)
                    .sum();
                self.value_frequencies
                    .entry((column.to_string(), needle.to_string()))
                    .or_insert(ValueFrequency { rows, out_of });
            }
        }
    }

    /// The analyzer whose terms a whole-term leaf on `column` names: the
    /// column's own, `standard` for a `text_match` and `keyword` for an
    /// equality (see [`ExactFilter`]). A leaf is built only on a column the
    /// table indexes; `standard`, the function's analyzer, otherwise.
    /// The rows of each group of `terms` of a `json_path` column in one superfile, for an exact
    /// leaf (see [`LeafKind::JsonPath`]): the rows holding any term of the group, those holding
    /// the column's unindexed marker doubtful and the rest proven. One result per group.
    #[allow(clippy::too_many_arguments)]
    async fn json_rows(
        &self,
        reader: &SuperfileReader,
        file_column: &str,
        column: &str,
        terms: &[Vec<&str>],
        memos: &TermMemos,
        dict: &QueryDict,
        space: SetSpace,
    ) -> Result<(Vec<ContainsRows>, MatchWork), ReadError> {
        // Every group's terms, then the marker, in one read.
        let mut flat: Vec<&str> = terms.iter().flatten().copied().collect();
        flat.push(UNINDEXED_TERM);
        let (mut rows, work) = reader
            .term_rows(
                file_column,
                self.whole_term_analyzer(column),
                &flat,
                memos.get(column).map(Arc::as_ref),
                dict,
                space,
                Some(&self.manifest.options.reader_pool),
            )
            .await?;
        let unread = rows.pop().map(|rows| rows.proven).unwrap_or_default();
        let mut rows = rows.into_iter();
        let grouped = terms
            .iter()
            .map(|group| {
                let held = rows
                    .by_ref()
                    .take(group.len())
                    .fold(RoaringBitmap::new(), |held, rows| held | rows.proven);
                ContainsRows {
                    proven: held - &unread,
                    doubtful: unread.clone(),
                }
            })
            .collect();
        Ok((grouped, work))
    }

    fn whole_term_analyzer(&self, column: &str) -> &'static str {
        self.manifest
            .try_fts_tokenizer_for(column)
            .map_or(STANDARD_TOKENIZER, |tokenizer| tokenizer.name())
    }

    /// Whether the index answers or narrows any of `filters`: a scan carrying it
    /// returns fewer rows than the manifest's statistics describe.
    pub(crate) fn has_exact_filter(&self, filters: &[Expr]) -> bool {
        let fts_cols = self.fts_cols_set();
        filters
            .iter()
            .any(|filter| self.exact_filter(filter, &fts_cols).is_some())
    }

    /// Whether every row of the table holds `filter`, a comparison or a `BETWEEN` of a
    /// range-indexed column against literals ([`exact_range`]), by every superfile's statistics
    /// ([`range_covers`]): the column holds no NULL in any of them, and each one's values lie in
    /// the interval. A time window over every file of a table is one. `false` when the
    /// statistics are not loaded, the table's superfiles are not all in memory, or one cannot
    /// say.
    pub(crate) fn holds_for_every_row(&self, filter: &Expr) -> bool {
        if !self.manifest.statistics_loaded() {
            return false;
        }
        let range_cols = self.manifest.table_schema().range_column_types();
        let Some((field, data_type, lo, hi)) = exact_range(filter, &range_cols) else {
            return false;
        };
        self.manifest
            .complete_flat_superfiles()
            .is_some_and(|files| {
                // A part's statistics groups at a time (see `SectionWalkHold`).
                let mut walk = SectionWalkHold::default();
                files.iter().all(|entry| {
                    walk.enter(entry, &[field]);
                    range_covers(entry, field, &data_type, lo, hi)
                })
            })
    }

    /// Each of `filters` as an exact interval on a range-indexed column
    /// ([`exact_range`]), or `None`. Only beside a conjunct the dictionary
    /// answers or narrows (`with_text`): the scan then intersects the range
    /// index's rows with the dictionary's, and with every conjunct exact
    /// DataFusion hands the scan its `LIMIT`. Alone, a range is not one of
    /// these: the scan only prunes by it, and [`supports_filters_pushdown`]
    /// leaves it to a `FilterExec`, which the covered-aggregate rewrite and
    /// the counting scan rely on, unless every row of the table holds it
    /// ([`Self::holds_for_every_row`]), when pruning by it keeps every row and
    /// it is pushed exact. [`supports_filters_pushdown`] and [`scan`] decide
    /// the same way over the same conjuncts.
    fn exact_ranges<'e>(
        &self,
        filters: impl IntoIterator<Item = &'e Expr>,
        with_text: bool,
    ) -> Vec<Option<(FieldId, DataType, u64, u64)>> {
        let range_cols = self.manifest.table_schema().range_column_types();
        filters
            .into_iter()
            .map(|filter| {
                with_text
                    .then(|| exact_range(filter, &range_cols))
                    .flatten()
            })
            .collect()
    }

    /// The rows of one superfile its exact conjuncts hold for, within
    /// `bound` (the other conjuncts' candidate rows, when the index bounded
    /// them). A word leaf's rows come from the dictionary
    /// ([`SuperfileReader::contains_rows`]), each column walked once for
    /// all its needles, and a phrase leaf's from the positions
    /// ([`SuperfileReader::text_rows`]), or held doubtful in a file written
    /// without positions; the leaves combine through the conjuncts' `AND` /
    /// `OR` tree ([`ExactFilter::rows`]), and the rows that leaves doubtful
    /// are checked against their stored text, tombstoned ones left out
    /// first since the scan skips them anyway. A file holding none of a
    /// leaf's column gives it no rows; one with no postings for it holds
    /// every live row doubtful.
    ///
    /// A `bound` of at most `gate` rows — the bounded path's own selection
    /// limit — skips the dictionary: its rows are checked against their
    /// text directly. That is exact too, and far cheaper than walking the
    /// whole dictionary and unioning every covered term's postings only to
    /// keep the few rows the bound allows.
    ///
    /// In [`SetSpace::BlobIds`] the index's documents are never turned into
    /// rows, so no doc-id map is read: only the doubtful ones are, through
    /// the pages they fall in, to check them against their text. A caller
    /// asks for blob ids only with no `bound`, no tombstones and no range
    /// conjunct the file's statistics leave in doubt (see
    /// [`Self::selection_in`]), all of which are rows.
    async fn exact_rows(
        &self,
        reader: &Arc<SuperfileReader>,
        entry: &SuperfileEntry,
        check: &ExactCheck,
        memos: &TermMemos,
        bound: Option<&RoaringBitmap>,
        gate: u64,
        tombstones: &RoaringBitmap,
        batch_size: usize,
        limit: Option<u64>,
        space: SetSpace,
    ) -> DfResult<(Selected, MatchWork)> {
        let pool: &ThreadPool = &self.manifest.options.reader_pool;
        let mut work = MatchWork::default();
        if space == SetSpace::BlobIds && (bound.is_some() || !tombstones.is_empty()) {
            return Err(DataFusionError::Internal(
                "exact rows in blob ids under a bound or beside deleted rows".into(),
            ));
        }
        if let Some(bound) = bound.filter(|bound| bound.len() <= gate) {
            let checked = bound - tombstones;
            let verified = check
                .rows_holding(&self.manifest, reader, &checked, batch_size)
                .await?;
            self.count_rows_checked(checked.len(), verified.len());
            return Ok((Selected::rows(verified), work));
        }
        // text_match looks its terms up one at a time; they share one dictionary read while the
        // budget has room.
        let dict = QueryDict::with_budget(&self.manifest.options.connection_memory_budget);
        // Under a LIMIT, any `limit` live rows of the selection answer it
        // (see `exact_limit`). When the selection is one `OR` of whole terms
        // and nothing else narrows it, each term's rows are all rows the
        // selection keeps, so the terms are read one at a time until their
        // union holds that many: a common term ends the read, and the rarer
        // terms after it cost nothing.
        if let Some(limit) = limit
            && bound.is_none()
            && check.ranges.is_empty()
            && let Some(leaves) = check.whole_or_leaves()
        {
            let mut rows = RoaringBitmap::new();
            let mut every_leaf_read = true;
            for leaf in leaves {
                let file_column =
                    reader.fts_label(self.manifest.field_id(&leaf.column), &leaf.column);
                let Some(file_column) = file_column else {
                    // A file without the flag index: the general path below
                    // checks its rows against the flags' columns.
                    if leaf.column == FLAGS_COLUMN {
                        every_leaf_read = false;
                        break;
                    }
                    // A file that holds none of the column has no row.
                    continue;
                };
                let read = reader
                    .term_rows(
                        file_column,
                        self.whole_term_analyzer(&leaf.column),
                        &[leaf.needle.as_str()],
                        memos.get(&leaf.column).map(Arc::as_ref),
                        &dict,
                        space,
                        Some(pool),
                    )
                    .await;
                match read {
                    Ok((mut leaf_rows, leaf_work)) => {
                        work.merge(leaf_work);
                        if let Some(leaf_rows) = leaf_rows.pop() {
                            rows |= leaf_rows.proven;
                        }
                    }
                    // No postings for the term's column here: the general
                    // path below checks this superfile's rows by their text.
                    Err(e) if holds_no_postings(&e) => {
                        every_leaf_read = false;
                        break;
                    }
                    Err(e) => return Err(QueryError::from(e).into()),
                }
                if rows.len().saturating_sub(rows.intersection_len(tombstones)) >= limit {
                    return Ok((Selected::proven(space, rows), work));
                }
            }
            // Every term read and still short of the limit: the union is the
            // whole selection.
            if every_leaf_read {
                return Ok((Selected::proven(space, rows), work));
            }
        }
        // A `NOT` beside positive conjuncts the index counts at most `gate` rows of here, whose
        // negated terms' postings the memos left out (see `exact_memos`): the positive rows
        // first, then those few checked against their text, so those postings are never read.
        // Only in rows: in blob ids the negated terms' postings are read instead.
        if space == SetSpace::Rows
            && bound.is_none()
            && let Some(positives) = check.without_negations()
            && check
                .positive_bound(&|column, term| memo_df(memos, column, term))
                .is_some_and(|rows| rows <= gate)
            && !negations_held(check, memos)
        {
            let (rows, positive_work) = Box::pin(self.exact_rows(
                reader,
                entry,
                &positives,
                memos,
                None,
                gate,
                tombstones,
                batch_size,
                None,
                SetSpace::Rows,
            ))
            .await?;
            let rows = rows.into_rows();
            work.merge(positive_work);
            let candidates = &rows - tombstones;
            #[cfg(test)]
            walk_probe::text_checked(entry.superfile_id, candidates.len());
            let verified = check
                .rows_holding(&self.manifest, reader, &candidates, batch_size)
                .await?;
            self.count_rows_checked(candidates.len(), verified.len());
            return Ok((Selected::rows(verified), work));
        }
        // By kind: those that must be an indexed term (`text_match`, first), those an indexed term
        // must contain (`ILIKE`, `lower(col) LIKE`), and the word patterns an indexed term must
        // match (`regexp_like`).
        let by_column = check.filter.needles_by_column();
        let budget = &self.manifest.options.connection_memory_budget;
        let mut leaf_rows: HashMap<(&str, &str, LeafKind), ContainsRows> = HashMap::new();
        for ((kind, column), needles) in by_column {
            let whole = kind == LeafKind::Term;
            // The file's label for the column, its old name after a rename.
            let file_column = reader.fts_label(self.manifest.field_id(column), column);
            // A file analyzed before the index wrote positioned paths holds
            // no positioned term: each is read as its `[]` term there, whose
            // rows hold the positioned term's and are all checked against
            // their text.
            let any_element: Vec<Option<String>> = match file_column {
                Some(file_column)
                    if matches!(
                        kind,
                        LeafKind::JsonPath | LeafKind::JsonValue | LeafKind::JsonPrefix
                    ) && reader.fts().is_none_or(|fts| {
                        fts.analysis_revision(file_column) < POSITIONS_REVISION
                    }) =>
                {
                    needles
                        .iter()
                        .map(|needle| any_element_term(needle))
                        .collect()
                }
                _ => Vec::new(),
            };
            let lookups: Vec<&str> = needles
                .iter()
                .enumerate()
                .map(|(at, needle)| {
                    any_element
                        .get(at)
                        .and_then(Option::as_deref)
                        .unwrap_or(needle)
                })
                .collect();
            let read = match file_column {
                // A file written without the flag index (before it existed,
                // or by an engine that drops it) holds its flags only in
                // their columns: every live row is doubtful, and is checked
                // against them.
                None if column == FLAGS_COLUMN => Ok((
                    vec![every_live_row_doubtful(reader, tombstones); needles.len()],
                    MatchWork::default(),
                )),
                // A file that holds none of the column has no row.
                None => Ok((
                    vec![ContainsRows::default(); needles.len()],
                    MatchWork::default(),
                )),
                Some(file_column) if whole => {
                    reader
                        .term_rows(
                            file_column,
                            self.whole_term_analyzer(column),
                            &needles,
                            memos.get(column).map(Arc::as_ref),
                            &dict,
                            space,
                            Some(pool),
                        )
                        .await
                }
                Some(file_column) if matches!(kind, LeafKind::JsonPath | LeafKind::JsonValue) => {
                    let terms: Vec<Vec<&str>> =
                        lookups.iter().map(|lookup| vec![*lookup]).collect();
                    self.json_rows(reader, file_column, column, &terms, memos, &dict, space)
                        .await
                }
                Some(file_column) if kind == LeafKind::JsonPrefix => {
                    // Each prefix's strings, from the dictionary; past
                    // [`JSON_PREFIX_MAX_TERMS`] of them, every live row is
                    // checked against its text instead.
                    let patterns: Vec<TermPattern<'_>> = lookups
                        .iter()
                        .map(|lookup| TermPattern::Prefix(lookup))
                        .collect();
                    let expanded = reader
                        .expand_terms(
                            file_column,
                            &patterns,
                            false,
                            JSON_PREFIX_MAX_TERMS,
                            false,
                            Some(pool),
                            &dict,
                        )
                        .await;
                    match expanded {
                        Ok((expansions, expand_work)) => {
                            work.merge(expand_work);
                            match expansions.into_iter().collect::<Option<Vec<Vec<String>>>>() {
                                Some(expansions) => {
                                    let terms: Vec<Vec<&str>> = expansions
                                        .iter()
                                        .map(|terms| terms.iter().map(String::as_str).collect())
                                        .collect();
                                    self.json_rows(
                                        reader,
                                        file_column,
                                        column,
                                        &terms,
                                        memos,
                                        &dict,
                                        space,
                                    )
                                    .await
                                }
                                None => Ok((
                                    vec![
                                        every_live_row_doubtful(reader, tombstones);
                                        needles.len()
                                    ],
                                    MatchWork::default(),
                                )),
                            }
                        }
                        Err(e) => Err(e),
                    }
                }
                Some(file_column)
                    if matches!(kind, LeafKind::Contains | LeafKind::LowerContains) =>
                {
                    // This walk reads its own copy; the shared one is not held through it.
                    dict.give_back();
                    reader
                        .contains_rows(
                            file_column,
                            &needles,
                            kind == LeafKind::Contains,
                            Some(pool),
                            Some(budget),
                            space,
                        )
                        .await
                }
                Some(file_column) if kind == LeafKind::Fuzzy => {
                    // Each needle is a fuzzy word's canonical spelling, which parses.
                    let fuzzy = needles
                        .iter()
                        .map(|needle| {
                            FuzzyWord::parse(needle).ok_or_else(|| {
                                DataFusionError::Internal(format!(
                                    "exact rows: {needle:?} is not a fuzzy word"
                                ))
                            })
                        })
                        .collect::<DfResult<Vec<_>>>()?;
                    dict.give_back();
                    reader
                        .fuzzy_rows(
                            file_column,
                            &fuzzy.iter().collect::<Vec<_>>(),
                            Some(pool),
                            Some(budget),
                            space,
                        )
                        .await
                }
                Some(file_column) => {
                    // Each needle is a word pattern's canonical spelling, which parses.
                    let patterns = needles
                        .iter()
                        .map(|needle| {
                            WordPattern::parse(needle).ok_or_else(|| {
                                DataFusionError::Internal(format!(
                                    "exact rows: {needle:?} is not a word pattern"
                                ))
                            })
                        })
                        .collect::<DfResult<Vec<_>>>()?;
                    dict.give_back();
                    reader
                        .word_rows(
                            file_column,
                            &patterns.iter().collect::<Vec<_>>(),
                            Some(pool),
                            Some(budget),
                            space,
                        )
                        .await
                }
            };
            let (mut rows, column_work) = match read {
                Ok(read) => read,
                // A column this superfile holds no postings of
                // the column's analyzer for (it was written before the
                // column's index, or under another analyzer): every live
                // row is doubtful, so each is checked against its text
                // below.
                Err(e) if holds_no_postings(&e) => (
                    vec![every_live_row_doubtful(reader, tombstones); needles.len()],
                    MatchWork::default(),
                ),
                // A `lower(col) LIKE` was a streamed text check before the index answered it,
                // and never refused for memory, so over budget it is that check again. An
                // `ILIKE` keeps the refusal its exact path has always had.
                Err(ReadError::Fts(e))
                    if kind == LeafKind::LowerContains && e.over_budget().is_some() =>
                {
                    (
                        vec![every_live_row_doubtful(reader, tombstones); needles.len()],
                        MatchWork::default(),
                    )
                }
                Err(e) => return Err(QueryError::from(e).into()),
            };
            // One result per needle, or the zip below would pair needles
            // with another needle's rows.
            if rows.len() != needles.len() {
                return Err(DataFusionError::Internal(format!(
                    "exact rows of column {column:?}: {} results for {} needles",
                    rows.len(),
                    needles.len()
                )));
            }
            for (rows, any_element) in rows.iter_mut().zip(&any_element) {
                if any_element.is_some() {
                    rows.doubtful |= std::mem::take(&mut rows.proven);
                }
            }
            work.merge(column_work);
            leaf_rows.extend(
                needles
                    .into_iter()
                    .map(|needle| (column, needle, kind))
                    .zip(rows),
            );
        }
        // Phrase rows come from the positions. The walk reads its own dictionary,
        // so give the shared one back first.
        dict.give_back();
        let mut text_rows: Vec<(&ExactText, ContainsRows)> = Vec::new();
        for text in check.filter.texts() {
            if text_rows.iter().any(|(seen, _)| *seen == text) {
                continue;
            }
            // A file that holds none of the column has no row.
            let Some(file_column) =
                reader.fts_label(self.manifest.field_id(&text.column), &text.column)
            else {
                text_rows.push((text, ContainsRows::default()));
                continue;
            };
            // A fuzzy word is read as the terms it expands to, which the scan
            // puts in its place before any row is read (`prepare_fuzzies`).
            if !text.query.fuzzies.is_empty() {
                return Err(DataFusionError::Internal(format!(
                    "text_match on {:?}: a fuzzy word reached a file unexpanded",
                    text.column
                )));
            }
            let words: Vec<&str> = text.query.words.iter().map(String::as_str).collect();
            let read = reader
                .text_rows(
                    file_column,
                    self.whole_term_analyzer(&text.column),
                    &words,
                    &text.query.phrases,
                    text.mode,
                    memos.get(&text.column).map(Arc::as_ref),
                    Some(pool),
                    space,
                )
                .await;
            let rows = match read {
                Ok((rows, text_work)) => {
                    work.merge(text_work);
                    rows
                }
                // A file without positions under a column that has them (one
                // written before field ids, which reads the old index by
                // name): check the rows holding the words against their text.
                Err(e) if lacks_positions(&e) => {
                    let terms = text.query.tokens();
                    let terms: Vec<&str> = terms.iter().map(String::as_str).collect();
                    // One dictionary read for all the terms; the shared one was given back.
                    let dict =
                        QueryDict::with_budget(&self.manifest.options.connection_memory_budget);
                    let (rows, term_work) = reader
                        .term_rows(
                            file_column,
                            self.whole_term_analyzer(&text.column),
                            &terms,
                            memos.get(&text.column).map(Arc::as_ref),
                            &dict,
                            space,
                            Some(pool),
                        )
                        .await
                        .map_err(QueryError::from)?;
                    // One result per term, or the lookup below would pair a
                    // term with another term's rows.
                    if rows.len() != terms.len() {
                        return Err(DataFusionError::Internal(format!(
                            "phrase rows of column {:?}: {} results for {} terms",
                            text.column,
                            rows.len(),
                            terms.len()
                        )));
                    }
                    work.merge(term_work);
                    let superset = text
                        .superset()
                        .rows(
                            &|leaf| {
                                terms
                                    .iter()
                                    .zip(&rows)
                                    .find(|(term, _)| **term == leaf.needle)
                                    .map(|(_, rows)| rows.clone())
                                    .unwrap_or_default()
                            },
                            &|_| ContainsRows::default(),
                        )
                        .ok_or_else(lone_negation)?;
                    ContainsRows {
                        proven: RoaringBitmap::new(),
                        doubtful: superset.proven | superset.doubtful,
                    }
                }
                // No postings here: check every live row against its text, as for a word.
                Err(e) if holds_no_postings(&e) => every_live_row_doubtful(reader, tombstones),
                Err(e) => return Err(QueryError::from(e).into()),
            };
            text_rows.push((text, rows));
        }
        drop(dict);
        // If this file may hold a NULL in a negated flag, a row where the
        // flag is not true may be NULL, and NOT NULL drops the row: check
        // those rows against their values.
        let mut every_row: Option<ContainsRows> = None;
        for (leaf, flag) in check.negated_flags() {
            let holds_no_null = entry
                .scalar_stats
                .column(flag)
                .is_some_and(|stats| stats.null_count() == Some(0));
            if holds_no_null {
                continue;
            }
            let key = (leaf.column.as_str(), leaf.needle.as_str(), leaf.kind);
            let Some(rows) = leaf_rows.get_mut(&key) else {
                continue;
            };
            let every =
                every_row.get_or_insert_with(|| every_live_row_doubtful(reader, tombstones));
            rows.doubtful |= &every.doubtful - &rows.proven;
        }
        // Every leaf the tree reads has its rows; checked up front so the
        // lookups below cannot miss.
        if let Some(leaf) = check.filter.leaves().into_iter().find(|leaf| {
            !leaf_rows.contains_key(&(leaf.column.as_str(), leaf.needle.as_str(), leaf.kind))
        }) {
            return Err(DataFusionError::Internal(format!(
                "exact rows of column {:?}: no result for needle {:?}",
                leaf.column, leaf.needle
            )));
        }
        if let Some(text) = check
            .filter
            .texts()
            .into_iter()
            .find(|text| !text_rows.iter().any(|(seen, _)| seen == text))
        {
            return Err(DataFusionError::Internal(format!(
                "exact rows of column {:?}: no result for a phrase",
                text.column
            )));
        }
        let mut rows = check
            .filter
            .rows(
                &|leaf| {
                    leaf_rows
                        .get(&(leaf.column.as_str(), leaf.needle.as_str(), leaf.kind))
                        .cloned()
                        .unwrap_or_default()
                },
                &|text| {
                    text_rows
                        .iter()
                        .find(|(seen, _)| *seen == text)
                        .map(|(_, rows)| rows.clone())
                        .unwrap_or_default()
                },
            )
            .ok_or_else(lone_negation)?;
        // The range conjuncts, from the range index: its rows are exactly
        // the interval's. A superfile without the index has its rows
        // checked against their values instead, with the rest below.
        for (field, data_type, lo, hi) in &check.ranges {
            // In blob ids every range holds every row of this file: the caller checked it
            // against the file's statistics.
            if space == SetSpace::BlobIds {
                continue;
            }
            if lo > hi {
                // An empty interval holds no row.
                rows.proven = RoaringBitmap::new();
                rows.doubtful = RoaringBitmap::new();
                continue;
            }
            match reader
                .range_rows(*field, data_type, *lo, *hi, Some(pool))
                .await
                .map_err(QueryError::from)?
            {
                Some(in_range) => {
                    rows.proven &= &in_range;
                    rows.doubtful &= &in_range;
                }
                None => {
                    rows.doubtful |= &rows.proven;
                    rows.proven = RoaringBitmap::new();
                }
            }
        }
        if let Some(bound) = bound {
            rows.proven &= bound;
            rows.doubtful &= bound;
        }
        rows.doubtful -= tombstones;
        // The doubtful documents become rows to be checked: through the pages of the doc-id map
        // they fall in, in blob ids.
        let doubtful = match space {
            SetSpace::Rows => rows.doubtful,
            SetSpace::BlobIds if rows.doubtful.is_empty() => RoaringBitmap::new(),
            // Every row, whichever way they are numbered.
            SetSpace::BlobIds if rows.doubtful.len() == reader.n_docs() => rows.doubtful,
            SetSpace::BlobIds => {
                let ids = Admitted::BlobIds(Arc::new(rows.doubtful));
                let rows = reader.admitted_rows(&ids).await.map_err(QueryError::from)?;
                Arc::unwrap_or_clone(rows)
            }
        };
        let verified = check
            .rows_holding(&self.manifest, reader, &doubtful, batch_size)
            .await?;
        self.count_rows_checked(doubtful.len(), verified.len());
        Ok((
            Selected {
                space,
                proven: rows.proven,
                checked: verified,
            },
            work,
        ))
    }

    /// The rows of `survivors` the counted `range` holds (see
    /// [`Self::count_range`]), as rows with no columns for `COUNT(*)` to
    /// count. Each superfile's range index counts its interval — the blocks
    /// wholly inside it from the directory, the at most two it cuts by
    /// decoding them — and a superfile with deleted rows reads its
    /// interval's rows to leave those out. A superfile with no range index
    /// over the column (written before the column was indexed, or before
    /// its type changed) is scanned instead, with `filters` applied above
    /// the scan, and its rows are counted beside the others.
    async fn range_count_exec(
        &self,
        state: &dyn Session,
        survivors: &[Arc<SuperfileEntry>],
        range: &CountedRange,
        filters: &[Expr],
        now: Instant,
    ) -> DfResult<Arc<dyn ExecutionPlan>> {
        let (total, unindexed) = self.range_index_count(survivors, range, now).await?;
        let counted = columnless_rows(total, state.config().batch_size())?;
        if unindexed.is_empty() {
            return Ok(counted);
        }
        let rows = self
            .unindexed_range_rows(state, unindexed, range, filters)
            .await?;
        UnionExec::try_new(vec![counted, rows])
    }

    /// `COUNT(*)` of the rows `filters` hold, `range` being those filters as
    /// one interval on a range-indexed column ([`Self::counted_range`]),
    /// counted as a counting scan counts them ([`Self::range_count_exec`]):
    /// one bucket of a [`RangeCounts`] row. With no `range` (and no
    /// filters), every live row: each superfile's rows less its deleted
    /// ones, read from the manifest and the tombstones alone.
    pub(crate) async fn counted_rows(
        &self,
        state: &dyn Session,
        range: Option<&CountedRange>,
        filters: &[Expr],
    ) -> DfResult<u64> {
        let (total, unindexed) = self.index_count(range, filters).await?;
        let Some(range) = range.filter(|_| !unindexed.is_empty()) else {
            return Ok(total);
        };
        let rows = self
            .unindexed_range_rows(state, unindexed, range, filters)
            .await?;
        let scanned: usize = collect(rows, state.task_ctx())
            .await?
            .iter()
            .map(RecordBatch::num_rows)
            .sum();
        Ok(total + scanned as u64)
    }

    /// [`Self::counted_rows`] from the range index, the manifest and the
    /// tombstones alone, with no scan and so no session: `None` when a
    /// superfile the filters keep has no range index over the column.
    pub(crate) async fn indexed_rows(
        &self,
        range: Option<&CountedRange>,
        filters: &[Expr],
    ) -> DfResult<Option<u64>> {
        let (total, unindexed) = self.index_count(range, filters).await?;
        Ok(unindexed.is_empty().then_some(total))
    }

    /// The rows the filters' superfiles hold by their range index (every
    /// live row with no `range`), and the superfiles with no range index
    /// over the column, which the count leaves out.
    async fn index_count(
        &self,
        range: Option<&CountedRange>,
        filters: &[Expr],
    ) -> DfResult<(u64, HashSet<Uuid>)> {
        let survivors = self.select_survivors(filters).await?;
        if survivors.is_empty() {
            return Ok((0, HashSet::new()));
        }
        let now = Instant::now();
        self.prefetch_tombstones(&survivors, now).await;
        if let Some(range) = range {
            return self.range_index_count(&survivors, range, now).await;
        }
        let mut live = 0u64;
        for entry in &survivors {
            live += self.live_rows(entry, now)?;
        }
        Ok((live, HashSet::new()))
    }

    /// The groups of `keys`' values over the rows `filters` hold, counted from the
    /// postings, over this provider's snapshot (see [`GroupCounts`]).
    pub(crate) fn group_counts_table(
        &self,
        keys: Vec<(String, Vec<String>)>,
        key_fields: Vec<Field>,
        filters: Vec<Expr>,
    ) -> GroupCounts {
        GroupCounts::new(self.sibling(), keys, key_fields, filters)
    }

    /// A row of range counts, one per bucket, over this provider's snapshot
    /// (see [`RangeCounts`]).
    pub(crate) fn range_counts(&self, buckets: Vec<RangeBucket>) -> RangeCounts {
        RangeCounts::new(self.sibling(), buckets)
    }

    /// Whether the scan answers every one of `filters` exactly, and there is one:
    /// it then keeps no filter above it, and its rows are the selection's.
    pub(crate) fn answers_exactly(&self, filters: &[Expr]) -> bool {
        self.exact_selection(filters).is_ok_and(|selection| {
            selection.check.is_some() && selection.bounded.is_empty() && selection.every_exact
        })
    }

    /// Per group of `keys`' values, the live rows `filters` hold, every conjunct of
    /// which the scan answers exactly ([`Self::answers_exactly`]): `GROUP BY keys,
    /// COUNT(*)` over them. Each key is a `keyword` column, with `values` its
    /// values as the statistics list them (see the covered-aggregate rewrite).
    ///
    /// In each superfile, the selection's rows less its deleted ones, and each
    /// value's rows from its postings: a group's count is the rows the selection
    /// and its values share, with no column read. A row in no group (a NULL, or a
    /// value the statistics do not list) has its keys read and is counted by
    /// them, as is every row of a superfile with no `keyword` postings for a key.
    /// Where the term index counts every document of a superfile under one of a key's values,
    /// the value with the most is not read: its rows are the selection's no other value holds.
    /// Groups no row holds are left out.
    pub(crate) async fn group_counts(
        &self,
        keys: &[(String, Vec<String>)],
        filters: &[Expr],
        batch_size: usize,
    ) -> DfResult<Vec<(Vec<Option<String>>, u64)>> {
        // The keys' values are located beside the selection's terms, in the same lookups. In a
        // file the term index says may hold rows of the selection, the values' postings are read
        // beside the selection's, one round trip on a cold store rather than one after the
        // other; should the file turn out to hold none, they were read for nothing. In a file
        // the index counts no row of the selection in, they are not read.
        let (plan, key_locations) = self
            .exact_plan_locating(filters, "a grouped count", keys.to_vec())
            .await?;
        let key_names: Vec<String> = keys.iter().map(|(key, _)| key.clone()).collect();
        let key_schema = Arc::new(
            self.schema.project(
                &key_names
                    .iter()
                    .map(|key| self.schema.index_of(key))
                    .collect::<Result<Vec<_>, _>>()?,
            )?,
        );
        let in_flight = self.manifest.options.superfiles_in_flight;
        // Each file on a task of its own (see [`try_join_tasks`]), so the files' decodes and
        // groupings run side by side; what the tasks share is owned.
        let provider = Arc::new(self.sibling());
        let (plan, key_locations) = (Arc::new(plan), Arc::new(key_locations));
        let (keys, key_names) = (Arc::new(keys.to_vec()), Arc::new(key_names));
        let survivors = plan.survivors.clone();
        let per_file = try_join_tasks(
            survivors.into_iter().map(|entry| {
                let (provider, plan, key_locations, keys, key_names, key_schema) = (
                    Arc::clone(&provider),
                    Arc::clone(&plan),
                    Arc::clone(&key_locations),
                    Arc::clone(&keys),
                    Arc::clone(&key_names),
                    Arc::clone(&key_schema),
                );
                async move {
                    let reader = provider.plan_reader(&plan, &entry).await?;
                    // Where every document of the file holds one of a key's listed values, the
                    // value with the most documents is the selection's rows no other value
                    // holds: its postings, often the most of the file's, are not read.
                    let complemented = complemented_values(
                        &keys,
                        &key_locations,
                        entry.superfile_id,
                        reader.n_docs(),
                    );
                    let skipped = |column: &str, term: &str| {
                        keys.iter().zip(&complemented).any(|((key, values), skip)| {
                            key == column && skip.is_some_and(|at| values[at] == term)
                        })
                    };
                    let keys_beside = plan.may_select(entry.superfile_id).then(|| {
                        memos_from_plan_locations_except(
                            reader.as_ref(),
                            &key_locations,
                            entry.superfile_id,
                            &skipped,
                        )
                    });
                    let selecting = provider.selection_in(
                        &plan,
                        &entry,
                        Arc::clone(&reader),
                        batch_size,
                        false,
                    );
                    let ((reader, selected), key_memos) = match keys_beside {
                        Some(keys) => {
                            let (selection, memos) = join(selecting, keys).await;
                            (selection?, Some(memos))
                        }
                        None => (selecting.await?, None),
                    };
                    if selected.len() == 0 {
                        return Ok::<_, DataFusionError>(HashMap::new());
                    }
                    let key_memos = match key_memos {
                        Some(memos) => memos,
                        None => {
                            memos_from_plan_locations_except(
                                reader.as_ref(),
                                &key_locations,
                                entry.superfile_id,
                                &skipped,
                            )
                            .await
                        }
                    };
                    // The proven documents are grouped by the values' postings, in the space they
                    // were found in; the rows checked against their text, and any document no
                    // value's postings hold (a NULL, a value the statistics do not list), have
                    // their keys read.
                    let Selected {
                        space,
                        proven,
                        checked,
                    } = selected;
                    let (mut counts, ungrouped) = match provider
                        .key_value_rows(&reader, &keys, &key_memos, space, &complemented)
                        .await?
                    {
                        Some(value_rows) => {
                            let mass = value_rows
                                .iter()
                                .flatten()
                                .map(RoaringBitmap::len)
                                .sum::<u64>()
                                + proven.len();
                            let keys = Arc::clone(&keys);
                            let complemented = complemented.clone();
                            let grouping = move || {
                                timed_section(|| {
                                    let mut value_rows = value_rows;
                                    fill_complements(&mut value_rows, &complemented, &proven);
                                    group_by_postings(&keys, proven, &value_rows)
                                })
                            };
                            // Intersecting many values' documents with the selection's is CPU,
                            // so a large grouping runs on the reader pool.
                            let (grouped, ns) = match mass >= POOL_MIN_POSTING_MASS {
                                true => run_on_pool_unless_blocking(
                                    Some(&provider.manifest.options.reader_pool),
                                    "grouped count",
                                    grouping,
                                )
                                .await
                                .map_err(QueryError::internal)?,
                                false => grouping(),
                            };
                            add_kernel_cpu_ns(ns);
                            grouped
                        }
                        None => (HashMap::new(), proven),
                    };
                    let ungrouped = match space {
                        SetSpace::Rows => ungrouped,
                        SetSpace::BlobIds if ungrouped.is_empty() => ungrouped,
                        SetSpace::BlobIds => Arc::unwrap_or_clone(
                            reader
                                .admitted_rows(&Admitted::BlobIds(Arc::new(ungrouped)))
                                .await
                                .map_err(QueryError::from)?,
                        ),
                    };
                    let rest = ungrouped | &checked;
                    if !rest.is_empty() {
                        let names: Vec<&str> = key_names.iter().map(String::as_str).collect();
                        let batch = take_file_columns(
                            &provider.manifest,
                            &reader,
                            rest.iter().collect(),
                            &names,
                            &key_schema,
                            &None,
                        )
                        .await?;
                        count_by_values(&batch, &mut counts)?;
                    }
                    Ok(counts)
                }
            }),
            in_flight,
        )
        .await?;
        let mut total: HashMap<Vec<Option<String>>, u64> = HashMap::new();
        for counts in per_file {
            for (group, count) in counts {
                *total.entry(group).or_default() += count;
            }
        }
        Ok(total.into_iter().filter(|(_, count)| *count > 0).collect())
    }

    /// What every count from the index starts from: the exact selection `filters` make, the
    /// files that may hold its rows, and where the term index puts its whole terms in them.
    /// Errors, naming `what`, when the scan does not answer every filter exactly.
    async fn exact_plan(&self, filters: &[Expr], what: &str) -> DfResult<ExactPlan> {
        let (plan, _) = self.exact_plan_locating(filters, what, Vec::new()).await?;
        Ok(plan)
    }

    /// The rows of `survivors` that pass the `keyword` equalities among
    /// `filters` holding few rows of the table each, by the term index's
    /// counts: one in [`POSTINGS_MAX_ROW_SHARE`], up to [`MAX_INDEXED_ROWS`], or
    /// [`MAX_WALKED_ROWS`] of a small table. `None`, before any file is opened, when no filter is one,
    /// the index does not list every file, or `takes` refuses the most rows it
    /// counts and the filters left to check on them.
    pub(crate) async fn keyword_rows(
        &self,
        filters: &[Expr],
        survivors: &[Arc<SuperfileEntry>],
        takes: impl FnOnce(u64, &[Expr]) -> bool,
    ) -> DfResult<Option<IndexedRows>> {
        self.read_value_frequencies(filters, &[]).await;
        let table_rows = self.manifest.n_docs_total();
        let most =
            (table_rows / POSTINGS_MAX_ROW_SHARE).clamp(MAX_WALKED_ROWS as u64, MAX_INDEXED_ROWS);
        let df = |column: &str, value: &str| {
            let key = (column.to_owned(), value.to_owned());
            let frequency = *self.value_frequencies.get(&key)?.value();
            (listed_in_term_index(value.as_bytes()) && frequency.out_of == table_rows)
                .then_some(frequency.rows)
        };
        let fts_cols = self.fts_cols_set();
        let (mut indexed, mut trees, mut left) = (Vec::new(), Vec::new(), Vec::new());
        let mut fewest = most;
        for filter in filters {
            let tree = exact_filter_on(&self.manifest, &self.flags_indexed, filter, &fts_cols)
                .filter(|tree| {
                    tree.texts().is_empty()
                        && tree.leaves().iter().all(|leaf| {
                            leaf.whole() && is_keyword_column(&self.manifest, &leaf.column)
                        })
                })
                .and_then(|tree| {
                    let rows = rows_bound(&tree, &df).filter(|&rows| rows <= most)?;
                    Some((tree, rows))
                });
            match tree {
                Some((tree, rows)) => {
                    fewest = fewest.min(rows);
                    indexed.push(filter.clone());
                    trees.push(tree);
                }
                None => left.push(filter.clone()),
            }
        }
        let Some(check) = ExactCheck::compile(&indexed, trees, Vec::new(), &self.schema)? else {
            return Ok(None);
        };
        if !takes(fewest, &left) {
            return Ok(None);
        }
        let (plan, _) = self
            .exact_plan_over(check, survivors.to_vec(), Vec::new())
            .await?;
        Ok(Some(IndexedRows { plan, left }))
    }

    /// The live rows of each of `files` that `indexed` found, in their order.
    pub(crate) async fn keyword_rows_in(
        &self,
        indexed: &IndexedRows,
        files: &[Arc<SuperfileEntry>],
    ) -> DfResult<Vec<RoaringBitmap>> {
        let plan = &indexed.plan;
        let rows = files.iter().map(|entry| async move {
            if !plan.may_select(entry.superfile_id) {
                return Ok(RoaringBitmap::new());
            }
            let reader = self.plan_reader(plan, entry).await?;
            let (_, selected) = self
                .selection_in(plan, entry, reader, ROWS_CHECKED_AT_ONCE, true)
                .await?;
            Ok(selected.into_rows())
        });
        try_join_bounded(
            rows.collect::<Vec<_>>(),
            self.manifest.options.superfiles_in_flight,
        )
        .await
    }

    /// [`Self::exact_plan`], with the locations of `also` (more terms, by column) beside it. Those
    /// on a column the selection's terms are not on are found in the same lookups as the
    /// selection's; the plan's own locations hold the selection's alone, so its files' memos
    /// read nothing of the others. Terms on a column the selection's are on are looked up after.
    async fn exact_plan_locating(
        &self,
        filters: &[Expr],
        what: &str,
        also: Vec<(String, Vec<String>)>,
    ) -> DfResult<(ExactPlan, PlanLocations)> {
        let (check, survivors) = self.exact_scope(filters, what).await?;
        self.exact_plan_over(check, survivors, also).await
    }

    /// The exact selection `filters` make and the files that may hold its rows, read from the
    /// manifest alone: no file is opened. Errors, naming `what`, when the scan does not answer
    /// every filter exactly.
    async fn exact_scope(
        &self,
        filters: &[Expr],
        what: &str,
    ) -> DfResult<(ExactCheck, Vec<Arc<SuperfileEntry>>)> {
        self.prepare_fuzzies(filters).await?;
        let selection = self.exact_selection(filters)?;
        let (Some(check), true, true) = (
            selection.check,
            selection.bounded.is_empty(),
            selection.every_exact,
        ) else {
            return Err(DataFusionError::Internal(format!(
                "{what} from the postings over a filter the scan does not answer"
            )));
        };
        let survivors = self.select_survivors(filters).await?;
        Ok((check, survivors))
    }

    /// [`Self::exact_plan_locating`] over the selection and files [`Self::exact_scope`] found.
    async fn exact_plan_over(
        &self,
        check: ExactCheck,
        survivors: Vec<Arc<SuperfileEntry>>,
        also: Vec<(String, Vec<String>)>,
    ) -> DfResult<(ExactPlan, PlanLocations)> {
        let now = Instant::now();
        let terms = check.whole_terms();
        let phrase_terms = check.phrase_terms();
        let (beside, after): (Vec<_>, Vec<_>) = also
            .into_iter()
            .partition(|(column, _)| !terms.iter().any(|(own, _)| own == column));
        let beside_columns: Vec<String> = beside.iter().map(|(column, _)| column.clone()).collect();
        // The files' deletes, the term index's lookups of the terms' locations and the opens of
        // the files read first depend on none of each other: on a cold table each is a round trip
        // to the store, taken at once rather than one after another. Each open runs on a task of
        // its own, as it decodes what it reads, in the query's span, and is aborted with the
        // query: when a lookup fails, or the statement is cancelled, no open goes on reading. A
        // file's postings follow its open and the lookups, a round later.
        let opening: Vec<_> = survivors
            .iter()
            .take(self.manifest.options.superfiles_in_flight.max(1))
            .map(|entry| {
                let id = entry.superfile_id;
                let open = SpawnedTask::spawn(
                    self.reader_opening(Arc::clone(entry), self.arming())
                        .in_current_span(),
                );
                async move {
                    let (reader, _) = open
                        .await
                        .map_err(|e| DataFusionError::ExecutionJoin(Box::new(e)))??;
                    Ok::<_, DataFusionError>((id, reader))
                }
            })
            .collect();
        let (mut locations, opened, ()) = tokio::try_join!(
            self.located_terms(
                terms.into_iter().chain(beside).collect(),
                &phrase_terms,
                &survivors,
            ),
            try_join_all(opening),
            self.prefetch_tombstones(&survivors, now)
                .map(Ok::<_, DataFusionError>),
        )?;
        let mut also_locations: PlanLocations = beside_columns
            .iter()
            .filter_map(|column| locations.remove_entry(column))
            .collect();
        if !after.is_empty() {
            also_locations.extend(self.located_terms(after, &[], &survivors).await?);
        }
        Ok((
            ExactPlan {
                check,
                survivors,
                locations,
                now,
                opened: opened.into_iter().collect(),
            },
            also_locations,
        ))
    }

    /// `entry`'s reader for `plan`: the one it opened while the term index was read, or one
    /// opened now.
    async fn plan_reader(
        &self,
        plan: &ExactPlan,
        entry: &Arc<SuperfileEntry>,
    ) -> DfResult<Arc<SuperfileReader>> {
        match plan.opened.get(&entry.superfile_id) {
            Some(reader) => Ok(Arc::clone(reader)),
            None => self.scan_reader(entry).await,
        }
    }

    /// The live documents of `plan`'s selection in `entry`, from the index, with its `reader`
    /// (see [`Self::plan_reader`]) returned beside them.
    ///
    /// A file that numbers its text index's documents in an order of its own is read in blob
    /// ids when nothing needs rows: no deleted rows to leave out, and every range conjunct
    /// holding every row of the file by its statistics. A count of the selection is then a count
    /// of the postings, and no doc-id map is read for it. Any other file is read in rows; a file
    /// stored in row order has the same numbers either way.
    ///
    /// With `in_rows`, the file is read in rows whatever it holds, for a caller that needs them.
    async fn selection_in(
        &self,
        plan: &ExactPlan,
        entry: &Arc<SuperfileEntry>,
        reader: Arc<SuperfileReader>,
        batch_size: usize,
        in_rows: bool,
    ) -> DfResult<(Arc<SuperfileReader>, Selected)> {
        let tombstones = self.deleted_rows(entry.superfile_id, plan.now)?;
        let space = match !in_rows
            && reader.has_doc_map()
            && tombstones.is_empty()
            && plan.check.ranges.iter().all(|(field, data_type, lo, hi)| {
                reader.range_holds_every_row(*field, data_type, *lo, *hi)
            }) {
            true => SetSpace::BlobIds,
            false => SetSpace::Rows,
        };
        let memos = exact_memos(
            reader.as_ref(),
            &plan.locations,
            entry.superfile_id,
            &plan.check,
            pushdown_rows(reader.n_docs()),
        )
        .await;
        let (mut selected, work) = self
            .exact_rows(
                &reader,
                entry,
                &plan.check,
                &memos,
                None,
                pushdown_rows(reader.n_docs()),
                &tombstones,
                batch_size,
                None,
                space,
            )
            .await?;
        add_kernel_cpu_ns(work.kernel_cpu_ns);
        selected.proven -= tombstones.as_ref();
        selected.checked -= tombstones.as_ref();
        Ok((reader, selected))
    }

    /// `COUNT(*)` of the live rows `filters` hold, every conjunct of which the scan answers
    /// exactly ([`Self::answers_exactly`]): each file's selection from the index, with no
    /// Parquet read, so no footer page index either.
    ///
    /// A selection that is one whole term is counted from the term index alone where
    /// [`Self::count_from_term_index`] can, and no file is opened.
    async fn exact_count(&self, filters: &[Expr], batch_size: usize) -> DfResult<u64> {
        let (check, survivors) = self.exact_scope(filters, "a count").await?;
        self.count_in(check, survivors, batch_size).await
    }

    /// [`Self::exact_count`] of the selection and files [`Self::exact_scope`] found.
    async fn count_in(
        &self,
        check: ExactCheck,
        survivors: Vec<Arc<SuperfileEntry>>,
        batch_size: usize,
    ) -> DfResult<u64> {
        if let Some(total) = self.count_from_term_index(&check, &survivors).await? {
            return Ok(total);
        }
        let (plan, _) = self.exact_plan_over(check, survivors, Vec::new()).await?;
        let per_file = self
            .counts_by_file(plan, batch_size, HashSet::new(), Arc::new(NoRowsWork))
            .await?;
        Ok(per_file.into_iter().map(|file| file.count).sum())
    }

    /// The count of `check`'s rows in `survivors`, summed from the document frequencies the term
    /// index records for each file, or `None` when that sum may not be the count. Opens no file.
    ///
    /// The sum is the count only when all of these hold:
    ///
    /// - **One whole term on one column, and nothing else,** or an `OR` of different values of one
    ///   `keyword` column, which holds one value a row, so no row counts twice. A phrase needs
    ///   positions, other terms the union or intersection of their documents, a `NOT` takes
    ///   documents away, and a
    ///   range conjunct, a pattern or a fuzzy word matches rows the term's count does not
    ///   describe; none of those is a sum.
    /// - **No file may have deleted rows.** A recorded frequency counts every document written,
    ///   deleted ones too. Whether a file may have any is read from the tombstone view, not from
    ///   the deleted rows themselves.
    /// - **The index lists every file, with a count of the term in it.** A file it does not list
    ///   has no recorded count, and a term it lists with none it could not describe. A listed
    ///   file without the term holds none of its rows, the same reading the prune routes by. For
    ///   a flag, every file must also carry the flag index: the index lists one written without
    ///   it with no flags, which says nothing of them.
    ///
    /// The table API's count holds the same conditions (`count_from_term_index` in the full-text
    /// reader) over its own parsed query and the index's postings; a scan holds a compiled check
    /// and the index's per-file locations instead, so the two are not one function.
    async fn count_from_term_index(
        &self,
        check: &ExactCheck,
        survivors: &[Arc<SuperfileEntry>],
    ) -> DfResult<Option<u64>> {
        let Some((column, terms)) = self.disjoint_terms(check) else {
            return Ok(None);
        };
        // The index lists a file written without the flag index with no flag terms, which says
        // nothing of its flags: the prune keeps such a file, and so must the count.
        if column == FLAGS_COLUMN
            && survivors
                .iter()
                .any(|entry| !entry.fts_summary.contains_key(&FieldId::FLAGS))
        {
            return Ok(None);
        }
        if let Some(cache) = self.tombstone_cache.as_ref()
            && survivors
                .iter()
                .any(|entry| cache.may_have_tombstones(entry.superfile_id))
        {
            return Ok(None);
        }
        self.term_docs(column, terms, survivors).await
    }

    /// How many documents of `files` hold each of `terms` of `column`, added up, as the term
    /// index records them; `None` when it does not for one of the files.
    async fn term_docs(
        &self,
        column: String,
        terms: Vec<String>,
        files: &[Arc<SuperfileEntry>],
    ) -> DfResult<Option<u64>> {
        let located = self
            .located_terms(vec![(column.clone(), terms.clone())], &[], files)
            .await?;
        let Some(located) = located.get(&column) else {
            return Ok(None);
        };
        let mut total: u64 = 0;
        for entry in files {
            let Some(rows) = located.held(entry.superfile_id).and_then(|held| {
                terms
                    .iter()
                    .try_fold(0u64, |sum, term| sum.checked_add(held.df(term)?))
            }) else {
                return Ok(None);
            };
            let Some(sum) = total.checked_add(rows) else {
                return Ok(None);
            };
            total = sum;
        }
        Ok(Some(total))
    }

    /// The column and whole terms of a check that is one term, or an `OR` of values of one
    /// `keyword` column, each once: no row holds two of them. `None` for any other shape.
    fn disjoint_terms(&self, check: &ExactCheck) -> Option<(String, Vec<String>)> {
        if let Some(leaf) = check.lone_whole_term() {
            return Some((leaf.column.clone(), vec![leaf.needle.clone()]));
        }
        let leaves = check.ranges.is_empty().then(|| check.whole_or_leaves())??;
        let column = &leaves.first()?.column;
        let one_value_a_row = is_keyword_column(&self.manifest, column)
            && leaves.iter().all(|leaf| leaf.column == *column);
        one_value_a_row.then(|| {
            let terms: BTreeSet<String> = leaves.iter().map(|leaf| leaf.needle.clone()).collect();
            (column.clone(), terms.into_iter().collect())
        })
    }

    /// The live rows of `survivors` that pass `filters`, when the postings answer every filter.
    /// Values of a `keyword` column are counted by the term index alone where it can
    /// ([`Self::count_from_term_index`]), however many rows hold them; anything else as
    /// [`Self::exact_count`] counts it. `None` when a filter reads a column.
    ///
    /// Under `most`, any count that reaches it answers: the first files that do are read, as a
    /// scan under a `LIMIT` reads them.
    pub(crate) async fn count_from_postings(
        &self,
        filters: &[Expr],
        survivors: &[Arc<SuperfileEntry>],
        most: Option<u64>,
    ) -> DfResult<Option<u64>> {
        if let Some(check) = self.lone_filter_check(filters)?
            && let Some(count) = self.count_from_term_index(&check, survivors).await?
        {
            return Ok(Some(count));
        }
        if let Some(most) = most
            && self.live_rows_reach(filters, survivors, most).await?
        {
            return Ok(Some(most));
        }
        self.read_value_frequencies(filters, &[]).await;
        let selection = self.exact_selection(filters)?;
        let Some(check) = selection
            .check
            .filter(|_| selection.bounded.is_empty() && selection.every_exact)
        else {
            return Ok(None);
        };
        let survivors = survivors.to_vec();
        let count = match most {
            Some(most) => self.count_in_first(&check, survivors, most).await?,
            None => {
                self.count_in(check, survivors, ROWS_CHECKED_AT_ONCE)
                    .await?
            }
        };
        Ok(Some(count))
    }

    /// Whether the term index counts at least `most` live rows of `survivors` for the values of
    /// a `keyword` column `filters` ask for, even had every deleted row held one.
    async fn live_rows_reach(
        &self,
        filters: &[Expr],
        survivors: &[Arc<SuperfileEntry>],
        most: u64,
    ) -> DfResult<bool> {
        let Some((column, values)) = self.keyword_values(filters)? else {
            return Ok(false);
        };
        let written = self.term_docs(column, values, survivors).await?;
        let Some(spare) = written.and_then(|written| written.checked_sub(most)) else {
            return Ok(false);
        };
        Ok(self.rows_deleted_of(survivors).await? <= spare)
    }

    /// The deleted rows of `files`, together.
    async fn rows_deleted_of(&self, files: &[Arc<SuperfileEntry>]) -> DfResult<u64> {
        let now = Instant::now();
        self.prefetch_tombstones(files, now).await;
        let mut deleted = 0;
        for entry in files {
            deleted += self.deleted_rows(entry.superfile_id, now)?.len();
        }
        Ok(deleted)
    }

    /// The live rows of `check` in the first of `survivors` that hold `most` of them, or in all.
    async fn count_in_first(
        &self,
        check: &ExactCheck,
        survivors: Vec<Arc<SuperfileEntry>>,
        most: u64,
    ) -> DfResult<u64> {
        // The files are chosen and their rows counted by the same deletes.
        let table = self.reading_tombstones_once();
        let now = Instant::now();
        table.prefetch_tombstones(&survivors, now).await;
        let locations = table
            .located_terms(check.whole_terms(), &check.phrase_terms(), &survivors)
            .await?;
        let (_, rows) = table
            .first_exact_holding(
                survivors,
                check,
                &locations,
                most,
                now,
                ROWS_CHECKED_AT_ONCE,
            )
            .await?;
        let mut live = 0;
        for (id, found) in &rows {
            let deleted = table.deleted_rows(*id, now)?;
            live += found.len() - found.intersection_len(&deleted);
        }
        Ok(live.min(most))
    }

    /// Whether postings can answer any of `filters`, however many rows it keeps.
    pub(crate) fn reads_postings(&self, filters: &[Expr]) -> bool {
        let columns = self.fts_cols_set();
        filters.iter().any(|filter| {
            exact_filter_on(&self.manifest, &self.flags_indexed, filter, &columns).is_some()
        })
    }

    /// `filters` compiled, when they are one filter the terms of an index answer, however many
    /// rows hold them.
    fn lone_filter_check(&self, filters: &[Expr]) -> DfResult<Option<ExactCheck>> {
        let [filter] = filters else {
            return Ok(None);
        };
        let columns = self.fts_cols_set();
        exact_filter_on(&self.manifest, &self.flags_indexed, filter, &columns)
            .filter(|tree| tree.texts().is_empty())
            .map(|tree| ExactCheck::compile(filters, vec![tree], Vec::new(), &self.schema))
            .transpose()
            .map(Option::flatten)
    }

    /// The `keyword` column and the values of it that `filters` ask for, when they ask for
    /// those alone.
    pub(crate) fn keyword_values(
        &self,
        filters: &[Expr],
    ) -> DfResult<Option<(String, Vec<String>)>> {
        Ok(self
            .lone_filter_check(filters)?
            .and_then(|check| self.disjoint_terms(&check))
            .filter(|(column, _)| is_keyword_column(&self.manifest, column)))
    }

    /// The live rows of `survivors` holding any of `values` of the `keyword` column `column`: the
    /// term index's counts, less what the deleted rows held. `values` are in order. `None` when
    /// the index does not count them, or the statistics do not say what the deleted rows held
    /// ([`term_count_inputs_of`]), which is not asked of many deleted rows of mostly distinct
    /// values. Nor when the rows written reach `most`: a statement ends at the first files that
    /// hold as many.
    pub(crate) async fn count_less_deleted(
        &self,
        column: String,
        values: Vec<String>,
        survivors: &[Arc<SuperfileEntry>],
        most: Option<u64>,
        state: &SessionState,
    ) -> DfResult<Option<u64>> {
        // Asked first, so deleted rows are not read for a count the index cannot give.
        let counted = self
            .term_docs(column.clone(), values.clone(), survivors)
            .await?;
        if counted.is_none_or(|counted| most.is_some_and(|most| counted >= most)) {
            return Ok(None);
        }
        if self.rows_deleted_of(survivors).await? > MAX_WALKED_ROWS as u64
            && !term_counts_worth_reading(&self.manifest, &column)
        {
            return Ok(None);
        }
        let Some(inputs) = term_count_inputs_of(self, state, &column, survivors).await else {
            return Ok(None);
        };
        let deleted: u64 = inputs
            .deleted
            .iter()
            .filter(|(value, _)| {
                let held = value.try_as_str().flatten();
                held.is_some_and(|held| values.binary_search_by(|v| v.as_str().cmp(held)).is_ok())
            })
            .map(|(_, rows)| rows)
            .sum();
        // A file with no live row left is in neither sum.
        let written = self.term_docs(column, values, &inputs.files).await?;
        Ok(written.and_then(|written| written.checked_sub(deleted)))
    }

    /// [`Self::exact_count`] of each superfile that may hold rows of the selection, by id; for
    /// those `in_rows` names, `work` done on the file's reader beside its selection
    /// ([`RowsWork::beside`]) and then on the selection's live rows ([`RowsWork::finish`]). Each
    /// file is pruned and opened once, its work runs within its own task, `superfiles_in_flight`
    /// files at a time, and only what `finish` makes of a file is kept, not its rows.
    pub(crate) async fn exact_counts_by_file<W: RowsWork + Send + 'static>(
        &self,
        filters: &[Expr],
        batch_size: usize,
        in_rows: HashSet<Uuid>,
        work: Arc<W>,
    ) -> DfResult<Vec<FileCount<W::Out>>> {
        let plan = self.exact_plan(filters, "a count").await?;
        self.counts_by_file(plan, batch_size, in_rows, work).await
    }

    /// [`Self::exact_counts_by_file`] over `plan`'s files, each file's work on a task of its own
    /// (see [`try_join_tasks`]), so the files' decodes run side by side.
    async fn counts_by_file<W: RowsWork + Send + 'static>(
        &self,
        plan: ExactPlan,
        batch_size: usize,
        in_rows: HashSet<Uuid>,
        work: Arc<W>,
    ) -> DfResult<Vec<FileCount<W::Out>>> {
        let in_flight = self.manifest.options.superfiles_in_flight;
        let provider = Arc::new(self.sibling());
        let (plan, in_rows) = (Arc::new(plan), Arc::new(in_rows));
        let survivors = plan.survivors.clone();
        try_join_tasks(
            survivors.into_iter().map(|entry| {
                let (provider, plan, in_rows, work) = (
                    Arc::clone(&provider),
                    Arc::clone(&plan),
                    Arc::clone(&in_rows),
                    Arc::clone(&work),
                );
                async move {
                    let rows_wanted = in_rows.contains(&entry.superfile_id);
                    let reader = provider.plan_reader(&plan, &entry).await?;
                    if !rows_wanted {
                        let (_, selected) = provider
                            .selection_in(&plan, &entry, reader, batch_size, false)
                            .await?;
                        return Ok::<_, DataFusionError>(FileCount {
                            superfile: entry.superfile_id,
                            count: selected.len(),
                            out: None,
                        });
                    }
                    let (selection, beside) = tokio::try_join!(
                        provider.selection_in(&plan, &entry, Arc::clone(&reader), batch_size, true),
                        work.beside(&entry, &reader),
                    )?;
                    let (reader, selected) = selection;
                    let count = selected.len();
                    let out = work
                        .finish(&entry, &reader, selected.into_rows(), beside)
                        .await?;
                    Ok(FileCount {
                        superfile: entry.superfile_id,
                        count,
                        out: Some(out),
                    })
                }
            }),
            in_flight,
        )
        .await
    }

    /// Each key's values' documents in `reader`'s superfile, in `space`, from its `keyword`
    /// postings, in the order of `keys` and of each key's values. `None` when a
    /// key's column has no `keyword` postings there: its rows are read instead.
    /// A key whose column the superfile does not hold has no rows for any value.
    /// The value `complemented` names for a key is not read: its slot is left empty, for
    /// [`fill_complements`].
    async fn key_value_rows(
        &self,
        reader: &Arc<SuperfileReader>,
        keys: &[(String, Vec<String>)],
        memos: &TermMemos,
        space: SetSpace,
        complemented: &[Option<usize>],
    ) -> DfResult<Option<Vec<Vec<RoaringBitmap>>>> {
        let dict = QueryDict::with_budget(&self.manifest.options.connection_memory_budget);
        let mut out = Vec::with_capacity(keys.len());
        for ((key, values), skip) in keys.iter().zip(complemented) {
            let Some(file_column) = reader.fts_label(self.manifest.field_id(key), key) else {
                out.push(vec![RoaringBitmap::new(); values.len()]);
                continue;
            };
            let read_at: Vec<usize> = (0..values.len()).filter(|&at| Some(at) != *skip).collect();
            let needles: Vec<&str> = read_at.iter().map(|&at| values[at].as_str()).collect();
            let read = reader
                .term_rows(
                    file_column,
                    self.whole_term_analyzer(key),
                    &needles,
                    memos.get(key).map(Arc::as_ref),
                    &dict,
                    space,
                    Some(&self.manifest.options.reader_pool),
                )
                .await;
            match read {
                Ok((rows, work)) if rows.len() == needles.len() => {
                    add_kernel_cpu_ns(work.kernel_cpu_ns);
                    let mut value_rows = vec![RoaringBitmap::new(); values.len()];
                    for (at, rows) in read_at.into_iter().zip(rows) {
                        value_rows[at] = rows.proven;
                    }
                    out.push(value_rows);
                }
                Ok(_) => {
                    return Err(DataFusionError::Internal(
                        "grouped count: one result per value".into(),
                    ));
                }
                Err(e) if holds_no_postings(&e) => return Ok(None),
                Err(e) => return Err(QueryError::from(e).into()),
            }
        }
        Ok(Some(out))
    }

    /// Load every part of a manifest whose resident view is incomplete, and
    /// warm the delete views of all its superfiles, so a covered aggregate
    /// finds the whole table in memory when the plan is optimized.
    pub(crate) async fn load_every_part(&self) -> Result<(), QueryError> {
        if self.manifest.complete_flat_superfiles().is_some() {
            return Ok(());
        }
        let entries = self
            .manifest
            .get_all_superfiles_loaded()
            .await
            .map_err(QueryError::ManifestLoad)?;
        self.prefetch_tombstones(&entries, Instant::now()).await;
        Ok(())
    }

    /// Whether any listed superfile may have deleted rows, from the
    /// tombstone sequence view alone: no sidecar is read.
    pub(crate) fn may_have_deletes(&self) -> bool {
        let Some(cache) = self.tombstone_cache.as_ref() else {
            return false;
        };
        self.manifest.resident_superfiles().is_none_or(|listed| {
            listed
                .iter()
                .any(|entry| cache.may_have_tombstones(entry.superfile_id))
        })
    }

    /// Read every listed superfile's deleted rows into the tombstone cache,
    /// so the statistics rewrite's lookups of them are cache reads.
    pub(crate) async fn prefetch_listed_tombstones(&self) {
        if let Some(listed) = self.manifest.resident_superfiles() {
            self.prefetch_tombstones(&listed, Instant::now()).await;
        }
    }

    /// Warm every one of `survivors`' tombstone bitmaps in one batched fetch,
    /// mirroring the bm25 / vector fan-out (see `SidecarCache::prefetch`), so
    /// each later `bitmap_for` resolves from cache.
    async fn prefetch_tombstones(&self, survivors: &[Arc<SuperfileEntry>], now: Instant) {
        if let Some(cache) = self.tombstone_cache.as_ref() {
            let ids: Vec<_> = survivors.iter().map(|e| e.superfile_id).collect();
            cache.prefetch(&ids, now).await;
        }
    }

    /// The rows of `survivors` the counted `range` holds, from each
    /// superfile's range index, and the superfiles with no range index over
    /// the column, which the count leaves out (see
    /// [`Self::range_count_exec`]).
    async fn range_index_count(
        &self,
        survivors: &[Arc<SuperfileEntry>],
        range: &CountedRange,
        now: Instant,
    ) -> DfResult<(u64, HashSet<Uuid>)> {
        let in_flight = self.manifest.options.superfiles_in_flight;
        let pool: &ThreadPool = &self.manifest.options.reader_pool;
        let counts = try_join_bounded(
            survivors.iter().cloned().map(|entry| {
                let prepared = self.prepared_scan_file(Arc::clone(&entry));
                async move {
                    let prepared = prepared.await?;
                    let reader = &prepared.reader;
                    let tombstones = self.deleted_rows(entry.superfile_id, now)?;
                    let (field, data_type, lo, hi) =
                        (range.field, &range.data_type, range.lo, range.hi);
                    let count = match tombstones.is_empty() {
                        true => reader.range_count(field, data_type, lo, hi).await,
                        false => reader
                            .range_rows(field, data_type, lo, hi, Some(pool))
                            .await
                            .map(|rows| rows.map(|rows| (rows - tombstones.as_ref()).len())),
                    };
                    let count = count.map_err(QueryError::from)?;
                    Ok::<_, DataFusionError>((entry.superfile_id, count))
                }
            }),
            in_flight,
        )
        .await?;
        let mut total = 0u64;
        let mut unindexed = HashSet::new();
        for (superfile_id, count) in counts {
            match count {
                Some(count) => total += count,
                None => {
                    unindexed.insert(superfile_id);
                }
            }
        }
        Ok((total, unindexed))
    }

    /// Every bucket's [`Self::counted_rows`] in one pass over the table, when
    /// each bucket is one interval on the same range-indexed column: each
    /// superfile's range index is read once for all the buckets, where a
    /// count per bucket opens every superfile once per bucket.
    ///
    /// The superfiles read are those any bucket's filters keep. They are
    /// pruned once per run of buckets that overlap or touch
    /// ([`hull_filters`]): a histogram's buckets form one run, so its manifest
    /// is pruned once rather than once per bucket. Each is read once and
    /// counted for every bucket, those whose filters prune it included: a
    /// bucket's interval holds exactly the rows its filters do, and a
    /// superfile its filters prune holds none of them, so the range index
    /// counts 0 there, the count of a bucket that skips the superfile.
    ///
    /// `None` when a bucket is not such an interval, there are fewer than
    /// two, or a superfile read has no range index over the column: the
    /// buckets are then counted one at a time. The first such superfile
    /// found ends the pass, so that count follows only the superfiles
    /// already in flight, not a whole pass.
    pub(crate) async fn batched_range_counts(
        &self,
        buckets: &[RangeBucket],
    ) -> DfResult<Option<Vec<u64>>> {
        /// Why a pass ends before it reads every superfile.
        enum Stop {
            /// A superfile with no range index over the column.
            Unindexed,
            Failed(DataFusionError),
        }

        if buckets.len() < 2 {
            return Ok(None);
        }
        let Some(first) = buckets[0].range.as_ref() else {
            return Ok(None);
        };
        let mut ranges = Vec::with_capacity(buckets.len());
        for bucket in buckets {
            let Some(range) = bucket.range.as_ref() else {
                return Ok(None);
            };
            if range.field != first.field || range.data_type != first.data_type {
                return Ok(None);
            }
            ranges.push((range.lo, range.hi));
        }
        let kept = match hull_filters(buckets, &self.manifest.table_schema().range_column_types()) {
            Some(hulls) => {
                try_join_all(hulls.iter().map(|hull| self.select_survivors(hull))).await?
            }
            None => {
                try_join_all(
                    buckets
                        .iter()
                        .map(|bucket| self.select_survivors(&bucket.filters)),
                )
                .await?
            }
        };
        let mut seen = HashSet::new();
        let survivors: Vec<Arc<SuperfileEntry>> = kept
            .into_iter()
            .flatten()
            .filter(|entry| seen.insert(entry.superfile_id))
            .collect();
        let now = Instant::now();
        self.prefetch_tombstones(&survivors, now).await;
        let in_flight = self.manifest.options.superfiles_in_flight;
        let pool: &ThreadPool = &self.manifest.options.reader_pool;
        let ranges = &ranges;
        let per_file = try_join_bounded(
            survivors.iter().cloned().map(|entry| {
                let prepared = self.prepared_scan_file(Arc::clone(&entry));
                async move {
                    let counts = async {
                        let prepared = prepared.await?;
                        let reader = &prepared.reader;
                        let tombstones = self.deleted_rows(entry.superfile_id, now)?;
                        let (field, data_type) = (first.field, &first.data_type);
                        if tombstones.is_empty() {
                            return reader
                                .range_counts(field, data_type, ranges)
                                .await
                                .map_err(|e| DataFusionError::from(QueryError::from(e)));
                        }
                        let mut counts = Vec::with_capacity(ranges.len());
                        for &(lo, hi) in ranges {
                            let rows = reader
                                .range_rows(field, data_type, lo, hi, Some(pool))
                                .await
                                .map_err(QueryError::from)?;
                            let Some(rows) = rows else {
                                return Ok(None);
                            };
                            counts.push((rows - tombstones.as_ref()).len());
                        }
                        Ok::<_, DataFusionError>(Some(counts))
                    }
                    .await;
                    // An error ends the join, so a superfile with no range
                    // index stops the pass where it is found.
                    match counts {
                        Ok(Some(counts)) => Ok(counts),
                        Ok(None) => Err(Stop::Unindexed),
                        Err(e) => Err(Stop::Failed(e)),
                    }
                }
            }),
            in_flight,
        )
        .await;
        let per_file = match per_file {
            Ok(per_file) => per_file,
            Err(Stop::Unindexed) => return Ok(None),
            Err(Stop::Failed(e)) => return Err(e),
        };
        let mut totals = vec![0u64; ranges.len()];
        for counts in per_file {
            for (total, n) in totals.iter_mut().zip(counts) {
                *total += n;
            }
        }
        Ok(Some(totals))
    }

    /// The rows of the `unindexed` superfiles `filters` hold, as rows with no
    /// columns: those superfiles scanned for `range`'s column, with `filters`
    /// applied above the scan.
    async fn unindexed_range_rows(
        &self,
        state: &dyn Session,
        unindexed: HashSet<Uuid>,
        range: &CountedRange,
        filters: &[Expr],
    ) -> DfResult<Arc<dyn ExecutionPlan>> {
        let column = self.schema.index_of(&range.column)?;
        let scanned = self
            .restricted_to(unindexed)
            .scan(state, Some(&[column]), filters, None)
            .await?;
        let predicate = filters
            .iter()
            .cloned()
            .reduce(Expr::and)
            .map(unqualified)
            .transpose()?
            .unwrap_or_else(|| Expr::Literal(ScalarValue::Boolean(Some(true)), None));
        let df_schema = DFSchema::try_from(scanned.schema())?;
        let predicate = create_physical_expr(
            &predicate,
            &df_schema,
            &ExecutionProps::new(),
            &PhysicalPlanningContext::default(),
        )?;
        let filtered = Arc::new(FilterExec::try_new(predicate, scanned)?);
        Ok(Arc::new(ProjectionExec::try_new(
            Vec::<ProjectionExpr>::new(),
            filtered,
        )?))
    }

    /// For a scan carrying a top-k hint ([`Self::top_k`]) whose filters are
    /// one range on the hint's column, the rows of each survivor that can be
    /// in the sort's answer, by superfile. Each superfile's range index
    /// gives its first `k` live keys inside the range, from the near end;
    /// the `k`-th best of all of them is a cutoff no answer row passes, and
    /// the rows kept are the collected ones within it — at least `k`, and
    /// every row a superfile holds that the answer needs (one row past its
    /// own `k`-th key is past the cutoff too). Ties broken by the id ascending
    /// are settled the same way when every survivor's range index keeps its
    /// tied rows in id order: each one's first rows by the key are then its
    /// first by the key and the id, and the `k` best of them by the key and
    /// the id are kept ([`Self::best_by_key_then_id`]). A hint carrying other filters goes
    /// to the walk instead ([`Self::walked_rows`]). `None` when there is no
    /// hint, the filters are not that one range, or a survivor has no range
    /// index over the column: the scan then reads every row the filters admit.
    async fn top_k_rows(
        &self,
        survivors: &[Arc<SuperfileEntry>],
        filters: &[Expr],
        now: Instant,
    ) -> DfResult<Option<HashMap<Uuid, RoaringBitmap>>> {
        let Some(hint) = self.top_k.as_ref() else {
            return Ok(None);
        };
        let range_cols = self.manifest.table_schema().range_column_types();
        let Some(range) = single_range(filters, &hint.column, &range_cols) else {
            return Ok(None);
        };
        self.range_top_k_rows(survivors, hint, range, !filters.is_empty(), None, now)
            .await
    }

    /// The rows of each of `survivors` that can be in `hint`'s answer, from its range index over
    /// the hint's column: the rows of `range` (the column's id, type and interval of keys), less
    /// deletes and, with `kept`, less every row a file's entry there leaves out. See
    /// [`Self::top_k_rows`] for how the rows are chosen. Without `bounded`, a filter keeping rows
    /// with no value out, those rows belong to the answer too, after every value, and no range
    /// index holds them: fewer than `k` values in all then leave the rows to the scan (`None`),
    /// as does a survivor with no range index over the column.
    async fn range_top_k_rows(
        &self,
        survivors: &[Arc<SuperfileEntry>],
        hint: &TopKHint,
        (field, data_type, lo, hi): (FieldId, DataType, u64, u64),
        bounded: bool,
        kept: Option<&HashMap<Uuid, RoaringBitmap>>,
        now: Instant,
    ) -> DfResult<Option<HashMap<Uuid, RoaringBitmap>>> {
        let data_type = &data_type;
        let in_flight = self.manifest.options.superfiles_in_flight;
        let ends = try_join_bounded(
            survivors.iter().cloned().map(|entry| {
                let prepared = self.prepared_scan_file(Arc::clone(&entry));
                async move {
                    let prepared = prepared.await?;
                    let skip = match kept {
                        // Every row the selection leaves out, deleted ones among them.
                        Some(kept) => {
                            let mut skip = prepared.reader.every_row();
                            if let Some(rows) = kept.get(&entry.superfile_id) {
                                skip -= rows;
                            }
                            Arc::new(skip)
                        }
                        None => self.deleted_rows(entry.superfile_id, now)?,
                    };
                    let ends = prepared
                        .reader
                        .range_ends(field, data_type, (lo, hi), hint.k, hint.descending, &skip)
                        .await
                        .map_err(QueryError::from)?;
                    Ok::<_, DataFusionError>(ends.map(|ends| (entry.superfile_id, ends)))
                }
            }),
            in_flight,
        )
        .await?;
        let Some(ends) = ends.into_iter().collect::<Option<Vec<_>>>() else {
            return Ok(None);
        };
        // Ties the id breaks need no rows past each superfile's first when
        // every superfile keeps its tied rows in id order.
        let ties =
            hint.ties && !(hint.ties_by_id && ends.iter().all(|(_, ends)| ends.ties_in_id_order));
        let mut keys: Vec<u64> = ends
            .iter()
            .flat_map(|(_, ends)| ends.pairs.iter().map(|(key, _)| *key))
            .collect();
        // With no filter on the column, a NULL is a row of the answer too —
        // after every value, as the callers admit only `NULLS LAST` there —
        // and no range index holds it. Fewer than `k` values in all leave room
        // for nulls, so the scan reads every row.
        if !bounded && keys.len() < hint.k {
            return Ok(None);
        }
        let kth = |keys: &mut Vec<u64>| match hint.descending {
            false => *keys.select_nth_unstable(hint.k - 1).1,
            true => *keys.select_nth_unstable_by(hint.k - 1, |a, b| b.cmp(a)).1,
        };
        // With later sort keys, the answer is the rows better than the
        // `k`-th key and every row tied with it, which a superfile's first
        // `k` need not all hold: its `k`-th row may be one of many with that
        // key. The `k`-th key itself is exact (the keys collected hold each
        // superfile's `k` best), so the rows are those of the interval up to
        // it, read from the range index whole. Fewer than `k` keys in all
        // means every superfile gave every row it holds in the range.
        if ties && hint.k > 0 && keys.len() >= hint.k {
            let cut = kth(&mut keys);
            let through = match hint.descending {
                false => (lo, cut),
                true => (cut, hi),
            };
            // A selection's rows within the interval would need intersecting with the
            // selection; only a file written without ids in its ties' order gets here, so its
            // selection is left to the caller's other ways.
            if kept.is_some() {
                return Ok(None);
            }
            return self
                .range_rows_live(survivors, field, data_type, through, now)
                .await
                .map(Some);
        }
        let cutoff = (hint.k > 0 && keys.len() > hint.k).then(|| kth(&mut keys));
        let within = |key: u64| match (cutoff, hint.descending) {
            (None, _) => true,
            (Some(cut), false) => key <= cut,
            (Some(cut), true) => key >= cut,
        };
        let kept: Vec<(Uuid, Vec<(u64, u32)>)> = ends
            .into_iter()
            .map(|(id, ends)| {
                let pairs = ends.pairs.into_iter().filter(|(key, _)| within(*key));
                (id, pairs.collect())
            })
            .collect();
        // Ties the id breaks, each superfile's kept rows its first by the key and the id: the
        // answer is the `k` best of them by the key and then the id, which their ids settle.
        let kept_rows: usize = kept.iter().map(|(_, pairs)| pairs.len()).sum();
        if !ties
            && hint.ties_by_id
            && kept_rows > hint.k
            && let Some(best) = self.best_by_key_then_id(survivors, &kept, hint).await
        {
            return Ok(Some(best));
        }
        Ok(Some(
            kept.into_iter()
                .map(|(id, pairs)| (id, pairs.into_iter().map(|(_, row)| row).collect()))
                .collect(),
        ))
    }

    /// The `hint.k` rows of `kept` (each superfile's candidate `(key, row)`s) first by the key in
    /// the hint's direction and then by `_id` ascending, by superfile. Only the candidates' ids
    /// are read, from the superfiles' id spans or id pages, so the scan then decodes `k` rows
    /// rather than every candidate. The candidates are reserved against the connection's memory
    /// budget while they are ordered. `None` when the table's reader is gone, an id cannot be
    /// read, or the candidates do not fit the memory budget: the caller then hands the scan every
    /// candidate and the sort above picks the `k`.
    async fn best_by_key_then_id(
        &self,
        survivors: &[Arc<SuperfileEntry>],
        kept: &[(Uuid, Vec<(u64, u32)>)],
        hint: &TopKHint,
    ) -> Option<HashMap<Uuid, RoaringBitmap>> {
        let reader = self.walk_reader.upgrade()?;
        let candidate_rows: usize = kept.iter().map(|(_, pairs)| pairs.len()).sum();
        let _held = match self
            .manifest
            .options
            .connection_memory_budget
            .try_reserve(candidate_rows.saturating_mul(size_of::<(u64, SuperfileHit)>()))
        {
            Ok(held) => held,
            Err(over) => {
                debug!(%over, "the top-k scans every candidate: they are over the memory budget");
                return None;
            }
        };
        let entries: HashMap<Uuid, &Arc<SuperfileEntry>> = survivors
            .iter()
            .map(|entry| (entry.superfile_id, entry))
            .collect();
        let mut by_uri = HashMap::new();
        let mut candidates = Vec::new();
        for (id, pairs) in kept {
            let entry = entries.get(id)?;
            by_uri.insert(entry.uri, *id);
            let hits = tag_hits(entry, pairs.iter().map(|(_, row)| (*row, 0.0)).collect());
            candidates.extend(pairs.iter().map(|(key, _)| *key).zip(hits));
        }
        let ordered =
            by_key_then_id(&reader, candidates, hint.descending, hint.k, |_, _| true).await;
        #[cfg(test)]
        let ordered = walk_probe::inject_id_read(survivors, ordered);
        let ordered = match ordered {
            Ok(ordered) => ordered,
            Err(error) => {
                warn!(%error, "the top-k could not read its candidates' ids, so it scans them all");
                return None;
            }
        };
        let mut rows: HashMap<Uuid, RoaringBitmap> = HashMap::new();
        for (_, hit) in ordered {
            rows.entry(*by_uri.get(&hit.superfile)?)
                .or_default()
                .insert(hit.local_doc_id);
        }
        Some(rows)
    }

    /// The rows of `entry` not deleted as of `now`.
    fn live_rows(&self, entry: &SuperfileEntry, now: Instant) -> Result<u64, QueryError> {
        let deleted = self.deleted_rows(entry.superfile_id, now)?.len();
        Ok(entry.n_docs.saturating_sub(deleted))
    }

    /// The first of `survivors`, in order, whose live rows reach `limit`. Deletes are read a group
    /// of files at a time, each at least twice the last, so mostly deleted files take few rounds.
    async fn first_holding(
        &self,
        mut survivors: Vec<Arc<SuperfileEntry>>,
        limit: usize,
        now: Instant,
    ) -> DfResult<Vec<Arc<SuperfileEntry>>> {
        let want = limit as u64;
        let mut live = 0u64;
        let mut kept = 0;
        let mut group_files = 1;
        while live < want && kept < survivors.len() {
            let start = kept;
            let mut end = start;
            let mut held = 0u64;
            // Take files until their rows, deletes ignored, cover the rows still missing, and at
            // least `group_files` of them.
            while end < survivors.len()
                && (live.saturating_add(held) < want || end - start < group_files)
            {
                held = held.saturating_add(survivors[end].n_docs);
                end += 1;
            }
            group_files = group_files.saturating_mul(2);
            self.prefetch_tombstones(&survivors[start..end], now).await;
            for entry in &survivors[start..end] {
                live = live.saturating_add(self.live_rows(entry, now)?);
                kept += 1;
                if live >= want {
                    break;
                }
            }
        }
        survivors.truncate(kept);
        Ok(survivors)
    }

    /// The first rows `predicates` keep in the hint's order, by file, from the range index walk
    /// ([`SupertableReader::sorted_hits_for_scan`]). The reason it falls back, and the scan reads
    /// every row, when:
    ///  - the walk cannot answer, fails, or the table's reader is gone.
    ///  - a delete the walk did not see removed a row it found (the scan's deletes decide).
    async fn walked_rows(
        &self,
        survivors: &[Arc<SuperfileEntry>],
        predicates: &[Expr],
        hint: &TopKHint,
        now: Instant,
    ) -> DfResult<Result<HashMap<Uuid, RoaringBitmap>, WalkFallback>> {
        #[cfg(test)]
        walk_probe::walk_started(&self.manifest.superfiles);
        let Some(reader) = self.walk_reader.upgrade() else {
            return Ok(walk_fell_back(survivors, WalkFallback::CannotAnswer));
        };
        let walked = reader
            .sorted_hits_for_scan(
                &hint.column,
                predicates,
                hint.descending,
                hint.nulls_first,
                hint.k,
                survivors,
            )
            .await;
        #[cfg(test)]
        let walked = walk_probe::inject(survivors, walked);
        let hits = match walked {
            Ok(Some(hits)) => hits,
            Ok(None) => return Ok(walk_fell_back(survivors, WalkFallback::CannotAnswer)),
            Err(error) => {
                let cause = match error {
                    QueryError::OverBudget(_) => WalkFallback::OverBudget,
                    _ => WalkFallback::Failed,
                };
                debug!(%error, "the top-k walk failed");
                return Ok(walk_fell_back(survivors, cause));
            }
        };
        let ids: HashMap<_, _> = survivors
            .iter()
            .map(|entry| (entry.uri, entry.superfile_id))
            .collect();
        #[cfg(test)]
        walk_probe::after_walk(survivors);
        let mut rows: HashMap<Uuid, RoaringBitmap> = HashMap::new();
        for hit in hits {
            let Some(id) = ids.get(&hit.superfile) else {
                return Ok(walk_fell_back(survivors, WalkFallback::Failed));
            };
            rows.entry(*id).or_default().insert(hit.local_doc_id);
        }
        for (id, found) in &rows {
            let deleted = self.deleted_rows(*id, now)?;
            if !found.is_disjoint(&deleted) {
                return Ok(walk_fell_back(survivors, WalkFallback::RowDeleted));
            }
        }
        Ok(Ok(rows))
    }

    /// The first of `survivors`, in order, whose exact rows (`check`'s, less deletes) reach
    /// `limit`, with those rows: worked out a group of files at a time, so a selection the first
    /// file fills reads one file. Each later group is sized by the rows the files read so far
    /// held: by the last group's rows per file, [`LIMIT_GROUP_MARGIN`] times the files that rate
    /// leaves to read, and at least twice the last group. Sizing by the last group rather than
    /// every file so far follows a rate that changes, as when a term common in the first files
    /// of a time-ordered table is rare in later ones: the next group is sized by the lower rate
    /// at once rather than doubling up to it. When a group held none there is no rate to go by,
    /// and every file left is read at once: a sparse or empty selection then takes two rounds,
    /// not one per doubling. Files with no live row of the selection are left out of the files
    /// returned.
    async fn first_exact_holding(
        &self,
        mut survivors: Vec<Arc<SuperfileEntry>>,
        check: &ExactCheck,
        locations: &PlanLocations,
        limit: u64,
        now: Instant,
        batch_size: usize,
    ) -> DfResult<(Vec<Arc<SuperfileEntry>>, HashMap<Uuid, RoaringBitmap>)> {
        let in_flight = self.manifest.options.superfiles_in_flight;
        let mut rows: HashMap<Uuid, RoaringBitmap> = HashMap::new();
        let mut live = 0u64;
        let mut kept = 0;
        let mut group_files = 1;
        while live < limit && kept < survivors.len() {
            let live_before = live;
            let kept_before = kept;
            let end = (kept + group_files).min(survivors.len());
            let group = try_join_bounded(
                survivors[kept..end]
                    .iter()
                    .cloned()
                    .map(|entry| async move {
                        let reader = self.scan_reader(&entry).await?;
                        let tombstones = self.deleted_rows(entry.superfile_id, now)?;
                        let memos = exact_memos(
                            reader.as_ref(),
                            locations,
                            entry.superfile_id,
                            check,
                            pushdown_rows(reader.n_docs()),
                        )
                        .await;
                        let (found, _) = self
                            .exact_rows(
                                &reader,
                                &entry,
                                check,
                                &memos,
                                None,
                                pushdown_rows(reader.n_docs()),
                                &tombstones,
                                batch_size,
                                Some(limit),
                                SetSpace::Rows,
                            )
                            .await?;
                        let found = found.into_rows();
                        let held = found
                            .len()
                            .saturating_sub(found.intersection_len(&tombstones));
                        Ok::<_, DataFusionError>((entry.superfile_id, found, held))
                    }),
                in_flight,
            )
            .await?;
            for (id, found, held) in group {
                kept += 1;
                live = live.saturating_add(held);
                rows.insert(id, found);
                if live >= limit {
                    break;
                }
            }
            group_files = match live - live_before {
                0 => survivors.len() - kept,
                held => {
                    let per_file = held.div_ceil((kept - kept_before) as u64);
                    let left = limit.saturating_sub(live).div_ceil(per_file) as usize;
                    left.saturating_mul(LIMIT_GROUP_MARGIN)
                        .max(group_files.saturating_mul(2))
                }
            };
        }
        survivors.truncate(kept);
        // A file whose exact rows were all deleted, or that holds none, has nothing to scan: the
        // scan does not open it.
        survivors.retain(|entry| {
            rows.get(&entry.superfile_id).is_some_and(|found| {
                self.deleted_rows(entry.superfile_id, now)
                    .map_or(true, |deleted| !found.is_subset(&deleted))
            })
        });
        Ok((survivors, rows))
    }

    /// The first rows of `hint`'s order among those `filters` select, by file, when the scan
    /// answers every filter exactly ([`Self::answers_exactly`]): the selection from the index,
    /// then, when it holds at most [`SELECTED_TOP_K_MAX_ROWS`] live rows, the sort column read
    /// for its rows alone, rather than every projected column of every selected row. A larger
    /// selection is ordered from the sort column's range index where it has one
    /// ([`Self::selection_order_range`]): the keys read from each file's near end until the
    /// selection's rows among them reach `k`. With `hint.ties`, every row tied with
    /// the last one is kept too, for the later sort keys to choose among. `None` leaves the rows
    /// to the scan.
    ///
    /// Beside the answer, the live selected rows of each file it worked them out for, which a
    /// scan it leaves the rows to takes rather than working them out again. Once the files read
    /// select more than the cap, no file starts its read.
    async fn selected_top_k_rows(
        &self,
        survivors: Vec<Arc<SuperfileEntry>>,
        filters: &[Expr],
        hint: &TopKHint,
        now: Instant,
        batch_size: usize,
    ) -> DfResult<(
        Option<HashMap<Uuid, RoaringBitmap>>,
        HashMap<Uuid, RoaringBitmap>,
    )> {
        if !self.answers_exactly(filters) {
            return Ok((None, HashMap::new()));
        }
        self.prepare_fuzzies(filters).await?;
        let selection = self.exact_selection(filters)?;
        let Some(check) = selection.check.as_ref() else {
            return Ok((None, HashMap::new()));
        };
        // A sort column with a range index orders a selection of any size from it: the rows the
        // selection keeps among the keys read from each file's near end. A sparse selection
        // reads most of those keys, more than the sort column's pages holding its rows, so the
        // index orders only a selection past the cap, which the sort column cannot; no cap stops
        // the selection's reads then.
        let ordered_by_index = self.selection_order_range(check, hint);
        let capped = ordered_by_index.is_none();
        let locations = self
            .located_terms(check.whole_terms(), &check.phrase_terms(), &survivors)
            .await?;
        let in_flight = self.manifest.options.superfiles_in_flight;
        let selected_rows = &atomic::AtomicU64::new(0);
        // The files in waves by the sort's best key (see `waves_by_best_key`): once the files read
        // select `k` live rows, every file left lies past the k-th key, and none is read.
        let mut entries = Vec::with_capacity(survivors.len());
        let mut selected = Vec::with_capacity(survivors.len());
        for wave in waves_by_best_key(&self.manifest, survivors, hint) {
            if selected_rows.load(atomic::Ordering::Acquire) >= hint.k as u64 {
                break;
            }
            entries.extend(wave.iter().cloned());
            let read = try_join_bounded(
                wave.into_iter().map(|entry| {
                    let locations = &locations;
                    async move {
                        if capped
                            && selected_rows.load(atomic::Ordering::Acquire)
                                > SELECTED_TOP_K_MAX_ROWS
                        {
                            return Ok::<_, DataFusionError>(None);
                        }
                        #[cfg(test)]
                        walk_probe::exact_read(entry.superfile_id);
                        let reader = self.scan_reader(&entry).await?;
                        let tombstones = self.deleted_rows(entry.superfile_id, now)?;
                        let memos = exact_memos(
                            reader.as_ref(),
                            locations,
                            entry.superfile_id,
                            check,
                            pushdown_rows(reader.n_docs()),
                        )
                        .await;
                        let (rows, _) = self
                            .exact_rows(
                                &reader,
                                &entry,
                                check,
                                &memos,
                                None,
                                pushdown_rows(reader.n_docs()),
                                &tombstones,
                                batch_size,
                                None,
                                SetSpace::Rows,
                            )
                            .await?;
                        let mut rows = rows.into_rows();
                        rows -= tombstones.as_ref();
                        selected_rows.fetch_add(rows.len(), atomic::Ordering::AcqRel);
                        Ok(Some((entry.superfile_id, reader, rows)))
                    }
                }),
                in_flight,
            )
            .await?;
            selected.extend(read);
        }
        let read: HashMap<Uuid, RoaringBitmap> = selected
            .iter()
            .flatten()
            .map(|(id, _, rows)| (*id, rows.clone()))
            .collect();
        if let Some((range, bounded)) = ordered_by_index
            && selected_rows.load(atomic::Ordering::Acquire) > SELECTED_TOP_K_MAX_ROWS
        {
            let holding: Vec<Arc<SuperfileEntry>> = entries
                .into_iter()
                .filter(|entry| read.get(&entry.superfile_id).is_some_and(|r| !r.is_empty()))
                .collect();
            if holding.is_empty() {
                return Ok((Some(HashMap::new()), read));
            }
            if let Some(rows) = self
                .range_top_k_rows(&holding, hint, range, bounded, Some(&read), now)
                .await?
            {
                #[cfg(test)]
                walk_probe::order_by_index(&self.manifest.superfiles);
                return Ok((Some(rows), read));
            }
        }
        if selected_rows.load(atomic::Ordering::Acquire) > SELECTED_TOP_K_MAX_ROWS {
            return Ok((None, read));
        }
        let selected: Vec<(Uuid, Arc<SuperfileReader>, RoaringBitmap)> =
            selected.into_iter().flatten().collect();
        let column = [hint.column.as_str()];
        let key_schema = Arc::new(
            self.schema
                .project(&[self.schema.index_of(&hint.column)?])?,
        );
        let keyed = try_join_bounded(
            selected
                .into_iter()
                .filter(|(_, _, rows)| !rows.is_empty())
                .map(|(id, reader, rows)| {
                    let (column, key_schema) = (&column, &key_schema);
                    async move {
                        let locals: Vec<u32> = rows.iter().collect();
                        let batch = take_file_columns(
                            &self.manifest,
                            &reader,
                            locals.clone(),
                            column,
                            key_schema,
                            &None,
                        )
                        .await?;
                        Ok::<_, DataFusionError>((id, locals, Arc::clone(batch.column(0))))
                    }
                }),
            in_flight,
        )
        .await?;
        let mut rows: HashMap<Uuid, RoaringBitmap> = HashMap::new();
        if keyed.is_empty() {
            return Ok((Some(rows), read));
        }
        let arrays: Vec<&dyn Array> = keyed.iter().map(|(_, _, keys)| keys.as_ref()).collect();
        let keys = concat(&arrays)?;
        let owners: Vec<(Uuid, u32)> = keyed
            .iter()
            .flat_map(|(id, locals, _)| locals.iter().map(move |&local| (*id, local)))
            .collect();
        let options = SortOptions {
            descending: hint.descending,
            nulls_first: hint.nulls_first,
        };
        let order = sort_to_indices(&keys, Some(options), None)?;
        let mut taken = order.len().min(hint.k);
        if hint.ties && taken > 0 {
            let last = ScalarValue::try_from_array(&keys, order.value(taken - 1) as usize)?;
            while taken < order.len()
                && ScalarValue::try_from_array(&keys, order.value(taken) as usize)? == last
            {
                taken += 1;
            }
        }
        for &at in &order.values()[..taken] {
            let (id, local) = owners[at as usize];
            rows.entry(id).or_default().insert(local);
        }
        Ok((Some(rows), read))
    }

    /// The interval of `hint`'s column a selection by `check` is ordered over from the column's
    /// range index ([`Self::range_top_k_rows`]), with whether a range conjunct on the column
    /// bounds it: the intersection of `check`'s ranges on the column, or every key. `None` when
    /// the column has no range index, its keys are floats (whose NaNs and signed zeros the index
    /// orders unlike the sort), or rows with no value sort first and nothing keeps them out.
    fn selection_order_range(
        &self,
        check: &ExactCheck,
        hint: &TopKHint,
    ) -> Option<((FieldId, DataType, u64, u64), bool)> {
        let range_cols = self.manifest.table_schema().range_column_types();
        let (field, data_type) = range_cols.get(&hint.column)?;
        if KeyKind::of(data_type).is_none() || data_type.is_floating() {
            return None;
        }
        let mut interval = (0, u64::MAX);
        let mut bounded = false;
        for (f, _, lo, hi) in &check.ranges {
            if f == field {
                interval = (interval.0.max(*lo), interval.1.min(*hi));
                bounded = true;
            }
        }
        if hint.nulls_first && !bounded {
            return None;
        }
        Some(((*field, data_type.clone(), interval.0, interval.1), bounded))
    }

    /// Each survivor's live rows whose key lies in `lo..=hi`, from its range
    /// index. The caller has already found every survivor indexed over the
    /// column (`range_ends` answered for each), so one that is not now is an
    /// engine fault rather than a scan to fall back to.
    async fn range_rows_live(
        &self,
        survivors: &[Arc<SuperfileEntry>],
        field: FieldId,
        data_type: &DataType,
        (lo, hi): (u64, u64),
        now: Instant,
    ) -> DfResult<HashMap<Uuid, RoaringBitmap>> {
        let in_flight = self.manifest.options.superfiles_in_flight;
        let pool: &ThreadPool = &self.manifest.options.reader_pool;
        let rows = try_join_bounded(
            survivors.iter().cloned().map(|entry| {
                let prepared = self.prepared_scan_file(Arc::clone(&entry));
                async move {
                    let prepared = prepared.await?;
                    let tombstones = self.deleted_rows(entry.superfile_id, now)?;
                    let rows = prepared
                        .reader
                        .range_rows(field, data_type, lo, hi, Some(pool))
                        .await
                        .map_err(QueryError::from)?
                        .ok_or_else(|| {
                            QueryError::internal("range index: a superfile lost its range column")
                        })?;
                    Ok::<_, DataFusionError>((entry.superfile_id, rows - tombstones.as_ref()))
                }
            }),
            in_flight,
        )
        .await?;
        Ok(rows.into_iter().collect())
    }

    /// Count the rows an exact check decoded to read their text but the
    /// scan will not emit (`checked` of them, `kept` passing). The ones it
    /// keeps are counted once, when the scan emits them, so the total stays
    /// rows decoded.
    fn count_rows_checked(&self, checked: u64, kept: u64) {
        if let Some(stats) = self.scan_store.op_stats() {
            stats.add_rows_materialized(checked.saturating_sub(kept));
        }
    }

    /// One superfile ready for this pinned manifest's scans, opened at most
    /// once: the [`OnceCell`] coalesces concurrent first scans, and an error
    /// is not cached, so the next query retries a transient storage failure.
    ///
    /// A file an earlier scan of this provider prepared is ready at once, and
    /// so is one this process already holds in memory with its page indexes
    /// loaded. Any other is opened on a task of its own, because its footer
    /// and page-index decodes are CPU work that would otherwise run one file
    /// after another on the scan's task; the task runs on the query runtime,
    /// as DataFusion's own Parquet decodes do, and is aborted if the returned
    /// future is dropped. The future does nothing until it is first polled.
    fn prepared_scan_file(
        &self,
        entry: Arc<SuperfileEntry>,
    ) -> impl Future<Output = DfResult<Arc<PreparedScanFile>>> + Send + 'static {
        self.prepared_scan_file_with(entry, None)
    }

    /// [`Self::prepared_scan_file`], copying into `derived` what the footer derive reads of the
    /// file's statistics, when this call prepares it.
    fn prepared_scan_file_with(
        &self,
        entry: Arc<SuperfileEntry>,
        derived: Option<Arc<DerivedStats>>,
    ) -> impl Future<Output = DfResult<Arc<PreparedScanFile>>> + Send + 'static {
        let cell = self
            .prepared_scan_files
            .files
            .entry(entry.superfile_id)
            .or_insert_with(|| Arc::new(OnceCell::new()))
            .clone();
        let store = Arc::clone(&self.store);
        let disk_cache = self.disk_cache.clone();
        let storage = self.manifest.options.storage.clone();
        let scan_store = Arc::clone(&self.scan_store);
        let scan_footers = Arc::clone(&self.scan_footers);
        let statistics = self.manifest.statistics_loaded();
        let prepared_files = Arc::clone(&self.prepared_scan_files);
        let arming = self.arming();
        // A stopped statement's open leaves the cell empty: the error is not cached, so the next
        // statement prepares the file itself.
        let stop = current_stop();
        async move {
            if let Some(prepared) = cell.get() {
                return Ok(Arc::clone(prepared));
            }
            // The catalog builds a provider per query, so a warm catalog
            // query lands here for every file: preparing a file already in
            // memory on this task keeps a warm scan over thousands of files
            // from paying a task each. It still goes through the cell, so a
            // file is registered with the scan's store once.
            let resident = superfile_reader_in_memory(
                &store,
                disk_cache.as_ref(),
                storage.as_ref(),
                &entry.uri,
                &entry.storage_path(),
                ReadIntent::Stream,
            );
            if let Some((reader, tier)) = &resident
                && let Some(parquet_meta) = reader.loaded_parquet_metadata_with_page_index()
            {
                let prepared = cell
                    .get_or_try_init(|| async {
                        prepare_scan_file(
                            &scan_store,
                            &scan_footers,
                            &entry,
                            Arc::clone(reader),
                            *tier,
                            parquet_meta,
                            statistics,
                            derived.as_deref(),
                            stop.as_ref(),
                        )
                        .inspect(|prepared| {
                            charge_footer(
                                disk_cache.as_ref(),
                                &entry,
                                &prepared.reader,
                                &prepared.footer,
                                || prepared.shape.footer_bytes,
                            );
                            download_on_row_read(
                                disk_cache.as_ref(),
                                arming.as_ref(),
                                &entry,
                                storage.as_ref(),
                            );
                            prepared_files.count_planned(prepared);
                        })
                    })
                    .await?;
                return Ok(Arc::clone(prepared));
            }
            let open = async move {
                let prepared = cell
                    .get_or_try_init(|| async {
                        let (reader, tier, parquet_meta) = open_indexed(
                            &store,
                            disk_cache.as_ref(),
                            storage.as_ref(),
                            &entry,
                            resident,
                        )
                        .await?;
                        prepare_scan_file(
                            &scan_store,
                            &scan_footers,
                            &entry,
                            reader,
                            tier,
                            parquet_meta,
                            statistics,
                            derived.as_deref(),
                            stop.as_ref(),
                        )
                        .inspect(|prepared| {
                            charge_footer(
                                disk_cache.as_ref(),
                                &entry,
                                &prepared.reader,
                                &prepared.footer,
                                || prepared.shape.footer_bytes,
                            );
                            download_on_row_read(
                                disk_cache.as_ref(),
                                arming.as_ref(),
                                &entry,
                                storage.as_ref(),
                            );
                            prepared_files.count_planned(prepared);
                        })
                    })
                    .await?;
                Ok(Arc::clone(prepared))
            };
            SpawnedTask::spawn(open.in_current_span())
                .join_unwind()
                .await
                .map_err(|e| DataFusionError::ExecutionJoin(Box::new(e)))?
        }
    }

    /// `entry`'s reader, without its page index: the reader `prepared_scan_file` opens and then
    /// indexes, kept by the same cache, so a later `prepared_scan_file` of the file finds it rather
    /// than opening the file again. A file whose manifest entry carries its open batch opens with
    /// no read.
    pub(crate) async fn scan_reader(
        &self,
        entry: &Arc<SuperfileEntry>,
    ) -> DfResult<Arc<SuperfileReader>> {
        let (reader, _) = self
            .reader_opening(Arc::clone(entry), self.arming())
            .await?;
        Ok(reader)
    }

    /// This statement, when it reads toward whole local copies: the files it reads rows of
    /// download, so its opens arm them for it.
    fn arming(&self) -> Option<Arc<ArmingStatement>> {
        (self.open_intent == ReadIntent::Warm).then(|| Arc::clone(&self.statement))
    }

    /// `entry`'s reader, with the tier it came from, as a future that owns what it needs, for a
    /// task of its own. Opened as a [`ReadIntent::Stream`] read, as planning opens every file, and
    /// armed for `arming`, if any, to download when a reader first decodes its rows (see
    /// [`download_on_row_read`]).
    fn reader_opening(
        &self,
        entry: Arc<SuperfileEntry>,
        arming: Option<Arc<ArmingStatement>>,
    ) -> impl Future<Output = DfResult<(Arc<SuperfileReader>, OpenTier)>> + Send + 'static {
        let store = Arc::clone(&self.store);
        let disk_cache = self.disk_cache.clone();
        let storage = self.manifest.options.storage.clone();
        async move {
            let resident = superfile_reader_in_memory(
                &store,
                disk_cache.as_ref(),
                storage.as_ref(),
                &entry.uri,
                &entry.storage_path(),
                ReadIntent::Stream,
            );
            let opened = match resident {
                Some(resident) => resident,
                None => open_tiered(&store, disk_cache.as_ref(), storage.as_ref(), &entry).await?,
            };
            download_on_row_read(
                disk_cache.as_ref(),
                arming.as_ref(),
                &entry,
                storage.as_ref(),
            );
            Ok(opened)
        }
    }

    /// The names of the columns `projection` picks, or `None` for every column.
    fn projected_names(&self, projection: Option<&[usize]>) -> Option<HashSet<&str>> {
        projection.map(|indices| {
            indices
                .iter()
                .filter_map(|i| self.schema.fields().get(*i))
                .map(|field| field.name().as_str())
                .collect()
        })
    }

    /// The budget this table's statistics count against: its disk cache's, or the process's for
    /// a table without one.
    fn statistics_budget(&self) -> &'static HeapBudget {
        self.disk_cache
            .as_ref()
            .map_or_else(HeapBudget::process, |cache| cache.heap_budget())
    }

    /// Where a scan's footer derives copy what its statistics read ([`DerivedStats`]), the
    /// columns in `projected` or every column; `None` under the group line, where nothing is
    /// copied, with no planning share of `budget` to bound the copies by, or no column to copy.
    fn derived_stats(
        &self,
        budget: &HeapBudget,
        projected: Option<&HashSet<&str>>,
    ) -> Option<Arc<DerivedStats>> {
        if !budget.past_group_line() {
            return None;
        }
        let share = budget.planning_share()?;
        let id_column = self.manifest.options.id_column.as_str();
        let wanted: HashSet<FieldId> = self
            .schema
            .fields()
            .iter()
            .map(|field| field.name().as_str())
            .filter(|name| *name != id_column && projected.is_none_or(|set| set.contains(name)))
            .filter_map(|name| self.manifest.field_id(name))
            .collect();
        (!wanted.is_empty()).then(|| {
            Arc::new(DerivedStats {
                wanted,
                cap: usize::try_from(share / DERIVED_STATS_SHARE_DIVISOR).unwrap_or(usize::MAX),
                recorded: Mutex::default(),
                full: atomic::AtomicBool::new(false),
                #[cfg(test)]
                built: atomic::AtomicUsize::new(0),
            })
        })
    }

    /// `entry` opened for planning as `prepared_scan_file` opens it, but neither registered with
    /// the scan nor counted toward the statement's planning: a plain scan sees what the file's
    /// metadata weighs before it decides to hold it (see `scan`). Dropped, the statement holds
    /// nothing of it.
    fn opened_scan_file(
        &self,
        entry: Arc<SuperfileEntry>,
        derived: Option<Arc<DerivedStats>>,
    ) -> impl Future<Output = DfResult<PreparedScanFile>> + Send + 'static {
        let store = Arc::clone(&self.store);
        let disk_cache = self.disk_cache.clone();
        let storage = self.manifest.options.storage.clone();
        let statistics = self.manifest.statistics_loaded();
        let stop = current_stop();
        let arming = self.arming();
        async move {
            let resident = superfile_reader_in_memory(
                &store,
                disk_cache.as_ref(),
                storage.as_ref(),
                &entry.uri,
                &entry.storage_path(),
                ReadIntent::Stream,
            );
            let describe = |reader, tier, parquet_meta| {
                describe_scan_file(
                    &entry,
                    reader,
                    tier,
                    parquet_meta,
                    statistics,
                    derived.as_deref(),
                    stop.as_ref(),
                )
                .inspect(|opened: &PreparedScanFile| {
                    charge_footer(
                        disk_cache.as_ref(),
                        &entry,
                        &opened.reader,
                        &opened.footer,
                        || opened.shape.footer_bytes,
                    );
                    download_on_row_read(
                        disk_cache.as_ref(),
                        arming.as_ref(),
                        &entry,
                        storage.as_ref(),
                    );
                })
            };
            if let Some((reader, tier)) = &resident
                && let Some(parquet_meta) = reader.loaded_parquet_metadata_with_page_index()
            {
                return describe(Arc::clone(reader), *tier, parquet_meta);
            }
            // On a task of its own, as `prepared_scan_file` opens a file, for its decodes.
            let open = {
                let entry = Arc::clone(&entry);
                let store = Arc::clone(&store);
                let disk_cache = disk_cache.clone();
                let storage = storage.clone();
                async move {
                    open_indexed(
                        &store,
                        disk_cache.as_ref(),
                        storage.as_ref(),
                        &entry,
                        resident,
                    )
                    .await
                }
            };
            let (reader, tier, parquet_meta) = SpawnedTask::spawn(open.in_current_span())
                .join_unwind()
                .await
                .map_err(|e| DataFusionError::ExecutionJoin(Box::new(e)))??;
            describe(reader, tier, parquet_meta)
        }
    }

    /// `opened`, from `opened_scan_file`, held by the statement's planning: registered with the
    /// scan and counted, as `prepared_scan_file` does. A file another scan of the statement
    /// prepared meanwhile is that one, and `opened` is dropped.
    async fn planned_scan_file(
        &self,
        entry: &SuperfileEntry,
        opened: PreparedScanFile,
    ) -> Arc<PreparedScanFile> {
        let cell = self
            .prepared_scan_files
            .files
            .entry(entry.superfile_id)
            .or_insert_with(|| Arc::new(OnceCell::new()))
            .clone();
        let prepared = cell
            .get_or_init(|| async {
                register_scan_file(&self.scan_store, &self.scan_footers, &opened);
                self.prepared_scan_files.count_planned(&opened);
                Arc::new(opened)
            })
            .await;
        Arc::clone(prepared)
    }

    /// Test hook: how many superfiles survive pruning for `filters` — the
    /// observable behind "did the index prune more than min/max?".
    #[cfg(test)]
    pub(crate) async fn surviving_superfile_count(&self, filters: &[Expr]) -> usize {
        self.select_survivors(filters)
            .await
            .expect("select survivors")
            .len()
    }

    /// Statistics over `entries`, assembled entirely from the manifest
    /// (plus cached tombstone views) — no I/O, no scan:
    ///
    ///   * `num_rows` is **Exact** (Σ `n_docs` − Σ tombstone-bitmap
    ///     cardinalities) when every entry's tombstone view resolves
    ///     from cache; Inexact (Σ `n_docs`) otherwise.
    ///   * per-column min/max come from the manifest's per-segment
    ///     skip stats (`scalar_stats`, plus the dedicated `_id`
    ///     range) and are **Exact only on a tombstone-free view** — a
    ///     deleted row may hold the extremum — Inexact otherwise.
    ///
    /// Exact statistics let DataFusion's `AggregateStatistics` rule
    /// fold `COUNT(*)` / `MIN` / `MAX` into literals, eliminating the
    /// scan entirely; Inexact ones still feed planner estimates.
    ///
    /// Column statistics are assembled for the columns `wanted` names;
    /// the rest read as unknown. Every column's statistics cost a read per
    /// column per superfile, and a table of thousands of columns is asked
    /// about a few of them.
    ///
    /// `recorded` holds what this call's footer derives copied of some files' statistics. Those
    /// are folded from the copies, at each file's turn, so the fold reads the same values in the
    /// same order as a walk would; the other columns are walked.
    fn statistics_for(
        &self,
        entries: &[Arc<SuperfileEntry>],
        wanted: &dyn Fn(&str) -> bool,
        recorded: Option<&RecordedStats>,
    ) -> Statistics {
        let total_rows: u64 = entries.iter().map(|e| e.n_docs).sum();
        let now = Instant::now();

        // Tombstone view: the deleted rows this provider reads (see
        // [`Self::deleted_rows`]), so a statement reading each superfile's
        // once counts the rows its own scan and statistics leave out, not
        // a newer delete's. The scan prefetched them, so these are cache
        // reads. A view that can't be read degrades to Inexact.
        let mut deleted: u64 = 0;
        let mut views_resolved = true;
        if self.tombstone_cache.is_some() {
            for entry in entries {
                match self.deleted_rows(entry.superfile_id, now) {
                    Ok(bitmap) => deleted += bitmap.len(),
                    Err(_) => {
                        views_resolved = false;
                        break;
                    }
                }
            }
        }
        let num_rows = if views_resolved {
            Precision::Exact((total_rows - deleted) as usize)
        } else {
            Precision::Inexact(total_rows as usize)
        };
        let clean = views_resolved && deleted == 0;

        // Wrap a known stat in the exactness the tombstone view
        // allows: deleted rows may hold the extremum / contribute to
        // a sum, so anything value-derived is only Exact on a clean
        // view.
        let wrap = |v: ScalarValue| {
            if clean {
                Precision::Exact(v)
            } else {
                Precision::Inexact(v)
            }
        };
        let id_column = self.manifest.options.id_column.as_str();
        // The columns whose statistics are folded across the superfiles.
        // Every statistic is value-derived, so each is only true while it
        // describes the type the table reads the column as today. After a
        // retype the recorded bounds are the old type's and do not survive
        // the cast (a string column holding "7" and "10" records min "10",
        // max "7"), and a sum or null count is no better. Report nothing
        // rather than something false; the scan derives the answer from the
        // data, and compaction re-derives the statistics in the new type
        // when it rewrites the file.
        let folded: Vec<Option<FieldId>> = self
            .schema
            .fields()
            .iter()
            .map(|field| {
                let name = field.name().as_str();
                if !wanted(name) || name == id_column {
                    return None;
                }
                let column = self.manifest.field_id(name)?;
                let guard = ColumnTypeGuard::new(&self.manifest, column);
                let stale = guard.aggregates_mix_types()
                    || entries.iter().any(|entry| guard.stats_are_stale(entry));
                (!stale).then_some(column)
            })
            .collect();
        let columns: Vec<FieldId> = folded.iter().flatten().copied().collect();
        let mut folds: Vec<ColumnFold> = folded.iter().map(|_| ColumnFold::default()).collect();
        if !columns.is_empty() {
            // Superfile by superfile, a part's statistics groups at a time:
            // a wide table's groups over every part would not fit at once.
            let mut walk = SectionWalkHold::default();
            match recorded.filter(|recorded| !recorded.is_empty()) {
                None => {
                    for entry in entries {
                        walk.enter(entry, &columns);
                        for (fold, column) in folds.iter_mut().zip(&folded) {
                            if let Some(column) = column {
                                fold.add(entry.scalar_stats.column(*column).as_ref());
                            }
                        }
                    }
                }
                Some(recorded) => {
                    for entry in entries {
                        let copied = recorded.of(entry);
                        #[cfg(test)]
                        if copied.is_some() {
                            FOLDED_FROM_COPIES
                                .lock()
                                .unwrap_or_else(PoisonError::into_inner)
                                .insert(entry.superfile_id);
                        }
                        let rest: Vec<FieldId> = match copied {
                            Some(copied) => columns
                                .iter()
                                .filter(|column| !copied.contains_key(*column))
                                .copied()
                                .collect(),
                            None => columns.clone(),
                        };
                        walk.enter_more(entry, &rest);
                        for (fold, column) in folds.iter_mut().zip(&folded) {
                            let Some(column) = column else {
                                continue;
                            };
                            match copied.and_then(|copied| copied.get(column)) {
                                Some(stats) => fold.add(stats.as_ref()),
                                None => fold.add(entry.scalar_stats.column(*column).as_ref()),
                            }
                        }
                    }
                }
            }
        }
        let column_statistics = self
            .schema
            .fields()
            .iter()
            .zip(folds)
            .zip(&folded)
            .map(|((field, fold), column)| {
                let name = field.name().as_str();
                if wanted(name) && name == id_column {
                    // `_id` is engine-injected: non-null and unique by
                    // construction, range tracked in the manifest.
                    let mut stats = ColumnStatistics::new_unknown();
                    if let Some((min, max)) = id_min_max(entries) {
                        stats.min_value = wrap(min);
                        stats.max_value = wrap(max);
                    }
                    stats.null_count = Precision::Exact(0);
                    stats.distinct_count = num_rows;
                    return stats;
                }
                let mut stats = ColumnStatistics::new_unknown();
                if column.is_none() {
                    return stats;
                }
                let folded = fold.finish();
                if let Some((min, max)) = folded.min_max {
                    stats.min_value = wrap(min);
                    stats.max_value = wrap(max);
                }
                if let Some(nulls) = folded.null_count {
                    stats.null_count = if clean {
                        Precision::Exact(nulls as usize)
                    } else {
                        Precision::Inexact(nulls as usize)
                    };
                }
                if let Some(sum) = folded.sum {
                    stats.sum_value = wrap(sum);
                }
                if let Some(distinct) = folded.distinct {
                    // A sketch estimate, never exact.
                    stats.distinct_count = Precision::Inexact(distinct);
                }
                stats
            })
            .collect();

        Statistics {
            num_rows,
            total_byte_size: Precision::Absent,
            column_statistics,
        }
    }
}

/// Min/max of the supertable-injected `_id` column across `entries`,
/// from the manifest's dedicated id range fields.
fn id_min_max(entries: &[Arc<SuperfileEntry>]) -> Option<(ScalarValue, ScalarValue)> {
    let min = entries.iter().map(|e| e.id_min).min()?;
    let max = entries.iter().map(|e| e.id_max).max()?;
    Some((
        ScalarValue::Decimal128(Some(min), DECIMAL128_PRECISION, DECIMAL128_SCALE),
        ScalarValue::Decimal128(Some(max), DECIMAL128_PRECISION, DECIMAL128_SCALE),
    ))
}

/// A fold across superfiles every one must contribute to: unknown once one
/// cannot.
#[derive(Default)]
enum Every<T> {
    /// No superfile yet.
    #[default]
    Nothing,
    /// What every superfile so far contributed.
    Folded(T),
    /// A superfile had nothing to contribute, or the fold failed.
    Unknown,
}

impl<T> Every<T> {
    /// Fold in `part`, one superfile's, with `merge`; once unknown, `part`
    /// is not taken.
    fn add(&mut self, part: impl FnOnce() -> Option<T>, merge: impl FnOnce(T, T) -> Option<T>) {
        let folded = match mem::replace(self, Self::Unknown) {
            Self::Unknown => None,
            Self::Nothing => part(),
            Self::Folded(acc) => part().and_then(|part| merge(acc, part)),
        };
        *self = folded.map_or(Self::Unknown, Self::Folded);
    }

    /// What every superfile contributed, `None` with none or with one
    /// that could not.
    fn folded(self) -> Option<T> {
        match self {
            Self::Folded(folded) => Some(folded),
            Self::Nothing | Self::Unknown => None,
        }
    }
}

/// One column's statistics folded across superfiles a superfile at a time,
/// so a fold holds no superfile's statistics past its own turn.
#[derive(Default)]
struct ColumnFold {
    min_max: Every<(ScalarValue, ScalarValue)>,
    null_count: Every<u64>,
    sum: Every<ArrayRef>,
    distinct: DistinctFold,
}

/// A [`ColumnFold`]'s answers.
struct FoldedColumn {
    /// The column's range; `None` unless every superfile carries one with
    /// no null bound.
    min_max: Option<(ScalarValue, ScalarValue)>,
    /// The total null count; `None` unless every superfile carries one.
    null_count: Option<u64>,
    /// The exact sum; `None` unless every superfile carries one and it does
    /// not overflow.
    sum: Option<ScalarValue>,
    /// The distinct-count estimate (see [`DistinctFold`]).
    distinct: Option<usize>,
}

impl ColumnFold {
    /// Fold in one superfile's statistics of the column, `None` where it
    /// carries none.
    fn add(&mut self, stats: Option<&impl FoldedStats>) {
        let Some(stats) = stats else {
            self.min_max = Every::Unknown;
            self.null_count = Every::Unknown;
            self.sum = Every::Unknown;
            self.distinct.add(None::<&SlimColumnStats>);
            return;
        };
        let bounds = || {
            stats
                .min_max_values()
                .filter(|(min, max)| !min.is_null() && !max.is_null())
        };
        self.min_max.add(bounds, |(cur_min, cur_max), (min, max)| {
            let min = match min.partial_cmp(&cur_min)? {
                cmp::Ordering::Less => min,
                _ => cur_min,
            };
            let max = match max.partial_cmp(&cur_max)? {
                cmp::Ordering::Greater => max,
                _ => cur_max,
            };
            Some((min, max))
        });
        self.null_count.add(|| stats.null_count(), u64::checked_add);
        self.sum
            .add(|| stats.sum(), |total, part| add_sum_arrays(&total, &part));
        self.distinct.add(Some(stats));
    }

    /// The folded statistics.
    fn finish(self) -> FoldedColumn {
        FoldedColumn {
            min_max: self.min_max.folded(),
            // No superfile has no nulls.
            null_count: match self.null_count {
                Every::Nothing => Some(0),
                other => other.folded(),
            },
            sum: self
                .sum
                .folded()
                .and_then(|sum| ScalarValue::try_from_array(&sum, 0).ok()),
            distinct: self.distinct.finish(),
        }
    }
}

/// An HLL distinct-count estimate folded across superfiles one at a time;
/// `None` unless every one carries a sketch, an exact value table (a column
/// counted exactly carries no sketch; its table's values are sketched in
/// its place, hashed as the column sketch hashes them) or no value at all.
/// Sketch unions are exact, so the merged estimate has single-sketch
/// accuracy. A column null throughout every superfile has no distinct
/// value: zero, not unknown.
#[derive(Default)]
pub(crate) struct DistinctFold {
    merged: Every<HllSketch>,
    null_throughout: bool,
}

impl DistinctFold {
    /// Fold in one superfile's statistics of the column, `None` where it
    /// carries none.
    pub(crate) fn add(&mut self, stats: Option<&impl FoldedStats>) {
        let merge = |mut acc: HllSketch, sketch: HllSketch| {
            acc.merge(&sketch);
            Some(acc)
        };
        // Once unknown, no further sketch is taken: a value table's sketch
        // is built and kept with its group.
        if matches!(self.merged, Every::Unknown) {
            return;
        }
        let Some(stats) = stats else {
            self.merged = Every::Unknown;
            return;
        };
        match stats.sketch() {
            Some(bytes) => self.merged.add(|| HllSketch::from_bytes(bytes), merge),
            None => match stats.values_sketch() {
                Some(sketch) => self.merged.add(|| Some(sketch), merge),
                // Null throughout the superfile: nothing to add to the
                // estimate.
                None if stats.all_null() => self.null_throughout = true,
                None => self.merged = Every::Unknown,
            },
        }
    }

    /// The estimate.
    pub(crate) fn finish(self) -> Option<usize> {
        match self.merged {
            Every::Folded(sketch) => Some(sketch.estimate().round() as usize),
            Every::Nothing if self.null_throughout => Some(0),
            Every::Nothing | Every::Unknown => None,
        }
    }
}

/// [`DistinctFold`] over one column's statistics, read for each superfile.
#[cfg(test)]
fn scalar_distinct(reads: &[Option<ColumnStats<'_>>]) -> Option<usize> {
    let mut fold = DistinctFold::default();
    for stats in reads {
        fold.add(stats.as_ref());
    }
    fold.finish()
}

/// [`ColumnFold`] over one column's statistics, read for each superfile.
#[cfg(test)]
fn fold_reads(reads: &[Option<ColumnStats<'_>>]) -> FoldedColumn {
    let mut fold = ColumnFold::default();
    for stats in reads {
        fold.add(stats.as_ref());
    }
    fold.finish()
}

/// The folded null count of `reads`.
#[cfg(test)]
fn scalar_null_count(reads: &[Option<ColumnStats<'_>>]) -> Option<u64> {
    fold_reads(reads).null_count
}

/// The folded sum of `reads`.
#[cfg(test)]
fn scalar_sum(reads: &[Option<ColumnStats<'_>>]) -> Option<ScalarValue> {
    fold_reads(reads).sum
}

/// The folded range of `reads`.
#[cfg(test)]
fn scalar_min_max(reads: &[Option<ColumnStats<'_>>]) -> Option<(ScalarValue, ScalarValue)> {
    fold_reads(reads).min_max
}

/// One column's statistics across `entries`, one read per superfile.
#[cfg(test)]
fn read_column(entries: &[Arc<SuperfileEntry>], column: FieldId) -> Vec<Option<ColumnStats<'_>>> {
    entries
        .iter()
        .map(|entry| entry.scalar_stats.column(column))
        .collect()
}

/// The expression `filter` negates, if it is a negation: `NOT e`, or a `NOT LIKE`
/// or `!~`, which the planner writes for a negated `LIKE` or regex match.
fn negated_inner(filter: &Expr) -> Option<Expr> {
    match filter {
        // `x IS FALSE` keeps the rows `NOT x` keeps: a NULL `x` makes the
        // first false and the second NULL, and a filter keeps neither.
        Expr::Not(inner) | Expr::IsFalse(inner) => Some(inner.as_ref().clone()),
        Expr::Like(like) if like.negated => Some(Expr::Like(Like {
            negated: false,
            ..like.clone()
        })),
        Expr::BinaryExpr(be) if be.op == Operator::RegexNotMatch => {
            Some(Expr::BinaryExpr(BinaryExpr {
                op: Operator::RegexMatch,
                ..be.clone()
            }))
        }
        _ => None,
    }
}

/// `survivors` in waves for a top-k by `hint` over a selection: in the order of the best key each
/// file's statistics allow (its highest for a descending sort, its lowest for an ascending one), a
/// wave ending where the next file's best key lies strictly past every key of the files before
/// it. Once the waves read select `k` live rows, the k-th key is no worse than every key of those
/// files, so no later file holds a row of the answer, nor one tied with its last row. A table
/// clustered on the key, as a log is in time, has a file or two in its first wave.
///
/// One wave of every file when any survivor's statistics of the column are missing, or show a
/// NULL, which no bound orders.
fn waves_by_best_key(
    manifest: &ManifestSnapshot,
    survivors: Vec<Arc<SuperfileEntry>>,
    hint: &TopKHint,
) -> Vec<Vec<Arc<SuperfileEntry>>> {
    let bounds: Option<Vec<(ScalarValue, ScalarValue)>> =
        manifest.field_id(&hint.column).and_then(|field| {
            survivors
                .iter()
                .map(|entry| {
                    let stats = entry.scalar_stats.column(field)?;
                    (stats.null_count() == Some(0)).then(|| stats.min_max_values())?
                })
                .collect()
        });
    let Some(bounds) = bounds else {
        return vec![survivors];
    };
    // Each file with its best and worst key in the sort's order: best first.
    let mut files: Vec<(Arc<SuperfileEntry>, ScalarValue, ScalarValue)> = survivors
        .into_iter()
        .zip(bounds)
        .map(|(entry, (min, max))| match hint.descending {
            true => (entry, max, min),
            false => (entry, min, max),
        })
        .collect();
    // Whether `a` comes strictly before `b` in the sort's order; `None` when they do not compare.
    let before = |a: &ScalarValue, b: &ScalarValue| {
        a.partial_cmp(b).map(|order| match hint.descending {
            true => order.is_gt(),
            false => order.is_lt(),
        })
    };
    let mut comparable = true;
    files.sort_by(|(_, a, _), (_, b, _)| match (before(a, b), before(b, a)) {
        (Some(true), _) => cmp::Ordering::Less,
        (_, Some(true)) => cmp::Ordering::Greater,
        (Some(false), Some(false)) => cmp::Ordering::Equal,
        _ => {
            comparable = false;
            cmp::Ordering::Equal
        }
    });
    if !comparable {
        return vec![files.into_iter().map(|(entry, _, _)| entry).collect()];
    }
    let mut waves: Vec<Vec<Arc<SuperfileEntry>>> = Vec::new();
    // The worst key of every file in the waves so far.
    let mut worst: Option<ScalarValue> = None;
    for (entry, best, file_worst) in files {
        let starts_wave = match &worst {
            None => true,
            Some(worst) => before(worst, &best) == Some(true),
        };
        match (starts_wave, waves.last_mut()) {
            (false, Some(wave)) => wave.push(entry),
            _ => waves.push(vec![entry]),
        }
        worst = match worst {
            Some(worst) if before(&file_worst, &worst) != Some(true) => Some(worst),
            _ => Some(file_worst),
        };
    }
    waves
}

/// Most string terms a `json_path` prefix leaf reads the rows of in one superfile; past them,
/// the superfile's live rows are checked against their text instead.
const JSON_PREFIX_MAX_TERMS: usize = 1 << 16;

/// Most live rows a top-k scan's selection may hold for the scan to read their sort column
/// alone and keep the first rows itself (see [`SupertableProvider::selected_top_k_rows`]):
/// each is a value read, against the scan's every projected column of every selected row.
pub(crate) const SELECTED_TOP_K_MAX_ROWS: u64 = 1 << 16;

/// Most rows a top-k may hand its scan for them to be read at once, every file's pages in one
/// round, rather than through the Parquet scan, which reads a file's row groups one after
/// another: a page or a few, well under a batch.
pub(crate) const HANDED_TAKE_MAX_ROWS: u64 = 4_096;

/// How many times the files a plain `LIMIT`'s selection seems to need, by the rows the files read
/// so far held, its next group reads: a margin for files that hold fewer.
const LIMIT_GROUP_MARGIN: usize = 2;

/// Each group of `keys`' values the selection's `rows` hold, with its count, from
/// `value_rows` (each value's rows, as `keys` lists them), and the rows no group
/// holds. A `keyword` row holds one value per key, so a row falls in one group at
/// most.
fn group_by_postings(
    keys: &[(String, Vec<String>)],
    rows: RoaringBitmap,
    value_rows: &[Vec<RoaringBitmap>],
) -> (HashMap<Vec<Option<String>>, u64>, RoaringBitmap) {
    let mut counts: HashMap<Vec<Option<String>>, u64> = HashMap::new();
    let mut grouped = RoaringBitmap::new();
    let mut groups: Vec<(Vec<usize>, RoaringBitmap)> = vec![(Vec::new(), rows.clone())];
    for values in value_rows {
        groups = groups
            .into_iter()
            .flat_map(|(path, within)| {
                values.iter().enumerate().filter_map(move |(v, rows)| {
                    let shared = &within & rows;
                    (!shared.is_empty()).then(|| {
                        let mut path = path.clone();
                        path.push(v);
                        (path, shared)
                    })
                })
            })
            .collect();
    }
    for (path, shared) in groups {
        grouped |= &shared;
        let group = path
            .into_iter()
            .zip(keys)
            .map(|(v, (_, values))| Some(values[v].clone()))
            .collect();
        *counts.entry(group).or_default() += shared.len();
    }
    (counts, rows - grouped)
}

/// For each of `keys`, the value whose postings `superfile` need not read, by its place in the
/// key's values: the one with the most documents, where the term index counts every one of the
/// file's `n_docs` documents under one of the key's values. A `keyword` document holds one value
/// at most, so the counts then say each holds exactly one of them, and that value's documents
/// among any set are those no other value holds ([`fill_complements`]). `None` for a key the
/// index does not describe there, or whose values leave a document out (a NULL, a value the
/// statistics do not list).
fn complemented_values(
    keys: &[(String, Vec<String>)],
    locations: &PlanLocations,
    superfile: Uuid,
    n_docs: u64,
) -> Vec<Option<usize>> {
    keys.iter()
        .map(|(key, values)| {
            let held = locations.get(key)?.held(superfile)?;
            let dfs = values
                .iter()
                .map(|value| held.df(value))
                .collect::<Option<Vec<u64>>>()?;
            let covered = dfs.iter().try_fold(0u64, |sum, &df| sum.checked_add(df))?;
            if n_docs == 0 || covered != n_docs {
                return None;
            }
            dfs.iter()
                .enumerate()
                .max_by_key(|&(_, &df)| df)
                .map(|(at, _)| at)
        })
        .collect()
}

/// Fill each key's value `complemented` names (see [`complemented_values`]) with the documents of
/// `selected` no other value of the key holds: the selection's documents of that value.
fn fill_complements(
    value_rows: &mut [Vec<RoaringBitmap>],
    complemented: &[Option<usize>],
    selected: &RoaringBitmap,
) {
    for (values, skip) in value_rows.iter_mut().zip(complemented) {
        let Some(at) = *skip else {
            continue;
        };
        let mut rest = selected.clone();
        for (other, rows) in values.iter().enumerate() {
            if other != at {
                rest -= rows;
            }
        }
        values[at] = rest;
    }
}

/// Bill `ns` of kernel CPU to the statement's stats, if it collects any: a kernel run on the
/// reader pool, which the polls that bill the statement's task never covered. A kernel run inline
/// under such a poll measures 0 ([`timed_section`]), so nothing is billed twice.
fn add_kernel_cpu_ns(ns: u64) {
    if let Some(stats) = op_stats::current() {
        stats.add_kernel_cpu_ns(ns);
    }
}

/// Add to `counts` each row of `batch`, its key columns read, under the group
/// its keys' values make.
fn count_by_values(
    batch: &RecordBatch,
    counts: &mut HashMap<Vec<Option<String>>, u64>,
) -> DfResult<()> {
    let columns: Vec<ArrayRef> = batch
        .columns()
        .iter()
        .map(|column| cast(column, &DataType::Utf8))
        .collect::<Result<_, _>>()?;
    let columns: Vec<&StringArray> = columns
        .iter()
        .map(|column| column.as_string::<i32>())
        .collect();
    for row in 0..batch.num_rows() {
        let group = columns
            .iter()
            .map(|column| column.is_valid(row).then(|| column.value(row).to_string()))
            .collect();
        *counts.entry(group).or_default() += 1;
    }
    Ok(())
}

/// One superfile's exact rows and the work that read them, read while its page index loaded.
type EarlyRows = (RoaringBitmap, MatchWork);

/// The rows a scan selects from `rows`, a superfile's exact rows: under a `LIMIT` the exact
/// conjuncts carry, any `limit` live ones answer it; otherwise all of them, tombstoned ones left
/// for the access plan to skip.
fn exact_limit_rows(
    rows: RoaringBitmap,
    tombstones: &RoaringBitmap,
    limit: Option<u64>,
) -> RoaringBitmap {
    match limit {
        Some(limit) => (rows - tombstones).iter().take(limit as usize).collect(),
        None => rows,
    }
}

/// The distinct values expected among `kept` of a column's `rows` rows, its `distinct` values
/// spread evenly: a value is missed when none of its `rows / distinct` rows is kept, with odds
/// `(1 - kept / rows)^(rows / distinct)`, taken through `ln_1p` so a small share keeps its
/// precision. Every value when every row is kept, and one per kept row on a column of a value
/// per row.
fn distinct_among(distinct: usize, kept: u64, rows: u64) -> usize {
    if distinct == 0 || kept == 0 {
        return 0;
    }
    let share = kept as f64 / rows as f64;
    let missed = (rows as f64 / distinct as f64 * (-share).ln_1p()).exp();
    (distinct as f64 * (1.0 - missed)).ceil().min(kept as f64) as usize
}

/// [`exact_filter`] under `manifest`: its columns' analysis, and which are
/// flags the flag index answers. The one place the query path decides it,
/// so the pushdown, the scan and the prune always decide alike.
///
/// The flag index answers a flag only when every superfile holds it. A file
/// without it would have each of its live rows fetched and checked against
/// the flags' columns, which on a wide table is slower than the scan reading
/// the columns it filters on: on such a table the flag stays a row filter,
/// as on a table without the index.
fn exact_filter_on(
    manifest: &ManifestSnapshot,
    flags_indexed: &OnceLock<bool>,
    filter: &Expr,
    fts_cols: &HashSet<&str>,
) -> Option<ExactFilter> {
    exact_filter(
        filter,
        fts_cols,
        &|col| manifest.try_fts_tokenizer_for(col),
        &|col| {
            manifest
                .flag_id(col)
                .filter(|_| *flags_indexed.get_or_init(|| manifest.flag_index_in_every_superfile()))
        },
    )
}

fn every_live_row_doubtful(reader: &SuperfileReader, tombstones: &RoaringBitmap) -> ContainsRows {
    let total = reader.n_docs();
    let mut every = RoaringBitmap::new();
    every.insert_range(0..u32::try_from(total).unwrap_or(u32::MAX));
    every -= tombstones;
    ContainsRows {
        proven: RoaringBitmap::new(),
        doubtful: every,
    }
}

fn lacks_positions(e: &ReadError) -> bool {
    matches!(e, ReadError::Fts(f) if matches!(f.as_ref(), FtsError::PositionsUnavailable { .. }))
}

/// The error for an exact filter holding a `NOT` outside an `AND`, which
/// [`ExactFilter::rows`] cannot answer: the classification never builds one.
fn lone_negation() -> DataFusionError {
    DataFusionError::Internal("an exact filter holds a negation outside an AND".to_owned())
}

/// Whether `e` says a superfile has no `standard` postings for a column:
/// no FTS section at all, no index on the column, or one under another
/// analyzer.
pub(crate) fn holds_no_postings(e: &ReadError) -> bool {
    match e {
        ReadError::MissingKv(_) => true,
        ReadError::Fts(f) => matches!(
            f.as_ref(),
            FtsError::UnknownColumn(_) | FtsError::ExactNeedsAnalyzer { .. }
        ),
        _ => false,
    }
}

/// The conjuncts a scan checks over its decoded rows ([`SupertableProvider::decoded_conjuncts`]),
/// by position in its filters.
struct DecodedConjuncts {
    /// The word patterns a walk would answer: they leave the scan.
    walked: Vec<usize>,
    /// Those and the conjuncts exact only beside them, checked above the scan. Each of the
    /// latter stays in the scan too, as a bound.
    moved: Vec<usize>,
    /// Columns the scan does not return but reads for the check, by schema index: dropped
    /// after it.
    read: Vec<usize>,
}

/// Whether walking every term of `column`'s dictionaries pays against scanning its text:
/// the column's files hold at least [`WORD_WALK_MIN_TOKENS_PER_TERM`] tokens per distinct
/// term, summed over the table. A walk visits each file's distinct terms, and a scan its
/// tokens. A column of fewer than [`WORD_WALK_GATED_MIN_TERMS`] distinct terms passes. `rows` is
/// how many rows the scan would read, each taken to cost a data page; `None` reads them all. See
/// [`walk_pays`] for a table whose statistics do not count a file's tokens or terms.
pub(crate) fn dictionary_walk_pays(
    manifest: &ManifestSnapshot,
    column: &str,
    rows: Option<u64>,
) -> bool {
    let counted = || -> Option<(u64, u64)> {
        let id = manifest.field_id(column)?;
        let mut tokens: u64 = 0;
        let mut terms: u64 = 0;
        for entry in manifest.complete_flat_superfiles()? {
            let summary = entry.fts_summary.get(&id)?;
            tokens = tokens.saturating_add(summary.length_stats?.total_tokens);
            terms = terms.saturating_add(summary.n_terms_distinct);
        }
        Some((tokens, terms))
    };
    walk_pays(counted(), rows)
}

/// [`dictionary_walk_pays`] for a column of `counted` `(tokens, terms)`. With no counts, only a
/// scan of [`UNCOUNTED_WALK_MAX_ROWS`] rows or fewer is known to cost less than the walk.
fn walk_pays(counted: Option<(u64, u64)>, rows: Option<u64>) -> bool {
    if rows == Some(0) {
        return false;
    }
    match counted {
        Some((_, terms)) if terms < WORD_WALK_GATED_MIN_TERMS => true,
        Some((tokens, terms)) => {
            let read = rows.map_or(tokens, |rows| {
                tokens.min(rows.saturating_mul(TOKENS_PER_TEXT_PAGE))
            });
            read >= terms.saturating_mul(WORD_WALK_MIN_TOKENS_PER_TERM)
        }
        None => rows.is_none_or(|rows| rows > UNCOUNTED_WALK_MAX_ROWS),
    }
}

/// Whether `leaf` is exact only where walking every term of its column's dictionaries pays: a
/// word pattern no word prefix narrows, a fuzzy word, and a `lower(column) LIKE '%needle%'`.
fn walks_every_term_of(leaf: &ExactContains) -> bool {
    match leaf.kind {
        LeafKind::Words => walks_every_term(&leaf.needle),
        LeafKind::Fuzzy | LeafKind::LowerContains => true,
        _ => false,
    }
}

/// Whether a word pattern's walk visits every term of a dictionary: one no word prefix narrows
/// (see [`WordPattern::word_prefix`]). A needle that is not a word pattern counts as one that
/// does, so the scan checks it over the rows.
fn walks_every_term(needle: &str) -> bool {
    WordPattern::parse(needle).is_none_or(|pattern| pattern.word_prefix().is_none())
}

/// The survivors of an exact scan and where its terms sit in them. See
/// [`SupertableProvider::exact_plan`].
/// One superfile's count of an exact selection ([`SupertableProvider::exact_counts_by_file`]).
pub(crate) struct FileCount<O = ()> {
    pub(crate) superfile: Uuid,
    /// The selection's live rows in the file.
    pub(crate) count: u64,
    /// What the caller's [`RowsWork`] made of those rows, when it asked for them.
    pub(crate) out: Option<O>,
}

/// Work a count from the index does on the files whose rows its caller wants
/// ([`SupertableProvider::exact_counts_by_file`]): first beside the file's selection, on its
/// reader, then on the selection's live rows.
pub(crate) trait RowsWork: Sync {
    /// What [`Self::beside`] reads.
    type Beside: Send;
    /// What [`Self::finish`] makes of a file.
    type Out: Send;
    /// Run on `entry`'s `reader` while its selection is read.
    fn beside(
        &self,
        entry: &Arc<SuperfileEntry>,
        reader: &Arc<SuperfileReader>,
    ) -> impl Future<Output = DfResult<Self::Beside>> + Send;
    /// Run once the selection's live `rows` of `entry` are known, with what `beside` read.
    fn finish(
        &self,
        entry: &Arc<SuperfileEntry>,
        reader: &Arc<SuperfileReader>,
        rows: RoaringBitmap,
        beside: Self::Beside,
    ) -> impl Future<Output = DfResult<Self::Out>> + Send;
}

/// The [`RowsWork`] of a count that wants no file's rows.
pub(crate) struct NoRowsWork;

impl RowsWork for NoRowsWork {
    type Beside = ();
    type Out = ();

    async fn beside(
        &self,
        _entry: &Arc<SuperfileEntry>,
        _reader: &Arc<SuperfileReader>,
    ) -> DfResult<()> {
        Ok(())
    }

    async fn finish(
        &self,
        _entry: &Arc<SuperfileEntry>,
        _reader: &Arc<SuperfileReader>,
        _rows: RoaringBitmap,
        _beside: (),
    ) -> DfResult<()> {
        Ok(())
    }
}

/// The rows [`SupertableProvider::keyword_rows`] finds.
pub(crate) struct IndexedRows {
    plan: ExactPlan,
    /// The filters still to check on the rows.
    pub(crate) left: Vec<Expr>,
}

struct ExactPlan {
    check: ExactCheck,
    survivors: Vec<Arc<SuperfileEntry>>,
    locations: PlanLocations,
    /// The one instant every file's deletes are read at.
    now: Instant,
    /// The first survivors' readers, opened while the term index was read, by superfile; the
    /// rest are opened as they are reached.
    opened: HashMap<Uuid, Arc<SuperfileReader>>,
}

impl ExactPlan {
    /// Whether `superfile` may hold rows of the selection, by the term index's counts of its
    /// whole terms there: `false` only when they bound its rows at none.
    fn may_select(&self, superfile: Uuid) -> bool {
        let df = |column: &str, term: &str| self.locations.get(column)?.held(superfile)?.df(term);
        rows_bound(&self.check.filter, &df) != Some(0)
    }
}

/// A `WHERE`'s conjuncts as the scan reads them (see
/// [`SupertableProvider::exact_selection`]).
struct ExactSelection {
    /// The conjuncts answered exactly; `None` when there are none.
    check: Option<ExactCheck>,
    /// The conjuncts the index only bounds.
    bounded: Vec<Expr>,
    /// Whether every exact conjunct is answered whole (none is a phrase read as
    /// its words on a column without positions).
    every_exact: bool,
}

/// A scan's conjuncts the index answers or narrows ([`SupertableProvider::exact_filter`]),
/// compiled once per scan together with the check their doubtful rows get.
/// One superfile's documents an exact selection holds: those its index proves, in the space they
/// were found in, and those checked against their text, which are rows. The two are disjoint (a
/// doubtful document is never proven), so the selection's count is the sum of theirs.
#[derive(Debug)]
struct Selected {
    space: SetSpace,
    proven: RoaringBitmap,
    checked: RoaringBitmap,
}

impl Selected {
    /// A selection of rows.
    fn rows(rows: RoaringBitmap) -> Self {
        Self::proven(SetSpace::Rows, rows)
    }

    /// A selection the index proves whole, in `space`.
    fn proven(space: SetSpace, proven: RoaringBitmap) -> Self {
        Self {
            space,
            proven,
            checked: RoaringBitmap::new(),
        }
    }

    /// How many documents the selection holds.
    fn len(&self) -> u64 {
        match self.space {
            SetSpace::Rows => self.proven.union_len(&self.checked),
            SetSpace::BlobIds => self.proven.len() + self.checked.len(),
        }
    }

    /// The selection as rows; only a selection made in rows is.
    fn into_rows(self) -> RoaringBitmap {
        debug_assert_eq!(
            self.space,
            SetSpace::Rows,
            "a blob-id selection used as rows"
        );
        self.proven | self.checked
    }
}

/// Add to `out`, by column, the whole terms `filter` looks up: its whole-term leaves' values and
/// its texts' tokens, each once.
fn whole_terms_of(filter: &ExactFilter, out: &mut Vec<(String, Vec<String>)>) {
    // Grouped by column first, so a long `IN` list or `OR` of texts is one batch, not one call a
    // value. A text with no token, a fuzzy word alone, still names its column.
    let mut by_column: Vec<(&str, Vec<String>)> = Vec::new();
    for leaf in filter.leaves().into_iter().filter(|leaf| leaf.whole()) {
        list_of(&mut by_column, &leaf.column).push(leaf.needle.clone());
    }
    for text in filter.texts() {
        list_of(&mut by_column, &text.column).extend(text.query.tokens().iter().cloned());
    }
    for (column, terms) in by_column {
        add_terms(out, column, terms);
    }
}

/// `column`'s list in `lists`, added empty at the end when it has none.
fn list_of<'l, 'c, K: AsRef<str> + From<&'c str>>(
    lists: &'l mut Vec<(K, Vec<String>)>,
    column: &'c str,
) -> &'l mut Vec<String> {
    let at = match lists.iter().position(|(seen, _)| seen.as_ref() == column) {
        Some(at) => at,
        None => {
            lists.push((K::from(column), Vec::new()));
            lists.len() - 1
        }
    };
    &mut lists[at].1
}

/// Add `terms` to `column`'s list in `out`, each once. Builds a set of the list on each call, so
/// pass a column's terms in one call, not one call a term.
fn add_terms(
    out: &mut Vec<(String, Vec<String>)>,
    column: &str,
    terms: impl IntoIterator<Item = String>,
) {
    let list = list_of(out, column);
    let mut seen: HashSet<String> = list.iter().cloned().collect();
    for term in terms {
        if seen.insert(term.clone()) {
            list.push(term);
        }
    }
}

struct ExactCheck {
    /// The conjunction as the dictionary answers it: an `AND` of the
    /// conjuncts.
    filter: ExactFilter,
    /// The conjuncts the range index answers, beside the dictionary's:
    /// each an interval of keys on a range-indexed column.
    ranges: Vec<(FieldId, DataType, u64, u64)>,
    /// The conjunction, bound to the columns it reads.
    predicate: BoundPredicate,
    /// Those columns' names, in the bound schema's order.
    columns: Vec<String>,
    /// The bound schema: the table's types for those columns, which a
    /// superfile's rows are adapted to before the check.
    schema: SchemaRef,
}

impl ExactCheck {
    /// `None` when there is no exact conjunct. `filters` and `conjuncts`
    /// pair up: each filter is the expression its conjunct came from.
    fn compile(
        filters: &[Expr],
        conjuncts: Vec<ExactFilter>,
        ranges: Vec<(FieldId, DataType, u64, u64)>,
        schema: &SchemaRef,
    ) -> DfResult<Option<Self>> {
        if conjuncts.is_empty() {
            return Ok(None);
        }
        // An exact conjunct reads one column of this table, so the
        // compile can only fail on a bug; fail the scan rather than drop a
        // filter DataFusion no longer applies.
        let pushed = PushedPredicate::compile(filters, schema).ok_or_else(|| {
            DataFusionError::Internal("an exact filter does not compile over its table".into())
        })?;
        let bound_schema = Arc::new(
            schema
                .project(pushed.columns())
                .map_err(QueryError::internal)?,
        );
        let predicate = pushed.bind(&bound_schema).map_err(QueryError::internal)?;
        let columns = bound_schema
            .fields()
            .iter()
            .map(|field| field.name().clone())
            .collect();
        // Conjuncts on one column are one interval (`ts >= a AND ts < b`):
        // each alone is half the key space, read whole from the index.
        let mut merged: Vec<(FieldId, DataType, u64, u64)> = Vec::new();
        for (field, data_type, lo, hi) in ranges {
            match merged.iter_mut().find(|(f, _, _, _)| *f == field) {
                Some((_, _, l, h)) => {
                    *l = (*l).max(lo);
                    *h = (*h).min(hi);
                }
                None => merged.push((field, data_type, lo, hi)),
            }
        }
        Ok(Some(Self {
            filter: ExactFilter::And(conjuncts),
            ranges: merged,
            predicate,
            columns,
            schema: bound_schema,
        }))
    }

    /// Flag leaves under this conjunction's NOT conjuncts, each with its
    /// column: the flags whose NULLs could make the NOT NULL (see
    /// [`negation_covered`]).
    fn negated_flags(&self) -> Vec<(&ExactContains, FieldId)> {
        let ExactFilter::And(conjuncts) = &self.filter else {
            return Vec::new();
        };
        conjuncts
            .iter()
            .filter_map(|conjunct| match conjunct {
                ExactFilter::Not(negated) => Some(negated.leaves()),
                _ => None,
            })
            .flatten()
            .filter_map(|leaf| Some((leaf, leaf.flag?)))
            .collect()
    }

    /// This check without its `NOT` conjuncts, still checking rows against the whole predicate;
    /// `None` when it has none.
    fn without_negations(&self) -> Option<Self> {
        let ExactFilter::And(conjuncts) = &self.filter else {
            return None;
        };
        if !conjuncts.iter().any(|c| matches!(c, ExactFilter::Not(_))) {
            return None;
        }
        Some(Self {
            filter: ExactFilter::And(
                conjuncts
                    .iter()
                    .filter(|c| !matches!(c, ExactFilter::Not(_)))
                    .cloned()
                    .collect(),
            ),
            ranges: self.ranges.clone(),
            predicate: self.predicate.clone(),
            columns: self.columns.clone(),
            schema: Arc::clone(&self.schema),
        })
    }

    /// The whole terms under its `NOT` conjuncts, as `(column, term)`.
    fn negated_terms(&self) -> HashSet<(&str, &str)> {
        let ExactFilter::And(conjuncts) = &self.filter else {
            return HashSet::new();
        };
        conjuncts
            .iter()
            .filter_map(|c| match c {
                ExactFilter::Not(negated) => Some(negated.leaves()),
                _ => None,
            })
            .flatten()
            .filter(|leaf| leaf.whole())
            .map(|leaf| (leaf.column.as_str(), leaf.needle.as_str()))
            .collect()
    }

    /// At most how many rows of one file its positive conjuncts (those not under a `NOT`) hold,
    /// by `df`, a whole term's document count in that file; `None` when no positive conjunct is
    /// bounded by those counts, or there is no `NOT`.
    fn positive_bound(&self, df: &dyn Fn(&str, &str) -> Option<u64>) -> Option<u64> {
        let ExactFilter::And(conjuncts) = &self.filter else {
            return None;
        };
        if !conjuncts.iter().any(|c| matches!(c, ExactFilter::Not(_))) {
            return None;
        }
        conjuncts
            .iter()
            .filter(|c| !matches!(c, ExactFilter::Not(_)))
            .filter_map(|c| rows_bound(c, df))
            .min()
    }

    /// The one whole-term leaf of a check that is that leaf alone, with no range conjunct
    /// beside it; `None` for any other shape.
    fn lone_whole_term(&self) -> Option<&ExactContains> {
        if !self.ranges.is_empty() {
            return None;
        }
        match self.whole_or_leaves()?.as_slice() {
            [leaf] => Some(*leaf),
            _ => None,
        }
    }

    /// The whole-term leaves of a conjunction that is one `OR` of them (or
    /// a single one), in order; `None` for any other shape.
    fn whole_or_leaves(&self) -> Option<Vec<&ExactContains>> {
        let ExactFilter::And(conjuncts) = &self.filter else {
            return None;
        };
        let [only] = conjuncts.as_slice() else {
            return None;
        };
        let leaves = match only {
            ExactFilter::Contains(leaf) => vec![leaf],
            ExactFilter::Or(children) => children
                .iter()
                .map(|child| match child {
                    ExactFilter::Contains(leaf) => Some(leaf),
                    _ => None,
                })
                .collect::<Option<Vec<_>>>()?,
            ExactFilter::And(_) | ExactFilter::Text(_) | ExactFilter::Not(_) => return None,
        };
        leaves.iter().all(|leaf| leaf.whole()).then_some(leaves)
    }

    /// Each column's distinct whole-term needles (a `text_match`'s tokens),
    /// for the term index to locate before the scan.
    fn whole_terms(&self) -> Vec<(String, Vec<String>)> {
        let mut out: Vec<(String, Vec<String>)> = Vec::new();
        whole_terms_of(&self.filter, &mut out);
        out
    }

    /// The conjunction's texts' phrases, each with its column and its members: the terms whose
    /// positions a superfile reads to check it.
    fn phrase_terms(&self) -> Vec<(String, Vec<String>)> {
        self.filter
            .texts()
            .into_iter()
            .flat_map(|text| {
                text.query
                    .phrases
                    .iter()
                    .map(|phrase| (text.column.clone(), phrase.terms.clone()))
            })
            .collect()
    }

    /// Of `rows` in `reader`'s superfile, the ones the conjunction holds
    /// for, read from their stored text `batch_size` rows at a time. The
    /// ids are drawn from `rows` one batch at a time, never copied out
    /// whole. Each column is read by its field id, so a superfile written
    /// before a rename gives the column the name now refers to.
    async fn rows_holding(
        &self,
        manifest: &ManifestSnapshot,
        reader: &Arc<SuperfileReader>,
        rows: &RoaringBitmap,
        batch_size: usize,
    ) -> DfResult<RoaringBitmap> {
        let names: Vec<&str> = self.columns.iter().map(String::as_str).collect();
        let mut ids = rows.iter();
        let mut kept = RoaringBitmap::new();
        loop {
            let chunk: Vec<u32> = ids.by_ref().take(batch_size.max(1)).collect();
            if chunk.is_empty() {
                break;
            }
            let batch =
                take_file_columns(manifest, reader, chunk.clone(), &names, &self.schema, &None)
                    .await?;
            if batch.num_rows() != chunk.len() {
                return Err(DataFusionError::Internal(format!(
                    "read {} rows to check {} against their text",
                    batch.num_rows(),
                    chunk.len()
                )));
            }
            let mask = self.predicate.mask(&batch)?;
            kept.extend(
                chunk
                    .iter()
                    .zip(mask.iter())
                    .filter(|&(_, holds)| holds == Some(true))
                    .map(|(&row, _)| row),
            );
        }
        Ok(kept)
    }
}

/// Whether walking a column's whole dictionary (`terms` distinct terms) is
/// worth it against scanning its `bytes` of stored text — see
/// [`LIKE_WALK_MIN_BYTES_PER_TERM`]. A missing term count (0) passes.
fn full_walk_pays(terms: u64, bytes: u64) -> bool {
    terms == 0 || bytes / terms >= LIKE_WALK_MIN_BYTES_PER_TERM
}

/// Footers of the files this table's scans have opened, by path.
pub(crate) type ScanFooters = LazyMap<ObjPath, Arc<ScanFooter>>;

/// A file's Parquet footer, and how many bytes each column takes in it.
#[derive(Debug)]
pub(crate) struct ScanFooter {
    meta: Arc<ParquetMetaData>,
    /// Added up once per file and kept on its reader, so planning a query doesn't have to.
    columns: Arc<HashMap<String, ColumnShape>>,
}

impl ScanFooter {
    fn new(meta: Arc<ParquetMetaData>, columns: Arc<HashMap<String, ColumnShape>>) -> Self {
        Self { meta, columns }
    }

    /// Bytes of `column` in this file before compression, or `None` if the file doesn't have it.
    pub(crate) fn column_bytes(&self, column: &str) -> Option<u64> {
        self.columns.get(column).map(|shape| shape.bytes)
    }

    /// An estimate of the most `columns` take decoded in one row group: the sum of each one's
    /// largest, which is at least that.
    pub(crate) fn largest_row_group_bytes(&self, columns: &[&str]) -> u64 {
        columns
            .iter()
            .filter_map(|column| self.columns.get(*column))
            .map(|shape| shape.largest_row_group_bytes)
            .sum()
    }
}

/// Extract a UTF-8 string literal from a scalar value, if it is one.
/// Used to tokenize an equality literal for FTS-bloom pruning.
fn scalar_as_str(v: &ScalarValue) -> Option<&str> {
    match v {
        ScalarValue::Utf8(Some(s)) | ScalarValue::LargeUtf8(Some(s)) => Some(s.as_str()),
        _ => None,
    }
}

#[async_trait]
impl TableProvider for SupertableProvider {
    fn schema(&self) -> SchemaRef {
        Arc::clone(&self.schema)
    }

    fn table_type(&self) -> TableType {
        TableType::Base
    }

    /// Report a filter the term dictionary answers exactly
    /// ([`Self::exact_filter`]: `col ILIKE '%word%'` or `lower(col) LIKE
    /// '%word%'` on a `standard` FTS column) as `Exact`, and every other as `Inexact`.
    ///
    /// An `Inexact` filter is handed to [`scan`] (for the superfile skip
    /// and the index bound) **and** kept in a `FilterExec` above it, so
    /// correctness never depends on our conservative pruning. The
    /// `FilterExec` also does the candidate-superset verification in the
    /// same scan pass as the projection (one decode), which a
    /// self-verifying `exact_match` candidate would split into an extra
    /// pass — measured slower.
    ///
    /// An `Exact` filter gets no `FilterExec`: the scan's access plan
    /// selects exactly its rows, so its column is never decoded for it —
    /// a `COUNT(*)` reads no text at all. Returning `Unsupported` (the
    /// default) would withhold the filters from [`scan`] entirely,
    /// disabling superfile + row-group skip.
    fn supports_filters_pushdown(
        &self,
        filters: &[&Expr],
    ) -> DfResult<Vec<TableProviderFilterPushDown>> {
        // A counting scan applies its range exactly (`range_count_exec`).
        if self.count_range.is_some() {
            return Ok(vec![TableProviderFilterPushDown::Exact; filters.len()]);
        }
        let fts_cols = self.fts_cols_set();
        let text: Vec<Option<bool>> = self
            .exact_conjuncts(filters.iter().copied(), &fts_cols)
            .into_iter()
            .map(|conjunct| conjunct.map(|(_, exact)| exact))
            .collect();
        let ranges = self.exact_ranges(filters.iter().copied(), text.iter().any(Option::is_some));
        Ok(text
            .iter()
            .zip(ranges)
            .zip(filters)
            .map(|((&text, range), filter)| {
                // A conjunct every row of the table holds needs no check above the scan: what
                // the scan does with it, a bound its statistics answer, keeps every row.
                match text == Some(true)
                    || (text.is_none() && range.is_some())
                    || self.holds_for_every_row(filter)
                {
                    true => TableProviderFilterPushDown::Exact,
                    false => TableProviderFilterPushDown::Inexact,
                }
            })
            .collect())
    }

    /// Whole-table statistics from a complete resident manifest view (no I/O)
    /// — feeds logical planning; the physical fold reads the scan node's
    /// statistics, attached in [`scan`](Self::scan). The row count and the
    /// id column's range only: the planner asks before any column is
    /// chosen, and the scan node carries the projected columns' statistics.
    fn statistics(&self) -> Option<Statistics> {
        // A persisted table often has already hydrated every part at open.
        // Expose exact stats in that case so DataFusion can fold unfiltered
        // COUNT before it invokes `scan`. A genuinely lazy partial view
        // still returns `None`; claiming whole-table stats there would
        // silently under-count.
        let id_column = self.manifest.options.id_column.as_str();
        self.manifest
            .complete_flat_superfiles()
            .map(|entries| self.statistics_for(entries, &|name| name == id_column, None))
    }

    async fn scan(
        &self,
        state: &dyn Session,
        projection: Option<&[usize]>,
        filters: &[Expr],
        limit: Option<usize>,
    ) -> DfResult<Arc<dyn ExecutionPlan>> {
        // Fuzzy words first, those of the filters and those the statement's
        // other `text_match` calls on this table asked for: a row check of any
        // of them reads the terms expanded here.
        self.prepare_fuzzies(filters).await?;
        // A plain `LIMIT k` (no filter, sort or count) reads only the first files holding `k` live
        // rows, with deletes read once so the rows it counts live are the rows the scan returns.
        let bare_limit = limit.is_some()
            && filters.is_empty()
            && self.top_k.is_none()
            && self.count_range.is_none()
            && self.read_rows.is_none();
        // A top-k scan reads its deletes once too, so the rows it walked are checked against them.
        if (bare_limit || self.top_k.is_some()) && self.tombstones_read.is_none() {
            // The same provider with deletes read once, keeping this scan's store registration.
            let once = Self {
                tombstones_read: Some(Arc::default()),
                ..self.sibling_in_place()
            };
            return once.scan(state, projection, filters, limit).await;
        }
        // The catalog opens a table without statistics only for a statement it finds uses none
        // (`uses_statistics`). A filter it missed reads them here first: slower, never wrong.
        if !filters.is_empty() && !self.manifest.statistics_loaded() {
            debug!("a filtered scan read the statistics its table was opened without");
            let manifest = self
                .manifest
                .with_statistics()
                .await
                .map_err(|e| DataFusionError::External(Box::new(e)))?;
            if !manifest.statistics_loaded() {
                return Err(DataFusionError::Internal(
                    "reading a table's statistics left it without them".to_owned(),
                ));
            }
            return self
                .with_manifest(manifest)
                .scan(state, projection, filters, limit)
                .await;
        }
        // The conjuncts a walk would answer over a column the scan decodes for every row anyway
        // are checked over the decoded rows, above a scan of the rest (see `decoded_conjuncts`).
        if let Some(DecodedConjuncts {
            walked,
            moved,
            read,
        }) = self.decoded_conjuncts(projection, filters, limit)
        {
            // The scan keeps every conjunct but the walked ones: those that moved with them are
            // bounds there (a range or keyword value still prunes files) and exact above it.
            let rest: Vec<Expr> = filters
                .iter()
                .enumerate()
                .filter(|(at, _)| !walked.contains(at))
                .map(|(_, filter)| filter.clone())
                .collect();
            let widened: Option<Vec<usize>> =
                projection.map(|indices| indices.iter().chain(&read).copied().collect());
            // Under a top-k the scan below reads every row the rest keeps: its rows are not yet
            // the pattern's, so a top-k of them would rank the wrong ones. The sort above ranks.
            let below = Self {
                top_k: None,
                ranked: false,
                ..self.sibling()
            };
            let scanned = below.scan(state, widened.as_deref(), &rest, None).await?;
            let predicate = moved
                .iter()
                .map(|&at| filters[at].clone())
                .reduce(Expr::and)
                .map(unqualified)
                .transpose()?
                .unwrap_or_else(|| Expr::Literal(ScalarValue::Boolean(Some(true)), None));
            let df_schema = DFSchema::try_from(scanned.schema())?;
            let predicate = create_physical_expr(
                &predicate,
                &df_schema,
                state.execution_props(),
                &PhysicalPlanningContext::default(),
            )?;
            let filtered: Arc<dyn ExecutionPlan> =
                Arc::new(FilterExec::try_new(predicate, scanned)?);
            if read.is_empty() {
                return Ok(filtered);
            }
            // The columns read for the check alone are the last; the scan returns the rest.
            let returned = projection.map_or(0, <[usize]>::len);
            let schema = filtered.schema();
            let kept: Vec<ProjectionExpr> = schema
                .fields()
                .iter()
                .take(returned)
                .enumerate()
                .map(|(at, field)| {
                    ProjectionExpr::new(
                        Arc::new(PhysicalColumn::new(field.name(), at)),
                        field.name(),
                    )
                })
                .collect();
            return Ok(Arc::new(ProjectionExec::try_new(kept, filtered)?));
        }
        // A scan reading no column, every conjunct of which the index answers, is a count of its
        // selection: read from the index, with no Parquet open and no page index.
        if projection.is_some_and(|indices| indices.is_empty())
            && limit.is_none()
            && self.top_k.is_none()
            && self.read_rows.is_none()
            && self.count_range.is_none()
            && self.answers_exactly(filters)
        {
            let total = self
                .exact_count(filters, state.config().batch_size())
                .await?;
            return columnless_rows(total, state.config().batch_size());
        }
        // Superfile selection via the shared two-tier prune (the same
        // path FTS search uses); see `select_survivors`. Survivors go to
        // DataFusion. The span carries both counts, so a trace shows how
        // much of the snapshot the statistics kept this query away from.
        let select_span = detail_span!(
            "scan.select_superfiles",
            manifest_superfiles = self.manifest.superfiles.len(),
            survivors = tracing::field::Empty,
        );

        let judges_words =
            self.top_k.is_none() && self.count_range.is_none() && self.read_rows.is_none();
        // Conjuncts left to the scan before the index routes them: those that most files may hold
        // a value of, so that routing them would rule out less than it costs.
        let mut lists_left_to_scan = match self.manifest.complete_flat_superfiles() {
            Some(files) if judges_words => {
                let most = files.len().div_ceil(2);
                self.slower_to_match_than_scan(projection, filters, files, most, false)
                    .await?
            }
            _ => Vec::new(),
        };
        // One the index answers exactly has no check above the scan.
        if !lists_left_to_scan.is_empty() {
            let exact = self.exact_conjuncts(filters, &self.fts_cols_set());
            lists_left_to_scan.retain(|&at| exact[at].is_none());
        }
        let survivor_entries = match &self.read_rows {
            Some((entry, _)) => vec![Arc::clone(entry)],
            None => {
                let (unrouted, routed): (Vec<_>, Vec<_>) = filters
                    .iter()
                    .enumerate()
                    .partition(|(at, _)| lists_left_to_scan.contains(at));
                let strip = |part: Vec<(usize, &Expr)>| -> Vec<Expr> {
                    part.into_iter().map(|(_, filter)| filter.clone()).collect()
                };
                self.survivors_of(&self.schema, &strip(routed), &strip(unrouted))
                    .instrument(select_span.clone())
                    .await?
            }
        };
        select_span.record("survivors", survivor_entries.len());
        trace::end(select_span);

        // One `Instant::now()` for the whole scan so every per-superfile
        // tombstone lookup shares the same `SidecarCache` TTL
        // reference.
        let now = Instant::now();

        let survivor_entries = match limit {
            Some(limit) if bare_limit => self.first_holding(survivor_entries, limit, now).await?,
            _ => survivor_entries,
        };

        // A scan feeding `ORDER BY column LIMIT k` opens only the files holding the rows each range
        // index puts first, or the rows the walk finds (see `top_k_rows`). No file, no walk.
        // The selected rows a top-k worked out for files before leaving the rows to the scan.
        let mut worked_rows: HashMap<Uuid, RoaringBitmap> = HashMap::new();
        let (top_k_rows, walk_note) = match &self.top_k {
            Some(hint) if !survivor_entries.is_empty() => {
                self.prefetch_tombstones(&survivor_entries, now).await;
                match &hint.walk {
                    Some(predicates) => {
                        match self
                            .walked_rows(&survivor_entries, predicates, hint, now)
                            .await?
                        {
                            Ok(rows) => (Some(rows), Some(Arc::from("top-k walk: answered"))),
                            Err(cause) => match self
                                .selected_top_k_rows(
                                    survivor_entries.clone(),
                                    filters,
                                    hint,
                                    now,
                                    state.config().batch_size(),
                                )
                                .await
                                .map(|(answer, read)| {
                                    worked_rows = read;
                                    answer
                                })? {
                                Some(rows) => (
                                    Some(rows),
                                    Some(Arc::from("top-k walk: answered from the selection")),
                                ),
                                None => {
                                    let note = format!("top-k walk: fell back, {}", cause.reason());
                                    (None, Some(Arc::<str>::from(note)))
                                }
                            },
                        }
                    }
                    None => (
                        self.top_k_rows(&survivor_entries, filters, now).await?,
                        None,
                    ),
                }
            }
            _ => (None, None),
        };
        #[cfg(test)]
        walk_probe::scan_handed(&self.manifest.superfiles, top_k_rows.as_ref());
        let survivor_entries = match &top_k_rows {
            Some(rows) => survivor_entries
                .into_iter()
                .filter(|entry| rows.get(&entry.superfile_id).is_some_and(|r| !r.is_empty()))
                .collect(),
            None => survivor_entries,
        };

        // Nothing survived (empty table, or every superfile pruned):
        // a schema-correct empty scan. EmptyExec yields one
        // partition / zero rows, so `COUNT(*)` is 0 and `SELECT *`
        // returns the right empty shape. The projection must be
        // honored here too — `COUNT(*)` projects zero columns, and
        // DataFusion checks the physical schema against the logical
        // one.
        if survivor_entries.is_empty() {
            return self.empty_scan(projection);
        }
        // A top-k that handed the scan a page's rows has them read at once.
        if let Some(rows) = &top_k_rows
            && let Some(taken) = self
                .handed_rows_exec(projection, &survivor_entries, rows, walk_note.clone())
                .await?
        {
            return Ok(taken);
        }

        // Every surviving superfile's tombstones, before the per-superfile
        // sweep below.
        self.prefetch_tombstones(&survivor_entries, now).await;

        // The projected columns' statistics, read and decoded off the
        // runtime and kept while memory allows, before the scan node's
        // statistics read them in place below a part at a time. Nothing is
        // held: past the group line the reads below decode as they go. No
        // projection reads every column.
        let statistics_columns: Vec<FieldId> = match projection {
            Some(indices) => indices
                .iter()
                .filter_map(|i| self.schema.fields().get(*i))
                .filter_map(|field| self.manifest.field_id(field.name()))
                .collect(),
            None => self
                .schema
                .fields()
                .iter()
                .filter_map(|field| self.manifest.field_id(field.name()))
                .collect(),
        };
        warm_section_groups(&survivor_entries, &statistics_columns).await;

        // A counting scan reads no row where a range index counts it (see
        // `range_count_exec`).
        if let Some(range) = &self.count_range {
            return self
                .range_count_exec(state, &survivor_entries, range, filters, now)
                .await;
        }

        // Split the conjuncts into the ones the dictionary answers exactly
        // (reported `Exact`: DataFusion applies them nowhere else) and the
        // ones the index only bounds.
        self.prepare_fuzzies(filters).await?;
        let ExactSelection {
            check: exact_check,
            bounded: mut bounded_filters,
            every_exact,
        } = self.exact_selection(filters)?;
        let exact_check = exact_check.as_ref();
        // With every conjunct answered exactly, DataFusion keeps no filter
        // above the scan, so its LIMIT is the scan's: any `limit` live rows
        // of the selection answer it. Each superfile then selects at most
        // that many, and a wide column is decoded for those rows alone
        // rather than for every row the conjuncts keep.
        let exact_limit = match (exact_check, limit) {
            (Some(_), Some(limit)) if bounded_filters.is_empty() && every_exact => {
                Some(limit as u64)
            }
            _ => None,
        };
        // After the limit is judged: a conjunct left to the scan is still checked above it.
        bounded_filters
            .retain(|filter| !lists_left_to_scan.iter().any(|&at| filters[at] == *filter));
        if judges_words {
            let slower = self
                .slower_to_match_than_scan(projection, &bounded_filters, &survivor_entries, 0, true)
                .await?;
            let mut at = 0..;
            bounded_filters.retain(|_| !at.next().is_some_and(|at| slower.contains(&at)));
        }
        let batch_size = state.config().batch_size();

        // Pass 1 — build the index candidate plan once for this scan. It
        // lowers the FTS-resolvable part of the bounded conjuncts to a
        // boolean tree over `token_match`; evaluated per superfile below
        // it yields a candidate row-id superset (or `Unbounded` = scan
        // the superfile). See `crate::supertable::query::candidate`.
        let range_cols = self.manifest.table_schema().range_column_types();
        let candidate_plan = Arc::new(self.candidate_plan(&bounded_filters));
        // A `LIKE` leaf is bound to each superfile's dictionary once, up
        // front, so the estimate and the evaluation below share one walk.
        let needs_expansion = candidate_plan.has_like();
        // The term index's locations for the predicate's terms: each
        // superfile then resolves them from its postings, not its dictionary.
        let plan_locations =
            Arc::new(plan_locations_for(&self.manifest, &candidate_plan, &survivor_entries).await?);
        let plan_locations = &plan_locations;
        let branches = Arc::new(BranchesByWord::new(&candidate_plan, plan_locations));
        let branches = &branches;
        // The same for the exact conjuncts' whole terms (`text_match`): each
        // superfile then reads a term's postings from where the index says
        // they are, rather than through its dictionary.
        let exact_locations = match exact_check {
            Some(check) => {
                self.located_terms(
                    check.whole_terms(),
                    &check.phrase_terms(),
                    &survivor_entries,
                )
                .await?
            }
            None => PlanLocations::new(),
        };
        let exact_locations = &exact_locations;
        // Under a plain `LIMIT` the exact conjuncts carry, any `limit` live rows
        // of the selection answer it: only the first files whose exact rows
        // reach it are scanned, and their rows are worked out once, here. A
        // walk of every file's dictionary (a word pattern's) or a read of every
        // file's postings otherwise runs ahead of a scan the first file ends.
        let (survivor_entries, limit_rows) = match (exact_check, exact_limit) {
            (Some(check), Some(limit))
                if top_k_rows.is_none()
                    && self.read_rows.is_none()
                    && matches!(*candidate_plan, CandidatePlan::Unbounded) =>
            {
                self.first_exact_holding(
                    survivor_entries,
                    check,
                    exact_locations,
                    limit,
                    now,
                    batch_size,
                )
                .await?
            }
            _ => (survivor_entries, HashMap::new()),
        };
        // A `LIMIT` whose selection no file holds a live row of scans nothing.
        if survivor_entries.is_empty() {
            return self.empty_scan(projection);
        }
        // Rows a top-k that left them to the scan already worked out are taken as they are.
        let mut limit_rows = limit_rows;
        if top_k_rows.is_none() {
            for (id, rows) in worked_rows {
                limit_rows.entry(id).or_insert(rows);
            }
        }
        let limit_rows = &limit_rows;

        // Open every survivor, at most `superfiles_in_flight` at once, so a
        // scan over thousands of files does not hold thousands of opens'
        // requests and buffers together; `prepared_scan_file` says which
        // opens get a task of their own. This is the part of a scan that
        // pays for a cache miss, and the span says how many files each tier
        // served, so a cold scan is legible from one line.
        //
        // A plain scan stops opening files here once the metadata it holds fills its planning
        // share, and its scan opens the rest as it reaches them (see `DeferredOpens`). On a table
        // of tens of thousands of files, holding every footer to the statement end is more than
        // the process has. Plain means planning needs no reader from the files it leaves: no
        // index lookup, dictionary walk, exact check, kept columns or range index, which work out
        // row selections and row group ends from every file's reader below. Of a file with deleted
        // rows it leaves, planning reads only its row group sizes, for the row selection that
        // skips them, and lets its reader go. The first file is always opened here: a scan under a
        // `LIMIT` or a top-k decides its row filter from the column sizes of the files planning
        // opened.
        let planning_share = (self.read_rows.is_none()
            && top_k_rows.is_none()
            && self.manifest.options.decoded_columns.is_none()
            && matches!(*candidate_plan, CandidatePlan::Unbounded)
            && exact_check.is_none()
            && range_cols.is_empty())
        .then(|| self.disk_cache.as_ref()?.heap_budget().planning_share())
        .flatten();
        // What the scan's statistics (below) read of each file, copied by the footer derives that
        // decode the file's groups in this call, so the statistics don't decode them again.
        let projected = self.projected_names(projection);
        let derived = self.derived_stats(self.statistics_budget(), projected.as_ref());
        let planned_bytes = &self.prepared_scan_files.planned_bytes;
        let in_flight = self.manifest.options.superfiles_in_flight;
        let open_span = tiered_span!(
            "scan.open_files",
            files = survivor_entries.len(),
            deferred = tracing::field::Empty,
        );
        // Opens running at once are not counted until each finishes, and files' metadata differ
        // in size, so a file that may be left to the scan is opened before planning decides to
        // hold it. Its metadata is then reserved until it is counted, and planning holds it only
        // if what it holds and has reserved before it is under the share, as it would opening one
        // file at a time; otherwise it is dropped unregistered, and the scan opens it again. The
        // first file is opened alone, so the others see what it holds.
        if planning_share.is_some()
            && let Some(first) = survivor_entries.first()
        {
            self.prepared_scan_file_with(Arc::clone(first), derived.clone())
                .instrument(open_span.clone())
                .await?;
        }
        // Superfiles answering exact conjuncts are bounded only by the files
        // in flight, as a count's are: their walks and unions run on the reader
        // pool, which bounds their CPU, and what they hold is charged to the
        // connection budget. Most of an exact check is waiting on the store
        // (the dictionary, then the postings), and a slot held across those
        // waits would leave the files past the pool's threads to wait a whole
        // round behind them.
        let reader_pool: &ThreadPool = &self.manifest.options.reader_pool;
        // A selection the exact conjuncts make alone (no other conjunct the
        // index bounds, no top-k, no rows named) needs only each file's
        // reader, which opens without a read when the manifest carries its
        // open batch. Its rows are read while the file's page index loads,
        // rather than after every file's has: a cold scan then waits once
        // for the two, not for one and then the other.
        let early_exact = exact_check.filter(|_| {
            top_k_rows.is_none()
                && self.read_rows.is_none()
                && matches!(*candidate_plan, CandidatePlan::Unbounded)
        });
        let early_exact_rows = |entry: Arc<SuperfileEntry>, reader: Arc<SuperfileReader>| async move {
            let Some(check) = early_exact else {
                return Ok(None);
            };
            if let Some(rows) = limit_rows.get(&entry.superfile_id) {
                return Ok(Some((rows.clone(), MatchWork::default())));
            }
            #[cfg(test)]
            walk_probe::exact_read(entry.superfile_id);
            let memos = exact_memos(
                reader.as_ref(),
                exact_locations,
                entry.superfile_id,
                check,
                pushdown_rows(reader.n_docs()),
            )
            .await;
            let tombstones = self.deleted_rows(entry.superfile_id, now)?;
            self.exact_rows(
                &reader,
                &entry,
                check,
                &memos,
                None,
                pushdown_rows(reader.n_docs()),
                &tombstones,
                batch_size,
                exact_limit,
                SetSpace::Rows,
            )
            .await
            .map(|(rows, work)| Some((rows.into_rows(), work)))
        };
        let early_exact_rows = &early_exact_rows;
        let derived = &derived;
        let reserved_bytes = &atomic::AtomicU64::new(0);
        let held_before = |pending: u64| planned_bytes.load(atomic::Ordering::Acquire) + pending;
        let opened: Vec<PlanningOpen> = try_join_bounded(
            survivor_entries
                .iter()
                .cloned()
                .enumerate()
                .map(|(place, entry)| async move {
                    let Some(share) = planning_share.filter(|_| place > 0) else {
                        if early_exact.is_none() {
                            return Ok(PlanningOpen::Held(
                                self.prepared_scan_file_with(entry, derived.clone()).await?,
                                None,
                            ));
                        }
                        // Opened once, before the two reads that share it: two
                        // opens at once would each fetch what the manifest does not
                        // carry of the file's open batch.
                        let reader = self.scan_reader(&entry).await?;
                        let (prepared, rows) = try_join!(
                            self.prepared_scan_file_with(Arc::clone(&entry), derived.clone()),
                            early_exact_rows(entry, reader),
                        )?;
                        return Ok(PlanningOpen::Held(prepared, rows));
                    };
                    if !self.left_to_scan(&entry) {
                        return Ok(PlanningOpen::Held(
                            self.prepared_scan_file_with(entry, derived.clone()).await?,
                            None,
                        ));
                    }
                    if held_before(reserved_bytes.load(atomic::Ordering::Acquire)) >= share {
                        return self.left_file(&entry, now).await;
                    }
                    let opened = self
                        .opened_scan_file(Arc::clone(&entry), derived.clone())
                        .await?;
                    let bytes = opened.metadata_bytes();
                    let pending = reserved_bytes.fetch_add(bytes, atomic::Ordering::AcqRel);
                    let prepared = match held_before(pending) < share {
                        true => Ok(PlanningOpen::Held(
                            self.planned_scan_file(&entry, opened).await,
                            None,
                        )),
                        false => self
                            .deleted_rows(entry.superfile_id, now)
                            .map(|tombstones| PlanningOpen::Left {
                                opened: Some(opened.tier),
                                deletes: (!tombstones.is_empty()).then(|| LeftDeletes {
                                    row_counts: Arc::clone(&opened.shape.row_counts),
                                    tombstones,
                                }),
                            }),
                    };
                    // Released before an error returns, so a failed read of deletes holds nothing.
                    reserved_bytes.fetch_sub(bytes, atomic::Ordering::AcqRel);
                    Ok::<_, DataFusionError>(prepared?)
                }),
            in_flight,
        )
        .instrument(open_span.clone())
        .await?;
        // The tally is a pass over the files; without the feature the span
        // is `none` and would drop the counts, so skip the pass too.
        if cfg!(feature = "detailed-tracing") {
            let tiers = OpenTierCounts::default();
            for open in &opened {
                match open {
                    PlanningOpen::Held(file, _) => tiers.add(file.tier),
                    PlanningOpen::Left {
                        opened: Some(tier), ..
                    } => tiers.add(*tier),
                    PlanningOpen::Left { opened: None, .. } => {}
                }
            }
            tiers.record_on(&open_span);
        }
        // In survivor order, `Some` when the scan opens the file, with what skips its deleted rows
        // when it has some. The passes below work on the files planning opened; the file list and
        // the statistics cover every survivor.
        let mut scan_opens: Vec<Option<Option<LeftDeletes>>> = Vec::with_capacity(opened.len());
        let mut prepared_files: Vec<Arc<PreparedScanFile>> = Vec::new();
        let mut early_rows: Vec<Option<EarlyRows>> = Vec::new();
        for open in opened {
            match open {
                PlanningOpen::Held(file, rows) => {
                    scan_opens.push(None);
                    prepared_files.push(file);
                    early_rows.push(rows);
                }
                PlanningOpen::Left { deletes, .. } => scan_opens.push(Some(deletes)),
            }
        }
        let deferred = scan_opens.len() - prepared_files.len();
        open_span.record("deferred", deferred);
        trace::end(open_span);
        let all_survivors = survivor_entries;
        let planned_survivors: Option<Vec<Arc<SuperfileEntry>>> = (deferred > 0).then(|| {
            all_survivors
                .iter()
                .zip(&scan_opens)
                .filter(|(_, scan_opens)| scan_opens.is_none())
                .map(|(entry, _)| Arc::clone(entry))
                .collect()
        });
        let survivor_entries = planned_survivors.as_ref().unwrap_or(&all_survivors);

        let top_k_rows = &top_k_rows;

        // Per-superfile scan inputs, resolved into PartitionedFiles once the
        // store is built (row-group counts are read from each superfile's
        // footer through the same byte source).
        struct SuperfileScan {
            prepared: Arc<PreparedScanFile>,
            candidates: Option<RoaringBitmap>,
            tombstones: Arc<RoaringBitmap>,
            /// The pushdown predicate's df probes, dictionary walks and
            /// posting walks on this superfile.
            predicate_work: MatchWork,
        }
        // The plan's CPU work runs on the reader pool behind a oneshot: a
        // `LIKE` leaf's expansion, and a resident superfile's whole match. A
        // lazy superfile's match stays on this task, where its reads wait on
        // the store and overlap.
        // Superfiles matching on the reader pool at once. More than its
        // threads would only queue there, ahead of other queries' work, and
        // each holds its postings and bitmaps, which the connection budget
        // does not see. A match holds its slot only while on the pool, never
        // across a read that waits.
        let match_slots = Semaphore::new(reader_pool.current_num_threads());
        let match_slots = &match_slots;

        // The columns the scan decodes, whose pages a selection may skip.
        let read_columns: Vec<&str> = match projection {
            Some(indices) => indices
                .iter()
                .filter_map(|i| self.schema.fields().get(*i))
                .map(|field| field.name().as_str())
                .collect(),
            None => self
                .schema
                .fields()
                .iter()
                .map(|field| field.name().as_str())
                .collect(),
        };
        let read_names: HashSet<&str> = read_columns.iter().copied().collect();
        // When each superfile's index is worth using. A range pays only by the pages it skips, so
        // it is also capped at the read columns' page count, with no floor. Dropping a
        // selection leaves an exact conjunct to walk its column's whole dictionary, so where that
        // walk does not pay, the plain floor keeps the selection.
        let exact_walk_pays = exact_check.is_none_or(|check| {
            check.filter.leaves().into_iter().all(|leaf| {
                let walks = leaf.kind == LeafKind::Contains || walks_every_term_of(leaf);
                !walks || self.dictionary_walk_pays(&leaf.column)
            })
        });
        let selection_gate = |plan: &CandidatePlan, prepared: &PreparedScanFile| {
            let n_docs = prepared.reader.n_docs();
            let index = match plan.only_ranges() {
                true => {
                    let fraction = (n_docs as f64 * PUSHDOWN_MAX_FRACTION) as u64;
                    prepared
                        .pages_per_column(&read_columns)
                        .map_or(fraction, |pages| pages.min(fraction))
                }
                false if !exact_walk_pays || matches!(plan, CandidatePlan::Unbounded) => {
                    pushdown_rows(n_docs)
                }
                false => selectable_rows(n_docs, || prepared.stored_bytes(&read_names)),
            };
            let density_cap = (n_docs as f64 * PUSHDOWN_MAX_DENSITY) as u64;
            SelectionGate { index, density_cap }
        };
        let selection_gate = &selection_gate;
        // Both passes below are the scan's predicate work. Opening files is in `scan.open_files`.
        let predicates_span = detail_span!("scan.index_predicates", files = survivor_entries.len());

        // Pass 1: each superfile's candidate rows. Resident ones go to the pool first, as a local
        // read never waits and here they'd run one by one. The rest resolve below. Results keep
        // survivor order, and the first error ends the scan.
        let resident: Vec<Option<Resolved>> = match top_k_rows {
            Some(_) => survivor_entries.iter().map(|_| None).collect(),
            None => {
                let files = survivor_entries
                    .iter()
                    .zip(&prepared_files)
                    .map(|(entry, prepared)| PoolFile {
                        reader: Arc::clone(&prepared.reader),
                        superfile: entry.superfile_id,
                        gate: selection_gate(&candidate_plan, prepared),
                    })
                    .collect();
                Arc::clone(&candidate_plan)
                    .resolve_resident_on_pool(
                        files,
                        Arc::clone(plan_locations),
                        Arc::clone(branches),
                        reader_pool,
                        match_slots,
                    )
                    .instrument(predicates_span.clone())
                    .await
                    .map_err(QueryError::from)?
            }
        };
        let superfiles: Vec<SuperfileScan> = try_join_bounded(
            // Owned entries: a closure over borrowed ones, held across an
            // await in this `async_trait` method, trips rustc's "`FnOnce` is
            // not general enough".
            survivor_entries
                .iter()
                .cloned()
                .zip(prepared_files)
                .zip(resident)
                .zip(early_rows)
                .map(|(((entry, prepared), resolved), early)| {
                    let candidate_plan = &candidate_plan;
                    async move {
                        // The exact rows the open pass read beside the page
                        // index: the selection whole, as below.
                        if let Some((rows, predicate_work)) = early {
                            let tombstones = self.deleted_rows(entry.superfile_id, now)?;
                            let candidates = exact_limit_rows(rows, &tombstones, exact_limit);
                            return Ok(SuperfileScan {
                                prepared,
                                candidates: Some(candidates),
                                tombstones,
                                predicate_work,
                            });
                        }
                        // Only the rows asked for, deleted or not: no index
                        // narrows them and no delete overlay drops any.
                        if let Some((_, rows)) = &self.read_rows {
                            return Ok(SuperfileScan {
                                prepared,
                                candidates: Some(rows.as_ref().clone()),
                                tombstones: Arc::new(RoaringBitmap::new()),
                                predicate_work: MatchWork::default(),
                            });
                        }
                        // Resolve candidate rows from the index. `None` => no
                        // usable bound, scan the superfile.
                        let mut predicate_work = MatchWork::default();
                        // Kept for expansion, the estimate and the match while the budget has
                        // room; dropped once the candidate rows are known.
                        let dict = Arc::new(QueryDict::with_budget(
                            &self.manifest.options.connection_memory_budget,
                        ));
                        let plan = match resolved.is_some() || branches.is_empty() {
                            true => Arc::clone(candidate_plan),
                            false => candidate_plan.for_superfile(
                                branches,
                                IndexedSuperfile {
                                    locations: plan_locations,
                                    superfile: entry.superfile_id,
                                },
                                selection_gate(candidate_plan, &prepared).turned_down_at(),
                            ),
                        };
                        let plan = if needs_expansion {
                            // A whole-dictionary walk pays only when the
                            // column's stored text is large next to its
                            // vocabulary; judged per column from the manifest's
                            // term count and the Parquet footer's column size,
                            // neither of which costs a read.
                            let footer = self
                                .scan_footers
                                .get(&prepared.path)
                                .map(|f| Arc::clone(f.value()));
                            let full_walk_pays = |column: &str| {
                                let terms = self
                                    .manifest
                                    .field_id(column)
                                    .and_then(|id| entry.fts_summary.get(&id))
                                    .map_or(0, |summary| summary.n_terms_distinct);
                                let bytes = footer
                                    .as_ref()
                                    .and_then(|f| f.column_bytes(column))
                                    .unwrap_or(0);
                                full_walk_pays(terms, bytes)
                            };
                            let (plan, expand_work) = plan
                                .expand(
                                    prepared.reader.as_ref(),
                                    &full_walk_pays,
                                    Some(reader_pool),
                                    &dict,
                                )
                                .await
                                .map_err(QueryError::from)?;
                            predicate_work.merge(expand_work);
                            Arc::new(plan)
                        } else {
                            plan
                        };
                        let candidates = if let Some(rows) = top_k_rows.as_ref() {
                            // A top-k scan reads only the rows the range
                            // index put first; a superfile none of them is in
                            // reads nothing.
                            Some(rows.get(&entry.superfile_id).cloned().unwrap_or_default())
                        } else {
                            let resolved = match resolved {
                                Some(resolved) => resolved,
                                None => Arc::clone(&plan)
                                    .resolve(
                                        Arc::clone(&prepared.reader),
                                        entry.superfile_id,
                                        plan_locations,
                                        selection_gate(&plan, &prepared),
                                        Some((reader_pool, match_slots)),
                                        Arc::clone(&dict),
                                    )
                                    .await
                                    .map_err(QueryError::from)?,
                            };
                            predicate_work.merge(resolved.work);
                            resolved.rows
                        };
                        // Let go before the exact check, which reserves from the same budget.
                        drop(dict);

                        // This superfile's tombstoned rows (empty when no
                        // overlay); the batch prefetch above already resolved
                        // them, so this is a cache read.
                        let tombstones = self.deleted_rows(entry.superfile_id, now)?;

                        // The exact conjuncts' rows, within whatever the
                        // bounded ones kept. No selectivity gate sends them to
                        // a scan: DataFusion no longer checks these
                        // conjuncts, so the selection must be exactly their
                        // rows however many there are. A bounded selection
                        // within the gate is checked against its text instead
                        // of the dictionary (see `exact_rows`). Rows a top-k
                        // handed the scan hold every conjunct already: the walk
                        // checked them all, and the selection and the range
                        // index chose them among the rows the conjuncts hold.
                        let candidates = match exact_check {
                            Some(check) if top_k_rows.is_none() => {
                                #[cfg(test)]
                                walk_probe::exact_read(entry.superfile_id);
                                let memos = memos_from_plan_locations(
                                    prepared.reader.as_ref(),
                                    exact_locations,
                                    entry.superfile_id,
                                )
                                .await;
                                let (rows, exact_work) = self
                                    .exact_rows(
                                        &prepared.reader,
                                        &entry,
                                        check,
                                        &memos,
                                        candidates.as_ref(),
                                        pushdown_rows(prepared.reader.n_docs()),
                                        &tombstones,
                                        batch_size,
                                        exact_limit,
                                        SetSpace::Rows,
                                    )
                                    .await?;
                                let rows = rows.into_rows();
                                predicate_work.merge(exact_work);
                                Some(exact_limit_rows(rows, &tombstones, exact_limit))
                            }
                            _ => candidates,
                        };

                        Ok::<SuperfileScan, DataFusionError>(SuperfileScan {
                            prepared,
                            candidates,
                            tombstones,
                            predicate_work,
                        })
                    }
                }),
            in_flight,
        )
        .instrument(predicates_span)
        .await?;

        // The pushdown predicates' df probes, dictionary walks and posting
        // walks, flushed through the same collector that meters this
        // scan's pages — once the fan-out is in, so the tallies land in
        // manifest order whatever order the superfiles finished in.
        let stats = self.scan_store.op_stats();
        for seg in &superfiles {
            seg.predicate_work.add_to(stats.as_deref());
        }

        // The store DataFusion resolves the scan's URL to. Byte reads go
        // through the reader factory below, which uses this same store.
        let store: Arc<dyn OsObjectStore> = self.scan_store.clone();

        // Build each superfile's PartitionedFile + access plan. An access
        // plan exists only when the index bounded the rows or tombstones
        // must be skipped; a plain full scan needs no row-group map at
        // all. Row-group counts come from the footer metadata the
        // reader parsed at open — never re-read per query.
        let mut files: Vec<PartitionedFile> = Vec::with_capacity(all_survivors.len());
        let mut deferred_files: HashMap<ObjPath, Arc<SuperfileEntry>> = HashMap::new();
        // The live rows the scan hands on: a file's candidates where the index narrowed it, its
        // live rows elsewhere. The row count its statistics give the planner (see `scan_stats`).
        let mut emitted_rows: u64 = 0;
        // The rows of the files the scan reads whole, deleted rows included.
        let mut whole_rows: u64 = 0;
        let mut planned = superfiles.iter();
        for (entry, scan_opens) in all_survivors.iter().zip(&scan_opens) {
            // A file the scan opens is handed whole, sized from the manifest, with the row
            // selection that skips its deleted rows when it has some.
            if let Some(deletes) = scan_opens {
                let deleted = deletes
                    .as_ref()
                    .map_or(0, |deletes| deletes.tombstones.len());
                emitted_rows += entry.n_docs.saturating_sub(deleted);
                whole_rows += entry.n_docs;
                let Some(offsets) = entry.subsection_offsets.as_ref() else {
                    return Err(DataFusionError::Internal(
                        "a scan was left a file whose size the manifest does not record".into(),
                    ));
                };
                let path = ObjPath::from(entry.storage_path());
                let mut file = PartitionedFile::new(path.to_string(), offsets.total_size);
                if let Some(deletes) = deletes
                    && let Some(plan) =
                        build_access_plan(&deletes.row_counts, &None, &deletes.tombstones)
                {
                    file = file.with_extension(plan);
                }
                files.push(file);
                deferred_files.insert(path, Arc::clone(entry));
                continue;
            }
            let Some(seg) = planned.next() else {
                return Err(DataFusionError::Internal(
                    "a scan lost track of a file planning opened".into(),
                ));
            };
            let access_plan = if seg.candidates.is_some() || !seg.tombstones.is_empty() {
                build_access_plan(
                    seg.prepared.shape.row_counts.as_ref(),
                    &seg.candidates,
                    &seg.tombstones,
                )
            } else {
                None
            };
            emitted_rows += match &seg.candidates {
                Some(candidates) => candidates.len() - candidates.intersection_len(&seg.tombstones),
                None => {
                    whole_rows += entry.n_docs;
                    entry.n_docs.saturating_sub(seg.tombstones.len())
                }
            };
            // A range-indexed superfile's range is its row groups (see
            // `rows_end`); any other is handed whole.
            let path = seg.prepared.path.to_string();
            let mut file = match seg.prepared.shape.rows_end {
                Some(end) => {
                    PartitionedFile::new_with_range(path, seg.prepared.size, 0, end as i64)
                }
                None => PartitionedFile::new(path, seg.prepared.size),
            };
            file.arrow_schema = seg.prepared.arrow_schema();
            if let Some(plan) = access_plan {
                // DataFusion 54 keys file extensions by concrete type and reads
                // the access plan via `extensions.get::<ParquetAccessPlan>()`, so
                // attach it typed (the old `with_extensions(Arc<dyn Any>)` slot
                // would no longer be found, silently disabling row-group pruning).
                file = file.with_extension(plan);
            }
            files.push(file);
        }

        // Only push the LIMIT into the scan when there are no filters:
        // with an `Inexact` filter re-applied above, a scan-level limit
        // could stop before enough matching rows are produced, and an exact
        // filter's scan needs its row selections intact (see the meter
        // below). With no filters, DataFusion's own limit and a scan-level
        // limit agree.
        let effective_limit = if filters.is_empty() { limit } else { None };

        // Tier 2 - DataFusion's row-group and page pruning. How a `WHERE`
        // reaches the rows, per superfile:
        //
        //   exact predicates                  the rest
        //   (`title ILIKE '%rust%'`)          (`title = 'rust'`, `price > 5`)
        //          │                                  │
        //   provider picks exactly           index narrows the rows enough?
        //   their rows                         yes: only the candidate rows
        //          │                           no:  every row the statistics keep
        //          └──────────────┬───────────────────┘
        //                         ▼
        //               scan decodes those rows
        //                         ▼
        //               FilterExec checks the rest
        //               (exact ones are not checked again)
        //
        // No predicate is attached to the source. DataFusion hands it the
        // `FilterExec` predicate for statistics pruning, and as a row filter
        // only under a `LIMIT` (see `RowFilterUnderTopK`).
        let mut source = ParquetSource::new(Arc::clone(&self.schema));
        // Serve DataFusion's opener the index-complete footers the
        // readers already parsed — without this the opener re-reads +
        // re-parses every superfile's footer on every query (~half the
        // warm flat cost at 256 superfiles), and on predicated scans it
        // would fetch page-index bytes through the metered store for
        // lazily-opened readers (a cache-state-dependent priced counter).
        //
        // The factory also sends byte reads through read-ahead. The meter
        // hands it the scan's final filter when the scan runs.
        let read_ahead = Arc::new(ScanReadAhead::new(
            Arc::clone(&self.scan_store),
            Arc::clone(&self.manifest.options.connection_memory_budget),
            Arc::clone(&self.schema),
        ));
        // The statement end checks the files the scan opens too: planning always prepared the
        // first file, so the provider's prepared files are never empty when some are deferred.
        let deferred =
            (!deferred_files.is_empty()).then(|| Arc::new(self.deferred_opens(deferred_files)));
        source = source.with_parquet_file_reader_factory(Arc::new(ScanReaderFactory {
            read_ahead: Arc::clone(&read_ahead),
            footers: Arc::clone(&self.scan_footers),
            deferred,
        }));

        // ManifestSnapshot-derived statistics for the scan node. Exact only
        // when the scan emits exactly the survivor rows minus
        // tombstones — i.e. no filters (no index candidate bounding,
        // no FilterExec re-verification above). With filters, or rows a
        // top-k handed it, the scan emits fewer rows than the manifest
        // totals: the estimate is then the rows it hands on, so a join or
        // aggregate above sizes itself on what the index kept, not on the
        // whole table. Each column's distinct and null counts are capped at
        // those rows, as DataFusion's FilterExec caps them: with values spread
        // evenly, that stays within about 1.6x of the distinct values the kept
        // rows hold, for few common values and many rare ones alike. A
        // conjunct the index only bounds is checked again by the FilterExec
        // above, which applies its own default selectivity to this count, so
        // the plan's estimate can come out lower than the rows left.
        //
        // One exception: on a scan that reads every file whole, a lone filter
        // that [`Self::keyword_values_rows`] counts keeps its values' rows,
        // less the table's share of deleted rows, so the estimate is that
        // count: DataFusion's guess for a string equality (rows over distinct
        // values) is far off for a common value, and a join hashes the side it
        // believes smaller. The column is held to those values and no NULL, so
        // the filter above cuts nothing more for an equality, nor, through
        // `CountedValuesFilter`, for an `IN` or an `OR`. Every other column
        // keeps the share of its NULLs and the distinct values the kept rows
        // are expected to hold ([`distinct_among`]): capped at the rows, a
        // column of many values would look like a value per row and DataFusion
        // would cut a second conjunct on it to one row; scaled by the share,
        // the conjunct would cut too little. Two such filters, or a scan of
        // part of the table, keep the estimate above.
        let whole_table = self.manifest.complete_flat_superfiles().is_some()
            && whole_rows == self.manifest.n_docs_total();
        let counted = whole_table
            .then(|| {
                let mut counted = filters
                    .iter()
                    .filter_map(|filter| self.keyword_values_rows(filter));
                counted.next().filter(|_| counted.next().is_none())
            })
            .flatten();
        let scan_stats = {
            let wanted = |name: &str| projected.as_ref().is_none_or(|set| set.contains(name));
            // Taken here, so what the derives copied goes with the fold.
            let recorded = derived.as_ref().map(|derived| derived.take());
            let stats = self.statistics_for(&all_survivors, &wanted, recorded.as_ref());
            if filters.is_empty() && self.read_rows.is_none() && self.top_k.is_none() {
                stats
            } else {
                let rows = Precision::Inexact(emitted_rows as usize);
                let mut narrowed = Statistics {
                    num_rows: rows,
                    ..stats.to_inexact()
                };
                for column in &mut narrowed.column_statistics {
                    column.null_count = column.null_count.min(&rows);
                    column.distinct_count = column.distinct_count.min(&rows);
                }
                if let Some((column, values, counted_rows)) = counted {
                    let held = (u128::from(counted_rows) * u128::from(emitted_rows))
                        .div_ceil(u128::from(whole_rows.max(1)))
                        as u64;
                    let share = held as f64 / emitted_rows.max(1) as f64;
                    narrowed.num_rows = Precision::Inexact(held as usize);
                    for statistics in &mut narrowed.column_statistics {
                        statistics.null_count =
                            statistics.null_count.with_estimated_selectivity(share);
                        statistics.distinct_count = statistics
                            .distinct_count
                            .map(|distinct| distinct_among(distinct, held, emitted_rows));
                    }
                    if let Ok(index) = self.schema.index_of(column)
                        && let Some(kept) = narrowed.column_statistics.get_mut(index)
                    {
                        kept.null_count = Precision::Inexact(0);
                        kept.distinct_count = Precision::Inexact(values.min(held as usize));
                    }
                }
                narrowed
            }
        };

        // The files a scan of kept decoded columns would read (built below,
        // once the Parquet scan it stands in for is). Not for a scan the index
        // narrowed to a few rows in every superfile (the Parquet scan decodes
        // just their pages), nor for a scan of no column — except:
        // - the rows a top-k reads from the range index: up to the cutoff,
        //   ties included, they are spread over the file, so the Parquet scan
        //   decodes a page of every wide column for each, where kept columns
        //   hand them over decoded;
        // - a scan the index narrowed in some superfiles only: the others are
        //   read whole, which kept columns serve, and the Parquet scan the
        //   narrowed ones would keep it on would decode every superfile again
        //   on every statement. A narrowed row group hands over its rows from
        //   kept columns when they are kept, and otherwise reads just those
        //   rows from its pages without keeping them, as the Parquet scan
        //   would, unless the scan uses most of it or read it before
        //   (`CachedScanExec`).
        let output = projected_schema(&self.schema, projection)?;
        let narrowed = superfiles
            .iter()
            .filter(|seg| seg.candidates.is_some())
            .count();
        let partly_narrowed = narrowed > 0 && narrowed < superfiles.len();
        let selects_rows = top_k_rows.is_some() || partly_narrowed;
        let cached_files = (self.manifest.options.decoded_columns.is_some()
            && has_columns(&output)
            && (selects_rows || narrowed == 0))
            .then(|| {
                superfiles
                    .iter()
                    .zip(survivor_entries.iter())
                    .map(|(seg, entry)| CachedFile {
                        uri: entry.uri,
                        reader: Arc::clone(&seg.prepared.reader),
                        footer: Arc::clone(&seg.prepared.footer),
                        row_counts: Arc::clone(&seg.prepared.shape.row_counts),
                        tombstones: Arc::clone(&seg.tombstones),
                        // The live candidates only: a row group holding
                        // none of them reads nothing, and the scan checks
                        // them against no tombstone again.
                        selected: selects_rows
                            .then(|| {
                                seg.candidates
                                    .as_ref()
                                    .map(|keep| keep - seg.tombstones.as_ref())
                            })
                            .flatten(),
                    })
                    .collect::<Vec<_>>()
            });
        let cached_stats = cached_files
            .is_some()
            .then(|| scan_stats.clone().project(projection.as_ref()));

        let url = ObjectStoreUrl::clone(&self.store_url);
        state
            .runtime_env()
            .register_object_store(url.as_ref(), store);
        // A connection's statements share one runtime: the statement removes
        // the registration once it is done.
        if let Some(stores) = state.config().get_extension::<StatementStores>() {
            stores.record(&url);
        }
        let mut builder = FileScanConfigBuilder::new(url, Arc::new(source))
            .with_expr_adapter(Some(Arc::new(TableExprAdapterFactory::new(&self.manifest))));
        for file in files {
            builder = builder.with_file(file);
        }
        let config = builder
            .with_statistics(scan_stats)
            .with_projection_indices(projection.map(<[usize]>::to_vec))?
            .with_limit(effective_limit)
            .build();
        // Meter the scan's own poll time on the thread clock. DataFusion
        // reports operator time as wall-clock `elapsed_compute` and does not
        // report Parquet decode at all, so without this a SQL query's CPU is
        // both mis-clocked and missing its dominant leg.
        //
        // A filtered scan also refuses a scan-level `LIMIT` through the
        // meter: the access plans above carry tombstone selections, and the
        // Parquet opener's limit pruning would swap them for whole row
        // groups the predicate's statistics prove fully matching, returning
        // deleted rows. `effective_limit` above pushes our own limit only
        // when there are no filters, for the same reason.
        let scan = DataSourceExec::from_data_source(config);
        let counted_values: Option<Arc<str>> = counted.map(|(column, ..)| Arc::from(column));
        let meter = |scan: Arc<dyn ExecutionPlan>| {
            let op_stats = self.scan_store.op_stats();
            let meter = if filters.is_empty() {
                MeteredExec::new(scan, op_stats)
            } else {
                MeteredExec::without_limit_pushdown(scan, op_stats)
            };
            meter
                .with_note(walk_note.clone().or_else(|| self.scan_note.clone()))
                .with_counted_values(counted_values.clone())
        };
        let typed_json: Arc<[String]> = self
            .manifest
            .table_schema()
            .json_paths_columns()
            .into_iter()
            .map(|(column, _)| column)
            .collect();
        let parquet: Arc<dyn ExecutionPlan> = Arc::new(
            meter(scan)
                .with_footers(Arc::clone(&self.scan_footers))
                .with_read_ahead(read_ahead)
                .with_typed_json(typed_json),
        );

        // With decoded columns kept across statements, the scan reads them
        // rather than the files' pages, and keeps the Parquet scan above as
        // the one a plan can take back. The `WHERE` is planned against the
        // scan schema and mapped onto each file by the same adapter the
        // Parquet scan uses, so the cached scan skips the row groups the
        // Parquet scan would. A `WHERE` that doesn't plan here skips
        // nothing; the filter above still checks every row.
        if let (Some(cache), Some(files), Some(stats)) = (
            self.manifest.options.decoded_columns.as_ref(),
            cached_files,
            cached_stats,
        ) {
            let filter = conjunction(filters.iter().cloned())
                .zip(DFSchema::try_from(Arc::clone(&self.schema)).ok())
                .and_then(|(conjunction, schema)| {
                    create_physical_expr(
                        &conjunction,
                        &schema,
                        state.execution_props(),
                        &PhysicalPlanningContext::default(),
                    )
                    .ok()
                })
                .map(|predicate| RowGroupFilter {
                    predicate,
                    table: Arc::clone(&self.schema),
                    adapter: Arc::new(TableExprAdapterFactory::new(&self.manifest)),
                });
            if let Some(cached) = CachedScanExec::try_new(
                output,
                files,
                filter,
                Arc::clone(&self.manifest),
                self.scan_store.op_stats(),
                Arc::clone(cache),
                state.config().target_partitions(),
                stats,
                Arc::clone(&parquet),
            ) {
                return Ok(Arc::new(meter(Arc::new(cached))));
            }
        }
        Ok(parquet)
    }
}

/// Build a [`ParquetAccessPlan`] that skips this superfile's
/// tombstoned rows during decode, or `None` if none of the deleted
/// `local_doc_id`s fall inside the file (so a plain full scan is
/// correct and cheaper than attaching an all-`Scan` plan).
///
/// `bitmap` holds the tombstoned `local_doc_id`s, where a row's
/// `local_doc_id` is its 0-based global position within the superfile's
/// Parquet body (row groups are laid out in append order, so global
/// position partitions contiguously across them). For each row group
/// we translate the deleted positions into a [`RowSelection`] of
/// alternating select/skip runs; fully-deleted row groups are skipped
/// outright and clean ones are left as `Scan`.
///
/// Parsing the footer via [`ParquetRecordBatchReaderBuilder`] only
/// touches metadata, not column data, and only happens when the
/// superfile actually has tombstones — clean tables pay nothing.
/// Byte-sourced wrapper over [`tombstone_access_plan_from_counts`]. The
/// scan paths call the counts core directly via [`build_access_plan`];
/// this wrapper serves callers that hold the raw Parquet bytes — the
/// superfile reader's deleted-docs batching
/// ([`SuperfileReader`](crate::superfile::SuperfileReader)) and the
/// resident-bytes unit tests. In-crate callers only, so `pub(crate)`.
pub(crate) fn tombstone_access_plan(
    parquet_bytes: &Bytes,
    bitmap: &RoaringBitmap,
) -> DfResult<Option<ParquetAccessPlan>> {
    Ok(tombstone_access_plan_from_counts(
        &row_group_rows_from_bytes(parquet_bytes)?,
        bitmap,
    ))
}

/// Counts-based core of [`tombstone_access_plan`]: `row_counts[i]` is the
/// row count of row group `i`. Lets the object-store scan path build the
/// plan from a lazily-fetched footer (no whole-superfile bytes).
fn tombstone_access_plan_from_counts(
    row_counts: &[u32],
    bitmap: &RoaringBitmap,
) -> Option<ParquetAccessPlan> {
    // Sorted ascending — `RoaringBitmap::iter` yields in order, which
    // lets each row group binary-search its slice of deleted ids.
    let deleted: Vec<u32> = bitmap.iter().collect();

    let mut plan = ParquetAccessPlan::new_all(row_counts.len());
    let mut base: u32 = 0;
    let mut any = false;
    for (idx, &n) in row_counts.iter().enumerate() {
        if n == 0 {
            continue;
        }
        let lo = deleted.partition_point(|&x| x < base);
        let hi = deleted.partition_point(|&x| x < base + n);
        let rg_deleted = &deleted[lo..hi];
        if rg_deleted.is_empty() {
            base += n;
            continue;
        }
        any = true;
        if rg_deleted.len() as u32 == n {
            plan.skip(idx);
            base += n;
            continue;
        }
        // Coalesce consecutive deleted positions into single skip runs,
        // emitting the live gaps between them as select runs.
        let mut selectors: Vec<RowSelector> = Vec::new();
        let mut cursor: u32 = 0; // next un-emitted position, relative to row group
        let mut i = 0usize;
        while i < rg_deleted.len() {
            let start_rel = rg_deleted[i] - base;
            if start_rel > cursor {
                selectors.push(RowSelector::select((start_rel - cursor) as usize));
            }
            let mut j = i;
            while j + 1 < rg_deleted.len() && rg_deleted[j + 1] == rg_deleted[j] + 1 {
                j += 1;
            }
            let run = (rg_deleted[j] - rg_deleted[i] + 1) as usize;
            selectors.push(RowSelector::skip(run));
            cursor = (rg_deleted[j] - base) + 1;
            i = j + 1;
        }
        if cursor < n {
            selectors.push(RowSelector::select((n - cursor) as usize));
        }
        plan.scan_selection(idx, RowSelection::from(selectors));
        base += n;
    }

    any.then_some(plan)
}

/// Row counts per row group, parsed from a resident parquet footer.
/// The scan path reads row-group counts from each reader's open-time
/// footer parse; this byte-sourced variant backs
/// [`tombstone_access_plan`] — the superfile reader's deleted-docs
/// batching and the resident-bytes unit tests.
fn row_group_rows_from_bytes(parquet_bytes: &Bytes) -> DfResult<Vec<u32>> {
    let builder = ParquetRecordBatchReaderBuilder::try_new(parquet_bytes.clone())
        .map_err(|e| QueryError::Internal(format!("parquet metadata: {e}")))?;
    Ok(builder
        .metadata()
        .row_groups()
        .iter()
        .map(|rg| rg.num_rows() as u32)
        .collect())
}

/// Gives DataFusion's Parquet opener the footer each [`SuperfileReader`]
/// parsed at open, so a scan never reads a footer twice. Byte reads go
/// through a [`ReadAhead`] per file and partition, which reads the
/// [`SuperfileObjectStore`] and downloads the next row groups on cold files.
///
/// [`SuperfileReader`]: crate::superfile::SuperfileReader
struct ScanReaderFactory {
    /// The scan's store, budget and filter, shared by every reader.
    read_ahead: Arc<ScanReadAhead>,
    footers: Arc<ScanFooters>,
    /// The files this scan opens when it reaches them, if planning left it any.
    deferred: Option<Arc<DeferredOpens>>,
}

impl fmt::Debug for ScanReaderFactory {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ScanReaderFactory")
            .field("superfiles", &self.footers.len())
            .finish()
    }
}

impl ParquetFileReaderFactory for ScanReaderFactory {
    /// Every file a scan reads had its footer cached when it was opened, so a
    /// missing one is our bug.
    fn create_reader(
        &self,
        _partition_index: usize,
        partitioned_file: PartitionedFile,
        metadata_size_hint: Option<usize>,
        _metrics: &ExecutionPlanMetricsSet,
    ) -> DfResult<Box<dyn AsyncFileReader + Send>> {
        let location = &partitioned_file.object_meta.location;
        if let Some(deferred) = self.deferred.as_ref().filter(|d| d.knows(location)) {
            let open = Arc::clone(deferred).open(location.clone()).boxed();
            return Ok(Box::new(DeferredFileReader {
                read_ahead: Arc::clone(&self.read_ahead),
                pending: Some((partitioned_file, open)),
                reader: None,
                held: None,
            }));
        }
        let footer = self
            .footers
            .get(location)
            .map(|footer| Arc::clone(&footer.meta));
        Ok(match footer {
            Some(meta) => Box::new(self.read_ahead.reader(partitioned_file, meta)),
            // No footer from open: read it like DataFusion's own reader does.
            // Without it there's no plan, so no read-ahead.
            None => Box::new(
                self.read_ahead
                    .plain_reader(&partitioned_file, metadata_size_hint),
            ),
        })
    }
}

/// The files a scan opens when it reaches them, which planning left closed once the metadata it
/// held filled its share (see `scan`). Each partition holds its file's reader and byte source
/// while it reads the file and lets both go when it is done, so the metadata budget may then drop
/// the file. A statement over more files than memory can describe at once so holds only the ones
/// planning opened and the ones being read.
struct DeferredOpens {
    /// The files, by the path each was handed to DataFusion under.
    files: HashMap<ObjPath, Arc<SuperfileEntry>>,
    store: Arc<dyn SuperfileReaderCache>,
    disk_cache: Option<Arc<DiskCacheStore>>,
    storage: Option<Arc<dyn StorageProvider>>,
    scan_store: Arc<SuperfileObjectStore>,
    /// Whether the snapshot has statistics: without them a file keeps its own footer.
    statistics: bool,
    /// The stop of the statement that planned the scan: once it is refused or cancelled, an open
    /// still running derives no footer.
    stop: Option<CancellationToken>,
    /// Opens running at once, across the scan's partitions: `superfiles_in_flight`, so a scan
    /// holds no more opens' requests and buffers together than planning does.
    open_slots: Semaphore,
}

impl DeferredOpens {
    fn knows(&self, path: &ObjPath) -> bool {
        self.files.contains_key(path)
    }

    /// Open `path` for one partition: its reader through the cache tiers, its page-indexed scan
    /// footer, and its byte source registered for as long as the partition holds the result.
    ///
    /// The open is a [`ReadIntent::Stream`] one whatever the statement's intent, so it starts no
    /// download of the whole file: that download would run while the scan reads the same file,
    /// and fetch its bytes a second time.
    async fn open(self: Arc<Self>, path: ObjPath) -> DfResult<DeferredFile> {
        let entry = self.files.get(&path).ok_or_else(|| {
            DataFusionError::Internal(format!(
                "a scan was asked to open {path}, not one of its files"
            ))
        })?;
        let resident = superfile_reader_in_memory(
            &self.store,
            self.disk_cache.as_ref(),
            self.storage.as_ref(),
            &entry.uri,
            &entry.storage_path(),
            ReadIntent::Stream,
        );
        let open_slot = self
            .open_slots
            .acquire()
            .await
            .map_err(|e| DataFusionError::Internal(format!("scan open slot: {e}")))?;
        let (reader, _, indexed) = open_indexed(
            &self.store,
            self.disk_cache.as_ref(),
            self.storage.as_ref(),
            entry,
            resident,
        )
        .await?;
        // Derived in the slot too: a derive decodes the part's float groups, so the slot caps the
        // derives at once as it does the reads.
        let footer = scan_footer_of(
            entry,
            &reader,
            Arc::clone(&indexed),
            self.statistics,
            None,
            self.stop.as_ref(),
        );
        drop(open_slot);
        let footer = footer?;
        charge_footer(self.disk_cache.as_ref(), entry, &reader, &footer, || {
            indexed.memory_size() as u64
        });
        // Files earlier partitions finished are no longer held: let the budget drop them while
        // the scan runs, not only at the statement end.
        if let Some(cache) = &self.disk_cache {
            cache.heap_budget().release_over_budget_if_due();
        }
        let source = self.scan_store.stream_source(path, reader.byte_source());
        Ok(DeferredFile {
            footer,
            _source: source,
            _reader: reader,
        })
    }
}

/// One partition's hold on a file its scan opened. Dropped with the partition's reader.
struct DeferredFile {
    footer: Arc<ParquetMetaData>,
    _source: StreamedSource,
    _reader: Arc<SuperfileReader>,
}

/// A file's reader in one scan partition for a file planning left closed: it opens the file when
/// the partition first asks for anything, then reads it through read-ahead like any other.
struct DeferredFileReader {
    read_ahead: Arc<ScanReadAhead>,
    pending: Option<(PartitionedFile, BoxFuture<'static, DfResult<DeferredFile>>)>,
    // Declared before `held`: read-ahead goes before the hold on the file it reads.
    reader: Option<ReadAhead>,
    held: Option<DeferredFile>,
}

impl DeferredFileReader {
    async fn ready(&mut self) -> ParquetResult<&mut ReadAhead> {
        // The open stays pending until it resolves, so a caller that drops this future while it
        // waits finds the same open on its next call.
        if let Some((_, open)) = self.pending.as_mut() {
            let opened = open.await;
            if let Some((file, _)) = self.pending.take() {
                let held = opened.map_err(|error| ParquetError::External(Box::new(error)))?;
                self.reader = Some(self.read_ahead.reader(file, Arc::clone(&held.footer)));
                self.held = Some(held);
            }
        }
        self.reader
            .as_mut()
            .ok_or_else(|| ParquetError::General("a scan's open of a file failed earlier".into()))
    }
}

impl AsyncFileReader for DeferredFileReader {
    fn get_bytes(&mut self, range: Range<u64>) -> BoxFuture<'_, ParquetResult<Bytes>> {
        async move { self.ready().await?.get_bytes(range).await }.boxed()
    }

    fn get_byte_ranges(
        &mut self,
        ranges: Vec<Range<u64>>,
    ) -> BoxFuture<'_, ParquetResult<Vec<Bytes>>> {
        async move { self.ready().await?.get_byte_ranges(ranges).await }.boxed()
    }

    fn get_metadata<'a>(
        &'a mut self,
        options: Option<&'a ArrowReaderOptions>,
    ) -> BoxFuture<'a, ParquetResult<Arc<ParquetMetaData>>> {
        async move { self.ready().await?.get_metadata(options).await }.boxed()
    }
}

/// Assemble the per-superfile [`ParquetAccessPlan`] from row-group counts:
/// index candidates (minus tombstones) drive a selection plan; otherwise
/// tombstones alone drive a delete-skip plan; a clean full scan is `None`.
fn build_access_plan(
    row_counts: &[u32],
    candidates: &Option<RoaringBitmap>,
    tombstones: &RoaringBitmap,
) -> Option<ParquetAccessPlan> {
    match candidates {
        Some(keep) => {
            let mut keep = keep.clone();
            keep -= tombstones;
            Some(selection_access_plan_from_counts(row_counts, &keep))
        }
        None => {
            if tombstones.is_empty() {
                None
            } else {
                tombstone_access_plan_from_counts(row_counts, tombstones)
            }
        }
    }
}

/// Build a [`ParquetAccessPlan`] that decodes **only** the rows in
/// `keep`, skipping everything else - the inverse of the tombstone
/// plan. Used for index-driven row selection: the candidate planner
/// yields a small set of `local_doc_id`s (already minus tombstones),
/// and we want the Parquet reader to materialize the payload columns
/// for just those rows rather than scanning the superfile.
///
/// `keep`'s ids are `local_doc_id`s - global row positions in the
/// Parquet body - which partition contiguously across row groups laid
/// out in append order. An empty `keep` produces an all-skip plan (zero
/// rows decoded), the correct result for a superfile with no candidate.
/// `row_counts[i]` is the row count of row group `i`, read from the
/// superfile footer through the unified store via [`build_access_plan`].
fn selection_access_plan_from_counts(
    row_counts: &[u32],
    keep: &RoaringBitmap,
) -> ParquetAccessPlan {
    // Ascending — `RoaringBitmap::iter` yields sorted, so each row group
    // binary-searches its contiguous slice of kept ids.
    let kept: Vec<u32> = keep.iter().collect();

    let mut plan = ParquetAccessPlan::new_all(row_counts.len());
    let mut base: u32 = 0;
    for (idx, &n) in row_counts.iter().enumerate() {
        if n == 0 {
            continue;
        }
        let lo = kept.partition_point(|&x| x < base);
        let hi = kept.partition_point(|&x| x < base + n);
        let rg_kept = &kept[lo..hi];
        if rg_kept.is_empty() {
            plan.skip(idx);
            base += n;
            continue;
        }
        if rg_kept.len() as u32 == n {
            // Every row in this group is a candidate — leave it as Scan.
            base += n;
            continue;
        }
        // Emit alternating skip(gap) / select(run) selectors so only the
        // kept rows are decoded.
        let mut selectors: Vec<RowSelector> = Vec::new();
        let mut cursor: u32 = 0; // next un-emitted position within the row group
        let mut i = 0usize;
        while i < rg_kept.len() {
            let start_rel = rg_kept[i] - base;
            if start_rel > cursor {
                selectors.push(RowSelector::skip((start_rel - cursor) as usize));
            }
            let mut j = i;
            while j + 1 < rg_kept.len() && rg_kept[j + 1] == rg_kept[j] + 1 {
                j += 1;
            }
            let run = (rg_kept[j] - rg_kept[i] + 1) as usize;
            selectors.push(RowSelector::select(run));
            cursor = (rg_kept[j] - base) + 1;
            i = j + 1;
        }
        if cursor < n {
            selectors.push(RowSelector::skip((n - cursor) as usize));
        }
        plan.scan_selection(idx, RowSelection::from(selectors));
        base += n;
    }
    plan
}

/// At most how many rows of a file `filter` holds, by `df` (see [`ExactCheck::positive_bound`]):
/// a whole term's count, the sum of an `OR`'s, the least of an `AND`'s; `None` when unknown.
fn rows_bound(filter: &ExactFilter, df: &dyn Fn(&str, &str) -> Option<u64>) -> Option<u64> {
    match filter {
        ExactFilter::Contains(leaf) if leaf.whole() => df(&leaf.column, &leaf.needle),
        ExactFilter::Or(children) => children
            .iter()
            .map(|child| rows_bound(child, df))
            .sum::<Option<u64>>(),
        ExactFilter::And(children) => children
            .iter()
            .filter_map(|child| rows_bound(child, df))
            .min(),
        _ => None,
    }
}

/// A whole term's document count in the file `memos` describe, when they hold it.
fn memo_df(memos: &TermMemos, column: &str, term: &str) -> Option<u64> {
    memos
        .get(column)
        .filter(|memo| memo.covers(&[term]))
        .map(|memo| memo.df(term))
}

/// The memos `check` reads `superfile`'s exact rows through, from the term index's `locations`.
/// Where the index counts the positive conjuncts at most `gate` rows there, beside a `NOT`
/// conjunct, and checking those rows against their text reads fewer bytes than the negated
/// terms' postings ([`text_check_pays`]), the negated terms' postings are not fetched: those
/// few rows are checked against their text instead (see [`SupertableProvider::exact_rows`]).
async fn exact_memos(
    reader: &SuperfileReader,
    locations: &PlanLocations,
    superfile: Uuid,
    check: &ExactCheck,
    gate: u64,
) -> TermMemos {
    let negated = check.negated_terms();
    let held = |column: &str| locations.get(column)?.held(superfile);
    let few = !negated.is_empty()
        && check
            .positive_bound(&|column, term| held(column)?.df(term))
            .filter(|&rows| rows <= gate)
            .is_some_and(|rows| {
                let negated_bytes = negated
                    .iter()
                    .map(|&(column, term)| {
                        held(column).and_then(|terms| terms.postings_bytes(term))
                    })
                    .try_fold(0u64, |sum, bytes| Some(sum.saturating_add(bytes?)));
                negated_bytes
                    .is_none_or(|bytes| text_check_pays(reader, &check.columns, rows, bytes))
            });
    match few {
        true => {
            #[cfg(test)]
            walk_probe::negation_skipped(superfile);
            memos_from_plan_locations_except(reader, locations, superfile, &|column, term| {
                negated.contains(&(column, term))
            })
            .await
        }
        false => memos_from_plan_locations(reader, locations, superfile).await,
    }
}

/// Whether every term `check` negates is in `memos`: then its postings are read, and the rows
/// they hold subtracted, rather than the positive rows checked against their text.
fn negations_held(check: &ExactCheck, memos: &TermMemos) -> bool {
    check
        .negated_terms()
        .iter()
        .all(|&(column, term)| memos.get(column).is_some_and(|memo| memo.covers(&[term])))
}

/// Whether checking `candidates` rows of `reader`'s superfile against the text of `columns`
/// reads fewer bytes than the `negated_bytes` of postings it spares. A check reads each page
/// holding a candidate, whole: at most `candidates` pages of each column, and never more than
/// the column. Pages hold at most [`DATA_PAGE_ROW_LIMIT`] rows, so a row group holds at least its
/// rows over that many, and a page at most its column chunk's bytes over that many pages; the
/// estimate errs toward reading the postings, as the scan did before the check. Candidates spread
/// over most of a file's pages, as a few thousand rows over a few hundred thousand are, read
/// about the whole column, which one negated term's postings seldom come near.
fn text_check_pays(
    reader: &SuperfileReader,
    columns: &[String],
    candidates: u64,
    negated_bytes: u64,
) -> bool {
    let footer = reader.parquet_metadata();
    let row_groups: Vec<(u64, u64)> = footer
        .row_groups()
        .iter()
        .map(|row_group| {
            let rows = u64::try_from(row_group.num_rows()).unwrap_or(0);
            let bytes = row_group
                .columns()
                .iter()
                .filter(|chunk| {
                    chunk
                        .column_path()
                        .parts()
                        .first()
                        .is_some_and(|name| columns.contains(name))
                })
                .map(|chunk| u64::try_from(chunk.compressed_size()).unwrap_or(0))
                .sum();
            (rows, bytes)
        })
        .collect();
    text_check_bytes(&row_groups, candidates).is_none_or(|checked| checked < negated_bytes)
}

/// The most bytes checking `candidates` rows against their text reads, over row groups of
/// `(rows, bytes of the checked columns)`: [`text_check_pays`]'s estimate. `None` for no rows.
fn text_check_bytes(row_groups: &[(u64, u64)], candidates: u64) -> Option<u64> {
    let pages: u64 = row_groups
        .iter()
        .map(|&(rows, _)| rows.div_ceil(DATA_PAGE_ROW_LIMIT as u64))
        .sum();
    let bytes: u64 = row_groups.iter().map(|&(_, bytes)| bytes).sum();
    if pages == 0 {
        return None;
    }
    let checked = u128::from(candidates.min(pages)) * u128::from(bytes) / u128::from(pages);
    Some(u64::try_from(checked).unwrap_or(u64::MAX))
}

/// `total` rows with no columns, in batches of `batch_size`: what a `COUNT(*)` counted from an
/// index counts (see [`ColumnlessRowsExec`]).
fn columnless_rows(total: u64, batch_size: usize) -> DfResult<Arc<dyn ExecutionPlan>> {
    Ok(Arc::new(ColumnlessRowsExec::try_new(total, batch_size)?))
}

/// Lower scalar predicates to prune leaves. Each predicate yields a
/// `Scalar` leaf; additionally, an equality on an FTS-indexed text
/// column also yields a `TermPresence` leaf so the superfile's term
/// bloom prunes it. Sound: a row matching `col = 'a b'` has a value
/// whose tokens include every token of the literal, so requiring all
/// of them possibly-present (`BoolMode::And`) never drops a match;
/// bloom false positives can only keep a superfile, never drop one.
fn scalar_predicates_to_prune_leaves(
    fts_cols: &HashSet<&str>,
    resolve: &dyn Fn(&str) -> Option<Arc<dyn Tokenizer>>,
    predicates: Vec<ScalarPredicate>,
) -> Vec<PruneLeaf> {
    let mut leaves = Vec::with_capacity(predicates.len());
    for pred in predicates {
        if pred.op == ScalarOp::Eq
            && fts_cols.contains(pred.column.as_str())
            && let Some(literal) = scalar_as_str(&pred.value)
        {
            // Per-column analyzer: prune with the tokenizer this column
            // was indexed with, not a single table-wide default.
            let Some(tok) = resolve(&pred.column) else {
                leaves.push(PruneLeaf::Scalar(pred));
                continue;
            };
            let terms: Vec<String> = tok.tokenize(literal).collect();
            if !terms.is_empty() {
                leaves.push(PruneLeaf::TermPresence {
                    column: pred.column.clone(),
                    terms,
                    mode: BoolMode::And,
                });
            }
        }
        leaves.push(PruneLeaf::Scalar(pred));
    }
    leaves
}

/// Filters of the intervals covering `buckets`' intervals, all on the same
/// range-indexed column, one per run of buckets whose intervals overlap or
/// touch: the pure lower bounds (`column >`, `>=` a literal) of the run's
/// bucket starting lowest, and the pure upper bounds of its one ending
/// highest. The runs together hold exactly the keys the buckets do, so a
/// superfile every run prunes is one every bucket prunes, and one a run
/// keeps is one some bucket keeps; pruning once per run picks the
/// superfiles a batched count reads, where pruning with each bucket's
/// filters costs a pass over the manifest per bucket. A histogram's
/// buckets touch, so they form one run. An equality or a `BETWEEN` is read
/// as its two comparisons ([`bound_comparisons`]), so it bounds the run as
/// a `>=` and `<=` pair would; were it left out, a histogram written with
/// them would prune nothing and read every superfile.
/// `None` when a bucket is not an interval on one column.
fn hull_filters(buckets: &[RangeBucket], range_cols: &RangeColumns) -> Option<Vec<Vec<Expr>>> {
    let ranges = buckets
        .iter()
        .map(|bucket| bucket.range.as_ref())
        .collect::<Option<Vec<&CountedRange>>>()?;
    let first = ranges.first()?;
    if ranges.iter().any(|range| range.field != first.field) {
        return None;
    }
    let mut order: Vec<usize> = (0..ranges.len()).collect();
    order.sort_unstable_by_key(|&i| (ranges[i].lo, ranges[i].hi));
    let bounds = |bucket: usize, keep: &dyn Fn(u64, u64) -> bool| -> Vec<Expr> {
        buckets[bucket]
            .filters
            .iter()
            .flat_map(bound_comparisons)
            .filter(|filter| {
                single_range(slice::from_ref(filter), &first.column, range_cols)
                    .is_some_and(|(_, _, lo, hi)| keep(lo, hi))
            })
            .collect()
    };
    let mut hulls = Vec::new();
    let mut at = 0;
    while at < order.len() {
        let low = order[at];
        let mut high = low;
        let mut end = at + 1;
        // Keys are integers, so an interval starting right after a run's
        // last key touches the run and joins it.
        while end < order.len() && ranges[order[end]].lo <= ranges[high].hi.saturating_add(1) {
            if ranges[order[end]].hi > ranges[high].hi {
                high = order[end];
            }
            end += 1;
        }
        let mut hull = bounds(low, &|lo, hi| lo == ranges[low].lo && hi == u64::MAX);
        hull.extend(bounds(high, &|lo, hi| lo == 0 && hi == ranges[high].hi));
        hulls.push(hull);
        at = end;
    }
    Some(hulls)
}

/// `filter` as comparisons that each bound one end: a `BETWEEN` as its
/// `>=` and `<=`, an equality as the same pair on its one value, anything
/// else as it is. [`hull_filters`] keeps only filters that bound one end.
fn bound_comparisons(filter: &Expr) -> Vec<Expr> {
    match filter {
        Expr::Between(between) if !between.negated => {
            let expr = between.expr.as_ref();
            vec![
                expr.clone().gt_eq(between.low.as_ref().clone()),
                expr.clone().lt_eq(between.high.as_ref().clone()),
            ]
        }
        Expr::BinaryExpr(be) if be.op == Operator::Eq => vec![
            be.left.as_ref().clone().gt_eq(be.right.as_ref().clone()),
            be.left.as_ref().clone().lt_eq(be.right.as_ref().clone()),
        ],
        _ => vec![filter.clone()],
    }
}

/// Every manifest prune leaf a `WHERE` clause yields: scalar min/max for
/// `column <op> literal` conjuncts (plus a term bloom when the column is
/// FTS-indexed), value sets for `IN` and same-column `OR`s of equalities,
/// term blooms and lex ranges for `LIKE`, null counts for `IS [NOT]
/// NULL`, and an `AnyOf` for any other `OR` whose branches all prune.
/// `schema` is the table's scalar schema, which names the columns a
/// predicate may prune on.
///
/// Shared by the SQL scan and the search table functions, so a
/// `WHERE path = 'x'` skips the same superfiles whether it sits over a
/// plain scan or over `bm25_search` / `hybrid_search`. Pure manifest
/// work: reads statistics only, opens no superfile.
pub(crate) fn prune_leaves_for_filters(
    manifest: &ManifestSnapshot,
    schema: &SchemaRef,
    filters: &[Expr],
) -> Vec<PruneLeaf> {
    if filters.is_empty() {
        return Vec::new();
    }
    // The full-text columns among those the filters read: a leaf is lowered
    // only for a column a filter names, and listing every full-text column
    // of a wide table, for each query, cost more than the prune.
    let table_schema = manifest.table_schema();
    let fts_cols: HashSet<&str> = filters
        .iter()
        .flat_map(Expr::column_refs)
        .map(|column| column.name.as_str())
        .filter(|name| {
            table_schema
                .field_named(name)
                .is_some_and(|field| matches!(field.index, Some(ColumnIndex::Fts { .. })))
        })
        .collect();
    let resolve = |col: &str| manifest.try_fts_tokenizer_for(col);
    let mut leaves = PruneLowering {
        schema,
        fts_cols: &fts_cols,
        resolve: &resolve,
    }
    .leaves(filters);
    for filter in filters {
        collect_lowercased_value_sets(filter, schema, &fts_cols, &mut leaves);
    }
    leaves
}

/// What lowering a `WHERE` to prune leaves needs about the table, looked
/// up once per query and shared by every `OR` branch.
struct PruneLowering<'a> {
    schema: &'a SchemaRef,
    fts_cols: &'a HashSet<&'a str>,
    resolve: &'a dyn Fn(&str) -> Option<Arc<dyn Tokenizer>>,
}

impl PruneLowering<'_> {
    /// The conjunction of leaves `filters` yields.
    fn leaves(&self, filters: &[Expr]) -> Vec<PruneLeaf> {
        let mut leaves = scalar_predicates_to_prune_leaves(
            self.fts_cols,
            self.resolve,
            exprs_to_scalar_predicates(filters, self.schema),
        );
        leaves.extend(exprs_to_value_set_leaves(
            filters,
            self.schema,
            self.fts_cols,
            self.resolve,
        ));
        // `LIKE` on an FTS column: a term bloom for the pattern's complete
        // tokens and a lex-range check for a prefix token.
        leaves.extend(like_prune_leaves(filters, self.fts_cols, self.resolve));
        // A JSON function on a `json_path` column: the blooms of its terms.
        leaves.extend(json_prune_leaves(filters, self.fts_cols, self.resolve));
        leaves.extend(exprs_to_null_leaves(filters, self.schema));
        for filter in filters {
            self.collect_or_leaves(filter, &mut leaves);
        }
        leaves
    }

    /// Walk one filter's `AND`s and aliases; each `OR` there becomes one
    /// [`PruneLeaf::any_of`] over its branches, each branch lowered like a
    /// whole `WHERE`. A same-column `OR` of equalities is skipped: the
    /// value-set leaf already covers it in one pass.
    fn collect_or_leaves(&self, expr: &Expr, out: &mut Vec<PruneLeaf>) {
        match expr {
            Expr::Alias(a) => self.collect_or_leaves(&a.expr, out),
            Expr::BinaryExpr(be) if be.op == Operator::And => {
                self.collect_or_leaves(&be.left, out);
                self.collect_or_leaves(&be.right, out);
            }
            Expr::BinaryExpr(be) if be.op == Operator::Or => {
                if flatten_or_eq(expr, self.schema).is_some() {
                    return;
                }
                let branches = split_binary(expr, Operator::Or)
                    .into_iter()
                    .map(|branch| self.leaves(slice::from_ref(branch)))
                    .collect();
                out.extend(PruneLeaf::any_of(branches));
            }
            _ => {}
        }
    }
}

/// Lower a conjunction of DataFusion filter `Expr`s into infino's
/// [`ScalarPredicate`]s for superfile skip.
///
/// Each top-level filter is treated as a conjunct; nested `AND`s
/// are flattened. `column <op> literal` (and the mirrored
/// `literal <op> column`) shapes over a column present in `schema` are
/// recognized, and so is a boolean column tested on its own ([`flag_test`]);
/// everything else is dropped (it just doesn't contribute pruning;
/// `FilterExec` still applies it).
pub(crate) fn exprs_to_scalar_predicates(
    filters: &[Expr],
    schema: &SchemaRef,
) -> Vec<ScalarPredicate> {
    let mut out = Vec::new();
    for filter in filters {
        collect_conjuncts(filter, schema, &mut out);
    }
    out
}

/// Build prune leaves for the `column IN (...)` and same-column
/// `a = x OR a = y` filters in `filters`. Each yields:
///  i)  a `ScalarValueSet` (min/max) leaf — on every column;
///  ii) plus, on an FTS-indexed column, a term leaf that keeps only the
///      superfiles that may hold all of some value's tokens, unless a value
///      has no token (see [`emit_value_set_leaves`]).
///
/// A `NOT IN`, a non-literal item, a function-wrapped or unknown column,
/// or a mixed/cross-column `OR` yields no leaf — that filter just isn't
/// pruned (the scan stays correct).
pub(crate) fn exprs_to_value_set_leaves(
    filters: &[Expr],
    schema: &SchemaRef,
    fts_cols: &HashSet<&str>,
    resolve: &dyn Fn(&str) -> Option<Arc<dyn Tokenizer>>,
) -> Vec<PruneLeaf> {
    let mut out = Vec::new();

    for filter in filters {
        collect_value_set_leaves(filter, schema, fts_cols, resolve, &mut out);
    }

    out
}

/// Walk one filter expression, lowering any `IN` or same-column
/// `OR`-of-equalities to leaves. Descends `AND` (the predicate can sit on
/// either side) and aliases; anything else yields nothing.
fn collect_value_set_leaves(
    expr: &Expr,
    schema: &SchemaRef,
    fts_cols: &HashSet<&str>,
    resolve: &dyn Fn(&str) -> Option<Arc<dyn Tokenizer>>,
    out: &mut Vec<PruneLeaf>,
) {
    match expr {
        // Filters reach us alias-free (Filter::try_new runs unalias_nested),
        // but an alias is a pure rename; descend it so pruning is unaffected
        // if one ever survives (e.g. a metadata-carrying alias).
        Expr::Alias(a) => collect_value_set_leaves(&a.expr, schema, fts_cols, resolve, out),
        // Descend AND; the predicate can sit on either side.
        Expr::BinaryExpr(be) if be.op == Operator::And => {
            collect_value_set_leaves(&be.left, schema, fts_cols, resolve, out);
            collect_value_set_leaves(&be.right, schema, fts_cols, resolve, out);
        }
        // A same-column `OR` of equalities is an `IN` in disguise; lower
        // it the same way. A mixed or non-equality `OR` flattens to None.
        Expr::BinaryExpr(be) if be.op == Operator::Or => {
            if let Some((column, values)) = flatten_or_eq(expr, schema) {
                emit_value_set_leaves(column, values, fts_cols, resolve, out);
            }
        }
        Expr::InList(il) if !il.negated => {
            // Only a bare column maps to a min/max or bloom; else skip.
            let Expr::Column(c) = il.expr.as_ref() else {
                return;
            };
            if schema.field_with_name(&c.name).is_err() {
                return;
            }
            // Every item must be a literal to bound min/max; else skip.
            let mut values = Vec::with_capacity(il.list.len());
            for item in &il.list {
                let Expr::Literal(v, _) = item else {
                    return;
                };
                values.push(v.clone());
            }
            if !values.is_empty() {
                emit_value_set_leaves(c.name.clone(), values, fts_cols, resolve, out);
            }
        }
        _ => {}
    }
}

/// Push the prune leaves for a recognized `column IN (values)` shape:
///  - on an FTS-indexed column, a term leaf that keeps a superfile only
///    if it may hold *every* token of *some* value (see
///    [`value_set_term_leaf`]);
///  - always, a `ScalarValueSet` min/max leaf over the raw values.
///
/// A value with no token (`'!!'`, or a stopword the column drops) matches
/// rows no term can see, so then there is no term leaf at all.
fn emit_value_set_leaves(
    column: String,
    values: Vec<ScalarValue>,
    fts_cols: &HashSet<&str>,
    resolve: &dyn Fn(&str) -> Option<Arc<dyn Tokenizer>>,
    out: &mut Vec<PruneLeaf>,
) {
    // Per-column analyzer: tokenize the value set with this column's own
    // tokenizer so the term probe matches how it was indexed. A column
    // `resolve` cannot answer for gets no term leaf — probing it with
    // some other analyzer's tokens could drop a matching superfile.
    // A NULL matches no row, so it needs no term; any other value must be text with a token.
    if let Some(tok) = resolve(&column).filter(|_| fts_cols.contains(column.as_str()))
        && let Some(texts) = values
            .iter()
            .filter(|value| !value.is_null())
            .map(scalar_as_str)
            .collect::<Option<Vec<_>>>()
        && let Some(leaf) = value_set_term_leaf(&column, tok.as_ref(), texts)
    {
        out.push(leaf);
    }
    // `column` moves into the last leaf — cloned above only for the term leaf.
    out.push(PruneLeaf::ScalarValueSet { column, values });
}

/// The term leaf for `column IN (texts)`: an `OR` over the values of the
/// `AND` of each value's tokens. A row equal to a value holds every one of
/// its tokens, so a superfile that lacks one token of each value holds no
/// matching row and is skipped.
///
/// One `OR` over every value's tokens would keep any superfile sharing a
/// single token with any value. For values that split into common pieces
/// (a uuid's four-hex-digit groups, `user` in `user-1`) that is nearly
/// every superfile, though none holds a whole value.
///
/// When every value is one token the two forms are the same, and the single
/// `OR` leaf is kept: it is one index lookup, not one per value. `None` when
/// a value has no token (its rows are invisible to the term index) or the
/// set is empty.
fn value_set_term_leaf<'a>(
    column: &str,
    tok: &dyn Tokenizer,
    texts: impl IntoIterator<Item = &'a str>,
) -> Option<PruneLeaf> {
    let mut per_value: BTreeSet<Vec<String>> = BTreeSet::new();
    for text in texts {
        per_value.insert(unique_tokens(tok, [text])?);
    }
    PruneLeaf::any_term_set(column, per_value)
}

/// Flatten a same-column `OR` of equalities into `(column, values)` — e.g.
/// `a = 1 OR a = 2` → `("a", [1, 2])`, the `IN` it's equivalent to.
/// Returns None unless *every* branch is `column = literal` on one shared
/// column: a partial match like `a = 1 OR a > 5` isn't a closed value set,
/// so pruning on the equalities alone would wrongly drop the `> 5` rows.
pub(crate) fn flatten_or_eq(expr: &Expr, schema: &SchemaRef) -> Option<(String, Vec<ScalarValue>)> {
    let mut values = Vec::new();
    let column = or_of_equalities(expr, EqualityTarget::Bare(schema), &mut |value| {
        values.push(value.clone());
        Some(())
    })?;
    Some((column.to_owned(), values))
}

/// What an equality of [`or_of_equalities`] compares to a literal.
#[derive(Clone, Copy)]
enum EqualityTarget<'s> {
    /// A bare column of the schema.
    Bare(&'s SchemaRef),
    /// `lower()` of a bare column.
    Lowered,
}

impl EqualityTarget<'_> {
    fn column(self, expr: &Expr) -> Option<&str> {
        match self {
            Self::Bare(schema) => match expr {
                Expr::Column(c) if schema.field_with_name(&c.name).is_ok() => Some(&c.name),
                _ => None,
            },
            Self::Lowered => lowercased_column(expr).map(|column| column.name.as_str()),
        }
    }
}

/// The one column an `OR` tree of `target = literal` branches compares, each literal handed to
/// `value`; `None` once a branch is anything else, compares another column, or `value` refuses
/// its literal.
fn or_of_equalities<'e>(
    expr: &'e Expr,
    target: EqualityTarget<'_>,
    value: &mut dyn FnMut(&ScalarValue) -> Option<()>,
) -> Option<&'e str> {
    match expr {
        Expr::BinaryExpr(be) if be.op == Operator::Or => {
            let left = or_of_equalities(&be.left, target, value)?;
            let right = or_of_equalities(&be.right, target, value)?;
            (left == right).then_some(left)
        }
        Expr::BinaryExpr(be) if be.op == Operator::Eq => {
            let (column, literal) = match (be.left.as_ref(), be.right.as_ref()) {
                (side, Expr::Literal(literal, _)) | (Expr::Literal(literal, _), side) => {
                    (target.column(side)?, literal)
                }
                _ => return None,
            };
            value(literal)?;
            Some(column)
        }
        _ => None,
    }
}

/// Build prune leaves for the `column IS NULL` / `IS NOT NULL` filters in
/// `filters`. Each lowers to a `NullCheck` leaf that skips a manifest part
/// or superfile only when its null stats prove no row can match. A wrapped
/// inner (`CAST(c) IS NULL`) or an unknown column yields no leaf.
pub(crate) fn exprs_to_null_leaves(filters: &[Expr], schema: &SchemaRef) -> Vec<PruneLeaf> {
    let mut out = Vec::new();
    for filter in filters {
        collect_null_leaves(filter, schema, &mut out);
    }
    out
}

/// Recurse one filter expression: the `IS NULL` / `IS NOT NULL` arms emit
/// a leaf, `AND` and aliases descend, anything else yields nothing.
fn collect_null_leaves(expr: &Expr, schema: &SchemaRef, out: &mut Vec<PruneLeaf>) {
    match expr {
        Expr::Alias(a) => collect_null_leaves(&a.expr, schema, out),
        Expr::BinaryExpr(be) if be.op == Operator::And => {
            collect_null_leaves(&be.left, schema, out);
            collect_null_leaves(&be.right, schema, out);
        }
        Expr::IsNull(inner) => push_null_leaf(inner, true, schema, out),
        Expr::IsNotNull(inner) => push_null_leaf(inner, false, schema, out),
        _ => {}
    }
}

/// Push a [`PruneLeaf::LowercasedValueSet`] for each conjunct of `expr` that lists the values of
/// `lower(column)`. One value on a text-indexed column adds none: the term index answers it
/// without reading the column's statistics.
fn collect_lowercased_value_sets(
    expr: &Expr,
    schema: &SchemaRef,
    fts_cols: &HashSet<&str>,
    out: &mut Vec<PruneLeaf>,
) {
    if let Expr::Alias(a) = expr {
        return collect_lowercased_value_sets(&a.expr, schema, fts_cols, out);
    }
    if let Expr::BinaryExpr(be) = expr
        && be.op == Operator::And
    {
        collect_lowercased_value_sets(&be.left, schema, fts_cols, out);
        return collect_lowercased_value_sets(&be.right, schema, fts_cols, out);
    }
    let mut values = HashSet::new();
    if let Some(column) = listed_values(expr, EqualityTarget::Lowered, &mut values)
        && schema.field_with_name(column).is_ok()
        && (values.len() != 1 || !fts_cols.contains(column))
    {
        out.push(PruneLeaf::LowercasedValueSet {
            column: column.to_owned(),
            values,
        });
    }
}

/// Add to `values` the texts `expr` lists for one column, as `target` reads it, and return the
/// column: an equality, an `IN` list, or an `OR` of equalities. `None` for any other shape.
fn listed_values<'a>(
    expr: &'a Expr,
    target: EqualityTarget<'_>,
    values: &mut HashSet<String>,
) -> Option<&'a str> {
    let mut add = |value: &ScalarValue| {
        // A NULL matches no row.
        if !value.is_null() {
            values.insert(scalar_str(value)?.to_owned());
        }
        Some(())
    };
    let Expr::InList(il) = expr else {
        return or_of_equalities(expr, target, &mut add);
    };
    if il.negated {
        return None;
    }
    let column = target.column(&il.expr)?;
    for value in &il.list {
        let Expr::Literal(value, _) = value else {
            return None;
        };
        add(value)?;
    }
    Some(column)
}

/// Push a `NullCheck` leaf when `inner` is a bare column in the schema;
/// anything wrapped (cast, arithmetic) declines.
fn push_null_leaf(inner: &Expr, want_null: bool, schema: &SchemaRef, out: &mut Vec<PruneLeaf>) {
    if let Expr::Column(c) = inner
        && schema.field_with_name(&c.name).is_ok()
    {
        out.push(PruneLeaf::NullCheck {
            column: c.name.clone(),
            want_null,
        });
    }
}

/// Recurse through `AND` nodes, pushing any recognized
/// `column <op> literal` leaf into `out`, a boolean column tested on its own
/// ([`flag_test`]) included.
fn collect_conjuncts(expr: &Expr, schema: &SchemaRef, out: &mut Vec<ScalarPredicate>) {
    if let Some(p) = flag_test(expr, schema) {
        out.push(p);
        return;
    }
    if let Expr::BinaryExpr(be) = expr {
        if be.op == Operator::And {
            collect_conjuncts(&be.left, schema, out);
            collect_conjuncts(&be.right, schema, out);
        } else if let Some(p) = leaf_to_predicate(&be.left, be.op, &be.right, schema) {
            out.push(p);
        }
    }
}

/// A boolean column tested on its own as the `column = literal` it means
/// in a filter: `flag` and `flag IS TRUE` keep the rows where it is true,
/// `NOT flag` and `flag IS FALSE` those where it is false, and none of them
/// keeps a row where it is null, just as the equality does not. The
/// planner simplifies `flag = true` to `flag` before a scan sees it, so
/// without this a filter on a flag reads every file.
pub(crate) fn flag_test(expr: &Expr, schema: &SchemaRef) -> Option<ScalarPredicate> {
    let (column, value) = flag_shape(expr)?;
    let (_, field) = schema.column_with_name(&column.name)?;
    (field.data_type() == &DataType::Boolean).then(|| ScalarPredicate {
        column: column.name.clone(),
        op: ScalarOp::Eq,
        value: ScalarValue::Boolean(Some(value)),
    })
}

/// The column a filter tests on its own and the value it keeps rows for:
/// `c` and `c IS TRUE` keep `true`, `NOT c` and `c IS FALSE` keep `false`.
/// Reads the shape only, not the column's type: [`flag_test`] checks that
/// against the schema, and the covered-aggregate rewrite, which has no
/// schema, classifies files on the column's statistics, which a column of
/// another type never matches against a boolean.
pub(crate) fn flag_shape(expr: &Expr) -> Option<(&Column, bool)> {
    match expr {
        Expr::Column(c) => Some((c, true)),
        Expr::IsTrue(inner) => Some((inner.try_as_col()?, true)),
        Expr::Not(inner) | Expr::IsFalse(inner) => Some((inner.try_as_col()?, false)),
        _ => None,
    }
}

/// Convert a single `left <op> right` comparison into a
/// [`ScalarPredicate`] when it's `column <op> literal` or
/// `literal <op> column` over a known column; else `None`.
fn leaf_to_predicate(
    left: &Expr,
    op: Operator,
    right: &Expr,
    schema: &SchemaRef,
) -> Option<ScalarPredicate> {
    let (column, value, scalar_op) = match (left, right) {
        (Expr::Column(c), Expr::Literal(v, _)) => (&c.name, v, map_op(op)?),
        (Expr::Literal(v, _), Expr::Column(c)) => (&c.name, v, flip_op(map_op(op)?)),
        _ => return None,
    };
    // Guard against columns not in the scalar schema (e.g. a typo
    // would already fail planning, but be defensive).
    schema.field_with_name(column).ok()?;
    Some(ScalarPredicate {
        column: column.clone(),
        op: scalar_op,
        value: value.clone(),
    })
}

/// Map a DataFusion comparison [`Operator`] to a [`ScalarOp`].
/// Non-comparison operators return `None` (no pruning).
fn map_op(op: Operator) -> Option<ScalarOp> {
    match op {
        Operator::Eq => Some(ScalarOp::Eq),
        Operator::NotEq => Some(ScalarOp::NotEq),
        Operator::Lt => Some(ScalarOp::Lt),
        Operator::LtEq => Some(ScalarOp::LtEq),
        Operator::Gt => Some(ScalarOp::Gt),
        Operator::GtEq => Some(ScalarOp::GtEq),
        _ => None,
    }
}

/// Flip a comparison so `literal <op> column` becomes the
/// equivalent `column <flipped> literal` (e.g. `5 < x` ⟺ `x > 5`).
fn flip_op(op: ScalarOp) -> ScalarOp {
    match op {
        ScalarOp::Eq => ScalarOp::Eq,
        ScalarOp::NotEq => ScalarOp::NotEq,
        ScalarOp::Lt => ScalarOp::Gt,
        ScalarOp::LtEq => ScalarOp::GtEq,
        ScalarOp::Gt => ScalarOp::Lt,
        ScalarOp::GtEq => ScalarOp::LtEq,
    }
}

/// Why a top-k walk left its rows to the scan, shown on the scan in `EXPLAIN`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum WalkFallback {
    /// The index cannot answer exactly, or the walk read its limit of rows.
    CannotAnswer,
    /// A window of rows did not fit the connection's memory budget.
    OverBudget,
    /// A delete the walk did not see removed a row it found.
    RowDeleted,
    /// Any other error.
    Failed,
}

impl WalkFallback {
    fn reason(self) -> &'static str {
        match self {
            Self::CannotAnswer => "it cannot answer exactly",
            Self::OverBudget => "a window over the memory limit",
            Self::RowDeleted => "a row it found was deleted",
            Self::Failed => "it failed",
        }
    }
}

/// Logs why the walk left its rows to the scan, which then reads every row.
fn walk_fell_back(
    survivors: &[Arc<SuperfileEntry>],
    cause: WalkFallback,
) -> Result<HashMap<Uuid, RoaringBitmap>, WalkFallback> {
    debug!(
        ?cause,
        files = survivors.len(),
        "the top-k walk left its rows to the scan"
    );
    #[cfg(test)]
    walk_probe::count(survivors, cause);
    Err(cause)
}

/// Counts the scan footer derives of watched superfiles, by whether each ran with a statement's
/// stop.
#[cfg(test)]
pub(crate) mod derive_stops {
    use std::{
        collections::HashMap,
        sync::{Mutex, PoisonError},
    };

    use uuid::Uuid;

    /// Each watched superfile's derives so far: with a statement's stop, and without one.
    static WATCHED: Mutex<Option<HashMap<Uuid, (usize, usize)>>> = Mutex::new(None);

    /// Count `superfiles`' derives from now on.
    pub(crate) fn watch(superfiles: impl IntoIterator<Item = Uuid>) {
        WATCHED
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get_or_insert_with(HashMap::new)
            .extend(superfiles.into_iter().map(|superfile| (superfile, (0, 0))));
    }

    /// Count a derive of `superfile`, when it is watched.
    pub(crate) fn derived(superfile: Uuid, with_stop: bool) {
        let mut watched = WATCHED.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some((stopped, unstopped)) = watched
            .as_mut()
            .and_then(|watched| watched.get_mut(&superfile))
        {
            *if with_stop { stopped } else { unstopped } += 1;
        }
    }

    /// `superfiles`' derives so far: with a statement's stop, and without one.
    pub(crate) fn of(superfiles: &[Uuid]) -> (usize, usize) {
        let watched = WATCHED.lock().unwrap_or_else(PoisonError::into_inner);
        superfiles
            .iter()
            .filter_map(|superfile| watched.as_ref()?.get(superfile))
            .fold((0, 0), |(stopped, unstopped), (with, without)| {
                (stopped + with, unstopped + without)
            })
    }
}

/// Test hooks into the top-k over one table, named by one of its files: run an action between the
/// walk and its deletes check, make the walk or the id read fail, count walks and why they fell
/// back, and record the rows the top-k handed its scan.
#[cfg(test)]
pub(crate) mod walk_probe {
    use std::{
        collections::HashMap,
        sync::{Arc, Mutex},
    };

    use roaring::RoaringBitmap;
    use uuid::Uuid;

    use crate::supertable::{
        SuperfileEntry,
        error::QueryError,
        query::{SuperfileHit, provider::WalkFallback},
    };

    /// What a test armed for the table holding a superfile.
    #[derive(Default)]
    struct Armed {
        after_walk: Option<Box<dyn FnOnce() + Send>>,
        fail_with: Option<QueryError>,
        fail_id_read: Option<QueryError>,
        fallbacks: Vec<WalkFallback>,
        handed: Option<u64>,
        walks: usize,
        windows: usize,
        walked: usize,
        exact_reads: usize,
        lookups: usize,
        pages_pruned: usize,
        ordered_by_index: usize,
        negations_skipped: usize,
        text_checked: u64,
    }

    static ARMED: Mutex<Option<HashMap<Uuid, Armed>>> = Mutex::new(None);

    fn with<T>(survivors: &[Arc<SuperfileEntry>], f: impl FnOnce(&mut Armed) -> T) -> Option<T> {
        let mut armed = ARMED.lock().expect("probe lock");
        let armed = armed.as_mut()?;
        let id = survivors
            .iter()
            .map(|e| e.superfile_id)
            .find(|id| armed.contains_key(id))?;
        armed.get_mut(&id).map(f)
    }

    fn watched<T>(superfile: Uuid, f: impl FnOnce(&mut Armed) -> T) -> Option<T> {
        ARMED
            .lock()
            .expect("probe lock")
            .as_mut()?
            .get_mut(&superfile)
            .map(f)
    }

    /// Count one read of `superfile`'s exact rows, when it is watched.
    pub(crate) fn exact_read(superfile: Uuid) {
        watched(superfile, |a| a.exact_reads += 1);
    }

    /// Count one round of term index lookups over the watched table.
    pub(crate) fn terms_located(files: &[Arc<SuperfileEntry>]) {
        with(files, |a| a.lookups += 1);
    }

    /// Count one direct page that prunes the table holding `files`.
    pub(crate) fn page_pruned(files: &[Arc<SuperfileEntry>]) {
        with(files, |a| a.pages_pruned += 1);
    }

    /// How many direct pages pruned the watched table.
    pub(crate) fn pages_pruned(superfile: Uuid) -> usize {
        watched(superfile, |a| a.pages_pruned).unwrap_or(0)
    }

    /// How many rounds of term index lookups ran over the watched table.
    pub(crate) fn term_lookups(superfile: Uuid) -> usize {
        watched(superfile, |a| a.lookups).unwrap_or(0)
    }

    /// Count one selection over the watched table ordered from the range index.
    pub(crate) fn order_by_index(files: &[Arc<SuperfileEntry>]) {
        with(files, |a| a.ordered_by_index += 1);
    }

    /// How many selections over the watched table were ordered from the range index.
    pub(crate) fn orders_by_index(superfile: Uuid) -> usize {
        watched(superfile, |a| a.ordered_by_index).unwrap_or(0)
    }

    /// Count one memo of the watched `superfile` built without its negated terms.
    pub(crate) fn negation_skipped(superfile: Uuid) {
        watched(superfile, |a| a.negations_skipped += 1);
    }

    /// Count `rows` of the watched `superfile` checked against their text beside a `NOT`.
    pub(crate) fn text_checked(superfile: Uuid, rows: u64) {
        watched(superfile, |a| a.text_checked += rows);
    }

    /// How many rows of the watched `superfile` were checked against their text beside a `NOT`.
    pub(crate) fn rows_text_checked(superfile: Uuid) -> u64 {
        watched(superfile, |a| a.text_checked).unwrap_or(0)
    }

    /// How many memos of the watched `superfile` were built without its negated terms.
    pub(crate) fn negations_skipped(superfile: Uuid) -> usize {
        watched(superfile, |a| a.negations_skipped).unwrap_or(0)
    }

    /// How many times the watched `superfile`'s exact rows were read.
    pub(crate) fn exact_reads(superfile: Uuid) -> usize {
        watched(superfile, |a| a.exact_reads).unwrap_or(0)
    }

    /// Watch walks over the table holding `superfile`.
    pub(crate) fn watch(superfile: Uuid) {
        ARMED
            .lock()
            .expect("probe lock")
            .get_or_insert_with(HashMap::new)
            .insert(superfile, Armed::default());
    }

    /// Run `action` once, after the next walk over the watched table.
    pub(crate) fn after_next_walk(superfile: Uuid, action: Box<dyn FnOnce() + Send>) {
        watched(superfile, |a| a.after_walk = Some(action));
    }

    /// Make the next walk over the watched table fail with `error`.
    pub(crate) fn fail_next_walk(superfile: Uuid, error: QueryError) {
        watched(superfile, |a| a.fail_with = Some(error));
    }

    /// Make the next id read of a top-k over the watched table fail with `error`.
    pub(crate) fn fail_next_id_read(superfile: Uuid, error: QueryError) {
        watched(superfile, |a| a.fail_id_read = Some(error));
    }

    /// Whether an id-read failure armed for the watched table is still waiting to fire.
    pub(crate) fn id_read_armed(superfile: Uuid) -> bool {
        watched(superfile, |a| a.fail_id_read.is_some()).unwrap_or(false)
    }

    /// Rows the top-k of the last scan over the watched table handed it, `None` when it handed no
    /// rows (no top-k, or one that scans every file).
    pub(crate) fn rows_handed(superfile: Uuid) -> Option<u64> {
        watched(superfile, |a| a.handed).flatten()
    }

    /// A scan over the table of `files` was handed `rows` by its top-k.
    pub(super) fn scan_handed(
        files: &[Arc<SuperfileEntry>],
        rows: Option<&HashMap<Uuid, RoaringBitmap>>,
    ) {
        let handed = rows.map(|rows| rows.values().map(RoaringBitmap::len).sum());
        with(files, |a| a.handed = handed);
    }

    /// Walks started over the watched table.
    pub(crate) fn walks(superfile: Uuid) -> usize {
        watched(superfile, |a| a.walks).unwrap_or(0)
    }

    /// Windows read, and rows walked in them, by walks over the watched table.
    pub(crate) fn windows(superfile: Uuid) -> (usize, usize) {
        watched(superfile, |a| (a.windows, a.walked)).unwrap_or_default()
    }

    /// A walk over the table of `files` read a window of `rows` rows.
    pub(crate) fn window_read(files: &[Arc<SuperfileEntry>], rows: usize) {
        with(files, |a| {
            a.windows += 1;
            a.walked += rows;
        });
    }

    /// A walk started over the table of `files`, the table's own list as a walk can read none.
    pub(super) fn walk_started(files: &[Arc<SuperfileEntry>]) {
        with(files, |a| a.walks += 1);
    }

    /// Why walks over the watched table fell back, in order.
    pub(crate) fn fallbacks(superfile: Uuid) -> Vec<WalkFallback> {
        watched(superfile, |a| a.fallbacks.clone()).unwrap_or_default()
    }

    pub(super) fn inject(
        survivors: &[Arc<SuperfileEntry>],
        walked: Result<Option<Vec<SuperfileHit>>, QueryError>,
    ) -> Result<Option<Vec<SuperfileHit>>, QueryError> {
        match with(survivors, |a| a.fail_with.take()).flatten() {
            Some(error) => Err(error),
            None => walked,
        }
    }

    /// `read`, or the error armed for the next id read of a top-k over the table of `survivors`.
    pub(super) fn inject_id_read<T>(
        survivors: &[Arc<SuperfileEntry>],
        read: Result<T, QueryError>,
    ) -> Result<T, QueryError> {
        with(survivors, |a| a.fail_id_read.take())
            .flatten()
            .map_or(read, Err)
    }

    pub(super) fn after_walk(survivors: &[Arc<SuperfileEntry>]) {
        // Run outside the lock: the action may walk again.
        if let Some(action) = with(survivors, |a| a.after_walk.take()).flatten() {
            action();
        }
    }

    pub(super) fn count(survivors: &[Arc<SuperfileEntry>], cause: WalkFallback) {
        with(survivors, |a| a.fallbacks.push(cause));
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use std::{
        collections::{BTreeMap, HashMap},
        hash::{DefaultHasher, Hash, Hasher},
        ops::Range,
        slice::from_ref,
        sync::{LazyLock, atomic::Ordering, mpsc::channel},
        thread,
        time::Duration,
    };

    use arrow::{
        compute::{
            filter_record_batch,
            kernels::{
                boolean::or,
                cmp::{gt_eq, lt},
            },
        },
        util::{
            display::{ArrayFormatter, FormatOptions},
            pretty::pretty_format_batches,
        },
    };
    use arrow_array::{
        Array, BooleanArray, Date32Array, Decimal128Array, Float32Array, Float64Array, Int64Array,
        LargeStringArray, RecordBatch, RecordBatchIterator, StringArray, StructArray,
        TimestampNanosecondArray, TimestampSecondArray, cast::AsArray,
    };
    use arrow_schema::{DataType, Field, Schema, TimeUnit};
    use datafusion::{
        common::DFSchema,
        datasource::physical_plan::FileGroup,
        execution::context::ExecutionProps,
        physical_expr::{
            PhysicalExpr, create_physical_expr, expressions::DynamicFilterPhysicalExpr,
        },
        physical_expr_adapter::PhysicalExprAdapterFactory,
        physical_plan::{
            StatisticsArgs, StatisticsContext, collect, execute_stream, joins::HashJoinExec,
        },
        prelude::{Expr, SessionContext, cast, col, lit, lower},
        scalar::ScalarValue,
    };
    use futures::StreamExt;
    use object_store::OBJECT_STORE_COALESCE_DEFAULT;
    use parquet::{
        arrow::{
            ArrowWriter,
            arrow_reader::{RowSelection, RowSelector},
        },
        file::{
            metadata::RowGroupMetaData, properties::WriterProperties,
            statistics::Statistics as ParquetStatistics,
        },
    };
    use rand::{RngExt, SeedableRng, rngs::StdRng};
    use rayon::ThreadPoolBuilder;
    use tempfile::TempDir;
    use tokio::runtime;

    use super::*;
    use crate::{
        config::{CompactionSettings, OptimizeOptions},
        memory::{ConnectionMemoryBudget, Reclaim, stop::stopping},
        runtime_metrics::op_stats::{current, with_op_stats},
        storage::{LocalFsStorageProvider, StorageProvider},
        superfile::{
            builder::FtsConfig,
            fts::{
                analysis::{Analyzer, Stemmer, Stopwords, chain_tokenizer},
                tokenize::StandardTokenizer,
            },
            reader::overall_selection,
            vector::layout::VectorLayout,
        },
        supertable::{
            Supertable, SupertableOptions,
            hydrate::hydrate_from_reader,
            manifest::{
                ScalarStats, ScalarStatsAgg, SuperfileUri, column_hll,
                disk_cache::MetadataDiskCache,
                summaries::{MANIFEST_SUMMARIES_DIR, SummariesSection},
            },
            query::{
                column_cache::DecodedColumnCache,
                covered_agg::prepare_aggregate_inputs,
                read_ahead::{
                    PAGE_READ_THROUGH_BYTES, file_pruning, fixture, parsed_file_schema,
                    statistics_pruned,
                },
                sql::sql_session_context,
                text_match::TextQuery,
            },
            reader_cache::disk::{
                HeapBudget,
                test_support::{
                    PROMOTE_TIMEOUT, RecordingStorage, cache_buffered, hold_every_fill_slot,
                    lazy_entries, reclaimable_lazy_entries,
                },
            },
            schema::change::{FieldPatch, SchemaPatch},
        },
        test_helpers::{
            build_title_batch, default_disk_cache, default_supertable_options, default_tokenizer,
            fault_storage::{FaultOp, FaultStorage},
            fid, lazy_foreground_disk_cache,
            slow_storage::SlowStorage,
            title_supertable_options,
        },
    };

    /// Per-column tokenizer resolver for the pruning-walker tests: every
    /// column resolves to the default `standard` analyzer.
    fn standard_resolver(_col: &str) -> Option<Arc<dyn Tokenizer>> {
        Some(default_tokenizer())
    }

    /// `view_string_schema` views scalar `Utf8`/`LargeUtf8` columns as
    /// `Utf8View`, but leaves FTS columns as-is (their bloom / term-range
    /// pruning resolves by the stored type) and passes non-string columns
    /// through. Nullability and metadata are preserved.
    #[test]
    fn view_string_schema_views_scalars_excludes_fts_and_nonstrings() {
        let mut schema_md = HashMap::new();
        schema_md.insert("k".to_string(), "v".to_string());
        // `category` carries per-field metadata: it must survive the retype
        // (the reason we clone the field instead of `Field::new`).
        let mut field_md = HashMap::new();
        field_md.insert("ext".to_string(), "tag".to_string());
        let schema = Schema::new_with_metadata(
            vec![
                Field::new("category", DataType::LargeUtf8, false).with_metadata(field_md), // -> view
                Field::new("body", DataType::LargeUtf8, false), // FTS -> unchanged
                Field::new("small", DataType::Utf8, true),      // scalar Utf8 -> view
                Field::new("n", DataType::Int64, false),        // non-string -> unchanged
            ],
            schema_md,
        );
        let fts: HashSet<&str> = ["body"].into_iter().collect();

        let out = view_string_schema(&schema, &fts);
        assert_eq!(
            out.field(0).data_type(),
            &DataType::Utf8View,
            "scalar LargeUtf8 becomes a view"
        );
        assert_eq!(
            out.field(0).metadata().get("ext").map(String::as_str),
            Some("tag"),
            "per-field metadata must survive the retype"
        );
        assert_eq!(
            out.field(1).data_type(),
            &DataType::LargeUtf8,
            "FTS column must stay LargeUtf8 or pruning silently breaks"
        );
        assert_eq!(
            out.field(2).data_type(),
            &DataType::Utf8View,
            "scalar Utf8 becomes a view"
        );
        assert!(out.field(2).is_nullable(), "nullability preserved");
        assert_eq!(
            out.field(3).data_type(),
            &DataType::Int64,
            "non-string column untouched"
        );
        assert_eq!(
            out.metadata().get("k").map(String::as_str),
            Some("v"),
            "schema-level metadata preserved"
        );
    }

    /// Build an in-memory Parquet file of `Int64` values `0..total`
    /// split into row groups of `rg_size` rows each.
    fn parquet_with_row_groups(total: i64, rg_size: usize) -> Bytes {
        use parquet::{arrow::ArrowWriter, file::properties::WriterProperties};

        let schema = Arc::new(Schema::new(vec![Field::new("v", DataType::Int64, false)]));
        let arr = Int64Array::from((0..total).collect::<Vec<_>>());
        let batch = RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(arr)]).expect("batch");
        let props = WriterProperties::builder()
            .set_max_row_group_row_count(Some(rg_size))
            .build();
        let mut buf = Vec::new();
        {
            let mut w =
                ArrowWriter::try_new(&mut buf, Arc::clone(&schema), Some(props)).expect("writer");
            w.write(&batch).expect("write");
            w.close().expect("close");
        }
        Bytes::from(buf)
    }

    /// Decode `bytes` honoring `plan`'s row-group + row selection and
    /// return the surviving `v` values in order.
    fn read_with_plan(bytes: &Bytes, plan: ParquetAccessPlan) -> Vec<i64> {
        let meta = ParquetRecordBatchReaderBuilder::try_new(bytes.clone())
            .expect("meta")
            .metadata()
            .clone();
        let row_groups = plan.row_group_indexes();
        let selection = overall_selection(plan, meta.row_groups()).expect("overall selection");
        let mut builder = ParquetRecordBatchReaderBuilder::try_new(bytes.clone())
            .expect("builder")
            .with_row_groups(row_groups);
        if let Some(sel) = selection {
            builder = builder.with_row_selection(sel);
        }
        let reader = builder.build().expect("reader");
        let mut got = Vec::new();
        for b in reader {
            let b = b.expect("batch");
            let c = b
                .column(0)
                .as_any()
                .downcast_ref::<Int64Array>()
                .expect("int64 col");
            for i in 0..c.len() {
                got.push(c.value(i));
            }
        }
        got
    }

    /// `flip_op` swaps a comparison to read column-on-right as column-on-left;
    /// equality operators are unchanged.
    #[test]
    fn flip_op_swaps_directional_comparisons() {
        use super::{ScalarOp, flip_op};
        assert!(matches!(flip_op(ScalarOp::Lt), ScalarOp::Gt));
        assert!(matches!(flip_op(ScalarOp::LtEq), ScalarOp::GtEq));
        assert!(matches!(flip_op(ScalarOp::Gt), ScalarOp::Lt));
        assert!(matches!(flip_op(ScalarOp::GtEq), ScalarOp::LtEq));
        assert!(matches!(flip_op(ScalarOp::Eq), ScalarOp::Eq));
        assert!(matches!(flip_op(ScalarOp::NotEq), ScalarOp::NotEq));
    }

    /// `collect_null_leaves` emits a leaf per `IS [NOT] NULL` on a known
    /// column, descends `AND`, and declines unknown columns.
    #[test]
    fn collect_null_leaves_emits_for_known_columns_under_and() {
        use std::sync::Arc;

        use arrow_schema::{DataType, Field, Schema, SchemaRef};
        use datafusion::prelude::col;
        let schema: SchemaRef = Arc::new(Schema::new(vec![
            Field::new("a", DataType::Int64, true),
            Field::new("b", DataType::Utf8, true),
        ]));
        let expr = col("a").is_null().and(col("b").is_not_null());
        let mut out = Vec::new();
        super::collect_null_leaves(&expr, &schema, &mut out);
        assert_eq!(out.len(), 2, "one leaf per null-check on a known column");

        let mut unknown = Vec::new();
        super::collect_null_leaves(&col("missing").is_null(), &schema, &mut unknown);
        assert!(unknown.is_empty(), "unknown column declines");
    }

    #[test]
    fn tombstone_access_plan_none_when_no_deletes_in_file() {
        let bytes = parquet_with_row_groups(12, 4);
        // Tombstone an id past the end of the file → nothing selected.
        let mut bm = RoaringBitmap::new();
        bm.insert(99);
        assert!(
            tombstone_access_plan(&bytes, &bm).expect("plan").is_none(),
            "no deleted id falls inside the file → full scan (None)"
        );
    }

    #[test]
    fn tombstone_access_plan_skips_deleted_across_row_groups() {
        // 3 row groups of 4 rows: rg0=0..4, rg1=4..8, rg2=8..12.
        let bytes = parquet_with_row_groups(12, 4);

        // rg0: delete 0,1 (consecutive run at the start)
        // rg1: delete 4,5,6,7 (whole row group → Skip)
        // rg2: delete 10 (single row mid-group)
        let mut bm = RoaringBitmap::new();
        for id in [0u32, 1, 4, 5, 6, 7, 10] {
            bm.insert(id);
        }

        let plan = tombstone_access_plan(&bytes, &bm)
            .expect("plan")
            .expect("some deletes");

        // Whole-deleted row group is skipped entirely.
        assert!(!plan.should_scan(1), "fully-tombstoned row group 1 skipped");
        assert!(plan.should_scan(0));
        assert!(plan.should_scan(2));

        let survivors = read_with_plan(&bytes, plan);
        assert_eq!(survivors, vec![2, 3, 8, 9, 11]);
    }

    #[test]
    fn tombstone_access_plan_handles_alternating_and_boundary_deletes() {
        // Single row group of 8 rows with an alternating pattern plus
        // the last row deleted (exercises the trailing-select branch).
        let bytes = parquet_with_row_groups(8, 8);
        let mut bm = RoaringBitmap::new();
        for id in [0u32, 2, 4, 7] {
            bm.insert(id);
        }
        let plan = tombstone_access_plan(&bytes, &bm)
            .expect("plan")
            .expect("some deletes");
        let survivors = read_with_plan(&bytes, plan);
        assert_eq!(survivors, vec![1, 3, 5, 6]);
    }

    fn schema_xy() -> SchemaRef {
        Arc::new(Schema::new(vec![
            Field::new("x", DataType::Int64, true),
            Field::new("y", DataType::Int64, true),
        ]))
    }

    #[test]
    fn col_op_lit_maps_directly() {
        let s = schema_xy();
        let preds = exprs_to_scalar_predicates(&[col("x").gt(lit(5_i64))], &s);
        assert_eq!(preds.len(), 1);
        assert_eq!(preds[0].column, "x");
        assert_eq!(preds[0].op, ScalarOp::Gt);
        assert_eq!(preds[0].value, ScalarValue::Int64(Some(5)));
    }

    #[test]
    fn lit_op_col_flips_operator() {
        // `5 < x`  ⟺  `x > 5`
        let s = schema_xy();
        let preds = exprs_to_scalar_predicates(&[lit(5_i64).lt(col("x"))], &s);
        assert_eq!(preds.len(), 1);
        assert_eq!(preds[0].column, "x");
        assert_eq!(preds[0].op, ScalarOp::Gt);
        assert_eq!(preds[0].value, ScalarValue::Int64(Some(5)));
    }

    #[test]
    fn and_is_flattened_into_two_predicates() {
        let s = schema_xy();
        let expr = col("x").gt_eq(lit(5_i64)).and(col("x").lt_eq(lit(8_i64)));
        let preds = exprs_to_scalar_predicates(&[expr], &s);
        assert_eq!(preds.len(), 2);
        assert_eq!(preds[0].op, ScalarOp::GtEq);
        assert_eq!(preds[1].op, ScalarOp::LtEq);
    }

    #[test]
    fn multiple_top_level_filters_each_contribute() {
        let s = schema_xy();
        let preds =
            exprs_to_scalar_predicates(&[col("x").gt(lit(1_i64)), col("y").lt(lit(9_i64))], &s);
        assert_eq!(preds.len(), 2);
        assert_eq!(preds[0].column, "x");
        assert_eq!(preds[1].column, "y");
    }

    /// A boolean column tested on its own prunes as the equality it means;
    /// a column of another type is never one, and `NOT` over anything but a
    /// bare column is not read.
    #[test]
    fn a_flag_tested_alone_is_its_equality() {
        let s: SchemaRef = Arc::new(Schema::new(vec![
            Field::new("flag", DataType::Boolean, true),
            Field::new("x", DataType::Int64, true),
        ]));
        let one = |expr: Expr| {
            let preds = exprs_to_scalar_predicates(&[expr], &s);
            preds
                .into_iter()
                .map(|p| (p.column, p.op, p.value))
                .collect::<Vec<_>>()
        };
        let flag = |value: bool| {
            vec![(
                "flag".to_string(),
                ScalarOp::Eq,
                ScalarValue::Boolean(Some(value)),
            )]
        };
        assert_eq!(one(col("flag")), flag(true));
        assert_eq!(one(col("flag").is_true()), flag(true));
        assert_eq!(one(!col("flag")), flag(false));
        assert_eq!(one(col("flag").is_false()), flag(false));
        assert!(one(!col("x").gt(lit(1_i64))).is_empty());
        assert!(one(col("x")).is_empty(), "a bare column of another type");
        assert!(
            one(!col("x")).is_empty(),
            "NOT over a column of another type"
        );
        assert!(one(col("flag").is_not_true()).is_empty());
        assert!(one(col("flag").is_not_false()).is_empty());
        let both = exprs_to_scalar_predicates(&[col("flag").and(col("x").gt(lit(1_i64)))], &s);
        assert_eq!(both.len(), 2);
        assert_eq!(both[0].column, "flag");
    }

    #[test]
    fn col_op_col_is_ignored() {
        let s = schema_xy();
        let preds = exprs_to_scalar_predicates(&[col("x").gt(col("y"))], &s);
        assert!(preds.is_empty());
    }

    /// The `(column, value-count)` of each `ScalarValueSet` leaf, for asserting
    /// extraction without matching on the full enum.
    fn value_set_leaves(filters: &[Expr], schema: &SchemaRef) -> Vec<(String, usize)> {
        // No FTS columns / tokenizer → only the scalar min/max leaf.
        exprs_to_value_set_leaves(filters, schema, &HashSet::new(), &standard_resolver)
            .into_iter()
            .map(|l| match l {
                PruneLeaf::ScalarValueSet { column, values } => (column, values.len()),
                _ => panic!("expected a ScalarValueSet leaf"),
            })
            .collect()
    }

    #[test]
    fn in_list_lowers_to_one_leaf_with_all_values() {
        let s = schema_xy();
        let expr = col("x").in_list(vec![lit(1_i64), lit(2_i64), lit(3_i64)], false);
        assert_eq!(value_set_leaves(&[expr], &s), vec![("x".to_string(), 3)]);
    }

    #[test]
    fn in_list_under_and_is_found() {
        let s = schema_xy();
        let expr = col("x")
            .gt(lit(0_i64))
            .and(col("y").in_list(vec![lit(7_i64)], false));
        assert_eq!(value_set_leaves(&[expr], &s), vec![("y".to_string(), 1)]);
    }

    #[test]
    fn in_list_under_alias_is_found() {
        // Filters reach us unaliased, but the descent must still find an
        // IN wrapped in an alias if one ever survives (a pure rename
        // doesn't change the column the leaf prunes on).
        let s = schema_xy();
        let expr = col("x")
            .in_list(vec![lit(1_i64), lit(2_i64)], false)
            .alias("k");
        assert_eq!(value_set_leaves(&[expr], &s), vec![("x".to_string(), 2)]);
    }

    #[test]
    fn or_of_equalities_lowers_like_an_in_list() {
        // `x = 1 OR x = 2` is `x IN (1, 2)` — one leaf, both values.
        let s = schema_xy();
        let expr = col("x").eq(lit(1_i64)).or(col("x").eq(lit(2_i64)));
        assert_eq!(value_set_leaves(&[expr], &s), vec![("x".to_string(), 2)]);
    }

    #[test]
    fn or_of_equalities_flattens_left_deep_tree() {
        // `x = 1 OR x = 2 OR x = 3` parses left-deep; all three collected.
        let s = schema_xy();
        let expr = col("x")
            .eq(lit(1_i64))
            .or(col("x").eq(lit(2_i64)))
            .or(col("x").eq(lit(3_i64)));
        assert_eq!(value_set_leaves(&[expr], &s), vec![("x".to_string(), 3)]);
    }

    #[test]
    fn or_with_literal_on_left_is_handled() {
        // `1 = x OR 2 = x` — operand order flipped; still recognized.
        let s = schema_xy();
        let expr = lit(1_i64).eq(col("x")).or(lit(2_i64).eq(col("x")));
        assert_eq!(value_set_leaves(&[expr], &s), vec![("x".to_string(), 2)]);
    }

    #[test]
    fn or_under_and_is_found() {
        // `x > 0 AND (y = 7 OR y = 8)` — the OR sits under the AND descent.
        let s = schema_xy();
        let expr = col("x")
            .gt(lit(0_i64))
            .and(col("y").eq(lit(7_i64)).or(col("y").eq(lit(8_i64))));
        assert_eq!(value_set_leaves(&[expr], &s), vec![("y".to_string(), 2)]);
    }

    #[test]
    fn or_across_columns_emits_no_leaf() {
        // `x = 1 OR y = 2` spans two columns — not one closed value set.
        let s = schema_xy();
        let expr = col("x").eq(lit(1_i64)).or(col("y").eq(lit(2_i64)));
        assert!(
            exprs_to_value_set_leaves(&[expr], &s, &HashSet::new(), &standard_resolver).is_empty()
        );
    }

    #[test]
    fn or_with_non_equality_branch_emits_no_leaf() {
        // `x = 1 OR x > 5` — pruning on `[1]` alone would drop the `> 5`
        // rows, so the whole OR declines.
        let s = schema_xy();
        let expr = col("x").eq(lit(1_i64)).or(col("x").gt(lit(5_i64)));
        assert!(
            exprs_to_value_set_leaves(&[expr], &s, &HashSet::new(), &standard_resolver).is_empty()
        );
    }

    #[test]
    fn or_with_cast_branch_emits_no_leaf() {
        // `CAST(x) = 1 OR CAST(x) = 2` — a cast crosses a coercion boundary
        // (literal type vs the column's native min/max), so decline.
        let s = schema_xy();
        let expr =
            cast(col("x"), DataType::Int32)
                .eq(lit(1_i32))
                .or(cast(col("x"), DataType::Int32).eq(lit(2_i32)));
        assert!(
            exprs_to_value_set_leaves(&[expr], &s, &HashSet::new(), &standard_resolver).is_empty()
        );
    }

    #[test]
    fn a_value_set_with_a_tokenless_value_has_no_term_bloom() {
        // '!!' and '' analyze to no token, so a superfile of only them is invisible to a term
        // bloom: the list keeps its min/max leaf and gets no term leaf. A NULL needs no term.
        let s = Arc::new(Schema::new(vec![Field::new("title", DataType::Utf8, true)]));
        let fts = HashSet::from(["title"]);
        let has_bloom = |list: Vec<Expr>| {
            let leaves = exprs_to_value_set_leaves(
                &[col("title").in_list(list, false)],
                &s,
                &fts,
                &standard_resolver,
            );
            assert!(
                leaves
                    .iter()
                    .any(|l| matches!(l, PruneLeaf::ScalarValueSet { .. })),
                "the min/max leaf stays"
            );
            leaves
                .iter()
                .any(|l| matches!(l, PruneLeaf::TermPresence { .. } | PruneLeaf::AnyOf(_)))
        };
        assert!(
            !has_bloom(vec![lit("!!"), lit("Foo Bar")]),
            "'!!' has no token"
        );
        assert!(!has_bloom(vec![lit(""), lit("Foo Bar")]), "'' has no token");
        assert!(
            has_bloom(vec![lit(ScalarValue::Utf8(None)), lit("Foo Bar")]),
            "a NULL keeps it"
        );
        assert!(
            has_bloom(vec![lit("Foo Bar"), lit("Bar Baz")]),
            "every value has a token"
        );
    }

    /// Assert that `expr`, a value set `'Foo Bar', 'Bar Baz'` on the FTS
    /// column `title`, yields the min/max leaf plus an `OR` with one
    /// `AND` term leaf per value.
    fn assert_one_and_leaf_per_value(expr: Expr) {
        let s = Arc::new(Schema::new(vec![Field::new("title", DataType::Utf8, true)]));
        let fts = HashSet::from(["title"]);
        let leaves = exprs_to_value_set_leaves(&[expr], &s, &fts, &standard_resolver);

        assert!(
            leaves
                .iter()
                .any(|l| matches!(l, PruneLeaf::ScalarValueSet { .. })),
            "scalar min/max leaf still emitted"
        );
        let branches = leaves
            .iter()
            .find_map(|l| match l {
                PruneLeaf::AnyOf(branches) => Some(branches),
                _ => None,
            })
            .expect("FTS column also emits an OR of per-value term leaves");
        let per_value: Vec<(&str, &Vec<String>, BoolMode)> = branches
            .iter()
            .map(|branch| match branch.as_slice() {
                [
                    PruneLeaf::TermPresence {
                        column,
                        terms,
                        mode,
                    },
                ] => (column.as_str(), terms, *mode),
                _ => panic!("one term leaf per value"),
            })
            .collect();
        assert_eq!(
            per_value,
            vec![
                (
                    "title",
                    &vec!["bar".to_string(), "baz".to_string()],
                    BoolMode::And
                ),
                (
                    "title",
                    &vec!["bar".to_string(), "foo".to_string()],
                    BoolMode::And
                ),
            ],
            "a superfile is kept only if it may hold all of one value's tokens"
        );
    }

    #[test]
    fn in_list_on_fts_column_also_emits_a_term_leaf_per_value() {
        // 'Foo Bar' -> [bar, foo]; 'Bar Baz' -> [bar, baz]. Each value's
        // tokens come out sorted-unique, in their own AND leaf.
        assert_one_and_leaf_per_value(
            col("title").in_list(vec![lit("Foo Bar"), lit("Bar Baz")], false),
        );
    }

    #[test]
    fn or_on_fts_column_also_emits_a_term_leaf_per_value() {
        // OR form of an FTS-column IN — same term + min/max leaves as the IN arm.
        assert_one_and_leaf_per_value(
            col("title")
                .eq(lit("Foo Bar"))
                .or(col("title").eq(lit("Bar Baz"))),
        );
    }

    #[test]
    fn a_value_set_of_one_token_values_is_one_or_of_its_terms() {
        // Each value is one token, so the OR of per-value ANDs is the plain OR,
        // and one leaf asks the index once for every value.
        let s = Arc::new(Schema::new(vec![Field::new("title", DataType::Utf8, true)]));
        let fts = HashSet::from(["title"]);
        let expr = col("title").in_list(vec![lit("Foo"), lit("bar"), lit("FOO")], false);
        let leaves = exprs_to_value_set_leaves(&[expr], &s, &fts, &standard_resolver);
        let terms = leaves
            .iter()
            .find_map(|l| match l {
                PruneLeaf::TermPresence { terms, mode, .. } if *mode == BoolMode::Or => Some(terms),
                _ => None,
            })
            .expect("one TermPresence{Or} leaf");
        assert_eq!(terms, &vec!["bar".to_string(), "foo".to_string()]);
        assert!(!leaves.iter().any(|l| matches!(l, PruneLeaf::AnyOf(_))));
    }

    #[test]
    fn negated_in_list_emits_no_leaf() {
        let s = schema_xy();
        let expr = col("x").in_list(vec![lit(1_i64)], true);
        assert!(
            exprs_to_value_set_leaves(&[expr], &s, &HashSet::new(), &standard_resolver).is_empty()
        );
    }

    /// The `(column, want_null)` of the first `NullCheck` leaf, if any.
    fn null_leaf(filters: &[Expr], schema: &SchemaRef) -> Option<(String, bool)> {
        exprs_to_null_leaves(filters, schema)
            .into_iter()
            .find_map(|l| match l {
                PruneLeaf::NullCheck { column, want_null } => Some((column, want_null)),
                _ => None,
            })
    }

    #[test]
    fn is_null_and_is_not_null_lower_to_null_check() {
        let s = schema_xy();
        assert_eq!(
            null_leaf(&[col("x").is_null()], &s),
            Some(("x".to_string(), true))
        );
        assert_eq!(
            null_leaf(&[col("x").is_not_null()], &s),
            Some(("x".to_string(), false))
        );
    }

    #[test]
    fn null_check_on_wrapped_inner_emits_no_leaf() {
        // `CAST(x) IS NULL` — inner isn't a bare column.
        let s = schema_xy();
        let expr = cast(col("x"), DataType::Int32).is_null();
        assert!(exprs_to_null_leaves(&[expr], &s).is_empty());
    }

    #[test]
    fn null_check_on_unknown_column_emits_no_leaf() {
        let s = schema_xy();
        assert!(exprs_to_null_leaves(&[col("z").is_null()], &s).is_empty());
    }

    #[test]
    fn null_check_under_and_is_found() {
        let s = schema_xy();
        let expr = col("x").gt(lit(0_i64)).and(col("y").is_null());
        assert_eq!(null_leaf(&[expr], &s), Some(("y".to_string(), true)));
    }

    #[test]
    fn in_list_with_non_literal_item_emits_no_leaf() {
        let s = schema_xy();
        // `x IN (1, y)` — `y` is a column, not a literal; can't bound min/max.
        let expr = col("x").in_list(vec![lit(1_i64), col("y")], false);
        assert!(
            exprs_to_value_set_leaves(&[expr], &s, &HashSet::new(), &standard_resolver).is_empty()
        );
    }

    #[test]
    fn in_list_on_unknown_column_emits_no_leaf() {
        let s = schema_xy();
        let expr = col("z").in_list(vec![lit(1_i64)], false);
        assert!(
            exprs_to_value_set_leaves(&[expr], &s, &HashSet::new(), &standard_resolver).is_empty()
        );
    }

    #[test]
    fn value_set_bloom_uses_the_per_column_tokenizer() {
        // `title` is plain `standard`; `body` stems. Bloom pruning must
        // probe each column with its own tokenizer, else a stemmed column
        // is pruned against unstemmed tokens.
        let s = Arc::new(Schema::new(vec![
            Field::new("title", DataType::Utf8, true),
            Field::new("body", DataType::Utf8, true),
        ]));
        let fts = HashSet::from(["title", "body"]);
        let resolve = |c: &str| -> Option<Arc<dyn Tokenizer>> {
            if c == "title" {
                Some(Arc::new(StandardTokenizer))
            } else {
                Some(chain_tokenizer(
                    Analyzer::Standard,
                    Stopwords::None,
                    Stemmer::English,
                ))
            }
        };
        let terms_for = |column: &str| {
            exprs_to_value_set_leaves(
                &[col(column).in_list(vec![lit("Running")], false)],
                &s,
                &fts,
                &resolve,
            )
            .into_iter()
            .find_map(|l| match l {
                PruneLeaf::TermPresence {
                    column: c, terms, ..
                } if c == column => Some(terms),
                _ => None,
            })
        };
        assert_eq!(
            terms_for("title"),
            Some(vec!["running".to_string()]),
            "the plain column probes the unstemmed token"
        );
        assert_eq!(
            terms_for("body"),
            Some(vec!["run".to_string()]),
            "the stemmed column probes the stem"
        );
    }

    #[test]
    fn in_list_on_non_fts_column_emits_only_scalar_leaf() {
        let s = schema_xy();
        let fts = HashSet::from(["title"]); // "x" not in the set
        let expr = col("x").in_list(vec![lit(1_i64), lit(2_i64), lit(3_i64), lit(4_i64)], false);
        let leaves = exprs_to_value_set_leaves(&[expr], &s, &fts, &standard_resolver);
        assert_eq!(leaves.len(), 1);
        assert!(matches!(leaves[0], PruneLeaf::ScalarValueSet { .. }));
    }

    #[test]
    fn unknown_column_is_ignored() {
        let s = schema_xy();
        let preds = exprs_to_scalar_predicates(&[col("z").gt(lit(1_i64))], &s);
        assert!(preds.is_empty());
    }

    #[test]
    fn non_comparison_operator_is_ignored() {
        let s = schema_xy();
        // x + 1 (arithmetic) — not a comparison, no predicate.
        let preds = exprs_to_scalar_predicates(&[col("x") + lit(1_i64)], &s);
        assert!(preds.is_empty());
    }

    // ---- Superfile-prune contrast: index helps vs. doesn't ----------
    //
    // End-to-end through a real multi-superfile supertable: count how many
    // superfiles survive the scan's prune for different predicates. This
    // is the observable proof that the embedded FTS index prunes more
    // than the scalar min/max a plain Parquet scan relies on — and,
    // honestly, where it doesn't (full scans, non-FTS predicates).

    fn cat_title_schema() -> SchemaRef {
        Arc::new(Schema::new(vec![
            Field::new("category", DataType::LargeUtf8, false),
            Field::new("title", DataType::LargeUtf8, false),
        ]))
    }

    fn cat_title_opts() -> SupertableOptions {
        // One writer thread → one superfile per commit (deterministic
        // superfile counts).
        let pool = Arc::new(
            ThreadPoolBuilder::new()
                .num_threads(1)
                .build()
                .expect("pool"),
        );
        SupertableOptions::new(cat_title_schema(), vec![FtsConfig::new("title")], vec![])
            .expect("opts")
            .with_writer_pool(pool)
    }

    fn cat_title_batch(cats: &[&str], titles: &[&str]) -> RecordBatch {
        RecordBatch::try_new(
            cat_title_schema(),
            vec![
                Arc::new(LargeStringArray::from(cats.to_vec())),
                Arc::new(LargeStringArray::from(titles.to_vec())),
            ],
        )
        .expect("batch")
    }

    /// Three superfiles whose `title` lexicographic ranges all span
    /// "mango" — so scalar min/max prunes none of them — while only the
    /// middle one actually holds the token. Returns the provider and a
    /// runtime to drive its async surface.
    /// A provider over `st`'s current manifest, the way a query builds one.
    fn provider_of(st: &Supertable) -> SupertableProvider {
        let reader = st.reader().expect("reader");
        SupertableProvider::new(reader.manifest().scalar_schema(), &reader)
    }

    /// A runtime to drive a provider's async surface from a sync test.
    fn query_runtime() -> runtime::Runtime {
        runtime::Builder::new_multi_thread()
            .enable_all()
            .build()
            .expect("rt")
    }

    fn provider_over_mango_superfiles() -> (SupertableProvider, runtime::Runtime) {
        let st = Supertable::create(cat_title_opts()).expect("create");
        let mut w = st.writer().expect("writer");
        w.append(&cat_title_batch(&["lang", "lang"], &["aardvark", "zebra"]))
            .expect("a1");
        w.commit().expect("c1");
        w.append(&cat_title_batch(&["lang"], &["mango"]))
            .expect("a2");
        w.commit().expect("c2");
        w.append(&cat_title_batch(&["lang", "lang"], &["delta", "sigma"]))
            .expect("a3");
        w.commit().expect("c3");
        assert_eq!(st.reader().expect("reader").n_superfiles(), 3);

        let provider = provider_of(&st);
        let rt = query_runtime();
        (provider, rt)
    }

    fn time_hits_schema() -> SchemaRef {
        Arc::new(Schema::new(vec![
            Field::new("time", DataType::Timestamp(TimeUnit::Second, None), false),
            Field::new("hits", DataType::Int64, false),
        ]))
    }

    /// A no-index table over `time_hits_schema`, one superfile per commit.
    fn time_hits_opts() -> SupertableOptions {
        let pool = Arc::new(
            ThreadPoolBuilder::new()
                .num_threads(1)
                .build()
                .expect("pool"),
        );
        SupertableOptions::new(time_hits_schema(), vec![], vec![])
            .expect("opts")
            .with_writer_pool(pool)
    }

    /// One row per entry of `hours`, stamped at that hour.
    fn time_hits_batch(hours: &[i64]) -> RecordBatch {
        RecordBatch::try_new(
            time_hits_schema(),
            vec![
                Arc::new(TimestampSecondArray::from(
                    hours.iter().map(|h| h * SECS_PER_HOUR).collect::<Vec<_>>(),
                )),
                Arc::new(Int64Array::from(vec![1i64; hours.len()])),
            ],
        )
        .expect("batch")
    }

    /// A second-resolution timestamp literal at `hour`.
    fn at_hour(hour: i64) -> Expr {
        lit(ScalarValue::TimestampSecond(
            Some(hour * SECS_PER_HOUR),
            None,
        ))
    }

    /// Seconds in an hour, for the timestamp fixtures.
    const SECS_PER_HOUR: i64 = 3_600;

    /// A time-ordered load lands as superfiles with disjoint `time` ranges,
    /// and a range predicate on the column must prune to the ones the range
    /// touches: every superfile a one-hour query opens past those is a
    /// footer fetch and an open for nothing, which at thousands of files is
    /// the whole latency of the query.
    #[test]
    fn superfile_prune_by_timestamp_range() {
        let st = Supertable::create(time_hits_opts()).expect("create");
        let mut w = st.writer().expect("writer");
        for hours in [[0, 1], [2, 3], [4, 5]] {
            w.append(&time_hits_batch(&hours)).expect("append");
            w.commit().expect("commit");
        }
        let reader = st.reader().expect("reader");
        assert_eq!(reader.n_superfiles(), 3);
        let provider = provider_of(&st);
        let rt = query_runtime();

        let survivors = |filters: &[Expr]| rt.block_on(provider.surviving_superfile_count(filters));
        assert_eq!(survivors(&[]), 3, "no predicate reads every superfile");
        assert_eq!(
            survivors(&[col("time").gt_eq(at_hour(4))]),
            1,
            "a lower bound keeps only the superfiles whose range reaches it"
        );
        assert_eq!(
            survivors(&[col("time").gt_eq(at_hour(2)), col("time").lt(at_hour(3))]),
            1,
            "a one-hour window keeps the one superfile holding that hour"
        );
        assert_eq!(
            survivors(&[col("time").lt(at_hour(0))]),
            0,
            "a range before the table's first row keeps nothing"
        );
    }

    /// Two flag columns over three superfiles: `quiet` all false with `loud`
    /// all true; `quiet` true and NULL; `quiet` mixed. With `loud` false in
    /// the last two.
    fn provider_over_flag_superfiles() -> (SupertableProvider, runtime::Runtime) {
        let schema: SchemaRef = Arc::new(Schema::new(vec![
            Field::new("quiet", DataType::Boolean, true),
            Field::new("loud", DataType::Boolean, true),
        ]));
        let pool = Arc::new(
            ThreadPoolBuilder::new()
                .num_threads(1)
                .build()
                .expect("pool"),
        );
        let opts = SupertableOptions::new(Arc::clone(&schema), vec![], vec![])
            .expect("opts")
            .with_writer_pool(pool);
        let st = Supertable::create(opts).expect("create");
        let mut w = st.writer().expect("writer");
        for (quiet, loud) in [
            ([Some(false), Some(false)], [Some(true), Some(true)]),
            ([Some(true), None], [Some(false), Some(false)]),
            ([Some(true), Some(false)], [Some(false), Some(false)]),
        ] {
            let batch = RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(BooleanArray::from(quiet.to_vec())),
                    Arc::new(BooleanArray::from(loud.to_vec())),
                ],
            )
            .expect("batch");
            w.append(&batch).expect("append");
            w.commit().expect("commit");
        }
        (provider_of(&st), query_runtime())
    }

    /// A flag tested on its own keeps only the superfiles whose statistics
    /// allow a match, in every shape the planner leaves it in, and inside an
    /// `OR`, which keeps the union of its branches' superfiles.
    #[test]
    fn superfile_prune_by_flag() {
        let (provider, rt) = provider_over_flag_superfiles();
        let survivors = |filters: &[Expr]| rt.block_on(provider.surviving_superfile_count(filters));
        assert_eq!(survivors(&[]), 3);
        for (filter, want, case) in [
            (col("quiet"), 2, "quiet: the two files holding a true"),
            (col("quiet").is_true(), 2, "quiet IS TRUE"),
            (
                !col("quiet"),
                2,
                "NOT quiet: the all-false and the mixed file",
            ),
            (col("quiet").is_false(), 2, "quiet IS FALSE"),
            (col("loud"), 1, "loud: true only in the first file"),
            (col("quiet").or(col("loud")), 3, "quiet OR loud"),
            (
                (!col("quiet")).or(col("loud")),
                2,
                "NOT quiet OR loud: the true-and-NULL file holds neither",
            ),
            (col("quiet").and(col("loud")), 0, "no file holds both"),
        ] {
            assert_eq!(survivors(from_ref(&filter)), want, "{case}");
        }
    }

    /// An `OR` prunes like the union of its branches: a superfile is
    /// skipped only when no branch could match it. Two time windows must
    /// open the two files that hold them, not the whole table.
    #[test]
    fn superfile_prune_by_or_of_ranges() {
        let st = Supertable::create(time_hits_opts()).expect("create");
        let mut w = st.writer().expect("writer");
        for hours in [[0, 1], [2, 3], [4, 5]] {
            w.append(&time_hits_batch(&hours)).expect("append");
            w.commit().expect("commit");
        }
        let provider = provider_of(&st);
        let rt = query_runtime();
        let survivors = |filters: &[Expr]| rt.block_on(provider.surviving_superfile_count(filters));
        let window = |hour: i64| {
            col("time")
                .gt_eq(at_hour(hour))
                .and(col("time").lt(at_hour(hour + 1)))
        };
        let before_table = col("time").lt(at_hour(0));

        assert_eq!(
            survivors(&[window(2).or(window(4))]),
            2,
            "two windows keep the two superfiles holding them"
        );
        assert_eq!(
            survivors(&[before_table.clone().or(before_table.clone())]),
            0,
            "an OR whose every branch misses the table keeps nothing"
        );
        assert_eq!(
            survivors(&[window(2).or(window(4)), col("time").gt_eq(at_hour(4))]),
            1,
            "an OR beside another conjunct keeps what both allow"
        );
        assert_eq!(
            survivors(&[window(2).or(col("hits").gt(lit(5i64)))]),
            1,
            "branches on different columns prune each on their own column"
        );
        assert_eq!(
            survivors(&[window(2)
                .or(window(4))
                .and(col("time").gt_eq(at_hour(4)))
                .or(before_table)]),
            1,
            "an OR nested in a branch prunes inside that branch"
        );
        assert_eq!(
            survivors(&[window(2).or(col("time").eq(col("time")))]),
            3,
            "a branch no statistic can bound keeps every superfile"
        );
    }

    /// A same-column `OR` of equalities stays one value-set leaf, checked
    /// in one pass per superfile, rather than an `AnyOf` of equalities.
    #[test]
    fn same_column_or_of_equalities_stays_a_value_set() {
        let manifest = ManifestSnapshot::empty(Arc::new(time_hits_opts()));
        let either = col("hits").eq(lit(1i64)).or(col("hits").eq(lit(2i64)));
        let leaves = prune_leaves_for_filters(&manifest, &time_hits_schema(), &[either]);
        assert!(matches!(
            leaves.as_slice(),
            [PruneLeaf::ScalarValueSet { .. }]
        ));
    }

    /// Pruning an `OR` drops no row it matches: SQL counts every row of
    /// each window, with a branch that matches nothing and with one that
    /// matches every file.
    #[tokio::test(flavor = "multi_thread")]
    async fn sql_counts_every_row_an_or_of_ranges_matches() {
        let st = Supertable::create(time_hits_opts()).expect("create");
        let mut w = st.writer().expect("writer");
        for hours in [[0, 1], [2, 3], [4, 5]] {
            w.append(&time_hits_batch(&hours)).expect("append");
            w.commit().expect("commit");
        }
        let window = |hour: i64| {
            format!(
                "(time >= TIMESTAMP '1970-01-01 0{hour}:00:00' \
                 AND time < TIMESTAMP '1970-01-01 0{}:00:00')",
                hour + 1
            )
        };
        let queries = [
            (format!("{} OR {}", window(2), window(4)), 2),
            (format!("{} OR {} OR hits > 5", window(2), window(4)), 2),
            (format!("{} OR hits = 1", window(2)), 6),
        ];
        for (filter, expected) in &queries {
            let sql = format!("SELECT count(*) FROM {TABLE_NAME} WHERE {filter}");
            assert_eq!(count_of(&st, &sql).await, *expected, "{sql}");
        }
    }

    /// The same range prune over superfiles a bulk load wrote: hydrate
    /// records the column statistics itself, from the batches it packs.
    #[test]
    fn superfile_prune_by_timestamp_range_after_hydrate() {
        let st = Supertable::create(time_hits_opts()).expect("create");
        let batches = [[0, 1], [2, 3], [4, 5]].map(|hours| time_hits_batch(&hours));
        let mut reader = RecordBatchIterator::new(batches.into_iter().map(Ok), time_hits_schema());
        hydrate_from_reader(&st, &mut reader, HYDRATE_ROWS_PER_SUPERFILE).expect("hydrate");
        let reader = st.reader().expect("reader");
        assert_eq!(reader.n_superfiles(), 3);
        let provider = provider_of(&st);
        let rt = query_runtime();
        let survivors = |filters: &[Expr]| rt.block_on(provider.surviving_superfile_count(filters));
        assert_eq!(survivors(&[col("time").gt_eq(at_hour(4))]), 1);
        assert_eq!(
            survivors(&[col("time").gt_eq(at_hour(2)), col("time").lt(at_hour(3))]),
            1
        );
        assert_eq!(survivors(&[col("time").lt(at_hour(0))]), 0);
    }

    /// The same range prune after compaction merged the files: the merged
    /// superfile's statistics fold its inputs', so a range past them still
    /// prunes it and a range inside them keeps it.
    #[tokio::test(flavor = "multi_thread")]
    async fn superfile_prune_by_timestamp_range_after_a_merge() {
        let dir = TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let st = Supertable::create(time_hits_opts().with_storage(storage)).expect("create");
        let mut w = st.writer().expect("writer");
        for hours in [[0, 1], [2, 3], [4, 5]] {
            w.append(&time_hits_batch(&hours)).expect("append");
            w.commit().expect("commit");
        }
        drop(w);
        st.compact_async(&CompactionSettings {
            target_superfile_size_mb: 1,
            min_fill_percent: 1,
            min_superfiles_for_merge: 2,
            ..CompactionSettings::default()
        })
        .await
        .expect("compact");
        let reader = st.reader().expect("reader");
        assert_eq!(reader.n_superfiles(), 1, "the three files merged into one");
        let provider = provider_of(&st);
        let inside = [col("time").gt_eq(at_hour(4))];
        let before = [col("time").lt(at_hour(0))];
        let after = [col("time").gt_eq(at_hour(6))];
        assert_eq!(provider.surviving_superfile_count(&inside).await, 1);
        assert_eq!(provider.surviving_superfile_count(&before).await, 0);
        assert_eq!(provider.surviving_superfile_count(&after).await, 0);
    }

    /// One bucket of a histogram: `column` in `[lo, hi)`, as the
    /// covered-aggregate rewrite plans it.
    fn histogram_bucket(
        provider: &SupertableProvider,
        column: &str,
        lo: Expr,
        hi: Expr,
    ) -> RangeBucket {
        let predicate = col(column).gt_eq(lo).and(col(column).lt(hi));
        RangeBucket {
            name: format!("{predicate}"),
            range: Some(
                provider
                    .counted_range(&predicate)
                    .expect("a range on a range-indexed column"),
            ),
            filters: split_conjunction(&predicate).into_iter().cloned().collect(),
        }
    }

    /// The superfiles `provider` has opened.
    fn opened_superfiles(provider: &SupertableProvider) -> usize {
        provider
            .prepared_scan_files
            .files
            .iter()
            .filter(|cell| cell.get().is_some())
            .count()
    }

    /// A histogram over a time-partitioned table opens only the superfiles
    /// its buckets' filters keep, and counts each bucket as the bucket
    /// alone counts it, a superfile one bucket keeps and another prunes
    /// included, and after a delete.
    #[test]
    fn a_histogram_opens_only_the_superfiles_its_buckets_keep() {
        let dir = TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let st = Supertable::create(
            time_hits_opts()
                .with_storage(storage)
                .with_range_indexes(&["time".to_string()]),
        )
        .expect("create");
        let mut w = st.writer().expect("writer");
        for hours in [[0, 1], [2, 3], [4, 5]] {
            w.append(&time_hits_batch(&hours)).expect("append");
            w.commit().expect("commit");
        }
        drop(w);
        assert_eq!(st.reader().expect("reader").n_superfiles(), 3);
        let rt = query_runtime();
        let hours = |provider: &SupertableProvider, spans: &[(i64, i64)]| -> Vec<RangeBucket> {
            spans
                .iter()
                .map(|&(lo, hi)| histogram_bucket(provider, "time", at_hour(lo), at_hour(hi)))
                .collect()
        };
        // Each bucket counted alone, from its own survivors.
        let one_at_a_time = |provider: &SupertableProvider, buckets: &[RangeBucket]| -> Vec<u64> {
            buckets
                .iter()
                .map(|bucket| {
                    rt.block_on(provider.indexed_rows(bucket.range.as_ref(), &bucket.filters))
                        .expect("count")
                        .expect("every superfile is range-indexed")
                })
                .collect()
        };

        // Two hours of the middle superfile: only it is opened.
        let provider = provider_of(&st);
        let buckets = hours(&provider, &[(2, 3), (3, 4)]);
        let counts = rt
            .block_on(provider.batched_range_counts(&buckets))
            .expect("count")
            .expect("the buckets are counted in one pass");
        assert_eq!(counts, vec![1, 1]);
        assert_eq!(opened_superfiles(&provider), 1);

        // The first superfile kept by one bucket, the second by another
        // (which the first bucket prunes), and a bucket past the table.
        let spans = [(1, 2), (2, 4), (10, 11)];
        let provider = provider_of(&st);
        let buckets = hours(&provider, &spans);
        let counts = rt
            .block_on(provider.batched_range_counts(&buckets))
            .expect("count")
            .expect("the buckets are counted in one pass");
        assert_eq!(counts, vec![1, 2, 0]);
        assert_eq!(opened_superfiles(&provider), 2);
        assert_eq!(counts, one_at_a_time(&provider_of(&st), &buckets));

        st.delete(col("time").eq(at_hour(3))).expect("delete");
        let provider = provider_of(&st);
        let buckets = hours(&provider, &spans);
        let counts = rt
            .block_on(provider.batched_range_counts(&buckets))
            .expect("count")
            .expect("the buckets are counted in one pass");
        assert_eq!(counts, vec![1, 1, 0]);
        assert_eq!(counts, one_at_a_time(&provider_of(&st), &buckets));
    }

    /// A histogram's buckets prune the manifest as one interval per run of
    /// touching buckets, however each bucket is written: a `BETWEEN` or an
    /// equality bounds that interval as a `>=` and `<` pair does, so a
    /// histogram inside one superfile opens only that superfile.
    #[test]
    fn a_histogram_prunes_to_its_superfiles_however_its_buckets_are_written() {
        let dir = TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let st = Supertable::create(
            time_hits_opts()
                .with_storage(storage)
                .with_range_indexes(&["time".to_string()]),
        )
        .expect("create");
        let mut w = st.writer().expect("writer");
        for hours in [[0, 1], [2, 3], [4, 5]] {
            w.append(&time_hits_batch(&hours)).expect("append");
            w.commit().expect("commit");
        }
        drop(w);
        let rt = query_runtime();
        let time = || col("time");
        // Each shape's buckets, all inside the middle superfile (hours 2
        // and 3), and their counts.
        let shapes: Vec<(&str, Vec<Expr>, Vec<u64>)> = vec![
            (
                ">= and <",
                vec![
                    time().gt_eq(at_hour(2)).and(time().lt(at_hour(3))),
                    time().gt_eq(at_hour(3)).and(time().lt(at_hour(4))),
                ],
                vec![1, 1],
            ),
            (
                "BETWEEN",
                vec![
                    time().between(at_hour(2), at_hour(3)),
                    time().between(at_hour(3), at_hour(3)),
                ],
                vec![2, 1],
            ),
            (
                "=",
                vec![time().eq(at_hour(2)), time().eq(at_hour(3))],
                vec![1, 1],
            ),
        ];
        for (shape, predicates, want) in shapes {
            let provider = provider_of(&st);
            let buckets: Vec<RangeBucket> = predicates
                .iter()
                .map(|predicate| RangeBucket {
                    name: format!("{predicate}"),
                    range: Some(
                        provider
                            .counted_range(predicate)
                            .expect("a range on a range-indexed column"),
                    ),
                    filters: split_conjunction(predicate).into_iter().cloned().collect(),
                })
                .collect();
            let counts = rt
                .block_on(provider.batched_range_counts(&buckets))
                .expect("count")
                .expect("the buckets are counted in one pass");
            assert_eq!(counts, want, "{shape}");
            assert_eq!(
                opened_superfiles(&provider),
                1,
                "{shape}: the buckets keep only the middle superfile"
            );
        }
    }

    /// A histogram over superfiles of which some have no range index over
    /// its column (written before the column's type changed) stops its pass
    /// at the first such superfile it opens, rather than opening every
    /// superfile before the buckets are counted one at a time.
    #[test]
    fn a_histogram_stops_at_the_first_superfile_with_no_range_index() {
        let day_hits = |day: DataType| {
            Arc::new(Schema::new(vec![
                Field::new("day", day, false),
                Field::new("hits", DataType::Int64, false),
            ]))
        };
        let pool = Arc::new(
            ThreadPoolBuilder::new()
                .num_threads(1)
                .build()
                .expect("pool"),
        );
        let opts = SupertableOptions::new(day_hits(DataType::Date32), vec![], vec![])
            .expect("opts")
            .with_writer_pool(pool)
            .with_range_indexes(&["day".to_string()])
            .with_superfiles_in_flight(1);
        let st = Supertable::create(opts).expect("create");
        let mut w = st.writer().expect("writer");
        for days in [[0, 1], [2, 3], [4, 5]] {
            let batch = RecordBatch::try_new(
                day_hits(DataType::Date32),
                vec![
                    Arc::new(Date32Array::from(days.to_vec())),
                    Arc::new(Int64Array::from(vec![1i64; days.len()])),
                ],
            )
            .expect("batch");
            w.append(&batch).expect("append");
            w.commit().expect("commit");
        }
        drop(w);
        let nanos = DataType::Timestamp(TimeUnit::Nanosecond, None);
        st.apply_schema(
            &SchemaPatch::new(vec![FieldPatch::named("day").with_type(nanos.clone())]),
            None,
        )
        .expect("retype");
        const NANOS_PER_DAY: i64 = 86_400_000_000_000;
        let batch = RecordBatch::try_new(
            day_hits(nanos),
            vec![
                Arc::new(TimestampNanosecondArray::from(vec![
                    6 * NANOS_PER_DAY,
                    7 * NANOS_PER_DAY,
                ])),
                Arc::new(Int64Array::from(vec![1i64; 2])),
            ],
        )
        .expect("batch");
        let mut w = st.writer().expect("writer");
        w.append(&batch).expect("append");
        w.commit().expect("commit");
        drop(w);
        let superfiles = st.reader().expect("reader").n_superfiles();
        assert_eq!(superfiles, 4);

        let at_day = |day: i64| {
            lit(ScalarValue::TimestampNanosecond(
                Some(day * NANOS_PER_DAY),
                None,
            ))
        };
        let provider = provider_of(&st);
        let buckets = [(0, 4), (4, 8)]
            .map(|(lo, hi)| histogram_bucket(&provider, "day", at_day(lo), at_day(hi)));
        let rt = query_runtime();
        let kept: HashSet<Uuid> = buckets
            .iter()
            .flat_map(|bucket| {
                rt.block_on(provider.select_survivors(&bucket.filters))
                    .expect("survivors")
            })
            .map(|entry| entry.superfile_id)
            .collect();
        assert_eq!(kept.len(), superfiles, "the buckets keep every superfile");
        let counts = rt
            .block_on(provider.batched_range_counts(&buckets))
            .expect("count");
        assert_eq!(
            counts, None,
            "three superfiles have no range index over the column"
        );
        // One superfile at a time: the one indexed superfile at most, then
        // the first with no index.
        assert!(
            opened_superfiles(&provider) <= 2,
            "opened {} of {superfiles} superfiles",
            opened_superfiles(&provider)
        );
    }

    /// A scan's statistics count the deleted rows of the call's own read:
    /// a delete committed after a statement read a superfile's deletes is
    /// left out of the row count its residual scan reports as exact, as it
    /// is left out of the statistics the statement answered from.
    #[test]
    fn statistics_count_the_deleted_rows_the_call_read() {
        let dir = TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let st =
            Supertable::create(default_supertable_options().with_storage(storage)).expect("create");
        let mut w = st.writer().expect("writer");
        w.append(&build_title_batch(&["alpha", "bravo", "charlie"]))
            .expect("append");
        w.commit().expect("commit");

        let provider = provider_of(&st);
        let entries = provider.manifest().superfiles.clone();
        let once = provider.reading_tombstones_once();
        let residual = once.restricted_to(HashSet::new());
        assert!(
            once.deleted_rows(entries[0].superfile_id, Instant::now())
                .expect("deleted rows")
                .is_empty(),
            "the statement reads the superfile clean"
        );

        w.delete(col("title").eq(lit("bravo"))).expect("delete");
        w.commit().expect("commit the delete");
        let all = |_: &str| true;
        assert_eq!(
            provider_of(&st)
                .statistics_for(&entries, &all, None)
                .num_rows,
            Precision::Exact(2),
            "a read of the table after the delete sees it"
        );
        assert_eq!(
            provider.statistics_for(&entries, &all, None).num_rows,
            Precision::Exact(3),
            "a read of the snapshot before the delete does not"
        );
        assert_eq!(
            residual.statistics_for(&entries, &all, None).num_rows,
            Precision::Exact(3),
            "the statement's own scan counts what the statement read"
        );
    }

    /// Under [`SupertableProvider::reading_tombstones_once`] a superfile's
    /// deleted rows are those its first read found, for every provider
    /// derived from it: a delete committed later in the call is not seen, so
    /// the counts one call makes agree with each other. A provider reads
    /// deletes as of its own snapshot, so one made before the delete never
    /// sees it, and one made after does.
    #[test]
    fn a_call_reading_tombstones_once_sees_one_set_of_deletes() {
        let dir = TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let st =
            Supertable::create(default_supertable_options().with_storage(storage)).expect("create");
        let mut w = st.writer().expect("writer");
        w.append(&build_title_batch(&["alpha", "bravo", "charlie"]))
            .expect("append");
        w.commit().expect("commit");

        let provider = provider_of(&st);
        let once = provider.reading_tombstones_once();
        let derived = once.restricted_to(HashSet::new());
        let id = provider.manifest().superfiles[0].superfile_id;
        let first = once.deleted_rows(id, Instant::now()).expect("first read");
        assert!(first.is_empty());

        w.delete(col("title").eq(lit("bravo"))).expect("delete");
        w.commit().expect("commit the delete");
        let now = Instant::now();
        assert!(
            provider
                .deleted_rows(id, now)
                .expect("plain read")
                .is_empty(),
            "the snapshot before the delete"
        );
        assert_eq!(
            provider_of(&st)
                .deleted_rows(id, now)
                .expect("read after the delete")
                .len(),
            1,
            "a snapshot after the delete"
        );
        assert!(
            once.deleted_rows(id, now).expect("second read").is_empty(),
            "a later read in the call takes the first read's rows"
        );
        assert!(
            derived
                .deleted_rows(id, now)
                .expect("derived read")
                .is_empty(),
            "a provider derived from the call's shares its reads"
        );
    }

    /// Rows per superfile the hydrate prune test packs: one two-row batch each.
    const HYDRATE_ROWS_PER_SUPERFILE: usize = 2;

    #[test]
    fn superfile_prune_index_helps_vs_does_not() {
        let (provider, rt) = provider_over_mango_superfiles();

        // Index HELPS: the term bloom prunes the two wide-range superfiles
        // that min/max could not, leaving only the real holder.
        assert_eq!(
            rt.block_on(provider.surviving_superfile_count(&[col("title").eq(lit("mango"))])),
            1,
            "FTS bloom prunes to the single token holder"
        );

        // Index can't help a full scan — every superfile is read.
        assert_eq!(
            rt.block_on(provider.surviving_superfile_count(&[])),
            3,
            "no predicate → full scan, nothing pruned"
        );

        // Non-FTS predicate present in every superfile: no bloom to use,
        // and min/max can't prune (all categories equal) → nothing
        // pruned. This is the honest "index doesn't help" case.
        assert_eq!(
            rt.block_on(provider.surviving_superfile_count(&[col("category").eq(lit("lang"))])),
            3,
            "non-FTS predicate matching all superfiles prunes nothing"
        );
    }

    #[test]
    fn superfile_prune_bounds_like_by_its_complete_tokens() {
        let (provider, rt) = provider_over_mango_superfiles();

        // A `LIKE` whose only token the pattern closes on both sides is a
        // term the bloom can test: the two superfiles without `mango` are
        // pruned before any byte is read.
        assert_eq!(
            rt.block_on(provider.surviving_superfile_count(&[col("title").like(lit("% mango %"))])),
            1,
            "a complete LIKE token prunes through the term bloom"
        );
        // A wildcard-free pattern is the equality case and prunes the same.
        assert_eq!(
            rt.block_on(provider.surviving_superfile_count(&[col("title").like(lit("mango"))])),
            1,
            "a wildcard-free LIKE prunes like the equality"
        );
        // An open-edged token is not required as a term here: this
        // fixture's stored text is tiny against its vocabulary, so the
        // dictionary walk that would widen the token to the terms it
        // sits inside is not worth taking and the token is left to the
        // scan. Every superfile therefore survives.
        assert_eq!(
            rt.block_on(provider.surviving_superfile_count(&[col("title").like(lit("%mango%"))])),
            3,
            "an open-edged LIKE token left to the scan prunes nothing"
        );
    }

    #[test]
    fn superfile_prune_reads_a_lowercased_column_like_the_column() {
        let (provider, rt) = provider_over_mango_superfiles();
        let lowered = || lower(col("title"));
        for filter in [
            lowered().eq(lit("mango")),
            lit("mango").eq(lowered()),
            lowered().like(lit("% mango %")),
            lowered().in_list(vec![lit("mango"), lit("zzq")], false),
            lowered().eq(lit("mango")).or(lowered().eq(lit("zzq"))),
            // No token the index could require, but no superfile holds an empty title.
            lowered().in_list(vec![lit("mango"), lit("")], false),
        ] {
            assert_eq!(
                rt.block_on(provider.surviving_superfile_count(from_ref(&filter))),
                1,
                "{filter}"
            );
        }
        for filter in [
            lowered().not_eq(lit("mango")),
            lowered().in_list(vec![lit("mango")], true),
            // No token the index could require.
            lowered().eq(lit("")),
            lower(col("category")).eq(lit("lang")),
        ] {
            assert_eq!(
                rt.block_on(provider.surviving_superfile_count(from_ref(&filter))),
                3,
                "{filter}"
            );
        }
        // `category` has no text index: the stored values alone rule the superfiles out.
        for filter in [
            lower(col("category")).eq(lit("none")),
            lower(col("category"))
                .eq(lit("none"))
                .or(lower(col("category")).eq(lit("other"))),
            lower(col("category")).eq(lit("LANG")),
            lower(col("category")).in_list(vec![lit("none"), lit("other")], false),
        ] {
            assert_eq!(
                rt.block_on(provider.surviving_superfile_count(from_ref(&filter))),
                0,
                "{filter}"
            );
        }
    }

    #[test]
    fn a_walk_pays_against_the_text_of_the_rows_it_saves() {
        // 1M distinct terms: the walk costs about 18M tokens, the text of 120 pages.
        let counted = Some((u64::MAX, 1_000_000));
        assert!(walk_pays(counted, None));
        assert!(walk_pays(counted, Some(121)));
        assert!(!walk_pays(counted, Some(119)));
        assert!(!walk_pays(Some((17_999_999, 1_000_000)), None));
        assert!(walk_pays(Some((1, WORD_WALK_GATED_MIN_TERMS - 1)), Some(1)));
        assert!(!walk_pays(Some((1, 1)), Some(0)), "no row to check");
        // No counts: few rows are read, more are walked for.
        assert!(walk_pays(None, None));
        assert!(!walk_pays(None, Some(UNCOUNTED_WALK_MAX_ROWS)));
        assert!(walk_pays(None, Some(UNCOUNTED_WALK_MAX_ROWS + 1)));
    }

    #[test]
    fn a_small_superfile_uses_its_index_only_when_the_scan_reads_enough() {
        // 1% of the rows always may be selected; the floor takes a page of reading per row.
        let page = PUSHDOWN_MIN_BYTES_PER_ROW;
        assert_eq!(selectable_rows(16_000, || Some(0)), 160);
        assert_eq!(selectable_rows(16_000, || Some(1_000 * page)), 1_000);
        assert_eq!(
            selectable_rows(16_000, || Some(16_000 * page)),
            PUSHDOWN_MIN_ROWS
        );
        assert_eq!(selectable_rows(16_000, || None), PUSHDOWN_MIN_ROWS);
        assert_eq!(
            selectable_rows(1_000_000, || unreachable!("the fraction is past the floor")),
            10_000
        );
    }

    /// Rows of a file whose index may select up to the plain floor, or 1% of them.
    const BESIDE_ILIKE_ROWS: usize = 20_000;
    /// One row in this many holds the needle: over 1% of them, under the floor. Even, so each
    /// ends in `w0`.
    const BESIDE_ILIKE_NEEDLE_EVERY: usize = 20;

    #[test]
    fn a_lowercased_like_is_exact_only_where_the_walk_pays() {
        let (provider, _rt) = provider_over_mango_superfiles();
        let fts_cols = HashSet::from(["title"]);
        let filter = lower(col("title")).like(lit("%mango%"));
        assert!(provider.exact_filter(&filter, &fts_cols).is_some());
        provider.dictionary_walks.insert("title".to_owned(), false);
        assert!(provider.exact_filter(&filter, &fts_cols).is_none());
    }

    /// Beside an `ILIKE`, a narrow filter's rows have their text checked where walking the
    /// dictionary costs more, and are left to the walk where it costs less.
    #[test]
    fn a_narrow_filter_beside_an_ilike_is_kept_where_the_walk_costs_more() {
        let st = Supertable::create(cat_title_opts()).expect("create");
        let titles: Vec<String> = (0..BESIDE_ILIKE_ROWS)
            .map(|row| match row % BESIDE_ILIKE_NEEDLE_EVERY {
                0 => format!("needle w{}", row % 2),
                _ => format!("other w{}", row % 2),
            })
            .collect();
        let titles: Vec<&str> = titles.iter().map(String::as_str).collect();
        let mut writer = st.writer().expect("writer");
        writer
            .append(&cat_title_batch(&vec!["lang"; titles.len()], &titles))
            .expect("append");
        writer.commit().expect("commit");
        let sql = format!(
            "SELECT count(*) FROM {TABLE_NAME} WHERE title LIKE 'needle %' AND title ILIKE '%W1%'"
        );
        let checked = |walk_pays: bool| {
            let (count, stats) = with_op_stats(|| {
                let provider = provider_of(&st);
                provider
                    .dictionary_walks
                    .insert("title".to_owned(), walk_pays);
                let ctx =
                    sql_session_context(&st.options().connection_memory_budget, None).expect("ctx");
                ctx.register_table(TABLE_NAME, Arc::new(provider) as Arc<dyn TableProvider>)
                    .expect("register");
                query_runtime().block_on(async {
                    let batches = ctx.sql(&sql).await.expect("plan").collect().await;
                    batches.expect("run")[0]
                        .column(0)
                        .as_any()
                        .downcast_ref::<Int64Array>()
                        .expect("a count")
                        .value(0)
                })
            });
            (count, stats.rows_materialized)
        };
        assert_eq!(checked(true), (0, 0));
        let needles = (BESIDE_ILIKE_ROWS / BESIDE_ILIKE_NEEDLE_EVERY) as u64;
        assert_eq!(checked(false), (0, needles));
    }

    #[test]
    fn a_whole_dictionary_walk_pays_only_when_text_dwarfs_vocabulary() {
        // Below the bytes-per-term floor the scan is cheaper than the walk
        // (the measured news-corpus shape sits at 55 bytes per term).
        assert!(!full_walk_pays(452_011, 24_700_000));
        // Long documents over a small vocabulary: the walk is a rounding
        // error next to the scan.
        assert!(full_walk_pays(10_000, 8 * 1024 * 1024));
        // Exactly at the floor passes; one byte under does not.
        let terms = 1_000;
        assert!(full_walk_pays(terms, terms * LIKE_WALK_MIN_BYTES_PER_TERM));
        assert!(!full_walk_pays(
            terms,
            terms * LIKE_WALK_MIN_BYTES_PER_TERM - 1
        ));
        // No term count to judge by ⇒ the walk is allowed.
        assert!(full_walk_pays(0, 0));
    }

    /// Build a provider over a freshly-committed two-superfile table
    /// (the `cat_title` schema), returning the provider and a runtime to
    /// drive its async surface.
    fn provider_over_two_superfiles() -> (SupertableProvider, runtime::Runtime) {
        let st = Supertable::create(cat_title_opts()).expect("create");
        let mut w = st.writer().expect("writer");
        w.append(&cat_title_batch(&["a", "a"], &["alpha beta", "gamma"]))
            .expect("a1");
        w.commit().expect("c1");
        w.append(&cat_title_batch(&["b"], &["delta"])).expect("a2");
        w.commit().expect("c2");

        let provider = provider_of(&st);
        let rt = query_runtime();
        (provider, rt)
    }

    #[test]
    fn trait_accessors_and_debug() {
        let (provider, _rt) = provider_over_two_superfiles();

        // A `dyn TableProvider` downcasts back to the concrete provider via
        // DataFusion 54's provided `downcast_ref` (what `covered_agg` relies on).
        let dyn_provider: &dyn TableProvider = &provider;
        assert!(dyn_provider.downcast_ref::<SupertableProvider>().is_some());
        // table_type is a base table.
        assert!(matches!(provider.table_type(), TableType::Base));
        // schema() returns the scalar schema (category + title + _id).
        let sch = provider.schema();
        assert!(sch.field_with_name("category").is_ok());
        assert!(sch.field_with_name("title").is_ok());

        // Debug renders a structural summary, not the trait-object fields.
        let dbg = format!("{provider:?}");
        assert!(dbg.contains("SupertableProvider"));
        assert!(dbg.contains("n_superfiles"));
    }

    #[test]
    fn supports_filters_pushdown_is_always_inexact() {
        let (provider, _rt) = provider_over_two_superfiles();
        let f1 = col("category").eq(lit("a"));
        let f2 = col("title").eq(lit("alpha"));
        let filters = [&f1, &f2];
        let pushdown = provider
            .supports_filters_pushdown(&filters)
            .expect("pushdown");
        assert_eq!(pushdown.len(), 2);
        assert!(
            pushdown
                .iter()
                .all(|p| matches!(p, TableProviderFilterPushDown::Inexact))
        );
    }

    #[test]
    fn statistics_exact_on_clean_in_memory_flat_manifest() {
        let (provider, _rt) = provider_over_two_superfiles();
        // In-memory (no manifest list) flat manifest → whole-table
        // statistics are available and the row count is Exact (3 docs,
        // no tombstones).
        let stats = provider.statistics().expect("flat-manifest statistics");
        assert!(matches!(stats.num_rows, Precision::Exact(3)));
        // One ColumnStatistics per scalar-schema field.
        assert_eq!(
            stats.column_statistics.len(),
            provider.schema().fields().len()
        );
    }

    #[test]
    fn manifest_accessor_and_restricted_to_idempotency_guard() {
        let (provider, _rt) = provider_over_two_superfiles();
        // Unrestricted provider is not a residual scan.
        assert!(!provider.is_segment_restricted());

        // manifest() exposes the pinned snapshot.
        let ids: Vec<Uuid> = provider
            .manifest()
            .superfiles
            .iter()
            .map(|e| e.superfile_id)
            .collect();
        assert_eq!(ids.len(), 2);

        // restricted_to keeps only the named segment and flips the guard.
        let only_first: HashSet<Uuid> = [ids[0]].into_iter().collect();
        let restricted = provider.restricted_to(only_first);
        assert!(restricted.is_segment_restricted());
        // Both providers see the same pinned manifest (Arc::clone).
        assert!(Arc::ptr_eq(restricted.manifest(), provider.manifest()));
    }

    #[test]
    fn no_rows_deleted_without_tombstone_overlay() {
        let (provider, _rt) = provider_over_two_superfiles();
        // In-memory tables carry no tombstone overlay, so every entry is
        // trivially clean.
        for entry in provider.manifest().superfiles.iter() {
            let deleted = provider.deleted_rows(entry.superfile_id, Instant::now());
            assert!(deleted.expect("deleted rows").is_empty());
        }
    }

    #[test]
    fn restricted_provider_scans_only_its_segment() {
        let (provider, rt) = provider_over_two_superfiles();
        let first = provider.manifest().superfiles[0].superfile_id;
        let only_first: HashSet<Uuid> = [first].into_iter().collect();
        let restricted = provider.restricted_to(only_first);
        // With no filters, the unrestricted provider keeps both
        // superfiles; the restricted one keeps only the allowed segment.
        assert_eq!(rt.block_on(provider.surviving_superfile_count(&[])), 2);
        assert_eq!(rt.block_on(restricted.surviving_superfile_count(&[])), 1);
    }

    #[test]
    fn prepared_scan_file_is_shared_with_residual_provider() {
        let (provider, rt) = provider_over_two_superfiles();
        let entry = Arc::clone(&provider.manifest().superfiles[0]);
        let prepared = rt
            .block_on(provider.prepared_scan_file(Arc::clone(&entry)))
            .expect("prepare parent scan file");
        assert_eq!(provider.prepared_scan_files.files.len(), 1);
        assert_eq!(
            prepared.shape.row_counts.iter().copied().sum::<u32>() as u64,
            entry.n_docs
        );

        let restricted =
            provider.restricted_to([entry.superfile_id].into_iter().collect::<HashSet<_>>());
        let reused = rt
            .block_on(restricted.prepared_scan_file(Arc::clone(&entry)))
            .expect("reuse prepared scan file");
        assert!(Arc::ptr_eq(&prepared, &reused));
        assert!(Arc::ptr_eq(
            &provider.prepared_scan_files,
            &restricted.prepared_scan_files
        ));
    }

    #[test]
    fn statements_share_a_file_scan_shape_across_commits() {
        // Two statements on one table, each with its own provider as a connection builds them,
        // then a commit and a third statement.
        //  - Both providers prepare the first file from the same cached reader.
        //  - Each gets its own prepared file, but both share the reader's one scan shape, and that
        //    shape equals one built fresh from the page-indexed footer.
        //  - After the commit, the third statement sees the new file and reuses the old shape.
        // This test pins that a statement doesn't walk the footer of a file an earlier statement
        // already walked, and still sees every commit.
        let st = Supertable::create(cat_title_opts()).expect("create");
        let mut w = st.writer().expect("writer");
        w.append(&cat_title_batch(&["a", "a"], &["alpha beta", "gamma"]))
            .expect("a1");
        w.commit().expect("c1");
        let rt = query_runtime();
        let (first, second) = (provider_of(&st), provider_of(&st));
        let entry = Arc::clone(&first.manifest().superfiles[0]);
        let a = rt
            .block_on(first.prepared_scan_file(Arc::clone(&entry)))
            .expect("first statement");
        let b = rt
            .block_on(second.prepared_scan_file(Arc::clone(&entry)))
            .expect("second statement");
        assert!(Arc::ptr_eq(&a.reader, &b.reader), "the reader stays cached");
        assert!(
            !Arc::ptr_eq(&a, &b),
            "each statement prepares the file itself"
        );
        assert!(Arc::ptr_eq(&a.shape, &b.shape));
        // A cached shape must come back without walking the footer again.
        let cached = a
            .reader
            .scan_shape(|| panic!("a cached scan shape is built again"));
        assert!(Arc::ptr_eq(&a.shape, &cached));
        let indexed = rt
            .block_on(a.reader.parquet_metadata_with_page_index())
            .expect("page index");
        assert_eq!(*a.shape, scan_shape(&a.reader, &indexed));
        assert!(
            a.shape
                .columns
                .values()
                .all(|column| column.pages.is_some()),
            "the shape counts pages from the page index"
        );

        w.append(&cat_title_batch(&["b"], &["delta"])).expect("a2");
        w.commit().expect("c2");
        let third = provider_of(&st);
        assert_eq!(rt.block_on(third.surviving_superfile_count(&[])), 2);
        let c = rt
            .block_on(third.prepared_scan_file(entry))
            .expect("third statement");
        assert!(Arc::ptr_eq(&a.shape, &c.shape));
    }

    /// A list or struct column's size is that of all its parts, over every row group, under the
    /// column's own name; a part's name finds nothing. Its largest row group adds up each part's
    /// largest.
    #[test]
    fn a_nested_column_is_sized_by_all_its_parts() {
        const ROWS_PER_GROUP: usize = 100;
        // The last row group is the smallest.
        const ROWS: i64 = 250;
        let part = |name: &str| Arc::new(Field::new(name, DataType::Int64, false));
        let numbers = || Arc::new(Int64Array::from_iter_values(0..ROWS)) as ArrayRef;
        let pair = StructArray::from(vec![(part("n"), numbers()), (part("other"), numbers())]);
        let batch =
            RecordBatch::try_from_iter([("n", numbers()), ("pair", Arc::new(pair) as ArrayRef)])
                .expect("batch");
        let properties = WriterProperties::builder()
            .set_max_row_group_row_count(Some(ROWS_PER_GROUP))
            .build();
        let mut writer =
            ArrowWriter::try_new(Vec::new(), batch.schema(), Some(properties)).expect("writer");
        writer.write(&batch).expect("write");
        let meta = writer.close().expect("close");
        assert_eq!(meta.num_row_groups(), 3);

        let stored = |leaves: Range<usize>| -> u64 {
            meta.row_groups()
                .iter()
                .flat_map(|group| &group.columns()[leaves.clone()])
                .map(|chunk| chunk.uncompressed_size() as u64)
                .sum()
        };
        let largest = |leaves: Range<usize>| -> u64 {
            let decoded = |group: &RowGroupMetaData, leaf| {
                decoded_bytes(group.column(leaf), group.num_rows())
            };
            leaves
                .filter_map(|leaf| meta.row_groups().iter().map(|g| decoded(g, leaf)).max())
                .sum()
        };
        let footer = ScanFooter::new(Arc::new(meta.clone()), column_shapes(&meta));
        assert_eq!(footer.largest_row_group_bytes(&["n"]), largest(0..1));
        assert_eq!(footer.largest_row_group_bytes(&["pair"]), largest(1..3));
        assert_eq!(footer.column_bytes("n"), Some(stored(0..1)));
        assert_eq!(footer.column_bytes("pair"), Some(stored(1..3)));
        assert_eq!(footer.column_bytes("other"), None);
    }

    // ---- Doc-id map on a cold SQL scan ---------------------------------

    /// Rows in each of the two commits the doc-id map fixture merges. The
    /// merge reorders its documents and writes a map of 4 bytes a document,
    /// here about a megabyte: more than the window a cold open's reads pull
    /// in around them, so the open does not hold the map already, as it does
    /// not on a large file.
    const MAP_FIXTURE_ROWS: usize = 140_000;
    /// Compaction target for the fixture, in MiB: past both commits
    /// together, so the merge makes one file of them.
    const MAP_FIXTURE_TARGET_MB: u64 = 64;
    /// Words the fixture's titles are drawn from, shared across rows so the
    /// merge has terms to group documents by.
    const MAP_FIXTURE_WORDS: usize = 37;
    /// The one row holding [`MAP_FIXTURE_NEEDLE`].
    const MAP_FIXTURE_NEEDLE_ROW: usize = 1_234;
    /// A word in exactly one row, so an `ILIKE` on it is selective enough
    /// for the index to answer.
    const MAP_FIXTURE_NEEDLE: &str = "needle";

    /// A table of one file whose FTS section carries a doc-id map, reopened
    /// cold behind a lazily filled disk cache, and a provider over it.
    fn provider_over_a_mapped_file() -> (Arc<SupertableProvider>, SessionContext, TempDir, TempDir)
    {
        let storage_dir = TempDir::new().expect("storage tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(storage_dir.path()).expect("provider"));
        let options = || default_supertable_options().with_storage(Arc::clone(&storage));
        {
            let table = Supertable::create(options()).expect("create");
            for commit in 0..2 {
                let titles: Vec<String> = (0..MAP_FIXTURE_ROWS)
                    .map(|i| {
                        let row = commit * MAP_FIXTURE_ROWS + i;
                        let words = format!(
                            "w{} w{}",
                            row % MAP_FIXTURE_WORDS,
                            row / MAP_FIXTURE_WORDS % MAP_FIXTURE_WORDS
                        );
                        match row == MAP_FIXTURE_NEEDLE_ROW {
                            true => format!("{words} {MAP_FIXTURE_NEEDLE}"),
                            false => words,
                        }
                    })
                    .collect();
                let refs: Vec<&str> = titles.iter().map(String::as_str).collect();
                let mut writer = table.writer().expect("writer");
                writer.append(&build_title_batch(&refs)).expect("append");
                writer.commit().expect("commit");
            }
            table
                .optimize(&OptimizeOptions::compact(CompactionSettings {
                    target_superfile_size_mb: MAP_FIXTURE_TARGET_MB,
                    min_fill_percent: 1,
                    ..CompactionSettings::default()
                }))
                .expect("optimize");
        }
        let cache_dir = TempDir::new().expect("cache tempdir");
        let cache = lazy_foreground_disk_cache(Arc::clone(&storage), cache_dir.path());
        let table = Supertable::open(options().with_disk_cache(cache)).expect("open");
        let reader = table.reader().expect("reader");
        assert_eq!(reader.n_superfiles(), 1, "the merge left one file");
        let provider = Arc::new(SupertableProvider::new(
            reader.sql_schemas().scan().clone(),
            &reader,
        ));
        let ctx =
            sql_session_context(&table.options().connection_memory_budget, None).expect("ctx");
        ctx.register_table(TABLE_NAME, Arc::clone(&provider) as Arc<dyn TableProvider>)
            .expect("register");
        (provider, ctx, storage_dir, cache_dir)
    }

    /// Whether each file the provider opened has read its doc-id map.
    fn doc_maps_read(provider: &SupertableProvider) -> Vec<bool> {
        provider
            .prepared_scan_files
            .files
            .iter()
            .map(|cell| {
                let fts = cell
                    .value()
                    .get()
                    .expect("prepared")
                    .reader
                    .fts()
                    .expect("fts");
                assert!(fts.has_doc_map(), "the merge must reorder to mean anything");
                fts.doc_map_is_read()
            })
            .collect()
    }

    /// A cold SQL scan reads none of a file's doc-id map: a query on other
    /// columns never needs it, and on a large file the map is hundreds of
    /// megabytes. An `ILIKE` the index answers reads it once a value
    /// matched, and not for a word in no row.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_cold_sql_scan_reads_a_doc_id_map_only_for_an_ilike_that_matched() {
        let (provider, ctx, _storage_dir, _cache_dir) = provider_over_a_mapped_file();
        let run = |sql: String| {
            let ctx = ctx.clone();
            async move {
                ctx.sql(&sql)
                    .await
                    .expect("plan")
                    .collect()
                    .await
                    .expect("run")
            }
        };

        run("SELECT COUNT(*) FROM supertable WHERE substr(title, 1, 2) = 'w1'".to_string()).await;
        assert_eq!(doc_maps_read(&provider), [false], "a scan read the map");

        run("SELECT COUNT(*) FROM supertable WHERE title ILIKE '%zzqq%'".to_string()).await;
        assert_eq!(
            doc_maps_read(&provider),
            [false],
            "a match of no row read the map"
        );

        let hits = run(format!(
            "SELECT title FROM supertable WHERE title ILIKE '%{MAP_FIXTURE_NEEDLE}%'"
        ))
        .await;
        assert_eq!(hits.iter().map(|b| b.num_rows()).sum::<usize>(), 1);
        assert_eq!(doc_maps_read(&provider), [true], "a match read no map");
    }

    // ---- Scalar aggregate helpers over a numeric column -------------

    fn num_schema() -> SchemaRef {
        Arc::new(Schema::new(vec![Field::new("n", DataType::Int64, true)]))
    }

    fn num_opts() -> SupertableOptions {
        let pool = Arc::new(
            ThreadPoolBuilder::new()
                .num_threads(1)
                .build()
                .expect("pool"),
        );
        // No FTS column — this fixture exercises the scalar-stats path
        // (min/max/sum/null/distinct), not the term bloom.
        SupertableOptions::new(num_schema(), vec![], vec![])
            .expect("opts")
            .with_writer_pool(pool)
    }

    fn num_batch(vals: &[Option<i64>]) -> RecordBatch {
        RecordBatch::try_new(
            num_schema(),
            vec![Arc::new(Int64Array::from(vals.to_vec()))],
        )
        .expect("batch")
    }

    #[test]
    fn statistics_for_aggregates_scalar_stats_across_superfiles() {
        let st = Supertable::create(num_opts()).expect("create");
        let mut w = st.writer().expect("writer");
        // Superfile 1: 1,2,3 (one null). Superfile 2: 10, 20.
        w.append(&num_batch(&[Some(1), Some(2), Some(3), None]))
            .expect("a1");
        w.commit().expect("c1");
        w.append(&num_batch(&[Some(10), Some(20)])).expect("a2");
        w.commit().expect("c2");

        let reader = st.reader().expect("reader");
        let provider = provider_of(&st);

        let stats = provider.statistics().expect("statistics");
        // 6 rows total across both superfiles, clean view → Exact.
        assert!(matches!(stats.num_rows, Precision::Exact(6)));

        // The planner-level call stops at the row count and the id column;
        // the scan node carries the projected columns' statistics, from the
        // same fold over the entries.
        let entries = reader
            .manifest()
            .complete_flat_superfiles()
            .expect("complete");
        let stats = provider.statistics_for(entries, &|_| true, None);
        assert!(matches!(stats.num_rows, Precision::Exact(6)));

        // Find the `n` column's statistics and assert aggregated min/max.
        let sch = provider.schema();
        let n_idx = sch.index_of("n").expect("n column");
        let cs = &stats.column_statistics[n_idx];
        assert_eq!(cs.min_value, Precision::Exact(ScalarValue::Int64(Some(1))));
        assert_eq!(cs.max_value, Precision::Exact(ScalarValue::Int64(Some(20))));
        // One null planted in superfile 1.
        assert_eq!(cs.null_count, Precision::Exact(1));
    }

    /// A one-document superfile entry carrying `scalar_stats` and nothing
    /// else.
    fn entry_with_stats(scalar_stats: HashMap<FieldId, ScalarStatsAgg>) -> Arc<SuperfileEntry> {
        Arc::new(SuperfileEntry {
            constant_columns: None,
            physical_schema: None,
            stem: None,
            birth_version: 0,
            superfile_id: Uuid::new_v4(),
            uri: SuperfileUri::new_v4(),
            n_docs: 1,
            id_min: 0,
            id_max: 0,
            scalar_stats: scalar_stats.into(),
            fts_summary: HashMap::new(),
            vector_summary: HashMap::new(),
            partition_key: Vec::new(),
            partition_hint: None,
            vector_layout: VectorLayout::Ivf,
            subsection_offsets: None,
        })
    }

    /// A superfile entry carrying only min/max for `col` (no null count,
    /// sum, or HLL) — the shape a non-summable column (e.g. Utf8) produces.
    fn entry_minmax_only(col: &str, min: &str, max: &str) -> Arc<SuperfileEntry> {
        let mn: ArrayRef = Arc::new(LargeStringArray::from(vec![min]));
        let mx: ArrayRef = Arc::new(LargeStringArray::from(vec![max]));
        let mut scalar_stats = HashMap::new();
        scalar_stats.insert(fid(col), ScalarStatsAgg::from_min_max(mn, mx));
        entry_with_stats(scalar_stats)
    }

    /// A superfile entry carrying the statistics `from_column` computes for
    /// `col` over `column`.
    fn entry_from_column(col: &str, column: &ArrayRef) -> Arc<SuperfileEntry> {
        let mut scalar_stats = HashMap::new();
        scalar_stats.insert(
            fid(col),
            ScalarStatsAgg::from_column(column).expect("a column with statistics"),
        );
        entry_with_stats(scalar_stats)
    }

    /// A column counted exactly by its value table carries no sketch; the
    /// distinct estimate sketches the table's values in its place and
    /// merges them across superfiles as it merges sketches, so the estimate
    /// is the one a sketch over the same values gives.
    #[test]
    fn scalar_distinct_counts_a_column_through_its_value_table() {
        let first: ArrayRef = Arc::new(Int64Array::from(vec![10, 50, 10]));
        let second: ArrayRef = Arc::new(Int64Array::from(vec![5, 30, 50]));
        let entries = vec![
            entry_from_column("n", &first),
            entry_from_column("n", &second),
        ];
        for entry in &entries {
            let stats = entry.scalar_stats.get(fid("n")).expect("stats");
            assert!(stats.hll.is_none(), "counted exactly, so no sketch");
            assert!(stats.value_counts.is_some());
        }
        let all: ArrayRef = Arc::new(Int64Array::from(vec![10, 50, 10, 5, 30, 50]));
        let want = column_hll(from_ref(&all))
            .expect("sketchable")
            .estimate()
            .round() as usize;
        assert_eq!(
            scalar_distinct(&read_column(&entries, fid("n"))),
            Some(want)
        );
    }

    /// A superfile in which the column is null throughout carries neither
    /// sketch nor table; it adds nothing to the estimate and withholds
    /// nothing. Null throughout every superfile, the column has no
    /// distinct value at all.
    #[test]
    fn scalar_distinct_skips_a_superfile_where_the_column_is_null_throughout() {
        let values: ArrayRef = Arc::new(Int64Array::from(vec![10, 50, 10]));
        let nulls: ArrayRef = Arc::new(Int64Array::from(vec![None::<i64>, None]));
        let entries = vec![
            entry_from_column("n", &values),
            entry_from_column("n", &nulls),
        ];
        let want = column_hll(from_ref(&values))
            .expect("sketchable")
            .estimate()
            .round() as usize;
        assert_eq!(
            scalar_distinct(&read_column(&entries, fid("n"))),
            Some(want)
        );

        let only_nulls = vec![
            entry_from_column("n", &nulls),
            entry_from_column("n", &nulls),
        ];
        assert_eq!(
            scalar_distinct(&read_column(&only_nulls, fid("n"))),
            Some(0)
        );
    }

    /// The statistics fold helpers return `None` when a column carries no
    /// usable stat — both when the column has min/max only (no additive
    /// stat) and when it's absent entirely. Exercises the `?` short-circuit
    /// branches of each fold over the one read per superfile.
    #[test]
    fn scalar_statistics_helpers_return_none_when_stat_absent() {
        let entries = vec![entry_minmax_only("s", "alpha", "omega")];
        let present = read_column(&entries, fid("s"));
        // Column present, but the additive stats are absent → None.
        assert!(scalar_sum(&present).is_none(), "no sum stat → None");
        assert!(scalar_distinct(&present).is_none(), "no hll stat → None");
        assert!(
            scalar_null_count(&present).is_none(),
            "no null_count stat → None"
        );
        // min/max IS present for the column.
        assert!(scalar_min_max(&present).is_some());
        // A column absent from every entry yields None for all helpers.
        let missing = read_column(&entries, fid("missing"));
        assert!(scalar_sum(&missing).is_none());
        assert!(scalar_min_max(&missing).is_none());
        assert!(scalar_null_count(&missing).is_none());
    }

    /// How a test scan reads a wide file: its projection, filter (a row filter
    /// when `row_filter`), access plan, number of partitions, and which row
    /// groups are already cached.
    #[derive(Debug)]
    struct ScanShape {
        name: &'static str,
        projection: Option<Vec<usize>>,
        filter: Option<Expr>,
        row_filter: bool,
        plan: Option<ParquetAccessPlan>,
        partitions: u64,
        cached_row_groups: Vec<usize>,
        /// Rows the scan stops after, as a pushed `LIMIT` stops it.
        limit: Option<usize>,
        /// A top-k on `a`: its filter starts as "every row", and once the scan
        /// returns its first record batch it tightens to `a <` this, as a
        /// top-k's does once its heap is full. Run as a row filter.
        top_k: Option<i64>,
        /// Rows from this `a` on pass the tightened top-k filter too, so it
        /// rules out only the row groups between, and the scan reads on.
        top_k_from: Option<i64>,
    }

    /// What one scan returned and cost.
    #[derive(Debug)]
    struct ScanRun {
        rows: usize,
        /// Every value of every row, see [`answer_of`].
        answer: u64,
        /// Bytes the scan downloaded from object storage, through the cache.
        fetched: u64,
        /// GETs the cache made to object storage.
        gets: usize,
        /// The byte range of each of those GETs.
        reads: Vec<Range<u64>>,
        /// Page bytes the scan's work stats counted, which must not depend on
        /// what the cache held.
        page_bytes: u64,
    }

    impl ScanRun {
        /// What must not change with read-ahead: the answer and the bytes
        /// downloaded.
        fn answer_and_bytes(&self) -> (usize, u64, u64) {
            (self.rows, self.answer, self.fetched)
        }
    }

    /// A fingerprint of every value of every row in `batches`, whatever order
    /// the partitions return them in: each row's values are hashed, and the
    /// row hashes added up.
    fn answer_of(batches: &[RecordBatch]) -> u64 {
        let options = FormatOptions::default();
        let mut answer = 0u64;
        for batch in batches {
            let columns: Vec<ArrayFormatter> = batch
                .columns()
                .iter()
                .map(|c| ArrayFormatter::try_new(c.as_ref(), &options).expect("formatter"))
                .collect();
            for row in 0..batch.num_rows() {
                let mut hasher = DefaultHasher::new();
                for column in &columns {
                    column.value(row).to_string().hash(&mut hasher);
                }
                answer = answer.wrapping_add(hasher.finish());
            }
        }
        answer
    }

    /// A wide test file: its bytes and footer.
    type WideFile = (Bytes, Arc<ParquetMetaData>);

    /// Rows per row group in the wide file, enough to cross the cache's blocks.
    const WIDE_ROWS_PER_GROUP: usize = 20_000;
    /// Rows per page in the wide file, so the page index can narrow a chunk.
    const WIDE_PAGE_ROWS: usize = 2_000;
    /// Rows per row group in the read-through test's file: twenty pages of
    /// `b`, so its pages 0 and 10 lie between object_store's merge gap and
    /// [`PAGE_READ_THROUGH_BYTES`] apart, and pages 0 and 19 further.
    const SPREAD_ROWS_PER_GROUP: usize = 40_000;
    /// The kept pages of the read-through test, near and far apart.
    const NEAR_PAGES: [usize; 2] = [0, 10];
    const FAR_PAGES: [usize; 2] = [0, 19];
    /// A page between the far pages, which the scan must not download.
    const SKIPPED_PAGE: usize = 9;
    /// Where the page-index test's range starts and ends, in tenths of a row
    /// group: the last tenth of row group 1 to the first tenth of row group 5,
    /// so most of both is left unread.
    const NARROWED_TENTHS: (i64, i64) = (9, 1);
    /// Percent of rows the row-filter test's filter on `a` keeps: most row
    /// groups, so batches run, but not the last ones.
    const ROW_FILTER_KEPT_PERCENT: i64 = 85;
    /// How long each read from object storage takes, so reads in flight
    /// together overlap like GETs do.
    const GET_LATENCY: Duration = Duration::from_millis(20);
    /// Row groups' worth of rows the LIMIT shapes stop after, in each
    /// partition: enough to start reading ahead. With one partition, fetching
    /// on to the end of the file would be four times the read; with two, each
    /// partition holds four row groups, so it would be twice.
    const LIMIT_ROW_GROUPS: usize = 2;
    /// Row groups' worth of rows the top-k shape keeps once its filter
    /// tightens.
    const TOP_K_ROW_GROUPS: usize = 3;
    /// The row group from which the top-k shape that rules out only some row
    /// groups keeps every row again: the file's last two are read after the
    /// jump.
    const TOP_K_FROM_ROW_GROUP: usize = fixture::GROUPS - 2;
    /// Random shapes the randomized contract test checks.
    const RANDOM_SHAPES: u64 = 48;
    /// Rows per row group and per page of the random test's files: row groups
    /// inside one cache block, a few blocks wide, many blocks wide, and many
    /// blocks with one page per column.
    const RANDOM_LAYOUTS: [(usize, usize); 4] = [
        (2_000, 500),
        (8_000, 2_000),
        (20_000, 2_000),
        (20_000, 20_000),
    ];
    /// Odds and choices for [`random_shape`]: projecting some columns, keeping
    /// each one, a row filter, an access plan, a cached row group, and how
    /// many kinds of filter and row-group access it picks from.
    const RANDOM_PROJECTION_ODDS: f64 = 0.6;
    const RANDOM_COLUMN_ODDS: f64 = 0.5;
    const RANDOM_ROW_FILTER_ODDS: f64 = 0.5;
    const RANDOM_PLAN_ODDS: f64 = 0.4;
    const RANDOM_CACHED_ODDS: f64 = 0.15;
    const RANDOM_FILTER_KINDS: u32 = 4;
    const RANDOM_ACCESS_KINDS: u32 = 5;
    /// Latency of each read in the random test: enough for reads to overlap,
    /// small enough to run many shapes.
    const RANDOM_GET_LATENCY: Duration = Duration::from_millis(2);
    /// Size of the file the no-footer test opens; it's never read.
    const FOOTERLESS_FILE_BYTES: u64 = 1024;
    /// Extra GETs one shape may take, on top of read-ahead off's (or twice
    /// those, for a LIMIT shape): read-ahead downloads the same blocks, but
    /// groups them into GETs its own way.
    const GET_SLACK: usize = 2;
    /// The smallest download the fixture's cache makes. A short miss
    /// downloads this much, and where the extra bytes land depends on which
    /// read misses first.
    const CACHE_MIN_GET: u64 = 512 * 1024;

    /// Scan `file` cold through DataFusion's own Parquet opener and the disk
    /// cache, as in production, with each read taking `latency`. Returns the
    /// run and the most bytes read-ahead held.
    async fn scan_through_the_cache(
        read_ahead: bool,
        shape: &ScanShape,
        file: &WideFile,
        latency: Duration,
    ) -> (ScanRun, usize) {
        let (bytes, meta) = (file.0.clone(), Arc::clone(&file.1));
        let size = bytes.len() as u64;
        let superfile = fixture::Superfile::with_latency(bytes, latency);
        let dir = tempfile::tempdir().expect("tempdir");
        let (_cache, source) = fixture::block_cached(&superfile, dir.path());
        for &rg in &shape.cached_row_groups {
            let (start, len) = (0..meta.row_group(rg).num_columns())
                .map(|c| meta.row_group(rg).column(c).byte_range())
                .fold((u64::MAX, 0), |(s, e), (cs, cl)| {
                    (s.min(cs), e.max(cs + cl))
                });
            source.range(start, len - start).await.expect("warm");
        }
        superfile.clear();

        let path = ObjPath::from("t/sf.parquet");
        let ((store, stats), _) = with_op_stats(|| {
            let store = Arc::new(SuperfileObjectStore::new());
            (store, current().expect("a work stats scope"))
        });
        store.insert_source(path.clone(), source);
        let footers: Arc<ScanFooters> = Arc::default();
        footers.insert(
            path.clone(),
            Arc::new(ScanFooter::new(Arc::clone(&meta), column_shapes(&meta))),
        );
        let schema = fixture::schema();
        let budget = ConnectionMemoryBudget::measured();
        let read_ahead_state = Arc::new(ScanReadAhead::new(
            Arc::clone(&store),
            Arc::clone(&budget),
            Arc::clone(&schema),
        ));
        if !read_ahead {
            read_ahead_state.reclaim();
        }
        // The plan rule marks a scan a LIMIT or top-k can stop early; this
        // harness builds the scan without the optimizer, so it marks it here.
        if shape.limit.is_some() || shape.top_k.is_some() {
            read_ahead_state.set_may_stop_early();
        }
        let factory = ScanReaderFactory {
            read_ahead: Arc::clone(&read_ahead_state),
            footers,
            deferred: None,
        };
        let mut parquet = ParquetSource::new(Arc::clone(&schema))
            .with_parquet_file_reader_factory(Arc::new(factory));
        let df_schema = DFSchema::try_from(Arc::clone(&schema)).expect("schema");
        let planned = |filter: &Expr| {
            create_physical_expr(
                filter,
                &df_schema,
                &ExecutionProps::new(),
                &PhysicalPlanningContext::default(),
            )
            .expect("predicate")
        };
        let top_k = shape.top_k.map(|_| {
            Arc::new(DynamicFilterPhysicalExpr::new(
                vec![planned(&col("a"))],
                planned(&lit(true)),
            ))
        });
        let predicate = match (&shape.filter, &top_k) {
            (Some(filter), _) => Some((planned(filter), shape.row_filter)),
            (None, Some(top_k)) => Some((Arc::clone(top_k) as Arc<dyn PhysicalExpr>, true)),
            (None, None) => None,
        };
        if let Some((predicate, row_filter)) = predicate {
            // The way the meter hands it over when the scan runs.
            read_ahead_state.set_predicate(Arc::clone(&predicate), None);
            parquet = parquet
                .with_predicate(predicate)
                .with_pushdown_filters(row_filter)
                .with_reorder_filters(row_filter);
        }
        let url = ObjectStoreUrl::parse("infino-test://t/").expect("url");
        let mut builder = FileScanConfigBuilder::new(url.clone(), Arc::new(parquet));
        for p in 0..shape.partitions {
            let (start, end) = (
                size * p / shape.partitions,
                size * (p + 1) / shape.partitions,
            );
            let mut file =
                PartitionedFile::new_with_range(path.to_string(), size, start as i64, end as i64);
            if let Some(plan) = &shape.plan {
                file = file.with_extension(plan.clone());
            }
            builder = builder.with_file_group(FileGroup::new(vec![file]));
        }
        let builder = builder
            .with_projection_indices(shape.projection.clone())
            .expect("projection")
            .with_limit(shape.limit);
        let scan = DataSourceExec::from_data_source(builder.build());
        let ctx = SessionContext::new();
        ctx.runtime_env().register_object_store(url.as_ref(), store);
        let batches = match (&top_k, shape.top_k) {
            (Some(filter), Some(bound)) => {
                let tightened = match shape.top_k_from {
                    Some(from) => col("a").lt(lit(bound)).or(col("a").gt_eq(lit(from))),
                    None => col("a").lt(lit(bound)),
                };
                let mut stream = execute_stream(scan, ctx.task_ctx()).expect("scan");
                let mut batches = Vec::new();
                while let Some(batch) = stream.next().await {
                    batches.push(batch.expect("batch"));
                    if batches.len() == 1 {
                        filter.update(planned(&tightened)).expect("tighten");
                    }
                }
                // How many rows got through before the filter tightened
                // depends on timing; the rows it keeps must not.
                batches
                    .iter()
                    .map(|batch| {
                        let a = batch.column_by_name("a").expect("a");
                        let mut kept = lt(a, &Int64Array::new_scalar(bound)).expect("compare");
                        if let Some(from) = shape.top_k_from {
                            let after = gt_eq(a, &Int64Array::new_scalar(from)).expect("compare");
                            kept = or(&kept, &after).expect("or");
                        }
                        filter_record_batch(batch, &kept).expect("filter")
                    })
                    .collect()
            }
            _ => collect(scan, ctx.task_ctx()).await.expect("scan"),
        };

        let run = ScanRun {
            rows: batches.iter().map(|b| b.num_rows()).sum(),
            answer: answer_of(&batches),
            fetched: superfile.fetched_bytes(),
            gets: superfile.reads().len(),
            reads: superfile.reads(),
            page_bytes: stats.snapshot().sql_page_bytes,
        };
        assert_eq!(budget.used(), 0, "every byte held ahead is given back");
        (run, budget.peak())
    }

    // Several workers, so a download ahead starts as soon as it's spawned and
    // races the scan's own reads.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn read_ahead_fetches_only_what_the_scan_would_through_the_cache() {
        // Each shape below is scanned twice, read-ahead off and on, through
        // DataFusion's own opener and the real disk cache:
        //  - the rows must match;
        //  - the bytes downloaded must match, within the cache's own slack,
        //    except that a LIMIT shape may fetch up to twice the bytes and
        //    the top-k shape one cache window more;
        //  - the GETs must not grow beyond `GET_SLACK`, or for a LIMIT shape
        //    beyond twice the GETs plus `GET_SLACK`.
        // This test pins that read-ahead downloads nothing the scan wouldn't,
        // except what a scan that stops early leaves unread.
        let file = fixture::wide_file(WIDE_ROWS_PER_GROUP, WIDE_PAGE_ROWS);
        let group = WIDE_ROWS_PER_GROUP as i64;
        let mut plan = ParquetAccessPlan::new_all(fixture::GROUPS);
        plan.skip(2);
        // The last rows of 4: the scan's own read of them ends next to 5.
        plan.scan_selection(
            4,
            RowSelection::from(vec![
                RowSelector::skip(WIDE_ROWS_PER_GROUP - 100),
                RowSelector::select(100),
            ]),
        );
        let every = |name| ScanShape {
            name,
            projection: None,
            filter: None,
            row_filter: false,
            plan: None,
            partitions: 1,
            cached_row_groups: Vec::new(),
            limit: None,
            top_k: None,
            top_k_from: None,
        };
        let shapes = [
            every("every column"),
            ScanShape {
                projection: Some(vec![0, 2]),
                ..every("two columns, one unread between")
            },
            ScanShape {
                // See `NARROWED_TENTHS`.
                filter: Some(
                    col("a")
                        .gt_eq(lit(group + NARROWED_TENTHS.0 * group / 10))
                        .and(col("a").lt(lit(5 * group + NARROWED_TENTHS.1 * group / 10))),
                ),
                ..every("a range the page index narrows")
            },
            ScanShape {
                filter: Some(col("c").gt(lit(0i64))),
                row_filter: true,
                ..every("a row filter")
            },
            ScanShape {
                plan: Some(plan),
                ..every("a plan that skips and selects")
            },
            ScanShape {
                partitions: 2,
                ..every("two partitions")
            },
            ScanShape {
                cached_row_groups: vec![0, 1],
                ..every("the first row groups already cached")
            },
            ScanShape {
                limit: Some(LIMIT_ROW_GROUPS * WIDE_ROWS_PER_GROUP),
                ..every("a LIMIT that stops mid-file")
            },
            ScanShape {
                limit: Some(LIMIT_ROW_GROUPS * WIDE_ROWS_PER_GROUP),
                partitions: 2,
                ..every("a LIMIT over two partitions")
            },
            ScanShape {
                projection: Some(vec![0, 2]),
                top_k: Some(TOP_K_ROW_GROUPS as i64 * group),
                ..every("a top-k whose filter tightens mid-scan")
            },
            ScanShape {
                projection: Some(vec![0, 2]),
                top_k: Some(TOP_K_ROW_GROUPS as i64 * group),
                top_k_from: Some(TOP_K_FROM_ROW_GROUP as i64 * group),
                ..every("a top-k whose filter rules out only the row groups between")
            },
        ];
        for shape in &shapes {
            let (off, _) = scan_through_the_cache(false, shape, &file, GET_LATENCY).await;
            let (on, held) = scan_through_the_cache(true, shape, &file, GET_LATENCY).await;
            let name = shape.name;
            assert_eq!(
                (on.rows, on.answer),
                (off.rows, off.answer),
                "{name}: same rows"
            );
            match (shape.limit, shape.top_k) {
                // A scan that stops early may have fetched ahead what it never
                // reads, but no more than it read.
                (Some(_), _) => {
                    assert!(
                        on.fetched <= 2 * off.fetched + partition_slack(shape.partitions),
                        "{name}: at most twice the bytes from storage: {on:?} vs {off:?}"
                    );
                    assert!(
                        on.gets <= 2 * off.gets + GET_SLACK,
                        "{name}: at most twice the GETs: {on:?} vs {off:?}"
                    );
                }
                // Once the filter tightens, the scan stops reading `c` for rows
                // past the bound, so its reads get short, and a short read
                // downloads a whole cache window (`CACHE_MIN_GET`). A batch can
                // shift where that window lands: one window more at most.
                (None, Some(_)) => {
                    assert!(
                        on.fetched <= off.fetched + CACHE_MIN_GET,
                        "{name}: the same bytes from storage, but one window: {on:?} vs {off:?}"
                    );
                    assert!(
                        on.gets <= off.gets + GET_SLACK,
                        "{name}: GETs: {on:?} vs {off:?}"
                    );
                }
                (None, None) => {
                    assert!(
                        on.fetched.abs_diff(off.fetched) <= partition_slack(shape.partitions),
                        "{name}: same bytes from storage: {on:?} vs {off:?}"
                    );
                    assert!(
                        on.gets <= off.gets + GET_SLACK,
                        "{name}: GETs: {on:?} vs {off:?}"
                    );
                }
            }
            // A top-k's filter may rule out every row group left before
            // read-ahead starts; the scan then skips them, and so does it.
            // One that leaves later row groups in still reads them ahead.
            assert!(
                held > 0 || (shape.top_k.is_some() && shape.top_k_from.is_none()),
                "{name}: reads ahead"
            );
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn kept_pages_a_little_apart_in_one_chunk_are_read_in_one_get() {
        // A filter on `a` the page index narrows to two pages of row group 1,
        // the way a join's `_id`s land on pages apart from each other. Scanned
        // cold through DataFusion's opener and the disk cache:
        //  - two pages of `b` closer than `PAGE_READ_THROUGH_BYTES` come down
        //    in one GET, the skipped pages between them included;
        //  - two pages further apart do not, and the pages between them are
        //    never downloaded;
        //  - either way the scan keeps exactly the two pages' rows.
        let file = fixture::wide_file(SPREAD_ROWS_PER_GROUP, WIDE_PAGE_ROWS);
        let offsets = file.1.page_index().expect("page index");
        let b_pages = offsets.page_locations(1, 1).expect("page index");
        let page = |p: usize| {
            let start = b_pages[p].offset as u64;
            start..start + b_pages[p].compressed_page_size as u64
        };
        let shape = |name, kept: [usize; 2]| ScanShape {
            name,
            projection: None,
            filter: Some(
                col("a").in_list(
                    kept.iter()
                        .map(|&p| lit((SPREAD_ROWS_PER_GROUP + p * WIDE_PAGE_ROWS) as i64))
                        .collect(),
                    false,
                ),
            ),
            row_filter: false,
            plan: None,
            partitions: 1,
            cached_row_groups: Vec::new(),
            limit: None,
            top_k: None,
            top_k_from: None,
        };

        let [first, last] = NEAR_PAGES;
        let gap = page(last).start - page(first).end;
        assert!(
            OBJECT_STORE_COALESCE_DEFAULT < gap && gap <= PAGE_READ_THROUGH_BYTES,
            "the near pages sit between the two gaps: {gap}"
        );
        let (near, _) =
            scan_through_the_cache(true, &shape("near", NEAR_PAGES), &file, GET_LATENCY).await;
        assert_eq!(near.rows, 2 * WIDE_PAGE_ROWS, "near: the two pages' rows");
        assert!(
            near.reads
                .iter()
                .any(|r| r.start <= page(first).start && page(last).end <= r.end),
            "near: one GET reads both pages and the gap: {near:?}"
        );
        let warm = ScanShape {
            cached_row_groups: vec![1],
            ..shape("warm", NEAR_PAGES)
        };
        let (warm, _) = scan_through_the_cache(true, &warm, &file, GET_LATENCY).await;
        assert_eq!(warm.gets, 0, "warm: every page is local");
        assert_eq!(
            near.page_bytes, warm.page_bytes,
            "the pages counted don't depend on what was read through"
        );

        let [first, last] = FAR_PAGES;
        assert!(page(last).start - page(first).end > PAGE_READ_THROUGH_BYTES);
        let (far, _) =
            scan_through_the_cache(true, &shape("far", FAR_PAGES), &file, GET_LATENCY).await;
        assert_eq!(far.rows, 2 * WIDE_PAGE_ROWS, "far: the two pages' rows");
        assert!(near.gets < far.gets, "near: fewer GETs than far apart");
        let skipped = page(SKIPPED_PAGE);
        assert!(
            !far.reads
                .iter()
                .any(|r| r.start < skipped.end && skipped.start < r.end),
            "far: a page between them is not downloaded: {far:?}"
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn kept_pages_of_different_columns_are_not_read_through_as_one() {
        // A scan of `a` and `b` keeping one page of each in row group 1,
        // picked so the bytes between them (the rest of `a`'s chunk, then the
        // start of `b`'s) are wider than object_store's merge gap but within
        // `PAGE_READ_THROUGH_BYTES`. Close enough to read through, but the
        // gap runs across a chunk boundary, so each page comes down in a GET
        // of its own.
        let file = fixture::wide_file(SPREAD_ROWS_PER_GROUP, WIDE_PAGE_ROWS);
        let offsets = file.1.page_index().expect("page index");
        let locations = |column: usize| offsets.page_locations(1, column).expect("page index");
        let page = |column: usize, p: usize| {
            let at = &locations(column)[p];
            at.offset as u64..at.offset as u64 + at.compressed_page_size as u64
        };
        let kept = (0..locations(0).len())
            .find(|&p| {
                let gap = page(1, p).start - page(0, p).end;
                OBJECT_STORE_COALESCE_DEFAULT < gap && gap <= PAGE_READ_THROUGH_BYTES
            })
            .expect("a page whose two columns sit between the two gaps");
        let (a, b) = (page(0, kept), page(1, kept));
        let (b_start, _) = file.1.row_group(1).column(1).byte_range();
        assert!(
            a.end < b_start && b_start < b.start,
            "the gap crosses into b's chunk"
        );
        let shape = ScanShape {
            name: "two columns",
            projection: Some(vec![0, 1]),
            filter: Some(col("a").in_list(
                vec![lit((SPREAD_ROWS_PER_GROUP + kept * WIDE_PAGE_ROWS) as i64)],
                false,
            )),
            row_filter: false,
            plan: None,
            partitions: 1,
            cached_row_groups: Vec::new(),
            limit: None,
            top_k: None,
            top_k_from: None,
        };
        let (run, _) = scan_through_the_cache(true, &shape, &file, GET_LATENCY).await;
        assert_eq!(run.rows, WIDE_PAGE_ROWS, "the kept page's rows");
        assert!(
            !run.reads
                .iter()
                .any(|r| r.start <= a.start && b.end <= r.end),
            "a GET read through from a's chunk into b's: {run:?}"
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_column_the_scan_skips_is_never_read_through() {
        // A scan of `a` and `c` reads both chunks whole and leaves `b`'s chunk
        // between them unread. `b`'s chunk is wider than object_store's merge
        // gap but within `PAGE_READ_THROUGH_BYTES`, so the gap between the two
        // reads is exactly `b`'s chunk: still not read through, since no byte
        // of it is wanted.
        let file = fixture::wide_file(WIDE_ROWS_PER_GROUP, WIDE_PAGE_ROWS);
        let skipped: Vec<Range<u64>> = file
            .1
            .row_groups()
            .iter()
            .map(|row_group| {
                let (start, len) = row_group.column(1).byte_range();
                start..start + len
            })
            .collect();
        assert!(
            skipped.iter().all(|chunk| {
                let len = chunk.end - chunk.start;
                OBJECT_STORE_COALESCE_DEFAULT < len && len <= PAGE_READ_THROUGH_BYTES
            }),
            "b's chunks sit between the two gaps: {skipped:?}"
        );
        let shape = ScanShape {
            name: "a and c",
            projection: Some(vec![0, 2]),
            filter: None,
            row_filter: false,
            plan: None,
            partitions: 1,
            cached_row_groups: Vec::new(),
            limit: None,
            top_k: None,
            top_k_from: None,
        };
        // Without read-ahead every read is fetched on demand.
        let (run, _) = scan_through_the_cache(false, &shape, &file, GET_LATENCY).await;
        assert_eq!(run.rows, WIDE_ROWS_PER_GROUP * fixture::GROUPS);
        assert!(
            !run.reads.iter().any(|read| skipped
                .iter()
                .any(|chunk| read.start <= chunk.start && chunk.end <= read.end)),
            "a GET read b's whole chunk: {run:?}"
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_row_filter_reading_in_turns_downloads_each_block_once() {
        // Under a row filter the scan reads a row group's columns in turns:
        //  - a batch starts on the first of those reads;
        //  - the scan's later reads of that row group can share a cache block
        //    with the batch's first column (one page per column here, so
        //    adjacent row groups meet inside a block).
        // This test pins that shared block being downloaded once.
        let file = fixture::wide_file(WIDE_ROWS_PER_GROUP, WIDE_ROWS_PER_GROUP);
        let rows = (WIDE_ROWS_PER_GROUP * fixture::GROUPS) as i64;
        let shape = ScanShape {
            name: "a row filter reading in turns",
            projection: None,
            filter: Some(
                col("a")
                    .lt(lit(rows * ROW_FILTER_KEPT_PERCENT / 100))
                    .and(col("c").lt(lit(0i64))),
            ),
            row_filter: true,
            plan: None,
            partitions: 1,
            cached_row_groups: vec![1, 4],
            limit: None,
            top_k: None,
            top_k_from: None,
        };
        let (off, _) = scan_through_the_cache(false, &shape, &file, GET_LATENCY).await;
        let (on, held) = scan_through_the_cache(true, &shape, &file, GET_LATENCY).await;
        assert_eq!(
            on.answer_and_bytes(),
            off.answer_and_bytes(),
            "same rows and bytes"
        );
        assert!(on.gets <= off.gets + GET_SLACK, "GETs: {on:?} vs {off:?}");
        assert!(held > 0, "reads ahead");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn random_scan_shapes_return_the_same_rows_and_bytes_with_read_ahead() {
        // The same check over random shapes: file layouts, projections,
        // filters, row filters, access plans, up to three partitions, and row
        // groups already cached. Read-ahead off vs on:
        //  - every shape returns the same rows;
        //  - bytes differ at most by where a short miss's window lands, and by
        //    partitions that meet inside a block each downloading it;
        //  - GETs can differ by one per shape, but not in total;
        //  - bytes don't grow in total over one-partition shapes. With more
        //    partitions, which one downloads a shared block first changes from
        //    run to run even without read-ahead, so they keep only their own
        //    bound.
        // This test pins read-ahead staying cost-neutral across shapes.
        let files: Vec<WideFile> = RANDOM_LAYOUTS
            .iter()
            .map(|&(rows, page_rows)| fixture::wide_file(rows, page_rows))
            .collect();
        let (mut gets_on, mut gets_off, mut read_ahead) = (0, 0, 0);
        let (mut bytes_on, mut bytes_off) = (0, 0);
        for seed in 0..RANDOM_SHAPES {
            let mut rng = StdRng::seed_from_u64(seed);
            let layout = rng.random_range(0..files.len());
            let shape = random_shape(&mut rng, RANDOM_LAYOUTS[layout].0);
            let file = &files[layout];
            let (off, _) = scan_through_the_cache(false, &shape, file, RANDOM_GET_LATENCY).await;
            let (on, held) = scan_through_the_cache(true, &shape, file, RANDOM_GET_LATENCY).await;
            let case = format!(
                "seed {seed}, layout {:?}, {shape:?}",
                RANDOM_LAYOUTS[layout]
            );
            assert_eq!(
                (on.rows, on.answer),
                (off.rows, off.answer),
                "same rows: {case}"
            );
            assert!(
                on.fetched.abs_diff(off.fetched)
                    <= CACHE_MIN_GET + partition_slack(shape.partitions),
                "bytes differ at most by where a download's minimum lands ({on:?} vs {off:?}): {case}"
            );
            if shape.partitions == 1 {
                bytes_on += on.fetched;
                bytes_off += off.fetched;
            }
            assert!(
                on.gets <= off.gets + GET_SLACK,
                "GETs ({on:?} vs {off:?}): {case}"
            );
            gets_on += on.gets;
            gets_off += off.gets;
            read_ahead += usize::from(held > 0);
        }
        assert!(
            gets_on <= gets_off,
            "no more GETs in all: {gets_on} vs {gets_off}"
        );
        assert!(
            bytes_on <= bytes_off + CACHE_MIN_GET,
            "no more bytes in all one-partition shapes: {bytes_on} vs {bytes_off}"
        );
        assert!(read_ahead > 0, "some shapes read ahead");
    }

    /// How much a scan with `partitions` partitions can download differently
    /// from run to run, with or without read-ahead: partitions that meet
    /// inside a cache block can each download it.
    fn partition_slack(partitions: u64) -> u64 {
        2 * (partitions - 1) * CACHE_MIN_GET
    }

    /// A random scan of a wide file with `rows_per_group` rows per row group.
    fn random_shape(rng: &mut StdRng, rows_per_group: usize) -> ScanShape {
        let rows = (rows_per_group * fixture::GROUPS) as i64;
        let column_count = fixture::schema().fields().len();
        let projection = rng.random_bool(RANDOM_PROJECTION_ODDS).then(|| {
            let columns: Vec<usize> = (0..column_count)
                .filter(|_| rng.random_bool(RANDOM_COLUMN_ODDS))
                .collect();
            if columns.is_empty() {
                vec![rng.random_range(0..column_count)]
            } else {
                columns
            }
        });
        let filter = match rng.random_range(0..RANDOM_FILTER_KINDS) {
            // A range on `a`, which counts up, so statistics and the page index
            // prune around it.
            0 => {
                let lo = rng.random_range(0..rows);
                let hi = rng.random_range(lo..=rows);
                Some(col("a").gt_eq(lit(lo)).and(col("a").lt(lit(hi))))
            }
            // On scrambled `c`: nothing prunes.
            1 => Some(col("c").gt(lit(rng.random_range(i64::MIN / 2..i64::MAX / 2)))),
            // Both.
            2 => Some(
                col("a")
                    .lt(lit(rng.random_range(0..rows)))
                    .and(col("c").lt(lit(0i64))),
            ),
            _ => None,
        };
        let row_filter = filter.is_some() && rng.random_bool(RANDOM_ROW_FILTER_ODDS);
        let plan = rng.random_bool(RANDOM_PLAN_ODDS).then(|| {
            let mut plan = ParquetAccessPlan::new_all(fixture::GROUPS);
            for rg in 0..fixture::GROUPS {
                match rng.random_range(0..RANDOM_ACCESS_KINDS) {
                    0 => plan.skip(rg),
                    1 => {
                        let skip = rng.random_range(0..rows_per_group);
                        let select = rng.random_range(1..=rows_per_group - skip);
                        plan.scan_selection(
                            rg,
                            RowSelection::from(vec![
                                RowSelector::skip(skip),
                                RowSelector::select(select),
                                RowSelector::skip(rows_per_group - skip - select),
                            ]),
                        );
                    }
                    // Every row: what page pruning leaves when it rules out nothing.
                    2 => plan.scan_selection(
                        rg,
                        RowSelection::from(vec![RowSelector::select(rows_per_group)]),
                    ),
                    _ => {}
                }
            }
            plan
        });
        ScanShape {
            name: "random",
            projection,
            filter,
            row_filter,
            plan,
            partitions: rng.random_range(1..=3),
            cached_row_groups: (0..fixture::GROUPS)
                .filter(|_| rng.random_bool(RANDOM_CACHED_ODDS))
                .collect(),
            limit: None,
            top_k: None,
            top_k_from: None,
        }
    }

    #[tokio::test]
    async fn the_meter_hands_read_ahead_the_predicate_its_scan_runs_with() {
        // DataFusion's filter pushdown puts the filter on the scan after the
        // provider built it, so read-ahead gets it from the meter when the
        // scan runs. This test pins that handover.
        let schema = fixture::schema();
        let read_ahead = Arc::new(ScanReadAhead::new(
            Arc::new(SuperfileObjectStore::new()),
            ConnectionMemoryBudget::measured(),
            Arc::clone(&schema),
        ));
        let df_schema = DFSchema::try_from(Arc::clone(&schema)).expect("schema");
        let predicate = create_physical_expr(
            &col("a").lt(lit(5i64)),
            &df_schema,
            &ExecutionProps::new(),
            &PhysicalPlanningContext::default(),
        )
        .expect("predicate");
        let source = ParquetSource::new(Arc::clone(&schema)).with_predicate(Arc::clone(&predicate));
        let url = ObjectStoreUrl::parse("infino-test://t/").expect("url");
        let config = FileScanConfigBuilder::new(url.clone(), Arc::new(source))
            .with_file_group(FileGroup::new(Vec::new()))
            .build();
        let meter = MeteredExec::new(DataSourceExec::from_data_source(config), None)
            .with_read_ahead(Arc::clone(&read_ahead));
        assert!(
            read_ahead.predicate().is_none(),
            "nothing before the scan runs"
        );
        let ctx = SessionContext::new();
        ctx.runtime_env()
            .register_object_store(url.as_ref(), Arc::new(SuperfileObjectStore::new()));
        meter.execute(0, ctx.task_ctx()).expect("execute");
        assert_eq!(
            read_ahead.predicate().map(|p| p.to_string()),
            Some(predicate.to_string())
        );
    }

    #[test]
    fn a_file_without_a_cached_footer_gets_a_plain_reader() {
        // A file whose footer wasn't parsed at open gets a reader that reads
        // the footer itself, instead of failing the scan.
        let factory = ScanReaderFactory {
            read_ahead: Arc::new(ScanReadAhead::new(
                Arc::new(SuperfileObjectStore::new()),
                ConnectionMemoryBudget::measured(),
                Arc::new(Schema::empty()),
            )),
            footers: Arc::default(),
            deferred: None,
        };
        let file = PartitionedFile::new("t/missing.parquet", FOOTERLESS_FILE_BYTES);
        assert!(
            factory
                .create_reader(0, file, None, &ExecutionPlanMetricsSet::new())
                .is_ok()
        );
    }

    /// `ScanReaderFactory`'s `Debug` reports the superfile
    /// (cached-meta) count and is otherwise unreachable from a normal
    /// scan. Build one with an empty meta map and render it.
    #[test]
    fn scan_reader_factory_debug_reports_superfile_count() {
        let factory = ScanReaderFactory {
            read_ahead: Arc::new(ScanReadAhead::new(
                Arc::new(SuperfileObjectStore::new()),
                ConnectionMemoryBudget::measured(),
                Arc::new(Schema::empty()),
            )),
            footers: Arc::default(),
            deferred: None,
        };
        let dbg = format!("{factory:?}");
        assert!(
            dbg.contains("ScanReaderFactory") && dbg.contains("superfiles: 0"),
            "Debug missing fields: {dbg}"
        );
    }

    // Pruning by Parquet footer bounds that leave a float column's NaNs out:
    // under a plain filter and under a top-k's cutoff, before and after a
    // compaction folds the superfiles' manifest bounds together.

    /// Superfiles of the NaN table, one commit each; only the last holds
    /// NaNs.
    const NAN_TABLE_FILES: usize = 3;
    /// Rows in each superfile of the NaN table without a NaN.
    const NAN_FREE_FILE_ROWS: usize = 40;
    /// Rows in the superfile holding the NaNs: one more than the others, so
    /// its manifest entry tells it apart whatever order the manifest lists.
    const NAN_FILE_ROWS: usize = NAN_FREE_FILE_ROWS + 1;
    /// Rows of that superfile, its first ones, that hold a NaN in both
    /// columns.
    const NAN_ROWS: usize = 3;
    /// Rows of that superfile, right after its NaN rows, whose `hi` is null.
    const NULL_ROWS: usize = 2;
    /// The rows a top-k of the NaN table keeps: as many as hold a NaN.
    const NAN_TOP_K: usize = NAN_ROWS;
    /// The one row group of each superfile of the NaN table.
    const ONLY_ROW_GROUP: usize = 0;

    /// A table of two float columns whose NaNs are in the last superfile
    /// only, beside numbers past the earlier superfiles' on the other side:
    ///
    /// - `lo`, a `Float64`, is `-1.0` before, and `-NaN` then `1.0` in the
    ///   last superfile;
    /// - `hi`, a nullable `Float32`, is `1.0` before, and `NaN`, then
    ///   [`NULL_ROWS`] nulls, then `-1.0` in the last superfile.
    ///
    /// The last superfile's footer bounds `lo` by `[1.0, 1.0]` and `hi` by
    /// `[-1.0, -1.0]`, leaving out the NaNs total order puts first ascending
    /// (`lo`) and first descending (`hi`).
    fn nan_table(dir: &TempDir) -> Supertable {
        let st = Supertable::create(nan_table_options(dir)).expect("create");
        for file in 0..NAN_TABLE_FILES {
            commit_nan_file(&st, file + 1 == NAN_TABLE_FILES);
        }
        st
    }

    /// Commit one superfile of the NaN table ([`nan_table`]) to `st`: the one holding the NaNs
    /// when `last`, else one without.
    fn commit_nan_file(st: &Supertable, last: bool) {
        let rows = if last {
            NAN_FILE_ROWS
        } else {
            NAN_FREE_FILE_ROWS
        };
        let (lo, hi): (Vec<f64>, Vec<Option<f32>>) = (0..rows)
            .map(|row| match (last, row) {
                (false, _) => (-1.0, Some(1.0)),
                (true, row) if row < NAN_ROWS => (-f64::NAN, Some(f32::NAN)),
                (true, row) if row < NAN_ROWS + NULL_ROWS => (1.0, None),
                (true, _) => (1.0, Some(-1.0)),
            })
            .unzip();
        let batch = RecordBatch::try_new(
            Arc::clone(&st.options().schema),
            vec![
                Arc::new(Float64Array::from(lo)) as ArrayRef,
                Arc::new(Float32Array::from(hi)),
            ],
        )
        .expect("batch");
        let mut writer = st.writer().expect("writer");
        writer.append(&batch).expect("append");
        writer.commit().expect("commit");
    }

    /// The options of the NaN table ([`nan_table`]) in `dir`.
    fn nan_table_options(dir: &TempDir) -> SupertableOptions {
        nan_options(Arc::new(
            LocalFsStorageProvider::new(dir.path()).expect("provider"),
        ))
    }

    /// The options of the NaN table ([`nan_table`]) over `storage`.
    fn nan_options(storage: Arc<dyn StorageProvider>) -> SupertableOptions {
        let schema = Arc::new(Schema::new(vec![
            Field::new("lo", DataType::Float64, false),
            Field::new("hi", DataType::Float32, true),
        ]));
        SupertableOptions::new(schema, vec![], vec![])
            .expect("options")
            .with_storage(storage)
    }

    /// The Arrow schema a superfile's reader parsed at open, which the scan's
    /// row-group pruning reads the file by, is the one its footer parses to,
    /// the raw footer's and the scan footer's alike.
    #[test]
    fn a_readers_schema_is_the_one_its_footer_parses_to() {
        let dir = TempDir::new().expect("tempdir");
        let st = nan_table(&dir);
        let provider = provider_of(&st);
        let rt = query_runtime();
        for entry in &provider.manifest().superfiles {
            let prepared = rt
                .block_on(provider.prepared_scan_file(Arc::clone(entry)))
                .expect("prepare");
            let parsed = parsed_file_schema(&prepared.footer).expect("parses");
            assert_eq!(parsed.as_ref(), prepared.reader.schema().as_ref());
        }
    }

    /// Whether the footer `provider` registers for `entry`'s superfile leaves
    /// its one row group to read under `filter`, written against the table:
    /// the statistics check DataFusion's Parquet opener and the kept-column
    /// scan make, by the footer both are handed.
    fn row_group_read(
        provider: &SupertableProvider,
        rt: &runtime::Runtime,
        entry: &Arc<SuperfileEntry>,
        filter: &Expr,
    ) -> bool {
        let prepared = rt
            .block_on(provider.prepared_scan_file(Arc::clone(entry)))
            .expect("prepare");
        let schema = DFSchema::try_from(Arc::clone(&provider.schema)).expect("schema");
        let predicate = create_physical_expr(
            filter,
            &schema,
            &ExecutionProps::new(),
            &PhysicalPlanningContext::default(),
        )
        .expect("predicate");
        let adapter: Arc<dyn PhysicalExprAdapterFactory> =
            Arc::new(TableExprAdapterFactory::new(provider.manifest()));
        let pruning = file_pruning(
            &predicate,
            &adapter,
            &provider.schema,
            prepared.reader.schema(),
        )
        .expect("pruning");
        statistics_pruned(
            ParquetAccessPlan::new_all(prepared.shape.row_counts.len()),
            &prepared.footer,
            &pruning,
            prepared.path.as_ref(),
        )
        .should_scan(ONLY_ROW_GROUP)
    }

    /// Row-group pruning by the footer the scan reads, on the NaN table
    /// ([`nan_table`]), under six filters, each what a top-k hands the scan
    /// as its cutoff (`ORDER BY ... LIMIT k`'s filter on the rows still to
    /// come) or a plain `WHERE`. Every superfile without a NaN is pruned
    /// under all six. The NaN superfile:
    ///
    /// - `lo < -NaN OR lo = -NaN`, an ascending cutoff at a negative NaN:
    ///   read, its `-NaN` rows equal the cutoff.
    /// - `lo < -1.0`: read, its `-NaN` rows sort before `-1.0`.
    /// - `hi > NaN OR hi = NaN`, a descending cutoff at a positive NaN:
    ///   read, its `NaN` rows equal the cutoff.
    /// - `hi > 1.0`: read, its `NaN` rows sort after `1.0`.
    /// - `lo > 1.0`: pruned, as no row passes; `lo`'s NaNs are negative, so
    ///   its footer max, `1.0`, stays.
    /// - `hi < -1.0`: pruned, as no row passes; `hi`'s NaNs are positive, so
    ///   its footer min, `-1.0`, stays.
    ///
    /// The NaN superfile's footer bounds leave out the very rows that pass
    /// the first four; the last two show the bound on the side its NaNs do
    /// not reach still pruning.
    #[test]
    fn footer_pruning_reads_nan_rows_and_keeps_the_other_bound() {
        let dir = TempDir::new().expect("tempdir");
        let st = nan_table(&dir);
        let provider = provider_of(&st);
        let rt = query_runtime();
        let at = |column: &str, cutoff: Expr, descending: bool| {
            let past = if descending {
                col(column).gt(cutoff.clone())
            } else {
                col(column).lt(cutoff.clone())
            };
            past.or(col(column).eq(cutoff))
        };
        // (name, filter, whether the NaN superfile's row group is read)
        let filters = [
            ("lo < -NaN", at("lo", lit(-f64::NAN), false), true),
            ("lo < -1.0", col("lo").lt(lit(-1.0)), true),
            ("hi > NaN", at("hi", lit(f32::NAN), true), true),
            ("hi > 1.0", col("hi").gt(lit(1.0f32)), true),
            ("lo > 1.0", col("lo").gt(lit(1.0)), false),
            ("hi < -1.0", col("hi").lt(lit(-1.0f32)), false),
        ];
        let entries = &provider.manifest().superfiles;
        assert_eq!(entries.len(), NAN_TABLE_FILES);
        for entry in entries {
            let holds_nan = entry.n_docs == NAN_FILE_ROWS as u64;
            for (name, filter, nan_file_read) in &filters {
                assert_eq!(
                    row_group_read(&provider, &rt, entry, filter),
                    holds_nan && *nan_file_read,
                    "{name}: superfile of {} rows",
                    entry.n_docs
                );
            }
        }
    }

    /// Every provider over a superfile with a NaN prunes by one adjusted
    /// footer, which the superfile's reader keeps: the catalog builds a
    /// provider per query, and none copies the footer again.
    #[test]
    fn every_provider_shares_one_nan_adjusted_footer() {
        let dir = TempDir::new().expect("tempdir");
        let st = nan_table(&dir);
        let rt = query_runtime();
        let prepared: Vec<Arc<PreparedScanFile>> = (0..2)
            .map(|_| {
                let provider = provider_of(&st);
                let entry = provider
                    .manifest()
                    .superfiles
                    .iter()
                    .find(|entry| entry.n_docs == NAN_FILE_ROWS as u64)
                    .cloned()
                    .expect("the NaN superfile");
                rt.block_on(provider.prepared_scan_file(entry))
                    .expect("prepare")
            })
            .collect();
        let (first, second) = (&prepared[0], &prepared[1]);
        assert!(
            Arc::ptr_eq(&first.reader, &second.reader),
            "both providers open the superfile through the one cached reader"
        );
        assert!(
            !Arc::ptr_eq(&first.footer, &first.reader.parquet_metadata()),
            "the NaN superfile's footer is adjusted"
        );
        assert!(Arc::ptr_eq(&first.footer, &second.footer));
    }

    /// A handle opened without statistics scans each superfile by its own footer and copies none:
    /// nothing failed, so it is told apart from a handle whose read of them did.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_handle_without_statistics_keeps_each_footer() {
        let dir = TempDir::new().expect("tempdir");
        drop(nan_table(&dir));
        let st = Supertable::open(nan_table_options(&dir).without_statistics()).expect("open");
        let provider = provider_of(&st);
        assert!(!provider.manifest().statistics_loaded());
        let entry = provider
            .manifest()
            .superfiles
            .iter()
            .find(|entry| entry.n_docs == NAN_FILE_ROWS as u64)
            .cloned()
            .expect("the NaN superfile");
        assert!(
            entry.scalar_stats.is_unavailable(),
            "no commit writes them anew"
        );
        let prepared = provider.prepared_scan_file(entry).await.expect("prepare");
        let footer = prepared
            .reader
            .parquet_metadata_with_page_index()
            .await
            .expect("footer");
        assert!(Arc::ptr_eq(&prepared.footer, &footer));
    }

    /// A filter the catalog's check let through to a handle without statistics reads them in the
    /// scan first, and counts every NaN row its superfile's own footer would prune.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_filter_on_a_handle_without_statistics_reads_them_in_the_scan() {
        let dir = TempDir::new().expect("tempdir");
        drop(nan_table(&dir));
        let st = Supertable::open(nan_table_options(&dir).without_statistics()).expect("open");
        let filtered = format!("SELECT count(*) FROM {TABLE_NAME} WHERE lo < -1.0");
        assert_eq!(count_of(&st, &filtered).await, NAN_ROWS as i64);
    }

    /// A refresh that swaps in a newer snapshot while a handle reads its statistics in place keeps
    /// both: the read retries over the refreshed snapshot rather than store over it. The handle has
    /// no metadata disk cache, so it opens each summaries section by reading its header by range;
    /// the refresh races that first range read.
    #[test]
    fn reading_statistics_keeps_a_refresh_that_races_it() {
        let dir = TempDir::new().expect("tempdir");
        drop(nan_table(&dir));
        let local: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let faults = FaultStorage::wrap(Arc::clone(&local));
        let st = Supertable::open(nan_options(faults.clone()).without_statistics()).expect("open");
        let peer = Supertable::open(nan_options(local)).expect("peer");
        let committed = Arc::new(atomic::AtomicU64::new(0));
        let (racing, seen) = (st.clone(), Arc::clone(&committed));
        faults.before(FaultOp::GetRange, MANIFEST_SUMMARIES_DIR, move || {
            thread::spawn(move || {
                commit_nan_file(&peer, false);
                seen.store(peer.manifest_id(), atomic::Ordering::Relaxed);
                runtime::Runtime::new()
                    .expect("runtime")
                    .block_on(racing.refresh())
                    .expect("refresh");
            })
            .join()
            .expect("the racing refresh");
        });
        st.load_statistics().expect("read the statistics");
        assert!(st.statistics_loaded());
        assert_eq!(st.manifest_id(), committed.load(atomic::Ordering::Relaxed));
    }

    /// A refresh after a handle read its statistics in place keeps them: the newer snapshot loads
    /// with them, as the handle now holds them, not without them, as it was opened.
    #[test]
    fn a_refresh_after_reading_statistics_keeps_them() {
        let dir = TempDir::new().expect("tempdir");
        drop(nan_table(&dir));
        let st = Supertable::open(nan_table_options(&dir).without_statistics()).expect("open");
        st.load_statistics().expect("read the statistics");
        let peer = Supertable::open(nan_table_options(&dir)).expect("peer");
        commit_nan_file(&peer, false);
        let refreshed = runtime::Runtime::new()
            .expect("runtime")
            .block_on(st.refresh())
            .expect("refresh");
        assert!(refreshed, "the peer's commit is new to the handle");
        assert_eq!(st.manifest_id(), peer.manifest_id());
        assert!(st.statistics_loaded());
    }

    /// A table opened lazily lists only the files it has loaded: here the one appended after
    /// the open, which holds the flag index. The older files, written before it, still hold true
    /// rows, and a flag filter counts every one of them.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_lazily_opened_table_counts_the_flags_of_files_it_has_not_loaded() {
        let dir = TempDir::new().expect("tempdir");
        let schema = Arc::new(Schema::new(vec![
            Field::new("seq", DataType::Int64, false),
            Field::new("title", DataType::LargeUtf8, false),
            Field::new("a", DataType::Boolean, true),
        ]));
        let options = || {
            let storage: Arc<dyn StorageProvider> =
                Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
            SupertableOptions::new(Arc::clone(&schema), vec![FtsConfig::new("title")], vec![])
                .expect("options")
                .with_storage(storage)
                // Every commit spills its files into a part of their own.
                .with_part_size_threshold_bytes(1)
        };
        let append = |st: &Supertable, seq: i64, a: Option<bool>| {
            let batch = RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(Int64Array::from(vec![seq])),
                    Arc::new(LargeStringArray::from(vec![format!("row {seq}")])),
                    Arc::new(BooleanArray::from(vec![a])),
                ],
            )
            .expect("batch");
            let mut writer = st.writer().expect("writer");
            writer.append(&batch).expect("append");
            writer.commit().expect("commit");
        };
        let created = Supertable::create(options()).expect("create");
        created
            .options()
            .writes_without_flag_index
            .store(true, Ordering::Relaxed);
        append(&created, 0, Some(true));
        append(&created, 1, Some(false));
        append(&created, 2, Some(true));
        drop(created);
        let st = Supertable::open(options().with_eager_load_threshold(0)).expect("open lazily");
        append(&st, 3, Some(true));
        assert_eq!(
            st.reader().expect("reader").manifest().superfiles.len(),
            1,
            "the lazily opened snapshot lists only the appended file"
        );
        let reader = st.reader().expect("reader");
        assert!(
            reader.manifest().term_index_complete(),
            "the term index lists every file, so it may prune parts"
        );
        // Part pruning on a flag of `a`: the index lists it only in the new file, and the
        // older files' parts, which hold `a` true without the index, stay.
        let a = reader.manifest().flag_id("a").expect("a flag");
        let leaf = PruneLeaf::TermPresence {
            column: FLAGS_COLUMN.to_owned(),
            terms: vec![a.to_string()],
            mode: BoolMode::And,
        };
        let kept = reader
            .manifest()
            .get_pruned_superfiles(&[leaf])
            .await
            .expect("prune");
        // The new file and the two older ones holding `a` true (seq 0 and 2).
        assert!(
            kept.len() >= 3,
            "older files holding a true flag stay: {}",
            kept.len()
        );
        let ctx = reader.sql_session_context().expect("session");
        for (sql, want) in [
            ("SELECT count(*) FROM supertable WHERE a", 3),
            ("SELECT count(*) FROM supertable WHERE a AND seq >= 0", 3),
            ("SELECT count(*) FROM supertable WHERE NOT a", 1),
            (
                "SELECT count(*) FROM supertable WHERE a AND text_match(title, 'row')",
                3,
            ),
        ] {
            assert_eq!(count_in(&ctx, sql).await, want, "{sql}");
        }
    }

    /// The single count `sql` answers in `ctx`.
    async fn count_in(ctx: &SessionContext, sql: &str) -> i64 {
        let batches = ctx
            .sql(sql)
            .await
            .expect("plan")
            .collect()
            .await
            .expect("run");
        batches[0]
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .expect("a count")
            .value(0)
    }

    /// The single count `sql` answers over `st`, run the way the catalog
    /// runs a statement: a provider over the table's current manifest, in a
    /// session of its own.
    async fn count_of(st: &Supertable, sql: &str) -> i64 {
        let reader = st.reader().expect("reader");
        let provider = SupertableProvider::new(reader.sql_schemas().scan().clone(), &reader);
        let ctx = sql_session_context(&st.options().connection_memory_budget, None).expect("ctx");
        ctx.register_table(TABLE_NAME, Arc::new(provider) as Arc<dyn TableProvider>)
            .expect("register");
        count_in(&ctx, sql).await
    }

    /// The NaN table's rows counted by SQL, every one the NaN rows pass, as
    /// three superfiles and again once a compaction folds them into one,
    /// whose manifest bounds are its inputs' merged: a plain `WHERE` past
    /// the numbers on either side, a top-k in either direction, and the
    /// side of `hi` its NaNs never reach, beside its nulls.
    #[tokio::test(flavor = "multi_thread")]
    async fn sql_counts_every_nan_row_before_and_after_a_compaction() {
        let dir = TempDir::new().expect("tempdir");
        let st = nan_table(&dir);
        let nan_rows = NAN_ROWS as i64;
        let numbers_below_zero = (NAN_FILE_ROWS - NAN_ROWS - NULL_ROWS) as i64;
        let queries = [
            (
                format!("SELECT count(*) FROM {TABLE_NAME} WHERE lo < -1.0"),
                nan_rows,
            ),
            (
                format!("SELECT count(*) FROM {TABLE_NAME} WHERE hi > 1.0"),
                nan_rows,
            ),
            (
                format!(
                    "SELECT count(*) FROM \
                     (SELECT lo FROM {TABLE_NAME} ORDER BY lo LIMIT {NAN_TOP_K}) \
                     WHERE isnan(lo)"
                ),
                nan_rows,
            ),
            (
                format!(
                    "SELECT count(*) FROM \
                     (SELECT hi FROM {TABLE_NAME} ORDER BY hi DESC NULLS LAST \
                     LIMIT {NAN_TOP_K}) WHERE isnan(hi)"
                ),
                nan_rows,
            ),
            (
                format!("SELECT count(*) FROM {TABLE_NAME} WHERE hi < 0.0"),
                numbers_below_zero,
            ),
            (
                format!("SELECT count(*) FROM {TABLE_NAME} WHERE hi IS NULL"),
                NULL_ROWS as i64,
            ),
        ];
        for (sql, expected) in &queries {
            assert_eq!(count_of(&st, sql).await, *expected, "before: {sql}");
        }
        st.compact_async(&CompactionSettings {
            target_superfile_size_mb: 1,
            min_fill_percent: 1,
            min_superfiles_for_merge: 2,
            ..CompactionSettings::default()
        })
        .await
        .expect("compact");
        assert_eq!(
            st.reader().expect("reader").n_superfiles(),
            1,
            "the three superfiles merged into one"
        );
        for (sql, expected) in &queries {
            assert_eq!(count_of(&st, sql).await, *expected, "after: {sql}");
        }
    }

    /// Files in the tables the metadata-budget tests read.
    const BUDGET_TEST_FILES: usize = 3;

    /// A table of [`BUDGET_TEST_FILES`] one-row files behind a lazy disk cache whose files
    /// count against its own `budget`.
    fn table_charged_to(
        budget: &'static HeapBudget,
    ) -> (
        TempDir,
        TempDir,
        Arc<DiskCacheStore>,
        Supertable,
        Arc<dyn StorageProvider>,
    ) {
        let storage_dir = TempDir::new().expect("storage tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(storage_dir.path()).expect("provider"));
        let options = || default_supertable_options().with_storage(Arc::clone(&storage));
        {
            let table = Supertable::create(options()).expect("create");
            for file in 0..BUDGET_TEST_FILES {
                let mut writer = table.writer().expect("writer");
                writer
                    .append(&build_title_batch(&[&format!("file {file}")]))
                    .expect("append");
                writer.commit().expect("commit");
            }
        }
        let (cache_dir, cache, table) = opened_charged_to(options(), budget);
        (storage_dir, cache_dir, cache, table, storage)
    }

    /// The table `options` name, opened behind a lazy disk cache of its own whose files count
    /// against `budget`.
    fn opened_charged_to(
        options: SupertableOptions,
        budget: &'static HeapBudget,
    ) -> (TempDir, Arc<DiskCacheStore>, Supertable) {
        let cache_dir = TempDir::new().expect("cache tempdir");
        let storage = options.storage.clone().expect("the options name a storage");
        let cache = lazy_foreground_disk_cache(storage, cache_dir.path());
        cache.use_heap_budget(budget);
        let table = Supertable::open(options.with_disk_cache(Arc::clone(&cache))).expect("open");
        (cache_dir, cache, table)
    }

    /// Prepare `entry` for a scan through `provider`, and return it with what that charged to
    /// `budget`.
    async fn charged_preparing(
        provider: &SupertableProvider,
        budget: &HeapBudget,
        entry: Arc<SuperfileEntry>,
    ) -> (Arc<PreparedScanFile>, u64) {
        let before = budget.charged();
        let prepared = provider.prepared_scan_file(entry).await.expect("prepare");
        (prepared, budget.charged() - before)
    }

    /// The bytes of the footer `prepared`'s reader parsed.
    fn parsed_bytes(prepared: &PreparedScanFile) -> u64 {
        prepared.reader.parquet_metadata().memory_size() as u64
    }

    /// A SQL session over `reader` with a provider of its own, as one catalog statement has.
    fn statement_over(table: &Supertable, reader: &SupertableReader) -> SessionContext {
        let provider = SupertableProvider::new(reader.sql_schemas().scan().clone(), reader);
        let ctx =
            sql_session_context(&table.options().connection_memory_budget, None).expect("ctx");
        ctx.register_table(TABLE_NAME, Arc::new(provider) as Arc<dyn TableProvider>)
            .expect("register");
        ctx
    }

    /// Run a scan of every file in `ctx` whose planning opens them all whatever the budget (an
    /// `ILIKE` the dictionary answers), so the statement holds them until it ends, and hand the
    /// session back.
    async fn scan_all(ctx: SessionContext) -> SessionContext {
        ctx.sql(&format!(
            "SELECT title FROM {TABLE_NAME} WHERE title ILIKE '%file%'"
        ))
        .await
        .expect("plan")
        .collect()
        .await
        .expect("run");
        ctx
    }

    /// A budget so small that a statement's planning share is nothing: a plain scan leaves every
    /// file it may to its scan.
    const NO_PLANNING_SHARE_BUDGET: u64 = 1;

    /// A budget's size over its planning share (see `HeapBudget::planning_share`).
    const BUDGET_PER_PLANNING_SHARE: u64 = 4;

    /// A budget no test table fills.
    const ROOMY_BUDGET: u64 = 1 << 40;

    /// Decoded columns the kept-columns test's cache may hold.
    const DECODED_KEPT_BYTES: usize = 1 << 20;

    /// How long each read takes in the scan-opens test, so opens started together overlap.
    const SCAN_OPEN_READ_DELAY: Duration = Duration::from_millis(50);

    /// What every superfile's storage path holds, and no other object's.
    const SUPERFILE_PATH_FRAGMENT: &str = "seg-";

    /// Files in the table the long-scan test reads one after another.
    const LONG_SCAN_FILES: usize = 8;

    /// Files the long-scan test's table opens at once: more than it has, so the cap on cached
    /// files no query holds (sized from it) never drops one, and only the budget's pass can.
    const LONG_SCAN_IN_FLIGHT: usize = 2 * LONG_SCAN_FILES;

    /// Run `sql` over `table` through a provider of its own, as one catalog statement has. Returns
    /// the provider, the session holding the statement open, and the sorted `title`s it returned.
    async fn titles_of(
        table: &Supertable,
        sql: &str,
    ) -> (Arc<SupertableProvider>, SessionContext, Vec<String>) {
        let reader = table.reader().expect("reader");
        let provider = Arc::new(SupertableProvider::new(
            reader.sql_schemas().scan().clone(),
            &reader,
        ));
        let (ctx, titles) = titles_from(table, Arc::clone(&provider), &[], sql).await;
        (provider, ctx, titles)
    }

    /// Run `sql` over `table` through `provider`, after the session `settings`. Returns the session
    /// holding the statement open and the sorted `title`s it returned.
    async fn titles_from(
        table: &Supertable,
        provider: Arc<SupertableProvider>,
        settings: &[&str],
        sql: &str,
    ) -> (SessionContext, Vec<String>) {
        let ctx =
            sql_session_context(&table.options().connection_memory_budget, None).expect("ctx");
        for setting in settings {
            ctx.sql(setting).await.expect("setting");
        }
        ctx.register_table(TABLE_NAME, provider as Arc<dyn TableProvider>)
            .expect("register");
        let batches = ctx
            .sql(sql)
            .await
            .expect("plan")
            .collect()
            .await
            .expect("run");
        let mut titles: Vec<String> = batches
            .iter()
            .flat_map(|batch| {
                let column = batch.column(0).as_any().downcast_ref::<LargeStringArray>();
                column
                    .into_iter()
                    .flatten()
                    .flatten()
                    .map(str::to_string)
                    .collect::<Vec<_>>()
            })
            .collect();
        titles.sort();
        (ctx, titles)
    }

    /// Every title [`table_charged_to`] writes, sorted.
    fn budget_test_titles() -> Vec<String> {
        (0..BUDGET_TEST_FILES)
            .map(|file| format!("file {file}"))
            .collect()
    }

    /// A plain scan whose planning share is used up leaves its files to its scan, which opens
    /// each when it reaches it and holds none past the statement.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_plain_scan_past_its_planning_share_leaves_its_files_to_the_scan() {
        // Three files, a budget whose planning share is nothing, memory to spare. A plain scan:
        //  - planning prepares the first file only;
        //  - the scan opens the other two, counted against the budget, and returns every row;
        //  - short of memory, the statement end lets them go, though planning held none.
        // This test pins the switch and that the statement end checks the files its scan opened.
        let budget = HeapBudget::with_budget(Some(NO_PLANNING_SHARE_BUDGET));
        let (_storage, _cache_dir, cache, table, _) = table_charged_to(budget);
        budget.set_short_of_memory(false);
        let plain = format!("SELECT title FROM {TABLE_NAME}");
        let (provider, ctx, titles) = titles_of(&table, &plain).await;
        assert_eq!(titles, budget_test_titles());
        assert_eq!(
            provider.prepared_scan_files.files.len(),
            1,
            "planning opens the first file only"
        );
        assert_eq!(
            cache.stats().n_entries,
            BUDGET_TEST_FILES as u64,
            "the scan opened the rest"
        );
        assert!(budget.charged() > 0, "and counted");

        budget.set_short_of_memory(true);
        drop(ctx);
        drop(provider);
        assert_eq!(cache.stats().n_entries, 0, "the statement end lets them go");
        assert_eq!(budget.charged(), 0);
    }

    /// Planning counts what it holds as it opens, and stops at its share, not before.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn planning_opens_files_until_its_share_is_full_then_stops() {
        // Three files opened one at a time.
        //  - with a share no table fills, planning prepares all three;
        //  - with a share one byte past the first file's metadata, the first file leaves room, the
        //    second fills it: planning prepares two and the scan opens the third.
        // Both return every row. This test pins that the switch is measured from the files opened.
        let (_storage, _cache_dir, _cache, measured, storage) =
            table_charged_to(HeapBudget::with_budget(None));
        let provider = provider_of(&measured);
        let first = Arc::clone(&provider.manifest().superfiles[0]);
        let first_bytes = provider
            .prepared_scan_file(first)
            .await
            .expect("prepare")
            .metadata_bytes();
        let two_files = (first_bytes + 1) * BUDGET_PER_PLANNING_SHARE;
        for (budget, planned) in [(ROOMY_BUDGET, BUDGET_TEST_FILES), (two_files, 2)] {
            let options = default_supertable_options()
                .with_storage(Arc::clone(&storage))
                .with_superfiles_in_flight(1);
            let (_cache_dir, _cache, table) =
                opened_charged_to(options, HeapBudget::with_budget(Some(budget)));
            let plain = format!("SELECT title FROM {TABLE_NAME}");
            let (provider, _ctx, titles) = titles_of(&table, &plain).await;
            assert_eq!(titles, budget_test_titles(), "budget {budget}");
            assert_eq!(
                provider.prepared_scan_files.files.len(),
                planned,
                "budget {budget}"
            );
        }
    }

    /// Planning's opens running at once see each other's metadata: it stops at its share as it
    /// does opening one file at a time.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn planning_opening_files_at_once_stops_at_its_share() {
        // Three cold files, all opened at once.
        //  - with a share no table fills, planning prepares all three;
        //  - with a share one byte past the first file's metadata, it prepares two;
        //  - with a share the first file fills, it prepares that one alone.
        // Every case returns every row. This test pins that opens still in flight count toward
        // the share: counted only once finished, all three find it empty and planning keeps them.
        let (_storage, _cache_dir, _cache, measured, storage) =
            table_charged_to(HeapBudget::with_budget(None));
        let provider = provider_of(&measured);
        let first = Arc::clone(&provider.manifest().superfiles[0]);
        let first_bytes = provider
            .prepared_scan_file(first)
            .await
            .expect("prepare")
            .metadata_bytes();
        for (budget, planned) in [
            (ROOMY_BUDGET, BUDGET_TEST_FILES),
            ((first_bytes + 1) * BUDGET_PER_PLANNING_SHARE, 2),
            (first_bytes * BUDGET_PER_PLANNING_SHARE, 1),
        ] {
            let options = default_supertable_options()
                .with_storage(Arc::clone(&storage))
                .with_superfiles_in_flight(BUDGET_TEST_FILES);
            let (_cache_dir, _cache, table) =
                opened_charged_to(options, HeapBudget::with_budget(Some(budget)));
            let plain = format!("SELECT title FROM {TABLE_NAME}");
            let (provider, _ctx, titles) = titles_of(&table, &plain).await;
            assert_eq!(titles, budget_test_titles(), "budget {budget}");
            assert_eq!(
                provider.prepared_scan_files.files.len(),
                planned,
                "budget {budget}"
            );
        }
    }

    /// Rows in each larger file of the unequal-footers test, one row group each.
    const LARGE_FOOTER_ROW_GROUPS: usize = 100;

    /// Planning's opens running at once hold what files of unequal metadata weigh, not what the
    /// first one does: it stops at its share as it does opening one file at a time.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn planning_opening_files_of_unequal_metadata_at_once_stops_at_its_share() {
        // Three cold files, the first of one row group and the other two of a hundred, all opened
        // at once.
        //  - with a share one byte past the first file's metadata twice over, planning prepares
        //    the first and one large file: the second large one finds the first two past it;
        //  - with a share one byte past the first and one large file, it prepares all three;
        //  - with a share the first file fills, it prepares that one alone.
        // Every case returns every row. This test pins that an open is held by what its own file
        // weighs: each sized as the first file, both large files fit the first share.
        let storage_dir = TempDir::new().expect("storage tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(storage_dir.path()).expect("provider"));
        let options = || {
            let mut options = default_supertable_options()
                .with_storage(Arc::clone(&storage))
                .with_superfiles_in_flight(BUDGET_TEST_FILES);
            options.row_group_size = Some(1);
            options
        };
        let mut titles = Vec::new();
        {
            let table = Supertable::create(options()).expect("create");
            for file in 0..BUDGET_TEST_FILES {
                let rows = match file {
                    0 => 1,
                    _ => LARGE_FOOTER_ROW_GROUPS,
                };
                let file_titles: Vec<String> = (0..rows)
                    .map(|row| format!("file {file} row {row}"))
                    .collect();
                let refs: Vec<&str> = file_titles.iter().map(String::as_str).collect();
                let mut writer = table.writer().expect("writer");
                writer.append(&build_title_batch(&refs)).expect("append");
                writer.commit().expect("commit");
                titles.extend(file_titles);
            }
        }
        titles.sort();
        let (_measure_dir, _measure_cache, measured) =
            opened_charged_to(options(), HeapBudget::with_budget(None));
        let provider = provider_of(&measured);
        let mut bytes = Vec::new();
        for entry in &provider.manifest().superfiles {
            let prepared = provider
                .prepared_scan_file(Arc::clone(entry))
                .await
                .expect("prepare");
            bytes.push(prepared.metadata_bytes());
        }
        let (first_bytes, large_bytes) = (bytes[0], bytes[1]);
        assert_eq!(
            provider.manifest().superfiles[0].n_docs,
            1,
            "the small file is first"
        );
        assert_eq!(bytes[1], bytes[2], "the large files weigh the same");
        assert!(
            large_bytes > 2 * first_bytes,
            "a large file weighs more than the first twice over"
        );
        for (share, planned) in [
            (2 * first_bytes + 1, 2),
            (first_bytes + large_bytes + 1, BUDGET_TEST_FILES),
            (first_bytes, 1),
        ] {
            let budget = share * BUDGET_PER_PLANNING_SHARE;
            let (_cache_dir, _cache, table) =
                opened_charged_to(options(), HeapBudget::with_budget(Some(budget)));
            let plain = format!("SELECT title FROM {TABLE_NAME}");
            let (provider, _ctx, got) = titles_of(&table, &plain).await;
            assert_eq!(got, titles, "share {share}");
            assert_eq!(
                provider.prepared_scan_files.files.len(),
                planned,
                "share {share}"
            );
        }
    }

    /// The scan's own opens, from every partition together, run at most `superfiles_in_flight`
    /// at once, as planning's do.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_scans_own_opens_run_at_most_superfiles_in_flight_at_once() {
        // Three cold files with no open bytes inline in the manifest, so each open reads its file;
        // every read is slowed so opens started together overlap.
        //  - one open in flight: the three opens, started together, read one file at a time;
        //  - three in flight: they overlap.
        // This test pins the cap shared by the partitions a scan opens files from.
        let (_storage_dir, _measure_dir, _measure_cache, _measured, storage) =
            table_charged_to(HeapBudget::with_budget(None));
        for (in_flight, overlap) in [(1, false), (BUDGET_TEST_FILES, true)] {
            let slow = SlowStorage::wrap(Arc::clone(&storage), SCAN_OPEN_READ_DELAY);
            let options = default_supertable_options()
                .with_storage(Arc::clone(&slow) as Arc<dyn StorageProvider>)
                .with_superfiles_in_flight(in_flight);
            let (_cache_dir, _cache, table) =
                opened_charged_to(options, HeapBudget::with_budget(None));
            let provider = provider_of(&table);
            let files: HashMap<ObjPath, Arc<SuperfileEntry>> = provider
                .manifest()
                .superfiles
                .iter()
                .map(|entry| {
                    let mut offsets = entry.subsection_offsets.clone().expect("sized");
                    offsets.open_blob.clear();
                    let entry = SuperfileEntry {
                        subsection_offsets: Some(offsets),
                        ..entry.as_ref().clone()
                    };
                    (ObjPath::from(entry.storage_path()), Arc::new(entry))
                })
                .collect();
            let paths: Vec<ObjPath> = files.keys().cloned().collect();
            let opens = Arc::new(provider.deferred_opens(files));
            try_join_all(paths.into_iter().map(|path| Arc::clone(&opens).open(path)))
                .await
                .expect("open");
            assert!(
                slow.reads_of(SUPERFILE_PATH_FRAGMENT) > 0,
                "the opens read their files"
            );
            assert_eq!(
                slow.max_objects_in_flight_of(SUPERFILE_PATH_FRAGMENT) > 1,
                overlap,
                "{in_flight} in flight"
            );
        }
    }

    /// The negation tests' rows, `(title, tag)`: titles holding `error`,
    /// `cache`, both or neither, and NULLs in both columns, so a negated tag
    /// meets NULL tags.
    const NEGATION_ROWS: [(Option<&str>, Option<&str>); 8] = [
        (Some("error cache miss"), Some("x")),
        (Some("error timeout"), Some("x")),
        (Some("error timeout again"), None),
        (Some("cache warm"), Some("y")),
        (None, Some("x")),
        (Some("error late"), Some("y")),
        (Some("ok"), None),
        (Some("error cache cold"), None),
    ];

    /// A table of [`NEGATION_ROWS`], `title` and `tag` full-text indexed, written
    /// as two files.
    fn negation_table(dir: &TempDir) -> Supertable {
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let schema = Arc::new(Schema::new(vec![
            Field::new("title", DataType::LargeUtf8, true),
            Field::new("tag", DataType::LargeUtf8, true),
        ]));
        let options = SupertableOptions::new(
            Arc::clone(&schema),
            vec![FtsConfig::new("title"), FtsConfig::new("tag")],
            vec![],
        )
        .expect("options")
        .with_storage(storage);
        let st = Supertable::create(options).expect("create");
        for half in NEGATION_ROWS.chunks(NEGATION_ROWS.len() / 2) {
            let batch = RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(LargeStringArray::from(
                        half.iter().map(|(title, _)| *title).collect::<Vec<_>>(),
                    )),
                    Arc::new(LargeStringArray::from(
                        half.iter().map(|(_, tag)| *tag).collect::<Vec<_>>(),
                    )),
                ],
            )
            .expect("batch");
            let mut w = st.writer().expect("writer");
            w.append(&batch).expect("append");
            w.commit().expect("commit");
        }
        st
    }

    /// The one count `sql` answers, and whether its plan keeps a `FilterExec`.
    fn count_and_filtered(reader: &SupertableReader, sql: &str) -> (i64, bool) {
        let count = answer_count(reader, sql);
        let plan = reader
            .query_sql(&format!("EXPLAIN {sql}"))
            .expect("explain");
        let filtered = plan.iter().any(|batch| {
            let lines = batch.column(1).as_string::<i32>();
            (0..lines.len()).any(|i| lines.value(i).contains("FilterExec"))
        });
        (count, filtered)
    }

    #[test]
    fn a_negated_text_match_on_the_matched_column_is_answered_from_the_postings() {
        // `error` and not `cache` on one column, over two files, before and
        // after a delete.
        //  - the count is the rows holding one and not the other;
        //  - the scan answers it whole: no `FilterExec` above it.
        // This test pins the negation as a postings difference.
        let dir = TempDir::new().expect("tempdir");
        let st = negation_table(&dir);
        let sql = "SELECT count(*) FROM supertable \
                   WHERE text_match(title, 'error') AND NOT text_match(title, 'cache')";
        let expected = |rows: &[(Option<&str>, Option<&str>)]| {
            rows.iter()
                .filter(|(title, _)| {
                    title.is_some_and(|t| t.contains("error") && !t.contains("cache"))
                })
                .count() as i64
        };
        assert_eq!(
            count_and_filtered(&st.reader().expect("reader"), sql),
            (expected(&NEGATION_ROWS), false)
        );
        st.delete(col("title").eq(lit("error late")))
            .expect("delete");
        let kept: Vec<_> = NEGATION_ROWS
            .into_iter()
            .filter(|(title, _)| *title != Some("error late"))
            .collect();
        assert_eq!(
            count_and_filtered(&st.reader().expect("reader"), sql),
            (expected(&kept), false)
        );
    }

    /// `sql`'s physical plan.
    fn plan_of(reader: &SupertableReader, sql: &str) -> Arc<dyn ExecutionPlan> {
        let ctx = reader.sql_session_context().expect("context");
        query_runtime()
            .block_on(async { ctx.sql(sql).await?.create_physical_plan().await })
            .expect("plan")
    }

    /// The row estimate DataFusion plans `sql` with, read off its physical plan's root.
    fn planned_rows(reader: &SupertableReader, sql: &str) -> Precision<usize> {
        statistics_of(plan_of(reader, sql).as_ref()).num_rows
    }

    /// The scan in `plan`, a single-table query's: the leaf its one-input nodes lead down to.
    fn leaf_of(plan: &Arc<dyn ExecutionPlan>) -> Arc<dyn ExecutionPlan> {
        let mut plan = Arc::clone(plan);
        loop {
            let input = match plan.children().as_slice() {
                [input] => Arc::clone(input),
                _ => return plan,
            };
            plan = input;
        }
    }

    /// The statistics of the scan in `plan` (see [`leaf_of`]).
    fn leaf_statistics(plan: Arc<dyn ExecutionPlan>) -> Arc<Statistics> {
        statistics_of(leaf_of(&plan).as_ref())
    }

    /// The statistics the scan in `plan` reports for its column `name`: the scan's own, which
    /// cover only the columns it projects.
    fn scan_column(plan: &Arc<dyn ExecutionPlan>, name: &str) -> ColumnStatistics {
        let scan = leaf_of(plan);
        let index = scan.schema().index_of(name).expect("projected column");
        statistics_of(scan.as_ref()).column_statistics[index].clone()
    }

    /// [`plan_of`], with the inputs `query_sql` reads before planning read first: among them
    /// the term index's frequency of each `keyword` value filtered on, without which an
    /// equality on a column of many values is answered from its postings, narrowing the scan.
    fn prepared_plan_of(reader: &SupertableReader, sql: &str) -> Arc<dyn ExecutionPlan> {
        let ctx = reader.sql_session_context().expect("context");
        query_runtime().block_on(async {
            let df = ctx.sql(sql).await.expect("sql");
            prepare_aggregate_inputs(df.logical_plan(), &ctx.state())
                .await
                .expect("prepare");
            df.create_physical_plan().await.expect("plan")
        })
    }

    /// The count `sql` answers.
    fn answer_count(reader: &SupertableReader, sql: &str) -> i64 {
        reader.query_sql(sql).expect("count")[0]
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .expect("count")
            .value(0)
    }

    /// The statistics of the scan under `sql` (see [`leaf_statistics`]).
    fn scan_statistics(reader: &SupertableReader, sql: &str) -> Arc<Statistics> {
        leaf_statistics(plan_of(reader, sql))
    }

    /// The row estimate of the scan under `sql` (see [`leaf_statistics`]), from within a runtime.
    async fn scanned_rows(table: &Supertable, sql: &str) -> Precision<usize> {
        let ctx = table
            .reader()
            .expect("reader")
            .sql_session_context()
            .expect("context");
        let plan = ctx
            .sql(sql)
            .await
            .expect("sql")
            .create_physical_plan()
            .await
            .expect("plan");
        leaf_statistics(plan).num_rows
    }

    /// The statistics DataFusion computes for `plan`, over all its partitions.
    fn statistics_of(plan: &dyn ExecutionPlan) -> Arc<Statistics> {
        StatisticsContext::new()
            .compute(plan, &StatisticsArgs::new())
            .expect("statistics")
    }

    /// The rows the filter in `plan` is estimated to keep.
    fn filtered_rows(plan: &Arc<dyn ExecutionPlan>) -> Precision<usize> {
        statistics_of(first_of::<FilterExec>(plan).expect("a FilterExec")).num_rows
    }

    /// The first node of `plan` that is a `T`, searched depth first.
    fn first_of<T: ExecutionPlan>(plan: &Arc<dyn ExecutionPlan>) -> Option<&T> {
        plan.downcast_ref::<T>()
            .or_else(|| plan.children().into_iter().find_map(first_of::<T>))
    }

    #[test]
    fn a_text_filtered_scan_estimates_the_rows_the_index_keeps() {
        // A scan the index narrows tells the planner the rows it hands on, its
        // candidates less the deleted ones, not the table's rows; one under a
        // filter the index cannot narrow hands on every live row; an unfiltered
        // scan's count stays exact, so `COUNT(*)` still folds.
        let dir = TempDir::new().expect("tempdir");
        let st = negation_table(&dir);
        let filtered = "SELECT title FROM supertable WHERE text_match(title, 'error')";
        let unnarrowed = "SELECT title FROM supertable WHERE length(title) > 3";
        let whole = "SELECT title FROM supertable";
        let holding = |rows: &[(Option<&str>, Option<&str>)]| {
            rows.iter()
                .filter(|(title, _)| title.is_some_and(|t| t.contains("error")))
                .count()
        };
        let reader = st.reader().expect("reader");
        assert_eq!(
            planned_rows(&reader, filtered),
            Precision::Inexact(holding(&NEGATION_ROWS))
        );
        assert_eq!(
            planned_rows(&reader, whole),
            Precision::Exact(NEGATION_ROWS.len())
        );
        // Column counts are capped at the rows handed on: `_id`, distinct per row, counts exactly
        // those rows, not the table's.
        let ids = "SELECT _id FROM supertable WHERE text_match(title, 'error')";
        let scan = scan_statistics(&reader, ids);
        assert_eq!(scan.num_rows, Precision::Inexact(holding(&NEGATION_ROWS)));
        let within_rows = |count: &Precision<usize>| count.get_value() <= scan.num_rows.get_value();
        assert!(
            scan.column_statistics.iter().all(
                |column| within_rows(&column.distinct_count) && within_rows(&column.null_count)
            ),
            "{scan:?}"
        );
        assert!(
            scan.column_statistics
                .iter()
                .any(|column| column.distinct_count == scan.num_rows),
            "{scan:?}"
        );
        // `late` keeps one row, fewer than the table's three NULL tags: the tag's null count is
        // capped at that row.
        let tags = "SELECT _id, tag FROM supertable WHERE text_match(title, 'late')";
        let scan = scan_statistics(&reader, tags);
        assert_eq!(scan.num_rows, Precision::Inexact(1));
        assert!(
            scan.column_statistics
                .iter()
                .all(|column| column.null_count.get_value() <= Some(&1)),
            "{scan:?}"
        );
        assert!(
            scan.column_statistics
                .iter()
                .any(|column| column.null_count == scan.num_rows),
            "{scan:?}"
        );
        st.delete(col("title").eq(lit("error late")))
            .expect("delete");
        let kept: Vec<_> = NEGATION_ROWS
            .into_iter()
            .filter(|(title, _)| *title != Some("error late"))
            .collect();
        let reader = st.reader().expect("reader");
        assert_eq!(
            planned_rows(&reader, filtered),
            Precision::Inexact(holding(&kept))
        );
        // Read off the scan: the filter above it cuts its own guess from this.
        assert_eq!(
            scan_statistics(&reader, unnarrowed).num_rows,
            Precision::Inexact(kept.len())
        );
        assert_eq!(planned_rows(&reader, whole), Precision::Exact(kept.len()));
    }

    /// A scan counts the files it opens itself from the manifest, less their deleted rows.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_scan_counts_the_rows_of_the_files_it_opens() {
        // Three one-row files and no planning share: planning opens the first file and leaves the
        // other two to the scan. The filter is one the index cannot narrow, so the estimate is
        // every live row.
        let budget = HeapBudget::with_budget(Some(NO_PLANNING_SHARE_BUDGET));
        let (_storage, _cache_dir, _cache, table, _) = table_charged_to(budget);
        budget.set_short_of_memory(false);
        let sql = format!("SELECT title FROM {TABLE_NAME} WHERE length(title) > 3");
        assert_eq!(
            scanned_rows(&table, &sql).await,
            Precision::Inexact(BUDGET_TEST_FILES)
        );
        table
            .delete(col("title").eq(lit("file 2")))
            .expect("delete");
        assert_eq!(
            scanned_rows(&table, &sql).await,
            Precision::Inexact(BUDGET_TEST_FILES - 1)
        );
    }

    #[test]
    fn a_top_k_scan_and_a_scan_of_given_rows_estimate_the_rows_they_read() {
        // 4 files of 100 rows, `seq` range-indexed, scanned with no filter:
        //  - a top-k of 10 on `seq` reads the rows up to its cutoff, all in the first file: at
        //    least the 10 and fewer than that file's 100;
        //  - a scan handed rows 0 and 1 of the first file reads those 2.
        // Each scan is built straight from the provider, as the planner's rules hand it the hint
        // or the rows: run through SQL, a small table's top-k is answered before the scan. No
        // column is read, so the top-k's rows go to the Parquet scan, not the exec that takes a
        // few rows at once (whose count is exact).
        let dir = TempDir::new().expect("tempdir");
        let st = seq_table_ranged(&dir, 4, 100, &["seq".to_string()]);
        let provider = provider_of(&st);
        let rt = query_runtime();
        let estimate = |provider: &SupertableProvider| -> Precision<usize> {
            let ctx = SessionContext::new();
            let plan = rt
                .block_on(provider.scan(&ctx.state(), Some(&[]), &[], None))
                .expect("scan");
            leaf_statistics(plan).num_rows
        };
        let top_k = provider.with_top_k(TopKHint {
            column: "seq".to_string(),
            descending: false,
            k: 10,
            ties: false,
            ties_by_id: false,
            walk: None,
            nulls_first: false,
        });
        let rows = estimate(&top_k);
        assert!(
            matches!(rows, Precision::Inexact(n) if (10..100).contains(&n)),
            "{rows:?}"
        );
        let first = Arc::clone(&provider.manifest().superfiles[0]);
        let given = provider.reading_rows(first, Arc::new(RoaringBitmap::from_iter([0, 1])));
        assert_eq!(estimate(&given), Precision::Inexact(2));
    }

    #[test]
    fn a_join_builds_on_the_side_its_text_match_narrows() {
        // The text-matched side is written second, so only its estimate can make
        // DataFusion build on it: the side it builds on is its join's left child.
        let dir = TempDir::new().expect("tempdir");
        let st = negation_table(&dir);
        let reader = st.reader().expect("reader");
        let sql = "SELECT count(*) FROM supertable b JOIN supertable a ON b.title = a.title \
                   WHERE text_match(a.title, 'error')";
        let plan = plan_of(&reader, sql);
        let join = first_of::<HashJoinExec>(&plan).expect("a hash join");
        let built = statistics_of(join.left().as_ref()).num_rows;
        let narrowed = NEGATION_ROWS
            .iter()
            .filter(|(title, _)| title.is_some_and(|t| t.contains("error")))
            .count();
        assert_eq!(built, Precision::Inexact(narrowed));
        // The answer is the plain join's: each matched title pairs with its copies.
        assert_eq!(answer_count(&reader, sql), narrowed as i64);
    }

    #[test]
    fn a_negated_text_match_on_another_column_is_checked_row_by_row() {
        // `error` in the title and not `x` in the tag, where some tags are
        // NULL.
        //  - a NULL tag makes the negation NULL, so its row is not counted;
        //  - the negation stays a `FilterExec`: no conjunct proves the tag
        //    non-NULL.
        // This test pins that a negation is exact only on a column its partner
        // proves holds a value.
        let dir = TempDir::new().expect("tempdir");
        let st = negation_table(&dir);
        let expected = NEGATION_ROWS
            .iter()
            .filter(|(title, tag)| {
                title.is_some_and(|t| t.contains("error")) && tag.is_some_and(|t| t != "x")
            })
            .count() as i64;
        assert_eq!(
            count_and_filtered(
                &st.reader().expect("reader"),
                "SELECT count(*) FROM supertable \
                 WHERE text_match(title, 'error') AND NOT text_match(tag, 'x')"
            ),
            (expected, true)
        );
    }

    /// Rows in the overlap test's file: enough distinct words that its index, and the page index
    /// before it, lie past the tail of the file a manifest entry carries.
    const OVERLAP_TEST_ROWS: usize = 20_000;

    /// A cold scan that the exact conjuncts select alone reads each file's postings while its
    /// page index loads.
    #[test]
    fn an_exact_selection_reads_postings_beside_the_page_index() {
        // One file whose manifest entry carries its open batch, so opening it reads nothing, and
        // whose page index and postings lie before the file's tail the batch holds; a cold handle
        // over storage whose every read is slowed; a count of a `text_match` the dictionary
        // answers exactly.
        //  - the file's page index and its postings are read at once;
        //  - the rows are the matching ones.
        // This test pins the overlap: without it the postings wait for the page index. (A count
        // reads no column and so no page index: see the count test below.)
        let storage_dir = TempDir::new().expect("tempdir");
        let storage = alpha_beta_storage(&storage_dir, default_supertable_options);
        let slow = SlowStorage::wrap(Arc::clone(&storage), SCAN_OPEN_READ_DELAY);
        let table = Supertable::open(
            default_supertable_options()
                .with_storage(Arc::clone(&slow) as Arc<dyn StorageProvider>),
        )
        .expect("open");
        let batches = table
            .reader()
            .expect("reader")
            .query_sql("SELECT title FROM supertable WHERE text_match(title, 'beta')")
            .expect("sql");
        let rows: usize = batches.iter().map(RecordBatch::num_rows).sum();
        assert_eq!(rows, OVERLAP_TEST_ROWS / 2);
        // The file's page index and the term's postings (the manifest carries its open batch)
        // are in flight together, before the scan reads the column.
        assert_eq!(
            slow.max_reads_in_flight_of(SUPERFILE_PATH_FRAGMENT),
            2,
            "the page index and the postings are read at once"
        );
    }

    /// One file of OVERLAP_TEST_ROWS titles in `dir`, `beta w<row>` on even rows and `alpha
    /// w<row>` on odd ones, written with `options`; the storage it is in.
    fn alpha_beta_storage(
        dir: &TempDir,
        options: fn() -> SupertableOptions,
    ) -> Arc<dyn StorageProvider> {
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let table =
            Supertable::create(options().with_storage(Arc::clone(&storage))).expect("create");
        let mut writer = table.writer().expect("writer");
        let titles: Vec<String> = (0..OVERLAP_TEST_ROWS)
            .map(|row| match row % 2 {
                0 => format!("beta w{row}"),
                _ => format!("alpha w{row}"),
            })
            .collect();
        let titles: Vec<&str> = titles.iter().map(String::as_str).collect();
        writer.append(&build_title_batch(&titles)).expect("append");
        writer.commit().expect("commit");
        storage
    }

    /// Files in the term-index count tests' table, one commit each.
    const INDEX_COUNT_FILES: usize = 3;

    /// Titles in each of those files: as many as the overlap test's, so a file's index lies past
    /// the tail its manifest entry carries, and a count that reads postings reads the file.
    const INDEX_COUNT_ROWS: usize = OVERLAP_TEST_ROWS;

    /// Rows of the term-index count tests' files holding `beta`: one in two.
    const INDEX_COUNT_BETA_EVERY: usize = 2;

    /// Rows of those files holding `gamma` too, right after `beta`: one in four.
    const INDEX_COUNT_GAMMA_EVERY: usize = 4;

    /// `beta` rows in `files` of the term-index count tests' files.
    fn index_count_betas(files: usize) -> i64 {
        (files * INDEX_COUNT_ROWS / INDEX_COUNT_BETA_EVERY) as i64
    }

    /// `beta gamma` rows in `files` of the term-index count tests' files.
    fn index_count_beta_gammas(files: usize) -> i64 {
        (files * INDEX_COUNT_ROWS / INDEX_COUNT_GAMMA_EVERY) as i64
    }

    /// Append the term-index count tests' file `file` through `table`, in a commit of its own:
    /// INDEX_COUNT_ROWS titles, `beta gamma f<file> w<row>` on every INDEX_COUNT_GAMMA_EVERY-th
    /// row, `beta f<file> w<row>` on the other INDEX_COUNT_BETA_EVERY-th rows, `alpha
    /// f<file> w<row>` on the rest.
    fn append_index_count_file(table: &Supertable, file: usize) {
        let titles: Vec<String> = (0..INDEX_COUNT_ROWS)
            .map(|row| {
                if row % INDEX_COUNT_GAMMA_EVERY == 0 {
                    format!("beta gamma f{file} w{row}")
                } else if row % INDEX_COUNT_BETA_EVERY == 0 {
                    format!("beta f{file} w{row}")
                } else {
                    format!("alpha f{file} w{row}")
                }
            })
            .collect();
        let titles: Vec<&str> = titles.iter().map(String::as_str).collect();
        let mut writer = table.writer().expect("writer");
        writer.append(&build_title_batch(&titles)).expect("append");
        writer.commit().expect("commit");
    }

    /// INDEX_COUNT_FILES files of [`append_index_count_file`] titles in `dir`, with positions
    /// and a term index listing every one of them; the storage they are in.
    fn index_count_storage(dir: &TempDir) -> Arc<dyn StorageProvider> {
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let table =
            Supertable::create(positioned_title_options().with_storage(Arc::clone(&storage)))
                .expect("create");
        for file in 0..INDEX_COUNT_FILES {
            append_index_count_file(&table, file);
        }
        storage
    }

    /// The count `sql` answers over a fresh handle on `storage`, and how many reads of its
    /// superfiles that took.
    fn count_and_file_reads(storage: &Arc<dyn StorageProvider>, sql: &str) -> (i64, usize) {
        let slow = SlowStorage::wrap(Arc::clone(storage), Duration::ZERO);
        let table = Supertable::open(
            positioned_title_options().with_storage(Arc::clone(&slow) as Arc<dyn StorageProvider>),
        )
        .expect("open");
        let reader = table.reader().expect("reader");
        let before = slow.reads_of(SUPERFILE_PATH_FRAGMENT);
        let count = reader.query_sql(sql).expect("sql")[0]
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .expect("count")
            .value(0);
        (count, slow.reads_of(SUPERFILE_PATH_FRAGMENT) - before)
    }

    /// A count of one whole term over files the term index lists, none with deleted rows, is the
    /// sum of the term's counts the index records, and reads no file.
    #[test]
    fn a_single_term_count_reads_no_file_where_the_term_index_counts_it() {
        // INDEX_COUNT_FILES files, every one listed by the term index, no deletes:
        //  - `count(*)` of `beta` reads no superfile, and is every `beta` row, as a scan that
        //    reads the rows counts them;
        //  - so is `count(*)` of `gamma`, and of a word no row holds, which is 0.
        // This test pins the count from the index's frequencies: without it each file is opened
        // and its postings read.
        let storage_dir = TempDir::new().expect("tempdir");
        let storage = index_count_storage(&storage_dir);
        for (word, expected) in [
            ("beta", index_count_betas(INDEX_COUNT_FILES)),
            ("gamma", index_count_beta_gammas(INDEX_COUNT_FILES)),
            ("zeta", 0),
        ] {
            let sql = format!("SELECT count(*) FROM supertable WHERE text_match(title, '{word}')");
            let (count, reads) = count_and_file_reads(&storage, &sql);
            assert_eq!(count, expected, "{sql}");
            assert_eq!(reads, 0, "{sql}: no superfile is read");
            // A case-sensitive `LIKE` is no term the index answers: the scan reads the rows.
            let scanned = format!("SELECT count(*) FROM supertable WHERE title LIKE '%{word} %'");
            let (oracle, oracle_reads) = count_and_file_reads(&storage, &scanned);
            assert_eq!(count, oracle, "{sql}: the scan's count");
            if oracle > 0 {
                assert!(oracle_reads > 0, "{scanned}: the scan reads the files");
            }
        }
    }

    /// A count the term index's frequencies do not sum to is read from the files, and right.
    #[test]
    fn a_count_the_term_index_cannot_sum_reads_the_files() {
        // The same files:
        //  - a phrase, `beta` and not `gamma`, `beta` and `gamma`, and `beta` or `gamma` each
        //    read superfiles, and count their rows;
        //  - `beta` once a `beta` row of one file is deleted reads superfiles and counts the live
        //    rows only;
        //  - `beta` once a file the term index does not list is appended reads superfiles and
        //    counts that file's rows too.
        // This test pins the shortcut's conditions: a phrase, a negation, several terms, deleted
        // rows or a file the index does not list each fall back to the files.
        let storage_dir = TempDir::new().expect("tempdir");
        let storage = index_count_storage(&storage_dir);
        let betas = index_count_betas(INDEX_COUNT_FILES);
        let beta_gammas = index_count_beta_gammas(INDEX_COUNT_FILES);
        for (filter, expected) in [
            ("text_match(title, '\"beta gamma\"')", beta_gammas),
            (
                "text_match(title, 'beta') AND NOT text_match(title, 'gamma')",
                betas - beta_gammas,
            ),
            ("text_match(title, 'beta gamma', 'and')", beta_gammas),
            ("text_match(title, 'beta gamma')", betas),
        ] {
            let sql = format!("SELECT count(*) FROM supertable WHERE {filter}");
            let (count, reads) = count_and_file_reads(&storage, &sql);
            assert_eq!(count, expected, "{sql}");
            assert!(reads > 0, "{sql}: the files are read");
        }

        let sql = "SELECT count(*) FROM supertable WHERE text_match(title, 'beta')";
        {
            let table =
                Supertable::open(positioned_title_options().with_storage(Arc::clone(&storage)))
                    .expect("open");
            table
                .delete(col("title").eq(lit("beta f1 w2")))
                .expect("delete");
        }
        let (count, reads) = count_and_file_reads(&storage, sql);
        assert_eq!(count, betas - 1, "the deleted row is not counted");
        assert!(reads > 0, "with a deleted row, the files are read");

        // A fresh table with no deleted row, so only the unlisted file is in the way.
        let unlisted_dir = TempDir::new().expect("tempdir");
        let unlisted = index_count_storage(&unlisted_dir);
        {
            let peer = Supertable::open(
                positioned_title_options()
                    .with_storage(Arc::clone(&unlisted))
                    .with_term_index(false),
            )
            .expect("open");
            append_index_count_file(&peer, INDEX_COUNT_FILES);
        }
        let table =
            Supertable::open(positioned_title_options().with_storage(Arc::clone(&unlisted)))
                .expect("open");
        assert!(
            !table
                .reader()
                .expect("reader")
                .manifest()
                .term_index_complete(),
            "the appended file is not listed"
        );
        let (count, reads) = count_and_file_reads(&unlisted, sql);
        assert_eq!(
            count,
            index_count_betas(INDEX_COUNT_FILES + 1),
            "the unlisted file's rows are counted"
        );
        assert!(
            reads > 0,
            "with a file the index does not list, the files are read"
        );
    }

    /// The test table's options with `title` recording positions, so a phrase reads them.
    fn positioned_title_options() -> SupertableOptions {
        title_supertable_options(FtsConfig::new("title").positions(true))
    }

    /// A table over a local directory keeps no ranges: the page cache already keeps its reads.
    #[test]
    fn a_table_over_a_local_directory_keeps_no_ranges() {
        // One file of alpha/beta titles; a handle over storage that reports the local paths of
        // its files, as a local directory does, and logs its reads; a count of two words, which
        // the term index's counts do not answer, asked twice:
        //  - the second asking reads the file's postings again.
        // This test pins that only readers over an object store keep their ranges.
        let storage_dir = TempDir::new().expect("tempdir");
        let storage = alpha_beta_storage(&storage_dir, default_supertable_options);
        let slow = SlowStorage::wrap_local(Arc::clone(&storage), Duration::ZERO);
        let table = Supertable::open(
            default_supertable_options()
                .with_storage(Arc::clone(&slow) as Arc<dyn StorageProvider>),
        )
        .expect("open");
        let reader = table.reader().expect("reader");
        let sql = "SELECT count(*) FROM supertable WHERE text_match(title, 'beta w2', 'and')";
        reader.query_sql(sql).expect("sql");
        let read_before = slow.reads_of(SUPERFILE_PATH_FRAGMENT);
        reader.query_sql(sql).expect("sql");
        assert!(
            slow.reads_of(SUPERFILE_PATH_FRAGMENT) > read_before,
            "asked again over a local directory, the count reads its postings again"
        );
    }

    /// A query asked again on a table over storage with no disk cache reads none of the postings
    /// or positions it read the first time.
    #[test]
    fn a_repeated_query_reads_no_postings_or_positions_again() {
        // One file of alpha/beta titles with positions; a handle over storage that logs its reads;
        // each query asked twice:
        //  - a count of one word, a count of two words, a phrase count and a ranked search;
        //  - the second asking reads nothing of the file and answers the same.
        // This test pins the kept ranges: without them each asking fetches every term's postings
        // (and a phrase's positions) again.
        let storage_dir = TempDir::new().expect("tempdir");
        let storage = alpha_beta_storage(&storage_dir, positioned_title_options);
        let slow = SlowStorage::wrap(Arc::clone(&storage), Duration::ZERO);
        let table = Supertable::open(
            positioned_title_options().with_storage(Arc::clone(&slow) as Arc<dyn StorageProvider>),
        )
        .expect("open");
        let reader = table.reader().expect("reader");
        let answer = |sql: &str| -> String {
            let batches = reader.query_sql(sql).expect("sql");
            pretty_format_batches(&batches).expect("format").to_string()
        };
        for sql in [
            "SELECT count(*) FROM supertable WHERE text_match(title, 'beta')",
            "SELECT count(*) FROM supertable WHERE text_match(title, 'beta w2', 'and')",
            "SELECT count(*) FROM supertable WHERE text_match(title, '\"beta w4\"')",
            "SELECT title, score FROM bm25_search('title', 'alpha', 10) ORDER BY score DESC, title",
        ] {
            let first = answer(sql);
            let read_before = slow.reads_of(SUPERFILE_PATH_FRAGMENT);
            assert_eq!(answer(sql), first, "{sql}: the same answer");
            assert_eq!(
                slow.reads_of(SUPERFILE_PATH_FRAGMENT),
                read_before,
                "{sql}: asked again, it reads nothing of the file"
            );
        }
    }

    /// A count every conjunct of which the index answers reads each file's postings and nothing
    /// else: no page index, no Parquet scan.
    /// Files in the covered-range test's table, and rows in each.
    const COVERED_RANGE_FILES: i64 = 3;
    const COVERED_RANGE_ROWS: i64 = 40;

    /// A count of a text match within a range is right whether the range holds every row of a
    /// file or not, a NULL and a deleted row included.
    #[test]
    fn a_counted_range_beside_a_text_match_holds_its_rows_where_statistics_answer_it() {
        // COVERED_RANGE_FILES files of COVERED_RANGE_ROWS rows, `seq` (range indexed, nullable)
        // running on across files, `beta` in every other row; the last file's first `beta` row
        // has a NULL `seq`, and one `beta` row is deleted.
        //  - `count(*)` of `beta` with `seq` from 0, 1, the second file's first value and the
        //    one after it, to the last value, equals the same count with the range checked row
        //    by row: from 0 every file's statistics hold all its rows but the one with a NULL;
        //    the later starts cut the first and then the second file.
        // This test pins the answers where the statistics give them and where the index does.
        let storage_dir = TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(storage_dir.path()).expect("provider"));
        let schema = Arc::new(Schema::new(vec![
            Field::new("seq", DataType::Int64, true),
            Field::new("title", DataType::LargeUtf8, false),
        ]));
        let options = |storage: Arc<dyn StorageProvider>| {
            SupertableOptions::new(Arc::clone(&schema), vec![FtsConfig::new("title")], vec![])
                .expect("options")
                .with_storage(storage)
                .with_range_indexes(&["seq".to_string()])
        };
        {
            let table = Supertable::create(options(Arc::clone(&storage))).expect("create");
            for file in 0..COVERED_RANGE_FILES {
                let rows = file * COVERED_RANGE_ROWS..(file + 1) * COVERED_RANGE_ROWS;
                let seq: Vec<Option<i64>> = rows
                    .clone()
                    .map(|row| {
                        (file != COVERED_RANGE_FILES - 1 || row % COVERED_RANGE_ROWS != 0)
                            .then_some(row)
                    })
                    .collect();
                let titles: Vec<String> = rows
                    .map(|row| match row % 2 {
                        0 => format!("beta w{row}"),
                        _ => format!("alpha w{row}"),
                    })
                    .collect();
                let batch = RecordBatch::try_new(
                    Arc::clone(&schema),
                    vec![
                        Arc::new(Int64Array::from(seq)),
                        Arc::new(LargeStringArray::from(
                            titles.iter().map(String::as_str).collect::<Vec<_>>(),
                        )),
                    ],
                )
                .expect("batch");
                let mut writer = table.writer().expect("writer");
                writer.append(&batch).expect("append");
                writer.commit().expect("commit");
            }
            table
                .delete(col("title").eq(lit("beta w2")))
                .expect("delete");
        }
        let last = COVERED_RANGE_FILES * COVERED_RANGE_ROWS - 1;
        let table = Supertable::open(options(Arc::clone(&storage))).expect("open");
        let reader = table.reader().expect("reader");
        let count = |sql: &str| -> i64 {
            reader.query_sql(sql).expect("sql")[0]
                .column(0)
                .as_any()
                .downcast_ref::<Int64Array>()
                .expect("count")
                .value(0)
        };
        for lo in [0, 1, COVERED_RANGE_ROWS, COVERED_RANGE_ROWS + 1] {
            let sql = format!(
                "SELECT count(*) FROM supertable WHERE text_match(title, 'beta') \
                 AND seq BETWEEN {lo} AND {last}"
            );
            let oracle = count(&format!(
                "SELECT count(*) FROM supertable WHERE text_match(title, 'beta') \
                 AND seq + 0 BETWEEN {lo} AND {last}"
            ));
            assert_eq!(count(&sql), oracle, "{sql}");
        }
    }

    #[test]
    fn an_exact_count_reads_only_the_postings() {
        // EXACT_IN_FLIGHT_FILES files whose manifest entries carry their open batches, one row
        // in two holding `beta`, and a few of those deleted; a cold handle over storage whose
        // every read is slowed.
        //  - `count(*) ... WHERE text_match(title, 'beta')` is the live matching rows;
        //  - each file is read once, for the term's postings, all at once;
        //  - the plan has no Parquet scan.
        // This test pins the count from the index: without it each file reads its page index too.
        let storage_dir = TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(storage_dir.path()).expect("provider"));
        {
            let table =
                Supertable::create(default_supertable_options().with_storage(Arc::clone(&storage)))
                    .expect("create");
            let mut writer = table.writer().expect("writer");
            for file in 0..EXACT_IN_FLIGHT_FILES {
                let titles: Vec<String> = (0..OVERLAP_TEST_ROWS)
                    .map(|row| match row % 2 {
                        0 => format!("beta f{file} w{row}"),
                        _ => format!("alpha f{file} w{row}"),
                    })
                    .collect();
                let titles: Vec<&str> = titles.iter().map(String::as_str).collect();
                writer.append(&build_title_batch(&titles)).expect("append");
                writer.commit().expect("commit");
            }
            drop(writer);
            table
                .delete(col("title").eq(lit("beta f0 w0")))
                .expect("delete");
        }
        let slow = SlowStorage::wrap(Arc::clone(&storage), SCAN_OPEN_READ_DELAY);
        let table = Supertable::open(
            default_supertable_options()
                .with_storage(Arc::clone(&slow) as Arc<dyn StorageProvider>),
        )
        .expect("open");
        let reader = table.reader().expect("reader");
        let sql = "SELECT count(*) FROM supertable WHERE text_match(title, 'beta')";
        let batches = reader.query_sql(sql).expect("sql");
        let count = batches[0]
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .expect("count")
            .value(0);
        assert_eq!(
            count as usize,
            EXACT_IN_FLIGHT_FILES * OVERLAP_TEST_ROWS / 2 - 1
        );
        assert_eq!(
            slow.reads_of(SUPERFILE_PATH_FRAGMENT),
            EXACT_IN_FLIGHT_FILES
        );
        assert_eq!(
            slow.max_reads_in_flight_of(SUPERFILE_PATH_FRAGMENT),
            EXACT_IN_FLIGHT_FILES,
            "every file's postings are read at once"
        );
        let plan = reader
            .query_sql(&format!("EXPLAIN {sql}"))
            .expect("explain");
        let text = pretty_format_batches(&plan).expect("format").to_string();
        assert!(!text.contains("DataSourceExec"), "{text}");
        // The count is the selection's exact row count, answered with no batch read.
        assert!(text.contains("PlaceholderRowExec"), "{text}");
        // A constant per row reads the same rows, a batch at a time.
        let ones = reader
            .query_sql("SELECT 1 FROM supertable WHERE text_match(title, 'beta')")
            .expect("sql");
        assert_eq!(
            ones.iter().map(RecordBatch::num_rows).sum::<usize>(),
            count as usize
        );
    }

    /// Rows of the file in the text-check test where a dense negated term's postings outweigh
    /// a candidate's page of text.
    const TEXT_CHECK_ROWS: usize = 100_000;
    /// The text-check file's needle row.
    const TEXT_CHECK_NEEDLE_ROW: usize = 50_000;
    /// The most times a row of that file repeats `common`: the term's frequencies vary, so its
    /// postings do not pack to a bit a row.
    const TEXT_CHECK_MAX_REPEATS: usize = 7;

    /// A rare term beside a `NOT` is answered from the rare term's rows checked against their
    /// text only where that reads fewer bytes than the negated term's postings; otherwise the
    /// postings are read and subtracted.
    #[test]
    fn a_rare_term_beside_a_negation_checks_its_rows_only_where_that_reads_less() {
        // EXACT_IN_FLIGHT_FILES files of `common` in every row and `needle` in a few, some of
        // those also saying `bad`; one `needle` row deleted.
        //  - `text_match(title, 'needle') AND NOT text_match(title, 'bad')` returns the live
        //    `needle` rows without `bad`, and each file's memo holds `bad`: its few postings
        //    cost less than the pages the needles sit on.
        // Then one file of TEXT_CHECK_ROWS rows, each saying `common` one to
        // TEXT_CHECK_MAX_REPEATS times, and one saying `needle`:
        //  - `needle AND NOT common` returns nothing, and the memo leaves `common` out: one
        //    page of text costs less than its postings;
        //  - `needle AND NOT absent` returns the needle row, and the memo holds the absent term.
        // This test pins which way a rare term beside a negation is read, and its rows each way.
        let storage_dir = TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(storage_dir.path()).expect("provider"));
        let table =
            Supertable::create(default_supertable_options().with_storage(Arc::clone(&storage)))
                .expect("create");
        let title = |file: usize, row: usize| match row % NEEDLE_EVERY {
            0 if row.is_multiple_of(2 * NEEDLE_EVERY) => {
                format!("common needle bad f{file} w{row}")
            }
            0 => format!("common needle f{file} w{row}"),
            _ => format!("common f{file} w{row}"),
        };
        {
            let mut writer = table.writer().expect("writer");
            for file in 0..EXACT_IN_FLIGHT_FILES {
                let titles: Vec<String> =
                    (0..OVERLAP_TEST_ROWS).map(|row| title(file, row)).collect();
                let titles: Vec<&str> = titles.iter().map(String::as_str).collect();
                writer.append(&build_title_batch(&titles)).expect("append");
                writer.commit().expect("commit");
            }
        }
        let deleted = title(0, NEEDLE_EVERY);
        table
            .delete(col("title").eq(lit(deleted.as_str())))
            .expect("delete");
        let rows_of = |reader: &SupertableReader, sql: &str| -> BTreeSet<String> {
            reader
                .query_sql(sql)
                .expect("sql")
                .iter()
                .flat_map(|b| {
                    let column = b.column(0).as_string::<i64>();
                    (0..column.len())
                        .map(|i| column.value(i).to_owned())
                        .collect::<Vec<_>>()
                })
                .collect()
        };
        let reader = table.reader().expect("reader");
        let superfile = reader.manifest().superfiles[0].superfile_id;
        walk_probe::watch(superfile);
        let want: BTreeSet<String> = (0..EXACT_IN_FLIGHT_FILES)
            .flat_map(|file| (0..OVERLAP_TEST_ROWS).map(move |row| (file, row)))
            .map(|(file, row)| title(file, row))
            .filter(|t| t.contains(" needle ") && !t.contains(" bad ") && *t != deleted)
            .collect();
        let got = rows_of(
            &reader,
            "SELECT title FROM supertable WHERE text_match(title, 'needle') \
             AND NOT text_match(title, 'bad')",
        );
        assert_eq!(got, want);
        assert_eq!(
            walk_probe::negations_skipped(superfile),
            0,
            "the memo holds `bad`"
        );
        let counted = |reader: &SupertableReader, sql: &str| -> i64 {
            reader.query_sql(sql).expect("count")[0]
                .column(0)
                .as_any()
                .downcast_ref::<Int64Array>()
                .expect("a count")
                .value(0)
        };
        assert_eq!(
            counted(
                &reader,
                "SELECT count(*) FROM supertable WHERE text_match(title, 'needle') \
                 AND NOT text_match(title, 'bad')",
            ),
            want.len() as i64
        );
        assert_eq!(
            walk_probe::rows_text_checked(superfile),
            0,
            "`bad`'s postings are subtracted: no row is checked against its text"
        );

        let dense_dir = TempDir::new().expect("tempdir");
        let dense_storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dense_dir.path()).expect("provider"));
        let dense = Supertable::create(
            default_supertable_options().with_storage(Arc::clone(&dense_storage)),
        )
        .expect("create");
        let line = |row: usize| {
            let common = vec!["common"; 1 + row % TEXT_CHECK_MAX_REPEATS].join(" ");
            match row {
                TEXT_CHECK_NEEDLE_ROW => format!("{common} needle w{row}"),
                _ => format!("{common} w{row}"),
            }
        };
        let lines: Vec<String> = (0..TEXT_CHECK_ROWS).map(line).collect();
        let lines: Vec<&str> = lines.iter().map(String::as_str).collect();
        let mut writer = dense.writer().expect("writer");
        writer.append(&build_title_batch(&lines)).expect("append");
        writer.commit().expect("commit");
        drop(writer);
        let reader = dense.reader().expect("reader");
        let superfile = reader.manifest().superfiles[0].superfile_id;
        walk_probe::watch(superfile);
        let none = rows_of(
            &reader,
            "SELECT title FROM supertable WHERE text_match(title, 'needle') \
             AND NOT text_match(title, 'common')",
        );
        assert!(none.is_empty(), "{none:?}");
        assert_eq!(
            walk_probe::negations_skipped(superfile),
            1,
            "the memo left `common` out"
        );
        assert_eq!(
            counted(
                &reader,
                "SELECT count(*) FROM supertable WHERE text_match(title, 'needle') \
                 AND NOT text_match(title, 'common')",
            ),
            0
        );
        assert_eq!(
            walk_probe::rows_text_checked(superfile),
            2,
            "the needle row is checked against its text, once a statement"
        );
        let kept = rows_of(
            &reader,
            "SELECT title FROM supertable WHERE text_match(title, 'needle') \
             AND NOT text_match(title, 'absent')",
        );
        assert_eq!(kept, BTreeSet::from([line(TEXT_CHECK_NEEDLE_ROW)]));
        assert_eq!(
            (
                walk_probe::negations_skipped(superfile),
                walk_probe::rows_text_checked(superfile)
            ),
            (2, 2),
            "the memo holds the absent term, and no row is checked for it"
        );
    }

    /// The text check reads one page a candidate, never more than the column, and nothing
    /// is known of a file of no rows.
    #[test]
    fn a_text_check_reads_a_page_a_candidate_up_to_the_column() {
        let rows = 400 * DATA_PAGE_ROW_LIMIT as u64;
        let bytes = 40_000_000;
        let page = bytes / 400;
        assert_eq!(text_check_bytes(&[(rows, bytes)], 1), Some(page));
        assert_eq!(text_check_bytes(&[(rows, bytes)], 50), Some(50 * page));
        assert_eq!(text_check_bytes(&[(rows, bytes)], 5_000), Some(bytes));
        // Two row groups: their pages and bytes add up.
        let half = (rows / 2, bytes / 2);
        assert_eq!(text_check_bytes(&[half, half], 1), Some(page));
        // A row group of fewer rows than a page is still a page.
        assert_eq!(text_check_bytes(&[(1, 300)], 7), Some(300));
        assert_eq!(text_check_bytes(&[], 1), None);
    }

    /// The most reads a file in the covered-file test takes: the selection's postings, then its
    /// keys' postings and their values.
    const COVERED_FILE_MAX_READS: usize = 3;

    /// A grouped count over a file the term index covers but lists none of the keys' values in
    /// reads none of its dictionary to learn they are absent.
    #[test]
    fn a_file_the_index_covers_without_the_keys_values_reads_no_dictionary_for_them() {
        // Two files whose bodies all say `error`; the first's `sev` holds `info`, `warn` and
        // `error`, the second's is NULL in every row; the term index covers both. A cold handle
        // over storage that records its reads.
        //  - `sev, count(*) ... WHERE text_match(body, 'error') GROUP BY sev` counts both files'
        //    rows, the second's under NULL;
        //  - the second file is read for `error`'s postings and its NULL keys, never for its
        //    dictionary: the index says it holds no listed value.
        // This test pins a covered file's absent terms taken from the index.
        let schema = Arc::new(Schema::new(vec![
            Field::new("sev", DataType::LargeUtf8, true),
            Field::new("body", DataType::LargeUtf8, false),
        ]));
        let options = || {
            SupertableOptions::new(
                Arc::clone(&schema),
                vec![
                    FtsConfig::new("body"),
                    FtsConfig::new("sev").analyzer(Analyzer::Keyword),
                ],
                vec![],
            )
            .expect("options")
        };
        let sev = |row: usize| ["info", "warn", "error"][row % 3];
        let storage_dir = TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(storage_dir.path()).expect("provider"));
        {
            let table =
                Supertable::create(options().with_storage(Arc::clone(&storage))).expect("create");
            let mut writer = table.writer().expect("writer");
            for file in 0..2 {
                let bodies: Vec<String> = (0..OVERLAP_TEST_ROWS)
                    .map(|row| format!("error number {file} {row}"))
                    .collect();
                let sevs: Vec<Option<&str>> = (0..OVERLAP_TEST_ROWS)
                    .map(|row| (file == 0).then(|| sev(row)))
                    .collect();
                let batch = RecordBatch::try_new(
                    Arc::clone(&schema),
                    vec![
                        Arc::new(LargeStringArray::from(sevs)),
                        Arc::new(LargeStringArray::from(
                            bodies.iter().map(String::as_str).collect::<Vec<_>>(),
                        )),
                    ],
                )
                .expect("batch");
                writer.append(&batch).expect("append");
                writer.commit().expect("commit");
            }
        }
        let slow = SlowStorage::wrap(Arc::clone(&storage), Duration::ZERO);
        let table =
            Supertable::open(options().with_storage(Arc::clone(&slow) as Arc<dyn StorageProvider>))
                .expect("open");
        let reader = table.reader().expect("reader");
        assert!(
            reader.manifest().term_index_ref().is_some(),
            "the table has a term index"
        );
        let sql =
            "SELECT sev, count(*) FROM supertable WHERE text_match(body, 'error') GROUP BY sev";
        let mut counts: BTreeMap<Option<String>, i64> = BTreeMap::new();
        for batch in reader.query_sql(sql).expect("sql") {
            let keys = batch.column(0).as_string::<i64>();
            let values = batch
                .column(1)
                .as_any()
                .downcast_ref::<Int64Array>()
                .expect("count");
            for i in 0..batch.num_rows() {
                let key = (!keys.is_null(i)).then(|| keys.value(i).to_owned());
                counts.insert(key, values.value(i));
            }
        }
        let mut want: BTreeMap<Option<String>, i64> = BTreeMap::new();
        for row in 0..OVERLAP_TEST_ROWS {
            *want.entry(Some(sev(row).to_owned())).or_default() += 1;
        }
        want.insert(None, OVERLAP_TEST_ROWS as i64);
        assert_eq!(counts, want);
        // Each file: the selection's postings and its keys' postings or values. A file reading
        // its dictionary for each of the three listed values would take three more.
        let reads = slow.reads_per_object_of(SUPERFILE_PATH_FRAGMENT);
        assert_eq!(reads.len(), 2, "{reads:?}");
        assert!(
            reads.iter().all(|&n| n <= COVERED_FILE_MAX_READS),
            "no dictionary read for an absent value: {reads:?}"
        );
    }

    /// Files in the sparse `LIMIT` test; only the last holds rows of the filter.
    const SPARSE_LIMIT_FILES: usize = 8;
    /// The sparse `LIMIT` test's page.
    const SPARSE_LIMIT_PAGE: usize = 5;

    /// A plain `LIMIT` over a selection the first file holds no row of reads every other file at
    /// once, rather than in rounds that double.
    #[test]
    fn a_sparse_limited_selection_reads_the_rest_in_one_round() {
        // SPARSE_LIMIT_FILES files whose manifest entries carry their open batches; only the
        // last says `beta` in live rows, each other one in two rows, deleted (two, so its
        // postings sit in the file rather than inline in the index), so every file must be read
        // for `beta`. A cold handle over storage whose every read is slowed.
        //  - `... WHERE text_match(title, 'beta') LIMIT 5` returns five `beta` rows;
        //  - after the first file, the other files are read together.
        // This test pins the second round's size: by doubling it would be two files.
        let storage_dir = TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(storage_dir.path()).expect("provider"));
        {
            let table =
                Supertable::create(default_supertable_options().with_storage(Arc::clone(&storage)))
                    .expect("create");
            let mut writer = table.writer().expect("writer");
            for file in 0..SPARSE_LIMIT_FILES {
                let titles: Vec<String> = (0..OVERLAP_TEST_ROWS)
                    .map(|row| match (file + 1 == SPARSE_LIMIT_FILES, row) {
                        (true, _) => format!("beta w{row}"),
                        (false, 0 | 1) => format!("beta gone f{file}"),
                        (false, _) => format!("alpha f{file} w{row}"),
                    })
                    .collect();
                let titles: Vec<&str> = titles.iter().map(String::as_str).collect();
                writer.append(&build_title_batch(&titles)).expect("append");
                writer.commit().expect("commit");
            }
            drop(writer);
            for file in 0..SPARSE_LIMIT_FILES - 1 {
                table
                    .delete(col("title").eq(lit(format!("beta gone f{file}"))))
                    .expect("delete");
            }
        }
        let slow = SlowStorage::wrap(Arc::clone(&storage), SCAN_OPEN_READ_DELAY);
        let table = Supertable::open(
            default_supertable_options()
                .with_storage(Arc::clone(&slow) as Arc<dyn StorageProvider>),
        )
        .expect("open");
        let batches = table
            .reader()
            .expect("reader")
            .query_sql(&format!(
                "SELECT title FROM supertable WHERE text_match(title, 'beta') LIMIT {SPARSE_LIMIT_PAGE}"
            ))
            .expect("sql");
        let titles: Vec<String> = batches
            .iter()
            .flat_map(|b| {
                let column = b.column(0).as_string::<i64>();
                (0..column.len())
                    .map(|i| column.value(i).to_owned())
                    .collect::<Vec<_>>()
            })
            .collect();
        assert_eq!(titles.len(), SPARSE_LIMIT_PAGE);
        assert!(titles.iter().all(|t| t.starts_with("beta ")), "{titles:?}");
        assert_eq!(
            slow.max_objects_in_flight_of(SUPERFILE_PATH_FRAGMENT),
            SPARSE_LIMIT_FILES - 1,
            "every file after the first is read in one round"
        );
    }

    /// Files in the misleading-rate `LIMIT` test.
    const SKEWED_LIMIT_FILES: usize = 20;
    /// Live `beta` rows in that test's first file: a rate the files after it do not keep.
    const SKEWED_FIRST_FILE_ROWS: usize = 4;
    /// That test's page.
    const SKEWED_LIMIT_PAGE: usize = 10;
    /// Rows in each of that test's files: enough that a file's postings lie past what its
    /// manifest entry carries, so reading it is a read of its object.
    const SKEWED_LIMIT_ROWS: usize = OVERLAP_TEST_ROWS;

    /// `SELECT title ... WHERE text_match(title, 'beta') LIMIT page` on a cold handle over storage
    /// whose every read is slowed, over one file per entry of `files`: each `(live, gone)` file
    /// says `beta` in its first `live` rows, and in the `gone` rows after them, which are deleted.
    /// The rows returned, and the most superfile objects read at once.
    fn limited_beta_reads(files: &[(usize, usize)], page: usize) -> (Vec<String>, usize) {
        let storage_dir = TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(storage_dir.path()).expect("provider"));
        {
            let table =
                Supertable::create(default_supertable_options().with_storage(Arc::clone(&storage)))
                    .expect("create");
            let mut writer = table.writer().expect("writer");
            for (file, &(live, gone)) in files.iter().enumerate() {
                let titles: Vec<String> = (0..SKEWED_LIMIT_ROWS)
                    .map(|row| match row {
                        row if row < live => format!("beta f{file} w{row}"),
                        row if row < live + gone => format!("beta gone f{file}"),
                        row => format!("alpha f{file} w{row}"),
                    })
                    .collect();
                let titles: Vec<&str> = titles.iter().map(String::as_str).collect();
                writer.append(&build_title_batch(&titles)).expect("append");
                writer.commit().expect("commit");
            }
            drop(writer);
            for (file, &(_, gone)) in files.iter().enumerate() {
                if gone > 0 {
                    table
                        .delete(col("title").eq(lit(format!("beta gone f{file}"))))
                        .expect("delete");
                }
            }
        }
        let slow = SlowStorage::wrap(Arc::clone(&storage), SCAN_OPEN_READ_DELAY);
        let table = Supertable::open(
            default_supertable_options()
                .with_storage(Arc::clone(&slow) as Arc<dyn StorageProvider>),
        )
        .expect("open");
        let batches = table
            .reader()
            .expect("reader")
            .query_sql(&format!(
                "SELECT title FROM supertable WHERE text_match(title, 'beta') LIMIT {page}"
            ))
            .expect("sql");
        let titles: Vec<String> = batches
            .iter()
            .flat_map(|b| {
                let column = b.column(0).as_string::<i64>();
                (0..column.len())
                    .map(|i| column.value(i).to_owned())
                    .collect::<Vec<_>>()
            })
            .collect();
        (
            titles,
            slow.max_objects_in_flight_of(SUPERFILE_PATH_FRAGMENT),
        )
    }

    /// A plain `LIMIT` whose next group holds no row reads every file left at once, rather than
    /// in rounds that double.
    #[test]
    fn a_limited_selection_reads_the_rest_at_once_after_a_group_holds_none() {
        // SKEWED_LIMIT_FILES files: the first says `beta` in SKEWED_FIRST_FILE_ROWS live rows,
        // the last in every row, and each between in two rows, deleted, so every file must be
        // read for `beta`.
        //  - `... WHERE text_match(title, 'beta') LIMIT 10` returns ten `beta` rows;
        //  - the second group, sized by the first file's rate, holds none, so every file left
        //    after it is read in one round.
        // This test pins the round after a group that held none: doubling would read 12 files,
        // then the last three.
        let files: Vec<(usize, usize)> = (0..SKEWED_LIMIT_FILES)
            .map(|file| match file {
                0 => (SKEWED_FIRST_FILE_ROWS, 0),
                file if file + 1 == SKEWED_LIMIT_FILES => (SKEWED_LIMIT_ROWS, 0),
                _ => (0, 2),
            })
            .collect();
        let (titles, in_flight) = limited_beta_reads(&files, SKEWED_LIMIT_PAGE);
        assert_eq!(titles.len(), SKEWED_LIMIT_PAGE);
        assert!(titles.iter().all(|t| t.starts_with("beta ")), "{titles:?}");
        // Rounds: the first file; the four its rate sized; then every file left.
        let second = SKEWED_LIMIT_PAGE
            .saturating_sub(SKEWED_FIRST_FILE_ROWS)
            .div_ceil(SKEWED_FIRST_FILE_ROWS)
            * LIMIT_GROUP_MARGIN;
        assert_eq!(
            in_flight,
            SKEWED_LIMIT_FILES - 1 - second,
            "every file after the second group is read in one round"
        );
    }

    /// Live `beta` rows in the first file of the falling-rate `LIMIT` test.
    const FALLING_FIRST_FILE_ROWS: usize = 5;
    /// Live `beta` rows in each later file of that test.
    const FALLING_LATER_FILE_ROWS: usize = 2;

    /// A plain `LIMIT` whose next group holds rows, though fewer than the first file's rate
    /// promised, sizes the group after it by its own rate rather than reading every file left.
    #[test]
    fn a_limited_selection_sizes_by_the_last_group_when_its_rate_falls() {
        // SKEWED_LIMIT_FILES files: the first says `beta` in FALLING_FIRST_FILE_ROWS live rows,
        // each later one in FALLING_LATER_FILE_ROWS.
        //  - `... WHERE text_match(title, 'beta') LIMIT 10` returns ten `beta` rows;
        //  - the first file leaves 5 rows to find, so the second group is two files; they hold
        //    4, so the third is sized by their rate and is twice the second: four files, not
        //    every file left.
        // This test pins the group after one that held fewer rows than promised, but some.
        let files: Vec<(usize, usize)> = (0..SKEWED_LIMIT_FILES)
            .map(|file| match file {
                0 => (FALLING_FIRST_FILE_ROWS, 0),
                _ => (FALLING_LATER_FILE_ROWS, 0),
            })
            .collect();
        let (titles, in_flight) = limited_beta_reads(&files, SKEWED_LIMIT_PAGE);
        assert_eq!(titles.len(), SKEWED_LIMIT_PAGE);
        assert!(titles.iter().all(|t| t.starts_with("beta ")), "{titles:?}");
        let second = LIMIT_GROUP_MARGIN;
        assert_eq!(
            in_flight,
            second * 2,
            "the third group doubles the second rather than reading every file left"
        );
    }

    /// Files in the grouped-count read test; only the first holds rows of the filter.
    const GROUPED_READ_FILES: usize = 3;

    /// A grouped count from the postings reads its keys' postings only in the files the
    /// selection holds rows of.
    #[test]
    fn a_grouped_count_reads_key_postings_only_where_the_selection_has_rows() {
        // GROUPED_READ_FILES files of a `keyword` sev and a text body, whose manifest entries
        // carry their open batches; only the first file's bodies say `error`. A cold handle over
        // storage that records its reads.
        //  - `sev, count(*) ... WHERE text_match(body, 'error') GROUP BY sev` counts the first
        //    file's groups, from the postings;
        //  - a file holding no row of the selection is not read, for the term or its keys'
        //    postings;
        //  - the term and the keys' values are located in one round of the term index.
        // This test pins the keys' postings read only in files the selection may hold rows of,
        // beside the selection, and their locations found with the selection's.
        let schema = Arc::new(Schema::new(vec![
            Field::new("sev", DataType::LargeUtf8, false),
            Field::new("body", DataType::LargeUtf8, false),
        ]));
        let options = || {
            SupertableOptions::new(
                Arc::clone(&schema),
                vec![
                    FtsConfig::new("body"),
                    FtsConfig::new("sev").analyzer(Analyzer::Keyword),
                ],
                vec![],
            )
            .expect("options")
        };
        let sev = |row: usize| ["info", "warn", "error"][row % 3];
        let storage_dir = TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(storage_dir.path()).expect("provider"));
        {
            let table =
                Supertable::create(options().with_storage(Arc::clone(&storage))).expect("create");
            let mut writer = table.writer().expect("writer");
            for file in 0..GROUPED_READ_FILES {
                let bodies: Vec<String> = (0..OVERLAP_TEST_ROWS)
                    .map(|row| match file {
                        0 => format!("error number {row}"),
                        _ => format!("fine number {file} {row}"),
                    })
                    .collect();
                let batch = RecordBatch::try_new(
                    Arc::clone(&schema),
                    vec![
                        Arc::new(LargeStringArray::from(
                            (0..OVERLAP_TEST_ROWS).map(sev).collect::<Vec<_>>(),
                        )),
                        Arc::new(LargeStringArray::from(
                            bodies.iter().map(String::as_str).collect::<Vec<_>>(),
                        )),
                    ],
                )
                .expect("batch");
                writer.append(&batch).expect("append");
                writer.commit().expect("commit");
            }
        }
        let slow = SlowStorage::wrap(Arc::clone(&storage), Duration::ZERO);
        let table =
            Supertable::open(options().with_storage(Arc::clone(&slow) as Arc<dyn StorageProvider>))
                .expect("open");
        let reader = table.reader().expect("reader");
        let first = reader.manifest().superfiles[0].superfile_id;
        walk_probe::watch(first);
        let sql =
            "SELECT sev, count(*) FROM supertable WHERE text_match(body, 'error') GROUP BY sev";
        let plan = pretty_format_batches(
            &reader
                .query_sql(&format!("EXPLAIN {sql}"))
                .expect("explain"),
        )
        .expect("format")
        .to_string();
        assert!(
            plan.contains("__group_counts"),
            "counted from the postings: {plan}"
        );
        assert_eq!(
            walk_probe::term_lookups(first),
            1,
            "the selection's term and the keys' values are located in one round"
        );
        // Planning counted the groups already (the count runs as the plan is built). The files
        // the index lists no `error` in are known to hold no row of the selection, so neither
        // their postings nor their keys' are read.
        let planned = slow.reads_per_object_of(SUPERFILE_PATH_FRAGMENT);
        assert_eq!(
            planned.len(),
            1,
            "a file the selection holds no row of reads no key postings: {planned:?}"
        );
        let mut counts: BTreeMap<String, i64> = BTreeMap::new();
        for batch in reader.query_sql(sql).expect("sql") {
            let keys = batch.column(0).as_string::<i64>();
            let values = batch
                .column(1)
                .as_any()
                .downcast_ref::<Int64Array>()
                .expect("count");
            for i in 0..batch.num_rows() {
                counts.insert(keys.value(i).to_owned(), values.value(i));
            }
        }
        let mut want: BTreeMap<String, i64> = BTreeMap::new();
        for row in 0..OVERLAP_TEST_ROWS {
            *want.entry(sev(row).to_owned()).or_default() += 1;
        }
        assert_eq!(counts, want);
    }

    /// Files and rows a file of the long-list test.
    const LISTED_FILES: usize = 4;
    const LISTED_ROWS: usize = 600;

    /// A list left to the scan still skips the files its values fall outside of, as the
    /// manifest's statistics show without the term index.
    #[test]
    fn a_list_left_to_the_scan_still_skips_files_outside_its_value_range() {
        // LISTED_FILES files of `N<row> Ab<file>` bodies, then one of `Z<row> Zz` bodies, whose
        // range no listed body falls in.
        let schema = Arc::new(Schema::new(vec![Field::new(
            "body",
            DataType::LargeUtf8,
            false,
        )]));
        let storage_dir = TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(storage_dir.path()).expect("provider"));
        let options =
            SupertableOptions::new(Arc::clone(&schema), vec![FtsConfig::new("body")], vec![])
                .expect("options")
                .with_storage(storage);
        let table = Supertable::create(options).expect("create");
        let mut writer = table.writer().expect("writer");
        let file_bodies = |file: usize| -> Vec<String> {
            (0..LISTED_ROWS)
                .map(|row| match file < LISTED_FILES {
                    true => format!("N{row:04} Ab{file}"),
                    false => format!("Z{row:04} Zz"),
                })
                .collect()
        };
        for file in 0..=LISTED_FILES {
            let bodies = LargeStringArray::from_iter_values(file_bodies(file));
            let batch =
                RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(bodies)]).expect("batch");
            writer.append(&batch).expect("append");
            writer.commit().expect("commit");
        }
        let reader = table.reader().expect("reader");
        let provider = provider_of(&table);
        let every_body: Vec<String> = (0..LISTED_FILES).flat_map(file_bodies).collect();
        let listed = [col("body").in_list(every_body.iter().map(lit).collect(), false)];
        let files = &reader.manifest().superfiles;
        let body = vec![0];
        let slower = provider.slower_to_match_than_scan(
            Some(&body),
            &listed,
            files,
            files.len().div_ceil(2),
            false,
        );
        assert!(
            !query_runtime().block_on(slower).expect("judged").is_empty(),
            "the list is left to the scan"
        );
        let values: Vec<String> = every_body.iter().map(|v| format!("'{v}'")).collect();
        let sql = format!(
            "SELECT body FROM supertable WHERE body IN ({})",
            values.join(",")
        );
        let (batches, stats) = with_op_stats(|| reader.query_sql(&sql).expect("sql"));
        let rows: usize = batches.iter().map(RecordBatch::num_rows).sum();
        assert_eq!(rows, LISTED_FILES * LISTED_ROWS);
        assert_eq!(
            stats.presence_pruning_survived, LISTED_FILES as u64,
            "the file of other bodies is skipped"
        );
    }

    /// A list of values is matched through the term index only where that costs less than
    /// reading the column, and gives the same rows either way.
    #[test]
    fn a_long_list_is_scanned_where_matching_it_costs_more_than_the_column() {
        // LISTED_FILES files of two-word bodies, `N<row> Ab<file>`, and a sev column no filter
        // reads.
        //  - every body, listed or in an `OR`, is scanned, and a list of two is matched, bare and
        //    under `lower()`; so is a list whose first value is one word; with sev returned, whose
        //    size the statistics do not give, every body is matched;
        //  - 2,000 absent values are looked up and rule every file out;
        //  - either way the rows are the listed ones: with a NULL in the list, beside another
        //    filter, and under a LIMIT, which a scan leaves to the check above it;
        //  - a long list whose values are all in one file reads only that file, though the value
        //    ranges of the files overlap.
        // This test pins which side answers a list, and that both give the same rows.
        let schema = Arc::new(Schema::new(vec![
            Field::new("sev", DataType::LargeUtf8, false),
            Field::new("body", DataType::LargeUtf8, false),
        ]));
        let storage_dir = TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(storage_dir.path()).expect("provider"));
        let options =
            SupertableOptions::new(Arc::clone(&schema), vec![FtsConfig::new("body")], vec![])
                .expect("options")
                .with_storage(storage);
        let table = Supertable::create(options).expect("create");
        let mut writer = table.writer().expect("writer");
        for file in 0..LISTED_FILES {
            let bodies: Vec<String> = (0..LISTED_ROWS)
                .map(|row| format!("N{row:04} Ab{file}"))
                .collect();
            let batch = RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(LargeStringArray::from(vec!["info"; LISTED_ROWS])),
                    Arc::new(LargeStringArray::from_iter_values(&bodies)),
                ],
            )
            .expect("batch");
            writer.append(&batch).expect("append");
            writer.commit().expect("commit");
        }
        let reader = table.reader().expect("reader");
        let run = |sql: &str| {
            let (batches, stats) = with_op_stats(|| reader.query_sql(sql).expect("sql"));
            let rows: usize = batches.iter().map(RecordBatch::num_rows).sum();
            (rows, stats.presence_pruning_survived)
        };
        let provider = provider_of(&table);
        let rt = query_runtime();
        let all = LISTED_FILES * LISTED_ROWS;
        let absent = |files: Range<usize>, n: usize| -> Vec<String> {
            files
                .flat_map(|file| (0..n).map(move |i| format!("Ab{file} N0300x{file}x{i}")))
                .collect()
        };
        let every_body: Vec<String> = (0..LISTED_FILES)
            .flat_map(|file| (0..LISTED_ROWS).map(move |row| format!("N{row:04} Ab{file}")))
            .collect();
        let two = vec!["N0007 Ab1".to_owned(), "N0599 Ab2".to_owned()];
        let absent_some = absent(0..LISTED_FILES, 500);
        for lowered in [false, true] {
            let text = match lowered {
                true => "lower(body)",
                false => "body",
            };
            let cased = |value: &String| match lowered {
                true => value.to_lowercase(),
                false => value.clone(),
            };
            let column = || match lowered {
                true => lower(col("body")),
                false => col("body"),
            };
            let listed = |values: &[String]| {
                [column().in_list(values.iter().map(|v| lit(cased(v))).collect(), false)]
            };
            let scanned = |filters: &[Expr], returned: &[&str]| {
                let columns: Vec<usize> = returned
                    .iter()
                    .map(|name| provider.schema().index_of(name).expect("column"))
                    .collect();
                let files = &reader.manifest().superfiles;
                let slower =
                    provider.slower_to_match_than_scan(Some(&columns), filters, files, 0, true);
                !rt.block_on(slower).expect("judged").is_empty()
            };
            let judged = |values: &[String], returned: &[&str]| scanned(&listed(values), returned);
            let either = every_body[..100]
                .iter()
                .map(|value| column().eq(lit(cased(value))))
                .reduce(Expr::or)
                .expect("values");
            assert!(scanned(&[either], &["body"]), "{text}: an OR");
            let uneven = [vec!["Ab1".to_owned()], every_body.clone()].concat();
            assert!(judged(&uneven, &["body"]), "{text}: one short value");
            assert!(judged(&every_body, &["body"]), "{text}");
            assert!(!judged(&every_body, &["sev", "body"]), "{text}");
            assert!(!judged(&two, &["body"]), "{text}");
            assert!(!judged(&absent_some, &["body"]), "{text}");

            let select = |values: &[String], rest: &str| {
                let listed: Vec<String> =
                    values.iter().map(|v| format!("'{}'", cased(v))).collect();
                let listed = listed.join(",");
                run(&format!(
                    "SELECT body FROM supertable WHERE {text} IN ({listed}{rest}"
                ))
            };
            assert_eq!(select(&every_body, ")").0, all, "{text}: every body");
            assert_eq!(
                select(&every_body, ", NULL)").0,
                all,
                "{text}: a NULL matches no row"
            );
            assert_eq!(
                select(&every_body, ") LIMIT 1").0,
                1,
                "{text}: under a LIMIT"
            );
            assert_eq!(
                select(&every_body, ") AND body LIKE 'N0007%'").0,
                LISTED_FILES,
                "{text}: beside a filter the index bounds"
            );
            assert_eq!(select(&two, ")").0, 2, "{text}: two bodies");
            assert_eq!(
                select(&absent_some, ")"),
                (0, 0),
                "{text}: looked up, no file kept"
            );
        }
        let listed: Vec<String> = every_body[..LISTED_ROWS]
            .iter()
            .map(|v| format!("'{v}'"))
            .collect();
        let sql = format!(
            "SELECT body FROM supertable WHERE body IN ({})",
            listed.join(",")
        );
        assert_eq!(run(&sql), (LISTED_ROWS, 1), "routing still rules files out");
        // Beside a filter answered exactly, a scan given a LIMIT returns every row that filter
        // keeps, as the list is checked above it. Literals of the column's type, as SQL plans them.
        let text = |value: &str| lit(ScalarValue::LargeUtf8(Some(value.to_owned())));
        let filters = [
            col("body").ilike(text("%ab1%")),
            col("body").in_list(every_body.iter().map(|v| text(v)).collect(), false),
        ];
        let body = provider.schema().index_of("body").expect("body");
        let ctx = SessionContext::new();
        let returned: usize = rt.block_on(async {
            let plan = provider
                .scan(&ctx.state(), Some(&[body]), &filters, Some(1))
                .await
                .expect("scan");
            let rows = collect(plan, ctx.task_ctx()).await.expect("rows");
            rows.iter().map(RecordBatch::num_rows).sum()
        });
        assert_eq!(
            returned, LISTED_ROWS,
            "the LIMIT waits for the list's check"
        );
    }

    /// Rows saying `error` in the pooled grouped-count test: past the posting mass from which a
    /// term's postings are decoded, and the selection grouped, on the reader pool.
    const POOLED_GROUP_ROWS: usize = POOL_MIN_POSTING_MASS as usize + 1_000;
    /// Rows saying something else in that test, beside them.
    const POOLED_OTHER_ROWS: usize = 500;

    /// A grouped count and a count whose postings are many enough to decode on the reader pool
    /// count what the rows hold.
    #[test]
    fn a_grouped_count_over_many_postings_counts_every_group() {
        // One file of a `keyword` sev and a text body: POOLED_GROUP_ROWS bodies say `error`,
        // POOLED_OTHER_ROWS say `fine`.
        //  - `sev, count(*) ... WHERE text_match(body, 'error') GROUP BY sev` counts each sev of
        //    the `error` rows, from the postings, its term and groups past the pool's mass;
        //  - `count(*) ... WHERE text_match(body, 'error') AND sev = 'warn'` counts the `warn`
        //    rows among them.
        // This test pins the pooled decode and grouping giving the counts the rows hold.
        let schema = Arc::new(Schema::new(vec![
            Field::new("sev", DataType::LargeUtf8, false),
            Field::new("body", DataType::LargeUtf8, false),
        ]));
        let options = SupertableOptions::new(
            Arc::clone(&schema),
            vec![
                FtsConfig::new("body"),
                FtsConfig::new("sev").analyzer(Analyzer::Keyword),
            ],
            vec![],
        )
        .expect("options");
        let sev = |row: usize| ["info", "warn", "error"][row % 3];
        let rows = POOLED_GROUP_ROWS + POOLED_OTHER_ROWS;
        let bodies: Vec<String> = (0..rows)
            .map(|row| match row < POOLED_GROUP_ROWS {
                true => format!("error number {row}"),
                false => format!("fine number {row}"),
            })
            .collect();
        let storage_dir = TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(storage_dir.path()).expect("provider"));
        let table = Supertable::create(options.with_storage(storage)).expect("create");
        let mut writer = table.writer().expect("writer");
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(LargeStringArray::from(
                    (0..rows).map(sev).collect::<Vec<_>>(),
                )),
                Arc::new(LargeStringArray::from(
                    bodies.iter().map(String::as_str).collect::<Vec<_>>(),
                )),
            ],
        )
        .expect("batch");
        writer.append(&batch).expect("append");
        writer.commit().expect("commit");
        let reader = table.reader().expect("reader");
        let sql =
            "SELECT sev, count(*) FROM supertable WHERE text_match(body, 'error') GROUP BY sev";
        let plan = pretty_format_batches(
            &reader
                .query_sql(&format!("EXPLAIN {sql}"))
                .expect("explain"),
        )
        .expect("format")
        .to_string();
        assert!(
            plan.contains("__group_counts"),
            "counted from the postings: {plan}"
        );
        let mut counts: BTreeMap<String, i64> = BTreeMap::new();
        for batch in reader.query_sql(sql).expect("sql") {
            let keys = batch.column(0).as_string::<i64>();
            let values = batch
                .column(1)
                .as_any()
                .downcast_ref::<Int64Array>()
                .expect("count");
            for i in 0..batch.num_rows() {
                counts.insert(keys.value(i).to_owned(), values.value(i));
            }
        }
        let mut want: BTreeMap<String, i64> = BTreeMap::new();
        for row in 0..POOLED_GROUP_ROWS {
            *want.entry(sev(row).to_owned()).or_default() += 1;
        }
        assert_eq!(counts, want);
        let warn = reader
            .query_sql(
                "SELECT count(*) FROM supertable WHERE text_match(body, 'error') AND sev = 'warn'",
            )
            .expect("count");
        let warn = warn[0]
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .expect("count")
            .value(0);
        assert_eq!(warn, want["warn"]);
    }

    /// Files in the test that more files than the reader pool's threads read their exact rows at
    /// once.
    const EXACT_IN_FLIGHT_FILES: usize = 3;

    /// One row in this many says `needle` in the negation test: few enough for its rows to be
    /// checked against their text.
    const NEEDLE_EVERY: usize = 2_000;

    /// A cold scan that the exact conjuncts select alone, over more files than the reader pool
    /// has threads, reads every file's postings at once.
    #[test]
    fn exact_selections_past_the_pool_threads_read_at_once() {
        // EXACT_IN_FLIGHT_FILES files whose manifest entries carry their open batches; a cold
        // handle with a one-thread reader pool over storage whose every read is slowed; the rows of
        // a `text_match` the dictionary answers exactly.
        //  - every file's page index and postings are in flight together;
        //  - the rows are the matching ones.
        // This test pins exact checks waiting on the store without holding a pool slot: holding
        // one, the files past the first read their postings one after another.
        let storage_dir = TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(storage_dir.path()).expect("provider"));
        {
            let table =
                Supertable::create(default_supertable_options().with_storage(Arc::clone(&storage)))
                    .expect("create");
            let mut writer = table.writer().expect("writer");
            for _ in 0..EXACT_IN_FLIGHT_FILES {
                let titles: Vec<String> = (0..OVERLAP_TEST_ROWS)
                    .map(|row| match row % 2 {
                        0 => format!("beta w{row}"),
                        _ => format!("alpha w{row}"),
                    })
                    .collect();
                let titles: Vec<&str> = titles.iter().map(String::as_str).collect();
                writer.append(&build_title_batch(&titles)).expect("append");
                writer.commit().expect("commit");
            }
        }
        let one_thread = Arc::new(
            ThreadPoolBuilder::new()
                .num_threads(1)
                .build()
                .expect("pool"),
        );
        let slow = SlowStorage::wrap(Arc::clone(&storage), SCAN_OPEN_READ_DELAY);
        let table = Supertable::open(
            default_supertable_options()
                .with_reader_pool(one_thread)
                .with_storage(Arc::clone(&slow) as Arc<dyn StorageProvider>),
        )
        .expect("open");
        let batches = table
            .reader()
            .expect("reader")
            .query_sql("SELECT title FROM supertable WHERE text_match(title, 'beta')")
            .expect("sql");
        let rows: usize = batches.iter().map(RecordBatch::num_rows).sum();
        assert_eq!(rows, EXACT_IN_FLIGHT_FILES * OVERLAP_TEST_ROWS / 2);
        // Each file's page index and the term's postings, all in flight together before the
        // scan reads the column.
        assert_eq!(
            slow.max_reads_in_flight_of(SUPERFILE_PATH_FRAGMENT),
            2 * EXACT_IN_FLIGHT_FILES,
            "every file's page index and postings are read at once"
        );
    }

    /// The reader an exact selection reads its rows through is the one its scan prepares: the file
    /// is opened once, even when the manifest does not carry its open batch.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn an_exact_selection_and_its_scan_share_one_open() {
        let storage_dir = TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(storage_dir.path()).expect("provider"));
        let table =
            Supertable::create(default_supertable_options().with_storage(Arc::clone(&storage)))
                .expect("create");
        let mut writer = table.writer().expect("writer");
        writer
            .append(&build_title_batch(&["alpha one", "beta two"]))
            .expect("append");
        writer.commit().expect("commit");
        drop(writer);
        let provider = provider_of(&table);
        let entry = provider.manifest().superfiles[0].as_ref().clone();
        let mut offsets = entry.subsection_offsets.clone().expect("sized");
        offsets.open_blob.clear();
        let entry = Arc::new(SuperfileEntry {
            subsection_offsets: Some(offsets),
            ..entry
        });
        let reader = provider.scan_reader(&entry).await.expect("open");
        let prepared = provider
            .prepared_scan_file(Arc::clone(&entry))
            .await
            .expect("prepare");
        assert!(Arc::ptr_eq(&reader, &prepared.reader), "one open");
    }

    /// A statement whose planning reads each file's index opens every file in planning, whatever
    /// its share.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn an_index_statement_past_its_planning_share_still_opens_every_file_in_planning() {
        // Three files, a planning share of nothing, and an `ILIKE` the dictionary answers.
        // This test pins that only plain scans leave files to the scan: an index statement's row
        // selections are built from every file's reader at planning.
        let budget = HeapBudget::with_budget(Some(NO_PLANNING_SHARE_BUDGET));
        let (_storage, _cache_dir, _cache, table, _) = table_charged_to(budget);
        budget.set_short_of_memory(false);
        let indexed = format!("SELECT title FROM {TABLE_NAME} WHERE title ILIKE '%file%'");
        let (provider, _ctx, titles) = titles_of(&table, &indexed).await;
        assert_eq!(titles, budget_test_titles());
        assert_eq!(provider.prepared_scan_files.files.len(), BUDGET_TEST_FILES);
    }

    /// Files in the table the mixed-deletes test reads, two rows each.
    const MIXED_DELETE_FILES: usize = 3;

    /// Past its share, a plain scan leaves files with deleted rows to the scan as it does the rest,
    /// and their deleted rows stay out of the answer.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_plain_scan_past_its_share_leaves_files_with_deleted_rows_to_the_scan() {
        // Three files of two rows; one row deleted from the second file; a planning share of
        // nothing. A plain scan:
        //  - planning opens the first file only;
        //  - the scan opens the second and third, the second with the row selection planning made
        //    from its row group sizes;
        //  - the answer leaves out the deleted row;
        //  - planning's open of the second file for its row group sizes starts no download of it.
        // This test pins that deletes hold no file in planning: on a table where most files have
        // some, planning would hold every footer, past what the process has.
        let storage_dir = TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(storage_dir.path()).expect("provider"));
        let options = || default_supertable_options().with_storage(Arc::clone(&storage));
        {
            let table = Supertable::create(options()).expect("create");
            let mut writer = table.writer().expect("writer");
            for file in 0..MIXED_DELETE_FILES {
                writer
                    .append(&build_title_batch(&[
                        &format!("a{file}"),
                        &format!("b{file}"),
                    ]))
                    .expect("append");
                writer.commit().expect("commit");
            }
            writer.delete(col("title").eq(lit("b1"))).expect("delete");
            writer.commit().expect("commit the delete");
        }
        let budget = HeapBudget::with_budget(Some(NO_PLANNING_SHARE_BUDGET));
        let (_cache_dir, cache, table) = opened_charged_to(options(), budget);
        budget.set_short_of_memory(false);
        let plain = format!("SELECT title FROM {TABLE_NAME}");
        let (provider, ctx, titles) = titles_of(&table, &plain).await;
        assert_eq!(
            titles,
            ["a0", "a1", "a2", "b0", "b2"],
            "the deleted row is left out"
        );
        assert_eq!(
            provider.prepared_scan_files.files.len(),
            1,
            "planning opened the first file only"
        );
        // A download waits while a statement holds its file.
        drop(ctx);
        drop(provider);
        cache
            .wait_until_fills_settled(PROMOTE_TIMEOUT)
            .await
            .expect("downloads settle");
        assert_eq!(
            lazy_entries(&cache),
            MIXED_DELETE_FILES - 1,
            "only the file planning held was downloaded"
        );
    }

    /// A file whose open at planning pushes it past its share is left to the scan with the row
    /// group sizes that open read, so its deleted rows stay out of the answer.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_file_opened_past_the_share_keeps_its_deleted_rows_out() {
        // Three files of two rows, one row deleted from each, all opened at once, and a share one
        // byte past the first file's metadata. Every open starts before any finishes, so each
        // finds the share empty: the two whose metadata fits are held, and the third is left to
        // the scan after its open.
        // This test pins that a file left that way keeps the row selection that skips its
        // deleted row.
        let storage_dir = TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(storage_dir.path()).expect("provider"));
        let options = || {
            default_supertable_options()
                .with_storage(Arc::clone(&storage))
                .with_superfiles_in_flight(MIXED_DELETE_FILES)
        };
        {
            let table = Supertable::create(options()).expect("create");
            let mut writer = table.writer().expect("writer");
            for file in 0..MIXED_DELETE_FILES {
                writer
                    .append(&build_title_batch(&[
                        &format!("a{file}"),
                        &format!("b{file}"),
                    ]))
                    .expect("append");
                writer.commit().expect("commit");
            }
            writer.delete(col("title").gt_eq(lit("b"))).expect("delete");
            writer.commit().expect("commit the delete");
        }
        let first_bytes = {
            let (_cache_dir, _cache, measured) =
                opened_charged_to(options(), HeapBudget::with_budget(None));
            let provider = provider_of(&measured);
            let first = Arc::clone(&provider.manifest().superfiles[0]);
            provider
                .prepared_scan_file(first)
                .await
                .expect("prepare")
                .metadata_bytes()
        };
        let budget = HeapBudget::with_budget(Some((first_bytes + 1) * BUDGET_PER_PLANNING_SHARE));
        let (_cache_dir, _cache, table) = opened_charged_to(options(), budget);
        budget.set_short_of_memory(false);
        let plain = format!("SELECT title FROM {TABLE_NAME}");
        let (provider, _ctx, titles) = titles_of(&table, &plain).await;
        assert_eq!(
            provider.prepared_scan_files.files.len(),
            2,
            "planning held two files and left the third after opening it"
        );
        assert_eq!(titles, ["a0", "a1", "a2"], "every deleted row is left out");
    }

    /// A file left to the scan skips its deleted rows in every row group, for any statement over
    /// it.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn files_left_to_the_scan_skip_deleted_rows_in_every_row_group() {
        // Three files of two rows per row group, a planning share of nothing, and three
        // statements over them.
        //  - the first file, which planning holds, has no deletes;
        //  - the second has three row groups, with a row deleted from the second and the third;
        //  - the third has every row deleted.
        // This test pins that the row selection of a file the scan opens covers each of its row
        // groups, and that a count and an aggregate see the rows a plain scan does.
        let storage_dir = TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(storage_dir.path()).expect("provider"));
        let options = || {
            let mut options = default_supertable_options().with_storage(Arc::clone(&storage));
            options.row_group_size = Some(2);
            options
        };
        {
            let table = Supertable::create(options()).expect("create");
            let mut writer = table.writer().expect("writer");
            for file in [
                &["a0", "b0"][..],
                &["a1", "b1", "c1", "d1", "e1", "f1"],
                &["a2", "b2"],
            ] {
                writer.append(&build_title_batch(file)).expect("append");
                writer.commit().expect("commit");
            }
            let deleted = ["c1", "f1", "a2", "b2"].map(lit).to_vec();
            writer
                .delete(col("title").in_list(deleted, false))
                .expect("delete");
            writer.commit().expect("commit the delete");
        }
        let budget = HeapBudget::with_budget(Some(NO_PLANNING_SHARE_BUDGET));
        let (_cache_dir, _cache, table) = opened_charged_to(options(), budget);
        budget.set_short_of_memory(false);
        let left = ["a0", "a1", "b0", "b1", "d1", "e1"];
        let plain = format!("SELECT title FROM {TABLE_NAME}");
        let (provider, _ctx, titles) = titles_of(&table, &plain).await;
        assert_eq!(provider.prepared_scan_files.files.len(), 1);
        assert_eq!(titles, left, "every deleted row is left out");
        // A filter on no index, past the share too.
        let filtered = format!("SELECT title FROM {TABLE_NAME} WHERE right(title, 1) = '1'");
        let (provider, _ctx, titles) = titles_of(&table, &filtered).await;
        assert_eq!(provider.prepared_scan_files.files.len(), 1);
        assert_eq!(
            titles,
            ["a1", "b1", "d1", "e1"],
            "the filter over the left rows"
        );
        let count = format!(
            "SELECT arrow_cast(COUNT(*), 'LargeUtf8') FROM {TABLE_NAME} WHERE length(title) = 2"
        );
        assert_eq!(titles_of(&table, &count).await.2, ["6"], "the count");
        let last = format!("SELECT MAX(title) FROM {TABLE_NAME}");
        assert_eq!(titles_of(&table, &last).await.2, ["e1"], "the last title");
        // Each file split into ranges across partitions, each range keeping the row selection.
        let reader = table.reader().expect("reader");
        let split = [
            "SET datafusion.execution.target_partitions = 4",
            "SET datafusion.optimizer.repartition_file_min_size = 1",
        ];
        let provider = Arc::new(SupertableProvider::new(
            reader.sql_schemas().scan().clone(),
            &reader,
        ));
        assert_eq!(
            titles_from(&table, provider, &split, &plain).await.1,
            left,
            "split across partitions"
        );
        // With deletes read once per statement, as a count over ranges reads them.
        let once = Arc::new(
            SupertableProvider::new(reader.sql_schemas().scan().clone(), &reader)
                .reading_tombstones_once(),
        );
        assert_eq!(
            titles_from(&table, once, &[], &plain).await.1,
            left,
            "deletes read once"
        );
    }

    /// A superfile carrying a full-text index is handed to a scan as its row
    /// groups alone, so a scan split across partitions by byte range splits
    /// the rows and not the index past them; one carrying no index is handed
    /// whole.
    #[test]
    fn a_full_text_superfile_is_handed_as_its_row_groups() {
        use crate::{superfile::builder::SuperfileBuilder, supertable::writer::builder_options_of};
        for indexed in [true, false] {
            let fts = match indexed {
                true => vec![FtsConfig::new("title")],
                false => Vec::new(),
            };
            let options =
                SupertableOptions::new(crate::test_helpers::schema_id_title(), fts, vec![])
                    .expect("options");
            let table = Supertable::create(options).expect("create");
            let manifest = table.reader().expect("reader").manifest().clone();
            let titles: Vec<String> = (0..200)
                .map(|i| format!("word{i} other{}", i % 7))
                .collect();
            let ids = arrow_array::Decimal128Array::from_iter_values(1..=200)
                .with_precision_and_scale(38, 0)
                .expect("ids");
            let batch = RecordBatch::try_new(
                manifest.scalar_schema(),
                vec![
                    Arc::new(ids),
                    Arc::new(LargeStringArray::from_iter_values(titles.iter())),
                ],
            )
            .expect("batch");
            let mut builder =
                SuperfileBuilder::new(builder_options_of(&manifest)).expect("builder");
            builder.add_batch(&batch, &[]).expect("add_batch");
            let bytes = Bytes::from(builder.finish().expect("finish"));
            let size = bytes.len() as u64;
            let reader =
                SuperfileReader::open_with(bytes, manifest.options.superfile_open_options())
                    .expect("open");
            let meta = reader.parquet_metadata();
            let last_chunk_end = meta
                .row_groups()
                .iter()
                .flat_map(|row_group| row_group.columns())
                .map(|chunk| chunk.byte_range().0 + chunk.byte_range().1)
                .max()
                .expect("a column chunk");
            match indexed {
                true => {
                    assert_eq!(
                        rows_end(&reader, &meta),
                        Some(last_chunk_end),
                        "handed as its row groups"
                    );
                    assert!(last_chunk_end < size, "the index lies past the row groups");
                }
                false => assert_eq!(rows_end(&reader, &meta), None, "handed whole"),
            }
        }
    }

    /// Planning opens a file it leaves to the scan only when the file has deleted rows, and then
    /// keeps its row group sizes and deletes, and the tier of the open.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_left_file_is_opened_only_for_its_deletes() {
        // Two files of two rows, a row deleted from the second.
        // This test pins what `left_file` returns for each.
        let storage_dir = TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(storage_dir.path()).expect("provider"));
        let options = || default_supertable_options().with_storage(Arc::clone(&storage));
        {
            let table = Supertable::create(options()).expect("create");
            let mut writer = table.writer().expect("writer");
            for file in [["a0", "b0"], ["a1", "b1"]] {
                writer.append(&build_title_batch(&file)).expect("append");
                writer.commit().expect("commit");
            }
            writer.delete(col("title").eq(lit("b1"))).expect("delete");
            writer.commit().expect("commit the delete");
        }
        let (_cache_dir, _cache, table) =
            opened_charged_to(options(), HeapBudget::with_budget(None));
        let provider = provider_of(&table);
        let now = Instant::now();
        let mut kept = 0;
        for entry in &provider.manifest().superfiles {
            let deleted = provider
                .deleted_rows(entry.superfile_id, now)
                .expect("deletes");
            match provider.left_file(entry, now).await.expect("left") {
                PlanningOpen::Left {
                    opened: None,
                    deletes: None,
                } => assert!(deleted.is_empty(), "a file with deletes is opened"),
                PlanningOpen::Left {
                    opened: Some(_),
                    deletes: Some(deletes),
                } => {
                    assert_eq!(&*deletes.row_counts, [2], "its row group sizes");
                    assert_eq!(deletes.tombstones, deleted, "its deletes");
                    kept += 1;
                }
                _ => panic!("a left file is opened, and tallied, exactly when it has deletes"),
            }
        }
        assert_eq!(kept, 1, "one file has deletes");
    }

    /// Three files of two rows, a row deleted from each, read through storage that records each
    /// ranged read.
    fn table_of_left_files() -> (TempDir, TempDir, Arc<RecordingStorage>, Supertable) {
        let storage_dir = TempDir::new().expect("tempdir");
        let local: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(storage_dir.path()).expect("provider"));
        let recording = RecordingStorage::over(local);
        let storage: Arc<dyn StorageProvider> = recording.clone();
        let options = || default_supertable_options().with_storage(Arc::clone(&storage));
        {
            let table = Supertable::create(options()).expect("create");
            let mut writer = table.writer().expect("writer");
            for file in 0..MIXED_DELETE_FILES {
                writer
                    .append(&build_title_batch(&[
                        &format!("a{file}"),
                        &format!("b{file}"),
                    ]))
                    .expect("append");
                writer.commit().expect("commit");
            }
            writer.delete(col("title").gt_eq(lit("b"))).expect("delete");
            writer.commit().expect("commit the delete");
        }
        let (cache_dir, _cache, table) =
            opened_charged_to(options(), HeapBudget::with_budget(None));
        (storage_dir, cache_dir, recording, table)
    }

    /// `entry` as a manifest that does not carry the file's open bytes records it, so opening the
    /// file reads them from storage.
    fn without_open_bytes(entry: &SuperfileEntry) -> Arc<SuperfileEntry> {
        let mut entry = entry.clone();
        if let Some(offsets) = entry.subsection_offsets.as_mut() {
            offsets.open_blob.clear();
        }
        Arc::new(entry)
    }

    /// Planning's open of a left file reads nothing from storage when the manifest carries the
    /// file's open bytes, and only those bytes when it does not.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_left_file_reads_from_storage_only_what_the_manifest_lacks() {
        // Two files with a deleted row each: one opened as the manifest records it, the other as a
        // manifest without its open bytes records it.
        // This test pins the requests a left file costs planning: none, or its open ranges.
        let (_storage_dir, _cache_dir, recording, table) = table_of_left_files();
        let provider = provider_of(&table);
        let now = Instant::now();
        let entries = provider.manifest().superfiles.clone();
        let reads_of =
            |entry: &SuperfileEntry, from| recording.ranges_of_since(&entry.storage_path(), from);
        let from = recording.n_ranges();
        provider.left_file(&entries[0], now).await.expect("left");
        assert!(
            reads_of(&entries[0], from).is_empty(),
            "the manifest's open bytes serve the open"
        );
        let bare = without_open_bytes(&entries[1]);
        let offsets = bare.subsection_offsets.as_ref().expect("offsets");
        let open_ranges = 1 + offsets.fts_open_ranges.len() + offsets.vec_open_ranges.len();
        let from = recording.n_ranges();
        provider.left_file(&bare, now).await.expect("left");
        assert_eq!(
            reads_of(&bare, from).len(),
            open_ranges,
            "the open reads its tail and its open ranges, once each"
        );
    }

    /// A left file whose open fails fails planning, rather than leaving its deleted rows in.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_left_file_whose_open_fails_fails_planning() {
        // A file with a deleted row whose object is gone, opened as a manifest without its open
        // bytes records it, so the open has to read the object.
        let (_storage_dir, _cache_dir, recording, table) = table_of_left_files();
        let provider = provider_of(&table);
        let bare = without_open_bytes(&provider.manifest().superfiles[0]);
        recording
            .delete(&bare.storage_path())
            .await
            .expect("remove the object");
        assert!(
            provider.left_file(&bare, Instant::now()).await.is_err(),
            "the failed open is an error"
        );
    }

    /// A statement dropped while planning opens a left file stops that open: nothing of the file
    /// is kept.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_left_file_open_stops_with_its_statement() {
        // A file with a deleted row opened as a manifest without its open bytes records it, its
        // first read held until the open is dropped, and then let go.
        // This test pins that the open runs only while planning waits for it: run on, it would
        // keep the file's reader.
        let (_storage_dir, _cache_dir, recording, table) = table_of_left_files();
        let provider = provider_of(&table);
        let bare = without_open_bytes(&provider.manifest().superfiles[0]);
        let now = Instant::now();
        provider
            .deleted_rows(bare.superfile_id, now)
            .expect("deletes read first, so the held read is the open's");
        recording.pause_next_read();
        {
            let open = provider.left_file(&bare, now);
            tokio::pin!(open);
            let paused = async {
                while !recording.is_paused() {
                    tokio::time::sleep(Duration::from_millis(5)).await;
                }
            };
            tokio::select! {
                _ = &mut open => panic!("the open waits on its held read"),
                () = paused => {}
            }
        }
        recording.resume();
        tokio::time::sleep(Duration::from_millis(100)).await;
        let resident = superfile_reader_in_memory(
            &provider.store,
            provider.disk_cache.as_ref(),
            provider.manifest.options.storage.as_ref(),
            &bare.uri,
            &bare.storage_path(),
            ReadIntent::Stream,
        );
        assert!(
            resident.is_none(),
            "the dropped open kept the file's reader"
        );
    }

    /// A file planning already prepared, or one whose size the manifest does not record, is never
    /// left to the scan.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn only_an_unprepared_file_of_known_size_is_left_to_the_scan() {
        // Three files, none deleted from.
        //  - an unprepared file of known size may be left to the scan;
        //  - once prepared, it is not: the scan would open it a second time;
        //  - a file from an older writer, with no size in the manifest, is not: the scan is handed
        //    each file it opens with its size.
        // This test pins the two checks that keep a file in planning past its share.
        let (_storage, _cache_dir, _cache, table, _) =
            table_charged_to(HeapBudget::with_budget(None));
        let provider = provider_of(&table);
        let first = Arc::clone(&provider.manifest().superfiles[0]);
        assert!(provider.left_to_scan(&first));
        provider
            .prepared_scan_file(Arc::clone(&first))
            .await
            .expect("prepare");
        assert!(!provider.left_to_scan(&first), "prepared");
        let no_size = SuperfileEntry {
            subsection_offsets: None,
            ..provider.manifest().superfiles[1].as_ref().clone()
        };
        assert!(!provider.left_to_scan(&no_size), "size unknown");
    }

    /// A table that keeps decoded columns opens every file in planning, whatever its share.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_table_keeping_decoded_columns_opens_every_file_in_planning() {
        // Three files, a planning share of nothing, a cache of decoded columns, and a plain scan.
        // This test pins that the kept columns, read through each file's reader at planning, keep
        // every file there.
        let (_storage, _measure_dir, _measure_cache, _measured, storage) =
            table_charged_to(HeapBudget::with_budget(None));
        let mut options = default_supertable_options().with_storage(storage);
        options.decoded_columns = Some(Arc::new(DecodedColumnCache::new(DECODED_KEPT_BYTES)));
        let budget = HeapBudget::with_budget(Some(NO_PLANNING_SHARE_BUDGET));
        let (_cache_dir, _cache, table) = opened_charged_to(options, budget);
        budget.set_short_of_memory(false);
        let plain = format!("SELECT title FROM {TABLE_NAME}");
        let (provider, _ctx, titles) = titles_of(&table, &plain).await;
        assert_eq!(titles, budget_test_titles());
        assert_eq!(provider.prepared_scan_files.files.len(), BUDGET_TEST_FILES);
    }

    /// A table that keeps decoded columns downloads the files its scan decodes, as any other.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_table_keeping_decoded_columns_downloads_the_files_its_scan_decodes() {
        // Three files, a cache that holds them, a cache of decoded columns, and a plain scan,
        // which decodes each file's row groups into the kept columns rather than through a
        // Parquet scan. Once the statement ends, every file is on disk whole.
        // This test pins that decoding a row group for the kept columns starts the download.
        let (_storage, _measure_dir, _measure_cache, _measured, storage) =
            table_charged_to(HeapBudget::with_budget(None));
        let mut options = default_supertable_options().with_storage(storage);
        options.decoded_columns = Some(Arc::new(DecodedColumnCache::new(DECODED_KEPT_BYTES)));
        let (_cache_dir, cache, table) = opened_charged_to(options, HeapBudget::with_budget(None));
        let plain = format!("SELECT title FROM {TABLE_NAME}");
        let (provider, ctx, titles) = titles_of(&table, &plain).await;
        assert_eq!(titles, budget_test_titles());
        drop(ctx);
        drop(provider);
        cache
            .wait_until_fills_settled(PROMOTE_TIMEOUT)
            .await
            .expect("downloads settle");
        assert_eq!(lazy_entries(&cache), 0, "every file decoded is downloaded");
    }

    /// A file the scan opens starts no download of the whole file: the scan reads it once, so a
    /// copy on disk would cost its bytes twice.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_file_the_scan_opens_starts_no_download() {
        // Three files, a planning share of nothing, memory to spare, a plain scan.
        //  - planning opens the first file, and the scan reading its rows starts its download;
        //  - the scan opens the other two, which start none;
        //  - once the statement ends (a download waits while a statement holds its file), the
        //    first file lands and the other two stay unfetched.
        // This test pins the scan's opens to a stream that leaves nothing on disk.
        let budget = HeapBudget::with_budget(Some(NO_PLANNING_SHARE_BUDGET));
        let (_storage, _cache_dir, cache, table, _) = table_charged_to(budget);
        budget.set_short_of_memory(false);
        let plain = format!("SELECT title FROM {TABLE_NAME}");
        let (provider, ctx, titles) = titles_of(&table, &plain).await;
        assert_eq!(titles, budget_test_titles());
        drop(ctx);
        drop(provider);
        cache
            .wait_until_fills_settled(PROMOTE_TIMEOUT)
            .await
            .expect("downloads settle");
        assert_eq!(
            lazy_entries(&cache),
            BUDGET_TEST_FILES - 1,
            "only the file planning opened was downloaded"
        );
    }

    /// A file already on disk whole counts toward the share as any other does: the cache lets its
    /// reader go once no statement holds it, so a statement holding it keeps its footer.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn files_already_on_disk_whole_count_toward_the_planning_share() {
        // Three files, a share one byte past the first file's metadata, one open at a time.
        //  - an index statement opens all three in planning, and their downloads land;
        //  - a plain scan then prepares the first two, the second filling the share, and leaves
        //    the third to its scan;
        //  - the answer has every row.
        // This test pins that mapped files count: uncounted, planning would hold every footer of
        // a table whose files all fit the disk.
        let (_storage, _cache_dir, _cache, measured, storage) =
            table_charged_to(HeapBudget::with_budget(None));
        let provider = provider_of(&measured);
        let first = Arc::clone(&provider.manifest().superfiles[0]);
        let first_bytes = provider
            .prepared_scan_file(first)
            .await
            .expect("prepare")
            .metadata_bytes();
        let budget = HeapBudget::with_budget(Some((first_bytes + 1) * BUDGET_PER_PLANNING_SHARE));
        let options = default_supertable_options()
            .with_storage(storage)
            .with_superfiles_in_flight(1);
        let (_cache_dir, cache, table) = opened_charged_to(options, budget);
        budget.set_short_of_memory(false);
        let indexed = format!("SELECT title FROM {TABLE_NAME} WHERE title ILIKE '%file%'");
        drop(titles_of(&table, &indexed).await);
        cache
            .wait_until_fills_settled(PROMOTE_TIMEOUT)
            .await
            .expect("downloads settle");
        assert_eq!(lazy_entries(&cache), 0, "every file is mapped whole");
        let plain = format!("SELECT title FROM {TABLE_NAME}");
        let (provider, _ctx, titles) = titles_of(&table, &plain).await;
        assert_eq!(titles, budget_test_titles());
        assert_eq!(
            provider.prepared_scan_files.files.len(),
            BUDGET_TEST_FILES - 1,
            "the scan opened the third"
        );
    }

    /// Short of memory, a long scan lets go of the files it finished as it opens later ones, not
    /// only when the statement ends.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_long_scan_short_of_memory_lets_finished_files_go_before_it_ends() {
        // Eight files read one after another, a planning share of nothing, short of memory.
        //  - planning opens the first file; the scan opens the rest in turn;
        //  - each open past the budget drops files earlier ones finished with;
        //  - after the scan, with the statement still open, fewer files are cached than it read.
        // This test pins the pass a scan's opens run, which a table of tens of thousands of files
        // needs to stay inside its budget.
        let storage_dir = TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(storage_dir.path()).expect("provider"));
        let options = || {
            default_supertable_options()
                .with_storage(Arc::clone(&storage))
                .with_superfiles_in_flight(LONG_SCAN_IN_FLIGHT)
        };
        {
            let table = Supertable::create(options()).expect("create");
            for file in 0..LONG_SCAN_FILES {
                let mut writer = table.writer().expect("writer");
                writer
                    .append(&build_title_batch(&[&format!("file {file}")]))
                    .expect("append");
                writer.commit().expect("commit");
            }
        }
        let budget = HeapBudget::with_budget(Some(NO_PLANNING_SHARE_BUDGET));
        let (_cache_dir, cache, table) = opened_charged_to(options(), budget);
        budget.set_short_of_memory(true);
        let reader = table.reader().expect("reader");
        let ctx = statement_over(&table, &reader);
        ctx.sql("SET datafusion.execution.target_partitions = 1")
            .await
            .expect("plan")
            .collect()
            .await
            .expect("one partition");
        let rows: usize = ctx
            .sql(&format!("SELECT title FROM {TABLE_NAME}"))
            .await
            .expect("plan")
            .collect()
            .await
            .expect("run")
            .iter()
            .map(RecordBatch::num_rows)
            .sum();
        assert_eq!(rows, LONG_SCAN_FILES);
        assert!(
            cache.stats().n_entries < LONG_SCAN_FILES as u64,
            "{} of {LONG_SCAN_FILES} files still cached",
            cache.stats().n_entries
        );
        drop(ctx);
    }

    /// The memory a statement's files keep goes back to the budget when the last statement holding
    /// them ends, not before.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_statement_end_drops_metadata_over_budget_once_no_statement_holds_it() {
        // Three files, a cache whose budget is one byte under their parsed footers, and two
        // statements that scan them all.
        //  - while either statement holds the files, every entry stays, counted at its footer;
        //  - when the first ends, the second still holds them: nothing goes;
        //  - when the second ends, one entry goes and its count with it.
        // This test pins the end-of-statement pass and that it never drops what a statement holds.
        let (_storage, _measure_dir, _measure_cache, measured, storage) =
            table_charged_to(HeapBudget::with_budget(None));
        let provider = provider_of(&measured);
        let mut footers = 0;
        for entry in &provider.manifest().superfiles {
            let prepared = provider
                .prepared_scan_file(Arc::clone(entry))
                .await
                .expect("prepare");
            footers += parsed_bytes(&prepared);
        }
        let budget = HeapBudget::with_budget(Some(footers - 1));
        let options = default_supertable_options().with_storage(storage);
        let (_cache_dir, cache, table) = opened_charged_to(options, budget);
        let reader = table.reader().expect("reader");
        let first = scan_all(statement_over(&table, &reader)).await;
        let second = scan_all(statement_over(&table, &reader)).await;
        let charged = budget.charged();
        assert_eq!(charged, footers, "every opened file is charged its footer");
        let cached = cache.stats().n_entries;

        drop(first);
        assert_eq!(
            cache.stats().n_entries,
            cached,
            "the second still holds them"
        );
        assert_eq!(budget.charged(), charged);

        drop(second);
        assert_eq!(
            cache.stats().n_entries,
            cached - 1,
            "no statement holds them: one byte over budget, one goes"
        );
        let left = budget.charged();
        assert!(
            left < charged && left > 0,
            "its count goes with it: {left} of {charged}"
        );
    }

    /// What a reader keeps decoded is charged exactly: its parsed footer, plus the scan footer
    /// when it keeps a derived one of its own; a scan footer derived for one statement alone goes
    /// with that statement and is not charged.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_reader_is_charged_its_footer_and_the_scan_footer_it_keeps() {
        // The NaN table behind a cache: its NaN-free files share the parsed footer with the scan,
        // and its NaN file's reader keeps a derived one. Then a fresh cache over the same table,
        // and the NaN file's entry with its statistics unreadable: its scan footer is derived for
        // the statement alone.
        let dir = TempDir::new().expect("tempdir");
        drop(nan_table(&dir));
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let budget = HeapBudget::with_budget(Some(u64::MAX));
        let (_cache_dir, _cache, table) =
            opened_charged_to(nan_options(Arc::clone(&storage)), budget);
        let provider = provider_of(&table);
        for entry in &provider.manifest().superfiles {
            let (prepared, charged) = charged_preparing(&provider, budget, Arc::clone(entry)).await;
            let parsed = prepared.reader.parquet_metadata();
            if entry.n_docs == NAN_FILE_ROWS as u64 {
                assert!(!Arc::ptr_eq(&prepared.footer, &parsed), "kept, derived");
                let kept = (parsed.memory_size() + prepared.footer.memory_size()) as u64;
                assert_eq!(charged, kept, "parsed and kept footers");
            } else {
                assert!(Arc::ptr_eq(&prepared.footer, &parsed), "shared");
                assert_eq!(charged, parsed_bytes(&prepared), "the shared footer once");
            }
        }

        let budget = HeapBudget::with_budget(Some(u64::MAX));
        let (_cache_dir, _cache, table) = opened_charged_to(nan_options(storage), budget);
        let provider = provider_of(&table);
        let mut entry = provider
            .manifest()
            .superfiles
            .iter()
            .find(|entry| entry.n_docs == NAN_FILE_ROWS as u64)
            .map(|entry| SuperfileEntry::clone(entry))
            .expect("the NaN superfile");
        entry.scalar_stats = ScalarStats::Unavailable;
        let (prepared, charged) = charged_preparing(&provider, budget, Arc::new(entry)).await;
        assert!(
            !Arc::ptr_eq(&prepared.footer, &prepared.reader.parquet_metadata()),
            "derived for the statement"
        );
        assert_eq!(charged, parsed_bytes(&prepared), "the parsed footer alone");
    }

    /// A file mapped whole from local disk is counted at its scan: memory pressure can let its
    /// metadata go, keeping its copy on disk.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_file_mapped_whole_is_counted_at_its_scan() {
        // Three files loaded whole, so mapped from local disk, then one scan that finds them.
        // This test pins that the files that can leave count against the budget, mapped ones
        // included.
        let budget = HeapBudget::with_budget(None);
        let (_storage, _cache_dir, cache, table, storage) = table_charged_to(budget);
        let reader = table.reader().expect("reader");
        let mut files = Vec::new();
        for entry in &reader.manifest().superfiles {
            let file = cache
                .reader_synchronous_with_storage(
                    &entry.uri,
                    &entry.storage_path(),
                    Arc::clone(&storage),
                )
                .await
                .expect("load whole");
            files.push(file);
        }
        assert_eq!(budget.charged(), 0, "nothing counted before SQL");
        let _done = scan_all(statement_over(&table, &reader)).await;
        let footers: u64 = files
            .iter()
            .map(|file| file.parquet_metadata().memory_size() as u64)
            .sum();
        assert_eq!(budget.charged(), footers, "counted at the scan");
    }

    /// A file a landing counted before any scan, without its page index, is topped up to its
    /// indexed footer by its first scan.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_file_counted_at_landing_is_topped_up_by_its_first_scan() {
        // Three files mapped whole and counted as a landing counts them, footer only, then one
        // scan, which loads their page index.
        // This test pins that the page index a scan adds after a landing's count is counted, as
        // the first scan of a file no landing counted counts it.
        let budget = HeapBudget::with_budget(None);
        let (_storage, _cache_dir, cache, table, storage) = table_charged_to(budget);
        let reader = table.reader().expect("reader");
        let mut files = Vec::new();
        for entry in &reader.manifest().superfiles {
            let file = cache
                .reader_synchronous_with_storage(
                    &entry.uri,
                    &entry.storage_path(),
                    Arc::clone(&storage),
                )
                .await
                .expect("load whole");
            cache.count_footer(&entry.uri, &file);
            files.push(file);
        }
        let landed: u64 = files.iter().map(|file| file.footer_heap_bytes()).sum();
        assert_eq!(budget.charged(), landed, "counted at landing, footer only");
        let _done = scan_all(statement_over(&table, &reader)).await;
        let indexed: u64 = files
            .iter()
            .map(|file| file.parquet_metadata().memory_size() as u64)
            .sum();
        assert!(indexed > landed, "the scan loaded the page index");
        assert_eq!(budget.charged(), indexed, "topped up at the scan");
    }

    /// A file held whole in memory, found resident by its first scan, is counted then: it can leave.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_file_held_whole_in_memory_is_counted_at_its_first_scan() {
        // Three files cached whole in memory (as a hybrid fill's first copy is, before it is
        // mapped) whose readers load their page index before any SQL, as a search's row fetch
        // does, then one scan, which finds them resident.
        // This test pins that the resident files that can leave count against the budget.
        let budget = HeapBudget::with_budget(None);
        let (_storage, _cache_dir, cache, table, storage) = table_charged_to(budget);
        let reader = table.reader().expect("reader");
        let mut files = Vec::new();
        for entry in &reader.manifest().superfiles {
            let (bytes, _) = storage.get(&entry.storage_path()).await.expect("get");
            let file = Arc::new(SuperfileReader::open(bytes).expect("open"));
            file.parquet_metadata_with_page_index()
                .await
                .expect("page index");
            cache_buffered(&cache, entry.uri, Arc::clone(&file));
            files.push(file);
        }
        assert_eq!(budget.charged(), 0, "nothing counted before SQL");
        let _done = scan_all(statement_over(&table, &reader)).await;
        let footers: u64 = files
            .iter()
            .map(|file| file.parquet_metadata().memory_size() as u64)
            .sum();
        assert_eq!(budget.charged(), footers, "counted at the first scan");
    }

    /// A scan footer a reader keeps is counted when a statement first derives it, even after an
    /// earlier statement counted the parsed footer without it.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_scan_footer_kept_after_the_first_scan_is_counted_when_derived() {
        // The NaN table's NaN file behind one cache: first prepared with its statistics unreadable
        // (the parsed footer alone is counted), then by a second statement that reads them and
        // keeps a derived scan footer on the same reader.
        // This test pins that a footer kept later is counted, not left out by the first count.
        let dir = TempDir::new().expect("tempdir");
        drop(nan_table(&dir));
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let budget = HeapBudget::with_budget(Some(u64::MAX));
        let (_cache_dir, _cache, table) = opened_charged_to(nan_options(storage), budget);
        let first = provider_of(&table);
        let nan = first
            .manifest()
            .superfiles
            .iter()
            .find(|entry| entry.n_docs == NAN_FILE_ROWS as u64)
            .map(|entry| SuperfileEntry::clone(entry))
            .expect("the NaN superfile");
        let mut blind = nan.clone();
        blind.scalar_stats = ScalarStats::Unavailable;
        let (prepared, parsed) = charged_preparing(&first, budget, Arc::new(blind)).await;
        assert_eq!(parsed, parsed_bytes(&prepared), "the parsed footer alone");
        let second = provider_of(&table);
        let (kept, more) = charged_preparing(&second, budget, Arc::new(nan)).await;
        assert!(
            !Arc::ptr_eq(&kept.footer, &kept.reader.parquet_metadata()),
            "kept, derived"
        );
        assert_eq!(
            more,
            kept.footer.memory_size() as u64,
            "the kept footer, when derived"
        );
    }

    /// How long a test waits for a statement before it counts as hung.
    const STATEMENT_DEADLINE: Duration = Duration::from_secs(60);

    /// A table's cached SQL context holds its files between statements. Short of memory with them
    /// over budget, the pass drops the context; a statement still running on its own copy keeps its
    /// files until it ends.
    #[test]
    fn a_cached_context_over_budget_is_dropped_but_a_running_statement_keeps_its_files() {
        // Three files read through the table's cached context with room to spare, a budget of one
        // byte; then, short of memory, a pass while a statement still runs on its own copy.
        //  - the pass drops the cached context, and the running statement keeps every file;
        //  - when that statement ends, its files go;
        //  - the next statement still returns every row.
        // This test pins that a cached context cannot hold memory past the budget, and that
        // dropping it never takes files from a running statement.
        let budget = HeapBudget::with_budget(Some(1));
        let (_storage, _cache_dir, cache, table, _) = table_charged_to(budget);
        let reader = table.reader().expect("reader");
        budget.set_short_of_memory(false);
        // An `ILIKE` the dictionary answers: planning opens and holds every file whatever the
        // budget, where a plain scan past its planning share leaves files to its scan.
        reader
            .query_sql("SELECT title FROM supertable WHERE title ILIKE '%file%'")
            .expect("first statement");
        let running = reader
            .sql_session_context()
            .expect("a running statement's context");
        let files = cache.stats().n_entries;
        assert_eq!(
            files, BUDGET_TEST_FILES as u64,
            "the cached context holds every file"
        );

        budget.set_short_of_memory(true);
        budget.release_over_budget();
        assert!(
            reader
                .sql_session_cache()
                .lock()
                .expect("session")
                .is_none(),
            "the cached context is dropped"
        );
        assert_eq!(
            cache.stats().n_entries,
            files,
            "the running statement keeps its files"
        );

        drop(running);
        assert_eq!(cache.stats().n_entries, 0, "its files go when it ends");
        let rows: usize = reader
            .query_sql("SELECT title FROM supertable")
            .expect("next statement")
            .iter()
            .map(RecordBatch::num_rows)
            .sum();
        assert_eq!(rows, BUDGET_TEST_FILES, "on a new context");
    }

    /// A commit replaces a table's cached context and plans, and with held files over budget the
    /// pass that follows drops every table's cached sessions, this one's included.
    #[test]
    fn replacing_a_cached_context_lets_the_pass_take_the_tables_locks() {
        // Two handles on one table and cache, a budget of one byte. With room to spare, the first
        // runs a statement and keeps its context (its files held, over budget) and the second reads
        // and commits; then, short of memory, the second reads again.
        // This test pins that the statement after the commit finishes: the pass it starts never
        // waits on a lock its own table holds.
        let budget = HeapBudget::with_budget(Some(1));
        let (_storage, _cache_dir, cache, first, storage) = table_charged_to(budget);
        budget.set_short_of_memory(false);
        let first_reader = first.reader().expect("reader");
        first_reader
            .query_sql("SELECT title FROM supertable")
            .expect("first");
        let _held = first_reader.sql_session_context().expect("held context");
        let options = default_supertable_options()
            .with_storage(storage)
            .with_disk_cache(Arc::clone(&cache));
        let second = Supertable::open(options).expect("second handle");
        second
            .reader()
            .expect("reader")
            .query_sql("SELECT title FROM supertable")
            .expect("before the commit");
        let mut writer = second.writer().expect("writer");
        writer
            .append(&build_title_batch(&["after"]))
            .expect("append");
        writer.commit().expect("commit");

        budget.set_short_of_memory(true);
        let (done, finished) = channel();
        let statement = thread::spawn(move || {
            let result = second
                .reader()
                .expect("reader")
                .query_sql("SELECT title FROM supertable")
                .map(|batches| batches.iter().map(RecordBatch::num_rows).sum::<usize>());
            let _ = done.send(result.is_ok());
        });
        assert_eq!(
            finished.recv_timeout(STATEMENT_DEADLINE),
            Ok(true),
            "the statement after the commit finishes"
        );
        statement.join().expect("statement thread");
    }

    /// A statement on a table's cached context leaves its files held by that context; over budget
    /// and short of memory, its end still lets them go.
    #[test]
    fn a_table_level_statement_over_budget_lets_its_files_go_when_it_ends() {
        // Three files read through the table's own query_sql, a budget of one byte, short.
        // This test pins that a table used only through its cached context still gets its memory
        // back at each statement end.
        let budget = HeapBudget::with_budget(Some(1));
        let (_storage, _cache_dir, cache, table, _) = table_charged_to(budget);
        let reader = table.reader().expect("reader");
        reader
            .query_sql("SELECT title FROM supertable")
            .expect("statement");
        assert_eq!(cache.stats().n_entries, 0, "its files go at its end");
    }

    /// A provider that prepared no file held none, so dropping it starts no pass.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_provider_that_prepared_no_file_starts_no_pass_when_it_drops() {
        // A table's files prepared and let go with room to spare (counted, unheld, over a budget
        // of one byte); then, short of memory, a provider over the table dropped unused.
        // This test pins that every file stays cached: only a provider that prepared files starts
        // a pass, so one built and dropped under a table's session lock starts none there.
        let budget = HeapBudget::with_budget(Some(1));
        let (_storage, _cache_dir, cache, table, _) = table_charged_to(budget);
        budget.set_short_of_memory(false);
        let provider = provider_of(&table);
        for entry in &provider.manifest().superfiles {
            provider
                .prepared_scan_file(Arc::clone(entry))
                .await
                .expect("prepare");
        }
        drop(provider);
        let files = cache.stats().n_entries;
        assert_eq!(files, BUDGET_TEST_FILES as u64, "counted and unheld");

        budget.set_short_of_memory(true);
        drop(provider_of(&table));
        assert_eq!(cache.stats().n_entries, files, "no pass ran");
    }

    /// A table-level statement that fails still runs the pass at its end.
    #[test]
    fn a_failed_table_level_statement_still_lets_its_files_go() {
        // Three files read through the table's cached context with room to spare (held by it, over
        // a budget of one byte); then, short of memory, a statement that fails.
        // This test pins that the pass runs at a statement's end whether it succeeds or not, so a
        // refused statement does not leave the cached context holding its files.
        let budget = HeapBudget::with_budget(Some(1));
        let (_storage, _cache_dir, cache, table, _) = table_charged_to(budget);
        let reader = table.reader().expect("reader");
        budget.set_short_of_memory(false);
        reader
            .query_sql("SELECT title FROM supertable")
            .expect("statement");
        assert_eq!(cache.stats().n_entries, BUDGET_TEST_FILES as u64, "held");

        budget.set_short_of_memory(true);
        let failed = reader.query_sql("SELECT no_such_column FROM supertable");
        assert!(failed.is_err(), "the statement fails");
        assert_eq!(cache.stats().n_entries, 0, "its end still lets them go");
    }

    /// A filtered statement on a handle opened without statistics prepares its files in a provider
    /// built to read them, gone at planning; over budget and short of memory, its end still lets
    /// them go, each once.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_filtered_statement_without_statistics_lets_its_files_go_when_it_ends() {
        // The NaN table opened without statistics behind a budget of one byte, short of memory,
        // and one statement whose filter makes its scan read them first. Its downloads wait until
        // it ends, so no landing runs a pass of its own before.
        //  - after it runs, its files are still cached and counted;
        //  - when it ends, every file goes but those still downloading;
        //  - those land counted and their own pass lets them go: the count is back at zero, not
        //    past it.
        // This test pins that the statement's own provider starts the pass at its end.
        let dir = TempDir::new().expect("tempdir");
        drop(nan_table(&dir));
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let budget = HeapBudget::with_budget(Some(1));
        let (_cache_dir, cache, table) =
            opened_charged_to(nan_options(storage).without_statistics(), budget);
        let downloads = hold_every_fill_slot(&cache).await;
        let reader = table.reader().expect("reader");
        assert!(!reader.manifest().statistics_loaded());
        let ctx = statement_over(&table, &reader);
        let filtered = format!("SELECT count(*) FROM {TABLE_NAME} WHERE lo < -1.0");
        ctx.sql(&filtered)
            .await
            .expect("plan")
            .collect()
            .await
            .expect("run");
        assert!(cache.stats().n_entries > 0, "its files are cached");
        assert!(budget.charged() > 0, "and counted");

        // Its block writes done first, so its end's pass keeps only files still downloading:
        // their reservations cover the downloads, and once they land the files are mapped whole,
        // in entries no statement has counted yet.
        cache.block_jobs_settled().await;
        drop(ctx);
        assert_eq!(
            reclaimable_lazy_entries(&cache),
            0,
            "its end lets go of every file it can"
        );
        drop(downloads);
        cache
            .wait_until_fills_settled(PROMOTE_TIMEOUT)
            .await
            .expect("its downloads settle");
        assert_eq!(lazy_entries(&cache), 0, "and the downloads land the rest");
        assert_eq!(budget.charged(), 0, "each once");
    }

    pub(crate) fn planned_files(reader: &SupertableReader, sql: &str) -> usize {
        // The final physical plan from `EXPLAIN VERBOSE`: the plain display lists at most 5 files a
        // group.
        let plan: String = reader
            .query_sql(&format!("EXPLAIN VERBOSE {sql}"))
            .expect("explain")
            .iter()
            .flat_map(|b| {
                let column = |i: usize| {
                    b.column(i)
                        .as_any()
                        .downcast_ref::<StringArray>()
                        .expect("plan column")
                        .clone()
                };
                let (kinds, plans) = (column(0), column(1));
                (0..plans.len())
                    .filter(move |i| kinds.value(*i) == "physical_plan")
                    .map(move |i| plans.value(i).to_owned())
            })
            .collect();
        // Each file the scan reads shows in the plan as `seg-<36-character id>`.
        let mut files: Vec<&str> = plan
            .split("seg-")
            .skip(1)
            .filter_map(|rest| rest.get(..36))
            .collect();
        files.sort_unstable();
        files.dedup();
        files.len()
    }

    fn seq_table(dir: &TempDir, files: i64, rows: i64) -> Supertable {
        seq_table_ranged(dir, files, rows, &[])
    }

    /// [`seq_table`] with `range_indexes` range-indexed.
    fn seq_table_ranged(
        dir: &TempDir,
        files: i64,
        rows: i64,
        range_indexes: &[String],
    ) -> Supertable {
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let schema = Arc::new(Schema::new(vec![
            Field::new("seq", DataType::Int64, false),
            Field::new("title", DataType::LargeUtf8, false),
        ]));
        let options =
            SupertableOptions::new(Arc::clone(&schema), vec![FtsConfig::new("title")], vec![])
                .expect("options")
                .with_storage(storage)
                .with_range_indexes(range_indexes);
        let st = Supertable::create(options).expect("create");
        // One commit per file, `seq` counting up across them, `title` "even" or "odd" by `seq`.
        for file in 0..files {
            let seqs: Vec<i64> = (file * rows..(file + 1) * rows).collect();
            let titles: Vec<&str> = seqs
                .iter()
                .map(|s| if s % 2 == 0 { "even" } else { "odd" })
                .collect();
            let batch = RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(Int64Array::from(seqs)),
                    Arc::new(LargeStringArray::from(titles)),
                ],
            )
            .expect("batch");
            let mut writer = st.writer().expect("writer");
            writer.append(&batch).expect("append");
            writer.commit().expect("commit");
        }
        st
    }

    fn seqs(reader: &SupertableReader, sql: &str) -> Vec<i64> {
        reader
            .query_sql(sql)
            .expect("sql")
            .iter()
            .flat_map(|b| {
                let seqs = b
                    .column(0)
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .expect("seq")
                    .clone();
                (0..seqs.len()).map(move |i| seqs.value(i))
            })
            .collect()
    }

    #[test]
    fn a_plain_limit_reads_only_the_superfiles_that_hold_its_rows() {
        // 4 files of 2,000 rows, before and after optimize. Deletes keep 300 rows of the oldest
        // file, which a scan reads first, and drop every 11th row.
        //  - Every `LIMIT` returns that many distinct live rows, or all of them when it is larger.
        //  - `LIMIT 10`, and a page of exactly the oldest file's live rows, read one file.
        //  - One row more reads two files, and a page of every live row reads all of them.
        // This test pins that a plain `LIMIT` opens only the files that hold its live rows.
        const LIMIT_FILES: i64 = 4;
        const LIMIT_ROWS_PER_FILE: i64 = 2000;
        const LIMIT_OLDEST_KEPT: i64 = 300;
        const LIMIT_DELETED_EVERY: i64 = 11;
        let dir = TempDir::new().expect("tempdir");
        let st = seq_table(&dir, LIMIT_FILES, LIMIT_ROWS_PER_FILE);
        st.delete(
            col("seq")
                .gt_eq(lit(LIMIT_OLDEST_KEPT))
                .and(col("seq").lt(lit(LIMIT_ROWS_PER_FILE)))
                .or((col("seq") % lit(LIMIT_DELETED_EVERY)).eq(lit(0_i64))),
        )
        .expect("delete");
        let live: Vec<i64> = (0..LIMIT_FILES * LIMIT_ROWS_PER_FILE)
            .filter(|s| {
                (*s < LIMIT_OLDEST_KEPT || *s >= LIMIT_ROWS_PER_FILE)
                    && s % LIMIT_DELETED_EVERY != 0
            })
            .collect();
        let first_live = live.iter().filter(|s| **s < LIMIT_ROWS_PER_FILE).count();
        for pass in ["appended", "optimized"] {
            if pass == "optimized" {
                st.optimize(&OptimizeOptions::default()).expect("optimize");
            }
            let reader = st.reader().expect("reader");
            let files = reader.manifest().superfiles.len();
            for limit in [
                0,
                1,
                10,
                first_live,
                first_live + 1,
                live.len(),
                live.len() + 1,
            ] {
                let sql = format!("SELECT seq FROM supertable LIMIT {limit}");
                let mut got = seqs(&reader, &sql);
                assert_eq!(got.len(), limit.min(live.len()), "{pass}: {sql}");
                got.sort_unstable();
                got.dedup();
                assert_eq!(
                    got.len(),
                    limit.min(live.len()),
                    "{pass}: {sql}: repeated rows"
                );
                assert!(
                    got.iter().all(|s| live.binary_search(s).is_ok()),
                    "{pass}: {sql}: a deleted row"
                );
            }
            let small = "SELECT seq FROM supertable LIMIT 10";
            assert_eq!(planned_files(&reader, small), 1, "{pass}: {small}");
            if pass == "appended" {
                let first = format!("SELECT seq FROM supertable LIMIT {first_live}");
                assert_eq!(planned_files(&reader, &first), 1, "{pass}: {first}");
                let more = format!("SELECT seq FROM supertable LIMIT {}", first_live + 1);
                assert_eq!(planned_files(&reader, &more), 2, "{pass}: {more}");
            }
            let every = format!("SELECT seq FROM supertable LIMIT {}", live.len());
            assert_eq!(planned_files(&reader, &every), files, "{pass}: {every}");
        }
    }

    #[test]
    fn a_limit_with_an_offset_reads_the_files_holding_both() {
        // 4 files of 100 rows; DataFusion hands the scan `LIMIT k OFFSET o` as a limit of `k + o`.
        //  - `LIMIT 10 OFFSET 85` needs 95 rows: one file.
        //  - `LIMIT 10 OFFSET 95` needs 105 rows: two files.
        // This test pins that the offset's rows count toward the files the scan opens.
        let dir = TempDir::new().expect("tempdir");
        let reader = seq_table(&dir, 4, 100).reader().expect("reader");
        for (offset, files) in [(85, 1), (95, 2)] {
            let sql = format!("SELECT seq FROM supertable LIMIT 10 OFFSET {offset}");
            let mut got = seqs(&reader, &sql);
            got.sort_unstable();
            got.dedup();
            assert_eq!(got.len(), 10, "{sql}");
            assert_eq!(planned_files(&reader, &sql), files, "{sql}");
        }
    }

    #[test]
    fn an_empty_table_and_a_zero_limit_plan_no_file() {
        // An empty table under `LIMIT 10`, and 4 files under `LIMIT 0`.
        // This test pins that both answer no rows and plan no file.
        let dir = TempDir::new().expect("tempdir");
        let empty = seq_table(&dir, 0, 0).reader().expect("reader");
        let sql = "SELECT seq FROM supertable LIMIT 10";
        assert!(seqs(&empty, sql).is_empty());
        assert_eq!(planned_files(&empty, sql), 0);
        let other = TempDir::new().expect("tempdir");
        let reader = seq_table(&other, 4, 100).reader().expect("reader");
        let sql = "SELECT seq FROM supertable LIMIT 0";
        assert!(seqs(&reader, sql).is_empty());
        assert_eq!(planned_files(&reader, sql), 0);
    }

    #[test]
    fn a_limit_past_deleted_leading_files_finds_the_first_live_rows() {
        // 7 files of 100 rows with every row of the first 4 deleted, so deletes are read in groups
        // of 1, 2 and 4 files before the count reaches live rows.
        //  - `LIMIT 10` returns 10 live rows and plans the 4 deleted files and the first live one.
        //  - `LIMIT 250` needs all 3 live files: 7 files, past the 5 a plain `EXPLAIN` lists.
        // This test pins the doubling groups and the file count past 5.
        let dir = TempDir::new().expect("tempdir");
        let st = seq_table(&dir, 7, 100);
        st.delete(col("seq").lt(lit(400_i64))).expect("delete");
        let reader = st.reader().expect("reader");
        for (limit, files) in [(10, 5), (250, 7)] {
            let sql = format!("SELECT seq FROM supertable LIMIT {limit}");
            let mut got = seqs(&reader, &sql);
            got.sort_unstable();
            got.dedup();
            assert_eq!(got.len(), limit, "{sql}");
            assert!(got.iter().all(|s| *s >= 400), "{sql}: a deleted row");
            assert_eq!(planned_files(&reader, &sql), files, "{sql}");
        }
    }

    #[test]
    fn a_limit_under_a_filter_sort_or_group_plans_every_file() {
        // 4 files of 100 rows and a `LIMIT` under `WHERE`, `ORDER BY` and `GROUP BY`.
        //  - A `text_match` is pushed down exactly, so the scan gets the limit with it: the first
        //    file holds 100 rows but only 50 pass `text_match(title, 'even')`, so the plain-limit
        //    path, which counts rows, would stop short; the exact selection's own count plans the
        //    two files its 100 matches need, and every row returned is even.
        //  - The sort and the grouping plan all 4 files.
        // This test pins that none of them takes the plain-limit path.
        let dir = TempDir::new().expect("tempdir");
        let reader = seq_table(&dir, 4, 100).reader().expect("reader");
        for (sql, rows, files) in [
            (
                "SELECT seq FROM supertable WHERE text_match(title, 'even') LIMIT 100",
                100,
                2,
            ),
            ("SELECT seq FROM supertable ORDER BY seq LIMIT 10", 10, 4),
            ("SELECT seq FROM supertable GROUP BY seq LIMIT 10", 10, 4),
        ] {
            assert_eq!(seqs(&reader, sql).len(), rows, "{sql}");
            assert_eq!(planned_files(&reader, sql), files, "{sql}");
        }
        let even = seqs(
            &reader,
            "SELECT seq FROM supertable WHERE text_match(title, 'even') LIMIT 100",
        );
        assert!(even.iter().all(|s| s % 2 == 0), "{even:?}");
    }

    /// Commits of the keyword table, a file each.
    const KEYWORD_FILES: usize = 3;
    /// Rows in each file of the keyword table.
    const KEYWORD_FILE_ROWS: usize = 12;
    /// The keyword column's values, a row each in turn, but for [`KEYWORD_ASKED_ROW`].
    const KEYWORD_VALUES: [&str; 3] = ["info", "warn", "error"];
    /// The value the keyword equality asks for: rare, so that without the column's value counts
    /// the equality is answered exactly from the postings ([`POSTINGS_MAX_ROW_SHARE`]).
    const KEYWORD_ASKED: &str = "rare";
    /// The one row holding [`KEYWORD_ASKED`].
    const KEYWORD_ASKED_ROW: i64 = 7;

    /// The keyword table's options over `storage`: `kw` a keyword column.
    fn keyword_options(storage: Arc<dyn StorageProvider>) -> SupertableOptions {
        let schema = Arc::new(Schema::new(vec![
            Field::new("n", DataType::Int64, false),
            Field::new("kw", DataType::LargeUtf8, false),
        ]));
        SupertableOptions::new(
            schema,
            vec![FtsConfig::new("kw").analyzer(Analyzer::Keyword)],
            vec![],
        )
        .expect("options")
        .with_storage(storage)
    }

    /// Write the keyword table to `storage`, a part per file, and return the `n` of the rows
    /// whose `kw` is [`KEYWORD_ASKED`], in order.
    fn write_keyword_table(storage: &Arc<dyn StorageProvider>) -> Vec<i64> {
        let table = Supertable::create(keyword_options(Arc::clone(storage))).expect("create");
        let schema = table.schema();
        let mut expected = Vec::new();
        for file in 0..KEYWORD_FILES {
            let first = (file * KEYWORD_FILE_ROWS) as i64;
            let rows: Vec<i64> = (first..first + KEYWORD_FILE_ROWS as i64).collect();
            let values: Vec<&str> = rows
                .iter()
                .map(|&n| match n {
                    KEYWORD_ASKED_ROW => KEYWORD_ASKED,
                    n => KEYWORD_VALUES[n as usize % KEYWORD_VALUES.len()],
                })
                .collect();
            expected.extend(
                rows.iter()
                    .zip(&values)
                    .filter(|&(_, &value)| value == KEYWORD_ASKED)
                    .map(|(&n, _)| n),
            );
            let batch = RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(Int64Array::from(rows)),
                    Arc::new(LargeStringArray::from(values)),
                ],
            )
            .expect("batch");
            let mut writer = table.writer().expect("writer");
            writer.append(&batch).expect("append");
            writer.commit().expect("commit");
        }
        expected
    }

    /// The pushdown and the scan judge a keyword equality alike when its value counts cannot be
    /// read at the pushdown and can again by the scan. Whether the equality is exact turns on
    /// those counts: if the scan judged it apart, the pushdown would drop the filter as exact
    /// while the scan leaves it to a filter that is not there. The provider keeps the pushdown's
    /// answer, so the scan reuses it rather than read the counts again.
    #[test]
    fn pushdown_and_scan_agree_on_a_keyword_equality_whose_counts_read_failed() {
        let dir = TempDir::new().expect("tempdir");
        let local: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let expected = write_keyword_table(&local);
        let faults = FaultStorage::wrap(Arc::clone(&local));
        let table = Supertable::open(keyword_options(
            Arc::clone(&faults) as Arc<dyn StorageProvider>
        ))
        .expect("open");
        let rt = query_runtime();
        let provider = provider_of(&table);
        let entries = rt
            .block_on(provider.manifest().get_all_superfiles_loaded())
            .expect("entries");
        let filter = col("kw").eq(lit(KEYWORD_ASKED));

        // Pushed down while no statistics group reads.
        faults.fail(FaultOp::Get, MANIFEST_SUMMARIES_DIR, usize::MAX);
        faults.fail(FaultOp::GetRange, MANIFEST_SUMMARIES_DIR, usize::MAX);
        let pushed = rt
            .block_on(async { provider.supports_filters_pushdown(&[&filter]) })
            .expect("pushdown");
        assert!(faults.fired() > 0, "the counts' read failed");
        assert!(
            provider.scalar_value_counts.contains_key("kw"),
            "the pushdown's answer is kept for the scan"
        );
        // Scanned once they read again, as after the retry wait.
        faults.clear();
        assert!(
            entries.iter().all(|entry| entry.scalar_stats.readable()),
            "storage serves them again"
        );
        let ctx = SessionContext::new();
        let n = provider.schema().index_of("n").expect("n");
        let mut got: Vec<i64> = rt.block_on(async {
            let plan = provider
                .scan(&ctx.state(), Some(&[n]), from_ref(&filter), None)
                .await
                .expect("scan");
            // What the pushdown left inexact, the plan filters above the scan.
            let rows = collect(plan, ctx.task_ctx()).await.expect("rows");
            let exact = matches!(pushed[0], TableProviderFilterPushDown::Exact);
            rows.iter()
                .flat_map(|batch| {
                    batch
                        .column(0)
                        .as_any()
                        .downcast_ref::<Int64Array>()
                        .expect("n")
                        .values()
                        .to_vec()
                })
                .filter(|n| exact || expected.contains(n))
                .collect()
        });
        got.sort_unstable();
        assert_eq!(got, expected, "pushdown {:?}", pushed[0]);
        assert!(
            provider
                .scalar_value_counts
                .get("kw")
                .is_some_and(|counts| counts.is_none()),
            "the scan reused the pushdown's answer"
        );
        assert!(
            matches!(pushed[0], TableProviderFilterPushDown::Exact),
            "a rare value with no counts is pushed down exact"
        );
    }

    /// A scan footer derived while a statistics group read from storage failed is not kept on
    /// the superfile's reader: once the group reads again, the next provider derives the footer
    /// from the bounds and keeps that one, rather than share the footer derived without them.
    #[test]
    fn a_scan_footer_derived_over_an_unreadable_group_is_not_kept() {
        let dir = TempDir::new().expect("tempdir");
        drop(nan_table(&dir));
        let local: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let faults = FaultStorage::wrap(local);
        let st = Supertable::open(nan_options(Arc::clone(&faults) as Arc<dyn StorageProvider>))
            .expect("open");
        let rt = query_runtime();
        let nan_superfile = |provider: &SupertableProvider| {
            provider
                .manifest()
                .superfiles
                .iter()
                .find(|entry| entry.n_docs == NAN_FILE_ROWS as u64)
                .cloned()
                .expect("the NaN superfile")
        };
        let failed = provider_of(&st);
        let entry = nan_superfile(&failed);
        assert!(!entry.scalar_stats.is_unavailable(), "nothing read yet");
        faults.fail(FaultOp::GetRange, MANIFEST_SUMMARIES_DIR, usize::MAX);
        faults.fail(FaultOp::Get, MANIFEST_SUMMARIES_DIR, usize::MAX);
        let first = rt
            .block_on(failed.prepared_scan_file(Arc::clone(&entry)))
            .expect("prepare");
        assert!(faults.fired() > 0, "the bounds' group read failed");
        assert!(entry.scalar_stats.is_unavailable());
        faults.clear();
        assert!(entry.scalar_stats.readable(), "storage serves it again");

        let second = rt
            .block_on(provider_of(&st).prepared_scan_file(Arc::clone(&entry)))
            .expect("prepare");
        assert!(Arc::ptr_eq(&first.reader, &second.reader), "one reader");
        assert!(
            !Arc::ptr_eq(&first.footer, &second.footer),
            "the footer derived without the bounds was kept"
        );
        let third = rt
            .block_on(provider_of(&st).prepared_scan_file(entry))
            .expect("prepare");
        assert!(
            Arc::ptr_eq(&second.footer, &third.footer),
            "this one is kept"
        );
    }

    /// A statement refused or cancelled before a file's scan footer is derived: preparing the file
    /// returns the stop, decodes none of its statistics and marks none unreadable, and the cell
    /// stays empty, so the next statement on the same provider prepares the file in full, its
    /// footer derived from the bounds and kept.
    #[test]
    fn a_stopped_statement_derives_no_scan_footer_and_the_next_one_does() {
        let dir = TempDir::new().expect("tempdir");
        let st = nan_table(&dir);
        let rt = query_runtime();
        let provider = provider_of(&st);
        let entry = provider
            .manifest()
            .superfiles
            .iter()
            .find(|entry| entry.n_docs == NAN_FILE_ROWS as u64)
            .cloned()
            .expect("the NaN superfile");
        let ScalarStats::Section { section, .. } = &entry.scalar_stats else {
            panic!("the NaN superfile has a statistics section");
        };
        let decodes = section.group_decodes();

        // Each way a statement's scan opens a file: prepared while planning, opened while planning,
        // and opened later by a partition.
        let stop = CancellationToken::new();
        stop.cancel();
        let path = ObjPath::from(entry.storage_path());
        let (prepared, opened, deferred) = rt.block_on(stopping(Some(stop), async {
            let deferred = Arc::new(
                provider.deferred_opens(HashMap::from([(path.clone(), Arc::clone(&entry))])),
            );
            (
                provider
                    .prepared_scan_file(Arc::clone(&entry))
                    .await
                    .map(|_| ()),
                provider
                    .opened_scan_file(Arc::clone(&entry), None)
                    .await
                    .map(|_| ()),
                deferred.open(path).await.map(|_| ()),
            )
        }));
        for (open, ended) in [
            ("prepared", prepared),
            ("opened", opened),
            ("deferred", deferred),
        ] {
            assert!(
                matches!(ended, Err(DataFusionError::Execution(_))),
                "a stopped statement's {open} open derives nothing: got {ended:?}"
            );
        }
        assert_eq!(
            section.group_decodes(),
            decodes,
            "a stopped statement decodes no statistics"
        );
        assert!(
            !entry.scalar_stats.is_unavailable(),
            "a stop is not a failed read"
        );

        let prepared = rt
            .block_on(provider.prepared_scan_file(Arc::clone(&entry)))
            .expect("the next statement prepares the file");
        assert!(
            section.group_decodes() > decodes,
            "its footer is derived from the bounds"
        );
        let again = rt
            .block_on(provider_of(&st).prepared_scan_file(entry))
            .expect("prepare");
        assert!(
            Arc::ptr_eq(&prepared.footer, &again.footer),
            "and kept for the next provider"
        );
    }

    /// Storage latency of the single-flight test's table: slow enough that every statement asks
    /// while the first still reads.
    const SLOW_READ: Duration = Duration::from_millis(20);
    /// Statements per runtime worker the single-flight test runs at once.
    const STATEMENTS_PER_WORKER: usize = 2;
    /// Longest those statements may take, all together.
    const STATEMENTS_FINISH_WITHIN: Duration = Duration::from_secs(30);

    /// Twice as many cold statements as the runtime has workers ask at once for one keyword
    /// column's value counts, over slow storage the handle reads its statistics from: one sum is
    /// read while the rest wait for it, and the waits must not hold every worker the read needs.
    /// All finish, with the same counts.
    #[test]
    fn concurrent_cold_value_counts_of_one_column_all_finish() {
        let dir = TempDir::new().expect("tempdir");
        let local: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        write_keyword_table(&local);
        let slow = SlowStorage::wrap(local, SLOW_READ);
        let table =
            Supertable::open(keyword_options(slow as Arc<dyn StorageProvider>)).expect("open");
        let provider = provider_of(&table);
        // Past the group line, so the warm-up keeps nothing and the sum reads each group from
        // storage in place, while the others wait for it.
        let budget = HeapBudget::with_budget(None);
        budget.set_past_run_line(true);
        let entries = query_runtime()
            .block_on(provider.manifest().get_all_superfiles_loaded())
            .expect("entries");
        for section in entries
            .iter()
            .filter_map(|entry| entry.scalar_stats.section())
        {
            section.count_groups_against(budget);
        }
        let workers = thread::available_parallelism().map_or(1, |n| n.get());
        let (sent, finished) = channel();
        thread::spawn(move || {
            let rt = runtime::Builder::new_multi_thread()
                .worker_threads(workers)
                .enable_all()
                .build()
                .expect("runtime");
            let statements: Vec<_> = (0..STATEMENTS_PER_WORKER * workers)
                .map(|_| {
                    let provider = provider.share();
                    rt.spawn(async move { provider.exact_value_counts("kw") })
                })
                .collect();
            let _ = sent.send(rt.block_on(try_join_all(statements)).expect("a statement"));
        });
        let counts = finished
            .recv_timeout(STATEMENTS_FINISH_WITHIN)
            .expect("every statement finishes");
        let first = counts[0].clone().expect("exact counts");
        assert!(
            counts
                .iter()
                .all(|c| c.as_ref().is_some_and(|c| c.entries() == first.entries())),
            "every statement has the same counts"
        );
    }

    // What a scan's footer derives copy of its files' statistics for its statistics fold.

    /// The superfiles a statistics fold read from a derive's copies, in any test.
    pub(super) static FOLDED_FROM_COPIES: LazyLock<Mutex<HashSet<Uuid>>> =
        LazyLock::new(Mutex::default);

    /// Float columns of the derived-statistics table ([`derived_stats_table`]).
    const DERIVED_FLOAT_COLUMNS: usize = 4;
    /// Superfiles per part of that table.
    const DERIVED_PART_FILES: usize = 4;
    /// Its parts: the writer keeps the last one's section, so the ones before it are read through
    /// the caches.
    const DERIVED_PARTS: usize = 3;
    /// Rows per commit of that table.
    const DERIVED_ROWS_PER_COMMIT: usize = 4;
    /// A heap budget every group fits in.
    const DERIVED_ROOMY_BUDGET_BYTES: u64 = 1 << 40;
    /// The metadata cache of that table.
    const DERIVED_METADATA_CACHE_BYTES: u64 = 1 << 30;
    /// The float column every row of the table leaves null in its first part.
    const DERIVED_NULL_COLUMN: usize = 1;

    /// The derived-statistics table, its budget and its directories.
    struct DerivedStatsTable {
        table: Supertable,
        budget: &'static HeapBudget,
        _dirs: (TempDir, TempDir, TempDir),
    }

    /// A table of [`DERIVED_PARTS`] parts of [`DERIVED_PART_FILES`] superfiles each, with a key
    /// and [`DERIVED_FLOAT_COLUMNS`] float columns, one of them null throughout the first part, its
    /// statistics counted against a roomy budget.
    fn derived_stats_table() -> DerivedStatsTable {
        derived_stats_table_of(DERIVED_FLOAT_COLUMNS, DERIVED_ROWS_PER_COMMIT)
    }

    /// [`derived_stats_table`] with `floats` float columns and `rows` rows per commit.
    fn derived_stats_table_of(floats: usize, rows: usize) -> DerivedStatsTable {
        let budget = HeapBudget::with_budget(Some(DERIVED_ROOMY_BUDGET_BYTES));
        budget.set_short_of_memory(false);
        let dir = TempDir::new().expect("tempdir");
        let cache_dir = TempDir::new().expect("cache dir");
        let metadata_dir = TempDir::new().expect("metadata dir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("storage"));
        let store = default_disk_cache(Arc::clone(&storage), cache_dir.path());
        store.use_heap_budget(budget);
        let metadata = MetadataDiskCache::new(
            metadata_dir.path().to_path_buf(),
            DERIVED_METADATA_CACHE_BYTES,
            Some(Arc::clone(&store)),
        )
        .expect("metadata cache");
        let mut fields = vec![Field::new("k", DataType::Int64, false)];
        fields.extend((0..floats).map(|c| Field::new(format!("f{c}"), DataType::Float64, true)));
        let schema = Arc::new(Schema::new(fields));
        let options = SupertableOptions::new(Arc::clone(&schema), vec![], vec![])
            .expect("options")
            .with_storage(storage)
            .with_disk_cache(store)
            .with_metadata_disk_cache(metadata)
            .with_target_superfiles_per_part(DERIVED_PART_FILES as u64);
        let table = Supertable::create(options).expect("create");
        for commit in 0..DERIVED_PART_FILES * DERIVED_PARTS {
            let first = (commit * rows) as i64;
            let keys: Vec<i64> = (first..first + rows as i64).collect();
            let mut columns: Vec<ArrayRef> = vec![Arc::new(Int64Array::from(keys.clone()))];
            columns.extend((0..floats).map(|c| {
                let null = c == DERIVED_NULL_COLUMN && commit < DERIVED_PART_FILES;
                Arc::new(Float64Array::from(
                    keys.iter()
                        .map(|&k| (!null).then_some(k as f64 + c as f64))
                        .collect::<Vec<_>>(),
                )) as ArrayRef
            }));
            let batch = RecordBatch::try_new(Arc::clone(&schema), columns).expect("batch");
            let mut writer = table.writer().expect("writer");
            writer.append(&batch).expect("append");
            writer.commit().expect("commit");
        }
        DerivedStatsTable {
            table,
            budget,
            _dirs: (dir, cache_dir, metadata_dir),
        }
    }

    /// `provider`'s files, each prepared once with its footer derive copying into `derived`.
    fn prepare_recording(
        provider: &SupertableProvider,
        rt: &runtime::Runtime,
        derived: &Arc<DerivedStats>,
    ) -> Vec<Arc<SuperfileEntry>> {
        let entries = rt
            .block_on(provider.manifest().get_all_superfiles_loaded())
            .expect("entries");
        for entry in &entries {
            rt.block_on(
                provider.prepared_scan_file_with(Arc::clone(entry), Some(Arc::clone(derived))),
            )
            .expect("prepare");
        }
        entries
    }

    /// The sections of `entries` read through the caches, each once.
    fn cached_sections(entries: &[Arc<SuperfileEntry>]) -> Vec<Arc<SummariesSection>> {
        let mut sections: Vec<Arc<SummariesSection>> = Vec::new();
        for section in entries
            .iter()
            .filter_map(|entry| entry.scalar_stats.section())
        {
            if !section.holds_bytes() && !sections.iter().any(|seen| Arc::ptr_eq(seen, section)) {
                sections.push(Arc::clone(section));
            }
        }
        sections
    }

    /// Group decodes across `sections` so far.
    fn section_decodes(sections: &[Arc<SummariesSection>]) -> usize {
        sections.iter().map(|section| section.group_decodes()).sum()
    }

    /// Past the run line no group or run is kept, so the statistics fold would decode again the
    /// float groups the footer derives decoded. The derives copy what the fold reads of them: the
    /// fold from the copies gives the statistics the walk gives, and decodes only the key's groups.
    #[test]
    fn past_the_run_line_the_statistics_fold_reads_the_derives_copies() {
        let derived_table = derived_stats_table();
        derived_table.budget.set_past_run_line(true);
        let provider = provider_of(&derived_table.table);
        let rt = query_runtime();
        let derived = provider
            .derived_stats(provider.statistics_budget(), None)
            .expect("a planning share");
        let entries = prepare_recording(&provider, &rt, &derived);
        let recorded = derived.take();
        let sections = cached_sections(&entries);
        assert!(!sections.is_empty(), "parts read through the caches");
        let floats: Vec<FieldId> = (0..DERIVED_FLOAT_COLUMNS)
            .map(|c| {
                provider
                    .manifest
                    .field_id(&format!("f{c}"))
                    .expect("a float column")
            })
            .collect();
        for entry in &entries {
            let section = entry.scalar_stats.section().expect("sectioned");
            if section.holds_bytes() {
                continue;
            }
            let copied = recorded.of(entry).expect("each cached file is copied");
            // A sparse file leaves out a column it holds no value of, so the derive holds no
            // group for it, and the walk finds none to decode.
            for column in &floats {
                assert_eq!(
                    copied.contains_key(column),
                    entry.scalar_stats.column(*column).is_some(),
                    "a float column is copied when the file carries its statistics"
                );
            }
            assert_eq!(
                copied.len(),
                copied.keys().filter(|c| floats.contains(c)).count(),
                "only floats"
            );
            assert!(
                copied.values().all(Option::is_some),
                "each with its statistics"
            );
        }

        let before = section_decodes(&sections);
        let from_copies = provider.statistics_for(&entries, &|_| true, Some(&recorded));
        let copied_decodes = section_decodes(&sections) - before;
        let before = section_decodes(&sections);
        let walked = provider.statistics_for(&entries, &|_| true, None);
        let walked_decodes = section_decodes(&sections) - before;
        assert_eq!(from_copies, walked, "the same statistics");
        assert_eq!(
            copied_decodes,
            sections.len(),
            "the key's group once per part, no float group"
        );
        assert!(
            walked_decodes > copied_decodes,
            "the walk decodes the float groups too"
        );
    }

    /// A table whose float groups read by slices: most columns carry a sketch.
    const WIDE_DERIVED_FLOAT_COLUMNS: usize = 256;
    /// The start of a derived-statistics table's float column names.
    const FLOAT_COLUMN_PREFIX: &str = "f";
    const WIDE_DERIVED_ROWS: usize = 64;

    #[test]
    fn past_the_line_a_cached_wide_part_derives_its_footers_from_bounds_alone() {
        // Past both lines, learned groups' footer derives read bounds by slices: nothing
        // decoded or copied, and the fold's statistics match a walk under the line.
        let derived_table = derived_stats_table_of(WIDE_DERIVED_FLOAT_COLUMNS, WIDE_DERIVED_ROWS);
        derived_table.budget.set_past_run_line(true);
        let provider = provider_of(&derived_table.table);
        let rt = query_runtime();
        let loaded = rt
            .block_on(provider.manifest().get_all_superfiles_loaded())
            .expect("entries");
        let sections = cached_sections(&loaded);
        assert!(!sections.is_empty(), "parts read through the caches");
        for section in &sections {
            assert!(
                section.learn_large_groups() > 0,
                "a group learns its blocks"
            );
        }

        // A stopped statement reaches the derive and derives nothing, reading no bounds.
        let derived = provider
            .derived_stats(provider.statistics_budget(), None)
            .expect("a planning share");
        let entry = Arc::clone(&loaded[0]);
        derive_stops::watch([entry.superfile_id]);
        let stop = CancellationToken::new();
        stop.cancel();
        let ended = rt.block_on(stopping(Some(stop), async {
            provider
                .prepared_scan_file_with(Arc::clone(&entry), Some(Arc::clone(&derived)))
                .await
        }));
        assert_eq!(derive_stops::of(&[entry.superfile_id]), (1, 0));
        assert!(
            matches!(ended, Err(DataFusionError::Execution(_))),
            "a stopped statement derives nothing"
        );
        let sliced = || -> usize {
            sections
                .iter()
                .map(|section| section.group_slice_bytes())
                .sum()
        };
        assert_eq!(sliced(), 0, "nor reads any bounds");

        let entries = prepare_recording(&provider, &rt, &derived);
        assert!(derived.take().is_empty(), "nothing is copied");
        assert_eq!(section_decodes(&sections), 0, "no group is decoded");
        // The footers carry the bounds the same table's derive under the line gives.
        let under_table = derived_stats_table_of(WIDE_DERIVED_FLOAT_COLUMNS, WIDE_DERIVED_ROWS);
        let under = provider_of(&under_table.table);
        let under_entries = rt
            .block_on(under.manifest().get_all_superfiles_loaded())
            .expect("entries");
        assert_eq!(
            footer_statistics(&provider, &rt, &entries),
            footer_statistics(&under, &rt, &under_entries),
            "the same footer bounds"
        );

        let walked = provider.statistics_for(&entries, &|_| true, None);
        derived_table.budget.set_past_run_line(false);
        let under_the_line = provider.statistics_for(&entries, &|_| true, None);
        assert_eq!(walked, under_the_line, "the same statistics");
    }

    /// Each of `entries`' scan footers' float column statistics, file by file, as `provider`
    /// prepared them: the bounds the derive rewrites. Other columns, such as the ids, differ
    /// between two tables.
    fn footer_statistics(
        provider: &SupertableProvider,
        rt: &runtime::Runtime,
        entries: &[Arc<SuperfileEntry>],
    ) -> Vec<Vec<Option<ParquetStatistics>>> {
        entries
            .iter()
            .map(|entry| {
                let prepared = rt
                    .block_on(provider.prepared_scan_file(Arc::clone(entry)))
                    .expect("prepared");
                prepared
                    .footer
                    .row_groups()
                    .iter()
                    .flat_map(|group| group.columns())
                    .filter(|chunk| chunk.column_descr().name().starts_with(FLOAT_COLUMN_PREFIX))
                    .map(|chunk| chunk.statistics().cloned())
                    .collect()
            })
            .collect()
    }

    /// Copies past the cap are not made, and the fold walks those files as with none.
    #[test]
    fn copies_past_the_cap_are_not_made() {
        let derived_table = derived_stats_table();
        derived_table.budget.set_past_run_line(true);
        let provider = provider_of(&derived_table.table);
        let rt = query_runtime();
        let roomy = provider
            .derived_stats(provider.statistics_budget(), None)
            .expect("a planning share");
        let capped = Arc::new(DerivedStats {
            wanted: roomy.wanted.clone(),
            cap: 0,
            recorded: Mutex::default(),
            full: atomic::AtomicBool::new(false),
            built: atomic::AtomicUsize::new(0),
        });
        let entries = prepare_recording(&provider, &rt, &capped);
        let recorded = capped.take();
        assert!(recorded.is_empty(), "nothing fits a cap of no bytes");
        assert_eq!(recorded.bytes(), 0);
        assert_eq!(
            provider.statistics_for(&entries, &|_| true, Some(&recorded)),
            provider.statistics_for(&entries, &|_| true, None)
        );
    }

    /// Once a copy would pass the cap, later files build no copies.
    #[test]
    fn once_a_copy_passes_the_cap_later_files_build_none() {
        // Two derived-statistics tables past both lines, their files prepared: the first with a
        // roomy cap, the second with a cap of half what the first recorded.
        //  - the capped copies stay under the cap, and leave some files out;
        //  - once one file's copy is refused, no later file builds one.
        // This test pins the cap to stop the copying, not only the keeping.
        let rt = query_runtime();
        let roomy_table = derived_stats_table();
        roomy_table.budget.set_past_run_line(true);
        let provider = provider_of(&roomy_table.table);
        let roomy = provider
            .derived_stats(provider.statistics_budget(), None)
            .expect("a planning share");
        prepare_recording(&provider, &rt, &roomy);
        let all = roomy.take();
        let cap = all.bytes() / 2;

        let capped_table = derived_stats_table();
        capped_table.budget.set_past_run_line(true);
        let provider = provider_of(&capped_table.table);
        let capped = Arc::new(DerivedStats {
            wanted: roomy.wanted.clone(),
            cap,
            recorded: Mutex::default(),
            full: atomic::AtomicBool::new(false),
            built: atomic::AtomicUsize::new(0),
        });
        prepare_recording(&provider, &rt, &capped);
        let recorded = capped.take();
        assert!(recorded.bytes() <= cap, "the copies stay under the cap");
        assert!(
            !recorded.is_empty() && recorded.files.len() < all.files.len(),
            "some files are left out"
        );
        assert!(
            capped.built.load(atomic::Ordering::Relaxed)
                <= (recorded.files.len() + 1) * DERIVED_FLOAT_COLUMNS,
            "no file builds a copy after one is refused"
        );
    }

    /// Under the group line the derive's hold keeps the groups, and the fold reads them in place:
    /// a scan makes nothing to copy into, and a derive that finds the process back under the line
    /// copies nothing.
    #[test]
    fn under_the_group_line_the_derives_copy_nothing() {
        let derived_table = derived_stats_table();
        let provider = provider_of(&derived_table.table);
        let rt = query_runtime();
        assert!(
            provider
                .derived_stats(provider.statistics_budget(), None)
                .is_none(),
            "nothing to copy into under the line"
        );
        derived_table.budget.set_past_group_line(true);
        let derived = provider
            .derived_stats(provider.statistics_budget(), None)
            .expect("a planning share");
        derived_table.budget.set_past_group_line(false);
        prepare_recording(&provider, &rt, &derived);
        assert!(derived.take().is_empty());
    }

    /// Past the group line but under the run line, the derive's hold keeps the runs it decodes.
    #[test]
    fn past_the_group_line_under_the_run_line_the_derives_copy_nothing() {
        // The derived-statistics table past the group line only; each file prepared for a scan.
        //  - each derive's hold decodes its part's float group and keeps its runs;
        //  - the fold then reads those runs in place, and decodes only the key's group per part.
        // This test pins copies to the columns whose runs the hold did not keep.
        let derived_table = derived_stats_table();
        derived_table.budget.set_past_group_line(true);
        let provider = provider_of(&derived_table.table);
        let rt = query_runtime();
        let derived = provider
            .derived_stats(provider.statistics_budget(), None)
            .expect("a planning share");
        let entries = prepare_recording(&provider, &rt, &derived);
        let recorded = derived.take();
        let sections = cached_sections(&entries);
        assert!(!sections.is_empty(), "parts read through the caches");
        assert!(recorded.is_empty(), "nothing is copied");

        let before = section_decodes(&sections);
        let folded = provider.statistics_for(&entries, &|_| true, Some(&recorded));
        assert_eq!(
            section_decodes(&sections) - before,
            sections.len(),
            "the key's group once per part, no float group"
        );
        assert_eq!(folded, provider.statistics_for(&entries, &|_| true, None));
    }

    /// Past both lines, a filtered query's statistics fold reads the copies its footer derives
    /// made rather than decoding their groups again.
    #[tokio::test(flavor = "multi_thread")]
    async fn past_the_line_a_filtered_query_folds_its_statistics_from_copies() {
        // The derived-statistics table past both lines, so no group or run is kept.
        //  - one filtered query that scans its files runs through SQL, as a statement does;
        //  - each file's footer derive decodes its part's float group and copies what it reads;
        //  - the scan's statistics fold reads every cached file from those copies.
        // This test pins the scan to hand its footer derives the copies its fold reads.
        let derived_table = derived_stats_table();
        derived_table.budget.set_past_run_line(true);
        let table = &derived_table.table;
        let reader = table.reader().expect("reader");
        let provider = SupertableProvider::new(reader.sql_schemas().scan().clone(), &reader);
        let entries = provider
            .manifest()
            .get_all_superfiles_loaded()
            .await
            .expect("entries");
        let cached: Vec<Uuid> = entries
            .iter()
            .filter(|entry| {
                entry
                    .scalar_stats
                    .section()
                    .is_some_and(|section| !section.holds_bytes())
            })
            .map(|entry| entry.superfile_id)
            .collect();
        assert!(!cached.is_empty(), "parts read through the caches");
        let ctx =
            sql_session_context(&table.options().connection_memory_budget, None).expect("ctx");
        ctx.register_table(TABLE_NAME, Arc::new(provider) as Arc<dyn TableProvider>)
            .expect("register");

        let sql = format!("SELECT k FROM {TABLE_NAME} WHERE f0 > 0");
        let rows: usize = ctx
            .sql(&sql)
            .await
            .expect("plan")
            .collect()
            .await
            .expect("run")
            .iter()
            .map(RecordBatch::num_rows)
            .sum();
        assert_eq!(
            rows,
            DERIVED_PART_FILES * DERIVED_PARTS * DERIVED_ROWS_PER_COMMIT - 1
        );
        let folded = FOLDED_FROM_COPIES
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone();
        assert!(
            cached.iter().all(|id| folded.contains(id)),
            "the fold reads each cached file's copies"
        );
    }

    /// A walk over files the derives copied and files they did not: a part whose files are all
    /// copied decodes only its key's group, a part with a file not copied decodes its float groups
    /// too, and the fold gives the statistics the walk gives.
    #[test]
    fn a_walk_over_copied_and_uncopied_files_folds_the_same_statistics() {
        let derived_table = derived_stats_table();
        derived_table.budget.set_past_run_line(true);
        let provider = provider_of(&derived_table.table);
        let rt = query_runtime();
        let derived = provider
            .derived_stats(provider.statistics_budget(), None)
            .expect("a planning share");
        let entries = rt
            .block_on(provider.manifest().get_all_superfiles_loaded())
            .expect("entries");
        let sections = cached_sections(&entries);
        assert!(sections.len() >= 2, "two parts read through the caches");
        let part_of = |entry: &SuperfileEntry| {
            let section = entry.scalar_stats.section()?;
            sections.iter().position(|seen| Arc::ptr_eq(seen, section))
        };
        // Every file of the first part, and the first half of the second part's.
        let mut second_part_files = 0;
        for entry in &entries {
            let copy = match part_of(entry) {
                Some(0) => true,
                Some(1) => {
                    second_part_files += 1;
                    second_part_files <= DERIVED_PART_FILES / 2
                }
                _ => false,
            };
            rt.block_on(
                provider
                    .prepared_scan_file_with(Arc::clone(entry), copy.then(|| Arc::clone(&derived))),
            )
            .expect("prepare");
        }
        let recorded = derived.take();
        assert_eq!(
            entries
                .iter()
                .filter(|entry| recorded.of(entry).is_some())
                .count(),
            DERIVED_PART_FILES + DERIVED_PART_FILES / 2,
            "the first part's files and half the second's are copied"
        );

        let before = section_decodes(&sections);
        let from_copies = provider.statistics_for(&entries, &|_| true, Some(&recorded));
        let mixed_decodes = section_decodes(&sections) - before;
        let before = section_decodes(&sections);
        let walked = provider.statistics_for(&entries, &|_| true, None);
        let walked_decodes = section_decodes(&sections) - before;
        assert_eq!(from_copies, walked, "the same statistics");
        assert!(
            mixed_decodes > sections.len(),
            "a part with a file not copied decodes its float groups"
        );
        assert!(
            mixed_decodes < walked_decodes,
            "a part whose files are all copied decodes only its key's group"
        );
    }

    /// A copy's sum is in a buffer of its own, not a slice of the decoded group's: a slice would
    /// keep the whole group alive for as long as the copy lives.
    #[test]
    fn a_copy_keeps_no_slice_of_its_group() {
        let derived_table = derived_stats_table();
        let provider = provider_of(&derived_table.table);
        let rt = query_runtime();
        let entries = rt
            .block_on(provider.manifest().get_all_superfiles_loaded())
            .expect("entries");
        let field = provider.manifest.field_id("f0").expect("f0's id");
        let (stats, read) = entries
            .iter()
            .find_map(|entry| {
                let stats = entry.scalar_stats.column(field)?;
                let sum = stats.sum()?;
                Some((stats, sum))
            })
            .expect("a file with a sum of f0");
        let copy = stats.slim().expect("a copy");
        let copied = FoldedStats::sum(&copy).expect("the copy's sum");
        assert_eq!(copied.to_data(), read.to_data(), "the same sum");
        assert_ne!(
            copied.to_data().buffers()[0].as_ptr(),
            read.to_data().buffers()[0].as_ptr(),
            "the copy's sum is not read from the group's buffer"
        );
    }

    /// A table without a disk cache counts its statistics against the process's budget: past its
    /// line the derives copy, within its share.
    #[test]
    fn without_a_disk_cache_the_derives_copy_within_the_process_budget() {
        let (provider, _rt) = provider_over_mango_superfiles();
        assert!(
            provider.disk_cache.is_none(),
            "a table without a disk cache"
        );
        assert!(
            std::ptr::eq(provider.statistics_budget(), HeapBudget::process()),
            "copies bounded by the process budget"
        );
        let budget = HeapBudget::with_budget(Some(DERIVED_ROOMY_BUDGET_BYTES));
        budget.set_short_of_memory(false);
        budget.set_past_group_line(true);
        let share = budget.planning_share().expect("a budget");
        let derived = provider
            .derived_stats(budget, None)
            .expect("copies without a disk cache");
        assert_eq!(
            derived.cap,
            usize::try_from(share / DERIVED_STATS_SHARE_DIVISOR).unwrap_or(usize::MAX),
            "the cap is the budget's share"
        );
    }

    /// A scan's statistics read only the columns it projects: the derives copy no float column
    /// it leaves out.
    #[test]
    fn the_derives_copy_only_the_projected_columns() {
        let derived_table = derived_stats_table();
        derived_table.budget.set_past_run_line(true);
        let provider = provider_of(&derived_table.table);
        let rt = query_runtime();
        let projected = HashSet::from(["f0"]);
        let derived = provider
            .derived_stats(provider.statistics_budget(), Some(&projected))
            .expect("a planning share");
        let entries = prepare_recording(&provider, &rt, &derived);
        let recorded = derived.take();
        let field = provider.manifest.field_id("f0").expect("f0's id");
        let copied: Vec<_> = entries
            .iter()
            .filter_map(|entry| recorded.of(entry))
            .collect();
        assert!(!copied.is_empty());
        assert!(
            copied
                .iter()
                .all(|columns| columns.len() == 1 && columns.contains_key(&field))
        );
    }

    /// Values in a long `IN` list: gathering them with a pass over the terms kept so far takes
    /// minutes, one lookup a term milliseconds.
    const LONG_IN_LIST: usize = 200_000;

    /// Texts in a long `OR`, fewer than [`LONG_IN_LIST`]: one gather a text clones the column's
    /// list each time, which at this count runs well past [`GATHER_WITHIN`] yet still finishes.
    const LONG_OR_OF_TEXTS: usize = 30_000;

    /// How long gathering [`LONG_IN_LIST`] terms may take, far over one lookup a term in any build.
    const GATHER_WITHIN: Duration = Duration::from_secs(10);

    #[test]
    fn a_long_in_list_gathers_each_whole_term_once_in_first_seen_order() {
        let leaf = |column: &str, needle: String| {
            ExactFilter::Contains(ExactContains {
                column: column.into(),
                needle,
                kind: LeafKind::Term,
                flag: None,
            })
        };
        let id = |at: usize| format!("id{at:08}");
        let mut leaves: Vec<ExactFilter> = (0..LONG_IN_LIST)
            .map(|at| leaf("trace_id", id(at)))
            .collect();
        leaves.push(leaf("service", "api".into()));
        leaves.push(leaf("trace_id", id(1)));
        // A long `OR` of texts on one column, one token each, with a repeat.
        let text = |token: String| {
            ExactFilter::Text(ExactText {
                column: "body".into(),
                query: TextQuery::of_parts(vec![token], Vec::new(), Vec::new()),
                mode: BoolMode::Or,
            })
        };
        let word = |at: usize| format!("w{at:08}");
        leaves.extend((0..LONG_OR_OF_TEXTS).map(|at| text(word(at))));
        leaves.push(text(word(1)));
        // A text with no token, as a fuzzy word alone is, still names its column.
        leaves.push(ExactFilter::Text(ExactText {
            column: "note".into(),
            query: TextQuery::of_parts(Vec::new(), Vec::new(), Vec::new()),
            mode: BoolMode::Or,
        }));
        let filter = ExactFilter::Or(leaves);
        // Terms an earlier filter already asked for are not added again.
        let mut terms = vec![("trace_id".to_owned(), vec![id(7)])];

        let started = Instant::now();
        whole_terms_of(&filter, &mut terms);
        let took = started.elapsed();

        assert!(
            took < GATHER_WITHIN,
            "{} terms took {took:?} to gather",
            LONG_IN_LIST + LONG_OR_OF_TEXTS
        );
        let expected: Vec<String> = [id(7)]
            .into_iter()
            .chain((0..LONG_IN_LIST).filter(|&at| at != 7).map(id))
            .collect();
        assert_eq!(
            terms,
            [
                ("trace_id".to_owned(), expected),
                ("service".to_owned(), vec!["api".to_owned()]),
                ("body".to_owned(), (0..LONG_OR_OF_TEXTS).map(word).collect()),
                ("note".to_owned(), Vec::new()),
            ]
        );
    }

    /// Rows of the file [`a_column_is_estimated_at_what_arrow_holds`] writes.
    const ESTIMATE_ROWS: usize = 1_000;
    /// The distinct values of that file's integer column, few enough that
    /// Parquet stores it as a dictionary of a few bits a row.
    const ESTIMATE_DISTINCT: i64 = 10;
    /// A decimal precision past what an `Int64` holds, so Parquet stores the
    /// column as fixed-length bytes.
    const FIXED_LEN_DECIMAL_PRECISION: u8 = 38;

    #[test]
    fn a_column_is_estimated_at_what_arrow_holds() {
        // A file of one row group with an integer column of a few distinct values, a decimal,
        // which Parquet stores as fixed-length bytes, and a string column.
        //  - the integer is stored as a dictionary, far smaller than the `i64`s Arrow decodes it
        //    to, and its estimate is those `i64`s.
        //  - the decimal's estimate is its 16 bytes a row, with no view bytes.
        //  - the string's adds a view's bytes a row.
        // This test pins that the cap counts what the cache holds, not the stored bytes, and view
        // bytes only for a string or binary column.
        let schema = Arc::new(Schema::new(vec![
            Field::new("i", DataType::Int64, false),
            Field::new(
                "d",
                DataType::Decimal128(FIXED_LEN_DECIMAL_PRECISION, 0),
                false,
            ),
            Field::new("s", DataType::Utf8, false),
        ]));
        let rows = 0..ESTIMATE_ROWS as i64;
        let i = Int64Array::from_iter_values(rows.clone().map(|v| v % ESTIMATE_DISTINCT));
        let d = Decimal128Array::from_iter_values(rows.clone().map(i128::from))
            .with_precision_and_scale(FIXED_LEN_DECIMAL_PRECISION, 0)
            .expect("decimal");
        let s = StringArray::from_iter_values(rows.map(|v| format!("s{v}")));
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![Arc::new(i), Arc::new(d), Arc::new(s)],
        )
        .expect("batch");
        let mut buf = Vec::new();
        let mut writer = ArrowWriter::try_new(&mut buf, schema, None).expect("writer");
        writer.write(&batch).expect("write");
        writer.close().expect("close");
        let meta = ParquetRecordBatchReaderBuilder::try_new(Bytes::from(buf))
            .expect("footer")
            .metadata()
            .clone();
        let columns = column_shapes(&meta);
        let estimate = ["i", "d", "s"].map(|name| columns[name].largest_row_group_bytes);
        let stored = |c: usize| meta.row_group(0).column(c).uncompressed_size() as u64;
        let per_row = |width: usize| (width * ESTIMATE_ROWS) as u64;
        assert!(
            stored(0) < per_row(size_of::<i64>()),
            "the integer is stored small"
        );
        assert_eq!(estimate[0], per_row(size_of::<i64>()), "integer");
        assert_eq!(
            meta.row_group(0).column(1).column_type(),
            PhysicalType::FIXED_LEN_BYTE_ARRAY
        );
        assert_eq!(
            estimate[1],
            stored(1).max(per_row(size_of::<i128>())),
            "decimal"
        );
        assert!(
            estimate[2] >= stored(2) + per_row(VIEW_BYTES_PER_ROW),
            "string: {} for {} stored bytes",
            estimate[2],
            stored(2)
        );
    }

    /// Rows in each file of the counted keyword table.
    const COUNTED_FILE_ROWS: usize = 1500;
    /// Files of the counted keyword table.
    const COUNTED_FILES: usize = 2;
    /// The rows of other values in `few`: one value per this many rows.
    const COUNTED_FEW_GROUP: usize = 20;
    /// One row in this many holds `on` in `sparse`; the others hold NULL.
    const COUNTED_SPARSE_EVERY: usize = 10;
    /// A value no row holds, within the column's range so no file is pruned for it.
    const COUNTED_ABSENT: &str = "medium";
    /// The rows deleted from the start of the table: few enough that a value's live share of
    /// its count is not a whole number, so rounding it up and keeping the count differ.
    const COUNTED_DELETED: usize = 7;
    /// DataFusion's default selectivity (its `default_filter_selectivity`, 20%), applied once to
    /// the conjuncts it cannot estimate.
    const DEFAULT_FILTER_SELECTIVITY: f64 = 0.2;
    /// The join key's buckets in the counted joins: each `warm` row matches the `hot` rows of its
    /// bucket.
    const JOIN_BUCKETS: usize = 100;
    /// A conjunct the scan cannot check or estimate, left to DataFusion's default.
    const OPAQUE_CONJUNCT: &str = "length(many) > 0";

    /// A named value of the counted keyword table and the rows it holds in each keyword column.
    #[derive(Clone, Copy)]
    struct CountedValue {
        value: &'static str,
        /// Rows in `few`, a column of few values, so with table-wide value counts.
        few: usize,
        /// Rows in `many`, a column of more values than the table counts, so with no table-wide
        /// counts.
        many: usize,
    }

    /// The named values of the counted keyword table, dealt across its files in turn, so each
    /// common value is in every file and a scan of it reads the whole table. Every other row
    /// holds a value of its own in `many`, and in `few` one shared by [`COUNTED_FEW_GROUP`] rows.
    const COUNTED_VALUES: [CountedValue; 4] = [
        CountedValue {
            value: "hot",
            few: 1200,
            many: 600,
        },
        CountedValue {
            value: "warm",
            few: 600,
            many: 300,
        },
        CountedValue {
            value: "mild",
            few: 100,
            many: 100,
        },
        CountedValue {
            value: "rare",
            few: 1,
            many: 1,
        },
    ];

    /// The `few`, `many` and `sparse` values of row `row` of the counted keyword table.
    fn counted_row(row: usize) -> (String, String, Option<String>) {
        // The row's place in the deal: the files' first rows, then their second rows, and so on.
        let slot = row % COUNTED_FILE_ROWS * COUNTED_FILES + row / COUNTED_FILE_ROWS;
        let pick = |rows: fn(&CountedValue) -> usize| {
            let mut end = 0;
            COUNTED_VALUES.iter().find_map(|named| {
                end += rows(named);
                (slot < end).then(|| named.value.to_string())
            })
        };
        let few =
            pick(|named| named.few).unwrap_or_else(|| format!("few{}", slot / COUNTED_FEW_GROUP));
        let many = pick(|named| named.many).unwrap_or_else(|| format!("many{slot}"));
        let sparse = row
            .is_multiple_of(COUNTED_SPARSE_EVERY)
            .then(|| "on".to_string());
        (few, many, sparse)
    }

    /// The rows of the counted keyword table whose `few` holds `value`.
    fn few_rows(value: &str) -> Vec<usize> {
        (0..COUNTED_FILES * COUNTED_FILE_ROWS)
            .filter(|&row| counted_row(row).0 == value)
            .collect()
    }

    /// A table whose keyword columns `few`, `many` and `sparse` hold [`COUNTED_VALUES`] and
    /// [`counted_row`]'s values, and `n` the row number.
    fn counted_keyword_table(dir: &TempDir) -> Supertable {
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let schema = Arc::new(Schema::new(vec![
            Field::new("n", DataType::Int64, false),
            Field::new("few", DataType::LargeUtf8, false),
            Field::new("many", DataType::LargeUtf8, false),
            Field::new("sparse", DataType::LargeUtf8, true),
        ]));
        let options = SupertableOptions::new(
            Arc::clone(&schema),
            vec![
                FtsConfig::new("few").analyzer(Analyzer::Keyword),
                FtsConfig::new("many").analyzer(Analyzer::Keyword),
                FtsConfig::new("sparse").analyzer(Analyzer::Keyword),
            ],
            vec![],
        )
        .expect("options")
        .with_storage(storage);
        let st = Supertable::create(options).expect("create");
        for file in 0..COUNTED_FILES {
            let rows = file * COUNTED_FILE_ROWS..(file + 1) * COUNTED_FILE_ROWS;
            let (mut few, mut many, mut sparse) = (Vec::new(), Vec::new(), Vec::new());
            for row in rows.clone() {
                let (f, m, s) = counted_row(row);
                few.push(f);
                many.push(m);
                sparse.push(s);
            }
            let batch = RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(Int64Array::from_iter_values(rows.map(|row| row as i64))),
                    Arc::new(LargeStringArray::from(few)),
                    Arc::new(LargeStringArray::from(many)),
                    Arc::new(LargeStringArray::from(sparse)),
                ],
            )
            .expect("batch");
            let mut w = st.writer().expect("writer");
            w.append(&batch).expect("append");
            w.commit().expect("commit");
        }
        st
    }

    /// The distinct values kept rows hold: none of none, every value of every row, one per kept
    /// row on a column of a value per row, every value of a column of few values, and otherwise
    /// between the kept rows' share of the values and the kept rows.
    #[test]
    fn distinct_among_kept_rows_lies_between_their_share_and_their_rows() {
        assert_eq!(distinct_among(0, 10, 100), 0);
        assert_eq!(distinct_among(10, 0, 100), 0);
        assert_eq!(distinct_among(10, 100, 100), 10);
        assert_eq!(
            distinct_among(1_000_000_000, 1_000_000, 1_000_000_000),
            1_000_000
        );
        assert_eq!(distinct_among(1_000_000, 1, 1_000_000_000), 1);
        assert_eq!(distinct_among(50, 1_200, 3_000), 50);
        let (distinct, kept, rows) = (1_103, 600, 3_000);
        let held = distinct_among(distinct, kept, rows) as u64;
        assert!(
            distinct as u64 * kept / rows < held && held < kept,
            "{held} of {distinct} values in {kept} of {rows} rows"
        );
    }

    /// On a scan of the whole table, a lone `keyword_column = 'value'` on a column the table counts
    /// (`few`, `sparse`) is estimated at the rows its value holds, its column held to one value
    /// and no NULL, alone or beside a conjunct that costs DataFusion's default selectivity once;
    /// every other filter or scan keeps the estimate it had. This pins DataFusion's 1/NDV string
    /// estimate too: if that changes, so does the estimate here.
    #[test]
    fn a_keyword_equality_is_estimated_at_the_rows_its_value_holds() {
        let dir = TempDir::new().expect("tempdir");
        let st = counted_keyword_table(&dir);
        let reader = st.reader().expect("reader");
        let table_rows = COUNTED_FILES * COUNTED_FILE_ROWS;
        let [hot, warm, mild, _] = COUNTED_VALUES;
        // The values dealt to every file: a scan of one reads the whole table.
        let in_every_file = COUNTED_VALUES
            .into_iter()
            .filter(|named| named.few >= COUNTED_FILES);
        for CountedValue { value, few, .. } in in_every_file {
            let alone = format!("SELECT n FROM supertable WHERE few = '{value}'");
            let plan = prepared_plan_of(&reader, &alone);
            assert_eq!(filtered_rows(&plan), Precision::Inexact(few), "{alone}");
            let stats = scan_column(&plan, "few");
            assert_eq!(stats.distinct_count, Precision::Inexact(1), "{alone}");
            assert_eq!(stats.null_count, Precision::Inexact(0), "{alone}");
            let compound = format!("{alone} AND {OPAQUE_CONJUNCT}");
            assert_eq!(
                filtered_rows(&prepared_plan_of(&reader, &compound)),
                Precision::Inexact(few).with_estimated_selectivity(DEFAULT_FILTER_SELECTIVITY),
                "{compound}"
            );
        }
        // The literal may come first.
        let plan = prepared_plan_of(&reader, "SELECT n FROM supertable WHERE 'hot' = few");
        assert_eq!(filtered_rows(&plan), Precision::Inexact(hot.few));
        // A column mostly NULL: the value's rows hold none, so the NULLs do not cut the estimate.
        let plan = prepared_plan_of(&reader, "SELECT n FROM supertable WHERE sparse = 'on'");
        assert_eq!(
            filtered_rows(&plan),
            Precision::Inexact(table_rows.div_ceil(COUNTED_SPARSE_EVERY))
        );
        // A second conjunct on a column of more values than the value holds rows (`many`) still
        // costs its 1/NDV, over the distinct values the value's rows are expected to hold: fewer
        // than its rows, or DataFusion would read `many` as a value per row and cut the estimate
        // to one row, and more than the value's share of the table's, or the conjunct would cut
        // too little.
        let many_values = |plan: &Arc<dyn ExecutionPlan>| {
            scan_column(plan, "many")
                .distinct_count
                .get_value()
                .copied()
                .expect("many's distinct values")
        };
        let table_values = many_values(&prepared_plan_of(
            &reader,
            "SELECT n FROM supertable WHERE many = 'hot'",
        ));
        let second = "SELECT n FROM supertable WHERE few = 'warm' AND many = 'hot'";
        let plan = prepared_plan_of(&reader, second);
        let kept_values = many_values(&plan);
        assert!(
            table_values * warm.few / table_rows < kept_values && kept_values < warm.few,
            "{second}: {kept_values} of {table_values}"
        );
        assert_eq!(
            filtered_rows(&plan),
            Precision::Inexact(warm.few).with_estimated_selectivity(1.0 / kept_values as f64),
            "{second}"
        );
        // An `IN` or an `OR` of values keeps their rows together, and the filter above keeps the
        // scan's estimate for them (`CountedValuesFilter`).
        let hot_or_warm = hot.few + warm.few;
        for sql in [
            "SELECT n FROM supertable WHERE few IN ('hot', 'warm')",
            "SELECT n FROM supertable WHERE few = 'hot' OR few = 'warm'",
        ] {
            let plan = prepared_plan_of(&reader, sql);
            assert_eq!(
                filtered_rows(&plan),
                Precision::Inexact(hot_or_warm),
                "{sql}"
            );
            let stats = scan_column(&plan, "few");
            assert_eq!(stats.distinct_count, Precision::Inexact(2), "{sql}");
            assert_eq!(stats.null_count, Precision::Inexact(0), "{sql}");
        }
        // Beside another filter DataFusion cannot estimate, its default holds once for both. An
        // equality it estimates leaves the default to the values alone.
        let compound =
            format!("SELECT n FROM supertable WHERE few IN ('hot', 'warm') AND {OPAQUE_CONJUNCT}");
        assert_eq!(
            filtered_rows(&prepared_plan_of(&reader, &compound)),
            Precision::Inexact(hot_or_warm).with_estimated_selectivity(DEFAULT_FILTER_SELECTIVITY),
            "{compound}"
        );
        // A list of one value repeated, or beside a NULL, which matches no row, keeps that
        // value's rows.
        for sql in [
            "SELECT n FROM supertable WHERE few IN ('hot', 'hot', 'hot', 'hot')",
            "SELECT n FROM supertable WHERE few IN ('hot', NULL)",
        ] {
            assert_eq!(
                filtered_rows(&prepared_plan_of(&reader, sql)),
                Precision::Inexact(hot.few),
                "{sql}"
            );
        }
        let beside = "SELECT n FROM supertable WHERE few IN ('hot', 'warm') AND many = 'hot'";
        let plan = prepared_plan_of(&reader, beside);
        assert_eq!(
            filtered_rows(&plan),
            Precision::Inexact(hot_or_warm)
                .with_estimated_selectivity(1.0 / many_values(&plan) as f64),
            "{beside}"
        );
        // A value one row holds keeps that row.
        let rare = "SELECT n FROM supertable WHERE few = 'rare'";
        let root = statistics_of(prepared_plan_of(&reader, rare).as_ref()).num_rows;
        assert_eq!(root.get_value(), Some(&1), "{rare}");
        // A value no row holds keeps none.
        let absent = format!("SELECT n FROM supertable WHERE few = '{COUNTED_ABSENT}'");
        let root = statistics_of(prepared_plan_of(&reader, &absent).as_ref()).num_rows;
        assert_eq!(root.get_value(), Some(&0), "{absent}");
        // Every other scan keeps its estimate: `few` keeps its distinct values and the scan the
        // rows it hands on.
        let assert_estimate_kept = |reader: &SupertableReader, sql: &str, read: usize| {
            let plan = prepared_plan_of(reader, sql);
            assert_ne!(
                scan_column(&plan, "few").distinct_count,
                Precision::Inexact(1),
                "{sql}"
            );
            assert_eq!(
                leaf_statistics(plan).num_rows,
                Precision::Inexact(read),
                "{sql}"
            );
        };
        let one_file =
            format!("SELECT n FROM supertable WHERE few = 'hot' AND n < {COUNTED_FILE_ROWS}");
        for (sql, read) in [
            // Two equalities.
            (
                "SELECT n FROM supertable WHERE few = 'hot' AND sparse = 'on'",
                table_rows,
            ),
            // A column the table does not count.
            (
                "SELECT n, few FROM supertable WHERE many = 'hot'",
                table_rows,
            ),
            (one_file.as_str(), COUNTED_FILE_ROWS),
            // The rows the index kept for `many`'s `mild`, read from its postings, all of them
            // `hot` in `few`.
            (
                "SELECT n FROM supertable WHERE few = 'hot' AND many = 'mild'",
                mild.many,
            ),
        ] {
            assert_estimate_kept(&reader, sql, read);
        }
        // The counts still hold a deleted row, so once rows are deleted a value keeps the
        // table's live share of its count, rounded up so a value some row holds keeps a row.
        st.delete(col("n").lt(lit(COUNTED_DELETED as i64)))
            .expect("delete");
        let reader = st.reader().expect("reader");
        let plan = prepared_plan_of(&reader, "SELECT n FROM supertable WHERE few = 'hot'");
        assert_eq!(
            filtered_rows(&plan),
            Precision::Inexact((hot.few * (table_rows - COUNTED_DELETED)).div_ceil(table_rows)),
            "after a delete"
        );
        let plan = prepared_plan_of(
            &reader,
            "SELECT n FROM supertable WHERE few IN ('hot', 'warm')",
        );
        assert_eq!(
            filtered_rows(&plan),
            Precision::Inexact((hot_or_warm * (table_rows - COUNTED_DELETED)).div_ceil(table_rows)),
            "values together after a delete"
        );
    }

    /// The estimate changes no answer: the filter above the scan still checks every row, a
    /// count still answers from the value counts, and a join gives the rows the table holds for
    /// it. A join hashes its smaller side: `warm` (600 rows) against `hot` (1,200), where without
    /// the counts the two tie at 1/NDV of the column and the side written first is hashed; and
    /// `hot` against `hot` or `warm` (1,800), which DataFusion alone guesses at a fifth of the
    /// table.
    #[test]
    fn a_keyword_equality_estimate_changes_no_answer_and_hashes_the_smaller_side() {
        let dir = TempDir::new().expect("tempdir");
        let st = counted_keyword_table(&dir);
        let reader = st.reader().expect("reader");
        let returned = |filter: &str| -> usize {
            let sql = format!("SELECT n FROM supertable WHERE {filter}");
            reader
                .query_sql(&sql)
                .expect(&sql)
                .iter()
                .map(RecordBatch::num_rows)
                .sum()
        };
        for CountedValue { value, few, many } in COUNTED_VALUES {
            for (column, rows) in [("few", few), ("many", many)] {
                let filter = format!("{column} = '{value}'");
                assert_eq!(returned(&filter), rows, "{filter}");
                let count = format!("SELECT count(*) FROM supertable WHERE {column} = '{value}'");
                assert_eq!(answer_count(&reader, &count), rows as i64, "{count}");
            }
        }
        let absent = format!("SELECT count(*) FROM supertable WHERE few = '{COUNTED_ABSENT}'");
        assert_eq!(answer_count(&reader, &absent), 0, "{absent}");
        // Values together, one of them absent or NULL, keep the rows of those present.
        let hot_or_warm = few_rows("hot").len() + few_rows("warm").len();
        for (filter, rows) in [
            ("few IN ('hot', 'warm')", hot_or_warm),
            ("few = 'hot' OR few = 'warm'", hot_or_warm),
            (
                &format!("few IN ('hot', '{COUNTED_ABSENT}')"),
                few_rows("hot").len(),
            ),
            ("few IN ('hot', NULL)", few_rows("hot").len()),
        ] {
            assert_eq!(returned(filter), rows, "{filter}");
        }
        let join = format!(
            "SELECT count(*) FROM supertable a JOIN supertable b \
             ON a.n % {JOIN_BUCKETS} = b.n % {JOIN_BUCKETS} \
             WHERE a.few = 'hot' AND b.few = 'warm'"
        );
        let plan = prepared_plan_of(&reader, &join);
        let hash = first_of::<HashJoinExec>(&plan).expect("a hash join");
        let warm = few_rows("warm");
        assert_eq!(
            statistics_of(hash.left().as_ref()).num_rows,
            Precision::Inexact(warm.len()),
            "{join}"
        );
        let pairs: usize = few_rows("hot")
            .iter()
            .map(|a| {
                warm.iter()
                    .filter(|b| *b % JOIN_BUCKETS == a % JOIN_BUCKETS)
                    .count()
            })
            .sum();
        assert!(pairs > 0, "{join}: the buckets pair some hot and warm rows");
        assert_eq!(answer_count(&reader, &join), pairs as i64, "{join}");
        // `hot` against `hot` or `warm`, each row with itself.
        let mixed = "SELECT count(*) FROM supertable a JOIN supertable b ON a.n = b.n \
             WHERE a.few IN ('hot', 'warm') AND b.few = 'hot'";
        let plan = prepared_plan_of(&reader, mixed);
        let hash = first_of::<HashJoinExec>(&plan).expect("a hash join");
        let hot = few_rows("hot");
        assert_eq!(
            statistics_of(hash.left().as_ref()).num_rows,
            Precision::Inexact(hot.len()),
            "{mixed}"
        );
        assert_eq!(answer_count(&reader, mixed), hot.len() as i64, "{mixed}");
    }
}
