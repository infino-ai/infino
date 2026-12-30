// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! Run a scan's `WHERE` as a Parquet row filter when the scan feeds an
//! `ORDER BY ... LIMIT` or a plain `LIMIT`. Every other scan keeps it in a
//! `FilterExec` above.
//!
//! `ORDER BY t LIMIT 10` keeps a cutoff, the 10th best `t` seen so far, and
//! DataFusion hands it down into the scan. As a row filter, the cutoff drops a
//! row before its other columns are decoded, and skips whole row groups once
//! it is tight:
//!
//! ```text
//!   SortExec TopK(fetch=10)       cutoff: t < 1372720120
//!          │                              │ handed down
//!   DataSourceExec   predicate = url LIKE '%x%' AND t < 1372720120
//!                    decode `url` and `t` first, the rest only for rows that pass
//! ```
//!
//! Under a plain `LIMIT` the scan also takes the limit, which the Parquet
//! reader counts after the row filter. It decodes the `WHERE`'s columns, then
//! the other columns only for the first rows that pass, not a whole batch:
//!
//! ```text
//!   GlobalLimitExec fetch=10
//!          │
//!   DataSourceExec   predicate = t >= 1672531200000, limit=10
//!                    decode `t` first, the rest only for 10 rows that pass
//! ```
//!
//! Without a `LIMIT` there is no cutoff or limit, and a row filter pays only
//! when the `WHERE` keeps almost no rows, which we can't know before reading
//! them.
//!
//! The rule:
//!   - runs before DataFusion's own rules and only marks the scan. DataFusion's
//!     filter pushdown then moves the `WHERE` into it and drops the
//!     `FilterExec`, which would hold rows back from the sort until it has a
//!     full batch, so the cutoff would never tighten.
//!   - walks down only through filters, projections and our scan meter (and,
//!     under a plain `LIMIT`, its per-partition limit). A join, an aggregate
//!     or another sort stops it. Through a projection, a sort column becomes
//!     the scan columns it's computed from (`length(s)` → `s`).
//!   - skips the scan if part of the `WHERE` can't move into it, like
//!     `random()` or a list column. That part stays in a `FilterExec`, which
//!     holds rows back from the sort, so the cutoff never tightens.
//!   - only fires for a `LIMIT` up to [`MAX_FETCH`]. Under `ORDER BY`, a bigger
//!     limit keeps a loose cutoff that drops few rows, and the row filter's
//!     second read pass then costs more than it saves on object storage. A
//!     plain `LIMIT` takes the same bound.
//!   - only fires when the columns it can skip hold at least [`MIN_SKIP_RATIO`]
//!     times the bytes of the columns it reads first: the sort's under
//!     `ORDER BY`, the `WHERE`'s under a plain `LIMIT`. Those are read anyway,
//!     so a scan of small extra columns gains less than the second pass costs.
//!     Bytes are uncompressed, as that's what decoding costs. A cold read pays
//!     compressed bytes, so if the skipped columns compress well, the ratio
//!     overstates what we save.
//!   - under `ORDER BY`, doesn't fire when every file reads selected rows of
//!     its row groups, at most [`MAX_FETCH`] in all: the rows a top-k handed
//!     the scan. There is next to nothing to skip, and the first pass would
//!     cost a read before the rest in every row group.
//!   - under a plain `LIMIT`, only fires on a Parquet scan (a scan of kept
//!     decoded columns hands over its first batch with nothing to decode)
//!     with a `WHERE` (one without takes the limit already) whose files read
//!     every row of the row groups they read. The Parquet reader's limit pruning swaps a file's row
//!     selections for whole row groups the statistics prove match, which would
//!     return the rows a tombstone deletes or an index ruled out.
//!
//! With a row filter on, the Parquet reader keeps the filter's decoded columns
//! of the row group it is reading, so it needn't decode them again for the rows
//! that pass. Parquet caps that cache at 100 MiB per row group, and each
//! partition reads one row group at a time, so with 16 partitions one scan can
//! hold 1.6 GiB that no memory reservation counts. Under a bounded budget the
//! rule caps it as it turns the filter on: the scan holds bytes from the
//! connection's allowance for these caches ([`PredicateCacheHold`]), split
//! over the scan's partitions, until its plan drops. Each partition asks for
//! what the cached columns take decoded in the scan's largest row group, from
//! the footers, at most Parquet's cap. A scan of enough bytes runs on at most
//! the session's target partitions once DataFusion splits its files by size; a
//! smaller one runs a partition per file. Scans running at the same time share
//! the allowance, so a scan that starts while others hold it caches less.
//!
//! Past its cap the reader decodes those columns again for the rows that pass,
//! so the rows are the same either way and the cost is CPU. At a 2 GiB budget
//! over 16 partitions a lone scan's cap is about 6 MiB, which holds a
//! 65,536-row group of a column up to about 92 bytes a row; a wider filtered
//! column, selected too and kept by most rows, costs about a third more user
//! CPU in the scan.

use std::sync::Arc;

use datafusion::{
    common::tree_node::{Transformed, TreeNode},
    config::ConfigOptions,
    datasource::{
        listing::PartitionedFile,
        physical_plan::{
            FileScanConfig, FileScanConfigBuilder, FileSource, ParquetFileReaderFactory,
            ParquetSource,
            parquet::{ParquetAccessPlan, RowGroupAccess, can_expr_be_pushed_down_with_schemas},
        },
        source::DataSourceExec,
    },
    error::Result as DfResult,
    object_store::path::Path as ObjPath,
    physical_expr::{
        PhysicalExpr,
        utils::{collect_columns, split_conjunction},
    },
    physical_expr_common::physical_expr::is_volatile,
    physical_optimizer::PhysicalOptimizerRule,
    physical_plan::{
        ExecutionPlan,
        filter::FilterExec,
        limit::{GlobalLimitExec, LocalLimitExec},
        metrics::ExecutionPlanMetricsSet,
        projection::ProjectionExec,
        replace_children_if_necessary,
        sorts::sort::SortExec,
    },
};
use parquet::arrow::async_reader::AsyncFileReader;
use rustc_hash::FxHashSet;

use crate::{
    memory::{ConnectionMemoryBudget, PredicateCacheHold},
    supertable::query::{
        exec::{cached_scan_exec::CachedScanExec, metered_exec::MeteredExec},
        provider::{ScanFooter, ScanFooters},
    },
};

/// Rule name, as DataFusion lists it in `EXPLAIN VERBOSE`.
const RULE_NAME: &str = "RowFilterUnderTopK";

/// Largest `LIMIT` (with its `OFFSET`) the rule turns the row filter on for.
const MAX_FETCH: usize = 10_000;

/// Least ratio of the bytes the row filter can skip to the bytes of the
/// columns it reads first for the rule to turn it on.
const MIN_SKIP_RATIO: u64 = 4;

/// The Parquet reader's own cap on its predicate cache, per row group: the
/// most a partition's cache holds when nothing caps it lower. Parquet 60.2's
/// default, which it doesn't export; check it when Parquet is upgraded.
const PARQUET_PREDICATE_CACHE_BYTES: usize = 100 << 20;

/// Turns on the row filter for a scan under `ORDER BY ... LIMIT` or a plain
/// `LIMIT`; see the module docs.
#[derive(Debug)]
pub(crate) struct RowFilterUnderTopK {
    /// The connection's budget, whose allowance caps the row filters' caches.
    budget: Arc<ConnectionMemoryBudget>,
}

impl RowFilterUnderTopK {
    pub(crate) fn new(budget: Arc<ConnectionMemoryBudget>) -> Self {
        Self { budget }
    }
}

impl PhysicalOptimizerRule for RowFilterUnderTopK {
    fn optimize(
        &self,
        plan: Arc<dyn ExecutionPlan>,
        config: &ConfigOptions,
    ) -> DfResult<Arc<dyn ExecutionPlan>> {
        let cache = PredicateCache {
            budget: &self.budget,
            config,
        };
        plan.transform_down(|node| {
            let (bound, fetch, input) = if let Some(sort) = node.downcast_ref::<SortExec>() {
                let sort_columns = column_names(sort.expr().iter().map(|e| &e.expr));
                (Bound::TopK(sort_columns), sort.fetch(), sort.input())
            } else if let Some(limit) = node.downcast_ref::<GlobalLimitExec>() {
                let fetch = limit.fetch().map(|fetch| limit.skip() + fetch);
                (Bound::Limit, fetch, limit.input())
            } else {
                return Ok(Transformed::no(node));
            };
            if fetch.is_none_or(|fetch| fetch > MAX_FETCH) {
                return Ok(Transformed::no(node));
            }
            let Some(input) = row_filtered(input, bound, Vec::new(), &cache)? else {
                return Ok(Transformed::no(node));
            };
            Ok(Transformed::yes(replace_children_if_necessary(
                Arc::clone(&node),
                vec![input],
            )?))
        })
        .map(|t| t.data)
    }

    fn name(&self) -> &str {
        RULE_NAME
    }

    fn schema_check(&self) -> bool {
        true
    }
}

/// How the rule caps the predicate caches of the scans it turns the row filter
/// on in; see the module docs.
struct PredicateCache<'a> {
    budget: &'a Arc<ConnectionMemoryBudget>,
    config: &'a ConfigOptions,
}

impl PredicateCache<'_> {
    /// The most partitions `scan` runs on. DataFusion splits the files of a
    /// scan of enough bytes into at most the session's target partitions; a
    /// smaller scan runs a partition per file group, as planned, which may be
    /// more or fewer. A scan of no more rows than a batch isn't split either,
    /// and caches no more than those rows.
    fn partitions(&self, scan: &FileScanConfig) -> usize {
        let target = self.config.execution.target_partitions.max(1);
        let bytes: u64 = scan
            .file_groups
            .iter()
            .flat_map(|group| group.iter())
            .map(PartitionedFile::effective_size)
            .sum();
        let optimizer = &self.config.optimizer;
        if optimizer.repartition_file_scans && bytes >= optimizer.repartition_file_min_size as u64 {
            target
        } else {
            scan.file_groups.len()
        }
    }

    /// `source` with its partitions' predicate caches capped from the
    /// connection's allowance, which the source's readers hold until the plan
    /// drops. Each of the `partitions` asks for a row group's cached columns,
    /// at most Parquet's own cap, so a scan of narrow columns leaves the rest
    /// to the connection's other scans. Unchanged under a measure-only budget.
    fn capped(
        &self,
        source: ParquetSource,
        partitions: usize,
        row_group_bytes: u64,
    ) -> ParquetSource {
        let per_partition = usize::try_from(row_group_bytes)
            .unwrap_or(usize::MAX)
            .min(PARQUET_PREDICATE_CACHE_BYTES);
        let Some(hold) = self.budget.hold_predicate_cache(partitions * per_partition) else {
            return source;
        };
        // Without readers to hold the bytes, the scan caches nothing.
        let (cap, readers) = match source.parquet_file_reader_factory() {
            Some(readers) => (hold.bytes() / partitions, Arc::clone(readers)),
            None => return with_predicate_cache_bytes(source, 0),
        };
        with_predicate_cache_bytes(source, cap).with_parquet_file_reader_factory(Arc::new(
            HoldingReaders {
                readers,
                _hold: hold,
            },
        ))
    }
}

/// `source` with each partition's predicate cache capped at `bytes`.
fn with_predicate_cache_bytes(source: ParquetSource, bytes: usize) -> ParquetSource {
    let mut options = source.table_parquet_options().clone();
    options.global.max_predicate_cache_size = Some(bytes);
    source.with_table_parquet_options(options)
}

/// A scan's readers, holding the bytes its predicate caches may use for as long
/// as the scan's plan lives.
#[derive(Debug)]
struct HoldingReaders {
    readers: Arc<dyn ParquetFileReaderFactory>,
    _hold: PredicateCacheHold,
}

impl ParquetFileReaderFactory for HoldingReaders {
    fn create_reader(
        &self,
        partition_index: usize,
        partitioned_file: PartitionedFile,
        metadata_size_hint: Option<usize>,
        metrics: &ExecutionPlanMetricsSet,
    ) -> DfResult<Box<dyn AsyncFileReader + Send>> {
        self.readers.create_reader(
            partition_index,
            partitioned_file,
            metadata_size_hint,
            metrics,
        )
    }
}

/// What bounds the rows a scan hands up.
enum Bound {
    /// `ORDER BY ... LIMIT`, with the sort's columns as the plan below names
    /// them.
    TopK(FxHashSet<String>),
    /// A plain `LIMIT`.
    Limit,
}

/// `plan` with the row filter turned on in the scan at the bottom, or `None`
/// if the walk stops first. `filters` are the `WHERE` parts seen on the way
/// down.
fn row_filtered(
    plan: &Arc<dyn ExecutionPlan>,
    mut bound: Bound,
    mut filters: Vec<Arc<dyn PhysicalExpr>>,
    cache: &PredicateCache<'_>,
) -> DfResult<Option<Arc<dyn ExecutionPlan>>> {
    // Reached our table scan: the meter and the Parquet scan it wraps.
    if let Some(meter) = plan.downcast_ref::<MeteredExec>() {
        // A scan of kept decoded columns decodes every row of the columns it
        // keeps; the row filter decodes the columns the cutoff doesn't read
        // only for the rows that pass. Where the row filter applies, the
        // Parquet scan the kept columns stand in for serves the statement.
        if let Some(cached) = meter.input().downcast_ref::<CachedScanExec>() {
            // Under a plain `LIMIT` the gather stops after the scan's first
            // batch, which kept columns hand over with nothing to decode. A
            // scan of only the rows an index chose (a top-k it answered)
            // reads the other columns for just those rows already.
            if matches!(bound, Bound::Limit) || cached.reads_chosen_rows() {
                return Ok(None);
            }
            return row_filtered(cached.parquet(), bound, filters, cache);
        }
        let (Some(scan), Some(footers)) = (
            meter.input().downcast_ref::<DataSourceExec>(),
            meter.footers(),
        ) else {
            return Ok(None);
        };
        let Some(scan) = with_row_filter(scan, footers, &bound, &filters, cache) else {
            return Ok(None);
        };
        return Ok(Some(match bound {
            Bound::TopK(_) => replace_children_if_necessary(Arc::clone(plan), vec![scan])?,
            // The scan now runs the whole `WHERE` before it counts rows, so
            // the `LIMIT` may reach it.
            Bound::Limit => meter.passing_limits(scan),
        }));
    }
    if let Some(filter) = plan.downcast_ref::<FilterExec>() {
        // Collect the `WHERE` parts; the scan checks they can all move into it.
        filters.extend(split_conjunction(filter.predicate()).into_iter().cloned());
    } else if let Some(projection) = plan.downcast_ref::<ProjectionExec>() {
        // A filter above uses this projection's names, not the scan's, so we
        // can't check it. Rare; stop.
        if !filters.is_empty() {
            return Ok(None);
        }
        // Map each sort column to the scan columns it's computed from:
        // `l = length(s)` becomes `s`.
        if let Bound::TopK(sort_columns) = &mut bound {
            *sort_columns = column_names(
                projection
                    .expr()
                    .iter()
                    .filter(|e| sort_columns.contains(&e.alias))
                    .map(|e| &e.expr),
            );
        }
    } else if matches!(bound, Bound::Limit) && plan.downcast_ref::<LocalLimitExec>().is_some() {
        // A partition's share of the same `LIMIT`.
    } else {
        // A join, an aggregate or another sort ends the walk. Repartitions and
        // coalesces come later, from DataFusion's rules.
        return Ok(None);
    }
    let [child] = plan.children()[..] else {
        return Ok(None);
    };
    // Rebuild this node over the marked scan below it.
    row_filtered(child, bound, filters, cache)?
        .map(|child| replace_children_if_necessary(Arc::clone(plan), vec![child]))
        .transpose()
}

/// Columns the `exprs` read, by name.
fn column_names<'a>(exprs: impl Iterator<Item = &'a Arc<dyn PhysicalExpr>>) -> FxHashSet<String> {
    exprs
        .flat_map(collect_columns)
        .map(|c| c.name().to_owned())
        .collect()
}

/// `scan` with its row filter turned on, or `None` to leave it as it is.
fn with_row_filter(
    scan: &DataSourceExec,
    footers: &ScanFooters,
    bound: &Bound,
    filters: &[Arc<dyn PhysicalExpr>],
    cache: &PredicateCache<'_>,
) -> Option<Arc<dyn ExecutionPlan>> {
    // Only a Parquet scan has a row filter.
    let config = scan.data_source().downcast_ref::<FileScanConfig>()?;
    let parquet = config.file_source().downcast_ref::<ParquetSource>()?;
    // Every part of the `WHERE` must move into the scan, so no `FilterExec`
    // is left.
    let schema = parquet.table_schema().table_schema();
    if !filters
        .iter()
        .all(|f| !is_volatile(f) && can_expr_be_pushed_down_with_schemas(f, schema))
    {
        return None;
    }
    // The columns read for every row: the sort's, whose cutoff checks each
    // row, or under a plain `LIMIT` the `WHERE`'s.
    let where_columns;
    let first_columns = match bound {
        // A scan of the few rows a top-k handed it (or any it selected) decodes little past the
        // sort column, and the row filter's first pass would only be a read before the rest.
        Bound::TopK(_) if selects_few_rows(config) => return None,
        Bound::TopK(sort_columns) => sort_columns,
        Bound::Limit => {
            if filters.is_empty() || selects_rows(config) {
                return None;
            }
            where_columns = column_names(filters.iter());
            &where_columns
        }
    };
    // Worth it only when the columns not read first are big enough.
    let files = scan_footers(config, footers);
    let read = read_columns(config)?;
    let (first_bytes, skippable_bytes) = column_bytes(&files, &read, first_columns);
    // Zero bytes read first means the sort or `WHERE` reads no column
    // (`ORDER BY random()`). Nothing narrows the rows before the rest are
    // decoded, so the row filter would only run the `WHERE`.
    if first_bytes == 0 || skippable_bytes < MIN_SKIP_RATIO * first_bytes {
        return None;
    }
    // The reader caches the columns its filter reads that the scan also hands
    // up: the `WHERE`'s, and a top-k's sort columns, whose cutoff is a filter too.
    let mut cached = column_names(filters.iter());
    if let Bound::TopK(sort_columns) = bound {
        cached.extend(sort_columns.iter().cloned());
    }
    let row_group_bytes = largest_row_group_bytes(&files, &read, &cached);
    // The `WHERE` itself arrives later, from DataFusion's filter pushdown.
    let source = cache.capped(
        parquet
            .clone()
            .with_pushdown_filters(true)
            .with_reorder_filters(true),
        cache.partitions(config),
        row_group_bytes,
    );
    let config = FileScanConfigBuilder::from(config.clone())
        .with_source(Arc::new(source))
        .build();
    Some(DataSourceExec::from_data_source(config))
}

/// Whether every file of `config` reads selected rows of the row groups it
/// reads, and at most [`MAX_FETCH`] of them in all: a scan of the rows a
/// top-k handed it, which a row filter has nothing to skip in. `false` when a
/// file reads a whole row group, or carries no access plan to say.
fn selects_few_rows(config: &FileScanConfig) -> bool {
    let mut rows = 0usize;
    for file in config.file_groups.iter().flat_map(|group| group.iter()) {
        let Some(plan) = file.extension::<ParquetAccessPlan>() else {
            return false;
        };
        for access in plan.inner() {
            match access {
                RowGroupAccess::Skip => {}
                RowGroupAccess::Scan => return false,
                RowGroupAccess::Selection(selection) => {
                    rows = rows.saturating_add(selection.row_count());
                }
            }
        }
    }
    rows <= MAX_FETCH
}

/// Whether a file of `config` reads only some rows of a row group it reads:
/// the rows a tombstone deletes or an index rules out are skipped that way.
fn selects_rows(config: &FileScanConfig) -> bool {
    config
        .file_groups
        .iter()
        .flat_map(|group| group.iter())
        .filter_map(|file| file.extension::<ParquetAccessPlan>())
        .any(|plan| {
            plan.inner()
                .iter()
                .any(|access| matches!(access, RowGroupAccess::Selection(_)))
        })
}

/// The columns `config` reads, by name.
fn read_columns(config: &FileScanConfig) -> Option<FxHashSet<String>> {
    let schema = config.projected_schema().ok()?;
    Some(schema.fields().iter().map(|f| f.name().clone()).collect())
}

/// The footers of the files `config` reads, each once: a file split into byte
/// ranges sits in several groups. Taken out of the cache, so its lock isn't
/// held while they're read.
fn scan_footers(config: &FileScanConfig, footers: &ScanFooters) -> Vec<Arc<ScanFooter>> {
    let paths: FxHashSet<&ObjPath> = config
        .file_groups
        .iter()
        .flat_map(|group| group.iter())
        .map(|file| &file.object_meta.location)
        .collect();
    paths
        .into_iter()
        .filter_map(|path| footers.get(path).map(|f| Arc::clone(f.value())))
        .collect()
}

/// An estimate of the most the `cached` columns of `read` take decoded in any
/// one row group of `files`, up to Parquet's own cap: no partition's cache
/// holds more, so the walk stops there.
fn largest_row_group_bytes(
    files: &[Arc<ScanFooter>],
    read: &FxHashSet<String>,
    cached: &FxHashSet<String>,
) -> u64 {
    let cap = PARQUET_PREDICATE_CACHE_BYTES as u64;
    let columns: Vec<&str> = cached.intersection(read).map(String::as_str).collect();
    let mut largest = 0;
    for footer in files {
        largest = largest.max(footer.largest_row_group_bytes(&columns));
        if largest >= cap {
            return cap;
        }
    }
    largest
}

/// Stored bytes of the columns `read`, as `(first_columns, the rest)`, over
/// `files`. Each footer has its column totals by name, so this costs files x
/// columns read.
fn column_bytes(
    files: &[Arc<ScanFooter>],
    read: &FxHashSet<String>,
    first_columns: &FxHashSet<String>,
) -> (u64, u64) {
    let (mut first_bytes, mut skippable_bytes) = (0, 0);
    for footer in files {
        for column in read {
            let Some(bytes) = footer.column_bytes(column) else {
                continue;
            };
            if first_columns.contains(column) {
                first_bytes += bytes;
            } else {
                skippable_bytes += bytes;
            }
        }
    }
    (first_bytes, skippable_bytes)
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use datafusion::{
        arrow::datatypes::{DataType, Field, Schema},
        config::ConfigOptions,
        datasource::{
            listing::PartitionedFile,
            physical_plan::{FileGroup, FileScanConfig, FileScanConfigBuilder, ParquetSource},
        },
        execution::object_store::ObjectStoreUrl,
    };

    use crate::{
        memory::ConnectionMemoryBudget, supertable::query::topk_row_filter::PredicateCache,
    };

    /// A scan of `groups` file groups of `files_per_group` files of `file_bytes` each.
    fn scan(groups: usize, files_per_group: usize, file_bytes: u64) -> FileScanConfig {
        let schema = Arc::new(Schema::new(vec![Field::new("a", DataType::Int64, false)]));
        let groups = (0..groups)
            .map(|group| {
                FileGroup::new(
                    (0..files_per_group)
                        .map(|file| {
                            PartitionedFile::new(format!("g{group}f{file}.parquet"), file_bytes)
                        })
                        .collect(),
                )
            })
            .collect();
        FileScanConfigBuilder::new(
            ObjectStoreUrl::parse("infino-test://t/").expect("url"),
            Arc::new(ParquetSource::new(schema)),
        )
        .with_file_groups(groups)
        .build()
    }

    #[test]
    fn a_scan_counts_the_partitions_it_runs_on() {
        // Each case is (target partitions, file groups, files a group, bytes a file, partitions):
        //  - a scan under the split size runs a partition per group, fewer than the target or more.
        //  - one at or over it is split into the target, whatever its groups.
        //  - with file splitting off, a big scan keeps its groups too.
        let split = ConfigOptions::new().optimizer.repartition_file_min_size as u64;
        let budget = ConnectionMemoryBudget::measured();
        for (target, groups, files, bytes, want) in [
            (16, 1, 1, split / 2, 1),
            (16, 3, 1, split / 4, 3),
            (1, 3, 1, split / 4, 3),
            (1, 40, 1, 1, 40),
            (16, 1, 1, split, 16),
            (16, 1, 4, split, 16),
            (16, 40, 1, split, 16),
            (1, 3, 1, split, 1),
        ] {
            let mut config = ConfigOptions::new();
            config.execution.target_partitions = target;
            let cache = PredicateCache {
                budget: &budget,
                config: &config,
            };
            let got = cache.partitions(&scan(groups, files, bytes));
            assert_eq!(
                got, want,
                "target {target}, {groups} groups of {files} files of {bytes} bytes"
            );
        }
        let mut config = ConfigOptions::new();
        config.execution.target_partitions = 16;
        config.optimizer.repartition_file_scans = false;
        let cache = PredicateCache {
            budget: &budget,
            config: &config,
        };
        assert_eq!(cache.partitions(&scan(3, 1, split * 4)), 3);
    }
}
