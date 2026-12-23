// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! The counts of a `GROUP BY date_trunc(unit, column)` with `COUNT(*)` over a
//! selection the scan answers exactly, for the superfiles whose every row falls
//! in one bucket: each such superfile's count is its selected rows, worked out
//! from the index, with no column read.
//!
//! A superfile's statistics put every row in one bucket when the column holds
//! no NULL there and its lowest and highest values truncate to the same
//! instant: truncation keeps order, so every value between them truncates to
//! it too. A time-ordered table of small files, logs among them, has most of
//! its files so.
//!
//! A superfile whose rows span a few buckets, over a range-indexed column, is
//! counted here too: its selection's rows, from the index, split by the range
//! index's rows of each bucket but the one whose rows the index spends the most
//! bytes on, which holds the rest. No column is read for it either, and the
//! range index's rows are read beside the selection's postings, not after them:
//! the buckets come from the file's statistics, so the count's own task for
//! each file it keeps reads them on the reader it opened for the selection, and
//! splits the file's rows as soon as both are in. A spanning file is read so
//! even when its selection turns out empty: a round saved for a few reads that
//! may go unused.
//!
//! The covered-aggregate rewrite plans the grouping as a sum, by bucket, over
//! this table's rows (one per bucket of the superfiles it counts) and the
//! truncated rows of a scan of the other superfiles.

use std::{
    cmp::Reverse,
    collections::{HashMap, HashSet},
    sync::Arc,
};

use arrow::compute::cast;
use arrow_array::{ArrayRef, Int64Array, RecordBatch};
use arrow_schema::{DataType, Field, Schema, SchemaRef, TimeUnit};
use async_trait::async_trait;
use datafusion::{
    catalog::{Session, TableProvider},
    datasource::memory::MemorySourceConfig,
    error::{DataFusionError, Result as DfResult},
    logical_expr::{Expr, TableType},
    physical_plan::ExecutionPlan,
    scalar::ScalarValue,
};
use futures::future::try_join_all;
use parquet::file::statistics::Statistics as ParquetStatistics;
use roaring::RoaringBitmap;
use uuid::Uuid;

use crate::{
    superfile::{SuperfileReader, range::signed_key},
    supertable::{
        SuperfileEntry,
        error::QueryError,
        manifest::ManifestSnapshot,
        query::{
            exec::common::{file_adapter, take_file_columns},
            provider::{RowsWork, SupertableProvider},
        },
        schema::FieldId,
    },
};

/// Most buckets a superfile may span and still be counted from the index ([`Truncation::spans`]):
/// each but one is a read of the range index. A file spanning more is scanned.
pub(crate) const MAX_SPANNED_BUCKETS: i64 = 16;

/// Most of a spanning superfile's rows the row groups straddling a bucket's start may hold, one
/// in this many, for the file to be split by its row groups' statistics: their values are read,
/// and past a quarter of the column that read is no saving over the range index's.
const ROW_GROUP_SPLIT_DIVISOR: u64 = 4;

/// The column holding each bucket's start.
pub(crate) const TIME_BUCKET: &str = "__time_bucket";
/// The column holding each bucket's count.
pub(crate) const TIME_BUCKET_COUNT: &str = "__time_bucket_count";

/// Nanoseconds in each time unit a timestamp column counts in.
const NANOS_PER_SECOND: i64 = 1_000_000_000;
const NANOS_PER_MILLISECOND: i64 = 1_000_000;
const NANOS_PER_MICROSECOND: i64 = 1_000;
const NANOS_PER_NANOSECOND: i64 = 1;
/// Seconds in a minute, minutes in an hour, hours in a day.
const SECONDS_PER_MINUTE: i64 = 60;
const MINUTES_PER_HOUR: i64 = 60;
const HOURS_PER_DAY: i64 = 24;

/// The time zones whose local time is UTC's, as Arrow and DataFusion spell
/// them: `date_trunc` over a timestamp in one truncates as over one without a
/// zone.
const UTC_ZONES: [&str; 4] = ["UTC", "+00:00", "Z", "Etc/UTC"];

/// Nanoseconds in each unit `date_trunc` takes that truncating a timestamp
/// without a time zone (or in UTC) floors to a multiple of: no month or year,
/// whose lengths vary, and no unit below a second, which some column units
/// cannot hold whole.
fn unit_nanos(unit: &str) -> Option<i64> {
    let minute = SECONDS_PER_MINUTE * NANOS_PER_SECOND;
    let hour = MINUTES_PER_HOUR * minute;
    match unit.to_ascii_lowercase().as_str() {
        "second" => Some(NANOS_PER_SECOND),
        "minute" => Some(minute),
        "hour" => Some(hour),
        "day" => Some(HOURS_PER_DAY * hour),
        _ => None,
    }
}

/// `date_trunc(unit, …)` over a column of timestamps without a time zone, or
/// in UTC: the start of each value's bucket, in the column's unit.
#[derive(Debug, Clone)]
pub(crate) struct Truncation {
    /// A bucket's length in the column's unit.
    length: i64,
    /// The column's type, the timestamps the buckets are made of.
    data_type: DataType,
}

impl Truncation {
    /// The truncation to `unit` of a column of `data_type`; `None` when it is
    /// not a timestamp without a zone or in UTC, or `unit` is not one
    /// [`unit_nanos`] takes. In any other zone an hour or a day starts at a
    /// local instant the floor does not find.
    pub(crate) fn new(unit: &str, data_type: &DataType) -> Option<Self> {
        let DataType::Timestamp(time_unit, zone) = data_type else {
            return None;
        };
        if zone
            .as_deref()
            .is_some_and(|zone| !UTC_ZONES.contains(&zone))
        {
            return None;
        }
        let per_unit = match time_unit {
            TimeUnit::Second => NANOS_PER_SECOND,
            TimeUnit::Millisecond => NANOS_PER_MILLISECOND,
            TimeUnit::Microsecond => NANOS_PER_MICROSECOND,
            TimeUnit::Nanosecond => NANOS_PER_NANOSECOND,
        };
        Some(Self {
            length: unit_nanos(unit)? / per_unit,
            data_type: data_type.clone(),
        })
    }

    /// The start of `value`'s bucket; `None` when it lies below `i64::MIN`.
    fn bucket(&self, value: i64) -> Option<i64> {
        value.div_euclid(self.length).checked_mul(self.length)
    }

    /// The value of a timestamp statistic in the column's unit, `None` for a
    /// NULL or another unit.
    fn value(&self, scalar: &ScalarValue) -> Option<i64> {
        let DataType::Timestamp(time_unit, _) = &self.data_type else {
            return None;
        };
        match (scalar, time_unit) {
            (ScalarValue::TimestampSecond(v, _), TimeUnit::Second)
            | (ScalarValue::TimestampMillisecond(v, _), TimeUnit::Millisecond)
            | (ScalarValue::TimestampMicrosecond(v, _), TimeUnit::Microsecond)
            | (ScalarValue::TimestampNanosecond(v, _), TimeUnit::Nanosecond) => *v,
            _ => None,
        }
    }

    /// The one bucket every row of `entry` falls in, from its statistics of
    /// the column `field`: it holds no NULL, and its lowest and highest values
    /// share a bucket. `None` when they do not, or the statistics cannot say.
    pub(crate) fn single_bucket(&self, entry: &SuperfileEntry, field: FieldId) -> Option<i64> {
        let stats = entry.scalar_stats.column(field)?;
        if stats.null_count() != Some(0) {
            return None;
        }
        let (min, max) = stats.min_max_values()?;
        let (low, high) = (
            self.bucket(self.value(&min)?)?,
            self.bucket(self.value(&max)?)?,
        );
        (low == high).then_some(low)
    }

    /// The buckets every row of `entry` falls in, from its statistics of the column `field`,
    /// when they are from two to [`MAX_SPANNED_BUCKETS`]: it holds no NULL there, and its lowest
    /// and highest values truncate to buckets that far apart. `None` otherwise, or when the
    /// statistics cannot say.
    pub(crate) fn spans(&self, entry: &SuperfileEntry, field: FieldId) -> Option<Spanned> {
        let stats = entry.scalar_stats.column(field)?;
        if stats.null_count() != Some(0) {
            return None;
        }
        let (min, max) = stats.min_max_values()?;
        let (low, high) = (
            self.bucket(self.value(&min)?)?,
            self.bucket(self.value(&max)?)?,
        );
        let spanned = high.checked_sub(low)? / self.length + 1;
        if !(2..=MAX_SPANNED_BUCKETS).contains(&spanned) {
            return None;
        }
        let buckets: Vec<i64> = (0..spanned)
            .map(|at| low.checked_add(at * self.length))
            .collect::<Option<_>>()?;
        Some(Spanned { buckets })
    }

    /// The keys of `bucket`'s values in a range index over the column: the
    /// interval from its start to the last value before the next bucket's,
    /// or to `i64::MAX` for the bucket no next one follows.
    fn keys(&self, bucket: i64) -> (u64, u64) {
        let last = bucket.saturating_add(self.length - 1);
        (signed_key(bucket), signed_key(last))
    }
}

/// Each row group's lowest and highest values of the `name` column of `reader`'s superfile, from
/// its footer, as integers in the column's unit: `None` unless the file stores the column as the
/// table names and types it, as a top-level 64-bit integer (a timestamp's physical type), and
/// every row group records exact bounds and no NULL.
fn row_group_bounds(
    manifest: &ManifestSnapshot,
    reader: &SuperfileReader,
    name: &str,
) -> Option<Vec<(i64, i64)>> {
    if file_adapter(manifest, reader).is_some() {
        return None;
    }
    let metadata = reader.parquet_metadata();
    let schema = metadata.file_metadata().schema_descr();
    let leaf =
        (0..schema.num_columns()).find(|&leaf| schema.column(leaf).path().parts() == [name])?;
    metadata
        .row_groups()
        .iter()
        .map(|row_group| match row_group.column(leaf).statistics()? {
            statistics @ ParquetStatistics::Int64(bounds)
                if statistics.null_count_opt() == Some(0)
                    && statistics.min_is_exact()
                    && statistics.max_is_exact() =>
            {
                Some((*bounds.min_opt()?, *bounds.max_opt()?))
            }
            _ => None,
        })
        .collect()
}

/// A superfile whose rows span buckets ([`Truncation::spans`]).
#[derive(Debug)]
pub(crate) struct Spanned {
    /// The buckets its rows fall in, ascending.
    buckets: Vec<i64>,
}

/// The rows of each bucket of a spanning superfile, read beside its selection; `None` for a file
/// neither split can serve, whose selected rows' values are read instead.
type BucketRows = Option<SplitRows>;

/// How a spanning superfile's rows are split by bucket.
#[derive(Debug)]
enum SplitRows {
    /// By its row groups' statistics: the rows of each row group whose lowest and highest values
    /// share a bucket, in `buckets`' order, and the bucket of each row of the row groups that
    /// straddle one, in row order.
    RowGroups {
        known: Vec<RoaringBitmap>,
        straddling: Vec<(u32, i64)>,
    },
    /// By the range index: the rows of each bucket but one, the rest, in `buckets`' order with
    /// the rest's left `None`, and which bucket is the rest.
    Range {
        rest: usize,
        rows: Vec<Option<RoaringBitmap>>,
    },
}

/// A table of one row per bucket of the superfiles it counts, each with its
/// rows of the selection.
#[derive(Debug)]
pub(crate) struct TimeBuckets {
    /// The table, restricted to the superfiles counted.
    table: SupertableProvider,
    /// Each counted superfile's bucket.
    buckets: HashMap<Uuid, i64>,
    /// How each counted superfile whose rows span buckets is split, shared with the count's
    /// tasks.
    split: Arc<BucketSplit>,
    /// The `WHERE`'s conjuncts, every one answered exactly by the scan.
    filters: Vec<Expr>,
    schema: SchemaRef,
}

/// The split of each spanning file a count by time bucket keeps ([`RowsWork`]): its bucket rows
/// read beside its selection, then its rows counted by bucket.
#[derive(Debug)]
struct BucketSplit {
    /// The table the spanning files' values are read from, when they have no range index.
    table: SupertableProvider,
    /// Each counted superfile whose rows span buckets.
    spanned: HashMap<Uuid, Spanned>,
    /// The truncated column: its name, id and type.
    column: (String, FieldId, DataType),
    truncation: Truncation,
}

impl TimeBuckets {
    /// The buckets of `buckets`' superfiles over the rows `filters` hold in
    /// `table`'s snapshot (restricted to those superfiles), each bucket typed
    /// `bucket_type`, the grouping's own output type.
    pub(crate) fn new(
        table: SupertableProvider,
        buckets: HashMap<Uuid, i64>,
        spanned: HashMap<Uuid, Spanned>,
        column: (String, FieldId, DataType),
        truncation: Truncation,
        filters: Vec<Expr>,
        bucket_type: DataType,
    ) -> Self {
        let schema = Arc::new(Schema::new(vec![
            Field::new(TIME_BUCKET, bucket_type, false),
            Field::new(TIME_BUCKET_COUNT, DataType::Int64, false),
        ]));
        let split = Arc::new(BucketSplit {
            table: table.sibling(),
            spanned,
            column,
            truncation,
        });
        Self {
            table,
            buckets,
            split,
            filters,
            schema,
        }
    }
}

impl BucketSplit {
    /// The rows of each of `spanned`'s buckets in `reader`'s superfile, with nothing the
    /// selection reads awaited, so the count runs this beside the selection rather than after it:
    /// by the row groups' statistics where they put most rows in one bucket each
    /// ([`Self::row_group_rows`]), otherwise by the range index ([`Self::range_index_rows`]).
    async fn bucket_rows(
        &self,
        reader: &Arc<SuperfileReader>,
        spanned: &Spanned,
    ) -> DfResult<BucketRows> {
        if let Some(split) = self.row_group_rows(reader, spanned).await? {
            return Ok(Some(split));
        }
        self.range_index_rows(reader, spanned).await
    }

    /// The rows of each of `spanned`'s buckets in `reader`'s superfile from its footer: a row
    /// group whose lowest and highest values share a bucket holds rows of that bucket alone, read
    /// from nothing; only the values of the row groups that straddle a bucket's start are read.
    /// A table clustered in time, as a log is, has about one such row group per bucket boundary,
    /// so a file is split for a few hundred kilobytes where its range index would read rows of
    /// every bucket but one.
    ///
    /// `None` when the footer cannot say (a column stored under another name or type, a row group
    /// without exact statistics, or one holding a NULL), or when the straddling row groups hold
    /// more than one row in [`ROW_GROUP_SPLIT_DIVISOR`] of the file: reading that much of the
    /// column is then no saving.
    async fn row_group_rows(
        &self,
        reader: &Arc<SuperfileReader>,
        spanned: &Spanned,
    ) -> DfResult<BucketRows> {
        let manifest = self.table.manifest();
        let Some(bounds) = row_group_bounds(manifest.as_ref(), reader, &self.column.0) else {
            return Ok(None);
        };
        let metadata = reader.parquet_metadata();
        let mut known = vec![RoaringBitmap::new(); spanned.buckets.len()];
        let mut straddling = RoaringBitmap::new();
        let mut start: u32 = 0;
        for (row_group, (min, max)) in metadata.row_groups().iter().zip(bounds) {
            let Some(end) = u32::try_from(row_group.num_rows())
                .ok()
                .and_then(|rows| start.checked_add(rows))
            else {
                return Ok(None);
            };
            let (low, high) = (self.truncation.bucket(min), self.truncation.bucket(max));
            match low.filter(|low| Some(*low) == high) {
                Some(bucket) => match spanned.buckets.binary_search(&bucket) {
                    Ok(at) => {
                        known[at].insert_range(start..end);
                    }
                    // A row group outside the file's own bounds: the footer and the statistics
                    // disagree, so neither is trusted.
                    Err(_) => return Ok(None),
                },
                None => {
                    straddling.insert_range(start..end);
                }
            }
            start = end;
        }
        if straddling.len().saturating_mul(ROW_GROUP_SPLIT_DIVISOR) > u64::from(start) {
            return Ok(None);
        }
        let buckets = match straddling.is_empty() {
            true => Vec::new(),
            false => self.row_buckets(reader, &straddling).await?,
        };
        Ok(Some(SplitRows::RowGroups {
            known,
            straddling: straddling.iter().zip(buckets).collect(),
        }))
    }

    /// The range index's rows of each of `spanned`'s buckets but the rest, the bucket whose rows
    /// the index spends the most bytes on (the earliest of a tie), so the costliest is the one not
    /// read: from `reader`, its directory read, then every other bucket read at once. `None` for
    /// a file without the column's range index.
    async fn range_index_rows(
        &self,
        reader: &Arc<SuperfileReader>,
        spanned: &Spanned,
    ) -> DfResult<BucketRows> {
        let (_, field, data_type) = &self.column;
        let keys: Vec<(u64, u64)> = spanned
            .buckets
            .iter()
            .map(|&bucket| self.truncation.keys(bucket))
            .collect();
        let Some(spent) = reader
            .range_block_bytes(*field, data_type, &keys)
            .await
            .map_err(QueryError::from)?
        else {
            return Ok(None);
        };
        let rest = (0..spent.len())
            .max_by_key(|&at| (spent[at], Reverse(at)))
            .ok_or_else(|| DataFusionError::Internal("a spanning file has buckets".into()))?;
        let pool = &self.table.manifest().options.reader_pool;
        let rows = try_join_all(keys.iter().enumerate().map(|(at, &(lo, hi))| async move {
            if at == rest {
                return Ok(Some(None));
            }
            reader
                .range_rows(*field, data_type, lo, hi, Some(pool))
                .await
                .map(|rows| rows.map(Some))
        }))
        .await
        .map_err(QueryError::from)?;
        // A bucket the file has no range index for: none of them is read from the index.
        Ok(rows
            .into_iter()
            .collect::<Option<Vec<_>>>()
            .map(|rows| SplitRows::Range { rest, rows }))
    }

    /// The live `rows` of `reader`'s superfile (a selection, its deleted rows left out), by
    /// bucket of `spanned`, which every row of the file falls in. Split by row groups, each
    /// bucket counts the rows it holds of the row groups wholly in it, and each straddling row
    /// counts in its own bucket; split by the range index, each bucket but the rest counts the
    /// rows of `in_buckets` it holds, and the rest holds the others. A file neither serves has
    /// its rows' values read instead.
    async fn split(
        &self,
        reader: &Arc<SuperfileReader>,
        rows: &RoaringBitmap,
        spanned: &Spanned,
        in_buckets: BucketRows,
    ) -> DfResult<Vec<(i64, u64)>> {
        if rows.is_empty() {
            return Ok(Vec::new());
        }
        let (rest, in_buckets) = match in_buckets {
            None => return self.split_by_values(reader, rows).await,
            Some(SplitRows::RowGroups { known, straddling }) => {
                let mut counts: HashMap<i64, u64> = spanned
                    .buckets
                    .iter()
                    .zip(&known)
                    .map(|(&bucket, in_bucket)| (bucket, rows.intersection_len(in_bucket)))
                    .collect();
                for (row, bucket) in straddling {
                    if rows.contains(row) {
                        *counts.entry(bucket).or_default() += 1;
                    }
                }
                return Ok(counts.into_iter().collect());
            }
            Some(SplitRows::Range { rest, rows }) => (rest, rows),
        };
        let mut counts: Vec<u64> = in_buckets
            .iter()
            .map(|in_bucket| in_bucket.as_ref().map_or(0, |b| rows.intersection_len(b)))
            .collect();
        let others: u64 = counts.iter().sum();
        counts[rest] = rows.len().checked_sub(others).ok_or_else(|| {
            DataFusionError::Internal("a spanning file's buckets hold more rows than it".into())
        })?;
        Ok(spanned.buckets.iter().copied().zip(counts).collect())
    }

    /// [`Self::split`] by `rows`' values of the column, read from the file.
    async fn split_by_values(
        &self,
        reader: &Arc<SuperfileReader>,
        rows: &RoaringBitmap,
    ) -> DfResult<Vec<(i64, u64)>> {
        let mut counts: HashMap<i64, u64> = HashMap::new();
        for bucket in self.row_buckets(reader, rows).await? {
            *counts.entry(bucket).or_default() += 1;
        }
        Ok(counts.into_iter().collect())
    }

    /// The bucket of each of `rows`, in row order, from their values of the column read from
    /// `reader`'s superfile.
    async fn row_buckets(
        &self,
        reader: &Arc<SuperfileReader>,
        rows: &RoaringBitmap,
    ) -> DfResult<Vec<i64>> {
        let (table, name) = (&self.table, self.column.0.as_str());
        let column_schema = Arc::new(table.schema().project(&[table.schema().index_of(name)?])?);
        let batch = take_file_columns(
            table.manifest().as_ref(),
            reader,
            rows.iter().collect(),
            &[name],
            &column_schema,
            &None,
        )
        .await?;
        let values = cast(batch.column(0), &DataType::Int64)?;
        let values = values
            .as_any()
            .downcast_ref::<Int64Array>()
            .ok_or_else(|| DataFusionError::Internal("timestamps read as integers".into()))?;
        values
            .iter()
            .map(|value| {
                value
                    .and_then(|value| self.truncation.bucket(value))
                    .ok_or_else(|| {
                        DataFusionError::Internal("a spanning file's row has no bucket".into())
                    })
            })
            .collect()
    }
}

impl RowsWork for BucketSplit {
    type Beside = BucketRows;
    type Out = Vec<(i64, u64)>;

    async fn beside(
        &self,
        entry: &Arc<SuperfileEntry>,
        reader: &Arc<SuperfileReader>,
    ) -> DfResult<BucketRows> {
        match self.spanned.get(&entry.superfile_id) {
            Some(spanned) => self.bucket_rows(reader, spanned).await,
            None => Ok(None),
        }
    }

    async fn finish(
        &self,
        entry: &Arc<SuperfileEntry>,
        reader: &Arc<SuperfileReader>,
        rows: RoaringBitmap,
        beside: BucketRows,
    ) -> DfResult<Vec<(i64, u64)>> {
        let spanned = self.spanned.get(&entry.superfile_id).ok_or_else(|| {
            DataFusionError::Internal("a split file does not span buckets".into())
        })?;
        self.split(reader, &rows, spanned, beside).await
    }
}

#[async_trait]
impl TableProvider for TimeBuckets {
    fn schema(&self) -> SchemaRef {
        Arc::clone(&self.schema)
    }

    fn table_type(&self) -> TableType {
        TableType::Temporary
    }

    async fn scan(
        &self,
        state: &dyn Session,
        projection: Option<&[usize]>,
        _filters: &[Expr],
        _limit: Option<usize>,
    ) -> DfResult<Arc<dyn ExecutionPlan>> {
        // Each superfile's deleted rows as the first read found them, for the
        // whole count.
        let table = self.table.reading_tombstones_once();
        let spanning: HashSet<Uuid> = self.split.spanned.keys().copied().collect();
        // Each spanning file is split within the count's own task for it: its bucket rows read
        // beside its selection, on the same reader, then its rows split, so the files are pruned
        // and opened once and only each file's counts are kept.
        let per_file = table
            .exact_counts_by_file(
                &self.filters,
                state.config().batch_size(),
                spanning,
                Arc::clone(&self.split),
            )
            .await?;
        let mut totals: HashMap<i64, u64> = HashMap::new();
        for file in per_file {
            if let Some(split) = file.out {
                for (bucket, rows) in split {
                    if rows > 0 {
                        *totals.entry(bucket).or_default() += rows;
                    }
                }
                continue;
            }
            let bucket = self.buckets.get(&file.superfile).ok_or_else(|| {
                DataFusionError::Internal("a time bucket count read an uncounted file".to_owned())
            })?;
            if file.count > 0 {
                *totals.entry(*bucket).or_default() += file.count;
            }
        }
        let (starts, counts): (Vec<i64>, Vec<u64>) = totals.into_iter().unzip();
        let starts: ArrayRef = Arc::new(Int64Array::from(starts));
        let starts = cast(
            &cast(&starts, &self.split.truncation.data_type)?,
            self.schema.field(0).data_type(),
        )?;
        let counts = counts
            .into_iter()
            .map(|count| i64::try_from(count).map_err(|e| DataFusionError::External(e.into())))
            .collect::<DfResult<Vec<i64>>>()?;
        let batch = RecordBatch::try_new(
            Arc::clone(&self.schema),
            vec![starts, Arc::new(Int64Array::from(counts))],
        )?;
        let exec: Arc<dyn ExecutionPlan> = MemorySourceConfig::try_new_exec(
            &[vec![batch]],
            Arc::clone(&self.schema),
            projection.map(<[usize]>::to_vec),
        )?;
        Ok(exec)
    }
}

#[cfg(test)]
mod tests {
    use std::{sync::Arc, time::Duration};

    use arrow::compute::cast;
    use arrow_array::{Array, Int64Array, LargeStringArray, RecordBatch, TimestampNanosecondArray};
    use arrow_schema::{DataType, Field, Schema, TimeUnit};
    use tempfile::TempDir;

    use crate::{
        storage::{LocalFsStorageProvider, StorageProvider},
        superfile::builder::FtsConfig,
        supertable::{KeepBetweenQueries, Supertable, SupertableOptions},
        test_helpers::slow_storage::SlowStorage,
    };

    /// Rows in each file.
    const ROWS: i64 = 40_000;
    /// The time between a file's rows: a millisecond, so a file spans 40 seconds and a minute
    /// holds far more rows than a row group.
    const STEP_NANOS: i64 = MILLISECOND_NANOS;
    /// Nanoseconds in a millisecond, a second and a minute.
    const MILLISECOND_NANOS: i64 = 1_000_000;
    const SECOND_NANOS: i64 = 1_000_000_000;
    const MINUTE_NANOS: i64 = 60 * SECOND_NANOS;
    /// The first file's first row, 42.25 seconds into minute 0, so the file spans minutes 0 and 1
    /// and minute 1's start falls inside a row group (its 35th) rather than on its edge.
    const CLUSTERED_START: i64 = 42 * SECOND_NANOS + 250 * MILLISECOND_NANOS;
    /// Rows per row group of the table split by its row groups: half a second of rows, so one
    /// row group of the file's eighty holds minute 1's start.
    const SMALL_ROW_GROUP_ROWS: usize = 500;
    /// What makes the second file's times unclustered: row `r` lies at the `r * SCATTER % ROWS`th
    /// step, a permutation, as `SCATTER` and `ROWS` share no factor.
    const SCATTER: i64 = 7_919;
    /// How many times less the minute count reads where its row groups split the file than where
    /// it is one row group, split by the range index: one row group's times against the range
    /// index's rows of one minute, tens of thousands.
    const RANGE_INDEX_READ_RATIO: u64 = 4;

    fn schema() -> Arc<Schema> {
        Arc::new(Schema::new(vec![
            Field::new("ts", DataType::Timestamp(TimeUnit::Nanosecond, None), false),
            Field::new("body", DataType::LargeUtf8, false),
        ]))
    }

    /// A table over logged storage of one file of ROWS rows in time order from CLUSTERED_START,
    /// and, with `scattered`, a second of the same times out of order; `ts` range-indexed, `body`
    /// full-text, `error` every third row. Row groups of `row_group_rows`, or the builder's.
    fn table(
        dir: &TempDir,
        row_group_rows: Option<usize>,
        scattered: bool,
    ) -> (Supertable, Arc<SlowStorage>) {
        let local: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let logged = SlowStorage::wrap(local, Duration::ZERO);
        let mut options = SupertableOptions::new(schema(), vec![FtsConfig::new("body")], vec![])
            .expect("options")
            .with_storage(Arc::clone(&logged) as Arc<dyn StorageProvider>)
            .with_range_indexes(&["ts".to_string()])
            .with_keep_between_queries(KeepBetweenQueries::Metadata);
        options.row_group_size = row_group_rows;
        let st = Supertable::create(options).expect("create");
        let files: &[fn(i64) -> i64] = match scattered {
            false => &[|row| row],
            true => &[|row| row, |row| row * SCATTER % ROWS],
        };
        for step_of in files {
            let ts: Vec<i64> = (0..ROWS)
                .map(|row| CLUSTERED_START + step_of(row) * STEP_NANOS)
                .collect();
            let bodies: Vec<String> = (0..ROWS)
                .map(|row| match row % 3 {
                    0 => format!("error r{row}"),
                    _ => format!("ok r{row}"),
                })
                .collect();
            let batch = RecordBatch::try_new(
                schema(),
                vec![
                    Arc::new(TimestampNanosecondArray::from(ts)),
                    Arc::new(LargeStringArray::from(
                        bodies.iter().map(String::as_str).collect::<Vec<_>>(),
                    )),
                ],
            )
            .expect("batch");
            let mut writer = st.writer().expect("writer");
            writer.append(&batch).expect("append");
            writer.commit().expect("commit");
        }
        (st, logged)
    }

    /// The minute counts of `error`, as `(minute start, count)`: from the index with `ts`, or
    /// from a scan with an expression of it no index answers.
    fn minute_counts(st: &Supertable, minute_of: &str) -> Vec<(i64, i64)> {
        let sql = format!(
            "SELECT date_trunc('minute', {minute_of}) AS m, count(*) AS c FROM supertable \
             WHERE text_match(body, 'error') GROUP BY m ORDER BY m"
        );
        let reader = st.reader().expect("reader");
        reader
            .query_sql(&sql)
            .expect("sql")
            .iter()
            .flat_map(|batch| {
                let minutes = cast(batch.column(0), &DataType::Int64).expect("cast");
                let minutes = minutes
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .expect("minutes")
                    .clone();
                let counts = batch
                    .column(1)
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .expect("counts")
                    .clone();
                (0..batch.num_rows())
                    .map(|i| (minutes.value(i), counts.value(i)))
                    .collect::<Vec<_>>()
            })
            .collect()
    }

    /// The superfile bytes a second minute count reads, once the first has opened the files.
    fn superfile_bytes_of_count(st: &Supertable, logged: &SlowStorage) -> u64 {
        minute_counts(st, "ts");
        let mark = logged.log_mark();
        minute_counts(st, "ts");
        logged
            .reads_of_since("seg-", mark)
            .iter()
            .map(|(_, range)| range.as_ref().map_or(0, |r| r.end - r.start))
            .sum()
    }

    /// A count by minute splits a file clustered in time by its row groups' statistics, reading
    /// the times of the row groups across a minute's start only, and falls back to the range
    /// index for a file whose times are out of order.
    #[test]
    fn a_count_by_minute_splits_a_clustered_file_by_its_row_groups() {
        // Tables of the same rows, every file spanning minutes 0 and 1:
        //  - of small row groups, one file in time order: the counts equal the scan's, and a
        //    count reads under one RANGE_INDEX_READ_RATIO-th of what it reads with each file one
        //    row group, which the range index splits;
        //  - of small row groups, a second file of the same times out of order, nearly every row
        //    group across minute 1's start, which the range index splits: the counts still
        //    equal the scan's.
        // This test pins the row-group split to the rows' own minutes and to reading less than
        // the range index would.
        let (small_dir, whole_dir, mixed_dir) = (
            TempDir::new().expect("dir"),
            TempDir::new().expect("dir"),
            TempDir::new().expect("dir"),
        );
        let (small, small_log) = table(&small_dir, Some(SMALL_ROW_GROUP_ROWS), false);
        let (whole, whole_log) = table(&whole_dir, None, false);
        let want = minute_counts(&small, "ts + INTERVAL '0' SECOND");
        assert_eq!(
            want.iter().map(|(m, _)| *m).collect::<Vec<_>>(),
            vec![0, MINUTE_NANOS],
            "guard: the file spans two minutes"
        );
        assert_eq!(minute_counts(&small, "ts"), want);
        assert_eq!(minute_counts(&whole, "ts"), want);
        let (split, ranged) = (
            superfile_bytes_of_count(&small, &small_log),
            superfile_bytes_of_count(&whole, &whole_log),
        );
        assert!(
            split.saturating_mul(RANGE_INDEX_READ_RATIO) < ranged,
            "row groups read {split} bytes, the range index {ranged}"
        );
        let (mixed, _) = table(&mixed_dir, Some(SMALL_ROW_GROUP_ROWS), true);
        assert_eq!(
            minute_counts(&mixed, "ts"),
            minute_counts(&mixed, "ts + INTERVAL '0' SECOND")
        );
    }
}
