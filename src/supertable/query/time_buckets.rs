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
//! the buckets come from the file's statistics, and which files to split from
//! the pruning the selection itself starts with, so nothing the selection reads
//! is waited for.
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
use roaring::RoaringBitmap;
use uuid::Uuid;

use crate::{
    superfile::{SuperfileReader, range::signed_key},
    supertable::{
        SuperfileEntry,
        error::QueryError,
        query::{exec::common::take_file_columns, provider::SupertableProvider},
        schema::FieldId,
    },
    utils::join::try_join_bounded,
};

/// Most buckets a superfile may span and still be counted from the index ([`Truncation::spans`]):
/// each but one is a read of the range index. A file spanning more is scanned.
pub(crate) const MAX_SPANNED_BUCKETS: i64 = 16;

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
    pub(crate) fn spans(&self, entry: &Arc<SuperfileEntry>, field: FieldId) -> Option<Spanned> {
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
        Some(Spanned {
            entry: Arc::clone(entry),
            buckets,
        })
    }

    /// The keys of `bucket`'s values in a range index over the column: the
    /// interval from its start to the last value before the next bucket's,
    /// or to `i64::MAX` for the bucket no next one follows.
    fn keys(&self, bucket: i64) -> (u64, u64) {
        let last = bucket.saturating_add(self.length - 1);
        (signed_key(bucket), signed_key(last))
    }
}

/// A superfile whose rows span buckets ([`Truncation::spans`]).
#[derive(Debug)]
pub(crate) struct Spanned {
    /// Its manifest entry, so its reader opens beside the selection.
    entry: Arc<SuperfileEntry>,
    /// The buckets its rows fall in, ascending.
    buckets: Vec<i64>,
}

/// The range index's rows of each bucket of a spanning superfile but one, the rest, in
/// `buckets`' order with the rest's left `None`, and which bucket is the rest; `None` for a file
/// without the column's range index.
type BucketRows = Option<(usize, Vec<Option<RoaringBitmap>>)>;

/// A table of one row per bucket of the superfiles it counts, each with its
/// rows of the selection.
#[derive(Debug)]
pub(crate) struct TimeBuckets {
    /// The table, restricted to the superfiles counted.
    table: SupertableProvider,
    /// Each counted superfile's bucket.
    buckets: HashMap<Uuid, i64>,
    /// Each counted superfile whose rows span buckets.
    spanned: HashMap<Uuid, Spanned>,
    /// The truncated column: its name, id and type.
    column: (String, FieldId, DataType),
    truncation: Truncation,
    /// The `WHERE`'s conjuncts, every one answered exactly by the scan.
    filters: Vec<Expr>,
    schema: SchemaRef,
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
        Self {
            table,
            buckets,
            spanned,
            column,
            truncation,
            filters,
            schema,
        }
    }
}

impl TimeBuckets {
    /// The range index's rows of each of `spanned`'s buckets but the rest, the bucket whose rows
    /// the index spends the most bytes on (the earliest of a tie), so the costliest is the one not
    /// read: its reader opened, the index's directory read, then every other bucket read at once,
    /// with nothing the selection reads awaited, so the count runs this beside the selection
    /// rather than after it.
    async fn bucket_rows(&self, spanned: &Spanned) -> DfResult<BucketRows> {
        let (_, field, data_type) = &self.column;
        let reader = self
            .table
            .reader_opening(Arc::clone(&spanned.entry))
            .await?;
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
        let rows = try_join_all(keys.iter().enumerate().map(|(at, &(lo, hi))| {
            let reader = &reader;
            async move {
                if at == rest {
                    return Ok(Some(None));
                }
                reader
                    .range_rows(*field, data_type, lo, hi, Some(pool))
                    .await
                    .map(|rows| rows.map(Some))
            }
        }))
        .await
        .map_err(QueryError::from)?;
        // A bucket the file has no range index for: none of them is read from the index.
        Ok(rows
            .into_iter()
            .collect::<Option<Vec<_>>>()
            .map(|rows| (rest, rows)))
    }

    /// The live `rows` of `reader`'s superfile (a selection, its deleted rows left out), by
    /// bucket of `spanned`, which every row of the file falls in: each bucket but the rest counts
    /// the rows of `in_buckets` it holds, the range index's, and the rest holds the others. A
    /// file without the column's range index has its rows' values read instead.
    async fn split(
        &self,
        table: &SupertableProvider,
        reader: &Arc<SuperfileReader>,
        rows: &RoaringBitmap,
        spanned: &Spanned,
        in_buckets: BucketRows,
    ) -> DfResult<Vec<(i64, u64)>> {
        if rows.is_empty() {
            return Ok(Vec::new());
        }
        let Some((rest, in_buckets)) = in_buckets else {
            return self
                .split_by_values(table, reader, rows, &self.column.0)
                .await;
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

    /// [`Self::split`] by `rows`' values of the column `name`, read from the file.
    async fn split_by_values(
        &self,
        table: &SupertableProvider,
        reader: &Arc<SuperfileReader>,
        rows: &RoaringBitmap,
        name: &str,
    ) -> DfResult<Vec<(i64, u64)>> {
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
        let mut counts: HashMap<i64, u64> = HashMap::new();
        for value in values.iter() {
            let bucket = value
                .and_then(|value| self.truncation.bucket(value))
                .ok_or_else(|| {
                    DataFusionError::Internal("a spanning file's row has no bucket".into())
                })?;
            *counts.entry(bucket).or_default() += 1;
        }
        Ok(counts.into_iter().collect())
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
        projection: Option<&Vec<usize>>,
        _filters: &[Expr],
        _limit: Option<usize>,
    ) -> DfResult<Arc<dyn ExecutionPlan>> {
        // Each superfile's deleted rows as the first read found them, for the
        // whole count.
        let table = self.table.reading_tombstones_once();
        let spanning: HashSet<Uuid> = self.spanned.keys().copied().collect();
        let in_flight = table.manifest().options.superfiles_in_flight;
        // The spanning files the selection keeps, from the same pruning it starts with (the
        // manifest and the term index, no superfile read), so a file it rules out is not read.
        let survivors: HashSet<Uuid> = table
            .select_survivors(&self.filters)
            .await?
            .iter()
            .map(|entry| entry.superfile_id)
            .collect();
        // Their bucket rows are read beside the selection, `superfiles_in_flight` files at a
        // time: the buckets come from statistics, so nothing waits on the selection's postings.
        let ahead: Vec<_> = self
            .spanned
            .iter()
            .filter(|(id, _)| survivors.contains(*id))
            .map(|(id, spanned)| async move {
                Ok::<_, DataFusionError>((*id, self.bucket_rows(spanned).await?))
            })
            .collect();
        let (per_file, ahead) = tokio::try_join!(
            table.exact_counts_by_file(&self.filters, state.config().batch_size(), &spanning),
            try_join_bounded(ahead, in_flight),
        )?;
        let mut ahead: HashMap<Uuid, BucketRows> = ahead.into_iter().collect();
        let mut totals: HashMap<i64, u64> = HashMap::new();
        // The spanning files are split concurrently, `superfiles_in_flight` at a time as the
        // count's own per-file work is: each split is a read or two of the file's range index, a
        // round trip to a cold store, and none depends on another. A file's own reads are bounded
        // by `MAX_SPANNED_BUCKETS`.
        let mut spanning = Vec::new();
        for file in per_file {
            if let Some(spanned) = self.spanned.get(&file.superfile) {
                let (reader, rows) = file.rows.ok_or_else(|| {
                    DataFusionError::Internal("a spanning file's count came without rows".into())
                })?;
                let in_buckets = ahead.remove(&file.superfile).ok_or_else(|| {
                    DataFusionError::Internal("a spanning file's bucket rows went unread".into())
                })?;
                spanning.push((reader, rows, spanned, in_buckets));
                continue;
            }
            let bucket = self.buckets.get(&file.superfile).ok_or_else(|| {
                DataFusionError::Internal("a time bucket count read an uncounted file".to_owned())
            })?;
            if file.count > 0 {
                *totals.entry(*bucket).or_default() += file.count;
            }
        }
        let table = &table;
        let splits: Vec<_> = spanning
            .into_iter()
            .map(|(reader, rows, spanned, in_buckets)| async move {
                self.split(table, &reader, &rows, spanned, in_buckets).await
            })
            .collect();
        let splits = try_join_bounded(splits, in_flight).await?;
        for (bucket, rows) in splits.into_iter().flatten() {
            if rows > 0 {
                *totals.entry(bucket).or_default() += rows;
            }
        }
        let (starts, counts): (Vec<i64>, Vec<u64>) = totals.into_iter().unzip();
        let starts: ArrayRef = Arc::new(Int64Array::from(starts));
        let starts = cast(
            &cast(&starts, &self.truncation.data_type)?,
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
            projection.cloned(),
        )?;
        Ok(exec)
    }
}
