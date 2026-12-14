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
//! The covered-aggregate rewrite plans the grouping as a sum, by bucket, over
//! this table's rows (one per bucket of the superfiles it counts) and the
//! truncated rows of a scan of the other superfiles.

use std::{collections::HashMap, sync::Arc};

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
use uuid::Uuid;

use crate::supertable::{SuperfileEntry, query::provider::SupertableProvider, schema::FieldId};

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
}

/// A table of one row per bucket of the superfiles it counts, each with its
/// rows of the selection.
#[derive(Debug)]
pub(crate) struct TimeBuckets {
    /// The table, restricted to the superfiles counted.
    table: SupertableProvider,
    /// Each counted superfile's bucket.
    buckets: HashMap<Uuid, i64>,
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
            truncation,
            filters,
            schema,
        }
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
        let per_file = table
            .exact_counts_by_file(&self.filters, state.config().batch_size())
            .await?;
        let mut totals: HashMap<i64, u64> = HashMap::new();
        for (id, rows) in per_file {
            let bucket = self.buckets.get(&id).ok_or_else(|| {
                DataFusionError::Internal("a time bucket count read an uncounted file".to_owned())
            })?;
            if rows > 0 {
                *totals.entry(*bucket).or_default() += rows;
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
