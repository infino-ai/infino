// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! Binary encodings for the per-superfile skip-summary types
//! that ride inside the manifest-part Avro schema as opaque
//! `bytes` fields.
//!
//! The Avro layer doesn't need to introspect these — the
//! aggregate skip pruning at the manifest-list level uses
//! the parent-level aggregates, not the per-superfile bytes;
//! the per-superfile summaries are loaded into memory by the
//! manifest-part decoder and consumed by the superfile-level
//! prune path.
//!
//! Three encodings, all little-endian, all designed for
//! bit-exact round-trip of floats (no `f32 → str → f32`
//! through a decimal representation):
//!
//! - [`encode_scalar_stats`] / [`decode_scalar_stats`] —
//!   Arrow IPC bytes for the per-column min/max table.
//! - [`encode_fts_summary`] / [`decode_fts_summary`] —
//!   custom packed: bloom bytes (already
//!   [`Bloom::to_bytes`] / [`Bloom::from_bytes`] symmetric),
//!   `n_terms_distinct` as LE u32, term-range min and max
//!   as length-prefixed bytes.
//! - [`encode_vector_summary`] / [`decode_vector_summary`] —
//!   custom packed: dim (LE u32), centroid (dim × LE f32),
//!   then the cluster-centroid block.
//!
//! Wrapped variants — [`encode_fts_summary_map`] /
//! [`encode_vector_summary_map`] — emit the
//! `HashMap<String, T>` shape the in-memory `SuperfileEntry`
//! carries.
//!
//! All decode functions return a [`DecodeError`] on shape
//! mismatch; callers (the manifest part decoder) wrap that
//! into [`OpenError::ManifestPartParse`].

use std::{collections::HashMap, io::Cursor, sync::Arc};

use arrow::{
    compute::take,
    ipc::{
        MetadataVersion,
        reader::StreamReader,
        writer::{IpcWriteOptions, StreamWriter},
    },
};
use arrow_array::{Array, ArrayRef, BinaryArray, RecordBatch, UInt32Array, UInt64Array};
use arrow_schema::{ArrowError, DataType, Field, Schema};
use datafusion::scalar::ScalarValue;
use thiserror::Error;

use crate::{
    superfile::{fts::reader::ColumnLengthStats, vector::distance::decode_f32_le_vec},
    supertable::{
        manifest::{
            ADMIT_CODE_WORD_BITS, CellVectorSummary, ClusterCentroids, FtsSummaryAgg,
            RabitqAdmitCodes, VectorSummary,
            bloom::Bloom,
            list::{ScalarStatsAgg, ScalarValueCounts},
        },
        schema::{FieldId, LegacyNames, parse_wire_key, wire_key},
    },
};

/// Wire tag for fp32 manifest cluster centroids (`b"CF32"`).
const CLUSTER_CENTROIDS_WIRE_FP32: u32 = 0x3233_4643;
/// Wire tag for a routing-only summary block (`b"CFR0"`): counts plus
/// the 1-bit admit slab, **no fp32 payload**. Written only into routing
/// sibling artifacts that consumer opens fetch instead of the full form;
/// decodes into the stripped in-memory shape (`vectors_resident()` =
/// false), so exact scans read the superfile centroid regions.
const CLUSTER_CENTROIDS_WIRE_RABITQ_ONLY: u32 = 0x3052_4643;

/// What to do about an FTS summary written before it carried length totals.
pub(crate) const FTS_SUMMARY_TOO_OLD_MSG: &str = "manifest FTS summary has no length totals, so infino < 0.8.3 \
     wrote it; reindex the table with infino 0.10.0 before upgrading";

/// Which form of each summary cell's cluster block goes on the wire.
///
/// `Full` is the durable commit form (plain fp32, no slab — hydration
/// prewarm rebuilds slabs from fp32). `RoutingOnly` is the consumer-open
/// sibling: same entries, but every cluster block that carries a built
/// admit slab is written as [`CLUSTER_CENTROIDS_WIRE_RABITQ_ONLY`] —
/// cells without a slab (degenerate dim mismatch) fall back to the full
/// form so the sibling is always decodable.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SummaryWireMode {
    Full,
    RoutingOnly,
}

/// Errors from the per-summary binary decoders.
///
/// The manifest-part decoder catches these and wraps them in
/// `OpenError::ManifestPartParse` so the supertable layer
/// surfaces a single uniform parse-error variant.
#[derive(Debug, Error)]
pub enum DecodeError {
    /// Input buffer is shorter than the fixed-width prefix
    /// the encoding requires (e.g., a 4-byte length header).
    #[error("truncated input: needed {needed} bytes for {what}, had {had}")]
    Truncated {
        what: &'static str,
        needed: usize,
        had: usize,
    },

    /// Bloom byte length isn't a valid `n_blocks × BLOCK_BYTES`
    /// power-of-two — see `Bloom::from_bytes` for the rule.
    #[error("invalid bloom layout: {0} bytes")]
    InvalidBloomLayout(usize),

    /// Vector dim or centroid bytes mismatch.
    #[error("invalid vector summary: {0}")]
    InvalidVectorSummary(String),

    /// Term range was inverted (`min_term > max_term`). Both-empty is the
    /// legal "no range" sentinel and an empty min is fine (the empty string
    /// is lex-smallest), but an out-of-order pair is corrupt input that
    /// would break prefix-overlap pruning.
    #[error("invalid term range: min_term > max_term (inverted range)")]
    InvalidTermRange,

    /// An FTS summary ends before its length totals, the shape an older
    /// engine wrote; only a reindex by an engine that reads it repairs it.
    #[error("{FTS_SUMMARY_TOO_OLD_MSG}")]
    FtsSummaryTooOld,

    /// Arrow IPC parse failed.
    #[error("arrow ipc parse failed: {0}")]
    ArrowIpc(String),

    /// Arrow IPC stream produced zero batches where one was
    /// expected (or more than one).
    #[error("expected exactly one arrow ipc batch, got {0}")]
    UnexpectedBatchCount(usize),

    /// An entry's constant-column record is not the value/ids column pairs
    /// [`encode_constant_columns`] writes.
    #[error("invalid constant columns: {0}")]
    InvalidConstantColumns(String),
}

/// Errors from the per-summary binary encoders.
///
/// Surfaced by [`encode_length1_array`] when the Arrow IPC writer rejects
/// an array; the manifest-list encoder wraps it into its own encode error
/// so a commit fails cleanly rather than panicking.
#[derive(Debug, Error)]
pub enum EncodeError {
    /// Arrow IPC serialization failed.
    #[error("arrow ipc encode failed: {0}")]
    ArrowIpc(String),

    /// A length-1 array was expected (an aggregate is a single value) but
    /// the array had a different row count — caught before persisting so a
    /// malformed manifest is never written.
    #[error("expected a length-1 array, got {0} rows")]
    WrongRowCount(usize),
}

// ---------------------------------------------------------
// Scalar stats (`HashMap<String, ScalarStatsAgg>`): arrow-ipc encoding.
// ---------------------------------------------------------
//
// One RecordBatch carries every column's stats as length-1
// columns named by suffix: `<col>__min` / `<col>__max`
// (always, paired), plus optional `<col>__nulls` (UInt64),
// `<col>__sum` (the column's SUM result type),
// `<col>__hll` (Binary, raw HLL registers), and
// `<col>__value_counts` (Binary, nested Arrow IPC). The logical
// schema is reconstructed at decode time by stripping the
// suffixes; data types are preserved by the IPC format
// itself. Decoding tolerates absent optional stats (segments
// written before they existed), never inventing values.

/// Buffer alignment of the per-column statistics batches: the IPC
/// format's minimum. The writer's default pads every buffer to 64 bytes,
/// and a batch of length-one arrays, one per column, is then mostly
/// padding: at four thousand columns the padding alone was over a
/// megabyte per superfile.
const STATS_IPC_ALIGNMENT: usize = 8;

/// The IPC writer options every per-column statistics batch is written
/// with (see [`STATS_IPC_ALIGNMENT`]), in parts and in summaries sections.
pub(crate) fn stats_ipc_options() -> IpcWriteOptions {
    IpcWriteOptions::try_new(STATS_IPC_ALIGNMENT, false, MetadataVersion::V5)
        .expect("the IPC minimum alignment is accepted")
}

const MIN_SUFFIX: &str = "__min";
const MAX_SUFFIX: &str = "__max";
const NULLS_SUFFIX: &str = "__nulls";
const SUM_SUFFIX: &str = "__sum";
const HLL_SUFFIX: &str = "__hll";
const VALUE_COUNTS_SUFFIX: &str = "__value_counts";
const VALUE_COUNTS_VALUE_FIELD: &str = "value";
const VALUE_COUNTS_COUNT_FIELD: &str = "count";

// ---------------------------------------------------------
// Constant columns: one arrow-ipc batch of one row.
// ---------------------------------------------------------
//
// Group `i` of an entry's constant columns is two length-1 columns:
// `<i>__value`, the value in its own type (a typed null for columns null
// throughout), and `<i>__ids` (Binary), the group's column ids as the
// manifest encodes a set of ids (`IdSet`).

const CONSTANT_VALUE_SUFFIX: &str = "__value";
const CONSTANT_IDS_SUFFIX: &str = "__ids";

/// The constant-column `groups` of one entry, each a value and the encoded
/// ids of the columns that hold it, as one Arrow IPC batch.
pub(crate) fn encode_constant_columns<'a>(
    groups: impl Iterator<Item = (&'a ScalarValue, Vec<u8>)>,
) -> Vec<u8> {
    let mut fields = Vec::new();
    let mut arrays: Vec<ArrayRef> = Vec::new();
    for (at, (value, ids)) in groups.enumerate() {
        let value = value
            .to_array()
            .expect("a constant's value came from an Arrow array and converts back");
        fields.push(Field::new(
            format!("{at}{CONSTANT_VALUE_SUFFIX}"),
            value.data_type().clone(),
            true,
        ));
        arrays.push(value);
        fields.push(Field::new(
            format!("{at}{CONSTANT_IDS_SUFFIX}"),
            DataType::Binary,
            false,
        ));
        arrays.push(Arc::new(BinaryArray::from(vec![ids.as_slice()])));
    }
    let schema = Arc::new(Schema::new(fields));
    let batch = RecordBatch::try_new(schema.clone(), arrays)
        .expect("schema and arrays match by construction");
    let mut out = Vec::new();
    {
        let mut writer = StreamWriter::try_new_with_options(&mut out, &schema, stats_ipc_options())
            .expect("ipc writer init");
        writer.write(&batch).expect("ipc write");
        writer.finish().expect("ipc finish");
    }
    out
}

/// [`encode_constant_columns`] read back: each group's value and encoded ids.
pub(crate) fn decode_constant_columns(
    bytes: &[u8],
) -> Result<Vec<(ScalarValue, Vec<u8>)>, DecodeError> {
    let invalid = |what: String| DecodeError::InvalidConstantColumns(what);
    let reader = StreamReader::try_new(Cursor::new(bytes), None)
        .map_err(|e| DecodeError::ArrowIpc(e.to_string()))?;
    let batches: Vec<RecordBatch> = reader
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| DecodeError::ArrowIpc(e.to_string()))?;
    let [batch] = batches.as_slice() else {
        return Err(DecodeError::UnexpectedBatchCount(batches.len()));
    };
    if batch.num_rows() != 1 || batch.num_columns() % 2 != 0 {
        return Err(invalid(format!(
            "{} rows, {} columns",
            batch.num_rows(),
            batch.num_columns()
        )));
    }
    let schema = batch.schema();
    let mut groups = Vec::with_capacity(batch.num_columns() / 2);
    for at in 0..batch.num_columns() / 2 {
        let (value_at, ids_at) = (2 * at, 2 * at + 1);
        if *schema.field(value_at).name() != format!("{at}{CONSTANT_VALUE_SUFFIX}")
            || *schema.field(ids_at).name() != format!("{at}{CONSTANT_IDS_SUFFIX}")
        {
            return Err(invalid(format!("group {at} is not a value and ids pair")));
        }
        let value = ScalarValue::try_from_array(batch.column(value_at), 0)
            .map_err(|e| invalid(format!("group {at} value: {e}")))?;
        let ids = batch
            .column(ids_at)
            .as_any()
            .downcast_ref::<BinaryArray>()
            .filter(|ids| ids.is_valid(0))
            .ok_or_else(|| invalid(format!("group {at} ids are not bytes")))?;
        groups.push((value, ids.value(0).to_vec()));
    }
    Ok(groups)
}

pub fn encode_scalar_stats(stats: &HashMap<FieldId, ScalarStatsAgg>) -> Vec<u8> {
    if stats.is_empty() {
        // Empty table → emit a sentinel zero-length blob.
        // Decode treats that as an empty map.
        return Vec::new();
    }
    // Sort columns for deterministic output. The order
    // doesn't matter for correctness but makes diffs +
    // content-addressing stable.
    let mut ids: Vec<FieldId> = stats.keys().copied().collect();
    ids.sort();

    let mut fields: Vec<Field> = Vec::new();
    let mut arrays: Vec<ArrayRef> = Vec::new();
    for id in ids {
        let agg = &stats[&id];
        let key = wire_key(id);
        fields.push(Field::new(
            format!("{key}{MIN_SUFFIX}"),
            agg.min.data_type().clone(),
            true,
        ));
        fields.push(Field::new(
            format!("{key}{MAX_SUFFIX}"),
            agg.max.data_type().clone(),
            true,
        ));
        arrays.push(agg.min.clone());
        arrays.push(agg.max.clone());
        if let Some(nulls) = agg.null_count {
            fields.push(Field::new(
                format!("{key}{NULLS_SUFFIX}"),
                DataType::UInt64,
                true,
            ));
            arrays.push(Arc::new(UInt64Array::from(vec![nulls])) as ArrayRef);
        }
        if let Some(sum) = &agg.sum {
            fields.push(Field::new(
                format!("{key}{SUM_SUFFIX}"),
                sum.data_type().clone(),
                true,
            ));
            arrays.push(sum.clone());
        }
        if let Some(sketch) = &agg.hll {
            fields.push(Field::new(
                format!("{key}{HLL_SUFFIX}"),
                DataType::Binary,
                true,
            ));
            arrays.push(Arc::new(BinaryArray::from(vec![sketch.as_slice()])) as ArrayRef);
        }
        if let Some(value_counts) = &agg.value_counts {
            let encoded = encode_value_counts(value_counts)
                .expect("value counts built from Arrow values must encode");
            fields.push(Field::new(
                format!("{key}{VALUE_COUNTS_SUFFIX}"),
                DataType::Binary,
                true,
            ));
            arrays.push(Arc::new(BinaryArray::from(vec![encoded.as_slice()])) as ArrayRef);
        }
    }
    let schema = Arc::new(Schema::new(fields));
    let batch =
        RecordBatch::try_new(schema.clone(), arrays).expect("schema/array match by construction");

    let mut out = Vec::new();
    {
        let mut writer = StreamWriter::try_new_with_options(&mut out, &schema, stats_ipc_options())
            .expect("ipc writer init");
        writer.write(&batch).expect("ipc write");
        writer.finish().expect("ipc finish");
    }
    out
}

/// A one-row array's first row copied into a buffer of its own, so a
/// bound kept for long (an entry's, a part rollup's) does not pin the
/// buffer it was sliced from: an IPC body, or a section group's column.
pub(crate) fn detach_bound(array: &ArrayRef) -> Result<ArrayRef, ArrowError> {
    let first_row = UInt32Array::from(vec![0u32]);
    take(array.as_ref(), &first_row, None)
}

pub fn decode_scalar_stats(
    bytes: &[u8],
    legacy: Option<&LegacyNames>,
) -> Result<HashMap<FieldId, ScalarStatsAgg>, DecodeError> {
    if bytes.is_empty() {
        return Ok(HashMap::new());
    }
    let reader = StreamReader::try_new(Cursor::new(bytes), None)
        .map_err(|e| DecodeError::ArrowIpc(e.to_string()))?;
    let batches: Vec<RecordBatch> = reader
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| DecodeError::ArrowIpc(e.to_string()))?;
    if batches.len() != 1 {
        return Err(DecodeError::UnexpectedBatchCount(batches.len()));
    }
    let batch = &batches[0];
    let schema = batch.schema();

    // Bucket fields by stripped base name; min/max must pair up,
    // everything else is optional. Assembled into per-column
    // `ScalarStatsAgg` once every field is seen.
    let mut mins: HashMap<String, ArrayRef> = HashMap::new();
    let mut maxes: HashMap<String, ArrayRef> = HashMap::new();
    let mut null_counts: HashMap<String, u64> = HashMap::new();
    let mut sums: HashMap<String, ArrayRef> = HashMap::new();
    let mut hlls: HashMap<String, Vec<u8>> = HashMap::new();
    let mut value_counts: HashMap<String, ScalarValueCounts> = HashMap::new();
    for (i, field) in schema.fields().iter().enumerate() {
        let name = field.name();
        let column = batch.column(i);
        if let Some(base) = name.strip_suffix(MIN_SUFFIX) {
            mins.insert(base.to_string(), column.clone());
        } else if let Some(base) = name.strip_suffix(MAX_SUFFIX) {
            maxes.insert(base.to_string(), column.clone());
        } else if let Some(base) = name.strip_suffix(NULLS_SUFFIX) {
            let arr = column
                .as_any()
                .downcast_ref::<UInt64Array>()
                .ok_or_else(|| {
                    DecodeError::ArrowIpc(format!("{name}: __nulls column is not UInt64"))
                })?;
            if !arr.is_empty() && !arr.is_null(0) {
                null_counts.insert(base.to_string(), arr.value(0));
            }
        } else if let Some(base) = name.strip_suffix(SUM_SUFFIX) {
            sums.insert(base.to_string(), column.clone());
        } else if let Some(base) = name.strip_suffix(HLL_SUFFIX) {
            let arr = column
                .as_any()
                .downcast_ref::<BinaryArray>()
                .ok_or_else(|| {
                    DecodeError::ArrowIpc(format!("{name}: __hll column is not Binary"))
                })?;
            if !arr.is_empty() && !arr.is_null(0) {
                hlls.insert(base.to_string(), arr.value(0).to_vec());
            }
        } else if let Some(base) = name.strip_suffix(VALUE_COUNTS_SUFFIX) {
            let arr = column
                .as_any()
                .downcast_ref::<BinaryArray>()
                .ok_or_else(|| {
                    DecodeError::ArrowIpc(format!("{name}: __value_counts column is not Binary"))
                })?;
            if !arr.is_empty() && !arr.is_null(0) {
                value_counts.insert(base.to_string(), decode_value_counts(arr.value(0))?);
            }
        } else {
            return Err(DecodeError::ArrowIpc(format!(
                "unrecognized stats column suffix: {name}"
            )));
        }
    }
    if mins.len() != maxes.len() {
        return Err(DecodeError::ArrowIpc(format!(
            "unpaired __min/__max columns: {} mins vs {} maxes",
            mins.len(),
            maxes.len()
        )));
    }
    // The IPC reader decodes the batch into one body buffer and hands each
    // column out as a slice of it, so any one surviving bound would keep
    // the whole body alive for as long as its entry lives: 7 MiB per
    // superfile at four thousand columns. Each stat is copied into a
    // buffer of its own and the body goes with the batch.
    let own = |array: &ArrayRef| -> Result<ArrayRef, DecodeError> {
        detach_bound(array).map_err(|e| DecodeError::ArrowIpc(e.to_string()))
    };
    let mut stats: HashMap<FieldId, ScalarStatsAgg> = HashMap::new();
    for (base, min) in mins {
        let max = maxes.remove(&base).ok_or_else(|| {
            DecodeError::ArrowIpc(format!("column {base} has __min but no __max"))
        })?;
        let min = own(&min)?;
        let max = own(&max)?;
        let null_count = null_counts.remove(&base);
        let sum = sums.remove(&base).map(|sum| own(&sum)).transpose()?;
        let hll = hlls.remove(&base);
        let value_counts = value_counts.remove(&base);
        // A key the table cannot resolve (an older artifact's name for a
        // column that no longer exists) carries stats nothing will look up.
        if let Some(id) = parse_wire_key(&base, legacy) {
            stats.insert(
                id,
                ScalarStatsAgg {
                    min,
                    max,
                    null_count,
                    sum,
                    hll,
                    value_counts,
                },
            );
        }
    }
    // Each matched base was `remove`d from the optional maps above, so a
    // leftover entry is a `__nulls` / `__sum` / `__hll` field whose base
    // column carries no `__min`/`__max` pair. Valid data always pairs
    // optionals with min/max, so an orphan signals corruption — reject it
    // rather than silently dropping it (which would hide bad manifest data
    // and yield incomplete statistics).
    if let Some(base) = null_counts
        .keys()
        .chain(sums.keys())
        .chain(hlls.keys())
        .chain(value_counts.keys())
        .next()
    {
        return Err(DecodeError::ArrowIpc(format!(
            "orphan optional stat for column {base} with no __min/__max pair"
        )));
    }
    Ok(stats)
}

pub(crate) fn encode_value_counts(
    value_counts: &ScalarValueCounts,
) -> Result<Vec<u8>, EncodeError> {
    let values = ScalarValue::iter_to_array(
        value_counts
            .entries()
            .iter()
            .map(|(value, _)| value.clone()),
    )
    .map_err(|error| EncodeError::ArrowIpc(error.to_string()))?;
    let counts = Arc::new(UInt64Array::from_iter_values(
        value_counts.entries().iter().map(|(_, count)| *count),
    )) as ArrayRef;
    let schema = Arc::new(Schema::new(vec![
        Field::new(VALUE_COUNTS_VALUE_FIELD, values.data_type().clone(), false),
        Field::new(VALUE_COUNTS_COUNT_FIELD, DataType::UInt64, false),
    ]));
    let batch = RecordBatch::try_new(schema.clone(), vec![values, counts])
        .map_err(|error| EncodeError::ArrowIpc(error.to_string()))?;
    let mut bytes = Vec::new();
    {
        let mut writer =
            StreamWriter::try_new_with_options(&mut bytes, &schema, stats_ipc_options())
                .map_err(|error| EncodeError::ArrowIpc(error.to_string()))?;
        writer
            .write(&batch)
            .map_err(|error| EncodeError::ArrowIpc(error.to_string()))?;
        writer
            .finish()
            .map_err(|error| EncodeError::ArrowIpc(error.to_string()))?;
    }
    Ok(bytes)
}

pub(crate) fn decode_value_counts(bytes: &[u8]) -> Result<ScalarValueCounts, DecodeError> {
    let reader = StreamReader::try_new(Cursor::new(bytes), None)
        .map_err(|error| DecodeError::ArrowIpc(error.to_string()))?;
    let batches: Vec<RecordBatch> = reader
        .collect::<Result<Vec<_>, _>>()
        .map_err(|error| DecodeError::ArrowIpc(error.to_string()))?;
    if batches.len() != 1 {
        return Err(DecodeError::UnexpectedBatchCount(batches.len()));
    }
    let batch = &batches[0];
    if batch.num_columns() != 2 {
        return Err(DecodeError::ArrowIpc(format!(
            "value counts expected 2 columns, got {}",
            batch.num_columns()
        )));
    }
    let counts = batch
        .column(1)
        .as_any()
        .downcast_ref::<UInt64Array>()
        .ok_or_else(|| DecodeError::ArrowIpc("value counts count column is not UInt64".into()))?;
    if batch.column(0).len() != counts.len() {
        return Err(DecodeError::ArrowIpc(
            "value counts value/count lengths differ".into(),
        ));
    }
    let mut entries = Vec::with_capacity(counts.len());
    for row in 0..counts.len() {
        if batch.column(0).is_null(row) || counts.is_null(row) {
            return Err(DecodeError::ArrowIpc(
                "value counts cannot contain nulls".into(),
            ));
        }
        let value = ScalarValue::try_from_array(batch.column(0), row)
            .map_err(|error| DecodeError::ArrowIpc(error.to_string()))?;
        entries.push((value, counts.value(row)));
    }
    ScalarValueCounts::from_entries(entries)
        .ok_or_else(|| DecodeError::ArrowIpc("invalid exact value counts".into()))
}

/// Encode a single length-1 [`ArrayRef`] as Arrow-IPC stream bytes —
/// the `ScalarStatsAgg.{min,max,sum}` wire shape (one batch, one
/// column, one row). `field_name` is recorded in the IPC schema only;
/// decoders read column 0 by position and ignore the name. Output is
/// deterministic for identical inputs, which the manifest list's
/// content-addressing relies on.
///
/// Returns [`EncodeError::WrongRowCount`] if `arr` is not exactly one row
/// (an aggregate is a single value), or [`EncodeError::ArrowIpc`] if the
/// Arrow IPC writer rejects the array (e.g. an unsupported data type). In
/// practice the schema is built from the array's own `data_type`, so the
/// batch always matches — but failures are surfaced rather than panicked so
/// a bad array can't abort a commit.
///
/// Test-only since the list carries a part's rollups as one batch: it
/// writes the per-bound form that lists before minor 2.1 carry, so the
/// decoder of that form stays exercised.
#[cfg(test)]
pub(crate) fn encode_length1_array(
    field_name: &str,
    arr: &ArrayRef,
) -> Result<Vec<u8>, EncodeError> {
    require_single_row(arr)?;
    let field = Field::new(field_name, arr.data_type().clone(), true);
    let schema = Arc::new(Schema::new(vec![field]));
    let batch = RecordBatch::try_new(schema.clone(), vec![arr.clone()])
        .map_err(|e| EncodeError::ArrowIpc(e.to_string()))?;
    let mut out = Vec::new();
    {
        let mut writer = StreamWriter::try_new(&mut out, &schema)
            .map_err(|e| EncodeError::ArrowIpc(e.to_string()))?;
        writer
            .write(&batch)
            .map_err(|e| EncodeError::ArrowIpc(e.to_string()))?;
        writer
            .finish()
            .map_err(|e| EncodeError::ArrowIpc(e.to_string()))?;
    }
    Ok(out)
}

/// The single-value contract of an aggregate array, checked before a
/// manifest is written rather than when a reader rejects it: an aggregate
/// is one row, and a commit must fail on a bad array, never panic.
pub(crate) fn require_single_row(arr: &ArrayRef) -> Result<(), EncodeError> {
    if arr.len() != 1 {
        return Err(EncodeError::WrongRowCount(arr.len()));
    }
    Ok(())
}

/// A rollups bound that is not one row, by the bound's name.
#[derive(Debug, Error)]
#[error("scalar stats encode failed for {bound}: {source}")]
pub struct BoundRowsError {
    /// Which bound: `scalar_stats_agg.min`, `.max` or `.sum`.
    pub bound: &'static str,
    #[source]
    pub source: EncodeError,
}

/// The single-value contract over a set of rollups: every bound one row.
/// [`encode_scalar_stats`] takes the arrays as they are, so every path that
/// writes rollups, inline in the list or in an object of their own, checks
/// them here first, and a commit fails on a bad bound with a typed error.
pub(crate) fn require_single_row_bounds(
    stats: &HashMap<FieldId, ScalarStatsAgg>,
) -> Result<(), BoundRowsError> {
    for agg in stats.values() {
        for (bound, array) in [
            ("scalar_stats_agg.min", Some(&agg.min)),
            ("scalar_stats_agg.max", Some(&agg.max)),
            ("scalar_stats_agg.sum", agg.sum.as_ref()),
        ] {
            if let Some(array) = array {
                require_single_row(array).map_err(|source| BoundRowsError { bound, source })?;
            }
        }
    }
    Ok(())
}

/// Decode the bytes produced by [`encode_length1_array`] back into the
/// single length-1 [`ArrayRef`] (column 0 of the one-batch stream).
pub(crate) fn decode_length1_array(bytes: &[u8]) -> Result<ArrayRef, DecodeError> {
    let reader = StreamReader::try_new(Cursor::new(bytes), None)
        .map_err(|e| DecodeError::ArrowIpc(e.to_string()))?;
    let batches: Vec<RecordBatch> = reader
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| DecodeError::ArrowIpc(e.to_string()))?;
    if batches.len() != 1 {
        return Err(DecodeError::UnexpectedBatchCount(batches.len()));
    }
    let batch = &batches[0];
    if batch.num_columns() != 1 {
        return Err(DecodeError::ArrowIpc(format!(
            "expected exactly one column, got {}",
            batch.num_columns()
        )));
    }
    // The aggregate is a single value; callers read index 0 as the only
    // element. Reject any other row count so malformed manifest data fails
    // loudly here rather than silently yielding a wrong min/max (which would
    // corrupt list-level prune decisions).
    if batch.num_rows() != 1 {
        return Err(DecodeError::ArrowIpc(format!(
            "expected exactly one row, got {}",
            batch.num_rows()
        )));
    }
    Ok(batch.column(0).clone())
}

// ---------------------------------------------------------
// FtsSummaryAgg: custom packed.
//
// Layout (all LE):
//   u32 bloom_len                  (== n_blocks × BLOCK_BYTES; 0 ⇒ no bloom)
//   [bloom_len bytes]              (Bloom::to_bytes output)
//   u32 n_terms_distinct           (per-superfile count fits u32; widened to
//                                   u64 in memory)
//   u32 min_term_len
//   [min_term bytes]
//   u32 max_term_len
//   [max_term bytes]               (empty min+max ⇒ no range, i.e. None)
//   u64 total_tokens
//   u64 n_scored_docs
//
// A payload that ends after `max_term` is an older engine's, which
// carried no totals, and is refused with the fix; one ending inside
// them is truncated. Each summary is a length-delimited blob inside
// the manifest's binary column, so a field appended after the totals
// is invisible to a decoder that stops reading here — which is what
// makes appending safe, so do not add a trailing-bytes rejection.
//
// ---------------------------------------------------------

pub fn encode_fts_summary(s: &FtsSummaryAgg) -> Vec<u8> {
    let mut out = Vec::new();
    write_fts_summary(&mut out, s);
    out
}

/// [`encode_fts_summary`], appended to `out`.
fn write_fts_summary(out: &mut Vec<u8>, s: &FtsSummaryAgg) {
    let bloom_bytes = s
        .term_bloom
        .as_ref()
        .map(|b| b.to_bytes())
        .unwrap_or_default();
    // `None` range encodes as empty min+max (the 0-term / no-range sentinel).
    let (min_term, max_term): (&[u8], &[u8]) = match &s.term_range {
        Some((mn, mx)) => (mn, mx),
        None => (&[], &[]),
    };
    out.extend_from_slice(&(bloom_bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(&bloom_bytes);
    // Keep the wire field u32 (a single superfile's distinct count fits) so
    // the part format is unchanged; saturate the u64 in-memory value.
    out.extend_from_slice(
        &u32::try_from(s.n_terms_distinct)
            .unwrap_or(u32::MAX)
            .to_le_bytes(),
    );
    out.extend_from_slice(&(min_term.len() as u32).to_le_bytes());
    out.extend_from_slice(min_term);
    out.extend_from_slice(&(max_term.len() as u32).to_le_bytes());
    out.extend_from_slice(max_term);
    if let Some(stats) = s.length_stats {
        out.extend_from_slice(&stats.total_tokens.to_le_bytes());
        out.extend_from_slice(&stats.n_scored_docs.to_le_bytes());
        // Follows the totals, so it is only ever written after them.
        if let Some(avgdl) = s.baked_avgdl {
            out.extend_from_slice(&avgdl.to_bits().to_le_bytes());
        }
    }
}

pub fn decode_fts_summary(bytes: &[u8]) -> Result<FtsSummaryAgg, DecodeError> {
    let mut c = Cursor::new(bytes);
    let bloom_len = read_u32(&mut c, "bloom_len")? as usize;
    let bloom_bytes = view_n(&mut c, bloom_len, "bloom_bytes")?;
    // Empty bloom run ⇒ "no bloom info" (None); a non-empty run must be a
    // valid bloom layout.
    let term_bloom = if bloom_bytes.is_empty() {
        None
    } else {
        Some(Bloom::from_bytes(bloom_bytes).ok_or(DecodeError::InvalidBloomLayout(bloom_len))?)
    };
    let n_terms_distinct = u64::from(read_u32(&mut c, "n_terms_distinct")?);
    let min_len = read_u32(&mut c, "min_term_len")? as usize;
    let min_term = read_n(&mut c, min_len, "min_term")?;
    let max_len = read_u32(&mut c, "max_term_len")? as usize;
    let max_term = read_n(&mut c, max_len, "max_term")?;
    // Both-empty is the "no range" sentinel (None). Otherwise it's a real
    // `[min, max]` — which must be ordered. An empty min is legal (the empty
    // string is lex-smallest), but `min > max` is an inverted, corrupt range
    // that would break prefix-overlap pruning, so reject it.
    let term_range = if min_term.is_empty() && max_term.is_empty() {
        None
    } else if min_term <= max_term {
        Some((min_term, max_term))
    } else {
        return Err(DecodeError::InvalidTermRange);
    };
    if c.position() as usize == c.get_ref().len() {
        return Err(DecodeError::FtsSummaryTooOld);
    }
    let length_stats = Some(ColumnLengthStats {
        total_tokens: read_u64(&mut c, "total_tokens")?,
        n_scored_docs: read_u64(&mut c, "n_scored_docs")?,
    });
    // Absent on a summary written before it was recorded.
    let baked_avgdl = match c.position() as usize == c.get_ref().len() {
        true => None,
        false => Some(f32::from_bits(read_u32(&mut c, "baked_avgdl")?)),
    };
    Ok(FtsSummaryAgg {
        term_bloom,
        n_terms_distinct,
        term_range,
        length_stats,
        baked_avgdl,
    })
}

// ---------------------------------------------------------
// VectorSummary: custom packed.
//
// Layout (all LE):
//   u32 dim
//   [dim × f32]   (centroid)
//   u32 n_cells
//   per cell:
//     u32 cell_id (`u32::MAX` = unscoped legacy IVF)
//     u32 cluster_block_len
//     cluster-centroid block
// ---------------------------------------------------------

/// fp32 cluster-centroid block: `n_cent, dim, tag, counts[n_cent],
/// centroids[n_cent*dim]` — all little-endian.
pub fn encode_cluster_centroids(cl: &ClusterCentroids) -> Vec<u8> {
    let nc = cl.n_cent as usize;
    let cd = cl.dim as usize;
    // A summary whose fp32 was dropped (`summary_centroids_from_superfiles`,
    // read-only consumer memory mode) must never reach the wire: the
    // slow-state blob and manifest parts are re-encoded from these resident
    // structs, so persisting empty centroids would corrupt routing state
    // for every future open. Fail loudly instead — only writer handles
    // (which must keep the mode off) encode summaries.
    assert!(
        cl.centroids.len() == nc * cd,
        "encode_cluster_centroids on a stripped summary ({} of {} fp32 values); \
         writer handles must not enable summary_centroids_from_superfiles",
        cl.centroids.len(),
        nc * cd,
    );
    let body = nc * cd;
    let mut out = Vec::with_capacity(12 + nc * 4 + body * 4);
    out.extend_from_slice(&cl.n_cent.to_le_bytes());
    out.extend_from_slice(&cl.dim.to_le_bytes());
    out.extend_from_slice(&CLUSTER_CENTROIDS_WIRE_FP32.to_le_bytes());
    for &c in &cl.counts {
        out.extend_from_slice(&c.to_le_bytes());
    }
    for &v in &cl.centroids {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

/// Append the packed 1-bit admit slab (rot seed, word width, codes,
/// norms) — the tail of the `CFR0` routing wire form.
fn append_admit_slab(out: &mut Vec<u8>, admit: &RabitqAdmitCodes) {
    out.extend_from_slice(&admit.rot_seed.to_le_bytes());
    out.extend_from_slice(&(admit.words_per_code as u32).to_le_bytes());
    for &word in &admit.codes {
        out.extend_from_slice(&word.to_le_bytes());
    }
    for &norm in &admit.norms {
        out.extend_from_slice(&norm.to_le_bytes());
    }
}

/// Routing-only encoder (`CFR0`): counts plus the admit slab, no fp32
/// payload. Reads only the slab and counts, so it works from both full
/// and stripped instances. A cell without a built slab (degenerate dim
/// mismatch — the prewarm skips those) falls back to the plain fp32
/// form so the artifact stays decodable everywhere.
pub(crate) fn encode_cluster_centroids_routing(cl: &ClusterCentroids) -> Vec<u8> {
    let Some(admit) = cl.admit_codes_built() else {
        return encode_cluster_centroids(cl);
    };
    let nc = cl.n_cent as usize;
    let mut out =
        Vec::with_capacity(12 + nc * 4 + 12 + admit.codes.len() * 8 + admit.norms.len() * 4);
    out.extend_from_slice(&cl.n_cent.to_le_bytes());
    out.extend_from_slice(&cl.dim.to_le_bytes());
    out.extend_from_slice(&CLUSTER_CENTROIDS_WIRE_RABITQ_ONLY.to_le_bytes());
    for &c in &cl.counts {
        out.extend_from_slice(&c.to_le_bytes());
    }
    append_admit_slab(&mut out, admit);
    out
}

pub fn decode_cluster_centroids(bytes: &[u8]) -> Result<ClusterCentroids, DecodeError> {
    let mut c = Cursor::new(bytes);
    let n_cent = read_u32(&mut c, "cluster_n_cent")? as usize;
    let cdim = read_u32(&mut c, "cluster_dim")? as usize;

    if n_cent == 0 {
        return Ok(ClusterCentroids::empty());
    }

    let tag = read_u32(&mut c, "cluster_wire_tag")?;
    if tag != CLUSTER_CENTROIDS_WIRE_FP32 && tag != CLUSTER_CENTROIDS_WIRE_RABITQ_ONLY {
        return Err(DecodeError::InvalidVectorSummary(format!(
            "cluster centroids wire tag {tag:#010x}, want {CLUSTER_CENTROIDS_WIRE_FP32:#010x} \
             or {CLUSTER_CENTROIDS_WIRE_RABITQ_ONLY:#010x}"
        )));
    }

    let counts_b = view_n(&mut c, n_cent * 4, "cluster_counts")?;
    let counts: Vec<u32> = counts_b
        .chunks_exact(4)
        .map(|b| u32::from_le_bytes(b.try_into().expect("chunks_exact(4) yields 4-byte slices")))
        .collect();

    if tag == CLUSTER_CENTROIDS_WIRE_FP32 {
        // n_cent * cdim can't overflow usize on 64-bit (both are u32), but
        // the *4 byte size can — check the whole chain so a crafted header
        // errors rather than wrapping to a short read (silent truncation).
        let body_bytes = n_cent
            .checked_mul(cdim)
            .and_then(|body| body.checked_mul(4))
            .ok_or_else(|| {
                DecodeError::InvalidVectorSummary(format!(
                    "cluster centroids byte size overflow: n_cent={n_cent} dim={cdim}"
                ))
            })?;
        let centroids_b = view_n(&mut c, body_bytes, "cluster_centroids")?;
        let centroids = decode_f32_le_vec(centroids_b);
        return Ok(ClusterCentroids::from_decoded(
            n_cent as u32,
            cdim as u32,
            centroids,
            counts,
        ));
    }

    // Routing-only block (`CFR0`): no fp32 payload on the wire. The
    // instance decodes into the stripped shape; exact scans read the
    // slow-CAS centroid section (hidden) or full parts (user) instead.

    let rot_seed = read_u64(&mut c, "admit_rot_seed")?;
    let words_per_code = read_u32(&mut c, "admit_words_per_code")? as usize;
    // Reject a header whose word width disagrees with the declared dim —
    // scoring would slice the code slab at the wrong stride.
    let expected_words = cdim.div_ceil(ADMIT_CODE_WORD_BITS);
    if words_per_code != expected_words {
        return Err(DecodeError::InvalidVectorSummary(format!(
            "admit slab words_per_code {words_per_code}, want {expected_words} for dim {cdim}"
        )));
    }
    let codes_bytes = n_cent
        .checked_mul(words_per_code)
        .and_then(|words| words.checked_mul(8))
        .ok_or_else(|| {
            DecodeError::InvalidVectorSummary(format!(
                "admit slab byte size overflow: n_cent={n_cent} words_per_code={words_per_code}"
            ))
        })?;
    let codes_b = view_n(&mut c, codes_bytes, "admit_codes")?;
    let codes: Vec<u64> = codes_b
        .chunks_exact(8)
        .map(|b| u64::from_le_bytes(b.try_into().expect("chunks_exact(8) yields 8-byte slices")))
        .collect();
    let norms_b = view_n(&mut c, n_cent * 4, "admit_norms")?;
    let norms = decode_f32_le_vec(norms_b);
    let admit = RabitqAdmitCodes {
        rot_seed,
        words_per_code,
        codes,
        norms,
    };

    Ok(ClusterCentroids::from_decoded_routing(
        n_cent as u32,
        cdim as u32,
        counts,
        admit,
    ))
}

pub fn encode_vector_summary(s: &VectorSummary, mode: SummaryWireMode) -> Vec<u8> {
    let dim = s.centroid.len();
    let mut out = Vec::new();
    out.extend_from_slice(&(dim as u32).to_le_bytes());
    for &v in &s.centroid {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out.extend_from_slice(&(s.cells.len() as u32).to_le_bytes());
    for cell in &s.cells {
        out.extend_from_slice(&cell.cell_id.unwrap_or(u32::MAX).to_le_bytes());
        let encoded = match mode {
            SummaryWireMode::Full => encode_cluster_centroids(&cell.clusters),
            SummaryWireMode::RoutingOnly => encode_cluster_centroids_routing(&cell.clusters),
        };
        out.extend_from_slice(&(encoded.len() as u32).to_le_bytes());
        out.extend_from_slice(&encoded);
    }
    out
}

pub fn decode_vector_summary(bytes: &[u8]) -> Result<VectorSummary, DecodeError> {
    let mut c = Cursor::new(bytes);
    let dim = read_u32(&mut c, "dim")? as usize;
    let centroid_bytes = view_n(&mut c, dim * 4, "centroid")?;
    let centroid = decode_f32_le_vec(centroid_bytes);

    let n_cells = read_u32(&mut c, "vector_summary_n_cells")? as usize;
    let mut cells = Vec::with_capacity(n_cells);
    for _ in 0..n_cells {
        let raw_cell_id = read_u32(&mut c, "vector_summary_cell_id")?;
        let block_len = read_u32(&mut c, "vector_summary_cluster_block_len")? as usize;
        let block = view_n(&mut c, block_len, "vector_summary_cluster_block")?;
        cells.push(CellVectorSummary {
            cell_id: (raw_cell_id != u32::MAX).then_some(raw_cell_id),
            clusters: decode_cluster_centroids(block)?,
        });
    }
    Ok(VectorSummary { centroid, cells })
}

// ---------------------------------------------------------
// Map-of-summary wrappers.
//
// Layout (all LE):
//   u32 n_entries
//   for each entry:
//     u32 key_len
//     [key_len bytes]    (column name, UTF-8)
//     u32 value_len
//     [value_len bytes]  (encode_<inner>)
// ---------------------------------------------------------

pub fn encode_fts_summary_map(map: &HashMap<FieldId, FtsSummaryAgg>) -> Vec<u8> {
    let mut columns: Vec<(&FieldId, &FtsSummaryAgg)> = map.iter().collect();
    columns.sort_unstable_by_key(|(id, _)| **id);
    let mut out = Vec::new();
    out.extend_from_slice(&(columns.len() as u32).to_le_bytes());
    for (id, summary) in columns {
        let key = wire_key(*id);
        out.extend_from_slice(&(key.len() as u32).to_le_bytes());
        out.extend_from_slice(key.as_bytes());
        // The value's length goes before it, once it is known.
        let len_at = out.len();
        out.extend_from_slice(&0u32.to_le_bytes());
        let value_at = out.len();
        write_fts_summary(&mut out, summary);
        let value_len = (out.len() - value_at) as u32;
        out[len_at..value_at].copy_from_slice(&value_len.to_le_bytes());
    }
    out
}

pub fn decode_fts_summary_map(
    bytes: &[u8],
    legacy: Option<&LegacyNames>,
) -> Result<HashMap<FieldId, FtsSummaryAgg>, DecodeError> {
    let mut c = Cursor::new(bytes);
    let n = read_u32(&mut c, "fts_map_n")? as usize;
    let mut out = HashMap::with_capacity(n);
    for _ in 0..n {
        let kl = read_u32(&mut c, "fts_key_len")? as usize;
        let k = read_n(&mut c, kl, "fts_key")?;
        let key = String::from_utf8(k)
            .map_err(|e| DecodeError::ArrowIpc(format!("fts key utf-8: {e}")))?;
        let vl = read_u32(&mut c, "fts_value_len")? as usize;
        let v = view_n(&mut c, vl, "fts_value")?;
        if let Some(id) = parse_wire_key(&key, legacy) {
            out.insert(id, decode_fts_summary(v)?);
        }
    }
    Ok(out)
}

pub fn encode_vector_summary_map(
    map: &HashMap<FieldId, VectorSummary>,
    mode: SummaryWireMode,
) -> Vec<u8> {
    let mut ids: Vec<FieldId> = map.keys().copied().collect();
    ids.sort();
    let mut out = Vec::new();
    out.extend_from_slice(&(ids.len() as u32).to_le_bytes());
    for id in ids {
        let key = wire_key(id);
        let key_bytes = key.as_bytes();
        let value_bytes = encode_vector_summary(&map[&id], mode);
        out.extend_from_slice(&(key_bytes.len() as u32).to_le_bytes());
        out.extend_from_slice(key_bytes);
        out.extend_from_slice(&(value_bytes.len() as u32).to_le_bytes());
        out.extend_from_slice(&value_bytes);
    }
    out
}

pub fn decode_vector_summary_map(
    bytes: &[u8],
    legacy: Option<&LegacyNames>,
) -> Result<HashMap<FieldId, VectorSummary>, DecodeError> {
    let mut c = Cursor::new(bytes);
    let n = read_u32(&mut c, "vec_map_n")? as usize;
    let mut out = HashMap::with_capacity(n);
    for _ in 0..n {
        let kl = read_u32(&mut c, "vec_key_len")? as usize;
        let k = read_n(&mut c, kl, "vec_key")?;
        let key = String::from_utf8(k)
            .map_err(|e| DecodeError::ArrowIpc(format!("vec key utf-8: {e}")))?;
        let vl = read_u32(&mut c, "vec_value_len")? as usize;
        let v = view_n(&mut c, vl, "vec_value")?;
        if let Some(id) = parse_wire_key(&key, legacy) {
            out.insert(id, decode_vector_summary(v)?);
        }
    }
    Ok(out)
}

// ---------------------------------------------------------
// Cursor helpers.
// ---------------------------------------------------------

fn read_u32(c: &mut Cursor<&[u8]>, what: &'static str) -> Result<u32, DecodeError> {
    let b = view_n(c, 4, what)?;
    Ok(u32::from_le_bytes(
        b.try_into().expect("view_n(4) yields a 4-byte slice"),
    ))
}

fn read_u64(c: &mut Cursor<&[u8]>, what: &'static str) -> Result<u64, DecodeError> {
    let b = view_n(c, 8, what)?;
    Ok(u64::from_le_bytes(
        b.try_into().expect("view_n(8) yields an 8-byte slice"),
    ))
}

fn read_n(c: &mut Cursor<&[u8]>, n: usize, what: &'static str) -> Result<Vec<u8>, DecodeError> {
    view_n(c, n, what).map(<[u8]>::to_vec)
}

/// Borrow the next `n` bytes from the cursor without copying. The payload
/// decoders (centroids, bloom blocks) view the wire bytes in place and do
/// one SIMD pass straight into their final allocation — the manifest's
/// centroid regions are pure little-endian fp32, so decode stays a bounds
/// check plus a cast-speed copy, never a per-element parse.
fn view_n<'a>(
    c: &mut Cursor<&'a [u8]>,
    n: usize,
    what: &'static str,
) -> Result<&'a [u8], DecodeError> {
    let pos = c.position() as usize;
    let buf = *c.get_ref();
    if pos + n > buf.len() {
        return Err(DecodeError::Truncated {
            what,
            needed: n,
            had: buf.len().saturating_sub(pos),
        });
    }
    c.set_position((pos + n) as u64);
    Ok(&buf[pos..pos + n])
}

#[cfg(test)]
mod decode_error_tests {
    //! Exercise the error/empty branches of the binary decoders so the
    //! shape-mismatch paths (truncation, bad arrow columns, unpaired
    //! min/max, non-UTF-8 map keys) are covered, not just the happy
    //! round-trips.
    use std::{collections::HashMap, io::Cursor, sync::Arc};

    use arrow::ipc::writer::StreamWriter;
    use arrow_array::{ArrayRef, Int64Array, RecordBatch, StringArray};
    use arrow_schema::{DataType, Field, Schema};

    use super::{
        DecodeError, FTS_SUMMARY_TOO_OLD_MSG, ScalarStatsAgg, ScalarValue, ScalarValueCounts,
        decode_fts_summary, decode_fts_summary_map, decode_length1_array, decode_scalar_stats,
        decode_value_counts, decode_vector_summary, decode_vector_summary_map, encode_fts_summary,
        encode_length1_array, encode_scalar_stats, read_n, read_u32,
    };
    use crate::{
        superfile::fts::reader::ColumnLengthStats,
        supertable::{
            manifest::FtsSummaryAgg,
            schema::{FieldId, wire_key},
        },
        test_helpers::fid,
    };

    /// Hand-build a `decode_fts_summary` payload: no bloom, a given
    /// distinct count, the `(min_term, max_term)` pair verbatim, then the
    /// totals. Lets a test plant a half-empty range the encoder would
    /// never emit.
    fn fts_summary_bytes(n_terms_distinct: u32, min_term: &[u8], max_term: &[u8]) -> Vec<u8> {
        let mut out = fts_summary_bytes_without_totals(n_terms_distinct, min_term, max_term);
        out.extend_from_slice(&TEST_TOTAL_TOKENS.to_le_bytes());
        out.extend_from_slice(&TEST_SCORED_DOCS.to_le_bytes());
        out
    }

    /// [`fts_summary_bytes`] ending after `max_term`, with no totals.
    fn fts_summary_bytes_without_totals(
        n_terms_distinct: u32,
        min_term: &[u8],
        max_term: &[u8],
    ) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&0u32.to_le_bytes()); // bloom_len = 0 ⇒ no bloom
        out.extend_from_slice(&n_terms_distinct.to_le_bytes());
        out.extend_from_slice(&(min_term.len() as u32).to_le_bytes());
        out.extend_from_slice(min_term);
        out.extend_from_slice(&(max_term.len() as u32).to_le_bytes());
        out.extend_from_slice(max_term);
        out
    }

    // ---- FtsSummaryAgg length totals: the wire tail ----

    /// Totals a test can recognise on the way back out.
    const TEST_TOTAL_TOKENS: u64 = 4_242;
    const TEST_SCORED_DOCS: u64 = 707;
    /// A build-time average length, as a stored fixed-point value.
    const TEST_BAKED_AVGDL: f32 = 5.999;

    #[test]
    fn fts_summary_without_totals_is_rejected() {
        // Reading a missing tail as zero would claim a column with no
        // documents and silently shrink the table-wide average and
        // collection size.
        let bytes = fts_summary_bytes_without_totals(3, b"a", b"z");
        let err = decode_fts_summary(&bytes).expect_err("a payload without totals must not decode");
        assert!(matches!(err, DecodeError::FtsSummaryTooOld), "{err:?}");
        assert_eq!(err.to_string(), FTS_SUMMARY_TOO_OLD_MSG);
    }

    #[test]
    fn fts_summary_map_without_totals_names_the_fix() {
        // The map decoder is the manifest part's entry point; the fix must survive it.
        let value = fts_summary_bytes_without_totals(3, b"a", b"z");
        let key = wire_key(fid("body"));
        let key = key.as_bytes();
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&1u32.to_le_bytes());
        bytes.extend_from_slice(&(key.len() as u32).to_le_bytes());
        bytes.extend_from_slice(key);
        bytes.extend_from_slice(&(value.len() as u32).to_le_bytes());
        bytes.extend_from_slice(&value);
        let err =
            decode_fts_summary_map(&bytes, None).expect_err("an old summary map must not decode");
        assert!(matches!(err, DecodeError::FtsSummaryTooOld), "{err:?}");
    }

    #[test]
    fn fts_summary_totals_round_trip() {
        for baked_avgdl in [Some(TEST_BAKED_AVGDL), None] {
            let agg = FtsSummaryAgg {
                term_bloom: None,
                n_terms_distinct: 9,
                term_range: Some((b"a".to_vec(), b"z".to_vec())),
                length_stats: Some(ColumnLengthStats {
                    total_tokens: TEST_TOTAL_TOKENS,
                    n_scored_docs: TEST_SCORED_DOCS,
                }),
                baked_avgdl,
            };
            let got = decode_fts_summary(&encode_fts_summary(&agg)).expect("decode");
            assert_eq!(got, agg);
        }
    }

    #[test]
    fn fts_summary_truncated_tail_is_rejected() {
        // Half a tail is a truncated write.
        let agg = FtsSummaryAgg {
            term_bloom: None,
            n_terms_distinct: 1,
            term_range: None,
            length_stats: Some(ColumnLengthStats {
                total_tokens: TEST_TOTAL_TOKENS,
                n_scored_docs: TEST_SCORED_DOCS,
            }),
            baked_avgdl: None,
        };
        let bytes = encode_fts_summary(&agg);
        let truncated = &bytes[..bytes.len() - size_of::<u64>()];
        let err = decode_fts_summary(truncated).expect_err("half a tail must not decode");
        assert!(matches!(err, DecodeError::Truncated { .. }), "{err:?}");
    }

    /// One length-1 arrow-IPC RecordBatch with the given fields/columns,
    /// matching the on-wire shape `encode_scalar_stats` emits.
    fn ipc_batch(fields: Vec<Field>, arrays: Vec<ArrayRef>) -> Vec<u8> {
        let schema = Arc::new(Schema::new(fields));
        let batch = RecordBatch::try_new(schema.clone(), arrays).expect("batch");
        let mut out = Vec::new();
        {
            let mut w = StreamWriter::try_new(&mut out, &schema).expect("ipc init");
            w.write(&batch).expect("ipc write");
            w.finish().expect("ipc finish");
        }
        out
    }

    /// `decode_value_counts` rejects corrupt / wrong-shaped manifest bytes with
    /// a typed `DecodeError` (never a panic): manifest bytes are read from
    /// object storage and can be truncated or corrupted.
    #[test]
    fn decode_value_counts_rejects_malformed_input() {
        use arrow_array::UInt64Array;

        // Not an Arrow-IPC stream at all → reader init / collect fails.
        assert!(matches!(
            decode_value_counts(b"definitely-not-arrow-ipc"),
            Err(DecodeError::ArrowIpc(_))
        ));

        // A single-column batch (the wire form is value + count = 2 columns).
        let one_col = ipc_batch(
            vec![Field::new("value", DataType::Int64, false)],
            vec![Arc::new(Int64Array::from(vec![1i64])) as ArrayRef],
        );
        assert!(matches!(
            decode_value_counts(&one_col),
            Err(DecodeError::ArrowIpc(msg)) if msg.contains("2 columns")
        ));

        // Count column typed Int64 instead of UInt64 → downcast rejected.
        let wrong_count = ipc_batch(
            vec![
                Field::new("value", DataType::Int64, false),
                Field::new("count", DataType::Int64, false),
            ],
            vec![
                Arc::new(Int64Array::from(vec![7i64])) as ArrayRef,
                Arc::new(Int64Array::from(vec![3i64])) as ArrayRef,
            ],
        );
        assert!(matches!(
            decode_value_counts(&wrong_count),
            Err(DecodeError::ArrowIpc(msg)) if msg.contains("UInt64")
        ));

        // A null value entry → value counts must not carry nulls.
        let with_null = ipc_batch(
            vec![
                Field::new("value", DataType::Int64, true),
                Field::new("count", DataType::UInt64, false),
            ],
            vec![
                Arc::new(Int64Array::from(vec![None])) as ArrayRef,
                Arc::new(UInt64Array::from(vec![1u64])) as ArrayRef,
            ],
        );
        assert!(matches!(
            decode_value_counts(&with_null),
            Err(DecodeError::ArrowIpc(msg)) if msg.contains("null")
        ));
    }

    /// Columns in the batch whose decoded bounds must not share a body.
    const PINNED_BODY_COLUMNS: u32 = 400;
    /// Values per column, enough that each column is sketched and the batch
    /// body runs to hundreds of kilobytes.
    const PINNED_BODY_VALUES: i64 = 300;
    /// What a bound's array may report once it owns its bytes: its own
    /// buffers and nothing of the batch it came from.
    const OWNED_BOUND_CEILING_BYTES: usize = 1024;

    /// Decoded bounds own their bytes: a bound's array reports its own
    /// buffer, not the decoded body of the whole batch it was sliced from.
    #[test]
    fn decoded_bounds_do_not_pin_the_ipc_body() {
        let mut stats = HashMap::new();
        for i in 0..PINNED_BODY_COLUMNS {
            let column: ArrayRef = Arc::new(Int64Array::from_iter_values(0..PINNED_BODY_VALUES));
            stats.insert(
                FieldId(i),
                ScalarStatsAgg::from_column(&column).expect("stats"),
            );
        }
        let bytes = encode_scalar_stats(&stats);
        assert!(
            bytes.len() > PINNED_BODY_COLUMNS as usize * OWNED_BOUND_CEILING_BYTES,
            "the body is large: {} bytes",
            bytes.len()
        );
        let decoded = decode_scalar_stats(&bytes, None).expect("decode");
        assert_eq!(decoded.len(), PINNED_BODY_COLUMNS as usize);
        for agg in decoded.values() {
            for bound in [&agg.min, &agg.max] {
                assert!(
                    bound.get_array_memory_size() < OWNED_BOUND_CEILING_BYTES,
                    "a bound reports {} bytes",
                    bound.get_array_memory_size()
                );
            }
        }
    }

    /// `decode_length1_array` rejects corrupt / wrong-shaped bytes with a typed
    /// error rather than panicking.
    #[test]
    fn decode_length1_array_rejects_malformed_input() {
        // Garbage bytes → IPC error.
        assert!(decode_length1_array(b"not-ipc").is_err());

        // Two columns where a length-1 aggregate wire form has exactly one.
        let two_col = ipc_batch(
            vec![
                Field::new("a", DataType::Int64, false),
                Field::new("b", DataType::Int64, false),
            ],
            vec![
                Arc::new(Int64Array::from(vec![1i64])) as ArrayRef,
                Arc::new(Int64Array::from(vec![2i64])) as ArrayRef,
            ],
        );
        assert!(
            decode_length1_array(&two_col).is_err(),
            "a multi-column batch is not a valid length-1 aggregate",
        );
    }

    /// An empty blob decodes to an empty table (the zero-length sentinel
    /// `encode_scalar_stats` emits for an empty input).
    #[test]
    fn decode_scalar_stats_empty_is_empty_table() {
        let table = decode_scalar_stats(&[], None).expect("empty");
        assert!(table.is_empty());
        // The empty table round-trips back to a zero-length blob.
        assert!(encode_scalar_stats(&HashMap::new()).is_empty());
    }

    /// Full encode → decode round-trip of a populated table, with columns
    /// exercising every optional-field combination (min/max only; +nulls;
    /// +sum; all of them). Confirms the suffixed-column wire format and the
    /// decode assembly reconstruct each per-column `ScalarStatsAgg` exactly,
    /// including which optional stats are present vs absent.
    #[test]
    fn encode_decode_scalar_stats_round_trips_all_optional_field_combos() {
        let i64_arr = |v: i64| Arc::new(Int64Array::from(vec![v])) as ArrayRef;
        let str_arr = |v: &str| Arc::new(StringArray::from(vec![v])) as ArrayRef;

        let mut table: HashMap<FieldId, ScalarStatsAgg> = HashMap::new();
        // Every stat present.
        table.insert(
            fid("full"),
            ScalarStatsAgg {
                min: i64_arr(1),
                max: i64_arr(100),
                null_count: Some(7),
                sum: Some(i64_arr(5050)),
                hll: Some(vec![0xde, 0xad, 0xbe, 0xef]),
                value_counts: ScalarValueCounts::from_entries(vec![
                    (ScalarValue::Int64(Some(1)), 2),
                    (ScalarValue::Int64(Some(100)), 3),
                ]),
            },
        );
        // Min/max only (the `from_min_max` shape).
        table.insert(
            fid("bounds_only"),
            ScalarStatsAgg::from_min_max(str_arr("alpha"), str_arr("omega")),
        );
        // Nulls but no sum/hll (e.g. a non-summable type that still counts nulls).
        table.insert(
            fid("nulls_no_sum"),
            ScalarStatsAgg {
                min: i64_arr(-3),
                max: i64_arr(9),
                null_count: Some(2),
                sum: None,
                hll: None,
                value_counts: None,
            },
        );

        let decoded = decode_scalar_stats(&encode_scalar_stats(&table), None).expect("round-trip");
        assert_eq!(decoded, table);
    }

    /// Garbage (non-arrow-IPC) bytes surface an `ArrowIpc` decode error.
    #[test]
    fn decode_scalar_stats_garbage_is_arrow_ipc_error() {
        let err = decode_scalar_stats(b"definitely not arrow ipc", None).expect_err("garbage");
        assert!(matches!(err, DecodeError::ArrowIpc(_)), "got {err:?}");
    }

    /// A `__nulls` column typed as something other than UInt64 is rejected.
    #[test]
    fn decode_scalar_stats_wrong_nulls_type_errors() {
        let bytes = ipc_batch(
            vec![Field::new("c__nulls", DataType::Int64, true)],
            vec![Arc::new(Int64Array::from(vec![1])) as ArrayRef],
        );
        let err = decode_scalar_stats(&bytes, None).expect_err("bad nulls type");
        assert!(matches!(err, DecodeError::ArrowIpc(_)), "got {err:?}");
    }

    /// A column whose name carries no recognized stats suffix is rejected.
    #[test]
    fn decode_scalar_stats_unknown_suffix_errors() {
        let bytes = ipc_batch(
            vec![Field::new("c__bogus", DataType::Int64, true)],
            vec![Arc::new(Int64Array::from(vec![1])) as ArrayRef],
        );
        let err = decode_scalar_stats(&bytes, None).expect_err("bad suffix");
        assert!(matches!(err, DecodeError::ArrowIpc(_)), "got {err:?}");
    }

    /// A single length-1 array round-trips through encode/decode.
    #[test]
    fn decode_length1_array_round_trips_single_row() {
        let arr: ArrayRef = Arc::new(Int64Array::from(vec![42]));
        let bytes = encode_length1_array("v", &arr).expect("encode");
        let decoded = decode_length1_array(&bytes).expect("decode");
        assert_eq!(decoded.to_data(), arr.to_data());
    }

    /// Encoding a non-length-1 array fails fast, before any bytes are
    /// written, so an invalid aggregate never reaches a persisted manifest.
    #[test]
    fn encode_length1_array_rejects_non_single_row() {
        use super::EncodeError;
        let multi: ArrayRef = Arc::new(Int64Array::from(vec![1, 2]));
        let err = encode_length1_array("v", &multi).expect_err("multi-row");
        assert!(matches!(err, EncodeError::WrongRowCount(2)), "got {err:?}");

        let empty: ArrayRef = Arc::new(Int64Array::from(Vec::<i64>::new()));
        let err = encode_length1_array("v", &empty).expect_err("zero-row");
        assert!(matches!(err, EncodeError::WrongRowCount(0)), "got {err:?}");
    }

    /// A multi-row batch is rejected — callers read index 0 as the only
    /// element, so accepting >1 rows would silently produce a wrong
    /// aggregate min/max and corrupt list-level prune decisions.
    #[test]
    fn decode_length1_array_rejects_multi_row() {
        let bytes = ipc_batch(
            vec![Field::new("v", DataType::Int64, true)],
            vec![Arc::new(Int64Array::from(vec![1, 2, 3])) as ArrayRef],
        );
        let err = decode_length1_array(&bytes).expect_err("multi-row");
        assert!(matches!(err, DecodeError::ArrowIpc(_)), "got {err:?}");
    }

    /// A zero-row batch is rejected for the same single-value contract.
    #[test]
    fn decode_length1_array_rejects_zero_row() {
        let bytes = ipc_batch(
            vec![Field::new("v", DataType::Int64, true)],
            vec![Arc::new(Int64Array::from(Vec::<i64>::new())) as ArrayRef],
        );
        let err = decode_length1_array(&bytes).expect_err("zero-row");
        assert!(matches!(err, DecodeError::ArrowIpc(_)), "got {err:?}");
    }

    /// A batch with more than one column is rejected — the aggregate is a
    /// single value, read from column 0.
    #[test]
    fn decode_length1_array_rejects_multi_column() {
        let bytes = ipc_batch(
            vec![
                Field::new("a", DataType::Int64, true),
                Field::new("b", DataType::Int64, true),
            ],
            vec![
                Arc::new(Int64Array::from(vec![1])) as ArrayRef,
                Arc::new(Int64Array::from(vec![2])) as ArrayRef,
            ],
        );
        let err = decode_length1_array(&bytes).expect_err("multi-column");
        assert!(matches!(err, DecodeError::ArrowIpc(_)), "got {err:?}");
    }

    /// A stream carrying more than one batch is rejected with the
    /// dedicated `UnexpectedBatchCount` error.
    #[test]
    fn decode_length1_array_rejects_multi_batch() {
        let schema = Arc::new(Schema::new(vec![Field::new("v", DataType::Int64, true)]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Int64Array::from(vec![1])) as ArrayRef],
        )
        .expect("batch");
        let mut out = Vec::new();
        {
            let mut w = StreamWriter::try_new(&mut out, &schema).expect("ipc init");
            w.write(&batch).expect("write 1");
            w.write(&batch).expect("write 2");
            w.finish().expect("finish");
        }
        let err = decode_length1_array(&out).expect_err("two batches");
        assert!(
            matches!(err, DecodeError::UnexpectedBatchCount(2)),
            "got {err:?}"
        );
    }

    /// Garbage (non-arrow-IPC) bytes surface an `ArrowIpc` error from the
    /// length-1 decoder's reader-init path.
    #[test]
    fn decode_length1_array_garbage_is_arrow_ipc_error() {
        let err = decode_length1_array(b"definitely not arrow ipc").expect_err("garbage");
        assert!(matches!(err, DecodeError::ArrowIpc(_)), "got {err:?}");
    }

    /// A `__min` without a matching `__max` is an unpaired-column error.
    #[test]
    fn decode_scalar_stats_unpaired_min_errors() {
        let bytes = ipc_batch(
            vec![Field::new("c__min", DataType::Utf8, true)],
            vec![Arc::new(StringArray::from(vec!["a"])) as ArrayRef],
        );
        let err = decode_scalar_stats(&bytes, None).expect_err("unpaired min");
        assert!(matches!(err, DecodeError::ArrowIpc(_)), "got {err:?}");
    }

    /// Truncated bytes (here a too-short vector summary) surface a
    /// `Truncated` error via the cursor helpers.
    #[test]
    fn decode_vector_summary_truncated_errors() {
        // Claims dim = 4 (LE u32) but supplies no centroid bytes.
        let bytes = 4u32.to_le_bytes().to_vec();
        let err = decode_vector_summary(&bytes).expect_err("truncated");
        assert!(matches!(err, DecodeError::Truncated { .. }), "got {err:?}");
    }

    /// A map whose key bytes are not valid UTF-8 surfaces a decode error
    /// rather than panicking.
    #[test]
    fn decode_summary_maps_reject_non_utf8_keys() {
        // n_entries = 1, key_len = 1, key = 0xff (invalid UTF-8).
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&1u32.to_le_bytes());
        bytes.extend_from_slice(&1u32.to_le_bytes());
        bytes.push(0xff);
        let fts_err = decode_fts_summary_map(&bytes, None).expect_err("bad fts key");
        assert!(
            matches!(fts_err, DecodeError::ArrowIpc(_)),
            "got {fts_err:?}"
        );
        let vec_err = decode_vector_summary_map(&bytes, None).expect_err("bad vec key");
        assert!(
            matches!(vec_err, DecodeError::ArrowIpc(_)),
            "got {vec_err:?}"
        );
    }

    /// An inverted term range (`min_term > max_term`) is corrupt input and
    /// must surface `InvalidTermRange`, not deserialize into a `Some` that
    /// would break prefix-overlap pruning. `min_term = "abc", max_term = ""`
    /// is such a pair (`"" < "abc"`).
    #[test]
    fn decode_fts_summary_inverted_term_range_errors() {
        let inverted = fts_summary_bytes(0, b"abc", b"");
        let err = decode_fts_summary(&inverted).expect_err("min > max");
        assert!(matches!(err, DecodeError::InvalidTermRange), "got {err:?}");
    }

    /// The legal term-range encodings decode as expected: both bounds empty
    /// ⇒ `None`; both present ⇒ `Some`; and an **empty min** with a present
    /// max is valid (the empty string is lex-smallest, so `min ≤ max`).
    #[test]
    fn decode_fts_summary_legal_term_ranges() {
        let none = decode_fts_summary(&fts_summary_bytes(0, b"", b"")).expect("both empty");
        assert_eq!(none.term_range, None);

        let some = decode_fts_summary(&fts_summary_bytes(3, b"alpha", b"omega")).expect("both set");
        assert_eq!(
            some.term_range,
            Some((b"alpha".to_vec(), b"omega".to_vec()))
        );

        // Empty min, present max: a valid ordered range, not an error.
        let empty_min = decode_fts_summary(&fts_summary_bytes(1, b"", b"xyz")).expect("empty min");
        assert_eq!(empty_min.term_range, Some((b"".to_vec(), b"xyz".to_vec())));
    }

    /// An empty map round-trips: both decoders read `n_entries = 0` and
    /// return an empty `HashMap`.
    #[test]
    fn decode_summary_maps_empty() {
        let zero = 0u32.to_le_bytes().to_vec();
        let fts: HashMap<_, _> = decode_fts_summary_map(&zero, None).expect("empty fts");
        assert!(fts.is_empty());
        let vec: HashMap<_, _> = decode_vector_summary_map(&zero, None).expect("empty vec");
        assert!(vec.is_empty());
    }

    /// The cursor helpers report `Truncated` (with the field name) when
    /// the buffer is shorter than the requested read.
    #[test]
    fn cursor_helpers_truncate() {
        let mut c = Cursor::new(&[0u8, 1][..]);
        let err = read_u32(&mut c, "header").expect_err("only 2 bytes");
        assert!(
            matches!(err, DecodeError::Truncated { what: "header", .. }),
            "got {err:?}"
        );
        let mut c = Cursor::new(&[0u8, 1, 2][..]);
        let err = read_n(&mut c, 8, "body").expect_err("only 3 bytes");
        assert!(
            matches!(
                err,
                DecodeError::Truncated {
                    what: "body",
                    needed: 8,
                    had: 3
                }
            ),
            "got {err:?}"
        );
    }

    /// A scalar-stats stream carrying more than one batch is rejected with
    /// the dedicated `UnexpectedBatchCount` error (the decode_scalar_stats
    /// multi-batch guard).
    #[test]
    fn decode_scalar_stats_rejects_multi_batch() {
        let schema = Arc::new(Schema::new(vec![Field::new(
            "c__min",
            DataType::Int64,
            true,
        )]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Int64Array::from(vec![1])) as ArrayRef],
        )
        .expect("batch");
        let mut out = Vec::new();
        {
            let mut w = StreamWriter::try_new(&mut out, &schema).expect("ipc init");
            w.write(&batch).expect("write 1");
            w.write(&batch).expect("write 2");
            w.finish().expect("finish");
        }
        let err = decode_scalar_stats(&out, None).expect_err("two batches");
        assert!(
            matches!(err, DecodeError::UnexpectedBatchCount(2)),
            "got {err:?}"
        );
    }

    /// A `__hll` column typed as something other than Binary is rejected
    /// (the hll-column type check), mirroring the `__nulls` type guard.
    #[test]
    fn decode_scalar_stats_wrong_hll_type_errors() {
        let bytes = ipc_batch(
            vec![Field::new("c__hll", DataType::Int64, true)],
            vec![Arc::new(Int64Array::from(vec![1])) as ArrayRef],
        );
        let err = decode_scalar_stats(&bytes, None).expect_err("bad hll type");
        assert!(matches!(err, DecodeError::ArrowIpc(_)), "got {err:?}");
    }

    /// An optional stat field (`__sum`/`__nulls`/`__hll`) whose base column
    /// has no `__min`/`__max` pair is rejected, not silently dropped — a
    /// stray optional signals corrupted manifest data.
    #[test]
    fn decode_scalar_stats_rejects_orphan_optional_stat() {
        let bytes = ipc_batch(
            vec![
                Field::new("a__min", DataType::Int64, true),
                Field::new("a__max", DataType::Int64, true),
                // `b__sum` has no b__min / b__max — orphaned.
                Field::new("b__sum", DataType::Int64, true),
            ],
            vec![
                Arc::new(Int64Array::from(vec![1])) as ArrayRef,
                Arc::new(Int64Array::from(vec![2])) as ArrayRef,
                Arc::new(Int64Array::from(vec![3])) as ArrayRef,
            ],
        );
        let err = decode_scalar_stats(&bytes, None).expect_err("orphan __sum");
        assert!(matches!(err, DecodeError::ArrowIpc(_)), "got {err:?}");
    }

    /// Equal min/max field counts but mismatched base names: a `__min` for
    /// one column and a `__max` for another. The count check passes, so the
    /// per-column assembly surfaces the "has __min but no __max" error.
    #[test]
    fn decode_scalar_stats_mismatched_min_max_bases_errors() {
        let bytes = ipc_batch(
            vec![
                Field::new("a__min", DataType::Int64, true),
                Field::new("b__max", DataType::Int64, true),
            ],
            vec![
                Arc::new(Int64Array::from(vec![1])) as ArrayRef,
                Arc::new(Int64Array::from(vec![2])) as ArrayRef,
            ],
        );
        let err = decode_scalar_stats(&bytes, None).expect_err("mismatched bases");
        assert!(matches!(err, DecodeError::ArrowIpc(_)), "got {err:?}");
    }
}

#[cfg(test)]
mod vector_summary_tests {
    use super::{SummaryWireMode, decode_vector_summary, encode_vector_summary};
    use crate::supertable::manifest::{CellVectorSummary, ClusterCentroids, VectorSummary};

    #[test]
    fn round_trips_with_cluster_centroids() {
        // 3 clusters × dim 4, distinct per-cluster value ranges so the
        // per-cluster Sq8 calibration is exercised (incl. a count-0
        // cluster).
        let (n_cent, dim) = (3u32, 4u32);
        let centroids: Vec<f32> = vec![
            0.0, 1.0, 2.0, 3.0, // cluster 0
            -5.0, -2.5, 0.0, 2.5, // cluster 1
            10.0, 10.5, 11.0, 11.5, // cluster 2
        ];
        let counts = vec![100u32, 0, 42];
        let clusters = ClusterCentroids::from_fp32(n_cent, dim, &centroids, counts.clone());
        let s = VectorSummary {
            centroid: vec![1.0, 2.0, 3.0, 4.0],
            cells: vec![CellVectorSummary {
                cell_id: Some(7),
                clusters,
            }],
        };

        let got = decode_vector_summary(&encode_vector_summary(&s, SummaryWireMode::Full))
            .expect("decode");
        assert_eq!(got.centroid, s.centroid);
        assert_eq!(got.cells[0].cell_id, Some(7));
        assert_eq!(got.cells[0].clusters.n_cent, n_cent);
        assert_eq!(got.cells[0].clusters.dim, dim);
        assert_eq!(got.cells[0].clusters.counts, counts);
        assert_eq!(
            got.cells[0].clusters.centroids,
            s.cells[0].clusters.centroids
        );

        // fp32 storage is lossless: decode returns the input centroids verbatim.
        let roundtrip = got.cells[0].clusters.to_fp32();
        assert_eq!(roundtrip, centroids);
    }

    #[test]
    fn round_trips_with_empty_clusters() {
        let s = VectorSummary {
            centroid: vec![0.5, -0.5],
            cells: Vec::new(),
        };
        let got = decode_vector_summary(&encode_vector_summary(&s, SummaryWireMode::Full))
            .expect("decode");
        assert_eq!(got.centroid, s.centroid);
        assert!(got.cells.is_empty());
    }

    /// A stripped summary (read-only consumer memory mode) must never be
    /// re-serialized — silently persisting empty centroids would corrupt
    /// the slow-state blob / manifest part for every future open.
    #[test]
    #[should_panic(expected = "stripped summary")]
    fn encode_stripped_summary_panics() {
        use crate::superfile::vector::{quant::BitQuantizer, rotation::RandomRotation};

        const DIM: usize = 16;
        const ROT_SEED: u64 = 7;
        let mut flat = vec![0.0f32; DIM];
        flat[0] = 1.0;
        let mut clusters = ClusterCentroids::from_fp32(1, DIM as u32, &flat, vec![1]);
        clusters.strip_centroids_after_slab(
            &RandomRotation::new(DIM, ROT_SEED),
            &BitQuantizer::new(DIM),
            ROT_SEED,
        );
        let _ = super::encode_cluster_centroids(&clusters);
    }

    /// Same guard on the summary-wire path (the encoder a real part /
    /// slow-blob write goes through): a stripped instance carries a slab
    /// but no fp32, and must fail loudly rather than serialize short.
    #[test]
    #[should_panic(expected = "stripped summary")]
    fn encode_vector_summary_on_stripped_panics() {
        use crate::superfile::vector::{quant::BitQuantizer, rotation::RandomRotation};

        const DIM: usize = 16;
        const ROT_SEED: u64 = 7;
        let mut flat = vec![0.0f32; DIM];
        flat[0] = 1.0;
        let mut clusters = ClusterCentroids::from_fp32(1, DIM as u32, &flat, vec![1]);
        clusters.strip_centroids_after_slab(
            &RandomRotation::new(DIM, ROT_SEED),
            &BitQuantizer::new(DIM),
            ROT_SEED,
        );
        let s = VectorSummary {
            centroid: vec![0.0; DIM],
            cells: vec![CellVectorSummary {
                cell_id: Some(1),
                clusters,
            }],
        };
        let _ = encode_vector_summary(&s, SummaryWireMode::Full);
    }

    /// One wire home per byte: the FULL form carries fp32 only (no slab —
    /// hydration prewarm rebuilds writer-side slabs), the ROUTING form
    /// carries the slab only, and a write-time slab round-trips bit-exact
    /// through the routing wire.
    #[test]
    fn round_trips_admit_slab_alongside_centroids() {
        use crate::superfile::vector::{quant::BitQuantizer, rotation::RandomRotation};

        const DIM: usize = 32;
        const ROT_SEED: u64 = 7;
        let n_cent = 3u32;
        let mut centroids = vec![0.0f32; 3 * DIM];
        centroids[0] = 1.0;
        centroids[DIM + 4] = 1.0;
        centroids[2 * DIM + 9] = -1.0;
        let counts = vec![5u32, 0, 7];
        let clusters = ClusterCentroids::from_fp32(n_cent, DIM as u32, &centroids, counts.clone());
        clusters.prewarm_admit_codes(
            &RandomRotation::new(DIM, ROT_SEED),
            &BitQuantizer::new(DIM),
            ROT_SEED,
        );
        let expected_slab = clusters
            .admit_codes_built()
            .expect("slab built at write time")
            .clone();
        let s = VectorSummary {
            centroid: vec![0.25; DIM],
            cells: vec![CellVectorSummary {
                cell_id: Some(3),
                clusters,
            }],
        };

        let got = decode_vector_summary(&encode_vector_summary(&s, SummaryWireMode::Full))
            .expect("decode");
        let decoded = &got.cells[0].clusters;
        assert_eq!(decoded.centroids, centroids, "fp32 must survive");
        assert_eq!(decoded.counts, counts);
        assert!(
            decoded.admit_codes_built().is_none(),
            "the FULL wire form must not carry a slab — its only wire home is the routing form"
        );

        let routing =
            decode_vector_summary(&encode_vector_summary(&s, SummaryWireMode::RoutingOnly))
                .expect("decode routing");
        let routing_decoded = &routing.cells[0].clusters;
        assert!(
            !routing_decoded.vectors_resident(),
            "routing form sheds fp32"
        );
        assert_eq!(
            *routing_decoded
                .admit_codes_built()
                .expect("routing decode must seed the admit slab"),
            expected_slab,
            "persisted slab must round-trip bit-exact through the routing wire"
        );
    }

    /// Routing-only wire form: no fp32 on the wire; decode lands in the
    /// stripped shape with counts and the slab intact — the same state a
    /// hydration-time strip produces, so the query path needs no cases.
    #[test]
    fn routing_only_round_trips_stripped_with_slab() {
        use crate::superfile::vector::{quant::BitQuantizer, rotation::RandomRotation};

        const DIM: usize = 32;
        const ROT_SEED: u64 = 7;
        let n_cent = 3u32;
        let mut centroids = vec![0.0f32; 3 * DIM];
        centroids[1] = 1.0;
        centroids[DIM + 5] = -1.0;
        centroids[2 * DIM + 8] = 1.0;
        let counts = vec![4u32, 9, 0];
        let clusters = ClusterCentroids::from_fp32(n_cent, DIM as u32, &centroids, counts.clone());
        clusters.prewarm_admit_codes(
            &RandomRotation::new(DIM, ROT_SEED),
            &BitQuantizer::new(DIM),
            ROT_SEED,
        );
        let expected_slab = clusters.admit_codes_built().expect("slab").clone();
        let s = VectorSummary {
            centroid: vec![0.5; DIM],
            cells: vec![CellVectorSummary {
                cell_id: Some(11),
                clusters,
            }],
        };

        let full = encode_vector_summary(&s, SummaryWireMode::Full);
        let routing = encode_vector_summary(&s, SummaryWireMode::RoutingOnly);
        assert!(
            routing.len() < full.len() - n_cent as usize * DIM * 4 / 2,
            "routing form must shed the fp32 payload ({} vs {} bytes)",
            routing.len(),
            full.len()
        );

        let got = decode_vector_summary(&routing).expect("decode routing");
        let decoded = &got.cells[0].clusters;
        assert_eq!(got.centroid, s.centroid, "summary centroid survives");
        assert_eq!(decoded.n_cent, n_cent);
        assert_eq!(decoded.dim, DIM as u32);
        assert_eq!(decoded.counts, counts);
        assert_eq!(decoded.rows(), 13, "row total is the sum of counts");
        assert!(
            !decoded.vectors_resident(),
            "routing decode must land in the stripped shape"
        );
        assert_eq!(
            *decoded.admit_codes_built().expect("slab seeded"),
            expected_slab,
            "slab must round-trip bit-exact through the routing form"
        );
    }

    /// A cell without a built slab can't be written routing-only; the
    /// encoder falls back to the full form so the artifact stays decodable.
    #[test]
    fn routing_only_falls_back_to_full_without_slab() {
        let (n_cent, dim) = (2u32, 4u32);
        let centroids = vec![0.25f32; 8];
        let counts = vec![3u32, 1];
        let clusters = ClusterCentroids::from_fp32(n_cent, dim, &centroids, counts.clone());
        let s = VectorSummary {
            centroid: vec![0.0; 4],
            cells: vec![CellVectorSummary {
                cell_id: None,
                clusters,
            }],
        };
        let routing = encode_vector_summary(&s, SummaryWireMode::RoutingOnly);
        let got = decode_vector_summary(&routing).expect("decode fallback");
        assert_eq!(
            got.cells[0].clusters.centroids, centroids,
            "fallback must carry the fp32 payload"
        );
    }
}
