// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! Top-level superfile builder.
//!
//! **Naming convention.** `SuperfileBuilder` is a single-shot
//! factory — `new → add_batch×N → finish(self) → Vec<u8>`,
//! consumes self, produces one immutable artifact. Contrast
//! [`crate::supertable::SupertableWriter`], which is a long-lived
//! append handle (`append×N → commit`, repeated). The supertable
//! writer internally constructs many superfile builders, one per
//! shard per commit.
//!
//! `SuperfileBuilder` accepts user rows (Arrow batches + per-column
//! vector slices), routes FTS-text columns into a unified `FtsBuilder`,
//! routes vectors into a unified `VectorBuilder`, accumulates the
//! Parquet-bound rows, and on `finish()` produces a single byte buffer
//! that is a valid Parquet file with embedded BM25 + vector blobs
//! between the last row group and a rewritten footer carrying `inf.*`
//! KV metadata pointers.
//!
//! ## Row storage: `Vec<RecordBatch>`
//!
//! Accumulated rows are held as `Vec<RecordBatch>` rather than as
//! per-column Arrow `ArrayBuilder`s. Why:
//!
//!   1. The natural calling pattern at scale is "I already have a
//!      `RecordBatch`" — readers materialize batches, ETL pipelines
//!      build them. Accepting batches end-to-end avoids forcing
//!      callers to decompose into per-column scalars.
//!   2. `add_batch` becomes a zero-copy push: Arrow column buffers
//!      are reference-counted, so we `Arc::clone` the columns
//!      instead of memcpy-ing into builders. O(num_columns) atomic
//!      increments per batch, independent of row count or column
//!      width.
//!   3. Per-column `Box<dyn ArrayBuilder>` would require a typed
//!      downcast per cell on append — a `DataType` match statement
//!      we'd have to maintain as Arrow grows types (decimals,
//!      dictionaries, lists, structs, …).
//!   4. `ArrowWriter::write` takes `RecordBatch` directly, so
//!      `finish()` just iterates and forwards — no intermediate
//!      "drain builders into one big RecordBatch" step.
//!
//! Tradeoff: we hold strong `Arc` references to the caller's column
//! buffers until `finish()`. Callers who hand us a batch can't drop
//! it to reclaim memory mid-build; they share the buffer with us
//! until the build completes. For batch-ETL this is invisible (the
//! caller hands off and forgets); for streaming-with-backpressure it
//! could matter. There is no `add_row(scalars, vectors)` API today
//! — row-at-a-time callers must construct 1-row `RecordBatch`es
//! themselves. A typed `add_row(&[ScalarValue], ...)` helper can be
//! added later if profiling shows row-at-a-time callers need it.
//!
//! ## Tokenizer scope: per-column
//!
//! Each `FtsConfig` in `BuilderOptions::fts_columns` names its column's
//! stopword set and stemmer. The builder turns that into the column's
//! analysis chain — the Unicode-aware `StandardTokenizer` plus those
//! filters — and registers it with `register_column_with_tokenizer`;
//! `FtsBuilder` keeps one tokenizer per column and dispatches per
//! (column, doc) at `add_doc` time.
//!
//! The `inf.fts.columns` JSON persists each column's filters, so a
//! column is re-tokenized at rebuild / compaction with the analysis it
//! was indexed with. Further analyzers implement the `Tokenizer` trait
//! and need no change to this plumbing.

use std::{
    collections::{BTreeSet, HashMap, HashSet},
    fmt, fs,
    io::{self, BufReader, BufWriter, Cursor, Error, Read, Seek, SeekFrom, Write},
    iter,
    ops::Range,
    path::{Path, PathBuf},
    str::from_utf8,
    sync::{Arc, Condvar, Mutex, PoisonError, atomic::Ordering, mpsc::sync_channel},
    thread,
    time::{Duration, Instant},
};

use arrow::buffer::NullBuffer;
use arrow_array::{
    Array, ArrayRef, BooleanArray, Decimal128Array, LargeStringArray, RecordBatch,
    RecordBatchOptions, RecordBatchReader, new_null_array,
};
use arrow_schema::{ArrowError, DataType, Field, Schema, SchemaRef};
use parquet::{
    arrow::{
        ProjectionMask,
        arrow_reader::{ArrowReaderMetadata, ArrowReaderOptions, ParquetRecordBatchReaderBuilder},
    },
    basic::{Compression, Type as PhysicalType, ZstdLevel},
    errors::ParquetError,
    file::{metadata::ParquetMetaData, reader::ChunkReader},
};
use rayon::{join, prelude::*};
use roaring::RoaringBitmap;
use rustc_hash::FxHashMap;
use tempfile::NamedTempFile;
use tracing::{Span, info, warn};

pub use crate::superfile::vector::builder::VectorConfig;
use crate::{
    config::{global, scratch_root},
    memory::{Charge, ConnectionMemoryBudget},
    superfile::{
        BuildError, FtsError, ReadError, SuperfileReader,
        format::{
            self,
            footer::{
                BodyPlan, EncodedBody, HELD_GROUP_BYTES, ParquetLayout, PassBodyEncoder,
                PassWriter, PlannedBodyEncoder, RangeStream, decoded_bytes,
                encode_parquet_body_planned, extract_kv_map, footer_range, splice_carried_body_to,
                splice_index_streams_to,
            },
            kv,
            vec::STABLE_ID_BYTES,
        },
        fts::{
            analysis::{
                Analyzer, Stemmer, Stopwords, UNKNOWN_ANALYSIS_REVISION, chain_name,
                chain_revision, chain_tokenizer,
            },
            bm25,
            builder::{FrozenLanes, FtsBuilder, LaneView, TermHeadSink},
            json_path::JsonPathTokenizer,
            list_terms::{each_list_element, is_string_list, list_index_refusal},
            reader::{ColumnLengthStats, ColumnMeta, FtsReader},
            reorder::{
                BisectParams, ForwardIndex, as_atomic, bisect_order_reported, orient_shorter_first,
            },
            sorted_merge::SortedInput,
        },
        id_space::{FtsDocId, RowId},
        ids::{self, PackedIdEncoder, PackedIdOutput},
        json_paths::{self, JsonPathsColumn, PathsRegion},
        range::{self, KeyKind, RangeColumnSpec},
        reader::{KeptRead, KeptRows, interleave_rows},
        stats::SuperfileStats,
        vector::{
            builder::{
                MultiCellSubsectionSource, VectorBuilder,
                build_merged_subsection_from_spilled_materialized, finish_merged_cells_to,
                finish_multi_cell_blob_to,
            },
            cell_posting::{CellPostingBuilder, MaterializedIvfRow},
            distance::Metric,
            ivf_merge::{
                MergedIvfSubsection, Sq8IvfMergeInput, effective_fine_n_cent,
                merge_sq8_ivf_subsections, merge_sq8_ivf_subsections_from_parsed,
                splice_compatible, splice_shared_clusters, stable_ids_in_merged_local_order,
            },
            layout::VectorLayout,
            quant::BitQuantizer,
            reader::{ColumnReader, VectorReader},
            rerank_codec::RerankCodec,
            spill::MaterializedRowSpillWriter,
        },
    },
    supertable::{
        reader_cache::disk::mmap_temp_file_bytes,
        schema::{FieldId, field_id_of, map::FileSchemaMap, with_field_id},
    },
    utils::{
        names::{first_positions, positions_by_name},
        nulls::{null_row_bytes, share_null_columns},
        terms::validate_column_name,
        trace::{detail_span, record},
    },
};

/// Rows of a cell decoded at once while it is read to be reclustered.
const RECLUSTER_PIECE_ROWS: usize = 16_384;

/// Live rows of the cells one merge works on at once. A cell holds memory for
/// each of its rows while it merges, so this bounds what the group holds.
pub(crate) const PARALLEL_MERGE_MAX_ROWS: usize = 16_000_000;

/// Merges below this many surviving documents keep arrival order: a
/// corpus this small has short gaps already and nothing to regroup.
pub(crate) const REORDER_MIN_DOCS: usize = 4_096;

/// Batches a merge decodes ahead of the one it is encoding: enough to keep
/// decoding through a row group's encode, which takes many batches at once.
const DECODED_BATCHES_AHEAD: usize = 64;

/// What the batches a merge has decoded and not yet encoded may decode to,
/// measured: the decoder waits while the batches in flight hold this much,
/// so a wide or long-valued table's merge keeps a few of its batches ahead
/// rather than [`DECODED_BATCHES_AHEAD`].
pub(crate) const DECODED_AHEAD_BYTES: u64 = 64 * 1024 * 1024;

/// What one decoded batch of a merge input aims to decode to. A batch is
/// cut by rows before it is decoded, so the rows are chosen from what the
/// input's footer says a row decodes to ([`DecodeWindow::batch_rows`]): a row
/// a few hundred kilobytes long decoded [`READ_BATCH_ROWS`] at a time
/// would make every batch hundreds of megabytes.
pub(crate) const DECODE_BATCH_BYTES: u64 = 16 * 1024 * 1024;

/// Rows in a batch of ids alone: sixteen bytes each, so a large batch is
/// still a small one.
const ID_READ_BATCH_ROWS: usize = 65_536;

/// Most rows in a batch a superfile's rows are read back in: the Parquet
/// reader's default batch size.
const READ_BATCH_ROWS: u64 = 1024;

/// The bounds on what a merge holds: [`DECODE_BATCH_BYTES`],
/// [`DECODED_AHEAD_BYTES`], [`HELD_GROUP_BYTES`] and [`PASS_FIELDS`], read
/// once when the merge starts, so a test can narrow them for a merge it can
/// afford to build.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct DecodeWindow {
    /// What one decoded batch aims to decode to.
    pub(crate) batch_bytes: u64,
    /// What the batches decoded and not yet encoded may decode to.
    pub(crate) ahead_bytes: u64,
    /// What the rows the body encoder holds may decode to.
    pub(crate) held_group_bytes: usize,
    /// Most top-level fields written at once: [`PASS_FIELDS`].
    pub(crate) pass_fields: usize,
}

impl DecodeWindow {
    /// The bounds a merge started now runs under.
    pub(crate) fn current() -> Self {
        #[cfg(test)]
        if let Some(window) = tests::decode_window_override() {
            return window;
        }
        Self {
            batch_bytes: DECODE_BATCH_BYTES,
            ahead_bytes: DECODED_AHEAD_BYTES,
            held_group_bytes: HELD_GROUP_BYTES,
            pass_fields: PASS_FIELDS,
        }
    }

    /// Rows to decode a file's rows in, for a merge whose output has
    /// `schema`. Only the file's columns `columns` are read (all when
    /// `None`), and `values` is the file's [`value_bytes_per_row`].
    ///
    /// As many rows as [`Self::batch_bytes`] holds at what a row decodes to
    /// ([`decoded_row_bytes`]), at most [`READ_BATCH_ROWS`] and at least one.
    fn batch_rows(
        &self,
        values: &HashMap<String, u64>,
        schema: &Schema,
        columns: Option<&HashSet<&str>>,
    ) -> usize {
        self.rows_of(decoded_row_bytes(values, schema, columns))
    }

    /// Rows of `row_bytes` each to decode at once: as many as
    /// [`Self::batch_bytes`] holds, at most [`READ_BATCH_ROWS`] and at
    /// least one.
    fn rows_of(&self, row_bytes: u64) -> usize {
        let rows = (self.batch_bytes / row_bytes.max(1)).clamp(1, READ_BATCH_ROWS);
        usize::try_from(rows).unwrap_or(1)
    }
}

/// What one row of each top-level column of the file `metadata` describes
/// holds in variable-length values, at the most over its row groups.
///
/// Two kinds of value count. String and binary values count as the footer
/// records them, unencoded, so a column stored as a dictionary counts what
/// it decodes to, not the few bits a row it stores; a file written without
/// that record counts the chunk's uncompressed bytes. The fixed-width
/// values of a nested column count too, since the schema does not give how
/// many a row holds.
///
/// It is the most a row group's rows hold, not the file's average, so a
/// run of large rows in one row group is not averaged away over the rest.
pub(crate) fn value_bytes_per_row(metadata: &ParquetMetaData) -> HashMap<String, u64> {
    let mut most: HashMap<String, u64> = HashMap::new();
    for row_group in metadata.row_groups() {
        let rows = u64::try_from(row_group.num_rows()).unwrap_or(0).max(1);
        let mut group: HashMap<&str, u64> = HashMap::new();
        for chunk in row_group.columns() {
            let parts = chunk.column_path().parts();
            let Some(root) = parts.first() else {
                continue;
            };
            let bytes = match chunk.column_type() {
                PhysicalType::BYTE_ARRAY => chunk
                    .unencoded_byte_array_data_bytes()
                    .unwrap_or_else(|| chunk.uncompressed_size()),
                _ if parts.len() > 1 => chunk.uncompressed_size(),
                _ => 0,
            };
            *group.entry(root.as_str()).or_default() += u64::try_from(bytes).unwrap_or(0);
        }
        for (root, bytes) in group {
            let per_row = bytes.div_ceil(rows);
            let entry = most.entry(root.to_string()).or_default();
            *entry = (*entry).max(per_row);
        }
    }
    most
}

/// About what one row of a file decodes to in a merge whose output has
/// `schema`, read with the file's columns `columns` (all when `None`):
/// [`null_row_bytes`], what any row costs however few columns it fills,
/// plus those columns' `values` ([`value_bytes_per_row`]).
pub(crate) fn decoded_row_bytes(
    values: &HashMap<String, u64>,
    schema: &Schema,
    columns: Option<&HashSet<&str>>,
) -> u64 {
    let values: u64 = values
        .iter()
        .filter(|(root, _)| columns.is_none_or(|columns| columns.contains(root.as_str())))
        .map(|(_, bytes)| bytes)
        .sum();
    null_row_bytes(schema).saturating_add(values)
}

/// The decoded bytes a merge's batches hold between being decoded and
/// being encoded, and the wait that keeps them under a bound.
///
/// The decoder takes a batch's bytes before handing it over and the encoder
/// gives them back once it has written the batch; the decoder waits while
/// taking them would pass the bound, unless nothing is in flight, so one
/// batch larger than the bound still passes. Closed once the encoder stops,
/// so a decoder waiting on bytes that will never come back returns.
struct DecodedBytes {
    state: Mutex<DecodedBytesState>,
    changed: Condvar,
    limit: u64,
}

#[derive(Default)]
struct DecodedBytesState {
    in_flight: u64,
    /// The most `in_flight` has reached, charged to the merge's budget: a
    /// high-water, so the charge does not move down and up with each batch.
    held: Charge,
    closed: bool,
    /// The takers parked on the bound, so a test can tell one is waiting.
    #[cfg(test)]
    waiting: usize,
}

impl DecodedBytes {
    /// A bound of `limit`, charging what is in flight to `budget`.
    fn new(limit: u64, budget: Option<&Arc<ConnectionMemoryBudget>>) -> Self {
        Self {
            state: Mutex::new(DecodedBytesState {
                held: Charge::on(budget),
                ..DecodedBytesState::default()
            }),
            changed: Condvar::new(),
            limit,
        }
    }

    /// Take `bytes` for a decoded batch, waiting while the batches in flight
    /// hold too much. False once closed: nobody will encode the batch.
    fn take(&self, bytes: u64) -> bool {
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        while !state.closed
            && state.in_flight > 0
            && state.in_flight.saturating_add(bytes) > self.limit
        {
            #[cfg(test)]
            {
                state.waiting += 1;
            }
            state = self
                .changed
                .wait(state)
                .unwrap_or_else(PoisonError::into_inner);
            #[cfg(test)]
            {
                state.waiting -= 1;
            }
        }
        if state.closed {
            return false;
        }
        state.in_flight = state.in_flight.saturating_add(bytes);
        state.charge();
        true
    }

    /// Give back `bytes` of a batch that has been encoded. The charge, a
    /// high-water, stays.
    fn give_back(&self, bytes: u64) {
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        state.in_flight = state.in_flight.saturating_sub(bytes);
        self.changed.notify_all();
    }

    /// Stop handing out bytes: the encoder takes no more batches.
    fn close(&self) {
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        state.closed = true;
        self.changed.notify_all();
    }

    /// Wait until a taker is parked on the bound.
    #[cfg(test)]
    fn await_waiter(&self) {
        let deadline = Instant::now() + Duration::from_secs(60);
        while self
            .state
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .waiting
            == 0
        {
            assert!(Instant::now() < deadline, "no taker waited on the bound");
            thread::yield_now();
        }
    }
}

impl DecodedBytesState {
    /// Charge what is in flight now, if more than ever before.
    fn charge(&mut self) {
        self.held
            .at_least(usize::try_from(self.in_flight).unwrap_or(usize::MAX));
    }
}

/// A decoded batch on its way from a merge's decoder to its encoder: the
/// rows, their stats, and what they decode to, by
/// [`decoded_bytes`].
type DecodedBatch = Result<(RecordBatch, SuperfileStats, u64), BuildError>;

/// Closes [`DecodedBytes`] as the encode ends, however it ends.
struct CloseOnDrop<'a>(&'a DecodedBytes);

impl Drop for CloseOnDrop<'_> {
    fn drop(&mut self) {
        self.0.close();
    }
}

/// Run `decode` on a thread of its own and hand each batch it yields, with
/// its `stats_of` and how long this thread waited for it, to `consume` on
/// this one, in the order decoded. The decoder computes the stats beside
/// the decode and runs ahead of `consume` while the batches it has handed
/// over and `consume` has not finished hold less than `ahead_bytes`
/// decoded ([`DecodedBytes`]), and at most [`DECODED_BATCHES_AHEAD`] of
/// them. The first error, the decoder's or `consume`'s, ends both.
fn decode_alongside<I>(
    ahead_bytes: u64,
    budget: Option<&Arc<ConnectionMemoryBudget>>,
    decode: impl FnOnce() -> Result<I, BuildError> + Send,
    stats_of: impl Fn(&RecordBatch) -> Result<SuperfileStats, BuildError> + Send,
    mut consume: impl FnMut(RecordBatch, SuperfileStats, Duration) -> Result<(), BuildError>,
) -> Result<(), BuildError>
where
    I: Iterator<Item = Result<RecordBatch, BuildError>>,
{
    let in_flight = DecodedBytes::new(ahead_bytes, budget);
    let (sender, decoded) = sync_channel::<DecodedBatch>(DECODED_BATCHES_AHEAD);
    thread::scope(|scope| -> Result<(), BuildError> {
        // Owned here, so a consume that fails drops them on the way out:
        // the decoder's next send fails, and a decoder waiting for bytes to
        // come back is woken, instead of the scope waiting on a decoder
        // that never returns.
        let decoded = decoded;
        let _close = CloseOnDrop(&in_flight);
        let in_flight = &in_flight;
        scope.spawn(move || {
            let batches = match decode() {
                Ok(batches) => batches,
                Err(e) => {
                    let _ = sender.send(Err(e));
                    return;
                }
            };
            for batch in batches {
                let decoded = batch.and_then(|batch| {
                    let stats = stats_of(&batch)?;
                    let bytes = decoded_bytes(&batch) as u64;
                    Ok((batch, stats, bytes))
                });
                if let Ok((_, _, bytes)) = &decoded
                    && !in_flight.take(*bytes)
                {
                    return;
                }
                let failed = decoded.is_err();
                // The receiver is gone once the merge has failed.
                if sender.send(decoded).is_err() || failed {
                    return;
                }
            }
        });
        loop {
            let start = Instant::now();
            let Ok(next) = decoded.recv() else {
                break;
            };
            let (batch, stats, bytes) = next?;
            consume(batch, stats, start.elapsed())?;
            in_flight.give_back(bytes);
        }
        Ok(())
    })
}

/// Most top-level fields a merge writes at once. A merge of a table no
/// wider streams whole rows through its body encoder, which opens a writer
/// for every column of a row group too large to hold: at most this many.
/// A wider one writes each row group a run of this many fields at a time
/// ([`PassBodyEncoder`]), reading only those columns of its inputs, so its
/// writers are this many whatever the table's width. A writer keeps up to
/// a page of values, a dictionary of up to a page and a codec's contexts,
/// a few megabytes at the most.
pub(crate) const PASS_FIELDS: usize = 64;

/// What a merge keeps for each column it is writing, beside the rows: the
/// column's writer, with up to a page of values, a dictionary of up to a
/// page and a codec's contexts, and its decoder in each input being read,
/// with a dictionary and a decompressed page. A page is a mebibyte by the
/// writer's default, so a few of them, rounded up.
pub(crate) const MERGE_COLUMN_BYTES: u64 = 4 * 1024 * 1024;

/// The most decoded rows a merge holds at once, by bytes: the batches
/// decoded and not yet encoded, the batch being decoded, and the rows its
/// body encoder holds to choose dictionaries and to encode a column at a
/// time. However many rows a merge has and however large they are, this
/// window is all of them that is decoded at a time, but for a single row
/// larger than it.
pub(crate) const MERGE_DECODED_WINDOW_BYTES: u64 =
    DECODED_AHEAD_BYTES + DECODE_BATCH_BYTES + HELD_GROUP_BYTES as u64;

/// What a merge writing its rows in an order of its own holds beside
/// [`MERGE_DECODED_WINDOW_BYTES`]. It reads a pass's input rows, up to a
/// held row group's bytes, before it orders them. In the first output row
/// group its body encoder holds as much again, the rows it chooses each
/// column's dictionary by.
pub(crate) const MERGE_GATHERED_READ_BYTES: u64 = HELD_GROUP_BYTES as u64;

/// Rows in a row group a superfile writes, unless its builder is told
/// otherwise.
pub(crate) const DEFAULT_ROW_GROUP_ROWS: usize = 65_536;

/// Bytes in a mebibyte, for the merge memory budget the config states in MiB.
const BYTES_PER_MIB: u64 = 1 << 20;

/// Share of a merge's memory budget the bisection's forward index may take.
///
/// Sized so a few-million-document merge holds all of itself at the width
/// below. A merge larger than that is reordered in runs the budget does hold,
/// rather than demanding memory without limit: the old fixed count asked for
/// four bytes a slot times sixteen times the document count with nothing to
/// stop it — about 134 GiB at two billion documents.
const REORDER_FORWARD_INDEX_BUDGET_SHARE: u64 = 10;

/// Slots per document the bisection is given.
///
/// A fixed width, because it is the width every measurement of this
/// reordering has been taken at, and nothing shows a wider one paying for
/// itself. Letting the budget set it instead makes the width grow as the
/// merge shrinks -- a hundred thousand documents would take 255 slots where
/// five million take 16 -- so the smallest and most frequent merges would do
/// the most work per document, which is backwards.
///
/// The budget still bounds the forward index. It bounds how many documents
/// are reordered together, which is [`ReorderPlan::chunk_docs`], rather than
/// how much of each one is read.
pub(crate) const REORDER_TERMS_PER_DOC: usize = 16;

/// Bytes the bisection's forward index may take.
///
/// Derived from the merge input cap: `merge_input_mb` is the cap the
/// compaction run was configured with, which is what a per-deployment
/// override sets; the global configuration's cap is the fallback for a merge
/// with no run behind it.
///
/// A merge large enough to be split at the real budget is far larger than a
/// test can build, so tests narrow this instead of the corpus.
fn reorder_budget_bytes(merge_input_mb: Option<u64>) -> u64 {
    #[cfg(test)]
    if let Some(bytes) = tests::reorder_budget_override() {
        return bytes;
    }
    merge_input_mb
        .unwrap_or(global().compaction.max_merge_input_mb)
        .saturating_mul(BYTES_PER_MIB)
        / REORDER_FORWARD_INDEX_BUDGET_SHARE
}

/// How a merge's documents are handed to the bisection.
struct ReorderPlan {
    /// Slots per document in the forward index.
    terms_per_doc: usize,
    /// Documents reordered together. Fewer than the merge holds means the
    /// merge is reordered in runs of this many, each independently.
    chunk_docs: usize,
}

/// Each output row's token count, summed over the full-text columns,
/// saturating at `u32::MAX`.
fn merged_row_lengths(
    readers: &[(Arc<SuperfileReader>, Option<Arc<RoaringBitmap>>)],
    rows_by_blob: &[Vec<Option<RowId>>],
    n_fts_columns: u32,
    n_out_docs: u32,
) -> Result<Vec<u32>, BuildError> {
    let mut lengths = vec![0u32; n_out_docs as usize];
    for ((reader, _), rows) in readers.iter().zip(rows_by_blob) {
        let fts = reader.fts().expect("checked by the caller");
        for col in 0..n_fts_columns {
            let dls = fts.read_doc_lengths(col).map_err(|e| {
                BuildError::Io(Error::other(format!(
                    "fts merge column {col}: read doc-lengths failed: {e}"
                )))
            })?;
            for (d, &len) in dls.iter().enumerate() {
                if let Some(row) = rows.get(d).copied().flatten() {
                    let total = &mut lengths[row.get() as usize];
                    *total = total.saturating_add(len);
                }
            }
        }
    }
    Ok(lengths)
}

/// How to reorder this merge, or `None` if there is nothing to group by.
///
/// The forward index has to fit the merge's memory budget, and that is a
/// bound on `documents * width`. Spending it on width makes the width shrink
/// as the merge grows -- and run out entirely a little past twenty million
/// documents, which gave up on exactly the merges where reordering pays most,
/// the long-lived packed bases with the longest posting lists and the most
/// gaps to shorten.
///
/// So the width is fixed and the document count gives way instead: a merge
/// too large to hold is reordered in runs of as many documents as the budget
/// does hold. Grouping is then confined to each run, which costs the gaps a
/// document could have closed against one far away in the merge, and keeps
/// the ones it closes nearby -- where a posting list's gaps are, and all a
/// block of postings can express anyway.
///
/// What a run costs to read depends on how the merge's inputs are shaped. An
/// input's rows land in one stretch of the output, so a run skips every input
/// it does not cover: a merge of many inputs each smaller than a run reads
/// its postings about once over all the runs. An input larger than a run is
/// read once per run it spans, so a merge of one large previous output and
/// many small files -- the shape a packed base is re-merged in -- reads that
/// output as many times as it spans runs. Ending runs on input boundaries
/// would avoid that; it is not done here, and the cost has not been measured
/// on that shape.
fn reorder_plan(
    n_docs: usize,
    eligible_postings: u64,
    budget_bytes: Option<u64>,
) -> Option<ReorderPlan> {
    // Nothing eligible means nothing to group by, whatever the budget allows.
    let carried = eligible_postings.div_ceil(n_docs.max(1) as u64) as usize;
    if carried == 0 {
        return None;
    }

    let budget_slots = reorder_budget_bytes(budget_bytes) / size_of::<u32>() as u64;
    let holds = |width: usize| (budget_slots / width as u64).max(1) as usize;

    // The full width, unless reserving slots the documents cannot fill is
    // what splits the merge. A narrower index reads a long document short,
    // and the mean is no guide to how long the longest are, so it is worth
    // that only when it buys something: keeping the whole merge in one run.
    let narrow = carried.min(REORDER_TERMS_PER_DOC);
    let terms_per_doc = match holds(REORDER_TERMS_PER_DOC) >= n_docs {
        true => REORDER_TERMS_PER_DOC,
        false if holds(narrow) >= n_docs => narrow,
        false => REORDER_TERMS_PER_DOC,
    };

    // Runs of an even size rather than full ones and a remainder. A merge a
    // few documents past what the budget holds would otherwise get a second
    // run of those few, and a run of 32 or fewer is below the size the
    // bisection splits at, so it would come back in arrival order.
    let runs = n_docs.div_ceil(holds(terms_per_doc));
    Some(ReorderPlan {
        terms_per_doc,
        chunk_docs: n_docs.div_ceil(runs.max(1)),
    })
}

/// Bytes a run's forward index takes, estimated before it is built from the terms it copies and
/// each doc's start. Its renumbering table is sized by term ids, known only once it is built.
fn forward_index_estimate(docs: &[&[u32]]) -> usize {
    forward_index_bytes(docs.iter().map(|doc| doc.len()).sum(), docs.len())
}

/// A forward index's terms and row starts: `postings` terms over `docs` rows, one start per row
/// and one past the last.
fn forward_index_bytes(postings: usize, docs: usize) -> usize {
    postings
        .saturating_add(docs)
        .saturating_add(1)
        .saturating_mul(size_of::<u32>())
}

/// A run's forward index over `docs`, with `held` charging `run_held` and the index: its
/// estimate while it is built, then at least what the built index holds.
fn charged_forward_index(docs: &[&[u32]], run_held: usize, held: &mut Charge) -> ForwardIndex {
    held.to(run_held + forward_index_estimate(docs));
    let fwd = ForwardIndex::from_docs(docs);
    held.at_least(run_held + fwd.bytes_with_renumbering());
    fwd
}

/// What a merge holds to place its rows in the output: each row's doc id there, each column's
/// doc lengths, and the charges for them.
struct ReorderMaps {
    /// Each row's doc id in the output, when the merge sets one.
    new_of_row: Option<Vec<u32>>,
    /// Each column's doc lengths, scattered into place when the merge sets doc ids.
    out_lengths: Vec<Vec<u32>>,
    /// The maps and the rows they map, given back where they are freed, before the finish.
    held: Charge,
    /// The order, which the blob keeps as its doc map through the finish.
    order_held: Charge,
}

/// The maps of a merge over `rows_of` that sets doc ids, given `Some` chosen `order` (itself
/// `None` for arrival order), or `None` for one that keeps them, charged to `budget`.
fn reorder_maps(
    order: Option<&Option<Vec<u32>>>,
    n_out_docs: u32,
    n_fts_columns: u32,
    rows_of: &[Vec<Option<RowId>>],
    budget: Option<&Arc<ConnectionMemoryBudget>>,
) -> ReorderMaps {
    // The inverse, which is what the per-input remap needs: the doc id a row is stored under.
    // Without a chosen order a row is stored under its own number.
    let new_of_row: Option<Vec<u32>> = order.map(|order| match order {
        Some(order) => {
            let mut inv = vec![0u32; order.len()];
            for (new_id, &row) in order.iter().enumerate() {
                inv[row as usize] = new_id as u32;
            }
            inv
        }
        None => (0..n_out_docs).collect(),
    });
    let order_held = Charge::of(budget, || {
        order.and_then(Option::as_ref).map_or(0, Vec::capacity) * size_of::<u32>()
    });
    // Doc lengths are scattered rather than appended when the order moves, so they are
    // collected per column and pushed once.
    let out_lengths: Vec<Vec<u32>> = match new_of_row.is_some() {
        true => (0..n_fts_columns)
            .map(|_| vec![0u32; n_out_docs as usize])
            .collect(),
        false => Vec::new(),
    };
    let held = Charge::of(budget, || {
        let lengths: usize = out_lengths.iter().map(Vec::capacity).sum();
        let rows: usize = rows_of.iter().map(Vec::capacity).sum();
        (new_of_row.as_ref().map_or(0, Vec::capacity) + lengths) * size_of::<u32>()
            + rows * size_of::<Option<RowId>>()
    });
    ReorderMaps {
        new_of_row,
        out_lengths,
        held,
        order_held,
    }
}

/// Charge the decoded rows of `batches` to a merge's `budget` while they are held.
fn charge_rows(budget: Option<&Arc<ConnectionMemoryBudget>>, batches: &[RecordBatch]) -> Charge {
    Charge::of(budget, || batches.iter().map(decoded_bytes).sum())
}

/// What the term picking knows about one output row: how many of its
/// slots hold a term, which of them holds the most common one, and that
/// term's document count. Kept beside each other so the test a posting
/// makes touches one place, not the slots and the count table too.
#[derive(Clone, Copy, Default)]
struct RowPick {
    filled: u8,
    worst: u8,
    worst_df: u32,
}

impl RowPick {
    /// Offer term `t`, carried by `term_df` documents, to this row, whose
    /// slots are `slots` and whose slots' document counts are `slot_dfs`.
    ///
    /// The row keeps the terms carried by the fewest documents, the first
    /// offered winning a tie. When a term displaces the most common one, the
    /// new most common is found among the counts kept beside the slots, which
    /// sit in one cache line, rather than by looking each slot's term up in
    /// the corpus-wide count table, a miss per slot.
    #[inline]
    fn offer(&mut self, slots: &mut [u32], slot_dfs: &mut [u32], t: u32, term_df: u32) {
        let used = self.filled as usize;
        if used < slots.len() {
            slots[used] = t;
            slot_dfs[used] = term_df;
            if used == 0 || term_df > self.worst_df {
                self.worst = used as u8;
                self.worst_df = term_df;
            }
            self.filled = (used + 1) as u8;
            return;
        }
        if term_df >= self.worst_df {
            return;
        }
        slots[self.worst as usize] = t;
        slot_dfs[self.worst as usize] = term_df;
        // The worst moved; find it again over the fixed, small slot count.
        let (mut w, mut w_df) = (0usize, slot_dfs[0]);
        for (i, &d) in slot_dfs.iter().enumerate().skip(1) {
            if d > w_df {
                (w, w_df) = (i, d);
            }
        }
        (self.worst, self.worst_df) = (w as u8, w_df);
    }
}

/// Keeps each document's most selective terms for the bisection: what the
/// second pass of `merge_doc_order` does for one input over one stretch of
/// output rows.
struct TermPicker<'a, E: Fn(u32) -> bool> {
    n_fts_columns: u32,
    terms_per_doc: usize,
    df: &'a [u32],
    eligible: &'a E,
}

impl<E: Fn(u32) -> bool + Sync> TermPicker<'_, E> {
    /// Fill the slots of output rows `first_row..past_row` from `reader`'s
    /// terms. `slots` and `picks` cover exactly those rows. A slot list
    /// holds the terms carried by the fewest documents; the row's pick
    /// points at its most common one and remembers that count, so a term
    /// that cannot displace it costs one comparison and reads nothing else.
    /// The count table is read once per term, not once per posting.
    ///
    /// `slot_dfs` holds the slots' document counts, for a caller whose rows
    /// other inputs fill too. With `None` the rows are this input's alone,
    /// and the counts are kept only while it reads them.
    #[allow(clippy::too_many_arguments)]
    fn pick(
        &self,
        reader: &SuperfileReader,
        rows: &[Option<RowId>],
        first_row: usize,
        past_row: usize,
        slots: &mut [u32],
        slot_dfs: Option<&mut [u32]>,
        picks: &mut [RowPick],
    ) -> Result<(), BuildError> {
        let (terms_per_doc, df) = (self.terms_per_doc, self.df);
        let mut own_dfs = Vec::new();
        let slot_dfs = match slot_dfs {
            Some(slot_dfs) => slot_dfs,
            None => {
                own_dfs.resize(slots.len(), 0);
                &mut own_dfs[..]
            }
        };
        let fts = reader.fts().expect("checked by the caller");
        for column_id in 0..self.n_fts_columns {
            // An ineligible term is skipped before its postings are read.
            let on_term = |term: &[u8]| {
                let t = term_bucket(term);
                (self.eligible)(t).then(|| (t, df[t as usize]))
            };
            fts.for_each_term_doc(column_id, on_term, |&(t, term_df), local_doc| {
                let Some(row) = rows[local_doc as usize] else {
                    return;
                };
                let row = row.get() as usize;
                if row < first_row || row >= past_row {
                    return;
                }
                let row = row - first_row;
                let at = row * terms_per_doc..(row + 1) * terms_per_doc;
                picks[row].offer(&mut slots[at.clone()], &mut slot_dfs[at], t, term_df);
            })
            .map_err(|e| {
                BuildError::Io(Error::other(format!(
                    "fts merge: reading terms for the document order failed: {e}"
                )))
            })?;
        }
        Ok(())
    }
}

/// Bits of bucket space the bisection groups terms in. Terms are hashed
/// into it rather than interned, so the vocabulary costs nothing to
/// hold. At this width a corpus with millions of distinct terms will
/// certainly put several of them in one bucket, and the bisection then
/// treats those as a single term. That costs layout quality and nothing
/// else: the order is a heuristic, the map records whatever it
/// produces, and no posting can be made wrong by it.
const REORDER_TERM_BUCKET_BITS: u32 = 22;

/// Term buckets the document order counts terms in.
const REORDER_TERM_BUCKETS: usize = 1 << REORDER_TERM_BUCKET_BITS;

/// A table of 4 B a term bucket: the order's term document counts, and a
/// run's dense renumbering of its terms.
const TERM_BUCKET_TABLE_BYTES: usize = REORDER_TERM_BUCKETS * size_of::<u32>();

/// Term slot arrays a run of the document order holds: the slots and, as
/// many again, their document counts, whether or not the run's inputs
/// interleave and need them.
const SLOT_ARRAYS_PER_RUN: usize = 2;

/// What one run of the document order holds beside the maps held
/// throughout: `picks` row picks and `slots` term slots.
fn run_slot_bytes(picks: usize, slots: usize) -> usize {
    slots_and_picks_bytes(SLOT_ARRAYS_PER_RUN.saturating_mul(slots), picks)
}

/// `slots` term slots and `picks` row picks.
fn slots_and_picks_bytes(slots: usize, picks: usize) -> usize {
    slots
        .saturating_mul(size_of::<u32>())
        .saturating_add(picks.saturating_mul(size_of::<RowPick>()))
}

/// What one run of the document order holds while its forward index is
/// built, beside the index: its slots and picks once their counts are given
/// back (`slots_and_picks`), and its `docs` rows' slices of their terms.
fn forward_index_held(slots_and_picks: usize, docs: usize) -> usize {
    slots_and_picks.saturating_add(docs.saturating_mul(size_of::<&[u32]>()))
}

/// What choosing the document order holds throughout, beside each run:
/// `input_rows` input rows' output rows, `term_buckets` term document
/// counts, `row_lengths` output row lengths, `order` places in the order and
/// `spans` inputs' row spans.
fn order_held_bytes(
    input_rows: usize,
    term_buckets: usize,
    row_lengths: usize,
    order: usize,
    spans: usize,
) -> usize {
    input_rows
        .saturating_mul(size_of::<Option<RowId>>())
        .saturating_add(
            term_buckets
                .saturating_add(row_lengths)
                .saturating_add(order)
                .saturating_mul(size_of::<u32>()),
        )
        .saturating_add(spans.saturating_mul(size_of::<Option<(usize, usize)>>()))
}

/// What one run of the document order holds while its forward index is
/// built, `docs` rows `terms_per_doc` slots wide: the slots and picks, each
/// row's slice of its terms, the index's terms and row starts, and the
/// table its terms are renumbered through.
fn run_forward_index_bytes(docs: usize, terms_per_doc: usize) -> usize {
    let slots = docs.saturating_mul(terms_per_doc);
    // A term for each slot, at the most.
    forward_index_held(slots_and_picks_bytes(slots, docs), docs)
        .saturating_add(forward_index_bytes(slots, docs))
        .saturating_add(TERM_BUCKET_TABLE_BYTES)
}

/// What choosing the document order of a merge of `n_docs` rows charges at
/// its peak, read from `inputs` files holding `input_rows` rows (deleted
/// ones among them), its inputs' full-text columns carrying
/// `eligible_postings` postings and the merge given `merge_input_mb`: the
/// maps [`SuperfileBuilder::merge_doc_order`] holds throughout (each input
/// row's output row, each output row's length and its place in the order,
/// the term document counts and each input's row span) and the most one run
/// holds. Zero for a merge too small to be reordered or with nothing to
/// group by.
pub(crate) fn reorder_choice_bytes(
    n_docs: u64,
    input_rows: u64,
    inputs: usize,
    eligible_postings: u64,
    merge_input_mb: Option<u64>,
) -> u64 {
    let n = usize::try_from(n_docs).unwrap_or(usize::MAX);
    if n <= REORDER_MIN_DOCS {
        return 0;
    }
    let Some(plan) = reorder_plan(n, eligible_postings, merge_input_mb) else {
        return 0;
    };
    let input_rows = usize::try_from(input_rows).unwrap_or(usize::MAX).max(n);
    let held = order_held_bytes(input_rows, REORDER_TERM_BUCKETS, n, n, inputs);
    let picking = run_slot_bytes(
        plan.chunk_docs,
        plan.chunk_docs.saturating_mul(plan.terms_per_doc),
    );
    let run = picking.max(run_forward_index_bytes(plan.chunk_docs, plan.terms_per_doc));
    u64::try_from(held.saturating_add(run)).unwrap_or(u64::MAX)
}

/// The output row each of an input's documents becomes, `None` where a
/// tombstone drops it, and how many survived.
///
/// Survivors take consecutive rows from `base`, which is what makes a
/// merge's output dense. Every path that folds an input into a merge
/// numbers its rows this way, and they must agree: the postings, the
/// document lengths and the chosen order are all indexed by the number
/// this returns, so two copies drifting apart would put a posting under
/// the wrong document.
pub(crate) fn survivor_rows(
    n_local: u32,
    deleted: Option<&RoaringBitmap>,
    base: u32,
) -> (Vec<Option<RowId>>, u32) {
    let mut rows = vec![None; n_local as usize];
    let mut kept = 0u32;
    for d in 0..n_local {
        if !deleted.is_some_and(|b| b.contains(d)) {
            rows[d as usize] = Some(RowId::new(base + kept));
            kept += 1;
        }
    }
    (rows, kept)
}

/// Where each of an input's **blob ids** sends its postings and its
/// stored length, given where its rows are going.
///
/// Two different keys meet in a merge. Tombstones and Parquet rows are
/// keyed by the row; a posting and a doc-length entry are keyed by the
/// blob's own doc id. Through `V7` those are the same number and this is
/// a copy. On an input that stores its documents in an order of its own
/// they are not, and reading a posting's id as a row silently files it
/// under a different document, so the input's own map composes in: a
/// blob id goes wherever the row it stands for goes.
fn remap_by_blob_id<T: Copy>(
    fts: &FtsReader,
    remap_by_row: &[Option<T>],
) -> Result<Vec<Option<T>>, BuildError> {
    if !fts.has_doc_map() {
        return Ok(remap_by_row.to_vec());
    }
    let map = fts.doc_map().map_err(|e| {
        BuildError::Io(Error::other(format!(
            "fts merge input: read doc-id map failed: {e}"
        )))
    })?;
    Ok((0..fts.n_docs())
        .map(|b| {
            let row = map.row_of(FtsDocId::new(b));
            remap_by_row.get(row.get() as usize).copied().flatten()
        })
        .collect())
}

/// Place one input's stored document lengths at the output positions its
/// remap names, one entry per FTS column.
///
/// The lengths are read in the input blob's own id order and belong at
/// the output's, so they are placed rather than pushed: a merge that
/// reorders, drops or interleaves rows has no push order to rely on.
/// `base` is subtracted from each output position, for the caller that
/// fills a window of the output rather than the whole of it. `what`
/// names the input in the error a failed read raises.
fn scatter_doc_lengths(
    fts: &FtsReader,
    remap: &[Option<FtsDocId>],
    base: u32,
    what: &str,
    carried: &[bool],
    out: &mut [Vec<u32>],
) -> Result<(), BuildError> {
    for (col, lengths) in out.iter_mut().enumerate() {
        // A column the output derives from the rows is not read: the input
        // may not hold it.
        if !carried.get(col).copied().unwrap_or(true) {
            continue;
        }
        let dls = fts.read_doc_lengths(col as u32).map_err(|e| {
            BuildError::Io(Error::other(format!(
                "{what} column {col}: read doc-lengths failed: {e}"
            )))
        })?;
        for (d, &len) in dls.iter().enumerate() {
            if let Some(out_id) = remap.get(d).copied().flatten() {
                lengths[(out_id.get() - base) as usize] = len;
            }
        }
    }
    Ok(())
}

/// Hand each carried column's placed lengths to the output's FTS builder:
/// a column derived from the rows has its own.
fn append_doc_lengths(fb: &mut FtsBuilder, carried: &[bool], out: &[Vec<u32>]) {
    for (col, lengths) in out.iter().enumerate() {
        if carried.get(col).copied().unwrap_or(true) {
            fb.append_prebuilt_doc_lengths(col as u32, lengths);
        }
    }
}

/// The bucket a term groups under, which is **not** an identity: see
/// [`REORDER_TERM_BUCKET_BITS`] for why distinct terms are expected to
/// share one. Deterministic, so a merge of the same inputs chooses the
/// same order every time.
fn term_bucket(term: &[u8]) -> u32 {
    // FNV-1a, 64-bit, folded into the id space.
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in term {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    ((h >> 32) as u32 ^ h as u32) & ((1 << REORDER_TERM_BUCKET_BITS) - 1)
}

/// How many surviving documents carry each term bucket, over `readers`'
/// first `n_fts_columns` text columns, where `rows_by_blob[i][doc]` is
/// `Some` for the documents of input `i` the merge keeps.
///
/// The inputs are counted side by side into one shared table, so a merge
/// holds a single table however many threads count, and the counts come
/// out the same in any order. An input that keeps every document
/// contributes each term's stored count, read from the term's header, so
/// no posting is decoded for it; one that drops documents has its postings
/// walked, since only the surviving ones count.
fn term_document_counts<T: Sync>(
    readers: &[(Arc<SuperfileReader>, Option<Arc<RoaringBitmap>>)],
    rows_by_blob: &[Vec<Option<T>>],
    n_fts_columns: u32,
    n_buckets: usize,
) -> Result<Vec<u32>, BuildError> {
    let count_failed = |e: FtsError| {
        BuildError::Io(Error::other(format!(
            "fts merge: counting terms for the document order failed: {e}"
        )))
    };
    let mut counts = vec![0u32; n_buckets];
    let df = as_atomic(&mut counts);
    readers
        .par_iter()
        .zip(rows_by_blob.par_iter())
        .try_for_each(|((reader, _), rows)| -> Result<(), BuildError> {
            let fts = reader.fts().ok_or(BuildError::BatchReadError)?;
            let keeps_every_doc = rows.iter().all(Option::is_some);
            for column_id in 0..n_fts_columns {
                match keeps_every_doc {
                    true => fts.for_each_term_df(
                        column_id,
                        |term| Some(term_bucket(term)),
                        |&t, term_df| {
                            df[t as usize].fetch_add(term_df, Ordering::Relaxed);
                        },
                    ),
                    false => {
                        // A term's postings arrive together, so runs of one bucket
                        // are summed before one shared add.
                        let mut pending: Option<(u32, u32)> = None;
                        let walked = fts.for_each_term_doc(
                            column_id,
                            |term| Some(term_bucket(term)),
                            |&t, local_doc| {
                                if rows[local_doc as usize].is_none() {
                                    return;
                                }
                                match &mut pending {
                                    Some((bucket, n)) if *bucket == t => *n += 1,
                                    _ => {
                                        if let Some((bucket, n)) = pending.replace((t, 1)) {
                                            df[bucket as usize].fetch_add(n, Ordering::Relaxed);
                                        }
                                    }
                                }
                            },
                        );
                        if let Some((bucket, n)) = pending {
                            df[bucket as usize].fetch_add(n, Ordering::Relaxed);
                        }
                        walked
                    }
                }
                .map_err(count_failed)?;
            }
            Ok(())
        })?;
    Ok(counts)
}

/// How many documents carry a term set no other document carries, for the
/// reorder span. Sets are compared by a hash of their sorted terms, so a rare
/// collision counts two sets as one.
#[cfg(feature = "detailed-tracing")]
fn count_distinct_term_sets(docs: &[&[u32]]) -> usize {
    let mut hashes: Vec<u64> = docs
        .par_iter()
        .map(|doc| {
            let mut terms = doc.to_vec();
            terms.sort_unstable();
            // FNV-1a over the term ids.
            let mut h: u64 = 0xcbf2_9ce4_8422_2325;
            for t in terms {
                h ^= u64::from(t);
                h = h.wrapping_mul(0x0000_0100_0000_01b3);
            }
            h
        })
        .collect();
    hashes.par_sort_unstable();
    hashes.dedup();
    hashes.len()
}

/// How an FTS merge carries its inputs' postings into the output.
#[derive(Clone, Copy, PartialEq, Eq)]
enum PostingMerge {
    /// Merge term by term across the inputs' dictionaries.
    TermByTerm,
    /// Feed every posting through the accumulator. Tests only, to check
    /// both paths write identical bytes.
    #[cfg(test)]
    Accumulator,
}

/// Which of a source superfile's FTS columns a rebuild copies postings
/// for, rather than producing terms of its own.
///
/// A rebuild that re-analyzes text still has to carry the columns it
/// cannot re-analyze: an index-only column's text was never written to the
/// Parquet body, so nothing in the file can regenerate its terms. Those
/// columns are copied across exactly as a plain merge copies them, and
/// keep the analysis revision they were built at.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CarryScope {
    /// Copy every column's postings. What a merge does: the output holds
    /// the inputs' terms unchanged.
    AllColumns,
    /// Copy only the columns whose text is absent, and leave the rest for
    /// the caller to re-analyze from the batch.
    UnstoredOnly,
    /// Copy nothing: every column is analyzed from the batch. For an input
    /// whose index is not the output's (a column's index added, dropped or
    /// renamed since the file was written), where there is nothing to carry.
    Reanalyze,
}

impl CarryScope {
    /// Whether `column`'s postings are copied under this scope.
    fn carries(self, column: &FtsConfig) -> bool {
        match self {
            Self::AllColumns => true,
            Self::UnstoredOnly => !column.stored,
            Self::Reanalyze => false,
        }
    }
}

/// How a merge input's posting lists reach the output.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum FtsCarry {
    /// The input indexes the output's columns under the output's
    /// analysis: its postings are copied across.
    Copy,
    /// The input indexes another column set — a column's index was added
    /// or dropped since the file was written — so its text is analyzed
    /// afresh from its rows.
    Reanalyze,
}

/// Per-column FTS configuration. The `column` must exist in
/// `BuilderOptions.schema` and be `LargeUtf8` (an unstored column may
/// be absent — the merge-source shape).
///
/// Built with [`FtsConfig::new`] plus the chained setters; this is the
/// single in-memory record of a column's FTS options, mirroring the
/// per-column entry persisted in the `inf.fts.columns` KV metadata.
#[derive(Debug, Clone)]
pub struct FtsConfig {
    pub column: String,
    /// Base tokenizer. Persisted as `"tokenizer"`; readers treat absence
    /// as `standard`.
    pub analyzer: Analyzer,
    /// Stopword set removed after the `standard` tokenizer and before the
    /// stemmer. Persisted in the column's `inf.fts.columns` entry as
    /// `"stopwords"`, emitted only when set; readers treat absence as
    /// no set.
    pub stopwords: Stopwords,
    /// Stemmer applied to what survives the stopword set. Persisted as
    /// `"stemmer"` under the same only-when-set rule as
    /// [`FtsConfig::stopwords`].
    pub stemmer: Stemmer,
    /// Record token positions for this column, enabling exact phrase
    /// queries against it. Off by default: positions roughly double
    /// the column's FTS index footprint, so the cost is a per-column
    /// opt-in. Columns without positions answer phrase queries with a
    /// typed error, never a silent bag-of-words fallback.
    pub positions: bool,
    /// Keep the raw text in the Parquet body (the default). When
    /// `false` the column is index-only: it is tokenized into the FTS
    /// blob but never written to Parquet, so it cannot be read back —
    /// not via SQL, not via a search projection, not in predicates.
    /// The trade is file size: large text corpora that are only ever
    /// searched skip the raw-text copy entirely.
    ///
    /// At ingest the column must still be present in the builder
    /// schema (the text has to arrive to be indexed); the builder
    /// drops it from the Parquet-bound rows. When rebuilding from an
    /// existing superfile the column is legitimately absent from the
    /// stored schema and its postings are carried across instead.
    pub stored: bool,
    /// BM25 similarity parameters for this column. The build bakes the
    /// stored per-block score bounds at this pair and records it in the
    /// column's `inf.fts.columns` entry, so a reader never infers which
    /// parameters a bound belongs to. A query may score at a different
    /// pair; the reader corrects the bounds for the difference.
    ///
    /// Defaults to the standard pair (`k1 = 1.2`, `b = 0.75`).
    pub bm25: bm25::Bm25Params,
    /// The analysis revision of postings **carried in** from an existing
    /// file, when they were not produced by this build.
    ///
    /// `None` means this build analyzes the column's text itself, so the
    /// column records the revision this engine's chain emits. `Some(n)`
    /// means the postings came from a file at revision `n` and were
    /// copied across unchanged — a merge, a container rewrite — so the
    /// column must keep claiming `n`.
    ///
    /// The distinction is the whole point of the field: a revision
    /// describes the terms in the file, never the writer that last
    /// touched it. Stamping this build's revision onto carried postings
    /// would certify terms nothing re-analyzed, which is exactly the
    /// silent mismatch the revision exists to detect.
    pub(crate) carried_analysis_revision: Option<u32>,
}

impl FtsConfig {
    /// The flag index's column ([`FLAGS_COLUMN`]): index-only, its terms the
    /// decimal field ids the `pattern` analyzer splits the text into.
    pub(crate) fn flags() -> Self {
        Self {
            analyzer: Analyzer::Pattern,
            stored: false,
            ..Self::new(FLAGS_COLUMN)
        }
    }

    /// Configuration with the defaults: no analysis filters, no
    /// positions, text stored.
    pub fn new(column: impl Into<String>) -> Self {
        Self {
            column: column.into(),
            analyzer: Analyzer::Standard,
            stopwords: Stopwords::None,
            stemmer: Stemmer::None,
            positions: false,
            stored: true,
            bm25: bm25::Bm25Params::STANDARD,
            carried_analysis_revision: None,
        }
    }

    /// Set the base tokenizer (see the field docs).
    pub fn analyzer(mut self, analyzer: Analyzer) -> Self {
        self.analyzer = analyzer;
        self
    }

    /// Set the stopword set (see the field docs).
    pub fn stopwords(mut self, stopwords: Stopwords) -> Self {
        self.stopwords = stopwords;
        self
    }

    /// Set the stemmer (see the field docs).
    pub fn stemmer(mut self, stemmer: Stemmer) -> Self {
        self.stemmer = stemmer;
        self
    }

    /// This column's analysis as one derived identity string — the
    /// value [`Tokenizer::name`] reports for its tokenizer. Never
    /// persisted; see [`crate::superfile::fts::analysis`].
    pub(crate) fn chain_name(&self) -> &'static str {
        chain_name(self.analyzer, self.stopwords, self.stemmer)
    }

    /// Carry an existing file's analysis revision (see the field docs).
    pub(crate) fn carried_analysis_revision(mut self, revision: u32) -> Self {
        self.carried_analysis_revision = Some(revision);
        self
    }

    /// The analysis revision this column records: whatever was carried
    /// in, else the revision this engine's chain emits.
    pub(crate) fn analysis_revision(&self) -> u32 {
        self.carried_analysis_revision
            .unwrap_or_else(|| chain_revision(self.analyzer, self.stopwords, self.stemmer))
    }

    /// Record token positions (see the field docs).
    pub fn positions(mut self, positions: bool) -> Self {
        self.positions = positions;
        self
    }

    /// Keep the raw text in the Parquet body (see the field docs).
    pub fn stored(mut self, stored: bool) -> Self {
        self.stored = stored;
        self
    }

    /// Set the BM25 similarity parameters (see the field docs).
    /// Validated at `SupertableOptions::new`, which names the column
    /// in the error.
    pub fn bm25(mut self, k1: f32, b: f32) -> Self {
        self.bm25 = bm25::Bm25Params::new(k1, b);
        self
    }
}

// `VectorConfig` (the per-column vector config used by
// `BuilderOptions.vector_columns`) lives in
// `crate::superfile::vector::builder` and is re-exported at this
// module path above. Single source of truth — there's no outer
// wrapper struct.

/// All knobs needed to build a superfile.
#[derive(Clone)]
pub struct BuilderOptions {
    /// Arrow schema. Must contain `id_column` (typed
    /// `Decimal128(38, 0)`) and every FTS column listed in
    /// `fts_columns` (typed `LargeUtf8`).
    ///
    /// **Layering note.** When `SuperfileBuilder` is driven
    /// from the supertable, the schema passed here is the
    /// supertable's *effective* schema — the user's schema
    /// with the id column prepended. The supertable hides
    /// the id column from its public API surface;
    /// `SuperfileBuilder` sees it as a normal required field
    /// because the format spec carries primary keys in the
    /// Parquet body alongside scalar data.
    pub schema: Arc<Schema>,
    /// Name of the primary-key column in `schema`. Must be
    /// `Decimal128(38, 0)`.
    pub id_column: String,
    /// FTS columns. Each `column` must exist in `schema` as
    /// `LargeUtf8`; the same field stays in the Parquet body
    /// (readable via SQL `SELECT title …` / scalar
    /// predicates like `WHERE title LIKE …`) AND is indexed
    /// into the embedded FTS blob for BM25 ranking
    /// (`bm25_search(column, …)`). Storage cost is mild
    /// double-storage: raw text in Parquet plus the term dictionary +
    /// PFOR-delta posting structures in the FTS blob, which
    /// dedupe terms.
    ///
    /// Contrast with [`Self::vector_columns`]: vector
    /// columns leave the Parquet body (stripped by the
    /// supertable's `vector_split` at commit time) and live
    /// only in the embedded vector blob, so they are
    /// invisible to SQL.
    ///
    /// May be empty.
    pub fts_columns: Vec<FtsConfig>,
    /// Table-wide FTS length statistics — token total and documents with
    /// tokens per column — over every superfile the new file will sit
    /// beside. Each column bakes and declares the average over those
    /// plus its own documents, so every superfile of a table scores at
    /// one average as of its commit rather than its own. Empty for a
    /// standalone build or a table's first superfile.
    pub fts_corpus_stats: HashMap<String, ColumnLengthStats>,
    /// Vector columns. `column` must NOT collide with a
    /// column in `schema`, and must be unique across both
    /// `fts_columns` and `vector_columns`. May be empty.
    ///
    /// At this layer (superfile), a vector entry is a
    /// **logical index name only** — the f32 slices are passed
    /// separately to `add_batch(scalar_batch, &[&[f32]])` and
    /// the name lives in the legacy-named `inf.vec.columns` KV metadata, not
    /// in the Parquet schema. The "must NOT collide with a
    /// column in `schema`" rule is the format-layer
    /// disambiguation that keeps vector names out of the
    /// Parquet column namespace.
    ///
    /// At the supertable ingest boundary the constraint reads
    /// differently: there, vectors arrive as schema fields
    /// (typed `FixedSizeList<Float32, dim>`). The supertable's
    /// `vector_split` strips them at commit time and forwards
    /// `(scalar_only_batch, &[&[f32]])` down to this builder
    /// — so by the time a `BuilderOptions` reaches us, those vectors
    /// have already left the scalar schema and are index payloads. The
    /// supertable enforces the same cross-list uniqueness
    /// against its FTS columns at construction.
    ///
    /// To run both FTS and vector against the same business
    /// concept (e.g. semantic + lexical "description"
    /// search), model it as one stored
    /// `LargeUtf8` text column plus one ingest-time `FixedSizeList<f32>`
    /// vector payload. Hybrid retrieval
    /// fuses results from `bm25_search(text_col, ...)` and
    /// `vector_search(emb_col, ...)`.
    pub vector_columns: Vec<VectorConfig>,
    /// Parquet target row-group size (number of rows).
    pub row_group_size: usize,
    /// Parquet column-chunk compression.
    pub compression: Compression,
    /// Per-column Parquet data-page size limit (uncompressed bytes)
    /// applied to the `id_column` only. Small pages let a point
    /// lookup (`take_by_local_doc_ids`) decompress just the tiny
    /// page holding the requested row instead of the whole
    /// row-group-sized page, which is the dominant `resolve_hits`
    /// cost. Compression stays on; the only cost is a few extra
    /// page headers + offset-index entries for the id column.
    pub id_page_size_limit: usize,
    /// Embedded vector blob layout. Default IVF.
    pub(crate) vector_layout: VectorLayout,
    /// The table schema version the superfile is written under, stamped
    /// in the footer as provenance.
    pub(crate) schema_id: u32,
    /// The field id of each column this builder's `schema` does not
    /// carry, by name: vector columns (they live in the vector blob) and
    /// index-only FTS columns (their text lives in no body at all). The
    /// footer records their ids from here, so every column of a written
    /// file is identified the same way.
    pub(crate) field_ids_outside_schema: HashMap<String, FieldId>,
    /// Memory this merge may use, in MiB, taken from the compaction settings
    /// the run was given rather than from the global configuration. The
    /// reordering sizes its forward index from a share of it, so a deployment
    /// that raises the merge input cap reorders more documents together.
    ///
    /// `None` outside compaction, where there is no run to honour and the
    /// configured value is the only one there is.
    pub(crate) merge_input_mb: Option<u64>,
    /// The connection's memory budget, which a compaction merge charges the
    /// buffers it holds to, as it holds them. `None` outside compaction.
    pub(crate) merge_budget: Option<Arc<ConnectionMemoryBudget>>,
    /// Range-indexed columns, by name: each must be a stored scalar column
    /// of `schema` of a type [`KeyKind::of`] keys. The superfile carries a
    /// range index region over them (`superfile::range`), built from the
    /// rows as the Parquet body stores them. May be empty.
    pub(crate) range_columns: Vec<String>,
    /// Columns whose JSON paths the superfile stores typed, by name, each
    /// with the most paths it types: each must be a stored text column of
    /// `schema`. The superfile carries the typed JSON paths region over them
    /// (`superfile::json_paths`), built from the rows as the Parquet body
    /// stores them. May be empty.
    pub(crate) json_paths: Vec<(String, usize)>,
    /// Finish on the calling thread alone: no join or parallel encode
    /// inside the pool. Set for a build that is itself one of many pool
    /// tasks running side by side, such as a piece of an append, where a
    /// wait inside the pool runs whatever else is queued and a piece was
    /// seen to carry another's fifty-second build. A build with the pool
    /// to itself, such as a compaction merge, leaves it off.
    pub(crate) finish_serial: bool,
    /// The directory the build's temporary files are created in. `None`
    /// uses `storage.scratch_root`.
    pub(crate) scratch: Option<PathBuf>,
    /// Stored full-text columns of `schema` null in every row of this file
    /// ([`Self::storing_only`]): indexed, each row an empty document, and
    /// left out of the Parquet body, so the file reads them as null as it
    /// reads any column it does not store.
    pub(crate) body_omits: HashSet<String>,
}

/// Default per-column data-page size limit for the id column
/// (uncompressed bytes). At 16 bytes/row (`Decimal128`) this is
/// ~512 rows/page, vs the ~65 536-row single page a default
/// (1 MiB) limit produces for a full row group.
///
/// Non-id columns keep parquet's default page size: shrinking them
/// was measured (320K-doc segments, k=10) to leave full-row resolve
/// flat and regress the `[_id, score]` path 8× — per-hit resolve
/// cost scales with page COUNT (selection planning / offset-index
/// walks), not page decode volume.
pub const DEFAULT_ID_PAGE_SIZE_LIMIT: usize = 8 * 1024;

/// Append one batch's `_id` values to a stable-id sidecar buffer: each id as
/// a little-endian `i128`, in the batch's row order. Returns `false` (leaving
/// `out` untouched for this batch) when the id column is absent or not
/// `Decimal128`, so callers can abandon the sidecar and fall back to the
/// Parquet id column. Used by both the whole-corpus and streaming-merge build
/// paths so the two produce a byte-identical sidecar.
fn append_stable_id_sidecar(out: &mut Vec<u8>, batch: &RecordBatch, id_column: &str) -> bool {
    let Some(col) = stable_id_column(batch, id_column) else {
        return false;
    };
    out.reserve(col.len() * format::ID_SIDECAR_ENTRY_BYTES);
    for i in 0..col.len() {
        out.extend_from_slice(&col.value(i).to_le_bytes());
    }
    true
}

/// `batch`'s `id_column` as the `Decimal128` array a sidecar is built from;
/// `None` when the column is absent or of another type.
fn stable_id_column<'a>(batch: &'a RecordBatch, id_column: &str) -> Option<&'a Decimal128Array> {
    let idx = batch.schema().index_of(id_column).ok()?;
    batch.column(idx).as_any().downcast_ref::<Decimal128Array>()
}

/// Feed `batch`'s ids to the streaming sidecar encoder, in row order. The
/// first batch without a `Decimal128` id column ends the sidecar for good
/// (`encoder` becomes `None`): the reader then falls back to the Parquet id
/// column, as it does for a file built with no sidecar at all.
fn push_stable_ids(
    encoder: &mut Option<PackedIdEncoder<BufWriter<NamedTempFile>>>,
    batch: &RecordBatch,
    id_column: &str,
) -> Result<(), BuildError> {
    let Some(active) = encoder.as_mut() else {
        return Ok(());
    };
    let Some(col) = stable_id_column(batch, id_column) else {
        *encoder = None;
        return Ok(());
    };
    for i in 0..col.len() {
        active.push(col.value(i)).map_err(BuildError::Io)?;
    }
    Ok(())
}

/// Pack a raw sidecar that is already in memory, for the build paths whose
/// rows are resident anyway. Empty when `raw` is.
fn pack_ids_in_memory(raw: &[u8]) -> PackedIdOutput<Cursor<Vec<u8>>> {
    let mut encoder = PackedIdEncoder::new(Vec::new());
    encoder
        .push_raw(raw)
        .expect("a Vec sink never fails to write");
    encoder
        .finish()
        .expect("a Vec sink never fails to write")
        .map_blocks(Cursor::new)
}

/// A packed id sidecar for `source`, rebuilt from its Parquet `_id` column.
/// Reads only that column, so a rewrite that carries the rest stays a carry.
/// Empty, so no sidecar, if the column is not `Decimal128`.
fn rebuild_id_sidecar(source: &SuperfileReader) -> Result<Vec<u8>, BuildError> {
    let docs: Vec<u32> = (0..source.n_docs() as u32).collect();
    let batch = source
        .take_by_local_doc_ids_from_parquet(&docs, &[source.id_column()])
        .map_err(Error::other)?;
    let mut raw = Vec::new();
    if !append_stable_id_sidecar(&mut raw, &batch, source.id_column()) {
        return Ok(Vec::new());
    }
    Ok(ids::encode_packed(&raw))
}

/// Materialize the stable-id sidecar from the accumulated batches: one
/// little-endian `i128` per row, in Parquet row order — which is local doc
/// id order, since rows are appended in `add_batch` order and both the FTS
/// and vector indices number local doc ids the same way. The sidecar mirrors
/// the `_id` column so a hit → `_id` resolve reads a fixed-width slice
/// instead of decompressing the Parquet id pages. Returns an empty vec when
/// the id column is absent or not `Decimal128` (the reader then falls back to
/// the Parquet id column), so callers can pass the result through unchecked.
fn stable_id_sidecar_bytes(batches: &[RecordBatch], id_column: &str) -> Vec<u8> {
    let total_rows: usize = batches.iter().map(RecordBatch::num_rows).sum();
    let mut out = Vec::with_capacity(total_rows * format::ID_SIDECAR_ENTRY_BYTES);
    for batch in batches {
        if !append_stable_id_sidecar(&mut out, batch, id_column) {
            return Vec::new();
        }
    }
    out
}

/// `bytes` re-spliced with its stable-id sidecar in the raw layout — one
/// little-endian `i128` per row, no layout key — the form a writer that
/// predates the packed layout left, the one input the reader answers `_id`
/// from the Parquet column and a scan reads whole, with no id blocks to stop
/// early on. The ids come from the file's own `_id` column, so this
/// round-trips a superfile whose ids the writer minted and no caller holds.
#[cfg(test)]
pub(crate) fn with_raw_id_sidecar_from_self(bytes: &bytes::Bytes) -> bytes::Bytes {
    use std::io::empty;

    let source = SuperfileReader::open(bytes.clone()).expect("open packed superfile");
    let id_column = source.id_column().to_owned();
    let locals: Vec<u32> = (0..source.n_docs() as u32).collect();
    let ids = source
        .take_by_local_doc_ids_from_parquet(&locals, &[id_column.as_str()])
        .expect("read the ids from the Parquet column");
    let raw_ids = stable_id_sidecar_bytes(std::slice::from_ref(&ids), &id_column);
    assert_eq!(
        raw_ids.len(),
        source.n_docs() as usize * format::ID_SIDECAR_ENTRY_BYTES,
        "the id column must be a non-empty Decimal128 for a raw sidecar",
    );
    let src_kv = extract_kv_map(&source.parquet_metadata()).expect("footer kvs");
    let at = |key: &str| -> usize { src_kv[key].parse().expect("numeric region key") };
    let fts = at(kv::FTS_OFFSET)..at(kv::FTS_OFFSET) + at(kv::FTS_LENGTH);
    let kvs: Vec<(String, String)> = src_kv
        .iter()
        .filter(|(k, _)| k.as_str() != kv::IDS_LAYOUT)
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    let mut out = Vec::new();
    splice_carried_body_to(
        &bytes[..fts.start],
        fts.start as u64,
        &source.parquet_metadata(),
        &bytes[fts.clone()],
        fts.len() as u64,
        empty(),
        0,
        raw_ids.as_slice(),
        raw_ids.len() as u64,
        RangeStream::none(),
        PathsRegion::none(),
        &kvs,
        &mut out,
    )
    .expect("splice the raw sidecar");
    bytes::Bytes::from(out)
}

impl BuilderOptions {
    /// Default `row_group_size` [`DEFAULT_ROW_GROUP_ROWS`], `compression = ZSTD(3)`.
    ///
    /// TODO: expose `row_group_size` and `compression` as
    /// `supertable.parquet.*` fields in `config.yaml` so
    /// operators can tune them per deployment without
    /// recompiling. Follow the existing pattern of
    /// `supertable.commit_threshold_size_mb` →
    /// `SupertableOptions::apply_config` (which already
    /// lives at the config layer with its own default).
    pub fn new(
        schema: Arc<Schema>,
        id_column: impl Into<String>,
        fts_columns: Vec<FtsConfig>,
        vector_columns: Vec<VectorConfig>,
    ) -> Self {
        // A schema the caller never stamped (a standalone superfile, or a
        // test) gets ids by position: the first field is the id column, the
        // rest are `1..=n`. Stats and the footer are then keyed the same
        // way for every superfile, whatever built it.
        let schema = if schema.fields().iter().any(|f| field_id_of(f).is_some()) {
            schema
        } else {
            stamp_ids_by_position(&schema)
        };
        Self {
            schema,
            id_column: id_column.into(),
            fts_columns,
            vector_columns,
            row_group_size: DEFAULT_ROW_GROUP_ROWS,
            compression: Compression::ZSTD(
                ZstdLevel::try_new(3).expect("zstd level 3 is in the valid 1..=22 range"),
            ),
            id_page_size_limit: DEFAULT_ID_PAGE_SIZE_LIMIT,
            vector_layout: VectorLayout::Ivf,
            fts_corpus_stats: HashMap::new(),
            schema_id: 1,
            field_ids_outside_schema: HashMap::new(),
            merge_input_mb: None,
            merge_budget: None,
            range_columns: Vec::new(),
            json_paths: Vec::new(),
            finish_serial: false,
            scratch: None,
            body_omits: HashSet::new(),
        }
    }

    /// Create the build's temporary files in `dir` (see
    /// [`BuilderOptions::scratch`]). The directory must exist.
    pub(crate) fn with_scratch(mut self, dir: PathBuf) -> Self {
        self.scratch = Some(dir);
        self
    }

    /// The directory the build's temporary files are created in.
    pub(crate) fn scratch_dir(&self) -> PathBuf {
        self.scratch.clone().unwrap_or_else(scratch_root)
    }

    /// Range-index `columns` (see [`BuilderOptions::range_columns`]).
    pub(crate) fn with_range_columns(mut self, columns: Vec<String>) -> Self {
        self.range_columns = columns;
        self
    }

    /// Store typed JSON paths for `columns`, each with its cap (see
    /// [`BuilderOptions::json_paths`]).
    pub(crate) fn with_json_paths(mut self, columns: Vec<(String, usize)>) -> Self {
        self.json_paths = columns;
        self
    }

    /// The typed-paths columns as the region builder takes them, those of
    /// them `schema` holds: each with its field id and cap.
    fn json_paths_columns_in(&self, schema: &Schema) -> Vec<JsonPathsColumn> {
        self.json_paths
            .iter()
            .filter(|(name, _)| schema.index_of(name).is_ok())
            .filter_map(|(name, cap)| {
                Some(JsonPathsColumn {
                    name: name.clone(),
                    field_id: self.field_id_of_column(name)?.0,
                    cap: *cap,
                })
            })
            .collect()
    }

    /// The range-indexed columns as the region builder takes them: each
    /// with its field id and key kind, named as the table names it. A
    /// column whose type has no key is left out: there is nothing to index.
    /// Resolved against the rows a region is built from by
    /// [`range_specs_in`].
    fn range_column_specs(&self) -> Vec<RangeColumnSpec> {
        let fields = self.schema.fields();
        // Each name is found where `field_with_name` finds it, the first of
        // it: only a wanted list equal to the schema's names takes the
        // in-order shortcut, and a range list never repeats a column.
        let at = positions_by_name(
            self.range_columns.iter().map(String::as_str),
            fields.iter().map(|f| f.name().as_str()),
        );
        self.range_columns
            .iter()
            .zip(at.iter())
            .filter_map(|(name, at)| {
                let field = &fields[at?];
                Some(RangeColumnSpec {
                    name: name.clone(),
                    field_id: self.field_id_with(name, Some(field))?.0,
                    kind: KeyKind::of(field.data_type())?,
                })
            })
            .collect()
    }

    /// Give the merge the input cap its compaction run was configured with
    /// (see [`BuilderOptions::merge_input_mb`]). `None` leaves it on the
    /// configured value.
    pub(crate) fn with_merge_input_mb(mut self, mb: Option<u64>) -> Self {
        self.merge_input_mb = mb;
        self
    }

    /// Charge the merge's buffers to `budget` (see
    /// [`BuilderOptions::merge_budget`]).
    pub(crate) fn with_merge_budget(mut self, budget: Arc<ConnectionMemoryBudget>) -> Self {
        self.merge_budget = Some(budget);
        self
    }

    /// How the Parquet body of a superfile whose body has `schema` is
    /// written: this builder's codec, row-group size and id page limit, with
    /// every flat column a candidate to drop its dictionary. The encoder
    /// settles which do from the first row group.
    pub(crate) fn body_plan(&self, schema: &Schema) -> BodyPlan {
        // A nested column's leaves sit under longer paths, which a
        // per-column dictionary switch on the top-level name would miss.
        let dictionary_candidates = schema
            .fields()
            .iter()
            .filter(|f| !f.data_type().is_nested())
            .map(|f| f.name().clone())
            .collect();
        BodyPlan {
            compression: self.compression,
            row_group_size: self.row_group_size,
            dictionary_candidates,
            column_page_size_limits: vec![(self.id_column.clone(), self.id_page_size_limit)],
            encode_groups_together: !self.finish_serial,
            held_group_bytes: HELD_GROUP_BYTES,
            scratch: self.scratch_dir(),
            budget: self.merge_budget.clone(),
        }
    }

    /// Record the field id of each column the schema does not carry (see
    /// [`BuilderOptions::field_ids_outside_schema`]). Called once per
    /// builder; later calls replace the map.
    pub(crate) fn with_field_ids_outside_schema(
        mut self,
        ids: impl IntoIterator<Item = (String, FieldId)>,
    ) -> Self {
        self.field_ids_outside_schema = ids.into_iter().collect();
        self
    }

    pub(crate) fn with_vector_layout(mut self, layout: VectorLayout) -> Self {
        self.vector_layout = layout;
        self
    }

    pub(crate) fn with_schema_id(mut self, schema_id: u32) -> Self {
        self.schema_id = schema_id;
        self
    }

    /// The field id of `column`: the one recorded for a column outside
    /// the schema, else the one stamped on the schema's field.
    pub(crate) fn field_id_of_column(&self, column: &str) -> Option<FieldId> {
        // Not arrow's `field_with_name`: its error for a column the schema
        // does not hold spells out every column that it does.
        let field = self.schema.fields().find(column).map(|(_, f)| f.as_ref());
        self.field_id_with(column, field)
    }

    /// The field id of `column`, whose field in the schema is `field`: an id
    /// recorded outside the schema first, else the field's own.
    fn field_id_with(&self, column: &str, field: Option<&Field>) -> Option<FieldId> {
        self.field_ids_outside_schema
            .get(column)
            .copied()
            .or_else(|| field.and_then(field_id_of))
    }

    /// Lower each FTS column's carried analysis revision to the lowest
    /// any input holds.
    ///
    /// [`Self::new_from_reader`] takes the revisions of one input; a merge
    /// has several, and they need not agree. The output holds the union of
    /// their postings, so it is only as current as its *oldest* input —
    /// taking the first input's revision, or this engine's, would certify
    /// terms that came from an older chain.
    ///
    /// Recording the minimum rather than refusing the merge is deliberate.
    /// A mixed-revision set cannot always be resolved by re-analyzing —
    /// an index-only column has no text to re-analyze from — so refusing
    /// would stop compaction outright on such a table, and forever. The
    /// merge proceeds, the output stays honestly marked stale, and a
    /// reindex that re-analyzes is the only thing that clears it.
    ///
    /// Columns are matched by name; a column the reader does not have is
    /// left alone, since a shape mismatch is the carry compatibility
    /// check's error to report, not this function's.
    pub(crate) fn lower_analysis_revision_to(&mut self, reader: &SuperfileReader) {
        let Some(fts) = reader.fts() else {
            return;
        };
        for remote in fts.fts_columns_config() {
            let Some(own) = self
                .fts_columns
                .iter_mut()
                .find(|own| own.column == remote.name)
            else {
                continue;
            };
            // An input recording no revision is an unknown, and a merge is
            // only as re-analyzed as its oldest input, so it floors the
            // output.
            let remote_revision = remote
                .analysis_revision
                .unwrap_or(UNKNOWN_ANALYSIS_REVISION);
            let carried = own.analysis_revision().min(remote_revision);
            own.carried_analysis_revision = Some(carried);
        }
    }

    /// Clear the carried analysis revision on every column whose text is
    /// stored, because the build is about to re-analyze it.
    ///
    /// The inverse of the rule in [`Self::new_from_reader`], and for the
    /// same reason: a revision describes the terms in the file. A column
    /// this build tokenizes itself holds this engine's terms and records
    /// this engine's revision. An index-only column has no text to
    /// tokenize, so it keeps whatever it carried in — and stays stale,
    /// honestly.
    pub(crate) fn reanalyze_stored_columns(mut self) -> Self {
        for column in &mut self.fts_columns {
            if column.stored {
                column.carried_analysis_revision = None;
            }
        }
        self
    }

    /// See [`Self::fts_corpus_stats`].
    pub(crate) fn with_fts_corpus_stats(
        mut self,
        stats: HashMap<String, ColumnLengthStats>,
    ) -> Self {
        self.fts_corpus_stats = stats;
        self
    }

    /// Stamp caller-supplied global centroids onto every vector column so
    /// the IVF build partitions against them instead of training local
    /// k-means. See [`VectorConfig::provided_centroids`]. `None` is a no-op
    /// (local k-means, the default).
    pub(crate) fn with_vector_centroids(
        mut self,
        centroids: Option<std::sync::Arc<[f32]>>,
    ) -> Self {
        for vc in &mut self.vector_columns {
            vc.provided_centroids = centroids.clone();
        }
        self
    }

    pub fn new_from_reader(reader: &SuperfileReader) -> Self {
        // Recover each FTS column's whole analysis chain from the source
        // reader — base tokenizer *and* both filters — so a rebuild
        // carries the analysis the postings were built with. This is why
        // an existing table keeps its recorded analyzer through
        // compaction and optimize no matter what the engine's default
        // is; dropping a filter here would re-tokenize the merged file's
        // postings unfiltered.
        //
        // The BM25 pair rides along for the same reason and with a sharper
        // consequence: dropping it here would rebake the merged file's
        // block-max bounds at the standard pair while the source files
        // kept theirs, so one column would score two ways depending on
        // which superfile a document landed in — and a compaction, not
        // any user action, would be what changed the ranking.
        //
        // The analysis revision rides along too, and it is the one field
        // here that must *not* take this engine's value. A rebuild copies
        // postings; it does not re-analyze them. Letting the output record
        // the current revision would certify terms produced by an older
        // chain as current, and the file would then look migrated while
        // still holding terms a query cannot reach — the exact failure the
        // revision exists to surface.
        let fts_columns: Vec<FtsConfig> = if let Some(fts) = &reader.fts() {
            fts.fts_columns_config()
                .map(|c| {
                    FtsConfig::new(c.name.clone())
                        .analyzer(c.analyzer)
                        .stopwords(c.stopwords)
                        .stemmer(c.stemmer)
                        .positions(c.positions)
                        .stored(c.stored)
                        .bm25(c.params.k1, c.params.b)
                        .carried_analysis_revision(
                            c.analysis_revision.unwrap_or(UNKNOWN_ANALYSIS_REVISION),
                        )
                })
                .collect()
        } else {
            Vec::new()
        };

        let (vector_columns, vector_layout) = if let Some(vec) = &reader.vec() {
            if vec.is_multi_cell() {
                // One logical column; cell IVFs live in the v2 cell directory.
                let v = vec
                    .vector_columns_config()
                    .next()
                    .expect("multi-cell reader has at least one cell ColumnReader");
                (
                    vec![
                        VectorConfig::new(v.name.clone(), v.dim, v.rot_seed, v.metric)
                            .with_rerank_codec(v.rerank_codec),
                    ],
                    VectorLayout::MultiCellIvf,
                )
            } else {
                (
                    vec.vector_columns_config()
                        .map(|v| {
                            VectorConfig::new(v.name.clone(), v.dim, v.rot_seed, v.metric)
                                .with_rerank_codec(v.rerank_codec)
                        })
                        .collect::<Vec<_>>(),
                    VectorLayout::Ivf,
                )
            }
        } else {
            (Vec::new(), VectorLayout::Ivf)
        };

        // The ids of the columns `reader.schema()` does not carry: the
        // vector columns, and the FTS columns whose text is not stored.
        let outside_schema: Vec<(String, FieldId)> = reader
            .vec()
            .into_iter()
            .flat_map(|vec| vec.vector_columns_config())
            .filter_map(|v| Some((v.name.clone(), v.field_id?)))
            .chain(
                reader
                    .fts()
                    .into_iter()
                    .flat_map(|fts| fts.fts_columns_config())
                    .filter(|c| !c.stored)
                    .filter_map(|c| Some((c.name.clone(), c.field_id?))),
            )
            .collect();
        // A stored full-text column the body leaves out is null in every row
        // of the file (`body_omits`), as `storing_only` wrote it.
        let schema = reader.schema();
        let body_omits: HashSet<String> = fts_columns
            .iter()
            .filter(|c| c.stored && schema.index_of(&c.column).is_err())
            .map(|c| c.column.clone())
            .collect();
        let mut opts = BuilderOptions::new(
            schema.clone(),
            reader.id_column(),
            fts_columns,
            vector_columns,
        )
        .with_vector_layout(vector_layout)
        .with_field_ids_outside_schema(outside_schema);
        opts.body_omits = body_omits;
        opts
    }

    /// These options storing only the columns a file must hold and those
    /// named in `populated`: the id column and every column that may not be
    /// null stay; a nullable column outside `populated` is left out of the
    /// body. A full-text column outside it stays in the file's index, each
    /// of its rows an empty document, so the file's postings still cover
    /// every full-text column and a merge carries them as it carries any
    /// file's ([`Self::body_omits`]).
    ///
    /// A column a file does not store reads as null, by the same rule that
    /// reads a file written before the column existed, so leaving out one
    /// that is null in every row changes no value. It changes what the
    /// file costs: on a wide, sparse table a write that fills a few dozen
    /// of thousands of columns would otherwise store, describe in its
    /// footer, and index the pages of every one of them.
    pub(crate) fn storing_only(mut self, populated: &HashSet<String>) -> Self {
        let indexed: HashSet<&str> = self.fts_columns.iter().map(|c| c.column.as_str()).collect();
        let kept = |f: &Field| {
            *f.name() == self.id_column || !f.is_nullable() || populated.contains(f.name())
        };
        let stored: HashSet<&str> = self
            .fts_columns
            .iter()
            .filter(|c| c.stored)
            .map(|c| c.column.as_str())
            .collect();
        self.body_omits = self
            .schema
            .fields()
            .iter()
            .filter(|f| stored.contains(f.name().as_str()) && !kept(f))
            .map(|f| f.name().clone())
            .collect();
        let fields: Vec<Arc<Field>> = self
            .schema
            .fields()
            .iter()
            .filter(|f| kept(f) || indexed.contains(f.name().as_str()))
            .cloned()
            .collect();
        if fields.len() == self.schema.fields().len() {
            return self;
        }
        self.schema = Arc::new(Schema::new_with_metadata(
            fields,
            self.schema.metadata().clone(),
        ));
        self
    }

    /// These options as a merge's output shape: the body the inputs
    /// actually carry. An index-only FTS column's text is in no file body,
    /// so it is not a column a merge input can supply — its postings are
    /// carried across prebuilt instead — while `schema` on the ingest path
    /// stays the contract that the text must arrive to be indexed. The
    /// column keeps its id here, so the merged file identifies it exactly
    /// as its inputs did.
    ///
    /// A full-text column the body leaves out ([`Self::body_omits`]) leaves
    /// the merge's rows too: its postings are carried, and a merge that
    /// re-analyzes its rows records each as an empty document of it.
    pub(crate) fn into_merge_source_shape(mut self) -> Self {
        let index_only: Vec<&FtsConfig> = self
            .fts_columns
            .iter()
            .filter(|c| {
                (!c.stored || self.body_omits.contains(&c.column))
                    && self.schema.index_of(&c.column).is_ok()
            })
            .collect();
        if index_only.is_empty() {
            return self;
        }
        let mut ids: Vec<(String, FieldId)> = Vec::with_capacity(index_only.len());
        for column in &index_only {
            if let Ok(field) = self.schema.field_with_name(&column.column)
                && let Some(id) = field_id_of(field)
            {
                ids.push((column.column.clone(), id));
            }
        }
        let names: HashSet<&str> = index_only.iter().map(|c| c.column.as_str()).collect();
        let fields: Vec<Arc<Field>> = self
            .schema
            .fields()
            .iter()
            .filter(|f| !names.contains(f.name().as_str()))
            .cloned()
            .collect();
        let schema = Arc::new(Schema::new_with_metadata(
            fields,
            self.schema.metadata().clone(),
        ));
        self.field_ids_outside_schema.extend(ids);
        self.schema = schema;
        self
    }

    /// Whether `reader`'s posting lists can be carried into a file built
    /// with these options: the same full-text columns under the same
    /// analysis. A file written before a column's index was added or
    /// after it was dropped, or whose column has since been renamed, fails
    /// this and is re-encoded from its rows instead.
    pub(crate) fn fts_carry_compatible(&self, reader: &SuperfileReader) -> bool {
        matches!(self.fts_carry_of(reader), Ok(FtsCarry::Copy))
    }

    /// How `reader`'s posting lists reach a file built with these options.
    ///
    /// A column both sides index must agree on its analysis, positions
    /// and storage: postings carried across a disagreement would sit
    /// under an analyzer whose queries cannot reach them, so that is
    /// refused, as [`Self::check_fts_carry_compat`] refuses it. Inputs
    /// from one table come to hold another column set once a column's
    /// index is added or dropped while the table is being written — a
    /// file from before the change — and that is answered by re-analysis
    /// rather than an error: the merge tokenizes the file's text afresh
    /// under the output's columns.
    ///
    /// The flag index ([`FLAGS_COLUMN`]) does not decide it: an input that
    /// holds none, or a stale one, has its text columns copied and only its
    /// flags derived from its rows ([`Self::derives_flags_for`]).
    pub(crate) fn fts_carry_of(&self, reader: &SuperfileReader) -> Result<FtsCarry, BuildError> {
        let remote: Vec<&ColumnMeta> = reader
            .fts()
            .map(|f| {
                f.fts_columns_config()
                    .filter(|c| !is_flags_meta(c))
                    .collect()
            })
            .unwrap_or_default();
        let own: Vec<&FtsConfig> = self.text_columns().collect();
        let mut matched = 0usize;
        let matching = self.fts_columns_matching(&own, &remote);
        for (config, at) in own.iter().zip(matching) {
            let Some(at) = at else {
                continue;
            };
            check_fts_column_pair(config, remote[at])?;
            matched += 1;
        }
        if matched == own.len() && matched == remote.len() {
            Ok(FtsCarry::Copy)
        } else {
            Ok(FtsCarry::Reanalyze)
        }
    }

    /// For each of `own`, the place in `remote` of the first column that is
    /// the same one ([`Self::same_fts_column`]).
    ///
    /// Each list and the schema are read once. Tested pair by pair, with the
    /// schema searched for every pair, the work grows with the cube of the
    /// table's width: a merge of 60 one-row files took 0.8 s over 200 columns
    /// and 4.4 s over 400, with their updates waiting on it.
    fn fts_columns_matching(
        &self,
        own: &[&FtsConfig],
        remote: &[&ColumnMeta],
    ) -> Vec<Option<usize>> {
        let fields = columns_by_name(&self.schema);
        let mut by_id: HashMap<FieldId, usize> = HashMap::new();
        let mut by_name: HashMap<&str, usize> = HashMap::new();
        let mut by_name_without_id: HashMap<&str, usize> = HashMap::new();
        for (at, other) in remote.iter().enumerate() {
            by_name.entry(&other.name).or_insert(at);
            match other.field_id {
                Some(id) => by_id.entry(id).or_insert(at),
                None => by_name_without_id.entry(&other.name).or_insert(at),
            };
        }
        own.iter()
            .map(|own| {
                let column = own.column.as_str();
                match self.field_id_with(column, fields.get(column).map(|&(_, field)| field)) {
                    Some(id) => {
                        let named = by_name_without_id.get(column).copied();
                        by_id.get(&id).copied().into_iter().chain(named).min()
                    }
                    None => by_name.get(column).copied(),
                }
            })
            .collect()
    }

    /// The full-text columns other than the flag index.
    fn text_columns(&self) -> impl Iterator<Item = &FtsConfig> {
        self.fts_columns.iter().filter(|c| c.column != FLAGS_COLUMN)
    }

    /// Whether a file built with these options derives its flag index from
    /// `reader`'s rows rather than carrying `reader`'s: the output keeps one
    /// and `reader` holds none (written before it existed, or by an engine
    /// that drops it) or a stale one ([`Self::flags_missing_from`]).
    pub(crate) fn derives_flags_for(&self, reader: &SuperfileReader) -> bool {
        if !self.fts_columns.iter().any(|c| c.column == FLAGS_COLUMN) {
            return false;
        }
        let holds = reader
            .fts()
            .is_some_and(|fts| fts.fts_columns_config().any(|c| is_flags_meta(&c)));
        !holds || self.flags_missing_from(reader)
    }

    /// Whether `reader`'s flag index lacks flags the output's holds: the
    /// reader keeps one of the output's boolean columns under another type,
    /// so its flag index has no terms for the column and its rows gain them
    /// only as they are converted on read. A column all null in the reader
    /// holds no flag to lack.
    fn flags_missing_from(&self, reader: &SuperfileReader) -> bool {
        if !self.fts_columns.iter().any(|c| c.column == FLAGS_COLUMN) {
            return false;
        }
        let held: HashMap<FieldId, &DataType> = reader
            .schema()
            .fields()
            .iter()
            .filter_map(|f| Some((field_id_of(f)?, f.data_type())))
            .collect();
        self.schema
            .fields()
            .iter()
            .filter(|f| f.data_type() == &DataType::Boolean)
            .filter_map(|f| held.get(&field_id_of(f)?))
            .any(|held| !matches!(held, DataType::Boolean | DataType::Null))
    }

    /// Whether `other`, a column of an input file, is `own`.
    ///
    /// Columns are the same column when their ids agree; a label change
    /// is not a change of terms, so a renamed column's postings still
    /// carry. Files written before ids compare by name, which is what
    /// identified a column then.
    ///
    /// That name is matched against the table's live columns, so it
    /// carries the limitation `LegacyNames` documents: a name the table
    /// has since given to a different column matches here, and the
    /// retired column's postings carry into the new one. It is confined
    /// to files that predate ids and clears once compaction rewrites
    /// them. The scalar path next door decides by id for exactly this
    /// reason; this one cannot, because a file that predates ids has no
    /// id to decide with.
    fn same_fts_column(&self, own: &FtsConfig, other: &ColumnMeta) -> bool {
        match (self.field_id_of_column(&own.column), other.field_id) {
            (Some(own_id), Some(other_id)) => own_id == other_id,
            _ => own.column == other.name,
        }
    }

    /// Verify a merge input's per-column FTS configuration is
    /// carry-compatible with this builder's. Merges carry each input's
    /// prebuilt postings across without re-tokenizing, so the inputs'
    /// FTS shape must agree exactly — not just column names:
    ///
    /// - **presence**: an input without an FTS index merged into an
    ///   FTS-declaring builder would silently contribute zero postings
    ///   (and the reverse would silently drop the input's index);
    /// - **analyzer**: the merged file records ONE analyzer per column,
    ///   and queries tokenize with it — postings carried from an input
    ///   built under a different analyzer would silently stop matching;
    /// - **positions**: a positional column merged with a positionless
    ///   input would declare phrase support that half its docs can't
    ///   answer;
    /// - **stored**: schema equality catches this indirectly (an
    ///   unstored column is absent from the Parquet schema), but the
    ///   explicit check names the actual disagreement.
    ///
    /// Every merge decides what to do with an input whose column set is
    /// not the output's before it carries anything
    /// ([`Self::fts_carry_of`]: `merge_rows_to` and `build_from_readers_to`
    /// re-analyze the text instead), so an error from here reaches a
    /// caller only for a disagreement on a column both sides index, or as
    /// a misuse of the carry.
    fn check_fts_carry_compat(&self, remote: Option<&[&ColumnMeta]>) -> Result<(), BuildError> {
        let remote = remote.unwrap_or(&[]);
        // The carry reads an input's column by the output's column number,
        // so the flag index, which one side may hold and the other not,
        // must come after every text column on both.
        let own_flags_last = self
            .fts_columns
            .iter()
            .position(|c| c.column == FLAGS_COLUMN)
            .is_none_or(|at| at + 1 == self.fts_columns.len());
        let remote_flags_last = remote
            .iter()
            .position(is_flags_meta)
            .is_none_or(|at| at + 1 == remote.len());
        if !own_flags_last || !remote_flags_last {
            return Err(BuildError::FTSSchemaMismatch(format!(
                "the flag index is not the last full-text column: self {own_flags_last}, \
                 other {remote_flags_last}"
            )));
        }
        let own: Vec<&FtsConfig> = self.text_columns().collect();
        let other: Vec<&ColumnMeta> = remote
            .iter()
            .copied()
            .filter(|c| !is_flags_meta(c))
            .collect();
        if own.len() != other.len() {
            return Err(BuildError::FTSSchemaMismatch(format!(
                "mismatched column len. self {} vs other {}",
                own.len(),
                other.len()
            )));
        }
        // A flag index both sides hold is carried, so it must agree too.
        let own_flags = self.fts_columns.iter().find(|c| c.column == FLAGS_COLUMN);
        let other_flags = remote.iter().copied().find(is_flags_meta);
        if let (Some(own), Some(other)) = (own_flags, other_flags) {
            check_fts_column_pair(own, other)?;
        }
        for (own, other) in own.into_iter().zip(other) {
            if !self.same_fts_column(own, other) {
                return Err(BuildError::FTSSchemaMismatch(format!(
                    "mismatched column. self {} vs other {}",
                    own.column, other.name
                )));
            }
            check_fts_column_pair(own, other)?;
        }
        Ok(())
    }
}

/// The rows `source` holds, as its Parquet footer counts them.
fn fb_docs_of(source: &SuperfileReader) -> u64 {
    source.parquet_metadata().file_metadata().num_rows() as u64
}

/// Whether `column`, a full-text column of an input file, is its flag
/// index ([`FLAGS_COLUMN`]).
fn is_flags_meta(column: &&ColumnMeta) -> bool {
    column.field_id == Some(FieldId::FLAGS) || column.name == FLAGS_COLUMN
}

/// One column's analysis, positions and storage, as the output declares
/// them and as an input file recorded them, must agree for the input's
/// postings to carry. Compare the whole analysis, not the base name: two
/// columns sharing a base but differing in a filter hold different terms,
/// so carrying one's postings into the other silently mixes two
/// tokenizations.
fn check_fts_column_pair(own: &FtsConfig, other: &ColumnMeta) -> Result<(), BuildError> {
    let own_analysis = own.chain_name();
    let other_analysis = other.tokenizer.name();
    if own_analysis != other_analysis {
        return Err(BuildError::FTSSchemaMismatch(format!(
            "column {}: mismatched analyzer. self {} vs other {}",
            own.column, own_analysis, other_analysis
        )));
    }
    if own.positions != other.positions {
        return Err(BuildError::FTSSchemaMismatch(format!(
            "column {}: mismatched positions flag. self {} vs other {}",
            own.column, own.positions, other.positions
        )));
    }
    if own.stored != other.stored {
        return Err(BuildError::FTSSchemaMismatch(format!(
            "column {}: mismatched stored flag. self {} vs other {}",
            own.column, own.stored, other.stored
        )));
    }
    Ok(())
}

impl fmt::Debug for SuperfileBuilder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SuperfileBuilder")
            .field("id_column", &self.opts.id_column)
            .field("n_fts_columns", &self.opts.fts_columns.len())
            .field("n_vector_columns", &self.opts.vector_columns.len())
            .field("n_batches", &self.batches.len())
            .field("next_local_doc_id", &self.next_local_doc_id)
            .finish()
    }
}

/// Track the duration of different operations in
/// [`SuperfileBuilder::build_from_readers_fts_merge_to`]
#[derive(Default, Debug)]
struct FtsMergeTimings {
    read_parquet: Duration,
    write_parquet: Duration,
}

/// What a merge's copy builds besides the body, shared by every way of
/// copying the rows: the stable-id sidecar, streamed from the rows as they
/// are written, in the same order, so the merged file resolves `_id` from
/// it as a fresh build's does (dropped on the first batch missing the id
/// column, falling the file back to its Parquet id column); the merged
/// stats; whether the full-text index is rebuilt from the rows; the decode
/// window; and the time spent reading and writing.
struct MergeOut {
    id_sidecar: Option<PackedIdEncoder<BufWriter<NamedTempFile>>>,
    stats: SuperfileStats,
    reanalyze: bool,
    /// Whether the flag index is derived from the rows as they are written:
    /// in a re-analyzed merge, and in one with an input that holds no flag
    /// index or a stale one ([`BuilderOptions::derives_flags_for`]).
    flags: bool,
    window: DecodeWindow,
    timings: FtsMergeTimings,
}

/// Where a merge sends the rows it writes besides the body: whether they
/// hold the id column, so feed the sidecar and count as the output's rows;
/// the full-text columns to index from them, by their index among the
/// batch's columns, when the merge re-analyzes and they hold any; and the
/// doc id the next of them is written at.
struct PassFeed {
    holds_ids: bool,
    fts_here: Option<Vec<Option<usize>>>,
    doc: u32,
    flags: FlagFeed,
}

/// How a merge feeds the flag index ([`FLAGS_COLUMN`]) the rows it writes:
/// not at all (a merge that carries its postings, or a build without the
/// index); from each whole row as it is written; or, for a row group written
/// a range of columns at a time, pass by pass, each column's postings as its
/// pass is written and each row's count of true flags once the group's last
/// pass is ([`SuperfileBuilder::finish_flag_group`]).
#[derive(Clone, Copy)]
enum FlagFeed {
    Off,
    Rows,
    Pass { first_doc: u32 },
}

/// The stats of a batch a merge writes: with the rows counted and the id
/// range taken when the batch holds the id column, and its columns' stats
/// alone when it is a pass without it.
fn pass_stats(holds_ids: bool, batch: &RecordBatch) -> Result<SuperfileStats, BuildError> {
    match holds_ids {
        true => SuperfileStats::try_compute_from_record_batch(batch),
        false => Ok(SuperfileStats::of_columns(batch)),
    }
}

pub struct SuperfileBuilder {
    opts: BuilderOptions,
    /// Cached column indices for FTS columns, parallel to `opts.fts_columns`.
    /// `None` for an unstored column absent from `opts.schema` — the
    /// merge-source shape, where the column's postings arrive prebuilt
    /// via prebuilt postings instead of being tokenized from a batch.
    fts_col_idxs: Vec<Option<usize>>,
    /// The Parquet-bound shape: `opts.schema` minus unstored FTS
    /// columns. `opts.schema` stays the ingest contract (an unstored
    /// column's text must arrive to be indexed); this is what the body
    /// encoder writes and what readers see as the stored schema.
    parquet_schema: Arc<Schema>,
    /// Indices of the `opts.schema` fields kept in the Parquet body;
    /// `None` when every ingest column is stored (batches are pushed
    /// as-is, no projection).
    parquet_projection: Option<Vec<usize>>,
    /// Accumulated input batches, already projected to
    /// `parquet_schema`. Drained at `finish()`.
    batches: Vec<RecordBatch>,
    /// FtsBuilder accumulating tokens across every `add_batch`.
    /// `None` if `opts.fts_columns` is empty.
    fts_builder: Option<FtsBuilder>,
    /// VectorBuilder accumulating vectors across every `add_batch`.
    /// `None` if `opts.vector_columns` is empty.
    vec_builder: Option<VectorBuilder>,
    cell_posting_builder: Option<CellPostingBuilder>,
    /// Pre-built cell-IVF subsections for [`VectorLayout::MultiCellIvf`].
    /// When set, `finish` assembles a v2 multi-cell vector blob instead of
    /// running the streaming IVF builder.
    prebuilt_multi_cell: Option<Vec<(u32, MergedIvfSubsection)>>,
    /// Running local doc-id counter, increments with every row in
    /// every `add_batch`.
    next_local_doc_id: u32,
    /// What feeds the flag index, when the build has one.
    flags: Option<Arc<FlagColumns>>,
    /// Each row's count of true flags, summed pass by pass while a merge
    /// writes a row group a range of columns at a time: the row's length in
    /// the flag index, recorded once the group's last pass is written
    /// ([`Self::finish_flag_group`]). Four bytes a row of one group.
    flag_counts: Vec<u32>,
    /// Whether this build derives its flag index from the rows for every
    /// input, so carries none of the inputs' (a merge one of whose inputs
    /// holds none: see [`Self::carried_columns`]).
    flags_from_rows: bool,
}

impl SuperfileBuilder {
    /// Construct from options. Validates schema + names; returns
    /// `BuildError::*` on any inconsistency.
    pub fn new(opts: BuilderOptions) -> Result<Self, BuildError> {
        // 1. id_column must exist and be `Decimal128(38, 0)`.
        //    Precision 38 + scale 0 carries every 128-bit
        //    signed integer value without truncation; that's
        //    the type the supertable injects via its
        //    snowflake-shaped IdGenerator.
        let id_idx = opts
            .schema
            .index_of(&opts.id_column)
            .map_err(|_| BuildError::MissingIdColumn(opts.id_column.clone()))?;
        let id_field = opts.schema.field(id_idx);
        let expected = DataType::Decimal128(38, 0);
        if id_field.data_type() != &expected {
            return Err(BuildError::IdColumnWrongType(
                opts.id_column.clone(),
                format!("{:?}", id_field.data_type()),
            ));
        }

        // 2. Each FTS column present in the schema must be LargeUtf8, or a
        //    list of strings under the `keyword` analyzer without
        //    positions. A stored column must be present (its text both feeds the index
        //    and ships in Parquet). An unstored column may be absent —
        //    that's the merge-source shape, where the stored schema never
        //    had it and its postings are carried across prebuilt; when it
        //    IS present (ingest shape) it's tokenized and then dropped
        //    from the Parquet-bound rows.
        let fts_col_idxs = fts_column_positions(&opts.schema, &opts.fts_columns);
        for (fc, idx) in opts.fts_columns.iter().zip(&fts_col_idxs) {
            let idx = match *idx {
                Some(idx) => idx,
                None if !fc.stored || opts.body_omits.contains(&fc.column) => continue,
                None => return Err(BuildError::FtsColumnMissing(fc.column.clone())),
            };
            let f = opts.schema.field(idx);
            if is_string_list(f.data_type()) {
                if let Some(reason) = list_index_refusal(fc.analyzer, fc.positions) {
                    return Err(BuildError::FtsListColumn {
                        column: fc.column.clone(),
                        reason,
                    });
                }
            } else if f.data_type() != &DataType::LargeUtf8 {
                return Err(BuildError::FtsColumnMustBeLargeUtf8 {
                    column: fc.column.clone(),
                    actual: format!("{:?}", f.data_type()),
                });
            }
        }

        // The Parquet body keeps every ingest column except unstored FTS
        // columns, which exist only in the FTS blob, and the stored ones
        // null in every row of this file (`body_omits`).
        let dropped: HashSet<usize> = opts
            .fts_columns
            .iter()
            .zip(&fts_col_idxs)
            .filter(|(fc, _)| !fc.stored || opts.body_omits.contains(&fc.column))
            .filter_map(|(_, idx)| *idx)
            .collect();
        let (parquet_schema, parquet_projection) = if dropped.is_empty() {
            (Arc::clone(&opts.schema), None)
        } else {
            let kept: Vec<usize> = (0..opts.schema.fields().len())
                .filter(|i| !dropped.contains(i))
                .collect();
            let fields: Vec<Arc<Field>> = kept
                .iter()
                .map(|&i| Arc::clone(&opts.schema.fields()[i]))
                .collect();
            (Arc::new(Schema::new(fields)), Some(kept))
        };

        // 3. No reserved separator / prefix / duplication across the
        //    combined logical-name namespace (FTS + vector + any
        //    schema-name-vs-vector collision).
        let mut seen_logical: HashSet<&str> = HashSet::new();
        for fc in &opts.fts_columns {
            if fc.column != FLAGS_COLUMN {
                check_user_column_name(&fc.column)?;
            }
            if !seen_logical.insert(fc.column.as_str()) {
                return Err(BuildError::DuplicateLogicalName(fc.column.clone()));
            }
        }
        for vc in &opts.vector_columns {
            check_user_column_name(&vc.column)?;
            if !seen_logical.insert(vc.column.as_str()) {
                return Err(BuildError::DuplicateLogicalName(vc.column.clone()));
            }
            // Vector logical name must not collide with a schema column.
            if opts.schema.index_of(&vc.column).is_ok() {
                return Err(BuildError::DuplicateLogicalName(vc.column.clone()));
            }
        }

        // 4 + 5. Build each FTS column's analysis chain and wire up the
        //        unified FTS + vector sub-builders.
        let fts_builder = fts_builder_for(&opts)?;

        let (vec_builder, cell_posting_builder) = if opts.vector_columns.is_empty() {
            (None, None)
        } else if opts.vector_layout == VectorLayout::CellPosting {
            let mut cb = CellPostingBuilder::new();
            for vc in &opts.vector_columns {
                cb.register_column(vc.clone())?;
            }
            (None, Some(cb))
        } else if opts.vector_layout == VectorLayout::MultiCellIvf {
            // Multi-cell blobs are assembled from prebuilt cell IVFs at
            // finish time; no streaming VectorBuilder is needed.
            (None, None)
        } else {
            let mut vb = match &opts.scratch {
                Some(dir) => VectorBuilder::with_scratch(dir.clone())?,
                None => VectorBuilder::new(),
            };
            for vc in &opts.vector_columns {
                vb.register_column(vc.clone())?;
            }
            (Some(vb), None)
        };

        let flags = FlagColumns::of(&opts)?;
        Ok(Self {
            opts,
            fts_col_idxs,
            parquet_schema,
            parquet_projection,
            batches: Vec::new(),
            fts_builder,
            vec_builder,
            cell_posting_builder,
            prebuilt_multi_cell: None,
            next_local_doc_id: 0,
            flags,
            flag_counts: Vec::new(),
            flags_from_rows: false,
        })
    }

    /// Hand every FTS term's facts to `sink` as the blob is written, with
    /// its best `depth` documents by impact (see
    /// [`FtsBuilder::set_term_head_sink`]). No-op when the table has no
    /// text columns.
    pub(crate) fn set_term_head_sink(&mut self, sink: Box<dyn TermHeadSink>, depth: usize) {
        if let Some(fb) = self.fts_builder.as_mut() {
            fb.set_term_head_sink(sink, depth);
        }
    }

    /// A text-only accumulator with this builder's columns and analysis,
    /// in lane mode, for a lane of a build fed as its rows arrive (see
    /// [`Self::set_fts_lane_view`]).
    pub(crate) fn lane_builder(&self) -> Result<Option<FtsBuilder>, BuildError> {
        let mut lane = fts_builder_for(&self.opts)?;
        if let Some(fb) = lane.as_mut() {
            fb.set_lane_mode();
        }
        Ok(lane)
    }

    /// The scalar columns each batch handed to this builder must have.
    pub(crate) fn input_schema(&self) -> &Arc<Schema> {
        &self.opts.schema
    }

    /// [`Self::input_schema`] less the full-text columns the body leaves
    /// out ([`BuilderOptions::body_omits`]): the columns the file's
    /// statistics describe.
    pub(crate) fn stats_schema(&self) -> Arc<Schema> {
        if self.opts.body_omits.is_empty() {
            return Arc::clone(&self.opts.schema);
        }
        let fields: Vec<Arc<Field>> = self
            .opts
            .schema
            .fields()
            .iter()
            .filter(|f| !self.opts.body_omits.contains(f.name()))
            .cloned()
            .collect();
        Arc::new(Schema::new_with_metadata(
            fields,
            self.opts.schema.metadata().clone(),
        ))
    }

    /// Where each FTS column sits in a batch's schema, for
    /// [`index_fts_rows`] on a lane of this builder's rows.
    pub(crate) fn fts_column_indexes(&self) -> Vec<Option<usize>> {
        self.fts_col_idxs.clone()
    }

    /// What feeds this build's flag index, for [`index_fts_rows`] on a lane
    /// of its rows; `None` when it has none.
    pub(crate) fn flag_columns(&self) -> Option<Arc<FlagColumns>> {
        self.flags.clone()
    }

    /// Append `batch`'s rows to the body without indexing them: their
    /// postings arrive by another route, the lanes of a build fed as its
    /// rows arrived.
    pub(crate) fn add_rows_unindexed(&mut self, batch: &RecordBatch) -> Result<(), BuildError> {
        self.add_batch_inner(batch, &[], &[], false, false)
    }

    /// Hand the finish the commit's frozen lanes and which piece of them
    /// this builder's superfile is; see [`FtsBuilder::set_lane_view`]. The
    /// rows themselves go in through [`Self::add_rows_unindexed`], in row
    /// order.
    pub(crate) fn set_fts_lane_view(&mut self, lanes: Arc<FrozenLanes>, piece: usize) {
        if let Some(fb) = self.fts_builder.as_mut() {
            fb.set_lane_view(LaneView { lanes, piece });
        }
    }

    /// Override the FTS builder's in-RAM spill threshold (forwarded
    /// to [`FtsBuilder::set_spill_threshold_bytes`]). No-op if this
    /// `SuperfileBuilder` was constructed without any FTS columns.
    ///
    /// Primarily useful for tests that need to force the spill +
    /// streaming-dictionary finish path on a corpus too small to cross the
    /// default 256 MiB threshold; production callers should leave
    /// the default in place.
    /// Finish on the calling thread alone (see
    /// [`BuilderOptions::finish_serial`]): for a build that is itself one
    /// of many pool tasks running side by side.
    pub(crate) fn set_finish_serial(&mut self) {
        self.opts.finish_serial = true;
    }

    pub fn set_fts_spill_threshold_bytes(&mut self, threshold: usize) {
        if let Some(fb) = self.fts_builder.as_mut() {
            fb.set_spill_threshold_bytes(threshold);
        }
    }

    /// Append a `RecordBatch`. Its schema must match
    /// `opts.schema` field-for-field. `vectors[i]` is the flat f32
    /// buffer for `opts.vector_columns[i]`, length
    /// `batch.num_rows() * vector_columns[i].dim`.
    pub fn add_batch(&mut self, batch: &RecordBatch, vectors: &[&[f32]]) -> Result<(), BuildError> {
        self.add_batch_inner(batch, vectors, &[], true, true)
    }

    /// [`add_batch`](Self::add_batch) where a row may have no vector:
    /// `nulls[i]` marks which rows of `opts.vector_columns[i]` hold one
    /// (`None`: all of them). `vectors[i]` still has a slot for every row,
    /// as an Arrow `FixedSizeList` does; a null row's slot is never read. A
    /// row with no vector keeps its row position and gets no posting.
    pub fn add_batch_with_nulls(
        &mut self,
        batch: &RecordBatch,
        vectors: &[&[f32]],
        nulls: &[Option<&NullBuffer>],
    ) -> Result<(), BuildError> {
        if nulls.len() != self.opts.vector_columns.len() {
            return Err(BuildError::VectorSchemaMismatch(format!(
                "{} null buffers for {} vector columns",
                nulls.len(),
                self.opts.vector_columns.len()
            )));
        }
        self.add_batch_inner(batch, vectors, nulls, true, true)
    }

    /// [`add_batch`](Self::add_batch) body with the FTS feed selectable:
    /// ingest tokenizes the batch's text columns (`index_fts` true); the
    /// reader-merge path feeds prebuilt postings out of band and skips
    /// tokenization here, so a merge never re-tokenizes — and never
    /// silently under-indexes a column whose text isn't in the batch.
    /// `flags` derives the flag index ([`FLAGS_COLUMN`]) from the batch's
    /// boolean columns, with or without the text; a feed that carried the
    /// flag index's postings leaves it.
    fn add_batch_inner(
        &mut self,
        batch: &RecordBatch,
        vectors: &[&[f32]],
        nulls: &[Option<&NullBuffer>],
        index_fts: bool,
        flags: bool,
    ) -> Result<(), BuildError> {
        if !same_shape(&batch.schema(), &self.opts.schema) {
            return Err(BuildError::BatchSchemaMismatch {
                batch: batch.schema().to_string(),
                builder: self.opts.schema.to_string(),
            });
        }
        if vectors.len() != self.opts.vector_columns.len() {
            return Err(BuildError::VectorCountMismatch {
                expected: self.opts.vector_columns.len(),
                actual: vectors.len(),
            });
        }
        let n_rows = batch.num_rows() as u32;

        // Validate vector slice lengths up-front before mutating any state.
        for (i, vc) in self.opts.vector_columns.iter().enumerate() {
            let expected_total = (n_rows as usize) * vc.dim;
            if vectors[i].len() != expected_total {
                return Err(BuildError::VectorDimMismatch {
                    column: vc.column.clone(),
                    expected: expected_total,
                    actual: vectors[i].len(),
                });
            }
            if let Some(Some(n)) = nulls.get(i)
                && n.len() != n_rows as usize
            {
                return Err(BuildError::VectorSchemaMismatch(format!(
                    "null buffer of vector column {} has {} entries for {n_rows} rows",
                    vc.column,
                    n.len()
                )));
            }
        }
        // Whether row `row` of column `i` holds a vector.
        let present = |i: usize, row: usize| {
            nulls
                .get(i)
                .copied()
                .flatten()
                .is_none_or(|n| n.is_valid(row))
        };
        let any_absent = nulls.iter().flatten().any(|n| n.null_count() > 0);
        if any_absent && self.cell_posting_builder.is_some() {
            // The cell-posting layout indexes every row. A multi-cell build
            // takes its cells prebuilt, from the rows that have a vector.
            return Err(BuildError::VectorSchemaMismatch(
                "a cell-posting build holds a vector for every row".into(),
            ));
        }

        // Route FTS columns. Pull each column's LargeStringArray once.
        if index_fts {
            self.index_fts_batch(batch, n_rows, flags)?;
        } else if flags
            && let (Some(columns), Some(fb)) = (self.flags.as_deref(), self.fts_builder.as_mut())
        {
            columns.index(fb, batch, self.next_local_doc_id)?;
        }

        // Route vectors.
        if let Some(vb) = self.vec_builder.as_mut() {
            for (i, vc) in self.opts.vector_columns.iter().enumerate() {
                let dim = vc.dim;
                for row in 0..(n_rows as usize) {
                    if !present(i, row) {
                        vb.skip(i as u32)?;
                        continue;
                    }
                    let start = row * dim;
                    vb.add(i as u32, &vectors[i][start..start + dim])?;
                }
            }
        } else if let Some(cb) = self.cell_posting_builder.as_mut() {
            for (i, vc) in self.opts.vector_columns.iter().enumerate() {
                let dim = vc.dim;
                for row in 0..(n_rows as usize) {
                    let start = row * dim;
                    cb.add(i as u32, &vectors[i][start..start + dim])?;
                }
            }
        }

        self.next_local_doc_id += n_rows;
        self.push_parquet_batch(batch);
        Ok(())
    }

    /// Append a scalar-only batch (IDs without vector payloads). Used when the
    /// vector blob is supplied separately via a prebuilt IVF subsection.
    /// This method does not tokenize FTS columns, so callers must ensure the
    /// corresponding postings are supplied separately when the builder has FTS.
    pub(crate) fn add_batch_ids_only(&mut self, batch: &RecordBatch) -> Result<(), BuildError> {
        if !same_shape(&batch.schema(), &self.opts.schema) {
            return Err(BuildError::BatchSchemaMismatch {
                batch: batch.schema().to_string(),
                builder: self.opts.schema.to_string(),
            });
        }
        let n_rows = batch.num_rows() as u32;
        self.next_local_doc_id += n_rows;
        self.push_parquet_batch(batch);
        Ok(())
    }

    /// Push a validated ingest batch onto the Parquet-bound accumulator,
    /// projected down to `parquet_schema` (drops unstored FTS columns).
    /// Identity-shape builders push the batch as-is — an `Arc` bump per
    /// column, no copy.
    fn push_parquet_batch(&mut self, batch: &RecordBatch) {
        let stored = match &self.parquet_projection {
            Some(kept) => batch
                .project(kept)
                .expect("projection indices are derived from the validated schema"),
            None => batch.clone(),
        };
        // Rewrapped under the builder's own Parquet schema, which carries
        // the field ids: the caller's batch was checked to have the same
        // shape and need not carry any metadata of its own.
        let stored =
            RecordBatch::try_new(Arc::clone(&self.parquet_schema), stored.columns().to_vec())
                .expect("same shape as the validated batch, differing only in field metadata");
        self.batches.push(stored);
    }

    /// Index FTS text columns from `batch` starting at `self.next_local_doc_id`.
    /// Null cells index as empty strings so doc_lengths stay aligned with Parquet.
    fn index_fts_batch(
        &mut self,
        batch: &RecordBatch,
        n_rows: u32,
        flags: bool,
    ) -> Result<(), BuildError> {
        index_fts_batch_at(
            &mut self.fts_builder,
            &self.opts,
            &self.fts_col_idxs,
            self.flags.as_deref().filter(|_| flags),
            batch,
            n_rows,
            self.next_local_doc_id,
        )
    }

    /// Which of the output's full-text columns `scope` carries from
    /// `reader`: all it names, less the flag index where it is derived from
    /// the rows instead ([`BuilderOptions::derives_flags_for`]).
    fn carried_columns(&self, reader: &SuperfileReader, scope: CarryScope) -> Vec<bool> {
        let derive = self.flags_from_rows || self.opts.derives_flags_for(reader);
        self.opts
            .fts_columns
            .iter()
            .map(|c| scope.carries(c) && !(derive && c.column == FLAGS_COLUMN))
            .collect()
    }

    /// Carry an input superfile's existing FTS postings into this builder,
    /// restricted to the columns selected by `scope`.
    ///
    /// Only a rebuild that re-analyzes some columns needs this: it carries
    /// the ones it cannot re-analyze and leaves the rest for the caller to
    /// tokenize. Every merge carries everything and takes the entry point
    /// above.
    pub(crate) fn carry_fts_from_reader_scoped(
        &mut self,
        reader: &SuperfileReader,
        deleted: Option<&RoaringBitmap>,
        scope: CarryScope,
    ) -> Result<(), BuildError> {
        if let Some(remap) = self.carry_fts_doc_lengths(reader, deleted, scope)? {
            self.carry_fts_postings_with_remap_scoped(reader, &remap, scope)?;
        }
        Ok(())
    }

    /// The ordinary carry path preserves arrival order: surviving input rows
    /// map to dense output IDs beginning at `base`. A reordered merge computes
    /// its own row-to-document mapping and scatters document lengths separately.
    fn carry_fts_doc_lengths(
        &mut self,
        reader: &SuperfileReader,
        deleted: Option<&RoaringBitmap>,
        scope: CarryScope,
    ) -> Result<Option<Vec<Option<FtsDocId>>>, BuildError> {
        // Config compatibility first, before any early return — a
        // presence or per-column mismatch must fail loud, never carry
        // partially (see `check_fts_carry_compat`).
        let remote_cfg = reader
            .fts()
            .map(|f| f.fts_columns_config().collect::<Vec<_>>());
        self.opts.check_fts_carry_compat(remote_cfg.as_deref())?;
        let Some(fts) = reader.fts() else {
            return Ok(None);
        };
        if self.fts_builder.is_none() {
            return Ok(None);
        }
        // Map each input-local doc id to its output doc id. Survivors get
        // dense ids `base + rank`; deleted docs map to `None`. `rank` walks
        // local ids in order skipping tombstones, so it ends at the
        // surviving row count — the same count and order as the caller's
        // Parquet-bound batch.
        let base = self.next_local_doc_id;
        let (remap_by_row, n_kept) = survivor_rows(fts.n_docs(), deleted, base);
        // Postings and lengths are keyed by the input's doc ids, which are
        // its rows only when it kept arrival order.
        let remap = remap_by_blob_id(fts, &remap_by_row)?;
        // This carry appends in arrival order, so an output row is the
        // doc id the output blob stores it under. The reordering merge
        // is the path where the two part company, and it converts
        // through the chosen order instead.
        let remap: Vec<Option<FtsDocId>> = remap
            .iter()
            .map(|o| o.map(|row| FtsDocId::new(row.get())))
            .collect();

        // The lengths are read in the input's own id order and belong at
        // the output's, so they are placed rather than filtered in input
        // order: on an input that stores its documents under an order of
        // its own the two are different sequences. This input fills the
        // window of the output starting at `base`.
        let n_fts_columns = self.opts.fts_columns.len();
        // A column being re-analyzed, or derived, recomputes its lengths
        // from the rows, so carrying the input's would double-count it; and
        // the input may not hold a derived flag index at all.
        let carries = self.carried_columns(reader, scope);
        let mut kept: Vec<Vec<u32>> = vec![vec![0; n_kept as usize]; n_fts_columns];
        scatter_doc_lengths(fts, &remap, base, "fts merge", &carries, &mut kept)?;
        let fb = self.fts_builder.as_mut().expect("checked Some above");
        for (col, lengths) in kept.iter().enumerate() {
            if carries[col] {
                fb.append_prebuilt_doc_lengths(col as u32, lengths);
            }
        }
        Ok(Some(remap))
    }

    /// Stream one input's prebuilt postings into this builder's FTS
    /// accumulator with input-local doc ids remapped through `remap`
    /// (`None` = dropped row). Doc-lengths are NOT handled here — a
    /// non-monotonic remap (the multi-cell merge's stable-id reorder)
    /// must scatter them into output order itself, and must also force
    /// the spilled accumulator first
    /// ([`Self::set_fts_spill_threshold_bytes`] to 0): the spilled
    /// finish sorts triples by `(term, doc)`, so feed order doesn't
    /// matter there, while the in-RAM accumulator preserves insertion
    /// order and requires per-term ascending doc ids.
    #[cfg(test)]
    fn carry_fts_postings_with_remap(
        &mut self,
        reader: &SuperfileReader,
        remap: &[Option<FtsDocId>],
    ) -> Result<(), BuildError> {
        self.carry_fts_postings_with_remap_scoped(reader, remap, CarryScope::AllColumns)
    }

    /// Carry an input's prebuilt FTS postings into this builder, remapping
    /// input-local document IDs through `remap`.
    ///
    /// `None` entries drop postings for deleted or otherwise excluded rows.
    /// The caller is responsible for placing document lengths in output order.
    fn carry_fts_postings_with_remap_scoped(
        &mut self,
        reader: &SuperfileReader,
        remap: &[Option<FtsDocId>],
        scope: CarryScope,
    ) -> Result<(), BuildError> {
        // Validate compatibility before carrying any postings, including when
        // this method is called independently of carry_fts_from_reader_scoped.
        let remote_cfg = reader
            .fts()
            .map(|f| f.fts_columns_config().collect::<Vec<_>>());
        self.opts.check_fts_carry_compat(remote_cfg.as_deref())?;
        let Some(fts) = reader.fts() else {
            return Ok(());
        };
        // An input that stores its documents under an order of its own
        // hands its postings over in that order, so the output ids they
        // land on do not rise, and a posting list has to. Only the
        // spilled accumulator sorts its triples before emitting; one byte
        // is the smallest threshold that forces it, and zero is rejected
        // as a configuration error. Every caller that carries postings
        // reaches this, which is what keeps the re-index build correct on
        // a reordered input as well as the merge.
        if fts.has_doc_map() {
            self.set_fts_spill_threshold_bytes(1);
        }
        let carries = self.carried_columns(reader, scope);
        for (column_id, carried) in (0u32..).zip(carries) {
            if !carried {
                continue;
            }
            let fb = self
                .fts_builder
                .as_mut()
                .ok_or(BuildError::BatchReadError)?;
            // `for_each_term_posting` surfaces read errors as `FtsError`;
            // a builder push error is a `BuildError`, so capture it out of
            // band and re-raise after the walk (the sentinel `FtsError`
            // only stops iteration).
            let mut push_err: Option<BuildError> = None;
            let walk = fts.for_each_term_posting(column_id, |term, local_doc, tf, positions| {
                let Some(out_doc) = remap[local_doc as usize] else {
                    return Ok(());
                };
                let term_str = from_utf8(term).map_err(|_| {
                    FtsError::Read(ReadError::Malformed(
                        "non-utf8 term in FTS merge input".into(),
                    ))
                })?;
                // `remap` already names the output blob's doc ids: the
                // reordering merge converts through the chosen order and
                // the arrival-order carries convert from the row, so
                // nothing is left to translate here.
                if let Err(e) =
                    fb.add_prebuilt_term_posting(column_id, term_str, out_doc, tf, positions)
                {
                    push_err = Some(e);
                    return Err(FtsError::Read(ReadError::Malformed(
                        "prebuilt push aborted".into(),
                    )));
                }
                Ok(())
            });
            if let Some(e) = push_err {
                return Err(e);
            }
            walk.map_err(|e| {
                BuildError::Io(Error::other(format!(
                    "fts merge column {column_id}: posting walk failed: {e}"
                )))
            })?;
        }
        Ok(())
    }

    /// Inject a byte-spliced IVF subsection for compaction merge.
    pub(crate) fn set_prebuilt_ivf_subsection(
        &mut self,
        column_id: u32,
        subsection: MergedIvfSubsection,
    ) -> Result<(), BuildError> {
        let vb = self
            .vec_builder
            .as_mut()
            .ok_or_else(|| BuildError::VectorSchemaMismatch("no vector builder".into()))?;
        vb.set_prebuilt_subsection(column_id, subsection)?;
        Ok(())
    }

    /// Inject many complete cell-IVF subsections for a multi-cell packed
    /// superfile ([`VectorLayout::MultiCellIvf`]). Cells must be unique and
    /// will be sorted by `cell_id` at finish.
    pub(crate) fn set_prebuilt_multi_cell_ivfs(
        &mut self,
        mut cells: Vec<(u32, MergedIvfSubsection)>,
    ) -> Result<(), BuildError> {
        if self.opts.vector_layout != VectorLayout::MultiCellIvf {
            return Err(BuildError::VectorSchemaMismatch(
                "set_prebuilt_multi_cell_ivfs requires MultiCellIvf layout".into(),
            ));
        }
        if cells.is_empty() {
            return Err(BuildError::VectorSchemaMismatch(
                "multi-cell pack requires at least one cell IVF".into(),
            ));
        }
        let configured_codec = self
            .opts
            .vector_columns
            .first()
            .ok_or(BuildError::VectorReadError)?
            .rerank_codec;
        let expected_codec = if configured_codec.is_ivf_mergeable() {
            configured_codec
        } else {
            RerankCodec::Sq8Residual
        };
        if cells
            .iter()
            .any(|(_, subsection)| subsection.rerank_codec != expected_codec)
        {
            return Err(BuildError::VectorSchemaMismatch(
                "multi-cell subsection codec does not match builder options".into(),
            ));
        }
        cells.sort_unstable_by_key(|(cell, _)| *cell);
        for w in cells.windows(2) {
            if w[0].0 == w[1].0 {
                return Err(BuildError::VectorSchemaMismatch(format!(
                    "duplicate cell_id {} in multi-cell pack",
                    w[0].0
                )));
            }
        }
        self.prebuilt_multi_cell = Some(cells);
        Ok(())
    }

    /// A standalone merge: the output averages document length over its
    /// own documents. A table's compaction uses the `_to` variant with the
    /// table's length totals, so the merged file bakes the table-wide
    /// average over everything that remains beside it.
    ///
    /// Merge Sq8 IVF superfiles without fp32 corpus decode — byte-splices
    /// per-cluster IVF blocks, drops tombstoned rows and remaps doc ids.
    pub fn build_from_sq8_ivf_readers(
        readers: &[(Arc<SuperfileReader>, Option<Arc<RoaringBitmap>>)],
    ) -> Result<(Vec<u8>, SuperfileStats), BuildError> {
        let mut buf = Vec::new();
        let inputs = same_shape_inputs(readers);
        let base = BuilderOptions::new_from_reader(
            &inputs.first().ok_or(BuildError::BatchReadError)?.reader,
        );
        let stats = Self::build_from_sq8_ivf_readers_to(&inputs, base, &mut buf)?;
        Ok((buf, stats))
    }

    /// Streaming counterpart of
    /// [`build_from_sq8_ivf_readers`](Self::build_from_sq8_ivf_readers): writes
    /// the merged superfile to `output` instead of returning a `Vec<u8>`, so
    /// the compaction caller can stream to a temp file.
    #[cfg_attr(
        feature = "detailed-tracing",
        tracing::instrument(name = "sq8_merge", skip_all, fields(inputs = inputs.len()))
    )]
    pub(crate) fn build_from_sq8_ivf_readers_to<W: Write>(
        inputs: &[MergeInput],
        base: BuilderOptions,
        output: W,
    ) -> Result<SuperfileStats, BuildError> {
        let builder_opts = merge_builder_opts(inputs, base)?;
        let mut superfile_builder = SuperfileBuilder::new(builder_opts)?;

        let first = &inputs.first().ok_or(BuildError::BatchReadError)?.reader;
        let vec_col = first
            .vec()
            .and_then(|v| v.vector_columns_config().next())
            .ok_or_else(|| BuildError::VectorReadError)?;
        if !vec_col.rerank_codec.is_ivf_mergeable() {
            return Err(BuildError::VectorReadError);
        }
        let column = vec_col.name.clone();

        let mut rows_of: Vec<Vec<Option<RowId>>> = Vec::with_capacity(inputs.len());
        let mut n_out_docs = 0u32;
        let mut merge_inputs: Vec<(&VectorReader, &str, u32, u32, Option<Arc<RoaringBitmap>>)> =
            Vec::with_capacity(inputs.len());
        for input in inputs {
            let (reader, deleted) = (&input.reader, &input.deleted);
            let n_local = reader
                .fts()
                .map_or(reader.n_docs() as u32, |fts| fts.n_docs());
            let (rows, kept) = survivor_rows(n_local, deleted.as_deref(), n_out_docs);
            let local_base = n_out_docs;
            n_out_docs += kept;
            rows_of.push(rows);
            let v = reader.vec().ok_or(BuildError::VectorReadError)?;
            merge_inputs.push((v, column.as_str(), local_base, n_local, deleted.clone()));
        }

        let merged_sub = merge_sq8_ivf_subsections(&merge_inputs)?;
        superfile_builder.set_prebuilt_ivf_subsection(0, merged_sub)?;

        let stats = Self::merge_rows_to(
            superfile_builder,
            inputs,
            rows_of,
            n_out_docs,
            PostingMerge::TermByTerm,
            MergeRows::InputOrder,
            output,
        )?;
        Ok(stats)
    }

    /// A standalone merge: the output averages document length over its
    /// own documents. A table's compaction uses the `_to` variant with the
    /// table's length totals, so the merged file bakes the table-wide
    /// average over everything that remains beside it.
    ///
    /// Merge multi-cell (v2) Sq8 IVF superfiles **per global cell id**, then
    /// repack into one multi-cell output. Never flattens different cells into
    /// one IVF. Parquet `_id` rows follow cell-directory order (same as drain).
    ///
    /// Tombstones (file-local doc ids) drop rows before the per-cell rebuild;
    /// empty tombstones use the byte-splice path.
    pub fn build_from_multi_cell_sq8_ivf_readers(
        readers: &[(Arc<SuperfileReader>, Option<Arc<RoaringBitmap>>)],
        superseded_per_reader: &[BTreeSet<u32>],
    ) -> Result<(Vec<u8>, SuperfileStats), BuildError> {
        let mut buf = Vec::new();
        let inputs = same_shape_inputs(readers);
        let base = BuilderOptions::new_from_reader(
            &inputs.first().ok_or(BuildError::BatchReadError)?.reader,
        );
        let stats = Self::build_from_multi_cell_sq8_ivf_readers_to(
            &inputs,
            superseded_per_reader,
            base,
            &mut buf,
        )?;
        Ok((buf, stats))
    }

    /// Streaming counterpart of
    /// [`build_from_multi_cell_sq8_ivf_readers`](Self::build_from_multi_cell_sq8_ivf_readers):
    /// writes the merged superfile to `output` instead of returning a `Vec<u8>`.
    #[cfg_attr(
        feature = "detailed-tracing",
        tracing::instrument(
            name = "multi_cell_merge",
            skip_all,
            fields(
                inputs = inputs.len(),
                tombstones = tracing::field::Empty,
                splice_cells = tracing::field::Empty,
                rebuild_cells = tracing::field::Empty,
            )
        )
    )]
    pub(crate) fn build_from_multi_cell_sq8_ivf_readers_to<W: Write>(
        inputs: &[MergeInput],
        superseded_per_reader: &[BTreeSet<u32>],
        base: BuilderOptions,
        output: W,
    ) -> Result<SuperfileStats, BuildError> {
        let builder_opts = merge_builder_opts(inputs, base)?;
        if builder_opts.vector_layout != VectorLayout::MultiCellIvf {
            return Err(BuildError::VectorSchemaMismatch(
                "build_from_multi_cell_sq8_ivf_readers requires multi-cell inputs".into(),
            ));
        }
        let scalar_schema = builder_opts.schema.clone();
        let id_column = builder_opts.id_column.clone();
        let vec_cfg = builder_opts
            .vector_columns
            .first()
            .cloned()
            .ok_or(BuildError::VectorReadError)?;
        let mut superfile_builder = SuperfileBuilder::new(builder_opts)?;
        let scratch = superfile_builder.opts.scratch_dir();

        let any_tombstones = inputs
            .iter()
            .any(|input| input.deleted.as_ref().is_some_and(|b| !b.is_empty()));

        record("tombstones", any_tombstones);
        // One span per merged cell: whether it spliced or rebuilt, and (for a
        // rebuild) the cell builder's phase timings, which it records here.
        // Without `detailed-tracing` the span takes no fields.
        #[cfg_attr(not(feature = "detailed-tracing"), allow(unused_variables))]
        let cell_span = |cell_id: u32, fragments: usize, rows: usize| {
            detail_span!(
                "merge_cell",
                cell = cell_id,
                fragments = fragments,
                rows = rows,
                path = tracing::field::Empty,
                sample_ms = tracing::field::Empty,
                train_ms = tracing::field::Empty,
                n_cent = tracing::field::Empty,
                bucket_ms = tracing::field::Empty,
                write_ms = tracing::field::Empty,
                crc_ms = tracing::field::Empty,
            )
        };
        let read_span = detail_span!("multi_cell_merge.read_inputs").entered();
        // Each input's packed cells: `None` for a file none of whose rows
        // has a vector, which brings rows and no cells.
        let packed: Vec<Option<&VectorReader>> = inputs
            .iter()
            .map(|input| packed_cells_of(&input.reader))
            .collect::<Result<_, _>>()?;
        // Where each surviving row's stable id is: its input and file row.
        // Only the id column is read; the rows themselves are read a row
        // group of the output at a time, in the order the cells give them.
        // The hidden index's rows are its ids alone, built from the cells'
        // order, so it reads them only to index text. Its inputs may hold an
        // id twice, a split cell's and its replacement's: the first claims
        // it, as the cells' order claims it once.
        let id_only = scalar_schema.fields().len() == 1;
        let location = match (id_only, superfile_builder.fts_builder.is_some()) {
            (false, _) => Some(stable_id_locations(inputs, &id_column, true)?),
            (true, true) => Some(stable_id_locations(inputs, &id_column, false)?),
            (true, false) => None,
        };
        drop(read_span);

        let mut packed_cells: Vec<(u32, MergedIvfSubsection)> = Vec::new();
        let mut all_stable_ids: Vec<i128> = Vec::new();

        // Each cell's fragments. A cell's bytes are read when its turn comes, so
        // the merge holds one cell at a time.
        let mut by_cell: HashMap<u32, Vec<CellFragment<'_>>> = HashMap::new();
        for (reader_idx, input) in inputs.iter().enumerate() {
            let Some(reader) = packed[reader_idx] else {
                continue;
            };
            let superseded = superseded_per_reader.get(reader_idx);
            let columns: Vec<&ColumnReader> = reader.vector_columns_config().collect();
            let mut next_doc = 0u32;
            for (slot, &cell_id) in reader.packed_cell_ids().iter().enumerate() {
                let n_docs = columns.get(slot).ok_or(BuildError::VectorReadError)?.n_docs;
                let first_doc = next_doc;
                next_doc = next_doc.saturating_add(n_docs);
                // A superseded cell's rows live in its replacement's file.
                if superseded.is_some_and(|s| s.contains(&cell_id)) {
                    continue;
                }
                let deleted = input.deleted.as_deref();
                let n_deleted =
                    deleted.map_or(0, |d| d.range_cardinality(first_doc..next_doc)) as usize;
                let fragment = CellFragment {
                    reader,
                    slot,
                    first_doc,
                    deleted: deleted.filter(|_| n_deleted > 0),
                    n_live: n_docs as usize - n_deleted,
                };
                if fragment.n_live > 0 {
                    by_cell.entry(cell_id).or_default().push(fragment);
                }
            }
        }

        // [optmerge] per-phase split: cells taking the cheap byte-splice
        // (I/O + memcpy) vs the full decode/re-cluster/re-encode rebuild, and
        // the wall in each. Gated, off by default.
        let __merge_timers = global().diagnostics.optimize_phase_timers;
        let mut __splice_cells = 0usize;
        let mut __rebuild_cells = 0usize;
        let mut __splice_ns: u128 = 0;
        let mut __rebuild_ns: u128 = 0;
        let merge_span = Span::current();
        let merge_cell =
            |cell_id: u32, sources: &[CellFragment<'_>]| -> Result<MergedCell, BuildError> {
                let mut fragments = sources
                    .iter()
                    .map(|f| f.reader.sq8_ivf_merge_input_at(f.slot, 0))
                    .collect::<Result<Vec<Sq8IvfMergeInput>, BuildError>>()?;
                let merged_docs: usize = sources.iter().map(|f| f.n_live).sum();
                // A cell that lost rows is reclustered: joining clusters copies every row.
                let any_deleted = sources.iter().any(|f| f.deleted.is_some());
                let _span = merge_span
                    .in_scope(|| cell_span(cell_id, sources.len(), merged_docs))
                    .entered();
                let __mt = std::time::Instant::now();
                let parsed: Vec<&Sq8IvfMergeInput> = fragments.iter().collect();
                let splice = !any_deleted && splice_compatible(&parsed, merged_docs);
                // A rebuilt cell keeps its fragments' codec: the table's own codec may
                // be one the cell build cannot write (fp32), which hidden cells never hold.
                let rebuild_cfg = VectorConfig {
                    rerank_codec: parsed[0].rerank_codec,
                    ..vec_cfg.clone()
                };
                record("path", if splice { "splice" } else { "rebuild" });
                if splice {
                    let mut doc_base = 0u32;
                    for inp in &mut fragments {
                        inp.doc_id_offset = doc_base;
                        doc_base = doc_base.saturating_add(inp.n_docs);
                    }
                    let merged = merge_sq8_ivf_subsections_from_parsed(&fragments, Some(&scratch))?;
                    let cell_ids_col = stable_ids_in_merged_local_order(&fragments)?;
                    if cell_ids_col.len() != merged.n_docs as usize {
                        return Err(BuildError::VectorSchemaMismatch(format!(
                            "cell {cell_id}: stable_ids len {} != merged n_docs {}",
                            cell_ids_col.len(),
                            merged.n_docs
                        )));
                    }
                    return Ok(MergedCell {
                        merged,
                        stable_ids: cell_ids_col,
                        reclustered: false,
                        took: __mt.elapsed(),
                    });
                }
                let joined = match any_deleted {
                    true => None,
                    false => splice_shared_clusters(&parsed, Some(&scratch))?,
                };
                if let Some((merged, cell_ids_col)) = joined {
                    record("path", "join");
                    return Ok(MergedCell {
                        merged,
                        stable_ids: cell_ids_col,
                        reclustered: false,
                        took: __mt.elapsed(),
                    });
                }
                // Reached when the sources do not share their centroids (a small
                // delta drain merging into a larger base, or fragments trained
                // apart) OR share them but their union no longer fits that width.
                // Byte-splice is positional per cluster, so recluster this cell to the
                // fine-run byte target re-derived from the merged row count.
                let (merged, stable_ids) =
                    recluster_cell_on_disk(rebuild_cfg, cell_id, sources, merged_docs, &scratch)?;
                Ok(MergedCell {
                    merged,
                    stable_ids,
                    reclustered: true,
                    took: __mt.elapsed(),
                })
            };
        // Cells merge in parallel, a group at a time, and are kept in cell order.
        let mut cells: Vec<(u32, Vec<CellFragment<'_>>)> = by_cell.into_iter().collect();
        cells.sort_unstable_by_key(|(cell_id, _)| *cell_id);
        let live_rows = |(_, sources): &(u32, Vec<CellFragment<'_>>)| {
            sources.iter().map(|f| f.n_live).sum::<usize>()
        };
        let mut rest = cells.as_slice();
        while !rest.is_empty() {
            let (group, after) = rest.split_at(parallel_cells(rest.iter().map(live_rows)));
            let merged = group
                .par_iter()
                .map(|(cell_id, sources)| merge_cell(*cell_id, sources))
                .collect::<Result<Vec<_>, _>>()?;
            for ((cell_id, _), cell) in group.iter().zip(merged) {
                all_stable_ids.extend_from_slice(&cell.stable_ids);
                packed_cells.push((*cell_id, cell.merged));
                match cell.reclustered {
                    true => {
                        __rebuild_ns += cell.took.as_nanos();
                        __rebuild_cells += 1;
                    }
                    false => {
                        __splice_ns += cell.took.as_nanos();
                        __splice_cells += 1;
                    }
                }
            }
            rest = after;
        }
        record("splice_cells", __splice_cells);
        record("rebuild_cells", __rebuild_cells);
        if __merge_timers {
            eprintln!(
                "[optmerge] cells splice {} ({:.1}s)  rebuild {} ({:.1}s)",
                __splice_cells,
                __splice_ns as f64 / 1e9,
                __rebuild_cells,
                __rebuild_ns as f64 / 1e9,
            );
        }

        // Each output row's input and file row, in the packed-cell order. A
        // row of a superseded cell is in no cell here, and its replacement
        // claims its id; each id is claimed once. The hidden index's rows
        // may outnumber its cells' ids, a split cell's rows among them. A
        // user row with no vector is in no cell: those rows follow the
        // cells' rows, as they followed them in their inputs.
        let gather: Vec<(u32, u32)> = match location {
            Some(location) if !id_only => {
                let first_without_vector: Vec<u32> = inputs
                    .iter()
                    .zip(&packed)
                    .map(|(input, packed)| first_row_without_vector(&input.reader, *packed))
                    .collect();
                gather_cells_then_rows_without_vectors(
                    location,
                    &all_stable_ids,
                    &first_without_vector,
                )?
            }
            Some(location) => gather_in_id_order(location, &all_stable_ids, false)?,
            None => Vec::new(),
        };
        if packed_cells.is_empty() && gather.len() <= all_stable_ids.len() {
            // Every input cell was dropped (all tombstoned, or all superseded by
            // an in-place cell split), and no row without a vector is left.
            // Return an empty (0-doc) result — the same shape
            // `build_from_readers` yields when every row is deleted — so it
            // flows through `prepare_superfile` -> None -> NoDocsToBuild and the
            // compaction caller reclaims the dead inputs (removes them, writes no
            // replacement), instead of a hard schema error.
            return Ok(SuperfileStats::from_children(&[]));
        }

        // Each input document's output row, for the full-text index.
        let rows_of = match superfile_builder.fts_builder.is_some() {
            true => {
                let mut rows_of: Vec<Vec<Option<RowId>>> = inputs
                    .iter()
                    .map(|input| {
                        let n_local = input
                            .reader
                            .fts()
                            .map_or(input.reader.n_docs() as u32, |fts| fts.n_docs());
                        vec![None; n_local as usize]
                    })
                    .collect();
                for (row, &(i, file_row)) in gather.iter().enumerate() {
                    let slot = rows_of[i as usize]
                        .get_mut(file_row as usize)
                        .ok_or(BuildError::BatchReadError)?;
                    *slot = Some(RowId::new(row as u32));
                }
                rows_of
            }
            false => Vec::new(),
        };

        // With no cell left, the output's rows all lack a vector and it is
        // packed with none ([`packed_cell_ids_kv`]).
        if !packed_cells.is_empty() {
            superfile_builder.set_prebuilt_multi_cell_ivfs(packed_cells)?;
        }
        let n_out_rows = if id_only {
            all_stable_ids.len()
        } else {
            gather.len()
        };
        let rows = match id_only {
            // The hidden index's rows are its ids alone, built from the order.
            true => {
                let batches = scalar_batches_in_stable_id_order(&scalar_schema, &all_stable_ids)?;
                let stats = batches
                    .iter()
                    .map(SuperfileStats::try_compute_from_record_batch)
                    .collect::<Result<Vec<_>, _>>()?;
                MergeRows::Held(batches, stats)
            }
            false => MergeRows::Gathered(gather),
        };

        let mut stats = Self::merge_rows_to(
            superfile_builder,
            inputs,
            rows_of,
            n_out_rows as u32,
            PostingMerge::TermByTerm,
            rows,
            output,
        )?;

        if id_only {
            // Hidden ID-only index: superseded parent cells must not be
            // double-counted alongside their replacement children.
            stats.n_docs = all_stable_ids.len() as u64;
            stats.id_min = all_stable_ids.iter().copied().min().unwrap_or(0);
            stats.id_max = all_stable_ids.iter().copied().max().unwrap_or(0);
        }

        Ok(stats)
    }

    /// Add all data (Parquet + fts + vectors) from another [`SuperfileReader`] to this builder.
    ///
    /// Extracts the record batch and vectors from the reader and adds them via
    /// [`Self::add_batch`]. This is useful for merging superfiles or copying data
    /// between builders.
    ///
    /// **Requirements:**
    /// - The reader's vector indexes must use the **Fp32 codec**. Other codecs
    ///   (Sq8Residual, RabitqOnly) will fail with `BuildError::VectorReadError`.
    /// - Vector column names and dimensions in the reader must match those in
    ///   `self.opts.vector_columns` in the exact same order. Mismatches will
    ///   return `BuildError::VectorDimMismatch` error.
    ///
    /// **Memory:** Loads the reader's entire vector dataset into memory at once.
    /// For very large superfiles, consider the memory overhead.
    ///
    /// # Errors
    ///
    /// Returns `BuildError::BatchReadError` if reading the record batch fails.
    ///
    /// Returns `BuildError::VectorReadError` if reading vectors fails
    /// (e.g., codec is not Fp32).
    ///
    /// Returns `BuildError::VectorDimMismatch` if vector index names or
    /// dimensions don't match the builder's configuration.
    pub fn add_batch_from_reader(
        &mut self,
        reader: &SuperfileReader,
        deleted_docs_bitmap: Option<Arc<RoaringBitmap>>,
    ) -> Result<SuperfileStats, BuildError> {
        self.add_batch_from_reader_scoped(reader, deleted_docs_bitmap, None, CarryScope::AllColumns)
    }

    /// As [`Self::add_batch_from_reader`], but `scope` decides which FTS
    /// columns are copied across and which are left to be re-analyzed
    /// from the batch's own text.
    ///
    /// With [`CarryScope::UnstoredOnly`] the two halves compose exactly:
    /// the carry copies the columns whose text is gone, and the batch
    /// append tokenizes the ones still present — `index_fts_batch` skips
    /// any column absent from the schema, which is precisely the set the
    /// carry handled.
    /// The output column, if any, whose postings this input holds and
    /// which re-analysis cannot rebuild: one whose text is not stored, so
    /// neither the batch nor the carry can supply its terms. A column the
    /// input does not hold has nothing to lose, and a stored one is
    /// rebuilt from its text.
    fn unrebuildable_column(&self, reader: &SuperfileReader) -> Option<String> {
        let held: Vec<&ColumnMeta> = reader
            .fts()
            .map(|fts| fts.fts_columns_config().collect())
            .unwrap_or_default();
        self.opts
            .fts_columns
            .iter()
            // The flag index is derived from the rows' boolean columns, so a
            // re-analysis rebuilds it like any stored column.
            .filter(|c| !c.stored && c.column != FLAGS_COLUMN)
            .find(|c| {
                let id = self.opts.field_id_of_column(&c.column);
                held.iter().any(|other| match (id, other.field_id) {
                    (Some(own), Some(other)) => own == other,
                    _ => c.column == other.name,
                })
            })
            .map(|c| c.column.clone())
    }

    /// Refuse to re-analyze `reader` when a column's terms would be lost.
    /// Re-analysis reads each column's text from the batch, and an
    /// index-only column has none there — carrying its postings is what
    /// re-analysis already ruled out — so the output would be missing that
    /// column's terms with nothing to say so. The text itself is the only
    /// source left.
    fn check_rebuildable(&self, reader: &SuperfileReader) -> Result<(), BuildError> {
        match self.unrebuildable_column(reader) {
            Some(column) => Err(BuildError::FTSSchemaMismatch(format!(
                "column {column}: its postings cannot be carried from this file and its text is \
                 not stored, so they cannot be rebuilt here; re-ingest the column's text"
            ))),
            None => Ok(()),
        }
    }

    pub(crate) fn add_batch_from_reader_scoped(
        &mut self,
        reader: &SuperfileReader,
        deleted_docs_bitmap: Option<Arc<RoaringBitmap>>,
        adapter: Option<&FileSchemaMap>,
        scope: CarryScope,
    ) -> Result<SuperfileStats, BuildError> {
        if scope != CarryScope::Reanalyze {
            self.opts.check_fts_carry_compat(
                reader
                    .fts()
                    .map(|f| f.fts_columns_config().collect::<Vec<_>>())
                    .as_deref(),
            )?;
        } else {
            self.check_rebuildable(reader)?;
        }
        let batches = adapted_batches(
            reader,
            deleted_docs_bitmap.clone(),
            adapter,
            &self.opts,
            None,
        )?;

        // Per vector column: every surviving row's slot, and which rows hold
        // a vector (a row without one has a zeroed slot and no posting).
        let mut vectors: Vec<Vec<f32>> = Vec::new();
        let mut present: Vec<Vec<bool>> = Vec::new();
        let n_rows = u32::try_from(reader.n_docs()).map_err(|_| BuildError::VectorReadError)?;
        if let Some(v) = reader.vec() {
            let reader_columns: Vec<_> = v.vector_columns_config().collect();

            // Validate that reader's vector indexes match builder's configuration
            if reader_columns.len() != self.opts.vector_columns.len() {
                return Err(BuildError::VectorDimMismatch {
                    column: format!(
                        "vector index count mismatch: expected {}, got {}",
                        self.opts.vector_columns.len(),
                        reader_columns.len()
                    ),
                    expected: self.opts.vector_columns.len(),
                    actual: reader_columns.len(),
                });
            }

            for (reader_col, builder_col) in reader_columns.iter().zip(&self.opts.vector_columns) {
                if reader_col.name != builder_col.column || reader_col.dim != builder_col.dim {
                    return Err(BuildError::VectorDimMismatch {
                        column: reader_col.name.clone(),
                        expected: builder_col.dim,
                        actual: reader_col.dim,
                    });
                }

                let result = v
                    .get_vectors_for_merge_by_row(&reader_col.name, n_rows)
                    .map_err(|_| BuildError::VectorReadError)?;
                let mut this_col_vectors = Vec::with_capacity(builder_col.dim * result.len());
                let mut this_col_present = Vec::with_capacity(result.len());
                for (row_idx, single_row) in result.iter().enumerate() {
                    // Skip deleted documents: only include rows not in the deleted_docs_bitmap
                    if let Some(ref bitmap) = deleted_docs_bitmap
                        && bitmap.contains(row_idx as u32)
                    {
                        continue;
                    }
                    match single_row {
                        Some(row) => this_col_vectors.extend_from_slice(row.as_slice()),
                        None => {
                            this_col_vectors.resize(this_col_vectors.len() + builder_col.dim, 0.0)
                        }
                    }
                    this_col_present.push(single_row.is_some());
                }
                vectors.push(this_col_vectors);
                present.push(this_col_present);
            }
        }

        // Carry the input's prebuilt postings across (before the append
        // advances `next_local_doc_id`) instead of re-tokenizing its rows:
        // the merge is cheaper, byte-faithful to the input's index, and an
        // unstored column — whose text isn't in the batch at all — still
        // merges losslessly.
        if scope != CarryScope::Reanalyze {
            self.carry_fts_from_reader_scoped(reader, deleted_docs_bitmap.as_deref(), scope)?;
        }
        // Re-analyze exactly what the carry left behind. The flag index is
        // index-only: a re-analysis that carries nothing derives it, and so
        // does a carry from an input that holds none or a stale one.
        let index_fts = scope != CarryScope::AllColumns;
        let flags = scope == CarryScope::Reanalyze
            || self.flags_from_rows
            || self.opts.derives_flags_for(reader);
        // Every vector column the output needs, even with no rows to add.
        if vectors.len() != self.opts.vector_columns.len() {
            return Err(BuildError::VectorCountMismatch {
                expected: self.opts.vector_columns.len(),
                actual: vectors.len(),
            });
        }
        // Batch by batch, each with its rows' slice of every vector column.
        let mut stats = SuperfileStats::from_children(&[]);
        let mut first_row = 0;
        for batch in batches {
            let batch = batch?;
            let end_row = first_row + batch.num_rows();
            let slices = vectors
                .iter()
                .zip(&self.opts.vector_columns)
                .map(|(column, config)| {
                    column
                        .get(first_row * config.dim..end_row * config.dim)
                        .ok_or(BuildError::VectorReadError)
                })
                .collect::<Result<Vec<&[f32]>, _>>()?;
            let batch_nulls = present
                .iter()
                .map(|column| {
                    let rows = column
                        .get(first_row..end_row)
                        .ok_or(BuildError::VectorReadError)?;
                    Ok(rows
                        .iter()
                        .any(|&p| !p)
                        .then(|| NullBuffer::from(rows.to_vec())))
                })
                .collect::<Result<Vec<Option<NullBuffer>>, BuildError>>()?;
            let null_refs: Vec<Option<&NullBuffer>> =
                batch_nulls.iter().map(Option::as_ref).collect();
            stats.merge(&SuperfileStats::try_compute_from_record_batch(&batch)?);
            self.add_batch_inner(&batch, &slices, &null_refs, index_fts, flags)?;
            first_row = end_row;
        }
        // Each batch took only its own rows' vectors; any left over belong
        // to no row.
        for (column, config) in vectors.iter().zip(&self.opts.vector_columns) {
            if column.len() != first_row * config.dim {
                return Err(BuildError::VectorDimMismatch {
                    column: config.column.clone(),
                    expected: first_row * config.dim,
                    actual: column.len(),
                });
            }
        }
        Ok(stats)
    }

    /// A standalone merge: the output averages document length over its
    /// own documents. A table's compaction uses the `_to` variant with the
    /// table's length totals, so the merged file bakes the table-wide
    /// average over everything that remains beside it.
    ///
    /// Builds a superfile from the given readers, merging them into one.
    pub fn build_from_readers(
        readers: &[(Arc<SuperfileReader>, Option<Arc<RoaringBitmap>>)],
    ) -> Result<(Vec<u8>, SuperfileStats), BuildError> {
        let mut buf = Vec::new();
        let inputs = same_shape_inputs(readers);
        let base = BuilderOptions::new_from_reader(
            &inputs.first().ok_or(BuildError::BatchReadError)?.reader,
        );
        let stats = Self::build_from_readers_to(&inputs, base, &mut buf)?;
        Ok((buf, stats))
    }

    /// Streaming counterpart of [`build_from_readers`](Self::build_from_readers):
    /// merges the readers and writes the assembled superfile to `output`
    /// instead of returning a `Vec<u8>`, so the compaction caller can stream
    /// to a temp file and never hold the merged superfile in RAM. Returns the
    /// merged [`SuperfileStats`].
    pub(crate) fn build_from_readers_to<W: Write>(
        inputs: &[MergeInput],
        base: BuilderOptions,
        output: W,
    ) -> Result<SuperfileStats, BuildError> {
        let builder_opts = merge_builder_opts(inputs, base)?;
        let mut superfile_builder = SuperfileBuilder::new(builder_opts)?;

        let mut stats_collector = Vec::with_capacity(inputs.len());
        for input in inputs {
            // An input whose index is the output's lends its postings; one
            // whose index is not is analyzed from its rows.
            let scope = if superfile_builder.opts.fts_carry_compatible(&input.reader) {
                CarryScope::AllColumns
            } else {
                CarryScope::Reanalyze
            };
            let stats = superfile_builder.add_batch_from_reader_scoped(
                &input.reader,
                input.deleted.clone(),
                input.adapter.as_ref(),
                scope,
            )?;
            stats_collector.push(stats);
        }

        superfile_builder.finish_to(output)?;
        Ok(SuperfileStats::from_children(stats_collector.as_slice()))
    }

    /// Merge FTS/scalar superfiles by **carrying each input's already-built
    /// posting lists across** instead of re-tokenizing the corpus. The vector
    /// merge does the analogous byte-level splice
    /// ([`build_from_sq8_ivf_readers`](Self::build_from_sq8_ivf_readers)); this
    /// is the FTS counterpart, and the memory-bounded path for compacting a
    /// large corpus into one superfile.
    ///
    /// Surviving rows keep arrival order in the Parquet body and deleted rows
    /// are dropped. Each input's doc ids are remapped onto the output's: in
    /// arrival order, or through the doc order the merge chooses, which is
    /// then stored in the FTS blob. At finish, each FTS column is merged term
    /// by term across the inputs' dictionaries, so postings are never
    /// accumulated corpus-wide; a term whose postings do not come out in
    /// output doc id order is sorted on its own. Doc-lengths are read from
    /// each input and placed at their output ids — never recomputed from
    /// tokens.
    ///
    /// Requires FTS/scalar inputs (no vector index); vector-bearing merges use
    /// [`build_from_sq8_ivf_readers`](Self::build_from_sq8_ivf_readers).
    ///
    /// Streams the assembled superfile to `output` (compaction feeds a temp
    /// file it then mmaps) so the corpus-sized merge result is never held as an
    /// anon `Vec`.
    #[cfg_attr(
        feature = "detailed-tracing",
        tracing::instrument(skip_all, fields(inputs = readers.len()))
    )]
    /// The order a merged superfile should store its documents in, or
    /// `None` to keep arrival order.
    ///
    /// Reads every input's postings once to learn which terms each
    /// surviving document carries, then hands that to the bisection.
    /// Two things keep it bounded on a large corpus. Terms are hashed
    /// into a fixed id space rather than interned, so the vocabulary
    /// costs nothing to hold and a collision merely groups two
    /// unrelated terms, which weakens the ordering slightly and cannot
    /// make it wrong. And collection stops at a pair budget, giving up
    /// on reordering rather than growing without limit: a merge that
    /// would not fit simply produces the file it produces today.
    fn merge_doc_order(
        readers: &[(Arc<SuperfileReader>, Option<Arc<RoaringBitmap>>)],
        n_fts_columns: u32,
        n_out_docs: u32,
        rows_of: &[Vec<Option<RowId>>],
        merge_input_mb: Option<u64>,
        budget: Option<&Arc<ConnectionMemoryBudget>>,
    ) -> Result<Option<Vec<u32>>, BuildError> {
        if (n_out_docs as usize) <= REORDER_MIN_DOCS {
            return Ok(None);
        }
        for (reader, _) in readers {
            if reader.fts().is_none() {
                return Ok(None);
            }
        }

        // Pass one: how many documents carry each term. A term in one
        // document groups nothing and a term in most of them separates
        // nothing, so this is what makes a term eligible, and among the
        // eligible it is what makes one more informative than another.
        let count_span = detail_span!("merge_order_count_terms").entered();
        let n_buckets = REORDER_TERM_BUCKETS;
        let rows_by_blob: Vec<Vec<Option<RowId>>> = readers
            .iter()
            .zip(rows_of.iter())
            .map(|((reader, _), rows)| remap_by_blob_id(reader.fts().expect("checked above"), rows))
            .collect::<Result<_, _>>()?;
        let df = term_document_counts(readers, &rows_by_blob, n_fts_columns, n_buckets)?;
        drop(count_span);
        let too_common = (n_out_docs / 2).max(2);
        let eligible = |t: u32| -> bool {
            let d = df[t as usize];
            d >= 2 && d <= too_common
        };

        // How many terms the corpus offers per document, summed over the
        // buckets rather than the postings, so this costs a walk of the degree
        // table and not a third pass over the index.
        let eligible_postings: u64 = df
            .iter()
            .enumerate()
            .filter(|&(t, _)| eligible(t as u32))
            .map(|(_, &d)| u64::from(d))
            .sum();
        let Some(plan) = reorder_plan(n_out_docs as usize, eligible_postings, merge_input_mb)
        else {
            // No term groups anything; arrival order it is.
            return Ok(None);
        };
        let terms_per_doc = plan.terms_per_doc;
        // Read only once a reorder is admitted: a merge that keeps arrival
        // order never needs them, and they cost a pass over every FTS column.
        let row_lengths = merged_row_lengths(readers, &rows_by_blob, n_fts_columns, n_out_docs)?;

        // The stretch of output rows each input covers, so a run of documents
        // reads only the inputs it actually holds and the postings are read
        // about once over the whole merge however many runs there are.
        let span_of: Vec<Option<(usize, usize)>> = rows_by_blob
            .iter()
            .map(|rows| {
                let mut lo = usize::MAX;
                let mut hi = 0usize;
                for row in rows.iter().flatten() {
                    let row = row.get() as usize;
                    lo = lo.min(row);
                    hi = hi.max(row);
                }
                (lo <= hi).then_some((lo, hi))
            })
            .collect();

        // Pass two: keep each document's most selective terms, in a
        // fixed number of slots per document. Each row's pick tracks the
        // slot holding the least selective term kept so far and its count,
        // so a posting that cannot displace it costs one comparison.
        // An ineligible term is skipped before its postings are read.
        let pick_span = detail_span!(
            "merge_order_pick_terms",
            terms = df.iter().filter(|&&d| d > 0).count(),
            eligible_terms = (0..n_buckets as u32).filter(|&t| eligible(t)).count(),
            eligible_postings = eligible_postings,
            terms_per_doc = terms_per_doc,
            chunk_docs = plan.chunk_docs,
            runs = (n_out_docs as usize).div_ceil(plan.chunk_docs.max(1)),
        )
        .entered();
        let n = n_out_docs as usize;
        let mut order: Vec<u32> = Vec::with_capacity(n);
        // What the choice holds throughout, charged with each run's slots
        // and picks while the run is chosen.
        let held_throughout = order_held_bytes(
            rows_by_blob.iter().map(Vec::capacity).sum(),
            df.capacity(),
            row_lengths.capacity(),
            order.capacity(),
            span_of.capacity(),
        );
        let mut held = Charge::on(budget);
        held.to(held_throughout);
        let mut grouped_any = false;
        let mut first_row = 0usize;
        while first_row < n {
            let past_row = first_row.saturating_add(plan.chunk_docs).min(n);
            let run = past_row - first_row;
            let mut slots: Vec<u32> = vec![0; run * terms_per_doc];
            let mut picks: Vec<RowPick> = vec![RowPick::default(); run];
            let run_bytes = run_slot_bytes(picks.capacity(), slots.capacity());
            held.to(held_throughout + run_bytes);
            let collect_span = detail_span!("merge_order_collect", docs = run).entered();
            let picker = TermPicker {
                n_fts_columns,
                terms_per_doc,
                df: &df,
                eligible: &eligible,
            };
            // The inputs this run holds, with the rows of it each covers.
            let mut covering: Vec<(usize, usize, usize)> = span_of
                .iter()
                .enumerate()
                .filter_map(|(i, span)| match *span {
                    Some((lo, hi)) if lo < past_row && hi >= first_row => {
                        Some((i, lo.max(first_row), (hi + 1).min(past_row)))
                    }
                    _ => None,
                })
                .collect();
            covering.sort_unstable_by_key(|&(_, start, _)| start);
            let apart = covering.windows(2).all(|pair| pair[0].2 <= pair[1].1);
            if apart {
                // Every row belongs to one input, so inputs whose rows do not
                // interleave fill disjoint stretches of the slots, side by side;
                // each still reads its own terms in the order it always did.
                let (mut slots_rest, mut picks_rest) = (&mut slots[..], &mut picks[..]);
                let mut at = first_row;
                let mut windows = Vec::with_capacity(covering.len());
                for &(i, start, end) in &covering {
                    let skip = start - at;
                    let take = end - start;
                    let (_, rest) = slots_rest.split_at_mut(skip * terms_per_doc);
                    let (s, rest) = rest.split_at_mut(take * terms_per_doc);
                    slots_rest = rest;
                    let (_, rest) = picks_rest.split_at_mut(skip);
                    let (p, rest) = rest.split_at_mut(take);
                    picks_rest = rest;
                    windows.push((i, start, end, s, p));
                    at = end;
                }
                windows
                    .into_par_iter()
                    .try_for_each(|(i, start, end, s, p)| {
                        picker.pick(&readers[i].0, &rows_by_blob[i], start, end, s, None, p)
                    })?;
            } else {
                // Inputs that interleave share rows, so the slots' counts
                // outlive any one of them.
                let mut slot_dfs: Vec<u32> = vec![0; run * terms_per_doc];
                for &(i, _, _) in &covering {
                    picker.pick(
                        &readers[i].0,
                        &rows_by_blob[i],
                        first_row,
                        past_row,
                        &mut slots,
                        Some(&mut slot_dfs),
                        &mut picks,
                    )?;
                }
            }

            drop(collect_span);

            let docs: Vec<&[u32]> = (0..run)
                .map(|row| {
                    let lo = row * terms_per_doc;
                    &slots[lo..lo + picks[row].filled as usize]
                })
                .collect();
            match docs.iter().all(|d| d.is_empty()) {
                // No term in this run groups anything; it keeps arrival order
                // while the rest of the merge is still reordered.
                true => order.extend(first_row as u32..past_row as u32),
                false => {
                    grouped_any = true;
                    let bisect_span = detail_span!(
                        "merge_order_bisect",
                        docs = run,
                        postings = docs.iter().map(|d| d.len()).sum::<usize>(),
                        empty_docs = docs.iter().filter(|d| d.is_empty()).count(),
                        distinct_docs = count_distinct_term_sets(&docs),
                        reference = tracing::field::Empty,
                        pool_threads = tracing::field::Empty,
                        others_at_start = tracing::field::Empty,
                        others_at_end = tracing::field::Empty,
                        held_ms = tracing::field::Empty,
                        splits = tracing::field::Empty,
                        rounds = tracing::field::Empty,
                        swaps = tracing::field::Empty,
                        settled = tracing::field::Empty,
                        converged = tracing::field::Empty,
                        capped = tracing::field::Empty,
                        predicted_gain = tracing::field::Empty,
                        actual_gain = tracing::field::Empty,
                        wasted_rounds = tracing::field::Empty,
                        by_depth = tracing::field::Empty,
                    )
                    .entered();
                    // The forward index is built while the run's slots, picks and docs are held.
                    let slots_and_picks = slots_and_picks_bytes(slots.capacity(), picks.capacity());
                    let run_held =
                        held_throughout + forward_index_held(slots_and_picks, docs.capacity());
                    let fwd = charged_forward_index(&docs, run_held, &mut held).renumbered();
                    // Held at peak through the bisection, over by the docs list and renumbering
                    // table (at most 16 MiB); the next run's `held.to` resets it.
                    drop(docs);
                    let (mut run_order, report) =
                        bisect_order_reported(&fwd, BisectParams::default());
                    orient_shorter_first(&mut run_order, &row_lengths[first_row..past_row]);
                    let total = report.total();
                    bisect_span.record("reference", report.reference);
                    bisect_span.record("pool_threads", report.pool_threads);
                    bisect_span.record("others_at_start", report.others_at_start);
                    bisect_span.record("others_at_end", report.others_at_end);
                    bisect_span.record("held_ms", total.held_ns / 1_000_000);
                    bisect_span.record("splits", total.splits);
                    bisect_span.record("rounds", total.rounds);
                    bisect_span.record("swaps", total.swaps);
                    bisect_span.record("settled", total.settled);
                    bisect_span.record("converged", total.converged);
                    bisect_span.record("capped", total.capped);
                    bisect_span.record("predicted_gain", total.predicted_gain);
                    bisect_span.record("actual_gain", total.actual_gain);
                    bisect_span.record("wasted_rounds", total.wasted_rounds);
                    bisect_span.record("by_depth", tracing::field::display(&report));
                    order.extend(run_order.into_iter().map(|d| d + first_row as u32));
                }
            }
            first_row = past_row;
        }
        drop(df);
        drop(pick_span);

        // Each run contributes its own rows and nothing else, so the runs
        // together are still a permutation of the merge. Cheap to state and
        // the one thing a chunking mistake would break.
        debug_assert_eq!(order.len(), n, "the reordering lost or gained rows");
        debug_assert!(
            {
                let mut seen = order.clone();
                seen.sort_unstable();
                seen.dedup();
                seen.len() == n
            },
            "the reordering named a row twice"
        );

        match grouped_any {
            true => Ok(Some(order)),
            false => Ok(None),
        }
    }

    test_visible! {
    fn build_from_readers_fts_merge_to<W: Write>(
        inputs: &[MergeInput],
        base: BuilderOptions,
        output: W,
    ) -> Result<SuperfileStats, BuildError> {
        Self::fts_merge_to(inputs, base, output, PostingMerge::TermByTerm, None)
    }
    }

    /// [`Self::build_from_readers_fts_merge_to`], handing each written
    /// term's facts to `term_heads` (see [`Self::set_term_head_sink`]).
    pub(crate) fn build_from_readers_fts_merge_with_heads<W: Write>(
        inputs: &[MergeInput],
        base: BuilderOptions,
        output: W,
        term_heads: Option<(Box<dyn TermHeadSink>, usize)>,
    ) -> Result<SuperfileStats, BuildError> {
        Self::fts_merge_to(inputs, base, output, PostingMerge::TermByTerm, term_heads)
    }

    /// [`Self::build_from_readers_fts_merge_to`] with the posting path
    /// chosen by `merge`.
    fn fts_merge_to<W: Write>(
        inputs: &[MergeInput],
        base: BuilderOptions,
        output: W,
        merge: PostingMerge,
        term_heads: Option<(Box<dyn TermHeadSink>, usize)>,
    ) -> Result<SuperfileStats, BuildError> {
        let builder_opts = merge_builder_opts(inputs, base)?;
        let mut superfile_builder = SuperfileBuilder::new(builder_opts)?;
        if let Some((sink, depth)) = term_heads {
            superfile_builder.set_term_head_sink(sink, depth);
        }

        let mut rows_of = Vec::with_capacity(inputs.len());
        let mut n_out_docs = 0u32;
        for input in inputs {
            let n_local = input.reader.fts().map_or(0, |fts| fts.n_docs());
            let (rows, kept) = survivor_rows(n_local, input.deleted.as_deref(), n_out_docs);
            n_out_docs += kept;
            rows_of.push(rows);
        }
        Self::merge_rows_to(
            superfile_builder,
            inputs,
            rows_of,
            n_out_docs,
            merge,
            MergeRows::InputOrder,
            output,
        )
    }

    /// Stream every input's surviving rows into the body, in input order,
    /// and the stable ids beside them. A thread of its own decodes the
    /// next few batches and computes their stats while this one encodes
    /// the last; they arrive in the order they were read, so the output is
    /// the same. Nothing is decoded and retained whole: an input is decoded
    /// in batches of about [`DECODE_BATCH_BYTES`], and the decoder waits
    /// while the batches it has handed over and the encoder has not written
    /// decode to [`DECODED_AHEAD_BYTES`]. A re-analyzed merge indexes the
    /// rows as they go by, under the doc ids they are written at.
    fn copy_input_bodies(
        &mut self,
        inputs: &[MergeInput],
        body_encoder: &mut PlannedBodyEncoder,
        out: &mut MergeOut,
    ) -> Result<(), BuildError> {
        let mut feed = self.row_feed(out.reanalyze, out.flags);
        let budget = self.opts.merge_budget.clone();
        for input in inputs {
            let opts = self.opts.clone();
            let values = value_bytes_per_row(&input.reader.parquet_metadata());
            let batch_rows = out.window.batch_rows(&values, &opts.schema, None);
            decode_alongside(
                out.window.ahead_bytes,
                budget.as_ref(),
                || input.batches_of(&opts, batch_rows),
                SuperfileStats::try_compute_from_record_batch,
                |record_batch, batch_stats, waited| {
                    #[cfg(test)]
                    if tests::encode_fault() {
                        return Err(BuildError::Io(Error::other(
                            "test fault: the encode failed",
                        )));
                    }
                    // Time spent waiting on the decoder, not decoding.
                    out.timings.read_parquet += waited;
                    self.feed_written(&mut feed, out, &record_batch, Some(&batch_stats), |batch| {
                        Ok(body_encoder.write_batch(batch)?)
                    })
                },
            )?;
        }
        Ok(())
    }

    /// [`Self::copy_input_bodies`] for a body wider than [`PASS_FIELDS`].
    /// Each output row group is written [`PASS_FIELDS`] fields at a time
    /// ([`PassBodyEncoder`]), every pass reading only its columns of the
    /// inputs' rows the group holds. The row groups keep their row count,
    /// and the rows keep their order: the rows of the inputs in input
    /// order, less their deleted ones. What is decoded at once is one
    /// pass's columns of a few rows, and what is open at once is one pass's
    /// writers, however wide the table and however large its rows.
    fn copy_in_passes(
        &mut self,
        inputs: &[MergeInput],
        body: &mut PassBodyEncoder,
        out: &mut MergeOut,
    ) -> Result<(), BuildError> {
        let fields = self.parquet_schema.fields().len();
        // No byte budget: passes of the window's width.
        let passes = cut_passes(&vec![0; fields], out.window.pass_fields, u64::MAX);
        let kept: Vec<KeptRows> = inputs
            .iter()
            .map(|input| {
                let rows = input.reader.parquet_metadata().file_metadata().num_rows();
                KeptRows::new(u64::try_from(rows).unwrap_or(0), input.deleted.as_deref())
            })
            .collect();
        // Where each input's kept rows start among the output's.
        let starts: Vec<u64> = kept
            .iter()
            .scan(0, |at, kept| {
                let start = *at;
                *at += kept.len();
                Some(start)
            })
            .collect();
        let total: u64 = kept.iter().map(KeptRows::len).sum();
        let group_rows = self.opts.row_group_size.max(1) as u64;
        self.check_input_shapes(inputs)?;
        let mut open: Vec<Option<PassInput>> = (0..inputs.len()).map(|_| None).collect();
        let mut group_start = 0;
        while group_start < total {
            let group_end = (group_start + group_rows).min(total);
            // Each input holding rows of the group, and which of its kept
            // rows those are.
            let segments: Vec<(usize, Range<u64>)> = (0..inputs.len())
                .filter_map(|i| {
                    let (start, end) = (starts[i], starts[i] + kept[i].len());
                    // An input none of whose rows survives holds no rows of
                    // any group, wherever its empty run falls.
                    (start < end && start < group_end && end > group_start).then(|| {
                        (
                            i,
                            group_start.max(start) - start..group_end.min(end) - start,
                        )
                    })
                })
                .collect();
            for (i, survivors) in &segments {
                if open[*i].is_none() {
                    // An input read whole within the group reads its rows
                    // from the first. One whose rows run past the group's
                    // edge is read once per group it reaches, each read
                    // seeking past the rows before it, and takes the offset
                    // index to skip their pages rather than decode them.
                    let whole = *survivors == (0..kept[*i].len());
                    let metadata = inputs[*i]
                        .reader
                        .arrow_metadata(!whole)
                        .map_err(|_| BuildError::BatchReadError)?;
                    let values = value_bytes_per_row(metadata.metadata());
                    open[*i] = Some(PassInput { metadata, values });
                }
            }
            // Each segment's read, built once for every pass over it.
            let mut reads: Vec<Option<(KeptRead, u64)>> = (0..inputs.len()).map(|_| None).collect();
            for (i, survivors) in &segments {
                let input = open[*i].as_ref().ok_or(BuildError::BatchReadError)?;
                let read = kept[*i]
                    .read(input.metadata.metadata(), survivors.clone())
                    .ok_or(BuildError::BatchReadError)?;
                reads[*i] = Some((read, survivors.end - survivors.start));
            }
            let source = GroupRead {
                inputs,
                open: &open,
                reads: &reads,
                window: out.window,
            };
            let first_doc = self.next_local_doc_id;
            body.write_row_group(&passes, |pass, writer| {
                self.copy_pass(source, &pass, writer, first_doc, out)
            })?;
            self.finish_flag_group(first_doc, out.flags)?;
            for &(i, _) in &segments {
                if starts[i] + kept[i].len() <= group_end {
                    open[i] = None;
                }
            }
            group_start = group_end;
        }
        Ok(())
    }

    /// Write one pass of a row group: the fields `fields` of the rows
    /// `source` reads, decoded on a thread of their own while `writer`
    /// writes the last ([`decode_alongside`]). The rows are fed as
    /// [`Self::pass_feed`] says, under the doc ids from `first_doc` on.
    fn copy_pass(
        &mut self,
        source: GroupRead<'_>,
        fields: &Range<usize>,
        writer: &mut PassWriter<'_>,
        first_doc: u32,
        out: &mut MergeOut,
    ) -> Result<(), BuildError> {
        let schema = self.pass_schema(fields)?;
        let mut feed = self.pass_feed(fields, first_doc, out.reanalyze, out.flags);
        let holds_ids = feed.holds_ids;
        let budget = self.opts.merge_budget.clone();
        decode_alongside(
            out.window.ahead_bytes,
            budget.as_ref(),
            move || Ok(source.batches(schema)),
            move |batch| pass_stats(holds_ids, batch),
            |batch, batch_stats, waited| {
                out.timings.read_parquet += waited;
                self.feed_written(&mut feed, out, &batch, Some(&batch_stats), |batch| {
                    Ok(writer.write(batch)?)
                })
            },
        )
    }

    /// The body's fields `fields`, as the schema of a pass over them.
    fn pass_schema(&self, fields: &Range<usize>) -> Result<SchemaRef, BuildError> {
        let projected = self
            .parquet_schema
            .project(&fields.clone().collect::<Vec<_>>())
            .map_err(|e| BuildError::Footer(e.into()))?;
        Ok(Arc::new(projected))
    }

    /// Where a pass over the body's fields `fields` sends its rows besides
    /// the body, the first of them written at doc id `first_doc`. The pass
    /// holding the id column, the body's first field (see
    /// [`Self::merge_rows_to`]), feeds the stable-id sidecar and counts the
    /// rows. A re-analyzed merge indexes the full-text columns the pass
    /// holds, and a merge that derives the flag index (`flags`) the flags.
    fn pass_feed(
        &self,
        fields: &Range<usize>,
        first_doc: u32,
        reanalyze: bool,
        flags: bool,
    ) -> PassFeed {
        let fts_here: Vec<Option<usize>> = self
            .fts_col_idxs
            .iter()
            .map(|idx| idx.filter(|i| fields.contains(i)).map(|i| i - fields.start))
            .collect();
        PassFeed {
            holds_ids: fields.start == 0,
            fts_here: (reanalyze && fts_here.iter().any(Option::is_some)).then_some(fts_here),
            doc: first_doc,
            flags: match flags && self.flags.is_some() {
                true => FlagFeed::Pass { first_doc },
                false => FlagFeed::Off,
            },
        }
    }

    /// Record each row's count of true flags, summed over the passes of the
    /// row group whose first doc id is `first_doc`, as its length in the
    /// flag index, now that every pass is written and the rows are counted.
    /// The postings went in pass by pass.
    fn finish_flag_group(&mut self, first_doc: u32, flags: bool) -> Result<(), BuildError> {
        let (true, Some(columns), Some(fb)) = (flags, &self.flags, self.fts_builder.as_mut())
        else {
            return Ok(());
        };
        let rows = (self.next_local_doc_id - first_doc) as usize;
        if self.flag_counts.len() > rows {
            return Err(BuildError::Io(Error::other(format!(
                "a row group's passes counted flags for {} rows, but it holds {rows}",
                self.flag_counts.len()
            ))));
        }
        self.flag_counts.resize(rows, 0);
        fb.append_prebuilt_doc_lengths(columns.column, &self.flag_counts);
        self.flag_counts.clear();
        Ok(())
    }

    /// Where a merge writing whole rows from the next doc id on sends them
    /// besides the body: every row feeds the sidecar and counts, a
    /// re-analyzed merge indexes every full-text column, and a merge that
    /// derives the flag index (`flags`) the flags.
    fn row_feed(&self, reanalyze: bool, flags: bool) -> PassFeed {
        PassFeed {
            holds_ids: true,
            fts_here: reanalyze.then(|| self.fts_col_idxs.clone()),
            doc: self.next_local_doc_id,
            flags: match flags {
                true => FlagFeed::Rows,
                false => FlagFeed::Off,
            },
        }
    }

    /// Write `batch` with `write` and feed it as `feed` says. Its stats,
    /// when given, are folded as it arrives: a table's width of column
    /// stats per decoded batch, held to the end, is what a wide table's
    /// merge would otherwise accumulate.
    fn feed_written(
        &mut self,
        feed: &mut PassFeed,
        out: &mut MergeOut,
        batch: &RecordBatch,
        batch_stats: Option<&SuperfileStats>,
        write: impl FnOnce(&RecordBatch) -> Result<(), BuildError>,
    ) -> Result<(), BuildError> {
        if let Some(batch_stats) = batch_stats {
            out.stats.merge(batch_stats);
        }
        let start = Instant::now();
        write(batch)?;
        out.timings.write_parquet += start.elapsed();
        let rows = batch.num_rows() as u32;
        if feed.holds_ids {
            push_stable_ids(&mut out.id_sidecar, batch, &self.opts.id_column)?;
            self.next_local_doc_id += rows;
        }
        if let (Some(fts_here), Some(fb)) = (&feed.fts_here, self.fts_builder.as_mut()) {
            index_fts_rows(fb, fts_here, None, batch, feed.doc)?;
        }
        if let (Some(columns), Some(fb)) = (self.flags.as_deref(), self.fts_builder.as_mut()) {
            match feed.flags {
                FlagFeed::Off => {}
                FlagFeed::Rows => columns.index(fb, batch, feed.doc)?,
                FlagFeed::Pass { first_doc } => {
                    let at = (feed.doc - first_doc) as usize;
                    let end = at + batch.num_rows();
                    if self.flag_counts.len() < end {
                        self.flag_counts.resize(end, 0);
                    }
                    columns.add(fb, batch, feed.doc, &mut self.flag_counts[at..end])?;
                }
            }
        }
        // The pass that counts the rows records them once for the columns no
        // pass carries.
        if out.reanalyze
            && feed.holds_ids
            && let Some(fb) = self.fts_builder.as_mut()
        {
            index_omitted_as_null(fb, &self.opts, &self.fts_col_idxs, feed.doc, rows)?;
        }
        feed.doc += rows;
        Ok(())
    }

    /// Check every input's id column and shape against the output's, as
    /// the row-by-row copy checks them, even an input none of whose rows
    /// survives to be read.
    fn check_input_shapes(&self, inputs: &[MergeInput]) -> Result<(), BuildError> {
        for input in inputs {
            check_id_column(&input.reader, &self.opts)?;
            let file = input
                .reader
                .arrow_metadata(false)
                .map_err(|_| BuildError::BatchReadError)?;
            adapt_batch(
                RecordBatch::new_empty(Arc::clone(file.schema())),
                input.adapter.as_ref(),
                &self.opts.schema,
            )?;
        }
        Ok(())
    }

    /// [`Self::copy_in_passes`] for an output whose rows are the inputs'
    /// rows in an order of their own, `gather[row] = (input, file row)`, as
    /// a multi-cell merge orders them by cell.
    ///
    /// Each output row group is written a pass of fields at a time. A pass
    /// reads, from each input, the rows of the group it holds, only the
    /// pass's columns of them, and interleaves them into the group's order
    /// a batch at a time. A pass holds as many fields, up to
    /// [`DecodeWindow::pass_fields`], as one row group's rows of them hold
    /// in the window's held bytes ([`gathered_passes`]). A field larger
    /// than that alone is read a slice of the group's rows at a time. So
    /// what a pass decodes at once is bounded by bytes, whatever the order
    /// scatters. An input whose rows a read skips, because they spread over
    /// several row groups or the pass is read in slices, is read through
    /// its offset index.
    fn copy_gathered_in_passes(
        &mut self,
        inputs: &[MergeInput],
        gather: &[(u32, u32)],
        body: &mut PassBodyEncoder,
        out: &mut MergeOut,
    ) -> Result<(), BuildError> {
        self.check_input_shapes(inputs)?;
        let window = out.window;
        let group_rows = self.opts.row_group_size.max(1);
        let rows_per_group = group_rows.min(gather.len()).max(1);
        let values: Vec<HashMap<String, u64>> = inputs
            .iter()
            .map(|input| value_bytes_per_row(&input.reader.parquet_metadata()))
            .collect();
        let passes = gathered_passes(
            &self.parquet_schema,
            inputs,
            &values,
            rows_per_group,
            window,
        );
        // How many of a group's rows each pass reads at once: those the
        // window's held bytes hold, at what a row of the pass decodes to.
        let slice_rows: Vec<usize> = passes
            .iter()
            .map(|pass| {
                let schema = self.pass_schema(pass)?;
                let row_bytes = pass_row_bytes(&schema, inputs, values.iter().map(Some));
                let rows = window.held_group_bytes as u64 / row_bytes.max(1);
                Ok(usize::try_from(rows).unwrap_or(usize::MAX).max(1))
            })
            .collect::<Result<_, BuildError>>()?;
        let skips = gather.len() > group_rows || slice_rows.iter().any(|&r| r < rows_per_group);
        let open: Vec<Option<PassInput>> = inputs
            .iter()
            .zip(values)
            .map(|(input, values)| {
                let metadata = input
                    .reader
                    .arrow_metadata(skips)
                    .map_err(|_| BuildError::BatchReadError)?;
                Ok(Some(PassInput { metadata, values }))
            })
            .collect::<Result<_, BuildError>>()?;
        for group in gather.chunks(group_rows) {
            let whole = GatheredSlice::of(group, &open)?;
            let first_doc = self.next_local_doc_id;
            body.write_row_group(&passes, |pass, writer| {
                let schema = self.pass_schema(&pass)?;
                let mut feed = self.pass_feed(&pass, first_doc, out.reanalyze, out.flags);
                let rows = slice_rows[passes.partition_point(|p| p.start < pass.start)];
                if rows >= group.len() {
                    let source = whole.source(inputs, &open, window);
                    return self
                        .copy_gathered_pass(source, &whole.at, &schema, writer, &mut feed, out);
                }
                for slice in group.chunks(rows) {
                    let slice = GatheredSlice::of(slice, &open)?;
                    let source = slice.source(inputs, &open, window);
                    self.copy_gathered_pass(source, &slice.at, &schema, writer, &mut feed, out)?;
                }
                Ok(())
            })?;
            self.finish_flag_group(first_doc, out.flags)?;
        }
        Ok(())
    }

    /// Write the rows `at` of a gathered row group, the fields of `schema`
    /// of them, in that order. Each input's rows are read first, those
    /// `source` names; then `writer` gets them a batch at a time, fed as
    /// `feed` says.
    fn copy_gathered_pass(
        &mut self,
        source: GroupRead<'_>,
        at: &[(u32, u32)],
        schema: &SchemaRef,
        writer: &mut PassWriter<'_>,
        feed: &mut PassFeed,
        out: &mut MergeOut,
    ) -> Result<(), BuildError> {
        let start = Instant::now();
        // Every input's rows, these fields of them: the batches, where each
        // input's batches start among them, and the row each of an input's
        // batches starts at among that input's rows.
        let mut batches: Vec<RecordBatch> = Vec::new();
        let mut bases: Vec<usize> = Vec::with_capacity(source.inputs.len());
        let mut firsts: Vec<Vec<usize>> = Vec::with_capacity(source.inputs.len());
        for i in 0..source.inputs.len() {
            bases.push(batches.len());
            let mut input_firsts = Vec::new();
            let mut rows = 0;
            for batch in source.input(i, Arc::clone(schema))? {
                let batch = batch?;
                input_firsts.push(rows);
                rows += batch.num_rows();
                batches.push(batch);
            }
            firsts.push(input_firsts);
        }
        let _rows_held = charge_rows(self.opts.merge_budget.as_ref(), &batches);
        out.timings.read_parquet += start.elapsed();
        let locate = |&(input, index): &(u32, u32)| -> Result<(usize, usize), BuildError> {
            let (input, index) = (input as usize, index as usize);
            let input_firsts = firsts.get(input).ok_or(BuildError::BatchReadError)?;
            let b = input_firsts
                .partition_point(|&first| first <= index)
                .checked_sub(1)
                .ok_or(BuildError::BatchReadError)?;
            let (batch, row) = (bases[input] + b, index - input_firsts[b]);
            match row < batches[batch].num_rows() {
                true => Ok((batch, row)),
                false => Err(BuildError::BatchReadError),
            }
        };
        let open_values = source.open.iter().map(|o| o.as_ref().map(|o| &o.values));
        let chunk_rows = source
            .window
            .rows_of(pass_row_bytes(schema, source.inputs, open_values));
        for chunk in at.chunks(chunk_rows) {
            let indices = chunk.iter().map(locate).collect::<Result<Vec<_>, _>>()?;
            let batch = interleave_rows(schema, &batches, &indices)
                .map_err(|e| BuildError::Footer(e.into()))?;
            let batch_stats = pass_stats(feed.holds_ids, &batch)?;
            self.feed_written(feed, out, &batch, Some(&batch_stats), |batch| {
                Ok(writer.write(batch)?)
            })?;
        }
        Ok(())
    }

    fn merge_rows_to<W: Write>(
        mut superfile_builder: SuperfileBuilder,
        inputs: &[MergeInput],
        rows_of: Vec<Vec<Option<RowId>>>,
        n_out_docs: u32,
        merge: PostingMerge,
        rows: MergeRows,
        output: W,
    ) -> Result<SuperfileStats, BuildError> {
        // Stream the Parquet body through the encoder rather than buffering the
        // finished body in the builder. Ordinary merges read one input at a time;
        // a merge whose rows are in an order of their own reads them a row
        // group at a time; preordered batches the caller holds are written as
        // they are.
        let window = DecodeWindow::current();
        let mut plan = superfile_builder
            .opts
            .body_plan(&superfile_builder.parquet_schema);
        plan.held_group_bytes = window.held_group_bytes;
        // A body is written in passes only with the id column first, where
        // the pass that holds it counts the rows, and stored as the options
        // name it, with no column dropped from the rows.
        let passable = superfile_builder.parquet_projection.is_none()
            && superfile_builder
                .parquet_schema
                .index_of(&superfile_builder.opts.id_column)
                .is_ok_and(|id| id == 0);
        let wide = superfile_builder.parquet_schema.fields().len() > window.pass_fields;
        let schema = &superfile_builder.parquet_schema;
        // The preordered batches a held merge keeps until its body finishes.
        let held_rows = match &rows {
            MergeRows::Held(batches, _) => {
                charge_rows(superfile_builder.opts.merge_budget.as_ref(), batches)
            }
            _ => Charge::default(),
        };
        let (mut body, stats) = match rows {
            MergeRows::InputOrder if wide && passable => (
                MergeBody::Passes(PassBodyEncoder::new(schema, plan)?),
                SuperfileStats::from_children(&[]),
            ),
            MergeRows::InputOrder => {
                // Every table the builder writes keeps its id column
                // first, so a wide one is always written in passes.
                debug_assert!(!wide, "a wide merge's body without its id column first");
                (
                    MergeBody::Rows(PlannedBodyEncoder::new(schema, plan)),
                    SuperfileStats::from_children(&[]),
                )
            }
            MergeRows::Gathered(gather) if passable => (
                MergeBody::Gathered(PassBodyEncoder::new(schema, plan)?, gather),
                SuperfileStats::from_children(&[]),
            ),
            MergeRows::Gathered(_) => {
                return Err(BuildError::BatchSchemaMismatch {
                    batch: "a gathered merge's body, without its id column first".into(),
                    builder: schema.to_string(),
                });
            }
            // The preordered batches are held until the merge ends.
            MergeRows::Held(batches, stats) => (
                MergeBody::Held(
                    PlannedBodyEncoder::new(schema, plan).with_rows_held_by_caller(),
                    batches,
                ),
                SuperfileStats::from_children(&stats),
            ),
        };

        // The output row every input document becomes, numbered once and
        // shared by the order and the carry below, so the two cannot
        // disagree about which document a posting belongs to.
        let n_fts_columns = superfile_builder.opts.fts_columns.len() as u32;
        // Whether the inputs' posting lists can be copied into the output.
        // A file written before a column's index was added, or after one
        // was dropped, holds postings for another column set than the
        // table's: copied across, they would land under the wrong column
        // or leave the column's documents unindexed. Such a merge
        // re-analyzes every input's text from its rows instead — the rows
        // the adapter has already brought to the table's shape — as the
        // re-index build does, at the cost of tokenizing the corpus once.
        // The file it writes carries the table's index, so the next merge
        // over it copies again. A file that indexes a column the output
        // indexes under another analysis is refused here as everywhere.
        let mut reanalyze = false;
        if superfile_builder.fts_builder.is_some() {
            for input in inputs {
                if superfile_builder.opts.fts_carry_of(&input.reader)? == FtsCarry::Reanalyze {
                    reanalyze = true;
                }
            }
        }
        if reanalyze {
            for input in inputs {
                superfile_builder.check_rebuildable(&input.reader)?;
            }
            info!(
                inputs = inputs.len(),
                "fts merge: an input's full-text index is not the table's; every input is \
                 re-analyzed from its rows"
            );
        }
        // An input without the table's flag index (written before it
        // existed) has its text postings carried like any other, and the
        // flag index of every input is derived from the rows as they are
        // written: one column cannot be both merged from the inputs and
        // fed from the rows. The rows keep arrival order then, so each
        // flag's rows reach the index ascending, under the ids they are
        // written at.
        let derive_flags = superfile_builder.flags.is_some()
            && (reanalyze
                || inputs
                    .iter()
                    .any(|input| superfile_builder.opts.derives_flags_for(&input.reader)));
        let flags_column = superfile_builder.flags.as_ref().map(|flags| flags.column);
        superfile_builder.flags_from_rows = derive_flags;
        if derive_flags
            && !reanalyze
            && let (Some(column), Some(fb)) = (flags_column, superfile_builder.fts_builder.as_mut())
        {
            fb.feed_from_rows(column);
            info!(
                inputs = inputs.len(),
                "fts merge: an input holds no flag index; the flags are derived from the rows"
            );
        }
        // Which columns the inputs' postings and lengths are carried for.
        let carried: Vec<bool> = superfile_builder
            .opts
            .fts_columns
            .iter()
            .map(|c| !(derive_flags && c.column == FLAGS_COLUMN))
            .collect();
        // The sidecar is packed block by block into a scratch file as the
        // rows go by, so a merge over a hundred million rows holds the open
        // block and a directory entry per block for it, not sixteen bytes a
        // row.
        let mut out = MergeOut {
            id_sidecar: Some(PackedIdEncoder::new(BufWriter::new(
                NamedTempFile::new_in(superfile_builder.opts.scratch_dir())
                    .map_err(BuildError::Io)?,
            ))),
            stats,
            reanalyze,
            flags: derive_flags,
            window,
            timings: FtsMergeTimings::default(),
        };
        // `order[new_id]` is the row that doc id carries. `None` leaves
        // the blob in arrival order, exactly as before. A re-analyzed merge
        // keeps arrival order: its postings come from the rows as they are
        // written, under the ids they are written at.
        let reorder = superfile_builder.fts_builder.is_some() && !reanalyze;
        // The order clusters documents by their text. The flag index, the last
        // full-text column, is no text: a table with only it keeps arrival order.
        let n_text_columns = flags_column.unwrap_or(n_fts_columns);
        // A merge deriving its flags keeps arrival order (see above), while
        // still carrying the text through the shared numbering.
        let choose_order = reorder && !derive_flags && n_text_columns > 0;
        let readers: Vec<(Arc<SuperfileReader>, Option<Arc<RoaringBitmap>>)> = inputs
            .iter()
            .map(|input| (Arc::clone(&input.reader), input.deleted.clone()))
            .collect();
        let merge_input_mb = superfile_builder.opts.merge_input_mb;
        let reorder_budget = superfile_builder.opts.merge_budget.clone();
        // The body is written in arrival order whatever order the blob
        // stores its documents under, so the rows are copied while the
        // order is chosen. The copy is one decode-and-encode stream over
        // every input and the choice is a parallel pass over the postings;
        // run one after the other, a merge spent the copy's length with
        // most of its pool idle. `join` keeps both in the merge's own pool.
        // The multi-cell path writes its preordered batches below instead.
        let (order, copied) = join(
            || match choose_order {
                true => Self::merge_doc_order(
                    &readers,
                    n_text_columns,
                    n_out_docs,
                    &rows_of,
                    merge_input_mb,
                    reorder_budget.as_ref(),
                ),
                false => Ok(None),
            },
            || {
                let copy_span =
                    detail_span!("merge_copy_rows", read_parquet = 0, write_parquet = 0).entered();
                let copied = match &mut body {
                    MergeBody::Rows(body) => {
                        superfile_builder.copy_input_bodies(inputs, body, &mut out)
                    }
                    MergeBody::Passes(body) => {
                        superfile_builder.copy_in_passes(inputs, body, &mut out)
                    }
                    MergeBody::Gathered(body, gather) => {
                        superfile_builder.copy_gathered_in_passes(inputs, gather, body, &mut out)
                    }
                    // Written below, once the postings are carried.
                    MergeBody::Held(..) => Ok(()),
                };
                copy_span.record("read_parquet", out.timings.read_parquet.as_millis());
                copy_span.record("write_parquet", out.timings.write_parquet.as_millis());
                copied
            },
        );
        let order = order?;
        copied?;
        drop(readers);
        let ReorderMaps {
            new_of_row,
            mut out_lengths,
            held: maps_held,
            order_held: _order_held,
        } = reorder_maps(
            reorder.then_some(&order),
            n_out_docs,
            n_fts_columns,
            &rows_of,
            reorder_budget.as_ref(),
        );
        #[cfg(test)]
        if merge == PostingMerge::Accumulator && new_of_row.is_some() {
            // A feed that is not ascending per term is only sorted by the
            // spilled accumulator. One byte is the smallest threshold that
            // forces it; zero is rejected as a configuration error.
            superfile_builder.set_fts_spill_threshold_bytes(1);
        }

        // Carry the inputs' prebuilt postings and doc lengths across,
        // remapped onto the output. A re-analyzed merge carries nothing:
        // its postings were produced from each batch as it was written.
        // The term-by-term path carries only doc lengths here; the finish
        // merges the postings.
        let mut sorted_inputs = Vec::new();
        if !reanalyze {
            let carry_span = detail_span!("merge_carry_postings").entered();
            for (idx, input) in inputs.iter().enumerate() {
                let reader = &input.reader;
                superfile_builder.opts.check_fts_carry_compat(
                    reader
                        .fts()
                        .map(|f| f.fts_columns_config().collect::<Vec<_>>())
                        .as_deref(),
                )?;
                let (Some(inv), Some(fts)) = (&new_of_row, reader.fts()) else {
                    continue;
                };
                // The shared numbering gives the row; the order's inverse
                // gives the doc id that row is stored under; and the
                // input's own map turns that into the key its postings and
                // lengths actually arrive under.
                let remap_by_row: Vec<Option<FtsDocId>> = rows_of[idx]
                    .iter()
                    .map(|row| row.map(|r| FtsDocId::new(inv[r.get() as usize])))
                    .collect();
                let remap = remap_by_blob_id(fts, &remap_by_row)?;
                scatter_doc_lengths(
                    fts,
                    &remap,
                    0,
                    &format!("fts merge input {idx}"),
                    &carried,
                    &mut out_lengths,
                )?;
                match merge {
                    PostingMerge::TermByTerm => sorted_inputs.push(SortedInput {
                        reader: Arc::clone(reader),
                        remap,
                    }),
                    #[cfg(test)]
                    PostingMerge::Accumulator => {
                        superfile_builder.carry_fts_postings_with_remap(reader, &remap)?
                    }
                }
            }
            drop(carry_span);
        }

        if new_of_row.is_some()
            && let Some(fts_builder) = superfile_builder.fts_builder.as_mut()
        {
            append_doc_lengths(fts_builder, &carried, &out_lengths);
        }
        if let Some(order) = order {
            // The map is what lets the reader reach a row from a doc id,
            // and writing it is what makes the blob carry its own order.
            if let Some(fb) = superfile_builder.fts_builder.as_mut() {
                fb.doc_map = Some(order);
            }
        }
        // The builder holds its own copy of the lengths now; free these
        // before the finish, where the merge peaks.
        drop(out_lengths);
        drop(new_of_row);
        drop(rows_of);
        drop(maps_held);
        if let Some(fb) = superfile_builder.fts_builder.as_mut() {
            fb.set_sorted_inputs(sorted_inputs, superfile_builder.opts.merge_budget.clone());
        }

        if let MergeBody::Held(body, batches) = &mut body {
            // The ordered rows are the whole output, numbered from zero,
            // and their stats are the caller's.
            debug_assert_eq!(superfile_builder.next_local_doc_id, 0);
            let mut feed = superfile_builder.row_feed(out.reanalyze, out.flags);
            for batch in batches.iter() {
                superfile_builder.feed_written(&mut feed, &mut out, batch, None, |batch| {
                    Ok(body.write_batch(batch)?)
                })?;
            }
        }

        let finish_span =
            detail_span!("merge_finish", rows = superfile_builder.next_local_doc_id).entered();

        // The stats were folded batch by batch, their value tables not yet
        // budgeted: budget the whole, so the merge keeps the tables a fresh
        // build of its rows keeps, however its batches and passes were cut.
        // A column the body leaves out has none: no input holds a value of
        // it, and the stats fold only the columns the body stores.
        debug_assert!(superfile_builder.opts.body_omits.iter().all(|column| {
            superfile_builder
                .opts
                .field_id_of_column(column)
                .is_none_or(|id| !out.stats.scalar_stats.contains_key(&id))
        }));
        out.stats.fit_value_tables();

        // Every input fully tombstoned → no rows: match `finish_to`'s
        // empty-superfile contract (write nothing, return the merged stats).
        if superfile_builder.next_local_doc_id == 0 {
            return Ok(out.stats);
        }
        let body = body.finish()?;
        drop(held_rows);
        drop(finish_span);

        // The sidecar's blocks come back off scratch through an independent
        // read handle at offset 0, once the write handle is flushed.
        let ids: PackedIdOutput<Box<dyn Read>> = match out.id_sidecar {
            Some(encoder) => {
                let PackedIdOutput {
                    directory,
                    blocks,
                    blocks_len,
                } = encoder.finish().map_err(BuildError::Io)?;
                let blocks = blocks
                    .into_inner()
                    .map_err(|e| BuildError::Io(e.into_error()))?;
                PackedIdOutput {
                    directory,
                    blocks: Box::new(BufReader::new(blocks.reopen().map_err(BuildError::Io)?)),
                    blocks_len,
                }
            }
            None => pack_ids_in_memory(&[]).map_blocks(|blocks| Box::new(blocks) as Box<dyn Read>),
        };

        superfile_builder.finish_to_with_packed_ids(body, ids, output)?;

        Ok(out.stats)
    }

    /// A standalone merge: the output averages document length over its
    /// own documents. A table's compaction uses the `_to` variant with the
    /// table's length totals, so the merged file bakes the table-wide
    /// average over everything that remains beside it.
    ///
    /// Thin `Vec<u8>` wrapper over
    /// [`build_from_readers_fts_merge_to`](Self::build_from_readers_fts_merge_to)
    /// for callers and tests that want the merged superfile in memory. Prefer
    /// the streaming `_to` form on the large-corpus compaction path.
    pub fn build_from_readers_fts_merge(
        readers: &[(Arc<SuperfileReader>, Option<Arc<RoaringBitmap>>)],
    ) -> Result<(Vec<u8>, SuperfileStats), BuildError> {
        let mut buf = Vec::new();
        let inputs = same_shape_inputs(readers);
        let base = BuilderOptions::new_from_reader(
            &inputs.first().ok_or(BuildError::BatchReadError)?.reader,
        );
        let stats = Self::build_from_readers_fts_merge_to(&inputs, base, &mut buf)?;
        Ok((buf, stats))
    }

    /// Hydrate: build one no-blob superfile straight from Arrow batches whose
    /// `_id` column is already prepended at index 0. Batches are streamed through
    /// [`PlannedBodyEncoder`], so the build adds only the running row group and
    /// the id sidecar (16 B per row) on top of the caller's batches.
    /// [`finish`](Self::finish) instead buffers a second copy of the data.
    ///
    /// `opts` must carry empty FTS and vector columns (no-blob). The superfile is
    /// streamed to `output`; the returned [`ParquetLayout`] gives its size and
    /// blob offsets for manifest metadata.
    pub(crate) fn build_no_blob_from_batches_to<W: Write>(
        opts: BuilderOptions,
        batches: &[RecordBatch],
        output: W,
    ) -> Result<ParquetLayout, BuildError> {
        let n_docs: u32 = batches.iter().map(|b| b.num_rows() as u32).sum();
        let mut sb = SuperfileBuilder::new(opts)?;
        // `batches` outlive the encode, so the slices it holds of them cost
        // nothing.
        let mut encoder =
            PlannedBodyEncoder::new(&sb.opts.schema, sb.opts.body_plan(&sb.opts.schema))
                .with_rows_held_by_caller();
        for batch in batches {
            encoder.write_batch(batch)?;
        }
        // The flag index, the one full-text column a no-blob build keeps, is
        // derived from each batch's boolean columns as it is written.
        if let (Some(columns), Some(fb)) = (sb.flags.clone(), sb.fts_builder.as_mut()) {
            let mut first_doc = 0u32;
            for batch in batches {
                columns.index(fb, batch, first_doc)?;
                first_doc += batch.num_rows() as u32;
            }
        } else if sb.fts_builder.is_some() || sb.vec_builder.is_some() {
            return Err(BuildError::Io(Error::other(
                "a no-blob build was given full-text or vector columns beyond the flag index",
            )));
        }
        let ids = stable_id_sidecar_bytes(batches, &sb.opts.id_column);
        let body = encoder.finish()?;
        // `finish_to_with_body` writes `self.next_local_doc_id` as the doc count;
        // the vector blob is empty, and the FTS one holds the flag index alone.
        sb.next_local_doc_id = n_docs;
        sb.finish_to_with_body(body, &ids, output)
    }

    /// Consume the builder and emit one self-contained superfile.
    ///
    /// If no `add_batch` calls have landed any rows, returns an
    /// empty `Vec<u8>` — there's no Parquet body to write and no
    /// FTS/vector blobs to embed.
    /// Finish the build, streaming the assembled superfile to `output`.
    ///
    /// Streaming counterpart of [`finish`](Self::finish): produces
    /// byte-identical superfile bytes but writes them to an arbitrary
    /// [`Write`] sink (e.g. a temp file) instead of returning a `Vec<u8>`,
    /// so the caller never holds the whole superfile in RAM. Returns the
    /// [`ParquetLayout`] (total size + blob offsets/lengths) so the caller
    /// can build manifest metadata without re-parsing the output.
    ///
    /// The scalar Parquet body and the FTS/vector blobs are still assembled
    /// in memory (each smaller than the whole superfile); only the final
    /// splice — the largest resident value in [`finish`] — is streamed, so
    /// the combined superfile is never materialized.
    pub(crate) fn finish_to<W: Write>(mut self, output: W) -> Result<ParquetLayout, BuildError> {
        if self.next_local_doc_id == 0 {
            return Ok(ParquetLayout {
                total_size: 0,
                fts_offset: 0,
                fts_length: 0,
                vec_offset: 0,
                vec_length: 0,
                ids_offset: 0,
                ids_length: 0,
                range_offset: 0,
                range_length: 0,
                paths_offset: 0,
                paths_length: 0,
            });
        }
        let n_docs = self.next_local_doc_id as u64;

        let fts_builder = self.fts_builder.take();
        let vec_builder = self.vec_builder.take();
        let cell_posting_builder = self.cell_posting_builder.take();
        let prebuilt_multi_cell = self.prebuilt_multi_cell.take();

        // Assemble inf.* KV metadata (cheap; do it before the parallel
        // section so the splice has it ready).
        let cell_ids = packed_cell_ids_kv(&self.opts, prebuilt_multi_cell.as_deref());
        let kvs = superfile_kvs(&self.opts, n_docs, cell_ids.as_deref())?;

        // A superfile has three independent build outputs: the scalar /
        // relational Parquet body (the SQL-queryable columns), the FTS
        // blob, and the vector blob. None reads another's bytes — blobs
        // are appended after the last row group, and FTS/vector
        // finalization share no state — so they can run concurrently.
        //
        // But how to overlap them depends on the vector index. The
        // vector finalizer already saturates every core via its own
        // rayon `par_iter` (rotation / encode / quantize), so overlapping
        // the *serial* Parquet body encode with it just steals a core
        // from the bottleneck — a measured regression on vector builds.
        // So: when a vector index is present, finalize the index blobs
        // (FTS ‖ vector) first and encode the body afterward. When it is
        // absent, the FTS finalizer doesn't saturate the pool, so hide
        // the body encode behind it (body ‖ FTS). The final splice (byte
        // appends + footer rewrite) is cheap and stays serial.
        let plan = self.opts.body_plan(&self.parquet_schema);
        let encode_body =
            || encode_parquet_body_planned(&self.parquet_schema, &self.batches, plan.clone());
        let has_vector = vec_builder.is_some()
            || cell_posting_builder.is_some()
            || prebuilt_multi_cell.is_some();

        // Finalize the FTS + vector blobs to scratch temp files (see
        // `stream_index_blobs_to_scratch`). Same overlap policy as the comment
        // above: with a vector index present, finalize blobs first (the vector
        // finalizer already saturates the pool), then encode the body;
        // otherwise hide the body encode behind the blob finish.
        let scratch = self.opts.scratch_dir();
        let (body, fts_file, vec_file) = if has_vector {
            let (fts_file, vec_file) = stream_index_blobs_to_scratch(
                fts_builder,
                vec_builder,
                cell_posting_builder,
                prebuilt_multi_cell,
                self.opts.finish_serial,
                &scratch,
            )?;
            (encode_body()?, fts_file, vec_file)
        } else if self.opts.finish_serial {
            let (fts_file, vec_file) = stream_index_blobs_to_scratch(
                fts_builder,
                vec_builder,
                cell_posting_builder,
                prebuilt_multi_cell,
                true,
                &scratch,
            )?;
            (encode_body()?, fts_file, vec_file)
        } else {
            let (body_res, blobs_res) = rayon::join(encode_body, || {
                stream_index_blobs_to_scratch(
                    fts_builder,
                    vec_builder,
                    cell_posting_builder,
                    prebuilt_multi_cell,
                    false,
                    &scratch,
                )
            });
            let (fts_file, vec_file) = blobs_res?;
            (body_res?, fts_file, vec_file)
        };
        let ids = pack_ids_in_memory(&stable_id_sidecar_bytes(
            &self.batches,
            &self.opts.id_column,
        ));
        let range = range_region_of_batches(&self.batches, &self.parquet_schema, &self.opts)?;
        let paths = paths_region_of_batches(
            &self.batches,
            &self.parquet_schema,
            &body.row_group_rows(),
            &self.opts,
        )?;
        splice_body_and_blobs_to(body, fts_file, vec_file, ids, range, paths, &kvs, output)
    }

    /// Finish the build with a Parquet body the caller **already encoded** —
    /// e.g. the FTS merge, which streams each input's row groups into a
    /// [`PlannedBodyEncoder`] and drops them, so the corpus body is never held
    /// whole. Finalizes the FTS/vector blobs and splices them onto `body`,
    /// exactly as [`finish_to`](Self::finish_to) does after its own body encode.
    ///
    /// The caller must have advanced `next_local_doc_id` to the number of rows
    /// written into `body`.
    pub(crate) fn finish_to_with_body<W: Write>(
        self,
        body: EncodedBody,
        ids_bytes: &[u8],
        output: W,
    ) -> Result<ParquetLayout, BuildError> {
        self.finish_to_with_packed_ids(body, pack_ids_in_memory(ids_bytes), output)
    }

    /// [`Self::finish_to_with_body`] with the sidecar already packed — in
    /// memory, or streamed to scratch by a [`PackedIdEncoder`] as a merge's
    /// rows went by. An empty sidecar means no sidecar (the reader falls
    /// back to the Parquet id column).
    #[cfg_attr(feature = "detailed-tracing", tracing::instrument(skip_all))]
    pub(crate) fn finish_to_with_packed_ids<W: Write, R: Read>(
        mut self,
        body: EncodedBody,
        ids: PackedIdOutput<R>,
        output: W,
    ) -> Result<ParquetLayout, BuildError> {
        let n_docs = self.next_local_doc_id as u64;
        let fts_builder = self.fts_builder.take();
        let vec_builder = self.vec_builder.take();
        let cell_posting_builder = self.cell_posting_builder.take();
        let prebuilt_multi_cell = self.prebuilt_multi_cell.take();
        let cell_ids = packed_cell_ids_kv(&self.opts, prebuilt_multi_cell.as_deref());
        let kvs = superfile_kvs(&self.opts, n_docs, cell_ids.as_deref())?;
        let (fts_file, vec_file) = stream_index_blobs_to_scratch(
            fts_builder,
            vec_builder,
            cell_posting_builder,
            prebuilt_multi_cell,
            self.opts.finish_serial,
            &self.opts.scratch_dir(),
        )?;
        // The caller streamed the rows into `body` and kept none of them, so
        // the range region reads its columns back from the body.
        let (rows, metadata) = body.rows_source().map_err(BuildError::Io)?;
        let range = range_region_of_body(rows, metadata, &self.opts)?;
        let paths = paths_region_of_body(|| body.rows_source(), &self.opts)?;
        splice_body_and_blobs_to(body, fts_file, vec_file, ids, range, paths, &kvs, output)
    }

    /// Rebuild the FTS index from `source`'s stored text, touching nothing
    /// else.
    ///
    /// The FTS half of [`Self::add_batch_from_reader_scoped`] without the
    /// body encode or the vector re-encode, for a build that carries both.
    /// A column whose text was never stored has nothing to re-analyze, so
    /// its postings are carried and it keeps the revision it came in at.
    pub(crate) fn reanalyze_fts_from_reader(
        &mut self,
        source: &SuperfileReader,
    ) -> Result<(), BuildError> {
        self.carry_fts_from_reader_scoped(source, None, CarryScope::UnstoredOnly)?;
        // Batch by batch, each indexed from the row it starts at. The body is
        // carried, not encoded here, so the row count goes back to where it
        // was for the caller to set.
        let start = self.next_local_doc_id;
        let fts_names: Vec<&str> = self
            .fts_col_idxs
            .iter()
            .flatten()
            .map(|&idx| self.opts.schema.field(idx).name().as_str())
            .collect();
        let batches = source
            .column_record_batches(&fts_names)
            .map_err(|_| BuildError::BatchReadError)?;
        for batch in batches {
            let batch = batch.map_err(|_| BuildError::BatchReadError)?;
            // Only the full-text columns are decoded; one the body leaves
            // out (`BuilderOptions::body_omits`) is null in every row.
            let (batch, fts_col_idxs) =
                shaped_fts_columns(&batch, &self.opts.schema, &self.fts_col_idxs)?;
            let n_rows = u32::try_from(batch.num_rows()).map_err(|_| BuildError::BatchReadError)?;
            // The flag index is index-only, so its postings were carried
            // with the other index-only columns above, or are derived below.
            index_fts_batch_at(
                &mut self.fts_builder,
                &self.opts,
                &fts_col_idxs,
                None,
                &batch,
                n_rows,
                self.next_local_doc_id,
            )?;
            self.next_local_doc_id += n_rows;
        }
        self.next_local_doc_id = start;
        self.derive_flags_of_carried(source)
    }

    /// Record that `n_docs` rows were carried in without this builder
    /// encoding them, so the finish sees the row count the body holds.
    pub(crate) fn set_carried_doc_count(&mut self, n_docs: u64) {
        self.next_local_doc_id = n_docs as u32;
    }

    /// Finish by carrying `source`'s Parquet body and vector subsection
    /// verbatim, writing only a rebuilt FTS blob.
    ///
    /// Valid only when this build kept every one of `source`'s rows in
    /// order: the body then describes the same rows it always did, and
    /// because it lands at offset 0 in both files its row-group offsets
    /// need no adjustment. The caller owns that precondition.
    ///
    /// Skips the decode and re-encode of every column — the dominant cost
    /// of a rewrite, and pure waste when the rows are unchanged.
    /// Derive the flag index of `source`'s rows, which keep their doc ids,
    /// from its boolean columns, when the output keeps one and `source`
    /// holds none or a stale one ([`BuilderOptions::derives_flags_for`]); a
    /// no-op otherwise. For a rebuild that carries `source`'s body as it is
    /// ([`Self::finish_carrying_body_to`]), which reads no rows of its own.
    pub(crate) fn derive_flags_of_carried(
        &mut self,
        source: &SuperfileReader,
    ) -> Result<(), BuildError> {
        if !self.opts.derives_flags_for(source) {
            return Ok(());
        }
        let (Some(columns), Some(fb)) = (self.flags.as_deref(), self.fts_builder.as_mut()) else {
            return Ok(());
        };
        // Only the boolean columns the file stores are decoded: one it leaves
        // out is null in every row, so true in none.
        let stored = source.schema();
        let columns = columns.as_stored(stored);
        let names: Vec<&str> = stored
            .fields()
            .iter()
            .map(|f| f.name().as_str())
            .filter(|name| columns.terms.contains_key(*name))
            .collect();
        if names.is_empty() {
            // No flag column stored: every row is false in all of them.
            let rows =
                usize::try_from(fb_docs_of(source)).map_err(|_| BuildError::BatchReadError)?;
            fb.append_prebuilt_doc_lengths(columns.column, &vec![0; rows]);
            return Ok(());
        }
        let mut doc = self.next_local_doc_id;
        let mut rows = 0u64;
        for batch in source
            .column_record_batches(&names)
            .map_err(|_| BuildError::BatchReadError)?
        {
            let batch = batch.map_err(|_| BuildError::BatchReadError)?;
            columns.index(fb, &batch, doc)?;
            doc += batch.num_rows() as u32;
            rows += batch.num_rows() as u64;
        }
        if rows != fb_docs_of(source) {
            return Err(BuildError::Io(Error::other(format!(
                "derived flags for {rows} rows of a file holding {}",
                fb_docs_of(source)
            ))));
        }
        Ok(())
    }

    pub(crate) fn finish_carrying_body_to<W: Write>(
        mut self,
        source: &SuperfileReader,
        output: W,
    ) -> Result<ParquetLayout, BuildError> {
        let bytes = source
            .whole_file_bytes()
            .ok_or_else(|| BuildError::Io(Error::other("carried body needs a resident source")))?;
        // The footer the reader holds, decoded when it opened (with the page
        // index too if a scan has loaded it); decoding the bytes again would
        // buy nothing. Read once, so the keys and the row groups below come
        // from the same parse.
        let source_footer = source.parquet_metadata();
        let src_kv = extract_kv_map(&source_footer).map_err(BuildError::Footer)?;
        // `None` only when the footer declares no such blob. A declared one
        // that is partial, unparsable or out of bounds is refused: carrying
        // it as absent would silently drop the blob from the output, and
        // these come off a file's footer, so a truncated or hand-edited one
        // must not panic the slice below either.
        let region = |offset: &str, length: &str| -> Result<Option<Range<usize>>, BuildError> {
            let malformed =
                || BuildError::Io(Error::other(format!("carried footer: malformed {offset}")));
            let (at, len) = match (src_kv.get(offset), src_kv.get(length)) {
                (None, None) => return Ok(None),
                (Some(at), Some(len)) => (at, len),
                _ => return Err(malformed()),
            };
            let at: usize = at.parse().map_err(|_| malformed())?;
            let len: usize = len.parse().map_err(|_| malformed())?;
            let end = at
                .checked_add(len)
                .filter(|&end| end <= bytes.len())
                .ok_or_else(malformed)?;
            Ok((len > 0).then_some(at..end))
        };
        // Blobs follow the body (FTS, vector, ids, range, typed paths), so it ends at the first one the file
        // holds; a file with none, such as an old boolean-only one, ends at the footer.
        let vec_region = region(kv::VEC_OFFSET, kv::VEC_LENGTH)?;
        let ids_region = region(kv::IDS_OFFSET, kv::IDS_LENGTH)?;
        let first_blob = [
            region(kv::FTS_OFFSET, kv::FTS_LENGTH)?,
            vec_region.clone(),
            ids_region.clone(),
            region(kv::RANGE_OFFSET, kv::RANGE_LENGTH)?,
            region(kv::PATHS_OFFSET, kv::PATHS_LENGTH)?,
        ]
        .into_iter()
        .flatten()
        .map(|r| r.start)
        .min();
        let body_end = match first_blob {
            Some(start) => start,
            None => footer_range(bytes).map_err(BuildError::Footer)?.start,
        };
        let body = bytes.slice(..body_end);
        let vec_bytes = vec_region.map(|r| bytes.slice(r)).unwrap_or_default();

        // The ids sidecar is derived from rows this build never decoded, so
        // it is carried too — re-packed when the source predates the packed
        // layout, which is the upgrade a rewrite is expected to perform.
        // Opening the source checked only a packed sidecar's header, so its
        // blocks are checked here. One with a bad block is rebuilt from the
        // `_id` column instead, so a rewrite repairs it rather than failing.
        let raw_ids = ids_region.map(|r| bytes.slice(r));
        let ids_bytes: Vec<u8> = match (&raw_ids, source.id_sidecar_is_packed()) {
            (Some(ids), true) => match ids::PackedIds::open(ids, source.n_docs() as usize)
                .and_then(|packed| packed.check_blocks())
            {
                Ok(()) => ids.to_vec(),
                Err(reason) => {
                    warn!(%reason, "rebuilding the id sidecar from the `_id` column");
                    rebuild_id_sidecar(source)?
                }
            },
            (Some(ids), false) => ids::encode_packed(ids),
            (None, _) => Vec::new(),
        };

        let n_docs = self.next_local_doc_id as u64;
        let fts_builder = self.fts_builder.take();
        let mut kvs = superfile_kvs(&self.opts, n_docs, None)?;
        // Every `inf.vec.*` key describes the blob being carried, including
        // the multi-cell directory this build has no cells to regenerate.
        kvs.retain(|(k, _)| !k.starts_with("inf.vec."));
        kvs.extend(
            src_kv
                .iter()
                .filter(|(k, _)| k.starts_with("inf.vec."))
                .map(|(k, v)| (k.clone(), v.clone())),
        );
        if !ids_bytes.is_empty() {
            kvs.push((
                kv::IDS_LAYOUT.to_string(),
                kv::IDS_LAYOUT_PACKED.to_string(),
            ));
        }

        let (fts_file, _empty_vec) = stream_index_blobs_to_scratch(
            fts_builder,
            None,
            None,
            None,
            self.opts.finish_serial,
            &self.opts.scratch_dir(),
        )?;
        let fts_length = fts_file.as_file().metadata().map_err(BuildError::Io)?.len();
        // The range region is the table's to decide, not the source's: built
        // again from the carried rows, so a column range-indexed since the
        // source was written gets its region here.
        let range = range_region_of_body(body.clone(), source.parquet_metadata(), &self.opts)?;
        let paths =
            paths_region_of_body(|| Ok((body.clone(), source.parquet_metadata())), &self.opts)?;
        splice_carried_body_to(
            Cursor::new(&body),
            body.len() as u64,
            &source_footer,
            BufReader::new(fts_file.reopen().map_err(BuildError::Io)?),
            fts_length,
            Cursor::new(&vec_bytes),
            vec_bytes.len() as u64,
            Cursor::new(&ids_bytes),
            ids_bytes.len() as u64,
            range,
            paths,
            &kvs,
            output,
        )
        .map_err(BuildError::Footer)
    }

    /// Finish the build and return the assembled superfile bytes.
    ///
    /// Thin wrapper over [`finish_to`](Self::finish_to) that collects the
    /// stream into a `Vec<u8>`. Prefer `finish_to` on the large-build path
    /// (commit / compaction) so the whole superfile is never held in RAM.
    pub fn finish(self) -> Result<Vec<u8>, BuildError> {
        let mut buf = Vec::new();
        self.finish_to(&mut buf)?;
        Ok(buf)
    }

    /// Consume an ids-only builder and stream one packed MultiCellIvf
    /// superfile to `output`.
    ///
    /// Drain uses disk-backed [`MultiCellSubsectionSource`] implementations,
    /// while commit's ordinary [`finish`](Self::finish) uses in-memory
    /// subsections. Directory/CRC assembly and Parquet footer surgery remain
    /// single implementations shared by both paths.
    pub(crate) fn finish_multi_cell_sources_to<W, S>(
        mut self,
        cells: &[S],
        mut output: W,
    ) -> Result<(), BuildError>
    where
        W: Write,
        S: MultiCellSubsectionSource,
    {
        if self.next_local_doc_id == 0 {
            return Err(BuildError::VectorSchemaMismatch(
                "streamed multi-cell finish requires at least one row".into(),
            ));
        }
        if self.fts_builder.is_some()
            || self.cell_posting_builder.is_some()
            || self.prebuilt_multi_cell.is_some()
        {
            return Err(BuildError::VectorSchemaMismatch(
                "streamed multi-cell finish requires ids-only batches and disk-backed cell IVFs"
                    .into(),
            ));
        }
        if self.opts.vector_layout != VectorLayout::MultiCellIvf {
            return Err(BuildError::VectorSchemaMismatch(
                "streamed multi-cell finish requires MultiCellIvf layout".into(),
            ));
        }
        // `SuperfileBuilder::new` registers the configured vector column, but
        // `add_batch_ids_only` deliberately feeds it no rows. The streamed
        // cell-IVFs are the sole vector source for this finish.
        drop(self.vec_builder.take());

        let n_docs = self.next_local_doc_id as u64;
        let cell_ids: Vec<u32> = cells
            .iter()
            .map(MultiCellSubsectionSource::cell_id)
            .collect();
        let kvs = superfile_kvs(&self.opts, n_docs, Some(&cell_ids))?;
        let body = encode_parquet_body_planned(
            &self.parquet_schema,
            &self.batches,
            self.opts.body_plan(&self.parquet_schema),
        )?;
        let mut vector_file =
            tempfile::tempfile_in(self.opts.scratch_dir()).map_err(BuildError::Io)?;
        finish_multi_cell_blob_to(cells, BufWriter::new(&mut vector_file))?;
        let vector_length = vector_file.seek(SeekFrom::End(0)).map_err(BuildError::Io)?;
        vector_file
            .seek(SeekFrom::Start(0))
            .map_err(BuildError::Io)?;
        let ids = pack_ids_in_memory(&stable_id_sidecar_bytes(
            &self.batches,
            &self.opts.id_column,
        ));
        let kvs = kvs_naming_id_layout(&kvs, &ids);
        let ids_length = ids.len();
        let PackedIdOutput {
            directory, blocks, ..
        } = ids;
        splice_index_streams_to(
            body,
            BufReader::new(Cursor::new(Vec::<u8>::new())),
            0,
            BufReader::new(vector_file),
            vector_length,
            Cursor::new(directory).chain(blocks),
            ids_length,
            // A hidden vector-index file holds the ids alone: no column to
            // range-index.
            RangeStream::none(),
            PathsRegion::none(),
            &kvs,
            &mut output,
        )?;
        output.flush().map_err(BuildError::Io)?;
        Ok(())
    }
}

/// The packed cell ids a finish records: the prebuilt cells', or, for a
/// multi-cell build given none because none of its rows has a vector, an
/// empty list that says so ([`crate::superfile::reader::packed_without_vectors`]).
fn packed_cell_ids_kv(
    opts: &BuilderOptions,
    prebuilt: Option<&[(u32, MergedIvfSubsection)]>,
) -> Option<Vec<u32>> {
    match prebuilt {
        Some(cells) => Some(cells.iter().map(|(id, _)| *id).collect()),
        None if opts.vector_layout == VectorLayout::MultiCellIvf
            && !opts.vector_columns.is_empty() =>
        {
            Some(Vec::new())
        }
        None => None,
    }
}

fn superfile_kvs(
    options: &BuilderOptions,
    n_docs: u64,
    multi_cell_ids: Option<&[u32]>,
) -> Result<Vec<(String, String)>, BuildError> {
    let mut kvs: Vec<(String, String)> = vec![
        (kv::FORMAT.into(), kv::FORMAT_VALUE.into()),
        (kv::FORMAT_VERSION.into(), format::FORMAT_VERSION.into()),
        (kv::ID_COLUMN.into(), options.id_column.clone()),
        (kv::N_DOCS.into(), n_docs.to_string()),
        (kv::BUILDER.into(), crate::BUILDER_ID.to_string()),
        (kv::SCHEMA_ID.into(), options.schema_id.to_string()),
    ];
    if !options.fts_columns.is_empty() {
        // Each column records its own analysis filters, in declaration order.
        let columns = columns_by_name(&options.schema);
        let field_id = |c: &str| options.field_id_with(c, columns.get(c).map(|&(_, field)| field));
        kvs.push((
            kv::FTS_COLUMNS.into(),
            fts_columns_json(&options.fts_columns, field_id),
        ));
    }
    if !options.vector_columns.is_empty() {
        kvs.push((
            kv::VEC_COLUMNS.into(),
            vec_columns_json(&options.vector_columns, |c| options.field_id_of_column(c)),
        ));
        if options.vector_layout != VectorLayout::Ivf {
            kvs.push((
                kv::VEC_LAYOUT.into(),
                options.vector_layout.as_kv_value().into(),
            ));
        }
        if let Some(cell_ids) = multi_cell_ids {
            let cells_json = serde_json::to_string(cell_ids).map_err(|error| {
                BuildError::VectorSchemaMismatch(format!("inf.vec.cells JSON: {error}"))
            })?;
            kvs.push((kv::VEC_CELLS.into(), cells_json));
        }
    }
    Ok(kvs)
}

/// Whether two schemas declare the same columns in the same order: name,
/// type and nullability per field. Field metadata is not compared, because
/// the field ids the builder stamps are its own bookkeeping, not part of
/// the shape a caller's batch has to match.
pub(crate) fn same_shape(a: &Schema, b: &Schema) -> bool {
    a.fields().len() == b.fields().len()
        && a.fields().iter().zip(b.fields().iter()).all(|(x, y)| {
            x.name() == y.name()
                && x.data_type() == y.data_type()
                && x.is_nullable() == y.is_nullable()
        })
}

/// `schema` with field ids assigned by position: the first field (the id
/// column) gets [`FieldId::ID_COLUMN`], the rest `1..=n`. This is exactly the
/// numbering a table created from the same user schema would mint.
pub(crate) fn stamp_ids_by_position(schema: &Arc<Schema>) -> Arc<Schema> {
    let fields: Vec<Arc<Field>> = schema
        .fields()
        .iter()
        .enumerate()
        .map(|(i, f)| Arc::new(with_field_id(f, FieldId(i as u32))))
        .collect();
    Arc::new(Schema::new_with_metadata(fields, schema.metadata().clone()))
}

/// The rows of an id-only body (the hidden vector index's packs) in the
/// order `ordered_ids` gives: the Decimal128 `_id` column built from the ids
/// themselves. A body of more columns is gathered from its inputs a row
/// group at a time instead ([`MergeRows::Gathered`]).
fn scalar_batches_in_stable_id_order(
    schema: &Arc<Schema>,
    ordered_ids: &[i128],
) -> Result<Vec<RecordBatch>, BuildError> {
    let id_array = Decimal128Array::from_iter_values(ordered_ids.iter().copied())
        .with_precision_and_scale(38, 0)
        .map_err(|e| BuildError::BatchSchemaMismatch {
            batch: format!("id Decimal128(38,0) construct failed: {e}"),
            builder: schema.to_string(),
        })?;
    let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(id_array) as ArrayRef])
        .map_err(|e| BuildError::BatchSchemaMismatch {
            batch: format!("id-only RecordBatch construct failed: {e}"),
            builder: schema.to_string(),
        })?;
    Ok(vec![batch])
}

/// Where each surviving row of a merge's inputs is, by its stable id: its
/// input and file row, sorted by id, each id once. Twenty-four bytes a row,
/// and a byte for whether the row is claimed yet.
#[derive(Debug)]
struct StableIdLocations {
    /// The id's high and low halves, which sort as the id does; the input;
    /// and the file row.
    rows: Vec<(i64, u64, u32, u32)>,
    claimed: Vec<bool>,
}

impl StableIdLocations {
    /// The locations `rows` gives, `(id's halves, input, file row)` in the
    /// order the inputs are read ([`Self::halves`]). An id two rows share
    /// is refused when `refuse_shared`; otherwise the first row holding it
    /// keeps it.
    fn new(mut rows: Vec<(i64, u64, u32, u32)>, refuse_shared: bool) -> Result<Self, BuildError> {
        // Stable, so of the rows sharing an id the first read stays first.
        rows.sort_by_key(|&(hi, lo, ..)| (hi, lo));
        if refuse_shared
            && let Some(pair) = rows
                .windows(2)
                .find(|pair| (pair[0].0, pair[0].1) == (pair[1].0, pair[1].1))
        {
            let id = (i128::from(pair[0].0) << 64) | i128::from(pair[0].1);
            return Err(BuildError::VectorSchemaMismatch(format!(
                "multi-cell merge: duplicate stable_id {id} in scalar batches"
            )));
        }
        rows.dedup_by_key(|&mut (hi, lo, ..)| (hi, lo));
        let claimed = vec![false; rows.len()];
        Ok(Self { rows, claimed })
    }

    /// `id`'s high and low halves, ordered as `id` is.
    fn halves(id: i128) -> (i64, u64) {
        ((id >> 64) as i64, id as u64)
    }

    /// How many ids are located.
    fn len(&self) -> usize {
        self.rows.len()
    }

    /// The input and file row of `id`, the first time it is claimed;
    /// `None` for an id not located or claimed already.
    fn claim(&mut self, id: i128) -> Option<(u32, u32)> {
        let (hi, lo) = Self::halves(id);
        let at = self
            .rows
            .binary_search_by_key(&(hi, lo), |&(hi, lo, ..)| (hi, lo))
            .ok()?;
        if std::mem::replace(&mut self.claimed[at], true) {
            return None;
        }
        let (_, _, input, row) = self.rows[at];
        Some((input, row))
    }

    /// The input and file row of every id not claimed, in id order.
    fn unclaimed(&self) -> impl Iterator<Item = (u32, u32)> + '_ {
        self.rows
            .iter()
            .zip(&self.claimed)
            .filter(|(_, claimed)| !**claimed)
            .map(|(&(_, _, input, row), _)| (input, row))
    }
}

/// One merge input's rows of a cell.
struct CellFragment<'a> {
    reader: &'a VectorReader,
    /// The cell's column in `reader`.
    slot: usize,
    /// The file row of the cell's first row.
    first_doc: u32,
    /// The input's deleted file rows, `None` when none are in this cell.
    deleted: Option<&'a RoaringBitmap>,
    /// Rows of the cell that are not deleted.
    n_live: usize,
}

/// One output cell of a merge.
struct MergedCell {
    merged: MergedIvfSubsection,
    /// Its rows' stable ids, by local row.
    stable_ids: Vec<i128>,
    /// Whether its rows were clustered again rather than joined.
    reclustered: bool,
    took: Duration,
}

/// How many cells to merge at once, given the live rows of each cell still to
/// merge: as many from the front as hold [`PARALLEL_MERGE_MAX_ROWS`] between
/// them, and at least one.
fn parallel_cells(cell_rows: impl Iterator<Item = usize>) -> usize {
    let mut rows = 0usize;
    let fit = cell_rows
        .take_while(|&n| {
            rows += n;
            rows <= PARALLEL_MERGE_MAX_ROWS
        })
        .count();
    fit.max(1)
}

/// Recluster one cell from its fragments' live rows: the cell and its rows'
/// stable ids, by local row. Rows pass through a file a
/// piece at a time and the finished cell stays in one, so memory does not grow
/// with the cell.
fn recluster_cell_on_disk(
    cfg: VectorConfig,
    cell_id: u32,
    fragments: &[CellFragment<'_>],
    n_rows: usize,
    scratch: &Path,
) -> Result<(MergedIvfSubsection, Vec<i128>), BuildError> {
    let dir = tempfile::Builder::new()
        .prefix("recluster-")
        .tempdir_in(scratch)?;
    let rabitq_len = BitQuantizer::new(cfg.dim).code_bytes();
    let mut spill = MaterializedRowSpillWriter::create(dir.path(), cell_id, cfg.dim, rabitq_len)?;
    for fragment in fragments {
        let is_live = |row: &&MaterializedIvfRow| {
            fragment
                .deleted
                .is_none_or(|d| !d.contains(fragment.first_doc + row.local_doc_id))
        };
        let mut at = 0;
        loop {
            let rows = fragment
                .reader
                .materialized_cell_rows_range_at(fragment.slot, at..at + RECLUSTER_PIECE_ROWS)?;
            if rows.is_empty() {
                break;
            }
            // The spill knows a quantizer by its address, which the next piece may reuse.
            spill.begin_batch();
            for row in rows.iter().filter(is_live) {
                spill.append(row)?;
            }
            at += rows.len();
        }
    }
    let spill = spill.finish()?;
    if spill.n_rows() != n_rows {
        return Err(BuildError::VectorSchemaMismatch(format!(
            "cell {cell_id}: read {} of its {n_rows} rows",
            spill.n_rows()
        )));
    }
    let n_cent = effective_fine_n_cent(cfg.dim, cfg.rerank_codec, n_rows).max(1);
    let output = NamedTempFile::new_in(scratch)?;
    let ids_path = dir.path().join("cell.ids");
    let built = build_merged_subsection_from_spilled_materialized(
        cfg,
        n_cent,
        &spill,
        output.path(),
        &ids_path,
        dir.path(),
        None,
    )?;
    let stable_ids = fs::read(&ids_path)?
        .as_chunks::<STABLE_ID_BYTES>()
        .0
        .iter()
        .map(|id| i128::from_le_bytes(*id))
        .collect::<Vec<_>>();
    let bytes = mmap_temp_file_bytes(output)?;
    if stable_ids.len() != n_rows || bytes.len() as u64 != built.subsection_len {
        return Err(BuildError::VectorSchemaMismatch(format!(
            "cell {cell_id}: reclustered into {} rows and {} bytes, expected {n_rows} and {}",
            stable_ids.len(),
            bytes.len(),
            built.subsection_len
        )));
    }
    let merged = MergedIvfSubsection {
        bytes,
        n_cent: built.n_cent,
        n_docs: built.n_docs,
        rerank_codec: built.rerank_codec,
        summary_offset_in_sub: built.summary_offset_in_sub,
        codec_meta_offset_in_sub: built.codec_meta_offset_in_sub,
        codec_meta_size: built.codec_meta_size,
    };
    Ok((merged, stable_ids))
}

/// A multi-cell merge input's packed cells: its vector reader, or `None` for
/// a file packed with no vector ([`SuperfileReader::is_packed_without_vectors`]).
/// Any other file without packed cells is refused.
fn packed_cells_of(reader: &SuperfileReader) -> Result<Option<&VectorReader>, BuildError> {
    match reader.vec() {
        Some(v) if v.is_multi_cell() => Ok(Some(v)),
        None if reader.is_packed_without_vectors() => Ok(None),
        _ => Err(BuildError::VectorSchemaMismatch(
            "build_from_multi_cell_sq8_ivf_readers requires multi-cell inputs".into(),
        )),
    }
}

/// The first file row of a multi-cell merge input that has no vector. A
/// packed file holds its cells' rows first and its rows without a vector
/// after them, so this is the number of rows with a posting: none in a file
/// packed with no vector, else its postings, capped at its rows (a file
/// whose cells carry boundary stubs has more postings than rows, and no row
/// without a vector).
fn first_row_without_vector(reader: &SuperfileReader, packed: Option<&VectorReader>) -> u32 {
    let postings = packed.map_or(0, VectorReader::n_docs);
    u32::try_from(postings.min(reader.n_docs())).unwrap_or(u32::MAX)
}

/// A user multi-cell merge's output rows: `ordered`'s ids (the cells' rows)
/// first, claimed as [`gather_in_id_order`] claims them, then every row no
/// cell names, in id order: the rows without a vector. Those rows are an
/// input's rows from `first_without_vector[input]` on, so a row no cell
/// names before that, one whose posting the cells lost, is refused rather
/// than written without its vector.
fn gather_cells_then_rows_without_vectors(
    mut location: StableIdLocations,
    ordered: &[i128],
    first_without_vector: &[u32],
) -> Result<Vec<(u32, u32)>, BuildError> {
    let mut gather = Vec::with_capacity(location.len());
    for &id in ordered {
        let (input, row) = location.claim(id).ok_or_else(|| {
            BuildError::VectorSchemaMismatch(format!(
                "multi-cell merge: stable_id {id} missing from scalar rows"
            ))
        })?;
        gather.push((input, row));
    }
    for (input, row) in location.unclaimed() {
        let first = first_without_vector
            .get(input as usize)
            .copied()
            .unwrap_or(0);
        if row < first {
            return Err(BuildError::VectorSchemaMismatch(format!(
                "multi-cell merge: input {input} row {row} has a vector but is in no cell"
            )));
        }
        gather.push((input, row));
    }
    Ok(gather)
}

/// Each of `ordered`'s ids' input and file row, in that order, claimed
/// from `location`. With `check_count`, the ids must be every located row's,
/// as many as there are rows. An id not located, or ordered twice, is
/// refused.
fn gather_in_id_order(
    mut location: StableIdLocations,
    ordered: &[i128],
    check_count: bool,
) -> Result<Vec<(u32, u32)>, BuildError> {
    if check_count && location.len() != ordered.len() {
        return Err(BuildError::VectorSchemaMismatch(format!(
            "multi-cell merge: {} ordered ids for {} visible scalar rows",
            ordered.len(),
            location.len()
        )));
    }
    ordered
        .iter()
        .map(|&id| {
            location.claim(id).ok_or_else(|| {
                BuildError::VectorSchemaMismatch(format!(
                    "multi-cell merge: stable_id {id} missing from scalar rows"
                ))
            })
        })
        .collect()
}

/// Where each surviving row of `inputs` is, by its stable id: its input and
/// file row. Reads only each input's `id_column`, a few bytes a row. An id
/// two rows share is refused when `refuse_shared`, as the multi-cell order
/// names each row by it; otherwise the first row holding it keeps it.
fn stable_id_locations(
    inputs: &[MergeInput],
    id_column: &str,
    refuse_shared: bool,
) -> Result<StableIdLocations, BuildError> {
    let kept: Vec<(ArrowReaderMetadata, KeptRows)> = inputs
        .iter()
        .map(|input| {
            let metadata = input
                .reader
                .arrow_metadata(false)
                .map_err(|_| BuildError::BatchReadError)?;
            let n_rows = u64::try_from(metadata.metadata().file_metadata().num_rows()).unwrap_or(0);
            let kept = KeptRows::new(n_rows, input.deleted.as_deref());
            Ok((metadata, kept))
        })
        .collect::<Result<_, BuildError>>()?;
    // Sized to every kept row, so it never holds more than they take.
    let total: u64 = kept.iter().map(|(_, kept)| kept.len()).sum();
    let mut rows: Vec<(i64, u64, u32, u32)> =
        Vec::with_capacity(usize::try_from(total).map_err(|_| BuildError::BatchReadError)?);
    for (i, (input, (metadata, kept))) in inputs.iter().zip(&kept).enumerate() {
        let Some(read) = kept.read(metadata.metadata(), 0..kept.len()) else {
            continue;
        };
        let id_idx = metadata
            .schema()
            .index_of(id_column)
            .map_err(|_| BuildError::MissingIdColumn(id_column.to_string()))?;
        let mut file_rows = kept.file_runs(0..kept.len()).into_iter().flatten();
        let batches = input
            .reader
            .kept_record_batches(metadata, &read, &[id_idx], ID_READ_BATCH_ROWS)
            .map_err(|_| BuildError::BatchReadError)?;
        for batch in batches {
            let batch = batch.map_err(|_| BuildError::BatchReadError)?;
            let ids = stable_id_column(&batch, id_column)
                .ok_or_else(|| BuildError::MissingIdColumn(id_column.to_string()))?;
            for id in ids.values().iter() {
                let file_row = file_rows.next().ok_or(BuildError::BatchReadError)?;
                let file_row = u32::try_from(file_row).map_err(|_| BuildError::BatchReadError)?;
                let (hi, lo) = StableIdLocations::halves(*id);
                rows.push((hi, lo, i as u32, file_row));
            }
        }
    }
    StableIdLocations::new(rows, refuse_shared)
}

/// `schema`'s columns by name, each with its place: the first of a repeated
/// name, as arrow's `index_of` finds it. For looking up many of them, which
/// one at a time costs a pass over the schema each.
fn columns_by_name(schema: &Schema) -> HashMap<&str, (usize, &Field)> {
    let mut columns = HashMap::with_capacity(schema.fields().len());
    for (at, field) in schema.fields().iter().enumerate() {
        columns
            .entry(field.name().as_str())
            .or_insert((at, field.as_ref()));
    }
    columns
}

/// Where each of `fts_columns` sits in `schema`; `None` for one it does not
/// hold. A table without text columns does not pay for a pass over its schema.
pub(crate) fn fts_column_positions(
    schema: &Schema,
    fts_columns: &[FtsConfig],
) -> Vec<Option<usize>> {
    if fts_columns.is_empty() {
        return Vec::new();
    }
    let columns = columns_by_name(schema);
    fts_columns
        .iter()
        .map(|fc| columns.get(fc.column.as_str()).map(|&(at, _)| at))
        .collect()
}

/// The FTS builder `opts` describes, with every text column registered
/// under its analysis chain and the table's length statistics; `None`
/// for a build without text columns.
fn fts_builder_for(opts: &BuilderOptions) -> Result<Option<FtsBuilder>, BuildError> {
    if opts.fts_columns.is_empty() {
        return Ok(None);
    }
    let mut fb = match &opts.scratch {
        Some(dir) => FtsBuilder::with_scratch(dir.clone())?,
        None => FtsBuilder::new(),
    };
    for fc in &opts.fts_columns {
        // The whole chain, not just the base: a column that declares a
        // stopword set or a stemmer must be indexed through them, or the
        // postings would hold unfiltered terms while every query filtered.
        let tok = match fc.analyzer {
            // The terms of the revision the column records: a build carrying
            // an older one writes that revision's terms, which a query reads
            // the file by.
            Analyzer::JsonPath => Arc::new(JsonPathTokenizer::at_revision(fc.analysis_revision())),
            _ => chain_tokenizer(fc.analyzer, fc.stopwords, fc.stemmer),
        };
        let id =
            fb.register_column_with_tokenizer(fc.column.clone(), fc.positions, tok, fc.bm25)?;
        if let Some(corpus) = opts.fts_corpus_stats.get(&fc.column) {
            fb.set_corpus_length_stats(id, *corpus);
        }
        // The flag index is read only as sets of rows: nothing ranks it.
        if fc.column == FLAGS_COLUMN {
            fb.set_unscored(id);
        }
    }
    Ok(Some(fb))
}

/// Tokenize `batch`'s rows into `fb`, column by column, the rows taking
/// document ids from `first_doc` on. `fts_col_idxs` is where each FTS
/// column sits in the batch's schema; an unstored column absent from the
/// schema (the merge-source shape) has no text here, and its postings
/// arrive prebuilt. A list column is indexed element by element (see
/// [`index_list_rows`]).
pub(crate) fn index_fts_rows(
    fb: &mut FtsBuilder,
    fts_col_idxs: &[Option<usize>],
    flags: Option<&FlagColumns>,
    batch: &RecordBatch,
    first_doc: u32,
) -> Result<(), BuildError> {
    if let Some(flags) = flags {
        flags.index(fb, batch, first_doc)?;
    }
    for (col_id, idx) in fts_col_idxs.iter().enumerate() {
        let Some(schema_idx) = *idx else {
            continue;
        };
        let arr = batch.column(schema_idx);
        if is_string_list(arr.data_type()) {
            index_list_rows(fb, col_id as u32, arr.as_ref(), first_doc)?;
            continue;
        }
        let strs = arr
            .as_any()
            .downcast_ref::<LargeStringArray>()
            .expect("schema validated as LargeUtf8");
        for row in 0..batch.num_rows() {
            let local_doc_id = first_doc + row as u32;
            if strs.is_null(row) {
                fb.add_null_doc(col_id as u32, local_doc_id)?;
            } else {
                fb.add_doc(col_id as u32, local_doc_id, strs.value(row))?;
            }
        }
    }
    Ok(())
}

/// Index `list`, a `keyword` list column's rows, into `fb` as its column
/// `column`, the rows taking document ids from `first_doc` on. Each
/// distinct element of a row is one term of the row's document, whole, so
/// a lookup of any element finds the row; the row's length is its count of
/// distinct elements, and a null or empty list is an empty document. A
/// row's postings go in as prebuilt ones, as the flag index's do: the
/// elements are already the terms.
fn index_list_rows(
    fb: &mut FtsBuilder,
    column: u32,
    list: &dyn Array,
    first_doc: u32,
) -> Result<(), BuildError> {
    let mut elements: Vec<(usize, &str)> = Vec::new();
    each_list_element(list, |row, element| elements.push((row, element)));
    // By row, so each term's documents go in ascending, as the postings
    // must; a repeated element of a row is one term of it.
    elements.sort_unstable();
    elements.dedup();
    let mut lengths = vec![0u32; list.len()];
    for (row, element) in elements {
        let doc = u32::try_from(row)
            .ok()
            .and_then(|row| first_doc.checked_add(row))
            .ok_or_else(|| {
                BuildError::Io(Error::other(format!(
                    "list row {row} from document {first_doc} is past u32"
                )))
            })?;
        fb.add_prebuilt_term_posting(column, element, FtsDocId::new(doc), 1, &[])?;
        lengths[row] += 1;
    }
    fb.append_prebuilt_doc_lengths(column, &lengths);
    Ok(())
}

/// Index one batch's full-text columns into `fts_builder`, the rows
/// taking document ids from `first_doc` on. `fts_col_idxs` is where each
/// full-text column sits in `batch`'s schema, parallel to
/// `opts.fts_columns`; one it does not carry (`None`) is recorded as an
/// empty document of every row when the body leaves the column out.
fn index_fts_batch_at(
    fts_builder: &mut Option<FtsBuilder>,
    opts: &BuilderOptions,
    fts_col_idxs: &[Option<usize>],
    flags: Option<&FlagColumns>,
    batch: &RecordBatch,
    n_rows: u32,
    first_doc: u32,
) -> Result<(), BuildError> {
    let Some(fb) = fts_builder.as_mut() else {
        return Ok(());
    };
    debug_assert_eq!(n_rows as usize, batch.num_rows());
    index_fts_rows(fb, fts_col_idxs, flags, batch, first_doc)?;
    index_omitted_as_null(fb, opts, fts_col_idxs, first_doc, n_rows)
}

/// The index-only full-text column a superfile keeps of its boolean
/// columns. Each row is one document whose terms are the field ids of the
/// boolean columns true in that row, so the rows where a column is true are
/// the postings of its id: a filter on flags, and a count of it, is a
/// combination of bitmaps, and the table's term index sends a lookup only to
/// the superfiles where the flag is ever true. No batch carries it: the
/// build derives it from the rows wherever it tokenizes them.
pub(crate) const FLAGS_COLUMN: &str = "inf.flags";

/// What feeds a build's flag index ([`FLAGS_COLUMN`]): where that column
/// sits among the build's full-text columns, and the term each boolean
/// column's true rows are filed under (its field id in decimal), by name.
#[derive(Debug)]
pub(crate) struct FlagColumns {
    column: u32,
    terms: HashMap<String, String>,
}

impl FlagColumns {
    /// The flag index `opts` builds; `None` when it builds none.
    fn of(opts: &BuilderOptions) -> Result<Option<Arc<Self>>, BuildError> {
        let Some(column) = opts
            .fts_columns
            .iter()
            .position(|c| c.column == FLAGS_COLUMN)
        else {
            return Ok(None);
        };
        let column = u32::try_from(column).map_err(|_| {
            BuildError::Io(Error::other(format!(
                "the flag index is full-text column {column}, past u32"
            )))
        })?;
        let terms = opts
            .schema
            .fields()
            .iter()
            .filter(|f| f.data_type() == &DataType::Boolean)
            .filter_map(|f| Some((f.name().clone(), field_id_of(f)?.to_string())))
            .collect();
        Ok(Some(Arc::new(Self { column, terms })))
    }

    /// These flags under the names a file stores them by, matched by field id:
    /// a file written before a rename holds a flag under its old name, and a
    /// column under a dropped one's name is no flag of this build.
    fn as_stored(&self, stored: &Schema) -> Self {
        let live: HashSet<&str> = self.terms.values().map(String::as_str).collect();
        let terms = stored
            .fields()
            .iter()
            .filter(|f| f.data_type() == &DataType::Boolean)
            .filter_map(|f| {
                let term = match field_id_of(f) {
                    Some(id) => id.to_string(),
                    // A file from before field ids holds each column under its name.
                    None => self.terms.get(f.name())?.clone(),
                };
                live.contains(term.as_str())
                    .then(|| (f.name().clone(), term))
            })
            .collect();
        Self {
            column: self.column,
            terms,
        }
    }

    /// File `batch`'s flags, its rows taking document ids from `first_doc`
    /// on, into `fb`: each boolean column's true rows (set and not null) as
    /// the postings of its term, read straight from the column's bits, and
    /// one more true flag in `counts[row]` for each. A batch may hold any of
    /// the build's columns, so a merge writing a row group a range of
    /// columns at a time sums each row's count over its passes.
    fn add(
        &self,
        fb: &mut FtsBuilder,
        batch: &RecordBatch,
        first_doc: u32,
        counts: &mut [u32],
    ) -> Result<(), BuildError> {
        if counts.len() < batch.num_rows() {
            return Err(BuildError::Io(Error::other(format!(
                "flag counts for {} rows, but the batch holds {}",
                counts.len(),
                batch.num_rows()
            ))));
        }
        let schema = batch.schema();
        for (field, column) in schema.fields().iter().zip(batch.columns()) {
            let Some(term) = self.terms.get(field.name()) else {
                continue;
            };
            let values = column
                .as_any()
                .downcast_ref::<BooleanArray>()
                .ok_or_else(|| {
                    BuildError::Io(Error::other(format!(
                        "flag column {:?} holds {}, not booleans",
                        field.name(),
                        column.data_type()
                    )))
                })?;
            if values.true_count() == 0 {
                continue;
            }
            let trues = match values.nulls() {
                Some(nulls) => values.values() & nulls.inner(),
                None => values.values().clone(),
            };
            for row in trues.set_indices() {
                let doc = u32::try_from(row)
                    .ok()
                    .and_then(|row| first_doc.checked_add(row))
                    .ok_or_else(|| {
                        BuildError::Io(Error::other(format!(
                            "flag row {row} from document {first_doc} is past u32"
                        )))
                    })?;
                fb.add_prebuilt_term_posting(self.column, term, FtsDocId::new(doc), 1, &[])?;
                counts[row] += 1;
            }
        }
        Ok(())
    }

    /// File `batch`'s flags whole, its rows taking document ids from
    /// `first_doc` on: [`Self::add`], then each row's count of true flags as
    /// its length.
    fn index(
        &self,
        fb: &mut FtsBuilder,
        batch: &RecordBatch,
        first_doc: u32,
    ) -> Result<(), BuildError> {
        let mut counts = vec![0u32; batch.num_rows()];
        self.add(fb, batch, first_doc, &mut counts)?;
        fb.append_prebuilt_doc_lengths(self.column, &counts);
        Ok(())
    }
}

/// Record `n_rows` rows from `first_doc` on as empty documents of each
/// full-text column the rows do not carry because the body leaves it out
/// ([`BuilderOptions::body_omits`]): it is null in every one of them.
fn index_omitted_as_null(
    fb: &mut FtsBuilder,
    opts: &BuilderOptions,
    fts_col_idxs: &[Option<usize>],
    first_doc: u32,
    n_rows: u32,
) -> Result<(), BuildError> {
    if opts.body_omits.is_empty() {
        return Ok(());
    }
    for (col_id, (config, idx)) in opts.fts_columns.iter().zip(fts_col_idxs).enumerate() {
        if idx.is_none() && opts.body_omits.contains(&config.column) {
            fb.add_null_docs(col_id as u32, first_doc, n_rows)?;
        }
    }
    Ok(())
}

/// `batch`'s full-text columns in `schema`'s order, by name, and where
/// each one sits in the returned batch. A nullable column the batch lacks
/// is null; a required one it lacks is an error.
fn shaped_fts_columns(
    batch: &RecordBatch,
    schema: &Arc<Schema>,
    fts_col_idxs: &[Option<usize>],
) -> Result<(RecordBatch, Vec<Option<usize>>), BuildError> {
    let mut fields: Vec<Arc<Field>> = Vec::with_capacity(fts_col_idxs.len());
    let mut columns: Vec<ArrayRef> = Vec::with_capacity(fts_col_idxs.len());
    let mut shaped_idxs = Vec::with_capacity(fts_col_idxs.len());
    for idx in fts_col_idxs {
        let Some(idx) = *idx else {
            shaped_idxs.push(None);
            continue;
        };
        let field = schema.field(idx);
        let column = match batch.column_by_name(field.name()) {
            Some(column) => Arc::clone(column),
            None if field.is_nullable() => new_null_array(field.data_type(), batch.num_rows()),
            None => return Err(BuildError::BatchReadError),
        };
        shaped_idxs.push(Some(columns.len()));
        fields.push(Arc::clone(&schema.fields()[idx]));
        columns.push(column);
    }
    let schema = Arc::new(Schema::new_with_metadata(fields, schema.metadata().clone()));
    let batch = RecordBatch::try_new_with_options(
        schema,
        columns,
        &RecordBatchOptions::new().with_row_count(Some(batch.num_rows())),
    )
    .map_err(|_| BuildError::BatchReadError)?;
    Ok((batch, shaped_idxs))
}

/// Finalize the FTS + vector blobs to two scratch temp files. At corpus scale
/// the positional FTS blob is multi-GB; streaming it (and the vector blob) to
/// disk instead of a `Vec` keeps a memory-tight build or merge under its RSS
/// budget. `reopen()` gives an independent handle at offset 0, so the write
/// handle here and the read handle at splice time don't share a cursor. The
/// files are created under `scratch`.
fn stream_index_blobs_to_scratch(
    fts_builder: Option<FtsBuilder>,
    vec_builder: Option<VectorBuilder>,
    cell_posting_builder: Option<CellPostingBuilder>,
    prebuilt_multi_cell: Option<Vec<(u32, MergedIvfSubsection)>>,
    serial: bool,
    scratch: &Path,
) -> Result<(NamedTempFile, NamedTempFile), BuildError> {
    let fts_file = NamedTempFile::new_in(scratch)?;
    let vec_file = NamedTempFile::new_in(scratch)?;

    let fts_write = fts_file.reopen().map_err(BuildError::Io)?;
    let vec_write = vec_file.reopen().map_err(BuildError::Io)?;
    let mut fw = BufWriter::new(fts_write);
    let mut vw = BufWriter::new(vec_write);

    finish_index_blobs_streamed(
        fts_builder,
        vec_builder,
        cell_posting_builder,
        prebuilt_multi_cell,
        &mut fw,
        &mut vw,
        serial,
    )?;

    fw.flush().map_err(BuildError::Io)?;
    vw.flush().map_err(BuildError::Io)?;

    Ok((fts_file, vec_file))
}

/// `kvs` plus the key naming the packed sidecar's layout. An empty sidecar
/// adds no key (no sidecar, Parquet fallback), the shape older readers
/// already handle.
fn kvs_naming_id_layout<R>(
    kvs: &[(String, String)],
    ids: &PackedIdOutput<R>,
) -> Vec<(String, String)> {
    let mut kvs = kvs.to_vec();
    if !ids.is_empty() {
        kvs.push((
            kv::IDS_LAYOUT.to_string(),
            kv::IDS_LAYOUT_PACKED.to_string(),
        ));
    }
    kvs
}

/// The range index region a splice writes, boxed so every build path hands
/// the splice one type.
type RangeRegion = RangeStream<Box<dyn Read>>;

/// `specs` resolved against `schema`, the schema of the rows the region is
/// built from: each column found by its field id, under the name `schema`
/// gives it. A column `schema` does not hold (added after those rows were
/// written), or holds in a type keyed another way, is left out: those rows
/// have nothing to index under it. By id, not name, so a renamed column is
/// still found and a dropped name reused for a new column never picks up
/// the old column's values.
fn range_specs_in(specs: Vec<RangeColumnSpec>, schema: &Schema) -> Vec<RangeColumnSpec> {
    // Per wanted id, the first field carrying it: one walk of `schema`, not one per spec.
    let at = first_positions(
        specs.iter().map(|spec| spec.field_id),
        schema
            .fields()
            .iter()
            .map(|f| field_id_of(f).map(|id| id.0)),
    );
    specs
        .into_iter()
        .filter_map(|spec| {
            let field = schema.field(at[&spec.field_id]? as usize);
            (KeyKind::of(field.data_type()) == Some(spec.kind)).then(|| RangeColumnSpec {
                name: field.name().clone(),
                ..spec
            })
        })
        .collect()
}

/// The range index region over `batches`, the superfile's rows in file
/// order, for `specs` (already resolved against the batches' schema by
/// [`range_specs_in`]). `id_column` names the id column the batches carry,
/// so the region keeps the rows sharing a key in its order. The build
/// spills under `scratch`. No region when `specs` is empty.
fn range_region_of<I>(
    batches: I,
    specs: &[RangeColumnSpec],
    id_column: Option<&str>,
    scratch: &Path,
) -> Result<RangeRegion, BuildError>
where
    I: IntoIterator<Item = Result<RecordBatch, ArrowError>>,
{
    if specs.is_empty() {
        return Ok(RangeStream {
            region: Box::new(io::empty()),
            length: 0,
            directory_length: 0,
        });
    }
    let region = range::build_region(batches, specs, id_column, scratch).map_err(BuildError::Io)?;
    let length = region.len();
    let directory_length = region.directory.len() as u64;
    Ok(RangeStream {
        region: Box::new(Cursor::new(region.directory).chain(region.blocks)),
        length,
        directory_length,
    })
}

/// The range index region over rows the build holds decoded: `batches`,
/// in the order the body encodes them, under `schema`. No read of the
/// body: the rows it was encoded from are these.
fn range_region_of_batches(
    batches: &[RecordBatch],
    schema: &Schema,
    opts: &BuilderOptions,
) -> Result<RangeRegion, BuildError> {
    let specs = range_specs_in(opts.range_column_specs(), schema);
    let id_column = schema
        .index_of(&opts.id_column)
        .is_ok()
        .then_some(opts.id_column.as_str());
    range_region_of(
        batches.iter().cloned().map(Ok),
        &specs,
        id_column,
        &opts.scratch_dir(),
    )
}

/// The range index region over the rows of a Parquet body, for the columns
/// `opts` range-indexes ([`BuilderOptions::range_columns`]): for a body
/// whose rows the build no longer holds (a merge streams them through the
/// encoder and drops them) or never decoded (a carried body). Read back
/// from the body, projecting those columns and the id column alone, in the
/// file's row order.
/// `body` holds the row groups at the offsets `metadata` records; a body
/// with no footer of its own is fine, since the footer is never read.
/// No region when `opts` names no range column the body holds.
fn range_region_of_body<R: ChunkReader + 'static>(
    body: R,
    metadata: Arc<ParquetMetaData>,
    opts: &BuilderOptions,
) -> Result<RangeRegion, BuildError> {
    if opts.range_columns.is_empty() {
        return range_region_of(iter::empty(), &[], None, &opts.scratch_dir());
    }
    let parquet = |e: ParquetError| BuildError::Io(Error::other(e));
    let arrow_meta =
        ArrowReaderMetadata::try_new(metadata, ArrowReaderOptions::new()).map_err(parquet)?;
    let specs = range_specs_in(opts.range_column_specs(), arrow_meta.schema());
    if specs.is_empty() {
        return range_region_of(iter::empty(), &[], None, &opts.scratch_dir());
    }
    let id_root = arrow_meta.schema().index_of(&opts.id_column).ok();
    let roots: Vec<usize> = specs
        .iter()
        .filter_map(|spec| arrow_meta.schema().index_of(&spec.name).ok())
        .chain(id_root)
        .collect();
    let projection = ProjectionMask::roots(arrow_meta.parquet_schema(), roots);
    let batches = ParquetRecordBatchReaderBuilder::new_with_metadata(body, arrow_meta)
        .with_projection(projection)
        .build()
        .map_err(parquet)?;
    range_region_of(
        batches,
        &specs,
        id_root.map(|_| opts.id_column.as_str()),
        &opts.scratch_dir(),
    )
}

/// The typed JSON paths region over rows the build holds decoded: `batches`,
/// in the order the body encodes them, under `schema`, cut into the body's
/// row groups of `row_groups` rows. No region when `opts` stores no column's
/// paths typed, or the rows hold no JSON path.
fn paths_region_of_batches(
    batches: &[RecordBatch],
    schema: &Schema,
    row_groups: &[usize],
    opts: &BuilderOptions,
) -> Result<PathsRegion, BuildError> {
    let columns = opts.json_paths_columns_in(schema);
    if columns.is_empty() {
        return Ok(PathsRegion::none());
    }
    json_paths::build_region(
        || Ok(batches.iter().cloned().map(Ok)),
        row_groups,
        &columns,
        opts.compression,
        &opts.scratch_dir(),
    )
    .map_err(|e| BuildError::Io(e.into()))
}

/// The typed JSON paths region over the rows of a Parquet body, for the
/// columns `opts` stores typed paths of: for a body whose rows the build no
/// longer holds, or never decoded. `open` gives the body and its metadata;
/// the rows are read twice, projecting those columns alone, and the
/// region's row groups repeat the body's.
fn paths_region_of_body<R, O>(open: O, opts: &BuilderOptions) -> Result<PathsRegion, BuildError>
where
    R: ChunkReader + 'static,
    O: Fn() -> io::Result<(R, Arc<ParquetMetaData>)>,
{
    if opts.json_paths.is_empty() {
        return Ok(PathsRegion::none());
    }
    let parquet = |e: ParquetError| BuildError::Io(Error::other(e));
    let (_, metadata) = open().map_err(BuildError::Io)?;
    let row_groups: Vec<usize> = metadata
        .row_groups()
        .iter()
        .map(|rg| rg.num_rows() as usize)
        .collect();
    let arrow_meta =
        ArrowReaderMetadata::try_new(metadata, ArrowReaderOptions::new()).map_err(parquet)?;
    let columns = opts.json_paths_columns_in(arrow_meta.schema());
    if columns.is_empty() {
        return Ok(PathsRegion::none());
    }
    let roots: Vec<usize> = columns
        .iter()
        .filter_map(|c| arrow_meta.schema().index_of(&c.name).ok())
        .collect();
    let projection = ProjectionMask::roots(arrow_meta.parquet_schema(), roots);
    let read = || -> Result<_, json_paths::RegionError> {
        let (body, metadata) = open()?;
        let arrow_meta = ArrowReaderMetadata::try_new(metadata, ArrowReaderOptions::new())?;
        Ok(
            ParquetRecordBatchReaderBuilder::new_with_metadata(body, arrow_meta)
                .with_projection(projection.clone())
                .build()?,
        )
    };
    json_paths::build_region(
        read,
        &row_groups,
        &columns,
        opts.compression,
        &opts.scratch_dir(),
    )
    .map_err(|e| BuildError::Io(e.into()))
}

/// Splice an encoded body, the two on-disk blobs, the packed stable-id
/// sidecar and the range index region to `output`, streaming the blobs
/// off disk so neither is ever resident. Cheap relative to the encode —
/// byte appends + a footer rewrite.
fn splice_body_and_blobs_to<W: Write, R: Read>(
    body: EncodedBody,
    fts_file: NamedTempFile,
    vec_file: NamedTempFile,
    ids: PackedIdOutput<R>,
    range: RangeRegion,
    paths: PathsRegion,
    kvs: &[(String, String)],
    output: W,
) -> Result<ParquetLayout, BuildError> {
    let fts_length = fts_file.as_file().metadata().map_err(BuildError::Io)?.len();
    let vec_length = vec_file.as_file().metadata().map_err(BuildError::Io)?.len();
    let kvs = kvs_naming_id_layout(kvs, &ids);
    let ids_length = ids.len();
    let PackedIdOutput {
        directory, blocks, ..
    } = ids;
    // The directory first, then the blocks from wherever they were packed to.
    let layout = splice_index_streams_to(
        body,
        BufReader::new(fts_file.reopen().map_err(BuildError::Io)?),
        fts_length,
        BufReader::new(vec_file.reopen().map_err(BuildError::Io)?),
        vec_length,
        Cursor::new(directory).chain(blocks),
        ids_length,
        range,
        paths,
        &kvs,
        output,
    )?;
    Ok(layout)
}

/// Streaming counterpart of [`finish_index_blobs`]: writes the FTS blob to
/// `fts_out` and the vector blob to `vec_out` instead of returning them as
/// `Vec<u8>`, so the corpus-sized positional FTS blob (and the vector blob)
/// never materialize whole in RAM. Same builder-combination semantics; the
/// `FtsBuilder`/`VectorBuilder` finalizers already stream through a
/// `Write` sink (spilling to their own scratch when a column overflowed).
fn finish_index_blobs_streamed<Wf: Write + Send, Wv: Write + Send>(
    fts_builder: Option<FtsBuilder>,
    vec_builder: Option<VectorBuilder>,
    cell_posting_builder: Option<CellPostingBuilder>,
    prebuilt_multi_cell: Option<Vec<(u32, MergedIvfSubsection)>>,
    fts_out: &mut Wf,
    vec_out: &mut Wv,
    serial: bool,
) -> Result<(), BuildError> {
    if let Some(cells) = prebuilt_multi_cell {
        if vec_builder.is_some() || cell_posting_builder.is_some() {
            return Err(BuildError::VectorSchemaMismatch(
                "mixed ivf, cell_posting, and multi-cell builders".into(),
            ));
        }
        finish_merged_cells_to(&cells, vec_out)?;
        if let Some(fb) = fts_builder {
            fb.finish_to(fts_out)?;
        }
        return Ok(());
    }
    match (fts_builder, vec_builder, cell_posting_builder) {
        (Some(fb), Some(vb), None) if serial => {
            fb.finish_to(fts_out)?;
            vb.finish_to(vec_out)?;
        }
        (Some(fb), Some(vb), None) => {
            // Disjoint sinks, so the two finalizers can run concurrently.
            let (fts_res, vec_res) =
                rayon::join(|| fb.finish_to(fts_out), || vb.finish_to(vec_out));
            fts_res?;
            vec_res?;
        }
        (Some(fb), None, Some(cb)) => {
            fb.finish_to(fts_out)?;
            vec_out.write_all(&cb.finish()?).map_err(BuildError::Io)?;
        }
        (Some(fb), None, None) => fb.finish_to(fts_out)?,
        (None, Some(vb), None) => vb.finish_to(vec_out)?,
        (None, None, Some(cb)) => vec_out.write_all(&cb.finish()?).map_err(BuildError::Io)?,
        (None, None, None) => {}
        _ => {
            return Err(BuildError::VectorSchemaMismatch(
                "mixed ivf, cell_posting, and multi-cell builders".into(),
            ));
        }
    }
    Ok(())
}

/// Reject user-supplied column names that would collide with
/// infino's internal byte-protocol or KV-key conventions:
///
/// - `\x1F` (ASCII Unit Separator) is the term dictionary's
///   `(column_id, term)` separator. A column name containing
///   it would break the term dictionary decode path that splits on it.
/// - The `inf.` prefix is reserved for the infino-managed
///   Parquet KV metadata keys (`inf.format`, `inf.fts.columns`,
///   etc.). Allowing a user column to start with it would risk
///   collision with future infino-defined keys.
///
/// Called at `SuperfileBuilder::new` for every FTS and vector
/// column. The supertable layer carries the same check (under
/// the same name) on its own column lists so callers see the
/// typed error at the earliest possible construction point.
fn check_user_column_name(name: &str) -> Result<(), BuildError> {
    if !validate_column_name(name) {
        return Err(BuildError::ReservedSeparatorInColumnName(name.to_string()));
    }
    if name.starts_with(format::RESERVED_PREFIX) {
        return Err(BuildError::ReservedPrefixInColumnName(name.to_string()));
    }
    Ok(())
}

/// One BM25 parameter as JSON. `{:?}` on an `f32` is the shortest
/// decimal that round-trips back to the same bits, and always carries a
/// `.`, so the value the reader deserializes is bit-for-bit the value
/// the bounds were baked with — which is what makes the
/// `params == query` comparison in the reader exact rather than
/// approximate.
fn fts_param_json(v: f32) -> String {
    format!("{v:?}")
}

/// Builder options for a merge: the first input's shape, with every FTS
/// column's analysis revision lowered to the lowest any input holds.
///
/// A merge's output is only as re-analyzed as its oldest input, and
/// `new_from_reader` can only see one — see
/// [`BuilderOptions::lower_analysis_revision_to`].
/// The options a merge of `inputs` builds its output with: `base` — the
/// table's schema and index config, as the snapshot derives them — laid
/// out as the inputs are (a merge of packed multi-cell files writes a
/// packed file), with every text column's analysis revision lowered to the
/// oldest among the inputs so carried postings stay honest.
pub(crate) fn merge_builder_opts(
    inputs: &[MergeInput],
    base: BuilderOptions,
) -> Result<BuilderOptions, BuildError> {
    let first = inputs.first().ok_or(BuildError::BatchReadError)?;
    let layout = match first.reader.vec() {
        Some(v) if v.is_multi_cell() => VectorLayout::MultiCellIvf,
        None if first.reader.is_packed_without_vectors() => VectorLayout::MultiCellIvf,
        _ => base.vector_layout,
    };
    let mut opts = base.with_vector_layout(layout).into_merge_source_shape();
    for input in inputs {
        opts.lower_analysis_revision_to(&input.reader);
    }
    Ok(opts)
}

/// Some of a gathered row group's rows (see
/// [`SuperfileBuilder::copy_gathered_in_passes`]): each input's read of the
/// file rows among them and how many those are, and where each of the rows,
/// in output order, finds itself among its input's rows read,
/// `(input, index)`.
struct GatheredSlice {
    reads: Vec<Option<(KeptRead, u64)>>,
    at: Vec<(u32, u32)>,
}

impl GatheredSlice {
    /// The rows `order`, `(input, file row)` in output order, of the inputs
    /// `open` reads.
    fn of(order: &[(u32, u32)], open: &[Option<PassInput>]) -> Result<Self, BuildError> {
        let mut rows: Vec<Vec<u64>> = vec![Vec::new(); open.len()];
        for &(i, row) in order {
            rows.get_mut(i as usize)
                .ok_or(BuildError::BatchReadError)?
                .push(u64::from(row));
        }
        for input_rows in &mut rows {
            input_rows.sort_unstable();
        }
        let at = order
            .iter()
            .map(|&(i, row)| {
                let index = rows[i as usize]
                    .binary_search(&u64::from(row))
                    .map_err(|_| BuildError::BatchReadError)?;
                Ok((
                    i,
                    u32::try_from(index).map_err(|_| BuildError::BatchReadError)?,
                ))
            })
            .collect::<Result<_, BuildError>>()?;
        let reads = rows
            .iter()
            .zip(open)
            .map(|(input_rows, input)| {
                let input = input.as_ref()?;
                let read = KeptRead::of_rows(input.metadata.metadata(), input_rows)?;
                Some((read, input_rows.len() as u64))
            })
            .collect();
        Ok(Self { reads, at })
    }

    /// The reads of these rows.
    fn source<'a>(
        &'a self,
        inputs: &'a [MergeInput],
        open: &'a [Option<PassInput>],
        window: DecodeWindow,
    ) -> GroupRead<'a> {
        GroupRead {
            inputs,
            open,
            reads: &self.reads,
            window,
        }
    }
}

/// The rows a merge reads for some of a row group: the inputs, those open
/// to be read, each input's read of its rows there and how many those are
/// (`None` for an input holding none), and the decode window.
#[derive(Clone, Copy)]
struct GroupRead<'a> {
    inputs: &'a [MergeInput],
    open: &'a [Option<PassInput>],
    reads: &'a [Option<(KeptRead, u64)>],
    window: DecodeWindow,
}

/// A merge's decoded batches, one at a time.
type DecodedBatches<'a> = Box<dyn Iterator<Item = Result<RecordBatch, BuildError>> + Send + 'a>;

impl<'a> GroupRead<'a> {
    /// Input `i`'s rows, the fields of `schema` of them, reshaped to
    /// `schema` as [`adapted_batches`] reshapes them.
    fn input(self, i: usize, schema: SchemaRef) -> Result<DecodedBatches<'a>, BuildError> {
        let Some((read, rows)) = self.reads[i].as_ref() else {
            return Ok(Box::new(iter::empty()));
        };
        let open = self.open[i].as_ref().ok_or(BuildError::BatchReadError)?;
        read_rows(&self.inputs[i], open, read, *rows, schema, self.window)
    }

    /// Every input's rows, in input order, the fields of `schema` of them.
    fn batches(self, schema: SchemaRef) -> DecodedBatches<'a> {
        Box::new(
            (0..self.inputs.len()).flat_map(move |i| -> DecodedBatches<'a> {
                match self.input(i, Arc::clone(&schema)) {
                    Ok(batches) => batches,
                    Err(e) => Box::new(iter::once(Err(e))),
                }
            }),
        )
    }
}

/// The `rows` rows of `input` that `read` names, the fields of `schema` of
/// them, reshaped to `schema` as [`adapted_batches`] reshapes them, in
/// batches of what `window` holds.
fn read_rows<'a>(
    input: &'a MergeInput,
    open: &'a PassInput,
    read: &'a KeptRead,
    rows: u64,
    schema: SchemaRef,
    window: DecodeWindow,
) -> Result<DecodedBatches<'a>, BuildError> {
    let metadata = &open.metadata;
    let names: Vec<&str> = schema.fields().iter().map(|f| f.name().as_str()).collect();
    let stored = input.stored_names(&names);
    let file_schema = metadata.schema();
    let columns: Vec<usize> = positions_by_name(
        stored.iter().copied(),
        file_schema.fields().iter().map(|f| f.name().as_str()),
    )
    .iter()
    .flatten()
    .collect();
    let read_names: HashSet<&str> = stored.iter().copied().collect();
    let batch_rows = window.batch_rows(&open.values, &schema, Some(&read_names));
    let adapter = input.adapter.as_ref();
    let reshape = move |batch: RecordBatch| -> Result<RecordBatch, BuildError> {
        let batch = match adapter {
            Some(_) => batch,
            None => project_to(&batch, &schema)?,
        };
        let batch = adapt_batch(batch, adapter, &schema)?;
        share_null_columns(batch).map_err(|e| BuildError::Footer(e.into()))
    };
    if columns.is_empty() {
        // The file stores none of these columns: its rows read as nulls,
        // counted without a read.
        let step = batch_rows as u64;
        return Ok(Box::new((0..rows).step_by(batch_rows).map(move |at| {
            let options = RecordBatchOptions::new()
                .with_row_count(Some(usize::try_from(step.min(rows - at)).unwrap_or(0)));
            let empty =
                RecordBatch::try_new_with_options(Arc::new(Schema::empty()), Vec::new(), &options)
                    .map_err(|e| BuildError::Footer(e.into()))?;
            reshape(empty)
        })));
    }
    let batches = input
        .reader
        .kept_record_batches(metadata, read, &columns, batch_rows)
        .map_err(|_| BuildError::BatchReadError)?;
    Ok(Box::new(batches.map(move |batch| {
        reshape(batch.map_err(|_| BuildError::BatchReadError)?)
    })))
}

/// About what one row of `schema`'s fields decodes to, in whichever of
/// `inputs` decodes it largest, where `values` gives each input's
/// [`value_bytes_per_row`] (`None` for an input not read).
fn pass_row_bytes<'v>(
    schema: &Schema,
    inputs: &[MergeInput],
    values: impl Iterator<Item = Option<&'v HashMap<String, u64>>>,
) -> u64 {
    inputs
        .iter()
        .zip(values)
        .filter_map(|(input, values)| Some(input.stored_row_bytes(values?, schema)))
        .max()
        .unwrap_or(0)
}

/// Runs of fields, in order, each at most `width` long and, but for a field
/// alone, holding no more than `budget` bytes, where `field_bytes` is what
/// each field holds.
fn cut_passes(field_bytes: &[u64], width: usize, budget: u64) -> Vec<Range<usize>> {
    let width = width.max(1);
    let mut passes = Vec::new();
    let mut start = 0;
    let mut bytes = 0u64;
    for (field, &field_bytes) in field_bytes.iter().enumerate() {
        if field > start && (field - start >= width || bytes.saturating_add(field_bytes) > budget) {
            passes.push(start..field);
            start = field;
            bytes = 0;
        }
        bytes = bytes.saturating_add(field_bytes);
    }
    if start < field_bytes.len() {
        passes.push(start..field_bytes.len());
    }
    passes
}

/// The passes a gathered merge writes `schema`'s fields in
/// ([`cut_passes`]).
///
/// A pass is at most `window.pass_fields` long. Unless it is a field alone,
/// its `group_rows` rows hold no more than the window's held bytes. A row
/// counts at what it decodes to in the input that decodes those fields
/// largest, where `values` gives each input's [`value_bytes_per_row`].
fn gathered_passes(
    schema: &Schema,
    inputs: &[MergeInput],
    values: &[HashMap<String, u64>],
    group_rows: usize,
    window: DecodeWindow,
) -> Vec<Range<usize>> {
    let budget = (window.held_group_bytes as u64 / group_rows.max(1) as u64).max(1);
    let field_bytes: Vec<u64> = schema
        .fields()
        .iter()
        .map(|field| {
            let one = Schema::new(vec![Arc::clone(field)]);
            pass_row_bytes(&one, inputs, values.iter().map(Some))
        })
        .collect();
    cut_passes(&field_bytes, window.pass_fields, budget)
}

/// How a merge's output rows are made of its inputs' rows.
pub(crate) enum MergeRows {
    /// Every input's surviving rows, in input order.
    InputOrder,
    /// These batches, held by the caller, and their stats are the output's
    /// rows, in order.
    Held(Vec<RecordBatch>, Vec<SuperfileStats>),
    /// The inputs' rows in this order: `(input, file row)` per output row.
    Gathered(Vec<(u32, u32)>),
}

/// How a merge writes its body, and the rows it writes there: every
/// input's rows in input order, as whole rows through a
/// [`PlannedBodyEncoder`] or, for a body wider than [`PASS_FIELDS`], a pass
/// of fields at a time through a [`PassBodyEncoder`]; the inputs' rows in
/// an order of their own, `(input, file row)` per output row, by passes;
/// or batches the caller holds, as whole rows.
enum MergeBody {
    Rows(PlannedBodyEncoder),
    Passes(PassBodyEncoder),
    Gathered(PassBodyEncoder, Vec<(u32, u32)>),
    Held(PlannedBodyEncoder, Vec<RecordBatch>),
}

impl MergeBody {
    fn finish(self) -> Result<EncodedBody, BuildError> {
        Ok(match self {
            MergeBody::Rows(body) | MergeBody::Held(body, _) => body.finish()?,
            MergeBody::Passes(body) | MergeBody::Gathered(body, _) => body.finish()?,
        })
    }
}

/// What a pass-written merge keeps of an input while it reads it: the
/// footer it reads it through, and what a row of each of its columns holds
/// ([`value_bytes_per_row`]).
struct PassInput {
    metadata: ArrowReaderMetadata,
    values: HashMap<String, u64>,
}

/// One input to a merge: the file, the rows left out of the output, and
/// how the file's columns line up with the output's.
pub struct MergeInput {
    pub reader: Arc<SuperfileReader>,
    pub deleted: Option<Arc<RoaringBitmap>>,
    /// Resolves the output's columns in this file. `None` when the file
    /// must already have the output's shape, which is the case for a
    /// merge of files the same builder options wrote.
    pub adapter: Option<FileSchemaMap>,
}

impl MergeInput {
    /// An input that must already have the output's shape.
    pub fn same_shape(reader: Arc<SuperfileReader>, deleted: Option<Arc<RoaringBitmap>>) -> Self {
        Self {
            reader,
            deleted,
            adapter: None,
        }
    }

    /// The names this input stores the output's columns `names` under.
    fn stored_names<'n>(&'n self, names: &[&'n str]) -> Vec<&'n str> {
        match &self.adapter {
            Some(map) => map.stored_names(names),
            None => names.to_vec(),
        }
    }

    /// About what one row of this input decodes to, read as `schema`'s
    /// fields, where `values` is [`value_bytes_per_row`] of the file.
    fn stored_row_bytes(&self, values: &HashMap<String, u64>, schema: &Schema) -> u64 {
        let names: Vec<&str> = schema.fields().iter().map(|f| f.name().as_str()).collect();
        let stored: HashSet<&str> = self.stored_names(&names).into_iter().collect();
        decoded_row_bytes(values, schema, Some(&stored))
    }

    /// The names, in `out`, of the columns this input may hold a value in:
    /// every column of `out` the file stores, except a flat one its
    /// statistics show to be null in every row of every row group. A nested
    /// column is never judged by them, since a Parquet null count there
    /// also counts empty lists, and a column without statistics is taken to
    /// hold values.
    pub(crate) fn populated_columns(&self, out: &Schema) -> HashSet<String> {
        let metadata = self.reader.parquet_metadata();
        let file_schema = self.reader.schema();
        // Every lookup by name is one pass over all of `out`'s columns: one column at a time,
        // each scans every column, once per input of a merge.
        let names: Vec<&str> = out.fields().iter().map(|f| f.name().as_str()).collect();
        let stored: Vec<(&str, &str)> = match &self.adapter {
            Some(map) => names
                .iter()
                .zip(map.stored_columns(&names))
                .filter_map(|(&name, physical)| Some((name, physical?.name.as_str())))
                .collect(),
            None => names.iter().map(|&name| (name, name)).collect(),
        };
        let in_file = positions_by_name(
            stored.iter().map(|&(_, stored)| stored),
            file_schema.fields().iter().map(|f| f.name().as_str()),
        );
        let null_throughout = NullThroughout::of(&metadata);
        stored
            .iter()
            .zip(in_file.iter())
            .filter_map(|(&(name, stored), at)| {
                let in_file = file_schema.field(at?);
                let null = !in_file.data_type().is_nested() && null_throughout.holds(stored);
                (!null).then(|| name.to_owned())
            })
            .collect()
    }

    /// The input's surviving rows in the output's scalar shape, `batch_rows`
    /// rows to a decoded batch. Never joined into one batch: a string column
    /// can decode past what one `Utf8` array's offsets can hold.
    fn batches_of(
        &self,
        opts: &BuilderOptions,
        batch_rows: usize,
    ) -> Result<impl Iterator<Item = Result<RecordBatch, BuildError>> + use<'_>, BuildError> {
        adapted_batches(
            &self.reader,
            self.deleted.clone(),
            self.adapter.as_ref(),
            opts,
            Some(batch_rows),
        )
    }
}

/// Which flat columns of the file a [`ParquetMetaData`] describes are null in every row: every
/// row group records a null count equal to its rows. A row group with no null count, or no chunk
/// for the column, says nothing, and the column is taken to hold values. Built in one pass over
/// the column chunks, so asking about each column does not scan them.
struct NullThroughout<'m> {
    row_groups: usize,
    /// Per flat column, the last row group seen and how many record it null in every row.
    null_in: FxHashMap<&'m str, (usize, usize)>,
}

impl<'m> NullThroughout<'m> {
    fn of(metadata: &'m ParquetMetaData) -> Self {
        let mut null_in: FxHashMap<&str, (usize, usize)> = FxHashMap::default();
        for (g, rg) in metadata.row_groups().iter().enumerate() {
            for chunk in rg.columns() {
                let [name] = chunk.column_path().parts() else {
                    continue;
                };
                // Only a name's first chunk in a row group counts, so one group counts once.
                let (seen_in, null_groups) =
                    null_in.entry(name.as_str()).or_insert((usize::MAX, 0));
                if *seen_in == g {
                    continue;
                }
                *seen_in = g;
                let null = chunk
                    .statistics()
                    .and_then(|stats| stats.null_count_opt())
                    .is_some_and(|nulls| i64::try_from(nulls).is_ok_and(|n| n == rg.num_rows()));
                if null {
                    *null_groups += 1;
                }
            }
        }
        Self {
            row_groups: metadata.num_row_groups(),
            null_in,
        }
    }

    /// Whether the flat column `name` is null in every row of every row group.
    fn holds(&self, name: &str) -> bool {
        self.null_in.get(name).map_or(0, |&(_, groups)| groups) == self.row_groups
    }
}

/// `batch` with only the columns `schema` names, in `schema`'s order, or
/// as it is when it already has them all.
pub(crate) fn project_to(batch: &RecordBatch, schema: &Schema) -> Result<RecordBatch, BuildError> {
    if same_shape(&batch.schema(), schema) {
        return Ok(batch.clone());
    }
    // A commit's builder stores only the columns its rows fill, so on a sparse table the shapes
    // differ on nearly every batch: the names are matched once, not scanned for one by one.
    let input = batch.schema_ref().fields();
    let indices = positions_by_name(
        schema.fields().iter().map(|f| f.name().as_str()),
        input.iter().map(|f| f.name().as_str()),
    )
    .iter()
    .zip(schema.fields())
    .map(|(at, f)| {
        at.ok_or_else(|| {
            ArrowError::SchemaError(format!("column {:?} is not in the batch", f.name()))
        })
    })
    .collect::<Result<Vec<_>, _>>()
    .map_err(|e| BuildError::Footer(e.into()))?;
    batch
        .project(&indices)
        .map_err(|e| BuildError::Footer(e.into()))
}

/// Inputs that must already have the output's shape, from the readers a
/// merge of same-table files hands in.
pub fn same_shape_inputs(
    readers: &[(Arc<SuperfileReader>, Option<Arc<RoaringBitmap>>)],
) -> Vec<MergeInput> {
    readers
        .iter()
        .map(|(reader, deleted)| MergeInput::same_shape(Arc::clone(reader), deleted.clone()))
        .collect()
}

/// `reader`'s rows (minus `deleted`) reshaped to `opts.schema` by
/// [`adapt_batch`], one decoded batch at a time. Never joined into one
/// batch: a string column can decode past what one `Utf8` array's offsets
/// can hold.
///
/// A column null in every row of a batch, decoded or null-filled, leaves
/// as the batch's one shared null array of its type (see
/// [`share_null_columns`]). On a wide, sparse table nearly every column
/// of a batch is null, and the encoder holds a row group's batches before
/// it writes them: one null array per column would make each held row
/// cost the table's width.
fn adapted_batches<'a>(
    reader: &SuperfileReader,
    deleted: Option<Arc<RoaringBitmap>>,
    adapter: Option<&'a FileSchemaMap>,
    opts: &BuilderOptions,
    batch_rows: Option<usize>,
) -> Result<impl Iterator<Item = Result<RecordBatch, BuildError>> + use<'a>, BuildError> {
    check_id_column(reader, opts)?;
    let schema = Arc::clone(&opts.schema);
    let batches = reader
        .record_batches_of(deleted, batch_rows)
        .map_err(|_| BuildError::BatchReadError)?;
    // Check the file's shape even when no row survives to be read.
    adapt_batch(RecordBatch::new_empty(batches.schema()), adapter, &schema)?;
    Ok(batches.map(move |batch| {
        let batch = batch.map_err(|_| BuildError::BatchReadError)?;
        let batch = adapt_batch(batch, adapter, &schema)?;
        share_null_columns(batch).map_err(|e| BuildError::Footer(e.into()))
    }))
}

/// The id column is the table's identity and is matched by name: a file
/// whose id column is named otherwise belongs to another table.
fn check_id_column(reader: &SuperfileReader, opts: &BuilderOptions) -> Result<(), BuildError> {
    if reader.id_column() != opts.id_column {
        return Err(BuildError::IdColumnMismatch(
            opts.id_column.clone(),
            reader.id_column().to_string(),
        ));
    }
    Ok(())
}

/// `batch` reshaped to `schema`: as read when it already has that shape,
/// else through `adapter`, which null-fills a column the file predates,
/// casts one it holds in another type, and finds a renamed one by id.
fn adapt_batch(
    batch: RecordBatch,
    adapter: Option<&FileSchemaMap>,
    schema: &Arc<Schema>,
) -> Result<RecordBatch, BuildError> {
    // The adapter decides by id. A name the file shares with the table can
    // belong to a column that was dropped and added again under a new id,
    // whose old values must not ride through under the new column, so the
    // shape check alone admits a batch only when there is no adapter to ask.
    if let Some(map) = adapter
        && !map.is_identity()
    {
        return map
            .adapt(&batch, schema)
            .map_err(|e| BuildError::SchemaMismatch {
                mine: schema.to_string(),
                other: format!("{} ({e})", batch.schema()),
            });
    }
    if same_shape(&batch.schema(), schema) {
        return Ok(batch);
    }
    match adapter {
        Some(map) => map
            .adapt(&batch, schema)
            .map_err(|e| BuildError::SchemaMismatch {
                mine: schema.to_string(),
                other: format!("{} ({e})", batch.schema()),
            }),
        None => Err(BuildError::SchemaMismatch {
            mine: schema.to_string(),
            other: batch.schema().to_string(),
        }),
    }
}

/// Serialize `[FtsConfig]` to the JSON form stored in the
/// Parquet KV metadata key `inf.fts.columns`. Hand-rolled
/// because the shape is fixed + small and `serde_derive` on
/// `FtsConfig` would add a derived `Serialize` impl across
/// the format boundary purely to write five characters of
/// JSON per column.
///
/// Output shape per column:
/// `{"name":"<escaped>","field_id":<n>,"tokenizer":"standard","k1":<f>,"b":<f>}`.
/// `field_id` is the column's stable id, omitted when the builder's
/// schema was never stamped; readers then resolve the column by name.
/// `tokenizer` names the column's base analyzer, `standard`, `keyword` or
/// `pattern`. A reader that does not know the name refuses the file, so
/// it never queries terms split a different way. A stopword set and a
/// stemmer ride as
/// `"stopwords"` / `"stemmer"`, each emitted only when set; the reader
/// reconstructs the column's tokenizer from them for query-time
/// tokenization, and a missing filter field means the filter is off.
///
/// `k1` / `b` are written **unconditionally, defaults included**,
/// unlike `positions` and `stored`. Those two are booleans whose
/// absence has exactly one possible meaning, so they are omitted at
/// their default. A scoring
/// parameter is different: it is the provenance of the stored
/// block-max bounds, and a reader that has to infer it is a reader
/// that will infer wrong the day the recommended default moves. The
/// same lesson is recorded on `rerank_codec` in
/// `supertable::manifest::options_hash` — a data-determined value
/// belongs on disk, read back rather than re-derived.
fn fts_columns_json(cols: &[FtsConfig], field_id_of: impl Fn(&str) -> Option<FieldId>) -> String {
    let mut s = String::from("[");
    for (i, c) in cols.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        s.push_str(r#"{"name":""#);
        s.push_str(&escape_json(&c.column));
        s.push('"');
        if let Some(id) = field_id_of(&c.column) {
            s.push_str(r#","field_id":"#);
            s.push_str(&id.to_string());
        }
        s.push_str(r#","tokenizer":""#);
        s.push_str(c.analyzer.as_str());
        s.push('"');
        // Always emitted — see the function docs.
        s.push_str(r#","k1":"#);
        s.push_str(&fts_param_json(c.bm25.k1));
        s.push_str(r#","b":"#);
        s.push_str(&fts_param_json(c.bm25.b));
        // Analysis filters, each omitted when unset; readers treat
        // absence as the filter being off.
        if let Some(name) = c.stopwords.as_str() {
            s.push_str(r#","stopwords":""#);
            s.push_str(name);
            s.push('"');
        }
        if let Some(name) = c.stemmer.as_str() {
            s.push_str(r#","stemmer":""#);
            s.push_str(name);
            s.push('"');
        }
        // Omitted at its default; readers treat absence as false.
        if c.positions {
            s.push_str(r#","positions":true"#);
        }
        // Omitted at its default; readers treat absence as true.
        if !c.stored {
            s.push_str(r#","stored":false"#);
        }
        // Always emitted, zero included, so every column names the
        // analysis revision its terms were produced at.
        s.push_str(r#","analysis_revision":"#);
        s.push_str(&c.analysis_revision().to_string());
        s.push('}');
    }
    s.push(']');
    s
}

/// Serialize `[VectorConfig]` to the JSON form stored in the
/// legacy-named Parquet KV metadata key `inf.vec.columns`. Same hand-rolled
/// rationale as `fts_columns_json` — fixed shape, no derived
/// `Serialize` needed.
///
/// Output shape per column:
/// `{"column":"<escaped>","dim":<u>,"rot_seed":<u>,"metric":"<l2sq|cosine|negdot>"}`.
/// The reader at open time parses this back for the column name, dim, rot_seed,
/// and metric; the physical centroid count comes from each subsection's own
/// on-disk directory, not from this record.
fn vec_columns_json(
    cols: &[VectorConfig],
    field_id_of: impl Fn(&str) -> Option<FieldId>,
) -> String {
    let mut s = String::from("[");
    for (i, c) in cols.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        s.push_str(r#"{"column":""#);
        s.push_str(&escape_json(&c.column));
        s.push('"');
        if let Some(id) = field_id_of(&c.column) {
            s.push_str(r#","field_id":"#);
            s.push_str(&id.to_string());
        }
        s.push_str(r#","dim":"#);
        s.push_str(&c.dim.to_string());
        s.push_str(r#","rot_seed":"#);
        s.push_str(&c.rot_seed.to_string());
        s.push_str(r#","metric":""#);
        s.push_str(metric_str(c.metric));
        s.push_str("\"}");
    }
    s.push(']');
    s
}

/// Stable string label for each `Metric` variant — the form
/// stored in legacy `inf.vec.columns` JSON. Matches the strings the
/// reader's parser accepts; do not rename without updating
/// both sides.
fn metric_str(m: Metric) -> &'static str {
    match m {
        Metric::L2Sq => "l2sq",
        Metric::Cosine => "cosine",
        Metric::NegDot => "negdot",
    }
}

/// Minimal JSON string-value escape: quote, backslash, the
/// four whitespace escapes JSON requires, plus the
/// `\u00XX`-encoded form for any other control character
/// (< 0x20). All other characters (including all non-ASCII)
/// pass through unchanged — column names are arbitrary
/// UTF-8 and JSON strings are UTF-8 natively, so escaping
/// non-control non-quote characters would only bloat the
/// output.
fn escape_json(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

/// A superfile whose text index stores its documents in an order of its own, so its readers keep a
/// doc-id map: two inputs merged with a chosen order. For tests of what that map costs.
#[cfg(test)]
pub(crate) fn reordered_test_superfile() -> Vec<u8> {
    tests::reordered_superfile_bytes()
}

#[cfg(test)]
mod tests {
    use std::{
        cell::Cell,
        collections::HashMap,
        fs::{self, File},
        io::empty,
        iter::once,
        slice,
        sync::Arc,
        thread::{self, LocalKey},
        time::{Duration, UNIX_EPOCH},
    };

    thread_local! {
        /// Set by [`with_reorder_budget`] for the thread running a merge.
        static REORDER_BUDGET: Cell<Option<u64>> = const { Cell::new(None) };
        /// Set by a test whose merge's encode loop must fail on its first
        /// batch.
        static ENCODE_FAULT: Cell<bool> = const { Cell::new(false) };
        /// Set by [`with_decode_window`] for the thread starting a merge.
        static DECODE_WINDOW: Cell<Option<DecodeWindow>> = const { Cell::new(None) };
    }

    /// The narrowed decode window, if this thread is inside
    /// [`with_decode_window`].
    pub(super) fn decode_window_override() -> Option<DecodeWindow> {
        DECODE_WINDOW.with(Cell::get)
    }

    /// Run `f` with this thread's `key` set to `value`, cleared however `f`
    /// leaves, so one test cannot narrow a bound for the next on the same
    /// thread.
    fn with_override<V: Copy + 'static, T>(
        key: &'static LocalKey<Cell<Option<V>>>,
        value: V,
        f: impl FnOnce() -> T,
    ) -> T {
        struct Clear<V: 'static>(&'static LocalKey<Cell<Option<V>>>);
        impl<V: 'static> Drop for Clear<V> {
            fn drop(&mut self) {
                self.0.with(|cell| cell.set(None));
            }
        }
        key.with(|cell| cell.set(Some(value)));
        let _clear = Clear(key);
        f()
    }

    /// Run `f` with merges started on this thread held to `window`, so a
    /// merge a test can afford to build still decodes in several batches,
    /// waits on the bytes in flight and cuts its row groups by bytes.
    fn with_decode_window<T>(window: DecodeWindow, f: impl FnOnce() -> T) -> T {
        with_override(&DECODE_WINDOW, window, f)
    }

    /// Whether this thread's merge fails its encode on the first batch.
    pub(super) fn encode_fault() -> bool {
        ENCODE_FAULT.with(Cell::get)
    }

    /// The narrowed forward-index budget, if this thread is inside
    /// [`with_reorder_budget`].
    pub(super) fn reorder_budget_override() -> Option<u64> {
        REORDER_BUDGET.with(Cell::get)
    }

    /// Run `f` with the forward index held to `bytes`, so a merge a test can
    /// afford to build still reaches the chunked path.
    fn with_reorder_budget<T>(bytes: u64, f: impl FnOnce() -> T) -> T {
        with_override(&REORDER_BUDGET, bytes, f)
    }

    use arrow::compute::concat_batches;
    use arrow_array::{Decimal128Array, Int64Array, LargeStringArray, StringArray, UInt64Array};
    use arrow_schema::Field;
    use bytes::Bytes;
    use parquet::{
        file::{
            metadata::{ColumnChunkMetaData, FileMetaData, ParquetMetaData, RowGroupMetaData},
            statistics::Statistics,
        },
        schema::{parser::parse_message_type, types::SchemaDescriptor},
    };
    use rand::{RngExt, SeedableRng, rngs::StdRng};
    use rayon::ThreadPoolBuilder;
    use roaring::RoaringBitmap;
    use tempfile::TempDir;

    use super::*;
    use crate::{
        runtime_bridge::bridge_sync_to_async,
        superfile::{
            format::footer::read_kv_metadata,
            fts::{
                builder::RADIX_SORT_MIN_TRIPLES, reader::BoolMode, short::SHORT_MAX_DF,
                sorted_merge::TERMS_PER_CHUNK,
            },
            vector::{
                builder::{build_merged_subsection_from_materialized, finish_multi_cell_blob},
                cell_posting::EncodedCellRow,
                rerank_codec::{RerankCodec, SQ8_FIXED_OFFSET, SQ8_FIXED_SCALE},
            },
        },
        supertable::{
            manifest::ScalarStatsAgg,
            schema::{PhysicalSchema, TableSchema, change::SchemaChange},
        },
        test_helpers::{decimal128_ids, default_vector_config},
        utils::terms::DictEntry,
    };

    fn schema_with_fts() -> Arc<Schema> {
        Arc::new(Schema::new(vec![
            Field::new("doc_id", DataType::Decimal128(38, 0), false),
            Field::new("title", DataType::LargeUtf8, false),
            Field::new("body", DataType::LargeUtf8, false),
        ]))
    }

    fn opts_minimal() -> BuilderOptions {
        BuilderOptions::new(
            schema_with_fts(),
            "doc_id",
            vec![FtsConfig::new("title")],
            vec![],
        )
    }

    /// Hydrate build path: stream Arrow batches (with `_id` prepended) straight
    /// into one no-blob superfile and read it back. Proves the isolated
    /// `build_no_blob_from_batches_to` produces a valid, queryable superfile
    /// with empty FTS/vector blobs, without going through `add_batch`/`finish`.
    #[test]
    fn hydrate_build_no_blob_from_batches_reads_back() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("_id", DataType::Decimal128(38, 0), false),
            Field::new("n", DataType::Int64, false),
            Field::new("s", DataType::LargeUtf8, false),
        ]));
        let n: i64 = 1000;
        let ids = Decimal128Array::from((0..n as i128).collect::<Vec<_>>())
            .with_precision_and_scale(38, 0)
            .expect("decimal precision/scale");
        let nums = Int64Array::from((0..n).collect::<Vec<_>>());
        let strs = LargeStringArray::from((0..n).map(|i| format!("r{i}")).collect::<Vec<_>>());
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(ids), Arc::new(nums), Arc::new(strs)],
        )
        .expect("valid batch");

        let opts = BuilderOptions::new(schema, "_id", vec![], vec![]);
        let mut buf = Vec::new();
        let layout = SuperfileBuilder::build_no_blob_from_batches_to(
            opts,
            std::slice::from_ref(&batch),
            &mut buf,
        )
        .expect("hydrate build");
        assert!(layout.total_size > 0, "wrote a non-empty superfile");
        assert_eq!(layout.fts_length, 0, "no-blob: empty fts");
        assert_eq!(layout.vec_length, 0, "no-blob: empty vector");

        let reader = SuperfileReader::open(Bytes::from(buf)).expect("open hydrated superfile");
        assert_eq!(reader.n_docs(), n as u64, "all rows present");
    }

    /// User column names may not contain the dictionary key separator byte or
    /// the reserved `inf.` prefix.
    #[test]
    fn check_user_column_name_rejects_reserved_names() {
        assert!(check_user_column_name("user_id").is_ok());
        let with_sep = format!("a{}b", format::KEY_SEPARATOR as char);
        assert!(matches!(
            check_user_column_name(&with_sep),
            Err(BuildError::ReservedSeparatorInColumnName(_))
        ));
        assert!(matches!(
            check_user_column_name("inf.internal"),
            Err(BuildError::ReservedPrefixInColumnName(_))
        ));
    }

    #[test]
    fn new_rejects_missing_id_column() {
        let mut opts = opts_minimal();
        opts.id_column = "nope".into();
        let err = SuperfileBuilder::new(opts).expect_err("expected error");
        assert!(matches!(err, BuildError::MissingIdColumn(_)));
    }

    #[test]
    fn new_rejects_id_column_not_decimal128_38_0() {
        // Every type listed here should be rejected with
        // `BuildError::IdColumnWrongType`. Coverage spans:
        //   - UInt64: the historical id type before the supertable
        //     layer's 128-bit Snowflake forced Decimal128. Most
        //     likely real-world miss for a caller migrating from an
        //     older fixture.
        //   - Int64: the previous regression case; kept so this
        //     test still subsumes what the old one covered.
        //   - Decimal128(38, 1) and Decimal128(37, 0): right type
        //     family, wrong scale / precision. These are the cases
        //     a caller *trying* to comply but typo'ing the
        //     parameters would hit — exactly where the rule's
        //     strictness matters.
        let cases = [
            DataType::UInt64,
            DataType::Int64,
            DataType::Decimal128(38, 1),
            DataType::Decimal128(37, 0),
        ];
        for ty in cases {
            let schema = Arc::new(Schema::new(vec![
                Field::new("doc_id", ty.clone(), false),
                Field::new("title", DataType::LargeUtf8, false),
            ]));
            let opts = BuilderOptions::new(schema, "doc_id", vec![FtsConfig::new("title")], vec![]);
            let err =
                SuperfileBuilder::new(opts).expect_err(&format!("expected rejection for {ty:?}"));
            assert!(
                matches!(err, BuildError::IdColumnWrongType(_, _)),
                "wrong error variant for {ty:?}: {err:?}",
            );
        }
    }

    #[test]
    fn new_rejects_fts_column_missing_from_schema() {
        let opts = BuilderOptions::new(
            schema_with_fts(),
            "doc_id",
            vec![FtsConfig::new("nope")],
            vec![],
        );
        let err = SuperfileBuilder::new(opts).expect_err("expected error");
        assert!(matches!(err, BuildError::FtsColumnMissing(_)));
    }

    /// A schema that repeats a name: a lookup finds the first column of that
    /// name, its place and its field id, as arrow's `index_of` does.
    #[test]
    fn a_repeated_name_finds_the_first_column() {
        let schema = Schema::new(vec![
            Field::new("doc_id", DataType::Decimal128(38, 0), false),
            with_field_id(&Field::new("title", DataType::LargeUtf8, false), FieldId(7)),
            with_field_id(&Field::new("title", DataType::LargeUtf8, false), FieldId(9)),
            Field::new("body", DataType::LargeUtf8, false),
        ]);
        let first = schema.index_of("title").expect("title");
        let (at, field) = columns_by_name(&schema)["title"];
        assert_eq!((at, field_id_of(field)), (first, Some(FieldId(7))));
        let wanted = ["body", "title", "absent"].map(FtsConfig::new);
        assert_eq!(
            fts_column_positions(&schema, &wanted),
            vec![Some(3), Some(first), None],
            "in the order asked for"
        );
    }

    #[test]
    fn new_rejects_fts_column_wrong_type() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("doc_id", DataType::Decimal128(38, 0), false),
            Field::new("title", DataType::Utf8, false),
        ]));
        let opts = BuilderOptions::new(schema, "doc_id", vec![FtsConfig::new("title")], vec![]);
        let err = SuperfileBuilder::new(opts).expect_err("expected error");
        assert!(matches!(err, BuildError::FtsColumnMustBeLargeUtf8 { .. }));
    }

    #[test]
    fn new_rejects_duplicate_logical_name_across_fts_and_vector() {
        let opts = BuilderOptions::new(
            schema_with_fts(),
            "doc_id",
            vec![FtsConfig::new("title")],
            vec![default_vector_config("title", 1)],
        );
        let err = SuperfileBuilder::new(opts).expect_err("expected error");
        assert!(matches!(err, BuildError::DuplicateLogicalName(_)));
    }

    #[test]
    fn new_rejects_vector_column_collides_with_schema() {
        let opts = BuilderOptions::new(
            schema_with_fts(),
            "doc_id",
            vec![],
            vec![default_vector_config("body", 1)], // same name as a schema column
        );
        let err = SuperfileBuilder::new(opts).expect_err("expected error");
        assert!(matches!(err, BuildError::DuplicateLogicalName(_)));
    }

    #[test]
    fn new_rejects_reserved_prefix_in_logical_name() {
        let opts = BuilderOptions::new(
            schema_with_fts(),
            "doc_id",
            vec![],
            vec![default_vector_config("inf.bad", 1)],
        );
        let err = SuperfileBuilder::new(opts).expect_err("expected error");
        assert!(matches!(err, BuildError::ReservedPrefixInColumnName(_)));
    }

    fn batch_two_rows(schema: &Arc<Schema>) -> RecordBatch {
        let ids = decimal128_ids(vec![10u64, 11]);
        let title = LargeStringArray::from(vec!["hello world", "rust async"]);
        let body = LargeStringArray::from(vec!["foo bar", "baz quux"]);
        RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(ids), Arc::new(title), Arc::new(body)],
        )
        .expect("build RecordBatch")
    }

    /// An input of another shape is refused even when every one of its
    /// rows is deleted, so no batch is ever read.
    #[test]
    fn add_batch_from_reader_refuses_other_shape_with_no_rows_left() {
        let title_only = Arc::new(Schema::new(vec![
            Field::new("doc_id", DataType::Decimal128(38, 0), false),
            Field::new("title", DataType::LargeUtf8, false),
        ]));
        let mut input = SuperfileBuilder::new(BuilderOptions::new(
            title_only.clone(),
            "doc_id",
            vec![FtsConfig::new("title")],
            vec![],
        ))
        .expect("new SuperfileBuilder");
        let batch = RecordBatch::try_new(
            title_only,
            vec![
                Arc::new(decimal128_ids(vec![10u64, 11])),
                Arc::new(LargeStringArray::from(vec!["hello world", "rust async"])),
            ],
        )
        .expect("build RecordBatch");
        input.add_batch(&batch, &[]).expect("add_batch");
        let input = SuperfileReader::open(Bytes::from(input.finish().expect("finish input")))
            .expect("open input");

        // The output also has a `body` column, and no adapter maps it.
        let mut b = SuperfileBuilder::new(opts_minimal()).expect("new SuperfileBuilder");
        let every_row: RoaringBitmap = (0..2).collect();
        let err = b
            .add_batch_from_reader(&input, Some(Arc::new(every_row)))
            .expect_err("another shape");
        assert!(
            matches!(err, BuildError::SchemaMismatch { .. }),
            "got {err:?}"
        );
    }

    /// An input without the vector index the output needs is refused even
    /// when every one of its rows is deleted, so no batch is ever added.
    #[test]
    fn add_batch_from_reader_refuses_missing_vectors_with_no_rows_left() {
        let mut input = SuperfileBuilder::new(opts_minimal()).expect("new SuperfileBuilder");
        let schema = input.opts.schema.clone();
        input
            .add_batch(&batch_two_rows(&schema), &[])
            .expect("add_batch");
        let input = SuperfileReader::open(Bytes::from(input.finish().expect("finish input")))
            .expect("open input");

        let with_vectors = BuilderOptions::new(
            schema,
            "doc_id",
            vec![FtsConfig::new("title")],
            vec![default_vector_config("emb", 7)],
        );
        let mut b = SuperfileBuilder::new(with_vectors).expect("new SuperfileBuilder");
        let every_row: RoaringBitmap = (0..2).collect();
        let err = b
            .add_batch_from_reader(&input, Some(Arc::new(every_row)))
            .expect_err("no vector index to carry");
        assert!(
            matches!(
                err,
                BuildError::VectorCountMismatch {
                    expected: 1,
                    actual: 0
                }
            ),
            "got {err:?}"
        );
    }

    /// A build given a scratch directory creates its temporary files in it
    /// and leaves none behind.
    #[test]
    fn a_build_with_a_scratch_directory_keeps_its_temporary_files_there() {
        let dir = TempDir::new().expect("tempdir");
        let scratch = dir.path().to_path_buf();
        let entries = || fs::read_dir(&scratch).expect("read scratch").count();

        let opts = opts_minimal().with_scratch(scratch.clone());
        let mut b = SuperfileBuilder::new(opts).expect("new SuperfileBuilder");
        assert_eq!(entries(), 1, "the full-text spill directory");
        let schema = b.opts.schema.clone();
        b.add_batch(&batch_two_rows(&schema), &[])
            .expect("add_batch");
        let bytes = b.finish().expect("finish");
        SuperfileReader::open(Bytes::from(bytes)).expect("open");
        assert_eq!(entries(), 0, "nothing is left behind");
    }

    /// A build with no index writes its body and blob files to the scratch
    /// directory it is given.
    #[cfg(unix)]
    #[test]
    fn a_build_without_indexes_writes_its_files_to_its_scratch_directory() {
        let dir = TempDir::new().expect("tempdir");
        let scratch = dir.path().to_path_buf();
        // A file made in a directory moves the directory's modification time.
        File::open(&scratch)
            .and_then(|d| d.set_modified(UNIX_EPOCH))
            .expect("backdate the scratch directory");

        let opts = BuilderOptions::new(schema_with_fts(), "doc_id", vec![], vec![])
            .with_scratch(scratch.clone());
        let mut b = SuperfileBuilder::new(opts).expect("new SuperfileBuilder");
        let schema = b.opts.schema.clone();
        b.add_batch(&batch_two_rows(&schema), &[])
            .expect("add_batch");
        b.finish().expect("finish");

        let modified = fs::metadata(&scratch)
            .and_then(|m| m.modified())
            .expect("modification time");
        assert!(modified > UNIX_EPOCH, "files were made in the directory");
        assert_eq!(
            fs::read_dir(&scratch).expect("read scratch").count(),
            0,
            "nothing is left behind"
        );
    }

    #[test]
    fn add_batch_increments_next_local_doc_id() {
        let mut b = SuperfileBuilder::new(opts_minimal()).expect("new SuperfileBuilder");
        let schema = b.opts.schema.clone();
        let batch = batch_two_rows(&schema);
        b.add_batch(&batch, &[]).expect("add_batch");
        assert_eq!(b.next_local_doc_id, 2);
        b.add_batch(&batch, &[]).expect("add_batch");
        assert_eq!(b.next_local_doc_id, 4);
    }

    #[test]
    fn add_batch_rejects_schema_mismatch() {
        let mut b = SuperfileBuilder::new(opts_minimal()).expect("new SuperfileBuilder");
        // Intentionally mismatched: a single-column UInt64 schema
        // whose type doesn't match the builder's
        // Decimal128(38, 0) id column.
        let other = Arc::new(Schema::new(vec![Field::new(
            "doc_id",
            DataType::UInt64,
            false,
        )]));
        let bad = RecordBatch::try_new(other, vec![Arc::new(UInt64Array::from(vec![1u64]))])
            .expect("build RecordBatch");
        let err = b.add_batch(&bad, &[]).expect_err("expected error");
        assert!(matches!(err, BuildError::BatchSchemaMismatch { .. }));
    }

    #[test]
    fn add_batch_rejects_wrong_vector_count() {
        let opts = BuilderOptions::new(
            schema_with_fts(),
            "doc_id",
            vec![],
            vec![default_vector_config("emb", 1)],
        );
        let mut b = SuperfileBuilder::new(opts).expect("new SuperfileBuilder");
        let schema = b.opts.schema.clone();
        let batch = batch_two_rows(&schema);
        let err = b.add_batch(&batch, &[]).expect_err("expected error");
        assert!(matches!(err, BuildError::VectorCountMismatch { .. }));
    }

    #[test]
    fn add_batch_rejects_wrong_vector_dim() {
        let opts = BuilderOptions::new(
            schema_with_fts(),
            "doc_id",
            vec![],
            vec![default_vector_config("emb", 1)],
        );
        let mut b = SuperfileBuilder::new(opts).expect("new SuperfileBuilder");
        let schema = b.opts.schema.clone();
        let batch = batch_two_rows(&schema);
        // Need 2 rows × 16 dim = 32 floats; pass 30 instead.
        let bad: Vec<f32> = vec![0.0; 30];
        let err = b
            .add_batch(&batch, &[bad.as_slice()])
            .expect_err("expected error");
        assert!(matches!(err, BuildError::VectorDimMismatch { .. }));
    }

    #[test]
    fn finish_with_no_indexes_produces_valid_parquet() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("doc_id", DataType::Decimal128(38, 0), false),
            Field::new("title", DataType::LargeUtf8, false),
        ]));
        let opts = BuilderOptions::new(schema.clone(), "doc_id", vec![], vec![]);
        let mut b = SuperfileBuilder::new(opts).expect("new SuperfileBuilder");
        let ids = decimal128_ids(vec![1u64, 2, 3]);
        let titles = LargeStringArray::from(vec!["a", "b", "c"]);
        let batch = RecordBatch::try_new(schema, vec![Arc::new(ids), Arc::new(titles)])
            .expect("build RecordBatch");
        b.add_batch(&batch, &[]).expect("add_batch");
        let bytes = b.finish().expect("finish builder");
        // Must be a valid Parquet file.
        assert_eq!(&bytes[..4], b"PAR1");
        assert_eq!(&bytes[bytes.len() - 4..], b"PAR1");
    }

    #[test]
    fn finish_emits_required_kv_pointers_for_fts() {
        let mut b = SuperfileBuilder::new(opts_minimal()).expect("new SuperfileBuilder");
        let schema = b.opts.schema.clone();
        let batch = batch_two_rows(&schema);
        b.add_batch(&batch, &[]).expect("add_batch");
        let bytes = b.finish().expect("finish builder");
        let kv = read_kv_metadata(&bytes).expect("read kv metadata");
        assert_eq!(
            kv.get("inf.format").map(String::as_str),
            Some("infino-superfile")
        );
        assert_eq!(kv.get("inf.id_column").map(String::as_str), Some("doc_id"));
        assert_eq!(kv.get("inf.n_docs").map(String::as_str), Some("2"));
        assert!(kv.contains_key("inf.fts.offset"));
        assert!(kv.contains_key("inf.fts.length"));
        assert!(kv.contains_key("inf.fts.columns"));
        assert!(!kv.contains_key("inf.vec.offset"));
    }

    /// A schema stamped with field ids writes them into every place a
    /// reader can resolve a column by identity: the Parquet field id (read
    /// back as field metadata), the FTS column config, and the provenance
    /// stamp of the table schema version.
    #[test]
    fn stamped_field_ids_round_trip_through_footer_and_schema() {
        let user = schema_with_fts();
        let stamped: Vec<Arc<Field>> = user
            .fields()
            .iter()
            .map(|f| {
                if f.name() == "title" {
                    Arc::new(with_field_id(f, FieldId(7)))
                } else {
                    Arc::clone(f)
                }
            })
            .collect();
        let schema = Arc::new(Schema::new(stamped));
        let opts = BuilderOptions::new(
            schema.clone(),
            "doc_id",
            vec![FtsConfig::new("title")],
            vec![],
        )
        .with_schema_id(3);
        let mut b = SuperfileBuilder::new(opts).expect("new builder");
        b.add_batch(&batch_two_rows(&schema), &[])
            .expect("add_batch");
        let bytes = b.finish().expect("finish builder");

        let kv = read_kv_metadata(&bytes).expect("read kv metadata");
        assert_eq!(kv.get(kv::SCHEMA_ID).map(String::as_str), Some("3"));
        let fts_json = kv.get(kv::FTS_COLUMNS).expect("fts columns kv");
        assert!(
            fts_json.contains(r#""name":"title","field_id":7,"#),
            "field id rides next to the name: {fts_json}"
        );

        let reader = SuperfileReader::open(Bytes::from(bytes)).expect("open");
        let title = reader
            .schema()
            .field_with_name("title")
            .expect("title field");
        assert_eq!(field_id_of(title), Some(FieldId(7)));
        let id_col = reader
            .schema()
            .field_with_name("doc_id")
            .expect("id column");
        assert_eq!(
            field_id_of(id_col),
            None,
            "the id column carries no field id"
        );
    }

    /// A schema without ids (a standalone superfile, or a test) gets them by
    /// position, so the footer and the stored schema are keyed exactly as a
    /// table created from the same columns would key them: the id column is
    /// the reserved id, the user columns count from one.
    #[test]
    fn an_unstamped_schema_is_stamped_by_position() {
        let mut b = SuperfileBuilder::new(opts_minimal()).expect("new SuperfileBuilder");
        let schema = schema_with_fts();
        b.add_batch(&batch_two_rows(&schema), &[])
            .expect("add_batch");
        let bytes = b.finish().expect("finish builder");
        let kv = read_kv_metadata(&bytes).expect("read kv metadata");
        assert!(
            kv.get(kv::FTS_COLUMNS)
                .expect("fts kv")
                .contains(r#""name":"title","field_id":1,"#)
        );
        assert_eq!(kv.get(kv::SCHEMA_ID).map(String::as_str), Some("1"));
        let reader = SuperfileReader::open(Bytes::from(bytes)).expect("open");
        let stored = reader.schema();
        assert_eq!(
            field_id_of(stored.field_with_name("doc_id").expect("id column")),
            Some(FieldId::ID_COLUMN)
        );
        assert_eq!(
            field_id_of(stored.field_with_name("title").expect("title")),
            Some(FieldId(1))
        );
        assert_eq!(
            field_id_of(stored.field_with_name("body").expect("body")),
            Some(FieldId(2))
        );
    }

    #[test]
    fn finish_emits_kv_pointers_for_vectors() {
        let opts = BuilderOptions::new(
            schema_with_fts(),
            "doc_id",
            vec![],
            vec![default_vector_config("emb", 7)],
        );
        let mut b = SuperfileBuilder::new(opts).expect("new SuperfileBuilder");
        let schema = b.opts.schema.clone();
        let batch = batch_two_rows(&schema);
        // 2 rows × 16 dim, normalized so cosine doesn't NaN — simple
        // unit-axis vectors per row.
        let mut v: Vec<f32> = vec![0.0; 32];
        v[0] = 1.0;
        v[16 + 1] = 1.0;
        b.add_batch(&batch, &[v.as_slice()]).expect("add_batch");
        let bytes = b.finish().expect("finish builder");
        let kv = read_kv_metadata(&bytes).expect("read kv metadata");
        assert!(kv.contains_key("inf.vec.offset"));
        assert!(kv.contains_key("inf.vec.length"));
        assert!(kv.contains_key("inf.vec.columns"));
        assert!(!kv.contains_key("inf.fts.offset"));
    }

    /// Every column records a revision, zero included, so no file this
    /// engine writes leaves its analysis unknown.
    #[test]
    fn every_column_records_its_analysis_revision() {
        let fresh = fts_columns_json(&[FtsConfig::new("title")], |_| None);
        assert!(
            fresh.contains(r#""analysis_revision":1"#),
            "a freshly analyzed column records this engine's revision: {fresh}"
        );

        let carried = fts_columns_json(
            &[FtsConfig::new("title").carried_analysis_revision(0)],
            |_| None,
        );
        assert!(
            carried.contains(r#""analysis_revision":0"#),
            "a known-stale column records the zero rather than omitting it: {carried}"
        );
    }

    /// Build one superfile, then rebuild it through the merge path with
    /// itself as the only input.
    fn rebuild_single(carried: Option<u32>) -> (u32, u32) {
        let schema = schema_with_fts();
        let mut col = FtsConfig::new("title");
        if let Some(revision) = carried {
            col = col.carried_analysis_revision(revision);
        }
        let opts = BuilderOptions::new(schema.clone(), "doc_id", vec![col], vec![]);
        let mut b = SuperfileBuilder::new(opts).expect("new builder");
        b.add_batch(&batch_two_rows(&schema), &[]).expect("add");
        let source = Arc::new(
            SuperfileReader::open(Bytes::from(b.finish().expect("finish"))).expect("open"),
        );
        let before = column_revision(&source);

        let (bytes, _) =
            SuperfileBuilder::build_from_readers_fts_merge(&[(Arc::clone(&source), None)])
                .expect("rebuild");
        let rebuilt = SuperfileReader::open(Bytes::from(bytes)).expect("open rebuilt");
        (before, column_revision(&rebuilt))
    }

    fn column_revision(reader: &SuperfileReader) -> u32 {
        reader
            .fts()
            .expect("fts blob")
            .fts_columns_config()
            .next()
            .expect("one column")
            .analysis_revision
            .expect("every build records a revision")
    }

    /// Rewriting a file's container does not re-analyze its terms, so the
    /// rebuilt file must keep claiming the revision its postings were
    /// produced at.
    ///
    /// This is the assertion that catches the tempting mistake: the
    /// rebuild runs on today's engine, so every other field it writes is
    /// today's, and stamping the current revision here would mark a file
    /// migrated while its terms are still the old chain's. The file would
    /// then never be re-analyzed, and the recall loss it carries would be
    /// permanent and invisible.
    #[test]
    fn a_rebuild_carries_the_revision_it_did_not_re_analyze() {
        let (before, after) = rebuild_single(Some(0));
        assert_eq!(before, 0, "the source stands in for a pre-revision file");
        assert_eq!(
            after, 0,
            "a rebuild copies postings; it must not certify them as re-analyzed"
        );
    }

    /// The same path on a current file leaves it current — the rule is
    /// "carry what the postings are", not "always lower".
    #[test]
    fn a_rebuild_of_a_current_file_stays_current() {
        let (before, after) = rebuild_single(None);
        assert_eq!(before, 1);
        assert_eq!(after, 1);
    }

    /// A merge whose inputs disagree records the lowest revision present
    /// and merges anyway.
    ///
    /// Refusing instead would be the worse failure: an index-only column
    /// cannot be re-analyzed at all, so a table holding one could never
    /// compact again. The output is marked with what it actually holds
    /// and stays queued for a reindex.
    #[test]
    fn a_mixed_revision_merge_takes_the_minimum_and_does_not_refuse() {
        let schema = schema_with_fts();
        let build = |carried: Option<u32>| {
            let mut col = FtsConfig::new("title");
            if let Some(revision) = carried {
                col = col.carried_analysis_revision(revision);
            }
            let opts = BuilderOptions::new(schema.clone(), "doc_id", vec![col], vec![]);
            let mut b = SuperfileBuilder::new(opts).expect("new builder");
            b.add_batch(&batch_two_rows(&schema), &[]).expect("add");
            Arc::new(SuperfileReader::open(Bytes::from(b.finish().expect("finish"))).expect("open"))
        };

        let current = build(None);
        let stale = build(Some(0));
        assert_eq!((column_revision(&current), column_revision(&stale)), (1, 0));

        let (bytes, _) = SuperfileBuilder::build_from_readers_fts_merge(&[
            (Arc::clone(&current), None),
            (Arc::clone(&stale), None),
        ])
        .expect("a mixed-revision merge must succeed, not refuse");
        let merged = SuperfileReader::open(Bytes::from(bytes)).expect("open merged");
        assert_eq!(
            column_revision(&merged),
            0,
            "the output is only as re-analyzed as its oldest input"
        );
    }

    /// The order of inputs does not decide the recorded revision.
    #[test]
    fn the_minimum_does_not_depend_on_input_order() {
        let schema = schema_with_fts();
        let build = |carried: Option<u32>| {
            let mut col = FtsConfig::new("title");
            if let Some(revision) = carried {
                col = col.carried_analysis_revision(revision);
            }
            let opts = BuilderOptions::new(schema.clone(), "doc_id", vec![col], vec![]);
            let mut b = SuperfileBuilder::new(opts).expect("new builder");
            b.add_batch(&batch_two_rows(&schema), &[]).expect("add");
            Arc::new(SuperfileReader::open(Bytes::from(b.finish().expect("finish"))).expect("open"))
        };
        let current = build(None);
        let stale = build(Some(0));

        // Stale first: `new_from_reader` already sees 0 and the fold must
        // not raise it back to the later input's 1.
        let (bytes, _) = SuperfileBuilder::build_from_readers_fts_merge(&[
            (Arc::clone(&stale), None),
            (Arc::clone(&current), None),
        ])
        .expect("merge");
        let merged = SuperfileReader::open(Bytes::from(bytes)).expect("open merged");
        assert_eq!(column_revision(&merged), 0);
    }

    #[test]
    fn fts_columns_json_round_trip_shape() {
        let cols = vec![FtsConfig::new("title"), FtsConfig::new("body")];
        let s = fts_columns_json(&cols, |_| None);
        assert!(s.starts_with('['));
        assert!(s.contains(r#""name":"title""#));
        assert!(s.contains(r#""name":"body""#));
        // Every column records its base tokenizer.
        assert_eq!(s.matches(r#""tokenizer":"standard""#).count(), cols.len());
        assert!(s.contains(r#""k1":1.2,"b":0.75"#));
        // Positionless columns emit no positions field at all.
        assert!(!s.contains("positions"));
    }

    /// The positions field appears only on the columns that opt in,
    /// and a mixed declaration omits it from the positionless column.
    #[test]
    fn fts_columns_json_positions_emitted_only_when_true() {
        let cols = vec![
            FtsConfig::new("title").positions(true),
            FtsConfig::new("body"),
        ];
        let s = fts_columns_json(&cols, |_| None);
        assert!(
            s.contains(
                r#"{"name":"title","tokenizer":"standard","k1":1.2,"b":0.75,"positions":true,"analysis_revision":1}"#
            ),
            "positional column carries the flag: {s}"
        );
        assert!(
            s.contains(
                r#"{"name":"body","tokenizer":"standard","k1":1.2,"b":0.75,"analysis_revision":1}"#
            ),
            "positionless column carries no positions key at all: {s}"
        );
    }

    /// Per-column analysis: each column records its own filters, and an
    /// unfiltered column records none.
    #[test]
    fn fts_columns_json_per_column_filters() {
        let cols = vec![
            FtsConfig::new("title"),
            FtsConfig::new("body")
                .stopwords(Stopwords::English)
                .stemmer(Stemmer::English),
        ];
        let s = fts_columns_json(&cols, |_| None);
        assert!(
            s.contains(
                r#"{"name":"title","tokenizer":"standard","k1":1.2,"b":0.75,"analysis_revision":1}"#
            ),
            "title records no filter: {s}"
        );
        assert!(
            s.contains(
                r#"{"name":"body","tokenizer":"standard","k1":1.2,"b":0.75,"stopwords":"english","stemmer":"english","analysis_revision":1}"#
            ),
            "body records its filters: {s}"
        );
    }

    /// A reader that does not know `pattern` must refuse the file, not read
    /// the column as `standard`, so the name is recorded.
    #[test]
    fn fts_columns_json_records_a_pattern_column_by_name() {
        let cols = vec![
            FtsConfig::new("host").analyzer(Analyzer::Pattern),
            FtsConfig::new("tag").analyzer(Analyzer::Keyword),
        ];
        let s = fts_columns_json(&cols, |_| None);
        assert!(
            s.contains(
                r#"{"name":"host","tokenizer":"pattern","k1":1.2,"b":0.75,"analysis_revision":1}"#
            ),
            "{s}"
        );
        assert!(s.contains(r#""name":"tag","tokenizer":"keyword""#), "{s}");
    }

    /// The stored field appears only on index-only columns, and a mixed
    /// declaration omits it from the stored column.
    #[test]
    fn fts_columns_json_stored_emitted_only_when_false() {
        let cols = vec![
            FtsConfig::new("title"),
            FtsConfig::new("body").stored(false),
        ];
        let s = fts_columns_json(&cols, |_| None);
        assert!(
            s.contains(
                r#"{"name":"title","tokenizer":"standard","k1":1.2,"b":0.75,"analysis_revision":1}"#
            ),
            "stored column carries no stored key at all: {s}"
        );
        assert!(
            s.contains(r#"{"name":"body","tokenizer":"standard","k1":1.2,"b":0.75,"stored":false,"analysis_revision":1}"#),
            "index-only column carries the flag: {s}"
        );
    }

    /// An index-only FTS column: dropped from the Parquet body, present
    /// in the FTS blob, recovered as unstored by `new_from_reader`.
    #[tokio::test]
    async fn unstored_column_dropped_from_parquet_but_searchable() {
        let opts = BuilderOptions::new(
            schema_with_fts(),
            "doc_id",
            vec![
                FtsConfig::new("title"),
                FtsConfig::new("body").stored(false),
            ],
            vec![],
        );
        let mut b = SuperfileBuilder::new(opts).expect("new SuperfileBuilder");
        let schema = b.opts.schema.clone();
        let batch = batch_two_rows(&schema);
        b.add_batch(&batch, &[]).expect("add_batch");
        let bytes = b.finish().expect("finish builder");

        let kv = read_kv_metadata(&bytes).expect("read kv metadata");
        assert!(
            kv.get("inf.fts.columns")
                .expect("fts columns kv")
                .contains(r#""stored":false"#),
            "index-only flag persists in the KV metadata"
        );

        let reader = SuperfileReader::open(Bytes::from(bytes)).expect("open");
        // The Parquet body kept the stored columns only.
        let names: Vec<&str> = reader
            .schema()
            .fields()
            .iter()
            .map(|f| f.name().as_str())
            .collect();
        assert_eq!(names, vec!["doc_id", "title"]);
        // Both columns search; the index-only one indexed the batch text.
        let hits = reader
            .bm25_hits_async("body", "baz", 10, BoolMode::Or)
            .await
            .expect("search body");
        assert_eq!(
            hits.iter().map(|(d, _)| d.get()).collect::<Vec<_>>(),
            vec![1]
        );
        let hits = reader
            .bm25_hits_async("title", "hello", 10, BoolMode::Or)
            .await
            .expect("search title");
        assert_eq!(
            hits.iter().map(|(d, _)| d.get()).collect::<Vec<_>>(),
            vec![0]
        );
        // A rebuild sees the column as index-only, absent from the schema.
        let rebuilt = BuilderOptions::new_from_reader(&reader);
        assert_eq!(rebuilt.fts_columns.len(), 2);
        assert!(rebuilt.fts_columns[0].stored);
        assert!(!rebuilt.fts_columns[1].stored);
        assert!(rebuilt.schema.index_of("body").is_err());
        // And such a rebuild builder accepts the reader as a merge input.
        let mut mb = SuperfileBuilder::new(rebuilt).expect("merge builder");
        mb.add_batch_from_reader(&reader, None).expect("merge in");
        let merged = mb.finish().expect("finish merge");
        let merged = SuperfileReader::open(Bytes::from(merged)).expect("open merged");
        let hits = merged
            .bm25_hits_async("body", "foo", 10, BoolMode::Or)
            .await
            .expect("search merged body");
        assert_eq!(
            hits.iter().map(|(d, _)| d.get()).collect::<Vec<_>>(),
            vec![0]
        );
    }

    /// Multi-cell merge reorders rows by stable id (cell-directory
    /// order); the FTS carry must remap postings and doc-lengths into
    /// that order. Two packed inputs sharing a cell id interleave, so
    /// the output order differs from both inputs' local orders.
    #[tokio::test]
    async fn multi_cell_merge_carries_fts_postings_through_reorder() {
        // Cells: input A has cells 1 and 3, input B has cells 2 and 3 —
        // cell 3 interleaves both inputs after the cell-id sort.
        let a = pack_cells_superfile_with_body(1000, &[(1, 3, 2), (3, 2, 2)], false);
        let b = pack_cells_superfile_with_body(2000, &[(2, 2, 2), (3, 3, 2)], false);
        assert_multi_cell_merge_fts(&a, &b, 10).await;
    }

    /// Same reorder coverage with the FTS column index-only: the merge
    /// has no Parquet text to fall back to, so a carry bug would surface
    /// as an empty (or mis-mapped) index.
    #[tokio::test]
    async fn multi_cell_merge_carries_unstored_fts_postings() {
        let a = pack_cells_superfile_with_body(1000, &[(1, 3, 2), (3, 2, 2)], true);
        let b = pack_cells_superfile_with_body(2000, &[(2, 2, 2), (3, 3, 2)], true);
        assert_multi_cell_merge_fts(&a, &b, 10).await;
    }

    /// The reorder coverage above stays under `RADIX_SORT_MIN_TRIPLES`,
    /// so the spilled finish sorts those merges with the comparison
    /// fallback — which is how a term-order bug in the radix path once
    /// shipped despite these tests passing. This variant pushes the
    /// shared tokens past the threshold (4 cells × 90 rows = 360
    /// triples per shared term) so the end-to-end contract is pinned on
    /// the radix path itself. The feed order makes the inversion real:
    /// input A's cell-3 rows remap to packed positions *after* input
    /// B's cell-2 rows, so B's postings arrive below A's tail.
    #[tokio::test]
    async fn multi_cell_merge_radix_path_carries_unstored_fts_postings() {
        const ROWS_PER_CELL: usize = 90;
        // Compile-time tie to the threshold: shared-term triples
        // (4 cells × ROWS_PER_CELL) must land on the radix path.
        const _: () = assert!(4 * ROWS_PER_CELL > RADIX_SORT_MIN_TRIPLES);
        let a = pack_cells_superfile_with_body(
            1000,
            &[(1, ROWS_PER_CELL, 2), (3, ROWS_PER_CELL, 2)],
            true,
        );
        let b = pack_cells_superfile_with_body(
            2000,
            &[(2, ROWS_PER_CELL, 2), (3, ROWS_PER_CELL, 2)],
            true,
        );
        assert_multi_cell_merge_fts(&a, &b, 4 * ROWS_PER_CELL).await;
    }

    /// Merge `a` + `b` and assert every doc's unique body token finds
    /// exactly its own row (postings remapped correctly), the shared
    /// token finds every row (doc set complete), and the phrase probe
    /// respects positions carried through the reorder.
    async fn assert_multi_cell_merge_fts(
        a: &Arc<SuperfileReader>,
        b: &Arc<SuperfileReader>,
        expected_rows: usize,
    ) {
        let (merged, _) = SuperfileBuilder::build_from_multi_cell_sq8_ivf_readers(
            &[(Arc::clone(a), None), (Arc::clone(b), None)],
            &[BTreeSet::new(), BTreeSet::new()],
        )
        .expect("multi-cell merge");
        let merged = SuperfileReader::open(Bytes::from(merged)).expect("open merged");

        // stable id per merged-local row, from the Parquet body.
        let batch = merged.get_record_batch(None).expect("merged batch");
        let ids = batch
            .column(batch.schema().index_of("doc_id").expect("id col"))
            .as_any()
            .downcast_ref::<Decimal128Array>()
            .expect("decimal ids")
            .clone();
        let stable_of_local: Vec<i128> = (0..ids.len()).map(|i| ids.value(i)).collect();
        let n = stable_of_local.len();
        assert_eq!(n, expected_rows, "every input row survives the merge");

        // Every row's unique token resolves to exactly its own stable id.
        for (local, &sid) in stable_of_local.iter().enumerate() {
            let hits = merged
                .bm25_hits_async("body", &format!("tok{sid}"), 16, BoolMode::Or)
                .await
                .expect("unique-token search");
            assert_eq!(
                hits.iter().map(|(d, _)| d.get()).collect::<Vec<_>>(),
                vec![local as u32],
                "tok{sid} must land on merged-local row {local}"
            );
        }
        // The shared token finds every row (k = n so nothing truncates).
        let hits = merged
            .bm25_hits_async("body", "shared", n, BoolMode::Or)
            .await
            .expect("shared-token search");
        assert_eq!(hits.len(), n, "shared token spans the whole merged corpus");
        // Phrase probe: "alpha beta" was written contiguously only for
        // even stable ids; positions must survive the reorder.
        let hits = merged
            .bm25_hits_async("body", "\"alpha beta\"", n, BoolMode::Or)
            .await
            .expect("phrase search");
        let mut got: Vec<i128> = hits
            .iter()
            .map(|(d, _)| stable_of_local[d.get() as usize])
            .collect();
        got.sort_unstable();
        let mut want: Vec<i128> = stable_of_local
            .iter()
            .copied()
            .filter(|sid| sid % 2 == 0)
            .collect();
        want.sort_unstable();
        assert_eq!(got, want, "phrase matches exactly the contiguous docs");
        // Doc-lengths were scattered into merged order: every body is
        // exactly 4 tokens, so any misplacement shows as a wrong length.
        let dls = merged
            .fts()
            .expect("fts reader")
            .read_doc_lengths(0)
            .expect("doc lengths");
        assert_eq!(dls, vec![4u32; n]);
    }

    /// `pack_cells_superfile_with_codec_dim` variant whose scalar schema
    /// carries a positional FTS `body` column next to the id. Body text
    /// per row: `tok<stable_id> shared` plus `alpha beta` (contiguous)
    /// for even stable ids or `beta alpha` for odd ones — 4 tokens each.
    fn pack_cells_superfile_with_body(
        id_base: i128,
        cells: &[(u32, usize, usize)],
        unstored: bool,
    ) -> Arc<SuperfileReader> {
        const DIM: usize = 16;
        let vec_cfg = VectorConfig {
            column: "emb".into(),
            dim: DIM,
            rot_seed: 1,
            metric: Metric::L2Sq,
            rerank_codec: RerankCodec::Sq8Residual,
            provided_centroids: None,
        };
        let mut ids: Vec<i128> = Vec::new();
        let mut packed = Vec::with_capacity(cells.len());
        for &(cell_id, n_rows, n_cent) in cells {
            let rows = sq8_cell_rows(id_base, cell_id, n_rows, RerankCodec::Sq8Residual, DIM);
            ids.extend(rows.iter().map(|r| r.stable_id));
            let sub = build_merged_subsection_from_materialized(vec_cfg.clone(), n_cent, rows)
                .expect("cell subsection");
            packed.push((cell_id, sub));
        }

        let schema = Arc::new(Schema::new(vec![
            Field::new("doc_id", DataType::Decimal128(38, 0), false),
            Field::new("body", DataType::LargeUtf8, false),
        ]));
        let bodies: Vec<String> = ids
            .iter()
            .map(|sid| {
                if sid % 2 == 0 {
                    format!("tok{sid} shared alpha beta")
                } else {
                    format!("tok{sid} shared beta alpha")
                }
            })
            .collect();
        let id_array = Decimal128Array::from_iter_values(ids.iter().copied())
            .with_precision_and_scale(38, 0)
            .expect("decimal");
        let body_array = LargeStringArray::from(bodies);
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(id_array) as Arc<dyn Array>,
                Arc::new(body_array) as Arc<dyn Array>,
            ],
        )
        .expect("batch");
        let opts = BuilderOptions::new(
            schema,
            "doc_id",
            vec![FtsConfig::new("body").positions(true).stored(!unstored)],
            vec![vec_cfg],
        )
        .with_vector_layout(VectorLayout::MultiCellIvf);
        let mut b = SuperfileBuilder::new(opts).expect("builder");
        let n_rows = batch.num_rows();
        let flat = vec![0.0f32; n_rows * DIM];
        b.add_batch(&batch, &[flat.as_slice()]).expect("add batch");
        b.set_prebuilt_multi_cell_ivfs(packed).expect("pack");
        let bytes = b.finish().expect("finish");
        Arc::new(SuperfileReader::open(Bytes::from(bytes)).expect("open"))
    }

    /// Keeps what is written and the size of the largest single write.
    #[derive(Default)]
    struct LargestWrite {
        bytes: Vec<u8>,
        largest: usize,
    }

    impl Write for LargestWrite {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            self.largest = self.largest.max(buf.len());
            self.bytes.extend_from_slice(buf);
            Ok(buf.len())
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    #[test]
    fn merged_cells_reach_the_vector_blob_one_at_a_time() {
        const DIM: usize = 16;
        const CELL_ROWS: usize = 64;
        let cfg = VectorConfig {
            column: "emb".into(),
            dim: DIM,
            rot_seed: 1,
            metric: Metric::L2Sq,
            rerank_codec: RerankCodec::Sq8Residual,
            provided_centroids: None,
        };
        let cells: Vec<(u32, MergedIvfSubsection)> = (0..4)
            .map(|cell_id| {
                let rows = sq8_cell_rows(0, cell_id, CELL_ROWS, RerankCodec::Sq8Residual, DIM);
                let cell = build_merged_subsection_from_materialized(cfg.clone(), 2, rows)
                    .expect("cell subsection");
                (cell_id, cell)
            })
            .collect();
        let largest_cell = cells
            .iter()
            .map(|(_, c)| c.bytes.len())
            .max()
            .expect("cells");
        let whole = finish_multi_cell_blob(&cells).expect("pack");
        let mut written = LargestWrite::default();
        finish_index_blobs_streamed(
            None,
            None,
            None,
            Some(cells),
            &mut Vec::new(),
            &mut written,
            true,
        )
        .expect("stream");
        assert_eq!(written.bytes, whole);
        assert_eq!(written.largest, largest_cell);
    }

    #[test]
    fn vec_columns_json_round_trip_shape() {
        let cols = vec![VectorConfig {
            column: "emb".into(),
            dim: 384,
            rot_seed: 99,
            metric: Metric::L2Sq,
            rerank_codec: RerankCodec::Fp32,
            provided_centroids: None,
        }];
        let s = vec_columns_json(&cols, |_| None);
        assert!(s.contains(r#""column":"emb""#));
        assert!(s.contains(r#""dim":384"#));
        assert!(
            !s.contains("n_cent"),
            "n_cent is no longer part of the record: {s}"
        );
        assert!(s.contains(r#""rot_seed":99"#));
        assert!(s.contains(r#""metric":"l2sq""#));
    }

    #[test]
    fn escape_json_handles_control_chars() {
        assert_eq!(escape_json(r#"a"b"#), r#"a\"b"#);
        assert_eq!(escape_json("a\\b"), "a\\\\b");
        assert_eq!(escape_json("a\nb"), "a\\nb");
        assert_eq!(escape_json("a\x01b"), "a\\u0001b");
    }

    #[test]
    fn add_batch_from_reader_on_empty_builder_produces_identical_superfile() {
        // Build original superfile with FTS and vectors
        let opts = BuilderOptions::new(
            schema_with_fts(),
            "doc_id",
            vec![FtsConfig::new("title")],
            vec![default_vector_config("emb", 7)],
        );
        let mut b1 = SuperfileBuilder::new(opts.clone()).expect("new SuperfileBuilder");
        let schema = b1.opts.schema.clone();
        let batch = batch_two_rows(&schema);
        let mut v: Vec<f32> = vec![0.0; 32]; // 2 rows × 16 dim
        v[0] = 1.0;
        v[16 + 1] = 1.0;
        b1.add_batch(&batch, &[v.as_slice()]).expect("add_batch");
        let original_bytes = b1.finish().expect("finish builder");

        // Read the superfile
        let reader = SuperfileReader::open(Bytes::from(original_bytes.clone()))
            .expect("open superfile reader");

        // Create a new builder and add from reader
        let mut b2 = SuperfileBuilder::new(opts).expect("new SuperfileBuilder");
        let stats = b2
            .add_batch_from_reader(&reader, None)
            .expect("add_batch_from_reader");
        let merged_bytes = b2.finish().expect("finish builder");

        // Verify stats are populated correctly
        assert_eq!(stats.n_docs, 2, "stats should report 2 documents");
        assert_eq!(stats.id_min, 10, "id_min should be 10");
        assert_eq!(stats.id_max, 11, "id_max should be 11");

        // Verify scalar_stats contains entries for all scalar columns
        assert!(
            !stats.scalar_stats.is_empty(),
            "scalar_stats should have column entries"
        );
        assert!(
            stats.scalar_stats.contains_key(&FieldId::ID_COLUMN),
            "scalar_stats should contain id_column"
        );
        assert!(
            stats.scalar_stats.contains_key(&FieldId(1)),
            "scalar_stats should contain FTS column"
        );
        assert!(
            stats.scalar_stats.contains_key(&FieldId(2)),
            "scalar_stats should contain body column"
        );

        // Verify scalar_stats values match expected min/max
        // doc_id: IDs are [10, 11], so min=10, max=11
        let id_agg = stats
            .scalar_stats
            .get(&FieldId::ID_COLUMN)
            .expect("doc_id should have stats");
        let (id_min_arr, id_max_arr) = (&id_agg.min, &id_agg.max);
        let id_min = id_min_arr
            .as_any()
            .downcast_ref::<Decimal128Array>()
            .expect("id min should be Decimal128")
            .value(0);
        let id_max = id_max_arr
            .as_any()
            .downcast_ref::<Decimal128Array>()
            .expect("id max should be Decimal128")
            .value(0);
        assert_eq!(id_min, 10i128, "doc_id min should be 10");
        assert_eq!(id_max, 11i128, "doc_id max should be 11");

        // title: ["hello world", "rust async"], so min="hello world", max="rust async"
        let title_agg = stats
            .scalar_stats
            .get(&FieldId(1))
            .expect("title should have stats");
        let (title_min_arr, title_max_arr) = (&title_agg.min, &title_agg.max);
        let title_min = title_min_arr
            .as_any()
            .downcast_ref::<LargeStringArray>()
            .expect("title min should be LargeUtf8")
            .value(0);
        let title_max = title_max_arr
            .as_any()
            .downcast_ref::<LargeStringArray>()
            .expect("title max should be LargeUtf8")
            .value(0);
        assert_eq!(
            title_min, "hello world",
            "title min should be 'hello world'"
        );
        assert_eq!(title_max, "rust async", "title max should be 'rust async'");

        // body: ["foo bar", "baz quux"], so min="baz quux", max="foo bar"
        let body_agg = stats
            .scalar_stats
            .get(&FieldId(2))
            .expect("body should have stats");
        let (body_min_arr, body_max_arr) = (&body_agg.min, &body_agg.max);
        let body_min = body_min_arr
            .as_any()
            .downcast_ref::<LargeStringArray>()
            .expect("body min should be LargeUtf8")
            .value(0);
        let body_max = body_max_arr
            .as_any()
            .downcast_ref::<LargeStringArray>()
            .expect("body max should be LargeUtf8")
            .value(0);
        assert_eq!(body_min, "baz quux", "body min should be 'baz quux'");
        assert_eq!(body_max, "foo bar", "body max should be 'foo bar'");

        // The two superfiles should be identical
        assert_eq!(
            original_bytes, merged_bytes,
            "superfile created from reader should be identical to original"
        );
    }

    #[test]
    fn add_batch_from_reader_adds_parquet_data_correctly() {
        let opts = BuilderOptions::new(
            schema_with_fts(),
            "doc_id",
            vec![FtsConfig::new("title")],
            vec![],
        );
        let mut b1 = SuperfileBuilder::new(opts.clone()).expect("new SuperfileBuilder");
        let schema = b1.opts.schema.clone();
        let batch = batch_two_rows(&schema);
        b1.add_batch(&batch, &[]).expect("add_batch");
        let bytes = b1.finish().expect("finish builder");

        // Read and verify parquet data
        let reader = SuperfileReader::open(Bytes::from(bytes)).expect("open superfile reader");
        let reader_batch = reader
            .get_record_batch(None)
            .expect("get_record_batch from reader");

        // Should have 2 rows
        assert_eq!(reader_batch.num_rows(), 2);

        // Now add to a new builder
        let mut b2 = SuperfileBuilder::new(opts).expect("new SuperfileBuilder");
        let stats = b2
            .add_batch_from_reader(&reader, None)
            .expect("add_batch_from_reader");
        assert_eq!(stats.n_docs, 2, "stats should report 2 documents");
        assert_eq!(stats.id_min, 10, "id_min should be 10");
        assert_eq!(stats.id_max, 11, "id_max should be 11");
        assert!(
            !stats.scalar_stats.is_empty(),
            "scalar_stats should have column entries"
        );
        let merged_bytes = b2.finish().expect("finish builder");

        // Read back and verify parquet data is correct
        let reader2 =
            SuperfileReader::open(Bytes::from(merged_bytes)).expect("open merged superfile reader");
        let merged_batch = reader2
            .get_record_batch(None)
            .expect("get_record_batch from merged reader");
        assert_eq!(merged_batch.num_rows(), 2);
    }

    #[test]
    fn add_batch_from_reader_adds_vectors_correctly() {
        let opts = BuilderOptions::new(
            schema_with_fts(),
            "doc_id",
            vec![],
            vec![default_vector_config("emb", 7)],
        );
        let mut b1 = SuperfileBuilder::new(opts.clone()).expect("new SuperfileBuilder");
        let schema = b1.opts.schema.clone();
        let batch = batch_two_rows(&schema);
        let mut v: Vec<f32> = vec![0.0; 32]; // 2 rows × 16 dim
        v[0] = 1.0;
        v[16 + 1] = 1.0;
        b1.add_batch(&batch, &[v.as_slice()]).expect("add_batch");
        let bytes = b1.finish().expect("finish builder");

        // Read vectors from original superfile
        let reader = SuperfileReader::open(Bytes::from(bytes)).expect("open superfile reader");
        let vectors_before = reader
            .vec()
            .expect("get vector reader")
            .get_vectors_fp32("emb")
            .expect("get vectors fp32");

        let mut b2 = SuperfileBuilder::new(opts).expect("new SuperfileBuilder");
        let stats = b2
            .add_batch_from_reader(&reader, None)
            .expect("add_batch_from_reader");
        assert_eq!(stats.n_docs, 2, "stats should report 2 documents");
        assert_eq!(stats.id_min, 10, "id_min should be 10");
        assert_eq!(stats.id_max, 11, "id_max should be 11");
        assert!(
            !stats.scalar_stats.is_empty(),
            "scalar_stats should have column entries"
        );
        let merged_bytes = b2.finish().expect("finish builder");

        // Read vectors from merged superfile
        let reader2 =
            SuperfileReader::open(Bytes::from(merged_bytes)).expect("open merged superfile reader");
        let vectors_after = reader2
            .vec()
            .expect("get vector reader")
            .get_vectors_fp32("emb")
            .expect("get vectors fp32");

        // Vectors should match
        assert_eq!(vectors_before.len(), vectors_after.len());
        for (v1, v2) in vectors_before.iter().zip(vectors_after.iter()) {
            for (val1, val2) in v1.iter().zip(v2.iter()) {
                assert!((val1 - val2).abs() < 1e-6);
            }
        }
    }

    #[tokio::test]
    async fn add_batch_from_reader_adds_fts_correctly() {
        let opts = BuilderOptions::new(
            schema_with_fts(),
            "doc_id",
            vec![FtsConfig::new("title")],
            vec![],
        );
        let mut b1 = SuperfileBuilder::new(opts.clone()).expect("new SuperfileBuilder");
        let schema = b1.opts.schema.clone();
        let batch = batch_two_rows(&schema);
        b1.add_batch(&batch, &[]).expect("add_batch");
        let bytes = b1.finish().expect("finish builder");

        // Read FTS data from original
        let reader = SuperfileReader::open(Bytes::from(bytes)).expect("open superfile reader");
        let fts_reader = reader.fts().expect("get fts reader");
        let results = fts_reader
            .search("title", &["hello"], 10, BoolMode::Or)
            .await
            .expect("search fts");
        assert_eq!(results.len(), 1);

        // Add to new builder
        let mut b2 = SuperfileBuilder::new(opts).expect("new SuperfileBuilder");
        let stats = b2
            .add_batch_from_reader(&reader, None)
            .expect("add_batch_from_reader");
        assert_eq!(stats.n_docs, 2, "stats should report 2 documents");
        assert_eq!(stats.id_min, 10, "id_min should be 10");
        assert_eq!(stats.id_max, 11, "id_max should be 11");
        assert!(
            !stats.scalar_stats.is_empty(),
            "scalar_stats should have column entries"
        );
        let merged_bytes = b2.finish().expect("finish builder");

        // Verify FTS still works after merge
        let reader2 =
            SuperfileReader::open(Bytes::from(merged_bytes)).expect("open merged superfile reader");
        let fts_reader2 = reader2.fts().expect("get fts reader");
        let results2 = fts_reader2
            .search("title", &["hello"], 10, BoolMode::Or)
            .await
            .expect("search fts in merged");
        assert_eq!(results2.len(), 1);
    }

    #[tokio::test]
    async fn add_batch_from_reader_to_non_empty_builder_includes_both_datasets() {
        let opts = BuilderOptions::new(
            schema_with_fts(),
            "doc_id",
            vec![FtsConfig::new("title")],
            vec![default_vector_config("emb", 7)],
        );

        // Create first superfile
        let mut b1 = SuperfileBuilder::new(opts.clone()).expect("new SuperfileBuilder");
        let schema = b1.opts.schema.clone();
        let batch1 = batch_two_rows(&schema);
        let mut v1: Vec<f32> = vec![0.0; 32];
        v1[0] = 1.0;
        v1[16 + 1] = 1.0;
        b1.add_batch(&batch1, &[v1.as_slice()]).expect("add_batch");
        let bytes1 = b1.finish().expect("finish builder");

        // Create second superfile
        let mut b2 = SuperfileBuilder::new(opts.clone()).expect("new SuperfileBuilder");
        let ids2 = decimal128_ids(vec![20u64, 21]);
        let title2 = LargeStringArray::from(vec!["foo bar", "baz qux"]);
        let body2 = LargeStringArray::from(vec!["quux corge", "grault garply"]);
        let batch2 = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(ids2), Arc::new(title2), Arc::new(body2)],
        )
        .expect("build RecordBatch");
        let mut v2: Vec<f32> = vec![0.0; 32];
        v2[1] = 1.0;
        v2[16] = 1.0;
        b2.add_batch(&batch2, &[v2.as_slice()]).expect("add_batch");
        let _bytes2 = b2.finish().expect("finish builder");

        // Read first superfile
        let reader1 = SuperfileReader::open(Bytes::from(bytes1)).expect("open reader1");

        // Create merged builder - add existing data + reader data
        let mut merged = SuperfileBuilder::new(opts.clone()).expect("new SuperfileBuilder");
        merged
            .add_batch(&batch2, &[v2.as_slice()])
            .expect("add_batch");
        let stats = merged
            .add_batch_from_reader(&reader1, None)
            .expect("add_batch_from_reader");
        assert_eq!(stats.n_docs, 2, "stats should report 2 documents");
        assert_eq!(stats.id_min, 10, "id_min should be 10");
        assert_eq!(stats.id_max, 11, "id_max should be 11");
        assert!(
            !stats.scalar_stats.is_empty(),
            "scalar_stats should have column entries"
        );
        let merged_bytes = merged.finish().expect("finish builder");

        // Verify merged result
        let merged_reader =
            SuperfileReader::open(Bytes::from(merged_bytes)).expect("open merged reader");

        // Should have 4 docs total (2 from batch2 + 2 from reader1)
        let merged_batch = merged_reader
            .get_record_batch(None)
            .expect("get_record_batch");
        assert_eq!(merged_batch.num_rows(), 4);

        // Verify vectors are correct
        let merged_vectors = merged_reader
            .vec()
            .expect("get vector reader")
            .get_vectors_fp32("emb")
            .expect("get vectors");
        assert_eq!(merged_vectors.len(), 4);

        // Verify FTS works and finds both datasets
        let fts_reader = merged_reader.fts().expect("get fts reader");
        let hello_results = fts_reader
            .search("title", &["hello"], 10, BoolMode::Or)
            .await
            .expect("search for hello");
        assert!(
            !hello_results.is_empty(),
            "should find 'hello' from first dataset"
        );

        let foo_results = fts_reader
            .search("title", &["foo"], 10, BoolMode::Or)
            .await
            .expect("search for foo");
        assert!(
            !foo_results.is_empty(),
            "should find 'foo' from second dataset"
        );
    }

    #[test]
    fn add_vector_fp32_returns_correct_vectors() {
        let opts = BuilderOptions::new(
            schema_with_fts(),
            "doc_id",
            vec![],
            vec![default_vector_config("emb", 7)],
        );
        let mut b = SuperfileBuilder::new(opts).expect("new SuperfileBuilder");
        let schema = b.opts.schema.clone();
        let batch = batch_two_rows(&schema);
        let mut v: Vec<f32> = vec![0.0; 32]; // 2 rows × 16 dim
        v[0] = 1.0;
        v[16] = 1.0;
        v[17] = 1.0;
        v[31] = 1.0;
        b.add_batch(&batch, &[v.as_slice()]).expect("add_batch");
        let bytes = b.finish().expect("finish builder");

        let reader = SuperfileReader::open(Bytes::from(bytes)).expect("open superfile reader");
        let vectors = reader
            .vec()
            .expect("get vector reader")
            .get_vectors_fp32("emb")
            .expect("get vectors fp32");

        // Verify structure
        assert_eq!(vectors.len(), 2, "should have 2 vectors");
        assert_eq!(
            vectors[0].len(),
            16,
            "first vector should have 16 dimensions"
        );
        assert_eq!(
            vectors[1].len(),
            16,
            "second vector should have 16 dimensions"
        );

        // Verify values
        assert!((vectors[0][0] - 1.0).abs() < 1e-6);
        assert!((vectors[0][1] - 0.0).abs() < 1e-6);
        // Cosine ingest normalizes at the builder seam (#512): row 1 was
        // fed as three unit components (norm √3) and is stored as its
        // unit-normalized self — each surviving component is 1/√3. Row 0
        // was already unit and passes through bit-for-bit above.
        let unit = 3.0f32.sqrt().recip();
        assert!((vectors[1][0] - unit).abs() < 1e-6);
        assert!((vectors[1][1] - unit).abs() < 1e-6);
        assert!((vectors[1][15] - unit).abs() < 1e-6);
    }

    #[test]
    fn add_vector_fp32_rejects_non_fp32_codec() {
        let opts = BuilderOptions::new(
            schema_with_fts(),
            "doc_id",
            vec![],
            vec![VectorConfig {
                column: "emb".into(),
                dim: 16,
                rot_seed: 7,
                metric: Metric::L2Sq,
                rerank_codec: RerankCodec::Sq8Residual,
                provided_centroids: None,
            }],
        );
        let mut b = SuperfileBuilder::new(opts).expect("new SuperfileBuilder");
        let schema = b.opts.schema.clone();
        let batch = batch_two_rows(&schema);
        let v: Vec<f32> = vec![0.0; 32];
        b.add_batch(&batch, &[v.as_slice()]).expect("add_batch");
        let bytes = b.finish().expect("finish builder");

        let reader = SuperfileReader::open(Bytes::from(bytes)).expect("open superfile reader");
        let result = reader
            .vec()
            .expect("get vector reader")
            .get_vectors_fp32("emb");

        assert!(result.is_err(), "should reject Sq8Residual codec");
    }

    #[tokio::test]
    async fn add_batch_from_reader_queries_work_correctly() {
        let opts = BuilderOptions::new(
            schema_with_fts(),
            "doc_id",
            vec![FtsConfig::new("title")],
            vec![default_vector_config("emb", 7)],
        );

        // Create original superfile
        let mut b1 = SuperfileBuilder::new(opts.clone()).expect("new SuperfileBuilder");
        let schema = b1.opts.schema.clone();
        let batch = batch_two_rows(&schema);
        let mut v: Vec<f32> = vec![0.0; 32]; // 2 rows × 16 dim
        v[0] = 1.0;
        v[16 + 1] = 1.0;
        b1.add_batch(&batch, &[v.as_slice()]).expect("add_batch");
        let bytes1 = b1.finish().expect("finish builder");

        // Read original superfile
        let reader1 = SuperfileReader::open(Bytes::from(bytes1)).expect("open reader1");

        // Create merged superfile with data from reader
        let mut b_merged = SuperfileBuilder::new(opts).expect("new SuperfileBuilder");
        let stats = b_merged
            .add_batch_from_reader(&reader1, None)
            .expect("add_batch_from_reader");
        assert_eq!(stats.n_docs, 2, "stats should report 2 documents");
        assert_eq!(stats.id_min, 10, "id_min should be 10");
        assert_eq!(stats.id_max, 11, "id_max should be 11");
        assert!(
            !stats.scalar_stats.is_empty(),
            "scalar_stats should have column entries"
        );
        let merged_bytes = b_merged.finish().expect("finish builder");

        // Read merged superfile
        let reader_merged =
            SuperfileReader::open(Bytes::from(merged_bytes)).expect("open merged reader");

        // Verify vector search works
        let vec_reader = reader_merged.vec().expect("get vector reader");
        let search_results = vec_reader
            .search(
                "emb",
                &[
                    1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                ],
                10,
                4,
                100,
            )
            .await
            .expect("vector search");
        assert!(
            !search_results.is_empty(),
            "vector search should return results"
        );

        // Verify FTS search works
        let fts_reader = reader_merged.fts().expect("get fts reader");
        let fts_results = fts_reader
            .search("title", &["hello"], 10, BoolMode::Or)
            .await
            .expect("fts search");
        assert!(!fts_results.is_empty(), "fts search should return results");

        // Verify parquet query works
        let batch = reader_merged
            .get_record_batch(None)
            .expect("get_record_batch");
        assert_eq!(batch.num_rows(), 2);
    }

    #[test]
    fn build_from_readers_rejects_empty_readers_array() {
        let result = SuperfileBuilder::build_from_readers(&[]);
        assert!(result.is_err(), "should reject empty readers array");
    }

    fn empty_bitmap() -> Option<Arc<RoaringBitmap>> {
        None
    }

    #[test]
    fn build_from_readers_single_reader_produces_valid_superfile() {
        let opts = BuilderOptions::new(
            schema_with_fts(),
            "doc_id",
            vec![FtsConfig::new("title")],
            vec![],
        );
        let mut b = SuperfileBuilder::new(opts).expect("new SuperfileBuilder");
        let schema = b.opts.schema.clone();
        let batch = batch_two_rows(&schema);
        b.add_batch(&batch, &[]).expect("add_batch");
        let original_bytes = b.finish().expect("finish builder");

        let reader = SuperfileReader::open(Bytes::from(original_bytes.clone()))
            .expect("open superfile reader");

        let (merged_bytes, stats) =
            SuperfileBuilder::build_from_readers(&[(Arc::new(reader), empty_bitmap())])
                .expect("build_from_readers");

        // Verify result is a valid superfile
        assert_eq!(&merged_bytes[..4], b"PAR1");
        assert_eq!(&merged_bytes[merged_bytes.len() - 4..], b"PAR1");

        // Verify stats are correct
        assert_eq!(stats.n_docs, 2);
        assert_eq!(stats.id_min, 10);
        assert_eq!(stats.id_max, 11);
        assert!(stats.scalar_stats.contains_key(&FieldId::ID_COLUMN));
        assert!(stats.scalar_stats.contains_key(&FieldId(1)));
        assert!(stats.scalar_stats.contains_key(&FieldId(2)));

        // Verify data is preserved
        let merged_reader =
            SuperfileReader::open(Bytes::from(merged_bytes)).expect("open merged reader");
        let merged_batch = merged_reader
            .get_record_batch(None)
            .expect("get_record_batch");
        assert_eq!(merged_batch.num_rows(), 2);
    }

    #[test]
    fn build_from_readers_merges_multiple_readers_correctly() {
        let opts = BuilderOptions::new(
            schema_with_fts(),
            "doc_id",
            vec![FtsConfig::new("title")],
            vec![],
        );

        // Create first superfile
        let mut b1 = SuperfileBuilder::new(opts.clone()).expect("new SuperfileBuilder");
        let schema = b1.opts.schema.clone();
        let batch1 = batch_two_rows(&schema);
        b1.add_batch(&batch1, &[]).expect("add_batch");
        let bytes1 = b1.finish().expect("finish builder");

        // Create second superfile
        let mut b2 = SuperfileBuilder::new(opts).expect("new SuperfileBuilder");
        let ids2 = decimal128_ids(vec![20u64, 21]);
        let title2 = LargeStringArray::from(vec!["foo bar", "baz qux"]);
        let body2 = LargeStringArray::from(vec!["quux corge", "grault garply"]);
        let batch2 = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(ids2), Arc::new(title2), Arc::new(body2)],
        )
        .expect("build RecordBatch");
        b2.add_batch(&batch2, &[]).expect("add_batch");
        let bytes2 = b2.finish().expect("finish builder");

        let reader1 = SuperfileReader::open(Bytes::from(bytes1)).expect("open reader1");
        let reader2 = SuperfileReader::open(Bytes::from(bytes2)).expect("open reader2");

        let (merged_bytes, stats) = SuperfileBuilder::build_from_readers(&[
            (Arc::new(reader1), empty_bitmap()),
            (Arc::new(reader2), empty_bitmap()),
        ])
        .expect("build_from_readers");

        // Verify stats are correct
        assert_eq!(stats.n_docs, 4, "should have 4 total documents");
        assert_eq!(stats.id_min, 10, "id_min should be 10");
        assert_eq!(stats.id_max, 21, "id_max should be 21");
        assert_eq!(stats.scalar_stats.len(), 3, "should have 3 columns");

        // Verify merged superfile
        let merged_reader =
            SuperfileReader::open(Bytes::from(merged_bytes)).expect("open merged reader");
        let merged_batch = merged_reader
            .get_record_batch(None)
            .expect("get_record_batch");

        // Should have 4 rows total (2 + 2)
        assert_eq!(merged_batch.num_rows(), 4);
    }

    /// A compacted (merged) superfile carries the stable-id sidecar — the
    /// build path `optimize()` uses — and resolving `_id` through it matches
    /// the merged Parquet id column, over non-contiguous ids where span
    /// arithmetic can't apply.
    #[test]
    fn merged_superfile_writes_sidecar_and_resolves_id() {
        use crate::superfile::format::footer::read_kv_metadata;

        let opts = BuilderOptions::new(
            schema_with_fts(),
            "doc_id",
            vec![FtsConfig::new("title")],
            vec![],
        );
        let schema = opts.schema.clone();

        let mut b1 = SuperfileBuilder::new(opts.clone()).expect("new b1");
        let batch1 = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(decimal128_ids(vec![100u64, 305])),
                Arc::new(LargeStringArray::from(vec!["alpha beta", "gamma delta"])),
                Arc::new(LargeStringArray::from(vec!["x", "y"])),
            ],
        )
        .expect("batch1");
        b1.add_batch(&batch1, &[]).expect("add b1");
        let bytes1 = b1.finish().expect("finish b1");

        let mut b2 = SuperfileBuilder::new(opts).expect("new b2");
        let batch2 = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(decimal128_ids(vec![7u64, 90_210])),
                Arc::new(LargeStringArray::from(vec!["foo bar", "baz qux"])),
                Arc::new(LargeStringArray::from(vec!["p", "q"])),
            ],
        )
        .expect("batch2");
        b2.add_batch(&batch2, &[]).expect("add b2");
        let bytes2 = b2.finish().expect("finish b2");

        let r1 = SuperfileReader::open(Bytes::from(bytes1)).expect("open r1");
        let r2 = SuperfileReader::open(Bytes::from(bytes2)).expect("open r2");
        let (merged_bytes, _) = SuperfileBuilder::build_from_readers(&[
            (Arc::new(r1), empty_bitmap()),
            (Arc::new(r2), empty_bitmap()),
        ])
        .expect("merge");

        // The merge path wrote the sidecar (this is the compaction path).
        let kvs = read_kv_metadata(&merged_bytes).expect("kv metadata");
        assert!(
            kvs.contains_key(kv::IDS_LENGTH),
            "merge/compaction writes the stable-id sidecar"
        );

        let merged = SuperfileReader::open(Bytes::from(merged_bytes)).expect("open merged");
        let n = merged.n_docs() as u32;
        let locals: Vec<u32> = (0..n).collect();
        // Resolves through the sidecar (present on open).
        let resolved = merged
            .take_by_local_doc_ids(&locals, &["doc_id"])
            .expect("resolve via sidecar");
        let resolved = resolved
            .column(0)
            .as_any()
            .downcast_ref::<Decimal128Array>()
            .expect("decimal ids");

        // Ground truth: the merged id column read in row order.
        let full = merged.get_record_batch(None).expect("full batch");
        let idx = full.schema().index_of("doc_id").expect("doc_id column");
        let truth = full
            .column(idx)
            .as_any()
            .downcast_ref::<Decimal128Array>()
            .expect("decimal ids");

        let resolved: Vec<i128> = (0..resolved.len()).map(|i| resolved.value(i)).collect();
        let truth: Vec<i128> = (0..truth.len()).map(|i| truth.value(i)).collect();
        assert_eq!(
            resolved, truth,
            "sidecar-resolved ids match the merged Parquet id column"
        );
    }

    /// Turn a slice of file-local doc ids into a tombstone bitmap, or `None`
    /// when the slice is empty (the "nothing deleted" case).
    fn tombstones(ids: &[u32]) -> Option<Arc<RoaringBitmap>> {
        if ids.is_empty() {
            return None;
        }
        let mut b = RoaringBitmap::new();
        for &id in ids {
            b.insert(id);
        }
        Some(Arc::new(b))
    }

    /// Collect a superfile's full FTS content — every `(term, doc_id, tf,
    /// positions)` posting plus the per-doc lengths — into comparable form. Two
    /// superfiles with equal collections score every BM25 query identically:
    /// same postings, same term frequencies, same doc-lengths (avgdl), same doc
    /// order. Postings are sorted so insertion order can't mask a real mismatch.
    /// Every posting and doc length the blob holds, keyed by the Parquet
    /// row rather than by the position the blob happens to store the
    /// document at.
    ///
    /// A blob that stores its documents under an order of its own holds
    /// the same content at different positions, so comparing two blobs by
    /// raw position would call them different when they say the same
    /// thing. Translating both to rows keeps the comparison exact -- every
    /// term, every frequency, every position, every length -- while
    /// letting a reordered blob be compared against one in arrival order.
    fn collect_fts_content(
        reader: &SuperfileReader,
    ) -> (Vec<(Vec<u8>, u32, u32, Vec<u32>)>, Vec<u32>) {
        let fts = reader.fts().expect("merged superfile has an FTS blob");
        let n_cols = fts.fts_columns().count() as u32;
        let map = fts.doc_map().expect("doc-id map");
        let row_of = |doc_id: u32| map.row_of(FtsDocId::new(doc_id)).get();
        let mut postings: Vec<(Vec<u8>, u32, u32, Vec<u32>)> = Vec::new();
        let mut doc_lengths: Vec<u32> = Vec::new();
        for column_id in 0..n_cols {
            fts.for_each_term_posting(column_id, |term, doc_id, tf, pos| {
                postings.push((term.to_vec(), row_of(doc_id), tf, pos.to_vec()));
                Ok(())
            })
            .expect("enumerate postings");
            // Placed by row for the same reason.
            let stored = fts.read_doc_lengths(column_id).expect("doc-lengths");
            let mut by_row = vec![0u32; stored.len()];
            for (doc_id, &len) in stored.iter().enumerate() {
                by_row[row_of(doc_id as u32) as usize] = len;
            }
            doc_lengths.extend(by_row);
        }
        postings.sort();
        (postings, doc_lengths)
    }

    /// The k-way FTS merge must be indistinguishable from re-indexing: it carries
    /// each input's prebuilt postings across instead of re-tokenizing, so the
    /// merged superfile must return the same query results — identical postings,
    /// term frequencies, positions, doc-lengths, and doc order (Parquet body) —
    /// as `build_from_readers` produces from the same inputs. This is the
    /// correctness bar — byte-identical top-k and scores — proven here on
    /// planted corpora spanning shared terms across inputs, the positional
    /// codec, and tombstoned rows.
    fn assert_fts_merge_matches_reindex(positions: bool, deletes: &[&[u32]]) {
        let opts = BuilderOptions::new(
            schema_with_fts(),
            "doc_id",
            vec![FtsConfig::new("title").positions(positions)],
            vec![],
        );
        let schema = opts.schema.clone();

        // Two inputs sharing terms (hello/world/rust/async) so the merge has to
        // fold each input's postings into one term dictionary.
        let build_input = |ids: Vec<u64>, titles: Vec<&str>, bodies: Vec<&str>| -> Vec<u8> {
            let mut b = SuperfileBuilder::new(opts.clone()).expect("new SuperfileBuilder");
            let batch = RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(decimal128_ids(ids)),
                    Arc::new(LargeStringArray::from(titles)),
                    Arc::new(LargeStringArray::from(bodies)),
                ],
            )
            .expect("build RecordBatch");
            b.add_batch(&batch, &[]).expect("add_batch");
            b.finish().expect("finish builder")
        };

        let bytes1 = build_input(
            vec![10, 11, 12],
            vec!["hello world", "rust async", "hello rust"],
            vec!["a b", "c d", "e f"],
        );
        let bytes2 = build_input(
            vec![20, 21],
            vec!["world async", "hello world rust"],
            vec!["g h", "i j"],
        );

        let reader1 = SuperfileReader::open(Bytes::from(bytes1)).expect("open reader1");
        let reader2 = SuperfileReader::open(Bytes::from(bytes2)).expect("open reader2");
        let inputs = vec![
            (
                Arc::new(reader1),
                tombstones(deletes.first().copied().unwrap_or(&[])),
            ),
            (
                Arc::new(reader2),
                tombstones(deletes.get(1).copied().unwrap_or(&[])),
            ),
        ];

        let (reindex_bytes, reindex_stats) =
            SuperfileBuilder::build_from_readers(&inputs).expect("re-index build");
        let (merge_bytes, merge_stats) =
            SuperfileBuilder::build_from_readers_fts_merge(&inputs).expect("k-way fts merge");

        assert_eq!(
            reindex_stats.n_docs, merge_stats.n_docs,
            "merge and re-index must agree on surviving doc count"
        );

        let reindex_reader =
            SuperfileReader::open(Bytes::from(reindex_bytes)).expect("open re-index reader");
        let merge_reader =
            SuperfileReader::open(Bytes::from(merge_bytes)).expect("open merge reader");

        // Parquet body: identical rows in identical order (dense doc-id space).
        let reindex_batch = reindex_reader
            .get_record_batch(None)
            .expect("re-index batch");
        let merge_batch = merge_reader.get_record_batch(None).expect("merge batch");
        assert_eq!(
            reindex_batch, merge_batch,
            "scalar body must match row-for-row (positions={positions}, deletes={deletes:?})"
        );

        // FTS: identical postings, tfs, positions, and doc-lengths → identical
        // BM25 scores for every query.
        let (reindex_postings, reindex_dls) = collect_fts_content(&reindex_reader);
        let (merge_postings, merge_dls) = collect_fts_content(&merge_reader);
        assert_eq!(
            reindex_dls, merge_dls,
            "doc-lengths must match (positions={positions}, deletes={deletes:?})"
        );
        assert_eq!(
            reindex_postings, merge_postings,
            "FTS postings must match (positions={positions}, deletes={deletes:?})"
        );
    }

    /// A superfile that already stores its documents under an order of
    /// its own, merged again without choosing a new one.
    ///
    /// The term-by-term merge joins each input's postings for a term in
    /// input order and never sorts, so it needs every input's remap to
    /// rise. This input's remap is keyed by the ids its postings are
    /// stored under, and those do not run with its rows, so the remap
    /// falls and the merge has to take the sorting path instead.
    ///
    /// Reaching the case takes some doing, which is why it is worth
    /// pinning: a merge large enough to have chosen an order once is
    /// normally large enough to choose one again, and only tombstones
    /// dropping the survivors below the threshold leave the second merge
    /// in arrival order with a reordered input in hand.
    #[tokio::test]
    async fn a_merge_of_a_reordered_input_that_keeps_arrival_order_still_answers() {
        const PER_INPUT: u64 = 2_600;
        /// Enough deleted to put the survivors under the size at which a
        /// merge chooses an order, so the second merge keeps arrival
        /// order and the input's own order is the only one in play.
        const DELETED: u32 = 1_200;

        let opts = BuilderOptions::new(
            schema_with_fts(),
            "doc_id",
            vec![FtsConfig::new("title").positions(true)],
            vec![],
        );
        let schema = opts.schema.clone();
        let r1 = SuperfileReader::open(Bytes::from(reorder_corpus_input(
            &opts, &schema, 0, PER_INPUT,
        )))
        .expect("open 1");
        let r2 = SuperfileReader::open(Bytes::from(reorder_corpus_input(
            &opts,
            &schema,
            PER_INPUT,
            PER_INPUT * 2,
        )))
        .expect("open 2");

        // First merge: big enough to choose an order, so its output
        // stores its documents under one.
        let (reordered, _) = SuperfileBuilder::build_from_readers_fts_merge(&[
            (Arc::new(r1), None),
            (Arc::new(r2), None),
        ])
        .expect("first merge");
        let reordered = Arc::new(SuperfileReader::open(Bytes::from(reordered)).expect("open"));
        assert!(
            reordered.fts().expect("fts").has_doc_map(),
            "the first merge must reorder for this test to mean anything"
        );

        let deleted: RoaringBitmap = (0..DELETED).collect();
        let inputs = vec![(Arc::clone(&reordered), Some(Arc::new(deleted)))];

        let (reindex_bytes, _) =
            SuperfileBuilder::build_from_readers(&inputs).expect("re-index build");
        let (merge_bytes, _) =
            SuperfileBuilder::build_from_readers_fts_merge(&inputs).expect("second merge");
        let reindex = SuperfileReader::open(Bytes::from(reindex_bytes)).expect("open re-index");
        let merged = SuperfileReader::open(Bytes::from(merge_bytes)).expect("open merged");

        assert!(
            !merged.fts().expect("fts").has_doc_map(),
            "survivors below the threshold keep arrival order, which is the case under test"
        );
        assert_eq!(
            reindex.get_record_batch(None).expect("re-index rows"),
            merged.get_record_batch(None).expect("merged rows"),
            "the surviving rows must be the same either way"
        );

        // And the index answers the same, which is what a falling remap
        // through the term-by-term merge would quietly break.
        let all_k = (PER_INPUT * 2) as usize + 1;
        for terms in [
            &["common"][..],
            &["t0"][..],
            &["t0", "t1"][..],
            &["t41"][..],
        ] {
            let mut want = reindex
                .bm25_hits_async("title", &terms.join(" "), all_k, BoolMode::Or)
                .await
                .expect("re-index search");
            let mut got = merged
                .bm25_hits_async("title", &terms.join(" "), all_k, BoolMode::Or)
                .await
                .expect("merged search");
            assert_eq!(want.len(), got.len(), "{terms:?}: match count");
            want.sort_by_key(|&(d, _)| d);
            got.sort_by_key(|&(d, _)| d);
            for ((dw, sw), (dg, sg)) in want.iter().zip(got.iter()) {
                assert_eq!(dw, dg, "{terms:?}: row {dw} missing or extra");
                assert!((sw - sg).abs() < 1e-5, "{terms:?} row {dw}: {sw} vs {sg}");
            }
        }
    }

    /// The width is fixed and the budget decides how many documents are
    /// reordered together, so a merge stays reorderable however large it
    /// grows and a small one does no more work per document than a large one.
    #[test]
    fn a_merge_too_large_to_hold_is_reordered_in_runs() {
        let rich = 200;
        let plan = |docs: usize| {
            reorder_plan(docs, docs as u64 * rich, None)
                .unwrap_or_else(|| panic!("{docs} documents still reorder"))
        };
        let budget = reorder_budget_bytes(None);

        // Everything a production merge is actually made of reorders whole, at
        // the one width this has ever been measured at. A merge a twentieth
        // the size of another reads just as much of each document.
        for docs in [89_034usize, 185_000, 355_000, 2_170_000, 5_000_000] {
            let p = plan(docs);
            assert_eq!(
                (p.terms_per_doc, p.chunk_docs),
                (REORDER_TERMS_PER_DOC, docs),
                "{docs} documents should reorder whole at the fixed width"
            );
        }

        // Past what the budget holds, the width stays and the runs get
        // shorter, where this used to narrow the width until it gave up on
        // reordering altogether.
        for docs in [25_160_520usize, 100_000_000, 2_000_000_000] {
            let p = plan(docs);
            assert_eq!(
                p.terms_per_doc, REORDER_TERMS_PER_DOC,
                "{docs}: a chunked merge keeps the width"
            );
            assert!(p.chunk_docs < docs, "{docs}: expected runs");
            let wants = p.chunk_docs as u64 * p.terms_per_doc as u64 * size_of::<u32>() as u64;
            assert!(wants <= budget, "{docs}: a run wants {wants} of {budget}");
        }

        // Narrowing is worth it only when it is what keeps the merge whole.
        // Thirty million documents carrying two eligible terms fit in one run
        // at that width and would not at sixteen.
        let poor =
            reorder_plan(30_000_000, 30_000_000 * 2, None).expect("two terms apiece still group");
        assert_eq!((poor.terms_per_doc, poor.chunk_docs), (2, 30_000_000));

        // A merge that gets split either way keeps the full width rather than
        // reading its long documents short for nothing.
        let wide = reorder_plan(400_000_000, 400_000_000 * 2, None).expect("still reorders");
        assert_eq!(wide.terms_per_doc, REORDER_TERMS_PER_DOC);

        // A merge that fits at the full width is never narrowed.
        let fits = reorder_plan(1_000_000, 1_000_000 * 2, None).expect("still reorders");
        assert_eq!(
            (fits.terms_per_doc, fits.chunk_docs),
            (REORDER_TERMS_PER_DOC, 1_000_000)
        );

        // Runs divide evenly, so a merge a hair past what the budget holds
        // does not get a second run of a handful of documents -- a run of 32
        // or fewer is below the size the bisection splits at.
        let holds = (reorder_budget_bytes(None)
            / size_of::<u32>() as u64
            / REORDER_TERMS_PER_DOC as u64) as usize;
        let over = plan(holds + 10);
        assert_eq!(
            over.chunk_docs,
            (holds + 10).div_ceil(2),
            "runs should halve"
        );
        let last = (holds + 10) - over.chunk_docs;
        assert!(
            over.chunk_docs - last <= 1,
            "the runs should come out even, got {} and {last}",
            over.chunk_docs
        );

        // The budget comes from the run's own settings, not the global ones.
        let roomy = reorder_plan(20_000_000, 20_000_000 * 200, Some(32_768))
            .expect("a larger budget still reorders");
        assert_eq!(
            roomy.chunk_docs, 20_000_000,
            "a run given more memory holds more documents"
        );

        // Nothing eligible is the one case with nothing to group by.
        assert!(reorder_plan(1_000, 0, None).is_none());
    }

    /// Documents the oriented merge keeps: enough for five levels of the
    /// bisection's splits.
    const ORIENTED_SURVIVORS: u64 = 32 * crate::superfile::fts::posting::BLOCK_LEN as u64;
    /// Documents in each of the two inputs the reordered input is merged
    /// from: together past the size at which a merge chooses an order.
    const ORIENTED_FIRST_INPUTS: u64 = 2_600;
    /// Rows of the reordered input deleted before it is merged again.
    const ORIENTED_DELETED: u64 = 1_200;
    /// Filler words a document may carry beyond its title or body, so the
    /// documents' lengths vary from one to the next.
    const ORIENTED_MAX_FILLER: u64 = 12;
    /// Distinct body words the oriented corpus shares, so the body column
    /// carries terms the bisection can group by.
    const ORIENTED_BODY_WORDS: u64 = 50;
    /// SplitMix64's multipliers, which scatter consecutive ids into
    /// unrelated filler counts.
    const SPLITMIX_GAMMA: u64 = 0x9e37_79b9_7f4a_7c15;
    const SPLITMIX_MIX: u64 = 0xbf58_476d_1ce4_e5b9;

    /// Filler words a document carries in one column: a hash of its id
    /// and the column, so lengths vary independently of the topics the
    /// bisection groups by and of each other.
    fn oriented_filler(id: u64, column: u64) -> String {
        let mut h = id.wrapping_mul(SPLITMIX_GAMMA) ^ column;
        h ^= h >> 31;
        h = h.wrapping_mul(SPLITMIX_MIX);
        h ^= h >> 29;
        (0..h % ORIENTED_MAX_FILLER)
            .map(|w| format!("f{column}x{w}"))
            .collect::<Vec<_>>()
            .join(" ")
    }

    /// Walk the bisection tree over `lengths`, in stored order, and check
    /// that every split it made puts its shorter half, by mean, first.
    /// Returns the total length.
    fn assert_shorter_half_first(lengths: &[u64], at: usize, depth: u32) -> u64 {
        if crate::superfile::fts::reorder::is_leaf(lengths.len(), depth) {
            return lengths.iter().sum();
        }
        let mid = crate::superfile::fts::reorder::split_point(lengths.len());
        let left = assert_shorter_half_first(&lengths[..mid], at, depth + 1);
        let right = assert_shorter_half_first(&lengths[mid..], at + mid, depth + 1);
        let (left_n, right_n) = (mid as u128, (lengths.len() - mid) as u128);
        assert!(
            u128::from(left) * right_n <= u128::from(right) * left_n,
            "split of {} docs at doc {at}: the first half (total {left}) is longer on \
             average than the second (total {right})",
            lengths.len()
        );
        left + right
    }

    /// A merge that chooses its own order lays out every split of it with
    /// the shorter documents first, measured across every full-text column
    /// and read through the doc map of a reordered input with deletions.
    /// The stored doc lengths are in the order the blob keeps its
    /// documents, so walking them checks the orientation the merge wrote,
    /// and the lengths it oriented by having been mapped to the right rows.
    #[test]
    fn a_reordered_merge_puts_the_shorter_half_first_at_every_split() {
        let opts = BuilderOptions::new(
            schema_with_fts(),
            "doc_id",
            vec![
                FtsConfig::new("title").positions(true),
                FtsConfig::new("body"),
            ],
            vec![],
        );
        let schema = opts.schema.clone();
        let input = |lo: u64, hi: u64| {
            let bytes = corpus_input(
                &opts,
                &schema,
                lo,
                hi,
                |i| format!("{} {}", reorder_corpus_title(i), oriented_filler(i, 0)),
                |i| {
                    format!(
                        "body b{} {}",
                        i % ORIENTED_BODY_WORDS,
                        oriented_filler(i, 1)
                    )
                },
            );
            Arc::new(SuperfileReader::open(Bytes::from(bytes)).expect("open an input"))
        };

        // The first merge stores its documents under an order of its own, so
        // its blob ids do not run with its rows.
        let (reordered, _) = SuperfileBuilder::build_from_readers_fts_merge(&[
            (input(0, ORIENTED_FIRST_INPUTS), None),
            (
                input(ORIENTED_FIRST_INPUTS, 2 * ORIENTED_FIRST_INPUTS),
                None,
            ),
        ])
        .expect("first merge");
        let reordered = Arc::new(SuperfileReader::open(Bytes::from(reordered)).expect("open"));
        assert!(
            reordered.fts().expect("fts").has_doc_map(),
            "the first merge must reorder for its input to be a reordered one"
        );

        let kept = 2 * ORIENTED_FIRST_INPUTS - ORIENTED_DELETED;
        let lo = 2 * ORIENTED_FIRST_INPUTS;
        let deleted: RoaringBitmap = (0..ORIENTED_DELETED as u32).collect();
        let inputs = [
            (Arc::clone(&reordered), Some(Arc::new(deleted))),
            (input(lo, lo + ORIENTED_SURVIVORS - kept), None),
        ];
        let (merged, _) =
            SuperfileBuilder::build_from_readers_fts_merge(&inputs).expect("second merge");
        let merged = SuperfileReader::open(Bytes::from(merged)).expect("open merged");
        let fts = merged.fts().expect("merged fts");
        assert!(fts.has_doc_map(), "the second merge must choose an order");

        let mut lengths = vec![0u64; ORIENTED_SURVIVORS as usize];
        for column in 0..fts.fts_columns().count() as u32 {
            let stored = fts.read_doc_lengths(column).expect("doc-lengths");
            assert_eq!(
                stored.len(),
                lengths.len(),
                "column {column}: one length per doc"
            );
            for (total, &len) in lengths.iter_mut().zip(stored.iter()) {
                *total += u64::from(len);
            }
        }
        assert_shorter_half_first(&lengths, 0, 0);
    }

    /// One document of the reordering corpus: drawn from a few
    /// vocabularies and interleaved, so no input is a single topic and
    /// arrival order groups nothing. The pair "t0 t1" recurs, giving a
    /// phrase to look for that is not simply every document carrying
    /// both words.
    fn reorder_corpus_title(id: u64) -> String {
        let topic = (id % 4) as u32;
        let base = topic * 40;
        let mut t = String::new();
        if id.is_multiple_of(5) {
            t.push_str("t0 t1 ");
        }
        for step in 0..6u32 {
            t.push_str(&format!("t{} ", base + (id as u32 + step * 7) % 40));
        }
        t.push_str("common");
        t
    }

    /// The run's budget survives the reshaping a merge does to its options,
    /// so the width and run length the plan picks are the ones the caller's
    /// settings asked for rather than the configured default.
    #[test]
    fn a_merge_keeps_the_budget_its_run_was_given() {
        let opts = BuilderOptions::new(
            schema_with_fts(),
            "doc_id",
            vec![FtsConfig::new("title").positions(true)],
            vec![],
        );
        assert_eq!(opts.merge_input_mb, None, "no run behind a plain build");

        let given = opts.clone().with_merge_input_mb(Some(16_384));
        assert_eq!(given.merge_input_mb, Some(16_384));

        // The merge rebuilds its options from the inputs before it runs, and
        // that reshaping must not drop the budget on the way.
        let bytes = reorder_corpus_input(&given, &given.schema.clone(), 0, 64);
        let reader = SuperfileReader::open(Bytes::from(bytes)).expect("open");
        let inputs = vec![MergeInput {
            reader: Arc::new(reader),
            deleted: None,
            adapter: None,
        }];
        let reshaped = merge_builder_opts(&inputs, given).expect("merge options");
        assert_eq!(
            reshaped.merge_input_mb,
            Some(16_384),
            "the budget must reach the builder the merge actually runs with"
        );
    }

    /// A merge too large to hold at a usable width is reordered in runs, and
    /// the runs together still name every row exactly once and answer every
    /// query the same.
    ///
    /// The budget is narrowed rather than the merge enlarged: at the real one
    /// this path needs more than twenty million documents.
    #[tokio::test]
    async fn a_chunked_merge_keeps_every_row_and_every_answer() {
        const PER_INPUT: u64 = 2_600;
        /// Too small to hold this merge at any usable width, whatever its
        /// documents carry, so the merge has to be reordered in runs.
        const BUDGET_BYTES: u64 = 16 * 1024;

        let opts = BuilderOptions::new(
            schema_with_fts(),
            "doc_id",
            vec![FtsConfig::new("title").positions(true)],
            vec![],
        );
        let schema = opts.schema.clone();
        let n = (PER_INPUT * 2) as usize;
        let r1 = SuperfileReader::open(Bytes::from(reorder_corpus_input(
            &opts, &schema, 0, PER_INPUT,
        )))
        .expect("open 1");
        let r2 = SuperfileReader::open(Bytes::from(reorder_corpus_input(
            &opts,
            &schema,
            PER_INPUT,
            PER_INPUT * 2,
        )))
        .expect("open 2");
        let inputs = vec![
            (Arc::new(r1), tombstones(&[])),
            (Arc::new(r2), tombstones(&[])),
        ];

        let (reindex_bytes, _) =
            SuperfileBuilder::build_from_readers(&inputs).expect("re-index build");
        let (merge_bytes, _) = with_reorder_budget(BUDGET_BYTES, || {
            // Term-poor and term-rich alike, this budget leaves no room to
            // hold the merge whole, so it is reordered in runs of its rows
            // rather than left in arrival order.
            for carried in [2u64, 100] {
                let plan =
                    reorder_plan(n, n as u64 * carried, None).expect("the merge still reorders");
                assert!(
                    plan.chunk_docs < n,
                    "carrying {carried}: expected runs, got all {n} rows at once"
                );
            }
            SuperfileBuilder::build_from_readers_fts_merge(&inputs).expect("k-way fts merge")
        });

        let reindex_reader =
            SuperfileReader::open(Bytes::from(reindex_bytes)).expect("open re-index");
        let merge_reader = SuperfileReader::open(Bytes::from(merge_bytes)).expect("open merge");
        let merge_fts = merge_reader.fts().expect("merged fts");
        let reindex_fts = reindex_reader.fts().expect("re-index fts");
        assert!(
            merge_fts.has_doc_map(),
            "a chunked merge still chooses its own order"
        );

        // Every row is still there, in its arrival position.
        assert_eq!(
            reindex_reader
                .get_record_batch(None)
                .expect("re-index rows"),
            merge_reader.get_record_batch(None).expect("merged rows"),
            "reordering in runs must not move a Parquet row"
        );

        // And the postings, which the runs wrote in a different order from
        // every input and from the re-indexed file, still answer the same.
        let all_k = n + 1;
        for terms in [
            &["t0"][..],
            &["t41"][..],
            &["common"][..],
            &["t0", "t41"][..],
            &["t5", "t45", "t85"][..],
        ] {
            let mut want = reindex_fts
                .search("title", terms, all_k, BoolMode::Or)
                .await
                .expect("re-index search");
            let mut got = merge_fts
                .search("title", terms, all_k, BoolMode::Or)
                .await
                .expect("merged search");
            assert_eq!(want.len(), got.len(), "{terms:?}: match count");
            want.sort_by_key(|&(d, _)| d);
            got.sort_by_key(|&(d, _)| d);
            for ((dw, sw), (dg, sg)) in want.iter().zip(got.iter()) {
                assert_eq!(dw, dg, "{terms:?}: row {dw} missing or extra");
                assert!((sw - sg).abs() < 1e-5, "{terms:?} row {dw}: {sw} vs {sg}");
            }
        }
    }

    /// Documents in each input of [`reordered_superfile_bytes`]: enough for the merge to choose an
    /// order.
    const REORDERED_PER_INPUT: u64 = 2_600;

    /// See [`super::reordered_test_superfile`].
    pub(super) fn reordered_superfile_bytes() -> Vec<u8> {
        let opts = BuilderOptions::new(
            schema_with_fts(),
            "doc_id",
            vec![FtsConfig::new("title").positions(true)],
            vec![],
        );
        let schema = opts.schema.clone();
        let input = |lo, hi| {
            let bytes = reorder_corpus_input(&opts, &schema, lo, hi);
            Arc::new(SuperfileReader::open(Bytes::from(bytes)).expect("open an input"))
        };
        let inputs = [
            (input(0, REORDERED_PER_INPUT), None),
            (input(REORDERED_PER_INPUT, 2 * REORDERED_PER_INPUT), None),
        ];
        let (bytes, _) = SuperfileBuilder::build_from_readers_fts_merge(&inputs).expect("merge");
        bytes
    }

    /// One superfile of that corpus, ids `lo..hi`.
    fn reorder_corpus_input(
        opts: &BuilderOptions,
        schema: &Arc<Schema>,
        lo: u64,
        hi: u64,
    ) -> Vec<u8> {
        corpus_input(opts, schema, lo, hi, reorder_corpus_title, |i| {
            format!("body {i}")
        })
    }

    /// One superfile of ids `lo..hi`, its title and body drawn from the
    /// given functions of the id.
    fn corpus_input(
        opts: &BuilderOptions,
        schema: &Arc<Schema>,
        lo: u64,
        hi: u64,
        title: impl Fn(u64) -> String,
        body: impl Fn(u64) -> String,
    ) -> Vec<u8> {
        let mut b = SuperfileBuilder::new(opts.clone()).expect("new SuperfileBuilder");
        let ids: Vec<u64> = (lo..hi).collect();
        let titles: Vec<String> = ids.iter().map(|&i| title(i)).collect();
        let bodies: Vec<String> = ids.iter().map(|&i| body(i)).collect();
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(decimal128_ids(ids)),
                Arc::new(LargeStringArray::from(titles)),
                Arc::new(LargeStringArray::from(bodies)),
            ],
        )
        .expect("build RecordBatch");
        b.add_batch(&batch, &[]).expect("add_batch");
        b.finish().expect("finish builder")
    }

    /// A merge large enough to choose its own document order must leave
    /// the Parquet rows exactly where a re-index puts them, and must
    /// answer the same queries with the same scores.
    ///
    /// Both halves matter. The rows not moving is the whole point of
    /// putting the order inside the FTS blob: row-group statistics, the
    /// vector blob and the table's time ordering all depend on arrival
    /// order and none of them is consulted here. The answers matching is
    /// what says the doc-id map is being written and read correctly,
    /// since the merged blob's postings are in a different order from
    /// every input's and from the re-indexed file's.
    async fn assert_large_fts_merge_reorders(positions: bool, deletes: &[&[u32]]) {
        // Comfortably past the size below which arrival order is kept.
        const PER_INPUT: u64 = 2_600;
        let opts = BuilderOptions::new(
            schema_with_fts(),
            "doc_id",
            vec![FtsConfig::new("title").positions(positions)],
            vec![],
        );
        let schema = opts.schema.clone();

        let build_input =
            |lo: u64, hi: u64| -> Vec<u8> { reorder_corpus_input(&opts, &schema, lo, hi) };

        let r1 = SuperfileReader::open(Bytes::from(build_input(0, PER_INPUT))).expect("open 1");
        let r2 = SuperfileReader::open(Bytes::from(build_input(PER_INPUT, PER_INPUT * 2)))
            .expect("open 2");
        let inputs = vec![
            (
                Arc::new(r1),
                tombstones(deletes.first().copied().unwrap_or(&[])),
            ),
            (
                Arc::new(r2),
                tombstones(deletes.get(1).copied().unwrap_or(&[])),
            ),
        ];

        let (reindex_bytes, _) =
            SuperfileBuilder::build_from_readers(&inputs).expect("re-index build");
        let (merge_bytes, _) =
            SuperfileBuilder::build_from_readers_fts_merge(&inputs).expect("k-way fts merge");

        let reindex_reader =
            SuperfileReader::open(Bytes::from(reindex_bytes)).expect("open re-index");
        let merge_reader = SuperfileReader::open(Bytes::from(merge_bytes)).expect("open merge");

        let merge_fts = merge_reader.fts().expect("merged fts");
        let reindex_fts = reindex_reader.fts().expect("re-index fts");
        assert!(
            merge_fts.has_doc_map(),
            "a merge this size chooses its own order (positions={positions}, deletes={deletes:?})"
        );
        assert!(
            !reindex_fts.has_doc_map(),
            "a plain build keeps arrival order"
        );

        // The rows did not move.
        assert_eq!(
            reindex_reader
                .get_record_batch(None)
                .expect("re-index rows"),
            merge_reader.get_record_batch(None).expect("merged rows"),
            "reordering the blob must not move a Parquet row \
             (positions={positions}, deletes={deletes:?})"
        );

        // And the answers did not change.
        let all_k = (PER_INPUT * 2) as usize + 1;
        let same_hits = |mut want: Vec<(RowId, f32)>, mut got: Vec<(RowId, f32)>, what: &str| {
            assert_eq!(want.len(), got.len(), "{what}: match count");
            want.sort_by_key(|&(d, _)| d);
            got.sort_by_key(|&(d, _)| d);
            for ((dw, sw), (dg, sg)) in want.iter().zip(got.iter()) {
                assert_eq!(dw, dg, "{what}: row {dw} missing or extra");
                assert!(
                    (sw - sg).abs() < 1e-5,
                    "{what} row {dw}: score {sw} vs {sg}"
                );
            }
        };
        for terms in [
            &["t0"][..],
            &["t41"][..],
            &["common"][..],
            &["t0", "t41"][..],
            &["t5", "t45", "t85"][..],
        ] {
            same_hits(
                reindex_fts
                    .search("title", terms, all_k, BoolMode::Or)
                    .await
                    .expect("re-index search"),
                merge_fts
                    .search("title", terms, all_k, BoolMode::Or)
                    .await
                    .expect("merged search"),
                &format!("{terms:?} (positions={positions}, deletes={deletes:?})"),
            );
        }

        // The unranked paths return bare ids rather than scored hits, and
        // callers read them as ascending rows: a row-keyed bitmap is
        // built from them and the exact-match second pass decodes them in
        // order. So they must come back translated *and* still ascending.
        let same_ids = |want: Vec<RowId>, got: Vec<RowId>, what: &str| {
            assert!(
                got.windows(2).all(|w| w[0] < w[1]),
                "{what}: ids must be ascending and unique, got {:?}",
                &got[..got.len().min(8)]
            );
            assert_eq!(want, got, "{what}: id sets differ");
        };
        for tokens in [&["t0"][..], &["common"][..], &["t0", "t41"][..]] {
            same_ids(
                reindex_fts
                    .token_match("title", tokens, BoolMode::And)
                    .await
                    .expect("re-index token_match")
                    .0,
                merge_fts
                    .token_match("title", tokens, BoolMode::And)
                    .await
                    .expect("merged token_match")
                    .0,
                &format!("token_match {tokens:?} (positions={positions}, deletes={deletes:?})"),
            );
        }
        // And through the reader that decodes the rows those ids name:
        // a wrong id here surfaces as a row whose text does not match.
        let exact = reorder_corpus_title(7);
        same_ids(
            reindex_reader
                .exact_match("title", &exact)
                .await
                .expect("re-index exact_match")
                .0,
            merge_reader
                .exact_match("title", &exact)
                .await
                .expect("merged exact_match")
                .0,
            &format!("exact_match (positions={positions}, deletes={deletes:?})"),
        );

        // A phrase reads positions, which are stored per document and so
        // travel with it when the order changes. Nothing else in the
        // blob is as easy to get subtly wrong under a permutation.
        if positions {
            // Through the query path that parses a phrase, so the whole
            // chain is exercised: positions are read per document and
            // must travel with it when the order changes.
            same_hits(
                reindex_reader
                    .bm25_hits_async("title", "\"t0 t1\"", all_k, BoolMode::Or)
                    .await
                    .expect("re-index phrase"),
                merge_reader
                    .bm25_hits_async("title", "\"t0 t1\"", all_k, BoolMode::Or)
                    .await
                    .expect("merged phrase"),
                &format!("phrase (deletes={deletes:?})"),
            );
            // The unranked phrase path, which is a different walk again.
            let phrase = vec![crate::superfile::fts::tokenize::Phrase::adjacent(vec![
                "t0".to_string(),
                "t1".to_string(),
            ])];
            same_ids(
                reindex_fts
                    .atoms_match_ids("title", &[], &phrase, BoolMode::And)
                    .await
                    .expect("re-index atoms")
                    .0,
                merge_fts
                    .atoms_match_ids("title", &[], &phrase, BoolMode::And)
                    .await
                    .expect("merged atoms")
                    .0,
                &format!("atoms_match_ids (deletes={deletes:?})"),
            );
        }
    }

    /// An encode that fails part way through returns its error. The decoder
    /// a step ahead must not keep the merge waiting on a full channel.
    #[test]
    fn a_merge_whose_encode_fails_returns_instead_of_hanging() {
        // More batches per input than the decoder may run ahead.
        const PER_INPUT: u64 = 80_000;
        let opts = BuilderOptions::new(
            schema_with_fts(),
            "doc_id",
            vec![FtsConfig::new("title")],
            vec![],
        );
        let schema = opts.schema.clone();
        let input = |lo, hi| {
            SuperfileReader::open(Bytes::from(reorder_corpus_input(&opts, &schema, lo, hi)))
                .expect("open input")
        };
        let inputs = vec![
            (Arc::new(input(0, PER_INPUT)), tombstones(&[])),
            (Arc::new(input(PER_INPUT, PER_INPUT * 2)), tombstones(&[])),
        ];
        let (done, finished) = std::sync::mpsc::channel();
        thread::spawn(move || {
            // The copy runs wherever `join` places it, so the fault is
            // armed on the one thread a single-worker pool has.
            let pool = ThreadPoolBuilder::new()
                .num_threads(1)
                .build()
                .expect("pool");
            let failed = pool.install(|| {
                ENCODE_FAULT.with(|f| f.set(true));
                SuperfileBuilder::build_from_readers_fts_merge(&inputs).is_err()
            });
            let _ = done.send(failed);
        });
        let failed = finished
            .recv_timeout(Duration::from_secs(60))
            .expect("merge hung after the encode failed");
        assert!(failed, "the encode's error comes back");
    }

    /// Random merges checked by
    /// [`a_merge_in_a_narrow_window_writes_what_a_wide_one_writes`].
    const WINDOW_CASES: u64 = 32;
    /// Most inputs, and most documents per input, in one of those merges.
    const WINDOW_MAX_INPUTS: usize = 4;
    const WINDOW_MAX_DOCS: u32 = 300;
    /// Upper bounds on the narrowed window's batch, in-flight and held
    /// bytes: a few rows of the fixture each, so every merge decodes in
    /// many batches and waits on the bytes in flight.
    const WINDOW_MAX_BATCH_BYTES: u64 = 4_096;
    const WINDOW_MAX_AHEAD_BYTES: u64 = 8_192;
    const WINDOW_MAX_HELD_BYTES: usize = 16_384;
    /// Most fields the narrowed window writes at once: up to the fixture's
    /// three, so a merge goes one, two, or all of them at a time.
    const WINDOW_MAX_PASS_FIELDS: usize = 3;
    /// Row-group sizes the merges are written at: small, so a merge writes
    /// many row groups and an input's rows land in several.
    const WINDOW_ROW_GROUP_ROWS: [usize; 3] = [16, 97, 256];

    /// The merged superfile of `inputs`, written term by term under the
    /// decode window this thread is in with `row_group_size` rows a row
    /// group, from `base` or the first input's options, and its stats.
    fn fts_merge(
        inputs: &[(Arc<SuperfileReader>, Option<Arc<RoaringBitmap>>)],
        base: Option<BuilderOptions>,
        row_group_size: usize,
    ) -> (Vec<u8>, SuperfileStats) {
        let merge_inputs = same_shape_inputs(inputs);
        let mut base =
            base.unwrap_or_else(|| BuilderOptions::new_from_reader(&merge_inputs[0].reader));
        base.row_group_size = row_group_size;
        let mut out = Vec::new();
        let stats = SuperfileBuilder::fts_merge_to(
            &merge_inputs,
            base,
            &mut out,
            PostingMerge::TermByTerm,
            None,
        )
        .expect("merge");
        (out, stats)
    }

    /// Every stable id the sidecar of `reader` resolves, in row order.
    fn sidecar_ids(reader: &SuperfileReader) -> RecordBatch {
        let locals: Vec<u32> = (0..reader.n_docs() as u32).collect();
        reader
            .take_by_local_doc_ids(&locals, &["doc_id"])
            .expect("resolve ids through the sidecar")
    }

    /// The rows of each of `reader`'s row groups.
    fn group_rows(reader: &SuperfileReader) -> Vec<i64> {
        reader
            .parquet_metadata()
            .row_groups()
            .iter()
            .map(|rg| rg.num_rows())
            .collect()
    }

    /// `narrow` and `wide`, two merges of the same inputs, hold the same
    /// rows in the same order, the same stats, the same full-text index and
    /// the same stable ids, in row groups of the same rows.
    fn assert_same_merge(
        (narrow, narrow_stats): (Vec<u8>, SuperfileStats),
        (wide, wide_stats): (Vec<u8>, SuperfileStats),
        label: &str,
    ) -> Option<SuperfileReader> {
        assert_eq!(narrow_stats.n_docs, wide_stats.n_docs, "{label}");
        assert_eq!(narrow_stats.id_min, wide_stats.id_min, "{label}");
        assert_eq!(narrow_stats.id_max, wide_stats.id_max, "{label}");
        assert_eq!(
            narrow_stats.scalar_stats, wide_stats.scalar_stats,
            "{label}"
        );
        if wide_stats.n_docs == 0 {
            assert!(narrow.is_empty() && wide.is_empty(), "{label}");
            return None;
        }
        let narrow = SuperfileReader::open(Bytes::from(narrow)).expect("open narrow");
        let wide = SuperfileReader::open(Bytes::from(wide)).expect("open wide");
        assert_eq!(
            narrow.get_record_batch(None).expect("narrow rows"),
            wide.get_record_batch(None).expect("wide rows"),
            "{label}"
        );
        assert_eq!(group_rows(&narrow), group_rows(&wide), "{label}");
        assert_eq!(
            collect_fts_content(&narrow),
            collect_fts_content(&wide),
            "{label}"
        );
        assert_eq!(sidecar_ids(&narrow), sidecar_ids(&wide), "{label}");
        Some(narrow)
    }

    /// A merge held to a window of a few rows, decoding in many small
    /// batches, waiting on the bytes in flight and writing its row groups a
    /// field or two at a time, writes what a merge under the default window
    /// writes: the same rows in the same order and the same row groups, the
    /// same stats, the same full-text index and the same stable ids; and
    /// the rows a re-index of the same inputs writes. Over random inputs,
    /// deletes, windows and row-group sizes.
    #[test]
    fn a_merge_in_a_narrow_window_writes_what_a_wide_one_writes() {
        for case in 0..WINDOW_CASES {
            let mut rng = StdRng::seed_from_u64(case);
            let n_inputs = rng.random_range(1..=WINDOW_MAX_INPUTS);
            let sizes: Vec<u32> = (0..n_inputs)
                .map(|_| rng.random_range(1..=WINDOW_MAX_DOCS))
                .collect();
            let deletes: Vec<Vec<u32>> = sizes
                .iter()
                .map(|&docs| {
                    let share = rng.random_range(0.0..0.6);
                    (0..docs).filter(|_| rng.random_bool(share)).collect()
                })
                .collect();
            let delete_refs: Vec<&[u32]> = deletes.iter().map(Vec::as_slice).collect();
            let positions = rng.random_bool(0.5);
            let window = DecodeWindow {
                batch_bytes: rng.random_range(1..=WINDOW_MAX_BATCH_BYTES),
                ahead_bytes: rng.random_range(1..=WINDOW_MAX_AHEAD_BYTES),
                held_group_bytes: rng.random_range(1..=WINDOW_MAX_HELD_BYTES),
                pass_fields: rng.random_range(1..=WINDOW_MAX_PASS_FIELDS),
            };
            let group = WINDOW_ROW_GROUP_ROWS[rng.random_range(0..WINDOW_ROW_GROUP_ROWS.len())];
            let inputs = merge_inputs_of_sizes(&sizes, positions, &delete_refs, sorted_merge_docs);
            let label =
                format!("case {case}: sizes {sizes:?}, window {window:?}, groups of {group}");

            let narrow = with_decode_window(window, || fts_merge(&inputs, None, group));
            let wide = fts_merge(&inputs, None, group);
            let Some(narrow) = assert_same_merge(narrow, wide, &label) else {
                continue;
            };
            let (reindex, _) = SuperfileBuilder::build_from_readers(&inputs).expect("re-index");
            let reindex = SuperfileReader::open(Bytes::from(reindex)).expect("open re-index");
            assert_eq!(
                narrow.get_record_batch(None).expect("narrow rows"),
                reindex.get_record_batch(None).expect("re-index rows"),
                "{label}"
            );
            let survivors: i64 = group_rows(&narrow).iter().sum();
            let groups = group_rows(&narrow);
            assert!(
                groups[..groups.len() - 1]
                    .iter()
                    .all(|&rows| rows == group as i64),
                "{label}: every row group but the last is full: {groups:?}"
            );
            assert_eq!(survivors, narrow.n_docs() as i64, "{label}");
        }
    }

    /// Per row group and column chunk of `metadata`: whether the chunk has
    /// a dictionary page, a column index entry and an offset index entry.
    fn page_index_shape(metadata: &ParquetMetaData) -> Vec<Vec<(bool, bool, bool)>> {
        let index = metadata.page_index();
        metadata
            .row_groups()
            .iter()
            .enumerate()
            .map(|(g, group)| {
                (0..group.num_columns())
                    .map(|c| {
                        (
                            group.column(c).dictionary_page_offset().is_some(),
                            index.is_some_and(|index| index.column_index(g, c).is_some()),
                            index.is_some_and(|index| {
                                index
                                    .page_locations(g, c)
                                    .is_some_and(|pages| !pages.is_empty())
                            }),
                        )
                    })
                    .collect()
            })
            .collect()
    }

    /// A merged superfile carries what a query prunes pages by, as a fresh
    /// build of the same rows does: every column chunk keeps its dictionary
    /// page, its column index and its offset index, whether the merge wrote
    /// whole rows or a field at a time.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_merged_superfile_keeps_the_page_index_a_fresh_build_writes() {
        let inputs = merge_inputs_of_sizes(
            &[120, 90, 70],
            false,
            &[&[3, 4], &[], &[0]],
            sorted_merge_docs,
        );
        let group = WINDOW_ROW_GROUP_ROWS[0];
        let (fresh, _) = SuperfileBuilder::build_from_readers(&inputs).expect("re-index");
        let fresh = SuperfileReader::open(Bytes::from(fresh)).expect("open fresh");
        let rows = fts_merge(
            &inputs,
            None,
            fresh.parquet_metadata().row_groups()[0].num_rows() as usize,
        );
        let window = DecodeWindow {
            pass_fields: 1,
            ..DecodeWindow::current()
        };
        let passes = with_decode_window(window, || fts_merge(&inputs, None, group));
        let fresh_shape = page_index_shape(
            &fresh
                .parquet_metadata_with_page_index()
                .await
                .expect("fresh page index"),
        );
        assert!(
            fresh_shape
                .iter()
                .flatten()
                .all(|&(_, column, offset)| column && offset),
            "guard: a fresh build writes a column and offset index for every chunk"
        );
        for (label, (bytes, _)) in [("rows", rows), ("a field at a time", passes)] {
            let merged = SuperfileReader::open(Bytes::from(bytes)).expect("open merged");
            let shape = page_index_shape(
                &merged
                    .parquet_metadata_with_page_index()
                    .await
                    .expect("merged page index"),
            );
            assert!(
                shape
                    .iter()
                    .flatten()
                    .all(|&(_, column, offset)| column && offset),
                "{label}: every chunk keeps its column and offset index"
            );
            let dictionaries = |shape: &[Vec<(bool, bool, bool)>]| -> Vec<bool> {
                shape[0]
                    .iter()
                    .map(|&(dictionary, _, _)| dictionary)
                    .collect()
            };
            assert_eq!(
                dictionaries(&shape),
                dictionaries(&fresh_shape),
                "{label}: the same columns keep their dictionaries"
            );
        }
    }

    /// A merge reads an input's offset index alone, to skip the pages of
    /// rows it does not read; that read is the merge's own and leaves the
    /// input's page index, which a query on the same reader prunes pages
    /// with, whole: the column index and the offset index.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_merges_offset_index_read_leaves_the_query_page_index_whole() {
        let opts = sorted_merge_opts(false);
        let mut small_groups = opts.clone();
        small_groups.row_group_size = WINDOW_ROW_GROUP_ROWS[0];
        let reader = merge_input(&small_groups, 0, &sorted_merge_docs(0, 0, 200));
        assert!(
            reader.parquet_metadata().row_groups().len() > 1,
            "guard: several row groups"
        );
        let merge = reader.arrow_metadata(true).expect("merge metadata");
        assert!(
            merge
                .metadata()
                .page_index()
                .is_some_and(|i| i.has_offset_indexes()),
            "the merge skips by it"
        );
        assert!(
            !merge
                .metadata()
                .page_index()
                .is_some_and(|i| i.has_column_indexes()),
            "the merge reads no column index"
        );
        assert!(
            reader.loaded_parquet_metadata_with_page_index().is_none(),
            "the merge's read is not the reader's"
        );
        let query = reader
            .parquet_metadata_with_page_index()
            .await
            .expect("query page index");
        assert!(
            query.page_index().is_some_and(|i| i.has_column_indexes()),
            "a query still prunes by it"
        );
        assert!(query.page_index().is_some_and(|i| i.has_offset_indexes()));
        assert!(
            page_index_shape(&query)
                .iter()
                .flatten()
                .all(|&(_, column, offset)| column && offset)
        );
    }

    /// An input every row of which is deleted holds no rows of any row
    /// group, wherever it falls among the others: a merge writing its body
    /// a field at a time skips it, as one writing rows does.
    #[test]
    fn a_merge_written_a_field_at_a_time_skips_an_input_with_no_rows_left() {
        let all: Vec<u32> = (0..40).collect();
        let inputs = merge_inputs_of_sizes(
            &[10, 40, 10, 40],
            false,
            &[&[], &all, &[2], &all],
            sorted_merge_docs,
        );
        let window = DecodeWindow {
            pass_fields: 1,
            ..DecodeWindow::current()
        };
        let narrow = with_decode_window(window, || {
            fts_merge(&inputs, None, WINDOW_ROW_GROUP_ROWS[0])
        });
        let wide = fts_merge(&inputs, None, WINDOW_ROW_GROUP_ROWS[0]);
        let merged =
            assert_same_merge(narrow, wide, "an input of no rows mid-group").expect("rows survive");
        assert_eq!(merged.n_docs(), 19);
    }

    /// Matching every full-text column at once gives the column a pair by pair
    /// search finds, whatever has an id and whichever names repeat, in the file
    /// or in the schema: the first one of the file with the same id, or, where
    /// either side has no id, name.
    #[test]
    fn full_text_columns_are_matched_as_pair_by_pair() {
        const CASES: u64 = 400;
        const NAMES: u32 = 5;
        let titled = BuilderOptions::new(
            schema_with_fts(),
            "doc_id",
            vec![FtsConfig::new("title")],
            vec![],
        );
        let file = merge_input(&titled, 0, &sorted_merge_docs(0, 0, 1));
        let fts = file.fts().expect("full-text index");
        let any_column = fts.fts_columns_config().next().expect("a column").clone();
        let mut rng = StdRng::seed_from_u64(0xC01);
        for _ in 0..CASES {
            let name = |n: u32| format!("c{n}");
            let id = |rng: &mut StdRng| rng.random_bool(0.6).then(|| rng.random_range(1..=NAMES));
            // Every name twice, so that some fields repeat one, under
            // another id or none.
            let fields: Vec<Field> = (0..NAMES)
                .chain(0..NAMES)
                .filter_map(|n| {
                    let field = Field::new(name(n), DataType::LargeUtf8, true);
                    match rng.random_range(0..3) {
                        0 => None,
                        1 => Some(field),
                        _ => Some(with_field_id(&field, FieldId(rng.random_range(1..=NAMES)))),
                    }
                })
                .collect();
            let own: Vec<FtsConfig> = (0..NAMES).map(|n| FtsConfig::new(name(n))).collect();
            let mut opts =
                BuilderOptions::new(Arc::new(Schema::new(fields)), "doc_id", own, vec![]);
            if let Some(outside) = id(&mut rng) {
                opts.field_ids_outside_schema
                    .insert(name(rng.random_range(0..NAMES)), FieldId(outside));
            }
            let remote: Vec<ColumnMeta> = (0..rng.random_range(0..8))
                .map(|_| {
                    let mut column = any_column.clone();
                    column.name = name(rng.random_range(0..NAMES));
                    column.field_id = id(&mut rng).map(FieldId);
                    column
                })
                .collect();
            let remote: Vec<&ColumnMeta> = remote.iter().collect();
            let own: Vec<&FtsConfig> = opts.text_columns().collect();
            let pair_by_pair: Vec<Option<usize>> = own
                .iter()
                .map(|own| {
                    remote
                        .iter()
                        .position(|other| opts.same_fts_column(own, other))
                })
                .collect();
            assert_eq!(
                opts.fts_columns_matching(&own, &remote),
                pair_by_pair,
                "{own:?} in {remote:?}"
            );
        }
    }

    /// A merge that re-analyzes its inputs' text, because one was written
    /// before a column's index was added, indexes the same terms under the
    /// same documents when it writes its body a field at a time: the full
    /// text columns' passes index them as they go by.
    #[test]
    fn a_merge_written_a_field_at_a_time_re_analyzes_its_inputs_text_the_same() {
        let schema = schema_with_fts();
        let title_only = BuilderOptions::new(
            Arc::clone(&schema),
            "doc_id",
            vec![FtsConfig::new("title")],
            vec![],
        );
        let both = sorted_merge_opts(false);
        let first = merge_input(&title_only, 0, &sorted_merge_docs(0, 0, 150));
        let second = merge_input(&both, 150, &sorted_merge_docs(1, 150, 200));
        let inputs = vec![
            (first, tombstones(&[3, 7, 40])),
            (second, tombstones(&[0, 199])),
        ];
        let base = BuilderOptions::new_from_reader(&inputs[1].0);
        assert_eq!(
            base.fts_carry_of(&inputs[0].0).expect("carry"),
            FtsCarry::Reanalyze,
            "the first input indexes another column set"
        );
        for pass_fields in 1..=WINDOW_MAX_PASS_FIELDS {
            let window = DecodeWindow {
                pass_fields,
                ..DecodeWindow::current()
            };
            let narrow = with_decode_window(window, || {
                fts_merge(&inputs, Some(base.clone()), WINDOW_ROW_GROUP_ROWS[1])
            });
            let wide = fts_merge(&inputs, Some(base.clone()), WINDOW_ROW_GROUP_ROWS[1]);
            assert_same_merge(narrow, wide, &format!("{pass_fields} fields at a time"));
        }
    }

    /// Integer columns of the value-table merge test.
    const VALUE_TABLE_COLUMNS: usize = 12;
    /// Rows of each of that test's two inputs.
    const VALUE_TABLE_INPUT_ROWS: u32 = 1_200;

    /// `doc_id`, a full-text `title`, and [`VALUE_TABLE_COLUMNS`] integer
    /// columns.
    fn value_table_schema() -> Arc<Schema> {
        let mut fields = vec![
            Field::new("doc_id", DataType::Decimal128(38, 0), false),
            Field::new("title", DataType::LargeUtf8, false),
        ];
        fields.extend(
            (0..VALUE_TABLE_COLUMNS)
                .map(|c| Field::new(format!("n{c:02}"), DataType::Int64, false)),
        );
        Arc::new(Schema::new(fields))
    }

    /// One input of the value-table merge test, ids from `first_id`. Integer
    /// column `c` cycles through `1_000 + 40 * c` values over the ids, so the
    /// merged tables are about 16,000 bytes and up, differ in size, and pass
    /// a superfile's budget together.
    fn value_table_input(opts: &BuilderOptions, first_id: u32) -> Arc<SuperfileReader> {
        let rows = first_id..first_id + VALUE_TABLE_INPUT_ROWS;
        let mut columns: Vec<ArrayRef> = vec![
            Arc::new(decimal128_ids(rows.clone().map(u64::from))),
            Arc::new(LargeStringArray::from_iter_values(
                rows.clone().map(|r| format!("doc {}", r % 17)),
            )),
        ];
        columns.extend((0..VALUE_TABLE_COLUMNS).map(|c| {
            let distinct = 1_000 + 40 * c as i64;
            Arc::new(Int64Array::from_iter_values(
                rows.clone()
                    .map(|r| i64::from(r) % distinct + 10_000 * c as i64),
            )) as ArrayRef
        }));
        let batch = RecordBatch::try_new(opts.schema.clone(), columns).expect("batch");
        let mut b = SuperfileBuilder::new(opts.clone()).expect("new SuperfileBuilder");
        b.add_batch(&batch, &[]).expect("add_batch");
        let bytes = b.finish().expect("finish input");
        Arc::new(SuperfileReader::open(Bytes::from(bytes)).expect("open input"))
    }

    /// A merge that writes its columns in passes, each pass's stats holding
    /// only its own columns' value tables, ends with the value tables a merge
    /// writing every column at once ends with, and the ones a fresh build of
    /// the merged rows counts: the tables past the superfile's budget,
    /// together, carry the sketch of their values instead, whichever way the
    /// columns were written.
    ///
    /// Setup: twelve integer columns of 1,000 to 1,440 distinct values, about
    /// 16 to 23 KB a table, about 235 KB together, past the 128 KB budget;
    /// merged a field at a time, and with too few held bytes for two fields
    /// in one pass.
    #[test]
    fn a_merge_written_in_passes_keeps_the_value_tables_a_fresh_build_keeps() {
        let opts = BuilderOptions::new(
            value_table_schema(),
            "doc_id",
            vec![FtsConfig::new("title")],
            vec![],
        );
        let inputs = vec![
            (value_table_input(&opts, 0), tombstones(&[3, 500])),
            (
                value_table_input(&opts, VALUE_TABLE_INPUT_ROWS),
                tombstones(&[0]),
            ),
        ];
        let group = WINDOW_ROW_GROUP_ROWS[2];
        let a_field_at_a_time = DecodeWindow {
            pass_fields: 1,
            ..DecodeWindow::current()
        };
        let little_held = DecodeWindow {
            held_group_bytes: 1,
            ..DecodeWindow::current()
        };
        for (label, window) in [
            ("a field at a time", a_field_at_a_time),
            ("too few held bytes for two fields", little_held),
        ] {
            let narrow = with_decode_window(window, || fts_merge(&inputs, None, group));
            let wide = fts_merge(&inputs, None, group);
            let wide_stats = wide.1.scalar_stats.clone();
            let merged = assert_same_merge(narrow, wide, label).expect("rows survive");

            // The merged rows as a fresh build counts them, keyed by the field
            // ids the builder stamps by position.
            let rows = merged.get_record_batch(None).expect("merged rows");
            let rows = RecordBatch::try_new(
                stamp_ids_by_position(&rows.schema()),
                rows.columns().to_vec(),
            )
            .expect("stamped rows");
            let fresh = ScalarStatsAgg::from_batches(&rows.schema(), &[&rows]);
            let kept = |stats: &HashMap<FieldId, ScalarStatsAgg>| -> Vec<FieldId> {
                let mut kept: Vec<FieldId> = stats
                    .iter()
                    .filter(|(_, agg)| agg.value_counts.is_some())
                    .map(|(id, _)| *id)
                    .collect();
                kept.sort_unstable();
                kept
            };
            let sketched = fresh
                .values()
                .filter(|agg| agg.value_counts.is_none() && agg.hll.is_some())
                .count();
            assert!(
                sketched > 0 && sketched < VALUE_TABLE_COLUMNS,
                "{label}: guard: the budget keeps some tables and not others, \
                 {sketched} sketched"
            );
            assert_eq!(
                kept(&wide_stats),
                kept(&fresh),
                "{label}: the same tables kept"
            );
            for (id, want) in &fresh {
                let got = wide_stats
                    .get(id)
                    .expect("the merge has the column's stats");
                assert_eq!(
                    got.value_counts, want.value_counts,
                    "{label}: column {id:?}"
                );
                assert_eq!(got.hll, want.hll, "{label}: column {id:?}");
            }
        }
    }

    /// A merge input's rows are read in batches of the rows its footer
    /// says fit the window's batch bytes: a row of long values repeated
    /// often enough to store as a dictionary is counted at what it decodes
    /// to, not the few bits it stores, and a batch is never more than the
    /// reader's default nor fewer than one row.
    #[test]
    fn a_merge_input_is_read_in_batches_sized_by_what_its_rows_decode_to() {
        const VALUE_BYTES: usize = 4_096;
        const ROWS: u32 = 2_000;
        const DISTINCT_VALUES: u32 = 4;
        let opts = sorted_merge_opts(false);
        let docs: Vec<(String, String)> = (0..ROWS)
            .map(|d| {
                let title = format!("{}", d % DISTINCT_VALUES).repeat(VALUE_BYTES);
                (title, "b".to_string())
            })
            .collect();
        let reader = merge_input(&opts, 0, &docs);
        let values = value_bytes_per_row(&reader.parquet_metadata());
        let row_bytes = decoded_row_bytes(&values, &opts.schema, None);
        assert!(
            row_bytes >= VALUE_BYTES as u64,
            "a row decodes to its value, {row_bytes} bytes counted"
        );
        let stored = reader.parquet_metadata().row_groups()[0].compressed_size() as u64;
        assert!(
            stored < u64::from(ROWS) * VALUE_BYTES as u64 / 10,
            "the fixture stores its values small: {stored} bytes"
        );
        let window = |batch_bytes| DecodeWindow {
            batch_bytes,
            ..DecodeWindow::current()
        };
        let rows = window(16 * row_bytes).batch_rows(&values, &opts.schema, None);
        assert!(
            (8..=16).contains(&rows),
            "about sixteen rows a batch: {rows}"
        );
        assert_eq!(window(1).batch_rows(&values, &opts.schema, None), 1);
        assert_eq!(
            window(u64::MAX).batch_rows(&values, &opts.schema, None),
            READ_BATCH_ROWS as usize
        );
        // Read without the title, a row decodes to far less, and a batch
        // holds more of them.
        let body_only: HashSet<&str> = ["doc_id", "body"].into_iter().collect();
        assert!(
            window(16 * row_bytes).batch_rows(&values, &opts.schema, Some(&body_only)) > rows,
            "a batch of fewer columns holds more rows"
        );
    }

    /// The rows of one superfile read back by kept row, some of its columns
    /// at a time, are the rows a whole read less its deleted ones holds:
    /// over row groups, deletes, ranges and columns, the reads seeking into
    /// the row groups that hold the range through the page index.
    #[test]
    fn kept_rows_read_back_what_a_whole_read_holds() {
        const ROWS: u32 = 300;
        const GROUP_ROWS: usize = 37;
        const BATCH_ROWS: usize = 16;
        const CASES: u64 = 12;
        const RANGES: usize = 6;
        let mut opts = sorted_merge_opts(false);
        opts.row_group_size = GROUP_ROWS;
        let reader = merge_input(&opts, 0, &sorted_merge_docs(0, 0, ROWS));
        assert!(reader.parquet_metadata().num_row_groups() > 1);
        let metadata = reader.arrow_metadata(true).expect("indexed metadata");
        assert!(
            metadata
                .metadata()
                .page_index()
                .is_some_and(|i| i.has_offset_indexes()),
            "the page index is loaded"
        );
        for case in 0..CASES {
            let mut rng = StdRng::seed_from_u64(case);
            let share = rng.random_range(0.0..0.7);
            let deleted: RoaringBitmap = (0..ROWS).filter(|_| rng.random_bool(share)).collect();
            let deleted = Arc::new(deleted);
            let kept = KeptRows::new(u64::from(ROWS), Some(&deleted));
            let whole = reader
                .get_record_batch(Some(Arc::clone(&deleted)))
                .expect("whole read");
            assert_eq!(kept.len(), whole.num_rows() as u64);
            for _ in 0..RANGES {
                let len = whole.num_rows();
                let start = rng.random_range(0..len.max(1));
                let end = rng.random_range(start..=len);
                if start == end {
                    continue;
                }
                let read = kept
                    .read(metadata.metadata(), start as u64..end as u64)
                    .expect("kept rows to read");
                for columns in [vec![0], vec![2], vec![0, 1, 2], vec![1, 2]] {
                    let batches: Vec<RecordBatch> = reader
                        .kept_record_batches(&metadata, &read, &columns, BATCH_ROWS)
                        .expect("kept read")
                        .collect::<Result<_, _>>()
                        .expect("decode");
                    let want = whole
                        .slice(start, end - start)
                        .project(&columns)
                        .expect("project");
                    let got = concat_batches(&want.schema(), &batches).expect("concat");
                    assert_eq!(got, want, "case {case}: rows {start}..{end} of {columns:?}");
                }
            }
        }
    }

    /// The decoder takes a batch's bytes before it hands the batch over and
    /// waits while the batches in flight hold the bound, except that one
    /// batch always passes, so a batch larger than the bound is not stuck;
    /// bytes given back let it go on, and closing wakes it to stop.
    #[test]
    fn decoded_bytes_hold_the_decoder_to_the_bound() {
        const LIMIT: u64 = 100;
        let bytes = DecodedBytes::new(LIMIT, None);
        assert!(
            bytes.take(3 * LIMIT),
            "a batch passes when none is in flight"
        );
        thread::scope(|scope| {
            let waiter = scope.spawn(|| bytes.take(1));
            bytes.await_waiter();
            assert!(!waiter.is_finished(), "the next batch waits past the bound");
            bytes.give_back(3 * LIMIT);
            assert!(waiter.join().expect("waiter"), "bytes given back let it on");
        });
        assert!(bytes.take(LIMIT - 1), "within the bound it does not wait");
        thread::scope(|scope| {
            let waiter = scope.spawn(|| bytes.take(LIMIT));
            bytes.await_waiter();
            assert!(!waiter.is_finished(), "past the bound it waits");
            bytes.close();
            assert!(!waiter.join().expect("waiter"), "closing stops it");
        });
        assert!(!bytes.take(0), "nothing is taken once closed");
    }

    /// The bytes in flight are charged as a high-water: giving a batch back
    /// keeps the charge, so the budget does not move down and up (waking
    /// waiting reads) with each batch, and all of it is given back at the end.
    #[test]
    fn decoded_bytes_charge_their_high_water_until_dropped() {
        const LIMIT: u64 = 100;
        let budget = ConnectionMemoryBudget::measured();
        let bytes = DecodedBytes::new(LIMIT, Some(&budget));
        assert!(bytes.take(LIMIT));
        bytes.give_back(LIMIT);
        assert_eq!(
            budget.used(),
            LIMIT as usize,
            "a batch given back stays charged"
        );
        assert!(bytes.take(LIMIT / 2));
        assert_eq!(
            budget.used(),
            LIMIT as usize,
            "a smaller batch charges nothing more"
        );
        drop(bytes);
        assert_eq!(budget.used(), 0, "all of it is given back at the end");
    }

    /// How far over what a run's forward index holds its charge may be.
    const FORWARD_INDEX_CHARGE_MARGIN: usize = 2;
    /// Terms each doc of [`full_slot_docs`] carries, more than a doc keeps.
    const FULL_SLOT_TERMS: u32 = 24;
    /// Words [`full_slot_docs`] draws from, so each is in a few hundred docs.
    const FULL_SLOT_VOCABULARY: u32 = 300;

    /// Docs that each carry more selective terms than a doc keeps, so every one fills its slots.
    fn full_slot_docs(_input: u32, first_id: u32, docs: u32) -> Vec<(String, String)> {
        (first_id..first_id + docs)
            .map(|id| {
                let words: Vec<String> = full_slot_terms(id, FULL_SLOT_TERMS)
                    .map(|term| format!("w{term}"))
                    .collect();
                (words.join(" "), format!("z{id}"))
            })
            .collect()
    }

    /// The first `n` terms of doc `id` in [`full_slot_docs`], as word numbers.
    fn full_slot_terms(id: u32, n: u32) -> impl Iterator<Item = u32> {
        (0..n).map(move |k| (id * 7 + k * 13) % FULL_SLOT_VOCABULARY)
    }

    /// Rows in the charge tests.
    const CHARGED_ROWS: u32 = 500;
    /// Text columns in the maps charge test.
    const CHARGED_COLUMNS: u32 = 2;

    /// The maps a merge places its rows with are charged while held, the order apart and
    /// through the finish, and given back when dropped.
    #[test]
    fn the_maps_a_merge_places_rows_with_are_charged_until_dropped() {
        let n = CHARGED_ROWS as usize;
        let rows_of = vec![vec![None; n]];
        let rows_bytes = rows_of[0].capacity() * size_of::<Option<RowId>>();
        let order = Some((0..CHARGED_ROWS).rev().collect::<Vec<u32>>());
        let budget = ConnectionMemoryBudget::measured();
        let maps = reorder_maps(
            Some(&order),
            CHARGED_ROWS,
            CHARGED_COLUMNS,
            &rows_of,
            Some(&budget),
        );
        assert_eq!(
            maps.new_of_row.as_deref(),
            order.as_deref(),
            "a reversed order is its own inverse"
        );
        let order_bytes = n * size_of::<u32>();
        let maps_bytes = (1 + CHARGED_COLUMNS as usize) * n * size_of::<u32>() + rows_bytes;
        assert_eq!(budget.charged(), order_bytes + maps_bytes);
        drop(maps.held);
        assert_eq!(budget.charged(), order_bytes, "the order outlives the maps");
        drop(maps.order_held);
        assert_eq!(budget.charged(), 0);

        let kept = reorder_maps(None, CHARGED_ROWS, CHARGED_COLUMNS, &rows_of, Some(&budget));
        assert!(kept.new_of_row.is_none() && kept.out_lengths.is_empty());
        assert_eq!(
            budget.charged(),
            rows_bytes,
            "a merge that keeps doc ids holds its rows"
        );
        drop(kept);
        assert_eq!((budget.charged(), budget.used()), (0, 0));
    }

    /// Decoded rows a merge holds are charged while held and given back when dropped.
    #[test]
    fn decoded_rows_are_charged_until_dropped() {
        let schema = Arc::new(Schema::new(vec![Field::new("n", DataType::Int64, false)]));
        let column = Int64Array::from_iter_values(0..i64::from(CHARGED_ROWS));
        let batch = RecordBatch::try_new(schema, vec![Arc::new(column)]).expect("batch");
        let batches = vec![batch.clone(), batch];
        let budget = ConnectionMemoryBudget::measured();
        let held = charge_rows(Some(&budget), &batches);
        let bytes: usize = batches.iter().map(decoded_bytes).sum();
        assert!(bytes > 0);
        assert_eq!(budget.charged(), bytes);
        drop(held);
        assert_eq!((budget.charged(), budget.used()), (0, 0));
    }

    /// A run's forward index is estimated before it is built within 2x of what the built index
    /// holds, either way, and charged the estimate, then at least what it holds.
    #[test]
    fn a_forward_index_estimate_covers_what_the_index_holds() {
        /// Docs in the run.
        const RUN: u32 = 2_600;
        /// What the run holds besides its forward index.
        const RUN_HELD: usize = 1_000;
        let terms: Vec<Vec<u32>> = (0..RUN)
            .map(|id| full_slot_terms(id, REORDER_TERMS_PER_DOC as u32).collect())
            .collect();
        let docs: Vec<&[u32]> = terms.iter().map(Vec::as_slice).collect();
        let held = ForwardIndex::from_docs(&docs).bytes_with_renumbering();
        let estimate = forward_index_estimate(&docs);
        assert!(
            estimate <= FORWARD_INDEX_CHARGE_MARGIN * held
                && held <= FORWARD_INDEX_CHARGE_MARGIN * estimate,
            "forward index estimated {estimate} for {held} held"
        );
        let budget = ConnectionMemoryBudget::measured();
        let mut charge = Charge::on(Some(&budget));
        charged_forward_index(&docs, RUN_HELD, &mut charge);
        assert_eq!(
            budget.charged(),
            RUN_HELD + estimate.max(held),
            "charged the estimate, then at least what the index holds"
        );
        drop(charge);
        assert_eq!(budget.charged(), 0);
    }

    /// A reordering merge's peak charge covers at least what its order and per-row maps take,
    /// or, where every doc fills its slots, a run's slots and forward index together, and it
    /// gives everything back.
    #[test]
    fn a_reordering_merge_peaks_at_least_at_what_it_holds_and_gives_it_back() {
        /// A doc's entry in the order: one `u32`.
        const ORDER_BYTES_PER_DOC: usize = size_of::<u32>();
        /// A doc's entries in the maps: its inverse and one column's doc
        /// length, a `u32` each, and its row.
        const MAPS_BYTES_PER_DOC: usize = 2 * size_of::<u32>() + size_of::<Option<RowId>>();
        /// A full doc's slots and its copy in the forward index, a `u32` per kept term each.
        const FORWARD_BYTES_PER_DOC: usize = 2 * REORDER_TERMS_PER_DOC * size_of::<u32>();
        for (make, bytes_per_doc) in [
            (
                sorted_merge_docs as fn(u32, u32, u32) -> Vec<(String, String)>,
                ORDER_BYTES_PER_DOC + MAPS_BYTES_PER_DOC,
            ),
            (full_slot_docs, FORWARD_BYTES_PER_DOC),
        ] {
            let sizes = [2_600, 2_600];
            let docs: usize = sizes.iter().map(|&n| n as usize).sum();
            assert!(docs > REORDER_MIN_DOCS, "premise: the merge reorders");
            let inputs = same_shape_inputs(&merge_inputs_of_sizes(&sizes, false, &[], make));
            let budget = ConnectionMemoryBudget::measured();
            let opts = BuilderOptions::new_from_reader(&inputs[0].reader)
                .with_merge_budget(Arc::clone(&budget));
            let mut merged = Vec::new();
            SuperfileBuilder::fts_merge_to(
                &inputs,
                opts,
                &mut merged,
                PostingMerge::TermByTerm,
                None,
            )
            .expect("merge");
            assert!(
                SuperfileReader::open(Bytes::from(merged))
                    .expect("open")
                    .fts()
                    .expect("fts")
                    .has_doc_map(),
                "premise: the merge chose its own order"
            );
            let peak = budget.peak();
            assert!(peak >= docs * bytes_per_doc, "peak charge {peak}");
            assert_eq!(budget.used(), 0, "and given back");
        }
    }

    #[tokio::test]
    async fn a_large_fts_merge_reorders_the_blob_and_leaves_the_rows_alone() {
        assert_large_fts_merge_reorders(false, &[]).await;
    }

    /// Positions travel with their document when the order changes.
    #[tokio::test]
    async fn a_reordered_merge_keeps_phrases_intact() {
        assert_large_fts_merge_reorders(true, &[]).await;
    }

    /// Tombstones and reordering compose: the survivors are renumbered
    /// once, and both the order and the carry read that same numbering.
    #[tokio::test]
    async fn a_reordered_merge_drops_tombstoned_rows() {
        let a: Vec<u32> = (0..600).map(|i| i * 4).collect();
        let b: Vec<u32> = (0..300).map(|i| i * 7 + 1).collect();
        assert_large_fts_merge_reorders(false, &[&a, &b]).await;
        assert_large_fts_merge_reorders(true, &[&a, &b]).await;
    }

    /// A merge too small to be worth regrouping keeps arrival order, and
    /// the blob it writes carries no map at all.
    #[tokio::test]
    async fn a_small_fts_merge_keeps_arrival_order() {
        let opts = BuilderOptions::new(
            schema_with_fts(),
            "doc_id",
            vec![FtsConfig::new("title")],
            vec![],
        );
        let schema = opts.schema.clone();
        let build = |lo: u64, hi: u64| -> Vec<u8> {
            let mut b = SuperfileBuilder::new(opts.clone()).expect("new SuperfileBuilder");
            let ids: Vec<u64> = (lo..hi).collect();
            let titles: Vec<String> = ids.iter().map(|i| format!("t{} common", i % 30)).collect();
            let bodies: Vec<String> = ids.iter().map(|i| format!("body {i}")).collect();
            let batch = RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(decimal128_ids(ids)),
                    Arc::new(LargeStringArray::from(titles)),
                    Arc::new(LargeStringArray::from(bodies)),
                ],
            )
            .expect("build RecordBatch");
            b.add_batch(&batch, &[]).expect("add_batch");
            b.finish().expect("finish builder")
        };
        let r1 = SuperfileReader::open(Bytes::from(build(0, 100))).expect("open 1");
        let r2 = SuperfileReader::open(Bytes::from(build(100, 200))).expect("open 2");
        let (bytes, _) = SuperfileBuilder::build_from_readers_fts_merge(&[
            (Arc::new(r1), None),
            (Arc::new(r2), None),
        ])
        .expect("merge");
        let reader = SuperfileReader::open(Bytes::from(bytes)).expect("open merged");
        assert!(
            !reader.fts().expect("fts").has_doc_map(),
            "a merge below the threshold writes no map"
        );
    }

    /// The composition both merge paths depend on: a remap the caller built
    /// against the input's ROWS, re-keyed by the doc ids that input's
    /// postings and lengths actually arrive under.
    ///
    /// Tombstones, the `_id` column and the scalar batch are all keyed by
    /// the row, so every caller numbers its output that way. Postings and
    /// doc lengths are keyed by the blob's own doc id. Through `V7` those
    /// are the same number and this is a copy; on an input that stores
    /// its documents in an order of its own they are not, and indexing a
    /// row-keyed array with a blob id files a posting under a different
    /// document. The failure is silent: every id involved is in range.
    #[test]
    fn remap_by_blob_id_rekeys_a_row_remap_by_the_inputs_own_doc_ids() {
        use crate::superfile::fts::{builder::FtsBuilder, reader::FtsReader};

        const JSON: &str = r#"[{"name":"body","tokenizer":"standard","k1":1.2,"b":0.75}]"#;
        /// `map[blob doc id] = row`, a permutation that moves every
        /// document.
        const MAP: [u32; 8] = [3, 1, 7, 0, 5, 2, 6, 4];

        let reader_over = |doc_map: Option<Vec<u32>>| {
            let mut b = FtsBuilder::new();
            b.register_column("body".into(), false).expect("register");
            for id in 0..MAP.len() as u32 {
                b.add_doc(0, id, "alpha").expect("add doc");
            }
            b.doc_map = doc_map;
            FtsReader::open(Bytes::from(b.finish().expect("finish")), JSON).expect("open")
        };

        // Where each input ROW is going: row 2 is dropped, the rest take
        // consecutive output positions.
        let remap_by_row: Vec<Option<FtsDocId>> = (0..MAP.len() as u32)
            .map(|row| match row {
                2 => None,
                r => Some(FtsDocId::new(r * 10)),
            })
            .collect();

        let mapped = reader_over(Some(MAP.to_vec()));
        assert!(mapped.has_doc_map());
        let by_blob = remap_by_blob_id(&mapped, &remap_by_row).expect("remap");
        assert_eq!(by_blob.len(), MAP.len());
        for (blob_id, &row) in MAP.iter().enumerate() {
            assert_eq!(
                by_blob[blob_id], remap_by_row[row as usize],
                "blob doc id {blob_id} carries row {row}, so it goes where that row goes"
            );
        }
        assert_eq!(
            by_blob.iter().filter(|o| o.is_none()).count(),
            1,
            "exactly the dropped row is dropped, wherever the blob stored it"
        );
        assert_ne!(
            by_blob, remap_by_row,
            "a reordered input must not come back unchanged"
        );

        // An input that kept arrival order asks nothing of the map.
        let plain = reader_over(None);
        assert!(!plain.has_doc_map());
        assert_eq!(
            remap_by_blob_id(&plain, &remap_by_row).expect("remap"),
            remap_by_row
        );
    }

    #[test]
    fn survivor_rows_numbers_the_survivors_densely_from_the_base() {
        let (rows, kept) = survivor_rows(6, None, 10);
        assert_eq!(kept, 6);
        assert_eq!(rows, (10..16).map(RowId::new).map(Some).collect::<Vec<_>>());

        let deleted: RoaringBitmap = [1u32, 4].into_iter().collect();
        let (rows, kept) = survivor_rows(6, Some(&deleted), 10);
        assert_eq!(kept, 4, "two of six dropped");
        assert_eq!(
            rows,
            vec![
                Some(RowId::new(10)),
                None,
                Some(RowId::new(11)),
                Some(RowId::new(12)),
                None,
                Some(RowId::new(13))
            ],
            "survivors take consecutive rows and the gaps close"
        );

        let (rows, kept) = survivor_rows(0, None, 7);
        assert_eq!((rows.len(), kept), (0, 0));
    }

    /// Rows the slot-count test fills.
    const PICK_TEST_ROWS: usize = 200;
    /// Terms offered to each row: several times its slots, so most offers
    /// meet a full row.
    const PICK_TEST_OFFERS: usize = 120;
    /// Document counts the test draws from: few enough that ties are common,
    /// since a tie is where which slot counts as the worst decides the outcome.
    const PICK_TEST_DFS: u32 = 12;

    /// Keeping each slot's document count beside it picks the same terms,
    /// into the same slots, as looking every slot's term up in the count
    /// table does, ties included.
    #[test]
    fn a_row_keeps_the_terms_the_count_table_would_pick() {
        let mut rng = StdRng::seed_from_u64(7);
        let n_terms = 4 * PICK_TEST_OFFERS as u32;
        let df: Vec<u32> = (0..n_terms)
            .map(|_| rng.random_range(2..2 + PICK_TEST_DFS))
            .collect();
        for _ in 0..PICK_TEST_ROWS {
            let offers: Vec<u32> = (0..PICK_TEST_OFFERS)
                .map(|_| rng.random_range(0..n_terms))
                .collect();

            let mut slots = [0u32; REORDER_TERMS_PER_DOC];
            let mut slot_dfs = [0u32; REORDER_TERMS_PER_DOC];
            let mut pick = RowPick::default();
            for &t in &offers {
                pick.offer(&mut slots, &mut slot_dfs, t, df[t as usize]);
            }

            // The row as it was kept before the counts sat beside the slots.
            let mut want = [0u32; REORDER_TERMS_PER_DOC];
            let (mut filled, mut worst, mut worst_df) = (0usize, 0usize, 0u32);
            for &t in &offers {
                let term_df = df[t as usize];
                if filled < want.len() {
                    want[filled] = t;
                    if filled == 0 || term_df > worst_df {
                        (worst, worst_df) = (filled, term_df);
                    }
                    filled += 1;
                    continue;
                }
                if term_df >= worst_df {
                    continue;
                }
                want[worst] = t;
                (worst, worst_df) = (0, df[want[0] as usize]);
                for (i, &w) in want.iter().enumerate().skip(1) {
                    if df[w as usize] > worst_df {
                        (worst, worst_df) = (i, df[w as usize]);
                    }
                }
            }
            assert_eq!(slots, want);
            assert_eq!(
                (pick.filled as usize, pick.worst as usize, pick.worst_df),
                (filled, worst, worst_df)
            );
        }
    }

    #[test]
    fn a_term_buckets_the_same_way_every_time_and_stays_in_range() {
        let limit = 1u32 << REORDER_TERM_BUCKET_BITS;
        for t in [
            &b""[..],
            b"a",
            b"the",
            b"observatory",
            b"a much longer term than any tokenizer would produce",
        ] {
            assert_eq!(term_bucket(t), term_bucket(t), "stable for {t:?}");
            assert!(term_bucket(t) < limit, "in range for {t:?}");
        }
        // Different terms should mostly differ; a handful of collisions
        // in the id space is expected and harmless, a constant is not.
        let ids: std::collections::HashSet<u32> = (0..5_000u32)
            .map(|i| term_bucket(format!("term{i}").as_bytes()))
            .collect();
        assert!(ids.len() > 4_900, "hash collapsed: {} distinct", ids.len());
    }

    #[test]
    fn fts_merge_matches_reindex_non_positional() {
        assert_fts_merge_matches_reindex(false, &[]);
    }

    #[test]
    fn fts_merge_matches_reindex_positional() {
        assert_fts_merge_matches_reindex(true, &[]);
    }

    #[test]
    fn fts_merge_matches_reindex_with_deletes() {
        // Drop row 1 of input 0 and row 0 of input 1; the surviving doc-id space
        // must stay dense and aligned across the FTS blob and the Parquet body.
        assert_fts_merge_matches_reindex(false, &[&[1], &[0]]);
    }

    #[test]
    fn fts_merge_matches_reindex_positional_with_deletes() {
        assert_fts_merge_matches_reindex(true, &[&[0], &[1]]);
    }

    // --- sorted (term-by-term) FTS merge vs the accumulator path ---------

    /// Docs in each sorted-merge test input. The fully tombstoned case
    /// reuses these sizes.
    const SORTED_MERGE_INPUT_DOCS: [u32; 4] = [300, 50, 200, 300];
    /// Doc-unique tokens per doc: enough that every input's `title` spans at
    /// least two term chunks (the 50-doc input has 4,515 terms), so chunk
    /// refills are exercised on every input.
    const SORTED_MERGE_UNIQUE_TOKENS: u32 = 90;
    /// Every `n`th doc of an edge-case input is tombstoned.
    const EDGE_DELETE_STEP: usize = 7;

    /// Build one sorted-merge input's `(title, body)` docs. Covers every
    /// posting form: `common` sits in every doc (long lists), `w*` / `b*` in
    /// some (short lists), `u*` in one doc (inline), `only{input}` in one
    /// input, and `gone` only in doc 5 of input 0 (so tombstoning that doc
    /// removes the term).
    fn sorted_merge_docs(input: u32, first_id: u32, docs: u32) -> Vec<(String, String)> {
        (0..docs)
            .map(|d| {
                let id = first_id + d;
                let mut title = format!("common common w{} w{} only{input}", d % 7, d % 13);
                for k in 0..SORTED_MERGE_UNIQUE_TOKENS {
                    title.push_str(&format!(" u{id}x{k}"));
                }
                if input == 0 && d == 5 {
                    title.push_str(" gone");
                }
                (title, format!("b{} b{} z{id}", d % 5, d % 3))
            })
            .collect()
    }

    /// Positional (or not) `title` plus a non-positional `body`.
    fn sorted_merge_opts(positions: bool) -> BuilderOptions {
        BuilderOptions::new(
            schema_with_fts(),
            "doc_id",
            vec![
                FtsConfig::new("title").positions(positions),
                FtsConfig::new("body"),
            ],
            vec![],
        )
    }

    /// Size of one `payload` value in the large-string merge test.
    const LARGE_VALUE_BYTES: usize = 1 << 20;
    /// Rows in that test's input: just over 2 GiB of `payload`, past what
    /// one `Utf8` array's 32-bit offsets can address.
    const LARGE_INPUT_ROWS: usize = 2_100;
    /// Rows handed to the builder per `add_batch`, to keep the build small.
    const LARGE_ADD_ROWS: usize = 64;

    /// `(doc_id, title, payload)`: a small FTS `title` beside a `Utf8`
    /// `payload` too large for one array once the whole input is read.
    fn large_payload_schema() -> Arc<Schema> {
        Arc::new(Schema::new(vec![
            Field::new("doc_id", DataType::Decimal128(38, 0), false),
            Field::new("title", DataType::LargeUtf8, false),
            Field::new("payload", DataType::Utf8, false),
        ]))
    }

    /// A superfile of [`LARGE_INPUT_ROWS`] rows under `opts`, ids from 0,
    /// each `payload` [`LARGE_VALUE_BYTES`] of one repeated byte, so the
    /// file is small on disk but decodes past 2 GiB. `packed` cells, when
    /// given, replace the vector index the rows would build.
    fn large_payload_input(
        opts: BuilderOptions,
        packed: Option<Vec<(u32, MergedIvfSubsection)>>,
    ) -> Arc<SuperfileReader> {
        const _: () = assert!(LARGE_VALUE_BYTES * LARGE_INPUT_ROWS > i32::MAX as usize);
        let schema = opts.schema.clone();
        let dim = opts.vector_columns.first().map(|c| c.dim);
        let value = "a".repeat(LARGE_VALUE_BYTES);
        let mut b = SuperfileBuilder::new(opts).expect("new SuperfileBuilder");
        for start in (0..LARGE_INPUT_ROWS).step_by(LARGE_ADD_ROWS) {
            let n = LARGE_ADD_ROWS.min(LARGE_INPUT_ROWS - start);
            let batch = RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(decimal128_ids((start..start + n).map(|i| i as u64))),
                    Arc::new(LargeStringArray::from(vec!["word"; n])),
                    Arc::new(StringArray::from(vec![value.as_str(); n])),
                ],
            )
            .expect("build RecordBatch");
            match dim {
                // One-hot vectors, so the IVF trains on distinct points.
                Some(dim) => {
                    let mut flat = vec![0.0f32; n * dim];
                    for i in 0..n {
                        flat[i * dim + (start + i) % dim] = 1.0;
                    }
                    b.add_batch(&batch, &[flat.as_slice()])
                }
                None => b.add_batch(&batch, &[]),
            }
            .expect("add_batch");
        }
        if let Some(packed) = packed {
            b.set_prebuilt_multi_cell_ivfs(packed).expect("pack");
        }
        let bytes = b.finish().expect("finish input");
        Arc::new(SuperfileReader::open(Bytes::from(bytes)).expect("open input"))
    }

    /// The merge kept every row of a [`large_payload_input`], and every
    /// `payload` byte. Read batch by batch: the whole column does not fit
    /// one array.
    fn assert_large_payload_merged(merged: Vec<u8>, stats: SuperfileStats) {
        assert_eq!(stats.n_docs, LARGE_INPUT_ROWS as u64);
        let merged = SuperfileReader::open(Bytes::from(merged)).expect("open merged");
        let (mut rows, mut payload_bytes) = (0, 0);
        for batch in merged.record_batches_of(None, None).expect("read merged") {
            let batch = batch.expect("merged batch");
            let payload = batch
                .column_by_name("payload")
                .expect("payload column")
                .as_any()
                .downcast_ref::<StringArray>()
                .expect("payload is Utf8");
            rows += batch.num_rows();
            payload_bytes += payload.iter().map(|v| v.map_or(0, str::len)).sum::<usize>();
        }
        assert_eq!(rows, LARGE_INPUT_ROWS, "every input row survives the merge");
        assert_eq!(payload_bytes, LARGE_INPUT_ROWS * LARGE_VALUE_BYTES);
    }

    /// A merge input whose `Utf8` column decodes to more than 2 GiB must
    /// still merge: no step may join the input's column into one array.
    #[test]
    #[ignore = "allocates over 4 GiB; run with --release --ignored"]
    fn fts_merge_reads_input_with_string_column_over_2_gib() {
        let opts = BuilderOptions::new(
            large_payload_schema(),
            "doc_id",
            vec![FtsConfig::new("title")],
            vec![],
        );
        let input = large_payload_input(opts, None);
        let (merged, stats) = SuperfileBuilder::build_from_readers_fts_merge(&[(input, None)])
            .expect("merge an input whose string column passes 2 GiB");
        assert_large_payload_merged(merged, stats);
    }

    /// The sq8 IVF merge over the same input.
    #[test]
    #[ignore = "allocates over 4 GiB; run with --release --ignored"]
    fn sq8_merge_reads_input_with_string_column_over_2_gib() {
        let opts = BuilderOptions::new(
            large_payload_schema(),
            "doc_id",
            vec![FtsConfig::new("title")],
            vec![default_vector_config("emb", 7).with_rerank_codec(RerankCodec::Sq8Residual)],
        );
        let input = large_payload_input(opts, None);
        let (merged, stats) = SuperfileBuilder::build_from_sq8_ivf_readers(&[(input, None)])
            .expect("merge an input whose string column passes 2 GiB");
        assert_large_payload_merged(merged, stats);
    }

    /// The multi-cell merge over the same input, which also reorders the
    /// rows by stable id across batches.
    #[test]
    #[ignore = "allocates over 4 GiB; run with --release --ignored"]
    fn multi_cell_merge_reads_input_with_string_column_over_2_gib() {
        const DIM: usize = 16;
        /// Fine clusters in the one packed cell.
        const N_CENT: usize = 2;
        let vec_cfg = VectorConfig {
            column: "emb".into(),
            dim: DIM,
            rot_seed: 1,
            metric: Metric::L2Sq,
            rerank_codec: RerankCodec::Sq8Residual,
            provided_centroids: None,
        };
        // One cell holding every row, stable ids 0.. to match the scalar ids.
        let rows = sq8_cell_rows(0, 0, LARGE_INPUT_ROWS, RerankCodec::Sq8Residual, DIM);
        let cell = build_merged_subsection_from_materialized(vec_cfg.clone(), N_CENT, rows)
            .expect("cell subsection");
        let opts = BuilderOptions::new(
            large_payload_schema(),
            "doc_id",
            vec![FtsConfig::new("title")],
            vec![vec_cfg],
        )
        .with_vector_layout(VectorLayout::MultiCellIvf);
        let input = large_payload_input(opts, Some(vec![(0, cell)]));
        let (merged, stats) =
            SuperfileBuilder::build_from_multi_cell_sq8_ivf_readers(&[(input, None)], &[])
                .expect("merge an input whose string column passes 2 GiB");
        assert_large_payload_merged(merged, stats);
    }

    /// A merge reads its input in batches, so one batch can hold only nulls
    /// in a column that has values elsewhere. The merged stats must still
    /// carry that column's exact value counts.
    #[test]
    fn merge_keeps_value_counts_when_a_batch_is_all_null() {
        /// Rows in the input: about three read batches.
        const ROWS: usize = 3_000;
        /// Leading rows with a null `category`: the whole first batch.
        const NULL_ROWS: usize = 1_500;
        const _: () = assert!(NULL_ROWS > 1024);
        let schema = Arc::new(Schema::new(vec![
            Field::new("doc_id", DataType::Decimal128(38, 0), false),
            Field::new("title", DataType::LargeUtf8, false),
            Field::new("category", DataType::Utf8, true),
        ]));
        let opts = BuilderOptions::new(
            schema.clone(),
            "doc_id",
            vec![FtsConfig::new("title")],
            vec![],
        );
        let category = opts
            .field_id_of_column("category")
            .expect("category field id");
        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(decimal128_ids((0..ROWS).map(|i| i as u64))),
                Arc::new(LargeStringArray::from(vec!["word"; ROWS])),
                Arc::new(StringArray::from_iter((0..ROWS).map(|i| {
                    (i >= NULL_ROWS).then_some(if i % 2 == 0 { "a" } else { "b" })
                }))),
            ],
        )
        .expect("build RecordBatch");
        let mut b = SuperfileBuilder::new(opts).expect("new SuperfileBuilder");
        b.add_batch(&batch, &[]).expect("add_batch");
        let input = Arc::new(
            SuperfileReader::open(Bytes::from(b.finish().expect("finish input")))
                .expect("open input"),
        );

        let (_, stats) =
            SuperfileBuilder::build_from_readers_fts_merge(&[(input, None)]).expect("merge");
        let agg = stats.scalar_stats.get(&category).expect("category stats");
        assert_eq!(agg.null_count, Some(NULL_ROWS as u64));
        let counts: Vec<u64> = agg
            .value_counts
            .as_ref()
            .expect("exact value counts survive the all-null batch")
            .entries()
            .iter()
            .map(|(_, count)| *count)
            .collect();
        let half = ((ROWS - NULL_ROWS) / 2) as u64;
        assert_eq!(counts, vec![half, half]);
    }

    /// The fallback merge, which re-encodes the vectors, over the same
    /// input: Fp32 vectors cannot be merged as IVF, so compaction takes it.
    #[test]
    #[ignore = "allocates over 4 GiB; run with --release --ignored"]
    fn fallback_merge_reads_input_with_string_column_over_2_gib() {
        let opts = BuilderOptions::new(
            large_payload_schema(),
            "doc_id",
            vec![FtsConfig::new("title")],
            vec![default_vector_config("emb", 7)],
        );
        let input = large_payload_input(opts, None);
        let want = input
            .vec()
            .expect("vector reader")
            .get_vectors_for_merge("emb")
            .expect("input vectors");
        let (merged, stats) = SuperfileBuilder::build_from_readers(&[(input, None)])
            .expect("merge an input whose string column passes 2 GiB");
        let got = SuperfileReader::open(Bytes::from(merged.clone()))
            .expect("open merged")
            .vec()
            .expect("vector reader")
            .get_vectors_for_merge("emb")
            .expect("merged vectors");
        assert_eq!(got, want, "every row keeps its own vector across batches");
        assert_large_payload_merged(merged, stats);
    }

    /// Reindex's re-analysis shapes only the full-text columns: a sparse
    /// body's other columns are never materialized, and a full-text column
    /// it lacks is null (or an error when it may not be null).
    #[test]
    fn reanalyze_shapes_only_the_full_text_columns() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("doc_id", DataType::Decimal128(38, 0), false),
            Field::new("title", DataType::LargeUtf8, true),
            Field::new("notes", DataType::LargeUtf8, true),
            Field::new("body", DataType::LargeUtf8, false),
        ]));
        let batch = RecordBatch::try_new(
            Arc::new(Schema::new(vec![Field::new(
                "title",
                DataType::LargeUtf8,
                true,
            )])),
            vec![Arc::new(LargeStringArray::from(vec![Some("hello"), None]))],
        )
        .expect("batch");

        // title at 1, notes at 2; the third full-text column has no index
        // in the builder's schema (it is unstored, its postings carried).
        let (shaped, idxs) =
            shaped_fts_columns(&batch, &schema, &[Some(1), Some(2), None]).expect("shape");
        assert_eq!(idxs, vec![Some(0), Some(1), None]);
        assert_eq!(shaped.num_rows(), 2);
        assert_eq!(shaped.num_columns(), 2, "only the full-text columns");
        assert_eq!(shaped.schema().field(0).name(), "title");
        assert_eq!(shaped.schema().field(1).name(), "notes");
        assert_eq!(
            shaped.column(1).null_count(),
            2,
            "a missing nullable is null"
        );
        assert!(
            shaped.schema().field_with_name("doc_id").is_err(),
            "a column no full-text index reads is not materialized"
        );

        // A full-text column that may not be null cannot be absent.
        assert!(matches!(
            shaped_fts_columns(&batch, &schema, &[Some(3)]),
            Err(BuildError::BatchReadError)
        ));
    }

    /// Rows of each input that leaves its `notes` column out.
    const OMITTING_ROWS: u64 = 40;

    /// A superfile over `doc_id`, `title` and `notes`, both full-text and
    /// stored, ids from `first_id`, that sets `title` in every row and
    /// leaves `notes`, null in every row, out of its body.
    fn omitting_input(first_id: u64) -> Arc<SuperfileReader> {
        notes_input(first_id, true)
    }

    /// [`omitting_input`]'s rows, the body leaving `notes` out
    /// (`leaves_out`) or storing it null in every row, the shape a file
    /// written before full-text columns were left out has.
    fn notes_input(first_id: u64, leaves_out: bool) -> Arc<SuperfileReader> {
        let ids = || decimal128_ids(first_id..first_id + OMITTING_ROWS);
        let schema = Arc::new(Schema::new(vec![
            Field::new("doc_id", ids().data_type().clone(), false),
            Field::new("title", DataType::LargeUtf8, true),
            Field::new("notes", DataType::LargeUtf8, true),
        ]));
        let opts = BuilderOptions::new(
            schema,
            "doc_id",
            vec![FtsConfig::new("title"), FtsConfig::new("notes")],
            vec![],
        );
        let opts = match leaves_out {
            true => opts.storing_only(&HashSet::from(["title".to_string()])),
            false => opts,
        };
        let rows = OMITTING_ROWS as usize;
        let titles: Vec<String> = (0..rows).map(|r| format!("hello t{}", r % 7)).collect();
        let batch = RecordBatch::try_new(
            opts.schema.clone(),
            vec![
                Arc::new(ids()),
                Arc::new(LargeStringArray::from_iter_values(titles)),
                Arc::new(LargeStringArray::from(vec![None::<&str>; rows])),
            ],
        )
        .expect("batch");
        let mut b = SuperfileBuilder::new(opts).expect("new SuperfileBuilder");
        b.add_batch(&batch, &[]).expect("add_batch");
        Arc::new(SuperfileReader::open(Bytes::from(b.finish().expect("finish"))).expect("open"))
    }

    /// What a merge input may hold values in, with and without an adapter: a column its file
    /// sets counts; one the file stores null in every row, leaves out, or never had does not.
    /// Renamed, a column is judged by what its file stores under the old name and answers to the
    /// new one.
    #[test]
    fn an_input_holds_values_only_in_the_columns_its_file_sets() {
        let out = Schema::new(vec![
            Field::new("title", DataType::LargeUtf8, true),
            Field::new("notes", DataType::LargeUtf8, true),
            Field::new("late", DataType::Int64, true),
        ]);
        let table = TableSchema::from_user_schema(&out);
        let rename = |from: &str, to: &str| SchemaChange::RenameColumn {
            id: table.id_of(from).expect("a table column"),
            to: to.to_string(),
        };
        let renamed = table
            .apply(&[rename("title", "headline"), rename("notes", "remark")])
            .expect("rename");
        let renamed_out = Schema::new(vec![
            Field::new("headline", DataType::LargeUtf8, true),
            Field::new("remark", DataType::LargeUtf8, true),
            Field::new("late", DataType::Int64, true),
        ]);
        for leaves_out in [false, true] {
            let reader = notes_input(0, leaves_out);
            let physical = PhysicalSchema::of_stored_schema(reader.schema());
            let adapted = |table: &TableSchema| {
                let mut input = MergeInput::same_shape(Arc::clone(&reader), None);
                input.adapter = Some(FileSchemaMap::new(table, "doc_id", &physical));
                input
            };
            let plain = MergeInput::same_shape(Arc::clone(&reader), None);
            for (input, out, holds, how) in [
                (plain, &out, "title", "as is"),
                (adapted(&table), &out, "title", "adapted"),
                (adapted(&renamed), &renamed_out, "headline", "renamed"),
            ] {
                assert_eq!(
                    input.populated_columns(out),
                    HashSet::from([holds.to_string()]),
                    "{how}, notes left out: {leaves_out}"
                );
            }
        }
    }

    /// Whether the flat column `name` is null in every row by a scan per row group: each group's
    /// first chunk named `name` records a null count equal to the group's rows. The reference
    /// [`NullThroughout`] is checked against.
    fn column_null_throughout(metadata: &ParquetMetaData, name: &str) -> bool {
        metadata.row_groups().iter().all(|rg| {
            rg.columns()
                .iter()
                .find(|chunk| {
                    let parts = chunk.column_path().parts();
                    parts.len() == 1 && parts[0] == name
                })
                .and_then(|chunk| chunk.statistics())
                .and_then(|stats| stats.null_count_opt())
                .is_some_and(|nulls| i64::try_from(nulls).is_ok_and(|n| n == rg.num_rows()))
        })
    }

    /// Rows in each row group of a hand-built footer.
    const FOOTER_GROUP_ROWS: i64 = 10;

    /// Most row groups the [`NullThroughout`] tests build a footer with.
    const MOST_FOOTER_GROUPS: u32 = 3;

    /// What one row group's chunk of a column records.
    #[derive(Clone, Copy, Debug, PartialEq)]
    enum Recorded {
        NullInEveryRow,
        SetInSomeRow,
        NoNullCount,
        NoStatistics,
    }

    /// Every [`Recorded`].
    const RECORDED: [Recorded; 4] = [
        Recorded::NullInEveryRow,
        Recorded::SetInSomeRow,
        Recorded::NoNullCount,
        Recorded::NoStatistics,
    ];

    /// A footer over the int64 leaves `names` (a name may repeat), where `groups[g][c]` is what
    /// leaf `c`'s chunk records in row group `g`.
    fn null_count_footer(names: &[String], groups: &[Vec<Recorded>]) -> ParquetMetaData {
        let leaves: String = names
            .iter()
            .map(|name| format!("optional int64 {name}; "))
            .collect();
        let message = parse_message_type(&format!("message m {{ {leaves}}}")).expect("schema");
        let schema = Arc::new(SchemaDescriptor::new(Arc::new(message)));
        let null_count = |nulls| Statistics::int64(None, None, None, nulls, false);
        let rows = FOOTER_GROUP_ROWS as u64;
        let row_groups: Vec<RowGroupMetaData> = groups
            .iter()
            .map(|chunks| {
                let columns = chunks
                    .iter()
                    .enumerate()
                    .map(|(c, recorded)| {
                        let chunk = ColumnChunkMetaData::builder(schema.column(c));
                        match recorded {
                            Recorded::NullInEveryRow => {
                                chunk.set_statistics(null_count(Some(rows)))
                            }
                            Recorded::SetInSomeRow => {
                                chunk.set_statistics(null_count(Some(rows - 1)))
                            }
                            Recorded::NoNullCount => chunk.set_statistics(null_count(None)),
                            Recorded::NoStatistics => chunk,
                        }
                        .build()
                        .expect("chunk")
                    })
                    .collect();
                RowGroupMetaData::builder(Arc::clone(&schema))
                    .set_num_rows(FOOTER_GROUP_ROWS)
                    .set_column_metadata(columns)
                    .build()
                    .expect("row group")
            })
            .collect();
        let total_rows = FOOTER_GROUP_ROWS * groups.len() as i64;
        ParquetMetaData::new(
            FileMetaData::new(1, total_rows, None, None, schema, None),
            row_groups,
        )
    }

    /// Every sequence of `of` values from `values`.
    fn every_sequence(of: u32, values: &[Recorded]) -> Vec<Vec<Recorded>> {
        (0..values.len().pow(of))
            .map(|mut n| {
                (0..of)
                    .map(|_| {
                        let recorded = values[n % values.len()];
                        n /= values.len();
                        recorded
                    })
                    .collect()
            })
            .collect()
    }

    /// Per footer of zero to three row groups, one column per sequence of what each group
    /// records: a column is null throughout exactly when every group records it null in every
    /// row, as the per-name scan found. A column null in one group and set in another, or without
    /// a null count in some group, holds values; a name the footer lacks holds values unless
    /// there is no row group at all.
    #[test]
    fn null_throughout_agrees_with_a_scan_per_name_on_every_row_group() {
        for groups in 0..=MOST_FOOTER_GROUPS {
            let sequences = every_sequence(groups, &RECORDED);
            let names: Vec<String> = (0..sequences.len()).map(|c| format!("c{c}")).collect();
            let by_group: Vec<Vec<Recorded>> = (0..groups as usize)
                .map(|g| sequences.iter().map(|sequence| sequence[g]).collect())
                .collect();
            let metadata = null_count_footer(&names, &by_group);
            let null_throughout = NullThroughout::of(&metadata);
            let mut null = 0;
            for (name, sequence) in names.iter().zip(&sequences) {
                let expected = sequence.iter().all(|&r| r == Recorded::NullInEveryRow);
                assert_eq!(
                    column_null_throughout(&metadata, name),
                    expected,
                    "{sequence:?}"
                );
                assert_eq!(null_throughout.holds(name), expected, "{sequence:?}");
                null += usize::from(expected);
            }
            assert_eq!(null, 1, "one column is null in every group of {groups}");
            assert_eq!(
                null_throughout.holds("absent"),
                column_null_throughout(&metadata, "absent"),
                "{groups} groups"
            );
        }
    }

    /// A leaf name twice in a footer: only the first chunk of the name in each row group counts,
    /// whatever the second records, so a group whose two chunks are both null counts once.
    #[test]
    fn null_throughout_counts_only_a_names_first_chunk_in_each_row_group() {
        let both = [Recorded::NullInEveryRow, Recorded::SetInSomeRow];
        for groups in 1..=MOST_FOOTER_GROUPS {
            // Per name, per group, what its first and its second chunk record.
            let per_name: Vec<Vec<(Recorded, Recorded)>> = every_sequence(2 * groups, &both)
                .into_iter()
                .map(|sequence| sequence.chunks(2).map(|pair| (pair[0], pair[1])).collect())
                .collect();
            let names: Vec<String> = per_name
                .iter()
                .enumerate()
                .flat_map(|(d, _)| [format!("d{d}"), format!("d{d}")])
                .collect();
            let by_group: Vec<Vec<Recorded>> = (0..groups as usize)
                .map(|g| {
                    per_name
                        .iter()
                        .flat_map(|chunks| [chunks[g].0, chunks[g].1])
                        .collect()
                })
                .collect();
            let metadata = null_count_footer(&names, &by_group);
            let null_throughout = NullThroughout::of(&metadata);
            for (d, chunks) in per_name.iter().enumerate() {
                let name = format!("d{d}");
                let expected = chunks
                    .iter()
                    .all(|&(first, _)| first == Recorded::NullInEveryRow);
                assert_eq!(
                    column_null_throughout(&metadata, &name),
                    expected,
                    "{chunks:?}"
                );
                assert_eq!(null_throughout.holds(&name), expected, "{chunks:?}");
            }
        }
    }

    /// Rows in each row group of [`a_column_set_in_a_later_row_group_holds_values`]'s file.
    const LATER_GROUP_ROWS: usize = 20;

    /// A file of two row groups: a column null in the first and set in the second holds values,
    /// as one set in both does; one stored null in both does not.
    #[test]
    fn a_column_set_in_a_later_row_group_holds_values() {
        let rows = 2 * LATER_GROUP_ROWS;
        let ids = decimal128_ids(0..rows as u64);
        let schema = Arc::new(Schema::new(vec![
            Field::new("doc_id", ids.data_type().clone(), false),
            Field::new("everywhere", DataType::Int64, true),
            Field::new("later", DataType::Int64, true),
            Field::new("never", DataType::Int64, true),
        ]));
        let mut opts = BuilderOptions::new(Arc::clone(&schema), "doc_id", vec![], vec![]);
        opts.row_group_size = LATER_GROUP_ROWS;
        let later = (0..rows).map(|r| (r >= LATER_GROUP_ROWS).then_some(r as i64));
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(ids),
                Arc::new(Int64Array::from_iter_values(0..rows as i64)),
                Arc::new(Int64Array::from_iter(later)),
                Arc::new(Int64Array::from(vec![None::<i64>; rows])),
            ],
        )
        .expect("batch");
        let mut b = SuperfileBuilder::new(opts).expect("new SuperfileBuilder");
        b.add_batch(&batch, &[]).expect("add_batch");
        let reader = Arc::new(
            SuperfileReader::open(Bytes::from(b.finish().expect("finish"))).expect("open"),
        );
        let metadata = reader.parquet_metadata();
        assert_eq!(metadata.num_row_groups(), 2, "the file has two row groups");
        let null_throughout = NullThroughout::of(&metadata);
        assert!(
            null_throughout.holds("never"),
            "the file stores `never`, null"
        );
        for name in ["everywhere", "later", "never"] {
            assert_eq!(
                null_throughout.holds(name),
                column_null_throughout(&metadata, name),
                "{name}"
            );
        }
        let out = Schema::new(schema.fields()[1..].to_vec());
        assert_eq!(
            MergeInput::same_shape(Arc::clone(&reader), None).populated_columns(&out),
            HashSet::from(["everywhere".to_string(), "later".to_string()])
        );
    }

    /// `project_to` takes each of the schema's columns, the batch's own array, from wherever
    /// the batch holds it: a batch in another order, one with columns the schema leaves out, and
    /// for a schema of fewer columns. A column the batch lacks is an error that names it.
    #[test]
    fn project_to_takes_each_column_from_where_the_batch_holds_it() {
        let text = |name: &str| Field::new(name, DataType::LargeUtf8, true);
        let names = ["c", "x", "a", "b"];
        let arrays: Vec<ArrayRef> = names
            .iter()
            .map(|n| {
                Arc::new(LargeStringArray::from(vec![
                    format!("{n}1"),
                    format!("{n}2"),
                ])) as ArrayRef
            })
            .collect();
        let batch = RecordBatch::try_new(
            Arc::new(Schema::new(
                names.iter().map(|n| text(n)).collect::<Vec<_>>(),
            )),
            arrays.clone(),
        )
        .expect("batch");
        let at = |name: &str| {
            names
                .iter()
                .position(|n| *n == name)
                .expect("a batch column")
        };
        for want in [vec!["a", "b", "c"], vec!["b"], vec!["c", "x", "a", "b"]] {
            let schema = Schema::new(want.iter().map(|n| text(n)).collect::<Vec<_>>());
            let got = project_to(&batch, &schema).expect("project");
            assert_eq!(got.schema().fields(), schema.fields(), "{want:?}");
            for (column, name) in got.columns().iter().zip(&want) {
                assert!(Arc::ptr_eq(column, &arrays[at(name)]), "{name} in {want:?}");
            }
        }
        let missing = Schema::new(vec![text("a"), text("gone")]);
        let err = project_to(&batch, &missing).expect_err("a column the batch lacks");
        assert!(
            err.to_string().contains("\"gone\" is not in the batch"),
            "{err}"
        );
    }

    /// Options read back from a file that leaves a stored full-text column
    /// out of its body know the body leaves it out, so a standalone merge of
    /// such files builds, each row of the left-out column an empty document.
    #[test]
    fn options_from_a_file_that_leaves_a_column_out_merge_it() {
        let input = omitting_input(0);
        assert!(
            input.schema().field_with_name("notes").is_err(),
            "the body leaves notes out"
        );
        assert_eq!(
            BuilderOptions::new_from_reader(&input).body_omits,
            HashSet::from(["notes".to_string()])
        );

        let other = omitting_input(OMITTING_ROWS);
        let (merged, _) = SuperfileBuilder::build_from_readers(&[(input, None), (other, None)])
            .expect("merge files that leave a column out");
        let merged = SuperfileReader::open(Bytes::from(merged)).expect("open merged");
        let fts = merged.fts().expect("fts reader");
        let rows = 2 * OMITTING_ROWS as usize;
        assert_eq!(
            fts.read_doc_lengths(1).expect("notes lengths"),
            vec![0; rows]
        );
        assert_eq!(
            fts.read_doc_lengths(0).expect("title lengths"),
            vec![2; rows]
        );
    }

    /// Options for a merge of files shaped like `input` that re-analyzes
    /// them: the output indexes a column its inputs do not, `late`, and its
    /// body leaves that column out too, null in every row.
    fn reanalyzing_options(input: &SuperfileReader) -> BuilderOptions {
        let mut base = BuilderOptions::new_from_reader(input);
        let mut fields: Vec<Arc<Field>> = base.schema.fields().iter().cloned().collect();
        fields.push(Arc::new(Field::new("late", DataType::LargeUtf8, true)));
        base.schema = Arc::new(Schema::new_with_metadata(
            fields,
            base.schema.metadata().clone(),
        ));
        base.fts_columns.push(FtsConfig::new("late"));
        base.body_omits.insert("late".to_string());
        base
    }

    /// The BM25 scores of `query` over `column` in `file`, every row it
    /// matches, highest first.
    async fn scores(file: &SuperfileReader, column: &str, query: &str) -> Vec<f32> {
        let rows = file.n_docs() as usize;
        let mut scores: Vec<f32> = file
            .fts()
            .expect("fts reader")
            .search(column, &[query], rows, BoolMode::Or)
            .await
            .expect("search")
            .into_iter()
            .map(|(_, score)| score)
            .collect();
        scores.sort_by(|a, b| b.total_cmp(a));
        scores
    }

    /// Whether `file` reads `column` as null in every row: it leaves the
    /// column out, or stores it null throughout.
    fn reads_null_throughout(file: &SuperfileReader, column: &str) -> bool {
        file.schema().field_with_name(column).is_err()
            || file
                .record_batches_of(None, None)
                .expect("read the body")
                .map(|batch| batch.expect("a batch"))
                .all(|batch| {
                    let values = batch.column_by_name(column).expect("the stored column");
                    values.null_count() == values.len()
                })
    }

    /// Files that leave `notes` out merge and score as their dense twin,
    /// the same rows in files that store `notes` null in every row (the
    /// shape a file written before full-text columns were left out has):
    /// `notes` reads null in every row, each of its rows an empty document,
    /// and `title` scores every row the same, file by file and merged.
    #[tokio::test]
    async fn files_that_leave_a_column_out_score_as_their_dense_twin() {
        let (old, new) = (notes_input(0, false), notes_input(0, true));
        assert!(old.schema().field_with_name("notes").is_ok(), "old shape");
        assert!(new.schema().field_with_name("notes").is_err(), "new shape");
        assert_eq!(
            scores(&new, "title", "hello").await,
            scores(&old, "title", "hello").await,
            "one file of each shape scores alike"
        );

        // Each pair merges twice: carrying its postings, and re-analyzing
        // its rows, which is where a body that leaves `notes` out reaches
        // the index with no `notes` values at all.
        let carried = |inputs: [Arc<SuperfileReader>; 2]| {
            let (bytes, _) =
                SuperfileBuilder::build_from_readers(&inputs.map(|input| (input, None)))
                    .expect("merge");
            SuperfileReader::open(Bytes::from(bytes)).expect("open merged")
        };
        let reanalyzed = |inputs: [Arc<SuperfileReader>; 2]| {
            let base = reanalyzing_options(&inputs[0]);
            assert_eq!(
                base.fts_carry_of(&inputs[0]).expect("carry"),
                FtsCarry::Reanalyze
            );
            let inputs = inputs.map(|input| (input, None));
            let (bytes, _) = fts_merge(&inputs, Some(base), WINDOW_ROW_GROUP_ROWS[0]);
            SuperfileReader::open(Bytes::from(bytes)).expect("open merged")
        };
        let rows = 2 * OMITTING_ROWS as usize;
        let mut merges = Vec::new();
        for (label, merge) in [
            ("carried", &carried as &dyn Fn(_) -> SuperfileReader),
            ("re-analyzed", &reanalyzed),
        ] {
            merges.push((
                label,
                merge([notes_input(0, true), notes_input(OMITTING_ROWS, true)]),
                merge([notes_input(0, false), notes_input(OMITTING_ROWS, false)]),
            ));
        }
        for (label, merged, twin) in merges {
            assert_eq!(merged.n_docs(), rows as u64, "{label}");
            assert!(reads_null_throughout(&merged, "notes"), "{label}");
            let fts = merged.fts().expect("fts reader");
            assert_eq!(
                fts.read_doc_lengths(1).expect("notes lengths"),
                vec![0; rows],
                "{label}: every row of notes is an empty document"
            );
            for query in ["hello", "t3"] {
                assert_eq!(
                    scores(&merged, "title", query).await,
                    scores(&twin, "title", query).await,
                    "{label} {query}: BM25 scores as the dense twin"
                );
            }
            assert!(
                scores(&merged, "notes", "hello").await.is_empty(),
                "{label}"
            );
        }
    }

    /// A re-analyzing merge written a field at a time records each row of a
    /// column its inputs leave out as one empty document, as the merge
    /// writing every field at once does: the empty documents come with the
    /// rows, not with each pass.
    #[test]
    fn a_reanalyzing_merge_in_passes_records_left_out_rows_once() {
        let inputs = vec![
            (omitting_input(0), None),
            (omitting_input(OMITTING_ROWS), None),
        ];
        let base = reanalyzing_options(&inputs[0].0);
        assert_eq!(
            base.fts_carry_of(&inputs[0].0).expect("carry"),
            FtsCarry::Reanalyze
        );
        let rows = 2 * OMITTING_ROWS as usize;
        for pass_fields in 1..=2 {
            let window = DecodeWindow {
                pass_fields,
                ..DecodeWindow::current()
            };
            let narrow = with_decode_window(window, || {
                fts_merge(&inputs, Some(base.clone()), WINDOW_ROW_GROUP_ROWS[0])
            });
            let wide = fts_merge(&inputs, Some(base.clone()), WINDOW_ROW_GROUP_ROWS[0]);
            let label = format!("{pass_fields} fields at a time");
            let merged = assert_same_merge(narrow, wide, &label).expect("rows merged");
            let fts = merged.fts().expect("fts reader");
            assert_eq!(
                fts.read_doc_lengths(1).expect("notes"),
                vec![0; rows],
                "{label}"
            );
            assert_eq!(
                fts.read_doc_lengths(0).expect("title"),
                vec![2; rows],
                "{label}"
            );
            assert_eq!(
                fts.read_doc_lengths(2).expect("late"),
                vec![0; rows],
                "{label}"
            );
        }
    }

    /// Reindex's re-analysis over the same input: every row is indexed,
    /// each under its own doc id.
    #[test]
    #[ignore = "allocates over 4 GiB; run with --release --ignored"]
    fn reanalyze_reads_input_with_string_column_over_2_gib() {
        let opts = BuilderOptions::new(
            large_payload_schema(),
            "doc_id",
            vec![FtsConfig::new("title")],
            vec![],
        );
        let input = large_payload_input(opts, None);
        let mut b = SuperfileBuilder::new(
            BuilderOptions::new_from_reader(&input).reanalyze_stored_columns(),
        )
        .expect("new SuperfileBuilder");
        b.reanalyze_fts_from_reader(&input)
            .expect("re-analyze an input whose string column passes 2 GiB");
        b.set_carried_doc_count(LARGE_INPUT_ROWS as u64);
        let mut out = Vec::new();
        b.finish_carrying_body_to(&input, &mut out)
            .expect("finish carrying the body");
        let out = SuperfileReader::open(Bytes::from(out)).expect("open output");
        // Every title is the one token "word".
        let lengths = out
            .fts()
            .expect("fts reader")
            .read_doc_lengths(0)
            .expect("doc lengths");
        assert_eq!(lengths, vec![1u32; LARGE_INPUT_ROWS]);
    }

    /// One merge input over `(title, body)` docs with ids from `first_id`.
    fn merge_input(
        opts: &BuilderOptions,
        first_id: u32,
        docs: &[(String, String)],
    ) -> Arc<SuperfileReader> {
        let ids = decimal128_ids((first_id..first_id + docs.len() as u32).map(u64::from));
        let (titles, bodies): (Vec<&str>, Vec<&str>) =
            docs.iter().map(|(t, b)| (t.as_str(), b.as_str())).unzip();
        let batch = RecordBatch::try_new(
            opts.schema.clone(),
            vec![
                Arc::new(ids),
                Arc::new(LargeStringArray::from(titles)),
                Arc::new(LargeStringArray::from(bodies)),
            ],
        )
        .expect("build RecordBatch");
        let mut b = SuperfileBuilder::new(opts.clone()).expect("new SuperfileBuilder");
        b.add_batch(&batch, &[]).expect("add_batch");
        let bytes = b.finish().expect("finish input");
        Arc::new(SuperfileReader::open(Bytes::from(bytes)).expect("open input"))
    }

    /// Merging term by term must write exactly the bytes the accumulator
    /// path writes, and hold the same rows and FTS content as a re-index of
    /// the same inputs. The re-index is the check that stays once the
    /// accumulator path is removed.
    fn assert_merges_agree(inputs: &[(Arc<SuperfileReader>, Option<Arc<RoaringBitmap>>)]) {
        let sorted = assert_merge_paths_write_same_bytes(inputs);

        let (reindex, _) = SuperfileBuilder::build_from_readers(inputs).expect("re-index build");
        let reindex = SuperfileReader::open(Bytes::from(reindex)).expect("open re-index");
        let merged = SuperfileReader::open(Bytes::from(sorted)).expect("open merge");
        assert_eq!(
            reindex.get_record_batch(None).expect("re-index batch"),
            merged.get_record_batch(None).expect("merge batch"),
            "merged rows must match the re-index"
        );
        assert_eq!(
            collect_fts_content(&reindex),
            collect_fts_content(&merged),
            "merged FTS content must match the re-index"
        );
    }

    /// Merge `inputs` term by term and through the accumulator, check both
    /// wrote the same bytes, and return them.
    fn assert_merge_paths_write_same_bytes(
        inputs: &[(Arc<SuperfileReader>, Option<Arc<RoaringBitmap>>)],
    ) -> Vec<u8> {
        let merge_inputs = same_shape_inputs(inputs);
        let base = || BuilderOptions::new_from_reader(&merge_inputs[0].reader);
        let mut accumulator = Vec::new();
        SuperfileBuilder::fts_merge_to(
            &merge_inputs,
            base(),
            &mut accumulator,
            PostingMerge::Accumulator,
            None,
        )
        .expect("accumulator merge");
        let mut sorted = Vec::new();
        SuperfileBuilder::fts_merge_to(
            &merge_inputs,
            base(),
            &mut sorted,
            PostingMerge::TermByTerm,
            None,
        )
        .expect("sorted merge");
        assert!(!sorted.is_empty(), "merge wrote a superfile");
        assert!(
            accumulator == sorted,
            "sorted merge must match the accumulator byte for byte"
        );
        sorted
    }

    /// Two reorder-corpus inputs, large enough together that the merge
    /// chooses its own doc order.
    fn reorder_merge_inputs(
        positions: bool,
        deletes: &[&[u32]],
    ) -> Vec<(Arc<SuperfileReader>, Option<Arc<RoaringBitmap>>)> {
        const PER_INPUT: u64 = 2_600;
        let opts = BuilderOptions::new(
            schema_with_fts(),
            "doc_id",
            vec![FtsConfig::new("title").positions(positions)],
            vec![],
        );
        let schema = opts.schema.clone();
        (0..2u64)
            .map(|i| {
                let bytes =
                    reorder_corpus_input(&opts, &schema, i * PER_INPUT, (i + 1) * PER_INPUT);
                (
                    Arc::new(SuperfileReader::open(Bytes::from(bytes)).expect("open input")),
                    tombstones(deletes.get(i as usize).copied().unwrap_or(&[])),
                )
            })
            .collect()
    }

    /// The order's term counts come from the headers for an input that
    /// keeps every document and from a walk of the postings for one that
    /// drops some: both agree with a count over the surviving documents,
    /// and for the dropping input the header counts would not. The walk
    /// here is the count's own slow path, so the equality on the dropping
    /// input pins which path the count takes, and the live case pins that
    /// the headers say what a walk counts.
    #[test]
    fn term_counts_read_headers_only_for_inputs_that_keep_every_document() {
        /// The reorder fixture indexes one text column.
        const N_FTS_COLUMNS: u32 = 1;
        let deleted: Vec<u32> = (0..2_600).step_by(7).collect();
        let n_buckets = REORDER_TERM_BUCKETS;
        // Counted the slow way, over the documents `keep` admits.
        let counted = |inputs: &[(Arc<SuperfileReader>, Option<Arc<RoaringBitmap>>)],
                       keep: &dyn Fn(usize, u32) -> bool| {
            let mut df = vec![0u32; n_buckets];
            for (i, (reader, _)) in inputs.iter().enumerate() {
                let fts = reader.fts().expect("fts");
                for column_id in 0..N_FTS_COLUMNS {
                    fts.for_each_term_doc(
                        column_id,
                        |term| Some(term_bucket(term)),
                        |&t, doc| {
                            if keep(i, doc) {
                                df[t as usize] += 1;
                            }
                        },
                    )
                    .expect("walk");
                }
            }
            df
        };
        let rows_of = |inputs: &[(Arc<SuperfileReader>, Option<Arc<RoaringBitmap>>)],
                       keep: &dyn Fn(usize, u32) -> bool| {
            inputs
                .iter()
                .enumerate()
                .map(|(i, (reader, _))| {
                    (0..reader.fts().expect("fts").n_docs())
                        .map(|doc| keep(i, doc).then_some(doc))
                        .collect::<Vec<Option<u32>>>()
                })
                .collect::<Vec<_>>()
        };
        let every = |_: usize, _: u32| true;
        let surviving = |input: usize, doc: u32| input != 0 || !deleted.contains(&doc);

        let live = reorder_merge_inputs(false, &[]);
        assert_eq!(
            term_document_counts(&live, &rows_of(&live, &every), N_FTS_COLUMNS, n_buckets)
                .expect("count"),
            counted(&live, &every),
            "inputs that keep every document: the headers say what a walk counts"
        );

        let dropping = reorder_merge_inputs(false, &[&deleted[..], &[][..]]);
        let from_walk = counted(&dropping, &surviving);
        assert_eq!(
            term_document_counts(
                &dropping,
                &rows_of(&dropping, &surviving),
                N_FTS_COLUMNS,
                n_buckets
            )
            .expect("count"),
            from_walk,
            "an input that drops documents is counted over the survivors"
        );
        assert_ne!(
            counted(&dropping, &every),
            from_walk,
            "the dropped documents carry terms, so the headers alone would overcount"
        );
    }

    /// A merge that chooses its own doc order still goes term by term, and
    /// writes what the accumulator writes.
    #[test]
    fn sorted_merge_matches_accumulator_when_the_merge_reorders() {
        let a: Vec<u32> = (0..2_600).step_by(7).collect();
        let b: Vec<u32> = (0..2_600).step_by(11).collect();
        for positions in [false, true] {
            for deletes in [&[][..], &[&a[..], &b[..]][..]] {
                let inputs = reorder_merge_inputs(positions, deletes);
                let merged = assert_merge_paths_write_same_bytes(&inputs);
                let merged = SuperfileReader::open(Bytes::from(merged)).expect("open merge");
                assert!(
                    merged.fts().expect("fts").has_doc_map(),
                    "the merge must reorder for this test to mean anything"
                );
            }
        }
    }

    /// Inputs that store their docs under an order of their own go term by
    /// term too, whether the merge reorders again or keeps arrival order.
    #[test]
    fn sorted_merge_matches_accumulator_over_reordered_inputs() {
        /// Enough deleted to drop the survivors under the size at which a
        /// merge chooses an order.
        const DELETED: u32 = 1_200;
        for positions in [false, true] {
            let (reordered, _) = SuperfileBuilder::build_from_readers_fts_merge(
                &reorder_merge_inputs(positions, &[]),
            )
            .expect("first merge");
            let reordered = Arc::new(SuperfileReader::open(Bytes::from(reordered)).expect("open"));
            assert!(reordered.fts().expect("fts").has_doc_map());
            let deleted: RoaringBitmap = (0..DELETED).collect();
            for deleted in [None, Some(Arc::new(deleted))] {
                assert_merge_paths_write_same_bytes(&[(Arc::clone(&reordered), deleted)]);
            }
        }
    }

    fn assert_sorted_merge_matches_accumulator(positions: bool, deletes: &[&[u32]]) {
        assert_merge_of_sizes_matches_accumulator(&SORTED_MERGE_INPUT_DOCS, positions, deletes);
    }

    fn assert_merge_of_sizes_matches_accumulator(
        sizes: &[u32],
        positions: bool,
        deletes: &[&[u32]],
    ) {
        assert_merges_agree(&merge_inputs_of_sizes(
            sizes,
            positions,
            deletes,
            sorted_merge_docs,
        ));
    }

    /// Inputs of `sizes` docs each, made by `make_docs(input, first_id,
    /// docs)`, input `i` losing the docs in `deletes[i]`.
    fn merge_inputs_of_sizes(
        sizes: &[u32],
        positions: bool,
        deletes: &[&[u32]],
        make_docs: impl Fn(u32, u32, u32) -> Vec<(String, String)>,
    ) -> Vec<(Arc<SuperfileReader>, Option<Arc<RoaringBitmap>>)> {
        let opts = sorted_merge_opts(positions);
        let mut first_id = 0;
        let mut inputs = Vec::new();
        for (i, &docs) in sizes.iter().enumerate() {
            let docs_text = make_docs(i as u32, first_id, docs);
            inputs.push((
                merge_input(&opts, first_id, &docs_text),
                tombstones(deletes.get(i).copied().unwrap_or(&[])),
            ));
            first_id += docs;
        }
        inputs
    }

    /// Docs giving input `input` a vocabulary of exactly `n_terms` in both
    /// `title` and `body`: one unique term per doc plus `common` in every doc.
    fn vocab_docs(input: usize, n_terms: usize) -> Vec<(String, String)> {
        (0..n_terms - 1)
            .map(|d| {
                (
                    format!("common t{input}x{d:05}"),
                    format!("common b{input}x{d:05}"),
                )
            })
            .collect()
    }

    /// Inputs of the given vocabulary sizes, every `EDGE_DELETE_STEP`th doc
    /// of the last one tombstoned.
    fn vocab_inputs(sizes: &[usize]) -> Vec<(Arc<SuperfileReader>, Option<Arc<RoaringBitmap>>)> {
        let opts = sorted_merge_opts(true);
        let mut first_id = 0;
        let mut inputs = Vec::new();
        for (i, &n) in sizes.iter().enumerate() {
            let docs = vocab_docs(i, n);
            let deleted: Vec<u32> = match i + 1 == sizes.len() {
                true => (0..docs.len() as u32).step_by(EDGE_DELETE_STEP).collect(),
                false => Vec::new(),
            };
            inputs.push((merge_input(&opts, first_id, &docs), tombstones(&deleted)));
            first_id += docs.len() as u32;
        }
        inputs
    }

    #[test]
    fn sorted_merge_refuses_a_builder_with_accumulated_postings() {
        let opts = BuilderOptions::new(
            schema_with_fts(),
            "doc_id",
            vec![FtsConfig::new("title"), FtsConfig::new("body")],
            vec![],
        );
        let docs = SORTED_MERGE_INPUT_DOCS[1];
        let input = merge_input(&opts, 0, &sorted_merge_docs(0, 0, docs));
        let mut fb = FtsBuilder::new();
        fb.register_column("title".into(), false).expect("register");
        fb.add_doc(0, 0, "hello").expect("add doc");
        fb.set_sorted_inputs(
            vec![SortedInput {
                reader: input,
                remap: vec![None; docs as usize],
            }],
            None,
        );
        assert!(
            fb.finish().is_err(),
            "accumulated postings must not be dropped"
        );
    }

    #[test]
    fn sorted_merge_matches_accumulator_non_positional() {
        assert_sorted_merge_matches_accumulator(false, &[]);
    }

    #[test]
    fn sorted_merge_matches_accumulator_positional() {
        assert_sorted_merge_matches_accumulator(true, &[]);
    }

    #[test]
    fn sorted_merge_matches_accumulator_with_deletes() {
        // Input 0 loses doc 5 (the only `gone` doc), input 1 is fully
        // tombstoned, input 2 keeps everything, input 3 loses every third doc.
        let all_of_input_1: Vec<u32> = (0..SORTED_MERGE_INPUT_DOCS[1]).collect();
        let every_third: Vec<u32> = (0..SORTED_MERGE_INPUT_DOCS[3]).step_by(3).collect();
        for positions in [false, true] {
            assert_sorted_merge_matches_accumulator(
                positions,
                &[&[5, 7, 100], &all_of_input_1, &[], &every_third],
            );
        }
    }

    /// A merge large enough to choose its own doc order, so nearly every
    /// term's postings arrive out of order and are sorted before they are
    /// written, positions included.
    #[test]
    fn a_reordered_sorted_merge_matches_accumulator() {
        const SIZES: [u32; 3] = [2_500, 1_000, 1_700];
        assert!(
            SIZES.iter().sum::<u32>() as usize > REORDER_MIN_DOCS,
            "premise: the merge reorders"
        );
        let every_fifth: Vec<u32> = (0..SIZES[1]).step_by(5).collect();
        for positions in [false, true] {
            assert_merge_of_sizes_matches_accumulator(&SIZES, positions, &[]);
            assert_merge_of_sizes_matches_accumulator(&SIZES, positions, &[&[3, 9], &every_fifth]);
        }
    }

    /// Docs for the thread-count test: `a{k}` in many docs
    /// (long lists), `a{k}x` in few (short lists), `u{id}` in one (inline).
    /// The long and short terms interleave in term order and share batches;
    /// the inline terms follow them.
    fn mixed_df_docs(first_id: u32, docs: u32) -> Vec<(String, String)> {
        const LONG_TERMS: u32 = 7;
        const SHORT_TERMS: u32 = 60;
        (first_id..first_id + docs)
            .map(|id| {
                let title = format!("a{} a{}x u{id}", id % LONG_TERMS, id % SHORT_TERMS);
                (title, format!("b{}", id % LONG_TERMS))
            })
            .collect()
    }

    /// Terms are merged on however many threads the pool has, and the
    /// bytes must not depend on how many that is.
    #[test]
    fn a_sorted_merge_writes_the_same_bytes_on_any_number_of_threads() {
        const MANY_THREADS: usize = 4;
        let inputs = merge_inputs_of_sizes(
            &[2_500, 1_000, 1_700],
            true,
            &[&[3, 9]],
            |_, first_id, docs| mixed_df_docs(first_id, docs),
        );
        let merge_on = |threads: usize| -> Vec<u8> {
            let pool = ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .expect("thread pool");
            let mut out = Vec::new();
            let merge_inputs = same_shape_inputs(&inputs);
            let base = BuilderOptions::new_from_reader(&merge_inputs[0].reader);
            pool.install(|| {
                SuperfileBuilder::fts_merge_to(
                    &merge_inputs,
                    base,
                    &mut out,
                    PostingMerge::TermByTerm,
                    None,
                )
            })
            .expect("sorted merge");
            out
        };
        let one = merge_on(1);
        assert!(!one.is_empty(), "merge wrote a superfile");
        assert!(
            one == merge_on(MANY_THREADS),
            "bytes must not depend on the thread count"
        );
        assert_merges_agree(&inputs);
    }

    /// The batch cap trusts `term_postings_at_most`, and the merge output
    /// does not show it being wrong, so check it against every term: exact
    /// for a long term, the form's limit for a short one, one for inline.
    #[test]
    fn term_postings_at_most_matches_each_term() {
        const DOCS: u32 = 300;
        const MAX_TERMS: usize = 1 << 16;
        let opts = sorted_merge_opts(true);
        let reader = merge_input(&opts, 0, &sorted_merge_docs(0, 0, DOCS));
        let fts = reader.fts().expect("fts");
        let dict = fts.dict_bytes().expect("dict");
        let (mut inline, mut short, mut long) = (0, 0, 0);
        for column_id in 0..2 {
            let terms = fts
                .column_terms_from(&dict, column_id, b"", MAX_TERMS)
                .expect("terms");
            assert!(terms.len() < MAX_TERMS, "premise: every term listed");
            for (term, value) in terms {
                let mut postings = 0u32;
                fts.for_each_posting_in(
                    column_id,
                    once((term.as_slice(), value)),
                    &mut Vec::new(),
                    |_, _, _, _| {
                        postings += 1;
                        Ok(())
                    },
                )
                .expect("postings");
                let at_most = fts.term_postings_at_most(value).expect("postings bound");
                match value {
                    DictEntry::Inline { .. } => {
                        inline += 1;
                        assert_eq!((at_most, postings), (1, 1), "inline {term:?}");
                    }
                    DictEntry::Pfor { short: true, .. } => {
                        short += 1;
                        assert_eq!(at_most, SHORT_MAX_DF as u32, "short {term:?}");
                        assert!(postings <= at_most, "short {term:?} over its limit");
                    }
                    DictEntry::Pfor { .. } => {
                        long += 1;
                        assert_eq!(at_most, postings, "long {term:?}");
                    }
                }
            }
        }
        assert!(
            inline > 0 && short > 0 && long > 0,
            "holds inline, short and long terms"
        );
    }

    /// Vocabularies one short of a chunk, exactly one and two chunks, one
    /// past, and more than three, in a positional and a non-positional
    /// column.
    #[test]
    fn sorted_merge_handles_vocabularies_on_and_across_chunk_edges() {
        let sizes = [
            TERMS_PER_CHUNK - 1,
            TERMS_PER_CHUNK,
            TERMS_PER_CHUNK + 1,
            2 * TERMS_PER_CHUNK,
            3 * TERMS_PER_CHUNK + 1,
        ];
        let inputs = vocab_inputs(&sizes);
        for ((reader, _), &n) in inputs.iter().zip(&sizes) {
            let fts = reader.fts().expect("fts");
            let dict = fts.dict_bytes().expect("dict");
            for column_id in 0..2 {
                let terms = fts
                    .column_terms_from(&dict, column_id, b"", n + 1)
                    .expect("terms");
                assert_eq!(
                    terms.len(),
                    n,
                    "premise: column {column_id} holds {n} terms"
                );
            }
        }
        assert_merges_agree(&inputs);
    }

    #[test]
    fn sorted_merge_handles_a_single_input() {
        assert_merges_agree(&vocab_inputs(&[2 * TERMS_PER_CHUNK + 1]));
    }

    /// `mid` is the last term of input 0's first chunk, so its next chunk
    /// resumes on it, while in input 1 it sits mid-chunk. Both inputs'
    /// postings for it must land exactly once.
    #[test]
    fn sorted_merge_handles_a_shared_term_on_a_chunk_edge() {
        const TAIL_TERMS: usize = 10;
        let input_docs = |n_leading: usize| -> Vec<(String, String)> {
            (0..n_leading)
                .map(|d| format!("a{d:05}"))
                .chain(["mid".to_string()])
                .chain((0..TAIL_TERMS).map(|d| format!("z{d}")))
                .map(|title| (title, "body".to_string()))
                .collect()
        };
        let opts = sorted_merge_opts(true);
        let first = input_docs(TERMS_PER_CHUNK - 1);
        let second = input_docs(TAIL_TERMS);
        let inputs = vec![
            (merge_input(&opts, 0, &first), None),
            (merge_input(&opts, first.len() as u32, &second), None),
        ];
        let fts = inputs[0].0.fts().expect("fts");
        let chunk = fts
            .column_terms_from(&fts.dict_bytes().expect("dict"), 0, b"", TERMS_PER_CHUNK)
            .expect("first chunk");
        assert_eq!(
            chunk.last().map(|(term, _)| term.as_slice()),
            Some(&b"mid"[..]),
            "premise: `mid` ends input 0's first chunk"
        );
        assert_merges_agree(&inputs);
    }

    #[test]
    fn build_from_readers_preserves_vectors_and_fts() {
        let opts = BuilderOptions::new(
            schema_with_fts(),
            "doc_id",
            vec![FtsConfig::new("title")],
            vec![default_vector_config("emb", 7)],
        );

        // Create superfile with both FTS and vectors
        let mut b1 = SuperfileBuilder::new(opts).expect("new SuperfileBuilder");
        let schema = b1.opts.schema.clone();
        let batch = batch_two_rows(&schema);
        let mut v: Vec<f32> = vec![0.0; 32]; // 2 rows × 16 dim
        v[0] = 1.0;
        v[16 + 1] = 1.0;
        b1.add_batch(&batch, &[v.as_slice()]).expect("add_batch");
        let bytes1 = b1.finish().expect("finish builder");

        let reader = SuperfileReader::open(Bytes::from(bytes1)).expect("open reader");

        let (merged_bytes, stats) =
            SuperfileBuilder::build_from_readers(&[(Arc::new(reader), empty_bitmap())])
                .expect("build_from_readers");

        // Verify stats
        assert_eq!(stats.n_docs, 2);
        assert_eq!(stats.id_min, 10);
        assert_eq!(stats.id_max, 11);

        // Verify merged superfile has both FTS and vector indexes
        let merged_reader =
            SuperfileReader::open(Bytes::from(merged_bytes)).expect("open merged reader");

        // FTS should be present
        assert!(merged_reader.fts().is_some(), "FTS index should be present");

        // Vectors should be present
        assert!(
            merged_reader.vec().is_some(),
            "Vector index should be present"
        );
    }

    /// The definitive merge oracle: run real BM25 queries against a merged
    /// superfile built by re-indexing vs. by the k-way FTS merge, and require
    /// **identical (doc_id, score) top-k** for every query shape — single term,
    /// multi-term OR, multi-term AND, and a term shared across both inputs. If
    /// postings, doc-lengths, and corpus stats carry across the merge correctly,
    /// the scores are bit-for-bit identical.
    #[tokio::test]
    async fn fts_merge_scores_match_reindex() {
        let opts = BuilderOptions::new(
            schema_with_fts(),
            "doc_id",
            vec![FtsConfig::new("title")],
            vec![],
        );
        let schema = opts.schema.clone();

        let build_input = |ids: Vec<u64>, titles: Vec<&str>| -> Vec<u8> {
            let bodies: Vec<&str> = titles.iter().map(|_| "x").collect();
            let mut b = SuperfileBuilder::new(opts.clone()).expect("new SuperfileBuilder");
            let batch = RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(decimal128_ids(ids)),
                    Arc::new(LargeStringArray::from(titles)),
                    Arc::new(LargeStringArray::from(bodies)),
                ],
            )
            .expect("build RecordBatch");
            b.add_batch(&batch, &[]).expect("add_batch");
            b.finish().expect("finish builder")
        };

        let bytes1 = build_input(
            vec![10, 11, 12],
            vec!["hello world", "rust async await", "hello rust"],
        );
        let bytes2 = build_input(vec![20, 21], vec!["world async", "hello world rust async"]);
        let open = |b: Vec<u8>| Arc::new(SuperfileReader::open(Bytes::from(b)).expect("open"));
        let inputs = vec![(open(bytes1), None), (open(bytes2), None)];

        let (reindex_bytes, _) =
            SuperfileBuilder::build_from_readers(&inputs).expect("re-index build");
        let (merge_bytes, _) =
            SuperfileBuilder::build_from_readers_fts_merge(&inputs).expect("k-way fts merge");
        let reindex_reader =
            SuperfileReader::open(Bytes::from(reindex_bytes)).expect("open reindex");
        let merge_reader = SuperfileReader::open(Bytes::from(merge_bytes)).expect("open merge");
        let reindex_fts = reindex_reader.fts().expect("reindex fts");
        let merge_fts = merge_reader.fts().expect("merge fts");

        let queries: &[(&[&str], BoolMode)] = &[
            (&["hello"], BoolMode::Or),
            (&["world"], BoolMode::Or),
            (&["hello", "async"], BoolMode::Or),
            (&["hello", "rust"], BoolMode::And),
            (&["rust", "async", "await"], BoolMode::Or),
        ];
        for (terms, mode) in queries {
            let a = reindex_fts
                .search("title", terms, 10, *mode)
                .await
                .expect("reindex search");
            let b = merge_fts
                .search("title", terms, 10, *mode)
                .await
                .expect("merge search");
            assert_eq!(
                a, b,
                "merge scores must match re-index for query {terms:?} mode {mode:?}"
            );
        }
    }

    #[tokio::test]
    async fn build_from_readers_preserves_fts_search_functionality() {
        let opts = BuilderOptions::new(
            schema_with_fts(),
            "doc_id",
            vec![FtsConfig::new("title")],
            vec![],
        );

        // Create superfile with FTS
        let mut b = SuperfileBuilder::new(opts.clone()).expect("new SuperfileBuilder");
        let schema = b.opts.schema.clone();
        let batch = batch_two_rows(&schema);
        b.add_batch(&batch, &[]).expect("add_batch");
        let bytes = b.finish().expect("finish builder");

        let reader1 = SuperfileReader::open(Bytes::from(bytes)).expect("open reader");

        let mut b2 = SuperfileBuilder::new(opts.clone()).expect("new SuperfileBuilder");
        b2.add_batch(&batch, &[]).expect("add batch");
        let bytes = b2.finish().expect("finish builder");
        let reader2 = SuperfileReader::open(Bytes::from(bytes)).expect("open reader");

        // Build merged superfile
        let (merged_bytes, stats) = SuperfileBuilder::build_from_readers(&[
            (Arc::new(reader1), empty_bitmap()),
            (Arc::new(reader2), empty_bitmap()),
        ])
        .expect("build_from_readers");

        // Verify stats
        assert_eq!(stats.n_docs, 4, "should have 4 documents (2 + 2)");
        assert_eq!(stats.id_min, 10);
        assert_eq!(stats.id_max, 11);

        // Verify FTS search works on merged
        let merged_reader =
            SuperfileReader::open(Bytes::from(merged_bytes)).expect("open merged reader");
        let fts_reader_merged = merged_reader.fts().expect("get fts reader from merged");
        let results_merged = fts_reader_merged
            .search("title", &["hello"], 10, BoolMode::Or)
            .await
            .expect("search merged");
        assert_eq!(results_merged.len(), 2);
    }

    /// A term common to millions of merged docs keeps every posting.
    #[tokio::test(flavor = "multi_thread")]
    async fn build_from_readers_merges_a_term_common_to_millions_of_docs() {
        const NUM_FILES: usize = 12;
        const DOCS_PER_FILE: usize = 450_000;

        let opts = BuilderOptions::new(
            schema_with_fts(),
            "doc_id",
            vec![FtsConfig::new("title")],
            vec![],
        );

        let mut readers = Vec::with_capacity(NUM_FILES);
        for file_idx in 0..NUM_FILES {
            let base_id = (file_idx * DOCS_PER_FILE) as u64;
            let ids = decimal128_ids(base_id..base_id + DOCS_PER_FILE as u64);
            let title = LargeStringArray::from(vec!["common"; DOCS_PER_FILE]);
            let body = LargeStringArray::from(vec!["x"; DOCS_PER_FILE]);
            let batch = RecordBatch::try_new(
                opts.schema.clone(),
                vec![Arc::new(ids), Arc::new(title), Arc::new(body)],
            )
            .expect("build RecordBatch");

            let mut b = SuperfileBuilder::new(opts.clone()).expect("new SuperfileBuilder");
            b.add_batch(&batch, &[]).expect("add_batch");
            let bytes = b.finish().expect("finish builder");
            readers.push((
                Arc::new(SuperfileReader::open(Bytes::from(bytes)).expect("open reader")),
                empty_bitmap(),
            ));
        }

        let total_docs = (NUM_FILES * DOCS_PER_FILE) as u64;
        let (merged_bytes, stats) =
            SuperfileBuilder::build_from_readers(&readers).expect("build_from_readers");
        assert_eq!(stats.n_docs, total_docs);

        let merged_reader =
            SuperfileReader::open(Bytes::from(merged_bytes)).expect("open merged reader");
        let fts_reader_merged = merged_reader.fts().expect("get fts reader from merged");
        let hits = fts_reader_merged
            .token_match("title", &["common"], BoolMode::Or)
            .await
            .expect("token_match on merged")
            .0;
        assert_eq!(
            hits.len() as u64,
            total_docs,
            "every doc matches \"common\""
        );
    }

    // ---- Stable-id sidecar on a rewrite ----

    /// Rows in the sidecar fixture.
    const SIDECAR_ROWS: u64 = 64;

    /// A `SIDECAR_ROWS`-row superfile with a packed id sidecar, the batch it
    /// was built from, and the options that built it.
    fn sidecar_fixture() -> (BuilderOptions, RecordBatch, Bytes) {
        let opts = opts_minimal();
        let titles: Vec<String> = (0..SIDECAR_ROWS).map(|i| format!("row {i}")).collect();
        let title = LargeStringArray::from(titles.iter().map(String::as_str).collect::<Vec<_>>());
        let body = LargeStringArray::from(vec!["x"; SIDECAR_ROWS as usize]);
        let batch = RecordBatch::try_new(
            opts.schema.clone(),
            vec![
                Arc::new(decimal128_ids(0..SIDECAR_ROWS)),
                Arc::new(title),
                Arc::new(body),
            ],
        )
        .expect("build RecordBatch");
        let mut b = SuperfileBuilder::new(opts.clone()).expect("new SuperfileBuilder");
        b.add_batch(&batch, &[]).expect("add_batch");
        let bytes = Bytes::from(b.finish().expect("finish builder"));
        (opts, batch, bytes)
    }

    /// Rewrite `source` the way a reindex does: keep its body and FTS index,
    /// and write the new file.
    fn carry_rewrite(
        opts: BuilderOptions,
        source: &SuperfileReader,
    ) -> Result<Vec<u8>, BuildError> {
        let mut carry = SuperfileBuilder::new(opts).expect("new SuperfileBuilder");
        carry
            .carry_fts_from_reader_scoped(source, None, CarryScope::AllColumns)
            .expect("carry the FTS blob");
        carry.set_carried_doc_count(SIDECAR_ROWS);
        let mut out = Vec::new();
        carry.finish_carrying_body_to(source, &mut out)?;
        Ok(out)
    }

    /// `bytes` re-spliced with its stable-id sidecar in the raw layout — one
    /// little-endian `i128` per row of `batch`, and no layout key — the form
    /// a writer that predates the packed layout left.
    fn with_raw_id_sidecar(bytes: &Bytes, batch: &RecordBatch) -> Bytes {
        let source = SuperfileReader::open(bytes.clone()).expect("open packed superfile");
        let src_kv = extract_kv_map(&source.parquet_metadata()).expect("footer kvs");
        let at = |key: &str| -> usize { src_kv[key].parse().expect("numeric region key") };
        let fts = at(kv::FTS_OFFSET)..at(kv::FTS_OFFSET) + at(kv::FTS_LENGTH);
        let raw_ids = stable_id_sidecar_bytes(slice::from_ref(batch), "doc_id");
        assert_eq!(
            raw_ids.len(),
            batch.num_rows() * format::ID_SIDECAR_ENTRY_BYTES
        );
        let kvs: Vec<(String, String)> = src_kv
            .iter()
            .filter(|(k, _)| k.as_str() != kv::IDS_LAYOUT)
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        let mut out = Vec::new();
        splice_carried_body_to(
            &bytes[..fts.start],
            fts.start as u64,
            &source.parquet_metadata(),
            &bytes[fts.clone()],
            fts.len() as u64,
            empty(),
            0,
            raw_ids.as_slice(),
            raw_ids.len() as u64,
            RangeStream::none(),
            PathsRegion::none(),
            &kvs,
            &mut out,
        )
        .expect("splice the raw sidecar");
        Bytes::from(out)
    }

    /// A superfile whose id sidecar is in the raw layout resolves `_id`
    /// through it, and a carried rewrite repacks it without moving an id.
    #[test]
    fn a_raw_id_sidecar_reads_and_is_repacked_on_carry() {
        let (opts, batch, packed) = sidecar_fixture();
        let raw = with_raw_id_sidecar(&packed, &batch);

        // Every row, out of order, so a mis-strided raw read cannot pass.
        let locals: Vec<u32> = (0..SIDECAR_ROWS as u32).rev().collect();
        let expected = SuperfileReader::open(packed)
            .expect("open packed superfile")
            .take_by_local_doc_ids(&locals, &["doc_id"])
            .expect("ids via the packed sidecar");

        let raw_reader = SuperfileReader::open(raw).expect("open raw superfile");
        assert!(!raw_reader.id_sidecar_is_packed(), "the fixture is raw");
        assert_eq!(
            raw_reader
                .take_by_local_doc_ids(&locals, &["doc_id"])
                .expect("ids via the raw sidecar"),
            expected
        );

        let out = carry_rewrite(opts, &raw_reader).expect("carry the body");
        let repacked = SuperfileReader::open(Bytes::from(out)).expect("open the rewrite");
        assert!(
            repacked.id_sidecar_is_packed(),
            "the carry repacks the sidecar"
        );
        assert_eq!(
            repacked
                .take_by_local_doc_ids(&locals, &["doc_id"])
                .expect("ids via the repacked sidecar"),
            expected
        );
    }

    /// A scan may have loaded the source's page index before a reindex
    /// carries its body. The body already holds that index, so the rewrite
    /// must come out byte for byte as it does from a footer-only reader,
    /// not with a second copy of the index appended.
    #[tokio::test]
    async fn a_carry_writes_the_same_file_whether_or_not_the_page_index_is_loaded() {
        let (opts, _, bytes) = sidecar_fixture();
        let footer_only = SuperfileReader::open(bytes.clone()).expect("open source");
        let indexed = SuperfileReader::open(bytes).expect("open source");
        let loaded = indexed
            .parquet_metadata_with_page_index()
            .await
            .expect("load the page index");
        assert!(
            loaded.page_index().is_some_and(|i| i.has_offset_indexes()),
            "the fixture must carry a page index, or nothing here is tested"
        );

        assert_eq!(
            carry_rewrite(opts.clone(), &indexed).expect("carry from the indexed reader"),
            carry_rewrite(opts, &footer_only).expect("carry from the footer-only reader"),
        );
    }

    #[test]
    fn a_carry_rebuilds_a_malformed_id_sidecar_block() {
        // A superfile with one broken block in its id sidecar, rewritten the way
        // a reindex does.
        //  - `open` takes it, since it checks only the sidecar's header.
        //  - the rewrite succeeds, with a sidecar rebuilt from the `_id` column.
        //  - every block of the new sidecar is good, and every `_id` matches.
        // This test pins that a rewrite repairs a bad block instead of failing.
        let (opts, _, bytes) = sidecar_fixture();
        let damaged = Bytes::from(ids::with_damaged_id_block(&bytes, 0));
        let source = SuperfileReader::open(damaged).expect("open checks only the header");
        let out = carry_rewrite(opts, &source).expect("the rewrite repairs the sidecar");

        assert_eq!(ids::check_id_sidecar(&out), Ok(()));
        let rewrite = SuperfileReader::open(Bytes::from(out)).expect("open the rewrite");
        let locals: Vec<u32> = (0..SIDECAR_ROWS as u32).collect();
        assert_eq!(
            rewrite
                .take_by_local_doc_ids(&locals, &["doc_id"])
                .expect("read every _id")
                .column(0)
                .as_ref(),
            &decimal128_ids(0..SIDECAR_ROWS) as &dyn Array,
        );
    }

    #[test]
    fn build_from_readers_three_superfiles() {
        let opts = BuilderOptions::new(
            schema_with_fts(),
            "doc_id",
            vec![FtsConfig::new("title")],
            vec![],
        );

        // Create three superfiles
        let mut bytes_list = Vec::new();
        for base_id in [10u64, 20u64, 30u64] {
            let mut b = SuperfileBuilder::new(opts.clone()).expect("new SuperfileBuilder");
            let schema = b.opts.schema.clone();
            let ids = decimal128_ids(vec![base_id, base_id + 1]);
            let title = LargeStringArray::from(vec!["foo", "bar"]);
            let body = LargeStringArray::from(vec!["baz", "qux"]);
            let batch =
                RecordBatch::try_new(schema, vec![Arc::new(ids), Arc::new(title), Arc::new(body)])
                    .expect("build RecordBatch");
            b.add_batch(&batch, &[]).expect("add_batch");
            bytes_list.push(b.finish().expect("finish builder"));
        }

        // Create readers
        let readers: Vec<_> = bytes_list
            .iter()
            .map(|b| {
                (
                    Arc::new(SuperfileReader::open(Bytes::from(b.clone())).expect("open reader")),
                    empty_bitmap(),
                )
            })
            .collect();

        // Merge all three
        let (merged_bytes, stats) =
            SuperfileBuilder::build_from_readers(&readers).expect("build_from_readers");

        // Verify stats
        assert_eq!(stats.n_docs, 6, "should have 6 total documents");
        assert_eq!(stats.id_min, 10, "id_min should be 10");
        assert_eq!(stats.id_max, 31, "id_max should be 31");

        // Verify merged result has all rows
        let merged_reader =
            SuperfileReader::open(Bytes::from(merged_bytes)).expect("open merged reader");
        let merged_batch = merged_reader
            .get_record_batch(None)
            .expect("get_record_batch");

        // Should have 6 rows total (2 + 2 + 2)
        assert_eq!(merged_batch.num_rows(), 6);
    }

    #[tokio::test]
    async fn build_from_readers_with_only_vectors_and_search() {
        let opts = BuilderOptions::new(
            schema_with_fts(),
            "doc_id",
            vec![],
            vec![default_vector_config("emb", 7)],
        );

        // Create first superfile with only vectors (no FTS)
        let mut b1 = SuperfileBuilder::new(opts.clone()).expect("new SuperfileBuilder");
        let schema = b1.opts.schema.clone();
        let batch1 = batch_two_rows(&schema);
        let mut v1: Vec<f32> = vec![0.0; 32]; // 2 rows × 16 dim
        v1[0] = 1.0;
        v1[16 + 1] = 1.0;
        b1.add_batch(&batch1, &[v1.as_slice()]).expect("add_batch");
        let bytes1 = b1.finish().expect("finish builder");

        // Create second superfile with different vectors
        let mut b2 = SuperfileBuilder::new(opts.clone()).expect("new SuperfileBuilder");
        let ids2 = decimal128_ids(vec![20u64, 21]);
        let title2 = LargeStringArray::from(vec!["foo bar", "baz qux"]);
        let body2 = LargeStringArray::from(vec!["quux corge", "grault garply"]);
        let batch2 = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(ids2), Arc::new(title2), Arc::new(body2)],
        )
        .expect("build RecordBatch");
        let mut v2: Vec<f32> = vec![0.0; 32];
        v2[1] = 1.0;
        v2[16 + 2] = 1.0;
        b2.add_batch(&batch2, &[v2.as_slice()]).expect("add_batch");
        let bytes2 = b2.finish().expect("finish builder");

        let reader1 = SuperfileReader::open(Bytes::from(bytes1)).expect("open reader1");
        let reader2 = SuperfileReader::open(Bytes::from(bytes2)).expect("open reader2");

        // Merge both readers
        let (merged_bytes, stats) = SuperfileBuilder::build_from_readers(&[
            (Arc::new(reader1), empty_bitmap()),
            (Arc::new(reader2), empty_bitmap()),
        ])
        .expect("build_from_readers");

        // Verify stats
        assert_eq!(stats.n_docs, 4, "should have 4 total documents");
        assert_eq!(stats.id_min, 10, "id_min should be 10");
        assert_eq!(stats.id_max, 21, "id_max should be 21");

        // Verify merged superfile
        let merged_reader =
            SuperfileReader::open(Bytes::from(merged_bytes)).expect("open merged reader");

        // Should have vectors but no FTS
        assert!(merged_reader.vec().is_some(), "should have vector index");
        assert!(merged_reader.fts().is_none(), "should not have FTS index");

        let batch = merged_reader
            .get_record_batch(None)
            .expect("get_record_batch");
        assert_eq!(batch.num_rows(), 4, "should have 4 rows (2 + 2)");

        // Perform vector search on merged data
        let vec_reader = merged_reader.vec().expect("get vector reader");
        let query = [
            1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        ];
        let search_results = vec_reader
            .search("emb", &query, 10, 4, 100)
            .await
            .expect("vector search");

        // Should return exactly 4 results (all vectors from both superfiles are returned)
        assert_eq!(
            search_results.len(),
            4,
            "vector search should return all 4 vectors from merged superfiles"
        );
    }

    #[test]
    fn build_from_readers_filters_deleted_documents() {
        let opts = BuilderOptions::new(
            schema_with_fts(),
            "doc_id",
            vec![FtsConfig::new("title")],
            vec![],
        );

        // Create first superfile with 2 rows (indices 0, 1)
        let mut b1 = SuperfileBuilder::new(opts.clone()).expect("new SuperfileBuilder");
        let schema = b1.opts.schema.clone();
        let batch1 = batch_two_rows(&schema);
        b1.add_batch(&batch1, &[]).expect("add_batch");
        let bytes1 = b1.finish().expect("finish builder");

        // Create second superfile with 2 rows (indices 0, 1)
        let mut b2 = SuperfileBuilder::new(opts.clone()).expect("new SuperfileBuilder");
        let ids2 = decimal128_ids(vec![20u64, 21]);
        let title2 = LargeStringArray::from(vec!["foo bar", "baz qux"]);
        let body2 = LargeStringArray::from(vec!["quux corge", "grault garply"]);
        let batch2 = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(ids2), Arc::new(title2), Arc::new(body2)],
        )
        .expect("build RecordBatch");
        b2.add_batch(&batch2, &[]).expect("add_batch");
        let bytes2 = b2.finish().expect("finish builder");

        let reader1 = SuperfileReader::open(Bytes::from(bytes1)).expect("open reader1");
        let reader2 = SuperfileReader::open(Bytes::from(bytes2)).expect("open reader2");

        // Create bitmaps to mark deleted rows
        // For reader1: mark row 0 as deleted (keep row 1, id=11)
        let mut bitmap1 = RoaringBitmap::new();
        bitmap1.insert(0);

        // For reader2: mark row 1 as deleted (keep row 0, id=20)
        let mut bitmap2 = RoaringBitmap::new();
        bitmap2.insert(1);

        // Merge with deletion bitmaps
        let (merged_bytes, stats) = SuperfileBuilder::build_from_readers(&[
            (Arc::new(reader1), Some(Arc::new(bitmap1))),
            (Arc::new(reader2), Some(Arc::new(bitmap2))),
        ])
        .expect("build_from_readers");

        // Verify stats: should have 2 rows after deletion (id_min=11 from reader1, id_max=20 from reader2)
        assert_eq!(stats.n_docs, 2, "should have 2 documents after filtering");
        assert_eq!(stats.id_min, 11, "id_min should be 11 (from reader1 row 1)");
        assert_eq!(stats.id_max, 20, "id_max should be 20 (from reader2 row 0)");

        // Verify merged superfile has only 2 rows (1 from each superfile after deletion)
        let merged_reader =
            SuperfileReader::open(Bytes::from(merged_bytes)).expect("open merged reader");
        let merged_batch = merged_reader
            .get_record_batch(None)
            .expect("get_record_batch");

        // Should have exactly 2 rows: row 1 from reader1 + row 0 from reader2
        assert_eq!(
            merged_batch.num_rows(),
            2,
            "merged superfile should have 2 rows after filtering deleted documents"
        );
    }

    #[test]
    fn build_from_readers_validates_scalar_stats_min_max_single_reader() {
        let opts = BuilderOptions::new(
            schema_with_fts(),
            "doc_id",
            vec![FtsConfig::new("title")],
            vec![],
        );
        let mut b = SuperfileBuilder::new(opts).expect("new SuperfileBuilder");
        let schema = b.opts.schema.clone();
        let batch = batch_two_rows(&schema);
        b.add_batch(&batch, &[]).expect("add_batch");
        let bytes = b.finish().expect("finish builder");

        let reader = SuperfileReader::open(Bytes::from(bytes)).expect("open reader");
        let (_, stats) =
            SuperfileBuilder::build_from_readers(&[(Arc::new(reader), empty_bitmap())])
                .expect("build_from_readers");

        // Verify doc_id min/max (10, 11)
        let doc_id_agg = stats
            .scalar_stats
            .get(&FieldId::ID_COLUMN)
            .expect("doc_id column");
        let (doc_id_min_arr, doc_id_max_arr) = (&doc_id_agg.min, &doc_id_agg.max);
        let doc_id_min = doc_id_min_arr
            .as_ref()
            .as_any()
            .downcast_ref::<Decimal128Array>()
            .expect("downcast to Decimal128")
            .value(0);
        let doc_id_max = doc_id_max_arr
            .as_ref()
            .as_any()
            .downcast_ref::<Decimal128Array>()
            .expect("downcast to Decimal128")
            .value(0);
        assert_eq!(doc_id_min, 10, "doc_id min should be 10");
        assert_eq!(doc_id_max, 11, "doc_id max should be 11");

        // Verify title min/max (from batch_two_rows: ["hello world", "rust async"])
        let title_agg = stats.scalar_stats.get(&FieldId(1)).expect("title column");
        let (title_min_arr, title_max_arr) = (&title_agg.min, &title_agg.max);
        let title_min = title_min_arr
            .as_ref()
            .as_any()
            .downcast_ref::<LargeStringArray>()
            .expect("downcast to LargeStringArray")
            .value(0);
        let title_max = title_max_arr
            .as_ref()
            .as_any()
            .downcast_ref::<LargeStringArray>()
            .expect("downcast to LargeStringArray")
            .value(0);
        assert_eq!(
            title_min, "hello world",
            "title min should be 'hello world'"
        );
        assert_eq!(title_max, "rust async", "title max should be 'rust async'");

        // Verify body min/max (from batch_two_rows: ["foo bar", "baz quux"])
        let body_agg = stats.scalar_stats.get(&FieldId(2)).expect("body column");
        let (body_min_arr, body_max_arr) = (&body_agg.min, &body_agg.max);
        let body_min = body_min_arr
            .as_ref()
            .as_any()
            .downcast_ref::<LargeStringArray>()
            .expect("downcast to LargeStringArray")
            .value(0);
        let body_max = body_max_arr
            .as_ref()
            .as_any()
            .downcast_ref::<LargeStringArray>()
            .expect("downcast to LargeStringArray")
            .value(0);
        assert_eq!(body_min, "baz quux", "body min should be 'baz quux'");
        assert_eq!(body_max, "foo bar", "body max should be 'foo bar'");
    }

    #[test]
    fn build_from_readers_validates_scalar_stats_across_multiple_readers() {
        let opts = BuilderOptions::new(
            schema_with_fts(),
            "doc_id",
            vec![FtsConfig::new("title")],
            vec![],
        );

        // Create first superfile with ids 10, 11, titles ["hello world", "rust async"]
        let mut b1 = SuperfileBuilder::new(opts.clone()).expect("new SuperfileBuilder");
        let schema = b1.opts.schema.clone();
        let batch1 = batch_two_rows(&schema);
        b1.add_batch(&batch1, &[]).expect("add_batch");
        let bytes1 = b1.finish().expect("finish builder");

        // Create second superfile with ids 20, 21, titles ["alpha", "zeta"]
        let mut b2 = SuperfileBuilder::new(opts).expect("new SuperfileBuilder");
        let ids2 = decimal128_ids(vec![20u64, 21]);
        let title2 = LargeStringArray::from(vec!["alpha", "zeta"]);
        let body2 = LargeStringArray::from(vec!["aaa", "zzz"]);
        let batch2 = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(ids2), Arc::new(title2), Arc::new(body2)],
        )
        .expect("build RecordBatch");
        b2.add_batch(&batch2, &[]).expect("add_batch");
        let bytes2 = b2.finish().expect("finish builder");

        let reader1 = SuperfileReader::open(Bytes::from(bytes1)).expect("open reader1");
        let reader2 = SuperfileReader::open(Bytes::from(bytes2)).expect("open reader2");

        let (_, stats) = SuperfileBuilder::build_from_readers(&[
            (Arc::new(reader1), empty_bitmap()),
            (Arc::new(reader2), empty_bitmap()),
        ])
        .expect("build_from_readers");

        // Verify doc_id: min should be 10, max should be 21 (merged from both readers)
        let doc_id_agg = stats
            .scalar_stats
            .get(&FieldId::ID_COLUMN)
            .expect("doc_id column");
        let (doc_id_min_arr, doc_id_max_arr) = (&doc_id_agg.min, &doc_id_agg.max);
        let doc_id_min = doc_id_min_arr
            .as_ref()
            .as_any()
            .downcast_ref::<Decimal128Array>()
            .expect("downcast to Decimal128")
            .value(0);
        let doc_id_max = doc_id_max_arr
            .as_ref()
            .as_any()
            .downcast_ref::<Decimal128Array>()
            .expect("downcast to Decimal128")
            .value(0);
        assert_eq!(doc_id_min, 10, "merged doc_id min should be 10");
        assert_eq!(doc_id_max, 21, "merged doc_id max should be 21");

        // Verify title: min should be "alpha", max should be "zeta" (lexicographically from both readers)
        let title_agg = stats.scalar_stats.get(&FieldId(1)).expect("title column");
        let (title_min_arr, title_max_arr) = (&title_agg.min, &title_agg.max);
        let title_min = title_min_arr
            .as_ref()
            .as_any()
            .downcast_ref::<LargeStringArray>()
            .expect("downcast to LargeStringArray")
            .value(0);
        let title_max = title_max_arr
            .as_ref()
            .as_any()
            .downcast_ref::<LargeStringArray>()
            .expect("downcast to LargeStringArray")
            .value(0);
        assert_eq!(title_min, "alpha", "merged title min should be 'alpha'");
        assert_eq!(title_max, "zeta", "merged title max should be 'zeta'");

        // Verify body: min should be "aaa", max should be "zzz" (lexicographically from both readers)
        let body_agg = stats.scalar_stats.get(&FieldId(2)).expect("body column");
        let (body_min_arr, body_max_arr) = (&body_agg.min, &body_agg.max);
        let body_min = body_min_arr
            .as_ref()
            .as_any()
            .downcast_ref::<LargeStringArray>()
            .expect("downcast to LargeStringArray")
            .value(0);
        let body_max = body_max_arr
            .as_ref()
            .as_any()
            .downcast_ref::<LargeStringArray>()
            .expect("downcast to LargeStringArray")
            .value(0);
        assert_eq!(body_min, "aaa", "merged body min should be 'aaa'");
        assert_eq!(body_max, "zzz", "merged body max should be 'zzz'");
    }

    #[test]
    fn build_from_readers_validates_scalar_stats_with_string_columns() {
        let opts = BuilderOptions::new(
            schema_with_fts(),
            "doc_id",
            vec![FtsConfig::new("title")],
            vec![],
        );

        // Create superfile with specific string values to validate min/max ordering
        let mut b = SuperfileBuilder::new(opts).expect("new SuperfileBuilder");
        let schema = b.opts.schema.clone();
        let ids = decimal128_ids(vec![1u64, 2]);
        let titles = LargeStringArray::from(vec!["zebra", "apple"]);
        let bodies = LargeStringArray::from(vec!["xyz", "abc"]);
        let batch = RecordBatch::try_new(
            schema,
            vec![Arc::new(ids), Arc::new(titles), Arc::new(bodies)],
        )
        .expect("build RecordBatch");
        b.add_batch(&batch, &[]).expect("add_batch");
        let bytes = b.finish().expect("finish builder");

        let reader = SuperfileReader::open(Bytes::from(bytes)).expect("open reader");
        let (_, stats) =
            SuperfileBuilder::build_from_readers(&[(Arc::new(reader), empty_bitmap())])
                .expect("build_from_readers");

        // Verify title min/max (values: ["zebra", "apple"] => min="apple", max="zebra")
        let title_agg = stats.scalar_stats.get(&FieldId(1)).expect("title column");
        let (title_min_arr, title_max_arr) = (&title_agg.min, &title_agg.max);
        let title_min = title_min_arr
            .as_ref()
            .as_any()
            .downcast_ref::<LargeStringArray>()
            .expect("downcast to LargeStringArray")
            .value(0);
        let title_max = title_max_arr
            .as_ref()
            .as_any()
            .downcast_ref::<LargeStringArray>()
            .expect("downcast to LargeStringArray")
            .value(0);
        assert_eq!(title_min, "apple", "title min should be 'apple'");
        assert_eq!(title_max, "zebra", "title max should be 'zebra'");

        // Verify body min/max (values: ["xyz", "abc"] => min="abc", max="xyz")
        let body_agg = stats.scalar_stats.get(&FieldId(2)).expect("body column");
        let (body_min_arr, body_max_arr) = (&body_agg.min, &body_agg.max);
        let body_min = body_min_arr
            .as_ref()
            .as_any()
            .downcast_ref::<LargeStringArray>()
            .expect("downcast to LargeStringArray")
            .value(0);
        let body_max = body_max_arr
            .as_ref()
            .as_any()
            .downcast_ref::<LargeStringArray>()
            .expect("downcast to LargeStringArray")
            .value(0);
        assert_eq!(body_min, "abc", "body min should be 'abc'");
        assert_eq!(body_max, "xyz", "body max should be 'xyz'");
    }

    /// The `Debug` impl reports the builder's shape (column counts and
    /// doc-id cursor) without panicking, and `set_fts_spill_threshold_bytes`
    /// forwards to the live FTS builder.
    // --- Sq8 compaction coverage -------------------------------------------

    #[tokio::test]
    async fn sq8_source_merges_via_ivf_byte_splice() {
        // An Sq8 source superfile must be mergeable, but NOT by decoding it back
        // to fp32 and re-quantizing (lossy, and it would break the recall gate).
        // `add_batch_from_reader` therefore rejects an Sq8 column outright and
        // directs callers to the byte-splice path `build_from_sq8_ivf_readers`,
        // which copies the stored Sq8 IVF bytes without a decode/re-encode round
        // trip. This test pins both halves of that contract.
        let sq8_opts = BuilderOptions::new(
            schema_with_fts(),
            "doc_id",
            vec![],
            vec![default_vector_config("emb", 7).with_rerank_codec(RerankCodec::Sq8Residual)],
        );
        let mut b1 = SuperfileBuilder::new(sq8_opts.clone()).expect("new SuperfileBuilder");
        let schema = b1.opts.schema.clone();
        let batch = batch_two_rows(&schema);
        let mut v: Vec<f32> = vec![0.0; 32]; // 2 rows × 16 dim
        v[0] = 1.0; // doc 0 → axis 0
        v[16 + 1] = 1.0; // doc 1 → axis 1
        b1.add_batch(&batch, &[v.as_slice()]).expect("add_batch");
        let source_bytes = b1.finish().expect("finish builder");

        let reader =
            Arc::new(SuperfileReader::open(Bytes::from(source_bytes)).expect("open source"));

        // The fp32 add-batch merge path must refuse an Sq8 column rather than
        // decode-and-requantize it.
        let mut b2 = SuperfileBuilder::new(sq8_opts).expect("new SuperfileBuilder");
        assert!(
            b2.add_batch_from_reader(&reader, None).is_err(),
            "add_batch_from_reader must reject an Sq8 source (splice path only)"
        );

        // The byte-splice path merges it losslessly.
        let (merged_bytes, stats) =
            SuperfileBuilder::build_from_sq8_ivf_readers(&[(Arc::clone(&reader), None)])
                .expect("build_from_sq8_ivf_readers must merge an Sq8 source");
        assert_eq!(stats.n_docs, 2);

        let merged = SuperfileReader::open(Bytes::from(merged_bytes)).expect("open merged reader");
        assert_eq!(merged.n_docs(), 2);

        // Sq8 codec must be preserved in the merged output.
        let col = merged
            .vec()
            .expect("vector index present")
            .vector_columns_config()
            .next()
            .expect("has column");
        assert_eq!(
            col.rerank_codec,
            RerankCodec::Sq8Residual,
            "merged superfile must carry the Sq8Residual codec"
        );

        // Self-query: axis-0 vector must be top hit.
        let mut query = vec![0.0f32; 16];
        query[0] = 1.0;
        let hits = merged
            .vec()
            .expect("vector reader")
            .search("emb", &query, 1, 4, 100)
            .await
            .expect("vector search on merged Sq8 superfile");
        assert!(!hits.is_empty(), "search should return at least one result");
        assert_eq!(hits[0].0, 0, "top hit for axis-0 query must be doc 0");
    }

    /// A column both inputs index under different analyzers is still
    /// refused on the vector merge, as it is on every carry: re-analysis
    /// answers a column set that differs, not postings that disagree.
    #[test]
    fn sq8_merge_still_refuses_an_input_under_another_analyzer() {
        const DIM: usize = 16;
        let make_file = |fts: FtsConfig, id0: u64, axis0: usize| {
            let opts = BuilderOptions::new(
                schema_with_fts(),
                "doc_id",
                vec![fts],
                vec![default_vector_config("emb", 7).with_rerank_codec(RerankCodec::Sq8Residual)],
            );
            let mut b = SuperfileBuilder::new(opts).expect("new SuperfileBuilder");
            let batch = RecordBatch::try_new(
                b.opts.schema.clone(),
                vec![
                    Arc::new(decimal128_ids(vec![id0, id0 + 1])),
                    Arc::new(LargeStringArray::from(vec!["a", "b"])),
                    Arc::new(LargeStringArray::from(vec!["c", "d"])),
                ],
            )
            .expect("batch");
            let mut v = vec![0.0f32; 2 * DIM];
            v[axis0] = 1.0;
            v[DIM + axis0 + 1] = 1.0;
            b.add_batch(&batch, &[v.as_slice()]).expect("add_batch");
            Arc::new(SuperfileReader::open(Bytes::from(b.finish().expect("finish"))).expect("open"))
        };
        let stemmed = make_file(FtsConfig::new("body").stemmer(Stemmer::English), 10, 0);
        let plain = make_file(FtsConfig::new("body"), 20, 2);
        let base = BuilderOptions::new_from_reader(&stemmed);
        let err = SuperfileBuilder::build_from_sq8_ivf_readers_to(
            &same_shape_inputs(&[(stemmed, None), (plain, None)]),
            base,
            &mut Vec::new(),
        )
        .expect_err("an input under another analyzer must be refused");
        assert!(
            err.to_string().contains("analyzer"),
            "error names the disagreement: {err}"
        );
    }

    /// A merge whose inputs disagree on which columns are indexed: the
    /// table indexed `body` after the first file was written. The first
    /// file's rows must come out indexed under `body` from the text they
    /// store, and the second file's must keep theirs — the shape every
    /// column indexed mid-table leaves behind, and what used to fail the
    /// vector merge with an FTS schema mismatch.
    #[tokio::test]
    async fn sq8_merge_reanalyzes_inputs_written_before_a_column_s_index() {
        const DIM: usize = 16;
        let make_file = |fts: Vec<FtsConfig>,
                         id0: u64,
                         axis0: usize,
                         titles: [&str; 2],
                         bodies: [&str; 2]| {
            let opts = BuilderOptions::new(
                schema_with_fts(),
                "doc_id",
                fts,
                vec![default_vector_config("emb", 7).with_rerank_codec(RerankCodec::Sq8Residual)],
            );
            let mut b = SuperfileBuilder::new(opts).expect("new SuperfileBuilder");
            let batch = RecordBatch::try_new(
                b.opts.schema.clone(),
                vec![
                    Arc::new(decimal128_ids(vec![id0, id0 + 1])),
                    Arc::new(LargeStringArray::from(titles.to_vec())),
                    Arc::new(LargeStringArray::from(bodies.to_vec())),
                ],
            )
            .expect("batch");
            let mut v = vec![0.0f32; 2 * DIM];
            v[axis0] = 1.0;
            v[DIM + axis0 + 1] = 1.0;
            b.add_batch(&batch, &[v.as_slice()]).expect("add_batch");
            Arc::new(SuperfileReader::open(Bytes::from(b.finish().expect("finish"))).expect("open"))
        };
        // Written before `body` was indexed: its text is stored, unindexed.
        let early = make_file(
            vec![FtsConfig::new("title")],
            10,
            0,
            ["alpha one", "alpha two"],
            ["late text", "late words"],
        );
        // Written after: both columns indexed.
        let late = make_file(
            vec![FtsConfig::new("title"), FtsConfig::new("body")],
            20,
            2,
            ["beta one", "beta two"],
            ["fresh text", "fresh words"],
        );

        // The table's options index both columns.
        let base = BuilderOptions::new_from_reader(&late);
        let mut buf = Vec::new();
        let stats = SuperfileBuilder::build_from_sq8_ivf_readers_to(
            &same_shape_inputs(&[(early, None), (late, None)]),
            base,
            &mut buf,
        )
        .expect("a merge over inputs that disagree on the indexed columns");
        assert_eq!(stats.n_docs, 4);

        let merged = SuperfileReader::open(Bytes::from(buf)).expect("open merged");
        let fts = merged.fts().expect("fts index");
        assert_eq!(fts.fts_columns().collect::<Vec<_>>(), vec!["title", "body"]);
        // The early file's body text is indexed from its rows ...
        let (hits, _) = merged
            .token_match("body", &["late"], BoolMode::And)
            .await
            .expect("token_match body");
        assert_eq!(
            hits.len(),
            2,
            "the early file's two rows match on the column it never indexed"
        );
        // ... and the late file's postings survive beside them.
        let (hits, _) = merged
            .token_match("body", &["fresh"], BoolMode::And)
            .await
            .expect("token_match body");
        assert_eq!(hits.len(), 2);
        let (hits, _) = merged
            .token_match("title", &["alpha"], BoolMode::And)
            .await
            .expect("token_match title");
        assert_eq!(hits.len(), 2);
        // Every document has a length entry in every column.
        assert_eq!(fts.read_doc_lengths(1).expect("body lengths").len(), 4);
        // The vector index is spliced as before.
        let col = merged
            .vec()
            .expect("vector index")
            .vector_columns_config()
            .next()
            .expect("column");
        assert_eq!(col.n_docs, 4);
    }

    /// Tombstones drop rows from the merged Parquet body, so the spliced
    /// vector index must drop the same rows: every surviving vector has to
    /// resolve to its own row's `_id`, and a deleted vector must not come
    /// back. Regression: the splice copied every vector row and offset later
    /// inputs by the surviving row count, so ids after a delete pointed at
    /// the wrong rows, or past the last row when the last input had deletes.
    #[tokio::test]
    async fn sq8_merge_drops_tombstoned_vectors_with_their_rows() {
        const DIM: usize = 16;
        /// Probe every cluster, so only the doc-id mapping decides the hit.
        const ALL_PROBES: usize = 64;
        const RERANK_MULT: usize = 100;
        /// The axes are orthogonal, so a self-match and a hit on another axis
        /// score a full cosine apart; half of that separates them.
        const MIN_SCORE_GAP: f32 = 0.5;
        // r1: id 10 on axis 0, id 11 on axis 1. r2: id 20 on axis 2, id 21 on axis 3.
        const IDS: [(usize, i128); 4] = [(0, 10), (1, 11), (2, 20), (3, 21)];

        let make_file = |codec: RerankCodec, id0: u64, axis0: usize| {
            let opts = BuilderOptions::new(
                schema_with_fts(),
                "doc_id",
                vec![],
                vec![default_vector_config("emb", 7).with_rerank_codec(codec)],
            );
            let mut b = SuperfileBuilder::new(opts).expect("new SuperfileBuilder");
            let batch = RecordBatch::try_new(
                b.opts.schema.clone(),
                vec![
                    Arc::new(decimal128_ids(vec![id0, id0 + 1])),
                    Arc::new(LargeStringArray::from(vec!["a", "b"])),
                    Arc::new(LargeStringArray::from(vec!["c", "d"])),
                ],
            )
            .expect("batch");
            // Each row's vector is a unit axis, so a self-query has one exact hit.
            let mut v = vec![0.0f32; 2 * DIM];
            v[axis0] = 1.0;
            v[DIM + axis0 + 1] = 1.0;
            b.add_batch(&batch, &[v.as_slice()]).expect("add_batch");
            Arc::new(SuperfileReader::open(Bytes::from(b.finish().expect("finish"))).expect("open"))
        };

        for codec in [
            RerankCodec::Sq16,
            RerankCodec::Sq16Adaptive,
            RerankCodec::Sq8Residual,
            RerankCodec::Sq8FixedResidual,
        ] {
            // Delete the first row of the first input (later rows of that
            // input shift onto the next one), then of the last input (its
            // later rows shift past the end).
            for (r1_deleted, r2_deleted, deleted_id) in
                [(&[0u32][..], &[][..], 10i128), (&[], &[0], 20)]
            {
                let case = format!("{codec:?}, deleted _id {deleted_id}");
                let (merged_bytes, stats) = SuperfileBuilder::build_from_sq8_ivf_readers(&[
                    (make_file(codec, 10, 0), tombstones(r1_deleted)),
                    (make_file(codec, 20, 2), tombstones(r2_deleted)),
                ])
                .expect("sq8 merge with a tombstoned input");
                assert_eq!(stats.n_docs, 3, "{case}");

                let merged = SuperfileReader::open(Bytes::from(merged_bytes)).expect("open merged");
                assert_eq!(
                    merged.n_docs(),
                    3,
                    "{case}: merged Parquet keeps the 3 live rows"
                );
                let vec_reader = merged.vec().expect("vector index present");
                let col = vec_reader
                    .vector_columns_config()
                    .next()
                    .expect("has column");
                assert_eq!(
                    col.n_docs, 3,
                    "{case}: vector index keeps the same 3 live rows"
                );

                let full = merged.get_record_batch(None).expect("full batch");
                let idx = full.schema().index_of("doc_id").expect("doc_id column");
                let ids = full
                    .column(idx)
                    .as_any()
                    .downcast_ref::<Decimal128Array>()
                    .expect("decimal ids");

                let mut self_score = None;
                let mut deleted_score = None;
                for (axis, id) in IDS {
                    let mut query = vec![0.0f32; DIM];
                    query[axis] = 1.0;
                    let hits = vec_reader
                        .search("emb", &query, 1, ALL_PROBES, RERANK_MULT)
                        .await
                        .expect("vector search on merged superfile");
                    let (local, score) = *hits.first().expect("one hit");
                    let local = local as usize;
                    assert!(
                        local < ids.len(),
                        "{case}: hit {local} is past the last Parquet row"
                    );
                    if id == deleted_id {
                        deleted_score = Some(score);
                    } else {
                        self_score = Some(score);
                        assert_eq!(
                            ids.value(local),
                            id,
                            "{case}: axis-{axis} vector must resolve to its own row's _id"
                        );
                    }
                }
                // A deleted vector left in the index would self-match its
                // axis, under whatever live row its doc id points at.
                let (self_score, deleted_score) = (
                    self_score.expect("live axes"),
                    deleted_score.expect("deleted axis"),
                );
                assert!(
                    (deleted_score - self_score).abs() > MIN_SCORE_GAP,
                    "{case}: the deleted vector came back (score {deleted_score}, \
                     self-match {self_score})"
                );
            }
        }
    }

    /// A fully tombstoned input contributes no vector rows, and the next
    /// input's rows keep their own `_id`s. With every input tombstoned the
    /// merge is empty (0 docs), which compaction turns into "remove the
    /// inputs, write nothing".
    #[tokio::test]
    async fn sq8_merge_drops_a_fully_tombstoned_input() {
        const ALL_PROBES: usize = 64;
        const RERANK_MULT: usize = 100;
        let opts = BuilderOptions::new(
            schema_with_fts(),
            "doc_id",
            vec![],
            vec![default_vector_config("emb", 7).with_rerank_codec(RerankCodec::Sq16)],
        );
        let dim = opts.vector_columns[0].dim;
        // Rows `id0` and `id0 + 1` on unit axes `axis0` and `axis0 + 1`.
        let make_file = |id0: u64, axis0: usize| {
            let mut b = SuperfileBuilder::new(opts.clone()).expect("new SuperfileBuilder");
            let batch = RecordBatch::try_new(
                b.opts.schema.clone(),
                vec![
                    Arc::new(decimal128_ids(vec![id0, id0 + 1])),
                    Arc::new(LargeStringArray::from(vec!["a", "b"])),
                    Arc::new(LargeStringArray::from(vec!["c", "d"])),
                ],
            )
            .expect("batch");
            let mut v = vec![0.0f32; 2 * dim];
            v[axis0] = 1.0;
            v[dim + axis0 + 1] = 1.0;
            b.add_batch(&batch, &[v.as_slice()]).expect("add_batch");
            Arc::new(SuperfileReader::open(Bytes::from(b.finish().expect("finish"))).expect("open"))
        };

        let (merged_bytes, stats) = SuperfileBuilder::build_from_sq8_ivf_readers(&[
            (make_file(10, 0), tombstones(&[0, 1])),
            (make_file(20, 2), None),
        ])
        .expect("sq8 merge with a fully tombstoned input");
        assert_eq!(stats.n_docs, 2);
        let merged = SuperfileReader::open(Bytes::from(merged_bytes)).expect("open merged");
        let vec_reader = merged.vec().expect("vector index present");
        let col = vec_reader
            .vector_columns_config()
            .next()
            .expect("has column");
        assert_eq!(
            col.n_docs, 2,
            "vector index keeps only the live input's rows"
        );
        let full = merged.get_record_batch(None).expect("full batch");
        let idx = full.schema().index_of("doc_id").expect("doc_id column");
        let ids = full
            .column(idx)
            .as_any()
            .downcast_ref::<Decimal128Array>()
            .expect("decimal ids");
        for (axis, want_id) in [(2usize, 20i128), (3, 21)] {
            let mut query = vec![0.0f32; dim];
            query[axis] = 1.0;
            let hits = vec_reader
                .search("emb", &query, 1, ALL_PROBES, RERANK_MULT)
                .await
                .expect("vector search on merged superfile");
            let local = hits.first().expect("one hit").0 as usize;
            assert_eq!(
                ids.value(local),
                want_id,
                "axis-{axis} vector must resolve to its own row's _id"
            );
        }

        let (merged_bytes, stats) = SuperfileBuilder::build_from_sq8_ivf_readers(&[
            (make_file(10, 0), tombstones(&[0, 1])),
            (make_file(20, 2), tombstones(&[0, 1])),
        ])
        .expect("an all-deleted merge is not an error");
        assert_eq!(stats.n_docs, 0);
        assert!(merged_bytes.is_empty(), "nothing to write");
    }

    /// SQL-shaped tables carry FTS text columns *and* an Sq8 vector column.
    /// Compaction must take the Sq8 byte-splice path while still rebuilding
    /// the FTS blob from the scalar Parquet rows (regression: optimize on
    /// the SQL bench panicked with BatchSchemaMismatch / empty FTS).
    #[tokio::test]
    async fn sq8_fts_sql_shaped_merge_rebuilds_fts() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("doc_id", DataType::Decimal128(38, 0), false),
            Field::new("title", DataType::LargeUtf8, false),
            Field::new("bucket", DataType::LargeUtf8, false),
            Field::new("key", DataType::LargeUtf8, false),
            Field::new("category", DataType::LargeUtf8, false),
            Field::new("rating", DataType::Int64, false),
        ]));
        let fts = vec![
            FtsConfig::new("title"),
            FtsConfig::new("bucket"),
            FtsConfig::new("key"),
            FtsConfig::new("category"),
        ];
        let sq8_opts = BuilderOptions::new(
            schema.clone(),
            "doc_id",
            fts,
            vec![default_vector_config("emb", 7).with_rerank_codec(RerankCodec::Sq8Residual)],
        );

        let make_file = |id0: u64, title: &str| {
            let mut b = SuperfileBuilder::new(sq8_opts.clone()).expect("new SuperfileBuilder");
            let ids = decimal128_ids(vec![id0, id0 + 1]);
            let batch = RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(ids),
                    Arc::new(LargeStringArray::from(vec![title, "other"])),
                    Arc::new(LargeStringArray::from(vec!["b0", "b1"])),
                    Arc::new(LargeStringArray::from(vec!["k0", "k1"])),
                    Arc::new(LargeStringArray::from(vec!["cat", "dog"])),
                    Arc::new(Int64Array::from(vec![1i64, 2])),
                ],
            )
            .expect("batch");
            let mut v: Vec<f32> = vec![0.0; 32];
            v[0] = 1.0;
            v[16 + 1] = 1.0;
            b.add_batch(&batch, &[v.as_slice()]).expect("add_batch");
            Bytes::from(b.finish().expect("finish"))
        };

        let r1 = Arc::new(SuperfileReader::open(make_file(10, "hellozzz")).expect("open"));
        let r2 = Arc::new(SuperfileReader::open(make_file(20, "worldzzz")).expect("open"));

        // Source FTS must find the planted term before we blame the merge.
        let src_hits = r1
            .fts()
            .expect("source FTS")
            .search("title", &["hellozzz"], 10, BoolMode::Or)
            .await
            .expect("source bm25");
        assert_eq!(src_hits.len(), 1, "source superfile should index hellozzz");

        // Parquet round-trip must keep reader.schema() aligned with the
        // RecordBatch schema `build_from_sq8_ivf_readers` feeds in.
        let batch = r1.get_record_batch(None).expect("get_record_batch");
        assert_eq!(
            batch.schema().fields(),
            r1.schema().fields(),
            "eager open: batch schema must equal reader.schema()"
        );

        let (merged_bytes, stats) =
            SuperfileBuilder::build_from_sq8_ivf_readers(&[(Arc::clone(&r1), None), (r2, None)])
                .expect("sq8+fts SQL-shaped merge");
        assert_eq!(stats.n_docs, 4);

        let merged = SuperfileReader::open(Bytes::from(merged_bytes)).expect("open merged");
        let fts = merged.fts().expect("merged FTS present");
        let hits = fts
            .search("title", &["hellozzz"], 10, BoolMode::Or)
            .await
            .expect("bm25 after sq8 merge");
        assert!(
            !hits.is_empty(),
            "FTS must be rebuilt during Sq8 merge, got no hits for planted term"
        );
    }

    /// Sq8 byte-splice merge with an index-only FTS column: there is no
    /// Parquet text to rebuild from, so the merge must carry the inputs'
    /// prebuilt postings — a regression here shows as an empty index.
    #[tokio::test]
    async fn sq8_merge_carries_unstored_fts_postings() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("doc_id", DataType::Decimal128(38, 0), false),
            Field::new("title", DataType::LargeUtf8, false),
            Field::new("body", DataType::LargeUtf8, false),
        ]));
        let fts = vec![
            FtsConfig::new("title"),
            FtsConfig::new("body").stored(false),
        ];
        let sq8_opts = BuilderOptions::new(
            schema.clone(),
            "doc_id",
            fts,
            vec![default_vector_config("emb", 7).with_rerank_codec(RerankCodec::Sq8Residual)],
        );
        let make_file = |id0: u64, body: &str| {
            let mut b = SuperfileBuilder::new(sq8_opts.clone()).expect("new SuperfileBuilder");
            let ids = decimal128_ids(vec![id0, id0 + 1]);
            let batch = RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(ids),
                    Arc::new(LargeStringArray::from(vec!["alpha", "gamma"])),
                    Arc::new(LargeStringArray::from(vec![body, "filler text"])),
                ],
            )
            .expect("batch");
            let mut v: Vec<f32> = vec![0.0; 32];
            v[0] = 1.0;
            v[16 + 1] = 1.0;
            b.add_batch(&batch, &[v.as_slice()]).expect("add_batch");
            Bytes::from(b.finish().expect("finish"))
        };
        let r1 = Arc::new(SuperfileReader::open(make_file(10, "hellozzz")).expect("open"));
        let r2 = Arc::new(SuperfileReader::open(make_file(20, "worldzzz")).expect("open"));
        assert!(
            r1.schema().index_of("body").is_err(),
            "index-only column stays out of the source Parquet body"
        );

        let (merged_bytes, stats) =
            SuperfileBuilder::build_from_sq8_ivf_readers(&[(Arc::clone(&r1), None), (r2, None)])
                .expect("sq8 merge with an index-only column");
        assert_eq!(stats.n_docs, 4);

        let merged = SuperfileReader::open(Bytes::from(merged_bytes)).expect("open merged");
        assert!(merged.schema().index_of("body").is_err());
        // r1 rows land at merged-local 0..2, r2 at 2..4.
        let hits = merged
            .bm25_hits_async("body", "worldzzz", 10, BoolMode::Or)
            .await
            .expect("bm25 on carried index-only column");
        assert_eq!(
            hits.iter().map(|(d, _)| d.get()).collect::<Vec<_>>(),
            vec![2]
        );
        // The stored column carried too (the same feed serves both).
        let hits = merged
            .bm25_hits_async("title", "gamma", 10, BoolMode::Or)
            .await
            .expect("bm25 on carried stored column");
        assert_eq!(
            hits.iter().map(|(d, _)| d.get()).collect::<Vec<_>>(),
            vec![1, 3]
        );
    }

    #[tokio::test]
    async fn build_from_readers_bm25_params_preserved_by_new_from_reader() {
        // Same failure shape as the codec case below: dropping the pair in
        // `new_from_reader` would rebake the merged file's block-max bounds
        // at the standard values while the source kept its own, so one
        // column would score two ways depending on which superfile a
        // document landed in — and a compaction, not any user action,
        // would be what changed the ranking.
        let opts = BuilderOptions::new(
            schema_with_fts(),
            "doc_id",
            vec![FtsConfig::new("title").bm25(1.4, 0.6)],
            vec![],
        );
        let mut b = SuperfileBuilder::new(opts).expect("new SuperfileBuilder");
        let schema = b.opts.schema.clone();
        b.add_batch(&batch_two_rows(&schema), &[])
            .expect("add_batch");
        let source_bytes = b.finish().expect("finish builder");

        let reader = SuperfileReader::open(Bytes::from(source_bytes)).expect("open reader");
        let source_pair = reader
            .fts()
            .expect("fts index")
            .fts_columns_config()
            .next()
            .expect("has column")
            .params;
        assert_eq!(source_pair, bm25::Bm25Params::new(1.4, 0.6));

        let (merged_bytes, _stats) =
            SuperfileBuilder::build_from_readers(&[(Arc::new(reader), empty_bitmap())])
                .expect("build_from_readers");
        let merged = SuperfileReader::open(Bytes::from(merged_bytes)).expect("open merged");
        let merged_pair = merged
            .fts()
            .expect("fts index")
            .fts_columns_config()
            .next()
            .expect("has column")
            .params;
        assert_eq!(
            merged_pair, source_pair,
            "the declared pair must survive a rebuild, or compaction silently rescores the column"
        );
    }

    #[tokio::test]
    async fn build_from_readers_analysis_chain_preserved_by_new_from_reader() {
        // Same failure shape as the pair above, one layer nastier.
        // `new_from_reader` rebuilds a column's analyzer from
        // `tokenizer.name()`, and for a chained column that name is the
        // whole chain. Drop a filter there and the merged file's
        // postings are re-tokenized *unfiltered* while the source's
        // were filtered — so a compaction, not any user action, would
        // change which terms exist. (In practice the merge's own
        // carry-compatibility check would reject the mismatch first,
        // which turns the bug into a permanently failing background
        // compaction rather than wrong answers — still a bug, and one
        // nothing else here would catch.)
        let opts = BuilderOptions::new(
            schema_with_fts(),
            "doc_id",
            vec![
                FtsConfig::new("title")
                    .stopwords(Stopwords::English)
                    .stemmer(Stemmer::English)
                    .positions(true),
            ],
            vec![],
        );
        // The derived identity the reader will report for that column.
        let chain = chain_name(Analyzer::Standard, Stopwords::English, Stemmer::English);
        let mut b = SuperfileBuilder::new(opts).expect("new SuperfileBuilder");
        let schema = b.opts.schema.clone();
        b.add_batch(&batch_two_rows(&schema), &[])
            .expect("add_batch");
        let source_bytes = b.finish().expect("finish builder");

        let reader = SuperfileReader::open(Bytes::from(source_bytes)).expect("open reader");
        let source_cfg = reader
            .fts()
            .expect("fts index")
            .fts_columns_config()
            .next()
            .expect("has column");
        assert_eq!(source_cfg.tokenizer.name(), chain);
        assert_eq!(source_cfg.stopwords, Stopwords::English);
        assert_eq!(source_cfg.stemmer, Stemmer::English);
        assert!(source_cfg.positions, "positions must reach the built file");

        let (merged_bytes, _stats) =
            SuperfileBuilder::build_from_readers(&[(Arc::new(reader), empty_bitmap())])
                .expect("build_from_readers");
        let merged = SuperfileReader::open(Bytes::from(merged_bytes)).expect("open merged");
        let merged_cfg = merged
            .fts()
            .expect("fts index")
            .fts_columns_config()
            .next()
            .expect("has column");
        assert_eq!(
            merged_cfg.tokenizer.name(),
            chain,
            "the analysis chain must survive a rebuild, or compaction \
             silently re-tokenizes the column"
        );
        assert_eq!(
            (merged_cfg.stopwords, merged_cfg.stemmer),
            (Stopwords::English, Stemmer::English),
            "the filter components must survive too — the derived name is \
             not something a rebuild can parse back"
        );
        assert!(
            merged_cfg.positions,
            "the positions flag must survive a rebuild too"
        );
    }

    #[tokio::test]
    async fn build_from_readers_fp32_codec_preserved_by_new_from_reader() {
        // new_from_reader previously omitted .with_rerank_codec, so an Fp32 source
        // produced a Sq8 merged output.  After the fix the codec round-trips exactly.
        let fp32_opts = BuilderOptions::new(
            schema_with_fts(),
            "doc_id",
            vec![],
            vec![default_vector_config("emb", 7)], // Fp32 is the default_vector_config codec
        );
        let mut b = SuperfileBuilder::new(fp32_opts).expect("new SuperfileBuilder");
        let schema = b.opts.schema.clone();
        let batch = batch_two_rows(&schema);
        let mut v: Vec<f32> = vec![0.0; 32];
        v[0] = 1.0;
        v[16 + 1] = 1.0;
        b.add_batch(&batch, &[v.as_slice()]).expect("add_batch");
        let source_bytes = b.finish().expect("finish builder");

        let reader = SuperfileReader::open(Bytes::from(source_bytes)).expect("open reader");
        let (merged_bytes, stats) =
            SuperfileBuilder::build_from_readers(&[(Arc::new(reader), empty_bitmap())])
                .expect("build_from_readers");
        assert_eq!(stats.n_docs, 2);

        let merged = SuperfileReader::open(Bytes::from(merged_bytes)).expect("open merged reader");

        // Fp32 codec must survive the round-trip through new_from_reader.
        let col = merged
            .vec()
            .expect("vector index")
            .vector_columns_config()
            .next()
            .expect("has column");
        assert_eq!(
            col.rerank_codec,
            RerankCodec::Fp32,
            "build_from_readers must preserve Fp32 codec from source superfile"
        );

        // Search must still work on the Fp32 merged output.
        let mut query = vec![0.0f32; 16];
        query[0] = 1.0;
        let hits = merged
            .vec()
            .expect("vector reader")
            .search("emb", &query, 1, 4, 100)
            .await
            .expect("vector search on merged Fp32 superfile");
        assert!(!hits.is_empty());
        assert_eq!(hits[0].0, 0, "top hit for axis-0 query must be doc 0");
    }

    #[test]
    fn debug_and_set_fts_spill_threshold() {
        const FORCE_SPILL_THRESHOLD: usize = 1;
        let mut b = SuperfileBuilder::new(opts_minimal()).expect("new SuperfileBuilder");
        // A 1-byte threshold forces the FTS column onto the spill path;
        // reaches the `Some(fb)` branch since opts_minimal registers a
        // column. (Zero is rejected by the FtsBuilder.)
        b.set_fts_spill_threshold_bytes(FORCE_SPILL_THRESHOLD);

        let rendered = format!("{b:?}");
        assert!(
            rendered.contains("SuperfileBuilder"),
            "debug output names the struct: {rendered}"
        );
        assert!(
            rendered.contains("n_fts_columns"),
            "debug output lists fts columns: {rendered}"
        );
    }

    /// Build one multi-cell packed superfile for merge tests; each spec is
    /// `(cell_id, n_rows, fine n_cent)`.
    fn pack_cells_superfile_with_codec(
        id_base: i128,
        cells: &[(u32, usize, usize)],
        rerank_codec: RerankCodec,
    ) -> Arc<SuperfileReader> {
        pack_cells_superfile_with_codec_dim(id_base, cells, rerank_codec, 16)
    }

    /// `n` rows of cell `cell`, stable id `id_base + cell * 100 + i`, all
    /// in cluster 0 with codes that differ per row.
    fn sq8_cell_rows(
        id_base: i128,
        cell: u32,
        n: usize,
        rerank_codec: RerankCodec,
        dim: usize,
    ) -> Vec<MaterializedIvfRow> {
        let (scale, offset): (Arc<[f32]>, Arc<[f32]>) =
            if rerank_codec == RerankCodec::Sq8FixedResidual {
                (
                    Arc::from(vec![SQ8_FIXED_SCALE; dim]),
                    Arc::from(vec![SQ8_FIXED_OFFSET; dim]),
                )
            } else {
                (Arc::from(vec![1.0f32; dim]), Arc::from(vec![0.0f32; dim]))
            };
        (0..n)
            .map(|i| {
                let local = i as u32;
                let stable_id = id_base + (cell as i128) * 100 + local as i128;
                let mut codes = vec![0u8; dim];
                codes[0] = (cell as u8).wrapping_add(i as u8);
                MaterializedIvfRow {
                    local_doc_id: local,
                    stable_id,
                    cluster: 0,
                    rabitq_code: vec![0u8; dim.div_ceil(8)],
                    encoded: EncodedCellRow {
                        stable_id,
                        rerank_codec,
                        scale: Arc::clone(&scale),
                        offset: Arc::clone(&offset),
                        codes,
                        residuals: vec![0u8; dim],
                        norm_sq: Some(1.0),
                    },
                }
            })
            .collect()
    }

    fn pack_cells_superfile_with_codec_dim(
        id_base: i128,
        cells: &[(u32, usize, usize)],
        rerank_codec: RerankCodec,
        dim: usize,
    ) -> Arc<SuperfileReader> {
        let make_cfg = || VectorConfig {
            column: "emb".into(),
            dim,
            rot_seed: 1,
            metric: if rerank_codec == RerankCodec::Sq8FixedResidual {
                Metric::Cosine
            } else {
                Metric::L2Sq
            },
            rerank_codec,
            provided_centroids: None,
        };
        let mut ids: Vec<i128> = Vec::new();
        let mut packed = Vec::with_capacity(cells.len());
        for &(cell_id, n_rows, n_cent) in cells {
            let rows = sq8_cell_rows(id_base, cell_id, n_rows, rerank_codec, dim);
            ids.extend(rows.iter().map(|r| r.stable_id));
            let sub = build_merged_subsection_from_materialized(make_cfg(), n_cent, rows)
                .expect("cell subsection");
            packed.push((cell_id, sub));
        }

        let schema = Arc::new(Schema::new(vec![Field::new(
            "doc_id",
            DataType::Decimal128(38, 0),
            false,
        )]));
        let id_array = Decimal128Array::from_iter_values(ids.iter().copied())
            .with_precision_and_scale(38, 0)
            .expect("decimal");
        let batch =
            RecordBatch::try_new(schema.clone(), vec![Arc::new(id_array) as Arc<dyn Array>])
                .expect("batch");
        let opts = BuilderOptions::new(schema, "doc_id", vec![], vec![make_cfg()])
            .with_vector_layout(VectorLayout::MultiCellIvf);
        let mut b = SuperfileBuilder::new(opts).expect("builder");
        b.add_batch_ids_only(&batch).expect("ids");
        b.set_prebuilt_multi_cell_ivfs(packed).expect("pack");
        let bytes = b.finish().expect("finish");
        Arc::new(SuperfileReader::open(Bytes::from(bytes)).expect("open"))
    }

    fn pack_cells_superfile(id_base: i128, cells: &[(u32, usize, usize)]) -> Arc<SuperfileReader> {
        pack_cells_superfile_with_codec(id_base, cells, RerankCodec::Sq8Residual)
    }

    /// Two cells (3 + 2 rows), both at fine width 2 — the common shape.
    fn pack_two_cell_superfile(id_base: i128) -> Arc<SuperfileReader> {
        pack_cells_superfile(id_base, &[(0, 3, 2), (1, 2, 2)])
    }

    fn rerank_payloads(reader: &SuperfileReader) -> HashMap<i128, Vec<u8>> {
        let rows = bridge_sync_to_async(
            reader
                .vec()
                .expect("vector reader")
                .materialized_index_rows_async("emb"),
        )
        .expect("materialized rows")
        .expect("index column present");
        rows.into_iter()
            .map(|row| {
                let mut payload = row.encoded.codes;
                payload.extend_from_slice(&row.encoded.residuals);
                (row.stable_id, payload)
            })
            .collect()
    }

    /// ManifestSnapshot / prepare path must publish the concatenated flat centroid
    /// directory (sum of per-cell `n_cent`), not only the first packed cell.
    /// Otherwise global nprobe only ever scores one cell per shard.
    #[test]
    fn packed_superfile_cluster_summary_covers_all_cells() {
        let sf = pack_two_cell_superfile(1_000);
        let v = sf.vec().expect("vec");
        assert_eq!(v.packed_cell_ids(), &[0, 1]);
        let per_cell: Vec<u32> = v.vector_columns_config().map(|c| c.n_cent).collect();
        assert_eq!(per_cell.len(), 2);
        let (flat_n_cent, dim, centroids, counts) =
            v.cluster_centroids("emb").expect("flat centroids");
        assert_eq!(dim, 16);
        assert_eq!(
            flat_n_cent,
            per_cell.iter().sum::<u32>(),
            "flat n_cent must equal sum of packed cell n_cent ({per_cell:?})"
        );
        assert_eq!(counts.len(), flat_n_cent as usize);
        assert_eq!(centroids.len(), (flat_n_cent as usize) * 16);
        // First-cell-only would equal per_cell[0]; that is the recall cliff.
        assert!(
            flat_n_cent > per_cell[0],
            "flat n_cent={flat_n_cent} collapsed to first cell n_cent={}",
            per_cell[0]
        );
    }

    /// The merged superfile of `inputs` whose rows are their surviving rows
    /// in the order `gather` gives, `(input, file row)` each, written under
    /// the decode window this thread is in.
    fn gathered_merge(
        inputs: &[(Arc<SuperfileReader>, Option<Arc<RoaringBitmap>>)],
        gather: Vec<(u32, u32)>,
        row_group_size: usize,
    ) -> (Vec<u8>, SuperfileStats) {
        let merge_inputs = same_shape_inputs(inputs);
        let mut base = BuilderOptions::new_from_reader(&merge_inputs[0].reader);
        base.row_group_size = row_group_size;
        let opts = merge_builder_opts(&merge_inputs, base).expect("merge options");
        let builder = SuperfileBuilder::new(opts).expect("builder");
        let mut rows_of: Vec<Vec<Option<RowId>>> = merge_inputs
            .iter()
            .map(|input| vec![None; input.reader.n_docs() as usize])
            .collect();
        for (row, &(i, file_row)) in gather.iter().enumerate() {
            rows_of[i as usize][file_row as usize] = Some(RowId::new(row as u32));
        }
        let n = gather.len() as u32;
        let mut out = Vec::new();
        let stats = SuperfileBuilder::merge_rows_to(
            builder,
            &merge_inputs,
            rows_of,
            n,
            PostingMerge::TermByTerm,
            MergeRows::Gathered(gather),
            &mut out,
        )
        .expect("gathered merge");
        (out, stats)
    }

    /// A merge whose rows are its inputs' surviving rows in an order of
    /// their own, as a multi-cell merge orders them by cell, writes exactly
    /// those rows in exactly that order, whatever its window and row
    /// groups: a field at a time or all at once, the order scattering every
    /// group over every input; and the same stats, full-text index and
    /// stable ids under a narrow window as under the default one.
    #[test]
    fn a_gathered_merge_writes_its_rows_in_the_order_it_is_given() {
        const CASES: u64 = 12;
        for case in 0..CASES {
            let mut rng = StdRng::seed_from_u64(case);
            let sizes: Vec<u32> = (0..rng.random_range(1..=WINDOW_MAX_INPUTS))
                .map(|_| rng.random_range(1..=WINDOW_MAX_DOCS))
                .collect();
            let deletes: Vec<Vec<u32>> = sizes
                .iter()
                .map(|&docs| (0..docs).filter(|_| rng.random_bool(0.2)).collect())
                .collect();
            let delete_refs: Vec<&[u32]> = deletes.iter().map(Vec::as_slice).collect();
            let inputs = merge_inputs_of_sizes(&sizes, false, &delete_refs, sorted_merge_docs);
            let mut gather: Vec<(u32, u32)> = Vec::new();
            let mut expected: Vec<RecordBatch> = Vec::new();
            for (i, (reader, deleted)) in inputs.iter().enumerate() {
                let rows = reader.get_record_batch(None).expect("input rows");
                for row in 0..rows.num_rows() as u32 {
                    if deleted.as_ref().is_none_or(|d| !d.contains(row)) {
                        gather.push((i as u32, row));
                    }
                }
                expected.push(rows);
            }
            // A seeded shuffle of the surviving rows.
            for k in (1..gather.len()).rev() {
                gather.swap(k, rng.random_range(0..=k));
            }
            if gather.is_empty() {
                continue;
            }
            let picked: Vec<RecordBatch> = gather
                .iter()
                .map(|&(i, row)| expected[i as usize].slice(row as usize, 1))
                .collect();
            let want = concat_batches(&expected[0].schema(), &picked).expect("expected rows");
            let window = DecodeWindow {
                batch_bytes: rng.random_range(1..=WINDOW_MAX_BATCH_BYTES),
                ahead_bytes: rng.random_range(1..=WINDOW_MAX_AHEAD_BYTES),
                held_group_bytes: rng.random_range(1..=WINDOW_MAX_HELD_BYTES),
                pass_fields: rng.random_range(1..=WINDOW_MAX_PASS_FIELDS),
            };
            let group = WINDOW_ROW_GROUP_ROWS[rng.random_range(0..WINDOW_ROW_GROUP_ROWS.len())];
            let label = format!("case {case}: sizes {sizes:?}, window {window:?}");
            let narrow =
                with_decode_window(window, || gathered_merge(&inputs, gather.clone(), group));
            let wide = gathered_merge(&inputs, gather.clone(), group);
            let merged = assert_same_merge(narrow, wide, &label).expect("rows");
            assert_eq!(
                merged.get_record_batch(None).expect("rows"),
                want,
                "{label}"
            );
        }
    }

    /// The rows a multi-cell merge orders are found by their stable ids,
    /// so two surviving rows sharing one is refused rather than one of
    /// them dropped; where refusing is not asked for, as for the hidden
    /// index whose split cells and their replacements share ids, the
    /// first row holding an id keeps it.
    #[test]
    fn stable_id_locations_refuse_an_id_two_rows_share() {
        let opts = sorted_merge_opts(false);
        let docs = sorted_merge_docs(0, 0, 3);
        let inputs = same_shape_inputs(&[
            (merge_input(&opts, 0, &docs), None),
            (merge_input(&opts, 0, &docs), None),
        ]);
        let err = stable_id_locations(&inputs, &opts.id_column, true).expect_err("duplicate ids");
        assert!(
            matches!(err, BuildError::VectorSchemaMismatch(ref m) if m.contains("duplicate")),
            "got {err:?}"
        );
        let mut first = stable_id_locations(&inputs, &opts.id_column, false).expect("first claims");
        assert_eq!(first.len(), 3);
        let ids: Vec<i128> = first
            .rows
            .iter()
            .map(|&(hi, lo, ..)| (i128::from(hi) << 64) | i128::from(lo))
            .collect();
        assert!(
            ids.iter()
                .all(|&id| first.claim(id).is_some_and(|(i, _)| i == 0)),
            "the first input keeps them"
        );
        let unique = stable_id_locations(&inputs[..1], &opts.id_column, true).expect("locations");
        assert_eq!(unique.len(), 3);
    }

    /// What a row of an input decodes to counts a column the input's file
    /// stores under another name: the file's bytes per column are keyed by
    /// the names it stores them under, which a gathered merge sizes its
    /// passes and its reads by.
    #[test]
    fn an_input_counts_a_column_it_stores_under_another_name() {
        use crate::supertable::schema::{PhysicalSchema, TableSchema};

        let opts = sorted_merge_opts(false);
        let reader = merge_input(&opts, 0, &sorted_merge_docs(0, 0, 3));
        let table = TableSchema::from_user_schema(&Schema::new(vec![
            Field::new("title", DataType::LargeUtf8, true),
            Field::new("body", DataType::LargeUtf8, true),
        ]));
        let text = |name: &str, id: u32| {
            with_field_id(&Field::new(name, DataType::LargeUtf8, true), FieldId(id))
        };
        // The file was written when `title` was called `headline`.
        let physical = PhysicalSchema::of_stored_schema(&Schema::new(vec![
            with_field_id(&TableSchema::id_field("doc_id"), FieldId::ID_COLUMN),
            text("headline", 1),
            text("body", 2),
        ]));
        let mut input = MergeInput::same_shape(reader, None);
        input.adapter = Some(FileSchemaMap::new(&table, "doc_id", &physical));
        let values = HashMap::from([("headline".to_string(), 1_000), ("body".to_string(), 10)]);
        let title = Schema::new(vec![Field::new("title", DataType::LargeUtf8, true)]);
        assert_eq!(
            input.stored_row_bytes(&values, &title),
            null_row_bytes(&title) + 1_000,
            "the renamed column's bytes are counted"
        );
        let both = Schema::new(vec![
            Field::new("title", DataType::LargeUtf8, true),
            Field::new("body", DataType::LargeUtf8, true),
        ]);
        assert_eq!(
            input.stored_row_bytes(&values, &both),
            null_row_bytes(&both) + 1_010
        );
    }

    /// A row without a vector keeps its row and gets no posting: the one
    /// posting names the row that has a vector, and a decoded merge carries
    /// the same pattern across.
    #[test]
    fn rows_without_a_vector_have_no_posting_and_merge_as_such() {
        let opts = BuilderOptions::new(
            schema_with_fts(),
            "doc_id",
            vec![FtsConfig::new("title")],
            vec![default_vector_config("emb", 7)],
        );
        let mut b = SuperfileBuilder::new(opts.clone()).expect("new SuperfileBuilder");
        let schema = b.opts.schema.clone();
        let batch = batch_two_rows(&schema);
        // Row 0 has no vector (its slot is filler); row 1 has one.
        let mut v: Vec<f32> = vec![f32::NAN; 32];
        v[16..].fill(0.0);
        v[16 + 1] = 1.0;
        let nulls = NullBuffer::from(vec![false, true]);
        b.add_batch_with_nulls(&batch, &[v.as_slice()], &[Some(&nulls)])
            .expect("add_batch_with_nulls");
        let reader = SuperfileReader::open(Bytes::from(b.finish().expect("finish"))).expect("open");
        assert_eq!(reader.n_docs(), 2, "both rows are in the body");
        let vectors = reader.vec().expect("vector blob");
        assert_eq!(vectors.n_docs(), 1, "one posting");
        let by_row = vectors
            .get_vectors_for_merge_by_row("emb", 2)
            .expect("vectors by row");
        assert!(by_row[0].is_none(), "row 0 has no posting");
        assert!(by_row[1].is_some(), "row 1's posting is its own row");

        let mut b2 = SuperfileBuilder::new(opts).expect("new SuperfileBuilder");
        b2.add_batch_from_reader(&reader, None)
            .expect("add_batch_from_reader");
        let merged =
            SuperfileReader::open(Bytes::from(b2.finish().expect("finish"))).expect("open");
        assert_eq!(merged.n_docs(), 2);
        let merged_vectors = merged.vec().expect("vector blob");
        assert_eq!(merged_vectors.n_docs(), 1);
        let by_row = merged_vectors
            .get_vectors_for_merge_by_row("emb", 2)
            .expect("vectors by row");
        assert!(
            by_row[0].is_none(),
            "the merge keeps row 0 without a vector"
        );
        assert!(by_row[1].is_some());
    }

    /// A user multi-cell merge puts the rows no cell names after the cells'
    /// rows, and refuses one among its input's rows with a vector: a row
    /// whose posting the cells lost is not written without its vector.
    #[test]
    fn rows_no_cell_names_follow_the_cells_rows_or_are_refused() {
        let ids = [10i128, 11, 12, 13];
        let locations = || {
            let rows = ids
                .iter()
                .enumerate()
                .map(|(row, &id)| {
                    let (hi, lo) = StableIdLocations::halves(id);
                    (hi, lo, 0u32, row as u32)
                })
                .collect();
            StableIdLocations::new(rows, true).expect("unique ids")
        };
        // Rows 0 and 1 have a vector, which the cells name; rows 2 and 3
        // have none.
        let gather =
            gather_cells_then_rows_without_vectors(locations(), &[11, 10], &[2]).expect("gather");
        assert_eq!(gather, vec![(0, 1), (0, 0), (0, 2), (0, 3)]);
        // Row 0 has a vector, but no cell names it: its posting was lost.
        let err = gather_cells_then_rows_without_vectors(locations(), &[11], &[2])
            .expect_err("a row with a vector in no cell");
        assert!(
            matches!(err, BuildError::VectorSchemaMismatch(ref m) if m.contains("in no cell")),
            "got {err:?}"
        );
        // An input whose every row has a vector leaves no row unnamed, the
        // last one included.
        assert!(
            gather_cells_then_rows_without_vectors(locations(), &[10, 11, 12], &[4]).is_err(),
            "the last row's lost posting is refused"
        );
        // A file packed with no vector names no row, and all of its rows
        // follow.
        assert_eq!(
            gather_cells_then_rows_without_vectors(locations(), &[], &[0]).expect("gather"),
            vec![(0, 0), (0, 1), (0, 2), (0, 3)]
        );
        assert!(
            gather_cells_then_rows_without_vectors(locations(), &[99], &[2]).is_err(),
            "an id no row holds is refused"
        );
    }

    /// A multi-cell merge's order names each row by its stable id: ordered
    /// ids as many as the located rows find each its row, in their order,
    /// negative and wide ids among them; an order of another length than
    /// the rows, an id not located, and an id ordered twice are refused.
    #[test]
    fn gather_in_id_order_refuses_an_order_the_rows_do_not_match() {
        let ids = [i128::MIN, -1, 0, 7, i128::from(u64::MAX) + 1, i128::MAX];
        let locations = || {
            let rows = ids
                .iter()
                .enumerate()
                .map(|(row, &id)| {
                    let (hi, lo) = StableIdLocations::halves(id);
                    (hi, lo, (row % 2) as u32, row as u32)
                })
                .collect();
            StableIdLocations::new(rows, true).expect("unique ids")
        };
        let ordered = [7, i128::MAX, -1, i128::MIN, 0, i128::from(u64::MAX) + 1];
        let gather = gather_in_id_order(locations(), &ordered, true).expect("gather");
        let want: Vec<(u32, u32)> = ordered
            .iter()
            .map(|id| {
                let row = ids.iter().position(|x| x == id).expect("located") as u32;
                (row % 2, row)
            })
            .collect();
        assert_eq!(gather, want);
        let refused = |result: Result<Vec<(u32, u32)>, BuildError>, needle: &str| {
            let err = result.expect_err(needle);
            assert!(
                matches!(err, BuildError::VectorSchemaMismatch(ref m) if m.contains(needle)),
                "{needle}: got {err:?}"
            );
        };
        refused(
            gather_in_id_order(locations(), &ordered[..5], true),
            "ordered ids",
        );
        refused(
            gather_in_id_order(locations(), &[7, 8, 0, -1, i128::MIN, i128::MAX], true),
            "missing from scalar rows",
        );
        refused(
            gather_in_id_order(locations(), &[7, 7], false),
            "missing from scalar rows",
        );
        // Without the count check an order may name fewer rows than are
        // located, as the hidden index's does.
        assert_eq!(
            gather_in_id_order(locations(), &[0], false).expect("one row"),
            vec![(0, 2)]
        );
    }

    /// The merged superfile of multi-cell `inputs`, written with
    /// `row_group_size` rows a row group under the decode window this
    /// thread is in.
    fn multi_cell_merge(
        inputs: &[(Arc<SuperfileReader>, Option<Arc<RoaringBitmap>>)],
        row_group_size: usize,
    ) -> (Vec<u8>, SuperfileStats) {
        let merge_inputs = same_shape_inputs(inputs);
        let mut base = BuilderOptions::new_from_reader(&merge_inputs[0].reader);
        base.row_group_size = row_group_size;
        let mut out = Vec::new();
        let stats = SuperfileBuilder::build_from_multi_cell_sq8_ivf_readers_to(
            &merge_inputs,
            &[],
            base,
            &mut out,
        )
        .expect("multi-cell merge");
        (out, stats)
    }

    /// A multi-cell merge, whose rows go in the order its cells give them,
    /// writes under a window of a few rows, a field at a time, what it
    /// writes under the default window: the same rows, row groups, stats,
    /// full-text index and stable ids, and the same cells holding the same
    /// vectors. Each document's vector, text and id are one row's, and its
    /// unique token finds that row: the rows, the text index and the vector
    /// cells agree on one order. With and without deleted rows, which rebuild
    /// the cells rather than splice them.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_multi_cell_merge_in_a_narrow_window_writes_what_a_wide_one_writes() {
        const ROWS_PER_CELL: usize = 40;
        const GROUP_ROWS: usize = 16;
        let a = pack_cells_superfile_with_body(
            1000,
            &[(1, ROWS_PER_CELL, 2), (3, ROWS_PER_CELL, 2)],
            false,
        );
        let b = pack_cells_superfile_with_body(
            2000,
            &[(2, ROWS_PER_CELL, 2), (3, ROWS_PER_CELL, 2)],
            false,
        );
        let deleted: RoaringBitmap = (0..2 * ROWS_PER_CELL as u32).step_by(7).collect();
        for (label, inputs) in [
            (
                "no deletes",
                vec![(Arc::clone(&a), None), (Arc::clone(&b), None)],
            ),
            (
                "deletes",
                vec![
                    (Arc::clone(&a), Some(Arc::new(deleted))),
                    (Arc::clone(&b), None),
                ],
            ),
        ] {
            let (wide_bytes, _) = multi_cell_merge(&inputs, GROUP_ROWS);
            let wide_reader = SuperfileReader::open(Bytes::from(wide_bytes)).expect("open");
            for pass_fields in 1..=2 {
                let window = DecodeWindow {
                    batch_bytes: 256,
                    ahead_bytes: 512,
                    held_group_bytes: 1_024,
                    pass_fields,
                };
                let label = format!("{label}, {pass_fields} fields at a time");
                let narrow = with_decode_window(window, || multi_cell_merge(&inputs, GROUP_ROWS));
                let wide = multi_cell_merge(&inputs, GROUP_ROWS);
                let merged = assert_same_merge(narrow, wide, &label).expect("rows");
                assert!(group_rows(&merged).len() > 1, "{label}: several row groups");
                let (v, wide_v) = (merged.vec().expect("vec"), wide_reader.vec().expect("vec"));
                assert_eq!(v.packed_cell_ids(), wide_v.packed_cell_ids(), "{label}");
                assert_eq!(
                    rerank_payloads(&merged),
                    rerank_payloads(&wide_reader),
                    "{label}"
                );

                let batch = merged.get_record_batch(None).expect("rows");
                let ids = batch
                    .column(0)
                    .as_any()
                    .downcast_ref::<Decimal128Array>()
                    .expect("ids");
                let bodies = batch
                    .column(1)
                    .as_any()
                    .downcast_ref::<LargeStringArray>()
                    .expect("bodies");
                let vectors = bridge_sync_to_async(v.materialized_index_rows_async("emb"))
                    .expect("vector rows")
                    .expect("index column present");
                assert_eq!(vectors.len(), batch.num_rows(), "{label}");
                for vector in &vectors {
                    assert_eq!(
                        ids.value(vector.local_doc_id as usize),
                        vector.stable_id,
                        "{label}: the vector of doc {} is its row's",
                        vector.local_doc_id
                    );
                }
                for row in 0..batch.num_rows() {
                    let sid = ids.value(row);
                    assert!(
                        bodies.value(row).starts_with(&format!("tok{sid} ")),
                        "{label}: row {row} holds the text of {sid}"
                    );
                    let hits = merged
                        .bm25_hits_async("body", &format!("tok{sid}"), 4, BoolMode::Or)
                        .await
                        .expect("search");
                    assert_eq!(
                        hits.iter().map(|(d, _)| d.get()).collect::<Vec<_>>(),
                        vec![row as u32],
                        "{label}: tok{sid} finds row {row}"
                    );
                }
            }
        }
    }

    #[test]
    fn multi_cell_merge_preserves_cell_directory() {
        let a = pack_two_cell_superfile(1_000);
        let b = pack_two_cell_superfile(2_000);
        assert_eq!(a.vec().expect("vec").packed_cell_ids(), &[0, 1]);
        assert_eq!(a.n_docs(), 5);

        let (merged_bytes, stats) =
            SuperfileBuilder::build_from_multi_cell_sq8_ivf_readers(&[(a, None), (b, None)], &[])
                .expect("merge");
        assert_eq!(stats.n_docs, 10);

        let merged = SuperfileReader::open(Bytes::from(merged_bytes)).expect("open merged");
        let v = merged.vec().expect("vec");
        assert!(v.is_multi_cell());
        assert_eq!(v.packed_cell_ids(), &[0, 1]);
        assert_eq!(merged.n_docs(), 10);
        // Each cell merged 3+3 and 2+2 rows respectively.
        let cols: Vec<_> = v.vector_columns_config().collect();
        assert_eq!(cols.len(), 2);
        assert_eq!(cols[0].n_docs, 6);
        assert_eq!(cols[1].n_docs, 4);
    }

    /// Base drain and a small delta drain legitimately pack the same global
    /// cell at different fine widths (fine `n_cent` is sized by packed bytes).
    /// The merge must rebuild such cells from materialized rows instead of
    /// failing the byte-splice `n_cent` equality check — and it re-derives the
    /// fine width from the merged row count, not the widest source, so a small
    /// merged cell collapses to a single fine run (8 rows fit far inside one
    /// fine-run byte target) instead of inheriting the source's 4.
    #[test]
    fn multi_cell_merge_rebuilds_cells_with_mismatched_fine_width() {
        // Cell 0 disagrees on width (4 vs 1). Cell 1 agrees on width, but its
        // fragments were trained apart, so their clusters differ and it rebuilds too.
        let a = pack_cells_superfile(1_000, &[(0, 6, 4), (1, 2, 2)]);
        let b = pack_cells_superfile(2_000, &[(0, 2, 1), (1, 3, 2)]);

        let (merged_bytes, stats) =
            SuperfileBuilder::build_from_multi_cell_sq8_ivf_readers(&[(a, None), (b, None)], &[])
                .expect("merge with mismatched fine n_cent");
        assert_eq!(stats.n_docs, 13);

        let merged = SuperfileReader::open(Bytes::from(merged_bytes)).expect("open merged");
        assert_eq!(merged.n_docs(), 13);
        let v = merged.vec().expect("vec");
        assert_eq!(v.packed_cell_ids(), &[0, 1]);
        let cols: Vec<_> = v.vector_columns_config().collect();
        assert_eq!(cols[0].n_docs, 8); // 6 + 2 rebuilt from materialized rows
        assert_eq!(cols[0].n_cent, 1); // re-derived to the byte target, not max(4,1)
        assert_eq!(cols[1].n_docs, 5); // 2 + 3 rebuilt: same width, different clusters
        assert_eq!(cols[1].n_cent, 1); // re-derived to the byte target
    }

    /// Cells merge together up to the row limit, and one past it merges alone.
    #[test]
    fn parallel_cells_stop_at_the_row_limit() {
        const HALF: usize = PARALLEL_MERGE_MAX_ROWS / 2;
        assert_eq!(parallel_cells([HALF, HALF, 1].into_iter()), 2);
        assert_eq!(parallel_cells([1, 2, 3].into_iter()), 3);
        assert_eq!(
            parallel_cells([PARALLEL_MERGE_MAX_ROWS + 1, 1].into_iter()),
            1
        );
    }

    /// Rows deleted from one cell, on both sides of a read piece's end, are
    /// gone after the merge; every other row of every cell keeps its bytes.
    #[test]
    fn multi_cell_merge_drops_deleted_rows_read_in_pieces() {
        const OTHER_CELL_ROWS: usize = 300;
        let codec = RerankCodec::Sq8FixedResidual;
        let big_rows = RECLUSTER_PIECE_ROWS + OTHER_CELL_ROWS;
        let a = pack_cells_superfile_with_codec(
            1_000_000,
            &[(0, OTHER_CELL_ROWS, 1), (300, big_rows, 4)],
            codec,
        );
        let b = pack_cells_superfile_with_codec(
            2_000_000,
            &[(0, OTHER_CELL_ROWS, 1), (300, OTHER_CELL_ROWS, 1)],
            codec,
        );
        let first_big = OTHER_CELL_ROWS as u32;
        let gone = [
            first_big,
            first_big + RECLUSTER_PIECE_ROWS as u32 - 1,
            first_big + RECLUSTER_PIECE_ROWS as u32,
        ];
        let mut want = rerank_payloads(&a);
        for file_row in gone {
            let id = 1_000_000 + 300 * 100 + i128::from(file_row - first_big);
            assert!(want.remove(&id).is_some(), "row {id} is in the input");
        }
        want.extend(rerank_payloads(&b));

        let deleted = Arc::new(RoaringBitmap::from_iter(gone));
        let (merged_bytes, stats) = SuperfileBuilder::build_from_multi_cell_sq8_ivf_readers(
            &[(a, Some(deleted)), (b, None)],
            &[],
        )
        .expect("merge");
        assert_eq!(stats.n_docs as usize, want.len());
        let merged = SuperfileReader::open(Bytes::from(merged_bytes)).expect("open merged");
        assert_eq!(rerank_payloads(&merged), want);
    }

    /// A cell read in more than one piece is reclustered with every row kept
    /// once, under its own id and with its stored bytes unchanged.
    #[test]
    fn multi_cell_merge_reclusters_a_cell_read_in_pieces() {
        const SECOND_FRAGMENT_ROWS: usize = 300;
        let codec = RerankCodec::Sq8FixedResidual;
        let first_rows = RECLUSTER_PIECE_ROWS + SECOND_FRAGMENT_ROWS;
        let a = pack_cells_superfile_with_codec(1_000_000, &[(0, first_rows, 4)], codec);
        let b = pack_cells_superfile_with_codec(2_000_000, &[(0, SECOND_FRAGMENT_ROWS, 1)], codec);
        let mut want = rerank_payloads(&a);
        want.extend(rerank_payloads(&b));
        assert_eq!(want.len(), first_rows + SECOND_FRAGMENT_ROWS);

        let (merged_bytes, stats) =
            SuperfileBuilder::build_from_multi_cell_sq8_ivf_readers(&[(a, None), (b, None)], &[])
                .expect("merge");
        assert_eq!(stats.n_docs as usize, want.len());
        let merged = SuperfileReader::open(Bytes::from(merged_bytes)).expect("open merged");
        assert_eq!(rerank_payloads(&merged), want);
    }

    /// Regression: two fragments of the SAME cell that agree on fine `n_cent`
    /// take the byte-splice path, which concatenates cluster-i with cluster-i
    /// and emits the *source* fine-cluster count. When their union outgrows the
    /// fine-run byte target the merge must instead re-cluster to the re-derived
    /// width — otherwise the merged cell keeps a too-coarse count, its summary
    /// centroids drift, and cell routing scans far more of the corpus than it
    /// should. Before the fix this byte-spliced to the source width (1) for a
    /// union that needs several fine runs.
    #[test]
    fn multi_cell_merge_resplits_when_union_exceeds_fine_run_target() {
        // A wide vector inflates the per-row stride so a small, fast corpus
        // still crosses the real fine-run byte target.
        let dim = 512usize;
        let codec = RerankCodec::Sq8Residual;
        // Largest row count that still fits one fine run, then a union that
        // spans several runs.
        let rows_per_run = (1..)
            .find(|&n| effective_fine_n_cent(dim, codec, n) > 1)
            .expect("threshold")
            - 1;
        let left_rows = rows_per_run + rows_per_run / 2;
        let right_rows = rows_per_run + rows_per_run / 2;
        let total = left_rows + right_rows;
        // The stored width is the byte target passed through the small-cell cap;
        // at this corpus size the target is well under the cap, so they agree.
        let expected_n_cent = effective_fine_n_cent(dim, codec, total);
        assert!(
            expected_n_cent > 1,
            "test corpus must exceed one fine run (rows_per_run={rows_per_run})"
        );

        // Both fragments pack cell 0 at fine width 1 → same_shape → byte-splice
        // candidate; the union exceeds one run and must be re-clustered.
        let a = pack_cells_superfile_with_codec_dim(1_000, &[(0, left_rows, 1)], codec, dim);
        let b = pack_cells_superfile_with_codec_dim(9_000, &[(0, right_rows, 1)], codec, dim);

        let (merged_bytes, stats) =
            SuperfileBuilder::build_from_multi_cell_sq8_ivf_readers(&[(a, None), (b, None)], &[])
                .expect("merge over-target same-shape cell");
        assert_eq!(stats.n_docs as usize, total);

        let merged = SuperfileReader::open(Bytes::from(merged_bytes)).expect("open merged");
        let v = merged.vec().expect("vec");
        let cols: Vec<_> = v.vector_columns_config().collect();
        assert_eq!(cols.len(), 1);
        assert_eq!(cols[0].n_docs as usize, total);
        assert_eq!(
            cols[0].n_cent as usize, expected_n_cent,
            "merged cell must re-cluster to the byte-target width, not the source width 1"
        );
    }

    #[test]
    fn fixed_multi_cell_mismatched_width_merge_preserves_payloads() {
        let codec = RerankCodec::Sq8FixedResidual;
        let a = pack_cells_superfile_with_codec(1_000, &[(0, 6, 4), (1, 2, 2)], codec);
        let b = pack_cells_superfile_with_codec(2_000, &[(0, 2, 1), (1, 3, 2)], codec);
        let mut expected = rerank_payloads(&a);
        expected.extend(rerank_payloads(&b));
        let (merged_bytes, _) =
            SuperfileBuilder::build_from_multi_cell_sq8_ivf_readers(&[(a, None), (b, None)], &[])
                .expect("fixed mismatch merge");
        let merged = SuperfileReader::open(Bytes::from(merged_bytes)).expect("open fixed merge");
        assert_eq!(rerank_payloads(&merged), expected);
        assert!(
            merged
                .vec()
                .expect("vector reader")
                .vector_columns_config()
                .all(|column| column.rerank_codec == codec)
        );
    }

    #[test]
    fn multi_cell_merge_drops_tombstoned_local_docs() {
        let a = pack_two_cell_superfile(1_000);
        // File-local doc ids: cell0 → 0,1,2; cell1 → 3,4. Drop local 1 and 3.
        let mut deny = RoaringBitmap::new();
        deny.insert(1);
        deny.insert(3);

        let (merged_bytes, _stats) = SuperfileBuilder::build_from_multi_cell_sq8_ivf_readers(
            &[(a, Some(Arc::new(deny)))],
            &[],
        )
        .expect("merge with tombstones");

        let merged = SuperfileReader::open(Bytes::from(merged_bytes)).expect("open");
        assert_eq!(merged.n_docs(), 3);
        let v = merged.vec().expect("vec");
        assert_eq!(v.packed_cell_ids(), &[0, 1]);
        let cols: Vec<_> = v.vector_columns_config().collect();
        assert_eq!(cols[0].n_docs, 2); // kept locals 0,2 from cell0
        assert_eq!(cols[1].n_docs, 1); // kept local 4 from cell1
    }

    #[test]
    fn multi_cell_merge_skips_superseded_cell() {
        let a = pack_two_cell_superfile(1_000); // cell0: 3 docs, cell1: 2 docs
        let b = pack_two_cell_superfile(2_000);
        // Supersede cell 0 in the first input only: its rows live in replacement
        // children elsewhere, so the merge must drop them. The second input's
        // cell 0 and both inputs' cell 1 survive.
        let superseded = [
            std::collections::BTreeSet::from([0u32]),
            std::collections::BTreeSet::new(),
        ];
        let (merged_bytes, stats) = SuperfileBuilder::build_from_multi_cell_sq8_ivf_readers(
            &[(a, None), (b, None)],
            &superseded,
        )
        .expect("merge with superseded cell");

        let merged = SuperfileReader::open(Bytes::from(merged_bytes)).expect("open");
        let v = merged.vec().expect("vec");
        assert_eq!(v.packed_cell_ids(), &[0, 1]);
        let cols: Vec<_> = v.vector_columns_config().collect();
        assert_eq!(cols[0].n_docs, 3); // cell0: only b's 3 docs (a's superseded)
        assert_eq!(cols[1].n_docs, 4); // cell1: a's 2 + b's 2
        assert_eq!(merged.n_docs(), 7);
        // id-only stats come from the actual merged id set, not summed inputs.
        assert_eq!(stats.n_docs, 7);
    }

    #[test]
    fn multi_cell_merge_all_superseded_yields_empty() {
        // A superfile whose every cell is superseded (all replaced in place by a
        // split's children) merges to nothing: an EMPTY result (0 docs), not a
        // hard error — so the compaction caller reclaims it (removes the dead
        // input, writes no replacement), same as a fully-tombstoned user table.
        let a = pack_two_cell_superfile(1_000); // cells 0, 1
        let superseded = [std::collections::BTreeSet::from([0u32, 1u32])];
        let (bytes, stats) =
            SuperfileBuilder::build_from_multi_cell_sq8_ivf_readers(&[(a, None)], &superseded)
                .expect("all-superseded merge returns empty, not error");
        assert!(bytes.is_empty(), "0-cell merge writes no bytes");
        assert_eq!(stats.n_docs, 0, "0 docs once every cell is superseded");
    }

    #[test]
    fn multi_cell_merge_superseded_keeps_tombstone_alignment() {
        // Supersede cell 0 (file-local docs 0,1,2) AND tombstone file-local doc 3
        // — the first doc of cell 1. If the superseded cell fails to advance the
        // file-local doc base, the tombstone bit lands on the wrong row.
        let a = pack_two_cell_superfile(1_000);
        let mut deny = RoaringBitmap::new();
        deny.insert(3); // cell1 local 0 → stable_id 1100
        let superseded = [std::collections::BTreeSet::from([0u32])];
        let (merged_bytes, _stats) = SuperfileBuilder::build_from_multi_cell_sq8_ivf_readers(
            &[(a, Some(Arc::new(deny)))],
            &superseded,
        )
        .expect("merge superseded + tombstone");

        let merged = SuperfileReader::open(Bytes::from(merged_bytes)).expect("open");
        let v = merged.vec().expect("vec");
        assert_eq!(v.packed_cell_ids(), &[1]); // cell0 superseded away entirely
        assert_eq!(merged.n_docs(), 1); // cell1 keeps only local 1 (1101)
    }

    #[test]
    fn fixed_multi_cell_tombstone_rebuild_preserves_survivor_payloads() {
        let codec = RerankCodec::Sq8FixedResidual;
        let source = pack_cells_superfile_with_codec(1_000, &[(0, 3, 2), (1, 2, 2)], codec);
        let before = rerank_payloads(&source);
        let mut deny = RoaringBitmap::new();
        deny.insert(1);
        deny.insert(3);
        let (merged_bytes, _) = SuperfileBuilder::build_from_multi_cell_sq8_ivf_readers(
            &[(source, Some(Arc::new(deny)))],
            &[],
        )
        .expect("fixed tombstone merge");
        let merged = SuperfileReader::open(Bytes::from(merged_bytes)).expect("open");
        let after = rerank_payloads(&merged);
        assert_eq!(after.len(), 3);
        for (stable_id, payload) in after {
            assert_eq!(
                before.get(&stable_id),
                Some(&payload),
                "survivor payload changed"
            );
        }
    }

    #[test]
    fn every_flat_column_but_no_nested_one_may_drop_its_dictionary() {
        let item = Arc::new(Field::new("item", DataType::Float32, false));
        let schema = Arc::new(Schema::new(vec![
            Field::new("_id", DataType::Decimal128(38, 0), false),
            Field::new("note", DataType::Utf8, false),
            Field::new("qty", DataType::Int64, false),
            Field::new("embedding", DataType::FixedSizeList(item, 4), false),
        ]));
        let opts = BuilderOptions::new(schema.clone(), "_id", vec![], vec![]);
        let plan = opts.body_plan(&schema);
        assert_eq!(plan.dictionary_candidates, vec!["_id", "note", "qty"]);
        assert_eq!(plan.row_group_size, opts.row_group_size);
    }

    /// The range columns resolve as a scan per column resolves them: by name
    /// against the builder's schema (an id recorded outside it first), then
    /// by id against the rows' schema, under the rows' name. A column absent
    /// from either, keyed another way in the rows, or with no key is left
    /// out; a repeated name or id takes its first field; the order is the
    /// builder's.
    #[test]
    fn range_columns_resolve_as_a_scan_per_column_does() {
        let with_id = |name: &str, id: u32, data_type: DataType| {
            with_field_id(&Field::new(name, data_type, true), FieldId(id))
        };
        let schema = Arc::new(Schema::new(vec![
            Field::new("_id", DataType::Utf8, false),
            with_id("a", 1, DataType::Int64),
            with_id("b", 2, DataType::Utf8),
            with_id("c", 3, DataType::Float64),
            with_id("a", 9, DataType::Int64),
            with_id("d", 4, DataType::UInt32),
            Field::new("e", DataType::Int64, true),
            Field::new("f", DataType::Int64, true),
        ]));
        let mut opts = BuilderOptions::new(schema, "_id", vec![], vec![]).with_range_columns(
            ["d", "missing", "a", "b", "e", "f", "c"]
                .map(String::from)
                .to_vec(),
        );
        opts.field_ids_outside_schema
            .insert("e".to_string(), FieldId(5));
        opts.field_ids_outside_schema
            .insert("c".to_string(), FieldId(6));
        let plain = |specs: Vec<RangeColumnSpec>| -> Vec<(String, u32, KeyKind)> {
            specs
                .into_iter()
                .map(|s| (s.name, s.field_id, s.kind))
                .collect()
        };
        let specs_by_scan: Vec<RangeColumnSpec> = opts
            .range_columns
            .iter()
            .filter_map(|name| {
                let field = opts.schema.field_with_name(name).ok()?;
                Some(RangeColumnSpec {
                    name: name.clone(),
                    field_id: opts.field_id_of_column(name)?.0,
                    kind: KeyKind::of(field.data_type())?,
                })
            })
            .collect();
        assert_eq!(
            plain(opts.range_column_specs()),
            plain(specs_by_scan.clone())
        );
        // Pinned, since the scan above shares `field_id_of_column`: an id
        // recorded outside the schema wins over the field's own (`c`).
        let ids: Vec<(String, u32)> = specs_by_scan
            .iter()
            .map(|s| (s.name.clone(), s.field_id))
            .collect();
        assert_eq!(
            ids,
            [("d", 4), ("a", 1), ("e", 5), ("c", 6)].map(|(name, id)| (name.to_string(), id))
        );

        let in_rows_by_scan = |rows: &Schema| -> Vec<RangeColumnSpec> {
            specs_by_scan
                .iter()
                .filter_map(|spec| {
                    let field = rows
                        .fields()
                        .iter()
                        .find(|f| field_id_of(f).is_some_and(|id| id.0 == spec.field_id))?;
                    (KeyKind::of(field.data_type()) == Some(spec.kind)).then(|| RangeColumnSpec {
                        name: field.name().clone(),
                        ..spec.clone()
                    })
                })
                .collect()
        };
        let renamed = Schema::new(vec![
            with_id("e2", 5, DataType::Int32),
            with_id("a2", 1, DataType::Int64),
            with_id("c2", 6, DataType::Utf8),
            with_id("a3", 1, DataType::Int64),
        ]);
        for rows in [opts.schema.as_ref().clone(), renamed, Schema::empty()] {
            assert_eq!(
                plain(range_specs_in(specs_by_scan.clone(), &rows)),
                plain(in_rows_by_scan(&rows)),
                "{rows:?}"
            );
        }
    }
}
