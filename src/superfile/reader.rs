// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! Top-level superfile reader.
//!
//! `SuperfileReader::open(bytes)` parses the Parquet footer's `inf.*`
//! KV metadata, slices out the embedded FTS + vector blobs (zero-copy
//! via `Bytes`), and constructs the unified [`FtsReader`] +
//! [`VectorReader`] for query execution.
//!
//! ## Threading
//!
//! `Send + Sync`. Concurrent searches share the underlying `Bytes`.
//!
//! ## Section laziness
//!
//! Eager at the blob level (both blobs sliced once at `open()`), lazy
//! within each blob (per-(column,term) postings + per-cluster vector
//! codes are read on-demand by the underlying readers). The
//! single-superfile SuperfileReader does no I/O after `open()`; a
//! storage layer can layer cold-fetch heuristics on top.

use std::{
    borrow::Cow,
    cmp::Reverse,
    collections::HashMap,
    fmt, io,
    ops::{Deref, Range},
    str,
    sync::{
        Arc, Mutex, OnceLock, PoisonError, RwLock,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
};

use arc_swap::ArcSwap;
use arrow::compute::{concat_batches, interleave, take_record_batch};
use arrow_array::{
    Array, ArrayRef, Decimal128Array, LargeStringArray, RecordBatch, RecordBatchOptions,
    RecordBatchReader, UInt32Array,
};
use arrow_schema::{ArrowError, DataType, Field, Schema, SchemaRef};
use bytes::Bytes;
use datafusion::datasource::physical_plan::parquet::{ParquetAccessPlan, RowGroupAccess};
use futures::{
    FutureExt,
    future::{BoxFuture, try_join_all},
};
use parquet::{
    arrow::{
        ProjectionMask,
        arrow_reader::{
            ArrowReaderBuilder, ArrowReaderMetadata, ArrowReaderOptions, ParquetRecordBatchReader,
            ParquetRecordBatchReaderBuilder, RowSelection, RowSelector,
        },
        async_reader::MetadataFetch,
        parquet_to_arrow_schema,
    },
    errors::{ParquetError, Result as ParquetResult},
    file::{
        metadata::{PageIndexPolicy, ParquetMetaData, ParquetMetaDataReader, RowGroupMetaData},
        statistics::Statistics,
    },
};
use rayon::ThreadPool;
use roaring::RoaringBitmap;
use tokio::sync::OnceCell;
use tracing::warn;

#[cfg(test)]
use crate::superfile::fts::reader::TermIndexFact;
#[cfg(test)]
use crate::supertable::reader_cache::disk::HeapBudget;
use crate::{
    memory::ConnectionMemoryBudget,
    runtime_bridge::run_on_pool_unless_blocking,
    superfile::{
        BytesLazyByteSource, LazyByteSource, LazyByteSourceError, LazySubSource, RangeHint,
        ReadError,
        error::{FtsError, VectorError},
        format::{self, footer, kv},
        fts::{
            bm25::Bm25Params,
            fuzzy_word::FuzzyWord,
            reader::{
                self as fts_reader, BoolMode, ClauseLists, ContainsRows, FetchedTermMemo,
                FtsReader, MatchWork, OrCursorSet, PreparedClauses, QueryDict, ScoringView,
                TermPattern, kept_ranges::KeptRangesHandle,
            },
            tokenize::{Phrase, Tokenizer},
            word_pattern::WordPattern,
        },
        held_buffer_bytes, held_table_bytes,
        id_space::{Admitted, FtsDocId, RowId, SetSpace, row_bitmap},
        ids::{self, PackedIds},
        json_paths::{self, PathsDirectory},
        json_paths_scan::{self, PathStats, TypedPaths},
        load_watch::{LoadListener, LoadWatch},
        range::{BLOCK_VALUES, KeyKind, RangeDirectory, same_keys, signed_key},
        vector::{
            layout::VectorLayout,
            reader::{
                self as vector_reader, ProbeTally, ScanCandidate, ScanOutcome, VectorColumnConfig,
                VectorReader,
            },
        },
    },
    supertable::{
        query::{df_object_store::merged_within, provider::tombstone_access_plan},
        schema::{FieldId, field_id_of},
    },
    utils::terms::DictEntry,
};
/// Speculative Parquet-footer tail length for a lazy open. 64 KiB
/// covers a typical superfile footer (its `inf.*` KVs plus a single
/// row group's column metadata — a few KiB to a few tens of KiB) in
/// one range GET, so the cold open usually costs a single round-trip.
pub(crate) const DEFAULT_TAIL_SPECULATIVE_BYTES: u64 = 64 * 1024;

/// A cold `_id` read takes the whole stable-id sidecar once it asks for at
/// least one distinct row in this many. At half the rows nearly every page of
/// the `_id` column is touched, so reading the pages costs more GETs and more
/// bytes than the sidecar's few bytes a row; below it the column's page index
/// reads less.
const SIDECAR_MIN_ROW_SHARE: u64 = 2;

/// What a column of a footer's resolved Arrow types takes beside its Arrow
/// field, as [`Footer::resolved_bytes`] counts it. Parquet doesn't measure
/// the node; this rounds its size up.
const RESOLVED_COLUMN_BYTES: usize = 128;

/// A take of at least one row in this many of the file, over fixed-width
/// columns only, reads each projected column whole and gathers the rows
/// from it, instead of decoding through a row selection. A selection skips
/// the pages that hold none of its rows, which a take this dense rarely
/// can, so it pays nearly the full decode anyway plus the selection's
/// bookkeeping per row: on a million-row file, a take of a fifth of the
/// rows of one float column through a selection measured 13 ms against
/// 1.7 ms for the whole-column read and gather, the aggregate around them
/// included. Below this share the pages a selection skips are worth more
/// than the bookkeeping costs.
///
/// A variable-width column keeps the selection at any density: its decode
/// is its values' bytes rather than a slot per row, so the pages a
/// selection skips cost more than its bookkeeping saves, most of all when
/// the rows cluster (matches close in time, as a log's are) and whole
/// pages hold none of them.
pub(crate) const WHOLE_COLUMN_TAKE_DIVISOR: u64 = 16;

pub(crate) fn vector_layout_from_kv(kv_map: &HashMap<String, String>) -> VectorLayout {
    kv_map
        .get(kv::VEC_LAYOUT)
        .and_then(|s| VectorLayout::from_kv_value(s))
        .unwrap_or(VectorLayout::Ivf)
}

/// Whether the key-values describe a cell-packed file none of whose rows
/// has a vector: the vector columns are declared, the packed cell list is
/// recorded and empty, and there is no vector blob. Said outright by the
/// file, so a blob lost from any other file still reads as malformed.
pub(crate) fn packed_without_vectors(kv_map: &HashMap<String, String>) -> bool {
    vector_layout_from_kv(kv_map) == VectorLayout::MultiCellIvf
        && kv_map.contains_key(kv::VEC_COLUMNS)
        && kv_map
            .get(kv::VEC_CELLS)
            .is_some_and(|cells| cells.trim() == "[]")
        && !kv_map.contains_key(kv::VEC_OFFSET)
        && !kv_map.contains_key(kv::VEC_LENGTH)
}

/// Per-open knobs for [`SuperfileReader::open_with`]. Defaults to
/// safe behavior (CRC verification on); flip `verify_crc` to `false`
/// to skip the ~132 ms scan at 1M × 384 when storage is trusted.
#[derive(Debug, Clone, Copy)]
pub struct OpenOptions {
    /// Verify all CRC32C checksums on open: the embedded
    /// vector blob's whole-blob + per-subsection CRCs, and
    /// the embedded FTS blob's four per-section CRCs (term dictionary,
    /// postings region, doc-lengths directory, per-column
    /// doc-lengths arrays). Defaults to `true`; the
    /// argumentless [`SuperfileReader::open`] uses this
    /// default. Flip to `false` only when the underlying
    /// storage is already trusted (e.g. a content-addressed
    /// object store that validates checksums on its own) to
    /// skip the checksum scan.
    pub verify_crc: bool,
}

impl Default for OpenOptions {
    fn default() -> Self {
        Self { verify_crc: true }
    }
}

/// Whether an open opens the vector blob. An eager open of a copy saved without
/// it skips it, and so does a lazy open for a caller that reads only rows (see
/// [`SuperfileReader::open_vectors`]).
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Vectors {
    Open,
    Skip,
}

/// A vector blob whose index opens on demand: where its bytes are read from
/// and the footer's column list, as text for the open and parsed for a caller
/// that asks which columns the file holds.
#[derive(Clone)]
struct UnopenedVectors {
    source: Arc<dyn LazyByteSource>,
    columns_json: String,
    columns: Arc<[VectorColumnConfig]>,
}

impl UnopenedVectors {
    async fn open(&self) -> Result<VectorReader, ReadError> {
        Ok(VectorReader::open_lazy(
            Arc::clone(&self.source),
            &self.columns_json,
            vector_reader::OpenOptions::for_object_store(),
        )
        .await?)
    }
}

/// A [`ScoringView`] owned, as the scored-view memo keys on it.
#[derive(Debug)]
struct ScoringKey {
    params: Option<Bm25Params>,
    avgdl: Option<(String, f32)>,
}

impl ScoringKey {
    /// Whether this key is `scoring`'s, compared without allocating.
    fn matches(&self, scoring: &ScoringView<'_>) -> bool {
        self.params == scoring.params
            && self
                .avgdl
                .as_ref()
                .map(|(column, avgdl)| (column.as_str(), *avgdl))
                == scoring.avgdl
    }

    fn of(scoring: &ScoringView<'_>) -> Self {
        Self {
            params: scoring.params,
            avgdl: scoring
                .avgdl
                .map(|(column, avgdl)| (column.to_owned(), avgdl)),
        }
    }
}

/// The FTS reader a scored query reads through: the one the file baked,
/// or a shared view of it scoring against something else. Derefs to
/// [`FtsReader`] so call sites do not care which they hold.
enum ScoredFts<'a> {
    Baked(&'a FtsReader),
    Derived(Arc<FtsReader>),
}

impl Deref for ScoredFts<'_> {
    type Target = FtsReader;

    fn deref(&self) -> &FtsReader {
        match self {
            ScoredFts::Baked(r) => r,
            ScoredFts::Derived(r) => r,
        }
    }
}

/// A superfile's Parquet footer, as a reader holds it.
///
/// A footer is roughly half a KiB per column per row group, so a file with
/// a few hundred row groups carries MiBs of it, and a scan that opens
/// thousands of files holds GiBs, none of it charged to the memory budget.
/// The page index, when a scan loads it, has to be attached to a copy of
/// that metadata, since arrow-rs builds the indexed metadata by value.
/// Keeping the footer-only parse beside the indexed one would hold every
/// row group twice, so the reader holds one `Footer` and swaps it whole:
/// once the indexed one is installed, the footer-only parse is freed as
/// soon as the callers still holding it let go.
#[derive(Clone)]
struct Footer {
    parsed: ParsedFooter,
    /// What [`Self::heap_bytes`] measured: a footer never changes, and
    /// measuring one visits every column.
    heap_bytes: OnceLock<usize>,
}

#[derive(Clone)]
enum ParsedFooter {
    /// Opened over a byte source: the footer metadata, and the same with its
    /// Arrow types resolved, once a take has asked
    /// ([`SuperfileReader::keep_arrow_footer`]).
    Lazy {
        parquet: Arc<ParquetMetaData>,
        arrow: OnceLock<ArrowReaderMetadata>,
    },
    /// The whole file is resident: the footer metadata with its Arrow schema
    /// resolved, for the synchronous decodes (`take_by_local_doc_ids`,
    /// `record_batches_of`, `read_row_group`), so they never re-parse it. Once
    /// it carries the page index, a `RowSelection` there skips whole pages.
    Resident(ArrowReaderMetadata),
}

impl Footer {
    fn lazy(parquet: Arc<ParquetMetaData>) -> Self {
        Self {
            parsed: ParsedFooter::Lazy {
                parquet,
                arrow: OnceLock::new(),
            },
            heap_bytes: OnceLock::new(),
        }
    }

    fn resident(arrow: ArrowReaderMetadata) -> Self {
        Self {
            parsed: ParsedFooter::Resident(arrow),
            heap_bytes: OnceLock::new(),
        }
    }

    /// What the SQL scan, the row-group counts and DataFusion's Parquet
    /// opener read: the footer-only parse until the page index loads, the
    /// indexed one after.
    fn parquet(&self) -> &Arc<ParquetMetaData> {
        match &self.parsed {
            ParsedFooter::Lazy { parquet, .. } => parquet,
            ParsedFooter::Resident(arrow) => arrow.metadata(),
        }
    }

    /// The same kind of footer over `parquet`, the indexed metadata.
    fn over(&self, parquet: Arc<ParquetMetaData>) -> Result<Footer, ReadError> {
        Ok(match self.parsed {
            ParsedFooter::Lazy { .. } => Footer::lazy(parquet),
            ParsedFooter::Resident(_) => Footer::resident(resolve_arrow(parquet)?),
        })
    }

    /// Heap bytes of the footer metadata, as Parquet measures them.
    fn heap_bytes(&self) -> usize {
        *self.heap_bytes.get_or_init(|| self.parquet().memory_size())
    }

    /// Heap bytes, estimated, of the Arrow types a lazy footer resolved over
    /// a file whose schema takes `schema_bytes`: a copy of its fields, and a
    /// node for each column.
    fn resolved_bytes(&self, schema_bytes: usize) -> usize {
        match &self.parsed {
            ParsedFooter::Lazy { parquet, arrow } if arrow.get().is_some() => {
                let columns = parquet.file_metadata().schema_descr().num_columns();
                schema_bytes + columns * RESOLVED_COLUMN_BYTES
            }
            _ => 0,
        }
    }
}

pub struct SuperfileReader {
    /// Full Parquet bytes, `Some` only for the eager [`open`]
    /// path. The lazy [`open_lazy`] path drops the
    /// whole-superfile hold — pass-through SQL / external-Parquet
    /// callers (`parquet_bytes`) see `None` and must take a
    /// different path. Vector + FTS queries work on either,
    /// since each carries its own source under the inner readers.
    bytes: Option<Bytes>,
    /// The file's footer metadata, parsed once at open and swapped for the
    /// page-indexed parse once something asks for the page index (see
    /// [`Footer`]).
    footer: ArcSwap<Footer>,
    /// Set once the page index has been loaded into `footer`, or found
    /// missing from the file: concurrent first callers of
    /// [`Self::parquet_metadata_with_page_index`] wait on that one load
    /// instead of each building their own copy, and a file with no page
    /// index isn't asked again.
    page_index_loaded: OnceCell<()>,
    /// The page-indexed footer as a table's scans of this superfile prune
    /// by, derived once by the first scan that asks
    /// ([`Self::scan_footer`]) and shared by every later one.
    scan_footer: OnceLock<Arc<ParquetMetaData>>,
    /// What a table scan reads off this file's footer on every statement, worked out by the first
    /// scan that asks ([`Self::scan_shape`]) and kept while the reader stays cached.
    scan_shape: OnceLock<Arc<ScanShape>>,
    /// The footer bytes a cache has counted for this reader: the most any count measured
    /// ([`Self::footer_charge`]).
    footer_counted: AtomicU64,
    /// Whether that count measured the footer with its page index, after which a scan, which
    /// measures that, asks no more.
    footer_counted_indexed: AtomicBool,
    /// Whether a cache has counted the scan footer this reader keeps
    /// ([`Self::first_scan_footer_heap_count`]).
    scan_footer_heap_counted: AtomicBool,
    /// The lazy byte source the reader was opened over, retained only
    /// on the [`open_lazy`] path. `None` on the eager [`open`] path
    /// (resident bytes already cover every range). Lets
    /// [`byte_source`](Self::byte_source) hand callers one uniform
    /// whole-superfile byte source regardless of how the reader opened.
    ///
    /// [`open_lazy`]: SuperfileReader::open_lazy
    /// [`open`]: SuperfileReader::open
    source: Option<Arc<dyn LazyByteSource>>,
    schema: Arc<Schema>,
    /// Heap bytes of `schema`, once measured.
    schema_bytes: OnceLock<usize>,
    id_column: String,
    n_docs: u64,
    /// Whether the file is cell-packed with no row holding a vector
    /// ([`packed_without_vectors`]), read off its footer at open.
    packed_without_vectors: bool,
    fts: Option<FtsReader>,
    /// The most recently derived scored FTS view, kept so a query that
    /// scores against anything other than what the file baked in does
    /// not rebuild one per call.
    ///
    /// Rebuilding is not free: it clones the column metadata and builds
    /// a fresh 256-entry decode table per column, and the scored path
    /// asks for a view more than once per superfile per query. Since
    /// table-wide statistics became the default that happens on every
    /// query rather than only on an explicit override, so a common term
    /// touching every superfile paid it once per superfile per call.
    ///
    /// One slot rather than a map: within a manifest generation every
    /// query on a column asks for the same override, so a single entry
    /// hits on all but the first. A table alternating between two FTS
    /// columns thrashes it and simply pays what it paid before.
    scored_fts: RwLock<Option<(ScoringKey, Arc<FtsReader>)>>,
    /// The vector index, once opened. Stays empty on a file without one.
    vec: OnceCell<VectorReader>,
    /// Set when the file has a vector index that the open left for
    /// [`open_vectors`](Self::open_vectors): opening it reads a header per
    /// cell, spread over the whole blob, which a read of rows never uses.
    unopened_vec: Option<UnopenedVectors>,
    /// Where the stable-id sidecar sits in the file, when the superfile
    /// carries one (absent on superfiles written before it existed). The
    /// sidecar holds every row's `_id` in row order, so it answers `_id`
    /// without decoding Parquet pages: a fully resident reader slices it
    /// ([`resident_id_sidecar`](Self::resident_id_sidecar)), and any reader
    /// can fetch it whole in one read
    /// ([`fetch_id_sidecar`](Self::fetch_id_sidecar)).
    id_sidecar: Option<IdSidecarLocation>,
    /// Set by the first read that finds a bad block in the sidecar. Later
    /// reads take `_id` from Parquet, so the sidecar is not retried or warned
    /// about again.
    id_sidecar_broken: AtomicBool,
    /// Each sidecar block's `_id` bounds and the blocks' orders by them,
    /// read from the headers on the first read in `_id` order and kept for
    /// the reader's life ([`id_blocks`](Self::id_blocks)): 40 bytes a block.
    id_blocks: OnceCell<Arc<IdBlocks>>,
    /// The packed sidecar's directory, where each block lies, fetched on the first read of
    /// sidecar blocks, or by [`prewarm_id_directory`](Self::prewarm_id_directory) beside a
    /// search, and kept for the reader's life: a lazy reader's byte source keeps nothing, so a
    /// directory read ahead and not kept is read again, a round trip after the search.
    id_directory: OnceCell<Bytes>,
    /// Where the range index region sits, when the superfile carries one
    /// (`superfile::range`): absent on a table with no range-indexed column
    /// and on superfiles written before the region existed.
    range_region: Option<RangeRegionLocation>,
    /// The region's directory, fetched and parsed on the first range read
    /// and kept for the reader's life: a few kilobytes per million rows.
    range_directory: OnceCell<Arc<RangeDirectory>>,
    /// Where the typed JSON paths region sits, when the superfile carries
    /// one (`superfile::json_paths`): absent on a table that stores no JSON
    /// column's paths typed, and on superfiles written before the region
    /// existed.
    paths_region: Option<PathsRegionLocation>,
    /// The region's typed Parquet file, read with the page index
    /// ([`Self::parquet_metadata_with_page_index`] reads it beside the
    /// body's), for splicing into the scan footer. `None` inside when the
    /// region types no path, or could not be read: the scan then parses.
    typed_paths: OnceCell<Option<Arc<TypedPaths>>>,
    /// The last scan footer [`Self::with_typed_paths`] spliced, and the one
    /// it was spliced from: every query over the superfile shares one.
    typed_scan_footer: Mutex<Option<(Arc<ParquetMetaData>, Arc<ParquetMetaData>)>>,
    /// The `(offset, len)` the resident bytes do not hold, when they are a
    /// local copy with a hole ([`install_resident_parquet`]); every other byte
    /// of them is the file's own.
    ///
    /// [`install_resident_parquet`]: Self::install_resident_parquet
    resident_hole: Option<(u64, u64)>,
    /// Told when a read loads something this reader keeps
    /// ([`Self::watch_loads`]).
    loads: LoadWatch,
}

/// Blocks the first read of [`SuperfileReader::range_ends`] takes: enough
/// for `k` rows of `rows` (the file's rows) when `skipped` of them are left
/// out, at least one. With none left out that is `k` over a block's values,
/// rounded up: a block or two for any `k` a page asks for.
fn first_run_blocks(k: usize, rows: u64, skipped: u64) -> usize {
    let kept = rows.saturating_sub(skipped).max(1);
    // Values a block holds that the walk keeps, at the file's share.
    let kept_per_block = (BLOCK_VALUES as u64).saturating_mul(kept) / rows.max(1);
    let needed = (k as u64).div_ceil(kept_per_block.max(1));
    usize::try_from(needed).unwrap_or(usize::MAX).max(1)
}

/// What [`SuperfileReader::range_ends`] keeps of a superfile: its first rows
/// by the key, as `(key, row)`, and whether its range index keeps the rows
/// sharing a key in `_id` order, so that the rows kept of a tied key are its
/// lowest `_id`s.
#[derive(Debug, Clone)]
pub(crate) struct RangeEnds {
    pub(crate) pairs: Vec<(u64, u32)>,
    pub(crate) ties_in_id_order: bool,
}

/// Each block of [`ids::BLOCK_DOCS`] rows of a superfile, by the `_id`
/// bounds its sidecar header records ([`SuperfileReader::id_blocks`]).
#[derive(Debug)]
pub(crate) struct IdBlocks {
    /// Each block's lowest and highest possible `_id`, in row order.
    pub(crate) bounds: Box<[(i128, i128)]>,
    /// The blocks, by lowest bound ascending; ties in row order.
    pub(crate) by_lowest: Box<[u32]>,
    /// The blocks, by highest bound descending; ties in row order.
    pub(crate) by_highest: Box<[u32]>,
}

impl IdBlocks {
    fn new(bounds: Vec<(i128, i128)>) -> Self {
        let blocks = || (0..bounds.len() as u32).collect::<Vec<u32>>();
        let mut by_lowest = blocks();
        by_lowest.sort_by_key(|&b| bounds[b as usize].0);
        let mut by_highest = blocks();
        by_highest.sort_by_key(|&b| Reverse(bounds[b as usize].1));
        Self {
            bounds: bounds.into(),
            by_lowest: by_lowest.into(),
            by_highest: by_highest.into(),
        }
    }
}

/// Where a superfile's stable-id sidecar lives and how it is laid out, from
/// the footer key-values. Its range was checked against the file length when
/// it was parsed ([`id_sidecar_location`]).
#[derive(Debug, Clone, Copy)]
struct IdSidecarLocation {
    offset: u64,
    len: u64,
    /// The packed layout (`superfile::ids`) rather than the raw `i128` array.
    packed: bool,
}

impl IdSidecarLocation {
    /// The sidecar, given its bytes.
    fn with_bytes(self, bytes: Bytes, n_docs: u64) -> IdSidecar {
        IdSidecar {
            bytes,
            packed: self.packed,
            n_docs,
        }
    }

    /// The sidecar cut from the whole file's `bytes`.
    fn slice(self, file: &Bytes, n_docs: u64) -> IdSidecar {
        let start = self.offset as usize;
        self.with_bytes(file.slice(start..start + self.len as usize), n_docs)
    }
}

/// Where a superfile's range index region lives, from the footer
/// key-values: its range in the file and the length of the directory at its
/// head. Checked against the file length when it was parsed
/// ([`range_region_location`]).
#[derive(Debug, Clone, Copy)]
struct RangeRegionLocation {
    offset: u64,
    len: u64,
    directory_len: u64,
}

/// A superfile's whole stable-id sidecar: one `_id` per local doc, in
/// Parquet row order (every writer builds it from the same rows, in the same
/// order, as the Parquet body). Decoding it is CPU over the rows asked for,
/// so it is a step of its own that the caller runs where CPU work belongs.
#[derive(Debug, Clone)]
pub(crate) struct IdSidecar {
    bytes: Bytes,
    packed: bool,
    n_docs: u64,
}

impl IdSidecar {
    /// Check the sidecar's shape without decoding it: a packed one's header,
    /// a raw one's length (sixteen bytes per doc). An eager open checks this
    /// much; [`ids`](Self::ids) also checks each block it reads.
    fn check(&self) -> Result<(), ReadError> {
        if self.packed {
            return PackedIds::open(&self.bytes, self.n_docs as usize)
                .map(|_| ())
                .map_err(ReadError::MalformedKv);
        }
        let expected = self.n_docs as usize * format::ID_SIDECAR_ENTRY_BYTES;
        if self.bytes.len() != expected {
            return Err(ReadError::MalformedKv(format!(
                "stable-id sidecar length {} != {expected} (16 x n_docs)",
                self.bytes.len()
            )));
        }
        Ok(())
    }

    /// The `_id` of each of `local_doc_ids`, in caller order; repeats and any
    /// order are fine. A doc past the end is the caller's mistake
    /// ([`ReadError::DocIdOutOfRange`]); a sidecar that does not decode is
    /// [`ReadError::MalformedKv`], and the caller can read the same ids from
    /// the Parquet `_id` column instead.
    pub(crate) fn ids(&self, local_doc_ids: &[u32]) -> Result<Vec<i128>, ReadError> {
        /// Width of one raw id, aliased from the format const for the
        /// fixed-size `from_le_bytes` decode.
        const ENTRY: usize = format::ID_SIDECAR_ENTRY_BYTES;
        if let Some(&doc_id) = local_doc_ids
            .iter()
            .find(|&&doc| u64::from(doc) >= self.n_docs)
        {
            return Err(ReadError::DocIdOutOfRange {
                doc_id,
                n_docs: self.n_docs,
            });
        }
        let mut out: Vec<i128> = Vec::with_capacity(local_doc_ids.len());
        if self.packed {
            // Opening the packed layout is its check. A block walk hands its
            // docs over ascending, so a large resolve unpacks each block's two
            // streams once instead of reading two bit fields per doc.
            PackedIds::open(&self.bytes, self.n_docs as usize)
                .map_err(ReadError::MalformedKv)?
                .get_many(local_doc_ids, &mut out)
                .ok_or_else(|| {
                    ReadError::MalformedKv("a block of the stable-id sidecar is malformed".into())
                })?;
            return Ok(out);
        }
        self.check()?;
        // In bounds: every doc is below `n_docs`, and the length is
        // `n_docs * ENTRY`.
        out.extend(local_doc_ids.iter().map(|&doc_id| {
            let start = doc_id as usize * ENTRY;
            let raw: [u8; ENTRY] = self.bytes[start..start + ENTRY]
                .try_into()
                .expect("a raw sidecar entry is ENTRY bytes");
            i128::from_le_bytes(raw)
        }));
        Ok(out)
    }

    /// The lowest row holding each of `wanted` (ascending, distinct), `None`
    /// for an id the file does not hold. Packed sidecars only: a raw one, or
    /// a block that does not decode, is [`ReadError::MalformedKv`].
    pub(crate) fn find(&self, wanted: &[i128]) -> Result<Vec<Option<u32>>, ReadError> {
        if !self.packed {
            return Err(ReadError::MalformedKv(
                "a raw stable-id sidecar has no blocks to search".into(),
            ));
        }
        PackedIds::open(&self.bytes, self.n_docs as usize)
            .map_err(ReadError::MalformedKv)?
            .find(wanted)
            .ok_or_else(|| {
                ReadError::MalformedKv("a block of the stable-id sidecar is malformed".into())
            })
    }

    /// This sidecar over a copy of its bytes, so holding it does not hold
    /// the buffer or mapping it was cut from.
    pub(crate) fn detached(&self) -> Self {
        Self {
            bytes: Bytes::copy_from_slice(&self.bytes),
            packed: self.packed,
            n_docs: self.n_docs,
        }
    }

    /// Every row's `_id`, in row order, checked against what the footer
    /// already records about them. The sidecar carries no checksum, so a
    /// damaged block that still decodes would hand back wrong ids; these
    /// checks catch that before the ids place a hit or a delete:
    ///
    ///   - the ids span exactly `id_range`, the file's lowest and highest
    ///     `_id` as the table recorded them;
    ///   - each row group's ids have that group's `_id` column minimum and
    ///     maximum, where the footer carries them.
    ///
    /// A mismatch is [`ReadError::MalformedKv`], like a block that does not
    /// decode, so the caller reads the column instead.
    pub(crate) fn verified_ids(
        &self,
        metadata: &ParquetMetaData,
        id_column: &str,
        id_range: (i128, i128),
    ) -> Result<Vec<i128>, ReadError> {
        let every: Vec<u32> = (0..self.n_docs as u32).collect();
        let ids = self.ids(&every)?;
        let span = ids.iter().min().zip(ids.iter().max());
        if span.is_some_and(|(&lo, &hi)| (lo, hi) != id_range) {
            return Err(ReadError::MalformedKv(
                "the stable-id sidecar's ids do not span the file's id range".into(),
            ));
        }
        let Some(column) = metadata
            .file_metadata()
            .schema_descr()
            .columns()
            .iter()
            .position(|c| c.name() == id_column)
        else {
            return Ok(ids);
        };
        let mut start = 0usize;
        for (group, row_group) in metadata.row_groups().iter().enumerate() {
            let rows = usize::try_from(row_group.num_rows()).unwrap_or(0);
            let end = start.saturating_add(rows).min(ids.len());
            let slice = &ids[start..end];
            start = end;
            let Some((stat_min, stat_max)) = row_group.column(column).statistics().and_then(|s| {
                Some((
                    decimal_stat(s.min_bytes_opt()?)?,
                    decimal_stat(s.max_bytes_opt()?)?,
                ))
            }) else {
                continue;
            };
            let found = slice.iter().min().zip(slice.iter().max());
            if found != Some((&stat_min, &stat_max)) {
                return Err(ReadError::MalformedKv(format!(
                    "the stable-id sidecar disagrees with row group {group}'s `_id` statistics"
                )));
            }
        }
        Ok(ids)
    }
}

/// Whether `local_doc_ids` names at least one distinct row of a file of
/// `n_docs` in every [`SIDECAR_MIN_ROW_SHARE`]. Counts distinct rows, so a
/// list with repeats is not mistaken for coverage, and rows past the end do
/// not count.
fn covers_row_share(local_doc_ids: &[u32], n_docs: u64) -> bool {
    let needed = n_docs.div_ceil(SIDECAR_MIN_ROW_SHARE);
    if n_docs == 0 || (local_doc_ids.len() as u64) < needed {
        return false;
    }
    let distinct: RoaringBitmap = local_doc_ids
        .iter()
        .copied()
        .filter(|&doc| u64::from(doc) < n_docs)
        .collect();
    distinct.len() >= needed
}

/// A `Decimal128` column statistic as stored in the footer: sixteen
/// big-endian bytes. `None` for any other width (a truncated statistic says
/// nothing exact).
fn decimal_stat(bytes: &[u8]) -> Option<i128> {
    Some(i128::from_be_bytes(bytes.try_into().ok()?))
}

struct LazyMetadataFetch {
    source: Arc<dyn LazyByteSource>,
}

/// A loader that attaches the column and offset indexes to a copy of
/// `footer`, for a file that may have neither. arrow-rs builds the indexed
/// metadata by value, so the copy is the price of the load; the caller
/// installs the result and the original is freed (see [`Footer`]).
fn page_index_loader(footer: &ParquetMetaData) -> ParquetMetaDataReader {
    ParquetMetaDataReader::new_with_metadata(footer.clone())
        .with_column_index_policy(PageIndexPolicy::Optional)
        .with_offset_index_policy(PageIndexPolicy::Optional)
}

/// `footer` with its page index read out of the file's resident `bytes`.
fn page_index_from_bytes(
    footer: &ParquetMetaData,
    bytes: &Bytes,
) -> Result<Arc<ParquetMetaData>, ReadError> {
    read_page_index_from_bytes(page_index_loader(footer), bytes)
}

/// `footer` with only its offset index read out of the file's resident
/// `bytes`: what a row selection skips pages by, without the column index,
/// every page's bounds, which on a wide file is far larger.
fn offset_index_from_bytes(
    footer: &ParquetMetaData,
    bytes: &Bytes,
) -> Result<Arc<ParquetMetaData>, ReadError> {
    let loader = page_index_loader(footer).with_column_index_policy(PageIndexPolicy::Skip);
    read_page_index_from_bytes(loader, bytes)
}

/// The footer `loader` holds with the page index it is set to read, read
/// out of the file's resident `bytes`.
fn read_page_index_from_bytes(
    mut loader: ParquetMetaDataReader,
    bytes: &Bytes,
) -> Result<Arc<ParquetMetaData>, ReadError> {
    loader
        .read_page_indexes(bytes)
        .map_err(footer::FooterError::from)?;
    Ok(Arc::new(
        loader.finish().map_err(footer::FooterError::from)?,
    ))
}

/// The rows of a file a merge keeps, every row but its deleted ones, as
/// runs of consecutive file rows: what numbers the kept rows, the merge's
/// survivors, from 0, and maps a run of them back to the file's rows.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct KeptRows {
    /// Runs of kept file rows, ascending.
    runs: Vec<Range<u64>>,
    /// Kept rows before each run.
    before: Vec<u64>,
    /// Kept rows in all.
    len: u64,
}

impl KeptRows {
    /// The rows of a file of `rows` rows but those in `deleted`.
    pub(crate) fn new(rows: u64, deleted: Option<&RoaringBitmap>) -> Self {
        let mut runs = Vec::new();
        let mut at = 0u64;
        for row in deleted.into_iter().flatten().map(u64::from) {
            if row >= rows {
                break;
            }
            if row > at {
                runs.push(at..row);
            }
            at = row + 1;
        }
        if rows > at {
            runs.push(at..rows);
        }
        let mut before = Vec::with_capacity(runs.len());
        let mut len = 0;
        for run in &runs {
            before.push(len);
            len += run.end - run.start;
        }
        Self { runs, before, len }
    }

    /// How many rows are kept.
    pub(crate) fn len(&self) -> u64 {
        self.len
    }

    /// The file rows of kept rows `survivors`, as ascending runs.
    pub(crate) fn file_runs(&self, survivors: Range<u64>) -> Vec<Range<u64>> {
        let end = survivors.end.min(self.len);
        if survivors.start >= end {
            return Vec::new();
        }
        // The run holding the first survivor: the last starting at or
        // before it.
        let first = self.before.partition_point(|&b| b <= survivors.start) - 1;
        let mut out = Vec::new();
        for (run, &before) in self.runs[first..].iter().zip(&self.before[first..]) {
            if before >= end {
                break;
            }
            let from = run.start + survivors.start.saturating_sub(before);
            let to = run.start + (end - before).min(run.end - run.start);
            out.push(from..to);
        }
        out
    }
}

/// What a read of some of a file's kept rows reads: the row groups holding
/// them and the selection of those rows within those groups, built once
/// and shared by every read of the same rows (see
/// [`SuperfileReader::kept_record_batches`]).
#[derive(Debug, Clone)]
pub(crate) struct KeptRead {
    row_groups: Vec<usize>,
    selection: RowSelection,
}

impl KeptRows {
    /// The read of kept rows `survivors` of the file `metadata` describes,
    /// or `None` when there are none.
    pub(crate) fn read(
        &self,
        metadata: &ParquetMetaData,
        survivors: Range<u64>,
    ) -> Option<KeptRead> {
        KeptRead::of_runs(metadata, &self.file_runs(survivors))
    }
}

impl KeptRead {
    /// The read of file rows `rows`, ascending and distinct, of the file
    /// `metadata` describes, or `None` when there are none.
    pub(crate) fn of_rows(metadata: &ParquetMetaData, rows: &[u64]) -> Option<KeptRead> {
        let mut runs: Vec<Range<u64>> = Vec::new();
        for &row in rows {
            match runs.last_mut() {
                Some(run) if run.end == row => run.end += 1,
                _ => runs.push(row..row + 1),
            }
        }
        Self::of_runs(metadata, &runs)
    }

    /// The read of the file rows in `runs`, ascending and disjoint.
    fn of_runs(metadata: &ParquetMetaData, runs: &[Range<u64>]) -> Option<KeptRead> {
        let (first, last) = (runs.first()?.start, runs.last()?.end);
        // The row groups holding rows `first..last`, and the file row the
        // first of them starts at.
        let mut row_groups = Vec::new();
        let mut base = None;
        let mut end = 0u64;
        let mut start = 0u64;
        for (index, group) in metadata.row_groups().iter().enumerate() {
            let rows = u64::try_from(group.num_rows()).unwrap_or(0);
            if start < last && start + rows > first {
                row_groups.push(index);
                base.get_or_insert(start);
                end = start + rows;
            }
            start += rows;
        }
        let mut at = base.unwrap_or(0);
        let mut selectors = Vec::with_capacity(2 * runs.len() + 1);
        for run in runs {
            if run.start > at {
                selectors.push(RowSelector::skip(row_count(run.start - at)));
            }
            selectors.push(RowSelector::select(row_count(run.end - run.start)));
            at = run.end;
        }
        if end > at {
            selectors.push(RowSelector::skip(row_count(end - at)));
        }
        Some(KeptRead {
            row_groups,
            selection: RowSelection::from(selectors),
        })
    }
}

/// `rows` as the row count a [`RowSelector`] takes.
fn row_count(rows: u64) -> usize {
    usize::try_from(rows).unwrap_or(usize::MAX)
}

/// `plan` as one selection over the row groups it reads, in their order, for
/// a reader limited to those groups; `None` when it reads each of them whole.
/// A group's own selection must cover each of its rows.
pub(crate) fn overall_selection(
    plan: ParquetAccessPlan,
    groups: &[RowGroupMetaData],
) -> Result<Option<RowSelection>, ReadError> {
    let accesses = plan.into_inner();
    if !accesses
        .iter()
        .any(|access| matches!(access, RowGroupAccess::Selection(_)))
    {
        return Ok(None);
    }
    let mut selectors = Vec::new();
    for (index, (access, group)) in accesses.into_iter().zip(groups).enumerate() {
        let rows = row_count(u64::try_from(group.num_rows()).unwrap_or(0));
        match access {
            RowGroupAccess::Skip => {}
            RowGroupAccess::Scan => selectors.push(RowSelector::select(rows)),
            RowGroupAccess::Selection(selection) => {
                let selection: Vec<RowSelector> = selection.into();
                let selected: usize = selection.iter().map(|s| s.row_count).sum();
                if selected != rows {
                    return Err(ReadError::Columnar(format!(
                        "row group {index} has {rows} rows but its selection covers {selected}"
                    )));
                }
                selectors.extend(selection);
            }
        }
    }
    Ok(Some(RowSelection::from(selectors)))
}

/// `parquet` with its Arrow schema resolved as the eager open resolves it
/// (default options), so a rebuilt [`ParsedFooter::Resident`] decodes the file
/// exactly as the one it replaces did.
fn resolve_arrow(parquet: Arc<ParquetMetaData>) -> Result<ArrowReaderMetadata, ReadError> {
    Ok(
        ArrowReaderMetadata::try_new(parquet, ArrowReaderOptions::new())
            .map_err(footer::FooterError::from)?,
    )
}

impl MetadataFetch for &mut LazyMetadataFetch {
    fn fetch(&mut self, range: Range<u64>) -> BoxFuture<'_, ParquetResult<Bytes>> {
        let source = Arc::clone(&self.source);
        async move {
            let len = range.end.checked_sub(range.start).ok_or_else(|| {
                ParquetError::General(format!("invalid metadata range {range:?}"))
            })?;
            source
                .range(range.start, len)
                .await
                .map_err(|error| ParquetError::External(Box::new(error)))
        }
        .boxed()
    }
}

impl fmt::Debug for SuperfileReader {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SuperfileReader")
            .field("id_column", &self.id_column)
            .field("n_docs", &self.n_docs)
            .field("has_fts", &self.fts.is_some())
            .field("has_vec", &self.has_vectors())
            .field("bytes_len", &self.bytes.as_ref().map(|b| b.len()))
            .finish()
    }
}

/// What a table scan needs from a superfile's footer, beyond the footer itself. It depends only
/// on the file, so one copy serves every statement that scans the file.
#[derive(Debug, PartialEq)]
pub(crate) struct ScanShape {
    /// Rows in each row group.
    pub(crate) row_counts: Arc<[u32]>,
    /// The byte where the last row group ends, for a file that keeps a range index after its row
    /// groups; `None` for any other file.
    pub(crate) rows_end: Option<u64>,
    /// Each column's size, by name.
    pub(crate) columns: Arc<HashMap<String, ColumnShape>>,
    /// The decoded size of the page-indexed footer this shape was read from.
    pub(crate) footer_bytes: u64,
}

/// A column's size over a file's row groups. A list or struct column is stored as several parts,
/// counted together.
#[derive(Debug, Default, PartialEq)]
pub(crate) struct ColumnShape {
    /// Bytes before compression.
    pub(crate) bytes: u64,
    /// Data pages; `None` without a page index.
    pub(crate) pages: Option<u64>,
    /// An estimate of what the column takes decoded in one row group: each part's bytes in the
    /// row group where it takes most, added up.
    pub(crate) largest_row_group_bytes: u64,
}

impl SuperfileReader {
    /// Open from a complete superfile byte buffer (i.e. the bytes
    /// returned by `SuperfileBuilder::finish`, or read from disk / S3
    /// / etc.). CRC verification on by default; use [`open_with`]
    /// for the fast path on trusted storage.
    pub fn open(bytes: Bytes) -> Result<Self, ReadError> {
        Self::open_with(bytes, OpenOptions::default())
    }

    /// Open a superfile via a shared [`LazyByteSource`].
    ///
    /// Cold-open range budget:
    ///
    /// 1. **1-2 GETs** for the Parquet footer (`inf.*` KV
    ///    metadata + Arrow schema), via
    ///    `format::footer::read_parquet_metadata_lazy`.
    /// 2. **3-4 GETs** for the embedded vector subsection, via
    ///    `VectorReader::open_lazy` (outer header, directory + CRC,
    ///    subsection headers, and Sq8 codec_meta when present).
    /// 3. **2-3 GETs** for the embedded FTS subsection, via
    ///    `FtsReader::open_lazy` (header, doc-lengths directory, and the
    ///    doc-id map when the file has one; the dictionary, each column's
    ///    length array and the postings stay lazy until a query needs
    ///    them).
    ///
    /// Total open budget is small exact metadata ranges rather than
    /// whole-subsection/speculative slabs. Subsequent vector queries
    /// fetch centroids, cluster indexes, and per-cluster blocks on
    /// demand via the source.
    ///
    /// The returned reader does **not** hold the full superfile;
    /// `parquet_bytes()` returns `None`. Callers that need the
    /// full Parquet bytes (DataFusion register, DuckDB,
    /// pyarrow) must use the eager [`open`] path.
    ///
    /// [`open`]: SuperfileReader::open
    pub async fn open_lazy(source: Arc<dyn LazyByteSource>) -> Result<Self, ReadError> {
        Self::open_lazy_with(source, OpenOptions::default()).await
    }

    /// Like [`open_lazy`] but with explicit [`OpenOptions`].
    ///
    /// Lazy opens do not run whole-superfile CRC scans. Forcing CRC
    /// verification here would require reading the full superfile through
    /// range GETs, which is exactly what the lazy path is meant to avoid;
    /// the embedded vector/FTS lazy readers therefore use their
    /// object-store options (`verify_crc = false`) while eager cache
    /// promotion can verify after the full superfile is materialized.
    ///
    /// [`open_lazy`]: SuperfileReader::open_lazy
    #[cfg_attr(feature = "detailed-tracing", tracing::instrument(skip_all))]
    pub async fn open_lazy_with(
        source: Arc<dyn LazyByteSource>,
        _opts: OpenOptions,
    ) -> Result<Self, ReadError> {
        Self::open_lazy_as(source, Vectors::Open).await
    }

    /// [`open_lazy_with`](Self::open_lazy_with), opening the vector index only
    /// when `vectors` says so: a caller that only reads rows never pays for it,
    /// and one that searches vectors later opens it with
    /// [`open_vectors`](Self::open_vectors).
    pub(crate) async fn open_lazy_as(
        source: Arc<dyn LazyByteSource>,
        vectors: Vectors,
    ) -> Result<Self, ReadError> {
        // 1. Fetch the Parquet footer (≤ 2 GETs).
        let metadata =
            footer::read_parquet_metadata_lazy(source.as_ref(), DEFAULT_TAIL_SPECULATIVE_BYTES)
                .await
                .map_err(ReadError::Footer)?;
        let kv_map = footer::extract_kv_map(&metadata).map_err(ReadError::Footer)?;

        // 2. Validate required KVs + format version (same
        //    checks as the eager `open_with` path).
        for k in kv::REQUIRED {
            if !kv_map.contains_key(*k) {
                return Err(ReadError::MissingKv(k));
            }
        }
        let format_value = kv_map.get(kv::FORMAT).expect("checked above");
        if format_value != kv::FORMAT_VALUE {
            return Err(ReadError::MalformedKv(format!(
                "{} expected {:?}, got {:?}",
                kv::FORMAT,
                kv::FORMAT_VALUE,
                format_value
            )));
        }
        let version_str = kv_map.get(kv::FORMAT_VERSION).expect("checked above");
        let version = format::Version::parse(version_str).ok_or_else(|| {
            ReadError::Malformed(format!("format-version {version_str:?} does not parse"))
        })?;
        if !version.is_compatible_with_current() {
            return Err(ReadError::UnsupportedVersion(version_str.clone()));
        }

        let id_column = kv_map.get(kv::ID_COLUMN).expect("checked above").clone();
        let n_docs: u64 = kv_map
            .get(kv::N_DOCS)
            .expect("checked above")
            .parse()
            .map_err(|_| ReadError::MalformedKv(format!("{} not a u64", kv::N_DOCS)))?;

        // 3. Arrow schema from decoded Parquet metadata — no
        //    extra range GET. The parsed footer is retained on the
        //    reader (`footer`) so later consumers (the SQL scan
        //    path) never re-fetch or re-parse it.
        let file_meta = metadata.file_metadata();
        let schema = Arc::new(
            parquet_to_arrow_schema(file_meta.schema_descr(), file_meta.key_value_metadata())
                .map_err(|e| ReadError::Footer(footer::FooterError::Parquet(e)))?,
        );
        let parquet_meta = Arc::new(metadata);

        // 4 + 5. Vector + FTS subsections — Tail-fetch path:
        //   fires both subsection fetches **concurrently** via
        //   `futures::try_join!`. The two subsections live at
        //   disjoint offsets (parquet body → fts → vec → footer
        //   in the layout produced by `splice_index_blobs`)
        //   so neither depends on the other; on a network-backed
        //   `LazyByteSource` this collapses two serial RTTs
        //   into one parallel RTT. On warm/in-memory sources
        //   both branches resolve through the sync zero-copy
        //   path with no extra cost.
        //
        // Each branch validates its `inf.{fts,vec}.*` KV
        // shape before starting any I/O so partial-KV
        // misconfigurations fail fast (and don't trigger a
        // wasted range GET).
        let vec_present = all_present(&kv_map, kv::VEC_KEYS);
        if !vec_present && any_present(&kv_map, kv::VEC_KEYS) && !packed_without_vectors(&kv_map) {
            return Err(ReadError::MalformedKv(
                "partial inf.vec.* keys present".into(),
            ));
        }
        let fts_present = all_present(&kv_map, kv::FTS_KEYS);
        if !fts_present && any_present(&kv_map, kv::FTS_KEYS) {
            return Err(ReadError::MalformedKv(
                "partial inf.fts.* keys present".into(),
            ));
        }

        let vec_layout = vector_layout_from_kv(&kv_map);
        let unopened_vec = if vec_present && vec_layout != VectorLayout::CellPosting {
            let off = parse_u64(&kv_map, kv::VEC_OFFSET)?;
            let len = parse_u64(&kv_map, kv::VEC_LENGTH)?;
            let columns_json = kv_map.get(kv::VEC_COLUMNS).expect("checked").clone();
            let columns: Vec<VectorColumnConfig> = serde_json::from_str(&columns_json)
                .map_err(|e| ReadError::Malformed(format!("inf.vec.columns JSON: {e}")))?;
            Some(UnopenedVectors {
                source: Arc::new(LazySubSource::new(Arc::clone(&source), off, len)),
                columns_json,
                columns: columns.into(),
            })
        } else {
            None
        };
        let vec_fut = async {
            match &unopened_vec {
                Some(blob) if vectors == Vectors::Open => blob.open().await.map(Some),
                _ => Ok(None),
            }
        };

        let fts_fut = async {
            if !fts_present {
                return Ok::<_, ReadError>(None);
            }
            let off = parse_u64(&kv_map, kv::FTS_OFFSET)?;
            let len = parse_u64(&kv_map, kv::FTS_LENGTH)?;
            let cols_json = kv_map.get(kv::FTS_COLUMNS).expect("checked");
            let sub: Arc<dyn LazyByteSource> =
                Arc::new(LazySubSource::new(Arc::clone(&source), off, len));
            let reader =
                FtsReader::open_lazy(sub, cols_json, fts_reader::OpenOptions::for_object_store())
                    .await?;
            Ok(Some(reader))
        };

        let (vec, fts) = futures::try_join!(vec_fut, fts_fut)?;
        // Lazy reads use the sidecar only to fetch every `_id` at once, a
        // shortcut with the Parquet column behind it, so a malformed location
        // switches the shortcut off rather than failing the open.
        let id_sidecar = id_sidecar_location(&kv_map, source.size()).unwrap_or_else(|error| {
            warn!(%error, "ignoring the stable-id sidecar of a lazily opened superfile");
            None
        });
        // Likewise the range index: a shortcut over the Parquet column it
        // indexes, which a range scans when the region is unusable.
        let range_region = range_region_location(&kv_map, source.size()).unwrap_or_else(|error| {
            warn!(%error, "ignoring the range index of a lazily opened superfile");
            None
        });
        // And the typed paths: the scan parses where they are unusable.
        let paths_region = paths_region_location(&kv_map, source.size()).unwrap_or_else(|error| {
            warn!(%error, "ignoring the typed JSON paths of a lazily opened superfile");
            None
        });

        Ok(Self {
            bytes: None,
            footer: ArcSwap::from_pointee(Footer::lazy(parquet_meta)),
            page_index_loaded: OnceCell::new(),
            scan_footer: OnceLock::new(),
            scan_shape: OnceLock::new(),
            footer_counted: AtomicU64::new(0),
            footer_counted_indexed: AtomicBool::new(false),
            scan_footer_heap_counted: AtomicBool::new(false),
            source: Some(source),
            schema,
            schema_bytes: OnceLock::new(),
            id_column,
            n_docs,
            packed_without_vectors: packed_without_vectors(&kv_map),
            fts,
            scored_fts: RwLock::new(None),
            vec: OnceCell::new_with(vec),
            unopened_vec,
            // No resident bytes to slice on the lazy path; a read of a few
            // `_id`s goes through the Parquet id column, and a read of every
            // one fetches the sidecar through `fetch_id_sidecar`.
            id_sidecar,
            id_sidecar_broken: AtomicBool::new(false),
            id_blocks: OnceCell::new(),
            range_region,
            range_directory: OnceCell::new(),
            paths_region,
            typed_paths: OnceCell::new(),
            typed_scan_footer: Mutex::new(None),
            id_directory: OnceCell::new(),
            resident_hole: None,
            loads: LoadWatch::default(),
        })
    }

    /// Tell `hint` which ranges of the vector blob a query reads next. Only for
    /// a reader whose bytes are a slice of the mapping `hint` advises.
    pub(crate) fn set_range_hint(&mut self, hint: Arc<dyn RangeHint>) {
        if let Some(vec) = self.vec.get_mut() {
            vec.set_range_hint(hint);
        }
    }

    /// Open with explicit options. `OpenOptions { verify_crc: false }`
    /// skips both the whole-blob and per-subsection CRC scans — at
    /// 1M × 384 cold open drops from ~132 ms to ~2 ms. Use this when
    /// the underlying storage is trusted or CRC verification is
    /// performed elsewhere.
    pub fn open_with(bytes: Bytes, opts: OpenOptions) -> Result<Self, ReadError> {
        Self::open_parsing_footer(bytes, opts, Vectors::Open)
    }

    /// Check a copy saved without its vector blob as a whole file is checked as it lands, by
    /// [`Self::open_with`] with `verify_crc`: the same checks, the vector blob aside.
    pub(crate) fn check_without_vectors(bytes: Bytes) -> Result<(), ReadError> {
        Self::open_parsing_footer(bytes, OpenOptions { verify_crc: true }, Vectors::Skip).map(drop)
    }

    /// [`Self::open_with`], opening the vector blob as `vectors` says.
    fn open_parsing_footer(
        bytes: Bytes,
        opts: OpenOptions,
        vectors: Vectors,
    ) -> Result<Self, ReadError> {
        // 1. Read all KV metadata via the footer module.
        let kv_map = footer::read_kv_metadata(&bytes)?;
        Self::open_resident(bytes, kv_map, opts, vectors, |bytes| {
            ArrowReaderMetadata::load(bytes, ArrowReaderOptions::new())
                .map_err(|e| ReadError::Footer(footer::FooterError::Parquet(e)))
        })
    }

    /// [`Self::open_with`] over `bytes` whose footer `parquet` another reader of the same file
    /// already decoded (see [`Self::parquet_metadata`]): the footer is shared, not parsed again,
    /// and neither is its page index when that one loaded it. The tail of `bytes` is still
    /// checked, so a copy with a damaged footer is refused.
    pub(crate) fn open_with_footer(
        bytes: Bytes,
        parquet: Arc<ParquetMetaData>,
        opts: OpenOptions,
    ) -> Result<Self, ReadError> {
        footer::footer_range(&bytes).map_err(ReadError::Footer)?;
        let kv_map = footer::extract_kv_map(&parquet).map_err(ReadError::Footer)?;
        Self::open_resident(bytes, kv_map, opts, Vectors::Open, |_| {
            resolve_arrow(parquet)
        })
    }

    /// The eager open after its key-value metadata is read; `parse_footer` gives the parsed footer
    /// once the keys check out. The vector blob is opened as `vectors` says.
    fn open_resident(
        bytes: Bytes,
        kv_map: footer::KvMap,
        opts: OpenOptions,
        vectors: Vectors,
        parse_footer: impl FnOnce(&Bytes) -> Result<ArrowReaderMetadata, ReadError>,
    ) -> Result<Self, ReadError> {
        // 2. Validate required keys + format version.
        for k in kv::REQUIRED {
            if !kv_map.contains_key(*k) {
                return Err(ReadError::MissingKv(k));
            }
        }
        let format_value = kv_map.get(kv::FORMAT).expect("checked above");
        if format_value != kv::FORMAT_VALUE {
            return Err(ReadError::MalformedKv(format!(
                "{} expected {:?}, got {:?}",
                kv::FORMAT,
                kv::FORMAT_VALUE,
                format_value
            )));
        }
        let version_str = kv_map.get(kv::FORMAT_VERSION).expect("checked above");
        let version = format::Version::parse(version_str).ok_or_else(|| {
            ReadError::Malformed(format!("format-version {version_str:?} does not parse"))
        })?;
        if !version.is_compatible_with_current() {
            return Err(ReadError::UnsupportedVersion(version_str.clone()));
        }

        let id_column = kv_map.get(kv::ID_COLUMN).expect("checked above").clone();
        let n_docs: u64 = kv_map
            .get(kv::N_DOCS)
            .expect("checked above")
            .parse()
            .map_err(|_| ReadError::MalformedKv(format!("{} not a u64", kv::N_DOCS)))?;

        // 3. Parse the Parquet metadata once and cache it on the reader.
        //    `Bytes` implements `ChunkReader` directly so this is
        //    zero-copy, and every later `take_by_local_doc_ids` reuses
        //    this `ArrowReaderMetadata` instead of re-parsing the footer
        //    per call.
        //
        //    The page index — a decoded min/max pair per page, per column,
        //    per row group — is deliberately NOT parsed here. It exists to
        //    let `RowSelection` skip pages on targeted reads, and only the
        //    take and SQL-scan paths use it; BM25 and COUNT never touch it.
        //    Parsing it at open put tens of MiB on the heap per superfile
        //    for every reader, including the fan-out readers that will
        //    only ever count. `parquet_metadata_with_page_index` parses it
        //    on first use instead, from these same resident bytes, so the
        //    paths that need it see identical metadata and pay no I/O for
        //    it either way.
        let arrow_meta = parse_footer(&bytes)?;
        let schema = arrow_meta.schema().clone();

        // 4. If FTS keys present, slice + open FtsReader.
        let fts = if all_present(&kv_map, kv::FTS_KEYS) {
            let off = parse_u64(&kv_map, kv::FTS_OFFSET)?;
            let len = parse_u64(&kv_map, kv::FTS_LENGTH)?;
            let cols_json = kv_map.get(kv::FTS_COLUMNS).expect("checked");
            let blob = slice_or_err(&bytes, off, len, "FTS")?;
            Some(FtsReader::open_with(
                blob,
                cols_json,
                fts_reader::OpenOptions {
                    verify_crc: opts.verify_crc,
                },
            )?)
        } else if any_present(&kv_map, kv::FTS_KEYS) {
            return Err(ReadError::MalformedKv(
                "partial inf.fts.* keys present".into(),
            ));
        } else {
            None
        };

        // 5. Vector path mirrors FTS (cell posting blobs are scanned separately).
        let vec_layout = vector_layout_from_kv(&kv_map);
        let vec = if all_present(&kv_map, kv::VEC_KEYS) {
            if vec_layout == VectorLayout::CellPosting {
                None
            } else {
                let off = parse_u64(&kv_map, kv::VEC_OFFSET)?;
                let len = parse_u64(&kv_map, kv::VEC_LENGTH)?;
                let cols_json = kv_map.get(kv::VEC_COLUMNS).expect("checked");
                let blob = slice_or_err(&bytes, off, len, "vector")?;
                // The footer's keys and bounds are checked either way; only the blob is skipped.
                (vectors == Vectors::Open)
                    .then(|| {
                        VectorReader::open_with(
                            blob,
                            cols_json,
                            vector_reader::OpenOptions {
                                verify_crc: opts.verify_crc,
                            },
                        )
                    })
                    .transpose()?
            }
        } else if any_present(&kv_map, kv::VEC_KEYS) && !packed_without_vectors(&kv_map) {
            return Err(ReadError::MalformedKv(
                "partial inf.vec.* keys present".into(),
            ));
        } else {
            None
        };

        // 6. Stable-id sidecar (optional): every row's `_id` in row order,
        //    packed (`superfile::ids`) or raw (a little-endian `i128` per
        //    doc). Recorded so `take_by_local_doc_ids` answers `_id` without
        //    decoding the Parquet id pages. Absent on superfiles written
        //    before it existed, which then read the Parquet column. Only its
        //    shape is checked here (a packed header, or a raw length); each
        //    packed block is checked when it is read.
        let id_sidecar = id_sidecar_location(&kv_map, bytes.len() as u64)?;
        if let Some(loc) = id_sidecar {
            loc.slice(&bytes, n_docs).check()?;
        }

        // 7. Range index region (optional): located here, its directory
        //    parsed on the first range read.
        let range_region = range_region_location(&kv_map, bytes.len() as u64)?;

        // 8. Typed JSON paths region (optional): located here, read with the
        //    page index. A scan parses where it is unusable.
        let paths_region =
            paths_region_location(&kv_map, bytes.len() as u64).unwrap_or_else(|error| {
                warn!(%error, "ignoring the typed JSON paths of a superfile");
                None
            });

        Ok(Self {
            bytes: Some(bytes),
            footer: ArcSwap::from_pointee(Footer::resident(arrow_meta)),
            // Set by `parquet_metadata_with_page_index` on first use.
            page_index_loaded: OnceCell::new(),
            scan_footer: OnceLock::new(),
            scan_shape: OnceLock::new(),
            footer_counted: AtomicU64::new(0),
            footer_counted_indexed: AtomicBool::new(false),
            scan_footer_heap_counted: AtomicBool::new(false),
            source: None,
            schema,
            schema_bytes: OnceLock::new(),
            id_column,
            n_docs,
            packed_without_vectors: packed_without_vectors(&kv_map),
            fts,
            scored_fts: RwLock::new(None),
            vec: OnceCell::new_with(vec),
            unopened_vec: None,
            id_sidecar,
            id_sidecar_broken: AtomicBool::new(false),
            id_blocks: OnceCell::new(),
            range_region,
            range_directory: OnceCell::new(),
            paths_region,
            typed_paths: OnceCell::new(),
            typed_scan_footer: Mutex::new(None),
            id_directory: OnceCell::new(),
            resident_hole: None,
            loads: LoadWatch::default(),
        })
    }

    /// The memory this reader holds beyond its file's bytes, as far as it is
    /// counted: the parsed footer (with its page index once a scan loaded
    /// it), the scan's own copy when it is a separate parse, and what reads
    /// have loaded since open: the FTS doc-id map, norms and block tables,
    /// the scored view's decode tables, the vector columns' parsed quantizer
    /// and norms, the range directory, and the id sidecar's directory and
    /// block bounds. Grows as reads load more, so a
    /// holder that keeps the reader watches its loads ([`Self::watch_loads`])
    /// and weighs it again as each lands.
    ///
    /// The Arrow schema counts too: each reader parses its own, field names
    /// and the footer's key-value metadata included, so on a wide table it
    /// rivals the parsed footer.
    ///
    /// A superfile with typed JSON paths also counts their footer, and the
    /// scan footer spliced with it.
    ///
    /// A lazy reader also counts the buffers its sources keep: the open
    /// batch (the file's tail, which carries the footer, and the vector and
    /// FTS open ranges), and the headers and directories the vector and FTS
    /// readers read as they opened, and the tables that find those ranges. A
    /// byte or table several of them share counts once.
    ///
    /// The vector reader counts its columns' structures too: a multi-cell
    /// blob opens one column per cell, so they grow with the file.
    ///
    /// Not counted: the vector columns' transposed codes, which hold their
    /// own reservations against the connection's budget, and the fixed size
    /// of this reader's own struct.
    pub(crate) fn held_bytes(&self) -> usize {
        let footer = self.footer.load();
        let parquet = footer.parquet();
        let scan = self
            .scan_footer
            .get()
            .filter(|scan| !Arc::ptr_eq(*scan, parquet))
            .map_or(0, |scan| scan.memory_size());
        // The typed JSON paths' footer, and the scan footer spliced with it.
        let typed = self
            .typed_paths
            .get()
            .and_then(Option::as_ref)
            .map_or(0, |typed| typed.memory_size())
            + self
                .typed_scan_footer
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .as_ref()
                .map_or(0, |(_, spliced)| spliced.memory_size());
        let scored = self
            .scored_fts
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .as_ref()
            .map_or(0, |(_, view)| view.view_held_bytes());
        let (mut buffers, mut tables) = (Vec::new(), Vec::new());
        if let Some(source) = &self.source {
            source.held_buffers(&mut buffers);
            source.held_tables(&mut tables);
        }
        if let Some(fts) = &self.fts {
            fts.held_buffers(&mut buffers);
            fts.held_tables(&mut tables);
        }
        if let Some(vec) = self.vec.get() {
            vec.held_buffers(&mut buffers);
            vec.held_tables(&mut tables);
        }
        let schema = *self
            .schema_bytes
            .get_or_init(|| schema_heap_bytes(&self.schema));
        footer.heap_bytes()
            + schema
            + footer.resolved_bytes(schema)
            + scan
            + typed
            + scored
            + held_buffer_bytes(&mut buffers)
            + held_table_bytes(&mut tables)
            + self.fts.as_ref().map_or(0, FtsReader::held_bytes)
            + self.vec.get().map_or(0, VectorReader::held_bytes)
            + self
                .range_directory
                .get()
                .map_or(0, |directory| directory.held_bytes())
            + self.id_directory.get().map_or(0, Bytes::len)
            + self.id_blocks_bytes()
    }

    /// Heap bytes of the id sidecar's block bounds and orders, once read
    /// ([`Self::id_blocks`]).
    fn id_blocks_bytes(&self) -> usize {
        self.id_blocks.get().map_or(0, |blocks| {
            blocks.bounds.len() * (size_of::<(i128, i128)>() + 2 * size_of::<u32>())
        })
    }

    /// Call `listener` after each read that loads something this reader
    /// keeps, with none of the reader's locks held, so it can weigh the
    /// reader again ([`Self::held_bytes`]). The first listener set stays.
    ///
    /// Not reported: a scored view's decode tables, a kilobyte a column
    /// derived as the view first scores, and loads made by the blocking
    /// fallbacks that callers outside a query use. Those count from the
    /// reader's next weighing.
    pub(crate) fn watch_loads(&self, listener: LoadListener) {
        self.loads.watch(&listener);
        if let Some(fts) = &self.fts {
            fts.watch_loads(&listener);
        }
        if let Some(vec) = self.vec.get() {
            vec.watch_loads(&listener);
        }
    }

    /// Keep the postings and positions this file's full-text reads fetch in
    /// `kept`, its table's kept ranges, and serve later reads from there.
    pub(crate) fn keep_ranges_in(&self, kept: KeptRangesHandle) {
        if let Some(fts) = &self.fts {
            fts.keep_ranges_in(kept);
        }
    }

    /// A reader of the same file holding only what describes it: the parsed
    /// footer with its page index, what a scan derived from them, the
    /// open's buffers (the file's tail and the index headers and directories
    /// read at open), the full-text dictionaries' block indexes, the vector
    /// columns' open-time structures, and the directories of the id sidecar
    /// and the range index. Nothing a read loaded from the file's data comes
    /// along: the doc-id map and its pages, norms, block tables, side
    /// dictionaries, the scored view, the id sidecar's block bounds, the
    /// vector norms, transposed codes and stashed id region. For a table
    /// that keeps only metadata between queries
    /// ([`KeepBetweenQueries::Metadata`](crate::supertable::KeepBetweenQueries)):
    /// the next query reads those again. A caller still holding this reader
    /// keeps what it loaded until it lets go; nothing it loads from now on
    /// reaches the new one.
    pub(crate) fn without_query_data(&self) -> Self {
        // Flag before footer, as `loaded_parquet_metadata_with_page_index` reads them: a load
        // stores the indexed footer before it sets the flag, so a flag copied set comes with
        // an indexed footer.
        let page_index_loaded = self.page_index_loaded.clone();
        // A footer of its own: types resolved through this reader from now on
        // would otherwise reach the new one uncounted.
        let footer = ArcSwap::from_pointee(Footer::clone(&self.footer.load()));
        Self {
            bytes: self.bytes.clone(),
            footer,
            page_index_loaded,
            scan_footer: self.scan_footer.clone(),
            scan_shape: self.scan_shape.clone(),
            footer_counted: AtomicU64::new(0),
            footer_counted_indexed: AtomicBool::new(false),
            scan_footer_heap_counted: AtomicBool::new(false),
            source: self.source.clone(),
            schema: Arc::clone(&self.schema),
            schema_bytes: self.schema_bytes.clone(),
            id_column: self.id_column.clone(),
            n_docs: self.n_docs,
            packed_without_vectors: self.packed_without_vectors,
            fts: self.fts.as_ref().map(FtsReader::without_query_data),
            scored_fts: RwLock::new(None),
            vec: OnceCell::new_with(self.vec.get().map(VectorReader::without_query_data)),
            unopened_vec: self.unopened_vec.clone(),
            id_sidecar: self.id_sidecar,
            id_sidecar_broken: AtomicBool::new(self.id_sidecar_broken.load(Ordering::Relaxed)),
            id_blocks: OnceCell::new(),
            id_directory: self.id_directory.clone(),
            range_region: self.range_region,
            range_directory: self.range_directory.clone(),
            paths_region: self.paths_region,
            typed_paths: self.typed_paths.clone(),
            typed_scan_footer: Mutex::new(
                self.typed_scan_footer
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .clone(),
            ),
            resident_hole: self.resident_hole,
            loads: LoadWatch::default(),
        }
    }

    /// What reads have loaded into this reader from the file's data, which
    /// [`Self::without_query_data`] leaves out, in bytes; a cache it does not
    /// weigh counts as a byte when it holds anything. Zero for a reader no
    /// query has loaded data into, which need not be replaced.
    pub(crate) fn query_data_bytes(&self) -> usize {
        let scored = self
            .scored_fts
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .as_ref()
            .map_or(0, |(_, view)| view.held_bytes().max(1));
        // A cache holding anything counts as a byte at least.
        let id_blocks = if self.id_blocks.get().is_some() {
            self.id_blocks_bytes().max(1)
        } else {
            0
        };
        scored
            + id_blocks
            + self.fts.as_ref().map_or(0, FtsReader::query_data_bytes)
            + self.vec.get().map_or(0, VectorReader::query_data_bytes)
    }

    /// Where in the file the metadata this reader keeps after reads loaded it
    /// lies, by what it is: the term dictionary's index and the range index's
    /// directory, once loaded. For a test that a table keeping only metadata
    /// does not read them again.
    #[cfg(test)]
    pub(crate) fn kept_metadata_ranges(&self) -> Vec<(&'static str, Range<u64>)> {
        let mut ranges = Vec::new();
        let fts_offset = self
            .parquet_metadata()
            .file_metadata()
            .key_value_metadata()
            .and_then(|kvs| kvs.iter().find(|kv| kv.key == kv::FTS_OFFSET))
            .and_then(|kv| kv.value.as_deref()?.parse::<u64>().ok());
        if let (Some(fts), Some(offset)) = (&self.fts, fts_offset)
            && let Some(index) = fts.kept_dict_index_range()
        {
            ranges.push((
                "dictionary index",
                offset + index.start as u64..offset + index.end as u64,
            ));
        }
        if let Some(loc) = self.range_region
            && self.range_directory.initialized()
        {
            ranges.push((
                "range directory",
                loc.offset..loc.offset + loc.directory_len,
            ));
        }
        ranges
    }

    /// Whether this file is cell-packed with no row holding a vector
    /// ([`packed_without_vectors`]): it has no vector blob by design.
    pub(crate) fn is_packed_without_vectors(&self) -> bool {
        self.packed_without_vectors
    }

    /// The file's footer metadata: the parse made at open, or the
    /// page-indexed one once something has loaded it. The SQL scan path
    /// serves row-group counts and DataFusion's parquet opener from this
    /// instead of re-reading the footer per query.
    pub fn parquet_metadata(&self) -> Arc<ParquetMetaData> {
        Arc::clone(self.footer.load().parquet())
    }

    /// [`Self::parquet_metadata_with_page_index`] when it needs no read or
    /// decode: the open already loaded the page indexes, or an earlier call
    /// did. `None` means that call would do work.
    pub(crate) fn loaded_parquet_metadata_with_page_index(&self) -> Option<Arc<ParquetMetaData>> {
        // Flag before footer: the load stores the indexed footer before it
        // sets the flag, so a set flag means the footer read next is indexed.
        let loaded = self.page_index_loaded.initialized();
        let footer = self.footer.load();
        let parquet = footer.parquet();
        // The typed paths load with the page index: until they have, the
        // load is still to do.
        let typed = self.paths_region.is_none() || self.typed_paths.initialized();
        ((loaded
            || parquet
                .page_index()
                .is_some_and(|index| index.has_offset_indexes()))
            && typed)
            .then(|| Arc::clone(parquet))
    }

    /// Parquet metadata with the page indexes (column + offset) loaded
    /// when the file has them.
    ///
    /// Loaded once per reader: a lazy reader fetches only the page-index
    /// range through its byte source, a resident one parses it out of its
    /// own bytes, and concurrent first callers wait on that one load. The
    /// result replaces the footer-only parse the reader held (see
    /// [`Footer`]), so the reader keeps one copy of its row-group metadata.
    ///
    /// Both indexes load together even though the take path needs only the
    /// offset index: the SQL scan serves this same parse to DataFusion's
    /// parquet opener, whose page pruning short-circuits only when the
    /// column index is present too. An index-complete parse here means the
    /// opener never fetches index bytes through the metered DataFusion
    /// store — which would make `sql_page_bytes` depend on how the reader
    /// happened to be opened (see `SuperfileObjectStore`).
    pub(crate) async fn parquet_metadata_with_page_index(
        &self,
    ) -> Result<Arc<ParquetMetaData>, ReadError> {
        if let Some(loaded) = self.loaded_parquet_metadata_with_page_index() {
            return Ok(loaded);
        }
        self.page_index_loaded
            .get_or_try_init(|| async {
                let current = self.footer.load_full();
                let indexed = match (&self.source, &self.bytes) {
                    (Some(source), _) => {
                        let mut loader = page_index_loader(current.parquet());
                        let mut fetch = LazyMetadataFetch {
                            source: Arc::clone(source),
                        };
                        loader
                            .load_page_index(&mut fetch)
                            .await
                            .map_err(footer::FooterError::from)?;
                        Arc::new(loader.finish().map_err(footer::FooterError::from)?)
                    }
                    // Resident: parse the index out of the bytes already in
                    // memory rather than going back to storage. Keeping this
                    // off the metered DataFusion store is what makes
                    // page-byte accounting independent of how the reader
                    // was opened.
                    (None, Some(bytes)) => page_index_from_bytes(current.parquet(), bytes)?,
                    (None, None) => return Ok(()),
                };
                self.footer.store(Arc::new(current.over(indexed)?));
                self.loads.loaded();
                Ok::<_, ReadError>(())
            })
            .await?;
        self.typed_paths().await;
        Ok(self.parquet_metadata())
    }

    /// The region's typed Parquet file, read once per reader: its directory,
    /// then its footer and page index. `None` when the superfile has no
    /// region, the region types no path or is of another revision of the
    /// JSON functions, or it cannot be read; the scan then parses, so a
    /// failure here is logged, not returned.
    async fn typed_paths(&self) -> Option<Arc<TypedPaths>> {
        let loc = self.paths_region?;
        self.typed_paths
            .get_or_init(|| async {
                match self.read_typed_paths(loc).await {
                    Ok(typed) => typed.map(Arc::new),
                    Err(error) => {
                        warn!(%error, "ignoring the typed JSON paths of a superfile");
                        None
                    }
                }
            })
            .await
            .clone()
    }

    /// What JSON function `function` reads at `path` of the JSON column with
    /// table id `field_id` over every row, from the typed column's
    /// statistics ([`TypedPaths::stats`]). `None` when the superfile has no
    /// typed paths or they do not answer it.
    pub(crate) async fn typed_path_stats(
        &self,
        field_id: u32,
        path: &str,
        function: usize,
    ) -> Option<PathStats> {
        self.typed_paths().await?.stats(field_id, path, function)
    }

    async fn read_typed_paths(
        &self,
        loc: PathsRegionLocation,
    ) -> Result<Option<TypedPaths>, Box<dyn std::error::Error + Send + Sync>> {
        let source = self.byte_source();
        let head = source.range(loc.offset, loc.directory_len).await?;
        let directory = PathsDirectory::parse(&head)?;
        if directory.revision != json_paths::REVISION {
            return Ok(None);
        }
        let Some(typed) = directory.typed else {
            return Ok(None);
        };
        if typed.end > loc.len {
            return Err("typed paths file past the region".into());
        }
        let base = loc.offset + typed.start;
        let len = typed.end - typed.start;
        let mut fetch = LazyMetadataFetch {
            source: Arc::new(LazySubSource::new(source, base, len)),
        };
        let meta = ParquetMetaDataReader::new()
            .with_page_index_policy(PageIndexPolicy::Optional)
            .load_and_finish(&mut fetch, len)
            .await?;
        Ok(Some(TypedPaths::new(meta, base)?))
    }

    /// `footer`, this superfile's scan footer, with the typed JSON paths'
    /// columns spliced in when the superfile has them
    /// ([`json_paths_scan::splice`]); `footer` itself otherwise. The splice
    /// is made once per scan footer and shared.
    pub(crate) fn with_typed_paths(&self, footer: Arc<ParquetMetaData>) -> Arc<ParquetMetaData> {
        let Some(Some(typed)) = self.typed_paths.get() else {
            return footer;
        };
        let mut slot = self
            .typed_scan_footer
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if let Some((from, spliced)) = slot.as_ref()
            && Arc::ptr_eq(from, &footer)
        {
            return Arc::clone(spliced);
        }
        match json_paths_scan::splice(&footer, typed) {
            Ok(spliced) => {
                let spliced = Arc::new(spliced);
                *slot = Some((footer, Arc::clone(&spliced)));
                spliced
            }
            Err(error) => {
                warn!(%error, "ignoring the typed JSON paths of a superfile");
                footer
            }
        }
    }

    /// Whether the superfile carries a typed JSON paths region.
    pub(crate) fn has_typed_paths(&self) -> bool {
        self.paths_region.is_some()
    }

    /// Bytes `span` (relative to the region's start) of the JSON paths
    /// region at `loc`, in one read.
    async fn paths_region_bytes(
        &self,
        loc: PathsRegionLocation,
        span: Range<u64>,
    ) -> Result<Bytes, ReadError> {
        if span.start > span.end || span.end > loc.len {
            return Err(ReadError::Malformed(
                "a JSON path dictionary block past its region".to_owned(),
            ));
        }
        self.byte_source()
            .range(loc.offset + span.start, span.end - span.start)
            .await
            .map_err(|source| ReadError::RangeFetch {
                what: "JSON path dictionary fetch",
                source,
            })
    }

    /// The words of the field at the key path `path` of the JSON column
    /// `field_id`, as the superfile's path dictionary counts them
    /// ([`json_paths::TextCounts`]): zero counts when the dictionary does not
    /// list the path. A dictionary that cannot be read is an error.
    pub(crate) async fn json_field_words(
        &self,
        field_id: u32,
        path: &str,
    ) -> Result<FieldWords, ReadError> {
        let Some(loc) = self.paths_region else {
            return Ok(FieldWords::NoDictionary);
        };
        let malformed = |error: json_paths::Malformed| ReadError::Malformed(error.to_string());
        let head = self.paths_region_bytes(loc, 0..loc.directory_len).await?;
        match PathsDirectory::version_of(&head) {
            Some(json_paths::VERSION) => {}
            Some(version) => return Ok(FieldWords::OtherVersion(version)),
            None => return Err(malformed(json_paths::Malformed::NO_MAGIC)),
        }
        let directory = PathsDirectory::parse(&head).map_err(malformed)?;
        if directory.column(field_id).is_none() {
            return Ok(FieldWords::NoDictionary);
        }
        let Some(block) = directory.block_of(field_id, path) else {
            return Ok(FieldWords::Counted(json_paths::TextCounts::default()));
        };
        let bytes = self.paths_region_bytes(loc, block).await?;
        let entry = directory
            .find_in_block(&bytes, field_id, path)
            .map_err(malformed)?;
        Ok(FieldWords::Counted(
            entry.map(|entry| entry.text).unwrap_or_default(),
        ))
    }

    test_visible! {
        /// Every path the superfile's JSON path dictionary records for
        /// `column`, in the dictionary's order, with what it records of each
        /// ([`PathSummary`]). `None` when the superfile keeps no dictionary
        /// for the column: the column stores no paths typed, or none of the
        /// superfile's rows holds a path. A directory or a block of the
        /// column that cannot be read is an error.
        #[cfg(any(test, feature = "test-helpers"))]
        async fn json_path_summaries(
            &self,
            column: &str,
        ) -> Result<Option<Vec<PathSummary>>, ReadError> {
            let Some(loc) = self.paths_region else {
                return Ok(None);
            };
            let Some(field_id) = self
                .schema()
                .fields()
                .iter()
                .find(|field| field.name() == column)
                .and_then(|field| field_id_of(field))
            else {
                return Ok(None);
            };
            let malformed = |error: json_paths::Malformed| ReadError::Malformed(error.to_string());
            let head = self.paths_region_bytes(loc, 0..loc.directory_len).await?;
            let directory = PathsDirectory::parse(&head).map_err(malformed)?;
            let Some(totals) = directory.column(field_id.0) else {
                return Ok(None);
            };
            if totals.paths == 0 {
                return Ok(Some(Vec::new()));
            }
            let Some(blocks) = directory.column_range(field_id.0) else {
                return Ok(Some(Vec::new()));
            };
            let bytes = self.paths_region_bytes(loc, blocks).await?;
            Ok(Some(
                directory
                    .column_entries(&bytes, field_id.0)
                    .map_err(malformed)?
                    .into_iter()
                    .map(PathSummary::of)
                    .collect(),
            ))
        }
    }

    test_visible! {
        /// [`Self::json_path_summaries`] of every column at once, keyed by
        /// column name, from one read of the directory and one of the
        /// blocks, rather than a directory read per column. A column absent
        /// from the map is one that call answers `None` for; a superfile
        /// that keeps no dictionary gives an empty map. The blocks are
        /// checked and decoded on the rayon pool, not the async thread.
        ///
        /// A directory or a block that cannot be read is an error for the
        /// whole call, as any column's paths may be in a damaged block. A
        /// caller that wants what can still be read calls
        /// [`Self::json_path_summaries`] per column on an error: that fails
        /// only for the columns whose blocks are damaged.
        #[cfg(any(test, feature = "test-helpers"))]
        async fn json_path_summaries_by_column(
            &self,
        ) -> Result<HashMap<String, Vec<PathSummary>>, ReadError> {
            let Some(loc) = self.paths_region else {
                return Ok(HashMap::new());
            };
            let malformed = |error: json_paths::Malformed| ReadError::Malformed(error.to_string());
            let head = self.paths_region_bytes(loc, 0..loc.directory_len).await?;
            let directory = PathsDirectory::parse(&head).map_err(malformed)?;
            let blocks = match directory.blocks_range() {
                Some(range) => Some(self.paths_region_bytes(loc, range).await?),
                None => None,
            };
            let schema = Arc::clone(self.schema());
            run_on_pool_unless_blocking(None, "JSON path summaries", move || {
                let mut by_field: HashMap<u32, Vec<PathSummary>> = HashMap::new();
                if let Some(blocks) = &blocks {
                    for entry in directory.every_entry(blocks)? {
                        by_field
                            .entry(entry.field_id)
                            .or_default()
                            .push(PathSummary::of(entry));
                    }
                }
                Ok(schema
                    .fields()
                    .iter()
                    .filter_map(|field| {
                        let field_id = field_id_of(field)?.0;
                        directory.column(field_id)?;
                        let summaries = by_field.remove(&field_id).unwrap_or_default();
                        Some((field.name().clone(), summaries))
                    })
                    .collect())
            })
            .await
            .map_err(|_| ReadError::TaskDropped("JSON path summaries"))?
            .map_err(malformed)
        }
    }

    /// The footer a table's scans of this superfile prune by: `derive`
    /// applied to `indexed`, the page-indexed footer
    /// ([`Self::parquet_metadata_with_page_index`]), on the first call, and
    /// the footer that call derived on every later one, so every query over
    /// the superfile shares one copy rather than deriving its own.
    ///
    /// One derivation per reader is sound because the table derives it
    /// from this superfile alone, its footer and its own manifest entry,
    /// and a superfile's entry never changes, so every caller passes the
    /// same `derive`. Concurrent first callers may each derive one; the
    /// first stored is kept and returned to all of them. One derived from
    /// statistics that could not all be read (`keepable` false after it) is
    /// returned, not kept.
    pub(crate) fn scan_footer<E>(
        &self,
        indexed: Arc<ParquetMetaData>,
        derive: impl FnOnce(Arc<ParquetMetaData>) -> Result<Arc<ParquetMetaData>, E>,
        keepable: impl FnOnce() -> bool,
    ) -> Result<Arc<ParquetMetaData>, E> {
        if let Some(footer) = self.scan_footer.get() {
            return Ok(Arc::clone(footer));
        }
        let derived = derive(indexed)?;
        if !keepable() {
            return Ok(derived);
        }
        let kept = Arc::clone(self.scan_footer.get_or_init(|| Arc::clone(&derived)));
        if Arc::ptr_eq(&kept, &derived) {
            self.loads.loaded();
        }
        Ok(kept)
    }

    /// What its parsed footer holds on the heap, measured as a scan measures it
    /// (`ScanShape::footer_bytes`), so either counts the same file the same. The Arrow schema is
    /// counted on neither, nor are the types resolved from it: together a fraction of the footer
    /// on a wide table.
    pub(crate) fn footer_heap_bytes(&self) -> u64 {
        self.footer.load().heap_bytes() as u64
    }

    /// The bytes more to count for this reader's footer, measured now at `bytes`: what it grew by
    /// since the most any count measured, so a page index loaded after a first count is counted
    /// too. `indexed` says the footer measured holds its page index.
    pub(crate) fn footer_charge(&self, bytes: u64, indexed: bool) -> u64 {
        if indexed {
            self.footer_counted_indexed.store(true, Ordering::Release);
        }
        bytes.saturating_sub(self.footer_counted.fetch_max(bytes, Ordering::AcqRel))
    }

    /// Whether a count measured this reader's footer with its page index: a scan, which measures
    /// that, then pays this one load per file.
    pub(crate) fn footer_counted_indexed(&self) -> bool {
        self.footer_counted_indexed.load(Ordering::Acquire)
    }

    /// True for the first caller only, for the scan footer this reader keeps, which a later
    /// statement may derive after the first one counted the parsed footer.
    pub(crate) fn first_scan_footer_heap_count(&self) -> bool {
        !self.scan_footer_heap_counted.load(Ordering::Acquire)
            && !self.scan_footer_heap_counted.swap(true, Ordering::AcqRel)
    }

    /// Whether `footer` is a scan footer this reader keeps apart from its parsed one.
    pub(crate) fn keeps_scan_footer(&self, footer: &Arc<ParquetMetaData>) -> bool {
        !Arc::ptr_eq(self.footer.load().parquet(), footer)
    }

    /// This file's scan shape: `build` on the first call, the same one on every later call. A
    /// table builds a provider per statement, so without this each statement walked every footer.
    /// Concurrent first callers may each build one; the first stored is kept, as in
    /// [`Self::scan_footer`], so no caller waits on another's walk.
    pub(crate) fn scan_shape(&self, build: impl FnOnce() -> ScanShape) -> Arc<ScanShape> {
        if let Some(shape) = self.scan_shape.get() {
            return Arc::clone(shape);
        }
        let built = Arc::new(build());
        Arc::clone(self.scan_shape.get_or_init(|| built))
    }

    /// The Arrow metadata the synchronous decodes read through, or
    /// [`ReadError::LazyReaderUnsupported`] when the file isn't resident.
    fn resident_arrow_metadata(&self) -> Result<ArrowReaderMetadata, ReadError> {
        match &self.footer.load().parsed {
            ParsedFooter::Resident(arrow) => Ok(arrow.clone()),
            ParsedFooter::Lazy { .. } => Err(ReadError::LazyReaderUnsupported),
        }
    }

    /// `parquet`, a footer of this file, with every column typed as
    /// [`Self::schema`] types it, when [`Self::keep_arrow_footer`] kept it.
    pub(crate) fn kept_arrow_footer(
        &self,
        parquet: &Arc<ParquetMetaData>,
    ) -> Option<ArrowReaderMetadata> {
        match &self.footer.load().parsed {
            ParsedFooter::Lazy { arrow, .. } => arrow
                .get()
                .filter(|kept| Arc::ptr_eq(kept.metadata(), parquet))
                .cloned(),
            ParsedFooter::Resident(_) => None,
        }
    }

    /// Keep `resolved`, a footer with every column typed as [`Self::schema`]
    /// types it, for [`Self::kept_arrow_footer`]: resolving the types visits
    /// every column. Dropped unless it is of the footer this reader holds.
    pub(crate) fn keep_arrow_footer(&self, resolved: ArrowReaderMetadata) {
        let footer = self.footer.load();
        if let ParsedFooter::Lazy { parquet, arrow } = &footer.parsed
            && Arc::ptr_eq(parquet, resolved.metadata())
            && arrow.set(resolved).is_ok()
        {
            self.loads.loaded();
        }
    }

    /// Arrow schema of the user-visible columns (Parquet rows).
    pub fn schema(&self) -> &Arc<Schema> {
        &self.schema
    }

    /// Name of the primary-key column (UInt64).
    pub fn id_column(&self) -> &str {
        &self.id_column
    }

    /// Total document count in this superfile.
    pub fn n_docs(&self) -> u64 {
        self.n_docs
    }

    /// The name this file's FTS blob knows the column `id` by, for a caller
    /// holding the table's current `name`, or `None` when the file holds none
    /// of the column, so none of its rows can match. The file's stored
    /// columns count too, so one stored but not indexed keeps its label.
    /// See [`file_label`].
    pub(crate) fn fts_label<'a>(&'a self, id: Option<FieldId>, name: &'a str) -> Option<&'a str> {
        let indexed = self
            .fts()
            .into_iter()
            .flat_map(|fts| fts.fts_columns_config())
            .map(|c| (c.name.as_str(), c.field_id));
        let stored = self
            .schema()
            .fields()
            .iter()
            .map(|f| (f.name().as_str(), field_id_of(f)));
        file_label(indexed.chain(stored), id, name)
    }

    /// [`Self::fts_label`] for a caller that only reads files the manifest
    /// says hold the column, where a file holding none of it is an error.
    pub(crate) fn fts_column<'a>(
        &'a self,
        id: Option<FieldId>,
        name: &'a str,
    ) -> Result<&'a str, FtsError> {
        self.fts_label(id, name)
            .ok_or_else(|| FtsError::UnknownColumn(name.to_owned()))
    }

    /// [`Self::fts_label`] for the vector blob.
    pub(crate) fn vector_label<'a>(
        &'a self,
        id: Option<FieldId>,
        name: &'a str,
    ) -> Option<&'a str> {
        let labels = self
            .vec()
            .into_iter()
            .flat_map(|vec| vec.vector_columns_config())
            .map(|c| (c.name.as_str(), c.field_id));
        file_label(labels, id, name)
    }

    /// [`Self::fts_column`] for the vector blob.
    pub(crate) fn vector_column<'a>(
        &'a self,
        id: Option<FieldId>,
        name: &'a str,
    ) -> Result<&'a str, VectorError> {
        self.vector_label(id, name)
            .ok_or_else(|| VectorError::UnknownColumn(name.to_owned()))
    }

    /// FTS column names in declaration order, or empty.
    pub fn fts_columns(&self) -> Vec<&str> {
        match &self.fts {
            Some(r) => r.fts_columns().collect(),
            None => Vec::new(),
        }
    }

    /// This reader with its text index's kept doc-id map charged to `budget`, for a test of one.
    #[cfg(test)]
    pub(crate) fn with_fts_heap_budget(mut self, budget: &'static HeapBudget) -> Self {
        self.fts = self.fts.map(|fts| fts.with_heap_budget(budget));
        self
    }

    /// Underlying FTS reader. `None` if this superfile has no FTS index.
    pub fn fts(&self) -> Option<&FtsReader> {
        self.fts.as_ref()
    }

    /// Attribute every byte of a resident superfile to a region — the
    /// Parquet row groups (per column), the `_id` sidecar, the vector
    /// index, the FTS blob (itself broken down per term band by
    /// [`FtsReader::size_breakdown`]) and the footer. A report over the
    /// whole file, never a query path; `None` when the reader is not
    /// fully resident (a lazy object-store open), since the total is the
    /// resident length.
    pub fn size_breakdown(&self) -> Result<Option<SuperfileSizeBreakdown>, ReadError> {
        let Some(bytes) = self.bytes.as_ref() else {
            return Ok(None);
        };
        let parquet_meta = self.parquet_metadata();
        let kv_map = footer::extract_kv_map(&parquet_meta).map_err(ReadError::Footer)?;
        let kv_len = |key: &str| -> u64 {
            kv_map
                .get(key)
                .and_then(|v| v.parse::<u64>().ok())
                .unwrap_or(0)
        };
        let mut columns: Vec<(String, u64)> = Vec::new();
        let mut row_group_bytes = 0u64;
        for rg in parquet_meta.row_groups() {
            for c in rg.columns() {
                let size = c.compressed_size().max(0) as u64;
                row_group_bytes += size;
                let name = c.column_path().string();
                match columns.iter_mut().find(|(n, _)| *n == name) {
                    Some((_, b)) => *b += size,
                    None => columns.push((name, size)),
                }
            }
        }
        let fts = match &self.fts {
            Some(r) => Some(r.size_breakdown().map_err(fts_reader_error_to_read)?),
            None => None,
        };
        Ok(Some(SuperfileSizeBreakdown {
            total_bytes: bytes.len() as u64,
            n_docs: self.n_docs,
            row_groups: parquet_meta.row_groups().len() as u64,
            row_group_bytes,
            columns,
            id_sidecar_bytes: self.id_sidecar.map_or(0, |loc| loc.len),
            vec_bytes: kv_len(kv::VEC_LENGTH),
            fts_bytes: kv_len(kv::FTS_LENGTH),
            fts,
        }))
    }

    /// Vector column names in declaration order, or empty.
    pub fn vector_columns(&self) -> Vec<&str> {
        match self.vec() {
            Some(r) => r.vector_columns().collect(),
            None => Vec::new(),
        }
    }

    /// Underlying vector reader. `None` if this superfile has no vector index.
    /// A reader opened without its vector index must have been through
    /// [`open_vectors`](Self::open_vectors) first.
    pub fn vec(&self) -> Option<&VectorReader> {
        debug_assert!(
            self.vectors_opened(),
            "the vector index of this superfile was not opened"
        );
        self.vec.get()
    }

    /// Name, stable id and dimension of each vector column, whether or not
    /// the index is open.
    pub(crate) fn vector_column_shapes(&self) -> Vec<(&str, Option<FieldId>, usize)> {
        match (self.vec.get(), &self.unopened_vec) {
            (Some(vec), _) => vec
                .vector_columns_config()
                .map(|c| (c.name.as_str(), c.field_id, c.dim))
                .collect(),
            (None, Some(blob)) => blob
                .columns
                .iter()
                .map(|c| (c.column.as_str(), c.field_id.map(FieldId), c.dim))
                .collect(),
            (None, None) => Vec::new(),
        }
    }

    /// Whether the file has a vector index, opened or not.
    fn has_vectors(&self) -> bool {
        self.vec.get().is_some() || self.unopened_vec.is_some()
    }

    /// Whether [`vec`](Self::vec) can answer: the index is open, or the file
    /// has none.
    pub(crate) fn vectors_opened(&self) -> bool {
        self.vec.get().is_some() || self.unopened_vec.is_none()
    }

    /// Open the vector index if the open of this reader left it. Concurrent
    /// callers share one open; a failed one leaves the index unopened, so the
    /// next caller tries again.
    pub(crate) async fn open_vectors(&self) -> Result<(), ReadError> {
        let Some(blob) = &self.unopened_vec else {
            return Ok(());
        };
        if self.vec.initialized() {
            return Ok(());
        }
        let mut opened_here = false;
        let vec = self
            .vec
            .get_or_try_init(|| async {
                let vec = blob.open().await?;
                opened_here = true;
                Ok::<_, ReadError>(vec)
            })
            .await?;
        // Both once the cell holds the index: a listener set meanwhile reaches
        // it here or through `watch_loads`, and the listener weighs it.
        if opened_here {
            self.loads.share_with(|listener| vec.watch_loads(listener));
            self.loads.loaded();
        }
        Ok(())
    }

    /// Pass-through to the raw Parquet bytes — the superfile is a
    /// valid Parquet file, so this works as input to any external
    /// Parquet reader (DataFusion, DuckDB, pyarrow, …).
    ///
    /// Returns `None` for readers opened via [`open_lazy`] — the
    /// lazy path does not materialize the full superfile,
    /// so external-Parquet pass-throughs need either the eager
    /// [`open`] path or an explicit `LazyByteSource::range(0, size)`
    /// against the source.
    ///
    /// On a promoted hybrid reader ([`install_resident_parquet`]) the
    /// returned bytes leave the embedded **vector blob sparse**; every
    /// parquet-referenced byte and the FTS subsection are real. External
    /// parquet readers never dereference the vector region, but consumers
    /// that need the complete superfile must gate on `is_fully_resident`.
    ///
    /// [`open`]: SuperfileReader::open
    /// [`open_lazy`]: SuperfileReader::open_lazy
    /// [`install_resident_parquet`]: SuperfileReader::install_resident_parquet
    pub fn parquet_bytes(&self) -> Option<&Bytes> {
        self.bytes.as_ref()
    }

    /// Whether synchronous targeted row materialization is ready: the whole
    /// file is resident, with its Arrow metadata resolved. A lazy reader
    /// takes through the async object-store row path instead.
    pub(crate) fn can_take_by_local_doc_ids(&self) -> bool {
        matches!(self.footer.load().parsed, ParsedFooter::Resident(_))
    }

    /// Whether every byte of the superfile is resident and real — the eager
    /// [`open`] shape. `false` for lazy readers and for promoted hybrid
    /// readers whose resident bytes leave the vector blob sparse
    /// ([`install_resident_parquet`]); consumers that read vector bytes
    /// synchronously (compaction's Sq8 merge) must gate on this, not on
    /// [`parquet_bytes`] presence.
    ///
    /// [`open`]: SuperfileReader::open
    /// [`parquet_bytes`]: SuperfileReader::parquet_bytes
    /// [`install_resident_parquet`]: SuperfileReader::install_resident_parquet
    pub(crate) fn is_fully_resident(&self) -> bool {
        self.bytes.is_some() && self.source.is_none()
    }

    /// Whether the stable-id sidecar is in the packed layout.
    pub(crate) fn id_sidecar_is_packed(&self) -> bool {
        self.id_sidecar.is_some_and(|loc| loc.packed)
    }

    /// Whole-file bytes, but only when every region of them is valid.
    ///
    /// `bytes` alone is not enough: a hybrid-promoted reader carries a
    /// fill-file mmap whose vector region is left sparse, so a caller
    /// copying blob ranges out of it would copy zeros. Gated on
    /// [`Self::is_fully_resident`], which that promotion never satisfies.
    pub(crate) fn whole_file_bytes(&self) -> Option<&Bytes> {
        self.is_fully_resident().then_some(self.bytes.as_ref())?
    }

    /// Install resident whole-file bytes on a lazily-opened reader so the
    /// synchronous parquet paths (`take_by_local_doc_ids`,
    /// `get_record_batch`, `id_lookup`) run main-style sync decodes instead
    /// of the async stream machinery. Used by the disk cache's hybrid mmap
    /// promotion, where `bytes` is the fill-file mmap with the **vector blob
    /// left sparse**: `hole` is that blob's `(offset, len)`, and every byte
    /// outside it is the file's own. The FTS/vector sub-readers keep the
    /// sources they were opened over; [`byte_source`] keeps preferring the
    /// reader's lazy source, so no consumer can reach the sparse region
    /// through this reader.
    ///
    /// [`byte_source`]: SuperfileReader::byte_source
    pub(crate) fn install_resident_parquet(
        &mut self,
        bytes: Bytes,
        hole: (u64, u64),
    ) -> Result<(), ReadError> {
        // The sync decodes skip pages through the page index, so load it now
        // from the resident bytes, unless a scan already has: reusing that
        // one keeps the reader at one copy of its footer. Everything is
        // built before the reader changes, so an error leaves it as it was.
        let current = self.footer.load_full();
        let indexed = match self.page_index_loaded.initialized() {
            true => Arc::clone(current.parquet()),
            false => page_index_from_bytes(current.parquet(), &bytes)?,
        };
        let footer = Footer::resident(resolve_arrow(indexed)?);
        self.footer = ArcSwap::from_pointee(footer);
        self.page_index_loaded = OnceCell::new_with(Some(()));
        self.resident_hole = Some(hole);
        self.bytes = Some(bytes);
        Ok(())
    }
    /// Returns a record batch containing all documents with all columns.
    /// Test-only: joining the batches overflows a `Utf8` column past 2 GiB,
    /// so production code reads with `record_batches_of`.
    #[cfg(test)]
    pub fn get_record_batch(
        &self,
        deleted_docs_bitmap: Option<Arc<RoaringBitmap>>,
    ) -> Result<RecordBatch, ReadError> {
        let reader = self.record_batches_of(deleted_docs_bitmap, None)?;
        let read_schema = reader.schema();
        let batches = reader
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| ReadError::Columnar(e.to_string()))?;
        let record_batch = concat_batches(&read_schema, &batches)
            .map_err(|e| ReadError::Columnar(e.to_string()))?;

        Ok(record_batch)
    }

    /// All documents (minus `deleted_docs_bitmap`) with all columns, one
    /// decoded batch at a time, `batch_rows` rows to a batch or the Parquet
    /// reader's default when `None`. The batches are never joined, so a
    /// string column past 2 GiB, more than one `Utf8` array's 32-bit offsets
    /// can hold, still reads.
    pub(crate) fn record_batches_of(
        &self,
        deleted_docs_bitmap: Option<Arc<RoaringBitmap>>,
        batch_rows: Option<usize>,
    ) -> Result<ParquetRecordBatchReader, ReadError> {
        self.record_batches_projected(deleted_docs_bitmap, batch_rows, None)
    }

    /// All documents, only the top-level columns named in `columns` that the
    /// body holds, in file order: the others are never decoded. A name the
    /// body lacks is left out of the batches.
    pub(crate) fn column_record_batches(
        &self,
        columns: &[&str],
    ) -> Result<ParquetRecordBatchReader, ReadError> {
        self.record_batches_projected(None, None, Some(columns))
    }

    fn record_batches_projected(
        &self,
        deleted_docs_bitmap: Option<Arc<RoaringBitmap>>,
        batch_rows: Option<usize>,
        columns: Option<&[&str]>,
    ) -> Result<ParquetRecordBatchReader, ReadError> {
        let bytes = self
            .bytes
            .as_ref()
            .ok_or(ReadError::LazyReaderUnsupported)?;
        let arrow_meta = self.resident_arrow_metadata()?;
        let plan = if let Some(deleted_docs_bitmap) = deleted_docs_bitmap {
            tombstone_access_plan(bytes, deleted_docs_bitmap.as_ref())
                .map_err(|e| ReadError::Columnar(e.to_string()))?
        } else {
            None
        };

        let mut builder =
            ParquetRecordBatchReaderBuilder::new_with_metadata(bytes.clone(), arrow_meta);
        if let Some(rows) = batch_rows {
            builder = builder.with_batch_size(rows.max(1));
        }
        if let Some(columns) = columns {
            let roots: Vec<usize> = columns
                .iter()
                .filter_map(|name| builder.schema().index_of(name).ok())
                .collect();
            let mask = ProjectionMask::roots(builder.parquet_schema(), roots);
            builder = builder.with_projection(mask);
        }
        if let Some(plan) = plan {
            let row_groups = plan.row_group_indexes();
            let selection = overall_selection(plan, builder.metadata().row_groups())?;

            builder = builder.with_row_groups(row_groups);
            if let Some(selection) = selection {
                builder = builder.with_row_selection(selection);
            }
        }
        builder
            .build()
            .map_err(|e| ReadError::Columnar(e.to_string()))
    }

    /// This reader's Arrow metadata for the synchronous decodes, with the
    /// offset index they skip whole pages through when `offset_index`: the
    /// resident footer when it carries what is asked, else one parsed for
    /// the caller out of the resident bytes and not kept, so a reader
    /// shared with queries is left as it is. Only the offset index is
    /// parsed: a row selection skips by page locations, and a wide file's
    /// column index, every page's bounds, is far larger.
    pub(crate) fn arrow_metadata(
        &self,
        offset_index: bool,
    ) -> Result<ArrowReaderMetadata, ReadError> {
        // A loaded page index stays loaded, so the footer read after this
        // check carries it too.
        if !offset_index || self.loaded_parquet_metadata_with_page_index().is_some() {
            return self.resident_arrow_metadata();
        }
        let resident = self.resident_arrow_metadata()?;
        let bytes = self
            .bytes
            .as_ref()
            .ok_or(ReadError::LazyReaderUnsupported)?;
        resolve_arrow(offset_index_from_bytes(resident.metadata(), bytes)?)
    }

    /// The rows `read` names (see [`KeptRows::read`]), the top-level columns
    /// `columns` of them in file order, `batch_rows` rows to a batch,
    /// decoded through `metadata` ([`Self::arrow_metadata`]). Only the row
    /// groups holding them are read, and within those a footer with the
    /// offset index skips the pages before and after them.
    pub(crate) fn kept_record_batches(
        &self,
        metadata: &ArrowReaderMetadata,
        read: &KeptRead,
        columns: &[usize],
        batch_rows: usize,
    ) -> Result<ParquetRecordBatchReader, ReadError> {
        let bytes = self
            .bytes
            .as_ref()
            .ok_or(ReadError::LazyReaderUnsupported)?;
        ParquetRecordBatchReaderBuilder::new_with_metadata(bytes.clone(), metadata.clone())
            .with_row_groups(read.row_groups.clone())
            .with_row_selection(read.selection.clone())
            .with_projection(ProjectionMask::roots(
                metadata.parquet_schema(),
                columns.iter().copied(),
            ))
            .with_batch_size(batch_rows.max(1))
            .build()
            .map_err(|e| ReadError::Columnar(e.to_string()))
    }

    /// The whole stable-id sidecar, fetched with one ranged read through
    /// [`byte_source`](Self::byte_source). On a cold reader that is one
    /// request for a few bytes per row, where reading every `_id` from the
    /// Parquet column costs a request per column chunk. `None` when the
    /// superfile carries no sidecar (written before it existed) or an earlier
    /// read found it does not decode
    /// ([`mark_id_sidecar_broken`](Self::mark_id_sidecar_broken)); the caller
    /// then reads `_id` from the Parquet column, which holds the same ids.
    pub(crate) async fn fetch_id_sidecar(&self) -> Result<Option<IdSidecar>, ReadError> {
        let Some(loc) = self.id_sidecar else {
            return Ok(None);
        };
        if self.id_sidecar_broken.load(Ordering::Relaxed) {
            return Ok(None);
        }
        let bytes = self
            .byte_source()
            .range(loc.offset, loc.len)
            .await
            .map_err(|source| ReadError::RangeFetch {
                what: "stable-id sidecar fetch",
                source,
            })?;
        // A short buffer is a failed read, not a damaged sidecar: it must
        // stay in the fetch class, so the caller retries the sidecar on a
        // later read instead of marking a healthy one broken.
        if bytes.len() as u64 != loc.len {
            return Err(ReadError::RangeFetch {
                what: "stable-id sidecar fetch",
                source: LazyByteSourceError::ShortRead {
                    start: loc.offset,
                    requested: loc.len,
                    got: bytes.len() as u64,
                },
            });
        }
        Ok(Some(loc.with_bytes(bytes, self.n_docs)))
    }

    /// Whether the stable-id sidecar can be read again without a download.
    pub(crate) fn id_sidecar_is_local(&self) -> bool {
        self.id_sidecar
            .is_some_and(|loc| self.byte_source().is_local(loc.offset, loc.len))
    }

    /// Whether a read of `local_doc_ids` from `id_column` should fetch the
    /// stable-id sidecar whole ([`fetch_id_sidecar`](Self::fetch_id_sidecar))
    /// rather than read the Parquet column or the vector blob's inline ids.
    /// All four must hold:
    ///
    ///   - no resident Parquet: a resident reader answers without any read;
    ///   - at least one distinct row in [`SIDECAR_MIN_ROW_SHARE`] of the file
    ///     asked for: the sidecar is fetched whole, while a smaller subset
    ///     reads only its own pages through the column's page index, and at
    ///     that share those pages are nearly all of the column;
    ///   - the table's id column: the only column the sidecar holds;
    ///   - the packed layout: a raw sidecar is sixteen bytes a row, more than
    ///     the compressed column it would replace.
    pub(crate) fn id_sidecar_serves(&self, local_doc_ids: &[u32], id_column: &str) -> bool {
        self.bytes.is_none()
            && id_column == self.id_column
            && self.id_sidecar_is_packed()
            && covers_row_share(local_doc_ids, self.n_docs)
    }

    /// The lowest and highest `_id` each block of [`ids::BLOCK_DOCS`] rows
    /// can hold, from the packed stable-id sidecar's block headers, and the
    /// blocks ordered by them ([`IdBlocks`]): the order a read sorted on
    /// `_id` takes the rows in. Read on the first call, from the resident
    /// bytes or one fetch of the sidecar, and kept. `None` when the
    /// superfile has no packed sidecar, the sidecar was found broken, or the
    /// read fails; the caller then reads in another order. A header that
    /// does not parse marks the sidecar broken, as a block that does not
    /// decode does.
    pub(crate) async fn id_blocks(&self) -> Option<Arc<IdBlocks>> {
        let loc = self.id_sidecar?;
        if !loc.packed || self.id_sidecar_broken.load(Ordering::Relaxed) {
            return None;
        }
        let mut read_here = false;
        let blocks = self
            .id_blocks
            .get_or_try_init(|| async {
                let sidecar = match self.resident_id_sidecar() {
                    Some(sidecar) => sidecar,
                    None => self.fetch_id_sidecar().await?.ok_or_else(|| {
                        ReadError::MalformedKv("the stable-id sidecar is gone".into())
                    })?,
                };
                let bounds =
                    PackedIds::open(&sidecar.bytes, self.n_docs as usize).and_then(|packed| {
                        packed.block_bounds().ok_or_else(|| {
                            "a block header of the stable-id sidecar is malformed".to_owned()
                        })
                    });
                match bounds {
                    Ok(bounds) => {
                        read_here = true;
                        Ok(Arc::new(IdBlocks::new(bounds)))
                    }
                    Err(what) => {
                        self.mark_id_sidecar_broken();
                        Err(ReadError::MalformedKv(what))
                    }
                }
            })
            .await
            .ok()
            .cloned();
        // Reported once the cell holds the bounds, so the listener weighs them.
        if read_here {
            self.loads.loaded();
        }
        blocks
    }

    /// Record that this superfile's sidecar does not decode, so later reads
    /// take `_id` from another source without fetching it again.
    pub(crate) fn mark_id_sidecar_broken(&self) {
        self.id_sidecar_broken.store(true, Ordering::Relaxed);
    }

    /// Whether the superfile carries a range index region.
    pub(crate) fn has_range_index(&self) -> bool {
        self.range_region.is_some()
    }

    /// The range index's directory and the column's id in it, when the
    /// superfile range-indexes the column with table id `field` with keys
    /// that mean what keys of `data_type`, the column's type now, do. The
    /// column is found by its id, not its name, so a file written before a
    /// rename still serves it, and one written before the name was dropped
    /// and reused does not. `None` otherwise — no region, the column not in
    /// it, or keyed another way (a file written before the column's type
    /// changed, e.g. days before a change to nanoseconds) — and the caller
    /// scans the column. The directory is fetched once per reader.
    async fn range_column(
        &self,
        field: FieldId,
        data_type: &DataType,
    ) -> Result<Option<(Arc<RangeDirectory>, u32)>, ReadError> {
        let Some(loc) = self.range_region else {
            return Ok(None);
        };
        let Some(kind) = KeyKind::of(data_type) else {
            return Ok(None);
        };
        // The type this file wrote the column with, which its keys follow.
        let written_with = self
            .schema()
            .fields()
            .iter()
            .find(|f| field_id_of(f) == Some(field))
            .map(|f| f.data_type());
        if !written_with.is_some_and(|t| same_keys(t, data_type)) {
            return Ok(None);
        }
        let loading = !self.range_directory.initialized();
        let directory = self
            .range_directory
            .get_or_try_init(|| async {
                let bytes = self
                    .range_region_bytes(loc, 0..loc.directory_len, "range index directory")
                    .await?;
                RangeDirectory::parse(&bytes, loc.len)
                    .map(Arc::new)
                    .map_err(ReadError::Malformed)
            })
            .await?;
        if loading {
            self.loads.loaded();
        }
        let indexed = directory.column(field.0).is_some_and(|c| c.kind() == kind);
        Ok(indexed.then(|| (Arc::clone(directory), field.0)))
    }

    /// Whether every row of this superfile holds a key of the column `field`
    /// in `lo..=hi`, judged from the footer's row-group statistics, which the
    /// open already parsed: no row group holds a NULL there, and each one's
    /// lowest and highest values lie in the interval. Then the interval's
    /// rows are all the file's rows, with nothing read. Only a column keyed
    /// by its signed value (integers, dates, timestamps) is judged, whose
    /// statistics compare as its keys do; `false` for any other, and whenever
    /// a row group's statistics are missing or carry no null count.
    pub(crate) fn range_holds_every_row(
        &self,
        field: FieldId,
        data_type: &DataType,
        lo: u64,
        hi: u64,
    ) -> bool {
        if KeyKind::of(data_type) != Some(KeyKind::Signed) {
            return false;
        }
        let Some(written) = self
            .schema()
            .fields()
            .iter()
            .find(|f| field_id_of(f) == Some(field))
        else {
            return false;
        };
        if !same_keys(written.data_type(), data_type) {
            return false;
        }
        let parquet = self.parquet_metadata();
        let Some(leaf) = parquet
            .file_metadata()
            .schema_descr()
            .columns()
            .iter()
            .position(|c| c.path().parts() == [written.name().as_str()])
        else {
            return false;
        };
        let groups = parquet.row_groups();
        !groups.is_empty()
            && groups.iter().all(|group| {
                let bounds = match group.column(leaf).statistics() {
                    Some(Statistics::Int32(s)) if s.null_count_opt() == Some(0) => s
                        .min_opt()
                        .zip(s.max_opt())
                        .map(|(min, max)| (i64::from(*min), i64::from(*max))),
                    Some(Statistics::Int64(s)) if s.null_count_opt() == Some(0) => {
                        s.min_opt().zip(s.max_opt()).map(|(min, max)| (*min, *max))
                    }
                    _ => None,
                };
                bounds.is_some_and(|(min, max)| lo <= signed_key(min) && signed_key(max) <= hi)
            })
    }

    /// Every row of this superfile.
    pub(crate) fn every_row(&self) -> RoaringBitmap {
        let n = u32::try_from(self.n_docs()).unwrap_or(u32::MAX);
        let mut rows = RoaringBitmap::new();
        rows.insert_range(0..n);
        rows
    }

    /// Bytes `span` (relative to the region's start) of the range index
    /// region at `loc`, in one read.
    async fn range_region_bytes(
        &self,
        loc: RangeRegionLocation,
        span: Range<u64>,
        what: &'static str,
    ) -> Result<Bytes, ReadError> {
        let len = span.end - span.start;
        let bytes = self
            .byte_source()
            .range(loc.offset + span.start, len)
            .await
            .map_err(|source| ReadError::RangeFetch { what, source })?;
        if bytes.len() as u64 != len {
            return Err(ReadError::RangeFetch {
                what,
                source: LazyByteSourceError::ShortRead {
                    start: loc.offset + span.start,
                    requested: len,
                    got: bytes.len() as u64,
                },
            });
        }
        Ok(bytes)
    }

    /// An estimate of the rows whose key lies in `lo..=hi`, from the range
    /// index's directory alone (see `RangeColumn::estimate`); `None` when
    /// the superfile does not range-index the column with keys of `data_type`.
    pub(crate) async fn range_estimate(
        &self,
        field: FieldId,
        data_type: &DataType,
        lo: u64,
        hi: u64,
    ) -> Result<Option<u64>, ReadError> {
        if self.range_holds_every_row(field, data_type, lo, hi) {
            return Ok(Some(self.n_docs()));
        }
        let Some((directory, field_id)) = self.range_column(field, data_type).await? else {
            return Ok(None);
        };
        Ok(directory.column(field_id).map(|c| c.estimate(lo, hi)))
    }

    /// The rows whose key lies in `lo..=hi`, read from the range
    /// index: one read of the blocks the range reaches, decoded on `pool`.
    /// `None` when the superfile does not range-index the column with keys of
    /// `data_type`; the caller scans the column.
    pub(crate) async fn range_rows(
        &self,
        field: FieldId,
        data_type: &DataType,
        lo: u64,
        hi: u64,
        pool: Option<&ThreadPool>,
    ) -> Result<Option<RoaringBitmap>, ReadError> {
        if self.range_holds_every_row(field, data_type, lo, hi) {
            return Ok(Some(self.every_row()));
        }
        let Some((directory, field_id)) = self.range_column(field, data_type).await? else {
            return Ok(None);
        };
        let Some(loc) = self.range_region else {
            return Ok(None);
        };
        let span = match directory.column(field_id) {
            Some(c) => c.span_of(c.blocks_in(lo, hi)),
            None => return Ok(None),
        };
        if span.is_empty() {
            return Ok(Some(RoaringBitmap::new()));
        }
        let bytes = self
            .range_region_bytes(loc, span, "range index blocks")
            .await?;
        let rows = run_on_pool_unless_blocking(pool, "range index rows", move || {
            directory
                .column(field_id)
                .ok_or_else(|| "range index: the column left the directory".to_string())
                .and_then(|c| c.rows(lo, hi, &bytes))
        })
        .await
        .map_err(|_| ReadError::TaskDropped("range index rows"))?
        .map_err(ReadError::Malformed)?;
        Ok(Some(rows))
    }

    /// How many bytes of the range index over `field` each `(lo, hi)` key interval's rows lie in:
    /// what [`Self::range_rows`] would read for it. From the index's directory alone, read once
    /// and kept, so asking costs no read the rows would not. `None` when the superfile does not
    /// range-index the column with keys of `data_type`.
    pub(crate) async fn range_block_bytes(
        &self,
        field: FieldId,
        data_type: &DataType,
        intervals: &[(u64, u64)],
    ) -> Result<Option<Vec<usize>>, ReadError> {
        let Some((directory, field_id)) = self.range_column(field, data_type).await? else {
            return Ok(None);
        };
        if self.range_region.is_none() {
            return Ok(None);
        }
        let Some(column) = directory.column(field_id) else {
            return Ok(None);
        };
        Ok(Some(
            intervals
                .iter()
                .map(|&(lo, hi)| {
                    let span = column.span_of(column.blocks_in(lo, hi));
                    usize::try_from(span.end.saturating_sub(span.start)).unwrap_or(usize::MAX)
                })
                .collect(),
        ))
    }

    /// The `k` rows whose keys lie lowest (or, with `descending`,
    /// highest) in `lo..=hi`, as `(key, row)`, leaving out the rows of
    /// `skip` (deleted ones, or those outside a selection): what an
    /// `ORDER BY column LIMIT k` over a range keeps of this superfile. Of the
    /// rows holding the `k`-th key, the ones the index stores first are kept,
    /// whichever the direction: with its ties in `_id` order
    /// ([`RangeEnds::ties_in_id_order`]) the `k` are the first by the key and
    /// then `_id` ascending. Fewer than `k` when the interval holds fewer.
    /// `None` when the superfile does not range-index the column with keys
    /// of `data_type`.
    ///
    /// The interval's blocks are read from its near end, a run of them at a
    /// time, each run one read: the first sized for `k` rows at the share of
    /// rows `skip` leaves, each later one twice the last. So the read is a
    /// block or two when few rows are skipped, however wide the interval, and
    /// a sparse selection takes a few reads rather than one per block.
    pub(crate) async fn range_ends(
        &self,
        field: FieldId,
        data_type: &DataType,
        (lo, hi): (u64, u64),
        k: usize,
        descending: bool,
        skip: &RoaringBitmap,
    ) -> Result<Option<RangeEnds>, ReadError> {
        let Some((directory, field_id)) = self.range_column(field, data_type).await? else {
            return Ok(None);
        };
        let Some(loc) = self.range_region else {
            return Ok(None);
        };
        let Some(indexed) = directory.column(field_id) else {
            return Ok(None);
        };
        // Never more than the column holds: `k` sizes the buffer below, and a
        // caller's `k` can be any size. Nor more than the rows `skip` leaves,
        // so a walk that has found every one of them stops there rather than
        // reading on to the interval's far end.
        let skipped =
            u32::try_from(self.n_docs()).map_or(skip.len(), |rows| skip.range_cardinality(..rows));
        let k = k
            .min(usize::try_from(indexed.n_values()).unwrap_or(usize::MAX))
            .min(usize::try_from(self.n_docs().saturating_sub(skipped)).unwrap_or(usize::MAX));
        let blocks = indexed.blocks_in(lo, hi);
        let mut out = Vec::with_capacity(k);
        // Each block a descending walk read, by index, for the tie re-read
        // below; an ascending walk keeps none, so each run's read is freed
        // once its blocks are decoded.
        let mut read: HashMap<usize, Bytes> = HashMap::new();
        let mut run = first_run_blocks(k, self.n_docs(), skip.len());
        // The blocks not yet read: taken from the near end of `blocks`.
        let mut left = blocks.clone();
        while out.len() < k && !left.is_empty() {
            let take = run.min(left.len());
            let batch = match descending {
                false => left.start..left.start + take,
                true => left.end - take..left.end,
            };
            left = match descending {
                false => batch.end..left.end,
                true => left.start..batch.start,
            };
            run = run.saturating_mul(2);
            let span = indexed.span_of(batch.clone());
            let bytes = self
                .range_region_bytes(loc, span.clone(), "range index blocks")
                .await?;
            let ordered: Vec<usize> = match descending {
                false => batch.collect(),
                true => batch.rev().collect(),
            };
            for b in ordered {
                let at = indexed.block_span(b);
                let block =
                    bytes.slice((at.start - span.start) as usize..(at.end - span.start) as usize);
                if descending {
                    read.insert(b, block.clone());
                }
                if out.len() >= k {
                    continue;
                }
                let mut pairs = indexed
                    .pairs_in_block(b, &block, lo, hi)
                    .map_err(ReadError::Malformed)?;
                if descending {
                    pairs.reverse();
                }
                out.extend(
                    pairs
                        .into_iter()
                        .filter(|(_, row)| !skip.contains(*row))
                        .take(k - out.len()),
                );
            }
        }
        // A descending walk meets a key's rows last first, so the rows it
        // kept of the `k`-th key are the ones the index stores last. Keep the
        // first instead: read forward from the key's first block, unless a
        // run above read it already.
        if descending && k > 0 && out.len() == k {
            let cut = out[k - 1].0;
            out.retain(|(key, _)| *key != cut);
            for b in indexed.blocks_in(cut, cut) {
                if out.len() == k {
                    break;
                }
                let bytes = match read.get(&b) {
                    Some(bytes) => bytes.clone(),
                    None => {
                        self.range_region_bytes(loc, indexed.block_span(b), "range index block")
                            .await?
                    }
                };
                let pairs = indexed
                    .pairs_in_block(b, &bytes, cut, cut)
                    .map_err(ReadError::Malformed)?;
                out.extend(
                    pairs
                        .into_iter()
                        .filter(|(_, row)| !skip.contains(*row))
                        .take(k - out.len()),
                );
            }
        }
        Ok(Some(RangeEnds {
            pairs: out,
            ties_in_id_order: indexed.ties_in_id_order(),
        }))
    }

    /// How many rows' keys lie in `lo..=hi`, from the range index:
    /// the blocks wholly inside the range count from the directory, and only
    /// the blocks it cuts — at most two — are read. `None` when the
    /// superfile does not range-index the column with keys of `data_type`.
    pub(crate) async fn range_count(
        &self,
        field: FieldId,
        data_type: &DataType,
        lo: u64,
        hi: u64,
    ) -> Result<Option<u64>, ReadError> {
        if self.range_holds_every_row(field, data_type, lo, hi) {
            return Ok(Some(self.n_docs()));
        }
        let Some((directory, field_id)) = self.range_column(field, data_type).await? else {
            return Ok(None);
        };
        let Some(loc) = self.range_region else {
            return Ok(None);
        };
        let Some(indexed) = directory.column(field_id) else {
            return Ok(None);
        };
        // At most two blocks of a thousand values each: decoded here, as the
        // pool hop would cost more than the decode.
        let boundary = try_join_all(indexed.boundary_blocks(lo, hi).into_iter().map(|b| {
            let span = indexed.block_span(b);
            async move {
                let bytes = self
                    .range_region_bytes(loc, span, "range index boundary block")
                    .await?;
                Ok::<_, ReadError>((b, bytes))
            }
        }))
        .await?;
        let boundary: Vec<(usize, &[u8])> = boundary
            .iter()
            .map(|(b, bytes)| (*b, bytes.as_ref()))
            .collect();
        indexed
            .count(lo, hi, &boundary)
            .map(Some)
            .map_err(ReadError::Malformed)
    }

    /// [`Self::range_count`] of each of `ranges` (`lo..=hi` pairs) over one
    /// column, with each block the ranges cut read once: a histogram's
    /// buckets share their boundaries, and one pass over this superfile
    /// counts them all. `None` when the superfile does not range-index the
    /// column with keys of `data_type`.
    pub(crate) async fn range_counts(
        &self,
        field: FieldId,
        data_type: &DataType,
        ranges: &[(u64, u64)],
    ) -> Result<Option<Vec<u64>>, ReadError> {
        let Some((directory, field_id)) = self.range_column(field, data_type).await? else {
            return Ok(None);
        };
        let Some(loc) = self.range_region else {
            return Ok(None);
        };
        let Some(indexed) = directory.column(field_id) else {
            return Ok(None);
        };
        let mut wanted: Vec<usize> = ranges
            .iter()
            .flat_map(|&(lo, hi)| indexed.boundary_blocks(lo, hi))
            .collect();
        wanted.sort_unstable();
        wanted.dedup();
        let fetched = try_join_all(wanted.into_iter().map(|b| {
            let span = indexed.block_span(b);
            async move {
                let bytes = self
                    .range_region_bytes(loc, span, "range index boundary block")
                    .await?;
                Ok::<_, ReadError>((b, bytes))
            }
        }))
        .await?;
        let boundary: Vec<(usize, &[u8])> = fetched
            .iter()
            .map(|(b, bytes)| (*b, bytes.as_ref()))
            .collect();
        indexed
            .counts(ranges, &boundary)
            .map(Some)
            .map_err(ReadError::Malformed)
    }

    /// Tell the source this reader reads through that it is about to decode rows (see
    /// [`LazyByteSource::decoding_rows`]). A reader of resident bytes has nothing to download.
    pub(crate) fn decoding_rows(&self) {
        if let Some(source) = &self.source {
            source.decoding_rows();
        }
    }

    /// A [`LazyByteSource`] over the **entire** superfile, regardless of
    /// how the reader was opened. The single byte-access handle the
    /// SQL/DataFusion path reads through -- callers never branch on
    /// storage mode:
    ///
    /// - resident-bytes readers (eager [`open`], disk-cache mmap) wrap
    ///   their bytes in a [`BytesLazyByteSource`]; every `range` is a
    ///   zero-copy `Bytes::slice` (a refcount bump, no copy).
    /// - lazy readers ([`open_lazy`]) return the source they were
    ///   opened over, so ranges stream straight from object storage.
    ///
    /// [`LazyByteSource`]: crate::superfile::LazyByteSource
    /// [`BytesLazyByteSource`]: crate::superfile::BytesLazyByteSource
    /// [`open`]: SuperfileReader::open
    /// [`open_lazy`]: SuperfileReader::open_lazy
    pub fn byte_source(&self) -> Arc<dyn LazyByteSource> {
        match (&self.bytes, &self.source) {
            // Source-first: a promoted hybrid reader has BOTH — its bytes
            // leave the vector blob sparse (`install_resident_parquet`), so
            // whole-file byte access must go through the source, whose
            // vector-hole fallback serves real bytes. Eager readers have no
            // source and keep the zero-copy bytes wrap.
            (_, Some(src)) => Arc::clone(src),
            (Some(bytes), None) => Arc::new(BytesLazyByteSource::new(bytes.clone())),
            (None, None) => {
                unreachable!("a SuperfileReader has either resident bytes or a lazy source")
            }
        }
    }

    /// Resolve in-superfile row offsets to their durable identity.
    ///
    /// Given a slice of `local_doc_id`s — the per-superfile row
    /// offsets produced by [`bm25_search`](Self::bm25_search) /
    /// [`vector_search`](Self::vector_search) and carried in a
    /// `SuperfileHit` — return a [`RecordBatch`] of the requested
    /// `projection` columns at exactly those rows, in the same
    /// order as `local_doc_ids`. This is the bridge from a hit's
    /// `(superfile, local_doc_id)` to the supertable's durable `_id`
    /// plus any projected scalar columns: pass
    /// [`id_column`](Self::id_column) in `projection` to recover the
    /// primary key, and zip the result rows back to the per-hit
    /// scores positionally (row `i` is the superfile row at
    /// `local_doc_ids[i]`).
    ///
    /// Output columns are `projection` in the given order (not file
    /// order), and only those columns are decoded (column-projected
    /// read). Duplicate or repeated offsets are honored as-is.
    ///
    /// # Errors
    /// - [`ReadError::LazyReaderUnsupported`] — opened via
    ///   [`open_lazy`](Self::open_lazy); no materialized bytes.
    /// - [`ReadError::UnknownColumn`] — a name is not in
    ///   [`schema`](Self::schema).
    /// - [`ReadError::DocIdOutOfRange`] — an offset is `>= n_docs()`.
    /// - [`ReadError::Columnar`] — a Parquet/Arrow decode failure.
    pub fn take_by_local_doc_ids(
        &self,
        local_doc_ids: &[u32],
        projection: &[&str],
    ) -> Result<RecordBatch, ReadError> {
        self.take_rows(local_doc_ids, projection, true)
    }

    /// [`take_by_local_doc_ids`](Self::take_by_local_doc_ids) with `_id`
    /// decoded from the Parquet column even where the stable-id sidecar could
    /// answer, for a caller rebuilding that sidecar: its ids must come from
    /// the column, not from the copy being replaced.
    pub(crate) fn take_by_local_doc_ids_from_parquet(
        &self,
        local_doc_ids: &[u32],
        projection: &[&str],
    ) -> Result<RecordBatch, ReadError> {
        self.take_rows(local_doc_ids, projection, false)
    }

    /// The rows behind both takes; `id_from_sidecar` lets the stable-id
    /// sidecar answer `_id` when the reader holds it.
    fn take_rows(
        &self,
        local_doc_ids: &[u32],
        projection: &[&str],
        id_from_sidecar: bool,
    ) -> Result<RecordBatch, ReadError> {
        let bytes = self
            .bytes
            .as_ref()
            .ok_or(ReadError::LazyReaderUnsupported)?
            .clone();
        let arrow_meta = self.resident_arrow_metadata()?;

        // 1. Resolve projected names → output fields (in caller order),
        //    validating every name up front. Per-source column selection
        //    (sidecar vs Parquet) is decided below.
        let mut out_fields: Vec<Field> = Vec::with_capacity(projection.len());
        for &name in projection {
            let idx = self
                .schema
                .index_of(name)
                .map_err(|_| ReadError::UnknownColumn(name.to_string()))?;
            out_fields.push(self.schema.field(idx).clone());
        }
        let out_schema = Arc::new(Schema::new(out_fields));

        // 2. Bounds-check every requested offset up front so a
        //    single bad id is a typed error, not a silent
        //    truncation or a confused parquet error later.
        for &doc_id in local_doc_ids {
            if u64::from(doc_id) >= self.n_docs {
                return Err(ReadError::DocIdOutOfRange {
                    doc_id,
                    n_docs: self.n_docs,
                });
            }
        }

        // 3. Empty input short-circuits to an empty batch with the
        //    projected schema — no parquet decode, no allocation
        //    beyond the schema. Preserves the pre-existing contract
        //    for callers that do speculative resolves with k=0 hits.
        if local_doc_ids.is_empty() {
            return Ok(RecordBatch::new_empty(out_schema));
        }

        // On a fully resident reader, `_id` resolves from the stable-id
        // sidecar when the superfile carries one: a slice, no Parquet decode.
        // Every other column still comes from the id-selected Parquet read;
        // when `_id` is the only projection, that read is skipped entirely.
        // A sidecar that can't be read (a bad block) falls back to the Parquet
        // `_id` column, which holds the same ids, so the read still answers.
        // The first failure marks the sidecar broken, so later reads skip it and
        // it warns once. `Relaxed` is enough: a read that misses the mark only
        // retries the sidecar and falls back the same way.
        let resident_sidecar = id_from_sidecar
            .then(|| self.resident_id_sidecar())
            .flatten();
        let sidecar_id = match resident_sidecar {
            Some(sidecar)
                if projection.iter().any(|&n| n == self.id_column)
                    && !self.id_sidecar_broken.load(Ordering::Relaxed) =>
            {
                match self.id_array_from_sidecar(&sidecar, local_doc_ids) {
                    Ok(ids) => Some(ids),
                    Err(error) => {
                        self.mark_id_sidecar_broken();
                        warn!(%error, "reading _id from Parquet, the id sidecar is unreadable");
                        None
                    }
                }
            }
            _ => None,
        };
        let use_sidecar_for_id = sidecar_id.is_some();

        // Columns Parquet must serve: the projection minus the sidecar-served
        // `_id`, deduped in first-seen order for the ProjectionMask. The
        // per-name gather below restores caller order (and any duplicates).
        let mut parquet_names: Vec<&str> = Vec::with_capacity(projection.len());
        for &name in projection {
            if use_sidecar_for_id && name == self.id_column {
                continue;
            }
            if !parquet_names.contains(&name) {
                parquet_names.push(name);
            }
        }

        // 4+5+6. Decode the Parquet-served columns (skipped when the sidecar
        //    covers the whole projection). local_doc_ids is a dense
        //    parquet-row index (one parquet row per doc, in id order —
        //    invariant of the superfile body), so the selection lines up
        //    directly with parquet row offsets; the caller's original order
        //    (including duplicates) is restored via the rank-back step.
        //    Either way the rows come out in the caller's order.
        let parquet_rows = if parquet_names.is_empty() {
            None
        } else {
            let mut col_indices = Vec::with_capacity(parquet_names.len());
            for &name in &parquet_names {
                let idx = self
                    .schema
                    .index_of(name)
                    .map_err(|_| ReadError::UnknownColumn(name.to_string()))?;
                col_indices.push(idx);
            }
            // Metadata-cached read: reuse the `ArrowReaderMetadata` parsed at
            // open (no per-call footer parse), so this targeted read only pays
            // the projected-column page decode. CPU-bound over in-memory
            // bytes — callers fan these across `options.reader_pool`.
            let builder = ParquetRecordBatchReaderBuilder::new_with_metadata(bytes, arrow_meta);
            let mask = ProjectionMask::roots(builder.parquet_schema(), col_indices.iter().copied());
            let builder = builder.with_projection(mask);
            let fixed_width = col_indices
                .iter()
                .all(|&i| self.schema.field(i).data_type().primitive_width().is_some());
            let dense = fixed_width
                && (local_doc_ids.len() as u64).saturating_mul(WHOLE_COLUMN_TAKE_DIVISOR)
                    >= self.n_docs;
            if dense {
                // A take this dense touches nearly every page: read the
                // columns whole, in row order, and gather the rows in the
                // caller's order straight from the decoded batches, with no
                // copy of the whole column made first (see
                // WHOLE_COLUMN_TAKE_DIVISOR).
                let reader = builder
                    .build()
                    .map_err(|e| ReadError::Columnar(e.to_string()))?;
                let read_schema = reader.schema();
                let batches = reader
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(|e| ReadError::Columnar(e.to_string()))?;
                Some(gather_rows(&read_schema, &batches, local_doc_ids)?)
            } else {
                // The page index (when present) lets `RowSelection` seek to
                // the relevant pages.
                let (sorted_ids, selection) = row_selection_for_ids(local_doc_ids);
                let reader = builder
                    .with_row_selection(selection)
                    .build()
                    .map_err(|e| ReadError::Columnar(e.to_string()))?;
                let read_schema = reader.schema();
                let batches = reader
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(|e| ReadError::Columnar(e.to_string()))?;
                // `selected` has exactly sorted_ids.len() rows in sorted_ids
                // order (parquet honors the selection).
                let selected = concat_batches(&read_schema, &batches)
                    .map_err(|e| ReadError::Columnar(e.to_string()))?;
                debug_assert_eq!(
                    selected.num_rows(),
                    sorted_ids.len(),
                    "RowSelection rows ≠ requested distinct doc ids"
                );
                // Rank back into the caller's order via take. Cheap: typical k
                // is 10..1000.
                let indices = rank_back_indices(local_doc_ids, &sorted_ids);
                Some(
                    take_record_batch(&selected, &indices)
                        .map_err(|e| ReadError::Columnar(e.to_string()))?,
                )
            }
        };

        // 7. Gather columns in caller's projection order: `_id` from the
        //    sidecar, everything else from the Parquet read's rows.
        let mut columns: Vec<ArrayRef> = Vec::with_capacity(projection.len());
        for &name in projection {
            if use_sidecar_for_id && name == self.id_column {
                columns.push(Arc::clone(sidecar_id.as_ref().expect("built above")));
                continue;
            }
            let rows = parquet_rows
                .as_ref()
                .expect("non-id projection implies a parquet read");
            let idx = rows
                .schema()
                .index_of(name)
                .map_err(|_| ReadError::UnknownColumn(name.to_string()))?;
            columns.push(Arc::clone(rows.column(idx)));
        }
        // The row count is carried explicitly rather than inferred from the
        // columns: a projection can legitimately resolve to no columns at
        // all — a caller naming only columns this file predates — and a
        // batch with neither columns nor a stated row count cannot say how
        // many rows it has. The caller null-fills from this count.
        RecordBatch::try_new_with_options(
            out_schema,
            columns,
            &RecordBatchOptions::new().with_row_count(Some(local_doc_ids.len())),
        )
        .map_err(|e| ReadError::Columnar(e.to_string()))
    }

    /// The `projection` columns of every row of row group `row_group`, in
    /// file order, decoded once from resident bytes. A scan reading whole
    /// row groups takes this rather than
    /// [`take_by_local_doc_ids`](Self::take_by_local_doc_ids) of every row,
    /// which would sort a list of the row group's rows and copy each column
    /// twice more to put them back in that list's order. Columns come out
    /// in `projection`'s order; the string and binary columns named in
    /// `views` decode straight into views ([`view_read_options`]).
    ///
    /// # Errors
    /// - [`ReadError::LazyReaderUnsupported`] — no resident bytes.
    /// - [`ReadError::UnknownColumn`] — a name is not in the file.
    /// - [`ReadError::Columnar`] — `row_group` is past the file's last, or
    ///   a Parquet/Arrow decode failure.
    pub(crate) fn read_row_group(
        &self,
        row_group: usize,
        projection: &[&str],
        views: &[&str],
    ) -> Result<RecordBatch, ReadError> {
        let bytes = self
            .bytes
            .as_ref()
            .ok_or(ReadError::LazyReaderUnsupported)?
            .clone();
        let mut arrow_meta = self.resident_arrow_metadata()?;
        if !views.is_empty() {
            arrow_meta = ArrowReaderMetadata::try_new(
                Arc::clone(arrow_meta.metadata()),
                view_read_options(arrow_meta.schema(), views),
            )
            .map_err(|e| ReadError::Columnar(e.to_string()))?;
        }
        let builder = ParquetRecordBatchReaderBuilder::new_with_metadata(bytes, arrow_meta);
        let (builder, rows) = whole_row_group(builder, row_group, projection)?;
        let reader = builder
            .build()
            .map_err(|e| ReadError::Columnar(e.to_string()))?;
        let read_schema = reader.schema();
        let batches = reader
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| ReadError::Columnar(e.to_string()))?;
        in_projection_order(&read_schema, batches, projection, rows)
    }

    /// The stable-id sidecar sliced from resident bytes, without a read: on a
    /// [fully resident](Self::is_fully_resident) reader, and on a promoted one
    /// whose missing range ([`install_resident_parquet`]) does not overlap
    /// the sidecar. The promotion leaves out only the vector blob, which ends
    /// before the sidecar starts, so a promoted reader's sidecar bytes are the
    /// file's own; the overlap check keeps that true should the hole move.
    ///
    /// [`install_resident_parquet`]: Self::install_resident_parquet
    fn resident_id_sidecar(&self) -> Option<IdSidecar> {
        let loc = self.id_sidecar?;
        let bytes = self.bytes.as_ref()?;
        let holds_sidecar = match self.resident_hole {
            None => self.is_fully_resident(),
            Some((hole, hole_len)) => {
                loc.offset.saturating_add(loc.len) <= hole
                    || loc.offset >= hole.saturating_add(hole_len)
            }
        };
        holds_sidecar.then(|| loc.slice(bytes, self.n_docs))
    }

    /// Build the `_id` column for `local_doc_ids` (in caller order) from
    /// `sidecar`, through [`IdSidecar::ids`]. Direct indexing, so duplicates
    /// and ordering need no rank-back.
    fn id_array_from_sidecar(
        &self,
        sidecar: &IdSidecar,
        local_doc_ids: &[u32],
    ) -> Result<ArrayRef, ReadError> {
        self.id_array(sidecar.ids(local_doc_ids)?)
    }

    /// The `_id` of a few rows from the packed stable-id sidecar of a lazily
    /// opened superfile, reading its directory and only the blocks the rows
    /// fall in — a couple of kilobytes each — rather than the Parquet page
    /// index and the pages that hold them. `None` when the superfile has no
    /// packed sidecar or its sidecar was found broken; a read that fails is
    /// an error the caller answers from Parquet instead, and a block that
    /// does not decode marks the sidecar broken, as a whole-sidecar read
    /// would, so later reads skip it. Blocks at most `gap` bytes apart share
    /// one read
    /// ([`EXACT_MERGE_GAP_BYTES`](crate::supertable::query::df_object_store::EXACT_MERGE_GAP_BYTES)).
    pub(crate) async fn ids_from_sidecar_blocks(
        &self,
        local_doc_ids: &[u32],
        gap: u64,
    ) -> Result<Option<ArrayRef>, ReadError> {
        let Some(loc) = self.id_sidecar else {
            return Ok(None);
        };
        if !loc.packed || self.id_sidecar_broken.load(Ordering::Relaxed) {
            return Ok(None);
        }
        if let Some(&doc_id) = local_doc_ids
            .iter()
            .find(|&&doc| u64::from(doc) >= self.n_docs)
        {
            return Err(ReadError::DocIdOutOfRange {
                doc_id,
                n_docs: self.n_docs,
            });
        }
        let n_docs = self.n_docs as usize;
        let source = self.byte_source();
        let fetch = |what: &'static str| {
            move |source: LazyByteSourceError| ReadError::RangeFetch { what, source }
        };
        let dir_bytes = self
            .id_directory_bytes(loc)
            .await
            .map_err(fetch("stable-id sidecar directory fetch"))?;
        let malformed = |what: String| {
            self.mark_id_sidecar_broken();
            ReadError::MalformedKv(what)
        };
        let dir = ids::PackedDirectory::open(&dir_bytes, n_docs).map_err(malformed)?;
        let mut sorted: Vec<u32> = local_doc_ids.to_vec();
        sorted.sort_unstable();
        sorted.dedup();
        let mut blocks: Vec<usize> = sorted
            .iter()
            .map(|&d| d as usize / ids::BLOCK_DOCS)
            .collect();
        blocks.dedup();
        let sidecar_len = loc.len as usize;
        let ranges: Vec<Range<usize>> = blocks
            .iter()
            .map(|&b| {
                dir.block_range(b, sidecar_len).ok_or_else(|| {
                    malformed(format!("stable-id sidecar block {b} is out of place"))
                })
            })
            .collect::<Result<_, _>>()?;
        // The merge below takes each block to start past the one before it;
        // a directory that says otherwise is corrupt.
        if let Some(w) = ranges.windows(2).find(|w| w[1].start < w[0].end) {
            return Err(malformed(format!(
                "stable-id sidecar block at {}..{} starts before the one before it ends at {}",
                w[1].start, w[1].end, w[0].end
            )));
        }
        // Exact reads, since a block is a few KB and a cache widening each to
        // its read window downloaded hundreds of KB per hit; blocks closer
        // than `gap` share one read, so a superfile with many
        // hits costs a few reads rather than one per block.
        let blocks_at: Vec<Range<u64>> = ranges
            .iter()
            .map(|r| r.start as u64..r.end as u64)
            .collect();
        let spans: Vec<Range<usize>> = merged_within(&blocks_at, gap)
            .into_iter()
            .map(|r| r.start as usize..r.end as usize)
            .collect();
        let span_bodies = try_join_all(
            spans
                .iter()
                .map(|r| source.range_exact(loc.offset + r.start as u64, r.len() as u64)),
        )
        .await
        .map_err(fetch("stable-id sidecar block fetch"))?;
        let bodies: Vec<Bytes> = ranges
            .iter()
            .map(|r| {
                let at = spans.partition_point(|span| span.end <= r.start);
                let span = &spans[at];
                span_bodies[at].slice(r.start - span.start..r.end - span.start)
            })
            .collect();
        let mut by_doc: Vec<i128> = Vec::with_capacity(sorted.len());
        let mut at = 0usize;
        for (&b, body) in blocks.iter().zip(&bodies) {
            let end = sorted[at..]
                .iter()
                .position(|&d| d as usize / ids::BLOCK_DOCS != b)
                .map_or(sorted.len(), |n| at + n);
            ids::ids_in_block(
                body,
                b,
                n_docs,
                dir.n_blocks(),
                &sorted[at..end],
                &mut by_doc,
            )
            .ok_or_else(|| malformed(format!("stable-id sidecar block {b} is malformed")))?;
            at = end;
        }
        let ids: Vec<i128> = local_doc_ids
            .iter()
            .map(|d| by_doc[sorted.binary_search(d).expect("every doc was sorted in")])
            .collect();
        self.id_array(ids).map(Some)
    }

    /// Read the packed sidecar's directory and keep it, so a later
    /// [`Self::ids_from_sidecar_blocks`] costs one round trip for its
    /// blocks. Nothing to do without a packed sidecar; a failed read is left
    /// to that later read to report.
    pub(crate) async fn prewarm_id_directory(&self) {
        let Some(loc) = self.id_sidecar else {
            return;
        };
        // A resident reader resolves ids from its own bytes; the blocks are
        // for a lazy one, and building a byte source here per superfile and
        // query is measurable on a warm table.
        if !loc.packed || self.bytes.is_some() {
            return;
        }
        let _ = self.id_directory_bytes(loc).await;
    }

    /// The packed sidecar at `loc`'s directory: kept from the first read, which fetches it.
    async fn id_directory_bytes(
        &self,
        loc: IdSidecarLocation,
    ) -> Result<Bytes, LazyByteSourceError> {
        if let Some(kept) = self.id_directory.get() {
            return Ok(kept.clone());
        }
        let mut read_here = false;
        let kept = self
            .id_directory
            .get_or_try_init(|| async {
                let dir_len = (ids::directory_len(self.n_docs as usize) as u64).min(loc.len);
                let bytes = self.byte_source().range(loc.offset, dir_len).await?;
                read_here = true;
                Ok::<_, LazyByteSourceError>(bytes)
            })
            .await?
            .clone();
        // Reported once the cell holds the directory, so the listener weighs it.
        if read_here {
            self.loads.loaded();
        }
        Ok(kept)
    }

    /// The `_id` column over `ids`, typed as the table declares it.
    fn id_array(&self, ids: Vec<i128>) -> Result<ArrayRef, ReadError> {
        let id_idx = self
            .schema
            .index_of(&self.id_column)
            .map_err(|_| ReadError::UnknownColumn(self.id_column.clone()))?;
        let (precision, scale) = match self.schema.field(id_idx).data_type() {
            DataType::Decimal128(p, s) => (*p, *s),
            other => {
                return Err(ReadError::Columnar(format!(
                    "id column {} is {other:?}, expected Decimal128",
                    self.id_column
                )));
            }
        };
        let array = Decimal128Array::from_iter_values(ids)
            .with_precision_and_scale(precision, scale)
            .map_err(|e| ReadError::Columnar(e.to_string()))?;
        Ok(Arc::new(array))
    }

    /// Sequential scan of the `_id` column resolving many targets
    /// in **one** pass instead of one pass per target. Returns
    /// `(target, local doc_id)` pairs for the targets present in
    /// this superfile, ascending by target; absent targets are
    /// simply missing from the result. A `doc_id` is the row offset
    /// within this superfile, as used by tombstones / FTS / vector
    /// indices.
    ///
    /// `sorted_targets` must be sorted ascending and deduped — the
    /// scan probes it by binary search, merging the (small, sorted)
    /// target side against the (large) id column, so the cost is
    /// `O(rows · log targets)` for the whole batch rather than
    /// `O(targets · rows)`. The scan stops early once every target
    /// has been located.
    ///
    /// `_id` is stored as `Decimal128` with the supertable's
    /// fixed precision/scale; we decode each value as `i128`.
    ///
    /// Used by the WAL tombstone phase's target-resolution sweep:
    /// given the mutation's target ids, scan each candidate
    /// superfile once to find where those rows live so the phase
    /// can mark their bits. Rebuilds a `ParquetRecordBatchReader`
    /// each call (cold recovery path), rather than reusing the
    /// cached Arrow metadata like `take_by_local_doc_ids` does.
    pub(crate) fn id_lookup_many(
        &self,
        sorted_targets: &[i128],
    ) -> Result<Vec<(i128, u32)>, ReadError> {
        debug_assert!(
            sorted_targets.windows(2).all(|w| w[0] < w[1]),
            "id_lookup_many requires ascending, deduped targets"
        );
        if sorted_targets.is_empty() {
            return Ok(Vec::new());
        }
        let bytes = self.bytes.clone().ok_or_else(|| {
            ReadError::Io(io::Error::other(
                "id_lookup_many requires an eager-opened superfile; this reader was \
                 opened via the lazy path and does not hold the full superfile bytes",
            ))
        })?;
        let builder = ParquetRecordBatchReaderBuilder::try_new(bytes)
            .map_err(|e| ReadError::Footer(footer::FooterError::Parquet(e)))?;
        // _id is always at index 0
        let descriptor = builder.parquet_schema().clone();
        let reader = builder
            .with_projection(ProjectionMask::leaves(&descriptor, vec![0]))
            .build()
            .map_err(|e| ReadError::Footer(footer::FooterError::Parquet(e)))?;

        // Parallel to `sorted_targets`: the doc_id each target
        // resolved to, or `None` while it is still unfound.
        let mut hits: Vec<Option<u32>> = vec![None; sorted_targets.len()];
        let mut n_found: usize = 0;

        let mut row_offset: u32 = 0;
        'scan: for batch_res in reader {
            // `batch_res` is `Result<RecordBatch, ArrowError>`;
            // funnel through ParquetError so the whole id_lookup
            // path surfaces a single error variant.
            let batch =
                batch_res.map_err(|e| ReadError::Footer(footer::FooterError::Parquet(e.into())))?;
            let id_idx = batch.schema().index_of(&self.id_column).map_err(|_| {
                ReadError::MalformedKv(format!(
                    "id_column {:?} declared in KV metadata but missing from parquet schema",
                    self.id_column
                ))
            })?;
            let arr = batch.column(id_idx);
            let id_arr = arr
                .as_any()
                .downcast_ref::<Decimal128Array>()
                .ok_or_else(|| {
                    ReadError::MalformedKv(format!(
                        "id_column {:?} is not Decimal128",
                        self.id_column
                    ))
                })?;
            for i in 0..id_arr.len() {
                // Probe the small sorted target side rather than
                // re-scanning the column per target. Nothing is
                // assumed about the column's own ordering, so this
                // stays correct for merged / rewritten superfiles.
                if let Ok(t) = sorted_targets.binary_search(&id_arr.value(i)) {
                    // First occurrence wins, matching the
                    // single-target scan's semantics.
                    if hits[t].is_none() {
                        hits[t] = Some(row_offset + i as u32);
                        n_found += 1;
                        if n_found == sorted_targets.len() {
                            break 'scan;
                        }
                    }
                }
            }
            row_offset = row_offset.checked_add(id_arr.len() as u32).ok_or_else(|| {
                ReadError::MalformedKv("row_offset overflow scanning id column".to_string())
            })?;
        }

        Ok(sorted_targets
            .iter()
            .zip(hits)
            .filter_map(|(&target, hit)| hit.map(|doc_id| (target, doc_id)))
            .collect())
    }

    /// Single-column BM25 search across the unified FTS reader.
    ///
    /// `query` is tokenized by the same tokenizer the column was built
    /// with (its per-column analyzer). Returns `(local_doc_id, score)`
    /// hits ordered by descending score — this is the hit kernel, not a
    /// row-returning search; row materialization is `take_by_local_doc_ids`.
    ///
    /// ## Clause sigils (`+term`, `-term`)
    ///
    /// A `+`-prefixed term is a **must**: every result contains it. A
    /// `-`-prefixed term is a **must-not**: any doc containing it is
    /// excluded, regardless of score. Bare terms take their polarity
    /// from `mode`, the default operator: `And` requires them like
    /// musts; `Or` makes them scoring-only **shoulds** when a must
    /// exists (`"+climate policy"` matches docs with `climate`, and
    /// docs also mentioning `policy` rank higher) and a plain union
    /// when none does. A query with only negated terms is rejected
    /// (`FtsError::NegationOnly`).
    pub async fn bm25_hits_async(
        &self,
        column: &str,
        query: &str,
        k: usize,
        mode: BoolMode,
    ) -> Result<Vec<(RowId, f32)>, ReadError> {
        // Tokenize with the target column's configured tokenizer so query
        // terms match how the column was indexed (its analysis chain).
        // A column this superfile has no full-text index for fails here,
        // where the reason is still nameable, rather than after a pass with
        // some other column's analyzer.
        let fts = self
            .fts()
            .ok_or_else(|| ReadError::MissingKv(kv::FTS_OFFSET))?;
        let tok: Arc<dyn Tokenizer> = fts.column_tokenizer(column)?;

        // Split the query into clause lists and resolve the bare
        // tokens' polarity from the default operator. The parsed
        // tokens borrow `query`, so nothing is copied here.
        let clauses = tok.parse(query).into_clauses(mode);
        if !clauses.must_fuzzies.is_empty()
            || !clauses.should_fuzzies.is_empty()
            || !clauses.negative_fuzzies.is_empty()
        {
            return Err(ReadError::Fts(Box::new(FtsError::FuzzyNeedsTable)));
        }
        let musts: Vec<&str> = clauses.musts.iter().map(|t| &**t).collect();
        let shoulds: Vec<&str> = clauses.shoulds.iter().map(|t| &**t).collect();
        let negatives: Vec<&str> = clauses.negatives.iter().map(|t| &**t).collect();
        // `Phrase::map` keeps each term's offset, which is what a
        // phrase on a stopworded column needs: its terms were not
        // adjacent in the query and must not be required adjacent here.
        let own = |phrases: Vec<Phrase<Cow<'_, str>>>| -> Vec<Phrase<String>> {
            phrases.iter().map(|p| p.map(|t| t.to_string())).collect()
        };
        let must_phrases = own(clauses.must_phrases);
        let should_phrases = own(clauses.should_phrases);
        let negative_phrases = own(clauses.negative_phrases);
        self.bm25_search_clauses(
            column,
            ClauseLists {
                musts: &musts,
                shoulds: &shoulds,
                negatives: &negatives,
                must_phrases: &must_phrases,
                should_phrases: &should_phrases,
                negative_phrases: &negative_phrases,
                idf: fts_reader::QueryIdf::ThisFile,
                prefetched: None,
                live_floor: None,
                allow: None,
                exact_count: false,
            },
            k,
            f32::NEG_INFINITY,
        )
        .await
    }

    /// Pre-tokenized variant of [`Self::bm25_hits_async`] — the caller
    /// supplies the already-tokenized term slice and we skip the
    /// tokenizer pass.
    ///
    /// Used by the supertable layer's fan-out: the cross-superfile
    /// search tokenizes the query once at the orchestrator (to
    /// compute the bloom-skip mask) and then passes the same
    /// `terms` slice to every per-superfile search, avoiding
    /// `(N+1)·T` redundant tokenizations across N superfiles and
    /// a T-token query.
    ///
    /// Terms must already be tokenized to the column's dictionary key form —
    /// the column's own tokenizer, e.g. `StandardTokenizer.tokenize(query)`
    /// for a plain `standard` column.
    pub async fn bm25_search_pretokenized(
        &self,
        column: &str,
        terms: &[&str],
        k: usize,
        mode: BoolMode,
    ) -> Result<Vec<(RowId, f32)>, ReadError> {
        self.bm25_search_pretokenized_with_floor(column, terms, k, mode, f32::NEG_INFINITY)
            .await
    }

    /// [`Self::bm25_search_pretokenized`] with a score floor: docs
    /// scoring strictly below `floor` are pruned inside the kernels
    /// (BMW / MaxScore / AND block skips all start from the floor);
    /// docs scoring exactly `floor` are still returned. Used by the
    /// supertable fan-out to share the global kth-best score across
    /// segments. See [`FtsReader::search_with_floor`].
    pub async fn bm25_search_pretokenized_with_floor(
        &self,
        column: &str,
        terms: &[&str],
        k: usize,
        mode: BoolMode,
        floor: f32,
    ) -> Result<Vec<(RowId, f32)>, ReadError> {
        let fts = self
            .fts()
            .ok_or_else(|| ReadError::MissingKv(kv::FTS_OFFSET))?;
        Ok(fts.search_with_floor(column, terms, k, mode, floor).await?)
    }

    /// Unranked token match: the `local_doc_id`s matching the
    /// `tokens` under `mode` (`And` = every token, `Or` = any token),
    /// in ascending order. No BM25 scoring. `tokens` are already
    /// tokenized terms. Delegates to [`FtsReader::token_match`].
    pub async fn token_match(
        &self,
        column: &str,
        tokens: &[&str],
        mode: BoolMode,
    ) -> Result<(Vec<RowId>, MatchWork), ReadError> {
        let fts = self
            .fts()
            .ok_or_else(|| ReadError::MissingKv(kv::FTS_OFFSET))?;
        Ok(fts.token_match(column, tokens, mode).await?)
    }

    /// [`Self::token_match`] with terms a table-level term index already
    /// resolved served from `prefetched`, so the dictionary is read only
    /// for tokens the memo lacks. Delegates to
    /// [`FtsReader::token_match_prefetched`].
    pub(crate) async fn token_match_prefetched(
        &self,
        column: &str,
        tokens: &[&str],
        mode: BoolMode,
        prefetched: Option<&FetchedTermMemo>,
        dict: &QueryDict,
    ) -> Result<(Vec<RowId>, MatchWork), ReadError> {
        let fts = self
            .fts()
            .ok_or_else(|| ReadError::MissingKv(kv::FTS_OFFSET))?;
        Ok(fts
            .token_match_prefetched(column, tokens, mode, prefetched, dict)
            .await?)
    }

    /// [`Self::token_match_prefetched`] in blob ids, ascending, without reading the doc-id map.
    pub(crate) async fn token_match_prefetched_in_blob_ids(
        &self,
        column: &str,
        tokens: &[&str],
        mode: BoolMode,
        prefetched: Option<&FetchedTermMemo>,
        dict: &QueryDict,
    ) -> Result<(Vec<FtsDocId>, MatchWork), ReadError> {
        let fts = self
            .fts()
            .ok_or_else(|| ReadError::MissingKv(kv::FTS_OFFSET))?;
        Ok(fts
            .token_match_prefetched_in_blob_ids(column, tokens, mode, prefetched, dict)
            .await?)
    }

    /// Whether this superfile's text index numbers its documents in an order of its own, so a set
    /// of its blob ids is not a set of its rows. `false` with no text index.
    pub(crate) fn has_doc_map(&self) -> bool {
        self.fts().is_some_and(FtsReader::has_doc_map)
    }

    /// `set` as rows. A blob-id set goes through this superfile's doc-id map; a blob stored in
    /// row order has no map to read.
    pub(crate) async fn admitted_rows(
        &self,
        set: &Admitted,
    ) -> Result<Arc<RoaringBitmap>, ReadError> {
        match set {
            Admitted::Rows(rows) => Ok(Arc::clone(rows)),
            Admitted::BlobIds(ids) => {
                let fts = self
                    .fts()
                    .ok_or_else(|| ReadError::MissingKv(kv::FTS_OFFSET))?;
                let rows = fts
                    .ids_to_rows_async(ids.iter().map(FtsDocId::new).collect())
                    .await?;
                Ok(Arc::new(row_bitmap(&rows)))
            }
        }
    }

    /// [`FtsReader::exact_match_candidates`] on this superfile's index.
    pub(crate) async fn exact_match_candidates(
        &self,
        column: &str,
        tokens: &[&str],
        prefetched: Option<&FetchedTermMemo>,
        dict: &QueryDict,
    ) -> Result<(Vec<RowId>, MatchWork), ReadError> {
        let fts = self
            .fts()
            .ok_or_else(|| ReadError::MissingKv(kv::FTS_OFFSET))?;
        Ok(fts
            .exact_match_candidates(column, tokens, prefetched, dict)
            .await?)
    }

    /// The cursors of an `Or` match over `tokens`, built once for this
    /// superfile's doc-id slices. Delegates to
    /// [`FtsReader::match_cursor_set`].
    pub(crate) async fn match_cursor_set(
        &self,
        column: &str,
        tokens: &[&str],
        prefetched: Option<&FetchedTermMemo>,
    ) -> Result<(OrCursorSet, MatchWork), ReadError> {
        let fts = self
            .fts()
            .ok_or_else(|| ReadError::MissingKv(kv::FTS_OFFSET))?;
        Ok(fts.match_cursor_set(column, tokens, prefetched).await?)
    }

    /// One doc-id slice of an `Or` match against cursors
    /// [`Self::match_cursor_set`] built, in blob ids. Delegates to
    /// [`FtsReader::token_match_range_in_blob_ids`].
    pub(crate) fn token_match_range_in_blob_ids(
        &self,
        set: &OrCursorSet,
        start: u32,
        end: u32,
    ) -> Result<(Vec<FtsDocId>, MatchWork), ReadError> {
        let fts = self
            .fts()
            .ok_or_else(|| ReadError::MissingKv(kv::FTS_OFFSET))?;
        Ok(fts.token_match_range_in_blob_ids(set, start, end)?)
    }

    /// Unranked blob ids of this superfile's FTS index as ascending rows through the held doc-id
    /// map; `None` while none is held. Delegates to [`FtsReader::held_ids_to_rows`].
    pub(crate) fn held_ids_to_rows(
        &self,
        ids: &[FtsDocId],
    ) -> Result<Option<Vec<RowId>>, ReadError> {
        let fts = self
            .fts()
            .ok_or_else(|| ReadError::MissingKv(kv::FTS_OFFSET))?;
        Ok(fts.held_ids_to_rows(ids)?)
    }

    /// Unranked blob ids as ascending rows through the doc-id map's pages, keeping nothing.
    /// Delegates to [`FtsReader::ids_to_rows_in_pages`].
    pub(crate) async fn ids_to_rows_in_pages(
        &self,
        ids: Vec<FtsDocId>,
        set: &OrCursorSet,
    ) -> Result<Vec<RowId>, ReadError> {
        let fts = self
            .fts()
            .ok_or_else(|| ReadError::MissingKv(kv::FTS_OFFSET))?;
        Ok(fts.ids_to_rows_in_pages(ids, set).await?)
    }

    /// Widen the tokens of one `LIKE` leaf to the indexed terms of
    /// `column` each covers, in one dictionary pass (a slot is `None` when
    /// more than `max_terms` qualify, or when it needs the whole column
    /// walked and `allow_full_walk` is off); `fold` compares terms under
    /// the `ILIKE` folding. Delegates to [`FtsReader::expand_terms`].
    pub(crate) async fn expand_terms(
        &self,
        column: &str,
        patterns: &[TermPattern<'_>],
        fold: bool,
        max_terms: usize,
        allow_full_walk: bool,
        pool: Option<&ThreadPool>,
        dict: &QueryDict,
    ) -> Result<(Vec<Option<Vec<String>>>, MatchWork), ReadError> {
        let fts = self
            .fts()
            .ok_or_else(|| ReadError::MissingKv(kv::FTS_OFFSET))?;
        Ok(fts
            .expand_terms(
                column,
                patterns,
                fold,
                max_terms,
                allow_full_walk,
                pool,
                dict,
            )
            .await?)
    }

    /// For each of `needles`, the rows of `column` an `ILIKE '%needle%'`
    /// matches (a `lower(column) LIKE '%needle%'` without `fold`), decided
    /// from the dictionary and postings in one walk but for the rows it
    /// marks doubtful; every needle meets the exact rule.
    /// What it holds meanwhile is charged to `budget`. Delegates to
    /// [`FtsReader::contains_rows`].
    pub(crate) async fn contains_rows(
        &self,
        column: &str,
        needles: &[&str],
        fold: bool,
        pool: Option<&ThreadPool>,
        budget: Option<&Arc<ConnectionMemoryBudget>>,
        space: SetSpace,
    ) -> Result<(Vec<ContainsRows>, MatchWork), ReadError> {
        let fts = self
            .fts()
            .ok_or_else(|| ReadError::MissingKv(kv::FTS_OFFSET))?;
        Ok(fts
            .contains_rows(column, needles, fold, pool, budget, space)
            .await?)
    }

    /// For each of `patterns`, the rows of `column` holding a term the word
    /// pattern matches, decided from the dictionary and postings in one walk but
    /// for the rows it marks doubtful. Delegates to [`FtsReader::word_rows`].
    pub(crate) async fn word_rows(
        &self,
        column: &str,
        patterns: &[&WordPattern],
        pool: Option<&ThreadPool>,
        budget: Option<&Arc<ConnectionMemoryBudget>>,
        space: SetSpace,
    ) -> Result<(Vec<ContainsRows>, MatchWork), ReadError> {
        let fts = self
            .fts()
            .ok_or_else(|| ReadError::MissingKv(kv::FTS_OFFSET))?;
        Ok(fts.word_rows(column, patterns, pool, budget, space).await?)
    }

    /// For each of `fuzzy`, the rows of `column` holding a term with a word within its edits of
    /// its target, decided from the dictionary and postings in one walk but for the rows it marks
    /// doubtful. Delegates to [`FtsReader::fuzzy_rows`].
    pub(crate) async fn fuzzy_rows(
        &self,
        column: &str,
        fuzzy: &[&FuzzyWord],
        pool: Option<&ThreadPool>,
        budget: Option<&Arc<ConnectionMemoryBudget>>,
        space: SetSpace,
    ) -> Result<(Vec<ContainsRows>, MatchWork), ReadError> {
        let fts = self
            .fts()
            .ok_or_else(|| ReadError::MissingKv(kv::FTS_OFFSET))?;
        Ok(fts.fuzzy_rows(column, fuzzy, pool, budget, space).await?)
    }

    /// For each of `terms`, the rows of `column` that hold the term as one
    /// of their tokens under `analyzer`, from the postings alone: every row
    /// proven, none doubtful. Delegates to [`FtsReader::term_rows`].
    #[allow(clippy::too_many_arguments)]
    pub(crate) async fn term_rows(
        &self,
        column: &str,
        analyzer: &'static str,
        terms: &[&str],
        prefetched: Option<&FetchedTermMemo>,
        dict: &QueryDict,
        space: SetSpace,
        pool: Option<&ThreadPool>,
    ) -> Result<(Vec<ContainsRows>, MatchWork), ReadError> {
        let fts = self
            .fts()
            .ok_or_else(|| ReadError::MissingKv(kv::FTS_OFFSET))?;
        Ok(fts
            .term_rows(column, analyzer, terms, prefetched, dict, space, pool)
            .await?)
    }

    /// See [`FtsReader::text_rows`].
    #[allow(clippy::too_many_arguments)]
    pub(crate) async fn text_rows(
        &self,
        column: &str,
        analyzer: &'static str,
        words: &[&str],
        phrases: &[Phrase<String>],
        mode: BoolMode,
        prefetched: Option<&FetchedTermMemo>,
        pool: Option<&ThreadPool>,
        space: SetSpace,
    ) -> Result<(ContainsRows, MatchWork), ReadError> {
        let fts = self
            .fts()
            .ok_or_else(|| ReadError::MissingKv(kv::FTS_OFFSET))?;
        Ok(fts
            .text_rows(
                column, analyzer, words, phrases, mode, prefetched, pool, space,
            )
            .await?)
    }

    /// Unranked token-match **count**: the number of `local_doc_id`s
    /// [`token_match`](Self::token_match) would return under `mode`,
    /// without materializing the id `Vec`. Delegates to
    /// [`FtsReader::token_match_count`].
    pub async fn token_match_count(
        &self,
        column: &str,
        tokens: &[&str],
        mode: BoolMode,
    ) -> Result<(u64, MatchWork), ReadError> {
        let fts = self
            .fts()
            .ok_or_else(|| ReadError::MissingKv(kv::FTS_OFFSET))?;
        Ok(fts.token_match_count(column, tokens, mode).await?)
    }

    /// [`Self::token_match_count`] served from `prefetched`; see
    /// [`Self::token_match_prefetched`].
    pub(crate) async fn token_match_count_prefetched(
        &self,
        column: &str,
        tokens: &[&str],
        mode: BoolMode,
        prefetched: Option<&FetchedTermMemo>,
    ) -> Result<(u64, MatchWork), ReadError> {
        let fts = self
            .fts()
            .ok_or_else(|| ReadError::MissingKv(kv::FTS_OFFSET))?;
        Ok(fts
            .token_match_count_prefetched(column, tokens, mode, prefetched)
            .await?)
    }

    /// Phrase-aware unranked match: `local_doc_id`s whose `column`
    /// matches the `terms` and exact `phrases` under `mode`,
    /// ascending. Used by the table layer whenever the match set
    /// contains a phrase; plain-token queries keep
    /// [`token_match`](Self::token_match).
    pub async fn atoms_match_ids(
        &self,
        column: &str,
        terms: &[&str],
        phrases: &[Phrase<String>],
        mode: BoolMode,
    ) -> Result<(Vec<RowId>, MatchWork), ReadError> {
        self.atoms_match_ids_prefetched(column, terms, phrases, mode, None)
            .await
    }

    /// [`Self::atoms_match_ids`] with a memo of located postings: a term or
    /// phrase member the memo holds is not looked up in the dictionary.
    pub(crate) async fn atoms_match_ids_prefetched(
        &self,
        column: &str,
        terms: &[&str],
        phrases: &[Phrase<String>],
        mode: BoolMode,
        prefetched: Option<&FetchedTermMemo>,
    ) -> Result<(Vec<RowId>, MatchWork), ReadError> {
        let fts = self
            .fts()
            .ok_or_else(|| ReadError::MissingKv(kv::FTS_OFFSET))?;
        Ok(fts
            .atoms_match_ids_prefetched(column, terms, phrases, mode, prefetched, None)
            .await?)
    }

    /// Phrase-aware unranked match **count** — the phrase sibling of
    /// [`token_match_count`](Self::token_match_count). `neg_terms` /
    /// `neg_phrases` are counted as a skip-based exclusion gate (a doc
    /// matching any negated clause is not counted); pass empty slices for
    /// an unnegated count.
    pub async fn atoms_match_count(
        &self,
        column: &str,
        terms: &[&str],
        phrases: &[Phrase<String>],
        mode: BoolMode,
        neg_terms: &[&str],
        neg_phrases: &[Phrase<String>],
    ) -> Result<(u64, MatchWork), ReadError> {
        self.atoms_match_count_prefetched(
            column,
            terms,
            phrases,
            mode,
            neg_terms,
            neg_phrases,
            None,
        )
        .await
    }

    /// [`Self::atoms_match_count`] with a memo of located postings: a term or
    /// phrase member the memo holds is not looked up in the dictionary.
    #[allow(clippy::too_many_arguments)]
    pub(crate) async fn atoms_match_count_prefetched(
        &self,
        column: &str,
        terms: &[&str],
        phrases: &[Phrase<String>],
        mode: BoolMode,
        neg_terms: &[&str],
        neg_phrases: &[Phrase<String>],
        prefetched: Option<&FetchedTermMemo>,
    ) -> Result<(u64, MatchWork), ReadError> {
        let fts = self
            .fts()
            .ok_or_else(|| ReadError::MissingKv(kv::FTS_OFFSET))?;
        Ok(fts
            .atoms_match_count_prefetched(
                column,
                terms,
                phrases,
                mode,
                neg_terms,
                neg_phrases,
                prefetched,
            )
            .await?)
    }

    /// Document frequency of `token` in `column` (0 if absent) — a cheap
    /// header-only read used to estimate a predicate's match count
    /// before running `token_match`. Delegates to
    /// [`FtsReader::term_df`].
    pub async fn term_df(&self, column: &str, token: &str) -> Result<(u64, MatchWork), ReadError> {
        let fts = self
            .fts()
            .ok_or_else(|| ReadError::MissingKv(kv::FTS_OFFSET))?;
        Ok(fts.term_df(column, token).await?)
    }

    /// A prefetched-term memo for terms whose dictionary values are already
    /// known, fetching only their postings. Delegates to
    /// [`FtsReader::memo_from_dict_values`].
    pub(crate) async fn term_memo_from_dict_values(
        &self,
        terms: &[(&str, u64, DictEntry)],
    ) -> Result<FetchedTermMemo, ReadError> {
        let fts = self
            .fts()
            .ok_or_else(|| ReadError::MissingKv(kv::FTS_OFFSET))?;
        Ok(fts.memo_from_dict_values(terms).await?)
    }

    /// What a table-level term index records about each of `tokens` in
    /// `column`, in input order (`None` for an absent token). Delegates to
    /// [`FtsReader::term_index_facts`].
    #[cfg(test)]
    pub(crate) async fn term_index_facts(
        &self,
        column: &str,
        tokens: &[&str],
    ) -> Result<Vec<Option<TermIndexFact>>, ReadError> {
        let fts = self
            .fts()
            .ok_or_else(|| ReadError::MissingKv(kv::FTS_OFFSET))?;
        Ok(fts.term_index_facts(column, tokens).await?)
    }

    /// Document frequency of each of `tokens` in `column`, in input order (0
    /// for any absent token). Batched sibling of [`Self::term_df`]: resolves
    /// the whole set with one dictionary parse and one coalesced header fetch.
    /// Delegates to [`FtsReader::term_dfs`].
    pub async fn term_dfs(
        &self,
        column: &str,
        tokens: &[&str],
    ) -> Result<(Vec<u64>, MatchWork), ReadError> {
        let fts = self
            .fts()
            .ok_or_else(|| ReadError::MissingKv(kv::FTS_OFFSET))?;
        Ok(fts.term_dfs(column, tokens).await?)
    }

    /// [`Self::term_dfs`] with the dictionary read through `dict`, which may already hold it.
    pub(crate) async fn term_dfs_with_dict(
        &self,
        column: &str,
        tokens: &[&str],
        dict: &QueryDict,
    ) -> Result<(Vec<u64>, MatchWork), ReadError> {
        let fts = self
            .fts()
            .ok_or_else(|| ReadError::MissingKv(kv::FTS_OFFSET))?;
        Ok(fts.term_dfs_with_dict(column, tokens, dict).await?)
    }

    /// Open-wave fetch of `terms`' dictionary slots + postings ranges
    /// with per-term df, for the fused global-stats gather. Delegates to
    /// [`FtsReader::fetch_scored_terms`].
    pub(crate) async fn fetch_scored_terms(
        &self,
        column: &str,
        terms: &[&str],
    ) -> Result<fts_reader::FetchedTermMemo, ReadError> {
        let fts = self
            .fts()
            .ok_or_else(|| ReadError::MissingKv(kv::FTS_OFFSET))?;
        Ok(fts.fetch_scored_terms(column, terms).await?)
    }

    /// Two-pass exact match of a **raw string** `value` against
    /// `column`'s stored values. The input is a raw string, **not**
    /// tokens — tokenization is used only to prune candidates, never as
    /// the match:
    ///
    ///   1. **Prune (index).** Tokenize `value` and `token_match` its
    ///      tokens under `And` to get candidate rows that contain all of
    ///      them. (An empty token set — e.g. punctuation-only `value` —
    ///      can't prune, so every row is a candidate.)
    ///   2. **Verify (text).** Decode `column` for those candidates and
    ///      keep the rows whose stored value **equals `value` exactly**.
    ///
    /// Returns the verified `local_doc_id`s in ascending order. Works
    /// for single-word and multi-word strings alike — the token count
    /// only affects pruning, never the raw-string comparison.
    /// Returns the verified ids plus the prune pass's posting-walk work.
    pub async fn exact_match(
        &self,
        column: &str,
        value: &str,
    ) -> Result<(Vec<RowId>, MatchWork), ReadError> {
        // Pass 1 — candidate rows via the index: the term-AND of the
        // string's tokens (a superset of the exact matches). Tokenize
        // with the column's configured tokenizer to match the index; a
        // column with no full-text index here has no dictionary to prune
        // through, so it fails rather than pruning with a foreign analyzer.
        let fts = self
            .fts()
            .ok_or_else(|| ReadError::MissingKv(kv::FTS_OFFSET))?;
        let tok: Arc<dyn Tokenizer> = fts.column_tokenizer(column)?;
        let tokens: Vec<String> = tok.tokenize(value).collect();
        let (candidates, work): (Vec<RowId>, MatchWork) = if tokens.is_empty() {
            // No tokens to prune with: every row is a candidate.
            (
                (0..self.n_docs() as u32).map(RowId::new).collect(),
                MatchWork::default(),
            )
        } else {
            let refs: Vec<&str> = tokens.iter().map(String::as_str).collect();
            self.token_match(column, &refs, BoolMode::And).await?
        };
        if candidates.is_empty() {
            return Ok((Vec::new(), work));
        }

        // Pass 2 — verify raw-string equality on the decoded text.
        let candidate_rows: Vec<u32> = candidates.iter().copied().map(RowId::get).collect();
        let batch = self.take_by_local_doc_ids(&candidate_rows, &[column])?;
        let col = batch
            .column(0)
            .as_any()
            .downcast_ref::<LargeStringArray>()
            .ok_or_else(|| {
                ReadError::Io(io::Error::other(format!(
                    "exact_match: column '{column}' is not LargeUtf8"
                )))
            })?;
        // `take_by_local_doc_ids` returns rows in `candidates` order, so
        // row `i` is `candidates[i]`; candidates are ascending, so the
        // kept ids stay ascending.
        let mut out = Vec::new();
        for (i, &doc) in candidates.iter().enumerate() {
            if !col.is_null(i) && col.value(i) == value {
                out.push(doc);
            }
        }
        Ok((out, work))
    }

    /// Pre-tokenized BM25 search over explicit clause lists — the
    /// clause sibling of [`Self::bm25_search_pretokenized`]. The
    /// supertable fan-out parses the `+`/`-` sigils and resolves the
    /// default operator once at the orchestrator, then hands every
    /// superfile the split lists through here. `musts` all have to
    /// match; `shoulds` only raise scores; `negatives` exclude. Docs
    /// scoring strictly below `floor` are pruned
    /// (`f32::NEG_INFINITY` disables the floor).
    pub(crate) async fn bm25_search_clauses(
        &self,
        column: &str,
        lists: ClauseLists<'_>,
        k: usize,
        floor: f32,
    ) -> Result<Vec<(RowId, f32)>, ReadError> {
        let fts = self
            .fts()
            .ok_or_else(|| ReadError::MissingKv(kv::FTS_OFFSET))?;
        Ok(fts.search_excluding(column, lists, k, floor).await?)
    }

    /// I/O half of [`Self::bm25_search_clauses`] — resolves the column
    /// and fetches every cursor [`Self::run_prepared`] needs to score.
    pub(crate) async fn prepare_clauses(
        &self,
        column: &str,
        lists: ClauseLists<'_>,
        k: usize,
        floor: f32,
        scoring: &ScoringView<'_>,
    ) -> Result<PreparedClauses, ReadError> {
        let fts = self.fts_scored(scoring)?;
        Ok(fts.prepare_clauses(column, lists, k, floor).await?)
    }

    /// CPU half paired with [`Self::prepare_clauses`] — scores the
    /// cursors it fetched.
    ///
    /// `bm25` must be the same override the paired `prepare_clauses`
    /// was given: the cursors carry the bounds they were built with, and
    /// scoring divides by a norm table derived from that same override.
    /// `with_bm25_override` is deterministic, so two separately-derived
    /// views of one pair agree bit for bit.
    #[cfg(test)]
    pub(crate) fn run_prepared(
        &self,
        prep: PreparedClauses,
        scoring: &ScoringView<'_>,
    ) -> Result<Vec<(RowId, f32)>, ReadError> {
        let fts = self.fts_scored(scoring)?;
        Ok(fts.run_prepared(prep)?)
    }

    /// [`Self::run_prepared`] in blob ids, for a caller that translates the
    /// hits itself on its own runtime ([`Self::hits_to_rows_async`]).
    pub(crate) fn run_prepared_in_blob_ids(
        &self,
        prep: PreparedClauses,
        scoring: &ScoringView<'_>,
    ) -> Result<Vec<(FtsDocId, f32)>, ReadError> {
        let fts = self.fts_scored(scoring)?;
        Ok(fts.run_prepared_in_blob_ids(prep)?)
    }

    /// [`Self::run_prepared_with_count`] in blob ids.
    pub(crate) fn run_prepared_with_count_in_blob_ids(
        &self,
        prep: PreparedClauses,
        scoring: &ScoringView<'_>,
    ) -> Result<(Vec<(FtsDocId, f32)>, u64), ReadError> {
        let fts = self.fts_scored(scoring)?;
        Ok(fts.run_prepared_with_count_in_blob_ids(prep)?)
    }

    /// Blob-id hits of this superfile's FTS index as rows, reading only the
    /// doc-id map pages they fall in when the map is not in memory.
    pub(crate) async fn hits_to_rows_async(
        &self,
        hits: Vec<(FtsDocId, f32)>,
    ) -> Result<Vec<(RowId, f32)>, ReadError> {
        let fts = self
            .fts()
            .ok_or_else(|| ReadError::MissingKv(kv::FTS_OFFSET))?;
        Ok(fts.hits_to_rows_async(hits).await?)
    }

    /// The FTS reader a scored query should read through: this
    /// superfile's own, or a view of it that scores with `scoring`
    /// instead of what each column baked in.
    ///
    /// Borrowed when there is no override, which is the default path
    /// and costs nothing. An override clones the reader — an `Arc` bump
    /// for the blob plus one 1 KiB decode table per column that
    /// actually moves — and records the factor that keeps each column's
    /// stored bounds upper bounds under what is being scored.
    fn fts_scored(&self, scoring: &ScoringView<'_>) -> Result<ScoredFts<'_>, ReadError> {
        let fts = self
            .fts()
            .ok_or_else(|| ReadError::MissingKv(kv::FTS_OFFSET))?;
        // A poisoned memo is read through: it holds one pair, replaced
        // whole, so a panic while it was held leaves it a valid pair, and
        // failing every later search on this reader would be worse.
        if let Some((cached, view)) = self
            .scored_fts
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .as_ref()
            && scoring.norms.is_none()
            && cached.matches(scoring)
        {
            return Ok(ScoredFts::Derived(Arc::clone(view)));
        }
        let Some(view) = fts.with_scoring(scoring) else {
            return Ok(ScoredFts::Baked(fts));
        };
        let view = Arc::new(view);
        if scoring.norms.is_some() {
            return Ok(ScoredFts::Derived(view));
        }
        // Last writer wins. Two queries racing here derive the same view
        // from the same inputs — `with_scoring` is deterministic — so which
        // one lands is immaterial.
        *self
            .scored_fts
            .write()
            .unwrap_or_else(PoisonError::into_inner) =
            Some((ScoringKey::of(scoring), Arc::clone(&view)));
        self.loads.loaded();
        Ok(ScoredFts::Derived(view))
    }

    /// Multi-term OR BM25 search restricted to a doc_id sub-range.
    ///
    /// Mirrors [`Self::bm25_search_pretokenized`] in `BoolMode::Or`
    /// shape but only scores docs in `[doc_id_start, doc_id_end)`.
    /// Used by the supertable layer's intra-superfile parallel
    /// fan-out: the supertable splits each superfile into N
    /// equal-width sub-ranges, runs one call per sub-range in
    /// parallel on the reader pool, then merges the per-sub-range
    /// top-K heaps.
    ///
    /// Single-term inputs (`terms.len() == 1`) are not optimized
    /// here — they already finish in microseconds via
    /// [`Self::bm25_search_pretokenized`]; the supertable layer
    /// should keep them on the un-ranged path.
    pub async fn bm25_search_or_range_pretokenized(
        &self,
        column: &str,
        terms: &[&str],
        k: usize,
        doc_id_start: u32,
        doc_id_end: u32,
    ) -> Result<Vec<(RowId, f32)>, ReadError> {
        self.bm25_search_or_range_pretokenized_with_floor(
            column,
            terms,
            k,
            doc_id_start,
            doc_id_end,
            f32::NEG_INFINITY,
            fts_reader::QueryIdf::ThisFile,
        )
        .await
    }

    /// [`Self::bm25_search_or_range_pretokenized`] with a score floor —
    /// same contract as [`Self::bm25_search_pretokenized_with_floor`].
    pub(crate) async fn bm25_search_or_range_pretokenized_with_floor(
        &self,
        column: &str,
        terms: &[&str],
        k: usize,
        doc_id_start: u32,
        doc_id_end: u32,
        floor: f32,
        idf: fts_reader::QueryIdf<'_>,
    ) -> Result<Vec<(RowId, f32)>, ReadError> {
        let fts = self
            .fts()
            .ok_or_else(|| ReadError::MissingKv(kv::FTS_OFFSET))?;
        Ok(fts
            .search_or_range_pretokenized_with_floor(
                column,
                terms,
                k,
                doc_id_start,
                doc_id_end,
                floor,
                idf,
            )
            .await?)
    }

    /// Build the OR cursor set for `terms` once, for reuse across this
    /// superfile's doc-id sub-ranges via
    /// [`Self::bm25_search_or_range_prebuilt`].
    pub(crate) async fn bm25_or_cursor_set(
        &self,
        column: &str,
        terms: &[&str],
        idf: fts_reader::QueryIdf<'_>,
        prefetched: Option<&fts_reader::FetchedTermMemo>,
        scoring: &ScoringView<'_>,
    ) -> Result<OrCursorSet, ReadError> {
        // Built through the same view the set is scored through, so its
        // stored bounds carry that view's scale.
        let fts = self.fts_scored(scoring)?;
        Ok(fts
            .build_or_cursor_set(column, terms, idf, prefetched)
            .await?)
    }

    /// Ranged multi-term OR against prebuilt cursors — see
    /// [`Self::bm25_search_or_range_pretokenized_with_floor`] for the
    /// range and floor contract. Hits are in blob ids, for
    /// [`Self::hits_to_rows_async`].
    pub(crate) fn bm25_search_or_range_prebuilt(
        &self,
        set: &OrCursorSet,
        k: usize,
        doc_id_start: u32,
        doc_id_end: u32,
        floor: f32,
        scoring: &ScoringView<'_>,
    ) -> Result<Vec<(FtsDocId, f32)>, ReadError> {
        let fts = self.fts_scored(scoring)?;
        Ok(fts.search_or_range_prebuilt_in_blob_ids(set, k, doc_id_start, doc_id_end, floor)?)
    }

    /// Multi-column BM25 search with per-column weights ("most
    /// fields" semantics: per-column scores summed by weight).
    pub async fn bm25_search_multi(
        &self,
        columns: &[(&str, f32)],
        query: &str,
        k: usize,
        mode: BoolMode,
    ) -> Result<Vec<(RowId, f32)>, ReadError> {
        let fts = self
            .fts()
            .ok_or_else(|| ReadError::MissingKv(kv::FTS_OFFSET))?;
        Ok(fts.search_multi(columns, query, k, mode).await?)
    }

    /// Single-column vector kNN against a named vector index.
    ///
    /// `options` controls the recall-vs-latency tradeoff;
    /// [`VectorSearchOptions::new()`] (or `..Default::default()`)
    /// picks defaults that recover ≥0.9 recall@10 on typical IVF
    /// setups.
    ///
    /// Async — consistent with [`Self::bm25_search`]: the reader's
    /// search surfaces are `async` so the supertable fan-out can drive
    /// every superfile concurrently on the shared query runtime. The
    /// public `Supertable` API remains strictly sync; it wraps these
    /// kernels in `block_on_query`. Per-range byte access
    /// routes through
    /// [`crate::superfile::lazy_source::Source::range_async`] /
    /// `get_ranges_parallel_async`, which resolve zero-copy on the sync
    /// fast path for `Source::InMemory` and warm-cache `Source::Lazy`
    /// (`BytesLazyByteSource`, mmap-backed) via `try_get_range_sync`;
    /// only a cold `Source::Lazy` miss actually `await`s an
    /// object-store GET. The CPU steps (centroid + 1-bit code scoring,
    /// rerank) parallelize on the global rayon pool.
    pub async fn vector_hits_async(
        &self,
        column: &str,
        query: &[f32],
        k: usize,
        options: VectorSearchOptions,
    ) -> Result<Vec<(u32, f32)>, ReadError> {
        Ok(self
            .vector_hits_filtered_async(column, query, k, options, None, None, None, None)
            .await?
            .0)
    }

    /// As [`Self::vector_hits_async`], but restricts the kNN ranking to
    /// the `local_doc_id`s in `allow` (a per-superfile predicate
    /// allow-set). The allow-set is applied *inside* the coarse 1-bit
    /// shortlist, so the returned top-k is the true k-nearest among
    /// matching rows — pushdown, not post-filter, with no underflow.
    /// `allow == None` is identical to [`Self::vector_hits_async`].
    /// Returns the hits plus the probe's work tallies for the per-query
    /// work stats.
    pub async fn vector_hits_filtered_async(
        &self,
        column: &str,
        query: &[f32],
        k: usize,
        options: VectorSearchOptions,
        allow: Option<Arc<RoaringBitmap>>,
        deny: Option<Arc<RoaringBitmap>>,
        pool: Option<Arc<ThreadPool>>,
        budget: Option<Arc<ConnectionMemoryBudget>>,
    ) -> Result<(Vec<(u32, f32)>, ProbeTally), ReadError> {
        let filtered = allow.is_some();
        let (nprobe, rerank_mult) = options.resolve(filtered);
        let v = self
            .vec()
            .ok_or_else(|| ReadError::MissingKv(kv::VEC_OFFSET))?;
        let rerank_mult = v.public_rerank_mult(column, rerank_mult);
        Ok(v.search_async(
            column,
            query,
            k,
            nprobe,
            rerank_mult,
            allow,
            deny,
            pool,
            budget,
        )
        .await?)
    }

    /// As [`Self::vector_search`], but probes an **externally chosen**
    /// set of IVF cluster ids — selected globally across superfiles from
    /// the manifest's per-cluster centroids — instead of this superfile's
    /// own `nprobe` centroid scoring. `rerank_mult` is still derived from
    /// `options`; `options.nprobe` is unused on this path.
    pub async fn vector_search_clusters(
        &self,
        column: &str,
        query: &[f32],
        k: usize,
        clusters: &[u32],
        options: VectorSearchOptions,
    ) -> Result<Vec<(u32, f32)>, ReadError> {
        Ok(self
            .vector_search_clusters_filtered(
                column, query, k, clusters, options, None, None, None, None,
            )
            .await?
            .0)
    }

    /// As [`Self::vector_search_clusters`], but restricts the kNN
    /// ranking to the `local_doc_id`s in `allow` (a per-superfile
    /// predicate allow-set), applied inside the coarse shortlist.
    /// `allow == None` is identical to [`Self::vector_search_clusters`].
    /// Returns the hits plus the probe's work tallies for the per-query
    /// work stats.
    pub async fn vector_search_clusters_filtered(
        &self,
        column: &str,
        query: &[f32],
        k: usize,
        clusters: &[u32],
        options: VectorSearchOptions,
        allow: Option<Arc<RoaringBitmap>>,
        deny: Option<Arc<RoaringBitmap>>,
        pool: Option<Arc<ThreadPool>>,
        budget: Option<Arc<ConnectionMemoryBudget>>,
    ) -> Result<(Vec<(u32, f32)>, ProbeTally), ReadError> {
        let filtered = allow.is_some();
        let (_, rerank_mult) = options.resolve(filtered);
        let v = self
            .vec()
            .ok_or_else(|| ReadError::MissingKv(kv::VEC_OFFSET))?;
        let rerank_mult = v.public_rerank_mult(column, rerank_mult);
        Ok(v.search_clusters_async(
            column,
            query,
            k,
            clusters,
            rerank_mult,
            allow,
            deny,
            pool,
            budget,
        )
        .await?)
    }

    /// Deferred-rerank sibling of [`Self::vector_search_clusters_filtered`]
    /// for the supertable's global-shortlist width sweeps: warm cells
    /// return 1-bit estimate survivors (scanned at the undivided
    /// `k × rerank_mult`), cold cells rerank immediately under
    /// `cold_rerank_mult`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) async fn vector_scan_clusters_filtered(
        &self,
        column: &str,
        query: &[f32],
        k: usize,
        clusters: &[u32],
        options: VectorSearchOptions,
        cold_rerank_mult: usize,
        allow: Option<Arc<RoaringBitmap>>,
        deny: Option<Arc<RoaringBitmap>>,
        pool: Option<Arc<ThreadPool>>,
        budget: Option<Arc<ConnectionMemoryBudget>>,
    ) -> Result<ScanOutcome, ReadError> {
        let filtered = allow.is_some();
        let (_, rerank_mult) = options.resolve(filtered);
        let v = self
            .vec()
            .ok_or_else(|| ReadError::MissingKv(kv::VEC_OFFSET))?;
        let rerank_mult = v.public_rerank_mult(column, rerank_mult);
        Ok(v.search_clusters_scan_async(
            column,
            query,
            k,
            clusters,
            None,
            rerank_mult,
            cold_rerank_mult,
            false,
            allow,
            deny,
            pool,
            budget,
        )
        .await?)
    }

    /// Rerank this superfile's share of the globally selected shortlist —
    /// phase C of the deferred-rerank width sweep. Returns the hits plus
    /// the rerank kernel's bracketed on-CPU ns. Cold reads reserve from
    /// `budget` when one is given.
    pub(crate) async fn vector_rerank_selected(
        &self,
        column: &str,
        query: &[f32],
        k: usize,
        selected: Vec<ScanCandidate>,
        pool: Option<Arc<ThreadPool>>,
        budget: Option<Arc<ConnectionMemoryBudget>>,
    ) -> Result<(Vec<(u32, f32)>, u64), ReadError> {
        let v = self
            .vec()
            .ok_or_else(|| ReadError::MissingKv(kv::VEC_OFFSET))?;
        Ok(
            v.rerank_selected_async(column, query, k, selected, pool, budget)
                .await?,
        )
    }
}

/// Tuning knobs for vector search (`Supertable::vector_search`).
///
/// Each field is an optional override. `None` means “use the engine default”,
/// which depends on whether the query is filtered:
///
/// - unfiltered: `nprobe=6`, `rerank_mult=256` (the supertable user-table
///   path widens its own coarse default independently — see
///   `USER_COARSE_CELLS` in the supertable query layer)
/// - filtered (`filter: Some(...)` or an internal allow-set): `nprobe=8`, `rerank_mult=256`
///
/// Set a field with [`Self::with_nprobe`] / [`Self::with_rerank_mult`].
#[derive(Debug, Clone, Copy, Default)]
pub struct VectorSearchOptions {
    /// IVF probe override. `None` → engine default for the query path.
    pub nprobe: Option<usize>,
    rerank_mult: Option<usize>,
    /// `hnsw_ivf` serve-time beam override. `None` → the stamped k→ef curve
    /// (or the `vector.hnsw_ef_search` config), exactly as today; `Some(ef)`
    /// with `ef > 0` walks this query at that fixed beam. A test-and-bench
    /// instrument (recall/latency sweeps of an already-built graph); ignored
    /// under any non-graph serving path.
    ef: Option<usize>,
}

impl VectorSearchOptions {
    /// Unfiltered default `nprobe` (used when [`Self::nprobe`] is `None`).
    pub const DEFAULT_NPROBE: usize = 6;

    /// Default `rerank_mult` for both paths (used when unset).
    pub const RERANK_MULT: usize = 256;

    /// Filtered default `nprobe` (internal; applied when the query carries a filter).
    pub(crate) const FILTERED_DEFAULT_NPROBE: usize = 8;

    /// Default options — engine-default `nprobe` and rerank multiplier.
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the number of IVF partitions to probe. Higher improves recall at
    /// the cost of more work.
    pub fn with_nprobe(mut self, n: usize) -> Self {
        self.nprobe = Some(n);
        self
    }

    /// Set the over-fetch multiplier for the exact-rerank stage. Higher
    /// improves recall at the cost of more work.
    pub fn with_rerank_mult(mut self, n: usize) -> Self {
        self.rerank_mult = Some(n.max(1));
        self
    }

    /// The configured rerank multiplier, if one was set.
    pub fn rerank_mult(&self) -> Option<usize> {
        self.rerank_mult
    }

    /// Set the `hnsw_ivf` serve-time beam (`ef`) for this query. Higher improves
    /// recall at the cost of more work; overrides the stamped k→ef curve for an
    /// already-built graph without a rebuild.
    pub fn with_ef(mut self, ef: usize) -> Self {
        self.ef = Some(ef);
        self
    }

    /// The configured serve-time `ef` beam, if one was set.
    pub(crate) fn ef(&self) -> Option<usize> {
        self.ef
    }

    /// Resolve `(nprobe, rerank_mult)` for this query path.
    pub(crate) fn resolve(&self, filtered: bool) -> (usize, usize) {
        let nprobe = self.nprobe.unwrap_or(if filtered {
            Self::FILTERED_DEFAULT_NPROBE
        } else {
            Self::DEFAULT_NPROBE
        });
        let rerank_mult = self.rerank_mult.unwrap_or(Self::RERANK_MULT);
        (nprobe, rerank_mult)
    }
}

/// The stable-id sidecar's location from the footer key-values, `None` on a
/// superfile written before the sidecar existed. Partial keys, or a range
/// past `file_len`, are malformed.
fn id_sidecar_location(
    kv_map: &footer::KvMap,
    file_len: u64,
) -> Result<Option<IdSidecarLocation>, ReadError> {
    if !all_present(kv_map, kv::IDS_KEYS) {
        if any_present(kv_map, kv::IDS_KEYS) {
            return Err(ReadError::MalformedKv(
                "partial inf.ids.* keys present".into(),
            ));
        }
        return Ok(None);
    }
    let offset = parse_u64(kv_map, kv::IDS_OFFSET)?;
    let len = parse_u64(kv_map, kv::IDS_LENGTH)?;
    if offset.checked_add(len).is_none_or(|end| end > file_len) {
        return Err(ReadError::MalformedKv(
            "stable-id sidecar range out of bounds".into(),
        ));
    }
    let packed = kv_map.get(kv::IDS_LAYOUT).map(String::as_str) == Some(kv::IDS_LAYOUT_PACKED);
    Ok(Some(IdSidecarLocation {
        offset,
        len,
        packed,
    }))
}

/// The range index region's location from the footer key-values, `None` on
/// a superfile that carries none. Partial keys, a region past `file_len`, or
/// a directory longer than its region are malformed.
fn range_region_location(
    kv_map: &footer::KvMap,
    file_len: u64,
) -> Result<Option<RangeRegionLocation>, ReadError> {
    if !all_present(kv_map, kv::RANGE_KEYS) {
        if any_present(kv_map, kv::RANGE_KEYS) {
            return Err(ReadError::MalformedKv(
                "partial inf.range.* keys present".into(),
            ));
        }
        return Ok(None);
    }
    let offset = parse_u64(kv_map, kv::RANGE_OFFSET)?;
    let len = parse_u64(kv_map, kv::RANGE_LENGTH)?;
    let directory_len = parse_u64(kv_map, kv::RANGE_DIRECTORY_LENGTH)?;
    if offset.checked_add(len).is_none_or(|end| end > file_len) || directory_len > len {
        return Err(ReadError::MalformedKv(
            "range index region out of bounds".into(),
        ));
    }
    Ok(Some(RangeRegionLocation {
        offset,
        len,
        directory_len,
    }))
}

/// What a superfile's path dictionary says of a JSON field's words
/// ([`SuperfileReader::json_field_words`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum FieldWords {
    /// The rows whose text at the field has a word, and their words.
    Counted(json_paths::TextCounts),
    /// The superfile keeps no dictionary for the column.
    NoDictionary,
    /// The dictionary is of another region version, which does not count a
    /// field's words.
    OtherVersion(u32),
}

/// What a superfile's JSON path dictionary records of one path of a
/// column: the rows holding it, by the type of their value there, and the
/// bounds of the values the JSON functions read there.
#[cfg(any(test, feature = "test-helpers"))]
#[derive(Debug, Clone, PartialEq)]
pub struct PathSummary {
    /// The path, as the path index encodes it.
    pub path: String,
    /// Rows holding the path.
    pub rows: u64,
    /// Rows whose text at the path has a word, and their words.
    pub text_rows: u64,
    pub text_words: u64,
    /// Rows whose value at the path is an integer that fits `i64`, any
    /// other number, a boolean, a string, or an array. An object or a null
    /// is not counted.
    pub integers: u64,
    pub floats: u64,
    pub bools: u64,
    pub strings: u64,
    pub arrays: u64,
    /// The least and greatest `json_get_int` value (which reads a string
    /// that spells an integer, too).
    pub int_bounds: Option<(i64, i64)>,
    /// The least and greatest `json_get_float` value.
    pub float_bounds: Option<(f64, f64)>,
    /// The least and greatest `json_get_str` value, each `None` where the
    /// dictionary keeps only a bound cut short.
    pub str_bounds: Option<(Option<String>, Option<String>)>,
}

#[cfg(any(test, feature = "test-helpers"))]
impl PathSummary {
    pub(crate) fn of(entry: json_paths::PathEntry) -> Self {
        Self {
            rows: entry.rows_present,
            text_rows: entry.text.rows,
            text_words: entry.text.words,
            integers: entry.types.integers,
            floats: entry.types.floats,
            bools: entry.types.bools,
            strings: entry.types.strings,
            arrays: entry.types.arrays,
            int_bounds: entry.int.bounds.map(|b| (b.min, b.max)),
            float_bounds: entry.float.bounds.map(|b| (b.min, b.max)),
            str_bounds: entry
                .str
                .bounds
                .map(|b| (b.min_exact.then_some(b.min), b.max_exact.then_some(b.max))),
            path: entry.path,
        }
    }
}

/// Where a superfile's typed JSON paths region lives, from the footer
/// key-values: its range in the file and the length of the directory at its
/// head. Checked against the file length when it was parsed
/// ([`paths_region_location`]).
#[derive(Debug, Clone, Copy)]
struct PathsRegionLocation {
    offset: u64,
    len: u64,
    directory_len: u64,
}

fn paths_region_location(
    kv_map: &footer::KvMap,
    file_len: u64,
) -> Result<Option<PathsRegionLocation>, ReadError> {
    if !all_present(kv_map, kv::PATHS_KEYS) {
        if any_present(kv_map, kv::PATHS_KEYS) {
            return Err(ReadError::MalformedKv(
                "partial inf.paths.* keys present".into(),
            ));
        }
        return Ok(None);
    }
    let offset = parse_u64(kv_map, kv::PATHS_OFFSET)?;
    let len = parse_u64(kv_map, kv::PATHS_LENGTH)?;
    let directory_len = parse_u64(kv_map, kv::PATHS_DIRECTORY_LENGTH)?;
    if offset.checked_add(len).is_none_or(|end| end > file_len) || directory_len > len {
        return Err(ReadError::MalformedKv(
            "typed JSON paths region out of bounds".into(),
        ));
    }
    Ok(Some(PathsRegionLocation {
        offset,
        len,
        directory_len,
    }))
}

fn all_present(map: &footer::KvMap, keys: &[&str]) -> bool {
    keys.iter().all(|k| map.contains_key(*k))
}

fn any_present(map: &footer::KvMap, keys: &[&str]) -> bool {
    keys.iter().any(|k| map.contains_key(*k))
}

fn parse_u64(map: &footer::KvMap, key: &'static str) -> Result<u64, ReadError> {
    map.get(key)
        .ok_or(ReadError::MissingKv(key))?
        .parse()
        .map_err(|_| ReadError::MalformedKv(format!("{key} not a u64")))
}

fn slice_or_err(
    bytes: &Bytes,
    off: u64,
    len: u64,
    section: &'static str,
) -> Result<Bytes, ReadError> {
    let off = off as usize;
    let len = len as usize;
    if off.saturating_add(len) > bytes.len() {
        return Err(ReadError::MalformedKv(format!(
            "{section} blob offset+len out of range"
        )));
    }
    Ok(bytes.slice(off..off + len))
}

// Re-export for convenience: callers want `BoolMode` without diving
// into the FTS submodule.
pub use crate::superfile::fts::reader::BoolMode as FtsBoolMode;

/// Reader options that decode the `views` columns of a file whose Arrow
/// schema is `file` as `Utf8View` / `BinaryView` when they hold strings or
/// binaries, and every other column as `file` types it. A view of a
/// dictionary-encoded column points into the dictionary rather than copying
/// each value out, and a scan that works on views would otherwise copy every
/// value a second time to make them.
pub(crate) fn view_read_options(file: &Schema, views: &[&str]) -> ArrowReaderOptions {
    let fields: Vec<Field> = file
        .fields()
        .iter()
        .map(|field| {
            let view = match field.data_type() {
                DataType::Utf8 | DataType::LargeUtf8 => Some(DataType::Utf8View),
                DataType::Binary | DataType::LargeBinary => Some(DataType::BinaryView),
                _ => None,
            };
            match view {
                Some(view) if views.contains(&field.name().as_str()) => {
                    field.as_ref().clone().with_data_type(view)
                }
                _ => field.as_ref().clone(),
            }
        })
        .collect();
    ArrowReaderOptions::new().with_schema(Arc::new(
        Schema::new(fields).with_metadata(file.metadata().clone()),
    ))
}

/// `builder` set to read the `projection` columns of every row of row group
/// `row_group` as one batch, and that row group's row count. Shared by
/// [`SuperfileReader::read_row_group`] (resident bytes) and the supertable's
/// read of a lazily opened superfile's row group.
pub(crate) fn whole_row_group<T>(
    builder: ArrowReaderBuilder<T>,
    row_group: usize,
    projection: &[&str],
) -> Result<(ArrowReaderBuilder<T>, usize), ReadError> {
    let meta = builder
        .metadata()
        .row_groups()
        .get(row_group)
        .ok_or_else(|| {
            ReadError::Columnar(format!(
                "row group {row_group} of a file with {}",
                builder.metadata().num_row_groups()
            ))
        })?;
    let rows = usize::try_from(meta.num_rows()).map_err(|_| {
        ReadError::Columnar(format!("row group {row_group} has a negative row count"))
    })?;
    let mut col_indices = Vec::with_capacity(projection.len());
    for &name in projection {
        let idx = builder
            .schema()
            .index_of(name)
            .map_err(|_| ReadError::UnknownColumn(name.to_string()))?;
        col_indices.push(idx);
    }
    let mask = ProjectionMask::roots(builder.parquet_schema(), col_indices);
    let builder = builder
        .with_projection(mask)
        .with_row_groups(vec![row_group])
        .with_batch_size(rows.max(1));
    Ok((builder, rows))
}

/// The batches a [`whole_row_group`] read decoded, as one batch of `rows`
/// rows with the `projection` columns in that order (the reader returns
/// them in file order). The read is set to one batch, so this joins
/// nothing unless the decoder split it.
pub(crate) fn in_projection_order(
    read_schema: &SchemaRef,
    batches: Vec<RecordBatch>,
    projection: &[&str],
    rows: usize,
) -> Result<RecordBatch, ReadError> {
    let mut fields: Vec<Field> = Vec::with_capacity(projection.len());
    let mut columns: Vec<ArrayRef> = Vec::with_capacity(projection.len());
    if !projection.is_empty() {
        let whole = match <[RecordBatch; 1]>::try_from(batches) {
            Ok([batch]) => batch,
            Err(batches) => concat_batches(read_schema, &batches)
                .map_err(|e| ReadError::Columnar(e.to_string()))?,
        };
        for &name in projection {
            let idx = whole
                .schema()
                .index_of(name)
                .map_err(|_| ReadError::UnknownColumn(name.to_string()))?;
            fields.push(whole.schema().field(idx).clone());
            columns.push(Arc::clone(whole.column(idx)));
        }
    }
    RecordBatch::try_new_with_options(
        Arc::new(Schema::new(fields)),
        columns,
        &RecordBatchOptions::new().with_row_count(Some(rows)),
    )
    .map_err(|e| ReadError::Columnar(e.to_string()))
}

/// Sorted, deduplicated copy of `ids` plus the parquet [`RowSelection`]
/// selecting exactly those rows, as strictly monotonic alternating
/// skip/select runs. Decodes only the rows the ids land on — for k=10
/// hits over a 100k-doc body, ~10 page-fragments instead of the whole
/// column (with page indexes present parquet skips whole pages).
///
/// Shared by [`SuperfileReader::take_by_local_doc_ids`] (sync decode
/// over resident bytes) and the supertable's cold object-store row
/// resolution — the row-selection contract is identical even though
/// the I/O models differ. Pair with [`rank_back_indices`] to restore
/// the caller's order afterwards.
pub(crate) fn row_selection_for_ids(ids: &[u32]) -> (Vec<u32>, RowSelection) {
    let mut sorted: Vec<u32> = ids.to_vec();
    sorted.sort_unstable();
    sorted.dedup();
    let mut selectors: Vec<RowSelector> = Vec::with_capacity(sorted.len() * 2 + 1);
    let mut cursor: u32 = 0;
    for &id in &sorted {
        if id > cursor {
            selectors.push(RowSelector::skip((id - cursor) as usize));
        }
        selectors.push(RowSelector::select(1));
        cursor = id + 1;
    }
    (sorted, RowSelection::from(selectors))
}

/// The rows at `ids` (row numbers in the file, in the caller's order,
/// repeats honored) of `batches`, which hold the file's rows whole and in
/// order, as one batch of `schema`. Each column is gathered straight from
/// the decoded batches, so no copy of the whole column is made on the way.
fn gather_rows(
    schema: &SchemaRef,
    batches: &[RecordBatch],
    ids: &[u32],
) -> Result<RecordBatch, ReadError> {
    // Each batch's first row, to find the batch an id falls in.
    let mut starts = Vec::with_capacity(batches.len());
    let mut rows = 0usize;
    for batch in batches {
        starts.push(rows);
        rows += batch.num_rows();
    }
    let at = ids
        .iter()
        .map(|&id| {
            let row = id as usize;
            if row >= rows {
                return Err(ReadError::DocIdOutOfRange {
                    doc_id: id,
                    n_docs: rows as u64,
                });
            }
            // `starts[0]` is 0, so some batch starts at or before `row`.
            let batch = starts.partition_point(|&start| start <= row) - 1;
            Ok((batch, row - starts[batch]))
        })
        .collect::<Result<Vec<_>, _>>()?;
    interleave_rows(schema, batches, &at).map_err(|e| ReadError::Columnar(e.to_string()))
}

/// One batch of `schema` holding the rows `at` names, in its order: each
/// entry is a batch of `batches` and a row of that batch. Only the batches
/// `at` names are handed to the interleave, so a short run of rows drawn
/// from a few of many batches costs in proportion to those few.
pub(crate) fn interleave_rows(
    schema: &SchemaRef,
    batches: &[RecordBatch],
    at: &[(usize, usize)],
) -> Result<RecordBatch, ArrowError> {
    // Each named batch's slot among the ones handed over, in first-use order.
    let mut slot = vec![usize::MAX; batches.len()];
    let mut used = Vec::new();
    let at: Vec<(usize, usize)> = at
        .iter()
        .map(|&(batch, row)| {
            if slot[batch] == usize::MAX {
                slot[batch] = used.len();
                used.push(batch);
            }
            (slot[batch], row)
        })
        .collect();
    let columns = (0..schema.fields().len())
        .map(|column| {
            let arrays: Vec<&dyn Array> = used
                .iter()
                .map(|&batch| batches[batch].column(column).as_ref())
                .collect();
            interleave(&arrays, &at)
        })
        .collect::<Result<Vec<_>, _>>()?;
    RecordBatch::try_new_with_options(
        Arc::clone(schema),
        columns,
        &RecordBatchOptions::new().with_row_count(Some(at.len())),
    )
}

/// Rank-back `take` indices restoring the caller's id order (duplicates
/// honored) over rows selected via [`row_selection_for_ids`]: for each
/// requested id, its row position in `sorted` is its row position in
/// the selected batch. Cheap — typical k is 10..1000.
pub(crate) fn rank_back_indices(ids: &[u32], sorted: &[u32]) -> UInt32Array {
    let mut builder = UInt32Array::builder(ids.len());
    for &id in ids {
        let row = sorted
            .binary_search(&id)
            .expect("requested id present in the sorted selection");
        builder.append_value(row as u32);
    }
    builder.finish()
}

/// Whole-file byte attribution; see [`SuperfileReader::size_breakdown`].
#[derive(Debug, Clone, PartialEq)]
pub struct SuperfileSizeBreakdown {
    pub total_bytes: u64,
    pub n_docs: u64,
    pub row_groups: u64,
    /// Compressed bytes of every Parquet column chunk, and per column.
    pub row_group_bytes: u64,
    pub columns: Vec<(String, u64)>,
    pub id_sidecar_bytes: u64,
    pub vec_bytes: u64,
    pub fts_bytes: u64,
    pub fts: Option<fts_reader::FtsSizeBreakdown>,
}

impl SuperfileSizeBreakdown {
    /// Bytes not covered by any region above: the Parquet footer, page
    /// indexes and region trailers.
    pub fn other_bytes(&self) -> u64 {
        self.total_bytes.saturating_sub(
            self.row_group_bytes + self.id_sidecar_bytes + self.vec_bytes + self.fts_bytes,
        )
    }
}

/// Bytes per mebibyte, for the report.
const SIZE_REPORT_BYTES_PER_MIB: f64 = 1024.0 * 1024.0;

impl fmt::Display for SuperfileSizeBreakdown {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mib = |b: u64| b as f64 / SIZE_REPORT_BYTES_PER_MIB;
        writeln!(
            f,
            "superfile: {} docs, {} B ({:.2} MiB)",
            self.n_docs,
            self.total_bytes,
            mib(self.total_bytes)
        )?;
        writeln!(
            f,
            "  parquet row groups ({})  {:>12} B  {:>9.2} MiB",
            self.row_groups,
            self.row_group_bytes,
            mib(self.row_group_bytes)
        )?;
        for (name, b) in &self.columns {
            writeln!(
                f,
                "    column {:<18} {:>12} B  {:>9.2} MiB",
                name,
                b,
                mib(*b)
            )?;
        }
        writeln!(
            f,
            "  id sidecar              {:>12} B  {:>9.2} MiB",
            self.id_sidecar_bytes,
            mib(self.id_sidecar_bytes)
        )?;
        writeln!(
            f,
            "  vector index            {:>12} B  {:>9.2} MiB",
            self.vec_bytes,
            mib(self.vec_bytes)
        )?;
        writeln!(
            f,
            "  fts blob                {:>12} B  {:>9.2} MiB",
            self.fts_bytes,
            mib(self.fts_bytes)
        )?;
        writeln!(
            f,
            "  footer + trailers       {:>12} B  {:>9.2} MiB",
            self.other_bytes(),
            mib(self.other_bytes())
        )?;
        if let Some(fts) = &self.fts {
            write!(f, "{fts}")?;
        }
        Ok(())
    }
}

/// The label a file's blob gives the column `id` (`name` in the table now),
/// or `None` when the file holds none of it.
/// - A label with the id is the column, under its old name after a rename.
/// - Labels that carry ids, none of them `id`, mean the file was written
///   before the column was added, while it was dropped, or holds a dropped
///   column of the same name: `None`.
/// - Labels without ids (a file written before ids) keep `name`.
fn file_label<'a>(
    labels: impl Iterator<Item = (&'a str, Option<FieldId>)>,
    id: Option<FieldId>,
    name: &'a str,
) -> Option<&'a str> {
    let Some(id) = id else {
        return Some(name);
    };
    let mut records_ids = false;
    for (label, field_id) in labels {
        if field_id == Some(id) {
            return Some(label);
        }
        records_ids |= field_id.is_some();
    }
    (!records_ids).then_some(name)
}

/// An FTS read error surfaced by the size report is a read error of the
/// file it was read from; any other FTS error stays typed under it.
fn fts_reader_error_to_read(e: FtsError) -> ReadError {
    match e {
        FtsError::Read(r) => r,
        other => ReadError::Fts(Box::new(other)),
    }
}

/// Heap bytes an Arrow schema holds: its fields (names, types, field
/// metadata) and its own key-value metadata.
fn schema_heap_bytes(schema: &Schema) -> usize {
    size_of::<Schema>()
        + schema.fields().size()
        + schema
            .metadata()
            .iter()
            .map(|(k, v)| size_of::<(String, String)>() + k.capacity() + v.capacity())
            .sum::<usize>()
}

#[cfg(test)]
mod tests {
    use std::{
        collections::HashSet,
        sync::atomic::{AtomicUsize, Ordering},
        thread,
    };

    use arrow::compute::cast;
    use arrow_array::{Decimal128Array, Int64Array, LargeStringArray, RecordBatch};
    use arrow_schema::{DataType, Field};
    use async_trait::async_trait;
    use tokio::{join, task::yield_now};
    use tracing::Level;

    use super::*;
    use crate::{
        superfile::{
            builder::{BuilderOptions, FtsConfig, SuperfileBuilder},
            format::footer::with_forged_footer_kv,
            ids,
            lazy_source::PrefetchedSource,
            vector::distance::normalize,
        },
        supertable::query::{
            df_object_store::EXACT_MERGE_GAP_BYTES, exec::common::take_rows_byte_source,
            read_ahead::fixture::Superfile,
        },
        test_helpers::{capture_logs, decimal128_ids, default_vector_config},
    };

    /// A file's label for a column follows its id, not its name.
    /// - A rename keeps the id, so the old label is found.
    /// - Labels with ids but not this one: the file holds none of it, even
    ///   under a same-named dropped column.
    /// - Labels without ids, no labels, or a caller without an id keep the
    ///   name.
    ///
    /// So only a file that records ids can say it lacks the column.
    #[test]
    fn a_file_label_follows_the_column_id() {
        let (old, new) = (Some(FieldId(1)), Some(FieldId(2)));
        let label = |labels: &[(&'static str, Option<FieldId>)], id| {
            file_label(labels.iter().copied(), id, "title")
        };
        assert_eq!(label(&[("headline", new)], new), Some("headline"));
        assert_eq!(label(&[("title", old)], new), None);
        assert_eq!(label(&[("body", old)], new), None);
        assert_eq!(label(&[("title", None)], new), Some("title"));
        assert_eq!(label(&[("title", old)], None), Some("title"));
        assert_eq!(label(&[], new), Some("title"));
    }

    fn schema_with_text() -> Arc<Schema> {
        Arc::new(Schema::new(vec![
            Field::new("doc_id", DataType::Decimal128(38, 0), false),
            Field::new("title", DataType::LargeUtf8, false),
        ]))
    }

    fn build_simple_fts_only_superfile() -> Bytes {
        let schema = schema_with_text();
        let opts = BuilderOptions::new(
            schema.clone(),
            "doc_id",
            vec![FtsConfig::new("title")],
            vec![],
        );
        let mut b = SuperfileBuilder::new(opts).expect("new SuperfileBuilder");
        let ids = decimal128_ids(vec![10u64, 11, 12, 13]);
        let title = LargeStringArray::from(vec![
            "rust async runtime",
            "python data pipeline",
            "rust embedded system",
            "javascript web frontend",
        ]);
        let batch = RecordBatch::try_new(schema, vec![Arc::new(ids), Arc::new(title)])
            .expect("build RecordBatch");
        b.add_batch(&batch, &[]).expect("add_batch");
        Bytes::from(b.finish().expect("finish builder"))
    }

    #[test]
    fn open_reports_n_docs_and_id_column() {
        let bytes = build_simple_fts_only_superfile();
        let r = SuperfileReader::open(bytes).expect("open superfile");
        assert_eq!(r.n_docs(), 4);
        assert_eq!(r.id_column(), "doc_id");
    }

    #[test]
    fn open_exposes_arrow_schema() {
        let bytes = build_simple_fts_only_superfile();
        let r = SuperfileReader::open(bytes).expect("open superfile");
        let s = r.schema();
        assert_eq!(s.fields().len(), 2);
        assert_eq!(s.field(0).name(), "doc_id");
        assert_eq!(s.field(1).name(), "title");
    }

    #[test]
    fn id_lookup_returns_only_matching_ids() {
        let bytes = build_simple_fts_only_superfile();
        let r = SuperfileReader::open(bytes).expect("open superfile");
        assert_eq!(r.id_lookup_many(&[10]).expect("lookup"), vec![(10, 0)]);
        assert_eq!(r.id_lookup_many(&[12]).expect("lookup"), vec![(12, 2)]);
        assert!(
            r.id_lookup_many(&[20]).expect("lookup").is_empty(),
            "an id the superfile does not hold resolves to nothing"
        );
    }

    #[test]
    fn id_lookup_many_resolves_present_targets_and_skips_absent() {
        let bytes = build_simple_fts_only_superfile();
        let r = SuperfileReader::open(bytes).expect("open superfile");
        // 9 and 20 bracket the stored range (10..=13) on both sides;
        // 11 and 13 are present. One scan, three requested.
        let hits = r
            .id_lookup_many(&[9, 11, 13, 20])
            .expect("should return result");
        assert_eq!(hits, vec![(11, 1), (13, 3)]);
    }

    /// Rows in the shuffled-id fixture. Comfortably past the parquet
    /// reader's 1024-row batch size, so the scan crosses several batches
    /// and its `row_offset` accumulation is exercised.
    const SHUFFLED_ID_ROWS: usize = 5_000;
    /// First `_id` in the shuffled fixture.
    const SHUFFLED_ID_BASE: i128 = 1_000;
    /// Stride of the fixture's id permutation. Coprime with
    /// [`SHUFFLED_ID_ROWS`], so `i -> i * STRIDE % ROWS` is a bijection
    /// and every id appears exactly once, in non-monotonic order.
    const SHUFFLED_ID_STRIDE: usize = 37;

    /// A superfile whose `_id` column is deliberately *not* sorted, so the
    /// scan can't accidentally depend on column order (merged and rewritten
    /// superfiles don't guarantee it). Returns the bytes alongside the ids
    /// in row order, which is the oracle's ground truth.
    fn build_shuffled_id_superfile() -> (Bytes, Vec<i128>) {
        let opts = BuilderOptions::new(schema_with_text(), "doc_id", vec![], vec![]);
        build_shuffled_id_superfile_with(opts)
    }

    /// [`build_shuffled_id_superfile`] in row groups of `rows` rows.
    fn build_shuffled_id_superfile_in_row_groups(rows: usize) -> (Bytes, Vec<i128>) {
        let opts = BuilderOptions::new(schema_with_text(), "doc_id", vec![], vec![]);
        build_shuffled_id_superfile_with(BuilderOptions {
            row_group_size: rows,
            ..opts
        })
    }

    fn build_shuffled_id_superfile_with(opts: BuilderOptions) -> (Bytes, Vec<i128>) {
        let ids: Vec<i128> = (0..SHUFFLED_ID_ROWS)
            .map(|i| SHUFFLED_ID_BASE + (i * SHUFFLED_ID_STRIDE % SHUFFLED_ID_ROWS) as i128)
            .collect();
        (build_superfile_with_ids(opts, &ids), ids)
    }

    /// A superfile of `ids` in row order, each row titled after its id.
    fn build_superfile_with_ids(opts: BuilderOptions, ids: &[i128]) -> Bytes {
        let schema = schema_with_text();
        let mut b = SuperfileBuilder::new(opts).expect("new SuperfileBuilder");
        let id_arr = Decimal128Array::from_iter_values(ids.iter().copied())
            .with_precision_and_scale(38, 0)
            .expect("Decimal128(38,0)");
        let titles: Vec<String> = ids.iter().map(|id| format!("row {id}")).collect();
        let title = LargeStringArray::from(titles.iter().map(|t| t.as_str()).collect::<Vec<_>>());
        let batch = RecordBatch::try_new(schema, vec![Arc::new(id_arr), Arc::new(title)])
            .expect("build RecordBatch");
        b.add_batch(&batch, &[]).expect("add_batch");
        Bytes::from(b.finish().expect("finish builder"))
    }

    /// Independent oracle: the first row offset at which each target
    /// appears, computed by a naive linear scan of the known id order.
    /// Deliberately shares no code with `id_lookup_many` — the point is to
    /// disagree with it if the batched scan is wrong.
    fn id_lookup_oracle(ids: &[i128], sorted_targets: &[i128]) -> Vec<(i128, u32)> {
        sorted_targets
            .iter()
            .filter_map(|&target| {
                ids.iter()
                    .position(|&id| id == target)
                    .map(|row| (target, row as u32))
            })
            .collect()
    }

    /// The batched scan agrees with a brute-force scan over a multi-batch,
    /// non-monotonic id column, for a mix of present and absent targets.
    #[test]
    fn id_lookup_many_matches_a_brute_force_scan() {
        let (bytes, ids) = build_shuffled_id_superfile();
        let r = SuperfileReader::open(bytes).expect("open superfile");

        // Present ids spread across the whole column, interleaved with ids
        // inside the stored range that were never written and ids outside
        // it on both sides.
        let mut targets: Vec<i128> = (0..SHUFFLED_ID_ROWS)
            .step_by(311)
            .map(|i| SHUFFLED_ID_BASE + i as i128)
            .collect();
        targets.push(SHUFFLED_ID_BASE - 1);
        targets.push(SHUFFLED_ID_BASE + SHUFFLED_ID_ROWS as i128);
        targets.sort_unstable();
        targets.dedup();

        assert_eq!(
            r.id_lookup_many(&targets).expect("batched lookup"),
            id_lookup_oracle(&ids, &targets),
            "batched scan disagreed with the brute-force scan"
        );
    }

    /// A repeated `_id` resolves to its *first* row, which is the
    /// semantics the single-target scan had and which merged or rewritten
    /// superfiles can actually produce. Without this the "first occurrence
    /// wins" branch is unreachable from the unique-id fixtures.
    #[test]
    fn id_lookup_many_takes_the_first_occurrence_of_a_repeated_id() {
        let schema = schema_with_text();
        let opts = BuilderOptions::new(schema.clone(), "doc_id", vec![], vec![]);
        let mut b = SuperfileBuilder::new(opts).expect("new SuperfileBuilder");
        // Row 1 and row 3 carry the same `_id`.
        let ids = Decimal128Array::from_iter_values([70i128, 71, 72, 71, 73])
            .with_precision_and_scale(38, 0)
            .expect("Decimal128(38,0)");
        let title = LargeStringArray::from(vec!["a", "b", "c", "b again", "d"]);
        let batch = RecordBatch::try_new(schema, vec![Arc::new(ids), Arc::new(title)])
            .expect("build RecordBatch");
        b.add_batch(&batch, &[]).expect("add_batch");
        let r = SuperfileReader::open(Bytes::from(b.finish().expect("finish"))).expect("open");

        assert_eq!(
            r.id_lookup_many(&[71, 73]).expect("lookup"),
            vec![(71, 1), (73, 4)],
            "the duplicate resolves to row 1, not row 3"
        );
    }

    /// Every single-target lookup over the same fixture agrees with the
    /// oracle too, so a bug that only shows up at batch size one — or only
    /// past the early-exit — still gets caught.
    #[test]
    fn id_lookup_many_matches_the_oracle_one_target_at_a_time() {
        let (bytes, ids) = build_shuffled_id_superfile();
        let r = SuperfileReader::open(bytes).expect("open superfile");

        for i in (0..SHUFFLED_ID_ROWS).step_by(499) {
            let target = SHUFFLED_ID_BASE + i as i128;
            assert_eq!(
                r.id_lookup_many(&[target]).expect("single-target lookup"),
                id_lookup_oracle(&ids, &[target]),
                "target {target} disagreed with the brute-force scan"
            );
        }
    }

    #[test]
    fn id_lookup_many_on_empty_batch_is_empty() {
        let bytes = build_simple_fts_only_superfile();
        let r = SuperfileReader::open(bytes).expect("open superfile");
        assert!(
            r.id_lookup_many(&[]).expect("empty batch").is_empty(),
            "empty target batch resolves to no hits"
        );
    }

    #[test]
    fn open_reports_fts_columns_when_present() {
        let bytes = build_simple_fts_only_superfile();
        let r = SuperfileReader::open(bytes).expect("open superfile");
        let cols = r.fts_columns();
        assert_eq!(cols, vec!["title"]);
        assert!(r.vector_columns().is_empty());
        assert!(r.fts().is_some());
        assert!(r.vec().is_none());
    }

    #[test]
    fn take_by_local_doc_ids_resolves_id_and_scalar_columns() {
        // ids 10,11,12,13 / titles per row; local offsets index rows.
        let bytes = build_simple_fts_only_superfile();
        let r = SuperfileReader::open(bytes).expect("open superfile");
        // Offsets 2 then 0 — order preserved (ids 12 then 10).
        let batch = r
            .take_by_local_doc_ids(&[2, 0], &["doc_id", "title"])
            .expect("take");
        assert_eq!(batch.num_rows(), 2);
        assert_eq!(batch.num_columns(), 2);
        assert_eq!(batch.schema().field(0).name(), "doc_id");
        assert_eq!(batch.schema().field(1).name(), "title");
        let ids = batch
            .column(0)
            .as_any()
            .downcast_ref::<Decimal128Array>()
            .expect("decimal ids");
        assert_eq!(ids.value(0), 12_i128);
        assert_eq!(ids.value(1), 10_i128);
        let titles = batch
            .column(1)
            .as_any()
            .downcast_ref::<LargeStringArray>()
            .expect("titles");
        assert_eq!(titles.value(0), "rust embedded system");
        assert_eq!(titles.value(1), "rust async runtime");
    }

    #[test]
    fn take_by_local_doc_ids_respects_projection_order() {
        let bytes = build_simple_fts_only_superfile();
        let r = SuperfileReader::open(bytes).expect("open superfile");
        // Reverse of file order: title before doc_id.
        let batch = r
            .take_by_local_doc_ids(&[1], &["title", "doc_id"])
            .expect("take");
        assert_eq!(batch.schema().field(0).name(), "title");
        assert_eq!(batch.schema().field(1).name(), "doc_id");
        let titles = batch
            .column(0)
            .as_any()
            .downcast_ref::<LargeStringArray>()
            .expect("titles");
        assert_eq!(titles.value(0), "python data pipeline");
    }

    #[test]
    fn take_by_local_doc_ids_id_only_projection() {
        let bytes = build_simple_fts_only_superfile();
        let r = SuperfileReader::open(bytes).expect("open superfile");
        let batch = r
            .take_by_local_doc_ids(&[0, 1, 2, 3], &["doc_id"])
            .expect("take");
        assert_eq!(batch.num_columns(), 1);
        assert_eq!(batch.num_rows(), 4);
        let ids = batch
            .column(0)
            .as_any()
            .downcast_ref::<Decimal128Array>()
            .expect("decimal ids");
        assert_eq!(ids.value(0), 10_i128);
        assert_eq!(ids.value(3), 13_i128);
    }

    /// Every `_id` of a fully resident superfile, the read a drain makes to
    /// route a file's rows into the hidden vector index: it comes from the
    /// id sidecar, so ids from two writers, whose sidecar blocks pack wider
    /// than one 8-byte load holds, must come back as the file was built.
    #[test]
    fn take_by_local_doc_ids_returns_two_writer_ids_from_the_sidecar() {
        let ids = ids::two_writer_ids(3 * ids::BLOCK_DOCS);
        let opts = BuilderOptions::new(schema_with_text(), "doc_id", vec![], vec![]);
        let r = SuperfileReader::open(build_superfile_with_ids(opts, &ids)).expect("open");
        assert!(
            r.id_sidecar.is_some_and(|loc| loc.packed),
            "a packed sidecar"
        );
        let every: Vec<u32> = (0..ids.len() as u32).collect();
        let batch = r.take_by_local_doc_ids(&every, &["doc_id"]).expect("take");
        assert!(
            !r.id_sidecar_broken.load(Ordering::Relaxed),
            "the ids came from the sidecar, not the Parquet fallback"
        );
        let got = batch
            .column(0)
            .as_any()
            .downcast_ref::<Decimal128Array>()
            .expect("decimal ids");
        assert_eq!(got.values().to_vec(), ids);
    }

    /// A fresh build writes the stable-id sidecar, and resolving `_id`
    /// through it yields exactly what the Parquet id column would — over
    /// non-monotonic ids (so span arithmetic can't apply) with duplicates
    /// and out-of-order local ids.
    #[test]
    fn stable_id_sidecar_serves_id_and_matches_parquet_fallback() {
        let (bytes, ids) = build_shuffled_id_superfile();

        // The sidecar KVs are present and name the packed layout, which
        // never costs more than one raw i128 per row plus its headers.
        let kvs = footer::read_kv_metadata(&bytes).expect("kv metadata");
        let len: usize = kvs
            .get(kv::IDS_LENGTH)
            .expect("sidecar length present")
            .parse()
            .expect("length is a usize");
        assert_eq!(
            kvs.get(kv::IDS_LAYOUT).map(String::as_str),
            Some(kv::IDS_LAYOUT_PACKED)
        );
        assert!(len <= ids.len() * format::ID_SIDECAR_ENTRY_BYTES + 4096);

        let locals: Vec<u32> = vec![0, 4999, 1, 4999, 37, 100, 2500];
        let expected: Vec<i128> = locals.iter().map(|&l| ids[l as usize]).collect();

        let mut r = SuperfileReader::open(bytes).expect("open superfile");
        assert!(
            r.id_sidecar.is_some(),
            "eager open records the sidecar range"
        );

        let via_sidecar = r
            .take_by_local_doc_ids(&locals, &["doc_id"])
            .expect("take via sidecar");

        // Forcing the fallback (as a pre-sidecar or merged superfile would)
        // must produce byte-identical output.
        r.id_sidecar = None;
        let via_parquet = r
            .take_by_local_doc_ids(&locals, &["doc_id"])
            .expect("take via parquet");
        assert_eq!(via_sidecar, via_parquet, "sidecar and Parquet _id agree");

        let got = via_sidecar
            .column(0)
            .as_any()
            .downcast_ref::<Decimal128Array>()
            .expect("decimal ids");
        let got: Vec<i128> = (0..got.len()).map(|i| got.value(i)).collect();
        assert_eq!(got, expected, "resolved ids match the row-order oracle");
    }

    /// A lazily opened superfile resolves a few rows' `_id` from the packed
    /// sidecar's blocks alone — the directory and the blocks the rows fall
    /// in — and gets what the row-order oracle says; a damaged block is an
    /// error, and marks the sidecar broken so later reads go to Parquet.
    #[tokio::test]
    async fn stable_id_sidecar_blocks_serve_a_few_rows_of_a_lazy_reader() {
        let (bytes, ids) = build_shuffled_id_superfile();
        let locals: Vec<u32> = vec![0, 4999, 1, 4999, 37, 100, 2500];
        let expected: Vec<i128> = locals.iter().map(|&l| ids[l as usize]).collect();
        let lazy = lazy_shuffled_id_reader(bytes.clone()).await;
        let got = lazy
            .ids_from_sidecar_blocks(&locals, EXACT_MERGE_GAP_BYTES)
            .await
            .expect("read")
            .expect("a packed sidecar serves");
        let got = got
            .as_any()
            .downcast_ref::<Decimal128Array>()
            .expect("decimal ids");
        let got: Vec<i128> = (0..got.len()).map(|i| got.value(i)).collect();
        assert_eq!(got, expected, "ids from the blocks match the oracle");

        // With no gap only blocks that touch share a read; with the
        // production gap this small sidecar's blocks all share one. Either
        // way each block's ids come out of its own slice.
        let runs = |locals: &[u32]| {
            let mut b: Vec<usize> = locals
                .iter()
                .map(|&l| l as usize / ids::BLOCK_DOCS)
                .collect();
            b.sort_unstable();
            b.dedup();
            1 + b.windows(2).filter(|w| w[1] > w[0] + 1).count()
        };
        for (gap, one_read) in [(0, false), (EXACT_MERGE_GAP_BYTES, true)] {
            for locals in [vec![5u32, 1030], vec![5, 4100], vec![1030, 5, 4100, 2050]] {
                let source = Superfile::new(bytes.clone(), false);
                let src: Arc<dyn LazyByteSource> = Arc::clone(&source) as _;
                let lazy = SuperfileReader::open_lazy(src).await.expect("open_lazy");
                let expected: Vec<i128> = locals.iter().map(|&l| ids[l as usize]).collect();
                source.clear();
                let got = lazy
                    .ids_from_sidecar_blocks(&locals, gap)
                    .await
                    .expect("read")
                    .expect("a packed sidecar serves");
                let got = got
                    .as_any()
                    .downcast_ref::<Decimal128Array>()
                    .expect("decimal ids");
                let got: Vec<i128> = (0..got.len()).map(|i| got.value(i)).collect();
                assert_eq!(got, expected, "rows {locals:?}, gap {gap}");
                // One read for the directory, then the blocks'.
                let block_reads = source.reads().len() - 1;
                let want = if one_read { 1 } else { runs(&locals) };
                assert_eq!(block_reads, want, "rows {locals:?}, gap {gap}");
            }
        }

        // A directory that starts block 2 where block 0 starts is malformed,
        // not a panic.
        let reordered = Bytes::from(ids::with_out_of_order_id_block(&bytes, 2, 0));
        let lazy = lazy_shuffled_id_reader(reordered).await;
        assert!(
            lazy.ids_from_sidecar_blocks(&[5, 2050], 0).await.is_err(),
            "an out-of-order block is an error, for the Parquet fallback"
        );

        let last_block = SHUFFLED_ID_ROWS.div_ceil(ids::BLOCK_DOCS) - 1;
        let damaged = Bytes::from(ids::with_damaged_id_block(&bytes, last_block));
        let lazy = lazy_shuffled_id_reader(damaged).await;
        assert!(
            lazy.ids_from_sidecar_blocks(&[4999], 0).await.is_err(),
            "a row in the damaged block is an error, for the Parquet fallback"
        );
        assert!(
            lazy.ids_from_sidecar_blocks(&[0, 37], 0)
                .await
                .expect("read")
                .is_none(),
            "a sidecar found broken is not read again"
        );
    }

    /// A lazy reader keeps its footer's resolved Arrow types, counts them in
    /// what it holds, and lets them go with the footer.
    #[tokio::test]
    async fn a_footers_arrow_types_are_kept_and_counted() {
        let (bytes, _) = build_shuffled_id_superfile();
        let source: Arc<dyn LazyByteSource> = Superfile::new(bytes, false);
        let lazy = SuperfileReader::open_lazy(source).await.expect("open_lazy");
        let resolve = |footer: &Arc<ParquetMetaData>| {
            let options = ArrowReaderOptions::new().with_schema(Arc::clone(lazy.schema()));
            ArrowReaderMetadata::try_new(Arc::clone(footer), options).expect("types")
        };
        let opened = lazy.parquet_metadata();
        assert!(lazy.kept_arrow_footer(&opened).is_none());
        let metadata_only = lazy.without_query_data();
        let held = lazy.held_bytes();
        lazy.keep_arrow_footer(resolve(&opened));
        assert!(lazy.kept_arrow_footer(&opened).is_some());
        assert!(lazy.held_bytes() > held, "the types count");
        assert!(
            metadata_only.kept_arrow_footer(&opened).is_none(),
            "a copy made before does not gain them uncounted"
        );
        assert!(
            lazy.without_query_data()
                .kept_arrow_footer(&opened)
                .is_some(),
            "a copy made after has them"
        );

        let indexed = lazy
            .parquet_metadata_with_page_index()
            .await
            .expect("page index");
        assert!(
            lazy.kept_arrow_footer(&opened).is_none() && lazy.kept_arrow_footer(&indexed).is_none(),
            "they went with the footer they were resolved for"
        );
        lazy.keep_arrow_footer(resolve(&opened));
        assert!(
            lazy.kept_arrow_footer(&opened).is_none(),
            "of another footer"
        );
        lazy.keep_arrow_footer(resolve(&indexed));
        assert!(lazy.kept_arrow_footer(&indexed).is_some());
    }

    /// A lazy reader keeps the sidecar directory it read ahead: resolving rows' `_id` after it
    /// reads only their blocks, and the kept directory counts in what the reader holds.
    #[tokio::test]
    async fn a_prewarmed_id_directory_is_kept_for_the_block_read() {
        // A lazily opened superfile with a packed sidecar, its reads counted:
        //  - prewarming the directory is one read, and the reader then holds more;
        //  - resolving a row's `_id` then is one read, its block's, and right;
        //  - a second prewarm reads nothing.
        // This test pins the directory read beside a search being the one the resolve uses.
        let (bytes, ids) = build_shuffled_id_superfile();
        let source = Superfile::new(bytes, false);
        let src: Arc<dyn LazyByteSource> = Arc::clone(&source) as _;
        let lazy = Arc::new(SuperfileReader::open_lazy(src).await.expect("open_lazy"));
        let held_before = lazy.held_bytes();
        let weighed = Arc::new(AtomicUsize::new(0));
        let listener: LoadListener = {
            let (reader, weighed) = (Arc::downgrade(&lazy), Arc::clone(&weighed));
            Arc::new(move || {
                let held = reader.upgrade().expect("the test holds it").held_bytes();
                weighed.store(held, Ordering::SeqCst);
            })
        };
        lazy.watch_loads(listener);
        source.clear();
        lazy.prewarm_id_directory().await;
        assert_eq!(source.reads().len(), 1, "the directory, once");
        assert!(lazy.held_bytes() > held_before, "the directory is kept");
        assert_eq!(
            weighed.load(Ordering::SeqCst),
            lazy.held_bytes(),
            "the load was reported with the directory kept"
        );
        source.clear();
        let got = lazy
            .ids_from_sidecar_blocks(&[5], 0)
            .await
            .expect("read")
            .expect("a packed sidecar serves");
        let got = got
            .as_any()
            .downcast_ref::<Decimal128Array>()
            .expect("decimal ids");
        assert_eq!(got.value(0), ids[5]);
        assert_eq!(source.reads().len(), 1, "the row's block alone");
        source.clear();
        lazy.prewarm_id_directory().await;
        assert!(
            source.reads().is_empty(),
            "a kept directory is not read again"
        );
    }

    /// With `_id` alongside a scalar column, the sidecar serves `_id` and the
    /// Parquet read serves the scalar; the result equals the all-Parquet path
    /// and preserves projection order.
    #[test]
    fn stable_id_sidecar_with_scalar_projection_matches_fallback() {
        let (bytes, ids) = build_shuffled_id_superfile();
        let locals: Vec<u32> = vec![10, 3, 3, 4998];
        let mut r = SuperfileReader::open(bytes).expect("open superfile");

        let with = r
            .take_by_local_doc_ids(&locals, &["title", "doc_id"])
            .expect("take with sidecar");
        r.id_sidecar = None;
        let without = r
            .take_by_local_doc_ids(&locals, &["title", "doc_id"])
            .expect("take without sidecar");
        assert_eq!(with, without, "mixed projection agrees across paths");

        assert_eq!(with.schema().field(0).name(), "title");
        assert_eq!(with.schema().field(1).name(), "doc_id");
        let id_col = with
            .column(1)
            .as_any()
            .downcast_ref::<Decimal128Array>()
            .expect("decimal ids");
        assert_eq!(id_col.value(0), ids[10]);
    }

    #[test]
    fn a_bad_id_sidecar_block_opens_and_reads_id_from_parquet() {
        // A 5,000-row superfile with the last block of its id sidecar broken.
        //  - `open` succeeds, since it checks only the sidecar's header.
        //  - `_id` for a doc in a good block comes from the sidecar.
        //  - `_id` for a doc in the broken block comes from Parquet instead, and
        //    marks the sidecar broken.
        //  - Once marked, every read takes `_id` from Parquet, still right, and
        //    the warning is logged only once.
        // This test pins that a bad block costs neither the open nor the answer.
        let (bytes, ids) = build_shuffled_id_superfile();
        let last_block = SHUFFLED_ID_ROWS.div_ceil(ids::BLOCK_DOCS) - 1;
        let damaged = ids::with_damaged_id_block(&bytes, last_block);
        let r = SuperfileReader::open(Bytes::from(damaged)).expect("open reads only the header");
        let read_ids = |docs: &[u32], projection: &[&str]| -> Vec<i128> {
            let batch = r.take_by_local_doc_ids(docs, projection).expect("take");
            let at = projection
                .iter()
                .position(|&n| n == "doc_id")
                .expect("doc_id projected");
            let col = batch
                .column(at)
                .as_any()
                .downcast_ref::<Decimal128Array>()
                .expect("decimal ids");
            col.values().to_vec()
        };
        let bad = SHUFFLED_ID_ROWS - 1;

        let ((), logs) = capture_logs(Level::WARN, || {
            assert_eq!(read_ids(&[0], &["doc_id"]), [ids[0]]);
            assert!(!r.id_sidecar_broken.load(Ordering::Relaxed));
            assert_eq!(
                read_ids(&[0, bad as u32], &["title", "doc_id"]),
                [ids[0], ids[bad]]
            );
            assert!(r.id_sidecar_broken.load(Ordering::Relaxed));
            assert_eq!(read_ids(&[bad as u32], &["doc_id"]), [ids[bad]]);
            assert_eq!(read_ids(&[0], &["doc_id"]), [ids[0]]);
        });
        assert_eq!(
            logs.matches("the id sidecar is unreadable").count(),
            1,
            "{logs}"
        );
    }

    #[test]
    fn row_selection_and_rank_back_honor_duplicates_and_gaps() {
        // Caller order with a duplicate and out-of-order ids.
        let ids = [7u32, 2, 7, 0];
        let (sorted, selection) = row_selection_for_ids(&ids);
        assert_eq!(sorted, vec![0, 2, 7]);
        // select(0), skip(1), select(2), skip(4..7), select(7)
        assert_eq!(selection.row_count(), 3, "one selected row per distinct id");

        let indices = rank_back_indices(&ids, &sorted);
        // Positions in `sorted`: 7→2, 2→1, 7→2, 0→0.
        let got: Vec<u32> = (0..indices.len()).map(|i| indices.value(i)).collect();
        assert_eq!(got, vec![2, 1, 2, 0]);
    }

    /// Only the batches the rows name reach the interleave: a batch none
    /// of them names is left alone even when it could not be interleaved
    /// with the rest, and the rows come back in the order given.
    #[test]
    fn interleave_rows_hands_over_only_the_batches_it_names() {
        let schema: SchemaRef =
            Arc::new(Schema::new(vec![Field::new("n", DataType::Int64, false)]));
        let ints = |rows: std::ops::Range<i64>| {
            RecordBatch::try_new(
                Arc::clone(&schema),
                vec![Arc::new(Int64Array::from_iter_values(rows)) as ArrayRef],
            )
            .expect("batch")
        };
        // The middle batch's column is a different type, so interleaving it
        // with the others fails.
        let odd = RecordBatch::try_new(
            Arc::new(Schema::new(vec![Field::new(
                "n",
                DataType::LargeUtf8,
                false,
            )])),
            vec![Arc::new(LargeStringArray::from(vec!["x"])) as ArrayRef],
        )
        .expect("batch");
        let batches = vec![ints(0..3), odd, ints(10..14)];
        let gathered =
            interleave_rows(&schema, &batches, &[(2, 3), (0, 1), (2, 0)]).expect("interleave");
        let got = gathered
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .expect("Int64")
            .values()
            .to_vec();
        assert_eq!(got, vec![13, 1, 10]);
        assert!(interleave_rows(&schema, &batches, &[(1, 0), (0, 0)]).is_err());
    }

    /// The whole-column gather takes rows from across the decoded batches,
    /// in the caller's order, repeats and the rows either side of a batch
    /// boundary included, and refuses a row past the file.
    #[test]
    fn gather_rows_crosses_batches_in_the_callers_order() {
        let schema: SchemaRef =
            Arc::new(Schema::new(vec![Field::new("n", DataType::Int64, false)]));
        // Rows 0..9 as three batches of uneven length; each value is its row.
        let batches: Vec<RecordBatch> = [0..3i64, 3..5, 5..9]
            .into_iter()
            .map(|rows| {
                RecordBatch::try_new(
                    Arc::clone(&schema),
                    vec![Arc::new(Int64Array::from_iter_values(rows)) as ArrayRef],
                )
                .expect("batch")
            })
            .collect();
        let ids = [8u32, 0, 3, 2, 8, 5, 4];
        let gathered = gather_rows(&schema, &batches, &ids).expect("gather");
        let got = gathered
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .expect("Int64")
            .values()
            .to_vec();
        assert_eq!(got, ids.map(i64::from).to_vec());

        let err = gather_rows(&schema, &batches, &[9]).expect_err("past the file");
        assert!(matches!(
            err,
            ReadError::DocIdOutOfRange {
                doc_id: 9,
                n_docs: 9
            }
        ));
    }

    #[test]
    fn take_by_local_doc_ids_empty_returns_empty_batch() {
        let bytes = build_simple_fts_only_superfile();
        let r = SuperfileReader::open(bytes).expect("open superfile");
        let batch = r
            .take_by_local_doc_ids(&[], &["doc_id", "title"])
            .expect("take");
        assert_eq!(batch.num_rows(), 0);
        assert_eq!(batch.num_columns(), 2);
    }

    #[test]
    fn take_by_local_doc_ids_unknown_column_errors() {
        let bytes = build_simple_fts_only_superfile();
        let r = SuperfileReader::open(bytes).expect("open superfile");
        let err = r
            .take_by_local_doc_ids(&[0], &["nope"])
            .expect_err("expected error");
        assert!(matches!(err, ReadError::UnknownColumn(_)));
    }

    #[test]
    fn take_by_local_doc_ids_out_of_range_errors() {
        let bytes = build_simple_fts_only_superfile();
        let r = SuperfileReader::open(bytes).expect("open superfile");
        let err = r
            .take_by_local_doc_ids(&[4], &["doc_id"])
            .expect_err("expected error");
        assert!(matches!(
            err,
            ReadError::DocIdOutOfRange {
                doc_id: 4,
                n_docs: 4
            }
        ));
    }

    /// The page index is tens of MiB per superfile and only the take /
    /// SQL-scan paths read it, so an eager open must not parse it. It must
    /// still be available, and identical, on first demand — parsed from the
    /// resident bytes, not fetched.
    #[tokio::test]
    async fn eager_open_defers_the_page_index_until_something_asks_for_it() {
        let bytes = build_simple_fts_only_superfile();
        let r = SuperfileReader::open_with(bytes, OpenOptions { verify_crc: false })
            .expect("open eager");
        assert!(
            !r.parquet_metadata()
                .page_index()
                .is_some_and(|i| i.has_offset_indexes()),
            "an eager open must not parse the page index"
        );
        let indexed = r
            .parquet_metadata_with_page_index()
            .await
            .expect("page index on demand");
        assert_eq!(
            indexed.num_row_groups(),
            r.parquet_metadata().num_row_groups(),
            "the on-demand parse must describe the same file"
        );
        // Cached: a second call returns the same allocation.
        let again = r
            .parquet_metadata_with_page_index()
            .await
            .expect("page index cached");
        assert!(Arc::ptr_eq(&indexed, &again), "the parse must happen once");
    }

    #[tokio::test]
    async fn bm25_search_finds_matching_docs() {
        let bytes = build_simple_fts_only_superfile();
        let r = SuperfileReader::open(bytes).expect("open superfile");
        let hits = r
            .bm25_hits_async("title", "rust", 5, BoolMode::Or)
            .await
            .expect("BM25 search");
        // docs 0 and 2 contain "rust"; both should appear.
        let doc_ids: HashSet<u32> = hits.iter().map(|(d, _)| d.get()).collect();
        assert!(doc_ids.contains(&0));
        assert!(doc_ids.contains(&2));
    }

    #[tokio::test]
    async fn bm25_search_errors_when_no_fts() {
        // Build a superfile with no FTS, no vec.
        let schema = schema_with_text();
        let opts = BuilderOptions::new(schema.clone(), "doc_id", vec![], vec![]);
        let mut b = SuperfileBuilder::new(opts).expect("new SuperfileBuilder");
        let ids = decimal128_ids(vec![1u64]);
        let title = LargeStringArray::from(vec!["x"]);
        let batch = RecordBatch::try_new(schema, vec![Arc::new(ids), Arc::new(title)])
            .expect("build RecordBatch");
        b.add_batch(&batch, &[]).expect("add_batch");
        let bytes = Bytes::from(b.finish().expect("finish builder"));
        let r = SuperfileReader::open(bytes).expect("open superfile");
        let err = r
            .bm25_hits_async("nope", "x", 1, BoolMode::Or)
            .await
            .expect_err("expected error");
        assert!(matches!(err, ReadError::MissingKv(_)));
    }

    #[test]
    fn open_rejects_non_parquet_bytes() {
        let err = SuperfileReader::open(Bytes::from(vec![0u8; 16])).expect_err("expected error");
        assert!(matches!(err, ReadError::Footer(_)));
    }

    #[test]
    fn open_rejects_parquet_without_inf_format_kv() {
        // Hand-build a Parquet file with no inf.* keys; it should fail
        // with MissingKv (inf.format).
        use parquet::basic::Compression;

        use crate::superfile::format::footer::{encode_parquet_body, splice_index_blobs};
        let schema = schema_with_text();
        let ids = decimal128_ids(vec![1u64]);
        let title = LargeStringArray::from(vec!["x"]);
        let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(ids), Arc::new(title)])
            .expect("build RecordBatch");
        let body = encode_parquet_body(&schema, &[batch], Compression::SNAPPY, 1024, &[])
            .expect("encode parquet body");
        let parts = splice_index_blobs(body, &[], &[], &[], &[]).expect("splice index blobs");
        let err = SuperfileReader::open(Bytes::from(parts.bytes)).expect_err("expected error");
        assert!(matches!(err, ReadError::MissingKv(_)));
    }

    fn build_vector_only_superfile() -> Bytes {
        let schema = schema_with_text();
        let opts = BuilderOptions::new(
            schema.clone(),
            "doc_id",
            vec![],
            vec![default_vector_config("emb", 7)],
        );
        let mut b = SuperfileBuilder::new(opts).expect("new SuperfileBuilder");
        // 4 unit-norm vectors so cosine is well-defined.
        let mut flat = Vec::<f32>::new();
        for i in 0..4u32 {
            let mut v = vec![0.0f32; 16];
            v[(i % 16) as usize] = 1.0;
            v[((i + 3) % 16) as usize] = 0.5;
            normalize(&mut v);
            flat.extend_from_slice(&v);
        }
        let ids = decimal128_ids(vec![100u64, 101, 102, 103]);
        let title = LargeStringArray::from(vec!["a", "b", "c", "d"]);
        let batch = RecordBatch::try_new(schema, vec![Arc::new(ids), Arc::new(title)])
            .expect("build RecordBatch");
        b.add_batch(&batch, &[flat.as_slice()]).expect("add_batch");
        Bytes::from(b.finish().expect("finish builder"))
    }

    #[test]
    fn open_loads_vector_reader_when_blob_present() {
        let bytes = build_vector_only_superfile();
        let r = SuperfileReader::open(bytes).expect("open superfile");
        assert!(r.fts().is_none());
        assert!(r.vec().is_some());
        assert_eq!(r.vector_columns(), vec!["emb"]);
    }

    /// A lazy source over a whole file that counts the reads made of the
    /// vector blob: those that lie inside it, so the read of the file's tail,
    /// which spans a file this small, is not one.
    struct VectorBlobReads {
        inner: BytesLazyByteSource,
        blob: Range<u64>,
        reads: AtomicU64,
    }

    impl VectorBlobReads {
        fn new(bytes: Bytes) -> Self {
            let kvs = footer::read_kv_metadata(&bytes).expect("footer");
            let start = parse_u64(&kvs, kv::VEC_OFFSET).expect("blob offset");
            let len = parse_u64(&kvs, kv::VEC_LENGTH).expect("blob length");
            Self {
                inner: BytesLazyByteSource::new(bytes),
                blob: start..start + len,
                reads: AtomicU64::new(0),
            }
        }
    }

    #[async_trait]
    impl LazyByteSource for VectorBlobReads {
        fn size(&self) -> u64 {
            self.inner.size()
        }

        async fn range(&self, start: u64, len: u64) -> Result<Bytes, LazyByteSourceError> {
            if self.blob.contains(&start) && start + len <= self.blob.end {
                self.reads.fetch_add(1, Ordering::Relaxed);
            }
            self.inner.range(start, len).await
        }
    }

    /// An open without the vector index reads nothing of the vector blob, and
    /// neither does a read of rows. The column names still come from the
    /// footer, and the index opens on request, once for every caller.
    #[tokio::test]
    async fn the_vector_index_opens_only_when_asked_for() {
        let source = Arc::new(VectorBlobReads::new(build_vector_only_superfile()));
        let shared: Arc<dyn LazyByteSource> = Arc::clone(&source) as _;
        let reader = SuperfileReader::open_lazy_as(shared, Vectors::Skip)
            .await
            .expect("open without vectors");
        assert!(!reader.vectors_opened());
        assert_eq!(reader.vector_column_shapes(), vec![("emb", None, 16)]);
        let rows = take_rows_byte_source(&reader, &[2, 0], &["title"], None, None)
            .await
            .expect("read rows");
        assert_eq!(rows.num_rows(), 2);
        assert_eq!(
            source.reads.load(Ordering::Relaxed),
            0,
            "rows need nothing of the vector blob"
        );

        let (first, second) = join!(reader.open_vectors(), reader.open_vectors());
        first.expect("open vectors");
        second.expect("open vectors");
        let opened = source.reads.load(Ordering::Relaxed);
        assert!(opened > 0, "opening the index reads the blob");
        assert_eq!(reader.vector_columns(), vec!["emb"]);
        assert_eq!(reader.vector_column_shapes(), vec![("emb", None, 16)]);
        reader.open_vectors().await.expect("already open");
        assert_eq!(
            source.reads.load(Ordering::Relaxed),
            opened,
            "an open index is not read again"
        );
    }

    /// A reader watched before its vector index opens reports the open, so a
    /// cache that weighed the reader without the index weighs it again.
    #[tokio::test]
    async fn opening_the_vector_index_reports_a_load() {
        let source: Arc<dyn LazyByteSource> =
            Arc::new(BytesLazyByteSource::new(build_vector_only_superfile()));
        let reader = SuperfileReader::open_lazy_as(source, Vectors::Skip)
            .await
            .expect("open without vectors");
        let loads = Arc::new(AtomicU64::new(0));
        let counted = Arc::clone(&loads);
        reader.watch_loads(Arc::new(move || {
            counted.fetch_add(1, Ordering::Relaxed);
        }));
        let before = reader.held_bytes();
        reader.open_vectors().await.expect("open vectors");
        assert_eq!(loads.load(Ordering::Relaxed), 1);
        assert!(reader.held_bytes() > before, "the index weighs something");
    }

    #[test]
    fn vector_search_options_default_values() {
        let opts = VectorSearchOptions::default();
        assert_eq!(opts.nprobe, None);
        assert_eq!(opts.rerank_mult(), None);
        assert_eq!(opts.resolve(false), (6, 256));
        assert_eq!(opts.resolve(true), (8, 256));
    }

    #[test]
    fn vector_search_options_builder_chains() {
        let opts = VectorSearchOptions::new()
            .with_nprobe(2)
            .with_rerank_mult(32);
        assert_eq!(opts.nprobe, Some(2));
        assert_eq!(opts.rerank_mult(), Some(32));
        assert_eq!(opts.resolve(false), (2, 32));
        assert_eq!(opts.resolve(true), (2, 32));
    }

    #[tokio::test]
    async fn vector_search_with_default_options_succeeds() {
        // Confirms the default options path actually executes without
        // panicking; the recall is exercised in tests/recall.rs.
        let bytes = build_vector_only_superfile();
        let r = SuperfileReader::open(bytes).expect("open superfile");
        let mut q = vec![0.0f32; 16];
        q[2] = 1.0;
        q[5] = 0.5;
        normalize(&mut q);
        let hits = r
            .vector_hits_async("emb", &q, 1, VectorSearchOptions::default())
            .await
            .expect("vector search");
        assert!(!hits.is_empty());
    }

    #[tokio::test]
    async fn vector_search_finds_self() {
        let bytes = build_vector_only_superfile();
        let r = SuperfileReader::open(bytes).expect("open superfile");
        // Query equal to doc 2's vector → top hit must be doc 2.
        let mut q = vec![0.0f32; 16];
        q[2] = 1.0;
        q[5] = 0.5;
        normalize(&mut q);
        let hits = r
            .vector_hits_async("emb", &q, 1, VectorSearchOptions::new().with_nprobe(4))
            .await
            .expect("vector search");
        assert_eq!(hits[0].0, 2);
    }

    #[test]
    fn parquet_bytes_round_trips_as_parquet() {
        // The whole buffer should still be a valid Parquet file.
        let bytes = build_simple_fts_only_superfile();
        let r = SuperfileReader::open(bytes).expect("open superfile");
        let p = r
            .parquet_bytes()
            .expect("eager open should retain parquet bytes")
            .clone();
        let builder = ParquetRecordBatchReaderBuilder::try_new(p)
            .expect("try_new ParquetRecordBatchReaderBuilder");
        let mut reader = builder.build().expect("build parquet reader");
        let batch = reader.next().expect("one batch").expect("decode batch");
        assert_eq!(batch.num_rows(), 4);
        assert_eq!(batch.num_columns(), 2);
    }

    #[tokio::test]
    async fn unknown_column_in_search_propagates_fts_error() {
        let bytes = build_simple_fts_only_superfile();
        let r = SuperfileReader::open(bytes).expect("open superfile");
        let err = r
            .bm25_hits_async("nonexistent", "rust", 5, BoolMode::Or)
            .await
            .expect_err("expected error");
        assert!(matches!(err, ReadError::Fts(_)));
    }

    #[tokio::test]
    async fn bm25_search_multi_combines_columns() {
        // Build a 2-FTS-column file.
        let schema = Arc::new(Schema::new(vec![
            Field::new("doc_id", DataType::Decimal128(38, 0), false),
            Field::new("title", DataType::LargeUtf8, false),
            Field::new("body", DataType::LargeUtf8, false),
        ]));
        let opts = BuilderOptions::new(
            schema.clone(),
            "doc_id",
            vec![FtsConfig::new("title"), FtsConfig::new("body")],
            vec![],
        );
        let mut b = SuperfileBuilder::new(opts).expect("new SuperfileBuilder");
        let ids = decimal128_ids(vec![1u64, 2, 3]);
        let title = LargeStringArray::from(vec!["rust", "python", "go"]);
        let body = LargeStringArray::from(vec!["systems", "rust ml", "concurrency"]);
        let batch =
            RecordBatch::try_new(schema, vec![Arc::new(ids), Arc::new(title), Arc::new(body)])
                .expect("build RecordBatch");
        b.add_batch(&batch, &[]).expect("add_batch");
        let bytes = Bytes::from(b.finish().expect("finish builder"));
        let r = SuperfileReader::open(bytes).expect("open superfile");
        let hits = r
            .bm25_search_multi(&[("title", 1.0), ("body", 1.0)], "rust", 3, BoolMode::Or)
            .await
            .expect("BM25 multi-column search");
        // Both doc 0 (title:rust) and doc 1 (body:rust) hit.
        let doc_ids: HashSet<u32> = hits.iter().map(|(d, _)| d.get()).collect();
        assert!(doc_ids.contains(&0));
        assert!(doc_ids.contains(&1));
    }

    // ── Additional coverage ───────────────────────────────────────────

    #[test]
    fn a_poisoned_scored_view_memo_still_serves() {
        // A reader whose scored-view memo a panicking thread held, then two
        // searches under one parameter pair.
        // - The first derives a view, the second reuses it.
        // This test pins that one panic does not fail every later search on
        // the reader.
        let r = SuperfileReader::open(build_simple_fts_only_superfile()).expect("open");
        let poisoner = thread::scope(|s| {
            s.spawn(|| {
                let _held = r.scored_fts.write();
                panic!("poison the memo");
            })
            .join()
        });
        assert!(poisoner.is_err() && r.scored_fts.is_poisoned());
        let at = ScoringView {
            norms: None,
            params: Some(Bm25Params::new(1.4, 0.6)),
            avgdl: None,
        };
        let derived = |out: Result<ScoredFts<'_>, ReadError>| match out.expect("search") {
            ScoredFts::Derived(v) => v,
            ScoredFts::Baked(_) => panic!("an override must derive a view"),
        };
        let first = derived(r.fts_scored(&at));
        let again = derived(r.fts_scored(&at));
        assert!(Arc::ptr_eq(&first, &again), "the memo still reuses a view");
    }

    #[test]
    fn a_scored_view_is_memoized_per_parameter_pair() {
        // No override borrows the baked reader; an override derives a view
        // once and hands the same one back while the pair is unchanged,
        // and a different pair replaces it — the memo is last-writer-wins
        // and never keeps a stale pair.
        let r = SuperfileReader::open(build_simple_fts_only_superfile()).expect("open");
        assert!(matches!(
            r.fts_scored(&ScoringView::default()).expect("baked"),
            ScoredFts::Baked(_)
        ));
        let a = Bm25Params::new(1.4, 0.6);
        let b = Bm25Params::new(0.9, 0.4);
        let at = |params| ScoringView {
            norms: None,
            params: Some(params),
            avgdl: None,
        };
        let first = match r.fts_scored(&at(a)).expect("derive") {
            ScoredFts::Derived(v) => v,
            ScoredFts::Baked(_) => panic!("an override must derive a view"),
        };
        let again = match r.fts_scored(&at(a)).expect("reuse") {
            ScoredFts::Derived(v) => v,
            ScoredFts::Baked(_) => panic!("an override must derive a view"),
        };
        assert!(
            Arc::ptr_eq(&first, &again),
            "same pair: the memoized view is reused"
        );
        let other = match r.fts_scored(&at(b)).expect("derive another") {
            ScoredFts::Derived(v) => v,
            ScoredFts::Baked(_) => panic!("an override must derive a view"),
        };
        assert!(
            !Arc::ptr_eq(&first, &other),
            "a different pair derives a different view"
        );
        assert_eq!(other.fts_columns_config().next().expect("column").params, b);
        assert!(matches!(
            r.fts_scored(&ScoringView::default()).expect("baked"),
            ScoredFts::Baked(_)
        ));
    }

    /// A view at the average a column was built at changes nothing, so the
    /// baked reader serves it; another average derives a view that rescores
    /// that column alone and widens its stored bounds.
    #[test]
    fn a_scored_view_moves_only_the_named_column_average() {
        let r = SuperfileReader::open(build_simple_fts_only_superfile()).expect("open");
        let fts = r.fts().expect("fts");
        let column = fts.fts_columns_config().next().expect("column");
        let (name, baked) = (column.name.clone(), column.avgdl());
        let at = |avgdl| ScoringView {
            norms: None,
            params: None,
            avgdl: Some((name.as_str(), avgdl)),
        };
        assert!(matches!(
            r.fts_scored(&at(baked)).expect("baked"),
            ScoredFts::Baked(_)
        ));
        let wider = 2.0 * baked;
        let view = match r.fts_scored(&at(wider)).expect("derive") {
            ScoredFts::Derived(v) => v,
            ScoredFts::Baked(_) => panic!("another average must derive a view"),
        };
        let col = view
            .fts_columns_config()
            .find(|c| c.name == name)
            .expect("column");
        assert_eq!(col.avgdl(), wider);
        assert!(col.bound_scale() > 1.0, "a longer average raises scores");
    }

    #[test]
    fn open_with_verify_crc_off_succeeds() {
        let bytes = build_simple_fts_only_superfile();
        let r = SuperfileReader::open_with(bytes, OpenOptions { verify_crc: false })
            .expect("open with crc off");
        assert_eq!(r.n_docs(), 4);
        assert!(r.fts().is_some());
    }

    #[test]
    fn default_open_options_verifies_crc() {
        assert!(OpenOptions::default().verify_crc);
    }

    #[test]
    fn parquet_metadata_reports_row_count() {
        let bytes = build_simple_fts_only_superfile();
        let r = SuperfileReader::open(bytes).expect("open");
        let meta = r.parquet_metadata();
        let total: i64 = meta.row_groups().iter().map(|rg| rg.num_rows()).sum();
        assert_eq!(total, 4);
    }

    /// A lazy reader counts the open batch its source keeps, as the
    /// storage-only tier builds it: the file's tail in an overlay. The FTS
    /// reader's own overlay holds slices of that tail, which count once.
    #[tokio::test]
    async fn a_lazy_reader_counts_the_tail_it_keeps_once() {
        let bytes = build_simple_fts_only_superfile();
        let total = bytes.len() as u64;
        let tail_len = DEFAULT_TAIL_SPECULATIVE_BYTES.min(total);
        let plain: Arc<dyn LazyByteSource> = Arc::new(BytesLazyByteSource::new(bytes.clone()));
        let mut tailed = PrefetchedSource::new(Arc::clone(&plain));
        tailed.install(
            total - tail_len,
            Bytes::copy_from_slice(&bytes[(total - tail_len) as usize..]),
        );
        let opts = OpenOptions { verify_crc: false };
        let tailed = SuperfileReader::open_lazy_with(Arc::new(tailed), opts)
            .await
            .expect("open over the tail");
        let bare = SuperfileReader::open_lazy_with(plain, opts)
            .await
            .expect("open bare");

        let fts_overlay = {
            let mut buffers = Vec::new();
            bare.fts.as_ref().expect("fts").held_buffers(&mut buffers);
            held_buffer_bytes(&mut buffers)
        };
        assert!(fts_overlay > 0, "the FTS open keeps what it read");
        // The tail overlay's own table of installed ranges counts too.
        let tables = |reader: &SuperfileReader| {
            let mut tables = Vec::new();
            reader
                .source
                .as_ref()
                .expect("lazy")
                .held_tables(&mut tables);
            reader.fts.as_ref().expect("fts").held_tables(&mut tables);
            held_table_bytes(&mut tables)
        };
        let tail_table = tables(&tailed) - tables(&bare);
        assert!(tail_table > 0, "the tail overlay keeps a table");
        assert_eq!(
            tailed.held_bytes(),
            bare.held_bytes() - fts_overlay + tail_len as usize + tail_table,
            "the tail counts, and the FTS overlay's slices of it do not again"
        );
    }

    #[tokio::test]
    async fn a_lazy_reader_counts_its_schema() {
        // A wide table, where the schema's field names and metadata rival
        // the parsed footer.
        let mut fields = vec![
            Field::new("doc_id", DataType::Decimal128(38, 0), false),
            Field::new("title", DataType::LargeUtf8, false),
        ];
        fields.extend((0..100).map(|i| {
            Field::new(
                format!("event.attributes.field_{i:03}"),
                DataType::Int64,
                true,
            )
        }));
        let schema = Arc::new(Schema::new(fields));
        let opts = BuilderOptions::new(
            schema.clone(),
            "doc_id",
            vec![FtsConfig::new("title")],
            vec![],
        );
        let mut builder = SuperfileBuilder::new(opts).expect("builder");
        let mut columns: Vec<ArrayRef> = vec![
            Arc::new(decimal128_ids(0..4u64)),
            Arc::new(LargeStringArray::from(vec!["a b", "c d", "e f", "g h"])),
        ];
        columns.extend((0..100).map(|_| Arc::new(Int64Array::from(vec![1, 2, 3, 4])) as ArrayRef));
        let batch = RecordBatch::try_new(schema, columns).expect("batch");
        builder.add_batch(&batch, &[]).expect("add_batch");
        let bytes = Bytes::from(builder.finish().expect("finish"));

        let source: Arc<dyn LazyByteSource> = Arc::new(BytesLazyByteSource::new(bytes));
        let reader = SuperfileReader::open_lazy_with(source, OpenOptions { verify_crc: false })
            .await
            .expect("open");
        let schema_bytes = schema_heap_bytes(reader.schema());
        let names: usize = reader
            .schema()
            .fields()
            .iter()
            .map(|f| f.name().len())
            .sum();
        let kv: usize = reader
            .schema()
            .metadata()
            .iter()
            .map(|(k, v)| k.len() + v.len())
            .sum();
        assert!(
            schema_bytes >= names + kv,
            "the schema's names and metadata are counted"
        );

        let mut buffers = Vec::new();
        reader
            .source
            .as_ref()
            .expect("lazy")
            .held_buffers(&mut buffers);
        reader.fts.as_ref().expect("fts").held_buffers(&mut buffers);
        let mut tables = Vec::new();
        reader
            .source
            .as_ref()
            .expect("lazy")
            .held_tables(&mut tables);
        reader.fts.as_ref().expect("fts").held_tables(&mut tables);
        let without_schema = reader.parquet_metadata().memory_size()
            + held_buffer_bytes(&mut buffers)
            + held_table_bytes(&mut tables)
            + reader.fts.as_ref().map_or(0, FtsReader::held_bytes);
        assert_eq!(
            reader.held_bytes(),
            without_schema + schema_bytes,
            "the schema counts on top of the footer, the buffers and the FTS reader"
        );
    }

    #[tokio::test]
    async fn lazy_parquet_metadata_loads_offset_index_once() {
        let bytes = build_simple_fts_only_superfile();
        let source: Arc<dyn LazyByteSource> = Arc::new(BytesLazyByteSource::new(bytes));
        let reader = SuperfileReader::open_lazy(source).await.expect("lazy open");
        assert!(
            !reader
                .parquet_metadata()
                .page_index()
                .is_some_and(|i| i.has_offset_indexes()),
            "footer-only lazy open should not preload page indexes"
        );

        let first = reader
            .parquet_metadata_with_page_index()
            .await
            .expect("load offset index");
        assert!(
            first.page_index().is_some_and(|i| i.has_offset_indexes()),
            "targeted row reads require the Parquet offset index"
        );
        let second = reader
            .parquet_metadata_with_page_index()
            .await
            .expect("reuse offset index");
        assert!(Arc::ptr_eq(&first, &second));
    }

    /// `reader` serves `indexed` on every path that reads its footer, and
    /// has let go of the footer-only parse: `plain`, taken before the page
    /// index loaded, is held by nobody but the caller.
    fn assert_serves_only(
        reader: &SuperfileReader,
        indexed: &Arc<ParquetMetaData>,
        plain: &Arc<ParquetMetaData>,
    ) {
        assert!(
            indexed.page_index().is_some_and(|i| i.has_offset_indexes()),
            "the fixture must carry a page index, or nothing here is tested"
        );
        assert!(
            Arc::ptr_eq(&reader.parquet_metadata(), indexed),
            "the reader must serve the indexed footer"
        );
        if let Ok(arrow) = reader.resident_arrow_metadata() {
            assert!(
                Arc::ptr_eq(arrow.metadata(), indexed),
                "the sync decodes must read the indexed footer too"
            );
        }
        assert_eq!(
            Arc::strong_count(plain),
            1,
            "the reader must have let go of the footer-only parse"
        );
    }

    async fn lazy_reader(bytes: Bytes) -> SuperfileReader {
        let source: Arc<dyn LazyByteSource> = Arc::new(BytesLazyByteSource::new(bytes));
        SuperfileReader::open_lazy(source).await.expect("lazy open")
    }

    #[tokio::test]
    async fn a_lazy_page_index_load_keeps_one_copy_of_the_footer() {
        let reader = lazy_reader(build_simple_fts_only_superfile()).await;
        let plain = reader.parquet_metadata();
        let indexed = reader
            .parquet_metadata_with_page_index()
            .await
            .expect("load page index");
        assert_serves_only(&reader, &indexed, &plain);
    }

    /// A resident reader's sync decodes hold the footer too, through their
    /// Arrow metadata; the load must move them onto the indexed footer, and
    /// they must still decode the same rows.
    #[tokio::test]
    async fn a_resident_page_index_load_keeps_one_copy_of_the_footer() {
        let reader = SuperfileReader::open(build_simple_fts_only_superfile()).expect("open eager");
        let locals = [3, 0, 2];
        let before = reader
            .take_by_local_doc_ids(&locals, &["doc_id", "title"])
            .expect("take before the load");
        let plain = reader.parquet_metadata();
        let indexed = reader
            .parquet_metadata_with_page_index()
            .await
            .expect("load page index");
        assert_serves_only(&reader, &indexed, &plain);
        let after = reader
            .take_by_local_doc_ids(&locals, &["doc_id", "title"])
            .expect("take after the load");
        assert_eq!(
            before, after,
            "the indexed footer must decode the same rows"
        );
    }

    /// Promotion installs resident bytes on a lazy reader. A page index a
    /// scan already loaded is reused rather than parsed a second time.
    #[tokio::test]
    async fn promotion_reuses_a_page_index_already_loaded() {
        let bytes = build_simple_fts_only_superfile();
        let mut reader = lazy_reader(bytes.clone()).await;
        let plain = reader.parquet_metadata();
        let indexed = reader
            .parquet_metadata_with_page_index()
            .await
            .expect("load page index");
        reader
            .install_resident_parquet(bytes, (0, 0))
            .expect("promote");
        assert_serves_only(&reader, &indexed, &plain);
    }

    /// Promotion with no page index loaded yet parses it from the resident
    /// bytes and serves it on every path.
    #[tokio::test]
    async fn promotion_loads_the_page_index_once_for_every_path() {
        let bytes = build_simple_fts_only_superfile();
        let mut reader = lazy_reader(bytes.clone()).await;
        let plain = reader.parquet_metadata();
        reader
            .install_resident_parquet(bytes, (0, 0))
            .expect("promote");
        let indexed = reader
            .loaded_parquet_metadata_with_page_index()
            .expect("promotion loads the page index");
        assert_serves_only(&reader, &indexed, &plain);
    }

    /// A source whose every read waits one turn of the runtime, so a load
    /// through it is still pending when the next caller arrives.
    struct YieldingSource(BytesLazyByteSource);

    #[async_trait]
    impl LazyByteSource for YieldingSource {
        fn size(&self) -> u64 {
            self.0.size()
        }

        async fn range(&self, start: u64, len: u64) -> Result<Bytes, LazyByteSourceError> {
            yield_now().await;
            self.0.range(start, len).await
        }
    }

    /// Concurrent first callers wait on one load: both get the same indexed
    /// footer, and no caller that lost the race leaves a copy of its own.
    #[tokio::test]
    async fn concurrent_first_page_index_loads_share_one_footer() {
        let source: Arc<dyn LazyByteSource> = Arc::new(YieldingSource(BytesLazyByteSource::new(
            build_simple_fts_only_superfile(),
        )));
        let reader = SuperfileReader::open_lazy(source).await.expect("lazy open");
        let plain = reader.parquet_metadata();
        let (first, second) = join!(
            reader.parquet_metadata_with_page_index(),
            reader.parquet_metadata_with_page_index()
        );
        let (first, second) = (first.expect("first load"), second.expect("second load"));
        assert!(
            Arc::ptr_eq(&first, &second),
            "both callers must get the one load"
        );
        assert_serves_only(&reader, &first, &plain);
    }

    #[test]
    fn debug_impl_reports_index_presence() {
        let bytes = build_simple_fts_only_superfile();
        let r = SuperfileReader::open(bytes).expect("open");
        let s = format!("{r:?}");
        assert!(s.contains("SuperfileReader"));
        assert!(s.contains("has_fts: true"));
        assert!(s.contains("has_vec: false"));
    }

    #[test]
    fn byte_source_over_eager_bytes_serves_ranges() {
        let bytes = build_simple_fts_only_superfile();
        let total_len = bytes.len() as u64;
        let r = SuperfileReader::open(bytes).expect("open");
        let src = r.byte_source();
        assert_eq!(src.size(), total_len);
    }

    #[test]
    fn get_record_batch_returns_all_rows() {
        let bytes = build_simple_fts_only_superfile();
        let r = SuperfileReader::open(bytes).expect("open");
        let batch = r.get_record_batch(None).expect("get_record_batch");
        assert_eq!(batch.num_rows(), 4);
        assert_eq!(batch.num_columns(), 2);
    }

    #[test]
    fn get_record_batch_honors_tombstones() {
        let bytes = build_simple_fts_only_superfile();
        let r = SuperfileReader::open(bytes).expect("open");
        let mut deleted = RoaringBitmap::new();
        deleted.insert(0);
        deleted.insert(2);
        let batch = r
            .get_record_batch(Some(Arc::new(deleted)))
            .expect("get_record_batch with tombstones");
        // 4 docs, 2 deleted ⇒ 2 live rows survive.
        assert_eq!(batch.num_rows(), 2);
    }

    #[tokio::test]
    async fn bm25_search_pretokenized_matches_hits_path() {
        let bytes = build_simple_fts_only_superfile();
        let r = SuperfileReader::open(bytes).expect("open");
        let hits = r
            .bm25_search_pretokenized("title", &["rust"], 5, BoolMode::Or)
            .await
            .expect("pretokenized search");
        let ids: HashSet<u32> = hits.iter().map(|(d, _)| d.get()).collect();
        assert!(ids.contains(&0));
        assert!(ids.contains(&2));
    }

    #[tokio::test]
    async fn bm25_search_pretokenized_with_floor_prunes() {
        let bytes = build_simple_fts_only_superfile();
        let r = SuperfileReader::open(bytes).expect("open");
        let hits = r
            .bm25_search_pretokenized_with_floor("title", &["rust"], 5, BoolMode::Or, 1e9)
            .await
            .expect("floored search");
        assert!(hits.is_empty());
    }

    #[tokio::test]
    async fn bm25_hits_async_honors_negation() {
        let bytes = build_simple_fts_only_superfile();
        let r = SuperfileReader::open(bytes).expect("open");
        // doc 0 "rust async runtime", doc 2 "rust embedded system":
        // "rust -embedded" keeps doc 0, drops doc 2.
        let hits = r
            .bm25_hits_async("title", "rust -embedded", 5, BoolMode::Or)
            .await
            .expect("negated search");
        let ids: Vec<u32> = hits.iter().map(|(d, _)| d.get()).collect();
        assert!(ids.contains(&0));
        assert!(!ids.contains(&2));
    }

    #[tokio::test]
    async fn token_match_intersects_and_unions() {
        let bytes = build_simple_fts_only_superfile();
        let r = SuperfileReader::open(bytes).expect("open");
        // "rust" in docs 0,2; "runtime" in doc 0 only.
        let and = r
            .token_match("title", &["rust", "runtime"], BoolMode::And)
            .await
            .expect("and")
            .0;
        assert_eq!(and, vec![0]);
        let or = r
            .token_match("title", &["rust", "runtime"], BoolMode::Or)
            .await
            .expect("or")
            .0;
        assert_eq!(or, vec![0, 2]);
    }

    #[tokio::test]
    async fn term_df_counts_documents() {
        let bytes = build_simple_fts_only_superfile();
        let r = SuperfileReader::open(bytes).expect("open");
        assert_eq!(r.term_df("title", "rust").await.expect("df").0, 2);
        assert_eq!(r.term_df("title", "absent").await.expect("df").0, 0);
    }

    #[tokio::test]
    async fn exact_match_verifies_raw_string_equality() {
        let bytes = build_simple_fts_only_superfile();
        let r = SuperfileReader::open(bytes).expect("open");
        // A token subset ("rust") prunes candidates but only the exact
        // stored string matches.
        let hits = r
            .exact_match("title", "rust async runtime")
            .await
            .expect("exact_match")
            .0;
        assert_eq!(hits, vec![0]);
        // No row stores just "rust", so the exact comparison yields none.
        let none = r.exact_match("title", "rust").await.expect("exact_match").0;
        assert!(none.is_empty());
    }

    #[tokio::test]
    async fn bm25_search_or_range_restricts_window() {
        let bytes = build_simple_fts_only_superfile();
        let r = SuperfileReader::open(bytes).expect("open");
        // docs 0,2 contain "rust"/"embedded"; restrict to [0,2) ⇒ doc 0 only.
        let hits = r
            .bm25_search_or_range_pretokenized("title", &["rust", "embedded"], 10, 0, 2)
            .await
            .expect("ranged search");
        let ids: HashSet<u32> = hits.iter().map(|(d, _)| d.get()).collect();
        assert!(ids.contains(&0));
        assert!(!ids.contains(&2));
    }

    #[tokio::test]
    async fn bm25_search_or_range_with_floor_prunes() {
        let bytes = build_simple_fts_only_superfile();
        let r = SuperfileReader::open(bytes).expect("open");
        let hits = r
            .bm25_search_or_range_pretokenized_with_floor(
                "title",
                &["rust", "embedded"],
                10,
                0,
                4,
                1e9,
                fts_reader::QueryIdf::ThisFile,
            )
            .await
            .expect("floored ranged search");
        assert!(hits.is_empty());
    }

    #[tokio::test]
    async fn vector_search_clusters_probes_explicit_clusters() {
        let bytes = build_vector_only_superfile();
        let r = SuperfileReader::open(bytes).expect("open");
        let mut q = vec![0.0f32; 16];
        q[2] = 1.0;
        q[5] = 0.5;
        normalize(&mut q);
        // Probe all 4 clusters explicitly; doc 2 (the query's own vector)
        // must be reachable.
        let hits = r
            .vector_search_clusters("emb", &q, 4, &[0, 1, 2, 3], VectorSearchOptions::default())
            .await
            .expect("cluster search");
        let ids: HashSet<u32> = hits.iter().map(|(d, _)| *d).collect();
        assert!(ids.contains(&2));
    }

    #[tokio::test]
    async fn vector_search_errors_when_no_vector_index() {
        let bytes = build_simple_fts_only_superfile();
        let r = SuperfileReader::open(bytes).expect("open");
        let err = r
            .vector_hits_async("emb", &[0.0f32; 16], 1, VectorSearchOptions::default())
            .await
            .expect_err("expected error");
        assert!(matches!(err, ReadError::MissingKv(_)));
    }

    /// The lazy reader of [`build_shuffled_id_superfile`], whose ids are
    /// out of row order, so a decode that loses the order cannot pass.
    async fn lazy_shuffled_id_reader(bytes: Bytes) -> SuperfileReader {
        let src: Arc<dyn LazyByteSource> = Arc::new(BytesLazyByteSource::new(bytes));
        SuperfileReader::open_lazy(src).await.expect("open_lazy")
    }

    /// A lazily opened reader keeps the sidecar's location and fetches it
    /// whole: every id it decodes is the id the superfile was built with, in
    /// row order, for any request order and with repeats.
    #[tokio::test]
    async fn lazy_reader_fetches_the_id_sidecar_in_row_order() {
        let (bytes, ids) = build_shuffled_id_superfile();
        let lazy = lazy_shuffled_id_reader(bytes).await;
        assert!(lazy.parquet_bytes().is_none());

        let sidecar = lazy
            .fetch_id_sidecar()
            .await
            .expect("fetch")
            .expect("the superfile carries a sidecar");
        let every: Vec<u32> = (0..SHUFFLED_ID_ROWS as u32).collect();
        assert_eq!(sidecar.ids(&every).expect("decode"), ids);

        let last = SHUFFLED_ID_ROWS as u32 - 1;
        let locals = [last, 0, 37, last, last / 2];
        let expected: Vec<i128> = locals.iter().map(|&l| ids[l as usize]).collect();
        assert_eq!(sidecar.ids(&locals).expect("decode"), expected);
        assert!(matches!(
            sidecar.ids(&[last + 1]),
            Err(ReadError::DocIdOutOfRange { .. })
        ));
    }

    /// A lazy reader keeping only its file's metadata keeps the id sidecar's
    /// directory, and not the block bounds it read from the whole sidecar.
    #[tokio::test]
    async fn a_reader_keeping_only_metadata_drops_the_id_block_bounds() {
        let (bytes, _) = build_shuffled_id_superfile();
        let lazy = lazy_shuffled_id_reader(bytes).await;
        lazy.prewarm_id_directory().await;
        assert!(lazy.id_blocks().await.is_some(), "the sidecar is packed");
        assert!(lazy.query_data_bytes() > 0, "the bounds are kept");
        let stripped = lazy.without_query_data();
        assert_eq!(stripped.query_data_bytes(), 0);
        assert_eq!(
            stripped.id_directory.get(),
            lazy.id_directory.get(),
            "the directory stays"
        );
    }

    /// A sidecar that does not decode on the cold path is marked broken, and
    /// a marked sidecar is not fetched again: the caller reads `_id` from
    /// another source once, not once per query.
    #[tokio::test]
    async fn a_lazy_reader_does_not_refetch_a_sidecar_marked_broken() {
        let (bytes, _) = build_shuffled_id_superfile();
        let last_block = SHUFFLED_ID_ROWS.div_ceil(ids::BLOCK_DOCS) - 1;
        let damaged = Bytes::from(ids::with_damaged_id_block(&bytes, last_block));
        let lazy = lazy_shuffled_id_reader(damaged).await;
        let sidecar = lazy
            .fetch_id_sidecar()
            .await
            .expect("fetch")
            .expect("the header is fine, so the fetch is");
        let every: Vec<u32> = (0..SHUFFLED_ID_ROWS as u32).collect();
        assert!(matches!(
            sidecar.ids(&every),
            Err(ReadError::MalformedKv(_))
        ));
        lazy.mark_id_sidecar_broken();
        assert!(lazy.fetch_id_sidecar().await.expect("fetch").is_none());
    }

    /// A promoted reader (opened lazily, then given the disk cache's fill
    /// file) slices the sidecar from its local copy when the copy's hole
    /// leaves the sidecar out, as the promotion's vector-blob hole does, and
    /// not when the hole reaches into it; `_id` is right either way.
    #[tokio::test]
    async fn a_promoted_reader_slices_its_sidecar_unless_the_hole_covers_it() {
        let (bytes, ids) = build_shuffled_id_superfile();
        let every: Vec<u32> = (0..SHUFFLED_ID_ROWS as u32).collect();
        let loc = lazy_shuffled_id_reader(bytes.clone())
            .await
            .id_sidecar
            .expect("the superfile carries a sidecar");

        let mut beside = lazy_shuffled_id_reader(bytes.clone()).await;
        beside
            .install_resident_parquet(bytes.clone(), (loc.offset - 1, 1))
            .expect("promote with a hole ending where the sidecar starts");
        let sliced = beside
            .resident_id_sidecar()
            .expect("the local copy holds the whole sidecar");
        assert_eq!(sliced.ids(&every).expect("decode"), ids);

        let mut over = lazy_shuffled_id_reader(bytes.clone()).await;
        over.install_resident_parquet(bytes, (loc.offset + loc.len - 1, 1))
            .expect("promote with a hole over the sidecar's last byte");
        assert!(over.resident_id_sidecar().is_none());
        let last = SHUFFLED_ID_ROWS as u32 - 1;
        let batch = over
            .take_by_local_doc_ids(&[last, 0], &["doc_id"])
            .expect("take _id from resident Parquet");
        let got = batch
            .column(0)
            .as_any()
            .downcast_ref::<Decimal128Array>()
            .expect("decimal _id");
        assert_eq!(got.values().to_vec(), vec![ids[last as usize], ids[0]]);
        assert!(over.fetch_id_sidecar().await.expect("fetch").is_some());
    }

    /// The sidecar serves a cold read of the id column that names at least
    /// half the file's rows, counted once each, and only a packed sidecar:
    /// a resident reader, a smaller subset, another column or a raw sidecar
    /// keep their own source.
    #[tokio::test]
    async fn the_sidecar_serves_cold_reads_of_half_the_rows_or_more() {
        let (bytes, _) = build_shuffled_id_superfile();
        let rows = SHUFFLED_ID_ROWS as u32;
        let every: Vec<u32> = (0..rows).collect();
        let half = (SHUFFLED_ID_ROWS as u64).div_ceil(SIDECAR_MIN_ROW_SHARE) as usize;
        let lazy = lazy_shuffled_id_reader(bytes.clone()).await;
        assert!(lazy.id_sidecar_serves(&every, "doc_id"));
        assert!(
            lazy.id_sidecar_serves(&every[1..], "doc_id"),
            "one row short of every row, as an allow-set missing a deleted row"
        );
        assert!(lazy.id_sidecar_serves(&every[..half], "doc_id"));
        assert!(!lazy.id_sidecar_serves(&every[..half - 1], "doc_id"));
        assert!(
            !lazy.id_sidecar_serves(&vec![last_row(rows); rows as usize], "doc_id"),
            "as many entries as rows, all one row, is one row"
        );
        assert!(!lazy.id_sidecar_serves(&every, "title"));

        let mut raw = lazy_shuffled_id_reader(bytes.clone()).await;
        raw.id_sidecar = raw.id_sidecar.map(|loc| IdSidecarLocation {
            packed: false,
            ..loc
        });
        assert!(
            !raw.id_sidecar_serves(&every, "doc_id"),
            "a raw sidecar is sixteen bytes a row, more than the column"
        );

        let eager = SuperfileReader::open(bytes.clone()).expect("open");
        assert!(!eager.id_sidecar_serves(&every, "doc_id"));
    }

    /// The last row of a file of `rows` rows.
    fn last_row(rows: u32) -> u32 {
        rows - 1
    }

    /// A source that hands back one byte short of any read starting at `at`,
    /// as a storage backend that clamps a range without an error would.
    struct ShortAt {
        inner: BytesLazyByteSource,
        at: u64,
    }

    #[async_trait]
    impl LazyByteSource for ShortAt {
        fn size(&self) -> u64 {
            self.inner.size()
        }

        async fn range(&self, start: u64, len: u64) -> Result<Bytes, LazyByteSourceError> {
            let bytes = self.inner.range(start, len).await?;
            Ok(match start == self.at {
                true => bytes.slice(..bytes.len() - 1),
                false => bytes,
            })
        }
    }

    /// A sidecar read that comes back short is a failed read, not a damaged
    /// sidecar: it errors as a fetch, leaves the sidecar unmarked, and the
    /// next read tries the sidecar again.
    #[tokio::test]
    async fn a_short_sidecar_read_is_a_failed_fetch_not_a_damaged_sidecar() {
        let (bytes, _) = build_shuffled_id_superfile();
        let loc = lazy_shuffled_id_reader(bytes.clone())
            .await
            .id_sidecar
            .expect("the superfile carries a sidecar");
        let src: Arc<dyn LazyByteSource> = Arc::new(ShortAt {
            inner: BytesLazyByteSource::new(bytes),
            at: loc.offset,
        });
        let lazy = SuperfileReader::open_lazy(src).await.expect("open_lazy");
        for attempt in 0..2 {
            assert!(
                matches!(
                    lazy.fetch_id_sidecar().await,
                    Err(ReadError::RangeFetch {
                        source: LazyByteSourceError::ShortRead { .. },
                        ..
                    })
                ),
                "attempt {attempt}: a short read is a fetch error"
            );
            assert!(!lazy.id_sidecar_broken.load(Ordering::Relaxed));
        }
    }

    /// Rows per row group in the whole-row-group read test: not a divisor
    /// of [`SHUFFLED_ID_ROWS`], so the last row group is short.
    const READ_ROW_GROUP_ROWS: usize = 1_500;

    /// A whole row group reads the same rows, in the same order, as a take
    /// of every row it holds, with the columns in the order asked; a row
    /// group past the last, or a column the file lacks, is an error; and
    /// no column still carries the row count. A column read as views holds
    /// the same strings as `Utf8View`.
    #[test]
    fn a_whole_row_group_reads_what_a_take_of_its_rows_does() {
        let (bytes, _) = build_shuffled_id_superfile_in_row_groups(READ_ROW_GROUP_ROWS);
        let reader = SuperfileReader::open(bytes).expect("open");
        let groups = reader.parquet_metadata().num_row_groups();
        assert_eq!(groups, SHUFFLED_ID_ROWS.div_ceil(READ_ROW_GROUP_ROWS));
        let projection = ["title", "doc_id"];
        let mut start = 0u32;
        for row_group in 0..groups {
            let read = reader
                .read_row_group(row_group, &projection, &[])
                .expect("whole row group");
            let rows: Vec<u32> = (start..start + read.num_rows() as u32).collect();
            let taken = reader
                .take_by_local_doc_ids(&rows, &projection)
                .expect("take");
            assert_eq!(read, taken, "row group {row_group}");

            let viewed = reader
                .read_row_group(row_group, &projection, &["title"])
                .expect("titles as views");
            assert_eq!(viewed.schema().field(0).data_type(), &DataType::Utf8View);
            let titles = cast(viewed.column(0), &DataType::LargeUtf8).expect("cast back");
            assert_eq!(&titles, taken.column(0), "row group {row_group}");
            assert_eq!(viewed.column(1), taken.column(1), "row group {row_group}");
            start += read.num_rows() as u32;
        }
        assert_eq!(start as usize, SHUFFLED_ID_ROWS);

        assert!(matches!(
            reader.read_row_group(groups, &projection, &[]),
            Err(ReadError::Columnar(_))
        ));
        assert!(matches!(
            reader.read_row_group(0, &["nope"], &[]),
            Err(ReadError::UnknownColumn(_))
        ));
        let bare = reader.read_row_group(0, &[], &[]).expect("no column");
        assert_eq!(bare.num_columns(), 0);
        assert_eq!(bare.num_rows(), READ_ROW_GROUP_ROWS);
    }

    /// Rows per row group in the footer-check test, so the file has several.
    const VERIFY_ROW_GROUP_ROWS: usize = 1_250;

    /// The footer holds the sidecar to account: ids that still span the
    /// file's id range but sit in the wrong row group fail the row groups'
    /// `_id` statistics, and ids outside the range fail the range.
    #[test]
    fn verified_ids_hold_the_sidecar_to_the_footer() {
        let (bytes, ids) = build_shuffled_id_superfile_in_row_groups(VERIFY_ROW_GROUP_ROWS);
        let reader = SuperfileReader::open(bytes.clone()).expect("open");
        assert!(reader.parquet_metadata().num_row_groups() > 1);
        let loc = reader.id_sidecar.expect("the superfile carries a sidecar");
        let id_range = (
            *ids.iter().min().expect("rows"),
            *ids.iter().max().expect("rows"),
        );
        let verify = |ids: &[i128]| {
            let raw: Vec<u8> = ids.iter().flat_map(|id| id.to_le_bytes()).collect();
            IdSidecar {
                bytes: Bytes::from(ids::encode_packed(&raw)),
                packed: true,
                n_docs: ids.len() as u64,
            }
            .verified_ids(&reader.parquet_metadata(), "doc_id", id_range)
        };
        assert_eq!(
            loc.slice(&bytes, SHUFFLED_ID_ROWS as u64)
                .verified_ids(&reader.parquet_metadata(), "doc_id", id_range)
                .expect("the written sidecar passes"),
            ids
        );

        // Move the file's highest id into another row group: the span is
        // unchanged, but its own row group's maximum is not.
        let top = ids
            .iter()
            .position(|&id| id == id_range.1)
            .expect("max row");
        let other = match top / VERIFY_ROW_GROUP_ROWS {
            0 => ids.len() - 1,
            _ => 0,
        };
        let mut moved = ids.clone();
        moved.swap(top, other);
        assert!(matches!(verify(&moved), Err(ReadError::MalformedKv(_))));

        let mut outside = ids.clone();
        outside[0] = id_range.1 + 1;
        assert!(matches!(verify(&outside), Err(ReadError::MalformedKv(_))));

        // Without the footer's `_id` statistics, the range alone still
        // catches ids outside it.
        let raw: Vec<u8> = outside.iter().flat_map(|id| id.to_le_bytes()).collect();
        let no_stats = IdSidecar {
            bytes: Bytes::from(ids::encode_packed(&raw)),
            packed: true,
            n_docs: outside.len() as u64,
        }
        .verified_ids(
            &reader.parquet_metadata(),
            "a column with no statistics",
            id_range,
        );
        assert!(matches!(no_stats, Err(ReadError::MalformedKv(_))));
    }

    /// A malformed sidecar location fails an eager open, as it always has, but
    /// only switches the sidecar off on a lazy open: the lazy path uses it as
    /// a shortcut with the Parquet column behind it. A superfile written before
    /// the sidecar existed has none either way.
    #[tokio::test]
    async fn a_malformed_sidecar_location_fails_eager_and_is_ignored_lazily() {
        let lazy =
            |bytes: Bytes| -> Arc<dyn LazyByteSource> { Arc::new(BytesLazyByteSource::new(bytes)) };
        let mut partial = required_kv();
        partial.push((kv::IDS_OFFSET.into(), "0".into()));
        let mut out_of_bounds = required_kv();
        out_of_bounds.push((kv::IDS_OFFSET.into(), u64::MAX.to_string()));
        out_of_bounds.push((kv::IDS_LENGTH.into(), "16".into()));
        for kvs in [partial, out_of_bounds] {
            let bytes = superfile_with_kv(&kvs);
            assert!(matches!(
                SuperfileReader::open(bytes.clone()),
                Err(ReadError::MalformedKv(_))
            ));
            let r = SuperfileReader::open_lazy(lazy(bytes))
                .await
                .expect("a lazy open ignores the location");
            assert!(r.fetch_id_sidecar().await.expect("fetch").is_none());
        }

        let pre_sidecar = superfile_with_kv(&required_kv());
        let r = SuperfileReader::open_lazy(lazy(pre_sidecar))
            .await
            .expect("open_lazy");
        assert!(r.fetch_id_sidecar().await.expect("fetch").is_none());
        assert!(!r.id_sidecar_is_packed());
    }

    /// The raw layout (one little-endian `i128` per doc) decodes by offset; a
    /// doc past the end is the caller's error, and a region shorter than its
    /// doc count is malformed, not misread.
    #[test]
    fn raw_id_sidecar_decodes_by_offset_and_rejects_a_short_region() {
        let ids: Vec<i128> = vec![7, -3, i128::MAX, 0];
        let n_docs = ids.len() as u64;
        let raw: Vec<u8> = ids.iter().flat_map(|id| id.to_le_bytes()).collect();
        let sidecar = IdSidecar {
            bytes: Bytes::from(raw.clone()),
            packed: false,
            n_docs,
        };
        assert_eq!(
            sidecar.ids(&[2, 0, 2]).expect("decode"),
            vec![i128::MAX, 7, i128::MAX]
        );
        assert!(matches!(
            sidecar.ids(&[4]),
            Err(ReadError::DocIdOutOfRange { .. })
        ));

        let short = IdSidecar {
            bytes: Bytes::from(raw[..raw.len() - 1].to_vec()),
            packed: false,
            n_docs,
        };
        assert!(matches!(short.ids(&[0]), Err(ReadError::MalformedKv(_))));
    }

    #[tokio::test]
    async fn open_lazy_round_trips_search_and_blocks_eager_only_paths() {
        // Wrap the whole superfile in a lazy source so the lazy open path
        // runs; eager-only methods must then report LazyReaderUnsupported.
        let bytes = build_simple_fts_only_superfile();
        let src: Arc<dyn LazyByteSource> = Arc::new(BytesLazyByteSource::new(bytes));
        let r = SuperfileReader::open_lazy(src).await.expect("open_lazy");
        assert_eq!(r.n_docs(), 4);
        // parquet_bytes is None on the lazy path.
        assert!(r.parquet_bytes().is_none());
        // FTS search still works (its source travels with the inner reader).
        let hits = r
            .bm25_hits_async("title", "rust", 5, BoolMode::Or)
            .await
            .expect("lazy search");
        assert!(!hits.is_empty());
        // Eager-only row materialization is rejected.
        let err = r
            .take_by_local_doc_ids(&[0], &["doc_id"])
            .expect_err("lazy take rejected");
        assert!(matches!(err, ReadError::LazyReaderUnsupported));
        let err = r.get_record_batch(None).expect_err("lazy batch rejected");
        assert!(matches!(err, ReadError::LazyReaderUnsupported));
        // byte_source returns the underlying lazy source (non-empty).
        assert!(r.byte_source().size() > 0);
    }

    #[test]
    fn slice_or_err_rejects_out_of_range() {
        let bytes = Bytes::from(vec![0u8; 32]);
        let err = slice_or_err(&bytes, 16, 64, "vector").expect_err("out of range");
        assert!(matches!(err, ReadError::MalformedKv(_)));
        // In-range slice succeeds and is zero-copy length-correct.
        let ok = slice_or_err(&bytes, 8, 8, "vector").expect("in range");
        assert_eq!(ok.len(), 8);
    }

    #[test]
    fn helper_present_predicates() {
        use crate::superfile::format::footer::KvMap;
        let mut map = KvMap::new();
        map.insert("a".to_string(), "1".to_string());
        assert!(all_present(&map, &["a"]));
        assert!(!all_present(&map, &["a", "b"]));
        assert!(any_present(&map, &["a", "b"]));
        assert!(!any_present(&map, &["x", "y"]));
        // parse_u64 round-trips a numeric value and errors on garbage.
        map.insert("n".to_string(), "42".to_string());
        assert_eq!(parse_u64(&map, "n").expect("parse"), 42);
        map.insert("bad".to_string(), "notnum".to_string());
        assert!(matches!(
            parse_u64(&map, "bad").expect_err("not a u64"),
            ReadError::MalformedKv(_)
        ));
        assert!(matches!(
            parse_u64(&map, "absent").expect_err("missing"),
            ReadError::MissingKv(_)
        ));
    }

    #[test]
    fn fts_bool_mode_reexport_is_bool_mode() {
        // The crate re-exports BoolMode as FtsBoolMode for convenience.
        let m: FtsBoolMode = FtsBoolMode::And;
        assert_eq!(m, BoolMode::And);
    }

    // ── KV-validation error branches (eager + lazy open paths) ─────────

    /// A complete superfile's worth of bytes whose footer carries only
    /// the caller-supplied `extra_kv`. Reuses the production parquet
    /// encode + splice path so the bytes are a real parquet file; the
    /// missing/garbled `inf.*` keys then drive the open-time validation
    /// branches. No FTS/vector blobs are spliced — every key under test
    /// is hand-supplied through `extra_kv`.
    fn superfile_with_kv(extra_kv: &[(String, String)]) -> Bytes {
        use parquet::basic::Compression;

        use crate::superfile::format::footer::{encode_parquet_body, splice_index_blobs};
        /// One row group; the body is tiny, so a single group is enough.
        const ROW_GROUP_SIZE: usize = 1024;
        let schema = schema_with_text();
        let ids = decimal128_ids(vec![1u64]);
        let title = LargeStringArray::from(vec!["x"]);
        let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(ids), Arc::new(title)])
            .expect("build RecordBatch");
        let body = encode_parquet_body(&schema, &[batch], Compression::SNAPPY, ROW_GROUP_SIZE, &[])
            .expect("encode parquet body");
        // The splice writes region keys itself and drops a caller's, so the
        // malformed ones these tests need are forged onto the footer after.
        let (region, rest): (Vec<_>, Vec<_>) = extra_kv
            .iter()
            .cloned()
            .partition(|(k, _)| kv::REGION_KEYS.contains(&k.as_str()));
        let parts = splice_index_blobs(body, &[], &[], &[], &rest).expect("splice index blobs");
        let region: Vec<(&str, &str)> = region
            .iter()
            .map(|(k, v)| (k.as_str(), v.as_str()))
            .collect();
        with_forged_footer_kv(&parts.bytes, &region)
    }

    /// The five always-required KV entries, with a correct format value
    /// and a current-major version, so a superfile carrying exactly
    /// these passes required-key + version validation and exposes the
    /// remaining (FTS/vector) branches under test.
    fn required_kv() -> Vec<(String, String)> {
        vec![
            (kv::FORMAT.into(), kv::FORMAT_VALUE.into()),
            (kv::FORMAT_VERSION.into(), format::FORMAT_VERSION.into()),
            (kv::ID_COLUMN.into(), "doc_id".into()),
            (kv::N_DOCS.into(), "1".into()),
            (kv::BUILDER.into(), "test".into()),
        ]
    }

    #[test]
    fn open_with_rejects_format_value_mismatch() {
        // Required keys present, but inf.format carries the wrong sentinel.
        let mut kvs = required_kv();
        kvs[0] = (kv::FORMAT.into(), "not-a-superfile".into());
        let bytes = superfile_with_kv(&kvs);
        let err = SuperfileReader::open(bytes).expect_err("expected error");
        assert!(matches!(err, ReadError::MalformedKv(_)));
    }

    #[test]
    fn open_with_rejects_incompatible_version() {
        // A valid semver that parses but whose major differs from ours.
        let mut kvs = required_kv();
        kvs[1] = (kv::FORMAT_VERSION.into(), "9999.0.0".into());
        let bytes = superfile_with_kv(&kvs);
        let err = SuperfileReader::open(bytes).expect_err("expected error");
        assert!(matches!(err, ReadError::UnsupportedVersion(_)));
    }

    #[test]
    fn open_with_rejects_a_format_version_that_does_not_parse() {
        // Not a version at all: a malformed file, not one from another version.
        let mut kvs = required_kv();
        kvs[1] = (kv::FORMAT_VERSION.into(), "not-a-version".into());
        let bytes = superfile_with_kv(&kvs);
        let err = SuperfileReader::open(bytes).expect_err("expected error");
        assert!(
            matches!(&err, ReadError::Malformed(m) if m.contains("not-a-version")),
            "got {err:?}"
        );
    }

    #[test]
    fn open_with_rejects_partial_fts_keys() {
        // Only one of the three all-or-none inf.fts.* keys present.
        let mut kvs = required_kv();
        kvs.push((kv::FTS_OFFSET.into(), "0".into()));
        let bytes = superfile_with_kv(&kvs);
        let err = SuperfileReader::open(bytes).expect_err("expected error");
        assert!(matches!(err, ReadError::MalformedKv(_)));
    }

    #[test]
    fn open_with_rejects_partial_vec_keys() {
        // Only one of the three all-or-none inf.vec.* keys present.
        let mut kvs = required_kv();
        kvs.push((kv::VEC_OFFSET.into(), "0".into()));
        let bytes = superfile_with_kv(&kvs);
        let err = SuperfileReader::open(bytes).expect_err("expected error");
        assert!(matches!(err, ReadError::MalformedKv(_)));
    }

    #[test]
    fn open_rejects_partial_ids_keys() {
        // Only one of the all-or-none inf.ids.* sidecar keys present.
        let mut kvs = required_kv();
        kvs.push((kv::IDS_OFFSET.into(), "0".into()));
        let bytes = superfile_with_kv(&kvs);
        let err = SuperfileReader::open(bytes).expect_err("expected error");
        assert!(matches!(err, ReadError::MalformedKv(_)));
    }

    #[test]
    fn open_rejects_ids_sidecar_length_mismatch() {
        // Sidecar length that isn't 16 x n_docs (n_docs = 1 here) is rejected
        // rather than trusted into an out-of-range slice later.
        let mut kvs = required_kv();
        kvs.push((kv::IDS_OFFSET.into(), "0".into()));
        kvs.push((kv::IDS_LENGTH.into(), "32".into()));
        let bytes = superfile_with_kv(&kvs);
        let err = SuperfileReader::open(bytes).expect_err("expected error");
        assert!(matches!(err, ReadError::MalformedKv(_)));
    }

    #[test]
    fn open_rejects_ids_sidecar_out_of_bounds() {
        // Correct length (16 x 1) but an offset past EOF must be caught at open,
        // not panic on a later slice.
        let mut kvs = required_kv();
        kvs.push((kv::IDS_OFFSET.into(), u64::MAX.to_string()));
        kvs.push((kv::IDS_LENGTH.into(), "16".into()));
        let bytes = superfile_with_kv(&kvs);
        let err = SuperfileReader::open(bytes).expect_err("expected error");
        assert!(matches!(err, ReadError::MalformedKv(_)));
    }

    #[tokio::test]
    async fn open_lazy_rejects_malformed_kvs() {
        // Same crafted-KV bytes, wrapped in a lazy source, must exercise
        // the lazy open path's mirror validation branches.
        let lazy =
            |bytes: Bytes| -> Arc<dyn LazyByteSource> { Arc::new(BytesLazyByteSource::new(bytes)) };

        // Missing a required key (drop inf.n_docs) → MissingKv.
        let mut kvs = required_kv();
        kvs.retain(|(k, _)| k != kv::N_DOCS);
        let err = SuperfileReader::open_lazy(lazy(superfile_with_kv(&kvs)))
            .await
            .expect_err("missing required");
        assert!(matches!(err, ReadError::MissingKv(_)));

        // Wrong format sentinel → MalformedKv.
        let mut kvs = required_kv();
        kvs[0] = (kv::FORMAT.into(), "not-a-superfile".into());
        let err = SuperfileReader::open_lazy(lazy(superfile_with_kv(&kvs)))
            .await
            .expect_err("bad format");
        assert!(matches!(err, ReadError::MalformedKv(_)));

        // Incompatible version → UnsupportedVersion.
        let mut kvs = required_kv();
        kvs[1] = (kv::FORMAT_VERSION.into(), "9999.0.0".into());
        let err = SuperfileReader::open_lazy(lazy(superfile_with_kv(&kvs)))
            .await
            .expect_err("bad version");
        assert!(matches!(err, ReadError::UnsupportedVersion(_)));

        // Partial vec keys → MalformedKv (the lazy partial-vec branch).
        let mut kvs = required_kv();
        kvs.push((kv::VEC_OFFSET.into(), "0".into()));
        let err = SuperfileReader::open_lazy(lazy(superfile_with_kv(&kvs)))
            .await
            .expect_err("partial vec");
        assert!(matches!(err, ReadError::MalformedKv(_)));

        // Partial fts keys → MalformedKv (the lazy partial-fts branch).
        let mut kvs = required_kv();
        kvs.push((kv::FTS_OFFSET.into(), "0".into()));
        let err = SuperfileReader::open_lazy(lazy(superfile_with_kv(&kvs)))
            .await
            .expect_err("partial fts");
        assert!(matches!(err, ReadError::MalformedKv(_)));
    }

    /// A copy checked without its vector blob still has the footer's vector keys checked: partial
    /// keys, or a blob past the end, are refused as a whole-file open refuses them.
    #[test]
    fn a_check_without_vectors_still_checks_the_vector_keys() {
        for (extra, case) in [
            (vec![(kv::VEC_OFFSET, "0")], "partial keys"),
            (
                vec![
                    (kv::VEC_OFFSET, "0"),
                    (kv::VEC_LENGTH, "1000000000"),
                    (kv::VEC_COLUMNS, "[]"),
                ],
                "blob past the end",
            ),
        ] {
            let mut kvs = required_kv();
            kvs.extend(extra.into_iter().map(|(k, v)| (k.into(), v.into())));
            let bytes = superfile_with_kv(&kvs);
            assert!(
                matches!(
                    SuperfileReader::open(bytes.clone()),
                    Err(ReadError::MalformedKv(_))
                ),
                "{case}: a whole-file open refuses it"
            );
            assert!(
                matches!(
                    SuperfileReader::check_without_vectors(bytes),
                    Err(ReadError::MalformedKv(_))
                ),
                "{case}"
            );
        }
    }

    #[tokio::test]
    async fn id_lookup_on_lazy_reader_is_unsupported() {
        // The id scan needs resident bytes; a lazy-opened reader must
        // surface an Io error rather than silently scanning nothing.
        let bytes = build_simple_fts_only_superfile();
        let src: Arc<dyn LazyByteSource> = Arc::new(BytesLazyByteSource::new(bytes));
        let r = SuperfileReader::open_lazy(src).await.expect("open_lazy");
        let err = r.id_lookup_many(&[10]).expect_err("lazy id scan rejected");
        assert!(matches!(err, ReadError::Io(_)));
    }

    #[tokio::test]
    async fn exact_match_with_no_token_candidates_returns_empty() {
        // A value whose tokens are present in the dictionary but never
        // co-occur in one row drives the empty-candidates short-circuit:
        // "rust" (docs 0,2) AND "javascript" (doc 3) ⇒ no candidate row.
        let bytes = build_simple_fts_only_superfile();
        let r = SuperfileReader::open(bytes).expect("open");
        let hits = r
            .exact_match("title", "rust javascript")
            .await
            .expect("exact_match")
            .0;
        assert!(hits.is_empty());
    }

    #[tokio::test]
    async fn exact_match_on_a_column_without_a_full_text_index_errors() {
        // `exact_match` prunes through the column's own term dictionary,
        // so a column with no full-text index — here the Decimal128
        // `doc_id` — is rejected by name rather than failing later on a
        // text downcast that says nothing about the real problem.
        let bytes = build_simple_fts_only_superfile();
        let r = SuperfileReader::open(bytes).expect("open");
        let err = r
            .exact_match("doc_id", "!!!")
            .await
            .expect_err("expected error");
        match err {
            ReadError::Fts(inner) => {
                let rendered = inner.to_string();
                assert!(
                    rendered.contains("doc_id"),
                    "error must name the column: {rendered}"
                );
            }
            other => panic!("expected ReadError::Fts, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn bm25_hits_on_a_column_without_a_full_text_index_errors() {
        // Same rule for the scored path: without an index there is no
        // analyzer to tokenize the query with, so it fails up front
        // rather than after a pass with some other column's analyzer.
        let bytes = build_simple_fts_only_superfile();
        let r = SuperfileReader::open(bytes).expect("open");
        let err = r
            .bm25_hits_async("doc_id", "anything", 10, BoolMode::Or)
            .await
            .expect_err("expected error");
        match err {
            ReadError::Fts(inner) => {
                let rendered = inner.to_string();
                assert!(
                    rendered.contains("doc_id"),
                    "error must name the column: {rendered}"
                );
            }
            other => panic!("expected ReadError::Fts, got {other:?}"),
        }
    }
}
