// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! Node.js bindings for infino (napi-rs).
//!
//! Mirrors the Rust catalog API: `infino.connect(uri)` →
//! `db.createTable(...)` / `db.openTable(...)` / `db.querySql(...)`, and
//! `table.append(...)` / `table.bm25Search(...)` /
//! `table.vectorSearch(...)`. Built standalone — it consumes the core
//! crate's curated public API only (no `test-helpers`), so it is also a
//! public-surface consumer test.
//!
//! ## Sync for v1
//!
//! The surface is synchronous, matching the Rust and Python bindings. A
//! sync native call blocks the libuv thread it runs on (the event loop);
//! a long-running Node server doing S3-backed retrieval should run calls
//! in a `worker_thread`. Async (Promise-returning) methods are an
//! additive follow-up, not v1.
//!
//! ## Arrow interchange
//!
//! Arrow is the logical interchange, but unlike the Python bindings —
//! which get zero-copy pyarrow↔arrow-rs via the Arrow C Data Interface —
//! JS↔Rust has no such free bridge, so bulk data crosses as **Arrow IPC
//! bytes** (a `Buffer`): JS serializes with `tableToIPC`, Rust reads with
//! a `StreamReader` (and the reverse out). Search results come back as
//! plain JS objects `{ id, score }`; query-vector arrays cross as
//! `Float32Array` (by reference, no copy).

use std::collections::HashMap;
use std::io::Cursor;
use std::sync::Arc;
use std::time::Duration;

use arrow::compute::concat_batches;
use arrow::error::ArrowError;
use arrow::ipc::reader::StreamReader;
use arrow::ipc::writer::StreamWriter;
use arrow::ipc::{MessageHeader, root_as_message};
use arrow_array::RecordBatch;
use arrow_schema::{DataType, Schema};
use napi::bindgen_prelude::*;
use napi_derive::napi;

use datafusion::common::DFSchema;
use datafusion::execution::context::SessionContext;
use datafusion::logical_expr::Expr;
use infino::hosted::{
    FindOptions, LoadRequest, PromptCardsOptions, SubAgentOptions, TableCardOptions,
};
use infino::{
    Bm25FieldsOptions, Bm25SearchOptions, BoolMode, ColdFetchMode, CompactionSettings, GcError, IdempotencyToken, InfinoError, Metric, OptimizeError, OptimizeOptions as InfinoOptimizeOptions, RecalibratePolicy, ReindexError, ReindexMode, ReindexOptions as InfinoReindexOptions, SchemaPatch, Stemmer, Stopwords, TokenStatus,
};

// ---------------------------------------------------------------------------
// Error mapping
// ---------------------------------------------------------------------------

/// The rows a JSON array text carries.
fn parse_rows(rows_json: &str) -> Result<Vec<serde_json::Value>> {
    serde_json::from_str::<Vec<serde_json::Value>>(rows_json)
        .map_err(|e| Error::new(Status::InvalidArg, format!("rows: {e}")))
}

/// Map a core [`InfinoError`] to a JS error, mirroring the Python
/// bindings' grouping: not-found vs. bad-argument vs. runtime, plus the
/// connection-memory-budget refusal. The bucket is encoded in the napi
/// [`Status`] (surfaced as `err.code` in JS) and the message is preserved;
/// where several kinds share a `Status`, a message prefix tells them apart
/// (as `NotFound:` does).
//
// TODO: refine into distinct JS `Error` subclasses once the surface settles,
// matching Python's `InfinoError` base + `ConnectionMemoryBudgetError`.
fn map_err(e: InfinoError) -> Error {
    match e {
        InfinoError::NotFound(m) => Error::new(Status::GenericFailure, format!("NotFound: {m}")),
        // Prefixed like `NotFound:` so callers (and, on a hosted connection,
        // the JS wrapper attaching the 409 the API returned) can tell a
        // duplicate create apart from a malformed argument.
        InfinoError::AlreadyExists(m) => {
            Error::new(Status::InvalidArg, format!("AlreadyExists: {m}"))
        }
        // The schema cause is typed on the Rust side, so the variant leads
        // the message here as every other typed cause does: a caller telling
        // a cap breach from a type mismatch reads the name, not the prose.
        InfinoError::Schema(e) => Error::new(Status::InvalidArg, format!("{}: {e}", e.kind())),
        InfinoError::Cardinality(m) | InfinoError::Query(m) => Error::new(Status::InvalidArg, m),
        InfinoError::Io(m) | InfinoError::Backend(m) => Error::new(Status::GenericFailure, m),
        // A recoverable connection-memory-budget refusal. Prefixed with the same
        // name Python raises (`ConnectionMemoryBudgetError`) so the concept reads
        // the same across bindings and a caller can tell it apart to back off.
        InfinoError::OverBudget(m) => Error::new(
            Status::GenericFailure,
            format!("ConnectionMemoryBudgetError: {m}"),
        ),
        // A lost CAS race against a concurrent writer. Retryable, and prefixed
        // with the same name Python raises (`ConflictError`) so a caller can
        // tell it apart and reissue the operation.
        InfinoError::Conflict(m) => {
            Error::new(Status::GenericFailure, format!("ConflictError: {m}"))
        }
        // The hosted service could not be reached or did not answer in time
        // (a broken connection, a request past `requestTimeoutMs`, or a 502,
        // 503 or 504). Transient, and prefixed so a caller can tell it apart
        // and retry.
        InfinoError::Unavailable(m) => {
            Error::new(Status::GenericFailure, format!("Unavailable: {m}"))
        }
        // A valid query using something the engine does not support yet.
        // Prefixed with the variant name, as `NotFound:` is, so a caller can
        // tell it apart from a malformed query.
        InfinoError::Unsupported(m) => {
            Error::new(Status::GenericFailure, format!("Unsupported: {m}"))
        }
        // `InfinoError` is `#[non_exhaustive]`: future variants fall back
        // to a generic runtime error carrying the message.
        other => Error::new(Status::GenericFailure, other.to_string()),
    }
}

fn arrow_err(e: ArrowError) -> Error {
    Error::new(Status::GenericFailure, e.to_string())
}

fn optimize_err(e: OptimizeError) -> Error {
    match e {
        OptimizeError::NoStorage => Error::new(
            Status::InvalidArg,
            "optimize requires durable storage (not memory://)",
        ),
        OptimizeError::Unsupported(m) => {
            Error::new(Status::GenericFailure, format!("Unsupported: {m}"))
        }
        other => Error::new(Status::GenericFailure, other.to_string()),
    }
}

fn gc_err(e: GcError) -> Error {
    match e {
        GcError::NoStorage => Error::new(
            Status::InvalidArg,
            "gc requires durable storage (not memory://)",
        ),
        other => Error::new(Status::GenericFailure, other.to_string()),
    }
}

/// A table without its own storage backend — `memory://`, or a hosted table
/// whose storage the service holds — has nothing a reindex could read or
/// rewrite, so every reindex call refuses it as a bad target rather than
/// reporting an empty, misleadingly current, result.
fn reindex_err(e: ReindexError) -> Error {
    match e {
        ReindexError::NoStorage => Error::new(
            Status::InvalidArg,
            "reindex requires durable storage (not memory:// or a hosted table)",
        ),
        // Another compaction or reindex holds the table's slot. Retryable, and
        // prefixed with the same name Python raises (`AlreadyRunningError`) so
        // a caller can tell it apart from a failed repair and try again later.
        ReindexError::AlreadyRunning => Error::new(
            Status::GenericFailure,
            format!("AlreadyRunningError: {}", ReindexError::AlreadyRunning),
        ),
        // An index this engine cannot read: the caller's to fix, prefixed as
        // `InfinoError::Unsupported` is so one check covers every surface.
        ReindexError::Unsupported(m) => {
            Error::new(Status::GenericFailure, format!("Unsupported: {m}"))
        }
        other => Error::new(Status::GenericFailure, other.to_string()),
    }
}

/// Parse a reindex mode name (`"auto"` / `"rewrite"` / `"reanalyze"`).
fn reindex_mode_from_str(s: &str) -> Result<ReindexMode> {
    match s.to_ascii_lowercase().as_str() {
        "auto" => Ok(ReindexMode::Auto),
        "rewrite" => Ok(ReindexMode::Rewrite),
        "reanalyze" => Ok(ReindexMode::Reanalyze),
        other => Err(Error::new(
            Status::InvalidArg,
            format!("unknown reindex mode {other:?}; use 'auto', 'rewrite', or 'reanalyze'"),
        )),
    }
}

/// The name `reindex_mode_from_str` parses back to the same mode.
fn reindex_mode_name(mode: ReindexMode) -> String {
    match mode {
        ReindexMode::Auto => "auto".into(),
        ReindexMode::Rewrite => "rewrite".into(),
        ReindexMode::Reanalyze => "reanalyze".into(),
        // `ReindexMode` is `#[non_exhaustive]`: a newer mode keeps its own
        // name rather than masquerading as one of the three above.
        other => format!("{other:?}").to_ascii_lowercase(),
    }
}

/// Lower the binding's reindex options onto the engine's, through its
/// builder so every field left unset keeps the engine's default.
fn reindex_options(opts: Option<ReindexOptions>) -> Result<InfinoReindexOptions> {
    let mut out = InfinoReindexOptions::default();
    let Some(o) = opts else {
        return Ok(out);
    };
    if let Some(mode) = o.mode.as_deref() {
        out = out.with_mode(reindex_mode_from_str(mode)?);
    }
    if let Some(ms) = o.stale_seal_timeout_ms {
        let ms = u64::try_from(ms).map_err(|_| {
            Error::new(
                Status::InvalidArg,
                format!("staleSealTimeoutMs must not be negative, got {ms}"),
            )
        })?;
        out = out.with_stale_seal_timeout_ms(ms);
    }
    Ok(out)
}

/// Parse a metric name (`"cosine"` / `"l2sq"` / `"negdot"`).
fn metric_from_str(s: &str) -> Result<Metric> {
    match s.to_ascii_lowercase().as_str() {
        "cosine" => Ok(Metric::Cosine),
        "l2sq" | "l2" => Ok(Metric::L2Sq),
        "negdot" | "dot" => Ok(Metric::NegDot),
        other => Err(Error::new(
            Status::InvalidArg,
            format!("unknown metric {other:?}; use 'cosine', 'l2sq', or 'negdot'"),
        )),
    }
}

/// Parse a stopword-set name. Named built-in sets only; the error names
/// the valid set rather than leaving the caller to guess.
///
/// **Exact match, deliberately not case-folded.** These names are format
/// vocabulary: the engine's own resolver is exact, and a column persists
/// the name it was given. Accepting `"English"` here would mean this
/// binding has a wider vocabulary than the format and must remember to
/// normalize before persisting — a coupling that is one forgotten call
/// away from writing a file the reader refuses. It would also diverge
/// from the python binding, so the same call would work in one and throw
/// in the other.
///
/// The asymmetry decides it: accepting more spellings later is additive,
/// while tightening later breaks every caller who relied on the loose
/// one. (The older `metric` argument *is* case-folded, which is an
/// inconsistency in the other direction — worth reconciling, but not by
/// widening a new surface to match an old one.)
fn stopwords_from_name(s: &str) -> Result<Stopwords> {
    Stopwords::from_name(s).ok_or_else(|| {
        Error::new(
            Status::InvalidArg,
            format!("unknown stopwords {s:?} (valid: \"english\")"),
        )
    })
}

/// Parse a stemmer name. Same exact-match rule as
/// [`stopwords_from_name`], and for the same reasons.
fn stemmer_from_name(s: &str) -> Result<Stemmer> {
    Stemmer::from_name(s).ok_or_else(|| {
        Error::new(
            Status::InvalidArg,
            format!("unknown stemmer {s:?} (valid: \"english\")"),
        )
    })
}

// ---------------------------------------------------------------------------
// Arrow IPC helpers (the JS↔Rust transport)
// ---------------------------------------------------------------------------

/// Read the schema carried by an Arrow IPC stream (JS sends an empty
/// table built with the schema; we only need its schema).
fn read_schema_ipc(bytes: &[u8]) -> Result<Schema> {
    let reader = StreamReader::try_new(Cursor::new(bytes), None).map_err(arrow_err)?;
    Ok(reader.schema().as_ref().clone())
}

/// Read all record batches from an Arrow IPC stream.
///
/// Tolerates one known writer quirk: Apache Arrow JS serializes a Boolean
/// column whose values are all null with a zero-length values buffer (the
/// "fastest path" in its IPC assembler), which arrow-rs rejects during
/// decode ("Need at least N bytes for bitmap in buffers[0]"). The plain
/// decode runs first, so well-formed input never takes the repair path; on
/// failure the stream's bytes are patched (see [`patch_all_null_bool_ipc`])
/// and decoded again with full validation. If that fails too, the original
/// error is the one reported.
fn read_batches_ipc(bytes: &[u8]) -> Result<Vec<RecordBatch>> {
    match read_batches_ipc_strict(bytes) {
        Ok(batches) => Ok(batches),
        Err(strict_err) => match patch_all_null_bool_ipc(bytes) {
            Some(patched) => read_batches_ipc_strict(&patched).map_err(|_| strict_err),
            None => Err(strict_err),
        },
    }
}

/// The plain, fully-validated IPC stream decode.
fn read_batches_ipc_strict(bytes: &[u8]) -> Result<Vec<RecordBatch>> {
    let reader = StreamReader::try_new(Cursor::new(bytes), None).map_err(arrow_err)?;
    let mut batches = Vec::new();
    for batch in reader {
        batches.push(batch.map_err(arrow_err)?);
    }
    Ok(batches)
}

/// The end-of-stream / continuation marker in the Arrow IPC stream format.
const IPC_CONTINUATION: u32 = 0xFFFF_FFFF;
/// Byte width of one flatbuffer `Buffer` entry (i64 offset + i64 length).
const IPC_BUFFER_ENTRY_BYTES: usize = 16;

/// Native memory each live [`Connection`] reports to V8. An open handle owns
/// engine memory the JS heap does not see — a bare connection measured about
/// 24 KiB; this rounds it up.
const CONNECTION_EXTERNAL_BYTES: i64 = 32 * 1024;
/// Native memory each live [`Table`] reports to V8. An open table holds its
/// manifest, schema and index metadata: small hybrid tables measured about
/// 0.3 MiB (500 rows) to 0.7 MiB (2 000 rows, optimized), and it grows with
/// the table. V8 collects once reported external memory has grown by a fixed
/// amount since its last collection, so this sets how many dropped handles
/// can wait for a collection, not a limit on what a table may hold.
const TABLE_EXTERNAL_BYTES: i64 = 512 * 1024;

/// Repair an IPC stream whose all-null Boolean columns arrived with a
/// zero-length values buffer, returning the patched bytes.
///
/// For such a column the validity bitmap is present, correctly sized, and
/// all zeros — exactly the values bitmap we need. So the fix is a pure
/// metadata edit: point the values-buffer entry at the validity buffer's
/// region of the body. Buffer entries are fixed 16-byte structs inline in
/// the flatbuffer, so the rewrite changes no sizes or offsets, and the
/// caller re-runs the fully-validated decode on the result. Returns `None`
/// (leaving the caller's original error to stand) if the stream is
/// malformed, compressed, uses a layout we don't model, or needs no patch.
fn patch_all_null_bool_ipc(bytes: &[u8]) -> Option<Vec<u8>> {
    let schema = read_schema_ipc(bytes).ok()?;
    let mut patched = bytes.to_vec();
    let mut any = false;

    // Walk the encapsulated messages: [continuation][u32 len][metadata][body].
    let mut pos = 0usize;
    while pos + 4 <= bytes.len() {
        let word = u32::from_le_bytes(bytes[pos..pos + 4].try_into().ok()?);
        let (meta_len, meta_start) = if word == IPC_CONTINUATION {
            if pos + 8 > bytes.len() {
                return None;
            }
            let len = u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().ok()?);
            (len as usize, pos + 8)
        } else {
            (word as usize, pos + 4)
        };
        if meta_len == 0 {
            break; // end-of-stream marker
        }
        let meta_end = meta_start.checked_add(meta_len)?;
        let meta = bytes.get(meta_start..meta_end)?;
        let message = root_as_message(meta).ok()?;
        let body_len = usize::try_from(message.bodyLength()).ok()?;

        if message.header_type() == MessageHeader::RecordBatch {
            let batch = message.header_as_record_batch()?;
            if batch.compression().is_some() {
                return None; // entries index compressed frames; don't alias
            }
            let nodes = batch.nodes()?;
            let buffers = batch.buffers()?;

            // Pair nodes with their buffer indices by walking the schema in
            // IPC (depth-first) order, collecting each Boolean node and the
            // index of its values buffer.
            let mut bools: Vec<(usize, usize)> = Vec::new();
            let (mut node_idx, mut buf_idx) = (0usize, 0usize);
            for field in schema.fields() {
                walk_ipc_layout(field.data_type(), &mut node_idx, &mut buf_idx, &mut bools)?;
            }
            if node_idx != nodes.len() || buf_idx != buffers.len() {
                return None; // layout mismatch — don't guess
            }

            for (node_i, values_i) in bools {
                let node = nodes.get(node_i);
                let rows = usize::try_from(node.length()).ok()?;
                let nulls = usize::try_from(node.null_count()).ok()?;
                let values = buffers.get(values_i);
                if rows == 0 || nulls != rows || values.length() != 0 {
                    continue;
                }
                // values_i > 0 always: a Boolean node's validity entry
                // directly precedes its values entry.
                let validity = buffers.get(values_i - 1);
                if usize::try_from(validity.length()).ok()? * 8 < rows {
                    return None; // validity absent/truncated — don't alias
                }
                // Overwrite the values entry (16 bytes, inline in the
                // metadata section of the stream) with the validity entry.
                let entry_pos =
                    (values as *const _ as usize).checked_sub(bytes.as_ptr() as usize)?;
                patched
                    .get_mut(entry_pos..entry_pos + IPC_BUFFER_ENTRY_BYTES)?
                    .copy_from_slice(&validity.0);
                any = true;
            }
        }
        pos = meta_end.checked_add(body_len)?;
    }
    any.then_some(patched)
}

/// Advance the node/buffer cursors across one field of the Arrow IPC
/// record-batch layout, recording each Boolean node's index and the index
/// of its values buffer into `bools`. Returns `None` for a type whose
/// layout we don't model (the caller then abandons the patch).
fn walk_ipc_layout(
    data_type: &DataType,
    node_idx: &mut usize,
    buf_idx: &mut usize,
    bools: &mut Vec<(usize, usize)>,
) -> Option<()> {
    let node = *node_idx;
    *node_idx += 1;
    match data_type {
        DataType::Null => {} // one node, no buffers
        DataType::Boolean => {
            bools.push((node, *buf_idx + 1)); // [validity, values]
            *buf_idx += 2;
        }
        // Fixed-width scalars: [validity, values].
        DataType::Int8
        | DataType::Int16
        | DataType::Int32
        | DataType::Int64
        | DataType::UInt8
        | DataType::UInt16
        | DataType::UInt32
        | DataType::UInt64
        | DataType::Float16
        | DataType::Float32
        | DataType::Float64
        | DataType::Decimal128(_, _)
        | DataType::Decimal256(_, _)
        | DataType::Date32
        | DataType::Date64
        | DataType::Time32(_)
        | DataType::Time64(_)
        | DataType::Timestamp(_, _)
        | DataType::Duration(_)
        | DataType::Interval(_)
        | DataType::FixedSizeBinary(_)
        | DataType::Dictionary(_, _) => *buf_idx += 2, // dictionary: its keys
        // Variable-length binary/strings: [validity, offsets, values].
        DataType::Utf8 | DataType::LargeUtf8 | DataType::Binary | DataType::LargeBinary => {
            *buf_idx += 3
        }
        // Nested with offsets: [validity, offsets] + child.
        DataType::List(field) | DataType::LargeList(field) | DataType::Map(field, _) => {
            *buf_idx += 2;
            walk_ipc_layout(field.data_type(), node_idx, buf_idx, bools)?;
        }
        // Nested without offsets: [validity] + child(ren).
        DataType::FixedSizeList(field, _) => {
            *buf_idx += 1;
            walk_ipc_layout(field.data_type(), node_idx, buf_idx, bools)?;
        }
        DataType::Struct(fields) => {
            *buf_idx += 1;
            for field in fields {
                walk_ipc_layout(field.data_type(), node_idx, buf_idx, bools)?;
            }
        }
        // Views, unions, run-end encoding, …: not modeled here.
        _ => return None,
    }
    Some(())
}

/// Serialize batches to an Arrow IPC stream the JS side reads with
/// `tableFromIPC`. With no batches the stream still carries `schema`, so
/// `Table.schema()` round-trips an empty table with the right schema.
fn write_batches_ipc(schema: &Schema, batches: &[RecordBatch]) -> Result<Buffer> {
    let mut buf: Vec<u8> = Vec::new();
    {
        let mut writer = StreamWriter::try_new(&mut buf, schema).map_err(arrow_err)?;
        for batch in batches {
            writer.write(batch).map_err(arrow_err)?;
        }
        writer.finish().map_err(arrow_err)?;
    }
    Ok(Buffer::from(buf))
}

/// Serialize a query/search result (`Vec<RecordBatch>`) to an Arrow IPC
/// `Buffer`. Schema comes from the first batch, or an empty schema for an
/// empty result. Shared by `query_sql` and the row-returning searches.
fn batches_to_ipc(batches: &[RecordBatch]) -> Result<Buffer> {
    let schema = match batches.first() {
        Some(batch) => batch.schema(),
        None => Arc::new(Schema::empty()),
    };
    write_batches_ipc(schema.as_ref(), batches)
}

/// Parse a cold-fetch-mode string into a [`ColdFetchMode`]. Short aliases
/// (`"hybrid"` / `"range"` / `"lazy"`) are accepted alongside the full names.
fn cold_fetch_from_str(s: &str) -> Result<ColdFetchMode> {
    match s.to_ascii_lowercase().as_str() {
        "hybrid_with_prefetch" | "hybrid" => Ok(ColdFetchMode::HybridWithPrefetch),
        "range_only" | "range" => Ok(ColdFetchMode::RangeOnly),
        "lazy_foreground_with_background_fill" | "lazy" => {
            Ok(ColdFetchMode::LazyForegroundWithBackgroundFill)
        }
        other => Err(Error::new(
            Status::InvalidArg,
            format!(
                "unknown coldFetchMode {other:?}; use 'hybrid_with_prefetch', 'range_only', \
                 or 'lazy_foreground_with_background_fill'"
            ),
        )),
    }
}

/// Parse a boolean-mode string (`"or"` default, or `"and"`).
fn parse_mode(mode: Option<&str>) -> Result<BoolMode> {
    match mode.unwrap_or("or").to_ascii_lowercase().as_str() {
        "or" => Ok(BoolMode::Or),
        "and" => Ok(BoolMode::And),
        other => Err(Error::new(
            Status::InvalidArg,
            format!("mode must be 'or' or 'and', got {other:?}"),
        )),
    }
}

// ---------------------------------------------------------------------------
// Public types
// ---------------------------------------------------------------------------

/// Storage and cache config the `connect` URI can't carry. All fields are
/// optional; omit for local / `memory://` / ambient-credential S3 with no
/// disk cache.
#[napi(object)]
pub struct ConnectOptions {
    /// Credentials/tuning for the URI-selected backend, keyed by
    /// `object_store` config strings (`aws_*` / `azure_*` / `google_*`). An
    /// unknown key is rejected at `connect`.
    pub storage_options: Option<HashMap<String, String>>,
    /// Local disk-cache directory for remote-backed tables.
    pub cache_dir: Option<String>,
    /// Disk-cache budget in bytes (a JS number; up to 2^53).
    pub cache_budget_bytes: Option<f64>,
    /// Per-connection heap budget in bytes (a JS number; up to 2^53). `0` or
    /// omitted measures usage without enforcing. Partly counts the merges
    /// `optimize` runs, and never refuses them.
    pub connection_memory_budget_bytes: Option<f64>,
    /// Cold-miss strategy: `"hybrid_with_prefetch"` | `"range_only"` |
    /// `"lazy_foreground_with_background_fill"`.
    pub cold_fetch_mode: Option<String>,
    /// Probe the object store at `connect` (default `false`). `true` fails
    /// fast on bad credentials instead of on first use.
    pub validate: Option<bool>,
    /// API key for a hosted (`https://<host>/<db>`) connect target, sent as a
    /// bearer credential. Ignored by local backends; falls back to the
    /// `INFINO_API_KEY` environment variable when omitted.
    pub api_key: Option<String>,
    /// Deadline for each request on a hosted connection, in milliseconds,
    /// from connecting to the last byte of the answer. Default 620000.
    pub request_timeout_ms: Option<f64>,
    /// Allow a hosted connect target over plaintext `http://` to a remote
    /// host (default `false`: only loopback). The API key is then sent
    /// unencrypted.
    pub allow_http: Option<bool>,
}

/// Tuning for `optimize`; all fields optional (omitted ⇒ engine default).
#[napi(object)]
pub struct OptimizeOptions {
    /// Cap on the raw input bytes one merge packs, in MB.
    pub max_merge_input_mb: Option<u32>,
    /// Deprecated name of `maxMergeInputMb`; still honoured when the new
    /// field is absent.
    pub max_memory_mb: Option<u32>,
    /// Only compact superfiles below this fill percent (0–100).
    pub min_fill_percent: Option<u32>,
    /// Target merged-superfile size, in MB.
    pub target_superfile_size_mb: Option<u32>,
    /// How old a sealed tombstone sidecar has to be, in milliseconds,
    /// before compaction treats its owner as dead and takes over.
    pub stale_seal_timeout_ms: Option<u32>,
    /// When to recalibrate the vector probe laws (the O(N) query-serving
    /// calibration): `"auto"` (default — only when membership changed or the
    /// rerank pool lags), `"force"` (always), or `"skip"` (never; storage
    /// compaction still runs). Omit for `"auto"`.
    pub recalibrate: Option<String>,
}

/// One clause of `bm25SearchFields`: a query text and the full-text columns
/// it searches.
#[napi(object)]
pub struct FieldClause {
    /// The clause's query text, read as `bm25Search` reads a query.
    pub query: String,
    /// The full-text columns the clause searches.
    pub fields: Vec<String>,
}

/// An idempotency token: `key` alone, or `scope` with `seq` for the
/// `seq`th commit of the writer `scope`.
#[napi(object)]
pub struct IdempotencyTokenInput {
    /// One write, named by an opaque string the caller chooses.
    pub key: Option<String>,
    /// The writer a sequence token belongs to.
    pub scope: Option<String>,
    /// The writer's commit number (a non-negative JS integer, up to 2^53).
    pub seq: Option<i64>,
}

impl IdempotencyTokenInput {
    fn as_token(&self) -> Result<IdempotencyToken<'_>> {
        match (&self.key, &self.scope, self.seq) {
            (Some(key), None, None) => Ok(IdempotencyToken::Key(key)),
            (None, Some(scope), Some(seq)) => {
                let seq = u64::try_from(seq).map_err(|_| {
                    Error::new(
                        Status::InvalidArg,
                        "idempotencyToken: seq must not be negative",
                    )
                })?;
                Ok(IdempotencyToken::Sequence { scope, seq })
            }
            _ => Err(Error::new(
                Status::InvalidArg,
                "idempotencyToken: pass key alone, or scope with seq",
            )),
        }
    }
}

fn token_of(input: &Option<IdempotencyTokenInput>) -> Result<Option<IdempotencyToken<'_>>> {
    input
        .as_ref()
        .map(IdempotencyTokenInput::as_token)
        .transpose()
}

/// Whether the write that carried a token committed.
#[napi(object)]
pub struct IdempotencyTokenStatus {
    /// `"committed"`, `"absent"` (never held, held before `sinceMs`, or the
    /// scope is held at an earlier number), or `"expired"` (retention may
    /// have dropped it after `sinceMs`, so whether it committed is unknown).
    pub status: String,
    /// The manifest the token was recorded in, when committed.
    pub manifest_id: Option<i64>,
    /// When it committed, in milliseconds since the Unix epoch.
    pub committed_ms: Option<i64>,
    /// For a sequence token, the scope's latest committed number, at or
    /// past the one asked about.
    pub seq: Option<i64>,
}

fn status_number(value: u64) -> Result<i64> {
    i64::try_from(value).map_err(|_| {
        Error::new(
            Status::GenericFailure,
            "idempotency status: value out of range",
        )
    })
}

impl TryFrom<TokenStatus> for IdempotencyTokenStatus {
    type Error = Error;

    fn try_from(status: TokenStatus) -> Result<Self> {
        Ok(match status {
            TokenStatus::Committed {
                manifest_id,
                committed_ms,
                seq,
            } => IdempotencyTokenStatus {
                status: "committed".to_owned(),
                manifest_id: Some(status_number(manifest_id)?),
                committed_ms: Some(status_number(committed_ms)?),
                seq: seq.map(status_number).transpose()?,
            },
            TokenStatus::Absent => IdempotencyTokenStatus::without_entry("absent"),
            TokenStatus::Expired => IdempotencyTokenStatus::without_entry("expired"),
        })
    }
}

impl IdempotencyTokenStatus {
    fn without_entry(status: &str) -> Self {
        IdempotencyTokenStatus {
            status: status.to_owned(),
            manifest_id: None,
            committed_ms: None,
            seq: None,
        }
    }
}

/// Row counts from an `update` / `delete`.
#[napi(object)]
pub struct MutationStats {
    /// Rows the predicate matched.
    pub matched: i64,
    /// Rows tombstoned (removed from the live set).
    pub n_tombstoned: i64,
    /// Matched rows that were not found in any live segment.
    pub n_not_found: i64,
}

impl From<infino::MutationStats> for MutationStats {
    fn from(s: infino::MutationStats) -> Self {
        Self {
            matched: s.matched() as i64,
            n_tombstoned: s.n_tombstoned() as i64,
            n_not_found: s.n_not_found() as i64,
        }
    }
}

/// Counts from a `gc` sweep.
#[napi(object)]
pub struct GcReport {
    /// Bytes reclaimed by deleting orphaned objects.
    pub bytes_freed: i64,
    /// Orphaned objects deleted.
    pub objects_deleted: i64,
    /// Objects kept because they are still referenced by the live set.
    pub objects_skipped_live: i64,
    /// Objects kept because they are younger than the grace period.
    pub objects_skipped_too_new: i64,
    /// Objects that failed to delete (left for the next sweep).
    pub delete_errors: i64,
}

impl From<infino::GcReport> for GcReport {
    fn from(r: infino::GcReport) -> Self {
        Self {
            bytes_freed: r.bytes_freed as i64,
            objects_deleted: r.objects_deleted as i64,
            objects_skipped_live: r.objects_skipped_live as i64,
            objects_skipped_too_new: r.objects_skipped_too_new as i64,
            delete_errors: r.delete_errors as i64,
        }
    }
}

/// Options for `reindex`, `reindexPlan` and `indexStaleness`; all fields
/// optional (omitted ⇒ engine default). Repairs the full-text index, the only
/// index with a repair today.
#[napi(object)]
pub struct ReindexOptions {
    /// How much to repair: `"auto"` (default — the cheapest repair that makes
    /// each superfile current), `"rewrite"` (layout only; superfiles whose
    /// terms are stale are left and reported), or `"reanalyze"` (re-tokenize
    /// every stale superfile from its stored text).
    pub mode: Option<String>,
    /// How old a sealed tombstone sidecar has to be, in milliseconds, before a
    /// rewrite takes it over. Omit to use the table's compaction setting.
    // `i64`, not `u32`: a JS number carries any timeout up to 2^53 ms, and a
    // `u32` would wrap the ones past ~49 days instead of passing them on.
    pub stale_seal_timeout_ms: Option<i64>,
}

/// What a `reindex` did.
#[napi(object)]
pub struct ReindexReport {
    /// Superfiles rewritten into the current format.
    pub rewritten: i64,
    /// Superfiles already current when the run planned.
    pub already_current: i64,
    /// Superfiles holding terms from an older analysis that this run's mode
    /// cannot repair (non-zero only under `"rewrite"`).
    pub awaiting_reanalysis: i64,
    /// Stale superfiles another run held; run again to finish them.
    pub held_by_another_run: i64,
    /// Columns whose text was never stored, so no repair can fix their terms;
    /// only re-ingesting them from source can.
    pub unrepairable_columns: Vec<String>,
    /// Superfiles left untouched because their footer places a blob where
    /// the file or its manifest entry contradicts; they need inspection.
    pub inconsistent_footers: Vec<String>,
}

impl From<infino::ReindexReport> for ReindexReport {
    fn from(r: infino::ReindexReport) -> Self {
        Self {
            rewritten: r.rewritten as i64,
            already_current: r.already_current as i64,
            awaiting_reanalysis: r.awaiting_reanalysis as i64,
            held_by_another_run: r.held_by_another_run as i64,
            unrepairable_columns: r.unrepairable_columns,
            inconsistent_footers: ids_to_strings(&r.inconsistent_footers),
        }
    }
}

/// What a `reindex` would do, and what it would cost.
#[napi(object)]
pub struct StalenessReport {
    /// Superfiles in the table, stale or not.
    pub superfiles: i64,
    /// Superfiles whose layout is behind — what `"rewrite"` would rewrite.
    pub needing_rewrite: i64,
    /// Superfiles holding terms from an older analysis, which only
    /// re-analysis repairs.
    pub awaiting_reanalysis: i64,
    /// Live bytes a `"rewrite"` would read and write again.
    pub bytes_to_rewrite: i64,
    /// Columns no repair can fix, because their text was never stored.
    pub unrepairable_columns: Vec<String>,
    /// Superfiles whose footer places a blob where the file or its manifest
    /// entry contradicts. A reindex reports these and never rewrites them.
    pub inconsistent_footers: Vec<String>,
    /// Whether a reindex would do nothing at all.
    pub is_current: bool,
}

impl From<infino::StalenessReport> for StalenessReport {
    fn from(r: infino::StalenessReport) -> Self {
        Self {
            is_current: r.is_current(),
            superfiles: r.superfiles as i64,
            needing_rewrite: r.needing_rewrite as i64,
            awaiting_reanalysis: r.awaiting_reanalysis as i64,
            bytes_to_rewrite: r.bytes_to_rewrite as i64,
            unrepairable_columns: r.unrepairable_columns,
            inconsistent_footers: ids_to_strings(&r.inconsistent_footers),
        }
    }
}

/// Superfile ids as the strings the binding exposes them as.
fn ids_to_strings(ids: &[impl ToString]) -> Vec<String> {
    ids.iter().map(ToString::to_string).collect()
}

/// One superfile a `reindex` would repair, and how.
#[napi(object)]
pub struct PlannedRepair {
    /// The superfile the run reads and replaces.
    pub superfile_id: String,
    /// The repair it gets: `"rewrite"` or `"reanalyze"`, never `"auto"`.
    pub mode: String,
    /// Live bytes in the superfile.
    pub live_bytes: i64,
}

impl From<infino::PlannedRepair> for PlannedRepair {
    fn from(p: infino::PlannedRepair) -> Self {
        Self {
            superfile_id: p.superfile_id.to_string(),
            mode: reindex_mode_name(p.mode),
            live_bytes: p.live_bytes as i64,
        }
    }
}

/// Text-predicate filter for `vectorSearch` — a pushdown pre-filter, not a
/// post-filter: kNN ranks only among rows whose FTS-indexed `column` matches
/// `query`. `mode` is `"or"` (default) or `"and"`.
#[napi(object)]
pub struct VectorFilter {
    /// FTS-indexed column the predicate applies to.
    pub column: String,
    /// Query terms, tokenized by the index tokenizer.
    pub query: String,
    /// Token matching mode: `"or"` (default) or `"and"`.
    pub mode: Option<String>,
}

/// Declares which columns are full-text (BM25) and which are vector (IVF
/// kNN) indexed. Built fluently:
/// `new IndexSpec().fts("body").vector("emb", 384, "cosine")`.
#[napi]
#[derive(Clone, Default)]
pub struct IndexSpec {
    /// One declared FTS column, as its options arrived.
    fts: Vec<FtsDecl>,
    /// `(column, dim, metric)`.
    vectors: Vec<(String, u32, String)>,
    /// `(column, cap)`, the cap `None` when not given.
    json_paths: Vec<(String, Option<u32>)>,
}

/// One declared FTS column: the column name plus the options given for
/// it, with the `Option`s still meaning "not given" so each falls back
/// to the engine's own default rather than one restated here.
#[derive(Clone)]
struct FtsDecl {
    column: String,
    options: FtsOptions,
}

/// Per-column FTS options for `IndexSpec.fts`.
#[napi(object)]
#[derive(Clone, Default)]
pub struct FtsOptions {
    /// Base tokenizer: `"standard"` (the default); `"keyword"`, which
    /// keeps each value as one whole term; `"pattern"`, which splits at
    /// every run of characters outside `[A-Za-z0-9_]` and lowercases, as
    /// Lucene's pattern tokenizer with its default `\W+` does; or
    /// `"split_by_non_alpha"`, for log text, which splits at every ASCII
    /// character outside `[A-Za-z0-9]`, underscore included, and lowercases
    /// ASCII letters, as ClickHouse's `splitByNonAlpha` does; or
    /// `"json_path"`, for a column of JSON documents, which indexes every
    /// node under its path so that `json_contains`, `json_get_str(...) = / IN
    /// / LIKE 'prefix%'` and `text_match(json_get_str(...), ...)` read only
    /// the rows it names, and also holds the `standard` words of the whole
    /// text.
    pub analyzer: Option<String>,
    /// Remove this column's stopwords — the very common words whose
    /// presence says almost nothing about what a document is about.
    /// `"english"` is the only set; omit for none (the default).
    ///
    /// Applies to both sides: the words leave the index and they leave
    /// a query, and each one removed leaves a hole in the token
    /// positions, so an exact phrase still knows the words it matched
    /// were not adjacent in the text. The trade is that once a word is
    /// not indexed, no query can find it — declare it on prose, not on
    /// short identifiers. Recorded with the table and unchangeable
    /// afterwards, since it decides what is in the index: the words it
    /// removed were never written, so changing it means re-ingesting
    /// from the source text. With `stored: false` that text is never
    /// kept, so the combination is permanent.
    pub stopwords: Option<String>,
    /// Reduce this column's words to their stems, so a search for one
    /// inflection finds the others (`running`, `runs`, `run`).
    /// `"english"` is the only stemmer; omit for none (the default).
    ///
    /// Applies to both sides, like `stopwords`. The trade is precision:
    /// stemming conflates words a reader would not, and there is no way
    /// to ask for an unstemmed form on a stemmed column. Recorded with
    /// the table and unchangeable afterwards: a stem is not invertible
    /// — the index holds `run`, never the `running` it came from — so
    /// changing it means re-ingesting from the source text, and with
    /// `stored: false` that text is never kept, making the combination
    /// permanent.
    pub stemmer: Option<String>,
    /// Record token positions, which is what exact phrase queries
    /// (`'"climate policy"'`) need. Default false: positions roughly
    /// double the column's index footprint, so they are a per-column
    /// opt-in. A column without them answers a phrase query with an
    /// error naming the column, never a silent bag-of-words fallback.
    pub positions: Option<bool>,
    /// Keep the raw text in the table (default true). `false` makes the
    /// column index-only: searchable, but the text is never stored, so
    /// it cannot be selected, projected, or filtered on (append/update
    /// batches still carry it).
    pub stored: Option<bool>,
    /// BM25 term-frequency saturation, `> 0`; defaults to 1.2. Recorded
    /// with the table, and the stored score bounds are built with it,
    /// so a search that does not override it pays nothing. Pass with
    /// `b` or not at all.
    pub k1: Option<f64>,
    /// BM25 length normalization, in `[0, 1]`; defaults to 0.75. Pass
    /// with `k1` or not at all.
    pub b: Option<f64>,
}

#[napi]
impl IndexSpec {
    #[napi(constructor)]
    pub fn new() -> Self {
        Self::default()
    }

    /// Mark `column` (a UTF-8 string column, or a list of strings under the
    /// `keyword` analyzer) as full-text indexed, with
    /// optional per-column `options` (stopwords, stemmer, positions,
    /// stored, k1/b).
    #[napi]
    pub fn fts(&self, column: String, options: Option<FtsOptions>) -> Self {
        let mut next = self.clone();
        next.fts.push(FtsDecl {
            column,
            options: options.unwrap_or_default(),
        });
        next
    }

    /// Mark `column` (a `fixed_size_list<float32, dim>`) as vector
    /// indexed. `metric` is `"cosine"` / `"l2sq"` / `"negdot"`. The IVF
    /// centroid count is derived from the data at build time.
    #[napi]
    pub fn vector(&self, column: String, dim: u32, metric: String) -> Self {
        let mut next = self.clone();
        next.vectors.push((column, dim, metric));
        next
    }

    /// Store the paths of `column`, a text column of JSON documents, as
    /// typed columns in every superfile, so that SQL ranges and aggregates
    /// over `json_get_*` read typed values instead of parsing each
    /// document. It composes with a `json_path` full-text index on the
    /// same column, which finds rows by path and value; with both, a field
    /// of the column is searchable by name (`doc.answer.comment`) in
    /// `bm25Search` and the other searches that take a column.
    ///
    /// `cap` is the most paths each superfile types, those the most of its
    /// rows hold; every other path is still read by parsing. It defaults
    /// to 1,024, and `createTable` refuses 0 and anything over 16,384. The
    /// column's text must be stored, and it may carry no vector index.
    #[napi]
    pub fn json_paths(&self, column: String, cap: Option<u32>) -> Self {
        let mut next = self.clone();
        next.json_paths.push((column, cap));
        next
    }
}

impl IndexSpec {
    /// Lower to the core `IndexSpec` builder.
    fn to_rust(&self) -> Result<infino::IndexSpec> {
        let mut spec = infino::IndexSpec::new();
        for FtsDecl { column, options } in &self.fts {
            let FtsOptions {
                analyzer,
                stopwords,
                stemmer,
                positions,
                stored,
                k1,
                b,
            } = options;
            let mut field = infino::FtsField::new(column.clone())
                .positions(positions.unwrap_or(false))
                .stored(stored.unwrap_or(true));
            if let Some(name) = analyzer {
                field = field.analyzer(name.clone());
            }
            if let Some(name) = stopwords {
                field = field.stopwords(stopwords_from_name(name)?);
            }
            if let Some(name) = stemmer {
                field = field.stemmer(stemmer_from_name(name)?);
            }
            // Both or neither: the two parameters interact through the
            // length norm, so half-overriding is a footgun.
            match (k1, b) {
                (Some(k1), Some(b)) => field = field.bm25(*k1 as f32, *b as f32),
                (None, None) => {}
                _ => {
                    return Err(napi::Error::from_reason(
                        "IndexSpec.fts: pass k1 and b together, or neither",
                    ));
                }
            }
            spec = spec.fts(field);
        }
        for (column, dim, metric) in &self.vectors {
            spec = spec.vector(column.clone(), *dim as usize, metric_from_str(metric)?);
        }
        for (column, cap) in &self.json_paths {
            let mut paths = infino::JsonPaths::new(column.clone());
            if let Some(cap) = cap {
                paths = paths.cap(*cap as usize);
            }
            spec = spec.json_paths(paths);
        }
        Ok(spec)
    }
}

/// Open (or create) a catalog rooted at `uri` (local dir, `memory://`, or
/// object-store prefix). Credentials are passed via `options.storageOptions`
/// (the JS-idiomatic form of the Rust `ConnectOptions`). Pass `validate: true`
/// to probe object stores at connect (off by default) so bad credentials fail
/// there rather than on the first table operation.
#[napi]
pub fn connect(env: Env, uri: String, options: Option<ConnectOptions>) -> Result<Connection> {
    let inner = match options {
        None => infino::connect(&uri),
        Some(o) => {
            let mut opts = infino::ConnectOptions::new();
            if let Some(map) = o.storage_options {
                for (key, value) in map {
                    opts = opts.with_storage_option(key, value);
                }
            }
            if let Some(dir) = o.cache_dir {
                opts = opts.with_cache_dir(dir);
            }
            if let Some(bytes) = o.cache_budget_bytes {
                opts = opts.with_cache_budget_bytes(bytes as u64);
            }
            if let Some(bytes) = o.connection_memory_budget_bytes {
                opts = opts.with_connection_memory_budget_bytes(bytes as u64);
            }
            if let Some(mode) = o.cold_fetch_mode {
                opts = opts.with_cold_fetch_mode(cold_fetch_from_str(&mode)?);
            }
            if let Some(v) = o.validate {
                opts = opts.with_validate(v);
            }
            if let Some(key) = o.api_key {
                opts = opts.with_api_key(key);
            }
            if let Some(v) = o.allow_http {
                opts = opts.with_allow_http(v);
            }
            if let Some(ms) = o.request_timeout_ms {
                let timeout = Duration::try_from_secs_f64(ms / 1000.0)
                    .ok()
                    .filter(|d| !d.is_zero())
                    .ok_or_else(|| {
                        Error::new(
                            Status::InvalidArg,
                            format!("requestTimeoutMs must be a positive number, got {ms}"),
                        )
                    })?;
                opts = opts.with_request_timeout(timeout);
            }
            infino::connect_with(&uri, opts)
        }
    }
    .map_err(map_err)?;
    Connection::new(env, inner)
}

/// Infino's build identifier (version + build hash) from the core crate.
/// Re-exported on the JS side as the `BUILDER_ID` string constant.
#[napi]
pub fn builder_id() -> String {
    infino::BUILDER_ID.to_string()
}

/// A catalog connection. `const db = connect(uri)`.
///
/// The engine connection is freed when V8 collects this object, and V8
/// schedules collections by the memory it can see: the native size is
/// reported to it on creation and released on finalize, so dropped handles
/// are collected as their native memory grows, not only when the JS heap
/// does. Node runs the finalizer from the event loop, so a loop that never
/// yields holds every handle it dropped until it does.
#[napi(custom_finalize)]
pub struct Connection {
    inner: infino::Connection,
}

impl Connection {
    fn new(mut env: Env, inner: infino::Connection) -> Result<Self> {
        env.adjust_external_memory(CONNECTION_EXTERNAL_BYTES)?;
        Ok(Connection { inner })
    }
}

impl ObjectFinalize for Connection {
    fn finalize(self, mut env: Env) -> Result<()> {
        env.adjust_external_memory(-CONNECTION_EXTERNAL_BYTES)?;
        Ok(())
    }
}

#[napi]
impl Connection {
    /// Provision the database this connection targets. For a hosted target it
    /// registers the database on the service (throws if it already exists); for
    /// a local backend the catalog root is the database, so this is a no-op
    /// success.
    #[napi]
    pub fn create_database(&self) -> Result<()> {
        self.inner.create_database().map_err(map_err)
    }

    /// Create a table from an Arrow `Schema` (sent as an IPC `Buffer` —
    /// an empty `apache-arrow` table built with the schema) and an
    /// `IndexSpec`.
    #[napi]
    pub fn create_table(
        &self,
        env: Env,
        name: String,
        schema: Buffer,
        indexes: &IndexSpec,
    ) -> Result<Table> {
        let schema = read_schema_ipc(&schema)?;
        let spec = indexes.to_rust()?;
        let inner = self
            .inner
            .create_table(&name, Arc::new(schema), spec)
            .map_err(map_err)?;
        Table::new(env, inner)
    }

    /// Open an existing table by name.
    #[napi]
    pub fn open_table(&self, env: Env, name: String) -> Result<Table> {
        let inner = self.inner.open_table(&name).map_err(map_err)?;
        Table::new(env, inner)
    }

    /// The table's schema document as JSON text, or — with `patch_json`, a
    /// patch in the same shape — the document after merging the patch into
    /// the schema (creating the table when there is none). The JS wrapper
    /// parses the result and stringifies the patch; `expected_schema_id` is
    /// a compare-and-set against the current `schema_id`.
    #[napi]
    pub fn schema(
        &self,
        name: String,
        patch_json: Option<String>,
        expected_schema_id: Option<u32>,
    ) -> Result<String> {
        let doc = match patch_json {
            None => self.inner.schema(&name).map_err(map_err)?,
            Some(text) => {
                let invalid =
                    |e: String| Error::new(Status::InvalidArg, format!("schema patch: {e}"));
                let value: serde_json::Value =
                    serde_json::from_str(&text).map_err(|e| invalid(e.to_string()))?;
                let patch = SchemaPatch::from_json(&value).map_err(invalid)?;
                self.inner
                    .apply_schema(&name, &patch, expected_schema_id)
                    .map_err(map_err)?
            }
        };
        Ok(doc.to_json().to_string())
    }

    /// Drop a table. `purge` defaults to `true`, which also deletes the
    /// table's storage subtree after the catalog commit, reclaiming the bytes;
    /// pass `false` to only unregister it from the catalog and keep the bytes.
    #[napi]
    pub fn drop_table(&self, name: String, purge: Option<bool>) -> Result<()> {
        self.inner
            .drop_table(&name, purge.unwrap_or(true))
            .map_err(map_err)
    }

    /// List the catalog's table names.
    #[napi]
    pub fn list_tables(&self) -> Result<Vec<String>> {
        self.inner.list_tables().map_err(map_err)
    }

    /// Run SQL across the catalog's tables; returns an Arrow IPC `Buffer`
    /// the JS side reads with `tableFromIPC`. Search is available in SQL
    /// via the TVFs, e.g.
    /// `SELECT _id, score FROM bm25_search('docs', 'body', 'q', 10)`.
    /// Read-only, one statement per call: a write throws `InvalidArg`.
    #[napi]
    pub fn query_sql(&self, sql: String) -> Result<Buffer> {
        let batches = self.inner.query_sql(&sql).map_err(map_err)?;
        batches_to_ipc(&batches)
    }

    // --- Preview operations of Infino Cloud -------------------------------
    //
    // Experimental: the signatures may change. Each is available on an
    // Infino Cloud connection only and throws `Unsupported` on a local one.
    // Options, rows and requests arrive as JSON text. Each answer leaves as
    // the JSON text of the service's own body, unchanged: fields this version
    // does not name are kept and fields the service left out are absent. The
    // JS wrapper stringifies and parses.

    /// Find every line of a full-text-indexed column that holds `literal`.
    /// The account needs the agent APIs enabled (403 otherwise).
    #[napi]
    pub fn find(
        &self,
        table: String,
        field: String,
        literal: String,
        options_json: String,
    ) -> Result<String> {
        let options: FindOptions =
            serde_json::from_str(&options_json).map_err(bad_json("find options"))?;
        let found = self
            .inner
            .find_raw(&table, &field, &literal, &options)
            .map_err(map_err)?;
        json_text(serde_json::to_string(&found))
    }

    /// Ask whether rows a statement returned answer a question. The account
    /// needs the agent APIs enabled (403 otherwise).
    #[napi]
    pub fn validate(
        &self,
        table: String,
        field: String,
        statement: String,
        rows_json: String,
        question: Option<String>,
    ) -> Result<String> {
        let rows = parse_rows(&rows_json)?;
        let verdict = self
            .inner
            .validate_raw(&table, &field, &statement, &rows, question.as_deref())
            .map_err(map_err)?;
        json_text(serde_json::to_string(&verdict))
    }

    /// Every join among `tables`, each as a predicate ready for `ON`. The
    /// account needs the agent APIs enabled (403 otherwise).
    #[napi]
    pub fn join_keys(&self, tables: Vec<String>) -> Result<String> {
        let names: Vec<&str> = tables.iter().map(String::as_str).collect();
        let keys = self.inner.join_keys_raw(&names).map_err(map_err)?;
        json_text(serde_json::to_string(&keys))
    }

    /// Read one table's card. The account needs the agent APIs enabled (403
    /// otherwise).
    #[napi]
    pub fn table_card(&self, table: String, options_json: String) -> Result<String> {
        let options: TableCardOptions =
            serde_json::from_str(&options_json).map_err(bad_json("tableCard options"))?;
        let record = self
            .inner
            .table_card_raw(&table, &options)
            .map_err(map_err)?;
        json_text(serde_json::to_string(&record))
    }

    /// Render several tables' cards as one text for a prompt. The account
    /// needs the agent APIs enabled (403 otherwise).
    #[napi]
    pub fn prompt_cards(&self, tables: Vec<String>, options_json: String) -> Result<String> {
        let options: PromptCardsOptions =
            serde_json::from_str(&options_json).map_err(bad_json("promptCards options"))?;
        let names: Vec<&str> = tables.iter().map(String::as_str).collect();
        let cards = self
            .inner
            .prompt_cards_raw(&names, &options)
            .map_err(map_err)?;
        json_text(serde_json::to_string(&cards))
    }

    /// Hand a question to the service's retrieval sub-agent. Each call runs
    /// a model loop billed to the account. The account needs the agent APIs
    /// enabled (403 otherwise).
    #[napi]
    pub fn sub_agent(&self, question: String, options_json: String) -> Result<String> {
        let options: SubAgentOptions =
            serde_json::from_str(&options_json).map_err(bad_json("subAgent options"))?;
        let answer = self
            .inner
            .sub_agent_raw(&question, &options)
            .map_err(map_err)?;
        json_text(serde_json::to_string(&answer))
    }

    /// Expand rows of `table` to the rows of other tables they point at.
    /// Returns results only where the service has a graph for the database.
    /// The account needs the agent APIs enabled (403 otherwise).
    #[napi]
    pub fn graph_expand(
        &self,
        table: String,
        rows_json: String,
        query: Option<String>,
        statement: Option<String>,
    ) -> Result<String> {
        let rows = parse_rows(&rows_json)?;
        let expansion = self
            .inner
            .graph_expand_raw(&table, &rows, query.as_deref(), statement.as_deref())
            .map_err(map_err)?;
        json_text(serde_json::to_string(&expansion))
    }

    /// Run one SQL statement over `facts`. Returns rows only where the
    /// service has a graph for the database. The account needs the agent
    /// APIs enabled (403 otherwise).
    #[napi]
    pub fn graph_facts(&self, sql: String) -> Result<String> {
        let facts = self.inner.graph_facts_raw(&sql).map_err(map_err)?;
        json_text(serde_json::to_string(&facts))
    }

    /// Start a load from a request in the service's shape.
    #[napi]
    pub fn load(&self, request_json: String) -> Result<String> {
        let request: LoadRequest =
            serde_json::from_str(&request_json).map_err(bad_json("load request"))?;
        let submitted = self.inner.load_raw(&request).map_err(map_err)?;
        json_text(serde_json::to_string(&submitted))
    }

    /// Where `table`'s load stands.
    #[napi]
    pub fn load_status(&self, table: String) -> Result<String> {
        let status = self.inner.load_status_raw(&table).map_err(map_err)?;
        json_text(serde_json::to_string(&status))
    }

    /// Where the plan of a load that named no table stands.
    #[napi]
    pub fn load_plan_status(&self, plan: String) -> Result<String> {
        let status = self.inner.load_plan_status_raw(&plan).map_err(map_err)?;
        json_text(serde_json::to_string(&status))
    }

    /// Cancel a running load, or clear the record of one that ended. The
    /// answer is JSON `null` when a record was cleared.
    #[napi]
    pub fn cancel_load(&self, table: String) -> Result<String> {
        let cancelled = self.inner.cancel_load_raw(&table).map_err(map_err)?;
        json_text(serde_json::to_string(&cancelled))
    }

    /// Run a sync pass now on a table loaded with `sync`.
    #[napi]
    pub fn sync(&self, table: String, dry_run: Option<bool>) -> Result<String> {
        let pass = self
            .inner
            .sync_raw(&table, dry_run.unwrap_or(false))
            .map_err(map_err)?;
        json_text(serde_json::to_string(&pass))
    }
}

/// The `InvalidArg` error for JSON an argument's type refuses: a field it
/// does not name, or a value of the wrong kind.
fn bad_json(what: &'static str) -> impl Fn(serde_json::Error) -> Error {
    move |e| Error::new(Status::InvalidArg, format!("{what}: {e}"))
}

/// The service's answer as the JSON text handed to the JS wrapper.
fn json_text(text: serde_json::Result<String>) -> Result<String> {
    text.map_err(|e| Error::new(Status::GenericFailure, e.to_string()))
}

/// A single-table handle. Reports its native size to V8 like [`Connection`].
#[napi(custom_finalize)]
pub struct Table {
    inner: infino::Supertable,
}

impl Table {
    fn new(mut env: Env, inner: infino::Supertable) -> Result<Self> {
        env.adjust_external_memory(TABLE_EXTERNAL_BYTES)?;
        Ok(Table { inner })
    }
}

impl ObjectFinalize for Table {
    fn finalize(self, mut env: Env) -> Result<()> {
        env.adjust_external_memory(-TABLE_EXTERNAL_BYTES)?;
        Ok(())
    }
}

#[napi]
impl Table {
    /// Append data, sent as an Arrow IPC `Buffer` (`tableToIPC` on the JS
    /// side). Durable when this returns — one `append` == one commit ==
    /// one sealed segment, so batch rows per call. Multi-batch streams are
    /// concatenated into one commit; an empty stream is a no-op.
    #[napi]
    pub fn append(
        &self,
        data: Buffer,
        idempotency_token: Option<IdempotencyTokenInput>,
    ) -> Result<()> {
        let token = token_of(&idempotency_token)?;
        let batches = read_batches_ipc(&data)?;
        if batches.is_empty() {
            return Ok(());
        }
        self.inner
            .append(&self.merge_batches(batches)?, token)
            .map_err(map_err)
    }

    /// Append rows given as a JSON array of objects (the text the JS wrapper
    /// produces with `JSON.stringify`): nested objects flatten to dot paths,
    /// arrays become list columns, a key the table has not seen adds a
    /// column typed from its values, and a value whose type disagrees with
    /// the column's is refused.
    #[napi]
    pub fn append_rows(
        &self,
        rows_json: String,
        idempotency_token: Option<IdempotencyTokenInput>,
    ) -> Result<()> {
        let token = token_of(&idempotency_token)?;
        let rows = parse_rows(&rows_json)?;
        if rows.is_empty() {
            return Ok(());
        }
        self.inner.append_rows(&rows, token).map_err(map_err)
    }

    /// `appendRows`, naming the source the rows came from as `appendNamed`
    /// does.
    #[napi]
    pub fn append_rows_named(
        &self,
        rows_json: String,
        source_name: String,
        idempotency_token: Option<IdempotencyTokenInput>,
    ) -> Result<()> {
        let token = token_of(&idempotency_token)?;
        let rows = parse_rows(&rows_json)?;
        if rows.is_empty() {
            return Ok(());
        }
        self.inner
            .append_rows_named(&rows, &source_name, token)
            .map_err(map_err)
    }

    /// `update` with the replacement rows as a JSON array of objects, mapped
    /// as `appendRows` maps them.
    #[napi]
    pub fn update_rows(&self, predicate: String, rows_json: String) -> Result<MutationStats> {
        let expr = self.parse_predicate(&predicate)?;
        let rows = parse_rows(&rows_json)?;
        Ok(self.inner.update_rows(expr, &rows).map_err(map_err)?.into())
    }

    /// `append`, naming the source the rows came from: the superfiles this
    /// commit writes are keyed `data/<stem>-<uuid>.sf.parquet`, with the stem
    /// the key-safe form of `sourceName` (lowercase `[a-z0-9_]`), so a bucket
    /// listing shows where each came from. The table behaves exactly as
    /// after `append`; the name is a label on the object key.
    #[napi]
    pub fn append_named(
        &self,
        data: Buffer,
        source_name: String,
        idempotency_token: Option<IdempotencyTokenInput>,
    ) -> Result<()> {
        let token = token_of(&idempotency_token)?;
        let batches = read_batches_ipc(&data)?;
        if batches.is_empty() {
            return Ok(());
        }
        self.inner
            .append_named(&self.merge_batches(batches)?, &source_name, token)
            .map_err(map_err)
    }

    /// Whether the write that carried `token` committed, as the table holds
    /// it now. `since_ms` is a time, in milliseconds since the Unix epoch,
    /// before the write was first tried.
    #[napi]
    pub fn idempotency_token_status(
        &self,
        token: IdempotencyTokenInput,
        since_ms: i64,
    ) -> Result<IdempotencyTokenStatus> {
        let since_ms = u64::try_from(since_ms)
            .map_err(|_| Error::new(Status::InvalidArg, "sinceMs must not be negative"))?;
        self.inner
            .idempotency_token_status(token.as_token()?, since_ms)
            .map_err(map_err)?
            .try_into()
    }

    /// BM25 search over one FTS column. Returns matching rows as an Arrow
    /// IPC `Buffer` (read with `tableFromIPC`). `mode` is `"or"` (default)
    /// or `"and"`. `projection` selects the returned columns — pass
    /// `["_id", "score"]` for just id + score, or omit for full rows.
    /// `score` is a similarity (higher is better) — opposite direction
    /// from `vectorSearch`'s distance. Fuse with `hybridSearch`.
    ///
    /// `k1` / `b` override the columns' declared BM25 similarity
    /// parameters for this search only — pass both or neither. The
    /// stored score bounds belong to the declared pair, so the reader
    /// corrects them for the difference: results stay exact and only
    /// pruning power is traded, and nothing is rebuilt. A pair you mean
    /// to keep belongs on the column (`IndexSpec.fts`), where the
    /// bounds are built with it and the correction disappears.
    #[napi]
    #[allow(clippy::too_many_arguments)]
    pub fn bm25_search(
        &self,
        column: String,
        query: String,
        k: u32,
        mode: Option<String>,
        projection: Option<Vec<String>>,
        k1: Option<f64>,
        b: Option<f64>,
    ) -> Result<Buffer> {
        let mut opts = Bm25SearchOptions::new().with_mode(parse_mode(mode.as_deref())?);
        opts = match (k1, b) {
            (Some(k1), Some(b)) => opts.with_bm25(k1 as f32, b as f32),
            (None, None) => opts,
            _ => {
                return Err(napi::Error::from_reason(
                    "bm25Search: pass k1 and b together, or neither",
                ));
            }
        };
        let proj: Option<Vec<&str>> = projection
            .as_ref()
            .map(|v| v.iter().map(String::as_str).collect());
        let batches = self
            .inner
            .bm25_search(&column, &query, k as usize, opts, proj.as_deref())
            .map_err(map_err)?;
        batches_to_ipc(&batches)
    }

    /// BM25 over several full-text columns at once, scored *best fields*.
    /// Each clause scores a row by its best column (the largest
    /// `weight × BM25` among the clause's `fields`), and the row's score is
    /// the sum over the clauses it matches: one `dis_max` (tie breaker 0)
    /// per clause, summed, as a multi-field `query_string` or `multi_match`
    /// of type `best_fields` ranks. `mode` is `"or"` (default: a row
    /// matching any clause is a hit) or `"and"` (it must match every
    /// clause), and is also the mode of each clause's bare terms.
    /// `weights` multiplies each named column's scores (1 for a column it
    /// does not name). Returns rows like `bm25Search`, best first, ties by
    /// ascending `_id`.
    #[napi]
    pub fn bm25_search_fields(
        &self,
        clauses: Vec<FieldClause>,
        k: u32,
        mode: Option<String>,
        weights: Option<HashMap<String, f64>>,
        projection: Option<Vec<String>>,
    ) -> Result<Buffer> {
        let mut opts = Bm25FieldsOptions::new().with_mode(parse_mode(mode.as_deref())?);
        for (column, weight) in weights.unwrap_or_default() {
            opts = opts.with_weight(column, weight as f32);
        }
        let clauses: Vec<infino::FieldClause> = clauses
            .into_iter()
            .map(|c| infino::FieldClause::new(c.query, c.fields))
            .collect();
        let proj: Option<Vec<&str>> = projection
            .as_ref()
            .map(|v| v.iter().map(String::as_str).collect());
        let batches = self
            .inner
            .bm25_search_fields(&clauses, k as usize, &opts, proj.as_deref())
            .map_err(map_err)?;
        batches_to_ipc(&batches)
    }

    /// Vector kNN over one vector column. `query` is a `Float32Array`
    /// (crosses by reference — no copy). Returns matching rows as an Arrow
    /// IPC `Buffer` (read with `tableFromIPC`). `projection` selects the
    /// returned columns (`["_id", "score"]` for just id + score, or omit
    /// for full rows). `score` is a distance (`0.0` = perfect match) —
    /// opposite direction from `bm25Search`'s similarity. Fuse with
    /// `hybridSearch`.
    #[napi]
    #[allow(clippy::too_many_arguments)]
    pub fn vector_search(
        &self,
        column: String,
        query: Float32Array,
        k: u32,
        projection: Option<Vec<String>>,
        filter: Option<VectorFilter>,
    ) -> Result<Buffer> {
        // Probe width and rerank budget are engine-decided (drain-time
        // calibration); there is no caller tuning surface.
        // Optional text-predicate filter (pushdown), borrowing the JS object.
        let vfilter = match &filter {
            Some(f) => Some(infino::VectorFilter {
                column: &f.column,
                query: &f.query,
                mode: parse_mode(f.mode.as_deref())?,
            }),
            None => None,
        };
        let proj: Option<Vec<&str>> = projection
            .as_ref()
            .map(|v| v.iter().map(String::as_str).collect());
        let batches = self
            .inner
            .vector_search(
                &column,
                query.as_ref(),
                k as usize,
                vfilter,
                proj.as_deref(),
            )
            .map_err(map_err)?;
        batches_to_ipc(&batches)
    }

    /// Unranked token match over one FTS column — every row whose `column`
    /// matches the query's tokens under `mode` (`"or"` default, `"and"`).
    /// Returns Arrow rows like [`Table::bm25_search`], with `score` = 0.0.
    /// `projection` selects columns (omit for full rows).
    #[napi]
    pub fn token_match(
        &self,
        column: String,
        query: String,
        mode: Option<String>,
        projection: Option<Vec<String>>,
    ) -> Result<Buffer> {
        let mode = parse_mode(mode.as_deref())?;
        let proj: Option<Vec<&str>> = projection
            .as_ref()
            .map(|v| v.iter().map(String::as_str).collect());
        let batches = self
            .inner
            .token_match(&column, &query, mode, proj.as_deref())
            .map_err(map_err)?;
        batches_to_ipc(&batches)
    }

    /// Unranked exact match of `value` against `column`. Returns Arrow rows
    /// like [`Table::bm25_search`], with `score` = 0.0. `projection` selects
    /// columns (omit for full rows).
    #[napi]
    pub fn exact_match(
        &self,
        column: String,
        value: String,
        projection: Option<Vec<String>>,
    ) -> Result<Buffer> {
        let proj: Option<Vec<&str>> = projection
            .as_ref()
            .map(|v| v.iter().map(String::as_str).collect());
        let batches = self
            .inner
            .exact_match(&column, &value, proj.as_deref())
            .map_err(map_err)?;
        batches_to_ipc(&batches)
    }

    /// The first `k` rows by one range-indexed `column`, lowest first, or
    /// highest first with `descending`; rows sharing a value come in `_id`
    /// order and rows without one last. Read from the column's range index.
    /// Returns Arrow rows in that order like [`Table::bm25_search`], with
    /// `score` = 0.0. `projection` selects columns (omit for `_id` + `score`).
    #[napi]
    pub fn sorted_search(
        &self,
        column: String,
        k: u32,
        descending: Option<bool>,
        projection: Option<Vec<String>>,
    ) -> Result<Buffer> {
        let proj: Option<Vec<&str>> = projection
            .as_ref()
            .map(|v| v.iter().map(String::as_str).collect());
        let batches = self
            .inner
            .sorted_search(
                &column,
                descending.unwrap_or(false),
                k as usize,
                proj.as_deref(),
            )
            .map_err(map_err)?;
        batches_to_ipc(&batches)
    }

    /// Count rows matching a BM25 keyword `query` over `column`, without
    /// fetching them. `mode` is `"or"` (default) or `"and"`.
    #[napi]
    pub fn count(&self, column: String, query: String, mode: Option<String>) -> Result<i64> {
        let mode = parse_mode(mode.as_deref())?;
        let n = self.inner.count(&column, &query, mode).map_err(map_err)?;
        Ok(n as i64)
    }

    /// The rows each SQL `predicate` (e.g. `"price > 500"`) holds, one count
    /// per predicate in order; `"true"` counts every row. Counted from the
    /// range index without running a query when each predicate is one range
    /// on one range-indexed column; one aggregate runs otherwise.
    #[napi]
    pub fn count_where(&self, predicates: Vec<String>) -> Result<Vec<i64>> {
        let exprs = predicates
            .iter()
            .map(|predicate| self.parse_predicate(predicate))
            .collect::<Result<Vec<_>>>()?;
        let counts = self.inner.count_where(&exprs).map_err(map_err)?;
        Ok(counts.into_iter().map(|n| n as i64).collect())
    }

    /// `column`'s rows counted per value, as `SELECT column, COUNT(*) ...
    /// GROUP BY column` gives them: Arrow rows of each value and its
    /// `count(*)`, with a null value for the rows that hold none. Read from
    /// the table's statistics when they count every row exactly, without
    /// running a query; the grouped count runs otherwise.
    #[napi]
    pub fn value_counts(&self, column: String) -> Result<Buffer> {
        let batch = self.inner.value_counts(&column).map_err(map_err)?;
        batches_to_ipc(&[batch])
    }

    /// Hybrid BM25 + vector search fused with reciprocal-rank fusion.
    /// `text_column`/`text_query` (under `mode`) drive BM25; `vector_column`/
    /// `vector_query` (a `Float32Array`) drive vector kNN — probe width and
    /// rerank budget are engine-decided. Returns Arrow rows like
    /// [`Table::bm25_search`], with `score` the fused RRF score (higher is
    /// better); `projection` selects columns.
    #[napi]
    #[allow(clippy::too_many_arguments)]
    pub fn hybrid_search(
        &self,
        text_column: String,
        text_query: String,
        vector_column: String,
        vector_query: Float32Array,
        k: u32,
        mode: Option<String>,
        projection: Option<Vec<String>>,
    ) -> Result<Buffer> {
        let mode = parse_mode(mode.as_deref())?;
        let proj: Option<Vec<&str>> = projection
            .as_ref()
            .map(|v| v.iter().map(String::as_str).collect());
        let batches = self
            .inner
            .hybrid_search(
                &text_column,
                &text_query,
                mode,
                &vector_column,
                vector_query.as_ref(),
                k as usize,
                proj.as_deref(),
            )
            .map_err(map_err)?;
        batches_to_ipc(&batches)
    }

    /// Delete every row matching a SQL `predicate` (e.g. `"status = 'spam'"`),
    /// returning the mutation counts. Requires durable storage — a `memory://`
    /// table surfaces a clear error.
    ///
    /// Runs beside appends in flight; waits for another update or delete on
    /// the table to finish, which blocks the JS thread for that long.
    #[napi]
    pub fn delete(&self, predicate: String) -> Result<MutationStats> {
        let expr = self.parse_predicate(&predicate)?;
        Ok(self.inner.delete(expr).map_err(map_err)?.into())
    }

    /// Replace every row matching a SQL `predicate` with `rows` (an Arrow IPC
    /// `Buffer`, like `append`), 1:1 — the matched count must equal the
    /// replacement-row count or the engine errors. Requires durable storage.
    ///
    /// Runs beside appends in flight; waits for another update or delete on
    /// the table to finish, which blocks the JS thread for that long.
    #[napi]
    pub fn update(&self, predicate: String, rows: Buffer) -> Result<MutationStats> {
        let expr = self.parse_predicate(&predicate)?;
        let batches = read_batches_ipc(&rows)?;
        let aligned = if batches.is_empty() {
            RecordBatch::new_empty(self.inner.schema())
        } else {
            self.merge_batches(batches)?
        };
        Ok(self.inner.update(expr, &aligned).map_err(map_err)?.into())
    }

    /// Merge small / underfilled superfiles into larger ones. `settings` tunes
    /// the memory budget, fill threshold, and target size (omit for engine
    /// defaults).
    #[napi]
    pub fn optimize(&self, settings: Option<OptimizeOptions>) -> Result<()> {
        let mut s = CompactionSettings::default();
        if let Some(o) = settings {
            if let Some(v) = o.max_merge_input_mb.or(o.max_memory_mb) {
                s.max_merge_input_mb = v as u64;
            }
            if let Some(v) = o.min_fill_percent {
                s.min_fill_percent = v as u8;
            }
            if let Some(v) = o.target_superfile_size_mb {
                s.target_superfile_size_mb = v as u64;
            }
            if let Some(v) = o.stale_seal_timeout_ms {
                s.stale_seal_timeout_ms = v as u64;
            }
            if let Some(v) = o.recalibrate.as_deref() {
                s.steps.recalibrate = match v.to_ascii_lowercase().as_str() {
                    "auto" => RecalibratePolicy::Auto,
                    "force" => RecalibratePolicy::Force,
                    "skip" => RecalibratePolicy::Skip,
                    _ => {
                        return Err(Error::from_reason(format!(
                            "invalid recalibrate policy {v:?}: expected \"auto\", \"force\", or \"skip\""
                        )));
                    }
                };
            }
        }
        let opts = InfinoOptimizeOptions::compact(s);
        self.inner.optimize(&opts).map_err(optimize_err)
    }

    /// Delete orphaned storage objects left by compaction or interrupted
    /// writes. Only objects older than `graceSecs` (a safety window against
    /// racing readers/writers) are removed. Requires durable storage.
    #[napi]
    pub fn gc(&self, grace_secs: f64) -> Result<GcReport> {
        let grace = Duration::from_secs_f64(grace_secs.max(0.0));
        self.inner.gc(grace).map(GcReport::from).map_err(gc_err)
    }

    /// Repair every superfile whose full-text index is behind what this engine
    /// writes. Rows, their order and their `_id`s are unchanged. Requires
    /// durable storage and takes the table's compaction slot.
    #[napi]
    pub fn reindex(&self, options: Option<ReindexOptions>) -> Result<ReindexReport> {
        let opts = reindex_options(options)?;
        self.inner
            .reindex(&opts)
            .map(ReindexReport::from)
            .map_err(reindex_err)
    }

    /// The superfiles `reindex` would repair under `options`, and the repair
    /// each gets — without repairing anything. Writes nothing.
    #[napi]
    pub fn reindex_plan(&self, options: Option<ReindexOptions>) -> Result<Vec<PlannedRepair>> {
        let opts = reindex_options(options)?;
        self.inner
            .reindex_plan(&opts)
            .map(|plan| plan.into_iter().map(PlannedRepair::from).collect())
            .map_err(reindex_err)
    }

    /// What is behind and what repairing it would cost. Writes nothing.
    #[napi]
    pub fn index_staleness(&self, options: Option<ReindexOptions>) -> Result<StalenessReport> {
        let opts = reindex_options(options)?;
        self.inner
            .index_staleness(&opts)
            .map(StalenessReport::from)
            .map_err(reindex_err)
    }

    /// The user-facing Arrow schema, as an Arrow IPC `Buffer` (an empty
    /// table carrying the schema; read with `tableFromIPC`).
    #[napi]
    pub fn schema(&self) -> Result<Buffer> {
        let declared = self.inner.schema();
        write_batches_ipc(declared.as_ref(), &[])
    }
}

impl Table {
    /// Merge IPC batches into one. The engine brings the result to the
    /// table's shape (a column it does not have joins the schema, an absent
    /// nullable one is null-filled), so nothing is re-wrapped here. Caller
    /// guarantees `batches` is non-empty. Shared by `append` and `update`.
    fn merge_batches(&self, batches: Vec<RecordBatch>) -> Result<RecordBatch> {
        if batches.len() == 1 {
            return Ok(batches.into_iter().next().expect("len == 1"));
        }
        let schema = batches[0].schema();
        concat_batches(&schema, &batches).map_err(arrow_err)
    }

    /// Parse a SQL predicate string into a DataFusion `Expr`, resolved against
    /// the table's schema. Keeps Python and Node on the same predicate model:
    /// a SQL `WHERE`-style string rather than a hand-built expression tree.
    fn parse_predicate(&self, predicate: &str) -> Result<Expr> {
        let df_schema = DFSchema::try_from(self.inner.schema().as_ref().clone())
            .map_err(|e| Error::new(Status::InvalidArg, format!("schema: {e}")))?;
        SessionContext::new()
            .parse_sql_expr(predicate, &df_schema)
            .map_err(|e| {
                Error::new(
                    Status::InvalidArg,
                    format!("invalid predicate {predicate:?}: {e}"),
                )
            })
    }
}
