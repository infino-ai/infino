// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! Python bindings for infino (PyO3 + maturin).
//!
//! Mirrors the Rust catalog API: `infino.connect(uri)` →
//! `db.create_table(...)` / `db.open_table(...)` / `db.query_sql(...)`,
//! and `table.append(...)` / `table.bm25_search(...)` /
//! `table.vector_search(...)`. Arrow is the interchange — schemas and
//! batches cross the boundary as pyarrow objects via the Arrow C Data
//! Interface; search and SQL results come back as pyarrow `Table`s.
//!
//! Sync for v1 (data-science callers expect sync). Built standalone with
//! maturin — it consumes the core crate's curated public API only (no
//! `test-helpers`), so it is also a public-surface consumer test.

use std::collections::{HashMap, HashSet};
use std::ffi::CString;
use std::sync::Arc;
use std::time::Duration;

use arrow::compute::concat_batches;
use arrow::pyarrow::{FromPyArrow, ToPyArrow};
use arrow_array::{Array, Decimal128Array, RecordBatch};
use arrow_schema::Schema;
use datafusion::common::DFSchema;
use datafusion::execution::context::SessionContext;
use datafusion::logical_expr::Expr;
use numpy::{IntoPyArray, PyArrayMethods};
use pyo3::create_exception;
use pyo3::exceptions::{
    PyException, PyKeyError, PyNotImplementedError, PyRuntimeError, PyTypeError, PyValueError,
};
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyDict, PyList, PyModule};

use infino::{
    Bm25FieldsOptions, Bm25SearchOptions, BoolMode, ColdFetchMode, CompactionSettings, ConnectOptions, FieldClause, GcError, IdempotencyToken, InfinoError as CoreError, Metric, OptimizeError, OptimizeOptions, RecalibratePolicy, ReindexError, ReindexMode, ReindexOptions as CoreReindexOptions, SchemaError as SchemaCause, SchemaPatch, Stemmer, Stopwords, TokenStatus, VectorFilter,
};
use infino::hosted::{
    FindOptions, LoadRequest, PromptCardsOptions, SubAgentOptions, TableCardOptions,
};
// Vector tuning knobs are a diagnostic-wheel-only surface; the type is off
// the engine's public API and reachable only under `infino/test-helpers`.
#[cfg(feature = "diagnostics")]
use infino::VectorSearchOptions;

mod bench_serve;

// Typed exception surface for the bindings. `InfinoError` is the base for every
// infino error, so a caller can catch the whole family with one `except` or
// target a specific subclass. Today only the connection-memory-budget refusal
// is typed; the other errors still map to Python builtins and move under this
// base in a later pass.
create_exception!(
    infino,
    InfinoError,
    PyException,
    "Base class for infino's errors. Catch it to handle any infino failure."
);

create_exception!(
    infino,
    ConnectionMemoryBudgetError,
    InfinoError,
    "Raised when an ingest or query would exceed the connection's memory \
     budget (set via `connect(connection_memory_budget_bytes=...)`). It is \
     recoverable: catch it and back off, for example narrow the query, split \
     the ingest, or raise the budget."
);

create_exception!(
    infino,
    ConflictError,
    InfinoError,
    "Raised when a concurrent writer won the commit race (an optimistic \
     compare-and-set precondition failed) and the engine's own retries were \
     exhausted. It is recoverable: nothing partial is visible, so catch it, \
     back off, and reissue the append / update / delete."
);

create_exception!(
    infino,
    UnavailableError,
    InfinoError,
    "Raised when the hosted service could not be reached or did not answer \
     in time: a connection that failed or broke, a request past its \
     `request_timeout`, or a 502, 503 or 504. It says nothing about the \
     request itself, so the same request may succeed later. A write that \
     timed out may still have been committed, so check before reissuing it."
);

create_exception!(
    infino,
    AlreadyRunningError,
    InfinoError,
    "Raised by `reindex` when an `optimize` or another reindex already holds \
     the table. It is recoverable: nothing was changed, so catch it and try \
     again once the other run has finished."
);

create_exception!(
    infino,
    SchemaError,
    PyValueError,
    "Raised when the schema refuses a write: a batch whose types disagree \
     with the table, a row document the mapper cannot map, or a schema \
     change the table will not take. `kind` names the cause (`TypeMismatch`, \
     `FieldCapExceeded`, `SchemaConflict`, …) for code that has to tell one \
     from another; `str(e)` is the message, which names the column, cap or \
     version at fault and is written to be read rather than matched on. \
     \
     Based on `ValueError`, which is what every schema refusal raised before \
     it had a class of its own, so existing `except ValueError` keeps \
     working."
);

/// Map a core engine error to the Python exception the caller sees.
fn py_err(e: CoreError) -> PyErr {
    match e {
        CoreError::NotFound(m) => PyKeyError::new_err(m),
        CoreError::AlreadyExists(m)
        | CoreError::Cardinality(m)
        | CoreError::Config(m)
        | CoreError::Query(m) => PyValueError::new_err(m),
        // The schema cause is typed on the Rust side, so it is typed here
        // too: one class for "the schema refused this", with the variant on
        // `kind` so a caller can tell a cap breach from a type mismatch
        // without reading the prose.
        CoreError::Schema(e) => schema_err(&e),
        CoreError::Io(m) | CoreError::Backend(m) => PyRuntimeError::new_err(m),
        // A connection-memory-budget refusal: recoverable, so raise the typed
        // ConnectionMemoryBudgetError the caller can catch and back off on.
        CoreError::OverBudget(m) => ConnectionMemoryBudgetError::new_err(m),
        // A lost CAS race: retryable
        CoreError::Conflict(m) => ConflictError::new_err(m),
        // The hosted service did not answer: transient, so typed for retry.
        CoreError::Unavailable(m) => UnavailableError::new_err(m),
        // A valid query using something the engine does not support yet.
        CoreError::Unsupported(m) => PyNotImplementedError::new_err(m),
        // The core error is `#[non_exhaustive]`: future variants fall back
        // to a generic runtime error carrying the message.
        other => PyRuntimeError::new_err(other.to_string()),
    }
}

/// A schema refusal as [`SchemaError`], carrying its variant on `kind`.
///
/// Setting the attribute needs the GIL, which every caller of this already
/// holds — it is reached from a `#[pymethods]` body. If attaching it ever
/// fails, the exception is still raised with its message: a missing `kind`
/// is worth less than the error, and losing the error to report a failure to
/// decorate it would be the wrong trade.
fn schema_err(e: &SchemaCause) -> PyErr {
    let err = SchemaError::new_err(e.to_string());
    Python::attach(|py| {
        let _ = err.value(py).setattr("kind", e.kind());
    });
    err
}

fn optimize_err(e: OptimizeError) -> PyErr {
    match e {
        OptimizeError::Unsupported(m) => PyNotImplementedError::new_err(m),
        other => PyRuntimeError::new_err(other.to_string()),
    }
}

fn gc_err(e: GcError) -> PyErr {
    PyRuntimeError::new_err(e.to_string())
}

/// A table without its own storage backend — `memory://`, or a hosted table
/// whose storage the service holds — has nothing a reindex could read or
/// rewrite, so every reindex call refuses it as a bad target rather than
/// reporting an empty, misleadingly current, result.
fn reindex_err(e: ReindexError) -> PyErr {
    match e {
        ReindexError::NoStorage => PyValueError::new_err(
            "reindex requires durable storage (not memory:// or a hosted table)",
        ),
        // Another compaction or reindex holds the table's slot: retryable.
        ReindexError::AlreadyRunning => {
            AlreadyRunningError::new_err(ReindexError::AlreadyRunning.to_string())
        }
        // An index this engine cannot read: raised as `InfinoError::Unsupported` is.
        ReindexError::Unsupported(m) => PyNotImplementedError::new_err(m),
        other => PyRuntimeError::new_err(other.to_string()),
    }
}

/// Parse a reindex mode name (`"auto"` / `"rewrite"` / `"reanalyze"`).
fn reindex_mode_from_str(s: &str) -> PyResult<ReindexMode> {
    match s.to_ascii_lowercase().as_str() {
        "auto" => Ok(ReindexMode::Auto),
        "rewrite" => Ok(ReindexMode::Rewrite),
        "reanalyze" => Ok(ReindexMode::Reanalyze),
        other => Err(PyValueError::new_err(format!(
            "unknown reindex mode {other:?}; use 'auto', 'rewrite', or 'reanalyze'"
        ))),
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

/// Parse a metric name (`"cosine"` / `"l2sq"` / `"negdot"`).
fn metric_from_str(s: &str) -> PyResult<Metric> {
    match s.to_ascii_lowercase().as_str() {
        "cosine" => Ok(Metric::Cosine),
        "l2sq" | "l2" => Ok(Metric::L2Sq),
        "negdot" | "dot" => Ok(Metric::NegDot),
        other => Err(PyValueError::new_err(format!(
            "unknown metric {other:?}; use 'cosine', 'l2sq', or 'negdot'"
        ))),
    }
}

/// Parse a cold-fetch-mode name into its [`ColdFetchMode`].
fn cold_fetch_from_str(s: &str) -> PyResult<ColdFetchMode> {
    match s.to_ascii_lowercase().as_str() {
        "hybrid_with_prefetch" => Ok(ColdFetchMode::HybridWithPrefetch),
        "range_only" => Ok(ColdFetchMode::RangeOnly),
        "lazy_foreground_with_background_fill" => {
            Ok(ColdFetchMode::LazyForegroundWithBackgroundFill)
        }
        other => Err(PyValueError::new_err(format!(
            "unknown cold_fetch_mode {other:?}; use 'hybrid_with_prefetch', \
             'range_only', or 'lazy_foreground_with_background_fill'"
        ))),
    }
}

/// Open a connection to Infino. The `uri` selects the backend: a local path
/// (`"./data"`) or `"memory://"` (embedded), an object-store URI (`"s3://…"` /
/// `"gs://…"` / `"az://…"`, embedded over your bucket), or
/// `"https://<host>/<database>"` for Infino Cloud, the hosted service.
///
/// For a hosted (`https://`) target, authenticate with an API key: pass
/// `api_key=`, or set the `INFINO_API_KEY` environment variable. The
/// storage/cache keyword arguments — `storage_options` (a map of `object_store`
/// config keys, `aws_*` / `azure_*` / `google_*`), `cache_dir`,
/// `cache_budget_bytes`, `cold_fetch_mode`, and `validate` — apply to **local
/// connections only**; Infino Cloud manages storage and ignores them. Pass
/// `validate=True` to probe the object store at connect (off by default) so bad
/// credentials fail there. Omit all for local / `memory://` /
/// ambient-credential object storage.
///
/// `allow_http=True` allows a hosted target over plaintext `http://` to any
/// host (by default only loopback: `localhost`, `127.x`, `[::1]`). The API key is then
/// sent unencrypted, so only use it on a network you trust.
///
/// `request_timeout` (seconds, a hosted connection only) is the deadline of
/// each request, from connecting to the last byte of the answer; past it the
/// call raises `UnavailableError`. The default, 620 s, is a little past the
/// longest a hosted request can run (600 s). A write that times out may still
/// commit, so check before reissuing it.
///
/// `connection_memory_budget_bytes` caps this connection's heap: the memory
/// used to ingest data and run queries over it (keyword, vector, hybrid, or
/// SQL). The merges `optimize` runs are partly counted (their rows, column
/// writers, postings and document order) but never refused, so ingest and
/// queries are refused sooner while one runs; the rest of what merges and
/// `optimize` hold is not counted yet. Crossing it raises
/// `ConnectionMemoryBudgetError` rather than risking an OOM. Separate from
/// `cache_budget_bytes` (the disk cache). Omit or `0` to measure only, never
/// enforce. See <https://infino.ai/docs/guides/storage#connection-memory-budget>.
#[pyfunction]
// Each keyword mirrors a `ConnectOptions` setter; grouping them into a struct
// would just move the surface without simplifying the Python-facing signature.
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (uri, *, storage_options=None, cache_dir=None, cache_budget_bytes=None,
                    connection_memory_budget_bytes=None, cold_fetch_mode=None, validate=None,
                    api_key=None, request_timeout=None, allow_http=None))]
fn connect(
    py: Python<'_>,
    uri: &str,
    storage_options: Option<HashMap<String, String>>,
    cache_dir: Option<String>,
    cache_budget_bytes: Option<u64>,
    connection_memory_budget_bytes: Option<u64>,
    cold_fetch_mode: Option<String>,
    validate: Option<bool>,
    api_key: Option<String>,
    request_timeout: Option<f64>,
    allow_http: Option<bool>,
) -> PyResult<Connection> {
    // Opening a connection can touch object storage; release the GIL so
    // other Python threads run during the (blocking) I/O.
    let inner = py.detach(|| {
        let mut opts = ConnectOptions::new();
        let mut has_options = false;
        if let Some(options) = storage_options {
            for (key, value) in options {
                opts = opts.with_storage_option(key, value);
            }
            has_options = true;
        }
        if let Some(dir) = cache_dir {
            opts = opts.with_cache_dir(dir);
            has_options = true;
        }
        if let Some(bytes) = cache_budget_bytes {
            opts = opts.with_cache_budget_bytes(bytes);
            has_options = true;
        }
        if let Some(bytes) = connection_memory_budget_bytes {
            opts = opts.with_connection_memory_budget_bytes(bytes);
            has_options = true;
        }
        if let Some(mode) = cold_fetch_mode {
            opts = opts.with_cold_fetch_mode(cold_fetch_from_str(&mode)?);
            has_options = true;
        }
        if let Some(v) = validate {
            opts = opts.with_validate(v);
            has_options = true;
        }
        if let Some(key) = api_key {
            opts = opts.with_api_key(key);
            has_options = true;
        }
        if let Some(secs) = request_timeout {
            let timeout = Duration::try_from_secs_f64(secs)
                .ok()
                .filter(|d| !d.is_zero())
                .ok_or_else(|| {
                    PyValueError::new_err(format!(
                        "request_timeout must be a positive number of seconds, got {secs}"
                    ))
                })?;
            opts = opts.with_request_timeout(timeout);
            has_options = true;
        }
        if let Some(v) = allow_http {
            opts = opts.with_allow_http(v);
            has_options = true;
        }
        // Preserve the plain `connect(uri)` path when no options are set.
        if has_options {
            infino::connect_with(uri, opts).map_err(py_err)
        } else {
            infino::connect(uri).map_err(py_err)
        }
    })?;
    Ok(Connection { inner })
}

/// One declared FTS column, as its keyword arguments arrived.
/// `analyzer` `None` means `standard`; `stopwords` / `stemmer` `None`
/// mean no filter; `k1` / `b` `None` mean the standard BM25 pair.
#[derive(Clone)]
struct FtsDecl {
    column: String,
    analyzer: Option<String>,
    stopwords: Option<String>,
    stemmer: Option<String>,
    positions: bool,
    stored: bool,
    k1: Option<f32>,
    b: Option<f32>,
}

/// Resolve the `stopwords=` argument through the engine's own resolver,
/// so this binding's accepted spellings are exactly the format's — see
/// [`Stopwords::from_name`], which is exact and not case-folded.
fn stopwords_from_name(name: &str) -> PyResult<Stopwords> {
    Stopwords::from_name(name).ok_or_else(|| {
        pyo3::exceptions::PyValueError::new_err(format!(
            "IndexSpec.fts: unknown stopwords {name:?} (valid: \"english\")"
        ))
    })
}

/// Resolve the `stemmer=` argument; same rule as
/// [`stopwords_from_name`].
fn stemmer_from_name(name: &str) -> PyResult<Stemmer> {
    Stemmer::from_name(name).ok_or_else(|| {
        pyo3::exceptions::PyValueError::new_err(format!(
            "IndexSpec.fts: unknown stemmer {name:?} (valid: \"english\")"
        ))
    })
}

/// Declares which columns are full-text (BM25) and which are vector
/// (IVF kNN) indexed. Built fluently:
/// `IndexSpec().fts("body").vector("emb", 384, "cosine")`.
#[pyclass(name = "IndexSpec", skip_from_py_object)]
#[derive(Clone, Default)]
struct IndexSpec {
    fts: Vec<FtsDecl>,
    /// `(column, dim, metric)`.
    vectors: Vec<(String, usize, String)>,
    /// `(column, cap)`, the cap `None` when not given.
    json_paths: Vec<(String, Option<usize>)>,
}

#[pymethods]
impl IndexSpec {
    #[new]
    fn new() -> Self {
        Self::default()
    }

    /// Mark `column` (a UTF-8 string column, or a list of strings under the
    /// `keyword` analyzer) as full-text indexed,
    /// tokenized by `analyzer`: `"standard"` (the default), the
    /// Unicode-aware UAX #29 word tokenizer; `"keyword"`, which keeps
    /// each value as one whole term; `"pattern"`, which splits at every
    /// run of characters outside `[A-Za-z0-9_]` and lowercases, as Lucene's
    /// pattern tokenizer with its default `\W+` does; or
    /// `"split_by_non_alpha"`, for log text, which splits at every ASCII
    /// character outside `[A-Za-z0-9]`, underscore included, and lowercases
    /// ASCII letters, as ClickHouse's `splitByNonAlpha` does, so
    /// `send_email` holds `email`; or `"json_path"`, for a column of JSON
    /// documents, which indexes every node under its path so that
    /// `json_contains`, `json_get_str(...) = / IN / LIKE 'prefix%'` and
    /// `text_match(json_get_str(...), ...)` read only the rows it names, and
    /// also holds the `standard` words of the whole text. `keyword`,
    /// `pattern`, `split_by_non_alpha` and `json_path` take no stopwords or
    /// stemmer.
    /// `stored=False` makes the column index-only: searchable, but the
    /// raw text is never kept in the table, so it cannot be selected,
    /// projected, or filtered on (append/update batches still carry it).
    ///
    /// `stopwords="english"` removes the very common words — the ones
    /// whose presence says almost nothing about what a document is
    /// about — from both the index and queries. `stemmer="english"`
    /// reduces words to their stems, so a search for one inflection
    /// finds the others (`running`, `runs`, `run`). Both are off by
    /// default, apply to both sides of the search, and are recorded
    /// with the table: they decide what is in the index, so neither can
    /// be changed afterwards. Each trades something back — once a word
    /// is not indexed no query can find it, and stemming conflates
    /// words a reader would not — so declare them on prose, not on
    /// short identifiers.
    ///
    /// There is no migration: a removed stopword was never written and
    /// a stem is not invertible, so changing either means building a
    /// new table from the source text and re-ingesting. With
    /// `stored=False` that source text is never kept, so the
    /// combination is **permanent** — not even a full rebuild can undo
    /// it.
    ///
    /// `positions=True` records token positions, which is what exact
    /// phrase queries (`'"climate policy"'`) need. Off by default
    /// because positions roughly double the column's index footprint; a
    /// column without them answers a phrase query with an error naming
    /// the column, never a silent bag-of-words fallback.
    ///
    /// `k1` and `b` are the column's BM25 similarity parameters —
    /// term-frequency saturation (`> 0`) and length normalization (in
    /// `[0, 1]`), defaulting to `1.2` and `0.75`. They are recorded
    /// with the table and the stored score bounds are built with them,
    /// so a search that does not override them pays nothing. A search
    /// may still score with a different pair (see `bm25_search`), which
    /// is the shape to reach for while tuning; declare the pair here
    /// once it is settled.
    // `analyzer` keeps its original slot so positional calls still bind.
    // The analysis options sit behind `*`, keyword-only, so a new option
    // can never reposition `stored` / `k1` / `b` for a positional caller.
    #[pyo3(signature = (
        column,
        analyzer = None,
        stored = true,
        k1 = None,
        b = None,
        *,
        stopwords = None,
        stemmer = None,
        positions = false,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn fts(
        &self,
        column: String,
        analyzer: Option<String>,
        stored: bool,
        k1: Option<f32>,
        b: Option<f32>,
        stopwords: Option<String>,
        stemmer: Option<String>,
        positions: bool,
    ) -> Self {
        let mut next = self.clone();
        next.fts.push(FtsDecl {
            column,
            analyzer,
            stopwords,
            stemmer,
            positions,
            stored,
            k1,
            b,
        });
        next
    }

    /// Mark `column` (a `fixed_size_list<float32, dim>`) as vector
    /// indexed. `metric` is `"cosine"` / `"l2sq"` / `"negdot"`. The IVF
    /// centroid count is derived from the data at build time.
    fn vector(&self, column: String, dim: usize, metric: String) -> Self {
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
    /// `bm25_search` and the other searches that take a column.
    ///
    /// `cap` is the most paths each superfile types, those the most of its
    /// rows hold; every other path is still read by parsing. It defaults
    /// to 1,024, and `create_table` refuses 0 and anything over 16,384.
    /// The column's text must be stored, and it may carry no vector index.
    #[pyo3(signature = (column, cap = None))]
    fn json_paths(&self, column: String, cap: Option<usize>) -> Self {
        let mut next = self.clone();
        next.json_paths.push((column, cap));
        next
    }
}

impl IndexSpec {
    /// Lower to the core `IndexSpec` builder.
    fn to_rust(&self) -> PyResult<infino::IndexSpec> {
        let mut spec = infino::IndexSpec::new();
        for decl in &self.fts {
            let FtsDecl {
                column,
                analyzer,
                stopwords,
                stemmer,
                positions,
                stored,
                k1,
                b,
            } = decl;
            let mut field = infino::FtsField::new(column.clone())
                .positions(*positions)
                .stored(*stored);
            if let Some(name) = analyzer {
                field = field.analyzer(name.clone());
            }
            if let Some(name) = stopwords {
                field = field.stopwords(stopwords_from_name(name)?);
            }
            if let Some(name) = stemmer {
                field = field.stemmer(stemmer_from_name(name)?);
            }
            // Both or neither, as at the search surface: the two
            // parameters interact through the length norm, so
            // half-overriding is a footgun rather than a shorthand.
            match (k1, b) {
                (Some(k1), Some(b)) => field = field.bm25(*k1, *b),
                (None, None) => {}
                _ => {
                    return Err(pyo3::exceptions::PyValueError::new_err(
                        "IndexSpec.fts: pass k1 and b together, or neither",
                    ));
                }
            }
            spec = spec.fts(field);
        }
        for (column, dim, metric) in &self.vectors {
            spec = spec.vector(column.clone(), *dim, metric_from_str(metric)?);
        }
        for (column, cap) in &self.json_paths {
            let mut paths = infino::JsonPaths::new(column.clone());
            if let Some(cap) = cap {
                paths = paths.cap(*cap);
            }
            spec = spec.json_paths(paths);
        }
        Ok(spec)
    }
}

/// A catalog connection. `db = infino.connect(uri)`.
#[pyclass]
struct Connection {
    inner: infino::Connection,
}

#[pymethods]
impl Connection {
    /// Provision the database this connection targets. For a hosted target it
    /// registers the database on the service (raises if it already exists); for
    /// a local backend the catalog root is the database, so this is a no-op
    /// success.
    fn create_database(&self, py: Python<'_>) -> PyResult<()> {
        py.detach(|| self.inner.create_database()).map_err(py_err)
    }

    /// Create a table from a pyarrow `Schema` and an `IndexSpec`.
    fn create_table(
        &self,
        py: Python<'_>,
        name: &str,
        schema: &Bound<'_, PyAny>,
        indexes: &IndexSpec,
    ) -> PyResult<Table> {
        // pyarrow conversions touch Python (hold the GIL); the table
        // build commits to storage, so drop the GIL for that part.
        let schema = Arc::new(Schema::from_pyarrow_bound(schema)?);
        let spec = indexes.to_rust()?;
        let inner = py
            .detach(|| self.inner.create_table(name, schema, spec))
            .map_err(py_err)?;
        Ok(Table { inner })
    }

    /// Open an existing table by name.
    fn open_table(&self, py: Python<'_>, name: &str) -> PyResult<Table> {
        let inner = py.detach(|| self.inner.open_table(name)).map_err(py_err)?;
        Ok(Table { inner })
    }

    /// The table's schema document as a `dict`: its fields with ids, types,
    /// nullability and indexes, the field cap, and the `schema_id`. With
    /// `patch` (a `dict` in the same shape), merge it into the schema — or
    /// create the table from it when there is none — and return the document
    /// afterwards. A field is matched by `id` when it carries one and by
    /// `name` otherwise; an unmatched field is added, a different type
    /// changes the column, `dropped: True` retires it, and a field not
    /// mentioned is untouched. `expected_schema_id` is a compare-and-set
    /// against the current `schema_id`.
    #[pyo3(signature = (name, patch=None, expected_schema_id=None))]
    fn schema<'py>(
        &self,
        py: Python<'py>,
        name: &str,
        patch: Option<&Bound<'py, PyAny>>,
        expected_schema_id: Option<u32>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let json = py.import("json")?;
        let doc = match patch {
            None => py.detach(|| self.inner.schema(name)).map_err(py_err)?,
            Some(patch) => {
                let text: String = json.call_method1("dumps", (patch,))?.extract()?;
                let value: serde_json::Value = serde_json::from_str(&text)
                    .map_err(|e| PyValueError::new_err(format!("schema patch: {e}")))?;
                let patch = SchemaPatch::from_json(&value)
                    .map_err(|e| PyValueError::new_err(format!("schema patch: {e}")))?;
                py.detach(|| self.inner.apply_schema(name, &patch, expected_schema_id))
                    .map_err(py_err)?
            }
        };
        json.call_method1("loads", (doc.to_json().to_string(),))
    }

    /// Drop a table. By default (`purge=True`) this also deletes the table's
    /// storage subtree after the catalog commit, reclaiming the bytes. Pass
    /// `purge=False` to unregister the table from the catalog and delete only
    /// its pointer, leaving the rest of its storage in place. Either way, a
    /// handle opened before the drop stops working at its next freshness
    /// check, unless it reads under snapshot consistency.
    #[pyo3(signature = (name, purge=true))]
    fn drop_table(&self, py: Python<'_>, name: &str, purge: bool) -> PyResult<()> {
        py.detach(|| self.inner.drop_table(name, purge))
            .map_err(py_err)
    }

    /// List the catalog's table names.
    fn list_tables(&self, py: Python<'_>) -> PyResult<Vec<String>> {
        py.detach(|| self.inner.list_tables()).map_err(py_err)
    }

    /// Run SQL across the catalog's tables; returns a pyarrow `Table`.
    /// Search is available in SQL via the TVFs, e.g.
    /// `SELECT _id, score FROM bm25_search('docs', 'body', 'q', 10)`.
    /// Read-only, one statement per call: a write raises `ValueError`.
    fn query_sql<'py>(&self, py: Python<'py>, sql: &str) -> PyResult<Bound<'py, PyAny>> {
        let batches = py.detach(|| self.inner.query_sql(sql)).map_err(py_err)?;
        batches_to_pyarrow_table(py, batches)
    }

    // --- Preview operations of Infino Cloud -------------------------------
    //
    // Experimental: the signatures may change. Each is available on an
    // Infino Cloud connection only and raises `NotImplementedError` on a
    // local one. Each returns the parsed JSON body of the service's answer
    // as a `dict`, unchanged: fields this version does not name are kept and
    // fields the service left out are absent.

    /// Find every line of a full-text-indexed column that holds `literal`.
    /// Experimental. Infino Cloud only; the account needs the agent APIs
    /// enabled (the service answers 403 otherwise). The keyword options are
    /// `projection`, `group_by`, `line_base`, `ignore_case`, `limit` and
    /// `rerank` (a dict with `question` and optionally `k`).
    #[pyo3(signature = (table, field, literal, **options))]
    fn find<'py>(
        &self,
        py: Python<'py>,
        table: &str,
        field: &str,
        literal: &str,
        options: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let options: FindOptions =
            serde_json::from_value(options_json(py, options)?).map_err(bad_argument("find", options))?;
        let found = py
            .detach(|| self.inner.find_raw(table, field, literal, &options))
            .map_err(py_err)?;
        json_to_py(py, &found)
    }

    /// Ask whether `rows`, which `statement` returned, answer `question`.
    /// Experimental. Infino Cloud only; the account needs the agent APIs
    /// enabled (the service answers 403 otherwise).
    #[pyo3(signature = (table, field, statement, rows, question=None))]
    fn validate<'py>(
        &self,
        py: Python<'py>,
        table: &str,
        field: &str,
        statement: &str,
        rows: &Bound<'py, PyAny>,
        question: Option<&str>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let rows = rows_from_py(py, rows)?;
        let verdict = py
            .detach(|| {
                self.inner
                    .validate_raw(table, field, statement, &rows, question)
            })
            .map_err(py_err)?;
        json_to_py(py, &verdict)
    }

    /// Every join among `tables`, each as a predicate ready for `ON`.
    /// Experimental. Infino Cloud only; the account needs the agent APIs
    /// enabled (the service answers 403 otherwise).
    fn join_keys<'py>(&self, py: Python<'py>, tables: Vec<String>) -> PyResult<Bound<'py, PyAny>> {
        let names: Vec<&str> = tables.iter().map(String::as_str).collect();
        let keys = py
            .detach(|| self.inner.join_keys_raw(&names))
            .map_err(py_err)?;
        json_to_py(py, &keys)
    }

    /// Read one table's card: its schema with index roles, statistics and
    /// sample rows. Experimental. Infino Cloud only; the account needs the
    /// agent APIs enabled (the service answers 403 otherwise). The keyword
    /// options are `tier`, `question`, `whole`, `families`, `pattern` and
    /// `limit`.
    #[pyo3(signature = (table, **options))]
    fn table_card<'py>(
        &self,
        py: Python<'py>,
        table: &str,
        options: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let options: TableCardOptions = serde_json::from_value(options_json(py, options)?)
            .map_err(bad_argument("table_card", options))?;
        let record = py
            .detach(|| self.inner.table_card_raw(table, &options))
            .map_err(py_err)?;
        json_to_py(py, &record)
    }

    /// Render several tables' cards as one text for a prompt. Experimental.
    /// Infino Cloud only; the account needs the agent APIs enabled (the
    /// service answers 403 otherwise). The keyword options are `tier`,
    /// `question` and `overview`.
    #[pyo3(signature = (tables, **options))]
    fn prompt_cards<'py>(
        &self,
        py: Python<'py>,
        tables: Vec<String>,
        options: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let options: PromptCardsOptions = serde_json::from_value(options_json(py, options)?)
            .map_err(bad_argument("prompt_cards", options))?;
        let names: Vec<&str> = tables.iter().map(String::as_str).collect();
        let cards = py
            .detach(|| self.inner.prompt_cards_raw(&names, &options))
            .map_err(py_err)?;
        json_to_py(py, &cards)
    }

    /// Hand `question` to the service's retrieval sub-agent and get the
    /// facts back. Each call runs a model loop billed to the account.
    /// Experimental. Infino Cloud only; the account needs the agent APIs
    /// enabled (the service answers 403 otherwise). The keyword options are
    /// `table`, `tables`, `projection`, `k`, `answer`, `context`, `facts`,
    /// `include_transcript`, `max_turns`, `max_wall_secs` and `playbook`.
    #[pyo3(signature = (question, **options))]
    fn sub_agent<'py>(
        &self,
        py: Python<'py>,
        question: &str,
        options: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let options: SubAgentOptions = serde_json::from_value(options_json(py, options)?)
            .map_err(bad_argument("sub_agent", options))?;
        let answer = py
            .detach(|| self.inner.sub_agent_raw(question, &options))
            .map_err(py_err)?;
        json_to_py(py, &answer)
    }

    /// Expand `rows` of `table` to the rows of other tables they point at.
    /// Returns results only where the service has a graph for the database.
    /// Experimental. Infino Cloud only; the account needs the agent APIs
    /// enabled (the service answers 403 otherwise).
    #[pyo3(signature = (table, rows, query=None, statement=None))]
    fn graph_expand<'py>(
        &self,
        py: Python<'py>,
        table: &str,
        rows: &Bound<'py, PyAny>,
        query: Option<&str>,
        statement: Option<&str>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let rows = rows_from_py(py, rows)?;
        let expansion = py
            .detach(|| self.inner.graph_expand_raw(table, &rows, query, statement))
            .map_err(py_err)?;
        json_to_py(py, &expansion)
    }

    /// Run one SQL statement over `facts`, the facts the service's
    /// knowledge graph holds. Returns rows only where the service has a
    /// graph for the database. Experimental. Infino Cloud only; the account
    /// needs the agent APIs enabled (the service answers 403 otherwise).
    fn graph_facts<'py>(&self, py: Python<'py>, sql: &str) -> PyResult<Bound<'py, PyAny>> {
        let facts = py
            .detach(|| self.inner.graph_facts_raw(sql))
            .map_err(py_err)?;
        json_to_py(py, &facts)
    }

    /// Start a load: the service reads the files at the request's `source`
    /// and writes their rows into a table. `request` is a dict in the
    /// service's shape; only `source` is required. Experimental. Infino
    /// Cloud only.
    fn load<'py>(
        &self,
        py: Python<'py>,
        request: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let request: LoadRequest = serde_json::from_value(py_to_json(py, request)?)
            .map_err(bad_argument("load", None))?;
        let submitted = py
            .detach(|| self.inner.load_raw(&request))
            .map_err(py_err)?;
        json_to_py(py, &submitted)
    }

    /// Where `table`'s load stands. Experimental. Infino Cloud only.
    fn load_status<'py>(&self, py: Python<'py>, table: &str) -> PyResult<Bound<'py, PyAny>> {
        let status = py
            .detach(|| self.inner.load_status_raw(table))
            .map_err(py_err)?;
        json_to_py(py, &status)
    }

    /// Where the plan of a load that named no table stands. Experimental.
    /// Infino Cloud only.
    fn load_plan_status<'py>(&self, py: Python<'py>, plan: &str) -> PyResult<Bound<'py, PyAny>> {
        let status = py
            .detach(|| self.inner.load_plan_status_raw(plan))
            .map_err(py_err)?;
        json_to_py(py, &status)
    }

    /// Cancel `table`'s load when it is running, or clear its record when it
    /// has ended. Returns the load being cancelled, or `None` when a record
    /// was cleared. Experimental. Infino Cloud only.
    fn cancel_load<'py>(&self, py: Python<'py>, table: &str) -> PyResult<Bound<'py, PyAny>> {
        let cancelled = py
            .detach(|| self.inner.cancel_load_raw(table))
            .map_err(py_err)?;
        // No body: the record of a load that had ended was cleared.
        json_to_py(py, &cancelled.unwrap_or(serde_json::Value::Null))
    }

    /// Bring a table loaded with `sync` back in line with its source now.
    /// With `dry_run`, report the files that changed and apply nothing.
    /// Experimental. Infino Cloud only.
    #[pyo3(signature = (table, dry_run=false))]
    fn sync<'py>(
        &self,
        py: Python<'py>,
        table: &str,
        dry_run: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let pass = py
            .detach(|| self.inner.sync_raw(table, dry_run))
            .map_err(py_err)?;
        json_to_py(py, &pass)
    }
}

/// A Python object as JSON, through Python's own `json` module.
fn py_to_json(py: Python<'_>, obj: &Bound<'_, PyAny>) -> PyResult<serde_json::Value> {
    let text: String = py.import("json")?.call_method1("dumps", (obj,))?.extract()?;
    serde_json::from_str(&text).map_err(|e| PyValueError::new_err(e.to_string()))
}

/// The service's answer as a Python object, through Python's `json` module:
/// every field it carried and none added.
fn json_to_py<'py>(py: Python<'py>, value: &serde_json::Value) -> PyResult<Bound<'py, PyAny>> {
    py.import("json")?
        .call_method1("loads", (value.to_string(),))
}

/// A list of row dicts as JSON documents.
fn rows_from_py(py: Python<'_>, rows: &Bound<'_, PyAny>) -> PyResult<Vec<serde_json::Value>> {
    match py_to_json(py, rows)? {
        serde_json::Value::Array(rows) => Ok(rows),
        _ => Err(PyValueError::new_err("rows must be a list of dicts")),
    }
}

/// A preview operation's keyword options as the JSON its options type reads.
fn options_json(
    py: Python<'_>,
    options: Option<&Bound<'_, PyDict>>,
) -> PyResult<serde_json::Value> {
    match options {
        Some(options) => py_to_json(py, options.as_any()),
        None => Ok(serde_json::Value::Object(serde_json::Map::new())),
    }
}

/// The error for an argument of `op` its type refuses. A keyword `op` does
/// not take is a `TypeError`, as it is for any Python function; a value of
/// the wrong kind, or a key a nested dict does not take, is a `ValueError`.
fn bad_argument<'a>(
    op: &'static str,
    keywords: Option<&'a Bound<'_, PyDict>>,
) -> impl Fn(serde_json::Error) -> PyErr + 'a {
    move |e| {
        let message = e.to_string();
        let unknown = message
            .strip_prefix("unknown field `")
            .and_then(|rest| rest.split_once('`'))
            .map(|(name, _)| name)
            .filter(|name| keywords.is_some_and(|k| k.contains(name).unwrap_or(false)));
        match unknown {
            Some(name) => PyTypeError::new_err(format!(
                "{op}() got an unexpected keyword argument '{name}'"
            )),
            None => PyValueError::new_err(format!("{op}: {message}")),
        }
    }
}

/// Row counts returned by `update` / `delete`.
#[pyclass(name = "MutationStats", frozen)]
struct MutationStats {
    #[pyo3(get)]
    matched: usize,
    #[pyo3(get)]
    n_tombstoned: usize,
    #[pyo3(get)]
    n_not_found: usize,
}

impl MutationStats {
    fn from_core(s: &infino::MutationStats) -> Self {
        Self {
            matched: s.matched(),
            n_tombstoned: s.n_tombstoned(),
            n_not_found: s.n_not_found(),
        }
    }
}

#[pymethods]
impl MutationStats {
    fn __repr__(&self) -> String {
        format!(
            "MutationStats(matched={}, n_tombstoned={}, n_not_found={})",
            self.matched, self.n_tombstoned, self.n_not_found
        )
    }
}

#[pyclass(name = "GcReport", frozen)]
struct GcReport {
    #[pyo3(get)]
    bytes_freed: u64,
    #[pyo3(get)]
    objects_deleted: u64,
    #[pyo3(get)]
    objects_skipped_live: u64,
    #[pyo3(get)]
    objects_skipped_too_new: u64,
    #[pyo3(get)]
    delete_errors: u64,
}

impl GcReport {
    fn from_core(r: &infino::GcReport) -> Self {
        Self {
            bytes_freed: r.bytes_freed,
            objects_deleted: r.objects_deleted,
            objects_skipped_live: r.objects_skipped_live,
            objects_skipped_too_new: r.objects_skipped_too_new,
            delete_errors: r.delete_errors,
        }
    }
}

#[pymethods]
impl GcReport {
    fn __repr__(&self) -> String {
        format!(
            "GcReport(bytes_freed={}, objects_deleted={}, objects_skipped_live={}, \
             objects_skipped_too_new={}, delete_errors={})",
            self.bytes_freed,
            self.objects_deleted,
            self.objects_skipped_live,
            self.objects_skipped_too_new,
            self.delete_errors,
        )
    }
}

/// Tuning for `optimize`; omitted fields fall back to engine defaults.
#[pyclass(name = "OptimizeOptions", skip_from_py_object)]
#[derive(Clone, Default)]
struct CompactOptions {
    max_merge_input_mb: Option<u64>,
    /// Deprecated name of `max_merge_input_mb`; honoured when that is absent.
    max_memory_mb: Option<u64>,
    min_fill_percent: Option<u8>,
    target_superfile_size_mb: Option<u64>,
    stale_seal_timeout_ms: Option<u64>,
    recalibrate: Option<String>,
}

#[pymethods]
impl CompactOptions {
    #[new]
    #[pyo3(signature = (*, max_merge_input_mb=None, min_fill_percent=None, target_superfile_size_mb=None, stale_seal_timeout_ms=None, recalibrate=None, max_memory_mb=None))]
    fn new(
        max_merge_input_mb: Option<u64>,
        min_fill_percent: Option<u8>,
        target_superfile_size_mb: Option<u64>,
        stale_seal_timeout_ms: Option<u64>,
        recalibrate: Option<String>,
        max_memory_mb: Option<u64>,
    ) -> Self {
        Self {
            max_merge_input_mb,
            max_memory_mb,
            min_fill_percent,
            target_superfile_size_mb,
            stale_seal_timeout_ms,
            recalibrate,
        }
    }
}

/// Options for `reindex`, `reindex_plan` and `index_staleness`; omitted
/// fields fall back to engine defaults. Repairs the full-text index, the only
/// index with a repair today.
#[pyclass(name = "ReindexOptions", skip_from_py_object)]
#[derive(Clone, Default)]
struct ReindexOptions {
    mode: Option<String>,
    stale_seal_timeout_ms: Option<u64>,
}

#[pymethods]
impl ReindexOptions {
    #[new]
    #[pyo3(signature = (*, mode=None, stale_seal_timeout_ms=None))]
    fn new(mode: Option<String>, stale_seal_timeout_ms: Option<u64>) -> Self {
        Self {
            mode,
            stale_seal_timeout_ms,
        }
    }
}

impl ReindexOptions {
    /// Lower onto the engine's options through its builder, so every field
    /// left unset keeps the engine's default.
    fn to_core(&self) -> PyResult<CoreReindexOptions> {
        let mut out = CoreReindexOptions::default();
        if let Some(mode) = self.mode.as_deref() {
            out = out.with_mode(reindex_mode_from_str(mode)?);
        }
        if let Some(ms) = self.stale_seal_timeout_ms {
            out = out.with_stale_seal_timeout_ms(ms);
        }
        Ok(out)
    }
}

/// Lower an optional binding options object, defaulting when absent.
fn core_reindex_options(options: Option<&ReindexOptions>) -> PyResult<CoreReindexOptions> {
    options.map_or_else(
        || Ok(CoreReindexOptions::default()),
        ReindexOptions::to_core,
    )
}

/// What a `reindex` did.
#[pyclass(name = "ReindexReport", frozen)]
struct ReindexReport {
    #[pyo3(get)]
    rewritten: usize,
    #[pyo3(get)]
    already_current: usize,
    #[pyo3(get)]
    awaiting_reanalysis: usize,
    #[pyo3(get)]
    held_by_another_run: usize,
    #[pyo3(get)]
    unrepairable_columns: Vec<String>,
    #[pyo3(get)]
    inconsistent_footers: Vec<String>,
}

impl ReindexReport {
    fn from_core(r: infino::ReindexReport) -> Self {
        Self {
            rewritten: r.rewritten,
            already_current: r.already_current,
            awaiting_reanalysis: r.awaiting_reanalysis,
            held_by_another_run: r.held_by_another_run,
            unrepairable_columns: r.unrepairable_columns,
            inconsistent_footers: ids_to_strings(&r.inconsistent_footers),
        }
    }
}

#[pymethods]
impl ReindexReport {
    fn __repr__(&self) -> String {
        format!(
            "ReindexReport(rewritten={}, already_current={}, awaiting_reanalysis={}, \
             held_by_another_run={}, unrepairable_columns={:?}, inconsistent_footers={:?})",
            self.rewritten,
            self.already_current,
            self.awaiting_reanalysis,
            self.held_by_another_run,
            self.unrepairable_columns,
            self.inconsistent_footers,
        )
    }
}

/// What a `reindex` would do, and what it would cost.
#[pyclass(name = "StalenessReport", frozen)]
struct StalenessReport {
    #[pyo3(get)]
    superfiles: usize,
    #[pyo3(get)]
    needing_rewrite: usize,
    #[pyo3(get)]
    awaiting_reanalysis: usize,
    #[pyo3(get)]
    bytes_to_rewrite: u64,
    #[pyo3(get)]
    unrepairable_columns: Vec<String>,
    #[pyo3(get)]
    inconsistent_footers: Vec<String>,
    #[pyo3(get)]
    is_current: bool,
}

impl StalenessReport {
    fn from_core(r: infino::StalenessReport) -> Self {
        Self {
            is_current: r.is_current(),
            superfiles: r.superfiles,
            needing_rewrite: r.needing_rewrite,
            awaiting_reanalysis: r.awaiting_reanalysis,
            bytes_to_rewrite: r.bytes_to_rewrite,
            unrepairable_columns: r.unrepairable_columns,
            inconsistent_footers: ids_to_strings(&r.inconsistent_footers),
        }
    }
}

/// Superfile ids as the strings the binding exposes them as.
fn ids_to_strings(ids: &[impl ToString]) -> Vec<String> {
    ids.iter().map(ToString::to_string).collect()
}

#[pymethods]
impl StalenessReport {
    fn __repr__(&self) -> String {
        format!(
            "StalenessReport(superfiles={}, needing_rewrite={}, awaiting_reanalysis={}, \
             bytes_to_rewrite={}, unrepairable_columns={:?}, inconsistent_footers={:?}, \
             is_current={})",
            self.superfiles,
            self.needing_rewrite,
            self.awaiting_reanalysis,
            self.bytes_to_rewrite,
            self.unrepairable_columns,
            self.inconsistent_footers,
            if self.is_current { "True" } else { "False" },
        )
    }
}

/// One superfile a `reindex` would repair, and how.
#[pyclass(name = "PlannedRepair", frozen)]
struct PlannedRepair {
    #[pyo3(get)]
    superfile_id: String,
    #[pyo3(get)]
    mode: String,
    #[pyo3(get)]
    live_bytes: u64,
}

impl PlannedRepair {
    fn from_core(p: &infino::PlannedRepair) -> Self {
        Self {
            superfile_id: p.superfile_id.to_string(),
            mode: reindex_mode_name(p.mode),
            live_bytes: p.live_bytes,
        }
    }
}

#[pymethods]
impl PlannedRepair {
    fn __repr__(&self) -> String {
        format!(
            "PlannedRepair(superfile_id={:?}, mode={:?}, live_bytes={})",
            self.superfile_id, self.mode, self.live_bytes,
        )
    }
}

/// An idempotency token as Python passes it: a `str` key, or a
/// `(scope, seq)` tuple.
#[derive(FromPyObject)]
enum PyToken {
    Key(String),
    Sequence(String, u64),
}

impl PyToken {
    fn as_token(&self) -> IdempotencyToken<'_> {
        match self {
            PyToken::Key(key) => IdempotencyToken::Key(key),
            PyToken::Sequence(scope, seq) => IdempotencyToken::Sequence { scope, seq: *seq },
        }
    }
}

/// A single-table handle.
#[pyclass]
struct Table {
    inner: infino::Supertable,
}

#[pymethods]
impl Table {
    /// Append data. Accepts a pyarrow `RecordBatch` or `Table`, a pandas
    /// `DataFrame`, or a `list[dict]`. Rows and frames go to the engine as
    /// JSON documents: nested dicts flatten to dot paths, lists become list
    /// columns, a key the table has not seen adds a column typed from its
    /// values, and a value whose type disagrees with the column's is
    /// refused. Durable when this returns — one `append` == one commit ==
    /// one sealed superfile, so batch rows per call.
    ///
    /// `idempotency_token` makes a retry safe: a `str` key, or a
    /// `(scope, seq)` tuple for the `seq`th commit of the writer `scope`.
    /// When the table already holds the token, the call returns without
    /// appending again. Empty input records nothing. Refused for a table
    /// with no storage (`memory://`).
    #[pyo3(signature = (data, *, idempotency_token=None))]
    fn append(
        &self,
        py: Python<'_>,
        data: &Bound<'_, PyAny>,
        idempotency_token: Option<PyToken>,
    ) -> PyResult<()> {
        let token = idempotency_token.as_ref().map(PyToken::as_token);
        match append_input(py, data, &self.schema(py)?)? {
            // Append commits a superfile to storage — release the GIL. The
            // engine brings the batch to the table's shape: a column it does
            // not have joins the schema, an absent nullable one is null-filled.
            AppendInput::Batch(batch) => py
                .detach(|| self.inner.append(&batch, token))
                .map_err(py_err),
            AppendInput::Rows(rows) => py
                .detach(|| self.inner.append_rows(&rows, token))
                .map_err(py_err),
            // Empty input — nothing to append (no empty commit).
            AppendInput::Empty => Ok(()),
        }
    }

    /// `append`, naming the source the rows came from: the superfiles this
    /// commit writes are keyed `data/<stem>-<uuid>.sf.parquet`, with the stem
    /// the key-safe form of `source_name` (lowercase `[a-z0-9_]`), so a
    /// bucket listing shows where each came from. The table behaves exactly
    /// as after `append`, `idempotency_token` included; the name is a label
    /// on the object key. Not available on a hosted table.
    #[pyo3(signature = (data, source_name, *, idempotency_token=None))]
    fn append_named(
        &self,
        py: Python<'_>,
        data: &Bound<'_, PyAny>,
        source_name: &str,
        idempotency_token: Option<PyToken>,
    ) -> PyResult<()> {
        let token = idempotency_token.as_ref().map(PyToken::as_token);
        match append_input(py, data, &self.schema(py)?)? {
            AppendInput::Batch(batch) => py
                .detach(|| self.inner.append_named(&batch, source_name, token))
                .map_err(py_err),
            AppendInput::Rows(rows) => py
                .detach(|| self.inner.append_rows_named(&rows, source_name, token))
                .map_err(py_err),
            AppendInput::Empty => Ok(()),
        }
    }

    /// Whether the write that carried `token` committed, as the table holds
    /// it now. Returns a dict whose `"status"` is `"committed"` (with
    /// `manifest_id`, `committed_ms`, and for a `(scope, seq)` token `seq`,
    /// the scope's latest committed number, at or past the one asked
    /// about), `"absent"` (the table never held it, held it before
    /// `since_ms`, or holds the scope at an earlier number), or `"expired"`
    /// (retention may have dropped it after `since_ms`, so whether it
    /// committed is unknown). `since_ms` is required: pass a time, in
    /// milliseconds since the Unix epoch, before the write was first tried.
    #[pyo3(signature = (token, since_ms))]
    fn idempotency_token_status<'py>(
        &self,
        py: Python<'py>,
        token: PyToken,
        since_ms: u64,
    ) -> PyResult<Bound<'py, PyDict>> {
        let status = py
            .detach(|| {
                self.inner
                    .idempotency_token_status(token.as_token(), since_ms)
            })
            .map_err(py_err)?;
        let out = PyDict::new(py);
        match status {
            TokenStatus::Committed {
                manifest_id,
                committed_ms,
                seq,
            } => {
                out.set_item("status", "committed")?;
                out.set_item("manifest_id", manifest_id)?;
                out.set_item("committed_ms", committed_ms)?;
                out.set_item("seq", seq)?;
            }
            TokenStatus::Absent => out.set_item("status", "absent")?,
            TokenStatus::Expired => out.set_item("status", "expired")?,
        }
        Ok(out)
    }

    /// BM25 search over one FTS column. Returns a pyarrow `Table`.
    /// `projection` names the output columns (`_id`, any scalar column,
    /// or the trailing `score` — a similarity, higher is better);
    /// omitting it returns the engine-native `_id` + `score` pair with
    /// no scalar decode. Materializing row data is an explicit opt-in by
    /// naming columns. `mode` is `"or"` (default) or `"and"`.
    ///
    /// `score` is a similarity (higher is better) — opposite direction
    /// from `vector_search`'s distance. Fuse with `hybrid_search`.
    ///
    /// `k1` and `b` override the columns' declared BM25 similarity
    /// parameters for this search only — pass both or neither. The
    /// stored score bounds belong to the declared pair, so the reader
    /// corrects them for the difference: results stay exact and only
    /// pruning power is traded. Nothing is rebuilt, which is what makes
    /// this the shape for relevance experimentation; a pair you mean to
    /// keep belongs on the column (`IndexSpec.fts`), where the bounds
    /// are built with it and the correction disappears.
    ///
    /// A term search on a fully loaded table scores every segment against
    /// table-wide statistics, so a fragmented table ranks like one corpus.
    /// Prefix search, and a table opened with a lazily loaded manifest,
    /// score each segment with its own statistics.
    #[pyo3(signature = (column, query, k, mode=None, projection=None, *, k1=None, b=None))]
    #[allow(clippy::too_many_arguments)]
    fn bm25_search<'py>(
        &self,
        py: Python<'py>,
        column: &str,
        query: &str,
        k: usize,
        mode: Option<&str>,
        projection: Option<Vec<String>>,
        k1: Option<f32>,
        b: Option<f32>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let mut opts = Bm25SearchOptions::new().with_mode(parse_mode(mode)?);
        // Both or neither: overriding one parameter and silently
        // keeping the engine default for the other is a footgun, since
        // the two interact through the length norm.
        opts = match (k1, b) {
            (Some(k1), Some(b)) => opts.with_bm25(k1, b),
            (None, None) => opts,
            _ => {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "bm25_search: pass k1 and b together, or neither",
                ));
            }
        };
        let batches = py
            .detach(|| {
                let names = projection_refs(&projection);
                self.inner
                    .bm25_search(column, query, k, opts, names.as_deref())
            })
            .map_err(py_err)?;
        batches_to_pyarrow_table(py, batches)
    }

    /// BM25 over several FTS columns at once, scored *best fields*. Returns
    /// a pyarrow `Table`, best first, ties by ascending `_id`.
    ///
    /// `clauses` is a sequence of `{"query": str, "fields": [str, ...]}`
    /// dicts (or `(query, fields)` pairs). Each clause scores a row by its
    /// best column (the largest `weight * BM25` among its `fields`), and the
    /// row's score is the sum over the clauses it matches: one `dis_max`
    /// (tie breaker 0) per clause, summed, as a multi-field `query_string`
    /// or `multi_match` of type `best_fields` ranks. Each column keeps its
    /// own analyzer and table-wide statistics.
    ///
    /// `mode` is `"or"` (default: a row matching any clause is a hit) or
    /// `"and"` (it must match every clause), and is also the mode of each
    /// clause's bare terms, as in `bm25_search`. `weights` maps a column to
    /// what its scores are multiplied by (1 for a column not named).
    /// `projection` is as for `bm25_search`.
    #[pyo3(signature = (clauses, k, mode=None, weights=None, projection=None))]
    fn bm25_search_fields<'py>(
        &self,
        py: Python<'py>,
        clauses: &Bound<'py, PyAny>,
        k: usize,
        mode: Option<&str>,
        weights: Option<HashMap<String, f32>>,
        projection: Option<Vec<String>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let clauses = field_clauses(clauses)?;
        let mut opts = Bm25FieldsOptions::new().with_mode(parse_mode(mode)?);
        for (column, weight) in weights.unwrap_or_default() {
            opts = opts.with_weight(column, weight);
        }
        let batches = py
            .detach(|| {
                let names = projection_refs(&projection);
                self.inner
                    .bm25_search_fields(&clauses, k, &opts, names.as_deref())
            })
            .map_err(py_err)?;
        batches_to_pyarrow_table(py, batches)
    }

    /// Vector kNN over one vector column. `query` is a `list[float]`.
    /// Returns a pyarrow `Table`. `projection` names the output columns
    /// (`_id`, any scalar column, or the trailing `score` — a distance,
    /// `0.0` is a perfect match and larger is farther); omitting it
    /// returns the engine-native `_id` + `score` pair with no scalar
    /// decode. Materializing row data is an explicit opt-in by naming
    /// columns.
    ///
    /// `score` is a distance (`0.0` = perfect match) — opposite
    /// direction from `bm25_search`'s similarity. Fuse with
    /// `hybrid_search`.
    ///
    /// Pass `filter_column` and `filter_query` together to restrict the
    /// search to rows whose (FTS-indexed) `filter_column` matches the
    /// query terms — a pushdown pre-filter, so kNN ranks only among the
    /// matching rows rather than post-filtering the global top-`k`.
    /// `filter_mode` is `"or"` (default) or `"and"`.
    ///
    /// Probe width and rerank budget are engine-decided (drain-time
    /// calibration, per table and per `k`); there are no tuning kwargs.
    #[cfg(not(feature = "diagnostics"))]
    #[pyo3(signature = (column, query, k, filter_column=None, filter_query=None, filter_mode=None, projection=None))]
    #[allow(clippy::too_many_arguments)]
    fn vector_search<'py>(
        &self,
        py: Python<'py>,
        column: &str,
        query: Vec<f32>,
        k: usize,
        filter_column: Option<String>,
        filter_query: Option<String>,
        filter_mode: Option<&str>,
        projection: Option<Vec<String>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let filter = parse_filter(
            filter_column.as_deref(),
            filter_query.as_deref(),
            filter_mode,
        )?;
        let batches = py
            .detach(|| {
                let names = projection_refs(&projection);
                self.inner
                    .vector_search(column, &query, k, filter, names.as_deref())
            })
            .map_err(py_err)?;
        batches_to_pyarrow_table(py, batches)
    }

    /// Lean search: return only the top-k `_id`s as a numpy `uint8[k, 16]`
    /// (big-endian decimal128 keys). The search runs GIL-free (`detach`); the
    /// only GIL-held step is creating one numpy array — no pyarrow Table, no
    /// per-row Python objects — so the per-query GIL-serialized marshalling is
    /// minimized for high-concurrency serving.
    #[pyo3(signature = (column, query, k))]
    fn vector_search_ids<'py>(
        &self,
        py: Python<'py>,
        column: &str,
        query: Vec<f32>,
        k: usize,
    ) -> PyResult<Bound<'py, PyAny>> {
        let batches = py
            .detach(|| self.inner.vector_search(column, &query, k, None, None))
            .map_err(py_err)?;
        let mut bytes: Vec<u8> = Vec::with_capacity(k * 16);
        for b in &batches {
            let col = b
                .column_by_name("_id")
                .ok_or_else(|| PyRuntimeError::new_err("vector_search result missing _id"))?;
            let dec = col
                .as_any()
                .downcast_ref::<Decimal128Array>()
                .ok_or_else(|| PyRuntimeError::new_err("_id column is not decimal128"))?;
            for i in 0..dec.len() {
                bytes.extend_from_slice(&dec.value(i).to_be_bytes());
            }
        }
        let rows = bytes.len() / 16;
        let arr = bytes.into_pyarray(py).reshape([rows, 16])?;
        Ok(arr.into_any())
    }

    /// Diagnostic build only: `nprobe` / `rerank_mult` overrides for
    /// recall sweeps and the exact-scan oracle. Published wheels do not
    /// carry these kwargs.
    #[cfg(feature = "diagnostics")]
    #[pyo3(signature = (column, query, k, nprobe=None, rerank_mult=None, filter_column=None, filter_query=None, filter_mode=None, projection=None))]
    #[allow(clippy::too_many_arguments)]
    fn vector_search<'py>(
        &self,
        py: Python<'py>,
        column: &str,
        query: Vec<f32>,
        k: usize,
        nprobe: Option<usize>,
        rerank_mult: Option<usize>,
        filter_column: Option<String>,
        filter_query: Option<String>,
        filter_mode: Option<&str>,
        projection: Option<Vec<String>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let mut opts = VectorSearchOptions::new();
        if let Some(n) = nprobe {
            opts = opts.with_nprobe(n);
        }
        if let Some(n) = rerank_mult {
            opts = opts.with_rerank_mult(n);
        }
        let filter = parse_filter(
            filter_column.as_deref(),
            filter_query.as_deref(),
            filter_mode,
        )?;
        let batches = py
            .detach(|| {
                let names = projection_refs(&projection);
                self.inner.vector_search_with_options(
                    column,
                    &query,
                    k,
                    opts,
                    filter,
                    names.as_deref(),
                )
            })
            .map_err(py_err)?;
        batches_to_pyarrow_table(py, batches)
    }

    /// Unranked token match over one FTS column. Returns a pyarrow
    /// `Table` like `bm25_search`, but `score` is `0.0` and row order is
    /// unspecified. `mode` is `"or"` (default) or `"and"`; `projection`
    /// follows the same rules as `bm25_search`.
    #[pyo3(signature = (column, query, mode=None, projection=None))]
    fn token_match<'py>(
        &self,
        py: Python<'py>,
        column: &str,
        query: &str,
        mode: Option<&str>,
        projection: Option<Vec<String>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let mode = parse_mode(mode)?;
        let batches = py
            .detach(|| {
                let names = projection_refs(&projection);
                self.inner
                    .token_match(column, query, mode, names.as_deref())
            })
            .map_err(py_err)?;
        batches_to_pyarrow_table(py, batches)
    }

    /// Unranked exact match of `value` against `column`. Returns a
    /// pyarrow `Table` like `bm25_search`, with `score` fixed at `0.0`
    /// and unspecified row order. `projection` follows the same rules
    /// as `bm25_search`.
    #[pyo3(signature = (column, value, projection=None))]
    fn exact_match<'py>(
        &self,
        py: Python<'py>,
        column: &str,
        value: &str,
        projection: Option<Vec<String>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let batches = py
            .detach(|| {
                let names = projection_refs(&projection);
                self.inner.exact_match(column, value, names.as_deref())
            })
            .map_err(py_err)?;
        batches_to_pyarrow_table(py, batches)
    }

    /// The first `k` rows by one range-indexed `column`, lowest first, or
    /// highest first with `descending=True` (keyword only); rows sharing a
    /// value come in `_id` order and rows without one last. Read from the
    /// column's range index. Returns a pyarrow `Table` in that order like
    /// `bm25_search`, with `score` fixed at `0.0`. `projection` follows the
    /// same rules as `bm25_search`.
    #[pyo3(signature = (column, k, projection=None, *, descending=false))]
    fn sorted_search<'py>(
        &self,
        py: Python<'py>,
        column: &str,
        k: usize,
        projection: Option<Vec<String>>,
        descending: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let batches = py
            .detach(|| {
                let names = projection_refs(&projection);
                self.inner
                    .sorted_search(column, descending, k, names.as_deref())
            })
            .map_err(py_err)?;
        batches_to_pyarrow_table(py, batches)
    }

    /// Count rows matching a BM25 keyword `query` over `column`, without
    /// fetching them. `mode` is `"or"` (default) or `"and"`.
    #[pyo3(signature = (column, query, mode=None))]
    fn count(
        &self,
        py: Python<'_>,
        column: &str,
        query: &str,
        mode: Option<&str>,
    ) -> PyResult<u64> {
        let mode = parse_mode(mode)?;
        py.detach(|| self.inner.count(column, query, mode))
            .map_err(py_err)
    }

    /// The rows each SQL `predicate` (e.g. `"price > 500"`) holds, one count
    /// per predicate in order; `"true"` counts every row. Counted from the
    /// range index without running a query when each predicate is one range
    /// on one range-indexed column; one aggregate runs otherwise.
    fn count_where(&self, py: Python<'_>, predicates: Vec<String>) -> PyResult<Vec<u64>> {
        let exprs = predicates
            .iter()
            .map(|predicate| self.parse_predicate(predicate))
            .collect::<PyResult<Vec<_>>>()?;
        py.detach(|| self.inner.count_where(&exprs)).map_err(py_err)
    }

    /// `column`'s rows counted per value, as `SELECT column, COUNT(*) ...
    /// GROUP BY column` gives them: a pyarrow `Table` of each value and its
    /// `count(*)`, with a null value for the rows that hold none. Read from
    /// the table's statistics when they count every row exactly, without
    /// running a query; the grouped count runs otherwise.
    fn value_counts<'py>(&self, py: Python<'py>, column: &str) -> PyResult<Bound<'py, PyAny>> {
        let batch = py
            .detach(|| self.inner.value_counts(column))
            .map_err(py_err)?;
        batches_to_pyarrow_table(py, vec![batch])
    }

    /// Hybrid BM25 + vector search fused with reciprocal-rank fusion.
    /// `text_column` / `text_query` (under `mode`) drive BM25;
    /// `vector_column` / `vector_query` drive vector kNN — probe width
    /// and rerank budget are engine-decided. `k` bounds each retriever
    /// and the fused result. Returns a pyarrow `Table` like
    /// `bm25_search`, with `score` the fused RRF score (higher is
    /// better); `projection` follows the same rules.
    #[cfg(not(feature = "diagnostics"))]
    #[pyo3(signature = (text_column, text_query, vector_column, vector_query, k, mode=None, projection=None))]
    #[allow(clippy::too_many_arguments)]
    fn hybrid_search<'py>(
        &self,
        py: Python<'py>,
        text_column: &str,
        text_query: &str,
        vector_column: &str,
        vector_query: Vec<f32>,
        k: usize,
        mode: Option<&str>,
        projection: Option<Vec<String>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let mode = parse_mode(mode)?;
        let batches = py
            .detach(|| {
                let names = projection_refs(&projection);
                self.inner.hybrid_search(
                    text_column,
                    text_query,
                    mode,
                    vector_column,
                    &vector_query,
                    k,
                    names.as_deref(),
                )
            })
            .map_err(py_err)?;
        batches_to_pyarrow_table(py, batches)
    }

    /// Diagnostic build only: `nprobe` / `rerank_mult` overrides — see
    /// `vector_search`. Published wheels do not carry these kwargs.
    #[cfg(feature = "diagnostics")]
    #[pyo3(signature = (text_column, text_query, vector_column, vector_query, k, mode=None, nprobe=None, rerank_mult=None, projection=None))]
    #[allow(clippy::too_many_arguments)]
    fn hybrid_search<'py>(
        &self,
        py: Python<'py>,
        text_column: &str,
        text_query: &str,
        vector_column: &str,
        vector_query: Vec<f32>,
        k: usize,
        mode: Option<&str>,
        nprobe: Option<usize>,
        rerank_mult: Option<usize>,
        projection: Option<Vec<String>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let mode = parse_mode(mode)?;
        let mut opts = VectorSearchOptions::new();
        if let Some(n) = nprobe {
            opts = opts.with_nprobe(n);
        }
        if let Some(n) = rerank_mult {
            opts = opts.with_rerank_mult(n);
        }
        let batches = py
            .detach(|| {
                let names = projection_refs(&projection);
                self.inner.hybrid_search_with_options(
                    text_column,
                    text_query,
                    mode,
                    vector_column,
                    &vector_query,
                    opts,
                    k,
                    names.as_deref(),
                )
            })
            .map_err(py_err)?;
        batches_to_pyarrow_table(py, batches)
    }

    /// Delete rows matching a SQL predicate string, e.g. `"status = 'spam'"`.
    /// Needs durable storage — a `memory://` table raises. Runs beside
    /// appends in flight, and waits for another update or delete on the
    /// table to finish.
    fn delete(&self, py: Python<'_>, predicate: &str) -> PyResult<MutationStats> {
        // Parse and mutate both off the GIL — neither touches Python.
        let stats = py.detach(|| {
            let expr = self.parse_predicate(predicate)?;
            self.inner.delete(expr).map_err(py_err)
        })?;
        Ok(MutationStats::from_core(&stats))
    }

    /// Replace rows matching a SQL predicate with `new_rows` (same shapes as
    /// `append`). Replacement is 1:1 — the match count must equal the number
    /// of rows supplied. Needs durable storage. Runs beside appends in
    /// flight, and waits for another update or delete on the table to
    /// finish.
    fn update(
        &self,
        py: Python<'_>,
        predicate: &str,
        new_rows: &Bound<'_, PyAny>,
    ) -> PyResult<MutationStats> {
        // Empty input goes through rather than short-circuiting like
        // `append` does — we want the engine's cardinality check to run.
        let input = append_input(py, new_rows, &self.schema(py)?)?;
        // Parse and mutate both off the GIL — neither touches Python.
        let stats = py.detach(|| {
            let expr = self.parse_predicate(predicate)?;
            match input {
                AppendInput::Batch(batch) => self.inner.update(expr, &batch),
                AppendInput::Rows(rows) => self.inner.update_rows(expr, &rows),
                AppendInput::Empty => self.inner.update_rows(expr, &[]),
            }
            .map_err(py_err)
        })?;
        Ok(MutationStats::from_core(&stats))
    }

    /// Merge small / underfilled superfiles into larger ones. Omit
    /// `settings` for engine defaults.
    ///
    /// Local connections only — on Infino Cloud, compaction is managed for you
    /// and this raises `InfinoError`.
    #[pyo3(signature = (settings=None))]
    fn optimize(&self, py: Python<'_>, settings: Option<&CompactOptions>) -> PyResult<()> {
        let mut s = CompactionSettings::default();
        if let Some(o) = settings {
            if let Some(v) = o.max_merge_input_mb.or(o.max_memory_mb) {
                s.max_merge_input_mb = v;
            }
            if let Some(v) = o.min_fill_percent {
                s.min_fill_percent = v;
            }
            if let Some(v) = o.target_superfile_size_mb {
                s.target_superfile_size_mb = v;
            }
            if let Some(v) = o.stale_seal_timeout_ms {
                s.stale_seal_timeout_ms = v;
            }
            if let Some(v) = o.recalibrate.as_deref() {
                s.steps.recalibrate = match v.to_ascii_lowercase().as_str() {
                    "auto" => RecalibratePolicy::Auto,
                    "force" => RecalibratePolicy::Force,
                    "skip" => RecalibratePolicy::Skip,
                    _ => {
                        return Err(PyValueError::new_err(format!(
                            "invalid recalibrate policy {v:?}: expected \"auto\", \"force\", or \"skip\""
                        )));
                    }
                };
            }
        }
        let opts = OptimizeOptions::compact(s);
        py.detach(|| self.inner.optimize(&opts))
            .map_err(optimize_err)
    }

    /// Delete orphaned storage objects left by compaction or interrupted
    /// writes. Only objects older than `grace_secs` (a safety window against
    /// racing readers/writers) are removed. Requires durable storage.
    ///
    /// Local connections only — on Infino Cloud, cleanup is managed for you
    /// and this raises `InfinoError`.
    fn gc(&self, py: Python<'_>, grace_secs: f64) -> PyResult<GcReport> {
        let grace = Duration::from_secs_f64(grace_secs.max(0.0));
        let report = py.detach(|| self.inner.gc(grace)).map_err(gc_err)?;
        Ok(GcReport::from_core(&report))
    }

    /// Repair every superfile whose full-text index is behind what this
    /// engine writes. Rows, their order and their `_id`s are unchanged. Takes
    /// the table's compaction slot, so it raises `AlreadyRunningError` while
    /// an `optimize` or another reindex is running.
    ///
    /// Local durable connections only: a `memory://` table has nothing to
    /// repair and a hosted table's storage is the service's, so on either
    /// this — and `reindex_plan` / `index_staleness` — raises `ValueError`.
    #[pyo3(signature = (options=None))]
    fn reindex(&self, py: Python<'_>, options: Option<&ReindexOptions>) -> PyResult<ReindexReport> {
        let opts = core_reindex_options(options)?;
        let report = py
            .detach(|| self.inner.reindex(&opts))
            .map_err(reindex_err)?;
        Ok(ReindexReport::from_core(report))
    }

    /// The superfiles `reindex` would repair under `options`, and the repair
    /// each gets — without repairing anything. Writes nothing.
    #[pyo3(signature = (options=None))]
    fn reindex_plan(
        &self,
        py: Python<'_>,
        options: Option<&ReindexOptions>,
    ) -> PyResult<Vec<PlannedRepair>> {
        let opts = core_reindex_options(options)?;
        let plan = py
            .detach(|| self.inner.reindex_plan(&opts))
            .map_err(reindex_err)?;
        Ok(plan.iter().map(PlannedRepair::from_core).collect())
    }

    /// What is behind and what repairing it would cost. Writes nothing, so it
    /// is safe against a live table.
    #[pyo3(signature = (options=None))]
    fn index_staleness(
        &self,
        py: Python<'_>,
        options: Option<&ReindexOptions>,
    ) -> PyResult<StalenessReport> {
        let opts = core_reindex_options(options)?;
        let report = py
            .detach(|| self.inner.index_staleness(&opts))
            .map_err(reindex_err)?;
        Ok(StalenessReport::from_core(report))
    }

    /// The user-facing Arrow schema, as a pyarrow `Schema`.
    fn schema<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.inner.schema().as_ref().to_pyarrow(py)
    }
}

impl Table {
    /// Resolve a SQL predicate string into the `Expr` the core mutation
    /// API takes. Column names resolve against the table's own schema.
    fn parse_predicate(&self, predicate: &str) -> PyResult<Expr> {
        let df_schema = DFSchema::try_from(self.inner.schema().as_ref().clone())
            .map_err(|e| PyValueError::new_err(format!("schema: {e}")))?;
        SessionContext::new()
            .parse_sql_expr(predicate, &df_schema)
            .map_err(|e| PyValueError::new_err(format!("invalid predicate {predicate:?}: {e}")))
    }
}

/// Borrow an optional Python projection (`list[str]`) as the `&str`
/// slices the Rust search APIs take. Shared by every search method.
fn projection_refs(projection: &Option<Vec<String>>) -> Option<Vec<&str>> {
    projection
        .as_ref()
        .map(|p| p.iter().map(String::as_str).collect())
}

/// Assemble `Vec<RecordBatch>` into a single pyarrow `Table`. Shared by
/// `query_sql` and the row-returning search methods.
fn batches_to_pyarrow_table<'py>(
    py: Python<'py>,
    batches: Vec<RecordBatch>,
) -> PyResult<Bound<'py, PyAny>> {
    let py_batches = batches.to_pyarrow(py)?;
    let pyarrow = py.import("pyarrow")?;
    pyarrow
        .getattr("Table")?
        .call_method1("from_batches", (py_batches,))
}

/// `bm25_search_fields` clauses from a sequence of `{"query", "fields"}`
/// dicts or `(query, fields)` pairs.
fn field_clauses(clauses: &Bound<'_, PyAny>) -> PyResult<Vec<FieldClause>> {
    let invalid = || {
        pyo3::exceptions::PyTypeError::new_err(
            "bm25_search_fields: each clause must be a {\"query\": str, \"fields\": [str]} \
             dict or a (query, fields) pair",
        )
    };
    let mut out = Vec::new();
    for item in clauses.try_iter()? {
        let item = item?;
        let (query, fields): (String, Vec<String>) = match item.cast::<PyDict>() {
            Ok(dict) => {
                if dict.len() != 2 {
                    return Err(invalid());
                }
                let query = dict.get_item("query")?.ok_or_else(invalid)?;
                let fields = dict.get_item("fields")?.ok_or_else(invalid)?;
                (
                    query.extract().map_err(|_| invalid())?,
                    fields.extract().map_err(|_| invalid())?,
                )
            }
            Err(_) => item.extract().map_err(|_| invalid())?,
        };
        out.push(FieldClause::new(query, fields));
    }
    Ok(out)
}

/// Parse the `"or"` (default) / `"and"` boolean mode argument.
fn parse_mode(mode: Option<&str>) -> PyResult<BoolMode> {
    match mode.unwrap_or("or").to_ascii_lowercase().as_str() {
        "or" => Ok(BoolMode::Or),
        "and" => Ok(BoolMode::And),
        other => Err(PyValueError::new_err(format!(
            "mode must be 'or' or 'and', got {other:?}"
        ))),
    }
}

/// Optional text-predicate filter (pushdown). `filter_column` and
/// `filter_query` must be supplied together; `filter_mode` is only
/// meaningful alongside them (a lone `filter_mode` is rejected rather
/// than silently ignored, so an invalid value never passes unnoticed).
fn parse_filter<'a>(
    column: Option<&'a str>,
    query: Option<&'a str>,
    mode: Option<&str>,
) -> PyResult<Option<VectorFilter<'a>>> {
    match (column, query, mode) {
        (Some(col), Some(q), mode) => Ok(Some(VectorFilter {
            column: col,
            query: q,
            mode: parse_mode(mode)?,
        })),
        (None, None, None) => Ok(None),
        (None, None, Some(_)) => Err(PyValueError::new_err(
            "filter_mode requires filter_column and filter_query",
        )),
        _ => Err(PyValueError::new_err(
            "filter_column and filter_query must be provided together",
        )),
    }
}

/// What an append or update was given.
enum AppendInput {
    /// Arrow-typed input: a pyarrow `RecordBatch` or `Table`, as one batch.
    Batch(RecordBatch),
    /// Row input: a `list[dict]` or a pandas `DataFrame`, as JSON documents.
    Rows(Vec<serde_json::Value>),
    /// Nothing to write.
    Empty,
}

/// Sort `data` into Arrow-typed or row input. Rows are serialised with
/// Python's `json` module, so a Python `5` arrives as an integer literal
/// and a `5.0` as a float literal, and the engine's number rule sees the
/// literal the caller wrote.
fn append_input(
    py: Python<'_>,
    data: &Bound<'_, PyAny>,
    schema: &Bound<'_, PyAny>,
) -> PyResult<AppendInput> {
    let pa = py.import("pyarrow")?;
    let table_cls = pa.getattr("Table")?;
    let record_batch_cls = pa.getattr("RecordBatch")?;

    if data.is_instance(&record_batch_cls)? {
        let batch = RecordBatch::from_pyarrow_bound(data)?;
        return Ok(if batch.num_rows() == 0 {
            AppendInput::Empty
        } else {
            AppendInput::Batch(batch)
        });
    }
    if data.is_instance(&table_cls)? {
        // Collapse the Table's chunks into a single RecordBatch — one append
        // == one commit; chunk boundaries are a pyarrow detail.
        let batches = data
            .call_method0("combine_chunks")?
            .call_method0("to_batches")?;
        let batches = batches.cast::<PyList>()?;
        let mut rust_batches = Vec::with_capacity(batches.len());
        for batch in batches.iter() {
            rust_batches.push(RecordBatch::from_pyarrow_bound(&batch)?);
        }
        return Ok(match rust_batches.len() {
            0 => AppendInput::Empty,
            1 => AppendInput::Batch(rust_batches.remove(0)),
            _ => {
                let merged_schema = rust_batches[0].schema();
                AppendInput::Batch(
                    concat_batches(&merged_schema, &rust_batches)
                        .map_err(|e| PyValueError::new_err(e.to_string()))?,
                )
            }
        });
    }
    // A list of dicts, or a DataFrame. The document path is the contract and
    // stays the default: nested dicts flatten to dot paths, a new key adds a
    // column typed from its values, and a value disagreeing with a column's
    // type is refused.
    //
    // It cannot carry what JSON has no spelling for. `json.dumps` raises on
    // bytes, `Decimal`, `datetime` and numpy scalars, and the engine's mapper
    // has no arm for binary or decimal, so a `Binary` or `Decimal128` column
    // the caller declared was unwritable from a list of dicts. Those rows go
    // through pyarrow instead, typed by inference and cast to the columns the
    // table declares, which is the only route that carries them.
    let is_frame = !data.is_instance_of::<PyList>();
    let records = if is_frame {
        data.call_method1("to_dict", ("records",))?
    } else {
        data.clone()
    };
    // `allow_nan=False` so a non-finite float raises here rather than being
    // written as a bare `NaN`, which is not JSON and which the parser below
    // would reject with a message about the text rather than the value. A
    // raise is also how a value JSON cannot spell at all reaches the typed
    // path, so the two cases share one route out.
    let strict = PyDict::new(py);
    strict.set_item("allow_nan", false)?;
    // `allow_nan=False` so a non-finite float raises here rather than being
    // written as a bare `NaN`, which is not JSON and which the parser below
    // would reject with a message about the text rather than the value. A
    // raise is also how a value JSON cannot spell at all reaches the typed
    // path, so the two cases share one route out.
    let json = py.import("json")?;
    match json.call_method("dumps", (&records,), Some(&strict)) {
        Ok(text) => rows_from_json(&text.extract::<String>()?),
        Err(_) => {
            // A pandas frame marks a missing value with `NaN`, so one there
            // means the row carries nothing in that column, the same as a
            // key a dict leaves out. Writing it as null keeps that meaning
            // and keeps the document path, which grows the schema where the
            // typed path only fills columns the table declares.
            //
            // Nothing else is rewritten. Node nulls an infinity too, but
            // that is `JSON.stringify` having nowhere to put it, not a rule
            // worth copying.
            match nulled_missing(py, &json, &strict, &records, is_frame) {
                Ok(text) => rows_from_json(&text),
                // Not a frame's missing value, then: an infinity, a `NaN` a
                // caller wrote in a list of dicts, or a value JSON has no
                // spelling for at all (bytes, Decimal, datetime, a numpy
                // scalar). The typed path carries each into a declared
                // column and refuses an undeclared one.
                Err(_) => typed_batch_input(py, data, schema, is_frame, &table_cls),
            }
        }
    }
}

/// The rows of a serialized `data` list, or [`AppendInput::Empty`] when it
/// carries none.
fn rows_from_json(text: &str) -> PyResult<AppendInput> {
    let rows: Vec<serde_json::Value> =
        serde_json::from_str(text).map_err(|e| PyValueError::new_err(format!("rows: {e}")))?;
    Ok(if rows.is_empty() {
        AppendInput::Empty
    } else {
        AppendInput::Rows(rows)
    })
}

/// The Python function that replaces pandas' missing marker with `None`.
///
/// Compiled once for the process rather than per call: the source is
/// constant, and an append carrying a missing value would otherwise pay a
/// module compile on top of the walk.
static NULLED: PyOnceLock<Py<PyAny>> = PyOnceLock::new();

/// `records` serialized with every `NaN` written as `null`, for a frame.
///
/// Only a frame, and only `NaN`: that pairing is pandas' own marker for an
/// absent value, and nothing else here is one. An infinity is a number a
/// `Float64` column holds, and a `NaN` in a list of dicts is a value the
/// caller wrote rather than a marker for one they left out; both raise out
/// of here, and the caller takes the typed path, which carries them into a
/// declared column and refuses an undeclared one.
///
/// Returns the text rather than the cleaned object: proving the result
/// serializes and producing the bytes to parse are the same `dumps`, and a
/// frame of any size pays for each one.
fn nulled_missing(
    py: Python<'_>,
    json: &Bound<'_, PyAny>,
    strict: &Bound<'_, PyDict>,
    records: &Bound<'_, PyAny>,
    is_frame: bool,
) -> PyResult<String> {
    if !is_frame {
        return Err(PyValueError::new_err(
            "only a frame's NaN marks a missing value",
        ));
    }
    const SANITIZE: &str = r#"
import math

def nulled(value):
    if isinstance(value, float) and math.isnan(value):
        return None
    if isinstance(value, dict):
        return {k: nulled(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [nulled(v) for v in value]
    return value
"#;
    let nulled = NULLED.get_or_try_init::<_, PyErr>(py, || {
        Ok(PyModule::from_code(
            py,
            &CString::new(SANITIZE)?,
            &CString::new("infino_nan.py")?,
            &CString::new("infino_nan")?,
        )?
        .getattr("nulled")?
        .unbind())
    })?;
    let cleaned = nulled.bind(py).call1((records,))?;
    json.call_method("dumps", (cleaned,), Some(strict))?
        .extract()
}

/// Rows carrying values JSON cannot spell, as one batch typed by the table's
/// own columns.
///
/// Every column's type comes from the schema; the binding decides none of
/// them. pyarrow's inference is a step on the way and never the answer: the
/// batch is immediately cast to the declared types, so a `string` lands in a
/// `LargeUtf8` column, and the cast is `safe`, so a value that would be
/// truncated is refused rather than quietly changed.
///
/// A column the table does not declare is refused. Inventing a type for it
/// here would mean the binding choosing by pyarrow's rules what the engine
/// chooses by its own on the document path, so the same value could become
/// different columns depending on which route it took. A new column has to
/// arrive as something the document path can carry, or be declared first.
fn typed_batch_input(
    py: Python<'_>,
    data: &Bound<'_, PyAny>,
    schema: &Bound<'_, PyAny>,
    is_frame: bool,
    table_cls: &Bound<'_, PyAny>,
) -> PyResult<AppendInput> {
    let pa_table = if is_frame {
        let kwargs = PyDict::new(py);
        kwargs.set_item("preserve_index", false)?;
        table_cls.call_method("from_pandas", (data,), Some(&kwargs))?
    } else {
        table_cls.call_method1("from_pylist", (data,))?
    };

    // Target types: the table's for a column it has, the inferred one
    // otherwise, in the batch's own column order as `cast` requires.
    let declared: HashSet<String> = schema
        .getattr("names")?
        .try_iter()?
        .map(|n| n?.extract::<String>())
        .collect::<PyResult<_>>()?;
    let inferred = pa_table.getattr("schema")?;
    let fields = PyList::empty(py);
    for name in inferred.getattr("names")?.try_iter()? {
        let name: String = name?.extract()?;
        if !declared.contains(&name) {
            return Err(PyValueError::new_err(format!(
                "column `{name}` is new and the row carries a value no document can \
                 spell; add the column with a schema write first, or send a value \
                 the document path carries"
            )));
        }
        fields.append(schema.call_method1("field", (&name,))?)?;
    }
    let target = py.import("pyarrow")?.call_method1("schema", (fields,))?;
    let kwargs = PyDict::new(py);
    kwargs.set_item("safe", true)?;
    let pa_table = pa_table
        .call_method("cast", (target,), Some(&kwargs))
        .map_err(|e| PyValueError::new_err(format!("rows: {e}")))?;

    let batches = pa_table
        .call_method0("combine_chunks")?
        .call_method0("to_batches")?;
    let batches = batches.cast::<PyList>()?;
    let mut rust_batches = Vec::with_capacity(batches.len());
    for batch in batches.iter() {
        rust_batches.push(RecordBatch::from_pyarrow_bound(&batch)?);
    }
    Ok(match rust_batches.len() {
        0 => AppendInput::Empty,
        1 => AppendInput::Batch(rust_batches.remove(0)),
        _ => {
            let merged_schema = rust_batches[0].schema();
            AppendInput::Batch(
                concat_batches(&merged_schema, &rust_batches)
                    .map_err(|e| PyValueError::new_err(e.to_string()))?,
            )
        }
    })
}

#[pymodule]
#[pyo3(name = "_infino")]
fn infino_ext(m: &Bound<'_, PyModule>) -> PyResult<()> {
    // Diagnostic: surface engine tracing (e.g. [optphase]/[optdrain] timers)
    // from the Python path when RUST_LOG is set. Idempotent; defaults to warn.
    let _ = tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("warn")),
        )
        .with_writer(std::io::stderr)
        .try_init();
    m.add_function(wrap_pyfunction!(connect, m)?)?;
    m.add_function(wrap_pyfunction!(bench_serve::bench_serve_tcp, m)?)?;
    m.add_function(wrap_pyfunction!(bench_serve::bench_serve_build_tcp, m)?)?;
    m.add_class::<Connection>()?;
    m.add_class::<Table>()?;
    m.add_class::<IndexSpec>()?;
    m.add_class::<MutationStats>()?;
    m.add_class::<GcReport>()?;
    m.add_class::<CompactOptions>()?;
    m.add_class::<ReindexOptions>()?;
    m.add_class::<ReindexReport>()?;
    m.add_class::<StalenessReport>()?;
    m.add_class::<PlannedRepair>()?;
    m.add("InfinoError", m.py().get_type::<InfinoError>())?;
    m.add(
        "ConnectionMemoryBudgetError",
        m.py().get_type::<ConnectionMemoryBudgetError>(),
    )?;
    m.add("ConflictError", m.py().get_type::<ConflictError>())?;
    m.add("UnavailableError", m.py().get_type::<UnavailableError>())?;
    m.add("SchemaError", m.py().get_type::<SchemaError>())?;
    m.add(
        "AlreadyRunningError",
        m.py().get_type::<AlreadyRunningError>(),
    )?;
    Ok(())
}
