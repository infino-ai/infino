// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! Typed error enums for the superfile crate.
//!
//! Variants live here so every module can name the same error
//! type without circular imports; the constructors are in the
//! modules that produce each error.

use std::{error::Error as StdError, fmt};

use thiserror::Error;

use crate::{
    storage::error_chain,
    superfile::{
        LazyByteSourceError,
        format::fts::{REPAIR_RELEASE, VERSION_MIN_RELEASE},
    },
};

/// Errors that can occur while building a superfile.
#[derive(Debug, Error)]
pub enum BuildError {
    #[error("schema is missing the declared id_column {0:?}")]
    MissingIdColumn(String),

    #[error("id_column {0:?} must be Decimal128(38, 0); found {1:?}")]
    IdColumnWrongType(String, String),

    #[error("id column mismatch: self={0:?} other={1:?}")]
    IdColumnMismatch(String, String),

    #[error("FTS column {column:?} must be LargeUtf8; found {actual:?}")]
    FtsColumnMustBeLargeUtf8 { column: String, actual: String },

    #[error("FTS column {column:?} has invalid type {actual:?}")]
    FtsColumnTypeInvalid { column: String, actual: String },

    /// A full-text index over a list of strings declared with what only a
    /// string column takes: another analyzer than `keyword`, or positions.
    #[error("FTS column {column:?}: {reason}")]
    FtsListColumn { column: String, reason: String },

    #[error("fts schema mismatch {0:?}")]
    FTSSchemaMismatch(String),

    #[error("duplicate column name {0:?}")]
    DuplicateColumnName(String),

    #[error("logical name {0:?} duplicated across fts_columns and vector_columns")]
    DuplicateLogicalName(String),

    #[error("user column name {0:?} contains reserved \\x1F separator")]
    ReservedSeparatorInColumnName(String),

    #[error(
        "FTS column {column:?}: document exceeds the u32::MAX token-position \
         limit of the positional index"
    )]
    PositionOverflow { column: String },

    #[error("schema mismatch: self={mine:?} other={other:?}")]
    SchemaMismatch { mine: String, other: String },

    #[error("user column name {0:?} starts with reserved prefix 'inf.'")]
    ReservedPrefixInColumnName(String),

    #[error("vector index {column:?} declares dim={dim}; must be in [16, 4096]")]
    VectorDimOutOfRange { column: String, dim: usize },

    /// The column requested a rerank codec that this build of infino
    /// does not implement. Supported codecs today: `fp32`,
    /// `sq8_residual`, `sq8_fixed_residual`, `rabitq_only` (see
    /// [`crate::superfile::vector::rerank_codec::RerankCodec`]).
    #[error(
        "vector index {column:?}: rerank codec {codec:?} is not supported; \
         supported codecs are fp32, sq8_residual, sq8_fixed_residual, rabitq_only"
    )]
    VectorRerankCodecUnimplemented { column: String, codec: &'static str },

    #[error(
        "vector index {column:?}: query/added vector dim {actual} does not match declared dim {expected}"
    )]
    VectorDimMismatch {
        column: String,
        expected: usize,
        actual: usize,
    },

    #[error("vector schema mismatch {0:?}")]
    VectorSchemaMismatch(String),

    #[error("vectors could not be read")]
    VectorReadError,

    #[error("vectors slice has {actual} entries but {expected} vector indexes are declared")]
    VectorCountMismatch { expected: usize, actual: usize },

    #[error("row arrow_values has {actual} entries but schema has {expected} columns")]
    WrongRowShape { expected: usize, actual: usize },

    #[error(
        "RecordBatch schema does not match builder schema\n  batch: {batch}\n  builder: {builder}"
    )]
    BatchSchemaMismatch { batch: String, builder: String },

    #[error("RecordBatch could not be read")]
    BatchReadError,

    #[error("FTS column {0:?} not found in schema")]
    FtsColumnMissing(String),

    #[error("io error during build: {0}")]
    Io(#[from] std::io::Error),

    #[error("parquet/arrow error during build: {0}")]
    Footer(#[from] crate::superfile::format::footer::FooterError),

    /// A range fetch for stored rows a rebuild reads back failed: `what`
    /// names the bytes, and the storage error stays typed under it.
    #[error("{what}: {source}")]
    RangeFetch {
        what: String,
        source: LazyByteSourceError,
    },
}

/// Errors that can occur while opening / reading a superfile.
#[derive(Debug, Error)]
pub enum ReadError {
    #[error("required KV metadata key {0:?} is missing")]
    MissingKv(&'static str),

    #[error("bad magic bytes for {section}: expected {expected:?}, got {actual:?}")]
    BadMagic {
        section: &'static str,
        expected: &'static [u8],
        actual: Vec<u8>,
    },

    #[error("unsupported format version {0}")]
    UnsupportedVersion(String),

    #[error("CRC32C mismatch in section {section}{column}")]
    ChecksumMismatch {
        section: &'static str,
        column: String, // empty if not column-scoped
    },

    /// The superfile's bytes do not match its format: an offset or length out
    /// of range, a region shorter than declared, a codec id it never defined,
    /// or JSON or a format version that does not parse. Required KV keys that
    /// are missing or mistyped are [`Self::MalformedKv`].
    #[error("malformed superfile: {0}")]
    Malformed(String),

    /// A read that does not support the column's rerank codec was called on
    /// it: a caller bug, not a problem with the file.
    #[error("this read does not support the column's codec: {0}")]
    WrongCodecPath(String),

    #[error(
        "FTS column {column:?} uses the removed {analyzer:?} analyzer; copy the \
         table's rows out with infino {repair_release} before upgrading, then \
         re-create it under \"standard\"",
        repair_release = REPAIR_RELEASE
    )]
    RemovedAnalyzer { column: String, analyzer: String },

    #[error("io error during read: {0}")]
    Io(#[from] std::io::Error),

    #[error("parquet/arrow error during read: {0}")]
    Footer(#[from] crate::superfile::format::footer::FooterError),

    #[error("malformed key/value metadata: {0}")]
    MalformedKv(String),

    #[error("schema unavailable in Parquet metadata")]
    MissingSchema,

    // Each carries its error as the source, so a storage error under it
    // (refused credentials) stays reachable from the read error.
    #[error("FTS error: {0}")]
    Fts(#[source] Box<FtsError>),

    #[error("vector error: {0}")]
    Vector(#[source] Box<VectorError>),

    #[error("column {0:?} not found in superfile schema")]
    UnknownColumn(String),

    #[error("local_doc_id {doc_id} out of range (superfile has {n_docs} docs)")]
    DocIdOutOfRange { doc_id: u32, n_docs: u64 },

    #[error("take-by-doc-id requires eager bytes; reader was opened via open_lazy")]
    LazyReaderUnsupported,

    /// A range fetch from the superfile's byte source failed after open:
    /// `what` names the part being read, and the storage error stays typed
    /// under it, so a refused credential still reads as one.
    #[error("{what}: {source}")]
    RangeFetch {
        what: &'static str,
        source: LazyByteSourceError,
    },

    #[error("columnar read error: {0}")]
    Columnar(String),

    /// A decode handed to the reader pool panicked before it answered;
    /// `0` names the decode.
    #[error("{0} did not finish (it panicked)")]
    TaskDropped(&'static str),
}

impl ReadError {
    /// The over-budget message if this, or the vector or FTS error it
    /// wraps, is a budget refusal, else `None`. Lets a `From` impl route to
    /// `InfinoError::OverBudget` without matching the nested shape.
    pub(crate) fn over_budget(&self) -> Option<&str> {
        match self {
            ReadError::Vector(v) => v.over_budget(),
            ReadError::Fts(f) => f.over_budget(),
            _ => None,
        }
    }

    /// Whether this, or the read error a vector or FTS error wraps, is the
    /// engine breaking its own invariant: a doc id past the superfile's end,
    /// or a read called on a codec it does not support. Retrying cannot help.
    pub(crate) fn is_internal(&self) -> bool {
        match self {
            ReadError::DocIdOutOfRange { .. } | ReadError::WrongCodecPath(_) => true,
            ReadError::Vector(v) => {
                matches!(v.without_context(), VectorError::Read(r) if r.is_internal())
            }
            ReadError::Fts(f) => match f.as_ref() {
                FtsError::Read(r) => r.is_internal(),
                FtsError::MissingIdf => true,
                _ => false,
            },
            _ => false,
        }
    }

    /// Whether this, or the read error an FTS error wraps, is a superfile in
    /// a format this engine does not read: a full-text index older than it
    /// reads, or one under a removed analyzer. Neither a retry nor a
    /// different query can help; the message says what does.
    pub(crate) fn is_unreadable_format(&self) -> bool {
        match self {
            ReadError::RemovedAnalyzer { .. } => true,
            ReadError::Fts(f) => match f.as_ref() {
                FtsError::IndexTooOld { .. } => true,
                FtsError::Read(r) => r.is_unreadable_format(),
                _ => false,
            },
            _ => false,
        }
    }
}

/// Whether a [`ReadError`] anywhere under `e` is
/// [unreadable](ReadError::is_unreadable_format), for classifying a failure
/// that wrapped a superfile read (a cache or compaction open) by its cause.
pub(crate) fn unreadable_format_in_chain(e: &(dyn StdError + 'static)) -> bool {
    error_chain(e)
        .filter_map(|link| link.downcast_ref::<ReadError>())
        .any(ReadError::is_unreadable_format)
}

impl From<FtsError> for ReadError {
    fn from(e: FtsError) -> Self {
        ReadError::Fts(Box::new(e))
    }
}

impl From<VectorError> for ReadError {
    fn from(e: VectorError) -> Self {
        ReadError::Vector(Box::new(e))
    }
}

/// Errors specific to FTS query execution.
#[derive(Debug, Error)]
pub enum FtsError {
    /// A range fetch from the column's byte source failed (a storage error,
    /// a range past the end, a short read). `what` names the part of the
    /// column being read, so the message says which fetch failed; the source
    /// error stays typed, so a refused credential under it still reads as one.
    #[error("{what} range fetch failed: {source}")]
    RangeFetch {
        what: &'static str,
        source: LazyByteSourceError,
    },

    #[error("unknown FTS column {0:?}")]
    UnknownColumn(String),
    /// A table-wide search scored a term its idf map left out.
    #[error("a table-wide search has no idf for one of its scored terms")]
    MissingIdf,

    /// The query has only negated (`-term`) clauses — nothing to rank.
    /// Reject this case.
    #[error("query has only negated terms; at least one positive term is required")]
    NegationOnly,

    /// A fuzzy term (`word~N`) reached a search of one superfile. Its
    /// expansions and their weights are chosen over the whole table, so only
    /// a table search serves it.
    #[error("a fuzzy term (`word~N`) is searched over a table, not one file")]
    FuzzyNeedsTable,

    /// A phrase query needs token positions but the column was built
    /// without them (`FtsConfig::positions` was false). A typed error
    /// — never a silent bag-of-words fallback, which would return
    /// wrong matches.
    ///
    /// The message names the way to the phrase that needs no positions
    /// before the rebuild, because a caller reading it is usually a model
    /// mid-question: told only to rebuild, it gave up on the phrase, and the
    /// words' rows narrowed by a substring filter find it on the table as
    /// built. The filter is `ILIKE`, not `LIKE`: the tokenizers lowercase
    /// the text, so a phrase matches regardless of case and a case-sensitive
    /// filter would drop its capitalised rows (a heading, a sentence start).
    /// It still only approximates the phrase, which also matches across
    /// punctuation (`national-defense`), and the message says so.
    #[error(
        "phrase query on column {column:?}, which was indexed without token \
         positions: to find the phrase, token_match its words and keep the rows \
         whose {column} contains it (ILIKE '%<phrase>%', which approximates the \
         phrase: it misses the words joined by punctuation); a rebuild with \
         positions enabled lets a search quote it"
    )]
    PositionsUnavailable { column: String },

    /// A dictionary walk handed to the reader pool panicked before it
    /// answered; `0` names the walk. Fails that one query; the FTS twin of
    /// the vector path's variant.
    #[error("{0} did not finish (it panicked)")]
    TaskDropped(&'static str),

    /// An exact answer from a column's terms was asked of a column this
    /// superfile indexed with another analyzer than the one the answer rests
    /// on (`expected`): `standard`'s token rules for a substring or a
    /// `text_match`, `keyword`'s whole values for an equality. The plan that
    /// asked for it promised an exact answer, so the query fails rather
    /// than answer from terms that could miss a row.
    #[error(
        "column {column:?} is indexed with the {analyzer:?} analyzer in this superfile; \
         an exact answer from its terms needs the {expected:?} analyzer"
    )]
    ExactNeedsAnalyzer {
        column: String,
        analyzer: String,
        expected: &'static str,
    },

    /// An exact substring answer's term values, postings or row bitsets
    /// would cross the connection memory budget; the query is refused
    /// before they are fetched or allocated. The string is already labelled
    /// with the operation ("exact ILIKE, ..."); it routes to
    /// `InfinoError::OverBudget` via [`FtsError::over_budget`].
    #[error("{0}")]
    OverBudget(String),

    /// The full-text index blob is older than the oldest version this
    /// engine reads (`format::fts::VERSION_MIN`). Rewriting the table's
    /// indexes with an engine that reads both versions brings it forward;
    /// nothing a query does can.
    #[error(
        "full-text index (blob version {version}) was written by infino < {min_release}; \
         reindex the table with infino {repair_release} before upgrading; for a \
         table that uses the `ascii_lower` analyzer, copy its rows out with that \
         release instead and re-create it under `standard`",
        min_release = VERSION_MIN_RELEASE,
        repair_release = REPAIR_RELEASE
    )]
    IndexTooOld { version: u32 },

    #[error("read error: {0}")]
    Read(#[from] ReadError),
}

impl FtsError {
    /// The over-budget message if this, or the read error it wraps, is a
    /// budget refusal, else `None`.
    pub(crate) fn over_budget(&self) -> Option<&str> {
        match self {
            FtsError::OverBudget(m) => Some(m),
            FtsError::Read(r) => r.over_budget(),
            _ => None,
        }
    }
}

/// Errors specific to vector query execution.
#[derive(Debug, Error)]
pub enum VectorError {
    #[error("unknown vector index {0:?}")]
    UnknownColumn(String),

    #[error("query dimension {got} does not match column dimension {expected}")]
    DimensionMismatch { expected: usize, got: usize },

    #[error("read error: {0}")]
    Read(#[from] ReadError),

    /// A range fetch from the column's byte source failed once the column is
    /// open (a storage error, a range past the end, a short read). Kept typed,
    /// so a refused credential under it still reads as one.
    #[error("lazy source error during vector read: {0}")]
    LazySource(#[from] LazyByteSourceError),

    /// The same failure while opening the column, where the reader knows which
    /// part it was fetching: `what` names it (`lazy open: directory fetch`,
    /// a subsection's header), so the message says where the open stopped.
    #[error("{what}: {source}")]
    RangeFetch {
        what: String,
        source: LazyByteSourceError,
    },

    /// A cold cluster-block fetch would cross the connection memory budget; the
    /// search is refused before the fetch. The string is already labelled with
    /// the operation ("vector search, ..."); it routes to
    /// `InfinoError::OverBudget` via [`VectorError::over_budget`].
    #[error("{0}")]
    OverBudget(String),

    /// A vector scan or rerank handed to the reader pool panicked before
    /// it answered; `0` names the step. Surfaced as an error so the one
    /// query fails instead of the process.
    #[error("vector {0} did not finish (it panicked)")]
    TaskDropped(&'static str),

    /// The warmed cluster-block span map is missing a cluster that the
    /// rerank shortlist references. An internal inconsistency rather
    /// than bad user input; surfaced as an error on the same reasoning
    /// as [`VectorError::TaskDropped`], so one query fails instead of
    /// the process panicking on a map index.
    #[error("vector index inconsistency: {0}")]
    InconsistentIndex(String),

    /// `source` with where it happened, the cell or the superfile it came from, leading its
    /// message. Built by [`Self::within`]; [`Self::without_context`] looks through it, so the error is
    /// classified the same way with or without the context.
    #[error("{context}: {source}")]
    Within {
        context: String,
        #[source]
        source: Box<VectorError>,
    },
}

impl VectorError {
    /// This error with `context`, the cell or the superfile it came from, leading its message:
    /// whatever failed, a fetch or a part that does not parse, then says where it was. The error
    /// stays typed under the context (see [`Self::Within`]).
    pub(crate) fn within(self, context: impl fmt::Display) -> Self {
        VectorError::Within {
            context: context.to_string(),
            source: Box::new(self),
        }
    }

    /// The error under any [`Self::Within`] context: what to classify this one by.
    pub(crate) fn without_context(&self) -> &VectorError {
        match self {
            VectorError::Within { source, .. } => source.without_context(),
            other => other,
        }
    }

    /// The over-budget message if this is a budget refusal, else `None`.
    pub(crate) fn over_budget(&self) -> Option<&str> {
        match self.without_context() {
            VectorError::OverBudget(m) => Some(m),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn build_error_renders_helpfully() {
        let e = BuildError::DuplicateColumnName("body".into());
        assert!(e.to_string().contains("body"));
    }

    #[test]
    fn read_error_renders_section_and_column() {
        let e = ReadError::ChecksumMismatch {
            section: "fts/postings",
            column: " (column 'title')".into(),
        };
        let s = e.to_string();
        assert!(s.contains("fts/postings"));
        assert!(s.contains("title"));
    }

    #[test]
    fn fts_error_can_wrap_read_error() {
        let inner = ReadError::MissingKv("inf.fts.columns");
        let outer: FtsError = inner.into();
        assert!(matches!(outer, FtsError::Read(_)));
    }

    #[test]
    fn vector_error_renders_dim_mismatch() {
        let e = VectorError::DimensionMismatch {
            expected: 768,
            got: 384,
        };
        let s = e.to_string();
        assert!(s.contains("768") && s.contains("384"));
    }
}
