// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! The single public error type for the curated infino API.
//!
//! Public methods return `Result<T, InfinoError>`. The internal
//! per-stage error enums (`OpenError`, `BuildError`, `ReadError`,
//! `QueryError`, `MutationError`, `CommitError`, `StorageError`)
//! convert inward via `From`. The mappings are intentionally **coarse**
//! — they collapse many internal variants onto a small, stable public
//! set. `InfinoError` is `#[non_exhaustive]`, so finer variants (or
//! structured source chaining) can be added later without a breaking
//! change. Named `InfinoError` (not `Error`) to avoid colliding with
//! the `std::error::Error` trait at call sites and to read consistently
//! alongside `DataFusionError` / `ArrowError`.
//!
//! ## Boundary context
//!
//! Public API methods prefix the message with the operation (and catalog
//! table name when known), e.g. `not found: open_table(posts): posts`,
//! via [`InfinoError::with_context`]. Structured payload / `source()`
//! chaining can follow in later PRs.

use std::{error::Error, io};

use datafusion::{
    common::{Column, SchemaError as DfSchemaError, utils::datafusion_strsim::levenshtein},
    error::DataFusionError,
};
use object_store::Error as ObjectStoreError;

use crate::{
    memory::datafusion_pool::is_spill_limit_refusal,
    storage::{StorageError, error_chain, permission_denied_in_chain},
    superfile::BuildError as SuperfileBuildError,
    supertable::{
        error::{
            BuildError as SupertableBuildError, CommitError as SupertableCommitError, OpenError,
            QueryError,
        },
        manifest::ManifestLoadError,
        mutations::{CommitError as MutationCommitError, MutationError},
        schema::error::SchemaError,
    },
};

/// Coarse, stable error type returned by every public infino method.
///
/// Each variant carries a human-readable message (the originating
/// error's `Display`). The set is deliberately small; `#[non_exhaustive]`
/// keeps it open to growth without breaking downstream `match`es.
#[non_exhaustive]
#[derive(Debug, thiserror::Error)]
pub enum InfinoError {
    /// A named table, object, or column was not found.
    #[error("not found: {0}")]
    NotFound(String),

    /// A create conflicted with an existing name / object.
    #[error("already exists: {0}")]
    AlreadyExists(String),

    /// Schema or column validation failed: a row that does not fit the
    /// table's schema, or a schema write the table refused.
    ///
    /// The cause is carried typed, so a caller can tell a field-cap breach
    /// from a compare-and-set conflict from a type mismatch and answer each
    /// differently, instead of matching on the message text. Causes the
    /// engine does not classify further arrive as [`SchemaError::Invalid`].
    #[error("schema: {0}")]
    Schema(SchemaError),

    /// A predicate matched a different row count than required, or
    /// exceeded the mutation cap.
    #[error("cardinality: {0}")]
    Cardinality(String),

    /// Storage / I/O failure.
    #[error("io: {0}")]
    Io(String),

    /// The storage backend refused the credentials in use (HTTP 403 / 401).
    #[error("permission denied: {0}")]
    PermissionDenied(String),

    /// The query or search is wrong: it does not parse or plan, names a
    /// column or function that does not exist, or fails on the caller's own
    /// data (a bad cast). A failure inside the engine is `Io` or `Backend`;
    /// valid SQL the engine does not implement is `Unsupported`.
    #[error("query: {0}")]
    Query(String),

    /// A query exceeded the connection's memory budget (see
    /// [`ConnectOptions::with_connection_memory_budget_bytes`]). For SQL the
    /// engine spills first and only raises this when it still can't fit. Also
    /// raised when a SQL statement runs while the process is over its memory
    /// limit: 90% of the process's cgroup memory limit, or
    /// `memory.process_limit_bytes` in config.
    ///
    /// [`ConnectOptions::with_connection_memory_budget_bytes`]: crate::ConnectOptions::with_connection_memory_budget_bytes
    #[error("over budget: {0}")]
    OverBudget(String),

    /// A concurrent writer won the race: an optimistic-concurrency
    /// (compare-and-set) precondition failed and the operation's own retry
    /// budget was exhausted, or another writer in this process holds the
    /// table's writer slot exclusively (a schema change or hydrate), or has
    /// claimed it and is waiting for the appends, updates and deletes in
    /// flight to drain.
    ///
    /// **Retryable.** Nothing partial is left visible — the losing writer's
    /// manifest swap never published, and a mutation whose WAL did become
    /// durable is completed idempotently by the recovery sweep. Reissuing
    /// `append` / `update` / `delete` (ideally with backoff) resolves the
    /// predicate against fresh state and can succeed. Persistent conflicts
    /// mean genuine multi-writer contention on one table, not a fault.
    #[error("conflict: {0}")]
    Conflict(String),

    /// A writer of a later epoch took over the scope of this write's fence
    /// token (see [`IdempotencyToken::Fence`]), so this write was refused.
    /// **Not retryable**: the writer has been replaced, and every later
    /// write under its epoch is refused the same way.
    ///
    /// A refused append or update published nothing. A delete is different:
    /// its tombstones are written outside the table's commit, so one cut off
    /// while it ran may already have removed some or all of the rows it
    /// matched, and those rows stay removed (see `Supertable::delete_with_token`).
    /// Only rows committed before the takeover are removed that way.
    ///
    /// [`IdempotencyToken::Fence`]: crate::IdempotencyToken::Fence
    #[error("fenced: {0}")]
    Fenced(String),

    /// Backend / internal failure that doesn't map to a more specific
    /// variant.
    #[error("backend: {0}")]
    Backend(String),

    /// An invalid or conflicting configuration was supplied.
    #[error("config: {0}")]
    Config(String),

    /// The request is valid but uses something the engine does not support:
    /// a SQL feature DataFusion does not implement, a superfile the request
    /// read whose full-text index is older than this engine reads or was
    /// built under a removed analyzer, or a table whose term index is in a
    /// layout this engine no longer reads (the message says how to bring
    /// either forward). Retrying cannot help.
    #[error("unsupported: {0}")]
    Unsupported(String),

    /// The caller cancelled the operation through its [`QueryCancel`]
    /// handle, and the call returned early. A query writes no table data, so
    /// running it again with a fresh handle is safe.
    ///
    /// [`QueryCancel`]: crate::QueryCancel
    #[error("cancelled: {0}")]
    Cancelled(String),

    /// The hosted service could not be reached or did not answer in time: a
    /// connection that failed or broke, a timeout, or a 502, 503 or 504.
    /// It says nothing about the request itself, so the same request may
    /// succeed later. A write that timed out may still have been committed.
    ///
    /// An embedded write also returns this when it cannot tell whether it
    /// committed. Check the table before writing the rows again.
    #[error("unavailable: {0}")]
    Unavailable(String),
}

impl InfinoError {
    /// Prefix this error's message with `operation` or `operation(table)`.
    ///
    /// Used at public API boundaries so Display carries enough context
    /// without changing the variant shape. Example:
    /// `not found: open_table(posts): posts`.
    ///  not found: Kind of failure (the InfinoError variant)
    ///  open_table(posts): Public operation that failed (Operation open_table, catalog table posts)
    ///  posts: Detail / original message.
    pub(crate) fn with_context(self, operation: &'static str, table: Option<&str>) -> Self {
        let prefix = match table {
            Some(t) => format!("{operation}({t})"),
            None => operation.to_string(),
        };
        match self {
            Self::NotFound(m) => Self::NotFound(format!("{prefix}: {m}")),
            Self::AlreadyExists(m) => Self::AlreadyExists(format!("{prefix}: {m}")),
            // The only variant carrying a typed cause rather than a message.
            // Prefixing would mean flattening it back to text, which is the
            // thing this variant exists to avoid, so it passes through: the
            // schema error names its own column or cap already.
            Self::Schema(e) => Self::Schema(e),
            Self::Cardinality(m) => Self::Cardinality(format!("{prefix}: {m}")),
            Self::Io(m) => Self::Io(format!("{prefix}: {m}")),
            Self::PermissionDenied(m) => Self::PermissionDenied(format!("{prefix}: {m}")),
            Self::Query(m) => Self::Query(format!("{prefix}: {m}")),
            Self::OverBudget(m) => Self::OverBudget(format!("{prefix}: {m}")),
            Self::Conflict(m) => Self::Conflict(format!("{prefix}: {m}")),
            Self::Fenced(m) => Self::Fenced(format!("{prefix}: {m}")),
            Self::Backend(m) => Self::Backend(format!("{prefix}: {m}")),
            Self::Config(m) => Self::Config(format!("{prefix}: {m}")),
            Self::Unsupported(m) => Self::Unsupported(format!("{prefix}: {m}")),
            Self::Cancelled(m) => Self::Cancelled(format!("{prefix}: {m}")),
            Self::Unavailable(m) => Self::Unavailable(format!("{prefix}: {m}")),
        }
    }

    /// [`From<QueryError>`] for a query error held by reference, as one found
    /// inside a DataFusion error is. The match names every variant, so a new
    /// one has to choose its public variant rather than fall into `Query`.
    fn from_query_ref(e: &QueryError) -> Self {
        let variant = match e {
            QueryError::DataFusion(df) => return datafusion_error(df),
            QueryError::InvalidQuery(_) => InfinoError::Query,
            QueryError::Store(_) | QueryError::Parquet(_) => InfinoError::Io,
            QueryError::ManifestLoad(load) => manifest_load_variant(load),
            QueryError::Internal(_) => InfinoError::Backend,
            QueryError::Unsupported(_) => InfinoError::Unsupported,
            QueryError::OverBudget(_) => InfinoError::OverBudget,
            QueryError::PermissionDenied(_) => InfinoError::PermissionDenied,
        };
        variant(e.to_string())
    }
}

impl From<StorageError> for InfinoError {
    fn from(e: StorageError) -> Self {
        let msg = e.to_string();
        match e {
            StorageError::NotFound { .. } => InfinoError::NotFound(msg),
            StorageError::PreconditionFailed { .. } => InfinoError::Conflict(msg),
            StorageError::PermissionDenied { .. } => InfinoError::PermissionDenied(msg),
            StorageError::TransientExhausted { .. } | StorageError::Permanent { .. } => {
                InfinoError::Io(msg)
            }
        }
    }
}

/// `Query` is only for the caller's own mistakes: a query that does not parse
/// or plan, a search over a column the table does not index. Everything the
/// engine failed at on its own, mid-query, is something else, so a caller can
/// tell "fix the query" from "the engine failed":
///
/// | `QueryError` | public | why |
/// |---|---|---|
/// | `InvalidQuery` | `Query` | the request itself is wrong |
/// | `DataFusion` | by its cause | see [`datafusion_error`] |
/// | `Store`, `Parquet` | `Io` | a read failed; retrying can succeed |
/// | `ManifestLoad` | as a [`ManifestLoadError`] would | same failure, same answer |
/// | `Internal` | `Backend` | the engine broke its own invariant: a bug |
/// | `Unsupported` | `Unsupported` | a superfile whose full-text index is older than this engine reads, or under a removed analyzer, however the read was wrapped |
/// | `OverBudget`, `PermissionDenied` | the same names | |
impl From<QueryError> for InfinoError {
    fn from(e: QueryError) -> Self {
        InfinoError::from_query_ref(&e)
    }
}

/// Map a failure DataFusion returned from planning or running a query to the
/// public error. Our own errors cross a plan typed (see `From<QueryError> for
/// DataFusionError`), so the cause decides:
///
/// Checked in this order, the first match deciding:
///
/// | found | public |
/// |---|---|
/// | our [`QueryError`] anywhere in the chain | its own mapping and message |
/// | `ResourcesExhausted` at the root, however wrapped | `OverBudget`, the pool's message |
/// | refused credentials | `PermissionDenied` |
/// | a read that failed: storage, object store or io, in the chain | `Io` |
/// | `NotImplemented` | `Unsupported` |
/// | `Internal` from DataFusion's type coercion refusing a window's order type (see [`unrunnable_window_order`]) | `Unsupported` |
/// | `SQL`, `Plan`, `SchemaError`, `Configuration`, `ArrowError` | `Query`: the query or its data |
/// | `External` holding someone else's error (a regex that does not parse) | `Query` |
/// | a pushed-down predicate that failed on the data | `Query` |
/// | `Execution` while turning SQL into a logical plan (see [`datafusion_planning_error`]) | `Query` |
/// | anything else: `Execution`, `Internal`, a failed task | `Backend` |
///
/// An `External` error at the root that is neither ours nor storage's comes
/// from a DataFusion function rejecting its arguments, which only the caller
/// wrote. DataFusion's own `Execution` errors while a query runs are mixed (a
/// value the caller's function cannot take next to a missing partition), so
/// they count as ours until shown otherwise: a false `Backend` reads as an
/// engine fault the caller can report, a false `Query` blames the caller and
/// hides the bug.
pub(crate) fn datafusion_error(e: &DataFusionError) -> InfinoError {
    classify_datafusion_error(e, false)
}

/// [`datafusion_error`] for a failure turning SQL into a logical plan. No
/// optimizer has run and no data has been scanned yet, so DataFusion's own
/// `Execution` there is almost always a function rejecting the caller's
/// arguments (`arrow_cast(x, 'NotAType')`), and is the caller's. Anything we
/// read while planning (a search table function opening its table) fails with
/// our own error, typed, and keeps its own answer. The cost: the few planner
/// checks DataFusion raises as `Execution` for its own impossible states would
/// read as `Query` here.
pub(crate) fn datafusion_planning_error(e: &DataFusionError) -> InfinoError {
    classify_datafusion_error(e, true)
}

/// The name DataFusion's type-coercion analyzer rule gives the errors it
/// raises (`DataFusionError::Context("type_coercion", …)`).
const TYPE_COERCION_RULE: &str = "type_coercion";

/// How DataFusion's type coercion begins the `Internal` it raises for a
/// window whose `ORDER BY` has a type it cannot range over ("Cannot run range
/// queries on datatype: Duration(ms)").
const UNRUNNABLE_WINDOW_ORDER: &str = "Cannot run range queries on datatype: ";

/// Markers DataFusion writes before the full column list in a
/// `No field named X` schema error: after a period on the same line, or on a
/// line of its own, as DataFusion releases from 55 on write it.
const VALID_FIELDS_MARKERS: [&str; 2] = [". Valid fields are ", "\nValid fields are "];

/// Marker DataFusion writes before the missing field's name.
const FIELD_NOT_FOUND_MARKER: &str = "No field named ";

/// What a suggested name follows in a schema error. DataFusion writes the
/// same words when it finds a close name itself, so a message that already
/// has them gets no second suggestion.
const DID_YOU_MEAN: &str = "Did you mean";

/// A valid name is suggested for a missing one when the edits between them
/// are at most the longer name's length divided by this: half, the bar
/// DataFusion's own suggestion uses.
const SUGGESTION_EDITS_DIVISOR: usize = 2;

/// Most valid-field names to keep in a schema error before summarizing the
/// rest as `… and N more`. A `No field named X. Valid fields are …` error
/// enumerates every column of the schema; on a very wide table (thousands of
/// columns) that list alone runs to hundreds of kilobytes, bloating logs and
/// responses. The names kept are the ones closest to the missing field, so
/// the one the caller meant is among them however far down the table it is.
const MAX_LISTED_VALID_FIELDS: usize = 32;

/// Hard upper bound, in bytes, on a propagated query-error message. A backstop
/// for any over-long message the field-list cap does not shorten; past it the
/// message is cut on a UTF-8 boundary and an elision marker is appended.
const MAX_ERROR_MESSAGE_BYTES: usize = 4096;

/// Bound the size of a propagated DataFusion error message: first summarize an
/// enumerated valid-field list (see [`MAX_LISTED_VALID_FIELDS`]), then apply
/// the total-length backstop (see [`MAX_ERROR_MESSAGE_BYTES`]). A short message
/// with no field list passes through unchanged.
fn cap_error_message(msg: String) -> String {
    truncate_to_bytes(cap_valid_fields_list(msg), MAX_ERROR_MESSAGE_BYTES)
}

/// A column name as a caller writes it: without the table it is qualified
/// by, as DataFusion lists valid fields (`posts.title`).
fn unqualified(name: &str) -> &str {
    name.rsplit('.').next().unwrap_or(name)
}

/// How many edits apart two column names are, ignoring case, quotes and any
/// table qualifier. Comparing whole qualified names, as DataFusion 54 does,
/// counts the qualifier as edits: `agentconversationid` is 5 edits from
/// `conversationid` but 29 from `events.conversationid`.
fn edits_between(a: &str, b: &str) -> usize {
    let bare = |name: &str| unqualified(name).trim_matches('"').to_lowercase();
    levenshtein(&bare(a), &bare(b))
}

/// The valid name closest to `missing`, unqualified, when one is close
/// enough to suggest (see [`SUGGESTION_EDITS_DIVISOR`]); the earliest in
/// `names` among equally close ones.
pub(crate) fn closest_name<'a>(missing: &str, names: &[&'a str]) -> Option<&'a str> {
    let longest = |name: &str| {
        unqualified(missing)
            .chars()
            .count()
            .max(unqualified(name).chars().count())
    };
    names
        .iter()
        .map(|name| (edits_between(missing, name), *name))
        .filter(|(edits, name)| edits * SUGGESTION_EDITS_DIVISOR <= longest(name))
        .min_by_key(|(edits, _)| *edits)
        .map(|(_, name)| unqualified(name))
}

/// Join `names` with `, `, keeping the [`MAX_LISTED_VALID_FIELDS`] closest to
/// `missing`, closest first, and summarizing the rest as `… and N more`. A
/// list already within the cap is joined whole, in its own order. Any message
/// that enumerates a table's columns inherits that table's width: on a very
/// wide table (thousands of columns) the list alone runs to hundreds of
/// kilobytes and bloats logs and responses, so a message that includes one
/// bounds it here. Used both to bound a propagated DataFusion schema error
/// (below) and the projection check's own list of selectable columns.
pub(crate) fn capped_column_list(names: &[&str], missing: &str) -> String {
    if names.len() <= MAX_LISTED_VALID_FIELDS {
        return names.join(", ");
    }
    let mut ranked = names.to_vec();
    // A stable sort: equally close names keep the table's order.
    ranked.sort_by_cached_key(|name| edits_between(missing, name));
    let shown = ranked[..MAX_LISTED_VALID_FIELDS].join(", ");
    let more = names.len() - MAX_LISTED_VALID_FIELDS;
    format!("{shown}, … and {more} more")
}

/// In a `No field named X` error that lists the valid fields, suggest the
/// closest one when DataFusion has not, and keep the
/// [`MAX_LISTED_VALID_FIELDS`] closest names, replacing the rest with
/// `… and N more`. A message without a valid-fields list, or one within the
/// cap with nothing to suggest, is returned unchanged.
fn cap_valid_fields_list(msg: String) -> String {
    let Some((marker_at, marker)) = VALID_FIELDS_MARKERS
        .iter()
        .find_map(|marker| msg.find(marker).map(|at| (at, *marker)))
    else {
        return msg;
    };
    let (head, rest) = msg.split_at(marker_at);
    // DataFusion ends the message with a trailing period after the list.
    let list = &rest[marker.len()..];
    let list = list.strip_suffix('.').unwrap_or(list);
    let names: Vec<&str> = list.split(", ").collect();
    let missing = head
        .find(FIELD_NOT_FOUND_MARKER)
        .map(|at| &head[at + FIELD_NOT_FOUND_MARKER.len()..])
        .and_then(|name| name.split(". ").next())
        .map(|name| name.trim_end_matches('.'))
        .unwrap_or_default();
    let suggestion = if head.contains(DID_YOU_MEAN) {
        None
    } else {
        closest_name(missing, &names)
    };
    if names.len() <= MAX_LISTED_VALID_FIELDS && suggestion.is_none() {
        return msg;
    }
    let listed = capped_column_list(&names, missing);
    match suggestion {
        // `. Did you mean 'x'? Valid fields are …`, or the list on its own line.
        Some(name) => format!(
            "{}. {DID_YOU_MEAN} '{name}'?{}{listed}.",
            head.trim_end_matches('.'),
            marker.trim_start_matches('.')
        ),
        None => format!("{head}{marker}{listed}."),
    }
}

/// `e`'s message, with a missing column's error written from the error
/// itself rather than from DataFusion's wording of it: the closest valid name
/// suggested as the caller writes it, unqualified, and the
/// [`MAX_LISTED_VALID_FIELDS`] closest names listed first. DataFusion lists
/// a wide table's first names only, so the one meant would be missing.
/// Any other message is bounded as [`cap_error_message`] bounds it.
fn described(e: &DataFusionError) -> String {
    let full = e.to_string();
    let DataFusionError::SchemaError(schema, _) = e.find_root() else {
        return cap_error_message(full);
    };
    let DfSchemaError::FieldNotFound {
        field,
        valid_fields,
    } = schema.as_ref()
    else {
        return cap_error_message(full);
    };
    let theirs = schema.to_string();
    let ours = field_not_found(field, valid_fields);
    let msg = if full.contains(&theirs) {
        full.replacen(&theirs, &ours, 1)
    } else {
        ours
    };
    truncate_to_bytes(msg, MAX_ERROR_MESSAGE_BYTES)
}

/// `No field named X.`, the closest valid name, DataFusion's hint when the
/// name differs from a valid one only in case, and the valid names, closest
/// first, as [`capped_column_list`] bounds them.
fn field_not_found(field: &Column, valid_fields: &[Column]) -> String {
    let missing = field.quoted_flat_name();
    let names: Vec<String> = valid_fields.iter().map(Column::quoted_flat_name).collect();
    let refs: Vec<&str> = names.iter().map(String::as_str).collect();
    let mut msg = format!("{FIELD_NOT_FOUND_MARKER}{missing}");
    match closest_name(&missing, &refs) {
        Some(name) => msg.push_str(&format!(". {DID_YOU_MEAN} '{name}'?")),
        None => msg.push('.'),
    }
    if let Some(cased) = valid_fields.iter().find(|valid| {
        valid.name().eq_ignore_ascii_case(field.name()) && valid.name() != field.name()
    }) {
        msg.push_str(&format!(
            "\nColumn names are case sensitive. You can use double quotes to refer to the {} \
             column or disable the datafusion.sql_parser.enable_ident_normalization \
             configuration.",
            cased.quoted_flat_name()
        ));
    }
    if !refs.is_empty() {
        msg.push_str(&format!(
            "\nValid fields are {}.",
            capped_column_list(&refs, &missing)
        ));
    }
    msg
}

/// Cut `msg` to at most `max` bytes on a UTF-8 boundary, appending a marker
/// naming how many bytes were dropped. A message already within `max` is
/// returned unchanged.
fn truncate_to_bytes(msg: String, max: usize) -> String {
    if msg.len() <= max {
        return msg;
    }
    let mut end = max;
    while end > 0 && !msg.is_char_boundary(end) {
        end -= 1;
    }
    let dropped = msg.len() - end;
    format!("{}… ({dropped} more bytes elided)", &msg[..end])
}

fn classify_datafusion_error(e: &DataFusionError, planning: bool) -> InfinoError {
    if let Some(cause) = error_chain(e).find_map(|link| link.downcast_ref::<QueryError>()) {
        return InfinoError::from_query_ref(cause);
    }
    // A budget refusal keeps the pool's own message, however an operator
    // wrapped it (an external sort adds "Not enough memory to continue").
    if let DataFusionError::ResourcesExhausted(msg) = e.find_root() {
        return InfinoError::OverBudget(msg.clone());
    }
    // A query refused by the spill folder's limit, raised as an I/O error.
    if is_spill_limit_refusal(e) {
        return InfinoError::OverBudget(e.find_root().to_string());
    }
    let variant = if permission_denied_in_chain(e) {
        InfinoError::PermissionDenied
    } else if error_chain(e).any(is_failed_read) {
        InfinoError::Io
    } else {
        // Nothing of ours or the store's under it: DataFusion's own variant.
        match e.find_root() {
            DataFusionError::NotImplemented(_) => InfinoError::Unsupported,
            DataFusionError::Internal(msg) if unrunnable_window_order(e, msg) => {
                InfinoError::Unsupported
            }
            DataFusionError::SQL(..)
            | DataFusionError::Plan(_)
            | DataFusionError::SchemaError(..)
            | DataFusionError::Configuration(_)
            | DataFusionError::ArrowError(..)
            | DataFusionError::External(_) => InfinoError::Query,
            DataFusionError::Execution(_) if planning => InfinoError::Query,
            _ => InfinoError::Backend,
        }
    };
    variant(described(e))
}

/// Whether `e`, whose root `Internal` says `msg`, is DataFusion's type
/// coercion refusing a window ordered by a type it cannot range over (a time
/// difference, `Duration(ms)`). That is a query the engine does not run, which
/// the caller can rewrite, not a broken invariant. Only this message counts:
/// the same rule raises `Internal` for its own broken states too ("ORDER BY
/// column cannot be empty", "Unexpected time data type", a higher-order
/// function's lambda checks, a `BETWEEN` it fails to coerce), and those stay
/// `Backend`. A caller's own type mistakes there come as `Plan`.
fn unrunnable_window_order(e: &DataFusionError, msg: &str) -> bool {
    msg.starts_with(UNRUNNABLE_WINDOW_ORDER)
        && error_chain(e).any(|link| {
            matches!(
                link.downcast_ref::<DataFusionError>(),
                Some(DataFusionError::Context(rule, _)) if rule == TYPE_COERCION_RULE
            )
        })
}

/// Whether `link` is a read that failed: a storage, object store or io error.
/// A store saying it cannot do an operation at all (not implemented, not
/// supported) is not one: no retry changes that answer, and a scan only asks
/// a store for what it serves, so reaching one is our bug.
fn is_failed_read(link: &(dyn Error + 'static)) -> bool {
    if let Some(store) = link.downcast_ref::<ObjectStoreError>() {
        return !matches!(
            store,
            ObjectStoreError::NotImplemented { .. } | ObjectStoreError::NotSupported { .. }
        );
    }
    link.is::<StorageError>() || link.is::<io::Error>()
}

impl From<ManifestLoadError> for InfinoError {
    fn from(e: ManifestLoadError) -> Self {
        manifest_load_variant(&e)(e.to_string())
    }
}

/// The public variant a manifest load failure maps to, wherever it is met:
/// opening a table, or in the middle of a query. Returned as the variant's
/// constructor, so each caller wraps its own message (a mid-query failure
/// keeps its `manifest load error:` label).
fn manifest_load_variant(e: &ManifestLoadError) -> fn(String) -> InfinoError {
    if e.is_permission_denied() {
        return InfinoError::PermissionDenied;
    }
    match e {
        // The table this handle was reading has been dropped and purged, so
        // the name it was opened under no longer resolves to anything:
        // `NotFound`, not a backend fault, is what a caller must react to.
        ManifestLoadError::PointerVanished => InfinoError::NotFound,
        // A storage fault reading the manifest (the pointer probe or a part
        // load) is a transient I/O hiccup, not a permanent failure.
        // Surface it as `Io` so a caller can retry (e.g. against another
        // copy of the data) rather than treat it as a hard backend fault.
        ManifestLoadError::Storage(_) => InfinoError::Io,
        // A term index in a layout this engine no longer reads is fixed by
        // rebuilding it, which the message names; a read that failed may
        // succeed next time. A corrupt one is a fault, like a part whose
        // hash does not match.
        ManifestLoadError::TermIndex(t) if t.is_unsupported_version() => InfinoError::Unsupported,
        ManifestLoadError::TermIndex(t) if !t.calls_for_rebuild() => InfinoError::Io,
        _ => InfinoError::Backend,
    }
}

/// A superfile build failure, by whose it is: the caller's schema or data
/// (`Schema`), a valid choice we do not run yet (`Unsupported`), or ours
/// (`Backend`: an I/O or encoding failure while writing). A refused
/// credential under any of them keeps its own class. Exhaustive on purpose,
/// so a new variant has to be classified rather than read as the caller's.
impl From<SuperfileBuildError> for InfinoError {
    fn from(e: SuperfileBuildError) -> Self {
        if permission_denied_in_chain(&e) {
            return InfinoError::PermissionDenied(e.to_string());
        }
        match &e {
            SuperfileBuildError::MissingIdColumn(_)
            | SuperfileBuildError::IdColumnWrongType(..)
            | SuperfileBuildError::IdColumnMismatch(..)
            | SuperfileBuildError::FtsColumnMustBeLargeUtf8 { .. }
            | SuperfileBuildError::FtsColumnTypeInvalid { .. }
            | SuperfileBuildError::FtsListColumn { .. }
            | SuperfileBuildError::FTSSchemaMismatch(_)
            | SuperfileBuildError::DuplicateColumnName(_)
            | SuperfileBuildError::DuplicateLogicalName(_)
            | SuperfileBuildError::ReservedSeparatorInColumnName(_)
            | SuperfileBuildError::PositionOverflow { .. }
            | SuperfileBuildError::SchemaMismatch { .. }
            | SuperfileBuildError::ReservedPrefixInColumnName(_)
            | SuperfileBuildError::VectorDimOutOfRange { .. }
            | SuperfileBuildError::VectorDimMismatch { .. }
            | SuperfileBuildError::VectorSchemaMismatch(_)
            | SuperfileBuildError::VectorCountMismatch { .. }
            | SuperfileBuildError::WrongRowShape { .. }
            | SuperfileBuildError::BatchSchemaMismatch { .. }
            | SuperfileBuildError::FtsColumnMissing(_) => {
                InfinoError::Schema(SchemaError::Invalid {
                    reason: e.to_string(),
                })
            }
            SuperfileBuildError::VectorRerankCodecUnimplemented { .. } => {
                InfinoError::Unsupported(e.to_string())
            }
            // Decoding a superfile we wrote, a missing internal builder or an
            // empty merge input: never the caller's batch.
            SuperfileBuildError::VectorReadError
            | SuperfileBuildError::BatchReadError
            | SuperfileBuildError::Io(_)
            | SuperfileBuildError::Footer(_)
            | SuperfileBuildError::RangeFetch { .. } => InfinoError::Backend(e.to_string()),
        }
    }
}

impl From<SupertableBuildError> for InfinoError {
    fn from(e: SupertableBuildError) -> Self {
        if let Some(msg) = e.over_budget() {
            return InfinoError::OverBudget(msg.to_string());
        }
        if e.is_permission_denied() {
            return InfinoError::PermissionDenied(e.to_string());
        }
        if e.is_conflict() {
            return InfinoError::Conflict(e.to_string());
        }
        // Exhaustive on purpose, so a new variant has to be classified rather
        // than read as the caller's.
        let message = e.to_string();
        match e {
            // The superfile layer classifies its own failures.
            SupertableBuildError::Superfile(inner) => InfinoError::from(inner),
            // A table that already exists is the one schema cause with an
            // answer of its own.
            SupertableBuildError::Schema(SchemaError::TableExists { .. }) => {
                InfinoError::AlreadyExists(message)
            }
            // A held idempotency token reused by another write.
            SupertableBuildError::IdempotencyTokenReused(_) => InfinoError::AlreadyExists(message),
            // A fence token another writer has passed.
            SupertableBuildError::Fenced(_) => InfinoError::Fenced(message),
            // The cause is already classified; hand it to the caller whole
            // rather than flattening it into its own message.
            SupertableBuildError::Schema(schema) => InfinoError::Schema(schema),
            // The caller's table shape, batch or parameters.
            SupertableBuildError::NoDocsToBuild
            | SupertableBuildError::MissingIdColumn(_)
            | SupertableBuildError::IdColumnWrongType(..)
            | SupertableBuildError::IdColumnReserved(_)
            | SupertableBuildError::FtsColumnMissing { .. }
            | SupertableBuildError::FtsColumnMustBeLargeUtf8 { .. }
            | SupertableBuildError::FtsListColumn { .. }
            | SupertableBuildError::FtsBm25ParamsOutOfRange { .. }
            | SupertableBuildError::VectorColumnMissing { .. }
            | SupertableBuildError::VectorColumnNotFixedSizeList { .. }
            | SupertableBuildError::VectorColumnDimMismatch { .. }
            | SupertableBuildError::VectorColumnHasNulls { .. }
            | SupertableBuildError::VectorDimOutOfRange { .. }
            | SupertableBuildError::DuplicateLogicalName(_)
            | SupertableBuildError::ReservedSeparatorInColumnName(_)
            | SupertableBuildError::ReservedPrefixInColumnName(_)
            | SupertableBuildError::PartitionColumnMissing(_)
            | SupertableBuildError::HydrateRequiresNoIndex { .. }
            | SupertableBuildError::HydrateChunkTooLarge { .. } => {
                InfinoError::Schema(SchemaError::Invalid { reason: message })
            }
            // A bad setting: a zero hydrate `target_rows`.
            SupertableBuildError::HydrateZeroTargetRows => InfinoError::Config(message),
            // An input superfile in a format this engine does not read.
            SupertableBuildError::Unsupported(_) => InfinoError::Unsupported(message),
            // The caller's input reader failing during hydrate: I/O on their side.
            SupertableBuildError::HydrateInputRead(_) => InfinoError::Io(message),
            // A commit that found its table dropped and purged: the name no
            // longer resolves, the same answer the read path gives.
            SupertableBuildError::TableGone => InfinoError::NotFound(message),
            // A commit whose pointer swap lost its answer and whose table
            // history could not settle it: the rows may be committed.
            SupertableBuildError::OutcomeUnknown(_) => InfinoError::Unavailable(message),
            // Decided by the checks above, named here for completeness.
            SupertableBuildError::OverBudget(_) => InfinoError::OverBudget(message),
            SupertableBuildError::PermissionDenied(_) => InfinoError::PermissionDenied(message),
            // A commit that lost the schema compare-and-set is a lost race like
            // the other two: the writer retries it, and a caller that sees it
            // has had the retries spent on its behalf.
            SupertableBuildError::SupertableInUse
            | SupertableBuildError::WriteContention
            | SupertableBuildError::SchemaMoved { .. }
            | SupertableBuildError::GridMoved => InfinoError::Conflict(message),
            // Ours: a store, scratch file, thread pool or cache directory
            // failing while the write ran, none of it the caller's to fix.
            SupertableBuildError::Store(_)
            | SupertableBuildError::ScratchFull(_)
            | SupertableBuildError::ThreadPoolCreation(_)
            | SupertableBuildError::ReadAfterCommit(_)
            | SupertableBuildError::StorageConstruction(_)
            | SupertableBuildError::DiskCacheRootUnwritable(_) => InfinoError::Backend(message),
        }
    }
}

impl From<SupertableCommitError> for InfinoError {
    fn from(e: SupertableCommitError) -> Self {
        let msg = e.to_string();
        if e.is_fenced() {
            return InfinoError::Fenced(msg);
        }
        if e.is_permission_denied() {
            return InfinoError::PermissionDenied(msg);
        }
        match e {
            // Reached by commit paths that surface the typed error directly
            // (the append path converts to `BuildError::TableGone` first).
            SupertableCommitError::PointerVanished => InfinoError::NotFound(msg),
            SupertableCommitError::OutcomeUnknown(_) => InfinoError::Unavailable(msg),
            // The OCC retry budget ran out on a contended pointer / part CAS.
            e if e.is_conflict() => InfinoError::Conflict(msg),
            _ => InfinoError::Backend(msg),
        }
    }
}

impl From<OpenError> for InfinoError {
    fn from(e: OpenError) -> Self {
        if e.is_permission_denied() {
            return InfinoError::PermissionDenied(e.to_string());
        }
        if e.is_conflict() {
            return InfinoError::Conflict(e.to_string());
        }
        InfinoError::Backend(e.to_string())
    }
}

impl From<MutationError> for InfinoError {
    fn from(e: MutationError) -> Self {
        let msg = e.to_string();
        if e.is_fenced() {
            return InfinoError::Fenced(msg);
        }
        if e.is_conflict() {
            return InfinoError::Conflict(msg);
        }
        if e.is_permission_denied() {
            return InfinoError::PermissionDenied(msg);
        }
        // As for an append: the update's rows may be in the table.
        if e.is_outcome_unknown() {
            return InfinoError::Unavailable(msg);
        }
        match e {
            // Routes over-budget through From<QueryError> when the predicate
            // eval was the budget refusal.
            MutationError::PredicateEval(q) => InfinoError::from(q),
            MutationError::Storage(s) => InfinoError::from(s),
            MutationError::CardinalityMismatch { .. }
            | MutationError::MatchCountExceedsCap { .. } => InfinoError::Cardinality(msg),
            // Classifies exactly as the same rows would through `append`.
            MutationError::InvalidNewRows(b) => InfinoError::from(b),
            // Matches the read path: a purged table's name resolves to nothing.
            MutationError::TableGone => InfinoError::NotFound(msg),
            // As a reused token on an append is.
            MutationError::TokenReused(_) => InfinoError::AlreadyExists(msg),
            _ => InfinoError::Backend(msg),
        }
    }
}

impl From<MutationCommitError> for InfinoError {
    fn from(e: MutationCommitError) -> Self {
        if e.is_fenced() {
            return InfinoError::Fenced(e.to_string());
        }
        if let Some(msg) = e.over_budget() {
            return InfinoError::OverBudget(msg.to_string());
        }
        if e.is_conflict() {
            return InfinoError::Conflict(e.to_string());
        }
        if e.is_permission_denied() {
            return InfinoError::PermissionDenied(e.to_string());
        }
        // `Supertable::append` lands here, so this is the arm that decides what
        // appending to a purged table reports. Narrow on purpose: every other
        // append-flush failure keeps its existing `Backend` shape.
        if matches!(
            &e,
            MutationCommitError::AppendFlush(SupertableBuildError::TableGone)
        ) {
            return InfinoError::NotFound(e.to_string());
        }
        // A buffer the table's schema refuses at commit (a peer froze a
        // column in another type first) classifies as the same batch would
        // through a synchronous append.
        if let MutationCommitError::AppendFlush(SupertableBuildError::Schema(schema)) = &e {
            return InfinoError::from(SupertableBuildError::Schema(schema.clone()));
        }
        // A token reused with other rows, found held only once the commit
        // read a list newer than the handle's, is refused as it is when the
        // handle already held the list.
        if let MutationCommitError::AppendFlush(
            reused @ SupertableBuildError::IdempotencyTokenReused(_),
        ) = e
        {
            return InfinoError::from(reused);
        }
        // A commit that cannot tell whether it published, its append flush or
        // the mutation it stopped at: the rows may be in the table, as after a
        // write that timed out.
        if e.is_outcome_unknown() {
            return InfinoError::Unavailable(e.to_string());
        }
        InfinoError::Backend(e.to_string())
    }
}

#[cfg(test)]
mod tests {
    use arrow_schema::ArrowError;
    use parquet::errors::ParquetError;
    use uuid::Uuid;

    use super::*;
    use crate::{
        storage::StorageError,
        superfile::{
            LazyByteSourceError, ReadError,
            error::FtsError,
            format::fts::{REPAIR_RELEASE, VERSION_MIN_RELEASE},
        },
        supertable::{
            error::UnknownOutcome,
            manifest::term_index::TermIndexError,
            wal::{
                WalStoreError,
                pipeline::{AppendPhaseError, TombstonePhaseError},
            },
        },
    };

    /// A term index in a layout this engine no longer reads is `Unsupported`
    /// and names its repair; one that failed to load for now is retryable
    /// `Io`; a corrupt or vanished one is a fault, `Backend`; a refused
    /// credential stays one.
    #[test]
    fn a_term_index_failure_reaches_the_caller_by_its_cause() {
        let public = |e: TermIndexError| InfinoError::from(QueryError::from(e));
        let old = public(TermIndexError::UnsupportedVersion {
            what: "root",
            found: 2,
            expected: 3,
        });
        assert!(matches!(old, InfinoError::Unsupported(_)), "{old}");
        assert!(old.to_string().contains("optimize()"), "{old}");
        assert!(matches!(
            public(TermIndexError::Storage(StorageError::TransientExhausted {
                uri: "u".into(),
                source: "timeout".into(),
            })),
            InfinoError::Io(_)
        ));
        for corrupt in [
            TermIndexError::HashMismatch,
            TermIndexError::Malformed("bad magic".into()),
            TermIndexError::Storage(StorageError::NotFound { uri: "u".into() }),
        ] {
            assert!(matches!(public(corrupt), InfinoError::Backend(_)));
        }
        assert!(matches!(
            public(TermIndexError::Storage(StorageError::PermissionDenied {
                uri: "u".into()
            })),
            InfinoError::PermissionDenied(_)
        ));
    }

    #[test]
    fn display_messages_are_prefixed() {
        assert_eq!(
            InfinoError::NotFound("t".into()).to_string(),
            "not found: t"
        );
        assert_eq!(
            InfinoError::AlreadyExists("t".into()).to_string(),
            "already exists: t"
        );
        assert_eq!(
            InfinoError::Schema(SchemaError::Invalid { reason: "t".into() }).to_string(),
            "schema: t"
        );
        assert_eq!(
            InfinoError::Cardinality("t".into()).to_string(),
            "cardinality: t"
        );
        assert_eq!(InfinoError::Io("t".into()).to_string(), "io: t");
        assert_eq!(InfinoError::Query("t".into()).to_string(), "query: t");
        assert_eq!(InfinoError::Conflict("t".into()).to_string(), "conflict: t");
        assert_eq!(InfinoError::Backend("t".into()).to_string(), "backend: t");
        assert_eq!(InfinoError::Config("t".into()).to_string(), "config: t");
        assert_eq!(
            InfinoError::Cancelled("t".into()).to_string(),
            "cancelled: t"
        );
    }

    #[test]
    fn with_context_prefixes_operation_and_table() {
        let err = InfinoError::NotFound("posts".into()).with_context("open_table", Some("posts"));
        assert_eq!(err.to_string(), "not found: open_table(posts): posts");

        let err = InfinoError::Cardinality("mismatch".into()).with_context("update", None);
        assert_eq!(err.to_string(), "cardinality: update: mismatch");

        let err = InfinoError::Conflict("lost the CAS".into()).with_context("delete", None);
        assert_eq!(err.to_string(), "conflict: delete: lost the CAS");

        let err = InfinoError::Cancelled("the query was cancelled".into())
            .with_context("query_sql", None);
        assert!(
            matches!(err, InfinoError::Cancelled(_)),
            "keeps its variant"
        );
        assert_eq!(
            err.to_string(),
            "cancelled: query_sql: the query was cancelled"
        );
    }

    #[test]
    fn from_storage_error_maps_each_variant() {
        assert!(matches!(
            InfinoError::from(StorageError::NotFound { uri: "u".into() }),
            InfinoError::NotFound(_)
        ));
        assert!(matches!(
            InfinoError::from(StorageError::PreconditionFailed { uri: "u".into() }),
            InfinoError::Conflict(_)
        ));
        assert!(matches!(
            InfinoError::from(StorageError::TransientExhausted {
                uri: "u".into(),
                source: "x".into()
            }),
            InfinoError::Io(_)
        ));
        assert!(matches!(
            InfinoError::from(StorageError::Permanent {
                uri: "u".into(),
                source: "x".into()
            }),
            InfinoError::Io(_)
        ));
    }

    #[test]
    fn from_query_and_build_errors() {
        assert!(matches!(
            InfinoError::from(QueryError::InvalidQuery("p".into())),
            InfinoError::Query(_)
        ));
        // A budget refusal keeps its own variant rather than collapsing to Query.
        assert!(matches!(
            InfinoError::from(QueryError::OverBudget("b".into())),
            InfinoError::OverBudget(_)
        ));
        assert!(matches!(
            InfinoError::from(SuperfileBuildError::MissingIdColumn("c".into())),
            InfinoError::Schema(_)
        ));
        assert!(matches!(
            InfinoError::from(SupertableBuildError::NoDocsToBuild),
            InfinoError::Schema(_)
        ));
    }

    /// A build failure on our side (a store, scratch file or encoding step
    /// failing while the write ran) is `Backend`, never the `Schema` a
    /// caller's own table shape gets; a valid choice we do not run yet is
    /// `Unsupported`, and the superfile layer's failures keep their class
    /// through the supertable's wrapper.
    #[test]
    fn a_build_failure_is_classified_by_whose_it_is() {
        let io = || SuperfileBuildError::Io(io::Error::other("disk full"));
        let codec = || SuperfileBuildError::VectorRerankCodecUnimplemented {
            column: "emb".into(),
            codec: "pq",
        };
        let cases: [(InfinoError, fn(&InfinoError) -> bool); 9] = [
            (
                InfinoError::from(SuperfileBuildError::BatchReadError),
                |e| matches!(e, InfinoError::Backend(_)),
            ),
            (
                InfinoError::from(SupertableBuildError::Store(
                    "term-index write timed out".into(),
                )),
                |e| matches!(e, InfinoError::Backend(_)),
            ),
            (
                InfinoError::from(SupertableBuildError::ThreadPoolCreation(
                    "no threads".into(),
                )),
                |e| matches!(e, InfinoError::Backend(_)),
            ),
            (InfinoError::from(io()), |e| {
                matches!(e, InfinoError::Backend(_))
            }),
            (
                InfinoError::from(SupertableBuildError::Superfile(io())),
                |e| matches!(e, InfinoError::Backend(_)),
            ),
            (InfinoError::from(codec()), |e| {
                matches!(e, InfinoError::Unsupported(_))
            }),
            (
                InfinoError::from(SupertableBuildError::Superfile(codec())),
                |e| matches!(e, InfinoError::Unsupported(_)),
            ),
            (
                InfinoError::from(SupertableBuildError::Superfile(
                    SuperfileBuildError::MissingIdColumn("c".into()),
                )),
                |e| matches!(e, InfinoError::Schema(_)),
            ),
            (
                InfinoError::from(SupertableBuildError::MissingIdColumn("c".into())),
                |e| matches!(e, InfinoError::Schema(_)),
            ),
        ];
        for (got, expected) in cases {
            assert!(expected(&got), "got {got:?}");
        }
    }

    /// A full-text index too old to read is the caller's to fix by
    /// reindexing, not an engine fault or a retryable read, and the message
    /// that reaches them says how.
    #[test]
    fn an_index_too_old_to_read_is_unsupported_and_says_to_reindex() {
        let too_old = ReadError::Fts(Box::new(FtsError::IndexTooOld { version: 6 }));
        let public = InfinoError::from(QueryError::from(too_old));
        assert!(matches!(public, InfinoError::Unsupported(_)), "{public:?}");
        let message = public.to_string();
        assert!(
            message.contains(&format!("infino < {VERSION_MIN_RELEASE}"))
                && message.contains(REPAIR_RELEASE)
                && message.contains("ascii_lower"),
            "{message}"
        );
    }

    #[test]
    fn refused_credentials_route_to_permission_denied_through_every_wrapper() {
        // The condition a caller reacts to by supplying fresh credentials, so
        // it must not arrive as a generic Io/Backend/Query fault on any path.
        let denied = || StorageError::PermissionDenied { uri: "u".into() };

        // Direct storage op.
        assert!(matches!(
            InfinoError::from(denied()),
            InfinoError::PermissionDenied(_)
        ));
        // Manifest / part load — otherwise a retryable Io.
        assert!(matches!(
            InfinoError::from(ManifestLoadError::Storage(denied())),
            InfinoError::PermissionDenied(_)
        ));
        // Open, build, and commit paths — otherwise Backend or Schema.
        assert!(matches!(
            InfinoError::from(OpenError::Storage(denied())),
            InfinoError::PermissionDenied(_)
        ));
        assert!(matches!(
            InfinoError::from(SupertableBuildError::StorageConstruction(denied())),
            InfinoError::PermissionDenied(_)
        ));
        assert!(matches!(
            InfinoError::from(SupertableCommitError::Storage(denied())),
            InfinoError::PermissionDenied(_)
        ));
        // Mutation and its commit wrapper — otherwise Backend.
        assert!(matches!(
            InfinoError::from(MutationError::Storage(denied())),
            InfinoError::PermissionDenied(_)
        ));
        assert!(matches!(
            InfinoError::from(MutationCommitError::AppendFlush(
                SupertableBuildError::StorageConstruction(denied())
            )),
            InfinoError::PermissionDenied(_)
        ));
        // Query path — otherwise a caller-fault Query (a 400 at an HTTP
        // boundary), which is the one mislabel that hides the real cause.
        assert!(matches!(
            InfinoError::from(QueryError::PermissionDenied("q".into())),
            InfinoError::PermissionDenied(_)
        ));
        assert!(matches!(
            InfinoError::from(QueryError::ManifestLoad(ManifestLoadError::Storage(
                denied()
            ))),
            InfinoError::PermissionDenied(_)
        ));
    }

    #[test]
    fn an_ordinary_storage_fault_is_still_io_not_permission_denied() {
        // The near miss: a permanent storage fault is not a credential
        // problem, and fresh credentials would not fix it.
        assert!(matches!(
            InfinoError::from(StorageError::Permanent {
                uri: "u".into(),
                source: "bad region".into(),
            }),
            InfinoError::Io(_)
        ));
    }

    /// `Query` is the caller's mistake alone. What the engine fails at in the
    /// middle of a query maps elsewhere, so a caller can tell "fix the query"
    /// from "the engine failed" without reading the message.
    #[test]
    fn a_query_error_is_the_callers_only_when_the_request_is_wrong() {
        let ordinary_storage_fault = || StorageError::Permanent {
            uri: "u".into(),
            source: "bad region".into(),
        };
        // The request itself is wrong.
        assert!(matches!(
            InfinoError::from(QueryError::InvalidQuery("unknown vector column".into())),
            InfinoError::Query(_)
        ));
        assert!(matches!(
            InfinoError::from(QueryError::InvalidQuery("p".into())),
            InfinoError::Query(_)
        ));
        // A read failed: retrying can succeed.
        assert!(matches!(
            InfinoError::from(QueryError::Store("s".into())),
            InfinoError::Io(_)
        ));
        assert!(matches!(
            InfinoError::from(QueryError::Parquet("p".into())),
            InfinoError::Io(_)
        ));
        // A manifest load answers the same mid-query as it does on open.
        assert!(matches!(
            InfinoError::from(QueryError::ManifestLoad(ManifestLoadError::Storage(
                ordinary_storage_fault()
            ))),
            InfinoError::Io(_)
        ));
        assert!(matches!(
            InfinoError::from(QueryError::ManifestLoad(ManifestLoadError::PointerVanished)),
            InfinoError::NotFound(_)
        ));
        // The engine's own invariants.
        assert!(matches!(
            InfinoError::from(QueryError::Internal("_id column missing".into())),
            InfinoError::Backend(_)
        ));
        // The budget refusal keeps its own, already labelled message.
        assert_eq!(
            InfinoError::from(QueryError::OverBudget("during scan, over".into())).to_string(),
            "over budget: during scan, over"
        );
        // The message is the internal error's, unchanged.
        assert_eq!(
            InfinoError::from(QueryError::Store("s".into())).to_string(),
            "io: superfile store error during query: s"
        );
    }

    /// A window order type coercion cannot range over is `Unsupported`,
    /// planning or not. Any other `Internal` from that rule, and the same
    /// message from anywhere else, is still a fault.
    #[test]
    fn a_window_order_type_coercion_refuses_is_unsupported() {
        let under = |rule: &str, msg: &str| {
            DataFusionError::Context(rule.into(), Box::new(DataFusionError::Internal(msg.into())))
        };
        let refused = under(
            TYPE_COERCION_RULE,
            "Cannot run range queries on datatype: Duration(ms)",
        );
        assert!(matches!(
            datafusion_error(&refused),
            InfinoError::Unsupported(_)
        ));
        assert!(matches!(
            datafusion_planning_error(&refused),
            InfinoError::Unsupported(_)
        ));
        for broken in [
            under(TYPE_COERCION_RULE, "ORDER BY column cannot be empty"),
            under(TYPE_COERCION_RULE, "Unexpected time data type Date32"),
            under(
                "optimize_projections",
                "Cannot run range queries on datatype: Duration(ms)",
            ),
        ] {
            assert!(
                matches!(datafusion_error(&broken), InfinoError::Backend(_)),
                "{broken}"
            );
            assert!(
                matches!(datafusion_planning_error(&broken), InfinoError::Backend(_)),
                "{broken}"
            );
        }
    }

    /// DataFusion's own `Execution` is the caller's only while planning; a
    /// broken invariant and our own errors keep their answer either way.
    #[test]
    fn an_execution_error_is_the_callers_only_while_planning() {
        let execution = DataFusionError::Execution("bad argument".into());
        assert!(matches!(
            datafusion_planning_error(&execution),
            InfinoError::Query(_)
        ));
        assert!(matches!(
            datafusion_error(&execution),
            InfinoError::Backend(_)
        ));
        let invariant = DataFusionError::Internal("bug".into());
        assert!(matches!(
            datafusion_planning_error(&invariant),
            InfinoError::Backend(_)
        ));
        let ours = DataFusionError::from(QueryError::Internal("bug".into()));
        assert!(matches!(
            datafusion_planning_error(&ours),
            InfinoError::Backend(_)
        ));
    }

    /// A DataFusion failure maps by what caused it, not by DataFusion's own
    /// variant alone: our errors cross a plan typed and keep their answer.
    #[test]
    fn a_datafusion_failure_maps_by_its_cause() {
        let ours = |e: QueryError| DataFusionError::from(e);
        // Our own error inside the plan decides, with its own message.
        let err = datafusion_error(&ours(QueryError::Store("bucket timed out".into())));
        assert!(
            matches!(&err, InfinoError::Io(m) if m == "superfile store error during query: bucket timed out"),
            "{err:?}"
        );
        assert!(matches!(
            datafusion_error(&ours(QueryError::InvalidQuery("no full-text index".into()))),
            InfinoError::Query(_)
        ));
        assert!(matches!(
            datafusion_error(&ours(QueryError::Internal("_id column missing".into()))),
            InfinoError::Backend(_)
        ));
        // Wrapped by DataFusion on the way out, it still decides.
        assert!(matches!(
            datafusion_error(&ours(QueryError::Store("s".into())).context("scan")),
            InfinoError::Io(_)
        ));
        // Storage under DataFusion's own variants is a failed read.
        assert!(matches!(
            datafusion_error(&DataFusionError::IoError(io::Error::other("reset"))),
            InfinoError::Io(_)
        ));
        // DataFusion's own classes.
        let plan = |m: &str| DataFusionError::Plan(m.into());
        assert!(matches!(
            datafusion_error(&plan("No field named ghost")),
            InfinoError::Query(_)
        ));
        assert!(matches!(
            datafusion_error(&DataFusionError::ArrowError(
                Box::new(ArrowError::DivideByZero),
                None
            )),
            InfinoError::Query(_)
        ));
        assert!(matches!(
            datafusion_error(&DataFusionError::ResourcesExhausted("spill".into())),
            InfinoError::OverBudget(_)
        ));
        // DataFusion refuses a spill past the folder's limit with an I/O error.
        assert!(matches!(
            datafusion_error(&DataFusionError::IoError(io::Error::other(
                "The used disk space during the spilling process has exceeded the allowable \
                 limit of 1.0 MB. Please try increasing the config: \
                 `datafusion.runtime.max_temp_directory_size`."
            ))),
            InfinoError::OverBudget(_)
        ));
        assert!(matches!(
            datafusion_error(&DataFusionError::NotImplemented("LATERAL".into())),
            InfinoError::Unsupported(_)
        ));
        // Mixed or ours: counted as ours, so it is logged and looked at.
        for e in [
            DataFusionError::Execution("Partition 3 not found".into()),
            DataFusionError::Internal("bug".into()),
        ] {
            assert!(
                matches!(datafusion_error(&e), InfinoError::Backend(_)),
                "{e:?}"
            );
        }
    }

    /// A `No field named X` schema error over a very wide table enumerates
    /// every column, which on thousands of columns runs to hundreds of
    /// kilobytes. The mapping keeps the cause and a short sample of the valid
    /// names, summarizes the rest, and stays well under the byte backstop.
    #[test]
    fn a_wide_schema_field_error_is_bounded() {
        const COLUMNS: usize = 5_000;
        let valid_fields: Vec<Column> = (0..COLUMNS)
            .map(|i| Column::new_unqualified(format!("col{i}")))
            .collect();
        let wide = DataFusionError::SchemaError(
            Box::new(DfSchemaError::FieldNotFound {
                field: Box::new(Column::new_unqualified("ghost")),
                valid_fields,
            }),
            Box::new(None),
        );

        let InfinoError::Query(msg) = datafusion_error(&wide) else {
            panic!("a schema error is the caller's query");
        };
        assert!(msg.contains("No field named"), "keeps the cause: {msg}");
        assert!(msg.contains("ghost"), "names the missing field: {msg}");
        // First MAX_LISTED_VALID_FIELDS names kept, the rest summarized.
        assert!(
            msg.contains("col0, "),
            "keeps a sample of valid names: {msg}"
        );
        assert!(
            msg.contains(&format!("and {} more", COLUMNS - MAX_LISTED_VALID_FIELDS)),
            "summarizes the tail: {msg}"
        );
        assert!(
            !msg.contains(&format!("col{}", COLUMNS - 1)),
            "does not enumerate every column: {msg}"
        );
        assert!(
            msg.len() <= MAX_ERROR_MESSAGE_BYTES,
            "bounded under the backstop: {} bytes",
            msg.len()
        );
    }

    /// `capped_column_list` joins a short list whole and, past the cap, keeps a
    /// representative prefix plus an `… and N more` summary rather than every
    /// name — the bound any message that enumerates a wide table's columns
    /// relies on.
    #[test]
    fn capped_column_list_bounds_a_wide_list() {
        assert_eq!(capped_column_list(&["a", "b", "c"], "ghost"), "a, b, c");

        const COLUMNS: usize = 5_000;
        let names: Vec<String> = (0..COLUMNS).map(|i| format!("col{i}")).collect();
        let refs: Vec<&str> = names.iter().map(String::as_str).collect();
        let capped = capped_column_list(&refs, "ghost");
        assert!(capped.starts_with("col0, "), "keeps a sample: {capped}");
        assert!(
            capped.ends_with(&format!("and {} more", COLUMNS - MAX_LISTED_VALID_FIELDS)),
            "summarizes the tail: {capped}"
        );
        assert!(
            !capped.contains(&format!("col{}", COLUMNS - 1)),
            "does not enumerate every column: {capped}"
        );

        // Exactly at the cap: joined whole, no summary.
        let at_cap: Vec<String> = (0..MAX_LISTED_VALID_FIELDS)
            .map(|i| format!("c{i}"))
            .collect();
        let at_cap_refs: Vec<&str> = at_cap.iter().map(String::as_str).collect();
        assert!(
            !capped_column_list(&at_cap_refs, "ghost").contains("more"),
            "at the cap, joins whole"
        );
    }

    /// The shape of a wide event table: thousands of columns, the one the
    /// caller meant far past the first [`MAX_LISTED_VALID_FIELDS`].
    const WIDE_COLUMNS: usize = 1_919;
    /// Where the meant column sits in [`WIDE_COLUMNS`].
    const MEANT_AT: usize = 1_500;
    /// A table name as long as event exports carry. DataFusion 54 compares
    /// the qualified name, so behind a short one (`events.`) it suggests the
    /// column itself; behind this one it does not.
    const WIDE_TABLE: &str = "app_000001_assistant_events_hourly";

    fn wide_event_columns() -> Vec<String> {
        let mut names: Vec<String> = (0..WIDE_COLUMNS)
            .map(|i| format!("segmentflag{i}"))
            .collect();
        names[1] = "agentid".into();
        names[2] = "agentinputtokencount".into();
        names[MEANT_AT] = "conversationid".into();
        names
    }

    /// A name made up by analogy with its neighbours (`agentconversationid`
    /// beside `agentid`) gets the column it meant suggested and listed first,
    /// though it sits far down the table. DataFusion 54 compares the
    /// qualified names and suggests nothing; the first 32 names would never
    /// have reached it.
    #[test]
    fn a_wide_schema_field_error_suggests_the_closest_name() {
        let valid_fields: Vec<Column> = wide_event_columns()
            .into_iter()
            .map(|name| Column::new(Some(WIDE_TABLE), name))
            .collect();
        let err = DataFusionError::SchemaError(
            Box::new(DfSchemaError::FieldNotFound {
                field: Box::new(Column::new_unqualified("agentconversationid")),
                valid_fields,
            }),
            Box::new(None),
        );
        let InfinoError::Query(msg) = datafusion_error(&err) else {
            panic!("a schema error is the caller's query");
        };
        assert!(
            msg.contains(&format!(
                "No field named agentconversationid. Did you mean 'conversationid'?\nValid fields are {WIDE_TABLE}.conversationid, "
            )),
            "suggests the meant column and lists it first: {msg}"
        );
        assert!(
            msg.ends_with(&format!(
                "and {} more.",
                WIDE_COLUMNS - MAX_LISTED_VALID_FIELDS
            )),
            "still bounded: {msg}"
        );
    }

    /// Nothing close enough, nothing suggested: the list is bounded as before.
    #[test]
    fn a_name_like_no_column_gets_no_suggestion() {
        let names = wide_event_columns();
        let refs: Vec<&str> = names.iter().map(String::as_str).collect();
        assert_eq!(closest_name("ghost", &refs), None);
        assert_eq!(
            closest_name("ConversationID", &refs),
            Some("conversationid")
        );
        assert_eq!(
            closest_name("events.conversatonid", &refs),
            Some("conversationid")
        );
    }

    /// DataFusion 55 writes the list on a line of its own and makes its own
    /// suggestion: the list is still bounded, and no second suggestion is
    /// added.
    #[test]
    fn the_list_on_its_own_line_is_bounded_too() {
        let names = wide_event_columns();
        let list = names.join(", ");
        let own = format!(
            "No field named agentconversationid. Did you mean 'conversationid'?\nValid fields are {list}."
        );
        let capped = cap_valid_fields_list(own);
        assert_eq!(
            capped.matches(DID_YOU_MEAN).count(),
            1,
            "one suggestion: {capped}"
        );
        assert!(
            capped.contains("?\nValid fields are conversationid, "),
            "closest first: {capped}"
        );
        assert!(capped.ends_with(&format!(
            "and {} more.",
            WIDE_COLUMNS - MAX_LISTED_VALID_FIELDS
        )));
        // Without DataFusion's suggestion, ours goes before the list.
        let bare = format!("No field named agentconversationid.\nValid fields are {list}.");
        let ours = cap_valid_fields_list(bare);
        assert!(
            ours.starts_with("No field named agentconversationid. Did you mean 'conversationid'?\nValid fields are conversationid, "),
            "suggests before the list: {ours}"
        );
    }

    /// The byte backstop cuts any over-long message on a UTF-8 boundary, even
    /// one with no valid-field list to summarize, and keeps its head.
    #[test]
    fn an_over_long_message_is_truncated_on_a_char_boundary() {
        // Multi-byte chars straddling the cap must not split mid-codepoint.
        let long = "π".repeat(MAX_ERROR_MESSAGE_BYTES);
        let InfinoError::Query(msg) = datafusion_error(&DataFusionError::Plan(long)) else {
            panic!("a plan error is the caller's query");
        };
        assert!(
            msg.len() <= MAX_ERROR_MESSAGE_BYTES + 64,
            "bounded to the backstop plus the marker: {} bytes",
            msg.len()
        );
        assert!(
            msg.contains("more bytes elided"),
            "marks the elision: {msg}"
        );
        // Cutting mid-codepoint would have panicked; reaching here, with the
        // head intact, proves the cut landed on a char boundary.
        assert!(
            msg.starts_with("Error during planning: π"),
            "keeps the head: {msg}"
        );
    }

    /// A SQL scan reads a superfile through an object store, so a range fetch
    /// reaches the plan under the store's error, typed: refused credentials
    /// are found under it, and any other range-fetch failure is a read that
    /// failed.
    #[test]
    fn a_range_fetch_inside_a_scan_is_classified_by_its_kind() {
        let in_scan = |fetch: LazyByteSourceError| {
            datafusion_error(&DataFusionError::ParquetError(Box::new(
                ParquetError::External(Box::new(ObjectStoreError::Generic {
                    store: "SuperfileObjectStore",
                    source: Box::new(fetch),
                })),
            )))
        };
        assert!(matches!(
            in_scan(LazyByteSourceError::Storage(
                StorageError::PermissionDenied { uri: "u".into() }
            )),
            InfinoError::PermissionDenied(_)
        ));
        assert!(matches!(
            in_scan(LazyByteSourceError::ShortRead {
                start: 0,
                requested: 8,
                got: 4
            }),
            InfinoError::Io(_)
        ));
        assert!(matches!(
            in_scan(LazyByteSourceError::OutOfBounds {
                start: 9,
                len: 1,
                size: 4
            }),
            InfinoError::Io(_)
        ));
    }

    /// The chain branches: refused credentials, a failed read, a store that
    /// cannot do an operation at all, our error under arrow and parquet
    /// wrappers, and another crate's error a DataFusion function returned.
    #[test]
    fn a_datafusion_failure_is_classified_through_its_whole_chain() {
        let external = |e: Box<dyn Error + Send + Sync>| DataFusionError::External(e);
        assert!(matches!(
            datafusion_error(&external(Box::new(StorageError::PermissionDenied {
                uri: "u".into()
            }))),
            InfinoError::PermissionDenied(_)
        ));
        assert!(matches!(
            datafusion_error(&DataFusionError::ObjectStore(Box::new(
                ObjectStoreError::Generic {
                    store: "s3",
                    source: "connection reset".into(),
                }
            ))),
            InfinoError::Io(_)
        ));
        // A store refusing an operation outright is not a read that failed.
        assert!(matches!(
            datafusion_error(&DataFusionError::ObjectStore(Box::new(
                ObjectStoreError::NotImplemented {
                    operation: "put".into(),
                    implementer: "store".into(),
                }
            ))),
            InfinoError::Backend(_)
        ));
        // Our error still decides under arrow's and parquet's own wrappers.
        let ours = || Box::new(QueryError::Store("s".into()));
        assert!(matches!(
            datafusion_error(&DataFusionError::ArrowError(
                Box::new(ArrowError::ExternalError(ours())),
                None
            )),
            InfinoError::Io(_)
        ));
        assert!(matches!(
            datafusion_error(&DataFusionError::ParquetError(Box::new(
                ParquetError::External(ours())
            ))),
            InfinoError::Io(_)
        ));
        // Another crate's error, returned by a DataFusion function rejecting
        // the caller's argument (an invalid regex), is the caller's.
        assert!(matches!(
            datafusion_error(&external("regex parse error".into())),
            InfinoError::Query(_)
        ));
    }

    /// A parquet failure is a corrupt or unread file: the engine's, not the
    /// caller's. Predicates never run inside the scan, so none can fail there.
    #[test]
    fn a_parquet_failure_is_the_engines() {
        assert!(matches!(
            datafusion_error(&DataFusionError::ParquetError(Box::new(
                ParquetError::General("bad footer".into())
            ))),
            InfinoError::Backend(_)
        ));
    }

    /// Another writer holding the table's writer slot is the same retryable
    /// condition as a lost commit race, not a schema problem.
    #[test]
    fn a_taken_writer_slot_is_a_conflict() {
        assert!(matches!(
            InfinoError::from(SupertableBuildError::SupertableInUse),
            InfinoError::Conflict(_)
        ));
    }

    #[test]
    fn from_commit_and_open_errors_are_backend() {
        assert!(matches!(
            InfinoError::from(SupertableCommitError::Encode("e".into())),
            InfinoError::Backend(_)
        ));
        assert!(matches!(
            InfinoError::from(OpenError::ManifestListParse("m".into())),
            InfinoError::Backend(_)
        ));
    }

    #[test]
    fn manifest_pointer_vanished_is_not_found_but_a_storage_fault_is_retryable_io() {
        // A dropped-and-purged pointer is a hard "gone" — NotFound.
        assert!(matches!(
            InfinoError::from(ManifestLoadError::PointerVanished),
            InfinoError::NotFound(_)
        ));
        // A storage fault reading the manifest is transient I/O, so a caller
        // can retry — Io (a retryable status at the serving layer), not a hard
        // backend fault.
        assert!(matches!(
            InfinoError::from(ManifestLoadError::Storage(
                StorageError::TransientExhausted {
                    uri: "p".into(),
                    source: "blip".into(),
                }
            )),
            InfinoError::Io(_)
        ));
    }

    #[test]
    fn over_budget_routes_through_wrappers() {
        // A budget refusal nested under a wrapper (here the commit's
        // append-flush phase) still routes to OverBudget: each wrapper's
        // over_budget() delegates to the inner error's.
        let nested =
            MutationCommitError::AppendFlush(SupertableBuildError::OverBudget("deep".into()));
        assert!(matches!(
            InfinoError::from(nested),
            InfinoError::OverBudget(_)
        ));
        // A non-budget error in the same wrapper stays a generic backend error.
        assert!(matches!(
            InfinoError::from(MutationCommitError::AppendFlush(
                SupertableBuildError::NoDocsToBuild
            )),
            InfinoError::Backend(_)
        ));
    }

    /// Every CAS-loss shape a public mutation can hit must arrive as the
    /// retryable `Conflict`, not as an opaque `Backend`. One assertion per
    /// path a caller can actually reach:
    ///
    /// - `append`  → append flush → manifest OCC exhausted;
    /// - `delete`  → WAL state-doc CAS lost;
    /// - `delete`  → tombstone-sidecar CAS budget exhausted;
    /// - `update`  → append phase's manifest commit lost the race.
    #[test]
    fn cas_loss_maps_to_conflict_on_every_mutation_path() {
        // The commit layer's own OCC exhaustion.
        assert!(matches!(
            InfinoError::from(SupertableCommitError::WriteContentionExhausted),
            InfinoError::Conflict(_)
        ));
        // Commit → build conversion keeps the contention typed rather than
        // stringifying it into `Store`, which is what let it read as a
        // backend fault before.
        assert!(matches!(
            SupertableBuildError::from(SupertableCommitError::WriteContentionExhausted),
            SupertableBuildError::WriteContention
        ));
        // `append`: writer flush → commit → OCC exhausted.
        assert!(matches!(
            InfinoError::from(MutationCommitError::AppendFlush(
                SupertableBuildError::WriteContention
            )),
            InfinoError::Conflict(_)
        ));
        // `delete`: the WAL state doc lost its CAS mid-commit.
        assert!(matches!(
            InfinoError::from(MutationCommitError::PartialCommit {
                committed_wal_ids: Vec::new(),
                committed: 0,
                total: 1,
                cause: Box::new(MutationError::WalStore(WalStoreError::CasFailed {
                    path: "wal/mutations/1.json".into()
                })),
            }),
            InfinoError::Conflict(_)
        ));
        // `delete`: the per-superfile tombstone sidecar CAS budget ran out.
        assert!(matches!(
            InfinoError::from(MutationError::TombstonePhase(
                TombstonePhaseError::CasRetryExhausted {
                    superfile_id: Uuid::nil(),
                    attempts: 8,
                }
            )),
            InfinoError::Conflict(_)
        ));
        // `update`: the append phase's manifest commit lost the race.
        assert!(matches!(
            InfinoError::from(MutationError::AppendPhase(
                AppendPhaseError::ManifestCommit(Box::new(
                    SupertableCommitError::WriteContentionExhausted
                ))
            )),
            InfinoError::Conflict(_)
        ));
        // A raw storage precondition failure anywhere under a mutation.
        assert!(matches!(
            InfinoError::from(MutationError::Storage(StorageError::PreconditionFailed {
                uri: "u".into()
            })),
            InfinoError::Conflict(_)
        ));
        // Open bootstraps through the same CAS-fenced commit.
        assert!(matches!(
            InfinoError::from(OpenError::Commit(
                SupertableCommitError::WriteContentionExhausted
            )),
            InfinoError::Conflict(_)
        ));
    }

    /// A commit that cannot tell whether it published is `Unavailable`, which
    /// says its rows may be in the table, by whichever write reached it: an
    /// append, a buffered append flush, an update's append phase, or a
    /// mutation a batched commit stopped at.
    #[test]
    fn an_unknown_commit_outcome_is_unavailable_from_every_write() {
        let unknown = || {
            SupertableCommitError::OutcomeUnknown(UnknownOutcome::new(
                (1, Uuid::nil()),
                "lost".into(),
            ))
        };
        let update =
            || MutationError::AppendPhase(AppendPhaseError::ManifestCommit(Box::new(unknown())));
        for (path, public) in [
            ("append commit", InfinoError::from(unknown())),
            (
                "append build",
                InfinoError::from(SupertableBuildError::OutcomeUnknown(UnknownOutcome::new(
                    (1, Uuid::nil()),
                    "lost".into(),
                ))),
            ),
            (
                "append flush",
                InfinoError::from(MutationCommitError::AppendFlush(
                    SupertableBuildError::OutcomeUnknown(UnknownOutcome::new(
                        (1, Uuid::nil()),
                        "lost".into(),
                    )),
                )),
            ),
            ("update", InfinoError::from(update())),
            (
                "stopped mutation",
                InfinoError::from(MutationCommitError::PartialCommit {
                    committed_wal_ids: Vec::new(),
                    committed: 0,
                    total: 1,
                    cause: Box::new(update()),
                }),
            ),
        ] {
            assert!(
                matches!(public, InfinoError::Unavailable(_)),
                "{path}: {public}"
            );
        }
    }

    /// The classifier has to stay narrow: failures that retrying cannot fix
    /// must keep their existing variants.
    #[test]
    fn non_cas_failures_are_not_conflicts() {
        // A duplicate WAL id is a create collision, not a lost race.
        assert!(matches!(
            InfinoError::from(MutationError::WalStore(WalStoreError::AlreadyExists {
                path: "wal/mutations/1.json".into()
            })),
            InfinoError::Backend(_)
        ));
        assert!(matches!(
            InfinoError::from(MutationError::TombstonePhase(
                TombstonePhaseError::IdLookupFailed {
                    targets: "7".into(),
                    message: "boom".into(),
                }
            )),
            InfinoError::Backend(_)
        ));
        assert!(matches!(
            InfinoError::from(SupertableCommitError::Encode("e".into())),
            InfinoError::Backend(_)
        ));
        // A vanished pointer still outranks the conflict check.
        assert!(matches!(
            InfinoError::from(SupertableCommitError::PointerVanished),
            InfinoError::NotFound(_)
        ));
    }

    #[test]
    fn from_mutation_error_maps_each_arm() {
        assert!(matches!(
            InfinoError::from(MutationError::PredicateEval(QueryError::InvalidQuery(
                "p".into()
            ))),
            InfinoError::Query(_)
        ));
        assert!(matches!(
            InfinoError::from(MutationError::Storage(StorageError::NotFound {
                uri: "u".into()
            })),
            InfinoError::NotFound(_)
        ));
        assert!(matches!(
            InfinoError::from(MutationError::CardinalityMismatch {
                matched: 1,
                new_rows: 2
            }),
            InfinoError::Cardinality(_)
        ));
        assert!(matches!(
            InfinoError::from(MutationError::MatchCountExceedsCap { matched: 9, cap: 5 }),
            InfinoError::Cardinality(_)
        ));
        assert!(matches!(
            InfinoError::from(MutationError::NoStorageAttached),
            InfinoError::Backend(_)
        ));
    }
}
