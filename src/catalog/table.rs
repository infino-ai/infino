// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! [`Supertable`] — the public table handle.
//!
//! The handle is a thin wrapper over an `Arc<dyn Table>`, so one public type
//! serves both a local (embedded) table and a hosted (remote) one: the
//! connection target picks the implementation at `connect` time and everything
//! above this seam calls the same methods. The local implementation is the
//! engine's own table handle; a hosted implementation forwards each operation
//! over the wire. The [`Table`] trait is the shared operation surface.

#[cfg(any(test, feature = "test-helpers"))]
use std::any::Any;
use std::{fmt, sync::Arc, time::Duration};

use arrow_array::{RecordBatch, RecordBatchReader};
use arrow_schema::SchemaRef;
use datafusion::prelude::Expr;
use serde_json::Value;

use crate::{
    Bm25FieldsOptions, Bm25SearchOptions, BoolMode, FieldClause, GcError, GcReport,
    IdempotencyToken, InfinoError, MutationStats, OptimizeError, OptimizeOptions, ReindexError,
    ReindexOptions, TokenStatus, VectorFilter,
    catalog::ensure_expr_within_connective_cap,
    superfile::VectorSearchOptions,
    supertable::{
        Supertable as SupertableHandle,
        companion::check_purpose,
        hydrate::hydrate_from_reader,
        reindex::{PlannedRepair, ReindexReport, StalenessReport},
        schema::{TableSchema, change::SchemaPatch},
        writer::StagedAppend,
    },
};

/// The operation surface shared by every table implementation (local or
/// hosted). One method per public table operation; the public [`Supertable`]
/// delegates to it. Kept `pub(crate)` — it is the internal seam, not part of
/// the stable API (which is the inherent methods on [`Supertable`]).
pub(crate) trait Table: Send + Sync {
    fn schema(&self) -> SchemaRef;
    fn append(
        &self,
        batch: &RecordBatch,
        idempotency_token: Option<IdempotencyToken<'_>>,
    ) -> Result<(), InfinoError>;
    fn append_named(
        &self,
        batch: &RecordBatch,
        source_name: &str,
        idempotency_token: Option<IdempotencyToken<'_>>,
    ) -> Result<(), InfinoError>;
    fn stage(&self, batch: &RecordBatch) -> Result<StagedAppend, InfinoError>;
    fn commit_staged(
        &self,
        staged: &[StagedAppend],
        idempotency_token: Option<IdempotencyToken<'_>>,
    ) -> Result<(), InfinoError>;
    fn append_rows(
        &self,
        rows: &[Value],
        idempotency_token: Option<IdempotencyToken<'_>>,
    ) -> Result<(), InfinoError>;
    fn append_rows_named(
        &self,
        rows: &[Value],
        source_name: &str,
        idempotency_token: Option<IdempotencyToken<'_>>,
    ) -> Result<(), InfinoError>;
    fn idempotency_token_status(
        &self,
        token: IdempotencyToken<'_>,
        since_ms: u64,
    ) -> Result<TokenStatus, InfinoError>;
    fn update(
        &self,
        predicate: Expr,
        batch: &RecordBatch,
        idempotency_token: Option<IdempotencyToken<'_>>,
    ) -> Result<MutationStats, InfinoError>;
    fn update_rows(
        &self,
        predicate: Expr,
        rows: &[Value],
        idempotency_token: Option<IdempotencyToken<'_>>,
    ) -> Result<MutationStats, InfinoError>;
    fn delete(
        &self,
        predicate: Expr,
        idempotency_token: Option<IdempotencyToken<'_>>,
    ) -> Result<MutationStats, InfinoError>;
    fn bm25_search(
        &self,
        column: &str,
        query: &str,
        k: usize,
        opts: Bm25SearchOptions,
        projection: Option<&[&str]>,
    ) -> Result<Vec<RecordBatch>, InfinoError>;
    fn bm25_search_fields(
        &self,
        clauses: &[FieldClause],
        k: usize,
        opts: &Bm25FieldsOptions,
        projection: Option<&[&str]>,
    ) -> Result<Vec<RecordBatch>, InfinoError>;
    fn token_match(
        &self,
        column: &str,
        query: &str,
        mode: BoolMode,
        projection: Option<&[&str]>,
    ) -> Result<Vec<RecordBatch>, InfinoError>;
    fn exact_match(
        &self,
        column: &str,
        value: &str,
        projection: Option<&[&str]>,
    ) -> Result<Vec<RecordBatch>, InfinoError>;
    fn sorted_search(
        &self,
        column: &str,
        descending: bool,
        k: usize,
        projection: Option<&[&str]>,
    ) -> Result<Vec<RecordBatch>, InfinoError>;
    fn count(&self, column: &str, query: &str, mode: BoolMode) -> Result<u64, InfinoError>;
    fn count_where(&self, predicates: &[Expr]) -> Result<Vec<u64>, InfinoError>;
    fn may_match(&self, predicate: &Expr) -> Result<bool, InfinoError>;
    fn rows_where(
        &self,
        predicate: &Expr,
        k: usize,
        projection: Option<&[&str]>,
    ) -> Result<Option<Vec<RecordBatch>>, InfinoError>;
    fn sorted_search_where(
        &self,
        column: &str,
        predicate: &Expr,
        descending: bool,
        nulls_first: bool,
        k: usize,
        projection: Option<&[&str]>,
    ) -> Result<Option<Vec<RecordBatch>>, InfinoError>;
    fn value_counts(&self, column: &str) -> Result<RecordBatch, InfinoError>;
    fn tokenize(&self, column: &str, text: &str) -> Result<Vec<String>, InfinoError>;
    fn vector_search(
        &self,
        column: &str,
        query: &[f32],
        k: usize,
        opts: VectorSearchOptions,
        filter: Option<VectorFilter<'_>>,
        projection: Option<&[&str]>,
    ) -> Result<Vec<RecordBatch>, InfinoError>;
    #[allow(clippy::too_many_arguments)]
    fn hybrid_search(
        &self,
        text_column: &str,
        text_query: &str,
        mode: BoolMode,
        vector_column: &str,
        vector_query: &[f32],
        opts: VectorSearchOptions,
        k: usize,
        projection: Option<&[&str]>,
    ) -> Result<Vec<RecordBatch>, InfinoError>;
    fn optimize(&self, opts: &OptimizeOptions) -> Result<(), OptimizeError>;
    fn hydrate(
        &self,
        batches: &mut dyn RecordBatchReader,
        target_rows: usize,
    ) -> Result<usize, InfinoError>;
    fn reindex(&self, opts: &ReindexOptions) -> Result<ReindexReport, ReindexError>;
    fn index_staleness(&self, opts: &ReindexOptions) -> Result<StalenessReport, ReindexError>;
    fn reindex_plan(&self, opts: &ReindexOptions) -> Result<Vec<PlannedRepair>, ReindexError>;
    fn gc(&self, safety_gap: Duration) -> Result<GcReport, GcError>;
    fn companion(&self, purpose: &str) -> Result<Option<Supertable>, InfinoError>;
    fn apply_schema(
        &self,
        patch: &SchemaPatch,
        expected: Option<u32>,
    ) -> Result<TableSchema, InfinoError>;

    /// Test-only: expose the concrete handle behind the trait object so tests
    /// can reach engine internals (`options`, `stats`, `reader`, …) through the
    /// public [`Supertable`]. Not part of any shipped surface.
    #[cfg(any(test, feature = "test-helpers"))]
    fn as_any(&self) -> &dyn Any;
}

/// `result`, once `table` has ended the query that produced it: a table that
/// keeps only metadata between queries drops what the query read
/// ([`SupertableHandle::forget_query_data`]).
fn query_ended<T>(table: &SupertableHandle, result: T) -> T {
    table.forget_query_data();
    result
}

// The local (embedded) implementation forwards each operation to the engine
// handle's inherent method. `SupertableHandle::method(self, …)` resolves to the
// inherent method (inherent wins over the trait method of the same name), so
// there is no recursion into the trait.
impl Table for SupertableHandle {
    fn schema(&self) -> SchemaRef {
        SupertableHandle::schema(self)
    }
    fn append(
        &self,
        batch: &RecordBatch,
        idempotency_token: Option<IdempotencyToken<'_>>,
    ) -> Result<(), InfinoError> {
        SupertableHandle::append_idempotent(self, batch, None, idempotency_token)
    }
    fn append_named(
        &self,
        batch: &RecordBatch,
        source_name: &str,
        idempotency_token: Option<IdempotencyToken<'_>>,
    ) -> Result<(), InfinoError> {
        SupertableHandle::append_idempotent(self, batch, Some(source_name), idempotency_token)
    }
    fn stage(&self, batch: &RecordBatch) -> Result<StagedAppend, InfinoError> {
        SupertableHandle::stage(self, batch)
    }
    fn commit_staged(
        &self,
        staged: &[StagedAppend],
        idempotency_token: Option<IdempotencyToken<'_>>,
    ) -> Result<(), InfinoError> {
        SupertableHandle::commit_staged_idempotent(self, staged, idempotency_token)
    }
    fn append_rows(
        &self,
        rows: &[Value],
        idempotency_token: Option<IdempotencyToken<'_>>,
    ) -> Result<(), InfinoError> {
        SupertableHandle::append_rows_idempotent(self, rows, None, idempotency_token)
    }
    fn append_rows_named(
        &self,
        rows: &[Value],
        source_name: &str,
        idempotency_token: Option<IdempotencyToken<'_>>,
    ) -> Result<(), InfinoError> {
        SupertableHandle::append_rows_idempotent(self, rows, Some(source_name), idempotency_token)
    }
    fn idempotency_token_status(
        &self,
        token: IdempotencyToken<'_>,
        since_ms: u64,
    ) -> Result<TokenStatus, InfinoError> {
        SupertableHandle::idempotency_token_status(self, token, since_ms)
    }
    fn update(
        &self,
        predicate: Expr,
        batch: &RecordBatch,
        idempotency_token: Option<IdempotencyToken<'_>>,
    ) -> Result<MutationStats, InfinoError> {
        query_ended(
            self,
            SupertableHandle::update_idempotent(self, predicate, batch, idempotency_token),
        )
    }
    fn update_rows(
        &self,
        predicate: Expr,
        rows: &[Value],
        idempotency_token: Option<IdempotencyToken<'_>>,
    ) -> Result<MutationStats, InfinoError> {
        query_ended(
            self,
            SupertableHandle::update_rows_idempotent(self, predicate, rows, idempotency_token),
        )
    }
    fn delete(
        &self,
        predicate: Expr,
        idempotency_token: Option<IdempotencyToken<'_>>,
    ) -> Result<MutationStats, InfinoError> {
        query_ended(
            self,
            SupertableHandle::delete_idempotent(self, predicate, idempotency_token),
        )
    }
    fn bm25_search(
        &self,
        column: &str,
        query: &str,
        k: usize,
        opts: Bm25SearchOptions,
        projection: Option<&[&str]>,
    ) -> Result<Vec<RecordBatch>, InfinoError> {
        query_ended(
            self,
            SupertableHandle::bm25_search(self, column, query, k, opts, projection),
        )
    }
    fn bm25_search_fields(
        &self,
        clauses: &[FieldClause],
        k: usize,
        opts: &Bm25FieldsOptions,
        projection: Option<&[&str]>,
    ) -> Result<Vec<RecordBatch>, InfinoError> {
        query_ended(
            self,
            SupertableHandle::bm25_search_fields(self, clauses, k, opts, projection),
        )
    }
    fn token_match(
        &self,
        column: &str,
        query: &str,
        mode: BoolMode,
        projection: Option<&[&str]>,
    ) -> Result<Vec<RecordBatch>, InfinoError> {
        query_ended(
            self,
            SupertableHandle::token_match(self, column, query, mode, projection),
        )
    }
    fn exact_match(
        &self,
        column: &str,
        value: &str,
        projection: Option<&[&str]>,
    ) -> Result<Vec<RecordBatch>, InfinoError> {
        query_ended(
            self,
            SupertableHandle::exact_match(self, column, value, projection),
        )
    }
    fn sorted_search(
        &self,
        column: &str,
        descending: bool,
        k: usize,
        projection: Option<&[&str]>,
    ) -> Result<Vec<RecordBatch>, InfinoError> {
        query_ended(
            self,
            SupertableHandle::sorted_search(self, column, descending, k, projection),
        )
    }
    fn count(&self, column: &str, query: &str, mode: BoolMode) -> Result<u64, InfinoError> {
        query_ended(self, SupertableHandle::count(self, column, query, mode))
    }
    fn count_where(&self, predicates: &[Expr]) -> Result<Vec<u64>, InfinoError> {
        query_ended(self, SupertableHandle::count_where(self, predicates))
    }
    fn may_match(&self, predicate: &Expr) -> Result<bool, InfinoError> {
        query_ended(self, SupertableHandle::may_match(self, predicate))
    }
    fn rows_where(
        &self,
        predicate: &Expr,
        k: usize,
        projection: Option<&[&str]>,
    ) -> Result<Option<Vec<RecordBatch>>, InfinoError> {
        query_ended(
            self,
            SupertableHandle::rows_where(self, predicate, k, projection),
        )
    }
    fn sorted_search_where(
        &self,
        column: &str,
        predicate: &Expr,
        descending: bool,
        nulls_first: bool,
        k: usize,
        projection: Option<&[&str]>,
    ) -> Result<Option<Vec<RecordBatch>>, InfinoError> {
        query_ended(
            self,
            SupertableHandle::sorted_search_where(
                self,
                column,
                predicate,
                descending,
                nulls_first,
                k,
                projection,
            ),
        )
    }
    fn value_counts(&self, column: &str) -> Result<RecordBatch, InfinoError> {
        query_ended(self, SupertableHandle::value_counts(self, column))
    }
    fn tokenize(&self, column: &str, text: &str) -> Result<Vec<String>, InfinoError> {
        SupertableHandle::tokenize(self, column, text)
    }
    fn vector_search(
        &self,
        column: &str,
        query: &[f32],
        k: usize,
        opts: VectorSearchOptions,
        filter: Option<VectorFilter<'_>>,
        projection: Option<&[&str]>,
    ) -> Result<Vec<RecordBatch>, InfinoError> {
        query_ended(
            self,
            SupertableHandle::vector_search(self, column, query, k, opts, filter, projection),
        )
    }
    fn hybrid_search(
        &self,
        text_column: &str,
        text_query: &str,
        mode: BoolMode,
        vector_column: &str,
        vector_query: &[f32],
        opts: VectorSearchOptions,
        k: usize,
        projection: Option<&[&str]>,
    ) -> Result<Vec<RecordBatch>, InfinoError> {
        query_ended(
            self,
            SupertableHandle::hybrid_search(
                self,
                text_column,
                text_query,
                mode,
                vector_column,
                vector_query,
                opts,
                k,
                projection,
            ),
        )
    }
    fn optimize(&self, opts: &OptimizeOptions) -> Result<(), OptimizeError> {
        SupertableHandle::optimize(self, opts)
    }
    fn hydrate(
        &self,
        batches: &mut dyn RecordBatchReader,
        target_rows: usize,
    ) -> Result<usize, InfinoError> {
        Ok(hydrate_from_reader(self, batches, target_rows)?)
    }
    fn reindex(&self, opts: &ReindexOptions) -> Result<ReindexReport, ReindexError> {
        SupertableHandle::reindex(self, opts)
    }
    fn index_staleness(&self, opts: &ReindexOptions) -> Result<StalenessReport, ReindexError> {
        SupertableHandle::index_staleness(self, opts)
    }
    fn reindex_plan(&self, opts: &ReindexOptions) -> Result<Vec<PlannedRepair>, ReindexError> {
        SupertableHandle::reindex_plan(self, opts)
    }
    fn gc(&self, safety_gap: Duration) -> Result<GcReport, GcError> {
        SupertableHandle::gc(self, safety_gap)
    }
    fn companion(&self, purpose: &str) -> Result<Option<Supertable>, InfinoError> {
        SupertableHandle::companion(self, purpose)
            .map(|found| found.map(Supertable::from_local))
            .map_err(|e| InfinoError::from(e).with_context("companion", None))
    }
    fn apply_schema(
        &self,
        patch: &SchemaPatch,
        expected: Option<u32>,
    ) -> Result<TableSchema, InfinoError> {
        Ok((*SupertableHandle::apply_schema(self, patch, expected)?).clone())
    }
    #[cfg(any(test, feature = "test-helpers"))]
    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// A single-table handle: `append` / `update` / `delete`, the search surface
/// (`bm25_search` / `vector_search` / `hybrid_search` / `token_match` /
/// `exact_match`), `count`, `tokenize`, `schema`, `optimize`, and `gc`.
/// Cheap to clone (one `Arc`); clones share the same table.
#[derive(Clone)]
pub struct Supertable {
    pub(crate) inner: Arc<dyn Table>,
}

impl Supertable {
    /// Wrap the engine's local table handle.
    pub(crate) fn from_local(handle: SupertableHandle) -> Self {
        Self::from_table(Arc::new(handle))
    }

    /// Wrap any table implementation (local or hosted).
    pub(crate) fn from_table(inner: Arc<dyn Table>) -> Self {
        Self { inner }
    }

    /// The table's Arrow schema — the shape `append` and `update`
    /// batches must match.
    ///
    /// An FTS column declared with `stored(false)` appears here (its
    /// text must arrive in every batch to be indexed) but is
    /// write+search-only: it cannot be selected via SQL, named in a
    /// search projection, or used in a predicate.
    pub fn schema(&self) -> SchemaRef {
        self.inner.schema()
    }

    /// Append a batch of rows.
    ///
    /// With an `idempotency_token`, the commit records the token with the
    /// rows, and a call whose token the table already records publishes
    /// nothing and returns `Ok`: a caller that retries after an error, or
    /// resumes after a crash, with the same token applies the rows once.
    /// [`Self::idempotency_token_status`] tells a resuming caller whether
    /// a token committed. A batch with no rows records none.
    ///
    /// A token names one exact write. A call reusing a held token with a
    /// different number of rows is refused with
    /// [`InfinoError::AlreadyExists`] and commits nothing.
    ///
    /// A table keeps a token for its retention: the token retention of the
    /// latest commit that recorded one, seven days by default. It also
    /// keeps at most the newest 10,000 key tokens, so under heavy keyed
    /// traffic the cap, not the retention, bounds how long a key is kept: at
    /// 100 keyed appends a second a key lasts about 100 seconds. A writer
    /// that commits often should use a sequence token, which keeps one entry
    /// per writer.
    ///
    /// Readers of a table that has recorded a token must be at least this
    /// engine version: the manifest list carrying tokens is written at a
    /// format version an older reader refuses, until every token has expired
    /// and a later commit has rewritten the list. With `None` the table is
    /// written exactly as without tokens.
    ///
    /// Refused with a token, as [`InfinoError::Unsupported`], for a hosted
    /// table and for a table with no storage (`memory://`).
    pub fn append(
        &self,
        batch: &RecordBatch,
        idempotency_token: Option<IdempotencyToken<'_>>,
    ) -> Result<(), InfinoError> {
        self.inner.append(batch, idempotency_token)
    }

    /// Whether the write carrying `token` committed, as the table records
    /// it now.
    ///
    /// [`TokenStatus::Committed`] means it did; for a sequence token, that
    /// the scope's latest committed number is at or past the one asked
    /// about. [`TokenStatus::Absent`] means the table holds no record of it
    /// and has dropped no token as recent as `since_ms` (milliseconds since
    /// the Unix epoch), or holds the scope at an earlier number.
    /// [`TokenStatus::Expired`] means retention dropped tokens at least as
    /// recent as `since_ms`, so whether it committed is unknown: pass the
    /// time the write was first attempted as `since_ms`, so that an expired
    /// token is never read as absent.
    ///
    /// A fence token whose writer another one replaced is refused with
    /// [`InfinoError::Fenced`]: the table holds the later writer's number,
    /// which does not say whether this write landed before the takeover,
    /// and resending it is refused the same way.
    pub fn idempotency_token_status(
        &self,
        token: IdempotencyToken<'_>,
        since_ms: u64,
    ) -> Result<TokenStatus, InfinoError> {
        self.inner.idempotency_token_status(token, since_ms)
    }

    /// Build and write a batch's superfiles without adding them to the
    /// table yet. [`Self::commit_staged`] publishes any number of staged batches in
    /// one commit, so a load of many batches into one table - from one
    /// process, or several threads of it - pays one commit between them
    /// rather than one each, and writers loading the same table contend for
    /// the table's commit once per call to it rather than once per batch.
    ///
    /// The rows are not in the table until committed: until then its
    /// superfiles are objects the table does not list, which a
    /// [`Self::gc`] removes once they are older than its safety gap. Commit
    /// staged batches well within the safety gap the table is collected
    /// with. A commit refuses a batch whose superfiles were collected, but
    /// only on a best-effort check: one collected while the commit runs is
    /// listed anyway, and reads of it fail.
    ///
    /// Commit a staged batch through the table it was staged on: another
    /// table, or another open of this one, refuses it.
    ///
    /// Refused for a table with vector columns, for one with no storage
    /// (`memory://`), and for a batch that would add a column to the
    /// schema - append that one. Not available on a hosted table.
    pub fn stage(&self, batch: &RecordBatch) -> Result<StagedAppend, InfinoError> {
        self.inner.stage(batch)
    }

    /// Publish staged batches in one commit: every one's rows join the
    /// table together, or none do. Losing the commit to a concurrent writer
    /// is retried without rebuilding anything.
    ///
    /// A staged batch lands once: one committed already is passed over, and
    /// one another call is committing at the same time fails this call with
    /// [`InfinoError::Conflict`], to be retried. A commit that fails leaves
    /// every batch in `staged` free to commit again, and one whose failure
    /// came after its write landed is found published by the retry and
    /// passed over, provided the retry comes before an optimize merges that
    /// batch's superfiles into others. One refused with [`InfinoError::Unsupported`] cannot
    /// land as staged - a batch in it was staged through another table or
    /// another open of this one, had its superfiles collected, or was
    /// staged before the table's schema moved - and those rows need staging
    /// again.
    ///
    /// An `idempotency_token` is recorded with the commit as
    /// [`Self::append`] records one. With no batches the token is still
    /// recorded, in a commit that adds no rows: a writer takes an
    /// [`IdempotencyToken::Fence`] scope over this way, before it has rows
    /// to write.
    pub fn commit_staged(
        &self,
        staged: &[StagedAppend],
        idempotency_token: Option<IdempotencyToken<'_>>,
    ) -> Result<(), InfinoError> {
        self.inner.commit_staged(staged, idempotency_token)
    }

    /// Append a batch of rows, naming the source they came from.
    ///
    /// The superfiles this commit writes are keyed
    /// `data/<stem>-<uuid>.sf.parquet` instead of `data/seg-<uuid>.sf.parquet`,
    /// where the stem is `source_name` lowercased and reduced to `[a-z0-9_]`
    /// — so rows ingested from `customers.parquet` land in objects a bucket
    /// listing shows as `customers-….sf.parquet`. The uuid keeps every key
    /// unique; the name is a label, and the table behaves exactly as with
    /// [`Self::append`]. A merge of superfiles from different sources drops
    /// the label; a name that reduces to nothing falls back to the unnamed
    /// key.
    ///
    /// Readers of a table that has ever been appended to this way must be
    /// at least this engine version: the manifest part carrying a named
    /// superfile is written at a format version an older reader refuses,
    /// so that its garbage collector cannot mistake the named objects for
    /// orphans.
    ///
    /// Hosted tables do not accept a source name yet and return an error.
    ///
    /// An `idempotency_token` is recorded with the commit as
    /// [`Self::append`] records one.
    pub fn append_named(
        &self,
        batch: &RecordBatch,
        source_name: &str,
        idempotency_token: Option<IdempotencyToken<'_>>,
    ) -> Result<(), InfinoError> {
        self.inner
            .append_named(batch, source_name, idempotency_token)
    }

    /// Append rows given as JSON documents. Each document is flattened to
    /// dot paths and typed from its values: a path the table does not have
    /// joins the schema, a nullable column a document omits is null, and a
    /// value whose type disagrees with the column's is refused with the
    /// same error an Arrow batch would get. Numbers are never parsed from
    /// strings or truncated: an integral literal fits an integer or a
    /// `Float64` column, a literal with a fraction fits only a float column.
    ///
    /// An `idempotency_token` is recorded with the commit as
    /// [`Self::append`] records one.
    pub fn append_rows(
        &self,
        rows: &[Value],
        idempotency_token: Option<IdempotencyToken<'_>>,
    ) -> Result<(), InfinoError> {
        self.inner.append_rows(rows, idempotency_token)
    }

    /// [`Self::append_rows`], naming the source the rows came from as
    /// [`Self::append_named`] does.
    pub fn append_rows_named(
        &self,
        rows: &[Value],
        source_name: &str,
        idempotency_token: Option<IdempotencyToken<'_>>,
    ) -> Result<(), InfinoError> {
        self.inner
            .append_rows_named(rows, source_name, idempotency_token)
    }

    /// Update rows matching `predicate` with values from `batch`.
    ///
    /// Runs beside appends in flight on this table: it replaces the rows
    /// committed when `predicate` is resolved. Updates and deletes on one
    /// table handle run one at a time, so it can wait for another and block
    /// the calling thread; from async code, call it off the runtime's
    /// workers.
    ///
    /// Carries no idempotency token; [`Self::update_with_token`] takes one.
    pub fn update(
        &self,
        predicate: Expr,
        batch: &RecordBatch,
    ) -> Result<MutationStats, InfinoError> {
        self.update_with_token(predicate, batch, None)
    }

    /// [`Self::update`] under an idempotency token, as [`Self::append`]
    /// takes one: a token the table already records is a retry of an
    /// update that committed, which changes nothing and returns empty
    /// counts, and an [`IdempotencyToken::Fence`] of an epoch a later
    /// writer has passed is refused with [`InfinoError::Fenced`] before
    /// anything is written. The token is kept with the update until it
    /// finishes, so recovery never replays an update of a writer another
    /// one took over from. `None` is [`Self::update`].
    pub fn update_with_token(
        &self,
        predicate: Expr,
        batch: &RecordBatch,
        idempotency_token: Option<IdempotencyToken<'_>>,
    ) -> Result<MutationStats, InfinoError> {
        ensure_expr_within_connective_cap(&predicate)?;
        self.inner.update(predicate, batch, idempotency_token)
    }

    /// [`Self::update`] with the replacement rows given as JSON documents,
    /// mapped as [`Self::append_rows`] maps them.
    pub fn update_rows(
        &self,
        predicate: Expr,
        rows: &[Value],
    ) -> Result<MutationStats, InfinoError> {
        self.update_rows_with_token(predicate, rows, None)
    }

    /// [`Self::update_rows`] under an idempotency token, as
    /// [`Self::update_with_token`] takes one.
    pub fn update_rows_with_token(
        &self,
        predicate: Expr,
        rows: &[Value],
        idempotency_token: Option<IdempotencyToken<'_>>,
    ) -> Result<MutationStats, InfinoError> {
        ensure_expr_within_connective_cap(&predicate)?;
        self.inner.update_rows(predicate, rows, idempotency_token)
    }

    /// Delete rows matching `predicate`. Like [`Self::update`], it runs
    /// beside appends in flight and can wait for another update or delete,
    /// so it can block the calling thread.
    ///
    /// Carries no idempotency token; [`Self::delete_with_token`] takes one.
    pub fn delete(&self, predicate: Expr) -> Result<MutationStats, InfinoError> {
        self.delete_with_token(predicate, None)
    }

    /// [`Self::delete`] under an idempotency token. An
    /// [`IdempotencyToken::Fence`] of an epoch a later writer has passed is
    /// refused with [`InfinoError::Fenced`]: before the delete's plan is
    /// written, and again, against the latest commit, before each round of
    /// its tombstone writes. A delete records no token, so a retry runs
    /// again and matches only the rows left.
    ///
    /// Tombstones are written to each superfile's sidecar outside the
    /// table's commit, so the later checks cannot be atomic with them: a
    /// delete paused after one, and before that round's tombstone writes,
    /// still removes those rows after another writer took the scope over,
    /// and a delete refused after an earlier round keeps the rows that round
    /// removed. Those are only rows committed before the takeover.
    pub fn delete_with_token(
        &self,
        predicate: Expr,
        idempotency_token: Option<IdempotencyToken<'_>>,
    ) -> Result<MutationStats, InfinoError> {
        ensure_expr_within_connective_cap(&predicate)?;
        self.inner.delete(predicate, idempotency_token)
    }

    /// Ranked BM25 full-text search over one FTS column.
    ///
    /// `opts` ([`Bm25SearchOptions`]) carries the boolean `mode` and an
    /// optional similarity override; `Bm25SearchOptions::new()` is `Or` mode
    /// with each column's declared parameters. On a fully loaded manifest
    /// every segment scores against one table-wide idf, so a fragmented
    /// table ranks like a single unified corpus; a lazily loaded manifest
    /// scores each segment with its own statistics.
    pub fn bm25_search(
        &self,
        column: &str,
        query: &str,
        k: usize,
        opts: Bm25SearchOptions,
        projection: Option<&[&str]>,
    ) -> Result<Vec<RecordBatch>, InfinoError> {
        self.inner.bm25_search(column, query, k, opts, projection)
    }

    /// Ranked BM25 over several full-text columns at once, scored *best
    /// fields*: each [`FieldClause`] scores a row by its best column (the
    /// largest `weight × BM25` among the clause's columns, weights from
    /// `opts`, 1 for a column it does not name), and the row's score is the
    /// sum over the clauses it matches. `opts.mode` decides whether a row
    /// must match any clause (`Or`) or every clause (`And`), and is also the
    /// mode of each clause's bare terms, as in [`Self::bm25_search`].
    ///
    /// This is the ranking of one `dis_max` (tie breaker 0) per clause,
    /// summed: a multi-field `query_string` or `multi_match` of type
    /// `best_fields`. Each column keeps its own analyzer and the same
    /// statistics [`Self::bm25_search`] scores it with, and the result is
    /// the exact top `k`, ties by ascending `_id`. The SQL form is
    /// `bm25_search_fields(clauses_json, k[, mode[, weights_json]])`.
    pub fn bm25_search_fields(
        &self,
        clauses: &[FieldClause],
        k: usize,
        opts: &Bm25FieldsOptions,
        projection: Option<&[&str]>,
    ) -> Result<Vec<RecordBatch>, InfinoError> {
        self.inner.bm25_search_fields(clauses, k, opts, projection)
    }

    /// Unranked token match over one FTS column.
    pub fn token_match(
        &self,
        column: &str,
        query: &str,
        mode: BoolMode,
        projection: Option<&[&str]>,
    ) -> Result<Vec<RecordBatch>, InfinoError> {
        self.inner.token_match(column, query, mode, projection)
    }

    /// Unranked exact match over one column.
    pub fn exact_match(
        &self,
        column: &str,
        value: &str,
        projection: Option<&[&str]>,
    ) -> Result<Vec<RecordBatch>, InfinoError> {
        self.inner.exact_match(column, value, projection)
    }

    /// The first `k` rows by one range-indexed column, ascending or (with
    /// `descending`) descending; rows sharing a value come in `_id` order
    /// and rows without a value last. Read from the column's range index
    /// without planning a statement. Rows come back in that order, with
    /// `score` fixed at `0.0`; `projection` follows `bm25_search`'s rules.
    ///
    /// ```
    /// # use std::sync::Arc;
    /// # use infino::arrow_array::{Int64Array, RecordBatch};
    /// # use infino::arrow_schema::{DataType, Field, Schema};
    /// # use infino::{connect, IndexSpec};
    /// # let db = connect("memory://")?;
    /// # let schema = Arc::new(Schema::new(vec![Field::new("size", DataType::Int64, false)]));
    /// # let logs = db.create_table("logs", schema.clone(), IndexSpec::new().range("size"))?;
    /// # logs.append(&RecordBatch::try_new(
    /// #     schema, vec![Arc::new(Int64Array::from(vec![30, 10, 20]))])?, None)?;
    /// let largest = logs.sorted_search("size", true, 2, Some(&["size"]))?;
    /// let sizes = largest[0].column(0).as_any().downcast_ref::<Int64Array>().expect("size");
    /// assert_eq!(sizes.values(), &[30, 20]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn sorted_search(
        &self,
        column: &str,
        descending: bool,
        k: usize,
        projection: Option<&[&str]>,
    ) -> Result<Vec<RecordBatch>, InfinoError> {
        self.inner.sorted_search(column, descending, k, projection)
    }

    /// Count rows matching a token query over one FTS column.
    pub fn count(&self, column: &str, query: &str, mode: BoolMode) -> Result<u64, InfinoError> {
        self.inner.count(column, query, mode)
    }

    /// The live rows each of `predicates` holds, one count per predicate in
    /// order: the counts of `SELECT COUNT(*) FILTER (WHERE p) ...`, one
    /// output per predicate. Deleted rows are not counted.
    ///
    /// Counted from the range index, with no query planned, when every
    /// predicate is one interval on one range-indexed column — comparisons
    /// and `BETWEEN`s on that column against literals, `AND`ed — or the
    /// literal `true`, which counts every live row; every superfile it keeps
    /// must carry that column's index. A predicate is simplified first, so a
    /// `1 = 1 AND price > 500` counts as `price > 500`. Otherwise the counts
    /// run as one aggregate (a predicate holding a subquery as a statement
    /// of its own), and the answer is the same either way.
    ///
    /// ```
    /// # use std::sync::Arc;
    /// # use infino::arrow_array::{Float64Array, RecordBatch};
    /// # use infino::arrow_schema::{DataType, Field, Schema};
    /// # use infino::{connect, IndexSpec};
    /// # use datafusion::prelude::{col, lit};
    /// # let db = connect("memory://")?;
    /// # let schema = Arc::new(Schema::new(vec![Field::new("price", DataType::Float64, false)]));
    /// let orders = db.create_table("orders", schema.clone(), IndexSpec::new().range("price"))?;
    /// # let prices = Float64Array::from(vec![5.0, 50.0, 500.0, 5000.0]);
    /// # orders.append(&RecordBatch::try_new(schema, vec![Arc::new(prices)])?, None)?;
    /// let counts = orders.count_where(&[
    ///     lit(true),
    ///     col("price").lt(lit(100.0)),
    ///     col("price").gt_eq(lit(100.0)),
    /// ])?;
    /// assert_eq!(counts, [4, 2, 2]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn count_where(&self, predicates: &[Expr]) -> Result<Vec<u64>, InfinoError> {
        for predicate in predicates {
            ensure_expr_within_connective_cap(predicate)?;
        }
        self.inner.count_where(predicates)
    }

    /// Whether some live row may hold `predicate`, as the table's statistics
    /// tell it, with no query planned: `false` when they prove that no row
    /// does, `true` otherwise.
    ///
    /// The answer is the one a query under `WHERE predicate` reaches before
    /// it reads a file: the per-file minimums and maximums, value sets, null
    /// counts and term indexes skip every file that cannot hold a match, and
    /// `false` means they skipped them all. So `true` is not a promise that
    /// a row matches: a condition the statistics cannot test, a deleted row,
    /// or a value inside a file's range that the file does not hold all
    /// leave it `true`. A caller with many tables to query under one
    /// `WHERE` can skip those that answer `false`, as their query would
    /// return no row.
    ///
    /// ```
    /// # use std::sync::Arc;
    /// # use infino::arrow_array::{Int64Array, RecordBatch};
    /// # use infino::arrow_schema::{DataType, Field, Schema};
    /// # use infino::{connect, IndexSpec};
    /// # use datafusion::prelude::{col, lit};
    /// # let db = connect("memory://")?;
    /// # let schema = Arc::new(Schema::new(vec![Field::new("price", DataType::Int64, false)]));
    /// let orders = db.create_table("orders", schema.clone(), IndexSpec::new())?;
    /// # let prices = Int64Array::from(vec![5, 50, 500]);
    /// # orders.append(&RecordBatch::try_new(schema, vec![Arc::new(prices)])?, None)?;
    /// assert!(orders.may_match(&col("price").lt(lit(100_i64)))?);
    /// assert!(!orders.may_match(&col("price").gt(lit(1000_i64)))?);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn may_match(&self, predicate: &Expr) -> Result<bool, InfinoError> {
        ensure_expr_within_connective_cap(predicate)?;
        self.inner.may_match(predicate)
    }

    /// The first `k` live rows `predicate` keeps, as `SELECT … WHERE
    /// predicate LIMIT k` with no `ORDER BY` reads them: the table's files in
    /// order, each in row order. Read with no query planned, from the files
    /// the table's statistics keep and the columns `predicate` names of their
    /// rows; `projection` follows [`Self::sorted_search`]'s rules.
    ///
    /// `None` when that read cannot answer and the statement should: a
    /// predicate holding a subquery or a full-text match, one that cannot be
    /// checked outside a statement, or files holding more rows than a short
    /// walk reads before the page is full.
    ///
    /// ```
    /// # use std::sync::Arc;
    /// # use infino::arrow_array::{Int64Array, RecordBatch};
    /// # use infino::arrow_schema::{DataType, Field, Schema};
    /// # use infino::{connect, IndexSpec};
    /// # use datafusion::prelude::{col, lit};
    /// # let db = connect("memory://")?;
    /// # let schema = Arc::new(Schema::new(vec![Field::new("price", DataType::Int64, false)]));
    /// let orders = db.create_table("orders", schema.clone(), IndexSpec::new())?;
    /// # let prices = Int64Array::from(vec![5, 50, 500]);
    /// # orders.append(&RecordBatch::try_new(schema, vec![Arc::new(prices)])?, None)?;
    /// let page = orders
    ///     .rows_where(&col("price").gt(lit(10_i64)), 1, Some(&["price"]))?
    ///     .expect("a small table is walked");
    /// let prices = page[0].column(0).as_any().downcast_ref::<Int64Array>().expect("price");
    /// assert_eq!(prices.values(), &[50]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn rows_where(
        &self,
        predicate: &Expr,
        k: usize,
        projection: Option<&[&str]>,
    ) -> Result<Option<Vec<RecordBatch>>, InfinoError> {
        ensure_expr_within_connective_cap(predicate)?;
        self.inner.rows_where(predicate, k, projection)
    }

    /// The first `k` live rows `predicate` keeps, in [`Self::sorted_search`]'s
    /// order by the range-indexed `column`, rows without a value first instead
    /// with `nulls_first`: what `SELECT … WHERE predicate ORDER BY column
    /// NULLS LAST|FIRST, _id LIMIT k` answers. Read from the column's range
    /// index over the files the table's statistics keep, without planning a
    /// statement; `projection` follows [`Self::sorted_search`]'s rules.
    ///
    /// `None` when that read cannot answer and the statement should: no range
    /// index on `column`, a predicate holding a subquery or a full-text match,
    /// one the index walk cannot check, or rows without a value first when a
    /// kept file may hold one and `predicate` does not bound `column`.
    ///
    /// ```
    /// # use std::sync::Arc;
    /// # use infino::arrow_array::{Int64Array, RecordBatch};
    /// # use infino::arrow_schema::{DataType, Field, Schema};
    /// # use infino::{connect, IndexSpec};
    /// # use datafusion::prelude::{col, lit};
    /// # let db = connect("memory://")?;
    /// # let schema = Arc::new(Schema::new(vec![Field::new("size", DataType::Int64, false)]));
    /// # let logs = db.create_table("logs", schema.clone(), IndexSpec::new().range("size"))?;
    /// # logs.append(&RecordBatch::try_new(
    /// #     schema, vec![Arc::new(Int64Array::from(vec![30, 10, 20, 40]))])?, None)?;
    /// let page = logs
    ///     .sorted_search_where("size", &col("size").lt(lit(35_i64)), true, false, 2, Some(&["size"]))?
    ///     .expect("a range-indexed column is walked");
    /// let sizes = page[0].column(0).as_any().downcast_ref::<Int64Array>().expect("size");
    /// assert_eq!(sizes.values(), &[30, 20]);
    /// // No row lacks a size, so rows without one first changes nothing.
    /// let smallest = logs
    ///     .sorted_search_where("size", &lit(true), false, true, 1, Some(&["size"]))?
    ///     .expect("no file holds a row without a size");
    /// let sizes = smallest[0].column(0).as_any().downcast_ref::<Int64Array>().expect("size");
    /// assert_eq!(sizes.values(), &[10]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn sorted_search_where(
        &self,
        column: &str,
        predicate: &Expr,
        descending: bool,
        nulls_first: bool,
        k: usize,
        projection: Option<&[&str]>,
    ) -> Result<Option<Vec<RecordBatch>>, InfinoError> {
        ensure_expr_within_connective_cap(predicate)?;
        self.inner
            .sorted_search_where(column, predicate, descending, nulls_first, k, projection)
    }

    /// `column`'s rows grouped by value: the rows of
    /// `SELECT column, COUNT(*) ... GROUP BY column`, one per distinct value
    /// with its count (`Int64`, in a column named `count(*)`), plus a
    /// null-keyed row for the rows that hold no value. Deleted rows are not
    /// counted. Rows come in no particular order.
    ///
    /// Read from the table's statistics, with no query planned, when they
    /// count every live row exactly: no file with deletes, every file holding
    /// the column's value table (a file keeps its value tables while they fit
    /// 128 KiB together), at most 1024 distinct values across the table, and
    /// the column not in the middle of a type change. A file whose column holds only nulls
    /// counts as its nulls.
    ///
    /// Else, on a column indexed by the `keyword` analyzer (see
    /// [`FtsField::analyzer`](crate::FtsField::analyzer)), from its full-text
    /// index, reading no row. Each term there is one whole value, so the
    /// documents holding a term are the rows holding that value. The
    /// statistics give the deleted rows' values, which are subtracted, and
    /// the nulls. So this path also needs exact statistics (few enough
    /// deleted rows and values to read), and the distinct values must fit
    /// the connection memory budget.
    ///
    /// Otherwise the grouped count runs, budgeted and able to spill. An
    /// unknown column is an error, as is a column itself named `count(*)`.
    pub fn value_counts(&self, column: &str) -> Result<RecordBatch, InfinoError> {
        self.inner.value_counts(column)
    }

    /// `text` as the full-text index on `column` tokenizes it: the terms the
    /// column's text is indexed under and a query over it is parsed into,
    /// through the column's analyzer and its stopword and stemmer filters, in
    /// order, repeats kept.
    ///
    /// Two texts that share a token here are texts a token match on `column`
    /// finds together. A caller that judges one text against another — a
    /// question against the rows a query returned, a literal against a line —
    /// asks the index how it reads them rather than comparing spellings: a
    /// slash, an underscore or a case difference is not a token, and its own
    /// copy of the rule drifts from the index the moment a column is declared
    /// with another filter. `column` must carry a full-text index; the
    /// error for one that does not names the columns that do.
    ///
    /// ```
    /// # use std::sync::Arc;
    /// # use infino::arrow_schema::{DataType, Field, Schema};
    /// # use infino::{connect, FtsField, IndexSpec, Stemmer};
    /// # let db = connect("memory://")?;
    /// # let schema = Arc::new(Schema::new(vec![
    /// #     Field::new("body", DataType::LargeUtf8, false),
    /// #     Field::new("notes", DataType::LargeUtf8, false),
    /// # ]));
    /// # let posts = db.create_table(
    /// #     "posts",
    /// #     schema,
    /// #     IndexSpec::new()
    /// #         .fts("body")
    /// #         .fts(FtsField::new("notes").stemmer(Stemmer::English)),
    /// # )?;
    /// // The standard analyzer keeps a word whatever its script; a stemmed
    /// // column also folds each word onto its stem.
    /// assert_eq!(posts.tokenize("body", "Hello, World! Café")?, ["hello", "world", "café"]);
    /// assert_eq!(
    ///     posts.tokenize("notes", "Running studies")?,
    ///     ["run", "studi"]
    /// );
    /// assert!(posts.tokenize("nope", "anything").is_err());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn tokenize(&self, column: &str, text: &str) -> Result<Vec<String>, InfinoError> {
        self.inner.tokenize(column, text)
    }

    /// Vector (IVF kNN) search over one vector column.
    ///
    /// Probe width and rerank budget are decided by the engine — the
    /// drain-time calibration stamps them per table and per `k`, and
    /// serving extends them only on the query's own evidence. There is
    /// no caller tuning surface; manual overrides are a test-and-bench
    /// instrument behind `test-helpers` (`vector_search_with_options`).
    pub fn vector_search(
        &self,
        column: &str,
        query: &[f32],
        k: usize,
        filter: Option<VectorFilter<'_>>,
        projection: Option<&[&str]>,
    ) -> Result<Vec<RecordBatch>, InfinoError> {
        self.inner.vector_search(
            column,
            query,
            k,
            VectorSearchOptions::default(),
            filter,
            projection,
        )
    }

    test_visible! {
        /// Test-and-bench-only [`Self::vector_search`] with explicit
        /// probe-width / rerank overrides — recall sweeps and the
        /// exact-scan oracle (all cells at `rerank_mult = ceil(rows/k)`).
        /// Off the public surface: the `cargo-public-api` snapshot is
        /// generated without `test-helpers`.
        fn vector_search_with_options(
            &self,
            column: &str,
            query: &[f32],
            k: usize,
            opts: VectorSearchOptions,
            filter: Option<VectorFilter<'_>>,
            projection: Option<&[&str]>,
        ) -> Result<Vec<RecordBatch>, InfinoError> {
            self.inner
                .vector_search(column, query, k, opts, filter, projection)
        }
    }

    /// Hybrid (BM25 + vector) search. As with [`Self::vector_search`],
    /// vector probe width and rerank budget are engine-decided.
    pub fn hybrid_search(
        &self,
        text_column: &str,
        text_query: &str,
        mode: BoolMode,
        vector_column: &str,
        vector_query: &[f32],
        k: usize,
        projection: Option<&[&str]>,
    ) -> Result<Vec<RecordBatch>, InfinoError> {
        self.inner.hybrid_search(
            text_column,
            text_query,
            mode,
            vector_column,
            vector_query,
            VectorSearchOptions::default(),
            k,
            projection,
        )
    }

    test_visible! {
        /// Test-and-bench-only [`Self::hybrid_search`] with explicit
        /// vector probe-width / rerank overrides. Off the public
        /// surface, exactly as [`Self::vector_search_with_options`].
        #[allow(clippy::too_many_arguments)]
        fn hybrid_search_with_options(
            &self,
            text_column: &str,
            text_query: &str,
            mode: BoolMode,
            vector_column: &str,
            vector_query: &[f32],
            opts: VectorSearchOptions,
            k: usize,
            projection: Option<&[&str]>,
        ) -> Result<Vec<RecordBatch>, InfinoError> {
            self.inner.hybrid_search(
                text_column,
                text_query,
                mode,
                vector_column,
                vector_query,
                opts,
                k,
                projection,
            )
        }
    }

    /// Optimize (compact) the table.
    pub fn optimize(&self, opts: &OptimizeOptions) -> Result<(), OptimizeError> {
        self.inner.optimize(opts)
    }

    /// Bulk-load `batches` into this table as a few big superfiles, for data
    /// already in columnar form that is queried with SQL only. Returns the rows
    /// committed. **Experimental:** the signature may change.
    ///
    /// Batches are packed into superfiles of about `target_rows` rows each (at
    /// least 1), with no per-append superfiles and no `optimize` pass. A Parquet
    /// reader can be passed straight in: batches are read as needed, and a read
    /// error comes back as [`InfinoError::Io`].
    ///
    /// - SQL-only: the table must have no full-text or vector index, else
    ///   [`InfinoError::Schema`]. Hydrated rows are never found by BM25 or
    ///   vector search.
    /// - Columns are matched by name, like `append`. Unlike `append`, a column the
    ///   table doesn't have is refused: hydrate doesn't grow the schema.
    /// - Runs beside appends, updates, deletes and other loads on the table,
    ///   as an append does. A schema change through the same handle waits for
    ///   the load; one from another process that renames, drops or retypes a
    ///   column fails the load with [`InfinoError::Conflict`]. A column added
    ///   during the load reads as null in the rows it loaded.
    /// - Not atomic: superfiles commit in waves to bound memory, so an error part
    ///   way leaves the waves already committed. Don't retry on the same table
    ///   (that adds those rows again); drop it and hydrate again.
    /// - Memory is bounded by the connection memory budget and the memory free to
    ///   the process. A table with no storage backend keeps all its data in
    ///   memory anyway.
    /// - Hosted (remote) tables return [`InfinoError::Unsupported`].
    pub fn hydrate(
        &self,
        mut batches: impl RecordBatchReader,
        target_rows: usize,
    ) -> Result<usize, InfinoError> {
        self.inner.hydrate(&mut batches, target_rows)
    }

    /// Rewrite every superfile whose full-text index is behind the format
    /// this engine writes, leaving rows, ids and ranking unchanged.
    ///
    /// Each superfile is rewritten and committed on its own, so a query
    /// sees either the old file or its replacement. Interrupting a run
    /// keeps the rewrites it finished; running again resumes, because what
    /// is left is read from the files rather than tracked in a journal.
    /// Idempotent — a second run over a migrated table does nothing.
    ///
    /// A run killed mid-rewrite leaves its tombstone-sidecar seal behind
    /// on the one superfile it held. The next run honours that seal rather
    /// than assuming the owner is dead — it cannot tell a crashed writer
    /// from a slow one — so it migrates everything else and counts that
    /// file in [`ReindexReport::held_by_another_run`]. The seal is taken
    /// over once it is older than
    /// [`ReindexOptions::stale_seal_timeout_ms`], which is the knob to
    /// lower when a crash is known rather than suspected.
    pub fn reindex(&self, opts: &ReindexOptions) -> Result<ReindexReport, ReindexError> {
        self.inner.reindex(opts)
    }

    /// What a [`Self::reindex`] would do, without doing it.
    ///
    /// The migration is on demand by design, which leaves an operator
    /// needing an answer to "is anything behind, and what would repairing
    /// it cost" before they rewrite committed data. This reads that answer
    /// off the files and writes nothing.
    ///
    /// Takes no writer slot, so it is safe against a live table and safe
    /// while a reindex or compaction is running — the numbers are then a
    /// snapshot of something already in motion.
    pub fn index_staleness(&self, opts: &ReindexOptions) -> Result<StalenessReport, ReindexError> {
        self.inner.index_staleness(opts)
    }

    /// The superfiles [`Self::reindex`] would repair under `opts`, and the
    /// repair each gets, without repairing anything.
    pub fn reindex_plan(&self, opts: &ReindexOptions) -> Result<Vec<PlannedRepair>, ReindexError> {
        self.inner.reindex_plan(opts)
    }

    /// Garbage-collect orphaned superfiles older than `safety_gap`.
    pub fn gc(&self, safety_gap: Duration) -> Result<GcReport, GcError> {
        self.inner.gc(safety_gap)
    }

    /// The hidden companion table of `purpose` beside this table, as
    /// declared with [`IndexSpec::companion`] when the table was created.
    ///
    /// - `Ok(None)` when the table has no companion of that purpose.
    /// - `Err` when it has one that does not open. The table itself stays
    ///   usable: a companion that fails to open never fails the table's
    ///   open, and its error is reported here, to the caller that asks for
    ///   it. Each ask tries the open again, so a transient failure clears
    ///   without reopening the table.
    /// - `Ok(Some(handle))` otherwise: a table like any other, with the
    ///   schema and indexes the companion was declared with.
    ///
    /// An engine older than companions that commits the table drops the
    /// manifest's record of them; this finds a companion whose record was
    /// lost by its storage location, attaches it, and has the table's next
    /// commit record it again. It attaches none, and returns `Err`, when
    /// more than one companion of the purpose is stored there.
    ///
    /// Looking for an unrecorded companion lists the table's location once.
    /// A purpose found absent is remembered on this handle, so later asks
    /// cost nothing; a freshly opened handle lists once again. A caller on
    /// a hot path should keep its handle rather than reopen the table.
    ///
    /// A create that loses a race to another create of the same table
    /// leaves its companions' directories under the location with no table
    /// recording them. Nothing removes them, as nothing removes the losing
    /// create's vector index; an ask that then finds two candidates of a
    /// purpose refuses rather than guess.
    ///
    /// A purpose that cannot name a companion (see
    /// [`IndexSpec::companion`]) is refused with [`InfinoError::Config`].
    ///
    /// [`IndexSpec::companion`]: crate::IndexSpec::companion
    pub fn companion(&self, purpose: &str) -> Result<Option<Supertable>, InfinoError> {
        check_purpose(purpose).map_err(InfinoError::Config)?;
        self.inner.companion(purpose)
    }

    /// Change this table's schema by merging `patch` into it, as
    /// [`Connection::apply_schema`](crate::Connection::apply_schema) does
    /// for a table it names; returns the document the table holds
    /// afterwards. This is how a companion's schema evolves, since a
    /// companion has no name in the catalog: add, rename, retype or retire
    /// its columns through its handle. A patch that changes nothing
    /// commits nothing and reads the current document back. `expected` is
    /// an optional compare-and-set against the current `schema_id`; it
    /// fails with [`InfinoError::Conflict`] when the schema has moved.
    ///
    /// Hosted tables do not carry the schema document yet and return an
    /// error.
    pub fn apply_schema(
        &self,
        patch: &SchemaPatch,
        expected: Option<u32>,
    ) -> Result<TableSchema, InfinoError> {
        self.inner.apply_schema(patch, expected)
    }

    /// Test-only: the underlying local engine handle. Panics for a hosted
    /// (remote) table. Lets tests reach engine internals (`options`, `stats`,
    /// `reader`, …) that are not part of the public surface.
    #[cfg(any(test, feature = "test-helpers"))]
    pub fn local_handle(&self) -> &SupertableHandle {
        self.inner
            .as_any()
            .downcast_ref::<SupertableHandle>()
            .expect("local_handle called on a non-local table")
    }
}

// Matches the concrete handle's `Debug` in the public surface. `dyn Table` is
// not `Debug`, so this is hand-written rather than derived.
impl fmt::Debug for Supertable {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Supertable").finish_non_exhaustive()
    }
}
