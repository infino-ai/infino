// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! Public types + entry points for update / delete operations.
//!
//! Mutations follow the buffer + commit shape that `append()`
//! already uses:
//!
//! 1. `update()` / `delete()` resolve the predicate against the
//!    latest committed manifest — refreshed regardless of the
//!    connection's read consistency, so the target set agrees with
//!    the manifest the commit lands on — capture the matching `_id` set,
//!    pre-reserve any resources the WAL will need (an `_id`
//!    range + a fresh superfile UUID for updates), and stash a
//!    pending entry on the writer.
//! 2. `commit()` flushes the buffered work atomically from the
//!    caller's perspective: pending appends are written first,
//!    then each buffered update drives its WAL pipeline through
//!    append + tombstone phases, then each buffered delete
//!    drives its tombstone phase.
//!
//! Durability is the commit barrier: a writer dropped without
//! `commit()` returning `Ok` discards every buffered entry. Same
//! shape as `append()`'s buffer.
//!
//! ## What's here
//!
//! - [`PendingUpdate`] / [`PendingDelete`] — values returned from
//!   the corresponding writer entry points. Carry `matched` so the
//!   caller can decide whether to proceed; the actual `MutationStats`
//!   surfaces on the next `commit()` call.
//! - [`CommitResult`] — aggregate returned from a successful
//!   `commit()`. Contains one [`MutationStats`] per buffered
//!   mutation, in buffer order.
//! - [`CommitError`] — typed failures from `commit()`, including
//!   `PartialCommit { committed_wal_ids, cause }` for the
//!   recoverable mid-flush case.
//! - [`MutationError`] — typed failures surfaced at
//!   `update()` / `delete()` call time (schema mismatch,
//!   cardinality, cap exceeded, storage).

use thiserror::Error;

use crate::{
    storage::StorageError,
    supertable::{
        QueryError,
        error::{BuildError, CommitError as ManifestCommitError},
        manifest::ManifestLoadError,
        wal::{
            persistence::WalStoreError,
            pipeline::{AppendPhaseError, TombstonePhaseError},
            state_doc::WalId,
        },
    },
};

/// Per-call outcome from one `delete` / `update`. Returned by the
/// public `Supertable::update` / `Supertable::delete` (which fold
/// writer + commit) and carried, one per buffered mutation, in
/// `CommitResult.outcomes`.
///
/// The public surface is the three count accessors (`matched`,
/// `n_tombstoned`, `n_not_found`); the recovery-only `wal_id` stays
/// `pub(crate)`, so it never enters the public API.
/// `#[non_exhaustive]` keeps the type open to growth.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MutationStats {
    /// `wal_id` of the WAL that drove this mutation. The WAL is
    /// the recovery boundary: any partial-commit scenario surfaces
    /// the same id in the recovery sweep's report.
    pub(crate) wal_id: WalId,
    /// Rows the predicate resolved to at call time. For a
    /// delete this is the number of rows whose tombstone the
    /// engine will try to land; for an update, the count of
    /// rows that must equal `new_rows.num_rows()`.
    pub(crate) matched: usize,
    /// Rows whose tombstone bit landed in a per-superfile
    /// sidecar.
    pub(crate) n_tombstoned: usize,
    /// Rows the engine couldn't find at commit time — either a
    /// peer beat us to the tombstone, or compaction removed the
    /// row's superfile between resolve and tombstone. Not an
    /// error; surfaced for observability.
    pub(crate) n_not_found: usize,
}

impl MutationStats {
    /// Rows the predicate resolved to at call time.
    pub fn matched(&self) -> usize {
        self.matched
    }

    /// Rows whose tombstone bit landed (a delete, or an update's
    /// tombstone phase).
    pub fn n_tombstoned(&self) -> usize {
        self.n_tombstoned
    }

    /// Rows the predicate resolved but that no superfile claimed at
    /// commit time (a peer or compaction tombstoned them first). Not an
    /// error; surfaced for observability.
    pub fn n_not_found(&self) -> usize {
        self.n_not_found
    }

    /// Zero-count stats for a mutation that resolved to no rows. No WAL ran, so
    /// `wal_id` is left nil.
    pub(crate) fn empty() -> Self {
        Self {
            wal_id: WalId(0),
            matched: 0,
            n_tombstoned: 0,
            n_not_found: 0,
        }
    }

    /// Build stats from a hosted (remote) mutation response. `wal_id` is a
    /// server-side recovery detail with no meaning — and no public accessor —
    /// for a remote client, so it is left nil.
    #[cfg(feature = "remote")]
    pub(crate) fn from_remote(matched: usize, n_tombstoned: usize, n_not_found: usize) -> Self {
        Self {
            wal_id: WalId(0),
            matched,
            n_tombstoned,
            n_not_found,
        }
    }
}

/// Cap on the number of rows one mutation call can target.
/// Bounds memory usage in the WAL state doc (tombstone_progress
/// grows linearly with this) and bounds per-call latency.
///
/// Callers whose predicate exceeds this should narrow it and
/// reissue.
pub const MAX_TARGETS_PER_MUTATION: usize = 100_000;

/// Typed failures from `delete` / `update`. Each variant is
/// surfaced at call time; no partial state is left behind on
/// any of these paths.
#[derive(Debug, Error)]
pub enum MutationError {
    /// Predicate evaluation failed — most commonly a reference
    /// to an unknown column, but also covers DataFusion-level
    /// type errors.
    #[error("predicate evaluation failed: {0}")]
    PredicateEval(#[from] QueryError),

    /// The table was dropped and purged while this handle was open, so the
    /// predicate has no manifest left to resolve against. Refused here rather
    /// than at the closing commit, which would else write WAL sidecars for a
    /// table that no longer exists.
    #[error("table was dropped and purged while this handle was open")]
    TableGone,

    /// Predicate matched more rows than [`MAX_TARGETS_PER_MUTATION`].
    /// Caller narrows the predicate and reissues.
    #[error("predicate matched {matched} rows; mutation cap is {cap}")]
    MatchCountExceedsCap { matched: usize, cap: usize },

    /// `update()` only: predicate matched a different number of
    /// rows than `new_rows` supplies. 1:1-cardinality replacement.
    #[error("cardinality mismatch: predicate matched {matched} rows; new_rows has {new_rows}")]
    CardinalityMismatch { matched: usize, new_rows: usize },

    /// `update()` only: `new_rows`'s schema doesn't match the
    /// supertable's user-facing schema.
    /// `update()` only: `new_rows` carries a vector column the index can't
    /// take — a null vector, or a width disagreeing with the declared dim.
    /// The same check `append` runs, applied before anything is buffered.
    #[error("new_rows rejected: {0}")]
    InvalidNewRows(#[source] BuildError),

    /// Supertable has no storage attached; WAL pipeline requires
    /// durable storage. In-memory-only supertables can't be
    /// mutated through this API.
    #[error("supertable has no storage attached; delete / update requires durable storage")]
    NoStorageAttached,

    /// Underlying storage error from a sidecar PUT or state-doc
    /// write.
    #[error("storage error: {0}")]
    Storage(#[from] StorageError),

    /// WAL state-doc I/O failure.
    #[error("WAL store error: {0}")]
    WalStore(#[from] WalStoreError),

    /// Append-phase failure when the engine writes the new rows
    /// into a fresh superfile (update only). Surfaced as a
    /// typed wrapper so callers can pattern-match the underlying
    /// reason.
    #[error("append phase failed: {0}")]
    AppendPhase(#[from] AppendPhaseError),

    /// Tombstone-phase failure when the engine lands the
    /// per-target bits in the sidecars.
    #[error("tombstone phase failed: {0}")]
    TombstonePhase(#[from] TombstonePhaseError),

    /// Refreshing to the latest committed manifest failed while resolving the
    /// mutation's target set. The target set must agree with the manifest the
    /// commit lands on, so a failed refresh is surfaced rather than resolving
    /// against a stale snapshot (which would drop a tombstone for a row
    /// committed after that snapshot).
    #[error("failed to refresh to the latest manifest for target resolution: {0}")]
    TargetResolve(#[source] ManifestLoadError),

    /// The mutation's token was refused before it wrote anything (no WAL
    /// document, no tombstone): another writer took its fence scope over.
    #[error("fenced: {0}")]
    Fenced(String),

    /// The mutation's token was refused before it wrote anything: it is
    /// held for a write of another row count.
    #[error("{0}")]
    TokenReused(String),

    /// The table records the update's token, so an earlier attempt of it
    /// committed, but that attempt's plan is not finished: its writer may
    /// still hold it, or finishing it failed. The rows it replaces may still
    /// be live, so the retry is not reported done. Retry later: once the
    /// writer's lease expires, a retry finishes the plan.
    #[error(
        "an earlier attempt of this update committed under the same token, but {0} of its plans \
         are not finished yet; retry once the writer that ran it is gone"
    )]
    EarlierAttemptUnfinished(usize),

    /// The commit that records, before the first update or delete under a
    /// token is planned, that the table has such plans failed (see
    /// `Idempotency::mutation_tokens`). Nothing of the mutation was written.
    #[error("recording that this table takes mutations under a token failed: {0}")]
    MarkTokens(#[source] Box<ManifestCommitError>),
}

impl MutationError {
    /// True when the mutation was refused because another writer took its
    /// fence scope over, before it started or at one of its commits.
    pub(crate) fn is_fenced(&self) -> bool {
        match self {
            MutationError::Fenced(_) => true,
            MutationError::MarkTokens(e) => e.is_fenced(),
            MutationError::AppendPhase(e) => e.is_fenced(),
            MutationError::TombstonePhase(e) => e.is_fenced(),
            _ => false,
        }
    }

    /// True when the mutation's append phase cannot tell whether it published
    /// the update's rows: they may be in the table.
    pub(crate) fn is_outcome_unknown(&self) -> bool {
        matches!(self, MutationError::AppendPhase(e) if e.is_outcome_unknown())
    }

    /// The over-budget message if a budget-refused predicate eval caused this,
    /// else `None`. The append phase isn't budget-gated, so it never carries one.
    pub(crate) fn over_budget(&self) -> Option<&str> {
        match self {
            MutationError::PredicateEval(q) => q.over_budget(),
            _ => None,
        }
    }

    /// True when the mutation lost a compare-and-set race — against another
    /// writer's manifest commit, another writer's tombstone sidecar, or the
    /// compactor. The whole `delete` / `update` call is safe to reissue: the
    /// WAL either completes under the recovery sweep or is replayed
    /// idempotently, and a retry re-resolves the predicate against fresh
    /// state.
    pub(crate) fn is_conflict(&self) -> bool {
        match self {
            MutationError::Storage(e) => e.is_conflict(),
            MutationError::WalStore(e) => e.is_conflict(),
            MutationError::AppendPhase(e) => e.is_conflict(),
            MutationError::TombstonePhase(e) => e.is_conflict(),
            MutationError::EarlierAttemptUnfinished(_) => true,
            MutationError::MarkTokens(e) => e.is_conflict(),
            _ => false,
        }
    }

    /// True when the backend refused the credentials in use.
    pub(crate) fn is_permission_denied(&self) -> bool {
        match self {
            MutationError::Storage(e) => e.is_permission_denied(),
            MutationError::WalStore(e) => e.is_permission_denied(),
            MutationError::AppendPhase(e) => e.is_permission_denied(),
            MutationError::TombstonePhase(e) => e.is_permission_denied(),
            MutationError::PredicateEval(q) => q.is_permission_denied(),
            MutationError::TargetResolve(e) => e.is_permission_denied(),
            MutationError::MarkTokens(e) => e.is_permission_denied(),
            _ => false,
        }
    }
}

/// Value returned from [`SupertableWriter::update`]. Carries the
/// count of rows the predicate resolved to at call time so the
/// caller can decide whether to proceed to `commit()`. Captured
/// by value rather than reference because `update()` returns
/// after stashing the pending entry on the writer — the caller
/// doesn't otherwise hold a handle to that entry.
///
/// [`SupertableWriter::update`]: crate::supertable::writer::SupertableWriter::update
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PendingUpdate {
    /// Rows the predicate resolved to at call time. Exactly
    /// `new_rows.num_rows()` (the engine enforced the 1:1
    /// cardinality before returning).
    pub matched: usize,
}

/// Value returned from [`SupertableWriter::delete`].
///
/// [`SupertableWriter::delete`]: crate::supertable::writer::SupertableWriter::delete
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PendingDelete {
    /// Rows the predicate resolved to at call time. The
    /// commit-time pipeline will try to tombstone each of these;
    /// rows that no superfile claims at commit time are reported
    /// as `n_not_found` in the corresponding [`MutationStats`].
    pub matched: usize,
}

/// Aggregate result of a successful [`SupertableWriter::commit`].
/// One [`MutationStats`] per buffered update / delete, in
/// buffer order. Pending appends don't appear as outcome entries
/// — they're a separate concern from the WAL-driven mutation
/// path and surface only through the manifest swap.
///
/// [`SupertableWriter::commit`]: crate::supertable::writer::SupertableWriter::commit
#[derive(Debug, Clone)]
pub struct CommitResult {
    /// WAL ids minted for each buffered mutation, in buffer
    /// order. Equivalent to `outcomes.iter().map(|o| o.wal_id)`
    /// — exposed separately so callers can pin "did THIS WAL
    /// complete" without scanning the outcome list.
    pub wal_ids: Vec<WalId>,
    /// Per-operation outcomes, in buffer order.
    pub outcomes: Vec<MutationStats>,
}

/// Typed failures from [`SupertableWriter::commit`]. The buffered
/// append phase is one transaction (commit fails atomically if a
/// shard build fails); each buffered mutation is its own
/// recoverable boundary, so a mid-buffer failure surfaces
/// `PartialCommit` listing the WALs that did land durably.
///
/// [`SupertableWriter::commit`]: crate::supertable::writer::SupertableWriter::commit
#[derive(Debug, Error)]
pub enum CommitError {
    /// The pending-appends flush failed. No mutation WALs have
    /// been driven yet; the buffer (mutations + remaining
    /// appends) is preserved on the writer so the caller can
    /// retry, except the appends of a flush that cannot tell
    /// whether it published (`BuildError::OutcomeUnknown`),
    /// which are dropped.
    #[error("append-phase commit failed: {0}")]
    AppendFlush(BuildError),

    /// At least one buffered mutation failed to drive to
    /// `Complete`. WALs that landed durably before the failure
    /// are listed in `committed_wal_ids`; the recovery sweep on
    /// the next supertable open completes any operation whose
    /// WAL was written before the failure. The remaining
    /// buffered ops stay on the writer for retry.
    #[error("partial commit: {committed} of {total} mutations completed before {cause}")]
    PartialCommit {
        committed_wal_ids: Vec<WalId>,
        committed: usize,
        total: usize,
        cause: Box<MutationError>,
    },
}

impl CommitError {
    /// The over-budget message if the append flush, or a buffered mutation's
    /// predicate eval, was budget-refused, else `None`.
    pub(crate) fn over_budget(&self) -> Option<&str> {
        match self {
            CommitError::AppendFlush(b) => b.over_budget(),
            CommitError::PartialCommit { cause, .. } => cause.over_budget(),
        }
    }

    /// True when the commit failed because it lost a compare-and-set race.
    ///
    /// On `PartialCommit` this reports the *cause* of the stop; the
    /// mutations that already landed stay landed, and the writer keeps the
    /// unattempted ones buffered for the retry.
    pub(crate) fn is_conflict(&self) -> bool {
        match self {
            CommitError::AppendFlush(b) => b.is_conflict(),
            CommitError::PartialCommit { cause, .. } => cause.is_conflict(),
        }
    }

    /// True when the commit cannot tell whether its append flush, or the
    /// mutation it stopped at, published: those rows may be in the table. On
    /// `PartialCommit` this reports the cause of the stop.
    pub(crate) fn is_outcome_unknown(&self) -> bool {
        match self {
            CommitError::AppendFlush(b) => matches!(b, BuildError::OutcomeUnknown(_)),
            CommitError::PartialCommit { cause, .. } => cause.is_outcome_unknown(),
        }
    }

    /// True when the commit was refused because another writer took the
    /// writer's fence scope over. On `PartialCommit` this reports the cause
    /// of the stop.
    pub(crate) fn is_fenced(&self) -> bool {
        match self {
            CommitError::AppendFlush(b) => b.is_fenced(),
            CommitError::PartialCommit { cause, .. } => cause.is_fenced(),
        }
    }

    /// True when the backend refused the credentials in use. On
    /// `PartialCommit` this reports the *cause* of the stop, as `is_conflict`
    /// does.
    pub(crate) fn is_permission_denied(&self) -> bool {
        match self {
            CommitError::AppendFlush(b) => b.is_permission_denied(),
            CommitError::PartialCommit { cause, .. } => cause.is_permission_denied(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `over_budget` only surfaces a message when the failure was a
    /// budget-refused predicate eval; other variants carry none.
    #[test]
    fn over_budget_only_from_predicate_eval() {
        let budgeted = MutationError::PredicateEval(QueryError::OverBudget("cap".into()));
        assert_eq!(budgeted.over_budget(), Some("cap"));
        assert_eq!(
            MutationError::MatchCountExceedsCap { matched: 5, cap: 3 }.over_budget(),
            None
        );
    }
}
