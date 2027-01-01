// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! On-demand WAL recovery sweep.
//!
//! There is **no background scan** of the table's WALs. A full
//! sweep runs only when a caller invokes it: at `Supertable::open(...)`
//! time, at `Supertable::create(...).expect("create")` time when storage
//! is attached, or via the explicit operator hatch. A handle also
//! finishes the WALs it left short of `Complete` itself, one at a time
//! through [`finish_one`] (see `wal::unfinished`).
//!
//! ## What a sweep does
//!
//! 1. List every WAL state-doc at `wal/mutations/*.json`.
//! 2. For each WAL, sorted oldest-first by `wal_id`:
//!     - Read its state doc.
//!     - `Complete` → skip (the GC sweep cleans these up).
//!     - `Intent` or `Appended` → try to acquire (or preempt
//!       expired) the lease. On acquisition, drive the WAL
//!       through the remainder of its pipeline:
//!         - `Intent` UPDATE → run append phase, then tombstone
//!           phase.
//!         - `Appended` UPDATE → tombstone phase only.
//!         - `Intent` DELETE → tombstone phase only.
//! 3. Return a [`RecoveryReport`] tallying per-outcome counts so
//!    callers (tests, operators) can verify the sweep made the
//!    expected progress.
//!
//! ## Safety notes
//!
//! Every step is gated by the etag-CAS layer: a peer process
//! that takes the lease between our list and our acquire makes
//! our acquire fail with `Conflict` or `CasLost`; we skip and
//! move on. The cooperative-lease pattern means at most one
//! process drives a given WAL at a time, but if two manage to
//! squeeze through simultaneously the CAS-PUTs on the state doc
//! and the manifest pointer linearize the work — duplicate work
//! is wasted, never corrupting.
//!
//! ## Time budget
//!
//! The sweep doesn't enforce its own deadline yet; callers that
//! need bounded latency wrap with `tokio::time::timeout`. The
//! sweep is itself a sequence of independent per-WAL state
//! machines so partial progress is always safe.

use std::{fmt, sync::Arc, time::Duration};

use chrono::Utc;
use thiserror::Error;
use tracing::warn;

use crate::supertable::{
    handle::Supertable,
    idempotency::IdempotencyToken,
    wal::{
        lease::{self, LeaseError},
        persistence::{Etag, WalStore, WalStoreError},
        pipeline::{
            self, AppendPhaseError, AppendPhaseOutcome, TombstonePhaseError, TombstonePhaseOutcome,
        },
        state_doc::{OpKind, SupertableHandleId, WalId, WalState, WalStateDoc, WalToken},
    },
};

/// Aggregate counts from one recovery sweep. Stable shape so
/// integration tests + operator scripts can pin assertions
/// against it.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct RecoveryReport {
    /// Total WALs the sweep walked (including the ones it
    /// skipped due to lease conflicts or `Complete` state).
    pub n_scanned: usize,
    /// `Complete` WALs the sweep walked past without touching.
    pub n_already_complete: usize,
    /// WALs whose lease was held by a live peer at scan time.
    /// The peer will drive these to completion; this process
    /// moves on.
    pub n_held_by_peer: usize,
    /// WALs this process drove from `Intent → Appended` then on
    /// to `Complete`.
    pub n_full_pipeline_completed: usize,
    /// WALs this process drove from `Appended → Complete` (the
    /// append phase had already landed before this sweep).
    pub n_tombstone_only_completed: usize,
    /// WALs we skipped because their state-doc read failed (most
    /// likely a peer deleted the WAL between our list + our read,
    /// e.g. as part of post-`Complete` cleanup). Logged for
    /// observability.
    pub n_vanished_during_scan: usize,
    /// CAS losses during lease acquire / preempt. Recoverable;
    /// the next sweep tries again.
    pub n_cas_lost: usize,
    /// WALs whose rows are retired but whose finishing steps failed
    /// again on this sweep (see `TombstonePhaseOutcome::CompletionDeferred`).
    /// Left unowned for the next attempt.
    pub n_finish_deferred: usize,
    /// Total docs tombstoned across all WALs the sweep drove.
    pub total_targets_tombstoned: usize,
    /// Total `NotFound` outcomes across all WALs the sweep drove.
    pub total_targets_not_found: usize,
    /// WALs whose fence token a writer of a later epoch has passed, whose
    /// changes were never published, dropped without being replayed.
    pub n_fenced_off_dropped: usize,
    /// Update WALs whose rows never landed, dropped because the table
    /// already records their token from another attempt of the update.
    pub n_superseded_dropped: usize,
    /// Update WALs whose replacement rows were never stored beside their
    /// state doc: the writer stopped while writing both, before it published
    /// or retired anything, so they are dropped without being replayed.
    pub n_payload_missing_dropped: usize,
    /// WALs this engine cannot read, written by a newer engine at a WAL
    /// schema it does not know. Left untouched for an engine that knows it.
    pub n_unreadable: usize,
}

/// Typed sweep failures. Per-WAL errors aren't terminal — the
/// sweep logs them in the report and continues to the next WAL.
/// Errors surface here only when the sweep itself can't proceed
/// (LIST failure or supertable misconfiguration).
#[derive(Debug, Error)]
pub enum RecoveryError {
    /// The supertable has no storage attached. Recovery has
    /// nowhere to look for WALs; the caller's setup is wrong.
    #[error("recovery sweep requires storage; supertable has none attached")]
    NoStorageAttached,

    /// The LIST against `wal/mutations/*` failed. Without the
    /// listing the sweep can't know which WALs exist; surface
    /// the underlying storage error.
    #[error("failed to list WAL state docs: {0}")]
    ListFailed(#[from] WalStoreError),
}

/// Drive one recovery sweep against `supertable`. Sync-bridges
/// nothing — callers that want a sync entry point go through
/// `Supertable::run_recovery_sweep_once`.
///
/// `owner` is the lease-owner id this sweep stamps on every WAL
/// it acquires. `Supertable` mints one at handle construction;
/// passing it through here keeps the recovery module free of
/// id-allocation concerns.
pub async fn scan_and_recover(
    supertable: &Supertable,
    owner: SupertableHandleId,
    lease_duration: Duration,
) -> Result<RecoveryReport, RecoveryError> {
    let inner = supertable.inner();
    if inner.options.storage.is_none() {
        return Err(RecoveryError::NoStorageAttached);
    }
    let storage = inner
        .options
        .storage
        .as_ref()
        .expect("checked above")
        .clone();
    let wal_store = WalStore::new(Arc::clone(&storage));

    let mut report = RecoveryReport::default();
    let wal_ids = wal_store.list_wal_ids().await?;
    for wal_id in wal_ids {
        report.n_scanned += 1;
        match recover_one(supertable, &wal_store, wal_id, owner, lease_duration).await {
            Ok(outcome) => {
                outcome.fold_into(&mut report);
            }
            Err(step) => step.fold_into(&mut report),
        }
    }
    Ok(report)
}

/// Settle the updates and deletes of the writers a takeover of fence scope
/// `scope` just replaced: the WALs whose token is a fence of `scope` that
/// the table has passed (see [`settle_fenced_off`]). Every other WAL is
/// left to the sweeps that run as a table opens: a takeover is a commit,
/// and making it wait on other writers' expired updates would only slow it
/// down.
///
/// Whose lease a WAL carries does not matter. The lease names a table
/// handle, not a writer, and `Connection::open_table` hands every caller in
/// a process the same handle: the writer replaced may be one that shares
/// this handle with the one taking over. A WAL this reaches is fenced off
/// whoever holds it, so none of its writers can finish it.
pub(crate) async fn settle_scope_fenced_off(
    supertable: &Supertable,
    scope: &str,
    owner: SupertableHandleId,
    lease_duration: Duration,
) -> Result<RecoveryReport, RecoveryError> {
    let storage = supertable
        .inner()
        .options
        .storage
        .clone()
        .ok_or(RecoveryError::NoStorageAttached)?;
    let wal_store = WalStore::new(storage);
    let mut report = RecoveryReport::default();
    for wal_id in wal_store.list_wal_ids().await? {
        report.n_scanned += 1;
        let doc = match read_doc(&wal_store, wal_id).await {
            Ok(doc) => doc,
            Err(step) => {
                step.fold_into(&mut report);
                continue;
            }
        };
        if doc.state == WalState::Complete {
            report.n_already_complete += 1;
            continue;
        }
        let in_scope = doc.idempotency_token.as_ref().is_some_and(|token| {
            let token = token.as_token();
            matches!(token, IdempotencyToken::Fence { scope: s, .. } if s == scope)
                && supertable
                    .inner()
                    .manifest
                    .load()
                    .idempotency_fenced_off(token)
        });
        if !in_scope {
            continue;
        }
        match settle_fenced_off(supertable, &wal_store, doc, owner, lease_duration).await {
            Ok(outcome) => outcome.fold_into(&mut report),
            Err(step) => step.fold_into(&mut report),
        }
    }
    Ok(report)
}

/// Drive every WAL that carries `token` to `Complete` the way a sweep would,
/// `owner` taking each lease, as [`finish_one`] does for one. For a retry
/// of an update the table already records `token` for: the earlier attempt
/// that committed it may have died before retiring the rows it replaced,
/// and the retry must not report the update done while they are live.
/// Returns how many such WALs are left unfinished: held by another live
/// lease, or a race lost. A WAL this engine cannot read, or one gone since
/// the listing, is not counted. Nor is one whose old rows are retired but a
/// step finishing it failed again (`SweepStep::FinishDeferred`): the update
/// is applied, and a finish step that keeps failing would otherwise fail
/// every retry of it as a conflict. That WAL stays for the next sweep.
pub(crate) async fn finish_token_wals(
    supertable: &Supertable,
    wal_store: &WalStore,
    token: &WalToken,
    owner: SupertableHandleId,
    lease_duration: Duration,
) -> Result<usize, WalStoreError> {
    let mut unfinished = 0;
    for wal_id in wal_store.list_wal_ids().await? {
        let Ok(doc) = read_doc(wal_store, wal_id).await else {
            continue;
        };
        if doc.state == WalState::Complete || doc.idempotency_token.as_ref() != Some(token) {
            continue;
        }
        match recover_one(supertable, wal_store, wal_id, owner, lease_duration).await {
            Ok(_) | Err(SweepStep::Vanished | SweepStep::FinishDeferred) => {}
            Err(SweepStep::HeldByPeer | SweepStep::CasLost | SweepStep::Unreadable) => {
                unfinished += 1;
            }
        }
    }
    Ok(unfinished)
}

/// Read WAL `wal_id`'s state doc for a sweep.
async fn read_doc(wal_store: &WalStore, wal_id: WalId) -> Result<WalStateDoc, SweepStep> {
    match wal_store.read(wal_id).await {
        Ok((doc, _etag)) => Ok(doc),
        Err(WalStoreError::NewerSchema { .. }) => {
            warn!(
                ?wal_id,
                "a newer engine wrote this WAL; it is left for an engine that can read it"
            );
            Err(SweepStep::Unreadable)
        }
        // NotFound, most likely: a peer deleted it between the LIST and
        // this read, as post-`Complete` cleanup does.
        Err(_) => Err(SweepStep::Vanished),
    }
}

/// Outcome of driving one WAL through the recovery state machine.
enum OneWalOutcome {
    AlreadyComplete,
    FullPipeline {
        n_tombstoned: usize,
        n_not_found: usize,
    },
    TombstoneOnly {
        n_tombstoned: usize,
        n_not_found: usize,
    },
    FencedOffDropped,
    SupersededDropped,
    PayloadMissingDropped,
}

impl OneWalOutcome {
    fn fold_into(self, report: &mut RecoveryReport) {
        match self {
            OneWalOutcome::AlreadyComplete => {
                report.n_already_complete += 1;
            }
            OneWalOutcome::FullPipeline {
                n_tombstoned,
                n_not_found,
            } => {
                report.n_full_pipeline_completed += 1;
                report.total_targets_tombstoned += n_tombstoned;
                report.total_targets_not_found += n_not_found;
            }
            OneWalOutcome::TombstoneOnly {
                n_tombstoned,
                n_not_found,
            } => {
                report.n_tombstone_only_completed += 1;
                report.total_targets_tombstoned += n_tombstoned;
                report.total_targets_not_found += n_not_found;
            }
            OneWalOutcome::FencedOffDropped => {
                report.n_fenced_off_dropped += 1;
            }
            OneWalOutcome::SupersededDropped => {
                report.n_superseded_dropped += 1;
            }
            OneWalOutcome::PayloadMissingDropped => {
                report.n_payload_missing_dropped += 1;
            }
        }
    }
}

/// Internal flow control: per-WAL "this sweep skips it" signals.
/// These aren't typed errors that propagate to the caller — they're
/// counted in the report and the sweep moves on.
enum SweepStep {
    /// The state-doc read failed with NotFound. A peer most
    /// likely deleted it as part of post-`Complete` cleanup
    /// (the `Complete` race in the WAL pipeline). Move on.
    Vanished,
    /// Acquire returned `Conflict` — a live lease is held by a
    /// peer; we move on.
    HeldByPeer,
    /// CAS-loss anywhere — somebody else acted first. Move on.
    CasLost,
    /// The WAL's rows are retired, but a step finishing it failed; the
    /// WAL is still short of `Complete` and its lease handed back.
    FinishDeferred,
    /// A newer engine wrote the state doc, at a schema this one cannot read.
    Unreadable,
}

impl SweepStep {
    fn fold_into(self, report: &mut RecoveryReport) {
        match self {
            SweepStep::Vanished => report.n_vanished_during_scan += 1,
            SweepStep::HeldByPeer => report.n_held_by_peer += 1,
            SweepStep::CasLost => report.n_cas_lost += 1,
            SweepStep::FinishDeferred => report.n_finish_deferred += 1,
            SweepStep::Unreadable => report.n_unreadable += 1,
        }
    }
}

/// Drive one WAL to `Complete` the way a sweep would — `owner` takes its
/// lease, or finds it already complete or gone — for a handle finishing a
/// WAL it left unfinished itself. True when nothing is left to do: the WAL
/// is complete or no longer on storage. False when it is held by a live
/// peer, a race was lost, or its finish failed again.
pub(crate) async fn finish_one(
    supertable: &Supertable,
    wal_store: &WalStore,
    wal_id: WalId,
    owner: SupertableHandleId,
    lease_duration: Duration,
) -> bool {
    match recover_one(supertable, wal_store, wal_id, owner, lease_duration).await {
        Ok(_) | Err(SweepStep::Vanished) => true,
        Err(
            SweepStep::HeldByPeer
            | SweepStep::CasLost
            | SweepStep::FinishDeferred
            | SweepStep::Unreadable,
        ) => false,
    }
}

async fn recover_one(
    supertable: &Supertable,
    wal_store: &WalStore,
    wal_id: WalId,
    owner: SupertableHandleId,
    lease_duration: Duration,
) -> Result<OneWalOutcome, SweepStep> {
    let doc = read_doc(wal_store, wal_id).await?;

    // Complete WALs need no work.
    if doc.state == WalState::Complete {
        return Ok(OneWalOutcome::AlreadyComplete);
    }

    // A WAL whose fence epoch the table has passed belongs to a writer
    // another one took the scope over from. A later commit of the same
    // writer does not count: its own unfinished mutation is finished as any
    // other.
    if let Some(token) = &doc.idempotency_token
        && supertable
            .inner()
            .manifest
            .load()
            .idempotency_fenced_off(token.as_token())
    {
        return settle_fenced_off(supertable, wal_store, doc, owner, lease_duration).await;
    }

    // Acquire (or preempt-expired) the lease. The acquired etag
    // is the one the pipeline drivers will CAS against on their
    // first state advance; from here on contention surfaces as
    // CAS-loss in the pipeline (not here).
    let now = Utc::now();
    let (doc, etag) = match lease::try_acquire(wal_store, wal_id, owner, now, lease_duration).await
    {
        Ok((d, e)) => (d, e),
        Err(LeaseError::Conflict { .. }) => return Err(SweepStep::HeldByPeer),
        Err(LeaseError::CasLost) => return Err(SweepStep::CasLost),
        Err(LeaseError::InvalidPreState { .. }) => {
            // Raced with a Complete transition between our
            // first read and the acquire. Treat as already-
            // complete; the GC sweep will reap the state doc
            // later.
            return Ok(OneWalOutcome::AlreadyComplete);
        }
        Err(_) => return Err(SweepStep::CasLost),
    };

    let driven = drive_to_complete(supertable, wal_store, doc, etag).await;
    if let Err(SweepStep::FinishDeferred) = driven {
        // Hand the lease back, as the writer does, so the next attempt —
        // this handle's, a peer's, the next sweep's — need not wait out the
        // lease span. A failed release leaves it to expire on its own.
        let _ = lease::try_release(wal_store, wal_id, owner).await;
    }
    driven
}

/// Settle a WAL whose fence token a writer of a later epoch has passed.
///
/// Its changes are never replayed: a later writer has committed since, and
/// replaying an update would bring back rows the later writer replaced or
/// deleted. So the WAL is dropped, with one exception. An update whose new
/// rows were already published has its old rows retired as planned, under
/// no token: the table already shows the new rows, and dropping the WAL
/// would leave the old ones beside them.
///
/// Tombstones a dropped delete wrote before it was cut off stay in the
/// sidecars: tombstone bits are written to each superfile's sidecar outside
/// the manifest's compare-and-swap, so nothing can take them back. They are
/// settled before the WAL is dropped (`pipeline::settle_landed_tombstones`),
/// so readers and the hidden vector index see the same rows retired. The
/// delete checks its fence against a fresh manifest before each round of
/// sidecar writes (see `pipeline::check_delete_fence`), so such bits come
/// from a round that passed that check before the later writer's first
/// commit. They name only rows committed before that first commit. A round
/// paused between its check and its writes may still land bits after this
/// settles them. The delete checks its fence once more after its writes,
/// and then settles those bits itself and fails as fenced (see
/// `pipeline::refuse_fenced_delete`). Only a writer that dies between its
/// writes and that check leaves bits no reader is told of until the next
/// stamp of that superfile.
async fn settle_fenced_off(
    supertable: &Supertable,
    wal_store: &WalStore,
    doc: WalStateDoc,
    owner: SupertableHandleId,
    lease_duration: Duration,
) -> Result<OneWalOutcome, SweepStep> {
    let inner = supertable.inner();
    let published = doc.op_kind == OpKind::Update
        && (doc.state == WalState::Appended
            || pipeline::update_rows_landed(inner, &inner.manifest.load_full(), &doc)
                .await
                .map_err(|e| skipped_on_error(&doc, "read whether its rows landed", &e))?);
    if published {
        let (doc, etag) = match lease::take_over(
            wal_store,
            doc.wal_id,
            owner,
            Utc::now(),
            lease_duration,
        )
        .await
        {
            Ok(acquired) => acquired,
            Err(LeaseError::InvalidPreState { .. }) => {
                return Ok(OneWalOutcome::AlreadyComplete);
            }
            Err(_) => return Err(SweepStep::CasLost),
        };
        let doc = WalStateDoc {
            idempotency_token: None,
            ..doc
        };
        return drive_to_complete(supertable, wal_store, doc, etag).await;
    }
    if doc.op_kind == OpKind::Delete
        && pipeline::settle_landed_tombstones(supertable, wal_store, &doc)
            .await
            .is_err()
    {
        return Err(SweepStep::CasLost);
    }
    if pipeline::drop_unpublished_wal(wal_store, doc.wal_id)
        .await
        .is_err()
    {
        return Err(SweepStep::CasLost);
    }
    Ok(OneWalOutcome::FencedOffDropped)
}

/// A step that failed for a reason other than a peer acting first, skipped
/// as a lost race is: counted with them in the report, so the cause is logged
/// here.
fn skipped_on_error(doc: &WalStateDoc, step: &str, error: &dyn fmt::Display) -> SweepStep {
    warn!(
        wal_id = ?doc.wal_id,
        error = %error,
        "recovery could not {step} for an update; a later sweep retries it"
    );
    SweepStep::CasLost
}

/// Run the remaining pipeline steps based on the WAL's current
/// state + op-kind. Returns the outcome of the work; per-step
/// errors propagate as `SweepStep::CasLost` so the sweep moves
/// on without aborting.
async fn drive_to_complete(
    supertable: &Supertable,
    wal_store: &WalStore,
    doc: WalStateDoc,
    etag: Etag,
) -> Result<OneWalOutcome, SweepStep> {
    let (post_doc, post_etag, append_ran) = match (doc.op_kind, doc.state) {
        (OpKind::Update, WalState::Intent) => {
            // A driver that died after publishing the rows leaves the WAL in
            // `Intent`; a merge since may have folded their superfile into
            // another, which the append phase's own check would miss.
            match pipeline::advance_if_rows_landed(supertable, wal_store, &doc, &etag).await {
                Ok(Some((landed, landed_etag))) => {
                    return finish_tombstones(supertable, wal_store, landed, landed_etag, true)
                        .await;
                }
                Ok(None) => {}
                Err(e) => return Err(skipped_on_error(&doc, "advance past its landed rows", &e)),
            }
            // The writer stores the replacement rows and the state doc side
            // by side, and lands bits or publishes only once both are down. A
            // doc whose rows are missing is one whose writer stopped in
            // between: nothing of it is in the table, so it is dropped before
            // any bit lands for it.
            match wal_store.has_arrow(doc.wal_id).await {
                Ok(true) => {}
                Ok(false) => {
                    return pipeline::drop_unpublished_wal(wal_store, doc.wal_id)
                        .await
                        .map(|()| OneWalOutcome::PayloadMissingDropped)
                        .map_err(|_| SweepStep::CasLost);
                }
                Err(e) => {
                    let wal_id = doc.wal_id.0;
                    warn!(wal_id, error = %e, "recovery could not tell whether an update's replacement rows are stored");
                    return Err(SweepStep::CasLost);
                }
            }
            // As the writer drives it: the old rows' bits land (those a crash
            // left unlanded), then the replacement publishes with their stamps.
            // An update under a fence token lands no bits here: it publishes
            // first and retires its old rows after (see
            // `pipeline::publishes_before_retiring`).
            let (doc, etag) =
                match pipeline::land_update_tombstones(supertable, wal_store, &doc, &etag).await {
                    Ok(landed) => landed,
                    Err(e) => {
                        // Counted as a skip like the other steps' failures,
                        // but a storage error is not a peer acting first.
                        let wal_id = doc.wal_id.0;
                        warn!(wal_id, error = %e, "recovery could not land an update's tombstones");
                        return Err(SweepStep::CasLost);
                    }
                };
            // Recovery is maintenance — a recovered WAL's build is not any
            // live op's work, so no collector.
            match pipeline::run_append_phase(supertable, wal_store, &doc, &etag, None).await {
                Ok((_, d, e)) => (d, e, true),
                // Another attempt of the update published its rows under its
                // token: this one's must not land too.
                Err(e) if e.is_superseded() => {
                    return pipeline::drop_unpublished_wal(wal_store, doc.wal_id)
                        .await
                        .map(|()| OneWalOutcome::SupersededDropped)
                        .map_err(|_| SweepStep::CasLost);
                }
                Err(AppendPhaseError::WalStore(WalStoreError::CasFailed { .. })) => {
                    return Err(SweepStep::CasLost);
                }
                Err(e) => return Err(skipped_on_error(&doc, "publish its rows", &e)),
            }
        }
        (OpKind::Update, WalState::Appended) | (OpKind::Delete, WalState::Intent) => {
            (doc, etag, false)
        }
        // `Complete` was filtered out above; any other state-doc
        // shape is a builder bug that surfaced after lease
        // acquisition. Treat as skip; future sweeps can pick it
        // up if the underlying inconsistency is repaired.
        _ => return Err(SweepStep::CasLost),
    };

    finish_tombstones(supertable, wal_store, post_doc, post_etag, append_ran).await
}

/// The tombstone phase of [`drive_to_complete`], once any append phase is
/// done; `append_ran` when this drive published or found the rows.
async fn finish_tombstones(
    supertable: &Supertable,
    wal_store: &WalStore,
    post_doc: WalStateDoc,
    post_etag: Etag,
    append_ran: bool,
) -> Result<OneWalOutcome, SweepStep> {
    let outcome =
        match pipeline::run_tombstone_phase(supertable, wal_store, &post_doc, &post_etag).await {
            // The rows are retired but finishing failed again: the WAL is
            // still short of `Complete`, for a later attempt.
            Ok((TombstonePhaseOutcome::CompletionDeferred { .. }, _, _))
            | Err(TombstonePhaseError::RetiredButUnfinished { .. }) => {
                return Err(SweepStep::FinishDeferred);
            }
            Ok((outcome, _, _)) => outcome.counts(),
            Err(TombstonePhaseError::WalStore(WalStoreError::CasFailed { .. })) => {
                return Err(SweepStep::CasLost);
            }
            Err(_) => return Err(SweepStep::CasLost),
        };

    // Unused but pinned; clippy won't otherwise see that
    // append_ran is consumed below.
    let _ = AppendPhaseOutcome::Applied;
    if append_ran {
        Ok(OneWalOutcome::FullPipeline {
            n_tombstoned: outcome.0,
            n_not_found: outcome.1,
        })
    } else {
        Ok(OneWalOutcome::TombstoneOnly {
            n_tombstoned: outcome.0,
            n_not_found: outcome.1,
        })
    }
}

#[cfg(test)]
mod tests {
    use chrono::Utc;
    use tempfile::TempDir;
    use uuid::Uuid;

    use super::*;
    use crate::{
        storage::{LocalFsStorageProvider, StorageProvider},
        supertable::{
            Supertable,
            wal::state_doc::{
                Lease, OpKind, RowId, SCHEMA_VERSION, SupertableHandleId, TombstoneEntry,
                TombstoneOutcome,
            },
        },
        test_helpers::default_supertable_options,
    };

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn scan_empty_supertable_reports_zero_work() {
        let dir = TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let st =
            Supertable::create(default_supertable_options().with_storage(Arc::clone(&storage)))
                .expect("create");
        let report = scan_and_recover(&st, SupertableHandleId(0xCAFE), Duration::from_secs(30))
            .await
            .expect("sweep");
        assert_eq!(report, RecoveryReport::default());
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn sweep_drives_intent_delete_wal_to_complete() {
        // Pre-seed an Intent DELETE WAL whose target doesn't exist
        // anywhere in the (empty) supertable. Recovery's tombstone
        // pass resolves to NotFound and advances to Complete.
        let dir = TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let st =
            Supertable::create(default_supertable_options().with_storage(Arc::clone(&storage)))
                .expect("create");
        let ws = WalStore::new(Arc::clone(&storage));
        let wal_doc = WalStateDoc {
            wal_id: WalId(1234),
            schema_version: SCHEMA_VERSION,
            op_kind: OpKind::Delete,
            state: WalState::Intent,
            created_at: Utc::now(),
            lease: None,
            predicate_repr: "test".into(),
            target_ids: vec![RowId(99)],
            new_row_count: None,
            new_row_content_hash: None,
            preallocated_superfile_id: None,
            minted_id_spans: Vec::new(),
            tombstone_progress: vec![TombstoneEntry {
                target_id: RowId(99),
                outcome: TombstoneOutcome::Pending,
                tombstoned_in_superfile: None,
            }],
            schema_id: None,
            idempotency_token: None,
        };
        ws.create(&wal_doc).await.expect("seed");
        let owner = SupertableHandleId(0xC0DE);

        let report = scan_and_recover(&st, owner, Duration::from_secs(30))
            .await
            .expect("sweep");
        assert_eq!(report.n_scanned, 1);
        assert_eq!(report.n_tombstone_only_completed, 1);
        assert_eq!(report.total_targets_not_found, 1);
        assert_eq!(report.total_targets_tombstoned, 0);

        // The WAL is now Complete on disk.
        let (doc_after, _etag) = ws.read(WalId(1234)).await.expect("read");
        assert_eq!(doc_after.state, WalState::Complete);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn sweep_skips_complete_walls_without_touching_state() {
        let dir = TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let st =
            Supertable::create(default_supertable_options().with_storage(Arc::clone(&storage)))
                .expect("create");
        let ws = WalStore::new(Arc::clone(&storage));
        let mut wal_doc = WalStateDoc {
            wal_id: WalId(5678),
            schema_version: SCHEMA_VERSION,
            op_kind: OpKind::Delete,
            state: WalState::Complete,
            created_at: Utc::now(),
            lease: None,
            predicate_repr: "test".into(),
            target_ids: vec![RowId(1)],
            new_row_count: None,
            new_row_content_hash: None,
            preallocated_superfile_id: None,
            minted_id_spans: Vec::new(),
            tombstone_progress: vec![TombstoneEntry {
                target_id: RowId(1),
                outcome: TombstoneOutcome::Tombstoned,
                tombstoned_in_superfile: Some(Uuid::from_u128(0xCAFE)),
            }],
            schema_id: None,
            idempotency_token: None,
        };
        // ensure doc_id 1 doesn't collide if we re-run
        wal_doc.predicate_repr = "noop".into();
        let etag_before = ws.create(&wal_doc).await.expect("seed");

        let report = scan_and_recover(&st, SupertableHandleId(0xABCD), Duration::from_secs(30))
            .await
            .expect("sweep");
        assert_eq!(report.n_scanned, 1);
        assert_eq!(report.n_already_complete, 1);
        assert_eq!(report.n_tombstone_only_completed, 0);

        // Etag unchanged → sweep didn't touch the state doc.
        let (_, etag_after) = ws.read(WalId(5678)).await.expect("read");
        assert_eq!(etag_after, etag_before);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn sweep_skips_wal_held_by_live_peer() {
        let dir = TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let st =
            Supertable::create(default_supertable_options().with_storage(Arc::clone(&storage)))
                .expect("create");
        let ws = WalStore::new(Arc::clone(&storage));
        let now = Utc::now();
        let wal_doc = WalStateDoc {
            wal_id: WalId(9999),
            schema_version: SCHEMA_VERSION,
            op_kind: OpKind::Delete,
            state: WalState::Intent,
            created_at: now,
            lease: Some(Lease {
                owner: SupertableHandleId(0xDEAD_DEAD),
                acquired_at: now,
                expires_at: now + chrono::Duration::seconds(120),
            }),
            predicate_repr: "held".into(),
            target_ids: vec![RowId(1)],
            new_row_count: None,
            new_row_content_hash: None,
            preallocated_superfile_id: None,
            minted_id_spans: Vec::new(),
            tombstone_progress: vec![TombstoneEntry {
                target_id: RowId(1),
                outcome: TombstoneOutcome::Pending,
                tombstoned_in_superfile: None,
            }],
            schema_id: None,
            idempotency_token: None,
        };
        ws.create(&wal_doc).await.expect("seed");
        let report = scan_and_recover(&st, SupertableHandleId(0xBEEF), Duration::from_secs(30))
            .await
            .expect("sweep");
        assert_eq!(report.n_scanned, 1);
        assert_eq!(report.n_held_by_peer, 1);
        assert_eq!(report.n_tombstone_only_completed, 0);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn sweep_against_in_memory_supertable_errors_cleanly() {
        let st = Supertable::create(default_supertable_options()).expect("create");
        let err = scan_and_recover(&st, SupertableHandleId(0xC0DE), Duration::from_secs(30))
            .await
            .expect_err("must error");
        assert!(matches!(err, RecoveryError::NoStorageAttached));
    }

    // Operator-hatch wrapper coverage. `Supertable::run_recovery_sweep_once`
    // is a crate internal (`pub(crate)`), not public API, so these live
    // in-crate rather than in the integration `tests/` crate.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn run_recovery_sweep_once_hatch_reports_zero_work_on_empty_storage() {
        let dir = TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let st =
            Supertable::create(default_supertable_options().with_storage(Arc::clone(&storage)))
                .expect("create");
        let report = st.run_recovery_sweep_once().await.expect("sweep");
        assert_eq!(report.n_scanned, 0);
        assert_eq!(report.n_already_complete, 0);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn run_recovery_sweep_once_hatch_errors_on_in_memory_supertable() {
        let st = Supertable::create(default_supertable_options()).expect("create");
        let err = st.run_recovery_sweep_once().await.expect_err("must error");
        assert!(matches!(err, RecoveryError::NoStorageAttached));
    }
}
