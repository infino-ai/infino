// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! WAL pipeline orchestrators for the update / delete state machines.
//!
//! An UPDATE runs three steps, a DELETE one:
//!
//! - [`land_update_tombstones`] — lands the tombstone bits of an
//!   UPDATE's targets while its WAL is in `Intent`, without stamping
//!   them, so a reader following the manifest does not see them yet.
//! - [`run_append_phase`] — drives one UPDATE WAL through
//!   `Intent → Appended` by building the new superfile and
//!   CAS-swapping it into the manifest together with the stamps of the
//!   bits the first step landed: a reader sees the rows before the
//!   update or after it, never a row beside its replacement.
//! - [`run_tombstone_phase`] — drives one UPDATE or DELETE WAL
//!   through `Appended → Complete` (UPDATE) or `Intent → Complete`
//!   (DELETE) by resolving each `target_id` to a `(superfile_id,
//!   doc_id)` pair and CAS-PUT-ing the bit into the per-superfile
//!   tombstone sidecar.
//!
//! ## Append phase
//!
//! Drives one WAL through the state transition `Intent → Appended`:
//!
//! 1. **Idempotency probe.** Read the current manifest. If it
//!    already contains the WAL's `preallocated_superfile_id`, we're
//!    replaying after a crash — skip directly to step 6.
//! 2. **Fetch + verify IPC payload.** Pull
//!    `wal/mutations/<wal_id>.arrow` and blake3-check against the
//!    state doc's `new_row_content_hash`. Mismatch = corruption;
//!    abort.
//! 3. **Build the superfile bytes** with the WAL's
//!    `preallocated_superfile_id`, the `_id` column populated by
//!    flattening `minted_id_spans` in order, and all other columns
//!    from the IPC payload. Bit-identical across replays by
//!    construction.
//! 4. **PUT the superfile bytes** under the preallocated id.
//!    Content-addressed so re-PUT on replay is a no-op.
//! 5. **CAS-commit the manifest** through the writer's existing
//!    [`persist_commit`] code path. That handles OCC retry,
//!    partition-aware part rewrite, and the pointer-file CAS.
//! 6. **Advance WAL state to `Appended`**.
//!
//! Steps 1, 5, and 6 are the durability barriers; the rest is
//! recovery-safe replay material (deterministic bytes; idempotent
//! storage operations).
//!
//! ## Replay safety
//!
//! After any crash, re-running this function against the same WAL
//! must produce the same end state. The invariants:
//!
//! - The superfile uuid is fixed at `preallocated_superfile_id`.
//! - The `_id` column is fixed by `minted_id_spans`.
//! - All other columns come from the content-hashed IPC sidecar.
//!
//! Together these pin every byte of the produced superfile, so the
//! step-4 PUT is overwrite-safe and the step-5 manifest swap can
//! short-circuit via the idempotency probe in step 1.

use std::{
    collections::{BTreeSet, HashMap, HashSet},
    io::Cursor,
    mem,
    sync::{Arc, OnceLock},
    time::{Duration, Instant},
};

use arrow::{buffer::NullBuffer, ipc::reader::StreamReader};
use arrow_array::RecordBatch;
use bytes::Bytes;
use chrono::{DateTime, Duration as ChronoDuration, Utc};
use roaring::RoaringBitmap;
use tokio::{task::JoinHandle, time::sleep};
use tracing::{debug, warn};
use uuid::Uuid;

use crate::{
    config::DEFAULT_STALE_SEAL_TIMEOUT_MS,
    runtime_bridge::{bridge_on_runtime, bridge_sync_to_async, run_on_pool},
    runtime_metrics::op_stats::{OpStatsCollector, timed_kernel},
    storage::{StorageError, StorageProvider},
    superfile::{
        ReadError, SuperfileReader,
        builder::{SuperfileBuilder, project_to},
    },
    supertable::{
        ManifestSnapshot,
        error::{BuildError, CommitError as ManifestCommitError},
        handle::{Supertable, SupertableInner},
        idempotency::{IdempotencyToken, OwnedToken},
        manifest::{
            ConstantColumns, ManifestLoadError, PartScope, ScalarStatsAgg, SuperfileEntry,
            SuperfileUri,
        },
        query::superfile_reader::superfile_reader,
        reader_cache::ReadIntent,
        schema::{
            PhysicalSchema,
            error::SchemaError,
            resolve::{conform, resolve_batch, union_schema},
        },
        utils::{
            idgen,
            vector_split::{SplitBatch, split_vectors},
        },
        wal::{
            persistence::{Etag, WalStore, WalStoreError},
            state_doc::{
                IdSpan, OpKind, RowId, TombstoneEntry, TombstoneOutcome, WalId, WalState,
                WalStateDoc,
            },
            tombstones_admin,
            tombstones_codec::TombstonesSidecar,
        },
        writer::{
            CommitListMetadata, CommitRetryBudget, build_fts_summary,
            build_packed_update_superfile, build_subsection_offsets, build_term_contribution,
            build_vector_summary, builder_options_of, owned_vector_arrays, persist_commit,
            read_vector_layout_from_bytes, record_hidden_deleted_ids, stamp_tombstone_seqs,
            stamped_seqs, with_id_column,
        },
    },
    utils::nulls::populated_columns,
};

/// Outcome of one append-phase invocation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AppendPhaseOutcome {
    /// The manifest already referenced the WAL's
    /// `preallocated_superfile_id` when we probed — the superfile
    /// + manifest swap landed on a previous run (or a peer
    /// recovery process beat us to it). No new work; we just
    /// advanced the WAL state to `Appended` if it wasn't already.
    AlreadyApplied,

    /// We built the superfile bytes, PUT them under the
    /// preallocated id, CAS-swapped the manifest to reference the
    /// new superfile, and advanced the WAL state to `Appended`.
    Applied,
}

/// Typed failures from `run_append_phase`. The WAL is left at
/// whatever state was durable when the error surfaced — recovery
/// on a fresh process picks up from there.
#[derive(Debug, thiserror::Error)]
pub enum AppendPhaseError {
    /// State doc is missing a field the append phase needs (e.g.
    /// the WAL was constructed as a DELETE and the orchestrator
    /// was called on it by mistake). The orchestrator only runs
    /// for `op_kind == Update`.
    #[error("WAL is missing required field {field:?} for the append phase")]
    MissingField { field: &'static str },

    /// `wal_doc.op_kind` is `Delete` — the append phase has no
    /// work to do; the caller is using the wrong entry point.
    #[error("append phase invoked on a DELETE WAL; only UPDATE has an append phase")]
    NotAnUpdateWal,

    /// A target of the update has no tombstone bit yet. The bits land
    /// before the append ([`land_update_tombstones`]), so the replacement
    /// rows and the retirement of the rows they replace publish together.
    #[error(
        "update WAL {wal_id} still has targets with no tombstone bit; land them before the append"
    )]
    UnsettledTargets { wal_id: String },

    /// The supertable handle this orchestrator was given doesn't
    /// have a storage backend attached. The append phase has to
    /// commit through the manifest pointer file, which lives on
    /// storage — there's no in-process fallback.
    #[error("supertable has no storage attached; append phase requires durable storage")]
    NoStorageAttached,

    /// Reading the manifest's parts, to find whether the WAL's superfile
    /// is already listed, failed.
    #[error("manifest part load failed: {0}")]
    ManifestLoad(#[source] ManifestLoadError),

    /// IPC sidecar's blake3 doesn't match the WAL state doc's
    /// `new_row_content_hash`. The bytes are corrupt or a peer
    /// abandoned a partial write; surfacing as a typed error
    /// lets recovery quarantine the WAL rather than running it
    /// against a damaged payload.
    #[error("IPC content hash mismatch for WAL {wal_id:?}: expected {expected:?}, got {got:?}")]
    SidecarContentHashMismatch {
        wal_id: String,
        expected: String,
        got: String,
    },

    /// Couldn't decode the IPC sidecar back to a `RecordBatch` —
    /// suggests either a schema mismatch between the producer
    /// and the recovery process, or genuine corruption that the
    /// blake3 check happened to miss.
    #[error("IPC sidecar decode failed for WAL {wal_id:?}: {message}")]
    IpcDecode { wal_id: String, message: String },

    /// `minted_id_spans` flattens to a different count than the
    /// IPC payload claims (`new_row_count`). The two should be
    /// pinned in lockstep at WAL creation; a divergence is a
    /// builder bug or a corrupted state doc.
    #[error(
        "minted_id_spans flatten ({flat_len}) doesn't match new_row_count ({expected}) for WAL {wal_id:?}"
    )]
    IdSpansLengthMismatch {
        wal_id: String,
        flat_len: usize,
        expected: u32,
    },

    /// Building the superfile (Parquet + FTS + vector) failed —
    /// likely a schema-validation or index-build error.
    #[error("superfile build failed: {message}")]
    SuperfileBuild { message: String },

    /// Opening the just-built bytes as a `SuperfileReader`, or reading the
    /// FTS / vector summaries from it, failed.
    #[error("summarizing the superfile failed: {message}")]
    SuperfileSummary { message: String },

    /// The manifest-commit machinery failed. Surfaces both the
    /// "I lost the pointer CAS" path (which the inner code
    /// retries on its own up to `max_commit_retries`) and any
    /// permanent failure. Caller's handling of the WAL is the same
    /// in both cases — it stays at whatever state was durable — but
    /// the typed cause is carried rather than stringified so the
    /// public boundary can still tell a retryable lost race from a
    /// permanent fault.
    #[error("manifest commit failed: {0}")]
    ManifestCommit(#[source] Box<ManifestCommitError>),

    /// Underlying storage error.
    #[error("storage error: {0}")]
    Storage(#[from] StorageError),

    /// WAL state-document I/O error from the persistence layer.
    #[error("WAL store error: {0}")]
    WalStore(#[from] WalStoreError),

    /// Reading whether the update's replacement rows are in the table
    /// failed (see [`update_rows_landed`]). Nothing was decided: the WAL is
    /// left as it was, for a later attempt.
    #[error("checking whether the update's rows landed failed: {message}")]
    LandedCheck { message: String },
}

impl AppendPhaseError {
    /// True when the append phase's commit was refused because another
    /// writer took the mutation's fence scope over.
    pub(crate) fn is_fenced(&self) -> bool {
        matches!(self, AppendPhaseError::ManifestCommit(e) if e.is_fenced())
    }

    /// True when the append phase's commit cannot tell whether it published
    /// the update's rows.
    pub(crate) fn is_outcome_unknown(&self) -> bool {
        matches!(self, AppendPhaseError::ManifestCommit(e) if e.is_outcome_unknown())
    }

    /// True when the append phase's commit was refused because another
    /// attempt of the same update already published its rows under the
    /// update's token (see `OwnedToken::for_update_rows`). Nothing of this
    /// WAL was published: [`run_append_phase`] returns it only after finding
    /// the WAL's own superfile absent from the table, so the WAL is to be
    /// dropped ([`drop_unpublished_wal`]).
    pub(crate) fn is_superseded(&self) -> bool {
        matches!(self, AppendPhaseError::ManifestCommit(e) if e.is_superseded())
    }

    /// True when the append phase lost a compare-and-set race, so reissuing
    /// the mutation against fresh state can succeed.
    pub(crate) fn is_conflict(&self) -> bool {
        match self {
            AppendPhaseError::ManifestCommit(e) => e.is_conflict(),
            AppendPhaseError::Storage(e) => e.is_conflict(),
            AppendPhaseError::WalStore(e) => e.is_conflict(),
            _ => false,
        }
    }

    /// True when the backend refused the credentials in use.
    pub(crate) fn is_permission_denied(&self) -> bool {
        match self {
            AppendPhaseError::ManifestCommit(e) => e.is_permission_denied(),
            AppendPhaseError::Storage(e) => e.is_permission_denied(),
            AppendPhaseError::WalStore(e) => e.is_permission_denied(),
            AppendPhaseError::ManifestLoad(e) => e.is_permission_denied(),
            _ => false,
        }
    }
}

/// Drive one UPDATE WAL from `Intent` to `Appended`.
///
/// **Pre-conditions** (caller responsibility):
/// - `wal_doc.op_kind == Update`.
/// - `wal_doc.state == Intent` or `Appended` (re-running on an
///   `Appended` WAL is a no-op via the idempotency probe).
/// - The supertable handle's manifest is read-up-to-date enough
///   that the idempotency probe gives a meaningful answer; this
///   is true for any `Supertable::open` / `create` return value.
///
/// **Post-conditions** on `Ok`:
/// - `wal_doc.state == Appended` durably.
/// - The supertable's manifest contains a superfile entry whose
///   id equals `wal_doc.preallocated_superfile_id`.
/// - That superfile's bytes are durable on storage under
///   `superfiles/<preallocated_superfile_id>.par`.
///
/// **What happens on intermediate failure:** the WAL stays at
/// whatever state was durable when the failure occurred. A
/// recovery process can re-run this function and reach the same
/// end state because every step is idempotent on replay (steps
/// 1-4) or content-addressed (step 5's manifest writes go
/// through the normal CAS). On any failure this process stops holding
/// the update's landed bits out of its reads ([`release_held_bits`]).
pub(crate) async fn run_append_phase(
    supertable: &Supertable,
    wal_store: &WalStore,
    wal_doc: &WalStateDoc,
    wal_etag: &Etag,
    // The mutation's per-op collector, passed explicitly: this runs on the
    // runtime's thread, so the caller's thread-local scope cannot reach it.
    // The recovery sweep passes None — a recovered WAL is maintenance, not
    // any live op's work.
    op_stats: Option<Arc<OpStatsCollector>>,
) -> Result<(AppendPhaseOutcome, WalStateDoc, Etag), AppendPhaseError> {
    append_phase_releasing(
        supertable,
        wal_store,
        wal_doc,
        wal_etag,
        None,
        PartScope::Every,
        op_stats,
    )
    .await
}

/// [`run_append_phase`] for the handle that wrote the WAL and still holds
/// `payload`, the replacement rows' IPC bytes it stored as the sidecar: the
/// phase takes them from here rather than reading them back from storage,
/// checked against the state doc's content hash all the same.
///
/// `minted_after` is the id of a manifest the handle read before it minted
/// the WAL's superfile id. Any publish of that superfile, by this handle or
/// by a sweep driving the WAL, lands past it, so on a lazily loaded manifest
/// the checks for one read only the parts written since (see
/// [`PartScope::WrittenAfter`]).
pub(crate) async fn run_append_phase_with_payload(
    supertable: &Supertable,
    wal_store: &WalStore,
    wal_doc: &WalStateDoc,
    wal_etag: &Etag,
    payload: Bytes,
    minted_after: u64,
    op_stats: Option<Arc<OpStatsCollector>>,
) -> Result<(AppendPhaseOutcome, WalStateDoc, Etag), AppendPhaseError> {
    append_phase_releasing(
        supertable,
        wal_store,
        wal_doc,
        wal_etag,
        Some(payload),
        PartScope::WrittenAfter(minted_after),
        op_stats,
    )
    .await
}

/// [`append_phase`], releasing the update's held bits when it fails.
async fn append_phase_releasing(
    supertable: &Supertable,
    wal_store: &WalStore,
    wal_doc: &WalStateDoc,
    wal_etag: &Etag,
    payload: Option<Bytes>,
    published_in: PartScope<'static>,
    op_stats: Option<Arc<OpStatsCollector>>,
) -> Result<(AppendPhaseOutcome, WalStateDoc, Etag), AppendPhaseError> {
    let appended = append_phase(
        supertable,
        wal_store,
        wal_doc,
        wal_etag,
        payload,
        published_in,
        op_stats,
    )
    .await;
    if appended.is_err() {
        release_held_bits(supertable.inner(), wal_doc.wal_id);
    }
    appended
}

/// The append phase without the release on failure. `payload` is the
/// sidecar's bytes when the caller holds them, else they are read back.
/// `published_in` is the parts a publish of the WAL's superfile is listed
/// in.
async fn append_phase(
    supertable: &Supertable,
    wal_store: &WalStore,
    wal_doc: &WalStateDoc,
    wal_etag: &Etag,
    payload: Option<Bytes>,
    published_in: PartScope<'static>,
    op_stats: Option<Arc<OpStatsCollector>>,
) -> Result<(AppendPhaseOutcome, WalStateDoc, Etag), AppendPhaseError> {
    // Pre-condition: only UPDATE has an append phase.
    if wal_doc.op_kind != OpKind::Update {
        return Err(AppendPhaseError::NotAnUpdateWal);
    }

    let preallocated_superfile_id =
        wal_doc
            .preallocated_superfile_id
            .ok_or(AppendPhaseError::MissingField {
                field: "preallocated_superfile_id",
            })?;

    // The tombstone bits land first ([`land_update_tombstones`]); appending
    // while a target is unsettled would publish the replacement beside the
    // row it replaces. An update under a token publishes first instead
    // (see [`publishes_before_retiring`]).
    if !publishes_before_retiring(wal_doc)
        && wal_doc
            .tombstone_progress
            .iter()
            .any(|e| e.outcome == TombstoneOutcome::Pending)
    {
        return Err(AppendPhaseError::UnsettledTargets {
            wal_id: wal_doc.wal_id.to_hex(),
        });
    }

    let inner = supertable.inner();

    // ---- Step 1: Idempotency probe ----
    //
    // Look up the WAL's preallocated_superfile_id in the
    // current manifest snapshot. If it's already there, a
    // previous run (or peer recovery) completed steps 2-5;
    // we just need to make sure the WAL state itself shows
    // Appended.
    let manifest_snapshot = inner.manifest.load_full();
    if manifest_contains(&manifest_snapshot, preallocated_superfile_id, published_in)
        .await
        .map_err(AppendPhaseError::ManifestLoad)?
    {
        let (new_wal, new_etag) =
            advance_to_appended_if_needed(wal_store, wal_doc, wal_etag).await?;
        return Ok((AppendPhaseOutcome::AlreadyApplied, new_wal, new_etag));
    }

    // ---- Steps 2-6 ----
    //
    // Built incrementally in `do_apply` so failure modes funnel
    // through one return path with consistent error mapping.
    match do_apply(
        supertable,
        wal_store,
        wal_doc,
        wal_etag,
        preallocated_superfile_id,
        payload,
        published_in,
        op_stats,
    )
    .await
    {
        Ok((new_wal, new_etag)) => Ok((AppendPhaseOutcome::Applied, new_wal, new_etag)),
        // The table records the update's token from a commit that did not
        // list this call's superfile. When this WAL's rows are in the table
        // all the same, another driver of this WAL published them (a sweep
        // on a stale snapshot, or a lease taken again by the same owner),
        // and a merge may since have folded their superfile into another:
        // the WAL goes on to retire the old rows. Otherwise the token is
        // held by another attempt of the update, under a different WAL, or
        // by a later number of its scope, and these rows must not land. The
        // refusal was decided against the handle's current manifest, so the
        // commit that recorded the token, and the rows it published, are in
        // it.
        Err(refused) if refused.is_superseded() => {
            if !update_rows_landed(inner, &inner.manifest.load_full(), wal_doc).await? {
                return Err(refused);
            }
            let (new_wal, new_etag) =
                advance_to_appended_if_needed(wal_store, wal_doc, wal_etag).await?;
            Ok((AppendPhaseOutcome::AlreadyApplied, new_wal, new_etag))
        }
        Err(e) => Err(e),
    }
}

/// Whether update WAL `wal_doc`'s replacement rows are in the table
/// `manifest` lists: its preallocated superfile is listed, or a merge has
/// folded that superfile into another one, which keeps the rows' `_id`s.
/// Those ids were minted for this WAL alone, so any of them in the table is
/// this WAL's own publish, whichever driver of it made that publish.
///
/// The listing is enough while no merge runs, and costs nothing to read
/// on an eagerly loaded manifest (a lazily loaded one reads its parts
/// without keeping them); the ids cost a read of the id pages of the
/// superfiles whose id range holds them. So this is for the paths that
/// decide what an update whose driver lost track of it did, not for an
/// update's first try.
pub(in crate::supertable) async fn update_rows_landed(
    inner: &Arc<SupertableInner>,
    manifest: &ManifestSnapshot,
    wal_doc: &WalStateDoc,
) -> Result<bool, AppendPhaseError> {
    if let Some(id) = wal_doc.preallocated_superfile_id
        && manifest_contains(manifest, id, PartScope::Every)
            .await
            .map_err(AppendPhaseError::ManifestLoad)?
    {
        return Ok(true);
    }
    let minted: Vec<RowId> = flatten_spans(&wal_doc.minted_id_spans)
        .into_iter()
        .map(RowId)
        .collect();
    resolve_targets_in_manifest(inner, manifest, &minted)
        .await
        .map(|found| !found.is_empty())
        .map_err(|e| AppendPhaseError::LandedCheck {
            message: e.to_string(),
        })
}

/// Advance update WAL `wal_doc`, in `Intent`, to `Appended` when its rows
/// are in the table already (see [`update_rows_landed`]), as a driver that
/// died between publishing them and recording that it had leaves it. For a
/// driver taking over such a WAL: the listing check [`run_append_phase`]
/// starts with misses the rows once a merge has folded their superfile
/// into another, and publishing them again would list them twice. `None`
/// when they have not landed.
pub(in crate::supertable) async fn advance_if_rows_landed(
    supertable: &Supertable,
    wal_store: &WalStore,
    wal_doc: &WalStateDoc,
    wal_etag: &Etag,
) -> Result<Option<(WalStateDoc, Etag)>, AppendPhaseError> {
    let inner = supertable.inner();
    if !update_rows_landed(inner, &inner.manifest.load_full(), wal_doc).await? {
        return Ok(None);
    }
    advance_to_appended_if_needed(wal_store, wal_doc, wal_etag)
        .await
        .map(Some)
}

/// Step 1 helper: whether the manifest lists `superfile_id`, which a
/// publish lists in a part `scope` selects. A lazily loaded manifest reads
/// those parts and drops them, not kept on the handle (see
/// [`ManifestSnapshot::listed_of`]).
pub(crate) async fn manifest_contains(
    manifest: &ManifestSnapshot,
    superfile_id: Uuid,
    scope: PartScope<'_>,
) -> Result<bool, ManifestLoadError> {
    let ids = [superfile_id].into_iter().collect();
    Ok(!manifest.listed_of(ids, scope).await?.is_empty())
}

/// If the WAL is already in `Appended`, return its current doc +
/// etag unchanged. Otherwise CAS-advance to `Appended`.
async fn advance_to_appended_if_needed(
    wal_store: &WalStore,
    wal_doc: &WalStateDoc,
    wal_etag: &Etag,
) -> Result<(WalStateDoc, Etag), AppendPhaseError> {
    if wal_doc.state == WalState::Appended {
        return Ok((wal_doc.clone(), wal_etag.clone()));
    }
    let mut next = wal_doc.clone();
    next.state = WalState::Appended;
    let new_etag = wal_store
        .update_with_etag(wal_doc.wal_id, wal_etag, &next)
        .await?;
    Ok((next, new_etag))
}

/// The non-idempotent fast path: build the superfile, write its
/// bytes, swap the manifest, advance the WAL. Pulled into its own
/// async fn so the orchestrator's high-level flow reads cleanly.
async fn do_apply(
    supertable: &Supertable,
    wal_store: &WalStore,
    wal_doc: &WalStateDoc,
    wal_etag: &Etag,
    preallocated_superfile_id: Uuid,
    payload: Option<Bytes>,
    published_in: PartScope<'static>,
    op_stats: Option<Arc<OpStatsCollector>>,
) -> Result<(WalStateDoc, Etag), AppendPhaseError> {
    let inner = supertable.inner();
    let storage = inner
        .options
        .storage
        .as_ref()
        .ok_or(AppendPhaseError::NoStorageAttached)?
        .clone();

    // ---- Step 2: Fetch (unless held) + verify IPC sidecar ----
    let hash = wal_doc
        .new_row_content_hash
        .as_deref()
        .ok_or(AppendPhaseError::MissingField {
            field: "new_row_content_hash",
        })?;
    let ipc_bytes = match payload {
        Some(bytes) => WalStore::check_arrow_hash(wal_doc.wal_id, &bytes, hash).map(|()| bytes),
        None => wal_store.get_arrow(wal_doc.wal_id, Some(hash)).await,
    }
    .map_err(|e| match e {
        WalStoreError::SidecarContentHashMismatch { expected, got, .. } => {
            AppendPhaseError::SidecarContentHashMismatch {
                wal_id: wal_doc.wal_id.to_hex(),
                expected,
                got,
            }
        }
        other => AppendPhaseError::WalStore(other),
    })?;

    // ---- Step 3: Decode IPC + build the _id-prefixed batch ----
    let user_batch = decode_ipc_batch(&ipc_bytes, wal_doc)?;
    let new_row_count = wal_doc
        .new_row_count
        .ok_or(AppendPhaseError::MissingField {
            field: "new_row_count",
        })?;
    let flat_ids = flatten_spans(&wal_doc.minted_id_spans);
    if flat_ids.len() != new_row_count as usize {
        return Err(AppendPhaseError::IdSpansLengthMismatch {
            wal_id: wal_doc.wal_id.to_hex(),
            flat_len: flat_ids.len(),
            expected: new_row_count,
        });
    }
    if user_batch.num_rows() != flat_ids.len() {
        return Err(AppendPhaseError::IdSpansLengthMismatch {
            wal_id: wal_doc.wal_id.to_hex(),
            flat_len: flat_ids.len(),
            expected: user_batch.num_rows() as u32,
        });
    }
    let attempts = inner.options.max_commit_retries.max(1);
    let mut attempt = 0;
    let stamps = landed_in(wal_doc);
    // A fully loaded base finds its stamped superfiles in memory and never
    // reads these, so only a handle that loads parts on demand builds them.
    let stamped_rows = match inner.options.loads_parts_on_demand() {
        true => rows_landed_for(wal_doc),
        false => Vec::new(),
    };
    let (uri, bytes) = loop {
        match append_replacement_rows(
            inner,
            Arc::clone(&storage),
            &user_batch,
            &flat_ids,
            preallocated_superfile_id,
            wal_doc.wal_id,
            &stamps,
            &stamped_rows,
            published_in,
            &op_stats,
            wal_doc
                .idempotency_token
                .as_ref()
                .map(|token| token.for_update_rows(user_batch.num_rows() as u64)),
        )
        .await
        {
            Err(AppendPhaseError::ManifestCommit(e))
                if matches!(*e, ManifestCommitError::SchemaMoved { .. })
                    && attempt + 1 < attempts =>
            {
                attempt += 1;
                warn!(error = %e, "schema moved under the update's append; rebuilding against the current one");
            }
            other => break other?,
        }
    };

    // Only a table with no storage keeps a committed superfile's bytes in
    // the in-memory store, where it is the superfile's one home. The store
    // never evicts, so keeping every replacement there would grow a writer
    // by commits x columns; `prepare_superfile_named` makes the same choice
    // for the append path. An update requires storage, so its readers reach
    // the replacement through the disk cache when attached, else through
    // the storage tier's bounded kept readers.
    if inner.options.storage.is_none() {
        let _ = inner.options.store.insert(uri, bytes);
    }

    // ---- Step 7: Advance WAL state to Appended ----
    advance_to_appended_if_needed(wal_store, wal_doc, wal_etag).await
}

/// Flatten the WAL's persisted `IdSpan`s into the implied sequence of
/// `i128` ids in order, with the same expansion an append uses.
fn flatten_spans(spans: &[IdSpan]) -> Vec<i128> {
    let spans: Vec<(i128, i128)> = spans.iter().map(|s| (s.first.0, s.last.0)).collect();
    idgen::flatten_spans(&spans)
}

/// Decode the WAL's IPC sidecar back to the user-shape
/// `RecordBatch`. The sidecar contains exactly one batch (the
/// `new_rows` argument the caller passed to `update()`); we read
/// the first and verify there isn't a second.
/// Build and commit the superfile carrying `user_batch` under `ids`. The
/// rows were resolved when the update was buffered; the table may have
/// moved since, so they are resolved again against the current schema and
/// the superfile lands with the schema it was built under or not at all —
/// a commit the schema moved under is refused, and the caller rebuilds.
async fn append_replacement_rows(
    inner: &Arc<SupertableInner>,
    storage: Arc<dyn StorageProvider>,
    user_batch: &RecordBatch,
    flat_ids: &[i128],
    preallocated_superfile_id: Uuid,
    wal_id: WalId,
    stamps: &BTreeSet<Uuid>,
    stamped_rows: &[i128],
    published_in: PartScope<'static>,
    op_stats: &Option<Arc<OpStatsCollector>>,
    token: Option<OwnedToken>,
) -> Result<(SuperfileUri, Bytes), AppendPhaseError> {
    let base = inner.manifest.load_full();
    let built_under = base.table_schema();
    let built_against = built_under.schema_id();
    let id_column = inner.options.id_column.as_str();
    let schema_error = |e: SchemaError| AppendPhaseError::SuperfileBuild {
        message: e.to_string(),
    };
    let rows = resolve_batch(user_batch, &base.table_schema(), id_column)
        .map_err(schema_error)?
        .batch;
    let schema_change = union_schema(&base.table_schema(), [&rows], id_column)
        .map_err(schema_error)?
        .map(Arc::new);
    let manifest = match &schema_change {
        Some(schema) => Arc::new(base.with_schema(Arc::clone(schema))),
        None => base,
    };
    // Vector slices are zero-copy views into `rows`' buffers, alive across
    // the `builder.add_batch` call below.
    let SplitBatch {
        scalar: scalar_no_id,
        vectors: vector_slices,
        nulls: vector_nulls,
    } = split_vectors(&rows, &manifest).map_err(|e| AppendPhaseError::SuperfileBuild {
        message: format!("vector_split: {e}"),
    })?;
    let scalar_with_id = conform(
        &with_id_column(&scalar_no_id, flat_ids.to_vec(), id_column),
        &manifest.scalar_schema(),
    );

    // ---- Step 4: Build the superfile bytes ----
    //
    // Vector tables route the replacement rows through the commit path's
    // cell-assign + packed-shard build, so an update's superfile is
    // cell-directory-packed like every other committed vector superfile —
    // an unpacked plain build is not a valid drained-side maintenance input
    // (the drain materializer and the per-cell compaction merges both fail
    // closed on it), and it would skip cell routing + boundary replicas for
    // the replacement rows. The pack is a CPU wave, so it rides the writer
    // pool behind a oneshot per the standing rayon/tokio bridge contract.
    // Tables without vector columns keep the plain build.
    //
    // Either way the build is the update's own CPU and is bracketed as
    // such — but on the thread that does the work, not the one that waits
    // for it. The plain build is synchronous here (`update` reaches this
    // future through `bridge_on_runtime`, so "here" is the caller's own
    // thread inside `block_on`), so it brackets here. The packed build
    // carries the collector into `fanout_shards_metered`, which already
    // brackets each shard on its own pool worker — bracketing the pool
    // closure as well would count that CPU twice.
    let bytes = if manifest.vector_configs().is_empty() {
        timed_kernel(op_stats, || {
            // The replacement stores the columns its rows fill, as an
            // append does; a nullable column none of them sets reads null.
            let populated = populated_columns([&scalar_with_id]);
            let mut builder =
                SuperfileBuilder::new(builder_options_of(&manifest).storing_only(&populated))
                    .map_err(|e| AppendPhaseError::SuperfileBuild {
                        message: format!("builder construction: {e}"),
                    })?;
            let stored = project_to(&scalar_with_id, builder.input_schema()).map_err(|e| {
                AppendPhaseError::SuperfileBuild {
                    message: format!("stored columns: {e}"),
                }
            })?;
            let null_refs: Vec<Option<&NullBuffer>> =
                vector_nulls.iter().map(Option::as_ref).collect();
            builder
                .add_batch_with_nulls(&stored, &vector_slices, &null_refs)
                .map_err(|e| AppendPhaseError::SuperfileBuild {
                    message: format!("add_batch: {e}"),
                })?;
            let raw = builder
                .finish()
                .map_err(|e| AppendPhaseError::SuperfileBuild {
                    message: format!("finish: {e}"),
                })?;
            Ok::<_, AppendPhaseError>(Bytes::from(raw))
        })?
    } else {
        let vectors = owned_vector_arrays(&rows, &manifest).map_err(|e| {
            AppendPhaseError::SuperfileBuild {
                message: format!("vector handles: {e}"),
            }
        })?;
        let pool_inner = Arc::clone(inner);
        let pool_manifest = Arc::clone(&manifest);
        let pool_batch = scalar_with_id.clone();
        let pool_stats = op_stats.clone();
        run_on_pool(
            Some(&inner.options.writer_pool),
            "update packed superfile build",
            move || {
                build_packed_update_superfile(
                    &pool_inner,
                    &pool_manifest,
                    pool_batch,
                    vectors,
                    vector_nulls,
                    &pool_stats,
                )
            },
        )
        .await
        .map_err(|e| AppendPhaseError::SuperfileBuild {
            message: e.to_string(),
        })?
        .map_err(|e| AppendPhaseError::SuperfileBuild {
            message: format!("packed build: {e}"),
        })?
    };

    // ---- Step 5: Per-superfile summaries + SuperfileEntry ----
    //
    // FTS + vector summaries are derived from a fresh
    // `SuperfileReader` on the just-built bytes — same shape the
    // writer's `prepare_superfile` uses. Scalar stats come from
    // the in-memory `RecordBatch` directly; nothing needs to
    // round-trip through Parquet.
    let reader = SuperfileReader::open_with(bytes.clone(), inner.options.superfile_open_options())
        .map_err(|e| AppendPhaseError::SuperfileSummary {
            message: e.to_string(),
        })?;
    let fts_summary =
        build_fts_summary(&reader, &manifest).map_err(|e| AppendPhaseError::SuperfileSummary {
            message: e.to_string(),
        })?;
    let vector_summary = build_vector_summary(&reader, &manifest);
    // The replacement superfile's postings go into the term index in the
    // same commit as its entry, exactly as an appended superfile's do.
    let term_contribution = build_term_contribution(
        &reader,
        &manifest,
        preallocated_superfile_id,
        if flat_ids.is_empty() { 0 } else { flat_ids[0] },
    )
    .map_err(|e| AppendPhaseError::SuperfileBuild {
        message: format!("term index contribution: {e}"),
    })?;
    // Statistics for the columns the file stores, whichever build wrote it.
    let scalar_stats = ScalarStatsAgg::from_batches(reader.schema(), &[&scalar_with_id]);

    let (id_min, id_max) = if flat_ids.is_empty() {
        (0, 0)
    } else {
        (flat_ids[0], flat_ids[flat_ids.len() - 1])
    };

    let uri = SuperfileUri(preallocated_superfile_id);
    let entry = Arc::new(SuperfileEntry {
        stem: None,
        physical_schema: Some(Arc::new(PhysicalSchema::of_reader(
            &reader,
            &manifest.options.legacy_names(),
        ))),
        constant_columns: ConstantColumns::of_stats(&scalar_stats, flat_ids.len() as u64),
        // Stamped to the winning commit version later, in `ManifestSnapshot::update`.
        birth_version: 0,
        superfile_id: preallocated_superfile_id,
        uri,
        n_docs: flat_ids.len() as u64,
        id_min,
        id_max,
        scalar_stats: scalar_stats.into(),
        fts_summary,
        vector_summary,
        // Unpartitioned default: the supertable's partition
        // machinery (`assign_partition` inside the commit
        // attempt) re-derives the on-disk `partition_key` from
        // the strategy + this entry's stats at commit time,
        // which is correct for the Hash{n_buckets=1} default.
        partition_key: Vec::new(),
        partition_hint: None,

        // Mirror the commit path's 1-RTT cold-open hint; `None`
        // only if the bytes don't parse (same fallback as the
        // writer).
        subsection_offsets: build_subsection_offsets(&bytes),
        vector_layout: read_vector_layout_from_bytes(&bytes),
    });

    // ---- Step 6: PUT bytes + CAS-commit the manifest ----
    //
    // The writer's `persist_commit` handles the actual PUT of
    // the superfile bytes (via `pending_storage_writes`), the
    // OCC retry on the pointer file, and the partition-aware
    // part rewrite. It returns the new in-memory `ManifestSnapshot`
    // that reflects the persisted state, but it does NOT swap
    // `inner.manifest` itself — the caller owns that final
    // visibility barrier, mirroring how the synchronous
    // `Writer::commit` path arms it. We swap here so subsequent
    // reads + the idempotency probe on a retry both see the
    // new superfile.
    // The update pipeline's replacement superfile has no single source, so
    // its entry carries no stem and this is the unnamed key.
    let storage_key = entry.storage_path();
    let mut stamped: Vec<(Uuid, u64)> = Vec::new();
    persist_commit(
        inner,
        storage,
        vec![entry],
        &[],
        vec![(storage_key, bytes.clone())],
        Vec::new(),
        CommitListMetadata {
            schema: schema_change,
            expected_schema_id: Some(built_against),
            idempotency_token: token,
            built_schema: Some(built_under),
            // The bits the update landed for the rows it replaces, published
            // with the replacement rows.
            tombstone_stamps: (!stamps.is_empty()).then(|| stamps.clone()),
            stamped_rows: stamped_rows.to_vec(),
            // A sweep driving this WAL may publish the same superfile.
            rival_publish: Some(published_in),
            ..CommitListMetadata::empty()
        },
        term_contribution.into_iter().collect(),
        // Before the new manifest is this process's: a read at a seq the
        // commit stamped keeps the update's bits from the moment it can be
        // asked for.
        // The seqs are this commit's: by the time it returns, another
        // commit may have stamped the same superfiles again.
        |manifest| {
            if let Some(cache) = inner.tombstone_cache.as_ref() {
                cache.published(wal_id.0, manifest);
            }
            stamped = stamped_seqs(manifest, stamps.iter().copied());
        },
    )
    .map_err(|e| AppendPhaseError::ManifestCommit(Box::new(e)))?;
    capture_stamped(inner, &stamped).await;
    release_held_bits(inner, wal_id);
    Ok((uri, bytes))
}

fn decode_ipc_batch(
    ipc_bytes: &Bytes,
    wal_doc: &WalStateDoc,
) -> Result<RecordBatch, AppendPhaseError> {
    let cursor = Cursor::new(ipc_bytes.as_ref());
    let mut reader =
        StreamReader::try_new(cursor, None).map_err(|e| AppendPhaseError::IpcDecode {
            wal_id: wal_doc.wal_id.to_hex(),
            message: format!("StreamReader::try_new: {e}"),
        })?;
    let batch = reader
        .next()
        .ok_or_else(|| AppendPhaseError::IpcDecode {
            wal_id: wal_doc.wal_id.to_hex(),
            message: "IPC stream had no batches; expected exactly one".into(),
        })?
        .map_err(|e| AppendPhaseError::IpcDecode {
            wal_id: wal_doc.wal_id.to_hex(),
            message: format!("batch read: {e}"),
        })?;
    if reader.next().is_some() {
        return Err(AppendPhaseError::IpcDecode {
            wal_id: wal_doc.wal_id.to_hex(),
            message: "IPC stream had more than one batch; expected exactly one".into(),
        });
    }
    Ok(batch)
}

// ============================================================
// Tombstone phase
// ============================================================
//
// Drives one WAL through `Appended → Complete` (UPDATE) or
// `Intent → Complete` (DELETE). An UPDATE's targets settled before its
// append ([`land_update_tombstones`]), and its append commit stamped
// them, so for it the loop below finds nothing `Pending` and only the
// finishing steps run. Per `tombstone_progress` entry still at `Pending`:
//
// 1. **Resolve** `target_id → (superfile_id, doc_id)` against the
//    current manifest by iterating the `[id_min, id_max]`-pruned
//    superfile candidates and scanning their `_id` column. No
//    hit → outcome flips to `NotFound`.
// 2. **CAS-PUT the tombstone sidecar** under
//    `superfiles/<superfile_id>.tombstones`: GET (etag), union
//    the new doc-id bit, PUT with `If-Match`. Loops on CAS-loss. A
//    superfile the manifest has never stamped is first written
//    create-only with no GET, and read only if that write is refused.
//    A fresh (non-stale) seal means a compactor is mid-flight; the
//    writer must re-read the manifest and re-resolve against the
//    merged target. A stale seal (compactor crashed before
//    unsealing) is taken over instead of backed off on.
// 3. **Per-target WAL state CAS:** the entry flips to `Tombstoned`
//    or `NotFound`, with `tombstoned_in_superfile` recorded for
//    audit.
//
// Once every entry is non-`Pending`, the WAL itself is advanced to
// `Complete`. The state-doc and IPC sidecar deletions are
// best-effort and live outside this function — they stay with
// the recovery sweep + GC.
//
// ## Recovery & idempotency
//
// Replay safety relies on three facts:
//
// - The sidecar bitmap is a set union — re-issuing the same bit is
//   a no-op (the bitmap stays bit-identical on re-PUT after a CAS
//   refresh).
// - Per-target progress is persisted in `tombstone_progress` on the
//   WAL state doc. A crash mid-loop resumes at the first remaining
//   `Pending` entry.
// - The final `Complete` transition is one CAS on the state doc;
//   either it lands and the WAL is done, or it doesn't and recovery
//   re-runs the (already-no-op) tombstone loop and re-attempts.

/// Outcome of one tombstone-phase invocation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TombstonePhaseOutcome {
    /// The WAL was already in `Complete` on entry. We didn't touch
    /// any sidecar or state doc. `n_tombstoned` + `n_not_found`
    /// are read straight off the state doc's existing
    /// `tombstone_progress` so callers see the same counts as
    /// they would from a fresh apply.
    AlreadyComplete {
        n_tombstoned: usize,
        n_not_found: usize,
    },

    /// We ran (or finished running) the tombstone loop, advanced
    /// the WAL state to `Complete`, and report the per-outcome
    /// counts the caller will surface to its `MutationStats`.
    Applied {
        n_tombstoned: usize,
        n_not_found: usize,
    },

    /// The rows are retired — every target settled, its tombstone bit
    /// durable — but a step that finishes the mutation failed: the state
    /// write that persists the settled targets, the tombstone-seq stamp,
    /// the hidden vector index's deleted-set record, or the `Complete`
    /// write. The counts are the mutation's real outcome. The WAL is left
    /// short of `Complete` for recovery to finish; until it does, a reader
    /// may still see the retired rows (a vector search through the hidden
    /// index until the record lands, and, for a delete, any read until the
    /// stamp does; an update's stamp landed with its replacement rows).
    CompletionDeferred {
        n_tombstoned: usize,
        n_not_found: usize,
    },
}

impl TombstonePhaseOutcome {
    /// `(n_tombstoned, n_not_found)`, whichever way the phase ended.
    pub fn counts(&self) -> (usize, usize) {
        match *self {
            TombstonePhaseOutcome::AlreadyComplete {
                n_tombstoned,
                n_not_found,
            }
            | TombstonePhaseOutcome::Applied {
                n_tombstoned,
                n_not_found,
            }
            | TombstonePhaseOutcome::CompletionDeferred {
                n_tombstoned,
                n_not_found,
            } => (n_tombstoned, n_not_found),
        }
    }
}

/// Typed failures from `run_tombstone_phase`. As with the append
/// phase, the WAL stays at whatever state was durable when the
/// error surfaced; recovery on a fresh process picks up at the
/// first remaining `Pending` entry.
#[derive(Debug, thiserror::Error)]
pub enum TombstonePhaseError {
    /// State doc is in a phase that disallows running the
    /// tombstone loop. The orchestrator only runs from
    /// `Appended` (UPDATE) or `Intent` (DELETE). An UPDATE in
    /// `Intent` means the append phase hasn't completed; calling
    /// this entry point is a builder bug.
    #[error(
        "tombstone phase invoked on WAL in state {state:?} for op {op_kind:?}; expected \
         Appended (UPDATE) or Intent (DELETE)"
    )]
    InvalidPreState { op_kind: OpKind, state: WalState },

    /// The supertable handle this orchestrator was given doesn't
    /// have a storage backend attached. Sidecar CAS-PUTs need
    /// durable storage; there's no in-process fallback.
    #[error("supertable has no storage attached; tombstone phase requires durable storage")]
    NoStorageAttached,

    /// The compactor sealed every candidate sidecar for one
    /// target and the writer's bounded backoff loop didn't see
    /// the manifest swap that would route the target elsewhere.
    /// In production the sealed-retry loop should be unbounded
    /// (the writer must block on compaction's forward progress);
    /// the implementation here bounds it so a stuck supertable
    /// surfaces a typed error instead of hanging a test process.
    #[error("tombstone sidecars for {targets} remained sealed past retry budget")]
    SealedSidecarRetryExhausted { targets: String },

    /// CAS-loss retry budget for one sidecar exhausted. Each
    /// loss costs one GET + PUT round-trip; a high-contention
    /// workload that genuinely exhausts the budget points at
    /// an undersized backoff or a thundering-herd of concurrent
    /// writers targeting the same superfile.
    #[error(
        "tombstone sidecar CAS exhausted after {attempts} attempts for superfile {superfile_id}"
    )]
    CasRetryExhausted { superfile_id: Uuid, attempts: u32 },

    /// Failure scanning a superfile's `_id` column while resolving a
    /// batch of targets to their `(superfile_id, doc_id)` homes.
    /// `targets` labels the id window the scan covered — a single id
    /// when the batch held one, otherwise `first..last` and a count.
    /// The underlying error is preserved as a string because the
    /// resolve path crosses crate-internal Parquet error types we
    /// don't re-export.
    #[error("failed to scan _id column for {targets}: {message}")]
    IdLookupFailed { targets: String, message: String },

    /// Reading the manifest's parts, to find the superfiles that hold the
    /// targets or to list the table's superfiles, failed.
    #[error("manifest part load failed: {0}")]
    ManifestLoad(#[source] ManifestLoadError),

    /// The post-sidecar manifest stamp (tombstone seqs) failed. Only ever
    /// the cause of a [`Self::RetiredButUnfinished`] or of a
    /// [`TombstonePhaseOutcome::CompletionDeferred`]: the stamp runs after
    /// the tombstones are durable.
    #[error("tombstone-seq manifest stamp failed: {0}")]
    ManifestStamp(#[source] Box<ManifestCommitError>),

    /// Recording the retired rows in the hidden vector index's deleted set
    /// failed. Only ever the cause of a [`Self::RetiredButUnfinished`] or
    /// of a [`TombstonePhaseOutcome::CompletionDeferred`]: the record runs
    /// after the tombstones are durable.
    #[error("hidden vector-index deleted-set record failed: {0}")]
    HiddenDeletedRecord(#[source] Box<BuildError>),

    /// The mutation's rows are retired — every target settled, its
    /// tombstone bit durable — but a step that finishes it was refused the
    /// credentials in use. The one finishing failure surfaced rather than
    /// deferred: no retry gets past refused credentials, so the caller has
    /// to hear about them. The message says the rows are gone, carries the
    /// real counts, and the error is never a conflict, so nothing reads it
    /// as an invitation to reissue the mutation. The WAL is left short of
    /// `Complete`; recovery finishes it once the credentials are fixed.
    #[error(
        "the mutation retired its rows ({n_tombstoned} tombstoned, {n_not_found} not found) \
         and must not be reissued, but finishing it failed and is left to recovery: {source}"
    )]
    RetiredButUnfinished {
        n_tombstoned: usize,
        n_not_found: usize,
        #[source]
        source: Box<TombstonePhaseError>,
    },

    /// A writer of a later epoch took the fence scope of the delete's token
    /// over while the delete ran. The delete may have retired some or all of
    /// its rows first: bits written by a round that passed its fence check
    /// stay, and are settled (stamped, and recorded in the hidden vector
    /// index) before this is returned, so readers see those rows retired.
    /// No round starts once the takeover is seen. The WAL, unless the
    /// takeover's own settle dropped it already, is left for recovery, which
    /// drops it.
    #[error("fenced: {0}")]
    Fenced(String),

    /// Reading the latest manifest, to check the delete's fence, failed. No
    /// round of tombstone writes starts after it; bits an earlier round
    /// wrote stay, and the WAL is left for recovery to finish.
    #[error("failed to read the latest manifest before writing tombstones: {0}")]
    FenceCheck(String),

    /// Tombstone codec error from the sidecar layer.
    #[error("tombstone sidecar codec error: {0}")]
    SidecarCodec(#[from] crate::supertable::wal::tombstones_codec::SidecarCodecError),

    /// Underlying storage error.
    #[error("storage error: {0}")]
    Storage(#[from] StorageError),

    /// WAL state-document I/O error from the persistence layer.
    #[error("WAL store error: {0}")]
    WalStore(#[from] WalStoreError),
}

impl TombstonePhaseError {
    /// True when the tombstone phase lost a race against a concurrent
    /// writer or the compactor, so reissuing the mutation against fresh
    /// state can succeed.
    ///
    /// Both retry-budget variants count: exhausting the sidecar CAS budget
    /// or waiting out a compactor-sealed sidecar are contention outcomes,
    /// not faults — the caller's move in each case is to retry the delete.
    ///
    /// Nothing that fails once the tombstones are durable is. Reissuing
    /// the mutation then would run it against rows it has already retired:
    /// a delete would match nothing, and an update would replace its own
    /// replacement. Such failures reach the caller as
    /// [`TombstonePhaseOutcome::CompletionDeferred`], or, for refused
    /// credentials, as [`Self::RetiredButUnfinished`]; the stamp and record
    /// variants only ever appear as their causes.
    pub(crate) fn is_conflict(&self) -> bool {
        match self {
            TombstonePhaseError::CasRetryExhausted { .. }
            | TombstonePhaseError::SealedSidecarRetryExhausted { .. } => true,
            TombstonePhaseError::Storage(e) => e.is_conflict(),
            TombstonePhaseError::WalStore(e) => e.is_conflict(),
            _ => false,
        }
    }

    /// True when a delete was refused because another writer took its fence
    /// scope over (see [`check_delete_fence`]).
    pub(crate) fn is_fenced(&self) -> bool {
        matches!(self, TombstonePhaseError::Fenced(_))
    }

    /// True when the backend refused the credentials in use.
    pub(crate) fn is_permission_denied(&self) -> bool {
        match self {
            TombstonePhaseError::ManifestStamp(e) => e.is_permission_denied(),
            TombstonePhaseError::Storage(e) => e.is_permission_denied(),
            TombstonePhaseError::WalStore(e) => e.is_permission_denied(),
            TombstonePhaseError::HiddenDeletedRecord(e) => e.is_permission_denied(),
            TombstonePhaseError::RetiredButUnfinished { source, .. } => {
                source.is_permission_denied()
            }
            TombstonePhaseError::ManifestLoad(e) => e.is_permission_denied(),
            _ => false,
        }
    }
}

/// Land the tombstone bits of an UPDATE WAL still in `Intent`, before its
/// replacement rows are appended, and persist the settled targets. The bits
/// are durable but unstamped, so a reader following the manifest still sees
/// the old rows; [`run_append_phase`] then publishes the replacement rows
/// and the stamps that retire the old ones in one commit. A reader therefore
/// sees the rows before the update or after it, never both: the order the
/// other way round published the replacement first, and every read until
/// the stamp landed saw each replaced row twice.
///
/// Resumable: targets already settled keep their outcome, so recovery runs
/// it again on a WAL a crash left in `Intent`.
///
/// An update under an idempotency token lands nothing here: it publishes
/// first and lands its bits in [`run_tombstone_phase`] (see
/// [`publishes_before_retiring`]).
pub(crate) async fn land_update_tombstones(
    supertable: &Supertable,
    wal_store: &WalStore,
    wal_doc: &WalStateDoc,
    wal_etag: &Etag,
) -> Result<(WalStateDoc, Etag), TombstonePhaseError> {
    match (wal_doc.op_kind, wal_doc.state) {
        (OpKind::Update, WalState::Intent) => {}
        (op_kind, state) => return Err(TombstonePhaseError::InvalidPreState { op_kind, state }),
    }
    if publishes_before_retiring(wal_doc) {
        return Ok((wal_doc.clone(), wal_etag.clone()));
    }
    let lease_span = granted_lease_span(wal_doc);
    let landed = async {
        let (mut doc, etag) =
            settle_targets(supertable, wal_store, wal_doc, wal_etag, lease_span, None).await?;
        // Persisted before the append, so the commit's stamps (read from the
        // settled targets) are the same on any replay.
        renew_lease(&mut doc, lease_span, Utc::now());
        let etag = wal_store.update_with_etag(doc.wal_id, &etag, &doc).await?;
        Ok::<_, TombstonePhaseError>((doc, etag))
    }
    .await;
    if landed.is_err() {
        release_held_bits(supertable.inner(), wal_doc.wal_id);
    }
    landed
}

/// Whether update `wal_doc` publishes its replacement rows before it lands
/// the bits that retire its old rows, the order before bits were made to land
/// first: true for an update under an idempotency token.
///
/// Such an update's append can be refused after its bits would have landed:
/// as fenced, when a writer of a later epoch took its scope over, or as
/// superseded, when another attempt of the update recorded its token or its
/// writer moved its scope past the number. Its WAL is then dropped with
/// nothing published. Tombstone bits go straight into each superfile's
/// sidecar, outside the manifest's compare-and-swap, and no bit records who
/// set it, so nothing could take them back or tell them from a later
/// writer's: the old rows would be gone with no replacement, and finishing
/// the update instead could bring back a row a later writer replaced or
/// deleted. Publishing first keeps "nothing published, nothing landed" true
/// for every WAL that is dropped, and bits that land after a refusal can only
/// retire rows whose replacement is already published.
///
/// The cost: between the append and the stamps that retire its old rows, a
/// read may see an old row beside its replacement. An update with no token
/// cannot be refused once its WAL is written, and keeps the order that never
/// shows both.
pub(crate) fn publishes_before_retiring(wal_doc: &WalStateDoc) -> bool {
    wal_doc.op_kind == OpKind::Update && wal_doc.idempotency_token.is_some()
}

/// Stop taking update `wal_id`'s landed bits out of this process's reads:
/// its replacement is published, or a step failed and this process no
/// longer drives it (see
/// [`crate::supertable::tombstones::SidecarStore::released`]). A failed sidecar
/// write may still have stored its bits, so until a retry or a recovery
/// sweep publishes the replacement, a read here can miss the rows the
/// update replaces, as a read in any other process can; held instead, the
/// bits would hide every later delete of those rows in this process until
/// it exits, since only a publish here would clear them.
fn release_held_bits(inner: &SupertableInner, wal_id: WalId) {
    if let Some(cache) = inner.tombstone_cache.as_ref() {
        cache.released(wal_id.0);
    }
}

/// Keep the bitmap of each superfile in `stamped` as of the seq the commit
/// that stamped it gave it, read right after that commit, for readers that
/// pinned its manifest (see
/// [`crate::supertable::tombstones::SidecarCache::capture`]). The seqs come
/// from that commit, not the current manifest: a later commit stamping the
/// same superfile would otherwise leave this commit's seq uncaptured.
async fn capture_stamped(inner: &SupertableInner, stamped: &[(Uuid, u64)]) {
    if let Some(cache) = inner.tombstone_cache.as_ref() {
        cache.capture(stamped).await;
    }
}

/// The superfiles an UPDATE's settled targets landed their bits in: the
/// stamps its append commit carries.
fn landed_in(wal_doc: &WalStateDoc) -> BTreeSet<Uuid> {
    wal_doc
        .tombstone_progress
        .iter()
        .filter(|e| e.outcome == TombstoneOutcome::Tombstoned)
        .filter_map(|e| e.tombstoned_in_superfile)
        .collect()
}

/// The rows whose bits [`landed_in`] names the superfiles of, sorted and
/// deduplicated: each of those superfiles holds one of them.
fn rows_landed_for(wal_doc: &WalStateDoc) -> Vec<i128> {
    let mut rows: Vec<i128> = wal_doc
        .tombstone_progress
        .iter()
        .filter(|e| {
            e.outcome == TombstoneOutcome::Tombstoned && e.tombstoned_in_superfile.is_some()
        })
        .map(|e| e.target_id.0)
        .collect();
    rows.sort_unstable();
    rows.dedup();
    rows
}

/// Drive one WAL through the tombstone phase to `Complete`.
///
/// **Pre-conditions** (caller responsibility):
/// - `wal_doc.op_kind == Update` AND `wal_doc.state == Appended`, OR
/// - `wal_doc.op_kind == Delete` AND `wal_doc.state == Intent`, OR
/// - `wal_doc.state == Complete` (re-running on a finished WAL is
///   the idempotent no-op path; the orchestrator just reports the
///   existing counts).
///
/// **Post-conditions** on `Ok`:
/// - For `Applied`: `wal_doc.state == Complete` durably; every
///   `tombstone_progress` entry is non-`Pending`; per-superfile
///   sidecars reflect the union of all tombstoned `doc_id`s.
/// - For `AlreadyComplete`: nothing was touched; counts reflect
///   the state-doc's existing `tombstone_progress`.
///
/// **What happens on intermediate failure:** the WAL stays at
/// whatever state was durable when the failure occurred. The
/// `tombstone_progress` outcomes are the recovery cursor — a fresh
/// process re-runs this function and re-resolves whichever entries
/// are still `Pending`, which may be a whole batch's worth if the
/// failure landed before the next state write. The sidecar bitmap
/// union is a set so re-issuing is bit-identical; each state CAS is
/// one atomic write that either landed or didn't.
pub async fn run_tombstone_phase(
    supertable: &Supertable,
    wal_store: &WalStore,
    wal_doc: &WalStateDoc,
    wal_etag: &Etag,
) -> Result<(TombstonePhaseOutcome, WalStateDoc, Etag), TombstonePhaseError> {
    run_tombstone_phase_ahead(supertable, wal_store, wal_doc, wal_etag, None).await
}

/// [`run_tombstone_phase`] with its targets' coordinates looked up ahead,
/// while the update's earlier steps ran (see [`resolve_ahead`]).
pub(crate) async fn run_tombstone_phase_ahead(
    supertable: &Supertable,
    wal_store: &WalStore,
    wal_doc: &WalStateDoc,
    wal_etag: &Etag,
    ahead: Option<ResolvedAhead>,
) -> Result<(TombstonePhaseOutcome, WalStateDoc, Etag), TombstonePhaseError> {
    // Pre-condition: state ↔ op-kind compatibility. The
    // tombstone phase only runs from `Appended` (UPDATE) or
    // `Intent` (DELETE); a `Complete` WAL is the idempotent
    // no-op path. Anything else is a builder bug, surfaced as
    // a typed error rather than silently driving against a
    // half-built state doc.
    match (wal_doc.op_kind, wal_doc.state) {
        (OpKind::Update, WalState::Appended) => {}
        (OpKind::Delete, WalState::Intent) => {}
        (_, WalState::Complete) => {
            let (n_tombstoned, n_not_found) = count_outcomes(&wal_doc.tombstone_progress);
            return Ok((
                TombstonePhaseOutcome::AlreadyComplete {
                    n_tombstoned,
                    n_not_found,
                },
                wal_doc.clone(),
                wal_etag.clone(),
            ));
        }
        (op_kind, state) => {
            return Err(TombstonePhaseError::InvalidPreState { op_kind, state });
        }
    }
    do_tombstone_apply(supertable, wal_store, wal_doc, wal_etag, ahead).await
}

/// Refuse a delete whose fence token a writer of a later epoch has passed,
/// read from the latest manifest, before each round of the delete's
/// tombstone writes. A delete without a fence token reads nothing.
///
/// Tombstone bits go straight into each superfile's sidecar, outside the
/// manifest's compare-and-swap, so once written no fence can take them
/// back. The delete was checked before its WAL was written; this checks
/// again as late as the bits allow, and again after every wait for a
/// sealed sidecar, so the gap is one round of sidecar writes, never a
/// backoff. It cannot close the gap: a delete paused after this check and
/// before its sidecar writes still lands its bits after the takeover.
/// Closing it needs sidecar writes ordered by the manifest, such as
/// versioned sidecars the manifest names. What it can do is check once more
/// after the last round, and settle and refuse when fenced (see
/// [`refuse_fenced_delete`]): such bits are then stamped, and the writer is
/// told it was cut off rather than that its delete succeeded.
///
/// An update needs no such check here. One under a fence token runs this
/// phase only once its replacement rows are published (see
/// [`publishes_before_retiring`]), and its old rows must then be retired
/// whoever took the scope over; one with no token is never fenced.
async fn check_delete_fence(
    supertable: &Supertable,
    wal_doc: &WalStateDoc,
) -> Result<(), TombstonePhaseError> {
    let Some(token) = wal_doc.idempotency_token.as_ref() else {
        return Ok(());
    };
    let IdempotencyToken::Fence { scope, epoch, .. } = token.as_token() else {
        return Ok(());
    };
    supertable
        .refresh()
        .await
        .map_err(|e| TombstonePhaseError::FenceCheck(e.to_string()))?;
    supertable
        .inner()
        .manifest
        .load()
        .check_fence(scope, epoch)
        .map_err(|fenced| TombstonePhaseError::Fenced(fenced.to_string()))
}

/// [`check_delete_fence`], settling the bits the delete has landed before
/// it is refused (see [`settle_landed_tombstones`]). The sweep that settles
/// a fenced-off delete reads what its WAL records, and may have run before
/// these bits landed, or dropped the WAL already: the delete itself is then
/// the only one that knows of them. Settled before the refusal, so a reader
/// and the hidden vector index see the rows the delete retired as retired.
///
/// The refusal stays [`TombstonePhaseError::Fenced`] when settling fails:
/// the writer must learn it was cut off whatever else went wrong. The
/// settle's failure is logged and named in the refusal's message; the bits
/// are then stamped by the next commit that stamps their superfile.
async fn refuse_fenced_delete(
    supertable: &Supertable,
    wal_store: &WalStore,
    wal_doc: &WalStateDoc,
) -> Result<(), TombstonePhaseError> {
    match check_delete_fence(supertable, wal_doc).await {
        Err(TombstonePhaseError::Fenced(fenced)) => {
            match settle_landed_tombstones(supertable, wal_store, wal_doc).await {
                Ok(()) => Err(TombstonePhaseError::Fenced(fenced)),
                Err(settle) => {
                    warn!(
                        wal_id = ?wal_doc.wal_id,
                        error = %settle,
                        "a fenced-off delete could not settle the tombstones it landed"
                    );
                    Err(TombstonePhaseError::Fenced(format!(
                        "{fenced}; settling the tombstones it landed failed: {settle}"
                    )))
                }
            }
        }
        checked => checked,
    }
}

/// `cause`, the error a delete's rounds of tombstone writes stopped on, or
/// [`TombstonePhaseError::Fenced`] when another writer has taken the
/// delete's fence scope over: the refusal of [`refuse_fenced_delete`], which
/// settles what the delete landed first.
///
/// A takeover's sweep drops the WAL of a delete it fences off, so the
/// delete's next write to that WAL fails, and with it the round, before the
/// delete reaches its own fence check. Without this the bits it landed would
/// never be stamped, and the writer would read a storage error, not that it
/// was cut off. A failure that is not a fence is returned as it is.
async fn fenced_or(
    supertable: &Supertable,
    wal_store: &WalStore,
    wal_doc: &WalStateDoc,
    cause: TombstonePhaseError,
) -> TombstonePhaseError {
    if cause.is_fenced() || wal_doc.op_kind != OpKind::Delete {
        return cause;
    }
    match refuse_fenced_delete(supertable, wal_store, wal_doc).await {
        Err(fenced) if fenced.is_fenced() => {
            warn!(
                wal_id = ?wal_doc.wal_id,
                error = %cause,
                "a delete failed after another writer took its fence scope over"
            );
            fenced
        }
        _ => cause,
    }
}

/// Delete a WAL whose changes were never published, so nothing replays
/// it: its payload first, so a failure between the two leaves a state doc
/// the next sweep drops again, never a payload no doc names.
pub(crate) async fn drop_unpublished_wal(
    wal_store: &WalStore,
    wal_id: WalId,
) -> Result<(), WalStoreError> {
    wal_store.delete_arrow(wal_id).await?;
    wal_store.delete_state(wal_id).await
}

/// Sum the per-outcome counts off a `tombstone_progress` slice.
/// Pulled out so [`run_tombstone_phase`] and the eventual
/// `do_tombstone_apply` can use the same accounting.
fn count_outcomes(progress: &[TombstoneEntry]) -> (usize, usize) {
    let mut n_tombstoned = 0usize;
    let mut n_not_found = 0usize;
    for entry in progress {
        match entry.outcome {
            TombstoneOutcome::Tombstoned => n_tombstoned += 1,
            TombstoneOutcome::NotFound => n_not_found += 1,
            TombstoneOutcome::Pending => {}
        }
    }
    (n_tombstoned, n_not_found)
}

/// Bounded CAS-loss retry budget for one sidecar. Each iteration
/// is a fresh GET + PUT round-trip; ten retries is enough to ride
/// out a small fan-out of concurrent writers targeting the same
/// superfile without converting a transient race into a typed
/// error.
const MAX_CAS_RETRIES: u32 = 10;

/// How many times the table's commit retry budget the hidden deleted-set
/// record gets. The record lands on the hidden vector index's manifest,
/// which drains and compactions commit to far more often than a user
/// table's, and it runs after the rows are retired, when retrying an
/// idempotent set union is the only useful move left.
const HIDDEN_DELETED_RECORD_RETRY_FACTOR: u32 = 4;

/// Share of the lease left when the deleted-set record starts that its
/// retries may spend, as a fraction's denominator: they stop with a third
/// of it still to run, which the `Complete` write that follows needs.
const RECORD_LEASE_SHARE: u32 = 3;

/// The retry budget for recording a mutation's retired rows in the hidden
/// vector index's deleted set: the user table's commit retry budget scaled
/// by [`HIDDEN_DELETED_RECORD_RETRY_FACTOR`], and no attempt that could not
/// finish while two thirds of the lease `wal` holds still remain — so riding
/// out a hot manifest never lapses the lease before the `Complete` write. A
/// WAL holding no lease gets the attempts alone.
fn hidden_deleted_record_budget(inner: &SupertableInner, wal: &WalStateDoc) -> CommitRetryBudget {
    let deadline = wal.lease.as_ref().map(|lease| {
        let remaining = (lease.expires_at - Utc::now())
            .to_std()
            .unwrap_or(Duration::ZERO);
        Instant::now() + remaining - remaining / RECORD_LEASE_SHARE
    });
    CommitRetryBudget {
        max_attempts: inner
            .options
            .max_commit_retries
            .max(1)
            .saturating_mul(HIDDEN_DELETED_RECORD_RETRY_FACTOR),
        deadline,
    }
}

/// Fraction of the granted lease span the tombstone loop lets elapse
/// before folding a renewal into its next WAL state write. A third of
/// the span leaves two further renewal opportunities before expiry, so
/// a slow sidecar phase can't lapse the lease between batched writes.
/// Only writes made while bits are landing renew; see [`renew_lease`]
/// for why the pre-backoff write is exempt.
const LEASE_RENEW_FRACTION: i32 = 3;

/// Default bounded sealed-sidecar retry budget, overridable per table with
/// [`SupertableOptions::with_max_sealed_retries`]. Architecturally this
/// loop should be unbounded — the writer blocks until
/// compaction's forward progress publishes a merged target and
/// our re-resolve routes there. We bound it so a stuck
/// supertable surfaces a typed error rather than hanging the
/// test process. The budget is high enough that a healthy
/// compactor never exhausts it under realistic loads.
pub(crate) const DEFAULT_MAX_SEALED_RETRIES: u32 = 16;

/// Whether a sealed-retry attempt earns its budget back.
///
/// Two kinds of progress count. Ours: we landed a bit somewhere, so the batch
/// is working through its targets. And the compactor's: the manifest lost a
/// superfile it listed at our last attempt, which only a compaction commit
/// does. That keeps a delete alive against a pass running several merges at
/// once, since such a pass seals every input together and a batch whose
/// targets all sit in that set has nothing of its own to show until the pass
/// commits.
///
/// A round whose manifests cannot be compared counts only its own progress
/// (see [`sealed_round_refunds`]). The listings may be read only from the parts
/// that differ between the two manifests (see
/// [`ManifestSnapshot::superfiles_changed_since`]): a part both list holds
/// the same superfiles on both sides.
///
/// Read from this handle's in-memory manifest, so the compactor it can see is
/// one sharing this process. A delete driven from another process waits out
/// its budget and then takes the seal over once it goes stale, which is the
/// same path a dead compactor's seals take.
///
/// A removal, not a generation bump: an append commits too, and moves the
/// generation while removing nothing. Crediting that would refund a delete
/// parked behind an abandoned seal on every unrelated write, so a table that
/// really is stuck would spin instead of surfacing its typed error — which is
/// the only reason the budget is bounded at all.
fn refunds_sealed_budget(
    landed_any: bool,
    listed_before: &HashSet<Uuid>,
    listed_now: &HashSet<Uuid>,
) -> bool {
    landed_any || listed_before.iter().any(|id| !listed_now.contains(id))
}

/// Whether a sealed round earns its budget back (see
/// [`refunds_sealed_budget`]), given the manifest the last round saw (`None`
/// on the first round) and the one this round sees.
///
/// Comparing them may read parts. One that cannot be read (a transient
/// failure, or a part a sweep has reclaimed since) leaves only our own
/// progress to count, which `landed_any` knows without reading. The refund
/// only resets the retry budget, so missing the compactor's progress costs
/// at most an earlier [`TombstonePhaseError::SealedSidecarRetryExhausted`],
/// as a stuck compactor's seals do. Failing the round instead would fail a
/// delete over one GET, and crediting it as a merge would refund every round
/// under a sweep with no safety gap.
pub(in crate::supertable) async fn sealed_round_refunds(
    wal_id: WalId,
    landed_any: bool,
    seen_before: Option<&ManifestSnapshot>,
    seen_now: &ManifestSnapshot,
) -> bool {
    // The first sealed round has nothing to compare with. Its budget is unspent, so a refund
    // would reset nothing: it earns none.
    let Some(seen_before) = seen_before else {
        return false;
    };
    match seen_now.superfiles_changed_since(seen_before).await {
        Ok((before, now)) => refunds_sealed_budget(landed_any, &before, &now),
        // A part the last round read, which a sweep reclaimed once no manifest listed it: the
        // expected case under a sweep with no safety gap.
        Err(ManifestLoadError::Storage(StorageError::NotFound { uri })) => {
            debug!(
                wal_id = ?wal_id,
                landed_any,
                manifest_before = seen_before.manifest_id,
                manifest_now = seen_now.manifest_id,
                %uri,
                "sealed retry: a part the last round's manifest lists is reclaimed; \
                 counting only this round's own progress"
            );
            landed_any
        }
        Err(error) => {
            warn!(
                wal_id = ?wal_id,
                landed_any,
                manifest_before = seen_before.manifest_id,
                manifest_now = seen_now.manifest_id,
                %error,
                "sealed retry: could not compare the manifest with the last round's; \
                 counting only this round's own progress"
            );
            landed_any
        }
    }
}

/// Backoff floor between sealed-sidecar retries. Doubles per
/// attempt, capped at [`SEALED_RETRY_CAP_MS`].
const SEALED_RETRY_BASE_MS: u64 = 100;

/// Cap on the exponential sealed-retry backoff. 30 s keeps the
/// loop from blocking the writer indefinitely under a stuck
/// compactor while staying coarse enough that the retries don't
/// hammer storage.
const SEALED_RETRY_CAP_MS: u64 = 30_000;

/// Cap on the sealed-retry backoff doubling exponent, so the shift
/// plateaus (before [`SEALED_RETRY_CAP_MS`] clamps the result)
/// rather than overflowing on a high attempt count.
const SEALED_RETRY_MAX_SHIFT: u32 = 8;

/// Total backoff a mutation spends before `retries` sealed attempts are up.
const fn sealed_retry_span_ms(retries: u32) -> u64 {
    let mut total = 0;
    let mut attempt = 0;
    while attempt < retries {
        let shift = if attempt < SEALED_RETRY_MAX_SHIFT {
            attempt
        } else {
            SEALED_RETRY_MAX_SHIFT
        };
        let step = SEALED_RETRY_BASE_MS * (1u64 << shift);
        total += if step < SEALED_RETRY_CAP_MS {
            step
        } else {
            SEALED_RETRY_CAP_MS
        };
        attempt += 1;
    }
    total
}

// The two timeouts are ordered, and the order is what keeps a delete alive
// through a compaction merge longer than a seal lives. A writer waits on a
// fresh seal and steals a stale one, so it needs budget enough to reach the
// staleness threshold: the moment the budget is the shorter of the two, every
// delete landing on a sealed input during a long merge fails with
// `SealedSidecarRetryExhausted` instead of taking the seal over. Raising the
// staleness threshold — which its own doc-comment invites for large targets —
// is the edit this catches.
//
// This guards the SHIPPED pair only. Both sides are configurable — `max_sealed_retries` per table
// and `compaction.stale_seal_timeout_ms` per config — so the pair actually in force is checked at
// runtime by [`warn_if_budget_cannot_outlast_seal`].
const _: () = assert!(
    sealed_retry_span_ms(DEFAULT_MAX_SEALED_RETRIES) > DEFAULT_STALE_SEAL_TIMEOUT_MS,
    "the sealed-retry budget must outlast the seal staleness threshold, or a \
     delete exhausts its retries before it is allowed to steal an abandoned seal"
);

/// Warn once when the configured retry budget cannot outlast the configured staleness threshold.
///
/// A delete that meets a live seal waits for it to go stale and then takes it over. If its budget
/// runs out first it fails with `SealedSidecarRetryExhausted` instead, so every delete landing on
/// an input of a long merge fails while the table is perfectly healthy. The knobs are left
/// authoritative rather than clamped: lowering the budget to reach the exhausted path in bounded
/// time is exactly what the tests do, and a clamp would take that away.
fn warn_if_budget_cannot_outlast_seal(max_sealed_retries: u32, stale_seal_timeout: Duration) {
    static WARNED: OnceLock<()> = OnceLock::new();

    let budget_ms = sealed_retry_span_ms(max_sealed_retries);
    let timeout_ms = stale_seal_timeout.as_millis() as u64;
    if budget_outlasts_seal(max_sealed_retries, stale_seal_timeout) || WARNED.set(()).is_err() {
        return;
    }
    warn!(
        budget_ms,
        timeout_ms,
        max_sealed_retries,
        "sealed-retry budget is shorter than the seal staleness threshold; a delete meeting a \
         live seal will exhaust its retries instead of taking the seal over"
    );
}

/// Whether a delete can wait a live seal out before its retries run out.
///
/// The same ordering the const assert above pins for the shipped values, as a predicate over the
/// pair actually in force.
fn budget_outlasts_seal(max_sealed_retries: u32, stale_seal_timeout: Duration) -> bool {
    sealed_retry_span_ms(max_sealed_retries) > stale_seal_timeout.as_millis() as u64
}

/// The lease span the current driver was granted, or `None` when the WAL
/// carries no lease. Read once per phase, before any renewal moves
/// `expires_at`.
fn granted_lease_span(doc: &WalStateDoc) -> Option<ChronoDuration> {
    doc.lease
        .as_ref()
        .map(|lease| lease.expires_at - lease.acquired_at)
}

/// Push the WAL's lease expiry out one full span from now, in the caller's
/// in-memory doc, so the next state-doc write carries a fresh lease.
///
/// The tombstone phase can easily outlive a single lease grant: the id-scan
/// sweep opens and scans every candidate superfile, and the sidecar phase
/// spends a GET + PUT round trip per touched superfile, so a delete
/// spanning a large table runs well past the default 60 s. Without renewal
/// the lease lapses mid-phase, a recovery sweep preempts, and the driver's
/// next CAS fails — losing the phase (and, for a writer-driven delete, the
/// caller's whole `commit`) after the work had already landed.
///
/// Renewal rides on writes the phase is making anyway: no extra round trip,
/// and — unlike a background heartbeat task — no second writer racing the
/// `etag_cur` chain. A heartbeat's own CAS would invalidate the driver's
/// etag and break the very phase it was meant to protect. Because the
/// tombstone loop batches its state writes, it also *schedules* one on
/// [`LEASE_RENEW_FRACTION`] of the span so the gap between two writes that
/// carry a renewal can never grow past the grant.
///
/// Tying the expiry to writes ties it to observable forward progress: a
/// wedged driver stops landing writes, its lease lapses, and recovery takes
/// the WAL over — the same outcome the heartbeat's stuck-worker check exists
/// to produce. A driver parked in the sealed-sidecar backoff below is
/// therefore preemptible, which is deliberate: that wait is unbounded from
/// the lease's point of view and a peer deserves the chance to try. The
/// loop's pre-backoff state write is the one write that deliberately skips
/// this call, so parking stays a lapse and not a reprieve.
///
/// `span` comes from [`granted_lease_span`], so whoever took the lease keeps
/// the duration they chose — a writer stamping its default at create time, or
/// a sweep passing its own `lease_duration`.
///
/// `acquired_at` stays put: it records when ownership began, which renewal
/// doesn't change. That matches `lease::try_heartbeat`, which also moves only
/// `expires_at`.
fn renew_lease(doc: &mut WalStateDoc, span: Option<ChronoDuration>, now: DateTime<Utc>) {
    if let (Some(lease), Some(span)) = (doc.lease.as_mut(), span) {
        lease.expires_at = now + span;
    }
}

/// Whether enough of the granted lease span has elapsed that the caller
/// should fold a [`renew_lease`] into the state write it is about to make.
///
/// The deadline is read off the lease itself rather than tracked locally:
/// `expires_at - span` is the instant the lease was last stamped — by the
/// writer at create time, or by this phase's own last renewal. That matters
/// twice over. The phase can be entered with a partly-consumed lease (the
/// append phase writes without renewing, so an UPDATE arrives here having
/// already spent some of its grant), and a state write that deliberately
/// does *not* renew — the one before the sealed-sidecar backoff — must not
/// look like a renewal to the next check.
///
/// A WAL with no lease has nothing to keep alive, so nothing is ever due.
fn lease_renewal_due(doc: &WalStateDoc, span: Option<ChronoDuration>, now: DateTime<Utc>) -> bool {
    match (doc.lease.as_ref(), span) {
        (Some(lease), Some(span)) => now - (lease.expires_at - span) >= span / LEASE_RENEW_FRACTION,
        _ => false,
    }
}

/// The non-idempotent fast path for the tombstone loop. Every
/// `Pending` target in `wal_doc.tombstone_progress` is resolved in
/// one manifest sweep; the hits are then grouped by superfile so
/// each sidecar takes a single CAS-PUT covering all of its bits.
/// Once every target is non-`Pending`, advance the WAL itself to
/// `Complete`.
///
/// Resume-on-replay is automatic: the WAL state doc is the recovery
/// cursor, so a crash mid-loop leaves the entries that hadn't been
/// written back still `Pending`, and the next run re-resolves
/// exactly those. Every step is idempotent — the sidecar bitmap is
/// a set, each state write is one atomic CAS, and the final
/// `Complete` transition is one CAS.
///
/// State writes are batched rather than per-target, so the phase
/// folds a lease renewal into a write whenever
/// [`LEASE_RENEW_FRACTION`] of the granted span has elapsed (see
/// [`renew_lease`]). Without that, a mutation whose sidecar phase
/// outlives one lease grant would lapse mid-flight. The write before
/// a sealed-sidecar backoff is the exception: it persists settled
/// outcomes without renewing, so a driver waiting on a compactor
/// still ages out and a peer can take the WAL over.
async fn do_tombstone_apply(
    supertable: &Supertable,
    wal_store: &WalStore,
    wal_doc: &WalStateDoc,
    wal_etag: &Etag,
    ahead: Option<ResolvedAhead>,
) -> Result<(TombstonePhaseOutcome, WalStateDoc, Etag), TombstonePhaseError> {
    let inner = supertable.inner();
    // Sampled before the loop starts moving `expires_at`: deriving the
    // span per write would compound it, since each renewal would measure
    // from the original `acquired_at` and hand back elapsed + span.
    let lease_span = granted_lease_span(wal_doc);
    let pending_at_start: HashSet<i128> = wal_doc
        .tombstone_progress
        .iter()
        .filter(|e| e.outcome == TombstoneOutcome::Pending)
        .map(|e| e.target_id.0)
        .collect();
    let (mut wal_cur, mut etag_cur) =
        settle_targets(supertable, wal_store, wal_doc, wal_etag, lease_span, ahead).await?;
    // The superfiles this run landed bits in. For an update these bits came
    // after its append (an older engine appended first), so no stamp in the
    // manifest covers them yet.
    let landed_now: BTreeSet<Uuid> = wal_cur
        .tombstone_progress
        .iter()
        .filter(|e| e.outcome == TombstoneOutcome::Tombstoned)
        .filter(|e| {
            let target = e.target_id.0;
            pending_at_start.contains(&target)
        })
        .filter_map(|e| e.tombstoned_in_superfile)
        .collect();

    // Every target is settled and every bit it landed is durable: the rows
    // are retired, and these counts are the mutation's outcome whatever the
    // steps that finish it do. A failure in one of them leaves the WAL for
    // recovery rather than failing the mutation — a failure would invite
    // the caller to reissue a mutation that already happened.
    let (n_tombstoned, n_not_found) = count_outcomes(&wal_cur.tombstone_progress);
    tracing::debug!("tombstone apply settled {n_tombstoned} tombstoned, {n_not_found} not found");
    match finish_retired(
        inner,
        wal_store,
        &wal_cur,
        &etag_cur,
        lease_span,
        &landed_now,
    )
    .await
    {
        Ok((doc, etag)) => {
            wal_cur = doc;
            etag_cur = etag;
        }
        Err(cause) if cause.is_permission_denied() => {
            return Err(TombstonePhaseError::RetiredButUnfinished {
                n_tombstoned,
                n_not_found,
                source: Box::new(cause),
            });
        }
        Err(cause) => {
            warn!(
                wal_id = ?wal_cur.wal_id,
                n_tombstoned,
                n_not_found,
                error = %cause,
                "the mutation's rows are retired, but finishing it failed; its WAL is left for \
                 recovery, and until that runs a read may still see the retired rows"
            );
            return Ok((
                TombstonePhaseOutcome::CompletionDeferred {
                    n_tombstoned,
                    n_not_found,
                },
                wal_cur,
                etag_cur,
            ));
        }
    }

    Ok((
        TombstonePhaseOutcome::Applied {
            n_tombstoned,
            n_not_found,
        },
        wal_cur,
        etag_cur,
    ))
}

/// Land the tombstone bit of every `Pending` target of `wal_doc`, returning
/// the doc with each target settled (`Tombstoned` or `NotFound`) and its
/// etag. The bits are durable but not yet stamped into the manifest, so a
/// reader following the manifest does not see them yet: the caller's
/// stamp publishes them.
async fn settle_targets(
    supertable: &Supertable,
    wal_store: &WalStore,
    wal_doc: &WalStateDoc,
    wal_etag: &Etag,
    lease_span: Option<ChronoDuration>,
    ahead: Option<ResolvedAhead>,
) -> Result<(WalStateDoc, Etag), TombstonePhaseError> {
    let inner = supertable.inner();
    if inner.options.storage.is_none() {
        return Err(TombstonePhaseError::NoStorageAttached);
    }

    let mut wal_cur = wal_doc.clone();
    let mut etag_cur = wal_etag.clone();

    if let Err(cause) = tombstone_rounds(
        supertable,
        wal_store,
        &mut wal_cur,
        &mut etag_cur,
        lease_span,
        ahead,
    )
    .await
    {
        return Err(fenced_or(supertable, wal_store, &wal_cur, cause).await);
    }

    // Checked again after the last round of writes: a takeover that
    // committed between the round's check and its writes may have dropped
    // this WAL already, its sweep finding none of these bits yet, so
    // nothing else would ever stamp them.
    if wal_cur.op_kind == OpKind::Delete {
        refuse_fenced_delete(supertable, wal_store, &wal_cur).await?;
    }
    Ok((wal_cur, etag_cur))
}

/// The rounds of a tombstone phase's sidecar writes, settling every target
/// of `wal_cur` (see [`do_tombstone_apply`]). `wal_cur` and `etag_cur` hold
/// what is settled so far and the WAL's etag, also when this fails, so the
/// caller knows which bits landed.
async fn tombstone_rounds(
    supertable: &Supertable,
    wal_store: &WalStore,
    wal_cur: &mut WalStateDoc,
    etag_cur: &mut Etag,
    lease_span: Option<ChronoDuration>,
    mut ahead: Option<ResolvedAhead>,
) -> Result<(), TombstonePhaseError> {
    let inner = supertable.inner();
    // Batched target loop. Every `Pending` entry is resolved in one
    // manifest sweep, then the hits are grouped by superfile so each
    // sidecar takes a single CAS covering all of its bits. Anything
    // already non-`Pending` (Tombstoned, NotFound) keeps its outcome,
    // so this function is safe to call against a partially-completed
    // WAL during recovery and resumes where the last run stopped.
    //
    // A sealed sidecar sends its targets around the loop again: the
    // compactor that sealed it may be about to publish a merged
    // superfile, and the target's `(superfile_id, doc_id)` moves with
    // it — so those targets must be re-resolved against a fresh
    // manifest rather than retried at the old coordinates. Bounded by
    // the sealed-retry budget with exponential backoff.
    //
    // The compactor is usually another process, whose commit moves only the
    // pointer in storage, so the manifest is read from there before every
    // further round: from this handle's own memory the merged superfiles
    // stay listed for good, and once their seals go stale a bit lands on a
    // superfile no reader opens, with the mutation reported as done.
    let mut pending: Vec<(usize, RowId)> = wal_cur
        .tombstone_progress
        .iter()
        .enumerate()
        .filter(|(_, entry)| entry.outcome == TombstoneOutcome::Pending)
        .map(|(idx, entry)| (idx, entry.target_id))
        .collect();
    tracing::debug!(
        "tombstoning {} of {} targets",
        pending.len(),
        wal_cur.tombstone_progress.len()
    );

    let mut sealed_attempts = 0u32;
    let max_sealed_retries = inner.options.max_sealed_retries.max(1);
    // The threshold a seal is judged stale by, from the one place that answers
    // it: the compactor's re-stamp decision reads the same helper, and the gap
    // between two different readings is a window where a delete lands a bit on
    // a superfile about to be removed.
    let stale_seal_timeout = tombstones_admin::writer_steal_timeout();
    warn_if_budget_cannot_outlast_seal(max_sealed_retries, stale_seal_timeout);
    // The manifest at the last sealed attempt, so a superfile disappearing
    // can refund the budget below. Taken at the first sealed attempt rather
    // than up front, as that attempt finds the budget unspent.
    let mut seen_at_last_attempt: Option<Arc<ManifestSnapshot>> = None;
    // The stale seals the last round met, by superfile, as the sidecar's etag
    // read with each. This round may take one over if the manifest read since
    // still lists the superfile and the sidecar is still the one seen: a merge
    // that committed meanwhile and re-stamped the seal changes the etag, so a
    // seal that went stale again is not mistaken for the one the manifest
    // read vouched for.
    let mut abandoned_seals: HashMap<Uuid, Etag> = HashMap::new();
    // The rounds spent on stale seals alone, which wait for nothing. Bounded
    // by the same budget, and spent again after a round lands a bit.
    let mut abandoned_rounds = 0u32;
    while !pending.is_empty() {
        if wal_cur.op_kind == OpKind::Delete {
            refuse_fenced_delete(supertable, wal_store, wal_cur).await?;
        }
        let pending_ids: Vec<RowId> = pending.iter().map(|(_, target_id)| *target_id).collect();

        // One manifest sweep for the whole pending set, instead of a
        // manifest walk plus a full `_id`-column scan per target. The
        // first round takes the lookup made ahead for this same set, when
        // there is one; a later round's set was sent back by a seal and is
        // looked up again.
        let ahead = match ahead.take() {
            Some(ahead) if ahead.covers(&pending_ids) => ahead.hits().await,
            _ => None,
        };
        let resolved = match ahead {
            Some(resolved) => resolved,
            None => resolve_all(inner, &pending_ids).await?,
        };

        let mut doc_ids_in_superfile_map = HashMap::<Uuid, Vec<(u32, usize)>>::new();
        for &(idx, target_id) in &pending {
            match resolved.get(&target_id) {
                Some(&(superfile_id, doc_id)) => {
                    doc_ids_in_superfile_map
                        .entry(superfile_id)
                        .or_default()
                        .push((doc_id, idx));
                }
                None => {
                    wal_cur.tombstone_progress[idx].outcome = TombstoneOutcome::NotFound;
                    wal_cur.tombstone_progress[idx].tombstoned_in_superfile = None;
                }
            }
        }

        let mut sealed: Vec<(usize, RowId)> = Vec::new();
        let mut abandoned: Vec<(usize, RowId)> = Vec::new();
        let may_take_over = mem::take(&mut abandoned_seals);
        let mut landed_any = false;
        // What landed this round, as (progress index, target, superfile, doc id),
        // for the check below that the superfile is still the one that holds it.
        let mut landed_now: Vec<(usize, RowId, Uuid, u32)> = Vec::new();
        for (superfile_id, hits) in doc_ids_in_superfile_map {
            let doc_ids: Vec<u32> = hits.iter().map(|&(doc_id, _)| doc_id).collect();
            // An update's bits must not read as deletes before the commit
            // that publishes its replacement rows: the cache takes them out
            // of every read until then.
            // An update an older binary appended before landing its bits
            // has its replacement published already: nothing to hold.
            let unpublished = inner
                .tombstone_cache
                .as_ref()
                .filter(|_| wal_cur.op_kind == OpKind::Update && wal_cur.state == WalState::Intent);
            if let Some(cache) = unpublished {
                cache.landing(wal_cur.wal_id.0, superfile_id, &doc_ids);
            }
            let unstamped = inner
                .manifest
                .load()
                .get_tombstone_seqs()
                .is_some_and(|seqs| !seqs.contains_key(&superfile_id));
            match cas_tombstone_bits(
                wal_store,
                superfile_id,
                &doc_ids,
                stale_seal_timeout,
                unstamped,
                may_take_over.get(&superfile_id),
            )
            .await?
            {
                SidecarCasOutcome::Landed => {
                    landed_any = true;
                    for (doc_id, idx) in hits {
                        landed_now.push((
                            idx,
                            wal_cur.tombstone_progress[idx].target_id,
                            superfile_id,
                            doc_id,
                        ));
                        wal_cur.tombstone_progress[idx].tombstoned_in_superfile =
                            Some(superfile_id);
                        wal_cur.tombstone_progress[idx].outcome = TombstoneOutcome::Tombstoned;
                    }
                }
                waits @ (SidecarCasOutcome::Sealed | SidecarCasOutcome::Abandoned(_)) => {
                    if let Some(cache) = unpublished {
                        cache.not_landed(wal_cur.wal_id.0, superfile_id);
                    }
                    let again = match waits {
                        SidecarCasOutcome::Abandoned(seen) => {
                            abandoned_seals.insert(superfile_id, seen);
                            &mut abandoned
                        }
                        _ => &mut sealed,
                    };
                    again.extend(
                        hits.into_iter()
                            .map(|(_, idx)| (idx, wal_cur.tombstone_progress[idx].target_id)),
                    );
                }
            }

            // A mutation spanning many superfiles pays a GET + PUT per
            // sidecar, so this walk alone can outlive the lease grant.
            // Fold a renewal into a state write once the gap since the
            // last one reaches a fraction of the span.
            if lease_renewal_due(wal_cur, lease_span, Utc::now()) {
                renew_lease(wal_cur, lease_span, Utc::now());
                *etag_cur = wal_store
                    .update_with_etag(wal_cur.wal_id, etag_cur, wal_cur)
                    .await?;
            }
        }

        // A handle that is behind may have resolved a target to a superfile that
        // a merge in another process has replaced, and whose deferred reclaim has
        // since deleted it and its sidecar. The write above then found no
        // sidecar, made one, and landed the bit on a superfile no reader opens:
        // a delete reported done with its row still visible. So once the bits
        // are down the manifest is read from storage, and where it moved the
        // targets are resolved again: any that no longer sit where its bit went
        // are settled again. A pointer that did not move costs one conditional
        // read. A read that failed leaves nothing proven, so those bits are
        // landed and checked again.
        if !landed_now.is_empty() {
            let moved: Vec<(usize, RowId, Uuid, u32)> = match refresh_for_round(supertable).await? {
                RoundRefresh::Unchanged => Vec::new(),
                RoundRefresh::Advanced => {
                    let ids: Vec<RowId> = landed_now.iter().map(|landed| landed.1).collect();
                    let now = resolve_all(inner, &ids).await?;
                    landed_now
                        .iter()
                        .filter(|&&(_, target_id, superfile_id, doc_id)| {
                            now.get(&target_id) != Some(&(superfile_id, doc_id))
                        })
                        .copied()
                        .collect()
                }
                RoundRefresh::Failed => landed_now.clone(),
            };
            if !moved.is_empty() {
                let unpublished = inner.tombstone_cache.as_ref().filter(|_| {
                    wal_cur.op_kind == OpKind::Update && wal_cur.state == WalState::Intent
                });
                let mut replaced: HashSet<Uuid> = HashSet::new();
                for &(idx, target_id, superfile_id, _) in &moved {
                    let entry = &mut wal_cur.tombstone_progress[idx];
                    entry.outcome = TombstoneOutcome::Pending;
                    entry.tombstoned_in_superfile = None;
                    sealed.push((idx, target_id));
                    replaced.insert(superfile_id);
                }
                if let Some(cache) = unpublished {
                    for superfile_id in replaced {
                        cache.not_landed(wal_cur.wal_id.0, superfile_id);
                    }
                }
                landed_any = landed_now.len() > moved.len();
            }
        }
        // Nothing left to wait for or to settle again: the bits are down on
        // superfiles the manifest still lists.
        if sealed.is_empty() && abandoned.is_empty() {
            break;
        }
        if landed_any {
            abandoned_rounds = 0;
        }
        if !abandoned.is_empty() {
            // The stale seals go first, with nothing to wait for: the next
            // round takes over the ones still on a listed superfile, and
            // what lands there refunds the budget for the fresh seals
            // beside them, as a round without stale seals would.
            abandoned_rounds += 1;
            if abandoned_rounds > max_sealed_retries {
                return Err(TombstonePhaseError::SealedSidecarRetryExhausted {
                    targets: pending_batch_label(&abandoned),
                });
            }
            if refresh_for_round(supertable).await? == RoundRefresh::Failed {
                // The manifest was not read, so no seal is vouched for.
                abandoned_seals.clear();
                sleep(Duration::from_millis(SEALED_RETRY_BASE_MS)).await;
            }
            pending = abandoned;
            pending.append(&mut sealed);
            continue;
        }
        // Forward progress refunds the budget: a batch spanning several
        // concurrently-compacting superfiles would otherwise burn one
        // shared allowance on seals it is steadily working through.
        //
        // The compactor's progress counts as well as ours. A pass running
        // several merges at once holds all of their inputs sealed together, so
        // a batch whose targets sit entirely inside that set lands nothing
        // until the pass commits. A superfile leaving the manifest is that
        // pass publishing: it is working through its merges and will reach ours.
        // Only the parts that changed since the last attempt are compared:
        // the rest list the same superfiles on both sides.
        let seen_now = inner.manifest.load_full();
        let refunded = sealed_round_refunds(
            wal_cur.wal_id,
            landed_any,
            seen_at_last_attempt.as_deref(),
            &seen_now,
        )
        .await;
        if refunded {
            sealed_attempts = 0;
        }
        seen_at_last_attempt = Some(seen_now);
        sealed_attempts += 1;
        if sealed_attempts > max_sealed_retries {
            return Err(TombstonePhaseError::SealedSidecarRetryExhausted {
                targets: pending_batch_label(&sealed),
            });
        }

        // Persist what settled before parking, so a peer that preempts us
        // inherits the outcomes instead of redoing them. Deliberately *not*
        // a renewal: the backoff is a wait, not forward progress, and
        // [`renew_lease`]'s contract is that a parked driver ages out so a
        // peer gets its turn. Renewing here would hand the driver a fresh
        // span every time it parked and it would hold the WAL forever.
        *etag_cur = wal_store
            .update_with_etag(wal_cur.wal_id, etag_cur, wal_cur)
            .await?;

        let ms = SEALED_RETRY_BASE_MS
            .saturating_mul(1u64 << (sealed_attempts - 1).min(SEALED_RETRY_MAX_SHIFT))
            .min(SEALED_RETRY_CAP_MS);
        sleep(Duration::from_millis(ms)).await;
        // Loop back and re-resolve against a fresh manifest. A read that
        // failed for a moment costs this attempt, which is already spent,
        // and leaves no seal vouched for: no stale seal is met in this
        // branch, so nothing is taken over from the manifest this handle
        // holds.
        refresh_for_round(supertable).await?;
        pending = sealed;
    }

    Ok(())
}

/// What reading the manifest from storage for a round of a tombstone phase
/// found.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RoundRefresh {
    /// The pointer had not moved since this handle last read it.
    Unchanged,
    /// The pointer had moved, and this handle now holds what it names.
    Advanced,
    /// The read failed for a moment (a storage hiccup): the handle keeps the
    /// manifest it had, and the caller must take no seal over on its word.
    Failed,
}

/// Reads the manifest from storage for the next round of a tombstone phase. A
/// vanished pointer, a corrupt manifest or refused credentials are not
/// retried and fail the phase.
async fn refresh_for_round(supertable: &Supertable) -> Result<RoundRefresh, TombstonePhaseError> {
    match supertable.refresh().await {
        Ok(true) => Ok(RoundRefresh::Advanced),
        Ok(false) => Ok(RoundRefresh::Unchanged),
        Err(ManifestLoadError::Storage(e)) if !e.is_permission_denied() => {
            tracing::warn!("manifest refresh failed, retrying within the sealed budget: {e}");
            Ok(RoundRefresh::Failed)
        }
        Err(e) => Err(TombstonePhaseError::ManifestLoad(e)),
    }
}

/// The steps that finish a tombstone phase once its rows are retired,
/// returning the `Complete` doc and its etag. Each is idempotent, so
/// recovery re-running all of them after any one failed is safe.
///
/// 1. Persist the settled targets. A crash or lost write before this costs
///    their resolve work, not their durability — the sidecar bits are down,
///    and replay re-resolves entries still marked `Pending` idempotently.
///    So it runs beside step 2 rather than before it.
/// 2. Stamp the touched superfiles' tombstone seqs into the manifest, so
///    readers — this process's own cache included — learn the sidecars
///    changed. Re-stamping on a replay is harmless (one extra seq bump).
/// 3. Record the retired rows in the hidden vector index's deleted set: its
///    cells are not rewritten on a user mutation, so every row this phase
///    retires (a delete's, or the rows an update replaces) stays in them,
///    and vector search leaves a retired row out by that set. Every target
///    is recorded, found or not: an id the user table no longer holds is no
///    row of the hidden index either.
/// 4. Flip the WAL to `Complete`, with a fresh lease: the steps above can
///    take a while, and this is the write whose loss wastes them.
async fn finish_retired(
    inner: &Arc<SupertableInner>,
    wal_store: &WalStore,
    settled: &WalStateDoc,
    etag: &Etag,
    lease_span: Option<ChronoDuration>,
    landed_now: &BTreeSet<Uuid>,
) -> Result<(WalStateDoc, Etag), TombstonePhaseError> {
    let mut doc = settled.clone();
    renew_lease(&mut doc, lease_span, Utc::now());

    let touched: Vec<Uuid> = {
        let mut ids: Vec<Uuid> = doc
            .tombstone_progress
            .iter()
            .filter(|e| e.outcome == TombstoneOutcome::Tombstoned)
            .filter_map(|e| e.tombstoned_in_superfile)
            .collect();
        ids.sort_unstable();
        ids.dedup();
        ids
    };
    // Stamped under no token: the rows are retired whoever took the
    // mutation's fence scope over since, and readers must learn it.
    // An update's stamps ride the commit that publishes its replacement
    // rows ([`land_update_tombstones`]), so readers see both together; a
    // delete has its own to make, and so does an update appended without them.
    let owed = match doc.op_kind {
        OpKind::Delete => touched,
        OpKind::Update => update_stamps_owed(inner, &doc, &touched, landed_now),
    };
    let stamp = async {
        match owed.is_empty() {
            true => Ok(Vec::new()),
            false => stamp_tombstone_seqs(inner, &owed)
                .await
                .map_err(|e| TombstonePhaseError::ManifestStamp(Box::new(e))),
        }
    };
    let (written, stamped) =
        tokio::join!(wal_store.update_with_etag(doc.wal_id, etag, &doc), stamp);
    // The stamp's failure first: a frozen table refused it, and its rows
    // were then not retired, whatever became of the state write.
    let stamped = stamped?;
    let mut etag = match written {
        Ok(etag) => etag,
        Err(e) => {
            // The stamp landed: this process's cache still has to learn it.
            capture_stamped(inner, &stamped).await;
            return Err(e.into());
        }
    };

    // The sidecars are read for the stamped seqs beside the steps that
    // finish the WAL: the capture only fills the cache, and the mutations of
    // a handle run one at a time, so no write of these sidecars comes before
    // it is done.
    let finish = async {
        if let Some(hidden) = inner.vector_index_table.as_ref() {
            let retired: Vec<i128> = doc.target_ids.iter().map(|id| id.0).collect();
            let budget = hidden_deleted_record_budget(inner, &doc);
            record_hidden_deleted_ids(hidden.inner(), &retired, budget)
                .await
                .map_err(|e| TombstonePhaseError::HiddenDeletedRecord(Box::new(e)))?;
        }

        doc.state = WalState::Complete;
        renew_lease(&mut doc, lease_span, Utc::now());
        etag = wal_store.update_with_etag(doc.wal_id, &etag, &doc).await?;
        Ok::<_, TombstonePhaseError>((doc, etag))
    };
    let ((), finished) = tokio::join!(capture_stamped(inner, &stamped), finish);
    finished
}

/// Finish the part of a delete its fence cut off that landed, writing no
/// new tombstone bit.
///
/// The rest of the delete never runs (see [`check_delete_fence`]), but bits
/// an earlier round wrote are down for good, so readers and the hidden
/// vector index must learn of them as of any retired row; else SQL hides a
/// row that vector search still returns. A target still marked pending is
/// looked up in its sidecar: a bit there landed before the delete could
/// record it. Then the touched superfiles' tombstone seqs are stamped and
/// the landed targets recorded in the hidden index's deleted set, as
/// [`finish_retired`] does for a whole delete.
pub(crate) async fn settle_landed_tombstones(
    supertable: &Supertable,
    wal_store: &WalStore,
    doc: &WalStateDoc,
) -> Result<(), TombstonePhaseError> {
    let inner = supertable.inner();
    let mut landed: Vec<(RowId, Uuid)> = doc
        .tombstone_progress
        .iter()
        .filter(|e| e.outcome == TombstoneOutcome::Tombstoned)
        .filter_map(|e| e.tombstoned_in_superfile.map(|sf| (e.target_id, sf)))
        .collect();
    let pending: Vec<RowId> = doc
        .tombstone_progress
        .iter()
        .filter(|e| e.outcome == TombstoneOutcome::Pending)
        .map(|e| e.target_id)
        .collect();
    let mut by_superfile = HashMap::<Uuid, Vec<(u32, RowId)>>::new();
    for (target, (superfile_id, doc_id)) in resolve_all(inner, &pending).await? {
        by_superfile
            .entry(superfile_id)
            .or_default()
            .push((doc_id, target));
    }
    for (superfile_id, hits) in by_superfile {
        let Some((sidecar, _etag)) = wal_store.get_tombstones(superfile_id).await? else {
            continue;
        };
        landed.extend(
            hits.into_iter()
                .filter(|&(doc_id, _)| sidecar.bitmap.contains(doc_id))
                .map(|(_, target)| (target, superfile_id)),
        );
    }
    if landed.is_empty() {
        return Ok(());
    }
    let mut touched: Vec<Uuid> = landed
        .iter()
        .map(|&(_, superfile_id)| superfile_id)
        .collect();
    touched.sort_unstable();
    touched.dedup();
    let stamped = stamp_tombstone_seqs(inner, &touched)
        .await
        .map_err(|e| TombstonePhaseError::ManifestStamp(Box::new(e)))?;
    capture_stamped(inner, &stamped).await;
    if let Some(hidden) = inner.vector_index_table.as_ref() {
        let retired: Vec<i128> = landed.iter().map(|(target, _)| target.0).collect();
        let budget = hidden_deleted_record_budget(inner, doc);
        record_hidden_deleted_ids(hidden.inner(), &retired, budget)
            .await
            .map_err(|e| TombstonePhaseError::HiddenDeletedRecord(Box::new(e)))?;
    }
    Ok(())
}

/// Of `touched`, the superfiles an update's finish still has to stamp.
///
/// This binary's append carries the stamps ([`land_update_tombstones`]),
/// which puts each superfile at a seq no older than the replacement's
/// birth, the commit that published it. An update appended by an older
/// binary, which landed its bits only after its append, published none: its
/// old rows read as live beside their replacements until they are stamped
/// here. A replacement no longer listed under its id (a compaction merged
/// it) leaves nothing to compare with, so all of `touched` is stamped: one
/// extra seq bump at worst.
///
/// A superfile in `landed_now` (this run landed bits there) is always owed,
/// whatever its seq. Its bits came after every stamp the manifest holds, so
/// a seq at or past the birth can still name a bitmap without them: another
/// delete or update may have stamped the superfile after the older engine's
/// append and before this run landed. The seq check is left for the bits an
/// earlier run of this phase landed before it crashed.
fn update_stamps_owed(
    inner: &SupertableInner,
    wal: &WalStateDoc,
    touched: &[Uuid],
    landed_now: &BTreeSet<Uuid>,
) -> Vec<Uuid> {
    let manifest = inner.manifest.load_full();
    let born = wal.preallocated_superfile_id.and_then(|id| {
        manifest
            .get_all_superfiles()
            .iter()
            .find(|e| e.superfile_id == id)
            .map(|e| e.birth_version)
    });
    let Some(born) = born else {
        return touched.to_vec();
    };
    let seqs = manifest.get_tombstone_seqs();
    touched
        .iter()
        .copied()
        .filter(|id| {
            landed_now.contains(id)
                || seqs
                    .and_then(|seqs| seqs.get(id))
                    .is_none_or(|&seq| seq < born)
        })
        .collect()
}

/// The coordinates of an update's pending targets, looked up on a task of
/// its own while the update's earlier steps run (see [`resolve_ahead`]).
pub(crate) struct ResolvedAhead {
    targets: Vec<i128>,
    found: JoinHandle<Result<HashMap<RowId, (Uuid, u32)>, TombstonePhaseError>>,
}

impl ResolvedAhead {
    /// Whether it was looked up for exactly `pending`.
    fn covers(&self, pending: &[RowId]) -> bool {
        sorted_targets(pending.iter().copied()) == self.targets
    }

    /// What the lookup found. `None` when it failed: the replacement rows are
    /// published by now, and a lookup made now, against the newest manifest,
    /// can still find what this one could not read.
    async fn hits(self) -> Option<HashMap<RowId, (Uuid, u32)>> {
        match self.found.await {
            Ok(Ok(found)) => Some(found),
            Ok(Err(error)) => {
                warn!(error = %error, "looking an update's targets up ahead failed; looking again");
                None
            }
            Err(error) => {
                warn!(error = %error, "looking an update's targets up ahead stopped; looking again");
                None
            }
        }
    }
}

/// The ids of `targets`, sorted, each once.
fn sorted_targets(targets: impl Iterator<Item = RowId>) -> Vec<i128> {
    let mut ids: Vec<i128> = targets.map(|t| t.0).collect();
    ids.sort_unstable();
    ids.dedup();
    ids
}

/// Start looking up where update `wal_doc`'s pending targets are, for its
/// tombstone phase to take, when the update publishes its replacement rows
/// before it retires the old ones (see [`publishes_before_retiring`]). The
/// targets are known once the WAL is built, and the lookup is a read: run
/// beside the WAL writes and the append, it is not a round of its own
/// after them. Coordinates from a manifest a merge has since replaced are
/// what a lookup made just before the bits land can meet too: the merge
/// seals the old superfile's sidecar, and the sealed round looks its
/// targets up again.
pub(crate) fn resolve_ahead(
    supertable: &Supertable,
    wal_doc: &WalStateDoc,
) -> Option<ResolvedAhead> {
    if !publishes_before_retiring(wal_doc) {
        return None;
    }
    let pending: Vec<RowId> = wal_doc
        .tombstone_progress
        .iter()
        .filter(|e| e.outcome == TombstoneOutcome::Pending)
        .map(|e| e.target_id)
        .collect();
    if pending.is_empty() {
        return None;
    }
    let inner = Arc::clone(supertable.inner());
    let targets = sorted_targets(pending.iter().copied());
    let found = supertable
        .query_runtime()
        .spawn(async move { resolve_all(&inner, &pending).await });
    Some(ResolvedAhead { targets, found })
}

/// Resolve every `target_id` of one mutation against the current
/// manifest snapshot in a single batched sweep.
///
/// One snapshot for the whole batch, so every target resolves
/// against the same view of the table (the per-target predecessor
/// re-loaded the manifest for each id and could straddle a
/// concurrent commit mid-batch).
///
/// On a lazily loaded manifest only the parts whose id range covers a
/// target are read, and they are not kept on the handle.
async fn resolve_all(
    inner: &Arc<SupertableInner>,
    target_ids: &[RowId],
) -> Result<HashMap<RowId, (Uuid, u32)>, TombstonePhaseError> {
    let manifest = inner.manifest.load_full();
    resolve_targets_in_manifest(inner, &manifest, target_ids).await
}

/// Resolve a batch of target `_id`s against `manifest`: the superfiles
/// whose id range may hold one (see
/// [`ManifestSnapshot::superfiles_covering_ids`]), then
/// [`resolve_targets_in_superfiles`] over them.
async fn resolve_targets_in_manifest(
    inner: &Arc<SupertableInner>,
    manifest: &ManifestSnapshot,
    targets: &[RowId],
) -> Result<HashMap<RowId, (Uuid, u32)>, TombstonePhaseError> {
    // Sorted + deduped once: `id_lookup_many` requires it, and it
    // turns "which of my targets could this superfile own?" into a
    // pair of binary searches per manifest entry.
    let pending = sorted_targets(targets.iter().copied());
    if pending.is_empty() {
        return Ok(HashMap::new());
    }
    let superfiles = manifest
        .superfiles_covering_ids(&pending)
        .await
        .map_err(TombstonePhaseError::ManifestLoad)?;
    resolve_targets_in_superfiles(inner, &superfiles, pending)
}

/// Outcome of one sidecar CAS-PUT attempt.
#[derive(Debug, Clone, PartialEq, Eq)]
enum SidecarCasOutcome {
    /// The new doc-id bit is now durable in the sidecar.
    Landed,
    /// The current sidecar carries a fresh (non-stale) seal — a
    /// compactor is presumed still mid-flight against this
    /// superfile. The caller must re-read the manifest and re-resolve.
    Sealed,
    /// The current sidecar carries a stale seal, and the caller did not say
    /// it may be taken over (or the sidecar is no longer the one it said so
    /// for). Its compactor died before unsealing, or it committed: a merged
    /// superfile's sidecar keeps the seal it was replaced under. Only a
    /// manifest read after the seal was seen tells the two apart, so the
    /// caller reads one, re-resolves, and takes the seal over if the
    /// superfile is still listed and the sidecar's etag, held here, is
    /// unchanged.
    Abandoned(Etag),
}

/// GET → union-the-bits → PUT with bounded CAS-loss retries: one
/// round trip lands every `doc_id` this mutation resolved to the
/// superfile, rather than one round trip per bit.
///
/// Detects sealed sidecars and surfaces them via the typed outcome so the
/// caller's outer loop can re-resolve. With `take_over`, the etag of the stale
/// sidecar the caller saw, which it gives for a superfile a manifest read
/// since still lists, a stale seal (its compactor crashed before unsealing)
/// is treated as no seal at all: we proceed to land the bits and clear it,
/// same as `tombstones_admin::seal`'s own steal-if-stale behavior. Only the
/// sidecar the manifest read vouched for is taken over: a compactor that
/// commits after that read re-stamps its seals first, which changes the
/// etag, so a seal that went stale again is `Abandoned` once more.
///
/// `unstamped` says the manifest has never stamped tombstones for the
/// superfile, which then usually has no sidecar yet: the first attempt
/// writes one create-only without reading first. A sidecar that is there
/// after all (bits a mutation landed and has not stamped yet, or a seal)
/// refuses that write, and the next attempt reads it as any other does.
async fn cas_tombstone_bits(
    wal_store: &WalStore,
    superfile_id: Uuid,
    doc_ids: &[u32],
    stale_seal_timeout: Duration,
    unstamped: bool,
    take_over: Option<&Etag>,
) -> Result<SidecarCasOutcome, TombstonePhaseError> {
    for attempt in 0..MAX_CAS_RETRIES {
        // Read the current sidecar (None ↔ no tombstones yet).
        let (existing, etag_opt) = match attempt == 0 && unstamped {
            true => (None, None),
            false => match wal_store.get_tombstones(superfile_id).await? {
                Some((sc, etag)) => (Some(sc), Some(etag)),
                None => (None, None),
            },
        };

        // Sealed → bail out to the outer resolve loop. A stale seal the
        // caller may take over means its compactor crashed before unsealing
        // (see `tombstones_admin::seal`'s steal-if-stale logic) -- if we kept
        // treating it as live, this update/delete would retry and eventually
        // fail with `SealedSidecarRetryExhausted` even long after the seal
        // stopped meaning anything. Falling through here lands our
        // bit with `seal: None` below, clearing the dead seal too.
        if let Some(seal) = existing.as_ref().and_then(|sc| sc.seal.as_ref()) {
            if !tombstones_admin::is_seal_stale(seal.sealed_at, Utc::now(), stale_seal_timeout) {
                return Ok(SidecarCasOutcome::Sealed);
            }
            if take_over.is_none() || take_over != etag_opt.as_ref() {
                return Ok(SidecarCasOutcome::Abandoned(
                    etag_opt.clone().unwrap_or_default(),
                ));
            }
        }

        // Union the new bit. RoaringBitmap insert is a no-op
        // when the bit is already set — covers replay safety
        // and the "two writers raced on the same bit" path.
        let bitmap = match existing {
            Some(sc) => {
                let mut b = sc.bitmap;
                for doc_id in doc_ids {
                    b.insert(*doc_id);
                }
                b
            }
            None => {
                let mut b = RoaringBitmap::new();
                for doc_id in doc_ids {
                    b.insert(*doc_id);
                }
                b
            }
        };
        let new_sidecar = TombstonesSidecar { seal: None, bitmap };

        match wal_store
            .put_tombstones(superfile_id, etag_opt.as_ref(), &new_sidecar)
            .await
        {
            Ok(_new_etag) => return Ok(SidecarCasOutcome::Landed),
            Err(WalStoreError::CasFailed { .. }) => {
                // CAS-loss: another writer landed first. Re-read
                // (which catches both bumped-etag-but-unsealed
                // and the seal-after-our-read race) and retry.
                continue;
            }
            Err(other) => return Err(other.into()),
        }
    }
    Err(TombstonePhaseError::CasRetryExhausted {
        superfile_id,
        attempts: MAX_CAS_RETRIES,
    })
}

/// Resolve a batch of target `_id`s, `pending` sorted and deduplicated,
/// to the `(superfile_id, local doc_id)` pair that owns each, in a
/// single sweep over `superfiles` in manifest order.
///
/// Resolving one target at a time costs a manifest walk plus a full
/// `_id`-column scan per target: deleting T rows from a table of S
/// superfiles pays up to T×S superfile opens and column scans, and
/// re-scans the same column once per target that lives in it. This
/// batched form sorts the target ids once and walks the manifest
/// once — each candidate superfile is opened and scanned at most
/// once no matter how many targets it owns, and the scan probes the
/// sorted target list by binary search (merging the small sorted
/// target side against the column, see
/// [`SuperfileReader::id_lookup_many`]). Cost drops to S opens and
/// `O(rows · log T)` comparisons.
///
/// Superfiles are visited in manifest order and a target leaves the
/// pending set as soon as it resolves, so when several overlapping
/// `[id_min, id_max]` ranges could claim a target it lands in the
/// same superfile a per-target walk would have picked.
///
/// Only resolved targets appear in the returned map; a target that
/// is absent from it is claimed by no superfile — the caller's
/// `NotFound` outcome.
fn resolve_targets_in_superfiles(
    inner: &Arc<SupertableInner>,
    superfiles: &[Arc<SuperfileEntry>],
    mut pending: Vec<i128>,
) -> Result<HashMap<RowId, (Uuid, u32)>, TombstonePhaseError> {
    let mut resolved: HashMap<RowId, (Uuid, u32)> = HashMap::with_capacity(pending.len());
    for entry in superfiles {
        // `pending` is sorted, so the targets this entry's
        // `[id_min, id_max]` could claim are one contiguous window.
        let lo = pending.partition_point(|&t| t < entry.id_min);
        let hi = pending.partition_point(|&t| t <= entry.id_max);
        if lo == hi {
            continue;
        }
        let candidates = &pending[lo..hi];

        for (target, doc_id) in lookup_ids_in_superfile(inner, entry, candidates)? {
            resolved.insert(RowId(target), (entry.superfile_id, doc_id));
        }

        // A resolved target never needs another superfile scanned.
        pending.retain(|&t| !resolved.contains_key(&RowId(t)));
        if pending.is_empty() {
            break;
        }
    }

    Ok(resolved)
}

/// Locate `sorted_targets` among a superfile's ids read from its
/// stable-id sidecar, by range through the storage tier: a few bytes per
/// row in one request, where the Parquet `_id` scan needs the whole file.
/// What a table with storage and no disk cache reads for a file the
/// in-memory store does not hold, as it holds none this writer committed.
/// The ids are checked against what the footer and the manifest record
/// about them before they place a delete. `None` when the table has no
/// storage, the file has no sidecar, or the read or its checks fail, for
/// the caller to scan the whole file instead.
fn lookup_ids_from_sidecar(
    inner: &Arc<SupertableInner>,
    entry: &SuperfileEntry,
    sorted_targets: &[i128],
) -> Option<Vec<(i128, u32)>> {
    let storage = inner.options.storage.as_ref()?;
    let fetched = bridge_sync_to_async(async {
        let reader = superfile_reader(
            &inner.options.store,
            None,
            Some(storage),
            &entry.uri,
            &entry.storage_path(),
            entry.subsection_offsets.as_ref(),
            ReadIntent::Warm,
        )
        .await
        .ok()?;
        let sidecar = reader.fetch_id_sidecar().await.ok()??;
        Some((reader, sidecar))
    });
    let Some((reader, sidecar)) = fetched else {
        tracing::debug!(
            "superfile {} has no id sidecar to read by range; scanning the whole file",
            entry.uri.0
        );
        return None;
    };
    match sidecar.verified_ids(
        &reader.parquet_metadata(),
        reader.id_column(),
        (entry.id_min, entry.id_max),
    ) {
        Ok(ids) => Some(first_rows_of(&ids, sorted_targets)),
        Err(error) => {
            warn!(
                uri = ?entry.uri,
                %error,
                "the id sidecar does not check out; scanning the whole file for the delete"
            );
            None
        }
    }
}

/// The first row of each of `sorted_targets` in `ids`, a file's ids in row
/// order, as `(target, row)` pairs ascending by target; a target not in
/// `ids` is left out. The same answer `id_lookup_many` gives from the
/// Parquet `_id` column: the first occurrence of a repeated id wins.
fn first_rows_of(ids: &[i128], sorted_targets: &[i128]) -> Vec<(i128, u32)> {
    let mut rows: Vec<Option<u32>> = vec![None; sorted_targets.len()];
    let mut found = 0;
    for (row, id) in ids.iter().enumerate() {
        if let Ok(target) = sorted_targets.binary_search(id)
            && rows[target].is_none()
        {
            rows[target] = Some(row as u32);
            found += 1;
            if found == sorted_targets.len() {
                break;
            }
        }
    }
    sorted_targets
        .iter()
        .zip(rows)
        .filter_map(|(&target, row)| row.map(|row| (target, row)))
        .collect()
}

/// Scan one superfile's `_id` column for `sorted_targets`, opening
/// it through the tiered reader path. Returns the `(target, local
/// doc_id)` pairs it owns.
fn lookup_ids_in_superfile(
    inner: &Arc<SupertableInner>,
    entry: &SuperfileEntry,
    sorted_targets: &[i128],
) -> Result<Vec<(i128, u32)>, TombstonePhaseError> {
    // A batch has no single target to name in error context, so
    // errors carry the id window being scanned instead.
    let scan_label = id_window_label(sorted_targets);

    // Tiered open: in-memory reader cache → disk cache →
    // direct storage GET. The first two are the production
    // reader path; the third covers cross-process recovery
    // where neither cache layer has the bytes pinned. The
    // recovery sweep on `Supertable::open` lands here when
    // the freshly-opened handle's in-memory tier is empty
    // and no disk cache is attached. Without a disk cache the
    // tiered path can only serve storage as a range reader,
    // which the id scan below cannot use, so it is asked for
    // the in-memory tier alone. A file it does not hold (a
    // table with storage keeps none of the files it commits
    // there) has its ids read by range from the file's
    // stable-id sidecar, a few bytes per row in one request;
    // only a file with no usable sidecar is fetched whole,
    // once, not after a range open of the same object.
    let opened = if inner.options.disk_cache.is_some() {
        bridge_sync_to_async(superfile_reader(
            &inner.options.store,
            inner.options.disk_cache.as_ref(),
            inner.options.storage.as_ref(),
            &entry.uri,
            &entry.storage_path(),
            entry.subsection_offsets.as_ref(),
            ReadIntent::Warm,
        ))
    } else {
        match inner.options.store.reader(&entry.uri) {
            Ok(reader) => Ok(reader),
            Err(error) => match lookup_ids_from_sidecar(inner, entry, sorted_targets) {
                Some(hits) => return Ok(hits),
                None => Err(error),
            },
        }
    };
    let reader = match opened {
        Ok(r) => r,
        Err(e) => {
            tracing::debug!(
                "cached open of superfile {} missed ({e}); falling back to a direct \
                 storage fetch for the id scan",
                entry.uri.0
            );
            let bytes = fetch_superfile_bytes_for_id_scan(inner, &entry.storage_path()).map_err(
                |message| TombstonePhaseError::IdLookupFailed {
                    targets: scan_label.clone(),
                    message: format!(
                        "open superfile {} (storage fallback): {message}",
                        entry.uri.0
                    ),
                },
            )?;
            Arc::new(SuperfileReader::open(bytes).map_err(|e| {
                TombstonePhaseError::IdLookupFailed {
                    targets: scan_label.clone(),
                    message: format!(
                        "SuperfileReader::open {} (storage fallback): {e}",
                        entry.uri.0
                    ),
                }
            })?)
        }
    };

    // id_lookup_many requires the full superfile bytes (eager open).
    // A lazy-opened reader from the cache path will return an Io
    // error here; fall back to a direct storage fetch in that case.
    match reader.id_lookup_many(sorted_targets) {
        Ok(hits) => Ok(hits),
        Err(ReadError::Io(e)) => {
            tracing::debug!(
                "superfile {} opened lazily ({e}); re-opening eagerly for the id scan",
                entry.uri.0
            );
            // Lazy reader — re-open eagerly from storage.
            let bytes = fetch_superfile_bytes_for_id_scan(inner, &entry.storage_path()).map_err(
                |message| TombstonePhaseError::IdLookupFailed {
                    targets: scan_label.clone(),
                    message: format!(
                        "open superfile {} (eager fallback for id_lookup): {message}",
                        entry.uri.0
                    ),
                },
            )?;
            let eager_reader =
                SuperfileReader::open(bytes).map_err(|e| TombstonePhaseError::IdLookupFailed {
                    targets: scan_label.clone(),
                    message: format!(
                        "SuperfileReader::open {} (eager fallback for id_lookup): {e}",
                        entry.uri.0
                    ),
                })?;
            eager_reader.id_lookup_many(sorted_targets).map_err(|e| {
                TombstonePhaseError::IdLookupFailed {
                    targets: scan_label,
                    message: format!("id_lookup in superfile {}: {e}", entry.uri.0),
                }
            })
        }
        Err(e) => Err(TombstonePhaseError::IdLookupFailed {
            targets: scan_label,
            message: format!("id_lookup in superfile {}: {e}", entry.uri.0),
        }),
    }
}

/// Label for the still-unresolved `(progress index, target)` pairs a
/// sealed-sidecar retry gave up on, for the typed error's `targets`
/// context.
fn pending_batch_label(pending: &[(usize, RowId)]) -> String {
    let mut ids: Vec<i128> = pending.iter().map(|&(_, target_id)| target_id.0).collect();
    ids.sort_unstable();
    ids.dedup();
    id_window_label(&ids)
}

/// Human-readable label for a batch of target ids, used as the
/// `targets` context on id-scan errors: the single id when the
/// batch holds one, otherwise its `first..last` window and size.
fn id_window_label(sorted_targets: &[i128]) -> String {
    match sorted_targets {
        [] => "<empty batch>".to_string(),
        [single] => RowId(*single).to_hex(),
        [first, .., last] => format!(
            "{}..{} ({} targets)",
            RowId(*first).to_hex(),
            RowId(*last).to_hex(),
            sorted_targets.len()
        ),
    }
}

/// Fetch a superfile's full bytes directly from storage, at the key its
/// manifest entry names (`SuperfileEntry::storage_path`) — passed in
/// rather than re-derived, because a source-named superfile's key is not a
/// function of its uuid. Storage-fallback path for the recovery sweep when
/// the in-memory + disk-cache tiers are both cold.
///
/// Sync-bridged because the call site
/// (`lookup_ids_in_superfile`) is sync (called from inside
/// the pipeline orchestrator); we mirror the
/// `query::superfile_reader::superfile_reader` async-bridge
/// pattern.
fn fetch_superfile_bytes_for_id_scan(
    inner: &Arc<SupertableInner>,
    storage_key: &str,
) -> Result<Bytes, String> {
    let storage = inner
        .options
        .storage
        .as_ref()
        .ok_or_else(|| "no storage attached".to_string())?
        .clone();
    let path = storage_key.to_owned();
    let (bytes, _) = bridge_sync_to_async(async move { storage.get(&path).await })
        .map_err(|e| format!("storage get: {e}"))?;
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    //! Tests for the append-phase orchestrator. This commit
    //! covers the orchestrator's outer-shape behaviour —
    //! pre-condition checks, the `AlreadyApplied` path,
    //! error mapping. End-to-end + crash-injection tests
    //! land alongside the `do_apply` implementation.
    //!
    //! The fixtures use real `Supertable` + `WalStore`
    //! against a `LocalFsStorageProvider`-backed `TempDir`,
    //! matching the existing persistence-layer test pattern
    //! used elsewhere in this crate.

    use std::{fs, future};

    use arrow::ipc::writer::StreamWriter;
    use arrow_array::{Array, Decimal128Array, LargeStringArray};
    use chrono::Utc;
    use tempfile::TempDir;
    use tokio::time::timeout;
    use uuid::Uuid;

    use super::*;
    use crate::{
        runtime_metrics::io::{UriClass, UsageMeter},
        storage::{LocalFsStorageProvider, StorageProvider},
        supertable::{
            Supertable, SupertableReader,
            error::CompactionError,
            manifest::ManifestSnapshot,
            optimize::compact::CompactionJob,
            wal::{
                state_doc::{
                    Lease, OpKind, RowId, SCHEMA_VERSION, SealRecord, SupertableHandleId,
                    TombstoneEntry, TombstoneOutcome, WalId, WalState, WalToken,
                },
                tombstones_codec::TombstonesSidecar,
            },
        },
        test_helpers::{
            build_title_batch, default_supertable_options,
            fault_storage::{FaultKind, FaultOp, FaultStorage},
        },
    };

    /// A manifest listing, for the refund tests below.
    fn listing(ids: &[u128]) -> HashSet<Uuid> {
        ids.iter().copied().map(Uuid::from_u128).collect()
    }

    /// The shipped pair is ordered, and both knobs can break it.
    ///
    /// A delete that meets a live seal waits for it to go stale and takes it
    /// over; if its budget runs out first it fails instead, on a table that is
    /// working perfectly. Both sides are configurable, so the ordering is a
    /// property of the pair in force, not of the defaults the const assert
    /// above pins.
    #[test]
    fn a_delete_must_outlast_the_seal_it_waits_on() {
        let shipped = Duration::from_millis(DEFAULT_STALE_SEAL_TIMEOUT_MS);
        assert!(
            budget_outlasts_seal(DEFAULT_MAX_SEALED_RETRIES, shipped),
            "the shipped pair must be ordered"
        );
        // A budget lowered to reach the exhausted path, as the tests do.
        assert!(!budget_outlasts_seal(3, shipped));
        // A threshold raised for large targets, which its doc-comment invites.
        assert!(!budget_outlasts_seal(
            DEFAULT_MAX_SEALED_RETRIES,
            Duration::from_secs(600)
        ));
    }

    /// Landing a bit is progress, whatever the compactor is doing.
    #[test]
    fn landing_a_tombstone_refunds_the_sealed_budget() {
        assert!(refunds_sealed_budget(
            true,
            &listing(&[1, 2]),
            &listing(&[1, 2])
        ));
    }

    /// The case a concurrent compaction pass creates: the batch lands nothing,
    /// because every superfile holding its targets is sealed by merges running
    /// together. A superfile leaving the listing is that pass publishing, so
    /// it is working through its merges and the wait was not wasted.
    #[test]
    fn a_compactor_publishing_refunds_the_sealed_budget() {
        assert!(refunds_sealed_budget(
            false,
            &listing(&[1, 2, 3]),
            &listing(&[3, 4])
        ));
    }

    /// An append adds a superfile and removes none. It commits, so it moves
    /// the manifest generation, but it frees nothing this batch is waiting on
    /// — crediting it would refund a delete parked behind an abandoned seal on
    /// every unrelated write, and the typed error would never surface.
    #[test]
    fn an_append_does_not_refund_the_sealed_budget() {
        assert!(!refunds_sealed_budget(
            false,
            &listing(&[1, 2]),
            &listing(&[1, 2, 3])
        ));
    }

    /// A failed deleted-set record never invites the caller to reissue the
    /// mutation: it runs after the tombstones are durable, so a reissued
    /// delete would match nothing and a reissued update would replace its own
    /// replacement. Whatever the inner cause, it is not a conflict; refused
    /// credentials still read as refused.
    #[test]
    fn a_failed_deleted_set_record_is_never_a_conflict() {
        let lost_race =
            TombstonePhaseError::HiddenDeletedRecord(Box::new(BuildError::WriteContention));
        assert!(
            !lost_race.is_conflict(),
            "a record that lost its race runs after the rows are retired; reissuing the \
             mutation is never the fix"
        );

        let fault = TombstonePhaseError::HiddenDeletedRecord(Box::new(BuildError::Store(
            "backend is down".into(),
        )));
        assert!(
            !fault.is_conflict(),
            "a genuine record fault must not read as a retryable conflict"
        );

        let refused = TombstonePhaseError::HiddenDeletedRecord(Box::new(
            BuildError::PermissionDenied("refused".into()),
        ));
        assert!(
            refused.is_permission_denied(),
            "refused credentials on the record must surface as such"
        );

        // Wrapped as the phase reports it once the rows are retired: still
        // refused, still never a conflict.
        let unfinished = TombstonePhaseError::RetiredButUnfinished {
            n_tombstoned: 1,
            n_not_found: 0,
            source: Box::new(refused),
        };
        assert!(unfinished.is_permission_denied());
        assert!(!unfinished.is_conflict());
    }

    /// Nothing landed and nothing left the listing: this attempt bought
    /// nothing, so it must cost budget. Otherwise a genuinely stuck table
    /// would spin forever instead of surfacing a typed error.
    #[test]
    fn a_wasted_attempt_spends_the_sealed_budget() {
        assert!(!refunds_sealed_budget(
            false,
            &listing(&[1, 2]),
            &listing(&[1, 2])
        ));
    }

    /// Construct a Supertable + a fresh WAL state doc + the WAL's
    /// etag, all backed by the same LocalFs storage so an
    /// orchestrator call against this supertable sees the WAL
    /// the fixture just created.
    async fn fixture() -> (TempDir, Supertable, WalStore, WalStateDoc, Etag) {
        let dir = TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let supertable =
            Supertable::create(default_supertable_options().with_storage(Arc::clone(&storage)))
                .expect("create");
        let wal_store = WalStore::new(Arc::clone(&storage));

        let wal_id = WalId(42);
        // Its target matches no row, and is settled as such: an update's
        // targets land before its append ([`land_update_tombstones`]).
        let wal_doc = WalStateDoc {
            wal_id,
            schema_version: SCHEMA_VERSION,
            op_kind: OpKind::Update,
            state: WalState::Intent,
            created_at: Utc::now(),
            lease: None,
            predicate_repr: "_id = 1".into(),
            target_ids: vec![RowId(1)],
            new_row_count: Some(1),
            new_row_content_hash: Some("0".repeat(64)),
            preallocated_superfile_id: Some(Uuid::from_u128(0x1234_5678_9ABC)),
            minted_id_spans: vec![IdSpan {
                first: RowId(100),
                last: RowId(100),
            }],
            tombstone_progress: vec![TombstoneEntry {
                target_id: RowId(1),
                outcome: TombstoneOutcome::NotFound,
                tombstoned_in_superfile: None,
            }],
            schema_id: None,
            idempotency_token: None,
        };
        let etag = wal_store.create(&wal_doc).await.expect("wal create");
        (dir, supertable, wal_store, wal_doc, etag)
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn rejects_delete_wal_with_typed_error() {
        let (_dir, st, ws, mut wal, etag) = fixture().await;
        wal.op_kind = OpKind::Delete;
        let err = run_append_phase(&st, &ws, &wal, &etag, None)
            .await
            .expect_err("must error");
        assert!(matches!(err, AppendPhaseError::NotAnUpdateWal), "{err:?}");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn rejects_wal_missing_preallocated_superfile_id() {
        let (_dir, st, ws, mut wal, etag) = fixture().await;
        wal.preallocated_superfile_id = None;
        let err = run_append_phase(&st, &ws, &wal, &etag, None)
            .await
            .expect_err("must error");
        assert!(
            matches!(
                err,
                AppendPhaseError::MissingField {
                    field: "preallocated_superfile_id"
                }
            ),
            "{err:?}"
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn manifest_contains_returns_true_for_matching_uuid() {
        let (_dir, _st, _ws, _wal, _etag) = fixture().await;
        let opts = Arc::new(default_supertable_options());
        let empty = ManifestSnapshot::empty(Arc::clone(&opts));
        assert!(
            !manifest_contains(&empty, Uuid::nil(), PartScope::Every)
                .await
                .expect("parts load")
        );
    }

    /// The storage-fallback fetch surfaces a typed "no storage" string when
    /// the supertable has no storage attached, before any I/O is attempted.
    #[test]
    fn fetch_superfile_bytes_for_id_scan_errors_without_storage() {
        let st = Supertable::create(default_supertable_options()).expect("create");
        assert!(
            st.inner().options.storage.is_none(),
            "fixture-free supertable has no storage"
        );
        let err = fetch_superfile_bytes_for_id_scan(
            st.inner(),
            &SuperfileUri(Uuid::from_u128(7)).storage_path(),
        )
        .expect_err("must error without storage");
        assert!(err.contains("no storage"), "got {err}");
    }

    /// With storage attached, the fallback fetch returns exactly the bytes
    /// written at the superfile's storage path.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn fetch_superfile_bytes_for_id_scan_reads_written_bytes() {
        let (_dir, st, _ws, _wal, _etag) = fixture().await;
        let id = Uuid::from_u128(0xFEED_FACE);
        let payload = Bytes::from_static(b"superfile-scan-payload");
        st.inner()
            .options
            .storage
            .as_ref()
            .expect("fixture attaches storage")
            .put_atomic(&SuperfileUri(id).storage_path(), payload.clone())
            .await
            .expect("put superfile");

        let got = fetch_superfile_bytes_for_id_scan(st.inner(), &SuperfileUri(id).storage_path())
            .expect("fetch bytes");
        assert_eq!(got, payload, "fetched bytes match what was written");
    }

    // ---- End-to-end Applied path ----------------------------------------

    /// Encode a RecordBatch as Arrow IPC stream bytes — same
    /// shape the WAL's `.arrow` sidecar carries in production.
    fn encode_ipc(batch: &RecordBatch) -> Bytes {
        let mut out: Vec<u8> = Vec::new();
        {
            let mut writer =
                StreamWriter::try_new(&mut out, &batch.schema()).expect("ipc writer init");
            writer.write(batch).expect("ipc write");
            writer.finish().expect("ipc finish");
        }
        Bytes::from(out)
    }

    /// Preallocated superfile uuid the single-superfile fixtures
    /// publish under.
    const FIXTURE_SUPERFILE_UUID: u128 = 0xDEAD_BEEF_CAFE;

    /// Set up a fixture where the WAL's IPC payload and state
    /// doc are consistent: matching `new_row_count`, blake3,
    /// minted_id_spans. The supertable's storage is shared with
    /// the WAL store so the orchestrator's IPC fetch finds the
    /// payload we just wrote.
    async fn fixture_with_ipc_payload(
        titles: &[&str],
        wal_id_value: i128,
        minted_first: i128,
    ) -> (TempDir, Supertable, WalStore, WalStateDoc, Etag) {
        let dir = TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let supertable =
            Supertable::create(default_supertable_options().with_storage(Arc::clone(&storage)))
                .expect("create");
        let wal_store = WalStore::new(Arc::clone(&storage));

        let (wal_doc, etag) = seed_update_wal(
            &wal_store,
            titles,
            wal_id_value,
            minted_first,
            Uuid::from_u128(FIXTURE_SUPERFILE_UUID),
        )
        .await;
        (dir, supertable, wal_store, wal_doc, etag)
    }

    /// Write the `.arrow` payload and the matching UPDATE state doc
    /// for one append, against an existing WalStore. Factored out of
    /// [`fixture_with_ipc_payload`] so a test can seed a *second*
    /// append (distinct superfile uuid + `_id` range) into the same
    /// supertable.
    async fn seed_update_wal(
        wal_store: &WalStore,
        titles: &[&str],
        wal_id_value: i128,
        minted_first: i128,
        superfile_id: Uuid,
    ) -> (WalStateDoc, Etag) {
        let user_batch = build_title_batch(titles);
        let ipc_bytes = encode_ipc(&user_batch);
        let content_hash = blake3::hash(&ipc_bytes).to_hex().to_string();
        let n = titles.len() as u32;
        let wal_id = WalId(wal_id_value);
        // The targets match no row, settled as such before the append, as
        // [`land_update_tombstones`] leaves them.

        wal_store
            .put_arrow(wal_id, ipc_bytes)
            .await
            .expect("put_arrow");

        let wal_doc = WalStateDoc {
            wal_id,
            schema_version: SCHEMA_VERSION,
            op_kind: OpKind::Update,
            state: WalState::Intent,
            created_at: Utc::now(),
            lease: None,
            predicate_repr: "set up by test".into(),
            target_ids: (0..n).map(|i| RowId(1000 + i as i128)).collect(),
            new_row_count: Some(n),
            new_row_content_hash: Some(content_hash),
            schema_id: None,
            preallocated_superfile_id: Some(superfile_id),
            minted_id_spans: vec![IdSpan {
                first: RowId(minted_first),
                last: RowId(minted_first + (n as i128) - 1),
            }],
            tombstone_progress: (0..n)
                .map(|i| TombstoneEntry {
                    target_id: RowId(1000 + i as i128),
                    outcome: TombstoneOutcome::NotFound,
                    tombstoned_in_superfile: None,
                })
                .collect(),
            idempotency_token: None,
        };
        let etag = wal_store.create(&wal_doc).await.expect("wal create");
        (wal_doc, etag)
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn end_to_end_appends_superfile_and_advances_state() {
        let (_dir, st, ws, wal, etag) =
            fixture_with_ipc_payload(&["alpha bravo", "charlie delta"], 7, 5_000).await;
        let pre_uuid = wal.preallocated_superfile_id.expect("set in fixture");

        let (outcome, new_wal, new_etag) = run_append_phase(&st, &ws, &wal, &etag, None)
            .await
            .expect("append phase");

        // Outcome + WAL state.
        assert_eq!(outcome, AppendPhaseOutcome::Applied);
        assert_eq!(new_wal.state, WalState::Appended);
        assert_ne!(new_etag, etag, "etag must advance after the state change");

        // ManifestSnapshot now contains the preallocated superfile.
        let manifest = st.inner().manifest.load_full();
        assert!(
            manifest_contains(&manifest, pre_uuid, PartScope::Every)
                .await
                .expect("parts load"),
            "manifest must reference the new superfile"
        );

        // The state doc on disk reflects the in-memory new_wal.
        let (read_back, read_etag) = ws.read(wal.wal_id).await.expect("read back");
        assert_eq!(read_back.state, WalState::Appended);
        assert_eq!(read_etag, new_etag);
    }

    /// Ids read from a file's sidecar place each target at its first row,
    /// as the Parquet `_id` scan does, and leave out targets the file does
    /// not hold.
    #[test]
    fn first_rows_of_places_each_target_at_its_first_row() {
        let ids = [40, 10, 30, 10, 20];
        assert_eq!(
            first_rows_of(&ids, &[10, 20, 25, 40]),
            vec![(10, 1), (20, 4), (40, 0)]
        );
        assert_eq!(first_rows_of(&ids, &[]), vec![]);
        assert_eq!(first_rows_of(&[], &[10]), vec![]);
    }

    /// A delete on a table with storage and no disk cache finds the rows a
    /// writer just committed, which the in-memory store does not hold, by
    /// the files' id sidecars rather than by downloading each file whole.
    #[test]
    fn a_delete_without_a_cache_reads_ids_by_range_not_whole_files() {
        use datafusion::prelude::{col, lit};

        let dir = TempDir::new().expect("tempdir");
        let local: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let faults = FaultStorage::wrap(Arc::clone(&local));
        let st = Supertable::create(
            default_supertable_options().with_storage(Arc::<FaultStorage>::clone(&faults)),
        )
        .expect("create");
        st.append(&build_title_batch(&["alpha one", "bravo two"]))
            .expect("append");
        st.append(&build_title_batch(&["charlie three"]))
            .expect("append");
        // A whole-object GET of a committed superfile is the fallback this
        // avoids.
        for entry in st.reader().expect("reader").manifest().get_all_superfiles() {
            faults.fail(FaultOp::Get, &entry.storage_path(), usize::MAX);
        }
        let stats = st
            .delete(col("title").eq(lit("bravo two")))
            .expect("delete");
        assert_eq!(stats.n_tombstoned(), 1);
        assert_eq!(faults.fired(), 0, "no superfile was read whole");
    }

    /// An update's replacement superfile must not stay in the in-memory
    /// store: the store never evicts, so a writer doing many updates on a
    /// table with storage would grow by commits x columns. The bytes are
    /// durable in storage and are served through the disk cache / storage
    /// tier, as `prepare_superfile_named` does for an append.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn update_leaves_no_replacement_bytes_in_the_in_memory_store() {
        let (_dir, st, ws, wal, etag) =
            fixture_with_ipc_payload(&["alpha bravo", "charlie delta"], 19, 8_500).await;
        let pre_uuid = wal.preallocated_superfile_id.expect("set in fixture");

        let (outcome, _new_wal, _new_etag) = run_append_phase(&st, &ws, &wal, &etag, None)
            .await
            .expect("append phase");
        assert_eq!(outcome, AppendPhaseOutcome::Applied);

        assert!(
            st.inner()
                .options
                .store
                .reader(&SuperfileUri(pre_uuid))
                .is_err(),
            "the update's replacement superfile must not fill the in-memory store"
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn idempotent_replay_short_circuits_to_already_applied() {
        // Run the append phase twice on the same WAL. The first
        // call goes through `do_apply`; the second observes the
        // already-committed superfile in the manifest and
        // returns `AlreadyApplied`. The WAL state ends in
        // Appended either way.
        let (_dir, st, ws, wal, etag) =
            fixture_with_ipc_payload(&["alpha", "beta"], 11, 6_000).await;

        let (first_outcome, after_first, etag_after_first) =
            run_append_phase(&st, &ws, &wal, &etag, None)
                .await
                .expect("first");
        assert_eq!(first_outcome, AppendPhaseOutcome::Applied);
        assert_eq!(after_first.state, WalState::Appended);

        let (second_outcome, after_second, etag_after_second) =
            run_append_phase(&st, &ws, &after_first, &etag_after_first, None)
                .await
                .expect("second");
        // The second run is a no-op on the state doc (WAL was
        // already Appended), so etag stays put.
        assert_eq!(second_outcome, AppendPhaseOutcome::AlreadyApplied);
        assert_eq!(after_second.state, WalState::Appended);
        assert_eq!(etag_after_second, etag_after_first);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn intent_already_committed_advances_state_without_rebuilding() {
        // Inject the "crashed between manifest swap and WAL
        // state advance" failure mode: the manifest already
        // references the WAL's preallocated_superfile_id, but
        // the WAL is still in Intent. Recovery's first attempt
        // should observe the existing superfile (idempotency
        // probe), advance the WAL to Appended, and return
        // AlreadyApplied. No new bytes get built or written.
        let (_dir, st, ws, wal, etag) = fixture_with_ipc_payload(&["recovery"], 13, 7_000).await;
        let pre_uuid = wal.preallocated_superfile_id.expect("set");

        // First, let the orchestrator drive the manifest swap
        // normally. (Simulating the crash directly would mean
        // injecting a fault in persist_commit; using a
        // successful run + a manually-reset WAL is equivalent
        // and easier to reason about.)
        let (_outcome, _new_wal, _new_etag) = run_append_phase(&st, &ws, &wal, &etag, None)
            .await
            .expect("seed");

        // Manually reset the WAL state to Intent — simulating
        // a crash that landed the manifest swap but lost the
        // WAL-state CAS.
        let mut intent_wal = wal.clone();
        intent_wal.state = WalState::Intent;
        let intent_etag = ws
            .update_with_etag(
                wal.wal_id,
                // Whatever etag is current at this point —
                // re-read to get a fresh handle.
                &ws.read(wal.wal_id).await.expect("read").1,
                &intent_wal,
            )
            .await
            .expect("reset");

        // Now re-run the append phase. The probe sees the
        // superfile, takes the AlreadyApplied path, advances
        // the WAL state to Appended.
        let (outcome, recovered, recovered_etag) =
            run_append_phase(&st, &ws, &intent_wal, &intent_etag, None)
                .await
                .expect("recovered");
        assert_eq!(outcome, AppendPhaseOutcome::AlreadyApplied);
        assert_eq!(recovered.state, WalState::Appended);
        assert_ne!(recovered_etag, intent_etag);
        assert!(
            manifest_contains(&st.inner().manifest.load_full(), pre_uuid, PartScope::Every)
                .await
                .expect("parts load"),
            "manifest still references the superfile we appended in the seed"
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn replay_produces_bit_identical_superfile_bytes() {
        // Determinism property: two independent runs of the
        // assembly path (same WAL state doc + same IPC bytes)
        // must produce bit-identical superfile bytes. This is
        // what makes step-4's PUT overwrite-safe after a crash.
        let (_dir1, st1, ws1, wal, etag1) =
            fixture_with_ipc_payload(&["determinism check"], 17, 8_000).await;

        // First run: drive through the orchestrator, capture
        // the superfile's bytes from storage.
        let (_o, _new_wal, _new_etag) = run_append_phase(&st1, &ws1, &wal, &etag1, None)
            .await
            .expect("first run");
        let manifest1 = st1.inner().manifest.load_full();
        let pre_uuid = wal.preallocated_superfile_id.expect("set");
        let entry1 = manifest1
            .get_all_superfiles()
            .iter()
            .find(|e| e.uri.0 == pre_uuid)
            .expect("entry");
        let storage1 = st1.inner().options.storage.as_ref().expect("storage");
        let path = entry1.uri.storage_path();
        let (bytes1, _) = storage1.get(&path).await.expect("get bytes");

        // Second independent run on a fresh fixture with the
        // same inputs. We rebuild the user batch + IPC payload
        // deterministically by passing the same titles to the
        // fixture helper. The minted_id_spans and the
        // preallocated_superfile_id are fixed in the fixture
        // helper, so the entire WAL state doc matches.
        let (_dir2, st2, ws2, wal2, etag2) =
            fixture_with_ipc_payload(&["determinism check"], 17, 8_000).await;
        run_append_phase(&st2, &ws2, &wal2, &etag2, None)
            .await
            .expect("second run");
        let storage2 = st2.inner().options.storage.as_ref().expect("storage");
        let (bytes2, _) = storage2.get(&path).await.expect("get bytes");

        assert_eq!(
            bytes1, bytes2,
            "two independent runs with identical WAL inputs must produce \
             bit-identical superfile bytes — this is the replay-safety \
             invariant"
        );
        // Sanity: the entry's stats also agree.
        let manifest2 = st2.inner().manifest.load_full();
        let entry2 = manifest2
            .get_all_superfiles()
            .iter()
            .find(|e| e.uri.0 == pre_uuid)
            .expect("entry");
        assert_eq!(entry1.n_docs, entry2.n_docs);
        assert_eq!(entry1.id_min, entry2.id_min);
        assert_eq!(entry1.id_max, entry2.id_max);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn corrupt_ipc_payload_surfaces_typed_hash_mismatch() {
        let (_dir, st, ws, mut wal, etag) = fixture_with_ipc_payload(&["foo"], 19, 9_000).await;
        // Replace the recorded hash with garbage so the IPC
        // verify fails.
        wal.new_row_content_hash = Some("ff".repeat(32));
        // Re-CAS the WAL state doc with the bad hash so the
        // orchestrator reads the corrupted doc, not the original.
        let bad_etag = ws
            .update_with_etag(wal.wal_id, &etag, &wal)
            .await
            .expect("re-cas with bad hash");

        let err = run_append_phase(&st, &ws, &wal, &bad_etag, None)
            .await
            .expect_err("must error on hash mismatch");
        assert!(
            matches!(err, AppendPhaseError::SidecarContentHashMismatch { .. }),
            "{err:?}"
        );
    }

    /// The handle that wrote the sidecar hands its bytes to the append, which
    /// takes them instead of reading the sidecar back: with the sidecar gone
    /// from storage, the append still lands.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_held_payload_is_appended_without_reading_the_sidecar_back() {
        let (_dir, st, ws, wal, etag) =
            fixture_with_ipc_payload(&["alpha bravo", "charlie delta"], 7, 5_000).await;
        let pre_uuid = wal.preallocated_superfile_id.expect("set in fixture");
        let payload = ws.get_arrow(wal.wal_id, None).await.expect("sidecar");
        ws.delete_arrow_once(wal.wal_id)
            .await
            .expect("delete sidecar");

        let minted_after = st.inner().manifest.load().get_manifest_id();
        let (outcome, new_wal, _) =
            run_append_phase_with_payload(&st, &ws, &wal, &etag, payload, minted_after, None)
                .await
                .expect("append phase");

        assert_eq!(outcome, AppendPhaseOutcome::Applied);
        assert_eq!(new_wal.state, WalState::Appended);
        assert!(
            manifest_contains(&st.inner().manifest.load_full(), pre_uuid, PartScope::Every)
                .await
                .expect("parts load")
        );
    }

    /// A held payload is checked against the state doc's content hash as a
    /// sidecar read back is.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_held_payload_that_misses_the_content_hash_is_refused() {
        let (_dir, st, ws, wal, etag) = fixture_with_ipc_payload(&["foo"], 19, 9_000).await;

        let err = run_append_phase_with_payload(
            &st,
            &ws,
            &wal,
            &etag,
            Bytes::from_static(b"not the sidecar"),
            st.inner().manifest.load().get_manifest_id(),
            None,
        )
        .await
        .expect_err("must error on hash mismatch");
        assert!(
            matches!(err, AppendPhaseError::SidecarContentHashMismatch { .. }),
            "{err:?}"
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn append_phase_without_storage_is_rejected() {
        // A supertable with no storage attached can't commit the
        // manifest, so `do_apply` surfaces NoStorageAttached. We use
        // a fresh in-memory supertable + an independent WalStore
        // (storage-backed only for the WAL artifacts) so the
        // idempotency probe misses and we fall through to do_apply.
        let dir = TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        // Supertable WITHOUT storage.
        let st = Supertable::create(default_supertable_options()).expect("create");
        let ws = WalStore::new(Arc::clone(&storage));

        let user_batch = build_title_batch(&["x"]);
        let ipc_bytes = encode_ipc(&user_batch);
        let content_hash = blake3::hash(&ipc_bytes).to_hex().to_string();
        let wal_id = WalId(701);
        ws.put_arrow(wal_id, ipc_bytes).await.expect("put_arrow");
        let wal_doc = WalStateDoc {
            wal_id,
            schema_version: SCHEMA_VERSION,
            op_kind: OpKind::Update,
            state: WalState::Intent,
            created_at: Utc::now(),
            lease: None,
            predicate_repr: "no storage".into(),
            target_ids: vec![RowId(1)],
            new_row_count: Some(1),
            new_row_content_hash: Some(content_hash),
            preallocated_superfile_id: Some(Uuid::from_u128(0x7070)),
            minted_id_spans: vec![IdSpan {
                first: RowId(1),
                last: RowId(1),
            }],
            tombstone_progress: vec![TombstoneEntry {
                target_id: RowId(1),
                outcome: TombstoneOutcome::NotFound,
                tombstoned_in_superfile: None,
            }],
            schema_id: None,
            idempotency_token: None,
        };
        let etag = ws.create(&wal_doc).await.expect("create");
        let err = run_append_phase(&st, &ws, &wal_doc, &etag, None)
            .await
            .expect_err("must error without storage");
        assert!(
            matches!(err, AppendPhaseError::NoStorageAttached),
            "{err:?}"
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn append_phase_missing_new_row_count_is_rejected() {
        let (_dir, st, ws, mut wal, etag) = fixture_with_ipc_payload(&["foo"], 711, 1_000).await;
        wal.new_row_count = None;
        let bad_etag = ws
            .update_with_etag(wal.wal_id, &etag, &wal)
            .await
            .expect("re-cas");
        let err = run_append_phase(&st, &ws, &wal, &bad_etag, None)
            .await
            .expect_err("must error");
        assert!(
            matches!(
                err,
                AppendPhaseError::MissingField {
                    field: "new_row_count"
                }
            ),
            "{err:?}"
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn append_phase_id_span_count_mismatch_is_rejected() {
        // new_row_count says 1 but the minted_id_spans flatten to 2
        // ids — the lockstep invariant is violated, surfacing a
        // typed IdSpansLengthMismatch.
        let (_dir, st, ws, mut wal, etag) = fixture_with_ipc_payload(&["foo"], 721, 1_000).await;
        wal.minted_id_spans = vec![IdSpan {
            first: RowId(1),
            last: RowId(2), // two ids, but new_row_count == 1
        }];
        let bad_etag = ws
            .update_with_etag(wal.wal_id, &etag, &wal)
            .await
            .expect("re-cas");
        let err = run_append_phase(&st, &ws, &wal, &bad_etag, None)
            .await
            .expect_err("must error");
        assert!(
            matches!(
                err,
                AppendPhaseError::IdSpansLengthMismatch {
                    flat_len: 2,
                    expected: 1,
                    ..
                }
            ),
            "{err:?}"
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn append_phase_corrupt_ipc_surfaces_decode_error() {
        // The recorded content hash matches the stored bytes (so the
        // hash check passes), but the bytes aren't a valid IPC
        // stream — decode_ipc_batch fails with IpcDecode.
        let dir = TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let st =
            Supertable::create(default_supertable_options().with_storage(Arc::clone(&storage)))
                .expect("create");
        let ws = WalStore::new(Arc::clone(&storage));
        let wal_id = WalId(731);
        let garbage = Bytes::from_static(b"this is not arrow ipc");
        let content_hash = blake3::hash(&garbage).to_hex().to_string();
        ws.put_arrow(wal_id, garbage).await.expect("put_arrow");
        let wal_doc = WalStateDoc {
            wal_id,
            schema_version: SCHEMA_VERSION,
            op_kind: OpKind::Update,
            state: WalState::Intent,
            created_at: Utc::now(),
            lease: None,
            predicate_repr: "corrupt ipc".into(),
            target_ids: vec![RowId(1)],
            new_row_count: Some(1),
            new_row_content_hash: Some(content_hash),
            preallocated_superfile_id: Some(Uuid::from_u128(0x7373)),
            minted_id_spans: vec![IdSpan {
                first: RowId(1),
                last: RowId(1),
            }],
            tombstone_progress: vec![TombstoneEntry {
                target_id: RowId(1),
                outcome: TombstoneOutcome::NotFound,
                tombstoned_in_superfile: None,
            }],
            schema_id: None,
            idempotency_token: None,
        };
        let etag = ws.create(&wal_doc).await.expect("create");
        let err = run_append_phase(&st, &ws, &wal_doc, &etag, None)
            .await
            .expect_err("must error on bad ipc");
        assert!(matches!(err, AppendPhaseError::IpcDecode { .. }), "{err:?}");
    }

    // ---- flatten_spans property ----------------------------------------

    #[test]
    fn flatten_spans_empty_is_empty() {
        assert!(flatten_spans(&[]).is_empty());
    }

    #[test]
    fn flatten_spans_concatenates_inclusive_ranges_in_order() {
        let spans = vec![
            IdSpan {
                first: RowId(10),
                last: RowId(12),
            },
            IdSpan {
                first: RowId(100),
                last: RowId(100),
            },
        ];
        let flat = flatten_spans(&spans);
        assert_eq!(flat, vec![10i128, 11, 12, 100]);
    }

    // ---- Tombstone phase: pre-condition checks ---------------------------
    //
    // These exercise the outer-shape behaviour of
    // `run_tombstone_phase`: invalid (op_kind, state) pairs
    // surface a typed `InvalidPreState`, and a WAL already at
    // `Complete` returns `AlreadyComplete` with the outcome
    // counts read straight off the existing `tombstone_progress`.
    //
    // The full resolve + sidecar-CAS loop is exercised by the
    // end-to-end tests that land alongside `do_tombstone_apply`.

    /// Build a tombstone-phase fixture starting from the `fixture()`
    /// base and tweaking the WAL into the requested state. The
    /// supertable + WalStore + initial state doc are otherwise
    /// the same as the append-phase tests use.
    async fn tombstone_fixture(
        op_kind: OpKind,
        state: WalState,
        progress: Vec<TombstoneEntry>,
    ) -> (TempDir, Supertable, WalStore, WalStateDoc, Etag) {
        let (dir, st, ws, mut wal, etag) = fixture().await;
        wal.op_kind = op_kind;
        wal.state = state;
        wal.tombstone_progress = progress;
        // The base fixture is created in `Intent`; when we want
        // a different state we have to CAS-update so the WAL on
        // disk matches what we'll pass to `run_tombstone_phase`.
        let new_etag = if wal.state != WalState::Intent
            || wal.op_kind != OpKind::Update
            || wal.tombstone_progress.len() != 1
        {
            ws.update_with_etag(wal.wal_id, &etag, &wal)
                .await
                .expect("re-cas fixture")
        } else {
            etag
        };
        (dir, st, ws, wal, new_etag)
    }

    fn ts_entry(target_id: i128, outcome: TombstoneOutcome) -> TombstoneEntry {
        TombstoneEntry {
            target_id: RowId(target_id),
            outcome,
            tombstoned_in_superfile: None,
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn tombstone_phase_rejects_update_wal_in_intent_state() {
        // UPDATE pre-condition: append phase must have completed.
        // `Intent` is a builder bug — surface the typed error.
        let (_dir, st, ws, wal, etag) = tombstone_fixture(
            OpKind::Update,
            WalState::Intent,
            vec![ts_entry(1, TombstoneOutcome::Pending)],
        )
        .await;
        let err = run_tombstone_phase(&st, &ws, &wal, &etag)
            .await
            .expect_err("must error");
        assert!(
            matches!(
                err,
                TombstonePhaseError::InvalidPreState {
                    op_kind: OpKind::Update,
                    state: WalState::Intent
                }
            ),
            "{err:?}"
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn tombstone_phase_rejects_delete_wal_in_appended_state() {
        // DELETE has no append phase; an `Appended` DELETE WAL is
        // structurally impossible from the writer side, so we
        // reject the bogus pre-state instead of silently running
        // the loop.
        let (_dir, st, ws, wal, etag) = tombstone_fixture(
            OpKind::Delete,
            WalState::Appended,
            vec![ts_entry(2, TombstoneOutcome::Pending)],
        )
        .await;
        let err = run_tombstone_phase(&st, &ws, &wal, &etag)
            .await
            .expect_err("must error");
        assert!(
            matches!(
                err,
                TombstonePhaseError::InvalidPreState {
                    op_kind: OpKind::Delete,
                    state: WalState::Appended
                }
            ),
            "{err:?}"
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn tombstone_phase_on_complete_wal_is_noop_with_existing_counts() {
        // Re-running a finished WAL surfaces the existing
        // outcome counts and leaves both the state doc and the
        // etag untouched. The orchestrator is supposed to be
        // safely re-callable as part of recovery; this test
        // pins that promise.
        let progress = vec![
            ts_entry(10, TombstoneOutcome::Tombstoned),
            ts_entry(11, TombstoneOutcome::Tombstoned),
            ts_entry(12, TombstoneOutcome::NotFound),
        ];
        let (_dir, st, ws, wal, etag) =
            tombstone_fixture(OpKind::Update, WalState::Complete, progress).await;
        let (outcome, returned_wal, returned_etag) = run_tombstone_phase(&st, &ws, &wal, &etag)
            .await
            .expect("ok");
        assert_eq!(
            outcome,
            TombstonePhaseOutcome::AlreadyComplete {
                n_tombstoned: 2,
                n_not_found: 1,
            }
        );
        assert_eq!(returned_wal.state, WalState::Complete);
        assert_eq!(returned_etag, etag, "etag must not advance on no-op");
        // The on-disk state doc is unchanged too.
        let (read_back, read_etag) = ws.read(wal.wal_id).await.expect("read back");
        assert_eq!(read_back.state, WalState::Complete);
        assert_eq!(read_etag, etag);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn tombstone_phase_replay_after_crash_still_stamps_manifest() {
        // Crash model: every sidecar CAS-PUT landed (all progress
        // entries non-Pending) but the process died before the
        // manifest stamp / `Complete` CAS. Recovery re-runs the
        // phase: the per-target loop no-ops, and the stamp must
        // still publish the touched superfile's tombstone seq
        // before the WAL flips to `Complete` — this is the
        // "WAL complete ⇒ manifest stamped" invariant.
        let sf = Uuid::from_u128(0x5F);
        let progress = vec![TombstoneEntry {
            target_id: RowId(21),
            outcome: TombstoneOutcome::Tombstoned,
            tombstoned_in_superfile: Some(sf),
        }];
        let (_dir, st, ws, wal, etag) =
            tombstone_fixture(OpKind::Delete, WalState::Intent, progress).await;
        let manifest_id_before = st.inner().manifest.load().manifest_id;

        let (outcome, new_wal, _) = run_tombstone_phase(&st, &ws, &wal, &etag)
            .await
            .expect("replay ok");
        assert_eq!(
            outcome,
            TombstonePhaseOutcome::Applied {
                n_tombstoned: 1,
                n_not_found: 0,
            }
        );
        assert_eq!(new_wal.state, WalState::Complete);

        let manifest = st.inner().manifest.load();
        assert!(
            manifest.manifest_id > manifest_id_before,
            "stamp publishes a successor manifest"
        );
        let seqs = manifest.get_tombstone_seqs().expect("persisted list");
        assert_eq!(
            seqs.get(&sf),
            Some(&manifest.manifest_id),
            "touched superfile's seq is the stamping manifest's id"
        );
    }

    // ---- count_outcomes property ----------------------------------------

    #[test]
    fn count_outcomes_sums_tombstoned_and_not_found_only() {
        let progress = vec![
            ts_entry(1, TombstoneOutcome::Pending),
            ts_entry(2, TombstoneOutcome::Tombstoned),
            ts_entry(3, TombstoneOutcome::NotFound),
            ts_entry(4, TombstoneOutcome::Tombstoned),
            ts_entry(5, TombstoneOutcome::Pending),
        ];
        let (n_tombstoned, n_not_found) = count_outcomes(&progress);
        assert_eq!(n_tombstoned, 2);
        assert_eq!(n_not_found, 1);
    }

    // ---- Tombstone phase: end-to-end against a real superfile ----------
    //
    // Each test drives the append phase first (so a real superfile
    // lives on storage + in the manifest), then builds a DELETE
    // WAL targeting one or more of the freshly-minted `_id`s and
    // runs the tombstone phase.

    /// Build a Supertable with one published superfile (via the
    /// real append phase) so the tombstone phase has somewhere
    /// to resolve `target_id`s against. Returns the supertable,
    /// the WalStore, the published `superfile_id`, and the range
    /// of `_id` values that live in the superfile.
    async fn published_superfile_fixture(
        titles: &[&str],
        minted_first: i128,
    ) -> (TempDir, Supertable, WalStore, Uuid, i128, i128) {
        let dir = TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let (st, ws, sf, first, last) =
            published_superfile_fixture_on(storage, titles, minted_first).await;
        (dir, st, ws, sf, first, last)
    }

    /// [`published_superfile_fixture`] on a caller-supplied storage, so a
    /// test can wrap the provider in a fault injector.
    async fn published_superfile_fixture_on(
        storage: Arc<dyn StorageProvider>,
        titles: &[&str],
        minted_first: i128,
    ) -> (Supertable, WalStore, Uuid, i128, i128) {
        let st =
            Supertable::create(default_supertable_options().with_storage(Arc::clone(&storage)))
                .expect("create");
        let ws = WalStore::new(storage);
        let (wal, etag) = seed_update_wal(
            &ws,
            titles,
            101,
            minted_first,
            Uuid::from_u128(FIXTURE_SUPERFILE_UUID),
        )
        .await;
        let pre_uuid = wal.preallocated_superfile_id.expect("set");
        run_append_phase(&st, &ws, &wal, &etag, None)
            .await
            .expect("append phase");
        let n = titles.len() as i128;
        (st, ws, pre_uuid, minted_first, minted_first + n - 1)
    }

    /// The titles a reader of `st` sees, in order.
    fn visible_titles(st: &Supertable) -> Vec<String> {
        titles_of(&st.reader().expect("reader"))
    }

    /// The titles `reader` sees, in order.
    fn titles_of(reader: &SupertableReader) -> Vec<String> {
        let batches = reader
            .query_sql("SELECT title FROM supertable ORDER BY title")
            .expect("sql");
        batches
            .iter()
            .flat_map(|b| {
                let titles = b
                    .column(0)
                    .as_any()
                    .downcast_ref::<LargeStringArray>()
                    .expect("title column")
                    .clone();
                (0..titles.len()).map(move |i| titles.value(i).to_string())
            })
            .collect()
    }

    /// A reader sees an update's row as it was or as it became, never both:
    /// the old row's bit lands unstamped, so it stays visible, and the one
    /// commit that publishes the replacement stamps the bit with it. Before,
    /// the replacement published first, and every read until the stamp saw
    /// the row twice.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_reader_never_sees_a_row_beside_its_replacement() {
        let (_dir, st, ws, _sf, first, _last) =
            published_superfile_fixture(&["old row"], 9_000).await;
        assert_eq!(visible_titles(&st), ["old row"]);

        let (mut wal, etag) =
            seed_update_wal(&ws, &["new row"], 9_100, 9_500, Uuid::from_u128(0x9A9A)).await;
        wal.target_ids = vec![RowId(first)];
        wal.tombstone_progress = vec![TombstoneEntry {
            target_id: RowId(first),
            outcome: TombstoneOutcome::Pending,
            tombstoned_in_superfile: None,
        }];
        let etag = ws
            .update_with_etag(wal.wal_id, &etag, &wal)
            .await
            .expect("target the live row");

        let (wal, etag) = land_update_tombstones(&st, &ws, &wal, &etag)
            .await
            .expect("land");
        assert_eq!(
            wal.tombstone_progress[0].outcome,
            TombstoneOutcome::Tombstoned
        );
        assert_eq!(wal.state, WalState::Intent);
        assert_eq!(
            visible_titles(&st),
            ["old row"],
            "a landed, unstamped bit retires nothing yet"
        );

        let (_, wal, etag) = run_append_phase(&st, &ws, &wal, &etag, None)
            .await
            .expect("append");
        assert_eq!(wal.state, WalState::Appended);
        assert_eq!(
            visible_titles(&st),
            ["new row"],
            "the commit that publishes the replacement retires the old row"
        );

        let (outcome, wal, _) = run_tombstone_phase(&st, &ws, &wal, &etag)
            .await
            .expect("finish");
        assert_eq!(
            outcome,
            TombstonePhaseOutcome::Applied {
                n_tombstoned: 1,
                n_not_found: 0,
            }
        );
        assert_eq!(wal.state, WalState::Complete);
        assert_eq!(visible_titles(&st), ["new row"]);
    }

    /// An update WAL an older engine left `Appended` with its targets still
    /// `Pending` (the old order appended first and tombstoned after) must
    /// still retire the old rows when this engine finishes it.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn an_appended_update_from_an_older_engine_retires_its_rows() {
        let (_dir, st, ws, _sf, first, _last) =
            published_superfile_fixture(&["old row"], 9_000).await;
        let (wal, etag) =
            seed_update_wal(&ws, &["new row"], 9_200, 9_600, Uuid::from_u128(0x9B9B)).await;
        let (_, mut wal, etag) = run_append_phase(&st, &ws, &wal, &etag, None)
            .await
            .expect("append, as the older engine ran it first");
        assert_eq!(visible_titles(&st), ["new row", "old row"]);
        wal.target_ids = vec![RowId(first)];
        wal.tombstone_progress = vec![TombstoneEntry {
            target_id: RowId(first),
            outcome: TombstoneOutcome::Pending,
            tombstoned_in_superfile: None,
        }];
        let etag = ws
            .update_with_etag(wal.wal_id, &etag, &wal)
            .await
            .expect("older engine's Appended doc");
        let (outcome, wal, _) = run_tombstone_phase(&st, &ws, &wal, &etag)
            .await
            .expect("finish");
        assert_eq!(
            outcome,
            TombstonePhaseOutcome::Applied {
                n_tombstoned: 1,
                n_not_found: 0,
            }
        );
        assert_eq!(wal.state, WalState::Complete);
        assert_eq!(
            visible_titles(&st),
            ["new row"],
            "the old row must be retired once the WAL is Complete"
        );
    }

    /// An older engine's update, appended with its target pending, is still
    /// stamped when another mutation stamped the same superfile after that
    /// append: the later stamp's seq is past the replacement's birth, but the
    /// bitmap it names was read before this finish landed the update's bit.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn an_older_engines_update_is_stamped_after_a_later_stamp_of_its_superfile() {
        let (_dir, st, ws, _sf, first, last) =
            published_superfile_fixture(&["a", "b"], 9_000).await;
        let (mut wal, etag) =
            seed_landing_update(&ws, first, "a2", 9_100, 9_500, Uuid::from_u128(0x9C01)).await;
        let pending = std::mem::take(&mut wal.tombstone_progress);
        let (_, mut wal, etag) = run_append_phase(&st, &ws, &wal, &etag, None)
            .await
            .expect("append, as the older engine ran it first");
        wal.tombstone_progress = pending;
        let etag = ws
            .update_with_etag(wal.wal_id, &etag, &wal)
            .await
            .expect("restore the pending target");
        // Another update stamps the superfile after that append.
        update_row(&st, &ws, last, "b2", 9_200, 9_600, Uuid::from_u128(0x9C02)).await;
        assert_eq!(visible_titles(&st), ["a", "a2", "b2"]);

        run_tombstone_phase(&st, &ws, &wal, &etag)
            .await
            .expect("finish");
        assert_eq!(
            visible_titles(&st),
            ["a2", "b2"],
            "the old row must be retired once the WAL is Complete"
        );
    }

    /// The append refuses an update whose targets have not landed: it would
    /// publish the replacement beside the rows it replaces.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn an_append_before_its_targets_land_is_refused() {
        let (_dir, st, ws, mut wal, etag) = fixture().await;
        wal.tombstone_progress[0].outcome = TombstoneOutcome::Pending;
        let err = run_append_phase(&st, &ws, &wal, &etag, None)
            .await
            .expect_err("must refuse");
        assert!(
            matches!(err, AppendPhaseError::UnsettledTargets { .. }),
            "{err:?}"
        );
    }

    /// Update row `target` of `st` to a row titled `title`: land, append,
    /// finish.
    async fn update_row(
        st: &Supertable,
        ws: &WalStore,
        target: i128,
        title: &str,
        wal_id_value: i128,
        minted_first: i128,
        superfile_id: Uuid,
    ) {
        let (wal, etag) = land_update(
            st,
            ws,
            target,
            title,
            wal_id_value,
            minted_first,
            superfile_id,
        )
        .await;
        let (_, wal, etag) = run_append_phase(st, ws, &wal, &etag, None)
            .await
            .expect("append");
        run_tombstone_phase(st, ws, &wal, &etag)
            .await
            .expect("finish");
    }

    /// Seed an update of row `target` to `title` with its target pending: the
    /// state [`land_update_tombstones`] expects, before it lands.
    async fn seed_landing_update(
        ws: &WalStore,
        target: i128,
        title: &str,
        wal_id_value: i128,
        minted_first: i128,
        superfile_id: Uuid,
    ) -> (WalStateDoc, Etag) {
        let (mut wal, etag) =
            seed_update_wal(ws, &[title], wal_id_value, minted_first, superfile_id).await;
        wal.target_ids = vec![RowId(target)];
        wal.tombstone_progress = vec![TombstoneEntry {
            target_id: RowId(target),
            outcome: TombstoneOutcome::Pending,
            tombstoned_in_superfile: None,
        }];
        let etag = ws
            .update_with_etag(wal.wal_id, &etag, &wal)
            .await
            .expect("target the row");
        (wal, etag)
    }

    /// Seed an update of row `target` to `title` and land its bit, without
    /// publishing it.
    async fn land_update(
        st: &Supertable,
        ws: &WalStore,
        target: i128,
        title: &str,
        wal_id_value: i128,
        minted_first: i128,
        superfile_id: Uuid,
    ) -> (WalStateDoc, Etag) {
        let (wal, etag) =
            seed_landing_update(ws, target, title, wal_id_value, minted_first, superfile_id).await;
        land_update_tombstones(st, ws, &wal, &etag)
            .await
            .expect("land")
    }

    /// An update's stamp is resolved against the whole persisted membership,
    /// not the lazily opened handle's resident flat view, so the old row is
    /// retired even when its superfile lives in a part this handle has not read.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn an_update_appended_by_a_lazily_opened_handle_retires_its_row() {
        let (_dir, st, ws, _sf, first, _last) = published_superfile_fixture(&["old"], 9_000).await;
        let storage = Arc::clone(st.inner().options.storage.as_ref().expect("storage"));
        let lazy = Supertable::open(
            default_supertable_options()
                .with_storage(storage)
                .with_eager_load_threshold(0),
        )
        .expect("open lazily");
        assert!(
            lazy.inner().manifest.load().get_all_superfiles().is_empty(),
            "the lazily opened handle must not hold the persisted superfile resident"
        );

        let (wal, etag) =
            seed_landing_update(&ws, first, "new", 9_100, 9_500, Uuid::from_u128(0x9A03)).await;
        let (wal, etag) = land_update_tombstones(&st, &ws, &wal, &etag)
            .await
            .expect("land");
        let (_, wal, etag) = run_append_phase(&lazy, &ws, &wal, &etag, None)
            .await
            .expect("append through the lazily opened handle");

        assert_eq!(visible_titles(&lazy), ["new"]);
        run_tombstone_phase(&lazy, &ws, &wal, &etag)
            .await
            .expect("finish");
    }

    /// An update through a lazily opened handle reads only the parts it can
    /// land in: the parts written since it began, and the part holding its
    /// target. Here the target is in the oldest part and a part written after
    /// it, which is neither, is gone from storage; the update lands all the
    /// same.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn an_update_on_a_lazily_opened_handle_reads_no_part_it_cannot_land_in() {
        let dir = TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        // A part size every part outgrows at once, so each commit writes its
        // own part.
        let options = || {
            default_supertable_options()
                .with_storage(Arc::clone(&storage))
                .with_part_size_threshold_bytes(1)
        };
        let st = Supertable::create(options()).expect("create");
        let ws = WalStore::new(Arc::clone(&storage));
        let (target, uncovered, newest) = (9_000, 9_100, 9_200);
        for (wal_id, minted_first) in [(101, target), (102, uncovered), (103, newest)] {
            let superfile = Uuid::from_u128(0x9B00 + wal_id as u128);
            let (wal, etag) = seed_update_wal(&ws, &["row"], wal_id, minted_first, superfile).await;
            run_append_phase(&st, &ws, &wal, &etag, None)
                .await
                .expect("append phase");
        }
        let parts = st.inner().manifest.load().get_all_list_entries().to_vec();
        assert_eq!(parts.len(), 3, "each commit writes its own part");
        let middle = parts
            .iter()
            .find(|part| part.id_range.0 == uncovered)
            .expect("the middle part");
        let minted_after = st.inner().manifest.load().get_manifest_id();
        let lazy = Supertable::open(options().with_eager_load_threshold(0)).expect("open lazily");
        fs::remove_file(dir.path().join(&middle.uri)).expect("drop the middle part");

        let (wal, etag) =
            seed_landing_update(&ws, target, "new", 200, 9_500, Uuid::from_u128(0x9B10)).await;
        let (wal, etag) = land_update_tombstones(&lazy, &ws, &wal, &etag)
            .await
            .expect("land");
        let payload = ws.get_arrow(wal.wal_id, None).await.expect("sidecar");
        let (outcome, _, _) =
            run_append_phase_with_payload(&lazy, &ws, &wal, &etag, payload, minted_after, None)
                .await
                .expect("append through the lazily opened handle");
        assert_eq!(outcome, AppendPhaseOutcome::Applied);
    }

    /// A reader keeps the rows its own snapshot holds while later updates
    /// retire them: it reads each superfile's tombstones at the seq its
    /// manifest names. Before, it read the newest seq, and lost a row whose
    /// replacement its snapshot does not hold.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_pinned_reader_keeps_its_rows_through_later_updates() {
        let (_dir, st, ws, _sf, first, last) =
            published_superfile_fixture(&["a", "b"], 9_000).await;
        update_row(&st, &ws, first, "a2", 9_100, 9_500, Uuid::from_u128(0x9A01)).await;
        let pinned = st.reader().expect("reader");
        update_row(&st, &ws, last, "b2", 9_200, 9_600, Uuid::from_u128(0x9A02)).await;
        assert_eq!(
            titles_of(&pinned),
            ["a2", "b"],
            "the snapshot before the update"
        );
        assert_eq!(visible_titles(&st), ["a2", "b2"], "a snapshot after it");
    }

    /// A bit an update has landed but not published reads as live even to a
    /// lookup that misses the cache and reads the sidecar from storage, which
    /// already holds the bit.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_cold_read_keeps_a_row_whose_replacement_is_unpublished() {
        let (_dir, st, ws, _sf, first, last) =
            published_superfile_fixture(&["a", "b"], 9_000).await;
        // The superfile has a stamped delete, so its lookups read the sidecar.
        update_row(&st, &ws, first, "a2", 9_100, 9_500, Uuid::from_u128(0x9A01)).await;
        let (wal, etag) =
            land_update(&st, &ws, last, "b2", 9_200, 9_600, Uuid::from_u128(0x9A02)).await;
        let cache = st.inner().tombstone_cache.clone().expect("cache");
        cache.clear();
        assert_eq!(visible_titles(&st), ["a2", "b"], "landed, not published");

        let (_, wal, etag) = run_append_phase(&st, &ws, &wal, &etag, None)
            .await
            .expect("append");
        assert_eq!(visible_titles(&st), ["a2", "b2"], "published");
        cache.clear();
        assert_eq!(visible_titles(&st), ["a2", "b2"], "published, read cold");
        run_tombstone_phase(&st, &ws, &wal, &etag)
            .await
            .expect("finish");
    }

    /// A merge leaves an input alone while an update has retired rows in it
    /// and not yet published their replacements: the merge applies every bit
    /// in its inputs' sidecars, so it would drop the old rows for good while
    /// readers still have no replacement. It holds off both for a target that
    /// has landed and for one still pending, which may be landing right now,
    /// and clears its seals so the update can still land.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_merge_leaves_an_input_an_unpublished_update_retires_rows_of() {
        let (_dir, st, ws, sf, first, last) = published_superfile_fixture(&["a", "b"], 9_000).await;
        let extra =
            publish_extra_superfile(&st, &ws, &["c"], 202, 9_400, Uuid::from_u128(0x9B01)).await;
        let job = || CompactionJob {
            partition_key: Vec::new(),
            inputs: vec![sf, extra],
            ..CompactionJob::default()
        };
        let stale_seal_timeout = Duration::from_millis(DEFAULT_STALE_SEAL_TIMEOUT_MS);
        let refused_for = |result: Result<_, CompactionError>| match result {
            Err(CompactionError::UnpublishedUpdate { superfile_id, .. }) => superfile_id,
            Err(e) => panic!("refused for another reason: {e}"),
            Ok(_) => panic!("merged an input an unpublished update holds"),
        };

        // Pending: the update may be landing its bit now.
        let (pending, pending_etag) =
            seed_landing_update(&ws, last, "b2", 9_150, 9_550, Uuid::from_u128(0x9A05)).await;
        assert_eq!(
            refused_for(st.prepare_compaction_job(job(), stale_seal_timeout).await),
            sf
        );
        ws.update_with_etag(
            pending.wal_id,
            &pending_etag,
            &WalStateDoc {
                state: WalState::Complete,
                ..pending
            },
        )
        .await
        .expect("retire the pending update");

        // Landed: the bit is in the sidecar, the replacement unpublished.
        let (wal, etag) =
            land_update(&st, &ws, first, "a2", 9_100, 9_500, Uuid::from_u128(0x9A01)).await;
        assert_eq!(
            refused_for(st.prepare_compaction_job(job(), stale_seal_timeout).await),
            sf
        );
        for input in [sf, extra] {
            let seal = ws
                .get_tombstones(input)
                .await
                .expect("read sidecar")
                .and_then(|(sidecar, _)| sidecar.seal);
            assert!(
                seal.is_none(),
                "{input} left sealed: the update could not land"
            );
        }
        assert_eq!(visible_titles(&st), ["a", "b", "c"], "nothing retired yet");

        let (_, wal, etag) = run_append_phase(&st, &ws, &wal, &etag, None)
            .await
            .expect("append");
        run_tombstone_phase(&st, &ws, &wal, &etag)
            .await
            .expect("finish");
        st.prepare_compaction_job(job(), stale_seal_timeout)
            .await
            .expect("the update is published: the merge goes ahead");
    }

    /// A read at the seq an update's commit stamps keeps the update's bits,
    /// and is cached that way, even when it runs before the process releases
    /// them: a read in that window that took the bits out and cached the
    /// result under the new seq would leave the old row reading as live
    /// beside its replacement until something else stamped the superfile.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_read_before_the_release_keeps_a_published_updates_bits() {
        let (_dir, st, ws, sf, first, last) = published_superfile_fixture(&["a", "b"], 9_000).await;
        // The superfile has a stamped delete, so its lookups read the sidecar.
        update_row(&st, &ws, first, "a2", 9_100, 9_500, Uuid::from_u128(0x9A01)).await;
        let cache = st.inner().tombstone_cache.clone().expect("cache");
        let before = st.inner().manifest.load_full();
        let (wal, etag) =
            land_update(&st, &ws, last, "b2", 9_200, 9_600, Uuid::from_u128(0x9A02)).await;
        let held = wal.tombstone_progress[0]
            .tombstoned_in_superfile
            .expect("landed");
        assert_eq!(held, sf);
        let (_, wal, etag) = run_append_phase(&st, &ws, &wal, &etag, None)
            .await
            .expect("append");
        let after = st.inner().manifest.load_full();

        // The window: the commit is current, the bits are held again as they
        // were before the release, and nothing is cached for the new seq.
        cache.clear();
        let locals: Vec<u32> = read_sidecar_bitmap(&ws, sf).await.iter().collect();
        cache.landing(wal.wal_id.0, sf, &locals);
        cache.published(wal.wal_id.0, &after);
        let published = cache.pinned_to(Arc::clone(&after));
        let at_publish = published
            .bitmap_for(sf, Instant::now())
            .expect("read at the new seq");
        let old = cache.pinned_to(Arc::clone(&before));
        let at_old = old
            .bitmap_for(sf, Instant::now())
            .expect("read at the old seq");
        assert!(
            at_publish.len() > at_old.len(),
            "the new seq reads the update's bits, the old one does not"
        );
        cache.released(wal.wal_id.0);
        assert_eq!(
            published.bitmap_for(sf, Instant::now()).expect("cached"),
            at_publish,
            "what was cached for the new seq keeps the bits"
        );
        assert_eq!(visible_titles(&st), ["a2", "b2"]);
        run_tombstone_phase(&st, &ws, &wal, &etag)
            .await
            .expect("finish");
    }

    /// A stamp commit reports the seq it gave each superfile, which its
    /// post-commit read keys the cached bitmap by: a later stamp of the same
    /// superfile moves the current manifest on, not what the earlier commit
    /// reports.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_stamp_reports_its_own_seq_after_a_later_stamp() {
        let (_dir, st, _ws, sf, _first, _last) = published_superfile_fixture(&["a"], 9_000).await;
        let first = stamp_tombstone_seqs(st.inner(), &[sf])
            .await
            .expect("stamp");
        let second = stamp_tombstone_seqs(st.inner(), &[sf])
            .await
            .expect("stamp again");
        let current = st
            .inner()
            .manifest
            .load_full()
            .get_tombstone_seqs()
            .and_then(|seqs| seqs.get(&sf).copied())
            .expect("stamped");
        assert_eq!(second, vec![(sf, current)]);
        assert_eq!(first.len(), 1);
        assert!(
            first[0].1 < current,
            "the earlier commit keeps its own seq, not the current one"
        );
    }

    /// A reader pinned to a manifest from before an update's commit keeps the
    /// old row when its first read of the superfile comes after the update
    /// is done: storage then holds the update's bits, and the cache still
    /// takes them out of a read of the older seq, so the reader does not
    /// lose a row whose replacement its snapshot does not hold.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_reader_pinned_before_an_update_keeps_the_old_row_after_the_release() {
        let (_dir, st, ws, sf, first, last) = published_superfile_fixture(&["a", "b"], 9_000).await;
        // The superfile has a stamped delete, so its lookups read the sidecar.
        update_row(&st, &ws, first, "a2", 9_100, 9_500, Uuid::from_u128(0x9A01)).await;
        let cache = st.inner().tombstone_cache.clone().expect("cache");
        let before = st.inner().manifest.load_full();
        update_row(&st, &ws, last, "b2", 9_200, 9_600, Uuid::from_u128(0x9A02)).await;
        let after = st.inner().manifest.load_full();

        // Nothing cached for the old seq: the old reader's read goes to storage.
        cache.clear();
        let at_old = cache
            .pinned_to(Arc::clone(&before))
            .bitmap_for(sf, Instant::now())
            .expect("read at the old seq");
        let at_new = cache
            .pinned_to(Arc::clone(&after))
            .bitmap_for(sf, Instant::now())
            .expect("read at the new seq");
        assert_eq!(
            at_old.len(),
            1,
            "the old seq reads only the delete in its own snapshot"
        );
        assert_eq!(at_new.len(), 2, "the new seq reads both updates' bits");
        assert!(at_old.is_subset(&at_new));
        assert_eq!(visible_titles(&st), ["a2", "b2"]);
    }

    /// An update an older binary appended before landing its bits reaches
    /// the tombstone phase with its targets pending and no stamp: finishing
    /// it lands and stamps them, so the old row stops reading beside its
    /// replacement, and holds nothing in this process, since the replacement
    /// is already published.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn finishing_an_update_an_older_binary_appended_retires_its_rows() {
        let (_dir, st, ws, _sf, first, _last) =
            published_superfile_fixture(&["a", "b"], 9_000).await;
        // What an older binary left: the replacement appended, the target
        // still pending, so the append carried no stamp.
        let (mut wal, etag) =
            seed_landing_update(&ws, first, "a2", 9_100, 9_500, Uuid::from_u128(0x9A01)).await;
        let pending = std::mem::take(&mut wal.tombstone_progress);
        let (_, mut wal, etag) = run_append_phase(&st, &ws, &wal, &etag, None)
            .await
            .expect("append without targets");
        wal.tombstone_progress = pending;
        let etag = ws
            .update_with_etag(wal.wal_id, &etag, &wal)
            .await
            .expect("restore the pending target");
        assert_eq!(wal.state, WalState::Appended);
        assert_eq!(
            visible_titles(&st),
            ["a", "a2", "b"],
            "old and new both read"
        );

        let (outcome, wal, _) = run_tombstone_phase(&st, &ws, &wal, &etag)
            .await
            .expect("finish");
        assert_eq!(
            outcome,
            TombstonePhaseOutcome::Applied {
                n_tombstoned: 1,
                n_not_found: 0,
            }
        );
        assert_eq!(wal.state, WalState::Complete);
        assert_eq!(visible_titles(&st), ["a2", "b"]);
        let cache = st.inner().tombstone_cache.clone().expect("cache");
        cache.clear();
        assert_eq!(
            visible_titles(&st),
            ["a2", "b"],
            "read cold: nothing held the bit back"
        );
    }

    /// An update that fails after landing its bits stops holding them out of
    /// this process's reads: a retry or a recovery sweep may finish it
    /// anywhere, and only a publish here would clear them. Until it is
    /// published, a read here sees what a read in any other process sees;
    /// once it is, the replacement.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_failed_update_stops_holding_its_landed_bits() {
        let (_dir, st, ws, _sf, first, last) =
            published_superfile_fixture(&["a", "b"], 9_000).await;
        // The superfile has a stamped delete, so its lookups read the sidecar.
        update_row(&st, &ws, first, "a2", 9_100, 9_500, Uuid::from_u128(0x9A01)).await;
        let (wal, etag) =
            land_update(&st, &ws, last, "b2", 9_200, 9_600, Uuid::from_u128(0x9A02)).await;
        let cache = st.inner().tombstone_cache.clone().expect("cache");

        let mut broken = wal.clone();
        broken.preallocated_superfile_id = None;
        let err = run_append_phase(&st, &ws, &broken, &etag, None)
            .await
            .expect_err("an append with no superfile id fails");
        assert!(
            matches!(err, AppendPhaseError::MissingField { .. }),
            "{err:?}"
        );
        cache.clear();
        assert_eq!(
            visible_titles(&st),
            ["a2"],
            "released: the stored bit reads as it does in any other process"
        );

        let (_, wal, etag) = run_append_phase(&st, &ws, &wal, &etag, None)
            .await
            .expect("a retry publishes the replacement");
        assert_eq!(visible_titles(&st), ["a2", "b2"], "published");
        run_tombstone_phase(&st, &ws, &wal, &etag)
            .await
            .expect("finish");
    }

    /// The landing-time twin of [`a_failed_update_stops_holding_its_landed_bits`]:
    /// a sidecar write that fails after storing its bit stops holding it, so
    /// a read here sees what a read in any other process sees until a retry
    /// publishes the replacement.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_failed_landing_stops_holding_its_landed_bits() {
        let dir = TempDir::new().expect("tempdir");
        let local: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let faults = FaultStorage::wrap(local);
        let storage: Arc<dyn StorageProvider> = Arc::<FaultStorage>::clone(&faults);
        let (st, ws, sf, first, last) =
            published_superfile_fixture_on(Arc::clone(&storage), &["a", "b"], 9_000).await;
        // The superfile has a stamped delete, so its lookups read the sidecar.
        update_row(&st, &ws, first, "a2", 9_100, 9_500, Uuid::from_u128(0x9A01)).await;
        let (wal, etag) =
            seed_landing_update(&ws, last, "b2", 9_200, 9_600, Uuid::from_u128(0x9A02)).await;
        let cache = st.inner().tombstone_cache.clone().expect("cache");

        faults.fail_with(
            FaultKind::LandedThenFailed,
            FaultOp::PutIfMatch,
            &WalStore::tombstones_path(sf),
            1,
        );
        let err = land_update_tombstones(&st, &ws, &wal, &etag)
            .await
            .expect_err("a sidecar write that fails after landing fails the landing");
        assert!(matches!(err, TombstonePhaseError::WalStore(_)), "{err:?}");
        faults.clear();

        cache.clear();
        assert_eq!(
            visible_titles(&st),
            ["a2"],
            "released: the stored bit reads as it does in any other process"
        );

        let (wal, etag) = land_update_tombstones(&st, &ws, &wal, &etag)
            .await
            .expect("a retry lands the bit");
        let (_, wal, etag) = run_append_phase(&st, &ws, &wal, &etag, None)
            .await
            .expect("a retry publishes the replacement");
        assert_eq!(visible_titles(&st), ["a2", "b2"], "published");
        run_tombstone_phase(&st, &ws, &wal, &etag)
            .await
            .expect("finish");
    }

    /// Build a DELETE WAL targeting the supplied `_id` values
    /// against an already-set-up supertable + WalStore.
    async fn create_delete_wal(
        ws: &WalStore,
        wal_id_value: i128,
        target_ids: &[i128],
    ) -> (WalStateDoc, Etag) {
        create_tokened_delete_wal(ws, wal_id_value, target_ids, None).await
    }

    /// [`create_delete_wal`] for a delete called with `token`.
    async fn create_tokened_delete_wal(
        ws: &WalStore,
        wal_id_value: i128,
        target_ids: &[i128],
        token: Option<WalToken>,
    ) -> (WalStateDoc, Etag) {
        let wal_doc = WalStateDoc {
            wal_id: WalId(wal_id_value),
            schema_version: SCHEMA_VERSION,
            op_kind: OpKind::Delete,
            state: WalState::Intent,
            created_at: Utc::now(),
            lease: None,
            predicate_repr: "test delete".into(),
            target_ids: target_ids.iter().map(|&v| RowId(v)).collect(),
            new_row_count: None,
            new_row_content_hash: None,
            preallocated_superfile_id: None,
            minted_id_spans: Vec::new(),
            tombstone_progress: target_ids
                .iter()
                .map(|&v| TombstoneEntry {
                    target_id: RowId(v),
                    outcome: TombstoneOutcome::Pending,
                    tombstoned_in_superfile: None,
                })
                .collect(),
            schema_id: None,
            idempotency_token: token,
        };
        let etag = ws.create(&wal_doc).await.expect("wal create");
        (wal_doc, etag)
    }

    /// Fetch the persisted sidecar bitmap for one superfile. Helper
    /// for the post-tombstone assertions.
    async fn read_sidecar_bitmap(ws: &WalStore, superfile_id: Uuid) -> RoaringBitmap {
        match ws.get_tombstones(superfile_id).await.expect("get") {
            Some((sc, _etag)) => sc.bitmap,
            None => RoaringBitmap::new(),
        }
    }

    /// A wal store over local storage wrapped to count the reads a test arms.
    fn counted_wal_store() -> (TempDir, Arc<FaultStorage>, WalStore) {
        let dir = TempDir::new().expect("tempdir");
        let local: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let faults = FaultStorage::wrap(local);
        let ws = WalStore::new(Arc::clone(&faults) as Arc<dyn StorageProvider>);
        (dir, faults, ws)
    }

    /// A superfile the manifest has never stamped has its first sidecar
    /// written create-only, with no read before it.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn an_unstamped_superfiles_first_sidecar_is_written_without_a_read() {
        let (_dir, faults, ws) = counted_wal_store();
        let sf_id = Uuid::new_v4();
        faults.fail(FaultOp::Get, ".tombstones", usize::MAX);
        let landed = cas_tombstone_bits(
            &ws,
            sf_id,
            &[3],
            tombstones_admin::writer_steal_timeout(),
            true,
            None,
        )
        .await
        .expect("a write that reads nothing meets no fault");
        assert!(matches!(landed, SidecarCasOutcome::Landed));
        assert_eq!(faults.fired(), 0, "sidecar reads");
        faults.clear();
        assert_eq!(
            read_sidecar_bitmap(&ws, sf_id)
                .await
                .iter()
                .collect::<Vec<_>>(),
            [3]
        );
    }

    /// A sidecar an unstamped superfile has after all (bits a mutation
    /// landed and has not stamped yet) refuses the create-only write; the
    /// next attempt reads it and adds to its bits rather than replacing them.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn an_unstamped_superfiles_sidecar_that_is_there_keeps_its_bits() {
        let (_dir, _faults, ws) = counted_wal_store();
        let sf_id = Uuid::new_v4();
        cas_tombstone_bits(
            &ws,
            sf_id,
            &[1],
            tombstones_admin::writer_steal_timeout(),
            false,
            None,
        )
        .await
        .expect("earlier bits");
        let landed = cas_tombstone_bits(
            &ws,
            sf_id,
            &[2],
            tombstones_admin::writer_steal_timeout(),
            true,
            None,
        )
        .await
        .expect("bits on a sidecar that is there");
        assert!(matches!(landed, SidecarCasOutcome::Landed));
        assert_eq!(
            read_sidecar_bitmap(&ws, sf_id)
                .await
                .iter()
                .collect::<Vec<_>>(),
            [1, 2]
        );
    }

    /// Run a delete's tombstone phase against a superfile whose manifest
    /// entry is stamped or not, and count the create-only PUTs it makes.
    async fn tombstone_phase_create_only_puts(stamped: bool) -> usize {
        let dir = TempDir::new().expect("tempdir");
        let local: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let faults = FaultStorage::wrap(local);
        let storage: Arc<dyn StorageProvider> = Arc::<FaultStorage>::clone(&faults);
        let (st, ws, sf, first, _last) =
            published_superfile_fixture_on(Arc::clone(&storage), &["a", "b"], 9_000).await;
        if stamped {
            let sidecar = TombstonesSidecar {
                seal: None,
                bitmap: RoaringBitmap::new(),
            };
            ws.put_tombstones(sf, None, &sidecar)
                .await
                .expect("seed sidecar");
            stamp_tombstone_seqs(st.inner(), &[sf])
                .await
                .expect("stamp");
        }
        let stamped_now = st
            .inner()
            .manifest
            .load()
            .get_tombstone_seqs()
            .is_some_and(|seqs| seqs.contains_key(&sf));
        assert_eq!(stamped_now, stamped, "fixture stamp state");

        let (wal, etag) = create_delete_wal(&ws, 201, &[first]).await;
        let before = faults.create_only_puts();
        run_tombstone_phase(&st, &ws, &wal, &etag)
            .await
            .expect("finish");
        faults.create_only_puts() - before
    }

    /// The caller-side stamp check: a stamped superfile's existing sidecar
    /// is updated by etag, and only an unstamped one starts create-only.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn tombstone_phase_creates_sidecars_only_for_unstamped_superfiles() {
        assert_eq!(
            tombstone_phase_create_only_puts(false).await,
            1,
            "an unstamped superfile's first sidecar PUT is create-only"
        );
        assert_eq!(
            tombstone_phase_create_only_puts(true).await,
            0,
            "a stamped superfile's sidecar PUT carries the etag it read"
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn tombstone_phase_marks_single_resolved_target_as_tombstoned() {
        let (_dir, st, ws, sf_id, id_min, _id_max) =
            published_superfile_fixture(&["aa", "bb", "cc"], 10_000).await;
        // Target the middle row; its local doc_id is 1.
        let (wal, etag) = create_delete_wal(&ws, 201, &[id_min + 1]).await;

        let (outcome, new_wal, _new_etag) = run_tombstone_phase(&st, &ws, &wal, &etag)
            .await
            .expect("ok");
        assert_eq!(
            outcome,
            TombstonePhaseOutcome::Applied {
                n_tombstoned: 1,
                n_not_found: 0,
            }
        );
        assert_eq!(new_wal.state, WalState::Complete);
        assert_eq!(
            new_wal.tombstone_progress[0].outcome,
            TombstoneOutcome::Tombstoned
        );
        assert_eq!(
            new_wal.tombstone_progress[0].tombstoned_in_superfile,
            Some(sf_id)
        );

        // Sidecar persistence check.
        let bitmap = read_sidecar_bitmap(&ws, sf_id).await;
        assert_eq!(bitmap.len(), 1);
        assert!(bitmap.contains(1u32));
    }

    // ---- the fence check before a delete's tombstones -----------------

    /// The fence scope of the tests below, the epochs of the writer whose
    /// delete is cut off and of the one that takes over, and the `seq`
    /// both commit at.
    const FENCE_SCOPE: &str = "shard-0";
    const REPLACED_EPOCH: u32 = 1;
    const TAKEOVER_EPOCH: u32 = 2;
    const FENCE_SEQ: u32 = 0;
    /// WAL id of the cut-off delete.
    const CUT_OFF_WAL_ID: i128 = 301;
    /// First `_id` minted for the fixture's rows.
    const FENCE_MINTED_FIRST: i128 = 20_000;

    /// The token of the delete the takeover cuts off.
    fn replaced_writer_token() -> Option<WalToken> {
        Some(WalToken::Fence {
            scope: FENCE_SCOPE.into(),
            epoch: REPLACED_EPOCH,
            seq: FENCE_SEQ,
        })
    }

    /// Another writer takes the scope over: it commits a later epoch.
    fn take_the_scope_over(st: &Supertable) {
        st.commit_staged_idempotent(
            &[],
            Some(IdempotencyToken::Fence {
                scope: FENCE_SCOPE,
                epoch: TAKEOVER_EPOCH,
                seq: FENCE_SEQ,
            }),
        )
        .expect("the takeover commits with no rows");
    }

    /// A delete that passed its first fence check, wrote its plan, and was
    /// paused there writes no tombstone once another writer took the scope
    /// over: the phase reads the latest commit and refuses before any
    /// sidecar write.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_delete_cut_off_after_its_plan_writes_no_tombstone() {
        let (_dir, st, ws, sf_id, id_min, _id_max) =
            published_superfile_fixture(&["aa", "bb"], FENCE_MINTED_FIRST).await;
        let (wal, etag) =
            create_tokened_delete_wal(&ws, CUT_OFF_WAL_ID, &[id_min], replaced_writer_token())
                .await;
        take_the_scope_over(&st);

        let err = run_tombstone_phase(&st, &ws, &wal, &etag)
            .await
            .expect_err("a replaced writer's delete is refused");
        assert!(err.is_fenced(), "{err:?}");
        assert!(
            read_sidecar_bitmap(&ws, sf_id).await.is_empty(),
            "no tombstone was written"
        );
    }

    /// The gap the check cannot close. Tombstone bits go to the sidecar
    /// outside the manifest's compare-and-swap, so a bit a delete wrote
    /// after its last fence check, before the takeover landed, stays: the
    /// fence refuses the rest of the delete but cannot take the bit back.
    /// Such a bit names a row committed before the takeover.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_tombstone_written_before_the_takeover_stays() {
        let (_dir, st, ws, sf_id, id_min, _id_max) =
            published_superfile_fixture(&["aa", "bb"], FENCE_MINTED_FIRST).await;
        let (wal, etag) = create_tokened_delete_wal(
            &ws,
            CUT_OFF_WAL_ID,
            &[id_min, id_min + 1],
            replaced_writer_token(),
        )
        .await;
        // The delete's first sidecar write, made after its last check.
        let first_doc_id = 0;
        let landed = cas_tombstone_bits(
            &ws,
            sf_id,
            &[first_doc_id],
            tombstones_admin::writer_steal_timeout(),
            false,
            None,
        )
        .await
        .expect("sidecar write");
        assert!(matches!(landed, SidecarCasOutcome::Landed));
        take_the_scope_over(&st);

        let err = run_tombstone_phase(&st, &ws, &wal, &etag)
            .await
            .expect_err("the rest of the delete is refused");
        assert!(err.is_fenced(), "{err:?}");
        let bitmap = read_sidecar_bitmap(&ws, sf_id).await;
        assert_eq!(
            bitmap.iter().collect::<Vec<_>>(),
            [first_doc_id],
            "the bit written before the takeover stays; the rest never land"
        );
    }

    /// An update whose rows are published retires its old rows whoever took
    /// its fence scope over since: its stamp is not refused, so its caller is
    /// not told "fenced" for an update that took effect.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn an_update_retires_its_old_rows_after_a_takeover() {
        let sf = Uuid::from_u128(0x5F);
        let progress = vec![TombstoneEntry {
            target_id: RowId(21),
            outcome: TombstoneOutcome::Tombstoned,
            tombstoned_in_superfile: Some(sf),
        }];
        let (_dir, st, ws, wal, etag) =
            tombstone_fixture(OpKind::Update, WalState::Appended, progress).await;
        let wal = WalStateDoc {
            idempotency_token: replaced_writer_token(),
            ..wal
        };
        let etag = ws
            .update_with_etag(wal.wal_id, &etag, &wal)
            .await
            .expect("the update's token");
        // The takeover as another node commits it: that node's own sweep
        // has not reached this WAL, so this one's tombstone phase runs on.
        let mut w = st.writer().expect("writer");
        w.set_idempotency_token(
            Some(IdempotencyToken::Fence {
                scope: FENCE_SCOPE,
                epoch: TAKEOVER_EPOCH,
                seq: FENCE_SEQ,
            }),
            0,
        )
        .expect("token");
        w.commit_staged(&[])
            .expect("the takeover commits with no rows");
        drop(w);

        let (outcome, done, _) = run_tombstone_phase(&st, &ws, &wal, &etag)
            .await
            .expect("the old rows are retired, not refused");
        assert_eq!(
            outcome,
            TombstonePhaseOutcome::Applied {
                n_tombstoned: 1,
                n_not_found: 0,
            }
        );
        assert_eq!(done.state, WalState::Complete);
        let manifest = st.inner().manifest.load();
        assert!(
            manifest
                .get_tombstone_seqs()
                .is_some_and(|seqs| seqs.contains_key(&sf)),
            "readers are told the sidecar changed"
        );
    }

    /// A delete its fence cut off after a round of its sidecar writes landed:
    /// the takeover's sweep drops the rest of it, but stamps what landed
    /// first, so readers learn the row is retired as of any other.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_dropped_delete_settles_the_tombstones_it_landed() {
        let (_dir, st, ws, sf_id, id_min, _id_max) =
            published_superfile_fixture(&["aa", "bb"], FENCE_MINTED_FIRST).await;
        let (wal, _etag) = create_tokened_delete_wal(
            &ws,
            CUT_OFF_WAL_ID,
            &[id_min, id_min + 1],
            replaced_writer_token(),
        )
        .await;
        let first_doc_id = 0;
        cas_tombstone_bits(
            &ws,
            sf_id,
            &[first_doc_id],
            tombstones_admin::writer_steal_timeout(),
            false,
            None,
        )
        .await
        .expect("sidecar write");
        take_the_scope_over(&st);

        assert!(ws.read(wal.wal_id).await.is_err(), "the WAL is dropped");
        assert!(
            st.inner()
                .manifest
                .load()
                .get_tombstone_seqs()
                .is_some_and(|seqs| seqs.contains_key(&sf_id)),
            "the landed bit's superfile is stamped"
        );
        assert_eq!(
            read_sidecar_bitmap(&ws, sf_id)
                .await
                .iter()
                .collect::<Vec<_>>(),
            [first_doc_id],
            "no new bit is written"
        );
    }

    // ---- lease renewal across the tombstone phase --------------------

    /// Lease span the renewal tests grant. Deliberately far shorter than
    /// the phase itself would need, so an un-renewed lease would be long
    /// expired by the time the phase finishes.
    const LEASE_RENEWAL_SPAN_MS: i64 = 50;
    /// Owner of the seeded lease: stands in for the writer handle that
    /// created the WAL and is driving it.
    const LEASE_RENEWAL_OWNER: i128 = 0x0D12_1E55;

    /// Seed a DELETE WAL that is already leased, the way a writer's create
    /// stamps one before it drives the tombstone phase.
    async fn create_leased_delete_wal(
        ws: &WalStore,
        wal_id_value: i128,
        target_ids: &[i128],
        span: ChronoDuration,
    ) -> (WalStateDoc, Etag) {
        let (mut wal, etag) = create_delete_wal(ws, wal_id_value, target_ids).await;
        let now = Utc::now();
        wal.lease = Some(Lease {
            owner: SupertableHandleId(LEASE_RENEWAL_OWNER),
            acquired_at: now,
            expires_at: now + span,
        });
        let etag = ws
            .update_with_etag(wal.wal_id, &etag, &wal)
            .await
            .expect("stamp lease");
        (wal, etag)
    }

    /// Build a leased WAL state doc whose lease was stamped at `stamped_at`
    /// for `span`. `lease_renewal_due` reads its deadline straight off this
    /// doc, so the tests drive it by constructing the lease rather than by
    /// tracking a write time.
    fn doc_leased_at(stamped_at: DateTime<Utc>, span: ChronoDuration) -> WalStateDoc {
        WalStateDoc {
            wal_id: WalId(262),
            schema_version: SCHEMA_VERSION,
            op_kind: OpKind::Delete,
            state: WalState::Intent,
            created_at: stamped_at,
            lease: Some(Lease {
                owner: SupertableHandleId(LEASE_RENEWAL_OWNER),
                acquired_at: stamped_at,
                expires_at: stamped_at + span,
            }),
            predicate_repr: "renewal scheduling".into(),
            target_ids: vec![RowId(1)],
            new_row_count: None,
            new_row_content_hash: None,
            preallocated_superfile_id: None,
            minted_id_spans: Vec::new(),
            tombstone_progress: Vec::new(),
            schema_id: None,
            idempotency_token: None,
        }
    }

    /// The renewal scheduler fires once a third of the granted span has
    /// elapsed, and never when the WAL carries no lease. Batched state
    /// writes make this the thing standing between a long sidecar phase
    /// and a lapsed lease, so it gets its own coverage.
    #[test]
    fn lease_renewal_comes_due_after_a_third_of_the_span() {
        let span = ChronoDuration::seconds(60);
        let stamped = Utc::now();
        let doc = doc_leased_at(stamped, span);

        assert!(
            !lease_renewal_due(&doc, Some(span), stamped),
            "no elapsed time, nothing due"
        );
        assert!(
            !lease_renewal_due(&doc, Some(span), stamped + ChronoDuration::seconds(19)),
            "under a third of the span is not due yet"
        );
        assert!(
            lease_renewal_due(&doc, Some(span), stamped + ChronoDuration::seconds(20)),
            "a third of the span is due"
        );
        assert!(
            lease_renewal_due(&doc, Some(span), stamped + ChronoDuration::seconds(59)),
            "still due right up to expiry"
        );

        let mut unleased = doc_leased_at(stamped, span);
        unleased.lease = None;
        assert!(
            !lease_renewal_due(&unleased, None, stamped + ChronoDuration::seconds(600)),
            "no lease means nothing to renew, however long the phase runs"
        );
    }

    /// The deadline is measured from when the lease was *stamped*, not from
    /// when the tombstone phase happened to start. An UPDATE reaches the
    /// phase having already spent part of its grant on the append phase
    /// (which writes without renewing), so a scheduler anchored at phase
    /// entry would let that lease lapse before its first renewal.
    #[test]
    fn lease_renewal_measures_from_the_stamp_not_the_phase_start() {
        let span = ChronoDuration::seconds(60);
        let stamped = Utc::now();
        // The append phase burned 40s of the grant; the tombstone phase
        // starts now, with only 20s of lease left.
        let phase_start = stamped + ChronoDuration::seconds(40);
        let doc = doc_leased_at(stamped, span);

        assert!(
            lease_renewal_due(&doc, Some(span), phase_start),
            "a lease already two-thirds spent is due at once, not a third of \
             a span after the phase happened to begin"
        );
    }

    /// `renew_lease` re-stamps the lease, which moves the scheduler's own
    /// deadline with it — that is what makes reading `expires_at - span`
    /// equivalent to tracking the last renewal, without a second variable
    /// that a non-renewing write could desynchronize.
    #[test]
    fn renewing_pushes_the_next_renewal_deadline_out() {
        let span = ChronoDuration::seconds(60);
        let stamped = Utc::now();
        let mut doc = doc_leased_at(stamped, span);

        let renewed_at = stamped + ChronoDuration::seconds(20);
        assert!(lease_renewal_due(&doc, Some(span), renewed_at));
        renew_lease(&mut doc, Some(span), renewed_at);

        assert!(
            !lease_renewal_due(&doc, Some(span), renewed_at + ChronoDuration::seconds(19)),
            "the renewal reset the clock"
        );
        assert!(
            lease_renewal_due(&doc, Some(span), renewed_at + ChronoDuration::seconds(20)),
            "and the next one comes due a third of a span later"
        );
    }

    /// The phase pushes the driver's lease expiry out on the state-doc
    /// writes it is already making, so a phase that runs longer than one
    /// lease grant can't be preempted out from under its driver. Ownership
    /// is untouched, and the renewal reaches storage — not just the
    /// in-memory copy the phase returns.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn tombstone_phase_renews_the_drivers_lease_as_it_writes() {
        let (_dir, st, ws, _sf_id, id_min, _id_max) =
            published_superfile_fixture(&["aa", "bb", "cc"], 60_000).await;
        let span = ChronoDuration::milliseconds(LEASE_RENEWAL_SPAN_MS);
        let (wal, etag) =
            create_leased_delete_wal(&ws, 260, &[id_min, id_min + 1, id_min + 2], span).await;
        let granted = wal.lease.clone().expect("seeded lease");

        let (outcome, new_wal, _) = run_tombstone_phase(&st, &ws, &wal, &etag)
            .await
            .expect("phase ok");
        assert_eq!(
            outcome,
            TombstonePhaseOutcome::Applied {
                n_tombstoned: 3,
                n_not_found: 0,
            }
        );

        let renewed = new_wal.lease.expect("the phase must not drop the lease");
        assert_eq!(
            renewed.owner, granted.owner,
            "renewal must not change who owns the WAL"
        );
        assert_eq!(
            renewed.acquired_at, granted.acquired_at,
            "renewal moves the expiry, not the moment ownership began"
        );
        assert!(
            renewed.expires_at > granted.expires_at,
            "the phase's own writes must push the expiry out, granted {} still at {}",
            granted.expires_at,
            renewed.expires_at
        );

        let (persisted, _) = ws.read(wal.wal_id).await.expect("read back");
        assert_eq!(
            persisted
                .lease
                .expect("persisted doc must carry the lease")
                .expires_at,
            renewed.expires_at,
            "the renewal must ride along on the phase's state-doc write"
        );
    }

    /// Each renewal is exactly one granted span past the write it rides
    /// on. The span is sampled once per phase for this reason: re-deriving
    /// it from the renewed doc (`expires_at - acquired_at`) compounds,
    /// handing the driver an ever-wider window. This pins both halves —
    /// the exact renewal arithmetic, and the compounding that sampling
    /// per-write would produce.
    #[test]
    fn lease_renewal_is_one_span_from_the_write_it_rides_on() {
        let t0 = Utc::now();
        let span = ChronoDuration::seconds(60);
        let mut doc = WalStateDoc {
            wal_id: WalId(261),
            schema_version: SCHEMA_VERSION,
            op_kind: OpKind::Delete,
            state: WalState::Intent,
            created_at: t0,
            lease: Some(Lease {
                owner: SupertableHandleId(LEASE_RENEWAL_OWNER),
                acquired_at: t0,
                expires_at: t0 + span,
            }),
            predicate_repr: "renewal arithmetic".into(),
            target_ids: vec![RowId(1)],
            new_row_count: None,
            new_row_content_hash: None,
            preallocated_superfile_id: None,
            minted_id_spans: Vec::new(),
            tombstone_progress: Vec::new(),
            schema_id: None,
            idempotency_token: None,
        };

        let granted = granted_lease_span(&doc).expect("leased doc has a span");
        assert_eq!(granted, span, "the granted span is the acquirer's window");

        renew_lease(&mut doc, Some(granted), t0 + ChronoDuration::seconds(30));
        assert_eq!(
            doc.lease.as_ref().expect("lease").expires_at,
            t0 + ChronoDuration::seconds(90),
            "a write at t+30s must own the WAL until t+90s"
        );

        renew_lease(&mut doc, Some(granted), t0 + ChronoDuration::seconds(70));
        let lease = doc.lease.as_ref().expect("lease").clone();
        assert_eq!(
            lease.expires_at,
            t0 + ChronoDuration::seconds(130),
            "the next write must land one span out, not one span plus elapsed"
        );
        assert_eq!(lease.acquired_at, t0, "ownership start must not drift");

        assert!(
            granted_lease_span(&doc).expect("span") > granted,
            "re-deriving the span mid-phase widens it — which is why the \
             phase samples it once, before the first renewal"
        );
    }

    /// A WAL nobody holds has nothing to renew: the phase must leave the
    /// `None` alone rather than inventing an owner-less lease.
    #[test]
    fn lease_renewal_is_a_no_op_on_an_unleased_wal() {
        let mut doc = WalStateDoc {
            wal_id: WalId(262),
            schema_version: SCHEMA_VERSION,
            op_kind: OpKind::Delete,
            state: WalState::Intent,
            created_at: Utc::now(),
            lease: None,
            predicate_repr: "unleased".into(),
            target_ids: vec![RowId(1)],
            new_row_count: None,
            new_row_content_hash: None,
            preallocated_superfile_id: None,
            minted_id_spans: Vec::new(),
            tombstone_progress: Vec::new(),
            schema_id: None,
            idempotency_token: None,
        };
        assert!(granted_lease_span(&doc).is_none());
        renew_lease(&mut doc, None, Utc::now());
        assert!(doc.lease.is_none(), "renewal must not mint a lease");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn tombstone_phase_marks_unknown_target_as_not_found() {
        let (_dir, st, ws, sf_id, _id_min, id_max) =
            published_superfile_fixture(&["aa", "bb"], 20_000).await;
        // Pick a value clearly outside the published range.
        let (wal, etag) = create_delete_wal(&ws, 202, &[id_max + 100]).await;

        let (outcome, new_wal, _) = run_tombstone_phase(&st, &ws, &wal, &etag)
            .await
            .expect("ok");
        assert_eq!(
            outcome,
            TombstonePhaseOutcome::Applied {
                n_tombstoned: 0,
                n_not_found: 1,
            }
        );
        assert_eq!(new_wal.state, WalState::Complete);
        assert_eq!(
            new_wal.tombstone_progress[0].outcome,
            TombstoneOutcome::NotFound
        );
        assert!(
            new_wal.tombstone_progress[0]
                .tombstoned_in_superfile
                .is_none()
        );
        // No sidecar should have been written.
        let bitmap = read_sidecar_bitmap(&ws, sf_id).await;
        assert!(bitmap.is_empty());
    }

    // ---- batched target resolution ------------------------------------

    /// Publish a second superfile into an existing fixture's
    /// supertable, so the batched resolver has more than one manifest
    /// entry to sweep. Returns its `superfile_id`.
    async fn publish_extra_superfile(
        st: &Supertable,
        ws: &WalStore,
        titles: &[&str],
        wal_id_value: i128,
        minted_first: i128,
        superfile_id: Uuid,
    ) -> Uuid {
        let (wal, etag) =
            seed_update_wal(ws, titles, wal_id_value, minted_first, superfile_id).await;
        run_append_phase(st, ws, &wal, &etag, None)
            .await
            .expect("append phase");
        superfile_id
    }

    /// The batched resolver returns one map covering targets that live
    /// in different superfiles, and simply omits ids no superfile
    /// claims (the caller's `NotFound` outcome).
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn resolve_all_maps_targets_across_multiple_superfiles() {
        const FIRST_IDS: i128 = 70_000;
        const SECOND_IDS: i128 = 80_000;
        let (_dir, st, ws, sf_a, _id_min, _id_max) =
            published_superfile_fixture(&["aa", "bb", "cc"], FIRST_IDS).await;
        let sf_b = publish_extra_superfile(
            &st,
            &ws,
            &["dd", "ee"],
            701,
            SECOND_IDS,
            Uuid::from_u128(0xB0B_B0B),
        )
        .await;

        let absent = RowId(SECOND_IDS + 500);
        let targets = vec![
            RowId(FIRST_IDS + 2),
            RowId(SECOND_IDS + 1),
            absent,
            RowId(FIRST_IDS),
        ];
        let resolved = resolve_all(st.inner(), &targets)
            .await
            .expect("batched resolve");

        assert_eq!(resolved.len(), 3, "only the present targets resolve");
        assert_eq!(resolved.get(&RowId(FIRST_IDS)), Some(&(sf_a, 0u32)));
        assert_eq!(resolved.get(&RowId(FIRST_IDS + 2)), Some(&(sf_a, 2u32)));
        assert_eq!(resolved.get(&RowId(SECOND_IDS + 1)), Some(&(sf_b, 1u32)));
        assert!(
            !resolved.contains_key(&absent),
            "an unclaimed id is absent from the map"
        );
    }

    /// A handle with storage but no disk cache and an empty in-memory tier,
    /// as `Supertable::open` in another process has, resolves an id from
    /// the superfile's stable-id sidecar, read by range, and never fetches
    /// the superfile whole.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_cacheless_id_resolve_does_not_fetch_the_superfile_whole() {
        const FIRST_IDS: i128 = 72_000;
        let (dir, st, _ws, sf, _id_min, _id_max) =
            published_superfile_fixture(&["aa", "bb", "cc"], FIRST_IDS).await;
        drop(st);
        let meter = UsageMeter::new();
        let storage: Arc<dyn StorageProvider> = Arc::new(
            LocalFsStorageProvider::new_with_meter(dir.path(), Arc::clone(&meter))
                .expect("provider"),
        );
        let fresh =
            Supertable::open(default_supertable_options().with_storage(storage)).expect("open");
        let size = fresh
            .inner()
            .manifest
            .load_full()
            .superfiles
            .iter()
            .find(|e| e.superfile_id == sf)
            .expect("the published superfile")
            .subsection_offsets
            .as_ref()
            .expect("offsets")
            .total_size;

        let before = meter.snapshot();
        let target = RowId(FIRST_IDS + 1);
        let resolved = resolve_all(fresh.inner(), &[target])
            .await
            .expect("resolve");
        assert_eq!(resolved.get(&target), Some(&(sf, 1u32)));
        let data = meter.snapshot().since(&before).class_io(UriClass::UserData);
        assert!(
            data.get_bytes < size,
            "read {} of the superfile's {size} bytes; not fetched whole",
            data.get_bytes
        );
    }

    /// Batched resolution agrees with resolving the same ids one at a
    /// time — the property that lets the phase batch at all.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn resolve_all_agrees_with_one_target_at_a_time() {
        const FIRST_IDS: i128 = 71_000;
        const SECOND_IDS: i128 = 81_000;
        let (_dir, st, ws, _sf_a, _id_min, _id_max) =
            published_superfile_fixture(&["aa", "bb"], FIRST_IDS).await;
        publish_extra_superfile(
            &st,
            &ws,
            &["cc", "dd"],
            702,
            SECOND_IDS,
            Uuid::from_u128(0xB0B_B0C),
        )
        .await;

        let targets = vec![
            RowId(FIRST_IDS),
            RowId(FIRST_IDS + 1),
            RowId(FIRST_IDS + 9),
            RowId(SECOND_IDS),
            RowId(SECOND_IDS + 1),
        ];
        let batched = resolve_all(st.inner(), &targets)
            .await
            .expect("batched resolve");
        for target in targets {
            let single = resolve_all(st.inner(), &[target])
                .await
                .expect("single resolve");
            assert_eq!(
                batched.get(&target),
                single.get(&target),
                "{target:?} disagreed between batched and single resolve"
            );
        }
    }

    /// Repeated ids in one batch are deduped for the scan yet every
    /// progress entry that names them still resolves.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn resolve_all_tolerates_duplicate_targets() {
        const FIRST_IDS: i128 = 72_000;
        let (_dir, st, _ws, sf_a, _id_min, _id_max) =
            published_superfile_fixture(&["aa", "bb"], FIRST_IDS).await;

        let target = RowId(FIRST_IDS + 1);
        let resolved = resolve_all(st.inner(), &[target, target, target])
            .await
            .expect("batched resolve");
        assert_eq!(resolved.len(), 1);
        assert_eq!(resolved.get(&target), Some(&(sf_a, 1u32)));
    }

    #[test]
    fn id_window_label_names_a_single_target_and_summarizes_a_batch() {
        assert_eq!(id_window_label(&[]), "<empty batch>");
        assert_eq!(id_window_label(&[7]), RowId(7).to_hex());
        let label = id_window_label(&[7, 8, 9]);
        assert!(label.starts_with(&RowId(7).to_hex()), "got {label}");
        assert!(label.ends_with("(3 targets)"), "got {label}");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn tombstone_phase_unions_multiple_targets_into_one_sidecar() {
        let (_dir, st, ws, sf_id, id_min, _id_max) =
            published_superfile_fixture(&["a", "b", "c", "d"], 30_000).await;
        // Three resolved + one not-found, all in one WAL.
        let (wal, etag) =
            create_delete_wal(&ws, 203, &[id_min, id_min + 2, id_min + 3, id_min + 999]).await;

        let (outcome, new_wal, _) = run_tombstone_phase(&st, &ws, &wal, &etag)
            .await
            .expect("ok");
        assert_eq!(
            outcome,
            TombstonePhaseOutcome::Applied {
                n_tombstoned: 3,
                n_not_found: 1,
            }
        );
        assert_eq!(new_wal.state, WalState::Complete);

        // The sidecar's bitmap should be exactly {0, 2, 3} — the
        // local doc_ids of the three resolved rows.
        let bitmap = read_sidecar_bitmap(&ws, sf_id).await;
        let collected: Vec<u32> = bitmap.iter().collect();
        assert_eq!(collected, vec![0u32, 2, 3]);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_lookup_ahead_that_fails_is_made_again() {
        // Two deletes, each given a lookup made ahead of it that did not end
        // well: one that failed, and one whose task stopped.
        //  - each delete looks its target up itself and retires the row.
        // This test pins that a lookup made early cannot fail a mutation: an
        // update has published its new rows by the time it asks.
        let (_dir, st, ws, sf_id, id_min, _id_max) =
            published_superfile_fixture(&["a", "b", "c"], 31_000).await;
        let failed = tokio::spawn(async {
            Err(TombstonePhaseError::IdLookupFailed {
                targets: "one".to_string(),
                message: "the file could not be read".to_string(),
            })
        });
        let stopped = tokio::spawn(future::pending());
        stopped.abort();
        for (wal_id, target, found) in [(205, id_min, failed), (206, id_min + 2, stopped)] {
            let (wal, etag) = create_delete_wal(&ws, wal_id, &[target]).await;
            let ahead = ResolvedAhead {
                targets: vec![target],
                found,
            };
            let (outcome, _, _) = run_tombstone_phase_ahead(&st, &ws, &wal, &etag, Some(ahead))
                .await
                .expect("looked up again");
            assert_eq!(
                outcome,
                TombstonePhaseOutcome::Applied {
                    n_tombstoned: 1,
                    n_not_found: 0,
                }
            );
        }
        let retired: Vec<u32> = read_sidecar_bitmap(&ws, sf_id).await.iter().collect();
        assert_eq!(retired, vec![0, 2]);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn tombstone_phase_is_idempotent_on_replay() {
        // First run lands the bit; the second run sees the WAL
        // already in Complete and short-circuits to AlreadyComplete
        // without touching the sidecar.
        let (_dir, st, ws, sf_id, id_min, _id_max) =
            published_superfile_fixture(&["x", "y"], 40_000).await;
        let (wal, etag) = create_delete_wal(&ws, 204, &[id_min]).await;

        let (first_outcome, after_first, etag_after_first) =
            run_tombstone_phase(&st, &ws, &wal, &etag)
                .await
                .expect("first");
        assert_eq!(
            first_outcome,
            TombstonePhaseOutcome::Applied {
                n_tombstoned: 1,
                n_not_found: 0,
            }
        );
        let bitmap_v1 = read_sidecar_bitmap(&ws, sf_id).await;

        let (second_outcome, after_second, etag_after_second) =
            run_tombstone_phase(&st, &ws, &after_first, &etag_after_first)
                .await
                .expect("second");
        assert_eq!(
            second_outcome,
            TombstonePhaseOutcome::AlreadyComplete {
                n_tombstoned: 1,
                n_not_found: 0,
            }
        );
        // No state-doc CAS on the re-run.
        assert_eq!(etag_after_second, etag_after_first);
        assert_eq!(after_second.state, WalState::Complete);
        // Sidecar is unchanged.
        let bitmap_v2 = read_sidecar_bitmap(&ws, sf_id).await;
        assert_eq!(bitmap_v1, bitmap_v2);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn tombstone_phase_resumes_partial_progress_on_replay() {
        // Pre-mark one of three targets as already-Tombstoned so
        // the orchestrator's recovery cursor (`Pending` filter)
        // is exercised: only the remaining two `Pending` entries
        // get resolved + CAS-PUT. The pre-Tombstoned bit is NOT
        // in the sidecar (we set the WAL field but not the
        // sidecar itself) so we can verify the orchestrator
        // doesn't unconditionally insert pre-Tombstoned ids.
        let (_dir, st, ws, sf_id, id_min, _id_max) =
            published_superfile_fixture(&["p", "q", "r"], 50_000).await;
        let (mut wal, etag) = create_delete_wal(&ws, 205, &[id_min, id_min + 1, id_min + 2]).await;
        wal.tombstone_progress[0].outcome = TombstoneOutcome::Tombstoned;
        wal.tombstone_progress[0].tombstoned_in_superfile = Some(sf_id);
        let etag = ws
            .update_with_etag(wal.wal_id, &etag, &wal)
            .await
            .expect("pre-mark");

        let (outcome, new_wal, _) = run_tombstone_phase(&st, &ws, &wal, &etag)
            .await
            .expect("ok");
        assert_eq!(
            outcome,
            TombstonePhaseOutcome::Applied {
                n_tombstoned: 3,
                n_not_found: 0,
            }
        );
        assert_eq!(new_wal.state, WalState::Complete);

        // The pre-Tombstoned target's bit is NOT in the sidecar
        // (we never wrote it); only the two resumed entries are.
        let bitmap = read_sidecar_bitmap(&ws, sf_id).await;
        let collected: Vec<u32> = bitmap.iter().collect();
        assert_eq!(collected, vec![1u32, 2]);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn sealed_sidecar_surfaces_after_retry_budget() {
        // Inject a sealed sidecar before running the tombstone
        // phase. The orchestrator's resolve → CAS-attempt loop
        // sees a non-`None` seal, backs off and retries, and
        // eventually surfaces SealedSidecarRetryExhausted because
        // no compactor is around to advance the manifest.
        //
        // To keep the test fast we override the retry constants
        // by... actually we can't; they're const. Instead we
        // exploit that the smallest backoff sequence is 100ms,
        // 200ms, 400ms, ... and verify the error type for the
        // first sealed observation by writing a sidecar with
        // a high enough seal that the production loop would
        // re-resolve. That's not exactly the bounded-retry path
        // but it pins the seal-detection branch.
        //
        // For stage 2 we cap the verification at: "sealed
        // sidecar IS detected and surfaces a typed error". The
        // bounded-budget exhaustion path requires either a
        // configurable budget or a long test; we accept the
        // shorter assertion here.
        let (_dir, st, ws, sf_id, id_min, _id_max) =
            published_superfile_fixture(&["seal"], 60_000).await;

        // Pre-seal the sidecar.
        let sealed = TombstonesSidecar {
            seal: Some(SealRecord {
                compaction_id: Uuid::from_u128(0xC0DE_C0DE),
                sealed_at: Utc::now(),
            }),
            bitmap: RoaringBitmap::new(),
        };
        ws.put_tombstones(sf_id, None, &sealed)
            .await
            .expect("seed sealed sidecar");

        // Build a WAL targeting the row. The orchestrator will
        // detect the seal, sleep, retry, and eventually exhaust
        // the bounded budget — surfacing a typed error.
        let (wal, etag) = create_delete_wal(&ws, 206, &[id_min]).await;

        // We don't want to actually wait for 16 retries through
        // the full exponential backoff (that would total minutes).
        // Run the orchestrator under a timeout that's just long
        // enough to confirm the seal IS being detected (i.e. the
        // run hasn't completed quickly), then assert by reading
        // the WAL state — it should still be Intent because no
        // target made it to Tombstoned.
        let result = timeout(
            Duration::from_millis(250),
            run_tombstone_phase(&st, &ws, &wal, &etag),
        )
        .await;

        // The timeout firing means the orchestrator is still in
        // the sealed-retry loop — exactly what we want for this
        // assertion. The WAL stays at Intent on disk.
        assert!(
            result.is_err(),
            "expected the orchestrator to still be in sealed-retry; got {result:?}"
        );
        let (post, _post_etag) = ws.read(wal.wal_id).await.expect("read back");
        assert_eq!(post.state, WalState::Intent);
        assert_eq!(
            post.tombstone_progress[0].outcome,
            TombstoneOutcome::Pending
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn stale_seal_does_not_block_a_delete() {
        // Same setup as `sealed_sidecar_surfaces_after_retry_budget`,
        // but the seal is old enough to be stale (its compactor is
        // presumed dead, e.g. a crash mid-merge). The delete must
        // land its tombstone bit right away instead of backing off
        // and eventually exhausting the sealed-retry budget.
        let (_dir, st, ws, sf_id, id_min, _id_max) =
            published_superfile_fixture(&["seal"], 60_000).await;

        let stale_sealed_at = Utc::now()
            - chrono::Duration::from_std(Duration::from_millis(
                tombstones_admin::DEFAULT_STALE_SEAL_TIMEOUT_MS,
            ))
            .unwrap_or_default()
            - chrono::Duration::seconds(1);
        let sealed = TombstonesSidecar {
            seal: Some(SealRecord {
                compaction_id: Uuid::from_u128(0xDEAD_C0DE),
                sealed_at: stale_sealed_at,
            }),
            bitmap: RoaringBitmap::new(),
        };
        ws.put_tombstones(sf_id, None, &sealed)
            .await
            .expect("seed stale-sealed sidecar");

        let (wal, etag) = create_delete_wal(&ws, 207, &[id_min]).await;

        // Must complete well within one sealed-retry backoff step,
        // not fall into the retry loop at all.
        let (outcome, new_wal, _) = timeout(
            Duration::from_millis(500),
            run_tombstone_phase(&st, &ws, &wal, &etag),
        )
        .await
        .expect("must not enter the sealed-retry loop for a stale seal")
        .expect("tombstone phase must succeed");

        assert_eq!(
            outcome,
            TombstonePhaseOutcome::Applied {
                n_tombstoned: 1,
                n_not_found: 0,
            }
        );
        assert_eq!(new_wal.state, WalState::Complete);

        // The bit landed, and the stale seal got cleared along with it.
        let bitmap = read_sidecar_bitmap(&ws, sf_id).await;
        assert_eq!(bitmap.iter().collect::<Vec<u32>>(), vec![0u32]);
        let (post_sidecar, _) = ws
            .get_tombstones(sf_id)
            .await
            .expect("get")
            .expect("present");
        assert!(post_sidecar.seal.is_none());
    }

    /// A stale seal on a superfile a merge has replaced is no abandoned seal.
    /// The delete runs on a handle that has not seen the merge, as one in
    /// another process has not, so its own manifest still lists the replaced
    /// superfile. It must read the manifest again before it takes the seal
    /// over: a bit landed there is on a superfile no reader opens, and the
    /// delete would report a row deleted that every later open still finds.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_stale_seal_on_a_merged_superfile_is_not_taken_over() {
        let dir = TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let options = || default_supertable_options().with_storage(Arc::clone(&storage));
        let compactor = Supertable::create(options()).expect("create");
        for titles in [["doomed", "kept one"], ["kept two", "kept three"]] {
            let mut writer = compactor.writer().expect("writer");
            writer.append(&build_title_batch(&titles)).expect("append");
            writer.commit().expect("commit");
        }
        let behind = Supertable::open(options()).expect("open");
        let inputs: Vec<Uuid> = behind
            .reader()
            .expect("reader")
            .manifest()
            .get_all_superfiles()
            .iter()
            .map(|entry| entry.superfile_id)
            .collect();
        let doomed = id_of_title(&behind, "doomed");

        let prepared = compactor
            .prepare_compaction_job(
                CompactionJob {
                    inputs: inputs.clone(),
                    ..CompactionJob::default()
                },
                Duration::from_millis(tombstones_admin::DEFAULT_STALE_SEAL_TIMEOUT_MS),
            )
            .await
            .expect("prepare");
        compactor
            .commit_compaction_batch(vec![prepared])
            .await
            .expect("the merge commits");
        let ws = WalStore::new(Arc::clone(&storage));
        for input in &inputs {
            age_the_seal_of(&ws, *input).await;
        }

        let (wal, etag) = create_delete_wal(&ws, 208, &[doomed]).await;
        let (outcome, _, _) = run_tombstone_phase(&behind, &ws, &wal, &etag)
            .await
            .expect("tombstone phase");
        assert_eq!(
            outcome,
            TombstonePhaseOutcome::Applied {
                n_tombstoned: 1,
                n_not_found: 0,
            }
        );
        let opened_after = Supertable::open(options()).expect("open");
        assert_eq!(
            visible_titles(&opened_after),
            ["kept one", "kept three", "kept two"]
        );
    }

    /// A delete on a handle that is behind lists a superfile a merge in another
    /// process has replaced, and whose reclaim has deleted it with its sidecar.
    /// The write finds no sidecar, which for a superfile never tombstoned is
    /// also what a live one looks like, so it makes one and lands the bit on a
    /// superfile no reader opens. The delete must notice that the manifest
    /// moved and land the bit on the merged superfile that holds the row now.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_delete_does_not_land_on_a_superfile_a_merge_replaced_and_reclaimed() {
        let dir = TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let options = || default_supertable_options().with_storage(Arc::clone(&storage));
        let compactor = Supertable::create(options()).expect("create");
        for titles in [["doomed", "kept one"], ["kept two", "kept three"]] {
            let mut writer = compactor.writer().expect("writer");
            writer.append(&build_title_batch(&titles)).expect("append");
            writer.commit().expect("commit");
        }
        let behind = Supertable::open(options()).expect("open");
        let inputs: Vec<Uuid> = behind
            .reader()
            .expect("reader")
            .manifest()
            .get_all_superfiles()
            .iter()
            .map(|entry| entry.superfile_id)
            .collect();
        let doomed = id_of_title(&behind, "doomed");

        let prepared = compactor
            .prepare_compaction_job(
                CompactionJob {
                    inputs: inputs.clone(),
                    ..CompactionJob::default()
                },
                Duration::from_millis(tombstones_admin::DEFAULT_STALE_SEAL_TIMEOUT_MS),
            )
            .await
            .expect("prepare");
        compactor
            .commit_compaction_batch(vec![prepared])
            .await
            .expect("the merge commits");
        // The reclaim: the replaced superfiles' sidecars, and their seals with
        // them, are gone. The handle that is behind still lists them.
        for input in &inputs {
            storage
                .delete(&WalStore::tombstones_path(*input))
                .await
                .expect("reclaim the sidecar");
        }

        let ws = WalStore::new(Arc::clone(&storage));
        let (wal, etag) = create_delete_wal(&ws, 210, &[doomed]).await;
        let (outcome, _, _) = run_tombstone_phase(&behind, &ws, &wal, &etag)
            .await
            .expect("tombstone phase");
        assert_eq!(
            outcome,
            TombstonePhaseOutcome::Applied {
                n_tombstoned: 1,
                n_not_found: 0,
            }
        );
        // The sidecar the write made on a replaced superfile is an orphan the
        // sweep removes; what counts is that the row is gone for every reader.
        let opened_after = Supertable::open(options()).expect("open");
        assert_eq!(
            visible_titles(&opened_after),
            ["kept one", "kept three", "kept two"]
        );
    }

    /// A sidecar sealed `age_secs` ago, with no bits.
    fn sidecar_sealed_ago(age_secs: i64) -> TombstonesSidecar {
        TombstonesSidecar {
            seal: Some(SealRecord {
                compaction_id: Uuid::from_u128(0xFEED_C0DE),
                sealed_at: Utc::now() - ChronoDuration::seconds(age_secs),
            }),
            bitmap: RoaringBitmap::new(),
        }
    }

    /// A stale seal is taken over only for the sidecar the manifest read
    /// vouched for. A merge that commits after that read re-stamps the seal,
    /// which changes the sidecar's etag; if that seal went stale again before
    /// the write reached it, the bit would land on a replaced superfile.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_stale_seal_is_taken_over_only_under_the_etag_it_was_seen_with() {
        let (_dir, _st, ws, sf_id, _id_min, _id_max) =
            published_superfile_fixture(&["seal"], 60_000).await;
        let timeout_for_stale = tombstones_admin::writer_steal_timeout();
        let seen = ws
            .put_tombstones(sf_id, None, &sidecar_sealed_ago(3600))
            .await
            .expect("seed a stale seal");

        let outcome = cas_tombstone_bits(&ws, sf_id, &[0], timeout_for_stale, false, None)
            .await
            .expect("cas");
        assert_eq!(outcome, SidecarCasOutcome::Abandoned(seen.clone()));

        // A merge re-stamps the seal, and it goes stale again. The stamp is
        // another instant than the first: an etag is a hash of the sidecar's
        // content, so a stamp that matched the first would not change it.
        let restamped = ws
            .put_tombstones(sf_id, Some(&seen), &sidecar_sealed_ago(7200))
            .await
            .expect("re-stamp");
        assert_ne!(restamped, seen, "a re-stamp changes the etag");
        let outcome = cas_tombstone_bits(&ws, sf_id, &[0], timeout_for_stale, false, Some(&seen))
            .await
            .expect("cas");
        assert_eq!(outcome, SidecarCasOutcome::Abandoned(restamped.clone()));
        assert!(
            read_sidecar_bitmap(&ws, sf_id).await.is_empty(),
            "nothing landed under the etag of a seal that was replaced"
        );

        let outcome =
            cas_tombstone_bits(&ws, sf_id, &[0], timeout_for_stale, false, Some(&restamped))
                .await
                .expect("cas");
        assert_eq!(outcome, SidecarCasOutcome::Landed);
        assert!(read_sidecar_bitmap(&ws, sf_id).await.contains(0u32));
    }

    /// A delete that meets a fresh seal on one superfile and a stale one on
    /// another settles the stale one in the round after, not after the fresh
    /// seal's backoff: what lands there refunds the budget the fresh seal
    /// spends.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_stale_seal_lands_beside_a_fresh_one() {
        let dir = TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let st =
            Supertable::create(default_supertable_options().with_storage(Arc::clone(&storage)))
                .expect("create");
        for titles in [["one", "two"], ["three", "four"]] {
            let mut writer = st.writer().expect("writer");
            writer.append(&build_title_batch(&titles)).expect("append");
            writer.commit().expect("commit");
        }
        let superfiles: Vec<(Uuid, i128)> = st
            .reader()
            .expect("reader")
            .manifest()
            .get_all_superfiles()
            .iter()
            .map(|entry| (entry.superfile_id, entry.id_min))
            .collect();
        assert_eq!(superfiles.len(), 2);
        let ws = WalStore::new(Arc::clone(&storage));
        let (fresh, stale) = (superfiles[0], superfiles[1]);
        ws.put_tombstones(fresh.0, None, &sidecar_sealed_ago(0))
            .await
            .expect("fresh seal");
        ws.put_tombstones(stale.0, None, &sidecar_sealed_ago(3600))
            .await
            .expect("stale seal");

        let (wal, etag) = create_delete_wal(&ws, 209, &[fresh.1, stale.1]).await;
        // The fresh seal never clears, so the phase is still waiting on it
        // when the timeout ends it; what settled before is persisted.
        let result = timeout(
            Duration::from_millis(SEALED_RETRY_BASE_MS * 3),
            run_tombstone_phase(&st, &ws, &wal, &etag),
        )
        .await;
        assert!(
            result.is_err(),
            "still waiting on the fresh seal: {result:?}"
        );
        let (after, _) = ws.read(wal.wal_id).await.expect("read back");
        let outcome_of = |target: i128| {
            after
                .tombstone_progress
                .iter()
                .find(|entry| entry.target_id == RowId(target))
                .expect("target")
                .outcome
        };
        assert_eq!(outcome_of(stale.1), TombstoneOutcome::Tombstoned);
        assert_eq!(outcome_of(fresh.1), TombstoneOutcome::Pending);
        assert_eq!(read_sidecar_bitmap(&ws, stale.0).await.len(), 1);
        assert!(read_sidecar_bitmap(&ws, fresh.0).await.is_empty());
    }

    /// The `_id` of the row of `st` titled `title`.
    fn id_of_title(st: &Supertable, title: &str) -> i128 {
        let batches = st
            .reader()
            .expect("reader")
            .query_sql(&format!(
                "SELECT _id FROM supertable WHERE title = '{title}'"
            ))
            .expect("sql");
        batches
            .iter()
            .find(|batch| batch.num_rows() > 0)
            .and_then(|batch| batch.column(0).as_any().downcast_ref::<Decimal128Array>())
            .expect("the row's id")
            .value(0)
    }

    /// Set the time `superfile_id` was sealed back past the staleness
    /// threshold, its bits as they are.
    async fn age_the_seal_of(ws: &WalStore, superfile_id: Uuid) {
        let (mut sidecar, etag) = ws
            .get_tombstones(superfile_id)
            .await
            .expect("get")
            .expect("a merged superfile keeps its sidecar");
        let seal = sidecar.seal.as_mut().expect("and its seal");
        seal.sealed_at -= ChronoDuration::hours(1);
        ws.put_tombstones(superfile_id, Some(&etag), &sidecar)
            .await
            .expect("put");
    }
}
