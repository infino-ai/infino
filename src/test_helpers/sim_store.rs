// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! An in-memory [`StorageProvider`] whose faults come from a seed.
//!
//! [`FaultStorage`](super::fault_storage::FaultStorage) fails the calls a test arms by hand. A
//! simulated store instead decides every call's outcome itself, from a generator seeded with one
//! number, so a test runs a workload under many seeds and each seed is a different mix of faults.
//! The faults are [`FaultKind`]'s, the answers a real object store gives that the commit,
//! compaction and sweep paths must survive:
//!
//! - **Transient:** the call did nothing and says so.
//! - **Precondition:** a conditional write fails its precondition though its token was current, as
//!   when a peer committed in between.
//! - **Response lost:** the call lands, and the caller gets what issuing it again returns.
//! - **Landed, then failed:** the call lands, and the caller gets a transient failure.
//! - **Dropped create:** a create of a key the store already holds comes back as a dropped
//!   connection instead of a refused precondition.
//! - **Permission denied** and **not found**, as the store answers them.
//!
//! Which faults a call can draw is the [`SimFaults`] menu; how often any fault fires is its rate.
//! [`SimStore::set_faults`] changes them, so a test can build its table before the faults start
//! and check it once they stop.
//! Every call is recorded with the fault it drew ([`SimStore::history`]), which is what a check
//! reads to tell an operation that failed because the store failed it from one that should have
//! succeeded.
//!
//! Calls go through in the order they arrive: the seed decides faults, not the interleaving of
//! concurrent callers, so two runs of one seed under threads draw the same faults only when their
//! calls arrive in the same order.

use std::{
    collections::BTreeMap,
    error::Error as StdError,
    fmt::{Debug, Formatter, Result as FmtResult},
    mem,
    ops::Range,
    sync::{Arc, Mutex, MutexGuard},
    time::SystemTime,
};

use async_trait::async_trait;
use bytes::{Bytes, BytesMut};
use object_store::{
    Error as ObjectStoreError, MultipartUpload, PutPayload, PutResult, Result as ObjectStoreResult,
    UploadPart,
};
use rand::{RngExt, SeedableRng, rngs::StdRng};

use crate::{
    storage::{ObjectMeta, StorageError, StorageProvider},
    test_helpers::fault_storage::{FaultKind, guard},
};

/// Name the multipart errors carry, as `object_store` asks of a store.
const STORE_NAME: &str = "simulated";

/// What completing an upload that already landed answers.
const UPLOAD_COMPLETED: &str = "upload already completed";

/// A store call, as the fault menu and the history name it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SimOp {
    Head,
    Get,
    GetRange,
    PutAtomic,
    PutOverwrite,
    PutIfMatch,
    /// The completion of a multipart upload, which writes the object.
    PutMultipart,
    Delete,
    List,
}

impl SimOp {
    /// Whether the call writes or deletes, so that it can land before it fails.
    fn writes(self) -> bool {
        matches!(
            self,
            Self::PutAtomic
                | Self::PutOverwrite
                | Self::PutIfMatch
                | Self::PutMultipart
                | Self::Delete
        )
    }
}

/// Whether `fault` can be drawn for `op` on a key the store `holds`:
/// - [`FaultKind::Precondition`] only on a conditional write of a key the store holds, whose token
///   was current, so it models a peer that committed in between (a create-only write of a missing
///   key has no peer to lose to);
/// - [`FaultKind::ResponseLost`] on any write but a create, because the providers settle a create
///   that meets its own object as created;
/// - [`FaultKind::LandedThenFailed`] on any write;
/// - [`FaultKind::DroppedCreate`] only on a create of a key the store holds;
/// - [`FaultKind::NotFound`] only on a read, whether or not the object is there;
/// - the rest on any call.
fn applies(fault: FaultKind, op: SimOp, holds: bool) -> bool {
    match fault {
        FaultKind::Transient | FaultKind::PermissionDenied => true,
        FaultKind::Precondition => op == SimOp::PutIfMatch && holds,
        FaultKind::ResponseLost => op.writes() && op != SimOp::PutAtomic,
        FaultKind::LandedThenFailed => op.writes(),
        FaultKind::DroppedCreate => op == SimOp::PutAtomic && holds,
        FaultKind::NotFound => matches!(op, SimOp::Head | SimOp::Get | SimOp::GetRange),
    }
}

/// Which faults a call can draw, and how often a call draws one.
#[derive(Debug, Clone)]
pub struct SimFaults {
    /// The chance, from 0 to 1, that a call draws a fault, when any applies to it.
    pub rate: f64,
    /// The faults to draw from. A call draws one of those that apply to it, each as likely.
    pub menu: Vec<FaultKind>,
}

impl SimFaults {
    /// No faults: the store answers every call plainly.
    pub fn none() -> Self {
        Self {
            rate: 0.0,
            menu: Vec::new(),
        }
    }

    /// The faults that leave the store's contents as a real store would, at `rate`: every one but
    /// [`FaultKind::PermissionDenied`] and [`FaultKind::NotFound`], which fail an operation without
    /// testing how it recovers.
    pub fn protocol(rate: f64) -> Self {
        Self {
            rate,
            menu: vec![
                FaultKind::Transient,
                FaultKind::Precondition,
                FaultKind::ResponseLost,
                FaultKind::LandedThenFailed,
                FaultKind::DroppedCreate,
            ],
        }
    }
}

/// One call as the store answered it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SimCall {
    pub op: SimOp,
    pub uri: String,
    /// The fault the call drew, if any.
    pub fault: Option<FaultKind>,
}

/// A stored object.
#[derive(Debug, Clone)]
struct Object {
    bytes: Bytes,
    etag: String,
    last_modified: SystemTime,
}

impl Object {
    fn meta(&self) -> ObjectMeta {
        ObjectMeta {
            size: self.bytes.len() as u64,
            etag: Some(self.etag.clone()),
            last_modified: self.last_modified,
        }
    }
}

/// The store's contents and everything its seed decides.
struct State {
    objects: BTreeMap<String, Object>,
    /// The last version handed out; each write's etag is the next one.
    version: u64,
    rng: StdRng,
    faults: SimFaults,
    history: Vec<SimCall>,
}

impl State {
    /// Store `bytes` at `uri` as a new version, and return its etag.
    fn write(&mut self, uri: &str, bytes: Bytes) -> String {
        self.version += 1;
        let etag = format!("v{}", self.version);
        self.objects.insert(
            uri.to_owned(),
            Object {
                bytes,
                etag: etag.clone(),
                last_modified: SystemTime::now(),
            },
        );
        etag
    }

    /// Draw the fault, if any, for a call of `op` on `uri`, and record the call.
    fn draw(&mut self, op: SimOp, uri: &str) -> Option<FaultKind> {
        let holds = self.objects.contains_key(uri);
        let open: Vec<FaultKind> = self
            .faults
            .menu
            .iter()
            .copied()
            .filter(|&fault| applies(fault, op, holds))
            .collect();
        let fault = (!open.is_empty() && self.rng.random_bool(self.faults.rate))
            .then(|| open[self.rng.random_range(0..open.len())]);
        self.record(op, uri, fault);
        fault
    }

    /// Record a call of `op` on `uri` that met `fault`.
    fn record(&mut self, op: SimOp, uri: &str, fault: Option<FaultKind>) {
        self.history.push(SimCall {
            op,
            uri: uri.to_owned(),
            fault,
        });
    }

    /// Record that the call just drawn met no fault after all: its precondition refused it before
    /// the fault could act, so the history shows only faults that changed an answer.
    fn refused_first(&mut self) {
        if let Some(call) = self.history.last_mut() {
            call.fault = None;
        }
    }
}

/// See the module docs. Build with [`SimStore::new`] and pass the `Arc` anywhere an
/// `Arc<dyn StorageProvider>` goes.
pub struct SimStore {
    state: Arc<Mutex<State>>,
}

impl Debug for SimStore {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        f.debug_struct("SimStore").finish_non_exhaustive()
    }
}

impl SimStore {
    /// An empty store whose faults are drawn from `faults` by a generator seeded with `seed`.
    pub fn new(seed: u64, faults: SimFaults) -> Arc<Self> {
        Arc::new(Self {
            state: Arc::new(Mutex::new(State {
                objects: BTreeMap::new(),
                version: 0,
                rng: StdRng::seed_from_u64(seed),
                faults,
                history: Vec::new(),
            })),
        })
    }

    /// Draw every later call's fault from `faults`, uploads already begun included.
    /// [`SimFaults::none`] stops the faults.
    pub fn set_faults(&self, faults: SimFaults) {
        guard(&self.state).faults = faults;
    }

    /// Every call so far, in the order the store answered them.
    pub fn history(&self) -> Vec<SimCall> {
        guard(&self.state).history.clone()
    }

    /// The state, with the fault for a call of `op` on `uri` drawn and recorded.
    fn call(&self, op: SimOp, uri: &str) -> (MutexGuard<'_, State>, Option<FaultKind>) {
        let mut state = guard(&self.state);
        let fault = state.draw(op, uri);
        (state, fault)
    }
}

fn not_found(uri: &str) -> StorageError {
    StorageError::NotFound { uri: uri.into() }
}

fn precondition_failed(uri: &str) -> StorageError {
    StorageError::PreconditionFailed { uri: uri.into() }
}

fn transient(uri: &str, why: &str) -> StorageError {
    let source: Box<dyn StdError + Send + Sync> = format!("simulated: {why}").into();
    StorageError::TransientExhausted {
        uri: uri.into(),
        source,
    }
}

/// The error a fault that refuses a call outright gives, before anything lands. `None` for the
/// faults that land the call first.
fn refusal(fault: FaultKind, uri: &str) -> Option<StorageError> {
    match fault {
        FaultKind::Transient => Some(transient(uri, "transient")),
        FaultKind::Precondition => Some(precondition_failed(uri)),
        FaultKind::DroppedCreate => Some(transient(uri, "connection dropped")),
        FaultKind::PermissionDenied => Some(StorageError::PermissionDenied { uri: uri.into() }),
        FaultKind::NotFound => Some(not_found(uri)),
        FaultKind::ResponseLost | FaultKind::LandedThenFailed => None,
    }
}

/// Answer a write that `fault` lets land: `landed` is its plain result, and `reissue` the result
/// of issuing it again, which a lost reply returns instead.
fn after_landing<T>(
    fault: Option<FaultKind>,
    uri: &str,
    landed: T,
    reissue: impl FnOnce() -> Result<T, StorageError>,
) -> Result<T, StorageError> {
    match fault {
        Some(FaultKind::ResponseLost) => reissue(),
        Some(FaultKind::LandedThenFailed) => Err(transient(uri, "landed, then failed")),
        _ => Ok(landed),
    }
}

/// Answer a read with `read` of the object at `uri`, unless `fault` refuses it.
fn answer_read<T>(
    state: &State,
    fault: Option<FaultKind>,
    uri: &str,
    read: impl FnOnce(&Object) -> Result<T, StorageError>,
) -> Result<T, StorageError> {
    if let Some(error) = fault.and_then(|f| refusal(f, uri)) {
        return Err(error);
    }
    state
        .objects
        .get(uri)
        .map_or_else(|| Err(not_found(uri)), read)
}

#[async_trait]
impl StorageProvider for SimStore {
    async fn head(&self, uri: &str) -> Result<ObjectMeta, StorageError> {
        let (state, fault) = self.call(SimOp::Head, uri);
        answer_read(&state, fault, uri, |object| Ok(object.meta()))
    }

    async fn get(&self, uri: &str) -> Result<(Bytes, ObjectMeta), StorageError> {
        let (state, fault) = self.call(SimOp::Get, uri);
        answer_read(&state, fault, uri, |object| {
            Ok((object.bytes.clone(), object.meta()))
        })
    }

    async fn get_range(&self, uri: &str, range: Range<u64>) -> Result<Bytes, StorageError> {
        let (state, fault) = self.call(SimOp::GetRange, uri);
        answer_read(&state, fault, uri, |object| {
            let len = object.bytes.len() as u64;
            if range.start > range.end || range.end > len {
                let source: Box<dyn StdError + Send + Sync> =
                    format!("range {range:?} past the object's {len} bytes").into();
                return Err(StorageError::Permanent {
                    uri: uri.into(),
                    source,
                });
            }
            Ok(object.bytes.slice(range.start as usize..range.end as usize))
        })
    }

    async fn put_atomic(&self, uri: &str, bytes: Bytes) -> Result<Option<String>, StorageError> {
        let (mut state, fault) = self.call(SimOp::PutAtomic, uri);
        if let Some(error) = fault.and_then(|f| refusal(f, uri)) {
            return Err(error);
        }
        if state.objects.contains_key(uri) {
            state.refused_first();
            return Err(precondition_failed(uri));
        }
        let etag = state.write(uri, bytes);
        after_landing(fault, uri, Some(etag), || Err(precondition_failed(uri)))
    }

    async fn put_overwrite(&self, uri: &str, bytes: Bytes) -> Result<(), StorageError> {
        let (mut state, fault) = self.call(SimOp::PutOverwrite, uri);
        if let Some(error) = fault.and_then(|f| refusal(f, uri)) {
            return Err(error);
        }
        state.write(uri, bytes.clone());
        after_landing(fault, uri, (), || {
            state.write(uri, bytes);
            Ok(())
        })
    }

    async fn put_if_match(
        &self,
        uri: &str,
        bytes: Bytes,
        expected_etag: Option<&str>,
    ) -> Result<Option<String>, StorageError> {
        let (mut state, fault) = self.call(SimOp::PutIfMatch, uri);
        if let Some(error) = fault.and_then(|f| refusal(f, uri)) {
            return Err(error);
        }
        let current = state.objects.get(uri).map(|object| object.etag.as_str());
        if current != expected_etag {
            state.refused_first();
            return Err(precondition_failed(uri));
        }
        let etag = state.write(uri, bytes);
        // Issued again, the write carries the token the first issue replaced.
        after_landing(fault, uri, Some(etag), || Err(precondition_failed(uri)))
    }

    async fn put_multipart(&self, uri: &str) -> Result<Box<dyn MultipartUpload>, StorageError> {
        Ok(Box::new(SimUpload {
            store: Arc::clone(&self.state),
            uri: uri.to_owned(),
            parts: Arc::new(Mutex::new(Vec::new())),
            completed: false,
        }))
    }

    async fn delete(&self, uri: &str) -> Result<(), StorageError> {
        let (mut state, fault) = self.call(SimOp::Delete, uri);
        if let Some(error) = fault.and_then(|f| refusal(f, uri)) {
            return Err(error);
        }
        state.objects.remove(uri);
        // Deleting is idempotent, so issuing it again answers as the first issue did.
        after_landing(fault, uri, (), || Ok(()))
    }

    async fn list_with_prefix_metadata(
        &self,
        prefix: &str,
    ) -> Result<Vec<(String, ObjectMeta)>, StorageError> {
        let (state, fault) = self.call(SimOp::List, prefix);
        if let Some(error) = fault.and_then(|f| refusal(f, prefix)) {
            return Err(error);
        }
        Ok(state
            .objects
            .range(prefix.to_owned()..)
            .take_while(|(key, _)| key.starts_with(prefix))
            .map(|(key, object)| (key.clone(), object.meta()))
            .collect())
    }
}

/// A multipart upload into a [`SimStore`]: the parts are held until completion, which writes the
/// object as one overwrite and draws its fault then.
struct SimUpload {
    store: Arc<Mutex<State>>,
    uri: String,
    parts: Arc<Mutex<Vec<Bytes>>>,
    /// Whether the upload has landed. A store keeps the object an upload completed, and refuses
    /// to complete it again.
    completed: bool,
}

impl Debug for SimUpload {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        f.debug_struct("SimUpload")
            .field("uri", &self.uri)
            .finish_non_exhaustive()
    }
}

/// The `object_store` error a multipart fault gives.
fn upload_error(why: &str) -> ObjectStoreError {
    ObjectStoreError::Generic {
        store: STORE_NAME,
        source: format!("simulated: {why}").into(),
    }
}

#[async_trait]
impl MultipartUpload for SimUpload {
    fn put_part(&mut self, data: PutPayload) -> UploadPart {
        let parts = Arc::clone(&self.parts);
        Box::pin(async move {
            guard(&parts).push(data.into());
            Ok(())
        })
    }

    async fn complete(&mut self) -> ObjectStoreResult<PutResult> {
        let mut state = guard(&self.store);
        if self.completed {
            state.record(SimOp::PutMultipart, &self.uri, None);
            return Err(upload_error(UPLOAD_COMPLETED));
        }
        let fault = state.draw(SimOp::PutMultipart, &self.uri);
        // A refused complete lands nothing and keeps the parts, so the caller can complete again.
        if let Some(refused) = fault.and_then(|f| refusal(f, &self.uri)) {
            return Err(upload_error(&refused.to_string()));
        }
        let mut bytes = BytesMut::new();
        for part in mem::take(&mut *guard(&self.parts)) {
            bytes.extend_from_slice(&part);
        }
        let etag = state.write(&self.uri, bytes.freeze());
        self.completed = true;
        match fault {
            Some(FaultKind::LandedThenFailed) => Err(upload_error("landed, then failed")),
            // Completing again finds the upload already completed. A store that settles that
            // answer to success would be kinder; the sim keeps the error, so a caller is tested
            // against it.
            Some(FaultKind::ResponseLost) => Err(upload_error(UPLOAD_COMPLETED)),
            _ => Ok(PutResult {
                e_tag: Some(etag),
                version: None,
                extensions: Default::default(),
            }),
        }
    }

    async fn abort(&mut self) -> ObjectStoreResult<()> {
        guard(&self.parts).clear();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use object_store::PutPayload;

    use super::*;
    use crate::test_helpers::cas_conformance::cas_conformance;

    /// Seed for the tests that need one fixed.
    const SEED: u64 = 7;

    /// Calls a determinism test makes.
    const CALLS: usize = 200;

    /// Fault rate of the determinism test: high, so its calls draw many faults.
    const DETERMINISM_FAULT_RATE: f64 = 0.3;

    /// A store that draws `fault` on every call it applies to.
    fn always(fault: FaultKind) -> Arc<SimStore> {
        SimStore::new(
            SEED,
            SimFaults {
                rate: 1.0,
                menu: vec![fault],
            },
        )
    }

    /// The object at `uri`, read with faults off.
    fn stored(store: &SimStore, uri: &str) -> Option<Bytes> {
        let state = guard(&store.state);
        state.objects.get(uri).map(|object| object.bytes.clone())
    }

    #[tokio::test]
    async fn without_faults_it_keeps_the_cas_contract() {
        let store = SimStore::new(SEED, SimFaults::none());
        cas_conformance(store.as_ref(), "pointer", true).await;
        assert!(store.history().iter().all(|call| call.fault.is_none()));
    }

    #[tokio::test]
    async fn a_seed_draws_the_same_faults_for_the_same_calls() {
        let run = |seed| async move {
            let store = SimStore::new(seed, SimFaults::protocol(DETERMINISM_FAULT_RATE));
            for i in 0..CALLS {
                let uri = format!("k{}", i % 7);
                let _ = store.put_overwrite(&uri, Bytes::from_static(b"x")).await;
                let _ = store.put_atomic(&uri, Bytes::from_static(b"y")).await;
                let _ = store.list_with_prefix("k").await;
            }
            store.history()
        };
        assert_eq!(run(SEED).await, run(SEED).await);
        assert_ne!(run(SEED).await, run(SEED + 1).await);
    }

    #[tokio::test]
    async fn a_refused_call_changes_nothing() {
        for fault in [FaultKind::Transient, FaultKind::PermissionDenied] {
            let store = always(fault);
            assert!(
                store
                    .put_overwrite("k", Bytes::from_static(b"x"))
                    .await
                    .is_err()
            );
            assert_eq!(stored(&store, "k"), None, "{fault:?}");
        }
    }

    #[tokio::test]
    async fn a_lost_race_fails_a_current_token_and_writes_nothing() {
        let store = always(FaultKind::Precondition);
        let etag = guard(&store.state).write("p", Bytes::from_static(b"1"));
        let raced = store
            .put_if_match("p", Bytes::from_static(b"2"), Some(&etag))
            .await;
        assert!(matches!(
            raced,
            Err(StorageError::PreconditionFailed { .. })
        ));
        assert_eq!(stored(&store, "p"), Some(Bytes::from_static(b"1")));
    }

    #[tokio::test]
    async fn a_lost_reply_lands_the_write_and_answers_as_its_reissue() {
        let store = always(FaultKind::ResponseLost);
        let etag = guard(&store.state).write("p", Bytes::from_static(b"1"));
        let answered = store
            .put_if_match("p", Bytes::from_static(b"2"), Some(&etag))
            .await;
        assert!(matches!(
            answered,
            Err(StorageError::PreconditionFailed { .. })
        ));
        assert_eq!(stored(&store, "p"), Some(Bytes::from_static(b"2")));
    }

    #[tokio::test]
    async fn a_write_that_lands_then_fails_is_stored() {
        let store = always(FaultKind::LandedThenFailed);
        let answered = store.put_atomic("k", Bytes::from_static(b"x")).await;
        assert!(matches!(
            answered,
            Err(StorageError::TransientExhausted { .. })
        ));
        assert_eq!(stored(&store, "k"), Some(Bytes::from_static(b"x")));
    }

    #[tokio::test]
    async fn a_create_of_a_held_key_can_drop_the_connection() {
        let store = always(FaultKind::DroppedCreate);
        assert!(
            store
                .put_atomic("k", Bytes::from_static(b"x"))
                .await
                .is_ok(),
            "a create of a free key does not draw it"
        );
        let again = store.put_atomic("k", Bytes::from_static(b"x")).await;
        assert!(matches!(
            again,
            Err(StorageError::TransientExhausted { .. })
        ));
    }

    #[tokio::test]
    async fn a_multipart_upload_writes_its_parts_at_completion() {
        let store = always(FaultKind::LandedThenFailed);
        let mut upload = store.put_multipart("big").await.expect("begin");
        upload
            .put_part(PutPayload::from_static(b"ab"))
            .await
            .expect("part");
        upload
            .put_part(PutPayload::from_static(b"cd"))
            .await
            .expect("part");
        assert_eq!(
            stored(&store, "big"),
            None,
            "nothing lands before completion"
        );
        assert!(upload.complete().await.is_err());
        assert_eq!(stored(&store, "big"), Some(Bytes::from_static(b"abcd")));
        assert!(
            upload.complete().await.is_err(),
            "a landed upload does not complete twice"
        );
        assert_eq!(
            stored(&store, "big"),
            Some(Bytes::from_static(b"abcd")),
            "completing again writes nothing over the landed object"
        );
        assert_eq!(
            store.history().last().map(|call| call.fault),
            Some(None),
            "completing again meets no fault"
        );
    }

    #[tokio::test]
    async fn a_fault_a_precondition_refuses_first_is_not_recorded() {
        let store = always(FaultKind::LandedThenFailed);
        assert!(
            store
                .put_atomic("k", Bytes::from_static(b"x"))
                .await
                .is_err()
        );
        let held = store.put_atomic("k", Bytes::from_static(b"y")).await;
        assert!(matches!(held, Err(StorageError::PreconditionFailed { .. })));
        let stale = store
            .put_if_match("k", Bytes::from_static(b"z"), Some("stale"))
            .await;
        assert!(matches!(
            stale,
            Err(StorageError::PreconditionFailed { .. })
        ));
        let faults: Vec<_> = store.history().iter().map(|call| call.fault).collect();
        assert_eq!(faults, [Some(FaultKind::LandedThenFailed), None, None]);
        assert_eq!(stored(&store, "k"), Some(Bytes::from_static(b"x")));
    }

    #[tokio::test]
    async fn a_refused_completion_keeps_its_parts() {
        let store = always(FaultKind::Transient);
        let mut upload = store.put_multipart("big").await.expect("begin");
        upload
            .put_part(PutPayload::from_static(b"ab"))
            .await
            .expect("part");
        assert!(upload.complete().await.is_err());
        assert_eq!(
            stored(&store, "big"),
            None,
            "a refused completion lands nothing"
        );
        store.set_faults(SimFaults::none());
        upload.complete().await.expect("complete again");
        assert_eq!(stored(&store, "big"), Some(Bytes::from_static(b"ab")));
    }

    #[tokio::test]
    async fn once_faults_stop_no_call_draws_one() {
        let store = always(FaultKind::Transient);
        let mut upload = store.put_multipart("big").await.expect("begin");
        store.set_faults(SimFaults::none());
        store
            .put_overwrite("k", Bytes::from_static(b"x"))
            .await
            .expect("plain write");
        upload
            .complete()
            .await
            .expect("an upload begun under faults completes plainly once they stop");
        assert!(store.history().iter().all(|call| call.fault.is_none()));
    }

    #[tokio::test]
    async fn a_listing_names_exactly_the_keys_under_its_prefix() {
        let store = SimStore::new(SEED, SimFaults::none());
        for key in ["a/1", "a/2", "ab", "b/1"] {
            store
                .put_atomic(key, Bytes::from_static(b"x"))
                .await
                .expect("create");
        }
        assert_eq!(
            store.list_with_prefix("a/").await.expect("list"),
            vec!["a/1".to_owned(), "a/2".to_owned()]
        );
    }
}
