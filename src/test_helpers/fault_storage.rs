// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! Fault-injecting [`StorageProvider`] wrapper for error-path tests.
//!
//! Wraps a real provider and fails selected operations with
//! [`StorageError::TransientExhausted`] — the "provider retries already
//! exhausted, caller must surface" shape — so tests can assert that a
//! storage failure mid-commit / mid-load / mid-query surfaces as a clean
//! error and never as a panic, a wrong result, or a mislabeled
//! write-contention retry loop.
//!
//! Rules are armed per (operation, URI fragment, count) and burn down as
//! they fire, so a test can fail exactly the first N matching calls and
//! then watch the same code path recover. Operations without an armed
//! rule pass through untouched, including listing and the
//! `object_store` handle, so the wrapped provider behaves identically to
//! the inner one everywhere a test isn't deliberately failing it.

use std::{
    fmt::{Debug, Formatter, Result as FmtResult},
    io::Error as IoError,
    ops::Range,
    path::PathBuf,
    sync::{
        Arc, Mutex, MutexGuard, PoisonError,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
};

use async_trait::async_trait;
use bytes::Bytes;

use crate::{
    runtime_metrics::io::UsageMeter,
    storage::{ObjectMeta, StorageError, StorageProvider},
};

/// Storage operation a fault rule can target.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FaultOp {
    Head,
    Get,
    GetRange,
    PutAtomic,
    PutIfMatch,
    Delete,
    /// [`StorageProvider::delete_once`], the delete best-effort cleanup
    /// issues, apart from [`FaultOp::Delete`] so a test can tell them apart.
    DeleteOnce,
}

/// The failure an armed rule injects.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FaultKind {
    /// [`StorageError::TransientExhausted`] — the provider's own retries
    /// are spent, so the caller must surface it. The shape [`FaultStorage::fail`]
    /// arms, and the one that must never be mistaken for contention.
    Transient,
    /// [`StorageError::PreconditionFailed`] — a conditional write that lost
    /// its race. The one storage error the commit / mutation paths are
    /// allowed to treat as contention, so tests use it to drive a CAS-loss
    /// to its retry budget and check what the caller finally sees.
    Precondition,
    /// [`StorageError::PermissionDenied`] — the backend refused the
    /// credentials in use. Neither a retry nor a reissue helps, so tests use
    /// it to check that the condition survives every wrapper it passes
    /// through instead of arriving as a generic fault.
    PermissionDenied,
    /// [`StorageError::NotFound`] — the object is not there. What a reader
    /// of a key a sweep deleted sees, so a check that a staged object is
    /// still in storage can be driven down its missing-object path.
    NotFound,
    /// The call lands, but its response is lost and the caller gets what a
    /// re-issue of the same call returns. This is what a storage client's
    /// own retry sees after a write that succeeded but answered with a 500
    /// or a timeout: a conditional write meets itself and fails its
    /// precondition.
    ResponseLost,
    /// The call lands, but the caller gets
    /// [`StorageError::TransientExhausted`]: a write that answered with a
    /// 500 or a timeout which the storage client's own retries never got
    /// past.
    LandedThenFailed,
    /// A create of a key the store already holds comes back as
    /// [`StorageError::TransientExhausted`], a dropped connection, instead
    /// of [`StorageError::PreconditionFailed`], so the caller cannot tell
    /// whether its create landed. Armed here, it fails the call as
    /// [`FaultKind::Transient`] does.
    DroppedCreate,
}

/// What an armed rule does to a call, as [`FaultStorage::check`] finds it.
#[derive(Debug)]
enum Injected {
    /// No rule matched: the call goes through.
    Nothing,
    /// Issue the call once and drop its result, then issue it again.
    Reissue,
    /// Issue the call, then fail with this error.
    FailAfterLanding(StorageError),
}

impl Injected {
    /// Whether the call is issued once before the one whose result counts.
    fn lands_first(&self) -> bool {
        !matches!(self, Injected::Nothing)
    }

    /// The error the caller gets after the call landed, if any.
    fn after_landing(self) -> Result<(), StorageError> {
        match self {
            Injected::FailAfterLanding(error) => Err(error),
            Injected::Nothing | Injected::Reissue => Ok(()),
        }
    }
}

/// One armed fault: the next `remaining` calls of `op` whose URI
/// contains `uri_fragment` fail with `kind`.
#[derive(Debug)]
struct FaultRule {
    op: FaultOp,
    kind: FaultKind,
    uri_fragment: String,
    remaining: usize,
}

/// A closure run once, before the first `op` call whose URI contains
/// `uri_fragment`.
struct Hook {
    op: FaultOp,
    uri_fragment: String,
    run: Box<dyn FnOnce() + Send>,
}

impl Debug for Hook {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        write!(f, "Hook({:?}, {:?})", self.op, self.uri_fragment)
    }
}

/// See the module docs. Construct with [`FaultStorage::wrap`], arm with
/// [`FaultStorage::fail`], and pass the `Arc` anywhere a
/// `Arc<dyn StorageProvider>` goes.
#[derive(Debug)]
pub struct FaultStorage {
    inner: Arc<dyn StorageProvider>,
    rules: Mutex<Vec<FaultRule>>,
    hooks: Mutex<Vec<Hook>>,
    fired: AtomicUsize,
    /// Calls to [`StorageProvider::put_if_match`] with no expected etag,
    /// including ones a backend refused: the caller's create-only writes.
    create_only_puts: AtomicUsize,
    local_paths: Mutex<Option<LocalPaths>>,
    /// [`StorageProvider::delete`] calls under way, and the most there
    /// have been at once.
    deletes_in_flight: AtomicUsize,
    most_deletes_in_flight: AtomicUsize,
    /// Set to answer reads with no etag, as a backend that omits them does.
    drop_etags: AtomicBool,
    /// The prefix of every listing made through the wrapper, in order.
    lists: Mutex<Vec<String>>,
}

/// What the wrapper answers for [`StorageProvider::local_path`]. Unset,
/// it answers `None` like an object store, whatever the inner provider
/// would say; a test can name paths of its own to steer a reader that
/// maps local files.
struct LocalPaths(Box<dyn Fn(&str) -> Option<PathBuf> + Send + Sync>);

impl Debug for LocalPaths {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        f.write_str("LocalPaths(..)")
    }
}

impl FaultStorage {
    pub fn wrap(inner: Arc<dyn StorageProvider>) -> Arc<Self> {
        Arc::new(Self {
            inner,
            rules: Mutex::new(Vec::new()),
            hooks: Mutex::new(Vec::new()),
            fired: AtomicUsize::new(0),
            create_only_puts: AtomicUsize::new(0),
            local_paths: Mutex::new(None),
            deletes_in_flight: AtomicUsize::new(0),
            most_deletes_in_flight: AtomicUsize::new(0),
            drop_etags: AtomicBool::new(false),
            lists: Mutex::new(Vec::new()),
        })
    }

    /// How many listings made through the wrapper had a prefix holding `fragment`.
    pub fn lists_of(&self, fragment: &str) -> usize {
        self.lists
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .iter()
            .filter(|prefix| prefix.contains(fragment))
            .count()
    }

    /// Answer [`StorageProvider::head`] and [`StorageProvider::get`] with no etag from now on, as
    /// a backend that does not return them does.
    pub fn drop_etags(&self) {
        self.drop_etags.store(true, Ordering::SeqCst);
    }

    /// `meta` as this wrapper reports it: without its etag once [`Self::drop_etags`] is set.
    fn reported(&self, mut meta: ObjectMeta) -> ObjectMeta {
        if self.drop_etags.load(Ordering::SeqCst) {
            meta.etag = None;
        }
        meta
    }

    /// Answer [`StorageProvider::local_path`] with `name(uri)` from now on,
    /// in place of the `None` an object store gives.
    pub fn name_local_paths(&self, name: impl Fn(&str) -> Option<PathBuf> + Send + Sync + 'static) {
        *guard(&self.local_paths) = Some(LocalPaths(Box::new(name)));
    }

    /// Arm a rule: the next `times` calls of `op` whose URI **contains**
    /// `uri_fragment` fail with [`StorageError::TransientExhausted`].
    ///
    /// Substring matching is deliberate — it lets a rule arm a whole
    /// namespace (`"data/"`, a hidden-index prefix) as easily as one
    /// object. Rules meant for a single object should pass its full path;
    /// the repo's numbered object names are fixed-width (zero-padded), so
    /// a full path never substring-matches a sibling.
    pub fn fail(&self, op: FaultOp, uri_fragment: &str, times: usize) {
        self.fail_with(FaultKind::Transient, op, uri_fragment, times);
    }

    /// Arm a rule that fails with `kind`. Same matching rules as
    /// [`Self::fail`]; use [`FaultKind::Precondition`] to model a peer
    /// writer winning the CAS instead of a broken store.
    pub fn fail_with(&self, kind: FaultKind, op: FaultOp, uri_fragment: &str, times: usize) {
        guard(&self.rules).push(FaultRule {
            op,
            kind,
            uri_fragment: uri_fragment.to_string(),
            remaining: times,
        });
    }

    /// Run `hook` once, before the first `op` call whose URI contains
    /// `uri_fragment` — e.g. to land a peer's commit mid-operation.
    pub fn before(&self, op: FaultOp, uri_fragment: &str, hook: impl FnOnce() + Send + 'static) {
        guard(&self.hooks).push(Hook {
            op,
            uri_fragment: uri_fragment.to_string(),
            run: Box::new(hook),
        });
    }

    /// Disarm every remaining rule.
    pub fn clear(&self) {
        guard(&self.rules).clear();
    }

    /// Total faults fired since construction — lets a test assert the
    /// failure it observed actually came from the injection.
    pub fn fired(&self) -> usize {
        self.fired.load(Ordering::SeqCst)
    }

    /// Create-only [`StorageProvider::put_if_match`] calls made since
    /// construction, including ones the backend refused.
    pub fn create_only_puts(&self) -> usize {
        self.create_only_puts.load(Ordering::SeqCst)
    }

    /// The most [`StorageProvider::delete`] calls this wrapper has had under
    /// way at once.
    pub fn most_deletes_in_flight(&self) -> usize {
        self.most_deletes_in_flight.load(Ordering::SeqCst)
    }

    /// `Err` for a rule that fails the call before it is issued, otherwise
    /// what the caller does around issuing it (see [`Injected`]).
    fn check(&self, op: FaultOp, uri: &str) -> Result<Injected, StorageError> {
        let hook = {
            let mut hooks = guard(&self.hooks);
            hooks
                .iter()
                .position(|h| h.op == op && uri.contains(&h.uri_fragment))
                .map(|i| hooks.remove(i))
        };
        // Run outside the lock: the hook may use this storage itself.
        if let Some(hook) = hook {
            (hook.run)();
        }
        let mut rules = guard(&self.rules);
        for rule in rules.iter_mut() {
            if rule.op == op && rule.remaining > 0 && uri.contains(&rule.uri_fragment) {
                rule.remaining -= 1;
                self.fired.fetch_add(1, Ordering::SeqCst);
                return match rule.kind {
                    FaultKind::ResponseLost => Ok(Injected::Reissue),
                    FaultKind::LandedThenFailed => Ok(Injected::FailAfterLanding(
                        StorageError::TransientExhausted {
                            uri: uri.to_string(),
                            source: Box::new(IoError::other("injected fault after landing")),
                        },
                    )),
                    FaultKind::Transient | FaultKind::DroppedCreate => {
                        Err(StorageError::TransientExhausted {
                            uri: uri.to_string(),
                            source: Box::new(IoError::other("injected fault")),
                        })
                    }
                    FaultKind::Precondition => Err(StorageError::PreconditionFailed {
                        uri: uri.to_string(),
                    }),
                    FaultKind::PermissionDenied => Err(StorageError::PermissionDenied {
                        uri: uri.to_string(),
                    }),
                    FaultKind::NotFound => Err(StorageError::NotFound {
                        uri: uri.to_string(),
                    }),
                };
            }
        }
        Ok(Injected::Nothing)
    }
}

/// Lock `mutex`, recovering from poisoning: the helper's contract is
/// failures-as-clean-errors, so a panic elsewhere must not turn every later
/// storage call into a second panic. The state is safe to reuse — mutations
/// under the locks are single-field writes or one push or remove.
pub(crate) fn guard<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

#[async_trait]
impl StorageProvider for FaultStorage {
    fn local_path(&self, uri: &str) -> Option<PathBuf> {
        guard(&self.local_paths)
            .as_ref()
            .and_then(|paths| (paths.0)(uri))
    }

    async fn head(&self, uri: &str) -> Result<ObjectMeta, StorageError> {
        let injected = self.check(FaultOp::Head, uri)?;
        if injected.lands_first() {
            let _ = self.inner.head(uri).await;
        }
        injected.after_landing()?;
        self.inner.head(uri).await.map(|meta| self.reported(meta))
    }
    async fn get(&self, uri: &str) -> Result<(Bytes, ObjectMeta), StorageError> {
        let injected = self.check(FaultOp::Get, uri)?;
        if injected.lands_first() {
            let _ = self.inner.get(uri).await;
        }
        injected.after_landing()?;
        self.inner
            .get(uri)
            .await
            .map(|(bytes, meta)| (bytes, self.reported(meta)))
    }
    async fn get_range(&self, uri: &str, range: Range<u64>) -> Result<Bytes, StorageError> {
        let injected = self.check(FaultOp::GetRange, uri)?;
        if injected.lands_first() {
            let _ = self.inner.get_range(uri, range.clone()).await;
        }
        injected.after_landing()?;
        self.inner.get_range(uri, range).await
    }
    async fn put_atomic(&self, uri: &str, bytes: Bytes) -> Result<Option<String>, StorageError> {
        let injected = self.check(FaultOp::PutAtomic, uri)?;
        if injected.lands_first() {
            let _ = self.inner.put_atomic(uri, bytes.clone()).await;
        }
        injected.after_landing()?;
        self.inner.put_atomic(uri, bytes).await
    }
    async fn put_overwrite(&self, uri: &str, bytes: Bytes) -> Result<(), StorageError> {
        // Shares `PutAtomic`'s fault point: both are "write these bytes at
        // this key", and a test injecting a write fault wants both.
        let injected = self.check(FaultOp::PutAtomic, uri)?;
        if injected.lands_first() {
            let _ = self.inner.put_overwrite(uri, bytes.clone()).await;
        }
        injected.after_landing()?;
        self.inner.put_overwrite(uri, bytes).await
    }
    async fn put_if_match(
        &self,
        uri: &str,
        bytes: Bytes,
        expected_etag: Option<&str>,
    ) -> Result<Option<String>, StorageError> {
        if expected_etag.is_none() {
            self.create_only_puts.fetch_add(1, Ordering::SeqCst);
        }
        let injected = self.check(FaultOp::PutIfMatch, uri)?;
        if injected.lands_first() {
            let _ = self
                .inner
                .put_if_match(uri, bytes.clone(), expected_etag)
                .await;
        }
        injected.after_landing()?;
        self.inner.put_if_match(uri, bytes, expected_etag).await
    }
    async fn put_multipart(
        &self,
        uri: &str,
    ) -> Result<Box<dyn object_store::MultipartUpload>, StorageError> {
        self.inner.put_multipart(uri).await
    }
    async fn delete(&self, uri: &str) -> Result<(), StorageError> {
        let in_flight = self.deletes_in_flight.fetch_add(1, Ordering::SeqCst) + 1;
        self.most_deletes_in_flight
            .fetch_max(in_flight, Ordering::SeqCst);
        // Yield once, so every delete a caller has issued together is under
        // way here before any finishes, and the gauge counts them all.
        tokio::task::yield_now().await;
        let result = async {
            let injected = self.check(FaultOp::Delete, uri)?;
            if injected.lands_first() {
                let _ = self.inner.delete(uri).await;
            }
            injected.after_landing()?;
            self.inner.delete(uri).await
        }
        .await;
        self.deletes_in_flight.fetch_sub(1, Ordering::SeqCst);
        result
    }
    async fn delete_once(&self, uri: &str) -> Result<(), StorageError> {
        let injected = self.check(FaultOp::DeleteOnce, uri)?;
        if injected.lands_first() {
            let _ = self.inner.delete_once(uri).await;
        }
        injected.after_landing()?;
        self.inner.delete_once(uri).await
    }
    async fn list_with_prefix_metadata(
        &self,
        prefix: &str,
    ) -> Result<Vec<(String, ObjectMeta)>, StorageError> {
        self.lists
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(prefix.to_string());
        self.inner.list_with_prefix_metadata(prefix).await
    }
    fn object_store_handle(
        &self,
        _uri: &str,
    ) -> Option<(Arc<dyn object_store::ObjectStore>, object_store::path::Path)> {
        // Deliberately withheld: the raw handle would let parquet/SQL
        // readers issue range GETs that bypass the fault rules entirely.
        // `None` routes those callers onto the whole-object fallback,
        // which flows through the checked methods above.
        None
    }
    fn usage_meter(&self) -> Arc<UsageMeter> {
        self.inner.usage_meter()
    }
}

#[cfg(test)]
mod tests {
    use tempfile::TempDir;

    use super::*;
    use crate::storage::LocalFsStorageProvider;

    /// Unmatched operations pass through untouched; matched rules burn
    /// down; `clear` disarms; the passthrough surface (multipart handle,
    /// withheld object-store handle, delegated meter) behaves as
    /// documented.
    #[tokio::test]
    async fn rules_burn_down_and_passthroughs_stay_transparent() {
        let dir = TempDir::new().expect("tempdir");
        let local: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("local"));
        let faults = FaultStorage::wrap(local);

        faults
            .put_atomic("data/a.bin", Bytes::from_static(b"abc"))
            .await
            .expect("no rules armed");

        faults.fail(FaultOp::Get, "data/", 1);
        assert!(faults.get("data/a.bin").await.is_err(), "armed rule fires");
        assert_eq!(faults.fired(), 1);
        let (bytes, _) = faults.get("data/a.bin").await.expect("rule burned down");
        assert_eq!(bytes.as_ref(), b"abc");

        // The kind is per-rule: a precondition rule models a lost CAS, not
        // a broken store, and callers distinguish the two.
        faults.fail_with(FaultKind::Precondition, FaultOp::PutIfMatch, "data/", 1);
        let err = faults
            .put_if_match("data/a.bin", Bytes::from_static(b"xyz"), None)
            .await
            .expect_err("armed precondition rule fires");
        assert!(
            matches!(err, StorageError::PreconditionFailed { .. }),
            "expected PreconditionFailed, got {err:?}"
        );

        faults.fail(FaultOp::Get, "data/", 1);
        faults.clear();
        faults
            .get("data/a.bin")
            .await
            .expect("cleared rules never fire");
        assert_eq!(
            faults.fired(),
            2,
            "the get and the precondition rule fired, nothing since"
        );

        // Passthroughs: multipart reaches the inner provider, the raw
        // object-store handle is withheld, the meter is the inner one.
        let mut upload = faults.put_multipart("data/m.bin").await.expect("multipart");
        upload.abort().await.expect("abort");
        assert!(faults.object_store_handle("data/a.bin").is_none());
        let _ = faults.usage_meter();
        let listed = faults
            .list_with_prefix_metadata("data/")
            .await
            .expect("listing delegates");
        assert_eq!(listed.len(), 1, "only the seeded object");
    }

    /// A lost response lands the call and returns what its re-issue sees: a
    /// create-only PUT meets the object it just wrote.
    #[tokio::test]
    async fn a_lost_response_lands_the_call_and_returns_its_reissue() {
        let dir = TempDir::new().expect("tempdir");
        let local: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("local"));
        let faults = FaultStorage::wrap(local);

        faults.fail_with(FaultKind::ResponseLost, FaultOp::PutAtomic, "data/", 1);
        let err = faults
            .put_atomic("data/a.bin", Bytes::from_static(b"abc"))
            .await
            .expect_err("the re-issue meets the first write");
        assert!(
            matches!(err, StorageError::PreconditionFailed { .. }),
            "expected PreconditionFailed, got {err:?}"
        );
        assert_eq!(faults.fired(), 1);
        let (bytes, _) = faults
            .get("data/a.bin")
            .await
            .expect("the first write landed");
        assert_eq!(bytes.as_ref(), b"abc");
    }
}
