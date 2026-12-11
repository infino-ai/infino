// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! The storage-root probe behind `Connection::check_storage`.
//!
//! Nothing else on the public surface can tell a usable object-store root
//! from a broken one. A missing bucket reads as an empty catalog, because
//! the catalog read maps every 404 to "fresh root", and read-only
//! credentials pass until the first write. The probe asks the store
//! directly: list the root (a 404 there means the bucket or container is
//! missing), then write and delete one small object (a refusal there means
//! the credentials cannot write).

use std::{
    error::Error,
    fmt::{Display, Formatter, Result as FmtResult},
    process,
    sync::atomic::{AtomicU64, Ordering},
    time::{SystemTime, UNIX_EPOCH},
};

use bytes::Bytes;
use thiserror::Error;

use crate::storage::{StorageError, StorageProvider};

/// Prefix every probe object is written under, so a leftover (a crash
/// between the write and the delete) is easy to recognise and sweep.
const PROBE_PREFIX: &str = "_infino_probe";

/// Body of the probe object. Non-empty, so a store that treats a
/// zero-byte write specially still exercises a real upload.
const PROBE_PAYLOAD: &[u8] = b"infino storage check";

/// Distinguishes probes started in the same nanosecond by one process.
static PROBE_SEQ: AtomicU64 = AtomicU64::new(0);

/// Which kind of access a refused operation needed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StorageAccess {
    /// Listing the root: the credentials cannot read it.
    Read,
    /// Writing or deleting the probe object: the credentials are read-only.
    Write,
}

impl Display for StorageAccess {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        match self {
            StorageAccess::Read => f.write_str("read"),
            StorageAccess::Write => f.write_str("write"),
        }
    }
}

/// Why `Connection::check_storage` found the storage root unusable.
///
/// [`Transient`](Self::Transient) is the only variant worth retrying; every
/// other variant needs a change to the URI, the credentials or the store.
/// Classification of a failure into transient or permanent follows the
/// storage backend, which treats any error it cannot place as transient, so
/// a persistently wrong endpoint can also surface as `Transient`.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum StorageCheckError {
    /// The bucket or container does not exist (a 404 on the LIST of the
    /// root). Usually a misspelled name, or a bucket not yet created.
    #[error("the bucket or container does not exist: {detail}")]
    BucketMissing {
        /// What the store reported.
        detail: String,
    },

    /// The store refused the credentials.
    #[error("permission denied: the credentials cannot {access} the storage root: {detail}")]
    PermissionDenied {
        /// Whether reading (list) or writing (probe object) was refused.
        access: StorageAccess,
        /// What the store reported.
        detail: String,
    },

    /// A timeout, a 5xx or a connection error that outlasted the client's
    /// own retries. The same call may succeed later.
    #[error("storage temporarily unavailable: {source}")]
    Transient {
        /// The underlying failure.
        #[source]
        source: Box<dyn Error + Send + Sync>,
    },

    /// Any other failure the store reported. Retrying will not help.
    #[error("storage check failed: {source}")]
    Other {
        /// The underlying failure.
        #[source]
        source: Box<dyn Error + Send + Sync>,
    },
}

impl StorageCheckError {
    /// Whether trying the check again might succeed.
    pub fn is_transient(&self) -> bool {
        matches!(self, StorageCheckError::Transient { .. })
    }

    /// Message for a connection that has no storage root to probe.
    #[cfg(feature = "remote")]
    pub(crate) fn no_storage_root(message: &str) -> Self {
        StorageCheckError::Other {
            source: message.into(),
        }
    }
}

/// Map a storage failure to a check error. `access` is the access the
/// failed step needed, used only when the store refused the credentials.
fn classify(error: StorageError, access: StorageAccess) -> StorageCheckError {
    match error {
        // Any step that reports a missing object means the root is gone: the
        // probe only ever names its own object, never one that should exist.
        StorageError::NotFound { .. } => StorageCheckError::BucketMissing {
            detail: error.to_string(),
        },
        StorageError::PermissionDenied { .. } => StorageCheckError::PermissionDenied {
            access,
            detail: error.to_string(),
        },
        StorageError::TransientExhausted { .. } => StorageCheckError::Transient {
            source: Box::new(error),
        },
        _ => StorageCheckError::Other {
            source: Box::new(error),
        },
    }
}

/// A key no other probe, in this process or another, will write.
fn probe_key() -> String {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let seq = PROBE_SEQ.fetch_add(1, Ordering::Relaxed);
    format!("{PROBE_PREFIX}/{}-{nanos}-{seq}", process::id())
}

/// Probe the storage root: list at most one key, then write and delete a
/// small object. Leaves nothing behind when it succeeds.
pub(crate) async fn check_root(storage: &dyn StorageProvider) -> Result<(), StorageCheckError> {
    storage
        .list_first_key("")
        .await
        .map_err(|e| classify(e, StorageAccess::Read))?;

    let key = probe_key();
    if let Err(error) = storage
        .put_atomic(&key, Bytes::from_static(PROBE_PAYLOAD))
        .await
    {
        // A transient failure can leave the object written with only the
        // response lost; remove it if so. The result is ignored because the
        // write error is the one worth reporting.
        if matches!(error, StorageError::TransientExhausted { .. }) {
            let _ = storage.delete_once(&key).await;
        }
        return Err(classify(error, StorageAccess::Write));
    }

    // A delete the store refuses leaves the probe object behind. That is the
    // same read-only-credentials failure, reported by the step that hit it.
    storage
        .delete(&key)
        .await
        .map_err(|e| classify(e, StorageAccess::Write))
}

#[cfg(test)]
mod tests {
    use std::{io::Error as IoError, sync::Arc};

    use tempfile::TempDir;

    use super::*;
    use crate::{
        storage::LocalFsStorageProvider,
        test_helpers::fault_storage::{FaultKind, FaultOp, FaultStorage},
    };

    const URI: &str = "s3://bucket/key";

    fn transient() -> StorageError {
        StorageError::TransientExhausted {
            uri: URI.to_string(),
            source: Box::new(IoError::other("503")),
        }
    }

    /// A LocalFs root, wrapped so a test can arm failures on it.
    fn faulty_root() -> (TempDir, Arc<FaultStorage>) {
        let dir = TempDir::new().expect("tempdir");
        let local = LocalFsStorageProvider::new(dir.path()).expect("local fs");
        (dir, FaultStorage::wrap(Arc::new(local)))
    }

    /// Keys left under the probe prefix.
    async fn leftovers(storage: &dyn StorageProvider) -> Vec<String> {
        storage
            .list_with_prefix(PROBE_PREFIX)
            .await
            .expect("list probe prefix")
    }

    #[test]
    fn not_found_is_bucket_missing() {
        let error = classify(
            StorageError::NotFound {
                uri: URI.to_string(),
            },
            StorageAccess::Read,
        );
        assert!(matches!(error, StorageCheckError::BucketMissing { .. }));
    }

    #[test]
    fn permission_denied_carries_the_access_of_the_failed_step() {
        for access in [StorageAccess::Read, StorageAccess::Write] {
            let error = classify(
                StorageError::PermissionDenied {
                    uri: URI.to_string(),
                },
                access,
            );
            match error {
                StorageCheckError::PermissionDenied { access: got, .. } => assert_eq!(got, access),
                other => panic!("expected PermissionDenied, got {other:?}"),
            }
        }
    }

    #[test]
    fn transient_is_the_only_retryable_class() {
        assert!(classify(transient(), StorageAccess::Read).is_transient());
        for permanent in [
            StorageError::PreconditionFailed {
                uri: URI.to_string(),
            },
            StorageError::Permanent {
                uri: URI.to_string(),
                source: Box::new(IoError::other("bad request")),
            },
        ] {
            assert!(!classify(permanent, StorageAccess::Write).is_transient());
        }
    }

    #[tokio::test]
    async fn healthy_root_passes_and_leaves_no_probe_behind() {
        let (_dir, storage) = faulty_root();
        check_root(storage.as_ref()).await.expect("healthy root");
        assert!(leftovers(storage.as_ref()).await.is_empty());
    }

    #[tokio::test]
    async fn refused_write_is_a_write_permission_error() {
        let (_dir, storage) = faulty_root();
        storage.fail_with(
            FaultKind::PermissionDenied,
            FaultOp::PutAtomic,
            PROBE_PREFIX,
            1,
        );
        match check_root(storage.as_ref()).await {
            Err(StorageCheckError::PermissionDenied { access, .. }) => {
                assert_eq!(access, StorageAccess::Write)
            }
            other => panic!("expected write PermissionDenied, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn refused_delete_is_reported_and_names_the_leftover() {
        let (_dir, storage) = faulty_root();
        storage.fail_with(
            FaultKind::PermissionDenied,
            FaultOp::Delete,
            PROBE_PREFIX,
            1,
        );
        match check_root(storage.as_ref()).await {
            Err(StorageCheckError::PermissionDenied { access, .. }) => {
                assert_eq!(access, StorageAccess::Write)
            }
            other => panic!("expected write PermissionDenied, got {other:?}"),
        }
        assert_eq!(leftovers(storage.as_ref()).await.len(), 1);
    }

    #[tokio::test]
    async fn exhausted_write_retries_are_transient_and_cleaned_up() {
        let (_dir, storage) = faulty_root();
        // Lands, then reports failure: the probe object exists but the
        // caller never heard so.
        storage.fail_with(
            FaultKind::LandedThenFailed,
            FaultOp::PutAtomic,
            PROBE_PREFIX,
            1,
        );
        let error = check_root(storage.as_ref()).await.expect_err("must fail");
        assert!(error.is_transient(), "got {error:?}");
        assert!(leftovers(storage.as_ref()).await.is_empty());
    }
}
