// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! LocalFS-backed [`StorageProvider`].
//!
//! Wraps `object_store::local::LocalFileSystem` so the same
//! supertable code paths exercise both LocalFS (dev / tests /
//! single-node) and S3 (production / multi-node) without
//! backend-specific branching above the storage trait.
//!
//! The path scoping is: every URI handed to a method is
//! relative to the `root` passed at construction. So
//! `provider.get("data/seg-abc.sf.parquet")` reads
//! `<root>/data/seg-abc.sf.parquet`. No upward traversal — paths with
//! `..` get rejected by `object_store::path::Path`.

use std::{
    fs::File,
    io::{self, Read},
    ops::Range,
    path::{Path, PathBuf},
    sync::Arc,
};

use async_trait::async_trait;
use bytes::Bytes;
use futures::TryStreamExt;
use object_store::{
    Error as ObjError, MultipartUpload, ObjectStore, ObjectStoreExt, PutMode, PutOptions,
    PutPayload, local::LocalFileSystem, path::Path as ObjPath,
};

use super::{
    CATALOG_PATH, ObjectMeta, StorageError, StorageProvider, child_prefix_names, counting,
};
use crate::{
    runtime_bridge::{carry_span, off_the_worker},
    runtime_metrics::io::UsageMeter,
    utils::trace::record,
};

#[derive(Debug)]
pub struct LocalFsStorageProvider {
    root: PathBuf,
    store: Arc<LocalFileSystem>,
    // Serializes conditional-PUT contenders within this process so
    // they `.await` each other instead of piling up on `flock`,
    // which would starve the tokio worker pool.
    commit_lock: Arc<tokio::sync::Mutex<()>>,
    meter: Arc<UsageMeter>,
}

impl LocalFsStorageProvider {
    /// Construct a new LocalFS-backed provider rooted at
    /// `root`. The directory is created (recursively) if it
    /// doesn't exist; surfacing
    /// [`StorageError::Permanent`] only if creation fails
    /// (permission denied, parent doesn't exist + we can't
    /// mkdir, etc.).
    pub fn new(root: impl Into<PathBuf>) -> Result<Self, StorageError> {
        Self::new_with_meter(root, UsageMeter::process_default())
    }

    /// Like [`Self::new`], but records into the given connection meter.
    pub fn new_with_meter(
        root: impl Into<PathBuf>,
        meter: Arc<UsageMeter>,
    ) -> Result<Self, StorageError> {
        let root: PathBuf = root.into();
        std::fs::create_dir_all(&root).map_err(|e| StorageError::Permanent {
            uri: root.display().to_string(),
            source: Box::new(e),
        })?;
        let store =
            LocalFileSystem::new_with_prefix(&root).map_err(|e| StorageError::Permanent {
                uri: root.display().to_string(),
                source: Box::new(e),
            })?;
        Ok(Self {
            root,
            store: Arc::new(store),
            commit_lock: Arc::new(tokio::sync::Mutex::new(())),
            meter,
        })
    }

    /// Filesystem root this provider is scoped to. Useful for
    /// tests that need to inspect on-disk state directly.
    pub fn root(&self) -> &PathBuf {
        &self.root
    }

    fn path(uri: &str) -> Result<ObjPath, StorageError> {
        ObjPath::parse(uri).map_err(|e| StorageError::Permanent {
            uri: uri.into(),
            source: Box::new(e),
        })
    }

    /// The etag this provider reports for an object at `path` whose size is
    /// `size` and whose metadata etag is `meta_etag`: a content hash (one extra
    /// body read) where [`reports_content_etag`] says so, else the metadata
    /// etag. Used by `head` and
    /// the conditional-PUT compare, so both agree with what `get` reports.
    async fn reported_etag(
        &self,
        path: &ObjPath,
        size: u64,
        meta_etag: Option<String>,
    ) -> Result<Option<String>, ObjError> {
        if reports_content_etag(path.as_ref(), size) {
            let bytes = self.store.get(path).await?.bytes().await?;
            Ok(Some(content_etag(&bytes)))
        } else {
            Ok(meta_etag)
        }
    }
}

/// Objects at or below this size get a **content-derived** etag (a blake3 hash
/// of the body) instead of object_store's `inode-mtime-size` metadata etag.
///
/// The metadata etag can collide across a rewrite: a staged-file rename can
/// reuse the freed inode, the size is unchanged when the body is fixed-width,
/// and the `as_micros()` mtime can land in the same microsecond — so two
/// *different* bodies share an etag and a conditional read
/// (`get_if_none_match`) misses a real change. That bites the tiny,
/// frequently-rewritten manifest pointer: a reader that probed it before a
/// commit would keep being told "not modified" and serve the pre-commit
/// (empty) manifest. A content hash cannot collide. Larger objects are
/// immutable and content-addressed (their URIs already are hashes) and are
/// never conditionally probed, so they keep the cheap metadata etag and are
/// never hashed on the read path, except the catalog ([`reports_content_etag`]).
const CONTENT_ETAG_MAX_BYTES: u64 = 4096;

/// Whether this provider reports a content etag for the object at `uri` of
/// `size` bytes: every small object, and the catalog at any size. The catalog
/// is the one large object rewritten in place and read with conditional
/// requests, so a repeated metadata etag would serve a stale catalog, and its
/// compare-and-swap commit could overwrite a concurrent one. Hashing it costs
/// about a sixth of parsing it, and only its readers and committers pay.
fn reports_content_etag(uri: &str, size: u64) -> bool {
    size <= CONTENT_ETAG_MAX_BYTES
        || uri
            .strip_suffix(CATALOG_PATH)
            .is_some_and(|root| root.is_empty() || root.ends_with('/'))
}

/// Content-derived etag for a small object body. The `c:` prefix keeps it
/// distinct from object_store's `inode-mtime-size` metadata form.
fn content_etag(bytes: &[u8]) -> String {
    format!("c:{}", blake3::hash(bytes).to_hex())
}

/// The file's bytes, or its first [`CONTENT_ETAG_MAX_BYTES`] and one more.
fn read_small(path: &Path) -> io::Result<Vec<u8>> {
    let mut bytes = Vec::new();
    File::open(path)?
        .take(CONTENT_ETAG_MAX_BYTES + 1)
        .read_to_end(&mut bytes)?;
    Ok(bytes)
}

/// Translate an `object_store::Error` to our `StorageError`.
///
/// The mapping:
/// - `NotFound` → `NotFound`
/// - `AlreadyExists` / `Precondition` → `PreconditionFailed`
/// - everything else → `Permanent` (object_store has already
///   retried transient failures internally per its
///   `RetryConfig`; by the time we see one here it's
///   exhausted)
fn translate(uri: &str, e: ObjError) -> StorageError {
    match e {
        ObjError::NotFound { .. } => StorageError::NotFound { uri: uri.into() },
        ObjError::AlreadyExists { .. } | ObjError::Precondition { .. } => {
            StorageError::PreconditionFailed { uri: uri.into() }
        }
        // Refused credentials, kept apart from `Permanent`: the URI is
        // fine and the same call with valid credentials can succeed.
        ObjError::PermissionDenied { .. } | ObjError::Unauthenticated { .. } => {
            StorageError::PermissionDenied { uri: uri.into() }
        }
        ObjError::Generic { source, .. } => StorageError::TransientExhausted {
            uri: uri.into(),
            source,
        },
        other => StorageError::Permanent {
            uri: uri.into(),
            source: Box::new(other),
        },
    }
}

#[async_trait]
impl StorageProvider for LocalFsStorageProvider {
    async fn head(&self, uri: &str) -> Result<ObjectMeta, StorageError> {
        let path = Self::path(uri)?;
        let meta = self
            .store
            .head(&path)
            .await
            .map_err(|e| translate(uri, e))?;
        self.meter.record_head();
        let size = meta.size as u64;
        let etag = self
            .reported_etag(&path, size, meta.e_tag)
            .await
            .map_err(|e| translate(uri, e))?;
        Ok(ObjectMeta {
            size,
            etag,
            last_modified: meta.last_modified.into(),
        })
    }

    #[cfg_attr(
        feature = "detailed-tracing",
        tracing::instrument(skip_all, fields(uri = uri, len = tracing::field::Empty))
    )]
    async fn get(&self, uri: &str) -> Result<(Bytes, ObjectMeta), StorageError> {
        let path = Self::path(uri)?;
        let result = self.store.get(&path).await.map_err(|e| translate(uri, e))?;
        // `GetResult.meta` matches the version we're about to
        // read — no separate HEAD needed to capture the etag.
        let size = result.meta.size as u64;
        let meta_etag = result.meta.e_tag.clone();
        let last_modified = result.meta.last_modified.into();
        let bytes = result.bytes().await.map_err(|e| translate(uri, e))?;
        self.meter.record_get(uri, None, bytes.len() as u64);
        record("len", bytes.len() as u64);
        // Small objects report a content-derived etag (the body is already in
        // hand, so this is just a hash) so conditional reads can't be fooled by
        // a colliding metadata etag; see `CONTENT_ETAG_MAX_BYTES`.
        let etag = if reports_content_etag(uri, size) {
            Some(content_etag(&bytes))
        } else {
            meta_etag
        };
        let meta = ObjectMeta {
            size,
            etag,
            last_modified,
        };
        Ok((bytes, meta))
    }

    fn has_etag_blocking(&self, uri: &str, etag: &str) -> bool {
        // The store's own mapping: its root stays the directory it opened,
        // also when a link in the path given for it now points elsewhere.
        let Some(path) = Self::path(uri)
            .ok()
            .and_then(|path| self.store.path_to_filesystem(&path).ok())
        else {
            return false;
        };
        let Ok(bytes) = off_the_worker(|| read_small(&path)) else {
            return false;
        };
        self.meter.record_get(uri, None, bytes.len() as u64);
        // A longer object is cut short here, so it can't be compared.
        bytes.len() as u64 <= CONTENT_ETAG_MAX_BYTES && content_etag(&bytes) == etag
    }

    #[cfg_attr(
        feature = "detailed-tracing",
        tracing::instrument(skip_all, fields(uri = uri, len = range.end - range.start))
    )]
    async fn get_range(&self, uri: &str, range: Range<u64>) -> Result<Bytes, StorageError> {
        let path = Self::path(uri)?;
        let requested = (range.start, range.end);
        let out = self
            .store
            .get_range(&path, range)
            .await
            .map_err(|e| translate(uri, e));
        if let Ok(b) = &out {
            self.meter.record_get(uri, Some(requested), b.len() as u64);
        }
        out
    }

    async fn put_atomic(&self, uri: &str, bytes: Bytes) -> Result<Option<String>, StorageError> {
        let path = Self::path(uri)?;
        let n = bytes.len() as u64;
        // Report the same content etag `get`/`head` would for a small object,
        // so a caller carrying this value into a later conditional read matches.
        let content = reports_content_etag(uri, n).then(|| content_etag(&bytes));
        let opts = PutOptions {
            mode: PutMode::Create,
            ..Default::default()
        };
        let out = self
            .store
            .put_opts(&path, PutPayload::from_bytes(bytes), opts)
            .await
            .map(|r| content.or(r.e_tag))
            .map_err(|e| translate(uri, e));
        if out.is_ok() {
            self.meter.record_put(n);
        }
        out
    }

    async fn put_overwrite(&self, uri: &str, bytes: Bytes) -> Result<(), StorageError> {
        let path = Self::path(uri)?;
        let opts = PutOptions {
            mode: PutMode::Overwrite,
            ..Default::default()
        };
        self.store
            .put_opts(&path, PutPayload::from_bytes(bytes), opts)
            .await
            .map(|_| ())
            .map_err(|e| translate(uri, e))
    }
    async fn put_if_match(
        &self,
        uri: &str,
        bytes: Bytes,
        expected_etag: Option<&str>,
    ) -> Result<Option<String>, StorageError> {
        let path = Self::path(uri)?;
        match expected_etag {
            // None == create-only-if-absent. Same as put_atomic.
            None => {
                let n = bytes.len() as u64;
                let content = reports_content_etag(uri, n).then(|| content_etag(&bytes));
                let opts = PutOptions {
                    mode: PutMode::Create,
                    ..Default::default()
                };
                let out = self
                    .store
                    .put_opts(&path, PutPayload::from_bytes(bytes), opts)
                    .await
                    .map(|r| content.or(r.e_tag))
                    .map_err(|e| translate(uri, e));
                if out.is_ok() {
                    self.meter.record_put(n);
                }
                out
            }
            // Some(tag) == update-if-etag-matches.
            //
            // `object_store::LocalFileSystem` doesn't implement
            // `PutMode::Update` directly (it surfaces `NotImplemented`).
            // We implement etag-conditional update as
            // read-then-overwrite, bracketed by an advisory
            // `flock` on `<root>/_supertable/.lock` so two
            // processes can't both observe the same prior etag
            // and race the overwrite. POSIX `flock` releases on
            // fd close, so the lock file drops at the end of
            // this branch and the next contender proceeds.
            // S3 / GCS providers use native conditional PUT and
            // don't need this scaffolding — see
            // `S3StorageProvider::put_if_match`.
            Some(expected) => {
                use fs4::tokio::AsyncFileExt;
                // In-process contenders wait here instead of piling up
                // on `flock` below, which is a blocking syscall and
                // would starve the tokio worker pool. An async mutex
                // yields while waiting, so concurrent writers to
                // DIFFERENT pointers (the user/hidden dual-write
                // `join!`) serialize briefly instead of deadlocking.
                let _guard = self.commit_lock.lock().await;

                // Scope the advisory lock to the *pointer's own directory*, not
                // a single root-level `_supertable/.lock`. A `PrefixedStorageProvider`
                // (e.g. the hidden vector index) delegates here with a prefixed
                // `uri`, so a root-level lock would be SHARED across the user table
                // and the hidden table. The dual-write commit
                // `join!(persist_user, publish_hidden)` then deadlocks: both write
                // their (distinct) pointer, both `flock` the *same* file on one
                // thread, and the blocking `flock` (held across the head+put awaits)
                // never releases. Per-directory locks keep distinct pointers
                // independent while still serializing writers to the *same* pointer.
                let lock_path = Path::new(uri)
                    .parent()
                    .map(|d| self.root.join(d).join(".lock"))
                    .unwrap_or_else(|| self.root.join("_supertable").join(".lock"));
                // The pointer commit path already creates
                // `_supertable/` on the first write; doing it
                // here too is idempotent + makes the lock
                // robust against any other call site that
                // routes through put_if_match before the
                // pointer commits.
                if let Some(parent) = lock_path.parent() {
                    let _ = tokio::fs::create_dir_all(parent).await;
                }
                let lock_file = tokio::fs::OpenOptions::new()
                    .create(true)
                    .read(true)
                    .write(true)
                    .truncate(false)
                    .open(&lock_path)
                    .await
                    .map_err(|e| StorageError::Permanent {
                        uri: uri.into(),
                        source: Box::new(e),
                    })?;
                // `flock` is a blocking syscall; run it on the
                // blocking pool so it can't stall a tokio worker.
                let lock_file = tokio::task::spawn_blocking(carry_span(move || {
                    lock_file.lock_exclusive().map(|_| lock_file)
                }))
                .await
                .map_err(|e| StorageError::Permanent {
                    uri: uri.into(),
                    source: Box::new(e),
                })?
                .map_err(|e| StorageError::Permanent {
                    uri: uri.into(),
                    source: Box::new(e),
                })?;

                let result: Result<Option<String>, StorageError> = async {
                    let current = self
                        .store
                        .head(&path)
                        .await
                        .map_err(|e| translate(uri, e))?;
                    // Compare the etag this provider *reports* (a content hash
                    // for the small pointer), so the CAS agrees with the value a
                    // caller captured via `get`/`head` — not object_store's
                    // collision-prone metadata etag.
                    let current_etag = self
                        .reported_etag(&path, current.size as u64, current.e_tag)
                        .await
                        .map_err(|e| translate(uri, e))?;
                    if current_etag.as_deref().unwrap_or("") != expected {
                        return Err(StorageError::PreconditionFailed { uri: uri.into() });
                    }
                    let put_bytes = bytes.len() as u64;
                    let content =
                        reports_content_etag(uri, put_bytes).then(|| content_etag(&bytes));
                    let opts = PutOptions {
                        mode: PutMode::Overwrite,
                        ..Default::default()
                    };
                    let out = self
                        .store
                        .put_opts(&path, PutPayload::from_bytes(bytes), opts)
                        .await
                        .map(|r| content.or(r.e_tag))
                        .map_err(|e| translate(uri, e));
                    if out.is_ok() {
                        self.meter.record_put(put_bytes);
                    }
                    out
                }
                .await;
                // `lock_file` drops here → POSIX flock
                // releases when the fd closes. Best-effort
                // explicit unlock too, ignoring failures (the
                // kernel cleans up regardless).
                let _ = lock_file.unlock_async().await;
                result
            }
        }
    }

    async fn put_multipart(&self, uri: &str) -> Result<Box<dyn MultipartUpload>, StorageError> {
        let path = Self::path(uri)?;
        let upload = self
            .store
            .put_multipart(&path)
            .await
            .map_err(|e| translate(uri, e))?;
        // CreateMultipartUpload is billable; count only after the session exists.
        self.meter.record_put(0);
        Ok(counting::wrap_multipart(upload, Arc::clone(&self.meter)))
    }

    async fn delete(&self, uri: &str) -> Result<(), StorageError> {
        let path = Self::path(uri)?;
        match self.store.delete(&path).await {
            Ok(()) => {
                self.meter.record_delete();
                Ok(())
            }
            // Idempotent delete: NotFound is success for the caller.
            Err(ObjError::NotFound { .. }) => {
                self.meter.record_delete();
                Ok(())
            }
            Err(e) => Err(translate(uri, e)),
        }
    }

    async fn list_with_prefix_metadata(
        &self,
        prefix: &str,
    ) -> Result<Vec<(String, ObjectMeta)>, StorageError> {
        let path = ObjPath::from(prefix);
        let mut stream = self.store.list(Some(&path));
        // LIST is billable once the stream exists; a mid-iteration failure
        // must not undercount the request.
        self.meter.record_list();
        let mut out = Vec::new();
        while let Some(meta) = stream.try_next().await.map_err(|e| translate(prefix, e))? {
            out.push((
                meta.location.to_string(),
                ObjectMeta {
                    size: meta.size,
                    etag: meta.e_tag,
                    last_modified: meta.last_modified.into(),
                },
            ));
        }
        Ok(out)
    }

    async fn list_child_prefixes(&self, prefix: &str) -> Result<Vec<String>, StorageError> {
        let path = Self::path(prefix)?;
        self.meter.record_list();
        child_prefix_names(self.store.as_ref(), &path)
            .await
            .map_err(|e| translate(prefix, e))
    }

    fn object_store_handle(&self, uri: &str) -> Option<(Arc<dyn ObjectStore>, ObjPath)> {
        // The prefix (root) is baked into the LocalFileSystem store, so
        // the object key is the bare uri. Wrap so parquet range GETs issued
        // against this handle share this provider's UsageMeter.
        let path = Self::path(uri).ok()?;
        Some((
            counting::wrap_object_store(
                Arc::clone(&self.store) as Arc<dyn ObjectStore>,
                Arc::clone(&self.meter),
            ),
            path,
        ))
    }

    fn usage_meter(&self) -> Arc<UsageMeter> {
        Arc::clone(&self.meter)
    }

    fn local_path(&self, uri: &str) -> Option<PathBuf> {
        // The provider root is baked into the store; the object key is the bare
        // (normalized) uri. Rebuild the on-disk path so a caller can mmap the
        // file directly. `object_store`'s `LocalFileSystem` maps each *decoded*
        // path segment to a filesystem component, so we join the decoded parts
        // (`PathPart::as_ref`), not `ObjPath::to_string()` (which re-emits the
        // percent-ENCODED form and would diverge for keys needing encoding).
        // Parsing through `ObjPath` first applies the same normalization the
        // read/write paths use.
        let path = Self::path(uri).ok()?;
        let mut fs_path = self.root.clone();
        for part in path.parts() {
            fs_path.push(part.as_ref());
        }
        Some(fs_path)
    }
}

#[cfg(test)]
mod tests {
    //! `StorageProvider` trait contract against
    //! `LocalFsStorageProvider`.
    //!
    //! Covers: round-trip put + get; head returns accurate
    //! size + etag presence; range-fetch over a known
    //! object; `put_atomic` rejects an already-existing
    //! target; `put_if_match` honors ETag preconditions
    //! (success + failure paths) — the OCC primitive the
    //! manifest-pointer commit rides on; `delete` is
    //! idempotent on a missing target; `get` / `head` /
    //! `get_range` return `NotFound` on missing; advisory
    //! flock file is created on `put_if_match` (the TOCTOU-
    //! closing path); `put_multipart` returns a handle.
    #[cfg(unix)]
    use std::os::unix::fs::symlink;
    use std::{
        error::Error,
        fs,
        time::{Duration, SystemTime},
    };

    use bytes::Bytes;
    use tempfile::TempDir;

    use super::*;
    use crate::storage::PrefixedStorageProvider;

    fn provider() -> (TempDir, LocalFsStorageProvider) {
        let dir = TempDir::new().expect("tempdir");
        let p = LocalFsStorageProvider::new(dir.path()).expect("provider");
        (dir, p)
    }

    #[tokio::test]
    async fn put_then_get_roundtrip() {
        let (_dir, p) = provider();
        let payload = Bytes::from_static(b"hello supertable storage");
        p.put_atomic("data/seg-abc.sf.parquet", payload.clone())
            .await
            .expect("put");
        let (got, _) = p.get("data/seg-abc.sf.parquet").await.expect("get");
        assert_eq!(got, payload);
    }

    #[tokio::test]
    async fn get_if_none_match_skips_unchanged_and_reads_changed() {
        // Exercises the trait's default conditional-get (plain get +
        // local etag compare) — the semantics every backend must
        // honor: matching etag → `None`; changed object → full body.
        let (_dir, p) = provider();
        let uri = "cond/pointer";
        p.put_atomic(uri, Bytes::from_static(b"v1"))
            .await
            .expect("put v1");
        let (_, meta) = p.get(uri).await.expect("get v1");
        let etag_v1 = meta.etag.expect("localfs reports etags");

        let unchanged = p.get_if_none_match(uri, &etag_v1).await.expect("probe");
        assert!(unchanged.is_none(), "matching etag answers not-modified");

        // Overwrite with different content (and length, so the
        // mtime+size etag can't collide within one clock tick).
        p.put_if_match(uri, Bytes::from_static(b"v2-longer"), Some(&etag_v1))
            .await
            .expect("cas overwrite");
        let changed = p
            .get_if_none_match(uri, &etag_v1)
            .await
            .expect("probe changed")
            .expect("changed object returns the body");
        assert_eq!(changed.0, Bytes::from_static(b"v2-longer"));
        assert_ne!(changed.1.etag.expect("etag"), etag_v1);
    }

    #[tokio::test]
    async fn small_object_etag_is_content_derived_so_same_length_rewrites_are_detected() {
        // Regression for a manifest-pointer stale read: object_store's
        // `inode-mtime-size` etag can repeat across a rewrite — a staged-file
        // rename reuses the freed inode, the body length is unchanged, and the
        // `as_micros()` mtime lands in the same microsecond — so a conditional
        // read of the tiny pointer misses a real commit and serves the stale
        // (empty) manifest. Small objects now carry a content-derived etag,
        // which changes iff the bytes change, even at identical length.
        let (_dir, p) = provider();
        let uri = "cond/pointer";

        p.put_atomic(uri, Bytes::from_static(b"aaaa"))
            .await
            .expect("put v1");
        let (_, meta1) = p.get(uri).await.expect("get v1");
        let etag1 = meta1.etag.expect("etag v1");
        assert!(
            etag1.starts_with("c:"),
            "small object reports a content etag, got {etag1}"
        );

        // Overwrite with a DIFFERENT body of the SAME length.
        p.put_if_match(uri, Bytes::from_static(b"bbbb"), Some(&etag1))
            .await
            .expect("cas overwrite");
        let (_, meta2) = p.get(uri).await.expect("get v2");
        assert_ne!(
            meta2.etag.expect("etag v2"),
            etag1,
            "a same-length content change must change the etag"
        );

        // The conditional probe with the stale etag must return the new body,
        // never a false not-modified.
        let changed = p
            .get_if_none_match(uri, &etag1)
            .await
            .expect("probe")
            .expect("same-length change must not read as not-modified");
        assert_eq!(changed.0, Bytes::from_static(b"bbbb"));
    }

    /// The blocking check says yes only for the object as it was read: not
    /// for another body of its length, a missing object, a directory, or one
    /// too long to compare.
    #[tokio::test]
    async fn a_blocking_etag_check_knows_only_an_unchanged_small_object() {
        let (_dir, p) = provider();
        let uri = "cond/pointer";
        let etag_of = async |uri: &str| p.get(uri).await.expect("get").1.etag.expect("etag");
        p.put_overwrite(uri, Bytes::from_static(b"aaaa"))
            .await
            .expect("put");
        let etag = etag_of(uri).await;
        assert!(p.has_etag_blocking(uri, &etag));

        p.put_overwrite(uri, Bytes::from_static(b"bbbb"))
            .await
            .expect("overwrite");
        assert!(!p.has_etag_blocking(uri, &etag));
        assert!(p.has_etag_blocking(uri, &etag_of(uri).await));

        p.delete(uri).await.expect("delete");
        assert!(!p.has_etag_blocking(uri, &etag));
        assert!(!p.has_etag_blocking("cond", &etag));

        let long = vec![7u8; CONTENT_ETAG_MAX_BYTES as usize + 1];
        p.put_overwrite("long", Bytes::from(long))
            .await
            .expect("put");
        assert!(!p.has_etag_blocking("long", &etag_of("long").await));
    }

    /// The blocking check reads the file the other reads do: under a prefix,
    /// and in the directory the provider opened once its link points at another.
    #[cfg(unix)]
    #[tokio::test]
    async fn a_blocking_etag_check_reads_the_file_a_get_reads() {
        let dir = TempDir::new().expect("tempdir");
        let (opened, copy, link) = (
            dir.path().join("opened"),
            dir.path().join("copy"),
            dir.path().join("link"),
        );
        for root in [&opened, &copy] {
            fs::create_dir_all(root.join("table")).expect("dir");
            fs::write(root.join("table/pointer"), "one").expect("write");
        }
        symlink(&opened, &link).expect("link");
        let p: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(&link).expect("provider"));
        let table = PrefixedStorageProvider::new(p, "table");
        let etag = table
            .get("pointer")
            .await
            .expect("get")
            .1
            .etag
            .expect("etag");
        assert!(table.has_etag_blocking("pointer", &etag));

        fs::remove_file(&link).expect("unlink");
        symlink(&copy, &link).expect("relink");
        fs::write(opened.join("table/pointer"), "two").expect("rewrite");
        assert!(!table.has_etag_blocking("pointer", &etag));
    }

    /// The catalog is rewritten in place at any size and read conditionally,
    /// so it reports a content etag even past [`CONTENT_ETAG_MAX_BYTES`]: two
    /// different bodies of one length never share an etag, whatever the
    /// inode and mtime, and a conditional read never calls a change
    /// unchanged. Other large objects keep the metadata etag.
    #[tokio::test]
    async fn the_catalog_reports_a_content_etag_at_any_size() {
        let (_dir, p) = provider();
        let large = usize::try_from(CONTENT_ETAG_MAX_BYTES).expect("small bound") * 4;
        let v1 = Bytes::from(vec![b'a'; large]);
        let v2 = Bytes::from(vec![b'b'; large]);

        for uri in [CATALOG_PATH.to_string(), format!("root/{CATALOG_PATH}")] {
            p.put_atomic(&uri, v1.clone()).await.expect("put v1");
            let (_, meta1) = p.get(&uri).await.expect("get v1");
            let etag1 = meta1.etag.expect("etag v1");
            assert!(etag1.starts_with("c:"), "{uri}: content etag, got {etag1}");
            assert_eq!(
                p.head(&uri).await.expect("head").etag.as_deref(),
                Some(etag1.as_str()),
                "{uri}: head reports what get reports"
            );

            p.put_if_match(&uri, v2.clone(), Some(&etag1))
                .await
                .expect("cas overwrite");
            let changed = p
                .get_if_none_match(&uri, &etag1)
                .await
                .expect("probe")
                .expect("a same-length change is never not-modified");
            assert_eq!(changed.0, v2);
            assert_ne!(changed.1.etag.as_deref(), Some(etag1.as_str()));
        }

        let other = "data/seg-large.sf.parquet";
        p.put_atomic(other, v1).await.expect("put other");
        let (_, meta) = p.get(other).await.expect("get other");
        assert!(
            !meta.etag.expect("etag").starts_with("c:"),
            "a large immutable object keeps its metadata etag"
        );
    }

    #[tokio::test]
    async fn head_returns_accurate_size() {
        let (_dir, p) = provider();
        let payload = Bytes::from_static(&[0xABu8; 1024]);
        p.put_atomic("data/seg-head.sf.parquet", payload)
            .await
            .expect("put");

        let meta = p.head("data/seg-head.sf.parquet").await.expect("head");
        assert_eq!(meta.size, 1024);
        // LocalFS surfaces an mtime-derived etag; other
        // backends may not. Assert presence, not value.
        assert!(meta.etag.is_some(), "LocalFS should surface an etag");
    }

    #[tokio::test]
    async fn get_range_reads_exact_slice() {
        let (_dir, p) = provider();
        let payload: Vec<u8> = (0u8..=255).collect();
        p.put_atomic("data/seg-range.sf.parquet", Bytes::from(payload.clone()))
            .await
            .expect("put");

        let slice = p
            .get_range("data/seg-range.sf.parquet", 32..64)
            .await
            .expect("range");
        assert_eq!(slice.as_ref(), &payload[32..64]);

        let tail = p
            .get_range("data/seg-range.sf.parquet", 255..256)
            .await
            .expect("range tail");
        assert_eq!(tail.as_ref(), &payload[255..256]);
    }

    #[tokio::test]
    async fn put_atomic_rejects_existing() {
        let (_dir, p) = provider();
        let payload = Bytes::from_static(b"first writer wins");
        p.put_atomic("manifest/manifest-1.json", payload.clone())
            .await
            .expect("first put");

        let err = p
            .put_atomic("manifest/manifest-1.json", Bytes::from_static(b"second"))
            .await
            .expect_err("second put must fail");
        assert!(
            matches!(err, StorageError::PreconditionFailed { .. }),
            "expected PreconditionFailed, got {err:?}"
        );

        let (got, _) = p
            .get("manifest/manifest-1.json")
            .await
            .expect("get after losing put");
        assert_eq!(got, payload);
    }

    #[tokio::test]
    async fn put_if_match_with_correct_etag_succeeds() {
        let (_dir, p) = provider();
        p.put_atomic("ptr/current", Bytes::from_static(b"v1"))
            .await
            .expect("initial");
        let meta = p.head("ptr/current").await.expect("head");
        let etag = meta.etag.expect("LocalFS etag");

        p.put_if_match("ptr/current", Bytes::from_static(b"v2"), Some(&etag))
            .await
            .expect("conditional update with correct etag");

        let (got, _) = p.get("ptr/current").await.expect("get v2");
        assert_eq!(got.as_ref(), b"v2");
    }

    #[tokio::test]
    async fn cas_conformance_holds() {
        let (_dir, p) = provider();
        crate::test_helpers::cas_conformance::cas_conformance(&p, "ptr/cas-conf", true).await;
    }

    #[tokio::test]
    async fn put_if_match_with_stale_etag_fails() {
        let (_dir, p) = provider();
        p.put_atomic("ptr/current", Bytes::from_static(b"v1"))
            .await
            .expect("initial");
        let stale_meta = p.head("ptr/current").await.expect("head v1");
        let stale_etag = stale_meta.etag.clone().expect("etag v1");

        // Legitimate writer wins the OCC race.
        p.put_if_match(
            "ptr/current",
            Bytes::from_static(b"v_intermediate"),
            Some(&stale_etag),
        )
        .await
        .expect("legitimate update");

        // Second writer with the now-stale etag must lose.
        let err = p
            .put_if_match(
                "ptr/current",
                Bytes::from_static(b"v_stale_writer"),
                Some(&stale_etag),
            )
            .await
            .expect_err("stale etag must fail");
        assert!(
            matches!(err, StorageError::PreconditionFailed { .. }),
            "expected PreconditionFailed, got {err:?}"
        );

        let (got, _) = p.get("ptr/current").await.expect("get");
        assert_eq!(got.as_ref(), b"v_intermediate");
    }

    #[tokio::test]
    async fn delete_is_idempotent() {
        let (_dir, p) = provider();
        p.put_atomic("data/orphan.sf.parquet", Bytes::from_static(b"x"))
            .await
            .expect("put");

        p.delete("data/orphan.sf.parquet")
            .await
            .expect("first delete");
        p.delete("data/orphan.sf.parquet")
            .await
            .expect("second delete (idempotent)");
        p.delete("data/never-existed.sf.parquet")
            .await
            .expect("delete of never-existing");
    }

    #[tokio::test]
    async fn missing_object_returns_not_found() {
        let (_dir, p) = provider();
        let err = p
            .head("data/no-such.sf.parquet")
            .await
            .expect_err("head missing");
        assert!(matches!(err, StorageError::NotFound { .. }));

        let err = p
            .get("data/no-such.sf.parquet")
            .await
            .expect_err("get missing");
        assert!(matches!(err, StorageError::NotFound { .. }));

        let err = p
            .get_range("data/no-such.sf.parquet", 0..1)
            .await
            .expect_err("get_range missing");
        assert!(matches!(err, StorageError::NotFound { .. }));
    }

    #[tokio::test]
    async fn put_at_nested_path_creates_dirs() {
        // Forward-slash-separated paths are object_store
        // idiom; LocalFileSystem creates intermediate dirs.
        let (_dir, p) = provider();
        p.put_atomic("a/b/c/d/leaf.bin", Bytes::from_static(b"deep"))
            .await
            .expect("nested put");
        let (got, _) = p.get("a/b/c/d/leaf.bin").await.expect("nested get");
        assert_eq!(got.as_ref(), b"deep");
    }

    #[tokio::test]
    async fn put_if_match_creates_pointer_directory_lock_file() {
        // `put_if_match`'s Some(etag) branch acquires an advisory flock on
        // `<root>/<pointer-parent>/.lock` (not a single root-level lock) so
        // distinct pointer paths — e.g. user table vs hidden index — do not
        // serialize each other. The lock file persists after the update.
        let dir = TempDir::new().expect("tempdir");
        let p = LocalFsStorageProvider::new(dir.path()).expect("provider");
        p.put_atomic("ptr/current", Bytes::from_static(b"v1"))
            .await
            .expect("initial");
        let etag = p
            .head("ptr/current")
            .await
            .expect("head")
            .etag
            .expect("etag");
        p.put_if_match("ptr/current", Bytes::from_static(b"v2"), Some(&etag))
            .await
            .expect("conditional update");

        let lock_path = dir.path().join("ptr").join(".lock");
        assert!(
            lock_path.exists(),
            "expected advisory lock file at {lock_path:?}"
        );
    }

    #[tokio::test]
    async fn put_multipart_returns_handle() {
        // Surface check only — driving real part PUTs
        // happens at the supertable commit layer.
        let (_dir, p) = provider();
        let mut upload = p
            .put_multipart("data/multipart-test.sf.parquet")
            .await
            .expect("multipart handle");
        upload.abort().await.expect("abort");
    }

    #[tokio::test]
    async fn list_with_prefix_returns_matching_keys() {
        let (_dir, p) = provider();
        for key in ["seg/a.parquet", "seg/b.parquet", "other/c.parquet"] {
            p.put_atomic(key, Bytes::from_static(b"x"))
                .await
                .expect("put");
        }
        let mut under_seg = p.list_with_prefix("seg").await.expect("list");
        under_seg.sort();
        assert_eq!(under_seg, vec!["seg/a.parquet", "seg/b.parquet"]);

        let all = p.list_with_prefix("").await.expect("list all");
        assert_eq!(all.len(), 3);

        let none = p
            .list_with_prefix("does-not-exist")
            .await
            .expect("list empty");
        assert!(none.is_empty());
    }

    #[tokio::test]
    async fn list_with_prefix_metadata_returns_mtime_and_size() {
        let (_dir, p) = provider();
        let before = SystemTime::now()
            .checked_sub(Duration::from_secs(2))
            .expect("parsing failed");
        p.put_atomic("data/a.parquet", Bytes::from_static(b"hello"))
            .await
            .expect("put");
        let after = SystemTime::now()
            .checked_add(Duration::from_secs(2))
            .expect("parsing failed");

        let mut entries = p
            .list_with_prefix_metadata("data/")
            .await
            .expect("list metadata");
        assert_eq!(entries.len(), 1);
        entries.sort_by_key(|(key, _)| key.clone());
        let (key, meta) = &entries[0];
        assert_eq!(key, "data/a.parquet");
        assert!(meta.last_modified >= before, "mtime too old");
        assert!(meta.last_modified <= after, "mtime in future");
        assert_eq!(meta.size, 5);
    }

    #[tokio::test]
    async fn object_store_handle_exposes_store_and_key() {
        let (_dir, p) = provider();
        let (_store, path) = p
            .object_store_handle("seg/x.parquet")
            .expect("handle for valid uri");
        assert_eq!(path.to_string(), "seg/x.parquet");
    }

    /// Parquet / DataFusion range GETs go through `object_store_handle`
    /// and must still increment the connection [`UsageMeter`].
    #[tokio::test]
    async fn object_store_handle_reads_are_metered() {
        use object_store::ObjectStoreExt;

        let (_dir, p) = provider();
        p.put_atomic("seg/x.bin", Bytes::from_static(b"0123456789"))
            .await
            .expect("put");
        let (store, path) = p.object_store_handle("seg/x.bin").expect("handle");

        let before = p.usage_meter().snapshot();
        let bytes = store
            .get(&path)
            .await
            .expect("get")
            .bytes()
            .await
            .expect("body");
        assert_eq!(bytes.as_ref(), b"0123456789");
        let after_get = p.usage_meter().snapshot();
        let full = after_get.since(&before);
        assert!(full.get_count >= 1);
        assert!(full.get_bytes >= 10);

        // The Parquet path issues ranged reads — guard those explicitly.
        let ranged = store.get_range(&path, 2..6).await.expect("get_range");
        assert_eq!(ranged.as_ref(), b"2345");
        let after_range = p.usage_meter().snapshot();
        let range_delta = after_range.since(&after_get);
        assert!(
            range_delta.get_count >= 1 && range_delta.get_bytes >= 4,
            "object_store_handle get_range must meter: {range_delta:?}"
        );

        let multi = store
            .get_ranges(&path, &[0..2, 8..10])
            .await
            .expect("get_ranges");
        assert_eq!(multi[0].as_ref(), b"01");
        assert_eq!(multi[1].as_ref(), b"89");
        let multi_delta = p.usage_meter().snapshot().since(&after_range);
        assert!(
            multi_delta.get_count >= 1 && multi_delta.get_bytes >= 4,
            "object_store_handle get_ranges must meter: {multi_delta:?}"
        );
    }

    #[tokio::test]
    async fn put_multipart_counts_create_part_and_complete() {
        let (_dir, p) = provider();
        let before = p.usage_meter().snapshot();
        let mut upload = p
            .put_multipart("data/multi.bin")
            .await
            .expect("create multipart");
        // Create already counted as a zero-byte PUT.
        assert!(p.usage_meter().snapshot().since(&before).put_count >= 1);

        let part = upload.put_part(PutPayload::from_static(b"abcdef"));
        part.await.expect("part");
        upload.complete().await.expect("complete");
        let delta = p.usage_meter().snapshot().since(&before);
        // create + part + complete
        assert!(delta.put_count >= 3);
        assert!(delta.put_bytes >= 6);
    }

    #[test]
    fn new_records_root_and_creates_it() {
        let dir = TempDir::new().expect("tempdir");
        let root = dir.path().join("nested/created/here");
        let p = LocalFsStorageProvider::new(&root).expect("provider creates root");
        assert_eq!(p.root(), &root);
        assert!(root.is_dir());
    }

    #[test]
    fn translate_maps_generic_to_transient_exhausted() {
        // `object_store` retries transient failures internally per its
        // RetryConfig; a `Generic` reaching `translate` is post-retry,
        // so it maps to `TransientExhausted`.
        let boxed: Box<dyn Error + Send + Sync> = "boom".into();
        let e = ObjError::Generic {
            store: "test",
            source: boxed,
        };
        let mapped = translate("data/x.sf.parquet", e);
        assert!(
            matches!(mapped, StorageError::TransientExhausted { .. }),
            "expected TransientExhausted, got {mapped:?}"
        );
    }

    #[test]
    fn translate_refused_credentials_to_permission_denied() {
        // 403 and 401 both mean the credentials were refused: kept apart from
        // `Permanent` so a caller can supply fresh ones and reissue instead of
        // treating the URI as broken.
        for e in [
            ObjError::PermissionDenied {
                path: "k".into(),
                source: "forbidden".into(),
            },
            ObjError::Unauthenticated {
                path: "k".into(),
                source: "expired".into(),
            },
        ] {
            let err = translate("k", e);
            assert!(matches!(err, StorageError::PermissionDenied { uri } if uri == "k"));
        }
    }

    #[test]
    fn translate_maps_unhandled_variant_to_permanent() {
        // A variant with no dedicated arm (e.g. `NotImplemented`)
        // falls through to the catch-all `Permanent`.
        let e = ObjError::NotImplemented {
            operation: "put_opts(Update)".into(),
            implementer: "LocalFileSystem".into(),
        };
        let mapped = translate("data/x.sf.parquet", e);
        match mapped {
            StorageError::Permanent { uri, .. } => assert_eq!(uri, "data/x.sf.parquet"),
            other => panic!("expected Permanent, got {other:?}"),
        }
    }

    #[test]
    fn translate_maps_already_exists_and_precondition_to_precondition_failed() {
        let already = ObjError::AlreadyExists {
            path: "p".into(),
            source: "exists".into(),
        };
        assert!(matches!(
            translate("uri", already),
            StorageError::PreconditionFailed { .. }
        ));
        let precond = ObjError::Precondition {
            path: "p".into(),
            source: "stale".into(),
        };
        assert!(matches!(
            translate("uri", precond),
            StorageError::PreconditionFailed { .. }
        ));
    }

    #[test]
    fn translate_maps_not_found() {
        let nf = ObjError::NotFound {
            path: "p".into(),
            source: "missing".into(),
        };
        assert!(matches!(
            translate("uri", nf),
            StorageError::NotFound { .. }
        ));
    }

    #[tokio::test]
    async fn invalid_path_surfaces_permanent_error() {
        // A NUL byte is illegal in an `object_store::path::Path`, so
        // `Self::path` fails before any I/O — surfacing the `path()`
        // error arm as `Permanent`.
        let (_dir, p) = provider();
        let bad_uri = "data/seg\0bad.sf.parquet";
        let err = p.head(bad_uri).await.expect_err("illegal path must fail");
        match err {
            StorageError::Permanent { uri, .. } => assert_eq!(uri, bad_uri),
            other => panic!("expected Permanent, got {other:?}"),
        }
        // The same rejection happens on the write paths.
        let err = p
            .put_atomic(bad_uri, Bytes::from_static(b"x"))
            .await
            .expect_err("illegal path must fail on put");
        assert!(matches!(err, StorageError::Permanent { .. }));
    }

    #[tokio::test]
    async fn object_store_handle_returns_none_for_invalid_path() {
        // `object_store_handle` swallows the path-parse error and
        // returns `None` (the `?`-via-`.ok()?` arm).
        let (_dir, p) = provider();
        assert!(p.object_store_handle("data/bad\0path").is_none());
    }

    /// A whole-object read shows in a trace: under `detailed-tracing`, `get` opens a span naming
    /// the object, and records its length once the bytes are in hand.
    #[cfg(feature = "detailed-tracing")]
    mod get_span {
        use std::{
            fmt,
            sync::{Arc, Mutex},
        };

        use tokio::runtime::Builder;
        use tracing::{
            Subscriber,
            callsite::rebuild_interest_cache,
            field::{Field, Visit},
            span,
            subscriber::{set_global_default, with_default},
        };
        use tracing_subscriber::{Layer, layer::Context, prelude::*, registry::LookupSpan};

        use super::*;

        /// The object the test reads whole.
        const URI: &str = "term-index/slice-0.bin";
        /// Its contents.
        const PAYLOAD: &[u8] = b"a whole object read in one get";

        /// What a span recorded: its name, `uri` and `len`.
        #[derive(Clone, Debug, Default, PartialEq)]
        struct Seen {
            name: &'static str,
            uri: Option<String>,
            len: Option<u64>,
        }

        impl Visit for Seen {
            fn record_str(&mut self, field: &Field, value: &str) {
                if field.name() == "uri" {
                    self.uri = Some(value.to_owned());
                }
            }
            fn record_u64(&mut self, field: &Field, value: u64) {
                if field.name() == "len" {
                    self.len = Some(value);
                }
            }
            fn record_debug(&mut self, _field: &Field, _value: &dyn fmt::Debug) {}
        }

        /// Every closed span, in close order.
        #[derive(Clone, Default)]
        struct Closed(Arc<Mutex<Vec<Seen>>>);

        impl<S: Subscriber + for<'a> LookupSpan<'a>> Layer<S> for Closed {
            fn on_new_span(
                &self,
                attrs: &span::Attributes<'_>,
                id: &span::Id,
                ctx: Context<'_, S>,
            ) {
                let mut seen = Seen {
                    name: attrs.metadata().name(),
                    ..Seen::default()
                };
                attrs.record(&mut seen);
                if let Some(span) = ctx.span(id) {
                    span.extensions_mut().insert(seen);
                }
            }
            fn on_record(&self, id: &span::Id, values: &span::Record<'_>, ctx: Context<'_, S>) {
                if let Some(span) = ctx.span(id)
                    && let Some(seen) = span.extensions_mut().get_mut::<Seen>()
                {
                    values.record(seen);
                }
            }
            fn on_close(&self, id: span::Id, ctx: Context<'_, S>) {
                if let Some(span) = ctx.span(&id)
                    && let Some(seen) = span.extensions().get::<Seen>()
                {
                    self.0.lock().expect("closed spans lock").push(seen.clone());
                }
            }
        }

        #[test]
        fn get_opens_a_span_with_the_uri_and_length() {
            // A process-wide registry keeps the span enabled whichever test thread meets it
            // first; another test may have installed it already.
            let _ = set_global_default(tracing_subscriber::registry());
            let closed = Closed::default();
            with_default(tracing_subscriber::registry().with(closed.clone()), || {
                rebuild_interest_cache();
                let rt = Builder::new_current_thread()
                    .enable_all()
                    .build()
                    .expect("runtime");
                let (_dir, p) = provider();
                rt.block_on(async {
                    p.put_atomic(URI, Bytes::from_static(PAYLOAD))
                        .await
                        .expect("put");
                    let (got, _) = p.get(URI).await.expect("get");
                    assert_eq!(got.as_ref(), PAYLOAD);
                });
            });
            let gets: Vec<Seen> = closed
                .0
                .lock()
                .expect("closed spans lock")
                .iter()
                .filter(|s| s.name == "get")
                .cloned()
                .collect();
            assert_eq!(
                gets,
                vec![Seen {
                    name: "get",
                    uri: Some(URI.to_owned()),
                    len: Some(PAYLOAD.len() as u64),
                }],
                "one whole-object read, one span, naming the object and its length"
            );
        }
    }
}
