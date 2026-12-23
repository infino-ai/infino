// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! Google Cloud Storage-backed [`StorageProvider`].
//!
//! Wraps `object_store::gcp::GoogleCloudStorage` so the supertable
//! exercises the same code paths on GCS as on S3, Azure, and LocalFS.
//! Conditional writes are native (`x-goog-if-generation-match`) with no
//! builder flag. The one twist vs. S3/Azure: GCS keys conditional updates
//! on the object *generation*, not the HTTP ETag, so this provider carries
//! the generation in [`ObjectMeta::etag`] (an opaque version token) and
//! returns it through `UpdateVersion::version`.

use std::{fmt, ops::Range, sync::Arc, time::Duration};

use arc_swap::ArcSwap;
use async_trait::async_trait;
use bytes::Bytes;
use futures::TryStreamExt;
use object_store::{
    ClientOptions, CredentialProvider, Error as ObjError, GetOptions, GetRange, MultipartUpload,
    ObjectMeta as OsMeta, ObjectStore, ObjectStoreExt, PutMode, PutOptions, PutPayload,
    UpdateVersion,
    gcp::{GcpCredential, GoogleCloudStorage, GoogleCloudStorageBuilder, GoogleConfigKey},
    multipart::MultipartStore,
    path::Path as ObjPath,
};

use super::{
    ContentPut, ObjectMeta, StorageError, StorageOptions, StorageProvider, child_prefix_names,
    counting,
    hedged_multipart::HedgedUpload,
    io_counters, logical_list_key,
    options::apply,
    retry,
    shared::{self, SharedStores},
};
use crate::{runtime_metrics::io::UsageMeter, utils::trace::record};

/// Warm idle connections per host, so a wide range-GET fan-out reuses TLS
/// sessions instead of re-handshaking on the cold tail.
const GCS_POOL_MAX_IDLE_PER_HOST: usize = 1024;

/// The stores [`GcsStorageProvider::new_with_shared_credential`] builds,
/// shared by the providers of one bucket, options and credential
/// ([`shared`]).
static STORES: SharedStores<GoogleCloudStorage> = SharedStores::new();

/// Idle-connection keep-alive, below GCS's server-side close window.
const GCS_POOL_IDLE_TIMEOUT: Duration = Duration::from_secs(60);

/// Connect-phase timeout, so one slow SYN/TLS can't dominate the p99.
const GCS_CONNECT_TIMEOUT: Duration = Duration::from_secs(5);

/// Whole-request timeout (incl. body), sized for a multi-MB superfile PUT.
///
/// This must stay strictly *below* the retry budget
/// ([`retry::RETRY_TIMEOUT`]): the timeout bounds one request, the budget
/// bounds the whole retry loop. If the two were equal, a single stalled
/// request would burn the entire budget and the retry loop would give up
/// after one attempt (surfacing as a fatal `TransientExhausted` /
/// "error sending request" on a large commit) instead of re-dialing on a
/// fresh connection. At 60s against the 300s budget the loop still gets
/// ~5 attempts while the worst-case total hang stays at 300s (not
/// doubled). 60s comfortably covers each 8 MiB multipart part and a
/// typical single-shot `put_atomic` (the ~64 MiB default superfile split)
/// down to ~1 MB/s; the only edge case — a ~100 MiB single-shot on a
/// sub-1.7 MB/s link — is removed by the deferred multipart-threshold
/// reduction (see the request's future-work notes). A stalled request now
/// fails in 60s and is retried rather than being fatal.
const GCS_REQUEST_TIMEOUT: Duration = Duration::from_secs(60);

/// Reserved storage option carrying a pre-obtained OAuth2 bearer token for GCS
/// (for example a short-lived, prefix-scoped access token the caller obtained
/// out of band). Unlike the S3 session token or an Azure SAS, a GCS bearer token has no
/// `object_store` config-key, so it is applied programmatically through the
/// client's credential provider. When present it is consumed here rather than
/// folded on as a `google_*` config key (which would be rejected as unknown).
pub(crate) const GCS_BEARER_TOKEN_OPTION: &str = "google_bearer_token";

/// A GCS bearer credential the client reads per request, so a rotation swaps the token in place.
pub struct SwappableGcpCredential {
    current: ArcSwap<GcpCredential>,
}

impl fmt::Debug for SwappableGcpCredential {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SwappableGcpCredential")
            .field("bearer", &"<redacted>")
            .finish()
    }
}

impl SwappableGcpCredential {
    pub fn new(bearer: String) -> Arc<Self> {
        Arc::new(Self {
            current: ArcSwap::from_pointee(GcpCredential { bearer }),
        })
    }

    pub fn set_bearer(&self, bearer: String) {
        self.current.store(Arc::new(GcpCredential { bearer }));
    }
}

#[async_trait]
impl CredentialProvider for SwappableGcpCredential {
    type Credential = GcpCredential;

    async fn get_credential(&self) -> object_store::Result<Arc<GcpCredential>> {
        Ok(self.current.load_full())
    }
}

/// GCS-backed `StorageProvider`. Cheap to clone; the inner
/// `GoogleCloudStorage` shares its HTTP client across clones.
pub struct GcsStorageProvider {
    bucket: String,
    prefix: String,
    store: Arc<GoogleCloudStorage>,
    credential: Option<Arc<SwappableGcpCredential>>,
    meter: Arc<UsageMeter>,
    /// How long this store's reads wait for their headers, which sets when a slow one is hedged
    /// (see [`retry::HeaderLatency`]). One per store: a fast and a slow store in one process each
    /// hedge at their own pace.
    read_latency: Arc<retry::HeaderLatency>,
}

impl fmt::Debug for GcsStorageProvider {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GcsStorageProvider")
            .field("bucket", &self.bucket)
            .field("prefix", &self.prefix)
            .field(
                "credential",
                &self.credential.as_ref().map(|_| "<redacted>"),
            )
            .finish_non_exhaustive()
    }
}

impl GcsStorageProvider {
    /// GCS provider for `bucket` with no explicit options — credentials
    /// resolve through object_store's ambient chain (GCE metadata /
    /// workload-identity ADC). Infino never reads GCS credentials from the
    /// process environment; pass them through [`Self::new_with_prefix`].
    pub fn new(bucket: impl Into<String>) -> Result<Self, StorageError> {
        Self::new_with_prefix(bucket, "", &StorageOptions::new())
    }

    /// GCS provider scoped to `prefix` inside `bucket`, configured from `opts`:
    /// object_store's `google_*` config strings (service-account key/path), plus
    /// the reserved [`GCS_BEARER_TOKEN_OPTION`] carrying a pre-obtained OAuth2
    /// bearer token. The prefix isolates each table under `gs://bucket/prefix/`.
    pub fn new_with_prefix(
        bucket: impl Into<String>,
        prefix: impl Into<String>,
        opts: &StorageOptions,
    ) -> Result<Self, StorageError> {
        Self::new_with_shared_credential(bucket, prefix, opts, None)
    }

    /// Like [`Self::new_with_prefix`] but shares a caller-owned rotatable
    /// credential when supplied. When `shared` is `Some` it is authoritative:
    /// any bearer token in `opts` is ignored, so a later provider built from the
    /// same options cannot reset a credential that has since been rotated.
    pub fn new_with_shared_credential(
        bucket: impl Into<String>,
        prefix: impl Into<String>,
        opts: &StorageOptions,
        shared: Option<Arc<SwappableGcpCredential>>,
    ) -> Result<Self, StorageError> {
        let bucket = bucket.into();
        let uri = format!("gs://{bucket}");
        let mut builder = GoogleCloudStorageBuilder::new()
            .with_bucket_name(&bucket)
            .with_client_options(tuned_client_options())
            .with_retry(retry::config());
        let mut config_opts = opts.clone();
        let bearer = config_opts.remove(GCS_BEARER_TOKEN_OPTION);
        let key = shared::key(&bucket, &config_opts);
        // A store keeps the credential it was built with. One a caller
        // shares is part of the key, by its address: the store holds it, so
        // no other credential has that address while the store lives. A
        // credential made here from a bearer in `opts` belongs to this
        // provider alone, rotated through it, so its store is not shared.
        let key = match &shared {
            Some(credential) => Some(format!("{key}\n{:p}", Arc::as_ptr(credential))),
            None => bearer.is_none().then_some(key),
        };
        let credential = match shared {
            Some(shared) => Some(shared),
            None => bearer.map(SwappableGcpCredential::new),
        };
        if let Some(credential) = &credential {
            builder = builder.with_credentials(Arc::clone(credential) as Arc<_>);
        }
        let builder = apply::<GoogleConfigKey, _>(builder, &config_opts, &uri, |b, key, value| {
            b.with_config(key, value)
        })?;
        let build = || {
            builder.build().map_err(|e| StorageError::Permanent {
                uri,
                source: Box::new(e),
            })
        };
        let store = match key {
            Some(key) => STORES.get_or_build(key, build)?,
            None => Arc::new(build()?),
        };
        Ok(Self {
            bucket,
            prefix: normalize_prefix(prefix),
            store,
            credential,
            meter: UsageMeter::process_default(),
            read_latency: Arc::new(retry::HeaderLatency::new()),
        })
    }

    /// Wrap an already-constructed `GoogleCloudStorage` — for callers that
    /// want full control over the `GoogleCloudStorageBuilder`.
    pub fn from_object_store(bucket: impl Into<String>, store: GoogleCloudStorage) -> Self {
        Self {
            bucket: bucket.into(),
            prefix: String::new(),
            store: Arc::new(store),
            credential: None,
            meter: UsageMeter::process_default(),
            read_latency: Arc::new(retry::HeaderLatency::new()),
        }
    }

    /// The swappable credential this provider fetches with, if any.
    pub fn shared_credential(&self) -> Option<Arc<SwappableGcpCredential>> {
        self.credential.clone()
    }

    /// Replace the usage meter (connection-scoped ledger).
    pub fn with_usage_meter(mut self, meter: Arc<UsageMeter>) -> Self {
        self.meter = meter;
        self
    }

    /// GCS bucket this provider is scoped to.
    pub fn bucket(&self) -> &str {
        &self.bucket
    }

    /// Logical prefix prepended to every object path.
    pub fn prefix(&self) -> &str {
        &self.prefix
    }

    fn key(&self, uri: &str) -> String {
        let uri = uri.trim_start_matches('/');
        if self.prefix.is_empty() {
            uri.to_string()
        } else {
            format!("{}/{uri}", self.prefix)
        }
    }

    fn path(&self, uri: &str) -> Result<ObjPath, StorageError> {
        ObjPath::parse(self.key(uri)).map_err(|e| StorageError::Permanent {
            uri: uri.into(),
            source: Box::new(e),
        })
    }
}

fn normalize_prefix(prefix: impl Into<String>) -> String {
    prefix.into().trim_matches('/').to_string()
}

/// The opaque CAS token our `ObjectMeta.etag` carries for GCS: the object
/// *generation* (what `x-goog-if-generation-match` compares). Never the HTTP
/// ETag — the etag and the generation are different kinds, and coercing one
/// into the other's slot silently breaks conditional writes. Absent
/// generation => `None` (create-only semantics), not a fallback.
fn version_token(meta: &OsMeta) -> Option<String> {
    meta.version.clone()
}

/// HTTP client options: deep warm idle pool + bounded connect/request.
fn tuned_client_options() -> ClientOptions {
    ClientOptions::new()
        .with_pool_max_idle_per_host(GCS_POOL_MAX_IDLE_PER_HOST)
        .with_pool_idle_timeout(GCS_POOL_IDLE_TIMEOUT)
        .with_connect_timeout(GCS_CONNECT_TIMEOUT)
        .with_timeout(GCS_REQUEST_TIMEOUT)
}

/// Translate an `object_store::Error` to our `StorageError`. Kept
/// per-backend (not shared) so its mapping can diverge if GCS's error
/// surface widens.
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

/// The provider's metadata for an object, from what the store answered.
fn object_meta(meta: OsMeta) -> ObjectMeta {
    ObjectMeta {
        size: meta.size,
        etag: version_token(&meta),
        last_modified: meta.last_modified.into(),
    }
}

#[async_trait]
impl StorageProvider for GcsStorageProvider {
    async fn head(&self, uri: &str) -> Result<ObjectMeta, StorageError> {
        let path = self.path(uri)?;
        let meta = self
            .store
            .head(&path)
            .await
            .map_err(|e| translate(uri, e))?;
        self.meter.record_head();
        Ok(object_meta(meta))
    }

    #[cfg_attr(
        feature = "detailed-tracing",
        tracing::instrument(
            skip_all,
            fields(uri = uri, len = tracing::field::Empty, hedged = tracing::field::Empty)
        )
    )]
    async fn get(&self, uri: &str) -> Result<(Bytes, ObjectMeta), StorageError> {
        let path = self.path(uri)?;
        let tl = io_counters::timeline_start();
        let out = retry::read_body(
            uri,
            retry::Hedging::reads(&self.meter, &self.read_latency),
            None,
            || async {
                let result = self.store.get(&path).await.map_err(|e| translate(uri, e))?;
                Ok(retry::Response::new(result, move |e| translate(uri, e)))
            },
        )
        .await
        .map(|(bytes, meta)| (bytes, object_meta(meta)));
        if let Ok((b, _)) = &out {
            self.meter.record_get(uri, None, b.len() as u64);
            record("len", b.len() as u64);
            io_counters::timeline_record("get", uri, 0, b.len() as u64, tl);
        }
        out
    }

    #[cfg_attr(
        feature = "detailed-tracing",
        tracing::instrument(
            skip_all,
            fields(uri = uri, len = range.end - range.start, hedged = tracing::field::Empty)
        )
    )]
    async fn get_range(&self, uri: &str, range: Range<u64>) -> Result<Bytes, StorageError> {
        let path = self.path(uri)?;
        let requested = (range.start, range.end);
        let off = range.start;
        let tl = io_counters::timeline_start();
        let out = retry::read_range(
            uri,
            range,
            retry::Hedging::reads(&self.meter, &self.read_latency),
            |r| async {
                let result = self
                    .store
                    .get_opts(&path, GetOptions::new().with_range(Some(r)))
                    .await
                    .map_err(|e| translate(uri, e))?;
                Ok(retry::Response::new(result, move |e| translate(uri, e)))
            },
        )
        .await;
        if let Ok(b) = &out {
            self.meter.record_get(uri, Some(requested), b.len() as u64);
            io_counters::timeline_record("get_range", uri, off, b.len() as u64, tl);
        }
        out
    }

    /// Single-RTT tail via GCS's native `Range: bytes=-len` suffix form; the
    /// response's `GetResult::meta.size` discloses the object size, so cold
    /// opens skip a separate HEAD (same shape as the S3 provider).
    #[cfg_attr(
        feature = "detailed-tracing",
        tracing::instrument(skip_all, fields(uri = uri, len = len, hedged = tracing::field::Empty))
    )]
    async fn tail(&self, uri: &str, len: u64) -> Result<(Bytes, u64), StorageError> {
        if len == 0 {
            return Ok((Bytes::new(), self.head(uri).await?.size));
        }
        let path = self.path(uri)?;
        let tl = io_counters::timeline_start();
        let out = retry::read_body(
            uri,
            retry::Hedging::reads(&self.meter, &self.read_latency),
            Some(len),
            || async {
                let opts = GetOptions {
                    range: Some(GetRange::Suffix(len)),
                    ..Default::default()
                };
                let result = self
                    .store
                    .get_opts(&path, opts)
                    .await
                    .map_err(|e| translate(uri, e))?;
                Ok(retry::Response::new(result, move |e| translate(uri, e)))
            },
        )
        .await
        .map(|(bytes, meta)| (bytes, meta.size));
        if let Ok((b, size)) = &out {
            let start = size.saturating_sub(b.len() as u64);
            self.meter
                .record_get(uri, Some((start, *size)), b.len() as u64);
            io_counters::timeline_record("tail", uri, start, b.len() as u64, tl);
        }
        out
    }

    async fn put_atomic(&self, uri: &str, bytes: Bytes) -> Result<Option<String>, StorageError> {
        let path = self.path(uri)?;
        let n = bytes.len() as u64;
        // PutMode::Create maps to `x-goog-if-generation-match: 0` (native
        // create-if-absent). Re-issue only transient failures; every issue
        // carries this call's id, and a `PreconditionFailed` is settled with
        // one HEAD (see `create_with_reissue`). Return the new *generation*
        // (r.version) — the CAS token callers chain forward — not the HTTP
        // etag (r.e_tag); the HEAD's token is the generation too.
        let id = retry::CreateId::new();
        let out = retry::create_with_reissue(
            uri,
            &id,
            || {
                let bytes = bytes.clone();
                async {
                    self.store
                        .put_opts(&path, PutPayload::from_bytes(bytes), id.put_options())
                        .await
                        .map(|r| r.version)
                        .map_err(|e| translate(uri, e))
                }
            },
            || async {
                let head = self
                    .store
                    .get_opts(&path, retry::head_options())
                    .await
                    .map_err(|e| translate(uri, e))?;
                self.meter.record_head();
                Ok((head.attributes, version_token(&head.meta)))
            },
        )
        .await;
        if out.is_ok() {
            self.meter.record_put(n);
        }
        out
    }

    async fn put_content(&self, uri: &str, bytes: Bytes) -> Result<ContentPut, StorageError> {
        let path = self.path(uri)?;
        retry::put_content(&*self.store, &path, bytes, &self.meter, |e| {
            translate(uri, e)
        })
        .await
    }

    async fn put_overwrite(&self, uri: &str, bytes: Bytes) -> Result<(), StorageError> {
        let path = self.path(uri)?;
        let n = bytes.len() as u64;
        // Overwrite is idempotent, so a transient failure re-issues like the
        // create-only path; there is no precondition to lose.
        let out = retry::with_reissue(|| {
            let bytes = bytes.clone();
            async {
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
        })
        .await;
        if out.is_ok() {
            self.meter.record_put(n);
        }
        out
    }
    async fn put_if_match(
        &self,
        uri: &str,
        bytes: Bytes,
        expected_etag: Option<&str>,
    ) -> Result<Option<String>, StorageError> {
        let path = self.path(uri)?;
        let n = bytes.len() as u64;
        let opts = match expected_etag {
            // None == create-only-if-absent.
            None => PutOptions {
                mode: PutMode::Create,
                ..Default::default()
            },
            // Some(token) carries the GCS *generation* (see `version_token`);
            // it goes in `version`, not `e_tag`, or GCS errors MissingVersion.
            Some(expected) => PutOptions {
                mode: PutMode::Update(UpdateVersion {
                    e_tag: None,
                    version: Some(expected.to_string()),
                }),
                ..Default::default()
            },
        };
        // Return the new generation (r.version), same as put_atomic — this is
        // the token the WAL/manifest OCC loops chain into the next CAS.
        let out = self
            .store
            .put_opts(&path, PutPayload::from_bytes(bytes), opts)
            .await
            .map(|r| r.version)
            .map_err(|e| translate(uri, e));
        if out.is_ok() {
            self.meter.record_put(n);
        }
        out
    }

    async fn put_multipart(&self, uri: &str) -> Result<Box<dyn MultipartUpload>, StorageError> {
        let path = self.path(uri)?;
        // A part the store holds is sent again under its part number, so one
        // held part cannot hold the whole object (see `hedged_multipart`).
        let upload = HedgedUpload::start(Arc::clone(&self.store) as Arc<dyn MultipartStore>, path)
            .await
            .map_err(|e| translate(uri, e))?;
        // CreateMultipartUpload is billable; count only after the session exists.
        self.meter.record_put(0);
        Ok(counting::wrap_multipart(
            Box::new(upload),
            Arc::clone(&self.meter),
        ))
    }

    async fn delete(&self, uri: &str) -> Result<(), StorageError> {
        let path = self.path(uri)?;
        retry::delete_with_reissue(
            || async { self.store.delete(&path).await },
            |e| translate(uri, e),
        )
        .await?;
        self.meter.record_delete();
        Ok(())
    }

    async fn delete_once(&self, uri: &str) -> Result<(), StorageError> {
        let path = self.path(uri)?;
        retry::delete_once(async { self.store.delete(&path).await }, |e| {
            translate(uri, e)
        })
        .await?;
        self.meter.record_delete();
        Ok(())
    }

    async fn list_with_prefix_metadata(
        &self,
        prefix: &str,
    ) -> Result<Vec<(String, ObjectMeta)>, StorageError> {
        let path = self.path(prefix)?;
        let mut stream = self.store.list(Some(&path));
        // LIST is billable once the stream exists (path already validated);
        // a mid-iteration failure must not undercount the request.
        self.meter.record_list();
        let mut out = Vec::new();
        while let Some(meta) = stream.try_next().await.map_err(|e| translate(prefix, e))? {
            let location = meta.location.to_string();
            out.push((logical_list_key(&self.prefix, &location), object_meta(meta)));
        }
        Ok(out)
    }

    async fn list_child_prefixes(&self, prefix: &str) -> Result<Vec<String>, StorageError> {
        let path = self.path(prefix)?;
        self.meter.record_list();
        child_prefix_names(self.store.as_ref(), &path)
            .await
            .map_err(|e| translate(prefix, e))
    }

    fn object_store_handle(&self, uri: &str) -> Option<(Arc<dyn ObjectStore>, ObjPath)> {
        let path = self.path(uri).ok()?;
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
}

#[cfg(test)]
mod tests {
    //! Server-free unit tests: error translation, path/key building,
    //! constructors, and the generation-as-etag mapping. The trait impls
    //! (head/get/get_range/put_*/delete/list/tail) are exercised end-to-end
    //! against a real bucket in the gated `real_gcs` integration test.
    use chrono::DateTime;

    use super::*;
    use crate::storage::stalling_endpoint::{
        Endpoint, Read, Stall, assert_stalled_read_recovers, stalling_endpoint,
    };

    /// The bucket the stalled-read tests read from (the stalling endpoint serves any path).
    const STALL_BUCKET: &str = "bucket";

    fn test_provider() -> GcsStorageProvider {
        // Hermetic construction, no I/O: build points at a dead port but never
        // dials it, so path()/key()/bucket() are testable without network.
        let store = GoogleCloudStorageBuilder::new()
            .with_bucket_name("test-bucket")
            .with_base_url("http://127.0.0.1:1")
            .with_config(GoogleConfigKey::SkipSignature, "true")
            .build()
            .expect("build test store");
        GcsStorageProvider::from_object_store("test-bucket", store)
    }

    #[test]
    fn new_with_prefix_applies_a_bearer_token() {
        // A bearer token has no object_store config-key; the provider must apply
        // it via the credential provider and build, not reject it as unknown.
        let opts = StorageOptions::from([(
            GCS_BEARER_TOKEN_OPTION.to_string(),
            "ya29.a-test-access-token".to_string(),
        )]);
        let provider = GcsStorageProvider::new_with_prefix("test-bucket", "some/prefix", &opts)
            .expect("a bearer token builds a provider");
        assert_eq!(provider.bucket, "test-bucket");
    }

    #[test]
    fn new_with_prefix_pairs_a_bearer_token_with_config_keys() {
        // The bearer token is consumed; remaining `google_*` options still fold
        // on as config keys (here a base URL), so the two paths coexist.
        let opts = StorageOptions::from([
            (
                GCS_BEARER_TOKEN_OPTION.to_string(),
                "ya29.a-test-access-token".to_string(),
            ),
            (
                "google_base_url".to_string(),
                "http://127.0.0.1:1".to_string(),
            ),
        ]);
        let provider = GcsStorageProvider::new_with_prefix("test-bucket", "", &opts)
            .expect("bearer token and config keys coexist");
        assert_eq!(provider.bucket, "test-bucket");
    }

    #[tokio::test]
    async fn swappable_credential_swaps_the_bearer_in_place() {
        let cred = SwappableGcpCredential::new("t0".to_string());
        assert_eq!(
            cred.get_credential().await.expect("credential").bearer,
            "t0"
        );
        cred.set_bearer("t1".to_string());
        assert_eq!(
            cred.get_credential().await.expect("credential").bearer,
            "t1"
        );
    }

    #[tokio::test]
    async fn provider_with_bearer_exposes_a_swappable_credential() {
        let opts = StorageOptions::from([(GCS_BEARER_TOKEN_OPTION.to_string(), "t0".to_string())]);
        let provider = GcsStorageProvider::new_with_prefix("b", "", &opts).expect("build");
        let cred = provider.shared_credential().expect("swappable present");
        assert_eq!(
            cred.get_credential().await.expect("credential").bearer,
            "t0"
        );

        cred.set_bearer("t1".to_string());
        assert_eq!(
            cred.get_credential().await.expect("credential").bearer,
            "t1"
        );
    }

    #[test]
    fn provider_without_bearer_has_no_swappable() {
        let provider =
            GcsStorageProvider::new_with_prefix("b", "", &StorageOptions::new()).expect("build");
        assert!(provider.shared_credential().is_none());
    }

    #[test]
    fn debug_output_redacts_the_bearer_token() {
        let secret = "super-secret-token-value";
        let opts =
            StorageOptions::from([(GCS_BEARER_TOKEN_OPTION.to_string(), secret.to_string())]);
        let provider = GcsStorageProvider::new_with_prefix("b", "", &opts).expect("build");
        let rendered = format!("{provider:?}");
        assert!(!rendered.contains(secret), "provider Debug leaks the token");

        let cred = provider.shared_credential().expect("swappable present");
        assert!(
            !format!("{cred:?}").contains(secret),
            "credential Debug leaks the token"
        );
    }

    /// Providers given one credential share one built store; another
    /// credential, or a bearer of a provider's own, builds its own.
    #[test]
    fn one_shared_credential_shares_one_store() {
        let cred = SwappableGcpCredential::new("t0".to_string());
        let opts = StorageOptions::new();
        let build = |prefix: &str, credential: &Arc<SwappableGcpCredential>| {
            GcsStorageProvider::new_with_shared_credential(
                "shared",
                prefix,
                &opts,
                Some(Arc::clone(credential)),
            )
            .expect("build")
        };
        let one = build("one", &cred);
        let two = build("two", &cred);
        assert!(Arc::ptr_eq(&one.store, &two.store));

        let other = build("one", &SwappableGcpCredential::new("t0".to_string()));
        assert!(!Arc::ptr_eq(&one.store, &other.store));

        let bearer =
            StorageOptions::from([(GCS_BEARER_TOKEN_OPTION.to_string(), "t0".to_string())]);
        let own = GcsStorageProvider::new_with_prefix("shared", "one", &bearer).expect("own");
        let own_again = GcsStorageProvider::new_with_prefix("shared", "two", &bearer).expect("own");
        assert!(!Arc::ptr_eq(&own.store, &own_again.store));
    }

    #[tokio::test]
    async fn providers_sharing_a_credential_rotate_together() {
        let cred = SwappableGcpCredential::new("t0".to_string());
        let opts = StorageOptions::new();
        let p1 = GcsStorageProvider::new_with_shared_credential(
            "b",
            "one",
            &opts,
            Some(Arc::clone(&cred)),
        )
        .expect("p1");
        let p2 = GcsStorageProvider::new_with_shared_credential(
            "b",
            "two",
            &opts,
            Some(Arc::clone(&cred)),
        )
        .expect("p2");
        assert!(Arc::ptr_eq(&p1.shared_credential().expect("c1"), &cred));
        assert!(Arc::ptr_eq(&p2.shared_credential().expect("c2"), &cred));

        cred.set_bearer("t1".to_string());
        assert_eq!(
            p1.shared_credential()
                .expect("c1")
                .get_credential()
                .await
                .expect("credential")
                .bearer,
            "t1"
        );
    }

    #[test]
    fn new_with_prefix_still_rejects_an_unknown_config_key() {
        // Intercepting the bearer token must not weaken the loud-failure contract:
        // an unrelated unknown key is still rejected, not silently dropped.
        let opts = StorageOptions::from([("google_not_a_real_key".to_string(), "x".to_string())]);
        let err = GcsStorageProvider::new_with_prefix("test-bucket", "", &opts)
            .expect_err("an unknown config key is rejected");
        assert!(matches!(err, StorageError::Permanent { .. }));
    }

    #[test]
    fn translate_not_found_to_typed_variant() {
        let err = translate(
            "some/key",
            ObjError::NotFound {
                path: "some/key".into(),
                source: "raw".into(),
            },
        );
        assert!(matches!(err, StorageError::NotFound { uri } if uri == "some/key"));
    }

    #[test]
    fn translate_already_exists_to_precondition_failed() {
        let err = translate(
            "k",
            ObjError::AlreadyExists {
                path: "k".into(),
                source: "raw".into(),
            },
        );
        assert!(matches!(err, StorageError::PreconditionFailed { uri } if uri == "k"));
    }

    #[test]
    fn translate_precondition_to_precondition_failed() {
        let err = translate(
            "k",
            ObjError::Precondition {
                path: "k".into(),
                source: "raw".into(),
            },
        );
        assert!(matches!(err, StorageError::PreconditionFailed { uri } if uri == "k"));
    }

    #[test]
    fn translate_generic_to_transient_exhausted() {
        let err = translate(
            "k",
            ObjError::Generic {
                store: "GCS",
                source: "boom".into(),
            },
        );
        assert!(matches!(err, StorageError::TransientExhausted { uri, .. } if uri == "k"));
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
    fn translate_other_variant_to_permanent() {
        let err = translate(
            "k",
            ObjError::UnknownConfigurationKey {
                store: "GCS",
                key: "foo".into(),
            },
        );
        assert!(matches!(err, StorageError::Permanent { uri, .. } if uri == "k"));
    }

    #[test]
    fn version_token_is_generation_never_etag() {
        // GCS CAS keys on the generation. The HTTP etag must NEVER stand in
        // for it — coercing an etag into the generation slot silently breaks
        // conditional writes, so absent generation => None, not the etag.
        let meta = OsMeta {
            location: "k".into(),
            last_modified: DateTime::from_timestamp(0, 0).expect("epoch"),
            size: 3,
            e_tag: Some("http-etag".into()),
            version: Some("42".into()),
        };
        assert_eq!(version_token(&meta).as_deref(), Some("42"));

        let meta_no_gen = OsMeta {
            version: None,
            ..meta
        };
        assert_eq!(
            version_token(&meta_no_gen),
            None,
            "no generation must yield None, never a fallback to the HTTP etag"
        );
    }

    #[test]
    fn request_timeout_stays_below_retry_budget() {
        // The per-request timeout must be strictly less than the retry
        // budget, or a single stalled request burns the whole budget and no
        // retry fires. (Regression: the two were both 300s, so a stalled
        // block PUT gave up after one attempt.)
        assert!(
            GCS_REQUEST_TIMEOUT < crate::storage::retry::RETRY_TIMEOUT,
            "request timeout ({GCS_REQUEST_TIMEOUT:?}) must be below the retry budget \
             ({:?}) so a stalled request is retried, not fatal",
            crate::storage::retry::RETRY_TIMEOUT,
        );
    }

    #[test]
    fn normalize_prefix_trims_surrounding_slashes() {
        assert_eq!(normalize_prefix("/tbl/"), "tbl");
        assert_eq!(normalize_prefix("///a/b///"), "a/b");
        assert_eq!(normalize_prefix(""), "");
    }

    #[test]
    fn key_without_prefix_strips_leading_slash() {
        let p = test_provider();
        assert_eq!(p.prefix(), "");
        assert_eq!(p.key("/foo/bar"), "foo/bar");
        assert_eq!(p.key("foo/bar"), "foo/bar");
    }

    #[test]
    fn key_with_prefix_prepends_and_strips_leading_slash() {
        let mut p = test_provider();
        p.prefix = "tbl".into();
        assert_eq!(p.key("data/seg-1"), "tbl/data/seg-1");
        assert_eq!(p.key("/data/seg-1"), "tbl/data/seg-1");
    }

    #[test]
    fn path_parses_nested_uri() {
        let p = test_provider();
        assert_eq!(
            p.path("manifest-lists/list-000042.json")
                .expect("parse")
                .to_string(),
            "manifest-lists/list-000042.json"
        );
    }

    #[test]
    fn rejects_cross_backend_aws_key() {
        let opts = StorageOptions::from([("aws_region".to_string(), "us-east-1".to_string())]);
        assert!(GcsStorageProvider::new_with_prefix("b", "", &opts).is_err());
    }

    #[test]
    fn from_object_store_preserves_bucket() {
        let store = GoogleCloudStorageBuilder::new()
            .with_bucket_name("hatch-bucket")
            .with_base_url("http://127.0.0.1:1")
            .with_config(GoogleConfigKey::SkipSignature, "true")
            .build()
            .expect("build GoogleCloudStorage");
        assert_eq!(
            GcsStorageProvider::from_object_store("hatch-bucket", store).bucket(),
            "hatch-bucket"
        );
    }

    #[test]
    fn debug_impl_does_not_panic() {
        assert!(format!("{:?}", test_provider()).contains("GcsStorageProvider"));
    }

    #[test]
    fn object_store_handle_returns_path_under_prefix() {
        let mut p = test_provider();
        p.prefix = "tbl".into();
        let (_, path) = p
            .object_store_handle("data/seg-1")
            .expect("handle for valid uri");
        assert_eq!(path.to_string(), "tbl/data/seg-1");
    }

    // ---- stalled reads, through the real client ---------------------------

    /// A GCS provider whose store is `endpoint`, its usage counted on `meter`.
    fn stalling_provider(endpoint: &Endpoint, meter: &Arc<UsageMeter>) -> GcsStorageProvider {
        let store = GoogleCloudStorageBuilder::new()
            .with_bucket_name(STALL_BUCKET)
            .with_base_url(&endpoint.url)
            .with_config(GoogleConfigKey::SkipSignature, "true")
            .with_client_options(tuned_client_options().with_allow_http(true))
            .with_retry(retry::config())
            .build()
            .expect("store");
        GcsStorageProvider::from_object_store(STALL_BUCKET, store)
            .with_usage_meter(Arc::clone(meter))
    }

    /// Through the real GCS client: a range GET whose headers never arrive gets a second request
    /// after its delay, so the read returns in seconds instead of waiting out the 60 s request
    /// timeout.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_range_get_with_stalled_headers_is_answered_by_its_hedge() {
        let endpoint = stalling_endpoint(Stall::BeforeHeaders);
        let meter = UsageMeter::new();
        let provider = stalling_provider(&endpoint, &meter);
        assert_stalled_read_recovers(
            &provider,
            &meter,
            &endpoint,
            Stall::BeforeHeaders,
            Read::Range,
        )
        .await;
    }

    /// Through the real GCS client: a range GET whose body stops partway is dropped after its
    /// idle timeout and only its missing bytes are asked for again.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_range_get_with_a_stalled_body_asks_again_for_its_missing_bytes() {
        let endpoint = stalling_endpoint(Stall::MidBody);
        let meter = UsageMeter::new();
        let provider = stalling_provider(&endpoint, &meter);
        assert_stalled_read_recovers(&provider, &meter, &endpoint, Stall::MidBody, Read::Range)
            .await;
    }

    /// Through the real GCS client: a tail whose headers never arrive gets a second request after
    /// its delay, as a range read does.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_tail_with_stalled_headers_is_answered_by_its_hedge() {
        let endpoint = stalling_endpoint(Stall::BeforeHeaders);
        let meter = UsageMeter::new();
        let provider = stalling_provider(&endpoint, &meter);
        assert_stalled_read_recovers(
            &provider,
            &meter,
            &endpoint,
            Stall::BeforeHeaders,
            Read::Tail,
        )
        .await;
    }

    /// Through the real GCS client: a whole-object GET whose body stops partway is dropped after
    /// its idle timeout and sent again whole.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_get_with_a_stalled_body_is_sent_again() {
        let endpoint = stalling_endpoint(Stall::MidBody);
        let meter = UsageMeter::new();
        let provider = stalling_provider(&endpoint, &meter);
        assert_stalled_read_recovers(&provider, &meter, &endpoint, Stall::MidBody, Read::Whole)
            .await;
    }
}
