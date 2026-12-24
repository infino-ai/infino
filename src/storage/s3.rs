// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! S3-backed [`StorageProvider`].
//!
//! Wraps `object_store::aws::AmazonS3` so the same supertable
//! code paths exercise both LocalFS (dev / tests / single-node
//! laptop scale) and S3 (production / multi-node) without
//! backend-specific branching above the storage trait.
//!
//! Compared to [`super::LocalFsStorageProvider`], the S3
//! variant uses native server-side conditional writes via S3
//! CAS (surfaced through `PutMode::Update(UpdateVersion)`).
//! There's no read-then-overwrite TOCTOU window on
//! `put_if_match`; the etag match is enforced atomically
//! server-side, returning `Error::Precondition` on conflict.
//!
//! ## Construction
//!
//! All credentials/region/endpoint come from a [`StorageOptions`] map
//! keyed by object_store's `aws_*` config strings — infino reads nothing
//! from the environment. [`Self::new_with_prefix`] is the primary path;
//! [`Self::new_with_endpoint`] is a convenience for RustFS / MinIO / Ceph.

use std::{ops::Range, str::FromStr, sync::Arc, time::Duration};

use async_trait::async_trait;
use bytes::Bytes;
use futures::TryStreamExt;
use object_store::{
    Certificate, ClientOptions, Error as ObjError, GetOptions, GetRange, MultipartUpload,
    ObjectStore, ObjectStoreExt, PutMode, PutOptions, PutPayload, UpdateVersion,
    aws::{AmazonS3, AmazonS3Builder, AmazonS3ConfigKey, S3ConditionalPut},
    path::Path as ObjPath,
};

use super::{
    ContentPut, ObjectMeta, StorageError, StorageOptions, StorageProvider, child_prefix_names,
    counting, etag_meta, io_counters, logical_list_key,
    options::apply,
    retry,
    shared::{self, SharedStores},
};
use crate::{runtime_metrics::io::UsageMeter, utils::trace::record};

/// The stores [`S3StorageProvider::new_with_prefix`] builds, shared by the
/// providers of one bucket and options ([`shared`]).
static STORES: SharedStores<AmazonS3> = SharedStores::new();

/// Whether `opts` names a custom S3 endpoint, under any object_store alias
/// (`aws_endpoint`, `endpoint`, `aws_endpoint_url`, …). A custom endpoint
/// selects the S3-compatible build profile (path-style, default client
/// options) over the AWS one.
fn has_custom_endpoint(opts: &StorageOptions) -> bool {
    opts.keys().any(|k| {
        matches!(
            AmazonS3ConfigKey::from_str(k),
            Ok(AmazonS3ConfigKey::Endpoint | AmazonS3ConfigKey::S3Endpoint)
        )
    })
}

/// S3-backed `StorageProvider`. Cheap to clone; the inner
/// `AmazonS3` shares its HTTP client across clones.
#[derive(Debug)]
pub struct S3StorageProvider {
    bucket: String,
    prefix: String,
    store: Arc<AmazonS3>,
    meter: Arc<UsageMeter>,
    /// How long this store's reads wait for their headers, which sets when a slow one is hedged
    /// (see [`retry::HeaderLatency`]). One per store: a fast and a slow store in one process each
    /// hedge at their own pace.
    read_latency: Arc<retry::HeaderLatency>,
}

impl S3StorageProvider {
    /// S3 provider for `bucket` with no explicit options — credentials
    /// resolve through object_store's ambient chain (IAM role / workload
    /// identity). Infino never reads AWS credentials from the process
    /// environment; pass them through [`Self::new_with_prefix`] otherwise.
    pub fn new(bucket: impl Into<String>) -> Result<Self, StorageError> {
        Self::new_with_prefix(bucket, "", &StorageOptions::new())
    }

    /// S3 provider scoped to `prefix` inside `bucket`, configured from
    /// `opts` (credentials/region/endpoint, keyed by object_store's
    /// `aws_*` strings). A custom `aws_endpoint` switches to path-style +
    /// default client options; the tuned connection pool is AWS-only (it
    /// destabilizes local MinIO / RustFS endpoints).
    pub fn new_with_prefix(
        bucket: impl Into<String>,
        prefix: impl Into<String>,
        opts: &StorageOptions,
    ) -> Result<Self, StorageError> {
        let bucket = bucket.into();
        let uri = format!("s3://{bucket}");

        let mut builder = AmazonS3Builder::new()
            .with_bucket_name(&bucket)
            .with_conditional_put(S3ConditionalPut::ETagMatch)
            .with_retry(retry::config());
        builder = if has_custom_endpoint(opts) {
            builder.with_virtual_hosted_style_request(false)
        } else {
            builder.with_client_options(tuned_client_options())
        };
        // Caller options last so they win (e.g. `aws_allow_http=true`).
        let builder = apply::<AmazonS3ConfigKey, _>(builder, opts, &uri, |b, key, value| {
            b.with_config(key, value)
        })?;

        let store = STORES.get_or_build(shared::key(&bucket, opts), || {
            builder.build().map_err(|e| StorageError::Permanent {
                uri,
                source: Box::new(e),
            })
        })?;
        Ok(Self {
            bucket,
            prefix: normalize_prefix(prefix),
            store,
            meter: UsageMeter::process_default(),
            read_latency: Arc::new(retry::HeaderLatency::new()),
        })
    }

    /// Custom S3-compatible endpoint with static credentials (RustFS HTTPS,
    /// MinIO, Ceph).
    ///
    /// When `trusted_ca_pem` is `Some`, the PEM is installed as an
    /// additional root for TLS (local RustFS HTTPS). When `None`,
    /// `allow_http` is enabled so plain-HTTP endpoints are not
    /// rejected by the AWS SDK's HTTPS check.
    pub fn new_with_endpoint(
        endpoint: impl Into<String>,
        bucket: impl Into<String>,
        access_key: impl Into<String>,
        secret_key: impl Into<String>,
        region: impl Into<String>,
        trusted_ca_pem: Option<&[u8]>,
    ) -> Result<Self, StorageError> {
        let bucket = bucket.into();
        let endpoint = endpoint.into();
        let store = build_custom_endpoint_store(
            &endpoint,
            &bucket,
            access_key,
            secret_key,
            region,
            trusted_ca_pem,
        )?;
        Ok(Self {
            bucket,
            prefix: String::new(),
            store: Arc::new(store),
            meter: UsageMeter::process_default(),
            read_latency: Arc::new(retry::HeaderLatency::new()),
        })
    }

    /// Custom-endpoint variant of [`Self::new_with_prefix`] for
    /// S3-compatible deployments that also want a logical table prefix.
    pub fn new_with_endpoint_and_prefix(
        endpoint: impl Into<String>,
        bucket: impl Into<String>,
        access_key: impl Into<String>,
        secret_key: impl Into<String>,
        region: impl Into<String>,
        prefix: impl Into<String>,
        trusted_ca_pem: Option<&[u8]>,
    ) -> Result<Self, StorageError> {
        let mut provider = Self::new_with_endpoint(
            endpoint,
            bucket,
            access_key,
            secret_key,
            region,
            trusted_ca_pem,
        )?;
        provider.prefix = normalize_prefix(prefix);
        Ok(provider)
    }

    /// Wrap an already-constructed `AmazonS3` — for advanced
    /// callers that want full control over the
    /// `AmazonS3Builder` (custom retry config, virtual-hosted
    /// vs path-style addressing, etc.).
    pub fn from_object_store(bucket: impl Into<String>, store: AmazonS3) -> Self {
        Self {
            bucket: bucket.into(),
            prefix: String::new(),
            store: Arc::new(store),
            meter: UsageMeter::process_default(),
            read_latency: Arc::new(retry::HeaderLatency::new()),
        }
    }

    /// Replace the usage meter (connection-scoped ledger).
    pub fn with_usage_meter(mut self, meter: Arc<UsageMeter>) -> Self {
        self.meter = meter;
        self
    }

    /// [`Self::from_object_store`] with a logical table prefix,
    /// mirroring [`Self::new_with_prefix`].
    pub fn from_object_store_with_prefix(
        bucket: impl Into<String>,
        store: AmazonS3,
        prefix: impl Into<String>,
    ) -> Self {
        let mut provider = Self::from_object_store(bucket, store);
        provider.prefix = normalize_prefix(prefix);
        provider
    }

    /// S3 bucket this provider is scoped to.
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
        let key = self.key(uri);
        ObjPath::parse(&key).map_err(|e| StorageError::Permanent {
            uri: uri.into(),
            source: Box::new(e),
        })
    }
}

fn normalize_prefix(prefix: impl Into<String>) -> String {
    prefix.into().trim_matches('/').to_string()
}

/// Shared builder for [`S3StorageProvider::new_with_endpoint`].
fn build_custom_endpoint_store(
    endpoint: &str,
    bucket: &str,
    access_key: impl Into<String>,
    secret_key: impl Into<String>,
    region: impl Into<String>,
    trusted_ca_pem: Option<&[u8]>,
) -> Result<AmazonS3, StorageError> {
    let mut builder = AmazonS3Builder::new()
        .with_endpoint(endpoint)
        .with_bucket_name(bucket)
        .with_access_key_id(access_key.into())
        .with_secret_access_key(secret_key.into())
        .with_region(region.into())
        // Force path-style addressing (bucket as path prefix, not subdomain).
        // Required for localhost-style endpoints (RustFS, MinIO, any
        // non-AWS S3-compatible service that doesn't terminate
        // `<bucket>.<endpoint>` DNS).
        .with_virtual_hosted_style_request(false)
        .with_conditional_put(S3ConditionalPut::ETagMatch);
    if let Some(ca_pem) = trusted_ca_pem {
        let cert = Certificate::from_pem(ca_pem).map_err(|e| StorageError::Permanent {
            uri: format!("s3://{bucket} @ {endpoint}"),
            source: Box::new(e),
        })?;
        let client_options = ClientOptions::new().with_root_certificate(cert);
        builder = builder.with_client_options(client_options);
    } else {
        // Plain-HTTP custom endpoints (MinIO on loopback, legacy emulators).
        // NB: do NOT apply `tuned_client_options()` here — the deep idle pool
        // destabilizes local S3-compatible endpoints. Also skip
        // `with_client_options` so this `with_allow_http` is not clobbered.
        builder = builder.with_allow_http(true);
    }
    builder.build().map_err(|e| StorageError::Permanent {
        uri: format!("s3://{bucket} @ {endpoint}"),
        source: Box::new(e),
    })
}

/// Warm idle connections kept per host. A deep pool lets a wide
/// concurrent range-GET fan-out reuse established TLS sessions
/// rather than re-handshaking on the cold tail.
const S3_POOL_MAX_IDLE_PER_HOST: usize = 1024;

/// Client idle-connection timeout. Held below S3's ~20s server-side
/// idle-close window so reqwest never reuses a socket S3 has already
/// dropped (which surfaces as a transient send failure).
const S3_POOL_IDLE_TIMEOUT: Duration = Duration::from_secs(10);

/// Connect-phase timeout. Bounds a single slow SYN/TLS so it can't
/// dominate the fan-out's p99; the retry layer covers genuine drops.
const S3_CONNECT_TIMEOUT: Duration = Duration::from_secs(5);

/// Tuned HTTP client options for the object-store-native fan-out.
///
/// The supertable vector/FTS query path fans out one cold-open +
/// cold-search batch per superfile concurrently. With the default
/// idle-connection pool, a wide fan-out (hundreds of superfiles ×
/// several range GETs each) churns TCP/TLS connections — each new
/// connection pays a TLS handshake RTT on top of the request RTT,
/// inflating the p99 tail under load. Keeping a large warm idle
/// pool lets the fan-out reuse connections so the per-GET cost is
/// one RTT, not handshake + RTT.
fn tuned_client_options() -> ClientOptions {
    ClientOptions::new()
        // Keep many connections warm per host so concurrent
        // fan-out GETs reuse established TLS sessions instead of
        // handshaking. AWS S3 in-region serves many parallel
        // range GETs per host; a deep idle pool is the difference
        // between "RTT" and "handshake + RTT" on the cold tail.
        .with_pool_max_idle_per_host(S3_POOL_MAX_IDLE_PER_HOST)
        // Hold idle connections long enough to span a full fan-out
        // wave plus the next query so back-to-back cold queries on a
        // fresh worker don't re-handshake — but keep this *below* S3's
        // server-side idle-close window. AWS closes idle keep-alive
        // connections after ~20s; a longer client idle timeout means
        // reqwest pools sockets S3 has already dropped, then reuses
        // one on the next bursty fan-out and fails the send with
        // "error sending request" (object_store retries, then
        // surfaces `TransientExhausted`). 10s keeps the pool warm
        // across consecutive queries while expiring sockets before
        // S3 can close them under us.
        .with_pool_idle_timeout(S3_POOL_IDLE_TIMEOUT)
        // Bound the connect phase so a single slow SYN/TLS doesn't
        // dominate the fan-out's p99; the retry layer covers drops.
        .with_connect_timeout(S3_CONNECT_TIMEOUT)
}

/// S3's own codes for a credential that is not valid *now*: it expired, or
/// it was never one of ours.
///
/// S3 reports these as a **400 with the code in an XML body**, not as a 401
/// or 403, so `object_store` classifies them `Generic` rather than
/// `PermissionDenied` — and `Generic` is the arm that means "transient, keep
/// retrying". Left there, an expired credential reads to a caller as a
/// storage fault that will pass on its own, and the one remedy that would
/// fix it — minting a fresh credential — is never reached. It does not pass
/// on its own.
///
/// The test for membership here is not "does this code concern credentials"
/// but "does a fresh credential fix it". All four mean the token or key
/// identity is dead, and a mint replaces it.
///
/// `SignatureDoesNotMatch` is deliberately NOT one of them, though it reads
/// like it belongs: it means the key exists and the request's signature did
/// not verify, which is usually clock skew, a region or endpoint mismatch, or
/// a signing fault — none of them cured by a new credential. On a minted
/// credential it cannot mean expiry at all, because expiry says
/// `ExpiredToken`. Classifying it here would turn a configuration fault into
/// a mint loop: mint, fail, mint, fail, spending STS calls and hiding the
/// real cause behind credential churn. Retrying is the better failure there.
const REFUSED_CREDENTIAL_CODES: [&str; 4] = [
    "ExpiredToken",
    "TokenRefreshRequired",
    "InvalidToken",
    "InvalidAccessKeyId",
];

/// Opening and closing tags of the `Code` element in S3's XML error body.
const CODE_OPEN: &str = "<Code>";
const CODE_CLOSE: &str = "</Code>";

/// Whether a `Generic` error is S3 refusing the credential, read off the
/// `Code` element of the XML body it answered with.
///
/// Read from the rendered message because that is where `object_store`
/// leaves it: the body is formatted into the error's `source` and the code is
/// not a field this crate can reach any other way. The element is parsed out
/// and compared whole rather than searched for as a substring — a request
/// against an object whose KEY contains `ExpiredToken` renders that name into
/// the same message, and a substring test would read a throttle on that
/// object as a dead credential.
///
/// A body this cannot parse — no `Code` element, or a credential fault S3
/// words some other way — is left classified as it is today. That is the safe
/// direction: a miss costs the retry the caller already gets, while a false
/// positive would send it to mint a credential it does not need.
///
/// The LAST `Code` element is the one read, not the first. `object_store`
/// renders the failing path ahead of the response body, so anything a caller
/// controls appears before S3's XML, and S3 escapes the content of its own
/// `Message`, so it never emits a second literal `Code` after the real one.
///
/// That ordering is belt-and-braces rather than the load-bearing guard, and
/// it is worth being exact about which risk is which. A key cannot forge a
/// whole `Code` element: the URI is percent-encoded with a set that keeps
/// only alphanumerics and `-._~/`, so `<` and `>` arrive as `%3C` and `%3E`.
/// What a key CAN carry is the bare word — `data/ExpiredToken/part-0.parquet`
/// survives verbatim — which is why the element is parsed at all instead of
/// searching the message for the code. Reading from the end costs nothing and
/// keeps the parse correct if that encoding ever loosens.
///
/// Read off the rendered string, and only off it, for two reasons that are
/// properties of `object_store` rather than choices here:
///
/// - The body is already flattened into the top level. A failed request
///   becomes `Generic { source: RetryError }`, and `RetryError`'s `Display`
///   ends by writing its inner `RequestError`, whose `Status` variant renders
///   the status and the whole response body. Walking `Error::source` would
///   reach the same text one level down.
/// - The typed form is out of reach. `RetryError` carries `status()` and
///   `body()` as public methods, which would make this exact, but it lives in
///   a `pub(crate)` module and cannot be named — let alone downcast to — from
///   outside the crate.
///
/// Anchoring on the status text was considered and is a trap: the rendering
/// is `Server returned non-2xx status code: 400 Bad Request`, so the obvious
/// `"status 400"` matches nothing and would turn this function into a
/// constant `false`.
fn is_refused_credential(source: &(dyn std::error::Error + Send + Sync + 'static)) -> bool {
    let rendered = source.to_string();
    let Some((_, rest)) = rendered.rsplit_once(CODE_OPEN) else {
        return false;
    };
    let Some((code, _)) = rest.split_once(CODE_CLOSE) else {
        return false;
    };
    REFUSED_CREDENTIAL_CODES.contains(&code.trim())
}

/// Translate an `object_store::Error` to our `StorageError`.
/// Same shape as the LocalFS provider's translate; kept here
/// rather than shared to keep each backend file self-
/// contained (the error mappings may diverge if S3's surface
/// of errors widens).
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
        // A refused credential arrives here rather than in the arm above,
        // because S3 answers 400 with the code in the body. It is the same
        // fault and gets the same classification, so a caller that heals a
        // refusal by re-minting heals this one too.
        ObjError::Generic { ref source, .. } if is_refused_credential(source.as_ref()) => {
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
impl StorageProvider for S3StorageProvider {
    async fn head(&self, uri: &str) -> Result<ObjectMeta, StorageError> {
        let path = self.path(uri)?;
        let meta = self
            .store
            .head(&path)
            .await
            .map_err(|e| translate(uri, e))?;
        self.meter.record_head();
        Ok(etag_meta(meta))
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
        // etag and bytes are atomically paired in the same response, so
        // no follow-up HEAD is needed.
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
        .map(|(bytes, meta)| (bytes, etag_meta(meta)));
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
            fields(uri = uri, len = tracing::field::Empty, hedged = tracing::field::Empty)
        )
    )]
    async fn get_if_none_match(
        &self,
        uri: &str,
        etag: &str,
    ) -> Result<Option<(Bytes, ObjectMeta)>, StorageError> {
        let path = self.path(uri)?;
        // Native `If-None-Match`: an unchanged object comes back as a
        // bodyless 304 instead of a full read. Both arms are still a
        // billable GET (0 body bytes on 304).
        let out = retry::read_whole(
            uri,
            retry::Hedging::reads(&self.meter, &self.read_latency),
            None,
            || async {
                let options = GetOptions {
                    if_none_match: Some(etag.to_string()),
                    ..GetOptions::default()
                };
                match self.store.get_opts(&path, options).await {
                    Ok(result) => Ok(Some(retry::Response::new(result, move |e| {
                        translate(uri, e)
                    }))),
                    Err(ObjError::NotModified { .. }) => Ok(None),
                    Err(e) => Err(translate(uri, e)),
                }
            },
        )
        .await
        .map(|read| read.map(|(bytes, meta)| (bytes, etag_meta(meta))));
        match &out {
            Ok(Some((b, _))) => {
                self.meter.record_get(uri, None, b.len() as u64);
                record("len", b.len() as u64);
            }
            Ok(None) => {
                self.meter.record_get(uri, None, 0);
                record("len", 0);
            }
            Err(_) => {}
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

    /// Tail-fetch path: — single-RTT tail fetch via S3's native
    /// `Range: bytes=-len` suffix-range form. The response
    /// carries the total object size in `GetResult::meta.size`,
    /// so callers don't need a separate HEAD round-trip just
    /// to learn the size.
    ///
    /// Compared to the default trait impl (HEAD + bounded
    /// GET = 2 RTTs), this collapses to 1 RTT — on a typical
    /// in-region AWS S3 path that's a ~25-50 ms saving per
    /// cold open.
    #[cfg_attr(
        feature = "detailed-tracing",
        tracing::instrument(skip_all, fields(uri = uri, len = len, hedged = tracing::field::Empty))
    )]
    async fn tail(&self, uri: &str, len: u64) -> Result<(Bytes, u64), StorageError> {
        if len == 0 {
            // Suffix-range of 0 isn't well-defined in HTTP;
            // fall through to a HEAD so we still return the
            // size for consistency with the default impl.
            let meta = self.head(uri).await?;
            return Ok((Bytes::new(), meta.size));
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
        // Re-issue transient failures like the read paths. A create the
        // store accepted can still come back failed, so every issue carries
        // this call's id and a `PreconditionFailed` is settled with one HEAD
        // (see `create_with_reissue`).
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
                        .map(|r| r.e_tag)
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
                Ok((head.attributes, head.meta.e_tag))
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
        let opts = match expected_etag {
            // None == create-only-if-absent.
            None => PutOptions {
                mode: PutMode::Create,
                ..Default::default()
            },
            // Some(tag) == native S3 conditional update.
            // S3 enforces the etag-match atomically; on
            // conflict the server returns 412 Precondition
            // Failed, which object_store maps to
            // `Error::Precondition` and our translate maps
            // to `StorageError::PreconditionFailed`. No
            // TOCTOU window — the read-then-write that
            // LocalFS needs (and races) is unnecessary here.
            Some(expected) => PutOptions {
                mode: PutMode::Update(UpdateVersion {
                    e_tag: Some(expected.to_string()),
                    version: None,
                }),
                ..Default::default()
            },
        };
        let n = bytes.len() as u64;
        let out = self
            .store
            .put_opts(&path, PutPayload::from_bytes(bytes), opts)
            .await
            .map(|r| r.e_tag)
            .map_err(|e| translate(uri, e));
        if out.is_ok() {
            self.meter.record_put(n);
        }
        out
    }

    async fn put_multipart(&self, uri: &str) -> Result<Box<dyn MultipartUpload>, StorageError> {
        let path = self.path(uri)?;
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
            out.push((logical_list_key(&self.prefix, &location), etag_meta(meta)));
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
    //! Unit tests for error translation, path parsing, and constructors.
    //! `StorageProvider` wire round-trips live in
    //! `tests/supertable/storage/rustfs_s3_wire.rs` (integration test binary —
    //! the lib unit-test graph cannot link `infino_bench_utils` without a second
    //! `infino` crate instance).

    use super::*;
    use crate::storage::stalling_endpoint::{
        Endpoint, Read, Stall, assert_stalled_read_recovers, stalling_endpoint,
    };

    // ---- translate -----------------------------------------------------

    #[test]
    fn translate_not_found_to_typed_variant() {
        let err = translate(
            "some/key",
            ObjError::NotFound {
                path: "some/key".into(),
                source: "raw".into(),
            },
        );
        match err {
            StorageError::NotFound { uri } => assert_eq!(uri, "some/key"),
            other => panic!("expected NotFound; got {other:?}"),
        }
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
                store: "S3",
                source: "boom".into(),
            },
        );
        match err {
            StorageError::TransientExhausted { uri, .. } => assert_eq!(uri, "k"),
            other => panic!("expected TransientExhausted; got {other:?}"),
        }
    }

    /// The message `object_store` actually renders for a failed S3 request,
    /// as of 0.13: `RetryError`'s `Display` writes the method, the full URI
    /// and the elapsed time, then ` - ` and its inner `RequestError`, whose
    /// `Status` variant is `Server returned non-2xx status code: {status}:
    /// {body}`.
    ///
    /// Written out here because every other case in this test builds a source
    /// string of its own convenience, and a classifier that only ever sees
    /// convenient input can pass while doing nothing at all against the real
    /// thing. Note what it contains: the URI, with the object key, ahead of
    /// the body — which is why the LAST `Code` element is the one read.
    fn rendered_s3_failure(key: &str, code: &str) -> String {
        format!(
            "Error performing GET https://bucket.s3.us-east-1.amazonaws.com/{key} in 1.204s \
             - Server returned non-2xx status code: 400 Bad Request: \
             <?xml version=\"1.0\" encoding=\"UTF-8\"?><Error><Code>{code}</Code>\
             <Message>The provided token has expired.</Message>\
             <RequestId>ABC123</RequestId></Error>"
        )
    }

    /// The classifier against the shape `object_store` really produces, not a
    /// convenient one: a lapsed credential is a refusal, and a throttle on an
    /// object whose key is spelled like a credential code is not.
    #[test]
    fn translate_the_message_object_store_actually_renders() {
        let refused = translate(
            "k",
            ObjError::Generic {
                store: "S3",
                source: rendered_s3_failure("data/part-0.parquet", "ExpiredToken").into(),
            },
        );
        match refused {
            StorageError::PermissionDenied { uri } => assert_eq!(uri, "k"),
            other => panic!("expected PermissionDenied; got {other:?}"),
        }

        let throttled_on_a_confusing_key = translate(
            "k",
            ObjError::Generic {
                store: "S3",
                source: rendered_s3_failure("ExpiredToken/part-0.parquet", "SlowDown").into(),
            },
        );
        match throttled_on_a_confusing_key {
            StorageError::TransientExhausted { uri, .. } => assert_eq!(uri, "k"),
            other => panic!("expected TransientExhausted; got {other:?}"),
        }
    }

    /// An expired or unknown credential reaches us as `Generic`, because S3
    /// answers 400 with the code in an XML body rather than 401 or 403. It is
    /// the same refusal as the typed variants and is classified the same, so a
    /// caller that heals a refusal by minting a fresh credential heals this
    /// one too instead of retrying a fault that will never clear.
    #[test]
    fn translate_a_refused_credential_code_to_permission_denied() {
        let body = |code: &str| {
            format!(
                "Error performing GET: status 400 Bad Request: \
                 <?xml version=\"1.0\" encoding=\"UTF-8\"?><Error><Code>{code}</Code>\
                 <Message>The provided token has expired.</Message></Error>"
            )
        };
        for code in REFUSED_CREDENTIAL_CODES {
            let err = translate(
                "k",
                ObjError::Generic {
                    store: "S3",
                    source: body(code).into(),
                },
            );
            match err {
                StorageError::PermissionDenied { uri } => assert_eq!(uri, "k", "{code}"),
                other => panic!("expected PermissionDenied for {code}; got {other:?}"),
            }
        }
        // A generic fault that names no such code keeps the transient
        // classification: retrying a throttle or a dropped socket is right,
        // and only the credential codes are not.
        let throttled = translate(
            "k",
            ObjError::Generic {
                store: "S3",
                source: "status 503 Slow Down: <Error><Code>SlowDown</Code></Error>".into(),
            },
        );
        match throttled {
            StorageError::TransientExhausted { uri, .. } => assert_eq!(uri, "k"),
            other => panic!("expected TransientExhausted; got {other:?}"),
        }

        // The code is read out of the `Code` element, not searched for in the
        // message, so an object whose KEY carries one of these names does not
        // turn its own throttle into a dead credential. A caller may name a
        // table anything.
        let named_like_a_code = translate(
            "k",
            ObjError::Generic {
                store: "S3",
                source: "status 503 Slow Down for /bucket/ExpiredToken/part-0.parquet: \
                         <Error><Code>SlowDown</Code></Error>"
                    .into(),
            },
        );
        match named_like_a_code {
            StorageError::TransientExhausted { uri, .. } => assert_eq!(uri, "k"),
            other => {
                panic!("expected TransientExhausted for a key named like a code; got {other:?}")
            }
        }

        // A key carrying a whole `Code` element of its own does not speak for
        // the response. This one the encoder already prevents — the URI keeps
        // only alphanumerics and `-._~/`, so `<` and `>` arrive percent-
        // encoded — so it is defence in depth against that loosening, not a
        // shape reachable today. The reachable one is the bare word above.
        let key_forges_the_element = translate(
            "k",
            ObjError::Generic {
                store: "S3",
                source: "Error performing GET /bucket/<Code>ExpiredToken</Code>/part-0.parquet: \
                         <Error><Code>SlowDown</Code></Error>"
                    .into(),
            },
        );
        match key_forges_the_element {
            StorageError::TransientExhausted { uri, .. } => assert_eq!(uri, "k"),
            other => panic!("expected TransientExhausted for a forged element; got {other:?}"),
        }

        // And the converse still classifies: wrapper text ahead of a real
        // refusal does not hide it.
        let wrapped = translate(
            "k",
            ObjError::Generic {
                store: "S3",
                source: "Error performing GET /bucket/data/part-0.parquet: \
                         <Error><Code>ExpiredToken</Code></Error>"
                    .into(),
            },
        );
        match wrapped {
            StorageError::PermissionDenied { uri } => assert_eq!(uri, "k"),
            other => panic!("expected PermissionDenied; got {other:?}"),
        }

        // A body with no `Code` element at all is left as it was: a miss
        // costs the retry the caller already gets.
        let unparseable = translate(
            "k",
            ObjError::Generic {
                store: "S3",
                source: "error sending request".into(),
            },
        );
        match unparseable {
            StorageError::TransientExhausted { uri, .. } => assert_eq!(uri, "k"),
            other => panic!("expected TransientExhausted; got {other:?}"),
        }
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
        // Any object_store error variant that isn't one of the
        // explicit arms above maps to Permanent. UnknownConfigurationKey
        // is a stable variant we can construct without an API quirk.
        let err = translate(
            "k",
            ObjError::UnknownConfigurationKey {
                store: "S3",
                key: "foo".into(),
            },
        );
        match err {
            StorageError::Permanent { uri, .. } => assert_eq!(uri, "k"),
            other => panic!("expected Permanent; got {other:?}"),
        }
    }

    // ---- path ----------------------------------------------------------

    #[test]
    fn path_parses_simple_uri() {
        let p = endpoint_provider().path("foo/bar.txt").expect("parse");
        assert_eq!(p.to_string(), "foo/bar.txt");
    }

    #[test]
    fn path_parses_nested_uri() {
        let p = endpoint_provider()
            .path("manifest/manifest-000042.json")
            .expect("parse");
        assert_eq!(p.to_string(), "manifest/manifest-000042.json");
    }

    // ---- constructors --------------------------------------------------

    fn endpoint_provider() -> S3StorageProvider {
        // Pure construction — no I/O. Builds the inner
        // AmazonS3 with explicit credentials targeting a
        // fake endpoint. Useful for testing `bucket()` and
        // `path()` without spinning up the RustFS harness.
        S3StorageProvider::new_with_endpoint(
            "http://127.0.0.1:1",
            "test-bucket",
            "AKIATESTKEY",
            "secret/example",
            "us-east-1",
            None,
        )
        .expect("construct with endpoint")
    }

    #[test]
    fn new_with_endpoint_builds_succeeds_and_exposes_bucket() {
        let p = endpoint_provider();
        assert_eq!(p.bucket(), "test-bucket");
    }

    #[test]
    fn from_object_store_preserves_bucket() {
        // Construct an AmazonS3 directly and wrap it via the
        // escape-hatch constructor. Exercises the wrapping
        // path without going through `new_with_endpoint`'s
        // builder.
        let store = AmazonS3Builder::new()
            .with_endpoint("http://127.0.0.1:1")
            .with_bucket_name("hatch-bucket")
            .with_access_key_id("AKIATESTKEY")
            .with_secret_access_key("secret")
            .with_region("us-east-1")
            .with_allow_http(true)
            .with_virtual_hosted_style_request(false)
            .build()
            .expect("build AmazonS3");
        let p = S3StorageProvider::from_object_store("hatch-bucket", store);
        assert_eq!(p.bucket(), "hatch-bucket");
    }

    #[test]
    fn debug_impl_does_not_panic() {
        // S3StorageProvider derives Debug; print it to ensure
        // the impl block isn't dropped accidentally.
        let p = endpoint_provider();
        let s = format!("{p:?}");
        assert!(s.contains("S3StorageProvider"));
    }

    // ---- pure helpers: prefix / key ------------------------------------

    #[test]
    fn normalize_prefix_trims_surrounding_slashes() {
        assert_eq!(normalize_prefix("/tbl/"), "tbl");
        assert_eq!(normalize_prefix("///a/b///"), "a/b");
        assert_eq!(normalize_prefix("plain"), "plain");
        assert_eq!(normalize_prefix(""), "");
    }

    #[test]
    fn key_without_prefix_strips_leading_slash() {
        let p = endpoint_provider();
        assert_eq!(p.prefix(), "");
        assert_eq!(p.key("/foo/bar"), "foo/bar");
        assert_eq!(p.key("foo/bar"), "foo/bar");
    }

    #[test]
    fn key_with_prefix_prepends_and_strips_leading_slash() {
        let mut p = endpoint_provider();
        p.prefix = "tbl".into();
        assert_eq!(p.prefix(), "tbl");
        assert_eq!(p.key("data/seg-1"), "tbl/data/seg-1");
        assert_eq!(p.key("/data/seg-1"), "tbl/data/seg-1");
    }

    #[test]
    fn new_with_endpoint_and_prefix_normalizes_and_applies_prefix() {
        let p = S3StorageProvider::new_with_endpoint_and_prefix(
            "http://127.0.0.1:1",
            "b",
            "AKIATESTKEY",
            "secret",
            "us-east-1",
            "/scoped/tbl/",
            None,
        )
        .expect("construct with endpoint + prefix");
        assert_eq!(p.bucket(), "b");
        assert_eq!(p.prefix(), "scoped/tbl");
        assert_eq!(p.key("data/seg-1"), "scoped/tbl/data/seg-1");
    }

    #[test]
    fn object_store_handle_returns_path_under_prefix() {
        let mut p = endpoint_provider();
        p.prefix = "tbl".into();
        let (_, path) = p
            .object_store_handle("data/seg-1")
            .expect("handle for valid uri");
        assert_eq!(path.to_string(), "tbl/data/seg-1");
    }

    // ---- stalled reads, through the real client ---------------------------

    /// The bucket, credentials and region the stalled-read tests' provider is built with; the
    /// endpoint checks none of them.
    const STALL_BUCKET: &str = "bucket";
    const STALL_ACCESS_KEY: &str = "AKIATESTKEY";
    const STALL_SECRET: &str = "secret";
    const STALL_REGION: &str = "us-east-1";

    /// An S3 provider whose store is `endpoint`, its usage counted on `meter`.
    fn stalling_provider(endpoint: &Endpoint, meter: &Arc<UsageMeter>) -> S3StorageProvider {
        S3StorageProvider::new_with_endpoint(
            endpoint.url.clone(),
            STALL_BUCKET,
            STALL_ACCESS_KEY,
            STALL_SECRET,
            STALL_REGION,
            None,
        )
        .expect("provider")
        .with_usage_meter(Arc::clone(meter))
    }

    /// Through the real S3 client: a range GET whose headers never arrive gets a second request
    /// after its delay, so the read returns in seconds instead of waiting out the 30 s request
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

    /// Through the real S3 client: a range GET whose body stops partway is dropped after its
    /// idle timeout and only its missing bytes are asked for again.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_range_get_with_a_stalled_body_asks_again_for_its_missing_bytes() {
        let endpoint = stalling_endpoint(Stall::MidBody);
        let meter = UsageMeter::new();
        let provider = stalling_provider(&endpoint, &meter);
        assert_stalled_read_recovers(&provider, &meter, &endpoint, Stall::MidBody, Read::Range)
            .await;
    }

    /// Through the real S3 client: a tail whose headers never arrive gets a second request after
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

    /// Through the real S3 client: a whole-object GET whose body stops partway is dropped after
    /// its idle timeout and sent again whole.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_get_with_a_stalled_body_is_sent_again() {
        let endpoint = stalling_endpoint(Stall::MidBody);
        let meter = UsageMeter::new();
        let provider = stalling_provider(&endpoint, &meter);
        assert_stalled_read_recovers(&provider, &meter, &endpoint, Stall::MidBody, Read::Whole)
            .await;
    }

    // ---- shared stores ---------------------------------------------------

    /// Providers of one bucket and options share one built store; other
    /// options build their own.
    #[test]
    fn one_bucket_and_options_share_one_store() {
        let creds = |region: &str| {
            StorageOptions::from([
                ("aws_region".to_string(), region.to_string()),
                ("aws_access_key_id".to_string(), "id".to_string()),
                ("aws_secret_access_key".to_string(), "secret".to_string()),
            ])
        };
        let one =
            S3StorageProvider::new_with_prefix("shared", "one", &creds("us-east-1")).expect("one");
        let two =
            S3StorageProvider::new_with_prefix("shared", "two", &creds("us-east-1")).expect("two");
        assert!(Arc::ptr_eq(&one.store, &two.store));
        assert_ne!(one.prefix, two.prefix, "each keeps its own prefix");

        let other = S3StorageProvider::new_with_prefix("shared", "one", &creds("eu-west-1"))
            .expect("other");
        assert!(!Arc::ptr_eq(&one.store, &other.store));
    }
}
