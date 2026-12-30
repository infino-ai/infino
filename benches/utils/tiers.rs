// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! Shared warm / cold storage tier helpers for canonical benches.
//!
//! - **Warm**: `Supertable::open` from object storage + `DiskCacheStore` (local cache hits).
//! - **Cold**: fresh disk cache per iteration → object-store range GETs.
//!
//! Backend is chosen explicitly by `INFINO_BENCH_STORE` (`rustfs` default |
//! `s3` | `azure` | `gcs`) — never inferred from which credential is set.
//! `s3` reads `INFINO_REAL_S3_BUCKET`, `azure` reads
//! `INFINO_REAL_AZURE_CONTAINER`, `gcs` reads `INFINO_REAL_GCS_BUCKET`.

use std::{
    fs,
    sync::{Arc, OnceLock},
    thread,
    time::{Duration, Instant},
};

use bytes::Bytes;
use infino::{
    config::CrcVerification,
    superfile::SuperfileReader,
    supertable::{
        SuperfileUri, Supertable, SupertableOptions,
        manifest::SubsectionOffsets,
        reader_cache::{ColdFetchMode, DiskCacheConfig, DiskCacheStore, LruPolicy, ReadIntent},
        storage::{
            AzureStorageProvider, GcsStorageProvider, LocalFsStorageProvider, S3StorageProvider,
            StorageProvider,
        },
    },
};
use tempfile::TempDir;
use tokio::runtime::Runtime;

use crate::{
    rustfs_server::{self, RustFsBucketLease},
    storage_options::{
        azure_storage_options_from_env, gcs_storage_options_from_env, s3_storage_options_from_env,
    },
};

/// Bytes in one gibibyte, for GiB-denominated cache budgets.
const GIB_BYTES: u64 = 1u64 << 30;
/// Bytes in one mebibyte.
const MIB_BYTES: u64 = 1u64 << 20;
/// Default ingest disk-cache budget (GiB) when no env override is set.
const DEFAULT_INGEST_CACHE_GIB: u64 = 8;
/// Auto-sized search cache adds `index_size / this` headroom (+10%).
const INDEX_CACHE_HEADROOM_DIVISOR: u64 = 10;
/// Disk-cache budget (GiB) for single-superfile tier benches.
const SUPERFILE_CACHE_GIB: u64 = 4;
/// Parallel cold-fetch streams used by the bench disk cache.
const BENCH_COLD_FETCH_STREAMS: usize = 8;
/// Cold-fetch range chunk size (8 MiB) used by the bench disk cache.
const BENCH_COLD_FETCH_CHUNK_BYTES: u64 = 8 * MIB_BYTES;
/// Mmap promotion timers disabled in benches (no idle eviction).
const MMAP_TIMER_DISABLED_SECS: u64 = 0;
/// How long a bench background fill yields to a foreground reader before
/// promoting anyway. Longer than any single measurement, so deferral stays
/// in force for the whole run and cold/warm phases measure the same states
/// they always have.
const BENCH_PROMOTION_DEFER_TIMEOUT: Duration = Duration::from_secs(3600);

const SUPERFILE_BENCH_PREFIX: &str = "infino-superfile-bench";

/// How long [`RetryingTempDir`] keeps retrying removal before giving up.
const CACHE_DIR_REMOVE_MAX_WAIT: Duration = Duration::from_secs(60);
/// Pause between [`RetryingTempDir`] removal attempts.
const CACHE_DIR_REMOVE_RETRY_INTERVAL: Duration = Duration::from_millis(500);

/// Cache tempdir whose removal survives in-flight background writes.
///
/// `TempDir`'s `Drop` swallows `remove_dir_all` errors. A cold-tier
/// consumer's disk cache can still be flushing fetched ranges to disk when
/// its guard drops, so a one-shot removal races the cache's file creation,
/// fails with "directory not empty", and silently leaves a multi-gigabyte
/// cache tree behind — repeated fresh-cache iterations then fill the disk
/// until the run dies of `StorageFull`. Guards must declare this field
/// *after* the consumer (fields drop in declaration order) so the cache is
/// shut down first; the retry loop then absorbs any writes still landing
/// from background tasks that outlive the consumer handle.
pub struct RetryingTempDir(Option<TempDir>);

impl From<TempDir> for RetryingTempDir {
    fn from(dir: TempDir) -> Self {
        Self(Some(dir))
    }
}

impl Drop for RetryingTempDir {
    fn drop(&mut self) {
        let Some(dir) = self.0.take() else { return };
        let path = dir.keep();
        let deadline = Instant::now() + CACHE_DIR_REMOVE_MAX_WAIT;
        loop {
            // Keep the last outcome for the give-up warning: a persistent
            // error (e.g. permissions) reads very differently from an `Ok`
            // whose tree reappeared under a still-running fill.
            let last = fs::remove_dir_all(&path);
            if !path.exists() {
                return;
            }
            if Instant::now() >= deadline {
                let outcome = match &last {
                    Ok(()) => "last removal returned Ok but the tree persisted \
                               (still being recreated by a live fill?)"
                        .to_string(),
                    Err(e) => format!("last removal error: {e}"),
                };
                eprintln!(
                    "[bench] WARNING: cache dir {} still present after {}s of removal retries; {outcome}",
                    path.display(),
                    CACHE_DIR_REMOVE_MAX_WAIT.as_secs()
                );
                return;
            }
            thread::sleep(CACHE_DIR_REMOVE_RETRY_INTERVAL);
        }
    }
}

/// Storage tier exercised by a search bench row.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tier {
    Warm,
    Cold,
}

impl Tier {
    pub const ALL: [Tier; 2] = [Tier::Warm, Tier::Cold];

    pub fn label(self) -> &'static str {
        match self {
            Tier::Warm => "warm",
            Tier::Cold => "cold",
        }
    }
}

/// Stable report group name for a tiered search bench family (`superfile_vec`, `supertable_fts`, …).
pub fn search_group_name(family: &str, tier: Tier, storage_label: Option<&str>) -> String {
    match tier {
        Tier::Warm => format!("{family}_warm_search"),
        Tier::Cold => {
            let label = storage_label.expect("cold groups need a storage label");
            format!("{family}_{}_search_{label}", tier.label())
        }
    }
}

/// Selected object-store backend for warm/cold tiers.
pub struct StorageFixture {
    pub storage: Arc<dyn StorageProvider>,
    pub storage_label: &'static str,
    /// `true` for a real remote backend (S3, Azure, or GCS), `false` for RustFS.
    pub remote: bool,
    /// Remote prefix to delete when the run finishes (`None` for the
    /// auto-cleaned emulator tempdirs, or when `INFINO_BENCH_KEEP_TABLE` is set).
    pub cleanup: Option<PrefixCleanup>,
    _keepalive: StorageKeepalive,
}

pub(crate) enum StorageKeepalive {
    RustFs { _bucket: RustFsBucketLease },
    Remote,
}

impl StorageFixture {
    /// Split out the fields an [`IngestResult`] needs while keeping the
    /// emulator bucket (RustFS) alive through warm/cold search.
    pub(crate) fn into_ingest_parts(
        self,
    ) -> (
        Arc<dyn StorageProvider>,
        &'static str,
        Option<PrefixCleanup>,
        StorageKeepalive,
    ) {
        (
            self.storage,
            self.storage_label,
            self.cleanup,
            self._keepalive,
        )
    }
}

/// A real-backend prefix a bench run created and must delete on exit so it
/// accrues no storage cost. The supertable build writes many objects
/// (superfiles, manifests, the pointer) under one unique prefix; cleanup lists
/// every key beneath it and deletes them. `root` is an *un*-prefixed provider
/// (bucket/container root): `list_with_prefix` takes an absolute key prefix
/// and `delete` targets the absolute keys it returns verbatim, so both sides
/// agree on the same keyspace.
#[derive(Clone)]
pub struct PrefixCleanup {
    root: Arc<dyn StorageProvider>,
    prefix: String,
    label: &'static str,
}

/// Delete every object under a bench prefix on its (S3, Azure, or GCS) backend.
pub fn cleanup_prefix(cleanup: &PrefixCleanup) {
    let root = Arc::clone(&cleanup.root);
    let prefix = cleanup.prefix.clone();
    let result: Result<usize, String> = block_on(async move {
        let keys = root
            .list_with_prefix(&prefix)
            .await
            .map_err(|e| e.to_string())?;
        let n = keys.len();
        for key in &keys {
            root.delete(key).await.map_err(|e| e.to_string())?;
        }
        Ok(n)
    });
    match result {
        Ok(n) => eprintln!(
            "[tiers] cleanup {} prefix={}: deleted {n} objects",
            cleanup.label, cleanup.prefix
        ),
        Err(e) => eprintln!(
            "[tiers] cleanup {} prefix={}: FAILED ({e}) — objects may remain",
            cleanup.label, cleanup.prefix
        ),
    }
}

/// Where one bench table lives, kept alive for as long as the table is used.
/// Holds the whole [`StorageFixture`], so a RustFS bucket lease lives as
/// long as this does, and deletes the run's prefix on a real backend when it
/// drops, unwinding included.
pub enum FixtureStore {
    /// A temporary directory, removed when the fixture goes.
    Local { _dir: TempDir },
    /// The object store `INFINO_BENCH_STORE` names, its prefix deleted when
    /// the fixture goes.
    Selected(StorageFixture),
}

impl Drop for FixtureStore {
    fn drop(&mut self) {
        if let Self::Selected(fixture) = self
            && let Some(cleanup) = &fixture.cleanup
        {
            cleanup_prefix(cleanup);
        }
    }
}

/// Storage for one table: the object store `INFINO_BENCH_STORE` names when
/// set, a temporary directory otherwise. Keep the returned [`FixtureStore`]
/// alive for as long as the table is used.
pub fn fixture_store() -> (Arc<dyn StorageProvider>, FixtureStore) {
    if std::env::var_os("INFINO_BENCH_STORE").is_some() {
        let fixture = block_on(supertable_storage_fixture());
        (
            Arc::clone(&fixture.storage),
            FixtureStore::Selected(fixture),
        )
    } else {
        let dir = TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("localfs"));
        (storage, FixtureStore::Local { _dir: dir })
    }
}

/// A single superfile committed to object storage (1M tier benches).
pub struct SuperfileCommitted {
    pub storage: Arc<dyn StorageProvider>,
    pub uri: SuperfileUri,
    /// Object key under the storage provider (same bytes the warm
    /// path built — uploaded verbatim for lazy vector open).
    pub object_path: String,
    pub object_size: u64,
    pub storage_label: &'static str,
    pub cleanup_path: Option<String>,
    _keepalive: StorageKeepalive,
}

impl SuperfileCommitted {
    /// Delete the uploaded object on a real backend. RustFS fixtures delete
    /// the whole bucket when the lease drops, so they carry no `cleanup_path`.
    pub fn cleanup(&self) {
        let Some(path) = self.cleanup_path.as_deref() else {
            return;
        };
        let (storage, label) = (Arc::clone(&self.storage), self.storage_label);
        let result = block_on(async move { storage.delete(path).await });
        match result {
            Ok(()) => eprintln!("[tiers] cleanup {label} superfile path={path}: deleted"),
            Err(e) => eprintln!("[tiers] cleanup {label} superfile path={path}: {e}"),
        }
    }
}

impl Drop for SuperfileCommitted {
    fn drop(&mut self) {
        self.cleanup();
    }
}

/// One runtime for the whole bench process. The shared RustFS session daemon
/// is started on first use and must outlive warm/cold tiers in the same process.
static TIER_RUNTIME: OnceLock<Runtime> = OnceLock::new();

fn tier_runtime() -> &'static Runtime {
    TIER_RUNTIME.get_or_init(|| Runtime::new().expect("tokio runtime for tier benches"))
}

pub fn block_on<F: std::future::Future>(fut: F) -> F::Output {
    tier_runtime().block_on(fut)
}

pub fn real_s3_bucket_env() -> Option<String> {
    std::env::var("INFINO_REAL_S3_BUCKET")
        .or_else(|_| std::env::var("INFINO_TEST_REAL_S3_BUCKET"))
        .ok()
}

pub fn real_s3_prefix_root(default: &str) -> String {
    std::env::var("INFINO_REAL_S3_PREFIX").unwrap_or_else(|_| default.to_string())
}

fn azure_container_env() -> Option<String> {
    std::env::var("INFINO_REAL_AZURE_CONTAINER")
        .or_else(|_| std::env::var("INFINO_TEST_REAL_AZURE_CONTAINER"))
        .ok()
}

fn azure_prefix_root(default: &str) -> String {
    std::env::var("INFINO_REAL_AZURE_PREFIX").unwrap_or_else(|_| default.to_string())
}

fn gcs_bucket_env() -> Option<String> {
    std::env::var("INFINO_REAL_GCS_BUCKET")
        .or_else(|_| std::env::var("INFINO_TEST_REAL_GCS_BUCKET"))
        .ok()
}

fn gcs_prefix_root(default: &str) -> String {
    std::env::var("INFINO_REAL_GCS_PREFIX").unwrap_or_else(|_| default.to_string())
}

/// Whether to retain the run's unique prefix instead of deleting it.
fn keep_table() -> bool {
    std::env::var_os("INFINO_BENCH_KEEP_TABLE").is_some()
}

/// The object-store backend a run targets, chosen explicitly by
/// `INFINO_BENCH_STORE` (`rustfs` default | `s3` | `azure` | `gcs`) — never
/// inferred from which credential happens to be set.
#[derive(Debug, PartialEq, Eq)]
enum Backend {
    /// Local RustFS daemon (HTTPS S3 wire path).
    RustFs,
    /// Real AWS S3.
    S3 { bucket: String },
    /// Real Azure Blob.
    Azure { container: String },
    /// Real Google Cloud Storage.
    Gcs { bucket: String },
    /// Real local filesystem (e.g. a fast local disk) — isolates index logic
    /// from object-store write-path limits. Full OCC + multipart are provided
    /// by `LocalFsStorageProvider`, so the multi-commit path works.
    Local { root: String },
}

impl Backend {
    fn from_env() -> Result<Self, String> {
        let store = std::env::var("INFINO_BENCH_STORE").unwrap_or_else(|_| "rustfs".into());
        if store == "local" {
            let root = std::env::var("INFINO_BENCH_LOCAL_ROOT")
                .unwrap_or_else(|_| "/data/bench-store".into());
            return Ok(Self::Local { root });
        }
        Self::parse(
            &store,
            real_s3_bucket_env(),
            azure_container_env(),
            gcs_bucket_env(),
        )
    }

    /// Pure resolution: real backends require their location env. Split out
    /// so selection is unit-testable without mutating process env.
    fn parse(
        store: &str,
        s3_bucket: Option<String>,
        azure_container: Option<String>,
        gcs_bucket: Option<String>,
    ) -> Result<Self, String> {
        match store {
            "rustfs" => Ok(Self::RustFs),
            "s3" => s3_bucket
                .map(|bucket| Self::S3 { bucket })
                .ok_or_else(|| "INFINO_BENCH_STORE=s3 requires INFINO_REAL_S3_BUCKET".to_string()),
            "azure" => azure_container
                .map(|container| Self::Azure { container })
                .ok_or_else(|| {
                    "INFINO_BENCH_STORE=azure requires INFINO_REAL_AZURE_CONTAINER".to_string()
                }),
            "gcs" => gcs_bucket
                .map(|bucket| Self::Gcs { bucket })
                .ok_or_else(|| {
                    "INFINO_BENCH_STORE=gcs requires INFINO_REAL_GCS_BUCKET".to_string()
                }),
            "s3s_fs" => Err(
                "INFINO_BENCH_STORE=s3s_fs was removed; use rustfs (default), s3, azure, or gcs"
                    .to_string(),
            ),
            other => Err(format!(
                "unknown INFINO_BENCH_STORE={other} (want rustfs|s3|azure|gcs)"
            )),
        }
    }

    fn label(&self) -> &'static str {
        match self {
            Self::RustFs => "rustfs",
            Self::S3 { .. } => "s3",
            Self::Azure { .. } => "azure",
            Self::Gcs { .. } => "gcs",
            Self::Local { .. } => "local",
        }
    }

    /// Namespace root under the bucket/container for this run's objects.
    fn prefix_root(&self, default: &str) -> String {
        match self {
            Self::RustFs => default.to_string(),
            Self::S3 { .. } => real_s3_prefix_root(default),
            Self::Azure { .. } => azure_prefix_root(default),
            Self::Gcs { .. } => gcs_prefix_root(default),
            Self::Local { .. } => default.to_string(),
        }
    }

    /// Provider for a production object store, scoped to `prefix`. `None` for
    /// the local RustFS bench session (leased per fixture). `prefix = ""` gives
    /// the bucket/container root.
    fn provider(&self, prefix: &str) -> Option<Arc<dyn StorageProvider>> {
        match self {
            Self::RustFs => None,
            Self::S3 { bucket } => Some(Arc::new(
                S3StorageProvider::new_with_prefix(bucket, prefix, &s3_storage_options_from_env())
                    .expect("real S3 provider"),
            )),
            Self::Azure { container } => Some(Arc::new(
                AzureStorageProvider::new_with_prefix(
                    container,
                    prefix,
                    &azure_storage_options_from_env(),
                )
                .expect("real Azure provider"),
            )),
            Self::Gcs { bucket } => Some(Arc::new(
                GcsStorageProvider::new_with_prefix(
                    bucket,
                    prefix,
                    &gcs_storage_options_from_env(),
                )
                .expect("real GCS provider"),
            )),
            Self::Local { root } => {
                let dir = if prefix.is_empty() {
                    root.clone()
                } else {
                    format!("{root}/{prefix}")
                };
                std::fs::create_dir_all(&dir).expect("create local store dir");
                Some(Arc::new(
                    LocalFsStorageProvider::new(dir).expect("local fs provider"),
                ))
            }
        }
    }

    /// True for the default `INFINO_BENCH_STORE=rustfs` path: a local daemon
    /// with ephemeral per-run buckets, not a fixed production prefix.
    fn uses_local_rustfs_bench_session(&self) -> bool {
        matches!(self, Self::RustFs)
    }
}

/// Pre-flight for the supertable bench: it needs RustFS, real S3, Azure, or GCS for
/// the multi-commit OCC.
pub fn supertable_backend_check() -> Result<(), String> {
    Backend::from_env().map(|_| ())
}

fn unique_bench_prefix(root: &str) -> String {
    let unique = format!(
        "{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0)
    );
    format!("{}/{}", root.trim_matches('/'), unique)
}

/// Print a bench setup error and exit with status 2 (misconfiguration).
fn bench_setup_fatal(err: impl std::fmt::Display) -> ! {
    eprintln!("{err}");
    std::process::exit(2);
}

fn backend_from_env_or_exit() -> Backend {
    Backend::from_env().unwrap_or_else(|e| bench_setup_fatal(e))
}

/// Build the fixture for a real backend (S3, Azure, or GCS): a unique prefix, a
/// prefix-scoped provider, and — unless `INFINO_BENCH_KEEP_TABLE` — a cleanup
/// over that prefix on the bucket/container root.
fn remote_fixture(backend: Backend, prefix_default: &str) -> StorageFixture {
    let label = backend.label();
    let prefix = unique_bench_prefix(&backend.prefix_root(prefix_default));
    let storage = backend.provider(&prefix).expect("remote provider");
    eprintln!("[tiers] {label} prefix={prefix}");
    let cleanup = if keep_table() {
        eprintln!(
            "[tiers] keeping {label} prefix={prefix} (INFINO_BENCH_KEEP_TABLE; cleanup skipped)"
        );
        None
    } else {
        Some(PrefixCleanup {
            root: backend.provider("").expect("remote root provider"),
            prefix,
            label,
        })
    };
    StorageFixture {
        storage,
        storage_label: label,
        remote: true,
        cleanup,
        _keepalive: StorageKeepalive::Remote,
    }
}

async fn backing_store(prefix_default: &str) -> StorageFixture {
    let backend = backend_from_env_or_exit();
    match backend {
        Backend::RustFs => rustfs_fixture(prefix_default, false).await,
        backend => remote_fixture(backend, prefix_default),
    }
}

async fn rustfs_fixture(prefix_default: &str, supertable_shaped: bool) -> StorageFixture {
    let prefix = if supertable_shaped {
        unique_bench_prefix(&Backend::RustFs.prefix_root(prefix_default))
    } else {
        String::new()
    };
    if supertable_shaped {
        eprintln!("[tiers] rustfs prefix={prefix}");
    }
    let lease = tokio::task::spawn_blocking(move || {
        rustfs_server::session().and_then(|session| session.open_unique_bucket(&prefix))
    })
    .await
    .unwrap_or_else(|e| bench_setup_fatal(format!("rustfs spawn_blocking join failed: {e}")))
    .unwrap_or_else(|e| bench_setup_fatal(e));

    StorageFixture {
        storage: Arc::clone(&lease.storage),
        storage_label: "rustfs",
        remote: false,
        cleanup: None,
        _keepalive: StorageKeepalive::RustFs { _bucket: lease },
    }
}

/// Error string when `INFINO_BENCH_STORE` selects a removed backend.
pub const SUPERTABLE_REQUIRES_REAL_OBJECT_STORE: &str = "\
the supertable object-store bench requires RustFS, real S3, Azure, or GCS. Set \
INFINO_BENCH_STORE=rustfs (default), =s3 (+ INFINO_REAL_S3_BUCKET + AWS creds), \
=azure (+ INFINO_REAL_AZURE_CONTAINER + AZURE_STORAGE_ACCOUNT_NAME/_KEY), or =gcs (+ \
INFINO_REAL_GCS_BUCKET + GOOGLE_APPLICATION_CREDENTIALS).";

/// Supertable-shaped backing store (multi-superfile, multi-commit benches).
///
/// **RustFS, S3, Azure, or GCS** — the supertable build commits many times, so its
/// OCC pointer update rides on the conditional `If-Match` PUT. The returned
/// fixture carries a [`PrefixCleanup`] on real backends so the caller can
/// delete the unique prefix when the run finishes. RustFS uses a fresh bucket
/// per run that is deleted when the lease drops.
pub async fn supertable_storage_fixture() -> StorageFixture {
    match backend_from_env_or_exit() {
        Backend::RustFs => rustfs_fixture("infino-supertable-bench", true).await,
        backend => remote_fixture(backend, "infino-supertable-bench"),
    }
}

/// Panic text when `dataset prepare` / `dataset bench` is run with the local
/// RustFS bench session (ephemeral per-process data dir).
const DATASET_REQUIRES_PRODUCTION_STORE: &str = "\
Prepared datasets require a production object store. The default local RustFS \
bench session uses an ephemeral per-process data directory and cannot retain \
data across separate cargo bench invocations. Configure a production backend \
via INFINO_BENCH_STORE (remote S3, Azure Blob, GCS, or a production RustFS \
endpoint).";

/// Storage for a prepared dataset at a fixed prefix — no unique suffix, no
/// cleanup, so the data persists across runs. `subdir` namespaces the modality
/// under the base prefix from `INFINO_BENCH_DATASET_PREFIX`. Production object
/// store only (not the local RustFS bench session).
pub async fn dataset_storage_fixture(subdir: &str) -> StorageFixture {
    let backend = backend_from_env_or_exit();
    if backend.uses_local_rustfs_bench_session() {
        bench_setup_fatal(DATASET_REQUIRES_PRODUCTION_STORE);
    }
    let base = crate::dataset::dataset_prefix()
        .expect("dataset_storage_fixture requires INFINO_BENCH_DATASET_PREFIX");
    let prefix = format!("{}/{subdir}", base.trim_matches('/'));
    let label = backend.label();
    let storage = backend.provider(&prefix).expect("dataset provider");
    eprintln!("[tiers] dataset {label} prefix={prefix}");
    StorageFixture {
        storage,
        storage_label: label,
        remote: true,
        cleanup: None,
        _keepalive: StorageKeepalive::Remote,
    }
}

/// Full object-store prefix of an already-built supertable to open directly
/// for the read phases. Set to a retained `INFINO_BENCH_KEEP_TABLE` prefix
/// on a **production object store** (remote S3, Azure Blob, or a production
/// RustFS endpoint — not the default local RustFS bench session).
const EXISTING_SUPERTABLE_PREFIX_ENV: &str = "INFINO_BENCH_EXISTING_PREFIX";

/// Panic text when `INFINO_BENCH_EXISTING_PREFIX` is set with the local RustFS
/// bench session (ephemeral per-run buckets).
const EXISTING_PREFIX_REQUIRES_PRODUCTION_STORE: &str = "\
INFINO_BENCH_EXISTING_PREFIX reopens a retained supertable on a production \
object store only. The default local RustFS bench session uses ephemeral \
per-run buckets and cannot address a fixed prefix. Configure a production \
backend via INFINO_BENCH_STORE (remote S3, Azure Blob, or a production RustFS \
endpoint) or unset INFINO_BENCH_EXISTING_PREFIX.";

/// The configured existing-supertable prefix, if any (non-empty).
fn existing_supertable_prefix() -> Option<String> {
    std::env::var(EXISTING_SUPERTABLE_PREFIX_ENV)
        .ok()
        .filter(|s| !s.is_empty())
}

/// Storage scoped to an already-built supertable at the absolute prefix in
/// `INFINO_BENCH_EXISTING_PREFIX`. `None` when the env is unset. No unique
/// suffix and no cleanup — the data persists across runs. Production object
/// store only (not the local RustFS bench session).
pub(crate) async fn existing_supertable_storage_fixture() -> Option<StorageFixture> {
    let prefix = existing_supertable_prefix()?;
    let backend = backend_from_env_or_exit();
    if backend.uses_local_rustfs_bench_session() {
        bench_setup_fatal(EXISTING_PREFIX_REQUIRES_PRODUCTION_STORE);
    }
    let label = backend.label();
    let storage = backend
        .provider(&prefix)
        .unwrap_or_else(|| bench_setup_fatal(format!("existing-prefix provider for {label}")));
    eprintln!("[tiers] existing supertable {label} prefix={prefix} (read-only, no cleanup)");
    Some(StorageFixture {
        storage,
        storage_label: label,
        remote: true,
        cleanup: None,
        _keepalive: StorageKeepalive::Remote,
    })
}

/// Upload one superfile blob for superfile-shaped warm/cold benches (1M).
pub async fn commit_superfile(bytes: &Bytes) -> SuperfileCommitted {
    let fixture = backing_store(SUPERFILE_BENCH_PREFIX).await;
    let uri = SuperfileUri::new_v4();
    let path = uri.storage_path();
    fixture
        .storage
        .put_atomic(&path, bytes.clone())
        .await
        .expect("upload superfile");
    eprintln!(
        "[tiers] superfile committed: {} path={path} ({} MiB)",
        fixture.storage_label,
        bytes.len() / MIB_BYTES as usize
    );
    SuperfileCommitted {
        storage: fixture.storage,
        uri,
        object_path: path.clone(),
        object_size: bytes.len() as u64,
        storage_label: fixture.storage_label,
        // Delete the uploaded object on a real backend, unless asked to keep it.
        cleanup_path: (fixture.remote && !keep_table()).then_some(path),
        _keepalive: fixture._keepalive,
    }
}

/// Backing object store for superfile-shaped warm/cold benches (1M).
///
/// Unlike [`supertable_storage_fixture`], this allows the default RustFS
/// backend because superfile-shaped benches do not rely on multi-commit OCC.
pub async fn superfile_storage_fixture() -> StorageFixture {
    backing_store(SUPERFILE_BENCH_PREFIX).await
}

/// Concurrent background-fill permits for the bench disk cache — the
/// engine's default (`DiskCacheConfig::prefetch_concurrency`). Cache
/// tuning is engine configuration, not a bench env knob.
fn bench_prefetch_concurrency() -> usize {
    DiskCacheConfig::default().prefetch_concurrency
}

/// GiB value from `name`, falling back to `default_gib` when unset,
/// unparsable, or zero.
fn env_gib(name: &str, default_gib: u64) -> u64 {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .filter(|&v| v > 0)
        .unwrap_or(default_gib)
}

/// Fresh disk cache for ingest producers (8 GiB budget;
/// `INFINO_SUPERTABLE_INGEST_CACHE_GIB` overrides).
///
/// Ingest attaches this cache only to keep superfile bytes out of the
/// unbounded in-memory tier; commit-time cache prepopulation is disabled,
/// so this budget is not meant to hold the searchable working set.
pub fn fresh_disk_cache(storage: Arc<dyn StorageProvider>) -> (TempDir, Arc<DiskCacheStore>) {
    fresh_disk_cache_with_mode(
        storage,
        env_gib(
            "INFINO_SUPERTABLE_INGEST_CACHE_GIB",
            DEFAULT_INGEST_CACHE_GIB,
        ) * GIB_BYTES,
        ColdFetchMode::LazyForegroundWithBackgroundFill,
    )
}

/// Fresh disk cache for supertable search consumers.
///
/// Budget selection (first match wins):
/// 1. `INFINO_SUPERTABLE_SEARCH_CACHE_GIB` (explicit experiment pin).
/// 2. `index_size_bytes + 10%` when the caller knows the total index
///    size from the manifest — ensures the warm bench is truly warm.
/// 3. 8 GiB fallback.
pub fn fresh_supertable_search_cache(
    storage: Arc<dyn StorageProvider>,
    index_size_bytes: Option<u64>,
) -> (TempDir, Arc<DiskCacheStore>) {
    use std::sync::Once;
    static LOG_ONCE: Once = Once::new();

    let env_pin = std::env::var("INFINO_SUPERTABLE_SEARCH_CACHE_GIB")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .filter(|&v| v > 0);
    let budget_bytes = if let Some(gib) = env_pin {
        LOG_ONCE.call_once(|| {
            eprintln!("[tiers] search cache budget = {gib} GiB (env pin)");
        });
        gib * GIB_BYTES
    } else if let Some(idx) = index_size_bytes.filter(|&s| s > 0) {
        let b = idx + idx / INDEX_CACHE_HEADROOM_DIVISOR;
        LOG_ONCE.call_once(|| {
            eprintln!(
                "[tiers] search cache budget = {:.2} GiB (auto-sized from {:.2} GiB index + 10% headroom)",
                b as f64 / GIB_BYTES as f64,
                idx as f64 / GIB_BYTES as f64,
            );
        });
        b
    } else {
        LOG_ONCE.call_once(|| {
            eprintln!("[tiers] search cache budget = {DEFAULT_INGEST_CACHE_GIB} GiB (default)");
        });
        DEFAULT_INGEST_CACHE_GIB * GIB_BYTES
    };
    fresh_disk_cache_with_mode(
        storage,
        budget_bytes,
        ColdFetchMode::LazyForegroundWithBackgroundFill,
    )
}

/// Fresh disk cache for single-superfile tier benches (4 GiB budget).
pub fn fresh_superfile_cache(storage: Arc<dyn StorageProvider>) -> (TempDir, Arc<DiskCacheStore>) {
    fresh_disk_cache_with_mode(
        storage,
        SUPERFILE_CACHE_GIB * GIB_BYTES,
        ColdFetchMode::LazyForegroundWithBackgroundFill,
    )
}

/// Size-only hint for a bench-uploaded superfile (no manifest subsection map).
///
/// Production supertable reads carry full offsets in the manifest; standalone
/// superfile cold opens only know the committed byte length. Seeding
/// `total_size` makes the disk cache prefetch the parquet footer with bounded
/// `get_range` calls instead of a sizeless `storage.tail()` suffix fetch.
/// Azure rejects suffix ranges; commit `5901707` fixed `AzureStorageProvider::tail`,
/// but the size-hint path matches the supertable production shape and avoids
/// the suffix round-trip entirely on S3 too.
pub fn superfile_cold_size_hint(known_size: u64) -> SubsectionOffsets {
    SubsectionOffsets {
        total_size: known_size,
        vec: None,
        fts: None,
        vec_open_ranges: vec![],
        fts_open_ranges: vec![],
        open_blob: vec![],
    }
}

/// Open one superfile through a fresh disk cache using a known object size.
pub fn open_superfile_cold_reader(
    storage: Arc<dyn StorageProvider>,
    uri: &SuperfileUri,
    known_size: u64,
) -> (RetryingTempDir, Arc<SuperfileReader>) {
    let (cache_dir, cache) = fresh_superfile_cache(storage);
    let offsets = superfile_cold_size_hint(known_size);
    let reader = block_on(async move {
        cache
            .open_for_query(
                uri,
                &uri.storage_path(),
                Some(&offsets),
                None,
                ReadIntent::Warm,
            )
            .await
            .expect("cold reader")
    });
    // The open above starts background section fills; hand callers a
    // removal that survives writes landing after the reader drops.
    (cache_dir.into(), reader)
}

fn fresh_disk_cache_with_mode(
    storage: Arc<dyn StorageProvider>,
    disk_budget_bytes: u64,
    cold_fetch_mode: ColdFetchMode,
) -> (TempDir, Arc<DiskCacheStore>) {
    let dir = TempDir::new().expect("disk cache tempdir");
    let cfg = DiskCacheConfig {
        cache_root: dir.path().to_path_buf(),
        disk_budget_bytes,
        cold_fetch_mode,
        cold_fetch_streams: BENCH_COLD_FETCH_STREAMS,
        cold_fetch_chunk_bytes: BENCH_COLD_FETCH_CHUNK_BYTES,
        prefetch_concurrency: bench_prefetch_concurrency(),
        mmap_cold_threshold_secs: MMAP_TIMER_DISABLED_SECS,
        mmap_sweep_interval_secs: MMAP_TIMER_DISABLED_SECS,
        promotion_defer_timeout: BENCH_PROMOTION_DEFER_TIMEOUT,
        eviction: Box::new(LruPolicy::new()),
        crc_verification: CrcVerification::Never,
        fill_memory_budget: None,
    };
    let cache = DiskCacheStore::new_unpinned(storage, cfg).expect("DiskCacheStore");
    (dir, cache)
}

/// Opt-in for the read-only-consumer summary-centroid memory mode
/// (`SupertableOptions::summary_centroids_from_superfiles`): hydration
/// derives the 1-bit admit slab and drops summary fp32 fine centroids;
/// the exact admit rescore reads superfile centroid regions through the
/// disk cache. Bench-harness A/B switch; the engine default stays off.
const SUMMARY_CENTROIDS_FROM_SUPERFILES_ENV: &str =
    "INFINO_BENCH_SUMMARY_CENTROIDS_FROM_SUPERFILES";

pub fn consumer_options(
    base: SupertableOptions,
    storage: Arc<dyn StorageProvider>,
    cache: Arc<DiskCacheStore>,
) -> SupertableOptions {
    consumer_options_with_knob(base, storage, cache, true)
}

/// [`consumer_options`] with the consumer-memory-mode env knob gateable.
/// Handles that drive lifecycle mutations (drain / optimize / delta
/// commits) must pass `allow_summary_knob = false`: the mode is a
/// read-only-consumer contract — a writer republishing manifests from
/// stripped summaries panics on the engine's encode guard.
pub fn consumer_options_with_knob(
    base: SupertableOptions,
    storage: Arc<dyn StorageProvider>,
    cache: Arc<DiskCacheStore>,
    allow_summary_knob: bool,
) -> SupertableOptions {
    // Search benches query a static, already-ingested supertable with no
    // concurrent writers. Snapshot consistency keeps the read path free of
    // pointer-GET refreshes so the measured latency is pure query cost; the
    // one-time cold-open manifest read is timed separately.
    let knob_env = std::env::var(SUMMARY_CENTROIDS_FROM_SUPERFILES_ENV)
        .ok()
        .as_deref()
        == Some("1");
    if knob_env && !allow_summary_knob {
        eprintln!(
            "[tiers] {SUMMARY_CENTROIDS_FROM_SUPERFILES_ENV} suppressed on this handle: \
             it drives lifecycle mutations (writer contract needs resident fp32)"
        );
    }
    base.with_storage(storage)
        .with_disk_cache(cache)
        .with_read_consistency(infino::supertable::options::Consistency::Snapshot)
        .with_summary_centroids_from_superfiles(knob_env && allow_summary_knob)
}

pub fn open_consumer(opts: SupertableOptions) -> Supertable {
    Supertable::open(opts).expect("Supertable::open from object store")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_defaults_to_rustfs() {
        assert_eq!(
            Backend::parse("rustfs", None, None, None),
            Ok(Backend::RustFs)
        );
    }

    #[test]
    fn parse_rejects_removed_s3s_fs() {
        assert!(Backend::parse("s3s_fs", None, None, None).is_err());
    }

    #[test]
    fn parse_s3_needs_bucket() {
        assert_eq!(
            Backend::parse("s3", Some("bkt".into()), None, None),
            Ok(Backend::S3 {
                bucket: "bkt".into()
            })
        );
        assert!(Backend::parse("s3", None, None, None).is_err());
    }

    #[test]
    fn parse_azure_needs_container() {
        assert_eq!(
            Backend::parse("azure", None, Some("c".into()), None),
            Ok(Backend::Azure {
                container: "c".into()
            })
        );
        assert!(Backend::parse("azure", None, None, None).is_err());
    }

    #[test]
    fn parse_gcs_needs_bucket() {
        assert_eq!(
            Backend::parse("gcs", None, None, Some("bkt".into())),
            Ok(Backend::Gcs {
                bucket: "bkt".into()
            })
        );
        assert!(Backend::parse("gcs", None, None, None).is_err());
    }

    #[test]
    fn parse_does_not_infer_from_creds() {
        assert_eq!(
            Backend::parse("rustfs", Some("bkt".into()), Some("c".into()), None),
            Ok(Backend::RustFs)
        );
    }

    #[test]
    fn parse_rejects_unknown_store() {
        assert!(Backend::parse("r2", None, None, None).is_err());
    }

    #[test]
    fn labels_match_backend() {
        assert_eq!(Backend::RustFs.label(), "rustfs");
        assert_eq!(Backend::S3 { bucket: "b".into() }.label(), "s3");
        assert_eq!(
            Backend::Azure {
                container: "c".into()
            }
            .label(),
            "azure"
        );
        assert_eq!(Backend::Gcs { bucket: "b".into() }.label(), "gcs");
    }
}
