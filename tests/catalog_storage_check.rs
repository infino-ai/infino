// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! `Connection::check_storage` against a real S3-compatible store.
//!
//! Runs over the local RustFS daemon (skipped when it is unavailable; set
//! `INFINO_TEST_DISABLE_RUSTFS=1` to skip on purpose). Each case connects to
//! a bucket URI and checks which `StorageCheckError` the probe reports.

#![deny(clippy::unwrap_used)]

use std::sync::Arc;

use infino::{ConnectOptions, StorageAccess, StorageCheckError, connect_with};
use infino_bench_utils::rustfs_server::{self, RustFsSession, RustFsTestFixture};

/// Prefix the probe writes under; a leftover here means the probe did not
/// clean up after itself.
const PROBE_PREFIX: &str = "_infino_probe";
/// A bucket name no test creates.
const MISSING_BUCKET: &str = "infino-check-storage-missing-bucket";
/// A secret key the daemon does not know.
const WRONG_SECRET: &str = "not-the-secret-key";

/// Connection options pointing at the RustFS daemon with the given secret.
fn options(session: &RustFsSession, secret_key: &str) -> ConnectOptions {
    ConnectOptions::new()
        .with_storage_option("region", "us-east-1")
        .with_storage_option("endpoint", session.endpoint())
        .with_storage_option("access_key_id", session.access_key())
        .with_storage_option("secret_access_key", secret_key)
        // The daemon's CA is per-session and not reachable through the
        // `storage_options` surface; this is a loopback test daemon.
        .with_storage_option("allow_invalid_certificates", "true")
}

/// The daemon session and a fresh bucket, or `None` when RustFS is not
/// available on this host. Opened on a blocking thread: the helpers block,
/// and a blocking drop inside an async test panics.
async fn fixture(test: &str) -> Option<(Arc<RustFsSession>, RustFsTestFixture)> {
    if !rustfs_server::begin_rustfs_test(test) {
        return None;
    }
    let opened = tokio::task::spawn_blocking(|| {
        let session = rustfs_server::session().expect("RustFS session");
        let fixture = rustfs_server::open_test_fixture("check").expect("RustFS test bucket");
        (session, fixture)
    })
    .await
    .expect("join fixture task");
    Some(opened)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn healthy_bucket_passes_and_leaves_no_probe() {
    let Some((session, fixture)) = fixture("check_storage_healthy").await else {
        return;
    };
    let conn = connect_with(
        format!("s3://{}", fixture.bucket),
        options(&session, session.secret_key()),
    )
    .expect("connect");

    conn.check_storage().expect("healthy bucket");

    let left = fixture
        .storage
        .list_with_prefix(PROBE_PREFIX)
        .await
        .expect("list probe prefix");
    assert!(left.is_empty(), "probe left behind: {left:?}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn missing_bucket_is_reported_as_missing() {
    let Some((session, _fixture)) = fixture("check_storage_missing_bucket").await else {
        return;
    };
    let conn = connect_with(
        format!("s3://{MISSING_BUCKET}"),
        options(&session, session.secret_key()),
    )
    .expect("connect");

    match conn.check_storage() {
        Err(StorageCheckError::BucketMissing { .. }) => {}
        other => panic!("expected BucketMissing, got {other:?}"),
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn refused_credentials_are_a_read_permission_error() {
    let Some((session, fixture)) = fixture("check_storage_bad_secret").await else {
        return;
    };
    let conn = connect_with(
        format!("s3://{}", fixture.bucket),
        options(&session, WRONG_SECRET),
    )
    .expect("connect");

    match conn.check_storage() {
        Err(StorageCheckError::PermissionDenied { access, .. }) => {
            assert_eq!(access, StorageAccess::Read)
        }
        other => panic!("expected read PermissionDenied, got {other:?}"),
    }
}
