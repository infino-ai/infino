// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! Recovery-sweep white-box tests.
//!
//! These drive `Supertable::open` against a pre-seeded
//! `wal/mutations/` prefix and assert on WAL state documents and
//! lease ownership directly — internal state that is not part of the
//! public API — so they live in-crate rather than under `tests/`.

use std::{collections::HashSet, path::Path, sync::Arc, thread};

use chrono::Utc;
use datafusion::prelude::{col, lit};
use tempfile::TempDir;

use crate::{
    error::InfinoError,
    storage::{LocalFsStorageProvider, StorageProvider},
    superfile::fts::reader::{Bm25SearchOptions, BoolMode},
    supertable::{
        Supertable, SupertableOptions,
        idempotency::IdempotencyToken,
        mutations::MutationStats,
        query::exec::common::test_support::sql_row_count,
        reader_cache::{ColdFetchMode, DiskCacheConfig, DiskCacheStore},
        wal::{
            WalStore,
            state_doc::{
                Lease, OpKind, RowId, SCHEMA_VERSION, SupertableHandleId, TombstoneEntry,
                TombstoneOutcome, WalId, WalState, WalStateDoc, WalToken,
            },
        },
    },
    test_helpers::{
        build_title_batch, default_supertable_options,
        fault_storage::{FaultKind, FaultOp, FaultStorage},
    },
};

/// Suffix of the per-superfile tombstone sidecars a mutation CAS-writes: faulting it fails a
/// mutation's tombstone phase and nothing before it.
const TOMBSTONES_SUFFIX: &str = ".tombstones";
/// Sidecar faults to arm: above the tombstone phase's own retry budget, so it gives up.
const SIDECAR_FAULTS: usize = 64;
/// Titles the crashed-update fixture appends; it then updates the first.
const SEEDED_TITLES: [&str; 2] = ["alpha", "beta"];
/// Every row of the table, as a read that finds each row once counts them.
const ALL_ROWS: &str = "SELECT title FROM supertable";
/// The scope two writers hand over in the fence tests, the epochs of the
/// replaced writer and the one that took over, and the `seq`s their writes
/// carry: a plan, a barrier, and a later write of the same writer.
const HANDOVER_SCOPE: &str = "shard-0";
const OLD_EPOCH: u32 = 1;
const NEW_EPOCH: u32 = 2;
const PLAN_SEQ: u32 = 7;
const BARRIER_SEQ: u32 = 0;
const LATER_SEQ: u32 = 8;
/// The lease owner a killed writer leaves on its plan, and how far ahead its
/// lease still runs: past the end of the test, as a lease a node held when it
/// was killed a few seconds ago.
const DEAD_OWNER: i128 = 0xDEAD_0001;
const LIVE_LEASE_SECS: i64 = 120;
/// Prefix of the superfile objects an update's append phase writes: faulting
/// its puts stops the update before it publishes anything.
const DATA_PREFIX: &str = "data/";
/// The title a replaced writer's unpublished update would have written.
const STALE_TITLE: &str = "stale";
/// WAL ids of the seeded plans.
const STALE_WAL_ID: i128 = 0x5EED_0001;
const LIVE_WAL_ID: i128 = 0x5EED_0002;
const OWN_WAL_ID: i128 = 0x5EED_0003;
/// Rows the stale-plan test appends.
const HANDOVER_TITLES: [&str; 3] = ["alpha", "beta", "gamma"];
/// The key token the retry tests send one update under twice, and the
/// title that update writes.
const UPDATE_KEY: &str = "update-alpha";
const UPDATED_TITLE: &str = "delta";

fn make_disk_cache(storage: Arc<dyn StorageProvider>, cache_root: &Path) -> Arc<DiskCacheStore> {
    let cfg = DiskCacheConfig {
        cache_root: cache_root.to_path_buf(),
        disk_budget_bytes: 1 << 30,
        cold_fetch_mode: ColdFetchMode::HybridWithPrefetch,
        cold_fetch_streams: 4,
        cold_fetch_chunk_bytes: 1 << 20,
        prefetch_concurrency: 8,
        mmap_cold_threshold_secs: 0,
        mmap_sweep_interval_secs: 0,
        // Everything below here at its default: these tests pin the
        // cold-fetch and sweep knobs and care about nothing else.
        ..DiskCacheConfig::default()
    };
    let pinned: Arc<dyn Fn() -> HashSet<_> + Send + Sync> = Arc::new(HashSet::new);
    DiskCacheStore::new(storage, cfg, pinned).expect("cache")
}

pub(crate) fn seed_intent_delete_wal(target_id: i128, wal_id_v: i128) -> WalStateDoc {
    WalStateDoc {
        wal_id: WalId(wal_id_v),
        schema_version: SCHEMA_VERSION,
        op_kind: OpKind::Delete,
        state: WalState::Intent,
        created_at: Utc::now(),
        lease: None,
        predicate_repr: "recovery test".into(),
        target_ids: vec![RowId(target_id)],
        new_row_count: None,
        new_row_content_hash: None,
        preallocated_superfile_id: None,
        minted_id_spans: Vec::new(),
        tombstone_progress: vec![TombstoneEntry {
            target_id: RowId(target_id),
            outcome: TombstoneOutcome::Pending,
            tombstoned_in_superfile: None,
        }],
        schema_id: None,
        idempotency_token: None,
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn open_time_sweep_drives_pre_seeded_intent_walls_to_complete() {
    let dir = TempDir::new().expect("tempdir");
    let storage: Arc<dyn StorageProvider> =
        Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));

    // 1. Phase one: create a supertable, commit a superfile, drop
    //    it. The pointer + superfile bytes are durable now.
    {
        let st =
            Supertable::create(default_supertable_options().with_storage(Arc::clone(&storage)))
                .expect("create");
        let mut w = st.writer().expect("writer");
        w.append(&build_title_batch(&["alpha", "beta", "gamma"]))
            .expect("append");
        w.commit().expect("commit");
        drop(w);
        drop(st);
    }

    // 2. Phase two: pre-seed an Intent DELETE WAL targeting the
    //    first row's `_id`. The sweep should pick it up and
    //    advance it to Complete.
    let ws = WalStore::new(Arc::clone(&storage));
    let target_id;
    {
        let st = Supertable::open(default_supertable_options().with_storage(Arc::clone(&storage)))
            .expect("open");
        let manifest = st.reader().expect("reader").manifest().clone();
        target_id = manifest
            .get_all_superfiles()
            .first()
            .expect("superfile present")
            .id_min;
    }
    let wal = seed_intent_delete_wal(target_id, 0x1234_5678);
    ws.create(&wal).await.expect("seed wal");

    // 3. Re-open the supertable with a disk cache attached so
    //    follow-up reader queries can fault the superfile bytes
    //    in. The open-time sweep should drive the seeded WAL to
    //    Complete.
    let cache_dir = TempDir::new().expect("cache_dir");
    let disk_cache = make_disk_cache(Arc::clone(&storage), cache_dir.path());
    let st = Supertable::open(
        default_supertable_options()
            .with_storage(Arc::clone(&storage))
            .with_disk_cache(disk_cache),
    )
    .expect("re-open");
    let (post, _etag) = ws.read(wal.wal_id).await.expect("read after sweep");
    assert_eq!(post.state, WalState::Complete);
    assert_eq!(
        post.tombstone_progress[0].outcome,
        TombstoneOutcome::Tombstoned
    );
    // The tombstone bit is in the sidecar; a follow-up FTS query
    // against the same handle excludes the row.
    let hits = st
        .reader()
        .expect("reader")
        .bm25_hits(
            "title",
            "alpha",
            10,
            Bm25SearchOptions::new().with_mode(BoolMode::Or),
        )
        .expect("fts");
    // The "alpha" row is local doc_id 0 — verify it's filtered.
    for hit in &hits {
        assert_ne!(hit.local_doc_id, 0);
    }
}

#[test]
fn create_with_existing_pointer_delegates_to_open() {
    // The point of `Supertable::create`'s create-or-open
    // shape: when storage already carries a committed pointer,
    // `create` MUST behave like `open` rather than silently
    // shadowing existing data with an empty manifest.
    let dir = TempDir::new().expect("tempdir");
    let storage: Arc<dyn StorageProvider> =
        Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));

    // Phase 1: write some rows + drop the supertable so the
    // pointer file is durable on storage.
    {
        let st =
            Supertable::create(default_supertable_options().with_storage(Arc::clone(&storage)))
                .expect("create");
        let mut w = st.writer().expect("writer");
        w.append(&build_title_batch(&["one", "two", "three"]))
            .expect("append");
        w.commit().expect("commit");
        drop(w);
        drop(st);
    }

    // Phase 2: call `create` again against the same storage.
    // The pointer file is present, so `create` should
    // delegate to `open`'s load path and surface the committed
    // manifest — three rows visible.
    let cache_dir = TempDir::new().expect("cache");
    let disk_cache = make_disk_cache(Arc::clone(&storage), cache_dir.path());
    let st = Supertable::create(
        default_supertable_options()
            .with_storage(Arc::clone(&storage))
            .with_disk_cache(disk_cache),
    )
    .expect("create with existing pointer");
    let manifest = st.reader().expect("reader").manifest().clone();
    assert!(
        !manifest.get_all_superfiles().is_empty(),
        "create against existing pointer must load the committed manifest"
    );
    let batches = st
        .reader()
        .expect("reader")
        .query_sql("SELECT COUNT(*) AS n FROM supertable")
        .expect("sql");
    let total = batches[0]
        .column(0)
        .as_any()
        .downcast_ref::<arrow_array::Int64Array>()
        .expect("count column")
        .value(0);
    assert_eq!(total, 3, "create-or-open must surface 3 committed rows");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn sweep_preempts_expired_lease_and_completes_wal() {
    // Simulates "process A died mid-pipeline holding the lease".
    // We seed an Intent DELETE WAL with a `lease` that's already
    // expired in wall-clock terms; a fresh `Supertable::open` in
    // this process sees the expired lease, preempts via the
    // recovery sweep, drives the WAL to Complete, and the
    // tombstone-phase outcome matches a no-crash run.
    let dir = TempDir::new().expect("tempdir");
    let storage: Arc<dyn StorageProvider> =
        Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));

    // Phase 1: commit a superfile so the DELETE WAL has a
    // target to resolve.
    {
        let st =
            Supertable::create(default_supertable_options().with_storage(Arc::clone(&storage)))
                .expect("create");
        let mut w = st.writer().expect("writer");
        w.append(&build_title_batch(&["foo", "bar"]))
            .expect("append");
        w.commit().expect("commit");
        drop(w);
        drop(st);
    }

    // Phase 2: stamp the WAL state doc with an expired lease.
    let ws = WalStore::new(Arc::clone(&storage));
    let target_id;
    {
        let st = Supertable::open(default_supertable_options().with_storage(Arc::clone(&storage)))
            .expect("open for manifest");
        let manifest = st.reader().expect("reader").manifest().clone();
        target_id = manifest
            .get_all_superfiles()
            .first()
            .expect("superfile")
            .id_min;
        drop(st);
    }
    let now = Utc::now();
    let mut wal = seed_intent_delete_wal(target_id, 0xCAFE_BABE);
    wal.lease = Some(Lease {
        // "Process A": some random owner id that's no longer
        // alive.
        owner: SupertableHandleId(0xDEAD_BEEF),
        acquired_at: now - chrono::Duration::seconds(600),
        expires_at: now - chrono::Duration::seconds(60),
    });
    ws.create(&wal).await.expect("seed");

    // Phase 3: open this process's supertable. The sweep
    // preempts the expired lease and drives the WAL to
    // Complete.
    let cache_dir = TempDir::new().expect("cache");
    let disk_cache = make_disk_cache(Arc::clone(&storage), cache_dir.path());
    let st = Supertable::open(
        default_supertable_options()
            .with_storage(Arc::clone(&storage))
            .with_disk_cache(disk_cache),
    )
    .expect("open after expired lease");

    // The WAL is now Complete; the new lease owner is the
    // current handle's id.
    let (post, _etag) = ws.read(wal.wal_id).await.expect("read");
    assert_eq!(post.state, WalState::Complete);
    assert_eq!(
        post.tombstone_progress[0].outcome,
        TombstoneOutcome::Tombstoned
    );
    let post_lease = post.lease.expect("lease set");
    assert_eq!(
        post_lease.owner,
        st.handle_id(),
        "this handle should own the lease after preemption"
    );
    // FTS query no longer returns the tombstoned row.
    let hits = st
        .reader()
        .expect("reader")
        .bm25_hits(
            "title",
            "foo",
            10,
            Bm25SearchOptions::new().with_mode(BoolMode::Or),
        )
        .expect("fts");
    for hit in &hits {
        assert_ne!(hit.local_doc_id, 0);
    }
}

/// An update that crashed after appending its new row, before tombstoning the old one, is
/// finished by an open without statistics, so a plain count right after it sees one version of
/// the row, not both.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_open_without_statistics_finishes_a_crashed_update() {
    let dir = TempDir::new().expect("tempdir");
    let local: Arc<dyn StorageProvider> =
        Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
    let faults = FaultStorage::wrap(local);
    let storage: Arc<dyn StorageProvider> = Arc::<FaultStorage>::clone(&faults);
    {
        let st =
            Supertable::create(default_supertable_options().with_storage(Arc::clone(&storage)))
                .expect("create");
        let mut writer = st.writer().expect("writer");
        writer
            .append(&build_title_batch(&SEEDED_TITLES))
            .expect("append");
        writer.commit().expect("commit appends");
        writer
            .update(
                col("title").eq(lit(SEEDED_TITLES[0])),
                build_title_batch(&["gamma"]),
            )
            .expect("buffer update");
        faults.fail_with(
            FaultKind::Precondition,
            FaultOp::PutIfMatch,
            TOMBSTONES_SUFFIX,
            SIDECAR_FAULTS,
        );
        writer
            .commit()
            .expect_err("a tombstone that never lands fails the update after its append");
        faults.clear();
        assert_eq!(
            sql_row_count(&st, ALL_ROWS),
            SEEDED_TITLES.len() + 1,
            "the crashed update shows both versions"
        );
    }

    let st = Supertable::open(
        default_supertable_options()
            .with_storage(Arc::clone(&storage))
            .without_statistics(),
    )
    .expect("open");
    assert_eq!(
        sql_row_count(&st, ALL_ROWS),
        SEEDED_TITLES.len(),
        "one version of the updated row"
    );
    let ws = WalStore::new(storage);
    let wal_ids = ws.list_wal_ids().await.expect("list");
    assert_eq!(wal_ids.len(), 1);
    let (doc, _) = ws.read(wal_ids[0]).await.expect("read wal");
    assert_eq!(doc.state, WalState::Complete);
}

/// A delete plan whose fence epoch the table has passed belongs to a writer
/// another one took the scope over from: the sweep drops it without
/// applying it. A plan of the writer that took over is finished as before.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_sweep_drops_a_plan_of_a_replaced_writer() {
    let dir = TempDir::new().expect("tempdir");
    let storage: Arc<dyn StorageProvider> =
        Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
    let opts = || default_supertable_options().with_storage(Arc::clone(&storage));
    let first_id = seed_rows_and_commit_token(opts(), NEW_EPOCH, BARRIER_SEQ);
    let ws = WalStore::new(Arc::clone(&storage));
    let stale = fenced_delete_plan(first_id, STALE_WAL_ID, OLD_EPOCH, PLAN_SEQ);
    let live = fenced_delete_plan(first_id + 1, LIVE_WAL_ID, NEW_EPOCH, PLAN_SEQ);
    ws.create(&stale).await.expect("seed stale plan");
    ws.create(&live).await.expect("seed live plan");

    let st = Supertable::open(opts()).expect("re-open runs the sweep");
    assert!(
        ws.read(stale.wal_id).await.is_err(),
        "the stale plan is dropped"
    );
    let (finished, _) = ws.read(live.wal_id).await.expect("live plan");
    assert_eq!(finished.state, WalState::Complete);
    assert_eq!(
        sql_row_count(&st, ALL_ROWS),
        HANDOVER_TITLES.len() - 1,
        "only the live plan's row is deleted"
    );
}

/// A writer never fences off its own unfinished delete. The delete carries
/// `seq` 7 and stops before it finishes; the same writer then commits `seq`
/// 8. The delete's plan is of the epoch the table holds, so the sweep
/// finishes it, stamp included, rather than dropping it half applied.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_sweep_finishes_a_delete_its_own_writer_committed_past() {
    let dir = TempDir::new().expect("tempdir");
    let storage: Arc<dyn StorageProvider> =
        Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
    let opts = || default_supertable_options().with_storage(Arc::clone(&storage));
    let first_id = seed_rows_and_commit_token(opts(), OLD_EPOCH, LATER_SEQ);
    let ws = WalStore::new(Arc::clone(&storage));
    let own = fenced_delete_plan(first_id, OWN_WAL_ID, OLD_EPOCH, PLAN_SEQ);
    ws.create(&own).await.expect("seed the writer's own plan");

    let st = Supertable::open(opts()).expect("re-open runs the sweep");
    let (finished, _) = ws.read(own.wal_id).await.expect("own plan kept");
    assert_eq!(finished.state, WalState::Complete);
    assert_eq!(
        sql_row_count(&st, ALL_ROWS),
        HANDOVER_TITLES.len() - 1,
        "the delete is applied"
    );
}

/// A takeover settles only the plans it fenced off: those of its scope's
/// replaced writer. A plan under another token, and a plan the taking
/// handle holds itself, are left alone, to the sweeps that run as a table
/// opens and to the handle driving it. The takeover used to run the whole
/// sweep, which applied the first plan and dropped the second.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_takeover_settles_only_the_plans_it_fenced_off() {
    let dir = TempDir::new().expect("tempdir");
    let storage: Arc<dyn StorageProvider> =
        Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
    let opts = || default_supertable_options().with_storage(Arc::clone(&storage));
    let first_id = seed_rows_and_commit_token(opts(), OLD_EPOCH, BARRIER_SEQ);
    let new = Supertable::open(opts()).expect("open");
    let ws = WalStore::new(Arc::clone(&storage));
    let stale = fenced_delete_plan(first_id, STALE_WAL_ID, OLD_EPOCH, PLAN_SEQ);
    let other_token = WalStateDoc {
        idempotency_token: Some(WalToken::Key {
            key: UPDATE_KEY.into(),
        }),
        ..seed_intent_delete_wal(first_id + 1, LIVE_WAL_ID)
    };
    let now = Utc::now();
    let own = WalStateDoc {
        lease: Some(Lease {
            owner: new.inner().handle_id,
            acquired_at: now,
            expires_at: now + chrono::Duration::seconds(LIVE_LEASE_SECS),
        }),
        ..fenced_delete_plan(first_id + 2, OWN_WAL_ID, OLD_EPOCH, PLAN_SEQ)
    };
    for plan in [&stale, &other_token, &own] {
        ws.create(plan).await.expect("seed plan");
    }

    new.commit_staged_idempotent(
        &[],
        Some(IdempotencyToken::Fence {
            scope: HANDOVER_SCOPE,
            epoch: NEW_EPOCH,
            seq: BARRIER_SEQ,
        }),
    )
    .expect("the takeover");
    assert!(
        ws.read(stale.wal_id).await.is_err(),
        "the replaced writer's plan is dropped"
    );
    let (left, _) = ws.read(other_token.wal_id).await.expect("other plan kept");
    assert_eq!(left.state, WalState::Intent, "and not applied");
    let (left, _) = ws.read(own.wal_id).await.expect("own plan kept");
    assert_eq!(left.state, WalState::Intent);
    assert_eq!(sql_row_count(&new, ALL_ROWS), HANDOVER_TITLES.len());
}

/// A writer killed between an update's two steps leaves its new row appended,
/// its old row not yet retired, and its lease live. A writer that takes the
/// scope over at a later epoch finishes that update as its takeover commits,
/// without waiting for the lease to expire and without a reopen. Before, only
/// a later open finished it, so both versions of the row stayed visible.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_takeover_finishes_the_replaced_writers_half_done_update() {
    let dir = TempDir::new().expect("tempdir");
    let local: Arc<dyn StorageProvider> =
        Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
    let faults = FaultStorage::wrap(local);
    let storage: Arc<dyn StorageProvider> = Arc::<FaultStorage>::clone(&faults);
    let opts = || default_supertable_options().with_storage(Arc::clone(&storage));
    let fence = |epoch, seq| {
        Some(IdempotencyToken::Fence {
            scope: HANDOVER_SCOPE,
            epoch,
            seq,
        })
    };

    let old = Supertable::create(opts()).expect("create");
    let mut w = old.writer().expect("writer");
    w.append(&build_title_batch(&SEEDED_TITLES))
        .expect("append");
    w.commit().expect("commit appends");
    drop(w);
    old.commit_staged_idempotent(&[], fence(OLD_EPOCH, BARRIER_SEQ))
        .expect("the old writer takes the scope");
    faults.fail_with(
        FaultKind::Precondition,
        FaultOp::PutIfMatch,
        TOMBSTONES_SUFFIX,
        SIDECAR_FAULTS,
    );
    old.update_idempotent(
        col("title").eq(lit(SEEDED_TITLES[0])),
        &build_title_batch(&["gamma"]),
        fence(OLD_EPOCH, PLAN_SEQ),
    )
    .expect_err("a tombstone that never lands fails the update after its append");
    faults.clear();

    // The writer hands its lease back as the update fails; a killed node
    // cannot. Put back the live lease of an owner that is gone.
    let ws = WalStore::new(Arc::clone(&storage));
    let wal_ids = ws.list_wal_ids().await.expect("list");
    assert_eq!(wal_ids.len(), 1);
    let (doc, etag) = ws.read(wal_ids[0]).await.expect("read wal");
    assert_eq!(doc.state, WalState::Appended);
    let now = Utc::now();
    let held = WalStateDoc {
        lease: Some(Lease {
            owner: SupertableHandleId(DEAD_OWNER),
            acquired_at: now,
            expires_at: now + chrono::Duration::seconds(LIVE_LEASE_SECS),
        }),
        ..doc
    };
    ws.update_with_etag(wal_ids[0], &etag, &held)
        .await
        .expect("a live lease of a dead owner");

    let new = Supertable::open(opts()).expect("open");
    assert_eq!(
        sql_row_count(&new, ALL_ROWS),
        SEEDED_TITLES.len() + 1,
        "the open's sweep leaves the update to its live lease"
    );
    new.commit_staged_idempotent(&[], fence(NEW_EPOCH, BARRIER_SEQ))
        .expect("the new writer takes the scope over");
    assert_eq!(
        sql_row_count(&new, ALL_ROWS),
        SEEDED_TITLES.len(),
        "the takeover retired the old row: one version of the updated row"
    );
    let (doc, _) = ws.read(wal_ids[0]).await.expect("read wal");
    assert_eq!(doc.state, WalState::Complete);
}

/// A writer killed while an update's new rows were still unpublished leaves
/// its plan in `Intent`, with its payload and a live lease. The writer that
/// takes the scope over at a later epoch drops that plan at its takeover: it
/// is never rolled forward, so its stale rows cannot land over what the new
/// writer writes after. A later open of the table, after any lease would have
/// expired, does not bring them back either.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_takeover_drops_the_replaced_writers_unpublished_update() {
    let dir = TempDir::new().expect("tempdir");
    let local: Arc<dyn StorageProvider> =
        Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
    let faults = FaultStorage::wrap(local);
    let storage: Arc<dyn StorageProvider> = Arc::<FaultStorage>::clone(&faults);
    let opts = || default_supertable_options().with_storage(Arc::clone(&storage));
    let fence = |epoch, seq| {
        Some(IdempotencyToken::Fence {
            scope: HANDOVER_SCOPE,
            epoch,
            seq,
        })
    };

    let old = Supertable::create(opts()).expect("create");
    let mut w = old.writer().expect("writer");
    w.append(&build_title_batch(&SEEDED_TITLES))
        .expect("append");
    w.commit().expect("commit appends");
    drop(w);
    old.commit_staged_idempotent(&[], fence(OLD_EPOCH, BARRIER_SEQ))
        .expect("the old writer takes the scope");
    faults.fail(FaultOp::PutAtomic, DATA_PREFIX, SIDECAR_FAULTS);
    old.update_idempotent(
        col("title").eq(lit(SEEDED_TITLES[0])),
        &build_title_batch(&[STALE_TITLE]),
        fence(OLD_EPOCH, PLAN_SEQ),
    )
    .expect_err("a superfile that never lands fails the update before it publishes");
    faults.clear();

    let ws = WalStore::new(Arc::clone(&storage));
    let wal_ids = ws.list_wal_ids().await.expect("list");
    assert_eq!(wal_ids.len(), 1);
    let (doc, etag) = ws.read(wal_ids[0]).await.expect("read wal");
    assert_eq!(doc.state, WalState::Intent);
    let now = Utc::now();
    let held = WalStateDoc {
        lease: Some(Lease {
            owner: SupertableHandleId(DEAD_OWNER),
            acquired_at: now,
            expires_at: now + chrono::Duration::seconds(LIVE_LEASE_SECS),
        }),
        ..doc
    };
    ws.update_with_etag(wal_ids[0], &etag, &held)
        .await
        .expect("a live lease of a dead owner");

    let new = Supertable::open(opts()).expect("open");
    new.commit_staged_idempotent(&[], fence(NEW_EPOCH, BARRIER_SEQ))
        .expect("the new writer takes the scope over");
    assert!(
        ws.read(wal_ids[0]).await.is_err(),
        "the takeover dropped the replaced writer's unpublished plan"
    );
    // The new writer's own later write to the same id.
    new.delete_idempotent(
        col("title").eq(lit(SEEDED_TITLES[0])),
        fence(NEW_EPOCH, LATER_SEQ),
    )
    .expect("the new writer deletes the row");
    drop(new);

    let later = Supertable::open(opts()).expect("a later open, as another node's");
    assert_eq!(
        sql_row_count(&later, ALL_ROWS),
        SEEDED_TITLES.len() - 1,
        "only the new writer's changes: the deleted row stays deleted"
    );
    assert_eq!(
        sql_row_count(
            &later,
            &format!("SELECT title FROM supertable WHERE title = '{STALE_TITLE}'")
        ),
        0,
        "the replaced writer's stale row never lands"
    );
}

/// A table holding [`SEEDED_TITLES`], over `storage`.
fn seeded_table(storage: &Arc<dyn StorageProvider>) -> Supertable {
    let st = Supertable::create(default_supertable_options().with_storage(Arc::clone(storage)))
        .expect("create");
    let mut w = st.writer().expect("writer");
    w.append(&build_title_batch(&SEEDED_TITLES))
        .expect("append");
    w.commit().expect("commit appends");
    st
}

/// Update [`SEEDED_TITLES`]' first row to [`UPDATED_TITLE`] under
/// [`UPDATE_KEY`].
fn update_under_key(st: &Supertable) -> Result<MutationStats, InfinoError> {
    st.update_idempotent(
        col("title").eq(lit(SEEDED_TITLES[0])),
        &build_title_batch(&[UPDATED_TITLE]),
        Some(IdempotencyToken::Key(UPDATE_KEY)),
    )
}

/// How many rows hold [`UPDATED_TITLE`].
fn updated_rows(st: &Supertable) -> usize {
    sql_row_count(
        st,
        &format!("SELECT title FROM supertable WHERE title = '{UPDATED_TITLE}'"),
    )
}

/// An update whose rows never landed leaves its plan in `Intent`. The
/// caller's retry under the same token publishes the rows itself. A later
/// sweep drops the first plan rather than replaying it: replayed, its rows
/// would land a second time beside the retry's.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_retry_supersedes_the_plan_its_first_try_left() {
    let dir = TempDir::new().expect("tempdir");
    let local: Arc<dyn StorageProvider> =
        Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
    let faults = FaultStorage::wrap(local);
    let storage: Arc<dyn StorageProvider> = Arc::<FaultStorage>::clone(&faults);
    let st = seeded_table(&storage);
    faults.fail(FaultOp::PutAtomic, DATA_PREFIX, SIDECAR_FAULTS);
    update_under_key(&st).expect_err("a superfile that never lands fails the first try");
    faults.clear();
    let ws = WalStore::new(Arc::clone(&storage));
    let first_try = ws.list_wal_ids().await.expect("list");
    assert_eq!(first_try.len(), 1, "the first try's plan is left");

    let retried = update_under_key(&st).expect("the retry");
    assert_eq!(retried.matched(), 1);
    drop(st);

    let later = Supertable::open(default_supertable_options().with_storage(Arc::clone(&storage)))
        .expect("a later open runs the sweep");
    assert!(
        ws.read(first_try[0]).await.is_err(),
        "the sweep dropped the first try's plan"
    );
    assert_eq!(updated_rows(&later), 1, "one copy of the updated row");
    assert_eq!(sql_row_count(&later, ALL_ROWS), SEEDED_TITLES.len());
}

/// An update whose rows landed but whose old rows were not retired fails, and
/// the table already records its token. The caller's retry under that token
/// is skipped, but finishes the first try before it returns, so it never
/// returns with both versions of the row live.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_skipped_retry_finishes_the_update_its_first_try_left() {
    let dir = TempDir::new().expect("tempdir");
    let local: Arc<dyn StorageProvider> =
        Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
    let faults = FaultStorage::wrap(local);
    let storage: Arc<dyn StorageProvider> = Arc::<FaultStorage>::clone(&faults);
    let st = seeded_table(&storage);
    faults.fail_with(
        FaultKind::Precondition,
        FaultOp::PutIfMatch,
        TOMBSTONES_SUFFIX,
        SIDECAR_FAULTS,
    );
    update_under_key(&st).expect_err("a tombstone that never lands fails the first try");
    faults.clear();

    let retried = update_under_key(&st).expect("the retry");
    assert_eq!(
        retried.matched(),
        0,
        "the token is held: the retry is skipped"
    );
    assert_eq!(
        sql_row_count(&st, ALL_ROWS),
        SEEDED_TITLES.len(),
        "one version of the updated row"
    );
    assert_eq!(updated_rows(&st), 1);
}

/// An update whose rows landed but whose old row was not retired, by a
/// process that died holding the plan's lease. A client restarts and retries
/// under the same token from a new handle while that lease is still live.
/// The retry cannot finish the plan, so it fails as a conflict instead of
/// reporting the update done with both versions of the row live; it used to
/// return `matched 0`. Once the lease expires, the retry finishes the plan.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_retry_fails_while_the_plan_it_skips_is_held_elsewhere() {
    let dir = TempDir::new().expect("tempdir");
    let local: Arc<dyn StorageProvider> =
        Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
    let faults = FaultStorage::wrap(local);
    let storage: Arc<dyn StorageProvider> = Arc::<FaultStorage>::clone(&faults);
    let opts = || default_supertable_options().with_storage(Arc::clone(&storage));
    let st = seeded_table(&storage);
    st.inner().unfinished_wals.hold_background_retry();
    faults.fail_with(
        FaultKind::Precondition,
        FaultOp::PutIfMatch,
        TOMBSTONES_SUFFIX,
        SIDECAR_FAULTS,
    );
    update_under_key(&st).expect_err("a tombstone that never lands fails the first try");
    faults.clear();
    drop(st);

    let ws = WalStore::new(Arc::clone(&storage));
    let wal_ids = ws.list_wal_ids().await.expect("list");
    assert_eq!(wal_ids.len(), 1);
    let (doc, etag) = ws.read(wal_ids[0]).await.expect("read wal");
    let now = Utc::now();
    let held = WalStateDoc {
        lease: Some(Lease {
            owner: SupertableHandleId(DEAD_OWNER),
            acquired_at: now,
            expires_at: now + chrono::Duration::seconds(LIVE_LEASE_SECS),
        }),
        ..doc
    };
    let etag = ws
        .update_with_etag(wal_ids[0], &etag, &held)
        .await
        .expect("a live lease of a dead owner");

    let restarted = Supertable::open(opts()).expect("open");
    let err = update_under_key(&restarted).expect_err("the plan it skips is held elsewhere");
    assert!(matches!(err, InfinoError::Conflict(_)), "{err:?}");

    let expired = WalStateDoc {
        lease: Some(Lease {
            owner: SupertableHandleId(DEAD_OWNER),
            acquired_at: now - chrono::Duration::seconds(LIVE_LEASE_SECS),
            expires_at: now - chrono::Duration::seconds(1),
        }),
        ..held
    };
    ws.update_with_etag(wal_ids[0], &etag, &expired)
        .await
        .expect("the lease runs out");
    let retried = update_under_key(&restarted).expect("the retry");
    assert_eq!(
        retried.matched(),
        0,
        "the token is held: the retry is skipped"
    );
    assert_eq!(
        sql_row_count(&restarted, ALL_ROWS),
        SEEDED_TITLES.len(),
        "one version of the updated row"
    );
    assert_eq!(updated_rows(&restarted), 1);
}

/// An update whose rows landed, with its WAL still in `Intent`: its writer
/// died between publishing the rows and recording that it had. A handle
/// opened before the update, which does not see those rows, sweeps the WAL
/// and commits the rows again; the table already records the update's token
/// from a commit that is not one of the sweep's. That commit published this
/// same WAL's superfile, so the sweep goes on and retires the old row. It
/// used to drop the WAL as superseded, leaving both versions of the row
/// live, and nothing left to finish the update.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_stale_sweep_finishes_an_update_whose_rows_landed() {
    let dir = TempDir::new().expect("tempdir");
    let local: Arc<dyn StorageProvider> =
        Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
    let faults = FaultStorage::wrap(local);
    let storage: Arc<dyn StorageProvider> = Arc::<FaultStorage>::clone(&faults);
    let opts = || default_supertable_options().with_storage(Arc::clone(&storage));
    let st = seeded_table(&storage);
    st.inner().unfinished_wals.hold_background_retry();
    let stale = Supertable::open(opts()).expect("a handle that will not see the update");
    // One more commit before the update, so the stale handle's commit of the
    // rows tries a manifest id other than the one that recorded the token.
    let mut w = st.writer().expect("writer");
    w.append(&build_title_batch(&[STALE_TITLE]))
        .expect("append");
    w.commit().expect("commit append");
    drop(w);
    faults.fail_with(
        FaultKind::Precondition,
        FaultOp::PutIfMatch,
        TOMBSTONES_SUFFIX,
        SIDECAR_FAULTS,
    );
    update_under_key(&st).expect_err("a tombstone that never lands fails the update");
    faults.clear();
    drop(st);

    // Put the WAL back where a writer killed right after publishing the rows
    // leaves it: in `Intent`, unowned.
    let ws = WalStore::new(Arc::clone(&storage));
    let wal_ids = ws.list_wal_ids().await.expect("list");
    assert_eq!(wal_ids.len(), 1);
    let (doc, etag) = ws.read(wal_ids[0]).await.expect("read wal");
    assert_eq!(doc.state, WalState::Appended);
    let in_intent = WalStateDoc {
        state: WalState::Intent,
        lease: None,
        ..doc
    };
    ws.update_with_etag(wal_ids[0], &etag, &in_intent)
        .await
        .expect("back to intent");

    let report = stale.run_recovery_sweep_once().await.expect("sweep");
    assert_eq!(report.n_superseded_dropped, 0, "{report:?}");
    assert_eq!(report.n_full_pipeline_completed, 1, "{report:?}");
    let later = Supertable::open(opts()).expect("open");
    assert_eq!(updated_rows(&later), 1, "one copy of the updated row");
    assert_eq!(
        sql_row_count(&later, ALL_ROWS),
        SEEDED_TITLES.len() + 1,
        "the old version of the updated row is retired"
    );
}

/// An update whose rows never landed leaves its plan in `Intent`; the caller
/// then sends a write of another row count under the same token, which the
/// table records. The plan's rows must not land under a token another write
/// holds, so the sweep drops the plan. It used to be refused as a reused
/// token, counted as a lost race, and rebuilt by every later sweep.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_sweep_drops_a_plan_whose_token_holds_another_row_count() {
    let dir = TempDir::new().expect("tempdir");
    let local: Arc<dyn StorageProvider> =
        Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
    let faults = FaultStorage::wrap(local);
    let storage: Arc<dyn StorageProvider> = Arc::<FaultStorage>::clone(&faults);
    let st = seeded_table(&storage);
    faults.fail(FaultOp::PutAtomic, DATA_PREFIX, SIDECAR_FAULTS);
    update_under_key(&st).expect_err("a superfile that never lands fails the update");
    faults.clear();
    st.commit_staged_idempotent(&[], Some(IdempotencyToken::Key(UPDATE_KEY)))
        .expect("a write of no rows under the same token");

    let report = st.run_recovery_sweep_once().await.expect("sweep");
    assert_eq!(report.n_superseded_dropped, 1, "{report:?}");
    assert!(
        WalStore::new(Arc::clone(&storage))
            .list_wal_ids()
            .await
            .expect("list")
            .is_empty(),
        "the plan is dropped"
    );
    assert_eq!(sql_row_count(&st, ALL_ROWS), SEEDED_TITLES.len());
    assert_eq!(updated_rows(&st), 0);
}

/// An update or a delete under a token records in the table's list, before
/// its plan is written, that the table takes such plans: that keeps the list
/// at the major engines unaware of WAL tokens refuse, so none replays a plan
/// another attempt superseded. A mutation with no token records nothing, and
/// the table stays open to those engines.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_mutation_under_a_token_marks_the_table() {
    let dir = TempDir::new().expect("tempdir");
    let storage: Arc<dyn StorageProvider> =
        Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
    let opts = || default_supertable_options().with_storage(Arc::clone(&storage));
    let marked = || {
        Supertable::open(opts())
            .expect("open")
            .inner()
            .manifest
            .load()
            .mutation_tokens_marked()
    };
    let st = seeded_table(&storage);
    st.delete(col("title").eq(lit(SEEDED_TITLES[1])))
        .expect("a delete with no token");
    assert!(!marked(), "no token, no mark");
    update_under_key(&st).expect("an update under a key");
    assert!(marked(), "the update under a key marked the table");

    let other_dir = TempDir::new().expect("tempdir");
    let other_storage: Arc<dyn StorageProvider> =
        Arc::new(LocalFsStorageProvider::new(other_dir.path()).expect("provider"));
    let other = seeded_table(&other_storage);
    other
        .delete_idempotent(
            col("title").eq(lit(SEEDED_TITLES[0])),
            Some(IdempotencyToken::Key(UPDATE_KEY)),
        )
        .expect("a delete under a key");
    assert!(
        other.inner().manifest.load().mutation_tokens_marked(),
        "the delete under a key marked its table"
    );
}

/// A delete whose round of tombstone writes passed its fence check, with a
/// takeover committing before the writes land. The takeover's sweep drops the
/// delete's plan, finding none of its bits yet. The delete checks its fence
/// again after the writes: it stamps the bits it landed, so readers learn of
/// them, and fails as fenced. It used to report success, with its bits never
/// stamped and its writer never told it had been cut off.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_delete_cut_off_during_its_writes_settles_them_and_fails() {
    let dir = TempDir::new().expect("tempdir");
    let local: Arc<dyn StorageProvider> =
        Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
    let faults = FaultStorage::wrap(local);
    let storage: Arc<dyn StorageProvider> = Arc::<FaultStorage>::clone(&faults);
    let opts = || default_supertable_options().with_storage(Arc::clone(&storage));
    let fence = |epoch, seq| {
        Some(IdempotencyToken::Fence {
            scope: HANDOVER_SCOPE,
            epoch,
            seq,
        })
    };
    let old = seeded_table(&storage);
    old.commit_staged_idempotent(&[], fence(OLD_EPOCH, BARRIER_SEQ))
        .expect("the old writer takes the scope");
    let new = Supertable::open(opts()).expect("open");
    faults.before(FaultOp::PutIfMatch, TOMBSTONES_SUFFIX, move || {
        thread::spawn(move || {
            new.commit_staged_idempotent(
                &[],
                Some(IdempotencyToken::Fence {
                    scope: HANDOVER_SCOPE,
                    epoch: NEW_EPOCH,
                    seq: BARRIER_SEQ,
                }),
            )
        })
        .join()
        .expect("takeover thread")
        .expect("the new writer takes the scope over");
    });

    let err = old
        .delete_idempotent(
            col("title").eq(lit(SEEDED_TITLES[0])),
            fence(OLD_EPOCH, PLAN_SEQ),
        )
        .expect_err("the delete was cut off");
    assert!(matches!(err, InfinoError::Fenced(_)), "{err:?}");
    let ws = WalStore::new(Arc::clone(&storage));
    assert!(
        ws.list_wal_ids().await.expect("list").is_empty(),
        "the takeover dropped the plan"
    );
    let later = Supertable::open(opts()).expect("open");
    assert_eq!(
        sql_row_count(&later, ALL_ROWS),
        SEEDED_TITLES.len() - 1,
        "the row whose bit landed reads as deleted"
    );
}

/// Create a table holding [`HANDOVER_TITLES`], then commit fence
/// `(epoch, seq)` with no rows. Returns the first row's `_id`.
fn seed_rows_and_commit_token(opts: SupertableOptions, epoch: u32, seq: u32) -> i128 {
    let st = Supertable::create(opts).expect("create");
    let mut w = st.writer().expect("writer");
    w.append(&build_title_batch(&HANDOVER_TITLES))
        .expect("append");
    w.commit().expect("commit");
    drop(w);
    let first_id = st
        .reader()
        .expect("reader")
        .manifest()
        .get_all_superfiles()
        .first()
        .expect("superfile present")
        .id_min;
    st.commit_staged_idempotent(
        &[],
        Some(IdempotencyToken::Fence {
            scope: HANDOVER_SCOPE,
            epoch,
            seq,
        }),
    )
    .expect("the token commits with no rows");
    first_id
}

/// A delete plan of `target` under fence `(epoch, seq)`, not yet applied.
fn fenced_delete_plan(target: i128, wal_id: i128, epoch: u32, seq: u32) -> WalStateDoc {
    WalStateDoc {
        idempotency_token: Some(WalToken::Fence {
            scope: HANDOVER_SCOPE.into(),
            epoch,
            seq,
        }),
        ..seed_intent_delete_wal(target, wal_id)
    }
}
