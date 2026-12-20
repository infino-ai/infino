// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! Recovery-sweep white-box tests.
//!
//! These drive `Supertable::open` against a pre-seeded
//! `wal/mutations/` prefix and assert on WAL state documents and
//! lease ownership directly — internal state that is not part of the
//! public API — so they live in-crate rather than under `tests/`.

use std::{collections::HashSet, path::Path, sync::Arc, thread};

use chrono::{Duration as ChronoDuration, Utc};
use datafusion::prelude::{col, lit};
use roaring::RoaringBitmap;
use tempfile::TempDir;
use uuid::Uuid;

use crate::{
    config::{CompactionSettings, OptimizeOptions},
    error::InfinoError,
    storage::{LocalFsStorageProvider, StorageProvider},
    superfile::fts::reader::{Bm25SearchOptions, BoolMode},
    supertable::{
        Supertable, SupertableOptions,
        idempotency::IdempotencyToken,
        manifest::commit::POINTER_PATH,
        mutations::MutationStats,
        query::exec::common::test_support::sql_row_count,
        reader_cache::{ColdFetchMode, DiskCacheConfig, DiskCacheStore},
        wal::{
            WalStore, WalStoreError,
            state_doc::{
                Lease, OpKind, RowId, SCHEMA_VERSION, SealRecord, SupertableHandleId,
                TombstoneEntry, TombstoneOutcome, WalId, WalState, WalStateDoc, WalToken,
            },
            tombstones_codec::TombstonesSidecar,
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
/// Target size of a merged superfile, in MiB, the fill a merge needs, in
/// percent, and the superfiles that make a merge whatever their size: small
/// enough that two superfiles of a handful of rows merge.
const MERGE_TARGET_MB: u64 = 1;
const MERGE_MIN_FILL_PERCENT: u8 = 1;
const MERGE_MIN_SUPERFILES: u64 = 2;
/// The most commits the crash matrix puts between a stale handle and the
/// table, and the key prefix of the commits that put them there.
const MAX_LAG: usize = 2;
const LAG_KEY: &str = "lag";
/// The compaction a test seals a sidecar for, as if it were merging it.
const SEALING_COMPACTION: u128 = 0xC0DE_C0DE;
/// WAL ids of the seeded plans.
const STALE_WAL_ID: i128 = 0x5EED_0001;
const LIVE_WAL_ID: i128 = 0x5EED_0002;
const OWN_WAL_ID: i128 = 0x5EED_0003;
const TAKING_OVER_WAL_ID: i128 = 0x5EED_0004;
/// Rows the stale-plan test appends.
const HANDOVER_TITLES: [&str; 3] = ["alpha", "beta", "gamma"];
/// The key token the retry tests send one update under twice, and the
/// title that update writes.
const UPDATE_KEY: &str = "update-alpha";
const UPDATED_TITLE: &str = "delta";
const NEWER_TITLE: &str = "epsilon";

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
        acquired_at: now - ChronoDuration::seconds(600),
        expires_at: now - ChronoDuration::seconds(60),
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

/// An update whose old row's bit never landed fails before appending its new row, so the table
/// shows the old version only; an open without statistics finishes it, and a plain count right
/// after sees one version of the row, never both.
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
            .expect_err("a tombstone that never lands fails the update before its append");
        faults.clear();
        assert_eq!(
            sql_row_count(&st, ALL_ROWS),
            SEEDED_TITLES.len(),
            "the failed update shows the old version only"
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
/// replaced writer, whatever handle holds their lease. A plan under another
/// token, and a plan of the epoch taking over, are left alone, to the sweeps
/// that run as a table opens and to the writer driving it. A replaced
/// writer's plan leased to the very handle taking over is settled too: one
/// process's writers share a table handle, and so its lease.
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
    let leased_here = |plan: WalStateDoc| WalStateDoc {
        lease: Some(Lease {
            owner: new.inner().handle_id,
            acquired_at: now,
            expires_at: now + ChronoDuration::seconds(LIVE_LEASE_SECS),
        }),
        ..plan
    };
    let shared = leased_here(fenced_delete_plan(
        first_id + 2,
        OWN_WAL_ID,
        OLD_EPOCH,
        PLAN_SEQ,
    ));
    let taking_over = leased_here(fenced_delete_plan(
        first_id + 2,
        TAKING_OVER_WAL_ID,
        NEW_EPOCH,
        PLAN_SEQ,
    ));
    for plan in [&stale, &other_token, &shared, &taking_over] {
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
    assert!(
        ws.read(shared.wal_id).await.is_err(),
        "the replaced writer's plan on the shared handle is dropped"
    );
    let (left, _) = ws.read(other_token.wal_id).await.expect("other plan kept");
    assert_eq!(left.state, WalState::Intent, "and not applied");
    let (left, _) = ws
        .read(taking_over.wal_id)
        .await
        .expect("the new writer's plan kept");
    assert_eq!(left.state, WalState::Intent);
    assert_eq!(sql_row_count(&new, ALL_ROWS), HANDOVER_TITLES.len());
}

/// A writer killed between an update's two steps leaves its new row appended,
/// its old row not yet retired, and its lease live. A writer that takes the
/// scope over at a later epoch finishes that update as its takeover commits,
/// without waiting for the lease to expire and without a reopen, so both
/// versions of the row are never visible past the takeover.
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
            expires_at: now + ChronoDuration::seconds(LIVE_LEASE_SECS),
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
            expires_at: now + ChronoDuration::seconds(LIVE_LEASE_SECS),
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

/// An update writes its replacement rows and its plan side by side. A plan
/// whose rows are missing is one whose writer stopped between the two writes,
/// before anything landed: the sweep drops it, and the table keeps the row
/// the update would have replaced.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_sweep_drops_an_update_plan_whose_rows_are_missing() {
    let dir = TempDir::new().expect("tempdir");
    let local: Arc<dyn StorageProvider> =
        Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
    let faults = FaultStorage::wrap(local);
    let storage: Arc<dyn StorageProvider> = Arc::<FaultStorage>::clone(&faults);
    let st = seeded_table(&storage);
    faults.fail(FaultOp::PutAtomic, DATA_PREFIX, SIDECAR_FAULTS);
    update_under_key(&st).expect_err("a superfile that never lands fails the update");
    faults.clear();

    let ws = WalStore::new(Arc::clone(&storage));
    let wal_ids = ws.list_wal_ids().await.expect("list");
    assert_eq!(wal_ids.len(), 1);
    let (doc, _) = ws.read(wal_ids[0]).await.expect("read wal");
    assert_eq!(doc.state, WalState::Intent);
    ws.delete_arrow(wal_ids[0])
        .await
        .expect("the rows a stopped writer never stored");

    let report = st.run_recovery_sweep_once().await.expect("sweep");
    assert_eq!(report.n_payload_missing_dropped, 1, "{report:?}");
    assert_eq!(report.n_full_pipeline_completed, 0, "{report:?}");
    assert!(
        ws.list_wal_ids().await.expect("list").is_empty(),
        "the plan is dropped"
    );
    assert_eq!(updated_rows(&st), 0, "nothing of the update lands");
    assert_eq!(sql_row_count(&st, ALL_ROWS), SEEDED_TITLES.len());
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
/// reporting the update done with both versions of the row live. Once the
/// lease expires, the retry finishes the plan.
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
            expires_at: now + ChronoDuration::seconds(LIVE_LEASE_SECS),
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
            acquired_at: now - ChronoDuration::seconds(LIVE_LEASE_SECS),
            expires_at: now - ChronoDuration::seconds(1),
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
/// same WAL's superfile, so the sweep goes on and retires the old row,
/// rather than dropping the WAL as superseded with both versions of the row
/// live and nothing left to finish the update.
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
/// holds, so the sweep drops the plan, rather than counting the refusal as a
/// lost race and rebuilding the plan on every later sweep.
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
/// them, and fails as fenced, so its writer learns it was cut off.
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

/// Give WAL `wal_id` the lease `lease`: a live lease of an owner that is
/// gone, as a node killed a moment ago leaves, or none, as one that ran out
/// and was handed back leaves.
async fn set_lease(ws: &WalStore, wal_id: WalId, lease: Option<Lease>) {
    let (doc, etag) = ws.read(wal_id).await.expect("read wal");
    ws.update_with_etag(wal_id, &etag, &WalStateDoc { lease, ..doc })
        .await
        .expect("set the lease");
}

/// A live lease of [`DEAD_OWNER`].
fn dead_owners_lease() -> Option<Lease> {
    let now = Utc::now();
    Some(Lease {
        owner: SupertableHandleId(DEAD_OWNER),
        acquired_at: now,
        expires_at: now + ChronoDuration::seconds(LIVE_LEASE_SECS),
    })
}

/// A writer plans an update under number [`PLAN_SEQ`] of its scope and dies
/// before its rows land; restarted, it commits [`LATER_SEQ`], giving that
/// update up. A handle exactly one commit behind then sweeps the plan: its
/// commit of the rows tries the very manifest id the later number landed at,
/// loses that race, and finds the scope held past the plan's number. The
/// scope's entry names that id, which the sweep did try, but the rows there
/// are not the plan's: the sweep drops the plan, and the old row stays. Run
/// for a sequence token and for a fence within one epoch.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_stale_sweep_never_retires_rows_for_an_update_that_did_not_land() {
    let tokens: [fn(u32) -> IdempotencyToken<'static>; 2] = [
        |seq| IdempotencyToken::Sequence {
            scope: HANDOVER_SCOPE,
            seq: u64::from(seq),
        },
        |seq| IdempotencyToken::Fence {
            scope: HANDOVER_SCOPE,
            epoch: OLD_EPOCH,
            seq,
        },
    ];
    for token in tokens {
        let dir = TempDir::new().expect("tempdir");
        let local: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let faults = FaultStorage::wrap(local);
        let storage: Arc<dyn StorageProvider> = Arc::<FaultStorage>::clone(&faults);
        let opts = || default_supertable_options().with_storage(Arc::clone(&storage));
        let writer = seeded_table(&storage);
        writer.inner().unfinished_wals.hold_background_retry();
        faults.fail(FaultOp::PutAtomic, DATA_PREFIX, SIDECAR_FAULTS);
        writer
            .update_idempotent(
                col("title").eq(lit(SEEDED_TITLES[0])),
                &build_title_batch(&[UPDATED_TITLE]),
                Some(token(PLAN_SEQ)),
            )
            .expect_err("a superfile that never lands fails the update before it publishes");
        faults.clear();
        let ws = WalStore::new(Arc::clone(&storage));
        let wal_ids = ws.list_wal_ids().await.expect("list");
        assert_eq!(wal_ids.len(), 1);
        // The writer died holding the plan, so the stale handle's open leaves it.
        set_lease(&ws, wal_ids[0], dead_owners_lease()).await;
        let stale = Supertable::open(opts()).expect("a handle one commit behind");

        writer
            .commit_staged_idempotent(&[], Some(token(LATER_SEQ)))
            .expect("the restarted writer commits a later number");
        assert_eq!(
            writer.inner().manifest.load().get_manifest_id(),
            stale.inner().manifest.load().get_manifest_id() + 1,
            "the stale handle is exactly one commit behind"
        );
        set_lease(&ws, wal_ids[0], None).await;

        let report = stale.run_recovery_sweep_once().await.expect("sweep");
        assert_eq!(report.n_superseded_dropped, 1, "{report:?}");
        assert_eq!(report.n_full_pipeline_completed, 0, "{report:?}");
        assert!(
            ws.list_wal_ids().await.expect("list").is_empty(),
            "the plan is dropped"
        );
        let later = Supertable::open(opts()).expect("open");
        assert_eq!(
            sql_row_count(&later, ALL_ROWS),
            SEEDED_TITLES.len(),
            "no row is lost"
        );
        assert_eq!(updated_rows(&later), 0, "the given-up update never lands");
        assert_eq!(
            sql_row_count(
                &later,
                &format!(
                    "SELECT title FROM supertable WHERE title = '{}'",
                    SEEDED_TITLES[0]
                )
            ),
            1,
            "the row the update would have replaced is still live"
        );
    }
}

/// A delete under a fence spanning two superfiles, the second's sidecar
/// sealed by a compaction. Another writer takes the scope over just before
/// the first sidecar's bit lands, and its sweep drops the delete's plan. The
/// delete then writes its plan before waiting on the seal, which fails: the
/// plan is gone. The delete settles the bit it landed, so its own handle,
/// which read the row before, stops returning it, and fails as fenced rather
/// than as a storage error.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_fenced_delete_whose_plan_is_dropped_mid_round_settles_and_fails_fenced() {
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
    for title in SEEDED_TITLES {
        let mut w = old.writer().expect("writer");
        w.append(&build_title_batch(&[title])).expect("append");
        w.commit().expect("commit, one superfile per title");
    }
    old.commit_staged_idempotent(&[], fence(OLD_EPOCH, BARRIER_SEQ))
        .expect("the old writer takes the scope");
    let manifest = old.inner().manifest.load_full();
    let superfiles = manifest.get_all_superfiles();
    assert_eq!(superfiles.len(), SEEDED_TITLES.len());
    let ws = WalStore::new(Arc::clone(&storage));
    let sealed = TombstonesSidecar {
        seal: Some(SealRecord {
            compaction_id: Uuid::from_u128(SEALING_COMPACTION),
            sealed_at: Utc::now(),
        }),
        bitmap: RoaringBitmap::new(),
    };
    // Ids rise with time: the later append's superfile holds the second title.
    let sealed_superfile = superfiles
        .iter()
        .max_by_key(|entry| entry.id_min)
        .expect("a superfile")
        .superfile_id;
    ws.put_tombstones(sealed_superfile, None, &sealed)
        .await
        .expect("seal the second sidecar");
    let first_title = format!(
        "SELECT title FROM supertable WHERE title = '{}'",
        SEEDED_TITLES[0]
    );
    assert_eq!(
        sql_row_count(&old, &first_title),
        1,
        "the old writer reads the row"
    );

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
            col("title")
                .eq(lit(SEEDED_TITLES[0]))
                .or(col("title").eq(lit(SEEDED_TITLES[1]))),
            fence(OLD_EPOCH, PLAN_SEQ),
        )
        .expect_err("the delete was cut off");
    assert!(matches!(err, InfinoError::Fenced(_)), "{err:?}");
    assert!(
        ws.list_wal_ids().await.expect("list").is_empty(),
        "the takeover dropped the plan"
    );
    assert_eq!(
        sql_row_count(&old, &first_title),
        0,
        "the delete's own handle learns the bit it landed"
    );
    let later = Supertable::open(opts()).expect("open");
    assert_eq!(sql_row_count(&later, &first_title), 0);
    assert_eq!(
        sql_row_count(&later, ALL_ROWS),
        SEEDED_TITLES.len() - 1,
        "the row behind the sealed sidecar stays"
    );
}

/// Two attempts of one update under one token race. The second checks the
/// token, finds none, and plans the update; before its rows land, the first
/// publishes its own rows and records the token, then fails before retiring
/// the old row. The second's commit then finds the token held, and its plan
/// is dropped as superseded. It finishes the first attempt before it reports
/// the update done, so it never returns with both versions of the row live.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_superseded_update_finishes_the_attempt_that_published() {
    let dir = TempDir::new().expect("tempdir");
    let local: Arc<dyn StorageProvider> =
        Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
    let faults = FaultStorage::wrap(local);
    let storage: Arc<dyn StorageProvider> = Arc::<FaultStorage>::clone(&faults);
    let opts = || default_supertable_options().with_storage(Arc::clone(&storage));
    let second = seeded_table(&storage);
    second.inner().unfinished_wals.hold_background_retry();
    let first = Supertable::open(opts()).expect("the first attempt's handle");
    first.inner().unfinished_wals.hold_background_retry();
    let hook_faults = Arc::clone(&faults);
    faults.before(FaultOp::PutAtomic, DATA_PREFIX, move || {
        thread::spawn(move || {
            hook_faults.fail_with(
                FaultKind::Precondition,
                FaultOp::PutIfMatch,
                TOMBSTONES_SUFFIX,
                SIDECAR_FAULTS,
            );
            let failed = update_under_key(&first);
            hook_faults.clear();
            failed
        })
        .join()
        .expect("first attempt thread")
        .expect_err("a tombstone that never lands fails the first attempt after its rows");
    });

    let retried = update_under_key(&second).expect("the second attempt");
    assert_eq!(
        retried.matched(),
        0,
        "the first attempt's rows stand: the second lands none"
    );
    assert_eq!(
        sql_row_count(&second, ALL_ROWS),
        SEEDED_TITLES.len(),
        "one version of the updated row"
    );
    assert_eq!(updated_rows(&second), 1);
    // A finished plan is removed after its update returns, so one listed
    // here may be gone by the time it is read.
    let ws = WalStore::new(Arc::clone(&storage));
    for wal_id in ws.list_wal_ids().await.expect("list") {
        match ws.read(wal_id).await {
            Ok((doc, _)) => {
                assert_eq!(doc.state, WalState::Complete, "every plan is settled")
            }
            Err(WalStoreError::NotFound { .. }) => {}
            Err(e) => panic!("read wal: {e}"),
        }
    }
}

/// An update whose rows landed fails before retiring the old row, and the
/// step that finishes it after the retirement, the stamp of the manifest,
/// keeps failing. A retry under the same token retires the old row, and the
/// finish fails again. The update is applied all the same, so the retry
/// reports it done rather than failing as a conflict on every try.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_retry_reports_done_when_only_finishing_the_first_try_fails() {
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

    // Every commit fails from here on, the stamp that finishes the update
    // among them; the WAL and its sidecars still take writes.
    faults.fail(FaultOp::PutIfMatch, POINTER_PATH, SIDECAR_FAULTS);
    let retried = update_under_key(&st).expect("the retry reports the update done");
    assert_eq!(
        retried.matched(),
        0,
        "the token is held: the retry is skipped"
    );
    faults.clear();

    let (doc, _) = WalStore::new(Arc::clone(&storage))
        .read(
            WalStore::new(Arc::clone(&storage))
                .list_wal_ids()
                .await
                .expect("list")[0],
        )
        .await
        .expect("the plan is kept for the next sweep");
    assert!(
        doc.tombstone_progress
            .iter()
            .all(|entry| entry.outcome == TombstoneOutcome::Tombstoned),
        "its old row is retired"
    );
    let later = Supertable::open(opts()).expect("open");
    assert_eq!(sql_row_count(&later, ALL_ROWS), SEEDED_TITLES.len());
    assert_eq!(updated_rows(&later), 1);
}

/// An update whose rows landed, with its WAL still in `Intent`: its writer
/// died between publishing the rows and recording that it had. A merge then
/// folds the rows' superfile into another one, so the WAL's own superfile
/// is no longer listed, though its rows are in the table. The sweep finds
/// them by the ids the WAL minted for them, and retires the old row, rather
/// than taking the rows for unpublished and dropping the WAL with both
/// versions of the row live.
///
/// The fold is reachable with the WAL in `Intent`: a merge leaves alone only
/// the inputs holding the update's target rows or its landed bits, so a
/// merge whose inputs are the update's own superfile and others still folds
/// it; and an engine from before that rule merges any input. This test
/// merges while the WAL reads `Appended`, then puts it back in `Intent`, so
/// that the one small table's merge may take the target's superfile too.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_sweep_finds_an_update_whose_superfile_a_merge_folded_away() {
    let dir = TempDir::new().expect("tempdir");
    let local: Arc<dyn StorageProvider> =
        Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
    let faults = FaultStorage::wrap(local);
    let storage: Arc<dyn StorageProvider> = Arc::<FaultStorage>::clone(&faults);
    let st = seeded_table(&storage);
    st.inner().unfinished_wals.hold_background_retry();
    faults.fail_with(
        FaultKind::Precondition,
        FaultOp::PutIfMatch,
        TOMBSTONES_SUFFIX,
        SIDECAR_FAULTS,
    );
    update_under_key(&st).expect_err("a tombstone that never lands fails the update");
    faults.clear();

    let ws = WalStore::new(Arc::clone(&storage));
    let wal_ids = ws.list_wal_ids().await.expect("list");
    assert_eq!(wal_ids.len(), 1);
    let (doc, etag) = ws.read(wal_ids[0]).await.expect("read wal");
    assert_eq!(doc.state, WalState::Appended);
    let own_superfile = doc
        .preallocated_superfile_id
        .expect("an update's superfile");

    // Merged while the WAL still reads `Appended` (see above): this merge's
    // inputs include the target's superfile, which a merge leaves alone
    // while the update is in `Intent`.
    st.optimize(&OptimizeOptions::compact(CompactionSettings {
        target_superfile_size_mb: MERGE_TARGET_MB,
        min_fill_percent: MERGE_MIN_FILL_PERCENT,
        min_superfiles_for_merge: MERGE_MIN_SUPERFILES,
        ..CompactionSettings::default()
    }))
    .expect("merge");
    ws.update_with_etag(
        wal_ids[0],
        &etag,
        &WalStateDoc {
            state: WalState::Intent,
            lease: dead_owners_lease(),
            ..doc
        },
    )
    .await
    .expect("back to intent, held by a writer that is gone");
    assert!(
        !st.inner()
            .manifest
            .load()
            .get_all_superfiles()
            .iter()
            .any(|entry| entry.superfile_id == own_superfile),
        "the merge folded the update's superfile into another"
    );
    assert_eq!(updated_rows(&st), 1, "the update's row is in the table");
    set_lease(&ws, wal_ids[0], None).await;

    let report = st.run_recovery_sweep_once().await.expect("sweep");
    assert_eq!(report.n_superseded_dropped, 0, "{report:?}");
    assert_eq!(report.n_full_pipeline_completed, 1, "{report:?}");
    assert_eq!(updated_rows(&st), 1, "one copy of the updated row");
    assert_eq!(
        sql_row_count(&st, ALL_ROWS),
        SEEDED_TITLES.len(),
        "the old version of the updated row is retired"
    );
}

/// The step before which the crash matrix kills an update's writer.
#[derive(Debug, Clone, Copy)]
enum KilledBefore {
    /// Its rows publishing: the WAL is in `Intent`, the rows nowhere. An
    /// update with no token has landed its old row's bit already.
    Publish,
    /// Its old row retiring, after its rows published: `Appended`.
    Retire,
    /// Its WAL recording that its rows published: the WAL is in `Intent`
    /// with the rows in the table.
    Record,
}

/// The token kinds the crash matrix sends one update under. `Untokened`
/// sends none: such an update lands its old rows' bits before it publishes
/// its rows, where an update under a token publishes first (see
/// `pipeline::publishes_before_retiring`).
#[derive(Debug, Clone, Copy)]
enum TokenKind {
    Untokened,
    Key,
    Sequence,
    Fence,
}

impl TokenKind {
    /// This kind's token for the update, numbered `seq` where it numbers.
    fn token(self, seq: u32) -> Option<IdempotencyToken<'static>> {
        match self {
            TokenKind::Untokened => None,
            TokenKind::Key => Some(IdempotencyToken::Key(UPDATE_KEY)),
            TokenKind::Sequence => Some(IdempotencyToken::Sequence {
                scope: HANDOVER_SCOPE,
                seq: u64::from(seq),
            }),
            TokenKind::Fence => Some(IdempotencyToken::Fence {
                scope: HANDOVER_SCOPE,
                epoch: OLD_EPOCH,
                seq,
            }),
        }
    }
}

/// How many rows hold `title`.
fn rows_titled(st: &Supertable, title: &str) -> usize {
    sql_row_count(
        st,
        &format!("SELECT title FROM supertable WHERE title = '{title}'"),
    )
}

/// One cell of the crash matrix: an update of [`SEEDED_TITLES`]' first row
/// under `kind`'s token, its writer killed at `crash`. A handle opened right
/// after sweeps the update once the writer has made `lag` more commits;
/// with `gives_up`, the first of those is a later number of the update's
/// scope, by which the writer gives the update up. The writer then retries
/// the update under the same token (an untokened update is not retried).
///
/// Whatever the cell, no row is lost and none is doubled: the table holds
/// [`SEEDED_TITLES`]' count of rows, and exactly one version of the updated
/// row. That version is the new one unless the update was given up before
/// its rows landed.
async fn run_crash_cell(kind: TokenKind, crash: KilledBefore, lag: usize, gives_up: bool) {
    let cell = format!("{kind:?} {crash:?} lag {lag} gives up {gives_up}");
    let dir = TempDir::new().expect("tempdir");
    let local: Arc<dyn StorageProvider> =
        Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
    let faults = FaultStorage::wrap(local);
    let storage: Arc<dyn StorageProvider> = Arc::<FaultStorage>::clone(&faults);
    let opts = || default_supertable_options().with_storage(Arc::clone(&storage));
    let writer = seeded_table(&storage);
    writer.inner().unfinished_wals.hold_background_retry();
    let update = |st: &Supertable| {
        st.update_idempotent(
            col("title").eq(lit(SEEDED_TITLES[0])),
            &build_title_batch(&[UPDATED_TITLE]),
            kind.token(PLAN_SEQ),
        )
    };
    match crash {
        KilledBefore::Publish => faults.fail(FaultOp::PutAtomic, DATA_PREFIX, SIDECAR_FAULTS),
        KilledBefore::Retire | KilledBefore::Record => faults.fail_with(
            FaultKind::Precondition,
            FaultOp::PutIfMatch,
            TOMBSTONES_SUFFIX,
            SIDECAR_FAULTS,
        ),
    }
    update(&writer).expect_err(&cell);
    faults.clear();

    // The writer is killed holding its plan's lease.
    let ws = WalStore::new(Arc::clone(&storage));
    let wal_ids = ws.list_wal_ids().await.expect("list");
    assert_eq!(wal_ids.len(), 1, "{cell}");
    let (doc, etag) = ws.read(wal_ids[0]).await.expect("read wal");
    let state = match crash {
        KilledBefore::Record => WalState::Intent,
        _ => doc.state,
    };
    ws.update_with_etag(
        wal_ids[0],
        &etag,
        &WalStateDoc {
            state,
            lease: dead_owners_lease(),
            ..doc
        },
    )
    .await
    .expect("the killed writer's plan");

    let stale = Supertable::open(opts()).expect("a handle opened after the crash");
    for i in 0..lag {
        let lag_key = format!("{LAG_KEY}-{i}");
        let token = match kind.token(LATER_SEQ) {
            Some(later) if gives_up && i == 0 => later,
            _ => IdempotencyToken::Key(&lag_key),
        };
        writer
            .commit_staged_idempotent(&[], Some(token))
            .expect("a commit the stale handle does not see");
    }
    set_lease(&ws, wal_ids[0], None).await;
    stale.run_recovery_sweep_once().await.expect("sweep");
    drop(stale);

    // Only a token makes a second call the same update; with none it would
    // be a new update, of a row the sweep has already replaced.
    if kind.token(PLAN_SEQ).is_some() {
        update(&writer).expect("the retry");
    }
    drop(writer);
    let later = Supertable::open(opts()).expect("open");
    let given_up = gives_up && matches!(crash, KilledBefore::Publish);
    assert_eq!(
        sql_row_count(&later, ALL_ROWS),
        SEEDED_TITLES.len(),
        "{cell}"
    );
    assert_eq!(rows_titled(&later, SEEDED_TITLES[1]), 1, "{cell}");
    assert_eq!(
        (
            rows_titled(&later, SEEDED_TITLES[0]),
            rows_titled(&later, UPDATED_TITLE)
        ),
        if given_up { (1, 0) } else { (0, 1) },
        "{cell}"
    );
}

/// [`run_crash_cell`] over every token kind, crash point, and stale-handle
/// lag up to [`MAX_LAG`], with and without the writer giving the update up
/// (only a numbered token can be given up, and only from one commit on).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn every_crash_point_leaves_one_version_of_each_row() {
    for kind in [
        TokenKind::Untokened,
        TokenKind::Key,
        TokenKind::Sequence,
        TokenKind::Fence,
    ] {
        for crash in [
            KilledBefore::Publish,
            KilledBefore::Retire,
            KilledBefore::Record,
        ] {
            for lag in 0..=MAX_LAG {
                let numbered = matches!(kind, TokenKind::Sequence | TokenKind::Fence);
                for gives_up in [false, true] {
                    if gives_up && !(numbered && lag > 0) {
                        continue;
                    }
                    run_crash_cell(kind, crash, lag, gives_up).await;
                }
            }
        }
    }
}

/// Fence token `epoch`/`seq` of [`HANDOVER_SCOPE`].
fn handover_fence(epoch: u32, seq: u32) -> Option<IdempotencyToken<'static>> {
    Some(IdempotencyToken::Fence {
        scope: HANDOVER_SCOPE,
        epoch,
        seq,
    })
}

/// Writer A, at [`OLD_EPOCH`], starts an update of [`SEEDED_TITLES`]' first
/// row to [`UPDATED_TITLE`] and is cut off where its replacement superfile
/// would publish: the write fails, as for a writer paused there and replaced
/// before it resumes. Its plan is left with the live lease of an owner that
/// is gone. Returns the table's storage.
async fn writer_a_cut_off_before_publish(dir: &TempDir) -> Arc<dyn StorageProvider> {
    let local: Arc<dyn StorageProvider> =
        Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
    let faults = FaultStorage::wrap(local);
    let storage: Arc<dyn StorageProvider> = Arc::<FaultStorage>::clone(&faults);
    let a = seeded_table(&storage);
    a.inner().unfinished_wals.hold_background_retry();
    a.commit_staged_idempotent(&[], handover_fence(OLD_EPOCH, BARRIER_SEQ))
        .expect("writer A takes the scope");
    faults.fail(FaultOp::PutAtomic, DATA_PREFIX, SIDECAR_FAULTS);
    a.update_idempotent(
        col("title").eq(lit(SEEDED_TITLES[0])),
        &build_title_batch(&[UPDATED_TITLE]),
        handover_fence(OLD_EPOCH, PLAN_SEQ),
    )
    .expect_err("writer A is cut off before its rows publish");
    faults.clear();
    let ws = WalStore::new(Arc::clone(&storage));
    let wal_ids = ws.list_wal_ids().await.expect("list");
    assert_eq!(wal_ids.len(), 1);
    set_lease(&ws, wal_ids[0], dead_owners_lease()).await;
    storage
}

/// How many versions of [`SEEDED_TITLES`]' first row `st` shows: its old
/// title, writer A's [`UPDATED_TITLE`], or writer B's [`NEWER_TITLE`].
fn versions_of_first_row(st: &Supertable) -> (usize, usize, usize) {
    (
        rows_titled(st, SEEDED_TITLES[0]),
        rows_titled(st, UPDATED_TITLE),
        rows_titled(st, NEWER_TITLE),
    )
}

/// A fenced writer cut off before its update publishes must leave no
/// tombstone bit behind. Writer A is cut off there; writer B takes the scope
/// over (the takeover drops A's unpublished plan) and stamps the same
/// superfile by deleting the other row. Had A landed its old row's bit
/// before publishing, nothing would ever publish A's replacement, and that
/// stamp would retire the acked old row for good: the row would vanish.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_replaced_writers_unpublished_update_hides_no_row() {
    let dir = TempDir::new().expect("tempdir");
    let storage = writer_a_cut_off_before_publish(&dir).await;
    let opts = || default_supertable_options().with_storage(Arc::clone(&storage));

    let b = Supertable::open(opts()).expect("writer B opens the table");
    b.commit_staged_idempotent(&[], handover_fence(NEW_EPOCH, BARRIER_SEQ))
        .expect("writer B takes the scope over");
    let ws = WalStore::new(Arc::clone(&storage));
    assert!(
        ws.list_wal_ids().await.expect("list").is_empty(),
        "the takeover dropped writer A's unpublished plan"
    );
    b.delete_idempotent(
        col("title").eq(lit(SEEDED_TITLES[1])),
        handover_fence(NEW_EPOCH, LATER_SEQ),
    )
    .expect("writer B deletes the other row, stamping the superfile");
    drop(b);

    let later = Supertable::open(opts()).expect("a later open");
    assert_eq!(
        versions_of_first_row(&later),
        (1, 0, 0),
        "the acked old version stays, the cut-off update never lands"
    );
    assert_eq!(rows_titled(&later, SEEDED_TITLES[1]), 0);
}

/// The same cut-off writer A, and writer B taking over and then updating
/// the row to [`NEWER_TITLE`], after a delete of the other row that stamps
/// the superfile. B must find the row A left: had A landed its old row's
/// bit, that stamp would make B's reads see the row gone, B's update would
/// match nothing, and the row would vanish; had the takeover finished A's
/// update instead, A's version would land beside or over B's. Exactly B's
/// version remains, also after a later open's sweep.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_takeover_update_replaces_the_row_a_cut_off_writer_left() {
    let dir = TempDir::new().expect("tempdir");
    let storage = writer_a_cut_off_before_publish(&dir).await;
    let opts = || default_supertable_options().with_storage(Arc::clone(&storage));

    let b = Supertable::open(opts()).expect("writer B opens the table");
    b.commit_staged_idempotent(&[], handover_fence(NEW_EPOCH, BARRIER_SEQ))
        .expect("writer B takes the scope over");
    b.delete_idempotent(
        col("title").eq(lit(SEEDED_TITLES[1])),
        handover_fence(NEW_EPOCH, PLAN_SEQ),
    )
    .expect("writer B deletes the other row, stamping the superfile");
    let stats = b
        .update_idempotent(
            col("title").eq(lit(SEEDED_TITLES[0])),
            &build_title_batch(&[NEWER_TITLE]),
            handover_fence(NEW_EPOCH, LATER_SEQ),
        )
        .expect("writer B updates the row");
    assert_eq!(stats.matched(), 1, "writer B's update finds the row");
    assert_eq!(versions_of_first_row(&b), (0, 0, 1));
    drop(b);

    let later = Supertable::open(opts()).expect("a later open");
    later
        .run_recovery_sweep_once()
        .await
        .expect("a later sweep");
    assert_eq!(
        versions_of_first_row(&later),
        (0, 0, 1),
        "only writer B's version: nothing of A's update lands, nothing vanishes"
    );
    assert_eq!(rows_titled(&later, SEEDED_TITLES[1]), 0);
}

/// What an update under a fence token pays for publishing before it retires
/// (see `pipeline::publishes_before_retiring`): between its append and the
/// stamp that retires its old row, a read sees the old row beside the new
/// one. Here that window is held open by failing the sidecar writes after
/// the append; the sweep that finishes the update closes it. An update with
/// no token never shows both (its bits land before its append).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_fenced_update_shows_both_versions_only_until_it_retires_the_old() {
    let dir = TempDir::new().expect("tempdir");
    let local: Arc<dyn StorageProvider> =
        Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
    let faults = FaultStorage::wrap(local);
    let storage: Arc<dyn StorageProvider> = Arc::<FaultStorage>::clone(&faults);
    let st = seeded_table(&storage);
    st.inner().unfinished_wals.hold_background_retry();
    faults.fail_with(
        FaultKind::Precondition,
        FaultOp::PutIfMatch,
        TOMBSTONES_SUFFIX,
        SIDECAR_FAULTS,
    );
    st.update_idempotent(
        col("title").eq(lit(SEEDED_TITLES[0])),
        &build_title_batch(&[UPDATED_TITLE]),
        handover_fence(OLD_EPOCH, PLAN_SEQ),
    )
    .expect_err("the old row's bit never lands");
    faults.clear();
    assert_eq!(
        (
            rows_titled(&st, SEEDED_TITLES[0]),
            rows_titled(&st, UPDATED_TITLE)
        ),
        (1, 1),
        "the window: the replacement is published, the old row not yet retired"
    );

    let ws = WalStore::new(Arc::clone(&storage));
    let wal_ids = ws.list_wal_ids().await.expect("list");
    assert_eq!(wal_ids.len(), 1);
    set_lease(&ws, wal_ids[0], None).await;
    st.run_recovery_sweep_once().await.expect("sweep");
    assert_eq!(
        (
            rows_titled(&st, SEEDED_TITLES[0]),
            rows_titled(&st, UPDATED_TITLE)
        ),
        (0, 1),
        "closed once the update retires its old row"
    );
    assert_eq!(sql_row_count(&st, ALL_ROWS), SEEDED_TITLES.len());
}
