// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! Compact + GC integration test.
//!
//! Verifies the full lifecycle:
//! 1. Multiple commits produce multiple superfiles on disk.
//! 2. BM25 queries return expected hits.
//! 3. Compaction merges the superfiles into one; stale files remain
//!    on disk until GC runs.
//! 4. GC (safety_gap = 0) deletes stale objects; only live files remain.
//! 5. Data remains fully queryable after GC.
//! 6. GC drops the disk-cache copy of every superfile it deletes.

#![deny(clippy::unwrap_used)]

use std::{
    path::{Path, PathBuf},
    sync::Arc,
    time::Duration,
};

use arrow_array::{
    Array, ArrayRef, FixedSizeListArray, Float32Array, LargeStringArray, RecordBatch,
};
use arrow_schema::{DataType, Field, Schema};
use chrono::{Duration as ChronoDuration, Utc};
use datafusion::prelude::{Expr, col, lit};
use infino::{
    Bm25SearchOptions, CompactionSettings, GcSettings, OptimizeOptions, OptimizeSteps,
    config::CrcVerification,
    superfile::{
        builder::FtsConfig, format::footer::read_kv_metadata, fts::reader::BoolMode,
        vector::rerank_codec::RerankCodec,
    },
    supertable::{
        Supertable, SupertableOptions,
        reader_cache::{ColdFetchMode, DiskCacheConfig, DiskCacheStore, LruPolicy},
        storage::{LocalFsStorageProvider, StorageProvider},
        wal::{
            persistence::WalStore,
            state_doc::{
                OpKind, RowId, SCHEMA_VERSION, TombstoneEntry, TombstoneOutcome, WalId, WalState,
                WalStateDoc,
            },
        },
    },
    test_helpers::{
        build_title_batch, default_supertable_options, default_vector_config,
        fault_storage::FaultStorage,
    },
};
use tempfile::TempDir;
use uuid::Uuid;

const TOP_K: usize = 10;
/// Disk-cache budget for the drop-through tests: large enough that eviction
/// never fires, so anything missing from the cache was dropped by gc.
const CACHE_BUDGET_BYTES: u64 = 1 << 30;

/// The compaction target of [`small_optimize_opts`], in MiB.
const SMALL_TARGET_MB: u64 = 1;

fn small_optimize_opts() -> OptimizeOptions {
    OptimizeOptions::compact(CompactionSettings {
        target_superfile_size_mb: SMALL_TARGET_MB,
        min_fill_percent: 1,
        ..CompactionSettings::default()
    })
}

fn count_dir(dir: &std::path::Path) -> usize {
    std::fs::read_dir(dir)
        .expect("readdir")
        .filter_map(|e| e.ok())
        .count()
}

/// Count tombstone sidecar objects only. LocalFS `put_if_match` drops an
/// advisory `superfiles/.lock` next to them; a raw directory count would
/// treat that lock as a sidecar and flake the post-optimize assertion.
fn count_tombstone_sidecars(dir: &std::path::Path) -> usize {
    std::fs::read_dir(dir)
        .expect("readdir")
        .filter_map(|e| e.ok())
        .filter(|e| e.path().extension().is_some_and(|ext| ext == "tombstones"))
        .count()
}

fn commit_titles(st: &Supertable, titles: &[&str]) {
    let mut w = st.writer().expect("writer");
    w.append(&build_title_batch(titles)).expect("append");
    w.commit().expect("commit");
}

/// Compaction packs superfiles by their smallest id, so the superfiles an
/// optimize leaves keep the disjoint, ordered id ranges ingest gave their
/// inputs — what lets a ranked query settle a tie at the k-th score by id
/// before opening. Enough commits to fill several outputs at the target.
#[test]
fn optimize_leaves_superfile_id_ranges_disjoint_and_in_order() {
    const COMMITS: usize = 40;
    const TITLES_PER_COMMIT: usize = 1_000;
    const WORDS_PER_TITLE: usize = 12;
    let dir = TempDir::new().expect("tempdir");
    let storage: Arc<dyn StorageProvider> =
        Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
    let st = Supertable::create(default_supertable_options().with_storage(Arc::clone(&storage)))
        .expect("create");
    // Titles of pseudo-random words, so the superfiles do not compress to
    // nothing and the optimize has several outputs to cut.
    let mut next = infino::test_helpers::xorshift(0x9E37_79B9_7F4A_7C15);
    for _ in 0..COMMITS {
        let titles: Vec<String> = (0..TITLES_PER_COMMIT)
            .map(|_| {
                (0..WORDS_PER_TITLE)
                    .map(|_| format!("w{}", next() % 50_000))
                    .collect::<Vec<_>>()
                    .join(" ")
            })
            .collect();
        let refs: Vec<&str> = titles.iter().map(String::as_str).collect();
        commit_titles(&st, &refs);
    }
    let ranges = |st: &Supertable| -> Vec<(i128, i128)> {
        let reader = st.reader().expect("reader");
        let mut v: Vec<(i128, i128)> = reader
            .manifest()
            .superfiles
            .iter()
            .filter(|e| e.n_docs > 0)
            .map(|e| (e.id_min, e.id_max))
            .collect();
        v.sort_unstable();
        v
    };
    let before = ranges(&st);
    assert_eq!(before.len(), COMMITS);
    assert!(
        before.windows(2).all(|w| w[0].1 < w[1].0),
        "ingest gives disjoint, ascending ranges: {before:?}"
    );
    st.optimize(&small_optimize_opts()).expect("optimize");
    let after = ranges(&st);
    assert!(
        after.len() > 1 && after.len() < COMMITS,
        "several outputs, fewer than the inputs: {}",
        after.len()
    );
    assert!(
        after.windows(2).all(|w| w[0].1 < w[1].0),
        "the outputs' ranges stay disjoint and ascending: {after:?}"
    );
    // Ids are minted with gaps between commits, so the outputs cover the
    // inputs' span rather than a dense count: the first output starts where
    // the first input did and the last ends where the last input did.
    assert_eq!(
        after.first().map(|r| r.0),
        before.first().map(|r| r.0),
        "the first output starts where the first input did"
    );
    assert_eq!(
        after.last().map(|r| r.1),
        before.last().map(|r| r.1),
        "the last output ends where the last input did"
    );
}

#[test]
fn optimize_merges_superfiles_another_handle_committed() {
    const COMMITS: usize = 10;
    let dir = TempDir::new().expect("tempdir");
    let storage: Arc<dyn StorageProvider> =
        Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
    let options = || default_supertable_options().with_storage(Arc::clone(&storage));
    let held = Supertable::create(options()).expect("create");
    let other = Supertable::open(options()).expect("open");
    for commit in 0..COMMITS {
        let marker = format!("marker{commit}");
        commit_titles(&other, &[&marker, "filler one", "filler two"]);
    }

    held.optimize(&small_optimize_opts()).expect("optimize");

    let fresh = Supertable::open(options()).expect("open");
    assert!(fresh.reader().expect("reader").n_superfiles() < COMMITS);
}

#[test]
fn compact_then_gc_removes_stale_files_and_preserves_queries() {
    let dir = TempDir::new().expect("tempdir");
    let storage: Arc<dyn StorageProvider> =
        Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
    let st = Supertable::create(default_supertable_options().with_storage(Arc::clone(&storage)))
        .expect("create");

    // Ten commits so combined live_bytes exceed the compaction floor (~10 KiB).
    // Each commit is a unique first-word marker for post-GC query verification.
    let markers = [
        "alphatoken",
        "betatoken",
        "gammatoken",
        "deltatoken",
        "epsilontoken",
        "zetatoken",
        "etatoken",
        "thetatoken",
        "iotatoken",
        "kappatoken",
    ];
    for m in &markers {
        // Two filler docs alongside the unique marker so superfiles are
        // large enough to reach the compaction floor (~10 KiB combined).
        commit_titles(
            &st,
            &[&format!("{m} marker"), "filler alpha", "filler bravo"],
        );
    }

    let n_commits = markers.len();
    let data_dir = dir.path().join("data");
    let manifest_dir = dir.path().join("manifest");

    assert_eq!(
        count_dir(&data_dir),
        n_commits,
        "one superfile per commit before compact"
    );
    // One manifest per commit, plus the empty manifest `create` published
    // (manifest_id 0) before the first append.
    assert_eq!(
        count_dir(&manifest_dir),
        n_commits + 1,
        "one manifest per commit, plus create's empty manifest, before compact"
    );

    let r = st.reader().expect("reader");
    assert_eq!(r.n_superfiles(), n_commits);
    assert_eq!(r.n_docs_total(), (n_commits * 3) as u64);

    // Spot-check three markers are queryable.
    assert_eq!(
        r.bm25_hits(
            "title",
            "alphatoken",
            TOP_K,
            Bm25SearchOptions::new().with_mode(BoolMode::Or)
        )
        .expect("query alpha")
        .len(),
        1
    );
    assert_eq!(
        r.bm25_hits(
            "title",
            "kappatoken",
            TOP_K,
            Bm25SearchOptions::new().with_mode(BoolMode::Or)
        )
        .expect("query kappa")
        .len(),
        1
    );

    // Compact: all 10 superfiles merge into one (or a small number).
    st.optimize(&small_optimize_opts()).expect("optimize");

    let r = st.reader().expect("reader");
    let n_after_compact = r.n_superfiles();
    assert!(
        n_after_compact < n_commits,
        "superfile count must decrease after compaction: got {n_after_compact}"
    );
    assert_eq!(
        r.n_docs_total(),
        (n_commits * 3) as u64,
        "doc count preserved after compact"
    );

    // Stale superfiles still on disk before GC (old + new compacted).
    assert!(
        count_dir(&data_dir) > n_after_compact,
        "stale superfiles must still be on disk before GC"
    );

    // GC with zero safety gap — every non-live file is eligible.
    let report = st.gc(Duration::ZERO).expect("gc");
    assert!(report.objects_deleted > 0, "GC must delete stale objects");
    assert_eq!(report.delete_errors, 0, "no delete errors");

    // Only the compacted superfile(s) survive in data/.
    assert_eq!(
        count_dir(&data_dir),
        n_after_compact,
        "only compacted superfiles remain after GC"
    );
    // Only the current manifest survives.
    assert_eq!(
        count_dir(&manifest_dir),
        1,
        "only current manifest remains after GC"
    );

    // All markers still queryable after GC.
    let r = st.reader().expect("reader");
    for m in &markers {
        assert_eq!(
            r.bm25_hits(
                "title",
                m,
                TOP_K,
                Bm25SearchOptions::new().with_mode(BoolMode::Or)
            )
            .expect("query after gc")
            .len(),
            1,
            "marker {m} not found after GC"
        );
    }
}

#[test]
fn gc_reaps_tombstone_sidecar_for_merged_away_superfile() {
    let dir = TempDir::new().expect("tempdir");
    let storage: Arc<dyn StorageProvider> =
        Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
    let st = Supertable::create(default_supertable_options().with_storage(Arc::clone(&storage)))
        .expect("create");

    let markers = [
        "alphatoken",
        "betatoken",
        "gammatoken",
        "deltatoken",
        "epsilontoken",
        "zetatoken",
        "etatoken",
        "thetatoken",
        "iotatoken",
        "kappatoken",
    ];
    for m in &markers {
        commit_titles(
            &st,
            &[&format!("{m} marker"), "filler alpha", "filler bravo"],
        );
    }

    let mut w = st.writer().expect("writer");
    let predicate: Expr = col("title").eq(lit("alphatoken marker"));
    let pending = w.delete(predicate).expect("delete");
    assert_eq!(pending.matched, 1);
    w.commit().expect("commit delete");
    drop(w);

    let superfiles_dir = dir.path().join("superfiles");
    assert_eq!(
        count_tombstone_sidecars(&superfiles_dir),
        1,
        "delete writes exactly one tombstone sidecar"
    );

    st.optimize(&small_optimize_opts()).expect("optimize");
    // Compaction seals every input's sidecar (even untouched ones), so all
    // 10 input superfiles now have a `.tombstones` file, all orphaned since
    // none of those superfiles are in the manifest anymore.
    assert_eq!(
        count_tombstone_sidecars(&superfiles_dir),
        markers.len(),
        "sidecars for merged-away superfiles aren't reaped yet: \
         optimize's default gc safety gap is 24h"
    );

    let report = st.gc(Duration::ZERO).expect("gc");
    assert!(
        report.objects_deleted > 0,
        "gc must delete the orphaned sidecars"
    );
    assert_eq!(
        count_tombstone_sidecars(&superfiles_dir),
        0,
        "orphaned tombstone sidecars reaped once their superfiles are gone from the manifest"
    );

    let r = st.reader().expect("reader");
    assert_eq!(
        r.bm25_hits(
            "title",
            "alphatoken",
            TOP_K,
            Bm25SearchOptions::new().with_mode(BoolMode::Or)
        )
        .expect("query alpha after gc")
        .len(),
        0,
        "deleted row stays gone"
    );
    for m in &markers[1..] {
        assert_eq!(
            r.bm25_hits(
                "title",
                m,
                TOP_K,
                Bm25SearchOptions::new().with_mode(BoolMode::Or)
            )
            .expect("query after gc")
            .len(),
            1,
            "marker {m} not found after GC"
        );
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn optimize_reaps_completed_wal_past_grace() {
    let dir = TempDir::new().expect("tempdir");
    let storage: Arc<dyn StorageProvider> =
        Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
    let st = Supertable::create(default_supertable_options().with_storage(Arc::clone(&storage)))
        .expect("create");

    commit_titles(&st, &["alpha", "bravo"]);

    let ws = WalStore::new(Arc::clone(&storage));
    let leftover = WalStateDoc {
        wal_id: WalId(1),
        schema_version: SCHEMA_VERSION,
        op_kind: OpKind::Delete,
        state: WalState::Complete,
        created_at: Utc::now() - ChronoDuration::minutes(10),
        lease: None,
        predicate_repr: "leftover from a crashed inline cleanup".into(),
        target_ids: vec![RowId(1)],
        new_row_count: None,
        new_row_content_hash: None,
        preallocated_superfile_id: None,
        minted_id_spans: Vec::new(),
        tombstone_progress: vec![TombstoneEntry {
            target_id: RowId(1),
            outcome: TombstoneOutcome::NotFound,
            tombstoned_in_superfile: None,
        }],
        schema_id: None,
        idempotency_token: None,
    };
    ws.create(&leftover).await.expect("seed leftover wal");

    let wal_dir = dir.path().join("wal").join("mutations");
    assert_eq!(count_dir(&wal_dir), 1, "leftover wal state doc seeded");

    st.optimize(&small_optimize_opts()).expect("optimize");

    assert_eq!(
        count_dir(&wal_dir),
        0,
        "optimize must reap a completed wal past its grace window"
    );
}

#[test]
fn optimize_honors_overridden_gc_safety_gap() {
    let dir = TempDir::new().expect("tempdir");
    let storage: Arc<dyn StorageProvider> =
        Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
    let st = Supertable::create(default_supertable_options().with_storage(Arc::clone(&storage)))
        .expect("create");

    // Ten commits so combined live_bytes clear the compaction floor, same
    // as `compact_then_gc_removes_stale_files_and_preserves_queries`.
    let markers = [
        "alphatoken",
        "betatoken",
        "gammatoken",
        "deltatoken",
        "epsilontoken",
        "zetatoken",
        "etatoken",
        "thetatoken",
        "iotatoken",
        "kappatoken",
    ];
    for m in &markers {
        commit_titles(
            &st,
            &[&format!("{m} marker"), "filler alpha", "filler bravo"],
        );
    }

    let data_dir = dir.path().join("data");
    let n_commits = count_dir(&data_dir);

    // Default gc_safety_gap (1 day): the stale pre-compaction superfiles
    // were just written, so optimize()'s bundled gc sweep must not touch
    // them, even though compaction ran and left them orphaned.
    st.optimize(&small_optimize_opts())
        .expect("optimize with default gc_safety_gap");
    let n_after_compact = st.reader().expect("reader").n_superfiles();
    assert!(
        n_after_compact < n_commits,
        "compaction must have merged the ten commits into fewer superfiles"
    );
    assert_eq!(
        count_dir(&data_dir),
        n_commits + n_after_compact,
        "default gc_safety_gap must keep freshly orphaned superfiles on disk \
         alongside the newly compacted ones"
    );

    // Zeroing gc_safety_gap on the same table now reclaims them in the
    // same optimize() call, with no separate st.gc() needed.
    let opts = OptimizeOptions::compact(CompactionSettings {
        target_superfile_size_mb: 1,
        min_fill_percent: 1,
        ..CompactionSettings::default()
    })
    .with_gc(GcSettings::default().with_safety_gap(Duration::ZERO));

    // With the gc step off, nothing is reclaimed even at a zero gap.
    let mut no_gc = OptimizeSteps::default();
    no_gc.gc = false;
    st.optimize(&opts.clone().with_steps(no_gc))
        .expect("optimize with gc off");
    assert_eq!(
        count_dir(&data_dir),
        n_commits + n_after_compact,
        "gc step off must keep the orphaned superfiles"
    );

    st.optimize(&opts).expect("optimize with gc safety_gap=0");

    let r = st.reader().expect("reader");
    assert_eq!(
        count_dir(&data_dir),
        r.n_superfiles(),
        "gc_safety_gap=0 must reclaim every orphaned superfile down to the live set"
    );
}

/// The disk cache every test here attaches: a budget wide enough for its
/// files, hybrid cold fetches, and mmap promotion at once.
fn merge_cache_config(cache_root: &Path) -> DiskCacheConfig {
    DiskCacheConfig {
        cache_root: cache_root.to_path_buf(),
        disk_budget_bytes: CACHE_BUDGET_BYTES,
        cold_fetch_mode: ColdFetchMode::HybridWithPrefetch,
        mmap_cold_threshold_secs: 0,
        mmap_sweep_interval_secs: 0,
        eviction: Box::new(LruPolicy::new()),
        ..Default::default()
    }
}

/// A disk cache over `storage` under `cfg`, pinning nothing.
fn cache_store(storage: &Arc<dyn StorageProvider>, cfg: DiskCacheConfig) -> Arc<DiskCacheStore> {
    DiskCacheStore::new_unpinned(Arc::clone(storage), cfg).expect("cache")
}

/// A table wired to its own disk cache, the shape both drop-through tests need:
/// commits warm-fill this cache, so gc has copies to drop.
fn table_with_disk_cache(
    options: SupertableOptions,
    storage: Arc<dyn StorageProvider>,
    cache_root: &Path,
) -> (Supertable, Arc<DiskCacheStore>) {
    let cache = cache_store(&storage, merge_cache_config(cache_root));
    let table = Supertable::create(
        options
            .with_storage(storage)
            .with_disk_cache(Arc::clone(&cache)),
    )
    .expect("create");
    (table, cache)
}

/// Count promoted superfile copies in a disk-cache root (ignores `.tmp`
/// in-flight files and block sidecars).
fn count_cached_superfiles(dir: &Path) -> usize {
    std::fs::read_dir(dir)
        .expect("readdir cache")
        .filter_map(|e| e.ok())
        .filter(|e| e.file_name().to_string_lossy().ends_with(".sf.parquet"))
        .count()
}

#[test]
fn gc_drops_disk_cache_copies_of_deleted_superfiles() {
    // 1. Ten commits warm-fill the cache with the superfiles they publish.
    // 2. Compaction supersedes those superfiles; GC deletes them from storage.
    // 3. The cache must end up holding no more than the live set, not dead
    //    copies waiting on budget pressure.
    let dir = TempDir::new().expect("tempdir");
    let cache_dir = TempDir::new().expect("cache tempdir");
    let storage: Arc<dyn StorageProvider> =
        Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
    let (st, cache) =
        table_with_disk_cache(default_supertable_options(), storage, cache_dir.path());

    for i in 0..10 {
        let t1 = format!("cache doc alpha {i}");
        let t2 = format!("cache doc beta {i}");
        commit_titles(&st, &[t1.as_str(), t2.as_str()]);
    }
    let cached_before = count_cached_superfiles(cache_dir.path());
    assert!(
        cached_before >= 10,
        "writer warm-inserts each commit's superfiles: {cached_before}"
    );

    st.optimize(&small_optimize_opts()).expect("optimize");
    let report = st.gc(Duration::ZERO).expect("gc");
    assert!(report.objects_deleted > 0, "superseded fragments reclaimed");

    // Cache converged: dead copies dropped alongside their storage objects,
    // live superfiles (and only those) may remain cached.
    let data_dir = dir.path().join("data");
    let cached_after = count_cached_superfiles(cache_dir.path());
    assert!(
        cached_after <= count_dir(&data_dir),
        "cache holds no more superfiles than storage: {cached_after} vs {}",
        count_dir(&data_dir)
    );
    assert!(
        cache.stats().n_gc_drops > 0,
        "drops are visible in cache stats"
    );

    // Data still fully queryable through the converged cache.
    let hits = st
        .bm25_search(
            "title",
            "alpha",
            TOP_K,
            Bm25SearchOptions::new().with_mode(BoolMode::Or),
            None,
        )
        .expect("bm25 after gc");
    assert!(!hits.is_empty(), "queries survive the drop-through");
}

/// Dimension for the hidden-index fixture; matches `default_vector_config`.
const HIDDEN_DIM: usize = 16;
/// Random-rotation seed for the fixture's vector index.
const HIDDEN_ROT_SEED: u64 = 37;
/// Commit + drain rounds. A cell whose newer shards hold half of what its
/// largest one does is merged whole, so two equal rounds already leave
/// superseded inputs for gc to reclaim.
const HIDDEN_ROUNDS: usize = 3;

fn hidden_vector_options() -> SupertableOptions {
    let schema = Arc::new(Schema::new(vec![
        Field::new("title", DataType::LargeUtf8, false),
        Field::new(
            "emb",
            DataType::FixedSizeList(
                Arc::new(Field::new("item", DataType::Float32, false)),
                HIDDEN_DIM as i32,
            ),
            false,
        ),
    ]));
    // Use the engine-default rerank codec (what catalog-created tables get);
    // `default_vector_config` still hands out the legacy Fp32 codec, which no
    // production path writes.
    let mut vector_config = default_vector_config("emb", HIDDEN_ROT_SEED);
    vector_config.rerank_codec = RerankCodec::default();
    SupertableOptions::new(schema, vec![FtsConfig::new("title")], vec![vector_config])
        .expect("valid options")
}

/// One-hot rows: doc `i` points at dim `i`, so every round lands in the same
/// cells and the hidden index accumulates shards there.
fn hidden_batch(schema: Arc<Schema>, round: usize) -> RecordBatch {
    let titles: Vec<String> = (0..HIDDEN_DIM)
        .map(|i| format!("hidden doc {round} {i}"))
        .collect();
    let mut flat = Vec::<f32>::with_capacity(HIDDEN_DIM * HIDDEN_DIM);
    for i in 0..HIDDEN_DIM {
        for d in 0..HIDDEN_DIM {
            flat.push(if d == i { 1.0 } else { 0.0 });
        }
    }
    let item = Arc::new(Field::new("item", DataType::Float32, false));
    let embeddings = FixedSizeListArray::try_new(
        item,
        HIDDEN_DIM as i32,
        Arc::new(Float32Array::from(flat)),
        None,
    )
    .expect("fixed list");
    let cols: Vec<ArrayRef> = vec![
        Arc::new(LargeStringArray::from(
            titles.iter().map(String::as_str).collect::<Vec<_>>(),
        )),
        Arc::new(embeddings),
    ];
    RecordBatch::try_new(schema, cols).expect("batch")
}

#[test]
fn gc_on_the_hidden_vector_index_drops_its_cache_copies() {
    // The hidden vector index shares the user table's cache but sweeps through
    // its own prefixed storage provider, so it needs its own proof:
    // 1. Each round commits rows and drains them into hidden cells, so a cell
    //    accumulates shards across rounds. The explicit drain matters: without
    //    it the whole corpus drains in one pass and nothing is superseded.
    // 2. Compaction merges each cell, grown enough by the equal rounds.
    // 3. The hidden GC deletes the superseded shards, and must drop their cache
    //    copies. Counted after the user sweep, so the drops are its own.
    let dir = TempDir::new().expect("tempdir");
    let cache_dir = TempDir::new().expect("cache tempdir");
    let storage: Arc<dyn StorageProvider> =
        Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
    let (st, cache) = table_with_disk_cache(hidden_vector_options(), storage, cache_dir.path());

    // Drain per round so each round adds its own shards to the same cells;
    // without the explicit drain the whole corpus lands in one pass and
    // nothing is ever superseded.
    let schema = st.options().schema.clone();
    for round in 0..HIDDEN_ROUNDS {
        let mut w = st.writer().expect("writer");
        w.append(&hidden_batch(Arc::clone(&schema), round))
            .expect("append");
        w.commit().expect("commit");
        drop(w);
        st.drain_vectors_to_cells_sync().expect("drain");
    }

    let prefix = st
        .vector_index_storage_prefix()
        .expect("hidden prefix")
        .to_owned();
    let hidden_data = dir.path().join(&prefix).join("data");
    let hidden_before = count_dir(&hidden_data);

    // Compact both tables, then sweep the user table first so anything the
    // hidden sweep drops is attributable to it alone.
    st.optimize(&small_optimize_opts()).expect("optimize");
    st.gc(Duration::ZERO).expect("user gc");
    let drops_before_hidden = cache.stats().n_gc_drops;

    let hidden = st.vector_index_table().expect("hidden index table");
    let hidden_report = hidden.gc(Duration::ZERO).expect("hidden gc");
    assert!(
        count_dir(&hidden_data) < hidden_before,
        "hidden compaction + gc must reclaim superseded shards ({} -> {})",
        hidden_before,
        count_dir(&hidden_data)
    );
    assert!(
        hidden_report.objects_deleted > 0,
        "hidden objects reclaimed"
    );
    assert!(
        cache.stats().n_gc_drops > drops_before_hidden,
        "the hidden sweep must drop its own cache copies (before={drops_before_hidden}, after={})",
        cache.stats().n_gc_drops
    );
}

/// One replacement row for the update regression below: `title` plus a
/// one-hot vector pointing at `hot_dim`, matching [`hidden_batch`]'s shape.
fn hidden_row(schema: Arc<Schema>, title: &str, hot_dim: usize) -> RecordBatch {
    let mut flat = vec![0.0_f32; HIDDEN_DIM];
    flat[hot_dim] = 1.0;
    let item = Arc::new(Field::new("item", DataType::Float32, false));
    let embedding = FixedSizeListArray::try_new(
        item,
        HIDDEN_DIM as i32,
        Arc::new(Float32Array::from(flat)),
        None,
    )
    .expect("fixed list");
    let cols: Vec<ArrayRef> = vec![
        Arc::new(LargeStringArray::from(vec![title])),
        Arc::new(embedding),
    ];
    RecordBatch::try_new(schema, cols).expect("batch")
}

/// Merge-qualifying settings for the mixed-layout regression below: the
/// count leg (two superfiles) must fire on its own, because the drained side
/// holds one cell-packed base plus one tiny staging replacement file — far
/// below any byte floor.
fn mixed_layout_optimize_opts() -> OptimizeOptions {
    OptimizeOptions::compact(CompactionSettings {
        target_superfile_size_mb: 1,
        min_fill_percent: 1,
        min_superfiles_for_merge: 2,
        ..CompactionSettings::default()
    })
}

/// Regression: `optimize()` after an `update` on a drained vector table must
/// not fail.
///
/// A vector commit packs its superfiles' IVF subsections per cell behind a
/// cell directory (`commit_shards_via_drain`), but an update's WAL append
/// phase still builds its replacement superfile with the plain
/// `SuperfileBuilder` — one unpacked IVF subsection, no cell directory.
/// `optimize()` drains the update commit before compacting, which moves the
/// replacement superfile to the drained side of the compaction split — into
/// the same merge job as the packed base. The merge kind is picked from the
/// first input only, so the mixed job routes everything into the per-cell
/// merge path, which fails closed on the unpacked input
/// ("build_from_multi_cell_sq8_ivf_readers requires multi-cell inputs") and
/// takes the whole `optimize()` down with it.
#[test]
fn optimize_after_update_on_a_drained_vector_table_succeeds() {
    let dir = TempDir::new().expect("tempdir");
    let storage: Arc<dyn StorageProvider> =
        Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
    let st = Supertable::create(hidden_vector_options().with_storage(Arc::clone(&storage)))
        .expect("create");

    // One commit of 32 one-hot rows -> cell-packed user superfiles.
    let schema = st.options().schema.clone();
    {
        let mut w = st.writer().expect("writer");
        w.append(&hidden_batch(Arc::clone(&schema), 0))
            .expect("append");
        w.append(&hidden_batch(Arc::clone(&schema), 1))
            .expect("append");
        w.commit().expect("commit");
    }
    st.drain_vectors_to_cells_sync().expect("drain");

    // Update one row: the replacement superfile is staging-layout.
    let stats = st
        .update(
            col("title").eq(lit("hidden doc 0 3")),
            &hidden_row(Arc::clone(&schema), "updated doc 3", 3),
        )
        .expect("update");
    assert_eq!(stats.matched(), 1);
    assert_eq!(stats.n_tombstoned(), 1);

    st.optimize(&mixed_layout_optimize_opts())
        .expect("optimize after update on a drained vector table");

    // The table stays intact and queryable: same row count, the replacement
    // row visible, the replaced row gone.
    let titles: Vec<String> = st
        .reader()
        .expect("reader")
        .query_sql("SELECT title FROM supertable")
        .expect("sql")
        .iter()
        .flat_map(|batch| {
            let col = batch
                .column(0)
                .as_any()
                .downcast_ref::<LargeStringArray>()
                .expect("title column");
            (0..col.len())
                .map(|i| col.value(i).to_owned())
                .collect::<Vec<_>>()
        })
        .collect();
    assert_eq!(
        titles.len(),
        2 * HIDDEN_DIM,
        "update preserves the row count"
    );
    assert!(
        titles.iter().any(|t| t == "updated doc 3"),
        "replacement row visible after optimize"
    );
    assert!(
        titles.iter().all(|t| t != "hidden doc 0 3"),
        "replaced row gone after optimize"
    );
}

/// Bytes back from the vector blob's end to flip, in a region the superfile's
/// own checksums cover.
const CORRUPT_AT_VEC_TAIL: usize = 16;

/// Superfiles in a storage root, by path.
fn superfile_paths_under(root: &Path) -> Vec<PathBuf> {
    let mut found = Vec::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                stack.push(path);
            } else if path
                .file_name()
                .is_some_and(|n| n.to_string_lossy().ends_with(".sf.parquet"))
            {
                found.push(path);
            }
        }
    }
    found.sort();
    found
}

/// Flip one byte of a superfile's vector blob in place, in a region the
/// superfile's own checksums cover. Returns false for a file with no vector
/// blob to corrupt.
fn corrupt_vector_blob_at(path: &Path) -> bool {
    let mut bytes = std::fs::read(path).expect("read superfile");
    let Ok(kv) = read_kv_metadata(&bytes) else {
        return false;
    };
    let at = |key: &str| -> Option<usize> { kv.get(key)?.parse().ok() };
    let (Some(off), Some(len)) = (at("inf.vec.offset"), at("inf.vec.length")) else {
        return false;
    };
    if len < CORRUPT_AT_VEC_TAIL {
        return false;
    }
    bytes[off + len - CORRUPT_AT_VEC_TAIL] ^= 0xFF;
    std::fs::write(path, &bytes).expect("write the corrupted superfile back");
    true
}

/// Build a hidden-vector table through a disk cache at `cache_dir`, commit
/// two rounds, and drop the handle and the cache the way a restart leaves
/// them. Returns the inputs' paths in `store_dir`.
fn merge_inputs_on_disk(
    storage: &Arc<dyn StorageProvider>,
    store_dir: &Path,
    cache_dir: &Path,
) -> Vec<PathBuf> {
    let (st, cache) =
        table_with_disk_cache(hidden_vector_options(), Arc::clone(storage), cache_dir);
    let schema = st.options().schema.clone();
    for round in 0..2 {
        let mut w = st.writer().expect("writer");
        w.append(&hidden_batch(Arc::clone(&schema), round))
            .expect("append");
        w.commit().expect("commit");
    }
    let inputs = superfile_paths_under(store_dir);
    assert!(inputs.len() >= 2, "the fixture must leave inputs to merge");
    drop(st);
    drop(cache);
    inputs
}

/// Reopen the table over the cache already at `cache_dir`, under `policy`.
fn reopen_over_cache(
    storage: &Arc<dyn StorageProvider>,
    cache_dir: &Path,
    policy: CrcVerification,
) -> (Supertable, Arc<DiskCacheStore>) {
    let cache = cache_store(
        storage,
        DiskCacheConfig {
            crc_verification: policy,
            ..merge_cache_config(cache_dir)
        },
    );
    let st = Supertable::open(
        hidden_vector_options()
            .with_storage(Arc::clone(storage))
            .with_disk_cache(Arc::clone(&cache)),
    )
    .expect("reopen the table over the existing cache");
    (st, cache)
}

/// Build a vector table through a disk cache, restart, optionally corrupt the
/// **cached** copies, then merge under `policy`. Returns how many cold fetches
/// the merge issued.
///
/// Only cache copies are touched; storage keeps a good copy throughout, which
/// is what makes refetch-and-recover available to the merge.
///
/// The storage is a local directory behind a wrapper that hides its path, the
/// way an object store has none: a merge maps an input it can see on this
/// host's disk where it lies and never reads the cache's copy (see
/// [`optimize_refuses_a_corrupt_local_input_instead_of_merging_it`]), and this
/// test is about the copy the cache serves.
fn cold_fetches_during_merge(policy: CrcVerification, corrupt_cached_inputs: bool) -> u64 {
    let store_dir = TempDir::new().expect("tempdir");
    let cache_dir = TempDir::new().expect("cache tempdir");
    let local: Arc<dyn StorageProvider> =
        Arc::new(LocalFsStorageProvider::new(store_dir.path()).expect("provider"));
    let storage: Arc<dyn StorageProvider> = FaultStorage::wrap(local);
    assert!(
        storage.local_path("data/any").is_none(),
        "the wrapper must hide the path, or the merge maps the file and never reads the cache"
    );
    merge_inputs_on_disk(&storage, store_dir.path(), cache_dir.path());

    if corrupt_cached_inputs {
        let corrupted = superfile_paths_under(cache_dir.path())
            .iter()
            .filter(|p| corrupt_vector_blob_at(p))
            .count();
        assert!(
            corrupted > 0,
            "the cache must hold a copy to corrupt, or the merge reads storage \
             and this is not the scenario under test"
        );
    }

    let (st, cache) = reopen_over_cache(&storage, cache_dir.path(), policy);
    let before = cache.stats().n_cold_fetches;
    st.optimize(&small_optimize_opts()).expect("optimize");
    cache.stats().n_cold_fetches - before
}

/// How a corrupt local input is read: under which cache policy, or with
/// no cache at all.
#[derive(Clone, Copy, Debug)]
enum LocalInputCheck {
    Cache(CrcVerification),
    NoCache,
}

/// An input on this host's disk is mapped where it lies rather than read
/// through the cache — the cache serves no fetch for it — and its checksums
/// are verified as it opens under the cache's policy: under `Auto`, and with
/// no cache attached, a corrupt storage copy is refused and the merge does
/// not run, so the table keeps its inputs and nothing is laundered into a
/// fresh, validly checksummed output; under `Never` the operator turned the
/// check off at every boundary, and the copy is merged as it is.
#[test]
fn optimize_refuses_a_corrupt_local_input_instead_of_merging_it() {
    for check in [
        LocalInputCheck::Cache(CrcVerification::Auto),
        LocalInputCheck::Cache(CrcVerification::Never),
        LocalInputCheck::NoCache,
    ] {
        let store_dir = TempDir::new().expect("tempdir");
        let cache_dir = TempDir::new().expect("cache tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(store_dir.path()).expect("provider"));
        let mut inputs = merge_inputs_on_disk(&storage, store_dir.path(), cache_dir.path());

        // The storage copies are the ones the merge maps; the cache's copies,
        // good or not, are not read for a local input.
        let corrupted = inputs.iter().filter(|p| corrupt_vector_blob_at(p)).count();
        assert!(corrupted > 0, "an input with a vector blob to corrupt");

        let merged = match check {
            LocalInputCheck::Cache(policy) => {
                let (st, cache) = reopen_over_cache(&storage, cache_dir.path(), policy);
                let before = cache.stats().n_cold_fetches;
                let merged = st.optimize(&small_optimize_opts());
                assert_eq!(
                    cache.stats().n_cold_fetches - before,
                    0,
                    "{check:?}: a local input is mapped, never fetched through the cache"
                );
                merged
            }
            LocalInputCheck::NoCache => {
                let st =
                    Supertable::open(hidden_vector_options().with_storage(Arc::clone(&storage)))
                        .expect("reopen the table without a cache");
                st.optimize(&small_optimize_opts())
            }
        };
        let mut after = superfile_paths_under(store_dir.path());
        after.sort();
        inputs.sort();
        match check {
            LocalInputCheck::Cache(CrcVerification::Never) => {
                merged.expect("never does not look, so the corrupt copy is merged in");
                assert_ne!(after, inputs, "{check:?}: the inputs were merged");
            }
            _ => {
                merged.expect_err("a corrupt input is refused before the merge reads it");
                assert_eq!(
                    after, inputs,
                    "{check:?}: the inputs stay as they were; nothing was merged"
                );
            }
        }
    }
}

/// A local path the provider names but that cannot be mapped — the file
/// is not where the provider says — sends the merge down the cache path,
/// where the input is fetched and served as any object-store input is.
#[test]
fn optimize_reads_through_the_cache_when_a_local_input_cannot_be_mapped() {
    let store_dir = TempDir::new().expect("tempdir");
    let cache_dir = TempDir::new().expect("cache tempdir");
    let local: Arc<dyn StorageProvider> =
        Arc::new(LocalFsStorageProvider::new(store_dir.path()).expect("provider"));
    let faults = FaultStorage::wrap(local);
    let storage: Arc<dyn StorageProvider> = Arc::<FaultStorage>::clone(&faults);
    merge_inputs_on_disk(&storage, store_dir.path(), cache_dir.path());
    // Every path named points beside the files, where nothing is.
    let missing = store_dir.path().join("elsewhere");
    faults.name_local_paths(move |uri| Some(missing.join(uri)));

    let (st, cache) = reopen_over_cache(&storage, cache_dir.path(), CrcVerification::Auto);
    let before = superfile_paths_under(store_dir.path());
    st.optimize(&small_optimize_opts())
        .expect("the merge reads the inputs through the cache instead");
    assert_ne!(
        superfile_paths_under(store_dir.path()),
        before,
        "the inputs were merged"
    );
    assert_eq!(
        cache.stats().n_cold_fetches,
        0,
        "the cache held good copies from the commits, so nothing was fetched"
    );
}

/// A corrupt cached input is refetched rather than merged, end to end through
/// `optimize`.
///
/// The failure this guards is the one nothing downstream can detect. The merge
/// reads its inputs from the disk cache, re-encodes their stored vector bytes
/// into a new superfile and stamps fresh, entirely valid checksums over the
/// result, so a corrupt input yields an output that opens cleanly under every
/// policy — and once the inputs are reclaimed, it is the only copy left. No
/// checksum can catch that afterwards, so the input has to be checked before
/// the merge reads it.
///
/// Asserted on whether the merge went back to storage, not by comparing output
/// bytes: a merged superfile carries identifiers minted per run, so two clean
/// merges of identical input do not agree byte for byte and the comparison is
/// not available. Refetching is the whole of the property anyway — the copy in
/// storage is good throughout, so a merge that reads from there cannot launder
/// anything.
#[test]
fn optimize_refetches_a_corrupt_cached_input_instead_of_merging_it() {
    let clean = cold_fetches_during_merge(CrcVerification::Auto, false);
    assert_eq!(
        clean, 0,
        "a healthy cache must serve the merge without going back to storage, \
         or the comparison below measures nothing"
    );

    let corrupt = cold_fetches_during_merge(CrcVerification::Auto, true);
    assert!(
        corrupt > 0,
        "a corrupt cached input must be refused and refetched before the merge \
         reads it"
    );

    // The control. Without it this test could pass because something other
    // than the policy sent the merge back to storage.
    let unchecked = cold_fetches_during_merge(CrcVerification::Never, true);
    assert_eq!(
        unchecked, 0,
        "never does not look, so the same corrupt copy must be merged straight \
         in: that is the behaviour the default no longer has"
    );
}

/// Rows of the full-size superfile the reclaim tests write: enough unique
/// titles to pass the 1 MiB target of [`small_optimize_opts`].
const FULL_ROWS: usize = 60_000;
/// Bytes in a MiB.
const MIB: u64 = 1 << 20;
/// A multiplier that spreads a row number's bits, so each title holds a
/// token no other does.
const TITLE_SPREAD: u64 = 0x9E37_79B9_7F4A_7C15;

/// Row `i`'s title: its number, sorted as text, and a token of its own.
fn full_title(i: usize) -> String {
    format!("a{i:06} t{:016x}", (i as u64).wrapping_mul(TITLE_SPREAD))
}

/// A table on storage with one superfile of [`FULL_ROWS`] rows, at least
/// the 1 MiB target in size.
fn full_superfile_table(dir: &TempDir) -> Supertable {
    let storage: Arc<dyn StorageProvider> =
        Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
    let st =
        Supertable::create(default_supertable_options().with_storage(storage)).expect("create");
    let titles: Vec<String> = (0..FULL_ROWS).map(full_title).collect();
    let titles: Vec<&str> = titles.iter().map(String::as_str).collect();
    commit_titles(&st, &titles);
    let reader = st.reader().expect("reader");
    let entries = reader.manifest().get_all_superfiles();
    assert_eq!(entries.len(), 1, "one commit, one superfile");
    let entry = &entries[0];
    let size = entry
        .subsection_offsets
        .as_ref()
        .map_or(0, |offsets| offsets.total_size);
    assert!(
        size >= SMALL_TARGET_MB * MIB,
        "the superfile is at the target: {size} bytes"
    );
    st
}

/// Delete the rows numbered below `rows`.
fn delete_first(st: &Supertable, rows: usize) {
    st.delete(col("title").lt(lit(format!("a{rows:06}"))))
        .expect("delete");
}

/// The superfile ids of `st`'s current snapshot.
fn superfile_ids(st: &Supertable) -> Vec<Uuid> {
    st.reader()
        .expect("reader")
        .manifest()
        .get_all_superfiles()
        .iter()
        .map(|entry| entry.superfile_id)
        .collect()
}

/// What the reclaim tests check is unchanged: the live rows' count and
/// bounds, and whether a deleted row's and a live row's tokens are found.
fn reclaim_answers(st: &Supertable, deleted: usize) -> (Vec<RecordBatch>, usize, usize) {
    let reader = st.reader().expect("reader");
    let aggregates = reader
        .query_sql("SELECT COUNT(*), MIN(title), MAX(title) FROM supertable WHERE random() >= 0")
        .expect("aggregates");
    let token = |i: usize| {
        let title = full_title(i);
        let token = title.split(' ').nth(1).expect("token").to_string();
        reader
            .bm25_hits(
                "title",
                &token,
                TOP_K,
                Bm25SearchOptions::new().with_mode(BoolMode::Or),
            )
            .expect("search")
            .len()
    };
    (aggregates, token(deleted - 1), token(deleted))
}

/// A superfile at the target size with a third of its rows deleted is
/// rewritten on its own by the next optimize, without them, and answers as
/// before; the rewrite is not rewritten again.
#[test]
fn optimize_reclaims_deleted_rows_from_a_full_superfile() {
    let dir = TempDir::new().expect("tempdir");
    let st = full_superfile_table(&dir);
    let deleted = FULL_ROWS / 3;
    delete_first(&st, deleted);
    let before = superfile_ids(&st);
    let answers = reclaim_answers(&st, deleted);
    assert_eq!((answers.1, answers.2), (0, 1), "a deleted row is not found");

    st.optimize(&small_optimize_opts()).expect("optimize");
    let after = superfile_ids(&st);
    assert_eq!(after.len(), 1, "rewritten alone, into one superfile");
    assert_ne!(after, before, "the superfile was rewritten");
    let reader = st.reader().expect("reader");
    assert_eq!(reader.n_docs_total(), (FULL_ROWS - deleted) as u64);
    assert_eq!(reclaim_answers(&st, deleted), answers);

    st.optimize(&small_optimize_opts()).expect("optimize again");
    assert_eq!(superfile_ids(&st), after, "nothing left to reclaim");
}

/// Under a fifth deleted, a full superfile is left as it is.
#[test]
fn optimize_leaves_a_full_superfile_with_few_deletes() {
    let dir = TempDir::new().expect("tempdir");
    let st = full_superfile_table(&dir);
    delete_first(&st, FULL_ROWS / 10);
    let before = superfile_ids(&st);
    st.optimize(&small_optimize_opts()).expect("optimize");
    assert_eq!(superfile_ids(&st), before);
}
