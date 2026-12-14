// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! `optimize` brings every superfile to the current format on its own,
//! and finding which ones are behind reads no superfile whole.
//!
//! "Behind" is what the upgrade's layout rewrite repairs: an FTS blob below
//! the current version, or a footer that stores a region key twice. Terms
//! from an older analyzer are left to an explicit re-analysis, which
//! re-tokenizes every document and is not a cost an optimize pass takes.

use std::{
    collections::{BTreeSet, HashMap},
    fs,
    path::{Path, PathBuf},
    sync::Arc,
    time::Duration,
};

use infino::{
    CompactionSettings, GcSettings, OptimizeOptions, OptimizeStatus, OptimizeSteps, Supertable,
    connect, storage::StorageProvider, superfile::format::fts::VERSION_CURRENT,
    test_helpers::fault_storage::FaultStorage,
};

use crate::{
    fts_versions_fixture::{
        FIXTURE_VERSIONS, TABLE as VERSIONS_TABLE, answers, data_file_versions, ids_by_body,
        open_fixture, replay_current,
    },
    upgrade_fixture::{Staleness, TABLE as STALE_TABLE, files_with_extension, open_stale},
};

/// Extension of a superfile on disk.
const SUPERFILE_EXTENSION: &str = "parquet";
/// Directory segment of the hidden vector index's files.
const HIDDEN_INDEX_DIR: &str = "_vector_index";
/// Path segment of a superfile's storage key.
const DATA_DIR: &str = "data/";

/// What a default optimize would upgrade.
fn staleness(table: &Supertable) -> OptimizeStatus {
    table
        .optimize_status(&OptimizeOptions::default())
        .expect("optimize status")
}

/// Every user-table superfile under `root`, which holds one table. The
/// hidden vector index's superfiles hold no FTS index and are skipped.
fn superfile_paths(root: &Path) -> Vec<PathBuf> {
    files_with_extension(root, SUPERFILE_EXTENSION)
        .into_iter()
        .filter(|p| !p.to_string_lossy().contains(HIDDEN_INDEX_DIR))
        .collect()
}

/// The table's superfiles on disk, by file name.
fn data_files(root: &Path) -> BTreeSet<PathBuf> {
    superfile_paths(root)
        .into_iter()
        .map(|p| p.file_name().expect("file name").into())
        .collect()
}

/// Compaction settings under which no superfile is ever a merge input:
/// every one is already at the (zero) target size, as a table of large,
/// compacted files is.
fn every_file_at_target_size() -> OptimizeOptions {
    OptimizeOptions::compact(CompactionSettings {
        target_superfile_size_mb: 0,
        min_superfiles_for_merge: 2,
        ..CompactionSettings::default()
    })
}

/// `table` in the catalog at `root`, opened over a provider that has no
/// local paths, so every read is a request the meter sees, as on object
/// storage.
fn open_over_requests(root: &Path, table: &str) -> (Arc<FaultStorage>, Supertable) {
    let db = connect(root.to_str().expect("utf-8 path")).expect("connect");
    let mut wrapped = None;
    let table = db
        .open_table_with_storage(table, |inner| {
            let storage = FaultStorage::wrap(inner);
            wrapped = Some(Arc::clone(&storage));
            storage as Arc<dyn StorageProvider>
        })
        .expect("open over requests");
    (wrapped.expect("the wrapper was built"), table)
}

/// Run `op` and return, for every superfile it read, the bytes it fetched
/// and whether any single request fetched the object whole.
fn superfile_reads(storage: &FaultStorage, op: impl FnOnce()) -> HashMap<String, (u64, bool)> {
    let meter = storage.usage_meter();
    meter.start_trace();
    op();
    let mut reads = HashMap::<String, (u64, bool)>::new();
    for entry in meter.take_trace() {
        let Some((_, name)) = entry.uri.split_once(DATA_DIR) else {
            continue;
        };
        let read = reads.entry(name.to_string()).or_default();
        read.0 += entry.bytes;
        read.1 |= entry.range.is_none();
    }
    reads
}

/// Assert that no superfile under `root` was read whole by `reads`.
fn assert_no_superfile_read_whole(root: &Path, reads: &HashMap<String, (u64, bool)>) {
    let sizes: HashMap<String, u64> = superfile_paths(root)
        .into_iter()
        .map(|p| {
            let name = p.file_name().expect("name").to_string_lossy().into_owned();
            (name, fs::metadata(&p).expect("stat").len())
        })
        .collect();
    for (name, &(bytes, whole)) in reads {
        assert!(!whole, "{name} was fetched with one whole-object read");
        let size = sizes[name];
        assert!(bytes < size, "{name}: fetched {bytes} of its {size} bytes");
    }
}

/// A table under the merge thresholds is still brought current.
#[test]
fn a_default_optimize_brings_every_version_current() {
    let (dir, table) = open_fixture();
    assert_eq!(staleness(&table).needing_upgrade, FIXTURE_VERSIONS.len());

    table
        .optimize(&OptimizeOptions::default())
        .expect("optimize");

    let after = staleness(&table);
    assert_eq!(after.needing_upgrade, 0, "{after:?}");
    assert!(after.inconsistent_footers.is_empty(), "{after:?}");
    // Sweep the replaced files, so every file left is one the manifest lists.
    table.gc(Duration::ZERO).expect("gc");
    assert_eq!(
        data_file_versions(dir.path()),
        vec![VERSION_CURRENT; FIXTURE_VERSIONS.len()]
    );
}

/// With the upgrade step off, optimize leaves every old file as it was
/// written, and the status still names them.
#[test]
fn an_optimize_without_the_upgrade_step_rewrites_nothing() {
    let (dir, table) = open_fixture();
    let before = data_file_versions(dir.path());
    let mut steps = OptimizeSteps::default();
    steps.upgrade_format = false;

    table
        .optimize(&OptimizeOptions::default().with_steps(steps))
        .expect("optimize");
    table.gc(Duration::ZERO).expect("gc");

    assert_eq!(data_file_versions(dir.path()), before);
    assert_eq!(staleness(&table).needing_upgrade, FIXTURE_VERSIONS.len());
}

/// With the upgrade step off, the status for those options has nothing to
/// upgrade, as the optimize it describes upgrades nothing.
#[test]
fn the_status_without_the_upgrade_step_has_nothing_to_upgrade() {
    let (_dir, table) = open_fixture();
    let mut steps = OptimizeSteps::default();
    steps.upgrade_format = false;

    let status = table
        .optimize_status(&OptimizeOptions::default().with_steps(steps))
        .expect("optimize status");

    assert_eq!(status.superfiles, FIXTURE_VERSIONS.len(), "{status:?}");
    assert!(status.is_current(), "{status:?}");
}

/// A superfile the upgrade cannot rewrite fails the optimize by name, after
/// every other one is upgraded and gc has swept what they replaced.
#[test]
fn a_superfile_that_cannot_be_rewritten_holds_back_no_other() {
    let (dir, table) = open_fixture();
    let damaged = superfile_paths(dir.path())
        .into_iter()
        .next()
        .expect("a superfile");
    let name = damaged.file_name().expect("file name").to_string_lossy();
    let id = table
        .local_handle()
        .reader()
        .expect("reader")
        .manifest()
        .get_all_superfiles()
        .iter()
        .find(|entry| entry.storage_path().ends_with(name.as_ref()))
        .expect("the manifest lists the damaged file")
        .superfile_id
        .to_string();
    let len = fs::metadata(&damaged).expect("stat").len();
    fs::OpenOptions::new()
        .write(true)
        .open(&damaged)
        .expect("open the superfile")
        .set_len(len / 2)
        .expect("cut the superfile short");
    let opts =
        OptimizeOptions::default().with_gc(GcSettings::default().with_safety_gap(Duration::ZERO));

    let err = table
        .optimize(&opts)
        .expect_err("the damaged superfile fails the optimize");

    assert!(err.to_string().contains(&id), "{err}");
    assert_eq!(staleness(&table).needing_upgrade, 1);
    assert_eq!(
        superfile_paths(dir.path()).len(),
        FIXTURE_VERSIONS.len(),
        "gc swept every superfile the upgrade replaced"
    );
}

/// After an optimize, the table cannot be told apart from one the current
/// writer wrote with the same history.
#[test]
fn an_optimized_table_answers_as_the_current_writer() {
    let ids = ids_by_body();
    let (_dir, table) = open_fixture();
    let (_cur_dir, current) = replay_current();

    table
        .optimize(&OptimizeOptions::default())
        .expect("optimize");

    let (got, want) = (answers(&table, &ids), answers(&current, &ids));
    assert_eq!(got.matched, want.matched, "match sets");
    assert_eq!(got.ranked, want.ranked, "scores");
}

/// A file compaction will never pick, the large, already-compacted kind,
/// is still upgraded, on its own.
#[test]
fn optimize_upgrades_superfiles_compaction_never_merges() {
    let (dir, table) = open_fixture();

    table
        .optimize(&every_file_at_target_size())
        .expect("optimize");

    assert_eq!(staleness(&table).needing_upgrade, 0);
    assert_eq!(
        superfile_count(&table),
        FIXTURE_VERSIONS.len(),
        "upgraded one by one, not merged"
    );
    drop(dir);
}

/// A footer storing a region key twice is layout staleness like an old
/// blob, and the same rewrite repairs it.
#[test]
fn optimize_repairs_a_duplicated_footer() {
    let stale = open_stale(Staleness::DuplicatedFooter);
    assert_eq!(staleness(&stale.table).needing_upgrade, stale.superfiles);

    stale
        .table
        .optimize(&every_file_at_target_size())
        .expect("optimize");

    assert_eq!(staleness(&stale.table).needing_upgrade, 0);
}

/// Guard: terms from an older analyzer wait for an explicit re-analysis.
/// A layout rewrite cannot repair them, so optimize leaves those files
/// exactly as they are rather than rewriting them on every pass.
#[test]
fn optimize_leaves_analysis_stale_superfiles_alone() {
    let stale = open_stale(Staleness::Analysis);
    let before = data_files(stale.root());

    stale
        .table
        .optimize(&every_file_at_target_size())
        .expect("optimize");

    assert_eq!(data_files(stale.root()), before, "no superfile rewritten");
    assert_eq!(
        staleness(&stale.table).awaiting_reanalysis,
        stale.superfiles
    );
}

/// Guard: an upgrade converges. A table already current is not rewritten.
#[test]
fn optimize_rewrites_nothing_on_a_current_table() {
    let (dir, table) = replay_current();
    let before = data_files(dir.path());

    table
        .optimize(&every_file_at_target_size())
        .expect("optimize");

    assert_eq!(data_files(dir.path()), before);
}

/// The headers an assessment needs are inlined in the manifest, so reading
/// the status of a table makes no superfile request at all.
#[test]
fn assessing_a_table_reads_no_superfile() {
    let (dir, _) = open_fixture();
    let (storage, table) = open_over_requests(dir.path(), VERSIONS_TABLE);

    let mut report = None;
    let reads = superfile_reads(&storage, || report = Some(staleness(&table)));

    let report = report.expect("assessed");
    assert_eq!(report.needing_upgrade, FIXTURE_VERSIONS.len(), "{report:?}");
    assert!(report.inconsistent_footers.is_empty(), "{report:?}");
    assert!(reads.is_empty(), "{reads:?}");
}

/// Guard: a header-only assessment still sees a footer's duplicated
/// region key, and still calls no sound footer inconsistent.
#[test]
fn assessing_over_requests_finds_duplicated_footers() {
    let stale = open_stale(Staleness::DuplicatedFooter);
    let (_storage, table) = open_over_requests(stale.root(), STALE_TABLE);

    let report = staleness(&table);
    assert_eq!(report.needing_upgrade, stale.superfiles, "{report:?}");
    assert!(report.inconsistent_footers.is_empty(), "{report:?}");
}

/// Guard: once a table is current, an optimize pass reads no superfile
/// whole: what it costs a current table is the assessment alone.
#[test]
fn optimizing_a_current_table_reads_no_superfile_whole() {
    let (dir, _) = replay_current();
    let (storage, table) = open_over_requests(dir.path(), VERSIONS_TABLE);

    let reads = superfile_reads(&storage, || {
        table
            .optimize(&every_file_at_target_size())
            .expect("optimize");
    });

    assert_no_superfile_read_whole(dir.path(), &reads);
}

fn superfile_count(table: &Supertable) -> usize {
    staleness(table).superfiles
}
