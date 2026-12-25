// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! Two writers and a compactor on one table, over a store whose faults come from a seed.
//!
//! Every seed is a different mix of the store's faults: transient failures, lost races on the
//! pointer, lost replies, writes that land and then fail, creates of held keys that drop their
//! connection. Under them, each writer commits batches of numbered rows from its own handle while
//! a third handle compacts. Then the faults stop, and the table must hold exactly the rows the
//! writers were told were committed, each once, plus, for each commit that failed, either all of
//! its rows or none of them: a commit whose reply was lost may have landed.
//!
//! A seed fixes which faults the store draws in the order calls arrive, but the threads decide that
//! order, so a failing seed need not fail again. When one does fail, the test writes that seed's
//! calls and the faults they drew to a file and names it, so the failure can be read even when it
//! does not repeat.
//!
//! A second test takes no faults but schedules the store: four writers on their own handles, each
//! call let through in an order the seed picks. Under some seeds a writer loses one manifest id
//! after another to lists whose writers have not yet published. Those losses are progress, not a
//! stuck table, so every commit must still be acknowledged on a budget of two retries.

use std::{
    collections::BTreeMap,
    env::temp_dir,
    fs::write as write_file,
    panic::{AssertUnwindSafe, catch_unwind, resume_unwind},
    sync::Arc,
    thread,
};

use arrow_array::{Array, LargeStringArray};
use infino::{
    CompactionSettings, Consistency, OptimizeOptions,
    storage::StorageProvider,
    supertable::{Supertable, SupertableOptions},
    test_helpers::{
        build_title_batch, default_supertable_options, schema_id_title,
        sim_store::{SimActor, SimFaults, SimStore},
    },
};
use rand::random;

/// Seeds the test runs. Each is a separate store and table.
const SEEDS: u64 = 8;

/// The chance that a store call draws a fault while the actors run.
const FAULT_RATE: f64 = 0.05;

/// Writers, each on its own handle.
const WRITERS: usize = 2;

/// Commits each writer makes.
const COMMITS_PER_WRITER: usize = 12;

/// Rows in each commit.
const ROWS_PER_COMMIT: usize = 3;

/// Compactions the compactor runs while the writers commit.
const COMPACTIONS: usize = 4;

/// Target superfile size for the compactor, small so the table's small files merge.
const COMPACTION_TARGET_MB: u64 = 1;

/// Seeds whose order makes a writer lose manifest ids to two lists in a row before either of their
/// writers publishes. A writer that counted those losses as a stuck table failed its commit under
/// each of them.
const RACE_KNOWN_SEEDS: [u64; 4] = [22, 26, 28, 39];

/// Seeds drawn afresh on each run, beside the known ones. A failure names its seed, which replays.
const RACE_FRESH_SEEDS: usize = 8;

/// Seeds the race runs at once. Each seed spends most of its time in the writers' backoff sleeps,
/// so running several together keeps the test short.
const RACE_WORKERS: usize = 6;

/// Writers in the scheduled race, each on its own handle. At least three, so one can lose a
/// manifest id to a second writer's list and the next id to a third's before either publishes;
/// four make that order more common.
const RACE_WRITERS: usize = 4;

/// Commits each racing writer makes.
const RACE_COMMITS_PER_WRITER: usize = 4;

/// The racing writers' retry budget: two races lost in a row with no commit between them fail a
/// commit, so losing ids to lists still publishing must not count.
const RACE_RETRIES: u32 = 2;

/// What one commit wrote, and what it was told.
struct Commit {
    titles: Vec<String>,
    acknowledged: bool,
}

/// Options for a handle on the table in `storage`.
fn options(storage: Arc<dyn StorageProvider>) -> SupertableOptions {
    default_supertable_options().with_storage(storage)
}

/// Options for a racing writer's handle on the table in `storage`. The table has no full-text
/// index: building its term index spawns one store call per object as the build cuts it, an order
/// no seed decides, and the race is about manifest ids alone. Each handle reads the pointer before
/// every operation: the default re-reads it only once its last read is a second old, which would
/// let the wall clock decide the calls.
fn race_options(storage: Arc<dyn StorageProvider>) -> SupertableOptions {
    SupertableOptions::new(schema_id_title(), Vec::new(), Vec::new())
        .expect("options with no index")
        .with_storage(storage)
        .with_max_commit_retries(RACE_RETRIES)
        .with_read_consistency(Consistency::Strong)
}

fn optimize_options() -> OptimizeOptions {
    OptimizeOptions::compact(CompactionSettings {
        target_superfile_size_mb: COMPACTION_TARGET_MB,
        min_fill_percent: 1,
        ..CompactionSettings::default()
    })
}

/// Commit `titles` from `table`, and say whether the commit was acknowledged. A failure before
/// the commit is issued writes nothing, so its rows are left out of the model.
fn commit(table: &Supertable, titles: Vec<String>) -> Option<Commit> {
    let refs: Vec<&str> = titles.iter().map(String::as_str).collect();
    let mut writer = table.writer().ok()?;
    writer.append(&build_title_batch(&refs)).ok()?;
    let acknowledged = writer.commit().is_ok();
    Some(Commit {
        titles,
        acknowledged,
    })
}

/// Writer `w`'s `commits` commits, each of rows titled by writer, commit and row.
fn write(table: &Supertable, w: usize, commits: usize) -> Vec<Commit> {
    (0..commits)
        .filter_map(|c| {
            let titles = (0..ROWS_PER_COMMIT)
                .map(|r| format!("w{w}c{c}r{r}"))
                .collect();
            commit(table, titles)
        })
        .collect()
}

/// Every title the table holds, with how many times it holds it.
fn titles_in(table: &Supertable) -> BTreeMap<String, usize> {
    let batches = table
        .reader()
        .expect("reader")
        .query_sql("SELECT title FROM supertable")
        .expect("every superfile the manifest names reads");
    let mut seen = BTreeMap::new();
    for batch in &batches {
        let titles = batch
            .column(0)
            .as_any()
            .downcast_ref::<LargeStringArray>()
            .expect("titles");
        for i in 0..titles.len() {
            *seen.entry(titles.value(i).to_owned()).or_default() += 1;
        }
    }
    seen
}

/// Check the table holds every acknowledged commit's rows, each once, and every other commit's
/// rows all or not at all, and return the rows it holds.
fn check_rows(seed: u64, table: &Supertable, commits: &[Commit]) -> BTreeMap<String, usize> {
    let seen = titles_in(table);
    for (title, &times) in &seen {
        assert_eq!(times, 1, "seed {seed}: {title} is held {times} times");
    }
    let mut expected = 0;
    for commit in commits {
        let held = commit
            .titles
            .iter()
            .filter(|t| seen.contains_key(*t))
            .count();
        if commit.acknowledged {
            assert_eq!(
                held,
                commit.titles.len(),
                "seed {seed}: an acknowledged commit lost rows: {:?}",
                commit.titles
            );
        } else {
            assert!(
                held == 0 || held == commit.titles.len(),
                "seed {seed}: a failed commit landed in part: {:?}",
                commit.titles
            );
        }
        expected += held;
    }
    assert_eq!(
        seen.len(),
        expected,
        "seed {seed}: the table holds rows no writer wrote"
    );
    seen
}

/// What one seed exercised: the faults the store drew, and the commits acknowledged and failed.
#[derive(Default)]
struct Exercised {
    faults: usize,
    acknowledged: usize,
    failed: usize,
}

/// Run `body` for `seed`; if it panics, keep the store's calls ([`keep_history`]) and panic on.
fn on_seed<T>(seed: u64, store: &SimStore, body: impl FnOnce() -> T) -> T {
    catch_unwind(AssertUnwindSafe(body))
        .unwrap_or_else(|failure| resume_unwind(keep_history(seed, store, failure)))
}

/// Write `store`'s calls, with the fault each drew, to a file named for `seed`, say where, and
/// hand back the seed's failure to resume.
fn keep_history<E>(seed: u64, store: &SimStore, failure: E) -> E {
    let path = temp_dir().join(format!("sim-store-seed-{seed}.txt"));
    let calls: String = store
        .history()
        .iter()
        .map(|call| {
            format!(
                "{:?} {:?} {} {:?}\n",
                call.actor, call.op, call.uri, call.fault
            )
        })
        .collect();
    match write_file(&path, calls) {
        Ok(()) => eprintln!("seed {seed} failed; its calls are in {}", path.display()),
        Err(error) => eprintln!("seed {seed} failed; writing its calls failed: {error}"),
    }
    failure
}

/// One seed: the actors under faults, then the checks once the faults stop.
fn run(seed: u64, store: &Arc<SimStore>) -> Exercised {
    let _table = Supertable::create(options(store.storage())).expect("create");
    let handles: Vec<Supertable> = (0..WRITERS)
        .map(|_| Supertable::open(options(store.storage())).expect("open"))
        .collect();
    let compactor = Supertable::open(options(store.storage())).expect("open");

    store.set_faults(SimFaults::protocol(FAULT_RATE));
    let commits: Vec<Commit> = thread::scope(|scope| {
        let writers: Vec<_> = handles
            .iter()
            .enumerate()
            .map(|(w, handle)| scope.spawn(move || write(handle, w, COMMITS_PER_WRITER)))
            .collect();
        scope.spawn(|| {
            for _ in 0..COMPACTIONS {
                // A compaction the store fails is retried by the next one.
                let _ = compactor.optimize(&optimize_options());
            }
        });
        writers
            .into_iter()
            .flat_map(|writer| writer.join().expect("writer thread"))
            .collect()
    });
    store.set_faults(SimFaults::none());
    let faults = store
        .history()
        .iter()
        .filter(|call| call.fault.is_some())
        .count();
    let acknowledged = commits.iter().filter(|commit| commit.acknowledged).count();

    let fresh = Supertable::open(options(store.storage())).expect("reopen once the faults stop");
    let before = check_rows(seed, &fresh, &commits);
    fresh
        .optimize(&optimize_options())
        .expect("a compaction with no faults succeeds");
    assert_eq!(
        check_rows(seed, &fresh, &commits),
        before,
        "seed {seed}: compaction changed the rows"
    );
    Exercised {
        faults,
        acknowledged,
        failed: commits.len() - acknowledged,
    }
}

#[test]
fn two_writers_and_a_compactor_keep_exactly_the_committed_rows_under_store_faults() {
    let mut total = Exercised::default();
    for seed in 0..SEEDS {
        let store = SimStore::new(seed, SimFaults::none());
        let seen = on_seed(seed, &store, || run(seed, &store));
        total.faults += seen.faults;
        total.acknowledged += seen.acknowledged;
        total.failed += seen.failed;
    }
    // The checks prove little unless the faults fired and commits went both ways.
    eprintln!(
        "faults {} acknowledged {} failed {}",
        total.faults, total.acknowledged, total.failed
    );
    assert!(total.faults > 0, "no seed drew a fault");
    assert!(total.acknowledged > 0, "no commit was acknowledged");
    assert!(total.failed > 0, "no commit failed");
}

/// One scheduled seed: the racing writers, each committing from its own handle, then the rows.
/// The store draws no faults, so every commit must be acknowledged.
fn race(seed: u64, store: &Arc<SimStore>) {
    // The creating handle goes before the writers start, so no call of its own runs unscheduled.
    drop(Supertable::create(race_options(store.storage())).expect("create"));
    let actors: Vec<SimActor> = (0..RACE_WRITERS).map(|_| store.actor()).collect();
    let commits: Vec<Commit> = thread::scope(|scope| {
        let writers: Vec<_> = actors
            .into_iter()
            .enumerate()
            .map(|(w, actor)| {
                scope.spawn(move || {
                    let handle = Supertable::open(race_options(actor.storage())).expect("open");
                    write(&handle, w, RACE_COMMITS_PER_WRITER)
                })
            })
            .collect();
        writers
            .into_iter()
            .flat_map(|writer| writer.join().expect("writer thread"))
            .collect()
    });
    assert!(
        !store.hung(),
        "seed {seed}: an actor stopped calling the store"
    );
    assert_eq!(
        commits.len(),
        RACE_WRITERS * RACE_COMMITS_PER_WRITER,
        "seed {seed}: a writer failed before it committed"
    );
    for commit in &commits {
        assert!(
            commit.acknowledged,
            "seed {seed}: a commit failed with no store fault: {:?}",
            commit.titles
        );
    }
    let fresh = Supertable::open(race_options(store.storage())).expect("reopen");
    check_rows(seed, &fresh, &commits);
}

#[test]
fn writers_racing_for_manifest_ids_all_commit() {
    let fresh: Vec<u64> = (0..RACE_FRESH_SEEDS).map(|_| random()).collect();
    eprintln!("race seeds: known {RACE_KNOWN_SEEDS:?}, fresh {fresh:?}");
    let seeds: Vec<u64> = RACE_KNOWN_SEEDS.into_iter().chain(fresh).collect();
    thread::scope(|scope| {
        let workers: Vec<_> = seeds
            .chunks(seeds.len().div_ceil(RACE_WORKERS))
            .map(|chunk| {
                scope.spawn(move || {
                    for &seed in chunk {
                        let store = SimStore::scheduled(seed, SimFaults::none());
                        on_seed(seed, &store, || race(seed, &store));
                    }
                })
            })
            .collect();
        for worker in workers {
            if let Err(failure) = worker.join() {
                resume_unwind(failure);
            }
        }
    });
}
