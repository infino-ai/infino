// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! Commit time on one wide table as it grows, with one writer and with several
//! writers committing to it at once.
//!
//! Each writer is a thread with its own handle, opened over the same storage
//! and sharing no in-memory table state with the others, so they meet only at
//! the manifest pointer. They do share one process: its CPUs, thread pools and
//! network stack, and each builds a superfile at the same time as the others,
//! so part of a slowdown at more writers can come from that rather than from
//! the race at the pointer. Every arm makes the same number of commits in all,
//! so the table reaches the same number of superfiles whatever the writer
//! count, and commit times can be compared at the same table size.
//!
//! Before the clock starts, the first handle makes one untimed commit, so
//! one-time setup (the store connection, thread pools) is not in any timed
//! commit. Every arm makes it, so every arm's table starts with one superfile.
//! The other handles are opened after it.
//!
//! A commit that loses so many races to the others that it gives up
//! (`WriteContention`) keeps its rows on the writer and is made again, as a
//! loader would; its time counts every try, and the tries that gave up are
//! counted.
//!
//! Each writer commits again as soon as its last commit is in, by default:
//! the worst case. `INFINO_BENCH_CC_PAUSE_MS` makes each writer wait that long
//! after each commit, as a loader preparing its next rows would; the pause is
//! in the wall time and so in commits/s, never in a commit's own time.
//!
//! Prints one line per commit; then, per block of commits, the superfiles the
//! table had, the commits' median and slowest times, and the tries that gave
//! up; then one line per writer with when its first and last commits went in,
//! which shows whether the writers committed side by side or took turns. A
//! writer stops when its share is done, so near an arm's end fewer writers are
//! left, and commits/s is an average over the whole arm.
//!
//! Invoked as `cargo bench -- commit-contention`. Knobs (env vars):
//!   INFINO_BENCH_CC_COLUMNS   columns in the table (default 300)
//!   INFINO_BENCH_CC_ROWS      rows per commit (default 1,000)
//!   INFINO_BENCH_CC_COMMITS   timed commits per arm, over all its writers (default 800)
//!   INFINO_BENCH_CC_WRITERS   writer counts to run, one arm each (default "1,8")
//!   INFINO_BENCH_CC_BLOCK     commits per summary line (default 100)
//!   INFINO_BENCH_CC_PAUSE_MS  each writer's pause after each commit (default 0)
//!   INFINO_BENCH_STORE        when set, the table lives on that object store
//!                             (see `tiers`) instead of a temporary directory

use std::{
    env,
    ops::Range,
    sync::Arc,
    thread,
    time::{Duration, Instant},
};

use arrow_schema::Schema;
use infino::supertable::{BuildError, Supertable, SupertableOptions, mutations::CommitError};

use crate::{
    diag_common::{env_u64, env_usize, int64_batch, int64_schema, percentile},
    tiers::fixture_store,
};

/// Columns in the table when `INFINO_BENCH_CC_COLUMNS` is unset.
const DEFAULT_COLUMNS: usize = 300;
/// Rows per commit when `INFINO_BENCH_CC_ROWS` is unset.
const DEFAULT_ROWS: usize = 1_000;
/// Timed commits per arm, over all its writers, when `INFINO_BENCH_CC_COMMITS`
/// is unset.
const DEFAULT_COMMITS: usize = 800;
/// Commits per summary line when `INFINO_BENCH_CC_BLOCK` is unset.
const DEFAULT_BLOCK: usize = 100;
/// Writer counts to run when `INFINO_BENCH_CC_WRITERS` is unset.
const DEFAULT_WRITERS: &str = "1,8";
/// Each writer's pause after each commit when `INFINO_BENCH_CC_PAUSE_MS` is
/// unset: none, the worst case.
const DEFAULT_PAUSE_MS: u64 = 0;
/// Milliseconds in a second.
const MS_PER_SEC: f64 = 1000.0;
/// The median, as a percentile.
const MEDIAN: usize = 50;

/// The writer counts in `list`, comma-separated. Panics on an entry that is
/// not a whole number above zero, so a typo stops the run instead of
/// skipping arms.
fn parse_writer_counts(list: &str) -> Vec<usize> {
    list.split(',')
        .map(|entry| match entry.trim().parse() {
            Ok(n) if n > 0 => n,
            _ => panic!("INFINO_BENCH_CC_WRITERS: {entry:?} is not a writer count above zero"),
        })
        .collect()
}

fn writer_counts() -> Vec<usize> {
    parse_writer_counts(
        &env::var("INFINO_BENCH_CC_WRITERS").unwrap_or_else(|_| DEFAULT_WRITERS.into()),
    )
}

/// One timed commit: when it went in (since the arm's clock started), how
/// long it took, and the superfiles its handle saw right after it.
struct Commit {
    ended: Duration,
    took: Duration,
    superfiles: usize,
    writer: usize,
    /// Tries of this commit that gave up on contention before one went in.
    gave_up: usize,
}

/// The seeds of the batches one writer appends: its share of the arm's
/// `commits`. The first `commits % writers` writers make one more commit than
/// the rest, so the arm makes exactly `commits` commits however the writer
/// count divides it, and the shares are contiguous and disjoint so no two
/// writers write the same cells.
fn writer_seeds(commits: usize, writers: usize, writer: usize) -> Range<usize> {
    let per_writer = commits / writers;
    let extra = commits % writers;
    let first = writer * per_writer + writer.min(extra);
    first..first + per_writer + usize::from(writer < extra)
}

/// One writer's share of an arm: appends and commits each of its batches,
/// making again a commit that gave up on contention.
fn write_share(
    table: &Supertable,
    schema: &Arc<Schema>,
    rows: usize,
    seeds: Range<usize>,
    writer: usize,
    pause: Duration,
    began: Instant,
) -> Vec<Commit> {
    let mut w = table.writer().expect("writer");
    let mut timed = Vec::with_capacity(seeds.len());
    for seed in seeds {
        w.append(&int64_batch(schema, rows, seed)).expect("append");
        let started = Instant::now();
        let mut gave_up = 0;
        loop {
            match w.commit() {
                Ok(_) => break,
                Err(CommitError::AppendFlush(BuildError::WriteContention)) => gave_up += 1,
                Err(e) => panic!("commit: {e:?}"),
            }
        }
        let took = started.elapsed();
        timed.push(Commit {
            ended: began.elapsed(),
            took,
            superfiles: table.stats().n_superfiles,
            writer,
            gave_up,
        });
        if !pause.is_zero() {
            thread::sleep(pause);
        }
    }
    timed
}

fn run_arm(
    writers: usize,
    columns: usize,
    rows: usize,
    commits: usize,
    block: usize,
    pause: Duration,
) {
    // Holds the RustFS bucket lease, or the temporary directory, for the whole
    // arm, and deletes a remote prefix when it drops, unwinding included.
    let (storage, _store) = fixture_store();
    let schema = int64_schema(columns);
    let options = || {
        SupertableOptions::new(Arc::clone(&schema), vec![], vec![])
            .expect("options")
            .with_storage(Arc::clone(&storage))
    };
    let first = Supertable::create(options()).expect("create");
    {
        // Untimed warm-up commit; its seed is past every writer's share.
        let mut w = first.writer().expect("warm-up writer");
        w.append(&int64_batch(&schema, rows, commits))
            .expect("warm-up append");
        w.commit().expect("warm-up commit");
    }
    let mut handles = vec![first];
    handles
        .extend((1..writers).map(|_| Supertable::open(options()).expect("open a writer handle")));

    let began = Instant::now();
    let mut timed: Vec<Commit> = thread::scope(|scope| {
        let shares: Vec<_> = handles
            .iter()
            .enumerate()
            .map(|(writer, table)| {
                let (schema, seeds) = (&schema, writer_seeds(commits, writers, writer));
                scope.spawn(move || write_share(table, schema, rows, seeds, writer, pause, began))
            })
            .collect();
        shares
            .into_iter()
            .flat_map(|share| share.join().expect("writer thread"))
            .collect()
    });
    let wall_ms = began.elapsed().as_millis();

    timed.sort_by_key(|c| c.ended);
    for (n, c) in timed.iter().enumerate() {
        eprintln!(
            "[commit-contention] writers={writers} commit={} writer={} superfiles={} took {} ms, gave up {}",
            n + 1,
            c.writer,
            c.superfiles,
            c.took.as_millis(),
            c.gave_up
        );
    }
    println!(
        "[commit-contention] writers={writers} columns={columns} rows/commit={rows} pause={} ms commits={} wall {} ms, {:.1} commits/s",
        pause.as_millis(),
        timed.len(),
        wall_ms,
        timed.len() as f64 * MS_PER_SEC / wall_ms.max(1) as f64
    );
    println!("  commits      superfiles at end  median ms  slowest ms  tries gave up");
    for (b, chunk) in timed.chunks(block).enumerate() {
        let mut took: Vec<Duration> = chunk.iter().map(|c| c.took).collect();
        let median = percentile(&mut took, MEDIAN);
        let slowest = took.last().copied().unwrap_or_default();
        println!(
            "  {:>4}-{:<4}  {:>17}  {:>9}  {:>10}  {:>13}",
            b * block + 1,
            b * block + chunk.len(),
            chunk.iter().map(|c| c.superfiles).max().unwrap_or(0),
            median.as_millis(),
            slowest.as_millis(),
            chunk.iter().map(|c| c.gave_up).sum::<usize>()
        );
    }
    println!("  writer  commits  first in ms  last in ms  slowest ms  tries gave up");
    for writer in 0..writers {
        let share: Vec<&Commit> = timed.iter().filter(|c| c.writer == writer).collect();
        println!(
            "  {:>6}  {:>7}  {:>11}  {:>10}  {:>10}  {:>13}",
            writer,
            share.len(),
            share.first().map_or(0, |c| c.ended.as_millis()),
            share.last().map_or(0, |c| c.ended.as_millis()),
            share
                .iter()
                .map(|c| c.took)
                .max()
                .unwrap_or_default()
                .as_millis(),
            share.iter().map(|c| c.gave_up).sum::<usize>()
        );
    }
    drop(handles);
}

pub fn run() {
    let columns = env_usize("INFINO_BENCH_CC_COLUMNS", DEFAULT_COLUMNS);
    let rows = env_usize("INFINO_BENCH_CC_ROWS", DEFAULT_ROWS);
    let commits = env_usize("INFINO_BENCH_CC_COMMITS", DEFAULT_COMMITS);
    let block = env_usize("INFINO_BENCH_CC_BLOCK", DEFAULT_BLOCK).max(1);
    let pause = Duration::from_millis(env_u64("INFINO_BENCH_CC_PAUSE_MS", DEFAULT_PAUSE_MS));
    for writers in writer_counts() {
        run_arm(writers, columns, rows, commits, block, pause);
    }
}

#[cfg(test)]
mod tests {
    use super::{parse_writer_counts, writer_seeds};

    #[test]
    fn writer_counts_parse_with_spaces() {
        assert_eq!(parse_writer_counts("1, 8 ,16"), [1, 8, 16]);
    }

    #[test]
    #[should_panic(expected = "not a writer count")]
    fn a_mistyped_writer_count_stops_the_run() {
        parse_writer_counts("1,8x");
    }

    #[test]
    #[should_panic(expected = "not a writer count")]
    fn zero_writers_stops_the_run() {
        parse_writer_counts("0,8");
    }

    #[test]
    fn every_writer_split_tiles_the_commit_range() {
        for commits in 0..50 {
            for writers in 1..12 {
                let shares: Vec<_> = (0..writers)
                    .map(|writer| writer_seeds(commits, writers, writer))
                    .collect();
                let counts: Vec<usize> = shares.iter().map(|share| share.len()).collect();
                assert_eq!(counts.iter().sum::<usize>(), commits, "{commits}/{writers}");
                assert_eq!(
                    counts[..commits % writers],
                    vec![commits / writers + 1; commits % writers],
                    "{commits}/{writers}"
                );

                let seeds: Vec<usize> = shares.into_iter().flatten().collect();
                assert_eq!(
                    seeds,
                    (0..commits).collect::<Vec<_>>(),
                    "{commits}/{writers}"
                );
            }
        }
    }
}
