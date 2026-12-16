// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! The process memory limit for SQL statements.
//!
//! The connection budget counts reservations, and the batches a SQL plan
//! streams between its operators are never reserved. This reads what a
//! container or cgroup memory limit kills on instead — the process's anonymous
//! resident memory — and ends a running statement once it passes the
//! process's limit, unless letting go of what is kept between queries
//! (`kept`), or of what a statement stopped lately left behind, brings it back
//! under, or another statement is what fills it (`statement`).
//!
//! The limit is resolved once per process: `memory.process_limit_bytes` from
//! config when it is set (`0` sets none), otherwise [`CGROUP_LIMIT_PERCENT`]
//! of the process's cgroup memory limit, less where that leaves too little
//! room ([`LEAST_ROOM`]) — the lowest `memory.high` or
//! `memory.max` from its cgroup v2 directory up to the root
//! (`runtime_metrics::rss::cgroup_memory_limit_bytes`). With neither, there
//! is no limit.
//!
//! One sampler thread serves the whole process. While at least one statement is
//! watching it reads `RssAnon`, more often the closer the process is to its
//! limit ([`sample_after`]), and publishes the reading
//! on a `watch` channel; with none watching it parks, and another thread gives a
//! stopped statement's memory back to the OS ([`statement_stopped`]). A plain thread, not a
//! runtime timer: a statement's CPU-bound partitions can hold every runtime
//! worker for a whole batch, and a timer needs a free worker to fire.

use std::{
    future::pending,
    sync::{
        Arc, Mutex, OnceLock, PoisonError,
        atomic::{AtomicU64, Ordering},
    },
    thread::{self, Thread},
    time::{Duration, Instant},
};

use datafusion::error::DataFusionError;
use tokio::sync::watch;
use tracing::{info, warn};

use crate::{
    config,
    runtime_metrics::rss::{cgroup_memory_limit_bytes, purge_allocator, status_anon_rss_bytes},
};

/// The longest the sampler goes between two reads of the process's anonymous
/// memory while a statement is watching.
const SAMPLE_EVERY: Duration = Duration::from_millis(100);

/// The shortest: at the limit, or over it. A read takes about 20 µs.
const SAMPLE_AT_LIMIT: Duration = Duration::from_millis(2);

/// Bytes a second the process is taken to grow by at most, to read it again before it can pass its
/// limit unseen. A join feeding a sort was measured at 28 GiB a second on 8 cores.
const FASTEST_GROWTH: f64 = (64u64 << 30) as f64;

/// How long after a statement is stopped its memory is looked for: work it had already started
/// frees its memory only when it finishes.
const STOPPED_LATELY: Duration = Duration::from_secs(10);

/// In that time, how often freed memory is given back to the OS while no statement is
/// watching.
const IDLE_PURGE_EVERY: Duration = Duration::from_secs(1);

/// It does so only past this share of the limit, so a process with room to spare keeps its pages
/// for the next statement.
const IDLE_PURGE_PERCENT: u64 = 50;

/// When a statement was last stopped, or the last of a stopped one's work finished.
static LAST_STOP: Mutex<Option<Instant>> = Mutex::new(None);

/// When the last of a stopped statement's work finished, and let its memory go.
static LAST_LET_GO: Mutex<Option<Instant>> = Mutex::new(None);

/// How far past its limit the process may get, as a fraction of the limit, while what should
/// bring it back under is under way ([`tolerance`]).
const TOLERANCE_DIVISOR: u64 = 12;

/// The most of the room between the limit and the cgroup's that may be, in percent.
const TOLERANCE_ROOM_PERCENT: u64 = 75;

/// The cgroup's memory limit, read on first use.
static CGROUP_LIMIT: OnceLock<Option<u64>> = OnceLock::new();

/// The sampler thread's name, as a stack dump shows it.
const SAMPLER_THREAD_NAME: &str = "infino-rss-sampler";

/// The same for the thread that gives a stopped statement's memory back.
const IDLE_PURGER_THREAD_NAME: &str = "infino-idle-purge";

/// The share of the cgroup memory limit the process limit is set at: the rest
/// is left for the page cache and for what is already in flight when a
/// statement is refused.
const CGROUP_LIMIT_PERCENT: u64 = 90;

/// The least that is left. What a refused statement still takes before it stops is the batches its
/// tasks are building, whatever the limit: up to 314 MiB was measured on 8 cores.
const LEAST_ROOM: u64 = 512 << 20;

/// The least room is never more than this fraction of the cgroup's limit.
const LEAST_ROOM_DIVISOR: u64 = 4;

/// Divisor turning a percent into a fraction.
const PERCENT: u64 = 100;

/// The stored limit meaning "none". No real limit is 0 bytes: config's `0`
/// means none as well.
const NO_LIMIT: u64 = 0;

/// The process's limit, resolved on first use (see [`resolve_limit`]).
static LIMIT: OnceLock<AtomicU64> = OnceLock::new();

fn limit_cell() -> &'static AtomicU64 {
    LIMIT.get_or_init(|| AtomicU64::new(resolve_limit().unwrap_or(NO_LIMIT)))
}

/// The process's SQL memory limit in bytes, if it has one.
pub(crate) fn process_limit() -> Option<u64> {
    let limit = limit_cell().load(Ordering::Relaxed);
    (limit != NO_LIMIT).then_some(limit)
}

/// Replace the resolved limit; `None` sets none.
pub(crate) fn set_process_limit(limit: Option<u64>) {
    limit_cell().store(limit.unwrap_or(NO_LIMIT), Ordering::Relaxed);
}

/// The limit from config, else from the cgroup, logged once so an operator can
/// see what SQL is held to. A limit the process cannot be measured against
/// would look enforced and never be, so where `RssAnon` cannot be read there
/// is none, and a warning says so.
fn resolve_limit() -> Option<u64> {
    let limit = configured_or_cgroup_limit();
    if limit.is_some() && status_anon_rss_bytes().is_none() {
        warn!(
            ?limit,
            "SQL process memory limit disabled: this platform does not report the process's \
             anonymous resident memory"
        );
        return None;
    }
    limit
}

fn configured_or_cgroup_limit() -> Option<u64> {
    if let Some(bytes) = config::global().memory.process_limit_bytes {
        let limit = (bytes > 0).then_some(bytes);
        info!(?limit, "SQL process memory limit from config");
        return limit;
    }
    let cgroup = cgroup_memory_limit_bytes();
    let limit = cgroup.map(share_of_cgroup_limit);
    info!(?cgroup, ?limit, "SQL process memory limit from the cgroup");
    limit
}

/// The SQL limit for a cgroup limit of `bytes`: [`CGROUP_LIMIT_PERCENT`] of
/// it, or less where that leaves under [`LEAST_ROOM`]. Exact across the whole range, and never 0, which would read as no
/// limit. The whole hundreds and the remainder are scaled apart: scaling all
/// of `bytes` first would overflow near `u64::MAX`, and dividing first would
/// round a limit under 100 bytes away.
fn share_of_cgroup_limit(bytes: u64) -> u64 {
    let share =
        bytes / PERCENT * CGROUP_LIMIT_PERCENT + bytes % PERCENT * CGROUP_LIMIT_PERCENT / PERCENT;
    let room = LEAST_ROOM.min(bytes / LEAST_ROOM_DIVISOR);
    share.min(bytes - room).max(1)
}

/// The shared sampler: the channel its readings go out on, and its thread, to
/// wake when a statement starts watching.
struct Sampler {
    readings: Arc<watch::Sender<u64>>,
    thread: Thread,
}

/// Started on first use. A spawn can fail for a moment (a thread limit, memory
/// pressure), so a failure is not remembered: that statement gets the check at
/// its start only, and the next one tries again.
static SAMPLER: OnceLock<Sampler> = OnceLock::new();

/// Held while the sampler starts, so two statements racing to start it cannot
/// each spawn a thread; the one that lost would park forever.
static SAMPLER_STARTING: Mutex<()> = Mutex::new(());

fn sampler() -> Option<&'static Sampler> {
    start_once(&SAMPLER, &SAMPLER_STARTING, start_sampler)
}

/// The value in `cell`, starting it with `start` if it is empty. A `start`
/// that returns `None` leaves `cell` empty for the next call to retry, and
/// `starting` keeps two calls from starting it at once.
fn start_once<T>(
    cell: &'static OnceLock<T>,
    starting: &Mutex<()>,
    start: impl FnOnce() -> Option<T>,
) -> Option<&'static T> {
    if let Some(started) = cell.get() {
        return Some(started);
    }
    let _starting = starting.lock().unwrap_or_else(PoisonError::into_inner);
    // Another call may have started it while this one waited for the lock.
    if let Some(started) = cell.get() {
        return Some(started);
    }
    let started = start()?;
    Some(cell.get_or_init(|| started))
}

fn start_sampler() -> Option<Sampler> {
    let (sender, _) = watch::channel(0);
    let readings = Arc::new(sender);
    let publish = Arc::clone(&readings);
    let spawned = thread::Builder::new()
        .name(SAMPLER_THREAD_NAME.to_string())
        .spawn(move || {
            let mut woken = Instant::now();
            loop {
                // Nobody watching: sleep until a statement subscribes and
                // unparks this thread. An unpark that lands before the park
                // makes the park return at once, so no wake is lost.
                if publish.receiver_count() == 0 {
                    thread::park();
                    continue;
                }
                let (anon, limit) = (status_anon_rss_bytes(), process_limit());
                if let Some(anon) = anon {
                    // Every watching statement wakes for a reading, so one under the limit is
                    // only passed on as often as the slowest samples.
                    let over = limit.is_none_or(|limit| anon > limit);
                    if over || woken.elapsed() >= SAMPLE_EVERY {
                        publish.send_replace(anon);
                        woken = Instant::now();
                    }
                }
                thread::sleep(sample_after(anon, limit));
            }
        });
    match spawned {
        Ok(handle) => Some(Sampler {
            readings,
            thread: handle.thread().clone(),
        }),
        Err(error) => {
            warn!(
                %error,
                "the SQL memory sampler did not start; this statement is checked against \
                 the process memory limit only at its start, and the next one retries"
            );
            None
        }
    }
}

/// The thread that gives a stopped statement's memory back while no statement is watching. Not the
/// sampler: returning gigabytes takes a while, and a statement that started meanwhile would grow
/// with nobody reading the process. `None` if it could not start; the next statement to find the
/// process over its limit still gives the memory back.
static IDLE_PURGER: OnceLock<Option<Thread>> = OnceLock::new();

fn start_idle_purger() -> Option<Thread> {
    thread::Builder::new()
        .name(IDLE_PURGER_THREAD_NAME.to_string())
        .spawn(|| {
            loop {
                if !stopped_lately() {
                    thread::park();
                    continue;
                }
                thread::park_timeout(IDLE_PURGE_EVERY);
                let watched = SAMPLER
                    .get()
                    .is_some_and(|sampler| sampler.readings.receiver_count() > 0);
                let line = process_limit().map(|limit| limit / PERCENT * IDLE_PURGE_PERCENT);
                if !watched && line.and_then(process_over_limit).is_some() {
                    purge_allocator();
                }
            }
        })
        .ok()
        .map(|handle| handle.thread().clone())
}

/// How long after reading `anon` the sampler reads again: the time the process needs to grow to
/// `limit` at [`FASTEST_GROWTH`].
fn sample_after(anon: Option<u64>, limit: Option<u64>) -> Duration {
    let (Some(anon), Some(limit)) = (anon, limit) else {
        return SAMPLE_EVERY;
    };
    let room = limit.saturating_sub(anon) as f64;
    Duration::from_secs_f64(room / FASTEST_GROWTH).clamp(SAMPLE_AT_LIMIT, SAMPLE_EVERY)
}

/// The last reading [`recent_anon_rss_bytes`] took, and when.
static RECENT: Mutex<Option<(Instant, Option<u64>)>> = Mutex::new(None);

/// The process's anonymous resident bytes, read again only once the last reading is
/// [`SAMPLE_EVERY`] old: for callers that ask far more often than memory moves, as a full-text
/// query does once per file it opens. Reads even while no statement watches the sampler.
pub(crate) fn recent_anon_rss_bytes() -> Option<u64> {
    reading_within(&RECENT, Instant::now(), status_anon_rss_bytes).1
}

/// [`recent_anon_rss_bytes`] with when it was read: a later time is a new reading, which shows
/// what was allocated before it.
pub(crate) fn recent_anon_rss_reading() -> Option<(Instant, u64)> {
    let (taken, bytes) = reading_within(&RECENT, Instant::now(), status_anon_rss_bytes);
    bytes.map(|bytes| (taken, bytes))
}

/// The reading in `last` while it is younger than [`SAMPLE_EVERY`] at `now`, else a new one from
/// `read`, kept in `last`; with when it was taken.
fn reading_within(
    last: &Mutex<Option<(Instant, Option<u64>)>>,
    now: Instant,
    read: impl FnOnce() -> Option<u64>,
) -> (Instant, Option<u64>) {
    let mut last = last.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some((taken, bytes)) = *last
        && now.saturating_duration_since(taken) < SAMPLE_EVERY
    {
        return (taken, bytes);
    }
    let bytes = read();
    *last = Some((now, bytes));
    (now, bytes)
}

/// The process's anonymous resident bytes, if they are over `limit` now: one
/// read, no sampler. `None` when they are not, or cannot be read.
pub(crate) fn process_over_limit(limit: u64) -> Option<u64> {
    status_anon_rss_bytes().filter(|&anon| anon > limit)
}

/// Resolves with the process's anonymous resident bytes once a sample passes
/// `limit`, and never otherwise. The caller checks the process once before it
/// starts ([`process_over_limit`]); this follows the sampler from there. Where
/// the reading is unavailable (not Linux) it never resolves.
pub(crate) async fn process_limit_exceeded(limit: u64) -> u64 {
    let Some(sampler) = sampler() else {
        return pending().await;
    };
    // A new receiver has already seen the current reading, which may be old,
    // so only readings taken from here on are compared.
    let mut readings = sampler.readings.subscribe();
    sampler.thread.unpark();
    while readings.changed().await.is_ok() {
        let anon = *readings.borrow_and_update();
        if anon > limit {
            return anon;
        }
    }
    pending().await
}

/// The bytes the process may be past `limit` by before a running statement is refused whatever
/// else would help: none where the limit leaves no room before the cgroup's.
pub(crate) fn tolerance(limit: u64) -> u64 {
    tolerance_under(limit, *CGROUP_LIMIT.get_or_init(cgroup_memory_limit_bytes))
}

fn tolerance_under(limit: u64, cgroup: Option<u64>) -> u64 {
    let share = limit / TOLERANCE_DIVISOR;
    cgroup.map_or(share, |cgroup| {
        share.min(cgroup.saturating_sub(limit) / PERCENT * TOLERANCE_ROOM_PERCENT)
    })
}

/// Note that a statement was refused or cancelled while it ran, and wake the thread that gives its
/// memory back: the allocator keeps what it frees, and nothing else returns it while the process
/// is idle.
pub(crate) fn statement_stopped() {
    *LAST_STOP.lock().unwrap_or_else(PoisonError::into_inner) = Some(Instant::now());
    if process_limit().is_some()
        && let Some(purger) = IDLE_PURGER.get_or_init(start_idle_purger)
    {
        purger.unpark();
    }
}

/// Whether a statement was stopped in the last [`STOPPED_LATELY`], so memory it freed may still
/// count against the process.
pub(crate) fn stopped_lately() -> bool {
    LAST_STOP
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .is_some_and(|at| at.elapsed() < STOPPED_LATELY)
}

/// Note that the last of a stopped statement's work has finished, so its memory can be given back.
pub(crate) fn stopped_memory_let_go() {
    *LAST_LET_GO.lock().unwrap_or_else(PoisonError::into_inner) = Some(Instant::now());
    statement_stopped();
}

/// Whether a stopped statement's memory was let go after `then`.
pub(crate) fn let_go_since(then: Instant) -> bool {
    LAST_LET_GO
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .is_some_and(|at| at > then)
}

/// The refusal a statement ends with when the process passes its limit. It
/// goes out as `ResourcesExhausted`, the channel the memory pool refuses
/// through, so it reaches the caller as an over-budget error.
pub(crate) fn over_process_limit(anon: u64, limit: u64) -> DataFusionError {
    DataFusionError::ResourcesExhausted(format!(
        "during SQL query, process anonymous resident memory {anon} B is over the \
         {limit} B process memory limit"
    ))
}

#[cfg(test)]
mod tests {
    use std::{
        cell::Cell,
        sync::{Barrier, atomic::AtomicUsize},
    };

    use tokio::{runtime::Runtime, time::timeout};

    use super::*;

    /// Longer than several samples, so a limit that was going to trip would
    /// have.
    const SETTLE: Duration = Duration::from_millis(500);
    /// What the test starters return once they succeed.
    const STARTED: u32 = 7;
    /// Calls racing to start the same value at once.
    const RACERS: usize = 8;
    /// How long a racing start takes: long enough that, without the lock,
    /// every racer would find the value missing and start it too.
    const START_TAKES: Duration = Duration::from_millis(50);
    /// The worker unit's throttle (`memory.high`).
    const WORKER_HIGH: u64 = 7_516_192_768;
    /// Cgroup limits the least room decides for: a small one, and the most it does.
    const SMALL_CGROUP: u64 = 1 << 30;
    const ROOM_DECIDES_UP_TO: u64 = 5 << 30;
    /// Anonymous memory the first and a later reading report.
    const FIRST_ANON: u64 = 1 << 30;
    const LATER_ANON: u64 = 2 << 30;
    /// Less than a sample's interval, to ask just before a reading is old.
    const JUST_UNDER: Duration = Duration::from_millis(1);

    /// The share computed in 128 bits, where nothing can overflow: the
    /// reference the 64-bit split is checked against.
    fn wide_share(bytes: u64) -> u64 {
        let share = u128::from(bytes) * u128::from(CGROUP_LIMIT_PERCENT) / u128::from(PERCENT);
        u64::try_from(share).expect("a share of a u64 fits in a u64")
    }

    #[test]
    fn the_sql_limit_is_ninety_percent_of_the_cgroups_and_never_rounds_to_none() {
        for bytes in [ROOM_DECIDES_UP_TO, WORKER_HIGH, u64::MAX - 1, u64::MAX] {
            assert_eq!(share_of_cgroup_limit(bytes), wide_share(bytes), "{bytes}");
        }
        // Below 100 bytes the exact share is 0, which would read as no limit.
        assert_eq!(share_of_cgroup_limit(1), 1);
    }

    #[test]
    fn a_small_cgroup_keeps_room_for_what_is_in_flight() {
        // What a refused statement still takes does not shrink with the cgroup.
        let two_gib = 2 * SMALL_CGROUP;
        assert_eq!(share_of_cgroup_limit(two_gib), two_gib - LEAST_ROOM);
        // Never more than a quarter of it, so a small one still runs SQL.
        assert_eq!(share_of_cgroup_limit(SMALL_CGROUP), SMALL_CGROUP / 4 * 3);
    }

    #[test]
    fn the_tolerance_stays_within_the_room_before_the_cgroup_limit() {
        let default_limit = share_of_cgroup_limit(WORKER_HIGH);
        let room = WORKER_HIGH - default_limit;
        let default = tolerance_under(default_limit, Some(WORKER_HIGH));
        assert!(default > room / 2 && default < room, "{default} of {room}");
        // A limit set close to the cgroup's gets a share of what is left, one past it nothing.
        let close = tolerance_under(WORKER_HIGH - PERCENT, Some(WORKER_HIGH));
        assert_eq!(close, TOLERANCE_ROOM_PERCENT);
        assert_eq!(tolerance_under(WORKER_HIGH + 1, Some(WORKER_HIGH)), 0);
        assert_eq!(
            tolerance_under(WORKER_HIGH, None),
            WORKER_HIGH / TOLERANCE_DIVISOR
        );
    }

    #[test]
    fn the_closer_to_the_limit_the_sooner_the_next_sample() {
        // What the process can grow by between two of the slowest samples.
        let far = (FASTEST_GROWTH * SAMPLE_EVERY.as_secs_f64()) as u64;
        let limit = 4 * far;
        let after = |anon| sample_after(Some(anon), Some(limit));
        assert_eq!(after(0), SAMPLE_EVERY);
        assert_eq!(after(limit - far / 2), SAMPLE_EVERY / 2);
        assert_eq!(after(limit), SAMPLE_AT_LIMIT);
        assert_eq!(after(limit + 1), SAMPLE_AT_LIMIT);
        assert_eq!(sample_after(None, Some(limit)), SAMPLE_EVERY);
        assert_eq!(sample_after(Some(limit), None), SAMPLE_EVERY);
    }

    #[test]
    fn a_start_that_fails_is_retried_and_one_that_succeeds_is_kept() {
        static CELL: OnceLock<u32> = OnceLock::new();
        static STARTING: Mutex<()> = Mutex::new(());
        assert_eq!(start_once(&CELL, &STARTING, || None), None);
        assert_eq!(
            start_once(&CELL, &STARTING, || Some(STARTED)),
            Some(&STARTED)
        );
        assert_eq!(
            start_once(&CELL, &STARTING, || panic!("started a second time")),
            Some(&STARTED)
        );
    }

    #[test]
    fn racing_starts_start_once() {
        static CELL: OnceLock<u32> = OnceLock::new();
        static STARTING: Mutex<()> = Mutex::new(());
        let starts = Arc::new(AtomicUsize::new(0));
        let ready = Arc::new(Barrier::new(RACERS));
        let racers: Vec<_> = (0..RACERS)
            .map(|_| {
                let starts = Arc::clone(&starts);
                let ready = Arc::clone(&ready);
                thread::spawn(move || {
                    ready.wait();
                    start_once(&CELL, &STARTING, || {
                        starts.fetch_add(1, Ordering::SeqCst);
                        thread::sleep(START_TAKES);
                        Some(STARTED)
                    })
                    .copied()
                })
            })
            .collect();
        for racer in racers {
            assert_eq!(racer.join().expect("racer"), Some(STARTED));
        }
        assert_eq!(starts.load(Ordering::SeqCst), 1);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn a_limit_the_process_is_over_resolves_at_the_first_sample() {
        // Any live process holds more than one byte of anonymous memory.
        assert!(process_over_limit(1).is_some());
        let runtime = Runtime::new().expect("tokio runtime");
        let anon = runtime
            .block_on(async { timeout(SETTLE, process_limit_exceeded(1)).await })
            .expect("the first sample passes a 1-byte limit");
        assert!(anon > 1, "the reading that tripped is returned: {anon}");
    }

    #[test]
    fn a_limit_above_any_process_never_resolves() {
        assert_eq!(process_over_limit(u64::MAX), None);
        let runtime = Runtime::new().expect("tokio runtime");
        let waited =
            runtime.block_on(async { timeout(SETTLE, process_limit_exceeded(u64::MAX)).await });
        assert!(waited.is_err(), "no reading passes u64::MAX: {waited:?}");
    }

    #[test]
    fn a_memory_reading_answers_until_it_is_a_sample_old() {
        // One reading, asked again just before and at one interval, then past two.
        //  - Within the interval the first reading answers and nothing is read.
        //  - At the interval a new reading is taken; one that cannot be read answers as none.
        // This test pins that a recent reading reads `/proc` at most once per interval.
        let last = Mutex::new(None);
        let start = Instant::now();
        let reads = Cell::new(0);
        let read = |bytes: Option<u64>| {
            reads.set(reads.get() + 1);
            bytes
        };
        let asks = [
            (start, Some(FIRST_ANON), Some(FIRST_ANON), 1),
            (
                start + SAMPLE_EVERY - JUST_UNDER,
                Some(LATER_ANON),
                Some(FIRST_ANON),
                1,
            ),
            (start + SAMPLE_EVERY, Some(LATER_ANON), Some(LATER_ANON), 2),
            (start + SAMPLE_EVERY * 2, None, None, 3),
            (
                start + SAMPLE_EVERY * 2 + JUST_UNDER,
                Some(LATER_ANON),
                None,
                3,
            ),
        ];
        for (i, (now, reading, want, read_count)) in asks.into_iter().enumerate() {
            assert_eq!(
                reading_within(&last, now, || read(reading)).1,
                want,
                "ask {i}"
            );
            assert_eq!(reads.get(), read_count, "reads by ask {i}");
        }
    }

    #[test]
    fn the_refusal_is_a_resources_exhausted_error() {
        assert!(matches!(
            over_process_limit(2, 1),
            DataFusionError::ResourcesExhausted(msg) if msg.contains("process memory limit")
        ));
    }
}
