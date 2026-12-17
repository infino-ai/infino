// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! The process memory limit for SQL statements.
//!
//! The connection budget counts reservations, and the batches a SQL plan
//! streams between its operators are never reserved. This reads what a
//! container or cgroup memory limit kills on instead — the process's anonymous
//! resident memory — and ends a running statement once it passes the
//! process's limit.
//!
//! The limit is resolved once per process: `memory.process_limit_bytes` from
//! config when it is set (`0` sets none), otherwise [`CGROUP_LIMIT_PERCENT`]
//! of the process's cgroup memory limit — the lowest `memory.high` or
//! `memory.max` from its cgroup v2 directory up to the root
//! (`runtime_metrics::rss::cgroup_memory_limit_bytes`). With neither, there
//! is no limit.
//!
//! One sampler thread serves the whole process. While at least one statement is
//! watching it reads `RssAnon` every [`SAMPLE_EVERY`] and publishes the reading
//! on a `watch` channel; with none watching it parks. A plain thread, not a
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
use tokio::sync::{Mutex as AsyncMutex, watch};
use tracing::{info, warn};

use crate::{
    config,
    runtime_bridge::off_the_worker,
    runtime_metrics::rss::{cgroup_memory_limit_bytes, purge_allocator, status_anon_rss_bytes},
};

/// How often the sampler reads the process's anonymous memory while a
/// statement is watching. Growth that lasts longer than this is seen; a
/// shorter spike may not be.
const SAMPLE_EVERY: Duration = Duration::from_millis(100);

/// How often a statement that starts over the limit hands back the memory the allocator holds
/// freed before it reads the process again. The first such start in this window does; the others
/// only read again, so a burst of starts over the limit costs one hand-back.
const HAND_BACK_EVERY: Duration = SAMPLE_EVERY;

/// The hand-back every statement that starts over the limit shares.
static HAND_BACK: HandBack = HandBack::new(HAND_BACK_EVERY);

/// Whether a start over the limit hands back first: only where [`purge_allocator`] collects
/// mimalloc's heaps, the build the hand-back was measured on. Elsewhere the start reads the process
/// once: glibc's `malloc_trim` (the language bindings) locks and walks each heap, at a cost
/// not measured here.
const HANDS_BACK: bool = cfg!(all(not(miri), feature = "mimalloc"));

/// The sampler thread's name, as a stack dump shows it.
const SAMPLER_THREAD_NAME: &str = "infino-rss-sampler";

/// The share of the cgroup memory limit the process limit is set at: the rest
/// is left for the page cache and for what is already in flight when a
/// statement is refused.
const CGROUP_LIMIT_PERCENT: u64 = 90;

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
/// it, exact across the whole range, and never 0, which would read as no
/// limit. The whole hundreds and the remainder are scaled apart: scaling all
/// of `bytes` first would overflow near `u64::MAX`, and dividing first would
/// round a limit under 100 bytes away.
fn share_of_cgroup_limit(bytes: u64) -> u64 {
    let share =
        bytes / PERCENT * CGROUP_LIMIT_PERCENT + bytes % PERCENT * CGROUP_LIMIT_PERCENT / PERCENT;
    share.max(1)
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
            loop {
                // Nobody watching: sleep until a statement subscribes and
                // unparks this thread. An unpark that lands before the park
                // makes the park return at once, so no wake is lost.
                if publish.receiver_count() == 0 {
                    thread::park();
                    continue;
                }
                if let Some(anon) = status_anon_rss_bytes() {
                    publish.send_replace(anon);
                }
                thread::sleep(SAMPLE_EVERY);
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

/// Give the memory the allocator holds freed back to the OS, and forget the last reading, which
/// still counts it: the next [`recent_anon_rss_bytes`] reads the process again.
pub(crate) fn give_back_freed_memory() {
    purge_allocator();
    *RECENT.lock().unwrap_or_else(PoisonError::into_inner) = None;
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

/// [`process_over_limit`], read again after handing back the memory the allocator holds freed.
///
/// Memory a statement frees goes back to the allocator, which returns it to the OS only later, once
/// some thread allocates or collects again. With no statement running none may, and the next start
/// would be refused for memory no statement holds. A purge takes milliseconds, and runs only when
/// the process reads over the limit.
pub(crate) async fn process_over_limit_after_hand_back(limit: u64) -> Option<u64> {
    if !HANDS_BACK {
        return process_over_limit(limit);
    }
    HAND_BACK
        .over_after(
            || process_over_limit(limit),
            || off_the_worker(purge_allocator),
        )
        .await
}

/// One hand-back at a time, and at most one per `every`.
struct HandBack {
    /// When the last hand-back ran, held while one runs.
    last: AsyncMutex<Option<Instant>>,
    every: Duration,
}

impl HandBack {
    const fn new(every: Duration) -> Self {
        Self {
            last: AsyncMutex::const_new(None),
            every,
        }
    }

    /// `over`'s reading of a process over its limit, if it is still over after `purge` hands back
    /// what the allocator holds freed. One caller purges at a time, at most once per `every`, and
    /// only while the process still reads over: the others wait for it, then read again.
    async fn over_after(
        &self,
        over: impl Fn() -> Option<u64>,
        purge: impl FnOnce(),
    ) -> Option<u64> {
        over()?;
        {
            let mut last = self.last.lock().await;
            if last.is_none_or(|at| at.elapsed() >= self.every) {
                // A start that waited may find the hand-back it waited on brought the process under.
                over()?;
                purge();
                *last = Some(Instant::now());
            }
        }
        over()
    }
}

/// Resolves with the process's anonymous resident bytes once a sample passes
/// `limit`, and never otherwise. The caller checks the process before it
/// starts ([`process_over_limit_after_hand_back`]); this follows the sampler from there. Where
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
        pin::pin,
        sync::{
            Barrier,
            atomic::{AtomicBool, AtomicUsize},
        },
    };

    use futures::{join, poll};
    use tokio::{
        runtime::{Builder, Runtime},
        sync::Barrier as AsyncBarrier,
        time::timeout,
    };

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
    /// A limit that is not a whole number of hundreds, so the remainder counts.
    const NOT_WHOLE_HUNDREDS: u64 = 199;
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
        for bytes in [WORKER_HIGH, NOT_WHOLE_HUNDREDS, u64::MAX - 1, u64::MAX] {
            assert_eq!(share_of_cgroup_limit(bytes), wide_share(bytes), "{bytes}");
        }
        // Below 100 bytes the exact share is 0, which would read as no limit.
        assert_eq!(share_of_cgroup_limit(1), 1);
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
    fn giving_memory_back_takes_a_new_reading() {
        // A reading, memory given back, and a reading again, all inside the time a reading is kept.
        // This test pins that the cache stops seeing the memory it gave back as still held.
        let taken = || reading_within(&RECENT, Instant::now(), status_anon_rss_bytes).0;
        let before = taken();
        give_back_freed_memory();
        assert!(taken() > before, "the old reading was kept");
    }

    #[test]
    fn the_refusal_is_a_resources_exhausted_error() {
        assert!(matches!(
            over_process_limit(2, 1),
            DataFusionError::ResourcesExhausted(msg) if msg.contains("process memory limit")
        ));
    }

    /// Over the limit at any reading.
    const OVER: u64 = 1 << 33;
    /// How long a test hand-back takes: long enough that starts racing it would each run their
    /// own without the lock.
    const HAND_BACK_TAKES: Duration = Duration::from_millis(50);
    /// A window no test outlives.
    const NEVER_AGAIN: Duration = Duration::from_secs(3600);
    /// How long a start that must not wait on a hand-back is given: far longer than one read takes.
    const NEVER_WAITS: Duration = Duration::from_secs(5);

    /// A start over the limit hands back what the allocator holds freed before it is refused: it
    /// goes ahead once the process reads under the limit again, and is refused only if it still
    /// reads over. Under the limit, nothing is handed back.
    #[tokio::test]
    async fn a_start_over_the_limit_is_refused_only_if_a_hand_back_leaves_it_over() {
        for (freed, refused) in [(true, None), (false, Some(OVER))] {
            let purges = Cell::new(0);
            let over = || (!freed || purges.get() == 0).then_some(OVER);
            let read = HandBack::new(Duration::ZERO)
                .over_after(over, || purges.set(purges.get() + 1))
                .await;
            assert_eq!(read, refused, "freed: {freed}");
            assert_eq!(purges.get(), 1, "one hand-back before the start is refused");
        }
    }

    /// A start under the limit goes ahead without reaching the hand-back at all: no purge, and
    /// no wait on one in flight.
    #[tokio::test]
    async fn a_start_under_the_limit_never_reaches_the_hand_back() {
        let hand_back = HandBack::new(Duration::ZERO);
        let purges = Cell::new(0);
        let _in_flight = hand_back.last.lock().await;
        let read = timeout(
            NEVER_WAITS,
            hand_back.over_after(|| None, || purges.set(purges.get() + 1)),
        )
        .await
        .expect("an under-limit start never waits on a hand-back in flight");
        assert_eq!(read, None, "the start goes ahead");
        assert_eq!(purges.get(), 0, "and hands nothing back");
    }

    /// A start over the limit that waited on another's hand-back reads the process again before
    /// it hands back: once the one it waited on brought the process under, it goes ahead without
    /// one of its own, even with the window passed.
    #[tokio::test]
    async fn a_start_that_waited_hands_back_only_if_still_over() {
        let hand_back = HandBack::new(Duration::ZERO);
        let purges = Cell::new(0);
        let freed = Cell::new(false);
        let in_flight = hand_back.last.lock().await;
        let mut start = pin!(hand_back.over_after(
            || (!freed.get()).then_some(OVER),
            || purges.set(purges.get() + 1),
        ));
        assert!(
            poll!(start.as_mut()).is_pending(),
            "the start waits on the hand-back in flight"
        );
        freed.set(true);
        drop(in_flight);
        assert_eq!(
            start.await,
            None,
            "it reads the process the hand-back freed"
        );
        assert_eq!(purges.get(), 0, "and hands nothing back itself");
    }

    /// Two starts queued on a hand-back in flight share one: the first purges and the second, inside
    /// the window, only reads again. This pins that a start reads the window under the same guard
    /// its purge runs under; reading it under a guard of its own lets the second in between.
    #[tokio::test]
    async fn two_starts_queued_on_a_hand_back_in_flight_purge_once() {
        let hand_back = HandBack::new(NEVER_AGAIN);
        let purges = Cell::new(0);
        let in_flight = hand_back.last.lock().await;
        let mut first = pin!(hand_back.over_after(|| Some(OVER), || purges.set(purges.get() + 1)));
        let mut second = pin!(hand_back.over_after(|| Some(OVER), || purges.set(purges.get() + 1)));
        assert!(
            poll!(first.as_mut()).is_pending(),
            "the first waits on the hand-back in flight"
        );
        assert!(
            poll!(second.as_mut()).is_pending(),
            "and the second behind it"
        );
        drop(in_flight);
        assert_eq!(join!(first, second), (Some(OVER), Some(OVER)));
        assert_eq!(purges.get(), 1, "one hand-back for both");
    }

    /// Starts over the limit at once share one hand-back: the first runs it, the others wait for
    /// it and only read again, so every start reads the process after it. That holds whether the
    /// hand-back brings the process under or leaves it over, when every start is refused.
    #[test]
    fn starts_over_the_limit_at_once_share_one_hand_back() {
        let runtime = Builder::new_multi_thread()
            .worker_threads(RACERS)
            .build()
            .expect("runtime");
        for stays_over in [false, true] {
            let hand_back = Arc::new(HandBack::new(NEVER_AGAIN));
            let purges = Arc::new(AtomicUsize::new(0));
            let handed_back = Arc::new(AtomicBool::new(false));
            let together = Arc::new(AsyncBarrier::new(RACERS));
            let starts: Vec<_> = (0..RACERS)
                .map(|_| {
                    let (hand_back, purges, handed_back, together) = (
                        Arc::clone(&hand_back),
                        Arc::clone(&purges),
                        Arc::clone(&handed_back),
                        Arc::clone(&together),
                    );
                    runtime.spawn(async move {
                        together.wait().await;
                        hand_back
                            .over_after(
                                || {
                                    (stays_over || !handed_back.load(Ordering::Acquire))
                                        .then_some(OVER)
                                },
                                || {
                                    purges.fetch_add(1, Ordering::AcqRel);
                                    thread::sleep(HAND_BACK_TAKES);
                                    handed_back.store(true, Ordering::Release);
                                },
                            )
                            .await
                    })
                })
                .collect();
            let after = stays_over.then_some(OVER);
            for start in starts {
                assert_eq!(
                    runtime.block_on(start).expect("start"),
                    after,
                    "stays over {stays_over}: every start reads after the hand-back"
                );
            }
            assert_eq!(
                purges.load(Ordering::Acquire),
                1,
                "stays over {stays_over}: one hand-back for them all"
            );
        }
    }

    /// Under a limit the process stays over, a start hands back at most once per window: one
    /// inside it only reads again.
    #[tokio::test]
    async fn a_start_inside_the_window_reads_again_without_a_hand_back() {
        for (every, hand_backs) in [(NEVER_AGAIN, 1), (Duration::ZERO, 2)] {
            let hand_back = HandBack::new(every);
            let purges = Cell::new(0);
            for _ in 0..2 {
                let read = hand_back
                    .over_after(|| Some(OVER), || purges.set(purges.get() + 1))
                    .await;
                assert_eq!(read, Some(OVER), "window {every:?}: each start reads again");
            }
            assert_eq!(purges.get(), hand_backs, "window {every:?}");
        }
    }
}
