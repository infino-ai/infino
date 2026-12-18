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
        Arc, LazyLock, Mutex, OnceLock, PoisonError,
        atomic::{AtomicU64, Ordering},
    },
    thread::{self, Thread},
    time::{Duration, Instant},
};

use datafusion::error::DataFusionError;
use tokio::{
    sync::{Mutex as AsyncMutex, watch},
    task::spawn_blocking,
};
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

/// The idle purger spends at most one part in this many of the time purging: on glibc a purge holds
/// up every thread that allocates, Python's and Node's own included.
const IDLE_PURGE_SHARE: u32 = 20;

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

/// How long after a hand-back that left the process over its limit the next waits, unless a
/// stopped statement let memory go since. A burst of statements over the limit costs one
/// hand-back.
const HAND_BACK_EVERY: Duration = SAMPLE_EVERY;

/// How long a statement that finds the process over its limit waits for room before it is refused:
/// a stopped statement holds its memory until the work it had already started finishes. An update
/// or delete holds its table's writer while its own scan waits.
pub(crate) const ROOM_WAIT: Duration = Duration::from_secs(1);

/// After a hand-back that left the process over, the next also waits this many times as long as
/// its purges took, up to [`LONGEST_REST`], where a purge holds up allocation
/// ([`PURGE_HOLDS_UP_ALLOCATION`]): on a large heap each is slow.
const FUTILE_REST: u32 = 4;

/// Half the time a statement waits for room, so a second hand-back falls inside its wait: memory a
/// statement that finished meanwhile freed is given back before the waiting one is refused.
const LONGEST_REST: Duration = Duration::from_millis(ROOM_WAIT.as_millis() as u64 / 2);

/// Whether a purge holds up every allocation while it runs: glibc's `malloc_trim` locks each heap
/// it trims, where mimalloc purges beside allocation.
const PURGE_HOLDS_UP_ALLOCATION: bool = cfg!(all(
    not(miri),
    not(feature = "mimalloc"),
    target_os = "linux",
    target_env = "gnu"
));

/// The hand-back every statement over the limit shares.
static HAND_BACK: LazyLock<HandBack> =
    LazyLock::new(|| HandBack::new(HAND_BACK_EVERY, let_go_since));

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
            let mut last = None;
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
                if !watched
                    && line.and_then(process_over_limit).is_some()
                    && idle_purge_due(last, Instant::now(), let_go_since)
                {
                    let started = Instant::now();
                    last = Some((started, hand_back_freed()));
                }
            }
        })
        .ok()
        .map(|handle| handle.thread().clone())
}

/// Whether the idle purger may purge again at `now`, after the `last` one's start and how long it
/// took: once it is [`IDLE_PURGE_SHARE`] times that ago, or a stopped statement let memory go since.
fn idle_purge_due(
    last: Option<(Instant, Duration)>,
    now: Instant,
    let_go_since: impl Fn(Instant) -> bool,
) -> bool {
    last.is_none_or(|(started, took)| {
        now.saturating_duration_since(started) >= took * IDLE_PURGE_SHARE || let_go_since(started)
    })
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

/// Give the memory the allocator holds freed back to the OS, and forget the last reading, which
/// still counts it: the next [`recent_anon_rss_bytes`] reads the process again. Returns how long the
/// purge took.
pub(crate) fn hand_back_freed() -> Duration {
    let took = purge_allocator();
    *RECENT.lock().unwrap_or_else(PoisonError::into_inner) = None;
    took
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

/// [`process_over_limit`], read again after `make_room` gives back memory no statement uses, if
/// the process reads over `limit`. `make_room` reads the process once it is done, and says how long
/// its purges took.
///
/// Memory a statement frees goes back to the allocator, which returns it to the OS only later, once
/// some thread allocates or collects again. With no statement running none may, and the next start
/// would be refused for memory no statement holds.
///
/// `kept_can_go` says whether `make_room` may let go of enough of what is kept between queries for
/// a process at the given bytes: then it runs however lately one did not help, and is told so. A
/// `last_try` may cut short the rest after a slow one ([`HandBack::over_after`]).
pub(crate) async fn process_over_limit_after_hand_back(
    limit: u64,
    last_try: bool,
    kept_can_go: impl Fn(u64) -> bool,
    make_room: impl FnOnce(bool) -> (Option<u64>, Duration) + Send + 'static,
) -> Option<u64> {
    HAND_BACK
        .over_after(
            || process_over_limit(limit),
            last_try,
            kept_can_go,
            make_room,
        )
        .await
}

/// A hand-back that left the process over its limit.
struct Futile {
    started: Instant,
    ended: Instant,
    /// How long it spent purging the allocator, which is what holds up other threads.
    purging: Duration,
    /// Whether it ran inside the rest after the one before, as a waiting statement's last try.
    cut_rest_short: bool,
}

/// One hand-back at a time. After one that left the process over its limit, the next waits
/// `every`, or longer if that one was slow ([`futile_rest`]), unless a stopped statement let memory
/// go since that one started, or what is kept between queries can go.
pub(crate) struct HandBack {
    /// The last hand-back, if it left the process over its limit. Held
    /// while one runs, by the hand-back itself: it runs on if the statement that started it is
    /// dropped, and two at once would each let go of what is kept for the same excess.
    last: Arc<AsyncMutex<Option<Futile>>>,
    every: Duration,
    /// Whether a stopped statement let memory go after an instant.
    let_go_since: fn(Instant) -> bool,
    /// Whether a slow purge calls for a longer rest ([`PURGE_HOLDS_UP_ALLOCATION`]).
    purge_holds_up: bool,
}

impl HandBack {
    pub(crate) fn new(every: Duration, let_go_since: fn(Instant) -> bool) -> Self {
        Self {
            last: Arc::new(AsyncMutex::new(None)),
            every,
            let_go_since,
            purge_holds_up: PURGE_HOLDS_UP_ALLOCATION,
        }
    }

    /// The same, with purges that hold up allocation whatever the build.
    #[cfg(test)]
    pub(crate) fn holding_up_allocation(mut self) -> Self {
        self.purge_holds_up = true;
        self
    }

    /// How long after a hand-back that left the process over, and spent `purging`, the next waits.
    fn rest_after(&self, purging: Duration) -> Duration {
        let futile = if self.purge_holds_up {
            futile_rest(purging).min(LONGEST_REST)
        } else {
            Duration::ZERO
        };
        self.every.max(futile)
    }

    /// `over`'s reading of a process over its limit, if it is still over after `purge` gives back
    /// what nothing uses and reads it again. One caller purges at a time, off the runtime's
    /// workers, as returning gigabytes takes a while, and only while the process still reads over:
    /// the others wait for it, then read again.
    ///
    /// Inside a rest `purge` runs only if what is kept can go, and is told it is resting, so it
    /// purges no more than letting that go takes. A `last_try` past `every` cuts the rest short
    /// once, so memory freed since a slow hand-back is found before a statement is refused; the
    /// next waits the rest out.
    pub(crate) async fn over_after(
        &self,
        over: impl Fn() -> Option<u64>,
        last_try: bool,
        kept_can_go: impl Fn(u64) -> bool,
        purge: impl FnOnce(bool) -> (Option<u64>, Duration) + Send + 'static,
    ) -> Option<u64> {
        over()?;
        let mut last = Arc::clone(&self.last).lock_owned().await;
        // A start that waited may find the hand-back it waited on brought the process under.
        let anon = over()?;
        let rest = last
            .as_ref()
            .filter(|futile| !(self.let_go_since)(futile.started))
            .map(|futile| {
                let since = futile.ended.elapsed();
                (
                    since,
                    since < self.rest_after(futile.purging),
                    futile.cut_rest_short,
                )
            });
        let resting = rest.is_some_and(|(_, resting, _)| resting);
        let cut_rest_short = last_try
            && rest.is_some_and(|(since, resting, cut)| resting && !cut && since >= self.every);
        let resting = resting && !cut_rest_short;
        if resting && !kept_can_go(anon) {
            return Some(anon);
        }
        spawn_blocking(move || {
            let started = Instant::now();
            let (after, purging) = purge(resting);
            *last = after.map(|_| Futile {
                started,
                ended: Instant::now(),
                purging,
                cut_rest_short,
            });
            after
        })
        .await
        .unwrap_or(Some(anon))
    }
}

/// How long to leave the allocator alone after a hand-back that spent `purging` and did not help.
fn futile_rest(purging: Duration) -> Duration {
    purging * FUTILE_REST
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
        time::{sleep, timeout},
    };

    use super::*;

    /// Longer than several samples, so a limit that was going to trip would
    /// have.
    const SETTLE: Duration = Duration::from_millis(500);
    /// A purge of a heap of several gigabytes on glibc.
    const SLOW_PURGE: Duration = Duration::from_millis(200);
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
        // What a refused statement still takes does not shrink with the cgroup: from where a
        // quarter of it reaches the least room up to where the tenth left by the share does.
        let quarter_reaches = LEAST_ROOM * LEAST_ROOM_DIVISOR;
        for bytes in [
            quarter_reaches,
            quarter_reaches + 1,
            3 * SMALL_CGROUP,
            ROOM_DECIDES_UP_TO - 1,
            ROOM_DECIDES_UP_TO,
        ] {
            assert_eq!(share_of_cgroup_limit(bytes), bytes - LEAST_ROOM, "{bytes}");
        }
        // Past it the share leaves more than the least room.
        let past = ROOM_DECIDES_UP_TO + PERCENT;
        assert_eq!(share_of_cgroup_limit(past), wide_share(past));
        // Never more than a quarter of it, so a small one still runs SQL.
        for bytes in [SMALL_CGROUP, quarter_reaches - LEAST_ROOM_DIVISOR] {
            assert_eq!(share_of_cgroup_limit(bytes), bytes - bytes / 4, "{bytes}");
        }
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
    fn giving_memory_back_takes_a_new_reading() {
        // A reading, memory given back, and a reading again, all inside the time a reading is kept.
        // This test pins that the cache stops seeing the memory it gave back as still held.
        let taken = || reading_within(&RECENT, Instant::now(), status_anon_rss_bytes).0;
        let before = taken();
        hand_back_freed();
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

    /// No stopped statement lets memory go, so the window alone decides.
    fn never_let_go(_: Instant) -> bool {
        false
    }

    /// No cache has anything to let go.
    fn nothing_kept(_: u64) -> bool {
        false
    }

    /// A test hand-back that counts itself in `purges` and reads `after` once it is done.
    fn counting(
        purges: &Arc<AtomicUsize>,
        after: Option<u64>,
    ) -> impl FnOnce(bool) -> (Option<u64>, Duration) + Send + 'static {
        let purges = Arc::clone(purges);
        move |_| {
            purges.fetch_add(1, Ordering::AcqRel);
            (after, Duration::ZERO)
        }
    }

    /// A start over the limit hands back before it is refused: it goes ahead once the process reads
    /// under the limit again, and is refused only if it still reads over. Under the limit, nothing
    /// is handed back.
    #[tokio::test]
    async fn a_start_over_the_limit_is_refused_only_if_a_hand_back_leaves_it_over() {
        for (freed, refused) in [(true, None), (false, Some(OVER))] {
            let purges = Arc::new(AtomicUsize::new(0));
            let read = HandBack::new(Duration::ZERO, never_let_go)
                .over_after(
                    || Some(OVER),
                    false,
                    nothing_kept,
                    counting(&purges, refused),
                )
                .await;
            assert_eq!(read, refused, "freed: {freed}");
            assert_eq!(
                purges.load(Ordering::Acquire),
                1,
                "one hand-back before the start is refused"
            );
        }
    }

    /// A start under the limit goes ahead without reaching the hand-back at all: no purge, and
    /// no wait on one in flight.
    #[tokio::test]
    async fn a_start_under_the_limit_never_reaches_the_hand_back() {
        let hand_back = HandBack::new(Duration::ZERO, never_let_go);
        let purges = Arc::new(AtomicUsize::new(0));
        let _in_flight = hand_back.last.lock().await;
        let read = timeout(
            NEVER_WAITS,
            hand_back.over_after(|| None, false, nothing_kept, counting(&purges, None)),
        )
        .await
        .expect("an under-limit start never waits on a hand-back in flight");
        assert_eq!(read, None, "the start goes ahead");
        assert_eq!(purges.load(Ordering::Acquire), 0, "and hands nothing back");
    }

    /// A start over the limit that waited on another's hand-back reads the process again before
    /// it hands back: once the one it waited on brought the process under, it goes ahead without
    /// one of its own.
    #[tokio::test]
    async fn a_start_that_waited_hands_back_only_if_still_over() {
        let hand_back = HandBack::new(Duration::ZERO, never_let_go);
        let purges = Arc::new(AtomicUsize::new(0));
        let freed = Cell::new(false);
        let in_flight = hand_back.last.lock().await;
        let mut start = pin!(hand_back.over_after(
            || (!freed.get()).then_some(OVER),
            false,
            nothing_kept,
            counting(&purges, Some(OVER)),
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
        assert_eq!(
            purges.load(Ordering::Acquire),
            0,
            "and hands nothing back itself"
        );
    }

    /// Two starts queued on a hand-back in flight share one: the first purges and the second, inside
    /// the window, only reads again. This pins that a start reads the window under the same guard
    /// its purge runs under; reading it under a guard of its own lets the second in between.
    #[tokio::test]
    async fn two_starts_queued_on_a_hand_back_in_flight_purge_once() {
        let hand_back = HandBack::new(NEVER_AGAIN, never_let_go);
        let purges = Arc::new(AtomicUsize::new(0));
        let in_flight = hand_back.last.lock().await;
        let mut first = pin!(hand_back.over_after(
            || Some(OVER),
            false,
            nothing_kept,
            counting(&purges, Some(OVER))
        ));
        let mut second = pin!(hand_back.over_after(
            || Some(OVER),
            false,
            nothing_kept,
            counting(&purges, Some(OVER))
        ));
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
        assert_eq!(purges.load(Ordering::Acquire), 1, "one hand-back for both");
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
            let hand_back = Arc::new(HandBack::new(NEVER_AGAIN, never_let_go));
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
                        let purged = Arc::clone(&handed_back);
                        hand_back
                            .over_after(
                                || {
                                    (stays_over || !handed_back.load(Ordering::Acquire))
                                        .then_some(OVER)
                                },
                                false,
                                nothing_kept,
                                move |_| {
                                    purges.fetch_add(1, Ordering::AcqRel);
                                    thread::sleep(HAND_BACK_TAKES);
                                    purged.store(true, Ordering::Release);
                                    (stays_over.then_some(OVER), Duration::ZERO)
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
            let hand_back = HandBack::new(every, never_let_go);
            let purges = Arc::new(AtomicUsize::new(0));
            for _ in 0..2 {
                let read = hand_back
                    .over_after(
                        || Some(OVER),
                        false,
                        nothing_kept,
                        counting(&purges, Some(OVER)),
                    )
                    .await;
                assert_eq!(read, Some(OVER), "window {every:?}: each start reads again");
                // Past the rest a hand-back this quick calls for.
                sleep(SAMPLE_EVERY).await;
            }
            assert_eq!(
                purges.load(Ordering::Acquire),
                hand_backs,
                "window {every:?}"
            );
        }
    }

    /// A purge of a large heap takes a while even when it returns nothing, and holds up allocation
    /// meanwhile. After one that did not help the next waits longer, but not for good.
    #[tokio::test]
    async fn a_slow_futile_hand_back_holds_the_next_off_for_longer() {
        let hand_back = HandBack::new(HAND_BACK_EVERY, never_let_go).holding_up_allocation();
        let purges = Arc::new(AtomicUsize::new(0));
        let start = || {
            let purge = counting(&purges, Some(OVER));
            let slow = move |_| (purge(false).0, ROOM_WAIT);
            hand_back.over_after(|| Some(OVER), false, nothing_kept, slow)
        };
        start().await;
        sleep(HAND_BACK_EVERY * 2).await;
        start().await;
        assert_eq!(purges.load(Ordering::Acquire), 1, "the second is held off");
        sleep(LONGEST_REST).await;
        start().await;
        assert_eq!(purges.load(Ordering::Acquire), 2, "and not for good");
    }

    #[test]
    fn the_rest_grows_with_the_purge_up_to_the_longest() {
        let hand_back = HandBack::new(HAND_BACK_EVERY, never_let_go).holding_up_allocation();
        assert!(hand_back.rest_after(HAND_BACK_EVERY) > HAND_BACK_EVERY * 2);
        assert_eq!(hand_back.rest_after(ROOM_WAIT), LONGEST_REST);
    }

    /// Where a purge does not hold up allocation, a slow one calls for no longer rest.
    #[test]
    fn a_purge_beside_allocation_calls_for_no_longer_rest() {
        let mut hand_back = HandBack::new(HAND_BACK_EVERY, never_let_go);
        hand_back.purge_holds_up = false;
        assert_eq!(hand_back.rest_after(ROOM_WAIT), HAND_BACK_EVERY);
    }

    /// Waiting statements' last tries cut a rest short once between them, so they cannot keep the
    /// allocator purging back to back.
    #[tokio::test]
    async fn last_tries_cut_a_rest_short_once() {
        let hand_back = HandBack::new(HAND_BACK_EVERY, never_let_go).holding_up_allocation();
        let purges = Arc::new(AtomicUsize::new(0));
        let start = |last_try| {
            let purge = counting(&purges, Some(OVER));
            let slow = move |_| (purge(false).0, ROOM_WAIT);
            hand_back.over_after(|| Some(OVER), last_try, nothing_kept, slow)
        };
        start(false).await;
        sleep(HAND_BACK_EVERY * 2).await;
        start(false).await;
        assert_eq!(purges.load(Ordering::Acquire), 1, "a middle try rests");
        start(true).await;
        assert_eq!(
            purges.load(Ordering::Acquire),
            2,
            "a last try cuts it short"
        );
        sleep(HAND_BACK_EVERY * 2).await;
        start(true).await;
        assert_eq!(
            purges.load(Ordering::Acquire),
            2,
            "the next last try waits the rest out"
        );
    }

    /// Inside a rest a hand-back runs only to let kept memory go, and is told it is resting.
    #[tokio::test]
    async fn a_hand_back_inside_a_rest_is_told_so() {
        let hand_back = HandBack::new(NEVER_AGAIN, never_let_go);
        let resting = Arc::new(Mutex::new(Vec::new()));
        for kept in [false, true] {
            let resting = Arc::clone(&resting);
            hand_back
                .over_after(
                    || Some(OVER),
                    false,
                    move |_| kept,
                    move |rest| {
                        resting.lock().expect("lock").push(rest);
                        (Some(OVER), Duration::ZERO)
                    },
                )
                .await;
        }
        assert_eq!(*resting.lock().expect("lock"), vec![false, true]);
    }

    /// Only the purge holds up allocation: a wait for another's, or letting caches go, calls for no
    /// rest.
    #[tokio::test]
    async fn a_slow_hand_back_with_a_quick_purge_holds_off_no_longer() {
        let hand_back = HandBack::new(Duration::ZERO, never_let_go);
        let purges = Arc::new(AtomicUsize::new(0));
        for _ in 0..2 {
            let purge = counting(&purges, Some(OVER));
            let slow = move |_| {
                thread::sleep(HAND_BACK_TAKES);
                purge(false)
            };
            hand_back
                .over_after(|| Some(OVER), false, nothing_kept, slow)
                .await;
        }
        assert_eq!(purges.load(Ordering::Acquire), 2);
    }

    #[test]
    fn the_idle_purger_takes_a_small_share_of_the_time() {
        let started = Instant::now();
        let after = |took: Duration, waited, let_go: fn(Instant) -> bool| {
            idle_purge_due(Some((started, took)), started + waited, let_go)
        };
        assert!(idle_purge_due(None, started, never_let_go), "the first");
        assert!(
            after(JUST_UNDER, IDLE_PURGE_EVERY, never_let_go),
            "a quick one"
        );
        assert!(
            !after(SLOW_PURGE, IDLE_PURGE_EVERY, never_let_go),
            "a slow one"
        );
        assert!(
            after(SLOW_PURGE, IDLE_PURGE_EVERY, |_| true),
            "memory let go since"
        );
        assert!(after(
            SLOW_PURGE,
            SLOW_PURGE * IDLE_PURGE_SHARE,
            never_let_go
        ));
    }

    /// The one before may not have been allowed to let go of what is kept.
    #[tokio::test]
    async fn a_futile_hand_back_does_not_hold_off_one_that_can_let_kept_memory_go() {
        let hand_back = HandBack::new(NEVER_AGAIN, never_let_go);
        let purges = Arc::new(AtomicUsize::new(0));
        hand_back
            .over_after(
                || Some(OVER),
                false,
                nothing_kept,
                counting(&purges, Some(OVER)),
            )
            .await;
        let read = hand_back
            .over_after(
                || Some(OVER),
                false,
                |anon| anon == OVER,
                counting(&purges, None),
            )
            .await;
        assert_eq!(read, None, "the second brings the process under");
        assert_eq!(purges.load(Ordering::Acquire), 2);
    }

    /// Only a hand-back that left the process over holds the next one off, and only until a
    /// stopped statement lets memory go: then there is something new to give back.
    #[tokio::test]
    async fn only_a_futile_hand_back_holds_the_next_off_until_memory_is_let_go() {
        // The first brought the process under; it is over again, from what grew since.
        let hand_back = HandBack::new(NEVER_AGAIN, never_let_go);
        let purges = Arc::new(AtomicUsize::new(0));
        let freed = hand_back
            .over_after(|| Some(OVER), false, nothing_kept, counting(&purges, None))
            .await;
        assert_eq!(freed, None, "the first brings the process under");
        hand_back
            .over_after(
                || Some(OVER),
                false,
                nothing_kept,
                counting(&purges, Some(OVER)),
            )
            .await;
        assert_eq!(
            purges.load(Ordering::Acquire),
            2,
            "a hand-back that worked holds none off"
        );
        // Each was futile, but memory was let go since each started.
        let hand_back = HandBack::new(NEVER_AGAIN, |_| true);
        let purges = Arc::new(AtomicUsize::new(0));
        for _ in 0..2 {
            hand_back
                .over_after(
                    || Some(OVER),
                    false,
                    nothing_kept,
                    counting(&purges, Some(OVER)),
                )
                .await;
        }
        assert_eq!(
            purges.load(Ordering::Acquire),
            2,
            "memory let go since lets the next hand back"
        );
    }
}
