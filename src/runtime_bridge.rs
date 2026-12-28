// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! Sync→async bridge for sync public API on top of async storage.
//!
//! The supertable's public surface (writer.commit, reader queries,
//! tombstone-cache refresh, lazy byte-source range fetches) is sync,
//! but the storage trait + downstream object_store calls are async.
//! Every call site that crosses that boundary lands here.
//!
//! ## Two modes
//!
//! - **Ambient `multi_thread` tokio runtime present** — `block_in_place`
//!   tells the scheduler "I'm about to block this worker; rearrange,"
//!   then `Handle::block_on` drives the future on the current thread.
//!   Other tasks keep making progress on sibling workers.
//! - **No ambient runtime** — build a one-shot `current_thread` runtime
//!   and drive the future on it. Sync callers (CLI tools, rayon
//!   workers, Python bindings via PyO3) land here.
//!
//! ## Unsupported: `current_thread` ambient runtime
//!
//! `tokio::task::block_in_place` requires `multi_thread`. If a caller
//! invokes this from inside a `current_thread` tokio runtime,
//! `Handle::try_current()` returns `Ok(...)`, we take the
//! `block_in_place` branch, and tokio panics. There is no good
//! detection primitive in tokio's public API for "this handle is from
//! a current_thread runtime"; surfacing a typed error would require
//! parsing `format!("{handle:?}")` or shipping our own probe. For now
//! this is a documented requirement: async callers must run on a
//! `multi_thread` runtime (the default for `#[tokio::main]`, axum,
//! actix, etc.).

#[cfg(test)]
use std::sync::mpsc;
#[cfg(all(test, not(miri), feature = "mimalloc"))]
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::{
    any::Any,
    cell::Cell,
    fmt,
    future::Future,
    panic::{AssertUnwindSafe, catch_unwind},
    sync::{
        Arc, OnceLock,
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
    },
    thread,
    time::{Duration, Instant},
};

use rayon::{ThreadPool, ThreadPoolBuilder};
use tokio::{
    runtime::{self, Handle, Runtime},
    sync::oneshot,
    task::{self, block_in_place},
};
use tracing::{Instrument, Span, debug, error};

use crate::runtime_metrics::rss::{HANDS_BACK_PER_THREAD, collect_this_thread};

/// Fallback worker count for [`build_query_runtime`] when the host's available
/// parallelism can't be determined.
const FALLBACK_QUERY_RUNTIME_WORKERS: usize = 4;

/// 16 MiB workers instead of tokio's 2 MiB default: DataFusion planning recurses heavily on large
/// queries (2 MiB overflows near 1000 OR terms), and a stack overflow aborts, it does not error.
const QUERY_RUNTIME_WORKER_STACK: usize = 16 * 1024 * 1024;

/// How long an idle thread of the blocking pool lives. The pool runs file work and also the
/// `block_in_place` calls below, which hand the worker's core to a pool thread, so it covers threads
/// that ran as query workers too. The allocator keeps memory a thread freed until that thread
/// allocates again or exits. Tokio wakes idle threads in turn, so a steady stream of tasks keeps
/// about as many threads as start in this time, and at tokio's 10 s that is every thread a burst
/// ever started.
const IDLE_THREAD_KEEP_ALIVE: Duration = Duration::from_millis(100);

/// The most rounds of wake tasks [`collect_on_query_workers`] sends before it gives up on the
/// workers it has not reached.
const COLLECT_WAKE_ROUNDS: u32 = 20;

/// How long the shared query runtime's wake tasks go on holding their workers once no other task
/// of their round has started and no collect is under way. A worker stuck in a long poll never
/// starts its task, so this, with the round's cap, bounds what it costs the other workers: the
/// round's wakes and collects and this stall, for each round until one reaches no worker that had
/// not collected.
const COLLECT_WAKE_STALL: Duration = Duration::from_millis(4);

/// Least the shared query runtime's wake tasks may hold their workers however the round goes on,
/// so a round whose wakes keep arriving just inside [`COLLECT_WAKE_STALL`] still lets them go: well
/// above the 13 ms a 32-worker round's wakes take on a host with every core busy.
const COLLECT_ROUND_LONGEST: Duration = Duration::from_millis(50);

/// What each worker adds to the shared query runtime's round cap: the runtime wakes its workers
/// one after another and each collects before it takes its task, so a round with more workers
/// takes longer. One wake on a host with every core busy and the collect of a few hundred MiB a
/// worker freed, about 4 ms a GiB; a worker that freed more keeps the round to its cap, and
/// the round after it, within the ask's cap, wakes the workers it left.
const COLLECT_ROUND_PER_WORKER: Duration = Duration::from_millis(2);

/// The shared query runtime's hold.
const QUERY_WORKER_HOLD: RoundHold = RoundHold {
    stall: COLLECT_WAKE_STALL,
    longest: COLLECT_ROUND_LONGEST,
    per_worker: COLLECT_ROUND_PER_WORKER,
    rounds: COLLECT_WAKE_ROUNDS,
};

/// An ask's rounds all end within this many of its round caps, however many rounds still reach a
/// worker that had not collected: a held worker runs no query work.
const COLLECT_ASK_ROUND_CAPS: u32 = 4;

/// How often a held wake task, and the waking thread, check whether the whole round has started.
const COLLECT_WAIT_STEP: Duration = Duration::from_micros(100);

/// How long a round's wake tasks hold the workers they ran on, waiting for the rest of the round
/// to start. Each task holds its worker until every task of its round has started, so no worker
/// runs two of them and the round reaches as many workers as it has tasks: a task that let its
/// worker go sooner would hand the round's other tasks back to that worker, as the runtime wakes
/// the worker that parked last. The runtime wakes its workers one after another, so a round takes
/// as long as all those wakes, which on a host with far more threads than cores is milliseconds
/// each.
#[derive(Clone, Copy)]
struct RoundHold {
    /// A task lets its worker go once no other task of the round has started, and no collect has
    /// been under way, for this long.
    stall: Duration,
    /// A task lets its worker go this long after its round began, however the round goes on, or
    /// `per_worker` for each worker of the runtime if that is longer.
    longest: Duration,
    /// What each worker of the runtime adds to the round's cap.
    per_worker: Duration,
    /// The most rounds an ask sends before it gives up on the workers it has not reached.
    rounds: u32,
}

impl RoundHold {
    /// Longest a round of `workers` wake tasks holds its workers.
    fn round_cap(self, workers: usize) -> Duration {
        let per_workers = self
            .per_worker
            .saturating_mul(u32::try_from(workers).unwrap_or(u32::MAX));
        self.longest.max(per_workers)
    }
}

/// One runtime's asks for a forced collect of its workers' heaps, and the count of answers.
pub(crate) struct CollectAsks {
    /// Raised to ask every worker for one forced collect of its own heap.
    epoch: AtomicU64,
    /// The workers that began a collect since the epoch was last raised.
    collecting: AtomicUsize,
    /// The workers that collected since the epoch was last raised.
    collected: AtomicUsize,
    /// Set while an ask's wake rounds run.
    waking: AtomicBool,
    /// How long a round's wake tasks hold their workers.
    hold: RoundHold,
}

/// The asks to the shared query runtime's workers.
static QUERY_WORKER_ASKS: CollectAsks = CollectAsks::new(QUERY_WORKER_HOLD);

/// Longest a test waits for an ask's wake rounds to end: far longer than all of them take.
#[cfg(all(test, not(miri), feature = "mimalloc"))]
const ROUNDS_END_WITHIN: Duration = Duration::from_secs(5);

/// Held by every test that asks for a forced collect: an ask raises the epoch and starts the count
/// of workers that collected over, so another test's ask would answer for this one's. The idle
/// purger and statements over the process limit ask without it, but only with the process past a
/// share of its limit, which no test here brings it to.
#[cfg(all(test, not(miri), feature = "mimalloc"))]
pub(crate) fn asking_for_collects_alone() -> MutexGuard<'static, ()> {
    static ASKING: Mutex<()> = Mutex::new(());
    ASKING.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The forced collects asked for so far, read once no ask's rounds run, so the next ask is not
/// taken as covered by one under way.
#[cfg(all(test, not(miri), feature = "mimalloc"))]
pub(crate) fn collects_asked() -> u64 {
    QUERY_WORKER_ASKS.asked()
}

/// Drive `fut` to completion from a sync context. Uses the ambient
/// tokio runtime if present (via `block_in_place + Handle::block_on`),
/// otherwise builds a tiny `current_thread` runtime for the call.
///
/// Panics if called from inside a `current_thread` tokio runtime
/// (`block_in_place` requires `multi_thread`). See the module-level
/// docs.
pub(crate) fn bridge_sync_to_async<F, T>(fut: F) -> T
where
    F: Future<Output = T>,
{
    match runtime::Handle::try_current() {
        Ok(handle) => block_in_place(|| handle.block_on(fut)),
        Err(_) => build_current_thread_runtime().block_on(fut),
    }
}

/// Drive `fut` to completion from a sync context using a
/// caller-supplied runtime for the no-ambient-runtime case (instead of
/// a throwaway). The supertable query path passes its pooled
/// `query_runtime` here so a sync query issued from a plain thread
/// reuses the shared multi-thread runtime rather than spinning up a
/// one-shot one per call.
///
/// Same `current_thread`-ambient caveat as [`bridge_sync_to_async`].
pub(crate) fn bridge_on_runtime<F: Future>(fut: F, runtime: &Runtime) -> F::Output {
    // Always drive on the passed `runtime` — callers hand us the runtime the
    // future's async resources are bound to (e.g. `query_runtime`, where the
    // disk cache's coordination lives). Driving on a *different* ambient
    // runtime instead awaits those resources cross-runtime and can lose the
    // wakeup → deadlock (e.g. a cold disk-cache fetch during search). When an
    // ambient runtime is present, escape its worker via `block_in_place` so the
    // nested `block_on` is legal.
    match Handle::try_current() {
        Ok(_ambient) => block_in_place(|| runtime.handle().block_on(fut)),
        Err(_) => runtime.block_on(fut),
    }
}

/// Robust sync→async bridge for `Send + 'static` futures. Unlike
/// [`bridge_sync_to_async`], this also handles being called from inside
/// a `current_thread` runtime (where `block_in_place` is illegal and a
/// nested runtime would panic) by driving the future on a dedicated
/// thread. Used by the lazy byte-source range fetches, which can be
/// called from any context — a multi-thread query worker, a rayon
/// reader-pool thread (no ambient runtime), or a `current_thread`
/// test runtime.
///
/// Three contexts:
/// - **multi_thread ambient** — `block_in_place` + `Handle::block_on`.
/// - **`current_thread` ambient** — drive on a spawned thread with its
///   own one-shot `current_thread` runtime (can't block_in_place / nest).
/// - **no ambient runtime** — build a one-shot `current_thread` runtime
///   inline (no extra thread; this is the rayon-worker / CLI path).
pub(crate) fn bridge_sync_to_async_send<F, T>(fut: F) -> T
where
    F: Future<Output = T> + Send + 'static,
    T: Send + 'static,
{
    match runtime::Handle::try_current() {
        Ok(handle) if matches!(handle.runtime_flavor(), runtime::RuntimeFlavor::MultiThread) => {
            block_in_place(|| handle.block_on(fut))
        }
        Ok(_) => {
            let fut = fut.in_current_span();
            thread::spawn(move || build_current_thread_runtime().block_on(fut))
                .join()
                .expect("sync→async bridge worker thread panicked")
        }
        Err(_) => build_current_thread_runtime().block_on(fut),
    }
}

/// Runs `work`, which blocks. On a multi-thread runtime the runtime is told the worker blocks, so
/// its other tasks move to the worker's siblings; anywhere else (no runtime, or a current-thread
/// one, which cannot hand its tasks off) it runs in place.
pub(crate) fn off_the_worker<T>(work: impl FnOnce() -> T) -> T {
    match Handle::try_current() {
        Ok(handle) if matches!(handle.runtime_flavor(), runtime::RuntimeFlavor::MultiThread) => {
            block_in_place(work)
        }
        _ => work(),
    }
}

/// Async→rayon bridge: dispatch CPU work onto `pool` (rayon's global pool if
/// `None`) without waiting for it. `f` hands its result back through what it
/// captured, such as a channel's sender; a panic in `f` is logged as the job
/// `what` and drops that sender, so the caller sees a closed channel (see
/// [`catch_panic`]).
pub(crate) fn spawn_on<F: FnOnce() + Send + 'static>(
    pool: Option<&ThreadPool>,
    what: &'static str,
    f: F,
) {
    let job = carry_span(move || {
        let _ = catch_panic(what, f);
    });
    match pool {
        Some(pool) => pool.spawn(job),
        None => rayon::spawn(job),
    }
}

/// Run `f`, turning a panic into `None` and an error log naming the job
/// `what`. Every bridge in this file and [`run_spawned`] run their jobs
/// through it, inside [`carry_span`] so the log lands in the caller's span.
///
/// Rayon aborts the process when a job started with `spawn` panics on a pool
/// with no panic handler, which is every pool here: one query's bad decode
/// would take down every query on the server, where on tokio it fails only
/// its task. Caught, it fails only its caller, which gets [`PoolDropped`].
/// The panic hook still prints where it happened; this line adds which job,
/// in which query.
///
/// The `AssertUnwindSafe` holds because a bridged job computes a result for
/// its caller from what it was given, and changes shared state, if at all, in
/// one step that lands whole or not at all: a cache insert made under a lock
/// held over nothing that can panic, or a term-index fold whose root is
/// written after its slices. So a panic poisons no lock and leaves no state
/// half-changed. A job that changes shared state over several steps must
/// keep that true.
///
/// [`run_spawned`]: crate::utils::join::run_spawned
pub(crate) fn catch_panic<R>(what: &'static str, f: impl FnOnce() -> R) -> Option<R> {
    catch_unwind(AssertUnwindSafe(f))
        .map_err(|payload| {
            error!(
                job = what,
                panic = panic_text(&*payload),
                "pool job panicked"
            );
        })
        .ok()
}

/// A panic's message: `panic!` with a literal carries a `&str`, with
/// arguments a `String`; anything else has none.
fn panic_text(payload: &(dyn Any + Send)) -> &str {
    payload
        .downcast_ref::<&str>()
        .copied()
        .or_else(|| payload.downcast_ref::<String>().map(String::as_str))
        .unwrap_or("non-string panic payload")
}

/// Wrap `f` so it runs inside the caller's tracing span on whatever thread ends
/// up executing it.
///
/// A pool or thread hop does not carry the span with it, so without this the log
/// lines a unit of work emits lose the context of the operation that scheduled
/// it. Use it at every hand-off to another thread.
pub(crate) fn carry_span<T, F>(f: F) -> impl FnOnce() -> T + Send
where
    F: FnOnce() -> T + Send,
{
    let span = Span::current();
    move || {
        let _entered = span.enter();
        f()
    }
}

/// A pool job did not finish: it panicked (see [`catch_panic`]), or, for
/// [`run_on_own_pool`], its thread or pool could not start. `0` names the
/// job.
#[derive(Debug)]
pub(crate) struct PoolDropped(pub(crate) &'static str);

impl fmt::Display for PoolDropped {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} did not finish (it panicked, or its thread could not start)",
            self.0
        )
    }
}

impl std::error::Error for PoolDropped {}

/// Run `f` on `pool` (or the global rayon pool if `None`) and bridge the
/// result back to the awaiting async task via a oneshot, so no tokio worker
/// blocks under the compute. `what` names the job in the [`PoolDropped`] a
/// panic in `f` returns.
pub(crate) async fn run_on_pool<R, F>(
    pool: Option<&ThreadPool>,
    what: &'static str,
    f: F,
) -> Result<R, PoolDropped>
where
    F: FnOnce() -> R + Send + 'static,
    R: Send + 'static,
{
    await_pool_job(pool, what, f, Unawaited::Run).await
}

/// [`run_on_pool`] for work only its caller needs, such as one superfile's
/// match while planning a query: if the caller stops waiting (a cancelled
/// query) before a pool thread picks the job up, the job is skipped. One
/// already running finishes.
///
/// Not the default for [`run_on_pool`]: a job there may finish something
/// other tasks wait on besides its caller, and a skip would leave them
/// waiting. A match's result goes only to its caller.
pub(crate) async fn run_on_pool_while_awaited<R, F>(
    pool: &ThreadPool,
    what: &'static str,
    f: F,
) -> Result<R, PoolDropped>
where
    F: FnOnce() -> R + Send + 'static,
    R: Send + 'static,
{
    await_pool_job(Some(pool), what, f, Unawaited::Skip).await
}

/// What a queued job does when it starts and its caller has stopped waiting.
enum Unawaited {
    Run,
    Skip,
}

/// Spawn `f` on `pool` (or the global rayon pool if `None`) and await its
/// result, for [`run_on_pool`] and [`run_on_pool_while_awaited`].
async fn await_pool_job<R, F>(
    pool: Option<&ThreadPool>,
    what: &'static str,
    f: F,
    unawaited: Unawaited,
) -> Result<R, PoolDropped>
where
    F: FnOnce() -> R + Send + 'static,
    R: Send + 'static,
{
    let (tx, rx) = oneshot::channel();
    // The work runs inside the caller's span; the result is sent only once
    // the span has been left and released, so the awaiting task never
    // outruns a pool thread still holding the span open.
    let f = carry_span(move || catch_panic(what, f));
    let job = move || {
        if matches!(unawaited, Unawaited::Skip) && tx.is_closed() {
            return;
        }
        if let Some(out) = f() {
            let _ = tx.send(out);
        }
    };
    match pool {
        Some(pool) => pool.spawn(job),
        None => rayon::spawn(job),
    }
    rx.await.map_err(|_| PoolDropped(what))
}

/// [`run_on_pool`], unless the caller is blocking on this future itself:
/// one driven by a `block_on` on the caller's own thread rather than run as
/// a spawned task runs `f` inline, as no runtime worker waits under it and
/// the hop to a pool thread and back would only add a wake-up to the
/// caller's latency. A spawned task still hands `f` to the pool, so no
/// runtime worker ever blocks under the compute. Futures joined under one
/// `block_on` share its thread, so their kernels run one after another
/// there; a caller wanting them in parallel spawns them. A panic in `f`
/// returns [`PoolDropped`] either way.
pub(crate) async fn run_on_pool_unless_blocking<R, F>(
    pool: Option<&ThreadPool>,
    what: &'static str,
    f: F,
) -> Result<R, PoolDropped>
where
    F: FnOnce() -> R + Send + 'static,
    R: Send + 'static,
{
    if task::try_id().is_none() {
        return catch_panic(what, f).ok_or(PoolDropped(what));
    }
    run_on_pool(pool, what, f).await
}

/// As [`run_on_pool`], on a pool of `threads` made for this one job and
/// dropped with it, so the job's nested parallel work never steals, or is
/// stolen by, anyone else's.
pub(crate) async fn run_on_own_pool<R, F>(
    threads: usize,
    what: &'static str,
    f: F,
) -> Result<R, PoolDropped>
where
    F: FnOnce() -> R + Send + 'static,
    R: Send + 'static,
{
    let (tx, rx) = oneshot::channel();
    let f = carry_span(move || catch_panic(what, f));
    let spawned = std::thread::Builder::new()
        .name(format!("{what} driver"))
        .spawn(move || {
            let pool = match ThreadPoolBuilder::new()
                .num_threads(threads.max(1))
                .thread_name(move |i| format!("merge-{i}"))
                .build()
            {
                Ok(pool) => pool,
                // No pool, no result: the receiver reports the job as dropped.
                Err(_) => return,
            };
            if let Some(out) = pool.install(f) {
                let _ = tx.send(out);
            }
        });
    if spawned.is_err() {
        return Err(PoolDropped(what));
    }
    rx.await.map_err(|_| PoolDropped(what))
}

/// Process-wide query runtime, shared by every `Connection` and
/// `Supertable` so open handles add zero tokio workers. Never shut
/// down — the static keeps a reference until process exit, so handle
/// drops from inside a caller's async context have nothing to tear down.
static SHARED_IO_RUNTIME: OnceLock<Arc<runtime::Runtime>> = OnceLock::new();

pub(crate) fn shared_io_runtime() -> Arc<runtime::Runtime> {
    Arc::clone(
        SHARED_IO_RUNTIME
            .get_or_init(|| build_query_runtime("infino-io", Some(&QUERY_WORKER_ASKS))),
    )
}

/// Shared multi-thread runtime for driving the sync query API's async I/O.
///
/// Multi-thread is required, not just preferred: the bridges above take the
/// `block_in_place` branch once this is the ambient runtime, and
/// `block_in_place` panics on a `current_thread` runtime. Workers scale to
/// the CPU count so a cold query's per-superfile fan-out overlaps instead
/// of serializing.
///
/// `asks` gives its workers the hooks that answer them: each runtime its own, so a count is of
/// its workers alone.
fn build_query_runtime(
    thread_name: &str,
    asks: Option<&'static CollectAsks>,
) -> Arc<runtime::Runtime> {
    let workers = thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(FALLBACK_QUERY_RUNTIME_WORKERS);
    let mut builder = runtime::Builder::new_multi_thread();
    builder
        .worker_threads(workers)
        .thread_stack_size(QUERY_RUNTIME_WORKER_STACK)
        .thread_keep_alive(IDLE_THREAD_KEEP_ALIVE)
        .enable_all()
        .thread_name(thread_name);
    if let Some(asks) = asks {
        builder
            .on_thread_park(|| asks.collect_if_asked())
            .on_thread_unpark(|| asks.collect_if_asked());
    }
    Arc::new(builder.build().expect(
        "invariant: tokio Runtime build only fails on \
         catastrophic OS resource exhaustion",
    ))
}

fn build_current_thread_runtime() -> runtime::Runtime {
    runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect(
            "invariant: tokio Runtime build only fails on \
             catastrophic OS resource exhaustion",
        )
}

/// A pool of one thread, busy until the returned sender is dropped, for tests
/// that need work to sit queued on a pool.
#[cfg(test)]
pub(crate) fn held_pool() -> (ThreadPool, mpsc::Sender<()>) {
    let pool = ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .expect("pool");
    let (release, held) = mpsc::channel::<()>();
    pool.spawn(move || {
        let _ = held.recv();
    });
    (pool, release)
}

/// Have every query worker return what it holds freed to the OS. The allocator keeps memory a
/// worker freed on that worker's own heap, and memory another thread freed waits there too until
/// the worker collects, so a collect on the calling thread leaves most of what a statement's
/// partitions freed in the process. A worker collects when it next parks or wakes; one that is
/// already parked would not wake on its own, so a thread off the workers sends a round of wake
/// tasks, one per worker, each holding its worker until the whole round has started, and another
/// round while the last one reached a worker that had not collected, up to the hold's rounds,
/// [`COLLECT_WAKE_ROUNDS`] on the shared query runtime. A worker busy in a long poll is left to collect when it next parks.
/// Returns at once; an ask while one is under way is covered by it. A no-op where the allocator
/// does not keep freed memory per thread.
///
/// The count of workers that collected is reset before the ask is raised, so a worker finishing
/// the previous ask in between counts twice and the rounds can end one worker early: that worker
/// collects when it next parks.
pub(crate) fn collect_on_query_workers() {
    if let Some(runtime) = SHARED_IO_RUNTIME.get() {
        QUERY_WORKER_ASKS.ask(runtime);
    }
}

impl CollectAsks {
    const fn new(hold: RoundHold) -> Self {
        Self {
            epoch: AtomicU64::new(0),
            collecting: AtomicUsize::new(0),
            collected: AtomicUsize::new(0),
            waking: AtomicBool::new(false),
            hold,
        }
    }

    /// Ask every worker of `runtime`, whose hooks answer these asks, for one forced collect: see
    /// [`collect_on_query_workers`].
    fn ask(&'static self, runtime: &Arc<runtime::Runtime>) {
        if !HANDS_BACK_PER_THREAD || self.waking.swap(true, Ordering::AcqRel) {
            return;
        }
        // `collected` first: a collect that counts its begin after `collecting` is cleared counts
        // its end after `collected` is, so an ended collect never reads as under way.
        self.collected.store(0, Ordering::Release);
        self.collecting.store(0, Ordering::Release);
        self.epoch.fetch_add(1, Ordering::AcqRel);
        let workers = runtime.metrics().num_workers();
        let waker = Arc::clone(runtime);
        drop(runtime.spawn_blocking(move || {
            let round_cap = self.hold.round_cap(workers);
            let ask_ends = Instant::now() + round_cap.saturating_mul(COLLECT_ASK_ROUND_CAPS);
            let mut reached = self.collected.load(Ordering::Acquire);
            for _ in 0..self.hold.rounds {
                if reached >= workers || Instant::now() >= ask_ends {
                    break;
                }
                let started = Arc::new(AtomicUsize::new(0));
                let until = (Instant::now() + round_cap).min(ask_ends);
                for _ in 0..workers {
                    let started = Arc::clone(&started);
                    drop(waker.spawn(async move {
                        self.collect_if_asked();
                        started.fetch_add(1, Ordering::AcqRel);
                        self.wait_for_round(&started, workers, until);
                    }));
                }
                self.wait_for_round(&started, workers, until);
                let now = self.collected.load(Ordering::Acquire);
                if now == reached {
                    break;
                }
                reached = now;
            }
            if reached < workers {
                debug!(
                    reached,
                    workers, "a forced collect did not reach every query worker"
                );
            }
            self.waking.store(false, Ordering::Release);
        }));
    }

    /// One forced collect of this worker's heap if asked since its last. A worker thread serves
    /// one runtime, so one epoch per thread is enough.
    fn collect_if_asked(&self) {
        thread_local!(static SEEN: Cell<u64> = const { Cell::new(0) });
        let epoch = self.epoch.load(Ordering::Acquire);
        if SEEN.replace(epoch) == epoch {
            return;
        }
        self.collecting.fetch_add(1, Ordering::AcqRel);
        collect_this_thread();
        self.collected.fetch_add(1, Ordering::AcqRel);
    }

    /// Block until `started` reaches `tasks`, every task of a wake round, until none of them has
    /// started and no collect has been under way for the hold's stall, or until `until`. A worker
    /// collects as it wakes, before it takes its task, and the runtime wakes the next worker only
    /// once it has, so a collect under way is the round going on, not a stall.
    fn wait_for_round(&self, started: &AtomicUsize, tasks: usize, until: Instant) {
        let progress = || {
            (
                started.load(Ordering::Acquire),
                self.collecting.load(Ordering::Acquire),
            )
        };
        let mut seen = progress();
        let mut since = Instant::now();
        while seen.0 < tasks && Instant::now() < until {
            thread::sleep(COLLECT_WAIT_STEP);
            let now = progress();
            let under_way = now.1 > self.collected.load(Ordering::Acquire);
            if now != seen || under_way {
                seen = now;
                since = Instant::now();
            } else if since.elapsed() >= self.hold.stall {
                break;
            }
        }
    }

    /// The asks raised so far, read once no ask's rounds run, so the next ask is not taken as
    /// covered by one under way.
    #[cfg(all(test, not(miri), feature = "mimalloc"))]
    fn asked(&self) -> u64 {
        let deadline = Instant::now() + ROUNDS_END_WITHIN;
        while self.waking.load(Ordering::Acquire) && Instant::now() < deadline {
            thread::sleep(COLLECT_WAIT_STEP);
        }
        self.epoch.load(Ordering::Acquire)
    }
}

#[cfg(test)]
mod tests {
    #[cfg(target_os = "linux")]
    use std::{fs, sync::atomic::AtomicUsize};
    use std::{
        sync::atomic::{AtomicBool, Ordering},
        time::Duration,
    };

    use futures::FutureExt;

    use super::*;

    /// How long blocking work waits for the task beside it: far longer than a spawned task takes to
    /// run on a free worker.
    const BESIDE_WAITS: Duration = Duration::from_secs(5);

    /// Long enough for every wake of a round however busy the host, which a whole test run makes
    /// milliseconds each, and well under the time a test gives an ask's rounds to end.
    #[cfg(all(not(miri), feature = "mimalloc"))]
    const WHOLE_ROUND_WITHIN: Duration = Duration::from_secs(1);

    /// Holds a round's wake tasks until every one has started, and sends one round: for a runtime
    /// with no worker in a long poll, whose rounds need no stall to end, and whose one round must
    /// reach every worker on its own.
    #[cfg(all(not(miri), feature = "mimalloc"))]
    const ONE_WHOLE_ROUND: RoundHold = RoundHold {
        stall: WHOLE_ROUND_WITHIN,
        longest: WHOLE_ROUND_WITHIN,
        per_worker: Duration::ZERO,
        rounds: 1,
    };

    /// Most a round of the shared query runtime may hold its workers on a 32-worker host: a few
    /// times what its wakes take with every core busy.
    const QUERY_WORKER_HOLD_CEILING: Duration = Duration::from_millis(100);
    /// The workers [`QUERY_WORKER_HOLD_CEILING`] is for.
    const CEILING_WORKERS: usize = 32;
    /// A host with many times [`CEILING_WORKERS`], whose rounds take that much longer.
    const MANY_WORKERS: usize = 256;

    /// Allowance for the waking thread to start and to spawn each round's tasks on a busy host, on
    /// top of the rounds' own caps.
    #[cfg(all(not(miri), feature = "mimalloc"))]
    const ROUNDS_START_WITHIN: Duration = Duration::from_secs(1);

    /// Far past the time a test gives an ask's rounds to end, so rounds that end in time ended on
    /// their stall.
    #[cfg(all(not(miri), feature = "mimalloc"))]
    const STALLED_ROUND_LONGEST: Duration = Duration::from_secs(30);

    /// Lets a round's wake tasks go once none of them has started for as long as a whole round's
    /// wakes take on a busy host, and never on the cap: for a runtime with a worker in a long poll.
    #[cfg(all(not(miri), feature = "mimalloc"))]
    const STALLED_ROUND: RoundHold = RoundHold {
        stall: WHOLE_ROUND_WITHIN,
        longest: STALLED_ROUND_LONGEST,
        per_worker: Duration::ZERO,
        rounds: COLLECT_WAKE_ROUNDS,
    };

    /// Names one test's runtime threads. Linux keeps 15 characters.
    #[cfg(target_os = "linux")]
    const BURST_THREAD_NAME: &str = "infino-io-burst";
    /// Blocking tasks that run at once.
    #[cfg(target_os = "linux")]
    const BURST: usize = 64;
    /// Often enough to wake each of the burst's threads every third of a second.
    #[cfg(target_os = "linux")]
    const SHORT_TASK_EVERY: Duration = Duration::from_millis(5);
    /// Well under tokio's own 10 s keep-alive.
    #[cfg(target_os = "linux")]
    const SHRINKS_WITHIN: Duration = Duration::from_secs(5);

    /// One round of wake tasks reaches every query worker, the parked ones too, and the round ends.
    /// The runtime is the test's own, built as the shared one is, so no other test's task can hold
    /// one of its workers in a long poll, and its workers are parked before it asks, so only the ask
    /// can wake them. Its wake tasks hold their workers until the whole round has started, so the
    /// count does not hang on how fast a busy host wakes threads; and it sends one round, so a task
    /// that let its worker go early, leaving the round's other tasks to that worker, fails it rather
    /// than being covered by later rounds.
    #[cfg(all(not(miri), feature = "mimalloc"))]
    #[test]
    fn a_forced_collect_reaches_every_query_worker() {
        static ASKS: CollectAsks = CollectAsks::new(ONE_WHOLE_ROUND);
        let runtime = build_query_runtime("collect-test", Some(&ASKS));
        let workers = runtime.metrics().num_workers();
        runtime.block_on(async {});
        let asked = ASKS.asked();
        thread::sleep(BESIDE_WAITS / 50);
        ASKS.ask(&runtime);
        assert!(ASKS.asked() > asked, "the ask was raised");
        assert!(
            !ASKS.waking.load(Ordering::Acquire),
            "the wake rounds ended"
        );
        // A worker that took its task without parking collects when it parks after the round, and
        // nothing else wakes a parked worker, so every worker collecting is the round's doing.
        let deadline = Instant::now() + BESIDE_WAITS;
        while ASKS.collected.load(Ordering::Acquire) < workers && Instant::now() < deadline {
            thread::sleep(COLLECT_WAIT_STEP);
        }
        assert!(
            ASKS.collected.load(Ordering::Acquire) >= workers,
            "{} of {workers} workers collected",
            ASKS.collected.load(Ordering::Acquire)
        );
    }

    /// A worker stuck in a long poll never starts its wake task: the round's stall lets the rounds
    /// end, long before the round's cap, and every other worker still collects. The stall is a
    /// whole round's wakes on a busy host, not the shared runtime's, so the count does not hang on
    /// how fast a busy host wakes threads.
    #[cfg(all(not(miri), feature = "mimalloc"))]
    #[test]
    fn a_worker_stuck_in_a_long_poll_lets_the_wake_rounds_end() {
        static ASKS: CollectAsks = CollectAsks::new(STALLED_ROUND);
        let runtime = build_query_runtime("collect-stuck", Some(&ASKS));
        let workers = runtime.metrics().num_workers();
        let (stuck, is_stuck) = mpsc::channel::<()>();
        let (release, held) = mpsc::channel::<()>();
        let poll = runtime.spawn(async move {
            let _ = stuck.send(());
            let _ = held.recv();
        });
        is_stuck
            .recv_timeout(BESIDE_WAITS)
            .expect("a worker is in the long poll");
        let asked = ASKS.asked();
        ASKS.ask(&runtime);
        assert!(ASKS.asked() > asked, "the ask was raised");
        assert!(
            !ASKS.waking.load(Ordering::Acquire),
            "the wake rounds ended on their stall while a worker was stuck"
        );
        assert_eq!(
            ASKS.collected.load(Ordering::Acquire),
            workers - 1,
            "every worker but the stuck one collected"
        );
        drop(release);
        runtime.block_on(poll).expect("the long poll ended");
    }

    /// The shared query runtime's hold waits out more than one check of the round, lets its wake
    /// tasks go on the cap only after the stall has had its chance, holds a 32-worker host's query
    /// workers too briefly to show in a query's latency, and gives a host with more workers a
    /// longer round.
    #[test]
    fn the_query_workers_hold_stalls_and_is_capped() {
        assert!(
            QUERY_WORKER_HOLD.stall > COLLECT_WAIT_STEP,
            "the stall outlasts one check of the round"
        );
        assert!(
            QUERY_WORKER_HOLD.longest > QUERY_WORKER_HOLD.stall,
            "the cap is past the stall"
        );
        assert!(
            QUERY_WORKER_HOLD.round_cap(CEILING_WORKERS) <= QUERY_WORKER_HOLD_CEILING,
            "a round of {CEILING_WORKERS} workers holds them at most {QUERY_WORKER_HOLD_CEILING:?}"
        );
        assert!(
            QUERY_WORKER_HOLD.round_cap(MANY_WORKERS)
                >= QUERY_WORKER_HOLD.round_cap(CEILING_WORKERS) * 4,
            "the cap grows with the workers a round wakes one after another"
        );
        const { assert!(COLLECT_ASK_ROUND_CAPS > 1, "an ask has more than one round") };
    }

    /// A collect under way is the round going on: a round waits it out however long it takes,
    /// rather than taking it for a stall and leaving the next parked worker unwoken.
    #[test]
    fn a_round_waits_out_a_collect_longer_than_its_stall() {
        const STALL: Duration = Duration::from_millis(10);
        const COLLECT_TAKES: Duration = Duration::from_millis(100);
        static ASKS: CollectAsks = CollectAsks::new(RoundHold {
            stall: STALL,
            longest: Duration::from_secs(30),
            per_worker: Duration::ZERO,
            rounds: 1,
        });
        let started = Arc::new(AtomicUsize::new(0));
        // The collect begins before the round waits, as a woken worker's does before its task
        // can start, so the round does not hang on when a busy host runs this thread.
        ASKS.collecting.fetch_add(1, Ordering::AcqRel);
        let worker = {
            let started = Arc::clone(&started);
            thread::spawn(move || {
                thread::sleep(COLLECT_TAKES);
                ASKS.collected.fetch_add(1, Ordering::AcqRel);
                started.fetch_add(1, Ordering::AcqRel);
            })
        };
        let waited = Instant::now();
        ASKS.wait_for_round(&started, 1, waited + Duration::from_secs(30));
        assert!(
            waited.elapsed() >= COLLECT_TAKES,
            "the round waited {:?} for a {COLLECT_TAKES:?} collect",
            waited.elapsed()
        );
        assert_eq!(started.load(Ordering::Acquire), 1, "the task started");
        worker.join().expect("the worker ended");
    }

    /// With a worker stuck in a long poll, an ask through the shared query runtime's hold ends its
    /// rounds within the ask's cap, and leaves the stuck worker uncollected.
    #[cfg(all(not(miri), feature = "mimalloc"))]
    #[test]
    fn the_query_workers_hold_ends_the_rounds_beside_a_stuck_worker() {
        static ASKS: CollectAsks = CollectAsks::new(QUERY_WORKER_HOLD);
        let runtime = build_query_runtime("collect-prod", Some(&ASKS));
        let workers = runtime.metrics().num_workers();
        let (stuck, is_stuck) = mpsc::channel::<()>();
        let (release, held) = mpsc::channel::<()>();
        let poll = runtime.spawn(async move {
            let _ = stuck.send(());
            let _ = held.recv();
        });
        is_stuck
            .recv_timeout(BESIDE_WAITS)
            .expect("a worker is in the long poll");
        let asked = ASKS.asked();
        let started = Instant::now();
        ASKS.ask(&runtime);
        assert!(ASKS.asked() > asked, "the ask was raised");
        let took = started.elapsed();
        assert!(
            !ASKS.waking.load(Ordering::Acquire),
            "the wake rounds ended while a worker was stuck"
        );
        let ask_cap =
            QUERY_WORKER_HOLD.round_cap(workers) * COLLECT_ASK_ROUND_CAPS + ROUNDS_START_WITHIN;
        assert!(
            took <= ask_cap,
            "the rounds took {took:?}, past the ask's cap ({ask_cap:?})"
        );
        assert!(
            ASKS.collected.load(Ordering::Acquire) < workers,
            "the stuck worker did not collect"
        );
        drop(release);
        runtime.block_on(poll).expect("the long poll ended");
    }

    /// An ask whose every round reaches a worker that had not collected still ends within its
    /// cap: a held worker runs no query work, so rounds that keep making progress, each running to
    /// the round's cap, do not run on for all the rounds an ask may send. All but one worker are
    /// stuck in long polls, let go one at a time more often than a round's cap, so each round
    /// reaches the worker let go during it, and the last lets go long after the ask's cap.
    #[cfg(all(not(miri), feature = "mimalloc"))]
    #[test]
    fn an_ask_whose_every_round_reaches_a_worker_ends_within_its_cap() {
        const WORKERS: usize = 24;
        const ROUND_CAP: Duration = Duration::from_millis(150);
        const LET_GO_EVERY: Duration = Duration::from_millis(100);
        /// Far under the rounds' own run were they uncapped, about one let-go per stuck worker.
        const ENDS_WITHIN: Duration = Duration::from_millis(600);
        const HOLD: RoundHold = RoundHold {
            stall: STALLED_ROUND_LONGEST,
            longest: ROUND_CAP,
            per_worker: Duration::ZERO,
            rounds: COLLECT_WAKE_ROUNDS,
        };
        static ASKS: CollectAsks = CollectAsks::new(HOLD);
        let runtime = Arc::new(
            runtime::Builder::new_multi_thread()
                .worker_threads(WORKERS)
                .enable_all()
                .thread_name("collect-cap")
                .on_thread_park(|| ASKS.collect_if_asked())
                .on_thread_unpark(|| ASKS.collect_if_asked())
                .build()
                .expect("runtime"),
        );
        let mut releases = Vec::new();
        let mut polls = Vec::new();
        for _ in 1..WORKERS {
            let (stuck, is_stuck) = mpsc::channel::<()>();
            let (release, held) = mpsc::channel::<()>();
            polls.push(runtime.spawn(async move {
                let _ = stuck.send(());
                let _ = held.recv();
            }));
            is_stuck
                .recv_timeout(BESIDE_WAITS)
                .expect("a worker is in the long poll");
            releases.push(release);
        }
        let letting_go = thread::spawn(move || {
            for release in releases {
                thread::sleep(LET_GO_EVERY);
                drop(release);
            }
        });
        let asked = ASKS.asked();
        let started = Instant::now();
        ASKS.ask(&runtime);
        assert!(ASKS.asked() > asked, "the ask was raised");
        let took = started.elapsed();
        let ask_cap = ROUND_CAP * COLLECT_ASK_ROUND_CAPS;
        assert!(
            took <= ask_cap + ENDS_WITHIN,
            "the rounds took {took:?}, past the ask's cap ({ask_cap:?})"
        );
        assert!(
            ASKS.collected.load(Ordering::Acquire) < WORKERS,
            "the ask ended before the last worker was let go"
        );
        letting_go.join().expect("every worker let go");
        for poll in polls {
            runtime.block_on(poll).expect("the long poll ended");
        }
    }

    /// Blocking work on a runtime worker leaves the worker's other tasks running: with one worker,
    /// a task spawned beside it still runs while the work waits on it.
    #[test]
    fn blocking_work_on_a_worker_lets_its_other_tasks_run() {
        let runtime = runtime::Builder::new_multi_thread()
            .worker_threads(1)
            .build()
            .expect("runtime");
        let blocking = runtime.spawn(async {
            off_the_worker(|| {
                let (ran, beside_ran) = mpsc::channel();
                drop(Handle::current().spawn(async move { ran.send(()) }));
                beside_ran.recv_timeout(BESIDE_WAITS).is_ok()
            })
        });
        assert!(
            runtime.block_on(blocking).expect("blocking work"),
            "the task beside the blocking work ran while it waited"
        );
    }

    /// A span is only resolvable from another thread when the subscriber is the
    /// process-wide default — a thread-local one is invisible to a pool worker,
    /// which is also why these assertions would pass vacuously without it.
    /// Installed once for the binary; nothing else here sets one.
    fn assign_span_ids() {
        static INSTALLED: OnceLock<()> = OnceLock::new();
        INSTALLED.get_or_init(|| {
            let _ = tracing::subscriber::set_global_default(tracing_subscriber::registry());
        });
    }

    /// A burst of blocking work grows the pool; short tasks that follow in a steady stream, which
    /// wake the idle threads in turn, do not keep it that size.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_burst_of_blocking_work_leaves_few_threads_behind() {
        let runtime = build_query_runtime(BURST_THREAD_NAME, None);
        // Each task holds its thread until released, so the burst needs a thread per task. The
        // release is a flag, not a barrier, so a burst that falls short fails instead of hanging.
        let (running, released) = (
            Arc::new(AtomicUsize::new(0)),
            Arc::new(AtomicBool::new(false)),
        );
        for _ in 0..BURST {
            let (running, released) = (Arc::clone(&running), Arc::clone(&released));
            drop(runtime.spawn_blocking(move || {
                running.fetch_add(1, Ordering::AcqRel);
                while !released.load(Ordering::Acquire) {
                    thread::sleep(SHORT_TASK_EVERY);
                }
            }));
        }
        let workers = runtime.metrics().num_workers();
        let deadline = Instant::now() + SHRINKS_WITHIN;
        while running.load(Ordering::Acquire) < BURST && Instant::now() < deadline {
            thread::sleep(SHORT_TASK_EVERY);
        }
        // Every task runs on a thread that has its name by now.
        let mut named_threads = threads_named(BURST_THREAD_NAME);
        released.store(true, Ordering::Release);
        assert_eq!(
            running.load(Ordering::Acquire),
            BURST,
            "tasks running at once"
        );
        assert_eq!(named_threads, workers + BURST, "threads started");

        let deadline = Instant::now() + SHRINKS_WITHIN;
        while named_threads > workers + BURST / 2 {
            assert!(Instant::now() < deadline, "{named_threads} threads left");
            runtime
                .block_on(runtime.spawn_blocking(|| {}))
                .expect("short task");
            thread::sleep(SHORT_TASK_EVERY);
            named_threads = threads_named(BURST_THREAD_NAME);
        }
    }

    /// This process's threads called `name`.
    #[cfg(target_os = "linux")]
    fn threads_named(name: &str) -> usize {
        fs::read_dir("/proc/self/task")
            .expect("threads")
            .filter_map(|thread| fs::read_to_string(thread.ok()?.path().join("comm")).ok())
            .filter(|comm| comm.trim_end() == name)
            .count()
    }

    #[test]
    fn pool_work_runs_inside_the_span_that_dispatched_it() {
        assign_span_ids();
        let span = tracing::info_span!("dispatching");
        let _entered = span.enter();
        let dispatcher = Span::current().id();
        assert!(dispatcher.is_some(), "span ids must be assigned");

        let (tx, rx) = mpsc::channel();
        spawn_on(None, "span probe", move || {
            let _ = tx.send(Span::current().id());
        });

        assert_eq!(
            rx.recv().expect("pool task ran"),
            dispatcher,
            "a rayon hop must not drop the caller's span"
        );
    }

    #[test]
    fn carry_span_restores_the_span_on_a_plain_thread() {
        assign_span_ids();
        let span = tracing::info_span!("scheduling");
        let _entered = span.enter();
        let scheduler = Span::current().id();
        assert!(scheduler.is_some(), "span ids must be assigned");

        let observe = carry_span(|| Span::current().id());
        assert_eq!(
            thread::spawn(observe).join().expect("thread ran"),
            scheduler
        );
    }

    /// A caller blocking on the future runs the work on its own thread; a
    /// spawned task hands it to the pool, so no runtime worker computes.
    #[test]
    fn work_runs_inline_only_for_a_caller_blocking_on_it() {
        let pool = ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .expect("pool");
        let rt = build_current_thread_runtime();
        let caller = thread::current().id();
        let ran_on = rt.block_on(run_on_pool_unless_blocking(Some(&pool), "inline", || {
            thread::current().id()
        }));
        assert_eq!(
            ran_on.expect("ran"),
            caller,
            "a blocking caller runs it inline"
        );

        let pool = Arc::new(pool);
        let (task_thread, ran_on) = rt.block_on(async move {
            tokio::spawn(async move {
                let ran_on =
                    run_on_pool_unless_blocking(Some(&pool), "pooled", || thread::current().id())
                        .await;
                (thread::current().id(), ran_on)
            })
            .await
            .expect("task ran")
        });
        assert_ne!(
            ran_on.expect("ran"),
            task_thread,
            "a spawned task hands it to the pool"
        );
    }

    #[test]
    fn carry_span_is_harmless_with_no_span_entered() {
        assign_span_ids();
        let observe = carry_span(|| Span::current().id());
        assert_eq!(thread::spawn(observe).join().expect("thread ran"), None);
    }

    /// The regression this pins: `bridge_on_runtime` once preferred the
    /// AMBIENT runtime when one was present, driving the future on a
    /// runtime other than the one its async resources are bound to.
    /// Awaiting those resources cross-runtime can lose the wakeup — the
    /// cold disk-cache fetch during a sync search deadlocked exactly
    /// this way. The contract: always drive on the PASSED runtime; an
    /// ambient runtime only decides whether `block_in_place` is needed
    /// to make the nested `block_on` legal.
    #[test]
    fn bridge_on_runtime_drives_on_the_passed_runtime() {
        let owned = build_query_runtime("bridge-test", None);
        let owned_id = format!("{:?}", owned.handle().id());

        // No ambient runtime: drives on the passed runtime.
        let seen = bridge_on_runtime(async { format!("{:?}", Handle::current().id()) }, &owned);
        assert_eq!(
            seen, owned_id,
            "no-ambient drive must use the passed runtime"
        );

        // Ambient multi-thread runtime present: the drive must STILL land on
        // the passed runtime — under the old ambient-preferring behavior this
        // assertion fails with the ambient's id.
        let ambient = build_query_runtime("bridge-test-ambient", None);
        let owned_for_task = Arc::clone(&owned);
        let seen = ambient.block_on(async move {
            tokio::spawn(async move {
                bridge_on_runtime(
                    async { format!("{:?}", Handle::current().id()) },
                    &owned_for_task,
                )
            })
            .await
            .expect("bridge task")
        });
        assert_eq!(
            seen, owned_id,
            "an ambient runtime must not capture the drive"
        );
    }

    /// A pool of one thread, so a panicking job and the next one share it.
    fn one_thread_pool() -> ThreadPool {
        ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .expect("pool")
    }

    #[test]
    fn a_panic_in_awaited_pool_work_fails_only_its_caller() {
        // A job that panics, on a pool of ours and on rayon's global pool,
        // then a job that does not; and one that panics run inline, by a
        // caller blocking on it.
        // - Each panicking job's caller gets `PoolDropped` naming the job.
        // - The same pool runs the next job.
        // This test pins that a panic fails one query, not the process:
        // without the catch, rayon aborts this test binary, and the inline
        // panic unwinds into the caller.
        let pool = one_thread_pool();
        for pool in [Some(&pool), None] {
            let failed =
                bridge_sync_to_async(run_on_pool(pool, "job", || -> u32 { panic!("bad input") }));
            assert!(matches!(failed, Err(PoolDropped("job"))), "got {failed:?}");
            let next = bridge_sync_to_async(run_on_pool(pool, "job", || 7));
            assert_eq!(next.expect("the pool runs on"), 7);
        }
        let failed = bridge_sync_to_async(run_on_pool_unless_blocking(
            Some(&pool),
            "job",
            || -> u32 { panic!("bad input") },
        ));
        assert!(matches!(failed, Err(PoolDropped("job"))), "got {failed:?}");
    }

    #[test]
    fn a_panic_in_spawned_pool_work_closes_its_channel() {
        // A job handed off with no wait that panics before it sends, then
        // one that sends.
        // - The first job's receiver sees its sender gone.
        // - The pool runs the second job.
        // This test pins that a fire-and-forget job's panic reaches its
        // caller as a closed channel, not a process abort.
        let pool = one_thread_pool();
        let (tx, rx) = mpsc::channel::<u32>();
        spawn_on(Some(&pool), "job", move || {
            let _held = tx;
            panic!("bad input");
        });
        assert!(rx.recv().is_err(), "the panicking job's sender was dropped");
        let (tx, rx) = mpsc::channel();
        spawn_on(Some(&pool), "job", move || {
            let _ = tx.send(7);
        });
        assert_eq!(rx.recv().expect("the pool runs on"), 7);
    }

    #[test]
    fn work_nobody_waits_for_is_skipped() {
        // A busy pool, and a job queued behind it whose caller then stops
        // waiting, as a cancelled query does.
        // - Once the pool is free, the job does not run.
        // This test pins that a cancel stops queued work, not only the wait.
        let (pool, release) = held_pool();
        let ran = Arc::new(AtomicBool::new(false));
        let job_ran = Arc::clone(&ran);
        let waiting = run_on_pool_while_awaited(&pool, "job", move || {
            job_ran.store(true, Ordering::SeqCst);
        });
        let mut waiting = Box::pin(waiting);
        // The first poll queues the job; it cannot start on the held pool.
        assert!((&mut waiting).now_or_never().is_none());
        drop(waiting);
        drop(release);
        let (done, finished) = mpsc::channel();
        pool.spawn(move || {
            let _ = done.send(());
        });
        finished.recv().expect("the pool drained");
        assert!(!ran.load(Ordering::SeqCst), "the dropped job ran");
    }
}
