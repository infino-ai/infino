// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! What each SQL statement holds, so the one that fills the process can be told from the ones
//! running beside it.
//!
//! The process memory limit reads the whole process. The share of it that can be put to one
//! statement is the result it has collected ([`collect_unless_stopped`]) and what its sorts, joins
//! and aggregates reserve, through the memory pool their task context carries. [`metered`] puts a
//! pool in between that counts it. The batches on their way through a plan are not held by it, so
//! they are counted apart, as how much the statement has read ([`StatementMemory::batch_passed`]).
//!
//! Scans, search and batches reserve nothing, so the statement holding the most is often not the
//! one filling the process. Over the limit, the statements are told apart by what each grew since
//! the previous reading ([`StatementMemory::is_outweighed`]).

use std::{
    fmt,
    future::{Future, ready},
    ptr,
    sync::{
        Arc, Mutex, PoisonError, Weak,
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};

use arrow_array::RecordBatch;
use datafusion::{
    error::Result as DfResult,
    execution::{
        TaskContext,
        memory_pool::{MemoryConsumer, MemoryLimit, MemoryPool, MemoryReservation},
    },
    physical_plan::SendableRecordBatchStream,
};
use futures::TryStreamExt;
use tokio_util::sync::CancellationToken;

use super::{
    resident::{ROOM_WAIT, statement_stopped, stopped_memory_let_go},
    stop::Stopped,
};
use crate::runtime_metrics::ingest::visible_array_bytes;

/// Readings over the limit closer together than this weigh the growth the earlier one measured,
/// so the statements that see the same reading weigh the same growth.
const GROWTH_WINDOW: Duration = Duration::from_millis(20);

/// Readings over the limit further apart than this are not one stretch over it: the growth since
/// the earlier one is not weighed. Twice the interval between readings under the limit.
const STALE_READING: Duration = Duration::from_millis(200);

/// The statements that run, or were stopped and still hold memory, and when their growth was
/// last measured.
static STATEMENTS: Mutex<Statements> = Mutex::new(Statements {
    list: Vec::new(),
    measured_at: None,
    measured: false,
    span: Duration::ZERO,
});

struct Statements {
    list: Vec<Weak<StatementMemory>>,
    /// When the statements' growth was last measured, or a stretch over the limit started.
    measured_at: Option<Instant>,
    /// Whether the statements' growth since the previous reading is known: false for the first
    /// window of a stretch over the limit.
    measured: bool,
    /// The time the last measured growth took place over.
    span: Duration,
}

impl Statements {
    fn live(&self) -> impl Iterator<Item = Arc<StatementMemory>> + '_ {
        self.list.iter().filter_map(Weak::upgrade)
    }

    /// Measures what each statement grew since the previous reading over the limit, at most once
    /// per [`GROWTH_WINDOW`]. A reading after [`STALE_READING`] starts a stretch over the limit,
    /// with nothing measured yet.
    fn measure(&mut self, now: Instant) {
        let since = self.measured_at.map(|at| now.saturating_duration_since(at));
        if since.is_some_and(|since| since < GROWTH_WINDOW) {
            return;
        }
        let fresh = since.is_some_and(|since| since <= STALE_READING);
        for statement in self.live() {
            statement.measure(fresh);
        }
        self.measured_at = Some(now);
        self.measured = fresh;
        self.span = since.unwrap_or_default();
    }
}

tokio::task_local! {
    /// The statement this task runs.
    static CURRENT: Arc<StatementMemory>;
}

/// What one statement's operators have reserved and its result holds. Lives until the last of them is gone, which for
/// a stopped statement is when the work it had already started finishes.
#[derive(Debug, Default)]
pub(crate) struct StatementMemory {
    /// Also counts the result's batches.
    reserved: AtomicUsize,
    /// The bytes of results it collected and handed to its caller: still in [`Self::reserved`],
    /// but the caller holds them, so they are not memory a stopped statement lets go as its work
    /// ends.
    handed: AtomicUsize,
    /// The bytes of the batches its plan has passed on, at every meter in it, the root's too: a
    /// result's bytes count here and in [`Self::reserved`] both. A measure of how fast it moves
    /// data, not of what it holds.
    read: AtomicU64,
    /// [`Self::reserved`] and [`Self::read`] at the last reading over the limit.
    reserved_then: AtomicUsize,
    read_then: AtomicU64,
    /// What its reservations grew by between the last two readings over the limit, and what it
    /// read between them.
    reserved_lately: AtomicU64,
    read_lately: AtomicU64,
    /// What it held when it was stopped. It is weighed at that until it is gone, as its memory is
    /// on its way back.
    held_at_stop: AtomicUsize,
    finished: AtomicBool,
    /// The statement's stop (see `memory::stop`): its work is refused more memory once it is
    /// cancelled.
    stop: CancellationToken,
}

impl StatementMemory {
    /// A statement about to run, weighed against the others from now on.
    pub(crate) fn start() -> Arc<Self> {
        let statement = Arc::new(Self::default());
        let mut statements = STATEMENTS.lock().unwrap_or_else(PoisonError::into_inner);
        statements
            .list
            .retain(|statement| statement.strong_count() > 0);
        statements.list.push(Arc::downgrade(&statement));
        statement
    }

    /// `work`, with what the plans it collects reserve counted to this statement.
    pub(crate) fn scope<F: Future>(self: Arc<Self>, work: F) -> impl Future<Output = F::Output> {
        CURRENT.scope(self, work)
    }

    /// The statement's stop, which its caller cancels unless the statement succeeds.
    pub(crate) fn stop(&self) -> &CancellationToken {
        &self.stop
    }

    /// The statement ran to its end, so it leaves nothing behind to give back.
    pub(crate) fn finish(&self) {
        self.finished.store(true, Ordering::Relaxed);
    }

    /// The statement was refused or cancelled, unless it had finished.
    pub(crate) fn stop_unless_finished(&self) {
        if self.finished.load(Ordering::Relaxed) {
            return;
        }
        self.held_at_stop
            .store(self.reserved.load(Ordering::Relaxed), Ordering::Relaxed);
        statement_stopped();
    }

    /// An error once the statement is stopped. Aborting its tasks ends each only where it next
    /// waits, and one sorting ready batches can take in a gigabyte before it does.
    fn still_runs(&self) -> DfResult<()> {
        if self.stop.is_cancelled() {
            return Err(Stopped.into());
        }
        Ok(())
    }

    /// An error once the statement is stopped, so `batch` never reaches the operator above;
    /// otherwise `batch` is counted to what the statement has read.
    pub(crate) fn batch_passed(&self, batch: &RecordBatch) -> DfResult<()> {
        self.still_runs()?;
        self.read.fetch_add(batch_bytes(batch), Ordering::Relaxed);
        Ok(())
    }

    /// Whether another statement is the one to stop, the process being over its limit by `excess`
    /// bytes. Weighed by what each grew since the previous reading over the limit, not by what it
    /// holds:
    ///  - one that grew less than another is spared. Growth is what its reservations grew by
    ///    plus what it read: scans, search and batches reserve nothing, so what a statement reads
    ///    stands in for what they hold. A guess, as a statement can read much and keep little;
    ///  - when none grew, or the room stopping the largest would leave lasts the fastest growth
    ///    [`ROOM_WAIT`] or more, only the largest holding the excess is stopped, and none while a
    ///    stopped one still has the excess on its way back. A small statement that just started
    ///    can grow more than a large one that got no CPU.
    ///
    /// In the first window of a stretch over the limit nothing is measured yet, so each statement
    /// with another beside it is spared for that window. The caller refuses it anyway past its
    /// tolerance.
    pub(crate) fn is_outweighed(&self, excess: u64) -> bool {
        let mut statements = STATEMENTS.lock().unwrap_or_else(PoisonError::into_inner);
        statements.measure(Instant::now());
        let others: Vec<Growth> = statements
            .live()
            .filter(|other| !ptr::eq(Arc::as_ptr(other), self))
            .map(|other| other.growth())
            .collect();
        if others.is_empty() {
            return false;
        }
        !statements.measured || outweighs(&others, self.growth(), excess, statements.span)
    }

    fn held(&self) -> usize {
        let reserved = self.reserved.load(Ordering::Relaxed);
        reserved.max(self.held_at_stop.load(Ordering::Relaxed))
    }

    /// Takes what it grew since the last reading over the limit, if that reading was `fresh`, and
    /// marks this one.
    fn measure(&self, fresh: bool) {
        let reserved = self.reserved.load(Ordering::Relaxed);
        let read = self.read.load(Ordering::Relaxed);
        let reserved_then = self.reserved_then.swap(reserved, Ordering::Relaxed);
        let read_then = self.read_then.swap(read, Ordering::Relaxed);
        let (reserved_lately, read_lately) = if fresh {
            (
                reserved.saturating_sub(reserved_then) as u64,
                read.saturating_sub(read_then),
            )
        } else {
            (0, 0)
        };
        self.reserved_lately
            .store(reserved_lately, Ordering::Relaxed);
        self.read_lately.store(read_lately, Ordering::Relaxed);
    }

    fn growth(&self) -> Growth {
        let stopped = self.stop.is_cancelled();
        Growth {
            reserved: self.reserved_lately.load(Ordering::Relaxed),
            read: self.read_lately.load(Ordering::Relaxed),
            held: self.held(),
            stopped,
            returning: match stopped {
                true => self.on_its_way_back(),
                false => 0,
            },
        }
    }

    /// What a stopped statement still holds that its caller does not: memory it lets go as its
    /// work ends.
    fn on_its_way_back(&self) -> u64 {
        let reserved = self.reserved.load(Ordering::Relaxed);
        reserved.saturating_sub(self.handed.load(Ordering::Relaxed)) as u64
    }
}

/// Whether some running statement holds at least `excess` bytes, so stopping it would bring the
/// process back under its limit. Statements already stopped are giving theirs back.
pub(crate) fn a_running_statement_accounts_for(excess: u64) -> bool {
    let statements = STATEMENTS.lock().unwrap_or_else(PoisonError::into_inner);
    statements
        .live()
        .any(|statement| !statement.stop.is_cancelled() && statement.held() as u64 >= excess)
}

/// What the statements stopped, and not yet gone, still hold: memory on its way back, as their work
/// ends where it next waits.
pub(crate) fn stopped_statements_hold() -> u64 {
    let statements = STATEMENTS.lock().unwrap_or_else(PoisonError::into_inner);
    stopped_hold(statements.live())
}

fn stopped_hold(statements: impl Iterator<Item = Arc<StatementMemory>>) -> u64 {
    statements
        .filter(|statement| {
            statement.stop.is_cancelled() && !statement.finished.load(Ordering::Relaxed)
        })
        .map(|statement| statement.on_its_way_back())
        .sum()
}

impl Drop for StatementMemory {
    fn drop(&mut self) {
        if !*self.finished.get_mut() {
            stopped_memory_let_go();
        }
    }
}

/// What a statement grew between the last two readings over the limit, and what it holds.
#[derive(Clone, Copy, Debug, Default)]
struct Growth {
    reserved: u64,
    read: u64,
    held: usize,
    /// It was stopped, and what it holds is on its way back.
    stopped: bool,
    /// What a stopped statement still has on its way back; 0 while it runs.
    returning: u64,
}

impl Growth {
    fn grew(&self) -> u64 {
        self.reserved.saturating_add(self.read)
    }

    /// What the process gets back once this statement is stopped and lets go.
    fn frees(&self) -> u64 {
        match self.stopped {
            true => self.returning,
            false => self.held as u64,
        }
    }
}

/// Whether one of `others` is the statement to stop rather than `mine`, over the limit by `excess`
/// after growth measured over `span` ([`StatementMemory::is_outweighed`]).
fn outweighs(others: &[Growth], mine: Growth, excess: u64, span: Duration) -> bool {
    let running = others.iter().filter(|other| !other.stopped);
    let most = running.map(Growth::grew).fold(mine.grew(), u64::max);
    let largest = others
        .iter()
        .map(Growth::frees)
        .fold(mine.frees(), u64::max);
    if most == 0 || (largest >= excess && lasts(largest - excess, most, span)) {
        return others
            .iter()
            .any(|other| other.frees() >= excess && (other.stopped || other.held > mine.held));
    }
    others
        .iter()
        .any(|other| !other.stopped && other.grew() > mine.grew())
}

/// Whether `room` bytes take growth of `grew` bytes per `span` at least [`ROOM_WAIT`] to fill: then
/// stopping the statement that frees them is not undone by the time it has let them go.
fn lasts(room: u64, grew: u64, span: Duration) -> bool {
    u128::from(room) * span.as_nanos() >= u128::from(grew) * ROOM_WAIT.as_nanos()
}

/// The bytes of `batch`'s columns.
fn batch_bytes(batch: &RecordBatch) -> u64 {
    batch
        .columns()
        .iter()
        .map(|column| visible_array_bytes(column.as_ref()))
        .sum()
}

/// `task_ctx` with its memory pool counting to the statement this task runs, if it runs one.
pub(crate) fn metered(task_ctx: Arc<TaskContext>) -> Arc<TaskContext> {
    let Ok(statement) = CURRENT.try_with(Arc::clone) else {
        return task_ctx;
    };
    // A context is made for each execution, so this is its only holder.
    let task_ctx = match Arc::try_unwrap(task_ctx) {
        Ok(task_ctx) => task_ctx,
        Err(shared) => return shared,
    };
    let mut runtime = task_ctx.runtime_env().as_ref().clone();
    runtime.memory_pool = Arc::new(StatementPool {
        pool: runtime.memory_pool,
        statement: Arc::clone(&statement),
    });
    // Partition tasks don't carry this task's statement, so its plans find it in their context.
    let config = task_ctx.session_config().clone().with_extension(statement);
    Arc::new(
        task_ctx
            .with_runtime(Arc::new(runtime))
            .with_session_config(config),
    )
}

/// Every batch of `stream`, counted to the statement this task runs, ending with an error once
/// that is stopped. A plan over cached data can have every batch ready, and a task that never
/// waits is not aborted.
pub(crate) async fn collect_unless_stopped(
    stream: SendableRecordBatchStream,
) -> DfResult<Vec<RecordBatch>> {
    let collected = Collected {
        statement: CURRENT.try_with(Arc::clone).ok(),
        bytes: AtomicUsize::new(0),
    };
    let batches = stream
        .and_then(|batch| ready(collected.add(&batch).map(|()| batch)))
        .try_collect()
        .await;
    if batches.is_ok() {
        let bytes = collected.bytes.swap(0, Ordering::Relaxed);
        if let Some(statement) = &collected.statement {
            statement.handed.fetch_add(bytes, Ordering::Relaxed);
        }
    }
    batches
}

/// A result's batches, counted to its statement while they are held. Ones that never reach the
/// caller, as the statement was stopped, failed or was dropped, stop counting once they are freed.
struct Collected {
    statement: Option<Arc<StatementMemory>>,
    bytes: AtomicUsize,
}

impl Collected {
    fn add(&self, batch: &RecordBatch) -> DfResult<()> {
        let Some(statement) = &self.statement else {
            return Ok(());
        };
        let bytes = batch_bytes(batch) as usize;
        statement.reserved.fetch_add(bytes, Ordering::Relaxed);
        self.bytes.fetch_add(bytes, Ordering::Relaxed);
        statement.still_runs()
    }
}

impl Drop for Collected {
    fn drop(&mut self) {
        if let Some(statement) = &self.statement {
            statement
                .reserved
                .fetch_sub(*self.bytes.get_mut(), Ordering::Relaxed);
        }
    }
}

/// The connection's pool, with what is reserved through it counted to one statement.
#[derive(Debug)]
struct StatementPool {
    pool: Arc<dyn MemoryPool>,
    statement: Arc<StatementMemory>,
}

impl fmt::Display for StatementPool {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(&self.pool, f)
    }
}

impl MemoryPool for StatementPool {
    fn name(&self) -> &str {
        self.pool.name()
    }

    fn register(&self, consumer: &MemoryConsumer) {
        self.pool.register(consumer);
    }

    fn unregister(&self, consumer: &MemoryConsumer) {
        self.pool.unregister(consumer);
    }

    fn grow(&self, reservation: &MemoryReservation, additional: usize) {
        self.pool.grow(reservation, additional);
        self.statement
            .reserved
            .fetch_add(additional, Ordering::Relaxed);
    }

    fn shrink(&self, reservation: &MemoryReservation, shrink: usize) {
        self.statement.reserved.fetch_sub(shrink, Ordering::Relaxed);
        self.pool.shrink(reservation, shrink);
    }

    fn try_grow(&self, reservation: &MemoryReservation, additional: usize) -> DfResult<()> {
        self.statement.still_runs()?;
        self.pool.try_grow(reservation, additional)?;
        self.statement
            .reserved
            .fetch_add(additional, Ordering::Relaxed);
        Ok(())
    }

    fn reserved(&self) -> usize {
        self.pool.reserved()
    }

    fn memory_limit(&self) -> MemoryLimit {
        self.pool.memory_limit()
    }
}

#[cfg(test)]
mod tests {
    use arrow_array::Int64Array;
    use arrow_schema::{DataType, Field, Schema};
    use datafusion::{
        execution::memory_pool::{GreedyMemoryPool, UnboundedMemoryPool},
        physical_plan::stream::RecordBatchStreamAdapter,
    };
    use futures::{StreamExt, stream};
    use tokio::runtime::Runtime;

    use super::*;

    const HELD: usize = 1000;
    const EXCESS: u64 = 100;
    const MIB: u64 = 1 << 20;
    /// Growth measured over one window, as readings over the limit come at least that far apart.
    const SPAN: Duration = GROWTH_WINDOW;
    /// Windows in [`ROOM_WAIT`]: growth per window times this fills the room left after a stop.
    const WINDOWS_IN_ROOM_WAIT: u64 = (ROOM_WAIT.as_nanos() / SPAN.as_nanos()) as u64;
    /// Batches a plan has ready, and the one during which its statement is stopped.
    const BATCHES: usize = 10;
    const STOPPED_AT: usize = 3;

    /// A sort holding 1.4 GB that got no CPU, how far the process is over, a sort holding less,
    /// and what a small statement that just started grew.
    const LARGE_SORT_MIB: u64 = 1400;
    const SMALLER_SORT_MIB: u64 = 1000;
    const OVER_BY: u64 = 6 * MIB;
    const SMALL_GREW: u64 = MIB / 4;
    /// A scan reading 5 GB/s, whose 20 ms window fills what stopping the sort frees in 280 ms,
    /// and one reading 50 MB/s, which takes 28 s.
    const FAST_SCAN_READ: u64 = 100 * MIB;
    const SLOW_SCAN_READ: u64 = MIB;

    /// A statement that reserves `HELD` and has stopped growing, as a sort waiting on its input.
    const WAITING_SORT: Growth = Growth {
        reserved: 0,
        read: 0,
        held: HELD,
        stopped: false,
        returning: 0,
    };
    /// A wide scan filling the process: it reserves nothing, and reads on.
    const GROWING_SCAN: Growth = Growth {
        reserved: 0,
        read: 10 * HELD as u64,
        held: 0,
        stopped: false,
        returning: 0,
    };

    fn holding(held: u64) -> Growth {
        Growth {
            held: held as usize,
            ..Growth::default()
        }
    }

    fn reading(read: u64) -> Growth {
        Growth {
            read,
            ..Growth::default()
        }
    }

    /// Stopped while it held `held`, with `returning` of it still reserved.
    fn stopped(held: u64, returning: u64) -> Growth {
        Growth {
            stopped: true,
            returning,
            ..holding(held)
        }
    }

    /// Judged from every statement's side, so a rule that spares them all fails too. The rule reads
    /// no limit, so these hold at any limit.
    #[test]
    fn when_none_grows_fast_only_the_largest_holding_the_excess_is_stopped() {
        let sort = holding(LARGE_SORT_MIB * MIB);
        let smaller_sort = holding(SMALLER_SORT_MIB * MIB);
        let small = Growth {
            reserved: SMALL_GREW / 2,
            read: SMALL_GREW / 2,
            ..holding(SMALL_GREW)
        };
        // (the statements, which of them are refused)
        let cases = [
            (vec![sort, small], vec![0]),
            (vec![smaller_sort, sort, small], vec![1]),
            ([vec![sort], vec![small; 100]].concat(), vec![0]),
            (vec![sort, reading(SLOW_SCAN_READ), small], vec![0]),
            // Already being stopped, and still reserving what it held: those beside it wait for it.
            (
                vec![stopped(LARGE_SORT_MIB * MIB, LARGE_SORT_MIB * MIB), small],
                vec![],
            ),
            // Stopped, but what it reserved is already let go: it gives nothing more back.
            (vec![stopped(LARGE_SORT_MIB * MIB, 0), small], vec![1]),
            (vec![stopped(LARGE_SORT_MIB * MIB, 0), sort, small], vec![1]),
            // No one accounts for the excess, or one fills what a stop frees fast: growth decides.
            (vec![Growth::default(), small], vec![1]),
            (vec![sort, reading(FAST_SCAN_READ), small], vec![1]),
        ];
        for (statements, want) in cases {
            let refused: Vec<usize> = (0..statements.len())
                .filter(|&mine| {
                    let mut others = statements.clone();
                    let mine = others.remove(mine);
                    !mine.stopped && !outweighs(&others, mine, OVER_BY, SPAN)
                })
                .collect();
            assert_eq!(
                refused,
                want,
                "of {:?}",
                &statements[..statements.len().min(3)]
            );
        }
    }

    /// Stopping the largest is what frees memory while the room it leaves outlasts how long a stop
    /// takes to give memory back; growth decides once the fastest grower fills it sooner.
    #[test]
    fn the_largest_is_stopped_while_the_room_it_frees_lasts_the_fastest_growth_a_room_wait() {
        let held = EXCESS + WINDOWS_IN_ROOM_WAIT * EXCESS;
        // (what the scan beside the sort read in one window, whether the sort is refused)
        let cases = [(EXCESS, true), (EXCESS + 1, false), (2 * EXCESS, false)];
        for (read, sort_refused) in cases {
            let (sort, scan) = (holding(held), reading(read));
            assert_eq!(
                !outweighs(&[scan], sort, EXCESS, SPAN),
                sort_refused,
                "the scan read {read}"
            );
            assert_eq!(
                outweighs(&[sort], scan, EXCESS, SPAN),
                sort_refused,
                "the scan read {read}"
            );
        }
        assert!(
            outweighs(&[holding(held)], reading(2 * EXCESS), EXCESS, 2 * SPAN),
            "the same growth over twice the time is half as fast"
        );
    }

    #[test]
    fn a_statement_that_reads_on_is_stopped_before_one_holding_more_that_waits() {
        assert!(
            !outweighs(&[WAITING_SORT], GROWING_SCAN, EXCESS, SPAN),
            "the scan is stopped"
        );
        assert!(
            outweighs(&[GROWING_SCAN], WAITING_SORT, EXCESS, SPAN),
            "the sort is spared"
        );
    }

    #[test]
    fn a_small_result_beside_a_scan_reading_more_is_spared() {
        // A dashboard statement returning a few rows reserves its result as it collects it.
        let dashboard = Growth {
            reserved: EXCESS,
            read: EXCESS,
            ..holding(EXCESS)
        };
        assert!(
            outweighs(&[GROWING_SCAN], dashboard, EXCESS, SPAN),
            "the small result is spared"
        );
        assert!(
            !outweighs(&[dashboard], GROWING_SCAN, EXCESS, SPAN),
            "the scan is stopped"
        );
    }

    #[test]
    fn of_two_growing_statements_the_one_that_grew_more_is_stopped() {
        let sorting = Growth {
            reserved: 20 * HELD as u64,
            read: HELD as u64,
            ..holding(HELD as u64)
        };
        assert!(
            outweighs(&[sorting], GROWING_SCAN, EXCESS, SPAN),
            "reading less than the sort reserves: spared"
        );
        assert!(!outweighs(&[GROWING_SCAN], sorting, EXCESS, SPAN));
        assert!(
            !outweighs(&[sorting], sorting, EXCESS, SPAN),
            "growing as much: neither spared"
        );
    }

    #[test]
    fn with_nothing_growing_only_a_larger_statement_that_accounts_for_the_excess_outweighs() {
        // (another's, mine, whether it outweighs mine)
        let cases = [
            (HELD, 0, true),
            (HELD, HELD - 1, true),
            (HELD, HELD, false),
            (HELD, HELD + 1, false),
            (EXCESS as usize, 0, true),
            (EXCESS as usize - 1, 0, false),
        ];
        let still = |held: usize| holding(held as u64);
        for (other, mine, want) in cases {
            let got = outweighs(&[still(0), still(other)], still(mine), EXCESS, SPAN);
            assert_eq!(got, want, "another holds {other}, this one {mine}");
        }
        assert!(!outweighs(&[], still(0), EXCESS, SPAN), "nothing else runs");
    }

    /// A stopped statement no longer grows, so by growth alone the one beside it that read the most
    /// would be stopped, however little that is. It is spared only while what the stopped one still
    /// reserves covers the excess and what this one grows for a [`ROOM_WAIT`]: what it held when
    /// stopped may be let go already.
    #[test]
    fn one_that_barely_grew_is_spared_while_a_stopped_one_still_reserves_the_excess() {
        let held = HELD as u64;
        // (another, what this one read, whether it is spared)
        let cases = [
            (stopped(held, held), 1, true),
            (stopped(held, EXCESS), 0, true),
            (stopped(held, EXCESS - 1), 0, false),
            (stopped(held, EXCESS + WINDOWS_IN_ROOM_WAIT), 1, true),
            (stopped(held, EXCESS + WINDOWS_IN_ROOM_WAIT - 1), 1, false),
            (stopped(held, 0), 1, false),
            (holding(held), 1, true),
            (stopped(held, held), held - EXCESS, false),
            // One stopped while it read much grows no more: it does not outgrow this one.
            (
                Growth {
                    read: held,
                    ..stopped(held, 0)
                },
                1,
                false,
            ),
        ];
        for (other, read, want) in cases {
            let got = outweighs(&[other], reading(read), EXCESS, SPAN);
            assert_eq!(got, want, "beside {other:?}, having read {read}");
        }
    }

    #[test]
    fn growth_is_what_changed_between_two_readings_in_one_stretch() {
        let statement = StatementMemory::default();
        statement.reserved.store(HELD, Ordering::Relaxed);
        statement.read.store(HELD as u64, Ordering::Relaxed);
        statement.measure(false);
        let first = statement.growth();
        assert_eq!(
            (first.reserved, first.read),
            (0, 0),
            "a stretch's first reading"
        );
        statement.read.fetch_add(EXCESS, Ordering::Relaxed);
        statement.measure(true);
        let growth = statement.growth();
        assert_eq!(growth.reserved, 0, "reservations stayed put");
        assert_eq!(growth.read, EXCESS, "read since the previous reading");
        statement.reserved.fetch_add(1, Ordering::Relaxed);
        statement.measure(true);
        let growth = statement.growth();
        assert_eq!((growth.reserved, growth.read), (1, 0));
        statement.reserved.store(0, Ordering::Relaxed);
        statement.measure(true);
        assert_eq!(statement.growth().reserved, 0, "given back is not grown");
    }

    #[test]
    fn readings_measure_growth_once_per_window_and_start_over_after_a_gap() {
        let mut statements = Statements {
            list: Vec::new(),
            measured_at: None,
            measured: false,
            span: Duration::ZERO,
        };
        let statement = Arc::new(StatementMemory::default());
        statements.list.push(Arc::downgrade(&statement));
        let start = Instant::now();
        statements.measure(start);
        assert!(!statements.measured, "the stretch's first reading");
        statement.read.store(EXCESS, Ordering::Relaxed);
        statements.measure(start + GROWTH_WINDOW / 2);
        assert!(
            !statements.measured,
            "within the window: not measured again"
        );
        statements.measure(start + GROWTH_WINDOW);
        assert!(statements.measured);
        assert_eq!(statement.growth().read, EXCESS);
        statements.measure(start + GROWTH_WINDOW * 2 + STALE_READING);
        assert!(!statements.measured, "after a gap, a new stretch");
        assert_eq!(statement.growth().read, 0);
    }

    #[test]
    fn a_plans_context_carries_its_statement_and_each_batch_is_counted_to_it() {
        let statement = StatementMemory::start();
        let task_ctx = Runtime::new().expect("runtime").block_on(
            Arc::clone(&statement).scope(async { metered(Arc::new(TaskContext::default())) }),
        );
        let carried = task_ctx
            .session_config()
            .get_extension::<StatementMemory>()
            .expect("carried");
        assert!(Arc::ptr_eq(&carried, &statement));
        let batch =
            RecordBatch::try_from_iter([("n", Arc::new(Int64Array::from(vec![1; 8])) as _)])
                .expect("batch");
        carried.batch_passed(&batch).expect("running");
        assert_eq!(statement.read.load(Ordering::Relaxed), batch_bytes(&batch));
        statement.stop().cancel();
        assert!(
            carried.batch_passed(&batch).is_err(),
            "stopped: not passed on"
        );
        assert_eq!(
            statement.read.load(Ordering::Relaxed),
            batch_bytes(&batch),
            "nor counted"
        );
    }

    #[test]
    fn what_a_statements_plan_reserves_is_counted_to_it() {
        let statement = StatementMemory::start();
        let task_ctx = Runtime::new().expect("runtime").block_on(
            Arc::clone(&statement).scope(async { metered(Arc::new(TaskContext::default())) }),
        );
        let pool = Arc::clone(task_ctx.memory_pool());
        let reservation = MemoryConsumer::new("sort").register(&pool);
        reservation.try_grow(HELD).expect("unbounded");
        reservation.grow(HELD);
        assert_eq!((statement.held(), pool.reserved()), (2 * HELD, 2 * HELD));
        reservation.shrink(HELD);
        assert_eq!(statement.held(), HELD);
        drop(reservation);
        assert_eq!((statement.held(), pool.reserved()), (0, 0));
    }

    #[test]
    fn a_stopped_statement_weighs_what_it_held_until_it_is_gone() {
        let statement = StatementMemory::start();
        statement.reserved.store(HELD, Ordering::Relaxed);
        statement.stop_unless_finished();
        statement.reserved.store(0, Ordering::Relaxed);
        assert_eq!(statement.held(), HELD, "still giving it back");
        assert!(!statement.growth().stopped);
        statement.stop().cancel();
        assert!(statement.growth().stopped);
    }

    #[test]
    fn a_stopped_statement_is_refused_more_memory() {
        let statement = StatementMemory::start();
        let pool: Arc<dyn MemoryPool> = Arc::new(StatementPool {
            pool: Arc::new(UnboundedMemoryPool::default()),
            statement: Arc::clone(&statement),
        });
        let reservation = MemoryConsumer::new("sort").register(&pool);
        reservation.try_grow(HELD).expect("running");
        statement.stop().cancel();
        assert!(reservation.try_grow(HELD).is_err());
        assert_eq!(pool.reserved(), HELD, "what it was refused is not reserved");
    }

    #[test]
    fn a_stopped_statement_collects_no_more_batches_and_stops_counting_them() {
        // Every batch is ready, so nothing but the stop ends the task's only poll early.
        let statement = StatementMemory::start();
        let schema = Arc::new(Schema::new(vec![Field::new("n", DataType::Int64, false)]));
        let made = Arc::new(AtomicUsize::new(0));
        let batches = stream::iter(0..BATCHES).map({
            let (statement, made) = (Arc::clone(&statement), Arc::clone(&made));
            let batch = RecordBatch::try_new(
                Arc::clone(&schema),
                vec![Arc::new(Int64Array::from_iter_values(0..1024))],
            )
            .expect("batch");
            move |at| {
                made.fetch_add(1, Ordering::Relaxed);
                if at == STOPPED_AT {
                    statement.stop().cancel();
                }
                Ok(batch.clone())
            }
        });
        let batches = Box::pin(RecordBatchStreamAdapter::new(schema, batches));
        let collected = Runtime::new()
            .expect("runtime")
            .block_on(Arc::clone(&statement).scope(collect_unless_stopped(batches)));
        assert!(collected.is_err());
        assert_eq!(made.load(Ordering::Relaxed), STOPPED_AT + 1);
        assert_eq!(
            statement.reserved.load(Ordering::Relaxed),
            0,
            "the batches it dropped no longer count"
        );
    }

    #[test]
    fn a_stopped_statement_does_not_count_the_result_it_handed_back_as_on_its_way_back() {
        let statement = StatementMemory::start();
        let schema = Arc::new(Schema::new(vec![Field::new("n", DataType::Int64, false)]));
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![Arc::new(Int64Array::from_iter_values(0..1024))],
        )
        .expect("batch");
        let batches = stream::iter(0..BATCHES).map(move |_| Ok(batch.clone()));
        let batches = Box::pin(RecordBatchStreamAdapter::new(schema, batches));
        let collected = Runtime::new()
            .expect("runtime")
            .block_on(Arc::clone(&statement).scope(collect_unless_stopped(batches)))
            .expect("collected");
        assert!(
            statement.reserved.load(Ordering::Relaxed) > 0,
            "its result counts"
        );
        drop(collected);
        statement.stop().cancel();
        assert_eq!(
            stopped_hold([Arc::clone(&statement)].into_iter()),
            0,
            "the result it handed back is not on its way back"
        );
    }

    #[test]
    fn only_a_stopped_statement_that_has_not_finished_holds_memory_on_its_way_back() {
        let statement = |stopped: bool, finished: bool| {
            let statement = Arc::new(StatementMemory::default());
            statement.reserved.store(HELD, Ordering::Relaxed);
            if stopped {
                statement.stop().cancel();
            }
            if finished {
                statement.finish();
            }
            statement
        };
        let statements = [
            statement(true, false),
            statement(true, false),
            statement(false, false),
            statement(true, true),
        ];
        assert_eq!(stopped_hold(statements.into_iter()), 2 * HELD as u64);
    }

    #[test]
    fn a_reservation_the_pool_refuses_is_not_counted() {
        let statement = StatementMemory::start();
        let pool: Arc<dyn MemoryPool> = Arc::new(StatementPool {
            pool: Arc::new(GreedyMemoryPool::new(HELD)),
            statement: Arc::clone(&statement),
        });
        let reservation = MemoryConsumer::new("sort").register(&pool);
        assert!(reservation.try_grow(HELD + 1).is_err());
        assert_eq!(statement.held(), 0);
    }

    #[test]
    fn only_a_running_statement_that_holds_the_excess_accounts_for_it() {
        let statement = StatementMemory::start();
        let excess = u64::MAX / 2;
        statement.reserved.store(excess as usize, Ordering::Relaxed);
        assert!(a_running_statement_accounts_for(excess));
        statement.stop().cancel();
        assert!(
            !a_running_statement_accounts_for(excess),
            "stopped: giving it back"
        );
    }
}
