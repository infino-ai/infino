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
//! one filling the process. Over the limit, of the statements whose refusal would bring the process
//! back under, the one that grew most since the previous reading is stopped
//! ([`StatementMemory::weigh`]).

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
    resident::{
        STOPPED_LATELY, hand_back_done_since, process_limit, spared_ceiling, statement_stopped,
        stopped_memory_let_go,
    },
    stop::Stopped,
};
use crate::runtime_metrics::{ingest::visible_array_bytes, rss::status_anon_rss_bytes};

/// Readings over the limit closer together than this weigh the growth the earlier one measured,
/// so the statements that see the same reading weigh the same growth.
const GROWTH_WINDOW: Duration = Duration::from_millis(20);

/// Readings over the limit further apart than this are not one stretch over it: the growth since
/// the earlier one is not weighed. Twice the interval between readings under the limit.
const STALE_READING: Duration = Duration::from_millis(200);

/// Marks a statement no reading over the limit has seen yet: it is ranked by what it holds now.
const UNSEEN: usize = usize::MAX;

/// The statements that run, or were stopped and still hold memory, and when their growth was
/// last measured.
static STATEMENTS: Mutex<Statements> = Mutex::new(Statements {
    list: Vec::new(),
    measured_at: None,
});

/// The most a stopped statement that is gone held, while its memory is still coming back: it has
/// left [`STATEMENTS`], and its memory is back once a hand-back after it has run.
static GONE_HELD: Mutex<Option<Gone>> = Mutex::new(None);

/// A stopped statement that is gone, with what it held and the process's memory when it went.
#[derive(Clone, Copy)]
struct Gone {
    at: Instant,
    held: usize,
    anon_at_stop: u64,
}

/// What the stopped statement gone lately held, if its memory is still coming back
/// ([`Gone::still_coming`]).
fn gone_held(anon: u64, room: Room) -> Option<usize> {
    let gone = (*GONE_HELD.lock().unwrap_or_else(PoisonError::into_inner))?;
    gone.still_coming(anon, room, hand_back_done_since)
        .then_some(gone.held)
}

impl Gone {
    /// Whether its memory is still coming back to a process at `anon`: not [`Self::expired`], and
    /// the process has not grown past it ([`Room::on_its_way_back`]).
    fn still_coming(
        &self,
        anon: u64,
        room: Room,
        hand_back_done_since: impl Fn(Instant) -> bool,
    ) -> bool {
        !self.expired(hand_back_done_since) && room.on_its_way_back(self.anon_at_stop, anon)
    }

    /// Whether its memory is back, or no longer looked for: it went [`STOPPED_LATELY`] ago, or a
    /// hand-back that started after it has finished.
    fn expired(&self, hand_back_done_since: impl Fn(Instant) -> bool) -> bool {
        self.at.elapsed() >= STOPPED_LATELY || hand_back_done_since(self.at)
    }
}

/// How far a process over its limit may grow while a stopped statement's memory comes back.
#[derive(Clone, Copy, Debug)]
struct Room {
    /// The most the process may reach while a stop counts ([`spared_ceiling`]).
    ceiling: u64,
    /// How far past the stop it may grow: the tolerance, since a stopped statement's work still
    /// allocates until it next waits.
    slack: u64,
}

impl Room {
    fn new(limit: u64, tolerance: u64) -> Self {
        Self {
            ceiling: spared_ceiling(limit),
            slack: tolerance,
        }
    }

    /// Whether what a statement stopped with the process at `anon_at_stop` held still counts as on
    /// its way back to a process at `anon`: that memory only shrinks the process, so growth past
    /// the stop means something else is filling it. Never for an unknown reading (0).
    fn on_its_way_back(self, anon_at_stop: u64, anon: u64) -> bool {
        anon_at_stop > 0 && anon <= anon_at_stop.saturating_add(self.slack) && anon <= self.ceiling
    }

    /// What `other` holds that is on its way back to a process at `anon`: all of it for a stopped
    /// statement within [`Self::on_its_way_back`], none otherwise.
    fn coming_back(self, other: &Growth, anon: u64) -> usize {
        if other.stopped && self.on_its_way_back(other.anon_at_stop, anon) {
            other.held
        } else {
            0
        }
    }
}

struct Statements {
    list: Vec<Weak<StatementMemory>>,
    /// When the statements' growth was last measured, or a stretch over the limit started.
    measured_at: Option<Instant>,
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
    /// [`Self::reserved`] and [`Self::read`] at the last reading over the limit, and what it held
    /// then.
    reserved_then: AtomicUsize,
    held_then: AtomicUsize,
    read_then: AtomicU64,
    /// What its reservations grew by between the last two readings over the limit, and what it
    /// read between them.
    reserved_lately: AtomicU64,
    read_lately: AtomicU64,
    /// What it held when it was stopped. It is weighed at that until it is gone, as its memory is
    /// on its way back.
    held_at_stop: AtomicUsize,
    /// The process's memory when it was stopped, read only under a process limit; 0 if unread.
    anon_at_stop: AtomicU64,
    finished: AtomicBool,
    /// The statement's stop (see `memory::stop`): its work is refused more memory once it is
    /// cancelled.
    stop: CancellationToken,
}

impl StatementMemory {
    /// A statement about to run, weighed against the others from now on.
    pub(crate) fn start() -> Arc<Self> {
        let statement = Arc::new(Self::default());
        statement.held_then.store(UNSEEN, Ordering::Relaxed);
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
        if process_limit().is_some() {
            let anon = status_anon_rss_bytes().unwrap_or(0);
            self.anon_at_stop.store(anon, Ordering::Relaxed);
        }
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

    /// How this statement weighs against the others, the process being at `anon` bytes, past
    /// `limit` by up to `tolerance` ([`judge`] holds the rule).
    ///
    /// What stopped statements hold while it is on its way back ([`Room`]) is taken off the excess
    /// first. Of the running statements whose refusal would bring the process back under, the one
    /// that grew most since the previous reading over the limit is the one to stop, and the
    /// largest if none grew. Growth is what its reservations grew by plus what it read: scans,
    /// search and batches reserve nothing, so what a statement reads stands in for what they
    /// hold. When no refusal alone would bring the process under, the one that grew most of all
    /// is stopped.
    ///
    /// For example, a sort stopped at 1.4 GB holds it while its work unwinds, and a light
    /// statement beside it runs on: the excess is on its way back. Once the process grows past its
    /// reading at the stop by the tolerance, what grows is not the sort, and the growth decides.
    pub(crate) fn weigh(&self, anon: u64, limit: u64, tolerance: u64) -> Weight {
        let mut statements = STATEMENTS.lock().unwrap_or_else(PoisonError::into_inner);
        statements.measure(Instant::now());
        let others: Vec<Growth> = statements
            .live()
            .filter(|other| !ptr::eq(Arc::as_ptr(other), self))
            .map(|other| other.growth())
            .collect();
        let mine = self.growth();
        drop(statements);
        let room = Room::new(limit, tolerance);
        // Read after the list: a statement that went meanwhile is in one of the two.
        let gone = gone_held(anon, room).unwrap_or(0);
        let over = Over {
            anon,
            excess: anon.saturating_sub(limit),
            gone,
            room,
            past_tolerance: anon.saturating_sub(limit) >= tolerance,
        };
        judge(mine, &others, over)
    }

    fn held(&self) -> usize {
        let reserved = self.reserved.load(Ordering::Relaxed);
        reserved.max(self.held_at_stop.load(Ordering::Relaxed))
    }

    /// Takes what it grew since the last reading over the limit, if that reading was `fresh`, and
    /// marks this one, with what it held then.
    fn measure(&self, fresh: bool) {
        self.held_then.store(self.held(), Ordering::Relaxed);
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
            // A running statement is ranked as it was at the last reading, so the statements that
            // see one reading agree on the order; one started since is ranked as it is.
            held: match self.held_then.load(Ordering::Relaxed) {
                then if !stopped && then != UNSEEN => then,
                _ => self.held(),
            },
            stopped,
            anon_at_stop: self.anon_at_stop.load(Ordering::Relaxed),
        }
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
        .map(|statement| {
            let reserved = statement.reserved.load(Ordering::Relaxed);
            reserved.saturating_sub(statement.handed.load(Ordering::Relaxed)) as u64
        })
        .sum()
}

impl Drop for StatementMemory {
    fn drop(&mut self) {
        if !*self.finished.get_mut() {
            // What its work allocated between the stop and its end is coming back too.
            if *self.anon_at_stop.get_mut() > 0
                && let Some(anon) = status_anon_rss_bytes()
            {
                let held = self.held();
                let mut gone = GONE_HELD.lock().unwrap_or_else(PoisonError::into_inner);
                if gone
                    .as_ref()
                    .is_none_or(|last| last.held <= held || last.expired(hand_back_done_since))
                {
                    *gone = Some(Gone {
                        at: Instant::now(),
                        held,
                        anon_at_stop: anon,
                    });
                }
            }
            stopped_memory_let_go();
        }
    }
}

/// What a statement grew between the last two readings over the limit, and what it holds.
#[derive(Clone, Copy, Debug, Default)]
struct Growth {
    reserved: u64,
    read: u64,
    /// For a running statement, what it held at the last reading; for a stopped one, what it holds.
    held: usize,
    /// It was stopped: what it holds counts as on its way back while [`Room`] allows.
    stopped: bool,
    /// The process's memory at its stop; 0 if unread.
    anon_at_stop: u64,
}

/// How a statement weighs against the others while the process is over its limit
/// ([`StatementMemory::weigh`]).
#[derive(Clone, Copy, Debug)]
pub(crate) struct Weight {
    /// Another statement is the one to stop.
    pub(crate) outweighed: bool,
    /// It is left running.
    pub(crate) spared: bool,
}

impl Growth {
    fn grew(&self) -> u64 {
        self.reserved.saturating_add(self.read)
    }

    /// Whether refusing it would bring a process `net` bytes over back under: what it holds and
    /// grew lately covers it.
    fn helps(&self, net: u64) -> bool {
        (self.held as u64).saturating_add(self.grew()) >= net
    }

    /// The order statements are stopped in: growth first, then what it holds.
    fn rank(&self) -> (u64, usize) {
        (self.grew(), self.held)
    }
}

/// The process over its limit, as one statement judges it ([`judge`]).
#[derive(Clone, Copy, Debug)]
struct Over {
    anon: u64,
    excess: u64,
    /// What a stopped statement gone lately held, still coming back ([`gone_held`]).
    gone: usize,
    room: Room,
    past_tolerance: bool,
}

/// How `mine` weighs beside `others` ([`StatementMemory::weigh`]).
///  - What stopped statements hold while [`Room`] counts it as on its way back comes off the
///    excess, for a statement whose own refusal would not bring the process under. Nothing left:
///    it is spared.
///  - The pool is the running statements whose refusal would bring the process back under
///    ([`Growth::helps`]), or all of them if none would. Its top by [`Growth::rank`] is the one to
///    stop; a tie stops both. The rest are outweighed.
///  - Outweighed statements are spared under the tolerance. Past it, only while the top of the pool
///    would bring the process back under and the process is within [`Room`]'s ceiling.
///  - In the first window of a stretch over the limit no growth is measured yet, so the largest of
///    the pool is the one to stop.
fn judge(mine: Growth, others: &[Growth], over: Over) -> Weight {
    // A statement whose own refusal would bring the process under is not excused by memory on its
    // way back: a stop's record can outlast its memory while the next large statement grows.
    let coming_back: u64 = match mine.helps(over.excess) {
        true => 0,
        false => others
            .iter()
            .map(|other| over.room.coming_back(other, over.anon) as u64)
            .sum::<u64>()
            .saturating_add(over.gone as u64),
    };
    let net = over.excess.saturating_sub(coming_back);
    if net == 0 {
        return Weight {
            outweighed: true,
            spared: true,
        };
    }
    let running = || others.iter().filter(|other| !other.stopped);
    let pool_helps = mine.helps(net) || running().any(|other| other.helps(net));
    let in_pool = |statement: &Growth| !pool_helps || statement.helps(net);
    let top =
        in_pool(&mine) && !running().any(|other| in_pool(other) && other.rank() > mine.rank());
    let outweighed = !top;
    let spared =
        outweighed && (!over.past_tolerance || (pool_helps && over.anon <= over.room.ceiling));
    Weight { outweighed, spared }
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
    use proptest::prelude::*;
    use tokio::runtime::Runtime;

    use super::*;

    const HELD: usize = 1000;
    const EXCESS: u64 = 100;
    const TOLERANCE: u64 = 10 * EXCESS;
    const MIB: u64 = 1 << 20;
    /// Batches a plan has ready, and the one during which its statement is stopped.
    const BATCHES: usize = 10;
    const STOPPED_AT: usize = 3;

    /// A statement that reserves `HELD` and has stopped growing, as a sort waiting on its input.
    const WAITING_SORT: Growth = Growth {
        reserved: 0,
        read: 0,
        held: HELD,
        stopped: false,
        anon_at_stop: 0,
    };
    /// A wide scan filling the process: it reserves nothing, and reads on.
    const GROWING_SCAN: Growth = Growth {
        reserved: 0,
        read: 10 * HELD as u64,
        held: 0,
        stopped: false,
        anon_at_stop: 0,
    };

    /// The process's memory in the property test, within [`ROOM`]'s ceiling.
    const ANON: u64 = 10 * EXCESS;

    /// The room at the test's limit and tolerance.
    const ROOM: Room = Room {
        ceiling: 100 * EXCESS,
        slack: TOLERANCE,
    };

    /// A statement stopped with the process at `anon_at_stop`, still holding `held`.
    fn unwinding(held: usize, anon_at_stop: u64) -> Growth {
        Growth {
            held,
            stopped: true,
            anon_at_stop,
            ..Growth::default()
        }
    }

    /// The process at `anon`, `excess` over its limit, with nothing gone.
    fn over(anon: u64, excess: u64, past_tolerance: bool, room: Room) -> Over {
        Over {
            anon,
            excess,
            gone: 0,
            room,
            past_tolerance,
        }
    }

    /// The running statements of `statements` that are not spared, each judged from its own side,
    /// so a rule that spares them all fails too.
    fn refused(statements: &[Growth], over: Over) -> Vec<usize> {
        (0..statements.len())
            .filter(|&mine| {
                let mut others = statements.to_vec();
                let mine = others.remove(mine);
                !mine.stopped && !judge(mine, &others, over).spared
            })
            .collect()
    }

    fn holding(held_mib: u64) -> Growth {
        Growth {
            held: (held_mib * MIB) as usize,
            ..Growth::default()
        }
    }

    fn reading(read: u64) -> Growth {
        Growth {
            read,
            ..Growth::default()
        }
    }

    #[test]
    fn of_the_statements_whose_refusal_brings_the_process_under_the_top_grower_is_stopped() {
        let anon = 2000 * MIB;
        let room = Room {
            ceiling: u64::MAX,
            slack: 132 * MIB,
        };
        let small = Growth {
            reserved: MIB / 10,
            read: MIB / 8,
            held: (MIB / 10) as usize,
            ..Growth::default()
        };
        let light = Growth {
            held: 110 << 10,
            ..Growth::default()
        };
        let sorting = Growth {
            reserved: 145 * MIB,
            ..holding(1400)
        };
        let excess = 6 * MIB;
        // (the statements, the excess, which of them are refused)
        let cases = [
            (vec![holding(1400), small], excess, vec![0]),
            (vec![holding(1000), holding(1400), small], excess, vec![1]),
            (
                [vec![holding(1400)], vec![small; 100]].concat(),
                excess,
                vec![0],
            ),
            // What a stopped statement gives back covers the excess.
            (
                vec![unwinding(1400 * MIB as usize, anon), small],
                excess,
                vec![],
            ),
            // It does not excuse a statement whose own refusal would bring the process under:
            // a sort run again after one was stopped grows on while the last one's record counts.
            (
                vec![unwinding(1400 * MIB as usize, anon), sorting, small],
                excess,
                vec![1],
            ),
            // No refusal alone brings the process under: the top grower goes.
            (vec![Growth::default(), small], excess, vec![1]),
            // A scan reading past the excess in a window fills the process, not the waiting sort.
            (
                vec![holding(1400), reading(100 * MIB), small],
                excess,
                vec![1],
            ),
            // A sort stepping past the tolerance beside light statements.
            ([vec![sorting], vec![light; 4]].concat(), excess, vec![0]),
            // A statement reading a little beside a sort holding the excess frees nothing.
            (vec![holding(1400), reading(MIB)], 1399 * MIB, vec![0]),
            // Many small growers refill what the sort frees, but only the sort brings it under.
            (
                [vec![holding(1400)], vec![reading(MIB / 4); 300]].concat(),
                excess,
                vec![0],
            ),
            // Two sorts tied: both go, never neither.
            (vec![holding(1400), holding(1400)], excess, vec![0, 1]),
        ];
        for (statements, excess, want) in cases {
            assert_eq!(
                refused(&statements, over(anon, excess, false, room)),
                want,
                "of {:?}, {excess} over",
                &statements[..statements.len().min(3)]
            );
        }
    }

    #[test]
    fn a_statement_that_reads_on_is_stopped_before_one_holding_more_that_waits() {
        let over = over(10 * EXCESS, EXCESS, false, ROOM);
        assert_eq!(refused(&[WAITING_SORT, GROWING_SCAN], over), vec![1]);
    }

    #[test]
    fn past_the_tolerance_others_are_spared_only_while_the_one_stopped_brings_the_process_under() {
        let anon = 10 * EXCESS;
        let past = |anon| over(anon, EXCESS, true, ROOM);
        let small = reading(1);
        assert_eq!(
            refused(&[WAITING_SORT, small], past(anon)),
            vec![0],
            "the sort brings it under"
        );
        assert_eq!(
            refused(&[WAITING_SORT, small], past(ROOM.ceiling + 1)),
            vec![0, 1],
            "past the ceiling"
        );
        assert_eq!(
            refused(&[small, reading(2)], past(anon)),
            vec![0, 1],
            "no refusal alone brings it under"
        );
    }

    #[test]
    fn a_stopped_statement_spares_the_others_until_the_process_grows_past_it() {
        let at_stop = 10 * EXCESS;
        let statements = [unwinding(2 * EXCESS as usize, at_stop), reading(1)];
        for past_tolerance in [false, true] {
            let at = |anon| over(anon, EXCESS, past_tolerance, ROOM);
            assert_eq!(refused(&statements, at(at_stop)), Vec::<usize>::new());
            assert_eq!(
                refused(&statements, at(at_stop + 2 * TOLERANCE)),
                vec![1],
                "the process grew past the tolerance beside it"
            );
        }
        let gone = Over {
            gone: 2 * EXCESS as usize,
            ..over(at_stop, EXCESS, true, ROOM)
        };
        assert_eq!(
            refused(&[reading(1)], gone),
            Vec::<usize>::new(),
            "one gone is giving it back"
        );
        let partly = [
            unwinding(EXCESS as usize / 2, at_stop),
            WAITING_SORT,
            reading(1),
        ];
        assert_eq!(
            refused(&partly, over(at_stop, EXCESS, false, ROOM)),
            vec![1],
            "a stop covering part of the excess leaves the rest to the sort"
        );
    }

    /// With no growth measured yet, as in a stretch's first window, the largest whose refusal
    /// brings the process under is stopped, and light statements beside it are spared.
    #[test]
    fn with_no_growth_measured_the_largest_that_brings_the_process_under_is_stopped() {
        for past_tolerance in [false, true] {
            let over = over(10 * EXCESS, EXCESS, past_tolerance, ROOM);
            let light = Growth {
                held: 1,
                ..Growth::default()
            };
            assert_eq!(refused(&[light, WAITING_SORT, light], over), vec![1]);
        }
    }

    #[test]
    fn a_running_statement_is_ranked_by_what_it_held_at_the_last_reading() {
        let statement = StatementMemory::default();
        statement.reserved.store(HELD, Ordering::Relaxed);
        statement.measure(false);
        statement.reserved.store(2 * HELD, Ordering::Relaxed);
        assert_eq!(statement.growth().held, HELD);
        statement.stop.cancel();
        assert_eq!(
            statement.growth().held,
            2 * HELD,
            "a stopped one holds what it holds"
        );
        let started = StatementMemory::start();
        started.reserved.store(HELD, Ordering::Relaxed);
        assert_eq!(
            started.growth().held,
            HELD,
            "one no reading has seen holds what it holds"
        );
    }

    proptest! {
        /// Some statement is refused unless what stopped statements give back covers the excess
        /// and no running statement could cover it alone.
        #[test]
        fn over_the_limit_some_running_statement_is_never_spared(
            statements in prop::collection::vec(
                (0..4 * EXCESS, 0..4 * EXCESS, 0..4 * HELD, any::<bool>(), any::<bool>()),
                1..8,
            ),
            excess in 1..4 * EXCESS,
            past_tolerance in any::<bool>(),
        ) {
            let statements: Vec<Growth> = statements
                .into_iter()
                .map(|(reserved, read, held, stopped, read_at_stop)| Growth {
                    reserved,
                    read,
                    held,
                    stopped,
                    anon_at_stop: if read_at_stop { ANON } else { 0 },
                })
                .collect();
            prop_assume!(statements.iter().any(|statement| !statement.stopped));
            let over = over(ANON, excess, past_tolerance, ROOM);
            let coming_back: u64 = statements
                .iter()
                .map(|statement| ROOM.coming_back(statement, ANON) as u64)
                .sum();
            let one_fixes_it = statements
                .iter()
                .any(|statement| !statement.stopped && statement.helps(excess));
            prop_assume!(coming_back < excess || one_fixes_it);
            prop_assert!(!refused(&statements, over).is_empty());
        }
    }

    #[test]
    fn a_stop_counts_as_on_its_way_back_until_the_process_grows_past_it() {
        let at_stop = 10 * EXCESS;
        assert!(ROOM.on_its_way_back(at_stop, at_stop));
        assert!(ROOM.on_its_way_back(at_stop, at_stop - EXCESS), "it shrank");
        assert!(
            ROOM.on_its_way_back(at_stop, at_stop + ROOM.slack),
            "within the slack"
        );
        assert!(
            !ROOM.on_its_way_back(at_stop, at_stop + ROOM.slack + 1),
            "something grew"
        );
        assert!(!ROOM.on_its_way_back(0, 0), "no reading at the stop");
        assert!(
            !ROOM.on_its_way_back(ROOM.ceiling, ROOM.ceiling + 1),
            "past the ceiling the cgroup's limit leaves"
        );
    }

    #[test]
    fn a_gone_statement_counts_until_a_hand_back_after_it_has_run() {
        let anon = 10 * EXCESS;
        let gone = |at| Gone {
            at,
            held: HELD,
            anon_at_stop: anon,
        };
        let (none_since, one_since) = (|_| false, |_| true);
        assert!(gone(Instant::now()).still_coming(anon, ROOM, none_since));
        assert!(
            !gone(Instant::now()).still_coming(anon, ROOM, one_since),
            "a hand-back ran after it"
        );
        if let Some(long_ago) = Instant::now().checked_sub(STOPPED_LATELY) {
            assert!(
                !gone(long_ago).still_coming(anon, ROOM, none_since),
                "gone too long ago"
            );
        }
        assert!(
            !gone(Instant::now()).still_coming(anon + ROOM.slack + 1, ROOM, none_since),
            "the process grew since"
        );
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
        };
        let statement = Arc::new(StatementMemory::default());
        statements.list.push(Arc::downgrade(&statement));
        let start = Instant::now();
        statements.measure(start);
        statement.read.store(EXCESS, Ordering::Relaxed);
        statements.measure(start + GROWTH_WINDOW / 2);
        assert_eq!(
            statement.growth().read,
            0,
            "within the window: not measured again"
        );
        statements.measure(start + GROWTH_WINDOW);
        assert_eq!(statement.growth().read, EXCESS);
        statements.measure(start + GROWTH_WINDOW * 2 + STALE_READING);
        assert_eq!(statement.growth().read, 0, "after a gap, a new stretch");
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
