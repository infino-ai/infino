// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! What each SQL statement holds, so the one that fills the process can be told from the ones
//! running beside it.
//!
//! The process memory limit reads the whole process. The share of it that can be put to one
//! statement is the result it has collected ([`collect_unless_stopped`]) and what its sorts, joins
//! and aggregates reserve, through the memory pool their task context carries. [`metered`] puts a
//! pool in between that counts it. The batches on their way through a plan are not counted.

use std::{
    fmt,
    future::{Future, ready},
    sync::{
        Arc, Mutex, PoisonError, Weak,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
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
    resident::{statement_stopped, stopped_memory_let_go},
    stop::Stopped,
};
use crate::runtime_metrics::ingest::visible_array_bytes;

/// The statements that run, or were stopped and still hold memory.
static STATEMENTS: Mutex<Vec<Weak<StatementMemory>>> = Mutex::new(Vec::new());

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
        statements.retain(|statement| statement.strong_count() > 0);
        statements.push(Arc::downgrade(&statement));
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

    /// Whether another statement accounts for the `excess` bytes the process is over its limit by,
    /// and holds more than this one: stopping that one is enough.
    pub(crate) fn is_outweighed(&self, excess: u64) -> bool {
        let statements = STATEMENTS.lock().unwrap_or_else(PoisonError::into_inner);
        let others = statements.iter().filter_map(Weak::upgrade);
        outweighs(others.map(|other| other.held()), self.held(), excess)
    }

    fn held(&self) -> usize {
        let reserved = self.reserved.load(Ordering::Relaxed);
        reserved.max(self.held_at_stop.load(Ordering::Relaxed))
    }
}

/// Whether some running statement holds at least `excess` bytes, so stopping it would bring the
/// process back under its limit. Statements already stopped are giving theirs back.
pub(crate) fn a_running_statement_accounts_for(excess: u64) -> bool {
    let statements = STATEMENTS.lock().unwrap_or_else(PoisonError::into_inner);
    statements
        .iter()
        .filter_map(Weak::upgrade)
        .any(|statement| !statement.stop.is_cancelled() && statement.held() as u64 >= excess)
}

impl Drop for StatementMemory {
    fn drop(&mut self) {
        if !*self.finished.get_mut() {
            stopped_memory_let_go();
        }
    }
}

fn outweighs(mut others: impl Iterator<Item = usize>, mine: usize, excess: u64) -> bool {
    others.any(|held| held > mine && held as u64 >= excess)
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
        statement,
    });
    Arc::new(task_ctx.with_runtime(Arc::new(runtime)))
}

/// Every batch of `stream`, counted to the statement this task runs, ending with an error once
/// that is stopped. A plan over cached data can have every batch ready, and a task that never
/// waits is not aborted.
pub(crate) async fn collect_unless_stopped(
    stream: SendableRecordBatchStream,
) -> DfResult<Vec<RecordBatch>> {
    let statement = CURRENT.try_with(Arc::clone).ok();
    stream
        .and_then(|batch| {
            let runs = statement.as_ref().map_or(Ok(()), |statement| {
                let bytes: u64 = batch
                    .columns()
                    .iter()
                    .map(|column| visible_array_bytes(column.as_ref()))
                    .sum();
                statement
                    .reserved
                    .fetch_add(bytes as usize, Ordering::Relaxed);
                statement.still_runs()
            });
            ready(runs.map(|()| batch))
        })
        .try_collect()
        .await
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
    use arrow_schema::Schema;
    use datafusion::{
        execution::memory_pool::{GreedyMemoryPool, UnboundedMemoryPool},
        physical_plan::stream::RecordBatchStreamAdapter,
    };
    use futures::{StreamExt, stream};
    use tokio::runtime::Runtime;

    use super::*;

    const HELD: usize = 1000;
    const EXCESS: u64 = 100;
    /// Batches a plan has ready, and the one during which its statement is stopped.
    const BATCHES: usize = 10;
    const STOPPED_AT: usize = 3;

    #[test]
    fn only_a_larger_statement_that_accounts_for_the_excess_outweighs() {
        // (another's, mine, whether it outweighs mine)
        let cases = [
            (HELD, 0, true),
            (HELD, HELD - 1, true),
            (HELD, HELD, false),
            (HELD, HELD + 1, false),
            (EXCESS as usize, 0, true),
            (EXCESS as usize - 1, 0, false),
        ];
        for (other, mine, want) in cases {
            let got = outweighs([0, other].into_iter(), mine, EXCESS);
            assert_eq!(got, want, "another holds {other}, this one {mine}");
        }
        assert!(!outweighs([].into_iter(), 0, EXCESS), "nothing else runs");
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
    fn a_stopped_statement_collects_no_more_batches() {
        // Every batch is ready, so nothing but the stop ends the task's only poll early.
        let statement = StatementMemory::start();
        let schema = Arc::new(Schema::empty());
        let made = Arc::new(AtomicUsize::new(0));
        let batches = stream::iter(0..BATCHES).map({
            let (statement, made) = (Arc::clone(&statement), Arc::clone(&made));
            let batch = RecordBatch::new_empty(Arc::clone(&schema));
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
