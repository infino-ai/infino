// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! A statement's stop: a [`CancellationToken`] cancelled once the process memory limit refuses
//! the statement, or once the statement is dropped before it finishes (a cancel). Dropping a
//! statement aborts its tasks only at their next await, so a scan derive it started inside a poll
//! would otherwise decode a part's groups to the end after the error has returned. The scan derive
//! reads the stop between groups and ends there instead. Other statistics work, such as the
//! warm-ups and the walks, is not handed a stop.
//!
//! The stop belongs to one statement and is never cancelled for any other. Work shared across
//! statements or meant to outlive one (a part load, a cache fill, a table open) is never handed a
//! stop, so a refusal cannot cut it short. A stop also never turns into a read or decode error:
//! work that stops leaves what it has not read unread, for the next statement to read.
//!
//! The token's `is_cancelled` takes a lock; it is read once per group, never in a decode loop.

use std::{
    cell::RefCell,
    future::{Future, poll_fn},
    mem,
    pin::pin,
};

use datafusion::error::DataFusionError;
use tokio_util::sync::CancellationToken;

/// The error a statement's work returns once its stop is cancelled. Nothing reads it but the
/// statement's own unwinding: the statement has already returned its refusal or been dropped.
const STOPPED: &str = "the statement was refused or cancelled; its remaining work stopped";

/// What a stopped statement's work returns in place of its result: never an empty or partial
/// answer, which a caller could take for a real one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Stopped;

/// Not `ResourcesExhausted`: DataFusion takes that for "spill", so a stopped aggregate would first
/// spill or emit all its groups, just as the process is over its limit.
impl From<Stopped> for DataFusionError {
    fn from(_: Stopped) -> Self {
        DataFusionError::Execution(STOPPED.to_owned())
    }
}

thread_local! {
    /// The stop of the statement being polled on this thread, while [`stopping`] polls it.
    static CURRENT: RefCell<Option<CancellationToken>> = const { RefCell::new(None) };
}

/// The stop of the statement this thread is polling, if any: what a statement's own code reads
/// when it starts work that must end with the statement. Tasks and threads the statement starts
/// do not see it here; the work it must reach is handed the stop explicitly.
pub(crate) fn current() -> Option<CancellationToken> {
    CURRENT.with(|slot| slot.borrow().clone())
}

/// Poll `work` with `stop` as this thread's [`current`] stop for each poll, giving the thread its
/// own back after it.
pub(crate) async fn stopping<F: Future>(mut stop: Option<CancellationToken>, work: F) -> F::Output {
    let mut work = pin!(work);
    poll_fn(|cx| {
        let _installed = Installed::swap_in(&mut stop);
        work.as_mut().poll(cx)
    })
    .await
}

/// Puts a stop in this thread's slot for one poll and swaps it back out on drop, a panicking poll
/// included.
struct Installed<'a> {
    swapped: &'a mut Option<CancellationToken>,
}

impl<'a> Installed<'a> {
    fn swap_in(stop: &'a mut Option<CancellationToken>) -> Self {
        CURRENT.with(|slot| mem::swap(&mut *slot.borrow_mut(), stop));
        Self { swapped: stop }
    }
}

impl Drop for Installed<'_> {
    fn drop(&mut self) {
        CURRENT.with(|slot| mem::swap(&mut *slot.borrow_mut(), self.swapped));
    }
}

#[cfg(test)]
mod tests {
    use std::{
        fmt,
        sync::{
            Arc,
            atomic::{AtomicUsize, Ordering},
        },
    };

    use arrow_array::{Int64Array, RecordBatch};
    use arrow_schema::{DataType, Field, Schema};
    use datafusion::{
        datasource::memory::MemorySourceConfig,
        error::Result as DfResult,
        execution::{
            TaskContext,
            memory_pool::{MemoryPool, MemoryReservation},
            runtime_env::RuntimeEnvBuilder,
        },
        physical_plan::{
            ExecutionPlan,
            aggregates::{AggregateExec, AggregateMode, PhysicalGroupBy},
            collect,
            expressions::col,
        },
    };
    use tokio::runtime::Runtime;

    use super::*;

    /// Distinct keys in the one batch the aggregate groups, so it holds groups when refused.
    const GROUPS: i64 = 1000;
    const KEY: &str = "key";
    const POOL: &str = "stopped";

    /// A pool that refuses every reservation the way a stopped statement's does, counting the asks.
    #[derive(Debug, Default)]
    struct StoppedPool {
        reserved: AtomicUsize,
        asked: AtomicUsize,
    }

    impl fmt::Display for StoppedPool {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str(POOL)
        }
    }

    impl MemoryPool for StoppedPool {
        fn name(&self) -> &str {
            POOL
        }

        fn grow(&self, _: &MemoryReservation, additional: usize) {
            self.reserved.fetch_add(additional, Ordering::Relaxed);
        }

        fn shrink(&self, _: &MemoryReservation, shrink: usize) {
            self.reserved.fetch_sub(shrink, Ordering::Relaxed);
        }

        fn try_grow(&self, _: &MemoryReservation, _: usize) -> DfResult<()> {
            self.asked.fetch_add(1, Ordering::Relaxed);
            Err(Stopped.into())
        }

        fn reserved(&self) -> usize {
            self.reserved.load(Ordering::Relaxed)
        }
    }

    #[test]
    fn a_stopped_aggregate_ends_without_spilling_its_groups() {
        let schema = Arc::new(Schema::new(vec![Field::new(KEY, DataType::Int64, false)]));
        let keys = Int64Array::from_iter_values(0..GROUPS);
        let batch = RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(keys)]).expect("batch");
        let input = MemorySourceConfig::try_new_exec(&[vec![batch]], Arc::clone(&schema), None)
            .expect("input");
        let key = col(KEY, &schema).expect("key");
        let group_by = PhysicalGroupBy::new_single(vec![(key, KEY.to_owned())]);
        let plan: Arc<dyn ExecutionPlan> = Arc::new(
            AggregateExec::try_new(
                AggregateMode::Single,
                group_by,
                vec![],
                vec![],
                input,
                schema,
            )
            .expect("aggregate"),
        );
        // The default runtime can spill to disk. A refusal taken for "spill" first copies every group
        // into one batch, then asks again for the memory to sort it.
        let pool = Arc::new(StoppedPool::default());
        let runtime = RuntimeEnvBuilder::new()
            .with_memory_pool(Arc::clone(&pool) as _)
            .build_arc()
            .expect("runtime env");
        let task_ctx = Arc::new(TaskContext::default().with_runtime(runtime));
        let result = Runtime::new()
            .expect("runtime")
            .block_on(collect(plan, task_ctx));
        assert!(result.is_err(), "a stopped aggregate returns no result");
        assert_eq!(
            pool.asked.load(Ordering::Relaxed),
            1,
            "a stopped aggregate went on to spill its groups"
        );
    }
}
