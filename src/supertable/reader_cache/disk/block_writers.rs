// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! A store's block writers: the queue of block-file writes and index flushes, which job runs
//! next, and the writers that run them on the query runtime's blocking pool.

#[cfg(test)]
use std::time::Duration;
use std::{
    collections::VecDeque,
    sync::{
        Arc, Mutex, MutexGuard, PoisonError,
        atomic::{AtomicBool, Ordering},
    },
};
#[cfg(test)]
use std::{pin::pin, sync::atomic::AtomicUsize};

use tokio::sync::oneshot;
#[cfg(test)]
use tokio::{sync::Notify, time::timeout};

#[cfg(test)]
use crate::test_helpers::stall::{Stall, StallGuard};
use crate::{
    runtime_bridge::{catch_panic, shared_io_runtime},
    supertable::reader_cache::disk::DiskCacheStore,
};

/// Writers a store runs at once, for block-file writes and index flushes. Each one holds a thread
/// of the blocking pool, which a query also needs to hand off its worker in `block_in_place`; more
/// writers would not write faster anyway, since they wait on the same disk.
pub(crate) const BLOCK_WRITERS: usize = 4;

/// How long a test waits for queued block jobs to finish, before failing instead of hanging.
#[cfg(test)]
const BLOCK_JOBS_SETTLE_DEADLINE: Duration = Duration::from_secs(10);

/// A queued block-file write or index flush.
type BlockJob = Box<dyn FnOnce() + Send>;

/// What a queued [`BlockJob`] does: land a run, or fsync a file and save its index.
#[derive(Clone, Copy)]
pub(crate) enum JobKind {
    Write,
    Flush,
}

/// A store's block writers: the jobs they run, and where a test holds or refuses them. Writers
/// run on the query runtime's blocking pool, not on its workers, which a scan keeps busy for
/// seconds while the disk idles.
#[derive(Default)]
pub(super) struct BlockWriters {
    /// Jobs not started yet, run by at most [`BLOCK_WRITERS`] writers.
    queue: Mutex<BlockJobQueue>,
    /// Where a test holds writers on their way out; see [`DiskCacheStore::stall_writer_exits`].
    #[cfg(test)]
    exit_stall: Stall,
    /// Writer starts a test makes fail; see [`DiskCacheStore::refuse_writer_threads`].
    #[cfg(test)]
    refused_threads: AtomicUsize,
    /// Where a test holds started writers; see [`DiskCacheStore::stall_writer_starts`].
    #[cfg(test)]
    start_stall: Stall,
    /// Where a test holds refused starts; see [`DiskCacheStore::stall_refusals`].
    #[cfg(test)]
    refusal_stall: Stall,
    /// Jobs queued and not finished yet, and a wake-up when it reaches zero; see
    /// [`DiskCacheStore::block_jobs_settled`].
    #[cfg(test)]
    jobs: AtomicUsize,
    #[cfg(test)]
    jobs_idle: Notify,
}

/// A store's queued block-file writes and index flushes, and how many writers run them.
#[derive(Default)]
struct BlockJobQueue {
    writes: VecDeque<BlockJob>,
    flushes: VecDeque<BlockJob>,
    /// Writer slots claimed: a writer counts from its claim, before its thread starts, until it
    /// finds the queue empty, or until its refused start gives the claim back.
    writers: usize,
    /// Writers running a flush.
    running_flushes: usize,
}

impl BlockJobQueue {
    /// Counts one more writer if fewer than [`BLOCK_WRITERS`] run.
    fn claim_writer(&mut self) -> bool {
        let room = self.writers < BLOCK_WRITERS;
        if room {
            self.writers += 1;
        }
        room
    }

    /// The next job to run. A waiting write goes first: its run holds write-behind
    /// bytes until it lands, and on a slow disk queued fsyncs would hold the
    /// writers meanwhile. But a flush goes first when none runs, so flushes still
    /// progress under a steady stream of writes. A flush taken counts in
    /// `running_flushes`.
    fn next_job(&mut self) -> Option<(JobKind, BlockJob)> {
        if (self.running_flushes == 0 || self.writes.is_empty())
            && let Some(flush) = self.flushes.pop_front()
        {
            self.running_flushes += 1;
            return Some((JobKind::Flush, flush));
        }
        self.writes.pop_front().map(|write| (JobKind::Write, write))
    }
}

/// Runs `work` on one of the store's block writers, queued as a `kind` job. The
/// receiver gets its result, or an error if it panicked. `work` and what it
/// holds drop before the writer takes its next job.
pub(crate) fn on_block_writer<T: Send + 'static>(
    store: &Arc<DiskCacheStore>,
    kind: JobKind,
    work: impl FnOnce() -> T + Send + 'static,
) -> oneshot::Receiver<T> {
    let (done, result) = oneshot::channel();
    #[cfg(test)]
    let ticket = store.block_job_started();
    store.submit_block_job(
        kind,
        Box::new(move || {
            #[cfg(test)]
            let _ticket = ticket;
            // The caller may have stopped waiting; the job is done either way.
            let _ = done.send(work());
        }),
    );
    result
}

impl DiskCacheStore {
    /// Queues `job`, and starts a writer if fewer than [`BLOCK_WRITERS`] run. Which
    /// job runs next: [`BlockJobQueue::next_job`].
    fn submit_block_job(self: &Arc<Self>, kind: JobKind, job: BlockJob) {
        let start = {
            let mut queue = self.lock_block_job_queue();
            match kind {
                JobKind::Write => queue.writes.push_back(job),
                JobKind::Flush => queue.flushes.push_back(job),
            }
            queue.claim_writer()
        };
        if start {
            self.start_block_writer();
        }
    }

    /// Starts a claimed writer on the query runtime's blocking pool, which never shuts down.
    /// - If the OS refuses a thread, tokio keeps the writer queued and panics. The panic stops
    ///   here and is logged: a write that panics drops its run, which submits a flush, so a
    ///   second panic there would abort.
    /// - The claim then goes back, unless the queued writer already took it, so a later job
    ///   starts a writer again rather than every claim waiting on a thread the OS refused.
    /// - A queued writer that runs later and finds its claim gone claims a slot of its own, or
    ///   exits if every slot is taken, leaving the queue to the writers that hold the slots.
    fn start_block_writer(self: &Arc<Self>) {
        let claim = Arc::new(AtomicBool::new(true));
        let store = Arc::clone(self);
        let writer_claim = Arc::clone(&claim);
        let started = catch_panic("block writer start", || {
            drop(shared_io_runtime().spawn_blocking(move || {
                #[cfg(test)]
                store.block_writers.start_stall.wait_while_held();
                if writer_claim.swap(false, Ordering::AcqRel)
                    || store.lock_block_job_queue().claim_writer()
                {
                    store.run_block_jobs();
                }
            }));
            #[cfg(test)]
            self.refuse_writer_thread();
        });
        if started.is_none() {
            #[cfg(test)]
            self.block_writers.refusal_stall.wait_while_held();
            if claim.swap(false, Ordering::AcqRel) {
                self.lock_block_job_queue().writers -= 1;
            }
        }
    }

    /// One writer: runs queued jobs until none is left. It counts itself out in the same lock
    /// hold that finds the queue empty, so a job queued after that finds a writer free to claim.
    /// A job that panics is logged and dropped, and its waiter gets an error.
    fn run_block_jobs(self: Arc<Self>) {
        loop {
            // Let go of the lock before the job runs: a write queues its file's flush, which
            // takes it again.
            let next = {
                let mut queue = self.lock_block_job_queue();
                let next = queue.next_job();
                if next.is_none() {
                    queue.writers -= 1;
                }
                next
            };
            let Some((kind, job)) = next else {
                #[cfg(test)]
                self.block_writers.exit_stall.wait_while_held();
                return;
            };
            catch_panic("block job", job);
            if matches!(kind, JobKind::Flush) {
                self.lock_block_job_queue().running_flushes -= 1;
            }
        }
    }

    /// No code panics while holding the lock, so a poisoned lock still holds a valid queue.
    fn lock_block_job_queue(&self) -> MutexGuard<'_, BlockJobQueue> {
        self.block_writers
            .queue
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }

    // Test helpers. Compiled only for tests, never into the shipped library.

    /// Queues `writers` jobs of `kind` that block until the returned guard drops. Each holds a
    /// writer once it starts, and a held flush counts as running.
    #[cfg(test)]
    pub(crate) fn hold_block_writers(
        self: &Arc<Self>,
        kind: JobKind,
        writers: usize,
    ) -> StallGuard {
        let stall = Stall::default();
        let held = stall.hold();
        for _ in 0..writers {
            self.submit_block_job(kind, Box::new(stall.waiter()));
        }
        held
    }

    /// Holds every writer that finds the queue empty, after it counts itself out, until the
    /// guard drops.
    #[cfg(test)]
    pub(crate) fn stall_writer_exits(&self) -> StallGuard {
        self.block_writers.exit_stall.hold()
    }

    /// Refuses the next `starts` writer threads, as the OS can: each writer is queued, then its
    /// start panics.
    #[cfg(test)]
    pub(crate) fn refuse_writer_threads(&self, starts: usize) {
        self.block_writers
            .refused_threads
            .store(starts, Ordering::SeqCst);
    }

    /// Holds every started writer before it takes its claim, until the guard drops.
    #[cfg(test)]
    pub(crate) fn stall_writer_starts(&self) -> StallGuard {
        self.block_writers.start_stall.hold()
    }

    /// Holds every refused start before it gives its claim back, until the guard drops.
    #[cfg(test)]
    pub(crate) fn stall_refusals(&self) -> StallGuard {
        self.block_writers.refusal_stall.hold()
    }

    /// Writers counted as running.
    #[cfg(test)]
    pub(crate) fn block_writers_running(&self) -> usize {
        self.lock_block_job_queue().writers
    }

    /// Takes `slots` writer slots as busy writers would, with no thread behind them.
    #[cfg(test)]
    pub(crate) fn take_writer_slots(&self, slots: usize) {
        let mut queue = self.lock_block_job_queue();
        assert!(queue.writers + slots <= BLOCK_WRITERS, "free writer slots");
        queue.writers += slots;
    }

    /// Gives back what [`Self::take_writer_slots`] took.
    #[cfg(test)]
    pub(crate) fn give_writer_slots(&self, slots: usize) {
        self.lock_block_job_queue().writers -= slots;
    }

    /// Panics, as tokio does when the OS refuses a thread, while a test refuses writer starts.
    #[cfg(test)]
    fn refuse_writer_thread(&self) {
        let refused = self.block_writers.refused_threads.fetch_update(
            Ordering::SeqCst,
            Ordering::SeqCst,
            |n| n.checked_sub(1),
        );
        if refused.is_ok() {
            panic!("a test refused this block writer's thread");
        }
    }

    /// Counts a queued block-file write or index flush until the returned ticket drops; see
    /// [`Self::block_jobs_settled`].
    #[cfg(test)]
    fn block_job_started(self: &Arc<Self>) -> BlockJobTicket {
        self.block_writers.jobs.fetch_add(1, Ordering::AcqRel);
        BlockJobTicket(Arc::clone(self))
    }

    /// Waits until every job queued through [`on_block_writer`] is done, so a test can check the
    /// result. Jobs from [`Self::hold_block_writers`] are not counted.
    #[cfg(test)]
    pub(crate) async fn block_jobs_settled(&self) {
        let settled = async {
            loop {
                let mut idle = pin!(self.block_writers.jobs_idle.notified());
                idle.as_mut().enable();
                if self.block_writers.jobs.load(Ordering::Acquire) == 0 {
                    return;
                }
                idle.await;
            }
        };
        timeout(BLOCK_JOBS_SETTLE_DEADLINE, settled)
            .await
            .expect("queued block jobs finish in time");
    }
}

/// One queued block-file write or index flush, counted by [`DiskCacheStore::block_jobs_settled`]
/// until it drops.
#[cfg(test)]
struct BlockJobTicket(Arc<DiskCacheStore>);

#[cfg(test)]
impl Drop for BlockJobTicket {
    fn drop(&mut self) {
        if self.0.block_writers.jobs.fetch_sub(1, Ordering::AcqRel) == 1 {
            self.0.block_writers.jobs_idle.notify_waiters();
        }
    }
}
