// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! A statement's stop: raised once the process memory limit refuses the statement, or once the
//! statement is dropped before it finishes (a cancel). Dropping a statement aborts its tasks only
//! at their next await, so a scan derive it started inside a poll would otherwise decode a part's
//! groups to the end after the error has returned. The scan derive reads the stop between groups
//! and ends there instead. Other statistics work, such as the warm-ups, is not handed a stop.
//!
//! The stop belongs to one statement and is never raised for any other. Work shared across
//! statements or meant to outlive one (a part load, a cache fill, a table open) is never handed a
//! stop, so a refusal cannot cut it short. A stop also never turns into a read or decode error:
//! work that stops leaves what it has not read unread, for the next statement to read.

use std::{
    cell::RefCell,
    future::{Future, poll_fn},
    mem,
    pin::pin,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};

use datafusion::error::DataFusionError;

/// The error a statement's work returns once its stop is raised. Nothing reads it but the
/// statement's own unwinding: the statement has already returned its refusal or been dropped.
const STOPPED: &str = "the statement was refused or cancelled; its remaining work stopped";

/// One statement's stop (see the module docs). Shared by the work the statement starts.
#[derive(Debug, Default)]
pub(crate) struct StatementStop {
    raised: AtomicBool,
}

impl StatementStop {
    /// A stop for a statement about to run.
    pub(crate) fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    /// Stop the statement's remaining work.
    pub(crate) fn raise(&self) {
        self.raised.store(true, Ordering::Release);
    }

    /// Whether the statement was refused or cancelled.
    pub(crate) fn is_raised(&self) -> bool {
        self.raised.load(Ordering::Acquire)
    }

    /// `Ok` while the statement runs on, [`Stopped`] once it was refused or cancelled. Every
    /// place that must not start work for a stopped statement asks this.
    pub(crate) fn check(&self) -> Result<(), Stopped> {
        if self.is_raised() {
            Err(Stopped)
        } else {
            Ok(())
        }
    }
}

/// What a stopped statement's work returns in place of its result: never an empty or partial
/// answer, which a caller could take for a real one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Stopped;

impl From<Stopped> for DataFusionError {
    fn from(_: Stopped) -> Self {
        DataFusionError::ResourcesExhausted(STOPPED.to_owned())
    }
}

thread_local! {
    /// The stop of the statement being polled on this thread, while [`stopping`] polls it.
    static CURRENT: RefCell<Option<Arc<StatementStop>>> = const { RefCell::new(None) };
}

/// The stop of the statement this thread is polling, if any: what a statement's own code reads
/// when it starts work that must end with the statement. Tasks and threads the statement starts
/// do not see it here; the work it must reach is handed the stop explicitly.
pub(crate) fn current() -> Option<Arc<StatementStop>> {
    CURRENT.with(|slot| slot.borrow().clone())
}

/// Poll `work` with `stop` as this thread's [`current`] stop for each poll, giving the thread its
/// own back after it.
pub(crate) async fn stopping<F: Future>(
    mut stop: Option<Arc<StatementStop>>,
    work: F,
) -> F::Output {
    let mut work = pin!(work);
    poll_fn(|cx| {
        let _installed = Installed::swap_in(&mut stop);
        work.as_mut().poll(cx)
    })
    .await
}

/// Raises its stop when dropped before [`Self::disarm`]: a statement dropped before it finished,
/// whether refused or cancelled.
pub(crate) struct RaiseOnDrop(Option<Arc<StatementStop>>);

impl RaiseOnDrop {
    pub(crate) fn new(stop: &Arc<StatementStop>) -> Self {
        Self(Some(Arc::clone(stop)))
    }

    /// The statement finished: nothing to stop.
    pub(crate) fn disarm(mut self) {
        self.0 = None;
    }
}

impl Drop for RaiseOnDrop {
    fn drop(&mut self) {
        if let Some(stop) = self.0.take() {
            stop.raise();
        }
    }
}

/// Puts a stop in this thread's slot for one poll and swaps it back out on drop, a panicking poll
/// included.
struct Installed<'a> {
    swapped: &'a mut Option<Arc<StatementStop>>,
}

impl<'a> Installed<'a> {
    fn swap_in(stop: &'a mut Option<Arc<StatementStop>>) -> Self {
        CURRENT.with(|slot| mem::swap(&mut *slot.borrow_mut(), stop));
        Self { swapped: stop }
    }
}

impl Drop for Installed<'_> {
    fn drop(&mut self) {
        CURRENT.with(|slot| mem::swap(&mut *slot.borrow_mut(), self.swapped));
    }
}
