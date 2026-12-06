// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! [`Stall`]: a point where a test holds threads until a guard drops.

use std::{
    sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError},
    time::Duration,
};

/// A point where a test holds threads until the guard drops. Clones share the stall, so one can
/// go into a closure on another thread while the test holds it.
#[derive(Clone, Default)]
pub(crate) struct Stall(Arc<Shared>);

/// What every clone of a [`Stall`] shares.
#[derive(Default)]
struct Shared {
    state: Mutex<State>,
    resume: Condvar,
}

/// How many guards hold a [`Stall`], and how many wait there.
#[derive(Default)]
struct State {
    holds: usize,
    waiting: usize,
}

impl Stall {
    /// Holds whatever reaches the stall until the guard drops, and every other guard with it.
    pub(crate) fn hold(&self) -> StallGuard {
        self.state().holds += 1;
        StallGuard(self.clone())
    }

    /// Blocks while the stall is held.
    pub(crate) fn wait_while_held(&self) {
        self.wait(None);
    }

    /// Blocks while the stall is held, for at most `wait`. Whether it was let go in time.
    pub(crate) fn wait_while_held_for(&self, wait: Duration) -> bool {
        self.wait(Some(wait))
    }

    /// Blocks while the stall is held, for at most `wait` if given. Whether it was let go.
    fn wait(&self, wait: Option<Duration>) -> bool {
        let mut state = self.state();
        state.waiting += 1;
        let resume = &self.0.resume;
        let held = |state: &mut State| state.holds > 0;
        let mut state = match wait {
            None => resume
                .wait_while(state, held)
                .unwrap_or_else(PoisonError::into_inner),
            Some(wait) => {
                resume
                    .wait_timeout_while(state, wait, held)
                    .unwrap_or_else(PoisonError::into_inner)
                    .0
            }
        };
        state.waiting -= 1;
        state.holds == 0
    }

    /// A closure that blocks its caller while the stall is held.
    pub(crate) fn waiter(&self) -> impl FnOnce() + Send + 'static {
        let stall = self.clone();
        move || stall.wait_while_held()
    }

    /// No code panics while holding the lock, so a poisoned lock still holds a valid state, and a
    /// guard dropped while a failing test unwinds must not panic again.
    fn state(&self) -> MutexGuard<'_, State> {
        self.0.state.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// Lets a [`Stall`] go on drop, even when an assert fails, so a failing test can't hang.
pub(crate) struct StallGuard(Stall);

impl StallGuard {
    /// How many wait at the stall now.
    pub(crate) fn waiting(&self) -> usize {
        self.0.state().waiting
    }
}

impl Drop for StallGuard {
    fn drop(&mut self) {
        self.0.state().holds -= 1;
        self.0.0.resume.notify_all();
    }
}

#[cfg(test)]
mod tests {
    use std::{sync::mpsc, thread, time::Instant};

    use super::*;

    /// How long a test of a held stall waits before it counts the wait as timed out.
    const HELD_WAIT: Duration = Duration::from_millis(20);

    /// How long a test waits for its waiter to reach the stall, or to be let go, before failing.
    const RELEASE_DEADLINE: Duration = Duration::from_secs(10);

    /// A timed wait on a held stall times out, and one on a released stall goes on at once.
    #[test]
    fn a_timed_wait_says_whether_the_stall_let_go() {
        let stall = Stall::default();
        let held = stall.hold();
        assert!(
            !stall.wait_while_held_for(HELD_WAIT),
            "timed out while held"
        );
        assert_eq!(held.waiting(), 0, "the timed-out waiter left");
        drop(held);
        assert!(stall.wait_while_held_for(HELD_WAIT), "let go once released");
    }

    /// A waiter on another thread blocks, counted as waiting, until the guard drops.
    #[test]
    fn a_waiter_blocks_until_the_guard_drops() {
        let stall = Stall::default();
        let held = stall.hold();
        let (done, finished) = mpsc::channel();
        let wait = stall.waiter();
        let waiter = thread::spawn(move || {
            wait();
            done.send(()).expect("the test waits for this");
        });
        let start = Instant::now();
        while held.waiting() == 0 {
            assert!(
                start.elapsed() < RELEASE_DEADLINE,
                "the waiter reached the stall"
            );
            thread::yield_now();
        }
        assert!(finished.try_recv().is_err(), "blocked while held");
        drop(held);
        finished
            .recv_timeout(RELEASE_DEADLINE)
            .expect("let go once the guard drops");
        waiter.join().expect("the waiter thread");
    }

    /// A stall two guards hold stays held until both drop.
    #[test]
    fn a_stall_stays_held_until_its_last_guard_drops() {
        let stall = Stall::default();
        let first = stall.hold();
        let second = stall.hold();
        drop(first);
        assert!(
            !stall.wait_while_held_for(HELD_WAIT),
            "still held by the second"
        );
        drop(second);
        assert!(
            stall.wait_while_held_for(HELD_WAIT),
            "let go once both dropped"
        );
    }
}
