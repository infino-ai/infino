// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! Decoded file metadata the reader cache frees while the process is short of memory goes back to
//! the OS with no statement run after it. Otherwise it still counts against the process memory
//! limit, which goes on refusing statements, and the cache goes on dropping files.
//!
//! Its own test binary, and one test, because any other thread's allocations can give the memory
//! back, and the limit belongs to the whole process. The buffers come from a thread that then
//! waits, as a query's worker does once its statement ends: a thread that keeps allocating, as this
//! one does while it polls, gives the memory back itself. The allocator here never returns freed
//! memory by itself either, so only the cache's give-back can.

#![cfg(all(target_os = "linux", feature = "mimalloc"))]
#![deny(clippy::unwrap_used)]

use std::{
    fs,
    sync::mpsc,
    thread,
    time::{Duration, Instant},
};

use infino::{memory::set_process_memory_limit, supertable::reader_cache::disk::free_elsewhere};
use libmimalloc_sys::mi_option_set;

/// What is freed: many small buffers, as decoded footers are. 256 MiB together.
const BUFFERS: usize = 16 * 1024;
const BUFFER_BYTES: usize = 16 * 1024;
/// How long the memory may take to go back.
const DEADLINE: Duration = Duration::from_secs(5);
/// `/proc/self/status` reports `RssAnon` in kB.
const KIB: u64 = 1024;
const POLL: Duration = Duration::from_millis(10);
/// mimalloc's `mi_option_purge_delay`: how long freed memory waits before the allocator returns it
/// to the OS by itself. Its index in mimalloc's option list.
const PURGE_DELAY_OPTION: i32 = 15;
/// Longer than the test: the allocator never returns freed memory by itself, only when collected.
/// Not -1, which would stop a forced collect from returning it too.
const NEVER_MS: i64 = 3_600_000;

fn anon_bytes() -> u64 {
    let status = fs::read_to_string("/proc/self/status").expect("read /proc/self/status");
    let kb: u64 = status
        .lines()
        .find_map(|line| line.strip_prefix("RssAnon:"))
        .and_then(|rest| rest.split_whitespace().next())
        .and_then(|kb| kb.parse().ok())
        .expect("RssAnon in /proc/self/status");
    kb * KIB
}

#[test]
fn metadata_freed_while_memory_is_short_leaves_the_process() {
    // SAFETY: a plain write, made before the test starts any thread that could read it.
    unsafe { mi_option_set(PURGE_DELAY_OPTION, NEVER_MS) };
    let (buffers_tx, buffers_rx) = mpsc::channel();
    let (done_tx, done_rx) = mpsc::channel::<()>();
    let owner = thread::spawn(move || {
        let buffers: Vec<Vec<u8>> = (0..BUFFERS).map(|_| vec![1; BUFFER_BYTES]).collect();
        buffers_tx.send(buffers).expect("send the buffers");
        done_rx.recv().ok();
    });
    let buffers = buffers_rx.recv().expect("the buffers");
    let held = anon_bytes();
    set_process_memory_limit(Some(held));
    free_elsewhere(buffers);

    let freed = (BUFFERS * BUFFER_BYTES) as u64;
    let deadline = Instant::now() + DEADLINE;
    while anon_bytes() > held - freed / 2 {
        assert!(
            Instant::now() < deadline,
            "freed {freed} B, and the process still holds {} of {held} B",
            anon_bytes()
        );
        thread::sleep(POLL);
    }

    set_process_memory_limit(None);
    done_tx.send(()).expect("done");
    owner.join().expect("owner");
}
