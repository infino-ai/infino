// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! Decoded file metadata the reader cache frees while the process is short of memory goes back to
//! the OS, with no allocation or statement after it. Otherwise it still counts against the process
//! memory limit, which goes on refusing statements, and the cache goes on dropping files.
//!
//! Its own test binary, and one test, because any other thread's allocations can give the memory
//! back, and the limit belongs to the whole process.

#![cfg(target_os = "linux")]
#![deny(clippy::unwrap_used)]

use std::{
    fs, thread,
    time::{Duration, Instant},
};

use infino::{memory::set_process_memory_limit, supertable::reader_cache::disk::free_elsewhere};

/// What is freed: many small buffers, as decoded footers are. 256 MiB together.
const BUFFERS: usize = 16 * 1024;
const BUFFER_BYTES: usize = 16 * 1024;
/// How long the memory may take to go back.
const DEADLINE: Duration = Duration::from_secs(5);
/// `/proc/self/status` reports `RssAnon` in kB.
const KIB: u64 = 1024;
const POLL: Duration = Duration::from_millis(10);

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
    let buffers: Vec<Vec<u8>> = (0..BUFFERS).map(|_| vec![1; BUFFER_BYTES]).collect();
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
}
