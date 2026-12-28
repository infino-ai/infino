// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! Resident-Set-Size sampling for cost accounting and usage flush.
//!
//! Two surfaces:
//!
//! - [`current_rss_bytes`] — one-shot read of the process's current `VmRSS`
//!   (Linux `/proc/self/status`). Returns `None` on platforms without procfs.
//! - [`PeakSampler`] — background thread that polls VmRSS at a fixed cadence
//!   and records peak / median / p90 over the sampler's lifetime.
//!
//! Process-wide attribution only — not a Stripe billing dimension.

#[cfg(all(not(miri), feature = "mimalloc"))]
use std::ffi::c_long;
#[cfg(feature = "test-helpers")]
use std::sync::MutexGuard;
use std::{
    fs,
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex, PoisonError,
        atomic::{AtomicBool, Ordering},
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

#[cfg(all(not(miri), feature = "mimalloc"))]
use libmimalloc_sys::{mi_collect, mi_option_get, mi_option_set, mi_option_t};
use tracing::debug;

/// Held while [`purge_allocator`] runs.
static PURGING: Mutex<()> = Mutex::new(());

/// Keeps every [`purge_allocator`] waiting until the guard drops, as a purge of many gigabytes does.
#[cfg(feature = "test-helpers")]
pub fn hold_purges() -> MutexGuard<'static, ()> {
    PURGING.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Force the global allocator to return memory it has freed to the OS.
///
/// With mimalloc (default-on) this frees the calling thread's empty pages
/// and purges every arena, which holds the pages any thread has already
/// given back. Empty pages another live thread still holds stay with it
/// until that thread collects them. Without mimalloc on glibc (the
/// language bindings), `malloc_trim` returns the free memory of every
/// heap. A no-op on any other allocator.
///
/// One caller at a time: mimalloc skips a purge while another runs, so without the lock the
/// second caller would return with nothing given back. Returns how long its own purge took, without
/// the wait for another's.
pub fn purge_allocator() -> Duration {
    let _purging = PURGING.lock().unwrap_or_else(PoisonError::into_inner);
    let started = Instant::now();
    #[cfg(all(not(miri), feature = "mimalloc"))]
    {
        // SAFETY: `mi_collect` is documented safe to call from any thread
        // at any time; `true` forces a synchronous collection that
        // releases deferred pages back to the OS.
        unsafe { mi_collect(true) };
    }
    #[cfg(all(
        not(miri),
        not(feature = "mimalloc"),
        target_os = "linux",
        target_env = "gnu"
    ))]
    {
        unsafe extern "C" {
            fn malloc_trim(pad: usize) -> std::ffi::c_int;
        }
        // SAFETY: glibc's `malloc_trim` is thread-safe, takes no pointer
        // and only releases memory no allocation holds.
        unsafe { malloc_trim(0) };
    }
    started.elapsed()
}

/// Whether the allocator keeps freed memory per thread, so a collect on one thread leaves what the
/// others freed: mimalloc does, glibc's `malloc_trim` reaches every arena.
pub(crate) const HANDS_BACK_PER_THREAD: bool = cfg!(all(not(miri), feature = "mimalloc"));

/// mimalloc's option numbers, from `mi_option_e` in the bundled v3 `mimalloc.h`: the bindings
/// name only the v2 options, numbered differently.
#[cfg(all(not(miri), feature = "mimalloc"))]
const MI_OPTION_PURGE_DELAY: mi_option_t = 15;
#[cfg(all(not(miri), feature = "mimalloc"))]
const MI_OPTION_ARENA_PURGE_MULT: mi_option_t = 24;

/// mimalloc's purge delay and arena multiplier as they were when freed memory started going back
/// at once, put back when it stops; `None` while freed memory goes back after the usual delay.
#[cfg(all(not(miri), feature = "mimalloc"))]
static SAVED_PURGE_DELAYS: Mutex<Option<(c_long, c_long)>> = Mutex::new(None);

/// Return freed memory to the OS as soon as it is freed while `at_once`, after the allocator's own
/// delay otherwise. While the process is short of memory, what a running statement frees then
/// leaves the process instead of waiting a second on the heap that freed it, which can be the
/// difference between a statement served and one refused. Purging at once costs a busy statement
/// a fifth to two fifths of its time, so it is only for then: the memory sampler turns it on past
/// its line and off below it or once no statement is watching. Acts only on a change; a no-op
/// unless mimalloc is the allocator.
///
/// Safety: `mi_option_get` and `mi_option_set` take no pointers. mimalloc does not make
/// `mi_option_set` thread safe: it stores the option's value as a plain word that allocating
/// threads read at each purge, so a thread purging meanwhile reads the old delay or the new one,
/// both valid. The lock keeps two changes from interleaving, so the saved delays are always the
/// ones the process ran with before.
pub(crate) fn purge_at_once(at_once: bool) {
    #[cfg(all(not(miri), feature = "mimalloc"))]
    {
        let mut saved = SAVED_PURGE_DELAYS
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if saved.is_some() == at_once {
            return;
        }
        // SAFETY: see the doc-comment above; the lock is held across the reads and writes.
        unsafe {
            let (delay, mult) = if at_once {
                *saved = Some((
                    mi_option_get(MI_OPTION_PURGE_DELAY),
                    mi_option_get(MI_OPTION_ARENA_PURGE_MULT),
                ));
                (0, 0)
            } else {
                saved.take().unwrap_or_default()
            };
            mi_option_set(MI_OPTION_PURGE_DELAY, delay);
            mi_option_set(MI_OPTION_ARENA_PURGE_MULT, mult);
        }
    }
    #[cfg(not(all(not(miri), feature = "mimalloc")))]
    let _ = at_once;
}

/// A forced collect of the calling thread's heap, returning what it holds freed to the OS. Unlike
/// [`purge_allocator`] it waits for nothing, so a runtime worker can call it on its way to park.
pub(crate) fn collect_this_thread() {
    #[cfg(all(not(miri), feature = "mimalloc"))]
    // SAFETY: as in `purge_allocator`.
    unsafe {
        mi_collect(true)
    };
}

const DEFAULT_INTERVAL: Duration = Duration::from_millis(50);

/// Bytes per kibibyte — `/proc/self/status` reports `VmRSS` in kB
/// (actually KiB), which we convert to bytes.
const KIB_TO_BYTES: u64 = 1024;
/// Median percentile rank for RSS stats.
const RSS_MEDIAN_PERCENTILE: usize = 50;
/// P90 percentile rank for RSS stats.
const RSS_P90_PERCENTILE: usize = 90;
/// Divisor converting a percentile rank to a `[0, 1]` fraction.
const PERCENT_SCALE: f64 = 100.0;
/// Process status file carrying `VmRSS` and `RssAnon`.
const PROC_SELF_STATUS: &str = "/proc/self/status";
/// System memory summary carrying `MemAvailable`.
const PROC_MEMINFO: &str = "/proc/meminfo";
/// Aggregated smaps rollup (Anonymous / Rss / Shmem).
const PROC_SELF_SMAPS_ROLLUP: &str = "/proc/self/smaps_rollup";
/// Where the cgroup v2 hierarchy is mounted.
const CGROUP_MOUNT: &str = "/sys/fs/cgroup";
/// This process's place in that hierarchy, as `0::<relative path>`.
const PROC_SELF_CGROUP: &str = "/proc/self/cgroup";
/// cgroup v2 memory ceiling, or the literal `max`.
const CGROUP_MEMORY_MAX: &str = "memory.max";
/// cgroup v2 memory throttle, or the literal `max`.
const CGROUP_MEMORY_HIGH: &str = "memory.high";
/// cgroup v2 current charge: anonymous, page cache and kernel memory.
const CGROUP_MEMORY_CURRENT: &str = "memory.current";
/// cgroup v2 breakdown of that charge, read for its reclaimable part.
const CGROUP_MEMORY_STAT: &str = "memory.stat";
/// `memory.max` or `memory.high` for a cgroup with no limit of its own.
const CGROUP_UNLIMITED: &str = "max";
/// Where a cgroup v1 memory controller is mounted.
const CGROUP_V1_MEMORY_MOUNT: &str = "/sys/fs/cgroup/memory";
/// cgroup v1 memory ceiling.
const CGROUP_V1_MEMORY_LIMIT: &str = "memory.limit_in_bytes";
/// cgroup v1 writes no limit as the largest page-aligned `i64`; a ceiling at
/// or past this is none.
const CGROUP_V1_UNLIMITED_FROM: u64 = 1 << 62;

/// One-shot read of the calling process's current VmRSS in bytes.
pub fn current_rss_bytes() -> Option<u64> {
    status_field_bytes("VmRSS:")
}

/// The calling process's anonymous resident bytes (`RssAnon`), read from
/// `/proc/self/status`: the kernel's counter, with no allocator purge and no
/// walk of the mappings, so it is cheap enough to poll while a query runs.
/// Unlike [`current_anon_rss_bytes`] it includes pages the allocator has freed
/// but not yet returned, which is what a memory limit counts.
pub(crate) fn status_anon_rss_bytes() -> Option<u64> {
    status_field_bytes("RssAnon:")
}

/// A `/proc/self/status` field that the kernel reports in kB, in bytes.
pub(crate) fn status_field_bytes(field: &str) -> Option<u64> {
    let s = fs::read_to_string(PROC_SELF_STATUS).ok()?;
    for line in s.lines() {
        if let Some(rest) = line.strip_prefix(field) {
            let kb: u64 = rest.split_whitespace().next()?.parse().ok()?;
            return Some(kb * KIB_TO_BYTES);
        }
    }
    None
}

/// One-shot read of the memory available for a new allocation without
/// swapping, in bytes: this process's cgroup ceiling where it has one, the
/// host's `MemAvailable` otherwise.
///
/// The cgroup comes first because `/proc/meminfo` reports the machine, not
/// the limit the process actually lives under. In a 4 GiB container on a
/// large host it reads back tens of gigabytes free, a sizing decision made
/// on it admits work the cgroup cannot hold, and the OOM killer answers
/// instead of the throttle.
///
/// Returns `None` on platforms with neither, so every caller needs a
/// conservative fallback rather than a guess at the machine's size.
pub fn available_memory_bytes() -> Option<u64> {
    memory_budget().map(|(available, _)| available)
}

/// Total memory a sizing decision may spend, in bytes: the cgroup's ceiling
/// where it has one, the host's `MemTotal` otherwise. Paired with
/// [`available_memory_bytes`] so a reserve can be a share of whichever of the
/// two actually binds. `None` with neither.
pub fn total_memory_bytes() -> Option<u64> {
    memory_budget().map(|(_, total)| total)
}

/// Available and total together, always from the same source.
///
/// Taken as a pair because callers compare them: a cgroup-limited numerator
/// over a host-sized denominator, or the reverse, is not a share of anything.
/// The reverse is the dangerous one — host `MemAvailable` over a container's
/// ceiling reads as far more than 100% free and would admit without limit —
/// and it is reachable whenever the ceiling is readable but the charge is not.
/// So a cgroup answer needs every part of it to come back, or the host's pair
/// is used whole.
pub fn memory_budget() -> Option<(u64, u64)> {
    if let Some(budget) = cgroup_budget() {
        return Some(budget);
    }
    Some((meminfo_field("MemAvailable:")?, meminfo_field("MemTotal:")?))
}

/// What this process's cgroup can still take, and its ceiling. `None` without
/// cgroup v2, or where no cgroup from here to the root sets one, in which case
/// the host's figures are the right ones.
///
/// Walks leaf to root and takes the tightest of the ceilings it finds, because
/// a v2 limit binds every descendant: the ceiling that stops this process may
/// be set an ancestor away, on a systemd slice rather than the unit, or on a
/// Kubernetes pod rather than the container. Reading only the leaf sees `max`
/// there and sizes against the whole machine, which is the failure this path
/// exists to prevent.
fn cgroup_budget() -> Option<(u64, u64)> {
    let leaf = cgroup_dir()?;
    let mut tightest: Option<(u64, u64)> = None;
    for dir in cgroup_levels(Path::new(CGROUP_MOUNT), &leaf) {
        if let Some(budget) = cgroup_level_budget(dir) {
            tightest = Some(match tightest {
                // Headroom and ceiling are tracked together rather than
                // minimised apart: a level's headroom is only meaningful
                // against its own ceiling, and a share built from two levels
                // would describe neither.
                Some(current) if current.0 <= budget.0 => current,
                _ => budget,
            });
        }
    }
    tightest
}

/// The cgroups whose limits bind a process in `leaf`: `leaf` and each
/// ancestor up to and including `root`, leaf first.
fn cgroup_levels<'a>(root: &'a Path, leaf: &'a Path) -> impl Iterator<Item = &'a Path> {
    leaf.ancestors()
        .take_while(move |dir| dir.starts_with(root))
}

/// The tightest memory limit set on this process's cgroup or any ancestor:
/// the lowest `memory.high` (the throttle) or `memory.max` (the kill) from
/// its cgroup directory up to the mount root. `None` without cgroup v2, or
/// where no level sets either.
pub(crate) fn cgroup_memory_limit_bytes() -> Option<u64> {
    lowest_cgroup_limit(Path::new(CGROUP_MOUNT), &cgroup_dir()?)
}

/// [`cgroup_memory_limit_bytes`] over the hierarchy mounted at `root`, from
/// `leaf` up.
fn lowest_cgroup_limit(root: &Path, leaf: &Path) -> Option<u64> {
    cgroup_levels(root, leaf)
        .flat_map(|dir| [CGROUP_MEMORY_HIGH, CGROUP_MEMORY_MAX].map(|file| dir.join(file)))
        .filter_map(|file| parse_cgroup_limit(&fs::read_to_string(file).ok()?))
        .min()
}

/// The tightest cgroup v1 memory ceiling set on this process's memory cgroup
/// or any ancestor: the lowest `memory.limit_in_bytes` from its directory up
/// to the controller's mount. `None` without a v1 memory controller, or
/// where no level sets one.
pub(crate) fn cgroup_v1_memory_limit_bytes() -> Option<u64> {
    let root = Path::new(CGROUP_V1_MEMORY_MOUNT);
    let leaf = fs::read_to_string(PROC_SELF_CGROUP)
        .ok()
        .as_deref()
        .and_then(parse_cgroup_v1_memory_path)
        .map(|relative| root.join(relative))
        .filter(|nested| nested.join(CGROUP_V1_MEMORY_LIMIT).exists())
        .unwrap_or_else(|| root.to_path_buf());
    lowest_cgroup_v1_limit(root, &leaf)
}

/// [`cgroup_v1_memory_limit_bytes`] over the memory controller mounted at
/// `root`, from `leaf` up.
fn lowest_cgroup_v1_limit(root: &Path, leaf: &Path) -> Option<u64> {
    cgroup_levels(root, leaf)
        .filter_map(|dir| {
            fs::read_to_string(dir.join(CGROUP_V1_MEMORY_LIMIT))
                .ok()?
                .trim()
                .parse::<u64>()
                .ok()
        })
        .filter(|limit| *limit < CGROUP_V1_UNLIMITED_FROM)
        .min()
}

/// This process's cgroup v1 memory controller path, relative to its mount:
/// the line `<id>:<controllers>:<path>` whose comma-separated controllers
/// name `memory`.
fn parse_cgroup_v1_memory_path(raw: &str) -> Option<&str> {
    raw.lines().find_map(|line| {
        let mut fields = line.splitn(3, ':');
        let (_, controllers, path) = (fields.next()?, fields.next()?, fields.next()?);
        controllers
            .split(',')
            .any(|controller| controller == "memory")
            .then(|| path.trim().trim_start_matches('/'))
    })
}

/// Headroom and ceiling for one cgroup directory. `None` when it sets no
/// ceiling of its own, or when any of the three files it needs is unreadable.
fn cgroup_level_budget(dir: &Path) -> Option<(u64, u64)> {
    let limit = parse_cgroup_limit(&fs::read_to_string(dir.join(CGROUP_MEMORY_MAX)).ok()?)?;
    let current: u64 = fs::read_to_string(dir.join(CGROUP_MEMORY_CURRENT))
        .ok()?
        .trim()
        .parse()
        .ok()?;
    // Most of a compaction's charge is page cache, which the kernel reclaims
    // under pressure rather than OOM-killing for, so it counts as headroom —
    // the same accounting `MemAvailable` does for the host. Ceiling minus
    // charge alone would throttle a container nowhere near its limit.
    let stat = fs::read_to_string(dir.join(CGROUP_MEMORY_STAT)).ok()?;
    let reclaimable = memory_stat_field(&stat, "inactive_file").unwrap_or(0)
        + memory_stat_field(&stat, "slab_reclaimable").unwrap_or(0);
    Some((cgroup_headroom(limit, current, reclaimable), limit))
}

/// The directory holding this process's own cgroup v2 memory files, the leaf
/// of the walk in [`cgroup_budget`] and [`cgroup_memory_limit_bytes`].
///
/// Not simply the mount root. That is the process's own cgroup only when it
/// has a private cgroup namespace, which `docker run -m` gives it; a systemd
/// unit with `MemoryMax=`, or a Kubernetes runtime sharing the host's cgroup
/// namespace, leaves the process in a nested cgroup whose root carries no
/// `memory.max` at all. Reading only the root there finds nothing and falls
/// back to the host's figures, which is the case this path exists to avoid.
/// So the relative path comes from `/proc/self/cgroup`, with the mount root as
/// the fallback.
fn cgroup_dir() -> Option<PathBuf> {
    let root = Path::new(CGROUP_MOUNT);
    if let Some(relative) = fs::read_to_string(PROC_SELF_CGROUP)
        .ok()
        .as_deref()
        .and_then(parse_cgroup_path)
    {
        let nested = root.join(relative);
        if nested.join(CGROUP_MEMORY_MAX).exists() {
            return Some(nested);
        }
    }
    root.join(CGROUP_MEMORY_MAX)
        .exists()
        .then(|| root.to_path_buf())
}

/// This process's cgroup v2 path, relative to the mount root.
///
/// `/proc/self/cgroup` lists one controller per line; v2's is `0::<path>`,
/// with the path absolute-looking but relative to the mount. A process at the
/// root reads `0::/`, which joins to the root itself. cgroup v1 lists numbered
/// controllers and no `0::` line, so it reads as absent and the host's figures
/// are used, which is what a v1 host did before any of this existed.
fn parse_cgroup_path(raw: &str) -> Option<&str> {
    raw.lines()
        .find_map(|line| line.strip_prefix("0::"))
        .map(|path| path.trim().trim_start_matches('/'))
}

/// `memory.max` or `memory.high`, as bytes. `None` for the literal `max`, a
/// cgroup with no limit of its own.
fn parse_cgroup_limit(raw: &str) -> Option<u64> {
    let raw = raw.trim();
    if raw == CGROUP_UNLIMITED {
        return None;
    }
    raw.parse().ok()
}

/// Headroom left in a cgroup: what the ceiling has not charged, plus what is
/// charged but reclaimable. Saturating, because `current` can exceed the
/// ceiling momentarily and a sizing decision wants zero rather than a wrap.
fn cgroup_headroom(limit: u64, current: u64, reclaimable: u64) -> u64 {
    limit
        .saturating_sub(current)
        .saturating_add(reclaimable.min(current))
        .min(limit)
}

/// One `memory.stat` field, in bytes. The file is `key value` per line, in
/// bytes already, unlike `/proc/meminfo`'s kibibytes.
fn memory_stat_field(raw: &str, key: &str) -> Option<u64> {
    raw.lines()
        .filter_map(|line| line.split_once(' '))
        .find(|(name, _)| *name == key)
        .and_then(|(_, value)| value.trim().parse().ok())
}

/// One `/proc/meminfo` field, in bytes.
fn meminfo_field(prefix: &str) -> Option<u64> {
    let s = fs::read_to_string(PROC_MEMINFO).ok()?;
    for line in s.lines() {
        if let Some(rest) = line.strip_prefix(prefix) {
            let kb: u64 = rest.split_whitespace().next()?.parse().ok()?;
            return Some(kb * KIB_TO_BYTES);
        }
    }
    None
}

/// One-shot read of anonymous resident set (private heap) in bytes.
pub fn current_anon_rss_bytes() -> Option<u64> {
    purge_allocator();
    anon_rss_bytes_fast()
}

fn anon_rss_bytes_fast() -> Option<u64> {
    let rollup = fs::read_to_string(PROC_SELF_SMAPS_ROLLUP).ok()?;
    rollup
        .lines()
        .find(|l| l.starts_with("Anonymous:"))
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|v| v.parse::<u64>().ok())
        .map(|kb| kb * KIB_TO_BYTES)
}

/// Background-thread peak-RSS sampler.
pub struct PeakSampler {
    stop: Arc<AtomicBool>,
    handle: Option<JoinHandle<Vec<(u64, u64)>>>,
    /// Seed sample taken at start; reused if the sampler thread never runs.
    initial: (u64, u64),
}

#[derive(Debug, Clone, Copy)]
pub struct RssStats {
    /// Peak total VmRSS — what the cost model's RAM-hold leg bills.
    pub peak_rss_bytes: u64,
    pub median_rss_bytes: u64,
    pub p90_rss_bytes: u64,
    /// Peak anonymous (private heap) RSS — diagnostic only.
    pub peak_anon_rss_bytes: u64,
    /// Peak file-backed resident bytes — diagnostic only.
    pub peak_file_rss_bytes: u64,
}

impl RssStats {
    fn from_samples(mut samples: Vec<(u64, u64)>) -> Self {
        if samples.is_empty() {
            samples.push((
                current_rss_bytes().unwrap_or(0),
                anon_rss_bytes_fast().unwrap_or(0),
            ));
        }
        let peak_anon = samples.iter().map(|(_, a)| *a).max().unwrap_or(0);
        let peak_file = samples
            .iter()
            .map(|(t, a)| t.saturating_sub(*a))
            .max()
            .unwrap_or(0);
        let mut totals: Vec<u64> = samples.iter().map(|(t, _)| *t).collect();
        totals.sort_unstable();
        Self {
            peak_rss_bytes: *totals.last().expect("rss samples is non-empty"),
            median_rss_bytes: percentile_nearest_rank(&totals, RSS_MEDIAN_PERCENTILE),
            p90_rss_bytes: percentile_nearest_rank(&totals, RSS_P90_PERCENTILE),
            peak_anon_rss_bytes: peak_anon,
            peak_file_rss_bytes: peak_file,
        }
    }
}

fn percentile_nearest_rank(sorted: &[u64], percentile: usize) -> u64 {
    debug_assert!(!sorted.is_empty());
    let rank = ((percentile as f64 / PERCENT_SCALE) * sorted.len() as f64).ceil() as usize;
    sorted[rank.saturating_sub(1).min(sorted.len() - 1)]
}

impl PeakSampler {
    /// Start a sampler with the default cadence (50 ms).
    pub fn start_default() -> Self {
        Self::start(DEFAULT_INTERVAL)
    }

    /// Start a sampler that polls VmRSS every `interval`.
    pub fn start(interval: Duration) -> Self {
        purge_allocator();
        let stop = Arc::new(AtomicBool::new(false));
        let initial = (
            current_rss_bytes().unwrap_or(0),
            anon_rss_bytes_fast().unwrap_or(0),
        );

        let stop_t = Arc::clone(&stop);
        // Sampling is best-effort: if the OS refuses a thread, degrade to
        // the initial snapshot instead of aborting the process.
        let handle = thread::Builder::new()
            .name("rss-sampler".into())
            .spawn(move || {
                let mut samples = vec![initial];
                while !stop_t.load(Ordering::Acquire) {
                    if let Some(rss) = current_rss_bytes() {
                        samples.push((rss, anon_rss_bytes_fast().unwrap_or(0)));
                    }
                    // Interruptible wait so `stop_stats` can unpark promptly.
                    thread::park_timeout(interval);
                }
                if let Some(rss) = current_rss_bytes() {
                    samples.push((rss, anon_rss_bytes_fast().unwrap_or(0)));
                }
                samples
            })
            .ok();

        Self {
            stop,
            handle,
            initial,
        }
    }

    /// Stop the sampler and return peak VmRSS (bytes).
    pub fn stop(self) -> u64 {
        self.stop_stats().peak_rss_bytes
    }

    /// Stop the sampler and return peak / median / p90 plus anon/file peaks.
    pub fn stop_stats(mut self) -> RssStats {
        self.stop.store(true, Ordering::Release);
        if let Some(handle) = self.handle.as_ref() {
            handle.thread().unpark();
        }
        let samples = self
            .handle
            .take()
            .and_then(|h| h.join().ok())
            .unwrap_or_else(|| vec![self.initial]);
        RssStats::from_samples(samples)
    }
}

/// Settled `(rss, anonymous, file_backed, shmem)` after an allocator purge.
pub fn settled_rss_breakdown() -> Option<(u64, u64, u64, u64)> {
    purge_allocator();
    let rollup = fs::read_to_string(PROC_SELF_SMAPS_ROLLUP).ok()?;
    let kb = |key: &str| -> u64 {
        rollup
            .lines()
            .find(|l| l.starts_with(key))
            .and_then(|l| l.split_whitespace().nth(1))
            .and_then(|v| v.parse().ok())
            .unwrap_or(0)
    };
    let rss = kb("Rss:") * KIB_TO_BYTES;
    let anon = kb("Anonymous:") * KIB_TO_BYTES;
    let shmem = kb("Shmem:") * KIB_TO_BYTES;
    let file_backed = rss.saturating_sub(anon).saturating_sub(shmem);
    Some((rss, anon, file_backed, shmem))
}

/// Log the anonymous-vs-file-backed RSS split with a phase label.
pub fn log_rss_breakdown(label: &str) {
    let Some((rss, anon, file_backed, shmem)) = settled_rss_breakdown() else {
        return;
    };
    debug!(
        "[rss-breakdown] {label}: rss={} anonymous={} file_backed={} shmem={}",
        fmt_bytes(rss),
        fmt_bytes(anon),
        fmt_bytes(file_backed),
        fmt_bytes(shmem),
    );
}

pub fn fmt_bytes(b: u64) -> String {
    const KIB: u64 = 1 << 10;
    const MIB: u64 = 1 << 20;
    const GIB: u64 = 1 << 30;
    if b >= GIB {
        format!("{:.2} GiB", b as f64 / GIB as f64)
    } else if b >= MIB {
        format!("{:.2} MiB", b as f64 / MIB as f64)
    } else if b >= KIB {
        format!("{:.1} KiB", b as f64 / KIB as f64)
    } else {
        format!("{b} B")
    }
}

#[cfg(test)]
mod tests {
    #[cfg(all(not(miri), feature = "mimalloc"))]
    use std::env;
    use std::hint::black_box;
    #[cfg(all(not(miri), feature = "mimalloc"))]
    use std::ptr;

    #[cfg(all(not(miri), feature = "mimalloc"))]
    use libmimalloc_sys::mi_reserve_os_memory_ex;
    use tempfile::TempDir;

    use super::*;

    /// The arena size mimalloc asks for once the heap passes about 120 GiB.
    #[cfg(all(not(miri), feature = "mimalloc"))]
    const LARGEST_ARENA_BYTES: usize = 16 << 30;

    /// The option numbers [`purge_at_once`] sets are mimalloc's purge delay and arena multiplier,
    /// and a switch to purging at once and back leaves them where they were: those options'
    /// defaults, 1000 ms and 1, unless the environment sets them. A mimalloc that numbers its
    /// options differently fails here instead of setting another option.
    #[cfg(all(not(miri), feature = "mimalloc"))]
    #[test]
    fn purging_at_once_and_back_restores_mimallocs_purge_delays() {
        // SAFETY: as in `purge_at_once`.
        let delays = || unsafe {
            (
                mi_option_get(MI_OPTION_PURGE_DELAY),
                mi_option_get(MI_OPTION_ARENA_PURGE_MULT),
            )
        };
        let before = delays();
        purge_at_once(true);
        purge_at_once(false);
        assert_eq!(delays(), before, "the delays it started with are back");
        let set = |name| env::var_os(name).is_some();
        if !set("MIMALLOC_PURGE_DELAY") {
            assert_eq!(
                before.0, 1000,
                "option {MI_OPTION_PURGE_DELAY} is the purge delay"
            );
        }
        if !set("MIMALLOC_ARENA_PURGE_MULT") {
            assert_eq!(
                before.1, 1,
                "option {MI_OPTION_ARENA_PURGE_MULT} is the arena multiplier"
            );
        }
    }

    const TEST_SAMPLER_INTERVAL_MS: u64 = 1_000;
    /// A sampler's peak is at least this share of the RSS read just after it starts: other tests
    /// in this process free memory in between, but never half of it, and a sampler that reports
    /// nothing still fails.
    const TEST_RSS_FLOOR_DIVISOR: u64 = 2;
    const TEST_ALLOC_SIZE_BYTES: usize = 32 * 1024 * 1024;
    const TEST_PAGE_STRIDE_BYTES: usize = 4096;
    const TEST_MIN_RSS_GROWTH_BYTES: u64 = 16 * 1024 * 1024;
    /// Fast poll interval so the growth test can observe the allocation.
    const TEST_GROWTH_SAMPLER_INTERVAL: Duration = Duration::from_millis(5);
    /// Hold the allocation long enough for at least one sampler tick.
    const TEST_GROWTH_HOLD: Duration = Duration::from_millis(50);
    /// Retry budget for the growth test. RSS is process-global, so a
    /// concurrent test in the same binary freeing memory between the
    /// baseline snapshot and the sampler's peak window shrinks the
    /// observed delta and can mask the faulted allocation. Each attempt
    /// takes a fresh baseline, so a false failure requires that
    /// interference to recur on every attempt.
    const TEST_GROWTH_ATTEMPTS: usize = 5;

    #[cfg(feature = "test-helpers")]
    #[test]
    fn a_purge_waits_for_the_one_running() {
        // A purge started while another runs, as a statement's start does while the cache purges.
        //  - it does not return while the other runs;
        //  - it returns once the other is done.
        // This test pins that no caller reads the process before its memory is given back.
        let running = hold_purges();
        let waiting = thread::spawn(purge_allocator);
        thread::sleep(TEST_GROWTH_HOLD);
        assert!(!waiting.is_finished(), "returned with nothing given back");
        drop(running);
        waiting.join().expect("purged");
    }

    #[test]
    fn current_rss_is_nonzero_on_linux() {
        if let Some(rss) = current_rss_bytes() {
            assert!(rss > 0, "VmRSS reported as zero — parse error?");
        }
    }

    #[test]
    fn a_sampler_stopped_at_once_reports_the_process_memory() {
        // A sampler started and stopped at once, with the process's RSS read just after it starts.
        //  - Its peak is at least half that reading: other tests in this process free memory in
        //    between, so the two need not match.
        // This test pins that a sampler stopped at once still reports the process's memory.
        let s = PeakSampler::start(Duration::from_millis(TEST_SAMPLER_INTERVAL_MS));
        let after_start = current_rss_bytes();
        let peak = s.stop();
        if let Some(after) = after_start {
            let floor = after / TEST_RSS_FLOOR_DIVISOR;
            assert!(peak >= floor, "peak {peak} < floor {floor} of {after}");
        }
    }

    /// One growth-test attempt: snapshot a fresh baseline, fault
    /// [`TEST_ALLOC_SIZE_BYTES`] under a running sampler, and return
    /// `(baseline, peak)`. `None` when VmRSS is unavailable (no procfs).
    fn fault_alloc_and_sample_peak() -> Option<(u64, u64)> {
        purge_allocator();
        let baseline = current_rss_bytes()?;
        let s = PeakSampler::start(TEST_GROWTH_SAMPLER_INTERVAL);
        let mut v: Vec<u8> = vec![0; TEST_ALLOC_SIZE_BYTES];
        for chunk in v.chunks_mut(TEST_PAGE_STRIDE_BYTES) {
            chunk[0] = 1;
        }
        thread::sleep(TEST_GROWTH_HOLD);
        black_box(&v);
        Some((baseline, s.stop()))
    }

    #[test]
    fn sampler_observes_allocation_growth() {
        let mut last = (0, 0);
        for _ in 0..TEST_GROWTH_ATTEMPTS {
            let Some((baseline, peak)) = fault_alloc_and_sample_peak() else {
                return;
            };
            if peak >= baseline + TEST_MIN_RSS_GROWTH_BYTES {
                return;
            }
            last = (baseline, peak);
        }
        let (baseline, peak) = last;
        panic!(
            "sampler missed the 32 MiB faulted allocation in \
             {TEST_GROWTH_ATTEMPTS} attempts: last baseline={baseline}, \
             last peak={peak}"
        );
    }

    #[test]
    fn rss_stats_use_nearest_rank_percentiles() {
        let stats = RssStats::from_samples(vec![(50, 5), (10, 1), (40, 30), (20, 2), (30, 3)]);
        assert_eq!(stats.peak_rss_bytes, 50);
        assert_eq!(stats.median_rss_bytes, 30);
        assert_eq!(stats.p90_rss_bytes, 50);
        assert_eq!(stats.peak_anon_rss_bytes, 30);
        assert_eq!(stats.peak_file_rss_bytes, 45);
    }

    /// A cgroup with no ceiling of its own reads back as absent, so the
    /// caller falls through to the host's figures rather than treating the
    /// literal `max` as a byte count.
    #[test]
    fn an_unlimited_cgroup_has_no_limit() {
        assert_eq!(parse_cgroup_limit("max\n"), None);
        assert_eq!(parse_cgroup_limit("4294967296\n"), Some(4_294_967_296));
        assert_eq!(parse_cgroup_limit(""), None);
    }

    /// Headroom counts what the ceiling has not charged plus what is charged
    /// but reclaimable, because most of a merge's charge is page cache the
    /// kernel drops under pressure rather than OOM-killing for.
    #[test]
    fn cgroup_headroom_counts_reclaimable_charge() {
        const GIB: u64 = 1024 * 1024 * 1024;
        // 4 GiB ceiling, 3 GiB charged, 2 GiB of it reclaimable file pages.
        assert_eq!(cgroup_headroom(4 * GIB, 3 * GIB, 2 * GIB), 3 * GIB);
        // Nothing reclaimable: only the uncharged remainder is available.
        assert_eq!(cgroup_headroom(4 * GIB, 3 * GIB, 0), GIB);
        // Over the ceiling, and a reclaimable figure larger than the charge:
        // neither may wrap or exceed the ceiling.
        assert_eq!(cgroup_headroom(4 * GIB, 5 * GIB, 0), 0);
        assert_eq!(cgroup_headroom(4 * GIB, GIB, 9 * GIB), 4 * GIB);
    }

    /// A nested cgroup's path is read relative to the mount, and the root
    /// case joins to the mount itself. Without this a process in a nested
    /// cgroup (a systemd unit, or a container sharing the host's cgroup
    /// namespace) reads no ceiling at all and silently sizes against the host.
    #[test]
    fn a_nested_cgroup_path_is_read_relative_to_the_mount() {
        assert_eq!(
            parse_cgroup_path("0::/system.slice/infino.service\n"),
            Some("system.slice/infino.service")
        );
        assert_eq!(parse_cgroup_path("0::/\n"), Some(""));
        // v1 lists numbered controllers and no `0::` line.
        assert_eq!(
            parse_cgroup_path("11:memory:/docker/abc\n4:cpu:/docker/abc\n"),
            None
        );
    }

    /// `memory.stat` is `key value` in bytes, not `/proc/meminfo`'s kibibytes,
    /// and a prefix must not match a longer key.
    #[test]
    fn memory_stat_fields_parse_in_bytes() {
        let raw = "anon 1024\nfile 2048\ninactive_file 512\nslab_reclaimable 256\n";
        assert_eq!(memory_stat_field(raw, "inactive_file"), Some(512));
        assert_eq!(memory_stat_field(raw, "slab_reclaimable"), Some(256));
        assert_eq!(memory_stat_field(raw, "file"), Some(2048));
        assert_eq!(memory_stat_field(raw, "absent"), None);
    }

    /// A worker unit's cgroup, under a fake mount root.
    const WORKER_CGROUP: &str = "system.slice/worker.service";
    /// The worker unit's throttle (`memory.high`).
    const WORKER_HIGH: u64 = 7_516_192_768;
    /// The worker unit's kill (`memory.max`).
    const WORKER_MAX: u64 = 8_589_934_592;
    /// A parent slice's limit, tighter than the worker's own.
    const PARENT_MAX: u64 = 1000;

    /// A fake cgroup v2 hierarchy: `files` are (path under the root, content).
    fn hierarchy(files: &[(&str, String)]) -> TempDir {
        let root = TempDir::new().expect("tempdir");
        for (path, content) in files {
            let file = root.path().join(path);
            fs::create_dir_all(file.parent().expect("a file under the root"))
                .expect("create cgroup dir");
            fs::write(file, content).expect("write cgroup file");
        }
        root
    }

    #[test]
    fn the_cgroup_memory_limit_is_the_lowest_set_on_the_path() {
        let root = hierarchy(&[
            ("system.slice/memory.high", CGROUP_UNLIMITED.into()),
            ("system.slice/memory.max", CGROUP_UNLIMITED.into()),
            (
                "system.slice/worker.service/memory.high",
                WORKER_HIGH.to_string(),
            ),
            (
                "system.slice/worker.service/memory.max",
                WORKER_MAX.to_string(),
            ),
        ]);
        let leaf = root.path().join(WORKER_CGROUP);
        assert_eq!(lowest_cgroup_limit(root.path(), &leaf), Some(WORKER_HIGH));
    }

    #[test]
    fn a_parent_cgroup_limit_tighter_than_the_leafs_wins() {
        let root = hierarchy(&[
            ("system.slice/memory.max", PARENT_MAX.to_string()),
            (
                "system.slice/worker.service/memory.max",
                WORKER_MAX.to_string(),
            ),
        ]);
        let leaf = root.path().join(WORKER_CGROUP);
        assert_eq!(lowest_cgroup_limit(root.path(), &leaf), Some(PARENT_MAX));
    }

    #[test]
    fn a_cgroup_path_with_no_limit_anywhere_has_none() {
        let root = hierarchy(&[
            ("system.slice/memory.max", CGROUP_UNLIMITED.into()),
            (
                "system.slice/worker.service/memory.high",
                CGROUP_UNLIMITED.into(),
            ),
            (
                "system.slice/worker.service/memory.max",
                CGROUP_UNLIMITED.into(),
            ),
        ]);
        let leaf = root.path().join(WORKER_CGROUP);
        assert_eq!(lowest_cgroup_limit(root.path(), &leaf), None);
    }

    /// A cgroup v1 ceiling is the lowest set on the path; the value v1 writes
    /// for none is none.
    #[test]
    fn the_cgroup_v1_memory_limit_is_the_lowest_set_on_the_path() {
        let unlimited = (CGROUP_V1_UNLIMITED_FROM + 1).to_string();
        let root = hierarchy(&[
            ("memory.limit_in_bytes", unlimited.clone()),
            ("system.slice/memory.limit_in_bytes", PARENT_MAX.to_string()),
            (
                "system.slice/worker.service/memory.limit_in_bytes",
                unlimited.clone(),
            ),
        ]);
        let leaf = root.path().join(WORKER_CGROUP);
        assert_eq!(lowest_cgroup_v1_limit(root.path(), &leaf), Some(PARENT_MAX));
        let none = hierarchy(&[("memory.limit_in_bytes", unlimited)]);
        assert_eq!(lowest_cgroup_v1_limit(none.path(), none.path()), None);
    }

    /// The memory controller's path is read from its own line, whichever
    /// controllers share it; v2's line names none.
    #[test]
    fn the_cgroup_v1_memory_path_is_read_from_its_controllers_line() {
        let raw = "12:cpu,cpuacct:/a\n4:memory:/docker/abc\n0::/\n";
        assert_eq!(parse_cgroup_v1_memory_path(raw), Some("docker/abc"));
        let shared = "3:blkio,memory:/kubepods/pod1\n";
        assert_eq!(parse_cgroup_v1_memory_path(shared), Some("kubepods/pod1"));
        assert_eq!(parse_cgroup_v1_memory_path("0::/user.slice\n"), None);
    }

    /// The walk reads the leaf, every ancestor and the mount root, and
    /// nothing above the root.
    #[test]
    fn cgroup_levels_run_from_the_leaf_to_the_mount_root() {
        let root = Path::new(CGROUP_MOUNT);
        let leaf = root.join(WORKER_CGROUP);
        let slice = root.join("system.slice");
        let levels: Vec<&Path> = cgroup_levels(root, &leaf).collect();
        assert_eq!(levels, [leaf.as_path(), slice.as_path(), root]);
    }

    #[cfg(all(not(miri), feature = "mimalloc"))]
    #[test]
    fn the_allocator_takes_a_16_gib_arena() {
        // Reserve address space for one 16 GiB arena of its own, nothing committed:
        //  - unpatched mimalloc 3.3.2 refuses it, and past 120 GiB of heap falls back to one
        //    mapping per 64 KiB until the process aborts at the kernel's mapping limit
        //  - the patched crate that `[patch.crates-io]` in `Cargo.toml` builds takes it
        // This test pins that the build links the patched crate, not the crates.io one.
        let mut arena = ptr::null_mut();
        // SAFETY: mimalloc reserves fresh address space and writes the new arena's id to `arena`.
        let status =
            unsafe { mi_reserve_os_memory_ex(LARGEST_ARENA_BYTES, false, false, true, &mut arena) };
        assert_eq!(status, 0);
    }
}
