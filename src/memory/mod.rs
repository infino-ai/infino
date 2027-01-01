// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! Per-connection memory budget.
//!
//! Infino keeps data on object storage. To answer a query it pulls the
//! superfiles it needs onto local disk and memory-maps them, so most of the
//! memory a query touches is those mapped files — and the OS owns that: it
//! drops mapped pages when it needs the RAM back. What the OS *can't* reclaim
//! is the plain heap a query allocates on top — decode buffers, the vector
//! shortlist, SQL result batches, ingest buffers. Left unchecked, that heap is
//! what grows until the process is killed. This budget guards it.
//!
//! # What we track
//!
//! Only the allocations that grow with the data or the query, and a caller
//! reserves the bytes *before* it allocates them — so the budget can say no in
//! advance:
//!   - the vector shortlist fetched for a search,
//!   - the working state of the SQL operators that buffer — sorts, aggregates,
//!     joins, repartitions — which DataFusion reserves through the pool in
//!     `datafusion_pool`,
//!   - ingest buffers,
//!   - the buffers a compaction merge holds: its decoded rows, its column
//!     writers, its postings and its document order. These are charged as
//!     they are held and never refused ([`ConnectionMemoryBudget::charge`]):
//!     the merge runs anyway, and the foreground is refused sooner while it
//!     does. Not yet its input dictionaries, per-term encode state, the
//!     document lengths its full-text index builds, its vector-index buffers,
//!     or a full-text index it rebuilds from rows.
//!
//! # What we don't
//!
//! Everything already small or bounded by construction — a top-k heap holds k
//! rows, posting lists stream through, scratch is a fixed size. Reserving at
//! each of these would be noise, so we skip them and cover them with a small
//! headroom margin instead.
//!
//! That headroom is exactly why a bounded budget enforces against only **90%
//! of the value given in config** — the spare 10% absorbs all of these
//! untracked allocations. We trade exact accounting for far less plumbing, the
//! same bargain the query engines make.
//!
//! Nor the batches a SQL plan streams between its operators — a scan's decoded
//! pages, a filter's or projection's output, the rows an `unnest` repeats, the
//! result as it is collected. DataFusion reserves none of them, and a streaming
//! scan runs even at a zero gate. They are bounded per batch, not by the
//! budget, and a batch is only as small as its rows: one that repeats a long
//! text column many times over can be larger than the whole budget.
//!
//! # Process memory limit
//!
//! What bounds those batches is a process-wide limit on SQL (`resident`): a
//! running statement is refused once the process's anonymous resident memory
//! passes it, unless letting go of what is kept between queries (`kept`), or
//! of what a statement stopped lately left behind, brings it back under, or a
//! larger statement accounts for the excess (`statement`); a new one first
//! gives back what no statement uses.
//! It reads the process, not the reservations, so it sees every
//! batch whichever operator allocated it. The limit is 90% of the process's
//! cgroup memory limit (less in a small one), or `memory.process_limit_bytes` in config; with
//! neither, there is none.
//!
//! # When the budget is full
//!
//! A reservation that would cross the limit first asks the holders of memory
//! that can be given back (see [`Reclaim`]) to give it back, and tries once
//! more. If it still doesn't fit, it fails with [`OverBudget`]. The caller
//! turns that into a normal query error — one query fails cleanly, instead of
//! the whole process running out of memory.
//!
//! A vector search's cold read (a download from object storage) waits instead,
//! for up to 30 seconds, while other cold reads on the connection hold memory
//! that will come back, and fails only if that doesn't make room (see
//! [`ConnectionMemoryBudget::admit_cold_read`]).
//!
//! # Two modes
//!
//! Fixed when the budget is built:
//!   - **measured** ([`ConnectionMemoryBudget::measured`], the default) — counts
//!     usage so we can see it, but never refuses. No change in behaviour.
//!   - **bounded** ([`ConnectionMemoryBudget::with_limit`]) — refuses once usage
//!     would cross the ceiling. The ceiling is 90% of the configured value,
//!     leaving the 10% headroom above.
//!
//! # How it fits together
//!
//! One budget is made per connection and shared by everything that connection
//! runs at once, so what's bounded is the running total of live reservations —
//! not any single allocation. Each reservation hands its bytes back when it is
//! dropped.
//!
//! ```text
//!
//!  query / ingest call sites
//!        │ try_reserve(n)               │ try_reserve(m)
//!        ▼                              ▼
//!   ┌──────────────┐             ┌──────────────┐
//!   │  Reservation │             │  Reservation │   each holds its bytes;
//!   │   size = n   │             │   size = m   │   Drop returns them
//!   └──────┬───────┘             └──────┬───────┘
//!          │ Arc                        │ Arc
//!          └──────────────┬─────────────┘
//!                         │
//!                         ▼
//!            ┌───────────────────────────────┐
//!            │     ConnectionMemoryBudget    │   one per connection, shared
//!            │      used:  AtomicUsize       │   across all its concurrent
//!            │     limit: Option<usize>      │   work
//!            └───────────────────────────────┘
//!
//!   bounded quantity  =  Σ live reservations  ≤  limit   (when a limit is set)
//! ```

// The call sites — the connection that owns the budget, and the query / ingest
// paths that reserve against it — arrive in the follow-up changes. Until then
// these items are exercised only by the tests below; this allow is removed as
// the call sites are wired in.
#![allow(dead_code)]

use std::{
    error::Error,
    fmt,
    pin::pin,
    sync::{
        Arc, Mutex, MutexGuard, PoisonError, Weak,
        atomic::{AtomicU64, AtomicUsize, Ordering},
    },
    time::Duration,
};

use tokio::{
    sync::Notify,
    time::{Instant, timeout_at},
};

use crate::runtime_metrics::rss::fmt_bytes;

pub(crate) mod datafusion_pool;
mod kept;
mod resident;
mod statement;
pub(crate) mod stop;

use datafusion_pool::foreground_floor;
pub(crate) use datafusion_pool::{SqlSpill, budgeted_session_context};
pub(crate) use kept::{KeptMemory, kept_covers, register_kept, release_could_cover, release_kept};
#[cfg(test)]
pub(crate) use resident::HandBack;
pub(crate) use resident::{
    LONGEST_REST, ROOM_WAIT, hand_back_freed, hand_back_freed_everywhere, handed_back_since,
    over_process_limit, over_process_limit_while_draining, process_limit, process_limit_exceeded,
    process_over_limit, process_over_limit_after_hand_back, recent_anon_rss_bytes,
    recent_anon_rss_reading, stopped_lately, tolerance,
};
pub(crate) use statement::{
    StatementMemory, a_running_statement_accounts_for, collect_unless_stopped, metered,
    stopped_statements_hold,
};

test_visible! {
    /// Replace this process's SQL memory limit — resolved from config or the
    /// cgroup on first use — with `limit` (`None`: no limit). Process-wide, so
    /// only a test binary of its own may call it.
    fn set_process_memory_limit(limit: Option<u64>) {
        resident::set_process_limit(limit)
    }
}

/// The fraction of a configured budget we actually enforce: gate at 9/10 and
/// leave the final 1/10 as headroom for allocations too small to track. Applied
/// once, in [`ConnectionMemoryBudget::with_limit`].
const ENFORCED_BUDGET_NUMERATOR: u128 = 9;
const ENFORCED_BUDGET_DENOMINATOR: u128 = 10;

/// The enforced limit over the bytes a connection's Parquet predicate caches may
/// hold, all statements and scans together (see [`PredicateCacheHold`]). The
/// budget leaves a ninth of its limit above it for memory it doesn't track; a
/// twentieth is about half of that, so the rest stays for the other untracked
/// memory. A starting point, not a measured optimum.
const PREDICATE_CACHE_DIVISOR: usize = 20;

/// The limit of [`ConnectionMemoryBudget::with_room`]: far past what any test holds.
#[cfg(test)]
const ROOM_FOR_TESTS: u64 = 1 << 40;

/// Longest a cold read waits for room before it fails with [`OverBudget`].
/// Far longer than a cold read takes to finish, so a read still waiting this
/// long is being passed over by others, not waiting its turn.
const COLD_READ_MAX_WAIT: Duration = Duration::from_secs(30);

/// A connection's live memory budget: an atomic byte counter against an
/// optional ceiling. Cloned via `Arc` to every place the connection allocates,
/// so the bounded quantity is the sum of all live [`Reservation`]s.
///
/// One concrete type covers both modes — measured vs bounded is the optional
/// limit, not a different policy — so there is no trait. The one trait we do
/// implement is the query engine's memory-pool interface, in a thin adapter
/// that forwards to an `Arc<ConnectionMemoryBudget>`.
///
/// Must be `pub`: the `pub` vector-search functions take this type as an
/// argument. It is still not public API, because `lib.rs` makes the whole `memory`
/// module `pub` only under `test-helpers``, so a shipped build keeps this type crate-internal.
#[derive(Debug)]
pub struct ConnectionMemoryBudget {
    // Enforced ceiling in bytes, already reduced to the headroom gate.
    // `None` is measure-only: count usage, never refuse.
    limit: Option<usize>,
    // Bytes reserved across all live reservations. Every access is `Relaxed`: this is a pure
    // accounting counter, it guards no other memory, so no  stronger ordering is needed.
    used: AtomicUsize,
    // The largest memory `used` ever reached. Observability only, never gates. Exact
    // even under concurrency: each grow records its own atomic post-add value,
    // and `fetch_max` can't lose a maximum.
    peak_used: AtomicUsize,
    // Count of refused reservations (a count, not bytes); observability only,
    // never affects gating.
    denials: AtomicU64,
    // Holders that give memory back when a reservation doesn't fit.
    reclaimers: Mutex<Vec<Weak<dyn Reclaim>>>,
    // Bytes cold reads hold. Changed under the lock together with the
    // reservations it counts, so a refused read sees exactly the memory cold
    // reads can still give back.
    cold_read_bytes: Mutex<usize>,
    // Cold reads waiting for room, so a release wakes them only when there
    // are any: most releases pay one atomic load.
    cold_read_waiters: AtomicUsize,
    // Bytes background downloads hold. Also counted in `used` and `cold_read_bytes`.
    background_bytes: AtomicUsize,
    // Bytes the connection's Parquet predicate caches may hold, which no
    // reservation counts (see `PredicateCacheHold`).
    predicate_cache_bytes: AtomicUsize,
    // Bytes background work holds through [`Self::charge`], such as a merge's buffers. Also
    // counted in `used`. Never refused and never given back on request, so shares and reclaim
    // look at the room left beside them (see [`Self::fits_share`] and [`Self::try_grow`]).
    charged: AtomicUsize,
    // Merges started past the room, as nothing else of their pass was merging.
    #[cfg(test)]
    started_without_room: AtomicUsize,
    // Held across each change to `charged` and across [`Self::merge_room`]'s reads, so a charge
    // landing midway through them is never counted as room.
    charge_change: Mutex<()>,
    // Sent on every release while a cold read is waiting, to all of them.
    released: Notify,
    // Set on a merge's own budget ([`MergeChargeGroup`]): every charge on it is charged to this
    // connection budget too. Such a budget is only charged, never reserved from.
    parent: Option<Arc<ConnectionMemoryBudget>>,
    // On a merge's own budget, what the merge is expected to charge at its peak while it runs.
    expected: AtomicUsize,
    // The merges' own budgets charging this one, of every table on the connection.
    merges: Mutex<Vec<Weak<ConnectionMemoryBudget>>>,
    // Live [`MergeChargeGroup`]s. Named in a refusal, as their room comes back
    // when they end, and never read for admission.
    merges_running: AtomicUsize,
}

/// Memory a holder can give back when the connection needs it for something
/// else: bytes it keeps only to save work later, like read-ahead's downloads,
/// which the scan can read again.
pub(crate) trait Reclaim: Send + Sync {
    /// Give back everything held, and hold nothing more.
    fn reclaim(&self);
}

impl ConnectionMemoryBudget {
    /// A bounded budget no test fills, for a test of what only a limited budget does.
    #[cfg(test)]
    pub(crate) fn with_room() -> Arc<Self> {
        Self::with_limit(ROOM_FOR_TESTS)
    }

    /// Hold every byte the budget has room for, once the holders that can give memory back have
    /// given it, so a test's next reservation fits only in what the test frees.
    #[cfg(test)]
    pub(crate) fn hold_all(self: &Arc<Self>) -> Reservation {
        let mut held = Reservation {
            budget: Arc::clone(self),
            size: 0,
        };
        // A request past the room asks those holders first.
        while held
            .try_grow(self.remaining().expect("a bounded budget").max(1))
            .is_ok()
        {}
        held
    }

    /// A measure-only budget: counts usage but never refuses. The default when
    /// no limit is configured.
    pub fn measured() -> Arc<Self> {
        Self::new(None, None)
    }

    /// A budget enforcing `limit`, charging `parent` too when it has one.
    fn new(limit: Option<usize>, parent: Option<Arc<Self>>) -> Arc<Self> {
        Arc::new(Self {
            limit,
            used: AtomicUsize::new(0),
            peak_used: AtomicUsize::new(0),
            denials: AtomicU64::new(0),
            reclaimers: Mutex::new(Vec::new()),
            cold_read_bytes: Mutex::new(0),
            cold_read_waiters: AtomicUsize::new(0),
            background_bytes: AtomicUsize::new(0),
            predicate_cache_bytes: AtomicUsize::new(0),
            charged: AtomicUsize::new(0),
            #[cfg(test)]
            started_without_room: AtomicUsize::new(0),
            charge_change: Mutex::new(()),
            released: Notify::new(),
            parent,
            expected: AtomicUsize::new(0),
            merges: Mutex::new(Vec::new()),
            merges_running: AtomicUsize::new(0),
        })
    }

    /// A bounded budget. `configured_bytes` is the operator-facing value; the
    /// enforced ceiling is 90% of it, leaving headroom for small untracked
    /// allocations.
    ///
    /// Expects `configured_bytes > 0`; use
    /// [`from_budget_bytes`](Self::from_budget_bytes) when `0` should mean
    /// measure-only. A value below ~10 bytes rounds down to a `0` ceiling that
    /// refuses everything, but that never happens at real (MB/GB) budgets.
    pub fn with_limit(configured_bytes: u64) -> Arc<Self> {
        debug_assert!(
            configured_bytes > 0,
            "with_limit expects a positive budget; 0 / unset means measured() at the call site"
        );

        let limit = (configured_bytes as u128 * ENFORCED_BUDGET_NUMERATOR
            / ENFORCED_BUDGET_DENOMINATOR) as usize;

        Self::new(Some(limit), None)
    }

    /// Up to `want` bytes for a scan's Parquet predicate caches, out of what the
    /// connection's other scans leave of a [`PREDICATE_CACHE_DIVISOR`]th of the
    /// limit, or `None` when the budget is measure-only and nothing caps them.
    /// The bytes come back when the hold drops.
    pub(crate) fn hold_predicate_cache(
        self: &Arc<Self>,
        want: usize,
    ) -> Option<PredicateCacheHold> {
        let allowance = self.limit? / PREDICATE_CACHE_DIVISOR;
        let mut bytes = 0;
        // `fetch_update` retries if another scan took or gave back bytes in
        // between. It can't fail: the closure always returns `Some`.
        let _ =
            self.predicate_cache_bytes
                .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |held| {
                    bytes = want.min(allowance.saturating_sub(held));
                    Some(held + bytes)
                });
        Some(PredicateCacheHold {
            budget: Arc::clone(self),
            bytes,
        })
    }

    /// Map a configured byte value to a budget: `0` is measure-only
    /// ([`measured`](Self::measured)), anything positive is bounded
    /// ([`with_limit`](Self::with_limit)). Both config sources (`ConnectOptions`
    /// and `config.yaml`) route through here, so "0 means measure-only" is
    /// defined in exactly one place.
    pub fn from_budget_bytes(bytes: u64) -> Arc<Self> {
        if bytes > 0 {
            Self::with_limit(bytes)
        } else {
            Self::measured()
        }
    }

    /// Reserve `n` bytes, returning a guard that frees them on drop. Fails with
    /// [`OverBudget`] if the reservation would cross the ceiling; a measured
    /// budget always succeeds.
    pub(crate) fn try_reserve(self: &Arc<Self>, n: usize) -> Result<Reservation, OverBudget> {
        self.try_grow(n)?;

        Ok(Reservation {
            budget: Arc::clone(self),
            size: n,
        })
    }

    /// Charge `n` bytes held by background work, such as a merge, returning a
    /// guard that frees them on drop. Never refuses, waits or asks anyone to
    /// give memory back: the work runs as it would anyway, and the
    /// foreground sees the bytes in [`Self::used`]. Shares are measured
    /// beside them ([`Self::fits_share`]), so caches keep their room while
    /// the work runs.
    pub(crate) fn charge(self: &Arc<Self>, n: usize) -> Charge {
        self.grow_charged(n);
        Charge {
            budget: Some(Arc::clone(self)),
            size: n,
        }
    }

    /// Charge `n` bytes to the counter. If that would cross the ceiling, ask
    /// every [`Reclaim`] holder to give its memory back and try once more,
    /// unless background charges alone leave no room for `n`: giving back
    /// can't help then. On refusal the counter is left unchanged. Backs
    /// [`Self::try_reserve`], [`Reservation::try_grow`], and the DataFusion
    /// pool adapter's `try_grow`.
    pub(crate) fn try_grow(&self, n: usize) -> Result<(), OverBudget> {
        self.grow_within_limit(n)
            .or_else(|over| {
                if !self.reclaim_can_make_room(n) {
                    return Err(over);
                }
                self.reclaim();
                self.grow_within_limit(n)
            })
            .inspect_err(|_| {
                self.denials.fetch_add(1, Ordering::Relaxed);
            })
    }

    /// [`Self::try_reserve`] for a [`Reclaim`] holder: it never asks the
    /// others to give memory back, so one holder can't take another's.
    pub(crate) fn try_reserve_without_reclaim(
        self: &Arc<Self>,
        n: usize,
    ) -> Result<Reservation, OverBudget> {
        self.reserve_within_limit(n).inspect_err(|_| {
            self.denials.fetch_add(1, Ordering::Relaxed);
        })
    }

    /// Reserve `n` bytes if they fit under the ceiling as things stand: no
    /// reclaim, and a refusal is not counted as a denial.
    fn reserve_within_limit(self: &Arc<Self>, n: usize) -> Result<Reservation, OverBudget> {
        self.grow_within_limit(n)?;
        Ok(Reservation {
            budget: Arc::clone(self),
            size: n,
        })
    }

    /// Reserve `n` bytes for a cold read (a download from object storage),
    /// waiting for room instead of failing while other cold reads on this
    /// connection hold memory.
    ///
    /// A query reads many cells from many files at once, and every query on
    /// the connection shares this budget, so a read can be refused while
    /// other reads still hold memory that will come back in milliseconds.
    /// Then it waits for one of them to let go and tries again: reads that
    /// don't fit at once run in turn instead of failing their query.
    ///
    /// ```text
    ///   query A ── cell, cell ─┐
    ///   query B ── cell, cell ─┼─► fits? ─► reserve
    ///   query A ── cell ───────┘     │
    ///                                └─ no: wait for a cold read to let go,
    ///                                   then try again (every waiting read)
    /// ```
    ///
    /// A read waits only while a cold read holds memory, which is sure to come
    /// back, and only while its coming back could make room. Otherwise it fails with [`OverBudget`]: `n` is more than the
    /// ceiling minus the memory held outside cold reads, which no cold read
    /// gives back. It also fails once it has waited [`COLD_READ_MAX_WAIT`]: a
    /// read that keeps losing the room to others gives up rather than waiting
    /// for ever. A refused read asks [`Reclaim`] holders to give memory back,
    /// outside the lock, when it is first refused and once more before it gives
    /// up, and counts one denial.
    ///
    /// No caller waits while it holds a [`ColdReadPermit`]; one that did would
    /// at worst wait out the cap. Any release on the connection wakes the
    /// waiting reads, not only a cold read's.
    pub(crate) async fn admit_cold_read(
        self: &Arc<Self>,
        n: usize,
    ) -> Result<ColdReadPermit, OverBudget> {
        self.admit_cold_read_within(n, COLD_READ_MAX_WAIT).await
    }

    /// [`Self::admit_cold_read`] with the wait capped at `max_wait`.
    async fn admit_cold_read_within(
        self: &Arc<Self>,
        n: usize,
        max_wait: Duration,
    ) -> Result<ColdReadPermit, OverBudget> {
        let deadline = Instant::now() + max_wait;
        // Counted for the whole call, before the first try, so a release
        // between a refusal and the wait still wakes this read.
        let _waiting = ColdReadWaiting::new(&self.cold_read_waiters);
        let mut refused = false;
        loop {
            // Listen before trying, for the same reason.
            let mut released = pin!(self.released.notified());
            released.as_mut().enable();
            let wait = {
                let mut held = self.lock_cold_read_bytes();
                if let Ok(reservation) = self.reserve_within_limit(n) {
                    return Ok(self.hold(&mut held, reservation));
                }
                refused && self.may_wait(*held, n)
            };
            if wait && timeout_at(deadline, released).await.is_ok() {
                continue;
            }
            // First refusal, waiting can't make room, or the wait ran out:
            // ask the reclaim holders to give memory back (outside the lock)
            // and try again, unless background charges leave no room anyway.
            if self.reclaim_can_make_room(n) {
                self.reclaim();
            }
            let mut held = self.lock_cold_read_bytes();
            let over = match self.reserve_within_limit(n) {
                Ok(reservation) => return Ok(self.hold(&mut held, reservation)),
                Err(over) => over,
            };
            if !refused {
                refused = true;
                self.denials.fetch_add(1, Ordering::Relaxed);
                if self.may_wait(*held, n) {
                    continue;
                }
            }
            return Err(over);
        }
    }

    /// Whether a refused read of `n` may wait: a cold read holds memory that
    /// will come back, and its coming back could make room.
    fn may_wait(&self, held: usize, n: usize) -> bool {
        held > 0
            && self.limit.is_none_or(|limit| {
                let outside = self.used().saturating_sub(held);
                n <= limit.saturating_sub(outside)
            })
    }

    /// Count `reservation` as a held cold read.
    fn hold(&self, held: &mut usize, reservation: Reservation) -> ColdReadPermit {
        *held += reservation.size;
        ColdReadPermit {
            reservation: Some(reservation),
            background: 0,
        }
    }

    fn lock_cold_read_bytes(&self) -> MutexGuard<'_, usize> {
        self.cold_read_bytes
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }

    /// Ask `holder` to give its memory back whenever a reservation doesn't
    /// fit, for as long as it lives.
    pub(crate) fn register_reclaim(&self, holder: Weak<dyn Reclaim>) {
        let mut reclaimers = self
            .reclaimers
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        reclaimers.retain(|r| r.strong_count() > 0);
        reclaimers.push(holder);
    }

    /// Whether asking the [`Reclaim`] holders to give memory back could make
    /// room for `n`: not while background charges, which are never given
    /// back, leave less than `n` under the ceiling.
    fn reclaim_can_make_room(&self, n: usize) -> bool {
        self.limit
            .is_none_or(|limit| self.charged().saturating_add(n) <= limit)
    }

    /// Ask every live holder to give its memory back. Called outside the
    /// registry's lock, since giving memory back drops reservations.
    fn reclaim(&self) {
        let holders: Vec<Arc<dyn Reclaim>> = self
            .reclaimers
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .iter()
            .filter_map(Weak::upgrade)
            .collect();
        for holder in holders {
            holder.reclaim();
        }
    }

    /// Charge `n` bytes if that stays under the ceiling; a measured budget
    /// always does. On refusal the counter is left unchanged.
    fn grow_within_limit(&self, n: usize) -> Result<(), OverBudget> {
        match self.limit {
            // Unbounded
            None => {
                let prev = self.used.fetch_add(n, Ordering::Relaxed);
                self.record_peak(prev.saturating_add(n));
                Ok(())
            }

            Some(limit) => self
                .used
                .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |used| {
                    used.checked_add(n).filter(|next| *next <= limit)
                })
                .map(|prev| self.record_peak(prev.saturating_add(n)))
                .map_err(|used| OverBudget {
                    requested: n,
                    used,
                    limit,
                    merges: self.merges_running.load(Ordering::Relaxed),
                    charged: self.charged(),
                }),
        }
    }

    /// Charge `n` bytes unconditionally, for a caller that has already committed
    /// the allocation and cannot fail — the query engine's infallible `grow`.
    pub(crate) fn grow_unchecked(&self, n: usize) {
        let prev = self.used.fetch_add(n, Ordering::Relaxed);
        self.record_peak(prev.saturating_add(n));
    }

    /// Run one change to `charged` under the lock [`Self::merge_room`] takes.
    fn change_charge(&self, change: impl FnOnce()) {
        let _changing = self
            .charge_change
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        change();
    }

    /// [`Self::grow_unchecked`] for background work, counted in `charged`
    /// too. `used` grows first, so a share measured between the two sees
    /// less room, never more.
    fn grow_charged(&self, n: usize) {
        // The connection first, so a merge's own count never runs ahead of it.
        if let Some(parent) = &self.parent {
            parent.grow_charged(n);
        }
        self.change_charge(|| {
            self.grow_unchecked(n);
            self.charged.fetch_add(n, Ordering::Relaxed);
        });
    }

    /// Give back `n` bytes of background work, waking waiting cold reads
    /// only when `wake`: a merge's buffers move down and up as it runs, and
    /// only its end ([`Charge`]'s drop) frees room worth waking them
    /// for. `charged` shrinks first, for the same reason as in
    /// [`Self::grow_charged`], and a merge's own count before the
    /// connection's.
    fn release_charged(&self, n: usize, wake: bool) {
        self.change_charge(|| {
            self.charged.fetch_sub(n, Ordering::Relaxed);
            match wake {
                true => self.release(n),
                false => {
                    self.used.fetch_sub(n, Ordering::Relaxed);
                }
            }
        });
        if let Some(parent) = &self.parent {
            parent.release_charged(n, wake);
        }
    }

    /// Raise the recorded peak to `used_now` if it's a new maximum.
    fn record_peak(&self, used_now: usize) {
        self.peak_used.fetch_max(used_now, Ordering::Relaxed);
    }

    /// Return `n` bytes to the budget.
    ///
    /// Never underflows: a [`Reservation`] or [`Charge`] only releases the exact
    /// bytes it added (its `size` grows only by what it adds to `used`), so
    /// `used` is always at least `n` when this runs.
    pub(crate) fn release(&self, n: usize) {
        self.used.fetch_sub(n, Ordering::Relaxed);
        // Room came back, whoever held it: let waiting cold reads try again.
        if self.cold_read_waiters.load(Ordering::Acquire) > 0 {
            self.released.notify_waiters();
        }
    }

    /// Reserve `n` bytes for something held only to save work later, read
    /// ahead of its use, or `None` if that takes the foreground past `percent`
    /// of the room background charges leave ([`Self::fits_share`]). Checked
    /// before and after reserving, so holders racing for the last of the
    /// share can't all get through. Never asks the others to give memory back.
    pub(crate) fn try_reserve_within_share(
        self: &Arc<Self>,
        n: usize,
        percent: usize,
    ) -> Option<Reservation> {
        if !self.fits_share(n, percent) {
            return None;
        }
        let reservation = self.try_reserve_without_reclaim(n).ok()?;
        self.fits_share(0, percent).then_some(reservation)
    }

    /// Reserve `n` bytes for a background download (a cache fill), or `None` if it does not fit.
    ///
    /// - All downloads together hold at most `percent` of the room background charges leave.
    /// - A download never takes the foreground past `100 - percent` of that room, so queries
    ///   keep theirs.
    /// - It is held as a cold read, so a cold read refused for room waits for it instead of
    ///   failing.
    ///
    /// Never waits and never asks anyone to give memory back.
    pub(crate) fn try_admit_background(
        self: &Arc<Self>,
        n: usize,
        percent: usize,
    ) -> Option<ColdReadPermit> {
        // Claim the share first, so two downloads racing for the last of it can't both get in.
        self.background_bytes
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |held| {
                let next = held.checked_add(n)?;
                self.within(next, self.charged(), percent).then_some(next)
            })
            .ok()?;
        let mut held = self.lock_cold_read_bytes();
        let Some(reservation) = self.try_reserve_within_share(n, 100usize.saturating_sub(percent))
        else {
            self.background_bytes.fetch_sub(n, Ordering::Relaxed);
            return None;
        };
        let mut permit = self.hold(&mut held, reservation);
        permit.background = n;
        Some(permit)
    }

    /// Whether [`Self::try_admit_background`] would admit `n` bytes right now. Always true for a
    /// measure-only budget.
    pub(crate) fn fits_background(&self, n: usize, percent: usize) -> bool {
        let downloads = self.background_bytes.load(Ordering::Relaxed);
        self.within(downloads.saturating_add(n), self.charged(), percent)
            && self.fits_share(n, 100usize.saturating_sub(percent))
    }

    /// Whether `n` bytes fit in a download share of `percent` at all, with nothing else held, a
    /// merge included: a download that waits for a merge still runs once it ends. Always true for
    /// a measure-only budget.
    pub(crate) fn share_holds(&self, n: usize, percent: usize) -> bool {
        self.limit
            .is_none_or(|limit| n.saturating_mul(100) <= limit.saturating_mul(percent))
    }

    /// Whether `n` more bytes keep the foreground within `percent` of the room background charges
    /// leave, so a merge does not switch caches off. True for a measure-only budget.
    pub(crate) fn fits_share(&self, n: usize, percent: usize) -> bool {
        // `charged` before `used`: a charge growing between the reads then shows less room, not
        // more. One given back between them can show up to what it gave back as room, briefly.
        let charged = self.charged();
        let foreground = self.used().saturating_sub(charged).saturating_add(n);
        self.within(foreground, charged, percent)
    }

    /// Whether `bytes` are at most `percent` of the room `charged` leaves under the limit. Always
    /// true for a measure-only budget.
    fn within(&self, bytes: usize, charged: usize, percent: usize) -> bool {
        self.limit.is_none_or(|limit| {
            bytes.saturating_mul(100) <= limit.saturating_sub(charged).saturating_mul(percent)
        })
    }

    /// Bytes background work holds now ([`Self::charge`]).
    pub(crate) fn charged(&self) -> usize {
        self.charged.load(Ordering::Relaxed)
    }

    /// Merges running against this budget: its live [`MergeChargeGroup`]s.
    #[cfg(test)]
    pub(crate) fn merges_running(&self) -> usize {
        self.merges_running.load(Ordering::Relaxed)
    }

    /// Note a merge started without room in this budget.
    #[cfg(test)]
    pub(crate) fn record_started_without_room(&self) {
        self.started_without_room.fetch_add(1, Ordering::Relaxed);
    }

    /// Merges started without room in this budget.
    #[cfg(test)]
    pub(crate) fn started_without_room(&self) -> usize {
        self.started_without_room.load(Ordering::Relaxed)
    }

    /// The limit less the [`foreground_floor`]: the part merges may be admitted
    /// into. `None` for a measure-only budget.
    #[cfg(test)]
    pub(crate) fn merge_share(&self) -> Option<usize> {
        self.limit.map(|limit| limit - foreground_floor(limit))
    }

    /// Bytes currently reserved.
    pub(crate) fn used(&self) -> usize {
        self.used.load(Ordering::Relaxed)
    }

    /// `percent` of the limit, in bytes: the most a holder kept to that share
    /// could reserve with nothing else held. `None` for a measure-only budget.
    pub(crate) fn share_of_limit(&self, percent: usize) -> Option<usize> {
        self.limit.map(|limit| limit.saturating_mul(percent) / 100)
    }

    /// Room for another merge: bytes under the ceiling beside what
    /// background work holds now ([`Self::charged`]), less what the merges
    /// charging this budget, of every table, have yet to charge of what each
    /// is expected to ([`MergeChargeGroup`]). `None` for a measure-only
    /// budget, which has room for any merge.
    ///
    /// Room ignores what caches and queries' working memory reserve: the
    /// budget keeps no count of what of it could be given back, so it cannot
    /// tell the two apart, and caches already reserve beside merge charges.
    /// No room is kept here for foreground work. Read under the lock that
    /// charge changes take, so a merge's charge moving between its own count
    /// and this one is never counted as room.
    pub(crate) fn merge_room(&self) -> Option<usize> {
        let limit = self.limit?;
        let _settled = self
            .charge_change
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let unspent: usize = self
            .merges
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .iter()
            .filter_map(Weak::upgrade)
            .map(|merge| {
                merge
                    .expected
                    .load(Ordering::Relaxed)
                    .saturating_sub(merge.charged())
            })
            .sum();
        Some(limit.saturating_sub(self.charged()).saturating_sub(unspent))
    }

    /// [`Self::merge_room`] less the [`foreground_floor`], so merges never take
    /// the room queries and ingest keep. `None` for a measure-only budget.
    pub(crate) fn merge_admission_room(&self) -> Option<usize> {
        let floor = foreground_floor(self.limit?);
        Some(self.merge_room()?.saturating_sub(floor))
    }

    /// Bytes still free under the ceiling, or `None` for a measure-only budget.
    pub(crate) fn remaining(&self) -> Option<usize> {
        self.limit.map(|limit| limit.saturating_sub(self.used()))
    }

    test_visible! {
        /// The largest [`used`](Self::used) ever reached. Only grows; never reset.
        /// Test-visible so integration tests can assert a query actually reserved
        /// against the budget: a peak above 0 means the budget was wired and exercised.
        fn peak(&self) -> usize {
            self.peak_used.load(Ordering::Relaxed)
        }
    }

    test_visible! {
        /// Bytes currently reserved. Test-visible companion to
        /// [`peak`](Self::peak): where peak proves the budget was
        /// exercised, `used_bytes` proves reservations were RELEASED —
        /// the property that separates operation-scoped holders from
        /// caches that pin bytes for their whole lifetime.
        fn used_bytes(&self) -> usize {
            self.used()
        }
    }

    test_visible! {
        /// The enforced ceiling, or `None` when measured.
        fn limit(&self) -> Option<usize> {
            self.limit
        }
    }

    test_visible! {
        /// Reservations refused so far. Test-visible so integration tests can
        /// assert the gate fired on an over-budget query.
        fn denials(&self) -> u64 {
            self.denials.load(Ordering::Relaxed)
        }
    }
}

impl fmt::Display for ConnectionMemoryBudget {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.limit {
            Some(limit) => write!(
                f,
                "connection-memory-budget(used: {} B, limit: {limit} B)",
                self.used()
            ),
            None => write!(
                f,
                "connection-memory-budget(used: {} B, measured)",
                self.used()
            ),
        }
    }
}

/// A guard for bytes held against a [`ConnectionMemoryBudget`]; the bytes are
/// returned to the budget when it is dropped.
#[derive(Debug)]
pub(crate) struct Reservation {
    budget: Arc<ConnectionMemoryBudget>,
    // memory in bytes, which is to be reserved
    size: usize,
}

impl Reservation {
    // Grow the reservation as a buffer accumulates. On failure the reservation
    // keeps its current size.
    pub(crate) fn try_grow(&mut self, extra: usize) -> Result<(), OverBudget> {
        self.budget.try_grow(extra)?;

        self.size += extra;

        Ok(())
    }

    /// [`Self::try_grow`] for a [`Reclaim`] holder: it never asks the others
    /// to give memory back, so one holder can't take another's (nor ask
    /// itself while it is changing what it holds).
    pub(crate) fn try_grow_without_reclaim(&mut self, extra: usize) -> Result<(), OverBudget> {
        self.budget.grow_within_limit(extra).inspect_err(|_| {
            self.budget.denials.fetch_add(1, Ordering::Relaxed);
        })?;
        self.size += extra;
        Ok(())
    }

    /// Give `by` bytes of the reservation back to the budget, at most what
    /// it holds.
    pub(crate) fn shrink(&mut self, by: usize) {
        let by = by.min(self.size);
        self.size -= by;
        self.budget.release(by);
    }

    /// Bytes currently held.
    pub(crate) fn size(&self) -> usize {
        self.size
    }
}

impl Drop for Reservation {
    fn drop(&mut self) {
        self.budget.release(self.size);
    }
}

/// Bytes a scan's Parquet predicate caches may hold, all its partitions
/// together, taken from the connection's allowance for them. Parquet keeps the
/// decoded columns of a row filter to save decoding them again, and no
/// reservation counts that memory, so the allowance keeps every scan's caches,
/// on every statement of the connection, within a share of the limit. Given
/// back when dropped, which is when the scan's plan drops: on completion,
/// error or cancellation.
#[derive(Debug)]
pub(crate) struct PredicateCacheHold {
    budget: Arc<ConnectionMemoryBudget>,
    bytes: usize,
}

impl PredicateCacheHold {
    /// The bytes held.
    pub(crate) fn bytes(&self) -> usize {
        self.bytes
    }
}

impl Drop for PredicateCacheHold {
    fn drop(&mut self) {
        self.budget
            .predicate_cache_bytes
            .fetch_sub(self.bytes, Ordering::Relaxed);
    }
}

/// Bytes some work holds, charged to a budget when it has one: a merge
/// charges its buffers, the same code outside a merge charges nothing.
/// Never refused (see [`ConnectionMemoryBudget::charge`]); the bytes are
/// given back on drop.
#[derive(Debug, Default)]
pub(crate) struct Charge {
    budget: Option<Arc<ConnectionMemoryBudget>>,
    // Bytes held, counted in the budget's `used` and `charged`; 0 without a budget.
    size: usize,
}

impl Charge {
    /// Charged to `budget`, from 0 bytes, or uncharged without one.
    pub(crate) fn on(budget: Option<&Arc<ConnectionMemoryBudget>>) -> Self {
        Self::of(budget, || 0)
    }

    /// Charged to `budget` for the bytes `size` returns, called only with a budget, so work
    /// outside a merge does not pay to measure them.
    pub(crate) fn of(
        budget: Option<&Arc<ConnectionMemoryBudget>>,
        size: impl FnOnce() -> usize,
    ) -> Self {
        budget.map_or_else(Self::default, |budget| budget.charge(size()))
    }

    /// Hold exactly `n` bytes, growing without a check or shrinking.
    pub(crate) fn to(&mut self, n: usize) {
        let Some(budget) = &self.budget else {
            return;
        };
        if n > self.size {
            budget.grow_charged(n - self.size);
        } else if n < self.size {
            budget.release_charged(self.size - n, false);
        }
        self.size = n;
    }

    /// Hold the bytes `size` returns, called only when charged, so work
    /// outside a merge does not pay to measure them.
    pub(crate) fn set_with(&mut self, size: impl FnOnce() -> usize) {
        if self.budget.is_some() {
            self.to(size());
        }
    }

    /// Hold at least `n` bytes: a high-water, raised only when it covers
    /// less, so it moves with a buffer's growth rather than with each use.
    pub(crate) fn at_least(&mut self, n: usize) {
        if self.size < n {
            self.to(n);
        }
    }

    /// Bytes held; 0 when uncharged.
    #[cfg(test)]
    pub(crate) fn size(&self) -> usize {
        self.size
    }
}

impl Drop for Charge {
    fn drop(&mut self) {
        if let Some(budget) = &self.budget {
            budget.release_charged(self.size, true);
        }
    }
}

/// One merge's charges, counted on their own as well as in the connection
/// budget: the merge charges [`Self::budget`], and each charge lands in the
/// connection budget it was made from too. Counted in the connection's
/// running merges while it lives.
#[derive(Debug)]
pub(crate) struct MergeChargeGroup {
    budget: Arc<ConnectionMemoryBudget>,
}

impl MergeChargeGroup {
    /// A group for one merge charging `connection`, expected to charge
    /// `expected` at its peak: until it has, the connection's
    /// [`ConnectionMemoryBudget::merge_room`] leaves the rest out.
    pub(crate) fn new(connection: &Arc<ConnectionMemoryBudget>, expected: usize) -> Self {
        let budget = ConnectionMemoryBudget::new(None, Some(Arc::clone(connection)));
        budget.expected.store(expected, Ordering::Relaxed);
        let mut merges = connection
            .merges
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        merges.retain(|merge| merge.strong_count() > 0);
        merges.push(Arc::downgrade(&budget));
        drop(merges);
        connection.merges_running.fetch_add(1, Ordering::Relaxed);
        Self { budget }
    }

    /// The budget the merge charges.
    pub(crate) fn budget(&self) -> &Arc<ConnectionMemoryBudget> {
        &self.budget
    }
}

impl Drop for MergeChargeGroup {
    /// The merge has run, so it is expected to charge nothing more, though
    /// its budget may outlive it, and it no longer counts as running.
    fn drop(&mut self) {
        self.budget.expected.store(0, Ordering::Relaxed);
        if let Some(connection) = &self.budget.parent {
            connection.merges_running.fetch_sub(1, Ordering::Relaxed);
        }
    }
}

/// A reservation was refused because it would exceed the connection's budget.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct OverBudget {
    // Bytes the caller asked for.
    pub requested: usize,
    // Bytes already reserved when the request was made.
    pub used: usize,
    // The enforced ceiling.
    pub limit: usize,
    // Merges running against the budget then.
    pub merges: usize,
    // Bytes of `used` those merges held.
    pub charged: usize,
}

impl fmt::Display for OverBudget {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "over connection memory budget: requested {} with {} in use of a {} limit",
            fmt_bytes(self.requested as u64),
            fmt_bytes(self.used as u64),
            fmt_bytes(self.limit as u64)
        )?;
        if self.charged > 0 {
            write!(f, ", {} of it held by ", fmt_bytes(self.charged as u64))?;
            // Charges outlive their group, so they may name no running merge.
            match self.merges {
                0 => f.write_str("merges")?,
                1 => f.write_str("1 running merge")?,
                merges => write!(f, "{merges} running merges")?,
            }
        }
        // No wait helps a request past the limit. Waiting on merges helps only
        // one that fits beside what is left once they end.
        let left_after_merges = self.used.saturating_sub(self.charged);
        let advice = if self.requested > self.limit {
            "raise the connection memory budget"
        } else if self.charged > 0 && self.requested <= self.limit.saturating_sub(left_after_merges)
        {
            "retry once they finish, or raise the connection memory budget"
        } else {
            "retry when less is running, or raise the connection memory budget"
        };
        write!(f, "; {advice}")
    }
}

impl Error for OverBudget {}

/// Counts one cold read waiting for room for as long as it lives, including
/// when the read's query is cancelled mid-wait.
struct ColdReadWaiting<'a>(&'a AtomicUsize);

impl<'a> ColdReadWaiting<'a> {
    fn new(waiters: &'a AtomicUsize) -> Self {
        waiters.fetch_add(1, Ordering::AcqRel);
        Self(waiters)
    }
}

impl Drop for ColdReadWaiting<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

/// The bytes reserved for one cold read; they come back when it is dropped,
/// and every read waiting for room tries again.
#[derive(Debug)]
pub(crate) struct ColdReadPermit {
    // Always `Some` until dropped; taken in `drop` to release it under the lock.
    reservation: Option<Reservation>,
    // How many of those bytes belong to a background download.
    background: usize,
}

impl Drop for ColdReadPermit {
    fn drop(&mut self) {
        let Some(reservation) = self.reservation.take() else {
            return;
        };
        let budget = Arc::clone(&reservation.budget);
        {
            let mut held = budget.lock_cold_read_bytes();
            *held -= reservation.size;
            budget
                .background_bytes
                .fetch_sub(self.background, Ordering::Relaxed);
            // Released under the lock, so a refused read never sees the count
            // without the bytes.
            drop(reservation);
        }
        // Releasing the reservation woke every waiting read: reads differ in
        // size, so the one a single wake picks may still not fit while a
        // smaller one would.
    }
}

#[cfg(test)]
mod tests {
    use std::{
        panic::{AssertUnwindSafe, catch_unwind},
        sync::Arc,
        thread,
    };

    use futures::FutureExt;
    use tokio::time::timeout;

    use super::*;

    const KB: u64 = 1024;

    #[test]
    fn measured_tracks_but_never_denies() {
        let budget = ConnectionMemoryBudget::measured();
        assert_eq!(budget.limit(), None);

        let huge = usize::MAX / 2;
        let r1 = budget.try_reserve(huge).expect("measured never denies");
        let r2 = budget.try_reserve(huge).expect("measured never denies");
        assert_eq!(budget.used(), huge * 2);
        assert_eq!(budget.denials(), 0);

        drop((r1, r2));
        assert_eq!(budget.used(), 0);
    }

    #[test]
    fn peak_holds_the_largest_used() {
        let budget = ConnectionMemoryBudget::measured();
        let r1 = budget.try_reserve(1000).expect("ok");
        let r2 = budget.try_reserve(500).expect("ok");
        assert_eq!(budget.used(), 1500);
        assert_eq!(budget.peak(), 1500);

        // `used` falls back to 0, but the peak stays at the largest value seen.
        drop((r1, r2));
        assert_eq!(budget.used(), 0);
        assert_eq!(budget.peak(), 1500);

        // A smaller later reservation doesn't lower the peak.
        let r3 = budget.try_reserve(200).expect("ok");
        assert_eq!(budget.peak(), 1500);
        drop(r3);
    }

    #[test]
    fn with_limit_bakes_in_the_headroom_gate() {
        // 1000 configured -> gate at 900 (9/10).
        let budget = ConnectionMemoryBudget::with_limit(1000);
        assert_eq!(budget.limit(), Some(900));
    }

    #[test]
    fn from_budget_bytes_maps_zero_to_measured_and_positive_to_bounded() {
        // The config / ConnectOptions convention: 0 means measure-only.
        assert_eq!(ConnectionMemoryBudget::from_budget_bytes(0).limit(), None);
        // Positive -> bounded, with the same 90% gate as with_limit.
        assert_eq!(
            ConnectionMemoryBudget::from_budget_bytes(1000).limit(),
            Some(900)
        );
    }

    #[test]
    fn bounded_allows_up_to_the_gate_and_denies_past_it() {
        let budget = ConnectionMemoryBudget::with_limit(1000); // gate = 900
        let held = budget.try_reserve(900).expect("exactly at the gate fits");
        assert_eq!(budget.used(), 900);
        // A bounded reservation records the peak too.
        assert_eq!(budget.peak(), 900);

        let err = budget
            .try_reserve(1)
            .expect_err("one byte over the gate is denied");
        assert_eq!(
            err,
            OverBudget {
                requested: 1,
                used: 900,
                limit: 900,
                merges: 0,
                charged: 0,
            }
        );
        assert_eq!(budget.denials(), 1);
        // A denied reservation must not have changed the counter or the peak.
        assert_eq!(budget.used(), 900);
        assert_eq!(budget.peak(), 900);

        drop(held);
        assert_eq!(budget.used(), 0);
        // Space is free again after the drop.
        budget.try_reserve(900).expect("budget freed on drop");
    }

    #[test]
    fn reservation_drop_frees_exactly_what_it_held() {
        let budget = ConnectionMemoryBudget::with_limit(10 * KB); // gate = 9216
        {
            let _a = budget.try_reserve(4000).expect("fits");
            let _b = budget.try_reserve(4000).expect("fits");
            assert_eq!(budget.used(), 8000);
        }
        assert_eq!(budget.used(), 0);
    }

    #[test]
    fn reservation_grows_in_place_and_denies_when_full() {
        let budget = ConnectionMemoryBudget::with_limit(1000); // gate = 900
        let mut r = budget.try_reserve(500).expect("fits");
        r.try_grow(400).expect("500 + 400 = 900 fits");
        assert_eq!(r.size(), 900);
        assert_eq!(budget.used(), 900);

        r.try_grow(1).expect_err("over the gate");
        // Failed grow leaves the reservation untouched.
        assert_eq!(r.size(), 900);
        assert_eq!(budget.used(), 900);
    }

    #[test]
    fn grow_unchecked_ignores_the_gate() {
        let budget = ConnectionMemoryBudget::with_limit(1000); // gate = 900
        budget.grow_unchecked(5000); // well over the gate, but unconditional
        assert_eq!(budget.used(), 5000);
        assert_eq!(budget.peak(), 5000); // grow_unchecked records the peak too
        assert_eq!(budget.denials(), 0); // not a refusal path
        budget.release(5000);
        assert_eq!(budget.used(), 0);
    }

    #[test]
    fn a_charge_is_never_refused_and_refuses_the_foreground_until_dropped() {
        let budget = ConnectionMemoryBudget::with_limit(1000); // gate = 900
        let mut held = budget.charge(2000);
        assert_eq!(
            (budget.used(), budget.peak(), budget.denials()),
            (2000, 2000, 0)
        );
        budget.try_reserve(1).expect_err("a charge holds the room");
        held.to(3000);
        held.to(100);
        assert_eq!(
            (held.size(), budget.used(), budget.peak()),
            (100, 100, 3000)
        );
        let _foreground = budget.try_reserve(800).expect("800 + 100 = 900 fits");
        drop(held);
        assert_eq!(budget.used(), 800);
    }

    #[test]
    fn a_charge_without_a_budget_holds_and_measures_nothing_and_one_with_follows_its_buffer() {
        let mut none = Charge::default();
        none.to(1 << 20);
        none.at_least(1 << 21);
        none.set_with(|| unreachable!("an uncharged size is never measured"));
        assert_eq!(none.size(), 0);
        let budget = ConnectionMemoryBudget::measured();
        let mut held = Charge::on(Some(&budget));
        held.to(300);
        assert_eq!(budget.charged(), 300, "a charge grows as background work");
        held.at_least(200);
        assert_eq!(
            (held.size(), budget.used()),
            (300, 300),
            "a high-water never lowers"
        );
        held.at_least(500);
        held.to(100);
        assert_eq!((held.size(), budget.used(), budget.peak()), (100, 100, 500));
        held.set_with(|| 150);
        assert_eq!(held.size(), 150);
        drop(held);
        assert_eq!(budget.used(), 0);
    }

    /// What a merge charges in the charge group test.
    const MERGE_BYTES: usize = 3000;
    /// What something else holds charged beside it.
    const BESIDE_BYTES: usize = 500;

    #[test]
    fn a_merge_charge_group_counts_its_own_charges_and_its_merge_while_it_lives() {
        let budget = ConnectionMemoryBudget::measured();
        let group = MergeChargeGroup::new(&budget, 0);
        let other = MergeChargeGroup::new(&budget, 0);
        assert_eq!(budget.merges_running(), 2);
        drop(other);
        assert_eq!(budget.merges_running(), 1, "a group's merge ends with it");
        let beside = budget.charge(BESIDE_BYTES);
        let mut held = Charge::on(Some(group.budget()));
        held.to(MERGE_BYTES);
        let rows = group.budget().charge(MERGE_BYTES);
        assert_eq!(
            (group.budget().charged(), budget.charged(), budget.used()),
            (
                2 * MERGE_BYTES,
                2 * MERGE_BYTES + BESIDE_BYTES,
                2 * MERGE_BYTES + BESIDE_BYTES
            ),
            "the connection holds the merge's charges and the rest"
        );
        held.to(MERGE_BYTES / 2);
        drop(rows);
        assert_eq!(
            (group.budget().charged(), budget.charged()),
            (MERGE_BYTES / 2, MERGE_BYTES / 2 + BESIDE_BYTES),
            "shrinks and drops move both"
        );
        drop(held);
        drop(group);
        assert_eq!(
            (budget.merges_running(), budget.charged()),
            (0, BESIDE_BYTES)
        );
        drop(beside);
        assert_eq!(budget.used(), 0);
    }

    /// How long a thread blocked on the charge lock is given to show it is not.
    const LOCK_WAIT: Duration = Duration::from_millis(100);

    /// A merge's charge and a room read take one lock, so a read never sees a
    /// charge land between its reads of the connection and of the merges.
    #[test]
    fn charges_and_room_reads_wait_out_the_charge_lock() {
        let budget = ConnectionMemoryBudget::with_room();
        let group = MergeChargeGroup::new(&budget, MERGE_BYTES);
        let held = budget.charge_change.lock().expect("lock");
        let charging = thread::spawn({
            let merge = Arc::clone(group.budget());
            move || merge.charge(MERGE_BYTES)
        });
        let reading = thread::spawn({
            let budget = Arc::clone(&budget);
            move || budget.merge_room()
        });
        thread::sleep(LOCK_WAIT);
        let (charged_while_held, read_while_held) = (budget.charged(), reading.is_finished());
        // Let go before asserting: a failed assert would otherwise drop the
        // charge while the lock its release needs is still held here.
        drop(held);
        let charge = charging.join().expect("charges");
        let room = reading.join().expect("reads");
        assert_eq!(charged_while_held, 0, "a charge waits for the lock");
        assert!(!read_while_held, "a room read waits for the lock");
        assert_eq!(budget.charged(), MERGE_BYTES);
        assert!(room.is_some());
        drop(charge);
    }

    #[test]
    fn a_charge_is_given_back_when_its_holder_panics() {
        let budget = ConnectionMemoryBudget::measured();
        let held = catch_unwind(AssertUnwindSafe(|| {
            let _held = budget.charge(4096);
            panic!("the work failed");
        }));
        assert!(held.is_err());
        assert_eq!((budget.used(), budget.peak()), (0, 4096));
    }

    /// A share is measured against the room a background charge leaves, so a
    /// merge running does not switch the caches off; the ceiling still counts
    /// the merge.
    #[test]
    fn a_charge_leaves_the_shares_the_room_beside_it() {
        let budget = ConnectionMemoryBudget::with_limit(1000); // gate = 900
        let _merge = budget.charge(600); // leaves 300 beside it
        assert!(budget.fits_share(50, 25), "a quarter of the 300 left is 75");
        assert!(
            !budget.fits_share(100, 25),
            "past a quarter of the room left"
        );
        let _cache = budget
            .try_reserve_within_share(50, 25)
            .expect("a cache keeps its share during a merge");
        assert!(budget.fits_background(50, 50), "and so does a cache fill");
        assert_eq!(budget.used(), 650);
        budget
            .try_reserve(251)
            .expect_err("the ceiling counts the merge");
    }

    /// A charge that shrinks as its buffers move wakes no waiting cold read:
    /// only its end, when the work gives its memory back, does.
    #[test]
    fn a_charge_shrinking_wakes_no_waiting_read_and_its_end_does() {
        let budget = ConnectionMemoryBudget::with_limit(1000);
        let _waiting = ColdReadWaiting::new(&budget.cold_read_waiters);
        let mut merge = budget.charge(800);
        let mut woken = Box::pin(budget.released.notified());
        woken.as_mut().enable();
        merge.to(10);
        assert!(
            woken.as_mut().now_or_never().is_none(),
            "a shrink wakes nobody"
        );
        assert_eq!((budget.used(), budget.charged()), (10, 10));
        drop(merge);
        assert!(woken.now_or_never().is_some(), "the charge's end does");
        assert_eq!((budget.used(), budget.charged()), (0, 0));
    }

    #[test]
    fn display_shows_mode_and_usage() {
        let bounded = ConnectionMemoryBudget::with_limit(1000); // gate = 900
        let _held = bounded.try_reserve(100).expect("fits");
        assert_eq!(
            format!("{bounded}"),
            "connection-memory-budget(used: 100 B, limit: 900 B)"
        );

        let measured = ConnectionMemoryBudget::measured();
        assert_eq!(
            format!("{measured}"),
            "connection-memory-budget(used: 0 B, measured)"
        );
    }

    /// The point of the atomics: many threads racing on a bounded budget must
    /// never collectively exceed the ceiling. Gate is 900 and each thread holds
    /// 100, so exactly nine win and the rest are refused — deterministically,
    /// because each winner's 100 is committed atomically before the next checks.
    #[test]
    fn concurrent_reservations_never_overcommit() {
        let budget = ConnectionMemoryBudget::with_limit(1000); // gate = 900
        let threads = 32;
        let chunk = 100;

        let handles: Vec<_> = (0..threads)
            .map(|_| {
                let budget = Arc::clone(&budget);
                thread::spawn(move || budget.try_reserve(chunk).ok())
            })
            .collect();

        // Hold every winning reservation until all threads finish, so peak
        // `used` is the sum of all successes at once.
        let held: Vec<_> = handles
            .into_iter()
            .filter_map(|h| h.join().expect("thread panicked"))
            .collect();

        assert_eq!(held.len(), 9, "exactly nine 100-byte holds fit under 900");
        assert_eq!(budget.used(), 900);
        assert_eq!(budget.denials() as usize, threads - 9);

        drop(held);
        assert_eq!(budget.used(), 0);
    }

    #[test]
    fn predicate_cache_holds_share_one_allowance() {
        // A measure-only budget and a bounded one whose allowance is 1,000 bytes.
        //  - measure-only: no hold, so Parquet's own cap stands.
        //  - holds from many threads at once never take more than the allowance together,
        //    and the one asking for more than is left gets the rest.
        //  - dropping the holds gives every byte back, so the next hold gets the whole allowance.
        //  - holding nothing takes nothing and gives nothing back.
        // This test pins the allowance a connection's scans share.
        const ALLOWANCE: usize = 1_000;
        const THREADS: usize = 32;
        const WANT: usize = 300;
        assert!(
            ConnectionMemoryBudget::measured()
                .hold_predicate_cache(WANT)
                .is_none()
        );
        // The enforced limit is nine tenths of the configured one.
        let configured = (ALLOWANCE * PREDICATE_CACHE_DIVISOR * 10 / 9) as u64 + 1;
        let budget = ConnectionMemoryBudget::with_limit(configured);
        let handles: Vec<_> = (0..THREADS)
            .map(|_| {
                let budget = Arc::clone(&budget);
                thread::spawn(move || budget.hold_predicate_cache(WANT).expect("bounded"))
            })
            .collect();
        let held: Vec<_> = handles
            .into_iter()
            .map(|h| h.join().expect("thread panicked"))
            .collect();
        let mut sizes: Vec<usize> = held.iter().map(PredicateCacheHold::bytes).collect();
        sizes.sort_unstable();
        let nonzero: Vec<usize> = sizes.into_iter().filter(|&bytes| bytes > 0).collect();
        assert_eq!(nonzero, [ALLOWANCE % WANT, WANT, WANT, WANT]);
        drop(held);
        let whole = budget.hold_predicate_cache(ALLOWANCE * 2).expect("bounded");
        assert_eq!(whole.bytes(), ALLOWANCE);
        drop(budget.hold_predicate_cache(0).expect("bounded"));
        assert_eq!(budget.hold_predicate_cache(1).expect("bounded").bytes(), 0);
    }

    /// Reserve-and-release churn from many threads must balance back to zero —
    /// no leaked bytes, no `release` underflow.
    #[test]
    fn concurrent_churn_balances_back_to_zero() {
        let budget = ConnectionMemoryBudget::with_limit(10_000); // gate = 9000
        let handles: Vec<_> = (0..16)
            .map(|_| {
                let budget = Arc::clone(&budget);
                thread::spawn(move || {
                    for _ in 0..1000 {
                        // Reserve then immediately drop -> release.
                        drop(budget.try_reserve(500));
                    }
                })
            })
            .collect();
        for h in handles {
            h.join().expect("thread panicked");
        }
        assert_eq!(
            budget.used(),
            0,
            "every reservation released; nothing leaked"
        );
    }

    // -- Giving memory back --------------------------------------------------

    /// The configured budget; the gate is 9/10 of it.
    const RECLAIM_BUDGET: u64 = 1000;
    /// What the gate lets through.
    const RECLAIM_GATE: usize = 900;
    /// What the holder keeps.
    const HELD: usize = 600;

    /// A holder of memory it gives back on request, counting the requests.
    pub(super) struct Holder {
        reservation: Mutex<Option<Reservation>>,
        asked: AtomicUsize,
    }

    impl Holder {
        /// A holder keeping `bytes` of `budget`, registered with it.
        pub(super) fn holding(budget: &Arc<ConnectionMemoryBudget>, bytes: usize) -> Arc<Self> {
            let holder = Arc::new(Self {
                reservation: Mutex::new(Some(budget.try_reserve(bytes).expect("fits"))),
                asked: AtomicUsize::new(0),
            });
            let weak: Weak<Holder> = Arc::downgrade(&holder);
            budget.register_reclaim(weak);
            holder
        }

        pub(super) fn asked(&self) -> usize {
            self.asked.load(Ordering::Relaxed)
        }
    }

    impl Reclaim for Holder {
        fn reclaim(&self) {
            self.asked.fetch_add(1, Ordering::Relaxed);
            self.reservation
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .take();
        }
    }

    #[test]
    fn a_reservation_that_does_not_fit_takes_back_what_a_holder_keeps() {
        // The holder keeps 600 of 900; a 500 reservation fits only once it
        // gives them back.
        let budget = ConnectionMemoryBudget::with_limit(RECLAIM_BUDGET);
        let holder = Holder::holding(&budget, HELD);
        let wanted = RECLAIM_GATE - HELD + 1;
        let reservation = budget.try_reserve(wanted).expect("fits after giving back");
        assert_eq!(holder.asked(), 1);
        assert_eq!(budget.used(), wanted);
        assert_eq!(
            budget.denials(),
            0,
            "a reservation that fit is not a denial"
        );
        drop(reservation);
        assert_eq!(budget.used(), 0);
    }

    #[test]
    fn a_reservation_that_fits_asks_nobody() {
        let budget = ConnectionMemoryBudget::with_limit(RECLAIM_BUDGET);
        let holder = Holder::holding(&budget, HELD);
        let _fits = budget.try_reserve(RECLAIM_GATE - HELD).expect("fits");
        assert_eq!(holder.asked(), 0);
        assert_eq!(budget.used(), RECLAIM_GATE);
    }

    /// Configured bytes of the refusal test's budget.
    const REFUSAL_BUDGET_BYTES: u64 = 1000;
    /// What merges hold in the refusal test: most of its limit.
    const MERGES_HOLD_BYTES: usize = 600;
    /// A request within the limit but not beside what the merges hold.
    const BEHIND_MERGES_BYTES: usize = 400;
    /// What merges hold beside queries at the refusal test's end.
    const MERGES_BESIDE_BYTES: usize = 300;
    /// What queries hold beside those merges.
    const QUERIES_BESIDE_BYTES: usize = 500;
    /// A gibibyte, for sizes that read in GiB.
    const GIB: usize = 1 << 30;

    /// A refusal names the request, the use, the limit and what running
    /// merges hold, and says what would help.
    #[test]
    fn a_refusal_names_the_request_the_limit_and_the_merges() {
        let b = |bytes: usize| fmt_bytes(bytes as u64);
        let budget = ConnectionMemoryBudget::with_limit(REFUSAL_BUDGET_BYTES);
        let limit = budget.limit().expect("bounded");
        let past_limit = limit + 1;
        let alone = budget
            .try_reserve(past_limit)
            .expect_err("past the gate")
            .to_string();
        let use_of = |requested, used| {
            format!(
                "requested {} with {} in use of a {} limit",
                b(requested),
                b(used),
                b(limit)
            )
        };
        assert!(alone.contains(&use_of(past_limit, 0)), "{alone}");
        assert!(
            !alone.contains("merge") && alone.ends_with("; raise the connection memory budget"),
            "no retry helps a request past the limit: {alone}"
        );
        // Charges left after their merge's group ended are still named.
        let ungrouped = budget.charge(MERGES_HOLD_BYTES);
        let unnamed = budget
            .try_reserve(BEHIND_MERGES_BYTES)
            .expect_err("held")
            .to_string();
        let held = b(MERGES_HOLD_BYTES);
        assert!(
            unnamed.contains(&format!("{held} of it held by merges;")),
            "{unnamed}"
        );
        drop(ungrouped);
        let _running = MergeChargeGroup::new(&budget, 0);
        let merge = budget.charge(MERGES_HOLD_BYTES);
        let behind = budget
            .try_reserve(BEHIND_MERGES_BYTES)
            .expect_err("the merge holds most")
            .to_string();
        assert!(
            behind.contains(&use_of(BEHIND_MERGES_BYTES, MERGES_HOLD_BYTES)),
            "{behind}"
        );
        assert!(
            behind.contains(&format!("{held} of it held by 1 running merge;")),
            "{behind}"
        );
        assert!(
            behind.contains("retry once they finish, or raise"),
            "{behind}"
        );
        let _second = MergeChargeGroup::new(&budget, 0);
        let both = budget
            .try_reserve(BEHIND_MERGES_BYTES)
            .expect_err("still full")
            .to_string();
        assert!(both.contains("held by 2 running merges"), "{both}");
        drop(merge);
        // Waiting on the merges helps only what fits in the room queries leave.
        let _held = budget.charge(MERGES_BESIDE_BYTES);
        let _query = budget.try_reserve(QUERIES_BESIDE_BYTES).expect("fits");
        let left_by_queries = limit - QUERIES_BESIDE_BYTES;
        let fits_later = budget
            .try_reserve(left_by_queries)
            .expect_err("full now")
            .to_string();
        assert!(
            fits_later.contains("retry once they finish"),
            "{fits_later}"
        );
        let queries = budget
            .try_reserve(left_by_queries + 1)
            .expect_err("full now")
            .to_string();
        assert!(
            queries.ends_with(
                "held by 2 running merges; retry when less is running, or raise the \
                             connection memory budget"
            ),
            "{queries}"
        );
        // Sizes read at a glance.
        let large = OverBudget {
            requested: 3 * GIB / 2,
            used: 3 * GIB,
            limit: 4 * GIB,
            merges: 1,
            charged: 2 * GIB,
        };
        assert_eq!(
            large.to_string(),
            "over connection memory budget: requested 1.50 GiB with 3.00 GiB in use of a 4.00 \
             GiB limit, 2.00 GiB of it held by 1 running merge; retry once they finish, or raise \
             the connection memory budget"
        );
    }

    /// A reservation bigger than the whole gate can't fit whatever is given
    /// back, so it is refused without asking any holder to give memory back.
    #[test]
    fn a_reservation_too_big_for_the_gate_is_refused_and_asks_nobody() {
        let budget = ConnectionMemoryBudget::with_limit(RECLAIM_BUDGET);
        let holder = Holder::holding(&budget, HELD);
        let err = budget
            .try_reserve(RECLAIM_GATE + 1)
            .expect_err("bigger than the whole gate");
        assert_eq!(
            err,
            OverBudget {
                requested: RECLAIM_GATE + 1,
                used: HELD,
                limit: RECLAIM_GATE,
                merges: 0,
                charged: 0,
            }
        );
        assert_eq!(holder.asked(), 0, "giving back could not make room");
        assert_eq!(budget.denials(), 1, "counted once");
        assert_eq!(budget.used(), HELD, "the holder keeps what it holds");
    }

    /// Background charges are never given back, so when they alone leave no
    /// room a refused reservation asks no holder to give memory back: that
    /// would empty every cache and still be refused. While giving back can
    /// make room, it asks as before.
    #[test]
    fn a_reservation_behind_a_charge_asks_back_only_when_that_makes_room() {
        let budget = ConnectionMemoryBudget::with_limit(RECLAIM_BUDGET);
        let holder = Holder::holding(&budget, HELD);
        let merge = budget.charge(RECLAIM_GATE);
        budget
            .try_reserve(1)
            .expect_err("the merge holds the whole ceiling");
        assert_eq!(holder.asked(), 0, "giving back could not make room");
        assert_eq!(
            budget.used(),
            RECLAIM_GATE + HELD,
            "the holder keeps what it holds"
        );
        drop(merge);

        let _merge = budget.charge(RECLAIM_GATE - HELD);
        let _fits = budget
            .try_reserve(HELD)
            .expect("fits once the holder gives back");
        assert_eq!(holder.asked(), 1, "giving back made room, so it was asked");
    }

    /// A cold read behind a charge that fills the ceiling is refused without
    /// asking the holders to give memory back: emptying them could not make
    /// room.
    #[tokio::test]
    async fn a_cold_read_behind_a_charge_asks_back_only_when_that_makes_room() {
        let budget = ConnectionMemoryBudget::with_limit(RECLAIM_BUDGET);
        let holder = Holder::holding(&budget, HELD);
        let merge = budget.charge(RECLAIM_GATE);
        budget
            .admit_cold_read(1)
            .await
            .expect_err("the merge holds the whole ceiling");
        assert_eq!(holder.asked(), 0, "giving back could not make room");
        drop(merge);

        let _merge = budget.charge(RECLAIM_GATE - HELD);
        let _fits = budget
            .admit_cold_read(HELD)
            .await
            .expect("fits once the holder gives back");
        assert_eq!(holder.asked(), 1, "giving back made room, so it was asked");
    }

    #[test]
    fn growing_a_reservation_takes_back_too() {
        let budget = ConnectionMemoryBudget::with_limit(RECLAIM_BUDGET);
        let holder = Holder::holding(&budget, HELD);
        let mut reservation = budget.try_reserve(0).expect("empty");
        reservation
            .try_grow(RECLAIM_GATE - HELD + 1)
            .expect("fits after giving back");
        assert_eq!(holder.asked(), 1);
    }

    #[test]
    fn every_holder_gives_back() {
        let budget = ConnectionMemoryBudget::with_limit(RECLAIM_BUDGET);
        let a = Holder::holding(&budget, HELD / 2);
        let b = Holder::holding(&budget, HELD / 2);
        let _wanted = budget
            .try_reserve(RECLAIM_GATE)
            .expect("fits after both give back");
        assert_eq!((a.asked(), b.asked()), (1, 1));
    }

    #[test]
    fn a_holders_own_reservation_never_takes_back() {
        // One holder must not take another's memory.
        let budget = ConnectionMemoryBudget::with_limit(RECLAIM_BUDGET);
        let holder = Holder::holding(&budget, HELD);
        budget
            .try_reserve_without_reclaim(RECLAIM_GATE - HELD + 1)
            .expect_err("does not fit");
        assert_eq!(holder.asked(), 0);
        assert_eq!(budget.used(), HELD);
        assert_eq!(budget.denials(), 1);
    }

    #[test]
    fn a_measured_budget_never_asks() {
        let budget = ConnectionMemoryBudget::measured();
        let holder = Holder::holding(&budget, HELD);
        let _huge = budget
            .try_reserve(usize::MAX / 2)
            .expect("measured never denies");
        assert_eq!(holder.asked(), 0);
    }

    #[test]
    fn a_dropped_holder_is_skipped_and_forgotten() {
        let budget = ConnectionMemoryBudget::with_limit(RECLAIM_BUDGET);
        drop(Holder::holding(&budget, HELD));
        budget
            .try_reserve(RECLAIM_GATE + 1)
            .expect_err("nothing to give back");
        // The next holder to register clears it out.
        let _holder = Holder::holding(&budget, HELD);
        let reclaimers = budget
            .reclaimers
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        assert_eq!(reclaimers.len(), 1);
    }

    /// Budget for the cold-read tests, and the share of it held outside any
    /// cold read, as the rest of a query (hit lookup, operators) holds it.
    const SHARED_BUDGET: u64 = 100 * KB;

    /// Share of the limit a download may use in the share tests: room for a quarter of the
    /// ceiling but not that plus a tenth, so one admission fits and a second does not.
    const DOWNLOAD_SHARE_PERCENT: usize = 30;

    /// A budget whose ceiling is half held outside any cold read, the
    /// ceiling, and that outside reservation.
    fn half_held_budget() -> (Arc<ConnectionMemoryBudget>, usize, Reservation) {
        let budget = ConnectionMemoryBudget::with_limit(SHARED_BUDGET);
        let ceiling = budget.limit().expect("bounded");
        let outside = budget.try_reserve(ceiling / 2).expect("fits");
        (budget, ceiling, outside)
    }

    /// A refused cold read waits for a held one to let go and then gets its
    /// memory, instead of failing its query. The two reads can belong to
    /// different queries: the budget, and so the wait, is the connection's.
    #[tokio::test]
    async fn a_refused_cold_read_waits_for_a_held_one() {
        let (budget, ceiling, _outside) = half_held_budget();
        let first = budget.admit_cold_read(ceiling / 4).await.expect("fits");
        let mut second = Box::pin(budget.admit_cold_read(ceiling / 3));
        assert!(
            (&mut second).now_or_never().is_none(),
            "a refused read must wait while another cold read holds memory"
        );
        drop(first);
        second
            .now_or_never()
            .expect("the read retries once the first one lets go")
            .expect("and then fits");
    }

    /// A download admitted within its share holds memory as a cold read: a refused cold read waits
    /// for it to come back instead of failing, and past the share the download gets nothing.
    #[tokio::test]
    async fn a_refused_cold_read_waits_for_a_download_admitted_within_its_share() {
        let budget = ConnectionMemoryBudget::with_limit(SHARED_BUDGET);
        let ceiling = budget.limit().expect("bounded");
        let download = budget
            .try_admit_background(ceiling / 4, DOWNLOAD_SHARE_PERCENT)
            .expect("within the share");
        assert!(
            budget
                .try_admit_background(ceiling / 10, DOWNLOAD_SHARE_PERCENT)
                .is_none(),
            "past the share, a download gets nothing"
        );
        let _outside = budget.try_reserve(ceiling / 2).expect("fits");
        let mut read = Box::pin(budget.admit_cold_read(ceiling / 3));
        assert!(
            (&mut read).now_or_never().is_none(),
            "a refused read waits while a download holds memory"
        );
        drop(download);
        read.now_or_never()
            .expect("the read retries once the download lets go")
            .expect("and then fits");
    }

    /// A download gets its share even while the rest of the connection holds more than that
    /// (read-ahead in a cold scan, say), and gets the share back when it drops its bytes.
    #[test]
    fn a_download_gets_its_share_whatever_else_the_connection_holds() {
        let budget = ConnectionMemoryBudget::with_limit(SHARED_BUDGET);
        let ceiling = budget.limit().expect("bounded");
        let _outside = budget.try_reserve(ceiling * 2 / 5).expect("fits");
        assert!(budget.fits_background(ceiling / 4, DOWNLOAD_SHARE_PERCENT));
        let download = budget
            .try_admit_background(ceiling / 4, DOWNLOAD_SHARE_PERCENT)
            .expect("within the download share, past the connection's");
        assert!(
            !budget.fits_background(ceiling / 10, DOWNLOAD_SHARE_PERCENT),
            "downloads together stay within their share"
        );
        drop(download);
        assert!(
            budget
                .try_admit_background(ceiling / 4, DOWNLOAD_SHARE_PERCENT)
                .is_some(),
            "a dropped download gives its bytes back to the share"
        );
    }

    /// A download never takes the connection past the rest of the limit, even with share to
    /// spare, so queries keep room to grow.
    #[test]
    fn a_download_leaves_queries_room_to_grow() {
        let (budget, ceiling, _outside) = half_held_budget();
        assert!(!budget.fits_background(ceiling / 4, DOWNLOAD_SHARE_PERCENT));
        assert!(
            budget
                .try_admit_background(ceiling / 4, DOWNLOAD_SHARE_PERCENT)
                .is_none(),
            "half held plus a quarter is past the 70% a download may bring the connection to"
        );
        assert!(
            budget
                .try_admit_background(ceiling / 10, DOWNLOAD_SHARE_PERCENT)
                .is_some(),
            "a smaller download still fits under it"
        );
    }

    /// Every waiting read retries when memory comes back, not just one.
    #[tokio::test]
    async fn every_refused_cold_read_retries_when_one_lets_go() {
        let (budget, ceiling, _outside) = half_held_budget();
        let first = budget.admit_cold_read(ceiling / 3).await.expect("fits");
        let mut second = Box::pin(budget.admit_cold_read(ceiling / 5));
        let mut third = Box::pin(budget.admit_cold_read(ceiling / 5));
        assert!((&mut second).now_or_never().is_none());
        assert!((&mut third).now_or_never().is_none());
        drop(first);
        // Hold both permits: dropping the second would wake the third on
        // its own and hide a wake-up that reached only one of them.
        let _second = second
            .now_or_never()
            .expect("the second read retries")
            .expect("and fits");
        let _third = third
            .now_or_never()
            .expect("the third read retries too")
            .expect("and fits");
    }

    /// With no cold read holding memory, waiting frees nothing: the read fails
    /// at once instead of hanging. Memory held outside cold reads doesn't
    /// count, since nothing says when it comes back.
    #[tokio::test]
    async fn a_cold_read_fails_when_no_cold_read_holds_memory() {
        let (budget, ceiling, _outside) = half_held_budget();
        budget
            .admit_cold_read(ceiling)
            .now_or_never()
            .expect("must not wait on reads that do not exist")
            .expect_err("the budget refuses");
        let first = budget.admit_cold_read(ceiling / 4).await.expect("fits");
        drop(first);
        budget
            .admit_cold_read(ceiling)
            .now_or_never()
            .expect("a finished read no longer counts")
            .expect_err("the budget refuses");
    }

    /// A read larger than the whole ceiling can never fit, so it fails at once
    /// rather than waiting for the reads that are held.
    #[tokio::test]
    async fn a_cold_read_larger_than_the_budget_fails_at_once() {
        let budget = ConnectionMemoryBudget::with_limit(SHARED_BUDGET);
        let ceiling = budget.limit().expect("bounded");
        let _held = budget.admit_cold_read(ceiling / 4).await.expect("fits");
        budget
            .admit_cold_read(ceiling + 1)
            .now_or_never()
            .expect("must not wait for reads that can't make room")
            .expect_err("the budget refuses");
    }

    /// There is no queue: a read that fits goes in even while a larger one
    /// waits, so one query's waiting read never holds up another's.
    #[tokio::test]
    async fn a_cold_read_that_fits_goes_in_while_another_waits() {
        let (budget, ceiling, _outside) = half_held_budget();
        let _first = budget.admit_cold_read(ceiling / 4).await.expect("fits");
        let mut large = Box::pin(budget.admit_cold_read(ceiling / 3));
        assert!((&mut large).now_or_never().is_none(), "refused, waits");
        budget
            .admit_cold_read(ceiling / 10)
            .now_or_never()
            .expect("a read that fits doesn't wait behind the large one")
            .expect("and fits");
    }

    /// Wait cap for the cap test: short, so the test waits it out quickly.
    const TEST_WAIT_CAP: Duration = Duration::from_millis(20);

    /// How long the cap test gives the read to give up, far past its cap.
    const TEST_GIVE_UP_WITHIN: Duration = Duration::from_secs(5);

    /// A waiting read gives up at its cap even when no cold read ever lets
    /// go (a stalled download, a query no longer polled), instead of waiting
    /// for ever.
    #[tokio::test]
    async fn a_waiting_cold_read_gives_up_at_its_cap() {
        let (budget, ceiling, _outside) = half_held_budget();
        let _held = budget.admit_cold_read(ceiling / 4).await.expect("fits");
        let waiting = budget.admit_cold_read_within(ceiling / 3, TEST_WAIT_CAP);
        timeout(TEST_GIVE_UP_WITHIN, waiting)
            .await
            .expect("gives up at its cap, with no release to wake it")
            .expect_err("the budget refuses");
    }

    /// Room freed outside cold reads (an operator, read-ahead, a cache) wakes
    /// a waiting read too, so it doesn't sleep until some cold read finishes.
    #[tokio::test]
    async fn memory_freed_outside_cold_reads_wakes_a_waiting_one() {
        let budget = ConnectionMemoryBudget::with_limit(SHARED_BUDGET);
        let ceiling = budget.limit().expect("bounded");
        let outside = budget.try_reserve(ceiling * 6 / 10).expect("fits");
        let _held = budget.admit_cold_read(ceiling / 10).await.expect("fits");
        let mut waiting = Box::pin(budget.admit_cold_read(ceiling * 35 / 100));
        assert!((&mut waiting).now_or_never().is_none(), "refused, waits");
        drop(outside);
        waiting
            .now_or_never()
            .expect("the outside release wakes it")
            .expect("and it fits");
    }

    /// Memory held outside cold reads doesn't come back when they finish, so
    /// a read that only fits without it fails at once rather than waiting for
    /// every cold read on the connection.
    #[tokio::test]
    async fn a_cold_read_fails_at_once_when_outside_memory_leaves_no_room() {
        let budget = ConnectionMemoryBudget::with_limit(SHARED_BUDGET);
        let ceiling = budget.limit().expect("bounded");
        let _outside = budget.try_reserve(ceiling * 7 / 10).expect("fits");
        let _held = budget.admit_cold_read(ceiling / 10).await.expect("fits");
        budget
            .admit_cold_read(ceiling * 4 / 10)
            .now_or_never()
            .expect("must not wait for room the outside memory keeps")
            .expect_err("the budget refuses");
    }

    /// Holds a reservation it gives back when asked, and counts the asks.
    #[derive(Default)]
    struct HoldingReclaim {
        held: Mutex<Option<Reservation>>,
        asked: AtomicUsize,
    }

    impl Reclaim for HoldingReclaim {
        fn reclaim(&self) {
            self.asked.fetch_add(1, Ordering::Relaxed);
            drop(
                self.held
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .take(),
            );
        }
    }

    /// Before a waiting read gives up, it asks reclaim holders once more: a
    /// holder that took memory back while it waited (read-ahead resuming)
    /// gives it up, and the read fits.
    #[tokio::test]
    async fn a_waiting_cold_read_reclaims_once_more_before_giving_up() {
        let budget = ConnectionMemoryBudget::with_limit(SHARED_BUDGET);
        let ceiling = budget.limit().expect("bounded");
        let holder = Arc::new(HoldingReclaim::default());
        let weak: Weak<dyn Reclaim> = Arc::downgrade(&holder) as Weak<dyn Reclaim>;
        budget.register_reclaim(weak);
        let first = budget.admit_cold_read(ceiling / 2).await.expect("fits");
        let mut waiting = Box::pin(budget.admit_cold_read(ceiling * 6 / 10));
        assert!((&mut waiting).now_or_never().is_none(), "refused, waits");
        // The holder takes memory again while the read waits.
        *holder.held.lock().unwrap_or_else(PoisonError::into_inner) =
            Some(budget.try_reserve(ceiling * 45 / 100).expect("fits"));
        drop(first);
        let _admitted = waiting
            .now_or_never()
            .expect("tries again once the cold read lets go")
            .expect("and fits after asking the holder once more");
        assert_eq!(holder.asked.load(Ordering::Relaxed), 2);
    }

    /// A refused read asks reclaim holders to give memory back, and counts as
    /// a denial, once: its retries after a wait do neither, so a queue of
    /// waiting reads doesn't strip the other holders on every release.
    #[tokio::test]
    async fn a_waiting_cold_read_reclaims_and_counts_once() {
        let (budget, ceiling, _outside) = half_held_budget();
        let holder = Arc::new(HoldingReclaim::default());
        let weak: Weak<dyn Reclaim> = Arc::downgrade(&holder) as Weak<dyn Reclaim>;
        budget.register_reclaim(weak);
        let first = budget.admit_cold_read(ceiling / 3).await.expect("fits");
        let second = budget.admit_cold_read(ceiling / 10).await.expect("fits");
        let mut waiting = Box::pin(budget.admit_cold_read(ceiling / 4));
        assert!((&mut waiting).now_or_never().is_none(), "refused, waits");
        // Wakes the waiting read, which still doesn't fit.
        drop(second);
        assert!((&mut waiting).now_or_never().is_none(), "refused again");
        drop(first);
        let _admitted = waiting
            .now_or_never()
            .expect("retries once the first lets go")
            .expect("and fits");
        assert_eq!(holder.asked.load(Ordering::Relaxed), 1, "reclaimed once");
        assert_eq!(budget.denials(), 1, "one refused read, one denial");
    }
}
