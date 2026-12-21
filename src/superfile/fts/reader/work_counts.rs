// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! Work counters for the FTS kernels: how many blocks, tfs and position
//! runs a query decoded and how many candidates each stage left. A test
//! uses them to show a change does less work, and a counting build uses
//! them to explain a timing.
//!
//! They exist only with the `work-counts` feature (and in unit tests),
//! which a timed build never enables. Without it,
//! `count_work!` (defined in the parent module) expands to nothing — its count expression is not even
//! evaluated — so the release kernels carry no counter code.
//!
//! With `work-counts` the counters are process-wide atomics, because
//! kernels run on pool threads that a thread-local would miss. Unit tests
//! count per thread instead: the kernels they drive run on the test's own
//! thread, and tests running side by side must not see each other's work.

use std::array::from_fn;
#[cfg(test)]
use std::cell::Cell;
#[cfg(all(feature = "work-counts", not(test)))]
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// One counter. The names are stable: a counting build prints them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub enum Work {
    /// Phrase driver blocks reached, including those the bound then skips.
    PhraseDriverBlocks,
    /// Phrase driver blocks skipped whole by the block bound.
    PhraseDriverBlocksBoundSkipped,
    /// Candidates the driver blocks supplied.
    PhraseCandsFromDriver,
    /// Candidates left after the first source filtered a batch.
    PhraseCandsAfterSource1,
    /// Candidates left after the second source filtered a batch.
    PhraseCandsAfterSource2,
    /// Candidates left after the third source filtered a batch.
    PhraseCandsAfterSource3,
    /// Candidates left after a fourth or later source filtered a batch.
    PhraseCandsAfterSource4,
    /// Member blocks a batch filter ranked without decoding (bitset, run).
    RetainBlocksDense,
    /// Member blocks a batch filter decoded (packed, patched).
    RetainBlocksDecoded,
    /// Member blocks a batch filter visited that kept no candidate.
    RetainBlocksNoSurvivor,
    /// Blocks a batch filter's block walk stepped over.
    RetainSkipSteps,
    /// Member tf runs copied from a cursor that already held them.
    PhraseTfCopy,
    /// Member tf runs decoded.
    PhraseTfDecode,
    /// Phrase candidates the min-tf prefilter dropped before positions.
    PhrasePrefilterDropped,
    /// Phrase candidates the driver's own tf dropped before any other
    /// source filtered them.
    PhraseLeadPrefilterDropped,
    /// Position groups located (one per member block read).
    PhraseGroupLocates,
    /// Position runs decoded.
    PhraseRunsDecoded,
    /// Positions those runs held.
    PhraseLanesDecoded,
    /// Positions of a non-anchor member decoded past the last start that
    /// could still use them.
    PhraseLanesPastBound,
    /// Starts still alive when the last query position was checked.
    PhraseStartsAtLastMember,
    /// Docs whose positions were verified.
    PhraseVerifyCalls,
    /// Verified docs that matched.
    PhraseVerifiedDocs,
    /// Blocks a single-term search decoded to seed its bar.
    SingleTermSeedBlocks,
    /// Blocks a best-first single-term search decoded.
    SingleTermBestFirstBlocks,
    /// Blocks a term cursor decoded into its own buffers as it walked
    /// (`decode_current_block`); decodes into a caller's buffers are not
    /// counted.
    CursorBlockDecodes,
}

const N: usize = Work::CursorBlockDecodes as usize + 1;

/// Each counter's printed name, in [`Work`] order.
const NAMES: [&str; N] = [
    "phrase_driver_blocks",
    "phrase_driver_blocks_bound_skipped",
    "phrase_cands_from_driver",
    "phrase_cands_after_source_1",
    "phrase_cands_after_source_2",
    "phrase_cands_after_source_3",
    "phrase_cands_after_source_4",
    "retain_blocks_dense",
    "retain_blocks_decoded",
    "retain_blocks_no_survivor",
    "retain_skip_steps",
    "phrase_tf_copy",
    "phrase_tf_decode",
    "phrase_prefilter_dropped",
    "phrase_lead_prefilter_dropped",
    "phrase_group_locates",
    "phrase_runs_decoded",
    "phrase_lanes_decoded",
    "phrase_lanes_past_bound",
    "phrase_starts_at_last_member",
    "phrase_verify_calls",
    "phrase_verified_docs",
    "single_term_seed_blocks",
    "single_term_best_first_blocks",
    "cursor_block_decodes",
];

/// A snapshot of every counter.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WorkCounts([u64; N]);

impl WorkCounts {
    /// One counter's value.
    pub fn get(&self, w: Work) -> u64 {
        self.0[w as usize]
    }

    /// Every counter as one JSON object, names as keys.
    pub fn to_json(&self) -> String {
        let fields: Vec<String> = NAMES
            .iter()
            .zip(self.0)
            .map(|(name, v)| format!("\"{name}\":{v}"))
            .collect();
        format!("{{{}}}", fields.join(","))
    }
}

#[cfg(test)]
thread_local! {
    static COUNTS: [Cell<u64>; N] = const { [const { Cell::new(0) }; N] };
}

#[cfg(all(feature = "work-counts", not(test)))]
static COUNTS: [AtomicU64; N] = [const { AtomicU64::new(0) }; N];

/// Add `n` to counter `w`. Called through `count_work!` only.
#[cfg(test)]
#[inline]
pub(crate) fn add(w: Work, n: u64) {
    COUNTS.with(|c| c[w as usize].set(c[w as usize].get() + n));
}

/// Add `n` to counter `w`. Called through `count_work!` only.
#[cfg(all(feature = "work-counts", not(test)))]
#[inline]
pub(crate) fn add(w: Work, n: u64) {
    COUNTS[w as usize].fetch_add(n, Relaxed);
}

/// Every counter's value since the last call, and reset them to zero.
#[cfg(test)]
pub fn take_work_counts() -> WorkCounts {
    COUNTS.with(|c| WorkCounts(from_fn(|i| c[i].replace(0))))
}

/// Every counter's value since the last call, and reset them to zero.
#[cfg(all(feature = "work-counts", not(test)))]
pub fn take_work_counts() -> WorkCounts {
    WorkCounts(from_fn(|i| COUNTS[i].swap(0, Relaxed)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::superfile::fts::reader::count_work;

    #[test]
    fn counts_add_and_reset_on_take() {
        let _ = take_work_counts();
        count_work!(PhraseVerifyCalls, 3);
        count_work!(PhraseVerifyCalls, 2);
        count_work!(CursorBlockDecodes, 1);
        let c = take_work_counts();
        assert_eq!(c.get(Work::PhraseVerifyCalls), 5);
        assert_eq!(c.get(Work::CursorBlockDecodes), 1);
        assert_eq!(c.get(Work::PhraseTfDecode), 0);
        assert_eq!(take_work_counts(), WorkCounts::default());
    }

    #[test]
    fn json_names_every_counter_once() {
        let json = WorkCounts::default().to_json();
        for name in NAMES {
            assert_eq!(json.matches(&format!("\"{name}\":")).count(), 1, "{name}");
        }
        assert_eq!(NAMES.len(), N);
    }
}
