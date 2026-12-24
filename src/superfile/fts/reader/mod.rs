// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! FTS read path. The `FtsReader` type and its query kernels are split
//! across the submodules below; this file only wires them together and
//! re-exports the surface callers reach as `fts::reader::*`.

mod block_norms;
mod bounds;
mod core;
mod count;
mod cursor;
mod expand;
mod filter;
pub(crate) mod kept_ranges;
mod metadata;
mod options;
#[cfg(test)]
mod oracle_scale;
mod phrase;
mod probe;
mod scorers;
mod search;
mod sink;
mod size;
pub(crate) mod sloppy;
mod staleness;
#[cfg(test)]
pub(crate) mod test_util;
mod work;
#[cfg(any(test, feature = "work-counts"))]
pub(crate) mod work_counts;

pub use core::*;

pub(crate) use block_norms::{PostingsAt, TermsJoin};
#[cfg(test)]
pub(crate) use count::TermIndexFact;
#[cfg(any(test, feature = "test-helpers"))]
pub use count::TermLayout;
pub(crate) use expand::{ContainsRows, LONG_S_ASCII, TermPattern};
pub use metadata::{ColumnLengthStats, ColumnMeta, OpenOptions};
pub(crate) use metadata::{ColumnNorms, build_lut as norm_table};
pub use options::{Bm25SearchOptions, BoolMode};
pub(crate) use phrase::distinct_members;
pub(crate) use search::FetchedTermMemo;
#[cfg(test)]
pub(crate) use search::FetchedTermSlot;
pub(crate) use sink::LiveFloor;
pub(in crate::superfile::fts) use sink::{TopKEntry, finish_head, select_head};
pub use size::{DfBucket, FtsSizeBreakdown, TERM_KIND_LABELS};
pub(crate) use staleness::{FtsStaleness, StaleColumn};
pub use work::MatchWork;
#[cfg(any(test, feature = "work-counts"))]
pub use work_counts::{Work, WorkCounts, take_work_counts};

/// Count `n` units of work on counter `Work::$w` (see `work_counts`).
/// Expands to nothing without the `work-counts` feature: `n` is not
/// evaluated, so the kernels carry no counter code.
macro_rules! count_work {
    ($w:ident, $n:expr) => {{
        #[cfg(any(test, feature = "work-counts"))]
        {
            $crate::superfile::fts::reader::work_counts::add(
                $crate::superfile::fts::reader::work_counts::Work::$w,
                ($n) as u64,
            );
        }
    }};
}
pub(crate) use count_work;
