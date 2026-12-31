// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! Proofs, checked by Kani (`make kani`), that a prefix query never skips a
//! part or superfile holding a term that starts with its prefix, and skips
//! every one whose term range holds none.
//!
//! A prefix query keeps a part or superfile when [`prefix_overlaps_range`],
//! given the prefix's [`prefix_upper_bound`], says its `[min_term,
//! max_term]` can hold a term starting with the prefix, and reads nothing
//! of one it skips. A wrong skip leaves its rows out of the answer,
//! silently. Both skips decide this way, each computing the bound once per
//! query, so the proofs below, of [`kept`], cover both.
//!
//! **Bounds.** Terms are byte strings, compared byte by byte. Every
//! comparison either function makes against a prefix `p` decides on one of
//! the first `p.len()` bytes, or on whether more bytes follow them, so a
//! term longer than `p.len() + 1` bytes is answered as its first
//! `p.len() + 1` bytes are. Cutting strings to the same length keeps them
//! in order, so a range holding a term still holds it once all three are
//! cut. The prefix's length is covered by its shape rather than reduced:
//! the functions branch on whether it is empty, all `0xFF`, or a byte below
//! `0xFF` followed by a run of `0xFF`. [`MAX_PREFIX`] bytes reach each shape
//! with bytes before it, a run of up to three `0xFF` after a byte, and
//! every byte value in each position.
//!
//! Each proof unwinds one past [`MAX_TERM`]: its longest loop compares two
//! terms byte by byte.

use kani::{any, any_where, assume, cover};

use crate::supertable::manifest::term_range::{prefix_overlaps_range, prefix_upper_bound};

/// Longest prefix a proof offers.
pub(crate) const MAX_PREFIX: usize = 4;
/// Longest term a proof offers: one byte past the longest prefix, so a
/// term can extend a prefix or differ from it after its end.
pub(crate) const MAX_TERM: usize = MAX_PREFIX + 1;

/// Whether a prefix query keeps the range `[min, max]`, as both skips
/// decide it.
fn kept(prefix: &[u8], min: &[u8], max: &[u8]) -> bool {
    prefix_overlaps_range(prefix, prefix_upper_bound(prefix).as_deref(), min, max)
}

/// A byte string of any contents and any length up to `N`.
pub(crate) fn any_bytes<const N: usize>(buf: &[u8; N]) -> &[u8] {
    &buf[..any_where(|len: &usize| *len <= N)]
}

/// The strings from `prefix` up to its upper bound, half-open, are exactly
/// the strings that start with `prefix`. With no upper bound (an empty or
/// all-`0xFF` prefix), every string from `prefix` on starts with it.
#[kani::proof]
#[kani::unwind(6)]
fn the_upper_bound_ends_exactly_the_strings_with_the_prefix() {
    let (p_buf, s_buf): ([u8; MAX_PREFIX], [u8; MAX_TERM]) = (any(), any());
    let (prefix, s) = (any_bytes(&p_buf), any_bytes(&s_buf));
    let upper = prefix_upper_bound(prefix);
    let below_upper = upper.as_deref().is_none_or(|upper| s < upper);
    assert_eq!(prefix <= s && below_upper, s.starts_with(prefix));
    cover!(
        upper.is_none() && !prefix.is_empty(),
        "an all-0xFF prefix, with no upper bound"
    );
    cover!(
        s.starts_with(prefix) && s.len() > prefix.len() && !prefix.is_empty(),
        "a string extending the prefix"
    );
}

/// A range that holds a term starting with the prefix is kept.
#[kani::proof]
#[kani::unwind(6)]
fn a_range_holding_a_match_is_kept() {
    let (p_buf, min_buf, max_buf, t_buf): (
        [u8; MAX_PREFIX],
        [u8; MAX_TERM],
        [u8; MAX_TERM],
        [u8; MAX_TERM],
    ) = (any(), any(), any(), any());
    let (prefix, min, max, term) = (
        any_bytes(&p_buf),
        any_bytes(&min_buf),
        any_bytes(&max_buf),
        any_bytes(&t_buf),
    );
    assume(min <= term && term <= max && term.starts_with(prefix));
    assert!(kept(prefix, min, max));
    cover!(
        min < term && term < max && !prefix.is_empty(),
        "a match strictly inside the range"
    );
}

/// A range that is kept holds a term starting with the prefix: its least
/// term, or the prefix itself. So a skip is never needed and never missed.
#[kani::proof]
#[kani::unwind(6)]
fn a_kept_range_holds_a_match() {
    let (p_buf, min_buf, max_buf): ([u8; MAX_PREFIX], [u8; MAX_TERM], [u8; MAX_TERM]) =
        (any(), any(), any());
    let (prefix, min, max) = (any_bytes(&p_buf), any_bytes(&min_buf), any_bytes(&max_buf));
    assume(min <= max);
    if kept(prefix, min, max) {
        assert!(min.starts_with(prefix) || (min <= prefix && prefix <= max));
        cover!(
            !min.starts_with(prefix),
            "kept for the prefix itself, not its least term"
        );
    } else {
        cover!(!prefix.is_empty(), "a range skipped");
    }
}
