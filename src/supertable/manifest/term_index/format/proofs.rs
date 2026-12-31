// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! Proofs, checked by Kani (`make kani`), that a prefix query reads from a
//! term index layer exactly the slices whose key range can hold a term
//! starting with its prefix.
//!
//! On a table with a term index, the index decides which superfiles a
//! prefix query reads, by listing those that hold a term in the slices
//! [`prefix_window`] picks. It picks them with a binary search and a scan,
//! not by asking [`prefix_overlaps_range`] of every slice, so a mistake in
//! the search would skip a slice the check keeps, and with it every
//! superfile holding that slice's matching terms. The proofs show the
//! window holds exactly the slices the check keeps; the prefix-pruning
//! proofs show the check keeps a range exactly when it holds a match.
//!
//! **Bounds.** Prefixes and keys are cut as in the prefix-pruning proofs,
//! whose argument covers each comparison here too. Up to [`MAX_SLICES`]
//! slices: the search and the scan each rely on one key ascending, so a
//! slice can only sit before the window, in it, or after it, and three
//! slices reach a window with a slice on each side. Nothing is assumed of
//! a slice beyond that order: not even that its first key is at most its
//! last.

use std::array::from_fn;

use kani::{any, assume, cover};

use crate::supertable::manifest::{
    term_index::format::prefix_window,
    term_range::{
        prefix_overlaps_range, prefix_upper_bound,
        proofs::{MAX_PREFIX, MAX_TERM, any_bytes},
    },
};

/// Most slices a proof offers.
const MAX_SLICES: usize = 3;

/// `N` slices with any keys, ascending by first key and by last key, and
/// any prefix: the window holds exactly the slices the check keeps.
fn check_window<const N: usize>() {
    let p_buf: [u8; MAX_PREFIX] = any();
    let prefix = any_bytes(&p_buf);
    let bufs: [([u8; MAX_TERM], [u8; MAX_TERM]); N] = [(); N].map(|()| (any(), any()));
    let slices: [(&[u8], &[u8]); N] = from_fn(|i| (any_bytes(&bufs[i].0), any_bytes(&bufs[i].1)));
    for i in 1..N {
        assume(slices[i - 1].0 <= slices[i].0 && slices[i - 1].1 <= slices[i].1);
    }
    let upper = prefix_upper_bound(prefix);

    let window = prefix_window(&slices, |s| *s, prefix, upper.as_deref());

    for (i, &(first, last)) in slices.iter().enumerate() {
        assert_eq!(
            window.contains(&i),
            prefix_overlaps_range(prefix, upper.as_deref(), first, last),
            "the window holds exactly the slices the check keeps"
        );
    }
    cover!(!window.is_empty(), "a slice is read");
    cover!(window.len() < N, "a slice is skipped");
    cover!(upper.is_none(), "a prefix with no upper bound");
    if N == MAX_SLICES {
        cover!(
            window.start > 0 && window.end < N && !window.is_empty(),
            "slices skipped before and after a non-empty window"
        );
    }
}

#[kani::proof]
#[kani::unwind(6)]
fn a_window_over_one_slice() {
    check_window::<1>();
}

#[kani::proof]
#[kani::unwind(6)]
fn a_window_over_two_slices() {
    check_window::<2>();
}

#[kani::proof]
#[kani::unwind(6)]
fn a_window_over_three_slices() {
    check_window::<MAX_SLICES>();
}
