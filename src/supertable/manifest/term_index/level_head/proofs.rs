// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! Proofs, checked by Kani (`make kani`), that cutting a term's head keeps
//! exactly its best documents and leaves a floor no dropped document can
//! pass.
//!
//! A ranked query reads a term's head from the top and stops once the
//! head's floor, scaled by the term's weight, cannot reach its k-th score:
//! it trusts that no document outside the head scores above the floor. A
//! cut that kept the wrong documents, or a floor below a document it
//! dropped, would leave that document out of the top k, silently.
//!
//! **Bounds.** [`cut_head`] works by comparing candidates in head order
//! and taking the largest dropped key, so what it returns depends only on
//! how the candidates order and on how the depth compares with their
//! count. Up to [`MAX_CANDIDATES`] candidates with every order between them
//! (equal keys included, broken by ordinal and row), at every depth from
//! zero to past the count, reach each of its cases: nothing cut, everything
//! cut, and a cut with candidates on both sides. The standard select and
//! sort it calls are trusted, not proved: at this size they take their
//! small-slice path, and a real head's thousands of candidates take others.
//!
//! **Keys.** An entry's key is `tf / (tf + norm)` with `tf` at least 1 (a
//! posting), and `norm = k1 · (1 - b + b · len / avgdl)` with `k1` above
//! zero and `b` in `[0, 1]`, as the table's options require. So `tf + norm`
//! is at least `tf`, and every key is in `[0, 1]`: finite, never `-0.0`,
//! and zero only when `tf + norm` overflows. `outside` is the largest of
//! stored floors and tails: keys, `0.0`, or `+inf` for a posting with no
//! tier, whose tail is raised past every key.

use std::array::from_fn;

use kani::{any, any_where, assume, cover};

use crate::supertable::manifest::term_index::{
    level_head::{CutHead, KeyedEntry, cut_head},
    tier::TierEntry,
};

/// Most candidates a proof cuts.
const MAX_CANDIDATES: usize = 4;

/// A key a head can hold: finite and not negative, `-0.0` excluded since
/// no `tf / (tf + norm)` gives it.
fn any_key() -> f32 {
    any_where(|key: &f32| key.is_finite() && key.is_sign_positive())
}

/// An `outside` a cut can be given: any key, or `+inf`.
fn any_outside() -> f32 {
    any_where(|outside: &f32| !outside.is_nan() && outside.is_sign_positive())
}

/// A candidate with any ordinal, row, term frequency, length and key.
fn any_candidate() -> KeyedEntry {
    KeyedEntry {
        entry: TierEntry {
            superfile: any(),
            doc_id: any(),
            tf: any(),
            len: any(),
        },
        key: any_key(),
    }
}

/// Whether `a` comes before `b` in a head: higher key first, then lower
/// ordinal, then lower row. Written out from the head's definition rather
/// than taken from the code's own comparator, so a mistake there shows.
fn before(a: &KeyedEntry, b: &KeyedEntry) -> bool {
    let (a_doc, b_doc) = (
        (a.entry.superfile, a.entry.doc_id),
        (b.entry.superfile, b.entry.doc_id),
    );
    a.key > b.key || (a.key == b.key && a_doc < b_doc)
}

/// How many of `candidates` come before `c` in a head: where `c` sits once
/// they are all sorted, since no two candidates are the same document.
fn rank<const N: usize>(candidates: &[KeyedEntry; N], c: &KeyedEntry) -> usize {
    (0..N).filter(|&j| before(&candidates[j], c)).count()
}

/// `N` candidates, one per document, cut at every depth up to one past
/// `N`: the head is the `depth` best in head order, sorted, and the floor
/// is the larger of `outside` and the best key the cut drops, no lower and
/// no higher.
///
/// The count and each depth are fixed, and every loop here counts to `N`,
/// so the solver knows every list's length; each proof unwinds `N + 3`, for
/// the `N + 2` depths and the loop's exit. Unknown lengths cost it every
/// path of the standard sort, its large-input ones included, which left
/// even a one-candidate cut unfinished after 10 minutes.
fn check_cut<const N: usize>() {
    let candidates: [KeyedEntry; N] = [(); N].map(|()| any_candidate());
    // A head holds one entry per document.
    for i in 0..N {
        for j in i + 1..N {
            let (a, b) = (&candidates[i].entry, &candidates[j].entry);
            assume((a.superfile, a.doc_id) != (b.superfile, b.doc_id));
        }
    }
    let ranks: [usize; N] = from_fn(|i| rank(&candidates, &candidates[i]));
    let outside = any_outside();
    cover!(outside.is_infinite(), "an infinite outside");
    if N >= 2 {
        cover!(
            candidates[0].key == candidates[1].key,
            "equal keys, ordered by ordinal and row"
        );
    }
    for depth in 0..=N + 1 {
        check_cut_at(&candidates, &ranks, outside, depth);
    }
}

/// [`check_cut`] at one depth, with each candidate's rank.
fn check_cut_at<const N: usize>(
    candidates: &[KeyedEntry; N],
    ranks: &[usize; N],
    outside: f32,
    depth: usize,
) {
    let CutHead { entries, floor } = cut_head(candidates.to_vec(), outside, depth);

    let kept = N.min(depth);
    assert_eq!(entries.len(), kept);
    for at in 0..kept {
        let from = (0..N).find(|&i| candidates[i] == entries[at]);
        assert_eq!(
            from.map(|i| ranks[i]),
            Some(at),
            "the head is the best, in head order"
        );
    }
    assert!(floor >= outside);
    let mut floor_is_a_bound = floor == outside;
    for i in 0..N {
        if ranks[i] >= depth {
            assert!(
                floor >= candidates[i].key,
                "no dropped document passes the floor"
            );
            floor_is_a_bound |= floor == candidates[i].key;
        }
    }
    assert!(
        floor_is_a_bound,
        "the floor is the best key it bounds, no higher"
    );
    if N >= 2 && depth > 0 && depth < N {
        cover!(true, "a cut with candidates on both sides");
        cover!(floor > outside, "a dropped key raises the floor");
    }
}

#[kani::proof]
#[kani::unwind(3)]
fn a_cut_of_no_candidates() {
    check_cut::<0>();
}

#[kani::proof]
#[kani::unwind(4)]
fn a_cut_of_one_candidate() {
    check_cut::<1>();
}

#[kani::proof]
#[kani::unwind(5)]
fn a_cut_of_two_candidates() {
    check_cut::<2>();
}

#[kani::proof]
#[kani::unwind(6)]
fn a_cut_of_three_candidates() {
    check_cut::<3>();
}

#[kani::proof]
#[kani::unwind(7)]
fn a_cut_of_four_candidates() {
    check_cut::<MAX_CANDIDATES>();
}
