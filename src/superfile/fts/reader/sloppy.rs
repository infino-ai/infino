// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! Sloppy phrase matching in one document, as Lucene's
//! `SloppyPhraseMatcher` does it.
//!
//! Each query position `q` of the phrase walks its term's positions in the
//! document, and reads each one less the position's query offset, its
//! *phrase position*. A choice of one position per query position is a
//! match when its largest phrase position less its smallest, the *match
//! length*, is at most the slop. Order does not matter: `"failed order"~2`
//! matches `order` one to three words after `failed`, and one word before
//! it (`order failed`, phrase positions `p` and `p - 2`).
//!
//! The walk finds the matches the way Lucene's does, and so counts what it
//! counts: it pops the query position with the smallest phrase position,
//! advances it past the next smallest while that shortens the match, and
//! reports a match each time the shortest length it reached is within the
//! slop. Each match weighs `1 / (1 + match length)` (Lucene's
//! `sloppyWeight`), and a document's sloppy frequency is the sum of its
//! matches' weights.
//!
//! A term the phrase repeats has one walker per query position, all over
//! the same positions. Two of them never stand on the same document
//! position: Lucene's repeat handling, kept here, advances the one with the
//! smaller phrase position until they part, and starts the `j`-th repeat (by
//! offset) `j` positions in. With repeats Lucene's walk is a heuristic, which
//! can miss a window that fits; it is kept as it is, so the matches are
//! Lucene's.
//!
//! Only phrases with a slop come here: slop 0 is an exact phrase, verified
//! by its offsets, as Lucene uses its exact matcher for it.

/// One query position's walker over its term's positions in the document.
#[derive(Debug, Clone, Copy)]
struct Walker {
    /// The query position: the order Lucene breaks ties in.
    ord: usize,
    /// Which list of positions the walker reads.
    list: usize,
    /// The query position's offset in the phrase.
    offset: i64,
    /// Index of the current position in the list.
    at: usize,
    /// The current position less the offset.
    phrase_position: i64,
    /// Index of the walker's repeat group, or `None` for a term the phrase
    /// holds once.
    group: Option<usize>,
}

/// A sloppy phrase match counter, reused across documents so a document
/// allocates nothing once the phrase's first has sized it.
#[derive(Debug, Default)]
pub(crate) struct SloppyMatcher {
    walkers: Vec<Walker>,
    /// Whether each walker is in the queue (all but the one popped).
    queued: Vec<bool>,
    /// The walkers of each repeated term, in ascending offset.
    groups: Vec<Vec<usize>>,
    /// The largest phrase position any walker has reached.
    end: i64,
}

impl SloppyMatcher {
    /// The matches of a phrase with `slop` in one document, and its sloppy
    /// frequency (the sum of the matches' weights). `positions(l)` is list
    /// `l`'s ascending positions, `list_at[q]` the list query position `q`
    /// reads, and `offsets[q]` its offset. Every list must be non-empty: the
    /// document holds every term of the phrase. With `first_only` the walk
    /// stops at the first match, all a filter or a count needs.
    pub(crate) fn matches<'a>(
        &mut self,
        positions: impl Fn(usize) -> &'a [u32],
        list_at: &[usize],
        offsets: &[u32],
        slop: u32,
        first_only: bool,
    ) -> (u32, f32) {
        debug_assert_eq!(list_at.len(), offsets.len());
        debug_assert!(list_at.len() >= 2, "a phrase has two or more positions");
        if !self.init(&positions, list_at, offsets) {
            return (0, 0.0);
        }
        let slop = i64::from(slop);
        let (mut count, mut freq) = (0u32, 0.0f32);
        while let Some(length) = self.next_match(&positions, slop) {
            count += 1;
            freq += sloppy_weight(length);
            if first_only {
                break;
            }
        }
        (count, freq)
    }

    /// Place every walker on its first position, the `j`-th repeat of a term
    /// `j` positions in; `false` when a repeat runs out of positions first,
    /// so the document cannot match.
    fn init<'a>(
        &mut self,
        positions: &impl Fn(usize) -> &'a [u32],
        list_at: &[usize],
        offsets: &[u32],
    ) -> bool {
        self.walkers.clear();
        self.groups.clear();
        for (ord, (&list, &offset)) in list_at.iter().zip(offsets).enumerate() {
            let group = match list_at[..ord].iter().position(|&l| l == list) {
                // The term's first walker, earlier in the query, founded the group.
                Some(first) => {
                    let g = match self.walkers[first].group {
                        Some(g) => g,
                        None => {
                            self.groups.push(vec![first]);
                            let g = self.groups.len() - 1;
                            self.walkers[first].group = Some(g);
                            g
                        }
                    };
                    self.groups[g].push(ord);
                    Some(g)
                }
                None => None,
            };
            let offset = i64::from(offset);
            self.walkers.push(Walker {
                ord,
                list,
                offset,
                at: 0,
                phrase_position: i64::from(positions(list)[0]) - offset,
                group,
            });
        }
        // Offsets ascend with the query position, so each group is already
        // in ascending offset; its `j`-th walker starts `j` positions in.
        for g in 0..self.groups.len() {
            for j in 1..self.groups[g].len() {
                let w = self.groups[g][j];
                let list = positions(self.walkers[w].list);
                if j >= list.len() {
                    return false;
                }
                let walker = &mut self.walkers[w];
                walker.at = j;
                walker.phrase_position = i64::from(list[j]) - walker.offset;
            }
        }
        self.end = self
            .walkers
            .iter()
            .map(|w| w.phrase_position)
            .max()
            .unwrap_or(0);
        self.queued.clear();
        self.queued.resize(self.walkers.len(), true);
        true
    }

    /// The next match's length, or `None` once the walk is over: Lucene's
    /// `nextMatch`.
    fn next_match<'a>(
        &mut self,
        positions: &impl Fn(usize) -> &'a [u32],
        slop: i64,
    ) -> Option<i64> {
        let mut popped = self.pop()?;
        let mut length = self.end - self.walkers[popped].phrase_position;
        let mut next = self.walkers[self.top()?].phrase_position;
        while self.advance(popped, positions) {
            if self.walkers[popped].group.is_some() && !self.part_repeats(popped, positions) {
                break;
            }
            if self.walkers[popped].phrase_position > next {
                // Done shortening this match: requeue, and report it if it fits.
                self.queued[popped] = true;
                if length <= slop {
                    return Some(length);
                }
                popped = self.pop()?;
                next = self.walkers[self.top()?].phrase_position;
                length = self.end - self.walkers[popped].phrase_position;
            } else {
                length = length.min(self.end - self.walkers[popped].phrase_position);
            }
        }
        // A walker ran out: the walk ends, with this last match if it fits.
        self.queued.iter_mut().for_each(|q| *q = false);
        (length <= slop).then_some(length)
    }

    /// Move walker `w` to its next position; `false` when it has none.
    fn advance<'a>(&mut self, w: usize, positions: &impl Fn(usize) -> &'a [u32]) -> bool {
        let walker = &mut self.walkers[w];
        let list = positions(walker.list);
        if walker.at + 1 >= list.len() {
            return false;
        }
        walker.at += 1;
        walker.phrase_position = i64::from(list[walker.at]) - walker.offset;
        self.end = self.end.max(walker.phrase_position);
        true
    }

    /// After walker `w` moved, advance whichever of two repeats of its term
    /// share a document position, the one with the smaller phrase position
    /// (so the larger offset, since the two share position + offset), until
    /// no two do; `false` when one runs out. Lucene's `advanceRpts`. The queue
    /// here is scanned, not a heap, so a queued walker that moves needs no
    /// re-queueing.
    fn part_repeats<'a>(&mut self, mut w: usize, positions: &impl Fn(usize) -> &'a [u32]) -> bool {
        let Some(g) = self.walkers[w].group else {
            return true;
        };
        while let Some(other) = self.collision(g, w) {
            w = self.lesser(w, other);
            if !self.advance(w, positions) {
                return false;
            }
        }
        true
    }

    /// Another walker of group `g` at walker `w`'s document position.
    fn collision(&self, g: usize, w: usize) -> Option<usize> {
        let at = self.walkers[w].phrase_position + self.walkers[w].offset;
        self.groups[g]
            .iter()
            .copied()
            .find(|&o| o != w && self.walkers[o].phrase_position + self.walkers[o].offset == at)
    }

    /// Of two colliding repeats, the one Lucene advances: the smaller phrase
    /// position, then the smaller offset (Lucene's `lesser`, which compares
    /// position and offset only).
    fn lesser(&self, a: usize, b: usize) -> usize {
        let (wa, wb) = (&self.walkers[a], &self.walkers[b]);
        match (wa.phrase_position, wa.offset) < (wb.phrase_position, wb.offset) {
            true => a,
            false => b,
        }
    }

    /// The queued walker that comes first in Lucene's phrase queue: the
    /// smallest phrase position, then the smallest offset, then the earliest
    /// query position.
    fn top(&self) -> Option<usize> {
        (0..self.walkers.len())
            .filter(|&w| self.queued[w])
            .min_by_key(|&w| {
                let walker = &self.walkers[w];
                (walker.phrase_position, walker.offset, walker.ord)
            })
    }

    /// Take [`Self::top`] off the queue.
    fn pop(&mut self) -> Option<usize> {
        let w = self.top()?;
        self.queued[w] = false;
        Some(w)
    }
}

/// A match's weight in the sloppy frequency: `1 / (1 + match length)`,
/// Lucene's `sloppyWeight`.
fn sloppy_weight(length: i64) -> f32 {
    1.0 / (1.0 + length as f32)
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::*;

    /// Most words a generated document holds.
    const MAX_DOC_WORDS: usize = 24;
    /// Distinct words generated documents and phrases draw from.
    const VOCAB: usize = 4;
    /// Largest slop generated.
    const MAX_SLOP: u32 = 4;
    /// Tolerance on a summed sloppy frequency.
    const FREQ_TOLERANCE: f32 = 1e-5;

    /// Sloppy phrases repeating a term, with the frequency Lucene 10.6.1's
    /// sloppy matcher gives each in its document (`phraseFreq` in its score
    /// explanation): document, phrase, slop, frequency.
    const LUCENE_REPEATED_TERM_FREQS: [(&str, &str, u32, f32); 8] = [
        ("a a a", "a a", 1, 2.0),
        ("a a a a", "a a", 1, 3.0),
        ("a b a a", "a b a", 2, 4.0 / 3.0),
        ("a a a b", "a a b", 1, 1.5),
        ("b a b b a", "a b a b", 3, 7.0 / 12.0),
        ("a b a b a", "a b a b", 2, 4.0 / 3.0),
        ("a b a b a", "a b a", 1, 2.0),
        ("a a b a", "a a b", 2, 4.0 / 3.0),
    ];

    /// A phrase repeating a term matches as Lucene's sloppy matcher matches
    /// it, which of two colliding repeats it advances included: checked
    /// against the frequencies Lucene gives, not against this matcher.
    #[test]
    fn repeated_terms_match_with_lucene_s_frequencies() {
        let ids = |text: &str| -> Vec<usize> {
            text.split(' ')
                .map(|w| usize::from(w.as_bytes()[0] - b'a'))
                .collect()
        };
        for (doc, phrase, slop, want) in LUCENE_REPEATED_TERM_FREQS {
            let (_, freq) = run(&ids(doc), &ids(phrase), slop, false).expect(doc);
            assert!(
                (freq - want).abs() < FREQ_TOLERANCE,
                "\"{phrase}\"~{slop} in \"{doc}\": {freq}, Lucene {want}"
            );
        }
    }

    /// Match a phrase of `terms` (offsets `0..n`) in `doc`, whose words are
    /// term ids: `None` when the document lacks a term.
    fn run(doc: &[usize], terms: &[usize], slop: u32, first_only: bool) -> Option<(u32, f32)> {
        let mut distinct: Vec<usize> = Vec::new();
        let list_at: Vec<usize> = terms
            .iter()
            .map(|t| match distinct.iter().position(|d| d == t) {
                Some(i) => i,
                None => {
                    distinct.push(*t);
                    distinct.len() - 1
                }
            })
            .collect();
        let lists: Vec<Vec<u32>> = distinct
            .iter()
            .map(|t| {
                (0..doc.len() as u32)
                    .filter(|&p| doc[p as usize] == *t)
                    .collect()
            })
            .collect();
        if lists.iter().any(Vec::is_empty) {
            return None;
        }
        let offsets: Vec<u32> = (0..terms.len() as u32).collect();
        Some(SloppyMatcher::default().matches(|l| &lists[l], &list_at, &offsets, slop, first_only))
    }

    /// Whether some choice of distinct positions, one per query position,
    /// spans at most `slop` in phrase positions: what a sloppy phrase means,
    /// by brute force.
    fn any_window(doc: &[usize], terms: &[usize], slop: u32) -> bool {
        fn go(doc: &[usize], terms: &[usize], q: usize, used: &mut Vec<usize>, slop: i64) -> bool {
            if q == terms.len() {
                let phrase: Vec<i64> = used
                    .iter()
                    .enumerate()
                    .map(|(q, &p)| p as i64 - q as i64)
                    .collect();
                let (lo, hi) = (phrase.iter().min(), phrase.iter().max());
                return hi.zip(lo).is_some_and(|(hi, lo)| hi - lo <= slop);
            }
            (0..doc.len()).any(|p| {
                if doc[p] != terms[q] || used.contains(&p) {
                    return false;
                }
                used.push(p);
                let found = go(doc, terms, q + 1, used, slop);
                used.pop();
                found
            })
        }
        go(doc, terms, 0, &mut Vec::new(), i64::from(slop))
    }

    #[test]
    fn two_words_match_within_the_slop_in_either_order() {
        // failed = 0, order = 1, other = 2.
        let phrase = [0, 1];
        for (doc, slop, matches) in [
            (vec![0, 1], 0, true),
            (vec![0, 2, 1], 0, false),
            (vec![0, 2, 1], 1, true),
            (vec![0, 2, 2, 2, 1], 2, false),
            (vec![0, 2, 2, 1], 2, true),
            // Reversed: phrase positions p and p - 2, two apart.
            (vec![1, 0], 1, false),
            (vec![1, 0], 2, true),
            (vec![1, 2, 0], 2, false),
            (vec![1, 2, 0], 3, true),
        ] {
            let (count, _) = run(&doc, &phrase, slop, false).expect("both words present");
            assert_eq!(count > 0, matches, "doc {doc:?} slop {slop}");
        }
    }

    /// The counter-example to bounding a sloppy frequency by the rarest
    /// member's tf: `a` at 1 and 3, `b` at 2, `"a b"~2`. Lucene finds both
    /// `a b` (length 0) and `b a` (length 2), a frequency of `1 + 1/3` while
    /// `b` occurs once.
    #[test]
    fn a_sloppy_frequency_can_pass_the_rarest_members_tf() {
        let (count, freq) = run(&[2, 0, 1, 0], &[0, 1], 2, false).expect("present");
        assert_eq!(count, 2);
        assert!(
            (freq - (1.0 + 1.0 / 3.0)).abs() < FREQ_TOLERANCE,
            "freq {freq}"
        );
    }

    #[test]
    fn exact_matches_weigh_one_each() {
        let (count, freq) = run(&[0, 1, 2, 0, 1], &[0, 1], 1, false).expect("present");
        assert_eq!(count, 2);
        assert!((freq - 2.0).abs() < FREQ_TOLERANCE, "freq {freq}");
    }

    #[test]
    fn a_repeated_word_needs_two_distinct_positions() {
        // "a a"~1 over one `a` cannot match: both walkers need their own.
        assert_eq!(run(&[0], &[0, 0], 1, false).map(|r| r.0), Some(0));
        assert_eq!(run(&[0, 1, 0], &[0, 0], 0, false).map(|r| r.0), Some(0));
        assert!(run(&[0, 1, 0], &[0, 0], 1, false).expect("present").0 > 0);
        assert!(run(&[0, 0], &[0, 0], 0, false).expect("present").0 > 0);
    }

    #[test]
    fn first_only_stops_at_one_match() {
        assert_eq!(
            run(&[0, 1, 0, 1, 0, 1], &[0, 1], 0, true).map(|r| r.0),
            Some(1)
        );
    }

    proptest! {
        /// A document matches exactly when some window fits the slop, for
        /// phrases of two to four distinct words, in any order. (With a
        /// repeated word Lucene's walk is a heuristic that can miss a window;
        /// those cases are pinned by hand above and checked against Lucene
        /// itself.)
        #[test]
        fn matches_when_and_only_when_a_window_fits(
            doc in prop::collection::vec(0..VOCAB, 1..MAX_DOC_WORDS),
            terms in prop::sample::subsequence((0..VOCAB).collect::<Vec<_>>(), 2..=VOCAB)
                .prop_shuffle(),
            slop in 0..=MAX_SLOP,
        ) {
            if let Some((count, freq)) = run(&doc, &terms, slop, false) {
                prop_assert_eq!(count > 0, any_window(&doc, &terms, slop));
                prop_assert_eq!(count > 0, freq > 0.0);
                let (first, _) = run(&doc, &terms, slop, true).expect("present");
                prop_assert_eq!(first, u32::from(count > 0));
            }
        }
    }
}
