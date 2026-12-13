// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! A fuzzy term, `word~N` in a query: the indexed terms within `N` edits of
//! a target, as Lucene's `FuzzyQuery` finds and weighs them with its
//! defaults.
//!
//! - **Edits** are counted in Unicode code points, a transposition of two
//!   adjacent ones counting as one edit (`transpositions = true`), the
//!   distance Lucene's Levenshtein automata accept: the optimal string
//!   alignment distance. No prefix is required (`prefixLength = 0`), and
//!   `N` is at most [`MAX_EDITS`].
//! - **Boost.** A term `ed` edits away weighs
//!   `1 − ed / min(len(term), len(target))`, so the target itself weighs 1.
//! - **Cap.** At most [`MAX_EXPANSIONS`] terms, the highest boosts, a tie
//!   keeping the lower term in byte order: Lucene's top-terms rewrite.
//!
//! Unlike [`super::fuzzy_word::FuzzyWord`] (`__word_within`, which reads the
//! words inside a term's lowercase with plain Levenshtein and keeps every
//! match), a fuzzy term compares whole terms, as Lucene compares indexed
//! terms.

/// Most edits a fuzzy term allows: the largest distance Lucene's Levenshtein
/// automata support, which its query parser caps `word~N` at.
pub(crate) const MAX_EDITS: u32 = 2;

/// Most terms a fuzzy term expands to: `FuzzyQuery.defaultMaxExpansions`.
pub(crate) const MAX_EXPANSIONS: usize = 50;

/// Edits `word~` means with no number: `FuzzyQuery.defaultMaxEdits`.
pub(crate) const DEFAULT_EDITS: u32 = 2;

/// A target and the edits a term may be from it.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) struct FuzzyTerm {
    target: Vec<char>,
    max_edits: u32,
}

impl FuzzyTerm {
    /// Terms within `max_edits` (capped at [`MAX_EDITS`]) of `target`.
    pub(crate) fn new(target: &str, max_edits: u32) -> Self {
        Self {
            target: target.chars().collect(),
            max_edits: max_edits.min(MAX_EDITS),
        }
    }

    /// The fuzzy term a query's `word~` number spells, as Lucene's classic
    /// query parser reads it: no number is [`DEFAULT_EDITS`]; a whole number
    /// is that many edits, capped at [`MAX_EDITS`]; a fraction below 1 is the
    /// legacy minimum similarity, converted by [`edits_for_similarity`].
    /// Lucene rejects a fraction of 1 or more (`~1.5`); the query parsers
    /// here have no error to give, so its whole part is taken instead.
    pub(crate) fn from_query(target: &str, number: Option<f64>) -> Self {
        let edits = match number {
            None => DEFAULT_EDITS,
            Some(n) if n >= 1.0 => n as u32,
            Some(similarity) => edits_for_similarity(similarity, target.chars().count()),
        };
        Self::new(target, edits)
    }

    /// The target term.
    #[cfg(test)]
    pub(crate) fn target(&self) -> String {
        self.target.iter().collect()
    }

    /// The most edits a term may be from the target.
    #[cfg(test)]
    pub(crate) fn max_edits(&self) -> u32 {
        self.max_edits
    }

    /// `term`'s edits from the target, or `None` past the bound.
    pub(crate) fn edits(&self, term: &str) -> Option<u32> {
        let term: Vec<char> = term.chars().collect();
        osa_within(&self.target, &term, self.max_edits)
    }

    /// The weight a term `edits` away from the target scores with, Lucene's
    /// fuzzy boost.
    pub(crate) fn boost(&self, term: &str, edits: u32) -> f32 {
        let shorter = term.chars().count().min(self.target.len());
        match shorter {
            0 => 0.0,
            n => 1.0 - edits as f32 / n as f32,
        }
    }

    /// The terms Lucene's rewrite keeps from `candidates` (each with its
    /// edits): the [`MAX_EXPANSIONS`] highest boosts, a tie keeping the
    /// lower term. Returned with their boosts, highest first.
    pub(crate) fn top_terms(
        &self,
        candidates: impl IntoIterator<Item = (String, u32)>,
    ) -> Vec<(String, f32)> {
        let mut scored: Vec<(String, f32)> = candidates
            .into_iter()
            .map(|(term, edits)| {
                let boost = self.boost(&term, edits);
                (term, boost)
            })
            .collect();
        scored.sort_by(|a, b| {
            b.1.total_cmp(&a.1)
                .then_with(|| a.0.as_bytes().cmp(b.0.as_bytes()))
        });
        scored.dedup_by(|a, b| a.0 == b.0);
        scored.truncate(MAX_EXPANSIONS);
        scored
    }
}

/// Lucene's `FuzzyQuery.floatToEdits`: the edits a legacy minimum similarity
/// below 1 stands for over a term of `len` code points, capped at
/// [`MAX_EDITS`].
pub(crate) fn edits_for_similarity(similarity: f64, len: usize) -> u32 {
    // Lucene parses the number as a Java `float` and widens it to `double`
    // here, so `0.8` is 0.800000011920929 and `(1 - 0.8) × 10` truncates
    // to 1, not 2. The same rounding gives the same edits.
    let similarity = f64::from(similarity as f32);
    if similarity >= 1.0 {
        return (similarity as u32).min(MAX_EDITS);
    }
    if similarity == 0.0 {
        return 0;
    }
    (((1.0 - similarity) * len as f64) as u32).min(MAX_EDITS)
}

/// The optimal string alignment distance between `a` and `b` (Levenshtein
/// with a transposition of two adjacent characters counting as one edit),
/// or `None` once it must pass `bound`: each row's smallest cell is a lower
/// bound on the distance, so the walk stops as soon as one passes.
fn osa_within(a: &[char], b: &[char], bound: u32) -> Option<u32> {
    let bound = bound as usize;
    if a.len().abs_diff(b.len()) > bound {
        return None;
    }
    let width = b.len() + 1;
    // Three rows: two back for a transposition, one back, and the current.
    let mut two_back = vec![0usize; width];
    let mut one_back: Vec<usize> = (0..width).collect();
    let mut row = vec![0usize; width];
    for i in 1..=a.len() {
        row[0] = i;
        let mut smallest = row[0];
        for j in 1..width {
            let substitution = usize::from(a[i - 1] != b[j - 1]);
            let mut cell = (one_back[j] + 1)
                .min(row[j - 1] + 1)
                .min(one_back[j - 1] + substitution);
            if i > 1 && j > 1 && a[i - 1] == b[j - 2] && a[i - 2] == b[j - 1] {
                cell = cell.min(two_back[j - 2] + 1);
            }
            row[j] = cell;
            smallest = smallest.min(cell);
        }
        if smallest > bound {
            return None;
        }
        (two_back, one_back, row) = (one_back, row, two_back);
    }
    let distance = one_back[b.len()];
    (distance <= bound).then_some(distance as u32)
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::*;

    /// Tolerance on a boost compared with its formula.
    const BOOST_TOLERANCE: f32 = 1e-6;

    /// The unbounded optimal string alignment distance, by the textbook
    /// table, for the bounded walk to agree with.
    fn osa(a: &[char], b: &[char]) -> usize {
        let mut d = vec![vec![0usize; b.len() + 1]; a.len() + 1];
        for (i, row) in d.iter_mut().enumerate() {
            row[0] = i;
        }
        for (j, cell) in d[0].iter_mut().enumerate() {
            *cell = j;
        }
        for i in 1..=a.len() {
            for j in 1..=b.len() {
                let cost = usize::from(a[i - 1] != b[j - 1]);
                d[i][j] = (d[i - 1][j] + 1)
                    .min(d[i][j - 1] + 1)
                    .min(d[i - 1][j - 1] + cost);
                if i > 1 && j > 1 && a[i - 1] == b[j - 2] && a[i - 2] == b[j - 1] {
                    d[i][j] = d[i][j].min(d[i - 2][j - 2] + 1);
                }
            }
        }
        d[a.len()][b.len()]
    }

    #[test]
    fn edits_count_a_transposition_once_and_stop_at_the_bound() {
        let f = FuzzyTerm::new("connection", 2);
        assert_eq!(f.edits("connection"), Some(0));
        assert_eq!(f.edits("conection"), Some(1));
        assert_eq!(
            f.edits("connetcion"),
            Some(1),
            "a transposition is one edit"
        );
        assert_eq!(f.edits("connections"), Some(1));
        assert_eq!(f.edits("conecton"), Some(2));
        assert_eq!(f.edits("collection"), Some(2));
        assert_eq!(f.edits("correction"), Some(2));
        assert_eq!(f.edits("conversion"), None);
        assert_eq!(f.edits("con"), None);
        // Code points, not bytes: `é` for `e` is one edit.
        assert_eq!(FuzzyTerm::new("café", 1).edits("cafe"), Some(1));
    }

    #[test]
    fn the_query_number_is_read_as_lucenes_parser_reads_it() {
        assert_eq!(FuzzyTerm::from_query("connection", None).max_edits(), 2);
        assert_eq!(
            FuzzyTerm::from_query("connection", Some(1.0)).max_edits(),
            1
        );
        assert_eq!(
            FuzzyTerm::from_query("connection", Some(1.9)).max_edits(),
            1
        );
        assert_eq!(
            FuzzyTerm::from_query("connection", Some(5.0)).max_edits(),
            2
        );
        assert_eq!(
            FuzzyTerm::from_query("connection", Some(0.0)).max_edits(),
            0
        );
        // Legacy similarity, as Lucene's float arithmetic gives it:
        // (1 - 0.75) × 10 = 2.5, so 2 edits; (1 - 0.8f) × 10 = 1.9999998, so 1;
        // (1 - 0.95) × 10 = 0.5, so 0.
        assert_eq!(
            FuzzyTerm::from_query("connection", Some(0.75)).max_edits(),
            2
        );
        assert_eq!(
            FuzzyTerm::from_query("connection", Some(0.8)).max_edits(),
            1
        );
        assert_eq!(
            FuzzyTerm::from_query("connection", Some(0.95)).max_edits(),
            0
        );
    }

    #[test]
    fn boosts_fall_with_edits_over_the_shorter_term() {
        let f = FuzzyTerm::new("connection", 2);
        assert!((f.boost("connection", 0) - 1.0).abs() < BOOST_TOLERANCE);
        assert!((f.boost("conection", 1) - (1.0 - 1.0 / 9.0)).abs() < BOOST_TOLERANCE);
        assert!((f.boost("connections", 1) - 0.9).abs() < BOOST_TOLERANCE);
    }

    #[test]
    fn top_terms_keep_the_highest_boosts_and_the_lower_term_on_a_tie() {
        let f = FuzzyTerm::new("abcde", 2);
        let mut candidates: Vec<(String, u32)> = vec![("abcde".into(), 0)];
        // Many terms one substitution away tie at one boost; more than the cap.
        for c in 'a'..='z' {
            for at in 0..5 {
                let mut t: Vec<char> = "abcde".chars().collect();
                if t[at] != c {
                    t[at] = c;
                    candidates.push((t.into_iter().collect(), 1));
                }
            }
        }
        candidates.push(("zzcde".into(), 2));
        let kept = f.top_terms(candidates.clone());
        assert_eq!(kept.len(), MAX_EXPANSIONS);
        assert_eq!(kept[0].0, "abcde");
        let ties: Vec<&String> = kept[1..].iter().map(|k| &k.0).collect();
        let mut lowest: Vec<String> = candidates
            .iter()
            .filter(|c| c.1 == 1)
            .map(|c| c.0.clone())
            .collect();
        lowest.sort();
        assert_eq!(
            ties,
            lowest.iter().take(MAX_EXPANSIONS - 1).collect::<Vec<_>>()
        );
        assert!(
            !kept.iter().any(|k| k.0 == "zzcde"),
            "two edits lose to one"
        );
    }

    proptest! {
        /// The bounded walk agrees with the full table: the distance where it
        /// is within the bound, `None` past it.
        #[test]
        fn bounded_distance_agrees_with_the_full_table(
            a in "[abc]{0,7}",
            b in "[abc]{0,7}",
            bound in 0u32..=MAX_EDITS,
        ) {
            let (a, b): (Vec<char>, Vec<char>) = (a.chars().collect(), b.chars().collect());
            let full = osa(&a, &b);
            let got = osa_within(&a, &b, bound);
            prop_assert_eq!(got, (full <= bound as usize).then_some(full as u32));
        }
    }
}
