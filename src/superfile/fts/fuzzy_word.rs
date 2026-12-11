// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! A word within an edit distance of a target, in lowercased log text, that
//! the `split_by_non_alpha` dictionary answers: whether some word of
//! `lower(text)` split at every character outside `[a-z0-9]` is at most
//! `max_edits` insertions, deletions or substitutions of characters away from
//! the target, as `levenshtein` counts them.
//!
//! ## Why the dictionary answers it
//!
//! The words are runs of `[a-z0-9]` in the lowercased text. In it those come
//! from ASCII letters and digits, the Kelvin sign (lowercased to `k`) and a
//! dotted capital I (lowercased to `i` and a combining dot), every one a token
//! character under `split_by_non_alpha`, which splits only at ASCII bytes
//! outside `[A-Za-z0-9]`. So a word lies inside one token, and the words of
//! the text are the words of its tokens' lowercases. A term is its token with
//! `A`-`Z` and the Kelvin sign folded, whose lowercase is the token's: the
//! words of a row's text are the words of its terms' lowercases, and a row
//! matches exactly when one of its terms does.
//!
//! The one exception is a token longer than the tokenizer's cut length,
//! indexed as consecutive pieces: a word may run across a cut. A row holding a
//! piece of the cut length is therefore doubtful, and is checked against its
//! text.

/// The separator between a needle's edit bound and its target.
const NEEDLE_SEPARATOR: char = ':';

/// A target word and the most edits a word may be from it (see the module
/// docs).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) struct FuzzyWord {
    target: Vec<char>,
    max_edits: usize,
}

impl FuzzyWord {
    /// Words within `max_edits` of `target`; `None` when an empty word would be
    /// (`max_edits` at least the target's length), as the text's words are
    /// never empty while a split of it may yield an empty piece.
    pub(crate) fn new(target: &str, max_edits: usize) -> Option<Self> {
        let target: Vec<char> = target.chars().collect();
        (max_edits < target.len()).then_some(Self { target, max_edits })
    }

    /// The fuzzy word a [`Self::source`] spells.
    pub(crate) fn parse(needle: &str) -> Option<Self> {
        let (edits, target) = needle.split_once(NEEDLE_SEPARATOR)?;
        Self::new(target, edits.parse().ok()?)
    }

    /// The fuzzy word in one canonical spelling, as a key for its rows.
    pub(crate) fn source(&self) -> String {
        let target: String = self.target.iter().collect();
        format!("{}{NEEDLE_SEPARATOR}{target}", self.max_edits)
    }

    /// The target word.
    pub(crate) fn target(&self) -> String {
        self.target.iter().collect()
    }

    /// The most edits a word may be from the target.
    pub(crate) fn max_edits(&self) -> usize {
        self.max_edits
    }

    /// Whether a word of `text`'s lowercase is within the edits of the target.
    pub(crate) fn matches_text(&self, text: &str) -> bool {
        text.to_lowercase()
            .split(|c: char| !(c.is_ascii_lowercase() || c.is_ascii_digit()))
            .any(|word| !word.is_empty() && self.within(word))
    }

    /// Whether a word of one indexed term, read as the token's lowercase, is
    /// within the edits of the target (see the module docs).
    pub(crate) fn matches_term(&self, term: &str) -> bool {
        self.matches_text(term)
    }

    /// Whether `word` is within the edits of the target: the edit distance by
    /// characters, ruled out first by the lengths when they differ by more.
    fn within(&self, word: &str) -> bool {
        let word: Vec<char> = word.chars().collect();
        if word.len().abs_diff(self.target.len()) > self.max_edits {
            return false;
        }
        // One row of the edit-distance table at a time: `row[j]` is the
        // distance between the word's prefix read so far and the target's
        // first `j` characters.
        let mut row: Vec<usize> = (0..=self.target.len()).collect();
        for (i, &w) in word.iter().enumerate() {
            let mut diagonal = row[0];
            row[0] = i + 1;
            let mut least = row[0];
            for (j, &t) in self.target.iter().enumerate() {
                let above = row[j + 1];
                row[j + 1] = (diagonal + usize::from(w != t))
                    .min(above + 1)
                    .min(row[j] + 1);
                diagonal = above;
                least = least.min(row[j + 1]);
            }
            // Every later distance is at least this row's least.
            if least > self.max_edits {
                return false;
            }
        }
        row[self.target.len()] <= self.max_edits
    }
}

#[cfg(test)]
mod tests {
    use datafusion::common::utils::datafusion_strsim::levenshtein;

    use super::*;

    /// Words for the distance test: the target, near and far spellings, and
    /// lengths around it.
    const WORDS: [&str; 12] = [
        "connection",
        "conection",
        "connectoin",
        "connections",
        "konnection",
        "connect",
        "c",
        "",
        "disconnection",
        "connectionz9",
        "xonnectiox",
        "cnnctn",
    ];

    /// The bounded distance agrees with `levenshtein` at every bound.
    #[test]
    fn within_agrees_with_levenshtein() {
        for max_edits in 0..4 {
            let fuzzy = FuzzyWord::new("connection", max_edits).expect("a bound under the length");
            for word in WORDS {
                assert_eq!(
                    fuzzy.within(word),
                    levenshtein(word, "connection") <= max_edits,
                    "{word} within {max_edits}"
                );
            }
        }
    }

    /// The text's words are its lowercase's runs of letters and digits: a
    /// capital, a dotted capital I and the Kelvin sign lowercase into them, and
    /// any other character, a non-ASCII letter included, splits them.
    #[test]
    fn the_words_are_the_lowercased_runs_of_letters_and_digits() {
        let fuzzy = FuzzyWord::new("connection", 1).expect("bound");
        for (text, matches) in [
            ("CONNECTION refused", true),
            ("send_conection", true),
            ("éconnection", true),
            ("connectionéx", true),
            ("İconnection", true),
            ("\u{212A}onnection", true),
            ("xxconnection", false),
            ("conn ection", false),
            ("", false),
        ] {
            assert_eq!(fuzzy.matches_text(text), matches, "{text}");
        }
    }

    /// A needle round-trips through its spelling, and a bound that would admit
    /// an empty word is refused.
    #[test]
    fn a_needle_round_trips_and_an_empty_word_bound_is_refused() {
        let fuzzy = FuzzyWord::new("connection", 2).expect("bound");
        assert_eq!(FuzzyWord::parse(&fuzzy.source()), Some(fuzzy));
        assert_eq!(FuzzyWord::new("ab", 2), None);
        assert_eq!(FuzzyWord::parse("x"), None);
        assert_eq!(FuzzyWord::parse("one:connection"), None);
    }
}
