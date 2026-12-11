// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! A regular expression over lowercased log text that the
//! `split_by_non_alpha` dictionary answers: `regexp_like(lower(col), p)` with
//! `p` a run of lowercase ASCII letters and digits (literals or classes of
//! them), optionally bounded on the left by `(^|[^a-z0-9])` and on the right
//! by `([^a-z0-9]|$)`, such as `(^|[^a-z0-9])charg` (a word starting with
//! `charg`), `tion([^a-z0-9]|$)` (a word ending with `tion`) or
//! `(^|[^a-z0-9])c[a-z0-9]che([^a-z0-9]|$)` (a whole word).
//!
//! ## Why the dictionary answers it
//!
//! The pattern's core matches only characters in `[a-z0-9]`. In the
//! lowercased text those come from ASCII letters and digits, the Kelvin sign
//! (lowercased to `k`) and a dotted capital I (lowercased to `i` and a
//! combining dot); every one of them is a token character under
//! `split_by_non_alpha`, which splits only at ASCII bytes outside
//! `[A-Za-z0-9]`. So a match's core lies inside one token. The boundary class
//! is every character outside `[a-z0-9]`: the byte before a token (a
//! separator) and the start of the text both satisfy the left bound, and the
//! byte after a token and the end of the text the right. Matching the pattern
//! against a term's own lowercase, with the term's start and end as `^` and
//! `$`, therefore finds exactly the tokens a match lies in. The term is the
//! token with `A`-`Z` and the Kelvin sign folded, and lowercasing it gives the
//! token's lowercase: the one character whose lowercase depends on its
//! neighbours, a final sigma, lowercases to a character outside `[a-z0-9]`
//! either way, which the boundary class holds.
//!
//! The one exception is a token longer than the tokenizer's cut length,
//! indexed as consecutive pieces: a piece after a cut starts mid-word, and a
//! match may run across a cut. A row holding a piece of the cut length is
//! therefore doubtful, and is checked against its text.

/// Lowercase ASCII letters, one bit each from bit 0; digits follow.
const LETTERS: u32 = 26;
/// ASCII digits, one bit each after the letters.
const DIGITS: u32 = 10;
/// Every character a core position may match: the letters and the digits.
const ALL_CHARS: u64 = (1 << (LETTERS + DIGITS)) - 1;
/// The left bound, `(^|[^a-z0-9])`, in the spellings accepted.
const LEFT_BOUNDS: [&str; 4] = [
    "(^|[^a-z0-9])",
    "(?:^|[^a-z0-9])",
    "([^a-z0-9]|^)",
    "(?:[^a-z0-9]|^)",
];
/// The right bound, `([^a-z0-9]|$)`, in the spellings accepted.
const RIGHT_BOUNDS: [&str; 4] = [
    "([^a-z0-9]|$)",
    "(?:[^a-z0-9]|$)",
    "($|[^a-z0-9])",
    "(?:$|[^a-z0-9])",
];

/// A parsed pattern (see the module docs).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) struct WordPattern {
    /// Whether the match must start a word.
    left: bool,
    /// Whether the match must end a word.
    right: bool,
    /// Each core position's characters, a bit per `[a-z0-9]` character.
    core: Vec<u64>,
}

/// The bit of `byte` among `[a-z0-9]`, or `None` for any other byte.
fn char_bit(byte: u8) -> Option<u64> {
    match byte {
        b'a'..=b'z' => Some(1 << (byte - b'a')),
        b'0'..=b'9' => Some(1 << (LETTERS + u32::from(byte - b'0'))),
        _ => None,
    }
}

/// The characters of a bracket class's inside, `a-z0-9` or `aeiou`: lowercase
/// letters, digits and ranges of them. `None` for anything else, a negation
/// or an empty class included.
fn class_bits(inside: &str) -> Option<u64> {
    let bytes = inside.as_bytes();
    let mut bits = 0u64;
    let mut at = 0;
    while at < bytes.len() {
        let from = bytes[at];
        char_bit(from)?;
        if bytes.get(at + 1) == Some(&b'-') && at + 2 < bytes.len() {
            let to = bytes[at + 2];
            char_bit(to)?;
            let same_kind = from.is_ascii_digit() == to.is_ascii_digit();
            if !same_kind || to < from {
                return None;
            }
            for byte in from..=to {
                bits |= char_bit(byte)?;
            }
            at += 3;
        } else {
            bits |= char_bit(from)?;
            at += 1;
        }
    }
    (bits != 0).then_some(bits)
}

impl WordPattern {
    /// `regex` as a word pattern, or `None` for any other expression.
    pub(crate) fn parse(regex: &str) -> Option<Self> {
        let (left, rest) = match LEFT_BOUNDS.iter().find_map(|b| regex.strip_prefix(b)) {
            Some(rest) => (true, rest),
            None => (false, regex),
        };
        let (right, core_text) = match RIGHT_BOUNDS.iter().find_map(|b| rest.strip_suffix(b)) {
            Some(core) => (true, core),
            None => (false, rest),
        };
        let mut core = Vec::new();
        let mut rest = core_text;
        while let Some(&first) = rest.as_bytes().first() {
            if first == b'[' {
                let close = rest.find(']')?;
                core.push(class_bits(&rest[1..close])?);
                rest = &rest[close + 1..];
            } else {
                core.push(char_bit(first)?);
                rest = &rest[1..];
            }
        }
        (!core.is_empty()).then_some(Self { left, right, core })
    }

    /// The pattern in one canonical spelling, as a key for its rows.
    pub(crate) fn source(&self) -> String {
        let mut out = String::new();
        if self.left {
            out.push_str(LEFT_BOUNDS[0]);
        }
        for &bits in &self.core {
            let chars: Vec<u8> = (b'a'..=b'z')
                .chain(b'0'..=b'9')
                .filter(|&byte| char_bit(byte).is_some_and(|bit| bits & bit != 0))
                .collect();
            match chars.as_slice() {
                [one] => out.push(char::from(*one)),
                _ if bits == ALL_CHARS => out.push_str("[a-z0-9]"),
                many => {
                    out.push('[');
                    out.extend(many.iter().map(|&byte| char::from(byte)));
                    out.push(']');
                }
            }
        }
        if self.right {
            out.push_str(RIGHT_BOUNDS[0]);
        }
        out
    }

    /// Whether the pattern matches inside lowercased `text`, its start and end
    /// standing for word bounds. Every core character is ASCII, so the match
    /// is byte by byte: a byte of a non-ASCII character is never one of them,
    /// and bounds a word as the character does.
    fn matches_lowered(&self, text: &str) -> bool {
        let bytes = text.as_bytes();
        let n = self.core.len();
        if bytes.len() < n {
            return false;
        }
        let in_word = |at: usize| char_bit(bytes[at]).is_some();
        (0..=bytes.len() - n).any(|start| {
            (!self.left || start == 0 || !in_word(start - 1))
                && (!self.right || start + n == bytes.len() || !in_word(start + n))
                && self
                    .core
                    .iter()
                    .zip(&bytes[start..start + n])
                    .all(|(&bits, &byte)| char_bit(byte).is_some_and(|bit| bits & bit != 0))
        })
    }

    /// The letters and digits every match starts with, on a pattern bounded to
    /// start a word whose core starts with single characters: `charg` for
    /// `(^|[^a-z0-9])charg`. `None` for any other pattern.
    ///
    /// A term of lowercase ASCII letters and digits holds no word bound inside
    /// it, so the pattern matches such a term only at its start: the term
    /// starts with this prefix. Other terms (a non-ASCII character, a piece of
    /// the cut length) may hold a match anywhere.
    pub(crate) fn word_prefix(&self) -> Option<String> {
        if !self.left {
            return None;
        }
        let prefix: String = self
            .core
            .iter()
            .map_while(|&bits| {
                (b'a'..=b'z')
                    .chain(b'0'..=b'9')
                    .find(|&byte| char_bit(byte) == Some(bits))
                    .map(char::from)
            })
            .collect();
        (!prefix.is_empty()).then_some(prefix)
    }

    /// Whether the pattern matches inside one indexed term, read as the token's
    /// lowercase (see the module docs).
    pub(crate) fn matches_term(&self, term: &str) -> bool {
        if term
            .bytes()
            .all(|byte| byte.is_ascii() && !byte.is_ascii_uppercase())
        {
            self.matches_lowered(term)
        } else {
            self.matches_lowered(&term.to_lowercase())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The accepted shapes parse, and their canonical spelling parses back to
    /// the same pattern.
    #[test]
    fn a_bounded_run_of_letters_and_digits_parses_and_round_trips() {
        for regex in [
            "(^|[^a-z0-9])charg",
            "tion([^a-z0-9]|$)",
            "(^|[^a-z0-9])c[a-z0-9]che([^a-z0-9]|$)",
            "(?:^|[^a-z0-9])k8s",
            "err[aeo]r",
        ] {
            let pattern = WordPattern::parse(regex).expect(regex);
            assert_eq!(
                WordPattern::parse(&pattern.source()),
                Some(pattern),
                "{regex}"
            );
        }
        assert_eq!(
            WordPattern::parse("(?:^|[^a-z0-9])c[0-9a-z]che")
                .expect("parse")
                .source(),
            "(^|[^a-z0-9])c[a-z0-9]che"
        );
    }

    /// Anything else is left to the row filter: a wildcard, a repeat, an
    /// anchor alone, a negated or wider class, a capital, an empty core.
    #[test]
    fn any_other_expression_is_refused() {
        for regex in [
            "",
            "(^|[^a-z0-9])",
            "char.e",
            "charg+",
            "charg*",
            "^charg",
            "charg$",
            "[^a-z]charg",
            "(^|[^a-z])charg",
            "c[a-z_]e",
            "c[^a]e",
            "Charg",
            "char|charg",
            "c[]e",
            "c[z-a]e",
            "c[a-9]e",
            "\\bcharg",
            "ch\\.rg",
        ] {
            assert_eq!(WordPattern::parse(regex), None, "{regex:?}");
        }
    }

    /// A term matches as its token would inside the lowercased text: the bounds
    /// fall at the term's ends and at its characters outside `[a-z0-9]`, and a
    /// non-ASCII capital lowercases first.
    #[test]
    fn a_term_matches_as_its_token_does_in_the_lowercased_text() {
        let starts = WordPattern::parse("(^|[^a-z0-9])charg").expect("parse");
        assert!(starts.matches_term("charge"));
        assert!(starts.matches_term("charg"));
        assert!(!starts.matches_term("recharge"));
        // A non-ASCII letter bounds a word in the lowercased text.
        assert!(starts.matches_term("écharge"));
        assert!(starts.matches_term("ÉCHARGE".to_lowercase().as_str()));
        assert!(starts.matches_term("Écharge"));
        // A dotted capital I lowercases to `i` and a combining dot.
        let ends_i = WordPattern::parse("x[a-z]i([^a-z0-9]|$)").expect("parse");
        assert!(ends_i.matches_term("xyİ"));
        // Its combining dot is outside `[a-z0-9]`, so it bounds the word too.
        assert!(ends_i.matches_term("xyİz"));
        assert!(!ends_i.matches_term("xyiz"));

        let ends = WordPattern::parse("tion([^a-z0-9]|$)").expect("parse");
        assert!(ends.matches_term("connection"));
        assert!(!ends.matches_term("connections"));
        assert!(ends.matches_term("actionélan"));

        let whole = WordPattern::parse("(^|[^a-z0-9])c[a-z0-9]che([^a-z0-9]|$)").expect("parse");
        assert!(whole.matches_term("cache"));
        assert!(whole.matches_term("c4che"));
        assert!(!whole.matches_term("caches"));
        assert!(!whole.matches_term("cche"));

        let inside = WordPattern::parse("rg").expect("parse");
        assert!(inside.matches_term("charge"));
        assert!(!inside.matches_term("r"));
    }
}
