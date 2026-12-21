// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! Oracle for the `pattern` analyzer: Lucene's default pattern analyzer.
//!
//! The fixture holds inputs and the tokens and positions Lucene 10.5.1
//! gives for them under its default pattern analyzer, every setting at its
//! default: `PatternTokenizer` with the pattern `\W+`, then
//! `LowerCaseFilter`, and no stopwords. The inputs are drawn from a
//! differential run of about 240,000 strings: host names, URLs, emails and
//! paths; random punctuation-heavy ASCII; non-ASCII scripts, emoji and
//! space characters; tokens made only of `_`; and runs longer than the
//! `standard` cap of 255 characters, which Lucene keeps whole.
//!
//! Each line is `<input as UTF-8 hex> TAB <tokens>`, each token
//! `<UTF-8 hex>/<position>`, space separated.

use std::borrow::Cow;

use infino::superfile::fts::tokenize::{PatternTokenizer, Tokenizer};

/// Inputs and Lucene's tokens for them.
const LUCENE_DEFAULT_PATTERN: &str =
    include_str!("../../fixtures/pattern_analyzer/lucene_default_pattern.tsv");

/// The fewest lines the fixture holds, so a truncated file fails.
const MIN_CASES: usize = 250;

/// The `standard` cap, past which some fixture tokens run.
const STANDARD_CAP_CHARS: usize = 255;

fn unhex(hex: &str) -> String {
    let bytes: Vec<u8> = (0..hex.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).expect("hex byte"))
        .collect();
    String::from_utf8(bytes).expect("utf-8")
}

/// Each case's input and Lucene's tokens with their positions.
fn cases() -> Vec<(String, Vec<(String, u64)>)> {
    LUCENE_DEFAULT_PATTERN
        .lines()
        .map(|line| {
            let (input, tokens) = line.split_once('\t').expect("input TAB tokens");
            let tokens = tokens
                .split_whitespace()
                .map(|token| {
                    let (term, position) = token.rsplit_once('/').expect("term/position");
                    (unhex(term), position.parse().expect("position"))
                })
                .collect();
            (unhex(input), tokens)
        })
        .collect()
}

#[test]
fn pattern_tokens_and_positions_equal_lucenes() {
    let cases = cases();
    assert!(cases.len() >= MIN_CASES, "{} cases", cases.len());
    let mut underscore_only = 0;
    let mut past_standard_cap = 0;
    for (input, lucene) in &cases {
        underscore_only += lucene
            .iter()
            .filter(|(t, _)| t.chars().all(|c| c == '_'))
            .count();
        past_standard_cap += lucene
            .iter()
            .filter(|(t, _)| t.len() > STANDARD_CAP_CHARS)
            .count();

        let mut index = Vec::new();
        PatternTokenizer.tokenize_each_positioned(input, &mut |t, p| index.push((t.to_owned(), p)));
        assert_eq!(&index, lucene, "index side, input {input:?}");

        let mut query = Vec::new();
        PatternTokenizer.tokenize_each_query_positioned(input, &mut |t: Cow<'_, str>, p| {
            query.push((t.into_owned(), p))
        });
        assert_eq!(&query, lucene, "query side, input {input:?}");

        let terms: Vec<String> = PatternTokenizer.tokenize(input).collect();
        let lucene_terms: Vec<&String> = lucene.iter().map(|(t, _)| t).collect();
        assert_eq!(
            terms.iter().collect::<Vec<_>>(),
            lucene_terms,
            "input {input:?}"
        );
    }
    assert!(
        underscore_only > 0,
        "the fixture holds tokens made only of _"
    );
    assert!(
        past_standard_cap > 0,
        "the fixture holds tokens past 255 characters"
    );
}
