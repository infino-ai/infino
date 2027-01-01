// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! Query-option types for FTS search: the default-operator [`BoolMode`]
//! and the [`Bm25SearchOptions`] builder. Part of the `fts::reader::*`
//! public surface.

use crate::superfile::fts::bm25::Bm25Params;

/// Default operator for a query's bare (sigil-less) terms. Terms
/// carrying an explicit clause sigil keep their polarity regardless
/// of mode: `+term` is a must (every hit contains it), `-term` a
/// must-not (hard exclusion).
#[derive(Debug, Copy, Clone, Eq, PartialEq, Default)]
pub enum BoolMode {
    /// Bare terms are musts: all of them must match the doc.
    And,
    /// Bare terms are shoulds: any of them matching contributes to
    /// the doc's score. When the query also carries `+must` terms,
    /// the musts alone define the match set and bare terms become
    /// scoring-only. The default.
    #[default]
    Or,
}

/// Options for a BM25 search: the boolean `mode` and an optional
/// similarity override. Set fields with the `with_*` builders;
/// [`Default`] is [`BoolMode::Or`] with each column's declared parameters.
///
/// A term search scores every superfile against the document count and
/// document frequency aggregated across the superfiles resident in the
/// query's manifest snapshot, so a fragmented, fully loaded table ranks
/// like one corpus. Prefix search, and a lazily loaded manifest with no
/// resident superfiles, score each superfile with its own statistics.
///
/// ```ignore
/// // OR mode (the default):
/// Bm25SearchOptions::new()
/// // AND mode:
/// Bm25SearchOptions::new().with_mode(BoolMode::And)
/// ```
/// `#[non_exhaustive]`: construct with [`Bm25SearchOptions::new`] and
/// the `with_*` setters. The attribute is what lets a further search
/// option be added without breaking callers — adding a field to a
/// struct that can be built with a literal is a breaking change no
/// matter what the field defaults to, because Rust literals must name
/// every field.
///
/// `Eq` is deliberately absent: [`Bm25SearchOptions::bm25`] holds
/// `f32`s, which have no total equality. `PartialEq` is derived.
#[derive(Debug, Copy, Clone, PartialEq, Default)]
#[non_exhaustive]
pub struct Bm25SearchOptions {
    /// Boolean mode for the query's bare terms (`Or` = should, `And` = must).
    pub mode: BoolMode,
    /// Similarity parameters to score with, overriding whatever each
    /// column declared. `None` — the default — scores every column with
    /// its own declared pair, which is also the pair its stored bounds
    /// were baked at, so the query pays nothing for pruning.
    ///
    /// An override is corrected for: the reader inflates each column's
    /// stored bounds by the supremum of the ratio between the two
    /// parameter sets, so results stay exact and only pruning power is
    /// traded. A column whose declared pair already equals the override
    /// pays nothing either.
    pub bm25: Option<Bm25Params>,
    /// How far below the running k-th score a superfile's score ceiling may
    /// sit and still be skipped, as a fraction of that score. `0.0`, the
    /// default, is exact: a superfile is skipped only when it provably cannot
    /// place a document in the top k. `0.01` allows a one percent shortfall.
    ///
    /// Only the decision to read a superfile at all is relaxed. Inside one the
    /// engine has opened, scoring and pruning stay exact, so every document
    /// returned carries its true score and the error is confined to documents
    /// in superfiles that went unread.
    ///
    /// It buys less than it appears to, and costs more. The decision compares
    /// against the largest ceiling among unread superfiles, and where those
    /// sit close together, as on a table whose superfiles hold similar
    /// documents, that figure stays near the global maximum until almost
    /// nothing is left. So a tolerance small enough to leave the top k intact
    /// tends to skip nothing at all, while one large enough to skip a useful
    /// number of superfiles tends to lose most of the true top k rather than
    /// trim its edge. The fraction is a bound on score, not on how much of
    /// the ranking survives. Measure both on your own corpus before reaching
    /// for it.
    ///
    /// It also does nothing on a small table. A ranked query opens its first
    /// 64 candidate superfiles at once, so until that many have been read
    /// there is no k-th score to fall short of and nothing to skip. A table
    /// with no more candidate superfiles than that behaves identically at
    /// every tolerance.
    ///
    /// A negative or non-finite value is exact. A table reached over the
    /// network ignores this field, as it ignores [`Self::bm25`], because the
    /// request carries neither: the result is exact rather than wrong.
    pub score_tolerance: f32,
    /// How many of the query's bare words a document must contain to match,
    /// counting a repeated word once per repeat, as Lucene's
    /// `minimum_should_match` counts clauses. `0` and `1` are a plain union.
    /// Needs [`BoolMode::Or`] and a query of bare words only: a must, a
    /// negation or a phrase is refused when the search runs. A count above
    /// the query's word count matches nothing.
    pub min_should_match: u32,
    /// Whether the caller reads its hits' rows, columns beyond `_id` and the score, after the
    /// search: then each file the search opens reads its page index beside the search, which
    /// that read goes through. Set only inside the crate, by the SQL search's projection.
    pub(crate) rows_after: bool,
    /// Whether the caller resolves the hits' `_id`s itself where it needs them: then the search
    /// resolves only those of hits tied in score, which the order among them needs, rather than
    /// every hit's, a read of its own before the caller's on a file whose ids are stored. Set
    /// only inside the crate, by the SQL search.
    pub(crate) ties_only_ids: bool,
}

impl Bm25SearchOptions {
    /// Default options: `Or` mode, each column's declared parameters.
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the boolean mode for the query's bare terms.
    pub fn with_mode(mut self, mode: BoolMode) -> Self {
        self.mode = mode;
        self
    }

    /// Score with these similarity parameters instead of each column's
    /// declared pair — `k1` (term frequency saturation, `> 0`) and `b`
    /// (length normalization, in `[0, 1]`). Invalid values are rejected
    /// when the search runs.
    ///
    /// Intended for relevance experimentation, which is what a
    /// query-time knob is good for: it needs no rebuild, and the cost
    /// is bound looseness rather than wrong results. A pair you mean to
    /// keep belongs on the column (`FtsField::bm25`), where the bounds
    /// are built with it and the correction disappears.
    pub fn with_bm25(mut self, k1: f32, b: f32) -> Self {
        self.bm25 = Some(Bm25Params::new(k1, b));
        self
    }

    /// Allow a superfile to be skipped when its score ceiling falls short of
    /// the running k-th score by up to `fraction` of that score, rather than
    /// only when it provably cannot compete. See
    /// [`Bm25SearchOptions::score_tolerance`], which the field documents in
    /// full, including why it buys less than it appears to.
    ///
    /// `0.0` restores exact scoring, which is the default.
    pub fn with_score_tolerance(mut self, fraction: f32) -> Self {
        self.score_tolerance = fraction;
        self
    }

    /// Match only documents holding at least `words` of the query's bare
    /// words. See [`Bm25SearchOptions::min_should_match`].
    pub fn with_min_should_match(mut self, words: u32) -> Self {
        self.min_should_match = words;
        self
    }

    /// These options for a caller that reads its hits' rows after the search
    /// ([`Bm25SearchOptions::rows_after`]).
    pub(crate) fn reading_rows(mut self, rows_after: bool) -> Self {
        self.rows_after = rows_after;
        self
    }

    /// These options for a caller that resolves its hits' `_id`s itself
    /// ([`Bm25SearchOptions::ties_only_ids`]).
    pub(crate) fn resolving_ids_after(mut self) -> Self {
        self.ties_only_ids = true;
        self
    }
}

impl From<&str> for BoolMode {
    fn from(s: &str) -> Self {
        match s {
            "and" => BoolMode::And,
            "or" => BoolMode::Or,
            _ => BoolMode::Or,
        }
    }
}
