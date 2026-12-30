// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! Term-dictionary expansion on [`FtsReader`]: widen the tokens of one
//! `LIKE` leaf to the indexed terms they cover, so the table layer's SQL
//! `WHERE` pushdown can answer a substring predicate from posting lists
//! instead of a column scan, and answer an `ILIKE '%needle%'` exactly
//! ([`FtsReader::contains_rows`]). Its own `impl FtsReader` block, split
//! from the reader `core`.

use std::{borrow::Cow, mem::size_of, ops::Range, str, sync::Arc};

use bytes::Bytes;
use futures::{future::try_join_all, try_join};
use rayon::ThreadPool;
use roaring::RoaringBitmap;

use super::{
    core::*,
    cursor::{CursorUse, TermCursor},
    metadata::ColumnMeta,
    options::BoolMode,
    search::FetchedTermMemo,
    work::MatchWork,
};
#[cfg(any(test, feature = "test-helpers"))]
use crate::superfile::fts::json_path::{
    ColumnPaths, PathString, PathStrings, dictionary_paths, string_is_its_head, string_terms_start,
};
use crate::{
    memory::{ConnectionMemoryBudget, OverBudget, Reservation},
    runtime_bridge::run_on_pool,
    runtime_metrics::op_stats::timed_section,
    superfile::{
        ReadError,
        error::FtsError,
        format::{self, checksum::crc32c},
        fts::{
            fuzzy_term::{FuzzyTerm, FuzzyWalker},
            fuzzy_word::FuzzyWord,
            json_path::{UNINDEXED_TERM, exists_term},
            posting::BLOCK_LEN,
            tokenize::{Phrase, SPLIT_BY_NON_ALPHA_TOKENIZER, STANDARD_TOKENIZER, is_cut_length},
            word_pattern::WordPattern,
        },
        id_space::{FtsDocId, SetSpace, bitset_bitmap, blob_id_bitmap, row_bitmap},
    },
    utils::terms::{BlockIndex, TermBlocks, lookup_in_block, make_key, value::DictEntry},
};

/// Long s (U+017F). Simple case folding puts it in `s`'s class;
/// `to_lowercase` leaves it, so an indexed term can carry it.
const LONG_S: char = 'ſ';

/// Kelvin sign (U+212A), folded with `k`. `to_lowercase` maps it to `k`
/// before indexing, so a term never carries it; folded here anyway so the
/// comparison does not depend on that. Written as an escape: the glyph is
/// indistinguishable from an ASCII `K` in most fonts, and an ASCII `K`
/// here would make the fold a no-op without any test noticing.
const KELVIN_SIGN: char = '\u{212A}';

/// Every non-ASCII character Unicode simple case folding puts in an ASCII
/// letter's class, paired with that letter. These are the only spellings
/// an `ILIKE` on an ASCII token can match that `to_lowercase` of ASCII
/// text never produces; every fold rule in the crate derives from this
/// table so the pairs are written once.
pub(crate) const FOLD_PAIRS: &[(char, char)] = &[(LONG_S, 's'), (KELVIN_SIGN, 'k')];

/// The ASCII letter whose fold partner an indexed term can actually
/// carry: `s` (the long s survives `to_lowercase`; the Kelvin sign does
/// not). An `ILIKE` token holding it may be spelled with `ſ` in a
/// matching row's term, so only a dictionary walk can find it.
pub(crate) const LONG_S_ASCII: char = FOLD_PAIRS[0].1;

/// Combining dot above (U+0307). `to_lowercase` turns `İ` (U+0130) into an
/// `i` followed by this mark, so a term can hold an `i` its row spelled
/// `İ` — a letter Arrow's `ILIKE` does not match against `i`. Written as
/// an escape: the mark is invisible on its own.
const COMBINING_DOT_ABOVE: char = '\u{307}';

/// The letter `İ` lowercases onto, ahead of [`COMBINING_DOT_ABOVE`].
const DOTTED_I_BASE: char = 'i';

/// Postings bytes one fetch wave of [`FtsReader::contains_rows`] may pull
/// before its terms are unioned and the bytes released. The exact path
/// has no term cap, so a needle covering much of a large vocabulary would
/// otherwise hold every covered term's postings at once. 8 MiB still
/// carries thousands of typical terms per round trip. Each wave is charged
/// to the connection memory budget while it is held, and the table layer
/// caps how many superfiles fetch at once, so the waves of a scan over many
/// superfiles are bounded by both rather than by this size alone.
const CONTAINS_FETCH_BATCH_BYTES: usize = 8 << 20;

/// Term values a walk's budget charge grows by at a time (see
/// `ValueCharge`): small next to any budget a connection sets, and
/// enough that the budget's shared counter stays off the per-key path.
const VALUE_CHARGE_STEP: usize = 4096;

/// The query-term weight a match-only cursor is built with: nothing is
/// scored, so nothing is weighted.
const UNWEIGHTED: u32 = 1;

/// How one `LIKE` fragment token constrains an indexed term. The text is
/// already the column tokenizer's output (lowercased, split), so it
/// compares byte-for-byte against dictionary keys.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum TermPattern<'a> {
    /// The term itself — a token the fragment closes on both sides.
    Exact(&'a str),
    /// Terms beginning with the text: the token's end may sit mid-term
    /// (`'abc%'`).
    Prefix(&'a str),
    /// Terms ending with the text: the token's start may sit mid-term
    /// (`'%abc'`).
    Suffix(&'a str),
    /// Terms containing the text: both ends may sit mid-term (`'%abc%'`).
    Contains(&'a str),
    /// Terms a word pattern matches inside, read as their lowercase (see
    /// [`WordPattern`]).
    Words(&'a WordPattern),
    /// Terms holding a word within an edit distance of a target, read as their
    /// lowercase (see [`FuzzyWord`]).
    Fuzzy(&'a FuzzyWord),
    /// Whole terms within a fuzzy term's edits of its target (see
    /// [`FuzzyTerm`]), compared as they are indexed.
    Similar(&'a FuzzyTerm),
}

/// How much of the dictionary a pattern has to see.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Walk {
    /// The token is its own expansion.
    None,
    /// Only the keys sharing the token's prefix.
    Subtree,
    /// Every key of the column: the walk shared by all such patterns.
    Full,
}

impl TermPattern<'_> {
    fn text(&self) -> &str {
        match self {
            TermPattern::Exact(text)
            | TermPattern::Prefix(text)
            | TermPattern::Suffix(text)
            | TermPattern::Contains(text) => text,
            // A word pattern has no literal text: it is matched in the full walk.
            TermPattern::Words(_) | TermPattern::Fuzzy(_) | TermPattern::Similar(_) => "",
        }
    }

    /// Whether resolving this pattern visits every term of the column.
    pub(crate) fn walks_every_term(&self, fold: bool) -> bool {
        self.walk(fold) == Walk::Full
    }

    /// Which walk resolves this pattern. Under `fold` (`ILIKE`) an exact
    /// or prefix token holding `s` may be spelled with `ſ`, which sorts
    /// elsewhere in the dictionary, so its subtree bound is lost and it
    /// joins the full walk.
    fn walk(&self, fold: bool) -> Walk {
        let long_s = fold && self.text().contains(LONG_S_ASCII);
        match self {
            TermPattern::Exact(_) if long_s => Walk::Full,
            TermPattern::Exact(_) => Walk::None,
            TermPattern::Prefix(_) if long_s => Walk::Full,
            TermPattern::Prefix(_) => Walk::Subtree,
            TermPattern::Suffix(_)
            | TermPattern::Contains(_)
            | TermPattern::Words(_)
            | TermPattern::Fuzzy(_)
            | TermPattern::Similar(_) => Walk::Full,
        }
    }

    /// Whether `term` (already folded when the leaf is an `ILIKE`) is
    /// covered by this pattern.
    fn covers(&self, term: &str) -> bool {
        match self {
            TermPattern::Exact(text) => term == *text,
            TermPattern::Prefix(text) => term.starts_with(text),
            TermPattern::Suffix(text) => term.ends_with(text),
            TermPattern::Contains(text) => term.contains(text),
            TermPattern::Words(pattern) => pattern.matches_term(term),
            TermPattern::Fuzzy(fuzzy) => fuzzy.matches_term(term),
            TermPattern::Similar(fuzzy) => fuzzy.edits(term).is_some(),
        }
    }

    /// Whether a match of this pattern may begin in `term` and run on
    /// past a tokenizer cut (see [`straddles_cut`]); `view` is `term` as
    /// [`Self::covers`] compares it. Only a token whose start may sit
    /// mid-term can: a token closed on the left starts a word, a word's
    /// first piece is the full cut length, and a pattern token is shorter
    /// than that, so it ends before the first cut.
    ///
    /// A word pattern admits every piece of the cut length: a match may run
    /// across the cut, and the piece after it starts mid-word, where a word
    /// pattern bounded on the left must not match. Its rows are all checked
    /// (see [`FtsReader::word_rows`]).
    fn crosses_cut(&self, term: &str, view: &str) -> bool {
        match self {
            TermPattern::Suffix(text) | TermPattern::Contains(text) => {
                straddles_cut(term, view, text)
            }
            TermPattern::Words(_) | TermPattern::Fuzzy(_) => is_cut_length(term),
            // A fuzzy term compares whole indexed terms, cut pieces as they
            // are, as Lucene compares its indexed terms.
            TermPattern::Exact(_) | TermPattern::Prefix(_) | TermPattern::Similar(_) => false,
        }
    }

    /// Whether a term this pattern covers under `ILIKE` may still come
    /// from a row the `ILIKE` does not match. The one way is a dotted
    /// capital I: its row spells `İ`, which Arrow does not fold to `i`, and
    /// the term holds `i` + [`COMBINING_DOT_ABOVE`] — or only the `i`,
    /// when a tokenizer cut fell between the two and the term is a piece
    /// of the cut length. Only an `i` ending the text can meet the mark
    /// (inside the text the mark would split the match), so this asks for
    /// that first. It flags a term holding the mark anywhere, and every
    /// piece of the cut length: a caller checks those rows' text, which
    /// costs work, never a row.
    ///
    /// A word pattern reads each term as its lowercase, so the dotted capital
    /// I is no exception there; a piece of the cut length is (see
    /// [`Self::crosses_cut`]).
    fn doubtful_cover(&self, term: &str, fold: bool) -> bool {
        match self {
            TermPattern::Words(_) | TermPattern::Fuzzy(_) => is_cut_length(term),
            TermPattern::Similar(_) => false,
            _ => {
                fold && self.text().ends_with(DOTTED_I_BASE)
                    && (term.contains(COMBINING_DOT_ABOVE) || is_cut_length(term))
            }
        }
    }
}

/// Whether this superfile's terms answer `ILIKE '%needle%'` exactly for
/// every one of `needles` under `analyzer`, the analyzer it indexed the
/// column with. Under `standard`, the plan checked each needle is one
/// `standard` token. Under `split_by_non_alpha`, a needle must be ASCII
/// letters and digits: those are token characters there, so an occurrence
/// lies inside one term. A needle that is one `standard` token but holds a
/// joiner (`don't`, `3.5`) is two terms here, and no term contains it.
fn contains_answered_under(analyzer: &str, needles: &[&str]) -> bool {
    match analyzer {
        STANDARD_TOKENIZER => true,
        SPLIT_BY_NON_ALPHA_TOKENIZER => needles
            .iter()
            .all(|needle| needle.bytes().all(|b| b.is_ascii_alphanumeric())),
        _ => false,
    }
}

/// Whether `term` may be the piece before a tokenizer cut that an
/// occurrence of `text` runs across.
///
/// The tokenizer indexes a word longer than its cut length (`MAX_TOKEN_CHARS`) as
/// consecutive pieces, each of exactly that many characters but the last,
/// so a match crossing a cut is split between two terms and neither holds
/// it. The piece before the cut is the one that shows it: it is exactly the
/// cut length and its folded `view` ends with a proper, non-empty head of
/// `text`. A match of text no longer than the cut length crosses at most
/// one cut, so testing that piece finds every such match. A genuine word
/// of exactly the cut length passes too; that only admits a row the
/// caller then checks, never loses one.
fn straddles_cut(term: &str, view: &str, text: &str) -> bool {
    is_cut_length(term)
        && text
            .char_indices()
            .skip(1)
            .any(|(at, _)| view.ends_with(&text[..at]))
}

/// A [`TermPattern`] with its text owned, so a leaf's patterns can move
/// onto the reader pool with the dictionary walk.
#[derive(Debug, Clone)]
enum OwnedPattern {
    Exact(String),
    Prefix(String),
    Suffix(String),
    Contains(String),
    Words(WordPattern),
    Fuzzy(FuzzyWord),
    Similar(FuzzyTerm),
}

impl OwnedPattern {
    fn borrow(&self) -> TermPattern<'_> {
        match self {
            OwnedPattern::Exact(text) => TermPattern::Exact(text),
            OwnedPattern::Prefix(text) => TermPattern::Prefix(text),
            OwnedPattern::Suffix(text) => TermPattern::Suffix(text),
            OwnedPattern::Contains(text) => TermPattern::Contains(text),
            OwnedPattern::Words(pattern) => TermPattern::Words(pattern),
            OwnedPattern::Fuzzy(fuzzy) => TermPattern::Fuzzy(fuzzy),
            OwnedPattern::Similar(fuzzy) => TermPattern::Similar(fuzzy),
        }
    }
}

impl TermPattern<'_> {
    fn into_owned(self) -> OwnedPattern {
        match self {
            TermPattern::Exact(text) => OwnedPattern::Exact(text.to_owned()),
            TermPattern::Prefix(text) => OwnedPattern::Prefix(text.to_owned()),
            TermPattern::Suffix(text) => OwnedPattern::Suffix(text.to_owned()),
            TermPattern::Contains(text) => OwnedPattern::Contains(text.to_owned()),
            TermPattern::Words(pattern) => OwnedPattern::Words(pattern.clone()),
            TermPattern::Fuzzy(fuzzy) => OwnedPattern::Fuzzy(fuzzy.clone()),
            TermPattern::Similar(fuzzy) => OwnedPattern::Similar(fuzzy.clone()),
        }
    }
}

/// A dictionary term with `ſ` and `K` folded to the ASCII members of
/// their case-folding classes — the view an `ILIKE` token is compared
/// against. Borrowed when nothing folds.
fn fold_term(term: &str) -> Cow<'_, str> {
    let fold = |c: char| {
        FOLD_PAIRS
            .iter()
            .find(|&&(from, _)| from == c)
            .map(|&(_, to)| to)
    };
    if term.chars().any(|c| fold(c).is_some()) {
        Cow::Owned(term.chars().map(|c| fold(c).unwrap_or(c)).collect())
    } else {
        Cow::Borrowed(term)
    }
}

/// What a dictionary walk keeps of each term it admits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Keep {
    /// The term's text, for a match to resolve again: the verified path,
    /// where every admitted term is only a candidate.
    Terms,
    /// The term's dictionary value, sorted into terms whose rows are
    /// proven to match and terms whose rows need their text checked: the
    /// exact path, which reads the postings straight from the values.
    Values,
}

/// One pattern's terms as a walk collects them, with the cap it may not
/// exceed. Past the cap the pattern is too broad for a posting-list
/// answer and its collection stops.
struct Collected {
    /// Admitted terms' text, in lex order ([`Keep::Terms`]).
    terms: Vec<String>,
    /// Values of admitted terms whose rows match ([`Keep::Values`]).
    proven: Vec<DictEntry>,
    /// Values of admitted terms whose rows may not match
    /// ([`Keep::Values`]).
    doubtful: Vec<DictEntry>,
    too_many: bool,
}

impl Collected {
    fn new() -> Self {
        Self {
            terms: Vec::new(),
            proven: Vec::new(),
            doubtful: Vec::new(),
            too_many: false,
        }
    }

    /// Record `term` (`doubtful` when its rows may not match); `false`
    /// once the cap is hit (the caller stops feeding this pattern).
    fn admit(
        &mut self,
        term: &str,
        value: DictEntry,
        doubtful: bool,
        keep: Keep,
        max_terms: usize,
    ) -> bool {
        if self.terms.len() + self.proven.len() + self.doubtful.len() == max_terms {
            self.too_many = true;
            return false;
        }
        match keep {
            Keep::Terms => self.terms.push(term.to_owned()),
            Keep::Values if doubtful => self.doubtful.push(value),
            Keep::Values => self.proven.push(value),
        }
        true
    }

    fn finish(self) -> Option<Vec<String>> {
        (!self.too_many).then_some(self.terms)
    }
}

/// A dictionary key that is not UTF-8. Keys are the tokenizer's UTF-8
/// output, so one that fails is a damaged dictionary; skipping it could
/// drop the rows it indexes, so a walk fails instead.
fn non_utf8_key() -> FtsError {
    FtsError::Read(ReadError::Malformed(
        "fts dictionary key is not UTF-8".into(),
    ))
}

/// `bytes` of `budget` for the exact path's `what`, held until the guard
/// drops; `None` when no budget is attached. A refusal is
/// [`FtsError::OverBudget`], raised before the bytes are fetched or
/// allocated.
fn reserve_exact(
    budget: Option<&Arc<ConnectionMemoryBudget>>,
    bytes: usize,
    what: &str,
) -> Result<Option<Reservation>, FtsError> {
    budget
        .map(|budget| {
            budget
                .try_reserve(bytes)
                .map_err(|refusal| exact_over_budget(what, refusal))
        })
        .transpose()
}

/// The budget's refusal of the exact path's `what`, as
/// [`FtsError::OverBudget`].
fn exact_over_budget(what: &str, refusal: OverBudget) -> FtsError {
    FtsError::OverBudget(format!("exact ILIKE {what}, {refusal}"))
}

/// Term values a walk keeps, charged to a budget while it walks: the
/// reservation runs up to [`VALUE_CHARGE_STEP`] values ahead of what has
/// been admitted, so a broad needle over a large vocabulary is refused
/// part-way through the walk rather than after it has collected every
/// value.
struct ValueCharge {
    held: Reservation,
    /// Values the reservation covers.
    covered: usize,
}

impl ValueCharge {
    fn new(budget: &Arc<ConnectionMemoryBudget>) -> Result<Self, FtsError> {
        let held = budget
            .try_reserve(0)
            .map_err(|refusal| exact_over_budget("term values", refusal))?;
        Ok(Self { held, covered: 0 })
    }

    /// Grow the reservation, a step at a time, until it covers `values`.
    fn cover(&mut self, values: usize) -> Result<(), FtsError> {
        while self.covered < values {
            self.held
                .try_grow(VALUE_CHARGE_STEP * size_of::<DictEntry>())
                .map_err(|refusal| exact_over_budget("term values", refusal))?;
            self.covered += VALUE_CHARGE_STEP;
        }
        Ok(())
    }
}

/// One `Pfor` term's postings reference, as the exact path's fetch waves
/// read it.
#[derive(Debug, Clone, Copy)]
struct TermBody {
    metadata_offset: usize,
    /// The body's length in bytes.
    length: usize,
    short: bool,
}

/// How many of `bodies`, from the front, one fetch wave takes: bodies
/// until their bytes would pass [`CONTAINS_FETCH_BATCH_BYTES`], and
/// always at least one.
fn wave_len(bodies: &[TermBody]) -> usize {
    let mut bytes = 0usize;
    bodies
        .iter()
        .position(|body| {
            bytes += body.length;
            bytes > CONTAINS_FETCH_BATCH_BYTES
        })
        .map_or(bodies.len(), |past| past.max(1))
}

/// Rows of one column an `ILIKE '%needle%'` matches, as the dictionary
/// decides them ([`FtsReader::contains_rows`]).
#[derive(Debug, Default, Clone, PartialEq)]
pub(crate) struct ContainsRows {
    /// Documents the dictionary proves match, in the [`SetSpace`] asked for (Parquet rows, or
    /// blob ids), as are `doubtful`.
    pub(crate) proven: RoaringBitmap,
    /// Documents that may match, which only their text can decide: a
    /// word cut by the tokenizer, or a dotted capital I (see
    /// [`TermPattern::doubtful_cover`]). Disjoint from `proven`; every row
    /// outside both provably does not match.
    pub(crate) doubtful: RoaringBitmap,
}

impl FtsReader {
    /// Expand each of `patterns` into the indexed terms of `column` it
    /// covers, in lex order, in one pass over the dictionary. A slot is
    /// `None` when its pattern cannot be answered from the dictionary:
    /// more than `max_terms` terms qualify (too broad for a posting-list
    /// answer), or it needs the whole column walked and `allow_full_walk`
    /// is off (the caller judged that walk dearer than the scan it would
    /// replace). The caller falls back to scanning for that token.
    ///
    /// An [`TermPattern::Exact`] token is its own expansion. A prefix token
    /// walks only its own subtree. Every suffix or infix token is tested
    /// against each key of one shared walk over the column's whole range, so a
    /// multi-fragment `LIKE` pays for the vocabulary once, not once per token.
    /// Under `fold` (`ILIKE`) terms are compared with `ſ` and `K` folded to `s`
    /// and `k`, and an exact or prefix token holding an `s` joins the shared
    /// walk (its `ſ` spelling sorts elsewhere). The term dictionary is fetched
    /// through `dict` when any pattern needs it, so a later step of the
    /// same query reads the same bytes.
    ///
    /// The dictionary fetch is I/O and stays on the calling runtime; the walk
    /// itself is CPU — up to the column's whole vocabulary — and runs on
    /// `pool` (the configured reader pool, or rayon's global pool when
    /// `None`) behind a oneshot, so no tokio worker sits under it.
    ///
    /// Errors with `FtsError::UnknownColumn` when `column` is not
    /// FTS-indexed in this superfile, like [`Self::token_match`].
    pub(crate) async fn expand_terms(
        &self,
        column: &str,
        patterns: &[TermPattern<'_>],
        fold: bool,
        max_terms: usize,
        allow_full_walk: bool,
        pool: Option<&ThreadPool>,
        dict: &QueryDict,
    ) -> Result<(Vec<Option<Vec<String>>>, MatchWork), FtsError> {
        self.resolve_column_id(column)?;
        let walks: Vec<Walk> = patterns.iter().map(|p| p.walk(fold)).collect();
        let mut work = MatchWork::default();
        let needs_dict = walks
            .iter()
            .any(|w| *w == Walk::Subtree || (*w == Walk::Full && allow_full_walk));
        // Prefixes alone are walked over the blocks they fall in, unless a
        // step reads the whole dictionary (see `reads_dict_whole`).
        let by_blocks = !fold
            && walks
                .iter()
                .all(|w| matches!(w, Walk::None | Walk::Subtree))
            && self.dict_keys_at < self.dict_range.end
            && !self.reads_dict_whole(dict);
        let collected = if needs_dict && by_blocks {
            self.prefixes_by_blocks(column, patterns, &walks, max_terms, pool, &mut work)
                .await?
        } else if needs_dict {
            let (dict_bytes, fetched) = self.query_dict(dict).await?;
            work.planned_ranges += u64::from(fetched);
            let column = column.to_owned();
            let owned: Vec<OwnedPattern> = patterns.iter().map(|p| p.into_owned()).collect();
            let walks = walks.clone();
            run_on_pool(pool, "like expansion", move || {
                walk_dictionary(
                    &dict_bytes,
                    &column,
                    &owned,
                    &walks,
                    fold,
                    max_terms,
                    allow_full_walk,
                    Keep::Terms,
                    None,
                )
                .map(|(collected, _)| collected)
            })
            .await
            .map_err(|_| FtsError::TaskDropped("like expansion"))??
        } else {
            patterns.iter().map(|_| Collected::new()).collect()
        };
        let mut out = Vec::with_capacity(patterns.len());
        for ((slot, pattern), walk) in collected.into_iter().zip(patterns).zip(&walks) {
            out.push(match walk {
                Walk::None => Some(vec![pattern.text().to_owned()]),
                Walk::Full if !allow_full_walk => None,
                Walk::Subtree | Walk::Full => slot.finish(),
            });
        }
        Ok((out, work))
    }

    /// [`Self::expand_terms`] for patterns that are exact terms or prefixes: each prefix's terms
    /// from the dictionary blocks its keys fall in, read together after the dictionary's index,
    /// rather than from the whole dictionary. The walk runs on `pool`.
    async fn prefixes_by_blocks(
        &self,
        column: &str,
        patterns: &[TermPattern<'_>],
        walks: &[Walk],
        max_terms: usize,
        pool: Option<&ThreadPool>,
        work: &mut MatchWork,
    ) -> Result<Vec<Collected>, FtsError> {
        let keys_at = self.dict_keys_at;
        let index = self.dict_index_bytes(keys_at, work).await?;
        let prefixes: Vec<String> = patterns.iter().map(|p| p.text().to_owned()).collect();
        let spans = self
            .prefix_block_spans(column, &prefixes, &index, index.len())?
            .into_iter()
            .zip(walks)
            .map(|(span, walk)| span.filter(|_| *walk == Walk::Subtree))
            .collect::<Vec<_>>();
        work.planned_ranges += spans.iter().flatten().count() as u64;
        let read = self.read_block_spans(spans).await?;
        let blocks_end = keys_at - self.dict_range.start;
        let column = column.to_owned();
        run_on_pool(pool, "like expansion", move || {
            let block_index = BlockIndex::open(&index, blocks_end).map_err(|e| {
                FtsError::Read(ReadError::Malformed(format!("fts dictionary: {e}")))
            })?;
            read.iter()
                .zip(&prefixes)
                .map(|(span, prefix)| {
                    let mut slot = Collected::new();
                    let Some((first, bytes)) = span else {
                        return Ok(slot);
                    };
                    let key_prefix = make_key(&column, prefix);
                    let column_len = key_prefix.len() - prefix.len();
                    let mut damaged = false;
                    block_index.for_each_prefix_in_span(
                        bytes,
                        *first,
                        &key_prefix,
                        |key, value| match str::from_utf8(&key[column_len..]) {
                            Ok(term) => slot.admit(term, value, false, Keep::Terms, max_terms),
                            Err(_) => {
                                damaged = true;
                                false
                            }
                        },
                    );
                    if damaged {
                        return Err(non_utf8_key());
                    }
                    Ok(slot)
                })
                .collect()
        })
        .await
        .map_err(|_| FtsError::TaskDropped("like expansion"))?
    }

    /// Every indexed term of `column` that begins with `term_prefix` (the
    /// prefix as it appears in the term dictionary — the caller lowercases it
    /// for the column's analyzer), in lex order, without the column key prefix.
    /// The prefix search's expansion. The dictionary fetch stays on the calling
    /// runtime; the subtree walk runs on `pool` behind a oneshot, like
    /// [`Self::expand_terms`]. Empty when `column` is not FTS-indexed here or
    /// no term matches.
    pub(crate) async fn terms_with_prefix(
        &self,
        column: &str,
        term_prefix: &[u8],
        pool: Option<&ThreadPool>,
    ) -> Result<Vec<Vec<u8>>, FtsError> {
        if !self.has_column(column) {
            return Ok(Vec::new());
        }
        let dict_bytes = self.dict_bytes_async().await?;
        let column = column.to_owned();
        let term_prefix = term_prefix.to_vec();
        run_on_pool(pool, "prefix expansion", move || {
            collect_terms_with_prefix(&dict_bytes, &column, &term_prefix)
        })
        .await
        .map_err(|_| FtsError::TaskDropped("prefix expansion"))?
    }

    test_visible! {
        /// The paths a `json_path` column holds in this superfile, each with
        /// the rows holding it, complete (see [`ColumnPaths`]). One walk of
        /// the term dictionary that reads a term per path and seeks past the
        /// rest, then one batched read of each presence term's document
        /// frequency; no posting is decoded. The dictionary fetch stays on the
        /// calling runtime and the walk runs on `pool`, as in
        /// [`Self::expand_terms`]. Empty when `column` is not FTS-indexed here.
        #[cfg(any(test, feature = "test-helpers"))]
        async fn json_paths(
            &self,
            column: &str,
            pool: Option<&ThreadPool>,
        ) -> Result<ColumnPaths, FtsError> {
            if !self.has_column(column) {
                return Ok(ColumnPaths::default());
            }
            let dict_bytes = self.dict_bytes_async().await?;
            let owned = column.to_owned();
            let paths = run_on_pool(pool, "json path listing", move || {
                FtsReader::open_dict(&dict_bytes).map(|dict| dictionary_paths(&dict, &owned))
            })
            .await
            .map_err(|_| FtsError::TaskDropped("json path listing"))??;
            let mut terms: Vec<String> = paths.iter().map(|path| exists_term(path)).collect();
            terms.push(UNINDEXED_TERM.to_owned());
            let terms: Vec<&str> = terms.iter().map(String::as_str).collect();
            let (mut rows, _) = self.term_dfs(column, &terms).await?;
            let unindexed_rows = rows.pop().unwrap_or(0);
            Ok(ColumnPaths {
                paths: paths.into_iter().zip(rows).collect(),
                unindexed_rows,
            })
        }
    }

    test_visible! {
        /// The strings `column`, a `json_path` column, holds at each of
        /// `paths` (as [`encode_path`] spells them) in this superfile, one
        /// list per path in order, each in lex order: every string as its
        /// string term holds it, with the rows holding it (see
        /// [`PathString`]), and the rows the index left partly unread (see
        /// [`PathStrings`]). One fetch and one opening of the dictionary, a
        /// walk of each path's string terms, then one batched read of every
        /// listed term's document frequency and the unread rows'; no posting
        /// is decoded. A number, a boolean or a null has no value term and is
        /// not listed.
        /// Every list is empty when `column` is not FTS-indexed here.
        ///
        /// [`encode_path`]: crate::superfile::fts::json_path::encode_path
        #[cfg(any(test, feature = "test-helpers"))]
        async fn json_path_strings(
            &self,
            column: &str,
            paths: &[&str],
            pool: Option<&ThreadPool>,
        ) -> Result<PathStrings, FtsError> {
            if !self.has_column(column) {
                return Ok(PathStrings {
                    paths: vec![Vec::new(); paths.len()],
                    unindexed_rows: 0,
                });
            }
            let dict_bytes = self.dict_bytes_async().await?;
            let starts: Vec<String> = paths.iter().map(|path| string_terms_start(path)).collect();
            let owned = column.to_owned();
            let walked = starts.clone();
            let listed = run_on_pool(pool, "json path strings", move || {
                let dict = FtsReader::open_dict(&dict_bytes)?;
                walked
                    .iter()
                    .map(|start| {
                        collect_terms_with_prefix_from(&dict, &owned, start.as_bytes())
                            .into_iter()
                            .map(|term| String::from_utf8(term).map_err(|_| non_utf8_key()))
                            .collect::<Result<Vec<String>, FtsError>>()
                    })
                    .collect::<Result<Vec<Vec<String>>, FtsError>>()
            })
            .await
            .map_err(|_| FtsError::TaskDropped("json path strings"))??;
            let mut terms: Vec<&str> = listed.iter().flatten().map(String::as_str).collect();
            terms.push(UNINDEXED_TERM);
            let (mut rows, _) = self.term_dfs(column, &terms).await?;
            let unindexed_rows = rows.pop().unwrap_or(0);
            let mut rows = rows.into_iter();
            let paths = listed
                .iter()
                .zip(&starts)
                .map(|(terms, start)| {
                    terms
                        .iter()
                        .zip(rows.by_ref())
                        .map(|(term, rows)| {
                            let head = term[start.len()..].to_owned();
                            PathString {
                                whole: string_is_its_head(&head),
                                head,
                                rows,
                            }
                        })
                        .collect()
                })
                .collect();
            Ok(PathStrings {
                paths,
                unindexed_rows,
            })
        }
    }

    /// Every indexed term of `column` within `fuzzy`'s edits of its target,
    /// with its edits, from a walk of every term (see [`FuzzyTerm`]). The
    /// fuzzy term's expansion over this superfile; the caller keeps the
    /// top terms across the table. Empty when `column` is not FTS-indexed
    /// here. The dictionary fetch stays on the calling runtime and the walk
    /// runs on `pool`, as in [`Self::expand_terms`].
    pub(crate) async fn similar_terms(
        &self,
        column: &str,
        fuzzy: &FuzzyTerm,
        pool: Option<&ThreadPool>,
    ) -> Result<Vec<(String, u32)>, FtsError> {
        if !self.has_column(column) {
            return Ok(Vec::new());
        }
        let (mut expanded, _) = self
            .expand_terms(
                column,
                &[TermPattern::Similar(fuzzy)],
                false,
                usize::MAX,
                true,
                pool,
                &QueryDict::default(),
            )
            .await?;
        let terms = expanded.pop().flatten().unwrap_or_default();
        // The walk's matches arrive in key order, so one walker shares each
        // term's rows with the next.
        let mut walker = FuzzyWalker::new(fuzzy);
        Ok(terms
            .into_iter()
            .filter_map(|term| walker.edits(&term).map(|edits| (term, edits)))
            .collect())
    }

    /// For each of `needles`, the Parquet rows of `column` an `ILIKE
    /// '%needle%'` matches, from the dictionary and the postings alone, but
    /// for the few rows [`ContainsRows::doubtful`] leaves to the caller; one
    /// result per needle, in order. The caller has established that every
    /// needle is lowercase ASCII and the whole of one token under the
    /// `standard` analyzer (see the table layer's `exact_contains`); under
    /// that rule an indexed term's containing the needle decides its rows,
    /// cut words and the dotted capital I aside.
    ///
    /// Every key of the column is visited once for all the needles, with
    /// no term cap: an exact answer needs every covered term, and there is
    /// no scan to fall back to. The dictionary fetch and the posting
    /// fetches are I/O on this runtime; the walk and the unions are CPU on
    /// `pool`, like [`Self::expand_terms`].
    ///
    /// With `fold` the rows are those of `column ILIKE '%needle%'`; without it,
    /// those of `lower(column) LIKE '%needle%'`.
    ///
    /// The covered terms' values, each union's document bitset and each
    /// fetch wave's postings are charged to `budget` while they are held
    /// (no charge when `None`); a refusal fails the call with
    /// `FtsError::OverBudget`.
    ///
    /// Errors with `FtsError::UnknownColumn` when `column` is not
    /// FTS-indexed here, and with `FtsError::ExactNeedsAnalyzer` when this
    /// superfile indexed it with an analyzer the answer cannot rest on (see
    /// [`contains_answered_under`]) — a plan that promised an exact answer
    /// has no fallback.
    pub(crate) async fn contains_rows(
        &self,
        column: &str,
        needles: &[&str],
        fold: bool,
        pool: Option<&ThreadPool>,
        budget: Option<&Arc<ConnectionMemoryBudget>>,
        space: SetSpace,
    ) -> Result<(Vec<ContainsRows>, MatchWork), FtsError> {
        let column_id = self.resolve_column_id(column)?;
        let col = &self.columns[column_id as usize];
        let analyzer = col.tokenizer.name();
        // Only a `standard` term is its word as `lower()` spells it.
        let answered = match fold {
            true => contains_answered_under(analyzer, needles),
            false => analyzer == STANDARD_TOKENIZER,
        };
        if !answered {
            return Err(FtsError::ExactNeedsAnalyzer {
                column: column.to_owned(),
                analyzer: analyzer.to_owned(),
                expected: STANDARD_TOKENIZER,
            });
        }
        // Unfolded, a match stays inside one term only for what `exact_contains` lets through: a
        // needle that is one lowercase ASCII token.
        debug_assert!(
            fold || needles.iter().all(|needle| {
                let mut tokens = col.tokenizer.tokenize(needle);
                needle.is_ascii()
                    && tokens.next().is_some_and(|token| token == *needle)
                    && tokens.next().is_none()
            }),
            "an unfolded contains needs one lowercase ASCII token"
        );
        let patterns = needles
            .iter()
            .map(|needle| OwnedPattern::Contains((*needle).to_owned()))
            .collect();
        self.walked_rows(column_id, patterns, fold, pool, budget, space)
            .await
    }

    /// For each of `patterns`, the Parquet rows of `column` holding a term the
    /// pattern matches (see [`WordPattern`]): `regexp_like(lower(column),
    /// pattern)`, answered from the dictionary. Every row holding a piece of the
    /// tokenizer's cut length comes back doubtful, as a match may cross the
    /// cut there; any other row is proven. Charged to `budget` and run on
    /// `pool` as [`Self::contains_rows`] is.
    ///
    /// Errors with `FtsError::UnknownColumn` when `column` is not FTS-indexed
    /// here, and with `FtsError::ExactNeedsAnalyzer` when this superfile
    /// indexed it with another analyzer than `split_by_non_alpha`.
    pub(crate) async fn word_rows(
        &self,
        column: &str,
        patterns: &[&WordPattern],
        pool: Option<&ThreadPool>,
        budget: Option<&Arc<ConnectionMemoryBudget>>,
        space: SetSpace,
    ) -> Result<(Vec<ContainsRows>, MatchWork), FtsError> {
        self.ensure_analyzer(column, SPLIT_BY_NON_ALPHA_TOKENIZER)?;
        let column_id = self.resolve_column_id(column)?;
        let patterns = patterns
            .iter()
            .map(|pattern| OwnedPattern::Words((*pattern).clone()))
            .collect();
        self.walked_rows(column_id, patterns, false, pool, budget, space)
            .await
    }

    /// For each of `fuzzy`, the Parquet rows of `column` holding a term with a word within its
    /// edits of its target (see [`FuzzyWord`]), from a walk of every term. Every row holding a
    /// piece of the tokenizer's cut length comes back doubtful, as a word may run across the cut
    /// there; any other row is proven. Charged and run as [`Self::word_rows`] is.
    ///
    /// Errors as [`Self::word_rows`] does.
    pub(crate) async fn fuzzy_rows(
        &self,
        column: &str,
        fuzzy: &[&FuzzyWord],
        pool: Option<&ThreadPool>,
        budget: Option<&Arc<ConnectionMemoryBudget>>,
        space: SetSpace,
    ) -> Result<(Vec<ContainsRows>, MatchWork), FtsError> {
        self.ensure_analyzer(column, SPLIT_BY_NON_ALPHA_TOKENIZER)?;
        let column_id = self.resolve_column_id(column)?;
        let patterns = fuzzy
            .iter()
            .map(|fuzzy| OwnedPattern::Fuzzy((*fuzzy).clone()))
            .collect();
        self.walked_rows(column_id, patterns, false, pool, budget, space)
            .await
    }

    /// The rows of each of `patterns` (all [`OwnedPattern::Contains`] or all
    /// [`OwnedPattern::Words`]) over column `column_id`, from one full walk of
    /// the dictionary and the unions of the terms it keeps. A `Contains` row a
    /// covered term proves is proven; a `Words` row holding a doubtful term (a
    /// piece of the cut length) is doubtful even where another term proves it. In `space`.
    async fn walked_rows(
        &self,
        column_id: u32,
        patterns: Vec<OwnedPattern>,
        fold: bool,
        pool: Option<&ThreadPool>,
        budget: Option<&Arc<ConnectionMemoryBudget>>,
        space: SetSpace,
    ) -> Result<(Vec<ContainsRows>, MatchWork), FtsError> {
        let col = &self.columns[column_id as usize];
        let mut work = MatchWork::default();
        if patterns.is_empty() {
            return Ok((Vec::new(), work));
        }
        // Word patterns and fuzzy words read each term as its lowercase, and a row holding a piece
        // of the cut length is doubtful under either.
        let words = matches!(
            patterns.first(),
            Some(OwnedPattern::Words(_) | OwnedPattern::Fuzzy(_))
        );
        let owned_column = col.name.clone();
        // The values the walk keeps are charged as it admits them.
        let charge = budget.map(ValueCharge::new).transpose()?;
        let prefixes = match words {
            true => self.word_prefixes(&patterns),
            false => None,
        };
        let (walked, walk_ns) = match prefixes {
            // Word patterns that each start a word with a literal, on a blob with a side
            // dictionary: their prefixes' blocks and the side dictionary hold every term they
            // may match.
            Some(prefixes) => {
                let reads = self
                    .word_prefix_reads(&owned_column, &prefixes, &mut work)
                    .await?;
                run_on_pool(pool, "word prefix walk", move || {
                    timed_section(|| {
                        walk_word_prefixes(&reads, &owned_column, &patterns, &prefixes, charge)
                    })
                })
                .await
                .map_err(|_| FtsError::TaskDropped("word prefix walk"))?
            }
            None => {
                let dict_bytes = self.dict_bytes_async().await?;
                work.planned_ranges += 1;
                let walks = vec![Walk::Full; patterns.len()];
                run_on_pool(pool, "contains walk", move || {
                    timed_section(|| {
                        walk_dictionary(
                            &dict_bytes,
                            &owned_column,
                            &patterns,
                            &walks,
                            // Only an `ILIKE` folds the long s into `s`; it lowercases to itself.
                            fold,
                            // No cap: an exact answer needs every covered term.
                            usize::MAX,
                            true,
                            Keep::Values,
                            charge,
                        )
                    })
                })
                .await
                .map_err(|_| FtsError::TaskDropped("contains walk"))?
            }
        };
        work.kernel_cpu_ns += walk_ns;
        // The charge is held until every needle's rows are unioned.
        let (walked, _values) = walked?;
        let mut out = Vec::with_capacity(walked.len());
        for walked in walked {
            let mut proven = self
                .union_rows(col, walked.proven, pool, budget, space, &mut work)
                .await?;
            let mut doubtful = self
                .union_rows(col, walked.doubtful, pool, budget, space, &mut work)
                .await?;
            if words {
                proven -= &doubtful;
            } else {
                doubtful -= &proven;
            }
            out.push(ContainsRows { proven, doubtful });
        }
        Ok((out, work))
    }

    /// Each of `patterns`' word prefix (see [`WordPattern::word_prefix`]) when every one has one
    /// and this blob has a side dictionary to hold the terms a prefix cannot find; `None` for
    /// the walk of every term.
    fn word_prefixes(&self, patterns: &[OwnedPattern]) -> Option<Vec<String>> {
        self.side_dict_range.as_ref()?;
        patterns
            .iter()
            .map(|pattern| match pattern {
                OwnedPattern::Words(words) => words.word_prefix(),
                _ => None,
            })
            .collect()
    }

    /// The reads [`walk_word_prefixes`] walks for `prefixes` of `column`: the term dictionary's
    /// index with the side dictionary, read once per reader, and each prefix's blocks, read
    /// together. A reader that holds the index (as one kept between queries does, with the side
    /// dictionary dropped as data) finds the blocks from it at once and reads them beside the side
    /// dictionary; one that holds neither reads the two together first, as the blocks' places
    /// are in the index.
    async fn word_prefix_reads(
        &self,
        column: &str,
        prefixes: &[String],
        work: &mut MatchWork,
    ) -> Result<WordPrefixReads, FtsError> {
        let Some(side) = self.side_dict_range.clone() else {
            return Err(FtsError::Read(ReadError::Malformed(
                "a word prefix walk on a blob without a side dictionary".into(),
            )));
        };
        let keys_at = self.dict_keys_at;
        let tail_len = self.dict_range.end - keys_at;
        let blocks_end = keys_at - self.dict_range.start;
        let (index, side_bytes, spans) = match self.dict_index.get() {
            Some(index) => {
                let index = index.clone();
                let block_spans = self.prefix_block_spans(column, prefixes, &index, tail_len)?;
                let ((side_bytes, side_reads), spans) = try_join!(
                    self.side_dict_body(side),
                    self.read_block_spans(block_spans)
                )?;
                work.planned_ranges += side_reads;
                (index, side_bytes, spans)
            }
            None => {
                let (index, side_bytes) = self.dict_index_and_side(keys_at, side, work).await?;
                let block_spans = self.prefix_block_spans(column, prefixes, &index, tail_len)?;
                let spans = self.read_block_spans(block_spans).await?;
                (index, side_bytes, spans)
            }
        };
        work.planned_ranges += spans.iter().flatten().count() as u64;
        Ok(WordPrefixReads {
            index,
            tail_len,
            blocks_end,
            side: side_bytes,
            spans,
        })
    }

    /// Each of `prefixes`' first block and the span of the term dictionary its blocks cover, from
    /// `index` (its first `tail_len` bytes are the dictionary's index); `None` for a prefix no
    /// block holds.
    fn prefix_block_spans(
        &self,
        column: &str,
        prefixes: &[String],
        index: &Bytes,
        tail_len: usize,
    ) -> Result<Vec<Option<(usize, Range<usize>)>>, FtsError> {
        let blocks_end = self.dict_keys_at - self.dict_range.start;
        let block_index = BlockIndex::open(&index[..tail_len], blocks_end)
            .map_err(|e| FtsError::Read(ReadError::Malformed(format!("fts dictionary: {e}"))))?;
        Ok(prefixes
            .iter()
            .map(|prefix| block_index.prefix_span(&make_key(column, prefix)))
            .collect())
    }

    /// The term dictionary's bytes over each of `spans`, read together.
    async fn read_block_spans(
        &self,
        spans: Vec<Option<(usize, Range<usize>)>>,
    ) -> Result<Vec<Option<(usize, Bytes)>>, FtsError> {
        let dict_start = self.dict_range.start;
        try_join_all(spans.into_iter().map(|span| async move {
            let Some((first, range)) = span else {
                return Ok(None);
            };
            let bytes = self
                .source
                .range_async(dict_start + range.start..dict_start + range.end)
                .await
                .map_err(|e| FtsError::RangeFetch {
                    what: "fts/dict blocks",
                    source: e,
                })?;
            Ok::<_, FtsError>(Some((first, bytes)))
        }))
        .await
    }

    /// The dictionary entry of each of `keys` (`None` for a key it lacks), read from the blocks
    /// the keys fall in, together, after the dictionary's index (read once per reader). A
    /// dictionary with no index apart from its blocks is read whole.
    pub(super) async fn block_entries(
        &self,
        keys: &[Vec<u8>],
        work: &mut MatchWork,
    ) -> Result<Vec<Option<DictEntry>>, FtsError> {
        let keys_at = self.dict_keys_at;
        if keys_at >= self.dict_range.end {
            let dict_bytes = self.dict_bytes_async().await?;
            work.planned_ranges += 1;
            let dict = Self::open_dict(&dict_bytes)?;
            return Ok(keys.iter().map(|key| dict.lookup(key)).collect());
        }
        let index = self.dict_index_bytes(keys_at, work).await?;
        let blocks_end = keys_at - self.dict_range.start;
        let block_index = BlockIndex::open(&index, blocks_end)
            .map_err(|e| FtsError::Read(ReadError::Malformed(format!("fts dictionary: {e}"))))?;
        let of_key: Vec<Option<usize>> =
            keys.iter().map(|key| block_index.block_for(key)).collect();
        let mut blocks: Vec<usize> = of_key.iter().flatten().copied().collect();
        blocks.sort_unstable();
        blocks.dedup();
        let spans = blocks
            .iter()
            .map(|&b| {
                let range = block_index.block_range(b).ok_or_else(|| {
                    FtsError::Read(ReadError::Malformed(
                        "fts dictionary: a block's range".into(),
                    ))
                })?;
                Ok(Some((b, range)))
            })
            .collect::<Result<Vec<_>, FtsError>>()?;
        work.planned_ranges += spans.len() as u64;
        let read = self.read_block_spans(spans).await?;
        Ok(of_key
            .iter()
            .zip(keys)
            .map(|(block, key)| {
                let at = blocks.binary_search(&(*block)?).ok()?;
                let (_, bytes) = read.get(at)?.as_ref()?;
                lookup_in_block(bytes, key)
            })
            .collect())
    }

    /// The term dictionary's index (key area, table and footer, from `keys_at`), read once per
    /// reader.
    async fn dict_index_bytes(
        &self,
        keys_at: usize,
        work: &mut MatchWork,
    ) -> Result<Bytes, FtsError> {
        let index_end = self.dict_range.end;
        Ok(self
            .dict_index
            .get_or_try_init(|| async {
                work.planned_ranges += 1;
                self.source
                    .range_async(keys_at..index_end)
                    .await
                    .map_err(|e| FtsError::RangeFetch {
                        what: "fts/dict index",
                        source: e,
                    })
            })
            .await?
            .clone())
    }

    /// The term dictionary's index (key area, table and footer, from `keys_at`) and the side
    /// dictionary's body (`side`, CRC checked for a reader that checks), each read once per reader.
    /// Read together, in one range, when neither is held; a reader that kept only the index (see
    /// [`FtsReader::without_query_data`]) reads the side dictionary alone. Callers arriving
    /// together share the read.
    async fn dict_index_and_side(
        &self,
        keys_at: usize,
        side: Range<usize>,
        work: &mut MatchWork,
    ) -> Result<(Bytes, Bytes), FtsError> {
        let index_end = self.dict_range.end;
        if let (Some(index), Some(side_body)) = (self.dict_index.get(), self.side_dict.get()) {
            return Ok((index.clone(), side_body.clone()));
        }
        // One read at a time: callers arriving together find what the first read and take it.
        let _reading = self.word_index_read.lock().await;
        if self.dict_index.get().is_none() && self.side_dict.get().is_none() {
            work.planned_ranges += 1;
            // The side dictionary's CRC comes with it, for a reader that checks.
            let with_crc = self
                .source
                .range_async(keys_at..side.end + format::CRC_BYTES)
                .await
                .map_err(|e| FtsError::RangeFetch {
                    what: "fts/word index",
                    source: e,
                })?;
            let side_body =
                self.checked_side_body(&with_crc.slice(side.start - keys_at..), &side)?;
            let _ = self.dict_index.set(with_crc.slice(..index_end - keys_at));
            let _ = self.side_dict.set(side_body);
        }
        let index = self.dict_index_bytes(keys_at, work).await?;
        let (side_body, side_reads) = self.side_dict_body(side).await?;
        work.planned_ranges += side_reads;
        Ok((index, side_body))
    }

    /// The side dictionary's body (`side`, CRC checked for a reader that checks), read once per
    /// reader, with the reads it took: 1 when this call read it, 0 when it was held.
    async fn side_dict_body(&self, side: Range<usize>) -> Result<(Bytes, u64), FtsError> {
        let mut reads = 0;
        let body = self
            .side_dict
            .get_or_try_init(|| async {
                reads = 1;
                let with_crc = self
                    .source
                    .range_async(side.start..side.end + format::CRC_BYTES)
                    .await
                    .map_err(|e| FtsError::RangeFetch {
                        what: "fts/side dict",
                        source: e,
                    })?;
                self.checked_side_body(&with_crc, &side)
            })
            .await?
            .clone();
        Ok((body, reads))
    }

    /// The side dictionary's body from `side_with_crc`, its bytes over `side` followed by their
    /// CRC, which a reader that checks compares.
    fn checked_side_body(
        &self,
        side_with_crc: &Bytes,
        side: &Range<usize>,
    ) -> Result<Bytes, FtsError> {
        let body = side_with_crc.slice(..side.len());
        if self.verify_crc && read_u32_le(&side_with_crc[side.len()..]) != crc32c(&body) {
            return Err(FtsError::Read(ReadError::ChecksumMismatch {
                section: "fts/side dict",
                column: String::new(),
            }));
        }
        Ok(body)
    }

    /// For each of `terms`, the Parquet rows of `column` that hold the term
    /// as one of their tokens: the term's own postings, through the same
    /// cursors [`Self::token_match`] walks, served from `prefetched` (the
    /// table's term index) where it holds the term. Every row is proven
    /// ([`ContainsRows::doubtful`] is empty): the rows a term's postings hold
    /// are by definition the rows that have it as a token. The caller asks
    /// for the terms `analyzer` gives a value (the tokens `standard` gives
    /// for a `text_match`, the whole value under `keyword` for an equality),
    /// so each term is looked up as that analyzer wrote it. One result per
    /// term, in order; a term the column never indexed has no rows. The
    /// dictionary, for terms the memo lacks, is read through `dict`; a term's
    /// many postings are decoded on `pool`.
    ///
    /// Errors as [`Self::contains_rows`] does: `FtsError::UnknownColumn`
    /// when `column` is not FTS-indexed here, `FtsError::ExactNeedsAnalyzer`
    /// when this superfile indexed it with another analyzer than `analyzer`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) async fn term_rows(
        &self,
        column: &str,
        analyzer: &'static str,
        terms: &[&str],
        prefetched: Option<&FetchedTermMemo>,
        dict: &QueryDict,
        space: SetSpace,
        pool: Option<&ThreadPool>,
    ) -> Result<(Vec<ContainsRows>, MatchWork), FtsError> {
        self.ensure_analyzer(column, analyzer)?;
        let mut work = MatchWork::default();
        let mut out = Vec::with_capacity(terms.len());
        for term in terms {
            let (proven, term_work) = match space {
                // A blob in row order stores each row under its own number: its ids are its rows,
                // and the term's bitmap of them is the rows' bitmap, with no list between.
                SetSpace::BlobIds => {
                    self.term_blob_id_bitmap(column, term, prefetched, dict, pool)
                        .await?
                }
                SetSpace::Rows if !self.has_doc_map() => {
                    self.term_blob_id_bitmap(column, term, prefetched, dict, pool)
                        .await?
                }
                SetSpace::Rows => {
                    let (ids, term_work) = self
                        .term_blob_ids(column, term, prefetched, dict, pool)
                        .await?;
                    (row_bitmap(&self.ids_to_rows_async(ids).await?), term_work)
                }
            };
            work.merge(term_work);
            out.push(ContainsRows {
                proven,
                doubtful: RoaringBitmap::new(),
            });
        }
        Ok((out, work))
    }

    fn ensure_analyzer(&self, column: &str, analyzer: &'static str) -> Result<(), FtsError> {
        let column_id = self.resolve_column_id(column)?;
        let indexed = self.columns[column_id as usize].tokenizer.name();
        // Postings match the text only under the analyzer that indexed it.
        if indexed != analyzer {
            return Err(FtsError::ExactNeedsAnalyzer {
                column: column.to_owned(),
                analyzer: indexed.to_owned(),
                expected: analyzer,
            });
        }
        Ok(())
    }

    /// The rows of `column` that hold `words` and `phrases` under `mode`, all
    /// proven; phrases are read from the positions. A column without positions
    /// is [`FtsError::PositionsUnavailable`]. Where the term index has not
    /// located a term, this reads its own copy of the dictionary.
    #[allow(clippy::too_many_arguments)]
    pub(crate) async fn text_rows(
        &self,
        column: &str,
        analyzer: &'static str,
        words: &[&str],
        phrases: &[Phrase<String>],
        mode: BoolMode,
        prefetched: Option<&FetchedTermMemo>,
        pool: Option<&ThreadPool>,
        space: SetSpace,
    ) -> Result<(ContainsRows, MatchWork), FtsError> {
        self.ensure_analyzer(column, analyzer)?;
        let (ids, work) = self
            .atoms_match_blob_ids_prefetched(column, words, phrases, mode, prefetched, pool)
            .await?;
        let proven = match space {
            SetSpace::BlobIds => blob_id_bitmap(&ids),
            SetSpace::Rows => row_bitmap(&self.ids_to_rows_async(ids).await?),
        };
        let rows = ContainsRows {
            proven,
            doubtful: RoaringBitmap::new(),
        };
        Ok((rows, work))
    }

    /// The Parquet rows the postings behind `values` hold, unioned. Inline
    /// (df=1) values carry their document; the rest are fetched in waves
    /// of at most [`CONTAINS_FETCH_BATCH_BYTES`] on this runtime and ORed
    /// into one document bitset on `pool`, each wave's bytes released
    /// before the next is fetched. The documents become rows last: a merged superfile numbers
    /// them in an order of its own. Through the doc map on `pool` when the file holds it or keeps
    /// it within the heap budget, else in one pass over the map's pages
    /// ([`Self::bitmap_rows_in_pages`]). A blob in row order needs neither, and nor does a union
    /// asked for in [`SetSpace::BlobIds`], which keeps the documents as they are. The map is read while
    /// the postings are, not after them: a cold file then waits on the store once. The bitset and
    /// each postings wave are charged to `budget` while held.
    async fn union_rows(
        &self,
        col: &ColumnMeta,
        values: Vec<DictEntry>,
        pool: Option<&ThreadPool>,
        budget: Option<&Arc<ConnectionMemoryBudget>>,
        space: SetSpace,
        work: &mut MatchWork,
    ) -> Result<RoaringBitmap, FtsError> {
        if values.is_empty() {
            return Ok(RoaringBitmap::new());
        }
        let n_docs = self.n_docs;
        let mut inline: Vec<u32> = Vec::new();
        let mut bodies: Vec<TermBody> = Vec::new();
        for value in values {
            match value {
                DictEntry::Inline { doc_id, .. } => inline.push(doc_id),
                DictEntry::Pfor {
                    metadata_offset,
                    postings_length,
                    short,
                } => bodies.push(TermBody {
                    metadata_offset: metadata_offset as usize,
                    length: postings_length as usize,
                    short,
                }),
            }
        }
        let words = n_docs as usize / u64::BITS as usize + 1;
        let _bits = reserve_exact(budget, words * size_of::<u64>(), "row bitset")?;
        let mut bits = vec![0u64; words];
        let postings = async {
            let mut rest = bodies.as_slice();
            while !rest.is_empty() {
                let (wave, tail) = rest.split_at(wave_len(rest));
                rest = tail;
                // Released once this wave is unioned, before the next is fetched.
                let _held = reserve_exact(
                    budget,
                    wave.iter().map(|body| body.length).sum(),
                    "postings",
                )?;
                let refs: Vec<(usize, usize)> = wave
                    .iter()
                    .map(|body| (body.metadata_offset, body.length))
                    .collect();
                let fetched = self.fetch_term_postings(&refs).await?;
                let fetched_bytes: usize = fetched.iter().map(|b| b.len()).sum();
                work.postings_bytes += fetched_bytes as u64;
                // One range per body, as a match's build counts.
                work.planned_ranges += wave.len() as u64;
                let forms: Vec<bool> = wave.iter().map(|body| body.short).collect();
                let col = col.clone();
                let (ored, ns) = run_on_pool(pool, "contains union", move || {
                    timed_section(|| {
                        let mut scratch = [0u32; BLOCK_LEN];
                        for (bytes, short) in fetched.into_iter().zip(forms) {
                            let cursor = TermCursor::for_body(
                                bytes,
                                short,
                                &col,
                                TermIdf::Absent,
                                UNWEIGHTED,
                                CursorUse::Count,
                                None,
                            )?;
                            // The bitset spans this blob's documents; a list
                            // reaching past them is a damaged blob, refused
                            // before it can index out of the bitset.
                            if cursor
                                .blocks
                                .last()
                                .is_some_and(|b| b.last_doc_id >= n_docs)
                            {
                                return Err(posting_past_documents());
                            }
                            or_cursor_into_bitset(&mut bits, &cursor, &mut scratch);
                        }
                        Ok(bits)
                    })
                })
                .await
                .map_err(|_| FtsError::TaskDropped("contains union"))?;
                work.kernel_cpu_ns += ns;
                bits = ored?;
            }
            Ok::<_, FtsError>(bits)
        };
        // Some value matched (an empty set returned above), so the documents
        // are not empty and need the map, if the file has one and rows are asked for.
        let map = async {
            match space == SetSpace::Rows && self.has_doc_map() {
                true => Ok(self.kept_doc_map_within_budget().await?.cloned()),
                false => Ok::<_, FtsError>(None),
            }
        };
        let (bits, map) = try_join!(postings, map)?;
        let through_map = map.is_some() || space == SetSpace::BlobIds || !self.has_doc_map();
        let (docs, ns) = run_on_pool(pool, "contains rows", move || {
            timed_section(|| {
                let docs = documents_of(bits, &inline, n_docs)?;
                Ok::<_, FtsError>(match map {
                    Some(map) => docs
                        .iter()
                        .map(|d| map.row_of(FtsDocId::new(d)).get())
                        .collect(),
                    None => docs,
                })
            })
        })
        .await
        .map_err(|_| FtsError::TaskDropped("contains rows"))?;
        work.kernel_cpu_ns += ns;
        let docs = docs?;
        if through_map {
            return Ok(docs);
        }
        // No map kept: the documents still name blob ids.
        self.bitmap_rows_in_pages(&docs).await
    }
}

/// A posting that names a document past the end of its blob.
fn posting_past_documents() -> FtsError {
    FtsError::Read(ReadError::Malformed(
        "fts posting names a document past the blob's end".into(),
    ))
}

/// The documents set in `bits` or listed in `inline`.
fn documents_of(
    mut bits: Vec<u64>,
    inline: &[u32],
    n_docs: u32,
) -> Result<RoaringBitmap, FtsError> {
    for &doc in inline {
        if doc >= n_docs {
            return Err(posting_past_documents());
        }
        bits[(doc / u64::BITS) as usize] |= 1u64 << (doc % u64::BITS);
    }
    // The bitset's last word runs past the blob's last document; a bit set
    // there came from a damaged posting body.
    let past = (n_docs as usize).div_ceil(u64::BITS as usize);
    let tail = n_docs % u64::BITS;
    let damaged = bits[past.min(bits.len())..].iter().any(|&word| word != 0)
        || (tail != 0 && past > 0 && bits.get(past - 1).is_some_and(|&word| word >> tail != 0));
    if damaged {
        return Err(posting_past_documents());
    }
    Ok(bitset_bitmap(&bits))
}

/// Charge `admitted` values to `charge`, when the walk carries one. `false`,
/// with the refusal left in `refused`, once the budget says no: the walk
/// stops there.
fn charge_admitted(
    charge: &mut Option<ValueCharge>,
    admitted: usize,
    refused: &mut Option<FtsError>,
) -> bool {
    let Some(charge) = charge.as_mut() else {
        return true;
    };
    match charge.cover(admitted) {
        Ok(()) => true,
        Err(refusal) => {
            *refused = Some(refusal);
            false
        }
    }
}

/// What a walk of every term makes of `term` for `pattern`: `None` when the pattern neither
/// covers it nor may cross a tokenizer cut at it, else whether its rows are doubtful (a covered
/// term proves them unless `ILIKE`'s dotted-I exception applies; a term holding only the head of a
/// match across a cut is admitted doubtful, for the caller to check the text). `view` is `term`
/// as the pattern compares it.
fn walk_verdict(pattern: TermPattern<'_>, term: &str, view: &str, fold: bool) -> Option<bool> {
    if pattern.covers(view) {
        Some(pattern.doubtful_cover(term, fold))
    } else if pattern.crosses_cut(term, view) {
        Some(true)
    } else {
        None
    }
}

/// The reads [`walk_word_prefixes`] walks: the term dictionary's index (`index`, from its key
/// area), the side dictionary (`side`), and for each pattern the blocks that may hold its word
/// prefix, with the first one's number.
struct WordPrefixReads {
    index: Bytes,
    /// Bytes of `index` that are the term dictionary's index (key area, table and footer).
    tail_len: usize,
    /// Where the term dictionary's blocks end and its key area starts, in the dictionary.
    blocks_end: usize,
    /// The side dictionary's body.
    side: Bytes,
    spans: Vec<Option<(usize, Bytes)>>,
}

/// The CPU half of [`FtsReader::word_rows`] on a blob with a side dictionary: for each of
/// `patterns`, the terms under its word prefix in `reads`' blocks and the side dictionary's terms
/// of `column`, each judged as a walk of every term would ([`walk_verdict`]). A side term under
/// the prefix is in the blocks too, and is judged there once. Charged as
/// [`walk_dictionary`] charges.
fn walk_word_prefixes(
    reads: &WordPrefixReads,
    column: &str,
    patterns: &[OwnedPattern],
    prefixes: &[String],
    mut charge: Option<ValueCharge>,
) -> Result<(Vec<Collected>, Option<ValueCharge>), FtsError> {
    let malformed =
        |e: String| FtsError::Read(ReadError::Malformed(format!("fts dictionary: {e}")));
    let index =
        BlockIndex::open(&reads.index[..reads.tail_len], reads.blocks_end).map_err(malformed)?;
    let side = TermBlocks::open(&reads.side).map_err(malformed)?;
    let term_start = make_key(column, "").len();
    let mut bad_key = false;
    let mut refused: Option<FtsError> = None;
    let mut admitted = 0usize;
    let mut collected: Vec<Collected> = patterns.iter().map(|_| Collected::new()).collect();
    for (((slot, pattern), prefix), span) in collected
        .iter_mut()
        .zip(patterns)
        .zip(prefixes)
        .zip(&reads.spans)
    {
        let pattern = pattern.borrow();
        let mut offer = |key: &[u8], value: DictEntry, skip_prefixed: bool| -> bool {
            if bad_key || refused.is_some() {
                return false;
            }
            let Ok(term) = str::from_utf8(&key[term_start..]) else {
                bad_key = true;
                return false;
            };
            if skip_prefixed && term.starts_with(prefix.as_str()) {
                return true;
            }
            if let Some(doubtful) = walk_verdict(pattern, term, term, false) {
                if !slot.admit(term, value, doubtful, Keep::Values, usize::MAX) {
                    return false;
                }
                admitted += 1;
            }
            charge_admitted(&mut charge, admitted, &mut refused)
        };
        if let Some((first, blocks)) = span {
            index.for_each_prefix_in_span(
                blocks,
                *first,
                &make_key(column, prefix),
                |key, value| offer(key, value, false),
            );
        }
        side.for_each_prefix(&make_key(column, ""), |key, value| offer(key, value, true));
        if bad_key || refused.is_some() {
            break;
        }
    }
    if let Some(refusal) = refused {
        return Err(refusal);
    }
    if bad_key {
        return Err(non_utf8_key());
    }
    Ok((collected, charge))
}

/// The CPU half of [`FtsReader::expand_terms`] and
/// [`FtsReader::contains_rows`]: one pass over the fetched dictionary that
/// fills every pattern's collector, keeping what `keep` names. Runs on the
/// reader pool, so it takes owned inputs. With a `charge`, the values it
/// admits are charged to its budget as it goes (a refusal ends the walk
/// with `FtsError::OverBudget`), and the charge comes back with the
/// collectors for the caller to hold while it uses them.
fn walk_dictionary(
    dict_bytes: &[u8],
    column: &str,
    patterns: &[OwnedPattern],
    walks: &[Walk],
    fold: bool,
    max_terms: usize,
    allow_full_walk: bool,
    keep: Keep,
    mut charge: Option<ValueCharge>,
) -> Result<(Vec<Collected>, Option<ValueCharge>), FtsError> {
    let dict = FtsReader::open_dict(dict_bytes)?;
    let mut collected: Vec<Collected> = patterns.iter().map(|_| Collected::new()).collect();
    // Every key in the column's range starts with `<column>\x1F`; the
    // term is what follows. `for_each_prefix` only visits keys carrying
    // the prefix it was given, and every prefix below begins with that
    // column key, so the slice never runs past a key. A key that is not
    // UTF-8 ends the walk with an error (see `non_utf8_key`), as does a
    // refused charge.
    let term_start = make_key(column, "").len();
    let mut bad_key = false;
    let mut refused: Option<FtsError> = None;
    let mut admitted = 0usize;
    for ((slot, pattern), walk) in collected.iter_mut().zip(patterns).zip(walks) {
        if bad_key || refused.is_some() {
            break;
        }
        if *walk == Walk::Subtree {
            dict.for_each_prefix(&make_key(column, pattern.borrow().text()), |key, value| {
                let Ok(term) = str::from_utf8(&key[term_start..]) else {
                    bad_key = true;
                    return false;
                };
                if !slot.admit(term, value, false, keep, max_terms) {
                    return false;
                }
                admitted += 1;
                charge_admitted(&mut charge, admitted, &mut refused)
            });
        }
    }
    let mut full: Vec<usize> = (0..patterns.len())
        .filter(|&i| walks[i] == Walk::Full && allow_full_walk)
        .collect();
    if !full.is_empty() && !bad_key && refused.is_none() {
        dict.for_each_prefix(&make_key(column, ""), |key, value| {
            let Ok(term) = str::from_utf8(&key[term_start..]) else {
                bad_key = true;
                return false;
            };
            let view = if fold {
                fold_term(term)
            } else {
                Cow::Borrowed(term)
            };
            // A covered term proves its rows unless `ILIKE`'s dotted-I
            // exception applies. A term holding only the head of a match
            // that crosses a tokenizer cut is admitted too, as doubtful:
            // its row may match, and the caller checks the text.
            full.retain(|&i| {
                let Some(doubtful) = walk_verdict(patterns[i].borrow(), term, &view, fold) else {
                    return true;
                };
                let kept = collected[i].admit(term, value, doubtful, keep, max_terms);
                admitted += usize::from(kept);
                kept
            });
            // Stop once the budget refuses, or every full-walk pattern has
            // hit its cap.
            charge_admitted(&mut charge, admitted, &mut refused) && !full.is_empty()
        });
    }
    if let Some(refusal) = refused {
        return Err(refusal);
    }
    if bad_key {
        return Err(non_utf8_key());
    }
    Ok((collected, charge))
}

#[cfg(test)]
mod tests {
    use std::{
        path::Path,
        sync::atomic::{AtomicUsize, Ordering},
        time::Duration,
    };

    use arrow::{
        array::{BooleanArray, Scalar, StringArray},
        compute::{kernels::comparison::ilike, regexp_is_match_scalar},
    };
    use async_trait::async_trait;
    use bytes::Bytes;
    use futures::future::join_all;
    use tokio::{runtime::Runtime, time::sleep};

    use super::{
        super::{
            metadata::OpenOptions,
            test_util::{
                AsyncOnlySource, build_blob, build_standard_blob, build_standard_blob_with,
                build_standard_fold_blob,
            },
        },
        *,
    };
    use crate::{
        superfile::{
            format::fts::{VERSION_V11, VERSION_V12, hdr},
            fts::{
                bm25::Bm25Params,
                builder::{FtsBuilder, SIDE_DICTIONARY_MAX_BYTES},
                json_path::{
                    JsonPathTokenizer, MAX_TERM_BYTES, PathStep, STRING_HEAD_BYTES, encode_path,
                },
                tokenize::{MAX_TOKEN_CHARS, SplitByNonAlphaTokenizer},
            },
            lazy_source::{LazyByteSource, LazyByteSourceError},
        },
        utils::terms::{DictEntry, TermDictBuilder},
    };

    /// How long each read of an [`OverlapSource`] takes, long enough that
    /// reads started together are in flight together.
    const OVERLAP_READ_DELAY: Duration = Duration::from_millis(20);
    /// Dependent rounds of a word-prefix walk on a reader that kept the dictionary's index: the
    /// side dictionary with the prefix's blocks, then the postings.
    const KEPT_PREFIX_WALK_ROUNDS: usize = 2;

    /// [`AsyncOnlySource`] whose every read takes [`OVERLAP_READ_DELAY`],
    /// counting the most reads ever in flight at once.
    struct OverlapSource {
        inner: AsyncOnlySource,
        in_flight: AtomicUsize,
        most: AtomicUsize,
        /// Bytes every read asked for, added up.
        bytes: AtomicUsize,
        /// Reads made.
        reads: AtomicUsize,
        /// Reads that started with no other read in flight: the dependent rounds a sequence of
        /// reads took.
        waves: AtomicUsize,
    }

    impl OverlapSource {
        fn new(blob: Bytes) -> Self {
            Self {
                inner: AsyncOnlySource(blob),
                in_flight: AtomicUsize::new(0),
                most: AtomicUsize::new(0),
                bytes: AtomicUsize::new(0),
                reads: AtomicUsize::new(0),
                waves: AtomicUsize::new(0),
            }
        }
    }

    #[async_trait]
    impl LazyByteSource for OverlapSource {
        fn size(&self) -> u64 {
            self.inner.size()
        }

        async fn range(&self, start: u64, len: u64) -> Result<Bytes, LazyByteSourceError> {
            self.bytes.fetch_add(len as usize, Ordering::SeqCst);
            self.reads.fetch_add(1, Ordering::SeqCst);
            let now = self.in_flight.fetch_add(1, Ordering::SeqCst) + 1;
            if now == 1 {
                self.waves.fetch_add(1, Ordering::SeqCst);
            }
            self.most.fetch_max(now, Ordering::SeqCst);
            sleep(OVERLAP_READ_DELAY).await;
            self.in_flight.fetch_sub(1, Ordering::SeqCst);
            self.inner.range(start, len).await
        }

        fn try_get_range_sync(&self, _start: u64, _len: u64) -> Option<Bytes> {
            None
        }
    }

    /// `split_by_non_alpha` answers a substring exactly only for a needle of
    /// ASCII letters and digits; a `standard` token with a joiner is two
    /// terms there. Other analyzers answer none.
    #[test]
    fn a_split_by_non_alpha_superfile_answers_only_letter_and_digit_needles() {
        assert!(contains_answered_under(
            STANDARD_TOKENIZER,
            &["don't", "3.5"]
        ));
        assert!(contains_answered_under(
            SPLIT_BY_NON_ALPHA_TOKENIZER,
            &["email", "k8s"]
        ));
        for needle in ["don't", "3.5", "send_email", "café"] {
            assert!(
                !contains_answered_under(SPLIT_BY_NON_ALPHA_TOKENIZER, &["email", needle]),
                "{needle}"
            );
        }
        assert!(!contains_answered_under("pattern", &["email"]));
        assert!(!contains_answered_under("keyword", &["email"]));
    }

    /// Generous cap so a test never trips the too-many fallback by accident.
    const MAX_TERMS: usize = 64;

    /// A `body` column analyzed by `standard` plus the English stemmer.
    const STEMMED_BODY_JSON: &str =
        r#"[{"name":"body","tokenizer":"standard","k1":1.2,"b":0.75,"stemmer":"english"}]"#;

    fn expand_all(
        r: &FtsReader,
        patterns: &[TermPattern<'_>],
        fold: bool,
        max_terms: usize,
    ) -> (Vec<Option<Vec<String>>>, MatchWork) {
        let rt = Runtime::new().expect("runtime");
        rt.block_on(r.expand_terms(
            "body",
            patterns,
            fold,
            max_terms,
            true,
            None,
            &QueryDict::default(),
        ))
        .expect("expand_terms")
    }

    fn expand(r: &FtsReader, pattern: TermPattern<'_>, max_terms: usize) -> Option<Vec<String>> {
        expand_all(r, &[pattern], false, max_terms).0.remove(0)
    }

    fn expand_fold(r: &FtsReader, pattern: TermPattern<'_>) -> Option<Vec<String>> {
        expand_all(r, &[pattern], true, MAX_TERMS).0.remove(0)
    }

    fn owned(terms: &[&str]) -> Option<Vec<String>> {
        Some(terms.iter().map(|t| (*t).to_owned()).collect())
    }

    #[test]
    fn a_json_column_lists_its_paths_with_their_rows() {
        let long_key = "k".repeat(MAX_TERM_BYTES);
        let docs = [
            r#"{"user":{"name":"ann"},"tags":["a","b"]}"#.to_owned(),
            r#"{"user":{"name":"bob","age":3}}"#.to_owned(),
            r#"{"tags":[]}"#.to_owned(),
            format!(r#"{{"{long_key}":1,"user":null}}"#),
        ];
        let mut b = FtsBuilder::new();
        b.register_column_with_tokenizer(
            "body".into(),
            false,
            Arc::new(JsonPathTokenizer::default()),
            Bm25Params::STANDARD,
        )
        .expect("register column");
        for (row, doc) in docs.iter().enumerate() {
            b.add_doc(0, row as u32, doc).expect("add doc");
        }
        let blob = Bytes::from(b.finish().expect("finish"));
        let json = r#"[{"name":"body","tokenizer":"json_path","k1":1.2,"b":0.75}]"#;
        let r = FtsReader::open(blob, json).expect("open");
        let rt = Runtime::new().expect("runtime");
        let listed = rt.block_on(r.json_paths("body", None)).expect("paths");
        let key = PathStep::Key;
        let mut want = vec![
            (encode_path(&[key("tags")]), 2),
            (encode_path(&[key("tags"), PathStep::At(0)]), 1),
            (encode_path(&[key("user")]), 3),
            (encode_path(&[key("user"), key("age")]), 1),
            (encode_path(&[key("user"), key("name")]), 2),
        ];
        want.sort();
        assert_eq!(listed.paths, want);
        // The over-long key is the one path the index could not hold.
        assert_eq!(listed.unindexed_rows, 1);
        let missing = rt.block_on(r.json_paths("nope", None)).expect("paths");
        assert_eq!(missing, ColumnPaths::default());
    }

    /// A path's strings are listed with the rows holding each, a string past
    /// a head's length by its head and marked as not whole. A number has no
    /// value term, another path's strings are not listed, and a document
    /// that stops parsing part way is counted as partly unread.
    #[test]
    fn a_json_path_lists_its_strings_with_their_rows() {
        let long = "a".repeat(300);
        let near = "b".repeat(STRING_HEAD_BYTES - 2);
        let docs = [
            r#"{"user":{"name":"ann"},"plan":"pro"}"#.to_owned(),
            r#"{"user":{"name":"ann","age":3}}"#.to_owned(),
            r#"{"user":{"name":"bob"}}"#.to_owned(),
            r#"{"user":{"name":7}}"#.to_owned(),
            format!(r#"{{"user":{{"name":"{long}"}}}}"#),
            format!(r#"{{"user":{{"name":"{near}"}}}}"#),
            r#"{"user":{"name":"cy"#.to_owned(),
        ];
        let mut b = FtsBuilder::new();
        b.register_column_with_tokenizer(
            "body".into(),
            false,
            Arc::new(JsonPathTokenizer::default()),
            Bm25Params::STANDARD,
        )
        .expect("register column");
        for (row, doc) in docs.iter().enumerate() {
            b.add_doc(0, row as u32, doc).expect("add doc");
        }
        let blob = Bytes::from(b.finish().expect("finish"));
        let json = r#"[{"name":"body","tokenizer":"json_path","k1":1.2,"b":0.75}]"#;
        let r = FtsReader::open(blob, json).expect("open");
        let rt = Runtime::new().expect("runtime");
        let key = PathStep::Key;
        let name = encode_path(&[key("user"), key("name")]);
        let plan = encode_path(&[key("plan")]);
        let age = encode_path(&[key("user"), key("age")]);
        let user = encode_path(&[key("user")]);
        let listed = rt
            .block_on(r.json_path_strings("body", &[&name, &plan, &age, &user], None))
            .expect("strings");
        let string = |head: &str, rows: u64, whole: bool| PathString {
            head: head.to_owned(),
            rows,
            whole,
        };
        assert_eq!(listed.unindexed_rows, 1);
        assert_eq!(
            listed.paths[0],
            vec![
                string("a".repeat(STRING_HEAD_BYTES).as_str(), 1, false),
                string("ann", 2, true),
                string(&near, 1, false),
                string("bob", 1, true),
            ]
        );
        assert_eq!(listed.paths[1], vec![string("pro", 1, true)]);
        assert!(listed.paths[2].is_empty());
        assert!(listed.paths[3].is_empty());
        assert_eq!(
            rt.block_on(r.json_path_strings("nope", &[&plan], None))
                .expect("strings"),
            PathStrings {
                paths: vec![Vec::new()],
                unindexed_rows: 0,
            }
        );
    }

    #[test]
    fn each_pattern_shape_covers_the_right_terms() {
        // Vocabulary: a, async, boot, is, java, runtime, rust, spring, tokio.
        let (blob, json) = build_blob();
        let r = FtsReader::open(blob, &json).expect("open");
        assert_eq!(
            expand(&r, TermPattern::Prefix("ru"), MAX_TERMS),
            owned(&["runtime", "rust"]),
            "a prefix walks only its subtree, in lex order"
        );
        assert_eq!(
            expand(&r, TermPattern::Suffix("me"), MAX_TERMS),
            owned(&["runtime"])
        );
        assert_eq!(
            expand(&r, TermPattern::Contains("o"), MAX_TERMS),
            owned(&["boot", "tokio"])
        );
        assert_eq!(
            expand(&r, TermPattern::Exact("rust"), MAX_TERMS),
            owned(&["rust"]),
            "an exact token is its own expansion"
        );
        assert_eq!(
            expand(&r, TermPattern::Contains("zzz"), MAX_TERMS),
            Some(Vec::new()),
            "nothing qualifies ⇒ an empty (not absent) expansion"
        );
    }

    #[test]
    fn several_patterns_expand_in_one_dictionary_pass() {
        // Two open-left tokens, a prefix and an exact token: one dictionary
        // fetch, each slot exactly what the single-pattern calls return.
        let (blob, json) = build_blob();
        let r = FtsReader::open(blob, &json).expect("open");
        let (out, work) = expand_all(
            &r,
            &[
                TermPattern::Contains("o"),
                TermPattern::Suffix("me"),
                TermPattern::Exact("rust"),
                TermPattern::Prefix("ja"),
            ],
            false,
            MAX_TERMS,
        );
        assert_eq!(
            out,
            vec![
                owned(&["boot", "tokio"]),
                owned(&["runtime"]),
                owned(&["rust"]),
                owned(&["java"]),
            ]
        );
        assert_eq!(
            work.planned_ranges, 1,
            "one dictionary fetch for the whole leaf"
        );
    }

    #[test]
    fn a_disallowed_full_walk_leaves_the_pattern_unanswered() {
        // The caller judged the whole-column walk dearer than the scan: the
        // suffix and infix tokens come back `None`, the prefix token still
        // walks its subtree, the exact token is untouched, and the term
        // dictionary is still fetched once for the subtree walk.
        let (blob, json) = build_blob();
        let r = FtsReader::open(blob, &json).expect("open");
        let rt = Runtime::new().expect("runtime");
        let (out, work) = rt
            .block_on(r.expand_terms(
                "body",
                &[
                    TermPattern::Contains("o"),
                    TermPattern::Suffix("me"),
                    TermPattern::Prefix("ja"),
                    TermPattern::Exact("rust"),
                ],
                false,
                MAX_TERMS,
                false,
                None,
                &QueryDict::default(),
            ))
            .expect("expand_terms");
        assert_eq!(out, vec![None, None, owned(&["java"]), owned(&["rust"])]);
        assert_eq!(work.planned_ranges, 1);
        // Nothing but full-walk patterns: no dictionary fetch at all.
        let (out, work) = rt
            .block_on(r.expand_terms(
                "body",
                &[TermPattern::Contains("o")],
                false,
                MAX_TERMS,
                false,
                None,
                &QueryDict::default(),
            ))
            .expect("expand_terms");
        assert_eq!(out, vec![None]);
        assert_eq!(work.planned_ranges, 0);
    }

    #[test]
    fn folding_finds_the_long_s_spellings_a_case_insensitive_match_admits() {
        // Terms: k, kelvin, riſe, rise, set, sun, sunset, ſun (lex order
        // puts `ſ…` after every ASCII-initial term).
        let (blob, json) = build_standard_fold_blob();
        let r = FtsReader::open(blob, &json).expect("open");
        // Case-sensitive: byte-exact, the long-s spellings are not covered
        // (`ſun` shares the bytes `un`, not `su`).
        assert_eq!(
            expand(&r, TermPattern::Prefix("su"), MAX_TERMS),
            owned(&["sun", "sunset"])
        );
        assert_eq!(
            expand(&r, TermPattern::Contains("su"), MAX_TERMS),
            owned(&["sun", "sunset"])
        );
        assert_eq!(
            expand(&r, TermPattern::Exact("sun"), MAX_TERMS),
            owned(&["sun"])
        );
        // Folded: every shape sees `ſ` as `s`.
        assert_eq!(
            expand_fold(&r, TermPattern::Exact("sun")),
            owned(&["sun", "ſun"]),
            "an exact token holding `s` walks for its `ſ` spelling"
        );
        assert_eq!(
            expand_fold(&r, TermPattern::Prefix("su")),
            owned(&["sun", "sunset", "ſun"])
        );
        assert_eq!(
            expand_fold(&r, TermPattern::Suffix("se")),
            owned(&["rise", "riſe"])
        );
        assert_eq!(
            expand_fold(&r, TermPattern::Contains("su")),
            owned(&["sun", "sunset", "ſun"])
        );
        // The Kelvin sign was lowercased to `k` at index time, so a folded
        // token without an `s` needs no walk at all.
        let (out, work) = expand_all(&r, &[TermPattern::Exact("kelvin")], true, MAX_TERMS);
        assert_eq!(out, vec![owned(&["kelvin"])]);
        assert_eq!(work.planned_ranges, 0);
        assert_eq!(
            expand_fold(&r, TermPattern::Suffix("k")),
            owned(&["k"]),
            "the indexed term is already `k`"
        );
    }

    /// Characters planted ahead of the word in the cut fixtures: one short
    /// of the tokenizer's cut, so the word's first character ends the
    /// first piece.
    const HEAD_RUN: usize = MAX_TOKEN_CHARS - 1;

    #[test]
    fn a_match_crossing_a_tokenizer_cut_is_found_through_the_piece_before_it() {
        // `x…xBBC` (254 x's) is indexed as `x…xb` (the cut length) and
        // `bc`, so no term holds `bbc`. The piece before the cut ends with
        // `b`, a head of `bbc`, which is how an open-left token still
        // finds the row. `x…xbb cz` (253 x's) is a near miss the dictionary
        // cannot tell apart — its 255-character word ends with `bb` — and
        // is admitted too; a caller verifies what it keeps.
        let cut = format!("{}BBC", "x".repeat(HEAD_RUN));
        let near = format!("{}bb cz", "x".repeat(HEAD_RUN - 1));
        let (blob, json) = build_standard_blob(&[&cut, &near, "abbcd", "zzz"]);
        let r = FtsReader::open(blob, &json).expect("open");
        let head = format!("{}b", "x".repeat(HEAD_RUN));
        let near_head = format!("{}bb", "x".repeat(HEAD_RUN - 1));
        // Lex order: `abbcd`, then the 253-x head (`b` sorts before `x`).
        assert_eq!(
            expand(&r, TermPattern::Contains("bbc"), MAX_TERMS),
            Some(vec!["abbcd".to_owned(), near_head.clone(), head.clone()])
        );
        assert_eq!(
            expand(&r, TermPattern::Suffix("bbc"), MAX_TERMS),
            Some(vec![near_head.clone(), head.clone()])
        );
        assert_eq!(
            expand_fold(&r, TermPattern::Contains("bbc")),
            Some(vec!["abbcd".to_owned(), near_head, head])
        );
        // A token closed on the left starts a word, which the first cut
        // never splits: no piece is admitted for it.
        assert_eq!(
            expand(&r, TermPattern::Prefix("bbc"), MAX_TERMS),
            Some(Vec::new())
        );
    }

    #[test]
    fn straddles_cut_needs_the_cut_length_and_a_proper_head_of_the_text() {
        let head = format!("{}b", "x".repeat(HEAD_RUN));
        assert!(straddles_cut(&head, &head, "bbc"));
        // The whole text at the end is a plain match, not a crossing one.
        let whole = format!("{}bbc", "x".repeat(MAX_TOKEN_CHARS - "bbc".len()));
        assert!(!straddles_cut(&whole, &whole, "bbc"));
        // Too short to be a cut piece.
        assert!(!straddles_cut("xb", "xb", "bbc"));
        // One character past the cut length is not a piece either (a
        // dictionary may still hold such a term).
        let long = format!("{}b", "x".repeat(MAX_TOKEN_CHARS));
        assert!(!straddles_cut(&long, &long, "bbc"));
        // Counted in characters: 254 two-byte letters and a `b`.
        let wide = format!("{}b", "é".repeat(HEAD_RUN));
        assert!(straddles_cut(&wide, &wide, "bbc"));
        // A one-character text has no proper head.
        assert!(!straddles_cut(&head, &head, "b"));
    }

    #[test]
    fn expansion_past_the_cap_is_reported_as_too_many() {
        let (blob, json) = build_blob();
        let r = FtsReader::open(blob, &json).expect("open");
        // Every term contains the empty string; a cap of two cannot hold
        // nine of them.
        assert_eq!(expand(&r, TermPattern::Contains(""), 2), None);
        // Exactly at the cap still fits.
        assert_eq!(
            expand(&r, TermPattern::Prefix("ru"), 2),
            owned(&["runtime", "rust"])
        );
        // In a shared walk one pattern hitting its cap leaves the others
        // collecting.
        let (out, _) = expand_all(
            &r,
            &[TermPattern::Contains(""), TermPattern::Contains("zz")],
            false,
            2,
        );
        assert_eq!(out, vec![None, Some(Vec::new())]);
    }

    #[test]
    fn a_dictionary_walk_reports_its_fetch_but_an_exact_token_does_not() {
        let (blob, json) = build_blob();
        let r = FtsReader::open(blob, &json).expect("open");
        let (_, walked) = expand_all(&r, &[TermPattern::Prefix("ru")], false, MAX_TERMS);
        assert_eq!(walked.planned_ranges, 1, "one dictionary fetch per walk");
        let (_, exact) = expand_all(&r, &[TermPattern::Exact("rust")], false, MAX_TERMS);
        assert_eq!(exact.planned_ranges, 0, "no dictionary needed");
    }

    /// Rows of the contains fixture carrying the dense term, enough for
    /// several long-form posting blocks.
    const DENSE_ROWS: usize = 3 * BLOCK_LEN + 7;

    /// Every third fixture row carries `BBC`, so its postings are long
    /// form too.
    const BBC_EVERY: usize = 3;

    /// The contains fixture: many rows of a dense term, `BBC` in a
    /// multi-block term and in df=1 terms, and the planted spellings the
    /// exact rule turns on — a match across a tokenizer cut and a near
    /// miss beside one, a dotted capital I whole and at a cut, the long s
    /// and the Kelvin sign.
    fn contains_docs() -> Vec<String> {
        let head = "x".repeat(HEAD_RUN);
        let mut docs: Vec<String> = (0..DENSE_ROWS)
            .map(|i| match i % BBC_EVERY {
                0 => format!("common BBC News {i}"),
                _ => format!("common filler {i}"),
            })
            .collect();
        docs.extend(
            [
                format!("{head}BBC"),
                format!("{}bb cz", "x".repeat(HEAD_RUN - 1)),
                format!("{head}\u{130}"),
                "TAX\u{130} rank".to_owned(),
                "TAXI rank".to_owned(),
                "the bbc's abbcd".to_owned(),
                "\u{17F}un \u{212A}elvin".to_owned(),
                String::new(),
            ]
            .iter()
            .cloned(),
        );
        docs
    }

    /// Needles the fixture is asked for.
    const NEEDLES: &[&str] = &[
        "bbc", "xi", "taxi", "sun", "kelvin", "common", "news", "zzq", "b",
    ];

    /// The rows Arrow's own `ILIKE '%needle%'` matches in `docs`.
    fn arrow_ilike(docs: &[String], needle: &str) -> RoaringBitmap {
        let haystack = StringArray::from_iter_values(docs.iter());
        let pattern = Scalar::new(StringArray::from(vec![format!("%{needle}%")]));
        let matched: BooleanArray = ilike(&haystack, &pattern).expect("ilike");
        (0..docs.len() as u32)
            .filter(|&row| matched.value(row as usize))
            .collect()
    }

    fn contains_all(r: &FtsReader, needles: &[&str]) -> (Vec<ContainsRows>, MatchWork) {
        let rt = Runtime::new().expect("runtime");
        rt.block_on(r.contains_rows("body", needles, true, None, None, SetSpace::Rows))
            .expect("contains_rows")
    }

    fn contains(r: &FtsReader, needle: &str) -> (ContainsRows, MatchWork) {
        let (mut rows, work) = contains_all(r, &[needle]);
        (rows.remove(0), work)
    }

    /// The kernel's contract, held to Arrow: a proven row matches, a
    /// matching row is proven or doubtful, and the two never overlap.
    fn assert_bracketed(rows: &ContainsRows, oracle: &RoaringBitmap, context: &str) {
        assert!(
            rows.proven.is_subset(oracle),
            "{context}: proven rows {:?} that do not match",
            &rows.proven - oracle
        );
        let admitted = &rows.proven | &rows.doubtful;
        assert!(
            oracle.is_subset(&admitted),
            "{context}: matching rows {:?} neither proven nor doubtful",
            oracle - &admitted
        );
        assert!(rows.proven.is_disjoint(&rows.doubtful), "{context}");
    }

    #[test]
    fn contains_rows_brackets_arrows_ilike() {
        let docs = contains_docs();
        let refs: Vec<&str> = docs.iter().map(String::as_str).collect();
        let planted = DENSE_ROWS as u32;
        let (cut_row, near_row, dotted_cut_row, taxi_dotted, taxi, _, fold_row) = (
            planted,
            planted + 1,
            planted + 2,
            planted + 3,
            planted + 4,
            planted + 5,
            planted + 6,
        );
        let (blob, json) = build_standard_blob(&refs);
        let r = FtsReader::open(blob, &json).expect("open");
        for needle in NEEDLES {
            let (rows, work) = contains(&r, needle);
            let oracle = arrow_ilike(&docs, needle);
            assert_bracketed(&rows, &oracle, needle);
            assert!(work.planned_ranges >= 1, "the dictionary fetch is counted");
        }
        // The planted spellings land where the rule says.
        let (bbc, _) = contains(&r, "bbc");
        assert_eq!(
            bbc.doubtful,
            RoaringBitmap::from_iter([near_row, cut_row]),
            "the cut match and the near miss beside a cut, nothing else"
        );
        assert!(arrow_ilike(&docs, "bbc").contains(cut_row));
        assert!(!arrow_ilike(&docs, "bbc").contains(near_row));
        let (xi, _) = contains(&r, "xi");
        assert!(xi.doubtful.contains(dotted_cut_row), "`İ` at a cut");
        assert!(!arrow_ilike(&docs, "xi").contains(dotted_cut_row));
        let (taxi_rows, _) = contains(&r, "taxi");
        assert!(taxi_rows.proven.contains(taxi));
        assert!(taxi_rows.doubtful.contains(taxi_dotted), "`İ` whole");
        assert!(!arrow_ilike(&docs, "taxi").contains(taxi_dotted));
        for needle in ["sun", "kelvin"] {
            let (folded, _) = contains(&r, needle);
            assert!(folded.proven.contains(fold_row), "{needle}");
        }
        // A needle no cut or dotted I can touch is decided outright.
        for needle in ["common", "news", "zzq"] {
            let (clean, _) = contains(&r, needle);
            assert!(clean.doubtful.is_empty(), "{needle}");
            assert_eq!(clean.proven, arrow_ilike(&docs, needle), "{needle}");
        }
    }

    /// Distinct filler words in the word-prefix test's corpus, so its dictionary is far bigger
    /// than the slice a prefix reads.
    const PREFIX_TEST_WORDS: usize = 20_000;
    /// First word patterns arriving at once on a cold reader.
    const WORD_INDEX_CALLERS: usize = 8;

    /// The most of the dictionary a word-prefix walk may read in the test: a small part of it.
    const PREFIX_READ_SHARE: usize = 8;

    /// The word-prefix test's `split_by_non_alpha` column.
    const SPLIT_BODY_JSON: &str =
        r#"[{"name":"body","tokenizer":"split_by_non_alpha","k1":1.2,"b":0.75}]"#;

    /// Log lines for the word-prefix test: plenty of plain words, and the terms a prefix
    /// cannot find (a non-ASCII letter before a match, the long s, the Kelvin sign, a dotted
    /// capital I, a word cut by the tokenizer) beside plain matches.
    fn word_prefix_docs(fillers: usize) -> Vec<String> {
        let cut = MAX_TOKEN_CHARS;
        let mut docs: Vec<String> = (0..fillers)
            .map(|i| format!("filler{i} item{} note", i % 97))
            .collect();
        docs.extend(
            [
                "Charge failed for order 7",
                "recharge ok",
                "send_charge timeout",
                "ÉCHARGE ici",
                "ſcharge long s",
                "ſharge long s",
                "\u{212A}HARGE done",
                "İcharge dotted",
                "CHARGING card",
                "xcharge nope",
            ]
            .into_iter()
            .map(str::to_string),
        );
        docs.push(format!("{}charge after the cut", "x".repeat(cut)));
        docs.push(format!("{}charge across the cut", "x".repeat(cut - 3)));
        docs
    }

    /// A `split_by_non_alpha` blob of `docs` with a side dictionary, read lazily over a source
    /// that counts its reads, and the reader.
    async fn side_dict_reader(docs: &[String]) -> (Arc<OverlapSource>, FtsReader) {
        let mut b = FtsBuilder::new();
        b.register_column_with_tokenizer(
            "body".into(),
            false,
            Arc::new(SplitByNonAlphaTokenizer),
            Bm25Params::STANDARD,
        )
        .expect("register");
        for (row, doc) in docs.iter().enumerate() {
            b.add_doc(0, row as u32, doc).expect("add doc");
        }
        let blob = Bytes::from(b.finish().expect("finish"));
        let source = Arc::new(OverlapSource::new(blob));
        let src: Arc<dyn LazyByteSource> = source.clone();
        let r = FtsReader::open_lazy(src, SPLIT_BODY_JSON, OpenOptions::for_object_store())
            .await
            .expect("open_lazy");
        assert!(
            r.side_dict_range.is_some(),
            "the blob carries a side dictionary"
        );
        (source, r)
    }

    /// `callers` first word patterns at once on `r`: each one's index and side dictionary.
    async fn read_word_index_together(r: &FtsReader, callers: usize) -> Vec<(Bytes, Bytes)> {
        let side = r.side_dict_range.clone().expect("a side dictionary");
        join_all((0..callers).map(|_| {
            let side = side.clone();
            async move {
                r.dict_index_and_side(r.dict_keys_at, side, &mut MatchWork::default())
                    .await
                    .expect("read")
            }
        }))
        .await
    }

    #[tokio::test]
    async fn first_word_patterns_together_share_one_read() {
        // A lazily read blob with a side dictionary; WORD_INDEX_CALLERS first callers at once.
        //  - They make one read, and all get the same index and side dictionary.
        //  - The reader keeping only metadata, asked the same way, makes one read again: the
        //    side dictionary's, the index being kept.
        // This test pins that callers share the read of the index and side dictionary, whether
        // both are read or only the side dictionary.
        let docs = word_prefix_docs(PREFIX_TEST_WORDS);
        let (source, r) = side_dict_reader(&docs).await;
        source.reads.store(0, Ordering::SeqCst);
        let got = read_word_index_together(&r, WORD_INDEX_CALLERS).await;
        assert_eq!(source.reads.load(Ordering::SeqCst), 1, "one read");
        assert!(got.windows(2).all(|pair| pair[0] == pair[1]));
        let stripped = r.without_query_data();
        source.reads.store(0, Ordering::SeqCst);
        let again = read_word_index_together(&stripped, WORD_INDEX_CALLERS).await;
        assert_eq!(
            source.reads.load(Ordering::SeqCst),
            1,
            "one read of the side dictionary"
        );
        assert_eq!(again[0], got[0], "the same index and side dictionary");
    }

    #[tokio::test]
    async fn a_reader_keeping_only_metadata_holds_its_index_apart_from_the_read() {
        // A lazily read blob with a side dictionary, its index and side dictionary read together;
        // then the reader keeping only metadata, twice over.
        //  - The kept index is a copy: it lies outside the buffer the read filled, which the side
        //    dictionary held, so dropping that frees the buffer.
        //  - Stripped again, with no side dictionary read since, the index is not copied again.
        // This test pins that keeping the index does not keep the buffer it was read in.
        let docs = word_prefix_docs(PREFIX_TEST_WORDS);
        let (_, r) = side_dict_reader(&docs).await;
        let (index, side) = read_word_index_together(&r, 1).await.remove(0);
        let buffer = index.as_ptr() as usize..side.as_ptr() as usize + side.len();
        let stripped = r.without_query_data();
        let kept = stripped
            .dict_index
            .get()
            .expect("the index is kept")
            .clone();
        assert_eq!(kept, index, "the same index");
        assert!(
            !buffer.contains(&(kept.as_ptr() as usize)),
            "the kept index is apart from the read's buffer"
        );
        assert!(stripped.side_dict.get().is_none());
        let twice = stripped.without_query_data();
        assert_eq!(
            twice.dict_index.get().expect("kept").as_ptr(),
            kept.as_ptr(),
            "an index kept apart is not copied again"
        );
    }

    /// On a blob with a side dictionary, a word pattern that starts a word with a literal is
    /// answered from that prefix's dictionary blocks and the side dictionary.
    #[tokio::test]
    async fn a_word_prefix_reads_its_blocks_and_the_side_dictionary_only() {
        // A `split_by_non_alpha` blob of [`word_prefix_docs`], read lazily, and word patterns
        // with a prefix (`charg`, `sharg`, `kharg`, `filler123[0-9]`) and without one.
        //  - each pattern's rows bracket the regex over the lowercased text: proven rows
        //    match, and every matching row is proven or doubtful;
        //  - a pattern with a prefix reads a small share of the dictionary; one without reads
        //    all of it.
        //  - the reader's held bytes count the index and side dictionary it keeps.
        // This test pins the prefix walk's rows against the regex, and what it reads and keeps.
        let docs = word_prefix_docs(PREFIX_TEST_WORDS);
        let (source, r) = side_dict_reader(&docs).await;
        let lowered = StringArray::from_iter_values(docs.iter().map(|doc| doc.to_lowercase()));
        let dictionary = r.dict_range.len();
        let held = r.held_bytes();
        for (regex, prefixed) in [
            ("(^|[^a-z0-9])charg", true),
            ("(^|[^a-z0-9])sharg", true),
            ("(^|[^a-z0-9])kharg", true),
            ("(^|[^a-z0-9])filler123[0-9]", true),
            ("(^|[^a-z0-9])[cx]harg", false),
        ] {
            let pattern = WordPattern::parse(regex).expect("a word pattern");
            source.bytes.store(0, Ordering::SeqCst);
            let (mut rows, _) = r
                .word_rows("body", &[&pattern], None, None, SetSpace::Rows)
                .await
                .expect("word_rows");
            let matched =
                regexp_is_match_scalar(&lowered, regex, None).expect("the regex compiles");
            let oracle: RoaringBitmap = (0..docs.len() as u32)
                .filter(|&row| matched.value(row as usize))
                .collect();
            assert_bracketed(&rows.remove(0), &oracle, regex);
            let read = source.bytes.load(Ordering::SeqCst);
            match prefixed {
                true => assert!(
                    read < dictionary / PREFIX_READ_SHARE,
                    "{regex}: read {read} of a {dictionary}-byte dictionary"
                ),
                false => assert!(read >= dictionary, "{regex}: read {read}"),
            }
        }
        // The dictionary's index and the side dictionary stay with the reader, which counts them.
        let index =
            r.dict_index.get().map_or(0, Bytes::len) + r.side_dict.get().map_or(0, Bytes::len);
        assert!(index > 0, "the prefix walks read the index");
        assert!(
            r.held_bytes() >= held + index,
            "held {} after {held}, with a {index}-byte index",
            r.held_bytes()
        );
    }

    /// A reader keeping only metadata holds the dictionary's index and not the side dictionary;
    /// its next word-prefix walk reads the side dictionary beside the prefix's blocks.
    #[tokio::test]
    async fn a_kept_index_reads_the_side_dictionary_beside_the_prefix_blocks() {
        // A lazily read blob with a side dictionary, walked once for `charg` and then kept with
        // metadata only; the kept reader walks `charg` again.
        //  - the second walk reads the side dictionary and the blocks in one round, then the
        //    postings: two rounds, where reading the side dictionary first took three;
        //  - its rows equal the first walk's.
        // This test pins that a kept index sends the side dictionary and the blocks together.
        let docs = word_prefix_docs(PREFIX_TEST_WORDS);
        let (source, r) = side_dict_reader(&docs).await;
        let pattern = WordPattern::parse("(^|[^a-z0-9])charg").expect("a word pattern");
        let (first, _) = r
            .word_rows("body", &[&pattern], None, None, SetSpace::Rows)
            .await
            .expect("word_rows");
        let kept = r.without_query_data();
        assert!(kept.dict_index.get().is_some() && kept.side_dict.get().is_none());
        source.waves.store(0, Ordering::SeqCst);
        let (again, _) = kept
            .word_rows("body", &[&pattern], None, None, SetSpace::Rows)
            .await
            .expect("word_rows");
        assert_eq!(again, first, "the kept reader's rows");
        assert_eq!(
            source.waves.load(Ordering::SeqCst),
            KEPT_PREFIX_WALK_ROUNDS,
            "side dictionary and blocks in one round, then the postings"
        );
    }

    /// A blob whose side terms pass the builder's cap is written without a side dictionary, and
    /// answers a word pattern by walking every term.
    #[tokio::test]
    async fn a_blob_whose_side_terms_pass_the_cap_walks_every_term() {
        // A `split_by_non_alpha` blob of [`word_prefix_docs`] and, besides, enough distinct
        // non-ASCII words that their side terms pass SIDE_DICTIONARY_MAX_BYTES, read lazily.
        //  - its header says version 12, and the reader finds no side dictionary;
        //  - each pattern's rows bracket the regex over the lowercased text;
        //  - a pattern with a word prefix reads the whole dictionary, as one without does.
        // This test pins the side dictionary's cap and the blob a reader makes of it.
        let side_words = SIDE_DICTIONARY_MAX_BYTES / size_of::<DictEntry>() + 1;
        let mut docs = word_prefix_docs(PREFIX_TEST_WORDS);
        docs.extend((0..side_words).map(|i| format!("é{i} note")));
        let mut b = FtsBuilder::new();
        b.register_column_with_tokenizer(
            "body".into(),
            false,
            Arc::new(SplitByNonAlphaTokenizer),
            Bm25Params::STANDARD,
        )
        .expect("register");
        for (row, doc) in docs.iter().enumerate() {
            b.add_doc(0, row as u32, doc).expect("add doc");
        }
        let blob = Bytes::from(b.finish().expect("finish"));
        assert_eq!(read_u32_le(&blob[hdr::VERSION_OFF..]), VERSION_V12);
        let source = Arc::new(OverlapSource::new(blob));
        let src: Arc<dyn LazyByteSource> = source.clone();
        let r = FtsReader::open_lazy(src, SPLIT_BODY_JSON, OpenOptions::for_object_store())
            .await
            .expect("open_lazy");
        assert!(
            r.side_dict_range.is_none(),
            "no side dictionary was written"
        );
        let lowered = StringArray::from_iter_values(docs.iter().map(|doc| doc.to_lowercase()));
        let dictionary = r.dict_range.len();
        for regex in [
            "(^|[^a-z0-9])charg",
            "(^|[^a-z0-9])sharg",
            "(^|[^a-z0-9])filler123[0-9]",
            "(^|[^a-z0-9])[cx]harg",
        ] {
            let pattern = WordPattern::parse(regex).expect("a word pattern");
            source.bytes.store(0, Ordering::SeqCst);
            let (mut rows, _) = r
                .word_rows("body", &[&pattern], None, None, SetSpace::Rows)
                .await
                .expect("word_rows");
            let matched =
                regexp_is_match_scalar(&lowered, regex, None).expect("the regex compiles");
            let oracle: RoaringBitmap = (0..docs.len() as u32)
                .filter(|&row| matched.value(row as usize))
                .collect();
            assert_bracketed(&rows.remove(0), &oracle, regex);
            let read = source.bytes.load(Ordering::SeqCst);
            assert!(read >= dictionary, "{regex}: read {read}");
        }
    }

    /// The blob the version-11 writer wrote over [`word_prefix_docs`] of
    /// [`V11_FIXTURE_FILLERS`] fillers, relative to the crate root.
    const V11_FIXTURE: &str = "tests/fixtures/v11_fts_blob/words.fts";
    const V11_FIXTURE_FILLERS: usize = 2_000;

    /// A version-11 blob, which has no side dictionary, answers a word pattern by walking every
    /// term, as it did before.
    #[tokio::test]
    async fn a_version_11_blob_answers_word_patterns_by_walking_every_term() {
        // The fixture, written by the version-11 writer (its README says how), opened lazily.
        //  - its header says version 11, and the reader finds no side dictionary;
        //  - each pattern's rows bracket the regex over the lowercased text;
        //  - a pattern with a word prefix reads the whole dictionary, as one without does.
        // This test pins that a file without a side dictionary is read as one.
        let docs = word_prefix_docs(V11_FIXTURE_FILLERS);
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(V11_FIXTURE);
        let blob = Bytes::from(std::fs::read(&path).expect("read the fixture"));
        assert_eq!(
            read_u32_le(&blob[hdr::VERSION_OFF..]),
            VERSION_V11,
            "the fixture must stay a version-11 blob"
        );
        let source = Arc::new(OverlapSource::new(blob));
        let src: Arc<dyn LazyByteSource> = source.clone();
        let r = FtsReader::open_lazy(src, SPLIT_BODY_JSON, OpenOptions::for_object_store())
            .await
            .expect("open_lazy");
        assert!(r.side_dict_range.is_none(), "a version-11 blob has none");
        let lowered = StringArray::from_iter_values(docs.iter().map(|doc| doc.to_lowercase()));
        let dictionary = r.dict_range.len();
        for regex in [
            "(^|[^a-z0-9])charg",
            "(^|[^a-z0-9])sharg",
            "(^|[^a-z0-9])kharg",
            "(^|[^a-z0-9])filler123[0-9]",
            "(^|[^a-z0-9])[cx]harg",
        ] {
            let pattern = WordPattern::parse(regex).expect("a word pattern");
            source.bytes.store(0, Ordering::SeqCst);
            let (mut rows, _) = r
                .word_rows("body", &[&pattern], None, None, SetSpace::Rows)
                .await
                .expect("word_rows");
            let matched =
                regexp_is_match_scalar(&lowered, regex, None).expect("the regex compiles");
            let oracle: RoaringBitmap = (0..docs.len() as u32)
                .filter(|&row| matched.value(row as usize))
                .collect();
            assert_bracketed(&rows.remove(0), &oracle, regex);
            let read = source.bytes.load(Ordering::SeqCst);
            assert!(read >= dictionary, "{regex}: read {read} of {dictionary}");
        }
    }

    #[tokio::test]
    async fn a_walk_on_a_reordered_blob_reads_the_doc_map_beside_the_postings() {
        // A reordered blob (it carries a doc-id map) read from a source whose
        // every read is slowed, and an `ILIKE` walk over it.
        //  - after the dictionary, the postings and the map are read at once;
        //  - the rows are Arrow's.
        // This test pins the overlap: without it the map waits for the postings.
        let docs = contains_docs();
        let refs: Vec<&str> = docs.iter().map(String::as_str).collect();
        let order: Vec<u32> = (0..docs.len() as u32).rev().collect();
        let (blob, json) = build_standard_blob_with(&refs, Some(&order));
        let source = Arc::new(OverlapSource::new(blob));
        let src: Arc<dyn LazyByteSource> = source.clone();
        let r = FtsReader::open_lazy(src, &json, OpenOptions::for_object_store())
            .await
            .expect("open_lazy");
        assert!(r.has_doc_map(), "the fixture must reorder to mean anything");
        source.most.store(0, Ordering::SeqCst);
        let (mut rows, _) = r
            .contains_rows("body", &["common"], true, None, None, SetSpace::Rows)
            .await
            .expect("contains_rows");
        assert_eq!(rows.remove(0).proven, arrow_ilike(&docs, "common"));
        assert_eq!(
            source.most.load(Ordering::SeqCst),
            2,
            "the postings and the doc-id map are read at once"
        );
    }

    #[test]
    fn contains_rows_names_parquet_rows_on_a_blob_that_reorders_its_documents() {
        // Blob position `i` holds row `order[i]`, as a reordering merge
        // writes it. The postings are in blob positions; the answer must
        // be in rows.
        let docs = contains_docs();
        let refs: Vec<&str> = docs.iter().map(String::as_str).collect();
        let n = docs.len() as u32;
        let order: Vec<u32> = (0..n).rev().collect();
        let (blob, json) = build_standard_blob_with(&refs, Some(&order));
        let r = FtsReader::open(blob, &json).expect("open");
        assert!(r.has_doc_map(), "the fixture must reorder to mean anything");
        for needle in NEEDLES {
            let (rows, _) = contains(&r, needle);
            let oracle = arrow_ilike(&docs, needle);
            assert_bracketed(&rows, &oracle, needle);
        }
        let (common, _) = contains(&r, "common");
        assert_eq!(common.proven, arrow_ilike(&docs, "common"));
    }

    #[test]
    fn several_needles_share_one_walk_and_answer_as_each_alone() {
        // The needles of an `OR` on one column: one dictionary fetch for
        // all of them, and each needle's rows exactly what it gets on its
        // own — a repeated needle included.
        let docs = contains_docs();
        let refs: Vec<&str> = docs.iter().map(String::as_str).collect();
        let (blob, json) = build_standard_blob(&refs);
        let r = FtsReader::open(blob, &json).expect("open");
        let needles = ["bbc", "xi", "taxi", "bbc", "zzq"];
        let (together, work) = contains_all(&r, &needles);
        assert_eq!(together.len(), needles.len());
        // Alone, each needle pays one dictionary range plus its postings'.
        let mut posting_ranges = 0;
        for (needle, rows) in needles.iter().zip(&together) {
            let (alone, alone_work) = contains(&r, needle);
            assert_eq!(rows, &alone, "{needle}");
            posting_ranges += alone_work.planned_ranges - 1;
        }
        assert_eq!(
            work.planned_ranges,
            1 + posting_ranges,
            "one dictionary range for the whole set"
        );
        let (none, work) = contains_all(&r, &[]);
        assert!(none.is_empty());
        assert_eq!(work.planned_ranges, 0, "no needle, no fetch");
    }

    #[test]
    fn contains_rows_refuses_a_column_indexed_by_another_analyzer() {
        let (blob, _) = build_blob();
        let r = FtsReader::open(blob, STEMMED_BODY_JSON).expect("open");
        let rt = Runtime::new().expect("runtime");
        let err = rt
            .block_on(r.contains_rows("body", &["rust"], true, None, None, SetSpace::Rows))
            .expect_err("stemmed column");
        assert!(matches!(err, FtsError::ExactNeedsAnalyzer { .. }), "{err}");
        let err = rt
            .block_on(r.contains_rows("nope", &["rust"], true, None, None, SetSpace::Rows))
            .expect_err("unknown column");
        assert!(matches!(err, FtsError::UnknownColumn(_)));
    }

    /// A byte UTF-8 never contains, to end a dictionary key with.
    const NOT_UTF8_BYTE: u8 = 0xFF;

    #[test]
    fn a_non_utf8_dictionary_key_fails_every_walk_rather_than_skip_its_rows() {
        // `body`'s terms: `rust`, and one that is `r` plus a byte no UTF-8
        // holds. Skipping the second could drop the rows it indexes.
        let mut dict = TermDictBuilder::new();
        dict.insert(
            &make_key("body", "rust"),
            DictEntry::Inline { doc_id: 0, tf: 1 },
        );
        let mut bad = make_key("body", "r");
        bad.push(NOT_UTF8_BYTE);
        dict.insert(&bad, DictEntry::Inline { doc_id: 1, tf: 1 });
        let dict_bytes = dict.finish();
        let walks = [
            // The LIKE expansion's shared walk and a prefix's subtree walk.
            (OwnedPattern::Contains("us".into()), Walk::Full, Keep::Terms),
            (OwnedPattern::Prefix("r".into()), Walk::Subtree, Keep::Terms),
            // The exact path's walk.
            (
                OwnedPattern::Contains("us".into()),
                Walk::Full,
                Keep::Values,
            ),
        ];
        for (pattern, walk, keep) in walks {
            let err = walk_dictionary(
                &dict_bytes,
                "body",
                &[pattern],
                &[walk],
                true,
                usize::MAX,
                true,
                keep,
                None,
            )
            .err()
            .unwrap_or_else(|| panic!("{walk:?} / {keep:?} skipped the key"));
            assert!(
                matches!(err, FtsError::Read(ReadError::Malformed(_))),
                "{walk:?}: {err}"
            );
        }
    }

    #[test]
    fn a_value_charge_grows_a_step_ahead_and_refuses_past_the_budget() {
        let step_bytes = VALUE_CHARGE_STEP * size_of::<DictEntry>();
        let measured = ConnectionMemoryBudget::measured();
        let mut charge = ValueCharge::new(&measured).expect("measured");
        charge.cover(1).expect("measured");
        assert_eq!(
            measured.used_bytes(),
            step_bytes,
            "one step covers one value"
        );
        charge.cover(VALUE_CHARGE_STEP).expect("measured");
        assert_eq!(measured.used_bytes(), step_bytes, "and a whole step");
        charge.cover(VALUE_CHARGE_STEP + 1).expect("measured");
        assert_eq!(measured.used_bytes(), 2 * step_bytes);
        drop(charge);
        assert_eq!(measured.used_bytes(), 0, "released with the charge");
        // A budget below one step refuses the first value.
        let bounded = ConnectionMemoryBudget::with_limit(step_bytes as u64);
        let mut charge = ValueCharge::new(&bounded).expect("an empty charge fits");
        let err = charge.cover(1).expect_err("a step is past 90% of one step");
        assert!(matches!(err, FtsError::OverBudget(_)), "{err}");
    }

    #[test]
    fn a_charged_walk_holds_its_values_and_stops_when_refused() {
        let docs = contains_docs();
        let refs: Vec<&str> = docs.iter().map(String::as_str).collect();
        let (blob, json) = build_standard_blob(&refs);
        let r = FtsReader::open(blob, &json).expect("open");
        let rt = Runtime::new().expect("runtime");
        let dict_bytes = rt.block_on(r.dict_bytes_async()).expect("dictionary");
        let walk = |charge: Option<ValueCharge>| {
            walk_dictionary(
                &dict_bytes,
                "body",
                &[OwnedPattern::Contains("common".into())],
                &[Walk::Full],
                true,
                usize::MAX,
                true,
                Keep::Values,
                charge,
            )
        };
        let measured = ConnectionMemoryBudget::measured();
        let (collected, charge) = walk(Some(ValueCharge::new(&measured).expect("measured")))
            .expect("a measured budget never refuses");
        let kept = collected[0].proven.len() + collected[0].doubtful.len();
        let charge = charge.expect("the charge comes back");
        assert!(
            kept > 0 && charge.covered >= kept,
            "{} < {kept}",
            charge.covered
        );
        assert!(measured.used_bytes() > 0, "held while the caller unions");
        drop(charge);
        assert_eq!(measured.used_bytes(), 0);
        // Below one step, the first value admitted ends the walk.
        let step_bytes = (VALUE_CHARGE_STEP * size_of::<DictEntry>()) as u64;
        let bounded = ConnectionMemoryBudget::with_limit(step_bytes);
        let err = walk(Some(ValueCharge::new(&bounded).expect("empty")))
            .err()
            .expect("refused part-way through the walk");
        assert!(matches!(err, FtsError::OverBudget(_)), "{err}");
    }

    /// A budget smaller than one document bitset of the contains fixture.
    const TOO_SMALL_FOR_A_BITSET: u64 = 1;

    #[test]
    fn contains_rows_charges_the_budget_and_refuses_past_it() {
        let docs = contains_docs();
        let refs: Vec<&str> = docs.iter().map(String::as_str).collect();
        let (blob, json) = build_standard_blob(&refs);
        let r = FtsReader::open(blob, &json).expect("open");
        let rt = Runtime::new().expect("runtime");
        // Measured: charged while held, all of it released on return.
        let measured = ConnectionMemoryBudget::measured();
        rt.block_on(r.contains_rows(
            "body",
            &["common"],
            true,
            None,
            Some(&measured),
            SetSpace::Rows,
        ))
        .expect("a measured budget never refuses");
        let bitset = (docs.len() / u64::BITS as usize + 1) * size_of::<u64>();
        assert!(
            measured.peak() >= bitset,
            "the document bitset is charged: peak {} < {bitset}",
            measured.peak()
        );
        assert_eq!(measured.used_bytes(), 0, "and released on return");
        // Bounded below one bitset: refused, as a budget refusal.
        let bounded = ConnectionMemoryBudget::with_limit(TOO_SMALL_FOR_A_BITSET);
        let err = rt
            .block_on(r.contains_rows(
                "body",
                &["common"],
                true,
                None,
                Some(&bounded),
                SetSpace::Rows,
            ))
            .expect_err("over the budget");
        assert!(matches!(err, FtsError::OverBudget(_)), "{err}");
        assert!(
            ReadError::from(err).over_budget().is_some(),
            "reads as a budget refusal through the read error"
        );
        assert!(bounded.denials() > 0);
        assert_eq!(bounded.used_bytes(), 0, "a refusal holds nothing");
    }

    #[test]
    fn a_fetch_wave_stops_at_the_byte_budget_and_always_takes_one_body() {
        let body = |length: usize| TermBody {
            metadata_offset: 0,
            length,
            short: false,
        };
        let half = CONTAINS_FETCH_BATCH_BYTES / 2;
        let bodies = [body(half), body(half), body(1)];
        assert_eq!(wave_len(&bodies), 2, "exactly the budget fits");
        assert_eq!(wave_len(&bodies[2..]), 1);
        let oversized = [body(CONTAINS_FETCH_BATCH_BYTES + 1), body(1)];
        assert_eq!(
            wave_len(&oversized),
            1,
            "one body over the budget goes alone"
        );
    }

    #[test]
    fn unknown_column_errors_like_a_match_would() {
        let (blob, json) = build_blob();
        let r = FtsReader::open(blob, &json).expect("open");
        let rt = Runtime::new().expect("runtime");
        let err = rt
            .block_on(r.expand_terms(
                "nope",
                &[TermPattern::Prefix("ru")],
                false,
                MAX_TERMS,
                true,
                None,
                &QueryDict::default(),
            ))
            .expect_err("unknown column");
        assert!(matches!(err, FtsError::UnknownColumn(_)));
    }

    #[test]
    fn documents_of_refuses_a_bit_past_the_blob_and_keeps_the_rest() {
        // A bitset of 100 documents (two words, the second part used) with inline documents:
        // - set bits and inline documents within the blob are the documents;
        // - a bit past the last document, in the last word's unused part or a word after it, or
        //   an inline document past it, is a damaged posting.
        let n_docs = 100;
        let mut bits = vec![0u64; 3];
        bits[0] = 1 | 1 << 63;
        bits[1] = 1 << 35;
        let docs = documents_of(bits.clone(), &[7], n_docs).expect("within the blob");
        assert_eq!(docs, [0u32, 7, 63, 99].into_iter().collect());
        let mut past = bits.clone();
        past[1] |= 1 << 36;
        assert!(
            documents_of(past, &[], n_docs).is_err(),
            "a bit at document 100"
        );
        let mut after = bits.clone();
        after[2] = 1;
        assert!(
            documents_of(after, &[], n_docs).is_err(),
            "a bit in a word past the blob"
        );
        assert!(
            documents_of(bits, &[100], n_docs).is_err(),
            "an inline document past it"
        );
        assert!(
            documents_of(vec![0; 2], &[], 128)
                .expect("empty")
                .is_empty()
        );
    }
}
