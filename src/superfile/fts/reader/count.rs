// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! Unranked FTS match/count kernels on [`FtsReader`]: the heterogeneous
//! atom walk plus the token/phrase match-id, match-count, and term-df
//! entry points (no BM25 scoring, no top-k). Its own `impl FtsReader`
//! block, split from the reader `core`.

use std::{cmp::Reverse, collections::BinaryHeap, str::from_utf8};

use bytes::Bytes;
use rayon::ThreadPool;
use roaring::RoaringBitmap;

use super::{
    core::*,
    cursor::{CursorUse, TermCursor, TermMeta},
    filter::AtomExcludeFilter,
    metadata::{ColumnMeta, NormTable},
    options::BoolMode,
    phrase::{AnyCursor, approx_align, batch_phrase_with_terms},
    scorers::{count_and_planned, count_excluding},
    search::{FetchedTermMemo, TermLookup},
    sink::{TopKEntry, finish_head},
    work::{MatchWork, atom_cursor_bytes, atom_planned_ranges},
};
#[cfg(any(test, feature = "test-helpers"))]
use crate::superfile::fts::posting::{
    ENCODING_BITSET, ENCODING_PACKED, ENCODING_PATCHED, ENCODING_RUN,
};
use crate::{
    runtime_metrics::op_stats::timed_section,
    superfile::{
        ReadError,
        error::FtsError,
        format::fts::{DOC_LENGTH_STORED_MAX, U32_BYTES},
        fts::{
            analysis::chain_revision,
            bm25,
            builder::{TERM_META_SIZE, proportional_head_depth},
            short::short_df,
            tokenize::Phrase,
        },
        id_space::{FtsDocId, RowId, bitset_bitmap},
    },
    utils::terms::{DictEntry, make_key},
};

/// Length buckets: the one-byte codes the length quantizer gives.
const LEN_BUCKETS: usize = 1 << u8::BITS;

/// Planned dictionary reads for a cursor build over `tokens`: none when a
/// memo already resolves every token, one otherwise.
pub(super) fn dictionary_fetches(tokens: &[&str], prefetched: Option<&FetchedTermMemo>) -> u64 {
    match prefetched.is_some_and(|m| m.covers(tokens)) {
        true => 0,
        false => 1,
    }
}

/// One term's entry in a table-level term index, as read from one
/// superfile: see [`FtsReader::term_index_facts_with`].
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct TermIndexFact {
    /// Documents in this superfile containing the term.
    pub(crate) df: u64,
    /// The largest key — the length-normalized term frequency at this
    /// superfile's own average length and parameters, the factor a score
    /// multiplies the idf by — of a document of the term here.
    pub(crate) bound: f32,
    /// The term's dictionary entry: where its postings sit.
    pub(crate) entry: DictEntry,
    /// The term's best documents here, to the depth the caller asked for.
    pub(crate) head: TermHead,
    /// Where a long-form term of a positional column keeps its positions here: their offset
    /// within the positions region and their length, as its header records them. `None`
    /// otherwise.
    pub(crate) positions: Option<(u64, u32)>,
}

/// What one term contributes to the term index's tier from this
/// superfile: its best documents by impact and what it holds back.
#[derive(Debug, Clone, PartialEq, Default)]
pub(crate) struct TermHead {
    /// `(row, term frequency, length bucket)` in descending impact, at
    /// most the depth asked for.
    pub(crate) docs: Vec<(u32, u32, u8)>,
    /// The length-normalized term frequency — `tf / (tf + norm)` at this
    /// file's average length and parameters — of the best document not in
    /// `docs`; `0.0` when `docs` is the term's whole posting list here.
    pub(crate) tail: f32,
    /// The largest term frequency per length bucket over every document of
    /// the term here, ascending by bucket.
    pub(crate) buckets: Vec<(u8, u32)>,
}

/// What a term's head reads per document: its norm and its length bucket.
///
/// A column no document contributes a word to keeps no per-document table:
/// every document there has length zero. That happens to a `json_path`
/// column whose documents in a file hold only path terms (`{}` in every
/// row), since a document's length counts only its bare words. Its path
/// terms still have documents, so their heads read the norm and bucket of
/// a zero-length document, as the builder computed them.
#[derive(Clone, Copy)]
enum HeadNorms<'a> {
    /// The column's per-document table.
    Table(&'a NormTable),
    /// The norm every document has in a column whose documents all have
    /// length zero.
    ZeroLength(f32),
}

impl<'a> HeadNorms<'a> {
    /// The head norms of `col`, whose length array has been read (see
    /// `FtsReader::ensure_norms`): a column with no scored document has
    /// only zero-length documents.
    fn of(col: &'a ColumnMeta) -> Self {
        if col.length_stats().n_scored_docs == 0 {
            Self::ZeroLength(col.zero_length_norm())
        } else {
            Self::Table(col.dl_norm_k1())
        }
    }

    /// The cursors a head is read from: scored over a per-document table.
    /// A column whose documents all have length zero has no table to score
    /// against, so its cursors only match, and still decode their tfs.
    fn cursor_use(self) -> CursorUse {
        match self {
            Self::Table(_) => CursorUse::Score,
            Self::ZeroLength(_) => CursorUse::Match,
        }
    }

    /// What a head ranks a document by: its score over the table. Over
    /// zero-length documents, its key: every document there shares one
    /// norm and the file's own idf is positive (see `bm25::file_idf`), so
    /// the key ranks as the score does.
    #[inline]
    fn rank(self, idf_weight: f32, tf: u32, doc: u32) -> f32 {
        match self {
            Self::Table(table) => bm25::score_with_dl_norm_k1(idf_weight, tf, table.get(doc)),
            Self::ZeroLength(norm) => bm25::tf_factor(tf, norm),
        }
    }

    #[inline]
    fn norm(self, doc: u32) -> f32 {
        match self {
            Self::Table(table) => table.get(doc),
            Self::ZeroLength(norm) => norm,
        }
    }

    #[inline]
    fn bucket(self, doc: u32) -> u8 {
        match self {
            Self::Table(table) => table.buckets()[doc as usize],
            Self::ZeroLength(_) => bm25::quantize_len(0),
        }
    }
}

/// The share of a blob's documents, one in this many, from which
/// [`FtsReader::term_blob_id_bitmap`] ORs a term's postings into a bitset rather than listing them.
const DENSE_TERM_SHARE: u64 = 256;

impl FtsReader {
    /// Unranked doc-at-a-time walk over heterogeneous atoms, calling
    /// `on_doc` for every matching doc in ascending order. `And` walks
    /// the atoms' intersection (a phrase atom's own verification is
    /// part of its cursor); `Or` walks their union. `n_docs` is the file's
    /// doc count, which picks how `Or` walks.
    pub(super) fn walk_atoms_match(
        n_docs: u32,
        mut atoms: Vec<AnyCursor>,
        mode: BoolMode,
        mut filter: Option<AtomExcludeFilter>,
        mut on_doc: impl FnMut(u32),
    ) -> Result<(), FtsError> {
        let atom_postings = atoms
            .iter()
            .map(AnyCursor::df_bound)
            .fold(0u64, u64::saturating_add);
        let sparse_union = matches!(mode, BoolMode::Or)
            && or_walk_prefers_heap(atoms.len(), atom_postings, u64::from(n_docs));
        match mode {
            BoolMode::Or if sparse_union => {
                // A sparse union over many atoms: a heap keyed by current
                // doc, so a step costs the log of the atom count rather
                // than the atom count (see `or_walk_unranked`). Atoms
                // sitting on the same doc pop consecutively and advance
                // together past it.
                let mut heap =
                    doc_heap(&atoms, |a| (!a.is_exhausted()).then(|| a.current_doc_id()));
                // The atoms sitting on the doc just popped, gathered before any
                // of them advances so their re-pushes never interleave with
                // the peeks. One buffer for the whole walk.
                let mut at_doc: Vec<usize> = Vec::new();
                while let Some(Reverse((doc, first))) = heap.pop() {
                    let admitted = match filter.as_mut() {
                        Some(f) => f.admits(doc)?,
                        None => true,
                    };
                    if admitted {
                        on_doc(doc);
                    }
                    let Some(next) = doc.checked_add(1) else {
                        break;
                    };
                    at_doc.clear();
                    at_doc.push(first);
                    while let Some(Reverse((d, i))) = heap.peek().copied() {
                        if d != doc {
                            break;
                        }
                        heap.pop();
                        at_doc.push(i);
                    }
                    for &i in &at_doc {
                        let a = &mut atoms[i];
                        a.skip_to(next)?;
                        if !a.is_exhausted() {
                            heap.push(Reverse((a.current_doc_id(), i)));
                        }
                    }
                }
                Ok(())
            }
            BoolMode::Or => {
                while let Some(doc) = atoms
                    .iter()
                    .filter(|a| !a.is_exhausted())
                    .map(AnyCursor::current_doc_id)
                    .min()
                {
                    let admitted = match filter.as_mut() {
                        Some(f) => f.admits(doc)?,
                        None => true,
                    };
                    if admitted {
                        on_doc(doc);
                    }
                    let Some(next) = doc.checked_add(1) else {
                        break;
                    };
                    for a in atoms.iter_mut() {
                        if !a.is_exhausted() && a.current_doc_id() == doc {
                            a.skip_to(next)?;
                        }
                    }
                }
                Ok(())
            }
            BoolMode::And => {
                // One phrase ANDed with terms walks the intersection itself, a
                // block at a time, every doc it lands on verified.
                let batched = batch_phrase_with_terms(&mut atoms)?;
                let mut target = 0u32;
                'docs: loop {
                    let aligned = match batched {
                        Some(at) => {
                            let a = &mut atoms[at];
                            a.skip_to(target)?;
                            if a.is_exhausted() {
                                break 'docs;
                            }
                            a.current_doc_id()
                        }
                        // Phase 1 — every atom aligned by its cheap
                        // approximation, so a rare co-clause prunes the
                        // candidates before any phrase pays for adjacency.
                        None => match approx_align(&mut atoms, target) {
                            Some(aligned) => aligned,
                            None => break 'docs,
                        },
                    };
                    // Phase 2 — every approximation agrees on `aligned`. Verify
                    // the phrase atoms' positions here only: the intersection is
                    // already down to the co-occurring docs, so position decode
                    // runs on that handful, not on a phrase's whole match set.
                    // The batched walk verified its doc already.
                    let mut matched = true;
                    if batched.is_none() {
                        for a in atoms.iter_mut() {
                            if !a.verify_at(aligned)? {
                                matched = false;
                                break;
                            }
                        }
                    }
                    if matched {
                        let admitted = match filter.as_mut() {
                            Some(f) => f.admits(aligned)?,
                            None => true,
                        };
                        if admitted {
                            on_doc(aligned);
                        }
                    }
                    let Some(next) = aligned.checked_add(1) else {
                        break;
                    };
                    target = next;
                }
                Ok(())
            }
        }
    }

    /// Phrase-aware unranked match: the `local_doc_id`s matching the
    /// terms + phrases under `mode`, ascending — the atoms sibling of
    /// [`Self::token_match`], used whenever the match set contains a
    /// phrase. Under `And`, a missing atom empties the set.
    #[cfg(test)]
    pub(crate) async fn atoms_match_ids(
        &self,
        column: &str,
        terms: &[&str],
        phrases: &[Phrase<String>],
        mode: BoolMode,
    ) -> Result<(Vec<RowId>, MatchWork), FtsError> {
        self.atoms_match_ids_prefetched(column, terms, phrases, mode, None, None)
            .await
    }

    /// [`Self::atoms_match_ids`] with a memo of located postings: a term or
    /// phrase member the memo holds is not looked up in the dictionary. With
    /// a `pool`, the phrase cursors' first seek and the walk run on it, while
    /// the reads stay on this task. Without one they run on the task that
    /// polls this future.
    pub(crate) async fn atoms_match_ids_prefetched(
        &self,
        column: &str,
        terms: &[&str],
        phrases: &[Phrase<String>],
        mode: BoolMode,
        prefetched: Option<&FetchedTermMemo>,
        pool: Option<&ThreadPool>,
    ) -> Result<(Vec<RowId>, MatchWork), FtsError> {
        let (docs, work) = self
            .atoms_match_blob_ids_prefetched(column, terms, phrases, mode, prefetched, pool)
            .await?;
        Ok((self.ids_to_rows_async(docs).await?, work))
    }

    /// [`Self::atoms_match_ids_prefetched`] in blob ids, ascending, without reading the doc-id
    /// map.
    pub(crate) async fn atoms_match_blob_ids_prefetched(
        &self,
        column: &str,
        terms: &[&str],
        phrases: &[Phrase<String>],
        mode: BoolMode,
        prefetched: Option<&FetchedTermMemo>,
        pool: Option<&ThreadPool>,
    ) -> Result<(Vec<FtsDocId>, MatchWork), FtsError> {
        let column_id = self.resolve_column_id(column)?;
        // Unranked: built to match, so no global idf and no norms; the
        // column's length array is never read.
        let (built, dict_ranges) = self
            .build_atom_cursors(
                column_id,
                terms,
                phrases,
                QueryIdf::ThisFile,
                prefetched,
                CursorUse::Match,
                pool,
            )
            .await?;
        let missing_and_atom = mode == BoolMode::And && built.iter().any(Option::is_none);
        let atoms: Vec<AnyCursor> = built.into_iter().flatten().collect();
        // The atoms that DID build cost their bytes even when a missing
        // AND atom empties the result — mirrors `prepare_clauses`.
        let mut work = MatchWork::for_atoms(&atoms);
        work.planned_ranges += dict_ranges;
        if missing_and_atom || atoms.is_empty() {
            return Ok((Vec::new(), work));
        }
        let n_docs = self.n_docs;
        let (walk, walk_ns) = on_pool_or_here(pool, "phrase walk", move || {
            timed_section(|| {
                let mut out = Vec::new();
                Self::walk_atoms_match(n_docs, atoms, mode, None, |d| out.push(FtsDocId::new(d)))
                    .map(|()| out)
            })
        })
        .await?;
        work.kernel_cpu_ns = walk_ns;
        Ok((walk?, work))
    }

    /// Phrase-aware unranked match **count** — the atoms sibling of
    /// [`Self::token_match_count`].
    #[cfg(test)]
    pub(crate) async fn atoms_match_count(
        &self,
        column: &str,
        terms: &[&str],
        phrases: &[Phrase<String>],
        mode: BoolMode,
        neg_terms: &[&str],
        neg_phrases: &[Phrase<String>],
    ) -> Result<(u64, MatchWork), FtsError> {
        self.atoms_match_count_prefetched(
            column,
            terms,
            phrases,
            mode,
            neg_terms,
            neg_phrases,
            None,
        )
        .await
    }

    /// [`Self::atoms_match_count`] with a memo of located postings: a term or
    /// phrase member the memo holds is not looked up in the dictionary.
    #[allow(clippy::too_many_arguments)]
    pub(crate) async fn atoms_match_count_prefetched(
        &self,
        column: &str,
        terms: &[&str],
        phrases: &[Phrase<String>],
        mode: BoolMode,
        neg_terms: &[&str],
        neg_phrases: &[Phrase<String>],
        prefetched: Option<&FetchedTermMemo>,
    ) -> Result<(u64, MatchWork), FtsError> {
        let column_id = self.resolve_column_id(column)?;
        // Plain terms on both sides: count by probing or folding, whichever
        // reads less, instead of walking the atoms a document at a time.
        if phrases.is_empty() && neg_phrases.is_empty() && !neg_terms.is_empty() {
            let pos = self
                .build_term_cursors(
                    column_id,
                    terms,
                    QueryIdf::ThisFile,
                    CursorUse::Count,
                    None,
                    prefetched,
                )
                .await?;
            let mut work = MatchWork::for_cursors(&pos);
            if mode == BoolMode::And && pos.len() != terms.len() {
                return Ok((0, work));
            }
            let neg = self
                .build_term_cursors(
                    column_id,
                    neg_terms,
                    QueryIdf::ThisFile,
                    CursorUse::Count,
                    None,
                    prefetched,
                )
                .await?;
            work.postings_bytes += MatchWork::for_cursors(&neg).postings_bytes;
            let (n, walk_ns) = timed_section(|| count_excluding(pos, mode == BoolMode::And, neg));
            work.kernel_cpu_ns = walk_ns;
            return Ok((n, work));
        }
        // Unranked: built to match, so no global idf and no norms; the
        // column's length array is never read.
        let (built, dict_ranges) = self
            .build_atom_cursors(
                column_id,
                terms,
                phrases,
                QueryIdf::ThisFile,
                prefetched,
                CursorUse::Match,
                None,
            )
            .await?;
        let missing_and_atom = mode == BoolMode::And && built.iter().any(Option::is_none);
        let atoms: Vec<AnyCursor> = built.into_iter().flatten().collect();
        let mut work = MatchWork::for_atoms(&atoms);
        work.planned_ranges += dict_ranges;
        if missing_and_atom || atoms.is_empty() {
            return Ok((0, work));
        }
        // Negated clauses become a skip-based exclusion gate, never a
        // materialized set: each surviving positive doc is `skip_to`-probed
        // against the negated cursors, so a common negated term's long list
        // is only partially decoded. Empty ⇒ `None`, the same walk as an
        // unnegated count.
        let mut filter = None;
        if !neg_terms.is_empty() || !neg_phrases.is_empty() {
            let (neg_built, neg_dict_ranges) = self
                .build_atom_cursors(
                    column_id,
                    neg_terms,
                    neg_phrases,
                    QueryIdf::ThisFile,
                    prefetched,
                    CursorUse::Match,
                    None,
                )
                .await?;
            let neg_atoms: Vec<AnyCursor> = neg_built.into_iter().flatten().collect();
            // Count the negated clause's posting work the same way the
            // positive atoms above (and the scored path's `ExcludeFilter`)
            // are counted — planned posting bytes + ranges from cursor
            // metadata — so op_stats prices a negated count consistently.
            // (Like every skip/leapfrog path, this is a planned figure, not
            // the partial bytes the skip probe actually decodes.)
            work.postings_bytes += atom_cursor_bytes(&neg_atoms);
            work.planned_ranges += atom_planned_ranges(&neg_atoms) + neg_dict_ranges;
            if !neg_atoms.is_empty() {
                filter = Some(AtomExcludeFilter::new(neg_atoms));
            }
        }
        let (walk, walk_ns) = timed_section(|| {
            let mut n = 0u64;
            Self::walk_atoms_match(self.n_docs, atoms, mode, filter, |_| n += 1).map(|()| n)
        });
        work.kernel_cpu_ns = walk_ns;
        Ok((walk?, work))
    }

    /// Resolve a column name to its dense column_id, or
    /// `FtsError::UnknownColumn` if the column isn't FTS-indexed in
    /// this superfile. Shared by every public search entry point.
    pub(super) fn resolve_column_id(&self, column: &str) -> Result<u32, FtsError> {
        self.column_id_by_name
            .get(column)
            .copied()
            .ok_or_else(|| FtsError::UnknownColumn(column.to_string()))
    }

    /// Unranked token match over a **token list** — the no-scoring
    /// sibling of [`Self::search`]. `mode = And` returns the
    /// `local_doc_id`s present in *every* token's posting list
    /// (intersection); `mode = Or` returns those in *any* (union), in
    /// ascending doc-id order.
    ///
    /// Reuses the same [`build_term_cursors`](Self::build_term_cursors)
    /// the scored path uses, then walks the cursors —
    /// [`collect_and_intersect`](Self::collect_and_intersect) for `And`,
    /// [`or_merge_unranked`] for `Or` — with no BM25 scoring and no
    /// top-k heap, so nothing is ranked. Cursors traverse blocks in
    /// doc-id order, so the result is already ascending (no re-sort).
    pub async fn token_match(
        &self,
        column: &str,
        tokens: &[&str],
        mode: BoolMode,
    ) -> Result<(Vec<RowId>, MatchWork), FtsError> {
        self.token_match_prefetched(column, tokens, mode, None, &QueryDict::default())
            .await
    }

    /// [`Self::token_match`] with the terms a caller has already resolved
    /// — from a table-level term index that knows where each term's
    /// postings sit — served from `prefetched`. When the memo covers every
    /// token the dictionary is never opened; a token it lacks resolves
    /// through the dictionary as usual.
    pub(crate) async fn token_match_prefetched(
        &self,
        column: &str,
        tokens: &[&str],
        mode: BoolMode,
        prefetched: Option<&FetchedTermMemo>,
        dict: &QueryDict,
    ) -> Result<(Vec<RowId>, MatchWork), FtsError> {
        let (docs, work) = self
            .token_match_prefetched_in_blob_ids(column, tokens, mode, prefetched, dict)
            .await?;
        Ok((self.ids_to_rows_async(docs).await?, work))
    }

    /// [`Self::token_match_prefetched`] in blob ids, ascending, without reading the doc-id map.
    pub(crate) async fn token_match_prefetched_in_blob_ids(
        &self,
        column: &str,
        tokens: &[&str],
        mode: BoolMode,
        prefetched: Option<&FetchedTermMemo>,
        dict: &QueryDict,
    ) -> Result<(Vec<FtsDocId>, MatchWork), FtsError> {
        self.token_match_counted_in_blob_ids(column, tokens, mode, None, prefetched, dict)
            .await
    }

    /// The rows holding at least [`WordCount`]'s count of `tokens`, each
    /// token standing for its words in the count; otherwise as
    /// [`Self::token_match_prefetched`] in [`BoolMode::Or`].
    pub(crate) async fn token_match_at_least_prefetched(
        &self,
        column: &str,
        tokens: &[&str],
        count: &WordCount,
        prefetched: Option<&FetchedTermMemo>,
        dict: &QueryDict,
    ) -> Result<(Vec<RowId>, MatchWork), FtsError> {
        let (docs, work) = self
            .token_match_counted_in_blob_ids(
                column,
                tokens,
                BoolMode::Or,
                Some(count),
                prefetched,
                dict,
            )
            .await?;
        Ok((self.ids_to_rows_async(docs).await?, work))
    }

    /// [`Self::token_match_prefetched_in_blob_ids`], an `Or` narrowed to
    /// the documents holding `at_least`'s count of words when it is given.
    async fn token_match_counted_in_blob_ids(
        &self,
        column: &str,
        tokens: &[&str],
        mode: BoolMode,
        at_least: Option<&WordCount>,
        prefetched: Option<&FetchedTermMemo>,
        dict: &QueryDict,
    ) -> Result<(Vec<FtsDocId>, MatchWork), FtsError> {
        // An unknown column is an error even with no tokens to look up.
        self.resolve_column_id(column)?;
        if tokens.is_empty() {
            return Ok((Vec::new(), MatchWork::default()));
        }
        let (slots, lookup_ranges) = self
            .term_slots_prefetched(column, tokens, prefetched, dict)
            .await?;
        let gate = match at_least {
            Some(count) => count.over_held(slots.iter().map(Option::is_some)),
            None => WordGate::AnyWord,
        };
        let cursors: Vec<TermCursor> = slots.into_iter().flatten().collect();
        let mut work = cursors_work(&cursors, lookup_ranges);
        let (docs, walk_ns) = timed_section(|| match mode {
            BoolMode::And => {
                // AND needs every token present; a missing token ⇒ empty
                // set. Otherwise intersect via the same optimized
                // block flat-merge the ranked scorer uses.
                if cursors.len() != tokens.len() {
                    return Vec::new();
                }
                self.collect_and_intersect(cursors)
            }
            BoolMode::Or => match gate {
                WordGate::Nothing => Vec::new(),
                WordGate::AnyWord => or_blob_ids(cursors),
                WordGate::Count(count) => or_merge_at_least(cursors, &count)
                    .into_iter()
                    .map(FtsDocId::new)
                    .collect(),
            },
        });
        work.kernel_cpu_ns = walk_ns;
        Ok((docs, work))
    }

    /// The documents holding `term` in `column`, in blob ids, as a bitmap ([`term_bitmap`]).
    /// Its postings are decoded on `pool` when they are many ([`on_pool_if_heavy`]).
    pub(crate) async fn term_blob_id_bitmap(
        &self,
        column: &str,
        term: &str,
        prefetched: Option<&FetchedTermMemo>,
        dict: &QueryDict,
        pool: Option<&ThreadPool>,
    ) -> Result<(RoaringBitmap, MatchWork), FtsError> {
        let (cursors, mut work) = self
            .term_cursors_prefetched(column, &[term], prefetched, dict)
            .await?;
        let n_docs = self.n_docs;
        let mass = cursors.iter().map(|cursor| cursor.df).sum();
        let (docs, walk_ns) = on_pool_if_heavy(pool, mass, "term bitmap", move || {
            timed_section(|| term_bitmap(cursors, n_docs))
        })
        .await?;
        work.kernel_cpu_ns = walk_ns;
        Ok((docs?, work))
    }

    /// The documents holding `term` in `column`, in blob ids, ascending. Its postings are decoded
    /// on `pool` when they are many ([`on_pool_if_heavy`]).
    pub(super) async fn term_blob_ids(
        &self,
        column: &str,
        term: &str,
        prefetched: Option<&FetchedTermMemo>,
        dict: &QueryDict,
        pool: Option<&ThreadPool>,
    ) -> Result<(Vec<FtsDocId>, MatchWork), FtsError> {
        let (cursors, mut work) = self
            .term_cursors_prefetched(column, &[term], prefetched, dict)
            .await?;
        let mass = cursors.iter().map(|cursor| cursor.df).sum();
        let (docs, walk_ns) = on_pool_if_heavy(pool, mass, "term ids", move || {
            timed_section(|| or_blob_ids(cursors))
        })
        .await?;
        work.kernel_cpu_ns = walk_ns;
        Ok((docs, work))
    }

    /// Where the cursors of `tokens` find the dictionary entries `prefetched` lacks, and how many
    /// ranges finding them read: none when the memo holds every token; the whole dictionary,
    /// through `dict`, when a step reads it whole (see [`Self::reads_dict_whole`]); and otherwise
    /// only the blocks those tokens fall in, so a few lookups in a large dictionary read a few
    /// blocks rather than all of it.
    async fn cursor_entries(
        &self,
        column_id: u32,
        tokens: &[&str],
        prefetched: Option<&FetchedTermMemo>,
        dict: &QueryDict,
    ) -> Result<(CursorEntries, u64), FtsError> {
        if prefetched.is_some_and(|m| m.covers(tokens)) {
            return Ok((CursorEntries::Memo, 0));
        }
        if self.reads_dict_whole(dict) {
            let (bytes, fetched) = self.query_dict(dict).await?;
            return Ok((CursorEntries::Whole(bytes), u64::from(fetched)));
        }
        let name = &self.columns[column_id as usize].name;
        let lacking: Vec<usize> = (0..tokens.len())
            .filter(|&at| !prefetched.is_some_and(|m| m.contains(tokens[at])))
            .collect();
        let keys: Vec<Vec<u8>> = lacking
            .iter()
            .map(|&at| make_key(name, tokens[at]))
            .collect();
        let mut work = MatchWork::default();
        let found = self.block_entries(&keys, &mut work).await?;
        let mut entries = vec![None; tokens.len()];
        for (at, entry) in lacking.into_iter().zip(found) {
            entries[at] = entry;
        }
        Ok((CursorEntries::Entries(entries), work.planned_ranges))
    }

    /// The cursors of `tokens` in `column` that this blob holds, each looked up in `prefetched`
    /// where it holds the token and in the dictionary, read through `dict`, otherwise; and what
    /// building them read.
    async fn term_cursors_prefetched(
        &self,
        column: &str,
        tokens: &[&str],
        prefetched: Option<&FetchedTermMemo>,
        dict: &QueryDict,
    ) -> Result<(Vec<TermCursor>, MatchWork), FtsError> {
        let (slots, lookup_ranges) = self
            .term_slots_prefetched(column, tokens, prefetched, dict)
            .await?;
        let cursors: Vec<TermCursor> = slots.into_iter().flatten().collect();
        let work = cursors_work(&cursors, lookup_ranges);
        Ok((cursors, work))
    }

    /// A cursor slot per token, `None` where the file lacks it, and the dictionary ranges read
    /// to build them ([`Self::term_cursors_prefetched`]).
    async fn term_slots_prefetched(
        &self,
        column: &str,
        tokens: &[&str],
        prefetched: Option<&FetchedTermMemo>,
        dict: &QueryDict,
    ) -> Result<(Vec<Option<TermCursor>>, u64), FtsError> {
        let column_id = self.resolve_column_id(column)?;
        // The entries only of tokens the memo lacks, read through `dict`.
        let (entries, lookup_ranges) = self
            .cursor_entries(column_id, tokens, prefetched, dict)
            .await?;
        let slots = self
            .build_term_cursors_opt(
                column_id,
                tokens,
                QueryIdf::ThisFile,
                CursorUse::Count,
                None,
                prefetched,
                entries.lookup(),
                false,
            )
            .await?;
        // The cursors are built, so a dictionary `dict` did not keep is let go before the walk and
        // any doc-id map read after it.
        drop(entries);
        Ok((slots, lookup_ranges))
    }

    /// The documents of `column` holding every one of `tokens` whose length is
    /// the tokens' count, as rows: all an exact match of the string the tokens
    /// came from can be, since an equal string analyzes to the same tokens. A
    /// column analyzed by an older chain keeps every document that holds the
    /// tokens, as its terms may split the string differently.
    pub(crate) async fn exact_match_candidates(
        &self,
        column: &str,
        tokens: &[&str],
        prefetched: Option<&FetchedTermMemo>,
        dict: &QueryDict,
    ) -> Result<(Vec<RowId>, MatchWork), FtsError> {
        let column_id = self.resolve_column_id(column)?;
        if tokens.is_empty() {
            return Ok((Vec::new(), MatchWork::default()));
        }
        let (entries, lookup_ranges) = self
            .cursor_entries(column_id, tokens, prefetched, dict)
            .await?;
        let cursors: Vec<TermCursor> = self
            .build_term_cursors_opt(
                column_id,
                tokens,
                QueryIdf::ThisFile,
                CursorUse::Count,
                None,
                prefetched,
                entries.lookup(),
                false,
            )
            .await?
            .into_iter()
            .flatten()
            .collect();
        drop(entries);
        let mut work = MatchWork::for_cursors(&cursors);
        work.planned_ranges += lookup_ranges;
        if cursors.len() != tokens.len() {
            return Ok((Vec::new(), work));
        }
        let (docs, walk_ns) = timed_section(|| self.collect_and_intersect(cursors));
        work.kernel_cpu_ns = walk_ns;
        let col = &self.columns[column_id as usize];
        let current = chain_revision(col.analyzer, col.stopwords, col.stemmer);
        let docs = match col.analysis_revision.is_some_and(|r| r >= current) && !docs.is_empty() {
            true => {
                // The writer caps a stored length before bucketing it.
                let len = u32::try_from(tokens.len()).unwrap_or(u32::MAX);
                let want = bm25::quantize_len(len.min(DOC_LENGTH_STORED_MAX));
                let ids: Vec<u32> = docs.iter().map(|d| d.get()).collect();
                let buckets = self
                    .doc_buckets(column_id, &ids, CANDIDATE_MAX_RANGES)
                    .await?;
                docs.into_iter()
                    .zip(buckets)
                    .filter(|&(_, bucket)| bucket == want)
                    .map(|(d, _)| d)
                    .collect()
            }
            false => docs,
        };
        Ok((self.ids_to_rows_async(docs).await?, work))
    }

    /// The cursors an `Or` [`Self::token_match_prefetched`] walks over
    /// `tokens`, built once (the postings fetch and skip-table parse) for
    /// [`Self::token_match_range_in_blob_ids`] to walk one doc-id slice at a
    /// time, with what the build read. Slices of one superfile share the
    /// set; each walks a clone of its cursors. Decides here, once for the file, whether its
    /// slices translate through a kept map or read pages ([`Self::kept_doc_map_within_budget`]).
    pub(crate) async fn match_cursor_set(
        &self,
        column: &str,
        tokens: &[&str],
        prefetched: Option<&FetchedTermMemo>,
    ) -> Result<(OrCursorSet, MatchWork), FtsError> {
        let set = self
            .build_cursor_set(
                column,
                tokens,
                QueryIdf::ThisFile,
                CursorUse::Count,
                prefetched,
            )
            .await?;
        // With no map kept, the slices read only their own pages, so the map's CRC is checked here.
        if set.df_sum() > 0 && self.kept_doc_map_within_budget().await?.is_none() {
            self.check_map_crc_for(set.df_sum()).await?;
        }
        let work = MatchWork {
            postings_bytes: set.postings_bytes(),
            planned_ranges: set.planned_ranges() + dictionary_fetches(tokens, prefetched),
            kernel_cpu_ns: 0,
        };
        Ok((set, work))
    }

    /// The doc ids in `[start, end)` that hold any of `set`'s terms, in blob order: one slice of
    /// an `Or` [`Self::token_match_prefetched`], for [`Self::held_ids_to_rows`] or
    /// [`Self::ids_to_rows_in_pages`] to turn into rows. The slices together match what the whole
    /// walk matches. The work holds the walk's time alone; the set's build counted its bytes.
    pub(crate) fn token_match_range_in_blob_ids(
        &self,
        set: &OrCursorSet,
        start: u32,
        end: u32,
    ) -> Result<(Vec<FtsDocId>, MatchWork), FtsError> {
        let mut work = MatchWork::default();
        if set.cursors.is_empty() || start >= end {
            return Ok((Vec::new(), work));
        }
        let (docs, walk_ns) = timed_section(|| {
            or_merge_unranked_in(set.cursors.clone(), start, end)
                .into_iter()
                .map(FtsDocId::new)
                .collect::<Vec<_>>()
        });
        work.kernel_cpu_ns = walk_ns;
        Ok((docs, work))
    }

    /// Unranked token-match **count** — the cardinality
    /// [`token_match`](Self::token_match) would return, without
    /// materializing the doc-id `Vec`. The AND path counts its
    /// intersection, the OR path its union walk; both skip the
    /// `Vec<u32>` so a high-cardinality count doesn't allocate one id
    /// per match.
    pub async fn token_match_count(
        &self,
        column: &str,
        tokens: &[&str],
        mode: BoolMode,
    ) -> Result<(u64, MatchWork), FtsError> {
        self.token_match_count_prefetched(column, tokens, mode, None)
            .await
    }

    /// [`Self::token_match_count`] served from `prefetched`, as
    /// [`Self::token_match_prefetched`] is.
    pub(crate) async fn token_match_count_prefetched(
        &self,
        column: &str,
        tokens: &[&str],
        mode: BoolMode,
        prefetched: Option<&FetchedTermMemo>,
    ) -> Result<(u64, MatchWork), FtsError> {
        let column_id = self.resolve_column_id(column)?;
        if tokens.is_empty() {
            return Ok((0, MatchWork::default()));
        }
        let cursors = self
            .build_term_cursors(
                column_id,
                tokens,
                QueryIdf::ThisFile,
                CursorUse::Count,
                None,
                prefetched,
            )
            .await?;
        let mut work = MatchWork::for_cursors(&cursors);
        work.planned_ranges += dictionary_fetches(tokens, prefetched);
        let (n, walk_ns) = timed_section(|| match mode {
            BoolMode::And => {
                if cursors.len() != tokens.len() {
                    return 0;
                }
                count_and_planned(cursors)
            }
            BoolMode::Or => or_count_unranked(cursors),
        });
        work.kernel_cpu_ns = walk_ns;
        Ok((n, work))
    }

    /// What a table-level term index records about each of `tokens` in
    /// `column`, in input order — `None` for an absent token: its `df`, the
    /// upper bound on the BM25 score it can reach in this superfile, and
    /// its dictionary entry. One dictionary resolution and one cursor build
    /// serve all three: a built cursor already carries the term's `df` and
    /// its maximum block score, so nothing is read twice.
    ///
    /// The bound is scored at this superfile's own idf and declared
    /// parameters, exactly as its stored block maxima are: for a long term
    /// the maximum over its skip entries, for a short or inline term the
    /// maximum over its postings. A query rescales it for a global idf the
    /// same way the in-superfile bounds are.
    #[cfg(test)]
    pub(crate) async fn term_index_facts(
        &self,
        column: &str,
        tokens: &[&str],
    ) -> Result<Vec<Option<TermIndexFact>>, FtsError> {
        self.resolve_column_id(column)?;
        if tokens.is_empty() {
            return Ok(Vec::new());
        }
        let dict_bytes = self.dict_bytes_async().await?;
        self.term_index_facts_with(&dict_bytes, column, tokens, 0)
            .await
    }

    /// [`Self::term_index_facts`] over `dict_bytes`, this reader's dictionary
    /// already fetched by the caller.
    pub(crate) async fn term_index_facts_with(
        &self,
        dict_bytes: &[u8],
        column: &str,
        tokens: &[&str],
        head_depth: usize,
    ) -> Result<Vec<Option<TermIndexFact>>, FtsError> {
        self.debug_assert_own_dict(dict_bytes);
        let column_id = self.resolve_column_id(column)?;
        if tokens.is_empty() {
            return Ok(Vec::new());
        }
        // Read the length array now, so a read that fails is returned here
        // rather than standing in as a column with no documents.
        self.ensure_norms(column_id).await?;
        let dict = Self::open_dict(dict_bytes)?;
        let col_meta = &self.columns[column_id as usize];
        let entries: Vec<Option<DictEntry>> = tokens
            .iter()
            .map(|token| dict.lookup(&make_key(&col_meta.name, token)))
            .collect();
        let norms = HeadNorms::of(col_meta);
        let cursors = self
            .build_term_cursors_opt(
                column_id,
                tokens,
                QueryIdf::ThisFile,
                norms.cursor_use(),
                None,
                None,
                TermLookup::Whole(dict_bytes),
                false,
            )
            .await?;
        Ok(entries
            .into_iter()
            .zip(cursors)
            .map(|(entry, cursor)| {
                let mut cursor = cursor?;
                let entry = entry?;
                let long = matches!(entry, DictEntry::Pfor { short: false, .. });
                let positions = (long && col_meta.positions)
                    .then(|| TermMeta::parse_head(&cursor.bytes, 0, true).ok())
                    .flatten()
                    .map(|(meta, _)| (meta.positions_offset, meta.positions_length));
                // A depth of zero is read as one: an empty head would read
                // as a term no document carries.
                let (head, bound) = self.head_of(&mut cursor, norms, head_depth.max(1));
                Some(TermIndexFact {
                    df: cursor.df,
                    bound,
                    entry,
                    head,
                    positions,
                })
            })
            .collect())
    }

    /// The best `depth` documents of a scored cursor by impact, with the
    /// best impact left out as the tail, and the largest key among them —
    /// the term's bound here. Blocks whose maximum cannot beat the running
    /// `depth`-th impact are skipped undecoded, as the single-term search
    /// skips them; the cursor is consumed.
    fn head_of(
        &self,
        cursor: &mut TermCursor,
        norms: HeadNorms<'_>,
        depth: usize,
    ) -> (TermHead, f32) {
        // A common term keeps its proportional share, as a build's head
        // does, so a table rebuilt from its superfiles gets the heads a
        // fresh build would.
        let depth = depth.max(proportional_head_depth(cursor.df) as usize);
        // Most terms have a document or two: the heap is sized by what the
        // term has, up to the depth and the tail.
        let mut heap: BinaryHeap<TopKEntry<(FtsDocId, u32)>> =
            BinaryHeap::with_capacity((depth + 1).min(cursor.df as usize + 1));
        // The largest tf per length bucket over every document: no block
        // is skipped, since a skipped one could hold a bucket's largest.
        let mut bucket_max = [0u32; LEN_BUCKETS];
        while !cursor.is_exhausted() {
            let doc = cursor.current_doc_id();
            let tf = cursor.current_tf();
            let slot = &mut bucket_max[usize::from(norms.bucket(doc))];
            *slot = (*slot).max(tf);
            let score = norms.rank(cursor.idf_weight, tf, doc);
            if heap.len() <= depth {
                heap.push(TopKEntry(score, (FtsDocId::new(doc), tf)));
            } else if let Some(mut worst) = heap.peek_mut()
                && score > worst.0
            {
                *worst = TopKEntry(score, (FtsDocId::new(doc), tf));
            }
            cursor.next();
        }
        // The key of a document, as the term index orders its tiers, at
        // the average length and parameters this file scores at.
        let key = |(id, tf): (FtsDocId, u32)| bm25::tf_factor(tf, norms.norm(id.get()));
        let mut hits = Vec::new();
        let (bound, tail) = finish_head(&mut heap, depth, &mut hits, key);
        let docs = hits
            .into_iter()
            .map(|((id, tf), _)| (id.get(), tf, norms.bucket(id.get())))
            .collect();
        let buckets = bucket_max
            .iter()
            .enumerate()
            .filter(|(_, tf)| **tf > 0)
            .map(|(b, tf)| (b as u8, *tf))
            .collect();
        (
            TermHead {
                docs,
                tail,
                buckets,
            },
            bound,
        )
    }

    /// Up to `limit` of `column`'s terms after `after` (from the first when
    /// `None`), in term order, each with what [`Self::term_index_facts_with`]
    /// records for it. Walks the dictionary with its values, avoiding a
    /// separate term lookup for each entry.A df=1 inline term gets its fact
    /// straight from its entry: its one posting's score is its bound, so no
    /// cursor is built. `dict_bytes` is this reader's dictionary, fetched
    /// once by the caller.
    pub(crate) async fn term_index_facts_after(
        &self,
        dict_bytes: &[u8],
        column: &str,
        after: Option<&[u8]>,
        limit: usize,
        head_depth: usize,
    ) -> Result<Vec<(Vec<u8>, Option<TermIndexFact>)>, FtsError> {
        let column_id = self.resolve_column_id(column)?;
        // The walk starts at `after` itself, which the caller already has.
        let mut entries =
            self.column_terms_from(dict_bytes, column_id, after.unwrap_or(b""), limit + 1)?;
        if let Some(after) = after
            && entries
                .first()
                .is_some_and(|(term, _)| term.as_slice() == after)
        {
            entries.remove(0);
        }
        entries.truncate(limit);
        self.ensure_norms(column_id).await?;
        let col_meta = &self.columns[column_id as usize];
        let norms = HeadNorms::of(col_meta);
        let mut out = Vec::with_capacity(entries.len());
        let mut with_postings: Vec<usize> = Vec::new();
        for (term, entry) in entries {
            let fact = match entry {
                DictEntry::Inline { doc_id, tf } => {
                    // The one posting is the whole list: its key is the
                    // bound, the head is that document, and nothing is left
                    // out.
                    let tf = col_meta.inline_tf(tf);
                    let bound = bm25::tf_factor(tf, norms.norm(doc_id));
                    let bucket = norms.bucket(doc_id);
                    let head = TermHead {
                        docs: vec![(doc_id, tf, bucket)],
                        tail: 0.0,
                        buckets: vec![(bucket, tf)],
                    };
                    Some(TermIndexFact {
                        df: 1,
                        bound,
                        entry,
                        head,
                        positions: None,
                    })
                }
                DictEntry::Pfor { .. } => {
                    with_postings.push(out.len());
                    None
                }
            };
            out.push((term, fact));
        }
        // The rest need their postings read: the lookup path serves them.
        let facts = {
            let terms = with_postings
                .iter()
                .map(|&i| from_utf8(&out[i].0))
                .collect::<Result<Vec<&str>, _>>()
                .map_err(|_| FtsError::Read(ReadError::Malformed("non-utf8 term".into())))?;
            self.term_index_facts_with(dict_bytes, column, &terms, head_depth)
                .await?
        };
        for (i, fact) in with_postings.into_iter().zip(facts) {
            out[i].1 = fact;
        }
        Ok(out)
    }

    /// Document frequency for each of `tokens` in `column` — the number
    /// of docs containing each — in input order, read cheaply from the
    /// index **without** decoding posting lists.
    ///
    /// The whole set resolves against **one** dictionary parse and **one**
    /// coalesced header fetch, rather than one parse + one fetch per token: the
    /// dictionary is opened once, every token is classified by an in-memory
    /// dictionary lookup (absent → `0`; inline df=1 term → `1`; PFOR term → its
    /// `df`, the first 4 bytes of its 20-byte metadata header), and all the
    /// PFOR headers are pulled in a single batched
    /// [`Self::fetch_term_postings`] call (which coalesces adjacent ranges into
    /// a minimal set of parallel GETs). This matters on the global-statistics
    /// path, where a superfile is probed for every scored term of a query at
    /// once.
    pub async fn term_dfs(
        &self,
        column: &str,
        tokens: &[&str],
    ) -> Result<(Vec<u64>, MatchWork), FtsError> {
        let keys = self.term_keys(column, tokens)?;
        if keys.is_empty() {
            return Ok((Vec::new(), MatchWork::default()));
        }
        let (dict_bytes, fetched) = self.query_dict(&QueryDict::default()).await?;
        let dict = Self::open_dict(&dict_bytes)?;
        let entries = keys.iter().map(|key| dict.lookup(key)).collect();
        let work = MatchWork {
            planned_ranges: u64::from(fetched),
            ..MatchWork::default()
        };
        self.dfs_of_entries(entries, work).await
    }

    /// [`Self::term_dfs`] for an estimate: from the whole dictionary when a
    /// step reads it whole (see [`Self::reads_dict_whole`]), and otherwise
    /// from the dictionary blocks the tokens fall in. The estimate decides whether the index is
    /// read at all, so when it says no, the scan has downloaded a few blocks
    /// rather than a dictionary it never uses.
    pub(crate) async fn term_dfs_with_dict(
        &self,
        column: &str,
        tokens: &[&str],
        dict: &QueryDict,
    ) -> Result<(Vec<u64>, MatchWork), FtsError> {
        let keys = self.term_keys(column, tokens)?;
        if keys.is_empty() {
            return Ok((Vec::new(), MatchWork::default()));
        }
        let mut work = MatchWork::default();
        let entries = if self.reads_dict_whole(dict) {
            // The dictionary read counts once, when this call made it.
            let (dict_bytes, fetched) = self.query_dict(dict).await?;
            work.planned_ranges += u64::from(fetched);
            let dict = Self::open_dict(&dict_bytes)?;
            keys.iter().map(|key| dict.lookup(key)).collect()
        } else {
            self.block_entries(&keys, &mut work).await?
        };
        self.dfs_of_entries(entries, work).await
    }

    /// The dictionary key of each of `tokens` in `column`.
    fn term_keys(&self, column: &str, tokens: &[&str]) -> Result<Vec<Vec<u8>>, FtsError> {
        let column_id = self.resolve_column_id(column)?;
        let name = &self.columns[column_id as usize].name;
        Ok(tokens.iter().map(|token| make_key(name, token)).collect())
    }

    /// The document frequency of each dictionary entry (`None` for a term
    /// the dictionary lacks), adding the header reads to `work`.
    async fn dfs_of_entries(
        &self,
        entries: Vec<Option<DictEntry>>,
        mut work: MatchWork,
    ) -> Result<(Vec<u64>, MatchWork), FtsError> {
        // Absent and inline terms get their df here; each PFOR term's
        // header range is collected for the single batched fetch below,
        // remembering which slot it fills so results scatter back in order.
        let mut dfs = vec![0u64; entries.len()];
        let mut header_ranges: Vec<(usize, usize)> = Vec::new();
        let mut pfor_slots: Vec<(usize, bool)> = Vec::new();
        for (i, entry) in entries.into_iter().enumerate() {
            match entry {
                None => {}
                Some(packed) => match packed {
                    DictEntry::Inline { .. } => dfs[i] = 1,
                    DictEntry::Pfor {
                        metadata_offset,
                        postings_length,
                        short,
                    } => {
                        // A long term's df heads its 20-byte header; a
                        // short body is at most a few hundred bytes and
                        // leads with its df, so fetch it whole.
                        let len = match short {
                            true => postings_length as usize,
                            false => TERM_META_SIZE,
                        };
                        header_ranges.push((metadata_offset as usize, len));
                        pfor_slots.push((i, short));
                    }
                },
            }
        }

        // One coalesced fetch for every PFOR header; `df` is its first 4
        // bytes. Each header is one planned range (pre-coalesce), and its
        // bytes count as indexed work — the walk read them.
        if !header_ranges.is_empty() {
            let fetched = self.fetch_term_postings(&header_ranges).await?;
            work.planned_ranges += header_ranges.len() as u64;
            let (decoded, decode_ns) = timed_section(|| {
                for (fetched_idx, &(slot, short)) in pfor_slots.iter().enumerate() {
                    let header = fetched.get(fetched_idx).ok_or_else(|| {
                        FtsError::Read(ReadError::Malformed(
                            "term_dfs: fetched fewer headers than requested".into(),
                        ))
                    })?;
                    work.postings_bytes += header.len() as u64;
                    let header_bytes = header.as_ref();
                    if short {
                        dfs[slot] = u64::from(short_df(header_bytes).ok_or_else(|| {
                            FtsError::Read(ReadError::Malformed(
                                "term_dfs: short-form term body does not decode".into(),
                            ))
                        })?);
                        continue;
                    }
                    if header_bytes.len() < U32_BYTES {
                        return Err(FtsError::Read(ReadError::Malformed(
                            "term_dfs: short postings header".into(),
                        )));
                    }
                    dfs[slot] = read_u32_le(&header_bytes[0..U32_BYTES]) as u64;
                }
                Ok(())
            });
            decoded?;
            work.kernel_cpu_ns += decode_ns;
        }
        Ok((dfs, work))
    }

    /// Document frequency of a single `token` in `column`. Thin wrapper
    /// over [`Self::term_dfs`]; see it for how `df` is read without
    /// decoding the posting list. Returns `0` if the token isn't in the
    /// column's dictionary. Used by the candidate planner to estimate a
    /// `WHERE` predicate's match count *ahead of* running `token_match`,
    /// so a predicate matching a large fraction of the superfile can
    /// fall back to a plain scan instead of a (losing) index pushdown.
    pub async fn term_df(&self, column: &str, token: &str) -> Result<(u64, MatchWork), FtsError> {
        let (mut dfs, work) = self.term_dfs(column, &[token]).await?;
        Ok((dfs.pop().unwrap_or(0), work))
    }

    /// How `term`'s postings are laid out in `column` of this file, or
    /// `None` if the term is absent. Benchmarks report this for every term
    /// their quality battery names, so the battery is known to reach every
    /// posting form (inline, short, packed, patched, bitset) rather than
    /// assumed to from the term's rank. Reads the term's postings once, the
    /// way a search would, and parses only the block headers.
    #[cfg(any(test, feature = "test-helpers"))]
    pub async fn term_layout(
        &self,
        column: &str,
        term: &str,
    ) -> Result<Option<TermLayout>, FtsError> {
        let column_id = self.resolve_column_id(column)?;
        let col_meta = &self.columns[column_id as usize];
        let dict_bytes = self.dict_bytes_async().await?;
        let dict = Self::open_dict(&dict_bytes)?;
        let key = make_key(&col_meta.name, term);
        let Some(packed) = dict.lookup(&key) else {
            return Ok(None);
        };
        let (metadata_offset, postings_length, short) = match packed {
            DictEntry::Inline { .. } => {
                return Ok(Some(TermLayout {
                    df: 1,
                    inline: true,
                    ..TermLayout::default()
                }));
            }
            DictEntry::Pfor {
                metadata_offset,
                postings_length,
                short,
            } => (metadata_offset, postings_length, short),
        };
        let mut fetched = self
            .fetch_term_postings(&[(metadata_offset as usize, postings_length as usize)])
            .await?;
        let bytes = fetched.pop().expect("one fetched range for one PFOR term");
        if short {
            let df = short_df(bytes.as_ref()).ok_or_else(|| {
                FtsError::Read(ReadError::Malformed(
                    "term_layout: short-form term body does not decode".into(),
                ))
            })?;
            return Ok(Some(TermLayout {
                df: u64::from(df),
                short: true,
                num_blocks: 1,
                ..TermLayout::default()
            }));
        }
        let meta = TermMeta::parse(bytes.as_ref(), 0, col_meta.positions)?;
        let cursor = TermCursor::new(bytes, col_meta, TermIdf::Absent, 1, CursorUse::Count, None)?;
        let mut layout = TermLayout {
            df: meta.df,
            num_blocks: meta.num_blocks,
            has_coarse: meta.has_coarse,
            ..TermLayout::default()
        };
        for b in 0..cursor.block_count() {
            match cursor.block_header(b).encoding {
                ENCODING_PACKED => layout.packed_blocks += 1,
                ENCODING_PATCHED => layout.patched_blocks += 1,
                ENCODING_BITSET => layout.bitset_blocks += 1,
                ENCODING_RUN => layout.run_blocks += 1,
                other => {
                    return Err(FtsError::Read(ReadError::Malformed(format!(
                        "term_layout: block {b} carries unknown encoding {other}"
                    ))));
                }
            }
        }
        Ok(Some(layout))
    }
}

/// The documents `cursors` (one term's, or none) hold in a blob of `n_docs` documents, as a
/// bitmap. A term holding at least one document in [`DENSE_TERM_SHARE`] has its postings ORed
/// straight into a bitset of the blob's documents, which becomes the bitmap whole: no list of its
/// documents is made. A keyword value is often such a term, a sizeable share of a merged file's
/// millions of documents. A rarer term is listed and appended.
fn term_bitmap(cursors: Vec<TermCursor>, n_docs: u32) -> Result<RoaringBitmap, FtsError> {
    match cursors.as_slice() {
        [cursor] if cursor.df.saturating_mul(DENSE_TERM_SHARE) >= u64::from(n_docs) => {
            // The bitset spans this blob's documents; a list reaching past them is a
            // damaged blob, refused before it can index out of the bitset.
            let last = match cursor.predecoded {
                true => cursor.block_doc_ids[..cursor.block_n].iter().max().copied(),
                false => cursor.blocks.last().map(|block| block.last_doc_id),
            };
            if last.is_some_and(|doc| doc >= n_docs) {
                return Err(FtsError::Read(ReadError::Malformed(
                    "fts posting names a document past the blob's end".into(),
                )));
            }
            let mut bits = vec![0u64; n_docs as usize / u64::BITS as usize + 1];
            or_cursors_into_bitset(&mut bits, &cursors);
            Ok(bitset_bitmap(&bits))
        }
        _ => {
            let docs = or_merge_unranked(cursors);
            // The ids stand for rows where the blob is in row order: one past the blob's
            // end is a damaged blob, refused before it names a row the file does not hold.
            if docs.last().is_some_and(|&doc| doc >= n_docs) {
                return Err(FtsError::Read(ReadError::Malformed(
                    "fts posting names a document past the blob's end".into(),
                )));
            }
            Ok(RoaringBitmap::from_sorted_iter(docs.iter().copied())
                .unwrap_or_else(|_| docs.into_iter().collect()))
        }
    }
}

/// What a match over `cursors` costs: the cursors that did build cost their bytes even when a
/// missing AND token empties the result, plus the `lookup_ranges` dictionary reads.
fn cursors_work(cursors: &[TermCursor], lookup_ranges: u64) -> MatchWork {
    let mut work = MatchWork::for_cursors(cursors);
    work.planned_ranges += lookup_ranges;
    work
}

/// The documents any of `cursors` holds, in blob ids, ascending.
fn or_blob_ids(cursors: Vec<TermCursor>) -> Vec<FtsDocId> {
    or_merge_unranked(cursors)
        .into_iter()
        .map(FtsDocId::new)
        .collect()
}

/// The posting form one term takes in one file — see
/// [`FtsReader::term_layout`].
#[cfg(any(test, feature = "test-helpers"))]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TermLayout {
    /// Documents carrying the term in this file.
    pub df: u64,
    /// A df=1 term stored inline in the dictionary: no posting bytes.
    pub inline: bool,
    /// A short-form term (`df <= SUB_BLOCK_LEN`): one bodiless block.
    pub short: bool,
    /// Posting blocks (one for a short term, zero for an inline one).
    pub num_blocks: usize,
    /// Whether the term carries a coarse block-max table.
    pub has_coarse: bool,
    /// Long-form blocks by encoding.
    pub packed_blocks: usize,
    pub patched_blocks: usize,
    pub bitset_blocks: usize,
    /// Blocks of consecutive doc ids, stored with no doc payload.
    pub run_blocks: usize,
}

/// The dictionary entries [`FtsReader::cursor_entries`] found for a cursor build.
enum CursorEntries {
    /// The memo holds every token.
    Memo,
    /// The whole dictionary.
    Whole(Bytes),
    /// Each token's entry, in the tokens' order: `None` for one the memo holds or the dictionary
    /// lacks.
    Entries(Vec<Option<DictEntry>>),
}

impl CursorEntries {
    fn lookup(&self) -> TermLookup<'_> {
        match self {
            // Every token is the memo's: the build reads no dictionary.
            Self::Memo => TermLookup::Read,
            Self::Whole(bytes) => TermLookup::Whole(bytes),
            Self::Entries(entries) => TermLookup::Entries(entries),
        }
    }
}

#[cfg(test)]
mod tests {

    use std::{
        ops::Range,
        sync::{
            Arc, Mutex, OnceLock,
            atomic::{AtomicUsize, Ordering},
        },
    };

    use async_trait::async_trait;
    use bytes::Bytes;

    use super::{
        super::{metadata::OpenOptions, test_util::*},
        *,
    };
    use crate::{
        memory::ConnectionMemoryBudget,
        superfile::{
            BytesLazyByteSource,
            fts::{
                analysis::{Analyzer, Stemmer, Stopwords},
                builder::FtsBuilder,
                posting::{self, BLOCK_LEN, ENCODING_BITSET, ENCODING_PACKED, ENCODING_PATCHED},
            },
            lazy_source::{LazyByteSource, LazyByteSourceError},
        },
    };

    /// Documents in the reordered blob the dictionary-lifetime test matches.
    const DICT_LIFETIME_DOCS: u32 = 64;

    /// A limit this many times a dictionary: half of its 90% holds the dictionary, the share does not.
    const NO_ROOM_LIMIT_PER_DICTIONARY: u64 = 3;

    /// A dictionary buffer handed out by [`DictWatchSource`]; it counts itself live until the last
    /// slice of it drops.
    struct WatchedDict {
        bytes: Bytes,
        live: Arc<AtomicUsize>,
    }

    impl AsRef<[u8]> for WatchedDict {
        fn as_ref(&self) -> &[u8] {
            &self.bytes
        }
    }

    impl Drop for WatchedDict {
        fn drop(&mut self) {
            self.live.fetch_sub(1, Ordering::SeqCst);
        }
    }

    /// A download-only source that hands out the dictionary as a [`WatchedDict`] and notes how many
    /// dictionary buffers are live at each read of the doc-id map.
    struct DictWatchSource {
        blob: Bytes,
        /// The dictionary and doc-id map regions, set once the reader is open.
        regions: OnceLock<(Range<usize>, Range<usize>)>,
        live: Arc<AtomicUsize>,
        live_at_map_reads: Mutex<Vec<usize>>,
    }

    #[async_trait]
    impl LazyByteSource for DictWatchSource {
        fn size(&self) -> u64 {
            self.blob.len() as u64
        }

        async fn range(&self, start: u64, len: u64) -> Result<Bytes, LazyByteSourceError> {
            let range = start as usize..(start + len) as usize;
            let bytes = self.blob.slice(range.clone());
            let Some((dict, map)) = self.regions.get() else {
                return Ok(bytes);
            };
            if range.start < map.end && range.end > map.start {
                self.live_at_map_reads
                    .lock()
                    .expect("map reads")
                    .push(self.live.load(Ordering::SeqCst));
            }
            if range == *dict {
                self.live.fetch_add(1, Ordering::SeqCst);
                return Ok(Bytes::from_owner(WatchedDict {
                    bytes,
                    live: Arc::clone(&self.live),
                }));
            }
            Ok(bytes)
        }

        fn try_get_range_sync(&self, _start: u64, _len: u64) -> Option<Bytes> {
            None
        }
    }

    #[tokio::test]
    async fn token_match_or_unions_and_intersects_unranked() {
        // build_blob: doc0 "rust async runtime", doc1 "tokio is a rust
        // runtime", doc2 "java spring boot".
        let (blob, json) = build_blob();
        let r = FtsReader::open(blob, &json).expect("open FtsReader");

        // Single token → its posting list, ascending.
        assert_eq!(
            r.token_match("body", &["rust"], BoolMode::Or)
                .await
                .expect("single")
                .0,
            vec![0, 1]
        );
        // OR = union (rust ∪ java).
        assert_eq!(
            r.token_match("body", &["rust", "java"], BoolMode::Or)
                .await
                .expect("or")
                .0,
            vec![0, 1, 2]
        );
        // AND = intersection (rust ∩ runtime).
        assert_eq!(
            r.token_match("body", &["rust", "runtime"], BoolMode::And)
                .await
                .expect("and")
                .0,
            vec![0, 1]
        );
        // AND with an absent token → empty.
        assert!(
            r.token_match("body", &["rust", "zzz"], BoolMode::And)
                .await
                .expect("and absent")
                .0
                .is_empty()
        );
        // OR ignores an absent token.
        assert_eq!(
            r.token_match("body", &["java", "zzz"], BoolMode::Or)
                .await
                .expect("or absent")
                .0,
            vec![2]
        );
        // Empty token list → empty.
        assert!(
            r.token_match("body", &[], BoolMode::And)
                .await
                .expect("empty")
                .0
                .is_empty()
        );
        // An unknown column is an error, with tokens or without.
        for tokens in [&["rust"][..], &[]] {
            assert!(matches!(
                r.token_match("nope", tokens, BoolMode::Or).await,
                Err(FtsError::UnknownColumn(column)) if column == "nope"
            ));
        }
    }

    #[tokio::test]
    async fn token_match_releases_a_dictionary_it_does_not_keep_before_the_row_map_read() {
        // A reordered blob read from a download-only source, matched through a `QueryDict` that
        // keeps nothing (no budget, or a budget too small) and one with room.
        //  - without a kept dictionary, no dictionary buffer is live when the doc-id map is read;
        //  - with room, the `QueryDict` holds it there;
        //  - the rows are the same either way.
        // This test pins the downloaded dictionary going before the row-map read.
        let docs: Vec<String> = (0..DICT_LIFETIME_DOCS)
            .map(|row| format!("alpha r{row}"))
            .collect();
        let refs: Vec<&str> = docs.iter().map(String::as_str).collect();
        let order: Vec<u32> = (0..DICT_LIFETIME_DOCS).rev().collect();
        let (blob, json) = build_standard_blob_with(&refs, Some(&order));
        let probe = FtsReader::open(blob.clone(), &json).expect("open");
        let dict = probe.dict_range.clone();
        let refused =
            ConnectionMemoryBudget::with_limit(dict.len() as u64 * NO_ROOM_LIMIT_PER_DICTIONARY);
        let roomy = ConnectionMemoryBudget::with_room();
        let cases = [
            (QueryDict::default(), 0, "no budget"),
            (QueryDict::with_budget(&refused), 0, "no room"),
            (QueryDict::with_budget(&roomy), 1, "room"),
        ];
        for (query_dict, live_at_map_read, label) in cases {
            let source = Arc::new(DictWatchSource {
                blob: blob.clone(),
                regions: OnceLock::new(),
                live: Arc::new(AtomicUsize::new(0)),
                live_at_map_reads: Mutex::new(Vec::new()),
            });
            let src: Arc<dyn LazyByteSource> = source.clone();
            let r = FtsReader::open_lazy(src, &json, OpenOptions::for_object_store())
                .await
                .expect("open_lazy");
            let map = r.doc_map_region.clone().expect("the fixture is reordered");
            source
                .regions
                .set((r.dict_range.clone(), map))
                .expect("regions set once");
            let (rows, _) = r
                .token_match_prefetched("body", &["alpha"], BoolMode::Or, None, &query_dict)
                .await
                .expect("token_match");
            assert_eq!(
                rows,
                (0..DICT_LIFETIME_DOCS).collect::<Vec<_>>(),
                "{label}: every row matches"
            );
            let seen = source.live_at_map_reads.lock().expect("map reads").clone();
            assert!(!seen.is_empty(), "{label}: the match reads the doc-id map");
            assert!(
                seen.iter().all(|&live| live == live_at_map_read),
                "{label}: dictionary buffers live at the map read: {seen:?}"
            );
        }
    }

    #[tokio::test]
    async fn token_match_count_matches_token_match_len() {
        // The counting path (count_and_intersect for AND, or_count_unranked for OR)
        // must agree with token_match's materialized length on every
        // shape — single token, OR union, AND intersection, absent
        // tokens, and the empty list.
        let (blob, json) = build_blob();
        let r = FtsReader::open(blob, &json).expect("open FtsReader");
        let cases: &[(&[&str], BoolMode)] = &[
            (&["rust"], BoolMode::Or),
            (&["rust", "java"], BoolMode::Or),
            (&["rust", "runtime"], BoolMode::And),
            (&["rust", "zzz"], BoolMode::And),
            (&["java", "zzz"], BoolMode::Or),
            (&[], BoolMode::And),
        ];
        for (tokens, mode) in cases {
            let len = r
                .token_match("body", tokens, *mode)
                .await
                .expect("token_match")
                .0
                .len() as u64;
            let count = r
                .token_match_count("body", tokens, *mode)
                .await
                .expect("token_match_count")
                .0;
            assert_eq!(count, len, "count vs len for {tokens:?} {mode:?}");
        }
    }

    /// A union over many terms must equal the planted union exactly under
    /// every entry that walks it: the term-only match, its count, and the
    /// phrase-aware atom walk. Five shapes over one corpus of many doc-id
    /// windows cover each walk either side of its routing:
    ///
    /// * ~2000 single-doc terms plus two rarer shared ones, the shape an
    ///   `IN` list of ids produces: a sparse union, so the match and atom
    ///   walks take the heap, and so does the count, since the rescans of
    ///   every window outnumber its heap steps. The shared terms put
    ///   several cursors on one doc so the dedup is exercised.
    /// * ten mid-frequency terms: still sparse, so the match and atom walks
    ///   take the heap; the count keeps the windowed walk because its
    ///   postings outnumber the window rescans.
    /// * eight common terms in ~30% of the docs each: the average doc holds
    ///   more of them than the heap pays for, so the match and atom walks
    ///   keep the rescan, and the count takes its dense bitset.
    /// * exactly `OR_HEAP_MIN_TERMS` terms and one fewer, so the rescan
    ///   walks and the heap walks are checked against the same oracle.
    #[tokio::test]
    async fn many_term_unions_equal_the_planted_union() {
        /// Enough docs for dozens of doc-id windows, so the count's
        /// windowed walk pays a rescan per window rather than one in all.
        const N_DOCS: u32 = 200_000;
        /// Every this-many-th doc carries its own single-doc term.
        const OWN_EVERY: u32 = 100;
        /// Strides of the two shared terms, rarer than the own terms so the
        /// count's gate still sees a sparse union.
        const SHARED_EVERY: u32 = 997;
        const PAIR_EVERY: u32 = 1_009;
        /// Strides of the ten mid-frequency terms (a few hundred docs each).
        const MID_STRIDES: Range<u32> = 500..510;
        /// The common terms: `d{k}` sits on the docs whose `(i + k)` falls
        /// in the first `DENSE_ON` of every `DENSE_PERIOD`, ~30% each.
        const DENSE_TERMS: Range<u32> = 0..OR_HEAP_MIN_TERMS as u32;
        const DENSE_PERIOD: u32 = 10;
        const DENSE_ON: u32 = 3;
        let dense_has = |i: u32, k: u32| (i + k) % DENSE_PERIOD < DENSE_ON;
        let mut b = FtsBuilder::new();
        b.register_column("body".into(), false).expect("register");
        for i in 0..N_DOCS {
            let mut text = String::new();
            if i.is_multiple_of(OWN_EVERY) {
                text.push_str(&format!("u{i}"));
            }
            if i.is_multiple_of(SHARED_EVERY) {
                text.push_str(" shared");
            }
            if i.is_multiple_of(PAIR_EVERY) {
                text.push_str(" pair");
            }
            for k in MID_STRIDES {
                if i.is_multiple_of(k) {
                    text.push_str(&format!(" m{k}"));
                }
            }
            for k in DENSE_TERMS {
                if dense_has(i, k) {
                    text.push_str(&format!(" d{k}"));
                }
            }
            if text.is_empty() {
                text.push_str("filler");
            }
            b.add_doc(0, i, text.trim()).expect("add doc");
        }
        let blob = Bytes::from(b.finish().expect("finish"));
        let json = r#"[{"name":"body","tokenizer":"standard","k1":1.2,"b":0.75}]"#;
        let r = FtsReader::open(blob, json).expect("open");

        let mut owned: Vec<String> = (0..N_DOCS)
            .step_by(OWN_EVERY as usize)
            .map(|i| format!("u{i}"))
            .collect();
        owned.push("shared".into());
        owned.push("pair".into());
        owned.push("zzz_absent".into());
        let sparse: Vec<&str> = owned.iter().map(String::as_str).collect();
        let sparse_oracle: Vec<u32> = (0..N_DOCS)
            .filter(|i| {
                i.is_multiple_of(OWN_EVERY)
                    || i.is_multiple_of(SHARED_EVERY)
                    || i.is_multiple_of(PAIR_EVERY)
            })
            .collect();
        let mid_owned: Vec<String> = MID_STRIDES.map(|k| format!("m{k}")).collect();
        let mid: Vec<&str> = mid_owned.iter().map(String::as_str).collect();
        let mid_oracle: Vec<u32> = (0..N_DOCS)
            .filter(|i| MID_STRIDES.into_iter().any(|k| i.is_multiple_of(k)))
            .collect();
        let dense_owned: Vec<String> = DENSE_TERMS.map(|k| format!("d{k}")).collect();
        let dense: Vec<&str> = dense_owned.iter().map(String::as_str).collect();
        let dense_oracle: Vec<u32> = (0..N_DOCS)
            .filter(|&i| DENSE_TERMS.into_iter().any(|k| dense_has(i, k)))
            .collect();
        let own_oracle = |shape: &[&str]| -> Vec<u32> {
            (0..N_DOCS)
                .filter(|i| shape.contains(&format!("u{i}").as_str()))
                .collect()
        };
        let shapes: Vec<(&str, Vec<&str>, Vec<u32>)> = vec![
            ("many sparse and shared", sparse.clone(), sparse_oracle),
            ("ten mid-frequency", mid, mid_oracle),
            ("eight common", dense, dense_oracle),
            (
                "on the threshold",
                sparse[..OR_HEAP_MIN_TERMS].to_vec(),
                own_oracle(&sparse[..OR_HEAP_MIN_TERMS]),
            ),
            (
                "under the threshold",
                sparse[..OR_HEAP_MIN_TERMS - 1].to_vec(),
                own_oracle(&sparse[..OR_HEAP_MIN_TERMS - 1]),
            ),
        ];
        for (label, shape, oracle) in shapes {
            assert!(!oracle.is_empty(), "{label}: oracle must not be empty");
            let matched: Vec<u32> = r
                .token_match("body", &shape, BoolMode::Or)
                .await
                .expect("token_match")
                .0
                .into_iter()
                .map(|d| d.get())
                .collect();
            assert_eq!(matched, oracle, "token_match, {label}");
            let count = r
                .token_match_count("body", &shape, BoolMode::Or)
                .await
                .expect("token_match_count")
                .0;
            assert_eq!(count, oracle.len() as u64, "token_match_count, {label}");
            let atoms: Vec<u32> = r
                .atoms_match_ids("body", &shape, &[], BoolMode::Or)
                .await
                .expect("atoms_match_ids")
                .0
                .into_iter()
                .map(|d| d.get())
                .collect();
            assert_eq!(atoms, oracle, "atoms_match_ids, {label}");
        }
    }

    #[tokio::test]
    async fn or_count_spans_multiple_windows() {
        // The windowed disjunction count must equal the union's true
        // cardinality when the doc-id space spans several OR_WINDOW
        // windows — exercising cross-window accumulation, the per-window
        // popcount + clear, and dedup of docs that match multiple terms
        // within one window. The naive ascending merge (token_match
        // length) is the reference. Tied to OR_WINDOW so it keeps crossing
        // the boundary if the window size changes.
        const N_DOCS: u32 = OR_WINDOW * 2 + 500;
        let mut b = FtsBuilder::new();
        b.register_column("body".into(), false).expect("register");
        for i in 0..N_DOCS {
            let mut text = String::from("alpha "); // every doc
            if i.is_multiple_of(2) {
                text.push_str("beta ");
            }
            if i % 3 == 0 {
                text.push_str("gamma ");
            }
            if i % 5 == 0 {
                text.push_str("delta ");
            }
            b.add_doc(0, i, text.trim()).expect("add doc");
        }
        let blob = Bytes::from(b.finish().expect("finish"));
        let json = r#"[{"name":"body","tokenizer":"standard","k1":1.2,"b":0.75}]"#;
        let r = FtsReader::open(blob, json).expect("open");

        let shapes: &[&[&str]] = &[
            &["alpha"],                           // every doc
            &["beta", "gamma"],                   // overlap on docs % 6
            &["alpha", "beta", "gamma", "delta"], // all overlapping
            &["gamma", "zzz_absent"],             // one absent term
        ];
        for terms in shapes {
            let merge_len = r
                .token_match("body", terms, BoolMode::Or)
                .await
                .expect("token_match")
                .0
                .len() as u64;
            let count = r
                .token_match_count("body", terms, BoolMode::Or)
                .await
                .expect("token_match_count")
                .0;
            assert_eq!(
                count, merge_len,
                "windowed count vs merge len for {terms:?}"
            );
        }
        // `alpha` is in every doc, so its union count is exactly N_DOCS —
        // pins the absolute multi-window cardinality, not just agreement
        // with the merge.
        assert_eq!(
            r.token_match_count("body", &["alpha"], BoolMode::Or)
                .await
                .expect("count")
                .0,
            N_DOCS as u64
        );
    }

    #[tokio::test]
    async fn and_count_matches_merge_on_dense_bitset_corpus() {
        // A dense corpus stores common terms as bitset blocks. The
        // intersection count must agree with `token_match`'s flat-merge AND
        // length across both count intersection kernels: the bitset-AND
        // (word-parallel presence AND, when every term is dense enough to
        // trip the density gate) and the rarest-driven membership walk (when
        // a sparse term keeps the intersection below the gate). `token_match`
        // AND collects via the decode-based flat-merge, an independent
        // reference from either count kernel.
        const N_DOCS: u32 = OR_WINDOW * 2 + 500;
        const RARE_STRIDE: u32 = 371; // sparse ⇒ below the density gate
        let mut b = FtsBuilder::new();
        b.register_column("body".into(), false).expect("register");
        for i in 0..N_DOCS {
            let mut text = String::from("alpha "); // every doc → dense
            if i % 2 == 0 {
                text.push_str("beta ");
            }
            if i % 3 == 0 {
                text.push_str("gamma ");
            }
            if i % 5 == 0 {
                text.push_str("delta ");
            }
            if i.is_multiple_of(RARE_STRIDE) {
                text.push_str("rare ");
            }
            b.add_doc(0, i, text.trim()).expect("add doc");
        }
        let blob = Bytes::from(b.finish().expect("finish"));
        let json = r#"[{"name":"body","tokenizer":"standard","k1":1.2,"b":0.75}]"#;
        let r = FtsReader::open(blob, json).expect("open");

        let shapes: &[&[&str]] = &[
            &["alpha", "beta"],                   // dense ∩ dense → bitset-AND
            &["alpha", "beta", "gamma"],          // 3 dense → bitset-AND
            &["alpha", "beta", "gamma", "delta"], // 4 dense → bitset-AND
            &["beta", "gamma"],                   // dense ∩ dense, neither anchor
            &["alpha", "rare"],                   // dense ∩ sparse → membership
            &["gamma", "zzz_absent"],             // absent term ⇒ empty
        ];
        for terms in shapes {
            let merge_len = r
                .token_match("body", terms, BoolMode::And)
                .await
                .expect("token_match")
                .0
                .len() as u64;
            let count = r
                .token_match_count("body", terms, BoolMode::And)
                .await
                .expect("token_match_count")
                .0;
            assert_eq!(count, merge_len, "AND count vs merge len for {terms:?}");
        }
        // Absolute pin: `alpha` is in every doc, so `alpha ∩ beta` is exactly
        // the docs where `beta` is present (i % 2 == 0) = ⌈N_DOCS / 2⌉.
        assert_eq!(
            r.token_match_count("body", &["alpha", "beta"], BoolMode::And)
                .await
                .expect("count")
                .0,
            u64::from(N_DOCS.div_ceil(2))
        );
    }

    #[tokio::test]
    async fn count_kernels_handle_a_mixed_encoding_term() {
        // A term held by every early doc (a RUN block), then by most docs with
        // gaps (BITSET blocks), then sparsely (strided ⇒ PACKED blocks) has
        // all three block encodings in one posting list. The per-block encoding dispatch in the union
        // (`or_cursor_into_bitset`), the membership probe (`TermCursor::contains`
        // advancing across a bitset→packed boundary), and the doc-id decode must
        // each pick the right branch block by block. Uniform-stride corpora
        // never produce this, so drive it explicitly and cross-check every count
        // kernel against `token_match`'s independent flat-merge length.
        const RUN_END: u32 = BLOCK_LEN as u32; // the first block's docs all hold `mix` → RUN
        const DENSE_END: u32 = 4 * BLOCK_LEN as u32; // then all but every 11th → BITSET
        const SPARSE_STRIDE: u32 = 30; // docs after that every 30th → PACKED
        const N_DOCS: u32 = 4200;
        let mut b = FtsBuilder::new();
        b.register_column("body".into(), false).expect("register");
        for i in 0..N_DOCS {
            let mut text = String::from("common "); // every doc → dense partner
            if i % 2 == 0 {
                text.push_str("even "); // every other doc → dense, non-dominant
            }
            let mix = i < RUN_END
                || (i < DENSE_END && i % 11 != 5)
                || (i >= DENSE_END && (i - DENSE_END).is_multiple_of(SPARSE_STRIDE));
            if mix {
                text.push_str("mix ");
            }
            if i.is_multiple_of(37) {
                text.push_str("rareb "); // sparse ⇒ AND stays below the density gate
            }
            text.push_str(&format!("f{}", i % 50));
            b.add_doc(0, i, text.trim()).expect("add doc");
        }
        let blob = Bytes::from(b.finish().expect("finish"));
        let json = r#"[{"name":"body","tokenizer":"standard","k1":1.2,"b":0.75}]"#;
        let r = FtsReader::open(blob, json).expect("open");

        // Prove `mix` really has both encodings — else the test silently checks
        // nothing about the transition.
        let cursors = r
            .build_term_cursors(
                0,
                &["mix"],
                QueryIdf::ThisFile,
                CursorUse::Count,
                None,
                None,
            )
            .await
            .expect("build cursors");
        let mix = &cursors[0];
        let (mut saw_bitset, mut saw_packed, mut saw_run) = (false, false, false);
        for blk in mix.blocks.iter() {
            match posting::block_encoding(
                &mix.bytes.as_ref()[blk.block_byte_offset..blk.block_byte_end],
            ) {
                ENCODING_BITSET => saw_bitset = true,
                ENCODING_RUN => saw_run = true,
                ENCODING_PACKED | ENCODING_PATCHED => saw_packed = true,
                other => panic!("unexpected encoding byte {other}"),
            }
        }
        assert!(
            saw_bitset && saw_packed && saw_run,
            "`mix` must carry RUN, BITSET and PACKED blocks \
             (run={saw_run}, bitset={saw_bitset}, packed={saw_packed})"
        );

        // Every count kernel over the mixed term must agree with the flat-merge.
        // - `mix` alone: doc-id decode across mixed blocks.
        // - `mix ∪ even`: dense union, neither dominant ⇒ `or_count_bitset` →
        //   `or_cursor_into_bitset` takes both the word-copy and scatter branches.
        // - `mix ∩ common`: `common` dominates → membership walk probes `mix`
        //   (`contains`) across the bitset→packed boundary.
        // - `mix ∩ rareb`: rarest is sparse ⇒ membership drives by `rareb` and
        //   probes `mix`, again crossing the encoding boundary.
        let cases: &[(&[&str], BoolMode)] = &[
            (&["mix"], BoolMode::Or),
            (&["mix", "even"], BoolMode::Or),
            (&["mix", "common"], BoolMode::And),
            (&["mix", "rareb"], BoolMode::And),
            (&["mix", "even", "common"], BoolMode::And),
        ];
        for (tokens, mode) in cases {
            let merge_len = r
                .token_match("body", tokens, *mode)
                .await
                .expect("token_match")
                .0
                .len() as u64;
            let count = r
                .token_match_count("body", tokens, *mode)
                .await
                .expect("token_match_count")
                .0;
            assert_eq!(
                count, merge_len,
                "mixed-encoding count for {tokens:?} {mode:?}"
            );
        }
    }

    #[tokio::test]
    async fn intersection_count_edges_across_the_density_gate() {
        // Dispatch edges in `count_and_intersect`: the density-gate boundary
        // (bitset-AND just above, membership just below `min_df*DIVISOR >=
        // max_doc`), a single-cursor AND, and inline (df=1) cursors in both an
        // intersection (`contains` inline branch, true and false) and a dense
        // union (`or_cursor_into_bitset` inline branch). All cross-checked
        // against `token_match`'s independent flat-merge length.
        const N_DOCS: u32 = 4096; // max doc id 4095
        let mut b = FtsBuilder::new();
        b.register_column("body".into(), false).expect("register");
        for i in 0..N_DOCS {
            let mut text = String::from("common"); // every doc
            text.push_str(if i.is_multiple_of(2) { " even" } else { " odd" });
            // `gatehi` in 256 docs (df*16 = 4096 ≥ 4095 ⇒ bitset-AND);
            // `gatelo` in 255 docs (df*16 = 4080 < 4095 ⇒ membership).
            if i.is_multiple_of(16) {
                text.push_str(" gatehi");
            }
            if i.is_multiple_of(16) && i != 0 {
                text.push_str(" gatelo");
            }
            if i == 100 {
                text.push_str(" inlinea inlineb"); // two df=1 terms on one doc
            }
            if i == 200 {
                text.push_str(" inlinec"); // a df=1 term on a different doc
            }
            b.add_doc(0, i, text.trim()).expect("add doc");
        }
        let blob = Bytes::from(b.finish().expect("finish"));
        let json = r#"[{"name":"body","tokenizer":"standard","k1":1.2,"b":0.75}]"#;
        let r = FtsReader::open(blob, json).expect("open");

        // Pin the gate arithmetic: `gatehi` lands on/above the switch, `gatelo`
        // just below, so the two intersections below take different kernels.
        let max_doc = u64::from(N_DOCS - 1);
        let hi = r.term_df("body", "gatehi").await.expect("df").0;
        let lo = r.term_df("body", "gatelo").await.expect("df").0;
        assert!(
            hi.saturating_mul(OR_COUNT_BITSET_DENSITY_DIVISOR) >= max_doc,
            "gatehi df={hi} must sit on/above the density gate"
        );
        assert!(
            lo.saturating_mul(OR_COUNT_BITSET_DENSITY_DIVISOR) < max_doc,
            "gatelo df={lo} must sit below the density gate"
        );
        for token in ["inlinea", "inlineb", "inlinec"] {
            assert_eq!(
                r.term_df("body", token).await.expect("df").0,
                1,
                "{token} df"
            );
        }

        let and_cases: &[&[&str]] = &[
            &["common", "gatehi"],   // bitset-AND — just above the gate
            &["common", "gatelo"],   // membership — just below the gate
            &["common"],             // single-cursor AND
            &["inlinea", "inlineb"], // two df=1 on the same doc ⇒ contains inline true
            &["inlinea", "inlinec"], // df=1 on different docs ⇒ contains inline false
            &["inlinea", "common"],  // inline drives, bitset term probed
        ];
        for tokens in and_cases {
            let merge_len = r
                .token_match("body", tokens, BoolMode::And)
                .await
                .expect("token_match")
                .0
                .len() as u64;
            let count = r
                .token_match_count("body", tokens, BoolMode::And)
                .await
                .expect("token_match_count")
                .0;
            assert_eq!(count, merge_len, "AND edge count for {tokens:?}");
        }

        // Dense union containing an inline term ⇒ `or_count_bitset` →
        // the inline branch of `or_cursor_into_bitset`.
        let or_tokens: &[&str] = &["inlinea", "even", "odd"];
        let merge_len = r
            .token_match("body", or_tokens, BoolMode::Or)
            .await
            .expect("token_match")
            .0
            .len() as u64;
        let count = r
            .token_match_count("body", or_tokens, BoolMode::Or)
            .await
            .expect("token_match_count")
            .0;
        assert_eq!(count, merge_len, "OR-with-inline count");

        // Absolute pins on the inline intersections: same doc ⇒ 1, disjoint ⇒ 0.
        assert_eq!(
            r.token_match_count("body", &["inlinea", "inlineb"], BoolMode::And)
                .await
                .expect("count")
                .0,
            1
        );
        assert_eq!(
            r.token_match_count("body", &["inlinea", "inlinec"], BoolMode::And)
                .await
                .expect("count")
                .0,
            0
        );
    }

    #[tokio::test]
    async fn or_count_anchored_matches_merge_on_dominant_term() {
        // When one term's df dwarfs the rest, the OR count of three or more
        // terms takes the df-anchored path (`df(dominant) + |others \
        // dominant|`) instead of walking the dominant list, unless the terms
        // together are dense enough to fold into one bitset first. Both
        // corpora below must give the identical cardinality to the
        // independent naive ascending merge (`token_match` length).
        //
        // The dense corpus (`common` in nearly every doc) takes the bitset
        // fold. The sparse one (`common` in one doc in twenty, under the
        // fold's density) takes the anchored path, through both of its
        // window shapes: windows with a few rare docs probe the anchor per
        // doc, and the window holding the `burst` run folds it. Gaps where
        // `common` is absent but a rarer term is present exercise the "doc
        // not in the anchor" branch, not just `df(dominant)`.
        const RARE_STRIDE: u32 = 500;
        const RAREB_STRIDE: u32 = 800;
        const HOLE_STRIDE: u32 = 300; // dense corpus: docs missing `common`
        const SPARSE_COMMON_STRIDE: u32 = 20;
        const BURST_DOCS: u32 = 70; // past the anchored walk's fold cutoff
        let corpora: [(u32, bool); 2] = [(OR_WINDOW * 2 + 137, true), (OR_WINDOW * 8, false)];
        for (n_docs, dense) in corpora {
            let mut b = FtsBuilder::new();
            b.register_column("body".into(), false).expect("register");
            for i in 0..n_docs {
                let mut text = String::new();
                let common = match dense {
                    true => !i.is_multiple_of(HOLE_STRIDE),
                    false => i.is_multiple_of(SPARSE_COMMON_STRIDE),
                };
                if common {
                    text.push_str("common ");
                }
                if i.is_multiple_of(RARE_STRIDE) {
                    text.push_str("rare ");
                }
                if i.is_multiple_of(RAREB_STRIDE) {
                    text.push_str("rareb ");
                }
                if (OR_WINDOW + 1..OR_WINDOW + 1 + BURST_DOCS).contains(&i) {
                    text.push_str("burst ");
                }
                // Guarantee no empty doc.
                if text.is_empty() {
                    text.push_str("filler ");
                }
                b.add_doc(0, i, text.trim()).expect("add doc");
            }
            let blob = Bytes::from(b.finish().expect("finish"));
            let json = r#"[{"name":"body","tokenizer":"standard","k1":1.2,"b":0.75}]"#;
            let r = FtsReader::open(blob, json).expect("open");

            let shapes: &[&[&str]] = &[
                &["common", "rare"],
                &["common", "rare", "rareb"],
                &["common", "rare", "burst"],
                &["common", "rareb", "zzz_absent"],
                &["common", "filler"],
            ];
            for terms in shapes {
                let merge_len = r
                    .token_match("body", terms, BoolMode::Or)
                    .await
                    .expect("token_match")
                    .0
                    .len() as u64;
                let count = r
                    .token_match_count("body", terms, BoolMode::Or)
                    .await
                    .expect("token_match_count")
                    .0;
                assert_eq!(
                    count, merge_len,
                    "OR count vs merge len for {terms:?}, dense = {dense}"
                );
            }
        }
    }

    #[tokio::test]
    async fn term_df_reports_document_frequency() {
        let (blob, json) = build_mixed_df_blob();
        let r = FtsReader::open(blob, &json).expect("open");
        // common → df 3 (PFOR header read), rust → df 2 (PFOR),
        // uniqzero → df 1 (inline dictionary entry), absent → 0.
        assert_eq!(r.term_df("body", "common").await.expect("df").0, 3);
        assert_eq!(r.term_df("body", "rust").await.expect("df").0, 2);
        assert_eq!(r.term_df("body", "uniqzero").await.expect("df").0, 1);
        assert_eq!(r.term_df("body", "missing").await.expect("df").0, 0);
    }

    #[tokio::test]
    async fn term_df_unknown_column_errors() {
        let (blob, json) = build_blob();
        let r = FtsReader::open(blob, &json).expect("open");
        let err = r.term_df("nope", "rust").await.expect_err("error");
        assert!(matches!(err, FtsError::UnknownColumn(_)));
    }

    #[tokio::test]
    async fn term_dfs_matches_per_term_term_df() {
        let (blob, json) = build_mixed_df_blob();
        let r = FtsReader::open(blob, &json).expect("open");
        // Interleave the dictionary entry kinds — PFOR (df>1), absent, inline
        // (df=1), PFOR, absent — so a slot-mapping bug in the batched
        // path (which fetches only the PFOR headers, then scatters the
        // results back) would surface as a mismatch here.
        let tokens = ["rust", "missing", "uniqzero", "common", "absent2"];
        let batched = r.term_dfs("body", &tokens).await.expect("term_dfs").0;
        // Element-wise identical to resolving each token on its own.
        let mut per_term = Vec::with_capacity(tokens.len());
        for t in tokens {
            per_term.push(r.term_df("body", t).await.expect("term_df").0);
        }
        assert_eq!(
            batched, per_term,
            "batched term_dfs must equal per-term term_df"
        );
        // …and matches the planted ground truth (common=3, rust=2,
        // uniqzero=1 inline, absent tokens=0).
        assert_eq!(batched, vec![2, 0, 1, 3, 0], "planted document frequencies");
        // Empty input short-circuits to empty output (no dict open, no fetch).
        assert!(r.term_dfs("body", &[]).await.expect("empty").0.is_empty());
    }

    /// A column no row in this superfile filled is walked without
    /// computing an idf for it.
    ///
    /// Sparse columns miss whole superfiles — a compaction or a repair
    /// A `json_path` column whose documents in a file hold no bare word
    /// (`{}` in every row) has only zero-length documents, and keeps no
    /// per-document table; its path terms still have documents. The
    /// term-index walk gives each of them a head at the zero-length norm,
    /// for a term with postings and for an inline one alike.
    #[tokio::test]
    async fn term_heads_of_a_json_column_with_no_words() {
        const N_DOCS: u32 = 40;
        let mut b = FtsBuilder::new();
        b.register_column_with_tokenizer(
            "body".into(),
            false,
            Arc::new(crate::superfile::fts::json_path::JsonPathTokenizer::default()),
            bm25::Bm25Params::STANDARD,
        )
        .expect("register");
        // No document has a word: an empty key over an empty object in
        // every row but the last, and nested empty arrays in that one.
        for row in 0..N_DOCS {
            b.add_doc(0, row, r#"{"":{}}"#).expect("add");
        }
        b.add_doc(0, N_DOCS, "[[]]").expect("add");
        let blob = Bytes::from(b.finish().expect("finish"));
        let json = r#"[{"name":"body","tokenizer":"json_path","k1":1.2,"b":0.75}]"#;
        let r = FtsReader::open(blob, json).expect("open");
        let dict_bytes = r.dict_bytes_async().await.expect("dict");
        let facts = r
            .term_index_facts_after(&dict_bytes, "body", None, 64, 4)
            .await
            .expect("facts");
        assert!(
            r.columns[0].length_stats().n_scored_docs == 0,
            "no document has a word"
        );
        let params = r.column_params("body").expect("params");
        let avgdl = r.column_baked_avgdl("body").expect("avgdl");
        let zero = params.dl_norm_k1(bm25::dequantize_len(bm25::quantize_len(0)), avgdl);
        let mut kinds = (false, false);
        for (term, fact) in facts {
            let term = String::from_utf8_lossy(&term).into_owned();
            let fact = fact.unwrap_or_else(|| panic!("{term:?} has a fact"));
            match fact.entry {
                DictEntry::Inline { .. } => kinds.0 = true,
                DictEntry::Pfor { .. } => kinds.1 = true,
            }
            assert!(!fact.head.docs.is_empty(), "{term:?} has a head");
            for &(row, _, bucket) in &fact.head.docs {
                assert_eq!(bucket, bm25::quantize_len(0), "{term:?} row {row}");
            }
            let best = fact
                .head
                .docs
                .iter()
                .map(|&(_, tf, _)| bm25::tf_factor(tf, zero))
                .fold(0.0f32, f32::max);
            assert_eq!(fact.bound, best, "{term:?}: the bound is the best key");
        }
        assert_eq!(kinds, (true, true), "an inline term and one with postings");
    }

    /// The head the term-index walk reports for a term is the engine's own
    /// top-m for that term, with the first document left out as the tail:
    /// the same documents, scores and order the ranked search gives.
    #[tokio::test]
    async fn term_heads_match_the_single_term_ranking() {
        const N_DOCS: u32 = 3_000;
        const DEPTH: usize = 7;
        let mut b = FtsBuilder::new();
        b.register_column("body".into(), false).expect("register");
        for i in 0..N_DOCS {
            // A common term in every doc with a varying length, a mid term
            // in every third doc, a rare term in two, a hapax in one.
            let mut text = String::from("common");
            for _ in 0..(i % 11) {
                text.push_str(" filler");
            }
            if i % 3 == 0 {
                text.push_str(" mid");
            }
            if i == 70 || i == 1900 {
                text.push_str(" rare");
            }
            if i == 1234 {
                text.push_str(" hapax");
            }
            b.add_doc(0, i, &text).expect("add");
        }
        let blob = Bytes::from(b.finish().expect("finish"));
        let json = r#"[{"name":"body","tokenizer":"standard","k1":1.2,"b":0.75}]"#;
        let r = FtsReader::open(blob, json).expect("open");
        let dict_bytes = r.dict_bytes_async().await.expect("dict");
        let facts = r
            .term_index_facts_after(&dict_bytes, "body", None, 64, DEPTH)
            .await
            .expect("facts");
        assert_eq!(facts.len(), 5, "common, filler, hapax, mid, rare");
        for (term, fact) in facts {
            let term = std::str::from_utf8(&term).expect("utf8").to_owned();
            let fact = fact.expect("every term has a fact");
            // A common term keeps its proportional share past the depth asked.
            let depth = DEPTH.max(proportional_head_depth(fact.df) as usize);
            let ranked = r
                .search_with_floor("body", &[&term], depth + 1, BoolMode::Or, f32::NEG_INFINITY)
                .await
                .expect("ranked");
            // The head carries facts; scored with the file's own norms and
            // idf they are the ranking's scores, bit for bit.
            let norms = r.columns[0].dl_norm_k1();
            let idf = bm25::idf(u64::from(N_DOCS), fact.df);
            let got: Vec<(u32, f32)> = fact
                .head
                .docs
                .iter()
                .map(|&(row, tf, bucket)| {
                    assert_eq!(bucket, norms.buckets()[row as usize], "{term:?} row {row}");
                    (row, bm25::score_with_dl_norm_k1(idf, tf, norms.get(row)))
                })
                .collect();
            let want: Vec<(u32, f32)> = ranked
                .iter()
                .take(depth)
                .map(|(row, s)| (row.get(), *s))
                .collect();
            assert_eq!(got, want, "head of {term:?} is the top-{depth}");
            let df = fact.df as usize;
            assert_eq!(
                fact.head.tail == 0.0,
                df <= depth,
                "{term:?}: df {df} leaves a tail only past the depth"
            );
            // The tail is the key of the first document left out: its score
            // over the idf, which the ranking only knows as a product.
            let want_tail = match ranked.get(depth) {
                Some((_, s)) => *s,
                None => 0.0,
            };
            let tail_score = fact.head.tail * idf;
            assert!(
                (tail_score - want_tail).abs() <= want_tail.abs() * 1e-5,
                "tail of {term:?} is the first document left out: {tail_score} vs {want_tail}"
            );
            // The bound is the largest key of the term's documents: at
            // least every head document's, and the tail's.
            let head_max_key = fact
                .head
                .docs
                .iter()
                .map(|&(row, tf, _)| bm25::tf_factor(tf, norms.get(row)))
                .fold(0.0f32, f32::max);
            assert_eq!(
                fact.bound, head_max_key,
                "{term:?}: the bound is the best key"
            );
            assert!(
                fact.head.tail <= fact.bound,
                "{term:?}: the tail is under the bound"
            );
        }
    }

    /// that lands such a shard would otherwise ask for `df = 1` against
    /// `n_docs = 0`, which is not a ratio and trips the scorer's
    /// precondition.
    #[tokio::test]
    async fn a_column_with_no_scored_documents_walks_without_scoring() {
        const N_DOCS: u32 = 8;
        let mut b = FtsBuilder::new();
        b.register_column("filled".into(), false).expect("register");
        b.register_column("empty".into(), false).expect("register");
        for i in 0..N_DOCS {
            b.add_doc(0, i, &format!("common u{i}"))
                .expect("add filled");
            // Indexed for row alignment, but every cell is empty.
            b.add_doc(1, i, "").expect("add empty");
        }
        let blob = Bytes::from(b.finish().expect("finish"));
        let json = r#"[{"name":"filled","tokenizer":"standard","k1":1.2,"b":0.75},{"name":"empty","tokenizer":"standard","k1":1.2,"b":0.75}]"#;
        let r = FtsReader::open(blob, json).expect("open");
        let dict_bytes = r.dict_bytes_async().await.expect("dict");

        let walked = r
            .term_index_facts_after(&dict_bytes, "empty", None, 16, 0)
            .await
            .expect("walking an empty column must not panic");
        assert!(
            walked.is_empty(),
            "an empty column has no terms: {walked:?}"
        );

        // The filled column beside it still reports its terms.
        let filled = r
            .term_index_facts_after(&dict_bytes, "filled", None, 16, 0)
            .await
            .expect("walk");
        assert!(!filled.is_empty(), "the filled column still has terms");
    }

    /// The walk with values gives every term exactly the fact the lookup
    /// path gives it: inline (tf 1 and more), short and long terms, on a
    /// positional and a plain column, across chunk edges.
    #[tokio::test]
    async fn facts_from_the_walk_match_facts_from_lookups() {
        const N_DOCS: u32 = 600;
        const CHUNK: usize = 5;
        let mut b = FtsBuilder::new();
        b.register_column("pos".into(), true).expect("register");
        b.register_column("flat".into(), false).expect("register");
        for i in 0..N_DOCS {
            // `common` is long, `mid` short, `u{i}` inline with tf 1 and
            // `twice{i}` a df=1 term with tf 2. `u{i}` sits past position
            // 1, so its positional slot differs from its tf.
            let mut text = format!("common twice{i} twice{i} u{i}");
            if i.is_multiple_of(7) {
                text.push_str(" mid");
            }
            b.add_doc(0, i, &text).expect("add pos");
            b.add_doc(1, i, &text).expect("add flat");
        }
        let blob = Bytes::from(b.finish().expect("finish"));
        let json = r#"[{"name":"pos","tokenizer":"standard","k1":1.2,"b":0.75,"positions":true},{"name":"flat","tokenizer":"standard","k1":1.2,"b":0.75}]"#;
        let r = FtsReader::open(blob, json).expect("open");
        let dict_bytes = r.dict_bytes_async().await.expect("dict");
        for column in ["pos", "flat"] {
            let mut walked = Vec::new();
            let mut after: Option<Vec<u8>> = None;
            loop {
                let chunk = r
                    .term_index_facts_after(&dict_bytes, column, after.as_deref(), CHUNK, 0)
                    .await
                    .expect("walk");
                let done = chunk.len() < CHUNK;
                after = chunk.last().map(|(t, _)| t.clone());
                walked.extend(chunk);
                if done {
                    break;
                }
            }
            let all = r.iter_column_terms(column).expect("terms");
            let names: Vec<&str> = all
                .iter()
                .map(|t| std::str::from_utf8(t).expect("utf8"))
                .collect();
            assert_eq!(
                walked.iter().map(|(t, _)| t.clone()).collect::<Vec<_>>(),
                all,
                "{column}: the walk visits every term once, in order"
            );
            let looked_up = r.term_index_facts(column, &names).await.expect("lookups");
            for ((term, walk), lookup) in walked.iter().zip(looked_up) {
                let (walk, lookup) = (walk.clone().expect("walk fact"), lookup.expect("fact"));
                let name = String::from_utf8_lossy(term);
                assert_eq!(walk.df, lookup.df, "{column}/{name}: df");
                assert_eq!(
                    walk.bound.to_bits(),
                    lookup.bound.to_bits(),
                    "{column}/{name}: bound"
                );
                assert_eq!(walk.entry, lookup.entry, "{column}/{name}: entry");
            }
        }
    }

    /// An exact match's candidates are the documents holding every token
    /// at exactly the tokens' length, in any order; the verify pass that
    /// compares the value settles the order. Read with single buckets or
    /// from the norms in memory, they are the same. A column analyzed by
    /// an older chain, or one that records none, keeps every document
    /// holding the tokens.
    #[tokio::test]
    async fn exact_match_candidates_keep_only_documents_of_the_value_length() {
        let (blob, unrecorded) = build_standard_blob(&[
            "taylor swift",
            "taylor swift live",
            "swift taylor",
            "taylor",
            "Taylor Swift",
            "taylor swift taylor swift",
            "red blue",
        ]);
        let current = format!(
            r#"[{{"name":"body","tokenizer":"standard","k1":1.2,"b":0.75,"analysis_revision":{}}}]"#,
            chain_revision(Analyzer::Standard, Stopwords::None, Stemmer::None)
        );
        let open_lazy = |json: String| {
            let src: Arc<dyn LazyByteSource> = Arc::new(BytesLazyByteSource::new(blob.clone()));
            async move {
                FtsReader::open_lazy(src, &json, OpenOptions { verify_crc: false })
                    .await
                    .expect("open_lazy")
            }
        };
        let readers = [
            (
                "eager",
                FtsReader::open(blob.clone(), &current).expect("open"),
                vec![0, 2, 4],
            ),
            ("lazy", open_lazy(current.clone()).await, vec![0, 2, 4]),
            (
                "unrecorded",
                open_lazy(unrecorded).await,
                vec![0, 1, 2, 4, 5],
            ),
        ];
        for (name, r, expected) in &readers {
            let (rows, _) = r
                .exact_match_candidates("body", &["taylor", "swift"], None, &QueryDict::default())
                .await
                .expect("candidates");
            assert_eq!(rows, *expected, "{name}");
            let (rows, _) = r
                .exact_match_candidates("body", &["taylor", "absent"], None, &QueryDict::default())
                .await
                .expect("candidates");
            assert!(rows.is_empty(), "{name}: a token no document holds");
        }
        assert!(
            !readers[1].1.columns[0].norms_loaded(),
            "single buckets were read"
        );
    }

    /// A value longer than the longest stored length still finds the row
    /// equal to it: both lengths are capped before bucketing.
    #[tokio::test]
    async fn exact_match_candidates_find_a_value_past_the_stored_length_cap() {
        let len = DOC_LENGTH_STORED_MAX as usize + 1;
        let value = vec!["x"; len].join(" ");
        let (blob, _) = build_standard_blob(&[&value, "x"]);
        let json = format!(
            r#"[{{"name":"body","tokenizer":"standard","k1":1.2,"b":0.75,"analysis_revision":{}}}]"#,
            chain_revision(Analyzer::Standard, Stopwords::None, Stemmer::None)
        );
        let r = FtsReader::open(blob, &json).expect("open");
        let tokens = vec!["x"; len];
        let (rows, _) = r
            .exact_match_candidates("body", &tokens, None, &QueryDict::default())
            .await
            .expect("candidates");
        assert_eq!(rows, vec![0], "the one row equal to the value");
    }

    #[tokio::test]
    async fn a_term_s_blob_id_bitmap_holds_its_postings_dense_or_sparse() {
        // A blob of 3,000 documents, in row order and reordered, with a term in every document,
        // one in every other, one in every 300th (dense enough for the bitset at 1 in 256 only
        // just not), a handful, one, and none:
        // - each term's bitmap equals its listed postings, in blob ids;
        // - the dense and the listed paths both run.
        // This test pins that a term's bitmap is its postings, however it is built.
        let docs: Vec<String> = (0..3_000)
            .map(|n| {
                let mut words = vec!["all"];
                if n % 2 == 0 {
                    words.push("half");
                }
                if n % 300 == 0 {
                    words.push("sparse");
                }
                if [3, 700, 2_999].contains(&n) {
                    words.push("few");
                }
                if n == 1_234 {
                    words.push("one");
                }
                words.join(" ")
            })
            .collect();
        let refs: Vec<&str> = docs.iter().map(String::as_str).collect();
        let reversed: Vec<u32> = (0..3_000).rev().collect();
        for order in [None, Some(reversed.as_slice())] {
            let (blob, json) = build_standard_blob_with(&refs, order);
            let r = FtsReader::open(blob, &json).expect("open");
            for term in ["all", "half", "sparse", "few", "one", "absent"] {
                let dict = QueryDict::default();
                let (listed, _) = r
                    .token_match_prefetched_in_blob_ids("body", &[term], BoolMode::Or, None, &dict)
                    .await
                    .expect("listed");
                let listed: RoaringBitmap = listed.iter().map(|id| id.get()).collect();
                let (bitmap, _) = r
                    .term_blob_id_bitmap("body", term, None, &QueryDict::default(), None)
                    .await
                    .expect("bitmap");
                assert_eq!(bitmap, listed, "{term}, reordered: {}", order.is_some());
            }
        }
    }

    /// Documents a blob holds in the damaged-blob bitmap test, and the fewer its header claims.
    const DAMAGED_DOCS: u32 = 3_000;
    const DAMAGED_CLAIMED_DOCS: u32 = 1_000;

    #[tokio::test]
    async fn a_term_whose_postings_pass_the_blob_is_refused() {
        // A blob of DAMAGED_DOCS documents, each holding `all` and the last also `rare`, read as
        // though it held only DAMAGED_CLAIMED_DOCS, so both terms' postings name documents past
        // its end:
        // - `all`, dense enough for the bitset, is refused as malformed, not ORed into a bitset
        //   too short for it;
        // - `rare`, listed, is refused as malformed, not returned naming a row the file does not
        //   hold.
        // This test pins the check on each way the bitmap is built.
        let docs: Vec<&str> = (0..DAMAGED_DOCS)
            .map(|n| match n + 1 == DAMAGED_DOCS {
                true => "all rare",
                false => "all",
            })
            .collect();
        let (blob, json) = build_standard_blob_with(&docs, None);
        let mut r = FtsReader::open(blob, &json).expect("open");
        r.n_docs = DAMAGED_CLAIMED_DOCS;
        for term in ["all", "rare"] {
            let refused = r
                .term_blob_id_bitmap("body", term, None, &QueryDict::default(), None)
                .await;
            assert!(
                matches!(refused, Err(FtsError::Read(ReadError::Malformed(_)))),
                "{term}: {refused:?}"
            );
        }
    }
}
