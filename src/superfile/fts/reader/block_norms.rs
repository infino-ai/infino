// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! Norms, and postings, for one bare common term (norms alone for a few)
//! read only for the blocks whose documents can reach the floor, instead
//! of the column's whole length array and the term's whole posting list.
//!
//! A common term over a large superfile has far fewer postings than the
//! file has documents, and a ranked search scores only the blocks whose
//! bound reaches the k-th best: the rest of the array, and of the postings,
//! is read for nothing. The term's skip table bounds every block without
//! reading a length or a block, so the blocks that can reach a floor are
//! known from its header alone. A file with no floor yet takes one of its
//! own: the k-th best exact score among its highest-bound blocks, which are
//! documents of the table and so a lower bound on the table's k-th best.
//!
//! A query of a few bare terms, every one required or any one, reads its
//! norms the same way: the doc ids split at every block boundary of every
//! term are each bounded by the sum of the blocks over them, and each
//! match in a span that reaches the floor by its score at the shortest
//! length its frequencies allow.
//!
//! Its own `impl FtsReader` block, split from the reader `core`.

use std::ops::Range;

use bytes::Bytes;
use futures::future::try_join;
use memmap2::MmapMut;
use rayon::ThreadPool;

use super::{
    ColumnMeta,
    bounds::BoundDecoder,
    core::{
        CANDIDATE_BOUND_SLACK, CANDIDATE_MAX_RANGES, FEW_NORMS_GAP_BYTES, FtsReader, GlobalTermIdf,
        ScoringView, buckets_in, joined_reads_within, shortest_norm,
    },
    cursor::TermMeta,
    metadata::{ColumnNorms, StoredNorms, build_lut},
    probe::PROBE_WHOLE_TERM_MAX_BYTES,
    search::{FetchedTermMemo, FetchedTermSlot, decode_term_block, seed_blocks_for},
};
use crate::{
    runtime_bridge::run_on_pool_unless_blocking,
    superfile::{
        ReadError,
        error::FtsError,
        format::fts::COARSE_BLOCK_MAX_SPAN,
        fts::{
            bm25,
            posting::{BLOCK_LEN, SUB_BLOCK_LEN, block_lanes},
        },
    },
};

/// Each of the two bucket reads (the seed blocks', then the other blocks
/// that can reach the floor) spans at most this fraction of the column's
/// bucket array, as a divisor: past it, the whole array in one request costs
/// about as much.
const BLOCK_NORMS_MAX_SHARE: usize = 8;

/// Each of the two block reads of a term read in part spans at most this
/// fraction of its postings, as a divisor: past it, the whole list in one
/// request costs about as much.
const BLOCK_POSTINGS_MAX_SHARE: usize = 4;

/// Blocks of a term this many bytes apart, back to back ones, are read
/// together before any wider gap is: a block is a few hundred bytes, so a
/// page's gap would read most of a list whose chosen blocks are spread out.
/// A gap widens only to keep the requests few.
const BLOCK_POSTINGS_JOIN_GAP_BYTES: usize = 1;

/// Largest long term read whole rather than by block: one request for it
/// costs about what reading it by block saves. Small under test, so a
/// fixture's common term is read by block.
const BLOCK_POSTINGS_WHOLE_MAX_BYTES: usize = if cfg!(test) {
    4096
} else {
    PROBE_WHOLE_TERM_MAX_BYTES
};

/// Most terms a ranked query may have for its norms to be read by block:
/// each span of doc ids is bounded by one block of every term, and more
/// terms split the ids into more, shorter spans for less pruning.
pub(crate) const BLOCK_TERMS_MAX: usize = 4;

/// The work label of the CPU steps on the reader pool.
const BLOCK_NORMS_TASK: &str = "block norms";

/// What the reads of a term's header and coarse table are labelled.
const BLOCK_POSTINGS_HEAD: &str = "fts/postings term head by block";

/// What the reads of a term's chosen blocks are labelled.
const BLOCK_POSTINGS_BLOCKS: &str = "fts/postings term blocks by block";

/// What scoring a lone term by block takes from its column and the query.
struct BlockInputs<'a> {
    col: &'a ColumnMeta,
    /// Where the column's stored buckets sit.
    buckets: Range<usize>,
    stored: &'a StoredNorms,
    /// The term's table idf.
    idf_weight: f32,
    params: bm25::Bm25Params,
    avgdl: f32,
    /// The walk's bound scale, without the norms its own reading needs.
    bound_scale: f32,
}

impl BlockInputs<'_> {
    /// The walk's bound decoder for a term of `df` postings here: its idf
    /// against this file's own.
    fn decoder(&self, df: u64) -> BoundDecoder {
        let n_scored = self.stored.stats.n_scored_docs;
        let local_idf = bm25::idf(n_scored, df);
        BoundDecoder::with_bound_scale(self.bound_scale, self.idf_weight, local_idf)
    }

    /// Bytes a bucket read may span: a share of the array.
    fn max_bucket_bytes(&self) -> usize {
        self.buckets.len() / BLOCK_NORMS_MAX_SHARE
    }
}

/// One long-form term's blocks bounded at the query's scoring, and the
/// highest-bound ones chosen to seed a floor.
struct BlockPlan {
    /// Each block's upper bound, as the single-term walk decodes it.
    bounds: Vec<f32>,
    /// The seed blocks, ascending.
    seeds: Vec<usize>,
}

impl BlockPlan {
    /// Bound every block of the term `meta` describes in `head` (its header
    /// and skip table) with `decoder` and, when it has at least `want`
    /// documents, choose its highest-bound blocks until they hold `want`
    /// documents and number at least what the single-term walk seeds a top
    /// `k` with. Every block but the last holds at least a narrow block's
    /// documents, which is what each is counted as.
    fn new(meta: &TermMeta, head: &[u8], decoder: &BoundDecoder, k: usize, want: usize) -> Self {
        let bounds: Vec<f32> = (0..meta.num_blocks)
            .map(|i| decoder.bound(meta.skip_entry(head, i).1))
            .collect();
        let mut seeds = Vec::new();
        if meta.df >= want as u64 {
            let mut order: Vec<usize> = (0..meta.num_blocks).collect();
            order.sort_unstable_by(|&a, &b| bounds[b].total_cmp(&bounds[a]));
            let min_blocks = seed_blocks_for(k);
            let mut docs = 0usize;
            for i in order {
                if docs >= want && seeds.len() >= min_blocks {
                    break;
                }
                docs += match i + 1 < meta.num_blocks {
                    true => SUB_BLOCK_LEN,
                    false => 1,
                };
                seeds.push(i);
            }
            seeds.sort_unstable();
        }
        Self { bounds, seeds }
    }

    /// Every block other than the seeds whose bound reaches `floor`,
    /// ascending. A block whose bound is equal to it is kept: a document
    /// tied with the floor must still be scored at its own length.
    fn reaching(&self, floor: f32) -> Vec<usize> {
        (0..self.bounds.len())
            .filter(|&i| self.bounds[i] >= floor && self.seeds.binary_search(&i).is_err())
            .collect()
    }
}

/// The `(doc, tf)` of `blocks` (ascending) of the long-form term `meta`
/// describes in `postings`, ascending by doc.
fn decode_blocks(
    postings: &[u8],
    meta: &TermMeta,
    wide_blocks: bool,
    blocks: &[usize],
) -> Vec<(u32, u32)> {
    let (mut ids, mut tfs) = ([0u32; BLOCK_LEN], [0u32; BLOCK_LEN]);
    let mut out = Vec::with_capacity(blocks.len() * BLOCK_LEN);
    for &i in blocks {
        let range = meta.block_range_in_term(postings, i, None);
        let n = decode_term_block(meta, postings, i, range, wide_blocks, &mut ids, &mut tfs);
        out.extend(ids[..n].iter().copied().zip(tfs[..n].iter().copied()));
    }
    out
}

/// The `want`-th best score of `docs` (`(doc, tf)`) at `buckets`, their
/// buckets in the same order, scored as the walk scores them: the same idf,
/// the same decode table over the same buckets, the same arithmetic.
/// `None` when there are fewer, which only a malformed term has.
fn kth_score(
    docs: &[(u32, u32)],
    buckets: &[(u32, u8)],
    inputs: &BlockInputs<'_>,
    want: usize,
) -> Option<f32> {
    let lut = build_lut(inputs.avgdl, inputs.params);
    let scores: Vec<f32> = docs
        .iter()
        .zip(buckets)
        .map(|(&(_, tf), &(_, bucket))| {
            bm25::score_with_dl_norm_k1(inputs.idf_weight, tf, lut[usize::from(bucket)])
        })
        .collect();
    kth_best(scores, want)
}

/// The `want`-th best of `scores`; `None` when there are fewer.
fn kth_best(mut scores: Vec<f32>, want: usize) -> Option<f32> {
    if want == 0 || scores.len() < want {
        return None;
    }
    let (_, &mut kth, _) = scores.select_nth_unstable_by(want - 1, |a, b| b.total_cmp(a));
    Some(kth)
}

/// How the terms of a query scored by block combine.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TermsJoin {
    /// A match holds every term: an AND of required terms.
    All,
    /// A match holds any term: an OR of optional ones.
    Any,
}

/// One long-form term of a query of several scored by block: its whole
/// postings, its weight and its blocks bounded at the query's scoring.
struct HeldTerm {
    bytes: Bytes,
    meta: TermMeta,
    /// The term's table idf, which its scores are weighted with.
    weight: f32,
    /// Each block's upper bound, as the walk decodes it.
    bounds: Vec<f32>,
    /// The doc id each block's documents start at, the first's at zero,
    /// and one past the last block's last document: block `i` holds
    /// documents of `edges[i]..edges[i + 1]` only.
    edges: Vec<u32>,
}

impl HeldTerm {
    /// The term `meta` describes in `bytes`, bounded with `decoder`.
    fn new(bytes: Bytes, meta: TermMeta, weight: f32, decoder: &BoundDecoder) -> Self {
        let mut bounds = Vec::with_capacity(meta.num_blocks);
        let mut edges = Vec::with_capacity(meta.num_blocks + 1);
        edges.push(0);
        for i in 0..meta.num_blocks {
            let (last, slot) = meta.skip_entry(&bytes, i);
            bounds.push(decoder.bound(slot));
            edges.push(last.saturating_add(1));
        }
        Self {
            bytes,
            meta,
            weight,
            bounds,
            edges,
        }
    }
}

/// A run of doc ids no block boundary of any term falls inside, so each
/// term has at most one block over it, and the sum of those blocks' bounds
/// bounds the score of every document in it.
struct Span {
    docs: Range<u32>,
    /// The block of each term over the span, in the query's term order.
    blocks: [Option<usize>; BLOCK_TERMS_MAX],
    /// The sum of those blocks' bounds.
    bound: f32,
}

/// A document of a span that is a match, and its frequency in each term,
/// zero where it is absent.
type SpanMatch = (u32, [u32; BLOCK_TERMS_MAX]);

/// The spans of `terms` (at most [`BLOCK_TERMS_MAX`]) that can hold a
/// match under `join`, ascending: the doc ids split at every block
/// boundary of every term. Under [`TermsJoin::All`] a span some term has no
/// block over holds no match and is left out.
fn spans(terms: &[HeldTerm], join: TermsJoin) -> Vec<Span> {
    let mut cuts: Vec<u32> = terms.iter().flat_map(|t| t.edges.iter().copied()).collect();
    cuts.sort_unstable();
    cuts.dedup();
    let mut at = [0usize; BLOCK_TERMS_MAX];
    let mut out = Vec::with_capacity(cuts.len());
    for pair in cuts.windows(2) {
        let docs = pair[0]..pair[1];
        let mut blocks = [None; BLOCK_TERMS_MAX];
        let mut bound = 0.0f32;
        for (t, term) in terms.iter().enumerate() {
            while at[t] < term.bounds.len() && term.edges[at[t] + 1] <= docs.start {
                at[t] += 1;
            }
            if at[t] < term.bounds.len() {
                blocks[t] = Some(at[t]);
                bound += term.bounds[at[t]];
            }
        }
        let held = blocks.iter().filter(|b| b.is_some()).count();
        let can_match = match join {
            TermsJoin::All => held == terms.len(),
            TermsJoin::Any => held > 0,
        };
        if can_match {
            out.push(Span {
                docs,
                blocks,
                bound,
            });
        }
    }
    out
}

/// The matches under `join` among the documents of `span` of `terms`,
/// ascending by doc, decoded from the blocks over it.
fn span_matches(
    terms: &[HeldTerm],
    span: &Span,
    join: TermsJoin,
    wide_blocks: bool,
) -> Vec<SpanMatch> {
    let mut postings: Vec<(u32, usize, u32)> = Vec::new();
    for (t, term) in terms.iter().enumerate() {
        let Some(i) = span.blocks[t] else {
            continue;
        };
        let docs = decode_blocks(&term.bytes, &term.meta, wide_blocks, &[i]);
        postings.extend(
            docs.into_iter()
                .filter(|(doc, _)| span.docs.contains(doc))
                .map(|(doc, tf)| (doc, t, tf)),
        );
    }
    postings.sort_unstable();
    let mut out: Vec<SpanMatch> = Vec::new();
    let mut held: Vec<usize> = Vec::new();
    for (doc, t, tf) in postings {
        match out.last_mut() {
            Some((last, tfs)) if *last == doc => {
                tfs[t] = tf;
                *held.last_mut().expect("one count per match") += 1;
            }
            _ => {
                let mut tfs = [0; BLOCK_TERMS_MAX];
                tfs[t] = tf;
                out.push((doc, tfs));
                held.push(1);
            }
        }
    }
    match join {
        TermsJoin::All => out
            .into_iter()
            .zip(held)
            .filter(|&(_, held)| held == terms.len())
            .map(|(m, _)| m)
            .collect(),
        TermsJoin::Any => out,
    }
}

/// The spans of a query of several terms and the matches of its highest
/// bound ones, chosen to seed a floor.
struct SpanPlan {
    spans: Vec<Span>,
    /// Whether each span is a seed.
    seeded: Vec<bool>,
    /// The seeds' matches, ascending by doc.
    seeds: Vec<SpanMatch>,
}

impl SpanPlan {
    /// The spans of `terms` under `join` and, when they hold at least
    /// `want` matches, the highest-bound ones until they hold `want` and
    /// number at least what the single-term walk seeds a top `k` with.
    fn new(terms: &[HeldTerm], join: TermsJoin, wide_blocks: bool, k: usize, want: usize) -> Self {
        let spans = spans(terms, join);
        let mut order: Vec<usize> = (0..spans.len()).collect();
        order.sort_unstable_by(|&a, &b| spans[b].bound.total_cmp(&spans[a].bound));
        let min_spans = seed_blocks_for(k);
        let mut seeded = vec![false; spans.len()];
        let mut seeds = Vec::new();
        for (taken, i) in order.into_iter().enumerate() {
            if seeds.len() >= want && taken >= min_spans {
                break;
            }
            seeds.extend(span_matches(terms, &spans[i], join, wide_blocks));
            seeded[i] = true;
        }
        if seeds.len() < want {
            seeded.fill(false);
            seeds.clear();
        }
        seeds.sort_unstable_by_key(|&(doc, _)| doc);
        Self {
            spans,
            seeded,
            seeds,
        }
    }

    /// The matches of every span other than the seeds whose bound reaches
    /// `floor`, and whose own score, bounded at the shortest length its
    /// frequencies allow (norms from `lut`), reaches it too, ascending by
    /// doc. Each bound is widened by [`CANDIDATE_BOUND_SLACK`]: the kernel
    /// adds a document's terms in its own order, which may round a step
    /// above either sum. A bound equal to the floor is kept, as a document
    /// tied with it must be scored at its own length.
    fn reaching(
        &self,
        terms: &[HeldTerm],
        join: TermsJoin,
        wide_blocks: bool,
        lut: &[f32; 256],
        floor: f32,
    ) -> Vec<u32> {
        let reaches = |bound: f32| bound * CANDIDATE_BOUND_SLACK >= floor;
        self.spans
            .iter()
            .zip(&self.seeded)
            .filter(|&(span, &seeded)| !seeded && reaches(span.bound))
            .flat_map(|(span, _)| span_matches(terms, span, join, wide_blocks))
            .filter(|(_, tfs)| {
                let norm = shortest_norm(&tfs[..terms.len()], lut);
                reaches(match_score(tfs, terms, norm))
            })
            .map(|(doc, _)| doc)
            .collect()
    }
}

/// The exact score of each of `matches` at `buckets`, their buckets in the
/// same order, over `terms` weighted as the kernel weights them.
fn match_scores(
    matches: &[SpanMatch],
    buckets: &[(u32, u8)],
    terms: &[HeldTerm],
    inputs: &BlockInputs<'_>,
) -> Vec<f32> {
    let lut = build_lut(inputs.avgdl, inputs.params);
    matches
        .iter()
        .zip(buckets)
        .map(|((_, tfs), &(_, bucket))| match_score(tfs, terms, lut[usize::from(bucket)]))
        .collect()
}

/// The score of a match of frequencies `tfs` in `terms` at length norm
/// `norm`, each term weighted as the kernel weights it.
fn match_score(tfs: &[u32; BLOCK_TERMS_MAX], terms: &[HeldTerm], norm: f32) -> f32 {
    terms
        .iter()
        .zip(tfs)
        .filter(|&(_, &tf)| tf > 0)
        .map(|(term, &tf)| bm25::score_with_dl_norm_k1(term.weight, tf, norm))
        .sum()
}

/// A long-form term being read in part: a buffer as long as the term,
/// zero where nothing was read yet, holding its header, skip table and
/// coarse table, and the blocks read so far.
struct PartialTerm {
    bytes: MmapMut,
    meta: TermMeta,
    /// Each block's term-relative start, and the end of the last.
    offsets: Vec<usize>,
    /// Where the term starts in the blob.
    base: usize,
    /// Bytes read from storage.
    read: u64,
}

impl PartialTerm {
    /// The blob reads of `blocks` (ascending) joined, at most a share of
    /// the term; `None` past that or [`CANDIDATE_MAX_RANGES`] reads.
    fn block_reads(&self, blocks: &[usize]) -> Option<Vec<Range<usize>>> {
        let reads: Vec<Range<usize>> = blocks
            .iter()
            .map(|&i| self.base + self.offsets[i]..self.base + self.offsets[i + 1])
            .collect();
        joined_reads_within(
            &reads,
            BLOCK_POSTINGS_JOIN_GAP_BYTES,
            CANDIDATE_MAX_RANGES,
            self.bytes.len() / BLOCK_POSTINGS_MAX_SHARE,
        )
    }

    /// The reads of the bucket array at `buckets` spanning the doc ids each
    /// of `blocks` (ascending) covers, from the one after the previous
    /// block's last to its own last, joined; `None` past `max_bytes` or
    /// [`CANDIDATE_MAX_RANGES`] reads, or when a block reaches past the
    /// array.
    fn bucket_reads(
        &self,
        blocks: &[usize],
        buckets: &Range<usize>,
        max_bytes: usize,
    ) -> Option<Vec<Range<usize>>> {
        let mut reads = Vec::with_capacity(blocks.len());
        for &i in blocks {
            let first = self
                .meta
                .prev_last_doc_id(&self.bytes, i)
                .map_or(0, |prev| prev as usize + 1);
            let last = self.meta.skip_entry(&self.bytes, i).0 as usize;
            let (start, end) = (buckets.start + first, buckets.start + last + 1);
            if start >= end || end > buckets.end {
                return None;
            }
            reads.push(start..end);
        }
        joined_reads_within(&reads, FEW_NORMS_GAP_BYTES, CANDIDATE_MAX_RANGES, max_bytes)
    }

    /// Copy `fetched`, the bytes of the blob reads `reads` of this term,
    /// into place.
    fn fill(&mut self, reads: &[Range<usize>], fetched: &[Bytes]) {
        for (read, bytes) in reads.iter().zip(fetched) {
            let at = read.start - self.base;
            self.bytes[at..at + bytes.len()].copy_from_slice(bytes);
            self.read += bytes.len() as u64;
        }
    }
}

impl FtsReader {
    /// What scoring the one bare `term` of `column` by block needs, when
    /// it can: the norms not yet in memory, a column whose buckets can be
    /// read one by one, the term's table idf and a bound scale known
    /// without the norms.
    fn block_inputs<'a>(
        &'a self,
        column: &str,
        term: &str,
        idf: &GlobalTermIdf,
        scoring: &ScoringView<'_>,
    ) -> Result<Option<BlockInputs<'a>>, FtsError> {
        let column_id = self.resolve_column_id(column)?;
        let col = &self.columns[column_id as usize];
        if col.norms_loaded() {
            return Ok(None);
        }
        let (Some(buckets), Some(stored)) = (col.bucket_bytes(), col.stored_norms.as_deref())
        else {
            return Ok(None);
        };
        let Some(&idf_weight) = idf.get(term) else {
            return Ok(None);
        };
        let (params, avgdl) = scoring.target(col);
        let Some(bound_scale) = col.unread_bound_scale(params, avgdl) else {
            return Ok(None);
        };
        Ok(Some(BlockInputs {
            col,
            buckets,
            stored,
            idf_weight,
            params,
            avgdl,
            bound_scale,
        }))
    }

    /// Whether the bare `terms` of `column` (`k` hits) may be scored by
    /// block (see [`Self::block_norms`] for one, [`Self::terms_block_norms`]
    /// for several) as far as can be told before their postings are read:
    /// the column and the query allow it for every term, there are at most
    /// [`BLOCK_TERMS_MAX`], and a query of at most `matches` matches here
    /// (as an index records the terms, when known) under the `k + deleted`
    /// hits the file must rank has a finite `floor` to prune by. Where this
    /// is false, block norms would step aside once the postings are in, and
    /// the whole array may as well be read beside them.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn may_score_by_block(
        &self,
        column: &str,
        terms: &[&str],
        idf: &GlobalTermIdf,
        scoring: &ScoringView<'_>,
        k: usize,
        deleted: u64,
        matches: Option<u64>,
        floor: f32,
    ) -> bool {
        let Some(want) = wanted(k, deleted) else {
            return false;
        };
        let too_few = matches.is_some_and(|m| m < want as u64 && !floor.is_finite());
        !too_few
            && !terms.is_empty()
            && terms.len() <= BLOCK_TERMS_MAX
            && terms
                .iter()
                .all(|term| matches!(self.block_inputs(column, term, idf, scoring), Ok(Some(_))))
    }

    /// Norms for one query of the one bare `term` in `column` (`k` hits)
    /// built from the length buckets of the documents that can reach the
    /// floor alone; every other document reads the longest bucket.
    ///
    /// The term's blocks are bounded at the query's scoring from its
    /// skip table, `prefetched` holding its postings. With at least
    /// `k + deleted` postings here, the highest-bound blocks are read and
    /// scored exactly as the walk scores them, and their `k + deleted`-th
    /// best score is a floor: those are documents of the table, of which
    /// at most `deleted` (the file's deleted rows) are gone, so the table's
    /// k-th best is no lower. The floor is the larger of that and `floor`
    /// (the fan-out's, which no answer falls below). Every block whose bound
    /// reaches it has its documents' buckets read. A document of any other
    /// block scores below the floor at its own length and lower still at the
    /// longest, so it is in no answer either way.
    ///
    /// `None` when the norms are already in memory, the column cannot be
    /// read by bucket, the term has no table idf, is not a long-form term in
    /// `prefetched`, there is no floor to prune by, or a read would take too
    /// many requests or too large a share of the array: the caller then
    /// scores with the column's own norms. Reads stay on the calling
    /// runtime; bounding and decoding run on `pool` (rayon's global pool
    /// when `None`) behind a oneshot.
    #[allow(clippy::too_many_arguments)]
    pub(crate) async fn block_norms(
        &self,
        column: &str,
        term: &str,
        idf: &GlobalTermIdf,
        scoring: &ScoringView<'_>,
        k: usize,
        deleted: u64,
        floor: f32,
        prefetched: &FetchedTermMemo,
        pool: Option<&ThreadPool>,
    ) -> Result<Option<ColumnNorms>, FtsError> {
        let Some(inputs) = self.block_inputs(column, term, idf, scoring)? else {
            return Ok(None);
        };
        let Some(Some(FetchedTermSlot::Pfor {
            bytes,
            short: false,
            ..
        })) = prefetched.lookup(term)
        else {
            return Ok(None);
        };
        let Some(want) = wanted(k, deleted) else {
            return Ok(None);
        };
        let col = inputs.col;
        let (positions, wide_blocks) = (col.positions, self.wide_blocks());
        let meta = TermMeta::parse(&bytes, 0, positions)?;
        let decoder = inputs.decoder(meta.df);
        let (plan, seed_docs, bytes) =
            run_on_pool_unless_blocking(pool, BLOCK_NORMS_TASK, move || {
                let plan = BlockPlan::new(&meta, &bytes, &decoder, k, want);
                let docs = decode_blocks(&bytes, &meta, wide_blocks, &plan.seeds);
                (plan, docs, bytes)
            })
            .await
            .map_err(|_| FtsError::TaskDropped(BLOCK_NORMS_TASK))?;

        let mut floor = floor;
        let mut seed_pairs = Vec::new();
        if !plan.seeds.is_empty() {
            let docs: Vec<u32> = seed_docs.iter().map(|&(doc, _)| doc).collect();
            let Some(pairs) = self
                .read_buckets_within(
                    col,
                    inputs.buckets.clone(),
                    &docs,
                    CANDIDATE_MAX_RANGES,
                    inputs.max_bucket_bytes(),
                )
                .await?
            else {
                return Ok(None);
            };
            let Some(kth) = kth_score(&seed_docs, &pairs, &inputs, want) else {
                return Ok(None);
            };
            floor = floor.max(kth);
            seed_pairs = pairs;
        }
        if !floor.is_finite() {
            return Ok(None);
        }
        let rest = run_on_pool_unless_blocking(pool, BLOCK_NORMS_TASK, move || {
            let blocks = plan.reaching(floor);
            decode_blocks(&bytes, &meta, wide_blocks, &blocks)
                .into_iter()
                .map(|(doc, _)| doc)
                .collect::<Vec<u32>>()
        })
        .await
        .map_err(|_| FtsError::TaskDropped(BLOCK_NORMS_TASK))?;
        let Some(rest_pairs) = self
            .read_buckets_within(
                col,
                inputs.buckets.clone(),
                &rest,
                CANDIDATE_MAX_RANGES,
                inputs.max_bucket_bytes(),
            )
            .await?
        else {
            return Ok(None);
        };
        Ok(self.longest_but(col, inputs.stored, seed_pairs.into_iter().chain(rest_pairs)))
    }

    /// [`Self::block_norms`] for a query of several distinct bare `terms`
    /// of `column` (`k` hits), every one required or any one, as `join`
    /// says, with nothing negated and no phrase.
    ///
    /// The doc ids are split at every block boundary of every term, so
    /// each span lies under at most one block of each term, and the sum of
    /// those blocks' bounds bounds every document of the span: a document's
    /// score is the sum of its terms' scores, each under its block's bound.
    /// Under [`TermsJoin::All`] a span some term has no block over holds no
    /// match. With at least `k + deleted` matches here, the matches of the
    /// highest-bound spans are scored exactly as the kernel scores them,
    /// and their `k + deleted`-th best score is a floor, as for one term;
    /// the floor is the larger of that and `floor`. Every other span whose
    /// bound reaches it has the buckets read of its matches whose score at
    /// the shortest length their frequencies allow reaches it too. Any
    /// other document scores below the floor at its own length and lower
    /// still at the longest, so it is in no answer either way.
    ///
    /// `None` wherever [`Self::block_norms`] would be for any term, for one
    /// term, a repeated one or more than [`BLOCK_TERMS_MAX`], for a term
    /// short-form or unread in `prefetched`, and for a required term absent
    /// here: the caller then scores with the column's own norms. The
    /// postings are read whole, as the kernel's cursors read them.
    #[allow(clippy::too_many_arguments)]
    pub(crate) async fn terms_block_norms(
        &self,
        column: &str,
        terms: &[&str],
        join: TermsJoin,
        idf: &GlobalTermIdf,
        scoring: &ScoringView<'_>,
        k: usize,
        deleted: u64,
        floor: f32,
        prefetched: &FetchedTermMemo,
        pool: Option<&ThreadPool>,
    ) -> Result<Option<ColumnNorms>, FtsError> {
        let repeated = (1..terms.len()).any(|i| terms[..i].contains(&terms[i]));
        if terms.len() < 2 || terms.len() > BLOCK_TERMS_MAX || repeated {
            return Ok(None);
        }
        let Some(want) = wanted(k, deleted) else {
            return Ok(None);
        };
        let mut held = Vec::with_capacity(terms.len());
        let mut column_inputs = None;
        for &term in terms {
            let Some(inputs) = self.block_inputs(column, term, idf, scoring)? else {
                return Ok(None);
            };
            match prefetched.lookup(term) {
                Some(Some(FetchedTermSlot::Pfor {
                    bytes,
                    short: false,
                    ..
                })) => {
                    let meta = TermMeta::parse(&bytes, 0, inputs.col.positions)?;
                    let decoder = inputs.decoder(meta.df);
                    held.push((bytes, meta, inputs.idf_weight, decoder));
                }
                Some(None) if join == TermsJoin::Any => {}
                _ => return Ok(None),
            }
            column_inputs = Some(inputs);
        }
        let Some(inputs) = column_inputs.filter(|_| !held.is_empty()) else {
            return Ok(None);
        };
        let col = inputs.col;
        let wide_blocks = self.wide_blocks();
        let (plan, held) = run_on_pool_unless_blocking(pool, BLOCK_NORMS_TASK, move || {
            let held: Vec<HeldTerm> = held
                .into_iter()
                .map(|(bytes, meta, weight, decoder)| HeldTerm::new(bytes, meta, weight, &decoder))
                .collect();
            let plan = SpanPlan::new(&held, join, wide_blocks, k, want);
            (plan, held)
        })
        .await
        .map_err(|_| FtsError::TaskDropped(BLOCK_NORMS_TASK))?;

        let mut floor = floor;
        let mut seed_pairs = Vec::new();
        if !plan.seeds.is_empty() {
            let docs: Vec<u32> = plan.seeds.iter().map(|&(doc, _)| doc).collect();
            let Some(pairs) = self
                .read_buckets_within(
                    col,
                    inputs.buckets.clone(),
                    &docs,
                    CANDIDATE_MAX_RANGES,
                    inputs.max_bucket_bytes(),
                )
                .await?
            else {
                return Ok(None);
            };
            let scores = match_scores(&plan.seeds, &pairs, &held, &inputs);
            let Some(kth) = kth_best(scores, want) else {
                return Ok(None);
            };
            floor = floor.max(kth);
            seed_pairs = pairs;
        }
        if !floor.is_finite() {
            return Ok(None);
        }
        let lut = build_lut(inputs.avgdl, inputs.params);
        let rest = run_on_pool_unless_blocking(pool, BLOCK_NORMS_TASK, move || {
            plan.reaching(&held, join, wide_blocks, &lut, floor)
        })
        .await
        .map_err(|_| FtsError::TaskDropped(BLOCK_NORMS_TASK))?;
        let Some(rest_pairs) = self
            .read_buckets_within(
                col,
                inputs.buckets.clone(),
                &rest,
                CANDIDATE_MAX_RANGES,
                inputs.max_bucket_bytes(),
            )
            .await?
        else {
            return Ok(None);
        };
        Ok(self.longest_but(col, inputs.stored, seed_pairs.into_iter().chain(rest_pairs)))
    }

    /// The one bare `term` of `column` (`k` hits) read only for the blocks
    /// that can reach the floor, postings and norms both: a
    /// [`FetchedTermSlot::Blocks`] for the single-term walk and the norms
    /// [`Self::block_norms`] would build. The term is the long-form one of
    /// `df` postings whose `postings_length` bytes sit at `metadata_offset`
    /// of the postings region, as a table-level term index records them.
    ///
    /// Three rounds of reads. The header, skip table and coarse table,
    /// which bound every block. The seed blocks (see [`Self::block_norms`])
    /// with the buckets of the documents they span, which give the floor.
    /// Then every other block whose bound reaches it, with the buckets of
    /// its documents. No other block is read: its documents score below the
    /// floor and are in no answer. The slot says so, and the walk takes the
    /// floor as its own and decodes nothing under it.
    ///
    /// `None` wherever [`Self::block_norms`] would be, for a term small
    /// enough to read whole in one request, and where the header is not what
    /// `df` and the term's length promise or a block read would take too
    /// many requests or too large a share of the term: the caller then reads
    /// the term whole. Reads stay on the calling runtime; bounding and
    /// decoding run on `pool` (rayon's global pool when `None`) behind a
    /// oneshot.
    #[allow(clippy::too_many_arguments)]
    pub(crate) async fn block_postings(
        &self,
        column: &str,
        term: &str,
        metadata_offset: u64,
        postings_length: usize,
        df: u64,
        idf: &GlobalTermIdf,
        scoring: &ScoringView<'_>,
        k: usize,
        deleted: u64,
        floor: f32,
        pool: Option<&ThreadPool>,
    ) -> Result<Option<(FetchedTermSlot, ColumnNorms)>, FtsError> {
        let Some(inputs) = self.block_inputs(column, term, idf, scoring)? else {
            return Ok(None);
        };
        let Some(want) = wanted(k, deleted) else {
            return Ok(None);
        };
        if postings_length <= BLOCK_POSTINGS_WHOLE_MAX_BYTES
            || (df < want as u64 && !floor.is_finite())
        {
            return Ok(None);
        }
        let Some(partial) = self
            .read_term_head(metadata_offset, postings_length, df, inputs.col.positions)
            .await?
        else {
            return Ok(None);
        };
        let decoder = inputs.decoder(df);
        let (plan, mut partial) = run_on_pool_unless_blocking(pool, BLOCK_NORMS_TASK, move || {
            let plan = BlockPlan::new(&partial.meta, &partial.bytes, &decoder, k, want);
            (plan, partial)
        })
        .await
        .map_err(|_| FtsError::TaskDropped(BLOCK_NORMS_TASK))?;

        let mut floor = floor;
        let mut pairs = Vec::new();
        if !plan.seeds.is_empty() {
            let Some((read, docs, seed_pairs)) = self
                .read_blocks(partial, plan.seeds.clone(), &inputs, pool)
                .await?
            else {
                return Ok(None);
            };
            partial = read;
            let Some(kth) = kth_score(&docs, &seed_pairs, &inputs, want) else {
                return Ok(None);
            };
            floor = floor.max(kth);
            pairs = seed_pairs;
        }
        if !floor.is_finite() {
            return Ok(None);
        }
        let rest = plan.reaching(floor);
        if !rest.is_empty() {
            let Some((read, _, rest_pairs)) =
                self.read_blocks(partial, rest, &inputs, pool).await?
            else {
                return Ok(None);
            };
            partial = read;
            pairs.extend(rest_pairs);
        }
        let Some(norms) = self.longest_but(inputs.col, inputs.stored, pairs) else {
            return Ok(None);
        };
        let Ok(bytes) = partial.bytes.make_read_only() else {
            return Ok(None);
        };
        // Every block whose bound reaches the floor was read: those above
        // the float just under it.
        let slot = FetchedTermSlot::Blocks {
            bytes: Bytes::from_owner(bytes),
            df,
            metadata_offset,
            reach: floor.next_down(),
            read: partial.read,
        };
        Ok(Some((slot, norms)))
    }

    /// The header, skip table and coarse table of the long-form term of
    /// `df` postings whose `postings_length` bytes sit at `metadata_offset`
    /// of the postings region, read in one round into a buffer as long as
    /// the term. The skip table is read for the blocks `df` postings fill
    /// at this file's widest block, which a term too long to read whole is
    /// written in, and the coarse table for as many. `None` when the header
    /// disagrees with `df` or names more blocks than were read, or the
    /// coarse table places a block other than the skip table does.
    async fn read_term_head(
        &self,
        metadata_offset: u64,
        postings_length: usize,
        df: u64,
        positional: bool,
    ) -> Result<Option<PartialTerm>, FtsError> {
        let offset = metadata_offset as usize;
        if offset
            .checked_add(postings_length)
            .is_none_or(|end| end > self.postings_range.len())
        {
            return Err(FtsError::Read(ReadError::Malformed(
                "term range past the postings region".into(),
            )));
        }
        let base = self.postings_range.start + offset;
        let lanes = block_lanes(self.wide_blocks());
        let blocks = usize::try_from(df).map_or(usize::MAX, |df| df.div_ceil(lanes));
        let head_len = TermMeta::head_len(blocks, positional).min(postings_length);
        let tail_len = TermMeta::coarse_len(blocks).min(postings_length);
        let end = base + postings_length;
        let reads = [base..base + head_len, end - tail_len..end];
        let fetched = self.fetch_kept(&reads, BLOCK_POSTINGS_HEAD, false).await?;
        let Ok(mut bytes) = MmapMut::map_anon(postings_length) else {
            return Ok(None);
        };
        bytes[..head_len].copy_from_slice(&fetched[0]);
        bytes[postings_length - tail_len..].copy_from_slice(&fetched[1]);
        let Ok(meta) = TermMeta::parse(&bytes, 0, positional) else {
            return Ok(None);
        };
        let coarse_len = TermMeta::coarse_len(meta.num_blocks);
        if meta.df != df
            || TermMeta::head_len(meta.num_blocks, positional) > head_len
            || meta.coarse_start + coarse_len != postings_length
            || coarse_len > tail_len
        {
            return Ok(None);
        }
        let offsets = meta.block_offsets(&bytes, positional);
        if offsets[meta.num_blocks] > meta.coarse_start {
            return Ok(None);
        }
        // The walk finds a block from its span's recorded start: each must
        // be where the skip table puts it, or the walk would read bytes this
        // read never placed.
        let agree = (0..meta.num_blocks)
            .step_by(COARSE_BLOCK_MAX_SPAN)
            .all(|i| meta.block_range_in_term(&bytes, i, None).start == offsets[i]);
        if !agree {
            return Ok(None);
        }
        Ok(Some(PartialTerm {
            bytes,
            meta,
            offsets,
            base,
            read: (head_len + tail_len) as u64,
        }))
    }

    /// Read `blocks` (ascending) of `partial` into it, and in the same round
    /// the buckets of the doc ids they span; their `(doc, tf)` decoded, and
    /// each one's bucket. `None` when either read is past its share.
    async fn read_blocks(
        &self,
        mut partial: PartialTerm,
        blocks: Vec<usize>,
        inputs: &BlockInputs<'_>,
        pool: Option<&ThreadPool>,
    ) -> Result<Option<BlockRead>, FtsError> {
        let (Some(post_reads), Some(bucket_reads)) = (
            partial.block_reads(&blocks),
            partial.bucket_reads(&blocks, &inputs.buckets, inputs.max_bucket_bytes()),
        ) else {
            return Ok(None);
        };
        let (posted, spans) = try_join(
            self.fetch_kept(&post_reads, BLOCK_POSTINGS_BLOCKS, false),
            self.fetch_bucket_ranges(&bucket_reads),
        )
        .await?;
        partial.fill(&post_reads, &posted);
        let wide_blocks = self.wide_blocks();
        let (docs, partial) = run_on_pool_unless_blocking(pool, BLOCK_NORMS_TASK, move || {
            let docs = decode_blocks(&partial.bytes, &partial.meta, wide_blocks, &blocks);
            (docs, partial)
        })
        .await
        .map_err(|_| FtsError::TaskDropped(BLOCK_NORMS_TASK))?;
        let ids: Vec<u32> = docs.iter().map(|&(doc, _)| doc).collect();
        let pairs = buckets_in(&inputs.buckets, &ids, &bucket_reads, &spans)?;
        Ok(Some((partial, docs, pairs)))
    }
}

/// What [`FtsReader::read_blocks`] returns: the term with the blocks in
/// place, their `(doc, tf)` and each document's bucket.
type BlockRead = (PartialTerm, Vec<(u32, u32)>, Vec<(u32, u8)>);

/// The hits a file must rank to keep `k` live ones past `deleted` deleted
/// rows; `None` when that is no hit or does not fit.
fn wanted(k: usize, deleted: u64) -> Option<usize> {
    let deleted = usize::try_from(deleted).ok()?;
    (k > 0).then(|| k.saturating_add(deleted))
}

#[cfg(test)]
mod tests {
    use std::{
        ops::Range,
        sync::{
            Arc, OnceLock,
            atomic::{AtomicU64, Ordering},
        },
    };

    use async_trait::async_trait;
    use roaring::RoaringBitmap;

    use super::{
        super::{
            core::{CandidateNorms, ClauseLists, QueryIdf},
            metadata::OpenOptions,
            test_util::{AsyncOnlySource, xorshift},
        },
        *,
    };
    use crate::superfile::{
        LazyByteSource, LazyByteSourceError,
        fts::builder::FtsBuilder,
        id_space::{Admitted, FtsDocId},
    };

    /// Documents in [`block_corpus`].
    const BLOCK_CORPUS_DOCS: u32 = 400_000;
    /// One document in this many holds a cluster of strong matches: short,
    /// with the common term repeated.
    const STRONG_EVERY: u32 = 5_000;
    /// Documents at the start of each cluster.
    const STRONG_RUN: u32 = 400;
    /// The table idf the common term is weighted with.
    const COMMON_IDF: f32 = 0.7;
    /// The odd documents below this hold the term `mid`: a few blocks, the
    /// strong ones (in the first cluster) in the first.
    const MID_DOCS: u32 = 6000;
    /// The rank of `mid`'s score taken as the floor given.
    const MID_FLOOR_RANK: usize = 50;
    /// The table idf `mid` is weighted with.
    const MID_IDF: f32 = 4.0;
    /// The hit counts ranked: one, a few, many.
    const KS: [usize; 3] = [1, 10, 100];
    /// Every this many-th match of the first cluster (the lowest ids of a
    /// tie), and every this many-th document overall, is deleted in the
    /// deletes pass.
    const DELETE_EVERY_STRONG: u32 = 3;
    const DELETE_EVERY: u32 = 10_007;
    /// What scoring by block may read of the bucket array, as a divisor of
    /// its length: far less than the whole.
    const READ_AT_MOST_SHARE: u64 = 4;
    /// One document in about this many outside the clusters holds the term
    /// `often`, at random: a long list of varied gaps, as a common word's
    /// is. Every document of every other cluster holds it.
    const OFTEN_EVERY: u64 = 2;
    /// `often` repeats in one cluster in this many: its clusters lie far
    /// enough apart that their buckets are read apart.
    const OFTEN_CLUSTER_STRIDE: u32 = 2;
    /// Outside the clusters `often` repeats up to this many times, so its
    /// blocks carry frequencies as a common word's do.
    const OFTEN_MAX_TF: u64 = 4;
    /// The table idf `often` is weighted with.
    const OFTEN_IDF: f32 = 1.1;
    /// What reading `often` by block may read of its postings, as a
    /// divisor of their length: far less than the whole.
    const POSTINGS_READ_AT_MOST_SHARE: u64 = 4;
    /// The queries of several terms scored by block: two common terms, and
    /// those with the rarer `mid`, which few documents hold all of.
    const TERM_QUERIES: [&[&str]; 2] = [&["common", "often"], &["common", "often", "mid"]];

    /// A positionless `body` corpus in which `common` is in every
    /// document, at tf 1 in a long document except in clusters of short
    /// documents where it repeats (ties among them included), `often` is
    /// in every document of every other cluster, repeated, and half of the
    /// rest, and
    /// `mid` is in the odd documents of the first few thousand.
    fn block_corpus() -> (Bytes, &'static str) {
        const FILLER: [&str; 4] = ["red", "green", "blue", "gray"];
        let mut next = xorshift(0x5eed_b10c);
        let mut b = FtsBuilder::new();
        b.register_column("body".into(), false).expect("register");
        for doc in 0..BLOCK_CORPUS_DOCS {
            let mut words: Vec<&str> = Vec::new();
            match doc % STRONG_EVERY < STRONG_RUN {
                true => words.extend(vec!["common"; 2 + (next() % 3) as usize]),
                false => words.push("common"),
            }
            let filler = match doc % STRONG_EVERY < STRONG_RUN {
                true => next() % 3,
                false => 20 + next() % 20,
            };
            words.extend((0..filler).map(|_| FILLER[(next() % 4) as usize]));
            if doc % 2 == 1 && doc < MID_DOCS {
                words.push("mid");
            }
            match doc % (STRONG_EVERY * OFTEN_CLUSTER_STRIDE) < STRONG_RUN {
                true => words.extend(vec!["often"; 1 + (next() % 3) as usize]),
                false if next().is_multiple_of(OFTEN_EVERY) => {
                    words.extend(vec!["often"; 1 + (next() % OFTEN_MAX_TF) as usize])
                }
                false => {}
            }
            b.add_doc(0, doc, &words.join(" ")).expect("add doc");
        }
        (
            Bytes::from(b.finish().expect("finish")),
            r#"[{"name":"body","tokenizer":"standard","k1":1.2,"b":0.75,"positions":false}]"#,
        )
    }

    /// [`AsyncOnlySource`] counting the bytes it serves from `watched` (the
    /// bucket array) and from `postings_watched` (one term's postings).
    struct MeteredSource {
        inner: AsyncOnlySource,
        watched: OnceLock<Range<u64>>,
        bytes: AtomicU64,
        postings_watched: OnceLock<Range<u64>>,
        postings_bytes: AtomicU64,
    }

    /// Bytes of `start..start + len` within `watched`, when set.
    fn overlap(watched: &OnceLock<Range<u64>>, start: u64, len: u64) -> u64 {
        watched.get().map_or(0, |watched| {
            (start + len)
                .min(watched.end)
                .saturating_sub(start.max(watched.start))
        })
    }

    #[async_trait]
    impl LazyByteSource for MeteredSource {
        fn size(&self) -> u64 {
            self.inner.size()
        }

        async fn range(&self, start: u64, len: u64) -> Result<Bytes, LazyByteSourceError> {
            self.bytes
                .fetch_add(overlap(&self.watched, start, len), Ordering::Relaxed);
            self.postings_bytes.fetch_add(
                overlap(&self.postings_watched, start, len),
                Ordering::Relaxed,
            );
            self.inner.range(start, len).await
        }

        fn try_get_range_sync(&self, _start: u64, _len: u64) -> Option<Bytes> {
            None
        }
    }

    /// A lazy reader over `blob` reading single buckets, metering what it
    /// reads of the bucket array.
    async fn metered_reader(blob: &Bytes, json: &str) -> (FtsReader, Arc<MeteredSource>) {
        metered_reader_checking(blob, json, false).await
    }

    /// [`metered_reader`] verifying CRCs when `verify_crc`.
    async fn metered_reader_checking(
        blob: &Bytes,
        json: &str,
        verify_crc: bool,
    ) -> (FtsReader, Arc<MeteredSource>) {
        let src = Arc::new(MeteredSource {
            inner: AsyncOnlySource(blob.clone()),
            watched: OnceLock::new(),
            bytes: AtomicU64::new(0),
            postings_watched: OnceLock::new(),
            postings_bytes: AtomicU64::new(0),
        });
        let dyn_src: Arc<dyn LazyByteSource> = src.clone();
        let r = FtsReader::open_lazy(dyn_src, json, OpenOptions { verify_crc })
            .await
            .expect("open_lazy");
        if verify_crc {
            return (r, src);
        }
        let buckets = r.columns[0].bucket_bytes().expect("stored buckets");
        src.watched
            .set(buckets.start as u64..buckets.end as u64)
            .expect("set once");
        (r, src)
    }

    /// The top `k` of the lone `term` on `r` at `floor` among `allow`.
    async fn ranked(
        r: &FtsReader,
        term: &str,
        idf: &GlobalTermIdf,
        k: usize,
        floor: f32,
        allow: Option<&RoaringBitmap>,
    ) -> Vec<(FtsDocId, f32)> {
        ranked_from(r, term, idf, k, floor, allow, None).await
    }

    /// [`ranked`] with the term's postings from `prefetched`.
    async fn ranked_from(
        r: &FtsReader,
        term: &str,
        idf: &GlobalTermIdf,
        k: usize,
        floor: f32,
        allow: Option<&RoaringBitmap>,
        prefetched: Option<&FetchedTermMemo>,
    ) -> Vec<(FtsDocId, f32)> {
        ranked_terms(r, &[term], TermsJoin::Any, idf, k, floor, allow, prefetched).await
    }

    /// The top `k` of `terms` joined by `join` on `r` at `floor` among
    /// `allow`, their postings from `prefetched` where given.
    #[allow(clippy::too_many_arguments)]
    async fn ranked_terms(
        r: &FtsReader,
        terms: &[&str],
        join: TermsJoin,
        idf: &GlobalTermIdf,
        k: usize,
        floor: f32,
        allow: Option<&RoaringBitmap>,
        prefetched: Option<&FetchedTermMemo>,
    ) -> Vec<(FtsDocId, f32)> {
        let (musts, shoulds): (&[&str], &[&str]) = match join {
            TermsJoin::All => (terms, &[]),
            TermsJoin::Any => (&[], terms),
        };
        let lists = ClauseLists {
            musts,
            shoulds,
            idf: QueryIdf::Table(idf),
            allow: allow.map(|set| Admitted::BlobIds(Arc::new(set.clone()))),
            prefetched,
            ..ClauseLists::default()
        };
        let prep = r
            .prepare_clauses("body", lists, k, floor)
            .await
            .expect("prepare");
        r.run_prepared_in_blob_ids(prep).expect("run")
    }

    /// The table idfs of [`block_corpus`]'s terms.
    fn corpus_idf() -> GlobalTermIdf {
        [
            ("common", COMMON_IDF),
            ("mid", MID_IDF),
            ("often", OFTEN_IDF),
        ]
        .into_iter()
        .map(|(t, w)| (t.to_string(), w))
        .collect()
    }

    /// A view scoring as each column declares.
    fn no_view() -> ScoringView<'static> {
        ScoringView {
            norms: None,
            params: None,
            avgdl: None,
        }
    }

    /// The deletes pass's deleted documents, and the live rest.
    fn corpus_deletes() -> (RoaringBitmap, RoaringBitmap) {
        let deleted: RoaringBitmap = (0..BLOCK_CORPUS_DOCS)
            .filter(|doc| {
                doc % DELETE_EVERY == 0 || (*doc < STRONG_RUN && doc % DELETE_EVERY_STRONG == 0)
            })
            .collect();
        let mut live = RoaringBitmap::new();
        live.insert_range(0..BLOCK_CORPUS_DOCS);
        live -= &deleted;
        (deleted, live)
    }

    /// The long-form `term`'s offset and length in `r`'s postings region,
    /// and its document count.
    async fn term_location(r: &FtsReader, term: &str) -> (u64, usize, u64) {
        let memo = r.fetch_scored_terms("body", &[term]).await.expect("memo");
        let Some(Some(FetchedTermSlot::Pfor {
            bytes,
            df,
            short: false,
            metadata_offset,
        })) = memo.lookup(term)
        else {
            panic!("{term} is a long-form term");
        };
        (metadata_offset, bytes.len(), df)
    }

    /// Meter what `src`, `r`'s source, serves of the postings at `offset`
    /// of `r`'s postings region, `len` bytes.
    fn watch_postings(r: &FtsReader, src: &MeteredSource, offset: u64, len: usize) {
        let start = (r.postings_range.start as u64) + offset;
        src.postings_watched
            .set(start..start + len as u64)
            .expect("set once");
    }

    /// `r` scoring with `norms` in `body`.
    fn with_norms(r: &FtsReader, norms: &ColumnNorms) -> FtsReader {
        r.with_scoring(&ScoringView {
            norms: Some(CandidateNorms {
                column: "body",
                norms,
            }),
            ..no_view()
        })
        .expect("a view over the block norms")
    }

    /// Scores of a lone common term through block norms, with no floor
    /// given or a floor given, with and without deleted rows, equal the
    /// whole length array's for every `k` — the hits, their scores and
    /// which of a tie are kept — while reading a small part of the bucket
    /// array and never the array itself. A `k` past the term's documents
    /// with no floor reads nothing and steps aside.
    #[tokio::test]
    async fn block_norms_rank_as_the_whole_length_array_does() {
        let (blob, json) = block_corpus();
        let eager = FtsReader::open(blob.clone(), json).expect("open");
        let idf = corpus_idf();
        let no_view = no_view();
        let (deleted, live) = corpus_deletes();
        for (deletes, allow) in [(0, None), (deleted.len(), Some(&live))] {
            for k in KS {
                let whole = ranked(&eager, "common", &idf, k, f32::NEG_INFINITY, allow).await;
                assert_eq!(whole.len(), k, "the corpus fills the top {k}");
                // No floor yet, as at the start of a fan-out, and one another
                // superfile has published below the k-th best.
                for given in [f32::NEG_INFINITY, whole[k - 1].1 * 0.5] {
                    let (lazy, src) = metered_reader(&blob, json).await;
                    let memo = lazy
                        .fetch_scored_terms("body", &["common"])
                        .await
                        .expect("memo");
                    let norms = lazy
                        .block_norms(
                            "body", "common", &idf, &no_view, k, deletes, given, &memo, None,
                        )
                        .await
                        .expect("block norms")
                        .unwrap_or_else(|| panic!("k {k}, deletes {deletes}: built by block"));
                    let view = with_norms(&lazy, &norms);
                    assert_eq!(
                        ranked(&view, "common", &idf, k, given, allow).await,
                        whole,
                        "k {k}, deletes {deletes}, floor {given}"
                    );
                    assert!(!lazy.columns[0].norms_loaded(), "the array was never read");
                    let array = lazy.columns[0].bucket_bytes().expect("buckets").len() as u64;
                    let read = src.bytes.load(Ordering::Relaxed);
                    assert!(
                        read * READ_AT_MOST_SHARE < array,
                        "k {k}, deletes {deletes}: read {read} of {array} bucket bytes"
                    );
                }
            }
        }

        // `mid` has fewer documents than this `k`: with no floor there is
        // nothing to prune by, and with one the blocks that reach it serve.
        let k = (MID_DOCS / 2 + 1) as usize;
        let (lazy, src) = metered_reader(&blob, json).await;
        let memo = lazy
            .fetch_scored_terms("body", &["mid"])
            .await
            .expect("memo");
        let none = lazy
            .block_norms(
                "body",
                "mid",
                &idf,
                &no_view,
                k,
                0,
                f32::NEG_INFINITY,
                &memo,
                None,
            )
            .await
            .expect("block norms");
        assert!(none.is_none(), "no floor and too few documents to take one");
        assert_eq!(src.bytes.load(Ordering::Relaxed), 0, "nothing read");
        let all = ranked(&eager, "mid", &idf, k, f32::NEG_INFINITY, None).await;
        let floor = all[MID_FLOOR_RANK].1;
        let whole = ranked(&eager, "mid", &idf, k, floor, None).await;
        let norms = lazy
            .block_norms("body", "mid", &idf, &no_view, k, 0, floor, &memo, None)
            .await
            .expect("block norms")
            .expect("a floor to prune by");
        let view = with_norms(&lazy, &norms);
        assert_eq!(ranked(&view, "mid", &idf, k, floor, None).await, whole);
    }

    /// Scores of several common terms through block norms, every one
    /// required or any one, two and three of them, with no floor given or
    /// a floor given, with and without deleted rows, equal the whole length
    /// array's for every `k` — the hits, their scores and which of a tie are
    /// kept — while reading a small part of the bucket array and never the
    /// array itself. Past the matches of the terms only a floor gives
    /// anything to prune by: with none, nothing is read and they step aside,
    /// as one term or a repeated one does.
    #[tokio::test]
    async fn terms_block_norms_rank_as_the_whole_length_array_does() {
        let (blob, json) = block_corpus();
        let eager = FtsReader::open(blob.clone(), json).expect("open");
        let idf = corpus_idf();
        let (deleted, live) = corpus_deletes();
        let unbounded = f32::NEG_INFINITY;
        for terms in TERM_QUERIES {
            for join in [TermsJoin::All, TermsJoin::Any] {
                // Only every term of the rarer query is few enough to rank them all.
                let past = match (join, terms.contains(&"mid")) {
                    (TermsJoin::All, true) => {
                        let all = MID_DOCS as usize;
                        let matches =
                            ranked_terms(&eager, terms, join, &idf, all, unbounded, None, None);
                        Some(matches.await.len() + 1)
                    }
                    _ => None,
                };
                for (deletes, allow) in [(0, None), (deleted.len(), Some(&live))] {
                    for k in KS.into_iter().chain(past) {
                        let all =
                            ranked_terms(&eager, terms, join, &idf, k, unbounded, allow, None)
                                .await;
                        let floors = match Some(k) == past {
                            true => vec![all[MID_FLOOR_RANK].1],
                            false => {
                                assert_eq!(all.len(), k, "{terms:?} {join:?} fill the top {k}");
                                vec![unbounded, all[k - 1].1 * 0.5]
                            }
                        };
                        for given in floors {
                            let at = format!(
                                "{terms:?} {join:?}, k {k}, deletes {deletes}, floor {given}"
                            );
                            let whole =
                                ranked_terms(&eager, terms, join, &idf, k, given, allow, None)
                                    .await;
                            let (lazy, src) = metered_reader(&blob, json).await;
                            let memo = lazy.fetch_scored_terms("body", terms).await.expect("memo");
                            let norms = lazy
                                .terms_block_norms(
                                    "body",
                                    terms,
                                    join,
                                    &idf,
                                    &no_view(),
                                    k,
                                    deletes,
                                    given,
                                    &memo,
                                    None,
                                )
                                .await
                                .expect("block norms")
                                .unwrap_or_else(|| panic!("{at}: built by block"));
                            let view = with_norms(&lazy, &norms);
                            let by_block =
                                ranked_terms(&view, terms, join, &idf, k, given, allow, None);
                            assert_eq!(by_block.await, whole, "{at}");
                            assert!(
                                !lazy.columns[0].norms_loaded(),
                                "{at}: the array was never read"
                            );
                            let array =
                                lazy.columns[0].bucket_bytes().expect("buckets").len() as u64;
                            let read = src.bytes.load(Ordering::Relaxed);
                            assert!(
                                read * READ_AT_MOST_SHARE < array,
                                "{at}: read {read} of {array} bucket bytes"
                            );
                        }
                    }
                }
                let Some(k) = past else {
                    continue;
                };
                let (lazy, src) = metered_reader(&blob, json).await;
                let memo = lazy.fetch_scored_terms("body", terms).await.expect("memo");
                let none = lazy
                    .terms_block_norms(
                        "body",
                        terms,
                        join,
                        &idf,
                        &no_view(),
                        k,
                        0,
                        unbounded,
                        &memo,
                        None,
                    )
                    .await
                    .expect("block norms");
                assert!(none.is_none(), "no floor and too few matches to take one");
                assert_eq!(src.bytes.load(Ordering::Relaxed), 0, "nothing read");
            }
        }

        let (lazy, src) = metered_reader(&blob, json).await;
        let memo = lazy
            .fetch_scored_terms("body", &["common", "often"])
            .await
            .expect("memo");
        for terms in [&["common"][..], &["common", "common"]] {
            let none = lazy
                .terms_block_norms(
                    "body",
                    terms,
                    TermsJoin::Any,
                    &idf,
                    &no_view(),
                    KS[1],
                    0,
                    unbounded,
                    &memo,
                    None,
                )
                .await
                .expect("block norms");
            assert!(none.is_none(), "{terms:?} is not several distinct terms");
        }
        assert_eq!(src.bytes.load(Ordering::Relaxed), 0, "nothing read");
    }

    /// A lone common term read by block — its postings only for the blocks
    /// that can reach the floor, with their norms — ranks as the whole term
    /// and the whole length array do for every `k`, one past the term's
    /// documents included, with no floor given or one given, with and
    /// without deleted rows: the hits, their scores and which of a tie are
    /// kept. It reads far less than the whole posting list and a small part
    /// of the bucket array, and never the array itself. With no floor and
    /// fewer documents than hits, it reads nothing and steps aside.
    #[tokio::test]
    async fn block_postings_rank_as_the_whole_term_does() {
        let (blob, json) = block_corpus();
        let eager = FtsReader::open(blob.clone(), json).expect("open");
        let idf = corpus_idf();
        let (deleted, live) = corpus_deletes();
        let (offset, len, df) = term_location(&eager, "often").await;
        let past_df = df as usize + 1;
        for (deletes, allow) in [(0, None), (deleted.len(), Some(&live))] {
            for k in KS.into_iter().chain([past_df]) {
                let all = ranked(&eager, "often", &idf, k, f32::NEG_INFINITY, allow).await;
                // No floor yet, as at the start of a fan-out, and one another
                // superfile has published; past the term's documents only a
                // floor gives anything to prune by.
                let floors = match k > df as usize {
                    true => vec![all[MID_FLOOR_RANK].1],
                    false => vec![f32::NEG_INFINITY, all[k - 1].1 * 0.5],
                };
                for given in floors {
                    let whole = ranked(&eager, "often", &idf, k, given, allow).await;
                    let (lazy, src) = metered_reader(&blob, json).await;
                    watch_postings(&lazy, &src, offset, len);
                    let (slot, norms) = lazy
                        .block_postings(
                            "body",
                            "often",
                            offset,
                            len,
                            df,
                            &idf,
                            &no_view(),
                            k,
                            deletes,
                            given,
                            None,
                        )
                        .await
                        .expect("read by block")
                        .unwrap_or_else(|| panic!("k {k}, deletes {deletes}: read by block"));
                    let memo = FetchedTermMemo::from_slots([(Box::from("often"), Some(slot))]);
                    let view = with_norms(&lazy, &norms);
                    assert_eq!(
                        ranked_from(&view, "often", &idf, k, given, allow, Some(&memo)).await,
                        whole,
                        "k {k}, deletes {deletes}, floor {given}"
                    );
                    assert!(!lazy.columns[0].norms_loaded(), "the array was never read");
                    let read = src.postings_bytes.load(Ordering::Relaxed);
                    assert!(
                        read * POSTINGS_READ_AT_MOST_SHARE < len as u64,
                        "k {k}, deletes {deletes}: read {read} of {len} posting bytes"
                    );
                    let array = lazy.columns[0].bucket_bytes().expect("buckets").len() as u64;
                    let read = src.bytes.load(Ordering::Relaxed);
                    assert!(
                        read * READ_AT_MOST_SHARE < array,
                        "k {k}, deletes {deletes}: read {read} of {array} bucket bytes"
                    );
                }
            }
        }

        let (lazy, src) = metered_reader(&blob, json).await;
        watch_postings(&lazy, &src, offset, len);
        let none = lazy
            .block_postings(
                "body",
                "often",
                offset,
                len,
                df,
                &idf,
                &no_view(),
                past_df,
                0,
                f32::NEG_INFINITY,
                None,
            )
            .await
            .expect("read by block");
        assert!(none.is_none(), "no floor and too few documents to take one");
        assert_eq!(
            src.postings_bytes.load(Ordering::Relaxed),
            0,
            "no postings read"
        );
        assert_eq!(src.bytes.load(Ordering::Relaxed), 0, "no buckets read");
    }

    /// Scoring by block is ruled out before the postings are read exactly
    /// where block norms would step aside once they are in, so a unit that
    /// knows it ahead reads the whole array beside the postings, as any
    /// other does, rather than after them: a term with fewer documents than
    /// its hits and deleted rows and no floor, a term without a table idf,
    /// and a column whose CRC is checked. With a floor, or documents enough,
    /// it is not ruled out, and block norms serve.
    #[tokio::test]
    async fn block_scoring_is_ruled_out_ahead_where_it_would_step_aside() {
        let (blob, json) = block_corpus();
        let eager = FtsReader::open(blob.clone(), json).expect("open");
        let idf = corpus_idf();
        let (_, _, df) = term_location(&eager, "often").await;
        let k = KS[1];
        let floor = ranked(&eager, "often", &idf, k, f32::NEG_INFINITY, None).await[k - 1].1;
        // (deleted rows, floor given, idf, CRC checked, ruled out)
        let no_idf = GlobalTermIdf::new();
        let cases: [(u64, f32, &GlobalTermIdf, bool, bool); 6] = [
            (0, f32::NEG_INFINITY, &idf, false, false),
            (df, f32::NEG_INFINITY, &idf, false, true),
            (df, floor, &idf, false, false),
            (k as u64, f32::NEG_INFINITY, &idf, false, false),
            (0, f32::NEG_INFINITY, &no_idf, false, true),
            (0, f32::NEG_INFINITY, &idf, true, true),
        ];
        for (deleted, given, idf, crc, ruled_out) in cases {
            let (lazy, _) = metered_reader_checking(&blob, json, crc).await;
            let ahead = lazy.may_score_by_block(
                "body",
                &["often"],
                idf,
                &no_view(),
                k,
                deleted,
                Some(df),
                given,
            );
            assert_eq!(
                !ahead, ruled_out,
                "deleted {deleted}, floor {given}, crc {crc}"
            );
            let memo = lazy
                .fetch_scored_terms("body", &["often"])
                .await
                .expect("memo");
            let norms = lazy
                .block_norms(
                    "body",
                    "often",
                    idf,
                    &no_view(),
                    k,
                    deleted,
                    given,
                    &memo,
                    None,
                )
                .await
                .expect("block norms");
            assert_eq!(
                norms.is_none(),
                ruled_out,
                "deleted {deleted}, floor {given}, crc {crc}"
            );
        }
    }
}
